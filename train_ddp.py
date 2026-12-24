import os
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
# Giới hạn số luồng CPU của OpenMP/MKL để tránh tranh chấp CPU giữa các worker trên Kaggle (4 vCPU)
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("VECLIB_MAXIMUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")
import warnings
warnings.filterwarnings("ignore", message=".*Grad strides do not match bucket view strides.*")

import contextlib
import random
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.backends.cudnn as cudnn
import torch.distributed as dist
import torch.optim as optim
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader
from torch.utils.data.distributed import DistributedSampler
from tqdm import tqdm

cv2.setNumThreads(0)
cv2.ocl.setUseOpenCL(False)
torch.set_num_threads(1)

from data.data import *
from data.options import option
from data.scheduler import *
from data.util import DARKFACE_CLASSES, EXDARK_CLASSES, xywhn2xyxy
from eval import build_eval_model, eval
from loss.distill import DetectionKDLoss
from loss.distill_rfdetr import RFDETRKDLoss, RFDETRTeacherWrapper
from loss.losses import *
from measure import VOC_CLASSES, metrics
from net import (
    ModelEMA,
    build_yolo_model,
    get_model_family,
    load_yolo_checkpoint,
    non_max_suppression,
    smart_optimizer,
)

opt = option().parse_args()
if opt.box_weight is None:
    _family = get_model_family(opt.cfg if opt.cfg else opt.model)
    opt.box_weight = 7.5 if _family in {"yolov11", "yolov26"} else 0.05

EXDARK_COCO_INDICES = [1, 8, 39, 5, 2, 15, 56, 41, 16, 3, 0, 60]
l2sp_anchors = {}
kd_teacher = None
kd_loss = None
kd_adapters_ddp = None
rfdetr_teacher = None
rfdetr_kd_loss = None
rfdetr_adapters_ddp = None


def is_master() -> bool:
    """Kiểm tra xem process hiện tại có phải là rank 0 (master) không."""
    return not dist.is_initialized() or dist.get_rank() == 0


def get_rank() -> int:
    return dist.get_rank() if dist.is_initialized() else 0


def get_world_size() -> int:
    return dist.get_world_size() if dist.is_initialized() else 1


def get_model_module(m: torch.nn.Module) -> torch.nn.Module:
    """Lấy module gốc khi model được bọc bởi DDP hoặc DataParallel."""
    if isinstance(m, (torch.nn.DataParallel, torch.nn.parallel.DistributedDataParallel)):
        return m.module
    return m


def seed_torch():
    # Deterministic seed across ranks when opt.seed >= 0; random broadcast otherwise
    if opt.seed >= 0:
        seed = int(opt.seed) + get_rank()
    else:
        seed = random.randint(1, 1000000) if is_master() else 0
        if dist.is_initialized():
            device = torch.device("cuda", torch.cuda.current_device()) if torch.cuda.is_available() else torch.device("cpu")
            seed_tensor = torch.tensor([seed], dtype=torch.long, device=device)
            dist.broadcast(seed_tensor, src=0)
            seed = int(seed_tensor.item()) + get_rank()
        else:
            seed = 42 + get_rank()

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)


def _dataloader_worker_init_fn(worker_id: int):
    """Khóa số luồng OpenCV / PyTorch bên trong mỗi DataLoader worker để tránh nghẽn CPU."""
    cv2.setNumThreads(0)
    cv2.ocl.setUseOpenCL(False)
    torch.set_num_threads(1)
    worker_seed = torch.initial_seed() % (2**32)
    np.random.seed(worker_seed)
    random.seed(worker_seed)


def train_init() -> int:
    # Khởi tạo tiến trình phân tán (DDP)
    if "LOCAL_RANK" in os.environ:
        local_rank = int(os.environ["LOCAL_RANK"])
        # Trên Windows (os.name == 'nt'), NCCL không được hỗ trợ chính thức nên tự động chuyển sang 'gloo'
        backend = "gloo" if os.name == "nt" else "nccl"
        dist.init_process_group(backend=backend)
        torch.cuda.set_device(local_rank)
    else:
        local_rank = 0
        if torch.cuda.is_available():
            torch.cuda.set_device(0)

    seed_torch()
    cudnn.benchmark = not opt.multi_scale
    cudnn.deterministic = False
    if torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
    cuda = opt.gpu_mode
    if cuda and not torch.cuda.is_available():
        raise Exception("No GPU found, please run without --gpu_mode False")
    return local_rank


def get_class_names():
    ds = opt.dataset.lower()
    if ds == "exdark":
        return EXDARK_CLASSES
    elif ds == "darkface":
        return DARKFACE_CLASSES
    elif ds == "voc":
        return VOC_CLASSES
    else:
        return [str(i) for i in range(opt.num_classes)]


def save_training_visual_sample(img_tensor, targets_tensor, class_names, save_dir):
    """
    Lưu ảnh trực quan hóa Ground Truth (gt.png) và Dự đoán (test.png) trên tiến trình master (rank 0).
    """
    if not is_master():
        return
    os.makedirs(save_dir, exist_ok=True)
    img_np = (
        (img_tensor[0].detach().cpu().numpy().transpose(1, 2, 0) * 255.0)
        .clip(0, 255)
        .astype(np.uint8)
    )
    img_bgr = cv2.cvtColor(img_np, cv2.COLOR_RGB2BGR)
    h, w = img_bgr.shape[:2]

    # 1. Vẽ Ground Truth boxes lên gt.png
    gt_img = img_bgr.copy()
    gt_b0 = targets_tensor[targets_tensor[:, 0] == 0]
    if len(gt_b0) > 0:
        gt_np = gt_b0[:, 1:].detach().cpu().numpy()
        boxes_xyxy = xywhn2xyxy(gt_np[:, 1:5], w=w, h=h)
        for cls_id, (x1, y1, x2, y2) in zip(gt_np[:, 0].astype(int), boxes_xyxy):
            cname = class_names[cls_id] if 0 <= cls_id < len(class_names) else str(cls_id)
            cv2.rectangle(gt_img, (int(x1), int(y1)), (int(x2), int(y2)), (0, 255, 0), 2)
            cv2.putText(
                gt_img,
                cname,
                (int(x1), max(15, int(y1) - 5)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (0, 255, 0),
                1,
            )
    cv2.imwrite(os.path.join(save_dir, "gt.png"), gt_img)

    # 2. Vẽ Predicted boxes lên test.png bằng module gốc (unwrapped DDP)
    pred_img = img_bgr.copy()
    raw_model = ema.ema if (ema is not None) else get_model_module(model)
    was_training = raw_model.training
    raw_model.eval()
    with torch.no_grad():
        pred_out, _ = raw_model(img_tensor[0:1])
        dets = non_max_suppression(
            pred_out,
            conf_thres=0.25,
            iou_thres=0.45,
            end2end=getattr(raw_model, "end2end", False),
        )[0]
        for *xyxy, conf, cls_id in dets.cpu().numpy():
            x1, y1, x2, y2 = xyxy
            cid = int(cls_id)
            cname = class_names[cid] if 0 <= cid < len(class_names) else str(cid)
            label_str = f"{cname} {conf:.2f}"
            cv2.rectangle(pred_img, (int(x1), int(y1)), (int(x2), int(y2)), (0, 255, 255), 2)
            cv2.putText(
                pred_img,
                label_str,
                (int(x1), max(15, int(y1) - 5)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (0, 255, 255),
                1,
            )
    if was_training:
        raw_model.train()
    cv2.imwrite(os.path.join(save_dir, "test.png"), pred_img)


def _get_backbone_target(raw_net: torch.nn.Module):
    if hasattr(raw_net, "backbone"):
        return raw_net.backbone
    if hasattr(raw_net, "model") and isinstance(raw_net.model, torch.nn.Sequential):
        n_backbone = (
            len(raw_net.yaml["backbone"])
            if hasattr(raw_net, "yaml") and isinstance(raw_net.yaml, dict) and "backbone" in raw_net.yaml
            else 11
        )
        return raw_net.model[:n_backbone]
    return None


def set_backbone_trainable(net: torch.nn.Module, trainable: bool) -> None:
    """
    Freeze or unfreeze pretrained backbone parameters for staged fine-tuning.
    Always keeps newly added modules (`is_new_module=True`) trainable so they learn
    from epoch 1 while pretrained backbone weights are protected.
    """
    raw_net = get_model_module(net)
    target = _get_backbone_target(raw_net)
    if target is None:
        return
    for p in target.parameters():
        p.requires_grad = trainable

    if not trainable:
        for mod in target.modules():
            if getattr(mod, "is_new_module", False):
                for p in mod.parameters():
                    p.requires_grad = True


def _iter_pretrained_backbone_bns(net: torch.nn.Module):
    raw_net = get_model_module(net)
    target = _get_backbone_target(raw_net)
    if target is None:
        return
    new_bn_ids = set()
    for mod in target.modules():
        if getattr(mod, "is_new_module", False):
            for sub in mod.modules():
                if isinstance(sub, torch.nn.modules.batchnorm._BatchNorm):
                    new_bn_ids.add(id(sub))
    for mod in target.modules():
        if isinstance(mod, torch.nn.modules.batchnorm._BatchNorm) and id(mod) not in new_bn_ids:
            yield mod


def keep_frozen_backbone_bn_eval(net: torch.nn.Module, freeze_bn: bool) -> None:
    """Lock BatchNorm running stats inside the pretrained backbone during staged fine-tuning."""
    if not freeze_bn:
        return
    for mod in _iter_pretrained_backbone_bns(net):
        mod.eval()


def set_backbone_bn_momentum(net: torch.nn.Module, momentum: float) -> None:
    """Set running-stat momentum for pretrained backbone BatchNorm layers after unfreezing."""
    if momentum <= 0.0:
        return
    for mod in _iter_pretrained_backbone_bns(net):
        mod.momentum = float(momentum)


def wrap_ddp(net: torch.nn.Module, local_rank: int) -> torch.nn.Module:
    """Wrap a model with DistributedDataParallel when distributed training is initialized."""
    if not dist.is_initialized():
        return net
    ddp_kwargs = {"device_ids": [local_rank], "output_device": local_rank} if opt.gpu_mode else {}
    return DDP(net, find_unused_parameters=False, **ddp_kwargs)


def sync_backbone_freeze_state(trainable: bool, local_rank: int) -> None:
    """Toggle backbone trainability and refresh DDP buckets safely across ranks."""
    global model
    raw_net = get_model_module(model)
    set_backbone_trainable(raw_net, trainable)
    if dist.is_initialized():
        model = None
        dist.barrier()
        model = wrap_ddp(raw_net, local_rank)


def compute_rfdetr_kd_step(
    preds,
    imgs,
    targets,
    shapes,
    assign_info,
    teacher,
    kd_loss_fn,
    adapters_ddp,
    clean_only: bool = False,
):
    """Run online RF-DETR KD on full batch or strictly on non-mosaic clean images (DDP-safe)."""
    if not clean_only:
        with torch.no_grad():
            rf_out = teacher(imgs)
        return kd_loss_fn(
            preds,
            rf_out,
            assign_info=assign_info,
            targets=targets,
            img_hw=imgs.shape[-2:],
            adapters_module=adapters_ddp,
        )

    bs = imgs.shape[0]
    clean_list = [i for i, s in enumerate(shapes) if s is not None] if shapes is not None else list(range(bs))
    if len(clean_list) == bs:
        with torch.no_grad():
            rf_out = teacher(imgs)
        return kd_loss_fn(
            preds,
            rf_out,
            assign_info=assign_info,
            targets=targets,
            img_hw=imgs.shape[-2:],
            adapters_module=adapters_ddp,
        )
    if len(clean_list) == 0:
        dummy = 0.0 * (preds["scores"].sum() + preds["boxes"].sum())
        if adapters_ddp is not None:
            for ta in adapters_ddp(preds["feats"]):
                dummy = dummy + 0.0 * ta.sum()
        return dummy, torch.zeros(3, device=imgs.device)

    clean_idx = torch.tensor(clean_list, dtype=torch.long, device=imgs.device)
    with torch.no_grad():
        rf_out = teacher(imgs[clean_idx])
    preds_c = {
        "feats": [f[clean_idx] for f in preds["feats"]],
        "scores": preds["scores"][clean_idx],
        "boxes": preds["boxes"][clean_idx],
    }
    fg_m, t_sc, _t_sum, t_bb, anc_p, str_t = assign_info[:6]
    t_sc_c = t_sc[clean_idx]
    assign_c = (
        fg_m[clean_idx],
        t_sc_c,
        t_sc_c.sum().clamp(min=1.0),
        t_bb[clean_idx],
        anc_p,
        str_t,
    )
    if targets.numel() > 0:
        remap = torch.full((bs,), -1, dtype=torch.long, device=targets.device)
        remap[clean_idx] = torch.arange(clean_idx.numel(), device=targets.device)
        nb = remap[targets[:, 0].long()]
        keep = nb >= 0
        tgt_c = targets[keep].clone()
        if tgt_c.numel() > 0:
            tgt_c[:, 0] = nb[keep].to(tgt_c.dtype)
    else:
        tgt_c = targets

    rf_l, rf_items = kd_loss_fn(
        preds_c,
        rf_out,
        assign_info=assign_c,
        targets=tgt_c,
        img_hw=imgs.shape[-2:],
        adapters_module=adapters_ddp,
    )
    rf_l = rf_l * (float(bs) / float(clean_idx.numel()))
    return rf_l, rf_items


def train(epoch: int, local_rank: int, backbone_frozen: bool = False):
    model.train()
    keep_frozen_backbone_bn_eval(model, backbone_frozen or opt.freeze_backbone_bn)
    if hasattr(training_data_loader, "dataset") and hasattr(training_data_loader.dataset, "mosaic"):
        if epoch > max(1, opt.nEpochs - opt.close_mosaic_epochs) and training_data_loader.dataset.mosaic:
            if is_master():
                print(f"===> [Epoch {epoch}] Closing Mosaic augmentation for final fine-tuning.")
            training_data_loader.dataset.mosaic = False

    device = torch.device(f"cuda:{local_rank}" if (opt.gpu_mode and torch.cuda.is_available()) else "cpu")
    loss_items_acc = torch.zeros(3, device=device)
    loss_items_last10 = torch.zeros(3, device=device)
    kd_items_acc = torch.zeros(4, device=device)
    rf_items_acc = torch.zeros(3, device=device)
    pic_cnt = 0
    pic_last_10 = 0
    grad_accum = max(1, int(opt.grad_accum))
    use_kd = kd_teacher is not None and kd_loss is not None
    use_rfdetr = rfdetr_teacher is not None and rfdetr_kd_loss is not None
    ms_choices = (
        list(range(opt.ms_min, opt.ms_max + 1, max(32, opt.ms_step)))
        if (opt.multi_scale and epoch <= max(1, opt.nEpochs - opt.close_mosaic_epochs))
        else []
    )

    train_len = len(training_data_loader)
    iter_cnt = 0
    aux_label = getattr(criterion, "loss_names", ("box", "obj", "cls"))[1].capitalize()
    torch.autograd.set_detect_anomaly(opt.grad_detect)

    # Thiết lập sampler cho epoch hiện tại trong DDP để shuffle dữ liệu đúng cách giữa các GPU
    if (
        dist.is_initialized()
        and hasattr(training_data_loader, "sampler")
        and isinstance(training_data_loader.sampler, DistributedSampler)
    ):
        training_data_loader.sampler.set_epoch(epoch)

    # Chỉ hiển thị thanh progress bar tqdm trên tiến trình chính (rank 0)
    data_iterator = (
        tqdm(
            training_data_loader,
            desc=f"Epoch [{epoch}/{opt.nEpochs}] (DDP x{get_world_size()})",
        )
        if is_master()
        else training_data_loader
    )

    optimizer.zero_grad(set_to_none=True)

    for batch in data_iterator:
        imgs, targets, paths, shapes = batch[0], batch[1], batch[2], batch[3]
        if opt.gpu_mode:
            imgs = imgs.cuda(local_rank, non_blocking=True)
            targets = targets.cuda(local_rank, non_blocking=True)
        if imgs.dtype == torch.uint8:
            imgs = imgs.float().div_(255.0)

        # DDP-synchronized multi-scale resize
        if ms_choices:
            sz = random.choice(ms_choices) if is_master() else opt.imgSize
            if dist.is_initialized():
                sz_t = torch.tensor([sz], dtype=torch.long, device=device)
                dist.broadcast(sz_t, src=0)
                sz = int(sz_t.item())
            if sz != imgs.shape[-1]:
                imgs = torch.nn.functional.interpolate(
                    imgs, size=(sz, sz), mode="bilinear", align_corners=False
                )

        # Gamma illumination curve (per-image on GPU prevents double-gamma & adds batch diversity)
        if opt.gamma:
            if opt.per_image_gamma:
                g = torch.empty((imgs.shape[0], 1, 1, 1), device=imgs.device).uniform_(
                    opt.start_gamma / 100.0, opt.end_gamma / 100.0
                )
                imgs = imgs.clamp(1e-6, 1.0).pow(g)
            else:
                gamma = random.randint(opt.start_gamma, opt.end_gamma) / 100.0
                imgs = imgs.clamp(1e-6, 1.0) ** gamma

        # Heteroscedastic shot + read low-light noise augmentation
        if opt.lowlight_noise > 0.0:
            apply_mask = (torch.rand((imgs.shape[0], 1, 1, 1), device=imgs.device) < 0.5).to(imgs.dtype)
            sigma = torch.empty((imgs.shape[0], 1, 1, 1), device=imgs.device).uniform_(0.0, opt.lowlight_noise)
            noise = torch.randn_like(imgs) * sigma * (0.5 + 0.5 * torch.sqrt(imgs.clamp(1e-4, 1.0)))
            imgs = (imgs + noise * apply_mask).clamp(0.0, 1.0)

        iter_cnt += 1
        do_step = (iter_cnt % grad_accum == 0) or (iter_cnt == train_len)
        group_start = ((iter_cnt - 1) // grad_accum) * grad_accum
        accum_div = min(grad_accum, train_len - group_start)
        loss_scale = get_world_size() / float(accum_div)

        sync_m = (
            model.no_sync()
            if (dist.is_initialized() and not do_step and hasattr(model, "no_sync"))
            else contextlib.nullcontext()
        )
        sync_kd = (
            kd_adapters_ddp.no_sync()
            if (
                dist.is_initialized()
                and not do_step
                and kd_adapters_ddp is not None
                and hasattr(kd_adapters_ddp, "no_sync")
            )
            else contextlib.nullcontext()
        )
        sync_rfdetr = (
            rfdetr_adapters_ddp.no_sync()
            if (
                dist.is_initialized()
                and not do_step
                and rfdetr_adapters_ddp is not None
                and hasattr(rfdetr_adapters_ddp, "no_sync")
            )
            else contextlib.nullcontext()
        )

        kd_items = None
        rf_items = None
        use_t_bg = use_kd and opt.kd_bg_ignore_thr > 0.0
        with sync_m, sync_kd, sync_rfdetr:
            if opt.amp and opt.gpu_mode:
                with torch.amp.autocast("cuda"):
                    preds_t = None
                    t_probs = None
                    if use_t_bg:
                        with torch.no_grad():
                            _, preds_t = kd_teacher(imgs)
                        t_probs = preds_t["scores"].permute(0, 2, 1).detach().float().sigmoid()
                    preds = model(imgs)
                    loss, loss_items = criterion(preds, targets, images=imgs, teacher_probs=t_probs)
                    if use_kd:
                        if preds_t is None:
                            with torch.no_grad():
                                _, preds_t = kd_teacher(imgs)
                        kd_l, kd_items = kd_loss(
                            preds,
                            preds_t,
                            assign_info=getattr(getattr(criterion, "loss_fn", None), "last_assign", None),
                            adapters_module=kd_adapters_ddp,
                        )
                        loss = loss + kd_l
                    if use_rfdetr:
                        rf_l, rf_items = compute_rfdetr_kd_step(
                            preds,
                            imgs,
                            targets,
                            shapes,
                            getattr(getattr(criterion, "loss_fn", None), "last_assign", None),
                            rfdetr_teacher,
                            rfdetr_kd_loss,
                            rfdetr_adapters_ddp,
                            clean_only=opt.kd_rfdetr_clean_only,
                        )
                        loss = loss + rf_l
                    loss = loss * loss_scale
                scaler.scale(loss).backward()
            else:
                preds_t = None
                t_probs = None
                if use_t_bg:
                    with torch.no_grad():
                        _, preds_t = kd_teacher(imgs)
                    t_probs = preds_t["scores"].permute(0, 2, 1).detach().float().sigmoid()
                preds = model(imgs)
                loss, loss_items = criterion(preds, targets, images=imgs, teacher_probs=t_probs)
                if use_kd:
                    if preds_t is None:
                        with torch.no_grad():
                            _, preds_t = kd_teacher(imgs)
                    kd_l, kd_items = kd_loss(
                        preds,
                        preds_t,
                        assign_info=getattr(getattr(criterion, "loss_fn", None), "last_assign", None),
                        adapters_module=kd_adapters_ddp,
                    )
                    loss = loss + kd_l
                if use_rfdetr:
                    rf_l, rf_items = compute_rfdetr_kd_step(
                        preds,
                        imgs,
                        targets,
                        shapes,
                        getattr(getattr(criterion, "loss_fn", None), "last_assign", None),
                        rfdetr_teacher,
                        rfdetr_kd_loss,
                        rfdetr_adapters_ddp,
                        clean_only=opt.kd_rfdetr_clean_only,
                    )
                    loss = loss + rf_l
                loss = loss * loss_scale
                loss.backward()

        if do_step:
            step_taken = True
            if opt.amp and opt.gpu_mode:
                if opt.grad_clip:
                    scaler.unscale_(optimizer)
                    clip_params = list(model.parameters())
                    if kd_loss is not None and kd_loss.adapters is not None:
                        clip_params.extend(kd_loss.adapters.parameters())
                    if rfdetr_kd_loss is not None and rfdetr_kd_loss.adapters is not None:
                        clip_params.extend(rfdetr_kd_loss.adapters.parameters())
                    torch.nn.utils.clip_grad_norm_(clip_params, max_norm=10.0, norm_type=2)
                prev_scale = scaler.get_scale()
                scaler.step(optimizer)
                scaler.update()
                step_taken = scaler.get_scale() >= prev_scale
            else:
                if opt.grad_clip:
                    clip_params = list(model.parameters())
                    if kd_loss is not None and kd_loss.adapters is not None:
                        clip_params.extend(kd_loss.adapters.parameters())
                    if rfdetr_kd_loss is not None and rfdetr_kd_loss.adapters is not None:
                        clip_params.extend(rfdetr_kd_loss.adapters.parameters())
                    torch.nn.utils.clip_grad_norm_(clip_params, max_norm=10.0, norm_type=2)
                optimizer.step()
            optimizer.zero_grad(set_to_none=True)

            # Decoupled L2-SP update toward COCO-pretrained weights
            if step_taken and l2sp_anchors and opt.l2sp_weight > 0.0:
                with torch.no_grad():
                    for pg in optimizer.param_groups:
                        if pg.get("tier") in {"backbone", "neck_head"}:
                            alpha = pg["lr"] * opt.l2sp_weight
                            if alpha > 0.0:
                                for p in pg["params"]:
                                    anc = l2sp_anchors.get(id(p))
                                    if anc is not None and p.requires_grad:
                                        p.add_(anc - p, alpha=alpha)

            if ema is not None:
                ema.update(model)

        loss_items_acc += loss_items
        loss_items_last10 += loss_items
        if kd_items is not None:
            kd_items_acc += kd_items
        if rf_items is not None:
            rf_items_acc += rf_items
        pic_cnt += 1
        pic_last_10 += 1

        if is_master() and hasattr(data_iterator, "set_postfix") and (iter_cnt % 10 == 0 or iter_cnt == train_len):
            lbox_avg, lobj_avg, lcls_avg = (loss_items_acc / pic_cnt).detach().cpu().tolist()
            pf = {
                "Total": f"{lbox_avg + lobj_avg + lcls_avg:.4f}",
                "Box": f"{lbox_avg:.4f}",
                aux_label: f"{lobj_avg:.4f}",
                "Cls": f"{lcls_avg:.4f}",
                "lr": f"{optimizer.param_groups[0]['lr']:.6f}",
            }
            if use_kd:
                kc, kcl, kd_b, kbx = (kd_items_acc / pic_cnt).detach().cpu().tolist()
                pf["KD"] = f"{kc + kcl + kd_b + kbx:.3f}"
            if use_rfdetr:
                rf_f, rf_c, rf_b = (rf_items_acc / pic_cnt).detach().cpu().tolist()
                pf["RFKD"] = f"{rf_f + rf_c + rf_b:.3f}"
            data_iterator.set_postfix(pf)

        if iter_cnt == train_len and is_master():
            lbox_avg, lobj_avg, lcls_avg = (loss_items_acc / max(1, pic_cnt)).detach().cpu().tolist()
            last10_avg = (loss_items_last10.sum() / max(1, pic_last_10)).item()
            kd_msg = ""
            if use_kd:
                kc, kcl, kd_b, kbx = (kd_items_acc / max(1, pic_cnt)).detach().cpu().tolist()
                kd_msg = f" | KD: {kc + kcl + kd_b + kbx:.4f} (cwd={kc:.3f}, cls={kcl:.3f}, dfl={kd_b:.3f}, box={kbx:.3f})"
            if use_rfdetr:
                rf_f, rf_c, rf_b = (rf_items_acc / max(1, pic_cnt)).detach().cpu().tolist()
                kd_msg += f" | RFKD: {rf_f + rf_c + rf_b:.4f} (feat={rf_f:.3f}, cls={rf_c:.3f}, box={rf_b:.3f})"
            print(
                "===> Epoch[{}]: Total Loss: {:.4f} || Box: {:.4f} | {}: {:.4f} | Cls: {:.4f}{} || lr={:.8f}.".format(
                    epoch,
                    last10_avg,
                    lbox_avg,
                    aux_label,
                    lobj_avg,
                    lcls_avg,
                    kd_msg,
                    optimizer.param_groups[0]["lr"],
                )
            )
            loss_items_last10.zero_()
            pic_last_10 = 0
            try:
                save_training_visual_sample(
                    imgs,
                    targets,
                    class_names,
                    os.path.join(opt.val_folder, "training"),
                )
            except Exception as e:
                print(f"[Warn] Could not save training preview image: {e}")

    lbox_mean, lobj_mean, lcls_mean = (
        (loss_items_acc / pic_cnt).detach().cpu().tolist() if pic_cnt > 0 else [0.0, 0.0, 0.0]
    )
    total_mean = lbox_mean + lobj_mean + lcls_mean
    detailed_losses = {
        "total": total_mean,
        "box": lbox_mean,
        "obj": lobj_mean,
        "cls": lcls_mean,
    }
    return total_mean * pic_cnt, pic_cnt, detailed_losses


def checkpoint(epoch: int, lr=None, tag=None):
    filename = f"epoch_{epoch}.pth" if tag is None else f"{tag}.pth"
    model_out_path = os.path.join(opt.save_folder, filename)
    if not is_master():
        return model_out_path

    os.makedirs("./weights", exist_ok=True)
    os.makedirs(opt.save_folder, exist_ok=True)

    current_lr = lr if lr is not None else optimizer.param_groups[0]["lr"]
    raw_m = get_model_module(model)
    eval_m = ema.ema if (ema is not None) else raw_m
    checkpoint_dict = {
        "epoch": epoch,
        "model_name": opt.model,
        "num_classes": len(class_names),
        "llod_cfg": getattr(raw_m, "llod_cfg", None),
        "state_dict": eval_m.state_dict(),
        "model_state_dict": raw_m.state_dict(),
        "ema_updates": ema.updates if (ema is not None) else 0,
        "lr": current_lr,
        "optimizer": optimizer.state_dict(),
    }
    torch.save(checkpoint_dict, model_out_path)
    print(
        "Checkpoint saved to {} (epoch: {}, lr: {:.8f})".format(
            model_out_path, epoch, current_lr
        )
    )
    return model_out_path


def load_datasets():
    if is_master():
        print(f"===> Loading datasets: {opt.dataset}")

    test_no_cache_hyp = {"cache_images": False}
    if opt.dataset == "exdark":
        train_set = get_exdark_training_set(
            opt.data_train_exdark, size=opt.imgSize, hyp=opt
        )
        val_set = get_exdark_val_set(
            opt.data_val_exdark, size=opt.imgSize, hyp=opt
        )
        test_set = (
            get_exdark_test_set(
                opt.data_test_exdark, size=opt.imgSize, hyp=test_no_cache_hyp
            )
            if os.path.exists(opt.data_test_exdark)
            else val_set
        )
    elif opt.dataset == "darkface":
        train_set = get_darkface_training_set(
            opt.data_train_darkface, size=opt.imgSize, hyp=opt
        )
        val_set = get_darkface_val_set(
            opt.data_val_darkface, size=opt.imgSize, hyp=opt
        )
        test_set = (
            get_darkface_test_set(
                opt.data_test_darkface, size=opt.imgSize, hyp=test_no_cache_hyp
            )
            if os.path.exists(opt.data_test_darkface)
            else val_set
        )
    elif opt.dataset == "voc":
        train_set = get_training_set(
            opt.data_train_voc, size=opt.imgSize, dataset_name="voc", hyp=opt
        )
        val_set = get_eval_set(
            opt.data_val_voc, size=opt.imgSize, dataset_name="voc", hyp=opt
        )
        test_set = val_set
    elif opt.dataset == "custom":
        train_set = get_training_set(
            opt.data_train_custom, size=opt.imgSize, dataset_name="custom", hyp=opt
        )
        val_set = get_eval_set(
            opt.data_val_custom, size=opt.imgSize, dataset_name="custom", hyp=opt
        )
        test_set = val_set
    else:
        raise Exception("should choose a supported dataset (exdark, darkface, voc, custom)")

    if opt.gpu_mode and hasattr(train_set, "as_uint8"):
        train_set.as_uint8 = True

    pin_memory = opt.gpu_mode and torch.cuda.is_available()
    use_persistent = opt.threads > 0
    prefetch = 2 if opt.threads > 0 else None
    val_workers = 0 if os.name == "nt" else min(2, max(1, opt.threads))
    eval_batch_size = max(1, opt.batchSize * 2)

    # Khi dùng DDP, sử dụng DistributedSampler cho cả train và val để chia đều tải cho 2 GPU
    if dist.is_initialized():
        train_sampler = DistributedSampler(train_set, shuffle=opt.shuffle)
        training_data_loader = DataLoader(
            dataset=train_set,
            num_workers=opt.threads,
            batch_size=opt.batchSize,
            sampler=train_sampler,
            shuffle=False,
            pin_memory=pin_memory,
            persistent_workers=use_persistent,
            prefetch_factor=prefetch,
            worker_init_fn=_dataloader_worker_init_fn,
            collate_fn=collate_fn,
        )
        val_sampler = DistributedSampler(val_set, shuffle=False, drop_last=False)
        testing_data_loader = DataLoader(
            dataset=val_set,
            num_workers=val_workers,
            batch_size=eval_batch_size,
            sampler=val_sampler,
            shuffle=False,
            pin_memory=pin_memory,
            persistent_workers=(val_workers > 0),
            worker_init_fn=_dataloader_worker_init_fn,
            collate_fn=collate_fn,
        )
    else:
        training_data_loader = DataLoader(
            dataset=train_set,
            num_workers=opt.threads,
            batch_size=opt.batchSize,
            shuffle=opt.shuffle,
            pin_memory=pin_memory,
            persistent_workers=use_persistent,
            prefetch_factor=prefetch,
            worker_init_fn=_dataloader_worker_init_fn,
            collate_fn=collate_fn,
        )
        testing_data_loader = DataLoader(
            dataset=val_set,
            num_workers=val_workers,
            batch_size=eval_batch_size,
            shuffle=False,
            pin_memory=pin_memory,
            persistent_workers=(val_workers > 0),
            worker_init_fn=_dataloader_worker_init_fn,
            collate_fn=collate_fn,
        )

    final_test_data_loader = DataLoader(
        dataset=test_set,
        num_workers=val_workers,
        batch_size=eval_batch_size,
        shuffle=False,
        pin_memory=pin_memory,
        worker_init_fn=_dataloader_worker_init_fn,
        collate_fn=collate_fn,
    )
    if is_master():
        print(
            f"===> Train samples: {len(train_set)} | Val samples: {len(val_set)} | "
            f"Test samples: {len(test_set)} | World size: {get_world_size()}"
        )
    return training_data_loader, testing_data_loader, final_test_data_loader


def build_model(local_rank: int, num_classes: int):
    global l2sp_anchors
    llod_cfg = None
    if (
        opt.llod_stem
        or opt.llod_p2_bridge
        or opt.llod_contrast_gate
        or opt.llod_glare_suppress
        or opt.llod_p2_semantic_gate
        or opt.llod_dfl_conf
        or opt.llod_glare_knee
        or opt.llod_neck_context
        or opt.llod_neck_ctx_v2
        or opt.llod_iou_head
        or opt.llod_retinex_gate
        or opt.llod_haar_p2
        or opt.llod_neck_global_attn
        or opt.llod_n3_context
        or opt.llod_illum_dfl
        or opt.llod_haar_retinex
        or opt.llod_fpn_p4_attn
    ):
        llod_cfg = {
            "stem": bool(opt.llod_stem),
            "hdr_norm": bool(opt.llod_hdr_norm),
            "p2_bridge": bool(opt.llod_p2_bridge),
            "p2_semantic_gate": bool(opt.llod_p2_semantic_gate),
            "p2_mid_ratio": float(opt.llod_p2_mid_ratio),
            "contrast_gate": bool(opt.llod_contrast_gate),
            "glare_suppress": bool(opt.llod_glare_suppress),
            "glare_knee": bool(opt.llod_glare_knee),
            "neck_context": bool(opt.llod_neck_context),
            "neck_ctx_v2": bool(opt.llod_neck_ctx_v2),
            "dfl_conf": bool(opt.llod_dfl_conf),
            "iou_head": bool(opt.llod_iou_head),
            "iou_calib_gain": float(opt.llod_iou_calib_gain),
            "retinex_gate": bool(opt.llod_retinex_gate),
            "retinex_layers": str(opt.llod_retinex_layers),
            "haar_p2": bool(opt.llod_haar_p2),
            "haar_retinex": bool(opt.llod_haar_retinex),
            "neck_global_attn": bool(opt.llod_neck_global_attn),
            "fpn_p4_attn": bool(opt.llod_fpn_p4_attn),
            "n3_context": bool(opt.llod_n3_context),
            "illum_dfl": bool(opt.llod_illum_dfl),
            "attn_fpn4_dim": int(opt.llod_attn_fpn4_dim),
            "attn_n4_dim": int(opt.llod_attn_n4_dim),
            "attn_n5_dim": int(opt.llod_attn_n5_dim),
        }
    if is_master():
        print(
            f"===> Building model: {opt.model} (num_classes={num_classes}, modular={opt.modular}, llod_cfg={llod_cfg})"
        )
    cfg_path = opt.cfg if (opt.cfg and os.path.exists(opt.cfg)) else None
    net = build_yolo_model(
        model_name=opt.model,
        num_classes=num_classes,
        in_channels=3,
        cfg=cfg_path,
        modular=opt.modular,
        end2end=opt.end2end,
        llod_cfg=llod_cfg,
    )

    if opt.gpu_mode:
        net = net.cuda(local_rank)

    checkpoint_data = None
    ckpt_path = ""
    is_resume = False
    if opt.resume and os.path.exists(opt.resume):
        ckpt_path = opt.resume
        is_resume = True
    elif opt.start_epoch > 0:
        ckpt_path = os.path.join(opt.save_folder, f"epoch_{opt.start_epoch}.pth")
        if not os.path.exists(ckpt_path):
            alt_path = f"./weights/train/epoch_{opt.start_epoch}.pth"
            if os.path.exists(alt_path):
                ckpt_path = alt_path
            elif is_master():
                raise FileNotFoundError(f"Checkpoint not found at: {ckpt_path}")
        is_resume = True
    elif opt.pretrained and str(opt.pretrained).lower() not in {"none", "false", "no"}:
        ckpt_path = opt.pretrained

    if ckpt_path:
        # Ensure rank 0 downloads first if auto-downloading
        if dist.is_initialized() and not is_master():
            dist.barrier()
        coco_idx = (
            EXDARK_COCO_INDICES
            if (opt.coco_head_init and opt.dataset == "exdark" and not is_resume)
            else None
        )
        loaded_ckpt = load_yolo_checkpoint(
            net,
            ckpt_path,
            model_name=opt.model,
            verbose=is_master(),
            coco_class_indices=coco_idx,
        )
        if dist.is_initialized() and is_master():
            dist.barrier()
        if is_resume:
            checkpoint_data = loaded_ckpt

    l2sp_anchors = {}
    if opt.l2sp_weight > 0.0 and ckpt_path and not is_resume:
        new_param_ids = set()
        for mod in net.modules():
            if getattr(mod, "is_new_module", False):
                for p in mod.parameters():
                    new_param_ids.add(id(p))
        for p in net.parameters():
            if p.ndim >= 2 and id(p) not in new_param_ids:
                l2sp_anchors[id(p)] = p.detach().clone()
        if is_master():
            print(
                f"===> [L2-SP] Anchored {len(l2sp_anchors)} pretrained weight tensors (weight={opt.l2sp_weight})"
            )

    # Đồng bộ BatchNorm và bọc model bằng DistributedDataParallel khi chạy đa GPU
    if dist.is_initialized():
        # if get_world_size() > 1:
        #     net = torch.nn.SyncBatchNorm.convert_sync_batchnorm(net).to(local_rank)
        if is_master():
            print(f"===> Sử dụng DistributedDataParallel (DDP) trên {get_world_size()} GPUs!")
        net = wrap_ddp(net, local_rank)

    return net, checkpoint_data


def _apply_unfreeze_isp_lr_mult(optimizer, scheduler, new_mult: float) -> None:
    """Optionally rescale `input_isp` LR multiplier once backbone unfreezes (no-op if absent)."""
    if new_mult <= 0:
        return
    for idx, pg in enumerate(optimizer.param_groups):
        if pg.get("tier") == "input_isp":
            old_mult = float(pg.get("lr_mult", 1.0))
            if old_mult > 0 and abs(old_mult - new_mult) > 1e-12:
                ratio = float(new_mult) / old_mult
                pg["lr_mult"] = float(new_mult)
                pg["lr"] = pg["lr"] * ratio
                if hasattr(scheduler, "base_lrs") and idx < len(scheduler.base_lrs):
                    scheduler.base_lrs[idx] = scheduler.base_lrs[idx] * ratio
                after_sched = getattr(scheduler, "after_scheduler", None)
                if (
                    after_sched is not None
                    and hasattr(after_sched, "base_lrs")
                    and idx < len(after_sched.base_lrs)
                ):
                    after_sched.base_lrs[idx] = after_sched.base_lrs[idx] * ratio


def build_kd(local_rank: int, raw_student: torch.nn.Module):
    if not opt.kd_teacher:
        return None, None, None
    if (
        opt.kd_cwd_weight <= 0.0
        and opt.kd_cls_weight <= 0.0
        and opt.kd_dfl_weight <= 0.0
        and opt.kd_box_weight <= 0.0
    ):
        return None, None, None
    if not os.path.exists(opt.kd_teacher):
        raise FileNotFoundError(f"KD teacher checkpoint not found: {opt.kd_teacher}")
    dev = f"cuda:{local_rank}" if (opt.gpu_mode and torch.cuda.is_available()) else "cpu"
    teacher, t_name, t_nc = build_eval_model(opt.kd_teacher, device=dev, fuse=True)
    teacher.eval()
    for p in teacher.parameters():
        p.requires_grad_(False)
    s_head = raw_student.model[-1]
    t_head = teacher.model[-1]
    s_chs = [int(s_head.cv2[i][0].conv.in_channels) for i in range(s_head.nl)]
    t_chs = [int(t_head.cv2[i][0].conv.in_channels) for i in range(t_head.nl)]
    cwd_lvls = (
        [float(v.strip()) for v in opt.kd_cwd_levels.split(",") if v.strip()]
        if getattr(opt, "kd_cwd_levels", "")
        else None
    )
    kdl = DetectionKDLoss(
        student_channels=s_chs,
        teacher_channels=t_chs,
        reg_max=int(s_head.reg_max),
        cwd_weight=opt.kd_cwd_weight,
        cls_weight=opt.kd_cls_weight,
        dfl_weight=opt.kd_dfl_weight,
        cwd_temp=opt.kd_cwd_temp,
        dfl_temp=opt.kd_dfl_temp,
        cwd_norm=opt.kd_cwd_norm,
        cwd_level_weights=cwd_lvls,
        box_weight=opt.kd_box_weight,
        cls_fg_boost=opt.kd_cls_fg_boost,
        dfl_iou_gate=opt.kd_dfl_iou_gate,
        dfl_conf_thr=opt.kd_dfl_conf_thr,
    ).to(dev)
    adp_ddp = (
        wrap_ddp(kdl.adapters, local_rank)
        if (kdl.adapters is not None and dist.is_initialized())
        else kdl.adapters
    )
    if is_master():
        print(
            f"===> [KD] Loaded frozen teacher {t_name} (nc={t_nc}) from '{opt.kd_teacher}' | "
            f"s_chs={s_chs}, t_chs={t_chs} | cwd={opt.kd_cwd_weight} (T={opt.kd_cwd_temp}, norm={opt.kd_cwd_norm}, lvls={cwd_lvls}), "
            f"cls={opt.kd_cls_weight} (fg_boost={opt.kd_cls_fg_boost}), "
            f"dfl={opt.kd_dfl_weight} (T={opt.kd_dfl_temp}, iou_gate={opt.kd_dfl_iou_gate}, conf_thr={opt.kd_dfl_conf_thr}), "
            f"box={opt.kd_box_weight}, bg_ignore={opt.kd_bg_ignore_thr}"
        )
    return teacher, kdl, adp_ddp


def build_rfdetr_kd(local_rank: int, raw_student: torch.nn.Module):
    if not opt.kd_rfdetr:
        return None, None, None
    if (
        opt.kd_rfdetr_feat_weight <= 0.0
        and opt.kd_rfdetr_cls_weight <= 0.0
        and opt.kd_rfdetr_box_weight <= 0.0
    ):
        return None, None, None
    if not os.path.exists(opt.kd_rfdetr):
        raise FileNotFoundError(f"RF-DETR teacher checkpoint not found: {opt.kd_rfdetr}")
    dev = f"cuda:{local_rank}" if (opt.gpu_mode and torch.cuda.is_available()) else "cpu"
    if dist.is_initialized() and not is_master():
        dist.barrier()
    rf_teacher = RFDETRTeacherWrapper(opt.kd_rfdetr, num_classes=opt.num_classes, device=dev)
    if dist.is_initialized() and is_master():
        dist.barrier()

    s_head = raw_student.model[-1]
    s_chs = [int(s_head.cv2[i][0].conv.in_channels) for i in range(s_head.nl)]
    lvl_ws = [float(v.strip()) for v in opt.kd_rfdetr_feat_levels.split(",") if v.strip()]
    if len(lvl_ws) != 3:
        raise ValueError(f"--kd_rfdetr_feat_levels must have 3 comma-separated floats, got: {opt.kd_rfdetr_feat_levels}")
    rf_kdl = RFDETRKDLoss(
        student_channels=s_chs,
        num_classes=opt.num_classes,
        reg_max=int(s_head.reg_max),
        feat_weight=opt.kd_rfdetr_feat_weight,
        cls_weight=opt.kd_rfdetr_cls_weight,
        box_weight=opt.kd_rfdetr_box_weight,
        conf_thr=opt.kd_rfdetr_conf_thr,
        box_conf_thr=opt.kd_rfdetr_box_conf_thr,
        fg_boost=opt.kd_rfdetr_fg_boost,
        feat_level_weights=lvl_ws,
        bg_cls_weight=opt.kd_rfdetr_bg_weight,
    ).to(dev)
    rf_adp_ddp = (
        wrap_ddp(rf_kdl.adapters, local_rank)
        if (rf_kdl.adapters is not None and dist.is_initialized())
        else rf_kdl.adapters
    )
    if is_master():
        print(
            f"===> [RF-DETR KD] Loaded frozen RFDETRMedium (nc={opt.num_classes}) from '{opt.kd_rfdetr}' | "
            f"s_chs={s_chs} | feat={opt.kd_rfdetr_feat_weight} (lvls={lvl_ws}, fg_boost={opt.kd_rfdetr_fg_boost}), "
            f"cls={opt.kd_rfdetr_cls_weight} (conf_thr={opt.kd_rfdetr_conf_thr}, bg_w={opt.kd_rfdetr_bg_weight}), "
            f"box={opt.kd_rfdetr_box_weight} (box_conf_thr={opt.kd_rfdetr_box_conf_thr}), "
            f"clean_only={opt.kd_rfdetr_clean_only}"
        )
    return rf_teacher, rf_kdl, rf_adp_ddp


def make_scheduler(lr=None, extra_param_groups=None):
    train_lr = lr if lr is not None else opt.lr
    optimizer = smart_optimizer(
        model,
        name=opt.optimizer,
        lr=train_lr,
        momentum=opt.momentum,
        decay=opt.weight_decay,
        backbone_lr_mult=opt.backbone_lr_mult,
        new_lr_mult=opt.new_lr_mult,
        pretrained_wd=(0.0 if opt.l2sp_weight > 0.0 else None),
        verbose=is_master(),
    )
    if extra_param_groups:
        for pg in extra_param_groups:
            optimizer.add_param_group(pg)

    if opt.cos_restart_cyclic:
        if opt.start_warmup and opt.warmup_epochs > 0 and opt.start_epoch == 0:
            scheduler_step = CosineAnnealingRestartCyclicLR(
                optimizer=optimizer,
                periods=[
                    max(1, (opt.nEpochs // 4) - opt.warmup_epochs),
                    max(1, (opt.nEpochs * 3) // 4),
                ],
                restart_weights=[1, 1],
                eta_mins=[train_lr * 0.1, train_lr * 1e-4],
            )
            scheduler = GradualWarmupScheduler(
                optimizer,
                multiplier=1,
                total_epoch=opt.warmup_epochs,
                after_scheduler=scheduler_step,
            )
        else:
            remaining_epochs = max(1, opt.nEpochs - opt.start_epoch)
            scheduler = CosineAnnealingRestartCyclicLR(
                optimizer=optimizer,
                periods=[
                    max(1, remaining_epochs // 4),
                    max(1, remaining_epochs - (remaining_epochs // 4)),
                ],
                restart_weights=[1, 1],
                eta_mins=[train_lr * 0.1, train_lr * 1e-4],
            )
    elif opt.cos_restart:
        if opt.start_warmup and opt.warmup_epochs > 0 and opt.start_epoch == 0:
            scheduler_step = CosineAnnealingRestartLR(
                optimizer=optimizer,
                periods=[max(1, opt.nEpochs - opt.warmup_epochs)],
                restart_weights=[1],
                eta_min=train_lr * opt.lrf,
            )
            scheduler = GradualWarmupScheduler(
                optimizer,
                multiplier=1,
                total_epoch=opt.warmup_epochs,
                after_scheduler=scheduler_step,
            )
        else:
            remaining_epochs = max(1, opt.nEpochs - opt.start_epoch)
            scheduler = CosineAnnealingRestartLR(
                optimizer=optimizer,
                periods=[remaining_epochs],
                restart_weights=[1],
                eta_min=train_lr * opt.lrf,
            )
    else:
        raise Exception("should choose a scheduler (--cos_restart or --cos_restart_cyclic)")

    return optimizer, scheduler


def init_loss():
    criterion_fn = ComputeLoss(model, hyp=opt, iou_type=opt.iou_type)
    return criterion_fn


if __name__ == "__main__":
    local_rank = train_init()
    class_names = get_class_names()
    opt.num_classes = len(class_names)

    training_data_loader, testing_data_loader, final_test_data_loader = load_datasets()
    model, checkpoint_data = build_model(local_rank, num_classes=len(class_names))

    # Xác định learning rate khi bắt đầu / tiếp tục train
    resume_lr = None
    if opt.start_epoch > 0 or opt.resume:
        if checkpoint_data is not None and isinstance(checkpoint_data, dict):
            resume_lr = checkpoint_data.get("lr", None)
            if opt.start_epoch == 0 and "epoch" in checkpoint_data:
                opt.start_epoch = int(checkpoint_data["epoch"])

        if resume_lr is not None:
            if is_master():
                print(
                    f"===> [Resume] Đã tải learning rate từ checkpoint epoch_{opt.start_epoch}: {resume_lr:.8f}"
                )
        else:
            resume_lr = opt.lr
            if is_master():
                print(
                    f"===> [Resume] Không tìm thấy lr trong checkpoint. Tự động sử dụng lr mặc định: {opt.lr}"
                )
    else:
        if is_master():
            print(f"===> Khởi đầu huấn luyện từ epoch 1 với lr: {opt.lr}")

    kd_teacher, kd_loss, kd_adapters_ddp = build_kd(local_rank, get_model_module(model))
    rfdetr_teacher, rfdetr_kd_loss, rfdetr_adapters_ddp = build_rfdetr_kd(
        local_rank, get_model_module(model)
    )
    extra_pgs = []
    init_base_lr = resume_lr if resume_lr is not None else opt.lr
    if kd_loss is not None and kd_loss.adapters is not None:
        adp_params = list(kd_loss.adapters.parameters())
        if adp_params:
            extra_pgs.append(
                {
                    "params": adp_params,
                    "lr": init_base_lr * opt.new_lr_mult,
                    "lr_mult": opt.new_lr_mult,
                    "weight_decay": opt.weight_decay,
                    "tier": "kd_adapter",
                }
            )
    if rfdetr_kd_loss is not None and rfdetr_kd_loss.adapters is not None:
        rf_adp_params = list(rfdetr_kd_loss.adapters.parameters())
        if rf_adp_params:
            extra_pgs.append(
                {
                    "params": rf_adp_params,
                    "lr": init_base_lr * opt.new_lr_mult,
                    "lr_mult": opt.new_lr_mult,
                    "weight_decay": opt.weight_decay,
                    "tier": "rfdetr_adapter",
                }
            )
    optimizer, scheduler = make_scheduler(lr=resume_lr, extra_param_groups=(extra_pgs or None))

    if (
        checkpoint_data is not None
        and isinstance(checkpoint_data, dict)
        and "optimizer" in checkpoint_data
        and (opt.start_epoch > 0 or opt.resume)
    ):
        try:
            saved_mults = [pg.get("lr_mult", 1.0) for pg in optimizer.param_groups]
            saved_tiers = [pg.get("tier") for pg in optimizer.param_groups]
            optimizer.load_state_dict(checkpoint_data["optimizer"])
            target_lr = resume_lr if resume_lr is not None else opt.lr
            same_groups = len(optimizer.param_groups) == len(saved_mults)
            for idx, param_group in enumerate(optimizer.param_groups):
                if same_groups:
                    param_group["lr_mult"] = saved_mults[idx]
                    if "tier" not in param_group and saved_tiers[idx] is not None:
                        param_group["tier"] = saved_tiers[idx]
                else:
                    param_group["lr_mult"] = (
                        float(opt.backbone_lr_mult)
                        if param_group.get("tier") == "backbone"
                        else 1.0
                    )
                param_group["lr"] = target_lr * param_group["lr_mult"]
            if is_master():
                print("===> Đã khôi phục trạng thái optimizer từ checkpoint")
        except Exception as e:
            if is_master():
                print(f"===> Không thể nạp trạng thái optimizer ({e}), sử dụng optimizer mới")

    criterion = init_loss()
    scaler = torch.amp.GradScaler("cuda", enabled=(opt.amp and opt.gpu_mode))
    ema = ModelEMA(model, decay=opt.ema_decay, tau=opt.ema_tau) if opt.ema else None
    if (
        ema is not None
        and checkpoint_data is not None
        and isinstance(checkpoint_data, dict)
        and (opt.start_epoch > 0 or opt.resume)
    ):
        if "state_dict" in checkpoint_data:
            ema.ema.load_state_dict(checkpoint_data["state_dict"], strict=False)
        if "model_state_dict" in checkpoint_data:
            get_model_module(model).load_state_dict(checkpoint_data["model_state_dict"], strict=False)
        ema.updates = int(checkpoint_data.get("ema_updates", 0))
        if is_master():
            print(f"===> Đã khôi phục trạng thái ModelEMA (updates={ema.updates})")

    map50_history = []
    map75_history = []
    map50_95_history = []
    best_precision = 0.0
    best_recall = 0.0
    best_map50 = 0.0
    best_map75 = 0.0
    best_map50_95 = 0.0
    best_fitness = 0.0
    best_model_path = None
    best_fitness_path = None
    last_model_path = None

    start_epoch = opt.start_epoch if opt.start_epoch > 0 else 0
    if start_epoch > 0 and hasattr(criterion, "sync_updates"):
        criterion.sync_updates(start_epoch)

    if (
        opt.freeze_backbone_bn
        and not opt.resume
        and opt.start_epoch == 0
        and str(opt.pretrained).lower() in {"none", "false", "no", ""}
    ):
        opt.freeze_backbone_bn = False
        if is_master():
            print("===> [Warn] Training from scratch (--pretrained none): auto-disabling --freeze_backbone_bn.")

    now = datetime.now().strftime("%Y-%m-%d-%H%M%S")
    metrics_md_path = f"./results/training/metrics{now}.md"
    aux_header = getattr(criterion, "loss_names", ("box", "obj", "cls"))[1].capitalize()

    if is_master():
        os.makedirs(opt.val_folder, exist_ok=True)
        os.makedirs("./results/training", exist_ok=True)
        os.makedirs(opt.save_folder, exist_ok=True)

        init_lr = resume_lr if resume_lr is not None else opt.lr
        with open(metrics_md_path, "w", encoding="utf-8") as f:
            f.write(f"dataset: {opt.dataset}\n")
            f.write(f"model: {opt.model} (modular={opt.modular}, world_size={get_world_size()})\n")
            f.write(f"num_classes: {len(class_names)}\n")
            f.write(f"optimizer: {opt.optimizer}\n")
            f.write(f"lr: {init_lr}\n")
            f.write(f"batch size (per GPU): {opt.batchSize} | grad_accum: {opt.grad_accum}\n")
            f.write(f"img size: {opt.imgSize}\n")
            f.write(f"iou_type: {opt.iou_type}\n")
            f.write(f"box_weight: {opt.box_weight}\n")
            f.write(f"obj_weight: {opt.obj_weight} | dfl_weight: {opt.dfl_weight}\n")
            f.write(f"cls_weight: {opt.cls_weight} | label_smoothing: {opt.label_smoothing}\n")
            f.write(
                f"neg_margin: {opt.neg_margin} | neg_gamma: {opt.neg_gamma} | "
                f"neg_blur_tau: {opt.neg_blur_tau} (alpha={opt.neg_blur_alpha}, warmup={opt.blur_warmup_epochs})\n"
            )
            f.write(
                f"staged_finetune: freeze_epochs={opt.freeze_epochs} "
                f"(freeze_bb_bn={opt.freeze_backbone_bn}, unfreeze_warmup={opt.unfreeze_warmup_epochs}, "
                f"unfreeze_bn_mom={opt.unfreeze_bn_momentum}, bb_lr_mult={opt.backbone_lr_mult}"
                f"{f', unfreeze_isp_mult={opt.unfreeze_isp_lr_mult}' if opt.unfreeze_isp_lr_mult > 0 else ''})\n"
            )
            f.write(
                f"seed: {opt.seed} | coco_head_init: {opt.coco_head_init} | l2sp_weight: {opt.l2sp_weight} | "
                f"new_lr_mult: {opt.new_lr_mult} | weight_decay: {opt.weight_decay}\n"
            )
            f.write(
                f"llod: stem={opt.llod_stem} (hdr_norm={opt.llod_hdr_norm}) | "
                f"p2_bridge={opt.llod_p2_bridge} (sem_gate={opt.llod_p2_semantic_gate}, mid={opt.llod_p2_mid_ratio}) | "
                f"haar_p2={opt.llod_haar_p2} (retinex={opt.llod_haar_retinex}) | "
                f"retinex_gate={opt.llod_retinex_gate} (layers={opt.llod_retinex_layers or 'all'}) | "
                f"neck_global_attn={opt.llod_neck_global_attn} (fpn4={opt.llod_fpn_p4_attn}:{opt.llod_attn_fpn4_dim}, n4={opt.llod_attn_n4_dim}, n5={opt.llod_attn_n5_dim}) | "
                f"n3_context={opt.llod_n3_context} | contrast_gate={opt.llod_contrast_gate} | glare_knee={opt.llod_glare_knee} | "
                f"glare_suppress={opt.llod_glare_suppress} | neck_context={opt.llod_neck_context} (v2={opt.llod_neck_ctx_v2}) | "
                f"dfl_conf={opt.llod_dfl_conf} (illum={opt.llod_illum_dfl}) | iou_head={opt.llod_iou_head} (gain={opt.llod_iou_calib_gain})\n"
            )
            f.write(
                f"llod_loss: cls_loss_type={opt.cls_loss_type} "
                f"(vfl_alpha={opt.vfl_alpha}, gamma={opt.vfl_gamma}, pos_pow={opt.vfl_pos_power}, neg_floor={opt.vfl_neg_floor}) | "
                f"pos_conf_boost={opt.pos_conf_boost} | hard_neg_weight={opt.hard_neg_weight} | "
                f"cls_confusion_weight={opt.cls_confusion_weight} | loc_fp_iou_thresh={opt.loc_fp_iou_thresh} | "
                f"glare_neg_weight={opt.glare_neg_weight} | iou_head_weight={opt.iou_head_weight} | "
                f"nwd_weight={opt.nwd_weight} | small_box_boost={opt.small_box_boost}\n"
            )
            if opt.kd_teacher:
                f.write(
                    f"kd: teacher={os.path.basename(opt.kd_teacher)} | "
                    f"cwd={opt.kd_cwd_weight} (T={opt.kd_cwd_temp}, norm={opt.kd_cwd_norm}, lvls={opt.kd_cwd_levels or 'eq'}) | "
                    f"cls={opt.kd_cls_weight} (fg_boost={opt.kd_cls_fg_boost}) | "
                    f"dfl={opt.kd_dfl_weight} (T={opt.kd_dfl_temp}, iou_gate={opt.kd_dfl_iou_gate}, conf_thr={opt.kd_dfl_conf_thr}) | "
                    f"box={opt.kd_box_weight} | bg_ignore={opt.kd_bg_ignore_thr}\n"
                )
            if opt.kd_rfdetr:
                f.write(
                    f"rfdetr_kd: teacher={os.path.basename(opt.kd_rfdetr)} | "
                    f"feat={opt.kd_rfdetr_feat_weight} (lvls={opt.kd_rfdetr_feat_levels}, fg_boost={opt.kd_rfdetr_fg_boost}) | "
                    f"cls={opt.kd_rfdetr_cls_weight} (conf_thr={opt.kd_rfdetr_conf_thr}, bg_w={opt.kd_rfdetr_bg_weight}) | "
                    f"box={opt.kd_rfdetr_box_weight} (box_conf_thr={opt.kd_rfdetr_box_conf_thr}) | "
                    f"clean_only={opt.kd_rfdetr_clean_only}\n"
                )
            if opt.pseudo_labels_json:
                f.write(
                    f"pseudo_labels: json={os.path.basename(opt.pseudo_labels_json)} | "
                    f"conf_thr={opt.pseudo_conf_thr} | iou_thr={opt.pseudo_iou_thr}\n"
                )
            f.write(
                f"ema: enabled={opt.ema} (decay={opt.ema_decay}, tau={opt.ema_tau}) | "
                f"multi_scale={opt.multi_scale} ({opt.ms_min}..{opt.ms_max}, step={opt.ms_step}) | "
                f"close_mosaic={opt.close_mosaic_epochs} | late_snapshots={opt.late_snapshots}\n"
            )
            f.write(
                f"mosaic: {opt.mosaic} | mixup: {opt.mixup} | gamma: {opt.gamma} "
                f"(per_img={opt.per_image_gamma}, {opt.start_gamma}..{opt.end_gamma}) | "
                f"lowlight_noise: {opt.lowlight_noise}\n\n"
            )
            f.write(
                f"| Epochs | Total Loss | Box | {aux_header} | Cls | Precision | Recall | mAP@0.50 | mAP@0.75 | mAP@50:95 | lr | Note |\n"
            )
            f.write("|---|---|---|---|---|---|---|---|---|---|---|---|\n")

    eval_device = f"cuda:{local_rank}" if opt.gpu_mode else "cpu"
    if opt.dataset == "exdark":
        val_label_dir = opt.data_valgt_exdark
        test_label_dir = (
            opt.data_testgt_exdark
            if os.path.exists(opt.data_testgt_exdark)
            else opt.data_valgt_exdark
        )
    elif opt.dataset == "darkface":
        val_label_dir = opt.data_valgt_darkface
        test_label_dir = (
            opt.data_testgt_darkface
            if os.path.exists(opt.data_testgt_darkface)
            else opt.data_valgt_darkface
        )
    elif opt.dataset == "voc":
        val_label_dir = opt.data_valgt_voc
        test_label_dir = opt.data_valgt_voc
    else:
        val_label_dir = opt.data_valgt_custom
        test_label_dir = opt.data_valgt_custom

    backbone_frozen = False
    if opt.freeze_epochs > 0 and start_epoch < opt.freeze_epochs:
        sync_backbone_freeze_state(False, local_rank)
        backbone_frozen = True
        if is_master():
            print(
                f"===> [Staged Fine-Tuning] Đóng băng Backbone (giữ BN eval) trong "
                f"{opt.freeze_epochs} epochs đầu (đến epoch {opt.freeze_epochs})."
            )
    elif not opt.freeze_backbone_bn and opt.unfreeze_bn_momentum > 0:
        set_backbone_bn_momentum(model, opt.unfreeze_bn_momentum)
        if is_master() and opt.freeze_epochs > 0 and start_epoch >= opt.freeze_epochs:
            print(
                f"===> [Stage 2 Unfreeze] Bắt đầu từ epoch {start_epoch + 1} với toàn bộ Backbone mở khóa "
                f"(bb_lr_mult={opt.backbone_lr_mult}, freeze_bb_bn={opt.freeze_backbone_bn}, "
                f"unfreeze_bn_mom={opt.unfreeze_bn_momentum}, warmup={opt.unfreeze_warmup_epochs} ep)."
            )

    def run_val_eval(eval_net, desc_prefix: str = "Evaluating Validation Set"):
        output_folder = f"{opt.dataset}_preds/"
        pred_save_dir = os.path.join(opt.val_folder, output_folder)
        if dist.is_initialized() and get_world_size() > 1:
            for buf in eval_net.buffers():
                dist.broadcast(buf, src=0)
        local_preds = eval(
            model=eval_net,
            testing_data_loader=testing_data_loader,
            model_path=None,
            output_folder=pred_save_dir,
            class_names=class_names,
            device=eval_device,
            conf_thres=opt.conf_thres,
            iou_thres=opt.iou_thres,
            max_det=opt.max_det,
            half=(opt.amp and opt.gpu_mode),
            save_txt=False,
            return_preds=True,
            verbose=is_master(),
            desc=f"{desc_prefix} (DDP x{get_world_size()})",
        )
        if dist.is_initialized() and get_world_size() > 1:
            gathered_preds = [None for _ in range(get_world_size())]
            dist.all_gather_object(gathered_preds, local_preds)
            merged_preds = {}
            if is_master():
                for part in gathered_preds:
                    if part:
                        merged_preds.update(part)
        else:
            merged_preds = local_preds
        if is_master():
            return metrics(
                pred_dir=pred_save_dir,
                label_dir=val_label_dir,
                class_names=class_names,
                dataset_type=opt.dataset,
                conf_thres=opt.conf_thres,
                in_memory_preds=merged_preds,
            )
        return None

    if opt.eval_epoch0 and start_epoch == 0:
        eval_net0 = ema.ema if (ema is not None) else get_model_module(model)
        res0 = run_val_eval(eval_net0, desc_prefix="Evaluating Epoch 0 (Zero-Shot Init)")
        if is_master() and res0 is not None:
            with open(metrics_md_path, "a", encoding="utf-8") as f:
                f.write(
                    f"| 0 | - | - | - | - | "
                    f"{res0['mean_precision']:.4f} | {res0['mean_recall']:.4f} | "
                    f"{res0['mAP50']:.4f} | {res0['mAP75']:.4f} | {res0['mAP50_95']:.4f} | "
                    f"{opt.lr:.8f} | Epoch 0 (Zero-Shot Init) |\n"
                )
        if dist.is_initialized():
            dist.barrier()

    for epoch in range(start_epoch + 1, opt.nEpochs + 1):
        if backbone_frozen and epoch > opt.freeze_epochs:
            sync_backbone_freeze_state(True, local_rank)
            backbone_frozen = False
            if not opt.freeze_backbone_bn and opt.unfreeze_bn_momentum > 0:
                set_backbone_bn_momentum(model, opt.unfreeze_bn_momentum)
            if opt.unfreeze_isp_lr_mult > 0:
                _apply_unfreeze_isp_lr_mult(optimizer, scheduler, opt.unfreeze_isp_lr_mult)
            if is_master():
                bb_lr_now = next(
                    (pg["lr"] for pg in optimizer.param_groups if pg.get("tier") == "backbone"),
                    optimizer.param_groups[0]["lr"],
                )
                print(
                    f"===> [Epoch {epoch}] Mở khóa toàn bộ Backbone để fine-tune end-to-end "
                    f"(neck_lr={optimizer.param_groups[0]['lr']:.2e}, bb_lr={bb_lr_now:.2e}, "
                    f"bb_lr_mult={opt.backbone_lr_mult}, freeze_bb_bn={opt.freeze_backbone_bn}, "
                    f"unfreeze_bn_mom={opt.unfreeze_bn_momentum}, warmup={opt.unfreeze_warmup_epochs} ep)."
                )

        if (
            not backbone_frozen
            and opt.freeze_epochs > 0
            and opt.unfreeze_warmup_epochs > 0
            and opt.freeze_epochs < epoch <= opt.freeze_epochs + opt.unfreeze_warmup_epochs
        ):
            ramp = float(epoch - opt.freeze_epochs) / float(opt.unfreeze_warmup_epochs + 1)
            for pg in optimizer.param_groups:
                if pg.get("tier") == "backbone":
                    pg["lr"] = pg["lr"] * ramp

        current_lr = optimizer.param_groups[0]["lr"]
        epoch_loss, pic_num, detailed_losses = train(
            epoch, local_rank, backbone_frozen=backbone_frozen
        )
        scheduler.step()
        if hasattr(criterion, "update"):
            criterion.update()

        in_late_phase = epoch > max(1, opt.nEpochs - opt.close_mosaic_epochs)
        snap_interval = opt.late_snapshots if (in_late_phase and opt.late_snapshots > 0) else opt.snapshots
        if (epoch % snap_interval == 0) or (epoch == opt.nEpochs):
            if opt.save_all_snapshots:
                checkpoint(epoch, lr=current_lr)
            last_model_path = checkpoint(epoch, lr=current_lr, tag="last")

            eval_net = ema.ema if (ema is not None) else get_model_module(model)
            results = run_val_eval(
                eval_net,
                desc_prefix="Evaluating Validation Set (EMA)" if (ema is not None) else "Evaluating Validation Set",
            )

            if is_master() and results is not None:
                cur_map50 = results["mAP50"]
                cur_map75 = results["mAP75"]
                cur_map50_95 = results["mAP50_95"]
                cur_fitness = 0.10 * cur_map50 + 0.90 * cur_map50_95
                cur_p = results["mean_precision"]
                cur_r = results["mean_recall"]

                map50_history.append(cur_map50)
                map75_history.append(cur_map75)
                map50_95_history.append(cur_map50_95)

                note_list = []
                if cur_p > best_precision:
                    best_precision = cur_p
                    checkpoint(epoch, lr=current_lr, tag="best_Precision")
                    note_list.append("Best Precision")
                if cur_r > best_recall:
                    best_recall = cur_r
                    checkpoint(epoch, lr=current_lr, tag="best_Recall")
                    note_list.append("Best Recall")
                if cur_map50 > best_map50:
                    best_map50 = cur_map50
                    best_model_path = checkpoint(epoch, lr=current_lr, tag="best_mAP50")
                    note_list.append("Best mAP@0.50")
                if cur_map75 > best_map75:
                    best_map75 = cur_map75
                    checkpoint(epoch, lr=current_lr, tag="best_mAP75")
                    note_list.append("Best mAP@0.75")
                if cur_map50_95 > best_map50_95:
                    best_map50_95 = cur_map50_95
                    checkpoint(epoch, lr=current_lr, tag="best_mAP50_95")
                    note_list.append("Best mAP@50:95")
                if cur_fitness > best_fitness:
                    best_fitness = cur_fitness
                    best_fitness_path = checkpoint(epoch, lr=current_lr, tag="best_fitness")
                    note_list.append("Best Fitness")
                note_str = ", ".join(note_list) if note_list else "-"

                with open(metrics_md_path, "a", encoding="utf-8") as f:
                    f.write(
                        f"| {epoch} | {detailed_losses['total']:.4f} | {detailed_losses['box']:.4f} | "
                        f"{detailed_losses['obj']:.4f} | {detailed_losses['cls']:.4f} | "
                        f"{cur_p:.4f} | {cur_r:.4f} | {cur_map50:.4f} | {cur_map75:.4f} | "
                        f"{cur_map50_95:.4f} | {current_lr:.8f} | {note_str} |\n"
                    )

            if dist.is_initialized():
                dist.barrier()
            if opt.gpu_mode:
                torch.cuda.empty_cache()

    # Tự động đánh giá tập TEST bằng checkpoint tốt nhất trên rank 0 sau khi kết thúc huấn luyện
    if is_master():
        final_ckpt = (
            best_fitness_path
            if (best_fitness_path and os.path.exists(best_fitness_path))
            else (
                best_model_path
                if (best_model_path and os.path.exists(best_model_path))
                else last_model_path
            )
        )
        if final_ckpt and os.path.exists(final_ckpt):
            print("\n" + "=" * 95)
            print(f"===> [Final Test] Tự động đánh giá tập TEST với weight tốt nhất: {final_ckpt}")
            print("=" * 95)
            test_pred_dir = os.path.join(opt.val_folder, f"{opt.dataset}_test_preds")

            # 1. Xuất dự đoán trên tập Test qua eval.py
            test_preds = eval(
                model=get_model_module(model),
                testing_data_loader=final_test_data_loader,
                model_path=final_ckpt,
                output_folder=test_pred_dir,
                class_names=class_names,
                device=eval_device,
                conf_thres=opt.conf_thres,
                iou_thres=opt.iou_thres,
                max_det=opt.max_det,
                half=(opt.amp and opt.gpu_mode),
                save_txt=True,
                return_preds=True,
                desc="Testing on Test Set (Best Weight, Rank 0)",
            )

            # 2. Tính toán metrics trên tập Test qua measure.py
            test_results = metrics(
                pred_dir=test_pred_dir,
                label_dir=test_label_dir,
                class_names=class_names,
                dataset_type=opt.dataset,
                conf_thres=opt.conf_thres,
                in_memory_preds=test_preds,
            )
            t_map50 = test_results["mAP50"]
            t_map75 = test_results["mAP75"]
            t_map50_95 = test_results["mAP50_95"]
            t_p = test_results["mean_precision"]
            t_r = test_results["mean_recall"]
            with open(metrics_md_path, "a", encoding="utf-8") as f:
                f.write(
                    f"| **Test (Best)** | - | - | - | - | "
                    f"**{t_p:.4f}** | **{t_r:.4f}** | **{t_map50:.4f}** | **{t_map75:.4f}** | "
                    f"**{t_map50_95:.4f}** | - | `{os.path.basename(final_ckpt)}` |\n"
                )

    if dist.is_initialized():
        dist.barrier()
        dist.destroy_process_group()
