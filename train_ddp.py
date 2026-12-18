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
from eval import eval
from loss.losses import *
from measure import VOC_CLASSES, metrics
from net import (
    L2SPAnchor,
    ModelEMA,
    PerImageMarginBNTracker,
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
    # Thêm rank vào seed để mỗi GPU có chuỗi ngẫu nhiên riêng cho augmentation nhưng có thể tái lập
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
    cudnn.benchmark = True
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
        if getattr(raw_model, "input_adapter", None) is not None:
            adapted_t = raw_model.input_adapter(img_tensor[0:1])
            adapted_np = (
                (adapted_t[0].detach().cpu().numpy().transpose(1, 2, 0) * 255.0)
                .clip(0, 255)
                .astype(np.uint8)
            )
            cv2.imwrite(
                os.path.join(save_dir, "adapted.png"),
                cv2.cvtColor(adapted_np, cv2.COLOR_RGB2BGR),
            )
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


def _get_backbone_layers_split(raw_net: torch.nn.Module, unfreeze_from_layer: int = 0):
    """Return `(frozen_layers, unfrozen_layers)` lists for partial backbone unfreezing."""
    u = max(0, int(unfreeze_from_layer))
    if hasattr(raw_net, "backbone"):
        bb = raw_net.backbone
        entries = [
            (0, getattr(bb, "stem", None)),
            (1, getattr(bb, "stage1", None)),
            (3, getattr(bb, "stage2", None)),
            (5, getattr(bb, "stage3", None)),
            (7, getattr(bb, "stage4", None)),
        ]
        entries = [(idx, mod) for idx, mod in entries if mod is not None]
        if not entries:
            return [], [bb]
        frozen = [mod for idx, mod in entries if idx < u]
        unfrozen = [mod for idx, mod in entries if idx >= u]
        return frozen, unfrozen
    if hasattr(raw_net, "model") and isinstance(raw_net.model, torch.nn.Sequential):
        n_backbone = (
            len(raw_net.yaml["backbone"])
            if hasattr(raw_net, "yaml") and isinstance(raw_net.yaml, dict) and "backbone" in raw_net.yaml
            else 11
        )
        u_clamped = min(u, n_backbone)
        return list(raw_net.model[:u_clamped]), list(raw_net.model[u_clamped:n_backbone])
    return [], []


def set_backbone_trainable(
    net: torch.nn.Module, trainable: bool, unfreeze_from_layer: int = 0
) -> None:
    """
    Freeze or selectively unfreeze pretrained backbone parameters for staged fine-tuning.
    Always keeps newly added modules (`is_new_module=True`) trainable so they learn
    from epoch 1 while pretrained backbone weights are protected.
    """
    raw_net = get_model_module(net)
    if not trainable:
        target = _get_backbone_target(raw_net)
        if target is None:
            return
        for p in target.parameters():
            p.requires_grad = False
        for mod in target.modules():
            if getattr(mod, "is_new_module", False):
                for p in mod.parameters():
                    p.requires_grad = True
        return

    frozen_layers, unfrozen_layers = _get_backbone_layers_split(
        raw_net, unfreeze_from_layer=unfreeze_from_layer
    )
    for layer in frozen_layers:
        for p in layer.parameters():
            p.requires_grad = False
        for mod in layer.modules():
            if getattr(mod, "is_new_module", False):
                for p in mod.parameters():
                    p.requires_grad = True
    for layer in unfrozen_layers:
        for p in layer.parameters():
            p.requires_grad = True


def keep_frozen_backbone_bn_eval(
    net: torch.nn.Module,
    freeze_bn: bool,
    unfreeze_from_layer: int = 0,
    unfreeze_bn_momentum: float = 0.01,
) -> None:
    """
    Lock BatchNorm running stats inside frozen backbone layers, and optionally apply
    slow BN momentum on unfrozen deep backbone layers when `freeze_bn` is False.
    """
    raw_net = get_model_module(net)
    target = _get_backbone_target(raw_net)
    if target is None:
        return

    def _lock_bn_eval(root: torch.nn.Module) -> None:
        new_bn_ids = set()
        for mod in root.modules():
            if getattr(mod, "is_new_module", False):
                for sub in mod.modules():
                    if isinstance(sub, torch.nn.modules.batchnorm._BatchNorm):
                        new_bn_ids.add(id(sub))
        for mod in root.modules():
            if isinstance(mod, torch.nn.modules.batchnorm._BatchNorm) and id(mod) not in new_bn_ids:
                mod.eval()

    if freeze_bn:
        _lock_bn_eval(target)
        return

    frozen_layers, unfrozen_layers = _get_backbone_layers_split(
        raw_net, unfreeze_from_layer=unfreeze_from_layer
    )
    for layer in frozen_layers:
        _lock_bn_eval(layer)
    if unfreeze_bn_momentum > 0:
        for layer in unfrozen_layers:
            for mod in layer.modules():
                if isinstance(mod, torch.nn.modules.batchnorm._BatchNorm):
                    mod.momentum = float(unfreeze_bn_momentum)


def wrap_ddp(net: torch.nn.Module, local_rank: int) -> torch.nn.Module:
    """Wrap a model with DistributedDataParallel when distributed training is initialized."""
    if not dist.is_initialized():
        return net
    ddp_kwargs = {"device_ids": [local_rank], "output_device": local_rank} if opt.gpu_mode else {}
    return DDP(net, find_unused_parameters=False, **ddp_kwargs)


def sync_backbone_freeze_state(
    trainable: bool, local_rank: int, unfreeze_from_layer: int = 0
) -> None:
    """Toggle backbone trainability and refresh DDP buckets safely across ranks."""
    global model
    raw_net = get_model_module(model)
    set_backbone_trainable(raw_net, trainable, unfreeze_from_layer=unfreeze_from_layer)
    if dist.is_initialized():
        model = None
        dist.barrier()
        model = wrap_ddp(raw_net, local_rank)


def train(epoch: int, local_rank: int, backbone_frozen: bool = False):
    model.train()
    keep_frozen_backbone_bn_eval(
        model,
        backbone_frozen or opt.freeze_backbone_bn,
        unfreeze_from_layer=opt.unfreeze_from_layer,
        unfreeze_bn_momentum=opt.unfreeze_bn_momentum,
    )
    raw_net = get_model_module(model)
    adapter = getattr(raw_net, "input_adapter", None)
    if bn_align_tracker is not None:
        bn_align_tracker.active = bool(
            adapter is not None
            and opt.bn_align_weight > 0
            and (
                backbone_frozen
                or opt.freeze_backbone_bn
                or opt.unfreeze_from_layer >= opt.bn_align_layers
            )
            and bn_align_tracker.num_hooks > 0
        )

    device = torch.device(f"cuda:{local_rank}" if (opt.gpu_mode and torch.cuda.is_available()) else "cpu")
    loss_items_acc = torch.zeros(3, device=device)
    loss_items_last10 = torch.zeros(3, device=device)
    pic_cnt = 0
    pic_last_10 = 0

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

    for batch in data_iterator:
        imgs, targets, paths, shapes = batch[0], batch[1], batch[2], batch[3]
        if opt.gpu_mode:
            imgs = imgs.cuda(local_rank, non_blocking=True)
            targets = targets.cuda(local_rank, non_blocking=True)
        if imgs.dtype == torch.uint8:
            imgs = imgs.float().div_(255.0)

        optimizer.zero_grad(set_to_none=True)

        if opt.amp and opt.gpu_mode:
            with torch.amp.autocast("cuda"):
                preds = model(imgs)
                loss, loss_items = criterion(preds, targets)
                if adapter is not None:
                    reg_loss = adapter.pop_reg_loss()
                    if reg_loss is not None and opt.adapter_reg_weight > 0:
                        loss = loss + opt.adapter_reg_weight * reg_loss
                    edge_loss = adapter.pop_edge_loss()
                    if edge_loss is not None and opt.adapter_edge_weight > 0:
                        loss = loss + opt.adapter_edge_weight * edge_loss
                if bn_align_tracker is not None:
                    bn_loss = bn_align_tracker.pop_loss()
                    if bn_loss is not None and opt.bn_align_weight > 0:
                        loss = loss + opt.bn_align_weight * bn_loss
                if not backbone_frozen and l2sp_anchor is not None and opt.l2sp_weight > 0:
                    l2sp_loss = l2sp_anchor.compute_loss(device)
                    if l2sp_loss is not None:
                        loss = loss + opt.l2sp_weight * l2sp_loss
                # Nhân với world_size để bù lại việc DDP lấy trung bình gradient giữa các GPU
                loss = loss * get_world_size()
            scaler.scale(loss).backward()
            if opt.grad_clip:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=10.0, norm_type=2)
            scaler.step(optimizer)
            scaler.update()
        else:
            preds = model(imgs)
            loss, loss_items = criterion(preds, targets)
            if adapter is not None:
                reg_loss = adapter.pop_reg_loss()
                if reg_loss is not None and opt.adapter_reg_weight > 0:
                    loss = loss + opt.adapter_reg_weight * reg_loss
                edge_loss = adapter.pop_edge_loss()
                if edge_loss is not None and opt.adapter_edge_weight > 0:
                    loss = loss + opt.adapter_edge_weight * edge_loss
            if bn_align_tracker is not None:
                bn_loss = bn_align_tracker.pop_loss()
                if bn_loss is not None and opt.bn_align_weight > 0:
                    loss = loss + opt.bn_align_weight * bn_loss
            if not backbone_frozen and l2sp_anchor is not None and opt.l2sp_weight > 0:
                l2sp_loss = l2sp_anchor.compute_loss(device)
                if l2sp_loss is not None:
                    loss = loss + opt.l2sp_weight * l2sp_loss
            loss = loss * get_world_size()
            loss.backward()
            if opt.grad_clip:
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=10.0, norm_type=2)
            optimizer.step()

        if ema is not None:
            ema.update(model)

        loss_items_acc += loss_items
        loss_items_last10 += loss_items
        iter_cnt += 1
        pic_cnt += 1
        pic_last_10 += 1

        if is_master() and hasattr(data_iterator, "set_postfix") and (iter_cnt % 10 == 0 or iter_cnt == train_len):
            lbox_avg, lobj_avg, lcls_avg = (loss_items_acc / pic_cnt).detach().cpu().tolist()
            data_iterator.set_postfix(
                {
                    "Total": f"{lbox_avg + lobj_avg + lcls_avg:.4f}",
                    "Box": f"{lbox_avg:.4f}",
                    aux_label: f"{lobj_avg:.4f}",
                    "Cls": f"{lcls_avg:.4f}",
                    "lr": f"{optimizer.param_groups[0]['lr']:.6f}",
                }
            )

        if iter_cnt == train_len and is_master():
            lbox_avg, lobj_avg, lcls_avg = (loss_items_acc / max(1, pic_cnt)).detach().cpu().tolist()
            last10_avg = (loss_items_last10.sum() / max(1, pic_last_10)).item()
            print(
                "===> Epoch[{}]: Total Loss: {:.4f} || Box: {:.4f} | {}: {:.4f} | Cls: {:.4f} || lr={:.8f}.".format(
                    epoch,
                    last10_avg,
                    lbox_avg,
                    aux_label,
                    lobj_avg,
                    lcls_avg,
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

    if bn_align_tracker is not None:
        bn_align_tracker.active = False
        bn_align_tracker.pop_loss()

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
    val_workers = 0 if os.name == "nt" else min(2, max(1, opt.threads))
    eval_batch_size = max(1, opt.batchSize * 2)

    training_data_loader = _build_train_loader(train_set)

    # Khi dùng DDP, sử dụng DistributedSampler cho val để chia đều tải cho các GPU
    if dist.is_initialized():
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


def _build_train_loader(train_set):
    """Build the training DataLoader so closing Mosaic/MixUp/Copy-Paste rebuilds persistent workers."""
    pin_memory = opt.gpu_mode and torch.cuda.is_available()
    use_persistent = opt.threads > 0
    prefetch = 2 if opt.threads > 0 else None
    if dist.is_initialized():
        train_sampler = DistributedSampler(train_set, shuffle=opt.shuffle)
        return DataLoader(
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
    return DataLoader(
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


def build_model(local_rank: int, num_classes: int):
    if is_master():
        print(
            f"===> Building model: {opt.model} (num_classes={num_classes}, modular={opt.modular})"
        )
    cfg_path = opt.cfg if (opt.cfg and os.path.exists(opt.cfg)) else None
    net = build_yolo_model(
        model_name=opt.model,
        num_classes=num_classes,
        in_channels=3,
        cfg=cfg_path,
        modular=opt.modular,
        end2end=opt.end2end,
        use_input_adapter=opt.use_input_adapter,
        adapter_init_std=opt.adapter_init_std,
        neck_dropout=opt.neck_dropout,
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
        loaded_ckpt = load_yolo_checkpoint(
            net, ckpt_path, model_name=opt.model, verbose=is_master()
        )
        if dist.is_initialized() and is_master():
            dist.barrier()
        if is_resume:
            checkpoint_data = loaded_ckpt

    # Đồng bộ BatchNorm và bọc model bằng DistributedDataParallel khi chạy đa GPU
    if dist.is_initialized():
        # if get_world_size() > 1:
        #     net = torch.nn.SyncBatchNorm.convert_sync_batchnorm(net).to(local_rank)
        if is_master():
            print(f"===> Sử dụng DistributedDataParallel (DDP) trên {get_world_size()} GPUs!")
        net = wrap_ddp(net, local_rank)

    return net, checkpoint_data


def make_scheduler(lr=None):
    train_lr = lr if lr is not None else opt.lr
    optimizer = smart_optimizer(
        model,
        name=opt.optimizer,
        lr=train_lr,
        momentum=opt.momentum,
        decay=opt.weight_decay,
        verbose=is_master(),
        adapter_lr_mult=opt.adapter_lr_mult,
        backbone_lr_mult=opt.backbone_lr_mult,
    )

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

    optimizer, scheduler = make_scheduler(lr=resume_lr)

    if (
        checkpoint_data is not None
        and isinstance(checkpoint_data, dict)
        and "optimizer" in checkpoint_data
        and (opt.start_epoch > 0 or opt.resume)
    ):
        try:
            optimizer.load_state_dict(checkpoint_data["optimizer"])
            target_lr = resume_lr if resume_lr is not None else opt.lr
            for param_group in optimizer.param_groups:
                param_group["lr"] = target_lr
            if is_master():
                print("===> Đã khôi phục trạng thái optimizer từ checkpoint")
        except Exception as e:
            if is_master():
                print(f"===> Không thể nạp trạng thái optimizer ({e}), sử dụng optimizer mới")

    criterion = init_loss()
    scaler = torch.amp.GradScaler("cuda", enabled=(opt.amp and opt.gpu_mode))
    ema = ModelEMA(model) if opt.ema else None
    has_pretrained = bool(
        opt.pretrained and str(opt.pretrained).lower() not in {"none", "false", "no", ""}
    )
    l2sp_anchor = (
        L2SPAnchor(model) if (opt.l2sp_weight > 0 and has_pretrained) else None
    )
    if is_master() and l2sp_anchor is not None and l2sp_anchor.num_tensors > 0:
        print(
            f"===> [L2-SP] Anchored {l2sp_anchor.num_tensors} backbone weights to COCO pretrained values "
            f"(l2sp_weight={opt.l2sp_weight}, unfreeze_from_layer={opt.unfreeze_from_layer})"
        )
    bn_align_tracker = (
        PerImageMarginBNTracker(
            model,
            num_layers=opt.bn_align_layers,
            margin=opt.bn_align_margin,
        )
        if getattr(get_model_module(model), "input_adapter", None) is not None
        else None
    )
    if is_master() and bn_align_tracker is not None and bn_align_tracker.num_hooks > 0:
        print(
            f"===> [InputAdapter] PerImageMarginBNTracker active hooks={bn_align_tracker.num_hooks} "
            f"(layers={opt.bn_align_layers}, margin={opt.bn_align_margin}, weight={opt.bn_align_weight})"
        )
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
    best_model_path = None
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
            f.write(f"batch size (per GPU): {opt.batchSize}\n")
            f.write(f"img size: {opt.imgSize}\n")
            f.write(f"iou_type: {opt.iou_type}\n")
            f.write(f"box_weight: {opt.box_weight}\n")
            f.write(f"obj_weight: {opt.obj_weight} | dfl_weight: {opt.dfl_weight}\n")
            f.write(f"cls_weight: {opt.cls_weight}\n")
            f.write(
                f"neg_margin: {opt.neg_margin} | neg_gamma: {opt.neg_gamma} | "
                f"neg_blur_tau: {opt.neg_blur_tau} (alpha={opt.neg_blur_alpha}, warmup={opt.blur_warmup_epochs})\n"
            )
            f.write(
                f"staged_finetune: freeze_epochs={opt.freeze_epochs} "
                f"(freeze_bb_bn={opt.freeze_backbone_bn}, unfreeze_from={opt.unfreeze_from_layer}, "
                f"unfreeze_warmup={opt.unfreeze_warmup_epochs}, bb_lr_mult={opt.backbone_lr_mult}, "
                f"unfreeze_bn_mom={opt.unfreeze_bn_momentum}, l2sp_w={opt.l2sp_weight}, neck_drop={opt.neck_dropout})\n"
            )
            f.write(
                f"input_adapter: {type(getattr(get_model_module(model), 'input_adapter', None)).__name__} "
                f"(enabled={opt.use_input_adapter}, init_std={opt.adapter_init_std}, lr_mult={opt.adapter_lr_mult}, "
                f"reg_w={opt.adapter_reg_weight}, edge_w={opt.adapter_edge_weight}, "
                f"bn_w={opt.bn_align_weight}, bn_margin={opt.bn_align_margin}, bn_layers={opt.bn_align_layers})\n"
            )
            f.write(
                f"mosaic: {opt.mosaic} (close_mosaic={opt.close_mosaic}) | mixup: {opt.mixup} | "
                f"copy_paste: {opt.copy_paste} | gamma: {opt.gamma} | "
                f"dark_aug: p={opt.dark_aug_prob} (gamma=[{opt.dark_gamma_min}, {opt.dark_gamma_max}], noise={opt.dark_noise_std})\n\n"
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

    for epoch in range(start_epoch + 1, opt.nEpochs + 1):
        if backbone_frozen and epoch > opt.freeze_epochs:
            sync_backbone_freeze_state(
                True, local_rank, unfreeze_from_layer=opt.unfreeze_from_layer
            )
            backbone_frozen = False
            if is_master():
                print(
                    f"===> [Epoch {epoch}] Mở khóa Backbone từ layer {opt.unfreeze_from_layer} "
                    f"(freeze_bb_bn={opt.freeze_backbone_bn}, bn_mom={opt.unfreeze_bn_momentum}, "
                    f"bb_lr_mult={opt.backbone_lr_mult}, l2sp={opt.l2sp_weight}, warmup={opt.unfreeze_warmup_epochs} ep)."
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
        close_m = max(0, int(opt.close_mosaic))
        if close_m > 0 and epoch > max(1, opt.nEpochs - close_m):
            ds = getattr(training_data_loader, "dataset", None)
            if ds is not None and (
                getattr(ds, "mosaic", False)
                or getattr(ds, "copy_paste", False)
                or getattr(ds, "mixup_enabled", False)
            ):
                ds.mosaic = False
                if hasattr(ds, "copy_paste"):
                    ds.copy_paste = False
                if hasattr(ds, "mixup_enabled"):
                    ds.mixup_enabled = False
                if is_master():
                    print(
                        f"===> [Epoch {epoch}] Closing Mosaic / MixUp / Copy-Paste and rebuilding DataLoader workers "
                        f"(final {close_m} epochs)."
                    )
                old_loader = training_data_loader
                training_data_loader = _build_train_loader(ds)
                del old_loader

        epoch_loss, pic_num, detailed_losses = train(
            epoch, local_rank, backbone_frozen=backbone_frozen
        )
        scheduler.step()
        if hasattr(criterion, "update"):
            criterion.update()

        if epoch % opt.snapshots == 0 or epoch == opt.nEpochs:
            model_out_path = checkpoint(epoch, lr=current_lr)
            last_model_path = model_out_path

            output_folder = f"{opt.dataset}_preds/"
            pred_save_dir = os.path.join(opt.val_folder, output_folder)
            eval_net = ema.ema if (ema is not None) else get_model_module(model)

            # Đồng bộ buffers (running_mean, running_var) từ Rank 0 sang các GPU trước khi chạy Eval song song
            if dist.is_initialized() and get_world_size() > 1:
                for buf in eval_net.buffers():
                    dist.broadcast(buf, src=0)

            # 1. Chạy suy luận song song trên TẤT CẢ các GPU với FP16 (autocast) và lưu kết quả trong RAM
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
                desc=(
                    f"Evaluating Validation Set (EMA, DDP x{get_world_size()})"
                    if (ema is not None)
                    else f"Evaluating Validation Set (DDP x{get_world_size()})"
                ),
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

            # 2. Rank 0 tính toán và hiển thị các chỉ số đánh giá trực tiếp từ RAM qua measure.py
            if is_master():
                results = metrics(
                    pred_dir=pred_save_dir,
                    label_dir=val_label_dir,
                    class_names=class_names,
                    dataset_type=opt.dataset,
                    conf_thres=opt.conf_thres,
                    in_memory_preds=merged_preds,
                )

                cur_map50 = results["mAP50"]
                cur_map75 = results["mAP75"]
                cur_map50_95 = results["mAP50_95"]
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
            best_model_path
            if (best_model_path and os.path.exists(best_model_path))
            else last_model_path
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
