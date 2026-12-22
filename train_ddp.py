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
from typing import Optional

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
from eval import eval, package_best_artifacts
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
from net.Yolov11.utils import FrozenBNAlignmentTracker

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


def train(epoch: int, local_rank: int, backbone_frozen: bool = False):
    model.train()
    keep_frozen_backbone_bn_eval(
        model,
        backbone_frozen=backbone_frozen,
        freeze_bb_bn=opt.freeze_backbone_bn,
        unfreeze_from_layer=opt.unfreeze_from_layer,
    )
    mosaic_closed = (opt.close_mosaic > 0) and (epoch > max(1, opt.nEpochs - opt.close_mosaic))
    if hasattr(training_data_loader, "dataset") and hasattr(training_data_loader.dataset, "mosaic"):
        if mosaic_closed and training_data_loader.dataset.mosaic:
            if is_master():
                print(
                    f"===> [Epoch {epoch}] Closing Mosaic (and dark-noise aug) across persistent workers "
                    f"for final {opt.close_mosaic} fine-tuning epochs."
                )
            training_data_loader.dataset.mosaic = False

    device = torch.device(f"cuda:{local_rank}" if (opt.gpu_mode and torch.cuda.is_available()) else "cpu")
    loss_items_acc = torch.zeros(3, device=device)
    loss_items_last10 = torch.zeros(3, device=device)
    aux_reg_acc = torch.zeros(4, device=device)  # [bn_align, tv, edge, l2sp]
    pic_cnt = 0
    pic_last_10 = 0
    raw_model = get_model_module(model)
    input_adapter = getattr(raw_model, "input_adapter", None)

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

        # Random gamma illumination curve (per-image or per-batch)
        if opt.gamma:
            if opt.per_image_gamma:
                g_low = float(opt.start_gamma) / 100.0
                g_high = float(opt.end_gamma) / 100.0
                gammas = torch.empty(
                    (imgs.shape[0], 1, 1, 1), device=imgs.device, dtype=imgs.dtype
                ).uniform_(g_low, g_high)
                imgs = imgs.clamp(1e-6, 1.0).pow(gammas)
            else:
                gamma = random.randint(opt.start_gamma, opt.end_gamma) / 100.0
                imgs = imgs.clamp(1e-6, 1.0) ** gamma

        # Dark-region heteroscedastic sensor noise augmentation (active while Mosaic is open)
        if (not mosaic_closed) and opt.dark_noise_prob > 0.0 and opt.dark_noise_sigma > 0.0:
            bs_img = imgs.shape[0]
            p_mask = (
                torch.rand((bs_img, 1, 1, 1), device=imgs.device) < float(opt.dark_noise_prob)
            ).to(imgs.dtype)
            if p_mask.any():
                luma = imgs.amax(dim=1, keepdim=True)
                dark_w = (1.0 - luma).clamp(0.0, 1.0)
                sigma = (
                    torch.empty((bs_img, 1, 1, 1), device=imgs.device, dtype=imgs.dtype).uniform_(0.25, 1.0)
                    * float(opt.dark_noise_sigma)
                )
                valid_m = (
                    input_adapter._detect_valid_mask(imgs.float()).to(imgs.dtype)
                    if input_adapter is not None and hasattr(input_adapter, "_detect_valid_mask")
                    else 1.0
                )
                noise = torch.randn_like(imgs) * sigma * (0.25 + 0.75 * dark_w) * p_mask * valid_m
                imgs = (imgs + noise).clamp(0.0, 1.0)

        optimizer.zero_grad(set_to_none=True)
        bn_align_loss = torch.zeros((), device=device, dtype=torch.float32)
        tv_loss = torch.zeros((), device=device, dtype=torch.float32)
        edge_loss = torch.zeros((), device=device, dtype=torch.float32)
        l2sp_loss = torch.zeros((), device=device, dtype=torch.float32)

        if opt.amp and opt.gpu_mode:
            with torch.amp.autocast("cuda"):
                if bn_align_tracker is not None:
                    bn_align_tracker.reset()
                    bn_align_tracker.active = True
                try:
                    preds = model(imgs)
                finally:
                    if bn_align_tracker is not None:
                        bn_align_tracker.active = False
                loss, loss_items = criterion(preds, targets)
                if bn_align_tracker is not None:
                    bn_align_loss = bn_align_tracker.compute_loss(device)
                    loss = loss + opt.bn_align_weight * bn_align_loss
                if input_adapter is not None:
                    popped_tv = input_adapter.pop_tv_loss()
                    if popped_tv is not None:
                        tv_loss = popped_tv
                        if opt.isp_tv_weight > 0:
                            loss = loss + opt.isp_tv_weight * tv_loss
                    popped_edge = input_adapter.pop_edge_loss()
                    if popped_edge is not None:
                        edge_loss = popped_edge
                        if opt.isp_edge_weight > 0:
                            loss = loss + opt.isp_edge_weight * edge_loss
                # Nhân với world_size để bù lại việc DDP lấy trung bình gradient giữa các GPU
                loss = loss * get_world_size()
            scaler.scale(loss).backward()
            if opt.grad_clip:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=10.0, norm_type=2)
            prev_scale = scaler.get_scale()
            scaler.step(optimizer)
            scaler.update()
            if (not backbone_frozen) and opt.l2sp_weight > 0.0 and l2sp_pairs and scaler.get_scale() >= prev_scale:
                bb_lr = _get_backbone_lr(optimizer)
                apply_decoupled_l2sp_step(l2sp_pairs, bb_lr, opt.l2sp_weight)
        else:
            if bn_align_tracker is not None:
                bn_align_tracker.reset()
                bn_align_tracker.active = True
            try:
                preds = model(imgs)
            finally:
                if bn_align_tracker is not None:
                    bn_align_tracker.active = False
            loss, loss_items = criterion(preds, targets)
            if bn_align_tracker is not None:
                bn_align_loss = bn_align_tracker.compute_loss(device)
                loss = loss + opt.bn_align_weight * bn_align_loss
            if input_adapter is not None:
                popped_tv = input_adapter.pop_tv_loss()
                if popped_tv is not None:
                    tv_loss = popped_tv
                    if opt.isp_tv_weight > 0:
                        loss = loss + opt.isp_tv_weight * tv_loss
                popped_edge = input_adapter.pop_edge_loss()
                if popped_edge is not None:
                    edge_loss = popped_edge
                    if opt.isp_edge_weight > 0:
                        loss = loss + opt.isp_edge_weight * edge_loss
            loss = loss * get_world_size()
            loss.backward()
            if opt.grad_clip:
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=10.0, norm_type=2)
            optimizer.step()
            if (not backbone_frozen) and opt.l2sp_weight > 0.0 and l2sp_pairs:
                bb_lr = _get_backbone_lr(optimizer)
                apply_decoupled_l2sp_step(l2sp_pairs, bb_lr, opt.l2sp_weight)

        if ema is not None:
            ema.update(model)

        if (not backbone_frozen) and opt.l2sp_weight > 0.0 and l2sp_pairs and ((iter_cnt + 1) % 10 == 0 or (iter_cnt + 1) == train_len):
            l2sp_loss = compute_l2sp_distance(l2sp_pairs, device)

        loss_items_acc += loss_items
        loss_items_last10 += loss_items
        aux_reg_acc[0] += bn_align_loss.detach()
        aux_reg_acc[1] += tv_loss.detach()
        aux_reg_acc[2] += edge_loss.detach()
        aux_reg_acc[3] = l2sp_loss.detach()
        iter_cnt += 1
        pic_cnt += 1
        pic_last_10 += 1

        if is_master() and hasattr(data_iterator, "set_postfix") and (iter_cnt % 10 == 0 or iter_cnt == train_len):
            lbox_avg, lobj_avg, lcls_avg = (loss_items_acc / pic_cnt).detach().cpu().tolist()
            postfix = {
                "Total": f"{lbox_avg + lobj_avg + lcls_avg:.4f}",
                "Box": f"{lbox_avg:.4f}",
                aux_label: f"{lobj_avg:.4f}",
                "Cls": f"{lcls_avg:.4f}",
                "lr": f"{optimizer.param_groups[0]['lr']:.6f}",
            }
            if (
                bn_align_tracker is not None
                or (input_adapter is not None and (opt.isp_tv_weight > 0 or opt.isp_edge_weight > 0))
                or (opt.l2sp_weight > 0 and l2sp_pairs)
            ):
                bna_avg, tv_avg, edge_avg = (aux_reg_acc[:3] / pic_cnt).detach().cpu().tolist()
                l2sp_cur = float(aux_reg_acc[3].item())
                if bn_align_tracker is not None:
                    postfix["BNal"] = f"{bna_avg:.3f}"
                if input_adapter is not None and opt.isp_tv_weight > 0:
                    postfix["TV"] = f"{tv_avg:.4f}"
                if input_adapter is not None and opt.isp_edge_weight > 0:
                    postfix["Edge"] = f"{edge_avg:.4f}"
                if opt.l2sp_weight > 0 and l2sp_pairs:
                    postfix["L2SP"] = f"{l2sp_cur:.3f}"
            data_iterator.set_postfix(postfix)

        if iter_cnt == train_len and is_master():
            lbox_avg, lobj_avg, lcls_avg = (loss_items_acc / max(1, pic_cnt)).detach().cpu().tolist()
            bna_avg, tv_avg, edge_avg = (aux_reg_acc[:3] / max(1, pic_cnt)).detach().cpu().tolist()
            l2sp_cur = float(aux_reg_acc[3].item())
            last10_avg = (loss_items_last10.sum() / max(1, pic_last_10)).item()
            aux_str = ""
            if (
                bn_align_tracker is not None
                or (input_adapter is not None and (opt.isp_tv_weight > 0 or opt.isp_edge_weight > 0))
                or (opt.l2sp_weight > 0 and l2sp_pairs)
            ):
                aux_str = f" | BNalign: {bna_avg:.4f} | TV: {tv_avg:.5f} | Edge: {edge_avg:.4f}"
                if opt.l2sp_weight > 0 and l2sp_pairs:
                    aux_str += f" | L2SP_dist: {l2sp_cur:.4f}"
            print(
                "===> Epoch[{}]: Total Loss: {:.4f} || Box: {:.4f} | {}: {:.4f} | Cls: {:.4f}{} || lr={:.8f}.".format(
                    epoch,
                    last10_avg,
                    lbox_avg,
                    aux_label,
                    lobj_avg,
                    lcls_avg,
                    aux_str,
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
    filename = "last.pth" if tag is None else f"{tag}.pth"
    model_out_path = os.path.join(opt.save_folder, filename)
    if not is_master():
        return model_out_path

    os.makedirs("./weights", exist_ok=True)
    os.makedirs(opt.save_folder, exist_ok=True)

    current_lr = lr if lr is not None else optimizer.param_groups[0]["lr"]
    raw_m = get_model_module(model)
    eval_m = ema.ema if (ema is not None) else raw_m
    p2n3_cfg = getattr(raw_m, "p2n3_cfg", None)
    cfg_rel = opt.cfg if opt.cfg else ""
    if tag is not None:
        checkpoint_dict = {
            "epoch": epoch,
            "model_name": opt.model,
            "cfg": cfg_rel,
            "num_classes": len(class_names),
            "p2n3_cfg": p2n3_cfg,
            "state_dict": eval_m.state_dict(),
            "lr": current_lr,
        }
    else:
        checkpoint_dict = {
            "epoch": epoch,
            "model_name": opt.model,
            "cfg": cfg_rel,
            "num_classes": len(class_names),
            "p2n3_cfg": p2n3_cfg,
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
    if is_master():
        print(
            f"===> Building model: {opt.model} (num_classes={num_classes}, modular={opt.modular}, "
            f"p2n3_illum={opt.use_p2n3_illum}, p2n3_edge={opt.use_p2n3_edge}, "
            f"p2n3_pan_fusion={opt.use_p2n3_pan_fusion}, "
            f"p2n3_phys_c2psa={opt.use_p2n3_phys_c2psa}, "
            f"p2n3_alpha={opt.p2n3_alpha_init})"
        )
    cfg_path = opt.cfg if (opt.cfg and os.path.exists(opt.cfg)) else None
    net = build_yolo_model(
        model_name=opt.model,
        num_classes=num_classes,
        in_channels=3,
        cfg=cfg_path,
        modular=opt.modular,
        end2end=opt.end2end,
        use_input_isp=opt.use_input_isp,
        isp_num_curves=opt.isp_num_curves,
        isp_max_ccm_delta=opt.isp_max_ccm_delta,
        use_p2n3_illum=opt.use_p2n3_illum,
        use_p2n3_edge=opt.use_p2n3_edge,
        use_p2n3_pan_fusion=opt.use_p2n3_pan_fusion,
        use_p2n3_phys_c2psa=opt.use_p2n3_phys_c2psa,
        p2n3_alpha_init=opt.p2n3_alpha_init,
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


def wrap_ddp(net: torch.nn.Module, local_rank: int) -> torch.nn.Module:
    """Wrap a model with DistributedDataParallel when distributed training is initialized."""
    if not dist.is_initialized():
        return net
    ddp_kwargs = {"device_ids": [local_rank], "output_device": local_rank} if opt.gpu_mode else {}
    return DDP(net, find_unused_parameters=False, **ddp_kwargs)


def _get_backbone_layers(raw_net: torch.nn.Module):
    """Return ordered list of pretrained backbone layer modules (L0..L10 for YOLOv11)."""
    if hasattr(raw_net, "backbone"):
        bb = raw_net.backbone
        layers = [getattr(bb, attr) for attr in ("stem", "stage1", "stage2", "stage3", "stage4") if hasattr(bb, attr)]
        return layers if layers else [bb]
    if hasattr(raw_net, "model") and isinstance(raw_net.model, torch.nn.Sequential):
        n_backbone = (
            len(raw_net.yaml["backbone"])
            if hasattr(raw_net, "yaml") and isinstance(raw_net.yaml, dict) and "backbone" in raw_net.yaml
            else 11
        )
        return list(raw_net.model[:n_backbone])
    return []


def _is_new_custom_module(mod: torch.nn.Module) -> bool:
    return bool(getattr(mod, "is_new_module", False)) or type(mod).__name__ in {
        "EdgeSAB",
        "SAB",
        "EdgeExtractor",
        "IGSCGA",
        "LateralP2N3IGSCGA",
        "AdaptiveISPInputAdapter",
        "GlareAwareC2PSAAdapter",
        "PANPhysicsGuidedFusion",
    }


def set_backbone_trainable(net: torch.nn.Module, trainable: bool, unfreeze_from_layer: int = 0) -> None:
    """
    Freeze or partially/fully unfreeze pretrained backbone parameters for staged fine-tuning.
    - When `trainable=False`: freezes all pretrained backbone layers (L0..L10).
    - When `trainable=True`: unfreezes backbone layers with index >= `unfreeze_from_layer`,
      keeping earlier layers `L0..L(unfreeze_from_layer-1)` permanently frozen to protect COCO features.
    - Always keeps newly added modules (`is_new_module=True`, `input_adapter`, `phys_c2psa`, etc.) trainable.
    """
    raw_net = get_model_module(net)
    layers = _get_backbone_layers(raw_net)
    if not layers:
        return
    start_idx = max(0, int(unfreeze_from_layer))
    for idx, layer in enumerate(layers):
        layer_trainable = bool(trainable) and (idx >= start_idx)
        for p in layer.parameters():
            p.requires_grad = layer_trainable
        if not layer_trainable:
            for mod in layer.modules():
                if _is_new_custom_module(mod):
                    for p in mod.parameters():
                        p.requires_grad = True

    for attr in ("edge_extractor", "input_adapter", "phys_c2psa", "pan_physics_fusion"):
        sub = getattr(raw_net, attr, None)
        if sub is not None:
            for p in sub.parameters():
                p.requires_grad = True


def _iter_pretrained_backbone_bns(
    net: torch.nn.Module,
    min_layer: int = 0,
    max_layer_exclusive: Optional[int] = None,
):
    raw_net = get_model_module(net)
    layers = _get_backbone_layers(raw_net)
    if not layers:
        return
    hi = len(layers) if max_layer_exclusive is None else min(len(layers), max(0, int(max_layer_exclusive)))
    lo = max(0, int(min_layer))
    for layer in layers[lo:hi]:
        new_bn_ids = set()
        for mod in layer.modules():
            if _is_new_custom_module(mod):
                for sub in mod.modules():
                    if isinstance(sub, torch.nn.modules.batchnorm._BatchNorm):
                        new_bn_ids.add(id(sub))
        for mod in layer.modules():
            if isinstance(mod, torch.nn.modules.batchnorm._BatchNorm) and id(mod) not in new_bn_ids:
                yield mod


def keep_frozen_backbone_bn_eval(
    net: torch.nn.Module,
    backbone_frozen: bool = False,
    freeze_bb_bn: bool = False,
    unfreeze_from_layer: int = 0,
) -> None:
    """Lock BatchNorm running stats inside frozen pretrained backbone layers."""
    if backbone_frozen or freeze_bb_bn:
        for mod in _iter_pretrained_backbone_bns(net, min_layer=0, max_layer_exclusive=None):
            mod.eval()
    elif unfreeze_from_layer > 0:
        for mod in _iter_pretrained_backbone_bns(net, min_layer=0, max_layer_exclusive=unfreeze_from_layer):
            mod.eval()


def set_backbone_bn_momentum(net: torch.nn.Module, momentum: float, unfreeze_from_layer: int = 0) -> None:
    """Set running-stat momentum for unfrozen pretrained backbone BatchNorm layers."""
    if momentum <= 0.0:
        return
    for mod in _iter_pretrained_backbone_bns(net, min_layer=max(0, int(unfreeze_from_layer))):
        mod.momentum = float(momentum)


def build_l2sp_anchors(net: torch.nn.Module, unfreeze_from_layer: int = 0):
    """
    Snapshot initial COCO pretrained Conv/Linear weight tensors for backbone layers
    `>= unfreeze_from_layer` to compute L2-SP regularization `0.5 * sum((w - w0)^2)`.
    """
    raw_net = get_model_module(net)
    layers = _get_backbone_layers(raw_net)
    if not layers:
        return []
    start_idx = max(0, int(unfreeze_from_layer))
    pairs = []
    seen_ids = set()
    for layer in layers[start_idx:]:
        new_ids = set()
        for mod in layer.modules():
            if _is_new_custom_module(mod):
                for p in mod.parameters():
                    new_ids.add(id(p))
        for mod in layer.modules():
            if isinstance(mod, (torch.nn.Conv2d, torch.nn.Linear)):
                w = getattr(mod, "weight", None)
                if isinstance(w, torch.nn.Parameter) and id(w) not in new_ids and id(w) not in seen_ids:
                    seen_ids.add(id(w))
                    pairs.append((w, w.detach().clone().float()))
    return pairs


def _get_backbone_lr(optimizer) -> float:
    for pg in optimizer.param_groups:
        if pg.get("tier") == "backbone":
            return float(pg["lr"])
    return float(optimizer.param_groups[0]["lr"])


@torch.no_grad()
def apply_decoupled_l2sp_step(l2sp_pairs, bb_lr: float, l2sp_weight: float) -> None:
    """
    Decoupled L2-SP (AdamW-SP) proximal anchor step toward initial COCO weights:
        w <- (1 - alpha) * w + alpha * w_coco,  where alpha = clamp(bb_lr * l2sp_weight, 0, 0.5).
    Scale-invariant to detection loss magnitude, batch size, world_size, and AMP GradScaler.
    """
    alpha = min(0.5, max(0.0, float(bb_lr) * float(l2sp_weight)))
    if alpha <= 0.0:
        return
    for p, p0 in l2sp_pairs:
        if p.requires_grad:
            p.data.lerp_(p0.to(device=p.device, dtype=p.dtype), alpha)


@torch.no_grad()
def compute_l2sp_distance(l2sp_pairs, device: torch.device) -> torch.Tensor:
    """Compute current L2-SP anchor distance `0.5 * sum(||w - w_coco||^2)` for telemetry."""
    acc = torch.zeros((), device=device, dtype=torch.float32)
    for p, p0 in l2sp_pairs:
        if p.requires_grad:
            acc = acc + (p.detach().float() - p0.to(device=p.device)).pow(2).sum()
    return 0.5 * acc


def sync_backbone_freeze_state(trainable: bool, local_rank: int, unfreeze_from_layer: int = 0) -> None:
    """Toggle backbone trainability and refresh DDP buckets safely across ranks."""
    global model
    raw_net = get_model_module(model)
    set_backbone_trainable(raw_net, trainable, unfreeze_from_layer=unfreeze_from_layer)
    if dist.is_initialized():
        model = None
        dist.barrier()
        model = wrap_ddp(raw_net, local_rank)


def _apply_unfreeze_isp_lr_mult(optimizer, scheduler, new_mult: float) -> None:
    """Optionally rescale `input_isp` LR multiplier once backbone unfreezes."""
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


def make_scheduler(lr=None):
    train_lr = lr if lr is not None else opt.lr
    optimizer = smart_optimizer(
        model,
        name=opt.optimizer,
        lr=train_lr,
        momentum=opt.momentum,
        decay=opt.weight_decay,
        isp_lr_mult=opt.isp_lr_mult,
        backbone_lr_mult=opt.backbone_lr_mult,
        verbose=is_master(),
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
        ckpt_lr = None
        if checkpoint_data is not None and isinstance(checkpoint_data, dict):
            ckpt_lr = checkpoint_data.get("lr", None)
            if opt.start_epoch == 0 and "epoch" in checkpoint_data:
                opt.start_epoch = int(checkpoint_data["epoch"])

        if opt.reset_lr:
            resume_lr = opt.lr
            if is_master():
                ckpt_lr_str = f"{ckpt_lr:.8f}" if ckpt_lr is not None else "None"
                print(
                    f"===> [Resume + reset_lr] Bỏ qua lr={ckpt_lr_str} & optimizer của checkpoint epoch_{opt.start_epoch}; "
                    f"khởi chạy Stage 2 với lr={resume_lr:.8f} (backbone_lr_mult={opt.backbone_lr_mult}, isp_lr_mult={opt.isp_lr_mult})"
                )
        elif ckpt_lr is not None:
            resume_lr = ckpt_lr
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
        not opt.reset_lr
        and checkpoint_data is not None
        and isinstance(checkpoint_data, dict)
        and "optimizer" in checkpoint_data
        and (opt.start_epoch > 0 or opt.resume)
    ):
        try:
            optimizer.load_state_dict(checkpoint_data["optimizer"])
            target_lr = resume_lr if resume_lr is not None else opt.lr
            for param_group in optimizer.param_groups:
                param_group["lr"] = target_lr * param_group.get("lr_mult", 1.0)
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

    has_pretrained = bool(
        opt.resume
        or opt.start_epoch > 0
        or (opt.pretrained and str(opt.pretrained).lower() not in {"none", "false", "no"})
    )
    l2sp_pairs = (
        build_l2sp_anchors(model, unfreeze_from_layer=opt.unfreeze_from_layer)
        if (opt.l2sp_weight > 0.0 and has_pretrained)
        else []
    )
    if l2sp_pairs and is_master():
        n_l2sp = sum(p.numel() for p, _ in l2sp_pairs)
        print(
            f"===> [L2-SP] Anchored {len(l2sp_pairs)} backbone weight tensors ({n_l2sp:,} params, "
            f"L{max(0, opt.unfreeze_from_layer)}..L10) to initial COCO weights (weight={opt.l2sp_weight})."
        )

    bn_align_tracker = (
        FrozenBNAlignmentTracker(model, num_layers=opt.bn_align_layers)
        if (opt.use_input_isp and opt.bn_align_weight > 0)
        else None
    )
    raw_input_adapter = getattr(get_model_module(model), "input_adapter", None)
    if raw_input_adapter is not None and is_master():
        isp_params = sum(p.numel() for p in raw_input_adapter.parameters())
        hooks_cnt = bn_align_tracker.num_hooks if bn_align_tracker is not None else 0
        print(
            f"===> [Input ISP] AdaptiveISPInputAdapter active (params={isp_params:,}, "
            f"curves={opt.isp_num_curves}, lr_mult={opt.isp_lr_mult}, "
            f"ccm_delta={opt.isp_max_ccm_delta}, tv_w={opt.isp_tv_weight}, "
            f"edge_w={opt.isp_edge_weight}, bn_align_w={opt.bn_align_weight}, "
            f"bn_hooks={hooks_cnt} across L0..L{max(0, opt.bn_align_layers - 1)})"
        )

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
            cfg_note = f", cfg={os.path.basename(opt.cfg)}" if opt.cfg else ""
            f.write(f"model: {opt.model} (modular={opt.modular}{cfg_note}, world_size={get_world_size()})\n")
            f.write(f"num_classes: {len(class_names)}\n")
            f.write(f"optimizer: {opt.optimizer}\n")
            f.write(f"lr: {init_lr}\n")
            f.write(f"batch size (per GPU): {opt.batchSize}\n")
            f.write(f"img size: {opt.imgSize}\n")
            f.write(f"iou_type: {opt.iou_type}\n")
            if opt.iou_type == "wiou":
                f.write(f"wiou_alpha: {opt.wiou_alpha} | wiou_delta: {opt.wiou_delta}\n")
            f.write(f"box_weight: {opt.box_weight}\n")
            f.write(f"obj_weight: {opt.obj_weight} | dfl_weight: {opt.dfl_weight}\n")
            f.write(
                f"cls_weight: {opt.cls_weight} | cls_pw: {opt.cls_pw} | "
                f"cls_iou_alpha: {opt.cls_iou_alpha} | label_smoothing: {opt.label_smoothing} | "
                f"rce_weight: {opt.rce_weight}\n"
            )
            f.write(
                f"neg_margin: {opt.neg_margin} | neg_gamma: {opt.neg_gamma} | "
                f"neg_blur_tau: {opt.neg_blur_tau} (alpha={opt.neg_blur_alpha}, warmup={opt.blur_warmup_epochs})\n"
            )
            f.write(
                f"staged_finetune: freeze_epochs={opt.freeze_epochs} "
                f"(unfreeze_from=L{max(0, opt.unfreeze_from_layer)}, freeze_bb_bn={opt.freeze_backbone_bn}, "
                f"unfreeze_warmup={opt.unfreeze_warmup_epochs}, unfreeze_bn_mom={opt.unfreeze_bn_momentum}, "
                f"bb_lr_mult={opt.backbone_lr_mult}, l2sp_w={opt.l2sp_weight}"
                f"{f', unfreeze_isp_mult={opt.unfreeze_isp_lr_mult}' if opt.unfreeze_isp_lr_mult > 0 else ''}"
                f"{', reset_lr=True' if opt.reset_lr else ''})\n"
            )
            f.write(
                f"input_isp: use={opt.use_input_isp} (curves={opt.isp_num_curves}, lr_mult={opt.isp_lr_mult}, "
                f"ccm_delta={opt.isp_max_ccm_delta}, bn_align_w={opt.bn_align_weight}, "
                f"layers={opt.bn_align_layers}, tv_w={opt.isp_tv_weight}, edge_w={opt.isp_edge_weight})\n"
            )
            f.write(
                f"p2n3_physics: illum={opt.use_p2n3_illum} | edge={opt.use_p2n3_edge} | "
                f"pan_fusion={opt.use_p2n3_pan_fusion} | phys_c2psa={opt.use_p2n3_phys_c2psa} | "
                f"alpha_init={opt.p2n3_alpha_init}\n"
            )
            f.write(
                f"mosaic: {opt.mosaic} (close={opt.close_mosaic}) | gamma: {opt.gamma} "
                f"(per_img={opt.per_image_gamma}) | dark_noise: p={opt.dark_noise_prob} "
                f"(sigma={opt.dark_noise_sigma}) | ema: {opt.ema} (decay={opt.ema_decay}, tau={opt.ema_tau})\n\n"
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
        sync_backbone_freeze_state(False, local_rank, unfreeze_from_layer=opt.unfreeze_from_layer)
        backbone_frozen = True
        if is_master():
            print(
                f"===> [Staged Fine-Tuning] Đóng băng Backbone (giữ BN eval) trong "
                f"{opt.freeze_epochs} epochs đầu (đến epoch {opt.freeze_epochs}; "
                f"Stage 2 sẽ mở từ L{max(0, opt.unfreeze_from_layer)}..L10)."
            )
    else:
        if opt.unfreeze_from_layer > 0:
            sync_backbone_freeze_state(True, local_rank, unfreeze_from_layer=opt.unfreeze_from_layer)
        if not opt.freeze_backbone_bn and opt.unfreeze_bn_momentum > 0:
            set_backbone_bn_momentum(model, opt.unfreeze_bn_momentum, unfreeze_from_layer=opt.unfreeze_from_layer)
        if opt.freeze_epochs > 0 and start_epoch >= opt.freeze_epochs and is_master():
            print(
                f"===> [Stage 2 Unfreeze] Bắt đầu từ epoch {start_epoch + 1} mở khóa Backbone từ "
                f"L{max(0, opt.unfreeze_from_layer)}..L10 (bb_lr_mult={opt.backbone_lr_mult}, "
                f"freeze_bb_bn={opt.freeze_backbone_bn}, unfreeze_bn_mom={opt.unfreeze_bn_momentum}, "
                f"warmup={opt.unfreeze_warmup_epochs} ep, l2sp={opt.l2sp_weight})."
            )

    for epoch in range(start_epoch + 1, opt.nEpochs + 1):
        if backbone_frozen and epoch > opt.freeze_epochs:
            sync_backbone_freeze_state(True, local_rank, unfreeze_from_layer=opt.unfreeze_from_layer)
            backbone_frozen = False
            if not opt.freeze_backbone_bn and opt.unfreeze_bn_momentum > 0:
                set_backbone_bn_momentum(model, opt.unfreeze_bn_momentum, unfreeze_from_layer=opt.unfreeze_from_layer)
            if opt.unfreeze_isp_lr_mult > 0:
                _apply_unfreeze_isp_lr_mult(optimizer, scheduler, opt.unfreeze_isp_lr_mult)
            if is_master():
                bb_lr_now = next(
                    (pg["lr"] for pg in optimizer.param_groups if pg.get("tier") == "backbone"),
                    optimizer.param_groups[0]["lr"],
                )
                print(
                    f"===> [Epoch {epoch}] Mở khóa Backbone từ L{max(0, opt.unfreeze_from_layer)}..L10 "
                    f"(neck_lr={optimizer.param_groups[0]['lr']:.2e}, bb_lr={bb_lr_now:.2e}, "
                    f"bb_lr_mult={opt.backbone_lr_mult}, freeze_bb_bn={opt.freeze_backbone_bn}, "
                    f"unfreeze_bn_mom={opt.unfreeze_bn_momentum}, warmup={opt.unfreeze_warmup_epochs} ep, "
                    f"l2sp={opt.l2sp_weight})."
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
                    note_list.append("Best Precision")
                if cur_r > best_recall:
                    best_recall = cur_r
                    note_list.append("Best Recall")
                if cur_map50 > best_map50:
                    best_map50 = cur_map50
                    checkpoint(epoch, lr=current_lr, tag="best_mAP50")
                    note_list.append("Best mAP@0.50")
                if cur_map75 > best_map75:
                    best_map75 = cur_map75
                    checkpoint(epoch, lr=current_lr, tag="best_mAP75")
                    note_list.append("Best mAP@0.75")
                if cur_map50_95 > best_map50_95:
                    best_map50_95 = cur_map50_95
                    checkpoint(epoch, lr=current_lr, tag="best_mAP50_95")
                    note_list.append("Best mAP@50:95")
                cur_fitness = 0.3 * cur_map50 + 0.7 * cur_map50_95
                if cur_fitness > best_fitness:
                    best_fitness = cur_fitness
                    best_model_path = checkpoint(epoch, lr=current_lr, tag="best_fitness")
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
        package_best_artifacts(opt.save_folder, [metrics_md_path])

    if dist.is_initialized():
        dist.barrier()
        dist.destroy_process_group()
