import os
os.environ["CUDA_VISIBLE_DEVICES"] = "0"
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
# Limit CPU threads per process so DataLoader workers do not oversubscribe CPU cores
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("VECLIB_MAXIMUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")
import random
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.backends.cudnn as cudnn
import torch.optim as optim
from torch.utils.data import DataLoader
from tqdm import tqdm

cv2.setNumThreads(0)
cv2.ocl.setUseOpenCL(False)
torch.set_num_threads(1)

from data.data import *
from data.options import option
from data.scheduler import *
from data.util import DARKFACE_CLASSES, EXDARK_CLASSES, xywhn2xyxy
from eval import eval, run_final_test_suite, write_metrics_lines
from loss.losses import *
from measure import VOC_CLASSES, metrics
from net import (
    ModelEMA,
    PretrainedWeightAnchor,
    apply_backbone_unfreeze_warmup,
    build_yolo_model,
    de_parallel,
    get_base_lr,
    get_model_family,
    get_prior_cfg_from_opt,
    keep_frozen_backbone_bn_eval,
    load_yolo_checkpoint,
    non_max_suppression,
    set_backbone_trainable,
    smart_optimizer,
)

opt = option().parse_args()
if opt.box_weight is None:
    _family = get_model_family(opt.cfg if opt.cfg else opt.model)
    opt.box_weight = 7.5 if _family in {"yolov11", "yolov26"} else 0.05


def seed_torch(seed: int = None):
    if seed is None:
        seed = random.randint(1, 1000000)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)


def _dataloader_worker_init_fn(worker_id: int):
    """Lock OpenCV and PyTorch threads inside each DataLoader worker to prevent CPU thrashing."""
    cv2.setNumThreads(0)
    cv2.ocl.setUseOpenCL(False)
    torch.set_num_threads(1)
    worker_seed = torch.initial_seed() % (2**32)
    np.random.seed(worker_seed)
    random.seed(worker_seed)


def train_init():
    seed_torch()
    cudnn.benchmark = True
    if torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
    os.environ["CUDA_VISIBLE_DEVICES"] = "0"
    cuda = opt.gpu_mode
    if cuda and not torch.cuda.is_available():
        raise Exception("No GPU found, please run without --gpu_mode False")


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


def save_training_visual_sample(img_tensor, targets_tensor, preds_raw, class_names, save_dir):
    """
    Save visual comparison of Ground Truth (gt.png) and Model Predictions (test.png)
    from the last training batch into `results/training/`, matching IGMamba-EdgeLCA-LLIE.
    """
    os.makedirs(save_dir, exist_ok=True)
    # Convert first image in batch from RGB float [0, 1] CHW to BGR uint8 HWC
    img_np = (img_tensor[0].detach().cpu().numpy().transpose(1, 2, 0) * 255.0).clip(0, 255).astype(np.uint8)
    img_bgr = cv2.cvtColor(img_np, cv2.COLOR_RGB2BGR)
    h, w = img_bgr.shape[:2]

    # 1. Draw Ground Truth boxes on gt.png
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

    # 2. Draw Predicted boxes on test.png (run quick eval forward on first image)
    pred_img = img_bgr.copy()
    vis_model = ema.ema if (ema is not None) else model
    was_training = vis_model.training
    vis_model.eval()
    with torch.no_grad():
        pred_out, _ = vis_model(img_tensor[0:1])
        dets = non_max_suppression(
            pred_out,
            conf_thres=0.25,
            iou_thres=0.45,
            end2end=getattr(vis_model, "end2end", False),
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
        vis_model.train()
    cv2.imwrite(os.path.join(save_dir, "test.png"), pred_img)


def train(epoch: int, backbone_frozen: bool = False, freeze_bn: bool = False):
    model.train()
    keep_frozen_backbone_bn_eval(model, backbone_frozen or freeze_bn)
    # Disable mosaic in the final 15 epochs to align training with real un-mosaicked validation images
    if hasattr(training_data_loader, "dataset") and hasattr(training_data_loader.dataset, "mosaic"):
        if epoch > max(1, opt.nEpochs - 15) and training_data_loader.dataset.mosaic:
            print(f"===> [Epoch {epoch}] Closing Mosaic augmentation for final fine-tuning.")
            training_data_loader.dataset.mosaic = False

    device = torch.device("cuda" if (opt.gpu_mode and torch.cuda.is_available()) else "cpu")
    loss_items_acc = torch.zeros(3, device=device)
    loss_items_last10 = torch.zeros(3, device=device)
    pic_cnt = 0
    pic_last_10 = 0

    train_len = len(training_data_loader)
    iter_cnt = 0
    aux_label = getattr(criterion, "loss_names", ("box", "obj", "cls"))[1].capitalize()
    torch.autograd.set_detect_anomaly(opt.grad_detect)

    pbar = tqdm(training_data_loader, desc=f"Epoch [{epoch}/{opt.nEpochs}]")
    for batch in pbar:
        imgs, targets, paths, shapes = batch[0], batch[1], batch[2], batch[3]
        if opt.gpu_mode:
            imgs = imgs.cuda(non_blocking=True)
            targets = targets.cuda(non_blocking=True)
        if imgs.dtype == torch.uint8:
            imgs = imgs.float().div_(255.0)

        # Optional random gamma illumination curve on tensor (matching IGMamba-EdgeLCA-LLIE)
        if opt.gamma:
            gamma = random.randint(opt.start_gamma, opt.end_gamma) / 100.0
            imgs = imgs.clamp(1e-6, 1.0) ** gamma

        optimizer.zero_grad(set_to_none=True)

        if opt.amp and opt.gpu_mode:
            with torch.amp.autocast("cuda"):
                preds = model(imgs)
                loss, loss_items = criterion(preds, targets)
            scaler.scale(loss).backward()
            if opt.grad_clip:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=10.0, norm_type=2)
            scale_before = scaler.get_scale()
            scaler.step(optimizer)
            scaler.update()
            if l2sp is not None and scaler.get_scale() >= scale_before:
                l2sp.step()
        else:
            preds = model(imgs)
            loss, loss_items = criterion(preds, targets)
            loss.backward()
            if opt.grad_clip:
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=10.0, norm_type=2)
            optimizer.step()
            if l2sp is not None:
                l2sp.step()

        if ema is not None:
            ema.update(model)

        # Accumulate loss tensors on GPU to avoid per-step CUDA-CPU sync stalls
        loss_items_acc += loss_items
        loss_items_last10 += loss_items
        iter_cnt += 1
        pic_cnt += 1
        pic_last_10 += 1

        if iter_cnt % 10 == 0 or iter_cnt == train_len:
            lbox_avg, lobj_avg, lcls_avg = (loss_items_acc / pic_cnt).detach().cpu().tolist()
            pbar.set_postfix(
                {
                    "Total": f"{lbox_avg + lobj_avg + lcls_avg:.4f}",
                    "Box": f"{lbox_avg:.4f}",
                    aux_label: f"{lobj_avg:.4f}",
                    "Cls": f"{lcls_avg:.4f}",
                    "lr": f"{get_base_lr(optimizer):.6f}",
                }
            )

        if iter_cnt == train_len:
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
                    get_base_lr(optimizer),
                )
            )
            loss_items_last10.zero_()
            pic_last_10 = 0
            try:
                save_training_visual_sample(
                    imgs,
                    targets,
                    preds,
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


def checkpoint(epoch, lr=None, tag=None):
    os.makedirs("./weights", exist_ok=True)
    os.makedirs(opt.save_folder, exist_ok=True)

    filename = "last.pth" if tag is None else f"{tag}.pth"
    model_out_path = os.path.join(opt.save_folder, filename)
    current_lr = lr if lr is not None else get_base_lr(optimizer)
    eval_model = ema.ema if (ema is not None) else model
    adapter = getattr(de_parallel(model), "physics_adapter", None)
    saved_prior_cfg = adapter.get_config() if adapter is not None else {"use_physics_prior": False}
    checkpoint_dict = {
        "epoch": epoch,
        "model_name": opt.model,
        "num_classes": len(class_names),
        "prior_cfg": saved_prior_cfg,
        "state_dict": eval_model.state_dict(),
    }
    if tag is None:
        checkpoint_dict["model_state_dict"] = model.state_dict()
        checkpoint_dict["ema_updates"] = ema.updates if (ema is not None) else 0
        checkpoint_dict["lr"] = current_lr
        checkpoint_dict["optimizer"] = optimizer.state_dict()
    torch.save(checkpoint_dict, model_out_path)
    print(
        "Checkpoint saved to {} (epoch: {}, lr: {:.8f})".format(
            model_out_path, epoch, current_lr
        )
    )
    return model_out_path


def load_datasets():
    print(f"===> Loading datasets: {opt.dataset}")
    test_no_cache_hyp = {"cache_images": False}
    if opt.dataset == "exdark":
        train_set = get_exdark_training_set(
            opt.data_train_exdark, size=opt.imgSize, hyp=opt
        )
        val_set = get_exdark_val_set(opt.data_val_exdark, size=opt.imgSize, hyp=opt)
        test_set = (
            get_exdark_test_set(opt.data_test_exdark, size=opt.imgSize, hyp=test_no_cache_hyp)
            if os.path.exists(opt.data_test_exdark)
            else val_set
        )
    elif opt.dataset == "darkface":
        train_set = get_darkface_training_set(
            opt.data_train_darkface, size=opt.imgSize, hyp=opt
        )
        val_set = get_darkface_val_set(opt.data_val_darkface, size=opt.imgSize, hyp=opt)
        test_set = (
            get_darkface_test_set(opt.data_test_darkface, size=opt.imgSize, hyp=test_no_cache_hyp)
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
    print(
        f"===> Train samples: {len(train_set)} | Val samples: {len(val_set)} | Test samples: {len(test_set)}"
    )
    return training_data_loader, testing_data_loader, final_test_data_loader


def build_model(num_classes: int):
    prior_cfg = get_prior_cfg_from_opt(opt)
    print(
        f"===> Building model: {opt.model} (num_classes={num_classes}, modular={opt.modular}, "
        f"physics_prior={prior_cfg['use_physics_prior']} "
        f"[in_enh={prior_cfg['use_input_enhance']}, illum={prior_cfg['use_illum']}, edge={prior_cfg['use_edge']}, "
        f"bg={prior_cfg['use_bg_gate']}, bnd={prior_cfg['use_boundary']}])"
    )
    cfg_path = opt.cfg if (opt.cfg and os.path.exists(opt.cfg)) else None
    net = build_yolo_model(
        model_name=opt.model,
        num_classes=num_classes,
        in_channels=3,
        cfg=cfg_path,
        modular=opt.modular,
        end2end=opt.end2end,
        prior_cfg=prior_cfg,
    )

    if opt.gpu_mode:
        net = net.cuda()

    checkpoint_data = None
    ckpt_path = ""
    is_resume = False
    if opt.resume and os.path.exists(opt.resume):
        ckpt_path = opt.resume
        is_resume = True
    elif opt.start_epoch > 0:
        ckpt_path = os.path.join(opt.save_folder, f"epoch_{opt.start_epoch}.pth")
        if not os.path.exists(ckpt_path):
            for alt_path in (
                os.path.join(opt.save_folder, "last.pth"),
                f"./weights/train/epoch_{opt.start_epoch}.pth",
            ):
                if os.path.exists(alt_path):
                    ckpt_path = alt_path
                    break
            else:
                raise FileNotFoundError(f"Checkpoint not found at: {ckpt_path}")
        is_resume = True
    elif opt.pretrained and str(opt.pretrained).lower() not in {"none", "false", "no"}:
        ckpt_path = opt.pretrained

    if ckpt_path:
        loaded_ckpt = load_yolo_checkpoint(
            net, ckpt_path, model_name=opt.model, verbose=True
        )
        if is_resume:
            checkpoint_data = loaded_ckpt

    return net, checkpoint_data


def make_scheduler(
    lr=None,
    backbone_lr_mult: float = 1.0,
    neck_lr_mult: float = 1.0,
    new_lr_mult: float = 1.0,
    adapter_lr_mult: float = None,
    adapter_decay: float = None,
):
    train_lr = lr if lr is not None else opt.lr
    optimizer = smart_optimizer(
        model,
        name=opt.optimizer,
        lr=train_lr,
        momentum=opt.momentum,
        decay=opt.weight_decay,
        backbone_lr_mult=backbone_lr_mult,
        neck_lr_mult=neck_lr_mult,
        new_lr_mult=new_lr_mult,
        adapter_lr_mult=adapter_lr_mult,
        adapter_decay=adapter_decay,
        verbose=True,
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
    """
    1. Preparation
    """
    train_init()
    class_names = get_class_names()
    opt.num_classes = len(class_names)

    training_data_loader, testing_data_loader, final_test_data_loader = load_datasets()
    model, checkpoint_data = build_model(num_classes=len(class_names))

    # Determine learning rate on start / resume
    resume_lr = None
    if opt.start_epoch > 0 or opt.resume:
        if checkpoint_data is not None and isinstance(checkpoint_data, dict):
            resume_lr = checkpoint_data.get("lr", None)
            if opt.start_epoch == 0 and "epoch" in checkpoint_data:
                opt.start_epoch = int(checkpoint_data["epoch"])

        if resume_lr is not None:
            print(
                f"===> [Resume] Đã tải learning rate từ checkpoint epoch_{opt.start_epoch}: {resume_lr:.8f}"
            )
        else:
            resume_lr = opt.lr
            print(
                f"===> [Resume] Không tìm thấy lr trong checkpoint. Tự động sử dụng lr mặc định: {opt.lr}"
            )
    else:
        print(f"===> Khởi đầu huấn luyện từ epoch 1 với lr: {opt.lr}")

    has_pretrained = str(opt.pretrained).lower() not in {"none", "false", "no", ""}
    has_weights = has_pretrained or bool(opt.resume) or opt.start_epoch > 0
    freeze_epochs = opt.freeze_epochs if has_weights else 0
    freeze_bn = bool(opt.freeze_backbone_bn) if has_weights else False
    backbone_lr_mult = 0.1 if freeze_epochs > 0 else 1.0
    neck_lr_mult = 0.25 if freeze_epochs > 0 else 1.0
    new_lr_mult = 1.5 if freeze_epochs > 0 else 1.0
    adapter_lr_mult = 1.5 if freeze_epochs > 0 else 1.0
    adapter_decay = opt.weight_decay
    l2sp_weight = 2.0 if freeze_epochs > 0 else 0.0

    optimizer, scheduler = make_scheduler(
        lr=resume_lr,
        backbone_lr_mult=backbone_lr_mult,
        neck_lr_mult=neck_lr_mult,
        new_lr_mult=new_lr_mult,
        adapter_lr_mult=adapter_lr_mult,
        adapter_decay=adapter_decay,
    )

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
                mult = float(param_group.get("lr_mult", 1.0))
                param_group["lr"] = target_lr * mult
            print("===> Đã khôi phục trạng thái optimizer từ checkpoint")
        except Exception as e:
            print(f"===> Không thể nạp trạng thái optimizer ({e}), sử dụng optimizer mới")

    criterion = init_loss()
    scaler = torch.amp.GradScaler("cuda", enabled=(opt.amp and opt.gpu_mode))
    ema = ModelEMA(model) if opt.ema else None
    if (
        ema is not None
        and checkpoint_data is not None
        and isinstance(checkpoint_data, dict)
        and (opt.start_epoch > 0 or opt.resume)
    ):
        if "state_dict" in checkpoint_data:
            ema.ema.load_state_dict(checkpoint_data["state_dict"], strict=False)
        if "model_state_dict" in checkpoint_data:
            model.load_state_dict(checkpoint_data["model_state_dict"], strict=False)
        ema.updates = int(checkpoint_data.get("ema_updates", 0))
        print(f"===> Đã khôi phục trạng thái ModelEMA (updates={ema.updates})")
    l2sp = PretrainedWeightAnchor(optimizer, weight=l2sp_weight) if l2sp_weight > 0.0 else None

    """
    2. Training & Evaluation Loop
    """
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

    os.makedirs(opt.val_folder, exist_ok=True)
    os.makedirs("./results/training", exist_ok=True)
    os.makedirs(opt.save_folder, exist_ok=True)

    now = datetime.now().strftime("%Y-%m-%d-%H%M%S")
    metrics_md_path = f"./results/training/metrics{now}.md"
    save_metrics_path = os.path.join(opt.save_folder, "metrics.md")
    metrics_paths = [metrics_md_path, save_metrics_path]
    aux_header = getattr(criterion, "loss_names", ("box", "obj", "cls"))[1].capitalize()
    init_lr = resume_lr if resume_lr is not None else opt.lr
    header_text = (
        f"dataset: {opt.dataset}\n"
        f"model: {opt.model} (modular={opt.modular})\n"
        f"num_classes: {len(class_names)}\n"
        f"optimizer: {opt.optimizer}\n"
        f"lr: {init_lr}\n"
        f"batch size: {opt.batchSize}\n"
        f"img size: {opt.imgSize}\n"
        f"iou_type: {opt.iou_type}\n"
        f"box_weight: {opt.box_weight}\n"
        f"obj_weight: {opt.obj_weight} | dfl_weight: {opt.dfl_weight}\n"
        f"cls_weight: {opt.cls_weight} | label_smoothing: {opt.label_smoothing} | vfl: {opt.use_vfl}\n"
        f"physics_prior: {opt.use_physics_prior} (in_enh={opt.use_input_enhance}, illum={opt.use_illum}, edge={opt.use_edge}, "
        f"bg={opt.use_bg_gate}, bnd={opt.use_boundary}) | freeze_epochs={freeze_epochs} "
        f"(bb={backbone_lr_mult}x, neck={neck_lr_mult}x, new={new_lr_mult}x, "
        f"adapter={adapter_lr_mult}x/wd={adapter_decay:g}, l2sp={l2sp_weight}) | freeze_backbone_bn={freeze_bn}\n"
        f"mosaic: {opt.mosaic} | gamma: {opt.gamma} | ema: {opt.ema}(0.997@300)\n\n"
        f"| Epochs | Total Loss | Box | {aux_header} | Cls | Precision | Recall | mAP@0.50 | mAP@0.75 | mAP@50:95 | lr | Note |\n"
        f"|---|---|---|---|---|---|---|---|---|---|---|---|\n"
    )
    write_metrics_lines(metrics_paths, header_text, mode="w")

    eval_device = "cuda" if opt.gpu_mode else "cpu"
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
    if freeze_epochs > 0 and start_epoch < freeze_epochs:
        set_backbone_trainable(model, False, freeze_bn=freeze_bn)
        backbone_frozen = True
        bn_note = "giữ Backbone BN eval suốt quá trình train" if freeze_bn else "mở lại Backbone BN sau khi unfreeze"
        print(
            f"===> [Staged Freeze] Đóng băng Backbone COCO trong {freeze_epochs} epochs đầu "
            f"({bn_note}, sau đó unfreeze Conv ở {backbone_lr_mult}x lr); train Side-Adapter + Neck + Head."
        )
    elif freeze_bn:
        set_backbone_trainable(model, True, freeze_bn=True)
        print("===> [FrozenBN] Đóng băng hoàn toàn Backbone BN (eval + affine) suốt toàn bộ quá trình train.")

    for epoch in range(start_epoch + 1, opt.nEpochs + 1):
        if backbone_frozen and epoch > freeze_epochs:
            set_backbone_trainable(model, True, freeze_bn=freeze_bn)
            backbone_frozen = False
            unfreeze_note = "giữ Backbone BN eval + affine" if freeze_bn else "mở khóa cả Conv + BN"
            print(
                f"===> [Epoch {epoch}] Mở khóa Backbone để fine-tune end-to-end "
                f"({unfreeze_note}, bb_lr={backbone_lr_mult}x, warmup 5 ep)."
            )

        apply_backbone_unfreeze_warmup(optimizer, epoch, freeze_epochs, warmup_epochs=5)
        current_lr = get_base_lr(optimizer)
        epoch_loss, pic_num, detailed_losses = train(
            epoch, backbone_frozen=backbone_frozen, freeze_bn=freeze_bn
        )
        scheduler.step()
        if hasattr(criterion, "update"):
            criterion.update()

        if epoch % opt.snapshots == 0 or epoch == opt.nEpochs:
            model_out_path = checkpoint(epoch, lr=current_lr)
            last_model_path = model_out_path

            output_folder = f"{opt.dataset}_preds/"
            pred_save_dir = os.path.join(opt.val_folder, output_folder)
            eval_net = ema.ema if (ema is not None) else model

            # 1. Chạy suy luận & lưu dự đoán trong RAM qua eval.py (sử dụng trọng số EMA nếu bật)
            val_preds = eval(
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
                desc="Evaluating Validation Set (EMA)" if (ema is not None) else "Evaluating Validation Set",
            )

            # 2. Tính toán và hiển thị các chỉ số đánh giá qua measure.py
            results = metrics(
                pred_dir=pred_save_dir,
                label_dir=val_label_dir,
                class_names=class_names,
                dataset_type=opt.dataset,
                conf_thres=opt.conf_thres,
                in_memory_preds=val_preds,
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

            row_text = (
                f"| {epoch} | {detailed_losses['total']:.4f} | {detailed_losses['box']:.4f} | "
                f"{detailed_losses['obj']:.4f} | {detailed_losses['cls']:.4f} | "
                f"{cur_p:.4f} | {cur_r:.4f} | {cur_map50:.4f} | {cur_map75:.4f} | "
                f"{cur_map50_95:.4f} | {current_lr:.8f} | {note_str} |\n"
            )
            write_metrics_lines(metrics_paths, row_text, mode="a")

            if opt.gpu_mode:
                torch.cuda.empty_cache()

    """
    3. Automatic Final Testing on Test Split for all 3 best mAP checkpoints
    """
    test_pred_dir = os.path.join(opt.val_folder, f"{opt.dataset}_test_preds")
    run_final_test_suite(
        model=model,
        test_loader=final_test_data_loader,
        save_folder=opt.save_folder,
        test_pred_dir=test_pred_dir,
        test_label_dir=test_label_dir,
        class_names=class_names,
        dataset_name=opt.dataset,
        device=eval_device,
        conf_thres=opt.conf_thres,
        iou_thres=opt.iou_thres,
        max_det=opt.max_det,
        half=(opt.amp and opt.gpu_mode),
        metrics_paths=metrics_paths,
        fallback_ckpt=best_model_path or last_model_path,
    )
