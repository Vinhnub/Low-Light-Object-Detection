import argparse

from net import SUPPORTED_MODELS


def _str2bool(v):
    if isinstance(v, bool):
        return v
    if v.lower() in ("yes", "true", "t", "y", "1"):
        return True
    elif v.lower() in ("no", "false", "f", "n", "0"):
        return False
    else:
        raise argparse.ArgumentTypeError("Boolean value expected.")


def option():
    # Training settings for Low-Light Object Detection (YOLOv5 / YOLOv11 / YOLOv26)
    parser = argparse.ArgumentParser(
        description="Low-Light Object Detection (YOLOv5 / YOLOv11 / YOLOv26)"
    )

    # 1. Model & Training parameters
    parser.add_argument(
        "--model",
        type=str,
        default="yolov5s",
        choices=list(SUPPORTED_MODELS),
        help="YOLO model variant: yolov5*/yolov11*/yolo11*/yolov26*/yolo26* (default: %(default)s)",
    )
    parser.add_argument(
        "--cfg",
        type=str,
        default="",
        help="Optional path to custom model YAML file (e.g. net/Yolov11/configs/yolov11s.yaml)",
    )
    parser.add_argument(
        "--modular",
        type=_str2bool,
        default=False,
        help="Use explicit modular Backbone + Neck + Detect architecture",
    )
    parser.add_argument(
        "--end2end",
        type=_str2bool,
        default=None,
        help="Override end2end NMS-free inference mode (default: auto from model family)",
    )
    parser.add_argument(
        "--pretrained",
        type=str,
        default="auto",
        help="Path to COCO pretrained weights (.pt / .pth), 'auto' to download official weights, or 'none' to train from scratch",
    )
    parser.add_argument(
        "--resume",
        type=str,
        default="",
        help="Path to checkpoint (.pt / .pth) to resume training from",
    )

    parser.add_argument(
        "--batchSize",
        "--batch_size",
        type=int,
        default=16,
        help="training batch size",
    )
    parser.add_argument(
        "--imgSize",
        "--img_size",
        "--cropSize",
        type=int,
        default=640,
        help="input image resolution (default: 640)",
    )
    parser.add_argument(
        "--nEpochs",
        "--epochs",
        type=int,
        default=300,
        help="Target final epoch to stop training (e.g., if start_epoch=20 and nEpochs=100, trains from epoch 21 to 100)",
    )
    parser.add_argument(
        "--start_epoch",
        type=int,
        default=0,
        help="number of epochs to start, >0 is retrained a pre-trained pth",
    )
    parser.add_argument(
        "--snapshots",
        type=int,
        default=10,
        help="Snapshots interval (epochs) for saving checkpoints and running validation",
    )
    parser.add_argument(
        "--lr",
        type=float,
        default=1e-4,
        help="Initial learning rate (1e-2 for SGD, 1e-3 for Adam/AdamW)",
    )
    parser.add_argument(
        "--lrf",
        type=float,
        default=0.001,
        help="Final OneCycleLR learning rate fraction (lr * lrf)",
    )
    parser.add_argument(
        "--optimizer",
        type=str,
        default="Adam",
        choices=["SGD", "Adam", "AdamW"],
        help="Optimizer type",
    )
    parser.add_argument(
        "--momentum",
        type=float,
        default=0.937,
        help="SGD momentum / Adam beta1",
    )
    parser.add_argument(
        "--weight_decay",
        type=float,
        default=5e-5,
        help="Optimizer weight decay",
    )
    parser.add_argument("--gpu_mode", type=_str2bool, default=True)
    parser.add_argument("--shuffle", type=_str2bool, default=True)
    parser.add_argument(
        "--threads",
        type=int,
        default=2,
        help="number of worker threads for dataloader to use",
    )
    parser.add_argument(
        "--cache_images",
        type=_str2bool,
        default=True,
        help="Cache resized images in RAM for faster Mosaic/DataLoader throughput",
    )
    parser.add_argument(
        "--amp",
        type=_str2bool,
        default=True,
        help="Use Automatic Mixed Precision (AMP) training",
    )
    parser.add_argument(
        "--ema",
        type=_str2bool,
        default=True,
        help="Use Model Exponential Moving Average (EMA)",
    )

    # 2. Scheduler & Warmup settings
    parser.add_argument("--cos_restart_cyclic", type=_str2bool, default=False)
    parser.add_argument("--cos_restart", type=_str2bool, default=True)
    parser.add_argument("--warmup_epochs", type=int, default=0, help="warmup_epochs")
    parser.add_argument(
        "--start_warmup",
        type=_str2bool,
        default=False,
        help="turn True to train with warmup",
    )
    parser.add_argument(
        "--freeze_epochs",
        type=int,
        default=0,
        help="Initial epochs to freeze pretrained backbone while training Neck & Head (default: 0, 0 disables)",
    )
    parser.add_argument(
        "--freeze_backbone_bn",
        type=_str2bool,
        default=False,
        help="Keep pretrained Backbone BatchNorm layers in .eval() mode even after unfreezing Conv weights (prevents small-batch Mosaic BN shock, default: False)",
    )
    parser.add_argument(
        "--unfreeze_warmup_epochs",
        type=int,
        default=5,
        help="Ramp-up epochs for backbone LR right after unfreezing (default: 5, 0 disables)",
    )
    parser.add_argument(
        "--unfreeze_bn_momentum",
        type=float,
        default=0.01,
        help="BatchNorm running-stat momentum applied to pretrained backbone BN layers after unfreezing when --freeze_backbone_bn is False (0.01 prevents Mosaic BN shock while eliminating frozen-BN covariate shift; <=0 keeps default 0.1)",
    )
    parser.add_argument(
        "--backbone_lr_mult",
        type=float,
        default=1.0,
        help="Learning rate multiplier for pretrained backbone parameter groups relative to base --lr (e.g. 0.15-0.25 for Stage-2 backbone unfreezing; default: 1.0)",
    )
    parser.add_argument(
        "--unfreeze_isp_lr_mult",
        type=float,
        default=0.0,
        help="Optional LR multiplier override applied to AdaptiveISPInputAdapter once backbone unfreezes (e.g. 1.0 to gently stabilize ISP after FrozenBNAlignment turns off; <=0 keeps --isp_lr_mult; no-op if no input_isp tier exists)",
    )

    # 3. Dataset paths & Selection
    parser.add_argument(
        "--dataset",
        type=str,
        default="exdark",
        choices=["exdark", "darkface", "voc", "custom"],
        help="Select the dataset to train/evaluate on (default: %(default)s)",
    )
    parser.add_argument(
        "--num_classes",
        type=int,
        default=12,
        help="Number of object classes (12 for ExDark, 1 for DarkFace, 20 for VOC)",
    )
    parser.add_argument(
        "--data_yaml",
        type=str,
        default="./dataset/ExDark/exdark.yaml",
        help="Dataset YAML file path",
    )

    # Train datasets
    parser.add_argument(
        "--data_train_exdark",
        type=str,
        default="./dataset/ExDark/images/train",
        help="ExDark training images directory or train.txt path",
    )
    parser.add_argument(
        "--data_train_darkface",
        type=str,
        default="./dataset/DarkFace/images/train",
        help="DarkFace training images directory or train.txt path",
    )
    parser.add_argument(
        "--data_train_voc",
        type=str,
        default="./dataset/VOC/images/train",
        help="VOC training images directory",
    )
    parser.add_argument(
        "--data_train_custom",
        type=str,
        default="./dataset/custom/images/train",
        help="Custom training images directory",
    )

    # Validation datasets
    parser.add_argument(
        "--data_val_exdark",
        type=str,
        default="./dataset/ExDark/images/val",
        help="ExDark validation images directory or val.txt path",
    )
    parser.add_argument(
        "--data_test_exdark",
        type=str,
        default="./dataset/ExDark/images/test",
        help="ExDark test images directory or test.txt path",
    )
    parser.add_argument(
        "--data_val_darkface",
        type=str,
        default="./dataset/DarkFace/images/val",
        help="DarkFace validation images directory or val.txt path",
    )
    parser.add_argument(
        "--data_test_darkface",
        type=str,
        default="./dataset/DarkFace/images/test",
        help="DarkFace test images directory or test.txt path",
    )
    parser.add_argument(
        "--data_val_voc",
        type=str,
        default="./dataset/VOC/images/val",
        help="VOC validation images directory",
    )
    parser.add_argument(
        "--data_val_custom",
        type=str,
        default="./dataset/custom/images/val",
        help="Custom validation images directory",
    )

    # Validation / Test Ground Truth label directories (for measure.py)
    parser.add_argument(
        "--data_valgt_exdark",
        type=str,
        default="./dataset/ExDark/labels_raw/val",
        help="ExDark validation ground truth labels directory",
    )
    parser.add_argument(
        "--data_testgt_exdark",
        type=str,
        default="./dataset/ExDark/labels_raw/test",
        help="ExDark test ground truth labels directory",
    )
    parser.add_argument(
        "--data_valgt_darkface",
        type=str,
        default="./dataset/DarkFace/labels_raw/val",
        help="DarkFace validation ground truth labels directory",
    )
    parser.add_argument(
        "--data_testgt_darkface",
        type=str,
        default="./dataset/DarkFace/labels_raw/test",
        help="DarkFace test ground truth labels directory",
    )
    parser.add_argument(
        "--data_valgt_voc",
        type=str,
        default="./dataset/VOC/labels/val",
        help="VOC validation ground truth labels directory",
    )
    parser.add_argument(
        "--data_valgt_custom",
        type=str,
        default="./dataset/custom/labels/val",
        help="Custom validation ground truth labels directory",
    )

    parser.add_argument(
        "--val_folder",
        default="./results/",
        help="Location to save validation/evaluation results",
    )
    parser.add_argument(
        "--save_folder",
        default="./weights/training/",
        help="Location to save model checkpoints",
    )

    # 4. Detection Loss weights & Hyperparameters
    parser.add_argument(
        "--box_weight",
        type=float,
        default=None,
        help="Bounding box regression loss gain (default: auto -> 0.05 for YOLOv5, 7.5 for YOLOv11/YOLOv26)",
    )
    parser.add_argument(
        "--obj_weight",
        type=float,
        default=1.0,
        help="Objectness confidence loss gain for YOLOv5 (default: 1.0)",
    )
    parser.add_argument(
        "--dfl_weight",
        type=float,
        default=1.5,
        help="DFL / L1 box loss gain for YOLOv11/YOLOv26 (default: 1.5)",
    )
    parser.add_argument(
        "--cls_weight",
        type=float,
        default=0.5,
        help="Classification loss gain (default: 0.5)",
    )
    parser.add_argument(
        "--anchor_t",
        type=float,
        default=4.0,
        help="Anchor-multiple aspect ratio threshold for target matching (default: 4.0)",
    )
    parser.add_argument(
        "--fl_gamma",
        type=float,
        default=0.0,
        help="Focal loss gamma (0.0 disables focal loss, 1.5 recommended when enabled)",
    )
    parser.add_argument(
        "--label_smoothing",
        type=float,
        default=0.0,
        help="Label smoothing epsilon for foreground classification BCE (default: 0.0, 0.05 recommended for noisy GT)",
    )
    parser.add_argument(
        "--neg_margin",
        type=float,
        default=0.0,
        help="Asymmetric probability margin shift on background negatives p_m = max(p - m, 0) (default: 0.0, 0.03-0.05 recommended)",
    )
    parser.add_argument(
        "--neg_gamma",
        type=float,
        default=0.0,
        help="Asymmetric negative focusing exponent on background negatives (default: 0.0, 1.0-1.5 recommended)",
    )
    parser.add_argument(
        "--neg_blur_tau",
        type=float,
        default=1.0,
        help="High-confidence negative suppression threshold tau (>=1.0 disables, 0.70-0.75 forgives missing/out-of-class objects)",
    )
    parser.add_argument(
        "--neg_blur_alpha",
        type=float,
        default=0.10,
        help="Exponential decay temperature alpha for high-confidence negative blur exp(-(p - tau)/alpha) (default: 0.10)",
    )
    parser.add_argument(
        "--blur_warmup_epochs",
        type=int,
        default=15,
        help="Initial warmup epochs before enabling high-confidence negative blur (default: 15)",
    )
    parser.add_argument(
        "--iou_type",
        type=str,
        default="ciou",
        choices=["ciou", "diou", "giou", "eiou", "siou"],
        help="IoU loss formulation for bounding box regression (default: ciou)",
    )

    # 5. Data Augmentation & Low-Light Enhancement Curve settings
    parser.add_argument(
        "--mosaic",
        type=float,
        default=1.0,
        help="Mosaic-4 augmentation probability (0.0 to 1.0)",
    )
    parser.add_argument(
        "--mixup",
        type=float,
        default=0.0,
        help="MixUp augmentation probability (0.0 to 1.0)",
    )
    parser.add_argument(
        "--hsv_h",
        type=float,
        default=0.015,
        help="Image HSV-Hue augmentation (fraction)",
    )
    parser.add_argument(
        "--hsv_s",
        type=float,
        default=0.7,
        help="Image HSV-Saturation augmentation (fraction)",
    )
    parser.add_argument(
        "--hsv_v",
        type=float,
        default=0.4,
        help="Image HSV-Value (brightness) augmentation (fraction)",
    )
    parser.add_argument(
        "--degrees",
        type=float,
        default=0.0,
        help="Image rotation (+/- deg)",
    )
    parser.add_argument(
        "--translate",
        type=float,
        default=0.1,
        help="Image translation (+/- fraction)",
    )
    parser.add_argument(
        "--scale",
        type=float,
        default=0.5,
        help="Image scale (+/- gain)",
    )
    parser.add_argument(
        "--shear",
        type=float,
        default=0.0,
        help="Image shear (+/- deg)",
    )
    parser.add_argument(
        "--fliplr",
        type=float,
        default=0.5,
        help="Image horizontal flip probability",
    )
    parser.add_argument(
        "--flipud",
        type=float,
        default=0.0,
        help="Image vertical flip probability",
    )

    # Random gamma function (low-light illumination curve augmentation)
    parser.add_argument(
        "--gamma",
        type=_str2bool,
        default=False,
        help="Apply random gamma curve augmentation for low-light generalization",
    )
    parser.add_argument("--start_gamma", type=int, default=60)
    parser.add_argument("--end_gamma", type=int, default=120)

    # 6. Gradient & Evaluation / NMS settings
    parser.add_argument(
        "--grad_detect",
        type=_str2bool,
        default=False,
        help="if gradient explosion occurs, turn-on it",
    )
    parser.add_argument(
        "--grad_clip",
        type=_str2bool,
        default=True,
        help="Clip gradient norm (max_norm=10.0, YOLOv5 standard)",
    )
    parser.add_argument(
        "--conf_thres",
        type=float,
        default=0.001,
        help="Object confidence threshold for evaluation NMS (0.001 for mAP, 0.25 for inference)",
    )
    parser.add_argument(
        "--iou_thres",
        type=float,
        default=0.6,
        help="IoU threshold for NMS (0.6 for mAP, 0.45 for inference)",
    )
    parser.add_argument(
        "--max_det",
        type=int,
        default=300,
        help="Maximum detections per image",
    )

    # 7. Experiment foundation & compact LLOD-V1 options
    parser.add_argument("--seed", type=int, default=42, help="Deterministic seed (<0 for random)")
    parser.add_argument(
        "--coco_head_init",
        type=_str2bool,
        default=False,
        help="Transfer matching COCO-80 Detect cv3 class head rows for overlapping ExDark-12 classes",
    )
    parser.add_argument("--llod_stem", type=_str2bool, default=False, help="Enable HDRDualRangeYCbCrStem")
    parser.add_argument("--llod_hdr_norm", type=_str2bool, default=True, help="Enable soft-knee HDR path inside stem")
    parser.add_argument("--llod_p2_bridge", type=_str2bool, default=False, help="Enable LosslessP2ToP3EdgeBridge")
    parser.add_argument("--llod_p2_semantic_gate", type=_str2bool, default=False, help="Enable semantic gate inside P2->P3 bridge")
    parser.add_argument("--llod_contrast_gate", type=_str2bool, default=False, help="Enable DarkContrastGate at N3/N4/N5")
    parser.add_argument("--llod_glare_suppress", type=_str2bool, default=False, help="Enable GlareSuppressGate (B8/N3/N4/N5) + C2PSA GlareKeyBias")
    parser.add_argument("--llod_glare_knee", type=_str2bool, default=False, help="Enable 1-scalar GlareSoftKneeInput highlight compressor before backbone")
    parser.add_argument("--llod_p2_mid_ratio", type=float, default=0.25, help="Channel reduction ratio inside P2->P3 bridge")
    parser.add_argument("--llod_neck_context", type=_str2bool, default=False, help="Enable NeckContextBlock (DW 7x7 + dilated DW 3x3) at N3/N4/N5")
    parser.add_argument("--llod_neck_ctx_v2", type=_str2bool, default=False, help="Upgrade NeckContextBlock to DW 7x7 + dilated DW 5x5 d=2 + channel SE")
    parser.add_argument("--llod_dfl_conf", type=_str2bool, default=False, help="Enable DFLConfidenceCalibrator residual inside Detect head")
    parser.add_argument("--llod_iou_head", type=_str2bool, default=False, help="Enable supervised IoUPredHead calibration inside Detect head")
    parser.add_argument("--llod_iou_calib_gain", type=float, default=0.70, help="Inference score multiplier gain for IoUPredHead")
    parser.add_argument("--llod_retinex_gate", type=_str2bool, default=False, help="Enable dual-branch RetinexIllumGate (B8/N3/N4/N5) + C2PSA GlareKeyBias")
    parser.add_argument("--llod_haar_p2", type=_str2bool, default=False, help="Enable HaarWaveletP2Bridge (P2->N3 orthogonal Haar wavelet)")
    parser.add_argument("--llod_neck_global_attn", type=_str2bool, default=False, help="Enable DarkSceneGlobalAttn at N4/N5")
    parser.add_argument("--llod_n3_context", type=_str2bool, default=False, help="Enable lightweight NeckContextBlock (v2) at N3 only")
    parser.add_argument("--llod_illum_dfl", type=_str2bool, default=False, help="Upgrade DFLConfidenceCalibrator to 8-ch illumination-aware")
    parser.add_argument("--llod_attn_n4_dim", type=int, default=128, help="Embedding dim for DarkSceneGlobalAttn at N4")
    parser.add_argument("--llod_attn_n5_dim", type=int, default=192, help="Embedding dim for DarkSceneGlobalAttn at N5")
    parser.add_argument("--llod_haar_retinex", type=_str2bool, default=False, help="Enable Retinex log-reflectance Haar subbands and dark edge boost inside HaarWaveletP2Bridge")
    parser.add_argument("--llod_fpn_p4_attn", type=_str2bool, default=False, help="Enable DarkSceneGlobalAttn at top-down FPN layer 13 (P4)")
    parser.add_argument("--llod_attn_fpn4_dim", type=int, default=96, help="Embedding dim for DarkSceneGlobalAttn at top-down FPN P4 (layer 13)")
    parser.add_argument("--llod_retinex_layers", type=str, default="", help="Optional comma-separated RetinexIllumGate layers subset (e.g. 8,22); empty uses all 8,16,19,22")
    parser.add_argument("--cls_loss_type", type=str, default="bce", choices=["bce", "vfl"], help="YOLOv11 classification loss type (bce or vfl)")
    parser.add_argument("--vfl_alpha", type=float, default=0.75, help="VFL negative weight alpha")
    parser.add_argument("--vfl_gamma", type=float, default=1.5, help="VFL negative focusing gamma")
    parser.add_argument("--vfl_pos_power", type=float, default=0.5, help="VFL positive IoU-score weighting power")
    parser.add_argument("--vfl_neg_floor", type=float, default=0.01, help="VFL minimum negative floor weight")
    parser.add_argument("--glare_neg_weight", type=float, default=0.0, help="Extra background cls penalty weight on glare anchors (0 disables)")
    parser.add_argument("--pos_conf_boost", type=float, default=0.0, help="Extra foreground BCE weight scaled by quality score (0 disables)")
    parser.add_argument("--hard_neg_weight", type=float, default=0.0, help="Extra background BCE penalty on high-prob false positives (0 disables)")
    parser.add_argument("--cls_confusion_weight", type=float, default=0.0, help="Extra foreground BCE weight on wrong-class channels of positive anchors (0 disables)")
    parser.add_argument("--loc_fp_iou_thresh", type=float, default=0.0, help="Bypass neg_blur on background anchors overlapping any GT with IoU >= thresh (0 disables)")
    parser.add_argument("--iou_head_weight", type=float, default=0.0, help="Supervised IoUPredHead BCE loss weight (0 disables)")
    parser.add_argument("--nwd_weight", type=float, default=0.0, help="Normalized Wasserstein Distance box loss blend weight for small objects (0 disables)")
    parser.add_argument("--small_box_boost", type=float, default=0.0, help="Extra box/DFL weight boost factor for small objects (0 disables)")
    parser.add_argument("--new_lr_mult", type=float, default=1.0, help="LR multiplier for is_new_module tier")
    parser.add_argument("--l2sp_weight", type=float, default=0.0, help="Decoupled L2-SP anchor weight toward COCO init")
    parser.add_argument("--ema_decay", type=float, default=0.9999, help="ModelEMA target decay")
    parser.add_argument("--ema_tau", type=float, default=2000.0, help="ModelEMA ramp-up tau")
    parser.add_argument("--multi_scale", type=_str2bool, default=False, help="Enable DDP-synchronized multi-scale training")
    parser.add_argument("--ms_min", type=int, default=480, help="Multi-scale minimum resolution")
    parser.add_argument("--ms_max", type=int, default=768, help="Multi-scale maximum resolution")
    parser.add_argument("--ms_step", type=int, default=64, help="Multi-scale stride step (multiple of 32)")
    parser.add_argument("--close_mosaic_epochs", type=int, default=15, help="Disable mosaic/multi-scale for last N epochs")
    parser.add_argument(
        "--late_snapshots",
        type=int,
        default=2,
        help="Val snapshot interval during final close_mosaic polish phase (<=0 uses --snapshots)",
    )
    parser.add_argument(
        "--per_image_gamma",
        type=_str2bool,
        default=True,
        help="Apply per-image gamma on GPU only (disables CPU random_gamma to prevent double-gamma)",
    )
    parser.add_argument(
        "--lowlight_noise",
        type=float,
        default=0.0,
        help="Max heteroscedastic shot+read noise sigma applied on GPU with p=0.5 (0 disables)",
    )
    parser.add_argument("--eval_epoch0", type=_str2bool, default=False, help="Run Val eval at epoch 0 before training")
    parser.add_argument("--save_all_snapshots", type=_str2bool, default=False, help="Save epoch_N.pth every snapshot")

    # 8. Gradient accumulation & 3-pillar Knowledge Distillation (Teacher -> Student)
    parser.add_argument("--grad_accum", type=int, default=1, help="Gradient accumulation micro-batches per optimizer step")
    parser.add_argument("--kd_teacher", type=str, default="", help="Path to frozen teacher checkpoint (.pth) for KD")
    parser.add_argument("--kd_cwd_weight", type=float, default=0.0, help="CWD channel-wise feature distillation weight")
    parser.add_argument("--kd_cls_weight", type=float, default=0.0, help="BCKD binary logit distillation weight")
    parser.add_argument("--kd_dfl_weight", type=float, default=0.0, help="LD DFL box distribution distillation weight")
    parser.add_argument("--kd_cwd_temp", type=float, default=4.0, help="Temperature for CWD spatial softmax")
    parser.add_argument("--kd_dfl_temp", type=float, default=10.0, help="Temperature for LD DFL softmax")
    parser.add_argument("--kd_cwd_norm", type=_str2bool, default=False, help="Per-channel spatial z-score before CWD softmax")
    parser.add_argument("--kd_cwd_levels", type=str, default="", help="Optional comma-separated CWD level weights e.g. 1.5,1.0,0.75")
    parser.add_argument("--kd_box_weight", type=float, default=0.0, help="GT-gated decoded-box CIoU distillation weight")
    parser.add_argument("--kd_cls_fg_boost", type=float, default=0.0, help="Extra BCKD importance boost on foreground/confident anchors")
    parser.add_argument("--kd_dfl_iou_gate", type=float, default=0.0, help="Min Teacher-GT IoU to distill FG DFL boxes (0 disables)")
    parser.add_argument("--kd_dfl_conf_thr", type=float, default=0.25, help="Min Teacher prob for non-GT anchors in LD DFL")
    parser.add_argument("--kd_bg_ignore_thr", type=float, default=0.0, help="Softly forgive hard-0 bg BCE where teacher p_t >= thr (0 disables)")
    parser.add_argument("--kd_rfdetr", type=str, default="", help="Path to frozen RFDETRMedium teacher checkpoint (.pth)")
    parser.add_argument("--kd_rfdetr_feat_weight", type=float, default=0.0, help="DINOv2 + MultiScaleProjector FG-weighted cosine feature KD weight")
    parser.add_argument("--kd_rfdetr_cls_weight", type=float, default=0.0, help="Online RF-DETR DETR-to-YOLO soft classification KD weight")
    parser.add_argument("--kd_rfdetr_box_weight", type=float, default=0.0, help="Online RF-DETR DETR-to-YOLO decoded-box CIoU KD weight")
    parser.add_argument("--kd_rfdetr_conf_thr", type=float, default=0.35, help="Min RF-DETR query confidence for TaskAligned assignment")
    parser.add_argument("--kd_rfdetr_box_conf_thr", type=float, default=0.45, help="Min RF-DETR query confidence for decoded-box CIoU KD")
    parser.add_argument("--kd_rfdetr_fg_boost", type=float, default=2.0, help="Foreground spatial weight boost for DINOv2 cosine KD")
    parser.add_argument("--kd_rfdetr_feat_levels", type=str, default="1.2,1.5,1.0", help="Comma-separated level weights for P3,P4,P5 DINOv2 feature KD")
    parser.add_argument("--kd_rfdetr_bg_weight", type=float, default=0.5, help="Background anchor weight for RF-DETR soft-cls KD")
    parser.add_argument("--kd_rfdetr_clean_only", type=_str2bool, default=False, help="Apply online RF-DETR/DINOv2 KD strictly on non-mosaic clean single images in each batch")
    parser.add_argument("--pseudo_labels_json", type=str, default="", help="Optional train-only teacher pseudo-label JSON (augment=True only)")
    parser.add_argument("--pseudo_conf_thr", type=float, default=0.60, help="Min confidence for unannotated train-only pseudo-labels")
    parser.add_argument("--pseudo_iou_thr", type=float, default=0.25, help="Max IoU with GT below which a pseudo-label is appended")

    return parser
