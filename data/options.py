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
        "--reset_lr",
        type=_str2bool,
        default=False,
        help="When resuming from a converged Stage-1 checkpoint (e.g., best_mAP50_95.pth), ignore stored checkpoint lr/optimizer and start Stage 2 with CLI --lr and fresh cosine schedule (default: False)",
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
    parser.add_argument(
        "--ema_decay",
        type=float,
        default=0.9999,
        help="Target maximum EMA decay rate (default: 0.9999)",
    )
    parser.add_argument(
        "--ema_tau",
        type=float,
        default=2000.0,
        help="EMA warmup time constant in optimizer steps (default: 2000.0; 1000.0 recommended for 50-epoch ExDark ~4,700 steps)",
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
        help="Initial epochs to freeze pretrained backbone while training EdgeSAB, Neck & Head (default: 0, 0 disables)",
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
        help="Optional LR multiplier override applied to AdaptiveISPInputAdapter once backbone unfreezes (e.g. 1.0 to gently stabilize ISP after FrozenBNAlignment turns off; <=0 keeps --isp_lr_mult)",
    )
    parser.add_argument(
        "--unfreeze_from_layer",
        type=int,
        default=0,
        help="First backbone layer index (0..10) to unfreeze after --freeze_epochs (default: 0 unfreezes all L0-L10; e.g. 7 keeps L0-L6 COCO permanently frozen and unfreezes only L7-L10)",
    )
    parser.add_argument(
        "--l2sp_weight",
        type=float,
        default=0.0,
        help="Decoupled L2-SP (AdamW-SP) proximal decay anchoring unfrozen pretrained backbone Conv/Linear weights to initial COCO weights: w <- w - (bb_lr * l2sp_weight) * (w - w_coco) (0.0 disables, 20.0 recommended for 50-epoch ExDark with bb_lr_mult=0.15)",
    )
    parser.add_argument(
        "--use_input_isp",
        type=_str2bool,
        default=True,
        help="Enable BN-free AdaptiveISPInputAdapter before YOLOv11 backbone (default: True)",
    )
    parser.add_argument(
        "--isp_num_curves",
        type=int,
        default=3,
        help="Number of sequential bounded DCE curves in AdaptiveISPInputAdapter (default: 3)",
    )
    parser.add_argument(
        "--bn_align_weight",
        type=float,
        default=0.15,
        help="Weight for FrozenBNAlignmentTracker loss aligning early backbone stats to COCO running stats (0 disables)",
    )
    parser.add_argument(
        "--bn_align_layers",
        type=int,
        default=3,
        help="Number of early backbone layers (from L0) hooked by FrozenBNAlignmentTracker (default: 3)",
    )
    parser.add_argument(
        "--isp_tv_weight",
        type=float,
        default=0.05,
        help="Spatial Total Variation smoothness regularization weight for ISP local curve maps (0 disables)",
    )
    parser.add_argument(
        "--isp_lr_mult",
        type=float,
        default=5.0,
        help="Learning rate multiplier for AdaptiveISPInputAdapter parameter group (default: 5.0)",
    )
    parser.add_argument(
        "--isp_edge_weight",
        type=float,
        default=0.15,
        help="Edge orientation & sharpness preservation regularization weight for AdaptiveISPInputAdapter (0 disables)",
    )
    parser.add_argument(
        "--isp_max_ccm_delta",
        type=float,
        default=0.15,
        help="Maximum bounded delta on AdaptiveISPInputAdapter 3x3 CCM off-identity entries (default: 0.15)",
    )
    parser.add_argument(
        "--use_p2n3_illum",
        type=_str2bool,
        default=True,
        help="Stage 1: Enable Retinex Illumination Prior (L_raw, D_raw, L_isp, R_isp) inside LateralP2N3IGSCGA (default: True)",
    )
    parser.add_argument(
        "--use_p2n3_edge",
        type=_str2bool,
        default=True,
        help="Stage 2: Enable Darkness-Adaptive 2D Haar Edge Prior inside LateralP2N3IGSCGA (default: True)",
    )
    parser.add_argument(
        "--use_p2n3_pan_fusion",
        type=_str2bool,
        default=True,
        help="Stage 3B: Enable lightweight BN-free Physics-Guided Fusion (Illum+Edge) on PAN Neck N4 (40x40) & N5 (20x20) (default: True)",
    )
    parser.add_argument(
        "--use_p2n3_phys_c2psa",
        type=_str2bool,
        default=True,
        help="Stage 7: Glare-Aware Illumination-Biased C2PSA Adapter at P5 (L10, 20x20) — injects glare/darkness key reliability + low-rank Q-K illumination affinity bias into YOLOv11 global self-attention (default: True)",
    )
    parser.add_argument(
        "--p2n3_alpha_init",
        type=float,
        default=0.1,
        help="Initial learnable residual scale alpha for physics prior injectors (default: 0.1)",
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
        "--cls_pw",
        type=float,
        default=1.0,
        help="Positive class weight in BCE (>1.0 penalizes false negatives more to boost recall, default: 1.0)",
    )
    parser.add_argument(
        "--rce_weight",
        type=float,
        default=0.0,
        help="Symmetric BCE Reverse Cross-Entropy weight |p - y| for noisy class labels (default: 0.0, 0.1 recommended)",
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
        choices=["ciou", "diou", "giou", "eiou", "siou", "wiou"],
        help="IoU loss formulation for bounding box regression: ciou/diou/giou/eiou/siou/wiou (default: ciou)",
    )
    parser.add_argument(
        "--wiou_alpha",
        type=float,
        default=1.9,
        help="Wise-IoU v3 non-monotonic focusing alpha parameter (default: 1.9)",
    )
    parser.add_argument(
        "--wiou_delta",
        type=float,
        default=3.0,
        help="Wise-IoU v3 outlier threshold delta for suppressing noisy GT boxes (default: 3.0)",
    )
    parser.add_argument(
        "--cls_iou_alpha",
        type=float,
        default=0.0,
        help="IoU-aware classification target sharpening exponent (0.0 disables, 0.5 recommended to suppress low-IoU LocErr tail)",
    )

    # 5. Data Augmentation & Low-Light Enhancement Curve settings
    parser.add_argument(
        "--mosaic",
        type=float,
        default=1.0,
        help="Mosaic-4 augmentation probability (0.0 to 1.0)",
    )
    parser.add_argument(
        "--close_mosaic",
        type=int,
        default=15,
        help="Number of final epochs to disable Mosaic (and dark-noise aug) via shared-memory worker sync (default: 15, 0 disables)",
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
    parser.add_argument(
        "--per_image_gamma",
        type=_str2bool,
        default=False,
        help="Sample an independent random gamma curve per image in the batch instead of one scalar per batch (default: False)",
    )
    parser.add_argument(
        "--dark_noise_prob",
        type=float,
        default=0.0,
        help="Per-image probability of adding physically scaled low-light sensor noise in dark regions during training (0.0 disables, 0.30 recommended)",
    )
    parser.add_argument(
        "--dark_noise_sigma",
        type=float,
        default=0.025,
        help="Maximum std of dark-region heteroscedastic sensor noise augmentation when --dark_noise_prob > 0 (default: 0.025)",
    )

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

    return parser
