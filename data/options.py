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
        default=10,
        help="Initial epochs to freeze pretrained COCO backbone while training Side-Adapter, Neck & Head (default: 10, 0 disables)",
    )
    parser.add_argument(
        "--freeze_backbone_bn",
        type=_str2bool,
        default=True,
        help="Keep pretrained COCO Backbone BatchNorm layers in .eval() mode even after unfreezing Conv weights (prevents small-batch Mosaic BN shock, default: True)",
    )
    parser.add_argument(
        "--unfreeze_warmup_epochs",
        type=int,
        default=5,
        help="Ramp-up epochs for backbone LR right after unfreezing (default: 5)",
    )
    parser.add_argument(
        "--backbone_lr_mult",
        type=float,
        default=0.15,
        help="Differential LR multiplier for pretrained COCO backbone when unfrozen (default: 0.15)",
    )
    parser.add_argument(
        "--neck_lr_mult",
        type=float,
        default=0.5,
        help="Differential LR multiplier for pretrained COCO Neck & Head (default: 0.5)",
    )
    parser.add_argument(
        "--new_lr_mult",
        type=float,
        default=2.5,
        help="Differential LR multiplier for newly added Physics-Prior Side-Adapter & final cls conv (default: 2.5)",
    )

    # 2b. Parallel Physics-Prior Side-Adapter (ControlNet-Style) settings & ablation toggles
    parser.add_argument(
        "--use_physics_prior",
        type=_str2bool,
        default=True,
        help="Enable ControlNet-style Parallel Physics-Prior Side-Adapter on YOLOv11 (False = pure YOLOv11 baseline)",
    )
    parser.add_argument(
        "--use_illum",
        type=_str2bool,
        default=True,
        help="Enable Module 1: Multi-Scale Retinex Illumination Prior",
    )
    parser.add_argument(
        "--use_edge",
        type=_str2bool,
        default=True,
        help="Enable Module 2: Darkness-Adaptive 2D Haar Wavelet Edge Extractor",
    )
    parser.add_argument(
        "--use_bg_gate",
        type=_str2bool,
        default=True,
        help="Enable Module 3: Top-Down Semantic Foreground/Background Suppression Gate",
    )
    parser.add_argument(
        "--use_boundary",
        type=_str2bool,
        default=True,
        help="Enable Module 4: Decoupled Axial Boundary Box Injector for Detect.cv2",
    )
    parser.add_argument(
        "--side_base",
        type=int,
        default=None,
        help="Optional base channel width for Parallel Physics-Prior side pyramid (default: auto by model scale, 32 for yolov11s)",
    )
    parser.add_argument(
        "--prior_aux_fg_weight",
        type=float,
        default=0.15,
        help="Train-only auxiliary FG/BG mask supervision weight for BG gate (default: 0.15, 0 disables)",
    )
    parser.add_argument(
        "--prior_aux_bnd_weight",
        type=float,
        default=0.15,
        help="Train-only auxiliary box-boundary ring supervision weight for boundary injector (default: 0.15, 0 disables)",
    )
    parser.add_argument(
        "--prior_aux_anneal",
        type=_str2bool,
        default=True,
        help="Cosine-anneal Physics-Prior auxiliary loss weights from 1.0 -> min_ratio to prevent late-epoch GT-mask overfitting (default: True)",
    )
    parser.add_argument(
        "--prior_aux_anneal_epochs",
        type=int,
        default=35,
        help="Epochs over which auxiliary loss weight decays to min_ratio (default: 35)",
    )
    parser.add_argument(
        "--prior_aux_min_ratio",
        type=float,
        default=0.10,
        help="Minimum floor ratio of auxiliary loss weight after annealing (default: 0.10)",
    )
    parser.add_argument(
        "--prior_aux_neg_blur_tau",
        type=float,
        default=0.70,
        help="Forgive high-confidence unlabeled dark objects (prob >= tau) in FG/BG aux mask loss (>=1.0 disables, default: 0.70)",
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
        help="Symmetric BCE Reverse Cross-Entropy weight |p - y| for noisy class labels (default: 0.0)",
    )
    parser.add_argument(
        "--neg_margin",
        type=float,
        default=0.0,
        help="Asymmetric probability margin shift on background negatives p_m = max(p - m, 0) (default: 0.0, 0.04 recommended)",
    )
    parser.add_argument(
        "--neg_gamma",
        type=float,
        default=0.0,
        help="Asymmetric negative focusing exponent on background negatives (default: 0.0, 1.0 recommended)",
    )
    parser.add_argument(
        "--neg_blur_tau",
        type=float,
        default=1.0,
        help="High-confidence negative suppression threshold tau (>=1.0 disables, 0.70 forgives missing dark annotations)",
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
        help="Apply random gamma curve augmentation in float32 GPU tensor space for low-light generalization",
    )
    parser.add_argument(
        "--start_gamma",
        type=int,
        default=60,
        help="Lower bound of float32 GPU gamma x100 (<100 brightens; default: 60 -> 0.60)",
    )
    parser.add_argument(
        "--end_gamma",
        type=int,
        default=160,
        help="Upper bound of float32 GPU gamma x100 (>100 darkens for extreme low-light; default: 160 -> 1.60)",
    )
    parser.add_argument(
        "--per_image_gamma",
        type=_str2bool,
        default=True,
        help="Sample an independent random gamma per image in each batch instead of one batch-wide scalar (default: True)",
    )
    parser.add_argument(
        "--dark_noise_prob",
        type=float,
        default=0.25,
        help="Probability of injecting light low-light ISO Gaussian+shot noise per image on GPU (default: 0.25, 0 disables)",
    )
    parser.add_argument(
        "--dark_noise_std",
        type=float,
        default=0.02,
        help="Max std for low-light ISO noise augmentation on [0, 1] float32 images (default: 0.02)",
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
