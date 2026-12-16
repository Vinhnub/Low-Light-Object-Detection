"""
Pre-Fix & Post-Fix Miss Root-Cause Diagnostic Tool (`tools/diagnose_miss_breakdown.py`).

Classifies every missed Ground-Truth object (`@conf=0.25, IoU=0.50, NMS IoU=0.60`) on
ExDark Val/Test AND on targeted hard cases (e.g. `2015_02399`, `2015_01796`, `2015_03731`) into:
  (A) low_conf_0.05_0.25          : Correct class & IoU>=0.50 box exists, dropped because conf in [0.05, 0.25)
  (B) suppressed_by_nms           : Raw pre-NMS anchor had same-class conf>=0.25 & IoU>=0.50, killed by NMS
  (C1) mislocalized_or_misclass   : Nearby pred (conf>=0.15) has IoU in [0.15, 0.50) or wrong class at IoU>=0.50
  (C2) active_p2_lost_at_p3       : No pred >=0.05, L02 (160x160) active inside GT but signal drops at L04 (80x80)
  (C3) weak_p2_p3_activation      : No pred >=0.05 and weak activation at both L02 (P2) and L04 (P3)

Also runs an NMS IoU threshold sweep (0.60 / 0.65 / 0.70), confidence sweep (0.05..0.40),
flags giant crowd boxes (`area_norm > 0.20`), and measures L02/L04 L2 feature energy stats.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from data.data import get_exdark_test_set, get_exdark_val_set
from data.dataset import collate_fn
from data.util import EXDARK_CLASSES, parse_label_file, xywhn2xyxy
from eval import build_eval_model
from net import non_max_suppression
from net.Yolov11.utils import de_parallel, scale_boxes, xywh2xyxy


def _box_iou_np(boxes1: np.ndarray, boxes2: np.ndarray) -> np.ndarray:
    """Compute pairwise IoU between (N, 4) and (M, 4) xyxy arrays."""
    if len(boxes1) == 0 or len(boxes2) == 0:
        return np.zeros((len(boxes1), len(boxes2)), dtype=np.float32)
    area1 = np.maximum(0.0, boxes1[:, 2] - boxes1[:, 0]) * np.maximum(0.0, boxes1[:, 3] - boxes1[:, 1])
    area2 = np.maximum(0.0, boxes2[:, 2] - boxes2[:, 0]) * np.maximum(0.0, boxes2[:, 3] - boxes2[:, 1])
    lt = np.maximum(boxes1[:, None, :2], boxes2[None, :, :2])
    rb = np.minimum(boxes1[:, None, 2:], boxes2[None, :, 2:])
    wh = np.maximum(0.0, rb - lt)
    inter = wh[..., 0] * wh[..., 1]
    union = area1[:, None] + area2[None, :] - inter + 1e-6
    return (inter / union).astype(np.float32)


def _greedy_match(
    preds: np.ndarray,
    gt_boxes: np.ndarray,
    gt_cls: np.ndarray,
    iou_match: float = 0.50,
) -> Tuple[np.ndarray, np.ndarray, int, int]:
    """
    Greedy confidence-sorted 1-to-1 TP matching.
    Args:
        preds: (M, 6) [x1, y1, x2, y2, conf, cls_id]
        gt_boxes: (G, 4) [x1, y1, x2, y2]
        gt_cls: (G,) int
    Returns:
        gt_matched: (G,) bool
        gt_matched_conf: (G,) float32
        tp_count: int
        fp_count: int
    """
    n_gt = len(gt_boxes)
    gt_matched = np.zeros(n_gt, dtype=bool)
    gt_matched_conf = np.zeros(n_gt, dtype=np.float32)
    if len(preds) == 0:
        return gt_matched, gt_matched_conf, 0, 0

    order = np.argsort(-preds[:, 4])
    preds_s = preds[order]
    iou_mat = _box_iou_np(preds_s[:, :4], gt_boxes) if n_gt > 0 else np.zeros((len(preds_s), 0))

    tp = 0
    fp = 0
    for pi in range(len(preds_s)):
        p_cls = int(preds_s[pi, 5])
        if n_gt == 0:
            fp += 1
            continue
        best_gi = -1
        best_iou = iou_match
        for gi in range(n_gt):
            if gt_matched[gi] or int(gt_cls[gi]) != p_cls:
                continue
            v = float(iou_mat[pi, gi])
            if v >= best_iou:
                best_iou = v
                best_gi = gi
        if best_gi >= 0:
            gt_matched[best_gi] = True
            gt_matched_conf[best_gi] = float(preds_s[pi, 4])
            tp += 1
        else:
            fp += 1
    return gt_matched, gt_matched_conf, tp, fp


def _load_gt_for_image(
    img_path: str,
    gt_dir: Optional[str],
    h0: int,
    w0: int,
    class_to_id: Dict[str, int],
) -> Tuple[np.ndarray, np.ndarray]:
    """Load GT boxes (G, 4) xyxy and classes (G,) in original pixel coordinates."""
    p_img = Path(img_path)
    stem = p_img.stem
    img_name = p_img.name
    split_name = p_img.parent.name
    candidates: List[Path] = []
    if gt_dir:
        g_root = Path(gt_dir)
        candidates.extend([
            g_root / f"{stem}.txt",
            g_root / f"{img_name}.txt",
            g_root / split_name / f"{stem}.txt",
            g_root / split_name / f"{img_name}.txt",
        ])
    # Standard Ultralytics/ExDark layout: <root>/images/<split>/<img.jpg> -> <root>/labels/<split>/<stem>.txt
    if len(p_img.parents) >= 3:
        ds_root = p_img.parents[2]
        candidates.extend([
            ds_root / "labels" / split_name / f"{stem}.txt",
            ds_root / "labels_raw" / split_name / f"{img_name}.txt",
            ds_root / "labels_raw" / split_name / f"{stem}.txt",
        ])
    candidates.append(p_img.parent.parent / "labels" / f"{stem}.txt")
    candidates.append(p_img.with_suffix(".txt"))

    lbl_path = next((c for c in candidates if c.exists()), None)
    if lbl_path is None:
        return np.zeros((0, 4), dtype=np.float32), np.zeros((0,), dtype=np.int64)

    rows = parse_label_file(str(lbl_path), w0, h0, class_to_id=class_to_id)
    if rows is None or len(rows) == 0:
        return np.zeros((0, 4), dtype=np.float32), np.zeros((0,), dtype=np.int64)

    arr = np.asarray(rows, dtype=np.float32)
    cls_ids = arr[:, 0].astype(np.int64)
    boxes = xywhn2xyxy(arr[:, 1:5], w=w0, h=h0)
    boxes[:, [0, 2]] = np.clip(boxes[:, [0, 2]], 0.0, float(w0))
    boxes[:, [1, 3]] = np.clip(boxes[:, [1, 3]], 0.0, float(h0))
    return boxes.astype(np.float32), cls_ids


def _orig_to_letterbox(
    boxes_xyxy: np.ndarray,
    ratio_pad: Any,
    img_h: int,
    img_w: int,
) -> np.ndarray:
    """Project original-image xyxy boxes into letterboxed tensor pixel coordinates."""
    if len(boxes_xyxy) == 0:
        return np.zeros((0, 4), dtype=np.float32)
    gain = ratio_pad[0]
    pad = ratio_pad[1]
    gy = float(gain[0]) if isinstance(gain, (tuple, list, np.ndarray)) else float(gain)
    gx = float(gain[1]) if isinstance(gain, (tuple, list, np.ndarray)) and len(gain) > 1 else gy
    px, py = float(pad[0]), float(pad[1])
    out = boxes_xyxy.copy().astype(np.float32)
    out[:, [0, 2]] = np.clip(out[:, [0, 2]] * gx + px, 0.0, float(img_w))
    out[:, [1, 3]] = np.clip(out[:, [1, 3]] * gy + py, 0.0, float(img_h))
    return out


def _sample_roi_energy(
    energy_map: np.ndarray,
    box_lb: np.ndarray,
    img_h: int,
    img_w: int,
) -> Tuple[float, float]:
    """Return (mean_abs_energy_in_roi, relative_ratio_vs_map_mean) on a 2D L2 energy map."""
    mh, mw = energy_map.shape
    map_mean = float(energy_map.mean()) + 1e-6
    x1 = int(np.floor(box_lb[0] / img_w * mw))
    y1 = int(np.floor(box_lb[1] / img_h * mh))
    x2 = int(np.ceil(box_lb[2] / img_w * mw))
    y2 = int(np.ceil(box_lb[3] / img_h * mh))
    x1 = max(0, min(mw - 1, x1))
    y1 = max(0, min(mh - 1, y1))
    x2 = max(x1 + 1, min(mw, x2))
    y2 = max(y1 + 1, min(mh, y2))
    patch = energy_map[y1:y2, x1:x2]
    roi_mean = float(patch.mean()) if patch.size > 0 else 0.0
    return roi_mean, roi_mean / map_mean


class P2P3ActivationHook:
    """Captures L02 (160x160 P2) and L04 (80x80 P3, post-bridge if present) L2 energy maps."""

    def __init__(self, model: torch.nn.Module):
        raw = de_parallel(model)
        self.handles = []
        self.maps: Dict[str, torch.Tensor] = {}

        if hasattr(raw, "model") and isinstance(raw.model, torch.nn.Sequential):
            self.handles.append(raw.model[2].register_forward_hook(self._save("l02")))
            l04_mod = getattr(raw, "llod_p2_bb_bridge", None)
            if l04_mod is None:
                l04_mod = raw.model[4]
            self.handles.append(l04_mod.register_forward_hook(self._save("l04")))

    def _save(self, name: str):
        def _hook(_mod, _inp, out):
            if isinstance(out, torch.Tensor):
                # L2-norm across channels -> [B, H, W] float32 on CPU
                l2 = torch.sqrt((out.detach().float().pow(2)).mean(dim=1) + 1e-12)
                self.maps[name] = l2.cpu()
        return _hook

    def clear(self) -> None:
        self.maps.clear()

    def close(self) -> None:
        for h in self.handles:
            h.remove()
        self.handles.clear()


def _extract_raw_candidates(
    pred_single: torch.Tensor,
    img_hw: Tuple[int, int],
    orig_hw: Tuple[int, int],
    ratio_pad: Any,
    min_conf: float = 0.05,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Extract pre-NMS decoded boxes and full class score vectors for anchors with max_score >= min_conf.
    Args:
        pred_single: (4 + nc, N_anchors) tensor
    Returns:
        boxes_orig: (K, 4) xyxy in original pixel coordinates
        cls_scores: (K, nc) float32 sigmoid scores
    """
    boxes_xywh = pred_single[:4, :].T  # (N, 4)
    scores = pred_single[4:, :].T      # (N, nc)
    max_scores = scores.max(dim=1).values
    keep = max_scores >= min_conf
    if not keep.any():
        return np.zeros((0, 4), dtype=np.float32), np.zeros((0, scores.shape[1]), dtype=np.float32)

    b_xyxy = xywh2xyxy(boxes_xywh[keep].clone())
    b_xyxy = scale_boxes(img_hw, b_xyxy, orig_hw, ratio_pad=ratio_pad)
    return b_xyxy.cpu().numpy().astype(np.float32), scores[keep].cpu().numpy().astype(np.float32)


def run_miss_diagnosis(
    weights: str,
    data_dir: str,
    split: str = "val",
    img_size: int = 640,
    batch_size: int = 16,
    op_conf: float = 0.25,
    op_iou: float = 0.60,
    low_conf_floor: float = 0.05,
    crowd_area_thres: float = 0.20,
    focus_stems: Optional[List[str]] = None,
    output_dir: str = "./miss_diagnosis",
    device: str = "cuda",
) -> Dict[str, Any]:
    os.makedirs(output_dir, exist_ok=True)
    focus_set = set(focus_stems or ["2015_02399", "2015_01796", "2015_03731"])
    class_names = EXDARK_CLASSES
    class_to_id = {c: i for i, c in enumerate(class_names)}
    for i, c in enumerate(class_names):
        class_to_id.setdefault(c.lower(), i)

    if device == "cuda" and not torch.cuda.is_available():
        device = "cpu"

    model, model_name, num_classes = build_eval_model(
        weights_path=weights,
        device=device,
        fuse=False,
    )
    model.eval()
    hook = P2P3ActivationHook(model)

    hyp = {"cache_images": False}
    if split.lower() == "test":
        ds = get_exdark_test_set(data_dir, size=img_size, hyp=hyp)
    else:
        ds = get_exdark_val_set(data_dir, size=img_size, hyp=hyp)

    p_data = Path(data_dir)
    gt_dir = None
    for cand in (
        p_data / "labels",
        p_data.parent.parent / "labels" / p_data.name,
        p_data.parent.parent / "labels_raw" / p_data.name,
    ):
        if cand.exists():
            gt_dir = str(cand)
            break
    loader = DataLoader(
        ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=0 if os.name == "nt" else 2,
        pin_memory=(device == "cuda"),
        collate_fn=collate_fn,
    )

    # Aggregate counters
    total_gt = 0
    total_tp = 0
    total_fp = 0
    total_miss = 0
    cause_counts: Counter = Counter()
    cause_non_crowd: Counter = Counter()
    cause_crowd: Counter = Counter()
    cause_by_size: Dict[str, Counter] = defaultdict(Counter)
    low_conf_bins: Counter = Counter()

    # Sweeps
    nms_ious = [0.60, 0.65, 0.70]
    nms_sweep = {str(iou): {"tp": 0, "fp": 0, "fn": 0} for iou in nms_ious}
    conf_sweep_vals = [0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.40]
    conf_sweep = {f"{c:.2f}": {"tp": 0, "fp": 0, "fn": 0} for c in conf_sweep_vals}

    # Global L02 / L04 feature energy tracking
    l02_global_means: List[float] = []
    l04_global_means: List[float] = []
    focus_details: Dict[str, Any] = {}

    with torch.no_grad():
        for batch in tqdm(loader, desc=f"Miss Diagnosis ({split})"):
            imgs, _targets, paths, shapes = batch[0], batch[1], batch[2], batch[3]
            imgs = imgs.to(device, non_blocking=True)
            img_h, img_w = int(imgs.shape[2]), int(imgs.shape[3])

            hook.clear()
            pred_out, _ = model(imgs)
            pred_f = pred_out.float()

            l02_batch = hook.maps.get("l02")  # [B, 160, 160]
            l04_batch = hook.maps.get("l04")  # [B, 80, 80]

            # Post-NMS at op_iou with low floor (0.05) so we can filter any conf >= 0.05 cleanly
            dets_by_iou = {}
            for niou in nms_ious:
                dets_by_iou[niou] = non_max_suppression(
                    pred_f,
                    conf_thres=low_conf_floor,
                    iou_thres=niou,
                    multi_label=False,
                    max_det=300,
                )

            for si in range(imgs.shape[0]):
                img_path = paths[si]
                stem = Path(img_path).stem
                h0, w0 = int(shapes[si][0][0]), int(shapes[si][0][1])
                ratio_pad = shapes[si][1]
                gt_boxes, gt_cls = _load_gt_for_image(img_path, gt_dir, h0, w0, class_to_id)
                n_gt = len(gt_boxes)
                total_gt += n_gt

                # Rescale post-NMS detections for each NMS IoU
                scaled_dets: Dict[float, np.ndarray] = {}
                for niou in nms_ious:
                    det = dets_by_iou[niou][si]
                    if len(det):
                        d_cl = det.clone()
                        d_cl[:, :4] = scale_boxes((img_h, img_w), d_cl[:, :4], (h0, w0), ratio_pad=ratio_pad)
                        scaled_dets[niou] = d_cl.cpu().numpy().astype(np.float32)
                    else:
                        scaled_dets[niou] = np.zeros((0, 6), dtype=np.float32)

                # NMS IoU sweep @ op_conf
                for niou in nms_ious:
                    d_op = scaled_dets[niou]
                    d_op = d_op[d_op[:, 4] >= op_conf] if len(d_op) else d_op
                    _, _, tp_i, fp_i = _greedy_match(d_op, gt_boxes, gt_cls, iou_match=0.50)
                    nms_sweep[str(niou)]["tp"] += tp_i
                    nms_sweep[str(niou)]["fp"] += fp_i
                    nms_sweep[str(niou)]["fn"] += (n_gt - tp_i)

                # Conf sweep @ op_iou
                base_dets_005 = scaled_dets[op_iou]
                for cval in conf_sweep_vals:
                    d_c = base_dets_005[base_dets_005[:, 4] >= cval] if len(base_dets_005) else base_dets_005
                    _, _, tp_c, fp_c = _greedy_match(d_c, gt_boxes, gt_cls, iou_match=0.50)
                    conf_sweep[f"{cval:.2f}"]["tp"] += tp_c
                    conf_sweep[f"{cval:.2f}"]["fp"] += fp_c
                    conf_sweep[f"{cval:.2f}"]["fn"] += (n_gt - tp_c)

                # Operating-point match (@ op_conf, op_iou)
                op_dets = base_dets_005[base_dets_005[:, 4] >= op_conf] if len(base_dets_005) else base_dets_005
                gt_matched, gt_matched_conf, tp_op, fp_op = _greedy_match(op_dets, gt_boxes, gt_cls, iou_match=0.50)
                total_tp += tp_op
                total_fp += fp_op
                n_miss = n_gt - tp_op
                total_miss += n_miss

                l02_map = l02_batch[si].numpy() if l02_batch is not None else None
                l04_map = l04_batch[si].numpy() if l04_batch is not None else None
                if l02_map is not None:
                    l02_global_means.append(float(l02_map.mean()))
                if l04_map is not None:
                    l04_global_means.append(float(l04_map.mean()))

                # Raw pre-NMS candidates (only compute when there are misses or focus stem)
                is_focus = stem in focus_set
                raw_boxes = np.zeros((0, 4), dtype=np.float32)
                raw_scores = np.zeros((0, num_classes), dtype=np.float32)
                if n_miss > 0 or is_focus:
                    raw_boxes, raw_scores = _extract_raw_candidates(
                        pred_f[si], (img_h, img_w), (h0, w0), ratio_pad, min_conf=low_conf_floor
                    )

                gt_lb = _orig_to_letterbox(gt_boxes, ratio_pad, img_h, img_w)
                img_rgb_gray = None
                if is_focus or n_miss > 0:
                    img_t = imgs[si].detach().float().cpu().numpy()
                    img_rgb_gray = 0.299 * img_t[0] + 0.587 * img_t[1] + 0.114 * img_t[2]

                iou_raw_gt = _box_iou_np(raw_boxes, gt_boxes) if (len(raw_boxes) > 0 and n_gt > 0) else np.zeros((0, n_gt))
                iou_nms005_gt = (
                    _box_iou_np(base_dets_005[:, :4], gt_boxes)
                    if (len(base_dets_005) > 0 and n_gt > 0)
                    else np.zeros((0, n_gt))
                )
                # Also check NMS 0.70 recovery
                dets_070_op = scaled_dets[0.70]
                dets_070_op = dets_070_op[dets_070_op[:, 4] >= op_conf] if len(dets_070_op) else dets_070_op
                gt_matched_070, _, _, _ = _greedy_match(dets_070_op, gt_boxes, gt_cls, iou_match=0.50)

                focus_gt_rows = []
                for gi in range(n_gt):
                    gcls = int(gt_cls[gi])
                    gbox = gt_boxes[gi]
                    glb = gt_lb[gi]
                    bw_o = max(0.0, float(gbox[2] - gbox[0]))
                    bh_o = max(0.0, float(gbox[3] - gbox[1]))
                    area_norm = (bw_o * bh_o) / max(1.0, float(w0 * h0))
                    is_crowd = area_norm > crowd_area_thres

                    area_640 = max(0.0, float(glb[2] - glb[0])) * max(0.0, float(glb[3] - glb[1]))
                    size_bucket = "small" if area_640 < 1024.0 else ("medium" if area_640 < 9216.0 else "large")

                    l02_abs, l02_rel = (
                        _sample_roi_energy(l02_map, glb, img_h, img_w) if l02_map is not None else (0.0, 0.0)
                    )
                    l04_abs, l04_rel = (
                        _sample_roi_energy(l04_map, glb, img_h, img_w) if l04_map is not None else (0.0, 0.0)
                    )
                    local_luma = 0.0
                    if img_rgb_gray is not None:
                        lx1, ly1 = max(0, int(glb[0])), max(0, int(glb[1]))
                        lx2, ly2 = min(img_w, max(lx1 + 1, int(glb[2]))), min(img_h, max(ly1 + 1, int(glb[3])))
                        local_luma = float(img_rgb_gray[ly1:ly2, lx1:lx2].mean())

                    if gt_matched[gi]:
                        if is_focus:
                            focus_gt_rows.append(
                                {
                                    "gt_idx": gi,
                                    "class": class_names[gcls] if 0 <= gcls < len(class_names) else str(gcls),
                                    "status": "TP",
                                    "matched_conf": round(float(gt_matched_conf[gi]), 4),
                                    "size_bucket": size_bucket,
                                    "area_norm": round(area_norm, 4),
                                    "is_crowd_gt": is_crowd,
                                    "local_luma": round(local_luma, 4),
                                    "l02_rel": round(l02_rel, 3),
                                    "l04_rel": round(l04_rel, 3),
                                }
                            )
                        continue

                    # Missed GT: inspect raw pre-NMS and post-NMS candidates
                    best_raw_same_conf = 0.0
                    best_raw_same_iou = 0.0
                    best_raw_any_conf = 0.0
                    best_raw_any_cls = -1
                    best_raw_any_iou = 0.0
                    best_raw_loc_conf = 0.0
                    best_raw_loc_iou = 0.0

                    if len(raw_boxes) > 0:
                        ious_g = iou_raw_gt[:, gi]
                        # Same-class IoU >= 0.50
                        mask_iou50 = ious_g >= 0.50
                        if mask_iou50.any():
                            same_scores_50 = raw_scores[mask_iou50, gcls]
                            idx_best = int(np.argmax(same_scores_50))
                            best_raw_same_conf = float(same_scores_50[idx_best])
                            best_raw_same_iou = float(ious_g[mask_iou50][idx_best])

                            any_scores_50 = raw_scores[mask_iou50].max(axis=1)
                            idx_any = int(np.argmax(any_scores_50))
                            best_raw_any_conf = float(any_scores_50[idx_any])
                            best_raw_any_cls = int(np.argmax(raw_scores[mask_iou50][idx_any]))
                            best_raw_any_iou = float(ious_g[mask_iou50][idx_any])

                        # Same-class mislocalized IoU in [0.15, 0.50)
                        mask_loc = (ious_g >= 0.15) & (ious_g < 0.50)
                        if mask_loc.any():
                            loc_scores = raw_scores[mask_loc, gcls]
                            idx_loc = int(np.argmax(loc_scores))
                            best_raw_loc_conf = float(loc_scores[idx_loc])
                            best_raw_loc_iou = float(ious_g[mask_loc][idx_loc])

                    # Post-NMS low-conf check (@ op_iou)
                    best_nms_low_conf = 0.0
                    if len(base_dets_005) > 0:
                        ious_n = iou_nms005_gt[:, gi]
                        m_n = (ious_n >= 0.50) & (base_dets_005[:, 5].astype(np.int64) == gcls)
                        if m_n.any():
                            best_nms_low_conf = float(base_dets_005[m_n, 4].max())

                    # Root-cause priority classification
                    if best_raw_same_conf >= op_conf:
                        cause = "suppressed_by_nms"
                    elif max(best_nms_low_conf, best_raw_same_conf) >= low_conf_floor:
                        cause = "low_conf_0.05_0.25"
                        sc = max(best_nms_low_conf, best_raw_same_conf)
                        if sc >= 0.15:
                            low_conf_bins["[0.15, 0.25)"] += 1
                        elif sc >= 0.10:
                            low_conf_bins["[0.10, 0.15)"] += 1
                        else:
                            low_conf_bins["[0.05, 0.10)"] += 1
                    elif best_raw_loc_conf >= 0.15 or (best_raw_any_conf >= 0.15 and best_raw_any_cls != gcls):
                        cause = "mislocalized_or_misclassified"
                    elif l02_rel >= 1.05 and (l04_rel < 0.85 * l02_rel or l04_rel < 0.90):
                        cause = "active_p2_lost_at_p3"
                    else:
                        cause = "weak_p2_p3_activation"

                    cause_counts[cause] += 1
                    cause_by_size[size_bucket][cause] += 1
                    if is_crowd:
                        cause_crowd[cause] += 1
                    else:
                        cause_non_crowd[cause] += 1

                    if is_focus:
                        focus_gt_rows.append(
                            {
                                "gt_idx": gi,
                                "class": class_names[gcls] if 0 <= gcls < len(class_names) else str(gcls),
                                "status": "MISS",
                                "cause": cause,
                                "recovered_by_nms_0.70": bool(gt_matched_070[gi]),
                                "best_raw_same_conf": round(best_raw_same_conf, 4),
                                "best_nms_low_conf": round(best_nms_low_conf, 4),
                                "best_raw_same_iou": round(best_raw_same_iou, 3),
                                "best_raw_loc_conf": round(best_raw_loc_conf, 4),
                                "best_raw_loc_iou": round(best_raw_loc_iou, 3),
                                "best_raw_any_conf": round(best_raw_any_conf, 4),
                                "best_raw_any_cls": (
                                    class_names[best_raw_any_cls]
                                    if 0 <= best_raw_any_cls < len(class_names)
                                    else ""
                                ),
                                "size_bucket": size_bucket,
                                "area_norm": round(area_norm, 4),
                                "is_crowd_gt": is_crowd,
                                "local_luma": round(local_luma, 4),
                                "l02_rel": round(l02_rel, 3),
                                "l04_rel": round(l04_rel, 3),
                            }
                        )

                if is_focus:
                    miss_causes_img = Counter(r["cause"] for r in focus_gt_rows if r["status"] == "MISS")
                    focus_details[stem] = {
                        "image_path": img_path,
                        "orig_hw": [h0, w0],
                        "n_gt": n_gt,
                        "tp_at_0.25": tp_op,
                        "fp_at_0.25": fp_op,
                        "miss_at_0.25": n_miss,
                        "crowd_gt_count": sum(1 for r in focus_gt_rows if r["is_crowd_gt"]),
                        "l02_mean_l2": round(float(l02_map.mean()), 4) if l02_map is not None else 0.0,
                        "l04_mean_l2": round(float(l04_map.mean()), 4) if l04_map is not None else 0.0,
                        "miss_cause_counts": dict(miss_causes_img),
                        "gt_breakdown": focus_gt_rows,
                    }

    hook.close()

    def _add_prf(d: Dict[str, int]) -> Dict[str, Any]:
        tp_, fp_, fn_ = d["tp"], d["fp"], d["fn"]
        p = tp_ / max(1, tp_ + fp_)
        r = tp_ / max(1, tp_ + fn_)
        f1 = 2 * p * r / max(1e-9, p + r)
        return {**d, "precision": round(p * 100.0, 2), "recall": round(r * 100.0, 2), "f1": round(f1 * 100.0, 2)}

    summary = {
        "weights": weights,
        "model_name": model_name,
        "split": split,
        "op_conf": op_conf,
        "op_iou": op_iou,
        "totals": {
            "gt": total_gt,
            "tp": total_tp,
            "fp": total_fp,
            "miss": total_miss,
            "precision_pct": round(total_tp / max(1, total_tp + total_fp) * 100.0, 2),
            "recall_pct": round(total_tp / max(1, total_gt) * 100.0, 2),
            "f1_pct": round(
                (2 * total_tp / max(1, 2 * total_tp + total_fp + total_miss)) * 100.0, 2
            ),
        },
        "backbone_energy_mean": {
            "l02_p2_l2": round(float(np.mean(l02_global_means)), 4) if l02_global_means else 0.0,
            "l04_p3_l2": round(float(np.mean(l04_global_means)), 4) if l04_global_means else 0.0,
            "l04_over_l02_ratio": round(
                float(np.mean(l04_global_means)) / max(1e-6, float(np.mean(l02_global_means))), 4
            )
            if l02_global_means and l04_global_means
            else 0.0,
        },
        "miss_causes_all": {
            k: {"count": int(v), "pct_of_miss": round(v / max(1, total_miss) * 100.0, 2)}
            for k, v in cause_counts.most_common()
        },
        "miss_causes_non_crowd": dict(cause_non_crowd),
        "miss_causes_crowd": dict(cause_crowd),
        "miss_causes_by_size": {sz: dict(cnt) for sz, cnt in cause_by_size.items()},
        "low_conf_sub_bins": dict(low_conf_bins),
        "nms_iou_sweep_at_op_conf": {k: _add_prf(v) for k, v in nms_sweep.items()},
        "conf_sweep_at_op_iou": {k: _add_prf(v) for k, v in conf_sweep.items()},
        "focus_cases": focus_details,
    }

    json_path = Path(output_dir) / "miss_breakdown_summary.json"
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    # Write concise Markdown diagnostic summary
    md_lines = [
        f"# Miss Root-Cause Breakdown (`{split}` | `{Path(weights).name}`)",
        "",
        f"- **Operating Point:** `conf >= {op_conf}`, `NMS IoU = {op_iou}`, `match IoU = 0.50`",
        f"- **Totals:** `GT = {total_gt}` | `TP = {total_tp}` | `FP = {total_fp}` | `MISS = {total_miss}` "
        f"(`P = {summary['totals']['precision_pct']}%`, `R = {summary['totals']['recall_pct']}%`, `F1 = {summary['totals']['f1_pct']}%`)",
        f"- **Mean Backbone L2 Energy:** `L02 (160x160) = {summary['backbone_energy_mean']['l02_p2_l2']}` -> "
        f"`L04 (80x80) = {summary['backbone_energy_mean']['l04_p3_l2']}` "
        f"(Ratio `L04/L02 = {summary['backbone_energy_mean']['l04_over_l02_ratio']}`)",
        "",
        "## 1. Dataset-Wide Miss Cause Breakdown",
        "| Root Cause | Count | % of Miss | Non-Crowd | Crowd (>20% area) | Small | Medium | Large |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    ordered_causes = [
        "low_conf_0.05_0.25",
        "suppressed_by_nms",
        "mislocalized_or_misclassified",
        "active_p2_lost_at_p3",
        "weak_p2_p3_activation",
    ]
    for c in ordered_causes:
        cnt = cause_counts.get(c, 0)
        pct = cnt / max(1, total_miss) * 100.0
        md_lines.append(
            f"| `{c}` | {cnt} | {pct:.2f}% | {cause_non_crowd.get(c, 0)} | {cause_crowd.get(c, 0)} "
            f"| {cause_by_size['small'].get(c, 0)} | {cause_by_size['medium'].get(c, 0)} | {cause_by_size['large'].get(c, 0)} |"
        )

    md_lines.extend(
        [
            "",
            "## 2. NMS IoU Sweep (`conf >= 0.25`)",
            "| NMS IoU | TP | FP | FN (Miss) | Precision | Recall | F1 |",
            "|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for k, v in summary["nms_iou_sweep_at_op_conf"].items():
        md_lines.append(
            f"| {k} | {v['tp']} | {v['fp']} | {v['fn']} | {v['precision']:.2f}% | {v['recall']:.2f}% | {v['f1']:.2f}% |"
        )

    md_lines.extend(
        [
            "",
            "## 3. Confidence Threshold Sweep (`NMS IoU = 0.60`)",
            "| Conf | TP | FP | FN (Miss) | Precision | Recall | F1 |",
            "|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for k, v in summary["conf_sweep_at_op_iou"].items():
        md_lines.append(
            f"| {k} | {v['tp']} | {v['fp']} | {v['fn']} | {v['precision']:.2f}% | {v['recall']:.2f}% | {v['f1']:.2f}% |"
        )

    md_lines.append("")
    md_lines.append("## 4. Hard Focus Cases")
    for stem, info in focus_details.items():
        md_lines.append(
            f"### `{stem}` (`GT={info['n_gt']}`, `TP={info['tp_at_0.25']}`, `FP={info['fp_at_0.25']}`, "
            f"`MISS={info['miss_at_0.25']}`, `CrowdGT={info['crowd_gt_count']}`, "
            f"`L02={info['l02_mean_l2']}`, `L04={info['l04_mean_l2']}`)"
        )
        md_lines.append(f"- Miss causes: `{info['miss_cause_counts']}`")
        md_lines.append(
            "| GT# | Class | Status/Cause | Size | Area% | Crowd | Luma | RawConf | NMS0.70? | L02 rel | L04 rel |"
        )
        md_lines.append("|---:|---|---|---|---:|:---:|---:|---:|:---:|---:|---:|")
        for r in info["gt_breakdown"]:
            st = r["status"] if r["status"] == "TP" else r["cause"]
            rc = r.get("matched_conf", r.get("best_raw_same_conf", 0.0))
            rec = "-" if r["status"] == "TP" else ("YES" if r.get("recovered_by_nms_0.70") else "no")
            md_lines.append(
                f"| {r['gt_idx']} | {r['class']} | `{st}` | {r['size_bucket']} | {r['area_norm']*100:.1f}% "
                f"| {'Y' if r['is_crowd_gt'] else 'N'} | {r['local_luma']:.3f} | {rc:.3f} | {rec} "
                f"| {r['l02_rel']:.2f} | {r['l04_rel']:.2f} |"
            )
        md_lines.append("")

    md_path = Path(output_dir) / "miss_breakdown_report.md"
    with open(md_path, "w", encoding="utf-8") as f:
        f.write("\n".join(md_lines))

    print(f"\n[Miss Diagnosis] Saved JSON -> {json_path}")
    print(f"[Miss Diagnosis] Saved MD   -> {md_path}")
    print(f"[Miss Diagnosis] Summary    -> {summary['totals']} | Causes: {dict(cause_counts)}")
    return summary


def main():
    parser = argparse.ArgumentParser(description="Pre-Fix / Post-Fix Miss Root-Cause Diagnostic Tool")
    parser.add_argument("--weights", type=str, required=True, help="Path to trained checkpoint (.pth)")
    parser.add_argument("--data_dir", type=str, required=True, help="Path to ExDark val/test split dir")
    parser.add_argument("--split", type=str, default="val", choices=["val", "test"])
    parser.add_argument("--img_size", type=int, default=640)
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--op_conf", type=float, default=0.25)
    parser.add_argument("--op_iou", type=float, default=0.60)
    parser.add_argument("--low_conf_floor", type=float, default=0.05)
    parser.add_argument("--crowd_area_thres", type=float, default=0.20)
    parser.add_argument(
        "--focus_stems",
        nargs="+",
        default=["2015_02399", "2015_01796", "2015_03731"],
        help="Image stems for box-by-box breakdown",
    )
    parser.add_argument("--output_dir", type=str, default="./miss_diagnosis")
    parser.add_argument("--device", type=str, default="cuda")
    args = parser.parse_args()

    run_miss_diagnosis(
        weights=args.weights,
        data_dir=args.data_dir,
        split=args.split,
        img_size=args.img_size,
        batch_size=args.batch_size,
        op_conf=args.op_conf,
        op_iou=args.op_iou,
        low_conf_floor=args.low_conf_floor,
        crowd_area_thres=args.crowd_area_thres,
        focus_stems=args.focus_stems,
        output_dir=args.output_dir,
        device=args.device,
    )


if __name__ == "__main__":
    main()
