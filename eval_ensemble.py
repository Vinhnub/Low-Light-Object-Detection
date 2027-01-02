"""
Weighted Boxes Fusion (WBF) Multi-Model Ensemble Evaluation (`eval_ensemble.py`).
Pure NumPy/PyTorch implementation of Solovyev et al. (Image and Vision Computing 2021) —
ZERO external packages required!

Supports two modes:
  1. Direct Checkpoint Ensembling (`--weights ckpt1.pth ckpt2.pth [...]`):
     Automatically builds & loads heterogeneous checkpoints supported by this branch
     (e.g. `MEF-GDNeck v1`, `MEF-LoRA v1`, `MEF-GDNeck YOLOv11m`, vanilla `YOLOv11s/m`),
     runs fast FP16 inference (with optional horizontal-flip `--tta True`), fuses predictions
     via WBF, and evaluates using `measure.py` (exact COCO academic protocol).
  2. Prediction-Directory Ensembling (`--pred_dirs dir1 dir2 [...]`):
     Fuses exported `.txt` prediction folders (`<class> <conf> <x1> <y1> <x2> <y2>`) from
     ANY branch in the repository (including `S7`, `TensorGuard`, `MEF-GDNeck v2`, `TwinExposure`).
"""

import argparse
import json
import os
import time
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from data.data import (
    get_darkface_test_set,
    get_darkface_val_set,
    get_exdark_test_set,
    get_exdark_val_set,
)
from data.dataset import collate_fn
from eval import _str2bool, build_eval_model, get_class_names
from measure import metrics
from net import non_max_suppression
from net.Yolov11.utils import scale_boxes


def _iou_one_to_many(box: np.ndarray, boxes: np.ndarray) -> np.ndarray:
    """Compute IoU between a single box `(4,)` and `(K, 4)` array in `[x1, y1, x2, y2]` format."""
    xx1 = np.maximum(box[0], boxes[:, 0])
    yy1 = np.maximum(box[1], boxes[:, 1])
    xx2 = np.minimum(box[2], boxes[:, 2])
    yy2 = np.minimum(box[3], boxes[:, 3])
    inter = np.maximum(0.0, xx2 - xx1) * np.maximum(0.0, yy2 - yy1)
    area_a = np.maximum(0.0, box[2] - box[0]) * np.maximum(0.0, box[3] - box[1])
    area_b = np.maximum(0.0, boxes[:, 2] - boxes[:, 0]) * np.maximum(0.0, boxes[:, 3] - boxes[:, 1])
    return inter / np.maximum(area_a + area_b - inter, 1e-9)


def weighted_boxes_fusion_image(
    per_model_preds: Sequence[List[Tuple[int, float, List[float]]]],
    model_weights: Sequence[float],
    iou_thr: float = 0.55,
    skip_box_thr: float = 0.001,
    max_det: int = 300,
) -> List[Tuple[int, float, List[float]]]:
    """
    Fuse detections from `M` models for a single image using exact Weighted Boxes Fusion.

    Each item in `per_model_preds[m]` is `(cls_id, score, [x1, y1, x2, y2])`.
    Returns fused list of `(cls_id, fused_score, [x1, y1, x2, y2])` sorted descending by score.
    """
    num_models = len(per_model_preds)
    if num_models == 0:
        return []
    weights = [float(w) for w in model_weights]
    w_total = sum(weights)
    if w_total <= 0.0:
        weights = [1.0] * num_models
        w_total = float(num_models)

    # Group all candidate boxes by class id
    by_class: Dict[int, List[Tuple[float, float, int, np.ndarray]]] = {}
    for m_idx, preds in enumerate(per_model_preds):
        wm = weights[m_idx]
        for cls_id, score, box in preds:
            sc = float(score)
            if sc < skip_box_thr:
                continue
            x1, y1, x2, y2 = float(box[0]), float(box[1]), float(box[2]), float(box[3])
            if x2 <= x1 or y2 <= y1:
                continue
            by_class.setdefault(int(cls_id), []).append(
                (sc * wm, wm, m_idx, np.array([x1, y1, x2, y2], dtype=np.float64))
            )

    fused_all: List[Tuple[int, float, List[float]]] = []
    for cls_id, items in by_class.items():
        # Sort descending by weighted confidence
        items.sort(key=lambda x: x[0], reverse=True)

        # Clusters store running weighted sums for O(1) incremental center updates:
        #   sum_wbox: sum(w_score * box), sum_ws: sum(w_score), sum_wm: sum(model_weight)
        cluster_boxes: List[np.ndarray] = []
        cluster_sum_wbox: List[np.ndarray] = []
        cluster_sum_ws: List[float] = []
        cluster_sum_wm: List[float] = []

        for w_score, wm, _m_idx, box in items:
            if not cluster_boxes:
                cluster_boxes.append(box.copy())
                cluster_sum_wbox.append(box * w_score)
                cluster_sum_ws.append(w_score)
                cluster_sum_wm.append(wm)
                continue

            ious = _iou_one_to_many(box, np.asarray(cluster_boxes))
            best_idx = int(np.argmax(ious))
            if ious[best_idx] >= iou_thr:
                cluster_sum_wbox[best_idx] += box * w_score
                cluster_sum_ws[best_idx] += w_score
                cluster_sum_wm[best_idx] += wm
                cluster_boxes[best_idx] = cluster_sum_wbox[best_idx] / max(
                    cluster_sum_ws[best_idx], 1e-12
                )
            else:
                cluster_boxes.append(box.copy())
                cluster_sum_wbox.append(box * w_score)
                cluster_sum_ws.append(w_score)
                cluster_sum_wm.append(wm)

        for c_box, s_ws, s_wm in zip(cluster_boxes, cluster_sum_ws, cluster_sum_wm):
            # Penalize single-model predictions via w_total; guard against duplicate intra-model boxes
            denom = max(w_total, s_wm)
            fused_score = float(min(1.0, max(0.0, s_ws / denom)))
            if fused_score >= skip_box_thr:
                fused_all.append((cls_id, fused_score, [float(v) for v in c_box]))

    fused_all.sort(key=lambda x: x[1], reverse=True)
    if max_det > 0 and len(fused_all) > max_det:
        fused_all = fused_all[:max_det]
    return fused_all


def fuse_prediction_dicts(
    pred_dicts: Sequence[Dict[str, List[Tuple[int, float, List[float]]]]],
    model_weights: Sequence[float],
    iou_thr: float = 0.55,
    skip_box_thr: float = 0.001,
    max_det: int = 300,
) -> Dict[str, List[Tuple[int, float, List[float]]]]:
    """Apply WBF across all image stems present in `pred_dicts`."""
    all_stems = sorted({stem for d in pred_dicts for stem in d.keys()})
    fused: Dict[str, List[Tuple[int, float, List[float]]]] = {}
    for stem in all_stems:
        per_m = [d.get(stem, []) for d in pred_dicts]
        fused[stem] = weighted_boxes_fusion_image(
            per_m,
            model_weights=model_weights,
            iou_thr=iou_thr,
            skip_box_thr=skip_box_thr,
            max_det=max_det,
        )
    return fused


def _load_preds_from_txt_dir(
    pred_dir: str, class_names: List[str]
) -> Dict[str, List[Tuple[int, float, List[float]]]]:
    """Load `<class> <conf> <x1> <y1> <x2> <y2>` `.txt` predictions exported by `eval.py`."""
    c2i = {name: i for i, name in enumerate(class_names)}
    for i, name in enumerate(class_names):
        c2i.setdefault(name.lower(), i)
    preds: Dict[str, List[Tuple[int, float, List[float]]]] = {}
    for fn in sorted(os.listdir(pred_dir)):
        if not fn.endswith(".txt"):
            continue
        stem = Path(fn).stem
        items: List[Tuple[int, float, List[float]]] = []
        with open(os.path.join(pred_dir, fn), "r", encoding="utf-8") as f:
            for line in f:
                parts = line.strip().split()
                if len(parts) < 6:
                    continue
                cname = parts[0]
                if cname in c2i:
                    cid = c2i[cname]
                elif cname.lower() in c2i:
                    cid = c2i[cname.lower()]
                elif cname.isdigit():
                    cid = int(cname)
                else:
                    continue
                score = float(parts[1])
                box = [float(parts[2]), float(parts[3]), float(parts[4]), float(parts[5])]
                items.append((cid, score, box))
        preds[stem] = items
    return preds


def run_model_inference(
    model: torch.nn.Module,
    loader: DataLoader,
    device: str = "cuda",
    conf_thres: float = 0.001,
    iou_thres: float = 0.60,
    max_det: int = 300,
    half: bool = True,
    tta_hflip: bool = False,
    wbf_tta_iou: float = 0.55,
    desc: str = "Inference",
) -> Dict[str, List[Tuple[int, float, List[float]]]]:
    """Run FP16 inference (and optional horizontal-flip TTA fused via WBF) returning `in_memory_preds`."""
    model.eval()
    is_cuda = str(device).startswith("cuda")
    use_half = bool(half and is_cuda)
    is_e2e = bool(getattr(model, "end2end", False))
    preds_out: Dict[str, List[Tuple[int, float, List[float]]]] = {}

    if is_cuda:
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    n_imgs = 0

    with torch.no_grad():
        for batch in tqdm(loader, desc=desc):
            imgs, _targets, paths, shapes = batch[0], batch[1], batch[2], batch[3]
            imgs = imgs.to(device, non_blocking=True)
            img_h, img_w = imgs.shape[2], imgs.shape[3]
            n_imgs += imgs.shape[0]

            with torch.amp.autocast("cuda", enabled=use_half):
                pred_orig, _ = model(imgs)
            dets_orig = non_max_suppression(
                pred_orig.float(),
                conf_thres=conf_thres,
                iou_thres=iou_thres,
                multi_label=(conf_thres <= 0.01) and not is_e2e,
                max_det=max_det,
                end2end=is_e2e,
            )

            dets_flip = None
            if tta_hflip:
                imgs_f = torch.flip(imgs, dims=[3])
                with torch.amp.autocast("cuda", enabled=use_half):
                    pred_f, _ = model(imgs_f)
                dets_flip = non_max_suppression(
                    pred_f.float(),
                    conf_thres=conf_thres,
                    iou_thres=iou_thres,
                    multi_label=(conf_thres <= 0.01) and not is_e2e,
                    max_det=max_det,
                    end2end=is_e2e,
                )

            for si in range(imgs.shape[0]):
                stem = Path(paths[si]).stem
                h0, w0 = shapes[si][0]
                ratio_pad = shapes[si][1]

                def _decode(det_t: torch.Tensor, flipped: bool = False) -> List[Tuple[int, float, List[float]]]:
                    out_list: List[Tuple[int, float, List[float]]] = []
                    if det_t is None or len(det_t) == 0:
                        return out_list
                    dc = det_t.clone()
                    if flipped:
                        x1_old = dc[:, 0].clone()
                        x2_old = dc[:, 2].clone()
                        dc[:, 0] = float(img_w) - x2_old
                        dc[:, 2] = float(img_w) - x1_old
                    dc[:, :4] = scale_boxes((img_h, img_w), dc[:, :4], (h0, w0), ratio_pad=ratio_pad)
                    for row in dc.cpu().numpy():
                        out_list.append(
                            (int(row[5]), float(row[4]), [float(row[0]), float(row[1]), float(row[2]), float(row[3])])
                        )
                    return out_list

                p_o = _decode(dets_orig[si], flipped=False)
                if tta_hflip and dets_flip is not None:
                    p_f = _decode(dets_flip[si], flipped=True)
                    preds_out[stem] = weighted_boxes_fusion_image(
                        [p_o, p_f],
                        model_weights=[1.0, 1.0],
                        iou_thr=wbf_tta_iou,
                        skip_box_thr=conf_thres,
                        max_det=max_det,
                    )
                else:
                    preds_out[stem] = p_o

    if is_cuda:
        torch.cuda.synchronize()
    dt = max(time.perf_counter() - t0, 1e-6)
    print(f"===> {desc}: {n_imgs} imgs | {(dt / max(n_imgs, 1)) * 1000:.2f} ms/img | {n_imgs / dt:.2f} FPS")
    return preds_out


def main() -> None:
    parser = argparse.ArgumentParser(description="Weighted Boxes Fusion (WBF) Ensemble Evaluation")
    parser.add_argument("--weights", nargs="+", default=None, help="Paths to model `.pth` checkpoints")
    parser.add_argument("--pred_dirs", nargs="+", default=None, help="Optional `.txt` prediction dirs to fuse instead of checkpoints")
    parser.add_argument("--model_weights", nargs="+", type=float, default=None, help="Per-model WBF weights (default: equal 1.0)")
    parser.add_argument("--dataset", type=str, default="exdark", choices=["exdark", "darkface"])
    parser.add_argument("--split", type=str, default="test", choices=["val", "test"])
    parser.add_argument("--data_dir", type=str, required=True, help="Images directory for val/test split")
    parser.add_argument("--gt_dir", type=str, required=True, help="Ground-truth labels_raw directory")
    parser.add_argument("--imgSize", type=int, default=640)
    parser.add_argument("--batchSize", type=int, default=32)
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--half", type=_str2bool, default=True)
    parser.add_argument("--fuse", type=_str2bool, default=True)
    parser.add_argument("--conf_thres", type=float, default=0.001)
    parser.add_argument("--iou_thres", type=float, default=0.60)
    parser.add_argument("--wbf_iou_thr", type=float, default=0.55)
    parser.add_argument("--skip_box_thr", type=float, default=0.001)
    parser.add_argument("--max_det", type=int, default=300)
    parser.add_argument("--tta", type=_str2bool, default=False, help="Enable horizontal-flip TTA per model")
    parser.add_argument("--eval_individual", type=_str2bool, default=True, help="Print single-model mAP before WBF fusion")
    parser.add_argument("--save_txt_dir", type=str, default="", help="Optional directory to save fused `.txt` predictions")
    parser.add_argument("--save_json", type=str, default="", help="Optional path to save JSON summary")
    args = parser.parse_args()

    if not args.weights and not args.pred_dirs:
        raise ValueError("Provide either `--weights ckpt1 ckpt2 ...` or `--pred_dirs dir1 dir2 ...`.")

    class_names = get_class_names(args.dataset)
    device = args.device if (args.device == "cpu" or torch.cuda.is_available()) else "cpu"

    all_model_preds: List[Dict[str, List[Tuple[int, float, List[float]]]]] = []
    model_labels: List[str] = []

    if args.pred_dirs:
        for d in args.pred_dirs:
            print(f"===> Loading prediction directory: {d}")
            all_model_preds.append(_load_preds_from_txt_dir(d, class_names))
            model_labels.append(os.path.basename(os.path.normpath(d)))
    else:
        if args.dataset == "exdark":
            ds = (
                get_exdark_test_set(args.data_dir, size=args.imgSize, hyp={"cache_images": False})
                if args.split == "test"
                else get_exdark_val_set(args.data_dir, size=args.imgSize, hyp={"cache_images": False})
            )
        else:
            ds = (
                get_darkface_test_set(args.data_dir, size=args.imgSize, hyp={"cache_images": False})
                if args.split == "test"
                else get_darkface_val_set(args.data_dir, size=args.imgSize, hyp={"cache_images": False})
            )
        loader = DataLoader(
            dataset=ds,
            batch_size=args.batchSize,
            shuffle=False,
            num_workers=0 if os.name == "nt" else args.threads,
            pin_memory=device.startswith("cuda"),
            collate_fn=collate_fn,
        )

        for idx, wp in enumerate(args.weights):
            label = f"{Path(wp).parent.name}/{Path(wp).name}"
            print(f"\n===> [{idx + 1}/{len(args.weights)}] Building & running: {wp}")
            model, mname, nc = build_eval_model(wp, device=device, fuse=args.fuse)
            preds_i = run_model_inference(
                model=model,
                loader=loader,
                device=device,
                conf_thres=args.conf_thres,
                iou_thres=args.iou_thres,
                max_det=args.max_det,
                half=args.half,
                tta_hflip=args.tta,
                wbf_tta_iou=args.wbf_iou_thr,
                desc=f"Model {idx + 1} ({mname}, TTA={args.tta})",
            )
            all_model_preds.append(preds_i)
            model_labels.append(label)
            del model
            if device.startswith("cuda"):
                torch.cuda.empty_cache()

    n_models = len(all_model_preds)
    m_weights = (
        list(args.model_weights)
        if args.model_weights and len(args.model_weights) == n_models
        else [1.0] * n_models
    )

    indiv_summaries = {}
    if args.eval_individual and n_models > 1:
        for label, pdict in zip(model_labels, all_model_preds):
            print(f"\n--- Individual Check: {label} ---")
            res_i = metrics(
                pred_dir=None,
                label_dir=args.gt_dir,
                class_names=class_names,
                dataset_type=args.dataset,
                conf_thres=args.conf_thres,
                in_memory_preds=pdict,
            )
            indiv_summaries[label] = {
                "P": res_i["mean_precision"],
                "R": res_i["mean_recall"],
                "mAP50": res_i["mAP50"],
                "mAP75": res_i["mAP75"],
                "mAP50_95": res_i["mAP50_95"],
            }

    print(
        f"\n===> Running Weighted Boxes Fusion (models={n_models}, weights={m_weights}, "
        f"wbf_iou_thr={args.wbf_iou_thr}, skip_box_thr={args.skip_box_thr}, max_det={args.max_det}) ..."
    )
    t_wbf = time.perf_counter()
    fused_preds = fuse_prediction_dicts(
        all_model_preds,
        model_weights=m_weights,
        iou_thr=args.wbf_iou_thr,
        skip_box_thr=args.skip_box_thr,
        max_det=args.max_det,
    )
    print(f"===> WBF finished in {time.perf_counter() - t_wbf:.2f} s across {len(fused_preds)} images.")

    if args.save_txt_dir:
        os.makedirs(args.save_txt_dir, exist_ok=True)
        for stem, items in fused_preds.items():
            with open(os.path.join(args.save_txt_dir, f"{stem}.txt"), "w", encoding="utf-8") as pf:
                for cid, sc, box in items:
                    cname = class_names[cid] if 0 <= cid < len(class_names) else str(cid)
                    pf.write(f"{cname} {sc:.6f} {box[0]:.2f} {box[1]:.2f} {box[2]:.2f} {box[3]:.2f}\n")

    print("\n" + "=" * 104)
    print(f"  WEIGHTED BOXES FUSION ENSEMBLE REPORT ({n_models} models, weights={m_weights}, TTA={args.tta})")
    print("=" * 104)
    ens_res = metrics(
        pred_dir=None,
        label_dir=args.gt_dir,
        class_names=class_names,
        dataset_type=args.dataset,
        conf_thres=args.conf_thres,
        in_memory_preds=fused_preds,
    )

    if args.save_json:
        os.makedirs(os.path.dirname(os.path.abspath(args.save_json)), exist_ok=True)
        payload = {
            "models": model_labels,
            "model_weights": m_weights,
            "wbf_iou_thr": args.wbf_iou_thr,
            "tta": args.tta,
            "individual": indiv_summaries,
            "ensemble": {
                "P": ens_res["mean_precision"],
                "R": ens_res["mean_recall"],
                "mAP50": ens_res["mAP50"],
                "mAP75": ens_res["mAP75"],
                "mAP50_95": ens_res["mAP50_95"],
            },
        }
        with open(args.save_json, "w", encoding="utf-8") as jf:
            json.dump(payload, jf, indent=2)
        print(f"===> Saved ensemble summary JSON to {args.save_json}")


if __name__ == "__main__":
    main()
