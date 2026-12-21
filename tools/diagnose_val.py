"""
Standalone ExDark Validation Diagnostics Tool (`tools/diagnose_val.py`).

Evaluates a trained checkpoint strictly at `imgSize=640` (no TTA, fused FP32) on Val
and reports:
  1. Overall & per-class metrics (`mAP50, mAP75, mAP50_95, P, R, F1, TP, FP, FN, best_conf`)
  2. Brightness-stratified Val mAP (`extreme_dark <0.10`, `very_dark 0.10-0.20`, `low_light >=0.20`)
  3. Scale-stratified Val mAP (`small <32^2`, `medium 32^2-96^2`, `large >=96^2` in 640 letterbox px)
  4. Prediction density stats (`avg_boxes_per_img`, `pct_images_at_max_det_300`)
  5. Learned LLOD module diagnostics (`hdr_alpha`, `k_dark`, `k_glare`, proj L2, gate gammas)
"""

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Dict, List

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from data.data import get_exdark_val_set
from data.dataset import collate_fn
from data.util import EXDARK_CLASSES
from eval import build_eval_model, eval as run_eval
from measure import ObjectDetectionEvaluator, parse_ground_truth_file


def _evaluate_subset(
    image_ids: List[str],
    gt_map: Dict[str, List],
    preds: Dict[str, List],
    class_names: List[str],
    conf_thres: float = 0.001,
    box_filter_fn=None,
) -> Dict:
    evaluator = ObjectDetectionEvaluator(class_names=class_names, method="coco")
    for img_id in image_ids:
        for cname, box in gt_map.get(img_id, []):
            if box_filter_fn is None or box_filter_fn(img_id, box):
                evaluator.add_ground_truth(img_id, cname, box)
        for cid, score, box in preds.get(img_id, []):
            if box_filter_fn is None or box_filter_fn(img_id, box):
                evaluator.add_prediction(img_id, int(cid), float(score), box)
    return evaluator.evaluate(conf_threshold=conf_thres)


def _compact_metrics(res: Dict) -> Dict:
    return {
        "mAP50": round(float(res["mAP50"]), 4),
        "mAP75": round(float(res["mAP75"]), 4),
        "mAP50_95": round(float(res["mAP50_95"]), 4),
        "precision": round(float(res["mean_precision"]), 4),
        "recall": round(float(res["mean_recall"]), 4),
        "f1": round(float(res["mean_f1"]), 4),
        "tp": int(res["total_tp"]),
        "fp": int(res["total_fp"]),
        "fn": int(res["total_fn"]),
        "best_conf": round(float(res["best_conf_threshold"]), 4),
    }


def _collect_llod_diagnostics(model: torch.nn.Module) -> Dict:
    diag = {"llod_cfg": getattr(model, "llod_cfg", None)}
    stem = getattr(model, "llod_stem_adapter", None)
    if stem is not None:
        k_dark = float((F.softplus(stem.raw_k_dark.detach().float()) + 1.0).item())
        k_glare = float((F.softplus(stem.raw_k_glare.detach().float()) + 0.05).item())
        stem_info = {
            "k_dark": round(k_dark, 5),
            "k_glare": round(k_glare, 5),
            "proj_w_l2": round(float(stem.proj.weight.detach().float().norm().item()), 5),
            "proj_b_l2": round(float(stem.proj.bias.detach().float().norm().item()), 5),
        }
        if hasattr(stem, "hdr_alpha"):
            alpha = float(stem.hdr_alpha.detach().float().item())
            stem_info["hdr_alpha"] = round(alpha, 5)
            stem_info["hdr_alpha_tanh"] = round(float(np.tanh(alpha)), 5)
        diag["stem"] = stem_info

    p2b = getattr(model, "llod_p2_bridge", None)
    if p2b is not None:
        diag["p2_bridge"] = {
            "proj_w_l2": round(float(p2b.proj.weight.detach().float().norm().item()), 5),
            "proj_b_l2": round(float(p2b.proj.bias.detach().float().norm().item()), 5),
        }

    gates = getattr(model, "llod_contrast_gates", None)
    if gates is not None:
        g_info = {}
        for k, g in gates.items():
            rg = g.res_gamma.detach().float()
            g_info[k] = {
                "gamma_l2": round(float(rg.norm().item()), 5),
                "gamma_mean": round(float(rg.mean().item()), 5),
                "gamma_abs_max": round(float(rg.abs().max().item()), 5),
            }
        diag["contrast_gates"] = g_info
    return diag


def main():
    parser = argparse.ArgumentParser(description="ExDark Val Diagnostic Evaluator")
    parser.add_argument("--weights", type=str, required=True)
    parser.add_argument("--data_dir", type=str, default="./dataset/ExDark/images/val")
    parser.add_argument("--gt_dir", type=str, default="./dataset/ExDark/labels_raw/val")
    parser.add_argument("--imgSize", type=int, default=640)
    parser.add_argument("--batchSize", type=int, default=16)
    parser.add_argument("--threads", type=int, default=0)
    parser.add_argument("--conf_thres", type=float, default=0.001)
    parser.add_argument("--iou_thres", type=float, default=0.6)
    parser.add_argument("--max_det", type=int, default=300)
    parser.add_argument("--out", type=str, required=True)
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model, model_name, num_classes = build_eval_model(
        weights_path=args.weights,
        device=device,
        fuse=True,
    )
    llod_diag = _collect_llod_diagnostics(model)

    dataset = get_exdark_val_set(args.data_dir, size=args.imgSize)
    loader = DataLoader(
        dataset,
        batch_size=min(args.batchSize, len(dataset)),
        shuffle=False,
        num_workers=args.threads,
        pin_memory=(device == "cuda"),
        collate_fn=collate_fn,
    )

    preds = run_eval(
        model=model,
        testing_data_loader=loader,
        model_path=None,
        output_folder=None,
        class_names=EXDARK_CLASSES,
        device=device,
        conf_thres=args.conf_thres,
        iou_thres=args.iou_thres,
        max_det=args.max_det,
        half=False,
        save_txt=False,
        return_preds=True,
        verbose=True,
        desc="Diagnosing Val (fused FP32, imgSize=640)",
    )

    # Load GT boxes and compute image mean brightness + scale factor to 640 letterbox px
    img_ids: List[str] = []
    gt_map: Dict[str, List] = {}
    img_luma: Dict[str, float] = {}
    img_gain: Dict[str, float] = {}
    for p in dataset.im_files:
        stem = Path(p).stem
        img_ids.append(stem)
        im = cv2.imread(p)
        if im is not None:
            h0, w0 = im.shape[:2]
            img_gain[stem] = min(float(args.imgSize) / max(1, h0), float(args.imgSize) / max(1, w0))
            b, g, r = im[..., 0].astype(np.float32), im[..., 1].astype(np.float32), im[..., 2].astype(np.float32)
            y = (0.299 * r + 0.587 * g + 0.114 * b) / 255.0
            img_luma[stem] = float(y.mean())
        else:
            img_gain[stem] = 1.0
            img_luma[stem] = 0.15

        gt_path = os.path.join(args.gt_dir, f"{stem}.txt")
        if not os.path.exists(gt_path):
            gt_path = os.path.join(args.gt_dir, f"{Path(p).name}.txt")
        gt_map[stem] = parse_ground_truth_file(gt_path, dataset_type="exdark")

    # 1. Overall & per-class
    overall_res = _evaluate_subset(img_ids, gt_map, preds, EXDARK_CLASSES, conf_thres=args.conf_thres)
    per_class = {
        cname: {
            k: (round(float(v), 4) if isinstance(v, float) else int(v))
            for k, v in d.items()
        }
        for cname, d in overall_res["per_class"].items()
    }

    # 2. Brightness-stratified
    buckets = {
        "extreme_dark": [i for i in img_ids if img_luma[i] < 0.10],
        "very_dark": [i for i in img_ids if 0.10 <= img_luma[i] < 0.20],
        "low_light": [i for i in img_ids if img_luma[i] >= 0.20],
    }
    by_brightness = {}
    for bname, ids in buckets.items():
        if ids:
            bres = _evaluate_subset(ids, gt_map, preds, EXDARK_CLASSES, conf_thres=args.conf_thres)
            info = _compact_metrics(bres)
            info["num_images"] = len(ids)
            by_brightness[bname] = info

    # 3. Scale-stratified (area in 640 letterbox px)
    def _scaled_area(stem: str, box: List[float]) -> float:
        g = img_gain.get(stem, 1.0)
        return max(0.0, (box[2] - box[0]) * g) * max(0.0, (box[3] - box[1]) * g)

    by_scale = {}
    for sname, lo, hi in [
        ("small_lt32", 0.0, 32.0**2),
        ("medium_32_96", 32.0**2, 96.0**2),
        ("large_ge96", 96.0**2, float("inf")),
    ]:
        sres = _evaluate_subset(
            img_ids,
            gt_map,
            preds,
            EXDARK_CLASSES,
            conf_thres=args.conf_thres,
            box_filter_fn=lambda st, bx, _lo=lo, _hi=hi: (_lo <= _scaled_area(st, bx) < _hi),
        )
        info = _compact_metrics(sres)
        info["num_gt"] = int(sum(d["targets"] for d in sres["per_class"].values()))
        by_scale[sname] = info

    # 4. Prediction density
    counts = np.array([len(preds.get(i, [])) for i in img_ids], dtype=np.float32)
    density = {
        "avg_boxes_per_img": round(float(counts.mean()), 2) if len(counts) else 0.0,
        "median_boxes_per_img": round(float(np.median(counts)), 2) if len(counts) else 0.0,
        "pct_images_at_max_det": round(float((counts >= args.max_det).mean() * 100.0), 2) if len(counts) else 0.0,
    }

    summary = {
        "weights": args.weights,
        "model_name": model_name,
        "num_classes": num_classes,
        "imgSize": args.imgSize,
        "conf_thres": args.conf_thres,
        "iou_thres": args.iou_thres,
        "max_det": args.max_det,
        "overall": _compact_metrics(overall_res),
        "per_class": per_class,
        "by_brightness": by_brightness,
        "by_scale": by_scale,
        "density": density,
        "llod_diagnostics": llod_diag,
    }

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    ov = summary["overall"]
    print(
        f"\n[Val Diag] mAP50={ov['mAP50']:.4f} | mAP75={ov['mAP75']:.4f} | "
        f"mAP50:95={ov['mAP50_95']:.4f} | P={ov['precision']:.4f} | R={ov['recall']:.4f} | "
        f"F1={ov['f1']:.4f} (best_conf={ov['best_conf']:.2f})"
    )
    print(
        f"[Density] avg={density['avg_boxes_per_img']} boxes/img | "
        f"median={density['median_boxes_per_img']} | at_max_det={density['pct_images_at_max_det']}%"
    )
    print("[By Brightness]")
    for k, v in by_brightness.items():
        print(f"  {k:14s} ({v['num_images']:4d} imgs): {v['mAP50']:.4f} / {v['mAP75']:.4f} / {v['mAP50_95']:.4f}")
    print("[By Scale]")
    for k, v in by_scale.items():
        print(f"  {k:14s} ({v['num_gt']:4d} GTs):  {v['mAP50']:.4f} / {v['mAP75']:.4f} / {v['mAP50_95']:.4f}")
    print("[Per Class AP50 / AP75 / AP50:95]")
    for cname, d in per_class.items():
        print(f"  {cname:10s}: {d['ap50']:.4f} / {d['ap75']:.4f} / {d['ap50_95']:.4f} (P={d['precision']:.3f}, R={d['recall']:.3f})")
    print(f"[LLOD] {json.dumps(llod_diag)}")
    print(f"===> Saved Val diagnostics JSON to: {args.out}")


if __name__ == "__main__":
    main()
