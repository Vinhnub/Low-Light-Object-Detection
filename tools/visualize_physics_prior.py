"""
tools/visualize_physics_prior.py

Visualize internal feature & physics maps of `Huy-Parallel-Physics-Prior` (`v2.2`) on low-light
images (ExDark / DarkFace / custom):
  1. `01_m1_m2_physics_cues.png`:
       - Input RGB, Brightened Ref (display-only), M1 Illumination (L_fine), M1 Darkness Risk (D),
         M1 Retinex Reflectance (R), M2 Raw Haar Edge Energy, M2 Adaptive Threshold tau(D),
         M2 Denoised Haar Edge Energy.
  2. `02_m3_m4_gates_and_impact.png`:
       - M3 Semantic FG Suppression Gates (P3/80, P4/40, P5/20) + Final Detections.
       - Before vs After M3 ControlNet Injection on P3 (P3 -> P'3 -> |Delta P3| -> S_clean).
       - M4 Axial Boundary Ring (B_prob on N3) + Decoupled Cls (N3) vs Box (B3) + |Delta B3|.
  3. `raw_maps/`: Standalone borderless PNG maps for slides / IEEE figures.

Usage Example (Kaggle / Local):
  python tools/visualize_physics_prior.py \
      --weights /kaggle/working/best_mAP50_v22.pth \
      --source /kaggle/input/datasets/huyquoc1234/h-exdark/ExDark/images/test \
      --output /kaggle/working/vis_physics_prior \
      --num 10 --shuffle --vis_gamma 0.55
"""

import argparse
import os
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np
import torch
import torch.nn.functional as F

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from data.util import DARKFACE_CLASSES, EXDARK_CLASSES  # noqa: E402
from eval import build_eval_model  # noqa: E402
from net import non_max_suppression  # noqa: E402
from net.Yolov11.utils import de_parallel, scale_boxes  # noqa: E402
from tools.visualize_backbone_yolov11 import (  # noqa: E402
    BOX_PALETTE,
    COLORMAP_TABLE,
    apply_display_gamma,
    collect_input_images,
    compute_spatial_projections,
    load_optional_gt,
    normalize_map_to_uint8,
    preprocess_image,
    resolve_device,
    str2bool,
    unpad_and_resize_2d,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Visualize M1-M4 Physics-Prior internal cues, gates, and before/after feature deltas."
    )
    parser.add_argument(
        "--weights",
        type=str,
        default="weights/training/best_mAP50.pth",
        help="Path to trained Parallel-Physics-Prior YOLOv11 checkpoint (.pth).",
    )
    parser.add_argument(
        "--source",
        type=str,
        default="",
        help="Input image file or directory.",
    )
    parser.add_argument(
        "--output",
        type=str,
        default="visualization/physics_prior",
        help="Output root directory (default: visualization/physics_prior).",
    )
    parser.add_argument("--dataset", type=str, default="exdark", choices=["exdark", "darkface", "custom"])
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--num", type=int, default=6, help="Number of images to visualize (-1 for all).")
    parser.add_argument("--shuffle", action="store_true", help="Sample images randomly with fixed seed.")
    parser.add_argument("--conf_thres", type=float, default=0.30)
    parser.add_argument("--iou_thres", type=float, default=0.45)
    parser.add_argument("--vis_gamma", type=float, default=0.58, help="Display-only gamma for dark underlay.")
    parser.add_argument("--alpha", type=float, default=0.55, help="Heatmap overlay blend factor.")
    parser.add_argument("--colormap", type=str, default="turbo", choices=list(COLORMAP_TABLE.keys()))
    parser.add_argument("--panel_width", type=int, default=360)
    parser.add_argument("--save_raw", type=str2bool, default=True, help="Save individual borderless PNG tiles.")
    parser.add_argument("--device", type=str, default="auto")
    return parser.parse_args()


def _render_heatmap(
    map2d: np.ndarray,
    crop_box: Tuple[int, int, int, int],
    imgsz: int,
    orig_wh: Tuple[int, int],
    cmap: int,
    fixed_range: Optional[Tuple[float, float]] = None,
    clip_percentile: float = 99.5,
) -> np.ndarray:
    res = unpad_and_resize_2d(map2d, imgsz, crop_box, orig_wh, nearest=False)
    u8 = normalize_map_to_uint8(res, clip_percentile=clip_percentile, fixed_range=fixed_range)
    return cv2.applyColorMap(u8, cmap)


def _overlay_heatmap(base_bgr: np.ndarray, heat_bgr: np.ndarray, alpha: float) -> np.ndarray:
    return cv2.addWeighted(base_bgr, 1.0 - alpha, heat_bgr, alpha, 0.0)


def _make_tile(
    img_bgr: np.ndarray,
    title: str,
    subtitle: str = "",
    panel_w: int = 360,
    accent_bgr: Tuple[int, int, int] = (55, 175, 255),
) -> np.ndarray:
    h0, w0 = img_bgr.shape[:2]
    panel_h = max(120, int(round(panel_w * (h0 / max(w0, 1)))))
    body = cv2.resize(img_bgr, (panel_w, panel_h), interpolation=cv2.INTER_AREA)

    header_h = 46 if subtitle else 30
    tile = np.full((panel_h + header_h, panel_w, 3), 24, dtype=np.uint8)
    tile[header_h:, :, :] = body
    cv2.rectangle(tile, (0, 0), (panel_w, 3), accent_bgr, -1)
    cv2.putText(
        tile, title[:48], (10, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (240, 245, 250), 1, cv2.LINE_AA
    )
    if subtitle:
        cv2.putText(
            tile, subtitle[:56], (10, 39), cv2.FONT_HERSHEY_SIMPLEX, 0.39, (165, 180, 198), 1, cv2.LINE_AA
        )
    cv2.rectangle(tile, (0, 0), (panel_w - 1, panel_h + header_h - 1), (55, 65, 80), 1)
    return tile


def _build_grid(rows: List[List[np.ndarray]], banner_title: str, banner_sub: str, pad: int = 10) -> np.ndarray:
    cols = max(len(r) for r in rows)
    row_imgs = []
    for r in rows:
        max_h = max(t.shape[0] for t in r)
        padded = []
        for t in r:
            if t.shape[0] < max_h:
                canvas = np.full((max_h, t.shape[1], 3), 16, dtype=np.uint8)
                canvas[: t.shape[0], : t.shape[1]] = t
                t = canvas
            padded.append(t)
        while len(padded) < cols:
            padded.append(np.full_like(padded[-1], 16))
        sep = np.full((max_h, pad, 3), 16, dtype=np.uint8)
        row_cat = padded[0]
        for t in padded[1:]:
            row_cat = np.hstack((row_cat, sep, t))
        row_imgs.append(row_cat)

    grid_w = max(ri.shape[1] for ri in row_imgs)
    banner_h = 64
    canvas_parts = [np.full((banner_h, grid_w, 3), 18, dtype=np.uint8)]
    cv2.putText(canvas_parts[0], banner_title, (16, 27), cv2.FONT_HERSHEY_SIMPLEX, 0.72, (255, 255, 255), 2, cv2.LINE_AA)
    cv2.putText(canvas_parts[0], banner_sub, (16, 50), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (180, 198, 220), 1, cv2.LINE_AA)
    cv2.line(canvas_parts[0], (0, banner_h - 1), (grid_w - 1, banner_h - 1), (65, 80, 100), 1)

    vsep = np.full((pad, grid_w, 3), 16, dtype=np.uint8)
    for ri in row_imgs:
        if ri.shape[1] < grid_w:
            ri = np.hstack((ri, np.full((ri.shape[0], grid_w - ri.shape[1], 3), 16, dtype=np.uint8)))
        canvas_parts.append(vsep)
        canvas_parts.append(ri)
    canvas_parts.append(vsep)
    return np.vstack(canvas_parts)


def _draw_dets(img_bgr: np.ndarray, dets: np.ndarray, class_names: List[str]) -> np.ndarray:
    out = img_bgr.copy()
    for row in dets:
        x1, y1, x2, y2, conf, cid = int(row[0]), int(row[1]), int(row[2]), int(row[3]), float(row[4]), int(row[5])
        color = BOX_PALETTE[cid % len(BOX_PALETTE)]
        cname = class_names[cid] if 0 <= cid < len(class_names) else str(cid)
        cv2.rectangle(out, (x1, y1), (x2, y2), color, 2)
        lbl = f"{cname} {conf:.2f}"
        (tw, th), _ = cv2.getTextSize(lbl, cv2.FONT_HERSHEY_SIMPLEX, 0.45, 1)
        y_top = max(0, y1 - th - 6)
        cv2.rectangle(out, (x1, y_top), (x1 + tw + 6, y_top + th + 6), color, -1)
        cv2.putText(out, lbl, (x1 + 3, y_top + th + 2), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (15, 15, 15), 1, cv2.LINE_AA)
    return out


class PhysicsPriorTracer:
    """Capture internal M1, M2, M3, M4 tensors and Neck/Box residuals cleanly during inference."""

    def __init__(self, model: torch.nn.Module):
        self.model = de_parallel(model)
        self.pa = getattr(self.model, "physics_adapter", None)
        if self.pa is None:
            raise ValueError(
                "Loaded model has no `physics_adapter`. This visualizer requires a Parallel-Physics-Prior checkpoint."
            )
        self.records: Dict[str, Any] = {}
        self.handles: List[Any] = []
        self._register()

    def _register(self) -> None:
        # Tap backbone P3, P4, P5 before M3 injection
        taps = getattr(self.model, "_prior_backbone_taps", (4, 6, 10))
        if hasattr(self.model, "model"):
            for name, idx in zip(("p3_pre", "p4_pre", "p5_pre"), taps):
                def _bb_hook(_m, _in, out, key=name):
                    if isinstance(out, torch.Tensor):
                        self.records[key] = out.detach().float().cpu()
                self.handles.append(self.model.model[idx].register_forward_hook(_bb_hook))

        # Capture M3 outputs (p_out, s_clean, fg_logit) per scale
        for idx, inj in enumerate(self.pa.injectors):
            def _inj_hook(_m, _in, out, s_idx=idx):
                p_out, s_clean, fg_logit = out
                self.records[f"p{s_idx+3}_post"] = p_out.detach().float().cpu()
                self.records[f"s_clean_{s_idx+3}"] = s_clean.detach().float().cpu()
                if fg_logit is not None:
                    self.records[f"fg_prob_{s_idx+3}"] = torch.sigmoid(fg_logit.detach().float()).cpu()
            self.handles.append(inj.register_forward_hook(_inj_hook))

        # Capture M4 outputs (box_feat, bnd_logit) & input neck_feat per scale
        if self.pa.boundary_injectors is not None:
            for idx, binj in enumerate(self.pa.boundary_injectors):
                def _bnd_hook(_m, inputs, out, s_idx=idx):
                    neck_feat = inputs[0]
                    box_feat, bnd_logit = out
                    self.records[f"neck_{s_idx+3}"] = neck_feat.detach().float().cpu()
                    self.records[f"box_{s_idx+3}"] = box_feat.detach().float().cpu()
                    self.records[f"bnd_prob_{s_idx+3}"] = torch.sigmoid(bnd_logit.detach().float()).cpu()
                self.handles.append(binj.register_forward_hook(_bnd_hook))

    def clear(self) -> None:
        self.records.clear()

    @torch.no_grad()
    def compute_m1_m2_maps(self, x_tensor: torch.Tensor) -> Dict[str, np.ndarray]:
        maps: Dict[str, np.ndarray] = {}
        x_f = x_tensor.float().clamp(0.0, 1.0)
        x_half = F.avg_pool2d(x_f, kernel_size=2, stride=2)
        if self.pa.illum_prior is not None:
            _ic, reflectance, dark_map, l_fine = self.pa.illum_prior.decompose(x_tensor)
            maps["l_fine"] = l_fine[0, 0].cpu().numpy()
            maps["dark_map"] = dark_map[0, 0].cpu().numpy()
            # Grayscale illumination-invariant reflectance visualization normalized smoothly via asinh
            r_vis = reflectance[0].abs().mean(dim=0).cpu().numpy()
            maps["reflectance_vis"] = r_vis
            sig = reflectance.float()
            d_half = dark_map.float()
        else:
            sig = x_half
            d_half = (1.0 - x_half.amax(dim=1, keepdim=True)).clamp(0.0, 1.0)
            maps["dark_map"] = d_half[0, 0].cpu().numpy()

        if self.pa.edge_prior is not None:
            h, w = sig.shape[-2], sig.shape[-1]
            h2, w2 = (h // 2) * 2, (w // 2) * 2
            sig = sig[..., :h2, :w2]
            d_half = d_half[..., :h2, :w2]
            x00, x01 = sig[..., 0::2, 0::2], sig[..., 0::2, 1::2]
            x10, x11 = sig[..., 1::2, 0::2], sig[..., 1::2, 1::2]
            lh = 0.5 * (x00 - x01 + x10 - x11)
            hl = 0.5 * (x00 + x01 - x10 - x11)
            hh = 0.5 * (x00 - x01 - x10 + x11)
            high = torch.cat((lh, hl, hh), dim=1)
            dark_p2 = F.avg_pool2d(d_half, kernel_size=2, stride=2)
            tau = F.softplus(self.pa.edge_prior.thresh_net(dark_p2.to(dtype=self.pa.edge_prior.thresh_net.weight.dtype)).float()) * 0.25
            abs_h = high.abs()
            high_den = (high / (abs_h + 1e-6)) * F.relu(abs_h - tau)

            raw_edge = abs_h.mean(dim=1)[0].cpu().numpy()
            den_edge = high_den.abs().mean(dim=1)[0].cpu().numpy()
            maps["haar_raw"] = raw_edge
            maps["haar_tau"] = tau.mean(dim=1)[0].cpu().numpy()
            maps["haar_denoised"] = den_edge
        return maps

    def close(self) -> None:
        for h in self.handles:
            h.remove()
        self.handles.clear()


def main() -> None:
    args = parse_args()
    device = resolve_device(args.device)
    cmap = COLORMAP_TABLE[args.colormap]
    cmap_inferno = cv2.COLORMAP_INFERNO

    model, model_name, nc = build_eval_model(
        weights_path=args.weights,
        device=str(device),
        fuse=False,
    )
    class_names = (
        list(EXDARK_CLASSES) if (args.dataset == "exdark" or nc == 12)
        else (list(DARKFACE_CLASSES) if (args.dataset == "darkface" or nc == 1) else [f"cls_{i}" for i in range(nc)])
    )
    tracer = PhysicsPriorTracer(model)
    img_paths = collect_input_images(args.source, args.num, args.shuffle)
    out_root = Path(args.output)
    out_root.mkdir(parents=True, exist_ok=True)
    print(f"===> Visualizing {len(img_paths)} image(s) with {model_name} (nc={nc}) -> {out_root}")

    for idx, img_path in enumerate(img_paths, start=1):
        img_bgr = cv2.imread(img_path)
        if img_bgr is None:
            continue
        h0, w0 = img_bgr.shape[:2]
        stem = Path(img_path).stem
        img_out = out_root / stem
        img_out.mkdir(parents=True, exist_ok=True)

        x, crop_box, ratio_pad = preprocess_image(img_bgr, img_size=args.imgsz)
        x = x.to(device)
        tracer.clear()
        with torch.no_grad():
            pred_out, _ = model(x)
            dets_t = non_max_suppression(pred_out.float(), conf_thres=args.conf_thres, iou_thres=args.iou_thres)[0]
        m12 = tracer.compute_m1_m2_maps(x)

        if len(dets_t):
            det_clone = dets_t.clone()
            det_clone[:, :4] = scale_boxes((args.imgsz, args.imgsz), det_clone[:, :4], (h0, w0), ratio_pad=ratio_pad)
            dets_np = det_clone.cpu().numpy()
        else:
            dets_np = np.zeros((0, 6), dtype=np.float32)

        bright_bgr = apply_display_gamma(img_bgr, args.vis_gamma)
        det_bgr = _draw_dets(bright_bgr, dets_np, class_names)
        gt_np = load_optional_gt(img_path, (h0, w0), class_names)
        gt_bgr = _draw_dets(bright_bgr, gt_np, class_names) if len(gt_np) else bright_bgr

        # -------- Figure 1: M1 Retinex + M2 Noise-Gated Haar Edge --------
        pw = args.panel_width
        l_heat = _render_heatmap(m12.get("l_fine", np.zeros((16, 16))), crop_box, args.imgsz, (w0, h0), cmap, fixed_range=(0.0, 1.0))
        d_heat = _render_heatmap(m12["dark_map"], crop_box, args.imgsz, (w0, h0), cmap_inferno, fixed_range=(0.0, 1.0))
        r_gray = normalize_map_to_uint8(unpad_and_resize_2d(m12.get("reflectance_vis", np.zeros((16, 16))), args.imgsz, crop_box, (w0, h0)), 99.0)
        r_bgr = cv2.applyColorMap(r_gray, cv2.COLORMAP_BONE)

        # Shared fixed scale between raw Haar edge & denoised Haar edge so noise suppression is visually faithful!
        raw_e = m12.get("haar_raw", np.zeros((16, 16)))
        den_e = m12.get("haar_denoised", np.zeros((16, 16)))
        e_vmax = max(float(np.percentile(raw_e, 99.2)), 1e-5)
        raw_heat = _render_heatmap(raw_e, crop_box, args.imgsz, (w0, h0), cmap_inferno, fixed_range=(0.0, e_vmax))
        den_heat = _render_heatmap(den_e, crop_box, args.imgsz, (w0, h0), cmap_inferno, fixed_range=(0.0, e_vmax))
        tau_heat = _render_heatmap(m12.get("haar_tau", np.zeros((16, 16))), crop_box, args.imgsz, (w0, h0), cmap)

        noise_drop_pct = 100.0 * (1.0 - float(den_e.mean()) / max(float(raw_e.mean()), 1e-8))
        fig1 = _build_grid(
            [
                [
                    _make_tile(img_bgr, "1. Raw Dark Input", f"{w0}x{h0} | Model receives untouched pixels", pw, (180, 180, 180)),
                    _make_tile(bright_bgr, f"2. Display Underlay (gamma={args.vis_gamma})", "Display-only reference (not fed to model)", pw, (200, 200, 90)),
                    _make_tile(l_heat, "3. M1 Illumination (L_fine)", "Max-RGB AvgPool 7x7 | range [0, 1]", pw, (55, 175, 255)),
                    _make_tile(d_heat, "4. M1 Darkness Risk (D = 1 - L_fine)", "Guides Haar soft-thresholding in dark", pw, (120, 95, 255)),
                ],
                [
                    _make_tile(r_bgr, "5. M1 Retinex Reflectance (|R|)", "asinh(log I - log L) | Glare-invariant", pw, (55, 175, 255)),
                    _make_tile(raw_heat, "6. M2 Raw Haar Edge (Before Shrinkage)", f"Mean |H|={raw_e.mean():.4f} | Dark ISO noise visible", pw, (0, 165, 255)),
                    _make_tile(tau_heat, "7. M2 Adaptive Threshold tau(D)", "Darker regions get larger shrinkage tau", pw, (95, 225, 110)),
                    _make_tile(den_heat, "8. M2 Denoised Haar Edge (|H_tilde|)", f"Mean |H~|={den_e.mean():.4f} (-{noise_drop_pct:.1f}% dark noise)", pw, (95, 225, 110)),
                ],
            ],
            f"Physics-Prior M1 & M2 Diagnostics: {stem}",
            f"Model: {model_name} | Raw Dark RGB -> Retinex Illumination/Reflectance -> Darkness-Gated 2D Haar Wavelet Edges",
        )
        cv2.imwrite(str(img_out / "01_m1_m2_physics_cues.png"), fig1)

        # -------- Figure 2: M3 FG Suppression, P3 Delta, and M4 Boundary Ring --------
        def _maybe_prob_overlay(key: str) -> np.ndarray:
            if key in tracer.records:
                return _overlay_heatmap(bright_bgr, _render_heatmap(tracer.records[key][0, 0].numpy(), crop_box, args.imgsz, (w0, h0), cmap, (0.0, 1.0)), args.alpha)
            return bright_bgr

        fg3_h = _maybe_prob_overlay("fg_prob_3")
        fg4_h = _maybe_prob_overlay("fg_prob_4")
        fg5_h = _maybe_prob_overlay("fg_prob_5")

        p3_pre = tracer.records["p3_pre"]
        p3_post = tracer.records["p3_post"]
        delta_p3 = (p3_post - p3_pre).abs().mean(dim=1)[0].numpy()
        sclean3 = compute_spatial_projections(tracer.records["s_clean_3"])["l2"]
        p3_pre_l2 = compute_spatial_projections(p3_pre)["l2"]
        p3_post_l2 = compute_spatial_projections(p3_post)["l2"]
        p3_vmax = max(float(np.percentile(p3_post_l2, 99.5)), float(np.percentile(p3_pre_l2, 99.5)), 1e-5)

        p3_pre_ov = _overlay_heatmap(bright_bgr, _render_heatmap(p3_pre_l2, crop_box, args.imgsz, (w0, h0), cmap, (0.0, p3_vmax)), args.alpha)
        p3_post_ov = _overlay_heatmap(bright_bgr, _render_heatmap(p3_post_l2, crop_box, args.imgsz, (w0, h0), cmap, (0.0, p3_vmax)), args.alpha)
        p3_del_ov = _overlay_heatmap(bright_bgr, _render_heatmap(delta_p3, crop_box, args.imgsz, (w0, h0), cmap_inferno), args.alpha)
        sclean_ov = _overlay_heatmap(bright_bgr, _render_heatmap(sclean3, crop_box, args.imgsz, (w0, h0), cmap), args.alpha)

        rows2 = [
            [
                _make_tile(fg3_h, "M3 FG Gate M_fg @ P3/8 (80x80)", f"mean={tracer.records['fg_prob_3'].mean():.3f}" if "fg_prob_3" in tracer.records else "N/A", pw, (95, 225, 110)),
                _make_tile(fg4_h, "M3 FG Gate M_fg @ P4/16 (40x40)", f"mean={tracer.records['fg_prob_4'].mean():.3f}" if "fg_prob_4" in tracer.records else "N/A", pw, (55, 175, 255)),
                _make_tile(fg5_h, "M3 FG Gate M_fg @ P5/32 (20x20)", f"mean={tracer.records['fg_prob_5'].mean():.3f}" if "fg_prob_5" in tracer.records else "N/A", pw, (120, 95, 255)),
                _make_tile(det_bgr, f"Final Prediction ({len(dets_np)} dets)", f"conf>={args.conf_thres:.2f} | Predictions on ref", pw, (0, 255, 255)),
            ],
            [
                _make_tile(p3_pre_ov, "Backbone P3 (Before M3)", f"L2 mean={p3_pre_l2.mean():.3f}", pw, (255, 195, 55)),
                _make_tile(p3_post_ov, "Backbone P'3 (After M3 FiLM+Shift)", f"L2 mean={p3_post_l2.mean():.3f}", pw, (95, 225, 110)),
                _make_tile(p3_del_ov, "Injected ControlNet |Delta P3|", f"Mean |P'3 - P3| = {delta_p3.mean():.4f}", pw, (0, 165, 255)),
                _make_tile(sclean_ov, "BG-Cleaned Side S_clean @ P3", "Side features after S * M_fg gating", pw, (255, 0, 255)),
            ],
        ]

        if "bnd_prob_3" in tracer.records:
            n3_t = tracer.records["neck_3"]
            b3_t = tracer.records["box_3"]
            n3_l2 = compute_spatial_projections(n3_t)["l2"]
            b3_l2 = compute_spatial_projections(b3_t)["l2"]
            d_box3 = (b3_t - n3_t).abs().mean(dim=1)[0].numpy()
            b_vmax = max(float(np.percentile(b3_l2, 99.5)), float(np.percentile(n3_l2, 99.5)), 1e-5)

            bnd_ov = _overlay_heatmap(bright_bgr, _render_heatmap(tracer.records["bnd_prob_3"][0, 0].numpy(), crop_box, args.imgsz, (w0, h0), cmap, (0.0, 1.0)), args.alpha)
            n3_ov = _overlay_heatmap(bright_bgr, _render_heatmap(n3_l2, crop_box, args.imgsz, (w0, h0), cmap, (0.0, b_vmax)), args.alpha)
            b3_ov = _overlay_heatmap(bright_bgr, _render_heatmap(b3_l2, crop_box, args.imgsz, (w0, h0), cmap, (0.0, b_vmax)), args.alpha)
            d_box_ov = _overlay_heatmap(bright_bgr, _render_heatmap(d_box3, crop_box, args.imgsz, (w0, h0), cmap_inferno), args.alpha)
            rows2.append(
                [
                    _make_tile(bnd_ov, "M4 Boundary Ring B_prob @ N3", f"Axial 1x7+7x1+3x3 | mean={tracer.records['bnd_prob_3'].mean():.3f}", pw, (180, 105, 255)),
                    _make_tile(n3_ov, "Neck N3 -> Detect.cv3 (Cls Only)", f"Untouched by M4 | L2={n3_l2.mean():.3f}", pw, (255, 195, 55)),
                    _make_tile(b3_ov, "Box Feature B3 -> Detect.cv2 (Box)", f"Refined for CIoU/DFL | L2={b3_l2.mean():.3f}", pw, (95, 225, 110)),
                    _make_tile(d_box_ov, "M4 Axial Boundary |Delta B3|", f"Strictly injected into Box head | mean={d_box3.mean():.4f}", pw, (0, 215, 255)),
                ]
            )

        fig2 = _build_grid(
            rows2,
            f"M3 Semantic BG Gate & M4 Axial Boundary Impact: {stem}",
            f"Top-Down P5 Semantic Gating (M3) + Decoupled Boundary Injection strictly into Detect.cv2 (M4)",
        )
        cv2.imwrite(str(img_out / "02_m3_m4_gates_and_impact.png"), fig2)

        if args.save_raw:
            raw_dir = img_out / "raw_maps"
            raw_dir.mkdir(exist_ok=True)
            for fname, arr in {
                "input.png": img_bgr,
                "bright_ref.png": bright_bgr,
                "gt_preview.png": gt_bgr,
                "det_preview.png": det_bgr,
                "m1_illum.png": l_heat,
                "m1_darkness.png": d_heat,
                "m1_reflectance.png": r_bgr,
                "m2_haar_raw.png": raw_heat,
                "m2_haar_denoised.png": den_heat,
                "m3_fg_gate_p3.png": fg3_h,
                "m3_delta_p3.png": p3_del_ov,
            }.items():
                cv2.imwrite(str(raw_dir / fname), arr)
            if "bnd_prob_3" in tracer.records:
                cv2.imwrite(str(raw_dir / "m4_boundary_n3.png"), bnd_ov)
                cv2.imwrite(str(raw_dir / "m4_delta_box_n3.png"), d_box_ov)

        print(f"  [{idx}/{len(img_paths)}] Saved {stem} -> {img_out}")

    tracer.close()
    print(f"===> Done! Visualizations saved under: {out_root}")


if __name__ == "__main__":
    main()
