"""
Online RF-DETR (DINOv2 + MultiScaleProjector + LWDETR) Knowledge Distillation (`loss/distill_rfdetr.py`).
  1. FG-weighted spatial cosine feature alignment (`P3/8 -> enc[1]`, `P4/16 -> proj[0]`, `P5/32 -> pool(enc[-1])`)
  2. Online DETR-to-YOLO TaskAligned soft classification KD (conflict-free with GT fg anchors)
  3. Online DETR-to-YOLO decoded-box CIoU KD gated on high-confidence DETR queries

Zero `rfdetr` import unless `RFDETRTeacherWrapper` is instantiated (lazy import).
Zero parameters and zero FLOPs are added to the Student model at inference time.
"""

from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from loss.loss_utils import bbox_iou
from loss.losses import TaskAlignedAssigner
from net.Yolov11.utils import dist2bbox


class _SimpleNestedTensor:
    """Minimal NestedTensor fallback compatible with DETR/LWDETR backbone forward."""

    def __init__(self, tensors: torch.Tensor, mask: torch.Tensor):
        self.tensors = tensors
        self.mask = mask

    def decompose(self) -> Tuple[torch.Tensor, torch.Tensor]:
        return self.tensors, self.mask

    def to(self, *args: Any, **kwargs: Any) -> "_SimpleNestedTensor":
        return _SimpleNestedTensor(
            self.tensors.to(*args, **kwargs),
            self.mask.to(*args, **kwargs),
        )


def _make_nested_tensor(x: torch.Tensor) -> Any:
    """Wrap `[B, 3, H, W]` tensor into RF-DETR's `NestedTensor` with an all-valid (False) mask."""
    mask = torch.zeros((x.shape[0], x.shape[2], x.shape[3]), dtype=torch.bool, device=x.device)
    for mod_path in ("rfdetr.utilities.tensors", "rfdetr.util.misc"):
        try:
            mod = __import__(mod_path, fromlist=["NestedTensor"])
            nt_cls = getattr(mod, "NestedTensor", None)
            if nt_cls is not None:
                return nt_cls(x, mask)
        except Exception:
            continue
    return _SimpleNestedTensor(x, mask)


def _extract_tensor_list(output: Any) -> List[torch.Tensor]:
    """Detach and flatten tensor/NestedTensor outputs from a forward hook into a list of tensors."""
    items: List[torch.Tensor] = []
    if torch.is_tensor(output):
        items.append(output.detach())
    elif hasattr(output, "tensors") and torch.is_tensor(output.tensors):
        items.append(output.tensors.detach())
    elif isinstance(output, (list, tuple)):
        for elem in output:
            items.extend(_extract_tensor_list(elem))
    return items


class RFDETRTeacherWrapper(nn.Module):
    """
    Frozen `RFDETRMedium` teacher exposing DINOv2 encoder features, P4 projector features,
    and raw DETR class logits / normalized cxcywh boxes from a single forward pass.
    """

    def __init__(self, ckpt_path: str, num_classes: int = 12, device: str = "cuda:0"):
        super().__init__()
        from rfdetr import RFDETRMedium  # Lazy import so base training has no rfdetr dependency

        try:
            rfdetr_obj = RFDETRMedium(pretrain_weights=str(ckpt_path), num_classes=int(num_classes))
        except TypeError:
            rfdetr_obj = RFDETRMedium(pretrain_weights=str(ckpt_path))

        self.core = rfdetr_obj.model.model.to(device).eval()
        for p in self.core.parameters():
            p.requires_grad_(False)

        means = list(getattr(rfdetr_obj, "means", [0.485, 0.456, 0.406]))
        stds = list(getattr(rfdetr_obj, "stds", [0.229, 0.224, 0.225]))
        self.register_buffer(
            "mean",
            torch.tensor(means, dtype=torch.float32, device=device).view(1, 3, 1, 1),
            persistent=False,
        )
        self.register_buffer(
            "std",
            torch.tensor(stds, dtype=torch.float32, device=device).view(1, 3, 1, 1),
            persistent=False,
        )
        self.num_classes = int(num_classes)
        self._force_res: Optional[int] = None
        self._hook_enc: Optional[List[torch.Tensor]] = None
        self._hook_proj: Optional[List[torch.Tensor]] = None
        self._warned_fallback = False
        self._rfdetr_wrapper = None

        bb0 = self.core.backbone[0]
        self._handles = [
            bb0.encoder.register_forward_hook(self._on_encoder),
            bb0.projector.register_forward_hook(self._on_projector),
        ]

    def _on_encoder(self, _module: nn.Module, _inp: Any, out: Any) -> None:
        self._hook_enc = _extract_tensor_list(out)

    def _on_projector(self, _module: nn.Module, _inp: Any, out: Any) -> None:
        self._hook_proj = _extract_tensor_list(out)

    @torch.no_grad()
    def forward(self, imgs: torch.Tensor) -> Dict[str, Any]:
        """Run one frozen RF-DETR forward on `[B, 3, H, W]` RGB images in `[0, 1]`."""
        x = (imgs.float() - self.mean.to(imgs.device)) / self.std.to(imgs.device)
        if self._force_res is not None and (x.shape[2] != self._force_res or x.shape[3] != self._force_res):
            x = F.interpolate(
                x, size=(self._force_res, self._force_res), mode="bilinear", align_corners=False
            )

        self._hook_enc = None
        self._hook_proj = None
        try:
            out = self.core(_make_nested_tensor(x))
        except (RuntimeError, ValueError) as exc:
            if self._force_res is None and (x.shape[2] != 576 or x.shape[3] != 576):
                self._force_res = 576
                if not self._warned_fallback:
                    print(
                        f"[Warn] [RF-DETR KD] Forward failed at {tuple(x.shape[-2:])} ({exc}); "
                        "falling back to fixed 576x576 teacher input.",
                        flush=True,
                    )
                    self._warned_fallback = True
                x = F.interpolate(x, size=(576, 576), mode="bilinear", align_corners=False)
                self._hook_enc = None
                self._hook_proj = None
                out = self.core(_make_nested_tensor(x))
            else:
                raise

        enc_feats = self._hook_enc or []
        proj_feats = self._hook_proj or []
        self._hook_enc = None
        self._hook_proj = None

        pred_logits = out["pred_logits"][:, :, : self.num_classes].detach().float()
        pred_boxes = out["pred_boxes"].detach().float().clamp(0.0, 1.0)
        return {
            "enc_feats": enc_feats,
            "proj_feats": proj_feats,
            "pred_logits": pred_logits,
            "pred_boxes": pred_boxes,
        }


class _DinoV2AdapterList(nn.Module):
    """Training-only DDP-friendly spatial/channel adapters from YOLOv11s Neck (P3/P4/P5) to DINOv2."""

    def __init__(
        self,
        student_channels: Sequence[int],
        teacher_channels: Sequence[int] = (384, 256, 384),
    ):
        super().__init__()
        if len(student_channels) != 3 or len(teacher_channels) != 3:
            raise ValueError(
                f"Expected 3 feature levels for DINOv2 adapters, got s={len(student_channels)}, t={len(teacher_channels)}."
            )
        self.convs = nn.ModuleList(
            [
                nn.Conv2d(int(student_channels[0]), int(teacher_channels[0]), kernel_size=2, stride=2, bias=True),
                nn.Conv2d(int(student_channels[1]), int(teacher_channels[1]), kernel_size=1, stride=1, bias=True),
                nn.Conv2d(int(student_channels[2]), int(teacher_channels[2]), kernel_size=1, stride=1, bias=True),
            ]
        )
        for conv in self.convs:
            nn.init.kaiming_normal_(conv.weight, mode="fan_out", nonlinearity="relu")
            if conv.bias is not None:
                nn.init.zeros_(conv.bias)

    def forward(self, feats: Sequence[torch.Tensor]) -> List[torch.Tensor]:
        return [conv(f) for conv, f in zip(self.convs, feats)]


class RFDETRKDLoss(nn.Module):
    """
    3-pillar online distillation loss from frozen `RFDETRMedium` (`DINOv2` + `LWDETR`)
    into a `YOLOv11s` student. Zero inference params/FLOPs added to the Student.
    """

    loss_names: Tuple[str, str, str] = ("rf_feat", "rf_cls", "rf_box")

    def __init__(
        self,
        student_channels: Sequence[int],
        num_classes: int = 12,
        reg_max: int = 16,
        feat_weight: float = 0.0,
        cls_weight: float = 0.0,
        box_weight: float = 0.0,
        conf_thr: float = 0.35,
        box_conf_thr: float = 0.45,
        fg_boost: float = 2.0,
        feat_level_weights: Sequence[float] = (1.2, 1.5, 1.0),
        teacher_channels: Sequence[int] = (384, 256, 384),
        max_queries: int = 40,
        bg_cls_weight: float = 0.5,
    ):
        super().__init__()
        self.num_classes = int(num_classes)
        self.reg_max = int(reg_max)
        self.feat_weight = float(feat_weight)
        self.cls_weight = float(cls_weight)
        self.box_weight = float(box_weight)
        self.conf_thr = float(conf_thr)
        self.box_conf_thr = float(box_conf_thr)
        self.fg_boost = float(fg_boost)
        self.feat_level_weights = [float(w) for w in feat_level_weights]
        self.max_queries = int(max_queries)
        self.bg_cls_weight = float(bg_cls_weight)

        self.register_buffer("proj", torch.arange(self.reg_max, dtype=torch.float32), persistent=False)
        self.adapters: Optional[_DinoV2AdapterList] = (
            _DinoV2AdapterList(student_channels, teacher_channels)
            if self.feat_weight > 0.0
            else None
        )
        self.assigner = TaskAlignedAssigner(
            topk=10,
            num_classes=self.num_classes,
            alpha=0.5,
            beta=6.0,
        )

    def _decode_dfl(self, boxes: torch.Tensor, anchor_points: torch.Tensor) -> torch.Tensor:
        b, a, _ = boxes.shape
        proj = self.proj.to(device=boxes.device, dtype=boxes.dtype)
        dist = boxes.view(b, a, 4, self.reg_max).softmax(dim=3).matmul(proj)
        return dist2bbox(dist, anchor_points.to(device=boxes.device, dtype=boxes.dtype), xywh=False)

    @staticmethod
    def _build_fg_map(
        targets: Optional[torch.Tensor],
        bs: int,
        hf: int,
        wf: int,
        device: torch.device,
    ) -> torch.Tensor:
        """Vectorized binary foreground spatial mask `[B, hf, wf]` with half-cell padding."""
        fg_map = torch.zeros((bs, hf, wf), device=device, dtype=torch.float32)
        if targets is None or not torch.is_tensor(targets) or targets.numel() == 0:
            return fg_map

        t = targets.detach().to(device=device, dtype=torch.float32)
        b_idx = t[:, 0].long().clamp(0, max(bs - 1, 0))
        xc, yc, bw, bh = t[:, 2], t[:, 3], t[:, 4], t[:, 5]
        pad_x = 0.5 / float(max(wf, 1))
        pad_y = 0.5 / float(max(hf, 1))

        x1 = (xc - 0.5 * bw - pad_x).view(-1, 1, 1)
        x2 = (xc + 0.5 * bw + pad_x).view(-1, 1, 1)
        y1 = (yc - 0.5 * bh - pad_y).view(-1, 1, 1)
        y2 = (yc + 0.5 * bh + pad_y).view(-1, 1, 1)

        ys = (torch.arange(hf, device=device, dtype=torch.float32) + 0.5) / float(max(hf, 1))
        xs = (torch.arange(wf, device=device, dtype=torch.float32) + 0.5) / float(max(wf, 1))
        xs = xs.view(1, 1, wf)
        ys = ys.view(1, hf, 1)

        in_box = (xs >= x1) & (xs <= x2) & (ys >= y1) & (ys <= y2)
        fg_map.index_add_(0, b_idx, in_box.float())
        return (fg_map > 0).float()

    def _pack_detr_targets(
        self,
        d_probs: torch.Tensor,
        d_cxcywh: torch.Tensor,
        img_h: int,
        img_w: int,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        bs, _, nc = d_probs.shape
        device = d_probs.device

        max_p, cls_idx = d_probs.max(dim=-1)
        cx, cy, bw, bh = d_cxcywh.unbind(dim=-1)
        fw = float(img_w)
        fh = float(img_h)
        x1 = ((cx - 0.5 * bw) * fw).clamp(0.0, fw)
        y1 = ((cy - 0.5 * bh) * fh).clamp(0.0, fh)
        x2 = ((cx + 0.5 * bw) * fw).clamp(0.0, fw)
        y2 = ((cy + 0.5 * bh) * fh).clamp(0.0, fh)
        xyxy = torch.stack((x1, y1, x2, y2), dim=-1)

        valid = (max_p >= self.conf_thr) & ((x2 - x1) >= 2.0) & ((y2 - y1) >= 2.0)
        sel_xyxy: List[torch.Tensor] = []
        sel_cls: List[torch.Tensor] = []
        sel_probs: List[torch.Tensor] = []
        sel_conf: List[torch.Tensor] = []
        max_m = 0

        for b in range(bs):
            idx = valid[b].nonzero(as_tuple=False).squeeze(-1)
            if idx.numel() > 0:
                scores_b = max_p[b, idx]
                if idx.numel() > self.max_queries:
                    order = torch.argsort(scores_b, descending=True)[: self.max_queries]
                    idx = idx[order]
                else:
                    order = torch.argsort(scores_b, descending=True)
                    idx = idx[order]
                m_b = int(idx.numel())
                max_m = max(max_m, m_b)
                sel_xyxy.append(xyxy[b, idx])
                sel_cls.append(cls_idx[b, idx].unsqueeze(-1))
                sel_probs.append(d_probs[b, idx])
                sel_conf.append(max_p[b, idx])
            else:
                sel_xyxy.append(xyxy.new_zeros((0, 4)))
                sel_cls.append(cls_idx.new_zeros((0, 1)))
                sel_probs.append(d_probs.new_zeros((0, nc)))
                sel_conf.append(max_p.new_zeros((0,)))

        detr_xyxy = torch.zeros((bs, max_m, 4), dtype=torch.float32, device=device)
        detr_cls = torch.zeros((bs, max_m, 1), dtype=torch.long, device=device)
        detr_mask = torch.zeros((bs, max_m, 1), dtype=torch.bool, device=device)
        detr_probs = torch.zeros((bs, max_m, nc), dtype=torch.float32, device=device)
        detr_conf = torch.zeros((bs, max_m), dtype=torch.float32, device=device)

        if max_m > 0:
            for b in range(bs):
                m_b = sel_xyxy[b].shape[0]
                if m_b > 0:
                    detr_xyxy[b, :m_b] = sel_xyxy[b]
                    detr_cls[b, :m_b] = sel_cls[b]
                    detr_mask[b, :m_b, 0] = True
                    detr_probs[b, :m_b] = sel_probs[b]
                    detr_conf[b, :m_b] = sel_conf[b]

        return detr_xyxy, detr_cls, detr_mask, detr_probs, detr_conf

    def forward(
        self,
        preds_s: Any,
        teacher_out: Dict[str, Any],
        assign_info: Optional[Tuple[Any, ...]] = None,
        targets: Optional[torch.Tensor] = None,
        img_hw: Optional[Tuple[int, int]] = None,
        adapters_module: Optional[nn.Module] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        if isinstance(preds_s, tuple):
            preds_s = preds_s[1]

        feats_s = preds_s["feats"]
        s_logits = preds_s["scores"].permute(0, 2, 1).contiguous().float()
        s_boxes = preds_s["boxes"].permute(0, 2, 1).contiguous().float()
        bs, num_anchors, _ = s_logits.shape
        device = s_logits.device

        if img_hw is not None:
            img_h, img_w = int(img_hw[0]), int(img_hw[1])
        else:
            img_h, img_w = int(feats_s[0].shape[2] * 8), int(feats_s[0].shape[3] * 8)

        if assign_info is None or len(assign_info) < 6:
            raise ValueError("RFDETRKDLoss requires criterion.loss_fn.last_assign with 6 elements.")
        gt_fg_mask, _gt_target_scores, target_scores_sum, _gt_target_bboxes, anchor_points, stride_tensor = assign_info[:6]
        denom = (
            target_scores_sum.float().clamp(min=1.0)
            if torch.is_tensor(target_scores_sum)
            else max(float(target_scores_sum), 1.0)
        )

        # 1. FG-weighted Spatial Cosine Feature Distillation (DINOv2 + MultiScaleProjector)
        if self.feat_weight > 0.0 and self.adapters is not None:
            adp_mod = adapters_module if adapters_module is not None else self.adapters
            s_proj = adp_mod(feats_s)
            enc_list = teacher_out["enc_feats"]
            proj_list = teacher_out["proj_feats"]
            t0 = enc_list[1].detach().float()
            t1 = proj_list[0].detach().float()
            t2 = F.avg_pool2d(enc_list[-1].detach().float(), kernel_size=2, stride=2)

            fg_map_p4 = self._build_fg_map(targets, bs, s_proj[1].shape[2], s_proj[1].shape[3], device)
            fg_map_p5 = F.adaptive_max_pool2d(fg_map_p4.unsqueeze(1), s_proj[2].shape[-2:]).squeeze(1)

            lvl_w = (
                self.feat_level_weights
                if len(self.feat_level_weights) == 3
                else [1.0, 1.0, 1.0]
            )
            w_total = s_logits.new_zeros(())
            w_norm = 0.0
            for sp, tf, wl, fm in zip(s_proj, (t0, t1, t2), lvl_w, (fg_map_p4, fg_map_p4, fg_map_p5)):
                sp_f = sp.float()
                if tf.shape[-2:] != sp_f.shape[-2:]:
                    tf = F.interpolate(tf, size=sp_f.shape[-2:], mode="bilinear", align_corners=False)
                if fm.shape[-2:] != sp_f.shape[-2:]:
                    fm = F.adaptive_max_pool2d(fm.unsqueeze(1), sp_f.shape[-2:]).squeeze(1)
                cos_err = 1.0 - F.cosine_similarity(sp_f, tf, dim=1, eps=1e-6)
                w_sp = 1.0 + self.fg_boost * fm
                lvl_loss = (cos_err * w_sp).sum() / w_sp.sum().clamp(min=1.0)
                w_total = w_total + wl * lvl_loss
                w_norm += wl
            l_feat = (w_total / max(w_norm, 1e-6)) * self.feat_weight
        else:
            l_feat = s_logits.new_zeros(())

        # 2 & 3. Online DETR-to-YOLO Soft Classification KD & Decoded-Box CIoU KD
        l_cls = s_logits.new_zeros(())
        l_box = s_logits.new_zeros(())
        if self.cls_weight > 0.0 or self.box_weight > 0.0:
            s_xyxy_s = self._decode_dfl(s_boxes, anchor_points)
            stride_f = stride_tensor.to(device=device, dtype=torch.float32)
            anc_f = anchor_points.to(device=device, dtype=torch.float32)
            s_xyxy_px = s_xyxy_s * stride_f

            d_probs = teacher_out["pred_logits"].detach().float().sigmoid()
            d_cxcywh = teacher_out["pred_boxes"].detach().float().clamp(0.0, 1.0)
            detr_xyxy, detr_cls, detr_mask, detr_probs_sel, detr_conf = self._pack_detr_targets(
                d_probs, d_cxcywh, img_h, img_w
            )

            max_m = detr_xyxy.shape[1]
            if max_m > 0:
                _, d_bboxes, d_scores_iou, d_fg_mask, d_gt_idx = self.assigner(
                    s_logits.detach().sigmoid(),
                    s_xyxy_px.detach(),
                    anc_f * stride_f,
                    detr_cls,
                    detr_xyxy,
                    detr_mask,
                )
                b_arange = torch.arange(bs, device=device).unsqueeze(1)
                anc_q_probs = detr_probs_sel[b_arange, d_gt_idx]
                anc_q_conf = detr_conf[b_arange, d_gt_idx]
                q_align = d_scores_iou.float().amax(dim=-1, keepdim=True)
            else:
                d_bboxes = torch.zeros((bs, num_anchors, 4), dtype=torch.float32, device=device)
                d_fg_mask = torch.zeros((bs, num_anchors), dtype=torch.bool, device=device)
                anc_q_probs = torch.zeros_like(s_logits)
                anc_q_conf = torch.zeros((bs, num_anchors), dtype=torch.float32, device=device)
                q_align = torch.zeros((bs, num_anchors, 1), dtype=torch.float32, device=device)

            if self.cls_weight > 0.0:
                q_sqrt = q_align.clamp(min=0.0).sqrt()
                t_soft = torch.where(d_fg_mask.unsqueeze(-1), anc_q_probs * q_sqrt, torch.zeros_like(s_logits))
                t_c = t_soft.clamp(1e-6, 1.0 - 1e-6)
                ent_t = -(t_c * torch.log(t_c) + (1.0 - t_c) * torch.log(1.0 - t_c))
                ent_t = torch.where(
                    (t_soft <= 1e-6) | (t_soft >= 1.0 - 1e-6),
                    torch.zeros_like(ent_t),
                    ent_t,
                )
                kl_bin = (
                    F.binary_cross_entropy_with_logits(s_logits, t_soft, reduction="none") - ent_t
                ).clamp(min=0.0)
                in_any_gt = torch.cat(
                    [self._build_fg_map(targets, bs, f.shape[2], f.shape[3], device).flatten(1) for f in feats_s],
                    dim=1,
                )
                gt_protected = gt_fg_mask.bool() | (in_any_gt > 0.5)
                pos_a = d_fg_mask.bool()
                bg_a = (~pos_a) & (~gt_protected)
                q_sq_flat = q_sqrt.squeeze(-1)
                anchor_w = torch.where(
                    pos_a,
                    torch.ones_like(q_sq_flat),
                    torch.where(
                        bg_a,
                        torch.full_like(q_sq_flat, self.bg_cls_weight),
                        torch.zeros_like(q_sq_flat),
                    ),
                ).unsqueeze(-1)
                w_imp = (t_soft - s_logits.detach().sigmoid()).abs() * anchor_w
                l_cls = ((kl_bin * w_imp).sum() / denom) * self.cls_weight

            if self.box_weight > 0.0:
                box_mask = d_fg_mask.bool() & (anc_q_conf >= self.box_conf_thr)
                if box_mask.any():
                    d_xyxy_s = (d_bboxes.float() / stride_f).detach()
                    ciou = bbox_iou(
                        s_xyxy_s[box_mask], d_xyxy_s[box_mask], xywh=False, CIoU=True
                    ).squeeze(-1)
                    w_b = (anc_q_conf * q_align.squeeze(-1))[box_mask]
                    l_box = (((1.0 - ciou) * w_b).sum() / w_b.sum().clamp(min=1.0)) * self.box_weight
                else:
                    l_box = 0.0 * s_boxes.sum()

        total = (l_feat + l_cls + l_box) * bs
        return total, torch.stack((l_feat, l_cls, l_box)).detach()
