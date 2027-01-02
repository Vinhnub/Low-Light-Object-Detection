"""
Training-Only Generalization Regularizers for Low-Light Object Detection (`loss/consistency.py`).
ZERO extra model parameters, ZERO extra GFLOPs at inference, 100% compatible with `eval.py`:

  1. `L2SPAnchor` (Li et al., ICML 2018 — Decoupled Starting-Point Regularization for AdamW):
     - Snapshots pretrained COCO Backbone Conv/Linear weights `theta_COCO` right after checkpoint
       load (~12 MB VRAM).
     - During Stage-2 end-to-end fine-tuning (after Backbone unfreezes), applies a gentle decoupled
       elastic spring `p <- p - lr_bb * l2sp_weight * (p - theta_COCO)` after `optimizer.step()`,
       preventing catastrophic drift away from COCO's 118K-image representation on small ExDark
       (3,000 train images) without distorting detection gradients or DDP buckets.

  2. `EMADarkConsistencyLoss` (Illumination-Invariant Self-Distillation from No-Grad EMA Teacher):
     - Builds a pixel-aligned cleaner/lifted exposure view `imgs_teacher` (valid-masked Naka-Rushton
       lift, letterbox borders bit-exact) from the pre-gamma training batch and runs the frozen
       `ema.ema` Teacher under `torch.no_grad()` (~0.4 GB extra VRAM, ZERO second student forward!).
     - Supervises the Student's single normal forward pass (`imgs_student`, with normal gamma +
       optional mild valid-masked dark sensor noise) via:
         a) **Foreground-Focused Multi-Scale Cosine Feature Consistency** across Neck `[N3, N4, N5]`
            (`1.0` inside GT boxes, `0.10` gentle background weight — scale-invariant & FP16-safe).
         b) **Confidence-Gated Bernoulli KL Logit Consistency** (`KL(p_teacher || p_student) >= 0`)
            ONLY on Teacher-confident anchors (`max_c p_t >= tau`, e.g. `0.20`), directly boosting
            dark Recall on faint `Table / Motorbike / Cat / Bottle` without propagating background FP.
     - Linearly warmed up (`warmup_epochs` -> `warmup_epochs + ramp_epochs`) so early noisy EMA
       epochs never bias training.
"""

import random
from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from net.Yolov11.mef_lora import detect_valid_mask
from net.Yolov11.utils import de_parallel


class L2SPAnchor:
    """
    Decoupled L2-SP elastic anchor pulling unfrozen pretrained Backbone weights toward their
    COCO initialization `theta_COCO` after each optimizer step (AdamW-compatible, DDP-safe).
    """

    def __init__(self, model: nn.Module, l2sp_weight: float = 0.0):
        self.weight = float(l2sp_weight)
        self.anchors: List[Tuple[nn.Parameter, torch.Tensor]] = []
        if self.weight <= 0.0:
            return

        raw = de_parallel(model)
        n_backbone = 11
        if hasattr(raw, "yaml") and isinstance(raw.yaml, dict) and "backbone" in raw.yaml:
            n_backbone = len(raw.yaml["backbone"])

        new_param_ids = set()
        for mod in raw.modules():
            if getattr(mod, "is_new_module", False) or type(mod).__name__ == "AdaptiveISPInputAdapter":
                for p in mod.parameters():
                    new_param_ids.add(id(p))

        bn_types = tuple(v for k, v in nn.__dict__.items() if "Norm" in k)
        decay_ids = set()
        for mod in raw.modules():
            if isinstance(mod, bn_types) or "Norm" in type(mod).__name__:
                continue
            if hasattr(mod, "weight") and isinstance(mod.weight, nn.Parameter):
                decay_ids.add(id(mod.weight))

        for pname, p in raw.named_parameters():
            if id(p) in new_param_ids or id(p) not in decay_ids:
                continue
            is_bb = False
            if pname.startswith("backbone."):
                is_bb = True
            elif pname.startswith("model."):
                parts = pname.split(".")
                if len(parts) > 1 and parts[1].isdigit() and int(parts[1]) < n_backbone:
                    is_bb = True
            if is_bb:
                self.anchors.append((p, p.detach().clone()))

    @property
    def active(self) -> bool:
        return self.weight > 0.0 and len(self.anchors) > 0

    @torch.no_grad()
    def step(self, optimizer: torch.optim.Optimizer, backbone_frozen: bool = False) -> float:
        """Apply decoupled L2-SP pull `p += lr_bb * weight * (p_coco - p)` when backbone is unfrozen."""
        if not self.active or backbone_frozen:
            return 0.0

        bb_lr = 0.0
        for pg in optimizer.param_groups:
            if pg.get("tier") == "backbone":
                bb_lr = float(pg["lr"])
                break
        if bb_lr <= 0.0:
            return 0.0

        alpha = min(bb_lr * self.weight, 0.05)
        if alpha <= 0.0:
            return 0.0

        drift_sq = 0.0
        for p, p0 in self.anchors:
            if not p.requires_grad:
                continue
            if p0.device != p.device:
                p0 = p0.to(device=p.device)
            diff = p0 - p.data
            p.data.add_(diff, alpha=alpha)
            drift_sq += float(diff.float().pow(2).sum().item())
        return drift_sq


class EMADarkConsistencyLoss(nn.Module):
    """
    Illumination-Invariant Feature & Confidence-Gated Logit Self-Distillation from `ema.ema`.
    Returns a per-image scalar loss directly comparable to `box + dfl + cls` (caller multiplies
    by `batch_size` to match `YOLOv11DetectionLoss` scaling cleanly across 1-GPU and DDP).
    """

    def __init__(
        self,
        feat_weight: float = 1.0,
        cls_weight: float = 1.0,
        warmup_epochs: int = 10,
        ramp_epochs: int = 10,
        cls_tau: float = 0.20,
        teacher_k_min: float = 0.35,
        teacher_k_max: float = 1.20,
        student_noise_std: float = 0.012,
        bg_feat_weight: float = 0.10,
    ):
        super().__init__()
        self.feat_weight = float(feat_weight)
        self.cls_weight = float(cls_weight)
        self.warmup_epochs = max(0, int(warmup_epochs))
        self.ramp_epochs = max(1, int(ramp_epochs))
        self.cls_tau = float(cls_tau)
        self.teacher_k_min = float(teacher_k_min)
        self.teacher_k_max = float(teacher_k_max)
        self.student_noise_std = float(student_noise_std)
        self.bg_feat_weight = float(bg_feat_weight)

    def schedule_scale(self, epoch: int) -> float:
        """0.0 during warmup_epochs, linear ramp over ramp_epochs, 1.0 thereafter."""
        if epoch <= self.warmup_epochs:
            return 0.0
        progress = float(epoch - self.warmup_epochs) / float(self.ramp_epochs)
        return min(1.0, max(0.0, progress))

    @torch.no_grad()
    def make_views(
        self,
        imgs_orig: torch.Tensor,
        apply_gamma: bool = True,
        start_gamma: int = 60,
        end_gamma: int = 120,
        consist_active: bool = False,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        """
        Build pixel-aligned `(imgs_student, imgs_teacher)` from pre-gamma `[0, 1]` batch `imgs_orig`:
          - `imgs_student`: standard gamma view + (when active & p=0.5) mild valid-masked sensor
            noise in dark regions to toughen Student against unseen test noise.
          - `imgs_teacher`: gently exposure-lifted view (valid-masked Naka-Rushton `k in [k_min, k_max]`,
            letterbox borders bit-exact) so EMA Teacher sees cleaner object boundaries.
        """
        x_base = imgs_orig.float().clamp(0.0, 1.0)
        valid_mask = detect_valid_mask(x_base) if consist_active else None

        # 1. Student view (preserves exact existing gamma protocol)
        x_stu = x_base
        if apply_gamma:
            gamma = random.randint(int(start_gamma), int(end_gamma)) / 100.0
            x_stu = x_stu.clamp(1e-6, 1.0).pow(gamma)

        if consist_active and valid_mask is not None:
            # Keep letterbox padding bit-exact on Student & optionally inject mild dark read-noise
            if self.student_noise_std > 0.0 and random.random() < 0.5:
                sigma = random.uniform(0.003, self.student_noise_std)
                dark_w = (1.0 - x_stu.amax(dim=1, keepdim=True)).clamp(0.25, 1.0)
                noise = torch.randn_like(x_stu) * (sigma * dark_w) * valid_mask
                x_stu = (x_stu + noise).clamp(0.0, 1.0)
            x_stu = torch.where(valid_mask > 0.5, x_stu, x_base)

        if not consist_active or valid_mask is None:
            return x_stu.to(dtype=imgs_orig.dtype), None

        # 2. Teacher view: gentle monotonic Naka-Rushton lift on valid pixels (exact border preservation)
        k_t = random.uniform(self.teacher_k_min, self.teacher_k_max)
        x_tea = (((1.0 + k_t) * x_base) / (1.0 + k_t * x_base).clamp(min=1e-4)).clamp(0.0, 1.0)
        x_tea = torch.where(valid_mask > 0.5, x_tea, x_base)
        return x_stu.to(dtype=imgs_orig.dtype), x_tea.to(dtype=imgs_orig.dtype)

    @staticmethod
    def _extract_pred_dict(preds: Any) -> Optional[Dict[str, Any]]:
        if isinstance(preds, tuple) and len(preds) > 1:
            preds = preds[1]
        if isinstance(preds, dict):
            if "one2many" in preds and isinstance(preds["one2many"], dict):
                return preds["one2many"]
            if "feats" in preds and "scores" in preds:
                return preds
        return None

    @torch.no_grad()
    def _build_gt_spatial_mask(
        self,
        targets: torch.Tensor,
        batch_size: int,
        h: int,
        w: int,
        device: torch.device,
    ) -> torch.Tensor:
        """Vectorized GPU `(B, 1, H, W)` mask: `1.0` inside GT boxes, `bg_feat_weight` outside."""
        mask = torch.full((batch_size, 1, h, w), self.bg_feat_weight, dtype=torch.float32, device=device)
        if targets is None or targets.numel() == 0:
            return mask
        bi = targets[:, 0].long()
        valid = (bi >= 0) & (bi < batch_size)
        if not valid.any():
            return mask
        t = targets[valid].float()
        bi = bi[valid]
        x1 = (t[:, 2] - 0.5 * t[:, 4]) * w
        x2 = (t[:, 2] + 0.5 * t[:, 4]) * w
        y1 = (t[:, 3] - 0.5 * t[:, 5]) * h
        y2 = (t[:, 3] + 0.5 * t[:, 5]) * h
        gx = torch.arange(w, device=device, dtype=torch.float32).view(1, w) + 0.5
        gy = torch.arange(h, device=device, dtype=torch.float32).view(1, h) + 0.5
        in_x = (gx >= x1.unsqueeze(1)) & (gx <= x2.unsqueeze(1))
        in_y = (gy >= y1.unsqueeze(1)) & (gy <= y2.unsqueeze(1))
        # Guarantee sub-pixel small objects cover their center anchor cell
        cx_i = (t[:, 2] * w).long().clamp(0, w - 1)
        cy_i = (t[:, 3] * h).long().clamp(0, h - 1)
        in_x.scatter_(1, cx_i.unsqueeze(1), True)
        in_y.scatter_(1, cy_i.unsqueeze(1), True)
        box_masks = (in_y.unsqueeze(2) & in_x.unsqueeze(1)).float()
        fg = torch.zeros((batch_size, h, w), dtype=torch.float32, device=device)
        fg.index_add_(0, bi, box_masks)
        return torch.where(fg.unsqueeze(1) > 0.5, torch.ones_like(mask), mask)

    def forward(
        self,
        student_preds: Any,
        teacher_preds: Any,
        targets: torch.Tensor,
        epoch: int,
    ) -> Tuple[torch.Tensor, float, float]:
        """
        Compute `(total_consist_per_img, feat_val, cls_val)` in FP32.
        """
        s_dict = self._extract_pred_dict(student_preds)
        t_dict = self._extract_pred_dict(teacher_preds)
        scale = self.schedule_scale(epoch)
        if s_dict is None or t_dict is None or scale <= 0.0:
            dev = targets.device if isinstance(targets, torch.Tensor) else torch.device("cpu")
            return torch.zeros((), dtype=torch.float32, device=dev), 0.0, 0.0

        s_feats = s_dict["feats"]
        t_feats = t_dict["feats"]
        device = s_feats[0].device
        bs = s_feats[0].shape[0]

        # 1. Foreground-Focused Multi-Scale Cosine Feature Consistency on [N3, N4, N5]
        loss_feat = torch.zeros((), dtype=torch.float32, device=device)
        if self.feat_weight > 0.0 and len(s_feats) == len(t_feats) and len(s_feats) > 0:
            per_scale = []
            for fs, ft in zip(s_feats, t_feats):
                fs_f = fs.float()
                ft_f = ft.detach().float()
                cos = F.cosine_similarity(fs_f, ft_f, dim=1, eps=1e-6).unsqueeze(1)  # (B, 1, H, W)
                dist = (1.0 - cos).clamp(0.0, 2.0)
                w_map = self._build_gt_spatial_mask(targets, bs, fs.shape[-2], fs.shape[-1], device)
                per_scale.append((dist * w_map).sum() / w_map.sum().clamp(min=1.0))
            loss_feat = torch.stack(per_scale).mean()

        # 2. Confidence-Gated Bernoulli KL Logit Consistency: KL(p_teacher || p_student) >= 0
        loss_cls = torch.zeros((), dtype=torch.float32, device=device)
        if self.cls_weight > 0.0:
            s_logits = s_dict["scores"].float()           # (B, nc, N)
            t_logits = t_dict["scores"].detach().float()  # (B, nc, N)
            p_t = torch.sigmoid(t_logits).clamp(1e-5, 1.0 - 1e-5)
            conf_mask = (p_t.amax(dim=1, keepdim=True) >= self.cls_tau).float()  # (B, 1, N)
            n_conf = conf_mask.sum()
            if n_conf > 0.5:
                # Exact Bernoulli KL: BCEWithLogits(s_logits, p_t) - H(p_t) >= 0
                bce_st = F.binary_cross_entropy_with_logits(s_logits, p_t, reduction="none")
                ent_t = -(p_t * torch.log(p_t) + (1.0 - p_t) * torch.log(1.0 - p_t))
                kl_map = (bce_st - ent_t).clamp(min=0.0).mean(dim=1, keepdim=True)  # (B, 1, N)
                loss_cls = (kl_map * conf_mask).sum() / n_conf.clamp(min=1.0)

        total_per_img = scale * (self.feat_weight * loss_feat + self.cls_weight * loss_cls)
        return total_per_img, float((scale * self.feat_weight * loss_feat).detach().item()), float(
            (scale * self.cls_weight * loss_cls).detach().item()
        )


__all__ = ["L2SPAnchor", "EMADarkConsistencyLoss"]
