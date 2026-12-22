"""
3-Pillar Detection Knowledge Distillation Loss (`loss/distill.py`):
  1. CWD (Channel-Wise Knowledge Distillation, ICCV 2021) on FPN/PAN Neck features (P3/P4/P5)
  2. BCKD (Binary Classification Knowledge Distillation) on sigmoid detection logits
  3. LD (Localization Distillation) on DFL bounding-box distributions
"""

from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


class _KDAdapterList(nn.Module):
    """DDP-friendly wrapper around 1x1 channel-alignment convs for CWD feature distillation."""

    def __init__(self, student_channels: Sequence[int], teacher_channels: Sequence[int]):
        super().__init__()
        if len(student_channels) != len(teacher_channels):
            raise ValueError(
                f"student_channels ({len(student_channels)}) and teacher_channels ({len(teacher_channels)}) must match."
            )
        self.convs = nn.ModuleList(
            nn.Conv2d(int(cs), int(ct), kernel_size=1, bias=False)
            for cs, ct in zip(student_channels, teacher_channels)
        )
        for conv in self.convs:
            nn.init.kaiming_normal_(conv.weight, mode="fan_out", nonlinearity="relu")

    def forward(self, feats: Sequence[torch.Tensor]) -> List[torch.Tensor]:
        return [conv(f) for conv, f in zip(self.convs, feats)]


class DetectionKDLoss(nn.Module):
    """
    3-pillar detection KD loss between a frozen Teacher (`preds_t`) and a Student (`preds_s`).
    Zero parameters and zero FLOPs are added to the Student model at inference time.
    """

    loss_names: Tuple[str, str, str] = ("cwd", "kd_cls", "kd_dfl")

    def __init__(
        self,
        student_channels: Sequence[int],
        teacher_channels: Sequence[int],
        reg_max: int = 16,
        cwd_weight: float = 0.0,
        cls_weight: float = 0.0,
        dfl_weight: float = 0.0,
        cwd_temp: float = 4.0,
        dfl_temp: float = 10.0,
    ):
        super().__init__()
        self.reg_max = int(reg_max)
        self.cwd_weight = float(cwd_weight)
        self.cls_weight = float(cls_weight)
        self.dfl_weight = float(dfl_weight)
        self.cwd_temp = max(float(cwd_temp), 1e-3)
        self.dfl_temp = max(float(dfl_temp), 1e-3)
        self.adapters: Optional[_KDAdapterList] = (
            _KDAdapterList(student_channels, teacher_channels)
            if self.cwd_weight > 0.0
            else None
        )

    def forward(
        self,
        preds_s: Any,
        preds_t: Any,
        assign_info: Optional[Tuple[torch.Tensor, torch.Tensor, Any]] = None,
        adapters_module: Optional[nn.Module] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        if isinstance(preds_s, tuple):
            preds_s = preds_s[1]
        if isinstance(preds_t, tuple):
            preds_t = preds_t[1]

        s_logits = preds_s["scores"].permute(0, 2, 1).contiguous().float()
        t_logits = preds_t["scores"].permute(0, 2, 1).contiguous().detach().float()
        bs, num_anchors, _ = s_logits.shape
        device = s_logits.device

        if assign_info is not None:
            fg_mask, target_scores, target_scores_sum = assign_info
        else:
            fg_mask = torch.zeros((bs, num_anchors), dtype=torch.bool, device=device)
            target_scores = torch.zeros_like(s_logits)
            target_scores_sum = float(max(bs, 1))

        denom = (
            target_scores_sum.float().clamp(min=1.0)
            if torch.is_tensor(target_scores_sum)
            else max(float(target_scores_sum), 1.0)
        )

        # 1. CWD (Channel-Wise Feature Distillation on Neck P3/P4/P5)
        if self.cwd_weight > 0.0 and self.adapters is not None:
            adp_mod = adapters_module if adapters_module is not None else self.adapters
            feats_s = preds_s["feats"]
            feats_t = preds_t["feats"]
            s_proj = adp_mod(feats_s)
            t_cwd = self.cwd_temp
            kl_sum = s_logits.new_zeros(())
            for fs_adp, ft in zip(s_proj, feats_t):
                ft_flat = ft.detach().float().flatten(2)
                fs_flat = fs_adp.float().flatten(2)
                if fs_flat.shape[-1] != ft_flat.shape[-1]:
                    fs_res = F.interpolate(
                        fs_adp.float(), size=ft.shape[-2:], mode="bilinear", align_corners=False
                    )
                    fs_flat = fs_res.flatten(2)
                p_t = F.softmax(ft_flat / t_cwd, dim=-1)
                log_p_s = F.log_softmax(fs_flat / t_cwd, dim=-1)
                kl_l = F.kl_div(log_p_s, p_t, reduction="none").sum(dim=-1).mean() * (t_cwd * t_cwd)
                kl_sum = kl_sum + kl_l
            l_cwd = (kl_sum / max(len(feats_s), 1)) * self.cwd_weight
        else:
            l_cwd = s_logits.new_zeros(())

        # 2. BCKD (Binary Classification Logit Distillation weighted by |p_t - p_s|)
        if self.cls_weight > 0.0:
            p_t = t_logits.sigmoid()
            p_s_det = s_logits.detach().sigmoid()
            bce_st = F.binary_cross_entropy_with_logits(s_logits, p_t, reduction="none")
            ent_t = F.binary_cross_entropy_with_logits(t_logits, p_t, reduction="none")
            kl_bin = (bce_st - ent_t).clamp(min=0.0)
            w_imp = (p_t - p_s_det).abs()
            l_cls = ((kl_bin * w_imp).sum() / denom) * self.cls_weight
        else:
            l_cls = s_logits.new_zeros(())

        # 3. LD (Localization DFL Distribution Distillation)
        if self.dfl_weight > 0.0 and self.reg_max > 1:
            s_boxes = preds_s["boxes"].permute(0, 2, 1).contiguous().float()
            t_boxes = preds_t["boxes"].permute(0, 2, 1).contiguous().detach().float()
            p_t_max = t_logits.sigmoid().amax(dim=-1)
            val_mask = fg_mask.bool() | (p_t_max > 0.25)
            if val_mask.any():
                sb = s_boxes[val_mask].view(-1, 4, self.reg_max)
                tb = t_boxes[val_mask].view(-1, 4, self.reg_max)
                t_dfl = self.dfl_temp
                pt_b = F.softmax(tb / t_dfl, dim=-1)
                lps_b = F.log_softmax(sb / t_dfl, dim=-1)
                kl_b = (
                    F.kl_div(lps_b, pt_b, reduction="none").sum(dim=-1).mean(dim=-1)
                    * (t_dfl * t_dfl)
                )
                w_loc = torch.maximum(
                    target_scores.sum(dim=-1).to(dtype=p_t_max.dtype), p_t_max
                )[val_mask]
                l_dfl = ((kl_b * w_loc).sum() / w_loc.sum().clamp(min=1.0)) * self.dfl_weight
            else:
                l_dfl = 0.0 * s_boxes.sum()
        else:
            l_dfl = s_logits.new_zeros(())

        total_kd = (l_cwd + l_cls + l_dfl) * bs
        return total_kd, torch.stack((l_cwd, l_cls, l_dfl)).detach()
