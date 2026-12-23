"""
ShadowGuard-YOLO11 v3: Dichromatic Orthogonal Shadow-Disentangled Detection (`net.Yolov11.shadow`).

Built cleanly on top of vanilla YOLOv11 (24-layer `origin/main` baseline, 100% COCO weight key
compatible, 100% BN-free, completely independent from S7) with 4 synergistic shadow-physics pillars:

  0. `DichromaticShadowCueExtractor` (0 trainable params, FP32 optical physics at 160x160):
     Extracts 6 Shafer-Dichromatic shadow/reflection cues on raw input images:
       - `E_chi`:      Finlayson Log-Chromaticity Gradient (shadow-invariant material boundaries)
       - `M_sh_edge`:  Cast-Shadow Boundary Indicator `ReLU(E_lum - 0.85 * E_chi) * (1 - 0.5 * L)`
       - `M_penumbra`: Multi-scale local illumination deficit (36px / 84px / 168px)
       - `T_weber`:    Illumination-invariant Weber internal texture `||grad log(L + 0.05)||`
       - `M_spec`:     Specular / wet-road / glass reflection ghost cue (bright & desaturated)
       - `L_raw`:      Max-channel Retinex illumination `max(R, G, B)`

  1. `HomomorphicShadowNormalizer` (Pre-Stem, ~9.5K params, BN-free, default True in v3):
     Predicts a smooth low-frequency (`40x40 -> HxW`) global exposure + local shadow-trough lift
     (`M_penumbra`) + specular glare roll-off (`M_spec`) luminance map, applied via an EXACT
     chromaticity-preserving scalar ratio `I_out = I_in * (Y_out / Y_in)`. Paired with
     `ShadowStemBNAligner` during Stage-1 freeze (`Ep 1-20`) to eliminate the Ep-21 unfreeze shock.

  2. `ShadowSuppressC2PSA` v3 (at `L10 C2PSA`, 20x20, ~27K params, BN-free):
     Global Scene-Lighting FiLM (distinguishing harsh directional shadows vs uniform dark scenes) +
     3-way `[P_cast_shadow, P_dark_obj, P_neutral]` attention key-bias suppression (`-beta_sh * P_sh`)
     & dark-object rescue (`+beta_dk * P_dark`) + contractive `OrthogonalShadowProjector` on `L10`.

  3. `ShadowOrthogonalP2Bridge` (bridges `L2 P2 160x160 -> L16 N3 80x80`, ~135K params, BN-free):
     - Stage A: Dual-Prototype Gram-Schmidt Orthogonal Shadow & Glare Subspace Erasure at `160x160`
       (surgically erases cast-shadow & glare feature vectors while keeping orthogonal object channels).
     - Stage B: Lossless `PixelUnshuffle(2)` + `LayerNorm2d` + shared `Z_dichro (32ch)` material-boundary
       affine modulation.
     - Stage C: Shadow-Masked Cross-Semantic Attention (`Q = N3`, `K/V = P2_perp` masked by
       `W_fg = (1 - P_sh)(0.65 + 0.35 * P_dark)`) + Spatial Semantic-Agreement Gate (fixes v2's
       mAP@75 blur!) + Orthogonal Shadow Erasure on `N3`.

  4. `ShadowGatedNeck` v3 (at `N4 40x40` & `N5 20x20`, ~36K params, BN-free):
     Reuses `Z_dichro (32ch)` across PAN scales + applies scale-specific `OrthogonalShadowProjector`
     to detach cast shadows from `Table / People / Chair / Car` boxes + directional strip contour
     reinforcement + 3-way dark-object rescue.
"""

import math
from typing import Any, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from .common import C2PSA


class LayerNorm2d(nn.Module):
    """Channel-wise LayerNorm for 2D feature maps `(B, C, H, W)` (FP32-safe, BN-free)."""

    def __init__(self, num_channels: int, eps: float = 1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(num_channels))
        self.bias = nn.Parameter(torch.zeros(num_channels))
        self.eps = float(eps)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        dtype = x.dtype
        x_f = x.float()
        mean = x_f.mean(dim=1, keepdim=True)
        var = (x_f - mean).pow(2).mean(dim=1, keepdim=True)
        x_norm = (x_f - mean) * torch.rsqrt(var + self.eps)
        out = x_norm * self.weight.float().view(1, -1, 1, 1) + self.bias.float().view(1, -1, 1, 1)
        return out.to(dtype=dtype)


class OrthogonalShadowProjector(nn.Module):
    """
    Contractive Per-Image Orthogonal Shadow-Subspace Erasure (`~C + 1` params, BN-free).
    Estimates this image's cast-shadow feature direction `u` via shadow-weighted pooling of
    detached features, modulates by learnable channel sensitivity `sigmoid(ch_logit)`, normalizes
    to unit length `||u||_2 = 1`, and orthogonally subtracts ONLY that shadow subspace wherever
    `shadow_mask` is active:
        F_perp = F - lambda * shadow_mask * <F, u> * u,   lambda in (0, max_strength).
    Because `u` is unit-norm and detached from spatial pooling, the linear operator is strictly
    contractive (`||F_perp||_2 <= ||F||_2`) and preserves all `C - 1` orthogonal object dimensions.
    """

    def __init__(
        self,
        channels: int,
        init_logit: float = -1.5,
        max_strength: float = 0.70,
    ):
        super().__init__()
        self.is_new_module = True
        self.channels = int(channels)
        self.init_logit = float(init_logit)
        self.max_strength = float(max_strength)
        self.ch_logit = nn.Parameter(torch.zeros(self.channels))
        self.lambda_logit = nn.Parameter(torch.tensor(self.init_logit))

    def reset_shadow_priors(self) -> None:
        self.ch_logit.data.zero_()
        self.lambda_logit.data.fill_(self.init_logit)

    def forward(self, feat: torch.Tensor, shadow_mask: torch.Tensor) -> torch.Tensor:
        dtype = feat.dtype
        with torch.amp.autocast(device_type=feat.device.type, enabled=False):
            f = feat.float()
            m = shadow_mask.float().clamp(0.0, 1.0)
            w_pool = m.detach()
            denom = w_pool.sum(dim=(2, 3), keepdim=True).clamp(min=1e-4)
            proto = (f.detach() * w_pool).sum(dim=(2, 3), keepdim=True) / denom
            ch_w = torch.sigmoid(self.ch_logit.float()).view(1, -1, 1, 1)
            u = F.normalize(proto * ch_w, dim=1, eps=1e-6)
            proj = (f * u).sum(dim=1, keepdim=True) * u
            lam = self.max_strength * torch.sigmoid(self.lambda_logit.float())
            out = f - lam * m * proj
        return out.to(dtype=dtype)


class DichromaticShadowCueExtractor(nn.Module):
    """
    Zero-parameter optical physics shadow & reflection cue extractor in FP32.
    Produces 6 normalized maps `[E_chi, M_sh_edge, M_penumbra, T_weber, M_spec, L_raw]`
    at 1/4 input resolution (`160x160` for `640x640` inputs) and caches the letterbox valid mask.
    """

    def __init__(self, chroma_eps: float = 0.005, weber_eps: float = 0.05):
        super().__init__()
        self.chroma_eps = float(chroma_eps)
        self.weber_eps = float(weber_eps)
        self.last_valid_mask: Optional[torch.Tensor] = None
        sobel_x = torch.tensor(
            [[-1.0, 0.0, 1.0], [-2.0, 0.0, 2.0], [-1.0, 0.0, 1.0]], dtype=torch.float32
        ).view(1, 1, 3, 3) / 4.0
        sobel_y = torch.tensor(
            [[-1.0, -2.0, -1.0], [0.0, 0.0, 0.0], [1.0, 2.0, 1.0]], dtype=torch.float32
        ).view(1, 1, 3, 3) / 4.0
        self.register_buffer("_sobel_x", sobel_x, persistent=False)
        self.register_buffer("_sobel_y", sobel_y, persistent=False)
        self.register_buffer("_sobel_x3", sobel_x.repeat(3, 1, 1, 1), persistent=False)
        self.register_buffer("_sobel_y3", sobel_y.repeat(3, 1, 1, 1), persistent=False)

    @staticmethod
    def _naka_rushton_norm(x: torch.Tensor, min_scale: float = 0.05) -> torch.Tensor:
        """Smooth, outlier-proof per-image normalization into [0, 1] with a noise-safe floor."""
        scale = (x.mean(dim=(2, 3), keepdim=True) * 2.0).clamp(min=min_scale)
        return (x / (scale + x)).clamp(0.0, 1.0)

    @staticmethod
    @torch.no_grad()
    def detect_valid_mask(x_fp32: torch.Tensor) -> torch.Tensor:
        """Detect valid image pixels vs flat gray letterbox borders (114/255 or gamma-shifted)."""
        b, _, h, w = x_fp32.shape
        is_gray = (x_fp32.amax(dim=1, keepdim=True) - x_fp32.amin(dim=1, keepdim=True)) < 2e-3
        luma = x_fp32.mean(dim=1, keepdim=True)
        is_mid_gray = is_gray & (luma > 0.15) & (luma < 0.85)
        luma_pad = F.pad(luma, (1, 1, 1, 1), mode="replicate")
        is_flat = (
            F.max_pool2d(luma_pad, 3, stride=1) - (-F.max_pool2d(-luma_pad, 3, stride=1))
        ) < 2e-3
        cand_pad = is_mid_gray & is_flat

        r0, r1 = min(1, h - 1), max(0, h - 2)
        c0, c1 = min(1, w - 1), max(0, w - 2)
        corner_luma = torch.stack(
            [luma[:, 0, r0, c0], luma[:, 0, r0, c1], luma[:, 0, r1, c0], luma[:, 0, r1, c1]],
            dim=1,
        ).view(b, 4, 1, 1)
        corner_valid = torch.stack(
            [
                cand_pad[:, 0, r0, c0],
                cand_pad[:, 0, r0, c1],
                cand_pad[:, 0, r1, c0],
                cand_pad[:, 0, r1, c1],
            ],
            dim=1,
        ).view(b, 4, 1, 1)
        matches_corner = (((luma - corner_luma).abs() < 2e-3) & corner_valid).any(
            dim=1, keepdim=True
        )
        pad_core = cand_pad & matches_corner
        pad_adj = F.max_pool2d(pad_core.float(), kernel_size=3, stride=1, padding=1) > 0.5
        is_pad = pad_core | (is_mid_gray & matches_corner & pad_adj)
        valid_mask = (~is_pad).float()
        too_small = valid_mask.mean(dim=(2, 3), keepdim=True) < 0.05
        return torch.where(too_small, torch.ones_like(valid_mask), valid_mask)

    def forward(self, raw_img: torch.Tensor) -> torch.Tensor:
        with torch.amp.autocast(device_type=raw_img.device.type, enabled=False):
            x = raw_img.float().clamp(0.0, 1.0)
            _, c, h, w = x.shape
            valid_full = self.detect_valid_mask(x)
            self.last_valid_mask = valid_full
            if min(h, w) >= 16:
                x_q = F.avg_pool2d(x, kernel_size=4, stride=4)
                valid_q = (F.avg_pool2d(valid_full, kernel_size=4, stride=4) > 0.5).float()
            else:
                qh, qw = max(4, h // 4), max(4, w // 4)
                x_q = F.interpolate(x, size=(qh, qw), mode="bilinear", align_corners=False)
                valid_q = (
                    F.interpolate(valid_full, size=(qh, qw), mode="bilinear", align_corners=False) > 0.5
                ).float()

            v_max = x_q.amax(dim=1, keepdim=True)
            v_min = x_q.amin(dim=1, keepdim=True)

            # 1. Shadow-invariant Log-Chromaticity Gradient (Finlayson model)
            if c == 3:
                log_rgb = torch.log(x_q + self.chroma_eps)
                log_chroma = log_rgb - log_rgb.mean(dim=1, keepdim=True)
                lc_pad = F.pad(log_chroma, (1, 1, 1, 1), mode="replicate")
                gx_c = F.conv2d(lc_pad, self._sobel_x3, groups=3)
                gy_c = F.conv2d(lc_pad, self._sobel_y3, groups=3)
                e_chi_raw = torch.sqrt((gx_c.pow(2) + gy_c.pow(2)).sum(dim=1, keepdim=True) + 1e-6) * valid_q
                e_chi = self._naka_rushton_norm(e_chi_raw, min_scale=0.06)
            else:
                e_chi = torch.zeros_like(v_max)

            # 2. Luminance Gradient & Cast-Shadow Boundary Indicator
            v_pad = F.pad(v_max, (1, 1, 1, 1), mode="replicate")
            gx_l = F.conv2d(v_pad, self._sobel_x)
            gy_l = F.conv2d(v_pad, self._sobel_y)
            e_lum = self._naka_rushton_norm(
                torch.sqrt(gx_l.pow(2) + gy_l.pow(2) + 1e-6) * valid_q, min_scale=0.04
            )
            m_sh_edge = (F.relu(e_lum - 0.85 * e_chi) * (1.0 - 0.5 * v_max) * valid_q).clamp(0.0, 1.0)

            # 3. Multi-scale Local Illumination Deficit (Penumbra / Cast-Shadow Trough: 36px, 84px, 168px)
            surr_local = F.avg_pool2d(F.pad(v_max, (4, 4, 4, 4), mode="replicate"), 9, stride=1)
            surr_mid = F.avg_pool2d(F.pad(v_max, (10, 10, 10, 10), mode="replicate"), 21, stride=1)
            v_half = F.avg_pool2d(v_max, kernel_size=2, stride=2) if min(v_max.shape[-2:]) >= 4 else v_max
            surr_wide_half = F.avg_pool2d(F.pad(v_half, (10, 10, 10, 10), mode="replicate"), 21, stride=1)
            surr_wide = F.interpolate(
                surr_wide_half, size=v_max.shape[-2:], mode="bilinear", align_corners=False
            )
            surr = (surr_local + surr_mid + surr_wide) / 3.0
            m_penumbra = ((F.relu(surr - v_max) / (surr + 0.05)) * valid_q).clamp(0.0, 1.0)

            # 4. Illumination-Invariant Weber Internal Texture (protects dark real objects)
            log_l = torch.log(v_max + self.weber_eps)
            ll_pad = F.pad(log_l, (1, 1, 1, 1), mode="replicate")
            gx_w = F.conv2d(ll_pad, self._sobel_x)
            gy_w = F.conv2d(ll_pad, self._sobel_y)
            t_weber = self._naka_rushton_norm(
                torch.sqrt(gx_w.pow(2) + gy_w.pow(2) + 1e-6) * valid_q, min_scale=0.06
            )

            # 5. Specular / Wet-Road Reflection Ghost Cue (bright + desaturated)
            sat = (v_max - v_min) / (v_max + 1e-4)
            m_spec = (
                (F.relu(v_max - 0.75) * 4.0).clamp(0.0, 1.0) * (1.0 - sat).clamp(0.0, 1.0) * valid_q
            )

            return torch.cat((e_chi, m_sh_edge, m_penumbra, t_weber, m_spec, v_max), dim=1)


class HomomorphicShadowNormalizer(nn.Module):
    """
    ShadowGuard v3 Pillar 1: Chromaticity-Preserving Homomorphic Shadow Normalizer (~9.5K params, BN-free).
    Decomposes low-light shadowed inputs via a smooth low-frequency (`40x40 -> HxW`) illumination
    envelope predicting:
      - Global exposure gamma (`gamma_glob in [0.64, 1.57]`) aligning dark frames toward COCO range
      - Local smooth shadow-trough lift (`delta_sh * M_penumbra * (1 - Y)`) exposing dark objects
        hiding inside cast shadows while softening harsh shadow step contrast
      - Local specular glare roll-off (`-delta_spec * M_spec * Y`) taming bright reflection hotspots
    Applied via a single scalar luminance ratio `scale = Y_out / Y_in` across RGB so material
    chromaticity ratios `R/G` and `B/G` are preserved identically with zero color shift or edge halos.
    """

    def __init__(
        self,
        in_channels: int = 3,
        mid_ch: int = 24,
        max_glob_log_gamma: float = 0.45,
        max_shadow_lift: float = 0.55,
        max_spec_rolloff: float = 0.35,
    ):
        super().__init__()
        self.is_new_module = True
        self.in_channels = int(in_channels)
        self.mid_ch = int(mid_ch)
        self.max_glob_log_gamma = float(max_glob_log_gamma)
        self.max_shadow_lift = float(max_shadow_lift)
        self.max_spec_rolloff = float(max_spec_rolloff)
        self.last_valid_mask: Optional[torch.Tensor] = None
        gn = 4 if self.mid_ch % 4 == 0 else 1

        # 160x160 -> 80x80 -> 40x40 smooth illumination envelope encoder
        self.enc = nn.Sequential(
            nn.Conv2d(
                self.in_channels + 3,
                self.mid_ch,
                kernel_size=3,
                stride=2,
                padding=1,
                padding_mode="replicate",
                bias=False,
            ),
            nn.GroupNorm(gn, self.mid_ch),
            nn.SiLU(inplace=True),
            nn.Conv2d(
                self.mid_ch,
                self.mid_ch,
                kernel_size=3,
                stride=2,
                padding=1,
                groups=self.mid_ch,
                padding_mode="replicate",
                bias=False,
            ),
            nn.Conv2d(self.mid_ch, self.mid_ch, kernel_size=1, bias=False),
            nn.GroupNorm(gn, self.mid_ch),
            nn.SiLU(inplace=True),
            nn.Conv2d(
                self.mid_ch,
                self.mid_ch,
                kernel_size=3,
                stride=1,
                padding=1,
                groups=self.mid_ch,
                padding_mode="replicate",
                bias=False,
            ),
            nn.Conv2d(self.mid_ch, self.mid_ch, kernel_size=1, bias=False),
            nn.GroupNorm(gn, self.mid_ch),
            nn.SiLU(inplace=True),
        )
        self.glob_head = nn.Linear(self.mid_ch * 2, 1, bias=True)
        self.local_head = nn.Conv2d(
            self.mid_ch, 2, kernel_size=3, padding=1, padding_mode="replicate", bias=True
        )
        self.reset_shadow_priors()

    def reset_shadow_priors(self) -> None:
        nn.init.normal_(self.glob_head.weight, mean=0.0, std=0.01)
        nn.init.zeros_(self.glob_head.bias)
        nn.init.normal_(self.local_head.weight, mean=0.0, std=0.01)
        nn.init.constant_(self.local_head.bias, -2.5)

    def forward(
        self,
        x: torch.Tensor,
        cues_q: torch.Tensor,
        valid_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        _, _, h, w = x.shape
        x_fp32 = x.float().clamp(0.0, 1.0)
        if valid_mask is None or valid_mask.shape[-2:] != (h, w):
            valid_mask = DichromaticShadowCueExtractor.detect_valid_mask(x_fp32)
        self.last_valid_mask = valid_mask

        q_hw = cues_q.shape[-2:]
        x_q = F.interpolate(x_fp32, size=q_hw, mode="bilinear", align_corners=False)
        # Select [M_penumbra(2), M_spec(4), L_raw(5)]
        sel_cues = torch.cat((cues_q[:, 2:3], cues_q[:, 4:5], cues_q[:, 5:6]), dim=1)
        feat = self.enc(torch.cat((x_q, sel_cues), dim=1).to(dtype=x.dtype))

        local_raw = self.local_head(feat).float()
        low_hw = feat.shape[-2:]

        with torch.amp.autocast(device_type=x.device.type, enabled=False):
            feat_f = feat.float()
            vm_low = (
                F.adaptive_avg_pool2d(valid_mask, low_hw) > 0.5
            ).float()
            vm_sum = vm_low.sum(dim=(2, 3), keepdim=True).clamp(min=1.0)
            feat_mean = (feat_f * vm_low).sum(dim=(2, 3)) / vm_sum.squeeze(-1).squeeze(-1)
            feat_max = (feat_f * vm_low).amax(dim=(2, 3))
            glob_in = torch.cat((feat_mean, feat_max), dim=1)

            delta_glob = self.max_glob_log_gamma * torch.tanh(self.glob_head(glob_in)).view(-1, 1, 1, 1)
            gamma_glob = torch.exp(delta_glob)

            pen_low = F.adaptive_avg_pool2d(cues_q[:, 2:3].float(), low_hw)
            spec_low = F.adaptive_avg_pool2d(cues_q[:, 4:5].float(), low_hw)
            delta_sh_low = self.max_shadow_lift * torch.sigmoid(local_raw[:, 0:1]) * pen_low
            delta_spec_low = self.max_spec_rolloff * torch.sigmoid(local_raw[:, 1:2]) * spec_low

            delta_sh = F.interpolate(delta_sh_low, size=(h, w), mode="bilinear", align_corners=False)
            delta_spec = F.interpolate(delta_spec_low, size=(h, w), mode="bilinear", align_corners=False)

            y_in = x_fp32.amax(dim=1, keepdim=True).clamp(min=1e-4)
            y_base = y_in.pow(gamma_glob)
            y_out = (
                y_base * torch.exp(delta_sh * (1.0 - y_base) - delta_spec * y_base)
            ).clamp(1e-4, 1.0)
            scale = (y_out / y_in).clamp(0.25, 4.0)
            out = (x_fp32 * scale).clamp(0.0, 1.0)
            out = torch.where(valid_mask > 0.5, out, x_fp32)
        return out.to(dtype=x.dtype)


# Backward-compatible alias
ShadowSofteningStem = HomomorphicShadowNormalizer


class ShadowSuppressC2PSA(nn.Module):
    """
    ShadowGuard v3 Pillar 2: Scene-Conditioned 3-Way Shadow-Suppressing & Orthogonal-Erasure
    Attention at `L10 C2PSA` (20x20, ~27K params, BN-free).
    Preserves 100% of pretrained COCO `C2PSA` state_dict keys:
      1. Conditions fused `P5` + dichromatic cues via Global Scene-Lighting FiLM (`mean + max`
         of 6 optical cues) so `L10` distinguishes harsh directional shadows vs uniform pitch-dark.
      2. Predicts mutually exclusive `[P_cast_shadow, P_dark_obj, P_neutral]`:
         - Strictly NEGATIVE key bias `-softplus(beta_sh) * P_sh * softplus(k_sh)` blocks shadow keys.
         - Bounded POSITIVE rescue bias `+softplus(beta_dk) * P_dark * sigmoid(k_dk)` protects dark objects.
         - Shadow-free foreground Q-K affinity weighted by `(1 - P_sh)`.
      3. Applies contractive `OrthogonalShadowProjector` on `L10` output (erasing cast-shadow feature
         directions while preserving orthogonal object semantics) + dark-object boost and returns
         `(out, [P_sh, P_dark])` to guide P2->N3 and PAN scales.
    """

    def __init__(
        self,
        feat_ch: int = 512,
        num_heads: int = 4,
        cue_ch: int = 6,
        sem_ch: int = 16,
        mid_ch: int = 24,
        aff_rank: int = 4,
        alpha_init: float = 0.1,
    ):
        super().__init__()
        self.is_new_module = True
        self.feat_ch = int(feat_ch)
        self.num_heads = max(1, int(num_heads))
        self.cue_ch = int(cue_ch)
        self.sem_ch = int(sem_ch)
        self.mid_ch = int(mid_ch)
        self.aff_rank = max(2, int(aff_rank))
        self.alpha_init = float(alpha_init)

        gn_s = 4 if self.sem_ch % 4 == 0 else 1
        gn_m = 4 if self.mid_ch % 4 == 0 else 1

        self.sem_proj = nn.Sequential(
            nn.Conv2d(self.feat_ch, self.sem_ch, kernel_size=1, bias=False),
            nn.GroupNorm(gn_s, self.sem_ch),
            nn.SiLU(inplace=True),
        )
        self.phys_enc = nn.Sequential(
            nn.Conv2d(
                self.cue_ch,
                self.sem_ch,
                kernel_size=3,
                padding=1,
                padding_mode="replicate",
                bias=False,
            ),
            nn.GroupNorm(gn_s, self.sem_ch),
            nn.SiLU(inplace=True),
        )
        fuse_in = 2 * self.sem_ch
        self.fuse = nn.Sequential(
            nn.Conv2d(
                fuse_in,
                fuse_in,
                kernel_size=3,
                padding=1,
                padding_mode="replicate",
                groups=fuse_in,
                bias=False,
            ),
            nn.Conv2d(fuse_in, self.mid_ch, kernel_size=1, bias=False),
            nn.GroupNorm(gn_m, self.mid_ch),
            nn.SiLU(inplace=True),
        )

        # Global scene-lighting FiLM (distinguishes harsh cast-shadow frames vs uniform dark frames)
        self.scene_film = nn.Sequential(
            nn.Linear(self.cue_ch * 2, self.mid_ch, bias=True),
            nn.SiLU(inplace=True),
            nn.Linear(self.mid_ch, self.mid_ch * 2, bias=True),
        )

        # 3-way mutually exclusive semantic-shadow partition: [cast_shadow, dark_object, neutral]
        self.disentangle_head = nn.Conv2d(
            self.mid_ch, 3, kernel_size=3, padding=1, padding_mode="replicate", bias=True
        )

        # Per-head attention key biases: negative for cast shadow, positive rescue for dark objects
        self.head_sh_key = nn.Conv2d(self.mid_ch, self.num_heads, kernel_size=1, bias=True)
        self.head_dk_key = nn.Conv2d(self.mid_ch, self.num_heads, kernel_size=1, bias=True)
        self.beta_sh_raw = nn.Parameter(torch.full((self.num_heads,), -1.2))
        self.beta_dk_raw = nn.Parameter(torch.full((self.num_heads,), -1.5))

        # Shadow-free foreground Q-K affinity bias (gated by 1 - P_shadow)
        self.proj_q = nn.Conv2d(self.mid_ch, self.num_heads * self.aff_rank, kernel_size=1, bias=False)
        self.proj_k = nn.Conv2d(self.mid_ch, self.num_heads * self.aff_rank, kernel_size=1, bias=False)
        self.beta_fg = nn.Parameter(torch.full((self.num_heads,), self.alpha_init))

        # Orthogonal shadow erasure + dark-object rescue + shadow-free context reinforcement
        self.ortho_proj = OrthogonalShadowProjector(self.feat_ch, init_logit=-1.5, max_strength=0.65)
        self.proj_fg = nn.Conv2d(self.mid_ch, self.feat_ch, kernel_size=1, bias=True)
        self.alpha_res_logit = nn.Parameter(torch.tensor(-1.5))
        self.alpha_fg = nn.Parameter(torch.tensor(self.alpha_init))

        self.reset_shadow_priors()

    def reset_shadow_priors(self) -> None:
        nn.init.normal_(self.scene_film[2].weight, mean=0.0, std=0.02)
        nn.init.zeros_(self.scene_film[2].bias)
        nn.init.normal_(self.disentangle_head.weight, mean=0.0, std=0.02)
        with torch.no_grad():
            self.disentangle_head.bias.copy_(torch.tensor([-1.5, -1.5, 0.0]))
        nn.init.normal_(self.head_sh_key.weight, mean=0.0, std=0.02)
        nn.init.zeros_(self.head_sh_key.bias)
        nn.init.normal_(self.head_dk_key.weight, mean=0.0, std=0.02)
        nn.init.zeros_(self.head_dk_key.bias)
        nn.init.kaiming_normal_(self.proj_q.weight, mode="fan_out", nonlinearity="linear")
        nn.init.kaiming_normal_(self.proj_k.weight, mode="fan_out", nonlinearity="linear")
        nn.init.normal_(self.proj_fg.weight, mean=0.0, std=0.02)
        nn.init.zeros_(self.proj_fg.bias)
        self.beta_sh_raw.data.fill_(-1.2)
        self.beta_dk_raw.data.fill_(-1.5)
        self.beta_fg.data.fill_(self.alpha_init)
        self.ortho_proj.reset_shadow_priors()
        self.alpha_res_logit.data.fill_(-1.5)
        self.alpha_fg.data.fill_(self.alpha_init)

    def forward(
        self,
        c2psa_mod: C2PSA,
        x: torch.Tensor,
        cues_q: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        b, _, h, w = x.shape
        n = h * w
        dtype = x.dtype

        cues_s = F.adaptive_avg_pool2d(cues_q, (h, w)).to(dtype=dtype)
        z_sh = self.fuse(torch.cat((self.sem_proj(x), self.phys_enc(cues_s)), dim=1))

        # Scene-lighting FiLM conditioning
        scene_desc = torch.cat(
            (cues_s.mean(dim=(2, 3)), cues_s.amax(dim=(2, 3))), dim=1
        )
        film_g, film_b = self.scene_film(scene_desc).chunk(2, dim=1)
        z_sh = z_sh * (1.0 + 0.3 * torch.tanh(film_g).view(b, self.mid_ch, 1, 1)) + (
            0.3 * film_b.view(b, self.mid_ch, 1, 1)
        )

        dis_logits = self.disentangle_head(z_sh)
        sh_key_raw = self.head_sh_key(z_sh)
        dk_key_raw = self.head_dk_key(z_sh)
        uq_raw = self.proj_q(z_sh)
        uk_raw = self.proj_k(z_sh)

        with torch.amp.autocast(device_type=x.device.type, enabled=False):
            probs = F.softmax(dis_logits.float(), dim=1)  # (B, 3, H, W)
            p_sh = probs[:, 0:1]    # Cast shadow / reflection ghost
            p_dark = probs[:, 1:2]  # Dark real object sitting inside shadow

            p_sh_flat = p_sh.reshape(b, 1, 1, n)
            p_dk_flat = p_dark.reshape(b, 1, 1, n)

            beta_sh = F.softplus(self.beta_sh_raw.float()).view(1, self.num_heads, 1, 1)
            k_sh = F.softplus(sh_key_raw.float().reshape(b, self.num_heads, 1, n))
            b_suppress = -beta_sh * p_sh_flat * k_sh

            beta_dk = F.softplus(self.beta_dk_raw.float()).view(1, self.num_heads, 1, 1)
            k_dk = torch.sigmoid(dk_key_raw.float().reshape(b, self.num_heads, 1, n))
            b_rescue = beta_dk * p_dk_flat * k_dk

            uq = F.normalize(
                uq_raw.float().reshape(b, self.num_heads, self.aff_rank, n), dim=2, eps=1e-6
            )
            uk = F.normalize(
                uk_raw.float().reshape(b, self.num_heads, self.aff_rank, n), dim=2, eps=1e-6
            )
            b_fg = (
                self.beta_fg.float().view(1, self.num_heads, 1, 1)
                * (uq.transpose(-2, -1) @ uk)
                * (1.0 - p_sh_flat)
            )
            attn_bias = b_suppress + b_rescue + b_fg
            p_global = torch.cat((p_sh, p_dark), dim=1)  # (B, 2, H, W)

        out = c2psa_mod(x, attn_bias=attn_bias)

        p_sh_t = p_sh.to(dtype=dtype)
        p_dk_t = p_dark.to(dtype=dtype)
        out = self.ortho_proj(out, p_sh_t)
        res_s = (0.40 * torch.sigmoid(self.alpha_res_logit)).to(dtype=dtype)
        fg_boost = self.alpha_fg.to(dtype=dtype) * (1.0 - p_sh_t) * self.proj_fg(z_sh)
        out = out * (1.0 + res_s * p_dk_t) + fg_boost
        return out, p_global


class ShadowOrthogonalP2Bridge(nn.Module):
    """
    ShadowGuard v3 Pillar 3: Orthogonal Shadow-Purified Cross-Semantic `P2 (160x160) -> N3 (80x80)`
    Bridge (~135K params, BN-free).
      - Stage A: Dual-Prototype Gram-Schmidt Orthogonal Shadow & Specular Erasure directly on `P2`
        at `160x160` (removes cast-shadow & glare subspaces while preserving orthogonal object edges).
      - Stage B: Lossless `PixelUnshuffle(2)` + `LayerNorm2d` + shared `Z_dichro (32ch)` dichromatic
        material-boundary affine modulation (reused downstream by `ShadowGatedNeck` at `N4/N5`).
      - Stage C: Shadow-Masked Cross-Semantic Attention (`Q = N3`, `K/V = P2_mod`, cast-shadow pixels
        masked out BEFORE channel correlation) + Spatial Semantic-Agreement Gate (stops raw `P2`
        background clutter from blurring tight boxes, rescuing `mAP@75`!) + Orthogonal `N3` shadow
        erasure.
    """

    def __init__(
        self,
        c_n3: int = 128,
        c_p2: int = 128,
        cue_ch: int = 6,
        dichro_ch: int = 32,
        num_heads: int = 4,
        reduction: int = 2,
        alpha_init: float = 0.1,
    ):
        super().__init__()
        self.is_new_module = True
        self.c_n3 = int(c_n3)
        self.c_p2 = int(c_p2)
        self.cue_ch = int(cue_ch)
        self.dichro_ch = int(dichro_ch)
        self.num_heads = max(1, int(num_heads))
        self.alpha_init = float(alpha_init)

        inner_dim = max(self.c_n3 // max(reduction, 1), self.num_heads)
        inner_dim = max(self.num_heads, (inner_dim // self.num_heads) * self.num_heads)
        self.inner_dim = inner_dim
        self.head_dim = inner_dim // self.num_heads
        gn_d = 8 if self.dichro_ch % 8 == 0 else (4 if self.dichro_ch % 4 == 0 else 1)

        # Stage A: Dual-Prototype Orthogonal Shadow & Glare Erasure on P2 at native 160x160
        # Input: [p2_avg, p2_max, M_sh_edge, M_penumbra, T_weber, M_spec] = 6ch -> [G_sh, G_gl] (2ch)
        self.p2_scrub_net = nn.Sequential(
            nn.Conv2d(6, 12, kernel_size=3, padding=1, padding_mode="replicate", bias=False),
            nn.GroupNorm(4, 12),
            nn.SiLU(inplace=True),
            nn.Conv2d(12, 2, kernel_size=3, padding=1, padding_mode="replicate", bias=True),
        )
        self.p2_ch_sh_logit = nn.Parameter(torch.zeros(self.c_p2))
        self.p2_ch_gl_logit = nn.Parameter(torch.zeros(self.c_p2))
        self.p2_lam_sh_logit = nn.Parameter(torch.tensor(-1.5))
        self.p2_lam_gl_logit = nn.Parameter(torch.tensor(-1.5))

        # Stage B: Lossless PixelUnshuffle(2) + LayerNorm2d + Shared Dichromatic Prior Z_dichro (80x80)
        self.p2_down = nn.Sequential(
            nn.Conv2d(self.c_p2 * 4, self.c_n3, kernel_size=1, bias=False),
            LayerNorm2d(self.c_n3),
            nn.SiLU(inplace=True),
        )
        self.dichro_enc = nn.Sequential(
            nn.Conv2d(
                self.cue_ch,
                self.dichro_ch,
                kernel_size=3,
                stride=2,
                padding=1,
                padding_mode="replicate",
                bias=False,
            ),
            nn.GroupNorm(gn_d, self.dichro_ch),
            nn.SiLU(inplace=True),
            nn.Conv2d(
                self.dichro_ch,
                self.dichro_ch,
                kernel_size=3,
                stride=1,
                padding=1,
                groups=self.dichro_ch,
                padding_mode="replicate",
                bias=False,
            ),
            nn.Conv2d(self.dichro_ch, self.dichro_ch, kernel_size=1, bias=False),
            nn.GroupNorm(gn_d, self.dichro_ch),
            nn.SiLU(inplace=True),
        )
        self.dichro_scale = nn.Conv2d(self.dichro_ch, self.c_n3, kernel_size=1, bias=True)
        self.dichro_shift = nn.Conv2d(self.dichro_ch, self.c_n3, kernel_size=1, bias=True)
        self.alpha_dichro_s = nn.Parameter(torch.tensor(self.alpha_init))
        self.alpha_dichro_b = nn.Parameter(torch.tensor(self.alpha_init))

        # Stage C: 3-Way Shadow Disentanglement + Shadow-Masked Cross-Semantic Attention (Q=N3, KV=P2)
        # Input: [n3_avg, n3_max, p2_avg, p2_max, z_dichro_avg, p_glob_2ch, cues_6ch] = 13ch
        gate_in = 7 + self.cue_ch
        self.fuse_disentangle = nn.Sequential(
            nn.Conv2d(gate_in, 24, kernel_size=3, padding=1, padding_mode="replicate", bias=False),
            nn.GroupNorm(4, 24),
            nn.SiLU(inplace=True),
            nn.Conv2d(24, 3, kernel_size=3, padding=1, padding_mode="replicate", bias=True),
        )

        self.q_norm = LayerNorm2d(self.c_n3)
        self.kv_norm = LayerNorm2d(self.c_n3)
        self.q_proj = nn.Conv2d(self.c_n3, self.inner_dim, kernel_size=1, bias=False)
        self.q_dw = nn.Conv2d(
            self.inner_dim,
            self.inner_dim,
            kernel_size=3,
            padding=1,
            padding_mode="replicate",
            groups=self.inner_dim,
            bias=False,
        )
        self.kv_proj = nn.Conv2d(self.c_n3, self.inner_dim * 2, kernel_size=1, bias=False)
        self.kv_dw = nn.Conv2d(
            self.inner_dim * 2,
            self.inner_dim * 2,
            kernel_size=3,
            padding=1,
            padding_mode="replicate",
            groups=self.inner_dim * 2,
            bias=False,
        )
        self.logit_scale = nn.Parameter(
            torch.full((self.num_heads, 1, 1), math.log(max(10.0, math.sqrt(self.head_dim))))
        )
        self.id_logit = nn.Parameter(torch.full((self.num_heads, 1, 1), -2.0))

        # Spatial semantic-agreement gate: [per-head Q-K cosine (num_heads), P_sh, P_dark] -> 1ch
        self.align_gate = nn.Sequential(
            nn.Conv2d(
                self.num_heads + 2, 1, kernel_size=3, padding=1, padding_mode="replicate", bias=True
            ),
            nn.Sigmoid(),
        )
        self.ffn_norm = LayerNorm2d(self.inner_dim)
        self.ffn_dw = nn.Conv2d(
            self.inner_dim,
            self.inner_dim,
            kernel_size=3,
            padding=1,
            padding_mode="replicate",
            groups=self.inner_dim,
            bias=True,
        )
        self.out_proj = nn.Conv2d(self.inner_dim, self.c_n3, kernel_size=1, bias=True)

        self.n3_ortho = OrthogonalShadowProjector(self.c_n3, init_logit=-1.5, max_strength=0.65)
        self.alpha_res_logit = nn.Parameter(torch.tensor(-1.5))
        self.alpha_p2 = nn.Parameter(torch.tensor(self.alpha_init))

        self.reset_shadow_priors()

    def reset_shadow_priors(self) -> None:
        nn.init.normal_(self.p2_scrub_net[3].weight, mean=0.0, std=0.02)
        nn.init.constant_(self.p2_scrub_net[3].bias, -1.5)
        self.p2_ch_sh_logit.data.zero_()
        self.p2_ch_gl_logit.data.zero_()
        self.p2_lam_sh_logit.data.fill_(-1.5)
        self.p2_lam_gl_logit.data.fill_(-1.5)
        nn.init.normal_(self.dichro_scale.weight, mean=0.0, std=0.02)
        nn.init.zeros_(self.dichro_scale.bias)
        nn.init.normal_(self.dichro_shift.weight, mean=0.0, std=0.02)
        nn.init.zeros_(self.dichro_shift.bias)
        self.alpha_dichro_s.data.fill_(self.alpha_init)
        self.alpha_dichro_b.data.fill_(self.alpha_init)
        nn.init.normal_(self.fuse_disentangle[3].weight, mean=0.0, std=0.02)
        with torch.no_grad():
            self.fuse_disentangle[3].bias.copy_(torch.tensor([-1.5, -1.5, 0.0]))
        self.logit_scale.data.fill_(math.log(max(10.0, math.sqrt(self.head_dim))))
        self.id_logit.data.fill_(-2.0)
        nn.init.normal_(self.align_gate[0].weight, mean=0.0, std=0.02)
        nn.init.zeros_(self.align_gate[0].bias)
        nn.init.normal_(self.out_proj.weight, mean=0.0, std=0.02)
        nn.init.zeros_(self.out_proj.bias)
        self.n3_ortho.reset_shadow_priors()
        self.alpha_res_logit.data.fill_(-1.5)
        self.alpha_p2.data.fill_(self.alpha_init)

    def _dual_orthogonal_p2_scrub(
        self, p2_feat: torch.Tensor, cues_p2: torch.Tensor
    ) -> torch.Tensor:
        """Gram-Schmidt 2-subspace (cast-shadow + specular glare) orthogonal erasure at 160x160."""
        dtype = p2_feat.dtype
        p2_avg = p2_feat.mean(dim=1, keepdim=True)
        p2_max = p2_feat.amax(dim=1, keepdim=True)
        scrub_in = torch.cat((p2_avg, p2_max, cues_p2[:, 1:5]), dim=1)
        g_both = torch.sigmoid(self.p2_scrub_net(scrub_in))

        with torch.amp.autocast(device_type=p2_feat.device.type, enabled=False):
            f = p2_feat.float()
            g_sh = g_both[:, 0:1].float()
            g_gl = g_both[:, 1:2].float()

            w_sh = (cues_p2[:, 1:2].float() + 0.5 * cues_p2[:, 2:3].float()).clamp(0.0, 1.0).detach()
            w_gl = cues_p2[:, 4:5].float().clamp(0.0, 1.0).detach()

            f_det = f.detach()
            proto_sh = (f_det * w_sh).sum(dim=(2, 3), keepdim=True) / w_sh.sum(dim=(2, 3), keepdim=True).clamp(min=1e-4)
            proto_gl = (f_det * w_gl).sum(dim=(2, 3), keepdim=True) / w_gl.sum(dim=(2, 3), keepdim=True).clamp(min=1e-4)

            u_sh = F.normalize(
                proto_sh * torch.sigmoid(self.p2_ch_sh_logit.float()).view(1, -1, 1, 1),
                dim=1,
                eps=1e-6,
            )
            u_gl_raw = proto_gl * torch.sigmoid(self.p2_ch_gl_logit.float()).view(1, -1, 1, 1)
            # Gram-Schmidt orthogonalize u_gl against u_sh
            u_gl_orth = u_gl_raw - (u_gl_raw * u_sh).sum(dim=1, keepdim=True) * u_sh
            u_gl = F.normalize(u_gl_orth, dim=1, eps=1e-6)

            lam_sh = 0.65 * torch.sigmoid(self.p2_lam_sh_logit.float())
            lam_gl = 0.65 * torch.sigmoid(self.p2_lam_gl_logit.float())

            proj_sh = (f * u_sh).sum(dim=1, keepdim=True) * u_sh
            proj_gl = (f * u_gl).sum(dim=1, keepdim=True) * u_gl
            out = f - lam_sh * g_sh * proj_sh - lam_gl * g_gl * proj_gl
        return out.to(dtype=dtype)

    def forward(
        self,
        n3_feat: torch.Tensor,
        p2_feat: torch.Tensor,
        cues_q: torch.Tensor,
        p_global: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        b, _, h, w = n3_feat.shape
        dtype = n3_feat.dtype
        target_hw = (h, w)
        p2_hw = p2_feat.shape[-2:]

        cues_p2 = (
            F.interpolate(cues_q, size=p2_hw, mode="bilinear", align_corners=False)
            if cues_q.shape[-2:] != p2_hw
            else cues_q
        ).to(dtype=dtype)

        # Stage A: Dual-prototype orthogonal cast-shadow & glare erasure at 160x160
        p2_clean = self._dual_orthogonal_p2_scrub(p2_feat, cues_p2)

        # Stage B: Lossless PixelUnshuffle(2) -> 80x80 + Dichromatic material-boundary modulation
        if p2_clean.shape[-2] == h * 2 and p2_clean.shape[-1] == w * 2:
            p2_unshuf = F.pixel_unshuffle(p2_clean, 2)
        else:
            p2_resized = F.interpolate(
                p2_clean, size=(h * 2, w * 2), mode="bilinear", align_corners=False
            )
            p2_unshuf = F.pixel_unshuffle(p2_resized, 2)

        p2_80 = self.p2_down(p2_unshuf)
        z_dichro = self.dichro_enc(cues_q.to(dtype=dtype))
        if z_dichro.shape[-2:] != target_hw:
            z_dichro = F.interpolate(z_dichro, size=target_hw, mode="bilinear", align_corners=False)

        p2_mod = p2_80 * (
            1.0 + self.alpha_dichro_s.to(dtype=dtype) * torch.tanh(self.dichro_scale(z_dichro))
        ) + self.alpha_dichro_b.to(dtype=dtype) * self.dichro_shift(z_dichro)

        # Stage C: 3-way disentanglement + Shadow-Masked Cross-Semantic Attention (Q=N3, K/V=P2_mod)
        cues_80 = F.adaptive_avg_pool2d(cues_q, target_hw).to(dtype=dtype)
        if p_global is not None:
            p_glob_80 = F.interpolate(
                p_global.float(), size=target_hw, mode="bilinear", align_corners=False
            ).to(dtype=dtype)
        else:
            p_glob_80 = torch.zeros((b, 2, h, w), device=n3_feat.device, dtype=dtype)

        gate_in = torch.cat(
            (
                n3_feat.mean(dim=1, keepdim=True),
                n3_feat.amax(dim=1, keepdim=True),
                p2_mod.mean(dim=1, keepdim=True),
                p2_mod.amax(dim=1, keepdim=True),
                z_dichro.mean(dim=1, keepdim=True),
                p_glob_80,
                cues_80,
            ),
            dim=1,
        )
        dis_logits = self.fuse_disentangle(gate_in)
        with torch.amp.autocast(device_type=n3_feat.device.type, enabled=False):
            probs = F.softmax(dis_logits.float(), dim=1)
        p_sh = probs[:, 0:1].to(dtype=dtype)
        p_dk = probs[:, 1:2].to(dtype=dtype)
        w_fg = (1.0 - p_sh) * (0.65 + 0.35 * p_dk)

        q = self.q_dw(self.q_proj(self.q_norm(n3_feat)))
        k, v = self.kv_dw(self.kv_proj(self.kv_norm(p2_mod))).chunk(2, dim=1)
        k_clean = k * w_fg
        v_clean = v * w_fg

        with torch.amp.autocast(device_type=n3_feat.device.type, enabled=False):
            nh, hd = self.num_heads, self.head_dim
            q_h = q.float().view(b, nh, hd, h * w)
            k_h = k_clean.float().view(b, nh, hd, h * w)
            v_h = v_clean.float().view(b, nh, hd, h * w)

            # Spatial Q-K semantic agreement (per-head cosine at each 80x80 location)
            q_sp = F.normalize(q_h, dim=2, eps=1e-6)
            k_sp = F.normalize(k.float().view(b, nh, hd, h * w), dim=2, eps=1e-6)
            agree_map = (q_sp * k_sp).sum(dim=2).view(b, nh, h, w)

            # Mean-centered cosine transposed channel cross-attention (shadow pixels masked out)
            q_mc = F.normalize(q_h - q_h.mean(dim=-1, keepdim=True), dim=-1, eps=1e-6)
            k_mc = F.normalize(k_h - k_h.mean(dim=-1, keepdim=True), dim=-1, eps=1e-6)
            scale = self.logit_scale.float().clamp(max=math.log(50.0)).exp()
            attn = F.softmax((q_mc @ k_mc.transpose(-2, -1)) * scale, dim=-1)
            id_w = torch.sigmoid(self.id_logit.float())
            x_attn = (attn @ v_h + id_w * v_h).view(b, self.inner_dim, h, w)

        x_attn = x_attn.to(dtype=dtype)
        x_norm = self.ffn_norm(x_attn)
        g_align = self.align_gate(torch.cat((agree_map.to(dtype=dtype), p_sh, p_dk), dim=1))
        out_attn = self.out_proj(x_norm * torch.sigmoid(self.ffn_dw(x_norm))) * g_align * (1.0 - p_sh)

        n3_clean = self.n3_ortho(n3_feat, p_sh)
        res_s = (0.40 * torch.sigmoid(self.alpha_res_logit)).to(dtype=dtype)
        n3_out = n3_clean * (1.0 + res_s * p_dk) + self.alpha_p2.to(dtype=dtype) * out_attn
        return n3_out, z_dichro


# Backward-compatible alias
ShadowDisentangledP2ToN3 = ShadowOrthogonalP2Bridge


class ScaleShadowGate(nn.Module):
    """
    ShadowGuard v3 Single-Scale Orthogonal Shadow Erasure & Dark-Object Rescue Gate (BN-free).
    Predicts `[P_cast_shadow, P_dark_obj, P_neutral] = softmax(...)` guided by `P_global = [P_sh, P_dark]`
    from `L10`:
      1. Orthogonally subtracts cast-shadow feature direction via `OrthogonalShadowProjector`
         (detaching attached cast shadows from `Table / People / Chair / Car` boxes!).
      2. Boosts dark real objects (`1 + res * P_dark`) and reinforces shadow-invariant directional
         strip (`1x5 + 5x1`) contours from `Z_dichro`.
    """

    def __init__(
        self,
        feat_ch: int,
        phys_ch: int = 32,
        cue_ch: int = 6,
        strip_kernel: int = 5,
        alpha_init: float = 0.1,
    ):
        super().__init__()
        self.is_new_module = True
        self.feat_ch = int(feat_ch)
        self.phys_ch = int(phys_ch)
        self.cue_ch = int(cue_ch)
        self.alpha_init = float(alpha_init)
        pad = strip_kernel // 2
        gn = 8 if self.phys_ch % 8 == 0 else (4 if self.phys_ch % 4 == 0 else 1)

        self.dw_h = nn.Conv2d(
            self.phys_ch,
            self.phys_ch,
            kernel_size=(1, strip_kernel),
            padding=(0, pad),
            padding_mode="replicate",
            groups=self.phys_ch,
            bias=False,
        )
        self.dw_v = nn.Conv2d(
            self.phys_ch,
            self.phys_ch,
            kernel_size=(strip_kernel, 1),
            padding=(pad, 0),
            padding_mode="replicate",
            groups=self.phys_ch,
            bias=False,
        )
        self.inv_mix = nn.Sequential(
            nn.Conv2d(self.phys_ch, self.phys_ch, kernel_size=1, bias=False),
            nn.GroupNorm(gn, self.phys_ch),
            nn.SiLU(inplace=True),
        )
        self.proj_inv = nn.Conv2d(self.phys_ch, self.feat_ch, kernel_size=1, bias=True)

        # Input: [feat_mean, feat_max, phys_mean, p_global_2ch, cues_6ch] = 11 channels
        gate_in = 5 + self.cue_ch
        self.shadow_gate = nn.Sequential(
            nn.Conv2d(gate_in, 16, kernel_size=3, padding=1, padding_mode="replicate", bias=False),
            nn.GroupNorm(4, 16),
            nn.SiLU(inplace=True),
            nn.Conv2d(16, 3, kernel_size=3, padding=1, padding_mode="replicate", bias=True),
        )
        self.ortho_proj = OrthogonalShadowProjector(self.feat_ch, init_logit=-1.5, max_strength=0.65)
        self.alpha_res_logit = nn.Parameter(torch.tensor(-1.5))
        self.alpha_inv = nn.Parameter(torch.tensor(self.alpha_init * 0.5))
        self.reset_shadow_priors()

    def reset_shadow_priors(self) -> None:
        nn.init.normal_(self.proj_inv.weight, mean=0.0, std=0.02)
        nn.init.zeros_(self.proj_inv.bias)
        nn.init.normal_(self.shadow_gate[3].weight, mean=0.0, std=0.02)
        with torch.no_grad():
            self.shadow_gate[3].bias.copy_(torch.tensor([-1.5, -1.5, 0.0]))
        self.ortho_proj.reset_shadow_priors()
        self.alpha_res_logit.data.fill_(-1.5)
        self.alpha_inv.data.fill_(self.alpha_init * 0.5)

    def forward(
        self,
        feat: torch.Tensor,
        phys_s: torch.Tensor,
        cues_s: torch.Tensor,
        p_global: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        target_hw = feat.shape[-2:]
        dtype = feat.dtype

        if phys_s.shape[-2:] != target_hw:
            phys_s = F.interpolate(phys_s, size=target_hw, mode="bilinear", align_corners=False)
        if cues_s.shape[-2:] != target_hw:
            cues_s = F.adaptive_avg_pool2d(cues_s, target_hw)
        if p_global is not None:
            p_glob = (
                F.interpolate(p_global.float(), size=target_hw, mode="bilinear", align_corners=False)
                if p_global.shape[-2:] != target_hw
                else p_global.float()
            )
        else:
            p_glob = torch.zeros(
                (feat.shape[0], 2, target_hw[0], target_hw[1]),
                device=feat.device,
                dtype=torch.float32,
            )

        phys_s = phys_s.to(dtype=dtype)
        p_ax = self.inv_mix(self.dw_h(phys_s) + self.dw_v(phys_s))

        f_avg = feat.mean(dim=1, keepdim=True)
        f_max = feat.amax(dim=1, keepdim=True)
        p_avg = p_ax.mean(dim=1, keepdim=True)
        gate_in = torch.cat(
            (f_avg, f_max, p_avg, p_glob.to(dtype=dtype), cues_s.to(dtype=dtype)), dim=1
        )
        dis_logits = self.shadow_gate(gate_in)
        with torch.amp.autocast(device_type=feat.device.type, enabled=False):
            probs = F.softmax(dis_logits.float(), dim=1)
        p_sh = probs[:, 0:1].to(dtype=dtype)
        p_dk = probs[:, 1:2].to(dtype=dtype)

        feat_clean = self.ortho_proj(feat, p_sh)
        res_s = (0.40 * torch.sigmoid(self.alpha_res_logit)).to(dtype=dtype)
        a_inv = self.alpha_inv.to(dtype=dtype)
        return feat_clean * (1.0 + res_s * p_dk) + a_inv * (1.0 - p_sh) * self.proj_inv(p_ax)


class ShadowGatedNeck(nn.Module):
    """
    ShadowGuard v3 Pillar 4: Multi-Scale Orthogonal Shadow-Disentangled PAN Adapter (~36K params).
    Reuses `Z_dichro (32ch)` from `ShadowOrthogonalP2Bridge` when `has_p2_dichro=True` (zero wasted
    or unused parameters in DDP), and applies scale-specific `OrthogonalShadowProjector` + dark-object
    rescue across `N4 (40x40)` and `N5 (20x20)` (plus `N3` if `include_n3=True`).
    """

    def __init__(
        self,
        neck_channels: Tuple[int, int, int] = (128, 256, 512),
        cue_ch: int = 6,
        phys_ch: int = 32,
        alpha_init: float = 0.1,
        include_n3: bool = False,
        has_p2_dichro: bool = False,
    ):
        super().__init__()
        self.is_new_module = True
        self.cue_ch = int(cue_ch)
        self.phys_ch = int(phys_ch)
        self.include_n3 = bool(include_n3)
        self.has_p2_dichro = bool(has_p2_dichro)
        gn = 8 if self.phys_ch % 8 == 0 else (4 if self.phys_ch % 4 == 0 else 1)

        # Only allocate `enc_n3` if `ShadowOrthogonalP2Bridge` is disabled (avoids unused DDP params)
        self.enc_n3: Optional[nn.Module] = (
            None
            if self.has_p2_dichro
            else nn.Sequential(
                nn.Conv2d(
                    self.cue_ch,
                    self.phys_ch,
                    kernel_size=3,
                    stride=2,
                    padding=1,
                    padding_mode="replicate",
                    bias=False,
                ),
                nn.GroupNorm(gn, self.phys_ch),
                nn.SiLU(inplace=True),
            )
        )
        self.down_n4 = nn.Sequential(
            nn.Conv2d(
                self.phys_ch,
                self.phys_ch,
                kernel_size=3,
                stride=2,
                padding=1,
                padding_mode="replicate",
                groups=self.phys_ch,
                bias=False,
            ),
            nn.Conv2d(self.phys_ch, self.phys_ch, kernel_size=1, bias=False),
            nn.GroupNorm(gn, self.phys_ch),
            nn.SiLU(inplace=True),
        )
        self.down_n5 = nn.Sequential(
            nn.Conv2d(
                self.phys_ch,
                self.phys_ch,
                kernel_size=3,
                stride=2,
                padding=1,
                padding_mode="replicate",
                groups=self.phys_ch,
                bias=False,
            ),
            nn.Conv2d(self.phys_ch, self.phys_ch, kernel_size=1, bias=False),
            nn.GroupNorm(gn, self.phys_ch),
            nn.SiLU(inplace=True),
        )

        self.gate_n3: Optional[ScaleShadowGate] = (
            ScaleShadowGate(
                feat_ch=neck_channels[0], phys_ch=self.phys_ch, cue_ch=self.cue_ch, alpha_init=alpha_init
            )
            if self.include_n3
            else None
        )
        self.gate_n4 = ScaleShadowGate(
            feat_ch=neck_channels[1], phys_ch=self.phys_ch, cue_ch=self.cue_ch, alpha_init=alpha_init
        )
        self.gate_n5 = ScaleShadowGate(
            feat_ch=neck_channels[2], phys_ch=self.phys_ch, cue_ch=self.cue_ch, alpha_init=alpha_init
        )

    def reset_shadow_priors(self) -> None:
        if self.gate_n3 is not None:
            self.gate_n3.reset_shadow_priors()
        self.gate_n4.reset_shadow_priors()
        self.gate_n5.reset_shadow_priors()

    def build_pyramid(
        self,
        cues_q: torch.Tensor,
        dtype: torch.dtype,
        z_dichro: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        if z_dichro is not None:
            p80 = z_dichro.to(dtype=dtype)
        elif self.enc_n3 is not None:
            p80 = self.enc_n3(cues_q.to(dtype=dtype))
        else:
            p80 = F.avg_pool2d(cues_q.to(dtype=dtype), kernel_size=2, stride=2)
        p40 = self.down_n4(p80)
        p20 = self.down_n5(p40)
        return p80, p40, p20

    def forward_scale(
        self,
        scale_idx: int,
        feat: torch.Tensor,
        phys_s: torch.Tensor,
        cues_q: torch.Tensor,
        p_global: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        gates = (self.gate_n3, self.gate_n4, self.gate_n5)
        g = gates[scale_idx]
        if g is None:
            return feat
        return g(feat, phys_s, cues_q, p_global=p_global)


class ShadowStemBNAligner:
    """
    Stage-1 Frozen-BN Self-Alignment Helper for `HomomorphicShadowNormalizer`.
    Aligns early-backbone (`L0..L2`) pre-BN feature statistics (mean & std on valid pixels)
    to COCO pretrained `running_mean / running_var` ONLY while backbone is frozen (`Ep 1-20`),
    eliminating the Stage-2 Epoch-21 unfreeze BN shock with zero inference cost.
    Must be instantiated AFTER `ModelEMA` so EMA copies never inherit forward hooks.
    """

    def __init__(self, model: nn.Module, num_layers: int = 3):
        raw_net = model.module if hasattr(model, "module") else model
        self._stem = getattr(raw_net, "shadow_stem", None)
        layers: List[nn.Module] = []
        if hasattr(raw_net, "model") and isinstance(raw_net.model, nn.Sequential):
            layers = list(raw_net.model[: max(1, int(num_layers))])
        elif hasattr(raw_net, "backbone"):
            bb = raw_net.backbone
            for attr in ("stem", "stage1", "stage2", "stage3", "stage4"):
                if hasattr(bb, attr) and len(layers) < max(1, int(num_layers)):
                    layers.append(getattr(bb, attr))

        self.active: bool = False
        self._layer_losses: List[torch.Tensor] = []
        self._handles: List[Any] = []
        seen_ids = set()
        for layer in layers:
            for mod in layer.modules():
                if (
                    isinstance(mod, nn.modules.batchnorm._BatchNorm)
                    and id(mod) not in seen_ids
                    and getattr(mod, "running_mean", None) is not None
                    and getattr(mod, "running_var", None) is not None
                ):
                    seen_ids.add(id(mod))
                    self._handles.append(mod.register_forward_pre_hook(self._make_hook()))
        self.num_hooks: int = len(self._handles)

    def _make_hook(self):
        def _hook(mod: nn.modules.batchnorm._BatchNorm, inputs: Tuple[torch.Tensor, ...]):
            if not self.active or mod.training or not inputs:
                return
            z = inputs[0].float()
            valid_mask = getattr(self._stem, "last_valid_mask", None) if self._stem is not None else None
            if valid_mask is not None and valid_mask.shape[0] == z.shape[0]:
                m_z = (
                    F.adaptive_avg_pool2d(
                        valid_mask.to(device=z.device, dtype=torch.float32), z.shape[-2:]
                    )
                    > 0.5
                ).float()
                cnt = m_z.sum()
                if cnt >= 1.0:
                    cur_mean = (z * m_z).sum(dim=(0, 2, 3)) / cnt
                    cur_var = (
                        ((z - cur_mean.view(1, -1, 1, 1)) * m_z).pow(2).sum(dim=(0, 2, 3)) / cnt
                    )
                else:
                    cur_mean = z.mean(dim=(0, 2, 3))
                    cur_var = z.var(dim=(0, 2, 3), unbiased=False)
            else:
                cur_mean = z.mean(dim=(0, 2, 3))
                cur_var = z.var(dim=(0, 2, 3), unbiased=False)

            cur_std = torch.sqrt(cur_var.clamp(min=0.0) + float(mod.eps))
            tgt_mean = mod.running_mean.detach().float()
            tgt_std = torch.sqrt(mod.running_var.detach().float().clamp(min=0.0) + float(mod.eps))
            self._layer_losses.append(F.mse_loss(cur_mean, tgt_mean) + F.mse_loss(cur_std, tgt_std))

        return _hook

    def set_active(self, active: bool) -> None:
        self.active = bool(active)
        if not self.active:
            self._layer_losses.clear()

    def pop_loss(self, device: torch.device) -> torch.Tensor:
        if not self._layer_losses:
            return torch.zeros((), device=device, dtype=torch.float32)
        loss = torch.stack(self._layer_losses).mean()
        self._layer_losses.clear()
        return loss

    def remove(self) -> None:
        for h in self._handles:
            h.remove()
        self._handles.clear()
        self._layer_losses.clear()


__all__ = [
    "LayerNorm2d",
    "OrthogonalShadowProjector",
    "DichromaticShadowCueExtractor",
    "HomomorphicShadowNormalizer",
    "ShadowSofteningStem",
    "ShadowSuppressC2PSA",
    "ShadowOrthogonalP2Bridge",
    "ShadowDisentangledP2ToN3",
    "ScaleShadowGate",
    "ShadowGatedNeck",
    "ShadowStemBNAligner",
]
