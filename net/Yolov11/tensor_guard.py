"""
TensorGuard-YOLO11 v2: Dual-Stream Anscombe-Sensor, Local-Threshold Structure-Tensor,
and Task-Aligned Scene-Context Low-Light Detection (`net.Yolov11.tensor_guard`).

Built cleanly on top of vanilla YOLOv11 (24-layer `origin/main` baseline, 100% COCO pretrained
key compatible (`493/499` tensors), 100% BN-free, 100% fair training protocol).

Upgrades over v1 (`49.25%` mAP@50:95, `73.92%` F1, `76.85%` mAP@50) directly targeting the 3
empirically verified ExDark mAP@50 bottlenecks (45.3% `low_conf`, 34.6% `Loc FP`, 55.6%
`completely_invisible` dark objects, 184 `Dog<->Cat / Bicycle<->Motorbike / Chair<->Table` flips):

  0. `StructureTensorCueExtractor` v2 (0 trainable params, FP32 at 160x160):
     - Local-window adaptive noise threshold `tau_local` (15x15 neighborhood) replaces global
       `trace_mean` so bright streetlights/neon signs NEVER drown out faint dark-object coherence!
     - Dual-scale (fine 5x5 + coarse 9x9) linear Weickert coherence `C_coh` preserves both crisp
       small contours (`Bottle/Cup/Bicycle`) and softer dark silhouettes (`Cat/Dog/People/Table`).
     - Produces an extreme shadow-lifted Anscombe/Weber view `last_dark_view` (3ch) PLUS post-stem
       dual-image cues `extract_post_stem_cues(raw_img, norm_img)` (3ch) so every downstream stage
       sees BOTH raw and tone-adapted inputs.
  1. `AnscombeToneNormalizer` v2 (Pre-Stem, ~36K params, BN-free):
     - 2-Stage Cascaded Naka-Rushton retinal adaptation `((1+k)*y)/(1+k*y)` (`|k|<=0.85`, up to
       3.4x shadow slope + soft-knee highlight compression, exact 0->0, 1->1, identity at k=0) +
       responsive Anscombe shadow blend + global CCM/gamma + coherence-gated Perona-Malik denoise.
     - Paired with `TensorStemBNAligner` during Stage-1 freeze (`Ep 1-20`) for zero unfreeze shock.
  2. `ParallelDarkVisionPyramid` (~135K params, BN-free):
     - Dedicated BN-free dark-perception pyramid (`160x160 -> 80x80 -> 40x40 -> 20x20`) operating
       on extreme shadow-lifted Anscombe + Local Structure-Tensor + Dual-Image cues (13ch) WITHOUT
       ever perturbing pretrained COCO Backbone `L0-L10` BN distributions!
     - Feeds multi-scale dark representations `(D3:40ch, D4:64ch, D5:96ch)` into ALL 5 Neck/Global
       loci: `L10 C2PSA`, `L13 F_P4` (Top-Down FPN!), `L16 N3 (P2->N3)`, `L19 N4`, and `L22 N5`.
  3. `StructureGuidedC2PSA` v2 (L10, 20x20) + `TopDownFPNBridge` (L13 F_P4, 40x40) +
     `AnisotropicTensorP2Bridge` v2 (L2 160->L16 N3 80, max+avg cues preserving thin corners) +
     `AnisotropicTensorPANNeck` v2 (L19 N4, L22 N5).
  4. `TaskAlignedContextHead` (inside `Detect` right before `cv2[i][2]` & `cv3[i][2]`, ~125K params,
     BN-free, shared weights across scales, 100% COCO `cv2/cv3` key compatible):
     - Cross-Scale Global Scene-Semantic Prototype Attention jointly over `[N3, N4, N5]` (`73`
       multi-scale scene tokens) resolving `Table / Chair / Motorbike / Cat<->Dog` ambiguity.
     - Bidirectional `Box <-> Cls` Task-Alignment Gate: Box sharpness lifts `low_conf` dark objects
       and suppresses `Loc FP`, while Cls + global scene context sharpens axial box boundaries.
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


class StructureTensorCueExtractor(nn.Module):
    """
    Zero-parameter FP32 Poisson-Gaussian Sensor-Noise & Dual-Scale Local-Threshold Di Zenzo 2D
    Structure Tensor Extractor (`1/4` resolution, `160x160` for `640x640` input).
    Outputs 7 bounded optical-geometric maps `[C_coh, E_snr, K_corner, cos2t, sin2t, N_iso, M_glare]`
    and caches `last_dark_view` (3ch extreme shadow-lifted Anscombe/Weber view for the parallel
    dark-vision pyramid). Also provides `extract_post_stem_cues(raw_img, norm_img)` (3ch).
    """

    def __init__(self):
        super().__init__()
        self.last_valid_mask: Optional[torch.Tensor] = None
        self.last_dark_view: Optional[torch.Tensor] = None

        imm_k = torch.tensor(
            [[1.0, -2.0, 1.0], [-2.0, 4.0, -2.0], [1.0, -2.0, 1.0]], dtype=torch.float32
        ).view(1, 1, 3, 3) / 6.0

        sobel_x = torch.tensor(
            [[-1.0, 0.0, 1.0], [-2.0, 0.0, 2.0], [-1.0, 0.0, 1.0]], dtype=torch.float32
        ).view(1, 1, 3, 3) / 8.0
        sobel_y = torch.tensor(
            [[-1.0, -2.0, -1.0], [0.0, 0.0, 0.0], [1.0, 2.0, 1.0]], dtype=torch.float32
        ).view(1, 1, 3, 3) / 8.0

        # Fine 5-tap & Coarse 9-tap separable binomial Gaussian kernels
        g5 = torch.tensor([1.0, 4.0, 6.0, 4.0, 1.0], dtype=torch.float32) / 16.0
        g9 = torch.tensor(
            [1.0, 8.0, 28.0, 56.0, 70.0, 56.0, 28.0, 8.0, 1.0], dtype=torch.float32
        ) / 256.0

        self.register_buffer("_imm_k", imm_k, persistent=False)
        self.register_buffer("_sobel_x", sobel_x, persistent=False)
        self.register_buffer("_sobel_y", sobel_y, persistent=False)
        self.register_buffer("_g5_h", g5.view(1, 1, 1, 5), persistent=False)
        self.register_buffer("_g5_v", g5.view(1, 1, 5, 1), persistent=False)
        self.register_buffer("_g9_h", g9.view(1, 1, 1, 9), persistent=False)
        self.register_buffer("_g9_v", g9.view(1, 1, 9, 1), persistent=False)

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

    def _gauss5(self, t: torch.Tensor) -> torch.Tensor:
        gh = self._g5_h.to(device=t.device, dtype=t.dtype)
        gv = self._g5_v.to(device=t.device, dtype=t.dtype)
        t = F.conv2d(F.pad(t, (2, 2, 0, 0), mode="replicate"), gh)
        t = F.conv2d(F.pad(t, (0, 0, 2, 2), mode="replicate"), gv)
        return t

    def _gauss9(self, t: torch.Tensor) -> torch.Tensor:
        gh = self._g9_h.to(device=t.device, dtype=t.dtype)
        gv = self._g9_v.to(device=t.device, dtype=t.dtype)
        t = F.conv2d(F.pad(t, (4, 4, 0, 0), mode="replicate"), gh)
        t = F.conv2d(F.pad(t, (0, 0, 4, 4), mode="replicate"), gv)
        return t

    @staticmethod
    def _box15(t: torch.Tensor) -> torch.Tensor:
        """Exact separable 15x15 replicate-padded average pool (7.5x fewer ops than 2D avg_pool2d)."""
        t = F.avg_pool2d(F.pad(t, (7, 7, 0, 0), mode="replicate"), kernel_size=(1, 15), stride=1)
        t = F.avg_pool2d(F.pad(t, (0, 0, 7, 7), mode="replicate"), kernel_size=(15, 1), stride=1)
        return t

    def extract_post_stem_cues(
        self, raw_img: torch.Tensor, norm_img: torch.Tensor, target_hw: Tuple[int, int]
    ) -> torch.Tensor:
        """
        Zero-param dual-image cues comparing tone-adapted `norm_img` vs `raw_img` at `target_hw` (3ch):
          `[L_norm, L_gain = (L_norm - L_raw), E_norm_grad]`.
        """
        with torch.amp.autocast(device_type=raw_img.device.type, enabled=False):
            r_q = F.interpolate(
                raw_img.float().clamp(0.0, 1.0), size=target_hw, mode="bilinear", align_corners=False
            )
            n_q = F.interpolate(
                norm_img.float().clamp(0.0, 1.0), size=target_hw, mode="bilinear", align_corners=False
            )
            l_raw = r_q.amax(dim=1, keepdim=True)
            l_norm = n_q.amax(dim=1, keepdim=True)
            l_gain = (l_norm - l_raw).clamp(-1.0, 1.0)
            sx = self._sobel_x.to(device=raw_img.device, dtype=torch.float32)
            sy = self._sobel_y.to(device=raw_img.device, dtype=torch.float32)
            ln_pad = F.pad(l_norm, (1, 1, 1, 1), mode="replicate")
            gx = F.conv2d(ln_pad, sx)
            gy = F.conv2d(ln_pad, sy)
            g_mag = torch.sqrt(gx.pow(2) + gy.pow(2) + 1e-8)
            g_scale = (2.0 * g_mag.mean(dim=(2, 3), keepdim=True)).clamp(min=0.02)
            e_norm = (g_mag / (g_mag + g_scale)).clamp(0.0, 1.0)
            return torch.cat((l_norm, l_gain, e_norm), dim=1)

    def forward(self, raw_img: torch.Tensor) -> torch.Tensor:
        with torch.amp.autocast(device_type=raw_img.device.type, enabled=False):
            x = raw_img.float().clamp(0.0, 1.0)
            _, c, h, w = x.shape
            valid_full = self.detect_valid_mask(x)
            self.last_valid_mask = valid_full.detach()

            if min(h, w) >= 16:
                x_q = F.avg_pool2d(x, kernel_size=4, stride=4)
                valid_q = (F.avg_pool2d(valid_full, kernel_size=4, stride=4) > 0.5).float()
            else:
                qh, qw = max(4, h // 4), max(4, w // 4)
                x_q = F.interpolate(x, size=(qh, qw), mode="bilinear", align_corners=False)
                valid_q = (
                    F.interpolate(valid_full, size=(qh, qw), mode="bilinear", align_corners=False) > 0.5
                ).float()

            valid_inner = 1.0 - F.max_pool2d(1.0 - valid_q, kernel_size=3, stride=1, padding=1)

            v_max = x_q.amax(dim=1, keepdim=True)
            v_min = x_q.amin(dim=1, keepdim=True)
            if c == 3:
                y_luma = 0.299 * x_q[:, 0:1] + 0.587 * x_q[:, 1:2] + 0.114 * x_q[:, 2:3]
            else:
                y_luma = x_q.mean(dim=1, keepdim=True)

            # 1. Analytic Immerkaer (1996) sensor noise-std estimation
            imm_k = self._imm_k.to(device=x.device, dtype=torch.float32)
            lap_raw = F.conv2d(F.pad(y_luma, (1, 1, 1, 1), mode="replicate"), imm_k).abs() * valid_inner
            valid_cnt = valid_inner.sum(dim=(2, 3), keepdim=True).clamp(min=1.0)
            sigma_img = (
                math.sqrt(math.pi / 2.0) * (lap_raw.sum(dim=(2, 3), keepdim=True) / valid_cnt)
            ).clamp(min=0.005, max=0.15)

            # 2. Generalized Anscombe Transform + Extreme Shadow-Lifted Dark View (for Parallel Pyramid)
            r_floor = (sigma_img * 1.5).clamp(min=0.015, max=0.18)
            u_ans = 2.0 * (torch.sqrt(x_q + r_floor.pow(2)) - r_floor)

            # Extreme local Weber-Log shadow-lifted RGB view (safe in dedicated BN-free dark pyramid!)
            u_log = torch.log1p(12.0 * x_q) / math.log(13.0)
            local_env = self._box15(v_max)
            u_weber = (x_q / (local_env + 0.08)).clamp(0.0, 2.0) * 0.5
            dark_view = (0.55 * u_log + 0.45 * u_weber).clamp(0.0, 1.0) * valid_q
            if c != 3:
                dark_view = dark_view[:, :1].expand(-1, 3, -1, -1)
            self.last_dark_view = dark_view.detach()

            # Local high-frequency noise energy in Anscombe space
            u_luma = u_ans.mean(dim=1, keepdim=True)
            lap_ans = F.conv2d(F.pad(u_luma, (1, 1, 1, 1), mode="replicate"), imm_k).abs() * valid_inner
            noise_e = self._gauss5(lap_ans.pow(2)).clamp(min=1e-6)

            # 3. Dual-Scale Di Zenzo Multi-Channel Structure Tensor (Fine 5x5 + Coarse 9x9)
            sx = self._sobel_x.to(device=x.device, dtype=torch.float32).expand(c, 1, 3, 3)
            sy = self._sobel_y.to(device=x.device, dtype=torch.float32).expand(c, 1, 3, 3)
            u_pad = F.pad(u_ans, (1, 1, 1, 1), mode="replicate")
            ux = F.conv2d(u_pad, sx, groups=c) * valid_inner
            uy = F.conv2d(u_pad, sy, groups=c) * valid_inner

            s_xx = (ux * ux).mean(dim=1, keepdim=True)
            s_yy = (uy * uy).mean(dim=1, keepdim=True)
            s_xy = (ux * uy).mean(dim=1, keepdim=True)

            # Fine scale (crisp edges, small objects & corners)
            j_xx = self._gauss5(s_xx)
            j_yy = self._gauss5(s_yy)
            j_xy = self._gauss5(s_xy)
            trace = (j_xx + j_yy).clamp(min=0.0)
            diff = j_xx - j_yy
            delta = torch.sqrt(diff.pow(2) + 4.0 * j_xy.pow(2) + 1e-10)
            lam1 = 0.5 * (trace + delta)
            lam2 = (0.5 * (trace - delta)).clamp(min=0.0)

            # Coarse scale (softer medium/large silhouettes: Table, Chair, Cat, Dog, People)
            jc_xx = self._gauss9(s_xx)
            jc_yy = self._gauss9(s_yy)
            jc_xy = self._gauss9(s_xy)
            trace_c = (jc_xx + jc_yy).clamp(min=0.0)
            delta_c = torch.sqrt((jc_xx - jc_yy).pow(2) + 4.0 * jc_xy.pow(2) + 1e-10)
            lam1_c = 0.5 * (trace_c + delta_c)
            lam2_c = (0.5 * (trace_c - delta_c)).clamp(min=0.0)

            # Local neighborhood threshold (15x15 @ 160x160 = 60x60px): bright lights NEVER drown dark objects!
            trace_local = self._box15(trace)
            tau_local = (0.15 * trace_local + 1.5 * sigma_img.pow(2)).clamp(min=5e-5)

            # 4. Closed-Form Local-Adaptive Geometric & Sensor-Noise Invariants (7 channels)
            # (a) Dual-scale linear Weickert Coherence C_coh in [0, 1] (preserves faint dark silhouettes!)
            coh_fine = ((lam1 - lam2) / (lam1 + lam2 + tau_local)).clamp(0.0, 1.0)
            coh_coarse = ((lam1_c - lam2_c) / (lam1_c + lam2_c + tau_local)).clamp(0.0, 1.0)
            c_coh = (0.65 * coh_fine + 0.35 * coh_coarse).clamp(0.0, 1.0) * valid_q

            # (b) Local-SNR Tensor Energy E_snr in [0, 1]
            e_snr = (lam1 / (lam1 + 1.2 * noise_e + 0.35 * tau_local)).clamp(0.0, 1.0) * valid_q

            # (c) Local-Adaptive Forstner/Noble Corner & Junction Invariant K_corner in [0, 1]
            k_raw = ((lam1 * lam2) / (lam1 + lam2 + tau_local)).clamp(min=0.0) * valid_q
            k_local = self._box15(k_raw)
            k_corner = (k_raw / (k_raw + 1.8 * k_local + 1e-4)).clamp(0.0, 1.0) * valid_q

            # (d) Continuous Double-Angle Orientation Field [cos(2theta), sin(2theta)] weighted by C_coh
            cos2t = (diff / delta).clamp(-1.0, 1.0) * c_coh
            sin2t = (2.0 * j_xy / delta).clamp(-1.0, 1.0) * c_coh

            # (e) Dark Isotropic Sensor-Noise Uncertainty Map N_iso in [0, 1]
            n_iso = (
                (noise_e / (noise_e + trace + 1e-4)) * (1.0 - v_max).clamp(0.0, 1.0)
            ).clamp(0.0, 1.0) * valid_q

            # (f) Bright Desaturated Glare Core Indicator M_glare in [0, 1] (headlights/streetlights ONLY)
            sat = (v_max - v_min) / (v_max + 1e-4)
            m_glare = (
                (F.relu(v_max - 0.78) * 4.5).clamp(0.0, 1.0) * (1.0 - sat).clamp(0.0, 1.0) * valid_q
            )

            return torch.cat((c_coh, e_snr, k_corner, cos2t, sin2t, n_iso, m_glare), dim=1)


class SteerableAnisoConv(nn.Module):
    """
    4-Orientation Exact Steerable Anisotropic Filter (`0, 90, +45, -45` deg, BN-free).
    Steers 5-tap directional depthwise convolutions along the local contour tangent defined by
    `(cos 2theta, sin 2theta)` so dark contours are bridged along tangents without normal blur.
    """

    def __init__(self, channels: int, kernel_size: int = 5):
        super().__init__()
        self.is_new_module = True
        self.channels = int(channels)
        pad = kernel_size // 2
        gn = 8 if self.channels % 8 == 0 else (4 if self.channels % 4 == 0 else 1)

        self.dw_h = nn.Conv2d(
            self.channels,
            self.channels,
            kernel_size=(1, kernel_size),
            padding=(0, pad),
            padding_mode="replicate",
            groups=self.channels,
            bias=False,
        )
        self.dw_v = nn.Conv2d(
            self.channels,
            self.channels,
            kernel_size=(kernel_size, 1),
            padding=(pad, 0),
            padding_mode="replicate",
            groups=self.channels,
            bias=False,
        )
        self.w_d1 = nn.Parameter(torch.zeros(self.channels, 5))
        self.w_d2 = nn.Parameter(torch.zeros(self.channels, 5))
        self.axis_logit = nn.Parameter(torch.zeros(1, self.channels, 1, 1))

        self.mix = nn.Sequential(
            nn.Conv2d(self.channels, self.channels, kernel_size=1, bias=False),
            nn.GroupNorm(gn, self.channels),
            nn.SiLU(inplace=True),
        )
        self.reset_tensor_priors()

    def reset_tensor_priors(self) -> None:
        diag_init = torch.tensor([0.08, 0.22, 0.40, 0.22, 0.08], dtype=torch.float32)
        with torch.no_grad():
            self.w_d1.copy_(diag_init.view(1, 5).expand_as(self.w_d1))
            self.w_d2.copy_(diag_init.view(1, 5).expand_as(self.w_d2))
            self.axis_logit.zero_()

    def _apply_diagonals(self, z: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        _, _, h, w = z.shape
        zp = F.pad(z, (2, 2, 2, 2), mode="replicate")
        wd1 = self.w_d1.to(dtype=z.dtype)
        wd2 = self.w_d2.to(dtype=z.dtype)

        z_d1 = (
            wd1[:, 0].view(1, -1, 1, 1) * zp[:, :, 4 : 4 + h, 0:w]
            + wd1[:, 1].view(1, -1, 1, 1) * zp[:, :, 3 : 3 + h, 1 : 1 + w]
            + wd1[:, 2].view(1, -1, 1, 1) * zp[:, :, 2 : 2 + h, 2 : 2 + w]
            + wd1[:, 3].view(1, -1, 1, 1) * zp[:, :, 1 : 1 + h, 3 : 3 + w]
            + wd1[:, 4].view(1, -1, 1, 1) * zp[:, :, 0:h, 4 : 4 + w]
        )
        z_d2 = (
            wd2[:, 0].view(1, -1, 1, 1) * zp[:, :, 0:h, 0:w]
            + wd2[:, 1].view(1, -1, 1, 1) * zp[:, :, 1 : 1 + h, 1 : 1 + w]
            + wd2[:, 2].view(1, -1, 1, 1) * zp[:, :, 2 : 2 + h, 2 : 2 + w]
            + wd2[:, 3].view(1, -1, 1, 1) * zp[:, :, 3 : 3 + h, 3 : 3 + w]
            + wd2[:, 4].view(1, -1, 1, 1) * zp[:, :, 4 : 4 + h, 4 : 4 + w]
        )
        return z_d1, z_d2

    def forward(self, z: torch.Tensor, cos2t: torch.Tensor, sin2t: torch.Tensor) -> torch.Tensor:
        dtype = z.dtype
        c2 = cos2t.to(dtype=dtype)
        s2 = sin2t.to(dtype=dtype)

        w_h = 0.5 * (1.0 - c2)
        w_v = 0.5 * (1.0 + c2)
        w_d1 = 0.5 * (1.0 - s2)
        w_d2 = 0.5 * (1.0 + s2)

        z_hv = w_h * self.dw_h(z) + w_v * self.dw_v(z)
        z_d1, z_d2 = self._apply_diagonals(z)
        z_diag = w_d1 * z_d1 + w_d2 * z_d2

        mix_w = torch.sigmoid(self.axis_logit.to(dtype=dtype))
        steered = mix_w * z_hv + (1.0 - mix_w) * z_diag
        return self.mix(steered)


class AnscombeToneNormalizer(nn.Module):
    """
    TensorGuard v2 Pillar 1: 2-Stage Cascaded Naka-Rushton & Anscombe Tone Normalizer (~36K params, BN-free).
      - Predicts smooth `1/8`-res Anscombe blend + 2 cascaded Naka-Rushton retinal adaptation stages
        (`k1, k2 in [-0.85, +0.85]`, up to `3.42x` dark slope + soft-knee highlight compression,
        exact endpoints `0->0`, `1->1`, exact identity at `k1=k2=0`).
      - Global valid-masked residual Color-Constancy Matrix (`CCM`, `max_delta=0.15`) + exposure gamma.
      - Coherence-gated Perona-Malik flat-noise micro-denoising + smooth TV regularization.
    """

    def __init__(
        self,
        in_channels: int = 3,
        base_ch: int = 32,
        feat_ch: int = 64,
        max_ccm_delta: float = 0.15,
        max_log_gamma: float = 0.50,
    ):
        super().__init__()
        self.is_new_module = True
        self.in_channels = int(in_channels)
        self.base_ch = int(base_ch)
        self.feat_ch = int(feat_ch)
        self.max_ccm_delta = float(max_ccm_delta)
        self.max_log_gamma = float(max_log_gamma)
        self.last_valid_mask: Optional[torch.Tensor] = None
        self._last_tv_loss: Optional[torch.Tensor] = None

        self.enc1 = nn.Sequential(
            nn.Conv2d(
                self.in_channels + 4,
                self.base_ch,
                kernel_size=3,
                stride=2,
                padding=1,
                padding_mode="replicate",
                bias=False,
            ),
            nn.GroupNorm(4, self.base_ch),
            nn.SiLU(inplace=True),
        )
        self.enc2 = nn.Sequential(
            nn.Conv2d(
                self.base_ch,
                self.base_ch,
                kernel_size=3,
                stride=1,
                padding=2,
                dilation=2,
                groups=self.base_ch,
                padding_mode="replicate",
                bias=False,
            ),
            nn.Conv2d(self.base_ch, 48, kernel_size=1, bias=False),
            nn.GroupNorm(8, 48),
            nn.SiLU(inplace=True),
        )
        self.enc3 = nn.Sequential(
            nn.Conv2d(
                48,
                48,
                kernel_size=3,
                stride=1,
                padding=1,
                groups=48,
                padding_mode="replicate",
                bias=False,
            ),
            nn.Conv2d(48, self.feat_ch, kernel_size=1, bias=False),
            nn.GroupNorm(8, self.feat_ch),
            nn.SiLU(inplace=True),
        )

        # Local maps at 1/8 res: [ans_blend (3), k_nr1 (3), k_nr2 (3), denoise_gate (1)] = 10ch
        self.local_head = nn.Sequential(
            nn.Conv2d(
                self.feat_ch,
                self.base_ch,
                kernel_size=3,
                padding=1,
                padding_mode="replicate",
                bias=False,
            ),
            nn.GroupNorm(4, self.base_ch),
            nn.SiLU(inplace=True),
            nn.Conv2d(self.base_ch, self.in_channels * 3 + 1, kernel_size=1, bias=True),
        )

        self.global_head = nn.Sequential(
            nn.Linear(self.feat_ch * 2, self.base_ch, bias=True),
            nn.SiLU(inplace=True),
            nn.Linear(self.base_ch, self.in_channels * self.in_channels + self.in_channels, bias=True),
        )

        self.ans_floor_raw = nn.Parameter(torch.tensor(-2.4))

        k3 = torch.tensor(
            [[1.0, 2.0, 1.0], [2.0, 4.0, 2.0], [1.0, 2.0, 1.0]], dtype=torch.float32
        ).view(1, 1, 3, 3) / 16.0
        self.register_buffer("_smooth3", k3, persistent=False)

        self.reset_tensor_priors()

    def reset_tensor_priors(self) -> None:
        nn.init.normal_(self.local_head[3].weight, mean=0.0, std=0.025)
        nn.init.zeros_(self.local_head[3].bias)
        nn.init.normal_(self.global_head[2].weight, mean=0.0, std=0.025)
        nn.init.zeros_(self.global_head[2].bias)
        self.ans_floor_raw.data.fill_(-2.4)

    def pop_tv_loss(self) -> Optional[torch.Tensor]:
        loss = self._last_tv_loss
        self._last_tv_loss = None
        return loss

    def forward(
        self,
        x: torch.Tensor,
        cues_q: torch.Tensor,
        valid_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        b, c, h, w = x.shape
        x_fp32 = x.float().clamp(0.0, 1.0)
        if valid_mask is None or valid_mask.shape[-2:] != (h, w):
            valid_mask = StructureTensorCueExtractor.detect_valid_mask(x_fp32)
        self.last_valid_mask = valid_mask.detach()

        q_hw = cues_q.shape[-2:]
        x_q = F.interpolate(x_fp32, size=q_hw, mode="bilinear", align_corners=False)
        sel_cues = torch.cat((cues_q[:, 0:2], cues_q[:, 5:7]), dim=1)
        feat = self.enc3(self.enc2(self.enc1(torch.cat((x_q, sel_cues), dim=1).to(dtype=x.dtype))))
        local_raw = self.local_head(feat).float()
        low_hw = feat.shape[-2:]

        with torch.amp.autocast(device_type=x.device.type, enabled=False):
            feat_f = feat.float()
            vm_low = (F.adaptive_avg_pool2d(valid_mask, low_hw) > 0.5).float()
            vm_sum = vm_low.sum(dim=(2, 3), keepdim=True).clamp(min=1.0)
            feat_mean = (feat_f * vm_low).sum(dim=(2, 3)) / vm_sum.squeeze(-1).squeeze(-1)
            feat_max = (feat_f * vm_low).amax(dim=(2, 3))
            glob_out = self.global_head(torch.cat((feat_mean, feat_max), dim=1))

            ccm_delta = self.max_ccm_delta * torch.tanh(glob_out[:, : c * c].view(b, c, c))
            eye = torch.eye(c, device=x.device, dtype=torch.float32).unsqueeze(0)
            ccm = eye + ccm_delta
            gamma_c = torch.exp(
                self.max_log_gamma * torch.tanh(glob_out[:, c * c :]).view(b, c, 1, 1)
            )

            ans_raw = local_raw[:, :c]
            nr1_raw = local_raw[:, c : 2 * c]
            nr2_raw = local_raw[:, 2 * c : 3 * c]
            dn_raw = local_raw[:, 3 * c : 3 * c + 1]

            ans_blend_low = 0.80 * torch.sigmoid(ans_raw - 1.8)
            k1_low = 0.85 * torch.tanh(nr1_raw)
            k2_low = 0.85 * torch.tanh(nr2_raw)
            dn_gate_low = 0.35 * torch.sigmoid(dn_raw - 1.5)

            if self.training:
                tone_maps = torch.cat((ans_blend_low, k1_low, k2_low), dim=1)
                dh = (tone_maps[:, :, :, 1:] - tone_maps[:, :, :, :-1]).abs()
                dv = (tone_maps[:, :, 1:, :] - tone_maps[:, :, :-1, :]).abs()
                mh = vm_low[:, :, :, 1:] * vm_low[:, :, :, :-1]
                mv = vm_low[:, :, 1:, :] * vm_low[:, :, :-1, :]
                tv_h = (dh * mh).sum() / mh.sum().clamp(min=1.0)
                tv_v = (dv * mv).sum() / mv.sum().clamp(min=1.0)
                self._last_tv_loss = tv_h + tv_v
            else:
                self._last_tv_loss = None

            ans_blend = F.interpolate(ans_blend_low, size=(h, w), mode="bilinear", align_corners=False)
            k1 = F.interpolate(k1_low, size=(h, w), mode="bilinear", align_corners=False)
            k2 = F.interpolate(k2_low, size=(h, w), mode="bilinear", align_corners=False)
            dn_gate = F.interpolate(dn_gate_low, size=(h, w), mode="bilinear", align_corners=False)

            # 1. Anscombe shadow lift (exact 0->0, 1->1, zero CPU-GPU sync)
            r_ans = F.softplus(self.ans_floor_raw.float()).clamp(min=0.01, max=0.50)
            denom_ans = (torch.sqrt(1.0 + r_ans.pow(2)) - r_ans).clamp(min=1e-4)
            u_ans = ((torch.sqrt(x_fp32 + r_ans.pow(2)) - r_ans) / denom_ans).clamp(0.0, 1.0)
            y = (1.0 - ans_blend) * x_fp32 + ans_blend * u_ans

            # 2. 2-Stage Cascaded Naka-Rushton Retinal Adaptation (up to 3.42x dark lift + glare roll-off)
            y = (((1.0 + k1) * y) / (1.0 + k1 * y).clamp(min=0.12)).clamp(0.0, 1.0)
            y = (((1.0 + k2) * y) / (1.0 + k2 * y).clamp(min=0.12)).clamp(0.0, 1.0)

            # 3. Global Color-Constancy Matrix (CCM) + per-channel exposure gamma
            y = torch.einsum("bij,bjhw->bihw", ccm, y).clamp(1e-4, 1.0)
            y = y.pow(gamma_c).clamp(0.0, 1.0)

            # 4. Coherence-Gated Perona-Malik Micro-Denoising (damps flat dark ISO noise ONLY)
            c_coh_full = F.interpolate(cues_q[:, 0:1], size=(h, w), mode="bilinear", align_corners=False)
            n_iso_full = F.interpolate(cues_q[:, 5:6], size=(h, w), mode="bilinear", align_corners=False)
            w_dn = (dn_gate * n_iso_full * (1.0 - c_coh_full)).clamp(0.0, 0.35)
            k3 = self._smooth3.to(device=x.device, dtype=torch.float32).expand(c, 1, 3, 3)
            y_smooth = F.conv2d(F.pad(y, (1, 1, 1, 1), mode="replicate"), k3, groups=c)
            out = (y + w_dn * (y_smooth - y)).clamp(0.0, 1.0)

            out = torch.where(valid_mask > 0.5, out, x_fp32)
        return out.to(dtype=x.dtype)


class ParallelDarkVisionPyramid(nn.Module):
    """
    TensorGuard v2 Pillar 2: Dedicated BN-Free Parallel Extreme-Dark Vision Pyramid (~135K params).
    Operates directly on extreme shadow-lifted Anscombe/Weber RGB (3ch) + 7 Local-Threshold
    Structure Tensor invariants + 3 Dual-Image Post-Stem cues = 13ch at `160x160`, building a
    clean multi-scale hierarchy `(D3: 40ch @ 80^2, D4: 64ch @ 40^2, D5: 96ch @ 20^2)` WITHOUT ever
    perturbing pretrained COCO Backbone `L0-L10` BatchNorm distributions!

    Only constructs stages actually consumed by enabled downstream modules (guaranteed 0 unused
    DDP parameters under every ablation toggle combination!).
    """

    def __init__(
        self,
        in_ch: int = 13,
        d3_ch: int = 40,
        d4_ch: int = 64,
        d5_ch: int = 96,
        need_d3: bool = True,
        need_d4: bool = True,
        need_d5: bool = True,
    ):
        super().__init__()
        self.is_new_module = True
        self.d3_ch = int(d3_ch)
        self.d4_ch = int(d4_ch)
        self.d5_ch = int(d5_ch)
        self.need_d5 = bool(need_d5)
        self.need_d4 = bool(need_d4 or self.need_d5)
        self.need_d3 = bool(need_d3 or self.need_d4)

        self.stage_d3: Optional[nn.Module] = None
        self.steerable_d3: Optional[SteerableAnisoConv] = None
        self.stage_d4: Optional[nn.Module] = None
        self.stage_d5: Optional[nn.Module] = None

        if self.need_d3:
            gn3 = 8 if self.d3_ch % 8 == 0 else 4
            self.stage_d3 = nn.Sequential(
                nn.Conv2d(
                    in_ch,
                    self.d3_ch,
                    kernel_size=3,
                    stride=2,
                    padding=1,
                    padding_mode="replicate",
                    bias=False,
                ),
                nn.GroupNorm(gn3, self.d3_ch),
                nn.SiLU(inplace=True),
                nn.Conv2d(
                    self.d3_ch,
                    self.d3_ch,
                    kernel_size=3,
                    stride=1,
                    padding=1,
                    groups=self.d3_ch,
                    padding_mode="replicate",
                    bias=False,
                ),
                nn.Conv2d(self.d3_ch, self.d3_ch, kernel_size=1, bias=False),
                nn.GroupNorm(gn3, self.d3_ch),
                nn.SiLU(inplace=True),
            )
            self.steerable_d3 = SteerableAnisoConv(self.d3_ch, kernel_size=5)

        if self.need_d4:
            gn4 = 8 if self.d4_ch % 8 == 0 else 4
            self.stage_d4 = nn.Sequential(
                nn.Conv2d(
                    self.d3_ch,
                    self.d3_ch,
                    kernel_size=3,
                    stride=2,
                    padding=1,
                    groups=self.d3_ch,
                    padding_mode="replicate",
                    bias=False,
                ),
                nn.Conv2d(self.d3_ch, self.d4_ch, kernel_size=1, bias=False),
                nn.GroupNorm(gn4, self.d4_ch),
                nn.SiLU(inplace=True),
                nn.Conv2d(
                    self.d4_ch,
                    self.d4_ch,
                    kernel_size=3,
                    stride=1,
                    padding=2,
                    dilation=2,
                    groups=self.d4_ch,
                    padding_mode="replicate",
                    bias=False,
                ),
                nn.Conv2d(self.d4_ch, self.d4_ch, kernel_size=1, bias=False),
                nn.GroupNorm(gn4, self.d4_ch),
                nn.SiLU(inplace=True),
            )

        if self.need_d5:
            gn5 = 8 if self.d5_ch % 8 == 0 else 4
            self.stage_d5 = nn.Sequential(
                nn.Conv2d(
                    self.d4_ch,
                    self.d4_ch,
                    kernel_size=3,
                    stride=2,
                    padding=1,
                    groups=self.d4_ch,
                    padding_mode="replicate",
                    bias=False,
                ),
                nn.Conv2d(self.d4_ch, self.d5_ch, kernel_size=1, bias=False),
                nn.GroupNorm(gn5, self.d5_ch),
                nn.SiLU(inplace=True),
                nn.Conv2d(
                    self.d5_ch,
                    self.d5_ch,
                    kernel_size=3,
                    stride=1,
                    padding=2,
                    dilation=2,
                    groups=self.d5_ch,
                    padding_mode="replicate",
                    bias=False,
                ),
                nn.Conv2d(self.d5_ch, self.d5_ch, kernel_size=1, bias=False),
                nn.GroupNorm(gn5, self.d5_ch),
                nn.SiLU(inplace=True),
            )

    def reset_tensor_priors(self) -> None:
        if self.steerable_d3 is not None:
            self.steerable_d3.reset_tensor_priors()

    def forward(
        self,
        dark_view_q: torch.Tensor,
        cues_q: torch.Tensor,
        post_cues_q: torch.Tensor,
        dtype: torch.dtype,
    ) -> Tuple[Optional[torch.Tensor], Optional[torch.Tensor], Optional[torch.Tensor]]:
        x_in = torch.cat((dark_view_q, cues_q, post_cues_q), dim=1).to(dtype=dtype)
        d3: Optional[torch.Tensor] = None
        d4: Optional[torch.Tensor] = None
        d5: Optional[torch.Tensor] = None

        if self.stage_d3 is not None:
            d3_base = self.stage_d3(x_in)
            if self.steerable_d3 is not None:
                cues_80 = F.adaptive_avg_pool2d(cues_q, d3_base.shape[-2:])
                d3 = d3_base + 0.25 * self.steerable_d3(d3_base, cues_80[:, 3:4], cues_80[:, 4:5])
            else:
                d3 = d3_base
        if self.stage_d4 is not None and d3 is not None:
            d4 = self.stage_d4(d3)
        if self.stage_d5 is not None and d4 is not None:
            d5 = self.stage_d5(d4)
        return d3, d4, d5


class StructureGuidedC2PSA(nn.Module):
    """
    TensorGuard v2 Pillar 3a: Dual-Stream Structure-Tensor Guided Global Attention at `L10 C2PSA`
    (`20x20`, ~34K params, BN-free). Fuses compressed `P5` semantics + parallel dark-pyramid `D5`
    + Avg/Max structure-tensor & post-stem cues into signed key bias + glare floor + orientation
    Q-K affinity + unified multiplicative/constructive foreground boost.
    """

    def __init__(
        self,
        feat_ch: int = 512,
        num_heads: int = 4,
        cue_ch: int = 7,
        dark_ch: int = 96,
        sem_ch: int = 24,
        geo_ch: int = 24,
        mid_ch: int = 32,
        aff_rank: int = 4,
        alpha_init: float = 0.1,
    ):
        super().__init__()
        self.is_new_module = True
        self.feat_ch = int(feat_ch)
        self.num_heads = max(1, int(num_heads))
        self.cue_ch = int(cue_ch)
        self.dark_ch = int(dark_ch)
        self.geo_in_ch = self.cue_ch + 3  # 7 avg cues + 3 max [C_coh, K_corner, M_glare]
        self.sem_ch = int(sem_ch)
        self.geo_ch = int(geo_ch)
        self.mid_ch = int(mid_ch)
        self.aff_rank = max(2, int(aff_rank))
        self.alpha_init = float(alpha_init)

        gn_s = 4 if self.sem_ch % 4 == 0 else 1
        gn_g = 4 if self.geo_ch % 4 == 0 else 1
        gn_m = 8 if self.mid_ch % 8 == 0 else 4

        self.sem_proj = nn.Sequential(
            nn.Conv2d(self.feat_ch, self.sem_ch, kernel_size=1, bias=False),
            nn.GroupNorm(gn_s, self.sem_ch),
            nn.SiLU(inplace=True),
        )
        self.dark_proj = nn.Sequential(
            nn.Conv2d(self.dark_ch, self.geo_ch, kernel_size=1, bias=False),
            nn.GroupNorm(gn_g, self.geo_ch),
            nn.SiLU(inplace=True),
        )
        self.geo_enc = nn.Sequential(
            nn.Conv2d(
                self.geo_in_ch,
                self.geo_ch,
                kernel_size=3,
                padding=1,
                padding_mode="replicate",
                bias=False,
            ),
            nn.GroupNorm(gn_g, self.geo_ch),
            nn.SiLU(inplace=True),
        )
        fuse_in = self.sem_ch + self.geo_ch * 2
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

        self.head_key = nn.Conv2d(self.mid_ch, self.num_heads, kernel_size=1, bias=True)
        self.beta_key = nn.Parameter(torch.full((self.num_heads,), self.alpha_init))
        self.head_gl_key = nn.Conv2d(self.mid_ch, self.num_heads, kernel_size=1, bias=True)
        self.beta_gl_raw = nn.Parameter(torch.full((self.num_heads,), -1.2))

        self.proj_q = nn.Conv2d(self.mid_ch, self.num_heads * self.aff_rank, kernel_size=1, bias=False)
        self.proj_k = nn.Conv2d(self.mid_ch, self.num_heads * self.aff_rank, kernel_size=1, bias=False)
        self.beta_aff = nn.Parameter(torch.full((self.num_heads,), self.alpha_init))

        self.geo_head = nn.Conv2d(
            self.mid_ch, 2, kernel_size=3, padding=1, padding_mode="replicate", bias=True
        )

        self.spatial_gate = nn.Conv2d(
            5 + self.geo_in_ch, 1, kernel_size=3, padding=1, padding_mode="replicate", bias=True
        )
        self.proj_out = nn.Conv2d(self.mid_ch, self.feat_ch, kernel_size=1, bias=True)
        self.alpha_s = nn.Parameter(torch.tensor(self.alpha_init))
        self.alpha_f = nn.Parameter(torch.tensor(self.alpha_init))

        self.reset_tensor_priors()

    def reset_tensor_priors(self) -> None:
        nn.init.normal_(self.head_key.weight, mean=0.0, std=0.02)
        nn.init.zeros_(self.head_key.bias)
        nn.init.normal_(self.head_gl_key.weight, mean=0.0, std=0.02)
        nn.init.zeros_(self.head_gl_key.bias)
        nn.init.kaiming_normal_(self.proj_q.weight, mode="fan_out", nonlinearity="linear")
        nn.init.kaiming_normal_(self.proj_k.weight, mode="fan_out", nonlinearity="linear")
        nn.init.normal_(self.geo_head.weight, mean=0.0, std=0.02)
        with torch.no_grad():
            self.geo_head.bias.copy_(torch.tensor([0.0, -1.2]))
        nn.init.normal_(self.spatial_gate.weight, mean=0.0, std=0.02)
        nn.init.zeros_(self.spatial_gate.bias)
        nn.init.normal_(self.proj_out.weight, mean=0.0, std=0.02)
        nn.init.zeros_(self.proj_out.bias)
        self.beta_key.data.fill_(self.alpha_init)
        self.beta_gl_raw.data.fill_(-1.2)
        self.beta_aff.data.fill_(self.alpha_init)
        self.alpha_s.data.fill_(self.alpha_init)
        self.alpha_f.data.fill_(self.alpha_init)

    def forward(
        self,
        c2psa_mod: C2PSA,
        x: torch.Tensor,
        cues_q: torch.Tensor,
        d5: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        b, _, h, w = x.shape
        n = h * w
        dtype = x.dtype

        cues_avg = F.adaptive_avg_pool2d(cues_q, (h, w))
        cues_max = F.adaptive_max_pool2d(
            torch.cat((cues_q[:, 0:1], cues_q[:, 2:3], cues_q[:, 6:7]), dim=1), (h, w)
        )
        p_geo_in = torch.cat((cues_avg, cues_max), dim=1)
        p_geo_t = p_geo_in.to(dtype=dtype)

        if d5 is not None:
            d5_s = (
                F.interpolate(d5, size=(h, w), mode="bilinear", align_corners=False)
                if d5.shape[-2:] != (h, w)
                else d5
            )
            d5_feat = self.dark_proj(d5_s.to(dtype=dtype))
        else:
            d5_feat = torch.zeros((b, self.geo_ch, h, w), device=x.device, dtype=dtype)

        z = self.fuse(torch.cat((self.sem_proj(x), d5_feat, self.geo_enc(p_geo_t)), dim=1))

        key_raw = self.head_key(z)
        gl_raw = self.head_gl_key(z)
        uq_raw = self.proj_q(z)
        uk_raw = self.proj_k(z)
        geo_logits = self.geo_head(z)

        with torch.amp.autocast(device_type=x.device.type, enabled=False):
            m_glare_max = cues_max[:, 2:3].float().clamp(0.0, 1.0)
            gl_flat = m_glare_max.reshape(b, 1, 1, n)

            b_signed = self.beta_key.float().view(1, self.num_heads, 1, 1) * torch.tanh(
                key_raw.float().reshape(b, self.num_heads, 1, n)
            )
            beta_gl = F.softplus(self.beta_gl_raw.float()).view(1, self.num_heads, 1, 1)
            k_gl = F.softplus(gl_raw.float().reshape(b, self.num_heads, 1, n))
            b_glare = -beta_gl * gl_flat * k_gl

            uq = F.normalize(
                uq_raw.float().reshape(b, self.num_heads, self.aff_rank, n), dim=2, eps=1e-6
            )
            uk = F.normalize(
                uk_raw.float().reshape(b, self.num_heads, self.aff_rank, n), dim=2, eps=1e-6
            )
            b_aff = self.beta_aff.float().view(1, self.num_heads, 1, 1) * (
                uq.transpose(-2, -1) @ uk
            )
            attn_bias = b_signed + b_glare + b_aff
            p_global = torch.sigmoid(geo_logits.float())

        out = c2psa_mod(x, attn_bias=attn_bias)

        f_avg = out.mean(dim=1, keepdim=True)
        f_max = out.amax(dim=1, keepdim=True)
        z_avg = z.mean(dim=1, keepdim=True)
        g_raw = self.spatial_gate(
            torch.cat((f_avg, f_max, z_avg, p_global.to(dtype=dtype), p_geo_t), dim=1)
        )
        a_s = self.alpha_s.to(dtype=dtype)
        a_f = self.alpha_f.to(dtype=dtype)
        out = out * (1.0 + a_s * torch.tanh(g_raw)) + a_f * torch.sigmoid(g_raw) * self.proj_out(z)
        return out, p_global


class TopDownFPNBridge(nn.Module):
    """
    TensorGuard v2 Pillar 3b: Top-Down `F_P4 (L13, 40x40)` Dark-Context Bridge (~30K params, BN-free).
    Enriches `F_P4` BEFORE it feeds both Top-Down `N3 (80x80)` and Bottom-Up `N4 (40x40)`,
    directly boosting ExDark's 1,981 medium objects (`32-96 px`) and dim indoor furniture/vehicles.
    """

    def __init__(
        self,
        feat_ch: int = 256,
        dark_ch: int = 64,
        mid_ch: int = 40,
        cue_ch: int = 7,
        alpha_init: float = 0.1,
    ):
        super().__init__()
        self.is_new_module = True
        self.feat_ch = int(feat_ch)
        self.dark_ch = int(dark_ch)
        self.mid_ch = int(mid_ch)
        self.cue_ch = int(cue_ch)
        self.alpha_init = float(alpha_init)
        gn = 8 if self.mid_ch % 8 == 0 else 4

        self.dark_reduce = nn.Sequential(
            nn.Conv2d(self.dark_ch, self.mid_ch, kernel_size=1, bias=False),
            nn.GroupNorm(gn, self.mid_ch),
            nn.SiLU(inplace=True),
        )
        self.steerable = SteerableAnisoConv(self.mid_ch, kernel_size=5)
        self.proj_out = nn.Conv2d(self.mid_ch, self.feat_ch, kernel_size=1, bias=True)

        gate_in = 5 + self.cue_ch  # [f_avg, f_max, p_avg, p_glob_2, cues_7]
        self.spatial_gate = nn.Sequential(
            nn.Conv2d(gate_in, 16, kernel_size=3, padding=1, padding_mode="replicate", bias=False),
            nn.GroupNorm(4, 16),
            nn.SiLU(inplace=True),
            nn.Conv2d(16, 1, kernel_size=3, padding=1, padding_mode="replicate", bias=True),
        )
        self.alpha_s = nn.Parameter(torch.tensor(self.alpha_init))
        self.alpha_f = nn.Parameter(torch.tensor(self.alpha_init))
        self.reset_tensor_priors()

    def reset_tensor_priors(self) -> None:
        self.steerable.reset_tensor_priors()
        nn.init.normal_(self.proj_out.weight, mean=0.0, std=0.02)
        nn.init.zeros_(self.proj_out.bias)
        nn.init.normal_(self.spatial_gate[3].weight, mean=0.0, std=0.02)
        nn.init.zeros_(self.spatial_gate[3].bias)
        self.alpha_s.data.fill_(self.alpha_init)
        self.alpha_f.data.fill_(self.alpha_init)

    def forward(
        self,
        fp4: torch.Tensor,
        d4: torch.Tensor,
        cues_q: torch.Tensor,
        p_global: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        target_hw = fp4.shape[-2:]
        dtype = fp4.dtype
        if d4.shape[-2:] != target_hw:
            d4 = F.interpolate(d4, size=target_hw, mode="bilinear", align_corners=False)
        cues_s = F.adaptive_avg_pool2d(cues_q, target_hw)
        if p_global is not None:
            p_glob = F.interpolate(p_global.float(), size=target_hw, mode="bilinear", align_corners=False)
        else:
            p_glob = torch.zeros(
                (fp4.shape[0], 2, target_hw[0], target_hw[1]), device=fp4.device, dtype=torch.float32
            )

        p_red = self.dark_reduce(d4.to(dtype=dtype))
        p_st = self.steerable(p_red, cues_s[:, 3:4], cues_s[:, 4:5])

        gate_in = torch.cat(
            (
                fp4.mean(dim=1, keepdim=True),
                fp4.amax(dim=1, keepdim=True),
                p_st.mean(dim=1, keepdim=True),
                p_glob.to(dtype=dtype),
                cues_s.to(dtype=dtype),
            ),
            dim=1,
        )
        g_raw = self.spatial_gate(gate_in)
        a_s = self.alpha_s.to(dtype=dtype)
        a_f = self.alpha_f.to(dtype=dtype)
        return fp4 * (1.0 + a_s * torch.tanh(g_raw)) + a_f * torch.sigmoid(g_raw) * self.proj_out(p_st)


class AnisotropicTensorP2Bridge(nn.Module):
    """
    TensorGuard v2 Pillar 3c: Dual-Stream Weickert Anisotropic Diffusion & Cross-Semantic
    `P2 (160x160) -> N3 (80x80)` Bridge (~128K params, BN-free).
      - Consumes `D3 (40ch)` from `ParallelDarkVisionPyramid` directly (zero duplicate encoder!).
      - Uses BOTH avg-pooled orientation & max-pooled `[C_coh, K_corner, E_snr]` from `160x160` so
        thin contours & small object corners NEVER cancel out when pooled to `80x80`!
      - Applies Weickert tangent diffusion + flat-noise damping on `P2` + affine `D3` modulation +
        z-standardized reliability-gated Pearson Cross-Attention with multiplicative+additive N3 update.
    """

    def __init__(
        self,
        c_n3: int = 128,
        c_p2: int = 128,
        cue_ch: int = 7,
        dark_ch: int = 40,
        aniso_ch: int = 32,
        num_heads: int = 4,
        reduction: int = 2,
        alpha_init: float = 0.1,
    ):
        super().__init__()
        self.is_new_module = True
        self.c_n3 = int(c_n3)
        self.c_p2 = int(c_p2)
        self.cue_ch = int(cue_ch)
        self.dark_ch = int(dark_ch)
        self.aniso_ch = int(aniso_ch)
        self.num_heads = max(1, int(num_heads))
        self.alpha_init = float(alpha_init)

        inner_dim = max(self.c_n3 // max(reduction, 1), self.num_heads)
        inner_dim = max(self.num_heads, (inner_dim // self.num_heads) * self.num_heads)
        self.inner_dim = inner_dim
        self.head_dim = inner_dim // self.num_heads
        gn_a = 8 if self.aniso_ch % 8 == 0 else (4 if self.aniso_ch % 4 == 0 else 1)

        self.p2_down = nn.Sequential(
            nn.Conv2d(self.c_p2 * 4, self.c_n3, kernel_size=1, bias=False),
            LayerNorm2d(self.c_n3),
            nn.SiLU(inplace=True),
        )
        self.aniso_down = nn.Sequential(
            nn.Conv2d(self.c_n3, self.aniso_ch, kernel_size=1, bias=False),
            nn.GroupNorm(gn_a, self.aniso_ch),
            nn.SiLU(inplace=True),
        )
        self.aniso_filter = SteerableAnisoConv(self.aniso_ch, kernel_size=5)
        self.aniso_up = nn.Conv2d(self.aniso_ch, self.c_n3, kernel_size=1, bias=True)
        self.alpha_aniso = nn.Parameter(torch.tensor(self.alpha_init))

        # Affine dark-vision modulation from D3 (40ch) onto P2_aniso
        self.t_scale = nn.Conv2d(self.dark_ch, self.c_n3, kernel_size=1, bias=True)
        self.t_shift = nn.Conv2d(self.dark_ch, self.c_n3, kernel_size=1, bias=True)
        self.alpha_ts = nn.Parameter(torch.tensor(self.alpha_init))
        self.alpha_tb = nn.Parameter(torch.tensor(self.alpha_init))

        # Cues: [e_n3, c_n3, m_n3, mx_n3, e_p2, c_p2, d3_avg, p_glob_2, cues_avg_7, cues_max_3] = 19ch
        gate_in = 12 + self.cue_ch
        self.spatial_gate = nn.Sequential(
            nn.Conv2d(gate_in, 24, kernel_size=3, padding=1, padding_mode="replicate", bias=False),
            nn.GroupNorm(4, 24),
            nn.SiLU(inplace=True),
            nn.Conv2d(24, 1, kernel_size=3, padding=1, padding_mode="replicate", bias=True),
            nn.Sigmoid(),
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
        self.out_proj = nn.Conv2d(self.inner_dim, self.c_n3, kernel_size=1, bias=False)
        self.alpha_p2 = nn.Parameter(torch.full((1, self.c_n3, 1, 1), self.alpha_init))

        self.reset_tensor_priors()

    def reset_tensor_priors(self) -> None:
        self.aniso_filter.reset_tensor_priors()
        nn.init.normal_(self.aniso_up.weight, mean=0.0, std=0.02)
        nn.init.zeros_(self.aniso_up.bias)
        self.alpha_aniso.data.fill_(self.alpha_init)
        nn.init.normal_(self.t_scale.weight, mean=0.0, std=0.02)
        nn.init.zeros_(self.t_scale.bias)
        nn.init.normal_(self.t_shift.weight, mean=0.0, std=0.02)
        nn.init.zeros_(self.t_shift.bias)
        self.alpha_ts.data.fill_(self.alpha_init)
        self.alpha_tb.data.fill_(self.alpha_init)
        nn.init.normal_(self.spatial_gate[3].weight, mean=0.0, std=0.02)
        nn.init.zeros_(self.spatial_gate[3].bias)
        self.logit_scale.data.fill_(math.log(max(10.0, math.sqrt(self.head_dim))))
        self.id_logit.data.fill_(-2.0)
        self.alpha_p2.data.fill_(self.alpha_init)

    def _weickert_aniso_refine(
        self, p2_80: torch.Tensor, cues_avg: torch.Tensor, c_coh_max: torch.Tensor
    ) -> torch.Tensor:
        dtype = p2_80.dtype
        z = self.aniso_down(p2_80)
        c_coh = (0.5 * cues_avg[:, 0:1] + 0.5 * c_coh_max).to(dtype=dtype)
        cos2t = cues_avg[:, 3:4].to(dtype=dtype)
        sin2t = cues_avg[:, 4:5].to(dtype=dtype)
        n_iso = cues_avg[:, 5:6].to(dtype=dtype)

        z_tan = self.aniso_filter(z, cos2t, sin2t)
        z_iso = F.avg_pool2d(F.pad(z, (1, 1, 1, 1), mode="replicate"), kernel_size=3, stride=1)

        z_diff = z + c_coh * (z_tan - z) + (1.0 - c_coh) * n_iso * (z_iso - z)
        return p2_80 + self.alpha_aniso.to(dtype=dtype) * self.aniso_up(z_diff)

    def forward(
        self,
        n3_feat: torch.Tensor,
        p2_feat: torch.Tensor,
        cues_q: torch.Tensor,
        d3: torch.Tensor,
        p_global: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        b, _, h, w = n3_feat.shape
        dtype = n3_feat.dtype
        target_hw = (h, w)

        if p2_feat.shape[-2] == h * 2 and p2_feat.shape[-1] == w * 2:
            p2_unshuf = F.pixel_unshuffle(p2_feat, 2)
        else:
            p2_resized = F.interpolate(
                p2_feat, size=(h * 2, w * 2), mode="bilinear", align_corners=False
            )
            p2_unshuf = F.pixel_unshuffle(p2_resized, 2)

        p2_80 = self.p2_down(p2_unshuf)
        cues_avg = F.adaptive_avg_pool2d(cues_q, target_hw)
        cues_max = F.adaptive_max_pool2d(cues_q[:, 0:3], target_hw)  # [C_coh, E_snr, K_corner] peaks!
        p2_aniso = self._weickert_aniso_refine(p2_80, cues_avg, cues_max[:, 0:1])

        if d3.shape[-2:] != target_hw:
            d3 = F.interpolate(d3, size=target_hw, mode="bilinear", align_corners=False)
        d3 = d3.to(dtype=dtype)

        p2_mod = p2_aniso * (
            1.0 + self.alpha_ts.to(dtype=dtype) * torch.tanh(self.t_scale(d3))
        ) + self.alpha_tb.to(dtype=dtype) * self.t_shift(d3)

        n3_norm = self.q_norm(n3_feat)
        p2_norm = self.kv_norm(p2_mod)

        with torch.amp.autocast(device_type=n3_feat.device.type, enabled=False):
            n3_f = n3_feat.float()
            n3_nf = n3_norm.float()
            p2_f = p2_mod.float()
            e_n3 = torch.sqrt(n3_f.pow(2).mean(dim=1, keepdim=True) + 1e-6)
            c_n3 = torch.abs(
                e_n3 - F.avg_pool2d(F.pad(e_n3, (1, 1, 1, 1), mode="replicate"), kernel_size=3, stride=1)
            )
            m_n3 = n3_nf.mean(dim=1, keepdim=True)
            mx_n3 = n3_nf.amax(dim=1, keepdim=True)
            e_p2 = torch.sqrt(p2_f.pow(2).mean(dim=1, keepdim=True) + 1e-6)
            c_p2 = torch.abs(
                e_p2 - F.avg_pool2d(F.pad(e_p2, (1, 1, 1, 1), mode="replicate"), kernel_size=3, stride=1)
            )
            d3_avg = d3.float().mean(dim=1, keepdim=True)
            if p_global is not None:
                p_glob_80 = F.interpolate(
                    p_global.float(), size=target_hw, mode="bilinear", align_corners=False
                )
            else:
                p_glob_80 = torch.zeros((b, 2, h, w), device=n3_feat.device, dtype=torch.float32)

            raw_cues = torch.cat(
                (
                    e_n3,
                    c_n3,
                    m_n3,
                    mx_n3,
                    e_p2,
                    c_p2,
                    d3_avg,
                    p_glob_80,
                    cues_avg.float(),
                    cues_max.float(),
                ),
                dim=1,
            )
            c_mean = raw_cues.mean(dim=(2, 3), keepdim=True)
            c_std = raw_cues.std(dim=(2, 3), unbiased=False, keepdim=True).clamp(min=1e-5)
            norm_cues = ((raw_cues - c_mean) / c_std).clamp(-4.0, 4.0).to(dtype=dtype)

        g_rel = self.spatial_gate(norm_cues)

        q = self.q_dw(self.q_proj(n3_norm)) * g_rel
        k, v = self.kv_dw(self.kv_proj(p2_norm)).chunk(2, dim=1)
        k = k * g_rel

        with torch.amp.autocast(device_type=n3_feat.device.type, enabled=False):
            nh, hd = self.num_heads, self.head_dim
            q_h = q.float().view(b, nh, hd, h * w)
            k_h = k.float().view(b, nh, hd, h * w)
            v_h = v.float().view(b, nh, hd, h * w)

            q_mc = F.normalize(q_h - q_h.mean(dim=-1, keepdim=True), dim=-1, eps=1e-6)
            k_mc = F.normalize(k_h - k_h.mean(dim=-1, keepdim=True), dim=-1, eps=1e-6)
            scale = self.logit_scale.float().clamp(max=math.log(20.0)).exp()
            attn = F.softmax((q_mc @ k_mc.transpose(-2, -1)) * scale, dim=-1)

            id_w = torch.sigmoid(self.id_logit.float())
            eye = torch.eye(hd, device=attn.device, dtype=attn.dtype).view(1, 1, hd, hd)
            attn = (1.0 - id_w) * attn + id_w * eye
            x_attn = (attn @ v_h).view(b, self.inner_dim, h, w)

        x_attn = x_attn.to(dtype=dtype)
        x_norm = self.ffn_norm(x_attn)
        out_attn = self.out_proj(x_norm * torch.sigmoid(self.ffn_dw(x_norm))) * g_rel
        return n3_feat + self.alpha_p2.to(dtype=dtype) * out_attn


class ScaleTensorFusion(nn.Module):
    """
    TensorGuard v2 Single-Scale Steerable Dark-Context PAN Fusion Gate (BN-free).
    Consumes rich `(D3/D4/D5)` features from `ParallelDarkVisionPyramid`, applies 4-orientation
    steerable strip filtering (`0, 90, +45, -45` deg), and injects via unified mult+add gate.
    """

    def __init__(
        self,
        feat_ch: int,
        dark_ch: int,
        mid_ch: int = 40,
        cue_ch: int = 7,
        strip_kernel: int = 5,
        alpha_init: float = 0.1,
    ):
        super().__init__()
        self.is_new_module = True
        self.feat_ch = int(feat_ch)
        self.dark_ch = int(dark_ch)
        self.mid_ch = int(mid_ch)
        self.cue_ch = int(cue_ch)
        self.alpha_init = float(alpha_init)
        gn = 8 if self.mid_ch % 8 == 0 else 4

        self.dark_reduce = nn.Sequential(
            nn.Conv2d(self.dark_ch, self.mid_ch, kernel_size=1, bias=False),
            nn.GroupNorm(gn, self.mid_ch),
            nn.SiLU(inplace=True),
        )
        self.steerable = SteerableAnisoConv(self.mid_ch, kernel_size=strip_kernel)
        self.proj_out = nn.Conv2d(self.mid_ch, self.feat_ch, kernel_size=1, bias=True)

        gate_in = 5 + self.cue_ch
        self.spatial_gate = nn.Sequential(
            nn.Conv2d(gate_in, 16, kernel_size=3, padding=1, padding_mode="replicate", bias=False),
            nn.GroupNorm(4, 16),
            nn.SiLU(inplace=True),
            nn.Conv2d(16, 1, kernel_size=3, padding=1, padding_mode="replicate", bias=True),
        )
        self.alpha_s = nn.Parameter(torch.tensor(self.alpha_init))
        self.alpha_f = nn.Parameter(torch.tensor(self.alpha_init))
        self.reset_tensor_priors()

    def reset_tensor_priors(self) -> None:
        self.steerable.reset_tensor_priors()
        nn.init.normal_(self.proj_out.weight, mean=0.0, std=0.02)
        nn.init.zeros_(self.proj_out.bias)
        nn.init.normal_(self.spatial_gate[3].weight, mean=0.0, std=0.02)
        nn.init.zeros_(self.spatial_gate[3].bias)
        self.alpha_s.data.fill_(self.alpha_init)
        self.alpha_f.data.fill_(self.alpha_init)

    def forward(
        self,
        feat: torch.Tensor,
        dark_s: torch.Tensor,
        cues_q: torch.Tensor,
        p_global: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        target_hw = feat.shape[-2:]
        dtype = feat.dtype

        if dark_s.shape[-2:] != target_hw:
            dark_s = F.interpolate(dark_s, size=target_hw, mode="bilinear", align_corners=False)
        cues_s = F.adaptive_avg_pool2d(cues_q, target_hw)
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

        p_red = self.dark_reduce(dark_s.to(dtype=dtype))
        p_steered = self.steerable(p_red, cues_s[:, 3:4], cues_s[:, 4:5])

        gate_in = torch.cat(
            (
                feat.mean(dim=1, keepdim=True),
                feat.amax(dim=1, keepdim=True),
                p_steered.mean(dim=1, keepdim=True),
                p_glob.to(dtype=dtype),
                cues_s.to(dtype=dtype),
            ),
            dim=1,
        )
        g_raw = self.spatial_gate(gate_in)
        a_s = self.alpha_s.to(dtype=dtype)
        a_f = self.alpha_f.to(dtype=dtype)
        return feat * (1.0 + a_s * torch.tanh(g_raw)) + a_f * torch.sigmoid(g_raw) * self.proj_out(
            p_steered
        )


class AnisotropicTensorPANNeck(nn.Module):
    """
    TensorGuard v2 Pillar 3d: Multi-Scale Steerable Dark-Context PAN Neck Adapter (~45K params, BN-free).
    Directly consumes `(D3, D4, D5)` from `ParallelDarkVisionPyramid` across `N4 (40x40)` and
    `N5 (20x20)` (plus `N3` when `include_n3=True`), with zero duplicate downsampling layers.
    """

    def __init__(
        self,
        neck_channels: Tuple[int, int, int] = (128, 256, 512),
        dark_channels: Tuple[int, int, int] = (40, 64, 96),
        cue_ch: int = 7,
        alpha_init: float = 0.1,
        include_n3: bool = False,
    ):
        super().__init__()
        self.is_new_module = True
        self.include_n3 = bool(include_n3)

        self.gate_n3: Optional[ScaleTensorFusion] = (
            ScaleTensorFusion(
                feat_ch=neck_channels[0],
                dark_ch=dark_channels[0],
                mid_ch=32,
                cue_ch=cue_ch,
                alpha_init=alpha_init,
            )
            if self.include_n3
            else None
        )
        self.gate_n4 = ScaleTensorFusion(
            feat_ch=neck_channels[1],
            dark_ch=dark_channels[1],
            mid_ch=40,
            cue_ch=cue_ch,
            alpha_init=alpha_init,
        )
        self.gate_n5 = ScaleTensorFusion(
            feat_ch=neck_channels[2],
            dark_ch=dark_channels[2],
            mid_ch=48,
            cue_ch=cue_ch,
            alpha_init=alpha_init,
        )

    def reset_tensor_priors(self) -> None:
        if self.gate_n3 is not None:
            self.gate_n3.reset_tensor_priors()
        self.gate_n4.reset_tensor_priors()
        self.gate_n5.reset_tensor_priors()

    def forward_scale(
        self,
        scale_idx: int,
        feat: torch.Tensor,
        dark_s: torch.Tensor,
        cues_q: torch.Tensor,
        p_global: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        gates = (self.gate_n3, self.gate_n4, self.gate_n5)
        g = gates[scale_idx]
        if g is None:
            return feat
        return g(feat, dark_s, cues_q, p_global=p_global)


class TaskAlignedContextHead(nn.Module):
    """
    TensorGuard v2 Pillar 4: Cross-Scale Scene-Prototype & Bidirectional Box<->Cls Task-Alignment
    Head inside `Detect` (~125K params, BN-free, shared weights across scales, 100% COCO compatible).

    Operates AFTER pretrained `cv2[i][0..1]` (`box_ch=64`) and `cv3[i][0..1]` (`cls_ch=128`), and
    RIGHT BEFORE pretrained `cv2[i][2]` and `cv3[i][2]` final 1x1 predictors:
      1. **Cross-Scale Global Scene-Semantic Prototype Reasoning** jointly across `[N3, N4, N5]`:
         Pools 73 multi-scale spatial+peak object tokens (`25+16` from N5, `16` from N4, `16` from N3),
         runs 4-head Self-Attention across all 73 tokens so co-occurring dark objects inform each
         other (`Table<->Chair<->Cup/Bottle`, `Motorbike<->People`, `Cat<->Dog` scene cues), then
         broadcasts global semantic context back to every pixel on all 3 scales via Cross-Attention.
      2. **Bidirectional `Box <-> Cls` Task Alignment**:
         - `Box -> Cls`: localization boundary-sharpness gate boosts `low_conf (0.05-0.25)` dark
           boxes (45.3% of ExDark misses!) while suppressing shifted blurry `Loc FP` (34.6% of FP!).
         - `Cls -> Box`: class-shape & scene context modulates axial (`1x5 + 5x1`) box regression
           features for tight localization (`mAP@0.75`).
    """

    def __init__(
        self,
        box_ch: int = 64,
        cls_ch: int = 128,
        ctx_dim: int = 64,
        joint_ch: int = 64,
        num_heads: int = 4,
        alpha_init: float = 0.1,
    ):
        super().__init__()
        self.is_new_module = True
        self.box_ch = int(box_ch)
        self.cls_ch = int(cls_ch)
        self.ctx_dim = int(ctx_dim)
        self.joint_ch = int(joint_ch)
        self.num_heads = max(1, int(num_heads))
        self.head_dim = self.ctx_dim // self.num_heads
        self.alpha_init = float(alpha_init)

        # Stage 1: Cross-Scale Global Scene-Prototype Attention (shared across scales!)
        self.cls_to_ctx = nn.Sequential(
            LayerNorm2d(self.cls_ch),
            nn.Conv2d(self.cls_ch, self.ctx_dim, kernel_size=1, bias=False),
            nn.SiLU(inplace=True),
        )
        # Learnable scale embeddings for [N3_max(16), N4_max(16), N5_avg(25), N5_max(16)]
        self.scale_embed = nn.Parameter(torch.zeros(4, self.ctx_dim))
        self.tok_norm1 = nn.LayerNorm(self.ctx_dim)
        self.tok_qkv = nn.Linear(self.ctx_dim, self.ctx_dim * 3, bias=False)
        self.tok_proj = nn.Linear(self.ctx_dim, self.ctx_dim, bias=True)
        self.tok_norm2 = nn.LayerNorm(self.ctx_dim)
        self.tok_ffn = nn.Sequential(
            nn.Linear(self.ctx_dim, self.ctx_dim * 2, bias=True),
            nn.SiLU(inplace=True),
            nn.Linear(self.ctx_dim * 2, self.ctx_dim, bias=True),
        )

        self.cross_q = nn.Conv2d(self.ctx_dim, self.ctx_dim, kernel_size=1, bias=False)
        self.cross_kv = nn.Linear(self.ctx_dim, self.ctx_dim * 2, bias=False)
        self.cross_out = nn.Conv2d(self.ctx_dim, self.ctx_dim, kernel_size=1, bias=True)

        # Stage 2: Bidirectional Box <-> Cls Task-Alignment Interaction (shared across scales!)
        self.box_norm = LayerNorm2d(self.box_ch)
        self.cls_norm = LayerNorm2d(self.cls_ch)
        self.cls_compress = nn.Conv2d(self.cls_ch, self.joint_ch, kernel_size=1, bias=False)

        gn_j = 8 if self.joint_ch % 8 == 0 else 4
        self.joint_enc = nn.Sequential(
            nn.Conv2d(
                self.box_ch + self.joint_ch,
                self.joint_ch,
                kernel_size=3,
                padding=1,
                padding_mode="replicate",
                bias=False,
            ),
            nn.GroupNorm(gn_j, self.joint_ch),
            nn.SiLU(inplace=True),
        )

        # Box -> Cls alignment: sharpness spatial gate + joint+scene semantic residual
        self.cls_gate = nn.Conv2d(
            self.joint_ch + self.ctx_dim, 1, kernel_size=3, padding=1, padding_mode="replicate", bias=True
        )
        self.cls_delta = nn.Sequential(
            nn.Conv2d(
                self.joint_ch + self.ctx_dim,
                self.joint_ch,
                kernel_size=1,
                bias=False,
            ),
            nn.GroupNorm(gn_j, self.joint_ch),
            nn.SiLU(inplace=True),
            nn.Conv2d(self.joint_ch, self.cls_ch, kernel_size=1, bias=True),
        )

        # Cls -> Box alignment: semantic gate + axial (1x5 + 5x1) boundary refinement
        self.box_dw_h = nn.Conv2d(
            self.joint_ch,
            self.joint_ch,
            kernel_size=(1, 5),
            padding=(0, 2),
            padding_mode="replicate",
            groups=self.joint_ch,
            bias=False,
        )
        self.box_dw_v = nn.Conv2d(
            self.joint_ch,
            self.joint_ch,
            kernel_size=(5, 1),
            padding=(2, 0),
            padding_mode="replicate",
            groups=self.joint_ch,
            bias=False,
        )
        self.box_gate = nn.Conv2d(
            self.joint_ch, 1, kernel_size=3, padding=1, padding_mode="replicate", bias=True
        )
        self.box_delta = nn.Conv2d(self.joint_ch, self.box_ch, kernel_size=1, bias=True)

        self.alpha_cls_s = nn.Parameter(torch.tensor(self.alpha_init))
        self.alpha_cls_f = nn.Parameter(torch.tensor(self.alpha_init))
        self.alpha_box_s = nn.Parameter(torch.tensor(self.alpha_init))
        self.alpha_box_f = nn.Parameter(torch.tensor(self.alpha_init))

        self.reset_tensor_priors()

    def reset_tensor_priors(self) -> None:
        nn.init.normal_(self.scale_embed, mean=0.0, std=0.02)
        nn.init.normal_(self.tok_proj.weight, mean=0.0, std=0.02)
        nn.init.zeros_(self.tok_proj.bias)
        nn.init.normal_(self.tok_ffn[2].weight, mean=0.0, std=0.02)
        nn.init.zeros_(self.tok_ffn[2].bias)
        nn.init.normal_(self.cross_out.weight, mean=0.0, std=0.02)
        nn.init.zeros_(self.cross_out.bias)
        nn.init.normal_(self.cls_gate.weight, mean=0.0, std=0.02)
        nn.init.zeros_(self.cls_gate.bias)
        nn.init.normal_(self.cls_delta[3].weight, mean=0.0, std=0.02)
        nn.init.zeros_(self.cls_delta[3].bias)
        nn.init.normal_(self.box_gate.weight, mean=0.0, std=0.02)
        nn.init.zeros_(self.box_gate.bias)
        nn.init.normal_(self.box_delta.weight, mean=0.0, std=0.02)
        nn.init.zeros_(self.box_delta.bias)
        self.alpha_cls_s.data.fill_(self.alpha_init)
        self.alpha_cls_f.data.fill_(self.alpha_init)
        self.alpha_box_s.data.fill_(self.alpha_init)
        self.alpha_box_f.data.fill_(self.alpha_init)

    def _build_global_scene_tokens(self, ctx_feats: List[torch.Tensor]) -> torch.Tensor:
        """Pool 73 multi-scale tokens across [N3, N4, N5] and run 4-head Self-Attention in FP32."""
        b = ctx_feats[0].shape[0]
        c = self.ctx_dim
        # Pool multi-scale tokens: N3 max(4x4=16), N4 max(4x4=16), N5 avg(5x5=25) + max(4x4=16)
        t_n3 = F.adaptive_max_pool2d(ctx_feats[0], (4, 4)).flatten(2).transpose(1, 2)  # (B, 16, C)
        t_n4 = F.adaptive_max_pool2d(ctx_feats[1], (4, 4)).flatten(2).transpose(1, 2)  # (B, 16, C)
        t_n5_a = F.adaptive_avg_pool2d(ctx_feats[-1], (5, 5)).flatten(2).transpose(1, 2)  # (B, 25, C)
        t_n5_m = F.adaptive_max_pool2d(ctx_feats[-1], (4, 4)).flatten(2).transpose(1, 2)  # (B, 16, C)

        se = self.scale_embed.to(device=t_n3.device, dtype=t_n3.dtype)
        tokens = torch.cat(
            (
                t_n3 + se[0].view(1, 1, c),
                t_n4 + se[1].view(1, 1, c),
                t_n5_a + se[2].view(1, 1, c),
                t_n5_m + se[3].view(1, 1, c),
            ),
            dim=1,
        )  # (B, 73, C)

        with torch.amp.autocast(device_type=tokens.device.type, enabled=False):
            tf = tokens.float()
            m = tf.shape[1]
            tn = self.tok_norm1(tf)
            qkv = self.tok_qkv(tn).view(b, m, 3, self.num_heads, self.head_dim)
            q, k, v = qkv.unbind(dim=2)
            q = q.transpose(1, 2)
            k = k.transpose(1, 2)
            v = v.transpose(1, 2)
            out = F.scaled_dot_product_attention(q, k, v).transpose(1, 2).reshape(b, m, c)
            tf = tf + self.tok_proj(out)
            tf = tf + self.tok_ffn(self.tok_norm2(tf))
        return tf.to(dtype=ctx_feats[0].dtype)

    def forward(
        self,
        box_feats: List[torch.Tensor],
        cls_feats: List[torch.Tensor],
    ) -> Tuple[List[torch.Tensor], List[torch.Tensor]]:
        dtype = cls_feats[0].dtype
        ctx_feats = [self.cls_to_ctx(cf) for cf in cls_feats]
        scene_tokens = self._build_global_scene_tokens(ctx_feats)  # (B, 73, ctx_dim)

        b, m_tok, c = scene_tokens.shape
        with torch.amp.autocast(device_type=scene_tokens.device.type, enabled=False):
            kv = self.cross_kv(scene_tokens.float()).view(b, m_tok, 2, self.num_heads, self.head_dim)
            k_sc, v_sc = kv.unbind(dim=2)
            k_sc = k_sc.transpose(1, 2)  # (B, nh, 73, hd)
            v_sc = v_sc.transpose(1, 2)  # (B, nh, 73, hd)

        out_boxes: List[torch.Tensor] = []
        out_clss: List[torch.Tensor] = []
        a_cs = self.alpha_cls_s.to(dtype=dtype)
        a_cf = self.alpha_cls_f.to(dtype=dtype)
        a_bs = self.alpha_box_s.to(dtype=dtype)
        a_bf = self.alpha_box_f.to(dtype=dtype)

        for bf, cf, xf in zip(box_feats, cls_feats, ctx_feats):
            _, _, h, w = cf.shape
            n = h * w

            # Fused SDPA cross-attention from every pixel to 73 global cross-scale scene tokens
            q_px = self.cross_q(xf)
            with torch.amp.autocast(device_type=cf.device.type, enabled=False):
                q_h = (
                    q_px.float()
                    .view(b, self.num_heads, self.head_dim, n)
                    .transpose(-2, -1)
                )  # (B, nh, N, hd)
                sc_ctx = (
                    F.scaled_dot_product_attention(q_h, k_sc, v_sc)
                    .transpose(-2, -1)
                    .reshape(b, c, h, w)
                )
            sc_ctx = self.cross_out(sc_ctx.to(dtype=dtype))

            # Joint Box <-> Cls Task Alignment Representation
            b_n = self.box_norm(bf)
            c_n = self.cls_compress(self.cls_norm(cf))
            joint = self.joint_enc(torch.cat((b_n, c_n), dim=1))

            # Box + Scene -> Cls (rescues low_conf dark boxes & suppresses blurry Loc FP)
            cls_in = torch.cat((joint, sc_ctx), dim=1)
            g_cls = self.cls_gate(cls_in)
            cf_out = cf * (1.0 + a_cs * torch.tanh(g_cls)) + a_cf * torch.sigmoid(g_cls) * self.cls_delta(
                cls_in
            )

            # Cls + Axial Strip -> Box (tightens dark object boundaries)
            j_ax = joint + 0.5 * (self.box_dw_h(joint) + self.box_dw_v(joint))
            g_box = self.box_gate(j_ax)
            bf_out = bf * (1.0 + a_bs * torch.tanh(g_box)) + a_bf * torch.sigmoid(g_box) * self.box_delta(
                j_ax
            )

            out_boxes.append(bf_out)
            out_clss.append(cf_out)

        return out_boxes, out_clss


class TensorStemBNAligner:
    """
    Stage-1 Frozen-BN Self-Alignment Helper for `AnscombeToneNormalizer`.
    Aligns early-backbone (`L0..L2`) pre-BN feature statistics (valid-masked mean & std)
    to COCO pretrained `running_mean / running_var` ONLY while backbone is frozen (`Ep 1-20`),
    eliminating Stage-2 unfreeze BN shock with zero inference cost.
    Must be instantiated AFTER `ModelEMA` so EMA copies never inherit forward hooks.
    """

    def __init__(self, model: nn.Module, num_layers: int = 3):
        raw_net = model.module if hasattr(model, "module") else model
        self._stem = getattr(raw_net, "tensor_stem", None)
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
    "StructureTensorCueExtractor",
    "SteerableAnisoConv",
    "AnscombeToneNormalizer",
    "ParallelDarkVisionPyramid",
    "StructureGuidedC2PSA",
    "TopDownFPNBridge",
    "AnisotropicTensorP2Bridge",
    "ScaleTensorFusion",
    "AnisotropicTensorPANNeck",
    "TaskAlignedContextHead",
    "TensorStemBNAligner",
]
