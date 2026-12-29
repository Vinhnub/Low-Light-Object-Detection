"""
TensorGuard-YOLO11: Anisotropic Structure-Tensor & Poisson-Gaussian Sensor-Noise Disentangled
Low-Light Detection (`net.Yolov11.tensor_guard`).

Built cleanly on top of vanilla YOLOv11 (24-layer `origin/main` baseline, 100% COCO pretrained
key compatible, 100% BN-free, completely independent from S7 [Retinex/Haar], ShadowGuard
[Dichromatic/Orthogonal], and PhaseGuard [2D FFT]):
  - Digital camera low-light noise is heteroscedastic Poisson-Gaussian (`Var(I) = s_shot^2 * I + s_read^2`).
    Applying a Generalized Anscombe Transform (GAT) stabilizes noise variance across all brightness
    levels simultaneously, enabling fair dark-vs-bright boundary statistics.
  - On the Anscombe-stabilized RGB field, the Di Zenzo 2D Riemannian Structure Tensor `J_rho` yields
    exact closed-form eigenvalues `(lam1, lam2)` and continuous double-angle orientation
    `(cos 2theta, sin 2theta)` (zero `atan2`, zero pi-wrap discontinuity), cleanly separating:
      (i)  Faint coherent dark object boundaries (`lam1 >> lam2` -> high Weickert coherence `C_coh`),
      (ii) Bounding-box corners/junctions (`lam1 * lam2` -> high Forstner cornerness `K_corner`),
      (iii) Isotropic high-ISO sensor noise (`lam1 ~ lam2` -> `C_coh ~ 0`, high `N_iso`),
      (iv) Saturated headlight/streetlight glare cores (`M_glare`).
  - Orientation-steered Weickert Coherence-Enhancing Anisotropic Diffusion smooths ALONG object
    contours (`0, 90, +45, -45` deg) to bridge broken dark silhouettes while blocking blur ACROSS
    boundaries (preserving tight `mAP@0.75` localization and full dark-object recall).

4 Synergistic TensorGuard Pillars (~9.65M params, ~23.6G FLOPs, 0 new BatchNorm layers):
  0. `StructureTensorCueExtractor` (0 trainable params, FP32 at 160x160):
     Extracts 7 closed-form sensor-noise & Riemannian tensor invariants:
     `[C_coh, E_snr, K_corner, cos2t, sin2t, N_iso, M_glare]`.
  1. `AnscombeToneNormalizer` (Pre-Stem, ~31K params, BN-free):
     Multi-scale dilated `1/8` encoder predicting smooth local Anscombe shadow-lift blend,
     bounded Naka-Rushton retinal adaptation `((1+k)*y)/(1+k*y)` (exact 0->0, 1->1, identity at k=0),
     global residual color-constancy matrix (CCM) + per-channel exposure gamma, and coherence-gated
     Perona-Malik micro-denoising. Paired with `TensorStemBNAligner` during Stage-1 freeze (`Ep 1-20`).
  2. `StructureGuidedC2PSA` (at `L10 C2PSA`, 20x20, ~30K params, BN-free):
     Avg+Max pooled structure-tensor cues -> signed coherence-confidence key bias + explicit glare
     suppression floor + orientation-aware Q-K geometric affinity + unified multiplicative &
     constructive foreground contrast refinement.
  3. `AnisotropicTensorP2Bridge` (bridges `L2 P2 160x160 -> L16 N3 80x80`, ~130K params, BN-free):
     Lossless `PixelUnshuffle(2)` + 4-way steerable Weickert anisotropic PDE step (`0/90/+45/-45`
     tangent smoothing on coherent edges, isotropic denoising on flat dark noise) + shared
     `Z_tensor (32ch)` affine modulation + z-standardized reliability-gated Pearson Cross-Attention.
  4. `AnisotropicTensorPANNeck` (at `N4 40x40` & `N5 20x20`, ~35K params, BN-free):
     Reuses `Z_tensor (32ch)` across PAN scales + 4-way orientation-steered strip fusion +
     task-aligned unified multiplicative & additive spatial gate (Detect head 100% untouched).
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
    Zero-parameter FP32 Poisson-Gaussian Sensor-Noise & Di Zenzo 2D Structure Tensor Extractor.
    Runs at `1/4` resolution (`160x160` for `640x640` input) and outputs 7 bounded optical-geometric
    maps `[C_coh, E_snr, K_corner, cos2t, sin2t, N_iso, M_glare]`:
      - `C_coh`    in [0, 1]:  Weickert orientation coherence (high on faint dark edges, ~0 on ISO noise)
      - `E_snr`    in [0, 1]:  Noise-calibrated principal eigenvalue strength (Anscombe SNR-normalized)
      - `K_corner` in [0, 1]:  Forstner/Noble corner & T-junction invariant (tight box anchors)
      - `cos2t`    in [-1, 1]: Coherence-weighted cos(2*theta) continuous orientation component
      - `sin2t`    in [-1, 1]: Coherence-weighted sin(2*theta) continuous orientation component
      - `N_iso`    in [0, 1]:  Dark isotropic sensor-noise uncertainty map
      - `M_glare`  in [0, 1]:  Bright desaturated glare hotspot indicator (headlights/streetlights ONLY)
    """

    def __init__(self):
        super().__init__()
        self.last_valid_mask: Optional[torch.Tensor] = None

        # Immerkaer (1996) 2D noise-estimation Laplacian kernel (sum of abs = 16, norm factor = 1/6)
        imm_k = torch.tensor(
            [[1.0, -2.0, 1.0], [-2.0, 4.0, -2.0], [1.0, -2.0, 1.0]], dtype=torch.float32
        ).view(1, 1, 3, 3) / 6.0

        # Normalized 3x3 Sobel derivative kernels
        sobel_x = torch.tensor(
            [[-1.0, 0.0, 1.0], [-2.0, 0.0, 2.0], [-1.0, 0.0, 1.0]], dtype=torch.float32
        ).view(1, 1, 3, 3) / 8.0
        sobel_y = torch.tensor(
            [[-1.0, -2.0, -1.0], [0.0, 0.0, 0.0], [1.0, 2.0, 1.0]], dtype=torch.float32
        ).view(1, 1, 3, 3) / 8.0

        # Separable 5-tap binomial Gaussian kernel G_rho for structure tensor integration
        g1d = torch.tensor([1.0, 4.0, 6.0, 4.0, 1.0], dtype=torch.float32) / 16.0
        g_h = g1d.view(1, 1, 1, 5)
        g_v = g1d.view(1, 1, 5, 1)

        self.register_buffer("_imm_k", imm_k, persistent=False)
        self.register_buffer("_sobel_x", sobel_x, persistent=False)
        self.register_buffer("_sobel_y", sobel_y, persistent=False)
        self.register_buffer("_gauss_h", g_h, persistent=False)
        self.register_buffer("_gauss_v", g_v, persistent=False)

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

    def _gauss_smooth(self, t: torch.Tensor) -> torch.Tensor:
        gh = self._gauss_h.to(device=t.device, dtype=t.dtype)
        gv = self._gauss_v.to(device=t.device, dtype=t.dtype)
        t = F.conv2d(F.pad(t, (2, 2, 0, 0), mode="replicate"), gh)
        t = F.conv2d(F.pad(t, (0, 0, 2, 2), mode="replicate"), gv)
        return t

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

            # Erode valid_q by 1px for derivative computations so letterbox seams never fire edges
            valid_inner = 1.0 - F.max_pool2d(1.0 - valid_q, kernel_size=3, stride=1, padding=1)

            v_max = x_q.amax(dim=1, keepdim=True)
            v_min = x_q.amin(dim=1, keepdim=True)
            if c == 3:
                y_luma = (
                    0.299 * x_q[:, 0:1] + 0.587 * x_q[:, 1:2] + 0.114 * x_q[:, 2:3]
                )
            else:
                y_luma = x_q.mean(dim=1, keepdim=True)

            # 1. Analytic Immerkaer (1996) sensor noise-std estimation
            imm_k = self._imm_k.to(device=x.device, dtype=torch.float32)
            lap_raw = F.conv2d(F.pad(y_luma, (1, 1, 1, 1), mode="replicate"), imm_k).abs() * valid_inner
            valid_cnt = valid_inner.sum(dim=(2, 3), keepdim=True).clamp(min=1.0)
            sigma_img = (
                math.sqrt(math.pi / 2.0) * (lap_raw.sum(dim=(2, 3), keepdim=True) / valid_cnt)
            ).clamp(min=0.005, max=0.15)

            # 2. Generalized Anscombe Variance-Stabilizing Transform (homoscedastic noise across brightness)
            r_floor = (sigma_img * 1.5).clamp(min=0.015, max=0.18)
            u_ans = 2.0 * (torch.sqrt(x_q + r_floor.pow(2)) - r_floor)

            # Local high-frequency noise energy in Anscombe space
            u_luma = u_ans.mean(dim=1, keepdim=True)
            lap_ans = F.conv2d(F.pad(u_luma, (1, 1, 1, 1), mode="replicate"), imm_k).abs() * valid_inner
            noise_e = self._gauss_smooth(lap_ans.pow(2)).clamp(min=1e-6)

            # 3. Di Zenzo Multi-Channel Riemannian 2D Structure Tensor J_rho
            sx = self._sobel_x.to(device=x.device, dtype=torch.float32).expand(c, 1, 3, 3)
            sy = self._sobel_y.to(device=x.device, dtype=torch.float32).expand(c, 1, 3, 3)
            u_pad = F.pad(u_ans, (1, 1, 1, 1), mode="replicate")
            ux = F.conv2d(u_pad, sx, groups=c) * valid_inner
            uy = F.conv2d(u_pad, sy, groups=c) * valid_inner

            s_xx = (ux * ux).mean(dim=1, keepdim=True)
            s_yy = (uy * uy).mean(dim=1, keepdim=True)
            s_xy = (ux * uy).mean(dim=1, keepdim=True)

            j_xx = self._gauss_smooth(s_xx)
            j_yy = self._gauss_smooth(s_yy)
            j_xy = self._gauss_smooth(s_xy)

            trace = (j_xx + j_yy).clamp(min=0.0)
            diff = j_xx - j_yy
            delta = torch.sqrt(diff.pow(2) + 4.0 * j_xy.pow(2) + 1e-10)
            lam1 = 0.5 * (trace + delta)
            lam2 = (0.5 * (trace - delta)).clamp(min=0.0)

            trace_mean = (trace * valid_q).sum(dim=(2, 3), keepdim=True) / valid_q.sum(
                dim=(2, 3), keepdim=True
            ).clamp(min=1.0)
            tau_n = (0.25 * trace_mean + 2.0 * sigma_img.pow(2)).clamp(min=1e-4)

            # 4. Closed-Form Geometric & Sensor-Noise Invariants (7 channels)
            # (a) Weickert Orientation Coherence C_coh in [0, 1]
            c_coh = ((lam1 - lam2) / (lam1 + lam2 + tau_n)).pow(2).clamp(0.0, 1.0) * valid_q

            # (b) Noise-Calibrated Tensor Energy E_snr in [0, 1]
            e_snr = (lam1 / (lam1 + 1.5 * noise_e + 0.5 * tau_n)).clamp(0.0, 1.0) * valid_q

            # (c) Forstner/Noble Corner & T-Junction Invariant K_corner in [0, 1]
            k_raw = ((lam1 * lam2) / (lam1 + lam2 + tau_n)).clamp(min=0.0) * valid_q
            k_scale = (
                2.0
                * (k_raw.sum(dim=(2, 3), keepdim=True) / valid_q.sum(dim=(2, 3), keepdim=True).clamp(min=1.0))
            ).clamp(min=1e-4)
            k_corner = (k_raw / (k_raw + k_scale)).clamp(0.0, 1.0) * valid_q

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
    Steers 5-tap directional depthwise convolutions along the local contour tangent defined by the
    Structure Tensor's double-angle orientation `(cos 2theta, sin 2theta)`:
      - Tangent weights: `w_H = (1 - cos2t)/2`, `w_V = (1 + cos2t)/2`,
                         `w_D1 = (1 - sin2t)/2`, `w_D2 = (1 + sin2t)/2`
      - Smooths ALONG faint dark object boundaries while blocking blur ACROSS boundary normals!
      - Uses exact 5-tap shifted diagonal slices for +45/-45 deg (zero off-diagonal leakage, ~5x
        fewer FLOPs than dense 5x5 DWConv, 100% differentiable and DDP-safe).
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
        # Learnable 5-tap exact +45 deg and -45 deg diagonal depthwise weights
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
        # Smooth symmetric 5-tap smoothing prior along each diagonal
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

        # +45 deg tangent (bottom-left to top-right): (y+2,x-2) .. (y-2,x+2)
        z_d1 = (
            wd1[:, 0].view(1, -1, 1, 1) * zp[:, :, 4 : 4 + h, 0:w]
            + wd1[:, 1].view(1, -1, 1, 1) * zp[:, :, 3 : 3 + h, 1 : 1 + w]
            + wd1[:, 2].view(1, -1, 1, 1) * zp[:, :, 2 : 2 + h, 2 : 2 + w]
            + wd1[:, 3].view(1, -1, 1, 1) * zp[:, :, 1 : 1 + h, 3 : 3 + w]
            + wd1[:, 4].view(1, -1, 1, 1) * zp[:, :, 0:h, 4 : 4 + w]
        )
        # -45 deg tangent (top-left to bottom-right): (y-2,x-2) .. (y+2,x+2)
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

        # Tangent weights (orthogonal to gradient direction theta -> shift by pi/2 flips signs)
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
    TensorGuard Pillar 1: Anscombe + Naka-Rushton Photoreceptor Tone Normalizer (~31K params, BN-free).
    Maps low-light ExDark RGB inputs smoothly into the daytime COCO backbone distribution while
    avoiding ISO noise explosion and highlight clipping:
      1. Multi-scale dilated `1/8`-resolution encoder (`32 -> 48 -> 64`, dilation=2, BN-free GroupNorm)
         conditioned on `[x_q (3), C_coh, E_snr, N_iso, M_glare]` (7ch).
      2. Smooth local Anscombe shadow-lift blend + bounded Naka-Rushton retinal adaptation
         `f(y; k) = ((1 + k) * y) / (1 + k * y)` (exact endpoints 0->0, 1->1, identity at k=0,
         strictly monotonic and glare-compressive).
      3. Global valid-masked residual Color Correction Matrix (`CCM`, `max_delta=0.15`) + per-channel
         exposure gamma (`max_log_gamma=0.50`).
      4. Coherence-gated Perona-Malik micro-denoising that damps ONLY flat dark sensor noise
         (`N_iso * (1 - C_coh)`) while keeping coherent object edges (`C_coh`) 100% razor sharp.
      5. Smoothness regularizer (`pop_tv_loss`) on low-res tone maps, paired with `TensorStemBNAligner`
         during Stage-1 freeze (`Ep 1-20`) to eliminate Ep-21 unfreeze BN shock.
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

        # Multi-scale dilated encoder: 1/4 (160x160) -> 1/8 (80x80)
        # Input: [x_q (3ch), C_coh (0), E_snr (1), N_iso (5), M_glare (6)] = 7ch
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

        # Local smooth tone maps at 1/8 res: [ans_blend (3), k_nr (3), denoise_gate (1)] = 7ch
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
            nn.Conv2d(self.base_ch, self.in_channels * 2 + 1, kernel_size=1, bias=True),
        )

        # Global CCM (3x3) + per-channel log-gamma (3) head
        self.global_head = nn.Sequential(
            nn.Linear(self.feat_ch * 2, self.base_ch, bias=True),
            nn.SiLU(inplace=True),
            nn.Linear(self.base_ch, self.in_channels * self.in_channels + self.in_channels, bias=True),
        )

        # Learnable Anscombe read-noise floor parameter (softplus -> positive)
        self.ans_floor_raw = nn.Parameter(torch.tensor(-2.6))

        # Fixed 3x3 binomial smoothing kernel for Perona-Malik flat-noise micro-denoising
        k3 = torch.tensor(
            [[1.0, 2.0, 1.0], [2.0, 4.0, 2.0], [1.0, 2.0, 1.0]], dtype=torch.float32
        ).view(1, 1, 3, 3) / 16.0
        self.register_buffer("_smooth3", k3, persistent=False)

        self.reset_tensor_priors()

    def reset_tensor_priors(self) -> None:
        nn.init.normal_(self.local_head[3].weight, mean=0.0, std=0.02)
        nn.init.zeros_(self.local_head[3].bias)
        nn.init.normal_(self.global_head[2].weight, mean=0.0, std=0.02)
        nn.init.zeros_(self.global_head[2].bias)
        self.ans_floor_raw.data.fill_(-2.6)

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
        # Select [C_coh(0), E_snr(1), N_iso(5), M_glare(6)]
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

            ccm_delta = self.max_ccm_delta * torch.tanh(
                glob_out[:, : c * c].view(b, c, c)
            )
            eye = torch.eye(c, device=x.device, dtype=torch.float32).unsqueeze(0)
            ccm = eye + ccm_delta
            gamma_c = torch.exp(
                self.max_log_gamma * torch.tanh(glob_out[:, c * c :]).view(b, c, 1, 1)
            )

            # Split local low-res predictions: Anscombe blend + Naka-Rushton k + micro-denoise gate
            ans_raw = local_raw[:, :c]
            nr_raw = local_raw[:, c : 2 * c]
            dn_raw = local_raw[:, 2 * c : 2 * c + 1]

            ans_blend_low = 0.75 * torch.sigmoid(ans_raw - 2.6)  # ~0.05 at init (near-identity)
            k_nr_low = 0.70 * torch.tanh(nr_raw)                 # ~0.00 at init (exact identity)
            dn_gate_low = 0.35 * torch.sigmoid(dn_raw - 1.5)     # ~0.06 at init

            # Smoothness TV loss on low-res tone parameter maps (active only in training)
            if self.training:
                tone_maps = torch.cat((ans_blend_low, k_nr_low), dim=1)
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
            k_nr = F.interpolate(k_nr_low, size=(h, w), mode="bilinear", align_corners=False)
            dn_gate = F.interpolate(dn_gate_low, size=(h, w), mode="bilinear", align_corners=False)

            # 1. Anscombe-stabilized shadow lift (exact 0->0, 1->1, zero CPU-GPU sync)
            r_ans = F.softplus(self.ans_floor_raw.float()).clamp(min=0.01, max=0.50)
            denom_ans = (torch.sqrt(1.0 + r_ans.pow(2)) - r_ans).clamp(min=1e-4)
            u_ans = ((torch.sqrt(x_fp32 + r_ans.pow(2)) - r_ans) / denom_ans).clamp(0.0, 1.0)
            y = (1.0 - ans_blend) * x_fp32 + ans_blend * u_ans

            # 2. Local Naka-Rushton retinal adaptation: ((1 + k) * y) / (1 + k * y)
            y = (((1.0 + k_nr) * y) / (1.0 + k_nr * y).clamp(min=0.15)).clamp(0.0, 1.0)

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

            # Keep letterbox borders bit-exact
            out = torch.where(valid_mask > 0.5, out, x_fp32)
        return out.to(dtype=x.dtype)


class StructureGuidedC2PSA(nn.Module):
    """
    TensorGuard Pillar 2: Structure-Tensor Guided Global Attention at `L10 C2PSA` (20x20, ~30K params).
    Preserves 100% of pretrained COCO `C2PSA` state_dict keys:
      1. Pools 7-channel Structure Tensor cues via BOTH AvgPool and MaxPool (preserving small dark
         corners `K_corner`, fine contours `C_coh`, and pinpoint glare hotspots `M_glare` at 20x20).
      2. Predicts:
         - Signed coherence-confidence key bias `beta_key * tanh(k_raw)` (boosts coherent dark
           objects AND suppresses flat noise keys) + explicit glare-suppression floor
           `-softplus(beta_gl) * M_glare_max * softplus(k_gl)`.
         - Orientation-conditioned low-rank Q-K geometric affinity `beta_aff * (Uq^T @ Uk)` linking
           collinear/co-structured parts of dark objects across the full image.
      3. Applies unified multiplicative & constructive output refinement on `C2PSA` output:
         `out * (1 + alpha_s * tanh(g)) + alpha_f * sigmoid(g) * proj_out(z)` (unlocking full
         dark-object Recall while keeping sharp Precision) + returns `(out, p_global)`.
    """

    def __init__(
        self,
        feat_ch: int = 512,
        num_heads: int = 4,
        cue_ch: int = 7,
        sem_ch: int = 24,
        geo_ch: int = 20,
        mid_ch: int = 24,
        aff_rank: int = 4,
        alpha_init: float = 0.1,
    ):
        super().__init__()
        self.is_new_module = True
        self.feat_ch = int(feat_ch)
        self.num_heads = max(1, int(num_heads))
        self.cue_ch = int(cue_ch)
        self.geo_in_ch = self.cue_ch + 3  # 7 avg-pooled cues + 3 max-pooled [C_coh, K_corner, M_glare]
        self.sem_ch = int(sem_ch)
        self.geo_ch = int(geo_ch)
        self.mid_ch = int(mid_ch)
        self.aff_rank = max(2, int(aff_rank))
        self.alpha_init = float(alpha_init)

        gn_s = 4 if self.sem_ch % 4 == 0 else 1
        gn_g = 4 if self.geo_ch % 4 == 0 else 1
        gn_m = 4 if self.mid_ch % 4 == 0 else 1

        self.sem_proj = nn.Sequential(
            nn.Conv2d(self.feat_ch, self.sem_ch, kernel_size=1, bias=False),
            nn.GroupNorm(gn_s, self.sem_ch),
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
        fuse_in = self.sem_ch + self.geo_ch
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

        # Signed coherence-confidence key bias + explicit glare-suppression floor
        self.head_key = nn.Conv2d(self.mid_ch, self.num_heads, kernel_size=1, bias=True)
        self.beta_key = nn.Parameter(torch.full((self.num_heads,), self.alpha_init))
        self.head_gl_key = nn.Conv2d(self.mid_ch, self.num_heads, kernel_size=1, bias=True)
        self.beta_gl_raw = nn.Parameter(torch.full((self.num_heads,), -1.2))

        # Orientation-aware low-rank Q-K geometric affinity
        self.proj_q = nn.Conv2d(self.mid_ch, self.num_heads * self.aff_rank, kernel_size=1, bias=False)
        self.proj_k = nn.Conv2d(self.mid_ch, self.num_heads * self.aff_rank, kernel_size=1, bias=False)
        self.beta_aff = nn.Parameter(torch.full((self.num_heads,), self.alpha_init))

        # Global 2ch geometric confidence map [P_struct_fg, P_noise_glare] propagated to Neck
        self.geo_head = nn.Conv2d(
            self.mid_ch, 2, kernel_size=3, padding=1, padding_mode="replicate", bias=True
        )

        # Unified multiplicative + constructive output refinement
        self.spatial_gate = nn.Conv2d(
            3 + self.geo_in_ch, 1, kernel_size=3, padding=1, padding_mode="replicate", bias=True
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
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        b, _, h, w = x.shape
        n = h * w
        dtype = x.dtype

        cues_avg = F.adaptive_avg_pool2d(cues_q, (h, w))
        cues_max = F.adaptive_max_pool2d(
            torch.cat((cues_q[:, 0:1], cues_q[:, 2:3], cues_q[:, 6:7]), dim=1), (h, w)
        )
        p_geo_in = torch.cat((cues_avg, cues_max), dim=1)  # (B, 10, H, W)
        p_geo_t = p_geo_in.to(dtype=dtype)

        z = self.fuse(torch.cat((self.sem_proj(x), self.geo_enc(p_geo_t)), dim=1))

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
            p_global = torch.sigmoid(geo_logits.float())  # (B, 2, H, W)

        out = c2psa_mod(x, attn_bias=attn_bias)

        f_avg = out.mean(dim=1, keepdim=True)
        f_max = out.amax(dim=1, keepdim=True)
        z_avg = z.mean(dim=1, keepdim=True)
        g_raw = self.spatial_gate(torch.cat((f_avg, f_max, z_avg, p_geo_t), dim=1))
        a_s = self.alpha_s.to(dtype=dtype)
        a_f = self.alpha_f.to(dtype=dtype)
        out = out * (1.0 + a_s * torch.tanh(g_raw)) + a_f * torch.sigmoid(g_raw) * self.proj_out(z)
        return out, p_global


class AnisotropicTensorP2Bridge(nn.Module):
    """
    TensorGuard Pillar 3: Weickert Anisotropic Diffusion & Structure-Tensor Cross-Semantic
    `P2 (160x160) -> N3 (80x80)` Bridge (~130K params, BN-free).
      - Stage A: Lossless `PixelUnshuffle(2)` + `LayerNorm2d` -> Differentiable Weickert PDE step
        at `80x80`:
          `z_out = z + C_coh * (SteerableTangent(z) - z) + (1 - C_coh) * N_iso * (IsoAvg(z) - z)`
        Bridges broken faint dark contours ALONG their true orientation (`0/90/+45/-45` deg) while
        damping isotropic flat dark ISO noise and keeping boundary normals 100% un-blurred!
      - Stage B: Shared Multi-Scale Tensor Geometry Encoder `Z_tensor (32ch, 80x80)` (reused by
        `AnisotropicTensorPANNeck` at `N4/N5`) + affine scale/shift modulation on `P2`.
      - Stage C: Z-Standardized Reliability-Gated Pearson Transposed Cross-Attention (`Q = N3`,
        `K/V = P2_mod`, per-image standardized spatial gate matching S7's non-saturating dark-recall
        dynamics + per-channel residual gate `alpha_p2`).
    """

    def __init__(
        self,
        c_n3: int = 128,
        c_p2: int = 128,
        cue_ch: int = 7,
        tensor_ch: int = 32,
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
        self.tensor_ch = int(tensor_ch)
        self.aniso_ch = int(aniso_ch)
        self.num_heads = max(1, int(num_heads))
        self.alpha_init = float(alpha_init)

        inner_dim = max(self.c_n3 // max(reduction, 1), self.num_heads)
        inner_dim = max(self.num_heads, (inner_dim // self.num_heads) * self.num_heads)
        self.inner_dim = inner_dim
        self.head_dim = inner_dim // self.num_heads
        gn_t = 8 if self.tensor_ch % 8 == 0 else (4 if self.tensor_ch % 4 == 0 else 1)
        gn_a = 8 if self.aniso_ch % 8 == 0 else (4 if self.aniso_ch % 4 == 0 else 1)

        # Stage A: Lossless PixelUnshuffle(2) + Steerable Weickert Anisotropic Diffusion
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

        # Stage B: Shared Tensor Geometry Encoder Z_tensor (32ch at 80x80) + Affine Modulation
        self.tensor_enc = nn.Sequential(
            nn.Conv2d(
                self.cue_ch,
                self.tensor_ch,
                kernel_size=3,
                stride=2,
                padding=1,
                padding_mode="replicate",
                bias=False,
            ),
            nn.GroupNorm(gn_t, self.tensor_ch),
            nn.SiLU(inplace=True),
            nn.Conv2d(
                self.tensor_ch,
                self.tensor_ch,
                kernel_size=3,
                stride=1,
                padding=1,
                groups=self.tensor_ch,
                padding_mode="replicate",
                bias=False,
            ),
            nn.Conv2d(self.tensor_ch, self.tensor_ch, kernel_size=1, bias=False),
            nn.GroupNorm(gn_t, self.tensor_ch),
            nn.SiLU(inplace=True),
        )
        self.t_scale = nn.Conv2d(self.tensor_ch, self.c_n3, kernel_size=1, bias=True)
        self.t_shift = nn.Conv2d(self.tensor_ch, self.c_n3, kernel_size=1, bias=True)
        self.alpha_ts = nn.Parameter(torch.tensor(self.alpha_init))
        self.alpha_tb = nn.Parameter(torch.tensor(self.alpha_init))

        # Stage C: Z-Standardized Reliability-Gated Pearson Cross-Attention (Q=N3, K/V=P2_mod)
        # Cues: [e_n3, c_n3, m_n3, mx_n3, e_p2, c_p2, z_t_avg, p_glob_2ch, cues_7ch] = 16ch
        gate_in = 9 + self.cue_ch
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
        # Per-channel residual gate (matching S7's expressive per-channel IG-SCGA injection)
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
        self, p2_80: torch.Tensor, cues_80: torch.Tensor
    ) -> torch.Tensor:
        """Differentiable Weickert coherence-enhancing tangent diffusion + flat-noise damping."""
        dtype = p2_80.dtype
        z = self.aniso_down(p2_80)
        c_coh = cues_80[:, 0:1].to(dtype=dtype)
        cos2t = cues_80[:, 3:4].to(dtype=dtype)
        sin2t = cues_80[:, 4:5].to(dtype=dtype)
        n_iso = cues_80[:, 5:6].to(dtype=dtype)

        z_tan = self.aniso_filter(z, cos2t, sin2t)
        z_iso = F.avg_pool2d(F.pad(z, (1, 1, 1, 1), mode="replicate"), kernel_size=3, stride=1)

        # Tangent smoothing on coherent contours + isotropic denoising ONLY on flat noisy dark areas
        z_diff = z + c_coh * (z_tan - z) + (1.0 - c_coh) * n_iso * (z_iso - z)
        return p2_80 + self.alpha_aniso.to(dtype=dtype) * self.aniso_up(z_diff)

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

        # Stage A: Lossless PixelUnshuffle(2) -> 80x80 + Weickert Anisotropic Diffusion
        if p2_feat.shape[-2] == h * 2 and p2_feat.shape[-1] == w * 2:
            p2_unshuf = F.pixel_unshuffle(p2_feat, 2)
        else:
            p2_resized = F.interpolate(
                p2_feat, size=(h * 2, w * 2), mode="bilinear", align_corners=False
            )
            p2_unshuf = F.pixel_unshuffle(p2_resized, 2)

        p2_80 = self.p2_down(p2_unshuf)
        cues_80 = F.adaptive_avg_pool2d(cues_q, target_hw)
        p2_aniso = self._weickert_aniso_refine(p2_80, cues_80)

        # Stage B: Shared Tensor Geometry Encoder Z_tensor (32ch at 80x80) + Affine Modulation
        z_tensor = self.tensor_enc(cues_q.to(dtype=dtype))
        if z_tensor.shape[-2:] != target_hw:
            z_tensor = F.interpolate(z_tensor, size=target_hw, mode="bilinear", align_corners=False)

        p2_mod = p2_aniso * (
            1.0 + self.alpha_ts.to(dtype=dtype) * torch.tanh(self.t_scale(z_tensor))
        ) + self.alpha_tb.to(dtype=dtype) * self.t_shift(z_tensor)

        # Stage C: Z-Standardized Reliability-Gated Pearson Cross-Attention (Q=N3, K/V=P2_mod)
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
            zt_avg = z_tensor.float().mean(dim=1, keepdim=True)
            if p_global is not None:
                p_glob_80 = F.interpolate(
                    p_global.float(), size=target_hw, mode="bilinear", align_corners=False
                )
            else:
                p_glob_80 = torch.zeros((b, 2, h, w), device=n3_feat.device, dtype=torch.float32)

            raw_cues = torch.cat(
                (e_n3, c_n3, m_n3, mx_n3, e_p2, c_p2, zt_avg, p_glob_80, cues_80.float()),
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
        return n3_feat + self.alpha_p2.to(dtype=dtype) * out_attn, z_tensor


class ScaleTensorFusion(nn.Module):
    """
    TensorGuard Single-Scale Steerable Orientation Fusion Gate (BN-free).
    Refines `N4 (40x40)` and `N5 (20x20)` using 4-orientation steerable strip filtering
    (`0, 90, +45, -45` deg) guided by the pooled Structure Tensor orientation `(cos2t, sin2t)` and
    injects via a Task-Aligned unified multiplicative + additive spatial gate:
      `F_out = F * (1 + alpha_s * tanh(G)) + alpha_f * sigmoid(G) * Proj(P_steered)`.
    """

    def __init__(
        self,
        feat_ch: int,
        phys_ch: int = 32,
        cue_ch: int = 7,
        strip_kernel: int = 5,
        alpha_init: float = 0.1,
    ):
        super().__init__()
        self.is_new_module = True
        self.feat_ch = int(feat_ch)
        self.phys_ch = int(phys_ch)
        self.cue_ch = int(cue_ch)
        self.alpha_init = float(alpha_init)

        self.steerable = SteerableAnisoConv(self.phys_ch, kernel_size=strip_kernel)
        self.proj_out = nn.Conv2d(self.phys_ch, self.feat_ch, kernel_size=1, bias=True)

        # Input: [feat_avg, feat_max, p_steered_avg, p_global_2ch, cues_7ch] = 12ch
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
        phys_s: torch.Tensor,
        cues_q: torch.Tensor,
        p_global: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        target_hw = feat.shape[-2:]
        dtype = feat.dtype

        if phys_s.shape[-2:] != target_hw:
            phys_s = F.interpolate(phys_s, size=target_hw, mode="bilinear", align_corners=False)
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

        phys_s = phys_s.to(dtype=dtype)
        p_steered = self.steerable(phys_s, cues_s[:, 3:4], cues_s[:, 4:5])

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
    TensorGuard Pillar 4: Multi-Scale Steerable Structure-Tensor PAN Neck Adapter (~35K params, BN-free).
    Reuses `Z_tensor (32ch)` from `AnisotropicTensorP2Bridge` when `has_p2_tensor=True` (zero unused
    DDP parameters), and applies 4-orientation steerable fusion across `N4 (40x40)` and `N5 (20x20)`
    (plus `N3` when `include_n3=True`).
    """

    def __init__(
        self,
        neck_channels: Tuple[int, int, int] = (128, 256, 512),
        cue_ch: int = 7,
        phys_ch: int = 32,
        alpha_init: float = 0.1,
        include_n3: bool = False,
        has_p2_tensor: bool = False,
    ):
        super().__init__()
        self.is_new_module = True
        self.cue_ch = int(cue_ch)
        self.phys_ch = int(phys_ch)
        self.include_n3 = bool(include_n3)
        self.has_p2_tensor = bool(has_p2_tensor)
        gn = 8 if self.phys_ch % 8 == 0 else (4 if self.phys_ch % 4 == 0 else 1)

        self.enc_n3: Optional[nn.Module] = (
            None
            if self.has_p2_tensor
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

        self.gate_n3: Optional[ScaleTensorFusion] = (
            ScaleTensorFusion(
                feat_ch=neck_channels[0],
                phys_ch=self.phys_ch,
                cue_ch=self.cue_ch,
                alpha_init=alpha_init,
            )
            if self.include_n3
            else None
        )
        self.gate_n4 = ScaleTensorFusion(
            feat_ch=neck_channels[1],
            phys_ch=self.phys_ch,
            cue_ch=self.cue_ch,
            alpha_init=alpha_init,
        )
        self.gate_n5 = ScaleTensorFusion(
            feat_ch=neck_channels[2],
            phys_ch=self.phys_ch,
            cue_ch=self.cue_ch,
            alpha_init=alpha_init,
        )

    def reset_tensor_priors(self) -> None:
        if self.gate_n3 is not None:
            self.gate_n3.reset_tensor_priors()
        self.gate_n4.reset_tensor_priors()
        self.gate_n5.reset_tensor_priors()

    def build_pyramid(
        self,
        cues_q: torch.Tensor,
        dtype: torch.dtype,
        z_tensor: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        if z_tensor is not None:
            p80 = z_tensor.to(dtype=dtype)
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
    "StructureGuidedC2PSA",
    "AnisotropicTensorP2Bridge",
    "ScaleTensorFusion",
    "AnisotropicTensorPANNeck",
    "TensorStemBNAligner",
]
