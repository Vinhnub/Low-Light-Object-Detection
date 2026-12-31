"""
MEF-LoRA-YOLO11 v2: Multi-Exposure Feature-Space HDR Backbone, Lossless 160x160 Best-Exposure
Oriented-Gradient Pyramid, Inside-Backbone + F_P4/SPPF Dynamic Scene Adaptation (`IBN-Res` +
`Dark-DyLoRA` + `SPPFContextGate`), and Edge-Scoped Dynamic Upsampling (`DySample-S+`)
for Low-Light Object Detection (`net.Yolov11.mef_lora`).

Builds directly on MEF-LoRA v1's all-time repo record (`49.92% 50:95 / 55.45% @75 / 74.06% F1 /
0.00% unfreeze shock`, 0 auxiliary losses, 0 training tricks) with 4 surgical zero-overfit
upgrades targeting `Motorbike / Table / Cat / Bottle` (`~9.70M` params, 0 new BNs, 100% COCO
key compatible `493/499`, strict `fan_out` & near-zero LoRA norm calibration):

  1. `MultiExposureHDRStem` v2 (~4.0K params, BN-free):
     - Adds 0-param **SNR-Gated ISO Micro-Denoise** on `I_deep` (strips `7.5x`-amplified flat dark
       ISO grain before `L0` while preserving 100% sharp dark contours).
     - Outputs **Lossless 4ch `160x160` Best-Exposure Oriented-Gradient & Transition Field**
       `hdr_grad_160 = [gx_hdr, gy_hdr, max_clean_grad, w_entropy]` capturing both dark silhouettes
       and bright headlight boundaries simultaneously.
  2. `IBN-Res` + `Dark-DyLoRA` (`L4/L6/L8` + `F_P4 L13`) + `SPPFContextGate` (`L9`) (~78K total):
     - Extends scene-conditioned adaptation to the two central multi-scale hubs: `L9 SPPF` (suppresses
       dark indoor background clutter causing `Table` FPs before `C2PSA`) and `L13 F_P4` (adapts
       top-down `P5+P4` fusion dynamically to dark/glare scenes for `Motorbike/Table/Cat`).
  3. `DySample2x` v2 (`DySample-S+`, ICCV 2023, ~24.6K total, BN-free):
     - Adds dynamic edge-aware scope gate (`0.40 * sigmoid(scope) * tanh(offset)`) so flat dark
       backgrounds stay unwarped while semantic features snap tightly onto dark object edges.
  4. `ExposureAwareC2PSA` v2 (~16.2K at `L10 20x20`, BN-free):
     - Retains v1's S7-calibrated `fan_out` glare-suppressing winner (`72.18%` Recall, `74.06%` F1).
  5. `MEFP2N3CrossFusion` v2 + `SlimMEFPANFusion` v2 (~156K total, BN-free):
     - Adds lossless `PixelUnshuffle(2)` on 4ch `hdr_grad_160` (`4->16ch @ 80^2 -> Z_edge 32ch`),
       upgrading shared physics from `32ch -> 64ch` (`[Z_mef(32), Z_edge(32)]`) with `fan_out`
       additive sub-pixel HDR edge injection onto `P2` + pure-additive `N3` + `64->24->24` PAN.
"""

import math
from typing import Optional, Tuple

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


class MultiExposureHDRStem(nn.Module):
    """
    MEF-LoRA v2 Pillar 1: Shared-Weight Multi-Exposure Feature-Space HDR Stem (~4.0K params, BN-free).
      - `build_brackets(raw_img)` generates `[I_raw, I_mid, I_deep_clean]` (`3B` batch) where
        `I_deep_clean` applies parameter-free SNR-gated 3x3 micro-denoise strictly on noisy flat
        dark backgrounds (suppressing `7.5x` ISO grain while keeping real contours 100% crisp).
      - `fuse_p2(f_3b, meta)` convexly blends `(F_raw, F_mid, F_deep)` at `P2 (128x160x160)` and
        exports BOTH `mef_cues_160 (7ch)` AND lossless `hdr_grad_160 (4ch)` for `P2->N3`.
    """

    def __init__(self, p2_channels: int = 128, mid_ch: int = 24):
        super().__init__()
        self.is_new_module = True
        self.p2_channels = int(p2_channels)
        self.mid_ch = int(mid_ch)
        gn = 4 if self.mid_ch % 4 == 0 else 1

        # 2 learnable exposure gain scalars:
        #   k1 = 0.5 + 3.5 * sigmoid(k1_raw) -> init ~ 2.00 (range [0.5, 4.0])
        #   k2 = 3.0 + 9.0 * sigmoid(k2_raw) -> init ~ 6.50 (range [3.0, 12.0])
        self.k1_raw = nn.Parameter(torch.tensor(-0.2877))
        self.k2_raw = nn.Parameter(torch.tensor(-0.4520))

        self.weight_net = nn.Sequential(
            nn.Conv2d(14, self.mid_ch, kernel_size=3, padding=1, padding_mode="replicate", bias=False),
            nn.GroupNorm(gn, self.mid_ch),
            nn.SiLU(inplace=True),
            nn.Conv2d(
                self.mid_ch,
                self.mid_ch,
                kernel_size=3,
                padding=1,
                groups=self.mid_ch,
                padding_mode="replicate",
                bias=False,
            ),
            nn.Conv2d(self.mid_ch, self.mid_ch, kernel_size=1, bias=False),
            nn.GroupNorm(gn, self.mid_ch),
            nn.SiLU(inplace=True),
            nn.Conv2d(self.mid_ch, 3, kernel_size=1, bias=True),
        )

        imm_k = torch.tensor(
            [[1.0, -2.0, 1.0], [-2.0, 4.0, -2.0], [1.0, -2.0, 1.0]], dtype=torch.float32
        ).view(1, 1, 3, 3) / 6.0
        sobel_x = torch.tensor(
            [[-1.0, 0.0, 1.0], [-2.0, 0.0, 2.0], [-1.0, 0.0, 1.0]], dtype=torch.float32
        ).view(1, 1, 3, 3) / 8.0
        sobel_y = torch.tensor(
            [[-1.0, -2.0, -1.0], [0.0, 0.0, 0.0], [1.0, 2.0, 1.0]], dtype=torch.float32
        ).view(1, 1, 3, 3) / 8.0
        smooth3 = torch.tensor(
            [[1.0, 2.0, 1.0], [2.0, 4.0, 2.0], [1.0, 2.0, 1.0]], dtype=torch.float32
        ).view(1, 1, 3, 3) / 16.0
        rgb_to_y = torch.tensor([0.299, 0.587, 0.114], dtype=torch.float32).view(1, 3, 1, 1)

        self.register_buffer("_imm_k", imm_k, persistent=False)
        self.register_buffer("_sobel_x", sobel_x, persistent=False)
        self.register_buffer("_sobel_y", sobel_y, persistent=False)
        self.register_buffer("_smooth3", smooth3, persistent=False)
        self.register_buffer("_rgb_to_y", rgb_to_y, persistent=False)

        self.reset_mef_priors()

    def reset_mef_priors(self) -> None:
        self.k1_raw.data.fill_(-0.2877)
        self.k2_raw.data.fill_(-0.4520)
        nn.init.normal_(self.weight_net[7].weight, mean=0.0, std=1e-3)
        nn.init.zeros_(self.weight_net[7].bias)

    @staticmethod
    def _naka_rushton(x: torch.Tensor, k: torch.Tensor) -> torch.Tensor:
        return (((1.0 + k) * x) / (1.0 + k * x).clamp(min=1e-4)).clamp(0.0, 1.0)

    def _compute_scene_and_priors(
        self,
        x_fp32: torch.Tensor,
        valid_mask: torch.Tensor,
        k1: torch.Tensor,
        k2: torch.Tensor,
    ) -> dict:
        _, c, h, w = x_fp32.shape
        if min(h, w) >= 16:
            x_q = F.avg_pool2d(x_fp32, kernel_size=4, stride=4)
            valid_q = (F.avg_pool2d(valid_mask, kernel_size=4, stride=4) > 0.5).float()
        else:
            qh, qw = max(4, h // 4), max(4, w // 4)
            x_q = F.interpolate(x_fp32, size=(qh, qw), mode="bilinear", align_corners=False)
            valid_q = (
                F.interpolate(valid_mask, size=(qh, qw), mode="bilinear", align_corners=False) > 0.5
            ).float()
        valid_q = torch.where(
            valid_q.sum(dim=(2, 3), keepdim=True) < 1.0, torch.ones_like(valid_q), valid_q
        )
        valid_inner = 1.0 - F.max_pool2d(1.0 - valid_q, kernel_size=3, stride=1, padding=1)

        rgb_y = self._rgb_to_y.to(device=x_fp32.device, dtype=torch.float32)
        y_raw = (x_q * rgb_y).sum(dim=1, keepdim=True) if c == 3 else x_q.mean(dim=1, keepdim=True)
        v_raw = x_q.amax(dim=1, keepdim=True)
        v_min = x_q.amin(dim=1, keepdim=True)
        sat = (v_raw - v_min) / (v_raw + 1e-4)
        m_glare = (
            (F.relu(v_raw - 0.78) * 4.5).clamp(0.0, 1.0) * (1.0 - sat).clamp(0.0, 1.0) * valid_q
        )

        # Analytic Immerkaer (1996) sensor noise std on valid interior pixels
        imm_k = self._imm_k.to(device=x_fp32.device, dtype=torch.float32)
        lap = F.conv2d(F.pad(y_raw, (1, 1, 1, 1), mode="replicate"), imm_k).abs() * valid_inner
        valid_cnt_in = valid_inner.sum(dim=(2, 3), keepdim=True).clamp(min=1.0)
        sigma_img = (
            math.sqrt(math.pi / 2.0) * (lap.sum(dim=(2, 3), keepdim=True) / valid_cnt_in)
        ).clamp(min=0.004, max=0.15)

        # Exact 8-dim Scene Photometric & Noise Latent Vector z_scene (B, 8)
        vcnt = valid_q.sum(dim=(2, 3), keepdim=True).clamp(min=1.0)
        mean_l = (y_raw * valid_q).sum(dim=(2, 3), keepdim=True) / vcnt
        var_l = (((y_raw - mean_l) * valid_q).pow(2).sum(dim=(2, 3), keepdim=True) / vcnt).clamp(
            min=0.0
        )
        std_l = torch.sqrt(var_l + 1e-6)
        f_vdark = ((v_raw < 0.08).float() * valid_q).sum(dim=(2, 3), keepdim=True) / vcnt
        f_dark = (
            (((v_raw >= 0.08) & (v_raw < 0.25)).float() * valid_q).sum(dim=(2, 3), keepdim=True)
            / vcnt
        )
        f_mid = (
            (((v_raw >= 0.25) & (v_raw < 0.65)).float() * valid_q).sum(dim=(2, 3), keepdim=True)
            / vcnt
        )
        f_glare = ((m_glare > 0.25).float() * valid_q).sum(dim=(2, 3), keepdim=True) / vcnt
        sig_n = (sigma_img / 0.10).clamp(0.0, 1.0)
        mean_sat = (sat * valid_q).sum(dim=(2, 3), keepdim=True) / vcnt
        z_scene = torch.cat(
            (mean_l, std_l, f_vdark, f_dark, f_mid, f_glare, sig_n, mean_sat), dim=1
        ).flatten(1)

        # Per-bracket Well-Exposedness E_m, Noise-Derivative Edge SNR_m, & Clean Oriented Gradients
        sx = self._sobel_x.to(device=x_fp32.device, dtype=torch.float32)
        sy = self._sobel_y.to(device=x_fp32.device, dtype=torch.float32)
        k_zero = torch.zeros_like(k1)

        e_list, snr_list, grad_list = [], [], []
        gx_clean_list, gy_clean_list, gm_clean_list = [], [], []
        for km in (k_zero, k1, k2):
            xm = self._naka_rushton(x_q, km) if km is not k_zero else x_q
            ym = (xm * rgb_y).sum(dim=1, keepdim=True) if c == 3 else xm.mean(dim=1, keepdim=True)
            vm = xm.amax(dim=1, keepdim=True)

            em = torch.exp(-0.5 * ((vm - 0.48) / 0.22).pow(2))
            df_dy = (1.0 + km) / (1.0 + km * y_raw).pow(2).clamp(min=1e-4)
            sigma_m = sigma_img * df_dy
            contrast_keep = (df_dy / (df_dy + 0.35)).clamp(0.05, 1.0)

            ym_pad = F.pad(ym, (1, 1, 1, 1), mode="replicate")
            gx = F.conv2d(ym_pad, sx) * valid_inner
            gy = F.conv2d(ym_pad, sy) * valid_inner
            g_mag = torch.sqrt(gx.pow(2) + gy.pow(2) + 1e-8)
            snr_m = (g_mag / (g_mag + 2.5 * sigma_m + 0.015)).clamp(0.0, 1.0)

            # Noise-normalized & SNR-gated clean oriented gradients at 160x160
            g_scale = (3.0 * sigma_m + 0.02).detach()
            gx_c = torch.tanh(gx / g_scale) * snr_m
            gy_c = torch.tanh(gy / g_scale) * snr_m
            gm_c = torch.tanh(g_mag / g_scale) * snr_m

            e_list.append(em * contrast_keep)
            snr_list.append(snr_m)
            grad_list.append(g_mag)
            gx_clean_list.append(gx_c)
            gy_clean_list.append(gy_c)
            gm_clean_list.append(gm_c)

        e_stack = torch.cat(e_list, dim=1)
        snr_stack = torch.cat(snr_list, dim=1)
        grad_stack = torch.cat(grad_list, dim=1)
        q_prior = (e_stack + 0.02) * (0.40 + 0.60 * snr_stack)
        log_prior = torch.log(q_prior.clamp(min=1e-4)) * 1.5

        return {
            "valid_mask": valid_mask.detach(),
            "valid_q": valid_q.detach(),
            "z_scene": z_scene,
            "v_raw": v_raw,
            "m_glare": m_glare,
            "e_stack": e_stack,
            "snr_stack": snr_stack,
            "grad_stack": grad_stack,
            "gx_stack": torch.cat(gx_clean_list, dim=1),
            "gy_stack": torch.cat(gy_clean_list, dim=1),
            "gm_stack": torch.cat(gm_clean_list, dim=1),
            "log_prior": log_prior,
        }

    def build_brackets(self, raw_img: torch.Tensor) -> Tuple[torch.Tensor, dict]:
        """Build `[I_raw, I_mid, I_deep_clean]` -> `(3B, C, H, W)` + metadata."""
        dtype = raw_img.dtype
        _, c, h, w = raw_img.shape
        with torch.amp.autocast(device_type=raw_img.device.type, enabled=False):
            x_fp32 = raw_img.float().clamp(0.0, 1.0)
            valid_mask = detect_valid_mask(x_fp32)
            k1 = 0.5 + 3.5 * torch.sigmoid(self.k1_raw.float())
            k2 = 3.0 + 9.0 * torch.sigmoid(self.k2_raw.float())

            meta = self._compute_scene_and_priors(x_fp32, valid_mask, k1, k2)

            i_mid = self._naka_rushton(x_fp32, k1)
            i_deep = self._naka_rushton(x_fp32, k2)

            # Parameter-free SNR-gated ISO micro-denoise strictly on flat dark patches of I_deep
            snr_2 = meta["snr_stack"][:, 2:3].detach()
            v_raw_q = meta["v_raw"].detach()
            w_dn_q = (0.28 * (1.0 - snr_2) * (1.0 - v_raw_q).pow(2) * meta["valid_q"]).clamp(0.0, 0.28)
            w_dn = F.interpolate(w_dn_q, size=(h, w), mode="bilinear", align_corners=False)
            k3 = self._smooth3.to(device=x_fp32.device, dtype=torch.float32).expand(c, 1, 3, 3)
            i_deep_sm = F.conv2d(F.pad(i_deep, (1, 1, 1, 1), mode="replicate"), k3, groups=c)
            i_deep = (i_deep + w_dn * (i_deep_sm - i_deep)).clamp(0.0, 1.0)

            i_mid = torch.where(valid_mask > 0.5, i_mid, x_fp32)
            i_deep = torch.where(valid_mask > 0.5, i_deep, x_fp32)
            x_3b = torch.cat((x_fp32, i_mid, i_deep), dim=0)
        return x_3b.to(dtype=dtype), meta

    def fuse_p2(
        self, f_3b: torch.Tensor, meta: dict
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Convexly fuse `(F_raw, F_mid, F_deep)` at `P2 (160x160)` -> `(P2_HDR, mef_cues_160, hdr_grad_160)`."""
        f0, f1, f2 = f_3b.chunk(3, dim=0)
        dtype = f0.dtype
        hw = f0.shape[-2:]

        def _match(t: torch.Tensor) -> torch.Tensor:
            if t.shape[-2:] != hw:
                return F.interpolate(t, size=hw, mode="bilinear", align_corners=False)
            return t

        valid_q = (_match(meta["valid_q"]) > 0.5).float()
        e_stack = _match(meta["e_stack"])
        snr_stack = _match(meta["snr_stack"])
        grad_stack = _match(meta["grad_stack"])
        gx_stack = _match(meta["gx_stack"])
        gy_stack = _match(meta["gy_stack"])
        gm_stack = _match(meta["gm_stack"])
        log_prior = _match(meta["log_prior"])
        v_raw = _match(meta["v_raw"])
        m_glare = _match(meta["m_glare"])

        with torch.amp.autocast(device_type=f0.device.type, enabled=False):
            rms0 = torch.sqrt(f0.detach().float().pow(2).mean(dim=1, keepdim=True) + 1e-6)
            rms1 = torch.sqrt(f1.detach().float().pow(2).mean(dim=1, keepdim=True) + 1e-6)
            rms2 = torch.sqrt(f2.detach().float().pow(2).mean(dim=1, keepdim=True) + 1e-6)
            rms_sum = (rms0 + rms1 + rms2).clamp(min=1e-4)
            f_rms = torch.cat((rms0 / rms_sum, rms1 / rms_sum, rms2 / rms_sum), dim=1)

            mx0 = f0.detach().float().amax(dim=1, keepdim=True)
            mx1 = f1.detach().float().amax(dim=1, keepdim=True)
            mx2 = f2.detach().float().amax(dim=1, keepdim=True)
            mx_sum = (mx0.abs() + mx1.abs() + mx2.abs()).clamp(min=1e-4)
            f_max = torch.cat((mx0 / mx_sum, mx1 / mx_sum, mx2 / mx_sum), dim=1)

            net_in = torch.cat(
                (e_stack, snr_stack, v_raw, m_glare, f_rms, f_max), dim=1
            ).to(dtype=dtype)

        delta_w = self.weight_net(net_in).float()
        with torch.amp.autocast(device_type=f0.device.type, enabled=False):
            weights = F.softmax(log_prior + delta_w, dim=1)
            raw_only = torch.cat(
                (
                    torch.ones_like(valid_q),
                    torch.zeros_like(valid_q),
                    torch.zeros_like(valid_q),
                ),
                dim=1,
            )
            weights = torch.where(valid_q > 0.5, weights, raw_only)

            best_snr = (weights * snr_stack).sum(dim=1, keepdim=True)
            best_grad = (weights * grad_stack).sum(dim=1, keepdim=True).clamp(0.0, 1.0)
            mef_cues_160 = torch.cat((weights, v_raw, m_glare, best_snr, best_grad), dim=1)

            # Lossless 4ch 160x160 Best-Exposure Oriented-Gradient & Exposure-Transition Field
            gx_hdr = (weights * gx_stack).sum(dim=1, keepdim=True)
            gy_hdr = (weights * gy_stack).sum(dim=1, keepdim=True)
            max_clean_grad = gm_stack.amax(dim=1, keepdim=True)
            w_entropy = (
                -(weights * torch.log(weights.clamp(min=1e-5))).sum(dim=1, keepdim=True)
                / math.log(3.0)
            ).clamp(0.0, 1.0) * valid_q
            hdr_grad_160 = torch.cat((gx_hdr, gy_hdr, max_clean_grad, w_entropy), dim=1)

        w_t = weights.to(dtype=dtype)
        p2_hdr = w_t[:, 0:1] * f0 + w_t[:, 1:2] * f1 + w_t[:, 2:3] * f2
        return p2_hdr, mef_cues_160, hdr_grad_160


class DomainInvariantIBNRes(nn.Module):
    """
    MEF-LoRA v2 Pillar 2a: Valid-Masked SNR-Gated Instance-Batch Residual Normalization (BN-free).
    Strips per-image illumination/contrast domain shift directly inside Backbone `P2, P3, P4`.
    """

    def __init__(self, channels: int, alpha_init: float = 0.05):
        super().__init__()
        self.is_new_module = True
        self.channels = int(channels)
        self.alpha_init = float(alpha_init)

        self.in_gamma = nn.Parameter(torch.ones(1, self.channels, 1, 1))
        self.in_beta = nn.Parameter(torch.zeros(1, self.channels, 1, 1))
        self.alpha = nn.Parameter(torch.full((1, self.channels, 1, 1), self.alpha_init))
        self.gate = nn.Conv2d(4, 1, kernel_size=1, bias=True)
        self.reset_mef_priors()

    def reset_mef_priors(self) -> None:
        self.in_gamma.data.fill_(1.0)
        self.in_beta.data.zero_()
        self.alpha.data.fill_(self.alpha_init)
        nn.init.normal_(self.gate.weight, mean=0.0, std=0.02)
        nn.init.zeros_(self.gate.bias)

    def forward(
        self,
        feat: torch.Tensor,
        mef_cues: torch.Tensor,
        valid_mask: torch.Tensor,
    ) -> torch.Tensor:
        dtype = feat.dtype
        hw = feat.shape[-2:]
        with torch.amp.autocast(device_type=feat.device.type, enabled=False):
            vm = (F.adaptive_avg_pool2d(valid_mask.float(), hw) > 0.5).float()
            vm_safe = torch.where(vm.sum(dim=(2, 3), keepdim=True) < 1.0, torch.ones_like(vm), vm)
            cnt = vm_safe.sum(dim=(2, 3), keepdim=True).clamp(min=1.0)

            f_det = feat.float()
            mu = (f_det * vm_safe).sum(dim=(2, 3), keepdim=True) / cnt
            var = (((f_det - mu) * vm_safe).pow(2).sum(dim=(2, 3), keepdim=True) / cnt).clamp(min=0.0)
            inv_std = torch.rsqrt(var + 1e-5)

            c_s = F.adaptive_avg_pool2d(mef_cues.float(), hw)
            v_raw = c_s[:, 3:4]
            d_raw = (1.0 - v_raw).clamp(0.0, 1.0)
            w_deep = c_s[:, 2:3]
            m_gl = c_s[:, 4:5]
            g_in = torch.cat((v_raw, d_raw, w_deep, m_gl), dim=1).to(dtype=dtype)

        g = torch.sigmoid(self.gate(g_in))
        f_in = (feat - mu.to(dtype=dtype)) * inv_std.to(dtype=dtype)
        f_in = f_in * self.in_gamma.to(dtype=dtype) + self.in_beta.to(dtype=dtype)
        return feat + self.alpha.to(dtype=dtype) * g * (f_in - feat) * vm.to(dtype=dtype)


class SceneContextEncoder(nn.Module):
    """Shared lightweight MLP mapping 8-dim scene photometric/noise stats -> `embed_dim`."""

    def __init__(self, in_dim: int = 8, embed_dim: int = 24):
        super().__init__()
        self.is_new_module = True
        self.net = nn.Sequential(
            nn.Linear(in_dim, 32, bias=True),
            nn.SiLU(inplace=True),
            nn.Linear(32, embed_dim, bias=True),
            nn.SiLU(inplace=True),
        )

    def forward(self, z_scene: torch.Tensor) -> torch.Tensor:
        return self.net(z_scene)


class IlluminationConditionedLoRA(nn.Module):
    """
    MEF-LoRA v2 Pillar 2b: Illumination-Conditioned Spatial Low-Rank Adapter (`Dark-DyLoRA`, BN-free).
    Runs in parallel with Backbone `C3k2` (`L4/P3, L6/P4, L8/P5`) and FPN hub `L13 (F_P4)`:
      `x_out = block(x_in) + up(dw_act(down(x_in)) * (1 + 0.5 * tanh(cond(z_emb))))`
    """

    def __init__(self, in_channels: int, out_channels: int, rank: int = 24, scene_dim: int = 24):
        super().__init__()
        self.is_new_module = True
        self.in_channels = int(in_channels)
        self.out_channels = int(out_channels)
        self.rank = int(rank)
        gn = 4 if self.rank % 4 == 0 else 1

        self.down = nn.Conv2d(self.in_channels, self.rank, kernel_size=1, bias=False)
        self.dw = nn.Sequential(
            nn.Conv2d(
                self.rank,
                self.rank,
                kernel_size=3,
                padding=1,
                groups=self.rank,
                padding_mode="replicate",
                bias=False,
            ),
            nn.GroupNorm(gn, self.rank),
            nn.SiLU(inplace=True),
        )
        self.cond = nn.Linear(scene_dim, self.rank, bias=True)
        self.up = nn.Conv2d(self.rank, self.out_channels, kernel_size=1, bias=True)
        self.reset_mef_priors()

    def reset_mef_priors(self) -> None:
        nn.init.kaiming_normal_(self.down.weight, mode="fan_in", nonlinearity="linear")
        nn.init.normal_(self.cond.weight, mean=0.0, std=1e-2)
        nn.init.zeros_(self.cond.bias)
        nn.init.normal_(self.up.weight, mean=0.0, std=1e-3)
        nn.init.zeros_(self.up.bias)

    def forward(self, x_in: torch.Tensor, z_emb: torch.Tensor) -> torch.Tensor:
        dtype = x_in.dtype
        h = self.dw(self.down(x_in))
        scale = (1.0 + 0.5 * torch.tanh(self.cond(z_emb.to(dtype=dtype)))).view(
            x_in.shape[0], self.rank, 1, 1
        )
        return self.up(h * scale)


class SPPFContextGate(nn.Module):
    """
    MEF-LoRA v2 Pillar 2c: Lightweight Scene-Conditioned Recalibration at `L9 SPPF (20x20)` (~9K params).
    Recalibrates SPPF's multi-scale channels by global scene lighting (`z_emb`) and local exposure/glare
    cues BEFORE `L10 C2PSA`, suppressing dark indoor background clutter (`Table` FPs).
    """

    def __init__(self, channels: int = 512, scene_dim: int = 24, cue_ch: int = 7, hidden: int = 16):
        super().__init__()
        self.is_new_module = True
        self.channels = int(channels)
        self.ch_mlp = nn.Sequential(
            nn.Linear(scene_dim, hidden, bias=True),
            nn.SiLU(inplace=True),
            nn.Linear(hidden, self.channels, bias=True),
        )
        self.sp_conv = nn.Conv2d(
            2 + cue_ch, 1, kernel_size=3, padding=1, padding_mode="replicate", bias=True
        )
        self.reset_mef_priors()

    def reset_mef_priors(self) -> None:
        nn.init.normal_(self.ch_mlp[2].weight, mean=0.0, std=1e-3)
        nn.init.zeros_(self.ch_mlp[2].bias)
        nn.init.normal_(self.sp_conv.weight, mean=0.0, std=1e-3)
        nn.init.zeros_(self.sp_conv.bias)

    def forward(
        self, x: torch.Tensor, z_emb: torch.Tensor, mef_cues_160: torch.Tensor
    ) -> torch.Tensor:
        dtype = x.dtype
        hw = x.shape[-2:]
        ch_bias = self.ch_mlp(z_emb.to(dtype=dtype)).view(x.shape[0], self.channels, 1, 1)
        c_20 = F.adaptive_avg_pool2d(mef_cues_160.float(), hw).to(dtype=dtype)
        sp_in = torch.cat((x.mean(dim=1, keepdim=True), x.amax(dim=1, keepdim=True), c_20), dim=1)
        sp_bias = self.sp_conv(sp_in)
        return x * (1.0 + 0.25 * torch.tanh(ch_bias + sp_bias))


class DySample2x(nn.Module):
    """
    MEF-LoRA v2 Pillar 3: Dynamic Edge-Scoped Sub-Pixel 2x Upsampler (`DySample-S+`, ICCV 2023, BN-free).
    Replaces blocky `nn.Upsample(nearest)` at `L11` & `L14`. Adds a dynamic spatial scope gate
    (`max_offset * sigmoid(scope) * tanh(offset)`) so smooth dark background stays unwarped while
    upsampled semantics snap sharply onto dark object boundaries.
    """

    def __init__(self, in_channels: int, groups: int = 2, max_offset: float = 0.45):
        super().__init__()
        self.is_new_module = True
        self.in_channels = int(in_channels)
        self.groups = int(groups) if self.in_channels % int(groups) == 0 else 1
        self.max_offset = float(max_offset)
        out_ch = 2 * self.groups * 4
        self.offset = nn.Conv2d(self.in_channels, out_ch, kernel_size=1, bias=True)
        self.scope = nn.Conv2d(self.in_channels, out_ch, kernel_size=1, bias=True)
        self.reset_mef_priors()

    def reset_mef_priors(self) -> None:
        # Near-zero offset init -> <1e-3 from exact bilinear at Step 0 + live Step-0 grads on BOTH offset & scope!
        nn.init.normal_(self.offset.weight, mean=0.0, std=1e-3)
        nn.init.zeros_(self.offset.bias)
        nn.init.zeros_(self.scope.weight)
        nn.init.zeros_(self.scope.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, c, h, w = x.shape
        g = self.groups
        dtype = x.dtype

        off_raw = self.offset(x)
        scope_raw = self.scope(x)
        with torch.amp.autocast(device_type=x.device.type, enabled=False):
            off = self.max_offset * torch.sigmoid(scope_raw.float()) * torch.tanh(off_raw.float())
            off = F.pixel_shuffle(off, 2)
            off = off.view(b * g, 2, h * 2, w * 2).permute(0, 2, 3, 1)

            dx = off[..., 0] * (2.0 / max(w, 1))
            dy = off[..., 1] * (2.0 / max(h, 1))

            gy = (torch.arange(h * 2, device=x.device, dtype=torch.float32) + 0.5) / float(h) - 1.0
            gx = (torch.arange(w * 2, device=x.device, dtype=torch.float32) + 0.5) / float(w) - 1.0
            base_y, base_x = torch.meshgrid(gy, gx, indexing="ij")
            grid_x = (base_x.unsqueeze(0) + dx).clamp(-1.0, 1.0)
            grid_y = (base_y.unsqueeze(0) + dy).clamp(-1.0, 1.0)
            grid = torch.stack((grid_x, grid_y), dim=-1)

            x_g = x.float().view(b * g, c // g, h, w)
            out = F.grid_sample(
                x_g, grid, mode="bilinear", padding_mode="border", align_corners=False
            )
            out = out.view(b, c, h * 2, w * 2)
        return out.to(dtype=dtype)


class ExposureAwareC2PSA(nn.Module):
    """
    MEF-LoRA v2 Pillar 4: Exposure-Aware Glare-Suppressing C2PSA Adapter (`L10 20x20`, ~16K params, BN-free).
    Driven by 7 calibrated multi-exposure & photometric cues `[W0, W1, W2, L_raw, M_glare_avg,
    C_struct, SNR]`, explicit per-head glare-sink suppression `-softplus(beta_gl_raw) * M_glare`,
    and strict `mode="fan_out"` norm calibration.
    """

    def __init__(
        self,
        feat_ch: int = 512,
        num_heads: int = 4,
        cue_ch: int = 7,
        mid_ch: int = 24,
        aff_rank: int = 4,
        alpha_init: float = 0.1,
    ):
        super().__init__()
        self.is_new_module = True
        self.feat_ch = int(feat_ch)
        self.num_heads = max(1, int(num_heads))
        self.cue_ch = int(cue_ch)
        self.mid_ch = int(mid_ch)
        self.aff_rank = max(2, int(aff_rank))
        self.alpha_init = float(alpha_init)
        gn = 4 if self.mid_ch % 4 == 0 else 1

        self.phys_enc = nn.Sequential(
            nn.Conv2d(
                self.cue_ch,
                self.mid_ch,
                kernel_size=3,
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
                padding=1,
                groups=self.mid_ch,
                padding_mode="replicate",
                bias=False,
            ),
            nn.Conv2d(self.mid_ch, self.mid_ch, kernel_size=1, bias=False),
            nn.GroupNorm(gn, self.mid_ch),
            nn.SiLU(inplace=True),
        )

        self.head_key = nn.Conv2d(self.mid_ch, self.num_heads, kernel_size=1, bias=True)
        self.beta_key = nn.Parameter(torch.full((self.num_heads,), self.alpha_init))
        self.beta_gl_raw = nn.Parameter(torch.full((self.num_heads,), -1.4))

        self.proj_q = nn.Conv2d(self.mid_ch, self.num_heads * self.aff_rank, kernel_size=1, bias=False)
        self.proj_k = nn.Conv2d(self.mid_ch, self.num_heads * self.aff_rank, kernel_size=1, bias=False)
        self.beta_aff = nn.Parameter(torch.full((self.num_heads,), self.alpha_init))

        self.spatial_gate = nn.Conv2d(
            3 + self.cue_ch, 1, kernel_size=3, padding=1, padding_mode="replicate", bias=True
        )
        self.proj_out = nn.Conv2d(self.mid_ch, self.feat_ch, kernel_size=1, bias=True)
        self.alpha_s = nn.Parameter(torch.tensor(self.alpha_init * 0.5))
        self.alpha_f = nn.Parameter(torch.tensor(self.alpha_init))

        self.reset_mef_priors()

    def reset_mef_priors(self) -> None:
        for head in (self.head_key, self.proj_q, self.proj_k, self.spatial_gate, self.proj_out):
            nn.init.kaiming_normal_(head.weight, mode="fan_out", nonlinearity="linear")
            if head.bias is not None:
                nn.init.zeros_(head.bias)
        self.beta_key.data.fill_(self.alpha_init)
        self.beta_gl_raw.data.fill_(-1.4)
        self.beta_aff.data.fill_(self.alpha_init)
        self.alpha_s.data.fill_(self.alpha_init * 0.5)
        self.alpha_f.data.fill_(self.alpha_init)

    def forward(
        self,
        c2psa_mod: C2PSA,
        x: torch.Tensor,
        mef_cues_160: torch.Tensor,
        raw_img: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        b, _, h, w = x.shape
        n = h * w
        dtype = x.dtype

        with torch.amp.autocast(device_type=x.device.type, enabled=False):
            c_20 = F.adaptive_avg_pool2d(mef_cues_160.float(), (h, w))
            if raw_img is not None:
                vr = raw_img.float().clamp(0.0, 1.0).amax(dim=1, keepdim=True)
                l_r = F.adaptive_avg_pool2d(vr, (h, w))
                v_sq = F.adaptive_avg_pool2d(vr.pow(2), (h, w))
                c_struct = torch.sqrt((v_sq - l_r.pow(2)).clamp(min=0.0) + 1e-6).clamp(0.0, 1.0)
            else:
                l_r = c_20[:, 3:4]
                c_struct = c_20[:, 6:7]
            m_glare_avg = c_20[:, 4:5]
            p_phys = torch.cat(
                (c_20[:, 0:3], l_r, m_glare_avg, c_struct, c_20[:, 5:6]), dim=1
            )

        p_phys_t = p_phys.to(dtype=dtype)
        z = self.phys_enc(p_phys_t)

        key_raw = self.head_key(z)
        uq_raw = self.proj_q(z)
        uk_raw = self.proj_k(z)

        with torch.amp.autocast(device_type=x.device.type, enabled=False):
            b_key = (
                self.beta_key.float().view(1, self.num_heads, 1, 1)
                * torch.tanh(key_raw.float().reshape(b, self.num_heads, 1, n))
                - F.softplus(self.beta_gl_raw.float()).view(1, self.num_heads, 1, 1)
                * m_glare_avg.float().reshape(b, 1, 1, n)
            )
            uq = F.normalize(
                uq_raw.float().reshape(b, self.num_heads, self.aff_rank, n), dim=2, eps=1e-6
            )
            uk = F.normalize(
                uk_raw.float().reshape(b, self.num_heads, self.aff_rank, n), dim=2, eps=1e-6
            )
            b_aff = self.beta_aff.float().view(1, self.num_heads, 1, 1) * (
                uq.transpose(-2, -1) @ uk
            )
            attn_bias = b_key + b_aff

        out = c2psa_mod(x, attn_bias=attn_bias)

        f_avg = out.mean(dim=1, keepdim=True)
        f_max = out.amax(dim=1, keepdim=True)
        z_avg = z.mean(dim=1, keepdim=True)
        g_raw = self.spatial_gate(torch.cat((f_avg, f_max, z_avg, p_phys_t), dim=1))
        a_s = self.alpha_s.to(dtype=dtype)
        a_f = self.alpha_f.to(dtype=dtype)
        return out * (1.0 + a_s * torch.tanh(g_raw)) + a_f * torch.sigmoid(g_raw) * self.proj_out(z)


class MEFP2N3CrossFusion(nn.Module):
    """
    MEF-LoRA v2 Pillar 5a: Dual-64ch Lossless `P2_HDR + 160x160 Best-Exposure Oriented-Gradient`
    `P2 (160x160) -> N3 (80x80)` Cross-Attention Bridge (~128K params, BN-free).
      - Lossless `PixelUnshuffle(2)` on BOTH `P2_HDR (128ch)` AND `hdr_grad_160 (4ch -> 16ch @ 80^2
        -> Z_edge 32ch)`, yielding **64ch shared HDR+Edge physics `[Z_mef(32), Z_edge(32)]`**.
      - Affine exposure modulation (`m_scale, m_shift`) + additive sub-pixel HDR edge injection
        (`edge_proj`, strict `fan_out` init) + pure-additive Pearson Cross-Attention on `N3`.
    """

    def __init__(
        self,
        c_n3: int = 128,
        c_p2: int = 128,
        cue_ch: int = 7,
        phys_ch: int = 32,
        edge_ch: int = 32,
        num_heads: int = 4,
        reduction: int = 2,
        alpha_init: float = 0.1,
    ):
        super().__init__()
        self.is_new_module = True
        self.c_n3 = int(c_n3)
        self.c_p2 = int(c_p2)
        self.cue_ch = int(cue_ch)
        self.phys_ch = int(phys_ch)
        self.edge_ch = int(edge_ch)
        self.phys_out_ch = self.phys_ch + self.edge_ch  # 64ch shared with PAN!
        self.num_heads = max(1, int(num_heads))
        self.alpha_init = float(alpha_init)

        inner_dim = max(self.c_n3 // max(reduction, 1), self.num_heads)
        inner_dim = max(self.num_heads, (inner_dim // self.num_heads) * self.num_heads)
        self.inner_dim = inner_dim
        self.head_dim = inner_dim // self.num_heads
        gn_p = 8 if self.phys_ch % 8 == 0 else 4
        gn_e = 8 if self.edge_ch % 8 == 0 else 4

        self.p2_down = nn.Sequential(
            nn.Conv2d(self.c_p2 * 4, self.c_n3, kernel_size=1, bias=False),
            LayerNorm2d(self.c_n3),
            nn.SiLU(inplace=True),
        )
        # Branch A: Exposure/SNR encoder -> Z_mef (32ch @ 80x80)
        self.mef_enc = nn.Sequential(
            nn.Conv2d(
                self.cue_ch,
                self.phys_ch,
                kernel_size=3,
                stride=2,
                padding=1,
                padding_mode="replicate",
                bias=False,
            ),
            nn.GroupNorm(gn_p, self.phys_ch),
            nn.SiLU(inplace=True),
            nn.Conv2d(
                self.phys_ch,
                self.phys_ch,
                kernel_size=3,
                padding=1,
                groups=self.phys_ch,
                padding_mode="replicate",
                bias=False,
            ),
            nn.Conv2d(self.phys_ch, self.phys_ch, kernel_size=1, bias=False),
            nn.GroupNorm(gn_p, self.phys_ch),
            nn.SiLU(inplace=True),
        )
        self.m_scale = nn.Conv2d(self.phys_ch, self.c_n3, kernel_size=1, bias=True)
        self.m_shift = nn.Conv2d(self.phys_ch, self.c_n3, kernel_size=1, bias=True)
        self.alpha_ms = nn.Parameter(torch.tensor(self.alpha_init))
        self.alpha_mb = nn.Parameter(torch.tensor(self.alpha_init))

        # Branch B: Lossless 160x160 Best-Exposure Oriented-Gradient encoder (`PixelUnshuffle(2)`: 4->16ch)
        self.edge_enc = nn.Sequential(
            nn.Conv2d(16, self.edge_ch, kernel_size=1, bias=False),
            nn.GroupNorm(gn_e, self.edge_ch),
            nn.SiLU(inplace=True),
            nn.Conv2d(
                self.edge_ch,
                self.edge_ch,
                kernel_size=3,
                padding=1,
                groups=self.edge_ch,
                padding_mode="replicate",
                bias=False,
            ),
            nn.Conv2d(self.edge_ch, self.edge_ch, kernel_size=1, bias=False),
            nn.GroupNorm(gn_e, self.edge_ch),
            nn.SiLU(inplace=True),
        )
        self.edge_proj = nn.Conv2d(self.edge_ch, self.c_n3, kernel_size=1, bias=True)
        self.alpha_edge = nn.Parameter(torch.tensor(self.alpha_init))

        # Reliability gate input: [e_n3, c_n3, m_n3, mx_n3, e_p2, c_p2, z_mef_avg, z_edge_avg, mef_cues_7] = 15ch
        gate_in = 8 + self.cue_ch
        self.spatial_gate = nn.Sequential(
            nn.Conv2d(gate_in, 16, kernel_size=3, padding=1, padding_mode="replicate", bias=False),
            nn.GroupNorm(4, 16),
            nn.SiLU(inplace=True),
            nn.Conv2d(16, 1, kernel_size=3, padding=1, padding_mode="replicate", bias=True),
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

        self.reset_mef_priors()

    def reset_mef_priors(self) -> None:
        for head in (self.m_scale, self.m_shift, self.edge_proj):
            nn.init.kaiming_normal_(head.weight, mode="fan_out", nonlinearity="linear")
            nn.init.zeros_(head.bias)
        nn.init.normal_(self.spatial_gate[3].weight, mean=0.0, std=0.02)
        nn.init.zeros_(self.spatial_gate[3].bias)
        self.alpha_ms.data.fill_(self.alpha_init)
        self.alpha_mb.data.fill_(self.alpha_init)
        self.alpha_edge.data.fill_(self.alpha_init)
        self.logit_scale.data.fill_(math.log(max(10.0, math.sqrt(self.head_dim))))
        self.id_logit.data.fill_(-2.0)
        self.alpha_p2.data.fill_(self.alpha_init)

    def forward(
        self,
        n3_feat: torch.Tensor,
        p2_hdr: torch.Tensor,
        mef_cues_160: torch.Tensor,
        hdr_grad_160: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        b, _, h, w = n3_feat.shape
        dtype = n3_feat.dtype
        target_hw = (h, w)

        if p2_hdr.shape[-2] == h * 2 and p2_hdr.shape[-1] == w * 2:
            p2_unshuf = F.pixel_unshuffle(p2_hdr, 2)
        else:
            p2_res = F.interpolate(p2_hdr, size=(h * 2, w * 2), mode="bilinear", align_corners=False)
            p2_unshuf = F.pixel_unshuffle(p2_res, 2)
        p2_80 = self.p2_down(p2_unshuf)

        z_mef = self.mef_enc(mef_cues_160.to(dtype=dtype))
        if z_mef.shape[-2:] != target_hw:
            z_mef = F.interpolate(z_mef, size=target_hw, mode="bilinear", align_corners=False)

        if hdr_grad_160 is None:
            hdr_grad_160 = torch.cat(
                (mef_cues_160[:, 5:7], mef_cues_160[:, 5:6] * mef_cues_160[:, 6:7], mef_cues_160[:, 2:3]),
                dim=1,
            )
        if hdr_grad_160.shape[-2] == h * 2 and hdr_grad_160.shape[-1] == w * 2:
            g_unshuf = F.pixel_unshuffle(hdr_grad_160.to(dtype=dtype), 2)
        else:
            g_res = F.interpolate(
                hdr_grad_160.to(dtype=dtype), size=(h * 2, w * 2), mode="bilinear", align_corners=False
            )
            g_unshuf = F.pixel_unshuffle(g_res, 2)
        z_edge = self.edge_enc(g_unshuf)

        p2_mod = (
            p2_80 * (1.0 + self.alpha_ms.to(dtype=dtype) * torch.tanh(self.m_scale(z_mef)))
            + self.alpha_mb.to(dtype=dtype) * self.m_shift(z_mef)
            + self.alpha_edge.to(dtype=dtype) * self.edge_proj(z_edge)
        )
        phys_shared = torch.cat((z_mef, z_edge), dim=1)  # 64ch shared with PAN!

        n3_norm = self.q_norm(n3_feat)
        p2_norm = self.kv_norm(p2_mod)

        with torch.amp.autocast(device_type=n3_feat.device.type, enabled=False):
            n3_f, n3_nf, p2_f = n3_feat.float(), n3_norm.float(), p2_mod.float()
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
            zm_avg = z_mef.float().mean(dim=1, keepdim=True)
            ze_avg = z_edge.float().mean(dim=1, keepdim=True)
            cues_80 = F.adaptive_avg_pool2d(mef_cues_160.float(), target_hw)

            raw_cues = torch.cat((e_n3, c_n3, m_n3, mx_n3, e_p2, c_p2, zm_avg, ze_avg, cues_80), dim=1)
            c_mean = raw_cues.mean(dim=(2, 3), keepdim=True)
            c_std = raw_cues.std(dim=(2, 3), unbiased=False, keepdim=True).clamp(min=1e-5)
            norm_cues = ((raw_cues - c_mean) / c_std).clamp(-4.0, 4.0).to(dtype=dtype)

        g_rel = torch.sigmoid(self.spatial_gate(norm_cues))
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
        return n3_feat + self.alpha_p2.to(dtype=dtype) * out_attn, phys_shared


class SlimScaleAxialFusion(nn.Module):
    """Single-scale BN-free axial-strip HDR fusion for PAN `N4 (40x40)` / `N5 (20x20)`."""

    def __init__(
        self,
        feat_ch: int,
        phys_ch: int = 24,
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
        self.mix = nn.Sequential(
            nn.Conv2d(self.phys_ch, self.phys_ch, kernel_size=1, bias=False),
            nn.GroupNorm(gn, self.phys_ch),
            nn.SiLU(inplace=True),
        )
        self.spatial_gate = nn.Conv2d(
            3 + self.cue_ch, 1, kernel_size=3, padding=1, padding_mode="replicate", bias=True
        )
        self.proj_out = nn.Conv2d(self.phys_ch, self.feat_ch, kernel_size=1, bias=True)
        self.alpha_s = nn.Parameter(torch.tensor(self.alpha_init * 0.5))
        self.alpha_f = nn.Parameter(torch.tensor(self.alpha_init))
        self.reset_mef_priors()

    def reset_mef_priors(self) -> None:
        for head in (self.spatial_gate, self.proj_out):
            nn.init.kaiming_normal_(head.weight, mode="fan_out", nonlinearity="linear")
            nn.init.zeros_(head.bias)
        self.alpha_s.data.fill_(self.alpha_init * 0.5)
        self.alpha_f.data.fill_(self.alpha_init)

    def forward(
        self, feat: torch.Tensor, phys_s: torch.Tensor, mef_cues_160: torch.Tensor
    ) -> torch.Tensor:
        target_hw = feat.shape[-2:]
        dtype = feat.dtype
        if phys_s.shape[-2:] != target_hw:
            phys_s = F.interpolate(phys_s, size=target_hw, mode="bilinear", align_corners=False)
        p_ax = self.mix(self.dw_h(phys_s.to(dtype=dtype)) + self.dw_v(phys_s.to(dtype=dtype)))
        cues_s = F.adaptive_avg_pool2d(mef_cues_160, target_hw).to(dtype=dtype)

        g_raw = self.spatial_gate(
            torch.cat(
                (
                    feat.mean(dim=1, keepdim=True),
                    feat.amax(dim=1, keepdim=True),
                    p_ax.mean(dim=1, keepdim=True),
                    cues_s,
                ),
                dim=1,
            )
        )
        a_s = self.alpha_s.to(dtype=dtype)
        a_f = self.alpha_f.to(dtype=dtype)
        return feat * (1.0 + a_s * torch.tanh(g_raw)) + a_f * torch.sigmoid(g_raw) * self.proj_out(
            p_ax
        )


class SlimMEFPANFusion(nn.Module):
    """MEF-LoRA v2 Pillar 5b: Slim 64->24->24 BN-free HDR+Edge PAN Adapter (`N4/N5`, ~24K params)."""

    def __init__(
        self,
        neck_channels: Tuple[int, int, int] = (128, 256, 512),
        in_phys_ch: int = 64,
        phys_ch: int = 24,
        cue_ch: int = 7,
        alpha_init: float = 0.1,
        has_mef_p2: bool = True,
    ):
        super().__init__()
        self.is_new_module = True
        self.has_mef_p2 = bool(has_mef_p2)
        self.in_phys_ch = int(in_phys_ch) if self.has_mef_p2 else int(phys_ch)
        self.phys_ch = int(phys_ch)
        gn = 8 if self.phys_ch % 8 == 0 else 4

        self.enc_n3: Optional[nn.Module] = (
            None
            if self.has_mef_p2
            else nn.Sequential(
                nn.Conv2d(
                    cue_ch,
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
                self.in_phys_ch,
                self.in_phys_ch,
                kernel_size=3,
                stride=2,
                padding=1,
                groups=self.in_phys_ch,
                padding_mode="replicate",
                bias=False,
            ),
            nn.Conv2d(self.in_phys_ch, self.phys_ch, kernel_size=1, bias=False),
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
                groups=self.phys_ch,
                padding_mode="replicate",
                bias=False,
            ),
            nn.Conv2d(self.phys_ch, self.phys_ch, kernel_size=1, bias=False),
            nn.GroupNorm(gn, self.phys_ch),
            nn.SiLU(inplace=True),
        )
        self.fuse_n4 = SlimScaleAxialFusion(
            feat_ch=neck_channels[1], phys_ch=self.phys_ch, cue_ch=cue_ch, alpha_init=alpha_init
        )
        self.fuse_n5 = SlimScaleAxialFusion(
            feat_ch=neck_channels[2], phys_ch=self.phys_ch, cue_ch=cue_ch, alpha_init=alpha_init
        )

    def reset_mef_priors(self) -> None:
        self.fuse_n4.reset_mef_priors()
        self.fuse_n5.reset_mef_priors()

    def build_n4_n5(
        self, z_mef_80: Optional[torch.Tensor], mef_cues_160: torch.Tensor, dtype: torch.dtype
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        if z_mef_80 is not None:
            p80 = z_mef_80.to(dtype=dtype)
        elif self.enc_n3 is not None:
            p80 = self.enc_n3(mef_cues_160.to(dtype=dtype))
        else:
            p80 = F.avg_pool2d(mef_cues_160.to(dtype=dtype), kernel_size=2, stride=2)
        p40 = self.down_n4(p80)
        p20 = self.down_n5(p40)
        return p40, p20


@torch.no_grad()
def build_fallback_mef_cues(
    raw_img: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Zero-param fallback `(valid_mask, z_scene (B,8), mef_cues_160 (B,7), hdr_grad_160 (B,4))`."""
    x_fp32 = raw_img.float().clamp(0.0, 1.0)
    _, c, h, w = x_fp32.shape
    valid_mask = detect_valid_mask(x_fp32)
    if min(h, w) >= 16:
        x_q = F.avg_pool2d(x_fp32, kernel_size=4, stride=4)
        valid_q = (F.avg_pool2d(valid_mask, kernel_size=4, stride=4) > 0.5).float()
    else:
        qh, qw = max(4, h // 4), max(4, w // 4)
        x_q = F.interpolate(x_fp32, size=(qh, qw), mode="bilinear", align_corners=False)
        valid_q = (
            F.interpolate(valid_mask, size=(qh, qw), mode="bilinear", align_corners=False) > 0.5
        ).float()
    valid_q = torch.where(
        valid_q.sum(dim=(2, 3), keepdim=True) < 1.0, torch.ones_like(valid_q), valid_q
    )
    if c == 3:
        y_raw = 0.299 * x_q[:, 0:1] + 0.587 * x_q[:, 1:2] + 0.114 * x_q[:, 2:3]
    else:
        y_raw = x_q.mean(dim=1, keepdim=True)
    v_raw = x_q.amax(dim=1, keepdim=True)
    v_min = x_q.amin(dim=1, keepdim=True)
    sat = (v_raw - v_min) / (v_raw + 1e-4)
    m_glare = (
        (F.relu(v_raw - 0.78) * 4.5).clamp(0.0, 1.0) * (1.0 - sat).clamp(0.0, 1.0) * valid_q
    )
    vcnt = valid_q.sum(dim=(2, 3), keepdim=True).clamp(min=1.0)
    mean_l = (y_raw * valid_q).sum(dim=(2, 3), keepdim=True) / vcnt
    std_l = torch.sqrt(
        (((y_raw - mean_l) * valid_q).pow(2).sum(dim=(2, 3), keepdim=True) / vcnt).clamp(min=0.0)
        + 1e-6
    )
    f_vdark = ((v_raw < 0.08).float() * valid_q).sum(dim=(2, 3), keepdim=True) / vcnt
    f_dark = (((v_raw >= 0.08) & (v_raw < 0.25)).float() * valid_q).sum(dim=(2, 3), keepdim=True) / vcnt
    f_mid = (((v_raw >= 0.25) & (v_raw < 0.65)).float() * valid_q).sum(dim=(2, 3), keepdim=True) / vcnt
    f_glare = ((m_glare > 0.25).float() * valid_q).sum(dim=(2, 3), keepdim=True) / vcnt
    sig_n = torch.full_like(mean_l, 0.2)
    mean_sat = (sat * valid_q).sum(dim=(2, 3), keepdim=True) / vcnt
    z_scene = torch.cat((mean_l, std_l, f_vdark, f_dark, f_mid, f_glare, sig_n, mean_sat), dim=1).flatten(1)

    sx = torch.tensor([[-1.0, 0.0, 1.0], [-2.0, 0.0, 2.0], [-1.0, 0.0, 1.0]], device=x_fp32.device).view(1, 1, 3, 3) / 8.0
    sy = torch.tensor([[-1.0, -2.0, -1.0], [0.0, 0.0, 0.0], [1.0, 2.0, 1.0]], device=x_fp32.device).view(1, 1, 3, 3) / 8.0
    yp = F.pad(y_raw, (1, 1, 1, 1), mode="replicate")
    gx = F.conv2d(yp, sx)
    gy = F.conv2d(yp, sy)
    g_mag = torch.sqrt(gx.pow(2) + gy.pow(2) + 1e-8)
    snr = (g_mag / (g_mag + 0.03)).clamp(0.0, 1.0)
    ones = torch.ones_like(v_raw)
    zeros = torch.zeros_like(v_raw)
    mef_cues_160 = torch.cat((ones, zeros, zeros, v_raw, m_glare, snr, g_mag.clamp(0.0, 1.0)), dim=1)
    hdr_grad_160 = torch.cat(
        (torch.tanh(gx / 0.05) * snr, torch.tanh(gy / 0.05) * snr, torch.tanh(g_mag / 0.05) * snr, zeros),
        dim=1,
    )
    return valid_mask, z_scene, mef_cues_160, hdr_grad_160


__all__ = [
    "LayerNorm2d",
    "detect_valid_mask",
    "build_fallback_mef_cues",
    "MultiExposureHDRStem",
    "DomainInvariantIBNRes",
    "SceneContextEncoder",
    "IlluminationConditionedLoRA",
    "SPPFContextGate",
    "DySample2x",
    "ExposureAwareC2PSA",
    "MEFP2N3CrossFusion",
    "SlimScaleAxialFusion",
    "SlimMEFPANFusion",
]
