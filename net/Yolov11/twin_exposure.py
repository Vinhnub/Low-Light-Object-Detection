"""
TwinExposure-Siamese-YOLO11: Full-Backbone Shared-Weight Dual-Exposure Siamese Architecture
with Multi-Scale Local-Adaptive Retinex HDR, Multi-Scale Spatial+Channel Convex Fusion,
Valid-Masked IBN-Res, DySample2x, and Glare-Suppressing C2PSA (`net.Yolov11.twin_exposure`).

Radical anti-overfit paradigm for low-light YOLOv11s on small datasets (ExDark 3,000 train
images, 50 epochs fair protocol, 0 auxiliary losses, 0 training tricks, 0 new BatchNorms,
100% COCO pretrained key compatible `493/499`, ONLY ~+172K new params = `9.60M`, `+1.82%`!):

  1. `LocalRetinexHDRGenerator` (2 scalar params ONLY, BN-free):
     - Computes a smooth Multi-Scale Local Illumination Envelope `L_local` (`15x15 + 31x31` at
       1/8 res, valid-filled to eliminate letterbox halos) -> spatially adaptive gain
       `k_local(x,y) = k_max * (1 - L_local)^gamma_env`!
     - Lifts dark objects (`Motorbike`, `Table`, `Cat`) right next to blinding headlights/windows
       WITHOUT blowing out nearby highlights, plus parameter-free SNR-gated ISO micro-denoise.
     - Feeds BOTH `[I_raw, I_local_hdr]` (`2B` batch) through the **ENTIRE shared pretrained
       COCO Backbone `L0 -> L10` (`P2, P3, P4, P5, SPPF, C2PSA`)** with ZERO new backbone params!
  2. `SiameseExposureFusion` (~6.2K params TOTAL across `P2, P3, P4, P5`, BN-free):
     - Merges `(F_raw, F_hdr)` at EVERY pyramid scale via strictly bounded convex blending
       `F_fused = (1 - W) * F_raw + W * F_hdr`, combining analytical exposure/SNR log-prior +
       tiny spatial residual + shared 49-param per-channel exposure selector!
  3. `ValidMaskedIBNRes` (~3.1K params TOTAL across `P3, P4, P5`, BN-free):
     - Strips residual per-image global contrast/lighting shift right at the Backbone->Neck boundary.
  4. `TwinGlareC2PSA` (~15.5K params at `L10 20x20`, BN-free, `mode="fan_out"`):
     - Runs on BOTH `P5_raw` and `P5_hdr` using each stream's own photometric/glare map +
       explicit glare-sink penalty `-softplus(beta_gl_raw) * M_glare_avg`.
  5. `DySample2x` (`L11, L14`, ~12.3K) + `TwinP2N3Fusion` + `SlimTwinPANFusion` (~135K):
     - Exact zero-init `DySample2x` replacing `nn.Upsample(nearest)`, lossless `PixelUnshuffle(2)`
       bridging fused `P2` to `N3` (pure additive `N3`, `gate std=0.02`), and slim `24ch` PAN
       (`mode="fan_out"`, `Detect` head 100% untouched).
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


def _sep_box(t: torch.Tensor, k: int) -> torch.Tensor:
    """Fast exact separable replicate-padded box filter (`1xk` + `kx1`)."""
    p = k // 2
    t = F.avg_pool2d(F.pad(t, (p, p, 0, 0), mode="replicate"), kernel_size=(1, k), stride=1)
    t = F.avg_pool2d(F.pad(t, (0, 0, p, p), mode="replicate"), kernel_size=(k, 1), stride=1)
    return t


class LocalRetinexHDRGenerator(nn.Module):
    """
    Pillar 1: Multi-Scale Local-Adaptive Retinex HDR View Generator (ONLY 2 scalar params, BN-free).
    Builds `x_2b = [I_raw, I_local_hdr]` (`2B, C, H, W`) for Full-Backbone Siamese execution (`L0-L10`):
      - `L_local` is a smooth multi-scale (`15x15 + 31x31` at 1/8 res) surround illumination envelope.
      - `k_local(x,y) = k_max * (1 - L_local)^gamma_env` lifts dark shadows up to `~6x` while
        leaving neighboring headlights/windows (`L_local > 0.8`) almost untouched!
      - Applies parameter-free SNR-gated 3x3 micro-denoise strictly on flat dark ISO noise patches.
      - Computes exact per-pixel analytical exposure quality prior `logit_prior_160`, `cues_160 (6ch)`,
        and stream-specific `c2psa_cues_2b` (`2B, 6, H/4, W/4`) for `TwinGlareC2PSA`.
    """

    def __init__(self):
        super().__init__()
        self.is_new_module = True
        # k_max = 2.0 + 7.0 * sigmoid(k_max_raw) -> init 5.50 (range [2.0, 9.0])
        # gamma_env = 0.6 + 1.8 * sigmoid(gamma_env_raw) -> init 1.40 (range [0.6, 2.4])
        self.k_max_raw = nn.Parameter(torch.tensor(0.0))
        self.gamma_env_raw = nn.Parameter(torch.tensor(-0.2231))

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
        self.reset_twin_priors()

    def reset_twin_priors(self) -> None:
        self.k_max_raw.data.fill_(0.0)
        self.gamma_env_raw.data.fill_(-0.2231)

    def forward(self, raw_img: torch.Tensor) -> Tuple[torch.Tensor, dict]:
        dtype = raw_img.dtype
        _, c, h, w = raw_img.shape
        with torch.amp.autocast(device_type=raw_img.device.type, enabled=False):
            x_fp32 = raw_img.float().clamp(0.0, 1.0)
            valid_mask = detect_valid_mask(x_fp32)

            # 1. Quarter-res (160x160) photometric & sensor-noise analysis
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
            y_raw_q = (x_q * rgb_y).sum(dim=1, keepdim=True) if c == 3 else x_q.mean(dim=1, keepdim=True)
            v_raw_q = x_q.amax(dim=1, keepdim=True)
            v_min_q = x_q.amin(dim=1, keepdim=True)
            sat_q = (v_raw_q - v_min_q) / (v_raw_q + 1e-4)
            m_glare_q = (
                (F.relu(v_raw_q - 0.78) * 4.5).clamp(0.0, 1.0)
                * (1.0 - sat_q).clamp(0.0, 1.0)
                * valid_q
            )

            # Analytic Immerkaer (1996) sensor noise std
            imm_k = self._imm_k.to(device=x_fp32.device, dtype=torch.float32)
            lap = F.conv2d(F.pad(y_raw_q, (1, 1, 1, 1), mode="replicate"), imm_k).abs() * valid_inner
            vcnt_in = valid_inner.sum(dim=(2, 3), keepdim=True).clamp(min=1.0)
            sigma_img = (
                math.sqrt(math.pi / 2.0) * (lap.sum(dim=(2, 3), keepdim=True) / vcnt_in)
            ).clamp(min=0.004, max=0.15)

            # 2. Multi-scale local illumination envelope L_local at 1/8 res (valid-filled!)
            v_mean = (v_raw_q * valid_q).sum(dim=(2, 3), keepdim=True) / valid_q.sum(
                dim=(2, 3), keepdim=True
            ).clamp(min=1.0)
            v_clean_q = v_raw_q * valid_q + v_mean * (1.0 - valid_q)
            if min(v_clean_q.shape[-2:]) >= 4:
                v_8 = F.avg_pool2d(v_clean_q, kernel_size=2, stride=2)
            else:
                v_8 = v_clean_q
            l_local_8 = 0.5 * _sep_box(v_8, 15) + 0.5 * _sep_box(v_8, 31)
            l_local_q = F.interpolate(
                l_local_8, size=x_q.shape[-2:], mode="bilinear", align_corners=False
            ).clamp(0.0, 1.0)
            l_local_full = F.interpolate(
                l_local_8, size=(h, w), mode="bilinear", align_corners=False
            ).clamp(0.0, 1.0)

            # 3. Spatially-adaptive Local Retinex Naka-Rushton lift
            k_max = 2.0 + 7.0 * torch.sigmoid(self.k_max_raw.float())
            gamma_env = 0.6 + 1.8 * torch.sigmoid(self.gamma_env_raw.float())
            k_loc_q = k_max * (1.0 - l_local_q).clamp(min=0.02, max=1.0).pow(gamma_env)
            k_loc_full = k_max * (1.0 - l_local_full).clamp(min=0.02, max=1.0).pow(gamma_env)

            x_hdr_q = (((1.0 + k_loc_q) * x_q) / (1.0 + k_loc_q * x_q).clamp(min=1e-4)).clamp(0.0, 1.0)
            y_hdr_q = (x_hdr_q * rgb_y).sum(dim=1, keepdim=True) if c == 3 else x_hdr_q.mean(dim=1, keepdim=True)
            v_hdr_q = x_hdr_q.amax(dim=1, keepdim=True)
            v_hdr_min = x_hdr_q.amin(dim=1, keepdim=True)
            sat_hdr_q = (v_hdr_q - v_hdr_min) / (v_hdr_q + 1e-4)
            m_glare_hdr_q = (
                (F.relu(v_hdr_q - 0.78) * 4.5).clamp(0.0, 1.0)
                * (1.0 - sat_hdr_q).clamp(0.0, 1.0)
                * valid_q
            )

            # 4. Analytical exposure quality & chain-rule noise SNR for both streams
            sx = self._sobel_x.to(device=x_fp32.device, dtype=torch.float32)
            sy = self._sobel_y.to(device=x_fp32.device, dtype=torch.float32)

            yr_p = F.pad(y_raw_q, (1, 1, 1, 1), mode="replicate")
            g_raw = torch.sqrt(F.conv2d(yr_p, sx).pow(2) + F.conv2d(yr_p, sy).pow(2) + 1e-8) * valid_inner
            snr_raw = (g_raw / (g_raw + 2.5 * sigma_img + 0.015)).clamp(0.0, 1.0)

            df_dy = (1.0 + k_loc_q) / (1.0 + k_loc_q * y_raw_q).pow(2).clamp(min=1e-4)
            sigma_hdr = sigma_img * df_dy
            yh_p = F.pad(y_hdr_q, (1, 1, 1, 1), mode="replicate")
            g_hdr = torch.sqrt(F.conv2d(yh_p, sx).pow(2) + F.conv2d(yh_p, sy).pow(2) + 1e-8) * valid_inner
            snr_hdr = (g_hdr / (g_hdr + 2.5 * sigma_hdr + 0.015)).clamp(0.0, 1.0)

            e_raw = torch.exp(-0.5 * ((v_raw_q - 0.48) / 0.22).pow(2))
            contrast_keep = (df_dy / (df_dy + 0.35)).clamp(0.05, 1.0)
            e_hdr = torch.exp(-0.5 * ((v_hdr_q - 0.48) / 0.22).pow(2)) * contrast_keep

            q_raw = (e_raw + 0.02) * (0.40 + 0.60 * snr_raw)
            q_hdr = (e_hdr + 0.02) * (0.40 + 0.60 * snr_hdr)
            logit_prior_q = (torch.log(q_hdr.clamp(min=1e-4)) - torch.log(q_raw.clamp(min=1e-4))) * 1.5
            w_prior_q = torch.sigmoid(logit_prior_q) * valid_q

            # 5. Full-res I_local_hdr + parameter-free SNR-gated ISO micro-denoise on flat dark patches
            i_hdr = (((1.0 + k_loc_full) * x_fp32) / (1.0 + k_loc_full * x_fp32).clamp(min=1e-4)).clamp(0.0, 1.0)
            w_dn_q = (0.25 * (1.0 - snr_hdr.detach()) * (1.0 - v_raw_q.detach()).pow(2) * valid_q).clamp(0.0, 0.25)
            w_dn = F.interpolate(w_dn_q, size=(h, w), mode="bilinear", align_corners=False)
            k3 = self._smooth3.to(device=x_fp32.device, dtype=torch.float32).expand(c, 1, 3, 3)
            i_hdr_sm = F.conv2d(F.pad(i_hdr, (1, 1, 1, 1), mode="replicate"), k3, groups=c)
            i_hdr = (i_hdr + w_dn * (i_hdr_sm - i_hdr)).clamp(0.0, 1.0)
            i_hdr = torch.where(valid_mask > 0.5, i_hdr, x_fp32)

            x_2b = torch.cat((x_fp32, i_hdr), dim=0)

            # Shared 6ch cues at 160x160: [v_raw, v_hdr, m_glare, snr_raw, snr_hdr, w_prior]
            cues_160 = torch.cat((v_raw_q, v_hdr_q, m_glare_q, snr_raw, snr_hdr, w_prior_q), dim=1)
            # Stream-specific 6ch C2PSA cues for 2B: each stream sees its OWN luma/glare/snr + cross-view ref
            c2_raw = torch.cat((v_raw_q, 1.0 - v_raw_q, m_glare_q, v_hdr_q, snr_raw, g_raw.clamp(0.0, 1.0)), dim=1)
            c2_hdr = torch.cat((v_hdr_q, 1.0 - v_raw_q, m_glare_hdr_q, v_raw_q, snr_hdr, g_hdr.clamp(0.0, 1.0)), dim=1)
            c2psa_cues_2b = torch.cat((c2_raw, c2_hdr), dim=0)

        meta = {
            "valid_mask": valid_mask.detach(),
            "valid_q": valid_q.detach(),
            "logit_prior_q": logit_prior_q,
            "cues_160": cues_160,
            "c2psa_cues_2b": c2psa_cues_2b,
        }
        return x_2b.to(dtype=dtype), meta


class SiameseExposureFusion(nn.Module):
    """
    Pillar 2: Ultra-Lightweight Spatial + 49-Param Channel Convex Exposure Fusion (~1.5K params/scale, BN-free).
    Fuses `(F_raw, F_hdr)` from Full-Backbone Siamese execution at `P2, P3, P4, P5`:
      `F_fused = (1 - W) * F_raw + W * F_hdr`, where `W = sigmoid(logit_prior + delta_sp + delta_ch)`
      and `W = 0` strictly on letterbox border pixels.
    """

    def __init__(self, channels: int, mid_ch: int = 16):
        super().__init__()
        self.is_new_module = True
        self.channels = int(channels)
        gn = 4 if mid_ch % 4 == 0 else 1

        # Spatial exposure gate: [rms_r, rms_h, max_r, max_h, cos_sim, v_raw, m_glare, snr_r, snr_h] = 9ch
        self.sp_net = nn.Sequential(
            nn.Conv2d(9, mid_ch, kernel_size=3, padding=1, padding_mode="replicate", bias=False),
            nn.GroupNorm(gn, mid_ch),
            nn.SiLU(inplace=True),
            nn.Conv2d(mid_ch, 1, kernel_size=1, bias=True),
        )
        # Shared 49-param per-channel exposure selector: [mean_r, mean_h, rms_r, rms_h] -> delta_ch[c]
        self.ch_net = nn.Sequential(
            nn.Linear(4, 8, bias=True),
            nn.SiLU(inplace=True),
            nn.Linear(8, 1, bias=True),
        )
        self.reset_twin_priors()

    def reset_twin_priors(self) -> None:
        # Near-zero init -> starts at analytical exposure prior with live Step-0 gradients!
        nn.init.normal_(self.sp_net[3].weight, mean=0.0, std=1e-3)
        nn.init.zeros_(self.sp_net[3].bias)
        nn.init.normal_(self.ch_net[2].weight, mean=0.0, std=1e-3)
        nn.init.zeros_(self.ch_net[2].bias)

    def forward(self, f_2b: torch.Tensor, meta: dict) -> torch.Tensor:
        f_raw, f_hdr = f_2b.chunk(2, dim=0)
        b, c, h, w = f_raw.shape
        dtype = f_raw.dtype
        hw = (h, w)

        with torch.amp.autocast(device_type=f_raw.device.type, enabled=False):
            fr = f_raw.detach().float()
            fh = f_hdr.detach().float()

            rms_r = torch.sqrt(fr.pow(2).mean(dim=1, keepdim=True) + 1e-6)
            rms_h = torch.sqrt(fh.pow(2).mean(dim=1, keepdim=True) + 1e-6)
            r_sum = (rms_r + rms_h).clamp(min=1e-4)
            n_rms_r, n_rms_h = rms_r / r_sum, rms_h / r_sum

            mx_r = fr.amax(dim=1, keepdim=True)
            mx_h = fh.amax(dim=1, keepdim=True)
            m_sum = (mx_r.abs() + mx_h.abs()).clamp(min=1e-4)
            n_mx_r, n_mx_h = mx_r / m_sum, mx_h / m_sum

            cos_sim = (fr * fh).mean(dim=1, keepdim=True) / (rms_r * rms_h).clamp(min=1e-5)
            cos_sim = cos_sim.clamp(-1.0, 1.0)

            cues_s = F.adaptive_avg_pool2d(meta["cues_160"].float(), hw)
            # cues_160 = [v_raw(0), v_hdr(1), m_glare(2), snr_raw(3), snr_hdr(4), w_prior(5)]
            sp_in = torch.cat(
                (n_rms_r, n_rms_h, n_mx_r, n_mx_h, cos_sim, cues_s[:, 0:1], cues_s[:, 2:5]),
                dim=1,
            ).to(dtype=dtype)

            vm = (F.adaptive_avg_pool2d(meta["valid_mask"].float(), hw) > 0.5).float()
            vm_safe = torch.where(vm.sum(dim=(2, 3), keepdim=True) < 1.0, torch.ones_like(vm), vm)
            cnt = vm_safe.sum(dim=(2, 3), keepdim=True).clamp(min=1.0)

            ch_mr = (fr * vm_safe).sum(dim=(2, 3)) / cnt.squeeze(-1).squeeze(-1)
            ch_mh = (fh * vm_safe).sum(dim=(2, 3)) / cnt.squeeze(-1).squeeze(-1)
            ch_rr = torch.sqrt(((fr.pow(2) * vm_safe).sum(dim=(2, 3)) / cnt.squeeze(-1).squeeze(-1)) + 1e-6)
            ch_rh = torch.sqrt(((fh.pow(2) * vm_safe).sum(dim=(2, 3)) / cnt.squeeze(-1).squeeze(-1)) + 1e-6)
            ch_scale = (ch_rr + ch_rh).clamp(min=1e-4)
            ch_in = torch.stack(
                (ch_mr / ch_scale, ch_mh / ch_scale, ch_rr / ch_scale, ch_rh / ch_scale), dim=-1
            ).to(dtype=dtype)  # (B, C, 4)

            logit_prior = F.adaptive_avg_pool2d(meta["logit_prior_q"].float(), hw)

        delta_sp = self.sp_net(sp_in).float()
        delta_ch = self.ch_net(ch_in).float().view(b, c, 1, 1)

        with torch.amp.autocast(device_type=f_raw.device.type, enabled=False):
            w_hdr = torch.sigmoid(logit_prior + delta_sp + delta_ch) * vm

        w_t = w_hdr.to(dtype=dtype)
        return (1.0 - w_t) * f_raw + w_t * f_hdr


class ValidMaskedIBNRes(nn.Module):
    """Pillar 3: Valid-Masked Instance-Batch Residual Norm (~1K params/scale, BN-free)."""

    def __init__(self, channels: int, alpha_init: float = 0.05):
        super().__init__()
        self.is_new_module = True
        self.channels = int(channels)
        self.alpha_init = float(alpha_init)

        self.in_gamma = nn.Parameter(torch.ones(1, self.channels, 1, 1))
        self.in_beta = nn.Parameter(torch.zeros(1, self.channels, 1, 1))
        self.alpha = nn.Parameter(torch.full((1, self.channels, 1, 1), self.alpha_init))
        self.gate = nn.Conv2d(4, 1, kernel_size=1, bias=True)
        self.reset_twin_priors()

    def reset_twin_priors(self) -> None:
        self.in_gamma.data.fill_(1.0)
        self.in_beta.data.zero_()
        self.alpha.data.fill_(self.alpha_init)
        nn.init.normal_(self.gate.weight, mean=0.0, std=0.02)
        nn.init.zeros_(self.gate.bias)

    def forward(
        self, feat: torch.Tensor, cues_160: torch.Tensor, valid_mask: torch.Tensor
    ) -> torch.Tensor:
        dtype = feat.dtype
        hw = feat.shape[-2:]
        with torch.amp.autocast(device_type=feat.device.type, enabled=False):
            vm = (F.adaptive_avg_pool2d(valid_mask.float(), hw) > 0.5).float()
            vm_safe = torch.where(vm.sum(dim=(2, 3), keepdim=True) < 1.0, torch.ones_like(vm), vm)
            cnt = vm_safe.sum(dim=(2, 3), keepdim=True).clamp(min=1.0)

            f_f = feat.float()
            mu = (f_f * vm_safe).sum(dim=(2, 3), keepdim=True) / cnt
            var = (((f_f - mu) * vm_safe).pow(2).sum(dim=(2, 3), keepdim=True) / cnt).clamp(min=0.0)
            inv_std = torch.rsqrt(var + 1e-5)

            c_s = F.adaptive_avg_pool2d(cues_160.float(), hw)
            g_in = torch.cat(
                (c_s[:, 0:1], (1.0 - c_s[:, 0:1]).clamp(0.0, 1.0), c_s[:, 5:6], c_s[:, 2:3]), dim=1
            ).to(dtype=dtype)

        g = torch.sigmoid(self.gate(g_in))
        f_in = (feat - mu.to(dtype=dtype)) * inv_std.to(dtype=dtype)
        f_in = f_in * self.in_gamma.to(dtype=dtype) + self.in_beta.to(dtype=dtype)
        return feat + self.alpha.to(dtype=dtype) * g * (f_in - feat) * vm.to(dtype=dtype)


class TwinGlareC2PSA(nn.Module):
    """
    Pillar 4: Stream-Specific Glare-Suppressing C2PSA Adapter (`L10 20x20`, ~15.5K params, BN-free).
    Runs on BOTH `P5_raw` and `P5_hdr` (`2B` batch) using each stream's own photometric/glare map
    + explicit glare-sink suppression `-softplus(beta_gl_raw) * M_glare_avg`, strictly `fan_out` init.
    """

    def __init__(
        self,
        feat_ch: int = 512,
        num_heads: int = 4,
        cue_ch: int = 6,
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
        self.reset_twin_priors()

    def reset_twin_priors(self) -> None:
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
        self, c2psa_mod: C2PSA, x: torch.Tensor, c2psa_cues: torch.Tensor
    ) -> torch.Tensor:
        b, _, h, w = x.shape
        n = h * w
        dtype = x.dtype

        with torch.amp.autocast(device_type=x.device.type, enabled=False):
            p_phys = F.adaptive_avg_pool2d(c2psa_cues.float(), (h, w))
            m_glare_avg = p_phys[:, 2:3]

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

        g_raw = self.spatial_gate(
            torch.cat(
                (out.mean(dim=1, keepdim=True), out.amax(dim=1, keepdim=True), z.mean(dim=1, keepdim=True), p_phys_t),
                dim=1,
            )
        )
        a_s = self.alpha_s.to(dtype=dtype)
        a_f = self.alpha_f.to(dtype=dtype)
        return out * (1.0 + a_s * torch.tanh(g_raw)) + a_f * torch.sigmoid(g_raw) * self.proj_out(z)


class DySample2x(nn.Module):
    """Pillar 5a: Exact Zero-Init Dynamic Sub-Pixel 2x Upsampler (`DySample-S`, ICCV 2023, BN-free)."""

    def __init__(self, in_channels: int, groups: int = 2, max_offset: float = 0.35):
        super().__init__()
        self.is_new_module = True
        self.in_channels = int(in_channels)
        self.groups = int(groups) if self.in_channels % int(groups) == 0 else 1
        self.max_offset = float(max_offset)
        self.offset = nn.Conv2d(self.in_channels, 2 * self.groups * 4, kernel_size=1, bias=True)
        self.reset_twin_priors()

    def reset_twin_priors(self) -> None:
        nn.init.zeros_(self.offset.weight)
        nn.init.zeros_(self.offset.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, c, h, w = x.shape
        g = self.groups
        dtype = x.dtype

        off_raw = self.offset(x)
        with torch.amp.autocast(device_type=x.device.type, enabled=False):
            off = self.max_offset * torch.tanh(off_raw.float())
            off = F.pixel_shuffle(off, 2)
            off = off.view(b * g, 2, h * 2, w * 2).permute(0, 2, 3, 1)

            dx = off[..., 0] * (2.0 / max(w, 1))
            dy = off[..., 1] * (2.0 / max(h, 1))

            gy = (torch.arange(h * 2, device=x.device, dtype=torch.float32) + 0.5) / float(h) - 1.0
            gx = (torch.arange(w * 2, device=x.device, dtype=torch.float32) + 0.5) / float(w) - 1.0
            base_y, base_x = torch.meshgrid(gy, gx, indexing="ij")
            grid = torch.stack(
                ((base_x.unsqueeze(0) + dx).clamp(-1.0, 1.0), (base_y.unsqueeze(0) + dy).clamp(-1.0, 1.0)),
                dim=-1,
            )

            out = F.grid_sample(
                x.float().view(b * g, c // g, h, w),
                grid,
                mode="bilinear",
                padding_mode="border",
                align_corners=False,
            ).view(b, c, h * 2, w * 2)
        return out.to(dtype=dtype)


class TwinP2N3Fusion(nn.Module):
    """Pillar 5b: Lossless `P2_fused (160x160) -> N3 (80x80)` Pearson Cross-Attention (~114K, BN-free)."""

    def __init__(
        self,
        c_n3: int = 128,
        c_p2: int = 128,
        cue_ch: int = 6,
        phys_ch: int = 32,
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
        self.num_heads = max(1, int(num_heads))
        self.alpha_init = float(alpha_init)

        inner_dim = max(self.c_n3 // max(reduction, 1), self.num_heads)
        inner_dim = max(self.num_heads, (inner_dim // self.num_heads) * self.num_heads)
        self.inner_dim = inner_dim
        self.head_dim = inner_dim // self.num_heads
        gn = 8 if self.phys_ch % 8 == 0 else 4

        self.p2_down = nn.Sequential(
            nn.Conv2d(self.c_p2 * 4, self.c_n3, kernel_size=1, bias=False),
            LayerNorm2d(self.c_n3),
            nn.SiLU(inplace=True),
        )
        self.cue_enc = nn.Sequential(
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
            nn.GroupNorm(gn, self.phys_ch),
            nn.SiLU(inplace=True),
        )
        self.c_scale = nn.Conv2d(self.phys_ch, self.c_n3, kernel_size=1, bias=True)
        self.c_shift = nn.Conv2d(self.phys_ch, self.c_n3, kernel_size=1, bias=True)
        self.alpha_cs = nn.Parameter(torch.tensor(self.alpha_init))
        self.alpha_cb = nn.Parameter(torch.tensor(self.alpha_init))

        gate_in = 7 + self.cue_ch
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
        self.reset_twin_priors()

    def reset_twin_priors(self) -> None:
        for head in (self.c_scale, self.c_shift):
            nn.init.kaiming_normal_(head.weight, mode="fan_out", nonlinearity="linear")
            nn.init.zeros_(head.bias)
        nn.init.normal_(self.spatial_gate[3].weight, mean=0.0, std=0.02)
        nn.init.zeros_(self.spatial_gate[3].bias)
        self.alpha_cs.data.fill_(self.alpha_init)
        self.alpha_cb.data.fill_(self.alpha_init)
        self.logit_scale.data.fill_(math.log(max(10.0, math.sqrt(self.head_dim))))
        self.id_logit.data.fill_(-2.0)
        self.alpha_p2.data.fill_(self.alpha_init)

    def forward(
        self, n3_feat: torch.Tensor, p2_fused: torch.Tensor, cues_160: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        b, _, h, w = n3_feat.shape
        dtype = n3_feat.dtype
        target_hw = (h, w)

        if p2_fused.shape[-2] == h * 2 and p2_fused.shape[-1] == w * 2:
            p2_unshuf = F.pixel_unshuffle(p2_fused, 2)
        else:
            p2_res = F.interpolate(p2_fused, size=(h * 2, w * 2), mode="bilinear", align_corners=False)
            p2_unshuf = F.pixel_unshuffle(p2_res, 2)
        p2_80 = self.p2_down(p2_unshuf)

        z_phys = self.cue_enc(cues_160.to(dtype=dtype))
        if z_phys.shape[-2:] != target_hw:
            z_phys = F.interpolate(z_phys, size=target_hw, mode="bilinear", align_corners=False)

        p2_mod = (
            p2_80 * (1.0 + self.alpha_cs.to(dtype=dtype) * torch.tanh(self.c_scale(z_phys)))
            + self.alpha_cb.to(dtype=dtype) * self.c_shift(z_phys)
        )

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
            z_avg = z_phys.float().mean(dim=1, keepdim=True)
            cues_80 = F.adaptive_avg_pool2d(cues_160.float(), target_hw)

            raw_cues = torch.cat((e_n3, c_n3, m_n3, mx_n3, e_p2, c_p2, z_avg, cues_80), dim=1)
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
        return n3_feat + self.alpha_p2.to(dtype=dtype) * out_attn, z_phys


class SlimTwinScaleFusion(nn.Module):
    """Single-scale BN-free axial-strip fusion for PAN `N4 (40x40)` / `N5 (20x20)`."""

    def __init__(
        self,
        feat_ch: int,
        phys_ch: int = 24,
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
        gn = 8 if self.phys_ch % 8 == 0 else 4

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
        self.reset_twin_priors()

    def reset_twin_priors(self) -> None:
        for head in (self.spatial_gate, self.proj_out):
            nn.init.kaiming_normal_(head.weight, mode="fan_out", nonlinearity="linear")
            nn.init.zeros_(head.bias)
        self.alpha_s.data.fill_(self.alpha_init * 0.5)
        self.alpha_f.data.fill_(self.alpha_init)

    def forward(
        self, feat: torch.Tensor, phys_s: torch.Tensor, cues_160: torch.Tensor
    ) -> torch.Tensor:
        target_hw = feat.shape[-2:]
        dtype = feat.dtype
        if phys_s.shape[-2:] != target_hw:
            phys_s = F.interpolate(phys_s, size=target_hw, mode="bilinear", align_corners=False)
        p_ax = self.mix(self.dw_h(phys_s.to(dtype=dtype)) + self.dw_v(phys_s.to(dtype=dtype)))
        cues_s = F.adaptive_avg_pool2d(cues_160, target_hw).to(dtype=dtype)

        g_raw = self.spatial_gate(
            torch.cat(
                (feat.mean(dim=1, keepdim=True), feat.amax(dim=1, keepdim=True), p_ax.mean(dim=1, keepdim=True), cues_s),
                dim=1,
            )
        )
        a_s = self.alpha_s.to(dtype=dtype)
        a_f = self.alpha_f.to(dtype=dtype)
        return feat * (1.0 + a_s * torch.tanh(g_raw)) + a_f * torch.sigmoid(g_raw) * self.proj_out(p_ax)


class SlimTwinPANFusion(nn.Module):
    """Pillar 5c: Slim 32->24->24 BN-free PAN Adapter for `N4/N5` (~23K params)."""

    def __init__(
        self,
        neck_channels: Tuple[int, int, int] = (128, 256, 512),
        in_phys_ch: int = 32,
        phys_ch: int = 24,
        cue_ch: int = 6,
        alpha_init: float = 0.1,
    ):
        super().__init__()
        self.is_new_module = True
        gn = 8 if phys_ch % 8 == 0 else 4
        self.down_n4 = nn.Sequential(
            nn.Conv2d(
                in_phys_ch,
                in_phys_ch,
                kernel_size=3,
                stride=2,
                padding=1,
                groups=in_phys_ch,
                padding_mode="replicate",
                bias=False,
            ),
            nn.Conv2d(in_phys_ch, phys_ch, kernel_size=1, bias=False),
            nn.GroupNorm(gn, phys_ch),
            nn.SiLU(inplace=True),
        )
        self.down_n5 = nn.Sequential(
            nn.Conv2d(
                phys_ch,
                phys_ch,
                kernel_size=3,
                stride=2,
                padding=1,
                groups=phys_ch,
                padding_mode="replicate",
                bias=False,
            ),
            nn.Conv2d(phys_ch, phys_ch, kernel_size=1, bias=False),
            nn.GroupNorm(gn, phys_ch),
            nn.SiLU(inplace=True),
        )
        self.fuse_n4 = SlimTwinScaleFusion(
            feat_ch=neck_channels[1], phys_ch=phys_ch, cue_ch=cue_ch, alpha_init=alpha_init
        )
        self.fuse_n5 = SlimTwinScaleFusion(
            feat_ch=neck_channels[2], phys_ch=phys_ch, cue_ch=cue_ch, alpha_init=alpha_init
        )

    def reset_twin_priors(self) -> None:
        self.fuse_n4.reset_twin_priors()
        self.fuse_n5.reset_twin_priors()

    def build_n4_n5(self, z_phys_80: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        p40 = self.down_n4(z_phys_80)
        p20 = self.down_n5(p40)
        return p40, p20


@torch.no_grad()
def build_fallback_twin_cues(raw_img: torch.Tensor) -> dict:
    """Zero-param fallback metadata when `use_twin_siamese=False` (for clean individual ablations)."""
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
    y_q = (
        0.299 * x_q[:, 0:1] + 0.587 * x_q[:, 1:2] + 0.114 * x_q[:, 2:3]
        if c == 3
        else x_q.mean(dim=1, keepdim=True)
    )
    v_q = x_q.amax(dim=1, keepdim=True)
    sat = (v_q - x_q.amin(dim=1, keepdim=True)) / (v_q + 1e-4)
    m_gl = (F.relu(v_q - 0.78) * 4.5).clamp(0.0, 1.0) * (1.0 - sat).clamp(0.0, 1.0) * valid_q
    sx = torch.tensor([[-1.0, 0.0, 1.0], [-2.0, 0.0, 2.0], [-1.0, 0.0, 1.0]], device=x_fp32.device).view(1, 1, 3, 3) / 8.0
    sy = torch.tensor([[-1.0, -2.0, -1.0], [0.0, 0.0, 0.0], [1.0, 2.0, 1.0]], device=x_fp32.device).view(1, 1, 3, 3) / 8.0
    yp = F.pad(y_q, (1, 1, 1, 1), mode="replicate")
    g = torch.sqrt(F.conv2d(yp, sx).pow(2) + F.conv2d(yp, sy).pow(2) + 1e-8)
    snr = (g / (g + 0.03)).clamp(0.0, 1.0)
    zeros = torch.zeros_like(v_q)
    cues_160 = torch.cat((v_q, v_q, m_gl, snr, snr, zeros), dim=1)
    c2_cues = torch.cat((v_q, 1.0 - v_q, m_gl, v_q, snr, g.clamp(0.0, 1.0)), dim=1)
    return {
        "valid_mask": valid_mask,
        "valid_q": valid_q,
        "logit_prior_q": zeros,
        "cues_160": cues_160,
        "c2psa_cues_2b": c2_cues,
    }


__all__ = [
    "LayerNorm2d",
    "detect_valid_mask",
    "build_fallback_twin_cues",
    "LocalRetinexHDRGenerator",
    "SiameseExposureFusion",
    "ValidMaskedIBNRes",
    "TwinGlareC2PSA",
    "DySample2x",
    "TwinP2N3Fusion",
    "SlimTwinScaleFusion",
    "SlimTwinPANFusion",
]
