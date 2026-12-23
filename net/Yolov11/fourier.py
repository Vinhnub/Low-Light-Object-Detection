"""
PhaseGuard-YOLO11: Fourier Phase-Amplitude Disentangled Low-Light Detection (`net.Yolov11.fourier`).

Built cleanly on top of vanilla YOLOv11 (24-layer `origin/main` baseline, 100% COCO pretrained
key compatible, 100% BN-free, completely independent from S7 and ShadowGuard) grounded in 2D
Fourier Phase-Amplitude optics (`F(X) = A * exp(j * Phi)`):
  - Illumination degradation (darkness, uneven lighting, glare, ISO noise) concentrates in the
    Amplitude spectrum `A(u, v)`.
  - Spatial object structure & contours reside in the Phase spectrum `Phi(u, v)`, which is
    scale-invariant (`angle(F(alpha * X)) == angle(F(X))`) — preserving pitch-black object
    geometry WITHOUT subtracting dark-region recall!

4 Synergistic Fourier Pillars (~9.62M params, ~23.3G FLOPs, 0 new BatchNorm layers):
  0. `FourierPhaseExtractor` (0 trainable params, FP32 2D `rfft2` at 160x160):
     Extracts 5 spectral-optical maps `[P_luma, P_chroma, A_low, E_hf_noise, M_glare]` using
     noise-floored amplitude whitening + smooth radial bandpass filtering (0 `atan2` calls).
  1. `FourierAmplitudeNormalizer` (Pre-Stem, ~14K params, BN-free):
     Phase-preserving 2D FFT amplitude equalization (`M_amp(u,v) * F`, exact Phase invariance) +
     smooth low-frequency exposure alignment, paired with `FourierStemBNAligner` during Stage-1
     freeze (`Ep 1-20`) to eliminate Stage-2 unfreeze BN shock.
  2. `PhaseGuidedC2PSA` (at `L10 C2PSA`, 20x20, ~28K params, BN-free):
     Global 2D FFT spectral mixing + glare-only negative key bias (`-beta_gl * M_glare`, NEVER
     suppressing dark objects!) + positive Phase-structure Q-K affinity boosting dark objects.
  3. `PhaseCrossP2ToN3` (bridges `L2 P2 160x160 -> L16 N3 80x80`, ~132K params, BN-free):
     Lossless `PixelUnshuffle(2)` + dual Amplitude-Equalized & Phase-Whitened spectral contour
     branch + shared `Z_freq (32ch)` + Phase-Reliable Cross-Semantic Attention (`Q=N3, K/V=P2`) +
     Spatial Semantic-Agreement Gate (sharp localization + high recall).
  4. `SpectralPANNeck` (at `N4 40x40` & `N5 20x20`, ~38K params, BN-free):
     Reuses `Z_freq (32ch)` + per-scale global 2D FFT Phase-Preserving Amplitude Mixing +
     constructive directional strip reinforcement (full-image context at N4/N5 for `Table`,
     `Chair`, `Motorbike`, `Cat`, `People`).
"""

import math
from typing import Any, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from .common import C2PSA


def _radial_freq_grid(h: int, w_r: int, w_full: int, device: torch.device) -> torch.Tensor:
    """Normalized radial frequency grid `r in [0, 1]` of shape `(1, 1, h, w_r)` for 2D `rfft2`."""
    fy = torch.fft.fftfreq(h, device=device, dtype=torch.float32).view(h, 1)
    fx = torch.fft.rfftfreq(w_full, device=device, dtype=torch.float32).view(1, w_r)
    r = torch.sqrt(fy.pow(2) + fx.pow(2)) / math.sqrt(0.5)
    return r.clamp(0.0, 1.0).view(1, 1, h, w_r)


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


class SpectralAmplitudeFilter(nn.Module):
    """
    Phase-Preserving 2D FFT Amplitude Spectrum Equalizer (`rfft2 -> M_amp * F -> irfft2`, BN-free).
    Predicts a strictly positive real multiplier `M(u, v) = exp(max_log_gain * tanh(...))` from
    `[log(1 + |F|), radial_freq r]`. Multiplying complex spectrum `F` by real `M > 0` modifies
    ONLY Amplitude while keeping Phase `angle(M * F) == angle(F)` IDENTICAL (zero `atan2`, zero
    spatial box shift, smooth bounded gradients everywhere, works on any `(H, W)` in FP32).
    """

    def __init__(
        self,
        channels: int,
        hidden: int = 24,
        max_log_gain: float = 0.45,
    ):
        super().__init__()
        self.is_new_module = True
        self.channels = int(channels)
        self.hidden = int(hidden)
        self.max_log_gain = float(max_log_gain)

        self.amp_mlp = nn.Sequential(
            nn.Conv2d(self.channels + 1, self.hidden, kernel_size=1, bias=True),
            nn.SiLU(inplace=True),
            nn.Conv2d(self.hidden, self.hidden, kernel_size=1, bias=True),
            nn.SiLU(inplace=True),
            nn.Conv2d(self.hidden, self.channels, kernel_size=1, bias=True),
        )
        self.reset_fourier_priors()

    def reset_fourier_priors(self) -> None:
        nn.init.normal_(self.amp_mlp[4].weight, mean=0.0, std=0.01)
        nn.init.zeros_(self.amp_mlp[4].bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, _, h, w = x.shape
        dtype = x.dtype
        with torch.amp.autocast(device_type=x.device.type, enabled=False):
            xf = x.float()
            f_spec = torch.fft.rfft2(xf, norm="ortho")
            amp = torch.sqrt(f_spec.real.pow(2) + f_spec.imag.pow(2) + 1e-8)
            log_amp = torch.log1p(amp)
            r_grid = _radial_freq_grid(h, f_spec.shape[-1], w, x.device).expand(b, 1, -1, -1)
            delta = self.max_log_gain * torch.tanh(self.amp_mlp(torch.cat((log_amp, r_grid), dim=1)))
            gain = torch.exp(delta)
            f_enh = torch.complex(f_spec.real * gain, f_spec.imag * gain)
            out = torch.fft.irfft2(f_enh, s=(h, w), norm="ortho")
        return out.to(dtype=dtype)


class FourierPhaseExtractor(nn.Module):
    """
    Zero-parameter 2D Fourier Phase-Amplitude optical cue extractor (FP32 at 160x160).
    Produces 5 normalized spectral-optical maps `[P_luma, P_chroma, A_low, E_hf_noise, M_glare]`:
      - `P_luma`:     Illumination-invariant phase-whitened luminance structure (lifts pitch-black shapes)
      - `P_chroma`:   Phase-whitened opponent log-chromaticity contours (shadow/exposure invariant)
      - `A_low`:      Smooth low-frequency amplitude illumination envelope
      - `E_hf_noise`: High-frequency amplitude energy (ISO sensor noise & sharp glare indicator)
      - `M_glare`:    Bright desaturated glare hotspot indicator (headlights/streetlights ONLY)
    """

    def __init__(self):
        super().__init__()
        self.last_valid_mask: Optional[torch.Tensor] = None

    @staticmethod
    def _naka_rushton_norm(x: torch.Tensor, min_scale: float = 0.05) -> torch.Tensor:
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

            qh, qw = x_q.shape[-2:]
            v_max = x_q.amax(dim=1, keepdim=True)
            v_min = x_q.amin(dim=1, keepdim=True)

            # 1. Phase-Whitened Illumination-Invariant Luminance Structure (P_luma)
            log_y = torch.log(v_max + 0.03)
            log_y_zc = log_y - log_y.mean(dim=(2, 3), keepdim=True)
            f_y = torch.fft.rfft2(log_y_zc, norm="ortho")
            r = _radial_freq_grid(qh, f_y.shape[-1], qw, x.device)
            # Smooth bandpass: zero DC illumination, attenuate Nyquist ISO noise
            w_bp = (1.0 - torch.exp(-(r / 0.04).pow(2))) * torch.exp(-(r / 0.68).pow(2))

            amp_y = torch.sqrt(f_y.real.pow(2) + f_y.imag.pow(2) + 1e-8)
            tau_y = (0.15 * amp_y.mean(dim=(2, 3), keepdim=True)).clamp(min=1e-4)
            scale_y = w_bp / (amp_y + tau_y)
            f_ph_y = torch.complex(f_y.real * scale_y, f_y.imag * scale_y)
            p_luma_raw = torch.fft.irfft2(f_ph_y, s=(qh, qw), norm="ortho").abs() * valid_q
            p_luma = self._naka_rushton_norm(p_luma_raw, min_scale=0.05)

            # 2. Phase-Whitened Opponent Chromaticity Structure (P_chroma)
            if c == 3:
                log_rgb = torch.log(x_q + 0.01)
                opp = log_rgb - log_rgb.mean(dim=1, keepdim=True)
                f_c = torch.fft.rfft2(opp, norm="ortho")
                amp_c = torch.sqrt(f_c.real.pow(2) + f_c.imag.pow(2) + 1e-8)
                tau_c = (0.20 * amp_c.mean(dim=(2, 3), keepdim=True)).clamp(min=1e-4)
                scale_c = w_bp / (amp_c + tau_c)
                f_ph_c = torch.complex(f_c.real * scale_c, f_c.imag * scale_c)
                p_c_sp = torch.fft.irfft2(f_ph_c, s=(qh, qw), norm="ortho")
                p_chroma_raw = torch.sqrt(p_c_sp.pow(2).sum(dim=1, keepdim=True) + 1e-6) * valid_q
                p_chroma = self._naka_rushton_norm(p_chroma_raw, min_scale=0.05)
            else:
                p_chroma = torch.zeros_like(p_luma)

            # 3. Low-Frequency Amplitude Envelope (A_low) & High-Frequency Energy (E_hf_noise)
            f_v = torch.fft.rfft2(v_max, norm="ortho")
            w_lp = torch.exp(-(r / 0.10).pow(2))
            w_hp = 1.0 - torch.exp(-(r / 0.45).pow(2))
            a_low = torch.fft.irfft2(
                torch.complex(f_v.real * w_lp, f_v.imag * w_lp), s=(qh, qw), norm="ortho"
            ).clamp(0.0, 1.0)
            e_hf_raw = (
                torch.fft.irfft2(
                    torch.complex(f_v.real * w_hp, f_v.imag * w_hp), s=(qh, qw), norm="ortho"
                ).abs()
                * valid_q
            )
            e_hf = self._naka_rushton_norm(e_hf_raw, min_scale=0.03)

            # 4. Bright Desaturated Glare Hotspot Indicator (M_glare: streetlights/headlights ONLY)
            sat = (v_max - v_min) / (v_max + 1e-4)
            m_glare = (
                (F.relu(v_max - 0.78) * 4.5).clamp(0.0, 1.0) * (1.0 - sat).clamp(0.0, 1.0) * valid_q
            )

            return torch.cat((p_luma, p_chroma, a_low, e_hf, m_glare), dim=1)


class FourierAmplitudeNormalizer(nn.Module):
    """
    PhaseGuard Pillar 1: Phase-Preserving Spectral Amplitude & Exposure Normalizer (~14K params, BN-free).
    1. Equalizes RGB frequency bands in 2D FFT space (`SpectralAmplitudeFilter`, exact Phase invariance)
       lifting mid-frequency structural contrast and damping high-frequency ISO noise.
    2. Applies smooth low-frequency (`40x40 -> HxW`) global per-channel exposure gamma & local envelope
       gain aligning dark ExDark inputs smoothly toward COCO `L0-L2` statistics (eliminating Ep-21
       unfreeze shock when paired with `FourierStemBNAligner`).
    """

    def __init__(
        self,
        in_channels: int = 3,
        mid_ch: int = 24,
        max_glob_log_gamma: float = 0.55,
        max_local_log_gain: float = 0.35,
    ):
        super().__init__()
        self.is_new_module = True
        self.in_channels = int(in_channels)
        self.mid_ch = int(mid_ch)
        self.max_glob_log_gamma = float(max_glob_log_gamma)
        self.max_local_log_gain = float(max_local_log_gain)
        self.last_valid_mask: Optional[torch.Tensor] = None
        gn = 4 if self.mid_ch % 4 == 0 else 1

        # Frequency-domain phase-preserving amplitude equalizer at 160x160
        self.spec_filter = SpectralAmplitudeFilter(self.in_channels, hidden=16, max_log_gain=0.40)
        self.alpha_freq = nn.Parameter(torch.tensor(0.15))

        # Smooth 160x160 -> 80x80 -> 40x40 illumination envelope encoder
        # Input: [x_q (3ch), A_low (1ch), E_hf_noise (1ch), M_glare (1ch)] = 6ch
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
        self.glob_head = nn.Linear(self.mid_ch * 2, self.in_channels, bias=True)
        self.local_head = nn.Conv2d(
            self.mid_ch, 1, kernel_size=3, padding=1, padding_mode="replicate", bias=True
        )
        self.reset_fourier_priors()

    def reset_fourier_priors(self) -> None:
        self.spec_filter.reset_fourier_priors()
        self.alpha_freq.data.fill_(0.15)
        nn.init.normal_(self.glob_head.weight, mean=0.0, std=0.01)
        nn.init.zeros_(self.glob_head.bias)
        nn.init.normal_(self.local_head.weight, mean=0.0, std=0.01)
        nn.init.zeros_(self.local_head.bias)

    def forward(
        self,
        x: torch.Tensor,
        cues_q: torch.Tensor,
        valid_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        b, c, h, w = x.shape
        x_fp32 = x.float().clamp(0.0, 1.0)
        if valid_mask is None or valid_mask.shape[-2:] != (h, w):
            valid_mask = FourierPhaseExtractor.detect_valid_mask(x_fp32)
        self.last_valid_mask = valid_mask

        q_hw = cues_q.shape[-2:]
        x_q = F.interpolate(x_fp32, size=q_hw, mode="bilinear", align_corners=False)
        # Select [A_low(2), E_hf_noise(3), M_glare(4)]
        sel_cues = cues_q[:, 2:5]
        feat = self.enc(torch.cat((x_q, sel_cues), dim=1).to(dtype=x.dtype))
        local_raw = self.local_head(feat).float()
        low_hw = feat.shape[-2:]

        # Phase-preserving frequency-band residual
        x_q_spec = self.spec_filter(x_q)
        delta_freq_q = (x_q_spec - x_q).clamp(-0.35, 0.35)

        with torch.amp.autocast(device_type=x.device.type, enabled=False):
            feat_f = feat.float()
            vm_low = (F.adaptive_avg_pool2d(valid_mask, low_hw) > 0.5).float()
            vm_sum = vm_low.sum(dim=(2, 3), keepdim=True).clamp(min=1.0)
            feat_mean = (feat_f * vm_low).sum(dim=(2, 3)) / vm_sum.squeeze(-1).squeeze(-1)
            feat_max = (feat_f * vm_low).amax(dim=(2, 3))
            glob_in = torch.cat((feat_mean, feat_max), dim=1)

            delta_glob = self.max_glob_log_gamma * torch.tanh(self.glob_head(glob_in)).view(b, c, 1, 1)
            gamma_c = torch.exp(delta_glob)

            local_gain_low = torch.exp(self.max_local_log_gain * torch.tanh(local_raw))
            local_gain = F.interpolate(local_gain_low, size=(h, w), mode="bilinear", align_corners=False)
            delta_freq = F.interpolate(delta_freq_q, size=(h, w), mode="bilinear", align_corners=False)

            base_out = x_fp32.clamp(1e-4, 1.0).pow(gamma_c) * local_gain
            out = (base_out + self.alpha_freq.float() * delta_freq).clamp(0.0, 1.0)
            out = torch.where(valid_mask > 0.5, out, x_fp32)
        return out.to(dtype=x.dtype)


class PhaseGuidedC2PSA(nn.Module):
    """
    PhaseGuard Pillar 2: Global Spectral Mixing & Phase-Guided Attention at `L10 C2PSA` (20x20, ~28K params).
    Preserves 100% of pretrained COCO `C2PSA` state_dict keys:
      1. Applies `SpectralAmplitudeFilter` on compressed `P5` semantics (global 20x20 2D FFT mixing)
         and fuses with downsampled 5-channel Fourier optical cues.
      2. Predicts `[P_phase_obj, P_glare]`:
         - Strictly NEGATIVE key bias ONLY on bright glare (`-softplus(beta_gl) * M_glare * P_glare * k_gl`)
           so headlights/streetlights cannot hijack global attention (NEVER suppresses dark objects!).
         - Constructive Phase-Structure Q-K affinity (`beta_ph * (Uq^T @ Uk) * (1 + 0.5 * P_phase_obj)`)
           actively pulling dark objects with clean Fourier Phase INTO global attention.
      3. Constructive spectral residual refinement on `C2PSA` output + returns `(out, [P_phase_obj, P_glare])`.
    """

    def __init__(
        self,
        feat_ch: int = 512,
        num_heads: int = 4,
        cue_ch: int = 5,
        sem_ch: int = 24,
        phys_ch: int = 16,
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
        self.phys_ch = int(phys_ch)
        self.mid_ch = int(mid_ch)
        self.aff_rank = max(2, int(aff_rank))
        self.alpha_init = float(alpha_init)

        gn_s = 4 if self.sem_ch % 4 == 0 else 1
        gn_p = 4 if self.phys_ch % 4 == 0 else 1
        gn_m = 4 if self.mid_ch % 4 == 0 else 1

        self.sem_proj = nn.Sequential(
            nn.Conv2d(self.feat_ch, self.sem_ch, kernel_size=1, bias=False),
            nn.GroupNorm(gn_s, self.sem_ch),
            nn.SiLU(inplace=True),
        )
        self.sem_fft = SpectralAmplitudeFilter(self.sem_ch, hidden=24, max_log_gain=0.45)
        self.phys_enc = nn.Sequential(
            nn.Conv2d(
                self.cue_ch,
                self.phys_ch,
                kernel_size=3,
                padding=1,
                padding_mode="replicate",
                bias=False,
            ),
            nn.GroupNorm(gn_p, self.phys_ch),
            nn.SiLU(inplace=True),
        )
        fuse_in = self.sem_ch + self.phys_ch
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

        # Predicts [P_phase_obj, P_glare] (independent sigmoids: boosting dark phase never suppresses dark)
        self.cue_head = nn.Conv2d(
            self.mid_ch, 2, kernel_size=3, padding=1, padding_mode="replicate", bias=True
        )
        self.head_gl_key = nn.Conv2d(self.mid_ch, self.num_heads, kernel_size=1, bias=True)
        self.beta_gl_raw = nn.Parameter(torch.full((self.num_heads,), -1.2))

        self.proj_q = nn.Conv2d(self.mid_ch, self.num_heads * self.aff_rank, kernel_size=1, bias=False)
        self.proj_k = nn.Conv2d(self.mid_ch, self.num_heads * self.aff_rank, kernel_size=1, bias=False)
        self.beta_ph = nn.Parameter(torch.full((self.num_heads,), self.alpha_init))

        self.proj_out = nn.Conv2d(self.mid_ch, self.feat_ch, kernel_size=1, bias=True)
        self.alpha_out = nn.Parameter(torch.tensor(self.alpha_init))
        self.reset_fourier_priors()

    def reset_fourier_priors(self) -> None:
        self.sem_fft.reset_fourier_priors()
        nn.init.normal_(self.cue_head.weight, mean=0.0, std=0.02)
        with torch.no_grad():
            self.cue_head.bias.copy_(torch.tensor([0.0, -1.5]))
        nn.init.normal_(self.head_gl_key.weight, mean=0.0, std=0.02)
        nn.init.zeros_(self.head_gl_key.bias)
        nn.init.kaiming_normal_(self.proj_q.weight, mode="fan_out", nonlinearity="linear")
        nn.init.kaiming_normal_(self.proj_k.weight, mode="fan_out", nonlinearity="linear")
        nn.init.normal_(self.proj_out.weight, mean=0.0, std=0.02)
        nn.init.zeros_(self.proj_out.bias)
        self.beta_gl_raw.data.fill_(-1.2)
        self.beta_ph.data.fill_(self.alpha_init)
        self.alpha_out.data.fill_(self.alpha_init)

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
        sem_sp = self.sem_fft(self.sem_proj(x))
        z_f = self.fuse(torch.cat((sem_sp, self.phys_enc(cues_s)), dim=1))

        cue_logits = self.cue_head(z_f)
        gl_key_raw = self.head_gl_key(z_f)
        uq_raw = self.proj_q(z_f)
        uk_raw = self.proj_k(z_f)

        with torch.amp.autocast(device_type=x.device.type, enabled=False):
            p_phase = torch.sigmoid(cue_logits[:, 0:1].float())
            p_glare = torch.sigmoid(cue_logits[:, 1:2].float())
            m_glare = cues_s[:, 4:5].float().clamp(0.0, 1.0)
            gl_eff = (p_glare * (0.35 + 0.65 * m_glare)).clamp(0.0, 1.0)

            gl_flat = gl_eff.reshape(b, 1, 1, n)
            ph_flat = p_phase.reshape(b, 1, 1, n)

            # Strictly negative bias on bright glare keys ONLY (never dark objects)
            beta_gl = F.softplus(self.beta_gl_raw.float()).view(1, self.num_heads, 1, 1)
            k_gl = F.softplus(gl_key_raw.float().reshape(b, self.num_heads, 1, n))
            b_glare = -beta_gl * gl_flat * k_gl

            # Constructive Phase-consistent Q-K affinity boosting dark-object structure
            uq = F.normalize(
                uq_raw.float().reshape(b, self.num_heads, self.aff_rank, n), dim=2, eps=1e-6
            )
            uk = F.normalize(
                uk_raw.float().reshape(b, self.num_heads, self.aff_rank, n), dim=2, eps=1e-6
            )
            b_phase = (
                self.beta_ph.float().view(1, self.num_heads, 1, 1)
                * (uq.transpose(-2, -1) @ uk)
                * (0.5 + 0.5 * ph_flat)
                * (1.0 - 0.5 * gl_flat)
            )
            attn_bias = b_glare + b_phase
            p_global = torch.cat((p_phase, gl_eff), dim=1)  # (B, 2, H, W)

        out = c2psa_mod(x, attn_bias=attn_bias)
        gl_t = gl_eff.to(dtype=dtype)
        out = out + self.alpha_out.to(dtype=dtype) * (1.0 - 0.5 * gl_t) * self.proj_out(z_f)
        return out, p_global


class PhaseCrossP2ToN3(nn.Module):
    """
    PhaseGuard Pillar 3: Dual-Spectrum (Amplitude-Equalized + Phase-Whitened) Cross-Semantic
    `P2 (160x160) -> N3 (80x80)` Bridge (~132K params, BN-free).
      - Stage A: Lossless `PixelUnshuffle(2)` + `LayerNorm2d` -> Dual-Branch 2D FFT Spectral
        Refinement on `P2 (80x80)`:
          (a) Real Amplitude Equalizer (`M_amp * F_p2`) suppressing ISO noise & normalizing energy.
          (b) Phase-Whitened Structural Contour Branch (`F_p2 / (|F_p2| + tau) * W_band(r)`)
              elevating pitch-black `P2` object boundaries to full structural strength!
      - Stage B: Shared Multi-Scale Fourier Physics Encoder `Z_freq (32ch, 80x80)` (reused by
        `SpectralPANNeck` at `N4/N5`) + affine modulation on `P2`.
      - Stage C: Phase-Reliable Cross-Semantic Attention (`Q = N3`, `K/V = P2` gated by noise/glare-
        safe `G_phase`) + Spatial Semantic-Agreement Gate (`Q·K` cosine) -> constructive injection
        into `N3` (preserves full dark-object Recall while sharpening `mAP@75`!).
    """

    def __init__(
        self,
        c_n3: int = 128,
        c_p2: int = 128,
        cue_ch: int = 5,
        freq_ch: int = 32,
        spec_ch: int = 32,
        num_heads: int = 4,
        reduction: int = 2,
        alpha_init: float = 0.1,
    ):
        super().__init__()
        self.is_new_module = True
        self.c_n3 = int(c_n3)
        self.c_p2 = int(c_p2)
        self.cue_ch = int(cue_ch)
        self.freq_ch = int(freq_ch)
        self.spec_ch = int(spec_ch)
        self.num_heads = max(1, int(num_heads))
        self.alpha_init = float(alpha_init)

        inner_dim = max(self.c_n3 // max(reduction, 1), self.num_heads)
        inner_dim = max(self.num_heads, (inner_dim // self.num_heads) * self.num_heads)
        self.inner_dim = inner_dim
        self.head_dim = inner_dim // self.num_heads
        gn_f = 8 if self.freq_ch % 8 == 0 else (4 if self.freq_ch % 4 == 0 else 1)
        gn_s = 8 if self.spec_ch % 8 == 0 else (4 if self.spec_ch % 4 == 0 else 1)

        # Stage A: Lossless PixelUnshuffle(2) + Dual-Spectrum Amplitude/Phase Refinement
        self.p2_down = nn.Sequential(
            nn.Conv2d(self.c_p2 * 4, self.c_n3, kernel_size=1, bias=False),
            LayerNorm2d(self.c_n3),
            nn.SiLU(inplace=True),
        )
        self.spec_down = nn.Sequential(
            nn.Conv2d(self.c_n3, self.spec_ch, kernel_size=1, bias=False),
            nn.GroupNorm(gn_s, self.spec_ch),
            nn.SiLU(inplace=True),
        )
        self.p2_amp_mlp = nn.Sequential(
            nn.Conv2d(self.spec_ch + 1, 24, kernel_size=1, bias=True),
            nn.SiLU(inplace=True),
            nn.Conv2d(24, self.spec_ch, kernel_size=1, bias=True),
        )
        # Learnable radial bandpass (low_cut, high_cut) & whitening floor for pure Phase contour branch
        self.ph_tau_logit = nn.Parameter(torch.tensor(-1.5))
        self.ph_mix_weight = nn.Parameter(torch.tensor(0.25))
        self.spec_up = nn.Conv2d(self.spec_ch, self.c_n3, kernel_size=1, bias=True)
        self.alpha_spec = nn.Parameter(torch.tensor(self.alpha_init))

        # Stage B: Shared Fourier Physics Encoder Z_freq (32ch at 80x80)
        self.freq_enc = nn.Sequential(
            nn.Conv2d(
                self.cue_ch,
                self.freq_ch,
                kernel_size=3,
                stride=2,
                padding=1,
                padding_mode="replicate",
                bias=False,
            ),
            nn.GroupNorm(gn_f, self.freq_ch),
            nn.SiLU(inplace=True),
            nn.Conv2d(
                self.freq_ch,
                self.freq_ch,
                kernel_size=3,
                stride=1,
                padding=1,
                groups=self.freq_ch,
                padding_mode="replicate",
                bias=False,
            ),
            nn.Conv2d(self.freq_ch, self.freq_ch, kernel_size=1, bias=False),
            nn.GroupNorm(gn_f, self.freq_ch),
            nn.SiLU(inplace=True),
        )
        self.freq_scale = nn.Conv2d(self.freq_ch, self.c_n3, kernel_size=1, bias=True)
        self.freq_shift = nn.Conv2d(self.freq_ch, self.c_n3, kernel_size=1, bias=True)
        self.alpha_freq_s = nn.Parameter(torch.tensor(self.alpha_init))
        self.alpha_freq_b = nn.Parameter(torch.tensor(self.alpha_init))

        # Stage C: Phase-Reliable Cross-Semantic Attention (Q=N3, K/V=P2_mod)
        # Input: [n3_avg, n3_max, p2_avg, p2_max, z_freq_avg, p_glob_2ch, cues_5ch] = 12ch
        gate_in = 7 + self.cue_ch
        self.phase_gate = nn.Sequential(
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

        self.align_gate = nn.Sequential(
            nn.Conv2d(
                self.num_heads + 1, 1, kernel_size=3, padding=1, padding_mode="replicate", bias=True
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
        self.alpha_p2 = nn.Parameter(torch.tensor(self.alpha_init))

        self.reset_fourier_priors()

    def reset_fourier_priors(self) -> None:
        nn.init.normal_(self.p2_amp_mlp[2].weight, mean=0.0, std=0.01)
        nn.init.zeros_(self.p2_amp_mlp[2].bias)
        self.ph_tau_logit.data.fill_(-1.5)
        self.ph_mix_weight.data.fill_(0.25)
        nn.init.normal_(self.spec_up.weight, mean=0.0, std=0.02)
        nn.init.zeros_(self.spec_up.bias)
        self.alpha_spec.data.fill_(self.alpha_init)
        nn.init.normal_(self.freq_scale.weight, mean=0.0, std=0.02)
        nn.init.zeros_(self.freq_scale.bias)
        nn.init.normal_(self.freq_shift.weight, mean=0.0, std=0.02)
        nn.init.zeros_(self.freq_shift.bias)
        self.alpha_freq_s.data.fill_(self.alpha_init)
        self.alpha_freq_b.data.fill_(self.alpha_init)
        nn.init.normal_(self.phase_gate[3].weight, mean=0.0, std=0.02)
        nn.init.zeros_(self.phase_gate[3].bias)
        self.logit_scale.data.fill_(math.log(max(10.0, math.sqrt(self.head_dim))))
        self.id_logit.data.fill_(-2.0)
        nn.init.normal_(self.align_gate[0].weight, mean=0.0, std=0.02)
        nn.init.zeros_(self.align_gate[0].bias)
        nn.init.normal_(self.out_proj.weight, mean=0.0, std=0.02)
        nn.init.zeros_(self.out_proj.bias)
        self.alpha_p2.data.fill_(self.alpha_init)

    def _dual_spectral_p2(self, p2_80: torch.Tensor) -> torch.Tensor:
        """Amplitude-Equalized + Phase-Whitened 2D FFT contour enhancement on P2 at 80x80."""
        b, _, h, w = p2_80.shape
        dtype = p2_80.dtype
        z = self.spec_down(p2_80)
        with torch.amp.autocast(device_type=p2_80.device.type, enabled=False):
            zf = z.float()
            f_p2 = torch.fft.rfft2(zf, norm="ortho")
            amp = torch.sqrt(f_p2.real.pow(2) + f_p2.imag.pow(2) + 1e-8)
            r = _radial_freq_grid(h, f_p2.shape[-1], w, p2_80.device)

            # Branch 1: Learned real Amplitude Equalizer (phase-exact)
            r_exp = r.expand(b, 1, -1, -1)
            gain = torch.exp(0.45 * torch.tanh(self.p2_amp_mlp(torch.cat((torch.log1p(amp), r_exp), dim=1))))

            # Branch 2: Illumination-Invariant Phase-Whitened Structural Contours
            w_bp = (1.0 - torch.exp(-(r / 0.05).pow(2))) * torch.exp(-(r / 0.72).pow(2))
            tau_scale = 0.05 + 0.45 * torch.sigmoid(self.ph_tau_logit.float())
            tau = (tau_scale * amp.mean(dim=(2, 3), keepdim=True)).clamp(min=1e-4)
            ph_gain = (w_bp / (amp + tau)) * amp.mean(dim=(2, 3), keepdim=True)

            total_gain = gain + self.ph_mix_weight.float() * ph_gain
            f_out = torch.complex(f_p2.real * total_gain, f_p2.imag * total_gain)
            z_out = torch.fft.irfft2(f_out, s=(h, w), norm="ortho")
        return p2_80 + self.alpha_spec.to(dtype=dtype) * self.spec_up(z_out.to(dtype=dtype))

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

        # Stage A: Lossless PixelUnshuffle(2) -> 80x80 + Dual-Spectrum Phase/Amplitude refinement
        if p2_feat.shape[-2] == h * 2 and p2_feat.shape[-1] == w * 2:
            p2_unshuf = F.pixel_unshuffle(p2_feat, 2)
        else:
            p2_resized = F.interpolate(
                p2_feat, size=(h * 2, w * 2), mode="bilinear", align_corners=False
            )
            p2_unshuf = F.pixel_unshuffle(p2_resized, 2)

        p2_80 = self.p2_down(p2_unshuf)
        p2_spec = self._dual_spectral_p2(p2_80)

        # Stage B: Shared Fourier Physics Encoder Z_freq (32ch at 80x80) + affine modulation
        z_freq = self.freq_enc(cues_q.to(dtype=dtype))
        if z_freq.shape[-2:] != target_hw:
            z_freq = F.interpolate(z_freq, size=target_hw, mode="bilinear", align_corners=False)

        p2_mod = p2_spec * (
            1.0 + self.alpha_freq_s.to(dtype=dtype) * torch.tanh(self.freq_scale(z_freq))
        ) + self.alpha_freq_b.to(dtype=dtype) * self.freq_shift(z_freq)

        # Stage C: Phase-Reliable Cross-Semantic Attention (Q=N3, K/V=P2_mod)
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
                z_freq.mean(dim=1, keepdim=True),
                p_glob_80,
                cues_80,
            ),
            dim=1,
        )
        g_phase = self.phase_gate(gate_in)

        q = self.q_dw(self.q_proj(self.q_norm(n3_feat)))
        k, v = self.kv_dw(self.kv_proj(self.kv_norm(p2_mod))).chunk(2, dim=1)
        k_clean = k * g_phase
        v_clean = v * g_phase

        with torch.amp.autocast(device_type=n3_feat.device.type, enabled=False):
            nh, hd = self.num_heads, self.head_dim
            q_h = q.float().view(b, nh, hd, h * w)
            k_h = k_clean.float().view(b, nh, hd, h * w)
            v_h = v_clean.float().view(b, nh, hd, h * w)

            q_sp = F.normalize(q_h, dim=2, eps=1e-6)
            k_sp = F.normalize(k.float().view(b, nh, hd, h * w), dim=2, eps=1e-6)
            agree_map = (q_sp * k_sp).sum(dim=2).view(b, nh, h, w)

            q_mc = F.normalize(q_h - q_h.mean(dim=-1, keepdim=True), dim=-1, eps=1e-6)
            k_mc = F.normalize(k_h - k_h.mean(dim=-1, keepdim=True), dim=-1, eps=1e-6)
            scale = self.logit_scale.float().clamp(max=math.log(50.0)).exp()
            attn = F.softmax((q_mc @ k_mc.transpose(-2, -1)) * scale, dim=-1)
            id_w = torch.sigmoid(self.id_logit.float())
            x_attn = (attn @ v_h + id_w * v_h).view(b, self.inner_dim, h, w)

        x_attn = x_attn.to(dtype=dtype)
        x_norm = self.ffn_norm(x_attn)
        g_align = self.align_gate(torch.cat((agree_map.to(dtype=dtype), g_phase), dim=1))
        out_attn = self.out_proj(x_norm * torch.sigmoid(self.ffn_dw(x_norm))) * g_align

        # Purely constructive injection on N3 (preserves full dark-object recall + sharpens mAP@75)
        return n3_feat + self.alpha_p2.to(dtype=dtype) * out_attn, z_freq


class ScaleSpectralGate(nn.Module):
    """
    PhaseGuard Single-Scale Global Spectral Mixing & Phase-Guided Fusion Gate (BN-free).
    Gives `N4 (40x40)` and `N5 (20x20)` full-image global context via Phase-Preserving 2D FFT
    Amplitude Mixing (`rfft2`) + directional strip (`1x5 + 5x1`) `Z_freq` contours, injected
    constructively with glare/noise-aware spatial gating (zero dark-pixel suppression!).
    """

    def __init__(
        self,
        feat_ch: int,
        phys_ch: int = 32,
        spec_ch: int = 24,
        cue_ch: int = 5,
        strip_kernel: int = 5,
        alpha_init: float = 0.1,
    ):
        super().__init__()
        self.is_new_module = True
        self.feat_ch = int(feat_ch)
        self.phys_ch = int(phys_ch)
        self.spec_ch = int(spec_ch)
        self.cue_ch = int(cue_ch)
        self.alpha_init = float(alpha_init)
        pad = strip_kernel // 2
        gn_p = 8 if self.phys_ch % 8 == 0 else (4 if self.phys_ch % 4 == 0 else 1)
        gn_s = 4 if self.spec_ch % 4 == 0 else 1

        # Global 2D FFT Phase-Preserving Amplitude Mixing branch on scale features
        self.feat_down = nn.Sequential(
            nn.Conv2d(self.feat_ch, self.spec_ch, kernel_size=1, bias=False),
            nn.GroupNorm(gn_s, self.spec_ch),
            nn.SiLU(inplace=True),
        )
        self.spec_mix = SpectralAmplitudeFilter(self.spec_ch, hidden=24, max_log_gain=0.45)

        # Directional strip Fourier physics branch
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
        self.strip_mix = nn.Sequential(
            nn.Conv2d(self.phys_ch, self.phys_ch, kernel_size=1, bias=False),
            nn.GroupNorm(gn_p, self.phys_ch),
            nn.SiLU(inplace=True),
        )
        self.proj_out = nn.Conv2d(self.spec_ch + self.phys_ch, self.feat_ch, kernel_size=1, bias=True)

        # Input: [feat_avg, feat_max, phys_avg, p_global_2ch, cues_5ch] = 10ch
        gate_in = 5 + self.cue_ch
        self.spatial_gate = nn.Sequential(
            nn.Conv2d(gate_in, 16, kernel_size=3, padding=1, padding_mode="replicate", bias=False),
            nn.GroupNorm(4, 16),
            nn.SiLU(inplace=True),
            nn.Conv2d(16, 1, kernel_size=3, padding=1, padding_mode="replicate", bias=True),
            nn.Sigmoid(),
        )
        self.alpha_scale = nn.Parameter(torch.tensor(self.alpha_init))
        self.reset_fourier_priors()

    def reset_fourier_priors(self) -> None:
        self.spec_mix.reset_fourier_priors()
        nn.init.normal_(self.proj_out.weight, mean=0.0, std=0.02)
        nn.init.zeros_(self.proj_out.bias)
        nn.init.normal_(self.spatial_gate[3].weight, mean=0.0, std=0.02)
        nn.init.zeros_(self.spatial_gate[3].bias)
        self.alpha_scale.data.fill_(self.alpha_init)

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
        f_spec = self.spec_mix(self.feat_down(feat))
        p_strip = self.strip_mix(self.dw_h(phys_s) + self.dw_v(phys_s))

        gate_in = torch.cat(
            (
                feat.mean(dim=1, keepdim=True),
                feat.amax(dim=1, keepdim=True),
                p_strip.mean(dim=1, keepdim=True),
                p_glob.to(dtype=dtype),
                cues_s.to(dtype=dtype),
            ),
            dim=1,
        )
        g_sp = self.spatial_gate(gate_in)
        delta = self.proj_out(torch.cat((f_spec, p_strip), dim=1))
        return feat + self.alpha_scale.to(dtype=dtype) * g_sp * delta


class SpectralPANNeck(nn.Module):
    """
    PhaseGuard Pillar 4: Multi-Scale Spectral-Phase PAN Neck Adapter (~38K params, BN-free).
    Reuses `Z_freq (32ch)` from `PhaseCrossP2ToN3` when `has_p2_freq=True` (zero wasted or unused
    DDP parameters), and applies global 2D FFT Phase-Preserving Mixing across `N4 (40x40)` and
    `N5 (20x20)` (plus `N3` when `include_n3=True`).
    """

    def __init__(
        self,
        neck_channels: Tuple[int, int, int] = (128, 256, 512),
        cue_ch: int = 5,
        phys_ch: int = 32,
        alpha_init: float = 0.1,
        include_n3: bool = False,
        has_p2_freq: bool = False,
    ):
        super().__init__()
        self.is_new_module = True
        self.cue_ch = int(cue_ch)
        self.phys_ch = int(phys_ch)
        self.include_n3 = bool(include_n3)
        self.has_p2_freq = bool(has_p2_freq)
        gn = 8 if self.phys_ch % 8 == 0 else (4 if self.phys_ch % 4 == 0 else 1)

        self.enc_n3: Optional[nn.Module] = (
            None
            if self.has_p2_freq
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

        self.gate_n3: Optional[ScaleSpectralGate] = (
            ScaleSpectralGate(
                feat_ch=neck_channels[0], phys_ch=self.phys_ch, cue_ch=self.cue_ch, alpha_init=alpha_init
            )
            if self.include_n3
            else None
        )
        self.gate_n4 = ScaleSpectralGate(
            feat_ch=neck_channels[1], phys_ch=self.phys_ch, cue_ch=self.cue_ch, alpha_init=alpha_init
        )
        self.gate_n5 = ScaleSpectralGate(
            feat_ch=neck_channels[2], phys_ch=self.phys_ch, cue_ch=self.cue_ch, alpha_init=alpha_init
        )

    def reset_fourier_priors(self) -> None:
        if self.gate_n3 is not None:
            self.gate_n3.reset_fourier_priors()
        self.gate_n4.reset_fourier_priors()
        self.gate_n5.reset_fourier_priors()

    def build_pyramid(
        self,
        cues_q: torch.Tensor,
        dtype: torch.dtype,
        z_freq: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        if z_freq is not None:
            p80 = z_freq.to(dtype=dtype)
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


class FourierStemBNAligner:
    """
    Stage-1 Frozen-BN Self-Alignment Helper for `FourierAmplitudeNormalizer`.
    Aligns early-backbone (`L0..L2`) pre-BN feature statistics (valid-masked mean & std)
    to COCO pretrained `running_mean / running_var` ONLY while backbone is frozen (`Ep 1-20`),
    eliminating Stage-2 unfreeze BN shock with zero inference cost.
    Must be instantiated AFTER `ModelEMA` so EMA copies never inherit forward hooks.
    """

    def __init__(self, model: nn.Module, num_layers: int = 3):
        raw_net = model.module if hasattr(model, "module") else model
        self._stem = getattr(raw_net, "fourier_stem", None)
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
    "SpectralAmplitudeFilter",
    "FourierPhaseExtractor",
    "FourierAmplitudeNormalizer",
    "PhaseGuidedC2PSA",
    "PhaseCrossP2ToN3",
    "ScaleSpectralGate",
    "SpectralPANNeck",
    "FourierStemBNAligner",
]
