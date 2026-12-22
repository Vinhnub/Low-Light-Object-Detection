"""
ShadowGuard-YOLO11: Dichromatic Shadow & Reflection Suppression Modules (`net.Yolov11.shadow`).

Built cleanly on top of vanilla YOLOv11 (24-layer `origin/main` baseline, 100% COCO weight key
compatible, BN-free) to specifically prevent the detector from attending to cast shadows and
specular reflection ghosts in low-light scenes:

  1. `DichromaticShadowCueExtractor` (0 trainable params, FP32 optical physics):
     Extracts 6 shadow/reflection cues grounded in Shafer's Dichromatic Reflection Model:
       - `E_chi`:     Log-Chromaticity Gradient (Finlayson shadow-invariant material edge map)
       - `M_sh_edge`: Cast-Shadow Boundary Indicator `ReLU(E_lum - 0.85 * E_chi) * (1 - 0.5 * L)`
       - `M_penumbra`:Multi-scale local illumination deficit `(surr - L) / (surr + 0.05)`
       - `T_weber`:   Illumination-invariant Weber internal texture `||grad log(L + 0.05)||`
                      (protects dark real objects like black cars & dark clothes)
       - `M_spec`:    Specular / wet-road reflection ghost cue (bright & desaturated regions)
       - `L_raw`:     Max-channel Retinex illumination `max(R, G, B)`

  2. `ShadowSofteningStem` (~15K params, BN-free, exact-identity step-0 init):
     Predicts a bounded spatial local gamma exponent `Delta_gamma(x, y)` conditioned on
     `[RGB, M_penumbra, M_spec, E_chi]` to gently lift cast-shadow troughs and tame specular
     glare spikes before `L0` while preserving chromaticity ratios and flat letterbox borders.

  3. `ShadowSuppressC2PSA` (at `L10 C2PSA`, 20x20, ~26K params, BN-free):
     Predicts a semantic-conditional shadow/ghost probability map `P_sh_global` (combining `P5`
     object semantics with the 6 optical shadow cues so dark objects are protected), applies a
     strictly ONE-SIDED negative attention key bias `-softplus(beta) * P_sh * k_mod <= 0` inside
     `C2PSA` self-attention logits before softmax, reinforces shadow-free foreground affinity,
     and passes `P_sh_global` top-down to guide the Neck.

  4. `ShadowGatedNeck` (at `N3 80x80`, `N4 40x40`, `N5 20x20`, ~42K params, BN-free):
     Fuses the shared multi-scale dichromatic shadow pyramid with `P_sh_global` from `L10` to
     suppress cast-shadow blobs / phantom shadow contours (`1 - alpha_sup * P_sh`) and reinforce
     shadow-invariant material edges (`(1 - P_sh) * inv_feat`) right before detection.
"""

import math
from typing import List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from .common import C2PSA


class DichromaticShadowCueExtractor(nn.Module):
    """
    Zero-parameter optical physics shadow & reflection cue extractor in FP32.
    Produces 6 normalized maps `[E_chi, M_sh_edge, M_penumbra, T_weber, M_spec, L_raw]`
    at 1/4 input resolution (`160x160` for `640x640` inputs).
    """

    def __init__(self, chroma_eps: float = 0.005, weber_eps: float = 0.05):
        super().__init__()
        self.chroma_eps = float(chroma_eps)
        self.weber_eps = float(weber_eps)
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


class ShadowSofteningStem(nn.Module):
    """
    Lightweight BN-free Dichromatic Shadow-Softening Pre-Stem (~15K params).
    Predicts a bounded spatial local gamma exponent `Delta_gamma(x, y)` in `[-max_log_gamma, +max_log_gamma]`
    from `[RGB_1/4, M_penumbra, M_spec, E_chi]` to smoothly lift cast-shadow troughs and attenuate
    specular glare spikes before `L0` while preserving chromaticity ratios and flat letterbox borders.
    Exact identity at step 0 (`gamma_head` zero-init) with immediate non-zero gradient `x * ln(x)`.
    """

    def __init__(self, in_channels: int = 3, mid_ch: int = 24, max_log_gamma: float = 0.35):
        super().__init__()
        self.is_new_module = True
        self.in_channels = int(in_channels)
        self.mid_ch = int(mid_ch)
        self.max_log_gamma = float(max_log_gamma)
        gn = 4 if self.mid_ch % 4 == 0 else 1

        # Input: RGB (3) + [M_penumbra, M_spec, E_chi] (3) = 6 channels at 1/4 res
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
                stride=1,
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
        self.gamma_head = nn.Conv2d(
            self.mid_ch, 1, kernel_size=3, padding=1, padding_mode="replicate", bias=True
        )
        self.reset_shadow_priors()

    def reset_shadow_priors(self) -> None:
        nn.init.normal_(self.gamma_head.weight, mean=0.0, std=0.01)
        nn.init.zeros_(self.gamma_head.bias)

    def forward(self, x: torch.Tensor, cues_q: torch.Tensor) -> torch.Tensor:
        _, _, h, w = x.shape
        x_fp32 = x.float().clamp(0.0, 1.0)
        valid_mask = DichromaticShadowCueExtractor.detect_valid_mask(x_fp32)

        x_q = F.interpolate(x_fp32, size=cues_q.shape[-2:], mode="bilinear", align_corners=False)
        # Select [M_penumbra (idx 2), M_spec (idx 4), E_chi (idx 0)]
        sel_cues = torch.cat((cues_q[:, 2:3], cues_q[:, 4:5], cues_q[:, 0:1]), dim=1)
        feat = self.enc(torch.cat((x_q, sel_cues), dim=1).to(dtype=x.dtype))
        delta_g_low = self.max_log_gamma * torch.tanh(self.gamma_head(feat).float())

        with torch.amp.autocast(device_type=x.device.type, enabled=False):
            delta_g = F.interpolate(delta_g_low, size=(h, w), mode="bilinear", align_corners=False)
            gamma_map = torch.exp(delta_g)
            # Clamp lower bound to 1e-4 so d(x^g)/dg = x^g * ln(x) is always finite
            out = x_fp32.clamp(1e-4, 1.0).pow(gamma_map).clamp(0.0, 1.0)
            out = torch.where(valid_mask > 0.5, out, x_fp32)
        return out.to(dtype=x.dtype)


class ShadowSuppressC2PSA(nn.Module):
    """
    Semantic-Conditional Shadow-Suppressing Attention Adapter at `L10 C2PSA` (20x20, ~26K params, BN-free).
    Preserves 100% of pretrained COCO `C2PSA` state_dict keys:
      1. Fuses high-level `P5` object semantics with the 6 optical shadow/reflection cues to predict
         a globally disambiguated shadow probability map `P_sh_global in [0, 1]` (separating cast
         shadows & wet-road reflections from genuinely dark objects like black cars).
      2. Injects a strictly ONE-SIDED negative key bias `-softplus(beta) * P_sh * k_mod <= 0` into
         `C2PSA` attention logits prior to softmax (suppressing attention paid to shadow tokens),
         plus shadow-free foreground affinity weighted by `(1 - P_sh)`.
      3. Applies a bounded residual shadow-suppression gate to `C2PSA` output and returns
         `(out, P_sh_global)` to guide multi-scale Neck suppression.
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

        # Semantic-conditional shadow probability predictor
        self.shadow_head = nn.Conv2d(
            self.mid_ch, 1, kernel_size=3, padding=1, padding_mode="replicate", bias=True
        )
        # Strictly positive per-head shadow key suppression modulator
        self.head_key = nn.Conv2d(self.mid_ch, self.num_heads, kernel_size=1, bias=True)
        self.beta_sh_raw = nn.Parameter(torch.full((self.num_heads,), -1.2))

        # Shadow-free foreground Q-K affinity bias (gated by 1 - P_shadow)
        self.proj_q = nn.Conv2d(self.mid_ch, self.num_heads * self.aff_rank, kernel_size=1, bias=False)
        self.proj_k = nn.Conv2d(self.mid_ch, self.num_heads * self.aff_rank, kernel_size=1, bias=False)
        self.beta_fg = nn.Parameter(torch.full((self.num_heads,), self.alpha_init))

        # Output shadow-suppression + foreground reinforcement gate
        self.out_sup_gate = nn.Conv2d(
            self.mid_ch, 1, kernel_size=3, padding=1, padding_mode="replicate", bias=True
        )
        self.proj_fg = nn.Conv2d(self.mid_ch, self.feat_ch, kernel_size=1, bias=True)
        self.alpha_sup_logit = nn.Parameter(torch.tensor(-1.5))
        self.alpha_fg = nn.Parameter(torch.tensor(self.alpha_init))

        self.reset_shadow_priors()

    def reset_shadow_priors(self) -> None:
        nn.init.normal_(self.shadow_head.weight, mean=0.0, std=0.02)
        nn.init.constant_(self.shadow_head.bias, -1.5)  # sigmoid(-1.5) ~= 0.18 gentle start
        nn.init.normal_(self.head_key.weight, mean=0.0, std=0.02)
        nn.init.zeros_(self.head_key.bias)
        nn.init.kaiming_normal_(self.proj_q.weight, mode="fan_out", nonlinearity="linear")
        nn.init.kaiming_normal_(self.proj_k.weight, mode="fan_out", nonlinearity="linear")
        nn.init.normal_(self.out_sup_gate.weight, mean=0.0, std=0.02)
        nn.init.zeros_(self.out_sup_gate.bias)
        nn.init.normal_(self.proj_fg.weight, mean=0.0, std=0.02)
        nn.init.zeros_(self.proj_fg.bias)
        self.beta_sh_raw.data.fill_(-1.2)  # softplus(-1.2) ~= 0.26 gentle initial suppression
        self.beta_fg.data.fill_(self.alpha_init)
        self.alpha_sup_logit.data.fill_(-1.5)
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

        sh_logit = self.shadow_head(z_sh)
        key_raw = self.head_key(z_sh)
        uq_raw = self.proj_q(z_sh)
        uk_raw = self.proj_k(z_sh)

        with torch.amp.autocast(device_type=x.device.type, enabled=False):
            p_shadow = torch.sigmoid(sh_logit.float())  # (B, 1, H, W)
            p_sh_flat = p_shadow.reshape(b, 1, 1, n)

            # Strictly one-sided negative attention key bias on shadows/reflections
            beta_sh = F.softplus(self.beta_sh_raw.float()).view(1, self.num_heads, 1, 1)
            k_mod = F.softplus(key_raw.float().reshape(b, self.num_heads, 1, n))
            b_suppress = -beta_sh * p_sh_flat * k_mod

            # Shadow-free foreground affinity (vanishes on shadow keys)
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
            attn_bias = b_suppress + b_fg

        out = c2psa_mod(x, attn_bias=attn_bias)

        p_sh_t = p_shadow.to(dtype=dtype)
        sup_strength = (0.5 * torch.sigmoid(self.alpha_sup_logit)).to(dtype=dtype)
        sup_mask = sup_strength * p_sh_t * torch.sigmoid(self.out_sup_gate(z_sh))
        fg_boost = self.alpha_fg.to(dtype=dtype) * (1.0 - p_sh_t) * self.proj_fg(z_sh)
        out = out * (1.0 - sup_mask) + fg_boost
        return out, p_shadow


class ScaleShadowGate(nn.Module):
    """
    Single-scale Neck Shadow Suppression & Shadow-Invariant Boundary Gate (BN-free).
    Fuses local feature statistics + high-res dichromatic cues + global semantic shadow belief
    `P_sh_global` (from `L10`) to attenuate cast shadows / phantom shadow edges and reinforce
    shadow-invariant material boundaries (`E_chi`, `T_weber`).
    """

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
        gn = 4 if self.phys_ch % 4 == 0 else 1

        # Directional strip depthwise convs extract clean horizontal/vertical object contours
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

        # Input: [feat_mean, feat_max, phys_mean, p_sh_global, cues_6ch] = 10 channels
        gate_in = 4 + self.cue_ch
        self.shadow_gate = nn.Sequential(
            nn.Conv2d(gate_in, 16, kernel_size=3, padding=1, padding_mode="replicate", bias=False),
            nn.GroupNorm(4, 16),
            nn.SiLU(inplace=True),
            nn.Conv2d(16, 1, kernel_size=3, padding=1, padding_mode="replicate", bias=True),
        )
        self.alpha_sup_logit = nn.Parameter(torch.tensor(-1.5))
        self.alpha_inv = nn.Parameter(torch.tensor(self.alpha_init * 0.5))
        self.reset_shadow_priors()

    def reset_shadow_priors(self) -> None:
        nn.init.normal_(self.proj_inv.weight, mean=0.0, std=0.02)
        nn.init.zeros_(self.proj_inv.bias)
        nn.init.normal_(self.shadow_gate[3].weight, mean=0.0, std=0.02)
        nn.init.constant_(self.shadow_gate[3].bias, -1.5)
        self.alpha_sup_logit.data.fill_(-1.5)
        self.alpha_inv.data.fill_(self.alpha_init * 0.5)

    def forward(
        self,
        feat: torch.Tensor,
        phys_s: torch.Tensor,
        cues_s: torch.Tensor,
        p_sh_global: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        target_hw = feat.shape[-2:]
        dtype = feat.dtype

        if phys_s.shape[-2:] != target_hw:
            phys_s = F.interpolate(phys_s, size=target_hw, mode="bilinear", align_corners=False)
        if cues_s.shape[-2:] != target_hw:
            cues_s = F.adaptive_avg_pool2d(cues_s, target_hw)
        if p_sh_global is not None:
            p_glob = (
                F.interpolate(p_sh_global.float(), size=target_hw, mode="bilinear", align_corners=False)
                if p_sh_global.shape[-2:] != target_hw
                else p_sh_global.float()
            )
        else:
            p_glob = torch.zeros(
                (feat.shape[0], 1, target_hw[0], target_hw[1]),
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
        p_sh = torch.sigmoid(self.shadow_gate(gate_in))

        sup_scale = (0.5 * torch.sigmoid(self.alpha_sup_logit)).to(dtype=dtype)
        a_inv = self.alpha_inv.to(dtype=dtype)
        return feat * (1.0 - sup_scale * p_sh) + a_inv * (1.0 - p_sh) * self.proj_inv(p_ax)


class ShadowGatedNeck(nn.Module):
    """
    Multi-scale Dichromatic Shadow Suppression & Material Boundary Neck Adapter
    for `N3 (80x80)`, `N4 (40x40)`, and `N5 (20x20)` (~42K params, BN-free).
    """

    def __init__(
        self,
        neck_channels: Tuple[int, int, int] = (128, 256, 512),
        cue_ch: int = 6,
        phys_ch: int = 24,
        alpha_init: float = 0.1,
    ):
        super().__init__()
        self.is_new_module = True
        self.cue_ch = int(cue_ch)
        self.phys_ch = int(phys_ch)
        gn = 4 if self.phys_ch % 4 == 0 else 1

        # Shared dichromatic physics pyramid: 160x160 -> 80x80 -> 40x40 -> 20x20
        self.enc_n3 = nn.Sequential(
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

        self.gate_n3 = ScaleShadowGate(
            feat_ch=neck_channels[0], phys_ch=self.phys_ch, cue_ch=self.cue_ch, alpha_init=alpha_init
        )
        self.gate_n4 = ScaleShadowGate(
            feat_ch=neck_channels[1], phys_ch=self.phys_ch, cue_ch=self.cue_ch, alpha_init=alpha_init
        )
        self.gate_n5 = ScaleShadowGate(
            feat_ch=neck_channels[2], phys_ch=self.phys_ch, cue_ch=self.cue_ch, alpha_init=alpha_init
        )

    def reset_shadow_priors(self) -> None:
        self.gate_n3.reset_shadow_priors()
        self.gate_n4.reset_shadow_priors()
        self.gate_n5.reset_shadow_priors()

    def build_pyramid(
        self, cues_q: torch.Tensor, dtype: torch.dtype
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        p80 = self.enc_n3(cues_q.to(dtype=dtype))
        p40 = self.down_n4(p80)
        p20 = self.down_n5(p40)
        return p80, p40, p20

    def forward_scale(
        self,
        scale_idx: int,
        feat: torch.Tensor,
        phys_s: torch.Tensor,
        cues_q: torch.Tensor,
        p_sh_global: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        gates = (self.gate_n3, self.gate_n4, self.gate_n5)
        return gates[scale_idx](feat, phys_s, cues_q, p_sh_global=p_sh_global)


__all__ = [
    "DichromaticShadowCueExtractor",
    "ShadowSofteningStem",
    "ShadowSuppressC2PSA",
    "ScaleShadowGate",
    "ShadowGatedNeck",
]
