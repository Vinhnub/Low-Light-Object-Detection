"""
ShadowGuard-YOLO11 v2: Dichromatic Shadow-Disentangled Suppression & Dark-Object Rescue (`net.Yolov11.shadow`).

Built cleanly on top of vanilla YOLOv11 (24-layer `origin/main` baseline, 100% COCO weight key
compatible, BN-free) with explicit 3-way disentanglement `[P_cast_shadow, P_dark_obj, P_neutral]`:

  1. `DichromaticShadowCueExtractor` (0 trainable params, FP32 optical physics at 160x160):
     Extracts 6 shadow/reflection cues grounded in Shafer's Dichromatic Reflection Model:
       - `E_chi`:     Log-Chromaticity Gradient (Finlayson shadow-invariant material edge map)
       - `M_sh_edge`: Cast-Shadow Boundary Indicator `ReLU(E_lum - 0.85 * E_chi) * (1 - 0.5 * L)`
       - `M_penumbra`:Multi-scale local illumination deficit (36px / 84px / 168px)
       - `T_weber`:   Illumination-invariant Weber internal texture `||grad log(L + 0.05)||`
       - `M_spec`:    Specular / wet-road reflection ghost cue (bright & desaturated regions)
       - `L_raw`:     Max-channel Retinex illumination `max(R, G, B)`

  2. `ShadowSuppressC2PSA` (at `L10 C2PSA`, 20x20, ~25K params, BN-free):
     Predicts a mutually exclusive 3-way semantic-conditional map `[P_sh, P_dark, P_neu]`:
       - Cast-shadow / reflection keys (`P_sh`) receive a strictly NEGATIVE attention key bias
         `-softplus(beta_sh) * P_sh * k_sh <= 0` suppressing attention to shadows.
       - Dark real objects in shadow (`P_dark`, e.g., black motorbike/cat/chair/table) receive a
         bounded POSITIVE rescue bias `+softplus(beta_dk) * P_dark * sigmoid(k_dk)` so recall on
         dark objects is actively protected.
       - Passes `P_global = [P_sh_global, P_dark_global]` top-down to guide P2->N3 and Neck scales.

  3. `ShadowDisentangledP2ToN3` (bridges `L2 P2 160x160 -> L16 N3 80x80`, ~96K params, BN-free):
     Scrubs cast-shadow contours (`M_sh_edge`) & specular glare (`M_spec`) directly on `P2` at
     native 160x160 resolution before lossless `PixelUnshuffle(2)` downsampling, then performs
     3-way disentangled fusion into `N3 (80x80)` guided by `P_global` from `L10` (suppressing cast
     shadows on `N3` while injecting shadow-scrubbed `160x160` contours onto dark objects!).

  4. `ShadowGatedNeck` (at `N4 40x40` & `N5 20x20`, ~28K params, BN-free):
     Applies bidirectional 3-way `[P_sh, P_dark, P_neu]` shadow suppression + dark-object rescue
     and shadow-invariant directional strip contours across PAN scales.

  5. `ShadowSofteningStem` (optional, default False in v2, ~3.2K params, BN-free):
     Retained for optional ablation; disabled by default in v2 to preserve exact COCO BN alignment
     at `L0` and eliminate Stage-2 unfreeze shock.
"""

from typing import Optional, Tuple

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
    Optional lightweight BN-free Dichromatic Shadow-Softening Pre-Stem (~3.2K params).
    Disabled by default in ShadowGuard v2 so `L0` receives exact COCO-aligned RGB.
    """

    def __init__(self, in_channels: int = 3, mid_ch: int = 24, max_log_gamma: float = 0.25):
        super().__init__()
        self.is_new_module = True
        self.in_channels = int(in_channels)
        self.mid_ch = int(mid_ch)
        self.max_log_gamma = float(max_log_gamma)
        gn = 4 if self.mid_ch % 4 == 0 else 1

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
        sel_cues = torch.cat((cues_q[:, 2:3], cues_q[:, 4:5], cues_q[:, 0:1]), dim=1)
        feat = self.enc(torch.cat((x_q, sel_cues), dim=1).to(dtype=x.dtype))
        delta_g_low = self.max_log_gamma * torch.tanh(self.gamma_head(feat).float())

        with torch.amp.autocast(device_type=x.device.type, enabled=False):
            delta_g = F.interpolate(delta_g_low, size=(h, w), mode="bilinear", align_corners=False)
            gamma_map = torch.exp(delta_g)
            out = x_fp32.clamp(1e-4, 1.0).pow(gamma_map).clamp(0.0, 1.0)
            out = torch.where(valid_mask > 0.5, out, x_fp32)
        return out.to(dtype=x.dtype)


class ShadowSuppressC2PSA(nn.Module):
    """
    ShadowGuard v2: 3-Way Semantic-Conditional Shadow-Suppressing & Dark-Object Rescue Attention
    at `L10 C2PSA` (20x20, ~25K params, BN-free).
    Preserves 100% of pretrained COCO `C2PSA` state_dict keys:
      1. Predicts a mutually exclusive 3-way partition `[P_cast_shadow, P_dark_obj, P_neutral]`
         from fused `P5` semantics + 6 dichromatic shadow cues.
      2. Applies strictly NEGATIVE key bias `-softplus(beta_sh) * P_sh * softplus(k_sh)` to block
         attention to cast shadows & reflections, AND bounded POSITIVE rescue bias
         `+softplus(beta_dk) * P_dark * sigmoid(k_dk)` to protect dark objects in shadow, plus
         shadow-free foreground affinity weighted by `(1 - P_sh)`.
      3. Applies bidirectional output modulation `1 - sup * P_sh + res * P_dark` and returns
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

        # Bidirectional output modulation + shadow-free context reinforcement
        self.proj_fg = nn.Conv2d(self.mid_ch, self.feat_ch, kernel_size=1, bias=True)
        self.alpha_sup_logit = nn.Parameter(torch.tensor(-1.5))
        self.alpha_res_logit = nn.Parameter(torch.tensor(-1.5))
        self.alpha_fg = nn.Parameter(torch.tensor(self.alpha_init))

        self.reset_shadow_priors()

    def reset_shadow_priors(self) -> None:
        nn.init.normal_(self.disentangle_head.weight, mean=0.0, std=0.02)
        with torch.no_grad():
            # Initial softmax([-1.5, -1.5, 0.0]) ~= [0.155, 0.155, 0.690] (gentle balanced start)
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
        self.alpha_sup_logit.data.fill_(-1.5)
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

            # Strictly negative bias on cast shadow keys
            beta_sh = F.softplus(self.beta_sh_raw.float()).view(1, self.num_heads, 1, 1)
            k_sh = F.softplus(sh_key_raw.float().reshape(b, self.num_heads, 1, n))
            b_suppress = -beta_sh * p_sh_flat * k_sh

            # Bounded positive rescue bias on dark-object keys
            beta_dk = F.softplus(self.beta_dk_raw.float()).view(1, self.num_heads, 1, 1)
            k_dk = torch.sigmoid(dk_key_raw.float().reshape(b, self.num_heads, 1, n))
            b_rescue = beta_dk * p_dk_flat * k_dk

            # Shadow-free foreground Q-K affinity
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
        sup_s = (0.45 * torch.sigmoid(self.alpha_sup_logit)).to(dtype=dtype)
        res_s = (0.45 * torch.sigmoid(self.alpha_res_logit)).to(dtype=dtype)
        fg_boost = self.alpha_fg.to(dtype=dtype) * (1.0 - p_sh_t) * self.proj_fg(z_sh)
        out = out * (1.0 - sup_s * p_sh_t + res_s * p_dk_t) + fg_boost
        return out, p_global


class ShadowDisentangledP2ToN3(nn.Module):
    """
    ShadowGuard v2: High-Resolution Shadow-Scrubbed `P2 (160x160) -> N3 (80x80)` Bridge (~96K params, BN-free).
    Operates at native 160x160 resolution alongside `DichromaticShadowCueExtractor`:
      1. Scrubs cast-shadow boundary spikes (`M_sh_edge`) & specular reflections (`M_spec`) directly
         on `P2 (160x160)` features BEFORE downsampling.
      2. Losslessly folds `P2_clean` via `PixelUnshuffle(2)` + 1x1 GroupNorm projection + channel
         recalibration to `80x80` (zero strided blur).
      3. Performs 3-way disentangled `[P_sh, P_dark, P_neu]` fusion into `N3 (L16)` guided by
         `P_global = [P_sh_global, P_dark_global]` from `L10`:
           - Suppresses cast shadows on `N3` and blocks `P2` injection in shadow blobs.
           - Actively boosts `N3` and injects shadow-scrubbed `160x160` `P2` details onto
             shadow-occluded dark objects (e.g., Motorbike, Cat, Chair, Table, People).
         Because `L16` feeds bottom-up `L17 -> L19 (N4) -> L22 (N5)`, clean shadow-free details
         propagate across ALL 3 detection scales.
    """

    def __init__(
        self,
        c_n3: int = 128,
        c_p2: int = 128,
        cue_ch: int = 6,
        alpha_init: float = 0.1,
    ):
        super().__init__()
        self.is_new_module = True
        self.c_n3 = int(c_n3)
        self.c_p2 = int(c_p2)
        self.cue_ch = int(cue_ch)
        self.alpha_init = float(alpha_init)
        gn_n3 = 8 if self.c_n3 % 8 == 0 else (4 if self.c_n3 % 4 == 0 else 1)

        # Stage A: Native 160x160 shadow-edge & specular scrub mask on P2
        # Input: [p2_mean, p2_max, M_sh_edge, M_penumbra, T_weber, M_spec] = 6ch
        self.p2_scrub_net = nn.Sequential(
            nn.Conv2d(6, 12, kernel_size=3, padding=1, padding_mode="replicate", bias=False),
            nn.GroupNorm(4, 12),
            nn.SiLU(inplace=True),
            nn.Conv2d(12, 1, kernel_size=3, padding=1, padding_mode="replicate", bias=True),
        )
        self.alpha_scrub_logit = nn.Parameter(torch.tensor(-1.5))

        # Stage B: Lossless PixelUnshuffle(2) projection (4 * c_p2 -> c_n3) + channel recalibration
        self.p2_down = nn.Sequential(
            nn.Conv2d(self.c_p2 * 4, self.c_n3, kernel_size=1, bias=False),
            nn.GroupNorm(gn_n3, self.c_n3),
            nn.SiLU(inplace=True),
        )
        se_mid = max(16, self.c_n3 // 4)
        self.p2_ch_gate = nn.Sequential(
            nn.Conv2d(self.c_n3, se_mid, kernel_size=1, bias=True),
            nn.SiLU(inplace=True),
            nn.Conv2d(se_mid, self.c_n3, kernel_size=1, bias=True),
            nn.Sigmoid(),
        )
        self.p2_out_proj = nn.Conv2d(
            self.c_n3,
            self.c_n3,
            kernel_size=3,
            padding=1,
            padding_mode="replicate",
            groups=self.c_n3,
            bias=False,
        )
        self.p2_out_pw = nn.Conv2d(self.c_n3, self.c_n3, kernel_size=1, bias=True)

        # Stage C: 3-way disentangled P2 <-> N3 gate at 80x80
        # Input: [n3_mean, n3_max, p2_mean, p2_max, p_glob_2ch, cues_6ch] = 12ch
        gate_in = 6 + self.cue_ch
        self.fuse_disentangle = nn.Sequential(
            nn.Conv2d(gate_in, 24, kernel_size=3, padding=1, padding_mode="replicate", bias=False),
            nn.GroupNorm(4, 24),
            nn.SiLU(inplace=True),
            nn.Conv2d(24, 3, kernel_size=3, padding=1, padding_mode="replicate", bias=True),
        )
        self.alpha_sup_logit = nn.Parameter(torch.tensor(-1.5))
        self.alpha_res_logit = nn.Parameter(torch.tensor(-1.5))
        self.alpha_p2 = nn.Parameter(torch.tensor(self.alpha_init))

        self.reset_shadow_priors()

    def reset_shadow_priors(self) -> None:
        nn.init.normal_(self.p2_scrub_net[3].weight, mean=0.0, std=0.02)
        nn.init.constant_(self.p2_scrub_net[3].bias, -1.5)
        nn.init.normal_(self.p2_out_pw.weight, mean=0.0, std=0.02)
        nn.init.zeros_(self.p2_out_pw.bias)
        nn.init.normal_(self.fuse_disentangle[3].weight, mean=0.0, std=0.02)
        with torch.no_grad():
            self.fuse_disentangle[3].bias.copy_(torch.tensor([-1.5, -1.5, 0.0]))
        self.alpha_scrub_logit.data.fill_(-1.5)
        self.alpha_sup_logit.data.fill_(-1.5)
        self.alpha_res_logit.data.fill_(-1.5)
        self.alpha_p2.data.fill_(self.alpha_init)

    def forward(
        self,
        n3_feat: torch.Tensor,
        p2_feat: torch.Tensor,
        cues_q: torch.Tensor,
        p_global: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        dtype = n3_feat.dtype
        target_hw = n3_feat.shape[-2:]
        p2_hw = p2_feat.shape[-2:]

        # Align dichromatic cues to exact P2 spatial resolution (160x160 for 640 input)
        cues_p2 = (
            F.interpolate(cues_q, size=p2_hw, mode="bilinear", align_corners=False)
            if cues_q.shape[-2:] != p2_hw
            else cues_q
        ).to(dtype=dtype)

        # Stage A: Scrub cast-shadow contours & glare spikes directly at 160x160 on P2
        p2_avg = p2_feat.mean(dim=1, keepdim=True)
        p2_max = p2_feat.amax(dim=1, keepdim=True)
        # Select [M_sh_edge(1), M_penumbra(2), T_weber(3), M_spec(4)]
        scrub_in = torch.cat((p2_avg, p2_max, cues_p2[:, 1:5]), dim=1)
        m_scrub = torch.sigmoid(self.p2_scrub_net(scrub_in))
        scrub_s = (0.5 * torch.sigmoid(self.alpha_scrub_logit)).to(dtype=dtype)
        p2_clean = p2_feat * (1.0 - scrub_s * m_scrub)

        # Stage B: Lossless PixelUnshuffle(2) -> 80x80 (handles odd sizes safely via pad if ever needed)
        if p2_clean.shape[-2] == target_hw[0] * 2 and p2_clean.shape[-1] == target_hw[1] * 2:
            p2_unshuf = F.pixel_unshuffle(p2_clean, 2)
        else:
            p2_resized = F.interpolate(
                p2_clean,
                size=(target_hw[0] * 2, target_hw[1] * 2),
                mode="bilinear",
                align_corners=False,
            )
            p2_unshuf = F.pixel_unshuffle(p2_resized, 2)

        p2_80 = self.p2_down(p2_unshuf)
        p2_80 = p2_80 * (0.5 + self.p2_ch_gate(p2_80.mean(dim=(2, 3), keepdim=True)))
        p2_detail = self.p2_out_pw(self.p2_out_proj(p2_80))

        # Stage C: 3-way disentangled fusion into N3 (80x80)
        cues_80 = F.adaptive_avg_pool2d(cues_q, target_hw).to(dtype=dtype)
        if p_global is not None:
            p_glob_80 = F.interpolate(
                p_global.float(), size=target_hw, mode="bilinear", align_corners=False
            ).to(dtype=dtype)
        else:
            p_glob_80 = torch.zeros(
                (n3_feat.shape[0], 2, target_hw[0], target_hw[1]),
                device=n3_feat.device,
                dtype=dtype,
            )

        gate_in = torch.cat(
            (
                n3_feat.mean(dim=1, keepdim=True),
                n3_feat.amax(dim=1, keepdim=True),
                p2_80.mean(dim=1, keepdim=True),
                p2_80.amax(dim=1, keepdim=True),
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

        sup_s = (0.45 * torch.sigmoid(self.alpha_sup_logit)).to(dtype=dtype)
        res_s = (0.45 * torch.sigmoid(self.alpha_res_logit)).to(dtype=dtype)
        p2_w = self.alpha_p2.to(dtype=dtype) * (1.0 - p_sh) * (0.5 + 0.5 * p_dk)
        return n3_feat * (1.0 - sup_s * p_sh + res_s * p_dk) + p2_w * p2_detail


class ScaleShadowGate(nn.Module):
    """
    ShadowGuard v2 Single-Scale Bidirectional 3-Way Shadow Suppression & Dark-Object Rescue Gate (BN-free).
    Uses `[P_cast_shadow, P_dark_obj, P_neutral] = softmax(...)` guided by `P_global = [P_sh, P_dark]`
    from `L10` to suppress cast shadows (`1 - sup * P_sh`), rescue dark objects (`+ res * P_dark`),
    and reinforce shadow-invariant directional strip contours (`(1 - P_sh) * inv_feat`).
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
        self.alpha_sup_logit = nn.Parameter(torch.tensor(-1.5))
        self.alpha_res_logit = nn.Parameter(torch.tensor(-1.5))
        self.alpha_inv = nn.Parameter(torch.tensor(self.alpha_init * 0.5))
        self.reset_shadow_priors()

    def reset_shadow_priors(self) -> None:
        nn.init.normal_(self.proj_inv.weight, mean=0.0, std=0.02)
        nn.init.zeros_(self.proj_inv.bias)
        nn.init.normal_(self.shadow_gate[3].weight, mean=0.0, std=0.02)
        with torch.no_grad():
            self.shadow_gate[3].bias.copy_(torch.tensor([-1.5, -1.5, 0.0]))
        self.alpha_sup_logit.data.fill_(-1.5)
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

        sup_s = (0.45 * torch.sigmoid(self.alpha_sup_logit)).to(dtype=dtype)
        res_s = (0.45 * torch.sigmoid(self.alpha_res_logit)).to(dtype=dtype)
        a_inv = self.alpha_inv.to(dtype=dtype)
        return feat * (1.0 - sup_s * p_sh + res_s * p_dk) + a_inv * (1.0 - p_sh) * self.proj_inv(p_ax)


class ShadowGatedNeck(nn.Module):
    """
    ShadowGuard v2 Multi-Scale Dichromatic Shadow Suppression & Dark-Object Rescue Neck Adapter.
    When `include_n3=False` (default with `ShadowDisentangledP2ToN3` active on N3), applies cleanly
    to `N4 (40x40)` and `N5 (20x20)` (~28K params) without double-gating N3.
    """

    def __init__(
        self,
        neck_channels: Tuple[int, int, int] = (128, 256, 512),
        cue_ch: int = 6,
        phys_ch: int = 24,
        alpha_init: float = 0.1,
        include_n3: bool = False,
    ):
        super().__init__()
        self.is_new_module = True
        self.cue_ch = int(cue_ch)
        self.phys_ch = int(phys_ch)
        self.include_n3 = bool(include_n3)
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
        p_global: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        gates = (self.gate_n3, self.gate_n4, self.gate_n5)
        g = gates[scale_idx]
        if g is None:
            return feat
        return g(feat, phys_s, cues_q, p_global=p_global)


__all__ = [
    "DichromaticShadowCueExtractor",
    "ShadowSofteningStem",
    "ShadowSuppressC2PSA",
    "ShadowDisentangledP2ToN3",
    "ScaleShadowGate",
    "ShadowGatedNeck",
]
