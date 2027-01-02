"""
MEF-GDNeck v2: 2-Stage Low-Light Gather-and-Distribute Neck (`LowGDHub` + `HighGDHub`)
with Multi-Directional Axial Strips, Dual Avg+Max Salient-Peak FAM, BiFPN `B4->N4` / `B5->N5`
Skips, and Higher-Bandwidth Exposure-FiLM `P2_HDR` Sub-Pixel Packing (`net.Yolov11.mef_gdneck`).

Pure Architecture Upgrade on top of `MEF-GDNeck v1` (`77.61% @50 / 79.12% P / 49.73% 50:95`
all-time repo `@50` record under 100% fair 50ep `YOLOv11s` — 0 new BatchNorm layers,
100% COCO pretrained key compatibility `493/499`, ~9.68M params, ZERO auxiliary losses,
ZERO training tricks):

  1. `LowGDHub` v2 (~87K params, BN-free, aligned at `80x80`):
     - Wider lossless 2x2 `P2_HDR` sub-pixel packing (`128 -> 24 -> PixelUnshuffle(2) 96 -> 32ch`)
       modulated by a lightweight Exposure-SNR FiLM gate so faint low-contrast dark silhouettes
       are preserved without losing Recall (`+50%` pre-unshuffle bandwidth over v1).
     - `Low-FAM`: Gathers `[P2_HDR_FiLM(32), B3(24), B4(24), B5(24), mef_cues(7)]` at `80x80` and
       passes `b4_low (24ch @ 40x40)` + `b5_low (24ch @ 20x20)` directly downstream as BiFPN skips!
     - `Low-IFM`: Multi-directional spatial fusion (`DWConv 3x3 + DWConv 1x7 + DWConv 7x1`,
       variance-normalized by `1/sqrt(3)`) captures long horizontal/vertical dark object contours
       (`Table`, `Motorbike`, `Boat`, `Chair`) with fewer weights than isotropic `DWConv 5x5`.
     - `Low-Inject`: Distributes `G_low` to `F4 (L13, 40x40)` via `Axial GDScaleInject (1x7 + 7x1)`
       and to `N3 (L16, 80x80)` via pure-additive `GDPearsonN3Inject` (calm `std=0.02` gate).

  2. `HighGDHub` v2 (~73K params, BN-free, aligned at `20x20`):
     - `High-FAM`: Uses **Dual Salient-Peak + Context Pooling (`0.5*AvgPool + 0.5*MaxPool`)** on
       `N3_out (80^2 -> 20^2)` and `F4_out (40^2 -> 20^2)` so sparse high-SNR dark edges and small
       contextual objects (`Cup/Bottle` on `Table`, `People` on `Motorbike`) survive downsampling.
     - `High-IFM`: Global `20x20` 4-Head Glare-Aware Multi-Scale Transformer with explicit
       photometric key prior `beta_key * tanh(phys_key(cues_20)) - softplus(beta_gl) * M_glare`
       + DW3x3 positional encoding + scene-conditioned ConvFFN.
     - `High-Inject`:
         * `N4 (L19, 40x40)` receives `[bilinear(G_high), dual_pool(G_low), b4_low (BiFPN skip!)]`
           through `Axial GDScaleInject (3x3 + 1x7 + 7x1, fan_out calibrated)`.
         * `N5 (L22, 20x20)` receives `[G_high, b5_low (BiFPN skip!)]` through
           `Axial GDScaleInject (3x3 + 1x5 + 5x1, fan_out calibrated)`.
"""

import math
from typing import Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from .mef_lora import LayerNorm2d

_INV_SQRT3 = 1.0 / math.sqrt(3.0)


def _dual_pool2d(x: torch.Tensor, target_hw: Tuple[int, int]) -> torch.Tensor:
    """0-param Salient-Peak + Context downsampling: 0.5 * AvgPool + 0.5 * MaxPool."""
    if x.shape[-2:] == target_hw:
        return x
    return 0.5 * F.adaptive_avg_pool2d(x, target_hw) + 0.5 * F.adaptive_max_pool2d(x, target_hw)


class GDScaleInject(nn.Module):
    """
    Calibrated BN-free Multi-Directional Axial Gather-and-Distribute injector (`F4`, `N4`, `N5`).
    Combines local `3x3` + horizontal `1xK` + vertical `Kx1` depthwise strips (variance-normalized
    by `1/sqrt(3)`) with `mode="fan_out"` projection calibration so elongated dark silhouettes
    (`Table`, `Motorbike`, `Chair`, `Boat`) stay sharp while preventing Val->Test overfit.
    """

    def __init__(
        self,
        feat_ch: int,
        in_hub_ch: int,
        mid_ch: int = 32,
        cue_ch: int = 7,
        strip_kernel: int = 7,
        alpha_init: float = 0.1,
    ):
        super().__init__()
        self.is_new_module = True
        self.feat_ch = int(feat_ch)
        self.in_hub_ch = int(in_hub_ch)
        self.mid_ch = int(mid_ch)
        self.cue_ch = int(cue_ch)
        self.strip_kernel = max(3, int(strip_kernel))
        self.alpha_init = float(alpha_init)
        pad = self.strip_kernel // 2
        gn = 8 if self.mid_ch % 8 == 0 else (4 if self.mid_ch % 4 == 0 else 1)

        self.dw_local = nn.Conv2d(
            self.in_hub_ch,
            self.in_hub_ch,
            kernel_size=3,
            padding=1,
            groups=self.in_hub_ch,
            padding_mode="replicate",
            bias=False,
        )
        self.dw_h = nn.Conv2d(
            self.in_hub_ch,
            self.in_hub_ch,
            kernel_size=(1, self.strip_kernel),
            padding=(0, pad),
            groups=self.in_hub_ch,
            padding_mode="replicate",
            bias=False,
        )
        self.dw_v = nn.Conv2d(
            self.in_hub_ch,
            self.in_hub_ch,
            kernel_size=(self.strip_kernel, 1),
            padding=(pad, 0),
            groups=self.in_hub_ch,
            padding_mode="replicate",
            bias=False,
        )
        self.ctx_pw = nn.Sequential(
            nn.Conv2d(self.in_hub_ch, self.mid_ch, kernel_size=1, bias=False),
            nn.GroupNorm(gn, self.mid_ch),
            nn.SiLU(inplace=True),
        )
        self.spatial_gate = nn.Conv2d(
            3 + self.cue_ch, 1, kernel_size=3, padding=1, padding_mode="replicate", bias=True
        )
        self.proj_out = nn.Conv2d(self.mid_ch, self.feat_ch, kernel_size=1, bias=True)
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
        self,
        feat: torch.Tensor,
        hub_feat: torch.Tensor,
        mef_cues_160: torch.Tensor,
    ) -> torch.Tensor:
        target_hw = feat.shape[-2:]
        dtype = feat.dtype

        h = hub_feat.to(dtype=dtype)
        if h.shape[-2:] != target_hw:
            if h.shape[-2] > target_hw[0] or h.shape[-1] > target_hw[1]:
                h = _dual_pool2d(h, target_hw)
            else:
                h = F.interpolate(h, size=target_hw, mode="bilinear", align_corners=False)

        h_ms = (self.dw_local(h) + self.dw_h(h) + self.dw_v(h)) * _INV_SQRT3
        ctx = self.ctx_pw(h_ms)
        cues_s = F.adaptive_avg_pool2d(mef_cues_160, target_hw).to(dtype=dtype)
        g_raw = self.spatial_gate(
            torch.cat(
                (
                    feat.mean(dim=1, keepdim=True),
                    feat.amax(dim=1, keepdim=True),
                    ctx.mean(dim=1, keepdim=True),
                    cues_s,
                ),
                dim=1,
            )
        )
        a_s = self.alpha_s.to(dtype=dtype)
        a_f = self.alpha_f.to(dtype=dtype)
        return feat * (1.0 + a_s * torch.tanh(g_raw)) + a_f * torch.sigmoid(g_raw) * self.proj_out(ctx)


class GDPearsonN3Inject(nn.Module):
    """
    Pure-Additive Z-Standardized Pearson Cross-Attention Injector on `N3 (80x80)` (~29.6K params).
    `N3 (128ch)` queries the unified 4-scale low-stage hub `G_low (64ch = Fuse(P2_HDR, B3, B4, B5))`
    via channel-correlation cross-attention with calm `std=0.02` spatial reliability gating,
    preserving 100% pure-additive small-object calibration (`n3 + alpha_n3 * out_attn`).
    """

    def __init__(
        self,
        c_n3: int = 128,
        c_hub: int = 64,
        cue_ch: int = 7,
        num_heads: int = 4,
        inner_dim: int = 64,
        alpha_init: float = 0.1,
    ):
        super().__init__()
        self.is_new_module = True
        self.c_n3 = int(c_n3)
        self.c_hub = int(c_hub)
        self.cue_ch = int(cue_ch)
        self.num_heads = max(1, int(num_heads))
        self.inner_dim = max(self.num_heads, (int(inner_dim) // self.num_heads) * self.num_heads)
        self.head_dim = self.inner_dim // self.num_heads
        self.alpha_init = float(alpha_init)

        # Reliability gate input: [e_n3, c_n3, m_n3, mx_n3, e_g, c_g, m_g, mef_cues_7] = 14ch
        gate_in = 7 + self.cue_ch
        self.spatial_gate = nn.Sequential(
            nn.Conv2d(gate_in, 16, kernel_size=3, padding=1, padding_mode="replicate", bias=False),
            nn.GroupNorm(4, 16),
            nn.SiLU(inplace=True),
            nn.Conv2d(16, 1, kernel_size=3, padding=1, padding_mode="replicate", bias=True),
        )

        self.q_norm = LayerNorm2d(self.c_n3)
        self.kv_norm = LayerNorm2d(self.c_hub)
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
        self.kv_proj = nn.Conv2d(self.c_hub, self.inner_dim * 2, kernel_size=1, bias=False)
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
        self.alpha_n3 = nn.Parameter(torch.full((1, self.c_n3, 1, 1), self.alpha_init))

        self.reset_mef_priors()

    def reset_mef_priors(self) -> None:
        # Calm std=0.02 reliability gate matching S7 / MEF-LoRA v1
        nn.init.normal_(self.spatial_gate[3].weight, mean=0.0, std=0.02)
        nn.init.zeros_(self.spatial_gate[3].bias)
        self.logit_scale.data.fill_(math.log(max(10.0, math.sqrt(self.head_dim))))
        self.id_logit.data.fill_(-2.0)
        self.alpha_n3.data.fill_(self.alpha_init)

    def forward(
        self,
        n3_feat: torch.Tensor,
        g_low: torch.Tensor,
        mef_cues_160: torch.Tensor,
    ) -> torch.Tensor:
        b, _, h, w = n3_feat.shape
        dtype = n3_feat.dtype
        target_hw = (h, w)

        g_cur = g_low.to(dtype=dtype)
        if g_cur.shape[-2:] != target_hw:
            g_cur = F.interpolate(g_cur, size=target_hw, mode="bilinear", align_corners=False)

        n3_norm = self.q_norm(n3_feat)
        g_norm = self.kv_norm(g_cur)

        with torch.amp.autocast(device_type=n3_feat.device.type, enabled=False):
            n3_f, n3_nf, g_f = n3_feat.float(), n3_norm.float(), g_cur.float()
            e_n3 = torch.sqrt(n3_f.pow(2).mean(dim=1, keepdim=True) + 1e-6)
            c_n3 = torch.abs(
                e_n3 - F.avg_pool2d(F.pad(e_n3, (1, 1, 1, 1), mode="replicate"), kernel_size=3, stride=1)
            )
            m_n3 = n3_nf.mean(dim=1, keepdim=True)
            mx_n3 = n3_nf.amax(dim=1, keepdim=True)

            e_g = torch.sqrt(g_f.pow(2).mean(dim=1, keepdim=True) + 1e-6)
            c_g = torch.abs(
                e_g - F.avg_pool2d(F.pad(e_g, (1, 1, 1, 1), mode="replicate"), kernel_size=3, stride=1)
            )
            m_g = g_norm.float().mean(dim=1, keepdim=True)
            cues_80 = F.adaptive_avg_pool2d(mef_cues_160.float(), target_hw)

            raw_cues = torch.cat((e_n3, c_n3, m_n3, mx_n3, e_g, c_g, m_g, cues_80), dim=1)
            c_mean = raw_cues.mean(dim=(2, 3), keepdim=True)
            c_std = raw_cues.std(dim=(2, 3), unbiased=False, keepdim=True).clamp(min=1e-5)
            norm_cues = ((raw_cues - c_mean) / c_std).clamp(-4.0, 4.0).to(dtype=dtype)

        g_rel = torch.sigmoid(self.spatial_gate(norm_cues))
        q = self.q_dw(self.q_proj(n3_norm)) * g_rel
        k, v = self.kv_dw(self.kv_proj(g_norm)).chunk(2, dim=1)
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
        return n3_feat + self.alpha_n3.to(dtype=dtype) * out_attn


class LowGDHub(nn.Module):
    """
    Stage-1 Low-Stage Gather-and-Distribute Hub v2 (`80x80`, ~87K params, BN-free).
      - `gather(p2_hdr, b3, b4, b5, mef_cues_160)` ->
          `(g_low (B, 64, 80, 80), b4_low (B, 24, 40, 40), b5_low (B, 24, 20, 20))`
      - `inject_f4(f4, g_low, mef_cues_160)` -> enhanced `F4 (40x40)` (Axial `1x7 + 7x1`)
      - `inject_n3(n3, g_low, mef_cues_160)` -> enhanced `N3 (80x80)` (Pure-additive Pearson)
    """

    def __init__(
        self,
        c_p2: int = 128,
        c_b3: int = 256,
        c_b4: int = 256,
        c_b5: int = 512,
        c_f4: int = 256,
        c_n3: int = 128,
        p2_pre_ch: int = 24,
        p2_branch_ch: int = 32,
        branch_ch: int = 24,
        hub_ch: int = 64,
        cue_ch: int = 7,
        alpha_init: float = 0.1,
    ):
        super().__init__()
        self.is_new_module = True
        self.p2_pre_ch = int(p2_pre_ch)
        self.p2_branch_ch = int(p2_branch_ch)
        self.branch_ch = int(branch_ch)
        self.hub_ch = int(hub_ch)
        gn_p2 = 8 if self.p2_branch_ch % 8 == 0 else 4
        gn_b = 4 if self.branch_ch % 4 == 0 else 1
        gn_h = 8 if self.hub_ch % 8 == 0 else 4

        # Higher-bandwidth lossless 2x2 sub-pixel P2_HDR packing (128 -> 24 -> unshuffle 96 -> 32ch)
        self.p2_pre = nn.Conv2d(int(c_p2), self.p2_pre_ch, kernel_size=1, bias=False)
        self.p2_proj = nn.Sequential(
            nn.Conv2d(self.p2_pre_ch * 4, self.p2_branch_ch, kernel_size=1, bias=False),
            nn.GroupNorm(gn_p2, self.p2_branch_ch),
            nn.SiLU(inplace=True),
        )
        # Exposure-SNR FiLM on P2_HDR sub-pixel edges (boosts dark edges, damps glare noise)
        self.p2_film = nn.Sequential(
            nn.Conv2d(int(cue_ch), 16, kernel_size=3, padding=1, padding_mode="replicate", bias=False),
            nn.GroupNorm(4, 16),
            nn.SiLU(inplace=True),
            nn.Conv2d(16, self.p2_branch_ch * 2, kernel_size=1, bias=True),
        )

        self.b3_proj = nn.Sequential(
            nn.Conv2d(int(c_b3), self.branch_ch, kernel_size=1, bias=False),
            nn.GroupNorm(gn_b, self.branch_ch),
            nn.SiLU(inplace=True),
        )
        self.b4_proj = nn.Sequential(
            nn.Conv2d(int(c_b4), self.branch_ch, kernel_size=1, bias=False),
            nn.GroupNorm(gn_b, self.branch_ch),
            nn.SiLU(inplace=True),
        )
        self.b5_proj = nn.Sequential(
            nn.Conv2d(int(c_b5), self.branch_ch, kernel_size=1, bias=False),
            nn.GroupNorm(gn_b, self.branch_ch),
            nn.SiLU(inplace=True),
        )

        # Low-IFM v2: Multi-directional Axial (3x3 + 1x7 + 7x1) residual refinement
        in_fuse_ch = self.p2_branch_ch + 3 * self.branch_ch + int(cue_ch)
        self.ifm_in = nn.Sequential(
            nn.Conv2d(in_fuse_ch, self.hub_ch, kernel_size=1, bias=False),
            nn.GroupNorm(gn_h, self.hub_ch),
            nn.SiLU(inplace=True),
        )
        self.ifm_dw3 = nn.Conv2d(
            self.hub_ch, self.hub_ch, kernel_size=3, padding=1,
            groups=self.hub_ch, padding_mode="replicate", bias=False,
        )
        self.ifm_dwh = nn.Conv2d(
            self.hub_ch, self.hub_ch, kernel_size=(1, 7), padding=(0, 3),
            groups=self.hub_ch, padding_mode="replicate", bias=False,
        )
        self.ifm_dwv = nn.Conv2d(
            self.hub_ch, self.hub_ch, kernel_size=(7, 1), padding=(3, 0),
            groups=self.hub_ch, padding_mode="replicate", bias=False,
        )
        self.ifm_pw = nn.Sequential(
            nn.Conv2d(self.hub_ch, self.hub_ch, kernel_size=1, bias=False),
            nn.GroupNorm(gn_h, self.hub_ch),
            nn.SiLU(inplace=True),
        )

        # Distribution endpoints: F4 (L13, 40x40, Axial 1x7+7x1) & N3 (L16, 80x80, Pearson)
        self.f4_inject = GDScaleInject(
            feat_ch=int(c_f4),
            in_hub_ch=self.hub_ch,
            mid_ch=32,
            cue_ch=int(cue_ch),
            strip_kernel=7,
            alpha_init=float(alpha_init),
        )
        self.n3_inject = GDPearsonN3Inject(
            c_n3=int(c_n3),
            c_hub=self.hub_ch,
            cue_ch=int(cue_ch),
            num_heads=4,
            inner_dim=64,
            alpha_init=float(alpha_init),
        )
        self.reset_mef_priors()

    def reset_mef_priors(self) -> None:
        # Near-identity FiLM init -> zero disruption at Step 0 + live Step-0 gradients!
        nn.init.normal_(self.p2_film[3].weight, mean=0.0, std=1e-2)
        nn.init.zeros_(self.p2_film[3].bias)
        self.f4_inject.reset_mef_priors()
        self.n3_inject.reset_mef_priors()

    def gather(
        self,
        p2_hdr: torch.Tensor,
        b3: torch.Tensor,
        b4: torch.Tensor,
        b5: torch.Tensor,
        mef_cues_160: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        target_hw = b3.shape[-2:]
        dtype = b3.dtype

        cues_80 = F.adaptive_avg_pool2d(mef_cues_160, target_hw).to(dtype=dtype)

        p2_c = self.p2_pre(p2_hdr.to(dtype=dtype))
        if p2_c.shape[-2] == target_hw[0] * 2 and p2_c.shape[-1] == target_hw[1] * 2:
            p2_80 = F.pixel_unshuffle(p2_c, 2)
        else:
            p2_res = F.interpolate(
                p2_c, size=(target_hw[0] * 2, target_hw[1] * 2), mode="bilinear", align_corners=False
            )
            p2_80 = F.pixel_unshuffle(p2_res, 2)
        f_p2 = self.p2_proj(p2_80)
        p2_s, p2_b = self.p2_film(cues_80).chunk(2, dim=1)
        f_p2 = f_p2 * (1.0 + 0.5 * torch.tanh(p2_s)) + 0.25 * p2_b

        f_b3 = self.b3_proj(b3)

        b4_low = self.b4_proj(b4)
        f_b4 = F.interpolate(b4_low, size=target_hw, mode="bilinear", align_corners=False)

        b5_low = self.b5_proj(b5)
        f_b5 = F.interpolate(b5_low, size=target_hw, mode="bilinear", align_corners=False)

        g0 = self.ifm_in(torch.cat((f_p2, f_b3, f_b4, f_b5, cues_80), dim=1))
        g_ms = (self.ifm_dw3(g0) + self.ifm_dwh(g0) + self.ifm_dwv(g0)) * _INV_SQRT3
        g_low = g0 + self.ifm_pw(g_ms)
        return g_low, b4_low, b5_low

    def inject_f4(
        self, f4: torch.Tensor, g_low: torch.Tensor, mef_cues_160: torch.Tensor
    ) -> torch.Tensor:
        return self.f4_inject(f4, g_low, mef_cues_160)

    def inject_n3(
        self, n3: torch.Tensor, g_low: torch.Tensor, mef_cues_160: torch.Tensor
    ) -> torch.Tensor:
        return self.n3_inject(n3, g_low, mef_cues_160)


class HighIFMTransformerBlock(nn.Module):
    """
    Global `20x20` 4-Head Photometric-Key & Glare-Aware Multi-Scale Transformer (~17.6K params).
    Operates over `400` tokens (`20x20`) gathered from `[N3_out, F4_out, B5_low, mef_cues_20]`
    with DW3x3 positional encoding, explicit photometric key routing + glare-sink key suppression,
    and scene-conditioned ConvFFN.
    """

    def __init__(
        self,
        dim: int = 48,
        num_heads: int = 4,
        cue_ch: int = 7,
        scene_dim: int = 24,
    ):
        super().__init__()
        self.is_new_module = True
        self.dim = int(dim)
        self.num_heads = max(1, int(num_heads))
        assert self.dim % self.num_heads == 0, "HighIFM dim must be divisible by num_heads"
        self.head_dim = self.dim // self.num_heads
        self.scale = self.head_dim ** -0.5

        self.norm1 = LayerNorm2d(self.dim)
        self.qkv = nn.Conv2d(self.dim, self.dim * 3, kernel_size=1, bias=False)
        self.pe = nn.Conv2d(
            self.dim,
            self.dim,
            kernel_size=3,
            padding=1,
            groups=self.dim,
            padding_mode="replicate",
            bias=False,
        )
        # Lightweight 36-param photometric key reliability prior + explicit glare-sink penalty
        self.phys_key = nn.Conv2d(int(cue_ch), self.num_heads, kernel_size=1, bias=True)
        self.beta_key = nn.Parameter(torch.full((self.num_heads,), 0.1))
        self.beta_gl_raw = nn.Parameter(torch.full((self.num_heads,), -1.0))
        self.attn_proj = nn.Conv2d(self.dim, self.dim, kernel_size=1, bias=True)

        self.norm2 = LayerNorm2d(self.dim)
        hidden = self.dim * 2
        self.ffn_up = nn.Conv2d(self.dim, hidden, kernel_size=1, bias=False)
        self.ffn_dw = nn.Conv2d(
            hidden,
            hidden,
            kernel_size=3,
            padding=1,
            groups=hidden,
            padding_mode="replicate",
            bias=False,
        )
        self.ffn_act = nn.SiLU(inplace=True)
        self.scene_cond = nn.Linear(int(scene_dim), hidden, bias=True)
        self.ffn_down = nn.Conv2d(hidden, self.dim, kernel_size=1, bias=True)
        self.reset_mef_priors()

    def reset_mef_priors(self) -> None:
        nn.init.kaiming_normal_(self.phys_key.weight, mode="fan_out", nonlinearity="linear")
        nn.init.zeros_(self.phys_key.bias)
        self.beta_key.data.fill_(0.1)
        self.beta_gl_raw.data.fill_(-1.0)
        nn.init.normal_(self.scene_cond.weight, mean=0.0, std=1e-2)
        nn.init.zeros_(self.scene_cond.bias)
        nn.init.zeros_(self.attn_proj.bias)
        nn.init.zeros_(self.ffn_down.bias)

    def forward(
        self,
        x: torch.Tensor,
        cues_20: torch.Tensor,
        z_emb: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        b, c, h, w = x.shape
        n = h * w
        dtype = x.dtype

        x1 = self.norm1(x)
        q, k, v = self.qkv(x1).chunk(3, dim=1)
        v_pe = self.pe(v)
        key_raw = self.phys_key(cues_20.to(dtype=dtype))
        m_glare_20 = cues_20[:, 4:5]

        with torch.amp.autocast(device_type=x.device.type, enabled=False):
            nh, hd = self.num_heads, self.head_dim
            qh = q.float().view(b, nh, hd, n)
            kh = k.float().view(b, nh, hd, n)
            vh = v.float().view(b, nh, hd, n)

            logits = (qh.transpose(-2, -1) @ kh) * self.scale  # (B, nh, N, N)
            key_bias = (
                self.beta_key.float().view(1, nh, 1, 1)
                * torch.tanh(key_raw.float().reshape(b, nh, 1, n))
                - F.softplus(self.beta_gl_raw.float()).view(1, nh, 1, 1)
                * m_glare_20.float().reshape(b, 1, 1, n)
            )
            attn = F.softmax(logits + key_bias, dim=-1)
            out_a = (vh @ attn.transpose(-2, -1)).view(b, c, h, w)

        x = x + self.attn_proj(out_a.to(dtype=dtype) + v_pe)

        h_ffn = self.ffn_act(self.ffn_dw(self.ffn_up(self.norm2(x))))
        if z_emb is not None:
            sc = (1.0 + 0.5 * torch.tanh(self.scene_cond(z_emb.to(dtype=dtype)))).view(
                b, -1, 1, 1
            )
            h_ffn = h_ffn * sc
        x = x + self.ffn_down(h_ffn)
        return x


class HighGDHub(nn.Module):
    """
    Stage-2 High-Stage Gather-and-Distribute Hub v2 (`20x20`, ~73K params, BN-free).
      - `gather_and_reason(n3_out, f4_out, b5_low, mef_cues_160, z_emb)` -> `g_high (B, 48, 20, 20)`
        using Dual Avg+Max Salient-Peak FAM + Photometric-Key Glare-Aware Transformer.
      - `inject_n4(n4, g_high, g_low, b4_low, mef_cues_160)` -> enhanced `N4 (40x40)`
        (BiFPN `b4_low` skip + `G_high` + dual-pooled `G_low`, Axial `1x7 + 7x1`).
      - `inject_n5(n5, g_high, b5_low, mef_cues_160)` -> enhanced `N5 (20x20)`
        (BiFPN `b5_low` skip + `G_high`, Axial `1x5 + 5x1`).
    """

    def __init__(
        self,
        c_n3: int = 128,
        c_f4: int = 256,
        c_n4: int = 256,
        c_n5: int = 512,
        b4_branch_ch: int = 24,
        b5_branch_ch: int = 24,
        low_hub_ch: int = 64,
        high_ch: int = 48,
        branch_ch: int = 24,
        cue_ch: int = 7,
        scene_dim: int = 24,
        alpha_init: float = 0.1,
    ):
        super().__init__()
        self.is_new_module = True
        self.branch_ch = int(branch_ch)
        self.high_ch = int(high_ch)
        gn_b = 4 if self.branch_ch % 4 == 0 else 1
        gn_h = 8 if self.high_ch % 8 == 0 else 4

        self.n3_proj = nn.Sequential(
            nn.Conv2d(int(c_n3), self.branch_ch, kernel_size=1, bias=False),
            nn.GroupNorm(gn_b, self.branch_ch),
            nn.SiLU(inplace=True),
        )
        self.f4_proj = nn.Sequential(
            nn.Conv2d(int(c_f4), self.branch_ch, kernel_size=1, bias=False),
            nn.GroupNorm(gn_b, self.branch_ch),
            nn.SiLU(inplace=True),
        )
        in_high_ch = 2 * self.branch_ch + int(b5_branch_ch) + int(cue_ch)
        self.fam_fuse = nn.Sequential(
            nn.Conv2d(in_high_ch, self.high_ch, kernel_size=1, bias=False),
            nn.GroupNorm(gn_h, self.high_ch),
            nn.SiLU(inplace=True),
        )
        self.high_ifm = HighIFMTransformerBlock(
            dim=self.high_ch, num_heads=4, cue_ch=int(cue_ch), scene_dim=int(scene_dim)
        )

        # Distribution endpoints: N4 (G_high + G_low + BiFPN B4_low, Axial 1x7+7x1)
        #                         N5 (G_high + BiFPN B5_low, Axial 1x5+5x1)
        self.n4_inject = GDScaleInject(
            feat_ch=int(c_n4),
            in_hub_ch=self.high_ch + int(low_hub_ch) + int(b4_branch_ch),
            mid_ch=32,
            cue_ch=int(cue_ch),
            strip_kernel=7,
            alpha_init=float(alpha_init),
        )
        self.n5_inject = GDScaleInject(
            feat_ch=int(c_n5),
            in_hub_ch=self.high_ch + int(b5_branch_ch),
            mid_ch=32,
            cue_ch=int(cue_ch),
            strip_kernel=5,
            alpha_init=float(alpha_init),
        )

    def reset_mef_priors(self) -> None:
        self.high_ifm.reset_mef_priors()
        self.n4_inject.reset_mef_priors()
        self.n5_inject.reset_mef_priors()

    def gather_and_reason(
        self,
        n3_out: torch.Tensor,
        f4_out: torch.Tensor,
        b5_low: torch.Tensor,
        mef_cues_160: torch.Tensor,
        z_emb: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        target_hw = b5_low.shape[-2:]
        dtype = b5_low.dtype

        f_n3 = self.n3_proj(_dual_pool2d(n3_out.to(dtype=dtype), target_hw))
        f_f4 = self.f4_proj(_dual_pool2d(f4_out.to(dtype=dtype), target_hw))
        cues_20 = F.adaptive_avg_pool2d(mef_cues_160, target_hw).to(dtype=dtype)

        h_in = self.fam_fuse(torch.cat((f_n3, f_f4, b5_low, cues_20), dim=1))
        return self.high_ifm(h_in, cues_20=cues_20, z_emb=z_emb)

    def inject_n4(
        self,
        n4: torch.Tensor,
        g_high: torch.Tensor,
        g_low: torch.Tensor,
        b4_low: torch.Tensor,
        mef_cues_160: torch.Tensor,
    ) -> torch.Tensor:
        target_hw = n4.shape[-2:]
        dtype = n4.dtype
        gh_40 = F.interpolate(g_high.to(dtype=dtype), size=target_hw, mode="bilinear", align_corners=False)
        gl_40 = _dual_pool2d(g_low.to(dtype=dtype), target_hw)
        b4_40 = b4_low.to(dtype=dtype)
        if b4_40.shape[-2:] != target_hw:
            b4_40 = F.interpolate(b4_40, size=target_hw, mode="bilinear", align_corners=False)
        return self.n4_inject(n4, torch.cat((gh_40, gl_40, b4_40), dim=1), mef_cues_160)

    def inject_n5(
        self,
        n5: torch.Tensor,
        g_high: torch.Tensor,
        b5_low: torch.Tensor,
        mef_cues_160: torch.Tensor,
    ) -> torch.Tensor:
        target_hw = n5.shape[-2:]
        dtype = n5.dtype
        gh_20 = g_high.to(dtype=dtype)
        if gh_20.shape[-2:] != target_hw:
            gh_20 = F.interpolate(gh_20, size=target_hw, mode="bilinear", align_corners=False)
        b5_20 = b5_low.to(dtype=dtype)
        if b5_20.shape[-2:] != target_hw:
            b5_20 = F.interpolate(b5_20, size=target_hw, mode="bilinear", align_corners=False)
        return self.n5_inject(n5, torch.cat((gh_20, b5_20), dim=1), mef_cues_160)


__all__ = [
    "GDScaleInject",
    "GDPearsonN3Inject",
    "LowGDHub",
    "HighIFMTransformerBlock",
    "HighGDHub",
]
