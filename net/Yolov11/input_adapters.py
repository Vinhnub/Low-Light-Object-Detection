"""
Input-to-COCO Distribution Adapters for Low-Light YOLOv11 (`net.Yolov11.input_adapters`).

Designed to map low-light, noisy, color-cast RGB inputs smoothly toward the daytime
COCO distribution expected by a frozen or gently fine-tuned COCO pretrained backbone,
while remaining 100% invariant to Mosaic augmentation (no Global Average Pooling,
no BatchNorm) and near-identity at epoch 0.
"""

from typing import Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


def _init_small_head(layer: nn.Conv2d, init_std: float) -> None:
    """Initialize a residual/adapter prediction head with small non-zero Gaussian weights & bias."""
    std = max(float(init_std), 1e-6)
    nn.init.normal_(layer.weight, mean=0.0, std=std)
    if layer.bias is not None:
        nn.init.normal_(layer.bias, mean=0.0, std=std * 0.1)


def _rgb_to_ycbcr(x: torch.Tensor) -> torch.Tensor:
    """Convert RGB in [0, 1] (B, 3, H, W) to BT.601 YCbCr with centered Cb/Cr in [-0.5, 0.5]."""
    r, g, b = x[:, 0:1], x[:, 1:2], x[:, 2:3]
    y = 0.299 * r + 0.587 * g + 0.114 * b
    cb = -0.168736 * r - 0.331264 * g + 0.5 * b
    cr = 0.5 * r - 0.418688 * g - 0.081312 * b
    return torch.cat([y, cb, cr], dim=1)


def _ycbcr_to_rgb(x: torch.Tensor) -> torch.Tensor:
    """Convert BT.601 YCbCr (centered Cb/Cr) back to RGB."""
    y, cb, cr = x[:, 0:1], x[:, 1:2], x[:, 2:3]
    r = y + 1.402 * cr
    g = y - 0.344136 * cb - 0.714136 * cr
    b = y + 1.772 * cb
    return torch.cat([r, g, b], dim=1)


def _box_blur(x: torch.Tensor, radius: int = 2) -> torch.Tensor:
    """Replicate-padded box blur with window (2*radius + 1)x(2*radius + 1)."""
    if radius <= 0:
        return x
    k = 2 * radius + 1
    x_pad = F.pad(x, (radius, radius, radius, radius), mode="replicate")
    return F.avg_pool2d(x_pad, kernel_size=k, stride=1)


def _edge_preserving_base_detail_split(
    x_fp32: torch.Tensor,
    radius: int = 2,
    eps: float = 0.02,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Fast differentiable self-guided filter separating smooth illumination/color base
    from high-frequency edges and sensor noise (`x_base + x_detail == x_fp32`).
    """
    y = 0.299 * x_fp32[:, 0:1] + 0.587 * x_fp32[:, 1:2] + 0.114 * x_fp32[:, 2:3]
    mean_y = _box_blur(y, radius=radius)
    mean_x = _box_blur(x_fp32, radius=radius)
    corr_yy = _box_blur(y * y, radius=radius)
    corr_yx = _box_blur(y * x_fp32, radius=radius)

    var_y = (corr_yy - mean_y * mean_y).clamp(min=0.0)
    cov_yx = corr_yx - mean_y * mean_x

    a = cov_yx / (var_y + eps)
    b = mean_x - a * mean_y

    mean_a = _box_blur(a, radius=radius)
    mean_b = _box_blur(b, radius=radius)
    x_base = (mean_a * y + mean_b).clamp(0.0, 1.0)
    x_detail = x_fp32 - x_base
    return x_base, x_detail


def _detect_valid_mask(x_fp32: torch.Tensor) -> torch.Tensor:
    """Detect non-letterbox-pad regions by identifying constant mid-gray corner borders."""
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


def _dark_chroma_smooth(
    x_fp32: torch.Tensor,
    chroma_logit: torch.Tensor,
    dark_thresh: float = 0.22,
    slope: float = 0.06,
) -> torch.Tensor:
    """Suppress dark-region chroma noise on Cb/Cr while preserving bright-region colors."""
    ycc = _rgb_to_ycbcr(x_fp32)
    y = ycc[:, 0:1]
    cbcr = ycc[:, 1:3]
    cbcr_smooth = _box_blur(cbcr, radius=2)
    gate = torch.sigmoid((dark_thresh - y) / slope) * torch.sigmoid(chroma_logit)
    cbcr_out = cbcr * (1.0 - gate) + cbcr_smooth * gate
    return _ycbcr_to_rgb(torch.cat([y, cbcr_out], dim=1)).clamp(0.0, 1.0)


def _compute_structure_tensor_loss(
    x_in: torch.Tensor,
    x_out: torch.Tensor,
    valid_mask: torch.Tensor,
    rgb_to_y: torch.Tensor,
    sobel_x: torch.Tensor,
    sobel_y: torch.Tensor,
) -> torch.Tensor:
    """
    Structure-tensor noise-aware edge loss:
      - High directional coherence (`c2 -> 1`): preserve edge orientation and sharpness.
      - Low coherence in dark regions (`c2 -> 0`, `y < 0.35`): penalize noise amplification.
    """
    _, _, h, w = x_in.shape
    if min(h, w) >= 5:
        valid_int = -F.max_pool2d(-valid_mask, kernel_size=5, stride=1, padding=2)
        if valid_int.sum() < 16.0:
            valid_int = valid_mask
    else:
        valid_int = valid_mask

    y_in = (x_in * rgb_to_y).sum(dim=1, keepdim=True)
    y_out = (x_out * rgb_to_y).sum(dim=1, keepdim=True)

    y_in_p = F.pad(y_in, (1, 1, 1, 1), mode="replicate")
    y_out_p = F.pad(y_out, (1, 1, 1, 1), mode="replicate")

    gx_in = F.conv2d(y_in_p, sobel_x)
    gy_in = F.conv2d(y_in_p, sobel_y)
    gx_out = F.conv2d(y_out_p, sobel_x)
    gy_out = F.conv2d(y_out_p, sobel_y)

    mag_in = torch.sqrt(gx_in.pow(2) + gy_in.pow(2) + 1e-6)
    mag_out = torch.sqrt(gx_out.pow(2) + gy_out.pow(2) + 1e-6)

    jxx = _box_blur(gx_in * gx_in, radius=2)
    jyy = _box_blur(gy_in * gy_in, radius=2)
    jxy = _box_blur(gx_in * gy_in, radius=2)
    coherence = ((jxx - jyy).pow(2) + 4.0 * jxy.pow(2)) / (jxx + jyy + 1e-4).pow(2)
    coherence = coherence.clamp(0.0, 1.0).detach()

    cos_sim = (gx_in * gx_out + gy_in * gy_out) / (mag_in * mag_out)
    w_edge = valid_int * coherence * mag_in.detach()
    loss_dir = ((1.0 - cos_sim) * w_edge).sum() / w_edge.sum().clamp(min=1e-4)

    w_sharp = w_edge * (y_in.detach() < 0.85).float()
    loss_sharp = (
        F.relu(1.0 - mag_out / (mag_in.detach() + 1e-3)) * w_sharp
    ).sum() / w_sharp.sum().clamp(min=1e-4)

    w_noise = valid_int * (1.0 - coherence) * (y_in.detach() < 0.35).float()
    loss_denoise = (
        F.relu(mag_out - 1.15 * mag_in.detach()) * w_noise
    ).sum() / w_noise.sum().clamp(min=1e-4)

    return loss_dir + loss_sharp + 0.5 * loss_denoise


def _masked_spatial_tv(tensor: torch.Tensor, mask: Optional[torch.Tensor]) -> torch.Tensor:
    """Compute masked L2 spatial Total Variation loss."""
    t = tensor.float()
    c = t.shape[1]
    if t.shape[-2] > 1:
        dh = (t[:, :, 1:, :] - t[:, :, :-1, :]).pow(2)
        if mask is not None and mask.shape[-2:] == t.shape[-2:]:
            mh = mask[:, :, 1:, :] * mask[:, :, :-1, :]
            tv_h = (dh * mh).sum() / (mh.sum() * c) if mh.sum() >= 1.0 else dh.mean()
        else:
            tv_h = dh.mean()
    else:
        tv_h = t.new_zeros(())

    if t.shape[-1] > 1:
        dw = (t[:, :, :, 1:] - t[:, :, :, :-1]).pow(2)
        if mask is not None and mask.shape[-2:] == t.shape[-2:]:
            mw = mask[:, :, :, 1:] * mask[:, :, :, :-1]
            tv_w = (dw * mw).sum() / (mw.sum() * c) if mw.sum() >= 1.0 else dw.mean()
        else:
            tv_w = dw.mean()
    else:
        tv_w = t.new_zeros(())

    return tv_h + tv_w


class _LocalPyramidEncoder(nn.Module):
    """
    Lightweight BN-free, Global-Pool-free 1/8-res spatial feature encoder.
    Uses 1/4-res downsampling + depthwise separable conv + dilated conv + local 5x5 context,
    making it strictly invariant to Mosaic composition.
    """

    def __init__(self, in_channels: int = 3, base_ch: int = 32, feat_ch: int = 64):
        super().__init__()
        self.base_ch = int(base_ch)
        self.feat_ch = int(feat_ch)
        in_dim = int(in_channels) + 2  # RGB + Y + log1p(4*Y)

        self.enc1 = nn.Sequential(
            nn.Conv2d(
                in_dim,
                self.base_ch,
                kernel_size=3,
                stride=1,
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
                stride=2,
                padding=1,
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
                padding=2,
                dilation=2,
                groups=48,
                padding_mode="replicate",
                bias=False,
            ),
            nn.Conv2d(48, self.feat_ch, kernel_size=1, bias=False),
            nn.GroupNorm(8, self.feat_ch),
            nn.SiLU(inplace=True),
        )
        self.enc4 = nn.Sequential(
            nn.Conv2d(
                self.feat_ch,
                self.feat_ch,
                kernel_size=3,
                stride=1,
                padding=1,
                groups=self.feat_ch,
                padding_mode="replicate",
                bias=False,
            ),
            nn.Conv2d(self.feat_ch, self.feat_ch, kernel_size=1, bias=False),
            nn.GroupNorm(8, self.feat_ch),
            nn.SiLU(inplace=True),
        )
        self.local_ctx = nn.Sequential(
            nn.Conv2d(self.feat_ch, self.feat_ch, kernel_size=1, bias=False),
            nn.GroupNorm(8, self.feat_ch),
            nn.SiLU(inplace=True),
        )

    def forward(self, x_fp32: torch.Tensor) -> torch.Tensor:
        _, _, h, w = x_fp32.shape
        low_h = max(4, h // 4)
        low_w = max(4, w // 4)
        x_low = F.interpolate(
            x_fp32, size=(low_h, low_w), mode="bilinear", align_corners=False
        )
        y_low = 0.299 * x_low[:, 0:1] + 0.587 * x_low[:, 1:2] + 0.114 * x_low[:, 2:3]
        log_y = torch.log1p(4.0 * y_low.clamp(min=0.0))
        inp = torch.cat([x_low, y_low, log_y], dim=1)

        f1 = self.enc1(inp)
        f2 = self.enc2(f1)
        f3 = self.enc3(f2)
        f4 = self.enc4(f3)
        ctx_pool = F.avg_pool2d(
            F.pad(f4, (2, 2, 2, 2), mode="replicate"), kernel_size=5, stride=1
        )
        return f4 + self.local_ctx(ctx_pool)


class BilateralGridInputAdapter(nn.Module):
    """
    Direction 1 + 3: Decomposed Edge-Aware 3D Bilateral Grid ISP Input Adapter
    with Side Reliability Prior output for P2/P3 feature modulation.

    - Splits input into smooth `x_base` and high-frequency `x_detail` via a differentiable
      self-guided filter.
    - Applies dark-region chroma smoothing to `x_base` before tone/color lifting.
    - Predicts a (12, D, H/8, W/8) 3D bilateral grid of local 3x4 color-affine transforms
      sliced by `(x, y, Y_base)` via trilinear `grid_sample` (halo-free in HDR scenes,
      strictly Mosaic-invariant).
    - Applies noise-aware luma/chroma detail gating when recombining `x_detail`.
    - Projects encoder features + physical restoration cues into a 1/8-res `side_prior`
      for downstream Zero-Init Reliability FiLM at P2/P3.
    """

    def __init__(
        self,
        in_channels: int = 3,
        base_ch: int = 32,
        feat_ch: int = 64,
        prior_ch: int = 32,
        luma_bins: int = 8,
        max_diag_log_gain: float = 1.2,
        max_offdiag_delta: float = 0.25,
        max_bias_delta: float = 0.35,
        init_std: float = 0.02,
    ):
        super().__init__()
        self.is_new_module = True
        self.is_adapter_module = True
        self.in_channels = int(in_channels)
        self.base_ch = int(base_ch)
        self.feat_ch = int(feat_ch)
        self.prior_ch = int(prior_ch)
        self.luma_bins = int(luma_bins)
        self.max_diag_log_gain = float(max_diag_log_gain)
        self.max_offdiag_delta = float(max_offdiag_delta)
        self.max_bias_delta = float(max_bias_delta)
        self.init_std = max(float(init_std), 1e-6)

        self.chroma_logit = nn.Parameter(torch.tensor(-4.0, dtype=torch.float32))
        self.encoder = _LocalPyramidEncoder(
            in_channels=self.in_channels, base_ch=self.base_ch, feat_ch=self.feat_ch
        )

        self.grid_head = nn.Sequential(
            nn.Conv2d(
                self.feat_ch,
                self.base_ch,
                kernel_size=3,
                stride=1,
                padding=1,
                padding_mode="replicate",
                bias=False,
            ),
            nn.GroupNorm(4, self.base_ch),
            nn.SiLU(inplace=True),
            nn.Conv2d(self.base_ch, 12 * self.luma_bins, kernel_size=1, bias=True),
        )
        _init_small_head(self.grid_head[3], self.init_std)

        self.detail_head = nn.Sequential(
            nn.Conv2d(
                self.feat_ch,
                self.base_ch,
                kernel_size=3,
                stride=1,
                padding=1,
                padding_mode="replicate",
                bias=False,
            ),
            nn.GroupNorm(4, self.base_ch),
            nn.SiLU(inplace=True),
            nn.Conv2d(self.base_ch, 2, kernel_size=1, bias=True),
        )
        _init_small_head(self.detail_head[3], self.init_std)

        self.prior_proj = nn.Sequential(
            nn.Conv2d(self.feat_ch + 5, self.prior_ch, kernel_size=1, bias=False),
            nn.GroupNorm(4, self.prior_ch),
            nn.SiLU(inplace=True),
        )

        self.register_buffer(
            "_rgb_to_y",
            torch.tensor([0.299, 0.587, 0.114], dtype=torch.float32).view(1, 3, 1, 1),
            persistent=False,
        )
        self.register_buffer(
            "_sobel_x",
            torch.tensor(
                [[-1.0, 0.0, 1.0], [-2.0, 0.0, 2.0], [-1.0, 0.0, 1.0]],
                dtype=torch.float32,
            ).view(1, 1, 3, 3),
            persistent=False,
        )
        self.register_buffer(
            "_sobel_y",
            torch.tensor(
                [[-1.0, -2.0, -1.0], [0.0, 0.0, 0.0], [1.0, 2.0, 1.0]],
                dtype=torch.float32,
            ).view(1, 1, 3, 3),
            persistent=False,
        )

        self._last_reg_loss: Optional[torch.Tensor] = None
        self._last_edge_loss: Optional[torch.Tensor] = None
        self.last_valid_mask: Optional[torch.Tensor] = None

    def pop_reg_loss(self) -> Optional[torch.Tensor]:
        """Return and clear bilateral grid + detail gate smoothness loss."""
        loss = self._last_reg_loss
        self._last_reg_loss = None
        return loss

    def pop_edge_loss(self) -> Optional[torch.Tensor]:
        """Return and clear structure-tensor edge/denoise loss and valid mask."""
        loss = self._last_edge_loss
        self._last_edge_loss = None
        self.last_valid_mask = None
        return loss

    def forward_with_prior(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Adapt input RGB and produce a 1/8-res reliability side prior for P2/P3 FiLM."""
        orig_dtype = x.dtype
        with torch.amp.autocast("cuda", enabled=False):
            b, _, h, w = x.shape
            x_fp32 = x.float().clamp(0.0, 1.0)
            valid_mask = (
                _detect_valid_mask(x_fp32)
                if (self.training and torch.is_grad_enabled())
                else None
            )
            self.last_valid_mask = valid_mask

            x_base, x_detail = _edge_preserving_base_detail_split(
                x_fp32, radius=2, eps=0.02
            )
            x_base_smooth = _dark_chroma_smooth(x_base, self.chroma_logit)
            y_guide = (x_base_smooth * self._rgb_to_y).sum(dim=1, keepdim=True)

            feat = self.encoder(x_base_smooth)
            raw_grid = self.grid_head(feat)  # (B, 12*D, hg, wg)
            raw_detail = self.detail_head(feat)  # (B, 2, hg, wg)

            _, _, hg, wg = raw_grid.shape
            grid_3d = raw_grid.view(b, 12, self.luma_bins, hg, wg)

            xs = torch.linspace(-1.0, 1.0, w, device=x_fp32.device, dtype=torch.float32)
            ys = torch.linspace(-1.0, 1.0, h, device=x_fp32.device, dtype=torch.float32)
            gy, gx = torch.meshgrid(ys, xs, indexing="ij")
            coords = torch.stack(
                [
                    gx.unsqueeze(0).expand(b, -1, -1),
                    gy.unsqueeze(0).expand(b, -1, -1),
                    (2.0 * y_guide.squeeze(1) - 1.0).clamp(-1.0, 1.0),
                ],
                dim=-1,
            ).unsqueeze(1)  # (B, 1, H, W, 3)

            sliced = F.grid_sample(
                grid_3d,
                coords,
                mode="bilinear",
                padding_mode="border",
                align_corners=True,
            ).squeeze(2)  # (B, 12, H, W)

            mat_raw = sliced.view(b, 3, 4, h, w)
            a_raw = mat_raw[:, :, :3, :, :]
            b_raw = mat_raw[:, :, 3, :, :]

            eye = torch.eye(3, device=x_fp32.device, dtype=torch.float32).view(1, 3, 3, 1, 1)
            a_diag = torch.exp(self.max_diag_log_gain * torch.tanh(a_raw)) * eye
            a_off = (self.max_offdiag_delta * torch.tanh(a_raw)) * (1.0 - eye)
            a_mat = a_diag + a_off
            b_vec = self.max_bias_delta * torch.tanh(b_raw)

            x_base_out = (a_mat * x_base_smooth.unsqueeze(1)).sum(dim=2) + b_vec

            detail_up = F.interpolate(
                raw_detail, size=(h, w), mode="bilinear", align_corners=False
            )
            g_luma = 2.0 * torch.sigmoid(detail_up[:, 0:1])
            g_chroma = 2.0 * torch.sigmoid(detail_up[:, 1:2])

            ycc_det = _rgb_to_ycbcr(x_detail)
            ycc_det_gated = torch.cat(
                [ycc_det[:, 0:1] * g_luma, ycc_det[:, 1:3] * g_chroma], dim=1
            )
            x_detail_gated = _ycbcr_to_rgb(ycc_det_gated)

            x_out = (x_base_out + x_detail_gated).clamp(0.0, 1.0)

            # Build 5-channel physical reliability cues at 1/8 res
            y_in = (x_fp32 * self._rgb_to_y).sum(dim=1, keepdim=True)
            y_out = (x_out * self._rgb_to_y).sum(dim=1, keepdim=True)
            sat_mask = (x_fp32.amax(dim=1, keepdim=True) > 0.95).float()
            dark_mask = (x_fp32.amax(dim=1, keepdim=True) < 0.03).float()
            cues_full = torch.cat(
                [y_in, y_out - y_in, sat_mask, dark_mask, g_luma], dim=1
            )
            cues_low = F.interpolate(
                cues_full, size=(hg, wg), mode="bilinear", align_corners=False
            )
            side_prior = self.prior_proj(torch.cat([feat, cues_low], dim=1))

            if self.training and torch.is_grad_enabled():
                mask_low = F.adaptive_avg_pool2d(valid_mask, (hg, wg)) > 0.5
                mask_low_f = mask_low.float()
                tv_grid_spatial = _masked_spatial_tv(raw_grid, mask_low_f)
                if self.luma_bins > 1:
                    diff_d = (grid_3d[:, :, 1:, :, :] - grid_3d[:, :, :-1, :, :]).pow(2)
                    m_d = mask_low_f.unsqueeze(2)
                    tv_grid_luma = (
                        (diff_d * m_d).sum()
                        / (m_d.sum() * 12 * max(1, self.luma_bins - 1))
                        if m_d.sum() >= 1.0
                        else diff_d.mean()
                    )
                else:
                    tv_grid_luma = raw_grid.new_zeros(())
                tv_detail = _masked_spatial_tv(raw_detail, mask_low_f)
                self._last_reg_loss = tv_grid_spatial + tv_grid_luma + tv_detail
                self._last_edge_loss = _compute_structure_tensor_loss(
                    x_fp32,
                    x_out,
                    valid_mask,
                    self._rgb_to_y,
                    self._sobel_x,
                    self._sobel_y,
                )
            else:
                self._last_reg_loss = None
                self._last_edge_loss = None

        return x_out.to(dtype=orig_dtype), side_prior.to(dtype=orig_dtype)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_out, _ = self.forward_with_prior(x)
        return x_out


class ZeroInitReliabilityFiLM(nn.Module):
    """
    Zero-Initialized Reliability FiLM modulation attached at Backbone->Neck
    boundaries (P2 and P3). Exact identity at step 0 (`dg=0, db=0`), enabling
    the frozen COCO backbone to remain undisturbed while informing the Neck where
    pixels were heavily lifted from deep shadows or clipped in glare regions.
    """

    def __init__(
        self,
        prior_ch: int = 32,
        feat_ch: int = 128,
        max_scale: float = 0.5,
        init_std: float = 0.01,
    ):
        super().__init__()
        self.is_new_module = True
        self.is_adapter_module = True
        self.prior_ch = int(prior_ch)
        self.feat_ch = int(feat_ch)
        self.max_scale = float(max_scale)
        self.init_std = max(float(init_std), 1e-6)

        self.body = nn.Sequential(
            nn.Conv2d(
                self.prior_ch,
                self.prior_ch,
                kernel_size=3,
                stride=1,
                padding=1,
                padding_mode="replicate",
                bias=False,
            ),
            nn.GroupNorm(4, self.prior_ch),
            nn.SiLU(inplace=True),
        )
        self.proj = nn.Conv2d(self.prior_ch, 2 * self.feat_ch, kernel_size=1, bias=True)
        _init_small_head(self.proj, self.init_std)

    def forward(self, feat: torch.Tensor, side_prior: torch.Tensor) -> torch.Tensor:
        if side_prior.shape[-2:] != feat.shape[-2:]:
            side_prior = F.interpolate(
                side_prior, size=feat.shape[-2:], mode="bilinear", align_corners=False
            )
        delta = self.proj(self.body(side_prior))
        dg, db = delta.chunk(2, dim=1)
        scale = 1.0 + self.max_scale * torch.tanh(dg)
        shift = self.max_scale * torch.tanh(db)
        return feat * scale + shift
