"""
Common modules and building blocks for YOLOv11 architecture (`net.Yolov11.common`).
Based on Ultralytics (`ultralytics/nn/modules/conv.py` and `ultralytics/nn/modules/block.py`).

Includes:
  - autopad, Conv, Conv2, LightConv, DWConv, DWConvTranspose2d, ConvTranspose, Focus, GhostConv
  - ChannelAttention, SpatialAttention, CBAM, Concat
  - Bottleneck, BottleneckCSP, C1, C2, C2f, C3, C3x, C3TR, C3SPP, C3Ghost, GhostBottleneck
  - C3k, C3k2 (Primary CSP blocks in YOLOv11)
  - SPP, SPPF, SCDown, DFL, Proto
  - Attention, PSABlock, PSA, C2PSA (Position-Sensitive Attention in YOLOv11)
"""

import math
import warnings
from typing import List, Optional, Tuple, Union

import torch
import torch.nn as nn
import torch.nn.functional as F


def autopad(
    k: Union[int, List[int], Tuple[int, ...]],
    p: Optional[Union[int, List[int], Tuple[int, ...]]] = None,
    d: int = 1,
) -> Union[int, List[int]]:
    """Pad to 'same' shape outputs."""
    if d > 1:
        k = (
            d * (k - 1) + 1
            if isinstance(k, int)
            else [d * (x - 1) + 1 for x in k]
        )  # actual kernel-size
    if p is None:
        p = k // 2 if isinstance(k, int) else [x // 2 for x in k]  # auto-pad
    return p


class Conv(nn.Module):
    """Standard convolution with args(ch_in, ch_out, kernel, stride, padding, groups, dilation, activation)."""

    default_act = nn.SiLU()  # default activation

    def __init__(
        self,
        c1: int,
        c2: int,
        k: Union[int, Tuple[int, int]] = 1,
        s: Union[int, Tuple[int, int]] = 1,
        p: Optional[Union[int, Tuple[int, int]]] = None,
        g: int = 1,
        d: int = 1,
        act: Union[bool, nn.Module] = True,
    ):
        super().__init__()
        self.conv = nn.Conv2d(
            c1, c2, k, s, autopad(k, p, d), groups=g, dilation=d, bias=False
        )
        self.bn = nn.BatchNorm2d(c2)
        self.act = (
            self.default_act
            if act is True
            else act
            if isinstance(act, nn.Module)
            else nn.Identity()
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.act(self.bn(self.conv(x)))

    def forward_fuse(self, x: torch.Tensor) -> torch.Tensor:
        return self.act(self.conv(x))


class Conv2(Conv):
    """Simplified RepConv module with parallel 1x1 branch and Conv fusing."""

    def __init__(
        self,
        c1: int,
        c2: int,
        k: int = 3,
        s: int = 1,
        p: Optional[int] = None,
        g: int = 1,
        d: int = 1,
        act: Union[bool, nn.Module] = True,
    ):
        super().__init__(c1, c2, k, s, p, g=g, d=d, act=act)
        self.cv2 = nn.Conv2d(
            c1, c2, 1, s, autopad(1, p, d), groups=g, dilation=d, bias=False
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.act(self.bn(self.conv(x) + self.cv2(x)))

    def fuse_convs(self) -> None:
        """Fold the 1x1 branch into the main convolution."""
        if not hasattr(self, "cv2"):
            return
        w = torch.zeros_like(self.conv.weight.data)
        i = [x // 2 for x in w.shape[2:]]
        w[:, :, i[0] : i[0] + 1, i[1] : i[1] + 1] = self.cv2.weight.data.clone()
        self.conv.weight.data += w
        self.__delattr__("cv2")
        self.forward = super().forward


class LightConv(nn.Module):
    """Light convolution module with 1x1 pointwise and depthwise convolutions."""

    def __init__(self, c1: int, c2: int, k: int = 1, act: Optional[nn.Module] = None):
        super().__init__()
        act = nn.ReLU() if act is None else act
        self.conv1 = Conv(c1, c2, 1, act=False)
        self.conv2 = DWConv(c2, c2, k, act=act)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.conv2(self.conv1(x))


class DWConv(Conv):
    """Depth-wise convolution."""

    def __init__(
        self,
        c1: int,
        c2: int,
        k: int = 1,
        s: int = 1,
        d: int = 1,
        act: Union[bool, nn.Module] = True,
    ):
        super().__init__(c1, c2, k, s, g=math.gcd(c1, c2), d=d, act=act)


class DWConvTranspose2d(nn.ConvTranspose2d):
    """Depth-wise transpose convolution."""

    def __init__(
        self,
        c1: int,
        c2: int,
        k: int = 1,
        s: int = 1,
        p1: int = 0,
        p2: int = 0,
    ):
        super().__init__(c1, c2, k, s, p1, p2, groups=math.gcd(c1, c2))


class ConvTranspose(nn.Module):
    """Convolution transpose 2d layer."""

    default_act = nn.SiLU()

    def __init__(
        self,
        c1: int,
        c2: int,
        k: int = 2,
        s: int = 2,
        p: int = 0,
        bn: bool = True,
        act: Union[bool, nn.Module] = True,
    ):
        super().__init__()
        self.conv_transpose = nn.ConvTranspose2d(c1, c2, k, s, p, bias=not bn)
        self.bn = nn.BatchNorm2d(c2) if bn else nn.Identity()
        self.act = (
            self.default_act
            if act is True
            else act
            if isinstance(act, nn.Module)
            else nn.Identity()
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.act(self.bn(self.conv_transpose(x)))

    def forward_fuse(self, x: torch.Tensor) -> torch.Tensor:
        return self.act(self.conv_transpose(x))


class Focus(nn.Module):
    """Focus wh information into c-space."""

    def __init__(
        self,
        c1: int,
        c2: int,
        k: int = 1,
        s: int = 1,
        p: Optional[int] = None,
        g: int = 1,
        act: Union[bool, nn.Module] = True,
    ):
        super().__init__()
        self.conv = Conv(c1 * 4, c2, k, s, p, g, act=act)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.conv(
            torch.cat(
                (
                    x[..., ::2, ::2],
                    x[..., 1::2, ::2],
                    x[..., ::2, 1::2],
                    x[..., 1::2, 1::2],
                ),
                1,
            )
        )


class GhostConv(nn.Module):
    """Ghost Convolution."""

    def __init__(
        self,
        c1: int,
        c2: int,
        k: int = 1,
        s: int = 1,
        g: int = 1,
        act: Union[bool, nn.Module] = True,
    ):
        super().__init__()
        c_ = c2 // 2
        self.cv1 = Conv(c1, c_, k, s, None, g, act=act)
        self.cv2 = Conv(c_, c_, 5, 1, None, c_, act=act)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = self.cv1(x)
        return torch.cat((y, self.cv2(y)), 1)


class ChannelAttention(nn.Module):
    """Channel-attention module for feature recalibration."""

    def __init__(self, channels: int) -> None:
        super().__init__()
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Conv2d(channels, channels, 1, 1, 0, bias=True)
        self.act = nn.Sigmoid()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * self.act(self.fc(self.pool(x)))


class SpatialAttention(nn.Module):
    """Spatial-attention module for feature recalibration."""

    def __init__(self, kernel_size: int = 7):
        super().__init__()
        assert kernel_size in {3, 7}, "kernel size must be 3 or 7"
        padding = 3 if kernel_size == 7 else 1
        self.cv1 = nn.Conv2d(2, 1, kernel_size, padding=padding, bias=False)
        self.act = nn.Sigmoid()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * self.act(
            self.cv1(
                torch.cat(
                    [torch.mean(x, 1, keepdim=True), torch.max(x, 1, keepdim=True)[0]],
                    1,
                )
            )
        )


class CBAM(nn.Module):
    """Convolutional Block Attention Module."""

    def __init__(self, c1: int, kernel_size: int = 7):
        super().__init__()
        self.channel_attention = ChannelAttention(c1)
        self.spatial_attention = SpatialAttention(kernel_size)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.spatial_attention(self.channel_attention(x))


class Concat(nn.Module):
    """Concatenate a list of tensors along dimension."""

    def __init__(self, dimension: int = 1):
        super().__init__()
        self.d = dimension

    def forward(self, x: Union[List[torch.Tensor], Tuple[torch.Tensor, ...]]) -> torch.Tensor:
        return torch.cat(x, self.d)


class DFL(nn.Module):
    """
    Integral module of Distribution Focal Loss (DFL).
    Proposed in Generalized Focal Loss https://arxiv.org/abs/2006.04388
    """

    def __init__(self, c1: int = 16):
        super().__init__()
        self.conv = nn.Conv2d(c1, 1, 1, bias=False).requires_grad_(False)
        x = torch.arange(c1, dtype=torch.float)
        self.conv.weight.data[:] = nn.Parameter(x.view(1, c1, 1, 1))
        self.c1 = c1

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, _, a = x.shape  # batch, channels, anchors
        return self.conv(x.view(b, 4, self.c1, a).transpose(2, 1).softmax(1)).view(b, 4, a)


class Proto(nn.Module):
    """Ultralytics YOLO models mask Proto module for segmentation models."""

    def __init__(self, c1: int, c_: int = 256, c2: int = 32):
        super().__init__()
        self.cv1 = Conv(c1, c_, k=3)
        self.upsample = nn.ConvTranspose2d(c_, c_, 2, 2, 0, bias=True)
        self.cv2 = Conv(c_, c_, k=3)
        self.cv3 = Conv(c_, c2)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.cv3(self.cv2(self.upsample(self.cv1(x))))


class Bottleneck(nn.Module):
    """Standard bottleneck."""

    def __init__(
        self,
        c1: int,
        c2: int,
        shortcut: bool = True,
        g: int = 1,
        k: Tuple[int, int] = (3, 3),
        e: float = 0.5,
    ):
        super().__init__()
        c_ = int(c2 * e)  # hidden channels
        self.cv1 = Conv(c1, c_, k[0], 1)
        self.cv2 = Conv(c_, c2, k[1], 1, g=g)
        self.add = shortcut and c1 == c2

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.cv2(self.cv1(x)) if self.add else self.cv2(self.cv1(x))


class BottleneckCSP(nn.Module):
    """CSP Bottleneck."""

    def __init__(
        self,
        c1: int,
        c2: int,
        n: int = 1,
        shortcut: bool = True,
        g: int = 1,
        e: float = 0.5,
    ):
        super().__init__()
        c_ = int(c2 * e)
        self.cv1 = Conv(c1, c_, 1, 1)
        self.cv2 = nn.Conv2d(c1, c_, 1, 1, bias=False)
        self.cv3 = nn.Conv2d(c_, c_, 1, 1, bias=False)
        self.cv4 = Conv(2 * c_, c2, 1, 1)
        self.bn = nn.BatchNorm2d(2 * c_)
        self.act = nn.SiLU()
        self.m = nn.Sequential(
            *(Bottleneck(c_, c_, shortcut, g, k=(1, 3), e=1.0) for _ in range(n))
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y1 = self.cv3(self.m(self.cv1(x)))
        y2 = self.cv2(x)
        return self.cv4(self.act(self.bn(torch.cat((y1, y2), 1))))


class C1(nn.Module):
    """CSP Bottleneck with 1 convolution."""

    def __init__(self, c1: int, c2: int, n: int = 1):
        super().__init__()
        self.cv1 = Conv(c1, c2, 1, 1)
        self.m = nn.Sequential(*(Conv(c2, c2, 3) for _ in range(n)))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = self.cv1(x)
        return self.m(y) + y


class C2(nn.Module):
    """CSP Bottleneck with 2 convolutions."""

    def __init__(
        self,
        c1: int,
        c2: int,
        n: int = 1,
        shortcut: bool = True,
        g: int = 1,
        e: float = 0.5,
    ):
        super().__init__()
        self.c = int(c2 * e)
        self.cv1 = Conv(c1, 2 * self.c, 1, 1)
        self.cv2 = Conv(2 * self.c, c2, 1)
        self.m = nn.Sequential(
            *(Bottleneck(self.c, self.c, shortcut, g, k=(3, 3), e=1.0) for _ in range(n))
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        a, b = self.cv1(x).chunk(2, 1)
        return self.cv2(torch.cat((self.m(a), b), 1))


class C2f(nn.Module):
    """Faster Implementation of CSP Bottleneck with 2 convolutions."""

    def __init__(
        self,
        c1: int,
        c2: int,
        n: int = 1,
        shortcut: bool = False,
        g: int = 1,
        e: float = 0.5,
    ):
        super().__init__()
        self.c = int(c2 * e)  # hidden channels
        self.cv1 = Conv(c1, 2 * self.c, 1, 1)
        self.cv2 = Conv((2 + n) * self.c, c2, 1)
        self.m = nn.ModuleList(
            Bottleneck(self.c, self.c, shortcut, g, k=(3, 3), e=1.0) for _ in range(n)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = list(self.cv1(x).chunk(2, 1))
        y.extend(m(y[-1]) for m in self.m)
        return self.cv2(torch.cat(y, 1))

    def forward_split(self, x: torch.Tensor) -> torch.Tensor:
        y = self.cv1(x).split((self.c, self.c), 1)
        y = [y[0], y[1]]
        y.extend(m(y[-1]) for m in self.m)
        return self.cv2(torch.cat(y, 1))


class C3(nn.Module):
    """CSP Bottleneck with 3 convolutions."""

    def __init__(
        self,
        c1: int,
        c2: int,
        n: int = 1,
        shortcut: bool = True,
        g: int = 1,
        e: float = 0.5,
    ):
        super().__init__()
        c_ = int(c2 * e)
        self.cv1 = Conv(c1, c_, 1, 1)
        self.cv2 = Conv(c1, c_, 1, 1)
        self.cv3 = Conv(2 * c_, c2, 1)
        self.m = nn.Sequential(
            *(Bottleneck(c_, c_, shortcut, g, k=(1, 3), e=1.0) for _ in range(n))
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.cv3(torch.cat((self.m(self.cv1(x)), self.cv2(x)), 1))


class C3k(C3):
    """C3k is a CSP bottleneck module with customizable kernel sizes for feature extraction."""

    def __init__(
        self,
        c1: int,
        c2: int,
        n: int = 1,
        shortcut: bool = True,
        g: int = 1,
        e: float = 0.5,
        k: int = 3,
    ):
        super().__init__(c1, c2, n, shortcut, g, e)
        c_ = int(c2 * e)
        self.m = nn.Sequential(
            *(Bottleneck(c_, c_, shortcut, g, k=(k, k), e=1.0) for _ in range(n))
        )


class C3x(C3):
    """C3 module with cross-convolutions."""

    def __init__(
        self,
        c1: int,
        c2: int,
        n: int = 1,
        shortcut: bool = True,
        g: int = 1,
        e: float = 0.5,
    ):
        super().__init__(c1, c2, n, shortcut, g, e)
        self.c_ = int(c2 * e)
        self.m = nn.Sequential(
            *(Bottleneck(self.c_, self.c_, shortcut, g, k=((1, 3), (3, 1)), e=1) for _ in range(n))
        )


class GhostBottleneck(nn.Module):
    """Ghost Bottleneck."""

    def __init__(self, c1: int, c2: int, k: int = 3, s: int = 1):
        super().__init__()
        c_ = c2 // 2
        self.conv = nn.Sequential(
            GhostConv(c1, c_, 1, 1),
            DWConv(c_, c_, k, s, act=False) if s == 2 else nn.Identity(),
            GhostConv(c_, c2, 1, 1, act=False),
        )
        self.shortcut = (
            nn.Sequential(
                DWConv(c1, c1, k, s, act=False), Conv(c1, c2, 1, 1, act=False)
            )
            if s == 2
            else nn.Identity()
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.conv(x) + self.shortcut(x)


class C3Ghost(C3):
    """C3 module with GhostBottleneck()."""

    def __init__(
        self,
        c1: int,
        c2: int,
        n: int = 1,
        shortcut: bool = True,
        g: int = 1,
        e: float = 0.5,
    ):
        super().__init__(c1, c2, n, shortcut, g, e)
        c_ = int(c2 * e)
        self.m = nn.Sequential(*(GhostBottleneck(c_, c_) for _ in range(n)))


class SPP(nn.Module):
    """Spatial Pyramid Pooling (SPP) layer."""

    def __init__(self, c1: int, c2: int, k: Tuple[int, ...] = (5, 9, 13)):
        super().__init__()
        c_ = c1 // 2
        self.cv1 = Conv(c1, c_, 1, 1)
        self.cv2 = Conv(c_ * (len(k) + 1), c2, 1, 1)
        self.m = nn.ModuleList(
            [nn.MaxPool2d(kernel_size=x, stride=1, padding=x // 2) for x in k]
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.cv1(x)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            return self.cv2(torch.cat([x] + [m(x) for m in self.m], 1))


class C3SPP(C3):
    """C3 module with SPP()."""

    def __init__(
        self,
        c1: int,
        c2: int,
        k: Tuple[int, ...] = (5, 9, 13),
        n: int = 1,
        shortcut: bool = True,
        g: int = 1,
        e: float = 0.5,
    ):
        super().__init__(c1, c2, n, shortcut, g, e)
        c_ = int(c2 * e)
        self.m = SPP(c_, c_, k)


class SPPF(nn.Module):
    """Spatial Pyramid Pooling - Fast (SPPF) layer for YOLOv5 / YOLOv11."""

    export = False

    def __init__(
        self,
        c1: int,
        c2: int,
        k: int = 5,
        n: int = 3,
        shortcut: bool = False,
        act: Optional[Union[bool, nn.Module]] = None,
    ):
        super().__init__()
        c_ = c1 // 2  # hidden channels
        if act is None:
            act = not shortcut
        self.cv1 = Conv(c1, c_, 1, 1, act=act)
        self.cv2 = Conv(c_ * (n + 1), c2, 1, 1)
        self.m = nn.MaxPool2d(kernel_size=k, stride=1, padding=k // 2)
        self.n = n
        self.add = shortcut and c1 == c2

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = [self.cv1(x)]
        k = self.m.kernel_size
        separable = not self.export and x.device.type == "cpu"
        for _ in range(getattr(self, "n", 3)):
            y.append(
                F.max_pool2d(
                    F.max_pool2d(y[-1], (1, k), 1, (0, k // 2)), (k, 1), 1, (k // 2, 0)
                )
                if separable
                else self.m(y[-1])
            )
        y = self.cv2(torch.cat(y, 1))
        return y + x if getattr(self, "add", False) else y


class Attention(nn.Module):
    """Multi-head self-attention module with depthwise positional encoding."""

    format = None

    def __init__(self, dim: int, num_heads: int = 8, attn_ratio: float = 0.5):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.key_dim = int(self.head_dim * attn_ratio)
        self.scale = self.key_dim**-0.5
        nh_kd = self.key_dim * num_heads
        h = dim + nh_kd * 2
        self.qkv = Conv(dim, h, 1, act=False)
        self.proj = Conv(dim, dim, 1, act=False)
        self.pe = Conv(dim, dim, 3, 1, g=dim, act=False)

    def forward(self, x: torch.Tensor, glare_map: Optional[torch.Tensor] = None) -> torch.Tensor:
        B, C, H, W = x.shape
        N = H * W
        qkv = self.qkv(x)
        q, k, v = qkv.view(
            B, self.num_heads, self.key_dim * 2 + self.head_dim, N
        ).split([self.key_dim, self.key_dim, self.head_dim], dim=2)

        glare_bias = getattr(self, "glare_key_bias", None)
        use_glare = glare_map is not None and glare_bias is not None
        if self.format == "coreml" and hasattr(F, "scaled_dot_product_attention") and not use_glare:
            x = F.scaled_dot_product_attention(
                q.transpose(-2, -1), k.transpose(-2, -1), v.transpose(-2, -1)
            )
            x = x.transpose(-2, -1).reshape(B, C, H, W) + self.pe(v.reshape(B, C, H, W))
        else:
            logits = (q * self.scale).transpose(-2, -1) @ k
            if use_glare:
                g_key = glare_map.flatten(2).unsqueeze(1).to(dtype=logits.dtype)
                logits = logits - glare_bias(g_key)
            attn = logits.softmax(dim=-1)
            x = (v @ attn.transpose(-2, -1)).view(B, C, H, W) + self.pe(
                v.reshape(B, C, H, W)
            )
        x = self.proj(x)
        return x


class PSABlock(nn.Module):
    """Position-Sensitive Attention block with Attention + FFN."""

    def __init__(
        self,
        c: int,
        attn_ratio: float = 0.5,
        num_heads: int = 4,
        shortcut: bool = True,
    ) -> None:
        super().__init__()
        self.attn = Attention(c, attn_ratio=attn_ratio, num_heads=num_heads)
        self.ffn = nn.Sequential(Conv(c, c * 2, 1), Conv(c * 2, c, 1, act=False))
        self.add = shortcut

    def forward(self, x: torch.Tensor, glare_map: Optional[torch.Tensor] = None) -> torch.Tensor:
        x = x + self.attn(x, glare_map=glare_map) if self.add else self.attn(x, glare_map=glare_map)
        x = x + self.ffn(x) if self.add else self.ffn(x)
        return x


class PSA(nn.Module):
    """Position-Sensitive Attention (PSA) module."""

    def __init__(self, c1: int, c2: int, e: float = 0.5):
        super().__init__()
        assert c1 == c2
        self.c = int(c1 * e)
        self.cv1 = Conv(c1, 2 * self.c, 1, 1)
        self.cv2 = Conv(2 * self.c, c1, 1)

        self.attn = Attention(self.c, attn_ratio=0.5, num_heads=max(self.c // 64, 1))
        self.ffn = nn.Sequential(
            Conv(self.c, self.c * 2, 1), Conv(self.c * 2, self.c, 1, act=False)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        a, b = self.cv1(x).split((self.c, self.c), dim=1)
        b = b + self.attn(b)
        b = b + self.ffn(b)
        return self.cv2(torch.cat((a, b), 1))


class C2PSA(nn.Module):
    """C2PSA module with stacked PSABlock modules (Primary attention block in YOLOv11)."""

    def __init__(self, c1: int, c2: int, n: int = 1, e: float = 0.5):
        super().__init__()
        assert c1 == c2
        self.c = int(c1 * e)
        self.cv1 = Conv(c1, 2 * self.c, 1, 1)
        self.cv2 = Conv(2 * self.c, c1, 1)
        self.m = nn.Sequential(
            *(
                PSABlock(self.c, attn_ratio=0.5, num_heads=max(self.c // 64, 1))
                for _ in range(n)
            )
        )

    def forward(self, x: torch.Tensor, glare_map: Optional[torch.Tensor] = None) -> torch.Tensor:
        a, b = self.cv1(x).split((self.c, self.c), dim=1)
        if glare_map is None:
            b = self.m(b)
        else:
            for blk in self.m:
                b = blk(b, glare_map=glare_map)
        return self.cv2(torch.cat((a, b), 1))


class C3k2(C2f):
    """
    C2f variant whose inner blocks are Bottleneck, C3k, or Bottleneck + PSABlock attention modules.
    Primary building block in YOLOv11.
    """

    def __init__(
        self,
        c1: int,
        c2: int,
        n: int = 1,
        c3k: bool = False,
        e: float = 0.5,
        attn: bool = False,
        g: int = 1,
        shortcut: bool = True,
    ):
        super().__init__(c1, c2, n, shortcut, g, e)
        self.m = nn.ModuleList(
            nn.Sequential(
                Bottleneck(self.c, self.c, shortcut, g),
                PSABlock(self.c, attn_ratio=0.5, num_heads=max(self.c // 64, 1)),
            )
            if attn
            else C3k(self.c, self.c, 2, shortcut, g)
            if c3k
            else Bottleneck(self.c, self.c, shortcut, g)
            for _ in range(n)
        )


class SCDown(nn.Module):
    """SCDown module for downsampling with separable convolutions."""

    def __init__(self, c1: int, c2: int, k: int, s: int):
        super().__init__()
        self.cv1 = Conv(c1, c2, 1, 1)
        self.cv2 = Conv(c2, c2, k=k, s=s, g=c2, act=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.cv2(self.cv1(x))


class TransformerLayer(nn.Module):
    """Transformer layer (LayerNorm removed)."""

    def __init__(self, c: int, num_heads: int):
        super().__init__()
        self.q = nn.Linear(c, c, bias=False)
        self.k = nn.Linear(c, c, bias=False)
        self.v = nn.Linear(c, c, bias=False)
        self.ma = nn.MultiheadAttention(embed_dim=c, num_heads=num_heads)
        self.fc1 = nn.Linear(c, c, bias=False)
        self.fc2 = nn.Linear(c, c, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.ma(self.q(x), self.k(x), self.v(x))[0] + x
        x = self.fc2(self.fc1(x)) + x
        return x


class TransformerBlock(nn.Module):
    """Vision Transformer block."""

    def __init__(self, c1: int, c2: int, num_heads: int, num_layers: int):
        super().__init__()
        self.conv = Conv(c1, c2) if c1 != c2 else None
        self.linear = nn.Linear(c2, c2)
        self.tr = nn.Sequential(
            *(TransformerLayer(c2, num_heads) for _ in range(num_layers))
        )
        self.c2 = c2

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.conv is not None:
            x = self.conv(x)
        b, _, w, h = x.shape
        p = x.flatten(2).permute(2, 0, 1)
        return self.tr(p + self.linear(p)).permute(1, 2, 0).reshape(b, self.c2, w, h)


class C3TR(C3):
    """C3 module with TransformerBlock()."""

    def __init__(
        self,
        c1: int,
        c2: int,
        n: int = 1,
        shortcut: bool = True,
        g: int = 1,
        e: float = 0.5,
    ):
        super().__init__(c1, c2, n, shortcut, g, e)
        c_ = int(c2 * e)
        self.m = TransformerBlock(c_, c_, 4, n)


# ==================================================================================================
# Low-Light Object Detection (LLOD) Enhancement Modules (BN-free, Exact Zero-Init Identity)
# ==================================================================================================


def _gn_groups(channels: int, preferred: int = 8) -> int:
    """Return the largest group count <= preferred that divides channels."""
    for g in (preferred, 8, 4, 2, 1):
        if g <= preferred and channels % g == 0:
            return g
    return 1


class HDRDualRangeYCbCrStem(nn.Module):
    """
    BN-free FP32 Dual-Range YCbCr Illumination & Chroma Stem Adapter with optional
    analytic Soft-Knee Highlight Roll-Off + Local Shadow Lift (exact zero-init identity).
    """

    def __init__(self, hidden_ch: int = 12, hdr_norm: bool = True):
        super().__init__()
        self.is_new_module = True
        self.hdr_norm = bool(hdr_norm)
        self.raw_k_dark = nn.Parameter(torch.tensor(8.0))
        self.raw_k_glare = nn.Parameter(torch.tensor(-0.18))
        if self.hdr_norm:
            self.hdr_alpha = nn.Parameter(torch.tensor(0.0))

        gn = _gn_groups(hidden_ch, preferred=4)
        self.body = nn.Sequential(
            nn.Conv2d(5, hidden_ch, kernel_size=3, stride=1, padding=1, bias=False),
            nn.GroupNorm(gn, hidden_ch),
            nn.SiLU(inplace=True),
            nn.Conv2d(
                hidden_ch,
                hidden_ch,
                kernel_size=3,
                stride=1,
                padding=1,
                groups=hidden_ch,
                bias=False,
            ),
            nn.GroupNorm(gn, hidden_ch),
            nn.SiLU(inplace=True),
        )
        self.proj = nn.Conv2d(hidden_ch, 6, kernel_size=1, bias=True)
        nn.init.zeros_(self.proj.weight)
        nn.init.zeros_(self.proj.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        with torch.amp.autocast("cuda", enabled=False):
            xf = x.float()
            h_in, w_in = xf.shape[-2:]
            r, g, b = xf[:, 0:1], xf[:, 1:2], xf[:, 2:3]
            y = (0.299 * r + 0.587 * g + 0.114 * b).clamp(0.0, 1.0)
            cb = -0.168736 * r - 0.331264 * g + 0.5 * b
            cr = 0.5 * r - 0.418688 * g - 0.081312 * b

            ycc = torch.cat([y, cb, cr], dim=1)
            ycc4 = F.avg_pool2d(ycc, kernel_size=4, stride=4, ceil_mode=True)
            y4, cb4, cr4 = ycc4[:, 0:1], ycc4[:, 1:2], ycc4[:, 2:3]

            l_loc = 0.5 * F.avg_pool2d(y4, kernel_size=5, stride=1, padding=2) + 0.5 * F.avg_pool2d(
                y4, kernel_size=9, stride=1, padding=4
            )
            k_dark = F.softplus(self.raw_k_dark) + 1.0
            k_glare = F.softplus(self.raw_k_glare) + 0.05

            w_dark = (1.0 - l_loc).clamp(0.0, 1.0).pow(2)
            w_glare = l_loc.clamp(0.0, 1.0).pow(2)

            y_dark = (torch.log1p(k_dark * y4) / torch.log1p(k_dark)) * w_dark
            y_glare = (y4 / (y4 + k_glare + 1e-4) * (1.0 + k_glare)) * w_glare
            y_struct = torch.tanh((y4 - l_loc) / (l_loc + 0.08))

            feat_in = torch.cat([y_dark, y_glare, y_struct, cb4, cr4], dim=1)
            delta = self.proj(self.body(feat_in))
            if delta.shape[-2:] != (h_in, w_in):
                delta = F.interpolate(delta, size=(h_in, w_in), mode="bilinear", align_corners=False)

            x_base = xf
            if self.hdr_norm:
                l_full = F.interpolate(l_loc, size=(h_in, w_in), mode="bilinear", align_corners=False)
                tau = 0.60
                y_comp = torch.where(
                    y > tau,
                    tau + (1.0 - tau) * 0.60 * torch.tanh((y - tau) / (1.0 - tau + 1e-4)),
                    y,
                )
                gamma_loc = 1.0 - 0.48 * (1.0 - l_full).clamp(0.0, 1.0).pow(2)
                y_hdr = y_comp.clamp(1e-5, 1.0).pow(gamma_loc)
                scale = (y_hdr / (y + 1e-3)).clamp(0.45, 2.60)
                x_hdr = (xf * scale).clamp(0.0, 1.0)
                x_base = xf + torch.tanh(self.hdr_alpha) * (x_hdr - xf)

            gain = 1.0 + 0.6 * torch.tanh(delta[:, :3])
            bias = 0.25 * torch.tanh(delta[:, 3:6])
            out = (x_base * gain + bias).clamp(0.0, 1.0)
        return out.to(x.dtype)


class LosslessP2ToP3EdgeBridge(nn.Module):
    """
    BN-free zero-initialized Lossless Space-to-Depth (SPD) + High-Pass Edge bridge
    from Backbone P2 (1/4 res) to Neck N3 (1/8 res).
    Optionally suppresses glare peaks in high-pass edges and applies a semantic gate from N3.
    """

    def __init__(self, c_p2: int, c_n3: int, mid_ratio: float = 0.25, semantic_gate: bool = False):
        super().__init__()
        self.is_new_module = True
        mid_p2 = max(16, int(round(c_p2 * mid_ratio)))
        in_ch = mid_p2 * 5

        gn_mid = _gn_groups(mid_p2, preferred=8)
        gn_n3 = _gn_groups(c_n3, preferred=8)

        self.pre_reduce = nn.Sequential(
            nn.Conv2d(c_p2, mid_p2, kernel_size=1, bias=False),
            nn.GroupNorm(gn_mid, mid_p2),
            nn.SiLU(inplace=True),
        )
        self.fuse = nn.Sequential(
            nn.Conv2d(in_ch, c_n3, kernel_size=1, bias=False),
            nn.GroupNorm(gn_n3, c_n3),
            nn.SiLU(inplace=True),
            nn.Conv2d(c_n3, c_n3, kernel_size=3, stride=1, padding=1, groups=c_n3, bias=False),
            nn.GroupNorm(gn_n3, c_n3),
            nn.SiLU(inplace=True),
        )
        self.proj = nn.Conv2d(c_n3, c_n3, kernel_size=1, bias=True)
        nn.init.zeros_(self.proj.weight)
        nn.init.zeros_(self.proj.bias)
        self.sem_gate = (
            nn.Sequential(nn.Conv2d(c_n3, 1, kernel_size=1, bias=True), nn.Sigmoid())
            if semantic_gate
            else None
        )

    def forward(
        self,
        feat_n3: torch.Tensor,
        feat_p2: torch.Tensor,
        glare_p2: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        th, tw = feat_n3.shape[-2:]
        p2 = self.pre_reduce(feat_p2)
        h2, w2 = p2.shape[-2:]
        if h2 % 2 != 0 or w2 % 2 != 0:
            p2 = F.pad(p2, (0, w2 % 2, 0, h2 % 2), mode="replicate")

        spd = torch.cat(
            [
                p2[..., 0::2, 0::2],
                p2[..., 1::2, 0::2],
                p2[..., 0::2, 1::2],
                p2[..., 1::2, 1::2],
            ],
            dim=1,
        )
        edge_raw = (p2 - F.avg_pool2d(p2, kernel_size=3, stride=1, padding=1)).abs()
        if glare_p2 is not None:
            gp = F.adaptive_max_pool2d(glare_p2, edge_raw.shape[-2:]).to(dtype=edge_raw.dtype)
            edge_raw = edge_raw * (1.0 - gp).clamp(0.0, 1.0)
        edge_hp = F.max_pool2d(edge_raw, 2, 2)
        if spd.shape[-2:] != (th, tw):
            spd = F.interpolate(spd, size=(th, tw), mode="bilinear", align_corners=False)
            edge_hp = F.interpolate(edge_hp, size=(th, tw), mode="bilinear", align_corners=False)

        x = self.fuse(torch.cat([spd, edge_hp], dim=1))
        delta = self.proj(x)
        if self.sem_gate is not None:
            delta = delta * self.sem_gate(feat_n3)
        return feat_n3 + delta


class DarkContrastGate(nn.Module):
    """
    Zero-initialized Lightweight SE + Local-Contrast Spatial Gate for Neck N3/N4/N5.
    """

    def __init__(self, channels: int):
        super().__init__()
        self.is_new_module = True
        mid = max(16, channels // 8)
        self.ch_mlp = nn.Sequential(
            nn.Conv2d(channels, mid, kernel_size=1, bias=True),
            nn.SiLU(inplace=True),
            nn.Conv2d(mid, channels, kernel_size=1, bias=True),
            nn.Sigmoid(),
        )
        self.sp_conv = nn.Sequential(
            nn.Conv2d(1, 1, kernel_size=3, stride=1, padding=1, bias=True),
            nn.Sigmoid(),
        )
        self.res_gamma = nn.Parameter(torch.zeros(1, channels, 1, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        ca = self.ch_mlp(x.mean(dim=(2, 3), keepdim=True))
        dev = (x - F.avg_pool2d(x, kernel_size=3, stride=1, padding=1)).abs().mean(dim=1, keepdim=True)
        sa = self.sp_conv(dev)
        return x + self.res_gamma * (x * ca * sa - x)


# ==================================================================================================
# LLOD-V2 Modules: Glare Attention Suppression & DFL Confidence Calibration (BN-free, Zero-Init)
# ==================================================================================================


def compute_glare_prior(x: torch.Tensor) -> torch.Tensor:
    """
    Compute a stateless FP32 stride-4 glare prior `[B, 2, H/4, W/4]` in `[0, 1]` from RGB `[0, 1]`.
    Channel 0 (`g_peak`): absolute bright saturation in dark scenes.
    Channel 1 (`g_contrast`): sharp bright outlier relative to local neighborhood in dark scenes.
    Strictly 0 where `y4_max <= 0.55`.
    """
    with torch.amp.autocast("cuda", enabled=False):
        xf = x.detach().float()
        r, g, b = xf[:, 0:1], xf[:, 1:2], xf[:, 2:3]
        y = (0.299 * r + 0.587 * g + 0.114 * b).clamp(0.0, 1.0)
        y_scene = y.mean(dim=(2, 3), keepdim=True)
        dark_scene = torch.sigmoid((0.45 - y_scene) * 8.0)

        y4_max = F.max_pool2d(y, kernel_size=4, stride=4, ceil_mode=True)
        y4_avg = F.avg_pool2d(y, kernel_size=4, stride=4, ceil_mode=True)
        y4_bg = F.avg_pool2d(y4_avg, kernel_size=9, stride=1, padding=4)

        g_peak = dark_scene * ((y4_max - 0.72) / 0.28).clamp(0.0, 1.0)
        g_contrast = (
            dark_scene
            * ((y4_max - y4_bg - 0.22) / 0.65).clamp(0.0, 1.0)
            * ((y4_max - 0.55) / 0.25).clamp(0.0, 1.0)
        )
        return torch.cat([g_peak, g_contrast], dim=1)


class GlareKeyBias(nn.Module):
    """Per-head learnable attention logit bias on glare keys inside C2PSA (small non-zero init: 0.05)."""

    def __init__(self, num_heads: int):
        super().__init__()
        self.is_new_module = True
        self.key_scale = nn.Parameter(torch.full((num_heads,), 0.05))

    def forward(self, g_key: torch.Tensor) -> torch.Tensor:
        return (3.0 * torch.tanh(self.key_scale.view(1, -1, 1, 1))) * g_key


class GlareSuppressGate(nn.Module):
    """
    BN-free exact zero-init multiplicative glare suppression gate for Backbone/Neck features.
    Strictly identity outside the local glare support region (`g_support == 0`).
    """

    def __init__(self, channels: int):
        super().__init__()
        self.is_new_module = True
        mid = max(16, channels // 16)
        self.sp_conv = nn.Conv2d(3, 1, kernel_size=3, stride=1, padding=1, bias=True)
        self.ch_mlp = nn.Sequential(
            nn.Conv2d(channels, mid, kernel_size=1, bias=True),
            nn.SiLU(inplace=True),
            nn.Conv2d(mid, channels, kernel_size=1, bias=True),
            nn.Sigmoid(),
        )
        self.res_gamma = nn.Parameter(torch.zeros(channels))

    def forward(self, x: torch.Tensor, glare_prior: torch.Tensor) -> torch.Tensor:
        g = F.adaptive_max_pool2d(glare_prior, x.shape[-2:]).to(dtype=x.dtype)
        g_support = F.max_pool2d((g[:, 0:1] + g[:, 1:2]).clamp(0.0, 1.0), kernel_size=3, stride=1, padding=1)
        feat_e = x.detach().abs().mean(dim=1, keepdim=True)
        feat_e = (feat_e / (feat_e.mean(dim=(2, 3), keepdim=True) + 1e-5)).clamp(0.0, 5.0) * 0.2
        sp = torch.sigmoid(self.sp_conv(torch.cat([g, feat_e * g_support], dim=1))) * g_support
        ch = self.ch_mlp(x.mean(dim=(2, 3), keepdim=True))
        atten = 0.9 * torch.tanh(self.res_gamma.view(1, -1, 1, 1)) * sp * ch
        return x * (1.0 - atten)


class DFLConfidenceCalibrator(nn.Module):
    """
    BN-free small non-zero-init (0.05 scaled normal) box-sharpness to classification-logit residual calibrator.
    Extracts 6 DFL distribution statistics (per-side top-1 prob, mean top-2 mass, normalized sharpness),
    optionally plus 2 illumination priors (`dark_level`, `g_peak`) when `illum_aware=True`,
    and outputs a bounded residual logit shift in `[-2, 2]`.
    """

    def __init__(self, reg_max: int, nc: int, hidden: int = 16, illum_aware: bool = False):
        super().__init__()
        self.is_new_module = True
        self.reg_max = int(reg_max)
        self.illum_aware = bool(illum_aware)
        self.log_rm = math.log(max(self.reg_max, 2))
        in_ch = 8 if self.illum_aware else 6
        self.fc1 = nn.Conv1d(in_ch, hidden, kernel_size=1, bias=True)
        self.act = nn.SiLU(inplace=True)
        self.fc2 = nn.Conv1d(hidden, nc, kernel_size=1, bias=True)
        nn.init.normal_(self.fc2.weight, mean=0.0, std=0.05 / math.sqrt(hidden))
        nn.init.zeros_(self.fc2.bias)

    def forward(
        self, boxes: torch.Tensor, illum_feat: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        with torch.amp.autocast("cuda", enabled=False):
            bs, _, na = boxes.shape
            p = boxes.detach().float().view(bs, 4, self.reg_max, na).softmax(dim=2)
            top1 = p.max(dim=2).values
            top2_mean = p.topk(min(2, self.reg_max), dim=2).values.sum(dim=2).mean(dim=1, keepdim=True)
            sharp = 1.0 + (p * (p + 1e-7).log()).sum(dim=2).mean(dim=1, keepdim=True) / self.log_rm
            if self.illum_aware:
                if illum_feat is None:
                    il = torch.zeros((bs, 2, na), dtype=top1.dtype, device=top1.device)
                else:
                    il = illum_feat.detach().float() - 0.5
                feat = torch.cat([top1 - 0.5, top2_mean - 0.5, sharp - 0.5, il], dim=1)
            else:
                feat = torch.cat([top1, top2_mean, sharp], dim=1) - 0.5
        return 2.0 * torch.tanh(self.fc2(self.act(self.fc1(feat.to(dtype=boxes.dtype)))))


# ==================================================================================================
# LLOD-V3 Modules: Glare Soft-Knee Input, Neck Multi-Scale Context & Supervised IoU Head
# ==================================================================================================


class GlareSoftKneeInput(nn.Module):
    """
    1-scalar learnable FP32 soft-knee highlight compressor for dark scenes (exact zero-init identity).
    Strictly preserves all pixels with luminance Y <= 0.62 (zero dark noise amplification) while
    compressing bright glare spikes before Backbone convolutions can spread halos.
    """

    def __init__(self, tau: float = 0.62):
        super().__init__()
        self.is_new_module = True
        self.tau = float(tau)
        self.knee_alpha = nn.Parameter(torch.tensor(0.0))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        with torch.amp.autocast("cuda", enabled=False):
            xf = x.float()
            r, g, b = xf[:, 0:1], xf[:, 1:2], xf[:, 2:3]
            y = (0.299 * r + 0.587 * g + 0.114 * b).clamp(0.0, 1.0)
            dark_scene = torch.sigmoid((0.45 - y.mean(dim=(2, 3), keepdim=True)) * 8.0)

            tau = self.tau
            excess = F.relu(y - tau)
            y_comp = tau + (1.0 - tau) * 0.55 * torch.tanh(excess / (1.0 - tau + 1e-4))
            alpha = torch.tanh(self.knee_alpha)
            y_new = y + (dark_scene * alpha) * (y_comp - y)
            scale = ((y_new + 1e-4) / (y + 1e-4)).clamp(0.45, 1.05)
            mask_hi = (y > tau).to(xf.dtype)
            out = (xf * (1.0 + mask_hi * (scale - 1.0)) + 0.0 * alpha).clamp(0.0, 1.0)
        return out.to(x.dtype)


class NeckContextBlock(nn.Module):
    """
    BN-free small non-zero-init (0.08 scaled normal) multi-scale depthwise context block for Neck N3/N4/N5 feature maps.
    Defaults to `DW 7x7 + dilated DW 3x3 d=2` (Exp 5); when `dilated5=True` and `use_se=True`,
    uses `DW 7x7 + dilated DW 5x5 d=2` (effective RF 9x9) with channel SE gating.
    """

    def __init__(self, channels: int, dilated5: bool = False, use_se: bool = False):
        super().__init__()
        self.is_new_module = True
        self.dilated5 = bool(dilated5)
        self.use_se = bool(use_se)
        gn = _gn_groups(channels, preferred=8)
        self.dw7 = nn.Conv2d(channels, channels, kernel_size=7, stride=1, padding=3, groups=channels, bias=False)
        if self.dilated5:
            self.dw3d = nn.Conv2d(
                channels, channels, kernel_size=5, stride=1, padding=4, dilation=2, groups=channels, bias=False
            )
        else:
            self.dw3d = nn.Conv2d(
                channels, channels, kernel_size=3, stride=1, padding=2, dilation=2, groups=channels, bias=False
            )
        self.norm = nn.GroupNorm(gn, channels)
        self.act = nn.SiLU(inplace=True)
        if self.use_se:
            mid = max(16, channels // 8)
            self.se = nn.Sequential(
                nn.Conv2d(channels, mid, kernel_size=1, bias=True),
                nn.SiLU(inplace=True),
                nn.Conv2d(mid, channels, kernel_size=1, bias=True),
                nn.Sigmoid(),
            )
        else:
            self.se = None
        self.proj = nn.Conv2d(channels, channels, kernel_size=1, bias=True)
        nn.init.normal_(self.proj.weight, mean=0.0, std=0.08 / math.sqrt(channels))
        nn.init.zeros_(self.proj.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.act(self.norm(self.dw7(x) + self.dw3d(x)))
        if self.se is not None:
            h = h * self.se(h.mean(dim=(2, 3), keepdim=True))
        return x + self.proj(h)


class IoUPredHead(nn.Module):
    """
    BN-free exact zero-init IoU prediction branch attached to detached `cv2` penultimate box features.
    At init `out == 0`, so `sigmoid(0) == 0.5` (exact multiplicative identity during inference).
    """

    def __init__(self, c_in: int, hidden: int = 32):
        super().__init__()
        self.is_new_module = True
        gn = _gn_groups(hidden, preferred=8)
        self.conv1 = nn.Conv2d(c_in, hidden, kernel_size=3, stride=1, padding=1, bias=False)
        self.norm = nn.GroupNorm(gn, hidden)
        self.act = nn.SiLU(inplace=True)
        self.out = nn.Conv2d(hidden, 1, kernel_size=1, bias=True)
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)

    def forward(self, box_feat: torch.Tensor) -> torch.Tensor:
        return self.out(self.act(self.norm(self.conv1(box_feat))))


# ==================================================================================================
# LLOD-V5 Modules: DarkRetinex-Haar-GSCA (BN-free, Exact Zero-Init Identity)
# ==================================================================================================


def compute_retinex_glare_prior(x: torch.Tensor) -> torch.Tensor:
    """
    Compute a stateless FP32 stride-4 physics prior `[B, 4, H/4, W/4]` from RGB `[0, 1]`.
    Channels:
      - 0 `g_peak`: absolute bright saturation in dark scenes (in [0, 1])
      - 1 `g_contrast`: local bright outlier contrast in dark scenes (in [0, 1])
      - 2 `r_dark`: illumination-invariant Retinex log-reflectance edge/structure in dark regions
      - 3 `dark_level`: smooth shadow activation mask (active strictly when l_loc < 0.40)
    """
    with torch.amp.autocast("cuda", enabled=False):
        xf = x.detach().float()
        r, g, b = xf[:, 0:1], xf[:, 1:2], xf[:, 2:3]
        y = (0.299 * r + 0.587 * g + 0.114 * b).clamp(0.0, 1.0)
        y_scene = y.mean(dim=(2, 3), keepdim=True)
        dark_scene = torch.sigmoid((0.45 - y_scene) * 8.0)

        y4_max = F.max_pool2d(y, kernel_size=4, stride=4, ceil_mode=True)
        y4_avg = F.avg_pool2d(y, kernel_size=4, stride=4, ceil_mode=True)
        y4_bg = F.avg_pool2d(y4_avg, kernel_size=9, stride=1, padding=4)

        g_peak = dark_scene * ((y4_max - 0.72) / 0.28).clamp(0.0, 1.0)
        g_contrast = (
            dark_scene
            * ((y4_max - y4_bg - 0.22) / 0.65).clamp(0.0, 1.0)
            * ((y4_max - 0.55) / 0.25).clamp(0.0, 1.0)
        )

        l_loc = 0.5 * F.avg_pool2d(y4_avg, kernel_size=5, stride=1, padding=2) + 0.5 * y4_bg
        dark_level = (1.0 - 2.5 * l_loc).clamp(0.0, 1.0)
        r_dark = dark_level * torch.tanh(2.0 * (torch.log(y4_avg + 0.02) - torch.log(l_loc + 0.02)))
        return torch.cat([g_peak, g_contrast, r_dark, dark_level], dim=1)


class RetinexIllumGate(nn.Module):
    """
    BN-free small non-zero-init (0.08) dual-branch illumination gate combining:
      1. Multiplicative glare halo suppression (strictly identity when `g_support == 0`)
      2. Retinex log-reflectance shadow feature recovery (strictly zero when `dark_level == 0`)
    """

    def __init__(self, channels: int):
        super().__init__()
        self.is_new_module = True
        mid = max(16, channels // 16)

        # Glare suppression branch
        self.glare_sp = nn.Conv2d(3, 1, kernel_size=3, stride=1, padding=1, bias=True)
        self.glare_ch = nn.Sequential(
            nn.Conv2d(channels, mid, kernel_size=1, bias=True),
            nn.SiLU(inplace=True),
            nn.Conv2d(mid, channels, kernel_size=1, bias=True),
            nn.Sigmoid(),
        )
        self.glare_gamma = nn.Parameter(torch.full((channels,), 0.08))

        # Dark Retinex reflectance recovery branch
        self.retinex_enc = nn.Sequential(
            nn.Conv2d(2, 16, kernel_size=3, stride=1, padding=1, bias=False),
            nn.GroupNorm(4, 16),
            nn.SiLU(inplace=True),
        )
        self.retinex_sp = nn.Conv2d(16, 1, kernel_size=1, bias=True)
        self.retinex_ch = nn.Sequential(
            nn.Conv2d(channels, mid, kernel_size=1, bias=True),
            nn.SiLU(inplace=True),
            nn.Conv2d(mid, channels, kernel_size=1, bias=True),
            nn.Sigmoid(),
        )
        self.dark_scale_gamma = nn.Parameter(torch.full((channels,), 0.08))
        self.retinex_bias = nn.Conv2d(16, channels, kernel_size=1, bias=True)
        nn.init.normal_(self.retinex_bias.weight, mean=0.0, std=0.08 / math.sqrt(16))
        nn.init.zeros_(self.retinex_bias.bias)

    def forward(self, x: torch.Tensor, prior: torch.Tensor) -> torch.Tensor:
        g = F.adaptive_max_pool2d(prior[:, 0:2], x.shape[-2:]).to(dtype=x.dtype)
        rd = F.adaptive_avg_pool2d(prior[:, 2:4], x.shape[-2:]).to(dtype=x.dtype)

        g_support = F.max_pool2d((g[:, 0:1] + g[:, 1:2]).clamp(0.0, 1.0), kernel_size=3, stride=1, padding=1)
        feat_e = x.detach().abs().mean(dim=1, keepdim=True)
        feat_e = (feat_e / (feat_e.mean(dim=(2, 3), keepdim=True) + 1e-5)).clamp(0.0, 5.0) * 0.2
        sp_g = torch.sigmoid(self.glare_sp(torch.cat([g, feat_e * g_support], dim=1))) * g_support
        x_gap = x.mean(dim=(2, 3), keepdim=True)
        glare_atten = 0.9 * torch.tanh(self.glare_gamma.view(1, -1, 1, 1)) * sp_g * self.glare_ch(x_gap)

        dark_w = rd[:, 1:2]
        r_feat = self.retinex_enc(rd)
        sp_d = torch.tanh(self.retinex_sp(r_feat)) * dark_w
        dark_gain = 0.5 * torch.tanh(self.dark_scale_gamma.view(1, -1, 1, 1)) * sp_d * self.retinex_ch(x_gap)
        dark_bias = self.retinex_bias(r_feat) * dark_w
        return x * (1.0 - glare_atten + dark_gain) + dark_bias


class HaarWaveletP2Bridge(nn.Module):
    """
    BN-free small non-zero-init (0.05-0.08) 2D orthogonal Haar wavelet bridge from Backbone P2 (1/4) to Neck N3 (1/8).
    Separates LL (low-freq structure), LH/HL (directional edges, glare-suppressed), and HH
    (diagonal high-freq shot noise, dark+glare gated with learnable init bias=-1.0).
    """

    def __init__(
        self,
        c_p2: int,
        c_n3: int,
        mid_ratio: float = 0.25,
        use_retinex_haar: bool = False,
    ):
        super().__init__()
        self.is_new_module = True
        self.use_retinex_haar = bool(use_retinex_haar)
        mid = max(16, int(round(c_p2 * mid_ratio)))
        gn_mid = _gn_groups(mid, preferred=8)
        gn_n3 = _gn_groups(c_n3, preferred=8)

        self.pre_reduce = nn.Sequential(
            nn.Conv2d(c_p2, mid, kernel_size=1, bias=False),
            nn.GroupNorm(gn_mid, mid),
            nn.SiLU(inplace=True),
        )
        self.hh_gate = nn.Conv2d(2, mid, kernel_size=1, bias=True)
        nn.init.normal_(self.hh_gate.weight, mean=0.0, std=0.05 / math.sqrt(2))
        nn.init.constant_(self.hh_gate.bias, -1.0)
        if self.use_retinex_haar:
            self.dark_edge_gain = nn.Parameter(torch.full((1, mid, 1, 1), 0.08))
        else:
            self.dark_edge_gain = None

        fuse_in_ch = mid * 4 + (3 if self.use_retinex_haar else 0)
        self.fuse = nn.Sequential(
            nn.Conv2d(fuse_in_ch, c_n3, kernel_size=1, bias=False),
            nn.GroupNorm(gn_n3, c_n3),
            nn.SiLU(inplace=True),
            nn.Conv2d(c_n3, c_n3, kernel_size=3, stride=1, padding=1, groups=c_n3, bias=False),
            nn.GroupNorm(gn_n3, c_n3),
            nn.SiLU(inplace=True),
        )
        self.proj = nn.Conv2d(c_n3, c_n3, kernel_size=1, bias=True)
        nn.init.normal_(self.proj.weight, mean=0.0, std=0.08 / math.sqrt(c_n3))
        nn.init.zeros_(self.proj.bias)

    def forward(
        self,
        feat_n3: torch.Tensor,
        feat_p2: torch.Tensor,
        prior: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        th, tw = feat_n3.shape[-2:]
        p2 = self.pre_reduce(feat_p2)
        h2, w2 = p2.shape[-2:]
        if h2 % 2 != 0 or w2 % 2 != 0:
            p2 = F.pad(p2, (0, w2 % 2, 0, h2 % 2), mode="replicate")

        a = p2[..., 0::2, 0::2]
        b = p2[..., 0::2, 1::2]
        c = p2[..., 1::2, 0::2]
        d = p2[..., 1::2, 1::2]
        ll = 0.5 * (a + b + c + d)
        lh = 0.5 * (a - b + c - d)
        hl = 0.5 * (a + b - c - d)
        hh = 0.5 * (a - b - c + d)

        if prior is not None:
            g_p3 = F.adaptive_max_pool2d(prior[:, 0:1], ll.shape[-2:]).to(dtype=ll.dtype)
            d_p3 = F.adaptive_avg_pool2d(prior[:, 3:4], ll.shape[-2:]).to(dtype=ll.dtype)
            glare_keep = (1.0 - g_p3).clamp(0.0, 1.0)
            hh_keep = torch.sigmoid(self.hh_gate(torch.cat([d_p3, g_p3], dim=1)))
            lh = lh * glare_keep
            hl = hl * glare_keep
            hh = hh * hh_keep * glare_keep
            if self.dark_edge_gain is not None:
                edge_boost = 1.0 + 0.8 * torch.tanh(self.dark_edge_gain) * d_p3
                lh = lh * edge_boost
                hl = hl * edge_boost

        if self.use_retinex_haar:
            if prior is not None:
                r4 = prior[:, 2:3].to(dtype=p2.dtype)
                if r4.shape[-2:] != p2.shape[-2:]:
                    r4 = F.interpolate(r4, size=p2.shape[-2:], mode="bilinear", align_corners=False)
                ra = r4[..., 0::2, 0::2]
                rb = r4[..., 0::2, 1::2]
                rc = r4[..., 1::2, 0::2]
                rd_ = r4[..., 1::2, 1::2]
                ll_r = 0.5 * (ra + rb + rc + rd_)
                lh_r = 0.5 * (ra - rb + rc - rd_)
                hl_r = 0.5 * (ra + rb - rc - rd_)
                cat = torch.cat([ll, lh, hl, hh, ll_r, lh_r, hl_r], dim=1)
            else:
                z3 = ll.new_zeros((ll.shape[0], 3, ll.shape[2], ll.shape[3])) + 0.0 * self.dark_edge_gain.sum()
                cat = torch.cat([ll, lh, hl, hh, z3], dim=1)
        else:
            cat = torch.cat([ll, lh, hl, hh], dim=1)
        if cat.shape[-2:] != (th, tw):
            cat = F.interpolate(cat, size=(th, tw), mode="bilinear", align_corners=False)
        return feat_n3 + self.proj(self.fuse(cat))


class DarkSceneGlobalAttn(nn.Module):
    """
    BN-free small non-zero-init (0.05-0.08) spatial-reduction global self-attention with physics-aware
    glare-key repulsion and dark-key attraction biases, fused with local DW 7x7 context + SE.
    """

    def __init__(self, channels: int, dim: int = 128, num_heads: int = 4, sr_ratio: int = 2):
        super().__init__()
        self.is_new_module = True
        assert dim % num_heads == 0, f"dim ({dim}) must be divisible by num_heads ({num_heads})"
        self.dim = int(dim)
        self.num_heads = int(num_heads)
        self.head_dim = self.dim // self.num_heads
        self.scale = self.head_dim ** -0.5
        self.sr_ratio = int(sr_ratio)
        gn_d = _gn_groups(self.dim, preferred=8)

        self.q_proj = nn.Sequential(
            nn.Conv2d(channels, self.dim, kernel_size=1, bias=False),
            nn.GroupNorm(gn_d, self.dim),
        )
        if self.sr_ratio > 1:
            self.sr = nn.Sequential(
                nn.Conv2d(
                    channels,
                    channels,
                    kernel_size=self.sr_ratio,
                    stride=self.sr_ratio,
                    groups=channels,
                    bias=False,
                ),
                nn.Conv2d(channels, self.dim, kernel_size=1, bias=False),
                nn.GroupNorm(gn_d, self.dim),
            )
        else:
            self.sr = nn.Sequential(
                nn.Conv2d(channels, self.dim, kernel_size=1, bias=False),
                nn.GroupNorm(gn_d, self.dim),
            )

        self.k_proj = nn.Conv2d(self.dim, self.dim, kernel_size=1, bias=False)
        self.v_proj = nn.Conv2d(self.dim, self.dim, kernel_size=1, bias=False)
        self.glare_key_bias = nn.Parameter(torch.full((self.num_heads,), 0.05))
        self.dark_key_bias = nn.Parameter(torch.full((self.num_heads,), 0.05))

        self.local_dw = nn.Conv2d(
            self.dim, self.dim, kernel_size=7, stride=1, padding=3, groups=self.dim, bias=False
        )
        self.out_norm = nn.GroupNorm(gn_d, self.dim)
        self.act = nn.SiLU(inplace=True)
        se_mid = max(16, self.dim // 4)
        self.se = nn.Sequential(
            nn.Conv2d(self.dim, se_mid, kernel_size=1, bias=True),
            nn.SiLU(inplace=True),
            nn.Conv2d(se_mid, self.dim, kernel_size=1, bias=True),
            nn.Sigmoid(),
        )
        self.proj = nn.Conv2d(self.dim, channels, kernel_size=1, bias=True)
        nn.init.normal_(self.proj.weight, mean=0.0, std=0.08 / math.sqrt(self.dim))
        nn.init.zeros_(self.proj.bias)

    def forward(self, x: torch.Tensor, prior: Optional[torch.Tensor] = None) -> torch.Tensor:
        b, _, h_in, w_in = x.shape
        q_map = self.q_proj(x)
        x_kv = x
        if self.sr_ratio > 1 and (h_in % self.sr_ratio != 0 or w_in % self.sr_ratio != 0):
            pad_h = (self.sr_ratio - h_in % self.sr_ratio) % self.sr_ratio
            pad_w = (self.sr_ratio - w_in % self.sr_ratio) % self.sr_ratio
            x_kv = F.pad(x_kv, (0, pad_w, 0, pad_h), mode="replicate")
        kv_map = self.sr(x_kv)
        hk, wk = kv_map.shape[-2:]

        with torch.amp.autocast("cuda", enabled=False):
            q = q_map.float().view(b, self.num_heads, self.head_dim, h_in * w_in)
            k = self.k_proj(kv_map.float()).view(b, self.num_heads, self.head_dim, hk * wk)
            v = self.v_proj(kv_map.float()).view(b, self.num_heads, self.head_dim, hk * wk)
            logits = (q.transpose(-2, -1) @ k) * self.scale
            if prior is not None:
                g_kv = F.adaptive_max_pool2d(prior[:, 0:1].float(), (hk, wk)).flatten(2).unsqueeze(1)
                d_kv = F.adaptive_avg_pool2d(prior[:, 3:4].float(), (hk, wk)).flatten(2).unsqueeze(1)
                logits = (
                    logits
                    - (3.0 * torch.tanh(self.glare_key_bias).view(1, -1, 1, 1)) * g_kv
                    + (2.0 * torch.tanh(self.dark_key_bias).view(1, -1, 1, 1)) * d_kv
                )
            attn = logits.softmax(dim=-1)
            out_attn = (v @ attn.transpose(-2, -1)).view(b, self.dim, h_in, w_in).to(x.dtype)

        h = self.act(self.out_norm(out_attn + self.local_dw(q_map)))
        h = h * self.se(h.mean(dim=(2, 3), keepdim=True))
        return x + self.proj(h)
