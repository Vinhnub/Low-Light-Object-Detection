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
from typing import Any, Dict, List, Optional, Tuple, Union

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

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, C, H, W = x.shape
        N = H * W
        qkv = self.qkv(x)
        q, k, v = qkv.view(
            B, self.num_heads, self.key_dim * 2 + self.head_dim, N
        ).split([self.key_dim, self.key_dim, self.head_dim], dim=2)

        if self.format == "coreml" and hasattr(F, "scaled_dot_product_attention"):
            x = F.scaled_dot_product_attention(
                q.transpose(-2, -1), k.transpose(-2, -1), v.transpose(-2, -1)
            )
            x = x.transpose(-2, -1).reshape(B, C, H, W) + self.pe(v.reshape(B, C, H, W))
        else:
            attn = ((q * self.scale).transpose(-2, -1) @ k).softmax(dim=-1)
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

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(x) if self.add else self.attn(x)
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

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        a, b = self.cv1(x).split((self.c, self.c), dim=1)
        b = self.m(b)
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
# Minimal Parallel Physics-Prior Side-Adapter (M1..M4, Zero-Init ControlNet Style)
# ==================================================================================================

def _gn_groups(channels: int) -> int:
    """Largest valid GroupNorm group count dividing `channels`."""
    for g in (8, 4, 2, 1):
        if channels % g == 0:
            return g
    return 1


class _DWConvGN(nn.Module):
    """Depthwise-separable Conv + GroupNorm + SiLU block (batch-size & DDP friendly)."""

    def __init__(self, c1: int, c2: int, k: int = 3, s: int = 1):
        super().__init__()
        self.dw = nn.Conv2d(c1, c1, kernel_size=k, stride=s, padding=k // 2, groups=c1, bias=False)
        self.pw = nn.Conv2d(c1, c2, kernel_size=1, stride=1, padding=0, bias=False)
        self.norm = nn.GroupNorm(_gn_groups(c2), c2)
        self.act = nn.SiLU(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.act(self.norm(self.pw(self.dw(x))))


class _SideResSEBlock(nn.Module):
    """
    BN-free Residual Large-Kernel (DWConv 5x5) + Inverted Bottleneck + Squeeze-and-Excitation block.
    Provides wide spatial receptive field and per-image channel recalibration for the parallel
    low-light Side-Encoder without BatchNorm shock under frozen-backbone DDP training.
    """

    def __init__(self, channels: int, expand_ratio: float = 2.0, kernel_size: int = 5):
        super().__init__()
        mid = max(channels, int(round(channels * expand_ratio)))
        se_dim = max(8, channels // 4)
        self.dw = nn.Conv2d(
            channels,
            channels,
            kernel_size=kernel_size,
            stride=1,
            padding=kernel_size // 2,
            groups=channels,
            bias=False,
        )
        self.norm1 = nn.GroupNorm(_gn_groups(channels), channels)
        self.pw1 = nn.Conv2d(channels, mid, kernel_size=1, bias=False)
        self.act = nn.SiLU(inplace=True)
        self.pw2 = nn.Conv2d(mid, channels, kernel_size=1, bias=False)
        self.norm2 = nn.GroupNorm(_gn_groups(channels), channels)
        self.se = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(channels, se_dim, kernel_size=1, bias=True),
            nn.SiLU(inplace=True),
            nn.Conv2d(se_dim, channels, kernel_size=1, bias=True),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.norm1(self.dw(x))
        h = self.norm2(self.pw2(self.act(self.pw1(h))))
        return x + h * self.se(h)


class _SideEncoderStage(nn.Module):
    """
    Upgraded Low-Light Side-Encoder stage:
    Full 3x3 stride-2 Conv downsample (GroupNorm + SiLU) followed by `num_blocks`
    Residual DWConv-5x5 + SE blocks for strong parallel dark-domain feature learning.
    """

    def __init__(self, c1: int, c2: int, num_blocks: int = 2):
        super().__init__()
        self.down = nn.Sequential(
            nn.Conv2d(c1, c2, kernel_size=3, stride=2, padding=1, bias=False),
            nn.GroupNorm(_gn_groups(c2), c2),
            nn.SiLU(inplace=True),
        )
        self.blocks = nn.Sequential(*(_SideResSEBlock(c2) for _ in range(num_blocks)))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.blocks(self.down(x))


def _make_zero_conv(c1: int, c2: int, k: int = 1) -> nn.Conv2d:
    """Zero-initialized Conv2d preserving exact COCO pretrained output at Epoch 0."""
    conv = nn.Conv2d(c1, c2, kernel_size=k, stride=1, padding=k // 2, bias=True)
    nn.init.zeros_(conv.weight)
    nn.init.zeros_(conv.bias)
    return conv


class RetinexIlluminationPrior(nn.Module):
    """
    Module 1 — Retinex Illumination Prior.
    Estimates local illumination L, bounded log-Retinex reflectance R, and darkness map D = 1 - L
    at half resolution (H/2), then encodes [R, L] to P2/4.
    """

    def __init__(self, in_channels: int = 3, out_channels: int = 32, eps: float = 1e-2):
        super().__init__()
        self.eps = float(eps)
        self.stem = nn.Sequential(
            nn.Conv2d(in_channels + 1, out_channels, kernel_size=3, stride=2, padding=1, bias=False),
            nn.GroupNorm(_gn_groups(out_channels), out_channels),
            nn.SiLU(inplace=True),
            _DWConvGN(out_channels, out_channels, k=3, s=1),
        )

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        x_half = F.avg_pool2d(x.float().clamp(0.0, 1.0), kernel_size=2, stride=2)
        v = x_half.amax(dim=1, keepdim=True)
        illum = F.avg_pool2d(v, kernel_size=7, stride=1, padding=3, count_include_pad=False)
        reflectance = torch.tanh(0.5 * (torch.log(x_half + self.eps) - torch.log(illum + self.eps)))
        dark_map = (1.0 - illum).clamp(0.0, 1.0)
        cue = torch.cat((reflectance, illum), dim=1).to(dtype=self.stem[0].weight.dtype)
        return self.stem(cue), reflectance, dark_map


class HaarNoiseGatedEdge(nn.Module):
    """
    Module 2 — Fast 2D Haar Wavelet Edge Extractor with Darkness-Adaptive Noise Shrinkage.
    Uses a frozen grouped 2x2 Conv2d Haar filter bank (H/2 -> H/4) and soft-thresholds
    high-frequency subbands [LH, HL, HH] with a learned threshold tau(D).
    """

    def __init__(self, in_channels: int = 3, out_channels: int = 32):
        super().__init__()
        self.in_channels = int(in_channels)
        # Fixed 2D Haar kernels for each channel: LL, LH, HL, HH (shape: 4*C, 1, 2, 2)
        base_kernels = torch.tensor(
            [
                [[0.5, 0.5], [0.5, 0.5]],
                [[0.5, -0.5], [0.5, -0.5]],
                [[0.5, 0.5], [-0.5, -0.5]],
                [[0.5, -0.5], [-0.5, 0.5]],
            ],
            dtype=torch.float32,
        )
        haar_bank = base_kernels.unsqueeze(0).repeat(in_channels, 1, 1, 1).reshape(4 * in_channels, 1, 2, 2)
        self.register_buffer("haar_weight", haar_bank)

        high_ch = 3 * in_channels
        self.thresh_conv = nn.Conv2d(1, high_ch, kernel_size=1, bias=True)
        nn.init.constant_(self.thresh_conv.weight, 0.15)
        nn.init.constant_(self.thresh_conv.bias, -2.5)

        self.encoder = nn.Sequential(
            nn.Conv2d(4 * in_channels, out_channels, kernel_size=1, bias=False),
            nn.GroupNorm(_gn_groups(out_channels), out_channels),
            nn.SiLU(inplace=True),
            _DWConvGN(out_channels, out_channels, k=3, s=1),
        )

    def forward(self, signal_half: torch.Tensor, dark_map_half: torch.Tensor) -> torch.Tensor:
        w_dtype = self.encoder[0].weight.dtype
        sig = signal_half.to(dtype=w_dtype)
        h, w = sig.shape[-2], sig.shape[-1]
        h2, w2 = (h // 2) * 2, (w // 2) * 2
        if h2 != h or w2 != w:
            sig = sig[..., :h2, :w2]
            dark_map_half = dark_map_half[..., :h2, :w2]

        subbands = F.conv2d(
            sig, self.haar_weight.to(dtype=w_dtype), stride=2, groups=self.in_channels
        ).view(sig.shape[0], self.in_channels, 4, h2 // 2, w2 // 2)
        ll = subbands[:, :, 0]
        high = subbands[:, :, 1:].reshape(sig.shape[0], 3 * self.in_channels, h2 // 2, w2 // 2)

        dark_p2 = F.avg_pool2d(dark_map_half.to(dtype=w_dtype), kernel_size=2, stride=2)
        tau = 0.25 * F.softplus(self.thresh_conv(dark_p2))
        high_clean = torch.sign(high) * F.relu(high.abs() - tau)
        return self.encoder(torch.cat((ll, high_clean), dim=1))


class SemanticBGSuppressionGate(nn.Module):
    """
    Module 3 — Physics-Guided Cross-Domain Bottleneck Backbone Adapter (v6).
    1. Computes global-context foreground gate `M_fg` to suppress background noise in `side_clean`.
    2. Jointly compresses frozen COCO `backbone_feat` (carrying pretrained semantic filters) and
       `side_clean` into a BN-free low-rank bottleneck (`adapter_dim`), mixes them across 3x3 & 5x5
       spatial receptive fields, and predicts bounded Affine Scale + Shift recalibration:
       `P_out = P_i * (1 + alpha_s * tanh(gamma)) + alpha_b * beta`.
    """

    def __init__(
        self,
        backbone_ch: int,
        side_ch: int,
        sem_ch: int,
        gate_dim: int = 32,
        adapter_dim: Optional[int] = None,
        alpha_init: float = 0.01,
    ):
        super().__init__()
        self.alpha_init = float(alpha_init)
        adim = int(adapter_dim) if adapter_dim is not None else max(32, min(64, (side_ch // 8) * 8))
        self.proj_b = nn.Conv2d(backbone_ch, gate_dim, kernel_size=1, bias=False)
        self.proj_s = nn.Conv2d(side_ch, gate_dim, kernel_size=1, bias=False)
        self.proj_sem = nn.Conv2d(sem_ch, gate_dim, kernel_size=1, bias=False)
        self.gate = nn.Sequential(
            _DWConvGN(gate_dim, gate_dim, k=3, s=1),
            nn.Conv2d(gate_dim, 1, kernel_size=1, bias=True),
        )
        # Cross-domain bottleneck: re-mixes frozen COCO semantic channels with Physics side_clean
        self.bb_down = nn.Sequential(
            nn.Conv2d(backbone_ch, adim, kernel_size=1, bias=False),
            nn.GroupNorm(_gn_groups(adim), adim),
            nn.SiLU(inplace=True),
        )
        self.side_down = nn.Sequential(
            nn.Conv2d(side_ch, adim, kernel_size=1, bias=False),
            nn.GroupNorm(_gn_groups(adim), adim),
            nn.SiLU(inplace=True),
        )
        self.adapter_mix = nn.Sequential(
            _DWConvGN(adim, adim, k=3, s=1),
            _DWConvGN(adim, adim, k=5, s=1),
        )
        self.proj_scale = nn.Conv2d(adim, backbone_ch, kernel_size=1, bias=True)
        self.proj_out = nn.Conv2d(adim, backbone_ch, kernel_size=1, bias=True)
        self.alpha_scale = nn.Parameter(torch.tensor(self.alpha_init))
        self.alpha = nn.Parameter(torch.tensor(self.alpha_init))

    def reset_zero_convs(self) -> None:
        for head in (self.proj_scale, self.proj_out):
            nn.init.kaiming_normal_(head.weight, mode="fan_out", nonlinearity="linear")
            if head.bias is not None:
                nn.init.zeros_(head.bias)
        self.alpha_scale.data.fill_(self.alpha_init)
        self.alpha.data.fill_(self.alpha_init)

    def forward(
        self, backbone_feat: torch.Tensor, side_feat: torch.Tensor, sem_feat: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        hw = backbone_feat.shape[-2:]
        if side_feat.shape[-2:] != hw:
            side_feat = F.interpolate(side_feat, size=hw, mode="bilinear", align_corners=False)
        if sem_feat.shape[-2:] != hw:
            sem_feat = F.interpolate(sem_feat, size=hw, mode="bilinear", align_corners=False)
        side_t = side_feat.to(dtype=backbone_feat.dtype)
        fg_mask = torch.sigmoid(self.gate(self.proj_b(backbone_feat) + self.proj_s(side_t) + self.proj_sem(sem_feat)))
        side_clean = side_t * (0.5 + 0.5 * fg_mask)
        fused = self.bb_down(backbone_feat) + self.side_down(side_clean)
        adapted = fused + self.adapter_mix(fused)
        scale_mod = 1.0 + self.alpha_scale.to(dtype=backbone_feat.dtype) * torch.tanh(self.proj_scale(adapted))
        shift_mod = self.alpha.to(dtype=backbone_feat.dtype) * self.proj_out(adapted)
        return backbone_feat * scale_mod + shift_mod, side_clean


class P2ToN3LateralInjector(nn.Module):
    """
    High-Resolution P2 (160x160) + Physics s2 (160x160) -> Neck N3 (80x80) Lateral Injector.
    Uses lossless Space-to-Depth (PixelUnshuffle x2) to preserve tiny/dim object boundaries
    (Bottle, Cup, Boat, Chair) and gates them with N3 semantic context to reject shallow P2
    background noise before residual injection into N3 (propagating into N4/N5 via PAN).
    """

    def __init__(
        self,
        p2_ch: int,
        s2_ch: int,
        n3_ch: int,
        mid_ch: int = 64,
        gate_dim: int = 32,
        alpha_init: float = 0.01,
    ):
        super().__init__()
        self.alpha_init = float(alpha_init)
        self.p2_proj = nn.Sequential(
            nn.Conv2d(p2_ch, mid_ch, kernel_size=1, bias=False),
            nn.GroupNorm(_gn_groups(mid_ch), mid_ch),
            nn.SiLU(inplace=True),
        )
        self.s2_proj = nn.Sequential(
            nn.Conv2d(s2_ch, mid_ch, kernel_size=1, bias=False),
            nn.GroupNorm(_gn_groups(mid_ch), mid_ch),
            nn.SiLU(inplace=True),
        )
        # PixelUnshuffle(2) maps (mid_ch, 2H, 2W) -> (4 * mid_ch, H, W) losslessly
        self.s2d_reduce = nn.Sequential(
            nn.Conv2d(mid_ch * 4, n3_ch, kernel_size=1, bias=False),
            nn.GroupNorm(_gn_groups(n3_ch), n3_ch),
            nn.SiLU(inplace=True),
        )
        # N3-guided spatial semantic gate rejecting raw P2 background clutter
        self.proj_n3 = nn.Conv2d(n3_ch, gate_dim, kernel_size=1, bias=False)
        self.proj_p2d = nn.Conv2d(n3_ch, gate_dim, kernel_size=1, bias=False)
        self.gate = nn.Sequential(
            _DWConvGN(gate_dim, gate_dim, k=3, s=1),
            nn.Conv2d(gate_dim, 1, kernel_size=1, bias=True),
        )
        self.proj_out = nn.Conv2d(n3_ch, n3_ch, kernel_size=1, bias=True)
        self.alpha = nn.Parameter(torch.tensor(self.alpha_init))

    def reset_zero_convs(self) -> None:
        nn.init.kaiming_normal_(self.proj_out.weight, mode="fan_out", nonlinearity="linear")
        if self.proj_out.bias is not None:
            nn.init.zeros_(self.proj_out.bias)
        self.alpha.data.fill_(self.alpha_init)

    def forward(
        self, n3_feat: torch.Tensor, p2_feat: torch.Tensor, s2_feat: torch.Tensor
    ) -> torch.Tensor:
        hw_n3 = n3_feat.shape[-2:]
        hw_p2 = (hw_n3[0] * 2, hw_n3[1] * 2)
        p2_t = p2_feat.to(dtype=n3_feat.dtype)
        s2_t = s2_feat.to(dtype=n3_feat.dtype)
        if p2_t.shape[-2:] != hw_p2:
            p2_t = F.interpolate(p2_t, size=hw_p2, mode="bilinear", align_corners=False)
        if s2_t.shape[-2:] != hw_p2:
            s2_t = F.interpolate(s2_t, size=hw_p2, mode="bilinear", align_corners=False)

        fused_p2 = self.p2_proj(p2_t) + self.s2_proj(s2_t)
        p2_down = self.s2d_reduce(F.pixel_unshuffle(fused_p2, downscale_factor=2))
        if p2_down.shape[-2:] != hw_n3:
            p2_down = F.interpolate(p2_down, size=hw_n3, mode="bilinear", align_corners=False)

        fg_gate = torch.sigmoid(self.gate(self.proj_n3(n3_feat) + self.proj_p2d(p2_down)))
        p2_clean = p2_down * fg_gate
        return n3_feat + self.alpha.to(dtype=n3_feat.dtype) * self.proj_out(p2_clean)


class ZeroControlInjector(nn.Module):
    """Minimal alpha-scaled residual injector used when M3 is ablated off."""

    def __init__(self, side_ch: int, backbone_ch: int, alpha_init: float = 0.01):
        super().__init__()
        self.alpha_init = float(alpha_init)
        self.proj_out = nn.Conv2d(side_ch, backbone_ch, kernel_size=1, bias=True)
        self.alpha = nn.Parameter(torch.tensor(self.alpha_init))

    def reset_zero_convs(self) -> None:
        nn.init.kaiming_normal_(self.proj_out.weight, mode="fan_out", nonlinearity="linear")
        if self.proj_out.bias is not None:
            nn.init.zeros_(self.proj_out.bias)
        self.alpha.data.fill_(self.alpha_init)

    def forward(
        self, backbone_feat: torch.Tensor, side_feat: torch.Tensor, sem_feat: Optional[torch.Tensor] = None
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        if side_feat.shape[-2:] != backbone_feat.shape[-2:]:
            side_feat = F.interpolate(side_feat, size=backbone_feat.shape[-2:], mode="bilinear", align_corners=False)
        side_t = side_feat.to(dtype=backbone_feat.dtype)
        return backbone_feat + self.alpha.to(dtype=backbone_feat.dtype) * self.proj_out(side_t), side_t


class AxialBoundaryBoxInjector(nn.Module):
    """
    Module 4 — Decoupled Horizontal (1x7) & Vertical (7x1) Boundary Injector for `Detect.cv2`.
    Enhances bounding-box edge localization without perturbing classification features (`Detect.cv3`).
    """

    def __init__(
        self,
        neck_ch: int,
        side_ch: int,
        bnd_dim: int = 32,
        strip_kernel: int = 7,
        alpha_init: float = 0.01,
    ):
        super().__init__()
        self.alpha_init = float(alpha_init)
        pad = strip_kernel // 2
        self.proj_n = nn.Conv2d(neck_ch, bnd_dim, kernel_size=1, bias=False)
        self.proj_s = nn.Conv2d(side_ch, bnd_dim, kernel_size=1, bias=False)
        self.dw_horiz = nn.Conv2d(bnd_dim, bnd_dim, kernel_size=(1, strip_kernel), padding=(0, pad), groups=bnd_dim, bias=False)
        self.dw_vert = nn.Conv2d(bnd_dim, bnd_dim, kernel_size=(strip_kernel, 1), padding=(pad, 0), groups=bnd_dim, bias=False)
        self.mix = nn.Sequential(
            nn.Conv2d(bnd_dim, bnd_dim, kernel_size=1, bias=False),
            nn.GroupNorm(_gn_groups(bnd_dim), bnd_dim),
            nn.SiLU(inplace=True),
        )
        self.proj_out = nn.Conv2d(bnd_dim, neck_ch, kernel_size=1, bias=True)
        self.alpha = nn.Parameter(torch.tensor(self.alpha_init))

    def reset_zero_convs(self) -> None:
        nn.init.kaiming_normal_(self.proj_out.weight, mode="fan_out", nonlinearity="linear")
        if self.proj_out.bias is not None:
            nn.init.zeros_(self.proj_out.bias)
        self.alpha.data.fill_(self.alpha_init)

    def forward(self, neck_feat: torch.Tensor, side_clean: torch.Tensor) -> torch.Tensor:
        if side_clean.shape[-2:] != neck_feat.shape[-2:]:
            side_clean = F.interpolate(side_clean, size=neck_feat.shape[-2:], mode="bilinear", align_corners=False)
        h = F.silu(self.proj_n(neck_feat) + self.proj_s(side_clean.to(dtype=neck_feat.dtype)), inplace=True)
        h_axial = self.mix(self.dw_horiz(h) + self.dw_vert(h))
        return neck_feat + self.alpha.to(dtype=neck_feat.dtype) * self.proj_out(h_axial)


class PreBackboneLowLightFrontend(nn.Module):
    """
    Upgraded Pre-Backbone Physics-Guided Low-Light Frontend.
    Conditioned on fused M1 (Retinex) + M2 (Haar Edge) features `s2` (H/4),
    adapts raw low-light RGB inputs before the frozen COCO YOLOv11 backbone in 3 steps:
      1. Darkness- & Edge-Aware High-Frequency Denoise/Sharpen (suppresses dark sensor
         noise before tone-curve amplification while preserving/sharpening true silhouettes).
      2. Multi-Scale Scene-Aware 4-Step Retinex/Zero-DCE Tone Curve fusing local (3x3),
         wide-context (dilated 3x3, d=2), and global scene exposure (GAP) features.
      3. Global Residual 3x3 Color Correction Matrix + bounded local RGB detail refinement
         to align low-light color casts toward COCO daytime RGB statistics.
    All pixel-space operations execute in FP32 for AMP GradScaler stability and stay strictly
    bounded within [0, 1].
    """

    def __init__(self, feat_ch: int = 32, in_channels: int = 3, alpha_init: float = 0.01):
        super().__init__()
        self.feat_ch = int(feat_ch)
        self.in_channels = int(in_channels)
        self.alpha_init = float(alpha_init)

        # Multi-scale context extraction on s2 (H/4): local + dilated wide-context + global scene exposure
        self.local_branch = _DWConvGN(feat_ch, feat_ch, k=3, s=1)
        self.ctx_branch = nn.Sequential(
            nn.Conv2d(feat_ch, feat_ch, kernel_size=3, stride=1, padding=2, dilation=2, groups=feat_ch, bias=False),
            nn.Conv2d(feat_ch, feat_ch, kernel_size=1, stride=1, padding=0, bias=False),
            nn.GroupNorm(_gn_groups(feat_ch), feat_ch),
            nn.SiLU(inplace=True),
        )
        self.global_fc = nn.Sequential(
            nn.Linear(feat_ch, feat_ch, bias=True),
            nn.SiLU(inplace=True),
        )
        self.fuse = nn.Sequential(
            nn.Conv2d(feat_ch * 2, feat_ch, kernel_size=1, bias=False),
            nn.GroupNorm(_gn_groups(feat_ch), feat_ch),
            nn.SiLU(inplace=True),
        )

        # Prediction heads (Kaiming-initialized + learnable alpha_init residual scales)
        self.curve_head = nn.Conv2d(feat_ch, 4 * in_channels, kernel_size=1, bias=True)
        self.denoise_head = nn.Conv2d(feat_ch, 2 * in_channels, kernel_size=1, bias=True)
        self.ccm_head = nn.Linear(feat_ch, in_channels * in_channels + in_channels, bias=True)

        self.curve_alpha = nn.Parameter(torch.tensor(self.alpha_init))
        self.denoise_alpha = nn.Parameter(torch.tensor(self.alpha_init))
        self.ccm_alpha = nn.Parameter(torch.tensor(self.alpha_init))

    def reset_zero_convs(self) -> None:
        for head in (self.curve_head, self.denoise_head, self.ccm_head):
            nn.init.kaiming_normal_(head.weight, mode="fan_out", nonlinearity="linear")
            if head.bias is not None:
                nn.init.zeros_(head.bias)
        self.curve_alpha.data.fill_(self.alpha_init)
        self.denoise_alpha.data.fill_(self.alpha_init)
        self.ccm_alpha.data.fill_(self.alpha_init)

    def forward(self, x_in: torch.Tensor, s2: torch.Tensor) -> torch.Tensor:
        w_dtype = self.curve_head.weight.dtype
        s2_t = s2.to(dtype=w_dtype)

        f_local = self.local_branch(s2_t)
        f_ctx = self.ctx_branch(s2_t)
        g_vec = self.global_fc(s2_t.mean(dim=(-2, -1)))
        feat = self.fuse(torch.cat((f_local, f_ctx), dim=1)) + g_vec.unsqueeze(-1).unsqueeze(-1)
        g_fused = feat.mean(dim=(-2, -1))

        # Run pixel-space denoising, 4-step tone curve, and CCM in FP32 for AMP stability
        with torch.amp.autocast(device_type=x_in.device.type, enabled=False):
            feat_w = feat.to(dtype=w_dtype)
            g_fused_w = g_fused.to(dtype=w_dtype)
            raw_curve = self.curve_head(feat_w).float()
            raw_dn = self.denoise_head(feat_w).float()
            raw_ccm_all = self.ccm_head(g_fused_w).float()

            c_alpha = self.curve_alpha.float()
            d_alpha = self.denoise_alpha.float()
            m_alpha = self.ccm_alpha.float()

            x_f = x_in.float().clamp(0.0, 1.0)
            hw = x_f.shape[-2:]
            bs, ch = x_f.shape[0], self.in_channels

            # Step 1: Darkness- & Edge-Aware High-Frequency Denoise / Sharpen (pre-curve)
            hf_logit, res_rgb_low = raw_dn.chunk(2, dim=1)
            hf_gain_low = 1.0 + 0.5 * torch.tanh(0.5 * d_alpha * hf_logit)
            hf_gain = F.interpolate(hf_gain_low, size=hw, mode="bilinear", align_corners=False)
            x_base = F.avg_pool2d(x_f, kernel_size=3, stride=1, padding=1, count_include_pad=False)
            x_f = (x_base + hf_gain * (x_f - x_base)).clamp(0.0, 1.0)

            # Step 2: Scene-Aware 4-Step Retinex / Zero-DCE Local Tone Curve (gentle 0.5x edge-preserving damping)
            alphas_low = 0.85 * torch.tanh(0.5 * c_alpha * raw_curve)
            alphas = F.interpolate(alphas_low, size=hw, mode="bilinear", align_corners=False)
            a1, a2, a3, a4 = alphas.chunk(4, dim=1)
            x_f = x_f + a1 * x_f * (1.0 - x_f)
            x_f = x_f + a2 * x_f * (1.0 - x_f)
            x_f = x_f + a3 * x_f * (1.0 - x_f)
            x_f = x_f + a4 * x_f * (1.0 - x_f)

            # Step 3: Global Residual 3x3 Color Alignment (CCM) + Local Detail Refinement
            ccm_mat = 0.20 * torch.tanh(0.5 * m_alpha * raw_ccm_all[:, : ch * ch]).view(bs, ch, ch)
            ccm_bias = 0.10 * torch.tanh(0.5 * m_alpha * raw_ccm_all[:, ch * ch :]).view(bs, ch, 1, 1)
            res_rgb = F.interpolate(
                0.15 * torch.tanh(0.5 * d_alpha * res_rgb_low),
                size=hw,
                mode="bilinear",
                align_corners=False,
            )
            x_f = (x_f + torch.einsum("bij,bjhw->bihw", ccm_mat, x_f) + ccm_bias + res_rgb).clamp(0.0, 1.0)

        return x_f.to(dtype=x_in.dtype)


class ParallelPhysicsPriorAdapter(nn.Module):
    """
    Dual-Stage Parallel Physics-Prior Side-Adapter for YOLOv11:
      - M1 (`use_illum`): Retinex illumination & reflectance prior
      - M2 (`use_edge`): Fast 2D Haar wavelet noise-gated edge prior
      - Pre-Backbone (`use_input_enhance`): Multi-Scale Retinex Tone-Curve + High-Freq Denoise +
        Residual 3x3 CCM Frontend conditioned on fused M1+M2 features (`s2` at H/4)
      - M3 (`use_bg_gate`): Soft-residual semantic FG/BG gate at P3/P4/P5
      - M4 (`use_boundary`): Decoupled axial boundary box injector at Detect.cv2
    """

    def __init__(
        self,
        backbone_channels: Tuple[int, int, int] = (256, 256, 512),
        neck_channels: Tuple[int, int, int] = (128, 256, 512),
        in_channels: int = 3,
        side_base: int = 32,
        use_input_enhance: bool = True,
        use_illum: bool = True,
        use_edge: bool = True,
        use_bg_gate: bool = True,
        use_boundary: bool = True,
        use_p2_lateral: bool = True,
        p2_channels: Optional[int] = None,
        alpha_init: float = 0.01,
    ):
        super().__init__()
        self.backbone_channels = tuple(int(c) for c in backbone_channels)
        self.neck_channels = tuple(int(c) for c in neck_channels)
        self.in_channels = int(in_channels)
        self.side_base = int(side_base)
        self.use_input_enhance = bool(use_input_enhance)
        self.use_illum = bool(use_illum)
        self.use_edge = bool(use_edge)
        self.use_bg_gate = bool(use_bg_gate)
        self.use_boundary = bool(use_boundary)
        self.use_p2_lateral = bool(use_p2_lateral) and (p2_channels is not None)
        self.p2_channels = int(p2_channels) if p2_channels is not None else None
        self.alpha_init = float(alpha_init)

        s2 = max(16, (side_base // 8) * 8)
        s3 = max(32, ((int(side_base * 1.5) + 7) // 8) * 8)
        s4 = max(48, ((side_base * 2 + 7) // 8) * 8)
        s5 = max(64, ((side_base * 3 + 7) // 8) * 8)
        self.side_channels = (s3, s4, s5)

        self.illum_prior = RetinexIlluminationPrior(in_channels, s2) if self.use_illum else None
        self.edge_prior = HaarNoiseGatedEdge(in_channels, s2) if self.use_edge else None
        if self.use_illum and self.use_edge:
            self.p2_fuse = nn.Sequential(
                nn.Conv2d(s2 * 2, s2, kernel_size=1, bias=False),
                nn.GroupNorm(_gn_groups(s2), s2),
                nn.SiLU(inplace=True),
            )
            self.fallback_stem = None
        elif self.use_illum or self.use_edge:
            self.p2_fuse = None
            self.fallback_stem = None
        else:
            self.p2_fuse = None
            self.fallback_stem = nn.Sequential(
                nn.Conv2d(in_channels, s2, kernel_size=3, stride=2, padding=1, bias=False),
                nn.GroupNorm(_gn_groups(s2), s2),
                nn.SiLU(inplace=True),
                _DWConvGN(s2, s2, k=3, s=2),
            )

        if self.use_input_enhance:
            self.input_frontend: Optional[PreBackboneLowLightFrontend] = PreBackboneLowLightFrontend(
                feat_ch=s2,
                in_channels=in_channels,
                alpha_init=self.alpha_init,
            )
        else:
            self.input_frontend = None

        self.side_p3 = _SideEncoderStage(s2, s3, num_blocks=2)
        self.side_p4 = _SideEncoderStage(s3, s4, num_blocks=2)
        self.side_p5 = _SideEncoderStage(s4, s5, num_blocks=2)

        # Use Side-Encoder global s5 context so every frozen backbone block
        # (L2 P2 -> L4 P3 -> L6 P4 -> L8 pre-SPPF/C2PSA -> L10 P5) is recalibrated IN-PLACE!
        sem_ch = self.side_channels[2]
        if self.p2_channels is not None:
            if self.use_bg_gate:
                self.p2_backbone_injector: Optional[nn.Module] = SemanticBGSuppressionGate(
                    self.p2_channels, s2, sem_ch, gate_dim=32, alpha_init=self.alpha_init
                )
            else:
                self.p2_backbone_injector = ZeroControlInjector(
                    s2, self.p2_channels, alpha_init=self.alpha_init
                )
        else:
            self.p2_backbone_injector = None

        if self.use_bg_gate:
            self.pre_p5_injector: Optional[nn.Module] = SemanticBGSuppressionGate(
                self.backbone_channels[2], s5, sem_ch, gate_dim=32, alpha_init=self.alpha_init
            )
            self.injectors = nn.ModuleList(
                SemanticBGSuppressionGate(b_ch, s_ch, sem_ch, gate_dim=32, alpha_init=self.alpha_init)
                for b_ch, s_ch in zip(self.backbone_channels, self.side_channels)
            )
        else:
            self.pre_p5_injector = ZeroControlInjector(
                s5, self.backbone_channels[2], alpha_init=self.alpha_init
            )
            self.injectors = nn.ModuleList(
                ZeroControlInjector(s_ch, b_ch, alpha_init=self.alpha_init)
                for b_ch, s_ch in zip(self.backbone_channels, self.side_channels)
            )

        if self.use_boundary:
            self.boundary_injectors: Optional[nn.ModuleList] = nn.ModuleList(
                AxialBoundaryBoxInjector(n_ch, s_ch, bnd_dim=32, strip_kernel=7, alpha_init=self.alpha_init)
                for n_ch, s_ch in zip(self.neck_channels, self.side_channels)
            )
        else:
            self.boundary_injectors = None

        if self.use_p2_lateral and self.p2_channels is not None:
            self.p2_lateral: Optional[P2ToN3LateralInjector] = P2ToN3LateralInjector(
                p2_ch=self.p2_channels,
                s2_ch=s2,
                n3_ch=self.neck_channels[0],
                mid_ch=max(32, min(64, s2)),
                gate_dim=32,
                alpha_init=self.alpha_init,
            )
        else:
            self.p2_lateral = None

    def get_config(self) -> Dict[str, Any]:
        return {
            "use_physics_prior": True,
            "use_input_enhance": self.use_input_enhance,
            "use_illum": self.use_illum,
            "use_edge": self.use_edge,
            "use_bg_gate": self.use_bg_gate,
            "use_boundary": self.use_boundary,
            "use_p2_lateral": self.use_p2_lateral,
            "side_base": self.side_base,
            "alpha_init": self.alpha_init,
        }

    def reset_zero_convs(self) -> None:
        if self.input_frontend is not None:
            self.input_frontend.reset_zero_convs()
        if self.p2_backbone_injector is not None:
            self.p2_backbone_injector.reset_zero_convs()
        if self.pre_p5_injector is not None:
            self.pre_p5_injector.reset_zero_convs()
        for inj in self.injectors:
            inj.reset_zero_convs()
        if self.boundary_injectors is not None:
            for binj in self.boundary_injectors:
                binj.reset_zero_convs()
        if self.p2_lateral is not None:
            self.p2_lateral.reset_zero_convs()

    def _extract_s2(self, x_in: torch.Tensor) -> torch.Tensor:
        if self.illum_prior is not None:
            illum_p2, reflectance, dark_map = self.illum_prior(x_in)
        else:
            illum_p2 = None
            x_half = F.avg_pool2d(x_in.float().clamp(0.0, 1.0), kernel_size=2, stride=2)
            reflectance = x_half
            dark_map = (1.0 - x_half.amax(dim=1, keepdim=True)).clamp(0.0, 1.0)

        edge_p2 = self.edge_prior(reflectance, dark_map) if self.edge_prior is not None else None
        if illum_p2 is not None and edge_p2 is not None:
            return self.p2_fuse(torch.cat((illum_p2, edge_p2), dim=1))
        if illum_p2 is not None:
            return illum_p2
        if edge_p2 is not None:
            return edge_p2
        return self.fallback_stem(x_in.to(dtype=self.fallback_stem[0].weight.dtype))

    def _apply_input_curve(self, x_in: torch.Tensor, s2: torch.Tensor) -> torch.Tensor:
        if self.input_frontend is None:
            return x_in
        return self.input_frontend(x_in, s2)

    def enhance_input(self, x_in: torch.Tensor) -> torch.Tensor:
        """Return pre-backbone Retinex-curve enhanced RGB input (for visualization / inspection)."""
        s2 = self._extract_s2(x_in)
        return self._apply_input_curve(x_in, s2)

    def enhance_and_extract(
        self, x_in: torch.Tensor, return_s2: bool = False
    ):
        """
        Single-pass M1+M2 extraction before Backbone:
          1. Applies Pre-Backbone Low-Light Frontend to `x_in` for Backbone input.
          2. Builds the `(s3, s4, s5)` side-pyramid reused at P3/P4/P5 (zero duplicate M1/M2 work).
          3. Optionally returns `s2` (160x160) for P2->N3 high-resolution lateral fusion.
        """
        s2 = self._extract_s2(x_in)
        x_enh = self._apply_input_curve(x_in, s2)
        s3 = self.side_p3(s2)
        s4 = self.side_p4(s3)
        s5 = self.side_p5(s4)
        if return_s2:
            return x_enh, (s3, s4, s5), s2
        return x_enh, (s3, s4, s5)

    def inject_p2_to_n3(
        self, n3_feat: torch.Tensor, p2_feat: torch.Tensor, s2_feat: torch.Tensor
    ) -> torch.Tensor:
        if self.p2_lateral is None:
            return n3_feat
        return self.p2_lateral(n3_feat, p2_feat, s2_feat)

    def _extract_side_pyramid(self, x_in: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        s2 = self._extract_s2(x_in)
        s3 = self.side_p3(s2)
        s4 = self.side_p4(s3)
        s5 = self.side_p5(s4)
        return s3, s4, s5

    def inject_p2_backbone(
        self, p2_feat: torch.Tensor, s2_feat: torch.Tensor, s5_feat: torch.Tensor
    ) -> torch.Tensor:
        """Interleaved in-backbone P2 adaptation before frozen Stage-2 (P3) executes."""
        if self.p2_backbone_injector is None:
            return p2_feat
        p2_out, _ = self.p2_backbone_injector(p2_feat, s2_feat, s5_feat)
        return p2_out

    def inject_pre_p5_backbone(
        self, l8_feat: torch.Tensor, s5_feat: torch.Tensor
    ) -> torch.Tensor:
        """Interleaved in-backbone adaptation at Layer 8 right before frozen SPPF & C2PSA."""
        if self.pre_p5_injector is None:
            return l8_feat
        l8_out, _ = self.pre_p5_injector(l8_feat, s5_feat, s5_feat)
        return l8_out

    def inject_backbone_stage(
        self,
        stage_idx: int,
        backbone_feat: torch.Tensor,
        side_feat: torch.Tensor,
        s5_feat: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Interleaved in-backbone adaptation at P3 (idx=0), P4 (idx=1), or P5 (idx=2)."""
        return self.injectors[stage_idx](backbone_feat, side_feat, s5_feat)

    def inject_backbone(
        self,
        x_in: torch.Tensor,
        p3: torch.Tensor,
        p4: torch.Tensor,
        p5: torch.Tensor,
        side_pyramid: Optional[Tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = None,
    ) -> Tuple[Tuple[torch.Tensor, torch.Tensor, torch.Tensor], List[torch.Tensor]]:
        s3, s4, s5 = side_pyramid if side_pyramid is not None else self._extract_side_pyramid(x_in)
        p_outs: List[torch.Tensor] = []
        side_cleans: List[torch.Tensor] = []
        for b_feat, s_feat, inj in zip((p3, p4, p5), (s3, s4, s5), self.injectors):
            p_out, s_clean = inj(b_feat, s_feat, s5)
            p_outs.append(p_out)
            side_cleans.append(s_clean)
        return (p_outs[0], p_outs[1], p_outs[2]), side_cleans

    def inject_box_boundary(
        self, neck_feats: List[torch.Tensor], side_cleans: List[torch.Tensor]
    ) -> Optional[List[torch.Tensor]]:
        if self.boundary_injectors is None:
            return None
        return [binj(n_f, s_c) for n_f, s_c, binj in zip(neck_feats, side_cleans, self.boundary_injectors)]
