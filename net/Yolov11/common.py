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
# Parallel Physics-Prior Side-Adapter Modules (ControlNet-Style Low-Light Enhancement for YOLOv11)
# ==================================================================================================

def _gn_groups(channels: int) -> int:
    """Return the largest valid GroupNorm group count dividing `channels`."""
    for g in (8, 4, 2, 1):
        if channels % g == 0:
            return g
    return 1


class _DWConvGN(nn.Module):
    """Lightweight depthwise-separable block with GroupNorm + SiLU (batch-size & DDP-safe)."""

    is_new_module: bool = True

    def __init__(self, c1: int, c2: int, k: int = 3, s: int = 1):
        super().__init__()
        self.dw = nn.Conv2d(c1, c1, kernel_size=k, stride=s, padding=k // 2, groups=c1, bias=False)
        self.pw = nn.Conv2d(c1, c2, kernel_size=1, stride=1, padding=0, bias=False)
        self.norm = nn.GroupNorm(_gn_groups(c2), c2)
        self.act = nn.SiLU(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.act(self.norm(self.pw(self.dw(x))))


def _make_zero_conv(c1: int, c2: int, k: int = 1) -> nn.Conv2d:
    """Create a ControlNet-style zero-initialized Conv2d ensuring exact identity at epoch 0."""
    conv = nn.Conv2d(c1, c2, kernel_size=k, stride=1, padding=k // 2, bias=True)
    nn.init.zeros_(conv.weight)
    nn.init.zeros_(conv.bias)
    return conv


def _drop_path(x: torch.Tensor, drop_prob: float, training: bool) -> torch.Tensor:
    """Per-sample stochastic depth (DropPath) on residual side-adapter injections (train-only, 0 inference cost)."""
    if drop_prob <= 0.0 or not training:
        return x
    keep_prob = 1.0 - drop_prob
    shape = (x.shape[0],) + (1,) * (x.ndim - 1)
    rand = x.new_empty(shape).bernoulli_(keep_prob)
    return x * rand.div_(keep_prob)


class RetinexIlluminationPrior(nn.Module):
    """
    Physics-driven Multi-Scale Retinex Illumination Prior (Module 1: Illumination / Ánh sáng).

    Decomposes the raw low-light RGB input in FP32 at half resolution (`H/2 x W/2`) into:
      - Smooth fine/coarse local illumination maps `L_fine`, `L_coarse` via Max-RGB + AvgPool.
      - Illumination-invariant Multi-Scale Retinex Reflectance:
            R = 0.5 * (asinh(log(I + eps) - log(L_fine + eps))
                     + asinh(log(I + eps) - log(L_coarse + eps)))
        preserving relative contrast in pitch-black regions without Min-Max glare collapse.
      - Darkness / ISO-noise risk map `D = 1 - L_fine` (fed into Wavelet edge soft-thresholding).
      - Local illumination ratio `L_ratio = asinh(log(L_fine + eps) - log(L_coarse + eps))`
        distinguishing glare highlights from deep shadow troughs.

    Encodes `[R, L_fine, L_ratio]` to P2/4 (`H/4 x W/4`) with GroupNorm + SiLU.
    """

    is_new_module: bool = True

    def __init__(self, in_channels: int = 3, out_channels: int = 32, eps: float = 1e-2):
        super().__init__()
        self.in_channels = int(in_channels)
        self.out_channels = int(out_channels)
        self.eps = float(eps)

        self.stem = nn.Sequential(
            nn.Conv2d(in_channels + 2, out_channels, kernel_size=3, stride=2, padding=1, bias=False),
            nn.GroupNorm(_gn_groups(out_channels), out_channels),
            nn.SiLU(inplace=True),
            _DWConvGN(out_channels, out_channels, k=3, s=1),
        )

    def decompose(
        self, x: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Compute half-res `(illum_cue, reflectance, dark_map, l_fine)` in FP32."""
        x_f = x.float().clamp(0.0, 1.0)
        x_half = F.avg_pool2d(x_f, kernel_size=2, stride=2)
        v = x_half.amax(dim=1, keepdim=True).clamp(0.0, 1.0)

        l_fine = F.avg_pool2d(v, kernel_size=7, stride=1, padding=3, count_include_pad=False)
        l_coarse = F.avg_pool2d(v, kernel_size=15, stride=1, padding=7, count_include_pad=False)

        log_x = torch.log(x_half + self.eps)
        log_lf = torch.log(l_fine + self.eps)
        log_lc = torch.log(l_coarse + self.eps)

        r_fine = torch.asinh(log_x - log_lf)
        r_coarse = torch.asinh(log_x - log_lc)
        reflectance = 0.5 * (r_fine + r_coarse)

        dark_map = (1.0 - l_fine).clamp(0.0, 1.0)
        glare_ratio = torch.asinh(log_lf - log_lc)
        illum_cue = torch.cat((reflectance, l_fine, glare_ratio), dim=1)
        return illum_cue, reflectance, dark_map, l_fine

    def forward(
        self, x: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        illum_cue, reflectance, dark_map, _ = self.decompose(x)
        feat_p2 = self.stem(illum_cue.to(dtype=self.stem[0].weight.dtype))
        return feat_p2, reflectance, dark_map


class HaarNoiseGatedEdge(nn.Module):
    """
    Noise-Adaptive 2D Haar Wavelet Edge Extractor (Module 2: Edge / Cạnh).

    Applies lossless 2D Haar DWT (`H/2 -> H/4`) to illumination-invariant reflectance (or raw half-res
    image if illumination prior is disabled), separating low-frequency structure (`LL`) from
    directional high-frequency bands (`LH`, `HL`, `HH`).

    To prevent ISO/shot noise amplification in pitch-dark scenes, predicts a spatially-varying
    non-negative wavelet shrinkage threshold `tau(dark_map)` and applies differentiable soft-
    thresholding:
        H_tilde = (H / (|H| + eps)) * ReLU(|H| - tau(dark_map))
    """

    is_new_module: bool = True

    def __init__(self, in_channels: int = 3, out_channels: int = 32):
        super().__init__()
        self.in_channels = int(in_channels)
        self.out_channels = int(out_channels)
        high_ch = in_channels * 3

        # Predicts per-subband noise shrinkage threshold conditioned on local darkness
        self.thresh_net = nn.Conv2d(1, high_ch, kernel_size=1, bias=True)
        nn.init.constant_(self.thresh_net.weight, 0.15)
        nn.init.constant_(self.thresh_net.bias, -2.5)

        # Input to encoder: LL (C) + denoised [LH, HL, HH] (3*C) + directional energy (3)
        fused_in = in_channels + high_ch + 3
        self.encoder = nn.Sequential(
            nn.Conv2d(fused_in, out_channels, kernel_size=1, bias=False),
            nn.GroupNorm(_gn_groups(out_channels), out_channels),
            nn.SiLU(inplace=True),
            _DWConvGN(out_channels, out_channels, k=3, s=1),
        )

    def forward(
        self, signal_half: torch.Tensor, dark_map_half: torch.Tensor
    ) -> torch.Tensor:
        sig = signal_half.float()
        h, w = sig.shape[-2], sig.shape[-1]
        h2, w2 = (h // 2) * 2, (w // 2) * 2
        if h2 != h or w2 != w:
            sig = sig[..., :h2, :w2]
            dark_map_half = dark_map_half[..., :h2, :w2]

        x00 = sig[..., 0::2, 0::2]
        x01 = sig[..., 0::2, 1::2]
        x10 = sig[..., 1::2, 0::2]
        x11 = sig[..., 1::2, 1::2]

        ll = 0.5 * (x00 + x01 + x10 + x11)
        lh = 0.5 * (x00 - x01 + x10 - x11)
        hl = 0.5 * (x00 + x01 - x10 - x11)
        hh = 0.5 * (x00 - x01 - x10 + x11)
        high = torch.cat((lh, hl, hh), dim=1)

        dark_p2 = F.avg_pool2d(dark_map_half.float(), kernel_size=2, stride=2)
        tau = F.softplus(self.thresh_net(dark_p2.to(dtype=self.thresh_net.weight.dtype)).float()) * 0.25

        abs_h = high.abs()
        high_denoised = (high / (abs_h + 1e-6)) * F.relu(abs_h - tau)

        lh_d, hl_d, hh_d = high_denoised.chunk(3, dim=1)
        dir_energy = torch.cat(
            (
                torch.asinh(lh_d.abs().mean(dim=1, keepdim=True)),
                torch.asinh(hl_d.abs().mean(dim=1, keepdim=True)),
                torch.asinh(hh_d.abs().mean(dim=1, keepdim=True)),
            ),
            dim=1,
        )
        edge_in = torch.cat((ll, high_denoised, dir_energy), dim=1)
        return self.encoder(edge_in.to(dtype=self.encoder[0].weight.dtype))


class ZeroControlInjector(nn.Module):
    """Minimal zero-initialized ControlNet residual injector used when BG gate is ablated off."""

    is_new_module: bool = True

    def __init__(self, side_ch: int, backbone_ch: int):
        super().__init__()
        self.zero_shift = _make_zero_conv(side_ch, backbone_ch, k=1)

    def reset_zero_convs(self) -> None:
        nn.init.zeros_(self.zero_shift.weight)
        nn.init.zeros_(self.zero_shift.bias)

    def forward(
        self,
        backbone_feat: torch.Tensor,
        side_feat: torch.Tensor,
        sem_feat: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor]]:
        if side_feat.shape[-2:] != backbone_feat.shape[-2:]:
            side_feat = F.interpolate(
                side_feat, size=backbone_feat.shape[-2:], mode="bilinear", align_corners=False
            )
        p_out = backbone_feat + self.zero_shift(side_feat.to(dtype=backbone_feat.dtype))
        return p_out, side_feat, None


class SemanticBGSuppressionGate(nn.Module):
    """
    Top-Down Semantic Foreground/Background Suppression Gate + ControlNet Zero-Init FiLM Injector
    (Module 3: Background Suppression / Nén nền tối).

    Uses high-level semantic features from pretrained COCO `P5/C2PSA` combined with local backbone
    and parallel physics-prior features to predict a dense foreground probability map `M_fg`.
      - Suppresses dark background noise in side-branch features: `S_clean = S * M_fg`.
      - Injects cleaned physics cues into Backbone->Neck features via zero-initialized FiLM +
        residual shift:
            P' = P * (1 + tanh(ZeroConv_scale([S_clean, M_fg]))) + ZeroConv_shift(S_clean)
        guaranteeing exact mathematical identity (`P' == P`) with pretrained COCO weights at epoch 0.
      - Exposes `fg_logit` for train-only auxiliary FG/BG supervision (zero overhead at inference).
    """

    is_new_module: bool = True

    def __init__(
        self,
        backbone_ch: int,
        side_ch: int,
        sem_ch: int,
        gate_dim: int = 32,
        dropout: float = 0.0,
        drop_path: float = 0.0,
    ):
        super().__init__()
        self.proj_b = nn.Conv2d(backbone_ch, gate_dim, kernel_size=1, bias=False)
        self.proj_s = nn.Conv2d(side_ch, gate_dim, kernel_size=1, bias=False)
        self.proj_sem = nn.Conv2d(sem_ch, gate_dim, kernel_size=1, bias=False)
        self.fuse = _DWConvGN(gate_dim, gate_dim, k=3, s=1)
        self.fg_head = nn.Conv2d(gate_dim, 1, kernel_size=1, bias=True)
        # Initialize slightly negative so initial fg_prob starts near ~0.35 (balanced FG/BG prior)
        nn.init.constant_(self.fg_head.bias, -0.5)

        self.feat_drop = nn.Dropout2d(p=float(dropout)) if float(dropout) > 0.0 else nn.Identity()
        self.drop_path = float(drop_path)
        self.zero_scale = _make_zero_conv(side_ch + 1, backbone_ch, k=1)
        self.zero_shift = _make_zero_conv(side_ch, backbone_ch, k=1)

    def reset_zero_convs(self) -> None:
        nn.init.zeros_(self.zero_scale.weight)
        nn.init.zeros_(self.zero_scale.bias)
        nn.init.zeros_(self.zero_shift.weight)
        nn.init.zeros_(self.zero_shift.bias)

    def forward(
        self,
        backbone_feat: torch.Tensor,
        side_feat: torch.Tensor,
        sem_feat: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        target_hw = backbone_feat.shape[-2:]
        if side_feat.shape[-2:] != target_hw:
            side_feat = F.interpolate(
                side_feat, size=target_hw, mode="bilinear", align_corners=False
            )
        if sem_feat.shape[-2:] != target_hw:
            sem_up = F.interpolate(
                sem_feat, size=target_hw, mode="bilinear", align_corners=False
            )
        else:
            sem_up = sem_feat

        h = self.fuse(self.proj_b(backbone_feat) + self.proj_s(side_feat) + self.proj_sem(sem_up))
        fg_logit = self.fg_head(h)
        fg_mask = torch.sigmoid(fg_logit.float()).to(dtype=backbone_feat.dtype)

        side_clean = side_feat.to(dtype=backbone_feat.dtype) * fg_mask
        side_reg = self.feat_drop(side_clean)
        scale_in = torch.cat((side_reg, fg_mask), dim=1)
        gamma_mod = torch.tanh(self.zero_scale(scale_in))
        beta_mod = self.zero_shift(side_reg)

        delta_p = backbone_feat * gamma_mod + beta_mod
        p_out = backbone_feat + _drop_path(delta_p, self.drop_path, self.training)
        return p_out, side_clean, fg_logit


class AxialBoundaryBoxInjector(nn.Module):
    """
    Decoupled Directional Axial Boundary Injector for Box Regression Head (`Detect.cv2`)
    (Module 4: Boundary Refinement / Thông tin Biên).

    Combines BG-suppressed physics edge features with Neck features through parallel horizontal
    (`1x7`), vertical (`7x1`), and local corner (`3x3`) depthwise strip convolutions aligned with
    axis-aligned bounding box edges, predicts a dense boundary map logit `bnd_logit` (for train-only
    boundary-ring supervision), and injects a zero-initialized residual strictly into `Detect.cv2`
    so classification features (`Detect.cv3`) remain unperturbed.
    """

    is_new_module: bool = True

    def __init__(
        self,
        neck_ch: int,
        side_ch: int,
        bnd_dim: int = 32,
        strip_kernel: int = 7,
        dropout: float = 0.0,
        drop_path: float = 0.0,
    ):
        super().__init__()
        pad = strip_kernel // 2
        self.proj_n = nn.Conv2d(neck_ch, bnd_dim, kernel_size=1, bias=False)
        self.proj_s = nn.Conv2d(side_ch, bnd_dim, kernel_size=1, bias=False)
        self.in_norm = nn.GroupNorm(_gn_groups(bnd_dim), bnd_dim)
        self.in_act = nn.SiLU(inplace=True)

        self.dw_horiz = nn.Conv2d(
            bnd_dim, bnd_dim, kernel_size=(1, strip_kernel), padding=(0, pad), groups=bnd_dim, bias=False
        )
        self.dw_vert = nn.Conv2d(
            bnd_dim, bnd_dim, kernel_size=(strip_kernel, 1), padding=(pad, 0), groups=bnd_dim, bias=False
        )
        self.dw_local = nn.Conv2d(
            bnd_dim, bnd_dim, kernel_size=3, padding=1, groups=bnd_dim, bias=False
        )
        self.mix_pw = nn.Conv2d(bnd_dim, bnd_dim, kernel_size=1, bias=False)
        self.mix_norm = nn.GroupNorm(_gn_groups(bnd_dim), bnd_dim)
        self.mix_act = nn.SiLU(inplace=True)

        self.bnd_head = nn.Conv2d(bnd_dim, 1, kernel_size=1, bias=True)
        nn.init.constant_(self.bnd_head.bias, -1.5)

        self.feat_drop = nn.Dropout2d(p=float(dropout)) if float(dropout) > 0.0 else nn.Identity()
        self.drop_path = float(drop_path)
        self.zero_out = _make_zero_conv(bnd_dim, neck_ch, k=1)

    def reset_zero_convs(self) -> None:
        nn.init.zeros_(self.zero_out.weight)
        nn.init.zeros_(self.zero_out.bias)

    def forward(
        self, neck_feat: torch.Tensor, side_clean: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        if side_clean.shape[-2:] != neck_feat.shape[-2:]:
            side_clean = F.interpolate(
                side_clean, size=neck_feat.shape[-2:], mode="bilinear", align_corners=False
            )
        h = self.in_act(self.in_norm(self.proj_n(neck_feat) + self.proj_s(side_clean.to(dtype=neck_feat.dtype))))
        h_axial = self.mix_act(
            self.mix_norm(self.mix_pw(self.dw_horiz(h) + self.dw_vert(h) + self.dw_local(h)))
        )
        bnd_logit = self.bnd_head(h_axial)
        bnd_prob = torch.sigmoid(bnd_logit.float()).to(dtype=neck_feat.dtype)
        delta_box = self.zero_out(self.feat_drop(h_axial) * (1.0 + bnd_prob))
        box_feat = neck_feat + _drop_path(delta_box, self.drop_path, self.training)
        return box_feat, bnd_logit


class ParallelPhysicsPriorAdapter(nn.Module):
    """
    ControlNet-style Parallel Physics-Prior Side-Adapter for Low-Light YOLOv11.

    Runs a compact physics-informed side pyramid in parallel with the untouched pretrained COCO
    YOLOv11 backbone (preserving 100% of COCO backbone/neck/head weights and exact identity at
    initialization via Zero-Convs), integrating 4 complementary low-light priors:
      1. Illumination (`use_illum`): Multi-Scale Retinex decomposition (`RetinexIlluminationPrior`).
      2. Edge (`use_edge`): Darkness-adaptive 2D Haar wavelet shrinkage (`HaarNoiseGatedEdge`).
      3. Background Suppression (`use_bg_gate`): Top-down semantic FG gate (`SemanticBGSuppressionGate`).
      4. Boundary (`use_boundary`): Decoupled axial boundary box injector (`AxialBoundaryBoxInjector`).

    Each prior can be independently toggled for clean ablation studies without leaving unused
    parameters under DDP (`find_unused_parameters=False`).
    """

    is_new_module: bool = True

    def __init__(
        self,
        backbone_channels: Tuple[int, int, int] = (256, 256, 512),
        neck_channels: Tuple[int, int, int] = (128, 256, 512),
        in_channels: int = 3,
        side_base: int = 32,
        use_illum: bool = True,
        use_edge: bool = True,
        use_bg_gate: bool = True,
        use_boundary: bool = True,
        prior_dropout: float = 0.15,
        prior_droppath: float = 0.10,
    ):
        super().__init__()
        self.backbone_channels = tuple(int(c) for c in backbone_channels)
        self.neck_channels = tuple(int(c) for c in neck_channels)
        self.in_channels = int(in_channels)
        self.side_base = int(side_base)
        self.use_illum = bool(use_illum)
        self.use_edge = bool(use_edge)
        self.use_bg_gate = bool(use_bg_gate)
        self.use_boundary = bool(use_boundary)
        self.prior_dropout = float(prior_dropout)
        self.prior_droppath = float(prior_droppath)

        s2 = max(16, (side_base // 8) * 8)
        s3 = max(32, ((int(side_base * 1.5) + 7) // 8) * 8)
        s4 = max(48, ((side_base * 2 + 7) // 8) * 8)
        s5 = max(64, ((side_base * 3 + 7) // 8) * 8)
        self.side_channels = (s3, s4, s5)

        # 1. Illumination Prior & 2. Noise-Gated Haar Edge Prior at P2/4
        self.illum_prior: Optional[RetinexIlluminationPrior] = (
            RetinexIlluminationPrior(in_channels=in_channels, out_channels=s2)
            if self.use_illum
            else None
        )
        self.edge_prior: Optional[HaarNoiseGatedEdge] = (
            HaarNoiseGatedEdge(in_channels=in_channels, out_channels=s2)
            if self.use_edge
            else None
        )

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
            # Minimal stem if both illum & edge are ablated off while bg_gate/boundary are active
            self.p2_fuse = None
            self.fallback_stem = nn.Sequential(
                nn.Conv2d(in_channels, s2, kernel_size=3, stride=2, padding=1, bias=False),
                nn.GroupNorm(_gn_groups(s2), s2),
                nn.SiLU(inplace=True),
                _DWConvGN(s2, s2, k=3, s=2),
            )

        # Lightweight parallel side pyramid: P2/4 -> S3/8 -> S4/16 -> S5/32
        self.side_p3 = _DWConvGN(s2, s3, k=3, s=2)
        self.side_p4 = _DWConvGN(s3, s4, k=3, s=2)
        self.side_p5 = _DWConvGN(s4, s5, k=3, s=2)

        # 3. Top-Down Semantic BG Suppression & ControlNet Injectors (P3, P4, P5 -> Neck)
        sem_ch = self.backbone_channels[2]  # P5 (after SPPF + C2PSA)
        gate_dims = (32, 32, 32)
        if self.use_bg_gate:
            self.injectors = nn.ModuleList(
                SemanticBGSuppressionGate(
                    backbone_ch=b_ch,
                    side_ch=s_ch,
                    sem_ch=sem_ch,
                    gate_dim=g_ch,
                    dropout=self.prior_dropout,
                    drop_path=self.prior_droppath,
                )
                for b_ch, s_ch, g_ch in zip(self.backbone_channels, self.side_channels, gate_dims)
            )
        else:
            self.injectors = nn.ModuleList(
                ZeroControlInjector(side_ch=s_ch, backbone_ch=b_ch)
                for b_ch, s_ch in zip(self.backbone_channels, self.side_channels)
            )

        # 4. Decoupled Axial Boundary Injectors strictly for Box Regression (N3, N4, N5 -> Detect.cv2)
        bnd_dims = (32, 48, 48)
        if self.use_boundary:
            self.boundary_injectors: Optional[nn.ModuleList] = nn.ModuleList(
                AxialBoundaryBoxInjector(
                    neck_ch=n_ch,
                    side_ch=s_ch,
                    bnd_dim=bd,
                    strip_kernel=7,
                    dropout=self.prior_dropout,
                    drop_path=self.prior_droppath,
                )
                for n_ch, s_ch, bd in zip(self.neck_channels, self.side_channels, bnd_dims)
            )
        else:
            self.boundary_injectors = None

    def get_config(self) -> Dict[str, Any]:
        """Return serializable adapter config for checkpoint metadata & auto-reconstruction in eval.py."""
        return {
            "use_physics_prior": True,
            "use_illum": self.use_illum,
            "use_edge": self.use_edge,
            "use_bg_gate": self.use_bg_gate,
            "use_boundary": self.use_boundary,
            "side_base": self.side_base,
            "prior_dropout": self.prior_dropout,
            "prior_droppath": self.prior_droppath,
        }

    def reset_zero_convs(self) -> None:
        """Re-zero all ControlNet injection convs to guarantee exact identity initialization."""
        for inj in self.injectors:
            inj.reset_zero_convs()
        if self.boundary_injectors is not None:
            for binj in self.boundary_injectors:
                binj.reset_zero_convs()

    def _extract_side_pyramid(
        self, x_in: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        if self.illum_prior is not None:
            illum_p2, reflectance, dark_map = self.illum_prior(x_in)
        else:
            illum_p2 = None
            x_half = F.avg_pool2d(x_in.float().clamp(0.0, 1.0), kernel_size=2, stride=2)
            reflectance = x_half
            dark_map = (1.0 - x_half.amax(dim=1, keepdim=True)).clamp(0.0, 1.0)

        if self.edge_prior is not None:
            edge_p2 = self.edge_prior(reflectance, dark_map)
        else:
            edge_p2 = None

        if illum_p2 is not None and edge_p2 is not None:
            s2 = self.p2_fuse(torch.cat((illum_p2, edge_p2), dim=1))
        elif illum_p2 is not None:
            s2 = illum_p2
        elif edge_p2 is not None:
            s2 = edge_p2
        else:
            s2 = self.fallback_stem(x_in.to(dtype=self.fallback_stem[0].weight.dtype))

        s3 = self.side_p3(s2)
        s4 = self.side_p4(s3)
        s5 = self.side_p5(s4)
        return s3, s4, s5

    def inject_backbone(
        self,
        x_in: torch.Tensor,
        p3: torch.Tensor,
        p4: torch.Tensor,
        p5: torch.Tensor,
    ) -> Tuple[
        Tuple[torch.Tensor, torch.Tensor, torch.Tensor],
        List[torch.Tensor],
        List[torch.Tensor],
    ]:
        """
        Compute parallel physics-prior pyramid from `x_in` and inject BG-suppressed cues into
        `(p3, p4, p5)` prior to Neck fusion.
        """
        s3, s4, s5 = self._extract_side_pyramid(x_in)
        p_outs: List[torch.Tensor] = []
        side_cleans: List[torch.Tensor] = []
        fg_logits: List[torch.Tensor] = []

        # P5 (after SPPF + C2PSA) acts as the global semantic prior for BG suppression
        for b_feat, s_feat, injector in zip((p3, p4, p5), (s3, s4, s5), self.injectors):
            p_out, s_clean, fg_logit = injector(b_feat, s_feat, p5)
            p_outs.append(p_out)
            side_cleans.append(s_clean)
            if fg_logit is not None:
                fg_logits.append(fg_logit)

        return (p_outs[0], p_outs[1], p_outs[2]), side_cleans, fg_logits

    def inject_box_boundary(
        self,
        neck_feats: List[torch.Tensor],
        side_cleans: List[torch.Tensor],
    ) -> Tuple[Optional[List[torch.Tensor]], List[torch.Tensor]]:
        """
        Refine box-regression features (`Detect.cv2`) using decoupled axial boundary context
        while leaving classification features (`Detect.cv3`) untouched.
        """
        if self.boundary_injectors is None:
            return None, []
        box_feats: List[torch.Tensor] = []
        bnd_logits: List[torch.Tensor] = []
        for n_feat, s_clean, binj in zip(neck_feats, side_cleans, self.boundary_injectors):
            b_feat, bnd_logit = binj(n_feat, s_clean)
            box_feats.append(b_feat)
            bnd_logits.append(bnd_logit)
        return box_feats, bnd_logits
