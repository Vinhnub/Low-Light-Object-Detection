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
# IGEL-YCDa: IGELNet (HVI + EdgeLCA + IGChroma) Enhanced with YCDa (YCbCr + ESSamp + ICA)
#   - YCDa: Zheng et al., arXiv:2603.01602 (YCbCrDecoupler, ESSamp PixelUnshuffle, ICA Var+GAP)
#   - IGELNet: Nguyen, Vu, Nguyen, Phan (HVITransform, StructuralEdgeExtractor, EdgeLCA, IGChroma)
# ==================================================================================================

class YCbCrDecoupler(nn.Module):
    """Differentiable ITU-R BT.601 RGB -> YCbCr conversion in [0, 1] (zero CPU-GPU sync)."""

    def __init__(self):
        super().__init__()
        self.register_buffer(
            "y_weights",
            torch.tensor([0.299, 0.587, 0.114], dtype=torch.float32).view(1, 3, 1, 1),
        )
        self.cb_factor = 0.564
        self.cr_factor = 0.713

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_f = x.float().clamp(0.0, 1.0)
        r, g, b = x_f[:, 0:1], x_f[:, 1:2], x_f[:, 2:3]
        y = (self.y_weights * x_f).sum(dim=1, keepdim=True)
        cb = (self.cb_factor * (b - y) + 0.5).clamp(0.0, 1.0)
        cr = (self.cr_factor * (r - y) + 0.5).clamp(0.0, 1.0)
        return torch.cat((y, cb, cr), dim=1).to(dtype=x.dtype)


class ESSamp(nn.Module):
    """YCDa Channel-Independent Downsampling: PixelUnshuffle(2) + DSConv(groups=4C, mult=2)."""

    def __init__(self, in_ch: int = 3, k: int = 3, depth_multiplier: int = 2):
        super().__init__()
        c_un = in_ch * 4
        c_out = c_un * depth_multiplier
        self.slices = nn.PixelUnshuffle(2)
        self.dsconv = nn.Sequential(
            nn.Conv2d(c_un, c_out, kernel_size=k, stride=1, padding=k // 2, groups=c_un, bias=False),
            nn.BatchNorm2d(c_out),
            nn.GELU(),
        )
        self.out_channels = c_out

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.dsconv(self.slices(x))


class ICA(nn.Module):
    """YCDa Information-Aware Channel Attention (Var + GAP -> CompressMlp -> MLP -> Sigmoid)."""

    def __init__(self, channels: int, reduction: int = 4):
        super().__init__()
        mid = max(4, channels // reduction)
        gn_groups = 4 if (channels % 4 == 0) else 2
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.compress_mlp = nn.Sequential(
            nn.Conv2d(channels * 2, channels, kernel_size=1, bias=False),
            nn.GroupNorm(gn_groups, channels),
            nn.ReLU(inplace=True),
        )
        self.mlp = nn.Sequential(
            nn.Conv2d(channels, mid, kernel_size=1, bias=True),
            nn.ReLU(inplace=True),
            nn.Conv2d(mid, channels, kernel_size=1, bias=True),
        )
        self.sigmoid = nn.Sigmoid()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, c, _, _ = x.shape
        x_f = x.float()
        var = x_f.view(b, c, -1).var(dim=-1, unbiased=False).view(b, c, 1, 1)
        avg = self.avg_pool(x_f)
        stats = torch.cat((var, avg), dim=1).to(dtype=x.dtype)
        fused = self.compress_mlp(stats)
        attn = self.sigmoid(self.mlp(fused))
        return x * attn


class HVITransform(nn.Module):
    """Trainable Horizontal/Vertical-Intensity (HVI) Color Space (Eq. 4-5 of IGELNet)."""

    def __init__(self, init_k: float = 0.2):
        super().__init__()
        self.density_k = nn.Parameter(torch.tensor(float(init_k), dtype=torch.float32))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_f = x.float().clamp(0.0, 1.0)
        r, g, b = x_f[:, 0:1], x_f[:, 1:2], x_f[:, 2:3]
        v, max_idx = x_f.max(dim=1, keepdim=True)
        min_v = x_f.min(dim=1, keepdim=True)[0]
        diff = v - min_v
        delta = diff.clamp(min=1e-5)
        s = diff / (v + 1e-5)

        h_r = ((g - b) / delta) % 6.0
        h_g = (b - r) / delta + 2.0
        h_b = (r - g) / delta + 4.0
        h = torch.where(max_idx == 0, h_r, torch.where(max_idx == 1, h_g, h_b)) / 6.0
        h = torch.where(diff < 1e-5, torch.zeros_like(h), h)

        k = self.density_k.clamp(0.05, 2.0)
        w_v = torch.sin(0.5 * math.pi * v).clamp(min=1e-3).pow(k)
        angle = 2.0 * math.pi * h
        h_c = w_v * s * torch.cos(angle)
        v_c = w_v * s * torch.sin(angle)
        return torch.cat((v, h_c, v_c), dim=1).to(dtype=x.dtype)


class StructuralEdgeExtractor(nn.Module):
    """IGELNet Structural Edge Extractor (Gaussian 3x3 + Sobel + Laplacian + min-max + sigmoid gate)."""

    def __init__(self, init_gamma: float = 10.0, init_beta: float = -5.0):
        super().__init__()
        coords = torch.tensor([-1.0, 0.0, 1.0])
        g1 = torch.exp(-(coords ** 2) / 2.0)
        g2 = g1[:, None] * g1[None, :]
        g2 = g2 / g2.sum()
        self.register_buffer("gauss_k", g2.view(1, 1, 3, 3))

        kx = torch.tensor([[-1.0, 0.0, 1.0], [-2.0, 0.0, 2.0], [-1.0, 0.0, 1.0]])
        ky = torch.tensor([[-1.0, -2.0, -1.0], [0.0, 0.0, 0.0], [1.0, 2.0, 1.0]])
        kl = torch.tensor([[0.0, -1.0, 0.0], [-1.0, 4.0, -1.0], [0.0, -1.0, 0.0]])
        self.register_buffer("diff_k", torch.stack((kx, ky, kl), dim=0).unsqueeze(1))

        self.fuse = nn.Conv2d(3, 1, kernel_size=1, bias=False)
        nn.init.constant_(self.fuse.weight, 1.0 / 3.0)
        self.gamma_e = nn.Parameter(torch.tensor(float(init_gamma), dtype=torch.float32))
        self.beta_e = nn.Parameter(torch.tensor(float(init_beta), dtype=torch.float32))

    def forward(self, x_i: torch.Tensor) -> torch.Tensor:
        x_f = x_i.float()
        x_pad = F.pad(x_f, (1, 1, 1, 1), mode="replicate")
        x_blur = F.conv2d(x_pad, self.gauss_k)
        grads = F.conv2d(F.pad(x_blur, (1, 1, 1, 1), mode="replicate"), self.diff_k)
        raw_m = F.conv2d(grads, self.fuse.weight.float())
        mag = torch.sqrt(raw_m * raw_m + 1e-6)

        m_min = mag.amin(dim=(2, 3), keepdim=True)
        m_max = mag.amax(dim=(2, 3), keepdim=True)
        m_norm = (mag - m_min) / (m_max - m_min + 1e-5)
        edge = torch.sigmoid(self.gamma_e * m_norm + self.beta_e)
        return edge.to(dtype=x_i.dtype)


class EdgeLCA(nn.Module):
    """IGELNet Edge-Guided Lighten Cross-Attention with quadratic (1 + alpha_e * E)^2 contour gain."""

    def __init__(self, channels: int = 16, num_heads: int = 2, init_alpha_e: float = 0.5):
        super().__init__()
        assert channels % num_heads == 0
        self.channels = channels
        self.num_heads = num_heads
        self.head_dim = channels // num_heads

        self.norm_i = nn.GroupNorm(1, channels)
        self.norm_hv = nn.GroupNorm(1, channels)

        self.q_proj = nn.Sequential(
            nn.Conv2d(channels, channels, kernel_size=1, bias=False),
            nn.Conv2d(channels, channels, kernel_size=3, padding=1, groups=channels, bias=False),
        )
        self.kv_proj = nn.Sequential(
            nn.Conv2d(channels, channels * 2, kernel_size=1, bias=False),
            nn.Conv2d(channels * 2, channels * 2, kernel_size=3, padding=1, groups=channels * 2, bias=False),
        )
        self.out_proj = nn.Conv2d(channels, channels, kernel_size=1, bias=True)
        self.edge_gate = nn.Conv2d(1, 1, kernel_size=3, padding=1, bias=True)

        self.alpha_e = nn.Parameter(torch.tensor(float(init_alpha_e), dtype=torch.float32))
        self.temperature = nn.Parameter(torch.ones(num_heads, 1, 1, dtype=torch.float32))

    def forward(self, f_i: torch.Tensor, f_hv: torch.Tensor, e_map: torch.Tensor) -> torch.Tensor:
        b, c, h, w = f_i.shape
        q = self.q_proj(self.norm_i(f_i))
        k, v = self.kv_proj(self.norm_hv(f_hv)).chunk(2, dim=1)

        w_e = 1.0 + self.alpha_e.clamp(0.0, 3.0) * e_map.float()
        q_hat = (q.float() * w_e).reshape(b, self.num_heads, self.head_dim, h * w)
        k_hat = (k.float() * w_e).reshape(b, self.num_heads, self.head_dim, h * w)
        v_f = v.float().reshape(b, self.num_heads, self.head_dim, h * w)

        q_bar = F.normalize(q_hat, dim=-1, eps=1e-6)
        k_bar = F.normalize(k_hat, dim=-1, eps=1e-6)
        attn = torch.matmul(q_bar, k_bar.transpose(-2, -1)) * self.temperature
        attn = attn.softmax(dim=-1)

        f_attn = torch.matmul(attn, v_f).reshape(b, c, h, w).to(dtype=f_i.dtype)
        g_e = torch.sigmoid(self.edge_gate(e_map))
        return f_i + self.out_proj(f_attn) * g_e


class IGChromaBlock(nn.Module):
    """IGELNet Illumination-Guided Chrominance Context Block (Delta*, C* over 4-directional context)."""

    def __init__(self, channels: int = 16):
        super().__init__()
        self.norm_hv = nn.GroupNorm(1, channels)
        self.norm_i = nn.GroupNorm(1, channels)

        self.in_hv = nn.Conv2d(channels, channels * 2, kernel_size=1, bias=False)
        self.u_dw = nn.Conv2d(channels, channels, kernel_size=3, padding=1, groups=channels, bias=False)

        self.in_g = nn.Sequential(
            nn.Conv2d(channels, channels, kernel_size=1, bias=False),
            nn.Conv2d(channels, channels, kernel_size=3, padding=1, groups=channels, bias=False),
            nn.SiLU(inplace=True),
        )

        self.base_delta_c = nn.Conv2d(channels, channels * 2, kernel_size=1, bias=True)
        self.mod_delta_c = nn.Conv2d(channels, channels * 2, kernel_size=1, bias=True)

        self.ctx_h = nn.Conv2d(channels, channels, kernel_size=(1, 7), padding=(0, 3), groups=channels, bias=False)
        self.ctx_v = nn.Conv2d(channels, channels, kernel_size=(7, 1), padding=(3, 0), groups=channels, bias=False)
        self.ctx_dil = nn.Conv2d(channels, channels, kernel_size=3, padding=2, dilation=2, groups=channels, bias=False)
        self.ctx_local = nn.Conv2d(channels, channels, kernel_size=3, padding=1, groups=channels, bias=False)

        self.out_norm = nn.GroupNorm(1, channels)
        self.out_proj = nn.Conv2d(channels, channels, kernel_size=1, bias=True)

    def forward(self, f_hv: torch.Tensor, f_i: torch.Tensor) -> torch.Tensor:
        u_raw, z = self.in_hv(self.norm_hv(f_hv)).chunk(2, dim=1)
        u = F.silu(self.u_dw(u_raw))
        g = self.in_g(self.norm_i(f_i))

        delta_base, c_base = self.base_delta_c(u).chunk(2, dim=1)
        delta_mode, c_mode = torch.tanh(self.mod_delta_c(g)).chunk(2, dim=1)

        delta_star = torch.sigmoid(delta_base + delta_mode)
        c_star = 1.0 + (c_base + c_mode)

        f_local = self.ctx_local(u)
        f_wide = (self.ctx_h(u) + self.ctx_v(u) + self.ctx_dil(u)) / 3.0
        y_agg = delta_star * f_local + (1.0 - delta_star) * f_wide

        out = self.out_proj(self.out_norm(y_agg * c_star) * F.silu(z))
        return f_hv + out


class YCDaFrontStem(nn.Module):
    """Stage-0 Wrapper (`model.model[0]`, P1/2 = 320x320): YCbCrDecoupler -> ESSamp -> ICA + Zero-Init."""

    def __init__(self, orig_stem: nn.Module, out_channels: int, ctx: Dict[str, Any]):
        super().__init__()
        self.orig_stem = orig_stem
        self.out_channels = int(out_channels)
        self.ctx = ctx

        self.ycbcr = YCbCrDecoupler()
        self.essamp = ESSamp(in_ch=3, k=3, depth_multiplier=2)
        self.ica = ICA(channels=24, reduction=4)
        self.fuse_proj = nn.Conv2d(24, self.out_channels, kernel_size=1, stride=1, padding=0, bias=True)
        nn.init.zeros_(self.fuse_proj.weight)
        nn.init.zeros_(self.fuse_proj.bias)

        self.i = getattr(orig_stem, "i", 0)
        self.f = getattr(orig_stem, "f", -1)
        self.type = "YCDaFrontStem"
        self.np = sum(p.numel() for p in self.parameters())

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        f_rgb = self.orig_stem(x)
        x_ycbcr = self.ycbcr(x)
        f_ycda = self.ica(self.essamp(x_ycbcr))
        self.ctx["x_raw"] = x
        self.ctx["f_ycda"] = f_ycda
        return f_rgb + self.fuse_proj(f_ycda)


class IGELYCDaP2Block(nn.Module):
    """Stage-1 Wrapper (`model.model[1]`, P2/4 = 160x160): HVI + ESSamp + ICA + EdgeLCA + IGChroma."""

    def __init__(self, orig_conv: nn.Module, out_channels: int, ctx: Dict[str, Any]):
        super().__init__()
        self.orig_conv = orig_conv
        self.out_channels = int(out_channels)
        self.ctx = ctx

        self.hvi = HVITransform(init_k=0.2)
        self.hvi_essamp = ESSamp(in_ch=3, k=3, depth_multiplier=2)
        self.ycda_down = nn.Sequential(
            nn.Conv2d(24, 24, kernel_size=3, stride=2, padding=1, groups=24, bias=False),
            nn.BatchNorm2d(24),
            nn.GELU(),
        )

        self.ica_luma = ICA(channels=16, reduction=4)
        self.ica_chroma = ICA(channels=32, reduction=4)
        self.chroma_proj = nn.Sequential(
            nn.Conv2d(32, 16, kernel_size=1, bias=False),
            nn.GroupNorm(4, 16),
            nn.SiLU(inplace=True),
        )

        self.edge_extractor = StructuralEdgeExtractor(init_gamma=10.0, init_beta=-5.0)
        self.edge_lca = EdgeLCA(channels=16, num_heads=2, init_alpha_e=0.5)
        self.ig_chroma = IGChromaBlock(channels=16)

        self.ica_out = ICA(channels=32, reduction=4)
        self.fuse_proj = nn.Conv2d(32, self.out_channels, kernel_size=1, stride=1, padding=0, bias=True)
        nn.init.zeros_(self.fuse_proj.weight)
        nn.init.zeros_(self.fuse_proj.bias)

        self.i = getattr(orig_conv, "i", 1)
        self.f = getattr(orig_conv, "f", -1)
        self.type = "IGELYCDaP2Block"
        self.np = sum(p.numel() for p in self.parameters())

    def forward(self, f_p1: torch.Tensor) -> torch.Tensor:
        f_p2 = self.orig_conv(f_p1)
        x_raw: Optional[torch.Tensor] = self.ctx.pop("x_raw", None)
        f_ycda: Optional[torch.Tensor] = self.ctx.pop("f_ycda", None)
        if x_raw is None or f_ycda is None:
            return f_p2

        x_half = F.avg_pool2d(x_raw, kernel_size=2, stride=2)
        x_hvi_half = self.hvi(x_half)
        f_hvi = self.hvi_essamp(x_hvi_half)

        th, tw = f_p2.shape[2], f_p2.shape[3]
        f_ycda_p2 = self.ycda_down(f_ycda)
        if f_hvi.shape[2:] != (th, tw):
            f_hvi = F.interpolate(f_hvi, size=(th, tw), mode="bilinear", align_corners=False)
        if f_ycda_p2.shape[2:] != (th, tw):
            f_ycda_p2 = F.interpolate(f_ycda_p2, size=(th, tw), mode="bilinear", align_corners=False)

        f_i = self.ica_luma(torch.cat((f_hvi[:, :8], f_ycda_p2[:, :8]), dim=1))
        f_hv = self.chroma_proj(self.ica_chroma(torch.cat((f_hvi[:, 8:], f_ycda_p2[:, 8:]), dim=1)))

        xi_p2 = F.interpolate(x_hvi_half[:, 0:1], size=(th, tw), mode="bilinear", align_corners=False)
        e_map = self.edge_extractor(xi_p2)

        f_i_ref = self.edge_lca(f_i, f_hv, e_map)
        f_hv_ref = self.ig_chroma(f_hv, f_i_ref)

        f_clean = self.ica_out(torch.cat((f_i_ref, f_hv_ref), dim=1))
        return f_p2 + self.fuse_proj(f_clean)


def attach_igel_ycda(model: nn.Module) -> nn.Module:
    """Attach zero-initialized IGEL-YCDa wrappers to `model.model[0]` (P1/2) and `model.model[1]` (P2/4)."""
    if not hasattr(model, "model") or len(model.model) < 2:
        raise ValueError("Expected sequential DetectionModel with at least 2 backbone layers.")
    if isinstance(model.model[0], YCDaFrontStem) and isinstance(model.model[1], IGELYCDaP2Block):
        return model

    orig_0 = model.model[0]
    orig_1 = model.model[1]
    out_ch_0 = orig_0.conv.out_channels if hasattr(orig_0, "conv") else 32
    out_ch_1 = orig_1.conv.out_channels if hasattr(orig_1, "conv") else 64
    device = next(orig_0.parameters()).device

    ctx: Dict[str, Any] = {}
    model.model[0] = YCDaFrontStem(orig_0, out_channels=out_ch_0, ctx=ctx).to(device)
    model.model[1] = IGELYCDaP2Block(orig_1, out_channels=out_ch_1, ctx=ctx).to(device)
    return model


def set_igel_ycda_backbone_freeze(raw_model: nn.Module, trainable: bool) -> None:
    """Freeze/unfreeze pretrained COCO backbone while keeping all IGEL-YCDa adapters trainable."""
    n_backbone = (
        len(raw_model.yaml["backbone"])
        if hasattr(raw_model, "yaml") and "backbone" in raw_model.yaml
        else 11
    )
    for p in raw_model.model[:n_backbone].parameters():
        p.requires_grad = trainable
    if not trainable:
        if isinstance(raw_model.model[0], YCDaFrontStem):
            for name, p in raw_model.model[0].named_parameters():
                if not name.startswith("orig_stem."):
                    p.requires_grad = True
        if isinstance(raw_model.model[1], IGELYCDaP2Block):
            for name, p in raw_model.model[1].named_parameters():
                if not name.startswith("orig_conv."):
                    p.requires_grad = True
