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

    def forward(
        self, x: torch.Tensor, attn_bias: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        B, C, H, W = x.shape
        N = H * W
        qkv = self.qkv(x)
        q, k, v = qkv.view(
            B, self.num_heads, self.key_dim * 2 + self.head_dim, N
        ).split([self.key_dim, self.key_dim, self.head_dim], dim=2)

        if (
            self.format == "coreml"
            and hasattr(F, "scaled_dot_product_attention")
            and attn_bias is None
        ):
            x = F.scaled_dot_product_attention(
                q.transpose(-2, -1), k.transpose(-2, -1), v.transpose(-2, -1)
            )
            x = x.transpose(-2, -1).reshape(B, C, H, W) + self.pe(v.reshape(B, C, H, W))
        else:
            logits = (q * self.scale).transpose(-2, -1) @ k
            if attn_bias is not None:
                logits = logits + attn_bias.to(dtype=logits.dtype)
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

    def forward(
        self, x: torch.Tensor, attn_bias: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        x = x + self.attn(x, attn_bias=attn_bias) if self.add else self.attn(x, attn_bias=attn_bias)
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

    def forward(
        self, x: torch.Tensor, attn_bias: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        a, b = self.cv1(x).split((self.c, self.c), dim=1)
        if attn_bias is None:
            b = self.m(b)
        else:
            for blk in self.m:
                b = blk(b, attn_bias=attn_bias)
        return self.cv2(torch.cat((a, b), 1))


class LayerNorm2d(nn.Module):
    """Channel-wise LayerNorm for 2D feature maps `(B, C, H, W)` computed in FP32."""

    def __init__(self, num_channels: int, eps: float = 1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(num_channels))
        self.bias = nn.Parameter(torch.zeros(num_channels))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        dtype = x.dtype
        x_fp32 = x.float()
        mean = x_fp32.mean(dim=1, keepdim=True)
        var = x_fp32.var(dim=1, unbiased=False, keepdim=True)
        norm = (x_fp32 - mean) / torch.sqrt(var + self.eps)
        w = self.weight.float().view(1, -1, 1, 1)
        b = self.bias.float().view(1, -1, 1, 1)
        return (norm * w + b).to(dtype)


class SAB(nn.Module):
    """
    Transposed Channel Self-Attention Block (MDTA-style)
    with residual gating (`x + gamma * out`). Supports Self-Attention (`y=None`)
    and Cross-Attention (`y` or `[x, y]`).
    """

    def __init__(
        self,
        dim: int,
        num_heads: int = 4,
        bias: bool = False,
        reduction: int = 2,
        kv_dim: Optional[int] = None,
        gamma_init: float = 0.2,
    ):
        super().__init__()
        inner_dim = max(dim // max(reduction, 1), num_heads)
        inner_dim = max(num_heads, (inner_dim // num_heads) * num_heads)
        assert inner_dim % num_heads == 0, (
            f"inner_dim ({inner_dim}) must be divisible by num_heads ({num_heads})"
        )

        kv_in = kv_dim or dim
        self.dim = dim
        self.inner_dim = inner_dim
        self.num_heads = num_heads
        self.head_dim = inner_dim // num_heads
        self.temperature = nn.Parameter(torch.ones(num_heads, 1, 1))
        self.gamma = nn.Parameter(torch.full((1, dim, 1, 1), float(gamma_init)))

        self.q = nn.Conv2d(dim, inner_dim, kernel_size=1, bias=bias)
        self.q_dwconv = nn.Conv2d(
            inner_dim, inner_dim, kernel_size=3, stride=1, padding=1, groups=inner_dim, bias=bias
        )
        self.kv = nn.Conv2d(kv_in, inner_dim * 2, kernel_size=1, bias=bias)
        self.kv_dwconv = nn.Conv2d(
            inner_dim * 2,
            inner_dim * 2,
            kernel_size=3,
            stride=1,
            padding=1,
            groups=inner_dim * 2,
            bias=bias,
        )
        self.ffn_gate = nn.Sequential(
            nn.Conv2d(
                inner_dim, inner_dim, kernel_size=3, stride=1, padding=1, groups=inner_dim, bias=False
            ),
            nn.SiLU(inplace=True),
        )
        self.project_out = nn.Conv2d(inner_dim, dim, kernel_size=1, bias=bias)

    def forward(
        self,
        x: Union[torch.Tensor, List[torch.Tensor], Tuple[torch.Tensor, ...]],
        y: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        if isinstance(x, (list, tuple)):
            if y is None and len(x) >= 2:
                x, y = x[0], x[1]
            else:
                x = x[0]
        if y is None:
            y = x

        b, _, h, w = x.shape
        q = self.q_dwconv(self.q(x))
        kv = self.kv_dwconv(self.kv(y))
        k, v = kv.chunk(2, dim=1)

        q = q.reshape(b, self.num_heads, self.head_dim, h * w)
        k = k.reshape(b, self.num_heads, self.head_dim, h * w)
        v = v.reshape(b, self.num_heads, self.head_dim, h * w)

        # Normalize in FP32 to prevent FP16 overflow when summing squares over H*W
        q_norm = F.normalize(q.float(), dim=-1, eps=1e-6)
        k_norm = F.normalize(k.float(), dim=-1, eps=1e-6)

        attn = (q_norm @ k_norm.transpose(-2, -1)) * self.temperature.float()
        attn = F.softmax(attn, dim=-1)

        out = (attn @ v.float()).to(x.dtype).reshape(b, self.inner_dim, h, w)
        out = out * self.ffn_gate(out)
        out = self.project_out(out)

        return x + self.gamma * out


class EdgeExtractor(nn.Module):
    """
    Extracts a structural edge priority map from the input image (inspired by IGMamba-EdgeLCA).
    Pipeline:
      1. Channel reduction to 1-channel luminance/intensity.
      2. Gaussian blur pre-filtering to suppress low-light shot/ISO noise.
      3. Weber-Fechner logarithmic illumination compression for dark/backlit robustness.
      4. Multi-directional spatial gradients (Sobel X, Sobel Y, Laplacian) fused via 1x1 Conv.
      5. Per-image Min-Max normalization and learnable affine + sigmoid priority mapping.
    """

    def __init__(
        self,
        in_channels: int = 3,
        rgb_to_gray: bool = True,
        use_blur: bool = True,
        blur_kernel_size: int = 3,
        blur_sigma: float = 1.0,
        weber_log: bool = True,
    ):
        super().__init__()
        self.in_channels = in_channels
        self.rgb_to_gray = rgb_to_gray and (in_channels == 3)
        self.use_blur = use_blur
        self.blur_kernel_size = blur_kernel_size
        self.weber_log = weber_log

        if self.rgb_to_gray:
            self.register_buffer(
                "rgb_weight",
                torch.tensor([0.299, 0.587, 0.114], dtype=torch.float32).view(1, 3, 1, 1),
            )

        if self.use_blur:
            self.register_buffer(
                "gaussian_kernel",
                self._create_gaussian_kernel(blur_kernel_size, blur_sigma),
            )

        self.register_buffer(
            "sobel_x",
            torch.tensor(
                [[-1.0, 0.0, 1.0], [-2.0, 0.0, 2.0], [-1.0, 0.0, 1.0]],
                dtype=torch.float32,
            ).view(1, 1, 3, 3),
        )
        self.register_buffer(
            "sobel_y",
            torch.tensor(
                [[-1.0, -2.0, -1.0], [0.0, 0.0, 0.0], [1.0, 2.0, 1.0]],
                dtype=torch.float32,
            ).view(1, 1, 3, 3),
        )
        self.register_buffer(
            "laplacian",
            torch.tensor(
                [[0.0, -1.0, 0.0], [-1.0, 4.0, -1.0], [0.0, -1.0, 0.0]],
                dtype=torch.float32,
            ).view(1, 1, 3, 3),
        )

        self.channel_fusion = nn.Conv2d(3, 1, kernel_size=1, bias=False)
        self.scale = nn.Parameter(torch.tensor(4.0))
        self.offset = nn.Parameter(torch.tensor(-1.5))
        if self.weber_log:
            self.weber_alpha = nn.Parameter(torch.tensor(0.7))

    @staticmethod
    def _create_gaussian_kernel(kernel_size: int, sigma: float) -> torch.Tensor:
        coords = torch.arange(kernel_size, dtype=torch.float32) - (kernel_size - 1) / 2.0
        grid_x, grid_y = torch.meshgrid(coords, coords, indexing="ij")
        variance = sigma ** 2.0
        gaussian = torch.exp(-(grid_x**2 + grid_y**2) / (2.0 * variance))
        gaussian = gaussian / torch.sum(gaussian)
        return gaussian.view(1, 1, kernel_size, kernel_size)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, c, h, w = x.shape
        if c != self.in_channels:
            raise ValueError(
                f"EdgeExtractor initialized with in_channels={self.in_channels}, got {c}."
            )

        if c > 1:
            if self.rgb_to_gray and c == 3:
                target = torch.sum(
                    x * self.rgb_weight.to(dtype=x.dtype), dim=1, keepdim=True
                )
            else:
                target = x.mean(dim=1, keepdim=True)
        else:
            target = x

        if self.use_blur:
            pad = self.blur_kernel_size // 2
            target_blur_pad = F.pad(target, (pad, pad, pad, pad), mode="replicate")
            target = F.conv2d(target_blur_pad, self.gaussian_kernel.to(dtype=target.dtype))

        if getattr(self, "weber_log", True):
            eps = 1e-3
            log_min = math.log(eps)
            t_fp32 = target.float()
            target_log = (torch.log(t_fp32.clamp(min=eps)) - log_min) / (-log_min)
            alpha = self.weber_alpha.float().clamp(0.0, 1.0)
            target = (alpha * target_log + (1.0 - alpha) * t_fp32).to(dtype=x.dtype)

        target_padded = F.pad(target, (1, 1, 1, 1), mode="replicate")
        grad_x = F.conv2d(target_padded, self.sobel_x.to(dtype=target.dtype))
        grad_y = F.conv2d(target_padded, self.sobel_y.to(dtype=target.dtype))
        grad_lap = F.conv2d(target_padded, self.laplacian.to(dtype=target.dtype))

        grad_stack = torch.cat([grad_x, grad_y, grad_lap], dim=1)
        gradient_magnitude = torch.abs(self.channel_fusion(grad_stack))

        # Normalize and map priority in FP32 for numerical stability under AMP/FP16
        gradient_flat = gradient_magnitude.float().view(b, -1)
        grad_min = gradient_flat.min(dim=1, keepdim=True)[0]
        grad_max = gradient_flat.max(dim=1, keepdim=True)[0]
        grad_norm = (gradient_flat - grad_min) / (grad_max - grad_min + 1e-6)
        grad_norm = grad_norm.view(b, 1, h, w)

        priority_score = self.scale.float() * grad_norm + self.offset.float()
        return torch.sigmoid(priority_score).to(dtype=x.dtype)


class MultiScaleEdgeGate(nn.Module):
    """Multi-scale spatial edge gating combining 3x3 sharp local and dilated 3x3 wide edge contexts."""

    def __init__(self, dim: int):
        super().__init__()
        self.local_conv = nn.Conv2d(1, dim, kernel_size=3, padding=1, bias=True)
        self.wide_dwconv = nn.Conv2d(
            dim, dim, kernel_size=3, padding=2, dilation=2, groups=dim, bias=True
        )
        self.act = nn.Sigmoid()

    def forward(self, edge: torch.Tensor) -> torch.Tensor:
        feat = self.local_conv(edge)
        return self.act(feat + self.wide_dwconv(feat))


class EdgeSAB(nn.Module):
    """
    Edge-Guided Transposed Channel Self-Attention Block (MDTA-style)
    with residual gating (`x + gamma * out`).
    Configured with `gamma_init=0.1` and `edge_scale_init=2.0` for early Backbone P2 (160x160).
    """

    def __init__(
        self,
        dim: int,
        num_heads: int = 4,
        bias: bool = False,
        reduction: int = 2,
        kv_dim: Optional[int] = None,
        gamma_init: float = 0.1,
        edge_scale_init: float = 2.0,
    ):
        super().__init__()
        inner_dim = max(dim // max(reduction, 1), num_heads)
        inner_dim = max(num_heads, (inner_dim // num_heads) * num_heads)
        assert inner_dim % num_heads == 0, (
            f"inner_dim ({inner_dim}) must be divisible by num_heads ({num_heads})"
        )

        kv_in = kv_dim or dim
        self.dim = dim
        self.inner_dim = inner_dim
        self.num_heads = num_heads
        self.head_dim = inner_dim // num_heads
        self.temperature = nn.Parameter(torch.ones(num_heads, 1, 1))
        self.gamma = nn.Parameter(torch.full((1, dim, 1, 1), float(gamma_init)))
        self.edge_scale = nn.Parameter(torch.tensor(float(edge_scale_init)))

        self.q = nn.Conv2d(dim, inner_dim, kernel_size=1, bias=bias)
        self.q_dwconv = nn.Conv2d(
            inner_dim, inner_dim, kernel_size=3, stride=1, padding=1, groups=inner_dim, bias=bias
        )
        self.kv = nn.Conv2d(kv_in, inner_dim * 2, kernel_size=1, bias=bias)
        self.kv_dwconv = nn.Conv2d(
            inner_dim * 2,
            inner_dim * 2,
            kernel_size=3,
            stride=1,
            padding=1,
            groups=inner_dim * 2,
            bias=bias,
        )
        self.edge_gate = MultiScaleEdgeGate(dim)
        self.ffn_gate = nn.Sequential(
            nn.Conv2d(
                inner_dim, inner_dim, kernel_size=3, stride=1, padding=1, groups=inner_dim, bias=False
            ),
            nn.SiLU(inplace=True),
        )
        self.project_out = nn.Conv2d(inner_dim, dim, kernel_size=1, bias=bias)

    def forward(
        self,
        x: Union[torch.Tensor, List[torch.Tensor], Tuple[torch.Tensor, ...]],
        y: Optional[torch.Tensor] = None,
        edge_map: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        if isinstance(x, (list, tuple)):
            if y is None and len(x) >= 2:
                x, y = x[0], x[1]
            else:
                x = x[0]
        if y is None:
            y = x

        b, _, h, w = x.shape
        q = self.q_dwconv(self.q(x))
        kv = self.kv_dwconv(self.kv(y))
        k, v = kv.chunk(2, dim=1)

        edge_scaled: Optional[torch.Tensor] = None
        if edge_map is not None:
            if edge_map.shape[-2:] != (h, w):
                edge_bil = F.interpolate(
                    edge_map, size=(h, w), mode="bilinear", align_corners=False
                )
                edge_max = F.adaptive_max_pool2d(edge_map, output_size=(h, w))
                edge_scaled = 0.5 * edge_bil + 0.5 * edge_max
            else:
                edge_scaled = edge_map
            weight = (1.0 + self.edge_scale * edge_scaled).to(q.dtype)
            q = q * weight
            k = k * weight

        q = q.reshape(b, self.num_heads, self.head_dim, h * w)
        k = k.reshape(b, self.num_heads, self.head_dim, h * w)
        v = v.reshape(b, self.num_heads, self.head_dim, h * w)

        # Normalize in FP32 to prevent FP16 overflow when summing squares over H*W
        q_norm = F.normalize(q.float(), dim=-1, eps=1e-6)
        k_norm = F.normalize(k.float(), dim=-1, eps=1e-6)

        attn = (q_norm @ k_norm.transpose(-2, -1)) * self.temperature.float()
        attn = F.softmax(attn, dim=-1)

        out = (attn @ v.float()).to(x.dtype).reshape(b, self.inner_dim, h, w)
        out = out * self.ffn_gate(out)
        out = self.project_out(out)

        if edge_scaled is not None:
            out = out * self.edge_gate(edge_scaled.to(x.dtype))

        return x + self.gamma * out


class IGSCGA(nn.Module):
    """
    Illumination-Guided Spatial-Channel Gated Adapter (IG-SCGA).
    Addresses P2-SAB failure modes under frozen backbone BN:
      1. Pre-Norm (`LayerNorm2d`) decouples attention from small-batch BN shifts.
      2. Spatial Noise-Suppression Gate (`spatial_gate`) suppresses flat dark ISO noise
         before channel correlation and output injection.
      3. Mean-centered Pearson transposed attention + learnable `logit_scale` +
         per-head identity shortcut prevent key-sink attention collapse.
      4. Bounded normalized gating (`LayerNorm2d` + `Sigmoid`) removes quadratic blow-up.
      5. Residual gating with `gamma_init=0.1` for gentle initial injection.
    """

    def __init__(
        self,
        dim: int,
        num_heads: int = 4,
        bias: bool = False,
        reduction: int = 2,
        kv_dim: Optional[int] = None,
        gamma_init: float = 0.1,
        extra_cue_ch: int = 0,
    ):
        super().__init__()
        self.is_new_module = True
        inner_dim = max(dim // max(reduction, 1), num_heads)
        inner_dim = max(num_heads, (inner_dim // num_heads) * num_heads)
        assert inner_dim % num_heads == 0, (
            f"inner_dim ({inner_dim}) must be divisible by num_heads ({num_heads})"
        )

        kv_in = kv_dim or dim
        self.dim = dim
        self.inner_dim = inner_dim
        self.num_heads = num_heads
        self.head_dim = inner_dim // num_heads
        self.extra_cue_ch = int(extra_cue_ch)

        self.norm = LayerNorm2d(dim)
        self.kv_norm = LayerNorm2d(kv_in) if kv_dim is not None else None

        gate_in_ch = (6 if kv_dim is not None else 4) + self.extra_cue_ch
        self.spatial_gate = nn.Sequential(
            nn.Conv2d(gate_in_ch, 16, kernel_size=3, padding=1, padding_mode="replicate", bias=False),
            nn.GroupNorm(4, 16),
            nn.SiLU(inplace=True),
            nn.Conv2d(16, 1, kernel_size=3, padding=1, padding_mode="replicate", bias=True),
            nn.Sigmoid(),
        )
        nn.init.normal_(self.spatial_gate[3].weight, mean=0.0, std=0.02)
        nn.init.zeros_(self.spatial_gate[3].bias)

        self.q = nn.Conv2d(dim, inner_dim, kernel_size=1, bias=bias)
        self.q_dwconv = nn.Conv2d(
            inner_dim,
            inner_dim,
            kernel_size=3,
            stride=1,
            padding=1,
            groups=inner_dim,
            padding_mode="replicate",
            bias=bias,
        )
        self.kv = nn.Conv2d(kv_in, inner_dim * 2, kernel_size=1, bias=bias)
        self.kv_dwconv = nn.Conv2d(
            inner_dim * 2,
            inner_dim * 2,
            kernel_size=3,
            stride=1,
            padding=1,
            groups=inner_dim * 2,
            padding_mode="replicate",
            bias=bias,
        )

        self.logit_scale = nn.Parameter(
            torch.full((num_heads, 1, 1), math.log(max(10.0, math.sqrt(self.head_dim))))
        )
        self.id_logit = nn.Parameter(torch.full((num_heads, 1, 1), -2.0))

        self.ffn_norm = LayerNorm2d(inner_dim)
        self.ffn_gate = nn.Conv2d(
            inner_dim,
            inner_dim,
            kernel_size=3,
            stride=1,
            padding=1,
            groups=inner_dim,
            padding_mode="replicate",
            bias=True,
        )
        self.project_out = nn.Conv2d(inner_dim, dim, kernel_size=1, bias=bias)
        self.gamma = nn.Parameter(torch.full((1, dim, 1, 1), float(gamma_init)))

    def forward(
        self,
        x: Union[torch.Tensor, List[torch.Tensor], Tuple[torch.Tensor, ...]],
        y: Optional[torch.Tensor] = None,
        extra_cues: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        if isinstance(x, (list, tuple)):
            if y is None and len(x) >= 2:
                x, y = x[0], x[1]
            else:
                x = x[0]

        b, _, h, w = x.shape
        x_norm = self.norm(x)
        if y is None:
            y_norm = x_norm
        elif self.kv_norm is not None:
            y_norm = self.kv_norm(y)
        else:
            y_norm = self.norm(y)

        # Spatially-standardized illumination & structure cues in FP32
        x_fp32 = x.float()
        xn_fp32 = x_norm.float()
        e = torch.sqrt((x_fp32 ** 2).mean(dim=1, keepdim=True) + 1e-6)
        c = torch.abs(e - F.avg_pool2d(F.pad(e, (1, 1, 1, 1), mode="replicate"), kernel_size=3, stride=1))
        m = xn_fp32.mean(dim=1, keepdim=True)
        mx = xn_fp32.amax(dim=1, keepdim=True)
        cue_list = [e, c, m, mx]
        if self.kv_norm is not None:
            yf = (x if y is None else y).float()
            if yf.shape[-2:] != (h, w):
                yf = F.interpolate(yf, size=(h, w), mode="bilinear", align_corners=False)
            e_y = torch.sqrt((yf ** 2).mean(dim=1, keepdim=True) + 1e-6)
            c_y = torch.abs(e_y - F.avg_pool2d(F.pad(e_y, (1, 1, 1, 1), mode="replicate"), kernel_size=3, stride=1))
            cue_list.extend([e_y, c_y])
        if self.extra_cue_ch > 0:
            if extra_cues is not None:
                ec = extra_cues.float()
                if ec.shape[-2:] != (h, w):
                    ec = F.interpolate(ec, size=(h, w), mode="bilinear", align_corners=False)
                cue_list.append(ec)
            else:
                cue_list.append(torch.zeros((b, self.extra_cue_ch, h, w), device=x.device, dtype=torch.float32))

        raw_cues = torch.cat(cue_list, dim=1)
        c_mean = raw_cues.mean(dim=(2, 3), keepdim=True)
        c_std = raw_cues.std(dim=(2, 3), unbiased=False, keepdim=True).clamp(min=1e-5)
        norm_cues = ((raw_cues - c_mean) / c_std).clamp(-4.0, 4.0).to(x.dtype)
        spatial_mask = self.spatial_gate(norm_cues)

        q = self.q_dwconv(self.q(x_norm)) * spatial_mask
        kv = self.kv_dwconv(self.kv(y_norm))
        k, v = kv.chunk(2, dim=1)
        if k.shape[-2:] == (h, w):
            k = k * spatial_mask

        qf = q.reshape(b, self.num_heads, self.head_dim, h * w).float()
        kf = k.reshape(b, self.num_heads, self.head_dim, h * w).float()
        vf = v.reshape(b, self.num_heads, self.head_dim, h * w).float()

        # Centered Pearson channel correlation in FP32
        qf = qf - qf.mean(dim=-1, keepdim=True)
        kf = kf - kf.mean(dim=-1, keepdim=True)
        q_norm = F.normalize(qf, dim=-1, eps=1e-6)
        k_norm = F.normalize(kf, dim=-1, eps=1e-6)

        scale = torch.exp(self.logit_scale.float().clamp(max=math.log(20.0)))
        attn = F.softmax((q_norm @ k_norm.transpose(-2, -1)) * scale, dim=-1)

        id_w = torch.sigmoid(self.id_logit.float())
        eye = torch.eye(self.head_dim, device=attn.device, dtype=attn.dtype).view(
            1, 1, self.head_dim, self.head_dim
        )
        attn = (1.0 - id_w) * attn + id_w * eye

        out = (attn @ vf).to(x.dtype).reshape(b, self.inner_dim, h, w)
        out_n = self.ffn_norm(out)
        out = out_n * torch.sigmoid(self.ffn_gate(out_n))
        out = self.project_out(out) * spatial_mask

        return x + self.gamma * out


class LateralP2N3IGSCGA(nn.Module):
    """
    Neck-side Lateral P2 -> N3 Residual IG-SCGA Cross-Attention Adapter with optional
    Physics-Guided Illumination (`use_illum`) and Darkness-Adaptive 2D Haar Edge (`use_edge`) Priors.
    - When `use_illum=False, use_edge=False`: 100% identical to base LateralP2N3IGSCGA.
    - Stage 1 (`use_illum=True`): Extracts Retinex Illumination/Reflectance/Darkness [L_raw, D_raw,
      L_isp, R_isp] from input images to guide BOTH IGSCGA's spatial noise gate AND illumination-
      adaptive affine Scale+Shift modulation on P2 features at N3 (80x80).
    - Stage 2 (`use_edge=True`): Extracts Darkness-Adaptive 2D Haar Wavelet noise-gated edges
      (soft-thresholded by tau(D_raw) at 160x160) to inject sharp directional edge cues into
      IGSCGA's spatial gate AND high-frequency edge detail into P2 features at N3 (80x80).
    """

    def __init__(
        self,
        c_n3: int,
        c_p2: int,
        num_heads: int = 4,
        bias: bool = False,
        reduction: int = 2,
        gamma_init: float = 0.1,
        use_illum: bool = False,
        use_edge: bool = False,
        use_axial_edge: bool = False,
        use_ms_wavelet: bool = False,
        prior_alpha_init: float = 0.1,
        in_channels: int = 3,
    ):
        super().__init__()
        self.is_new_module = True
        self.use_illum = bool(use_illum)
        self.use_edge = bool(use_edge)
        self.use_axial_edge = bool(use_axial_edge) and self.use_edge
        self.use_ms_wavelet = bool(use_ms_wavelet)
        self.prior_alpha_init = float(prior_alpha_init)
        self.in_channels = int(in_channels)
        self.phys_out_ch = (32 if self.use_illum else 0) + (32 if self.use_edge else 0)
        if self.phys_out_ch == 0:
            self.phys_out_ch = int(c_n3)
        self._last_phys_feat: Optional[torch.Tensor] = None
        self._last_extra_cues: Optional[torch.Tensor] = None
        self._last_ms_outputs: Optional[
            Tuple[
                Optional[torch.Tensor],
                Optional[torch.Tensor],
                Optional[torch.Tensor],
                Optional[torch.Tensor],
                Optional[torch.Tensor],
            ]
        ] = None
        self._precomputed_priors: Optional[
            Tuple[
                Optional[torch.Tensor],
                Optional[torch.Tensor],
                Optional[torch.Tensor],
                Tuple[int, int],
            ]
        ] = None

        illum_cue_ch = (4 if self.use_ms_wavelet else 3) if self.use_illum else 0
        extra_cue_ch = illum_cue_ch + (3 if self.use_edge else 0)
        self.extra_cue_ch = int(extra_cue_ch)
        self.p2_down = nn.Sequential(
            nn.Conv2d(c_p2 * 4, c_n3, kernel_size=1, bias=False),
            LayerNorm2d(c_n3),
            nn.SiLU(inplace=True),
        )

        # Stage 1 / Stage 5: (Multi-Scale) Retinex Illumination Prior (H/2 -> H/4 -> H/8=80x80)
        if self.use_illum:
            illum_ch = 32
            illum_in_ch = self.in_channels + (3 if self.use_ms_wavelet else 2)
            self.illum_encoder = nn.Sequential(
                nn.Conv2d(
                    illum_in_ch,
                    illum_ch,
                    kernel_size=3,
                    stride=2,
                    padding=1,
                    padding_mode="replicate",
                    bias=False,
                ),
                nn.GroupNorm(8, illum_ch),
                nn.SiLU(inplace=True),
                nn.Conv2d(
                    illum_ch,
                    illum_ch,
                    kernel_size=3,
                    stride=2,
                    padding=1,
                    groups=illum_ch,
                    padding_mode="replicate",
                    bias=False,
                ),
                nn.Conv2d(illum_ch, illum_ch, kernel_size=1, bias=False),
                nn.GroupNorm(8, illum_ch),
                nn.SiLU(inplace=True),
            )
            self.illum_scale = nn.Conv2d(illum_ch, c_n3, kernel_size=1, bias=True)
            self.illum_shift = nn.Conv2d(illum_ch, c_n3, kernel_size=1, bias=True)
            self.alpha_illum_s = nn.Parameter(torch.tensor(self.prior_alpha_init))
            self.alpha_illum_b = nn.Parameter(torch.tensor(self.prior_alpha_init))
        else:
            self.illum_encoder = None
            self.illum_scale = None
            self.illum_shift = None
            self.alpha_illum_s = None
            self.alpha_illum_b = None

        # Stage 2: Darkness-Adaptive 2D Haar Wavelet Edge Prior (H/2 -> 160x160 -> 80x80)
        if self.use_edge:
            edge_ch = 32
            base_kernels = torch.tensor(
                [
                    [[0.5, 0.5], [0.5, 0.5]],
                    [[0.5, -0.5], [0.5, -0.5]],
                    [[0.5, 0.5], [-0.5, -0.5]],
                    [[0.5, -0.5], [-0.5, 0.5]],
                ],
                dtype=torch.float32,
            )
            haar_bank = (
                base_kernels.unsqueeze(0)
                .repeat(self.in_channels, 1, 1, 1)
                .reshape(4 * self.in_channels, 1, 2, 2)
            )
            self.register_buffer("haar_weight", haar_bank)
            self.haar_thresh_conv = nn.Conv2d(1, 3 * self.in_channels, kernel_size=1, bias=True)
            self.edge_encoder = nn.Sequential(
                nn.Conv2d(4 * self.in_channels, edge_ch, kernel_size=1, bias=False),
                nn.GroupNorm(8, edge_ch),
                nn.SiLU(inplace=True),
                nn.Conv2d(
                    edge_ch,
                    edge_ch,
                    kernel_size=3,
                    stride=2,
                    padding=1,
                    groups=edge_ch,
                    padding_mode="replicate",
                    bias=False,
                ),
                nn.Conv2d(edge_ch, edge_ch, kernel_size=1, bias=False),
                nn.GroupNorm(8, edge_ch),
                nn.SiLU(inplace=True),
            )
            self.edge_proj = nn.Conv2d(edge_ch, c_n3, kernel_size=1, bias=True)
            self.alpha_edge = nn.Parameter(torch.tensor(self.prior_alpha_init))
            if self.use_axial_edge:
                self.edge_dw_h = nn.Conv2d(
                    edge_ch,
                    edge_ch,
                    kernel_size=(1, 5),
                    padding=(0, 2),
                    padding_mode="replicate",
                    groups=edge_ch,
                    bias=False,
                )
                self.edge_dw_v = nn.Conv2d(
                    edge_ch,
                    edge_ch,
                    kernel_size=(5, 1),
                    padding=(2, 0),
                    padding_mode="replicate",
                    groups=edge_ch,
                    bias=False,
                )
                self.edge_ax_mix = nn.Sequential(
                    nn.Conv2d(edge_ch, edge_ch, kernel_size=1, bias=False),
                    nn.GroupNorm(8, edge_ch),
                    nn.SiLU(inplace=True),
                )
                self.alpha_edge_ax = nn.Parameter(torch.tensor(self.prior_alpha_init))
            else:
                self.edge_dw_h = None
                self.edge_dw_v = None
                self.edge_ax_mix = None
                self.alpha_edge_ax = None

            if self.use_ms_wavelet:
                ms_ch = 24
                self.haar_thresh_l2 = nn.Conv2d(1, 3 * self.in_channels, kernel_size=1, bias=True)
                self.haar_thresh_l3 = nn.Conv2d(1, 3 * self.in_channels, kernel_size=1, bias=True)

                def _make_ms_edge_enc() -> nn.Sequential:
                    return nn.Sequential(
                        nn.Conv2d(4 * self.in_channels, ms_ch, kernel_size=1, bias=False),
                        nn.GroupNorm(8, ms_ch),
                        nn.SiLU(inplace=True),
                        nn.Conv2d(
                            ms_ch,
                            ms_ch,
                            kernel_size=3,
                            stride=2,
                            padding=1,
                            groups=ms_ch,
                            padding_mode="replicate",
                            bias=False,
                        ),
                        nn.Conv2d(ms_ch, ms_ch, kernel_size=1, bias=False),
                        nn.GroupNorm(8, ms_ch),
                        nn.SiLU(inplace=True),
                    )

                self.edge_enc_l2 = _make_ms_edge_enc()
                self.edge_enc_l3 = _make_ms_edge_enc()
            else:
                self.haar_thresh_l2 = None
                self.haar_thresh_l3 = None
                self.edge_enc_l2 = None
                self.edge_enc_l3 = None
        else:
            self.haar_thresh_conv = None
            self.edge_encoder = None
            self.edge_proj = None
            self.alpha_edge = None
            self.edge_dw_h = None
            self.edge_dw_v = None
            self.edge_ax_mix = None
            self.alpha_edge_ax = None
            self.haar_thresh_l2 = None
            self.haar_thresh_l3 = None
            self.edge_enc_l2 = None
            self.edge_enc_l3 = None

        self.igscga = IGSCGA(
            dim=c_n3,
            num_heads=num_heads,
            bias=bias,
            reduction=reduction,
            kv_dim=c_n3,
            gamma_init=gamma_init,
            extra_cue_ch=extra_cue_ch,
        )
        self.reset_physics_priors()

    def reset_physics_priors(self) -> None:
        """Restore clean Kaiming/alpha init for physics priors after global `initialize_weights`."""
        if self.use_illum:
            for head in (self.illum_scale, self.illum_shift):
                if head is not None:
                    nn.init.kaiming_normal_(head.weight, mode="fan_out", nonlinearity="linear")
                    if head.bias is not None:
                        nn.init.zeros_(head.bias)
            if self.alpha_illum_s is not None:
                self.alpha_illum_s.data.fill_(self.prior_alpha_init)
            if self.alpha_illum_b is not None:
                self.alpha_illum_b.data.fill_(self.prior_alpha_init)
        if self.use_edge:
            for tc in (self.haar_thresh_conv, self.haar_thresh_l2, self.haar_thresh_l3):
                if tc is not None:
                    nn.init.constant_(tc.weight, 0.15)
                    nn.init.constant_(tc.bias, -2.5)
            if self.edge_proj is not None:
                nn.init.kaiming_normal_(self.edge_proj.weight, mode="fan_out", nonlinearity="linear")
                if self.edge_proj.bias is not None:
                    nn.init.zeros_(self.edge_proj.bias)
            if self.alpha_edge is not None:
                self.alpha_edge.data.fill_(self.prior_alpha_init)
            if self.alpha_edge_ax is not None:
                self.alpha_edge_ax.data.fill_(self.prior_alpha_init)

    def _haar_level(
        self,
        sig: torch.Tensor,
        d_map: torch.Tensor,
        thresh_conv: nn.Conv2d,
        feat_dtype: torch.dtype,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Single 2x2 Haar Wavelet decomposition + Darkness-Adaptive soft-thresholding."""
        h, w = sig.shape[-2], sig.shape[-1]
        h2, w2 = max(2, (h // 2) * 2), max(2, (w // 2) * 2)
        if h2 != h or w2 != w:
            sig = F.interpolate(sig, size=(h2, w2), mode="bilinear", align_corners=False)
        if d_map.shape[-2:] != (h2, w2):
            d_map = F.interpolate(d_map, size=(h2, w2), mode="bilinear", align_corners=False)
        subbands = F.conv2d(
            sig,
            self.haar_weight.to(dtype=feat_dtype),
            stride=2,
            groups=self.in_channels,
        ).view(sig.shape[0], self.in_channels, 4, h2 // 2, w2 // 2)
        ll = subbands[:, :, 0]
        high = subbands[:, :, 1:].reshape(sig.shape[0], 3 * self.in_channels, h2 // 2, w2 // 2)

        d_down = F.avg_pool2d(d_map.to(dtype=feat_dtype), kernel_size=2, stride=2)
        tau = 0.25 * F.softplus(thresh_conv(d_down))
        high_clean = torch.sign(high) * F.relu(high.abs() - tau)

        hc_fp32 = high_clean.float().view(sig.shape[0], self.in_channels, 3, h2 // 2, w2 // 2)
        e_h = hc_fp32[:, :, 0].abs().mean(dim=1, keepdim=True)
        e_v = hc_fp32[:, :, 1].abs().mean(dim=1, keepdim=True)
        e_mag = hc_fp32.abs().mean(dim=(1, 2), keepdim=False).unsqueeze(1)
        edge_cues = torch.cat((e_h, e_v, e_mag), dim=1)
        return ll, high_clean, edge_cues, d_down

    @staticmethod
    def _msr_illumination(v_map: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Fast 3-scale Retinex illumination pyramid (local k=7, mid s2+k=11, macro s4+k=11) in FP32."""
        hw = v_map.shape[-2:]
        l_loc = F.avg_pool2d(F.pad(v_map, (3, 3, 3, 3), mode="replicate"), kernel_size=7, stride=1)
        v_s2 = F.avg_pool2d(v_map, kernel_size=2, stride=2)
        l_mid = F.avg_pool2d(F.pad(v_s2, (5, 5, 5, 5), mode="replicate"), kernel_size=11, stride=1)
        l_mid = F.interpolate(l_mid, size=hw, mode="bilinear", align_corners=False)
        v_s4 = F.avg_pool2d(v_s2, kernel_size=2, stride=2)
        l_mac = F.avg_pool2d(F.pad(v_s4, (5, 5, 5, 5), mode="replicate"), kernel_size=11, stride=1)
        l_mac = F.interpolate(l_mac, size=hw, mode="bilinear", align_corners=False)
        l_msr = (l_loc + l_mid + l_mac) / 3.0
        delta_l = torch.tanh(2.0 * (l_loc - l_mac))
        return l_msr, delta_l, l_loc

    def _compute_physics_priors(
        self,
        raw_img: Optional[torch.Tensor],
        isp_img: Optional[torch.Tensor],
        target_hw: Tuple[int, int],
        feat_dtype: torch.dtype,
    ) -> Tuple[Optional[torch.Tensor], Optional[torch.Tensor], Optional[torch.Tensor]]:
        """Compute illumination features, edge features, and spatial gate extra cues at `target_hw`."""
        self._last_ms_outputs = None
        if not (self.use_illum or self.use_edge):
            return None, None, None
        img_isp = isp_img if isp_img is not None else raw_img
        img_raw = raw_img if raw_img is not None else img_isp
        if img_isp is None or img_raw is None:
            return None, None, None

        # Compute physical Retinex illumination & darkness in FP32 for AMP stability
        with torch.amp.autocast(device_type=img_isp.device.type, enabled=False):
            raw_half = F.avg_pool2d(img_raw.float().clamp(0.0, 1.0), kernel_size=2, stride=2)
            isp_half = F.avg_pool2d(img_isp.float().clamp(0.0, 1.0), kernel_size=2, stride=2)
            v_raw = raw_half.amax(dim=1, keepdim=True)
            v_isp = isp_half.amax(dim=1, keepdim=True)
            if self.use_ms_wavelet:
                l_raw, delta_l, _ = self._msr_illumination(v_raw)
                d_raw = (1.0 - l_raw).clamp(0.0, 1.0)
                l_isp, _, _ = self._msr_illumination(v_isp)
                r_isp = torch.tanh(0.5 * (torch.log(isp_half + 1e-2) - torch.log(l_isp + 1e-2)))
            else:
                l_raw = F.avg_pool2d(F.pad(v_raw, (3, 3, 3, 3), mode="replicate"), kernel_size=7, stride=1)
                d_raw = (1.0 - l_raw).clamp(0.0, 1.0)
                l_isp = F.avg_pool2d(F.pad(v_isp, (3, 3, 3, 3), mode="replicate"), kernel_size=7, stride=1)
                r_isp = torch.tanh(0.5 * (torch.log(isp_half + 1e-2) - torch.log(l_isp + 1e-2)))
                delta_l = None

        extra_cue_parts: List[torch.Tensor] = []
        f_illum: Optional[torch.Tensor] = None
        f_edge: Optional[torch.Tensor] = None
        illum_cues_raw: Optional[torch.Tensor] = None
        f_edge_l2: Optional[torch.Tensor] = None
        edge_cues_l2: Optional[torch.Tensor] = None
        f_edge_l3: Optional[torch.Tensor] = None
        edge_cues_l3: Optional[torch.Tensor] = None

        if self.use_illum and self.illum_encoder is not None:
            if self.use_ms_wavelet and delta_l is not None:
                illum_in = torch.cat((r_isp, l_isp, d_raw, delta_l), dim=1).to(dtype=feat_dtype)
                illum_cues_raw = torch.cat((l_raw, d_raw, l_isp, delta_l), dim=1)
            else:
                illum_in = torch.cat((r_isp, l_isp, d_raw), dim=1).to(dtype=feat_dtype)
                illum_cues_raw = torch.cat((l_raw, d_raw, l_isp), dim=1)
            f_illum = self.illum_encoder(illum_in)
            if f_illum.shape[-2:] != target_hw:
                f_illum = F.interpolate(f_illum, size=target_hw, mode="bilinear", align_corners=False)
            illum_cues = F.interpolate(
                illum_cues_raw,
                size=target_hw,
                mode="bilinear",
                align_corners=False,
            )
            extra_cue_parts.append(illum_cues)

        if self.use_edge and self.edge_encoder is not None and self.haar_thresh_conv is not None:
            sig = (r_isp if self.use_illum else isp_half).to(dtype=feat_dtype)
            ll1, high1_clean, edge_cues_1_raw, d_p2 = self._haar_level(
                sig, d_raw, self.haar_thresh_conv, feat_dtype
            )
            f_edge = self.edge_encoder(torch.cat((ll1, high1_clean), dim=1))
            if f_edge.shape[-2:] != target_hw:
                f_edge = F.interpolate(f_edge, size=target_hw, mode="bilinear", align_corners=False)
            if (
                self.use_axial_edge
                and self.edge_dw_h is not None
                and self.edge_dw_v is not None
                and self.edge_ax_mix is not None
                and self.alpha_edge_ax is not None
            ):
                f_edge = f_edge + self.alpha_edge_ax.to(dtype=f_edge.dtype) * self.edge_ax_mix(
                    self.edge_dw_h(f_edge) + self.edge_dw_v(f_edge)
                )

            edge_cues = F.interpolate(
                edge_cues_1_raw,
                size=target_hw,
                mode="bilinear",
                align_corners=False,
            )
            extra_cue_parts.append(edge_cues)

            # Stage 5: True Level-2 (40x40 -> N4) & Level-3 (20x20 -> N5) Mallat Haar Pyramid
            if (
                self.use_ms_wavelet
                and self.haar_thresh_l2 is not None
                and self.haar_thresh_l3 is not None
                and self.edge_enc_l2 is not None
                and self.edge_enc_l3 is not None
            ):
                ll2, high2_clean, edge_cues_l2, d_p3 = self._haar_level(
                    ll1, d_p2, self.haar_thresh_l2, feat_dtype
                )
                f_edge_l2 = self.edge_enc_l2(torch.cat((ll2, high2_clean), dim=1))
                ll3, high3_clean, edge_cues_l3, _ = self._haar_level(
                    ll2, d_p3, self.haar_thresh_l3, feat_dtype
                )
                f_edge_l3 = self.edge_enc_l3(torch.cat((ll3, high3_clean), dim=1))

        if self.use_ms_wavelet:
            self._last_ms_outputs = (f_edge_l2, edge_cues_l2, f_edge_l3, edge_cues_l3, illum_cues_raw)

        extra_cues = torch.cat(extra_cue_parts, dim=1) if extra_cue_parts else None
        return f_illum, f_edge, extra_cues

    def pop_ms_outputs(
        self,
    ) -> Optional[
        Tuple[
            Optional[torch.Tensor],
            Optional[torch.Tensor],
            Optional[torch.Tensor],
            Optional[torch.Tensor],
            Optional[torch.Tensor],
        ]
    ]:
        """Return and clear Stage 5 multi-scale Haar (L2/L3) & MSR illumination cue outputs."""
        out = self._last_ms_outputs
        self._last_ms_outputs = None
        return out

    def precompute_physics(
        self,
        raw_img: Optional[torch.Tensor],
        isp_img: Optional[torch.Tensor],
        target_hw: Tuple[int, int],
        feat_dtype: torch.dtype,
    ) -> Tuple[Optional[torch.Tensor], Optional[torch.Tensor]]:
        """
        Compute Retinex Illumination + 2D Haar Edge features once at `target_hw` (80x80)
        and cache them so Top-Down F_P4 (L13) and LateralP2N3IGSCGA (L17) share one pass.
        """
        self._precomputed_priors = None
        if not (self.use_illum or self.use_edge):
            return None, None
        f_illum, f_edge, extra_cues = self._compute_physics_priors(
            raw_img=raw_img,
            isp_img=isp_img,
            target_hw=target_hw,
            feat_dtype=feat_dtype,
        )
        self._precomputed_priors = (f_illum, f_edge, extra_cues, target_hw)
        phys_parts = [p for p in (f_illum, f_edge) if p is not None]
        phys_p3 = torch.cat(phys_parts, dim=1) if phys_parts else None
        return phys_p3, extra_cues

    def pop_phys_feat(self) -> Optional[torch.Tensor]:
        """Return and clear the latest 80x80 physics feature map."""
        feat = self._last_phys_feat
        self._last_phys_feat = None
        self._last_extra_cues = None
        self._precomputed_priors = None
        return feat

    def pop_phys_outputs(self) -> Tuple[Optional[torch.Tensor], Optional[torch.Tensor]]:
        """Return and clear both the 80x80 physics feature map and explicit physical cues."""
        feat = self._last_phys_feat
        cues = self._last_extra_cues
        self._last_phys_feat = None
        self._last_extra_cues = None
        self._precomputed_priors = None
        return feat, cues

    def forward(
        self,
        x: Union[torch.Tensor, List[torch.Tensor], Tuple[torch.Tensor, ...]],
        p2: Optional[torch.Tensor] = None,
        raw_img: Optional[torch.Tensor] = None,
        isp_img: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        if isinstance(x, (list, tuple)):
            n3, p2_feat = x[0], x[1]
        else:
            if p2 is None:
                raise ValueError("LateralP2N3IGSCGA requires `[n3, p2]` or `(n3, p2)`.")
            n3, p2_feat = x, p2

        if p2_feat.shape[-2] % 2 == 0 and p2_feat.shape[-1] % 2 == 0:
            p2_spd = F.pixel_unshuffle(p2_feat, 2)
        else:
            p2_resized = F.interpolate(
                p2_feat,
                size=(n3.shape[-2] * 2, n3.shape[-1] * 2),
                mode="bilinear",
                align_corners=False,
            )
            p2_spd = F.pixel_unshuffle(p2_resized, 2)

        p2_proj = self.p2_down(p2_spd)
        if p2_proj.shape[-2:] != n3.shape[-2:]:
            p2_proj = F.interpolate(
                p2_proj, size=n3.shape[-2:], mode="bilinear", align_corners=False
            )

        extra_cues: Optional[torch.Tensor] = None
        phys_parts: List[torch.Tensor] = []
        if self.use_illum or self.use_edge:
            cached = self._precomputed_priors
            self._precomputed_priors = None
            if cached is not None:
                f_illum, f_edge, extra_cues, cached_hw = cached
                if cached_hw != n3.shape[-2:]:
                    if f_illum is not None:
                        f_illum = F.interpolate(f_illum, size=n3.shape[-2:], mode="bilinear", align_corners=False)
                    if f_edge is not None:
                        f_edge = F.interpolate(f_edge, size=n3.shape[-2:], mode="bilinear", align_corners=False)
                    if extra_cues is not None:
                        extra_cues = F.interpolate(extra_cues, size=n3.shape[-2:], mode="bilinear", align_corners=False)
                if f_illum is not None and f_illum.dtype != p2_proj.dtype:
                    f_illum = f_illum.to(dtype=p2_proj.dtype)
                if f_edge is not None and f_edge.dtype != p2_proj.dtype:
                    f_edge = f_edge.to(dtype=p2_proj.dtype)
            else:
                f_illum, f_edge, extra_cues = self._compute_physics_priors(
                    raw_img=raw_img,
                    isp_img=isp_img,
                    target_hw=n3.shape[-2:],
                    feat_dtype=p2_proj.dtype,
                )
            if f_illum is not None and self.illum_scale is not None and self.illum_shift is not None:
                phys_parts.append(f_illum)
                a_s = self.alpha_illum_s.to(dtype=p2_proj.dtype)
                a_b = self.alpha_illum_b.to(dtype=p2_proj.dtype)
                p2_proj = p2_proj * (1.0 + a_s * torch.tanh(self.illum_scale(f_illum))) + a_b * self.illum_shift(f_illum)
            if f_edge is not None and self.edge_proj is not None:
                phys_parts.append(f_edge)
                a_e = self.alpha_edge.to(dtype=p2_proj.dtype)
                p2_proj = p2_proj + a_e * self.edge_proj(f_edge)

        self._last_phys_feat = torch.cat(phys_parts, dim=1) if phys_parts else p2_proj
        self._last_extra_cues = extra_cues
        return self.igscga(n3, p2_proj, extra_cues=extra_cues)


class AxialBoundaryBoxInjector(nn.Module):
    """
    Decoupled Horizontal (1x7) & Vertical (7x1) Strip-Conv Boundary Injector for `Detect.cv2`.
    Sharpens bounding-box edge localization (left/right/top/bottom) without perturbing
    classification features (`Detect.cv3`). Uses replicate padding + GroupNorm (BN-free).
    """

    def __init__(
        self,
        neck_ch: int,
        phys_ch: int,
        bnd_dim: int = 32,
        strip_kernel: int = 7,
        alpha_init: float = 0.1,
    ):
        super().__init__()
        self.is_new_module = True
        self.alpha_init = float(alpha_init)
        pad = strip_kernel // 2
        self.proj_n = nn.Conv2d(neck_ch, bnd_dim, kernel_size=1, bias=False)
        self.proj_p = nn.Conv2d(phys_ch, bnd_dim, kernel_size=1, bias=False)
        self.dw_horiz = nn.Conv2d(
            bnd_dim,
            bnd_dim,
            kernel_size=(1, strip_kernel),
            padding=(0, pad),
            padding_mode="replicate",
            groups=bnd_dim,
            bias=False,
        )
        self.dw_vert = nn.Conv2d(
            bnd_dim,
            bnd_dim,
            kernel_size=(strip_kernel, 1),
            padding=(pad, 0),
            padding_mode="replicate",
            groups=bnd_dim,
            bias=False,
        )
        self.mix = nn.Sequential(
            nn.Conv2d(bnd_dim, bnd_dim, kernel_size=1, bias=False),
            nn.GroupNorm(8 if bnd_dim % 8 == 0 else 4, bnd_dim),
            nn.SiLU(inplace=True),
        )
        self.proj_out = nn.Conv2d(bnd_dim, neck_ch, kernel_size=1, bias=True)
        self.alpha = nn.Parameter(torch.tensor(self.alpha_init))
        self.reset_physics_priors()

    def reset_physics_priors(self) -> None:
        nn.init.kaiming_normal_(self.proj_out.weight, mode="fan_out", nonlinearity="linear")
        if self.proj_out.bias is not None:
            nn.init.zeros_(self.proj_out.bias)
        self.alpha.data.fill_(self.alpha_init)

    def forward(self, neck_feat: torch.Tensor, phys_feat: torch.Tensor) -> torch.Tensor:
        if phys_feat.shape[-2:] != neck_feat.shape[-2:]:
            phys_feat = F.interpolate(
                phys_feat, size=neck_feat.shape[-2:], mode="bilinear", align_corners=False
            )
        h = F.silu(
            self.proj_n(neck_feat) + self.proj_p(phys_feat.to(dtype=neck_feat.dtype)),
            inplace=True,
        )
        h_axial = self.mix(self.dw_horiz(h) + self.dw_vert(h))
        return neck_feat + self.alpha.to(dtype=neck_feat.dtype) * self.proj_out(h_axial)


class MultiScaleAxialBoundaryBoxAdapter(nn.Module):
    """
    Stage 3: Multi-Scale Physics-Guided Axial Boundary Adapter for `Detect.cv2`.
    Reuses the 80x80 Retinex Illumination + Haar Edge features computed in `LateralP2N3IGSCGA`,
    downsamples them cleanly via BN-free DWConv (80->40->20), and feeds decoupled Axial Boundary
    features exclusively to `Detect.cv2` (Box Head) while leaving `Detect.cv3` (Class Head) clean.
    """

    def __init__(
        self,
        neck_channels: Tuple[int, int, int] = (128, 256, 512),
        phys_ch: int = 64,
        bnd_dim: int = 32,
        strip_kernel: int = 7,
        alpha_init: float = 0.1,
    ):
        super().__init__()
        self.is_new_module = True
        self.neck_channels = tuple(int(c) for c in neck_channels)
        self.phys_ch = int(phys_ch)
        gn = 8 if self.phys_ch % 8 == 0 else (4 if self.phys_ch % 4 == 0 else 1)

        def _make_down(ch: int) -> nn.Sequential:
            return nn.Sequential(
                nn.Conv2d(
                    ch, ch, kernel_size=3, stride=2, padding=1,
                    padding_mode="replicate", groups=ch, bias=False,
                ),
                nn.Conv2d(ch, ch, kernel_size=1, bias=False),
                nn.GroupNorm(gn, ch),
                nn.SiLU(inplace=True),
            )

        self.down_p4 = _make_down(self.phys_ch)
        self.down_p5 = _make_down(self.phys_ch)
        self.injectors = nn.ModuleList(
            AxialBoundaryBoxInjector(
                neck_ch=n_ch,
                phys_ch=self.phys_ch,
                bnd_dim=bnd_dim,
                strip_kernel=strip_kernel,
                alpha_init=alpha_init,
            )
            for n_ch in self.neck_channels
        )

    def reset_physics_priors(self) -> None:
        for inj in self.injectors:
            inj.reset_physics_priors()

    def forward(
        self, neck_feats: List[torch.Tensor], phys_p3: Optional[torch.Tensor]
    ) -> Optional[List[torch.Tensor]]:
        if phys_p3 is None or len(neck_feats) != len(self.injectors):
            return None
        p3 = phys_p3
        p4 = self.down_p4(p3)
        p5 = self.down_p5(p4)
        return [
            inj(nf, pf) for nf, pf, inj in zip(neck_feats, (p3, p4, p5), self.injectors)
        ]


class ScalePhysicsFusion(nn.Module):
    """
    Lightweight BN-free Physics-Guided Spatial-Channel Fusion for PAN Neck scales (N4 / N5).
    Injects axial-refined illumination + Haar edge priors directly into unified PAN features
    so both `Detect.cv2` (Box) and `Detect.cv3` (Cls) remain 100% Task-Aligned:
      1. Axial strip DWConv (1x5 + 5x1, replicate pad) + GroupNorm refines physics bottleneck `P`.
      2. Semantic-Physics Spatial Gate `G_sp` combines `[mean(F), max(F), mean(P_ax), cues]`
         to suppress noisy dark background and focus on foreground objects.
      3. Unified update: `F * (1 + alpha_s * tanh(G_sp)) + alpha_f * sigmoid(G_sp) * proj(P_ax)`.
    """

    def __init__(
        self,
        feat_ch: int,
        phys_mid_ch: int = 24,
        cue_ch: int = 6,
        strip_kernel: int = 5,
        alpha_init: float = 0.1,
    ):
        super().__init__()
        self.is_new_module = True
        self.feat_ch = int(feat_ch)
        self.phys_mid_ch = int(phys_mid_ch)
        self.cue_ch = int(cue_ch)
        self.alpha_init = float(alpha_init)
        pad = strip_kernel // 2
        gn = 8 if self.phys_mid_ch % 8 == 0 else (4 if self.phys_mid_ch % 4 == 0 else 1)

        self.dw_horiz = nn.Conv2d(
            self.phys_mid_ch,
            self.phys_mid_ch,
            kernel_size=(1, strip_kernel),
            padding=(0, pad),
            padding_mode="replicate",
            groups=self.phys_mid_ch,
            bias=False,
        )
        self.dw_vert = nn.Conv2d(
            self.phys_mid_ch,
            self.phys_mid_ch,
            kernel_size=(strip_kernel, 1),
            padding=(pad, 0),
            padding_mode="replicate",
            groups=self.phys_mid_ch,
            bias=False,
        )
        self.mix = nn.Sequential(
            nn.Conv2d(self.phys_mid_ch, self.phys_mid_ch, kernel_size=1, bias=False),
            nn.GroupNorm(gn, self.phys_mid_ch),
            nn.SiLU(inplace=True),
        )
        self.spatial_gate = nn.Conv2d(
            3 + self.cue_ch,
            1,
            kernel_size=3,
            padding=1,
            padding_mode="replicate",
            bias=True,
        )
        self.proj_feat = nn.Conv2d(self.phys_mid_ch, self.feat_ch, kernel_size=1, bias=True)
        self.alpha_s = nn.Parameter(torch.tensor(self.alpha_init))
        self.alpha_f = nn.Parameter(torch.tensor(self.alpha_init))
        self.reset_physics_priors()

    def reset_physics_priors(self) -> None:
        nn.init.kaiming_normal_(self.spatial_gate.weight, mode="fan_out", nonlinearity="linear")
        if self.spatial_gate.bias is not None:
            nn.init.zeros_(self.spatial_gate.bias)
        nn.init.kaiming_normal_(self.proj_feat.weight, mode="fan_out", nonlinearity="linear")
        if self.proj_feat.bias is not None:
            nn.init.zeros_(self.proj_feat.bias)
        self.alpha_s.data.fill_(self.alpha_init)
        self.alpha_f.data.fill_(self.alpha_init)

    def forward(
        self,
        feat: torch.Tensor,
        phys: torch.Tensor,
        cues: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        target_hw = feat.shape[-2:]
        if phys.shape[-2:] != target_hw:
            phys = F.interpolate(phys, size=target_hw, mode="bilinear", align_corners=False)
        phys = phys.to(dtype=feat.dtype)
        p_ax = self.mix(self.dw_horiz(phys) + self.dw_vert(phys))

        f_avg = feat.mean(dim=1, keepdim=True)
        f_max = feat.amax(dim=1, keepdim=True)
        p_avg = p_ax.mean(dim=1, keepdim=True)
        gate_parts = [f_avg, f_max, p_avg]
        if self.cue_ch > 0:
            if cues is not None:
                c_resized = (
                    F.interpolate(cues, size=target_hw, mode="bilinear", align_corners=False)
                    if cues.shape[-2:] != target_hw
                    else cues
                )
                gate_parts.append(c_resized.to(dtype=feat.dtype))
            else:
                gate_parts.append(
                    torch.zeros(
                        feat.shape[0],
                        self.cue_ch,
                        target_hw[0],
                        target_hw[1],
                        device=feat.device,
                        dtype=feat.dtype,
                    )
                )

        g_raw = self.spatial_gate(torch.cat(gate_parts, dim=1))
        a_s = self.alpha_s.to(dtype=feat.dtype)
        a_f = self.alpha_f.to(dtype=feat.dtype)
        return feat * (1.0 + a_s * torch.tanh(g_raw)) + a_f * torch.sigmoid(g_raw) * self.proj_feat(p_ax)


class SceneDarknessChannelModulator(nn.Module):
    """
    Global Scene-Darkness Adaptive Channel Modulation across detection scales (N3, N4, N5).
    Computes FP32 global `[mean, std]` statistics of explicit physical illumination & Haar edge cues
    `[L_raw, D_raw, L_isp, e_h, e_v, e_mag]` once per image, encodes them through a shared BN-free
    MLP, and predicts bounded per-scale channel gains `1 + alpha_c * tanh(head_i(z_scene))`.
    """

    def __init__(
        self,
        scale_channels: Tuple[int, int, int] = (128, 256, 512),
        cue_ch: int = 6,
        hidden_dim: int = 16,
        bottleneck_dim: int = 12,
        alpha_init: float = 0.1,
    ):
        super().__init__()
        self.is_new_module = True
        self.scale_channels = tuple(int(c) for c in scale_channels)
        self.cue_ch = int(cue_ch)
        self.alpha_init = float(alpha_init)
        in_dim = max(1, 2 * self.cue_ch)
        self.scene_enc = nn.Sequential(
            nn.Linear(in_dim, hidden_dim, bias=True),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(inplace=True),
            nn.Linear(hidden_dim, bottleneck_dim, bias=True),
            nn.SiLU(inplace=True),
        )
        self.heads = nn.ModuleList(
            nn.Linear(bottleneck_dim, c, bias=True) for c in self.scale_channels
        )
        self.alphas = nn.ParameterList(
            nn.Parameter(torch.tensor(self.alpha_init)) for _ in self.scale_channels
        )
        self.reset_physics_priors()

    def reset_physics_priors(self) -> None:
        for head in self.heads:
            nn.init.kaiming_normal_(head.weight, mode="fan_out", nonlinearity="linear")
            if head.bias is not None:
                nn.init.zeros_(head.bias)
        for alpha in self.alphas:
            alpha.data.fill_(self.alpha_init)

    def encode(
        self, cues: Optional[torch.Tensor], feat_dtype: torch.dtype
    ) -> Optional[torch.Tensor]:
        if cues is None or self.cue_ch <= 0:
            return None
        with torch.amp.autocast(device_type=cues.device.type, enabled=False):
            c_fp32 = cues.float()
            c_mean = c_fp32.mean(dim=(2, 3))
            c_std = c_fp32.var(dim=(2, 3), unbiased=False).add(1e-6).sqrt()
            z_in = torch.cat((c_mean, c_std), dim=1)
        return self.scene_enc(z_in.to(dtype=feat_dtype))

    def modulate(
        self,
        feat: torch.Tensor,
        z_scene: Optional[torch.Tensor],
        scale_idx: int,
    ) -> torch.Tensor:
        if z_scene is None:
            return feat
        gain = self.heads[scale_idx](z_scene.to(dtype=feat.dtype)).unsqueeze(-1).unsqueeze(-1)
        a = self.alphas[scale_idx].to(dtype=feat.dtype)
        return feat * (1.0 + a * torch.tanh(gain))


class LateralP3N4IGSCGA(nn.Module):
    """
    Stage 6: Physics-Guided Cross-Scale Lateral P3 (80x80) -> N4 (40x40) IG-SCGA Adapter.
    Directly targets medium/large low-light objects (Motorbike, Table, Cat, Chair) at N4 (40x40):
      - Compresses high-res Backbone P3 (80x80) cleanly via lossless `pixel_unshuffle(2)` into
        a compact 64ch spatial KV stream (BN-free LayerNorm2d + SiLU).
      - Modulates P3 KV features with downsampled Retinex Illumination + 2D Haar Edge physics
        priors via bounded affine Scale+Shift.
      - Applies Centered Pearson Channel Cross-Attention + Spatial Physics Noise Gate (`IGSCGA`)
        to refine unified `N4` features (feeding both `N5` and unified `Detect.cv2/cv3`).
    """

    def __init__(
        self,
        n4_ch: int = 256,
        p3_ch: int = 256,
        phys_mid_ch: int = 24,
        kv_ch: int = 64,
        cue_ch: int = 6,
        num_heads: int = 4,
        reduction: int = 4,
        gamma_init: float = 0.1,
        alpha_init: float = 0.1,
    ):
        super().__init__()
        self.is_new_module = True
        self.n4_ch = int(n4_ch)
        self.p3_ch = int(p3_ch)
        self.kv_ch = int(kv_ch)
        self.alpha_init = float(alpha_init)
        pre_ch = max(16, self.kv_ch // 2)

        self.p3_pre = nn.Sequential(
            nn.Conv2d(self.p3_ch, pre_ch, kernel_size=1, bias=False),
            LayerNorm2d(pre_ch),
            nn.SiLU(inplace=True),
        )
        self.p3_post = nn.Sequential(
            nn.Conv2d(pre_ch * 4, self.kv_ch, kernel_size=1, bias=False),
            LayerNorm2d(self.kv_ch),
            nn.SiLU(inplace=True),
        )
        self.phys_scale = nn.Conv2d(int(phys_mid_ch), self.kv_ch, kernel_size=1, bias=True)
        self.phys_shift = nn.Conv2d(int(phys_mid_ch), self.kv_ch, kernel_size=1, bias=True)
        self.alpha_s = nn.Parameter(torch.tensor(self.alpha_init))
        self.alpha_b = nn.Parameter(torch.tensor(self.alpha_init))

        self.igscga = IGSCGA(
            dim=self.n4_ch,
            num_heads=num_heads,
            bias=False,
            reduction=reduction,
            kv_dim=self.kv_ch,
            gamma_init=gamma_init,
            extra_cue_ch=int(cue_ch),
        )
        self.reset_physics_priors()

    def reset_physics_priors(self) -> None:
        for head in (self.phys_scale, self.phys_shift):
            nn.init.kaiming_normal_(head.weight, mode="fan_out", nonlinearity="linear")
            if head.bias is not None:
                nn.init.zeros_(head.bias)
        self.alpha_s.data.fill_(self.alpha_init)
        self.alpha_b.data.fill_(self.alpha_init)

    def forward(
        self,
        n4_feat: torch.Tensor,
        p3_feat: torch.Tensor,
        phys_n4: torch.Tensor,
        cues: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        target_hw = n4_feat.shape[-2:]
        p3_b = self.p3_pre(p3_feat.to(dtype=n4_feat.dtype))
        if p3_b.shape[-2] % 2 != 0 or p3_b.shape[-1] % 2 != 0:
            p3_b = F.interpolate(
                p3_b, size=(target_hw[0] * 2, target_hw[1] * 2), mode="bilinear", align_corners=False
            )
        p3_kv = self.p3_post(F.pixel_unshuffle(p3_b, 2))
        if p3_kv.shape[-2:] != target_hw:
            p3_kv = F.interpolate(p3_kv, size=target_hw, mode="bilinear", align_corners=False)

        pn = (
            F.interpolate(phys_n4, size=target_hw, mode="bilinear", align_corners=False)
            if phys_n4.shape[-2:] != target_hw
            else phys_n4
        ).to(dtype=n4_feat.dtype)
        a_s = self.alpha_s.to(dtype=n4_feat.dtype)
        a_b = self.alpha_b.to(dtype=n4_feat.dtype)
        p3_kv = p3_kv * (1.0 + a_s * torch.tanh(self.phys_scale(pn))) + a_b * self.phys_shift(pn)

        return self.igscga(n4_feat, p3_kv, extra_cues=cues)


class PANPhysicsGuidedFusion(nn.Module):
    """
    Stage 3B / Stage 4: Lightweight BN-free Physics-Guided Fusion for FPN & PAN Neck.
    - Stage 3B (`use_bi_fpn=False`): Fuses shared 80x80 Retinex Illumination + 2D Haar Edge features
      into bottom-up PAN scales `N4 (40x40)` and `N5 (20x20)` (~24K params).
    - Stage 4 (`use_bi_fpn=True`): Extends cleanly to Bi-Directional FPN-PAN by also fusing the
      shared 40x40 physics map into top-down `F_P4 (L13)` + Global Scene-Darkness Channel Modulation
      across `N3/N4/N5` (~+19K params, zero duplicate Retinex/Haar or downsampling compute).
    """

    def __init__(
        self,
        n4_ch: int = 256,
        n5_ch: int = 512,
        phys_ch: int = 64,
        cue_ch: int = 6,
        phys_mid_ch: int = 24,
        strip_kernel: int = 5,
        alpha_init: float = 0.1,
        use_bi_fpn: bool = False,
        use_scene_se: bool = False,
        use_ms_wavelet: bool = False,
        use_p3n4_igscga: bool = False,
        has_ms_edge: bool = False,
        n3_ch: int = 128,
        p3_ch: int = 256,
        p4_ch: int = 256,
    ):
        super().__init__()
        self.is_new_module = True
        self.n3_ch = int(n3_ch)
        self.n4_ch = int(n4_ch)
        self.n5_ch = int(n5_ch)
        self.phys_ch = int(phys_ch)
        self.cue_ch = int(cue_ch)
        self.phys_mid_ch = int(phys_mid_ch)
        self.alpha_init = float(alpha_init)
        self.use_bi_fpn = bool(use_bi_fpn)
        self.use_scene_se = bool(use_scene_se) or self.use_bi_fpn
        self.use_ms_wavelet = bool(use_ms_wavelet)
        self.use_p3n4_igscga = bool(use_p3n4_igscga)
        self.has_ms_edge = bool(has_ms_edge) and self.use_ms_wavelet
        gn = 8 if self.phys_mid_ch % 8 == 0 else (4 if self.phys_mid_ch % 4 == 0 else 1)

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
            nn.Conv2d(self.phys_ch, self.phys_mid_ch, kernel_size=1, bias=False),
            nn.GroupNorm(gn, self.phys_mid_ch),
            nn.SiLU(inplace=True),
        )
        self.down_n5 = nn.Sequential(
            nn.Conv2d(
                self.phys_mid_ch,
                self.phys_mid_ch,
                kernel_size=3,
                stride=2,
                padding=1,
                padding_mode="replicate",
                groups=self.phys_mid_ch,
                bias=False,
            ),
            nn.Conv2d(self.phys_mid_ch, self.phys_mid_ch, kernel_size=1, bias=False),
            nn.GroupNorm(gn, self.phys_mid_ch),
            nn.SiLU(inplace=True),
        )
        if self.use_p3n4_igscga:
            self.fuse_n4: Optional[ScalePhysicsFusion] = None
            self.p3n4_igscga: Optional[LateralP3N4IGSCGA] = LateralP3N4IGSCGA(
                n4_ch=self.n4_ch,
                p3_ch=int(p3_ch),
                phys_mid_ch=self.phys_mid_ch,
                kv_ch=64,
                cue_ch=self.cue_ch,
                num_heads=4,
                reduction=4,
                gamma_init=0.1,
                alpha_init=alpha_init,
            )
        else:
            self.fuse_n4 = ScalePhysicsFusion(
                feat_ch=self.n4_ch,
                phys_mid_ch=self.phys_mid_ch,
                cue_ch=self.cue_ch,
                strip_kernel=strip_kernel,
                alpha_init=alpha_init,
            )
            self.p3n4_igscga = None
        self.fuse_n5 = ScalePhysicsFusion(
            feat_ch=self.n5_ch,
            phys_mid_ch=self.phys_mid_ch,
            cue_ch=self.cue_ch,
            strip_kernel=strip_kernel,
            alpha_init=alpha_init,
        )
        if self.use_bi_fpn:
            self.fuse_fp4: Optional[ScalePhysicsFusion] = ScalePhysicsFusion(
                feat_ch=self.n4_ch,
                phys_mid_ch=self.phys_mid_ch,
                cue_ch=self.cue_ch,
                strip_kernel=strip_kernel,
                alpha_init=alpha_init,
            )
        else:
            self.fuse_fp4 = None

        if self.use_scene_se and self.cue_ch > 0:
            self.scene_se: Optional[SceneDarknessChannelModulator] = (
                SceneDarknessChannelModulator(
                    scale_channels=(self.n3_ch, self.n4_ch, self.n5_ch),
                    cue_ch=self.cue_ch,
                    alpha_init=alpha_init,
                )
            )
        else:
            self.scene_se = None

        # Stage 5: Lossless High-Res Lateral Skip (P3->N4, P4->N5) + Multi-Level Haar Wavelet fusion
        if self.use_ms_wavelet:
            if not self.use_p3n4_igscga:
                self.p3_lat_pre = nn.Sequential(
                    nn.Conv2d(int(p3_ch), self.phys_mid_ch, kernel_size=1, bias=False),
                    nn.GroupNorm(gn, self.phys_mid_ch),
                    nn.SiLU(inplace=True),
                )
                self.p3_lat_post = nn.Sequential(
                    nn.Conv2d(self.phys_mid_ch * 4, self.phys_mid_ch, kernel_size=1, bias=False),
                    nn.GroupNorm(gn, self.phys_mid_ch),
                    nn.SiLU(inplace=True),
                )
                self.alpha_lat_n4 = nn.Parameter(torch.tensor(self.alpha_init))
            else:
                self.p3_lat_pre = None
                self.p3_lat_post = None
                self.alpha_lat_n4 = None
            self.p4_lat_pre = nn.Sequential(
                nn.Conv2d(int(p4_ch), self.phys_mid_ch, kernel_size=1, bias=False),
                nn.GroupNorm(gn, self.phys_mid_ch),
                nn.SiLU(inplace=True),
            )
            self.p4_lat_post = nn.Sequential(
                nn.Conv2d(self.phys_mid_ch * 4, self.phys_mid_ch, kernel_size=1, bias=False),
                nn.GroupNorm(gn, self.phys_mid_ch),
                nn.SiLU(inplace=True),
            )
            self.alpha_lat_n5 = nn.Parameter(torch.tensor(self.alpha_init))
            if self.has_ms_edge:
                self.alpha_w2 = nn.Parameter(torch.tensor(self.alpha_init))
                self.alpha_w3 = nn.Parameter(torch.tensor(self.alpha_init))
            else:
                self.alpha_w2 = None
                self.alpha_w3 = None
        else:
            self.p3_lat_pre = None
            self.p3_lat_post = None
            self.p4_lat_pre = None
            self.p4_lat_post = None
            self.alpha_lat_n4 = None
            self.alpha_lat_n5 = None
            self.alpha_w2 = None
            self.alpha_w3 = None

    def reset_physics_priors(self) -> None:
        if self.fuse_n4 is not None:
            self.fuse_n4.reset_physics_priors()
        if self.p3n4_igscga is not None:
            self.p3n4_igscga.reset_physics_priors()
        self.fuse_n5.reset_physics_priors()
        if self.fuse_fp4 is not None:
            self.fuse_fp4.reset_physics_priors()
        if self.scene_se is not None:
            self.scene_se.reset_physics_priors()
        for param in (self.alpha_lat_n4, self.alpha_lat_n5, self.alpha_w2, self.alpha_w3):
            if param is not None:
                param.data.fill_(self.alpha_init)

    @staticmethod
    def _lossless_lateral(
        high_feat: torch.Tensor,
        pre: nn.Module,
        post: nn.Module,
        target_hw: Tuple[int, int],
        feat_dtype: torch.dtype,
    ) -> torch.Tensor:
        h_b = pre(high_feat.to(dtype=feat_dtype))
        if h_b.shape[-2] % 2 != 0 or h_b.shape[-1] % 2 != 0:
            h_b = F.interpolate(
                h_b, size=(target_hw[0] * 2, target_hw[1] * 2), mode="bilinear", align_corners=False
            )
        h_u = post(F.pixel_unshuffle(h_b, 2))
        if h_u.shape[-2:] != target_hw:
            h_u = F.interpolate(h_u, size=target_hw, mode="bilinear", align_corners=False)
        return h_u

    @staticmethod
    def _compose_scale_cues(
        illum_cues: Optional[torch.Tensor],
        edge_cues: Optional[torch.Tensor],
        target_hw: Tuple[int, int],
    ) -> Optional[torch.Tensor]:
        parts: List[torch.Tensor] = []
        if illum_cues is not None:
            parts.append(
                F.interpolate(illum_cues, size=target_hw, mode="bilinear", align_corners=False)
                if illum_cues.shape[-2:] != target_hw
                else illum_cues
            )
        if edge_cues is not None:
            parts.append(
                F.interpolate(edge_cues, size=target_hw, mode="bilinear", align_corners=False)
                if edge_cues.shape[-2:] != target_hw
                else edge_cues
            )
        return torch.cat(parts, dim=1) if parts else None

    def encode_scene(
        self, cues_p3: Optional[torch.Tensor], feat_dtype: torch.dtype
    ) -> Optional[torch.Tensor]:
        if self.scene_se is None:
            return None
        return self.scene_se.encode(cues_p3, feat_dtype)

    def forward_fp4(
        self,
        fp4_feat: torch.Tensor,
        phys_p3: torch.Tensor,
        cues_p3: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor]]:
        phys_n4 = self.down_n4(phys_p3.to(dtype=fp4_feat.dtype))
        fp4_out = (
            self.fuse_fp4(fp4_feat, phys_n4, cues_p3)
            if self.fuse_fp4 is not None
            else fp4_feat
        )
        z_scene = self.encode_scene(cues_p3, fp4_feat.dtype)
        return fp4_out, phys_n4, z_scene

    def modulate_n3(
        self, n3_feat: torch.Tensor, z_scene: Optional[torch.Tensor]
    ) -> torch.Tensor:
        if self.scene_se is None or z_scene is None:
            return n3_feat
        return self.scene_se.modulate(n3_feat, z_scene, scale_idx=0)

    def forward_n4(
        self,
        n4_feat: torch.Tensor,
        phys_p3: torch.Tensor,
        cues_p3: Optional[torch.Tensor] = None,
        phys_n4: Optional[torch.Tensor] = None,
        z_scene: Optional[torch.Tensor] = None,
        p3_feat: Optional[torch.Tensor] = None,
        edge_l2: Optional[torch.Tensor] = None,
        edge_cues_l2: Optional[torch.Tensor] = None,
        illum_cues: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        target_hw = n4_feat.shape[-2:]
        if phys_n4 is None:
            phys_n4 = self.down_n4(phys_p3.to(dtype=n4_feat.dtype))
        if phys_n4.shape[-2:] != target_hw:
            phys_n4 = F.interpolate(phys_n4, size=target_hw, mode="bilinear", align_corners=False)

        phys_n4_fused = phys_n4
        if edge_l2 is not None and self.alpha_w2 is not None:
            e2 = (
                F.interpolate(edge_l2, size=target_hw, mode="bilinear", align_corners=False)
                if edge_l2.shape[-2:] != target_hw
                else edge_l2
            )
            phys_n4_fused = phys_n4_fused + self.alpha_w2.to(dtype=n4_feat.dtype) * e2.to(dtype=n4_feat.dtype)
        if (
            p3_feat is not None
            and self.p3_lat_pre is not None
            and self.p3_lat_post is not None
            and self.alpha_lat_n4 is not None
        ):
            p3_lat = self._lossless_lateral(
                p3_feat, self.p3_lat_pre, self.p3_lat_post, target_hw, n4_feat.dtype
            )
            phys_n4_fused = phys_n4_fused + self.alpha_lat_n4.to(dtype=n4_feat.dtype) * p3_lat

        cues_n4 = (
            self._compose_scale_cues(illum_cues, edge_cues_l2, target_hw)
            if self.use_ms_wavelet
            else cues_p3
        )
        cues_use = cues_n4 if cues_n4 is not None else cues_p3
        if self.p3n4_igscga is not None and p3_feat is not None:
            n4_out = self.p3n4_igscga(n4_feat, p3_feat, phys_n4_fused, cues=cues_use)
        elif self.fuse_n4 is not None:
            n4_out = self.fuse_n4(n4_feat, phys_n4_fused, cues_use)
        else:
            n4_out = n4_feat
        if self.scene_se is not None and z_scene is not None:
            n4_out = self.scene_se.modulate(n4_out, z_scene, scale_idx=1)
        return n4_out, phys_n4_fused

    def forward_n5(
        self,
        n5_feat: torch.Tensor,
        phys_n4: torch.Tensor,
        cues_p3: Optional[torch.Tensor] = None,
        z_scene: Optional[torch.Tensor] = None,
        p4_feat: Optional[torch.Tensor] = None,
        edge_l3: Optional[torch.Tensor] = None,
        edge_cues_l3: Optional[torch.Tensor] = None,
        illum_cues: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        target_hw = n5_feat.shape[-2:]
        phys_n5 = self.down_n5(phys_n4.to(dtype=n5_feat.dtype))
        if phys_n5.shape[-2:] != target_hw:
            phys_n5 = F.interpolate(phys_n5, size=target_hw, mode="bilinear", align_corners=False)

        if edge_l3 is not None and self.alpha_w3 is not None:
            e3 = (
                F.interpolate(edge_l3, size=target_hw, mode="bilinear", align_corners=False)
                if edge_l3.shape[-2:] != target_hw
                else edge_l3
            )
            phys_n5 = phys_n5 + self.alpha_w3.to(dtype=n5_feat.dtype) * e3.to(dtype=n5_feat.dtype)
        if (
            p4_feat is not None
            and self.p4_lat_pre is not None
            and self.p4_lat_post is not None
            and self.alpha_lat_n5 is not None
        ):
            p4_lat = self._lossless_lateral(
                p4_feat, self.p4_lat_pre, self.p4_lat_post, target_hw, n5_feat.dtype
            )
            phys_n5 = phys_n5 + self.alpha_lat_n5.to(dtype=n5_feat.dtype) * p4_lat

        cues_n5 = (
            self._compose_scale_cues(illum_cues, edge_cues_l3, target_hw)
            if self.use_ms_wavelet
            else cues_p3
        )
        n5_out = self.fuse_n5(n5_feat, phys_n5, cues_n5 if cues_n5 is not None else cues_p3)
        if self.scene_se is not None and z_scene is not None:
            n5_out = self.scene_se.modulate(n5_out, z_scene, scale_idx=2)
        return n5_out


class GlareAwareC2PSAAdapter(nn.Module):
    """
    Stage 7: Glare-Aware Illumination-Biased C2PSA Adapter (P5 / L10, ~16K params, BN-free).
    Addresses "glare attention sink" and low-SNR dark-context starvation inside YOLOv11's
    global spatial self-attention (`C2PSA` at 20x20, feeding all 3 scales N3/N4/N5) while
    preserving 100% of pretrained COCO `C2PSA` state_dict keys:
      1. Extracts a 5-channel FP32 photometric & structural descriptor per 32x32 P5 patch:
         `[L_raw, D_raw, G_sat (highlight glare density), L_isp, C_struct (intra-patch RMS contrast)]`.
      2. Predicts per-head Key-Reliability Bias `B_key` (suppresses saturated glare sinks and flat
         dark ISO background tokens) + bounded low-rank Query-Key Illumination Affinity Bias `B_aff`
         added directly to `C2PSA` attention logits prior to softmax.
      3. Applies a lightweight BN-free Spatial-Physics Context Gate on `C2PSA` output so global
         semantic context propagates cleanly across FPN (N3/N4) and PAN (N5).
    """

    def __init__(
        self,
        feat_ch: int = 512,
        num_heads: int = 4,
        phys_mid_ch: int = 24,
        aff_rank: int = 4,
        alpha_init: float = 0.1,
    ):
        super().__init__()
        self.is_new_module = True
        self.feat_ch = int(feat_ch)
        self.num_heads = max(1, int(num_heads))
        self.phys_mid_ch = int(phys_mid_ch)
        self.aff_rank = max(2, int(aff_rank))
        self.alpha_init = float(alpha_init)
        self.cue_ch = 5
        gn = 4 if self.phys_mid_ch % 4 == 0 else 1

        self.phys_enc = nn.Sequential(
            nn.Conv2d(
                self.cue_ch,
                self.phys_mid_ch,
                kernel_size=3,
                padding=1,
                padding_mode="replicate",
                bias=False,
            ),
            nn.GroupNorm(gn, self.phys_mid_ch),
            nn.SiLU(inplace=True),
            nn.Conv2d(
                self.phys_mid_ch,
                self.phys_mid_ch,
                kernel_size=3,
                padding=1,
                padding_mode="replicate",
                groups=self.phys_mid_ch,
                bias=False,
            ),
            nn.Conv2d(self.phys_mid_ch, self.phys_mid_ch, kernel_size=1, bias=False),
            nn.GroupNorm(gn, self.phys_mid_ch),
            nn.SiLU(inplace=True),
        )

        # Attention logit bias heads (per-head key reliability + low-rank Q-K illumination affinity)
        self.head_key = nn.Conv2d(self.phys_mid_ch, self.num_heads, kernel_size=1, bias=True)
        self.proj_q = nn.Conv2d(
            self.phys_mid_ch, self.num_heads * self.aff_rank, kernel_size=1, bias=False
        )
        self.proj_k = nn.Conv2d(
            self.phys_mid_ch, self.num_heads * self.aff_rank, kernel_size=1, bias=False
        )
        self.beta_key = nn.Parameter(torch.full((self.num_heads,), self.alpha_init))
        self.beta_aff = nn.Parameter(torch.full((self.num_heads,), self.alpha_init))

        # Lightweight BN-free spatial-physics context gate on C2PSA output
        self.spatial_gate = nn.Conv2d(
            3 + self.cue_ch,
            1,
            kernel_size=3,
            padding=1,
            padding_mode="replicate",
            bias=True,
        )
        self.proj_out = nn.Conv2d(self.phys_mid_ch, self.feat_ch, kernel_size=1, bias=True)
        self.alpha_s = nn.Parameter(torch.tensor(self.alpha_init))
        self.alpha_f = nn.Parameter(torch.tensor(self.alpha_init))
        self.reset_physics_priors()

    def reset_physics_priors(self) -> None:
        for head in (self.head_key, self.proj_q, self.proj_k, self.spatial_gate, self.proj_out):
            nn.init.kaiming_normal_(head.weight, mode="fan_out", nonlinearity="linear")
            if head.bias is not None:
                nn.init.zeros_(head.bias)
        self.beta_key.data.fill_(self.alpha_init)
        self.beta_aff.data.fill_(self.alpha_init)
        self.alpha_s.data.fill_(self.alpha_init)
        self.alpha_f.data.fill_(self.alpha_init)

    @staticmethod
    def _extract_c2psa_physics(
        raw_img: Optional[torch.Tensor],
        isp_img: Optional[torch.Tensor],
        batch_size: int,
        target_hw: Tuple[int, int],
        device: torch.device,
    ) -> torch.Tensor:
        img_raw = raw_img if raw_img is not None else isp_img
        img_isp = isp_img if isp_img is not None else raw_img
        if img_raw is None or img_isp is None:
            return torch.zeros(
                (batch_size, 5, target_hw[0], target_hw[1]),
                device=device,
                dtype=torch.float32,
            )
        with torch.amp.autocast(device_type=img_raw.device.type, enabled=False):
            r = img_raw.float().clamp(0.0, 1.0)
            s = img_isp.float().clamp(0.0, 1.0)
            v_raw = r.amax(dim=1, keepdim=True)
            v_isp = s.amax(dim=1, keepdim=True)

            l_raw = F.adaptive_avg_pool2d(v_raw, target_hw)
            d_raw = (1.0 - l_raw).clamp(0.0, 1.0)
            g_sat = F.adaptive_avg_pool2d(F.relu(v_raw - 0.80) * 5.0, target_hw).clamp(0.0, 1.0)
            l_isp = F.adaptive_avg_pool2d(v_isp, target_hw)
            v_isp_sq = F.adaptive_avg_pool2d(v_isp.pow(2), target_hw)
            c_struct = torch.sqrt((v_isp_sq - l_isp.pow(2)).clamp(min=0.0) + 1e-6).clamp(0.0, 1.0)
            return torch.cat((l_raw, d_raw, g_sat, l_isp, c_struct), dim=1)

    def forward(
        self,
        c2psa_mod: C2PSA,
        x: torch.Tensor,
        raw_img: Optional[torch.Tensor] = None,
        isp_img: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        b, _, h, w = x.shape
        n = h * w
        p_phys = self._extract_c2psa_physics(raw_img, isp_img, b, (h, w), x.device)
        z_phys = self.phys_enc(p_phys.to(dtype=x.dtype))

        key_proj = self.head_key(z_phys)
        uq_proj = self.proj_q(z_phys)
        uk_proj = self.proj_k(z_phys)

        with torch.amp.autocast(device_type=x.device.type, enabled=False):
            key_raw = key_proj.float().reshape(b, self.num_heads, 1, n)
            b_key = self.beta_key.float().view(1, self.num_heads, 1, 1) * torch.tanh(key_raw)

            uq = uq_proj.float().reshape(b, self.num_heads, self.aff_rank, n)
            uk = uk_proj.float().reshape(b, self.num_heads, self.aff_rank, n)
            uq = F.normalize(uq, dim=2, eps=1e-6)
            uk = F.normalize(uk, dim=2, eps=1e-6)
            b_aff = self.beta_aff.float().view(1, self.num_heads, 1, 1) * (
                uq.transpose(-2, -1) @ uk
            )
            attn_bias = b_key + b_aff

        out = c2psa_mod(x, attn_bias=attn_bias)

        f_avg = out.mean(dim=1, keepdim=True)
        f_max = out.amax(dim=1, keepdim=True)
        z_avg = z_phys.mean(dim=1, keepdim=True)
        g_raw = self.spatial_gate(torch.cat((f_avg, f_max, z_avg, p_phys.to(dtype=out.dtype)), dim=1))
        a_s = self.alpha_s.to(dtype=out.dtype)
        a_f = self.alpha_f.to(dtype=out.dtype)
        return out * (1.0 + a_s * torch.tanh(g_raw)) + a_f * torch.sigmoid(g_raw) * self.proj_out(
            z_phys.to(dtype=out.dtype)
        )


class AdaptiveISPInputAdapter(nn.Module):
    """
    Lightweight BN-free Local-Global Differentiable ISP Input Adapter (Direction A + B).
    Maps low-light RGB inputs smoothly into the daytime distribution expected by a frozen
    COCO backbone:
      - Smooth low-resolution (1/8 res) encoder with replicate padding & GroupNorm predicts
        multi-step bounded Zero-DCE curve maps (`I + a * I * (1 - I)`), avoiding ISO noise
        amplification and highlight saturation.
      - Global pooling head predicts bounded residual Color Correction Matrix (`CCM`) and
        log-gamma exposure adjustment.
      - Final prediction layers use small Gaussian weights (std=0.05, bias=0) for a
        near-identity start while ensuring immediate non-zero gradients at step 0.
    """

    def __init__(
        self,
        in_channels: int = 3,
        base_ch: int = 32,
        feat_ch: int = 64,
        num_curves: int = 3,
        max_ccm_delta: float = 0.15,
        max_log_gamma: float = 0.5,
    ):
        super().__init__()
        self.is_new_module = True
        self.in_channels = int(in_channels)
        self.base_ch = int(base_ch)
        self.feat_ch = int(feat_ch)
        self.num_curves = int(num_curves)
        self.max_ccm_delta = float(max_ccm_delta)
        self.max_log_gamma = float(max_log_gamma)

        self.enc1 = nn.Sequential(
            nn.Conv2d(
                self.in_channels + 1,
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

        self.local_head = nn.Sequential(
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
            nn.Conv2d(self.base_ch, 3 * self.num_curves, kernel_size=1, bias=True),
        )
        nn.init.normal_(self.local_head[3].weight, mean=0.0, std=0.05)
        nn.init.zeros_(self.local_head[3].bias)

        self.global_head = nn.Sequential(
            nn.Linear(self.feat_ch * 2, self.feat_ch),
            nn.SiLU(inplace=True),
            nn.Linear(self.feat_ch, 10),
        )
        nn.init.normal_(self.global_head[2].weight, mean=0.0, std=0.05)
        nn.init.zeros_(self.global_head[2].bias)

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

        self._last_curve_map: Optional[torch.Tensor] = None
        self._last_valid_mask_low: Optional[torch.Tensor] = None
        self._last_edge_loss: Optional[torch.Tensor] = None
        self.last_valid_mask: Optional[torch.Tensor] = None

    @staticmethod
    @torch.no_grad()
    def _detect_valid_mask(x_fp32: torch.Tensor) -> torch.Tensor:
        """
        Detect valid image pixels vs flat gray letterbox borders (both exact 114/255
        and gamma/HSV-shifted flat corner borders).
        """
        b, _, h, w = x_fp32.shape
        is_gray = (x_fp32.amax(dim=1, keepdim=True) - x_fp32.amin(dim=1, keepdim=True)) < 2e-3
        luma = x_fp32.mean(dim=1, keepdim=True)
        is_mid_gray = is_gray & (luma > 0.15) & (luma < 0.85)
        luma_pad = F.pad(luma, (1, 1, 1, 1), mode="replicate")
        is_flat = (F.max_pool2d(luma_pad, 3, stride=1) - (-F.max_pool2d(-luma_pad, 3, stride=1))) < 2e-3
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

    def _compute_edge_loss(
        self, x_in: torch.Tensor, x_out: torch.Tensor, valid_mask: torch.Tensor
    ) -> torch.Tensor:
        """Compute orientation consistency + one-sided sharpness preservation loss on valid pixels."""
        _, _, h, w = x_in.shape
        if min(h, w) >= 5:
            valid_int = -F.max_pool2d(-valid_mask, kernel_size=5, stride=1, padding=2)
            if valid_int.sum() < 16.0:
                valid_int = valid_mask
        else:
            valid_int = valid_mask

        y_in = (x_in * self._rgb_to_y).sum(dim=1, keepdim=True)
        y_out = (x_out * self._rgb_to_y).sum(dim=1, keepdim=True)

        y_in_p = F.pad(y_in, (1, 1, 1, 1), mode="replicate")
        y_out_p = F.pad(y_out, (1, 1, 1, 1), mode="replicate")

        gx_in = F.conv2d(y_in_p, self._sobel_x)
        gy_in = F.conv2d(y_in_p, self._sobel_y)
        gx_out = F.conv2d(y_out_p, self._sobel_x)
        gy_out = F.conv2d(y_out_p, self._sobel_y)

        mag_in = torch.sqrt(gx_in.pow(2) + gy_in.pow(2) + 1e-6)
        mag_out = torch.sqrt(gx_out.pow(2) + gy_out.pow(2) + 1e-6)

        cos_sim = (gx_in * gx_out + gy_in * gy_out) / (mag_in * mag_out)
        w_edge = valid_int * mag_in.detach()
        loss_dir = ((1.0 - cos_sim) * w_edge).sum() / w_edge.sum().clamp(min=1e-4)

        w_sharp = w_edge * (y_in.detach() < 0.85).float()
        loss_sharp = (
            F.relu(1.0 - mag_out / (mag_in.detach() + 1e-3)) * w_sharp
        ).sum() / w_sharp.sum().clamp(min=1e-4)
        return loss_dir + loss_sharp

    def pop_tv_loss(self) -> Optional[torch.Tensor]:
        """Return and clear spatial Total Variation smoothness loss on valid curve map pixels."""
        curve = self._last_curve_map
        mask = self._last_valid_mask_low
        self._last_curve_map = None
        self._last_valid_mask_low = None
        if curve is None:
            return None
        curve_fp32 = curve.float()
        if curve_fp32.shape[-2] > 1:
            diff_h = (curve_fp32[:, :, 1:, :] - curve_fp32[:, :, :-1, :]).pow(2)
            if mask is not None and mask.shape[-2:] == curve_fp32.shape[-2:]:
                mh = mask[:, :, 1:, :] * mask[:, :, :-1, :]
                tv_h = (diff_h * mh).sum() / (mh.sum() * curve_fp32.shape[1]) if mh.sum() >= 1.0 else diff_h.mean()
            else:
                tv_h = diff_h.mean()
        else:
            tv_h = curve_fp32.new_zeros(())

        if curve_fp32.shape[-1] > 1:
            diff_w = (curve_fp32[:, :, :, 1:] - curve_fp32[:, :, :, :-1]).pow(2)
            if mask is not None and mask.shape[-2:] == curve_fp32.shape[-2:]:
                mw = mask[:, :, :, 1:] * mask[:, :, :, :-1]
                tv_w = (diff_w * mw).sum() / (mw.sum() * curve_fp32.shape[1]) if mw.sum() >= 1.0 else diff_w.mean()
            else:
                tv_w = diff_w.mean()
        else:
            tv_w = curve_fp32.new_zeros(())
        return tv_h + tv_w

    def pop_edge_loss(self) -> Optional[torch.Tensor]:
        """Return and clear edge structure preservation loss and valid mask from last forward pass."""
        edge_loss = self._last_edge_loss
        self._last_edge_loss = None
        self.last_valid_mask = None
        return edge_loss

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, _, h, w = x.shape
        x_fp32 = x.float().clamp(0.0, 1.0)
        valid_mask = self._detect_valid_mask(x_fp32)
        self.last_valid_mask = valid_mask if self.training else None

        if min(h, w) >= 8:
            x_low = F.avg_pool2d(x_fp32, kernel_size=4, stride=4)
        else:
            x_low = F.interpolate(
                x_fp32,
                size=(max(2, h // 4), max(2, w // 4)),
                mode="bilinear",
                align_corners=False,
            )
        valid_low = (F.adaptive_avg_pool2d(valid_mask, x_low.shape[-2:]) > 0.5).float()
        valid_low = torch.where(
            valid_low.sum(dim=(2, 3), keepdim=True) < 1.0,
            torch.ones_like(valid_low),
            valid_low,
        )
        valid_rgb_mean = (x_fp32 * valid_mask).sum(dim=(2, 3), keepdim=True) / valid_mask.sum(
            dim=(2, 3), keepdim=True
        ).clamp(min=1.0)
        x_low_clean = x_low * valid_low + valid_rgb_mean * (1.0 - valid_low)

        lum = x_low_clean.amax(dim=1, keepdim=True)
        feat_in = torch.cat([x_low_clean, lum], dim=1).to(x.dtype)

        feat = self.enc4(self.enc3(self.enc2(self.enc1(feat_in))))
        m_f = (F.adaptive_avg_pool2d(valid_mask, feat.shape[-2:]) > 0.5).float()
        m_f = torch.where(
            m_f.sum(dim=(2, 3), keepdim=True) < 1.0,
            torch.ones_like(m_f),
            m_f,
        )

        alpha_low = torch.tanh(self.local_head(feat).float())
        self._last_curve_map = alpha_low if self.training else None
        self._last_valid_mask_low = m_f if self.training else None

        alpha = F.interpolate(alpha_low, size=(h, w), mode="bilinear", align_corners=False)
        out = x_fp32
        for k in range(self.num_curves):
            a_k = alpha[:, k * 3 : (k + 1) * 3]
            out = out + a_k * out * (1.0 - out)

        feat_fp32 = feat.float()
        g_mean = (feat_fp32 * m_f).sum(dim=(2, 3)) / m_f.sum(dim=(2, 3)).clamp(min=1.0)
        g_max = feat_fp32.masked_fill(m_f < 0.5, -1e4).amax(dim=(2, 3))
        g_in = torch.cat([g_mean, g_max], dim=1)
        g = self.global_head(g_in.to(feat.dtype)).float()

        eye = torch.eye(3, device=x.device, dtype=torch.float32).unsqueeze(0)
        raw_delta = self.max_ccm_delta * torch.tanh(g[:, :9].view(b, 3, 3))
        diag_mean = torch.diagonal(raw_delta, dim1=1, dim2=2).mean(dim=1, keepdim=True)
        ccm = eye + raw_delta - diag_mean.view(b, 1, 1) * eye
        gamma = torch.exp(self.max_log_gamma * torch.tanh(g[:, 9:10]))

        out = torch.einsum("bij,bjhw->bihw", ccm, out).clamp(1e-4, 1.0)
        out = out.pow(gamma.view(b, 1, 1, 1)).clamp(0.0, 1.0)
        out = torch.where(valid_mask > 0.5, out, x_fp32)
        self._last_edge_loss = (
            self._compute_edge_loss(x_fp32, out, valid_mask) if self.training else None
        )
        return out.to(x.dtype)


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
