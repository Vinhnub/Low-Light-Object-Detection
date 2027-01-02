"""
YOLOv11 Core Architecture and Model Definitions (`net.Yolov11.yolo`).
Based on Ultralytics YOLOv11 (`ultralytics/nn/tasks.py` and `ultralytics/nn/modules/head.py`).

Provides both:
  1. Official YAML/Dict-driven YOLOv11 architecture (`DetectionModel`, `Model`, `parse_model`)
     compatible with official Ultralytics `yolo11*.pt` checkpoints and layer indexing.
  2. Explicit modular Backbone-Neck-Head YOLOv11 architecture (`YOLOv11Backbone`, `YOLOv11Neck`, `YOLOv11`)
     ideal for Low-Light Object Detection research (feature-level enhancement, multi-scale fusion, etc.).
  3. Factory builders: `yolov11n`, `yolov11s`, `yolov11m`, `yolov11l`, `yolov11x`
     (plus aliases `yolo11n`, `yolo11s`, `yolo11m`, `yolo11l`, `yolo11x`).
"""

import ast
import contextlib
import copy
import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import torch
import torch.nn as nn

from .common import (
    C1,
    C2,
    C2PSA,
    C3,
    CBAM,
    DFL,
    PSA,
    SPP,
    SPPF,
    Bottleneck,
    BottleneckCSP,
    C2f,
    C3Ghost,
    C3SPP,
    C3TR,
    C3k,
    C3k2,
    C3x,
    Concat,
    Conv,
    Conv2,
    ConvTranspose,
    DWConv,
    DWConvTranspose2d,
    Focus,
    GhostBottleneck,
    GhostConv,
    LightConv,
    Proto,
    PSABlock,
    SCDown,
)
from .mef_gdneck import (
    HighGDHub,
    LowGDHub,
)
from .mef_lora import (
    DomainInvariantIBNRes,
    DySample2x,
    ExposureAwareC2PSA,
    IlluminationConditionedLoRA,
    MEFP2N3CrossFusion,
    MultiExposureHDRStem,
    SceneContextEncoder,
    SlimMEFPANFusion,
    build_fallback_mef_cues,
)
from .utils import (
    dist2bbox,
    fuse_conv_and_bn,
    initialize_weights,
    make_anchors,
    make_divisible,
    scale_img,
)


# ==================================================================================================
# 1. Scaling Configurations (Ultralytics yolo11.yaml)
# ==================================================================================================

YOLOV11_SCALES: Dict[str, Tuple[float, float, int]] = {
    # variant: (depth_multiple, width_multiple, max_channels)
    "n": (0.50, 0.25, 1024),
    "s": (0.50, 0.50, 1024),
    "m": (0.50, 1.00, 512),
    "l": (1.00, 1.00, 512),
    "x": (1.00, 1.50, 512),
}


def get_yolov11_cfg_dict(
    variant: str = "s",
    nc: int = 80,
) -> Dict[str, Any]:
    """Return official Ultralytics YOLOv11 architecture configuration dictionary."""
    variant = variant.lower().replace("yolov11", "").replace("yolo11", "")
    if variant not in YOLOV11_SCALES:
        raise ValueError(
            f"Unsupported YOLOv11 variant '{variant}'. Choose from {list(YOLOV11_SCALES.keys())}."
        )
    return {
        "nc": nc,
        "scale": variant,
        "scales": {k: list(v) for k, v in YOLOV11_SCALES.items()},
        "backbone": [
            # [from, repeats, module, args]
            [-1, 1, "Conv", [64, 3, 2]],               # 0-P1/2
            [-1, 1, "Conv", [128, 3, 2]],              # 1-P2/4
            [-1, 2, "C3k2", [256, False, 0.25]],       # 2
            [-1, 1, "Conv", [256, 3, 2]],              # 3-P3/8
            [-1, 2, "C3k2", [512, False, 0.25]],       # 4
            [-1, 1, "Conv", [512, 3, 2]],              # 5-P4/16
            [-1, 2, "C3k2", [512, True]],              # 6
            [-1, 1, "Conv", [1024, 3, 2]],             # 7-P5/32
            [-1, 2, "C3k2", [1024, True]],             # 8
            [-1, 1, "SPPF", [1024, 5]],                # 9
            [-1, 2, "C2PSA", [1024]],                  # 10
        ],
        "head": [
            [-1, 1, "nn.Upsample", [None, 2, "nearest"]],  # 11
            [[-1, 6], 1, "Concat", [1]],                   # 12 cat backbone P4
            [-1, 2, "C3k2", [512, False]],                 # 13
            [-1, 1, "nn.Upsample", [None, 2, "nearest"]],  # 14
            [[-1, 4], 1, "Concat", [1]],                   # 15 cat backbone P3
            [-1, 2, "C3k2", [256, False]],                 # 16 (P3/8-small)
            [-1, 1, "Conv", [256, 3, 2]],                  # 17
            [[-1, 13], 1, "Concat", [1]],                  # 18 cat head P4
            [-1, 2, "C3k2", [512, False]],                 # 19 (P4/16-medium)
            [-1, 1, "Conv", [512, 3, 2]],                  # 20
            [[-1, 10], 1, "Concat", [1]],                  # 21 cat head P5
            [-1, 2, "C3k2", [1024, True]],                 # 22 (P5/32-large)
            [[16, 19, 22], 1, "Detect", ["nc"]],           # 23 Detect(P3, P4, P5)
        ],
    }


# ==================================================================================================
# 2. YOLOv11 Output Heads (Detect, Segment, Pose, OBB, Classify)
# ==================================================================================================

class Detect(nn.Module):
    """
    Ultralytics YOLO Detect head (anchor-free decoupled box/class heads with DFL).
    Supports both standard one-to-many detection (YOLOv11) and optional end-to-end dual-head mode.
    """

    dynamic = False
    export = False
    format = None
    max_det = 300
    agnostic_nms = False
    shape = None
    anchors = torch.empty(0)
    strides = torch.empty(0)
    legacy = False
    xyxy = False

    @staticmethod
    def _grouped_topk(x: torch.Tensor, k: int, groups: int = 8) -> Tuple[torch.Tensor, torch.Tensor]:
        n = x.shape[1]
        while groups > 1 and (n % groups or n // groups < k):
            groups //= 2
        if groups == 1:
            return x.topk(k, dim=1)
        size = n // groups
        values, index = x.reshape(x.shape[0], groups, size).topk(k, dim=-1)
        values, winners = values.flatten(1).topk(k, dim=1)
        return values, winners // k * size + index.flatten(1).gather(1, winners)

    def _gather(self, x: torch.Tensor, index: torch.Tensor) -> torch.Tensor:
        return x.gather(1, index if x.ndim == 2 else index[..., None].expand(-1, -1, x.shape[-1]))

    def __init__(
        self,
        nc: int = 80,
        reg_max: int = 16,
        end2end: bool = False,
        ch: Union[List[int], Tuple[int, ...]] = (),
    ):
        super().__init__()
        self.nc = nc
        self.nl = len(ch)
        self.reg_max = reg_max
        self.no = nc + self.reg_max * 4
        self.stride = torch.zeros(self.nl)
        c2, c3 = max((16, ch[0] // 4, self.reg_max * 4)), max(ch[0], min(self.nc, 100))
        self.cv2 = nn.ModuleList(
            nn.Sequential(Conv(x, c2, 3), Conv(c2, c2, 3), nn.Conv2d(c2, 4 * self.reg_max, 1))
            for x in ch
        )
        self.cv3 = (
            nn.ModuleList(
                nn.Sequential(Conv(x, c3, 3), Conv(c3, c3, 3), nn.Conv2d(c3, self.nc, 1))
                for x in ch
            )
            if self.legacy
            else nn.ModuleList(
                nn.Sequential(
                    nn.Sequential(DWConv(x, x, 3), Conv(x, c3, 1)),
                    nn.Sequential(DWConv(c3, c3, 3), Conv(c3, c3, 1)),
                    nn.Conv2d(c3, self.nc, 1),
                )
                for x in ch
            )
        )
        self.dfl = DFL(self.reg_max) if self.reg_max > 1 else nn.Identity()

        self._end2end = bool(end2end)
        if end2end:
            self.one2one_cv2 = copy.deepcopy(self.cv2)
            self.one2one_cv3 = copy.deepcopy(self.cv3)

    @property
    def one2many(self) -> Dict[str, nn.ModuleList]:
        return {"box_head": self.cv2, "cls_head": self.cv3}

    @property
    def one2one(self) -> Dict[str, nn.ModuleList]:
        return {"box_head": self.one2one_cv2, "cls_head": self.one2one_cv3}

    @property
    def end2end(self) -> bool:
        return getattr(self, "one2one_cv2", None) is not None and (
            getattr(self, "_end2end", False) or self.cv2 is None
        )

    @end2end.setter
    def end2end(self, value: bool) -> None:
        self._end2end = value

    def forward_head(
        self,
        x: List[torch.Tensor],
        box_head: Optional[nn.ModuleList] = None,
        cls_head: Optional[nn.ModuleList] = None,
    ) -> Dict[str, Any]:
        if box_head is None or cls_head is None:
            return {}
        bs = x[0].shape[0]
        boxes = torch.cat(
            [box_head[i](x[i]).view(bs, 4 * self.reg_max, -1) for i in range(self.nl)],
            dim=-1,
        )
        scores = torch.cat(
            [cls_head[i](x[i]).view(bs, self.nc, -1) for i in range(self.nl)],
            dim=-1,
        )
        return {"boxes": boxes, "scores": scores, "feats": x}

    def forward(
        self, x: List[torch.Tensor]
    ) -> Union[Dict[str, Any], torch.Tensor, Tuple[torch.Tensor, Dict[str, Any]]]:
        preds = self.forward_head(x, **self.one2many)
        if getattr(self, "one2one_cv2", None) is not None:
            x_detach = [xi.detach() for xi in x] if self.training else x
            one2one = self.forward_head(x_detach, **self.one2one)
            preds = {"one2many": preds, "one2one": one2one}
        if self.training:
            return preds
        y = self._inference(
            preds["one2one" if self.end2end else "one2many"]
            if "one2one" in preds
            else preds
        )
        if self.end2end:
            y = self.postprocess(y.permute(0, 2, 1))
        return y if self.export else (y, preds)

    def _inference(self, x: Dict[str, Any]) -> torch.Tensor:
        dbox = self._get_decode_boxes(x)
        return torch.cat((dbox, x["scores"].sigmoid()), 1)

    def _get_decode_boxes(self, x: Dict[str, Any]) -> torch.Tensor:
        shape = x["feats"][0].shape
        if self.dynamic or self.shape != shape:
            self.anchors, self.strides = (
                a.transpose(0, 1) for a in make_anchors(x["feats"], self.stride, 0.5)
            )
            self.shape = shape
        return (
            self.decode_bboxes(self.dfl(x["boxes"]), self.anchors.unsqueeze(0), x.get("angle"))
            * self.strides
        )

    def bias_init(self) -> None:
        """Initialize Detect() biases (requires stride availability)."""
        for i, (a, b) in enumerate(zip(self.one2many["box_head"], self.one2many["cls_head"])):
            a[-1].bias.data[:] = 2.0
            b[-1].bias.data[: self.nc] = math.log(5 / self.nc / (640 / self.stride[i]) ** 2)
        if getattr(self, "one2one_cv2", None) is not None:
            for i, (a, b) in enumerate(zip(self.one2one["box_head"], self.one2one["cls_head"])):
                a[-1].bias.data[:] = 2.0
                b[-1].bias.data[: self.nc] = math.log(5 / self.nc / (640 / self.stride[i]) ** 2)

    def decode_bboxes(
        self,
        bboxes: torch.Tensor,
        anchors: torch.Tensor,
        angle: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        return dist2bbox(bboxes, anchors, xywh=not self.end2end and not self.xyxy, dim=1)

    def postprocess(self, preds: torch.Tensor) -> torch.Tensor:
        boxes, scores, *extra = preds.split(
            [s for s in (4, self.nc, preds.shape[-1] - 4 - self.nc) if s], dim=-1
        )
        scores, conf, idx = self.get_topk_index(scores, self.max_det)
        return torch.cat(
            [self._gather(boxes, idx), scores, conf, *(self._gather(e, idx) for e in extra)],
            dim=-1,
        )

    def get_topk_index(
        self, scores: torch.Tensor, max_det: int
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        anchors, nc = scores.shape[1:]
        k = min(max_det, anchors)
        if self.agnostic_nms:
            scores, labels = scores.max(dim=-1)
            scores, index = self._grouped_topk(scores, k, 1)
            return scores[..., None], self._gather(labels[..., None].float(), index), index
        groups = 8 if self.export and self.format == "engine" and not self.dynamic else 1
        ori_index = self._grouped_topk(scores.max(dim=-1)[0], k, groups)[1]
        scores = self._gather(scores, ori_index)
        scores, index = self._grouped_topk(scores.flatten(1), k, groups)
        return (
            scores[..., None],
            (index % nc)[..., None].float(),
            self._gather(ori_index, index // nc),
        )

    def fuse(self) -> None:
        end2end = self.end2end
        for name in tuple(self._modules):
            if name.startswith("one2one_"):
                setattr(self, name[8:] if end2end else name, None)


class Segment(Detect):
    """YOLOv11 Segment head for instance segmentation models."""

    def __init__(
        self,
        nc: int = 80,
        nm: int = 32,
        npr: int = 256,
        reg_max: int = 16,
        end2end: bool = False,
        ch: Union[List[int], Tuple[int, ...]] = (),
    ):
        super().__init__(nc, reg_max, end2end, ch)
        self.nm = nm
        self.npr = npr
        self.proto = Proto(ch[0], self.npr, self.nm)
        c4 = max(ch[0] // 4, self.nm)
        self.cv4 = nn.ModuleList(
            nn.Sequential(Conv(x, c4, 3), Conv(c4, c4, 3), nn.Conv2d(c4, self.nm, 1))
            for x in ch
        )
        if end2end:
            self.one2one_cv4 = copy.deepcopy(self.cv4)

    @property
    def one2many(self):
        return {"box_head": self.cv2, "cls_head": self.cv3, "mask_head": self.cv4}

    @property
    def one2one(self):
        return {
            "box_head": self.one2one_cv2,
            "cls_head": self.one2one_cv3,
            "mask_head": self.one2one_cv4,
        }

    def forward_head(self, x, box_head=None, cls_head=None, mask_head=None):
        if box_head is None or cls_head is None or mask_head is None:
            return {}
        preds = super().forward_head(x, box_head, cls_head)
        bs = x[0].shape[0]
        preds["mask_coeff"] = torch.cat(
            [mask_head[i](x[i]).view(bs, self.nm, -1) for i in range(self.nl)], dim=-1
        )
        return preds

    def forward(self, x: List[torch.Tensor]):
        outputs = Detect.forward(self, x)
        preds = outputs[1] if isinstance(outputs, tuple) else outputs
        proto = self.proto(x[0])
        if isinstance(preds, dict):
            if "one2one" in preds:
                preds["one2many"]["proto"] = proto
                preds["one2one"]["proto"] = proto.detach() if self.training else proto
            else:
                preds["proto"] = proto
        if self.training:
            return preds
        return (outputs, proto) if self.export else ((outputs[0], proto), preds)

    def _inference(self, x: Dict[str, Any]) -> torch.Tensor:
        return torch.cat([super()._inference(x), x["mask_coeff"]], dim=1)


class Pose(Detect):
    """YOLOv11 Pose head for keypoint estimation."""

    def __init__(
        self,
        nc: int = 80,
        kpt_shape: Tuple[int, int] = (17, 3),
        reg_max: int = 16,
        end2end: bool = False,
        ch: Union[List[int], Tuple[int, ...]] = (),
    ):
        super().__init__(nc, reg_max, end2end, ch)
        self.kpt_shape = kpt_shape
        self.nk = kpt_shape[0] * kpt_shape[1]
        c4 = max(ch[0] // 4, self.nk)
        self.cv4 = nn.ModuleList(
            nn.Sequential(Conv(x, c4, 3), Conv(c4, c4, 3), nn.Conv2d(c4, self.nk, 1))
            for x in ch
        )
        if end2end:
            self.one2one_cv4 = copy.deepcopy(self.cv4)

    @property
    def one2many(self):
        return {"box_head": self.cv2, "cls_head": self.cv3, "pose_head": self.cv4}

    @property
    def one2one(self):
        return {
            "box_head": self.one2one_cv2,
            "cls_head": self.one2one_cv3,
            "pose_head": self.one2one_cv4,
        }

    def forward_head(self, x, box_head=None, cls_head=None, pose_head=None):
        if box_head is None or cls_head is None or pose_head is None:
            return {}
        preds = super().forward_head(x, box_head, cls_head)
        bs = x[0].shape[0]
        preds["kpts"] = torch.cat(
            [pose_head[i](x[i]).view(bs, self.nk, -1) for i in range(self.nl)], dim=-1
        )
        return preds

    def _inference(self, x: Dict[str, Any]) -> torch.Tensor:
        preds = super()._inference(x)
        return torch.cat([preds, self.kpts_decode(x["kpts"])], dim=1)

    def kpts_decode(self, kpts: torch.Tensor) -> torch.Tensor:
        ndim = self.kpt_shape[1]
        y = kpts.clone()
        if ndim == 3:
            y[:, 2::ndim] = y[:, 2::ndim].sigmoid()
        y[:, 0::ndim] = (y[:, 0::ndim] * 2.0 + (self.anchors[0] - 0.5)) * self.strides
        y[:, 1::ndim] = (y[:, 1::ndim] * 2.0 + (self.anchors[1] - 0.5)) * self.strides
        return y


class OBB(Detect):
    """YOLOv11 Oriented Bounding Box (OBB) head."""

    def __init__(
        self,
        nc: int = 80,
        ne: int = 1,
        reg_max: int = 16,
        end2end: bool = False,
        ch: Union[List[int], Tuple[int, ...]] = (),
    ):
        super().__init__(nc, reg_max, end2end, ch)
        self.ne = ne
        c4 = max(ch[0] // 4, self.ne)
        self.cv4 = nn.ModuleList(
            nn.Sequential(Conv(x, c4, 3), Conv(c4, c4, 3), nn.Conv2d(c4, self.ne, 1))
            for x in ch
        )
        if end2end:
            self.one2one_cv4 = copy.deepcopy(self.cv4)

    @property
    def one2many(self):
        return {"box_head": self.cv2, "cls_head": self.cv3, "angle_head": self.cv4}

    @property
    def one2one(self):
        return {
            "box_head": self.one2one_cv2,
            "cls_head": self.one2one_cv3,
            "angle_head": self.one2one_cv4,
        }

    def forward_head(self, x, box_head=None, cls_head=None, angle_head=None):
        if box_head is None or cls_head is None or angle_head is None:
            return {}
        preds = super().forward_head(x, box_head, cls_head)
        bs = x[0].shape[0]
        angle = torch.cat(
            [angle_head[i](x[i]).view(bs, self.ne, -1) for i in range(self.nl)], dim=-1
        )
        preds["angle"] = (angle.sigmoid() - 0.25) * math.pi
        return preds

    def _inference(self, x: Dict[str, Any]) -> torch.Tensor:
        return torch.cat([super()._inference(x), x["angle"]], dim=1)


class Classify(nn.Module):
    """YOLOv11 classification head, i.e. x(b,c1,20,20) to x(b,c2)."""

    export = False

    def __init__(
        self,
        c1: int,
        c2: int,
        k: int = 1,
        s: int = 1,
        p: Optional[int] = None,
        g: int = 1,
    ):
        super().__init__()
        c_ = 1280
        self.conv = Conv(c1, c_, k, s, p, g)
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.drop = nn.Dropout(p=0.0, inplace=True)
        self.linear = nn.Linear(c_, c2)

    def forward(self, x: Union[torch.Tensor, List[torch.Tensor]]):
        if isinstance(x, list):
            x = torch.cat(x, 1)
        x = self.linear(self.drop(self.pool(self.conv(x)).flatten(1)))
        if self.training:
            return x
        y = x.softmax(1)
        return y if self.export else (y, x)


# ==================================================================================================
# 3. YAML / Dict Model Parser & Official YOLOv11 Model Classes
# ==================================================================================================

def parse_model(
    d: Dict[str, Any], ch: int = 3
) -> Tuple[nn.Sequential, List[int]]:
    """
    Parse an Ultralytics YOLOv11 model.yaml dictionary into a PyTorch nn.Sequential module
    and a list of saved layer indices for skip connections.
    """
    legacy = True
    max_channels = float("inf")
    nc, act, scales, end2end = (
        d.get(x) for x in ("nc", "activation", "scales", "end2end")
    )
    reg_max = d.get("reg_max", 16)
    depth, width, kpt_shape = (
        d.get(x, 1.0) for x in ("depth_multiple", "width_multiple", "kpt_shape")
    )
    scale = d.get("scale")
    if scales:
        if not scale:
            scale = next(iter(scales.keys()))
        depth, width, max_channels = scales[scale]

    default_act = Conv.default_act
    if act:
        Conv.default_act = eval(act)

    ch_list = [ch] if isinstance(ch, int) else list(ch)
    layers, save, c2 = [], [], ch_list[-1]

    base_modules = frozenset(
        {
            Classify,
            Conv,
            Conv2,
            LightConv,
            ConvTranspose,
            GhostConv,
            Bottleneck,
            GhostBottleneck,
            SPP,
            SPPF,
            C2PSA,
            PSA,
            DWConv,
            Focus,
            BottleneckCSP,
            C1,
            C2,
            C2f,
            C3k2,
            C3,
            C3TR,
            C3SPP,
            C3Ghost,
            nn.ConvTranspose2d,
            DWConvTranspose2d,
            C3x,
            SCDown,
            CBAM,
        }
    )
    repeat_modules = frozenset(
        {
            BottleneckCSP,
            C1,
            C2,
            C2f,
            C3k2,
            C3,
            C3TR,
            C3Ghost,
            C3x,
            C2PSA,
        }
    )

    module_scope = {
        "Conv": Conv,
        "Conv2": Conv2,
        "LightConv": LightConv,
        "DWConv": DWConv,
        "DWConvTranspose2d": DWConvTranspose2d,
        "ConvTranspose": ConvTranspose,
        "Bottleneck": Bottleneck,
        "BottleneckCSP": BottleneckCSP,
        "C1": C1,
        "C2": C2,
        "C2f": C2f,
        "C3": C3,
        "C3x": C3x,
        "C3TR": C3TR,
        "C3SPP": C3SPP,
        "C3Ghost": C3Ghost,
        "C3k": C3k,
        "C3k2": C3k2,
        "SPP": SPP,
        "SPPF": SPPF,
        "GhostConv": GhostConv,
        "GhostBottleneck": GhostBottleneck,
        "Focus": Focus,
        "PSA": PSA,
        "PSABlock": PSABlock,
        "C2PSA": C2PSA,
        "SCDown": SCDown,
        "CBAM": CBAM,
        "Concat": Concat,
        "Proto": Proto,
        "Detect": Detect,
        "Segment": Segment,
        "Pose": Pose,
        "OBB": OBB,
        "Classify": Classify,
        "nn": nn,
        "nc": nc,
        "reg_max": reg_max,
        "end2end": bool(end2end),
        "kpt_shape": kpt_shape,
    }

    for i, (f, n, m, args) in enumerate(d["backbone"] + d["head"]):
        args = list(args)
        m = eval(m, module_scope) if isinstance(m, str) else m
        for j, a in enumerate(args):
            if isinstance(a, str):
                with contextlib.suppress(ValueError, SyntaxError, NameError, TypeError):
                    args[j] = module_scope[a] if a in module_scope else ast.literal_eval(a)

        n = n_ = max(round(n * depth), 1) if n > 1 else n  # depth gain
        if m in base_modules:
            c1, c2 = ch_list[f], args[0]
            if m is not Classify:
                c2 = make_divisible(min(c2, max_channels) * width, 8)
            args = [c1, c2, *args[1:]]
            if m in repeat_modules:
                args.insert(2, n)
                n = 1
            if m is C3k2:
                legacy = False
                if scale in {"m", "l", "x"}:
                    args[3:4] = [True]
        elif m is nn.BatchNorm2d:
            args = [ch_list[f]]
        elif m is Concat:
            c2 = sum(ch_list[x] for x in f)
        elif m in {Detect, Segment, Pose, OBB}:
            args.extend([reg_max, bool(end2end), [ch_list[x] for x in f]])
            if m is Segment:
                args[2] = make_divisible(min(args[2], max_channels) * width, 8)
            m.legacy = legacy
        else:
            c2 = ch_list[f]

        m_ = (
            nn.Sequential(*(m(*args) for _ in range(n)))
            if n > 1
            else m(*args)
        )
        if m is SPPF and len(args) <= 3:
            for block in m_ if n > 1 else [m_]:
                block.cv1.act = Conv.default_act
        t = str(m)[8:-2].replace("__main__.", "")
        m_.np = sum(x.numel() for x in m_.parameters())
        m_.i, m_.f, m_.type = i, f, t
        save.extend(x % i for x in ([f] if isinstance(f, int) else f) if x != -1)
        layers.append(m_)
        if i == 0:
            ch_list = []
        ch_list.append(c2)

    Conv.default_act = default_act
    return nn.Sequential(*layers), sorted(save)


class BaseModel(nn.Module):
    """YOLOv11 base model."""

    def forward(
        self, x: torch.Tensor, profile: bool = False, visualize: bool = False
    ):
        return self._forward_once(x, profile, visualize)

    def _forward_once(
        self, x: torch.Tensor, profile: bool = False, visualize: bool = False
    ):
        mef_stem = getattr(self, "mef_stem", None)
        mef_scene_enc = getattr(self, "mef_scene_enc", None)
        mef_ibn = getattr(self, "mef_ibn", None)
        mef_lora = getattr(self, "mef_lora", None)
        mef_dysample = getattr(self, "mef_dysample", None)
        mef_c2psa = getattr(self, "mef_c2psa", None)
        mef_p2 = getattr(self, "mef_p2", None)
        mef_pan = getattr(self, "mef_pan", None)
        mef_gd_low = getattr(self, "mef_gd_low", None)
        mef_gd_high = getattr(self, "mef_gd_high", None)

        p2_src_idx = int(getattr(self, "_mef_p2_src_idx", 2))
        b3_src_idx = int(getattr(self, "_mef_b3_src_idx", 4))
        b4_src_idx = int(getattr(self, "_mef_b4_src_idx", 6))
        b5_src_idx = int(getattr(self, "_mef_b5_src_idx", 10))
        f4_src_idx = int(getattr(self, "_mef_f4_src_idx", 13))
        neck_idx = getattr(self, "_mef_neck_idx", ())
        need_cues = any(
            mod is not None
            for mod in (mef_stem, mef_ibn, mef_lora, mef_c2psa, mef_p2, mef_pan, mef_gd_low, mef_gd_high)
        )

        raw_x: Optional[torch.Tensor] = x if need_cues else None
        mef_meta: Optional[dict] = None
        valid_mask: Optional[torch.Tensor] = None
        z_emb: Optional[torch.Tensor] = None
        mef_cues: Optional[torch.Tensor] = None
        p2_hdr: Optional[torch.Tensor] = None
        z_mef_80: Optional[torch.Tensor] = None
        pan_p20: Optional[torch.Tensor] = None
        g_low: Optional[torch.Tensor] = None
        b4_low: Optional[torch.Tensor] = None
        b5_low: Optional[torch.Tensor] = None
        g_high: Optional[torch.Tensor] = None

        if mef_stem is not None:
            x, mef_meta = mef_stem.build_brackets(raw_x)
            valid_mask = mef_meta["valid_mask"]
            if mef_scene_enc is not None:
                z_emb = mef_scene_enc(mef_meta["z_scene"].to(dtype=raw_x.dtype))
        elif need_cues and raw_x is not None:
            valid_mask, z_scene, mef_cues = build_fallback_mef_cues(raw_x)
            if mef_scene_enc is not None:
                z_emb = mef_scene_enc(z_scene.to(dtype=raw_x.dtype))

        y = []
        for m in self.model:
            if m.f != -1:
                x = (
                    y[m.f]
                    if isinstance(m.f, int)
                    else [x if j == -1 else y[j] for j in m.f]
                )

            key = str(m.i)
            if mef_dysample is not None and key in mef_dysample:
                x = mef_dysample[key](x)
            elif isinstance(m, C2PSA) and mef_c2psa is not None and mef_cues is not None:
                x = mef_c2psa(m, x, mef_cues, raw_img=raw_x)
            elif mef_lora is not None and key in mef_lora and z_emb is not None:
                x = m(x) + mef_lora[key](x, z_emb)
            else:
                x = m(x)

            if m.i == p2_src_idx:
                if mef_stem is not None and mef_meta is not None:
                    x, mef_cues = mef_stem.fuse_p2(x, mef_meta)
                if mef_ibn is not None and key in mef_ibn and mef_cues is not None and valid_mask is not None:
                    x = mef_ibn[key](x, mef_cues, valid_mask)
                p2_hdr = x
            elif mef_ibn is not None and key in mef_ibn and mef_cues is not None and valid_mask is not None:
                x = mef_ibn[key](x, mef_cues, valid_mask)

            if m.i == b5_src_idx and mef_gd_low is not None and p2_hdr is not None and mef_cues is not None:
                g_low, b4_low, b5_low = mef_gd_low.gather(p2_hdr, y[b3_src_idx], y[b4_src_idx], x, mef_cues)

            if m.i == f4_src_idx and mef_gd_low is not None and g_low is not None and mef_cues is not None:
                x = mef_gd_low.inject_f4(x, g_low, mef_cues)

            if len(neck_idx) == 3:
                if m.i == neck_idx[0]:
                    if mef_gd_low is not None and g_low is not None and mef_cues is not None:
                        x = mef_gd_low.inject_n3(x, g_low, mef_cues)
                        if mef_gd_high is not None and b5_low is not None:
                            g_high = mef_gd_high.gather_and_reason(
                                x, y[f4_src_idx], b5_low, mef_cues, z_emb=z_emb
                            )
                    elif mef_p2 is not None and p2_hdr is not None and mef_cues is not None:
                        x, z_mef_80 = mef_p2(x, p2_hdr, mef_cues)
                elif m.i == neck_idx[1]:
                    if (
                        mef_gd_high is not None
                        and g_high is not None
                        and g_low is not None
                        and b4_low is not None
                        and mef_cues is not None
                    ):
                        x = mef_gd_high.inject_n4(x, g_high, g_low, b4_low, mef_cues)
                    elif mef_pan is not None and mef_cues is not None:
                        pan_p40, pan_p20 = mef_pan.build_n4_n5(z_mef_80, mef_cues, x.dtype)
                        x = mef_pan.fuse_n4(x, pan_p40, mef_cues)
                elif m.i == neck_idx[2]:
                    if (
                        mef_gd_high is not None
                        and g_high is not None
                        and b5_low is not None
                        and mef_cues is not None
                    ):
                        x = mef_gd_high.inject_n5(x, g_high, b5_low, mef_cues)
                    elif mef_pan is not None and pan_p20 is not None and mef_cues is not None:
                        x = mef_pan.fuse_n5(x, pan_p20, mef_cues)

            y.append(x if m.i in self.save else None)
        return x

    def fuse(self):
        """Fuse Conv2d() and BatchNorm2d() layers across the model for faster inference."""
        for m in self.model.modules():
            if isinstance(m, Conv2) and hasattr(m, "cv2"):
                m.fuse_convs()
            if isinstance(m, (Conv, DWConv)) and hasattr(m, "bn"):
                m.conv = fuse_conv_and_bn(m.conv, m.bn)
                delattr(m, "bn")
                m.forward = m.forward_fuse
            if isinstance(m, Detect):
                m.fuse()
        return self

    def info(self, verbose: bool = False, img_size: int = 640) -> Tuple[int, int, int, float]:
        n_p = sum(x.numel() for x in self.parameters())
        n_g = sum(x.numel() for x in self.parameters() if x.requires_grad)
        n_l = len(list(self.modules()))
        if verbose:
            print(f"{'layer':>5} {'name':>40} {'gradient':>9} {'parameters':>12} {'shape':>20}")
            for i, (name, p) in enumerate(self.named_parameters()):
                print(
                    f"{i:>5g} {name:>40} {str(p.requires_grad):>9} {p.numel():>12g} {str(list(p.shape)):>20}"
                )
        return n_l, n_p, n_g, 0.0

    def _apply(self, fn):
        self = super()._apply(fn)
        m = self.model[-1] if hasattr(self, "model") else None
        if isinstance(m, Detect):
            m.stride = fn(m.stride)
            m.anchors = fn(m.anchors)
            m.strides = fn(m.strides)
        return self


class DetectionModel(BaseModel):
    """
    YOLOv11 Detection Model.
    Can be initialized from:
      - A variant name: 'yolov11n'/'yolo11n', 'yolov11s'/'yolo11s', 'm', 'l', 'x'
      - A YAML file path: e.g. 'net/Yolov11/configs/yolov11s.yaml'
      - A configuration dictionary.
    """

    @staticmethod
    def _load_yaml_file(path: Union[str, Path]) -> Dict[str, Any]:
        """Load a YOLO YAML config with a pure-stdlib fallback if PyYAML is unavailable."""
        try:
            import yaml

            with open(path, encoding="utf-8") as f:
                return yaml.safe_load(f)
        except ImportError:
            text = Path(path).read_text(encoding="utf-8")
            data: Dict[str, Any] = {}
            section: Optional[str] = None
            for raw_line in text.splitlines():
                line = raw_line.split("#", 1)[0].strip()
                if not line:
                    continue
                if line.endswith(":") and not line.startswith("-"):
                    section = line[:-1].strip()
                    data[section] = [] if section in {"backbone", "head"} else {}
                elif line.startswith("-") and section in {"backbone", "head"}:
                    data[section].append(ast.literal_eval(line[1:].strip()))
                elif ":" in line:
                    k, v = [p.strip() for p in line.split(":", 1)]
                    try:
                        val = ast.literal_eval(v)
                    except (ValueError, SyntaxError):
                        val = v.strip("'\"")
                    if section == "scales" and isinstance(data.get("scales"), dict):
                        data["scales"][k] = val
                    else:
                        data[k] = val
                        section = None
            return data

    def __init__(
        self,
        cfg: Union[str, Path, Dict[str, Any]] = "yolov11s",
        ch: int = 3,
        nc: Optional[int] = None,
        use_mef_stem: bool = False,
        use_ibn_lora: bool = False,
        use_dysample: bool = False,
        use_mef_c2psa: bool = False,
        use_mef_p2_pan: bool = False,
        use_mef_gdneck: bool = False,
        mef_alpha_init: float = 0.1,
        mef_lora_rank: int = 24,
    ):
        super().__init__()
        if isinstance(cfg, dict):
            self.yaml = copy.deepcopy(cfg)
        elif (
            isinstance(cfg, (str, Path))
            and Path(cfg).suffix in {".yaml", ".yml"}
            and Path(cfg).exists()
        ):
            self.yaml_file = Path(cfg).name
            self.yaml = self._load_yaml_file(cfg)
            if "scale" not in self.yaml:
                for s in ("n", "s", "m", "l", "x"):
                    if f"yolo11{s}" in self.yaml_file.lower() or f"yolov11{s}" in self.yaml_file.lower():
                        self.yaml["scale"] = s
                        break
        else:
            cfg_str = str(cfg).lower().replace(".yaml", "").replace(".yml", "")
            variant = cfg_str.replace("yolov11", "").replace("yolo11", "")
            config_file = Path(__file__).parent / "configs" / f"yolov11{variant}.yaml"
            if config_file.exists():
                try:
                    self.yaml = self._load_yaml_file(config_file)
                    if "scale" not in self.yaml:
                        self.yaml["scale"] = variant
                except Exception:
                    self.yaml = get_yolov11_cfg_dict(cfg_str, nc=nc or 80)
            else:
                self.yaml = get_yolov11_cfg_dict(cfg_str, nc=nc or 80)

        ch = self.yaml["ch"] = self.yaml.get("ch", ch)
        if nc and nc != self.yaml["nc"]:
            self.yaml["nc"] = nc

        self.model, self.save = parse_model(copy.deepcopy(self.yaml), ch=ch)
        eff_p2_pan = bool(use_mef_p2_pan) and not bool(use_mef_gdneck)
        self.mef_cfg: Dict[str, Any] = {
            "use_mef_stem": bool(use_mef_stem),
            "use_ibn_lora": bool(use_ibn_lora),
            "use_dysample": bool(use_dysample),
            "use_mef_c2psa": bool(use_mef_c2psa),
            "use_mef_p2_pan": eff_p2_pan,
            "use_mef_gdneck": bool(use_mef_gdneck),
            "mef_alpha_init": float(mef_alpha_init),
            "mef_lora_rank": int(mef_lora_rank),
        }

        def _layer_out_ch(mod: nn.Module, fallback: int) -> int:
            if hasattr(mod, "cv2") and hasattr(mod.cv2, "conv"):
                return int(mod.cv2.conv.out_channels)
            if hasattr(mod, "conv"):
                return int(mod.conv.out_channels)
            return int(fallback)

        def _layer_in_ch(mod: nn.Module, fallback: int) -> int:
            if hasattr(mod, "cv1") and hasattr(mod.cv1, "conv"):
                return int(mod.cv1.conv.in_channels)
            if hasattr(mod, "conv"):
                return int(mod.conv.in_channels)
            return int(fallback)

        self._mef_p2_src_idx = 2
        self._mef_b3_src_idx = 4
        self._mef_b4_src_idx = 6
        self._mef_b5_src_idx = 10
        self._mef_f4_src_idx = 13
        p2_ch = _layer_out_ch(self.model[2], 128) if len(self.model) > 2 else 128
        p3_in = _layer_in_ch(self.model[4], 128) if len(self.model) > 4 else 128
        p3_out = _layer_out_ch(self.model[4], 256) if len(self.model) > 4 else 256
        p4_in = _layer_in_ch(self.model[6], 256) if len(self.model) > 6 else 256
        p4_out = _layer_out_ch(self.model[6], 256) if len(self.model) > 6 else 256
        p5_in = _layer_in_ch(self.model[8], 512) if len(self.model) > 8 else 512
        p5_out = _layer_out_ch(self.model[8], 512) if len(self.model) > 8 else 512
        b5_out = _layer_out_ch(self.model[10], p5_out) if len(self.model) > 10 else p5_out
        f4_out = _layer_out_ch(self.model[13], 256) if len(self.model) > 13 else 256

        # Pillar 1: Shared-Weight Multi-Exposure Feature-Space HDR Stem
        self.mef_stem: Optional[MultiExposureHDRStem] = (
            MultiExposureHDRStem(p2_channels=p2_ch) if (use_mef_stem and ch == 3) else None
        )

        # Shared Scene Context Encoder (used by Dark-DyLoRA and/or HighGDHub Transformer)
        self.mef_scene_enc: Optional[SceneContextEncoder] = (
            SceneContextEncoder(in_dim=8, embed_dim=24)
            if ((use_ibn_lora and len(self.model) > 8) or (use_mef_gdneck and len(self.model) > 13))
            else None
        )

        # Pillar 2: Inside-Backbone IBN-Res (P2, P3, P4) + Dark-DyLoRA (L4, L6, L8)
        if use_ibn_lora and len(self.model) > 8:
            self.mef_ibn: Optional[nn.ModuleDict] = nn.ModuleDict(
                {
                    "2": DomainInvariantIBNRes(p2_ch, alpha_init=0.05),
                    "4": DomainInvariantIBNRes(p3_out, alpha_init=0.05),
                    "6": DomainInvariantIBNRes(p4_out, alpha_init=0.05),
                }
            )
            self.mef_lora: Optional[nn.ModuleDict] = nn.ModuleDict(
                {
                    "4": IlluminationConditionedLoRA(p3_in, p3_out, rank=mef_lora_rank, scene_dim=24),
                    "6": IlluminationConditionedLoRA(p4_in, p4_out, rank=mef_lora_rank, scene_dim=24),
                    "8": IlluminationConditionedLoRA(p5_in, p5_out, rank=mef_lora_rank, scene_dim=24),
                }
            )
        else:
            self.mef_ibn = None
            self.mef_lora = None

        # Pillar 3: DySample2x replacing FPN nn.Upsample layers (L11 & L14)
        if use_dysample:
            dys_dict: Dict[str, nn.Module] = {}
            for idx_u, mod_u in enumerate(self.model):
                if isinstance(mod_u, nn.Upsample) and idx_u > 0:
                    prev_idx = mod_u.f if isinstance(mod_u.f, int) and mod_u.f >= 0 else idx_u - 1
                    u_ch = _layer_out_ch(self.model[prev_idx], 256)
                    dys_dict[str(idx_u)] = DySample2x(u_ch, groups=2, max_offset=0.35)
            self.mef_dysample: Optional[nn.ModuleDict] = nn.ModuleDict(dys_dict) if dys_dict else None
        else:
            self.mef_dysample = None

        # Pillar 4: Exposure-Aware Glare-Suppressing C2PSA (L10)
        c2psa_mod = next((mod for mod in self.model if isinstance(mod, C2PSA)), None)
        if use_mef_c2psa and c2psa_mod is not None:
            c2psa_ch = int(c2psa_mod.cv2.conv.out_channels)
            c2psa_heads = (
                int(c2psa_mod.m[0].attn.num_heads)
                if len(c2psa_mod.m) > 0 and hasattr(c2psa_mod.m[0], "attn")
                else max(int(c2psa_mod.c) // 64, 1)
            )
            self.mef_c2psa: Optional[ExposureAwareC2PSA] = ExposureAwareC2PSA(
                feat_ch=c2psa_ch, num_heads=c2psa_heads, alpha_init=float(mef_alpha_init)
            )
        else:
            self.mef_c2psa = None

        # Pillar 5: P2_HDR -> N3 Cross-Attention + Slim PAN N4/N5 Fusion (Detect untouched!)
        m = self.model[-1]
        if isinstance(m, Detect) and isinstance(m.f, (list, tuple)) and len(m.f) == 3:
            self._mef_neck_idx = tuple(int(i) for i in m.f)
            neck_chs = tuple(int(m.cv2[k][0].conv.in_channels) for k in range(3))
        else:
            self._mef_neck_idx = ()
            neck_chs = (128, 256, 512)

        if use_mef_gdneck and len(self._mef_neck_idx) == 3 and len(self.model) > 13:
            self.mef_p2 = None
            self.mef_pan = None
            self.mef_gd_low: Optional[LowGDHub] = LowGDHub(
                c_p2=p2_ch,
                c_b3=p3_out,
                c_b4=p4_out,
                c_b5=b5_out,
                c_f4=f4_out,
                c_n3=neck_chs[0],
                branch_ch=24,
                hub_ch=64,
                alpha_init=float(mef_alpha_init),
            )
            self.mef_gd_high: Optional[HighGDHub] = HighGDHub(
                c_n3=neck_chs[0],
                c_f4=f4_out,
                c_n4=neck_chs[1],
                c_n5=neck_chs[2],
                b5_branch_ch=24,
                low_hub_ch=64,
                high_ch=48,
                branch_ch=24,
                scene_dim=24,
                alpha_init=float(mef_alpha_init),
            )
        elif eff_p2_pan and len(self._mef_neck_idx) == 3:
            self.mef_gd_low = None
            self.mef_gd_high = None
            self.mef_p2: Optional[MEFP2N3CrossFusion] = MEFP2N3CrossFusion(
                c_n3=neck_chs[0], c_p2=p2_ch, alpha_init=float(mef_alpha_init)
            )
            self.mef_pan: Optional[SlimMEFPANFusion] = SlimMEFPANFusion(
                neck_channels=neck_chs, alpha_init=float(mef_alpha_init), has_mef_p2=True
            )
        else:
            self.mef_gd_low = None
            self.mef_gd_high = None
            self.mef_p2 = None
            self.mef_pan = None

        self.names = [str(i) for i in range(self.yaml["nc"])]
        self.inplace = self.yaml.get("inplace", True)

        # Build strides
        if isinstance(m, Detect):
            s = 256
            m.inplace = self.inplace

            def _forward(x: torch.Tensor):
                out = self.forward(x)
                if isinstance(out, tuple):
                    out = out[1]
                if "one2many" in out:
                    out = out["one2many"]
                return out["feats"]

            self.eval()
            m.training = True
            with torch.no_grad():
                m.stride = torch.tensor(
                    [s / x.shape[-2] for x in _forward(torch.zeros(1, ch, s, s))]
                )
            self.stride = m.stride
            self.train()
            m.bias_init()
        else:
            self.stride = torch.tensor([32.0])

        initialize_weights(self)
        for mod in self.modules():
            if hasattr(mod, "reset_mef_priors"):
                mod.reset_mef_priors()

    @property
    def end2end(self) -> bool:
        return getattr(self.model[-1], "end2end", False)

    @end2end.setter
    def end2end(self, value: bool) -> None:
        if isinstance(self.model[-1], Detect):
            self.model[-1].end2end = value

    def forward(
        self,
        x: torch.Tensor,
        augment: bool = False,
        profile: bool = False,
        visualize: bool = False,
    ):
        if augment:
            return self._forward_augment(x)
        return self._forward_once(x, profile, visualize)

    def _forward_augment(self, x: torch.Tensor):
        if getattr(self, "end2end", False) or type(self.model[-1]) is not Detect:
            return self._forward_once(x)
        img_size = x.shape[-2:]
        s = [1, 0.83, 0.67]
        f = [None, 3, None]
        y = []
        for si, fi in zip(s, f):
            xi = scale_img(x.flip(fi) if fi else x, si, gs=int(self.stride.max()))
            yi = self._forward_once(xi)[0]
            yi = self._descale_pred(yi, fi, si, img_size, dim=1)
            y.append(yi)
        y = self._clip_augmented(y)
        return torch.cat(y, -1), None

    @staticmethod
    def _descale_pred(
        p: torch.Tensor,
        flips: Optional[int],
        scale: float,
        img_size: Tuple[int, int],
        dim: int = 1,
    ) -> torch.Tensor:
        p[:, :4] /= scale
        x, y, wh, cls = p.split((1, 1, 2, p.shape[dim] - 4), dim)
        if flips == 2:
            y = img_size[0] - y
        elif flips == 3:
            x = img_size[1] - x
        return torch.cat((x, y, wh, cls), dim)

    def _clip_augmented(self, y: List[torch.Tensor]) -> List[torch.Tensor]:
        nl = self.model[-1].nl
        g = sum(4**x for x in range(nl))
        e = 1
        i = (y[0].shape[-1] // g) * sum(4**x for x in range(e))
        y[0] = y[0][..., :-i]
        i = (y[-1].shape[-1] // g) * sum(4 ** (nl - 1 - x) for x in range(e))
        y[-1] = y[-1][..., i:]
        return y


Model = DetectionModel


class SegmentationModel(DetectionModel):
    """YOLOv11 Segmentation Model."""

    def __init__(
        self,
        cfg: Union[str, Path, Dict[str, Any]] = "yolo11s-seg.yaml",
        ch: int = 3,
        nc: Optional[int] = None,
    ):
        super().__init__(cfg, ch, nc)


class PoseModel(DetectionModel):
    """YOLOv11 Pose Model."""

    def __init__(
        self,
        cfg: Union[str, Path, Dict[str, Any]] = "yolo11s-pose.yaml",
        ch: int = 3,
        nc: Optional[int] = None,
    ):
        super().__init__(cfg, ch, nc)


class OBBModel(DetectionModel):
    """YOLOv11 Oriented Bounding Box Model."""

    def __init__(
        self,
        cfg: Union[str, Path, Dict[str, Any]] = "yolo11s-obb.yaml",
        ch: int = 3,
        nc: Optional[int] = None,
    ):
        super().__init__(cfg, ch, nc)


class ClassificationModel(BaseModel):
    """YOLOv11 Classification Model."""

    def __init__(
        self,
        cfg: Optional[Union[str, Path, Dict[str, Any]]] = None,
        model: Optional[DetectionModel] = None,
        nc: int = 1000,
        cutoff: int = 10,
    ):
        super().__init__()
        if model is not None:
            self._from_detection_model(model, nc, cutoff)
        else:
            self.model = None
            self.nc = nc

    def _from_detection_model(self, model: DetectionModel, nc: int = 1000, cutoff: int = 10):
        model = copy.deepcopy(model)
        model.model = model.model[:cutoff]
        m = model.model[-1]
        ch = m.conv.in_channels if hasattr(m, "conv") else m.cv1.conv.in_channels
        c = Classify(ch, nc)
        c.i, c.f, c.type = m.i, m.f, "Classify"
        model.model[-1] = c
        self.model = model.model
        self.stride = model.stride
        self.save = []
        self.nc = nc


# ==================================================================================================
# 4. Explicit Modular Backbone / Neck / Head Architecture for Research
# ==================================================================================================

class YOLOv11Backbone(nn.Module):
    """
    Explicit YOLOv11 Backbone (Conv + C3k2 + SPPF + C2PSA).
    Returns multi-scale feature maps (P3/8, P4/16, P5/32).
    """

    def __init__(
        self,
        in_channels: int = 3,
        depth_multiple: float = 0.50,
        width_multiple: float = 0.50,
        max_channels: int = 1024,
        c3k_override: bool = False,
    ):
        super().__init__()
        c = lambda x: make_divisible(min(x, max_channels) * width_multiple, 8)
        d = lambda n: max(round(n * depth_multiple), 1)

        self.p2_channels = c(256)
        self.out_channels = (c(512), c(512), c(1024))
        self._last_p2: Optional[torch.Tensor] = None
        self._last_mef_cues: Optional[torch.Tensor] = None

        # Layer 0: P1/2
        self.stem = Conv(in_channels, c(64), k=3, s=2)

        # Layer 1-2: P2/4
        self.stage1 = nn.Sequential(
            Conv(c(64), c(128), k=3, s=2),
            C3k2(c(128), c(256), n=d(2), c3k=c3k_override, e=0.25),
        )

        # Layer 3-4: P3/8
        self.stage2 = nn.Sequential(
            Conv(c(256), c(256), k=3, s=2),
            C3k2(c(256), c(512), n=d(2), c3k=c3k_override, e=0.25),
        )

        # Layer 5-6: P4/16
        self.stage3 = nn.Sequential(
            Conv(c(512), c(512), k=3, s=2),
            C3k2(c(512), c(512), n=d(2), c3k=True),
        )

        # Layer 7-10: P5/32 + SPPF + C2PSA
        self.stage4 = nn.Sequential(
            Conv(c(512), c(1024), k=3, s=2),
            C3k2(c(1024), c(1024), n=d(2), c3k=True),
            SPPF(c(1024), c(1024), k=5, n=3, shortcut=False, act=True),
            C2PSA(c(1024), c(1024), n=d(2)),
        )

    def forward(
        self,
        x: torch.Tensor,
        mef_stem: Optional[MultiExposureHDRStem] = None,
        mef_scene_enc: Optional[SceneContextEncoder] = None,
        mef_ibn: Optional[nn.ModuleDict] = None,
        mef_lora: Optional[nn.ModuleDict] = None,
        mef_c2psa: Optional[ExposureAwareC2PSA] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        need_cues = any(mod is not None for mod in (mef_stem, mef_ibn, mef_lora, mef_c2psa))
        raw_x = x if need_cues else None
        mef_meta: Optional[dict] = None
        valid_mask: Optional[torch.Tensor] = None
        z_emb: Optional[torch.Tensor] = None
        mef_cues: Optional[torch.Tensor] = None

        if mef_stem is not None:
            x, mef_meta = mef_stem.build_brackets(raw_x)
            valid_mask = mef_meta["valid_mask"]
            if mef_scene_enc is not None:
                z_emb = mef_scene_enc(mef_meta["z_scene"].to(dtype=raw_x.dtype))
        elif need_cues and raw_x is not None:
            valid_mask, z_scene, mef_cues = build_fallback_mef_cues(raw_x)
            if mef_scene_enc is not None:
                z_emb = mef_scene_enc(z_scene.to(dtype=raw_x.dtype))

        x = self.stem(x)      # P1/2
        p2 = self.stage1(x)   # P2/4
        if mef_stem is not None and mef_meta is not None:
            p2, mef_cues = mef_stem.fuse_p2(p2, mef_meta)
        if mef_ibn is not None and "2" in mef_ibn and mef_cues is not None and valid_mask is not None:
            p2 = mef_ibn["2"](p2, mef_cues, valid_mask)
        self._last_p2 = p2
        self._last_mef_cues = mef_cues
        self._last_z_emb = z_emb

        s2_in = self.stage2[0](p2)
        p3 = self.stage2[1](s2_in) + (
            mef_lora["4"](s2_in, z_emb) if (mef_lora is not None and "4" in mef_lora and z_emb is not None) else 0.0
        )
        if mef_ibn is not None and "4" in mef_ibn and mef_cues is not None and valid_mask is not None:
            p3 = mef_ibn["4"](p3, mef_cues, valid_mask)

        s3_in = self.stage3[0](p3)
        p4 = self.stage3[1](s3_in) + (
            mef_lora["6"](s3_in, z_emb) if (mef_lora is not None and "6" in mef_lora and z_emb is not None) else 0.0
        )
        if mef_ibn is not None and "6" in mef_ibn and mef_cues is not None and valid_mask is not None:
            p4 = mef_ibn["6"](p4, mef_cues, valid_mask)

        s4_in = self.stage4[0](p4)
        p5 = self.stage4[1](s4_in) + (
            mef_lora["8"](s4_in, z_emb) if (mef_lora is not None and "8" in mef_lora and z_emb is not None) else 0.0
        )
        p5 = self.stage4[2](p5)
        if mef_c2psa is not None and mef_cues is not None:
            p5 = mef_c2psa(self.stage4[3], p5, mef_cues, raw_img=raw_x)
        else:
            p5 = self.stage4[3](p5)
        return p3, p4, p5


class YOLOv11Neck(nn.Module):
    """
    Explicit FPN + PAN Neck of YOLOv11 using C3k2 blocks.
    Takes (P3, P4, P5) from YOLOv11Backbone and outputs fused [N3, N4, N5].
    """

    def __init__(
        self,
        in_channels: Tuple[int, int, int] = (256, 256, 512),
        depth_multiple: float = 0.50,
        width_multiple: float = 0.50,
        max_channels: int = 1024,
        c3k_override: bool = False,
    ):
        super().__init__()
        c3, c4, c5 = in_channels
        c = lambda x: make_divisible(min(x, max_channels) * width_multiple, 8)
        d = lambda n: max(round(n * depth_multiple), 1)

        c4_fpn = c(512)
        c3_out = c(256)
        c4_out = c(512)
        c5_out = c(1024)
        self.out_channels = (c3_out, c4_out, c5_out)

        # Top-down FPN pathway
        self.upsample1 = nn.Upsample(scale_factor=2, mode="nearest")  # Layer 11
        self.c3k2_p4 = C3k2(c5 + c4, c4_fpn, n=d(2), c3k=c3k_override)  # Layer 13

        self.upsample2 = nn.Upsample(scale_factor=2, mode="nearest")  # Layer 14
        self.c3k2_p3 = C3k2(c4_fpn + c3, c3_out, n=d(2), c3k=c3k_override)  # Layer 16 (N3/8)

        # Bottom-up PAN pathway
        self.down_p3 = Conv(c3_out, c3_out, k=3, s=2)  # Layer 17
        self.c3k2_n4 = C3k2(c3_out + c4_fpn, c4_out, n=d(2), c3k=c3k_override)  # Layer 19 (N4/16)

        self.down_p4 = Conv(c4_out, c4_out, k=3, s=2)  # Layer 20
        self.c3k2_n5 = C3k2(c4_out + c5, c5_out, n=d(2), c3k=True)  # Layer 22 (N5/32)

    def forward(
        self,
        features: Tuple[torch.Tensor, torch.Tensor, torch.Tensor],
        mef_dysample: Optional[nn.ModuleDict] = None,
        mef_p2: Optional[MEFP2N3CrossFusion] = None,
        mef_pan: Optional[SlimMEFPANFusion] = None,
        mef_gd_low: Optional[LowGDHub] = None,
        mef_gd_high: Optional[HighGDHub] = None,
        p2_hdr: Optional[torch.Tensor] = None,
        mef_cues: Optional[torch.Tensor] = None,
        z_emb: Optional[torch.Tensor] = None,
    ) -> List[torch.Tensor]:
        p3, p4, p5 = features

        g_low: Optional[torch.Tensor] = None
        b4_low: Optional[torch.Tensor] = None
        b5_low: Optional[torch.Tensor] = None
        if mef_gd_low is not None and p2_hdr is not None and mef_cues is not None:
            g_low, b4_low, b5_low = mef_gd_low.gather(p2_hdr, p3, p4, p5, mef_cues)

        # Top-down FPN (with optional DySample2x replacing nearest upsampling)
        up1 = mef_dysample["11"](p5) if (mef_dysample is not None and "11" in mef_dysample) else self.upsample1(p5)
        f_p4 = self.c3k2_p4(torch.cat([up1, p4], dim=1))
        if mef_gd_low is not None and g_low is not None and mef_cues is not None:
            f_p4 = mef_gd_low.inject_f4(f_p4, g_low, mef_cues)
        up2 = mef_dysample["14"](f_p4) if (mef_dysample is not None and "14" in mef_dysample) else self.upsample2(f_p4)
        n3 = self.c3k2_p3(torch.cat([up2, p3], dim=1))

        z_mef_80: Optional[torch.Tensor] = None
        g_high: Optional[torch.Tensor] = None
        if mef_gd_low is not None and g_low is not None and mef_cues is not None:
            n3 = mef_gd_low.inject_n3(n3, g_low, mef_cues)
            if mef_gd_high is not None and b5_low is not None:
                g_high = mef_gd_high.gather_and_reason(n3, f_p4, b5_low, mef_cues, z_emb=z_emb)
        elif mef_p2 is not None and p2_hdr is not None and mef_cues is not None:
            n3, z_mef_80 = mef_p2(n3, p2_hdr, mef_cues)

        # Bottom-up PAN
        n4 = self.c3k2_n4(torch.cat([self.down_p3(n3), f_p4], dim=1))
        pan_p20: Optional[torch.Tensor] = None
        if (
            mef_gd_high is not None
            and g_high is not None
            and g_low is not None
            and b4_low is not None
            and mef_cues is not None
        ):
            n4 = mef_gd_high.inject_n4(n4, g_high, g_low, b4_low, mef_cues)
        elif mef_pan is not None and mef_cues is not None:
            pan_p40, pan_p20 = mef_pan.build_n4_n5(z_mef_80, mef_cues, n4.dtype)
            n4 = mef_pan.fuse_n4(n4, pan_p40, mef_cues)

        n5 = self.c3k2_n5(torch.cat([self.down_p4(n4), p5], dim=1))
        if (
            mef_gd_high is not None
            and g_high is not None
            and b5_low is not None
            and mef_cues is not None
        ):
            n5 = mef_gd_high.inject_n5(n5, g_high, b5_low, mef_cues)
        elif mef_pan is not None and pan_p20 is not None and mef_cues is not None:
            n5 = mef_pan.fuse_n5(n5, pan_p20, mef_cues)

        return [n3, n4, n5]


class YOLOv11(nn.Module):
    """
    Modular Backbone + Neck + Head YOLOv11 Model.
    Designed for easy customization in Low-Light Object Detection (e.g., inserting
    low-light enhancement or feature alignment blocks before/inside the backbone or neck).
    """

    def __init__(
        self,
        num_classes: int = 80,
        variant: str = "s",
        in_channels: int = 3,
        reg_max: int = 16,
        end2end: bool = False,
        inplace: bool = True,
        use_mef_stem: bool = False,
        use_ibn_lora: bool = False,
        use_dysample: bool = False,
        use_mef_c2psa: bool = False,
        use_mef_p2_pan: bool = False,
        use_mef_gdneck: bool = False,
        mef_alpha_init: float = 0.1,
        mef_lora_rank: int = 24,
    ):
        super().__init__()
        variant = variant.lower().replace("yolov11", "").replace("yolo11", "")
        if variant not in YOLOV11_SCALES:
            raise ValueError(
                f"Unsupported YOLOv11 variant '{variant}'. Choose from {list(YOLOV11_SCALES.keys())}."
            )
        depth_multiple, width_multiple, max_channels = YOLOV11_SCALES[variant]
        c3k_override = variant in {"m", "l", "x"}

        self.num_classes = num_classes
        self.variant = variant
        self.names = [str(i) for i in range(num_classes)]
        self.inplace = inplace
        eff_p2_pan = bool(use_mef_p2_pan) and not bool(use_mef_gdneck)
        self.mef_cfg: Dict[str, Any] = {
            "use_mef_stem": bool(use_mef_stem),
            "use_ibn_lora": bool(use_ibn_lora),
            "use_dysample": bool(use_dysample),
            "use_mef_c2psa": bool(use_mef_c2psa),
            "use_mef_p2_pan": eff_p2_pan,
            "use_mef_gdneck": bool(use_mef_gdneck),
            "mef_alpha_init": float(mef_alpha_init),
            "mef_lora_rank": int(mef_lora_rank),
        }

        self.backbone = YOLOv11Backbone(
            in_channels=in_channels,
            depth_multiple=depth_multiple,
            width_multiple=width_multiple,
            max_channels=max_channels,
            c3k_override=c3k_override,
        )
        self.neck = YOLOv11Neck(
            in_channels=self.backbone.out_channels,
            depth_multiple=depth_multiple,
            width_multiple=width_multiple,
            max_channels=max_channels,
            c3k_override=c3k_override,
        )
        self.head = Detect(
            nc=num_classes,
            reg_max=reg_max,
            end2end=end2end,
            ch=self.neck.out_channels,
        )

        p2_ch = self.backbone.p2_channels
        p3_out, p4_out, p5_out = self.backbone.out_channels
        p3_in = int(self.backbone.stage2[1].cv1.conv.in_channels)
        p4_in = int(self.backbone.stage3[1].cv1.conv.in_channels)
        p5_in = int(self.backbone.stage4[1].cv1.conv.in_channels)

        self.mef_stem: Optional[MultiExposureHDRStem] = (
            MultiExposureHDRStem(p2_channels=p2_ch) if (use_mef_stem and in_channels == 3) else None
        )
        self.mef_scene_enc: Optional[SceneContextEncoder] = (
            SceneContextEncoder(in_dim=8, embed_dim=24) if (use_ibn_lora or use_mef_gdneck) else None
        )
        if use_ibn_lora:
            self.mef_ibn: Optional[nn.ModuleDict] = nn.ModuleDict(
                {
                    "2": DomainInvariantIBNRes(p2_ch, alpha_init=0.05),
                    "4": DomainInvariantIBNRes(p3_out, alpha_init=0.05),
                    "6": DomainInvariantIBNRes(p4_out, alpha_init=0.05),
                }
            )
            self.mef_lora: Optional[nn.ModuleDict] = nn.ModuleDict(
                {
                    "4": IlluminationConditionedLoRA(p3_in, p3_out, rank=mef_lora_rank, scene_dim=24),
                    "6": IlluminationConditionedLoRA(p4_in, p4_out, rank=mef_lora_rank, scene_dim=24),
                    "8": IlluminationConditionedLoRA(p5_in, p5_out, rank=mef_lora_rank, scene_dim=24),
                }
            )
        else:
            self.mef_ibn = None
            self.mef_lora = None

        self.mef_dysample: Optional[nn.ModuleDict] = (
            nn.ModuleDict(
                {
                    "11": DySample2x(p5_out, groups=2, max_offset=0.35),
                    "14": DySample2x(self.neck.out_channels[1], groups=2, max_offset=0.35),
                }
            )
            if use_dysample
            else None
        )
        c2psa_mod = self.backbone.stage4[3]
        c2psa_heads = (
            int(c2psa_mod.m[0].attn.num_heads)
            if len(c2psa_mod.m) > 0 and hasattr(c2psa_mod.m[0], "attn")
            else max(int(c2psa_mod.c) // 64, 1)
        )
        self.mef_c2psa: Optional[ExposureAwareC2PSA] = (
            ExposureAwareC2PSA(feat_ch=p5_out, num_heads=c2psa_heads, alpha_init=float(mef_alpha_init))
            if use_mef_c2psa
            else None
        )
        if use_mef_gdneck:
            self.mef_p2 = None
            self.mef_pan = None
            c_f4_mod = int(self.neck.c3k2_p4.cv2.conv.out_channels)
            self.mef_gd_low: Optional[LowGDHub] = LowGDHub(
                c_p2=p2_ch,
                c_b3=p3_out,
                c_b4=p4_out,
                c_b5=p5_out,
                c_f4=c_f4_mod,
                c_n3=self.neck.out_channels[0],
                branch_ch=24,
                hub_ch=64,
                alpha_init=float(mef_alpha_init),
            )
            self.mef_gd_high: Optional[HighGDHub] = HighGDHub(
                c_n3=self.neck.out_channels[0],
                c_f4=c_f4_mod,
                c_n4=self.neck.out_channels[1],
                c_n5=self.neck.out_channels[2],
                b5_branch_ch=24,
                low_hub_ch=64,
                high_ch=48,
                branch_ch=24,
                scene_dim=24,
                alpha_init=float(mef_alpha_init),
            )
        else:
            self.mef_gd_low = None
            self.mef_gd_high = None
            self.mef_p2: Optional[MEFP2N3CrossFusion] = (
                MEFP2N3CrossFusion(c_n3=self.neck.out_channels[0], c_p2=p2_ch, alpha_init=float(mef_alpha_init))
                if eff_p2_pan
                else None
            )
            self.mef_pan: Optional[SlimMEFPANFusion] = (
                SlimMEFPANFusion(neck_channels=self.neck.out_channels, alpha_init=float(mef_alpha_init), has_mef_p2=True)
                if eff_p2_pan
                else None
            )

        # Build strides & initialize head biases
        s = 256
        self.head.inplace = inplace
        self.eval()
        self.head.training = True
        with torch.no_grad():
            dummy_out = self.forward(torch.zeros(1, in_channels, s, s))
            feats = dummy_out["one2many"]["feats"] if "one2many" in dummy_out else dummy_out["feats"]
            self.stride = torch.tensor([s / x.shape[-2] for x in feats])
        self.head.stride = self.stride
        self.train()
        self.head.bias_init()
        initialize_weights(self)
        for mod in self.modules():
            if hasattr(mod, "reset_mef_priors"):
                mod.reset_mef_priors()

    @property
    def end2end(self) -> bool:
        return getattr(self.head, "end2end", False)

    @end2end.setter
    def end2end(self, value: bool) -> None:
        self.head.end2end = value

    def extract_features(
        self, x: torch.Tensor
    ) -> Tuple[Tuple[torch.Tensor, ...], List[torch.Tensor]]:
        backbone_feats = self.backbone(
            x,
            mef_stem=self.mef_stem,
            mef_scene_enc=self.mef_scene_enc,
            mef_ibn=self.mef_ibn,
            mef_lora=self.mef_lora,
            mef_c2psa=self.mef_c2psa,
        )
        mef_cues = self.backbone._last_mef_cues
        z_emb = getattr(self.backbone, "_last_z_emb", None)
        if mef_cues is None and (
            self.mef_p2 is not None
            or self.mef_pan is not None
            or self.mef_gd_low is not None
            or self.mef_gd_high is not None
        ):
            _, z_scene, mef_cues = build_fallback_mef_cues(x)
            if z_emb is None and self.mef_scene_enc is not None:
                z_emb = self.mef_scene_enc(z_scene.to(dtype=x.dtype))
        neck_feats = self.neck(
            backbone_feats,
            mef_dysample=self.mef_dysample,
            mef_p2=self.mef_p2,
            mef_pan=self.mef_pan,
            mef_gd_low=self.mef_gd_low,
            mef_gd_high=self.mef_gd_high,
            p2_hdr=self.backbone._last_p2,
            mef_cues=mef_cues,
            z_emb=z_emb,
        )
        self.backbone._last_p2 = None
        self.backbone._last_mef_cues = None
        self.backbone._last_z_emb = None
        return backbone_feats, neck_feats

    def forward(self, x: torch.Tensor):
        _, neck_feats = self.extract_features(x)
        return self.head(neck_feats)

    def fuse(self):
        for m in self.modules():
            if isinstance(m, Conv2) and hasattr(m, "cv2"):
                m.fuse_convs()
            if isinstance(m, (Conv, DWConv)) and hasattr(m, "bn"):
                m.conv = fuse_conv_and_bn(m.conv, m.bn)
                delattr(m, "bn")
                m.forward = m.forward_fuse
            if isinstance(m, Detect):
                m.fuse()
        return self

    def _apply(self, fn):
        self = super()._apply(fn)
        m = self.head
        m.stride = fn(m.stride)
        self.stride = m.stride
        m.anchors = fn(m.anchors)
        m.strides = fn(m.strides)
        return self


# ==================================================================================================
# 5. Model Factory Functions
# ==================================================================================================

def yolov11n(
    num_classes: int = 80,
    in_channels: int = 3,
    modular: bool = False,
    **kwargs,
) -> Union[DetectionModel, YOLOv11]:
    """Build YOLOv11-Nano (~2.6M params)."""
    if modular:
        return YOLOv11(num_classes=num_classes, variant="n", in_channels=in_channels, **kwargs)
    return DetectionModel(cfg="yolov11n", ch=in_channels, nc=num_classes, **kwargs)


def yolov11s(
    num_classes: int = 80,
    in_channels: int = 3,
    modular: bool = False,
    **kwargs,
) -> Union[DetectionModel, YOLOv11]:
    """Build YOLOv11-Small (~9.5M params)."""
    if modular:
        return YOLOv11(num_classes=num_classes, variant="s", in_channels=in_channels, **kwargs)
    return DetectionModel(cfg="yolov11s", ch=in_channels, nc=num_classes, **kwargs)


def yolov11m(
    num_classes: int = 80,
    in_channels: int = 3,
    modular: bool = False,
    **kwargs,
) -> Union[DetectionModel, YOLOv11]:
    """Build YOLOv11-Medium (~20.1M params)."""
    if modular:
        return YOLOv11(num_classes=num_classes, variant="m", in_channels=in_channels, **kwargs)
    return DetectionModel(cfg="yolov11m", ch=in_channels, nc=num_classes, **kwargs)


def yolov11l(
    num_classes: int = 80,
    in_channels: int = 3,
    modular: bool = False,
    **kwargs,
) -> Union[DetectionModel, YOLOv11]:
    """Build YOLOv11-Large (~25.4M params)."""
    if modular:
        return YOLOv11(num_classes=num_classes, variant="l", in_channels=in_channels, **kwargs)
    return DetectionModel(cfg="yolov11l", ch=in_channels, nc=num_classes, **kwargs)


def yolov11x(
    num_classes: int = 80,
    in_channels: int = 3,
    modular: bool = False,
    **kwargs,
) -> Union[DetectionModel, YOLOv11]:
    """Build YOLOv11-XLarge (~57.0M params)."""
    if modular:
        return YOLOv11(num_classes=num_classes, variant="x", in_channels=in_channels, **kwargs)
    return DetectionModel(cfg="yolov11x", ch=in_channels, nc=num_classes, **kwargs)


# Official Ultralytics naming aliases (yolo11n/s/m/l/x)
yolo11n = yolov11n
yolo11s = yolov11s
yolo11m = yolov11m
yolo11l = yolov11l
yolo11x = yolov11x
