"""The single model class behind all four ablation cells.

    image -> DilatedResNet50 (OS 8) -> proj (1x1, 2048->C) -> [ContextModule] -> [SkipDecoder]
          -> head (3x3 conv-BN-ReLU, dropout, 1x1 classifier) -> bilinear upsample to input size

                       | use_context = False   | use_context = True
    -------------------+-----------------------+---------------------
    use_skip = False   | baseline              | context
    use_skip = True    | skip                  | combined

Everything outside the brackets (backbone, projection, head, loss, recipe) is shared.
"""
from __future__ import annotations

import torch.nn as nn
import torch.nn.functional as F

from .backbone import FEATURE_CHANNELS, DilatedResNet50
from .context import ContextModule, auto_dilations
from .decoder import SkipDecoder, conv_bn_relu


class PredictionHead(nn.Module):
    def __init__(self, in_ch, mid_ch, num_classes, dropout=0.1):
        super().__init__()
        self.conv = conv_bn_relu(in_ch, mid_ch)
        self.drop = nn.Dropout2d(dropout)
        self.cls = nn.Conv2d(mid_ch, num_classes, 1)

    def forward(self, x):
        return self.cls(self.drop(self.conv(x)))


class Segmentor(nn.Module):
    def __init__(self, num_classes=21, pretrained="imagenet1k_v1", output_stride=8,
                 proj_channels=256, use_context=False, context_cfg=None,
                 use_skip=False, skip_cfg=None, head_channels=256, head_dropout=0.1,
                 crop_size=512):
        super().__init__()
        self.use_context, self.use_skip = use_context, use_skip
        self.backbone = DilatedResNet50(pretrained, output_stride)
        self.proj = conv_bn_relu(FEATURE_CHANNELS["layer4"], proj_channels, k=1)

        self.context = None
        if use_context:
            cc = dict(context_cfg or {})
            dil = cc.get("dilations", "auto")
            if dil == "auto":
                dil = auto_dilations(crop_size // output_stride)
            self.context = ContextModule(proj_channels, dil, init=cc.get("init", "identity"),
                                         norm=cc.get("norm", "none"),
                                         residual=cc.get("residual", False))

        self.decoder = None
        head_in = proj_channels
        if use_skip:
            sc = dict(skip_cfg or {})
            self.decoder = SkipDecoder(proj_channels,
                                       levels=sc.get("levels", ["layer1", "stem"]),
                                       reduced=sc.get("reduced", [48, 32]),
                                       channels=sc.get("channels", [256, 128]))
            head_in = self.decoder.out_channels

        self.head = PredictionHead(head_in, head_channels, num_classes, head_dropout)

    def forward(self, x, return_features=False):
        size = x.shape[-2:]
        feats = self.backbone(x)
        y = self.proj(feats["layer4"])
        if self.context is not None:
            y = self.context(y)
        if self.decoder is not None:
            y = self.decoder(y, feats)
        logits = F.interpolate(self.head(y), size=size, mode="bilinear", align_corners=False)
        if return_features:
            return logits, y
        return logits

    def param_groups(self):
        """Named parameter groups -> per-group LR multipliers (see optim.lr_mult in config)."""
        return {name: list(m.parameters())
                for name, m in [("backbone", self.backbone), ("proj", self.proj),
                                ("context", self.context), ("decoder", self.decoder),
                                ("head", self.head)] if m is not None}


def build_model(cfg) -> Segmentor:
    m = cfg.model
    return Segmentor(
        num_classes=cfg.data.num_classes,
        pretrained=m.get("pretrained", "imagenet1k_v1"),
        output_stride=m.get("output_stride", 8),
        proj_channels=m.get("proj_channels", 256),
        use_context=m.get("use_context", False),
        context_cfg=m.get("context", {}),
        use_skip=m.get("use_skip", False),
        skip_cfg=m.get("skip", {}),
        head_channels=m.get("head_channels", 256),
        head_dropout=m.get("head_dropout", 0.1),
        crop_size=cfg.data.crop_size,
    )
