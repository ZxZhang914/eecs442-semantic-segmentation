"""U-Net-style skip-connection decoder (the second switchable component).

Starting from the (optionally context-enhanced) OS-8 features, each stage
  1. bilinearly upsamples to the resolution of the next higher-resolution encoder stage,
  2. concatenates that encoder feature after a 1x1 reduction (so low-level features do
     not swamp the semantic ones, as in DeepLabv3+ / U-Net),
  3. fuses with two 3x3 conv-BN-ReLU blocks.

Default taps: layer1 (stride 4) then stem (stride 2). Only encoder stages with HIGHER
resolution than the deep features are used — that is what "skip connection" means here.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from .backbone import FEATURE_CHANNELS


def conv_bn_relu(cin, cout, k=3):
    return nn.Sequential(
        nn.Conv2d(cin, cout, k, padding=k // 2, bias=False),
        nn.BatchNorm2d(cout),
        nn.ReLU(inplace=True),
    )


class SkipStage(nn.Module):
    def __init__(self, in_ch, skip_ch, skip_reduced, out_ch):
        super().__init__()
        self.reduce = conv_bn_relu(skip_ch, skip_reduced, k=1)
        self.fuse = nn.Sequential(conv_bn_relu(in_ch + skip_reduced, out_ch),
                                  conv_bn_relu(out_ch, out_ch))

    def forward(self, x, skip):
        x = F.interpolate(x, size=skip.shape[-2:], mode="bilinear", align_corners=False)
        return self.fuse(torch.cat([x, self.reduce(skip)], dim=1))


class SkipDecoder(nn.Module):
    def __init__(self, in_channels: int, levels=("layer1", "stem"),
                 reduced=(48, 32), channels=(256, 128)):
        super().__init__()
        assert len(levels) == len(reduced) == len(channels)
        self.levels = list(levels)
        stages, c = [], in_channels
        for lvl, r, o in zip(levels, reduced, channels):
            stages.append(SkipStage(c, FEATURE_CHANNELS[lvl], r, o))
            c = o
        self.stages = nn.ModuleList(stages)
        self.out_channels = c

    def forward(self, x, feats: dict):
        for lvl, stage in zip(self.levels, self.stages):
            x = stage(x, feats[lvl])
        return x
