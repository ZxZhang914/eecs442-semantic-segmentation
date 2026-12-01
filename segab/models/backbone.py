"""ImageNet-pretrained ResNet-50 adapted for dense prediction (shared by ALL four configs).

Following Yu & Koltun (2016) Sec. 4 (and DeepLab), the striding of the last stages is
removed and subsequent convolutions are dilated, so the deepest features stay at
output stride (OS) 8 instead of 32:

    stage    stride   dilation   channels
    stem       2         1          64     (conv1/bn1/relu, before maxpool)
    layer1     4         1         256
    layer2     8         1         512
    layer3     8         2        1024
    layer4     8         4        2048

The forward returns every stage so the skip-connection decoder can tap the
higher-resolution ones (stem, layer1).
"""
from __future__ import annotations

import torch.nn as nn
from torchvision.models import ResNet50_Weights, resnet50

FEATURE_CHANNELS = {"stem": 64, "layer1": 256, "layer2": 512, "layer3": 1024, "layer4": 2048}
FEATURE_STRIDES_OS8 = {"stem": 2, "layer1": 4, "layer2": 8, "layer3": 8, "layer4": 8}

_WEIGHTS = {
    None: None,
    "none": None,
    "imagenet1k_v1": ResNet50_Weights.IMAGENET1K_V1,
    "imagenet1k_v2": ResNet50_Weights.IMAGENET1K_V2,
}


class DilatedResNet50(nn.Module):
    def __init__(self, pretrained: str | None = "imagenet1k_v1", output_stride: int = 8):
        super().__init__()
        if output_stride == 8:
            replace = [False, True, True]
        elif output_stride == 16:
            replace = [False, False, True]
        else:
            raise ValueError("output_stride must be 8 or 16")
        net = resnet50(weights=_WEIGHTS[pretrained], replace_stride_with_dilation=replace)
        self.stem = nn.Sequential(net.conv1, net.bn1, net.relu)
        self.maxpool = net.maxpool
        self.layer1, self.layer2, self.layer3, self.layer4 = net.layer1, net.layer2, net.layer3, net.layer4
        self.output_stride = output_stride

    def forward(self, x):
        feats = {}
        x = self.stem(x)
        feats["stem"] = x
        x = self.layer1(self.maxpool(x))
        feats["layer1"] = x
        x = self.layer2(x)
        feats["layer2"] = x
        x = self.layer3(x)
        feats["layer3"] = x
        x = self.layer4(x)
        feats["layer4"] = x
        return feats
