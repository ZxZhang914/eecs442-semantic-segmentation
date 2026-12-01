"""Multi-scale context module of Yu & Koltun, ICLR 2016 (arXiv:1511.07122), Sec. 3 / Table 1.

Basic form: C channels in -> C channels out, a "rectangular prism" of 3x3 convolutions
with exponentially increasing dilation (1, 1, 2, 4, 8, 16, 1), each followed by
max(., 0), then a final 1x1 conv (no truncation). Identity initialisation (Eq. 4):

    k_b(t, a) = 1[t = 0] * 1[a = b]

so at init the module passes its input straight through and backprop learns to
exploit the added context.

Paper vs. us: the paper places the module on C = 21 class-score maps at 64x64.
Per the proposal we place it on *projected deep features* (C = proj channels) and
adapt the dilation schedule to the feature-map resolution (`auto_dilations`).
"""
from __future__ import annotations

import torch
import torch.nn as nn


def auto_dilations(feat_size: int) -> list[int]:
    """Dilation schedule adapted to feature-map size.

    Rule: [1, 1, 2, 4, ..., r_max, 1] with r_max the largest power of two <= feat_size / 4.
    For the paper's 64x64 front-end this gives exactly (1, 1, 2, 4, 8, 16, 1)
    (receptive field 67 > 64); exponential growth stops once the receptive field
    covers the whole map.
    """
    r_max = 1
    while r_max * 2 <= feat_size / 4:
        r_max *= 2
    rates = [1, 1]
    r = 2
    while r <= r_max:
        rates.append(r)
        r *= 2
    rates.append(1)
    return rates


def receptive_field(dilations: list[int], k: int = 3) -> int:
    return 1 + sum((k - 1) * d for d in dilations)


def identity_init_(conv: nn.Conv2d):
    """Eq. (4): centre tap = identity over channels, everything else 0."""
    out_c, in_c, kh, kw = conv.weight.shape
    assert out_c == in_c, "identity init needs C_in == C_out (basic context module)"
    with torch.no_grad():
        conv.weight.zero_()
        idx = torch.arange(out_c)
        conv.weight[idx, idx, kh // 2, kw // 2] = 1.0
        if conv.bias is not None:
            conv.bias.zero_()


class ContextModule(nn.Module):
    """residual=False: the paper's plain stack, identity-initialised (Eq. 4).
    residual=True : y = x + g(x), g = the same dilated stack (with `norm`), whose final 1x1 conv is
                    zero-initialised -> the module is exactly the identity at init (the purpose of
                    Eq. 4), while gradients to the shared trunk bypass the stack."""

    def __init__(self, channels: int, dilations: list[int], init: str = "identity",
                 norm: str = "none", residual: bool = False):
        super().__init__()
        self.residual = residual
        layers = []
        for d in dilations:
            conv = nn.Conv2d(channels, channels, 3, padding=d, dilation=d, bias=(norm == "none"))
            layers.append(conv)
            if norm == "bn":
                layers.append(nn.BatchNorm2d(channels))
            layers.append(nn.ReLU(inplace=True))
        layers.append(nn.Conv2d(channels, channels, 1, bias=True))  # final 1x1, no truncation
        self.body = nn.Sequential(*layers)
        self.dilations = list(dilations)

        for m in self.body.modules():
            if isinstance(m, nn.Conv2d):
                if init == "identity":
                    identity_init_(m)
                elif init == "kaiming":
                    nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
                    if m.bias is not None:
                        nn.init.zeros_(m.bias)
                else:
                    raise ValueError(init)
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)
        if residual:  # g(x) = 0 at init
            nn.init.zeros_(self.body[-1].weight)
            nn.init.zeros_(self.body[-1].bias)

    def forward(self, x):
        return x + self.body(x) if self.residual else self.body(x)

    def extra_repr(self):
        return (f"dilations={self.dilations}, receptive_field={receptive_field(self.dilations)}, "
                f"residual={self.residual}")
