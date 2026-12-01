"""Joint image/label transforms (PIL in, tensors out). Labels use 255 = ignore."""
from __future__ import annotations

import random

import numpy as np
import torch
from PIL import Image

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
IGNORE = 255


def to_tensor_normalize(img: Image.Image) -> torch.Tensor:
    x = torch.from_numpy(np.asarray(img, dtype=np.float32) / 255.0).permute(2, 0, 1)
    mean = torch.tensor(IMAGENET_MEAN).view(3, 1, 1)
    std = torch.tensor(IMAGENET_STD).view(3, 1, 1)
    return (x - mean) / std


def label_to_tensor(lbl: Image.Image) -> torch.Tensor:
    return torch.from_numpy(np.array(lbl, dtype=np.int64))


class TrainTransform:
    """Random scale -> pad -> random crop -> horizontal flip -> normalise."""

    def __init__(self, crop_size=512, scale_range=(0.5, 2.0), hflip=True):
        self.crop = crop_size
        self.scale_range = scale_range
        self.hflip = hflip

    def __call__(self, img: Image.Image, lbl: Image.Image):
        # VOC labels are palette ("P") PNGs. Work on raw indices in "L" mode: pasting a "P"
        # image into an "L" canvas would convert class ids into palette-colour luminance.
        lbl = Image.fromarray(np.array(lbl, dtype=np.uint8))
        s = random.uniform(*self.scale_range)
        w, h = img.size
        nw, nh = int(round(w * s)), int(round(h * s))
        img = img.resize((nw, nh), Image.BILINEAR)
        lbl = lbl.resize((nw, nh), Image.NEAREST)

        pw, ph = max(self.crop - nw, 0), max(self.crop - nh, 0)
        if pw or ph:
            canvas_i = Image.new("RGB", (nw + pw, nh + ph), tuple(int(255 * m) for m in IMAGENET_MEAN))
            canvas_l = Image.new("L", (nw + pw, nh + ph), IGNORE)
            canvas_i.paste(img, (0, 0))
            canvas_l.paste(lbl, (0, 0))
            img, lbl = canvas_i, canvas_l

        w, h = img.size
        x0, y0 = random.randint(0, w - self.crop), random.randint(0, h - self.crop)
        box = (x0, y0, x0 + self.crop, y0 + self.crop)
        img, lbl = img.crop(box), lbl.crop(box)

        if self.hflip and random.random() < 0.5:
            img = img.transpose(Image.FLIP_LEFT_RIGHT)
            lbl = lbl.transpose(Image.FLIP_LEFT_RIGHT)
        return to_tensor_normalize(img), label_to_tensor(lbl)


class EvalTransform:
    """Full-resolution evaluation: no resizing, just normalise."""

    def __call__(self, img, lbl):
        return to_tensor_normalize(img), label_to_tensor(lbl)
