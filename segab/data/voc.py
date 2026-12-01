"""PASCAL VOC 2012 (+ SBD augmentation) datasets.

Expected layout after `python tools/prepare_data.py`:

    data/VOCdevkit/VOC2012/
        JPEGImages/               all images (SBD images are a subset of these)
        SegmentationClass/        official VOC labels (val GT)
        SegmentationObject/       official VOC instance masks (val, for size-split IoU)
        SegmentationClassAug/     SBD labels converted to PNG + VOC labels  (train_aug GT)
        ImageSets/Segmentation/
            train_aug.txt         10,582 ids = (SBD train+val ∪ VOC train) \\ VOC val
            val.txt               1,449 ids (official VOC 2012 val)
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset

from .transforms import EvalTransform, TrainTransform

VOC_CLASSES = (
    "background", "aeroplane", "bicycle", "bird", "boat", "bottle", "bus", "car", "cat",
    "chair", "cow", "diningtable", "dog", "horse", "motorbike", "person", "pottedplant",
    "sheep", "sofa", "train", "tvmonitor",
)


def voc_palette(n=256) -> np.ndarray:
    pal = np.zeros((n, 3), dtype=np.uint8)
    for i in range(n):
        c, r, g, b = i, 0, 0, 0
        for j in range(8):
            r |= ((c >> 0) & 1) << (7 - j)
            g |= ((c >> 1) & 1) << (7 - j)
            b |= ((c >> 2) & 1) << (7 - j)
            c >>= 3
        pal[i] = (r, g, b)
    return pal


def _read_ids(path: Path) -> list[str]:
    return [l.strip() for l in open(path) if l.strip()]


class VOCSegmentation(Dataset):
    """split='train_aug' -> SegmentationClassAug labels; split='val' -> official labels + instances."""

    def __init__(self, root, split="train_aug", transform=None, with_instances=False, max_samples=None):
        self.root = Path(root) / "VOCdevkit" / "VOC2012"
        self.split = split
        self.ids = _read_ids(self.root / "ImageSets" / "Segmentation" / f"{split}.txt")
        if max_samples:
            self.ids = self.ids[:max_samples]
        self.label_dir = self.root / ("SegmentationClassAug" if split == "train_aug" else "SegmentationClass")
        self.transform = transform or (TrainTransform() if split == "train_aug" else EvalTransform())
        self.with_instances = with_instances

    def __len__(self):
        return len(self.ids)

    def __getitem__(self, i):
        id_ = self.ids[i]
        img = Image.open(self.root / "JPEGImages" / f"{id_}.jpg").convert("RGB")
        lbl = Image.open(self.label_dir / f"{id_}.png")  # palette PNG -> class indices
        x, y = self.transform(img, lbl)
        out = {"image": x, "label": y, "id": id_}
        if self.with_instances:
            inst = Image.open(self.root / "SegmentationObject" / f"{id_}.png")
            out["instance"] = torch.from_numpy(np.array(inst, dtype=np.int64))
        return out


class FakeSegDataset(Dataset):
    """Random rectangles on noise: lets you smoke-test the whole pipeline without data."""

    def __init__(self, n=16, size=(320, 320), num_classes=21, train=True, crop_size=256):
        self.n, self.size, self.nc, self.train = n, size, num_classes, train
        self.transform = TrainTransform(crop_size) if train else EvalTransform()

    def __len__(self):
        return self.n

    def __getitem__(self, i):
        rng = np.random.default_rng(i)
        h, w = self.size
        img = rng.integers(0, 255, (h, w, 3), dtype=np.uint8)
        lbl = np.zeros((h, w), np.uint8)
        inst = np.zeros((h, w), np.uint8)
        for k in range(1, rng.integers(2, 5)):
            c = int(rng.integers(1, self.nc))
            y0, x0 = rng.integers(0, h - 20), rng.integers(0, w - 20)
            y1, x1 = y0 + rng.integers(10, h - y0), x0 + rng.integers(10, w - x0)
            lbl[y0:y1, x0:x1] = c
            inst[y0:y1, x0:x1] = k
            img[y0:y1, x0:x1] = (c * 12) % 255
        x, y = self.transform(Image.fromarray(img), Image.fromarray(lbl))
        out = {"image": x, "label": y, "id": f"fake_{i:04d}"}
        if not self.train:
            out["instance"] = torch.from_numpy(inst.astype(np.int64))
        return out


def build_datasets(cfg, fake=False):
    d = cfg.data
    if fake:
        return (FakeSegDataset(32, num_classes=d.num_classes, train=True, crop_size=min(d.crop_size, 256)),
                FakeSegDataset(8, num_classes=d.num_classes, train=False))
    train = VOCSegmentation(d.root, d.train_split,
                            TrainTransform(d.crop_size, tuple(d.scale_range), d.get("hflip", True)))
    val = VOCSegmentation(d.root, d.val_split, EvalTransform(), with_instances=True,
                          max_samples=d.get("val_max_samples"))
    return train, val
