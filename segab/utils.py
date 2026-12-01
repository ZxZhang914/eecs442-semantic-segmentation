from __future__ import annotations

import json
import logging
import random
import sys
from pathlib import Path

import numpy as np
import torch


def set_seed(seed: int, deterministic: bool = False):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    if deterministic:
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    else:
        torch.backends.cudnn.benchmark = True


def get_logger(out_dir: Path | None = None, name: str = "segab") -> logging.Logger:
    logger = logging.getLogger(name)
    logger.setLevel(logging.INFO)
    logger.handlers.clear()
    fmt = logging.Formatter("[%(asctime)s] %(message)s", datefmt="%m-%d %H:%M:%S")
    sh = logging.StreamHandler(sys.stdout)
    sh.setFormatter(fmt)
    logger.addHandler(sh)
    if out_dir is not None:
        fh = logging.FileHandler(Path(out_dir) / "log.txt")
        fh.setFormatter(fmt)
        logger.addHandler(fh)
    return logger


class JsonlWriter:
    """Append-only metrics log (one JSON object per line) -> easy to plot later."""

    def __init__(self, path):
        self.path = Path(path)

    def write(self, **record):
        with open(self.path, "a") as f:
            f.write(json.dumps(record) + "\n")


def poly_lr(base_lr: float, it: int, max_iters: int, power: float = 0.9,
            warmup_iters: int = 0, warmup_ratio: float = 0.1) -> float:
    if it < warmup_iters:
        alpha = it / max(1, warmup_iters)
        return base_lr * (warmup_ratio + (1 - warmup_ratio) * alpha)
    return base_lr * (1 - it / max_iters) ** power


def count_params(module: torch.nn.Module, trainable_only: bool = False) -> int:
    return sum(p.numel() for p in module.parameters() if p.requires_grad or not trainable_only)


def save_json(obj, path):
    with open(path, "w") as f:
        json.dump(obj, f, indent=2)
