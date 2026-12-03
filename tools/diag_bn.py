"""BatchNorm diagnostic for a trained run. READ-ONLY w.r.t. results: it never touches
metrics.json / instances.csv; it only writes <run>/diag_bn.json.

Question: the context_d1 control trains normally (loss ~0.15) but scores ~38 mIoU on val,
below the 59.8 baseline. Is that (A) a BatchNorm train/eval mismatch, or (B) a real
generalisation gap?

For each run it measures mIoU (whole images) on N train_aug images and N val images:
  as_trained          eval mode, stored BN running statistics (= the official evaluation)
  recal_context       re-estimate ONLY the context module's BN statistics on training crops
  recal_all           re-estimate EVERY BN layer's statistics on training crops
  batchstats_context  context-module BN layers normalise with the test image's OWN statistics
                      (train-mode BN, batch of 1, running stats frozen); everything else eval mode
  batchstats_all      every BN layer normalises with the test image's own statistics
Reading: low train mIoU in step 1 that recovers after recalibration => (A). High train mIoU but
low val mIoU that does not recover => (B). Recovery ONLY with batch statistics => the model relies
on per-batch BN statistics (image-level information) that fixed test-time statistics remove.

    python tools/diag_bn.py runs/context_d1_seed1 runs/context_d1_seed2
    python tools/diag_bn.py runs/context_d1_seed1 --modes as_trained batchstats_context batchstats_all
    python tools/diag_bn.py smoke --fake --n 4 --recal-iters 2 --workers 0   # smoke test, no data/ckpt

Written with AI assistance (Claude) for the EECS 442 project; see the report's AI use statement.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch  # noqa: E402
import torch.nn as nn  # noqa: E402
from torch.utils.data import DataLoader  # noqa: E402

from segab.config import load_config  # noqa: E402
from segab.data import VOC_CLASSES, FakeSegDataset, VOCSegmentation, build_datasets  # noqa: E402
from segab.data.transforms import EvalTransform, TrainTransform  # noqa: E402
from segab.engine import autocast_ctx  # noqa: E402
from segab.metrics import ConfusionMatrix  # noqa: E402
from segab.models import build_model  # noqa: E402

MODES = ("as_trained", "recal_context", "recal_all", "batchstats_context", "batchstats_all")
BN = nn.modules.batchnorm._BatchNorm


def load_model(run: Path, cfg, ckpt: str, device, fake: bool):
    model = build_model(cfg).to(device).to(memory_format=torch.channels_last)
    if not fake:
        ck = torch.load(run / ckpt, map_location=device)
        model.load_state_dict(ck["model"])
        return model, ck.get("iter")
    return model, None


@torch.no_grad()
def recalibrate(model, loader, device, amp, iters, only_context):
    """Reset the chosen BN layers and re-estimate their running stats as a plain average over
    `iters` training batches. Everything else stays in eval mode, so the inputs those BN layers
    see are exactly what they see at test time."""
    root = model.context if only_context else model
    bns = [m for m in root.modules() if isinstance(m, BN)]
    for m in bns:
        m.reset_running_stats()
        m.momentum = None  # cumulative average instead of an exponential one
    model.eval()
    for m in bns:
        m.train()
    seen, it = 0, iter(loader)
    while seen < iters:
        try:
            batch = next(it)
        except StopIteration:
            it = iter(loader)
            batch = next(it)
        with autocast_ctx(device, amp):
            model(batch["image"].to(device, non_blocking=True).to(memory_format=torch.channels_last))
        seen += 1
    model.eval()
    return len(bns)


def set_batchstats(model, only_context):
    """Chosen BN layers normalise with the current input's own statistics (train mode) while their
    running statistics stay frozen (momentum 0). Dropout and all other layers stay in eval mode."""
    model.eval()
    root = model.context if only_context else model
    bns = [m for m in root.modules() if isinstance(m, BN)]
    for m in bns:
        m.train()
        m.momentum = 0.0
    return len(bns)


@torch.no_grad()
def score(model, ds, device, amp, workers):
    """Whole-image mIoU, batch size 1, same inference as segab.engine.evaluate (full=False), but it
    does NOT call model.eval(), so the BN modes set above are kept."""
    cm = ConfusionMatrix(len(VOC_CLASSES), device)
    loader = DataLoader(ds, batch_size=1, shuffle=False, num_workers=workers, pin_memory=True)
    for batch in loader:
        x = batch["image"].to(device, non_blocking=True)
        with autocast_ctx(device, amp):
            logits = model(x)
        cm.update(logits.argmax(1)[0], batch["label"][0].to(device))
    return round(cm.summary()["mIoU"] * 100, 2)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run_dirs", nargs="+")
    ap.add_argument("--ckpt", default="last.pt")
    ap.add_argument("--n", type=int, default=300, help="images per eval set (train and val)")
    ap.add_argument("--recal-iters", type=int, default=200, help="training batches for BN re-estimation")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--modes", nargs="+", default=list(MODES), choices=MODES)
    ap.add_argument("--fake", action="store_true", help="smoke test: synthetic data, random weights")
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"device: {device}", flush=True)

    for rd in args.run_dirs:
        run = Path(rd)
        t0 = time.time()
        if args.fake:
            cfg = load_config(Path(__file__).resolve().parents[1] / "configs" / "context_d1.yaml",
                              ["model.pretrained=none", "data.crop_size=256"])
            train_crops, val_set = build_datasets(cfg, fake=True)
            train_eval = FakeSegDataset(args.n, num_classes=cfg.data.num_classes, train=False)
            val_set = FakeSegDataset(args.n, num_classes=cfg.data.num_classes, train=False)
        else:
            cfg = load_config(run / "config.yaml")
            cfg.model.pretrained = "none"  # weights come from the checkpoint
            d = cfg.data
            train_crops = VOCSegmentation(d.root, d.train_split,
                                          TrainTransform(d.crop_size, tuple(d.scale_range), d.get("hflip", True)))
            train_eval = VOCSegmentation(d.root, d.train_split, EvalTransform(), max_samples=args.n)
            val_set = VOCSegmentation(d.root, d.val_split, EvalTransform(), max_samples=args.n)
        amp = cfg.train.get("amp", "fp16")
        g = torch.Generator().manual_seed(0)
        loader = DataLoader(train_crops, batch_size=cfg.train.batch_size, shuffle=True, drop_last=True,
                            num_workers=args.workers, generator=g, pin_memory=True)

        out_p = run / "diag_bn.json"
        out = json.loads(out_p.read_text()) if (not args.fake and out_p.exists()) else {}
        out.update({"run": str(run), "ckpt": args.ckpt, "n_images": args.n, "recal_iters": args.recal_iters})
        for mode in args.modes:
            model, ck_iter = load_model(run, cfg, args.ckpt, device, args.fake)
            out["ckpt_iter"] = ck_iter
            if mode.endswith("_context") and model.context is None:
                continue
            only_ctx = mode.endswith("_context")
            n_bn = 0
            if mode.startswith("recal"):
                n_bn = recalibrate(model, loader, device, amp, args.recal_iters, only_ctx)
            elif mode.startswith("batchstats"):
                n_bn = set_batchstats(model, only_ctx)
            else:
                model.eval()
            out[mode] = {"train_mIoU": score(model, train_eval, device, amp, args.workers),
                         "val_mIoU": score(model, val_set, device, amp, args.workers),
                         "bn_layers_changed": n_bn}
            print(f"[{run.name}] {mode:18s} train {out[mode]['train_mIoU']:6.2f}  "
                  f"val {out[mode]['val_mIoU']:6.2f}  (BN layers changed: {n_bn})", flush=True)
        out["seconds_last_call"] = round(time.time() - t0, 1)
        if not args.fake:
            out_p.write_text(json.dumps(out, indent=2))
            print(f"[{run.name}] saved {out_p}", flush=True)


if __name__ == "__main__":
    main()
