"""Full evaluation of a trained run (all proposal metrics) + optional prediction PNGs.

    python tools/evaluate.py runs/combined                      # uses runs/combined/last.pt
    python tools/evaluate.py runs/combined --save-preds         # also writes runs/combined/preds/*.png
    python tools/evaluate.py runs/combined --ckpt best.pt

Writes runs/<cell>/metrics.json and runs/<cell>/instances.csv (per-instance rows for size analysis).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd  # noqa: E402
import torch  # noqa: E402

from segab.config import load_config  # noqa: E402
from segab.data import build_datasets  # noqa: E402
from segab.engine import evaluate  # noqa: E402
from segab.models import build_model  # noqa: E402
from segab.utils import get_logger, save_json  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run_dir")
    ap.add_argument("--ckpt", default="last.pt")
    ap.add_argument("--save-preds", action="store_true")
    ap.add_argument("--fake", action="store_true")
    ap.add_argument("--opts", nargs="*", default=[])
    args = ap.parse_args()

    run = Path(args.run_dir)
    cfg = load_config(run / "config.yaml", args.opts)
    cfg.model.pretrained = "none"  # weights come from the checkpoint
    log = get_logger()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model = build_model(cfg).to(device).to(memory_format=torch.channels_last)
    ck = torch.load(run / args.ckpt, map_location=device)
    model.load_state_dict(ck["model"])
    log.info(f"loaded {run / args.ckpt} (iter {ck.get('iter')})")

    _, val_set = build_datasets(cfg, fake=args.fake)
    res, instances = evaluate(model, val_set, device, cfg.train.get("amp", "fp16"), full=True,
                              cfg_eval=cfg.eval, save_dir=(run / "preds") if args.save_preds else None,
                              num_workers=cfg.train.num_workers, log=log)
    res["checkpoint"] = args.ckpt
    stats_p = run / "train_stats.json"
    if stats_p.exists():
        res.update(json.load(open(stats_p)))
    save_json(res, run / "metrics.json")
    pd.DataFrame(instances).to_csv(run / "instances.csv", index=False)

    log.info(f"mIoU {res['mIoU'] * 100:.2f} | trimap {res['trimap_mIoU']} | BF {res['boundary_F']}")
    log.info("size split: " + ", ".join(f"{b}: {res['size_split'][b]['mean_iou']} (n={res['size_split'][b]['count']})"
                                         for b in ("small", "medium", "large")))


if __name__ == "__main__":
    main()
