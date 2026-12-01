"""Train one ablation cell.

    python tools/train.py configs/baseline.yaml
    python tools/train.py configs/combined.yaml --overlay my_hw.yaml     # extra YAML merged on top
    python tools/train.py configs/context.yaml --opts seed=1 train.iters=20000
    python tools/train.py configs/skip.yaml --fake --opts train.iters=20 train.eval_interval=10   # smoke test
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch  # noqa: E402

from segab.config import load_config, save_config  # noqa: E402
from segab.data import build_datasets  # noqa: E402
from segab.engine import evaluate  # noqa: E402
from segab.engine import train as train_loop  # noqa: E402
from segab.models import build_model  # noqa: E402
from segab.utils import count_params, get_logger, save_json, set_seed  # noqa: E402


def run_dir_for(cfg) -> Path:
    suffix = f"_seed{cfg.seed}" if cfg.seed != 0 else ""
    return Path(cfg.output_root) / f"{cfg.name}{suffix}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("config")
    ap.add_argument("--overlay", action="append", default=[], help="extra YAML merged on top")
    ap.add_argument("--opts", nargs="*", default=[], help="key=value overrides")
    ap.add_argument("--fake", action="store_true", help="synthetic data smoke test")
    ap.add_argument("--resume", default=None)
    ap.add_argument("--no-final-eval", action="store_true")
    args = ap.parse_args()

    cfg = load_config(args.config, args.opts, args.overlay)
    if args.fake:
        cfg.name = cfg.name + "_fake"
        cfg.model.pretrained = "none"
    out = run_dir_for(cfg)
    out.mkdir(parents=True, exist_ok=True)
    save_config(cfg, out / "config.yaml")
    log = get_logger(out)
    set_seed(cfg.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model = build_model(cfg).to(device).to(memory_format=torch.channels_last)
    n = {k: sum(p.numel() for p in v) for k, v in model.param_groups().items()}
    log.info(f"run dir: {out}")
    log.info(f"use_context={cfg.model.use_context} use_skip={cfg.model.use_skip}")
    if model.context is not None:
        log.info(f"context dilations: {model.context.dilations}")
    log.info(f"params: total {count_params(model) / 1e6:.2f}M  " +
             "  ".join(f"{k} {v / 1e6:.2f}M" for k, v in n.items()))

    train_set, val_set = build_datasets(cfg, fake=args.fake)
    log.info(f"train {len(train_set)} / val {len(val_set)} images")
    stats = train_loop(model, train_set, val_set, cfg, out, device, log, resume=args.resume)
    save_json(stats, out / "train_stats.json")

    if not args.no_final_eval:
        # Report the FINAL checkpoint (no test set => don't pick checkpoints on val).
        res, instances = evaluate(model, val_set, device, cfg.train.get("amp", "fp16"), full=True,
                                  cfg_eval=cfg.eval, num_workers=cfg.train.num_workers, log=log)
        res.update(stats)
        save_json(res, out / "metrics.json")
        import pandas as pd
        pd.DataFrame(instances).to_csv(out / "instances.csv", index=False)
        log.info(f"final mIoU {res['mIoU'] * 100:.2f}  -> {out / 'metrics.json'}")


if __name__ == "__main__":
    main()
