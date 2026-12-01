"""Computational cost of the four cells (proposal Sec. 3: params, inference time, peak GPU memory).

    python tools/profile_cost.py                         # all four cells, 512x512, batch 1
    python tools/profile_cost.py --size 512 --train-batch 8   # also peak memory of one training step

Writes runs/cost.json. Weights do not matter for cost, so models are built without pretraining.
Run on the SAME GPU, with nothing else running, for all cells.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch  # noqa: E402
import torch.nn as nn  # noqa: E402
from torch.utils.flop_counter import FlopCounterMode  # noqa: E402

from segab.config import load_config  # noqa: E402
from segab.engine import autocast_ctx  # noqa: E402
from segab.models import build_model  # noqa: E402
from segab.utils import save_json  # noqa: E402

CELLS = ["baseline", "context", "skip", "combined"]


@torch.no_grad()
def latency_ms(model, x, amp, warmup=20, runs=100):
    for _ in range(warmup):
        with autocast_ctx(x.device, amp):
            model(x)
    torch.cuda.synchronize()
    start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    start.record()
    for _ in range(runs):
        with autocast_ctx(x.device, amp):
            model(x)
    end.record()
    torch.cuda.synchronize()
    return start.elapsed_time(end) / runs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--configs", nargs="*", default=[f"configs/{c}.yaml" for c in CELLS])
    ap.add_argument("--size", type=int, default=512)
    ap.add_argument("--train-batch", type=int, default=0, help=">0: also measure training-step peak memory")
    ap.add_argument("--out", default="runs/cost.json")
    args = ap.parse_args()
    device = torch.device("cuda")
    results = {}
    out = Path(args.out)
    if out.exists():  # add to an existing table only if it was measured on the same GPU
        old = json.load(open(out))
        if old.get("_device") == torch.cuda.get_device_name():
            results = old
        else:
            print(f"note: {out} was measured on {old.get('_device')}; overwriting")

    for path in args.configs:
        cfg = load_config(path)
        cfg.model.pretrained = "none"
        model = build_model(cfg).to(device).eval().to(memory_format=torch.channels_last)
        x = torch.randn(1, 3, args.size, args.size, device=device)

        params = {k: sum(p.numel() for p in v) for k, v in model.param_groups().items()}
        with FlopCounterMode(display=False) as fc:
            with torch.no_grad():
                model(x)
        r = {
            "params_M": sum(params.values()) / 1e6,
            "params_by_module_M": {k: v / 1e6 for k, v in params.items()},
            "added_params_M": (params.get("context", 0) + params.get("decoder", 0)) / 1e6,
            "GMACs": fc.get_total_flops() / 2 / 1e9,  # FlopCounter counts 2 FLOPs per multiply-add
            "input": [args.size, args.size],
        }
        for amp in ("none", "fp16"):
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
            r[f"latency_ms_{amp}"] = latency_ms(model, x, amp)
            r[f"infer_peak_mem_MB_{amp}"] = torch.cuda.max_memory_allocated() / 2 ** 20

        if args.train_batch > 0:
            model.train()
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
            xb = torch.randn(args.train_batch, 3, args.size, args.size, device=device)
            yb = torch.randint(0, 21, (args.train_batch, args.size, args.size), device=device)
            try:
                with autocast_ctx(device, "fp16"):
                    loss = nn.functional.cross_entropy(model(xb), yb)
                loss.backward()
                r["train_peak_mem_GB_fp16"] = torch.cuda.max_memory_allocated() / 2 ** 30
            except torch.OutOfMemoryError:
                r["train_peak_mem_GB_fp16"] = "OOM"
            model.zero_grad(set_to_none=True)

        results[cfg.name] = r
        print(f"{cfg.name:9s} params {r['params_M']:.2f}M (+{r['added_params_M']:.2f}M)  "
              f"{r['GMACs']:.1f} GMACs  {r['latency_ms_none']:.1f}/{r['latency_ms_fp16']:.1f} ms (fp32/fp16)  "
              f"mem {r['infer_peak_mem_MB_none']:.0f}MB" +
              (f"  train {r['train_peak_mem_GB_fp16']}" if args.train_batch else ""))
        del model
        torch.cuda.empty_cache()

    results["_device"] = torch.cuda.get_device_name()
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    save_json(results, args.out)
    print(f"-> {args.out}")


if __name__ == "__main__":
    main()
