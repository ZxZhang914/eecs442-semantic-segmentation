"""Training / evaluation loops. One identical recipe for all four ablation cells."""
from __future__ import annotations

import time
from contextlib import nullcontext
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from PIL import Image
from torch.utils.data import DataLoader

from .data import VOC_CLASSES, voc_palette
from .metrics import SegEvaluator
from .utils import JsonlWriter, poly_lr

AMP_DTYPES = {"fp16": torch.float16, "bf16": torch.bfloat16}


def autocast_ctx(device, amp: str):
    if amp in AMP_DTYPES and device.type == "cuda":
        return torch.autocast("cuda", dtype=AMP_DTYPES[amp])
    return nullcontext()


def build_optimizer(model, cfg):
    o = cfg.optim
    mult = o.get("lr_mult", {})
    groups = []
    for name, params in model.param_groups().items():
        groups.append({"params": params, "lr_mult": float(mult.get(name, 1.0)), "name": name})
    return torch.optim.SGD(groups, lr=o.lr, momentum=o.momentum, weight_decay=o.weight_decay,
                           nesterov=o.get("nesterov", False))


def set_lr(optimizer, lr):
    for g in optimizer.param_groups:
        g["lr"] = lr * g["lr_mult"]


def infinite(loader):
    while True:
        yield from loader


# --------------------------------------------------------------------------- evaluation
@torch.no_grad()
def evaluate(model, dataset, device, amp="none", full=True, cfg_eval=None, save_dir=None,
             num_workers=4, log=None):
    """Whole-image inference (batch size 1, original resolution)."""
    cfg_eval = cfg_eval or {}
    model.eval()
    ev = SegEvaluator(len(VOC_CLASSES), list(VOC_CLASSES), device=device, full=full,
                      trimap_widths=cfg_eval.get("trimap_widths", (2, 4, 8, 16, 32)),
                      bf_tolerances=cfg_eval.get("bf_tolerances", (2, 5)),
                      size_thresholds=cfg_eval.get("size_thresholds", (0.01, 0.10)))
    loader = DataLoader(dataset, batch_size=1, shuffle=False, num_workers=num_workers, pin_memory=True)
    pal = voc_palette().flatten().tolist()
    if save_dir:
        Path(save_dir).mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    for i, batch in enumerate(loader):
        x = batch["image"].to(device, non_blocking=True)
        y = batch["label"][0].to(device)
        with autocast_ctx(device, amp):
            logits = model(x)
        if cfg_eval.get("flip", False):
            with autocast_ctx(device, amp):
                logits = logits + model(x.flip(-1)).flip(-1)
        pred = logits.argmax(1)[0]
        inst = batch["instance"][0].to(device) if "instance" in batch else None
        ev.update(pred, y, inst, batch["id"][0])
        if save_dir:
            im = Image.fromarray(pred.byte().cpu().numpy())  # "L"; putpalette turns it into "P"
            im.putpalette(pal)
            im.save(Path(save_dir) / f"{batch['id'][0]}.png")
        if log and (i + 1) % 200 == 0:
            log.info(f"  eval {i + 1}/{len(loader)}")
    res = ev.summary()
    res["eval_time_s"] = time.time() - t0
    model.train()
    return res, ev.instances


# --------------------------------------------------------------------------- training
def train(model, train_set, val_set, cfg, out_dir: Path, device, log, resume=None):
    t = cfg.train
    loader = DataLoader(train_set, batch_size=t.batch_size, shuffle=True, drop_last=True,
                        num_workers=t.num_workers, pin_memory=True, persistent_workers=t.num_workers > 0)
    criterion = nn.CrossEntropyLoss(ignore_index=255)
    optimizer = build_optimizer(model, cfg)
    amp = t.get("amp", "fp16")
    scaler = torch.amp.GradScaler("cuda", enabled=(amp == "fp16" and device.type == "cuda"))
    writer = JsonlWriter(out_dir / "train_log.jsonl")
    accum = t.get("accum_steps", 1)

    start_it, best = 0, -1.0
    if resume:
        ck = torch.load(resume, map_location=device)
        model.load_state_dict(ck["model"])
        optimizer.load_state_dict(ck["optimizer"])
        scaler.load_state_dict(ck["scaler"])
        start_it, best = ck["iter"], ck.get("best_mIoU", -1.0)
        log.info(f"resumed from {resume} @ iter {start_it}")

    model.train()
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    data_iter = infinite(loader)
    t0, loss_sum = time.time(), 0.0
    for it in range(start_it, t.iters):
        lr = poly_lr(cfg.optim.lr, it, t.iters, cfg.optim.get("power", 0.9),
                     cfg.optim.get("warmup_iters", 0))
        set_lr(optimizer, lr)
        for _ in range(accum):
            batch = next(data_iter)
            x = batch["image"].to(device, non_blocking=True)
            y = batch["label"].to(device, non_blocking=True)
            with autocast_ctx(device, amp):
                loss = criterion(model(x), y) / accum
            scaler.scale(loss).backward()
            loss_sum += loss.item()
        if t.get("grad_clip"):
            scaler.unscale_(optimizer)
            nn.utils.clip_grad_norm_(model.parameters(), t.grad_clip)
        scaler.step(optimizer)
        scaler.update()
        optimizer.zero_grad(set_to_none=True)

        if (it + 1) % t.log_interval == 0:
            dt = (time.time() - t0) / t.log_interval
            mem = torch.cuda.max_memory_allocated(device) / 2 ** 30 if device.type == "cuda" else 0
            avg = loss_sum / t.log_interval
            log.info(f"it {it + 1}/{t.iters}  loss {avg:.4f}  lr {lr:.2e}  {dt:.2f}s/it  "
                     f"eta {dt * (t.iters - it - 1) / 3600:.1f}h  peak_mem {mem:.2f}G")
            writer.write(iter=it + 1, loss=avg, lr=lr, sec_per_iter=dt, peak_mem_gb=mem)
            if not np.isfinite(avg):
                raise RuntimeError("loss is NaN/inf — lower lr / context lr_mult or enable grad_clip")
            t0, loss_sum = time.time(), 0.0

        last = (it + 1) == t.iters
        if (it + 1) % t.eval_interval == 0 or last:
            res, _ = evaluate(model, val_set, device, amp, full=False, num_workers=t.num_workers)
            if device.type == "cuda":
                # Full-resolution eval leaves variable-size buffers in the caching allocator. On an 8 GB
                # card under WSL that pushes training past VRAM -> silent spill to system RAM (~5x slower).
                torch.cuda.empty_cache()
            miou = res["mIoU"]
            log.info(f"[eval] it {it + 1}  mIoU {miou * 100:.2f}  pixAcc {res['pixel_acc'] * 100:.2f}")
            writer.write(iter=it + 1, val_mIoU=miou, val_pixel_acc=res["pixel_acc"])
            ck = {"model": model.state_dict(), "optimizer": optimizer.state_dict(),
                  "scaler": scaler.state_dict(), "iter": it + 1, "best_mIoU": max(best, miou),
                  "cfg": cfg.to_dict()}
            torch.save(ck, out_dir / "last.pt")
            if miou > best:
                best = miou
                torch.save({"model": model.state_dict(), "iter": it + 1, "mIoU": miou, "cfg": cfg.to_dict()},
                           out_dir / "best.pt")
    peak = torch.cuda.max_memory_allocated(device) / 2 ** 30 if device.type == "cuda" else 0
    return {"best_mIoU": best, "train_peak_mem_gb": peak}
