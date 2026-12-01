"""Qualitative comparison grid: image | GT | baseline | context | skip | combined.

Needs predictions saved by `tools/evaluate.py runs/<cell> --save-preds` for all four cells.

    python tools/visualize.py --ids 2007_000129 2007_000033          # chosen images
    python tools/visualize.py --auto 6                                # images where the cells disagree most
    python tools/visualize.py --auto 6 --mode combined_gain           # where combined beats baseline the most
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from PIL import Image  # noqa: E402

from segab.data import voc_palette  # noqa: E402

CELLS = ["baseline", "context", "skip", "combined"]


def load(p):
    return np.array(Image.open(p))


def pixel_acc(pred, gt):
    m = gt != 255
    return (pred[m] == gt[m]).mean() if m.any() else 1.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default="runs")
    ap.add_argument("--voc", default="data/VOCdevkit/VOC2012")
    ap.add_argument("--ids", nargs="*")
    ap.add_argument("--auto", type=int, default=0)
    ap.add_argument("--mode", choices=["disagree", "combined_gain", "context_gain", "skip_gain"], default="disagree")
    ap.add_argument("--out", default="report/figures/qualitative.pdf")
    args = ap.parse_args()
    runs, voc = Path(args.runs), Path(args.voc)
    pal = voc_palette()

    ids = args.ids or []
    if args.auto:
        scores = []
        for p in sorted((runs / "baseline" / "preds").glob("*.png")):
            id_ = p.stem
            gt = load(voc / "SegmentationClass" / f"{id_}.png")
            acc = {c: pixel_acc(load(runs / c / "preds" / f"{id_}.png"), gt) for c in CELLS}
            if args.mode == "disagree":
                s = max(acc.values()) - min(acc.values())
            else:
                s = acc[args.mode.split("_")[0]] - acc["baseline"]
            scores.append((s, id_))
        ids += [i for _, i in sorted(scores, reverse=True)[:args.auto]]
    assert ids, "give --ids or --auto N"

    cols = ["Image", "GT"] + [c.capitalize() for c in CELLS]
    fig, axes = plt.subplots(len(ids), len(cols), figsize=(2.0 * len(cols), 1.6 * len(ids)), squeeze=False)
    for r, id_ in enumerate(ids):
        gt = load(voc / "SegmentationClass" / f"{id_}.png")
        panels = [np.array(Image.open(voc / "JPEGImages" / f"{id_}.jpg")), pal[gt]]
        panels += [pal[load(runs / c / "preds" / f"{id_}.png")] for c in CELLS]
        for k, (ax, im) in enumerate(zip(axes[r], panels)):
            ax.imshow(im)
            ax.set_xticks([])
            ax.set_yticks([])
            if r == 0:
                ax.set_title(cols[k], fontsize=9)
    fig.tight_layout(pad=0.2)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out, dpi=200)
    print(f"-> {args.out}  ids: {ids}")


if __name__ == "__main__":
    main()
