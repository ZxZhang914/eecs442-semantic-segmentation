"""Collect the four cells and answer the proposal's three questions.

    python tools/aggregate.py                    # reads runs/<cell>[_seedN]/metrics.json (+ runs/cost.json)

(a) contribution of each component   -> main effects (2x2 factorial)
(b) context: large objects / confused classes?  skip: small objects / boundaries?
                                      -> per-class deltas, size-split IoU, trimap / BF
(c) complementary?                    -> interaction = combined - context - skip + baseline
                                         (>0 super-additive, ~0 additive, <0 overlapping)

Outputs
    runs/summary.md                       human-readable summary (paste into slides)
    report/tables/ablation.tex            main 2x2 table (booktabs)
    report/tables/effects.tex             main effects + interaction    report/figures/per_class_delta.pdf    per-class IoU gain over baseline
    report/figures/size_split.pdf         instance IoU by object size
    report/figures/trimap.pdf             trimap mIoU vs. band width
With several seeds per cell (runs/context_seed1, ...) values are mean ± std.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from segab.data import VOC_CLASSES  # noqa: E402

CELLS = ["baseline", "context", "skip", "combined"]
FLAGS = {"baseline": (0, 0), "context": (1, 0), "skip": (0, 1), "combined": (1, 1)}
LABEL = {"baseline": "Baseline", "context": "Context", "skip": "Skip", "combined": "Combined"}

def load_cell_by_seed(runs: Path, cell: str) -> dict[int, dict]:
    """{seed: metrics} from runs/<cell> (seed 0) and runs/<cell>_seedN."""
    out = {}
    for d in [runs / cell] + sorted(runs.glob(f"{cell}_seed*")):
        if (d / "metrics.json").exists():
            out[0 if d.name == cell else int(d.name.rsplit("_seed", 1)[1])] = json.load(open(d / "metrics.json"))
    return out


def load_cell(runs: Path, cell: str) -> list[dict]:
    return list(load_cell_by_seed(runs, cell).values())


def scalar_metrics(m: dict) -> dict:
    out = {"mIoU": m["mIoU"], "pixel_acc": m["pixel_acc"]}
    for w, v in m.get("trimap_mIoU", {}).items():
        out[f"trimap@{w}"] = v
    for t, v in m.get("boundary_F", {}).items():
        out[f"BF@{t}"] = v
    for b in ("small", "medium", "large"):
        v = m.get("size_split", {}).get(b, {}).get("mean_iou")
        if v is not None:
            out[f"IoU_{b}"] = v
    for c, v in m["per_class_IoU"].items():
        if v is not None:
            out[f"cls:{c}"] = v
    return out


def mean_std(rows: list[dict]) -> tuple[dict, dict]:
    keys = set.intersection(*(set(r) for r in rows))
    mu = {k: float(np.mean([r[k] for r in rows])) for k in keys}
    sd = {k: float(np.std([r[k] for r in rows])) if len(rows) > 1 else 0.0 for k in keys}
    return mu, sd


def effects(mu: dict[str, dict], key: str) -> dict:
    b, c, s, cs = (mu[x][key] for x in CELLS)
    return {"context_main": 0.5 * ((c - b) + (cs - s)),
            "skip_main": 0.5 * ((s - b) + (cs - c)),
            "interaction": cs - c - s + b,
            "context_alone": c - b, "skip_alone": s - b, "combined": cs - b}


def fmt(v, sd=None, pct=True):
    if v is None:
        return "–"
    s = f"{v * 100:.1f}" if pct else f"{v:.1f}"
    if sd:
        s += f" ± {sd * 100:.1f}" if pct else f" ± {sd:.1f}"
    return s


def top_confusions(cm: np.ndarray, k=10):
    cm = cm.astype(float)
    norm = cm / np.maximum(cm.sum(1, keepdims=True), 1)
    pairs = [(norm[i, j], i, j) for i in range(1, len(cm)) for j in range(1, len(cm)) if i != j]
    return sorted(pairs, reverse=True)[:k]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default="runs")
    ap.add_argument("--report", default="report")
    args = ap.parse_args()
    runs, rep = Path(args.runs), Path(args.report)
    (rep / "tables").mkdir(parents=True, exist_ok=True)
    (rep / "figures").mkdir(parents=True, exist_ok=True)

    raw = {c: load_cell(runs, c) for c in CELLS}
    missing = [c for c, v in raw.items() if not v]
    if missing:
        sys.exit(f"missing metrics.json for: {missing} (run tools/evaluate.py first)")
    mu, sd = {}, {}
    for c in CELLS:
        mu[c], sd[c] = mean_std([scalar_metrics(m) for m in raw[c]])
    cost = json.load(open(runs / "cost.json")) if (runs / "cost.json").exists() else {}
    n_seeds = {c: len(raw[c]) for c in CELLS}

    keys_main = ["mIoU"] + sorted((k for k in mu["baseline"] if k.startswith("trimap@")),
                                  key=lambda k: int(k.split("@")[1]))[:1] + \
                sorted((k for k in mu["baseline"] if k.startswith("BF@")),   # sorted: set order is random
                       key=lambda k: float(k.split("@")[1]))[:1] + \
                [f"IoU_{b}" for b in ("small", "medium", "large") if f"IoU_{b}" in mu["baseline"]]

    # ------------------------------------------------------------ markdown summary
    md = ["# 2x2 ablation summary", "", f"seeds per cell: {n_seeds}", ""]
    hdr = ["Cell", "Ctx", "Skip"] + keys_main + ["Params (M)", "Latency fp32 (ms)", "Infer mem (MB)"]
    md += ["| " + " | ".join(hdr) + " |", "|" + "---|" * len(hdr)]
    for c in CELLS:
        cc = cost.get(c, {})
        row = [LABEL[c], "✓" if FLAGS[c][0] else "", "✓" if FLAGS[c][1] else ""]
        row += [fmt(mu[c].get(k), sd[c].get(k)) for k in keys_main]
        row += [fmt(cc.get("params_M"), pct=False), fmt(cc.get("latency_ms_none"), pct=False),
                fmt(cc.get("infer_peak_mem_MB_none"), pct=False)]
        md.append("| " + " | ".join(row) + " |")

    # Effects are computed per seed (all four cells of a seed share it) -> mean ± std over seeds.
    by_seed = {c: load_cell_by_seed(runs, c) for c in CELLS}
    paired = sorted(set.intersection(*(set(v) for v in by_seed.values())))
    per_seed = {s: {c: scalar_metrics(by_seed[c][s]) for c in CELLS} for s in paired}

    def effects_ms(key):
        es = [effects(per_seed[s], key) for s in paired] or [effects(mu, key)]
        return ({n: float(np.mean([e[n] for e in es])) for n in es[0]},
                {n: float(np.std([e[n] for e in es])) for n in es[0]}, es)

    pm = lambda v, s: f"{v * 100:+.2f} ± {s * 100:.2f}" if len(paired) > 1 else f"{v * 100:+.2f}"
    md += ["", f"## Factorial effects (percentage points; mean ± std over paired seeds {paired})", "",
           "| Metric | Context (main) | Skip (main) | Interaction | Combined − Baseline |", "|---|---|---|---|---|"]
    eff_rows = []
    for k in keys_main:
        e, es, _ = effects_ms(k)
        eff_rows.append((k, e, es))
        md.append(f"| {k} | {pm(e['context_main'], es['context_main'])} | {pm(e['skip_main'], es['skip_main'])} | "
                  f"{pm(e['interaction'], es['interaction'])} | {pm(e['combined'], es['combined'])} |")
    e, es, each = effects_ms("mIoU")
    if len(paired) > 1 and abs(e["interaction"]) <= es["interaction"]:
        verdict = "≈ additive: |interaction| is within one seed std, i.e. not distinguishable from 0"
    else:
        verdict = ("super-additive (complementary)" if e["interaction"] > 0 else "sub-additive (overlapping)")
        if len(paired) < 2:
            verdict += " — single seed, no noise estimate"
    md += ["", f"(c) interaction on mIoU = {pm(e['interaction'], es['interaction'])} pp → **{verdict}**",
           "per seed: " + ", ".join(f"s{s} {x['interaction'] * 100:+.2f}" for s, x in zip(paired, each))]

    md += ["", "## Most confused class pairs (baseline, row-normalised) and change per cell", "",
           "| GT → Pred | " + " | ".join(LABEL[c] for c in CELLS) + " |", "|---|" + "---|" * len(CELLS)]
    cms = {c: np.mean([np.array(m["confusion_matrix"]) for m in raw[c]], axis=0) for c in CELLS}
    norms = {c: cms[c] / np.maximum(cms[c].sum(1, keepdims=True), 1) for c in CELLS}
    for _, i, j in top_confusions(cms["baseline"]):
        md.append(f"| {VOC_CLASSES[i]} → {VOC_CLASSES[j]} | " +
                  " | ".join(f"{norms[c][i, j] * 100:.1f}%" for c in CELLS) + " |")
    (runs / "summary.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))

    # ------------------------------------------------------------ LaTeX tables
    tex_hdr = {"mIoU": "mIoU", "IoU_small": "S", "IoU_medium": "M", "IoU_large": "L"}
    cols = keys_main
    lines = [r"\begin{tabular}{l cc " + "c" * len(cols) + " cc}", r"\toprule",
             "Model & Ctx & Skip & " + " & ".join(tex_hdr.get(k, k.replace("@", r"@")) for k in cols) +
             r" & Params (M) & ms \\", r"\midrule"]
    for c in CELLS:
        cc = cost.get(c, {})
        vals = [fmt(mu[c].get(k), sd[c].get(k)).replace("±", r"$\pm$") for k in cols]
        ck, sk = (r"\checkmark" if f else "" for f in FLAGS[c])
        lines.append(f"{LABEL[c]} & {ck} & {sk} & "
                     + " & ".join(vals) + f" & {fmt(cc.get('params_M'), pct=False)} & "
                     f"{fmt(cc.get('latency_ms_none'), pct=False)} \\\\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    (rep / "tables" / "ablation.tex").write_text("\n".join(lines) + "\n")

    lines = [r"\begin{tabular}{l ccc}", r"\toprule", r"Metric & Context & Skip & Interaction \\", r"\midrule"]
    tpm = lambda v, s: f"{v * 100:+.1f}" + (rf" $\pm$ {s * 100:.1f}" if len(paired) > 1 else "")
    for k, e, es in eff_rows:
        lines.append(f"{tex_hdr.get(k, k)} & {tpm(e['context_main'], es['context_main'])} & "
                     f"{tpm(e['skip_main'], es['skip_main'])} & {tpm(e['interaction'], es['interaction'])} \\\\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    (rep / "tables" / "effects.tex").write_text("\n".join(lines) + "\n")
    # ------------------------------------------------------------ figures
    colors = {"context": "#2a78d6", "skip": "#e07b20", "combined": "#3a9a5b", "baseline": "#888888"}
    names = list(VOC_CLASSES)
    xs = np.arange(len(names))
    fig, ax = plt.subplots(figsize=(10, 3))
    for k, c in enumerate(["context", "skip", "combined"]):
        d = [(mu[c].get(f"cls:{n}", np.nan) - mu["baseline"].get(f"cls:{n}", np.nan)) * 100 for n in names]
        ax.bar(xs + (k - 1) * 0.27, d, 0.27, label=LABEL[c], color=colors[c])
    ax.axhline(0, color="k", lw=0.6)
    ax.set_xticks(xs, names, rotation=60, ha="right", fontsize=8)
    ax.set_ylabel("Δ IoU vs. baseline (pp)")
    ax.legend(frameon=False, ncol=3, fontsize=8)
    fig.tight_layout()
    fig.savefig(rep / "figures" / "per_class_delta.pdf")
    plt.close(fig)

    buckets = [b for b in ("small", "medium", "large") if f"IoU_{b}" in mu["baseline"]]
    if buckets:
        fig, ax = plt.subplots(figsize=(4.5, 3))
        for k, c in enumerate(CELLS):
            ax.bar(np.arange(len(buckets)) + (k - 1.5) * 0.2, [mu[c][f"IoU_{b}"] * 100 for b in buckets], 0.2,
                   yerr=[sd[c][f"IoU_{b}"] * 100 for b in buckets], label=LABEL[c], color=colors[c])
        counts = raw["baseline"][0]["size_split"]
        ax.set_xticks(range(len(buckets)), [f"{b}\n(n={counts[b]['count']})" for b in buckets])
        ax.set_ylabel("mean instance IoU (%)")
        ax.legend(frameon=False, fontsize=8)
        fig.tight_layout()
        fig.savefig(rep / "figures" / "size_split.pdf")
        plt.close(fig)

    widths = sorted(int(k.split("@")[1]) for k in mu["baseline"] if k.startswith("trimap@"))
    if widths:
        fig, ax = plt.subplots(figsize=(4.5, 3))
        for c in CELLS:
            ax.plot(widths, [mu[c][f"trimap@{w}"] * 100 for w in widths], "o-", label=LABEL[c], color=colors[c])
        ax.set_xscale("log", base=2)
        ax.set_xlabel("trimap band width (px)")
        ax.set_ylabel("mIoU in band (%)")
        ax.legend(frameon=False, fontsize=8)
        fig.tight_layout()
        fig.savefig(rep / "figures" / "trimap.pdf")
        plt.close(fig)

    print(f"\n-> {runs / 'summary.md'}, {rep / 'tables'}/*.tex, {rep / 'figures'}/*.pdf")


if __name__ == "__main__":
    main()
