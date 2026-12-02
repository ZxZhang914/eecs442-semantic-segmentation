# Dilated Context vs. Skip Connections — a Controlled 2×2 Ablation for Semantic Segmentation

EECS 442 (FA26) course project · Chengwei Hu / Zhuoxiao Zhang / Jiatong Ding  
Reference paper: Yu & Koltun, *Multi-Scale Context Aggregation by Dilated Convolutions*, ICLR 2016.

## 1. Results (PASCAL VOC 2012 val, 3 seeds)

Mean ± std over 3 seeds. Full numbers: [runs/summary.md](runs/summary.md) · LaTeX tables:
[report/tables/](report/tables/) · figures: [report/figures/](report/figures/) (per-class ΔIoU, size split, trimap
curve, qualitative examples). Regenerate all of them with `python tools/aggregate.py`.

| Cell | Context | Skip | mIoU | trimap@2px | BF@2px | IoU small | IoU large | Params (M) | GMACs | Latency fp32 (ms) |
|---|---|---|---|---|---|---|---|---|---|---|
| Baseline |  |  | 59.1 ± 1.2 | 37.1 | 42.5 | 29.9 | 72.4 | 24.6 | 104.3 | 24.8 |
| Context | ✓ |  | **73.5 ± 0.2** | 45.1 | 45.5 | 30.4 | **81.8** | 28.8 | 121.4 | 28.1 |
| Skip |  | ✓ | 57.8 ± 1.4 | 38.0 | 44.9 | **30.8** | 72.0 | 26.1 | 174.4 | 40.5 |
| Combined | ✓ | ✓ | 71.7 ± 0.5 | **46.0** | **47.4** | 30.0 | 81.4 | 30.3 | 191.6 | 43.8 |

Factorial effects in percentage points (computed per seed, then mean ± std):

| Metric | Context (main) | Skip (main) | Interaction |
|---|---|---|---|
| mIoU | +14.2 ± 0.6 | −1.5 ± 1.2 | −0.5 ± 2.5 |
| BF@2px | +2.7 ± 0.2 | +2.1 ± 0.5 | −0.5 ± 0.4 |
| IoU large | +9.4 ± 0.2 | −0.4 ± 1.2 | +0.1 ± 2.5 |
| IoU small | −0.1 ± 0.4 | +0.3 ± 0.4 | −1.4 ± 0.6 |

Answers to the proposal's questions:
- **(a) Gain of each component.** Dilated context: +14.2 ± 0.6 mIoU, consistent across seeds. Skip connections:
  −1.5 ± 1.2 mIoU, i.e. no gain.
- **(b) Where each component helps.**
  - Context helps large objects (+9.4 instance IoU; small objects −0.1).
  - Context also helps easily confused classes. Baseline confusions such as horse→dog (16.7% → 0.5%), cow→dog
    (13.1% → 0.9%) and bus→car (9.6% → 1.9%) almost disappear. sofa↔chair is *not* resolved (8.1% → 7.2%).
  - Skip helps boundaries consistently: BF@2px +2.1 ± 0.5, trimap@2px +0.9 ± 0.4.
  - Skip gives no reliable gain on small objects (+0.3 ± 0.4).
- **(c) Complementarity.**
  - On mIoU the interaction is −0.5 ± 2.5. Per seed it is −4.1 / +1.2 / +1.3, so it is not distinguishable from 0:
    the two components are ≈ additive. Because skip alone is slightly negative, Combined stays below Context.
  - Boundary gains do stack: Combined has the best BF@2px (47.4, +4.9 over the baseline).
- **Cost.**
  - Context adds 4.2M parameters but only +13% latency.
  - Skip adds +70 GMACs, +63% latency and 2.3× inference memory, because its convolutions run at 1/4 and 1/2
    resolution.
- **Stability.** The cells without context vary much more across seeds (std 1.2–1.4 mIoU) than the cells with
  context (std 0.2–0.5).
- **Hardware.**
  - Seed 0 was trained on an RTX 4060 Laptop GPU; seeds 1–2 on Great Lakes V100-PCIE-16GB. The four cells of a seed
    always ran on the same GPU type.
  - Cost (params, GMACs, latency, memory) was measured once, on the RTX 4060: 512×512 input, batch 1
    ([runs/cost.json](runs/cost.json)).

## 2. How the proposal maps to the code

|                     | No dilated context          | Dilated context               |
|---------------------|-----------------------------|-------------------------------|
| **No skip**         | `configs/baseline.yaml`     | `configs/context.yaml`        |
| **Skip**            | `configs/skip.yaml`         | `configs/combined.yaml`       |

All four cells use the **same** model class, [segab/models/segmentor.py](segab/models/segmentor.py). The only
difference is the two switches `model.use_context` / `model.use_skip`.
`tests/test_framework.py::test_cells_share_everything_but_the_switches` checks that the four configs are otherwise
identical.

```
image ─► Dilated ResNet-50 (OS 8, ImageNet) ─► proj 1×1 (2048→256) ─► [Context Module] ─► [Skip Decoder] ─► Head ─► bilinear ↑
            │ stem (1/2)  layer1 (1/4) ──────────────────────────────────────────┘ (skip cells only)
```

| Proposal requirement | Implementation |
|---|---|
| Shared ImageNet ResNet-50, dilated to keep resolution | [segab/models/backbone.py](segab/models/backbone.py): layer3 dilation 2, layer4 dilation 4 → output stride 8 |
| Baseline: deepest features + lightweight head + bilinear upsampling | [segab/models/segmentor.py](segab/models/segmentor.py) `PredictionHead` |
| (i) Dilated context module on the **projected deep features**, dilations adapted to feature resolution | [segab/models/context.py](segab/models/context.py): the paper's basic module (Table 1). `auto_dilations(64)` gives the paper's `[1,1,2,4,8,16,1]`. Residual form, see Design notes |
| (ii) Skip connections fusing higher-resolution encoder features | [segab/models/decoder.py](segab/models/decoder.py): U-Net style, fuses layer1 (1/4) and stem (1/2) |
| Same training recipe | [configs/base.yaml](configs/base.yaml) |
| Train on SBD-augmented VOC, evaluate on VOC 2012 val | [tools/prepare_data.py](tools/prepare_data.py), [segab/data/voc.py](segab/data/voc.py) |
| mIoU, per-class IoU | [segab/metrics.py](segab/metrics.py) `ConfusionMatrix` (the confusion matrix is saved too, for the confused-class analysis) |
| Object-size-split IoU | `SegEvaluator._update_instances`: VOC `SegmentationObject` instances, split by area fraction into small (<1%) / medium (1–10%) / large (≥10%) |
| Boundary accuracy | trimap mIoU (bands of 2–32 px around GT boundaries) + boundary F-score (2 / 5 px tolerance) |
| Computational cost: params, inference time, peak GPU memory | [tools/profile_cost.py](tools/profile_cost.py) (also reports GMACs) |
| Analysis of (a)(b)(c) + qualitative comparison | [tools/aggregate.py](tools/aggregate.py) (main effects / interaction), [tools/visualize.py](tools/visualize.py) |

## 3. Setup

Python 3.11, torch 2.6.0 + torchvision 0.21.0 (CUDA 12.4 wheels):

```bash
pip install torch==2.6.0 torchvision==0.21.0 --index-url https://download.pytorch.org/whl/cu124
pip install -r requirements.txt
python -m pytest tests -q          # 11 tests, no data or GPU needed
```

## 4. Data

```bash
python tools/prepare_data.py --download     # VOC2012 (~2 GB) + SBD (~1.4 GB) into data/, builds train_aug
```
It should finish with `train_aug: 10582 images` / `val: 1449`.
- Only the needed files are extracted (2.0 GB in the end), and the archives are deleted afterwards.
- Downloads use `wget -c`, so re-running the same command resumes an interrupted download.
- Mirrors: VOC from `https://data.pjreddie.com/files/VOCtrainval_11-May-2012.tar` (fast) or
  `https://thor.robots.ox.ac.uk/pascal/VOC/voc2012/VOCtrainval_11-May-2012.tar`; SBD from
  `https://www2.eecs.berkeley.edu/Research/Projects/CS/vision/grouping/semantic_contours/benchmark.tgz` (the old
  `www.eecs.berkeley.edu` link is dead).

## 5. Running

```bash
# smoke test (fake data, 20 iterations, no download needed)
python tools/train.py configs/combined.yaml --fake --opts train.iters=20 train.eval_interval=10

# one cell
python tools/train.py configs/baseline.yaml
python tools/evaluate.py runs/baseline --save-preds

# everything: train 4 cells -> evaluate -> cost -> summary tables/figures -> qualitative figure
bash scripts/run_ablation.sh
SEED=1 bash scripts/run_ablation.sh         # another seed -> runs/<cell>_seed1
```

- **Override config values** from the command line, e.g. `--opts train.iters=20000 data.val_max_samples=300`.
- **Batch:** 4 × gradient accumulation 2 (effective 8), fp16. Fits in 8 GB. All four cells must use the same setting.
- **Checkpoint:** results are reported for the **last** checkpoint (`last.pt`). We do not pick the best epoch on
  val, which would be model selection on the test set.
- **Re-running:** if a run is interrupted, re-run the same command. Finished cells are skipped; unfinished ones
  resume from `last.pt`, which is saved every 5k iterations.

Wall-clock time per cell (30k iterations, including evaluation):

| GPU | baseline | context | skip | combined |
|---|---|---|---|---|
| RTX 4060 Laptop | ~3.2 h | ~3.2 h | ~4.6 h | ~4.9 h |
| V100 | 1.2 h | 1.3 h | 1.8 h | 1.9 h |

### Great Lakes (four cells in parallel)

The project lives in the GL **home** directory: the class scratch space ran out of space during data preparation.

```bash
# on your machine: upload the code (no data/, runs/, PDFs)
# note: excludes must be anchored (/data); a bare "data" would also skip the code folder segab/data/
rsync -av --exclude /data --exclude /runs_debug --exclude /runs --exclude /logs --exclude '__pycache__' \
  --exclude '*.pdf' --exclude '*.log' ./ <uniqname>@greatlakes.arc-ts.umich.edu:442proj/
# on a GL login node
cd ~/442proj
bash scripts/gl_setup_env.sh                                  # once: conda env "seg" + ImageNet weights
source ~/miniforge3/bin/activate seg && python tools/prepare_data.py --download
bash scripts/gl_submit_all.sh 1                               # seed 1: 4 GPU jobs + 1 finalize job
squeue --me; tail -f logs/seg-baseline-s1-*.out
# back on your machine: fetch results (no checkpoints) and re-aggregate
rsync -av --exclude '*.pt' '<uniqname>@greatlakes.arc-ts.umich.edu:442proj/runs/*_seed1' runs/
python tools/aggregate.py
```
- **Interrupted jobs:** if a job times out, re-run the same `gl_submit_all.sh` command. It skips finished cells and
  resumes the rest from `last.pt`.
- **Aggregating elsewhere:** `NO_FINALIZE=1` skips the GL finalize job (cost + aggregation). Use it when cost and
  aggregation are done on another machine, as we did.
- **Same machine per seed:** all four cells of one seed must run on the same machine type.
- **Job status:** use `squeue` (live) rather than `sacct`; on GL the accounting database can lag by ~45 min.

## 6. Outputs

```
runs/<cell>[_seedN]/  config.yaml  log.txt  train_log.jsonl  train_stats.json  metrics.json  instances.csv
                      (+ last.pt, best.pt, preds/ — not in git)
runs/cost.json  runs/summary.md
report/tables/ablation.tex  effects.tex
report/figures/per_class_delta.pdf  size_split.pdf  trimap.pdf  qualitative.pdf
```
**Not in git:**
- the dataset;
- checkpoints (`*.pt`);
- the 1449 prediction PNGs per run (`preds/`, ~70 MB in total). They are only needed to redraw
  `qualitative.pdf` with other images (`tools/visualize.py`). Ask Zhuoxiao for them.

How [tools/aggregate.py](tools/aggregate.py) answers the proposal's questions:
- **(a)** main effects, e.g. context = ½[(ctx − base) + (comb − skip)]; the same for skip.
- **(b)** per-class ΔIoU, small/medium/large instance IoU, trimap / boundary F (boundaries), and how the baseline's
  most confused class pairs change in each cell.
- **(c)** interaction = comb − ctx − skip + base (> 0 complementary, ≈ 0 additive, < 0 overlapping).
  - Effects are computed per seed and reported as mean ± std.
  - The verdict only calls the interaction non-zero if it exceeds the seed std.

## 7. Design notes: changes made after pilot runs (to be explained in the report's Method section)

All evidence below comes from 1000-iteration pilot runs (2026-11-29), evaluated on the first 300 val images. These
runs are very noisy: changing only the seed moved the baseline from 41.0% to 53.8% mIoU. They can only reveal
clear failures.

| Change | Before → after | Evidence |
|---|---|---|
| Structure of the context module | Paper version (plain stack, identity init, no normalization) → **residual form** `y = x + g(x)`, BN inside `g`, last 1×1 zero-initialized | Paper version 9.9% (baseline 41.0%), and the combined cell diverged to NaN. With BN: 12.5%. With 1/10 learning rate: 19.9%. Residual version: 49.0% |
| LR multiplier of new layers | ×10 → **×1** (lr 0.01 everywhere, as in mmsegmentation) | With ×10 the skip decoder stalled (combined 6.2% at 500 it). With ×1: skip 45.4% at 1000 it, combined 35.5% at 500 it |
| Batch | 8 → **4 × gradient accumulation 2** | Batch 8 peaked at 6.8 GB for combined. After evaluation, memory exceeded 8 GB, and WSL silently spilled into system RAM (~5× slower) |

- **Identity at initialization:** residual + zero-init keeps the intent of the paper's Eq. (4). The module is
  exactly the identity at initialization, and the dilation sequence is still the paper's `[1,1,2,4,8,16,1]`.
- **Where the module is applied:** the paper applies it to the 21-channel class scores. Following the proposal, we
  apply it to the 256-channel projected features.
- **A finding for the report:** the original formulation fails to train in this setting.

## 8. Deliverables (course guideline)

| Item | Due | Notes |
|---|---|---|
| Slides (PDF) | **Dec 6** | `presentation_devinhu_waenx_jerryumi.pdf`; in-class presentations Dec 7–9 |
| Report (PDF) | **Dec 14** | CVPR template, ≤ 2 pages excluding references, **no abstract**. Skeleton in [report/main.tex](report/main.tex). File name `report_devinhu_waenx_jerryumi.pdf` |

The report must contain:
- Introduction
- Related Work
- Method, with an architecture figure
- Experiments: data, hyper-parameters, metrics, baseline, tables and figures
- Conclusions

Grading: Motivation 20% · Format & Clarity 40% · Completeness 40%. Completeness requires an **ablation** (our 2×2
table) and an explanation of any results that did not meet expectations. Here that means mainly the skip
connections not improving mIoU.

## 9. Repository layout

```
configs/        base.yaml (shared recipe) + one file per cell
segab/          config.py  utils.py  engine.py (train / evaluate loops)  metrics.py
  data/         voc.py (VOC / SBD, fake dataset)  transforms.py
  models/       backbone.py  context.py  decoder.py  segmentor.py
tools/          prepare_data.py  train.py  evaluate.py  profile_cost.py  aggregate.py  visualize.py
scripts/        run_ablation.sh (local, all cells)  gl_*.sh / gl_*.sbatch (Great Lakes)
tests/          test_framework.py
runs/           per-run results (see Outputs)
report/         main.tex  refs.bib  tables/  figures/
```
