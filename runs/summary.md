# 2x2 ablation summary

seeds per cell: {'baseline': 3, 'context': 3, 'skip': 3, 'combined': 3}

| Cell | Ctx | Skip | mIoU | trimap@2 | BF@2 | IoU_small | IoU_medium | IoU_large | Params (M) | Latency fp32 (ms) | Infer mem (MB) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Baseline |  |  | 59.1 ± 1.2 | 37.1 ± 0.2 | 42.5 ± 0.1 | 29.9 ± 0.5 | 63.3 ± 0.9 | 72.4 ± 1.3 | 24.6 | 24.8 | 253.4 |
| Context | ✓ |  | 73.5 ± 0.2 | 45.1 ± 0.2 | 45.5 ± 0.1 | 30.4 ± 0.4 | 64.2 ± 0.2 | 81.8 ± 0.2 | 28.8 | 28.1 | 384.7 |
| Skip |  | ✓ | 57.8 ± 1.4 | 38.0 ± 0.7 | 44.9 ± 0.6 | 30.8 ± 0.3 | 63.7 ± 0.9 | 72.0 ± 1.2 | 26.1 | 40.5 | 587.3 |
| Combined | ✓ | ✓ | 71.7 ± 0.5 | 46.0 ± 0.3 | 47.4 ± 0.2 | 30.0 ± 0.2 | 63.9 ± 0.1 | 81.4 ± 0.3 | 30.3 | 43.8 | 597.8 |

## Factorial effects (percentage points; mean ± std over paired seeds [0, 1, 2])

| Metric | Context (main) | Skip (main) | Interaction | Combined − Baseline |
|---|---|---|---|---|
| mIoU | +14.19 ± 0.63 | -1.53 ± 1.22 | -0.54 ± 2.50 | +12.66 ± 1.48 |
| trimap@2 | +8.06 ± 0.63 | +0.89 ± 0.38 | -0.02 ± 0.72 | +8.96 ± 0.43 |
| BF@2 | +2.73 ± 0.23 | +2.14 ± 0.47 | -0.49 ± 0.41 | +4.88 ± 0.26 |
| IoU_small | -0.11 ± 0.38 | +0.26 ± 0.38 | -1.37 ± 0.60 | +0.15 ± 0.75 |
| IoU_medium | +0.57 ± 0.87 | +0.03 ± 0.08 | -0.71 ± 0.18 | +0.60 ± 0.93 |
| IoU_large | +9.38 ± 0.16 | -0.42 ± 1.20 | +0.08 ± 2.53 | +8.96 ± 1.17 |

(c) interaction on mIoU = -0.54 ± 2.50 pp → **≈ additive: |interaction| is within one seed std, i.e. not distinguishable from 0**
per seed: s0 -4.08, s1 +1.16, s2 +1.30

## Most confused class pairs (baseline, row-normalised) and change per cell

| GT → Pred | Baseline | Context | Skip | Combined |
|---|---|---|---|---|
| horse → dog | 16.7% | 0.5% | 15.0% | 0.4% |
| cow → dog | 13.1% | 0.9% | 12.6% | 0.8% |
| sheep → dog | 9.9% | 1.7% | 6.5% | 2.7% |
| bus → car | 9.6% | 1.9% | 5.7% | 1.6% |
| sofa → chair | 8.1% | 7.2% | 8.8% | 7.1% |
| horse → cow | 7.7% | 2.5% | 8.6% | 2.7% |
| dog → cat | 7.6% | 1.5% | 19.9% | 2.1% |
| cat → dog | 6.5% | 1.5% | 2.9% | 1.2% |
| chair → sofa | 5.8% | 5.8% | 4.0% | 8.5% |
| bicycle → motorbike | 5.5% | 0.3% | 5.6% | 1.5% |
