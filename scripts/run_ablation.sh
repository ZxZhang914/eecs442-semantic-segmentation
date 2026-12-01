#!/usr/bin/env bash
# Full 2x2 ablation: train -> evaluate (with saved predictions) -> cost -> aggregate -> figures.
#   bash scripts/run_ablation.sh                      # seed 0, default recipe
#   SEED=1 bash scripts/run_ablation.sh               # extra seed (runs/<cell>_seed1)
#   OVERLAY=my_hw.yaml bash scripts/run_ablation.sh   # optional YAML merged on top (same for all cells!)
set -euo pipefail
cd "$(dirname "$0")/.."

SEED=${SEED:-0}
OVERLAY_ARG=()
[[ -n "${OVERLAY:-}" ]] && OVERLAY_ARG=(--overlay "$OVERLAY")
SUFFIX=""
[[ "$SEED" != "0" ]] && SUFFIX="_seed${SEED}"

for cell in baseline context skip combined; do
  if [[ -f "runs/${cell}${SUFFIX}/metrics.json" ]]; then
    echo "[skip] runs/${cell}${SUFFIX} already done"; continue
  fi
  RESUME_ARG=()   # interrupted? re-running this script continues from the last checkpoint (every 5k iters)
  [[ -f "runs/${cell}${SUFFIX}/last.pt" ]] && RESUME_ARG=(--resume "runs/${cell}${SUFFIX}/last.pt")
  python tools/train.py "configs/${cell}.yaml" "${OVERLAY_ARG[@]}" "${RESUME_ARG[@]}" --opts "seed=${SEED}" --no-final-eval
  python tools/evaluate.py "runs/${cell}${SUFFIX}" --save-preds
done

[[ -f runs/cost.json ]] || python tools/profile_cost.py --train-batch 4
python tools/aggregate.py
python tools/visualize.py --auto 6 --mode disagree --out report/figures/qualitative.pdf
