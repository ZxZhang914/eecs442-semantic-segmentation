#!/bin/bash
# Train + fully evaluate ONE ablation cell on Great Lakes. Normally submitted by gl_submit_all.sh:
#   sbatch --job-name=seg-baseline-s0 --export=ALL,CELL=baseline,SEED=0 scripts/gl_train_cell.sbatch
# Re-submitting the same CELL/SEED resumes from runs/<cell>/last.pt (e.g. after hitting the time limit).
#SBATCH --account=eecs442f26_class
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=08:00:00
#SBATCH --output=logs/%x-%j.out
set -euo pipefail
: "${CELL:?pass CELL=baseline|context|skip|combined via --export}"
SEED=${SEED:-0}
cd "$SLURM_SUBMIT_DIR"
source "$HOME/miniforge3/bin/activate" seg
export PYTHONUNBUFFERED=1

SUFFIX=""; [[ "$SEED" != "0" ]] && SUFFIX="_seed${SEED}"
RUN="runs/${CELL}${SUFFIX}"
echo "host $(hostname)  cell $CELL  seed $SEED  run $RUN"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv

RESUME=()
[[ -f "$RUN/last.pt" ]] && RESUME=(--resume "$RUN/last.pt")
# num_workers only affects loading speed, not the recipe
python tools/train.py "configs/${CELL}.yaml" "${RESUME[@]}" --opts "seed=${SEED}" train.num_workers=6 --no-final-eval
python tools/evaluate.py "$RUN" --save-preds --opts train.num_workers=6
echo "done: $RUN/metrics.json"
