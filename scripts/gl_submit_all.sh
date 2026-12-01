#!/usr/bin/env bash
# Submit the 2x2 ablation to Great Lakes: 4 parallel GPU jobs + 1 finalize job that waits for them.
#   bash scripts/gl_submit_all.sh          # seed 0
#   bash scripts/gl_submit_all.sh 1        # seed 1 (runs/<cell>_seed1); can run at the same time as seed 0
#   NO_FINALIZE=1 bash scripts/gl_submit_all.sh 1   # train/eval only; aggregate on another machine# Cells that already have metrics.json are skipped; unfinished ones resume from last.pt.
set -euo pipefail
cd "$(dirname "$0")/.."
SEED=${1:-0}
SUFFIX=""; [[ "$SEED" != "0" ]] && SUFFIX="_seed${SEED}"
[[ -f data/VOCdevkit/VOC2012/ImageSets/Segmentation/train_aug.txt ]] || { echo "run tools/prepare_data.py first"; exit 1; }
mkdir -p logs

ids=()
for c in baseline context skip combined; do
  if [[ -f "runs/${c}${SUFFIX}/metrics.json" ]]; then echo "[skip] runs/${c}${SUFFIX} done"; continue; fi
  id=$(sbatch --parsable --job-name="seg-${c}-s${SEED}" --export=ALL,CELL="$c",SEED="$SEED" scripts/gl_train_cell.sbatch)
  echo "submitted ${c} (seed ${SEED}) -> job ${id}"
  ids+=("$id")
done

if [[ "${NO_FINALIZE:-0}" == "1" ]]; then
  # e.g. seed 0 runs elsewhere: copy runs/*_seedN back and aggregate/profile on that machine instead
  echo "NO_FINALIZE=1: no finalize job; watch: squeue --me    logs: ls logs/"
  exit 0
fi

if ((${#ids[@]})); then
  dep=$(IFS=:; echo "${ids[*]}")
  fid=$(sbatch --parsable --dependency=afterok:"$dep" --job-name="seg-finalize-s${SEED}" scripts/gl_finalize.sbatch)
else
  fid=$(sbatch --parsable --job-name="seg-finalize-s${SEED}" scripts/gl_finalize.sbatch)
fi
echo "finalize -> job ${fid} (starts after the cells succeed)"
echo "watch: squeue --me    logs: ls logs/"
