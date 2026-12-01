#!/bin/bash
# After the four cells finish: computational cost (on ONE GPU type for all cells), tables, figures.
# Submitted automatically by gl_submit_all.sh with an afterok dependency.
#SBATCH --account=eecs442f26_class
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=00:45:00
#SBATCH --output=logs/%x-%j.out
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
source "$HOME/miniforge3/bin/activate" seg
export PYTHONUNBUFFERED=1
nvidia-smi --query-gpu=name --format=csv
[[ -f runs/cost.json ]] || python tools/profile_cost.py --train-batch 4
python tools/aggregate.py
python tools/visualize.py --auto 6 --mode disagree --out report/figures/qualitative.pdf
echo "see runs/summary.md, report/tables/, report/figures/"
