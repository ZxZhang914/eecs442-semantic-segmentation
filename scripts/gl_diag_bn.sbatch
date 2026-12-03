#!/bin/bash
# BatchNorm diagnostic for the context_d1 control runs (read-only: writes only runs/<run>/diag_bn.json).
#   sbatch scripts/gl_diag_bn.sbatch
# Written with AI assistance (Claude); see the report's AI use statement.
#SBATCH --account=eecs442f26_class
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=00:45:00
#SBATCH --job-name=seg-diag-bn
#SBATCH --output=logs/%x-%j.out
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
source "$HOME/miniforge3/bin/activate" seg
export PYTHONUNBUFFERED=1
nvidia-smi --query-gpu=name,memory.total --format=csv
# MODES can be overridden at submit time, e.g. sbatch --export=ALL,MODES="as_trained recal_all" ...
# Default: the batch-statistics test, plus as_trained as a sanity check against the first run.
MODES=${MODES:-"as_trained batchstats_context batchstats_all"}
python tools/diag_bn.py runs/context_d1_seed1 runs/context_d1_seed2 --workers 6 --modes $MODES
