#!/usr/bin/env bash
# One-time setup on a Great Lakes LOGIN node (needs internet; no GPU needed):
#   bash scripts/gl_setup_env.sh
# Installs Miniforge in $HOME (if missing), creates env "seg" with the SAME torch/torchvision
# versions as the local 4060 machine (2.6.0 / 0.21.0, CUDA 12.4 wheels), and pre-downloads the
# ImageNet ResNet-50 weights into ~/.cache/torch so compute jobs don't depend on internet access.
set -euo pipefail
cd "$(dirname "$0")/.."

if [[ ! -x "$HOME/miniforge3/bin/conda" ]]; then
  wget -q https://github.com/conda-forge/miniforge/releases/latest/download/Miniforge3-Linux-x86_64.sh -O /tmp/miniforge_$USER.sh
  bash /tmp/miniforge_$USER.sh -b -p "$HOME/miniforge3"
  rm /tmp/miniforge_$USER.sh
fi
source "$HOME/miniforge3/bin/activate"
conda env list | grep -q "^seg " || conda create -y -n seg python=3.11
conda activate seg

pip install torch==2.6.0 torchvision==0.21.0 --index-url https://download.pytorch.org/whl/cu124
pip install -r requirements.txt

python -c "import torchvision; torchvision.models.resnet50(weights='IMAGENET1K_V1'); print('ResNet-50 weights cached')"
python -c "import torch, torchvision; print('torch', torch.__version__, 'torchvision', torchvision.__version__)"
echo "env ready: source ~/miniforge3/bin/activate seg"
