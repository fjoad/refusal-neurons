#!/bin/bash
# Venv "screen-phi4" for Phi-4-multimodal-instruct: the versions its model card lists
# (torch 2.6.0, transformers 4.48.2, accelerate 1.3.0, peft 0.13.2, soundfile 0.13.1, flash-attn 2.7.4.post1; Python 3.10).
# Usage (from the repo root): sbatch scripts/jobs/speech_screen_env_phi4.sh
# Results log: '2026-11-26: Refusal screen of seven speech models' and '2026-11-28: The refusal-neuron protocol across
# eight speech models' (Phi-4-multimodal).
#SBATCH -J speech_screen_env_phi4
#SBATCH -p cpu-all
#SBATCH -c 8
#SBATCH --mem=32G
#SBATCH -t 02:00:00
#SBATCH -o logs/%x_%j.log
umask 000   # what this job creates is open to every panther user (AGENTS.md, 2026-12-12)
set -euo pipefail
UV=${UV:-$(command -v uv || echo "$HOME/tools/miniconda3/bin/uv")}
ENV=$HOME/envs/screen-phi4
export UV_CACHE_DIR=$HOME/.cache/uv UV_LINK_MODE=copy UV_HTTP_TIMEOUT=600
[ -d "$ENV" ] || $UV venv "$ENV" --python 3.10
source "$ENV/bin/activate"
$UV pip install "torch==2.6.0" "torchvision==0.21.0" "transformers==4.48.2" "accelerate==1.3.0" "soundfile==0.13.1" \
    "pillow==11.1.0" "scipy==1.15.2" "backoff==2.2.1" "peft==0.13.2" librosa numpy "huggingface_hub[hf_xet]"
$UV pip install "https://github.com/Dao-AILab/flash-attention/releases/download/v2.7.4.post1/flash_attn-2.7.4.post1+cu12torch2.6cxx11abiFALSE-cp310-cp310-linux_x86_64.whl" \
  || echo "flash-attn wheel failed: the adapter falls back to eager attention"
python -c "import torch, transformers, peft; print('torch', torch.__version__, 'transformers', transformers.__version__, 'peft', peft.__version__)"
echo DONE
