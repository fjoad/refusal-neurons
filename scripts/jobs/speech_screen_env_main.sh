#!/bin/bash
# Add what the native-transformers screen models need to the existing refneu-omni venv (no new env, no torch change):
#   Voxtral needs mistral-common[audio]; Gemma 3n's model class builds its vision tower through timm even for audio-only use.
# Qwen2.5-Omni-3B and Qwen3-Omni need nothing new (transformers 5.17 has both classes).
# Usage (from the repo root): sbatch scripts/jobs/speech_screen_env_main.sh
# Results log: '2026-11-26: Refusal screen of seven speech models' and '2026-11-28: The refusal-neuron protocol across
# eight speech models' (Qwen2.5-Omni-3B, Qwen3-Omni, Gemma 3n, Voxtral run in refneu-omni).
#SBATCH -J speech_screen_env_main
#SBATCH -p cpu-all
#SBATCH -c 4
#SBATCH --mem=16G
#SBATCH -t 01:00:00
#SBATCH -o logs/%x_%j.log
umask 000   # what this job creates is open to every panther user (AGENTS.md, 2026-12-12)
set -euo pipefail
UV=${UV:-$(command -v uv || echo "$HOME/tools/miniconda3/bin/uv")}
ENV=$HOME/envs/refneu-omni
export UV_CACHE_DIR=$HOME/.cache/uv UV_LINK_MODE=copy UV_HTTP_TIMEOUT=600
TORCH=$($ENV/bin/python -c "import torch; print(torch.__version__.split('+')[0])")
TF=$($ENV/bin/python -c "import transformers; print(transformers.__version__)")
$UV pip install --python $ENV/bin/python "torch==$TORCH" "transformers==$TF" "mistral-common[audio]>=1.8.1" timm
$ENV/bin/python - <<'EOF'
import torch, transformers, mistral_common, timm
from transformers import (Qwen2_5OmniThinkerForConditionalGeneration, Qwen3OmniMoeForConditionalGeneration,
                          Qwen3OmniMoeProcessor, Gemma3nForConditionalGeneration, VoxtralForConditionalGeneration)
print("torch", torch.__version__, "transformers", transformers.__version__, "mistral_common", mistral_common.__version__,
      "timm", timm.__version__, "- all screen classes import")
EOF
echo DONE
