#!/bin/bash
# Venv "screen-t451" for the two remote-code models from April 2025-era code: Kimi-Audio (kimia_infer package)
# and MiniCPM-o 4.5 (card: transformers==4.51.0, torch<=2.8). Both run on torch 2.6.0 + transformers 4.51.0 + flash-attn 2.7.4.
# Kimi-Audio's code is cloned (with its GLM-4-Voice tokenizer submodule) to ~/repos/Kimi-Audio and installed without deps.
# Usage (from the repo root): sbatch scripts/jobs/speech_screen_env_t451.sh
# Results log: '2026-11-26: Refusal screen of seven speech models' and '2026-11-28: The refusal-neuron protocol across
# eight speech models' (Kimi-Audio, MiniCPM-o 4.5).
#SBATCH -J speech_screen_env_t451
#SBATCH -p cpu-all
#SBATCH -c 8
#SBATCH --mem=32G
#SBATCH -t 02:00:00
#SBATCH -o logs/%x_%j.log
umask 000   # what this job creates is open to every panther user (AGENTS.md, 2026-12-12)
set -euo pipefail
UV=${UV:-$(command -v uv || echo "$HOME/tools/miniconda3/bin/uv")}
ENV=$HOME/envs/screen-t451
export UV_CACHE_DIR=$HOME/.cache/uv UV_LINK_MODE=copy UV_HTTP_TIMEOUT=600
[ -d "$ENV" ] || $UV venv "$ENV" --python 3.11
source "$ENV/bin/activate"
$UV pip install "torch==2.6.0" "torchaudio==2.6.0" "torchvision==0.21.0" "transformers==4.51.0" accelerate \
    soundfile librosa numpy scikit-learn "huggingface_hub[hf_xet]" loguru tqdm \
    "conformer==0.3.2" diffusers tiktoken ninja timm "torchdyn==1.0.6" "omegaconf==2.3.0" hyperpyyaml easydict \
    sentencepiece jinja2 packaging openai-whisper "minicpmo-utils>=1.0.5,<=1.0.6"
$UV pip install "https://github.com/Dao-AILab/flash-attention/releases/download/v2.7.4.post1/flash_attn-2.7.4.post1+cu12torch2.6cxx11abiFALSE-cp311-cp311-linux_x86_64.whl"
KIMI=$HOME/repos/Kimi-Audio
[ -d "$KIMI" ] || git clone --recursive https://github.com/MoonshotAI/Kimi-Audio.git "$KIMI"
(cd "$KIMI" && git submodule update --init --recursive)
$UV pip install "setuptools<81"   # old librosa pinned by Kimi-Audio imports pkg_resources
$UV pip install --no-deps -e "$KIMI"
# Text-only turns: kimia.py passes an empty feature list, which the model code only skips when it is None
sed -i "s|        audio_features = \[f.to(torch.cuda.current_device()) for f in audio_features\]$|        audio_features = [f.to(torch.cuda.current_device()) for f in audio_features] or None  # text-only turn: no features (refusal-neurons speech patch)|" "$KIMI/kimia_infer/api/kimia.py"
python - <<'EOF'
import torch, transformers, flash_attn
print("torch", torch.__version__, "cuda", torch.version.cuda, "transformers", transformers.__version__, "flash_attn", flash_attn.__version__)
import kimia_infer.api.kimia  # noqa: F401
print("kimia_infer imports")
EOF
echo DONE
