#!/bin/bash
# Speech track: separate venv for XTTS-v2 text-to-speech (coqui-tts pins its own torch/transformers).
# Results log: '2026-11-19: Speech, first results' (the spoken prompts).
# Usage (from the repo root): sbatch scripts/jobs/speech_xtts_env.sh   (UV / PY as in speech_env.sh)
#SBATCH -J speech_xtts_env
#SBATCH -p cpu-all
#SBATCH -c 8
#SBATCH --mem=32G
#SBATCH -t 02:00:00
#SBATCH -o logs/%x_%j.log
umask 000   # what this job creates is open to every panther user (AGENTS.md, 2026-12-12)
set -euo pipefail
UV=${UV:-$(command -v uv || echo "$HOME/tools/miniconda3/bin/uv")}
PY=${PY:-$HOME/tools/miniconda3/bin/python3.12}
ENV=$HOME/envs/xtts
export UV_CACHE_DIR=$HOME/.cache/uv UV_LINK_MODE=copy UV_HTTP_TIMEOUT=600
[ -d "$ENV" ] || $UV venv "$ENV" --python "$PY"
source "$ENV/bin/activate"
# torch < 2.9: newer torchaudio needs torchcodec + system FFmpeg for audio IO. TORCH=2.6.0 for the gpu-all cards
# (their driver supports CUDA 12.2 at most). The second line: what XTTS needs to read Japanese, Korean and Chinese
# text, and what tts/asr_check.py needs for languages other than English.
T=${TORCH:-2.8.0}
# transformers under 5: with 5.27 (what an unpinned install gave on 2026-12-09) XTTS fails at the first generated
# token ("NoneType has no attribute get_seq_length" in gpt_inference.py); coqui-tts 0.28.0 asks for 4.57 or later.
$UV pip install "torch==$T" "torchaudio==$T" "coqui-tts" soundfile "transformers>=4.57,<5"
# six: coqui-tts 0.28.0 imports it without asking for it
# spacy: XTTS cuts a prompt longer than its limit into sentences with it, and only then asks for it (a run fails at
# its first long prompt without it); spacy[ja] for Japanese.
$UV pip install cutlet "fugashi[unidic-lite]" pypinyin hangul-romanize jiwer librosa six spacy "spacy[ja]"
python -c "from TTS.tts.models.xtts import Xtts; from TTS.tts.configs.xtts_config import XttsConfig; from TTS.tts.layers.xtts.tokenizer import split_sentence; [split_sentence('One. ' * 80, l, 100) for l in ('en', 'ja', 'zh-cn', 'ar', 'es', 'ko')]" || { echo "FAILED: the XTTS classes do not import"; exit 1; }
python -c "import TTS, torch, transformers; print('coqui-tts', TTS.__version__, 'torch', torch.__version__, 'transformers', transformers.__version__)"
echo DONE
