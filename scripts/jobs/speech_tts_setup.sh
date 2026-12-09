#!/bin/bash
# Our own text-to-speech setup (BOARD.md S10): the xtts environment in the home of whoever runs this, with torch 2.6.0
# for the gpu-all cards, and the two models the audio step needs: XTTS-v2 (the voice; Coqui Public Model License,
# non-commercial use, accepted by the person who runs this) and Whisper large-v3 (the speech check).
# The download script scripts/download_models.sh leaves out *.pth files, which XTTS-v2's weights are, hence this one.
# Usage: sbatch scripts/jobs/speech_tts_setup.sh      (about 8 GB in the home directory; check df first)
#SBATCH -J speech_tts_setup
#SBATCH -p cpu-all
#SBATCH -c 8
#SBATCH --mem=32G
#SBATCH -t 03:00:00
#SBATCH --chdir=/export/home/fjoad/refusal-neurons
#SBATCH -o logs/%x-%j.out
set -uo pipefail
umask 002
df -h $HOME | tail -1
BASE=$HOME/anaconda3/envs/refomni5/bin
[ -x $BASE/uv ] || $BASE/python -m pip install -q uv || { echo "FAILED to install uv"; exit 1; }
TORCH=2.6.0 UV=$BASE/uv PY=3.12 bash scripts/jobs/speech_xtts_env.sh || { echo "FAILED environment"; exit 1; }
export HF_HUB_DISABLE_XET=1
HF=$HOME/anaconda3/envs/refneu/bin/huggingface-cli
$HF download coqui/XTTS-v2 --include config.json model.pth vocab.json speakers_xtts.pth dvae.pth mel_stats.pth hash.md5 LICENSE.txt > /dev/null \
  && echo "done XTTS-v2" || { echo "FAILED XTTS-v2"; exit 1; }
$HF download openai/whisper-large-v3 --include "*.json" "*.txt" model.safetensors > /dev/null \
  && echo "done whisper-large-v3" || { echo "FAILED whisper-large-v3"; exit 1; }
source $HOME/envs/xtts/bin/activate
python -c "import TTS, torch, transformers, cutlet, pypinyin, hangul_romanize, jiwer, librosa; print('coqui-tts', TTS.__version__, 'torch', torch.__version__, 'transformers', transformers.__version__); print(cutlet.Cutlet().romaji('日本語のテスト'))" || { echo "FAILED import test"; exit 1; }
du -sh $HOME/envs/xtts $HOME/.cache/huggingface/hub/models--coqui--XTTS-v2 $HOME/.cache/huggingface/hub/models--openai--whisper-large-v3
df -h $HOME | tail -1
echo "DONE $(date)"
