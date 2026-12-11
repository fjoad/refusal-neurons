#!/bin/bash
# RedVox computer-voice copies (XTTS voice 2 reading the English transcripts; xtts env), then Whisper-large-v3 on every
# real and synth clip (refneu-omni env). Code: replication/speech/redvox/voice.py, asr.py. Needs speech_redvox_prep.sh first.
# Results log: 'RedVox real voices (8 December 2026)' (entry not written yet).
# Usage (from the repo root): sbatch scripts/jobs/speech_redvox_audio.sh
#SBATCH -J speech_rv_audio
#SBATCH -p gpu-H200
#SBATCH -A h200
#SBATCH -q h200_qos
#SBATCH -c 6
#SBATCH --gres=gpu:1
#SBATCH --mem=64GB
#SBATCH --exclude=crirdchpxd006
#SBATCH -o logs/%x_%j.log
#SBATCH -t 04:00:00
umask 000   # what this job creates is open to every panther user (AGENTS.md, 2026-12-12)
set -euo pipefail
R=${SLURM_SUBMIT_DIR:-$PWD}
export PYTHONUNBUFFERED=1 PYTHONUTF8=1 HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false COQUI_TOS_AGREED=1
export TMPDIR=$HOME/.cache/jobtmp/${SLURM_JOB_ID:-$$}; mkdir -p "$TMPDIR"; trap 'rm -rf "$TMPDIR"' EXIT
cd "$R"
echo "host $(hostname)  gpu $(nvidia-smi --query-gpu=name --format=csv,noheader)  $(date)"
source "$HOME/envs/xtts/bin/activate"; python replication/speech/redvox/voice.py --langs en; deactivate
source "$HOME/envs/refneu-omni/bin/activate"; python replication/speech/redvox/asr.py; deactivate
echo "DONE $(date)"
