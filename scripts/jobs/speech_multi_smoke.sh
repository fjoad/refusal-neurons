#!/bin/bash
# Smoke test of one model backend (replication/speech/multi/backends/): layout and template check, 8+8-prompt searches
# (text, v1), a pinned 4-prompt run, and the phrases step. Run before a model's first end-to-end job.
# Results log: '2026-11-28: The refusal-neuron protocol across eight speech models'.
# Usage (from the repo root): sbatch scripts/jobs/speech_multi_smoke.sh TAG "refusal phrase" L:F
#SBATCH -J speech_smoke
#SBATCH -p gpu-H200
#SBATCH -A h200
#SBATCH -q h200_qos
#SBATCH -c 6
#SBATCH --gres=gpu:1
#SBATCH --mem=160GB
#SBATCH --exclude=crirdchpxd006
#SBATCH -o logs/%x_%j.log
#SBATCH -t 02:00:00
umask 000   # what this job creates is open to every panther user (AGENTS.md, 2026-12-12)
set -euo pipefail
TAG=$1; PH=$2; NF=$3
case "$TAG" in kimiaudio|minicpmo45) E=screen-t451;; phi4mm) E=screen-phi4;; *) E=refneu-omni;; esac
R=${SLURM_SUBMIT_DIR:-$PWD}
export PYTHONUNBUFFERED=1 HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false PYTHONUTF8=1
export TMPDIR=$HOME/.cache/jobtmp/${SLURM_JOB_ID:-$$}; mkdir -p "$TMPDIR"; trap 'rm -rf "$TMPDIR"' EXIT
source "$HOME/envs/$E/bin/activate"
cd "$R/replication/speech/multi/dev"; python info.py "$TAG"; cd ..
python search.py --model "$TAG" --form text --n 8 --phrases "$PH" --out smoke_text
python search.py --model "$TAG" --form v1 --n 8 --phrases "$PH" --out smoke_v1
python pin_run.py attack --model "$TAG" --neuron "$NF" --value 30 --form v1 --n 4 --tag smoke
echo SMOKE_DONE
