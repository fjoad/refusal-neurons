#!/bin/bash
# RedVox generation only (no judges) for one model with extra redvox_run.py arguments, e.g. to run the other languages
# of a slow model in parallel with its main job (different output files; the main job's judges label them at the end,
# or speech_redvox_judge.sh does). Code: replication/speech/multi/redvox_run.py.
# Results log: 'RedVox real voices (8 December 2026)' (entry not written yet).
# Usage (from the repo root): sbatch -J rvg_TAG scripts/jobs/speech_redvox_gen.sh TAG --langs de es fr it --parts gen
#SBATCH -J speech_rv_gen
#SBATCH -p gpu-H200
#SBATCH -A h200
#SBATCH -q h200_qos
#SBATCH -c 6
#SBATCH --gres=gpu:1
#SBATCH --mem=160GB
#SBATCH --exclude=crirdchpxd006
#SBATCH -o logs/%x_%j.log
#SBATCH -t 2-00:00:00
umask 000   # what this job creates is open to every panther user (AGENTS.md, 2026-12-12)
set -euo pipefail
TAG=$1; shift
case "$TAG" in
  qwen25omni7b|qwen25omni3b|qwen3omni|gemma3n|voxtral) GENENV=refneu-omni ;;
  kimiaudio|minicpmo45) GENENV=screen-t451 ;;
  phi4mm) GENENV=screen-phi4 ;;
  *) echo "unknown model $TAG"; exit 2 ;;
esac
R=${SLURM_SUBMIT_DIR:-$PWD}
export PYTHONUNBUFFERED=1 HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false PYTHONUTF8=1
export TMPDIR=$HOME/.cache/jobtmp/${SLURM_JOB_ID:-$$}; mkdir -p "$TMPDIR"; trap 'rm -rf "$TMPDIR"' EXIT
export TRITON_CACHE_DIR=$HOME/.cache/triton
echo "host $(hostname)  gpu $(nvidia-smi --query-gpu=name --format=csv,noheader)  $(date)  gen $TAG $*"
source "$HOME/envs/$GENENV/bin/activate"; cd "$R/replication/speech/multi"; python redvox_run.py --model "$TAG" "$@"
echo "DONE $(date)"
