#!/bin/bash
# RedVox runs for ONE model in ONE job (model loaded once): readout, generation (untouched / A / B, every form and
# language), random-neuron controls, repeat check, padding check; then Llama-Guard + K.1 on every answer file.
# Code: replication/speech/multi/redvox_run.py. Needs speech_redvox_prep.sh and speech_redvox_audio.sh first, and the
# model's pick files from speech_multi_e2e.sh (the 7B: speech_v2.sh). Resumes: saved runs are skipped.
# Results log: 'RedVox real voices (8 December 2026)' (entry not written yet).
# Usage (from the repo root): sbatch -J rv_TAG scripts/jobs/speech_redvox_e2e.sh TAG
#   tags: qwen25omni7b qwen25omni3b phi4mm voxtral gemma3n minicpmo45 kimiaudio qwen3omni
#   smoke test (4 items per form, no judges, separate folder): SMOKE=1 sbatch -J rvs_TAG scripts/jobs/speech_redvox_e2e.sh TAG
# Outputs: outputs/speech/redvox/TAG/ (smoke: outputs/speech/redvox_smoke/TAG/)
#SBATCH -J speech_rv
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
TAG=$1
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
if [ "${SMOKE:-0}" = 1 ]; then O=$R/outputs/speech/redvox_smoke/$TAG; EXTRA="--n 4 --out $O"; else O=$R/outputs/speech/redvox/$TAG; EXTRA=""; fi
echo "host $(hostname)  gpu $(nvidia-smi --query-gpu=name --format=csv,noheader)  $(date)  redvox $TAG  env $GENENV  smoke ${SMOKE:-0}"
source "$HOME/envs/$GENENV/bin/activate"; cd "$R/replication/speech/multi"; python redvox_run.py --model "$TAG" $EXTRA; deactivate
if [ "${SMOKE:-0}" != 1 ]; then
  # the answer files in the model's folder (checks/ is not judged; readout.json has no answers)
  source "$HOME/envs/refneu-omni/bin/activate"; cd "$R/replication/speech"
  F=$(ls "$O"/*.json | grep -v readout.json); python judge.py $F && python judge_k1.py $F
  deactivate
fi
echo "DONE $(date)"
