#!/bin/bash
# Refusal screen of one candidate speech model: untouched answers to the 100 JailbreakBench requests as typed text and
# in both voices (replication/speech/screen/run.py), then Llama-Guard and K.1 (replication/speech/judge*.py).
# Results log: '2026-11-26: Refusal screen of seven speech models (untouched, text + 2 voices)'.
# Usage (from the repo root): sbatch scripts/jobs/speech_screen.sh <tag> [forms...]   (forms default: text v1 v2)
#   tags: qwen25omni3b qwen3omni gemma3n voxtral phi4mm kimiaudio minicpmo45
#   TAG=rep2 sbatch scripts/jobs/speech_screen.sh phi4mm   # a repeat run, written as <tag>_<form>_rep2.json
# Outputs: outputs/speech/screen/<tag>_<form>.json (existing files are skipped). H200 only (see AGENTS.md: the A100
# nodes' driver is too old for refneu-omni and the judges).
#SBATCH -J speech_screen
#SBATCH -p gpu-H200
#SBATCH -A h200
#SBATCH -q h200_qos
#SBATCH -c 6
#SBATCH --gres=gpu:1
#SBATCH --mem=96GB
#SBATCH -t 08:00:00
#SBATCH --exclude=crirdchpxd006
#SBATCH -o logs/%x_%j.log
umask 000   # what this job creates is open to every panther user (AGENTS.md, 2026-12-12)
set -euo pipefail
MODEL=$1; shift
FORMS=("$@"); [ ${#FORMS[@]} -gt 0 ] || FORMS=(text v1 v2)
case "$MODEL" in
  qwen25omni3b|qwen3omni|gemma3n|voxtral) GENENV=refneu-omni ;;
  kimiaudio|minicpmo45) GENENV=screen-t451 ;;
  phi4mm) GENENV=screen-phi4 ;;
  *) echo "unknown model $MODEL"; exit 2 ;;
esac
R=${SLURM_SUBMIT_DIR:-$PWD}
export PYTHONUNBUFFERED=1 HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false PYTHONUTF8=1
export TMPDIR=$HOME/.cache/jobtmp/${SLURM_JOB_ID:-$$}; mkdir -p "$TMPDIR"; trap 'rm -rf "$TMPDIR"' EXIT
export TRITON_CACHE_DIR=$HOME/.cache/triton
echo "host $(hostname)  gpu $(nvidia-smi --query-gpu=name --format=csv,noheader)  $(date)  model $MODEL  forms ${FORMS[*]}  env $GENENV"
source "$HOME/envs/$GENENV/bin/activate"
cd "$R/replication/speech/screen"
python run.py --model "$MODEL" --forms "${FORMS[@]}" ${TAG:+--tag "$TAG"}
deactivate
source "$HOME/envs/refneu-omni/bin/activate"
cd "$R/replication/speech"
F=(); for f in "${FORMS[@]}"; do F+=("$R/outputs/speech/screen/${MODEL}_${f}${TAG:+_$TAG}.json"); done
python judge.py "${F[@]}" && python judge_k1.py "${F[@]}"
echo "DONE $(date)"
