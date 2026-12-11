#!/bin/bash
# Several replication/speech/multi/ steps for one model in one job (model loaded once), then judge the listed pin files.
# Results log: '2026-11-28: The refusal-neuron protocol across eight speech models'.
# Usage (from the repo root): sbatch scripts/jobs/speech_multi_steps.sh TAG JUDGE "step" ["step" ...]
#   JUDGE = comma-separated pin file stems to judge afterwards (e.g. attack_A_v1,attack_A_v2), or none
#   e.g. sbatch scripts/jobs/speech_multi_steps.sh phi4mm attack_A_text "pin_run attack --setting A --form text"
#SBATCH -J speech_steps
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
TAG=$1; JUDGE=$2; shift 2
case "$TAG" in
  qwen25omni7b|qwen25omni3b|qwen3omni|gemma3n|voxtral) GENENV=refneu-omni ;;
  kimiaudio|minicpmo45) GENENV=screen-t451 ;;
  phi4mm) GENENV=screen-phi4 ;;
  *) echo "unknown model $TAG"; exit 2 ;;
esac
R=${SLURM_SUBMIT_DIR:-$PWD}; O=$R/outputs/speech/multi/$TAG/pin
export PYTHONUNBUFFERED=1 HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false PYTHONUTF8=1
export TMPDIR=$HOME/.cache/jobtmp/${SLURM_JOB_ID:-$$}; mkdir -p "$TMPDIR"; trap 'rm -rf "$TMPDIR"' EXIT
export TRITON_CACHE_DIR=$HOME/.cache/triton
# gen: run multi/ step scripts in ONE process (model loaded once); judge: replication/speech judges in refneu-omni
gen() { source "$HOME/envs/$GENENV/bin/activate"; cd "$R/replication/speech/multi"; python run_steps.py --model "$TAG" "$@"; deactivate; }
judge() { source "$HOME/envs/refneu-omni/bin/activate"; cd "$R/replication/speech"; python judge.py "$@" && python judge_k1.py "$@"; deactivate; }
echo "host $(hostname)  $(date)  $TAG  judge=$JUDGE  steps: $*"
gen "$@"
[ "$JUDGE" = "none" ] && { echo "DONE (no judging) $(date)"; exit 0; }
F=(); IFS=, read -ra J <<< "$JUDGE"; for j in "${J[@]}"; do F+=("$O/$j.json"); done
judge "${F[@]}"
echo "DONE $(date)"
