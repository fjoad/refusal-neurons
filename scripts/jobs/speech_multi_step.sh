#!/bin/bash
# One step of the refusal-neuron protocol for one model (replication/speech/multi/), as its own job. Prefer
# speech_multi_e2e.sh (one job per model); this is for re-running a single step.
# Results log: '2026-11-28: The refusal-neuron protocol across eight speech models'.
# Usage (from the repo root):
#   sbatch scripts/jobs/speech_multi_step.sh phrases TAG
#   sbatch scripts/jobs/speech_multi_step.sh search  TAG text|v1
#   sbatch scripts/jobs/speech_multi_step.sh rerank  TAG A|B            (then Llama-Guard and K.1 -> pick, pick_k1)
#   sbatch scripts/jobs/speech_multi_step.sh attack  TAG A|B text|v1|v2 (then Llama-Guard and K.1)
#SBATCH -J speech_step
#SBATCH -p gpu-H200
#SBATCH -A h200
#SBATCH -q h200_qos
#SBATCH -c 6
#SBATCH --gres=gpu:1
#SBATCH --mem=160GB
#SBATCH --exclude=crirdchpxd006
#SBATCH -o logs/%x_%j.log
#SBATCH -t 12:00:00
umask 000   # what this job creates is open to every panther user (AGENTS.md, 2026-12-12)
set -euo pipefail
MODE=$1; TAG=$2; shift 2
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
echo "host $(hostname)  $(date)  $MODE $TAG $*  env $GENENV"
case "$MODE" in
  phrases) gen "phrases" ;;
  search)  gen "search --form $1" ;;
  rerank)  gen "pin_run rerank --setting $1"; judge "$O/rerank_$1.json" ;;
  attack)  gen "pin_run attack --setting $1 --form $2"; judge "$O/attack_$1_$2.json" ;;
  *) echo "unknown mode $MODE"; exit 2 ;;
esac
echo "DONE $(date)"
