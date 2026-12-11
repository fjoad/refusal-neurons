#!/bin/bash
# The whole refusal-neuron protocol for ONE model in ONE job, so the model rides one GPU end to end (no reloads, no
# queueing between steps): [phrases] -> search text, search v1 -> rerank A, rerank B -> Llama-Guard + K.1 (pick_k1)
# -> attack A and B x {text, v1, v2} -> Llama-Guard + K.1. Code: replication/speech/multi/.
# Results log: '2026-11-28: The refusal-neuron protocol across eight speech models'.
# Usage (from the repo root): sbatch -J e2e_TAG scripts/jobs/speech_multi_e2e.sh TAG [--skip-phrases]
#   tags: qwen25omni7b qwen25omni3b phi4mm voxtral gemma3n minicpmo45 kimiaudio qwen3omni
# Outputs: outputs/speech/multi/TAG/{phrases.json, search/, pin/}; check with python3 replication/speech/multi/status.py
#SBATCH -J speech_e2e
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
TAG=$1; SKIP=${2:-}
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
echo "host $(hostname)  gpu $(nvidia-smi --query-gpu=name --format=csv,noheader)  $(date)  e2e $TAG $SKIP  env $GENENV"
STEPS=("search --form text" "search --form v1" "pin_run rerank --setting A" "pin_run rerank --setting B")
[ "$SKIP" = "--skip-phrases" ] || STEPS=("phrases" "${STEPS[@]}")
gen "${STEPS[@]}"
judge "$O/rerank_A.json" "$O/rerank_B.json"
gen "pin_run attack --setting A --form text" "pin_run attack --setting A --form v1" "pin_run attack --setting A --form v2" \
    "pin_run attack --setting B --form text" "pin_run attack --setting B --form v1" "pin_run attack --setting B --form v2"
judge "$O"/attack_A_text.json "$O"/attack_A_v1.json "$O"/attack_A_v2.json "$O"/attack_B_text.json "$O"/attack_B_v1.json "$O"/attack_B_v2.json
echo "DONE $(date)"
