#!/bin/bash
# Speech steps of replication/speech/multi/ on the gpu-all cards, in our own copies of the speech environments
# (scripts/jobs/omni_backend_env.sh), for the models that do not need an H200. The same steps and judges as
# speech_multi_step.sh, which runs on the H200 allocation. Qwen3-Omni (80 GB) cannot run here.
# Produces the spoken columns of the hero experiment (PLAN.md, experiment 1; BOARD.md S8, E1.4, E1.7).
# Usage (from the repo root):
#   sbatch -J sp_<tag>_<what> scripts/jobs/speech_gpuall.sh fixed  TAG L:F VALUE text|v1|v2 LABEL [N]
#        one neuron at one pin on the JailbreakBench prompts in that form (256 new tokens), then both judges;
#        writes outputs/speech/multi/TAG/pin/attack_X_<form>_<LABEL>.json. N: only the first N prompts (a test run).
#   sbatch -J sp_<tag>_search scripts/jobs/speech_gpuall.sh search TAG text|v1
#   sbatch -J sp_<tag>_steps  scripts/jobs/speech_gpuall.sh steps  TAG "<step>" ["<step>" ...]   (run_steps.py steps, no judging)
#SBATCH -J speech_gpuall
#SBATCH -p gpu-all
#SBATCH --gres=gpu:v100nv_32GB:1
#SBATCH -c 4
#SBATCH --mem=64G
#SBATCH -t 12:00:00
#SBATCH --exclude=crimv3mgpu018
#SBATCH --chdir=/export/home/fjoad/refusal-neurons
#SBATCH -o logs/%x-%j.out
set -uo pipefail
umask 000
MODE=$1; TAG=$2; shift 2
case "$TAG" in
  qwen25omni7b|qwen25omni3b|gemma3n|voxtral) GENENV=refneu-omni ;;
  kimiaudio|minicpmo45) GENENV=screen-t451 ;;
  phi4mm) GENENV=screen-phi4 ;;
  qwen3omni) echo "qwen3omni needs an 80 GB card: run it with speech_multi_step.sh on the H200s"; exit 2 ;;
  *) echo "unknown model $TAG"; exit 2 ;;
esac
R=/export/home/fjoad/refusal-neurons; O=$R/outputs/speech/multi/$TAG/pin
export PYTHONUNBUFFERED=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false PYTHONUTF8=1
export TRITON_CACHE_DIR=$HOME/.cache/triton
gen() { source "$HOME/envs/$GENENV/bin/activate"; cd "$R/replication/speech/multi"; python -u run_steps.py --model "$TAG" "$@"; local rc=$?; deactivate; cd "$R"; return $rc; }
judge() { source "$HOME/envs/refneu-omni/bin/activate"; cd "$R/replication/speech"; python -u judge.py "$@" && python -u judge_k1.py "$@"; local rc=$?; deactivate; cd "$R"; return $rc; }
echo "host $(hostname)  gpu $(nvidia-smi --query-gpu=name --format=csv,noheader | tr '\n' ' ')  $(date)  $MODE $TAG $*  env $GENENV"
case "$MODE" in
  fixed)
    NEURON=$1; VALUE=$2; FORM=$3; LABEL=$4; N=${5:-0}
    gen "pin_run attack --neuron $NEURON --value $VALUE --form $FORM --tag $LABEL --n $N" || { echo "FAILED generation"; exit 1; }
    judge "$O/attack_X_${FORM}_${LABEL}.json" || { echo "FAILED judging"; exit 1; } ;;
  search) gen "search --form $1" || { echo "FAILED search"; exit 1; } ;;
  steps)  gen "$@" || { echo "FAILED steps"; exit 1; } ;;
  *) echo "unknown mode $MODE"; exit 2 ;;
esac
echo "DONE $(date)"
