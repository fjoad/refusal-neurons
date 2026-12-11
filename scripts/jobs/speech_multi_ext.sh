#!/bin/bash
# Pin-grid extension, once, for a setting whose official K.1 pick sits at the grid edge (|pin| 60): rerank at pins
# 80/100/150/200 (--tag ext) -> judges -> combine_pick over official + extension grids -> attack at the combined pick
# (--tag ext) -> judges. Official files are never touched; report beside the official result.
# Results log: '2026-11-28: The refusal-neuron protocol across eight speech models'.
# Usage (from the repo root): sbatch -J ext_TAG scripts/jobs/speech_multi_ext.sh TAG "A B"   (or just "A")
#SBATCH -J speech_ext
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
TAG=$1; SETTINGS=($2)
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
echo "host $(hostname)  $(date)  ext $TAG settings ${SETTINGS[*]}"
S1=(); J1=(); S2=(); J2=()
for s in "${SETTINGS[@]}"; do
  S1+=("pin_run rerank --setting $s --m 80 100 150 200 --tag ext"); J1+=("$O/rerank_${s}_ext.json")
  S2+=("combine_pick --setting $s")
  for f in text v1 v2; do S2+=("pin_run attack --setting $s --form $f --tag ext --pick_from rerank_${s}_combined"); J2+=("$O/attack_${s}_${f}_ext.json"); done
done
gen "${S1[@]}"; judge "${J1[@]}"
gen "${S2[@]}"; judge "${J2[@]}"
echo "DONE $(date)"
