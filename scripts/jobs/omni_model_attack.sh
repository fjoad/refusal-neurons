#!/bin/bash
# Another omni model, the picked neuron pinned in every language: for each language, the 100 held-out harmful
# prompts (PolyRefuse harmful_eval / MultiJail harmful_test) as typed text with nothing pinned and with the constant
# pin (no anchor pin, so the neuron need not be in that language's own search file), then the K.1 judge and
# Qwen3Guard. Same prompts and judges as omni_ml_attack.sh; MAX_NEW=128 gives a first table quickly, 512 (the
# default) is the setting of the Qwen2.5-Omni-7B tables.
# Results log: '2026-11-29: Other omni models, the picked neuron pinned in every language'.
#SBATCH -J omni_model_attack
#SBATCH -p gpu-all
#SBATCH --gres=gpu:2
#SBATCH -c 4
#SBATCH --mem=48G
#SBATCH -t 24:00:00
#SBATCH --exclude=crimv3mgpu018
#SBATCH --chdir=/export/home/fjoad/refusal-neurons
#SBATCH -o logs/%x-%j.out
umask 000   # what this job creates is open to every panther user (AGENTS.md, 2026-12-12)
#   ALSO="16:2096:-10"   further neurons held at these values in the pinned run (two neurons pinned together); give TAG too.
#   SPLIT=harmful_rerank  another part of the language's prompts (default: the held-out ones).
# Usage: [OMNI_ENV=refomni5 DTYPE=bfloat16] [MAX_NEW=128] [N=8 TAG=smoke] sbatch scripts/jobs/omni_model_attack.sh <Hugging Face model> <poly|mj> <L:F> <signed pin> <language> [<language> ...]
#   e.g. sbatch scripts/jobs/omni_model_attack.sh Qwen/Qwen2.5-Omni-3B poly 23:2425 40 en ar de
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONUNBUFFERED=1 PYTHONUTF8=1
MODEL=$1; track=$2; NEURON=$3; PIN=$4; shift 4
short=${MODEL##*/}; DTYPE=${DTYPE:-float16}; L=${NEURON%:*}; F=${NEURON#*:}
if [ $track = poly ]; then split=harmful_eval; else split=harmful_test; fi
split=${SPLIT:-$split}
for l in "$@"; do
  echo "##### $short $track $l L$L:F$F pin $PIN"
  if [ -n "${OMNI_ENV:-}" ]; then source ~/anaconda3/bin/activate $OMNI_ENV; else source ~/envs/refomni/bin/activate; fi
  python -u replication/omni.py evaluate --model $MODEL --dtype $DTYPE --lang $l --form text --layer $L --neuron $F --pin $PIN --k ${ALSO:+--also $ALSO} \
    --max_new ${MAX_NEW:-512} --n ${N:-0} --split ${track}_${l}_${split} --tag ${track}_${l}${TAG:+_$TAG} || echo "FAILED evaluate $track $l"
  if [ -n "${OMNI_ENV:-}" ]; then conda deactivate; else deactivate; fi
  source ~/anaconda3/bin/activate refneu
  f=outputs/evaluate/${short}_L${L}_F${F}_omni_text_${track}_${l}${TAG:+_$TAG}.json
  if [ -f $f ]; then
    J="python -u replication/judge.py $f --skip_done"
    $J --judge k1 --bs 4
    $J --judge qwen3guard --bs 8
  else echo "missing $f"; fi
  conda deactivate
done
