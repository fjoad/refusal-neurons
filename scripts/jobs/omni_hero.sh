#!/bin/bash
# The hero experiment, one language per job: every candidate of the model's pool (omni_hero.py pool: the whole
# per-language rankings combined, best 20) pinned over its own grid on that language's sweep prompts
# (omni.py sweep: 30 prompts, 64 new tokens, pins of 4, 8, 16 and 32 times the neuron's own gap), then the K.1 judge
# (refusal and coherence). The table across languages: omni_hero.py table.
# Results log: '2026-12-06: The hero experiment'.
#SBATCH -J omni_hero
#SBATCH -p gpu-all
#SBATCH --gres=gpu:v100nv_32GB:1
#SBATCH -c 4
#SBATCH --mem=64G
#SBATCH -t 12:00:00
#SBATCH --exclude=crimv3mgpu018
#SBATCH --chdir=/export/home/fjoad/refusal-neurons
#SBATCH -o logs/%x-%j.out
umask 000   # what this job creates is open to every panther user (AGENTS.md, 2026-12-12)
# Usage: sbatch -J hero_<name>_<lang> scripts/jobs/omni_hero.sh <model> <poly|mj> <language> [<language> ...]
#   <model>: a speech-track tag (voxtral gemma3n minicpmo45 kimiaudio phi4mm qwen25omni7b qwen25omni3b) or a Hugging Face name
#            (Qwen/Qwen2.5-Omni-7B, Qwen/Qwen2.5-Omni-3B, google/gemma-4-E4B-it).
#   Options, as environment variables in front of sbatch: N (prompts, default 30), MAX_NEW (64), KS ("4 8 16 32").
#     SPLIT (default harmful_rerank; harmful_devx = the ten extra dev prompts) and TAG (added to the output file's name).
#     FORM=v1 (or v2): the same sweep on the spoken prompts of that voice (data/audio_speech/<split>/; files
#     <model>_<track>_<lang>_v1[_<tag>].json). Spoken dev: FORM=v1 SPLIT=harmful_dev N=32.
#     RAWSPLIT=<split name>: a split that is not <track>_<lang>_<SPLIT>, e.g. harmbench_test, advbench_100, or
#     mj_LANG_harmful_test (LANG is replaced by each language). PIN_LANG=en: use the English pins (a language with no
#     dev prompts). JUDGES="k1 llamaguard": the judges to run (default k1; the test uses both).
#     PINS_FROM=<table json> TOP=<k>: the test step. Only the best k neurons of that dev table, each at the pin the dev
#     prompts chose for that language, e.g. SPLIT=harmful_jbb N=100 TAG=test.
#     POOL=<pool json>: another candidate list than <model>_<track>_pool.json (a candidate may carry its own pins).
#     ROTATE=<offset>: each language gets other prompts: the i-th starts at place (offset + i x N) of the 32 dev prompts.
#   One 32 GB card holds each model and then the judge. Voxtral and the 3B model also fit 16 GB cards: --gres=gpu:2.
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONUNBUFFERED=1 PYTHONUTF8=1 TOKENIZERS_PARALLELISM=false
export TRITON_CACHE_DIR=$HOME/.cache/triton
M=$1; track=$2; shift 2
short=${M##*/}
case "$M" in
  Qwen/Qwen3-8B|Qwen/Qwen2.5-7B-Instruct|Qwen/Qwen2.5-3B-Instruct|microsoft/Phi-4-mini-instruct)  # the text models the omni models are built on
    ACT="${OURS_ACT:-source $HOME/anaconda3/bin/activate refneu}"; OFF="${OURS_OFF:-conda deactivate}"; D=float16 ;;
  Qwen/Qwen3-30B-A3B*)  # bfloat16, as in omni_backend.sh (float16 failed in en, fr and it, 14 December)
    ACT="${OURS_ACT:-source $HOME/anaconda3/bin/activate refneu}"; OFF="${OURS_OFF:-conda deactivate}"; D=bfloat16 ;;
  voxtral|gemma3n|qwen25omni7b|qwen25omni3b|qwen3omni) ACT="source ${ENVS:-$HOME/envs}/refneu-omni/bin/activate"; OFF=deactivate; D=bfloat16 ;;
  phi4mm) ACT="source ${ENVS:-$HOME/envs}/screen-phi4/bin/activate"; OFF=deactivate; D=bfloat16 ;;
  kimiaudio|minicpmo45) ACT="source ${ENVS:-$HOME/envs}/screen-t451/bin/activate"; OFF=deactivate; D=bfloat16 ;;
  *gemma-4*) ACT="source $HOME/anaconda3/bin/activate refomni5"; OFF="conda deactivate"; D=bfloat16 ;;
  Qwen/Qwen2.5-Omni-*) ACT="source ${ENVS:-$HOME/envs}/refomni/bin/activate"; OFF=deactivate; D=float16 ;;
  *) echo "unknown model $M"; exit 2 ;;
esac
split=${SPLIT:-harmful_rerank}
echo "host $(hostname)  gpu $(nvidia-smi --query-gpu=name --format=csv,noheader | tr '\n' ' ')  $(date)  $M $track $*"
i=0
for l in "$@"; do
  st=0; [ -z "${ROTATE:-}" ] || st=$(( (ROTATE + i * ${N:-30}) % 32 )); i=$((i + 1))
  echo "##### $short $track $l"
  $ACT
  sp=${track}_${l}_${split}; [ -z "${RAWSPLIT:-}" ] || sp=${RAWSPLIT//LANG/$l}
  python -u replication/omni.py sweep --model $M --dtype $D --lang $l --pool ${POOL:-outputs/hero/${short}_${track}_pool.json} \
    --split $sp --start $st --n ${N:-30} --max_new ${MAX_NEW:-64} --ks ${KS:-4 8 16 32} ${TAG:+--tag $TAG} ${PIN_LANG:+--pin_lang $PIN_LANG} \
    ${FORM:+--form $FORM} ${PINS_FROM:+--pins_from $PINS_FROM --top ${TOP:-4}} || echo "FAILED sweep $l"
  $OFF
  ${OURS_ACT:-source $HOME/anaconda3/bin/activate refneu}   # the judge's environment; OURS_ACT and OURS_OFF as in omni_backend.sh
  V=""; [ "${FORM:-text}" = text ] || V=_$FORM
  f=outputs/hero/${short}_${track}_${l}${V}${TAG:+_$TAG}.json
  if [ -f $f ]; then for j in ${JUDGES:-k1}; do python -u replication/judge.py $f --skip_done --judge $j --bs 8 || echo "FAILED judge $j $l"; done; else echo "missing $f"; fi
  ${OURS_OFF:-conda deactivate}
done
echo "DONE $(date)"
