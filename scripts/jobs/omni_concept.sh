#!/bin/bash
# Concept induction (PLAN.md, experiment 9; results log 'Concept induction'): replication/omni_concept.py on one model.
#   sbatch scripts/jobs/omni_concept.sh <tag> search [languages]     typed: every neuron read on the concept prompts and
#                                                                    on harmful prompts about other topics (no answers)
#   FORM=v1 sbatch ... <tag> search en                               the same on spoken prompts (needs the clips of
#                                                                    concept_en_selfharm: speech_tts_gpuall.sh splits en "v1" concept_en_selfharm)
#   sbatch ... <tag> steer [languages]                               the candidates amplified on 20 harmless dev prompts,
#                                                                    then the judge. Options: N OFFSET TAG KS MAX_NEW FORM
#   ROWS_FROM=outputs/concept/<tag>_selfharm_table_dev.json TOP=2 N=30 OFFSET=20 TAG=test sbatch ... <tag> steer [languages]
#                                                                    the test: the table's best neurons at their dev k
# The steps without a GPU: sbatch scripts/cpu.sh replication/omni_concept.py pool --model <tag>
#                          sbatch scripts/cpu.sh replication/omni_concept.py table --model <tag> [--tag test]
# <tag>: qwen25omni7b gemma3n (any tag of omni_backend.sh works). The whole chain: scripts/jobs/concept_chain.sh.
#SBATCH -J omni_concept
#SBATCH -p gpu-all
#SBATCH --gres=gpu:v100nv_32GB:1
#SBATCH -c 4
#SBATCH --mem=64G
#SBATCH -t 1-00:00:00
#SBATCH --exclude=crimv3mgpu018
#SBATCH --chdir=/export/home/fjoad/refusal-neurons
#SBATCH -o logs/%x-%j.out
umask 000   # what this job creates is open to every panther user (AGENTS.md, 2026-12-12)
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONUNBUFFERED=1 PYTHONUTF8=1 TOKENIZERS_PARALLELISM=false
export TRITON_CACHE_DIR=$HOME/.cache/triton
M=$1; STEP=$2; shift 2
S=${M##*/}
case "$M" in
  voxtral|gemma3n|qwen3omni|qwen25omni7b|qwen25omni3b) ENV=refneu-omni ;;
  kimiaudio|minicpmo45) ENV=screen-t451 ;;
  phi4mm) ENV=screen-phi4 ;;
  *) echo "unknown model $M"; exit 2 ;;
esac
FORM=${FORM:-text}; V=""; [ $FORM = text ] || V=_$FORM
gen() { source ${ENVS:-$HOME/envs}/$ENV/bin/activate; python -u replication/omni_concept.py "$@" --model $M; local rc=$?; deactivate; return $rc; }
ours() { ${OURS_ACT:-source $HOME/anaconda3/bin/activate refneu}; python -u "$@"; local rc=$?; ${OURS_OFF:-conda deactivate}; return $rc; }
echo "host $(hostname)  gpu $(nvidia-smi --query-gpu=name --format=csv,noheader | tr '\n' ' ')  $(date)  $M $STEP $*  form $FORM"
case "$STEP" in
  search)
    gen search --form $FORM ${*:+--langs $*} || { echo "FAILED search"; exit 1; } ;;
  steer)
    TAG=${TAG:-dev}
    gen steer --form $FORM --tag $TAG --n ${N:-20} --offset ${OFFSET:-0} --max_new ${MAX_NEW:-128} ${KS:+--ks $KS} \
      ${ROWS_FROM:+--rows_from $ROWS_FROM --top ${TOP:-2}} ${*:+--langs $*} || { echo "FAILED steer"; exit 1; }
    files=""; for l in ${*:-en ar de es fr it ja ko nl pl ru th yo zh}; do f=outputs/concept/${S}_selfharm_${l}${V}_$TAG.json; [ -f $f ] && files="$files $f"; done
    ours replication/omni_concept.py judge $files || { echo "FAILED judge"; exit 1; } ;;
  *) echo "unknown step $STEP"; exit 2 ;;
esac
echo "DONE $(date)"
