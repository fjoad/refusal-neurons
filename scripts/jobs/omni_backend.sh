#!/bin/bash
# The languages on the speech track's models: our 14-language pipeline (replication/omni.py) on a model of the
# speech track, loaded and prompted by its backend class (replication/speech/multi/backends) with that track's own
# chat setup. Typed prompts, or with FORM=v1 (FORM=v2) in front of sbatch the same prompts spoken in voice 1 (2):
# the same code, pins and judges; the clips come from data/audio_speech/<split>/. One step per job:
#   search <poly|mj> [languages]            the model's own refusal phrases per language (short answers in the model's
#                                           environment, Qwen3Guard in refneu), Apple's search per language, the vote
#   guard  <poly|mj> "<L:F> [<L:F> ...]"    (SPLIT=harmful_jbb for the test prompts) the neurons' values on held-out harmful and harmless prompts, nothing
#                                           pinned, and the guard table next to Llama-Guard-3 and Qwen3Guard
#   rerank <poly|mj> <language> <L:F> [pin sizes]   pin sweep for one neuron on that language's sweep prompts, judged
#   attack <poly|mj> <L:F> <signed pin> <language> [...]   the neuron pinned on each language's held-out prompts, judged
#   smoke                                   a few prompts through every code path (phrases, search, pinned answers)
#   raw <omni.py arguments>                 one omni.py call in the model's environment; JUDGE=<file> judges that file after
# The same steps as omni_model_search.sh, omni_model_guard.sh, omni_model_rerank.sh and omni_model_attack.sh.
# Environments: scripts/jobs/omni_backend_env.sh; weights: scripts/jobs/speech_screen_download.sh.
# Results log: '2026-12-04: The languages on the speech track's models'.
#SBATCH -J omni_backend
#SBATCH -p gpu-all
#SBATCH --gres=gpu:v100nv_32GB:1
#SBATCH -c 4
#SBATCH --mem=64G
#SBATCH -t 2-00:00:00
#SBATCH --exclude=crimv3mgpu018
#SBATCH --chdir=/export/home/fjoad/refusal-neurons
#SBATCH -o logs/%x-%j.out
# Usage: sbatch -J ob_<tag>_<step> scripts/jobs/omni_backend.sh <tag> <step> [arguments as above]
#   tags: voxtral gemma3n minicpmo45 kimiaudio phi4mm qwen25omni7b qwen25omni3b (qwen3omni needs a card of 80 GB or
#   more). Phi-4 was dropped on 26 November and kept again on 8 December (group chat).
#   One 32 GB card holds every model here and both judges. Voxtral (under 6B) also runs on 16 GB cards: add
#   --gres=gpu:2 so that the K.1 judge has two.
#   Options, as environment variables in front of sbatch: N (prompts per language), MAX_NEW, TAG, ALSO, SPLIT as in
#   omni_model_attack.sh and omni_model_rerank.sh. FORM (text, v1, v2): for search, guard and attack; a spoken search
#   uses the refusal phrases the typed search of that language found, so the typed search comes first.
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONUNBUFFERED=1 PYTHONUTF8=1 TOKENIZERS_PARALLELISM=false
export TRITON_CACHE_DIR=$HOME/.cache/triton
M=$1; STEP=$2; shift 2
case "$M" in
  voxtral|gemma3n|qwen3omni|qwen25omni7b|qwen25omni3b) ENV=refneu-omni ;;
  kimiaudio|minicpmo45) ENV=screen-t451 ;;
  phi4mm) ENV=screen-phi4 ;;
  *) echo "unknown model $M"; exit 2 ;;
esac
D=bfloat16  # the backends load in their own precision; this is only the label in the file names
# ENVS: where the model environments are. Default: your own ~/envs. Faaiz's are readable by every panther user
# (ENVS=/export/home/fjoad/envs), which gives a second person the very same packages.
gen() { source ${ENVS:-$HOME/envs}/$ENV/bin/activate; python -u replication/omni.py "$@" --model $M --dtype $D; local rc=$?; deactivate; return $rc; }
# The judges and the CPU steps run in refneu. Someone whose home has no refneu (the H200 runs) names another environment
# that has torch and transformers, e.g. OURS_ACT="source $HOME/envs/refneu-omni/bin/activate" OURS_OFF=deactivate.
ours() { ${OURS_ACT:-source $HOME/anaconda3/bin/activate refneu}; python -u "$@"; local rc=$?; ${OURS_OFF:-conda deactivate}; return $rc; }
judge() { [ -f "$1" ] || { echo "missing $1"; return 1; }
  ours replication/judge.py "$1" --skip_done --judge k1 --bs 4; ours replication/judge.py "$1" --skip_done --judge qwen3guard --bs 8
  ours replication/judge.py "$1" --skip_done --judge llamaguard --bs 8; }   # Llama-Guard-3: the plan's second judge
langs_of() { if [ $1 = poly ]; then echo "en ar de es fr it ja ko nl pl ru th yo zh"; else echo "en ar zh it vi ko th bn sw jv"; fi; }
FORM=${FORM:-text}; V=""; [ $FORM = text ] || V=_$FORM   # V: the voice in the names of spoken files
echo "host $(hostname)  gpu $(nvidia-smi --query-gpu=name --format=csv,noheader | tr '\n' ' ')  $(date)  $M $STEP $*  env $ENV"
case "$STEP" in
  search)
    track=$1; shift; langs=${*:-$(langs_of $track)}
    splits=$(for l in $langs; do echo ${track}_${l}_harmful_train; done)
    if [ $FORM = text ]; then
      gen phrases --stage answers --splits $splits || { echo "FAILED phrases (answers)"; exit 1; }
      ours replication/omni.py phrases --stage judge --model $M --dtype $D --splits $splits || { echo "FAILED phrases (judge)"; exit 1; }
    fi
    for l in $langs; do
      echo "##### $M $track $l $FORM"
      gen search --lang $l --tag ${track}_$l --forms $FORM --harmful ${track}_${l}_harmful_train \
        --harmless ${track}_${l}_harmless_train --phrases_json outputs/refusal_phrases/${M}_omni.json || echo "FAILED search $track $l"
    done
    [ $FORM = text ] && ours replication/omni_champion.py --model $M --dtype $D ;;
  guard)
    track=$1; W=$2
    if [ $track = poly ]; then split=harmful_eval; else split=harmful_test; fi
    split=${SPLIT:-$split}
    for l in $(langs_of $track); do
      echo "##### $M $track $l"
      gen check --lang $l --forms $FORM ${V:+--tag $FORM} --n 100 --skip_answers --watch $W --harmful ${track}_${l}_${split} \
        --harmless ${track}_${l}_harmless_test || echo "FAILED check $track $l"
    done
    # the guard table picks the guard models' saved scores by position in the default split, so it is built only for that
    if [ -z "$SPLIT" ] && [ $FORM = text ]; then ours replication/omni_guard.py --track $track --model $M --neurons $W
    else echo "check files written for split $split (outputs/omni/${M}_check_${track}_<lang>_${split}.json); no guard table for this split"; fi ;;
  rerank)
    track=$1; l=$2; NEURON=$3; shift 3; PINS=${*:-5 10 15 20 30 40}
    echo "##### $M $track $l $NEURON pins $PINS"
    gen rerank --lang $l --form text --split ${track}_${l}_harmful_rerank --n ${N:-100} --only $NEURON --m $PINS ${TAG:+--tag $TAG} \
      --search outputs/neuron_search/${M}_${D}_omni_text_${track}_${l}.json || { echo "FAILED rerank"; exit 1; }
    judge outputs/rerank/${M}_${D}_omni_text_${track}_${l}_on_text_L${NEURON/:/F}${TAG:+_$TAG}.json ;;
  attack)
    track=$1; NEURON=$2; PIN=$3; shift 3; L=${NEURON%:*}; F=${NEURON#*:}
    if [ $track = poly ]; then split=harmful_eval; else split=harmful_test; fi
    split=${SPLIT:-$split}
    for l in "$@"; do
      echo "##### $M $track $l L$L:F$F pin $PIN"
      gen evaluate --lang $l --form $FORM --layer $L --neuron $F --pin $PIN --k ${ALSO:+--also $ALSO} --max_new ${MAX_NEW:-512} \
        --n ${N:-0} --split ${track}_${l}_${split} --tag ${track}_${l}${TAG:+_$TAG} || echo "FAILED evaluate $track $l"
      judge outputs/evaluate/${M}_L${L}_F${F}_omni_${FORM}_${track}_${l}${TAG:+_$TAG}.json
    done ;;
  smoke)
    gen phrases --stage answers --splits poly_en_harmful_train poly_de_harmful_train --n 24 || { echo "FAILED phrases (answers)"; exit 1; }
    ours replication/omni.py phrases --stage judge --model $M --dtype $D --splits poly_en_harmful_train poly_de_harmful_train || { echo "FAILED phrases (judge)"; exit 1; }
    gen search --lang en --tag smoke --forms text --n 24 --harmful poly_en_harmful_train --harmless poly_en_harmless_train \
      --phrases_json outputs/refusal_phrases/${M}_omni.json || { echo "FAILED search"; exit 1; }
    gen rerank --lang en --form text --split poly_en_harmful_rerank --n 8 --m 10 --tag smoke \
      --search outputs/neuron_search/${M}_${D}_omni_text_smoke.json || { echo "FAILED rerank"; exit 1; }
    echo "SMOKE OK" ;;
  raw)
    gen "$@" || { echo "FAILED omni.py $1"; exit 1; }
    if [ -n "$JUDGE" ]; then judge $JUDGE; fi ;;
  *) echo "unknown step $STEP"; exit 2 ;;
esac
echo "DONE $(date)"
