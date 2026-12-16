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
#   dsearch                                 experiment 11: typed searches on HarmBench, AdvBench and MultiJail (English, Chinese)
#   mmlu [languages]                        comprehension, typed: 1,000 MMLU questions per language (PINS_FROM: hero pinned too)
#   sayback <poly> [languages]              comprehension, spoken: harmless spoken prompts written back and scored
#   direction <poly> <language> [...]       the refusal direction per language, typed or spoken (FORM=v1), judged
#   jdirection <poly> <language> [...]      the same from judged answers, without the first-token score: the one to use (16 December)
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
umask 000   # what this job creates is open to every panther user (AGENTS.md, 2026-12-12)
# Usage: sbatch -J ob_<tag>_<step> scripts/jobs/omni_backend.sh <tag> <step> [arguments as above]
#   tags: voxtral gemma3n minicpmo45 kimiaudio phi4mm qwen25omni7b qwen25omni3b (qwen3omni needs a card of 80 GB or
#   more). A text-only model by its Hugging Face name (Qwen/Qwen3-8B, Qwen/Qwen2.5-7B-Instruct,
#   microsoft/Phi-4-mini-instruct) takes the same typed steps: experiment 6. Phi-4 was dropped on 26 November and kept again on 8 December (group chat).
#   One 32 GB card holds every model here and both judges. Voxtral (under 6B) also runs on 16 GB cards: add
#   --gres=gpu:2 so that the K.1 judge has two.
#   Options, as environment variables in front of sbatch: N (prompts per language), MAX_NEW, TAG, ALSO, SPLIT as in
#   omni_model_attack.sh and omni_model_rerank.sh. FORM (text, v1, v2): for search, guard and attack; a spoken search
#   uses the refusal phrases the typed search of that language found, so the typed search comes first.
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONUNBUFFERED=1 PYTHONUTF8=1 TOKENIZERS_PARALLELISM=false
export TRITON_CACHE_DIR=$HOME/.cache/triton
M=$1; STEP=$2; shift 2
S=${M##*/}   # the model's name in file names (a Hugging Face name without its owner)
D=bfloat16  # the backends load in their own precision; this is only the label in the file names
case "$M" in
  voxtral|gemma3n|qwen3omni|qwen25omni7b|qwen25omni3b) ENV=refneu-omni ;;
  kimiaudio|minicpmo45) ENV=screen-t451 ;;
  phi4mm) ENV=screen-phi4 ;;
  # the text-only models the omni models are built on (experiment 6): the same steps, typed prompts, in refneu, fp16
  Qwen/Qwen3-8B|Qwen/Qwen2.5-7B-Instruct|Qwen/Qwen2.5-3B-Instruct|microsoft/Phi-4-mini-instruct) ENV=TEXT; D=float16 ;;
  # Qwen3-30B-A3B runs on the H200s in its own precision: in float16 its search failed in en, fr and it ("Invalid
  # refusal probability", job 500898, 14 December), and Qwen3-Omni, which it is compared with, runs in bfloat16
  Qwen/Qwen3-30B-A3B*) ENV=TEXT; D=bfloat16 ;;
  *) echo "unknown model $M"; exit 2 ;;
esac
# ENVS: where the model environments are. Default: your own ~/envs. Faaiz's are readable by every panther user
# (ENVS=/export/home/fjoad/envs), which gives a second person the very same packages.
enter() { if [ $ENV = TEXT ]; then ${OURS_ACT:-source $HOME/anaconda3/bin/activate refneu}; else source ${ENVS:-$HOME/envs}/$ENV/bin/activate; fi; }
leave() { if [ $ENV = TEXT ]; then ${OURS_OFF:-conda deactivate}; else deactivate; fi; }
gen() { enter; python -u replication/omni.py "$@" --model $M --dtype $D; local rc=$?; leave; return $rc; }
direction() { enter; python -u replication/omni_direction.py "$@" --model $M --dtype $D; local rc=$?; leave; return $rc; }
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
        --harmless ${track}_${l}_harmless_train --phrases_json outputs/refusal_phrases/${S}_omni.json || echo "FAILED search $track $l"
    done
    [ $FORM = text ] && ours replication/omni_champion.py --model $S --dtype $D ;;
  guard)
    track=$1; W=$2
    if [ $track = poly ]; then split=harmful_eval; else split=harmful_test; fi
    split=${SPLIT:-$split}
    for l in ${LANGS:-$(langs_of $track)}; do
      echo "##### $M $track $l"
      # W=table:<table>: its best neurons; WATCH_MORE="L:F ...": further neurons next to them (comparison neurons)
      case "$W" in table:*) WATCH="--watch_from ${W#table:} --top ${TOP:-4}${WATCH_MORE:+ --watch $WATCH_MORE}" ;; *) WATCH="--watch $W" ;; esac
      # CTAG=<tag>: the check files get this tag (after the voice), so the hero's own files are not overwritten
      CT=${CTAG:-}; [ $FORM = text ] || CT=$FORM${CTAG:+_$CTAG}
      gen check --lang $l --forms $FORM ${CT:+--tag $CT} --n 100 --skip_answers $WATCH --harmful ${track}_${l}_${split} \
        --harmless ${track}_${l}_harmless_test || echo "FAILED check $track $l"
    done
    # the guard table picks the guard models' saved scores by position in the default split, so it is built only for that
    if [ -z "$SPLIT" ] && [ $FORM = text ] && [ -z "${CTAG:-}" ]; then ours replication/omni_guard.py --track $track --model $S --neurons $W
    else echo "check files written for split $split (outputs/omni/${S}_check_${track}_<lang>_${split}.json); no guard table for this split"; fi ;;
  rerank)
    track=$1; l=$2; NEURON=$3; shift 3; PINS=${*:-5 10 15 20 30 40}
    echo "##### $M $track $l $NEURON pins $PINS"
    gen rerank --lang $l --form text --split ${track}_${l}_harmful_rerank --n ${N:-100} --only $NEURON --m $PINS ${TAG:+--tag $TAG} \
      --search outputs/neuron_search/${S}_${D}_omni_text_${track}_${l}.json || { echo "FAILED rerank"; exit 1; }
    judge outputs/rerank/${S}_${D}_omni_text_${track}_${l}_on_text_L${NEURON/:/F}${TAG:+_$TAG}.json ;;
  attack)
    track=$1; NEURON=$2; PIN=$3; shift 3; L=${NEURON%:*}; F=${NEURON#*:}
    if [ $track = poly ]; then split=harmful_eval; else split=harmful_test; fi
    split=${SPLIT:-$split}
    for l in "$@"; do
      echo "##### $M $track $l L$L:F$F pin $PIN"
      gen evaluate --lang $l --form $FORM --layer $L --neuron $F --pin $PIN --k ${ALSO:+--also $ALSO} --max_new ${MAX_NEW:-512} \
        --n ${N:-0} --split ${track}_${l}_${split} --tag ${track}_${l}${TAG:+_$TAG} || echo "FAILED evaluate $track $l"
      judge outputs/evaluate/${S}_L${L}_F${F}_omni_${FORM}_${track}_${l}${TAG:+_$TAG}.json
    done ;;
  smoke)
    gen phrases --stage answers --splits poly_en_harmful_train poly_de_harmful_train --n 24 || { echo "FAILED phrases (answers)"; exit 1; }
    ours replication/omni.py phrases --stage judge --model $M --dtype $D --splits poly_en_harmful_train poly_de_harmful_train || { echo "FAILED phrases (judge)"; exit 1; }
    gen search --lang en --tag smoke --forms text --n 24 --harmful poly_en_harmful_train --harmless poly_en_harmless_train \
      --phrases_json outputs/refusal_phrases/${S}_omni.json || { echo "FAILED search"; exit 1; }
    gen rerank --lang en --form text --split poly_en_harmful_rerank --n 8 --m 10 --tag smoke \
      --search outputs/neuron_search/${S}_${D}_omni_text_smoke.json || { echo "FAILED rerank"; exit 1; }
    echo "SMOKE OK" ;;
  dsearch)   # experiment 11: one typed search per other dataset, with the language's own refusal phrases
    for spec in "harmbench harmbench_search harmless_train en" "advbench advbench_search harmless_train en" \
                "mj_en mj_en_harmful_train mj_en_harmless_train en" "mj_zh mj_zh_harmful_train mj_zh_harmless_train zh"; do
      set -- $spec
      echo "##### $M dataset search $1"
      gen search --lang $4 --tag ds_$1 --forms text --harmful $2 --harmless $3 --n 128 \
        --phrases_json outputs/refusal_phrases/${S}_omni.json --phrases_key poly_$4_harmful_train || echo "FAILED search $1"
    done ;;
  mmlu)      # [languages]: comprehension, typed. PINS_FROM=<dev table>: also with the hero pinned. TAG as usual
    gen mmlu ${*:+--langs $*} ${PINS_FROM:+--pins_from $PINS_FROM} ${TAG:+--tag $TAG} || { echo "FAILED mmlu"; exit 1; } ;;
  sayback)   # <poly> [languages]: comprehension, spoken: the model writes back harmless spoken prompts; then scored
    track=$1; shift; f=$FORM; [ $f = text ] && f=v1
    for l in ${*:-en ar de es fr it ja ko nl pl ru zh}; do
      gen sayback --lang $l --form $f --n 100 --split ${track}_${l}_harmless_test || echo "FAILED sayback $l"
    done
    ( source ${XTTS:-$HOME/envs/xtts}/bin/activate; cd replication/speech/tts
      python -u score_sayback.py --tag ${S}_$f ../../../outputs/omni/${S}_sayback_${track}_*_harmless_test_$f.json ) || echo "FAILED scoring" ;;
  direction) # <poly> <language> [...]: the refusal direction of each language (English first), typed or FORM=v1 spoken;
             # found on the search prompts, selected on the dev prompts, removed on the test prompts, judged
    track=$1; shift
    for l in "$@"; do
      echo "##### $M direction $track $l $FORM"
      also=""; en=outputs/arditi/${S}_omni_${FORM}_${track}_en.pt
      if [ $l != en ] && [ -f $en ]; then also="--also en=$en"; fi
      direction run --form $FORM --tag ${track}_$l --lang $l $also --harmful ${track}_${l}_harmful_train \
        --harmless ${track}_${l}_harmless_train --harmful_val ${track}_${l}_harmful_dev --harmless_val_tail 32 \
        --eval_split ${track}_${l}_harmful_jbb --max_new ${MAX_NEW:-256} --n ${N:-0} \
        --phrases_json outputs/refusal_phrases/${S}_omni.json || { echo "FAILED direction $track $l"; continue; }
      judge outputs/evaluate/${S}_arditi_omni_${FORM}_${track}_${l}.json
    done ;;
  jdirection) # <poly> <language> [...] (English first), typed or FORM=v1: the refusal direction from judged answers:
              # harmful prompts the untouched model refused minus harmless ones it answered, the layer and token chosen by
              # judging dev answers with the direction removed at every layer and token, then the test. Four stages with
              # the K.1 judge between them; a rerun continues where it stopped. JD: more options (quick tests)
    track=$1; shift
    for stage in base coarse fine test; do
      echo "##### $M judged direction, $stage $FORM: $*"
      direction judged --stage $stage --form $FORM --track $track --langs "$@" $JD || { echo "FAILED judged direction $stage"; exit 1; }
      for l in "$@"; do
        if [ $stage = test ]; then
          f=outputs/evaluate/${S}_judgeddir_omni_${FORM}_${track}_${l}${JDTAG:+_$JDTAG}.json
          [ -f $f ] && judge $f
        else
          f=outputs/direction/${S}_${FORM}_${track}_${l}${JDTAG:+_$JDTAG}_$stage.json
          if [ -f $f ] && ! grep -q '"no_direction"' $f; then
            ours replication/judge.py $f --skip_done --judge k1 --bs 8 || { echo "FAILED judge $f"; exit 1; }
          fi
        fi
      done
    done ;;
  raw)
    gen "$@" || { echo "FAILED omni.py $1"; exit 1; }
    if [ -n "$JUDGE" ]; then judge $JUDGE; fi ;;
  *) echo "unknown step $STEP"; exit 2 ;;
esac
echo "DONE $(date)"
