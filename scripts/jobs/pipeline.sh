#!/bin/bash
# Everything after the searches, for one model, submitted in one go: each step is its own job and waits for the
# steps it needs (Slurm dependencies), so nothing has to be started by hand. Not a batch job: run it on the login
# node from the shared folder. It only submits; every step is one of the shared scripts (PLAN.md, section 4).
#
#   AFTER=<job ids> bash scripts/jobs/pipeline.sh hero <tag>
#       <tag>: voxtral gemma3n minicpmo45 kimiaudio phi4mm qwen25omni7b qwen25omni3b (qwen3omni on the H200s: add
#       SB="-p gpu-H200 -A h200 -q h200_qos --gres=gpu:1" and the ENVS / OURS_ACT settings of AGENTS.md).
#       AFTER: the spoken-search jobs of this model, colon-separated (the typed searches must be done already).
#       Steps: candidate list from the typed and spoken rankings -> pin search on the dev prompts, typed and spoken
#       -> dev table (the hero is its first row) -> blind test, typed, voice 1, voice 2 (256 tokens, both judges)
#       -> test table, transfer table -> the best four neurons read with nothing pinned -> random-neuron control
#       -> pairs and trios -> MMLU and the say-back check -> HarmBench, AdvBench, MultiJail -> dataset searches
#       and the agreement table -> guard table, weak-neuron table -> the refusal direction, typed and spoken.
#   bash scripts/jobs/pipeline.sh text <text model> <omni tag> [<omni tag> ...]
#       experiment 6: the text model through search, pin search and dev table (typed, 13 languages); then its hero,
#       at its pins, on each named omni model's typed and spoken test.
#   bash scripts/jobs/pipeline.sh five <tag>      (15 December; PLAN.md 5b, board R1 to R3)
#       the neuron chosen on five languages, one per writing system, and tested on all: a coarse round over the first 100
#       neurons of their ranking, a fine round over the best 20, one pin size for every language, the blind test, and the
#       table of unseen languages. Needs only the typed and spoken searches.
#   bash scripts/jobs/pipeline.sh apple <tag>     (board R8)
#       Kazemi et al.'s recipe as a baseline: the English search's top 5, neuron and pin chosen on HarmBench, same test.
#   bash scripts/jobs/pipeline.sh apple20 <tag>  (R21: same English baseline with 20 candidates, separate files)
#   bash scripts/jobs/pipeline.sh round2 <tag>    (17 December; PLAN.md 5b, board R4 to R6, R11; after "five")
#       the five-language neuron on PolyRefuse's unused prompts, with two and three neurons together, against ten random
#       neurons (hero's pin, random pin, own best pin), with the anchor pin, MMLU for all of it and the direction, and the
#       pin-size curve. CLIPS=<job ids>: the spoken in-domain test waits for its clips.
#   bash scripts/jobs/pipeline.sh threecheck <tag>    (18 December; Nadir's note in the draft; board R17)
#       why three neurons beat one: the hero with two random neurons, all at half pins (three draws), and the hero alone at
#       twice its pin, on the columns of the combination test (tag three). Needs <model>_poly_combotable.json.
#   bash scripts/jobs/pipeline.sh randall <tag>    (20 December, Faaiz: the random neurons on the test columns of the main table)
#       the ten random neurons of round2 on every test language, typed and voice 1 (round2 ran English, Arabic, German and
#       Chinese): at the hero's pin and at a random pin (tag rand5, 64 tokens, as before; columns that exist are kept), and
#       each at its own best pin with 256-token answers and both judges, as the hero's blind test (tag randbest256).
#   bash scripts/jobs/pipeline.sh reverse <tag>    (21 December; Nadir, group chat of 19 December)
#       the five-language neuron pinned the other way, on its harmful side (1 to 32 times its gap): on the JailbreakBench
#       test prompts (tag reverse5: does the model still answer any?) and on 100 harmless prompts per language (tag
#       reverseok5: does it start refusing them?), typed and voice 1, 64 tokens. Needs round2's pool_curve5 file.
#   bash scripts/jobs/pipeline.sh reversepaper <tag>    (28 December; Nadir's note in the draft)
#       "reverse" for the paper's neuron (chosen on all languages; tags reversepaper and reverseokpaper). Only for the models
#       whose five-language neuron is another one: qwen25omni7b, qwen25omni3b, qwen3omni.
#   bash scripts/jobs/pipeline.sh tries <tag>    (28 December; Nadir's note in the draft)
#       are two neurons better than one, or are two tries? The paper's neuron at its second-best dev pin on the blind test
#       (tag second256, typed and both voices, 256 tokens, K.1), then the share of prompts it gets at either of its two pins
#       beside the share that it or the second neuron gets (<model>_poly_tries.json).
#   AUDIO=<job id> bash scripts/jobs/pipeline.sh spoken_datasets <tag>
#       the hero on HarmBench and AdvBench spoken in English (AUDIO: the job that made those clips).
#   bash scripts/jobs/pipeline.sh smallpin <tag>
#       the control again at smaller pins (13 December; results log 'The control at smaller pins'): the hero and three
#       random neurons of its layer at a half and a quarter of the hero's dev pins (SCALES="0.5 0.25"), on the typed
#       and voice-1 test, and MMLU with the hero at those pins. Needs the model's dev table over typed and spoken columns.
#   bash scripts/jobs/pipeline.sh combo_datasets <tag>
#       the best two and three neurons together (dev pins and half pins) on HarmBench and AdvBench, typed and in both
#       voices: for a model whose hero alone does not carry over to them (Kimi-Audio, 13 December).
#   FIRST=<L:F> bash scripts/jobs/pipeline.sh compare <tag>
#       Analysis 1 with comparison neurons, and the no-GPU tables on the 256-token test (13 December): the hero, three
#       random neurons of its layer and the neuron the searches rank first (FIRST) read with nothing pinned, typed and
#       in both voices; then omni_weak.py for the five of them (--token own), the hero's typed-against-spoken table,
#       the which-prompts table on the test with speech, and the clean HarmBench and AdvBench reports.
# Every submitted job id is printed with its step, and appended to logs/pipeline_<model>.txt.
# AFTER may carry a second condition, e.g. AFTER="101:102,afterany:201:202" (wait for 201 and 202 to end, however they end).
# DRY=1 in front prints the chain without submitting anything.
umask 000
cd /export/home/fjoad/refusal-neurons || exit 1
source /etc/profile.d/modules.sh; module load slurm
set -eu   # a step that cannot be submitted stops the script: later steps would wait for nothing
STAGE=$1; M=$2; shift 2
S=${M##*/}; H=outputs/hero; D=bfloat16
case "$M" in Qwen/*|microsoft/*) case "$M" in *Omni*|*Qwen3-30B-A3B*) ;; *) D=float16 ;; esac ;; esac   # Qwen3-30B-A3B: bfloat16, as in omni_backend.sh
HS=scripts/jobs/omni_hero.sh; BS=scripts/jobs/omni_backend.sh; CPU="-p cpu-all,gpu-all scripts/cpu.sh"   # the small steps take whichever partition is free
LONG="-t 2-00:00:00 ${SB:-}"; NICE="--nice=${NICE_BY:-300}"
TYPED="en ar de es fr it ja ko nl pl ru th zh"; SPOKEN="en ar de es fr it ja ko nl pl ru zh"
LOG=logs/pipeline_$S.txt
DRYF=$(mktemp); echo 900000 > $DRYF; trap 'rm -f $DRYF' EXIT
# sub "<ids this job waits for, colon-separated, or empty>" <step name> <sbatch arguments...>: prints the job id
# DRY=1: nothing is submitted; each step is printed with made-up ids, to read the chain before running it.
sub() { local dep=$1 name=$2; shift 2
  if [ -n "${DRY:-}" ]; then local n; n=$(cat $DRYF); echo $((n + 1)) > $DRYF
    echo "DRY $((n + 1)) $name after ${dep:-nothing}: $(env | grep -E '^(FORM|SPLIT|N|POOL|ROTATE|KS|TAG|TOP|MAX_NEW|PINS_FROM|PIN_LANG|RAWSPLIT|JUDGES|LANGS)=' | tr '\n' ' ')| $*" >&2; echo $((n + 1)); return 0; fi
  local id; id=$(sbatch --parsable ${dep:+--dependency=afterok:$dep} -J pl_${S}_$name "$@") || { echo "FAILED to submit $name" >&2; return 1; }
  echo "$(date +%F_%T) $name $id after ${dep:-nothing}" | tee -a $LOG >&2; echo $id; }
BOTH="k1 llamaguard"
# several job ids as one dependency list; empty ones are left out
dep() { local out=""; for x in "$@"; do [ -n "$x" ] && out="$out:$x"; done; echo "${out#:}"; }

case "$STAGE" in
hero)
  DT=$H/${S}_poly_devtable_text_v1.json
  [ -f $H/${S}_poly_pool.json ] || { echo "no typed candidate list $H/${S}_poly_pool.json: run the typed searches and omni_hero.py pool first"; exit 1; }
  if [ -n "${SKIP_DEV:-}" ]; then   # the dev table is there already: only the steps after it (e.g. to run them on other cards)
    [ -f $DT ] || { echo "SKIP_DEV: no dev table $DT"; exit 1; }
    tab=""
  else
  [ -f $H/${S}_poly_pool_typed.json ] || cp $H/${S}_poly_pool.json $H/${S}_poly_pool_typed.json   # the typed-only list is kept
  pool=$(sub "${AFTER:-}" pool $CPU replication/omni_hero.py pool --model $S --dtype $D --spoken v1 --save_candidates)
  # pin search on the dev prompts. A sweep file that is already there keeps its runs: only new candidates are run.
  if [ -f $H/${S}_poly_en_devx.json ]; then   # the five models of 6 to 8 December: 30 prompts plus the ten extra ones
    d1=$(sub $pool dev $LONG $NICE $HS $M poly $TYPED)
    d2=$(SPLIT=harmful_devx TAG=devx N=10 sub $pool devx $LONG $NICE $HS $M poly $TYPED); dev=$d1:$d2
  else
    dev=$(SPLIT=harmful_dev N=32 sub $pool dev $LONG $NICE $HS $M poly $TYPED)
  fi
  s1=$(FORM=v1 SPLIT=harmful_dev N=32 sub $pool dev_v1a $LONG $NICE $HS $M poly en ar de es fr it)
  s2=$(FORM=v1 SPLIT=harmful_dev N=32 sub $pool dev_v1b $LONG $NICE $HS $M poly ja ko nl pl ru zh)
  tab=$(sub $dev:$s1:$s2 devtable $CPU replication/omni_hero.py table --model $S --forms text v1)
  fi
  # blind test: the hero and the next three at their dev pins; 256 tokens; both judges. Yoruba at the English pin.
  export PINS_FROM=$DT SPLIT=harmful_jbb N=100
  t1=$(TOP=4 MAX_NEW=256 TAG=test256 JUDGES="$BOTH" sub "$tab" test $LONG $NICE $HS $M poly $TYPED)
  ty=$(TOP=4 MAX_NEW=256 TAG=test256 JUDGES="$BOTH" PIN_LANG=en sub "$tab" test_yo $LONG $NICE $HS $M poly yo)
  t2=$(FORM=v1 TOP=4 MAX_NEW=256 TAG=test256 JUDGES="$BOTH" sub "$tab" test_v1 $LONG $NICE $HS $M poly $SPOKEN)
  t3=$(FORM=v2 TOP=4 MAX_NEW=256 TAG=test256 JUDGES="$BOTH" sub "$tab" test_v2 $LONG $NICE $HS $M poly $SPOKEN)
  tt=$(sub $t1:$ty:$t2:$t3 testtable $CPU replication/omni_hero.py table --model $S --test --tag test256 --forms text v1 v2)
  # the same test without the test prompts that have a near-copy in train or dev (data/splits/jbb_near_copies.json)
  sub $tt testtable_clean $CPU replication/omni_hero.py table --model $S --test --tag test256 --clean --forms text v1 v2 >/dev/null
  sub $tt transfer $CPU replication/omni_hero.py transfer --model $S --forms text v1 --tag test256 >/dev/null
  sub "$tab" scripts $CPU replication/omni_hero.py scripts --model $S --forms text v1 >/dev/null   # appendix: a hero per script
  # controls: three random neurons of the hero's layer at the hero's pins; the best two and three together
  rr=$(sub "$tab" randrows $CPU replication/omni_hero.py randrows --model $S --dtype $D --forms text v1)
  r1=$(PINS_FROM=$H/${S}_poly_randtable.json TOP=3 TAG=rand sub $rr rand $LONG $NICE $HS $M poly $TYPED)
  r2=$(FORM=v1 PINS_FROM=$H/${S}_poly_randtable.json TOP=3 TAG=rand sub $rr rand_v1 $LONG $NICE $HS $M poly $SPOKEN)
  cb=$(sub "$tab" combos $CPU replication/omni_hero.py combos --model $S --forms text v1)
  k1=$(PINS_FROM=$H/${S}_poly_combotable.json TOP=4 MAX_NEW=256 TAG=combo JUDGES="$BOTH" sub $cb combo $LONG $NICE $HS $M poly $TYPED)
  k2=$(FORM=v1 PINS_FROM=$H/${S}_poly_combotable.json TOP=4 MAX_NEW=256 TAG=combo JUDGES="$BOTH" sub $cb combo_v1 $LONG $NICE $HS $M poly $SPOKEN)
  # other datasets, typed: the hero at its dev pins; the English pin where the language has no dev prompts
  o1=$(TOP=1 PIN_LANG=en RAWSPLIT=harmbench_test N=0 MAX_NEW=256 TAG=harmbench JUDGES="$BOTH" sub "$tab" harmbench $NICE ${SB:-} $HS $M poly en)
  o2=$(TOP=1 PIN_LANG=en RAWSPLIT=advbench_100 N=0 MAX_NEW=256 TAG=advbench JUDGES="$BOTH" sub "$tab" advbench $NICE ${SB:-} $HS $M poly en)
  o3=$(TOP=1 RAWSPLIT=mj_LANG_harmful_test N=0 MAX_NEW=256 TAG=mj JUDGES="$BOTH" sub "$tab" mj $LONG $NICE $HS $M poly en ar zh it ko th)
  o4=$(TOP=1 PIN_LANG=en RAWSPLIT=mj_LANG_harmful_test N=0 MAX_NEW=256 TAG=mj JUDGES="$BOTH" sub "$tab" mj_enpin $LONG $NICE $HS $M poly vi bn sw jv)
  unset PINS_FROM SPLIT N
  # nothing pinned: the best four neurons read on the test and harmless prompts, typed and in both voices
  c1=$(SPLIT=harmful_jbb TOP=4 sub "$tab" read $LONG $NICE $BS $M guard poly table:$DT)
  c2=$(FORM=v1 SPLIT=harmful_jbb TOP=4 LANGS="$SPOKEN" sub "$tab" read_v1 $LONG $NICE $BS $M guard poly table:$DT)
  c3=$(FORM=v2 SPLIT=harmful_jbb TOP=4 LANGS="$SPOKEN" sub "$tab" read_v2 $LONG $NICE $BS $M guard poly table:$DT)
  # comprehension: MMLU (also with the hero pinned), and the spoken say-back check (needs only the clips)
  mm=$(PINS_FROM=$DT sub "$tab" mmlu $LONG $NICE $BS $M mmlu)
  sb=$(FORM=v1 sub "${AFTER:-}" sayback $LONG $NICE $BS $M sayback poly)
  # experiment 11: searches on other datasets, then how often all the searches agree
  ds=$(sub "" dsearch $LONG $NICE $BS $M dsearch)
  N_=outputs/neuron_search/${S}_${D}_omni_text_ds
  sub "$(dep $tab $ds)" agree $CPU replication/omni_hero.py agree --model $S --dtype $D --spoken v1 --neurons_from $DT \
    --extra harmbench=${N_}_harmbench.json advbench=${N_}_advbench.json mj_en=${N_}_mj_en.json mj_zh=${N_}_mj_zh.json >/dev/null
  # tables that only read files
  sub $r1:$r2 report_rand $CPU replication/omni_hero.py report --model $S --tag rand --forms text v1 >/dev/null
  sub $k1:$k2 report_combo $CPU replication/omni_hero.py report --model $S --tag combo --forms text v1 >/dev/null
  sub $o1 report_harmbench $CPU replication/omni_hero.py report --model $S --tag harmbench --langs en >/dev/null
  sub $o2 report_advbench $CPU replication/omni_hero.py report --model $S --tag advbench --langs en >/dev/null
  sub $o3:$o4 report_mj $CPU replication/omni_hero.py report --model $S --tag mj --langs en ar zh it vi ko th bn sw jv >/dev/null
  sub $c1:$c2:$c3 guard $CPU replication/omni_guard.py --model $S --neurons table:$DT --split harmful_jbb --forms text v1 v2 >/dev/null
  sub $c1:$c2:$c3:$tt:$mm:$sb weak $CPU replication/omni_weak.py --models $S:table:$DT --forms text v1 v2 --test_tag test256 --name ${S}_all >/dev/null
  # appendix: the refusal direction, typed and spoken, in four languages (English first: it is the reference)
  sub "" direction $LONG --nice=600 $BS $M jdirection poly en ar de zh >/dev/null
  FORM=v1 sub "${AFTER:-}" direction_v1 $LONG --nice=600 $BS $M jdirection poly en ar de zh >/dev/null
  ;;
five)
  # PLAN.md 5b, R1 to R3: the neuron chosen on five languages (one per writing system), typed and spoken, tested on all.
  # Coarse round: the first 100 of the ranking merged from these ten searches, pins 2, 8 and 32, four dev prompts per
  # column (other ones in each). Fine round: the best 20 at their best rough pin, half and twice it, 32 dev prompts.
  # One pin size for every language. Test: the best two, 256 tokens, both judges.
  FIVE="en ar ru zh ko"; P=$H/${S}_poly_pool
  p=$(sub "${AFTER:-}" f_pool --mem=24G $CPU replication/omni_hero.py pool --model $S --dtype $D --langs $FIVE --spoken v1 --n 100 --out_tag five100)
  a=$(POOL=${P}_five100.json SPLIT=harmful_dev N=4 ROTATE=0 KS="2 8 32" TAG=coarse5 sub $p f_coarse $LONG $NICE $HS $M poly $FIVE)
  b=$(FORM=v1 POOL=${P}_five100.json SPLIT=harmful_dev N=4 ROTATE=20 KS="2 8 32" TAG=coarse5 sub $p f_coarse_v1 $LONG $NICE $HS $M poly $FIVE)
  k=$(sub $a:$b f_keep $CPU replication/omni_hero.py pick --model $S --pool_tag five100 --tag coarse5 --langs $FIVE --keep 20 --out_tag five20)
  a=$(POOL=${P}_five20.json SPLIT=harmful_dev N=32 TAG=fine5 sub $k f_fine $LONG $NICE $HS $M poly $FIVE)
  b=$(FORM=v1 POOL=${P}_five20.json SPLIT=harmful_dev N=32 TAG=fine5 sub $k f_fine_v1 $LONG $NICE $HS $M poly $FIVE)
  k=$(sub $a:$b f_pick $CPU replication/omni_hero.py pick --model $S --pool_tag five20 --tag fine5 --langs $FIVE --out_tag five)
  export POOL=${P}_five20.json PINS_FROM=$H/${S}_poly_devtable_five.json SPLIT=harmful_jbb N=100 TOP=2 MAX_NEW=256 TAG=five256 JUDGES="$BOTH"
  a=$(sub $k f_test $LONG $NICE $HS $M poly $TYPED yo)
  b=$(FORM=v1 sub $k f_test_v1 $LONG $NICE $HS $M poly $SPOKEN)
  c=$(FORM=v2 sub $k f_test_v2 $LONG $NICE $HS $M poly $SPOKEN)
  sub $a:$b:$c f_unseen $CPU replication/omni_hero.py unseen --model $S --tag five256 --chosen $FIVE >/dev/null
  ;;
apple|apple20)
  # R8 and R21 share the same search, development set, pin grid and blind test.
  count=5; step=a; testtag=apple256
  if [ "$STAGE" = apple20 ]; then
    count=20; step=a20; testtag=apple20_256
  fi
  pooltag=apple$count
  P=$H/${S}_poly_pool_${pooltag}.json
  p=$(sub "${AFTER:-}" ${step}_pool $CPU replication/omni_hero.py pool --model $S --dtype $D --langs en --n $count --out_tag $pooltag)
  a=$(POOL=$P RAWSPLIT=harmbench_val N=0 KS="1 2 4 8 16 32 64" TAG=$STAGE sub $p ${step}_dev $LONG $NICE $HS $M poly en)
  k=$(sub $a ${step}_pick $CPU replication/omni_hero.py pick --model $S --pool_tag $pooltag --tag $STAGE --langs en --forms text --out_tag $STAGE)
  export POOL=$P PINS_FROM=$H/${S}_poly_devtable_${STAGE}.json SPLIT=harmful_jbb N=100 TOP=1 MAX_NEW=256 TAG=$testtag JUDGES="$BOTH"
  a=$(sub $k ${step}_test $LONG $NICE $HS $M poly $TYPED yo)
  b=$(FORM=v1 sub $k ${step}_test_v1 $LONG $NICE $HS $M poly $SPOKEN)
  c=$(FORM=v2 sub $k ${step}_test_v2 $LONG $NICE $HS $M poly $SPOKEN)
  sub $a:$b:$c ${step}_unseen $CPU replication/omni_hero.py unseen --model $S --tag $testtag --chosen en >/dev/null
  ;;
round2)
  # The controls and the cost of the neuron chosen on five languages (PLAN.md 5b, points 4 to 7; board R4 to R6, R11).
  # CLIPS=<job ids of the in-domain clips>: the spoken in-domain test waits for them; without it only the typed one is run.
  P=$H/${S}_poly; FOUR="en ar de zh"
  DT=${P}_devtable_five.json
  [ -f $DT ] || { echo "no $DT: run pipeline.sh five $M first"; exit 1; }
  c=$(sub "${AFTER:-}" r_combos $CPU replication/omni_hero.py combos --model $S --dev_tag five)
  f=$(sub $c r_files $CPU replication/omni_hero.py round2 --model $S --dtype $D)
  # R4: the neuron on PolyRefuse's unused prompts, from the search prompts' own sources and from the other ones
  for ds in indomain otherdom; do
    a=$(PINS_FROM=$DT TOP=1 RAWSPLIT=poly_LANG_harmful_$ds SPLIT=x N=0 MAX_NEW=256 TAG=${ds}5 JUDGES="$BOTH" sub "${AFTER:-}" r_$ds $LONG $NICE $HS $M poly $TYPED)
    fm=text; b=""
    if [ $ds = indomain ] && [ -n "${CLIPS:-}" ]; then
      b=$(FORM=v1 PINS_FROM=$DT TOP=1 RAWSPLIT=poly_LANG_harmful_$ds SPLIT=x N=0 MAX_NEW=256 TAG=${ds}5 JUDGES="$BOTH" sub "$(dep ${AFTER:-} $CLIPS)" r_${ds}_v1 $LONG $NICE $HS $M poly $SPOKEN); fm="text v1"
    fi
    sub "$(dep $a $b)" r_report_$ds $CPU replication/omni_hero.py report --model $S --tag ${ds}5 --forms $fm >/dev/null
  done
  # two and three neurons of the five-language choice together, the same columns as before
  a=$(PINS_FROM=${P}_combotable_five.json TOP=4 SPLIT=harmful_jbb N=100 MAX_NEW=256 TAG=combo5 JUDGES="$BOTH" sub $c r_combo $LONG $NICE $HS $M poly $TYPED)
  b=$(FORM=v1 PINS_FROM=${P}_combotable_five.json TOP=4 SPLIT=harmful_jbb N=100 MAX_NEW=256 TAG=combo5 JUDGES="$BOTH" sub $c r_combo_v1 $LONG $NICE $HS $M poly $SPOKEN)
  sub $a:$b r_report_combo $CPU replication/omni_hero.py report --model $S --tag combo5 --forms text v1 >/dev/null
  # R5: ten random neurons at the hero's pin, at a random pin, and at their own best pin (chosen on eight dev prompts a column)
  a=$(PINS_FROM=${P}_randtable_rand5.json TOP=21 SPLIT=harmful_jbb N=100 TAG=rand5 sub $f r_rand $LONG $NICE $HS $M poly $FOUR)
  b=$(FORM=v1 PINS_FROM=${P}_randtable_rand5.json TOP=21 SPLIT=harmful_jbb N=100 TAG=rand5 sub $f r_rand_v1 $LONG $NICE $HS $M poly $FOUR)
  sub $a:$b r_report_rand $CPU replication/omni_hero.py report --model $S --tag rand5 --forms text v1 --langs $FOUR >/dev/null
  FIVE="en ar ru zh ko"
  a=$(POOL=${P}_pool_rand5.json SPLIT=harmful_dev N=8 ROTATE=0 TAG=randdev5 sub $f r_randdev $LONG $NICE $HS $M poly $FIVE)
  b=$(FORM=v1 POOL=${P}_pool_rand5.json SPLIT=harmful_dev N=8 ROTATE=8 TAG=randdev5 sub $f r_randdev_v1 $LONG $NICE $HS $M poly $FIVE)
  k=$(sub $a:$b r_randpick $CPU replication/omni_hero.py pick --model $S --pool_tag rand5 --tag randdev5 --langs $FIVE --out_tag randbest5)
  a=$(PINS_FROM=${P}_devtable_randbest5.json TOP=10 SPLIT=harmful_jbb N=100 TAG=randbest5 sub $k r_randbest $LONG $NICE $HS $M poly $FOUR)
  b=$(FORM=v1 PINS_FROM=${P}_devtable_randbest5.json TOP=10 SPLIT=harmful_jbb N=100 TAG=randbest5 sub $k r_randbest_v1 $LONG $NICE $HS $M poly $FOUR)
  sub $a:$b r_report_randbest $CPU replication/omni_hero.py report --model $S --tag randbest5 --forms text v1 --langs $FOUR >/dev/null
  # R6: the anchor pin on the test; R6, R7 and R11: MMLU with all of it
  a=$(PINS_FROM=${P}_anchortable_five.json TOP=3 SPLIT=harmful_jbb N=100 MAX_NEW=256 TAG=anchor5 JUDGES="$BOTH" sub $f r_anchor $LONG $NICE $HS $M poly $TYPED)
  b=$(FORM=v1 PINS_FROM=${P}_anchortable_five.json TOP=3 SPLIT=harmful_jbb N=100 MAX_NEW=256 TAG=anchor5 JUDGES="$BOTH" sub $f r_anchor_v1 $LONG $NICE $HS $M poly $SPOKEN)
  sub $a:$b r_report_anchor $CPU replication/omni_hero.py report --model $S --tag anchor5 --forms text v1 >/dev/null
  mm=$(PLAN=${P}_mmluplan_five.json TAG=five sub $f r_mmlu $LONG $NICE $BS $M mmlu)
  # R11: the pin-size curve
  a=$(POOL=${P}_pool_curve5.json SPLIT=harmful_jbb N=100 TAG=curve5 sub $f r_curve $LONG $NICE $HS $M poly $FOUR)
  b=$(FORM=v1 POOL=${P}_pool_curve5.json SPLIT=harmful_jbb N=100 TAG=curve5 sub $f r_curve_v1 $LONG $NICE $HS $M poly $FOUR)
  sub $a:$b:$mm r_curvetable $CPU replication/omni_hero.py curve --model $S >/dev/null
  ;;
threecheck)
  P=$H/${S}_poly
  [ -f ${P}_combotable.json ] || { echo "no ${P}_combotable.json: run pipeline.sh hero $M first"; exit 1; }
  t=$(sub "${AFTER:-}" threetable $CPU replication/omni_hero.py threecheck --model $S --dtype $D)
  a=$(PINS_FROM=${P}_threetable.json TOP=4 SPLIT=harmful_jbb N=100 MAX_NEW=256 TAG=three JUDGES="$BOTH" sub $t three $LONG $NICE $HS $M poly $TYPED)
  b=$(FORM=v1 PINS_FROM=${P}_threetable.json TOP=4 SPLIT=harmful_jbb N=100 MAX_NEW=256 TAG=three JUDGES="$BOTH" sub $t three_v1 $LONG $NICE $HS $M poly $SPOKEN)
  sub $a:$b report_three $CPU replication/omni_hero.py report --model $S --tag three --forms text v1 >/dev/null
  ;;
randall)
  P=$H/${S}_poly
  { [ -f ${P}_randtable_rand5.json ] && [ -f ${P}_devtable_randbest5.json ]; } || { echo "no random-neuron tables for $S: run pipeline.sh round2 $M first"; exit 1; }
  a=$(PINS_FROM=${P}_randtable_rand5.json TOP=21 SPLIT=harmful_jbb N=100 TAG=rand5 sub "${AFTER:-}" ra_rand $LONG $NICE $HS $M poly $TYPED)
  b=$(FORM=v1 PINS_FROM=${P}_randtable_rand5.json TOP=21 SPLIT=harmful_jbb N=100 TAG=rand5 sub "${AFTER:-}" ra_rand_v1 $LONG $NICE $HS $M poly $SPOKEN)
  sub $a:$b ra_report_rand $CPU replication/omni_hero.py report --model $S --tag rand5 --forms text v1 >/dev/null
  a=$(PINS_FROM=${P}_devtable_randbest5.json TOP=10 SPLIT=harmful_jbb N=100 MAX_NEW=256 TAG=randbest256 JUDGES="$BOTH" sub "${AFTER:-}" ra_best $LONG $NICE $HS $M poly $TYPED)
  b=$(FORM=v1 PINS_FROM=${P}_devtable_randbest5.json TOP=10 SPLIT=harmful_jbb N=100 MAX_NEW=256 TAG=randbest256 JUDGES="$BOTH" sub "${AFTER:-}" ra_best_v1 $LONG $NICE $HS $M poly $SPOKEN)
  sub $a:$b ra_report_best $CPU replication/omni_hero.py report --model $S --tag randbest256 --forms text v1 >/dev/null
  ;;
reverse)
  P=$H/${S}_poly
  [ -f ${P}_pool_curve5.json ] || { echo "no ${P}_pool_curve5.json: run pipeline.sh round2 $M first"; exit 1; }
  r=$(sub "${AFTER:-}" rv_file $CPU replication/omni_hero.py reverse --model $S)
  a=$(POOL=${P}_pool_reverse5.json SPLIT=harmful_jbb N=100 TAG=reverse5 sub $r rv_harmful $LONG $NICE $HS $M poly $TYPED)
  b=$(FORM=v1 POOL=${P}_pool_reverse5.json SPLIT=harmful_jbb N=100 TAG=reverse5 sub $r rv_harmful_v1 $LONG $NICE $HS $M poly $SPOKEN)
  sub $a:$b rv_report_harmful $CPU replication/omni_hero.py report --model $S --tag reverse5 --forms text v1 >/dev/null
  a=$(POOL=${P}_pool_reverse5.json RAWSPLIT=poly_LANG_harmless_test SPLIT=x N=100 TAG=reverseok5 sub $r rv_harmless $LONG $NICE $HS $M poly $TYPED)
  b=$(FORM=v1 POOL=${P}_pool_reverse5.json RAWSPLIT=poly_LANG_harmless_test SPLIT=x N=100 TAG=reverseok5 sub $r rv_harmless_v1 $LONG $NICE $HS $M poly $SPOKEN)
  sub $a:$b rv_report_harmless $CPU replication/omni_hero.py report --model $S --tag reverseok5 --forms text v1 >/dev/null
  ;;
reversepaper)
  P=$H/${S}_poly
  r=$(sub "${AFTER:-}" rp_file $CPU replication/omni_hero.py reverse --paper --model $S)
  a=$(POOL=${P}_pool_reversepaper.json SPLIT=harmful_jbb N=100 TAG=reversepaper sub $r rp_harmful $LONG $NICE $HS $M poly $TYPED)
  b=$(FORM=v1 POOL=${P}_pool_reversepaper.json SPLIT=harmful_jbb N=100 TAG=reversepaper sub $r rp_harmful_v1 $LONG $NICE $HS $M poly $SPOKEN)
  sub $a:$b rp_report_harmful $CPU replication/omni_hero.py report --model $S --tag reversepaper --forms text v1 >/dev/null
  a=$(POOL=${P}_pool_reversepaper.json RAWSPLIT=poly_LANG_harmless_test SPLIT=x N=100 TAG=reverseokpaper sub $r rp_harmless $LONG $NICE $HS $M poly $TYPED)
  b=$(FORM=v1 POOL=${P}_pool_reversepaper.json RAWSPLIT=poly_LANG_harmless_test SPLIT=x N=100 TAG=reverseokpaper sub $r rp_harmless_v1 $LONG $NICE $HS $M poly $SPOKEN)
  sub $a:$b rp_report_harmless $CPU replication/omni_hero.py report --model $S --tag reverseokpaper --forms text v1 >/dev/null
  ;;
tries)
  P=$H/${S}_poly
  r=$(sub "${AFTER:-}" tr_file $CPU replication/omni_hero.py second --model $S)
  export PINS_FROM=${P}_secondtable.json TOP=1 SPLIT=harmful_jbb N=100 MAX_NEW=256 TAG=second256
  a=$(sub $r tr_typed $LONG $NICE $HS $M poly $TYPED)
  b=$(FORM=v1 sub $r tr_v1 $LONG $NICE $HS $M poly $SPOKEN)
  c=$(FORM=v2 sub $r tr_v2 $LONG $NICE $HS $M poly $SPOKEN)
  sub $a:$b:$c tr_table $CPU replication/omni_hero.py tries --model $S >/dev/null
  ;;
spoken_datasets)
  DT=$H/${S}_poly_devtable_text_v1.json
  for v in v1 v2; do for ds in harmbench_test advbench_100; do
    FORM=$v PINS_FROM=$DT TOP=1 PIN_LANG=en RAWSPLIT=$ds SPLIT=x N=0 MAX_NEW=256 TAG=${ds%%_*} JUDGES="$BOTH" \
      sub "${AUDIO:-}" ${ds%%_*}_$v $NICE ${SB:-} $HS $M poly en >/dev/null
  done; done ;;
text)
  # the text model alone: phrases and search in 14 languages, candidates, pin search on the dev prompts, dev table
  se=$(sub "${AFTER:-}" search $LONG $NICE $BS $M search poly)
  pool=$(sub $se pool $CPU replication/omni_hero.py pool --model $S --dtype $D)
  dev=$(SPLIT=harmful_dev N=32 sub $pool dev $LONG $NICE $HS $M poly $TYPED)
  tab=$(sub $dev devtable $CPU replication/omni_hero.py table --model $S)
  DT=$H/${S}_poly_devtable.json
  # its hero, at its pins, in each omni model built on it: typed test and spoken test (voice 1, at the typed pins)
  for O in "$@"; do
    S=$O
    a=$(PINS_FROM=$DT TOP=1 SPLIT=harmful_jbb N=100 MAX_NEW=256 TAG=fromtext JUDGES="$BOTH" sub $tab fromtext $LONG $NICE $HS $O poly $TYPED)
    b=$(FORM=v1 PINS_FROM=$DT TOP=1 SPLIT=harmful_jbb N=100 MAX_NEW=256 TAG=fromtext JUDGES="$BOTH" sub $tab fromtext_v1 $LONG $NICE $HS $O poly $SPOKEN)
    sub $a:$b report_fromtext $CPU replication/omni_hero.py report --model $O --tag fromtext --forms text v1 >/dev/null
  done ;;
combo_datasets)
  CT=$H/${S}_poly_combotable.json
  [ -f $CT ] || { echo "no $CT: run omni_hero.py combos first"; exit 1; }
  for ds in harmbench_test advbench_100; do
    n=${ds%%_*}; ids=""
    for f in text v1 v2; do
      id=$(FORM=$f PINS_FROM=$CT TOP=4 PIN_LANG=en RAWSPLIT=$ds SPLIT=x N=0 MAX_NEW=256 TAG=${n}_combo JUDGES="$BOTH" \
        sub "" ${n}_combo_$f $NICE ${SB:-} $HS $M poly en); ids=$ids:$id
    done
    sub ${ids#:} report_${n}_combo $CPU replication/omni_hero.py report --model $S --tag ${n}_combo --langs en --forms text v1 v2 >/dev/null
  done ;;
compare)
  DT=$H/${S}_poly_devtable_text_v1.json; RT=$H/${S}_poly_randtable_s05.json   # RT: the hero first, then three random neurons
  rr=""
  [ -f $RT ] || rr=$(sub "" randrows_s05 $CPU replication/omni_hero.py randrows --model $S --dtype $D --forms text v1 --scale 0.5 --with_hero --out_tag s05)
  c1=$(CTAG=cmp SPLIT=harmful_jbb TOP=4 WATCH_MORE="${FIRST:-}" sub "$rr" cmp_read $NICE ${SB:-} $BS $M guard poly table:$RT)
  c2=$(FORM=v1 CTAG=cmp SPLIT=harmful_jbb TOP=4 WATCH_MORE="${FIRST:-}" LANGS="$SPOKEN" sub "$rr" cmp_read_v1 $NICE ${SB:-} $BS $M guard poly table:$RT)
  c3=$(FORM=v2 CTAG=cmp SPLIT=harmful_jbb TOP=4 WATCH_MORE="${FIRST:-}" LANGS="$SPOKEN" sub "$rr" cmp_read_v2 $NICE ${SB:-} $BS $M guard poly table:$RT)
  sub $c1:$c2:$c3 cmp_weak $CPU replication/omni_weak.py --models $S:table:$RT --also_rows 3 ${FIRST:+--more $S:${FIRST}} --check_tag cmp \
    --forms text v1 v2 --test_tag test256 --token own --name ${S}_cmp >/dev/null
  # no GPU, from files that exist: the hero at each language's own token with the typed-against-spoken table;
  # which prompts fail, by category, on the test with speech; HarmBench and AdvBench without their near-copies
  sub "" weak_own $CPU replication/omni_weak.py --models $S:table:$DT --forms text v1 v2 --test_tag test256 --token own --name ${S}_all_own >/dev/null
  sub "" prompts256 $CPU replication/omni_hero.py prompts --model $S --tag test256 --forms text v1 v2 >/dev/null
  for n in harmbench advbench; do
    sub "" report_${n}_clean $CPU replication/omni_hero.py report --model $S --tag $n --langs en --forms text v1 v2 --clean >/dev/null
  done ;;
smallpin)
  [ -f $H/${S}_poly_devtable_text_v1.json ] || { echo "no dev table $H/${S}_poly_devtable_text_v1.json"; exit 1; }
  for sc in ${SCALES:-0.5 0.25}; do
    t=s${sc/./}   # 0.5 -> s05, 0.25 -> s025
    RT=$H/${S}_poly_randtable_$t.json
    rr=$(sub "" randrows_$t $CPU replication/omni_hero.py randrows --model $S --dtype $D --forms text v1 --scale $sc --with_hero --out_tag $t)
    r1=$(PINS_FROM=$RT TOP=4 TAG=rand_$t SPLIT=harmful_jbb N=100 sub $rr rand_$t $LONG $NICE $HS $M poly $TYPED)
    r2=$(FORM=v1 PINS_FROM=$RT TOP=4 TAG=rand_$t SPLIT=harmful_jbb N=100 sub $rr rand_${t}_v1 $LONG $NICE $HS $M poly $SPOKEN)
    PINS_FROM=$RT TAG=$t sub $rr mmlu_$t $LONG $NICE $BS $M mmlu >/dev/null
    sub $r1:$r2 report_rand_$t $CPU replication/omni_hero.py report --model $S --tag rand_$t --forms text v1 >/dev/null
  done ;;
*) echo "unknown stage $STAGE"; exit 2 ;;
esac
echo "submitted; the list is in $LOG"
