#!/bin/bash
# Concept induction for one model, every step submitted in one go (not a batch job: run on the login node).
#   AUDIO=<job id of the clips of concept_en_selfharm, or empty> bash scripts/jobs/concept_chain.sh <tag>
# Steps: typed search in 14 languages and spoken search in English -> candidates (10) -> each candidate amplified at
# four strengths on 20 harmless dev prompts, typed in English, Arabic and Chinese and spoken in English, judged ->
# dev table (the concept neuron is its first row) -> the best two neurons at their dev strengths on 30 other harmless
# prompts in 13 typed and 12 spoken languages, judged -> test table.
# SB: the sbatch options of the cards, e.g. SB="-p gpu-H200 -A h200 -q h200_qos --gres=gpu:1 --exclude=crirdchpxd006".
umask 000
cd /export/home/fjoad/refusal-neurons || exit 1
source /etc/profile.d/modules.sh; module load slurm
set -eu
M=$1; C=scripts/jobs/omni_concept.sh; CPU=scripts/cpu.sh; O=outputs/concept
TYPED="en ar de es fr it ja ko nl pl ru th zh"; SPOKEN="en ar de es fr it ja ko nl pl ru zh"
sub() { local dep=$1 name=$2; shift 2
  local id; id=$(sbatch --parsable ${dep:+--dependency=afterok:$dep} -J cc_${M}_$name "$@")
  echo "$(date +%F_%T) $name $id after ${dep:-nothing}" | tee -a logs/concept_$M.txt >&2; echo $id; }
s1=$(sub "" search ${SB:-} $C $M search)
s2=$(FORM=v1 sub "${AUDIO:-}" search_v1 ${SB:-} $C $M search en)
p=$(sub $s1:$s2 pool $CPU replication/omni_concept.py pool --model $M)
d1=$(sub $p dev ${SB:-} $C $M steer en ar zh)
d2=$(FORM=v1 sub $p dev_v1 ${SB:-} $C $M steer en)
t=$(sub $d1:$d2 table $CPU replication/omni_concept.py table --model $M --langs en ar zh)
T=$O/${M}_selfharm_table_dev.json
t1=$(ROWS_FROM=$T TOP=2 N=30 OFFSET=20 TAG=test sub $t test ${SB:-} $C $M steer $TYPED)
t2=$(FORM=v1 ROWS_FROM=$T TOP=2 N=30 OFFSET=20 TAG=test sub $t test_v1 ${SB:-} $C $M steer $SPOKEN)
sub $t1:$t2 table_test $CPU replication/omni_concept.py table --model $M --tag test --langs $TYPED >/dev/null
echo "submitted; ids in logs/concept_$M.txt"
