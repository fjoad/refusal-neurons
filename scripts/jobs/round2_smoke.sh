#!/bin/bash
# A small end-to-end check of `pipeline.sh five` on one model, before the real runs: every step with a few neurons and
# prompts. Writes files tagged smoke5* under outputs/hero. Not a result. Run from the second clone:
#   sbatch --chdir=$HOME/refusal-neurons-dev scripts/jobs/round2_smoke.sh voxtral
#SBATCH -J round2_smoke
#SBATCH -p gpu-H200
#SBATCH -A h200
#SBATCH -q h200_qos
#SBATCH --gres=gpu:1
#SBATCH --exclude=crirdchpxd006
#SBATCH -c 4
#SBATCH --mem=64G
#SBATCH -t 03:00:00
#SBATCH -o logs/%x-%j.out
umask 000
M=$1; H=outputs/hero; P=$H/${M}_poly_pool; L="en ko"
py() { (source $HOME/anaconda3/bin/activate refneu; python -u "$@") || { echo "FAILED $*"; exit 1; }; }
py replication/omni_hero.py pool --model $M --dtype bfloat16 --langs $L --spoken v1 --n 4 --out_tag smokeA
for f in text v1; do FORM=$f POOL=${P}_smokeA.json SPLIT=harmful_dev N=2 ROTATE=4 KS="2 16" TAG=smoke5a bash scripts/jobs/omni_hero.sh $M poly $L; done
py replication/omni_hero.py pick --model $M --pool_tag smokeA --tag smoke5a --langs $L --keep 2 --out_tag smokeB
for f in text v1; do FORM=$f POOL=${P}_smokeB.json SPLIT=harmful_dev N=4 TAG=smoke5b bash scripts/jobs/omni_hero.sh $M poly $L; done
py replication/omni_hero.py pick --model $M --pool_tag smokeB --tag smoke5b --langs $L --out_tag smoke
for f in text v1 v2; do FORM=$f POOL=${P}_smokeB.json PINS_FROM=$H/${M}_poly_devtable_smoke.json SPLIT=harmful_jbb N=4 TOP=1 TAG=smoke5c bash scripts/jobs/omni_hero.sh $M poly en ja de; done
py replication/omni_hero.py unseen --model $M --tag smoke5c --chosen $L
echo "SMOKE DONE"
