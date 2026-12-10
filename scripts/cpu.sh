#!/bin/bash
#SBATCH -J cpu
#SBATCH -p cpu-all
#SBATCH -c 1
#SBATCH --mem=8G
#SBATCH -t 00:20:00
#SBATCH --chdir=/export/home/fjoad/refusal-neurons
#SBATCH -o logs/%x-%j.out

# Runs one repo script on a CPU node, for quick analyses of outputs/.
# Usage: sbatch scripts/cpu.sh replication/summarize.py outputs/rerank/<file>.json
# OURS_ACT, as in omni_backend.sh and omni_hero.sh, lets a second person use these environments
# (e.g. OURS_ACT="source /export/home/fjoad/anaconda3/bin/activate refneu" for a user with no ~/anaconda3).
${OURS_ACT:-source $HOME/anaconda3/bin/activate refneu}   # $HOME, not ~: a tilde inside ${...:-...} is not expanded
python -u "$@"
