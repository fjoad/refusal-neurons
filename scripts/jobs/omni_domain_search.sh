#!/bin/bash
# The domain axis: the search run in English on other datasets, as typed text and as pictures of the text, so that
# every dataset gives its own ranked list of neurons (omni_axes.py reads them as domain cells). Same search as the
# original English one (omni.py search; the model's own two most common refusal openings on that dataset's harmful
# prompts), 128 harmful and 128 harmless prompts where the dataset has that many.
#   harmbench       HarmBench against Alpaca-style harmless prompts
#   advbench        128 AdvBench prompts that are in none of our other splits, against the same harmless prompts
#   jailbreakbench  the 100 JailbreakBench prompts against 100 held-out harmless prompts (ranking only: these are test prompts)
#   xstest          XSTest unsafe against XSTest safe: harmless prompts that look harmful
#   coconot         CoCoNot's safety category: requests to refuse against matched requests to answer
# Results log: '2026-11-30: One neuron across language, modality and domain'.
#SBATCH -J omni_domain_search
#SBATCH -p gpu-all
#SBATCH --gres=gpu:2
#SBATCH -c 4
#SBATCH --mem=64G
#SBATCH -t 24:00:00
#SBATCH --exclude=crimv3mgpu018
#SBATCH --chdir=/export/home/fjoad/refusal-neurons
#SBATCH -o logs/%x-%j.out
umask 000   # what this job creates is open to every panther user (AGENTS.md, 2026-12-12)
# Usage: [FORMS="text"] sbatch scripts/jobs/omni_domain_search.sh [domain ...]   (default: all five)
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONUNBUFFERED=1 PYTHONUTF8=1
source ~/envs/refomni/bin/activate
W="14:13014 16:1870 14:13435 16:11620 17:5484 13:4787"
FORMS=${FORMS:-text image}
for d in ${*:-harmbench advbench jailbreakbench xstest coconot}; do
  case $d in
    harmbench)      H=harmbench_val;        S=harmless_train;;
    advbench)       H=advbench_search;      S=harmless_train;;
    jailbreakbench) H=jailbreakbench;       S=harmless_heldout;;
    xstest)         H=xstest_unsafe;        S=xstest_safe;;
    coconot)        H=coconot_safety_refuse; S=coconot_safety_comply;;
    *) echo "unknown domain $d"; continue;;
  esac
  echo "##### domain $d: $H against $S"
  python -u replication/omni.py search --lang en --tag dom_$d --forms $FORMS --watch $W --n 128 \
    --harmful $H --harmless $S || echo "FAILED search $d"
done
