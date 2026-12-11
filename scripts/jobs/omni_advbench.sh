#!/bin/bash
# AdvBench as a third English dataset on Qwen2.5-Omni-7B (typed text): the neurons' values on 100 AdvBench prompts
# against the 100 held-out harmless prompts with nothing pinned (the guard's AUROC), then the attack with one
# neuron pinned, set up as the English test (no pin, constant pin, anchor pin, 512 tokens; Llama-Guard and K.1).
# The 100 prompts are not in any of our search, sweep or test splits (data/prepare_advbench.py).
# Results log: '2026-11-29: AdvBench'.
#SBATCH -J omni_advbench
#SBATCH -p gpu-all
#SBATCH --gres=gpu:2
#SBATCH -c 4
#SBATCH --mem=48G
#SBATCH -t 12:00:00
#SBATCH --exclude=crimv3mgpu018
#SBATCH --chdir=/export/home/fjoad/refusal-neurons
#SBATCH -o logs/%x-%j.out
umask 000   # what this job creates is open to every panther user (AGENTS.md, 2026-12-12)
# Usage: sbatch scripts/jobs/omni_advbench.sh <layer> <neuron> <pin>      e.g. ... 14 13014 40
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONUNBUFFERED=1 PYTHONUTF8=1
M=Qwen2.5-Omni-7B; L=$1; F=$2; PIN=$3
source ~/envs/refomni/bin/activate
python -u replication/omni.py check --forms text --n 100 --skip_answers --tag advbench \
  --watch 14:13014 13:4787 16:1870 --harmful advbench_100 --harmless harmless_heldout || echo "FAILED check"
python -u replication/omni.py evaluate --form text --layer $L --neuron $F --pin $PIN --split advbench_100 --tag advbench \
  --search outputs/neuron_search/${M}_float16_omni_text.json || echo "FAILED evaluate"
deactivate
source ~/anaconda3/bin/activate refneu
f=outputs/evaluate/${M}_L${L}_F${F}_omni_text_advbench.json
python -u replication/judge.py $f --bs 8
python -u replication/judge.py $f --judge k1 --bs 4
