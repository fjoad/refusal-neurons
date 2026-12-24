#!/bin/bash
# R24, 24 December. Refusal-label agreement on existing blind-test outputs.
#SBATCH -J r24_agreement
#SBATCH -p gpu-all
#SBATCH --gres=gpu:T4_16GB:2
#SBATCH -c 4
#SBATCH --mem=48G
#SBATCH -t 12:00:00
#SBATCH --chdir=/export/home/fjoad/refusal-neurons
#SBATCH -o logs/%x-%j.out
set -e
umask 000
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
source "$HOME/anaconda3/bin/activate" refneu
python -u replication/paper_checks.py agreement "$@"
