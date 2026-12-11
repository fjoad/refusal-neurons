#!/bin/bash
# Text vs speech (voice 1) search overlap for every model (top-k shared, each pick's rank in the other search,
# each search's top 5 in the other): replication/speech/multi/compare_searches.py -> outputs/speech/multi/search_overlap.json.
# Results log: '2026-11-28: The refusal-neuron protocol across eight speech models'.
# Usage (from the repo root): sbatch scripts/jobs/speech_search_overlap.sh   (MODELS="a b" to choose; reads *_means.pt)
#SBATCH -J speech_overlap
#SBATCH -p gpu-H200
#SBATCH -A h200
#SBATCH -q h200_qos
#SBATCH -c 4
#SBATCH --gres=gpu:1
#SBATCH --mem=64GB
#SBATCH -t 00:30:00
#SBATCH --exclude=crirdchpxd006
#SBATCH -o logs/%x_%j.log
umask 000   # what this job creates is open to every panther user (AGENTS.md, 2026-12-12)
set -euo pipefail
R=${SLURM_SUBMIT_DIR:-$PWD}
source "$HOME/envs/refneu-omni/bin/activate"
cd "$R/replication/speech/multi"
python compare_searches.py ${MODELS:-qwen25omni7b qwen25omni3b phi4mm voxtral gemma3n minicpmo45 kimiaudio qwen3omni}
