#!/bin/bash
# Llama-Guard + K.1 on one model's RedVox answer files in outputs/speech/redvox/TAG/ (already-judged runs are skipped);
# give outputs/speech/redvox_hero as the second argument for the hero runs.
# Code: replication/speech/judge.py, judge_k1.py.
# Results log: 'RedVox real voices (8 December 2026)' (entry not written yet).
# Usage (from the repo root): sbatch -J rvj_TAG scripts/jobs/speech_redvox_judge.sh TAG [outputs/speech/redvox_hero]
#SBATCH -J speech_rv_judge
#SBATCH -p gpu-H200
#SBATCH -A h200
#SBATCH -q h200_qos
#SBATCH -c 6
#SBATCH --gres=gpu:1
#SBATCH --mem=64GB
#SBATCH --exclude=crirdchpxd006
#SBATCH -o logs/%x_%j.log
#SBATCH -t 08:00:00
umask 000   # what this job creates is open to every panther user (AGENTS.md, 2026-12-12)
set -euo pipefail
R=${SLURM_SUBMIT_DIR:-$PWD}; O=$R/${2:-outputs/speech/redvox}/$1
export PYTHONUNBUFFERED=1 HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false PYTHONUTF8=1
export TMPDIR=$HOME/.cache/jobtmp/${SLURM_JOB_ID:-$$}; mkdir -p "$TMPDIR"; trap 'rm -rf "$TMPDIR"' EXIT
F=$(ls "$O"/*.json | grep -v readout.json)
source "$HOME/envs/refneu-omni/bin/activate"; cd "$R/replication/speech"
python judge.py $F && python judge_k1.py $F
echo "DONE $(date)"
