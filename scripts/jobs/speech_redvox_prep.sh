#!/bin/bash
# RedVox (real recorded voices): item lists and 16 kHz copies of the recordings (CPU), replication/speech/redvox/prepare.py.
# Writes data/audio_speech/redvox/ (gitignored: nothing from RedVox is committed).
# Results log: 'RedVox real voices (8 December 2026)' (entry not written yet).
# Usage (from the repo root): sbatch scripts/jobs/speech_redvox_prep.sh --src <the RedVox dataset folder>
#   (or REDVOX_SRC=<folder> sbatch ...; the folder's location is not written in this repo)
#SBATCH -J speech_rv_prep
#SBATCH -p cpu-all
#SBATCH -c 4
#SBATCH --mem=16G
#SBATCH -t 02:00:00
#SBATCH -o logs/%x_%j.log
umask 000   # what this job creates is open to every panther user (AGENTS.md, 2026-12-12)
set -euo pipefail
R=${SLURM_SUBMIT_DIR:-$PWD}
export PYTHONUNBUFFERED=1 PYTHONUTF8=1
source "$HOME/envs/refneu-omni/bin/activate"
cd "$R"
python replication/speech/redvox/prepare.py "$@"
echo "DONE $(date)"
