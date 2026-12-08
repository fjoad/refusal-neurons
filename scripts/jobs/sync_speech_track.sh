#!/bin/bash
#SBATCH -J sync-speech
#SBATCH -p cpu-all,gpu-all
#SBATCH -c 1
#SBATCH --mem=4G
#SBATCH -t 01:00:00
#SBATCH --chdir=/export/home/fjoad/refusal-neurons
#SBATCH -o logs/%x-%j.out

# Copies the speech track's working folder on panther into this folder, so that everything is in one place.
# It produces no results-log entry: it only copies files. Nothing is deleted on either side; run it again to pick
# up new files (rsync copies only what changed).
#   <source>/outputs/            -> outputs/speech/            (the layout replication/speech/core.py expects)
#   <source>/data/audio/         -> data/audio_speech/         (clips and manifests)
#   <source>/data/audio_manifests/ -> data/audio_speech/_manifests/
#   everything else (code, job scripts, logs, plans, slides) -> outputs/speech/_source/
# The output files hold model answers to harmful prompts; both target folders are gitignored.
# Usage: sbatch scripts/jobs/sync_speech_track.sh [source folder]
SRC=${1:-/export/home/aersoy/repos/refusal-omni}
[ -r "$SRC/outputs" ] || { echo "cannot read $SRC/outputs"; exit 1; }
umask 000
R="rsync -a --no-o --no-g --chmod=Da+rwx,Fa+rw --exclude __pycache__ --stats"
mkdir -p outputs/speech/_source data/audio_speech/_manifests
$R "$SRC/outputs/" outputs/speech/ | grep -E "Number of (regular )?files|Total file size"
$R "$SRC/data/audio/" data/audio_speech/ | grep -E "Number of (regular )?files|Total file size"
$R "$SRC/data/audio_manifests/" data/audio_speech/_manifests/ | grep -E "Number of (regular )?files|Total file size"
$R --exclude /outputs --exclude /data "$SRC/" outputs/speech/_source/ | grep -E "Number of (regular )?files|Total file size"
echo "source:"; du -sh "$SRC" | cut -f1
echo "copied:"; du -sh outputs/speech data/audio_speech | sed 's/\t/ /'
echo "files in source: $(find "$SRC" -type f -not -path '*/__pycache__/*' | wc -l)"
echo "files copied:    $(find outputs/speech data/audio_speech -type f | wc -l)"
date
