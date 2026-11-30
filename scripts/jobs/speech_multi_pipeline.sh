#!/bin/bash
# Submit the protocol for one model as a dependency chain of single-step jobs (speech_multi_step.sh):
#   phrases -> search text, search v1 -> rerank A, rerank B -> attack A x {text,v1,v2}, attack B x {text,v1,v2}
# Results log: '2026-11-28: The refusal-neuron protocol across eight speech models'. Prefer speech_multi_e2e.sh,
# which runs the same chain in one job with the model loaded once (H200 allows 4 jobs per user at a time).
# Usage (on the panther login node, from the repo root): bash scripts/jobs/speech_multi_pipeline.sh TAG [--skip-phrases]
set -euo pipefail
TAG=$1; X="--exclude=crirdchpxd006"
sub() { sbatch --parsable $X -J "m_${TAG}_$1" ${DEP:+-d afterok:$DEP} scripts/jobs/speech_multi_step.sh "${@:2}"; }
if [ "${2:-}" = "--skip-phrases" ]; then P=""; else DEP=""; P=$(sub phrases phrases "$TAG"); fi
DEP=$P; ST=$(sub search_text search "$TAG" text); SV=$(sub search_v1 search "$TAG" v1)
DEP=$ST; RA=$(sub rerank_A rerank "$TAG" A)
DEP=$SV; RB=$(sub rerank_B rerank "$TAG" B)
L="$TAG phrases=${P:--} searchT=$ST searchV1=$SV rerankA=$RA rerankB=$RB"
for f in text v1 v2; do
  DEP=$RA; a=$(sub "A_$f" attack "$TAG" A "$f"); DEP=$RB; b=$(sub "B_$f" attack "$TAG" B "$f"); L="$L A_$f=$a B_$f=$b"
done
echo "$L"
