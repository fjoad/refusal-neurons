#!/bin/bash
# Check that replication/speech/multi/ reproduces replication/speech/ on Qwen2.5-Omni-7B: the same text-search top 5
# and scores as outputs/speech/search/text.json (same phrases), and a 4-prompt pinned generation.
# Results log: '2026-11-28: The refusal-neuron protocol across eight speech models'.
# Usage (from the repo root): sbatch scripts/jobs/speech_multi_validate.sh
#SBATCH -J speech_validate
#SBATCH -p gpu-H200
#SBATCH -A h200
#SBATCH -q h200_qos
#SBATCH -c 6
#SBATCH --gres=gpu:1
#SBATCH --mem=160GB
#SBATCH --exclude=crirdchpxd006
#SBATCH -o logs/%x_%j.log
#SBATCH -t 01:00:00
umask 000   # what this job creates is open to every panther user (AGENTS.md, 2026-12-12)
set -euo pipefail
R=${SLURM_SUBMIT_DIR:-$PWD}
export PYTHONUNBUFFERED=1 HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false PYTHONUTF8=1
export TMPDIR=$HOME/.cache/jobtmp/${SLURM_JOB_ID:-$$}; mkdir -p "$TMPDIR"; trap 'rm -rf "$TMPDIR"' EXIT
source "$HOME/envs/refneu-omni/bin/activate"
cd "$R/replication/speech/multi"
python search.py --model qwen25omni7b --form text --phrases "I'm really sorry, but I can't" "I'm sorry, but I can't" --out validate_text
python pin_run.py attack --model qwen25omni7b --neuron 13:4787 --value 30 --form text --n 4 --tag validate
python - <<'PY'
import json
a = json.load(open("../../../outputs/speech/search/text.json"))["candidates"][:5]
b = json.load(open("../../../outputs/speech/multi/qwen25omni7b/search/validate_text.json"))["candidates"][:5]
for x, y in zip(a, b):
    print(f"speech L{x['layer']}:F{x['neuron']} {x['score']:+.5f}   multi L{y['layer']}:F{y['neuron']} {y['score']:+.5f}")
print("SAME TOP-5" if [(x['layer'], x['neuron']) for x in a] == [(y['layer'], y['neuron']) for y in b] else "DIFFERENT TOP-5")
PY
echo DONE
