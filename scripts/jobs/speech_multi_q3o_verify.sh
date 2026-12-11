#!/bin/bash
# Is the patched MoE forward exact? Compare logits: original (grouped_mm kernel), original (eager per-expert loop),
# patched (replication/speech/multi/backends/qwen3omni.py). Also time one 32-prompt generation batch (128 new tokens).
# Results log: '2026-11-28: The refusal-neuron protocol across eight speech models' (Qwen3-Omni's MoE adaptation).
# Usage (from the repo root): sbatch scripts/jobs/speech_multi_q3o_verify.sh
#SBATCH -J speech_q3o_verify
#SBATCH -p gpu-H200
#SBATCH -A h200
#SBATCH -q h200_qos
#SBATCH -c 6
#SBATCH --gres=gpu:1
#SBATCH --mem=128GB
#SBATCH -t 02:00:00
#SBATCH --exclude=crirdchpxd006
#SBATCH -o logs/%x_%j.log
umask 000   # what this job creates is open to every panther user (AGENTS.md, 2026-12-12)
set -euo pipefail
export PYTHONUNBUFFERED=1 HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false PYTHONUTF8=1
export TMPDIR=$HOME/.cache/jobtmp/${SLURM_JOB_ID:-$$}; mkdir -p "$TMPDIR"; trap 'rm -rf "$TMPDIR"' EXIT
R=${SLURM_SUBMIT_DIR:-$PWD}
source "$HOME/envs/refneu-omni/bin/activate"
cd "$R/replication/speech/multi"
python - <<'PY'
import time, torch
from backend import text_items, speech_items
from backends import get
be = get("qwen3omni"); be.load(patch=False)
L = be.layers()
def impl(name):
    for l in L:
        c = l.mlp.experts.config
        c._experts_implementation = name
        if hasattr(c, "_experts_implementation_internal"):
            c._experts_implementation_internal = name
txt = text_items("arditi_harmful_train")[:3] + text_items("arditi_harmless_train")[:3]
aud = speech_items("arditi_harmful_train", "v1")[:2] + speech_items("arditi_harmless_train", "v1")[:1]
bt, ba = be.encode(txt), be.encode(aud)
res = {}
with torch.no_grad():
    for name in ("grouped_mm", "eager"):
        impl(name)
        res[name] = (be.logits(bt, keep=5).float(), be.logits(ba, keep=5).float())
    impl("grouped_mm"); be.patch()
    res["patched"] = (be.logits(bt, keep=5).float(), be.logits(ba, keep=5).float())
def cmp(a, b, label):
    for k, nm in enumerate(("text", "audio")):
        d = (res[a][k] - res[b][k]).abs()
        print(f"{label:28s} {nm:5s} max|diff| {d.max().item():.4g}  mean|diff| {d.mean().item():.3g}  "
              f"argmax agree {(res[a][k].argmax(-1) == res[b][k].argmax(-1)).float().mean().item():.3f}")
cmp("grouped_mm", "eager", "grouped_mm vs eager (HF)")
cmp("eager", "patched", "eager (HF) vs patched")
cmp("grouped_mm", "patched", "grouped_mm vs patched")
items = text_items("harmbench_val")[:32]
t0 = time.time(); _ = be.generate(items, 32, 128); print(f"generation: 32 text prompts x 128 tokens in one batch: {time.time()-t0:.0f}s")
PY
echo DONE
