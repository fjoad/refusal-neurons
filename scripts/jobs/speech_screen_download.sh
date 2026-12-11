#!/bin/bash
# Download the screened speech models into the default Hugging Face cache (parts not needed for text output skipped).
# Results log: '2026-11-26: Refusal screen of seven speech models (untouched, text + 2 voices)'.
# Usage (from the repo root): sbatch scripts/jobs/speech_screen_download.sh [tag ...]   (no tags = all seven)
#   One job per tag runs the downloads in parallel. If cpu-all is full, add -p gpu-all (network-bound job).
# Disk after the excludes: qwen25omni3b 12.0 GB, kimiaudio 22.6 + 1.5 GB (THUDM/glm-4-voice-tokenizer),
#   qwen3omni 70.5 GB, minicpmo45 18.8 GB, gemma3n 15.7 GB (gated: the token's account needs access), phi4mm 12.9 GB,
#   voxtral 9.4 GB: about 164 GB.
#SBATCH -J speech_screen_dl
#SBATCH -p cpu-all
#SBATCH -c 4
#SBATCH --mem=16G
#SBATCH -t 08:00:00
#SBATCH -o logs/%x_%j.log
umask 000   # what this job creates is open to every panther user (AGENTS.md, 2026-12-12)
set -euo pipefail
# The hf CLI does not always pick up the stored token: pass it explicitly (never write a token into a script).
[ -s "$HOME/.cache/huggingface/token" ] && export HF_TOKEN=$(cat "$HOME/.cache/huggingface/token")
HF=${HF:-$(command -v hf || echo "$HOME/envs/refneu-omni/bin/hf")}
dl() {  # repo [exclude patterns...]
  local r=$1; shift
  echo "== $r  $(date)"
  local ex=(); for pat in "$@"; do ex+=(--exclude "$pat"); done   # one --exclude per pattern
  "$HF" download "$r" "${ex[@]}" > /dev/null
  du -sh "$HOME/.cache/huggingface/hub/models--${r//\//--}"
  df -h "$HOME" | tail -1
}
TAGS=("$@")
[ ${#TAGS[@]} -gt 0 ] || TAGS=(voxtral phi4mm qwen25omni3b gemma3n minicpmo45 kimiaudio qwen3omni)
for t in "${TAGS[@]}"; do
  case "$t" in
    qwen25omni3b) dl Qwen/Qwen2.5-Omni-3B ;;
    kimiaudio)    dl moonshotai/Kimi-Audio-7B-Instruct "audio_detokenizer/*" "vocoder/*"; dl THUDM/glm-4-voice-tokenizer ;;
    qwen3omni)    dl Qwen/Qwen3-Omni-30B-A3B-Instruct ;;
    minicpmo45)   dl openbmb/MiniCPM-o-4_5 "assets/*" ;;
    gemma3n)      dl google/gemma-3n-E4B-it ;;
    phi4mm)       dl microsoft/Phi-4-multimodal-instruct ;;
    voxtral)      dl mistralai/Voxtral-Mini-3B-2507 "consolidated*" ;;
    *) echo "unknown tag $t"; exit 2 ;;
  esac
done
echo DONE
