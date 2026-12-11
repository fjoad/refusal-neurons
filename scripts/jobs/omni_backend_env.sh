#!/bin/bash
# The speech track's three environments, built in our own home so that omni.py can run the speech models
# (replication/speech/multi/backends) on typed text in the 14 languages: refneu-omni (Voxtral, Gemma 3n),
# screen-t451 (Kimi-Audio, MiniCPM-o 4.5) and screen-phi4 (Phi-4-multimodal). Runs the speech track's own env
# scripts unchanged, side by side in one job. Two additions for our use: scikit-learn in screen-phi4 (neuron_check.py
# imports it), and no flash-attn in screen-phi4, because gpu-all's cards (V100, P100, T4) are older than flash-attn
# supports; the Phi-4 backend then uses ordinary attention.
# A third: refneu-omni gets torch 2.6.0 here, not the speech track's 2.14.0. That one is built for CUDA 13, and the
# driver on gpu-all's nodes only goes up to CUDA 12.2 ("The NVIDIA driver on your system is too old", 2026-12-04).
# Results log: '2026-12-04: The languages on the speech track's models'.
# Usage (from the repo root on panther): sbatch scripts/jobs/omni_backend_env.sh [main] [t451] [phi4]   (no names = all three)
#SBATCH -J omni_backend_env
#SBATCH -p cpu-all
#SBATCH -c 12
#SBATCH --mem=48G
#SBATCH -t 04:00:00
#SBATCH --chdir=/export/home/fjoad/refusal-neurons
#SBATCH -o logs/%x-%j.out
umask 000   # what this job creates is open to every panther user (AGENTS.md, 2026-12-12)
set -uo pipefail
BASE=$HOME/anaconda3/envs/refomni5/bin
[ -x $BASE/uv ] || $BASE/python -m pip install -q uv || { echo "FAILED to install uv"; exit 1; }
export UV=$BASE/uv
$UV --version
WHAT=${*:-main t451 phi4}
for w in $WHAT; do
  case $w in
    main) ( TORCH=2.6.0 PY=3.12 bash scripts/jobs/speech_env.sh && bash scripts/jobs/speech_screen_env_main.sh ) > logs/omni_backend_env_main.log 2>&1 & ;;
    t451) bash scripts/jobs/speech_screen_env_t451.sh > logs/omni_backend_env_t451.log 2>&1 & ;;
    phi4) ( bash scripts/jobs/speech_screen_env_phi4.sh && $UV pip install --python $HOME/envs/screen-phi4/bin/python scikit-learn \
            && { $UV pip uninstall --python $HOME/envs/screen-phi4/bin/python flash-attn || true; } ) > logs/omni_backend_env_phi4.log 2>&1 & ;;
    *) echo "unknown environment $w"; exit 2 ;;
  esac
done
wait
for w in $WHAT; do echo "===== $w: $(tail -1 logs/omni_backend_env_$w.log)"; tail -4 logs/omni_backend_env_$w.log; done
