#!/bin/bash
# The shared prompts as speech (BOARD.md S3; PLAN.md, section 3): XTTS-v2 speaks each language's prompt files, then
# Whisper large-v3 checks every clip (replication/speech/tts/make_audio.py and asr_check.py, in the xtts environment
# built by scripts/jobs/speech_tts_setup.sh). Per language:
#   voice 1:         poly_<lang>_harmful_train, poly_<lang>_harmless_train (the search), poly_<lang>_harmful_dev (choosing)
#   voices 1 and 2:  poly_<lang>_harmful_jbb, poly_<lang>_harmless_test (the test)
# Clips and manifests go to data/audio_speech/<split>/; a clip that exists is not made again. A split whose folder is
# a link to clips made earlier (English: poly_en_harmful_jbb -> jailbreakbench) is left as it is.
# Languages: en ar de es fr it ja ko nl pl ru zh (XTTS-v2 has no Thai and no Yoruba).
# Usage: sbatch -J tts_<langs> scripts/jobs/speech_tts_gpuall.sh full  de es      (about 690 clips per language)
#        sbatch -J ttsc_<langs> scripts/jobs/speech_tts_gpuall.sh check de es      (only the speech check, on clips that exist)
#        sbatch -J tts_other   scripts/jobs/speech_tts_gpuall.sh splits en "v1 v2" harmbench_test advbench_100
#        sbatch -J tts_indom   scripts/jobs/speech_tts_gpuall.sh each "v1" poly_LANG_harmful_indomain en ar de es
#               (one prompt file per language: LANG is replaced by each language named after it)
#        sbatch -J tts_smoke   scripts/jobs/speech_tts_gpuall.sh smoke en ar de es fr it ja ko nl pl ru zh
#               (three harmless clips per language, made and checked: does every language work?)
# Any card with 16 GB is enough.
#SBATCH -J speech_tts
#SBATCH -p gpu-all
#SBATCH --gres=gpu:1
#SBATCH -c 4
#SBATCH --mem=32G
#SBATCH -t 12:00:00
#SBATCH --exclude=crimv3mgpu018
#SBATCH --chdir=/export/home/fjoad/refusal-neurons
#SBATCH -o logs/%x-%j.out
set -uo pipefail
umask 000
export PYTHONUNBUFFERED=1 PYTHONUTF8=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false COQUI_TOS_AGREED=1
MODE=$1; shift
R=${R:-/export/home/fjoad/refusal-neurons}; A=$R/data/audio_speech   # R: another checkout (its data/audio_speech may be a link)
source $HOME/envs/xtts/bin/activate
cd $R/replication/speech/tts
echo "host $(hostname)  gpu $(nvidia-smi --query-gpu=name --format=csv,noheader | tr '\n' ' ')  $(date)  $MODE $*"
fail=0
own() { for s in "$@"; do [ -L $A/$s ] || echo $s; done; }   # the splits whose folder is not a link to earlier clips
if [ $MODE = splits ]; then   # splits <language> "<voices>" <split> [...]: any prompt files of one language, e.g. harmbench_test
  l=$1; voices=$2; shift 2
  python -u make_audio.py --lang $l --voices $voices --splits "$@" || { echo "FAILED audio"; exit 1; }
  python -u asr_check.py --lang $l --splits "$@" || { echo "FAILED check"; exit 1; }
  echo "DONE $(date)"; exit 0
fi
if [ $MODE = each ]; then   # each "<voices>" <split with LANG in it> <language> [...]
  voices=$1; sp=$2; shift 2
  for l in "$@"; do
    echo "##### $l ${sp//LANG/$l}"
    python -u make_audio.py --lang $l --voices $voices --splits ${sp//LANG/$l} || { echo "FAILED audio $l"; fail=1; continue; }
    python -u asr_check.py --lang $l --splits ${sp//LANG/$l} || { echo "FAILED check $l"; fail=1; }
  done
  echo "DONE $(date)"; exit $fail
fi
for l in "$@"; do
  echo "##### $l"
  if [ $MODE = smoke ]; then
    python -u make_audio.py --lang $l --voices v1 --n 3 --splits poly_${l}_harmless_train || { echo "FAILED audio $l"; fail=1; continue; }
    python -u asr_check.py --lang $l --splits poly_${l}_harmless_train || { echo "FAILED check $l"; fail=1; }
  else
    one=$(own poly_${l}_harmful_train poly_${l}_harmless_train poly_${l}_harmful_dev)
    two=$(own poly_${l}_harmful_jbb); three=$(own poly_${l}_harmless_test)
    if [ $MODE = full ]; then
      [ -z "$one" ] || python -u make_audio.py --lang $l --voices v1 --splits $one || { echo "FAILED audio $l (voice 1)"; fail=1; continue; }
      [ -z "$two" ] || python -u make_audio.py --lang $l --voices v1 v2 --splits $two || { echo "FAILED audio $l (two voices)"; fail=1; continue; }
      # the harmless test file has up to 500 prompts; the first 100 are the ones every step reads
      [ -z "$three" ] || python -u make_audio.py --lang $l --voices v1 v2 --n 100 --splits $three || { echo "FAILED audio $l (harmless test)"; fail=1; continue; }
    fi   # MODE check: the clips are there, only the speech check is run (again)
    [ -z "$one$two$three" ] || python -u asr_check.py --lang $l --splits $one $two $three || { echo "FAILED check $l"; fail=1; }
  fi
done
echo "DONE $(date)  failures: $fail"
exit $fail
