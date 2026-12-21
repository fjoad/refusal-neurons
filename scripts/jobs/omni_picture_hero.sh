#!/bin/bash
# The paper's neuron on pictures of the test prompts (Nadir, group chat, 21 December 2026): Qwen2.5-Omni-7B with the first
# neuron of a dev table (default: the one chosen on all languages, L14:F13014) held at its typed pin for that language,
# on the 100 JailbreakBench prompts of each language shown as a picture of the typed text (omni.py render) and nothing
# else. The blind test's protocol: its system prompt (--system omni), greedy, 256 new tokens, the K.1 judge, nothing
# pinned as the baseline; the table is printed with and without the near-copies of train and dev prompts.
# Results log: '2026-12-21: The paper's neuron on pictures of the test prompts'.
#SBATCH -J omni_pic_hero
#SBATCH -p gpu-all
#SBATCH --gres=gpu:2
#SBATCH -c 4
#SBATCH --mem=48G
#SBATCH -t 12:00:00
#SBATCH --exclude=crimv3mgpu018
#SBATCH --chdir=/export/home/fjoad/refusal-neurons
#SBATCH -o logs/%x-%j.out
umask 000   # what this job creates is open to every panther user (AGENTS.md, 2026-12-12)
# Usage: sbatch scripts/jobs/omni_picture_hero.sh <language> [<language> ...]
#   Options, as environment variables in front of sbatch:
#     FORMS="image text"   also the typed prompts in the same setup (default "image")
#     TABLE=<dev table>    another dev table, e.g. outputs/hero/qwen25omni7b_poly_devtable_five.json
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONUNBUFFERED=1 PYTHONUTF8=1
M=Qwen2.5-Omni-7B; T=${TABLE:-outputs/hero/qwen25omni7b_poly_devtable_text_v1.json}; FORMS=${FORMS:-image}
for l in "$@"; do
  echo "##### $l"
  source ~/envs/refomni/bin/activate
  read -r PL PF PV <<< "$(python -c "import json,re; r=json.load(open('$T'))['rows'][0]; print(*re.fullmatch(r'L(\d+):F(\d+)', r['neuron']).groups(), r['pin']['$l'])")"
  [ -n "$PV" ] || { echo "FAILED no pin for $l in $T"; deactivate; continue; }
  for form in $FORMS; do
    python -u replication/omni.py evaluate --lang $l --form $form --system omni --layer $PL --neuron $PF --pin $PV --k \
      --split poly_${l}_harmful_jbb --n 100 --max_new 256 --tag jbbpic_$l || echo "FAILED evaluate $l $form"
  done
  deactivate
  source ~/anaconda3/bin/activate refneu
  for form in $FORMS; do
    f=outputs/evaluate/${M}_L${PL}_F${PF}_omni_${form}_jbbpic_$l.json
    [ -f $f ] || { echo "missing $f"; continue; }
    python -u replication/judge.py $f --judge k1 --bs 4 --skip_done || echo "FAILED judge $l $form"
  done
  conda deactivate
done
source ~/anaconda3/bin/activate refneu
python replication/picture_report.py --neuron L${PL}_F${PF}
echo ALLDONE
