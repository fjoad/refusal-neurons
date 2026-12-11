#!/bin/bash
#SBATCH -J open_all
#SBATCH -p cpu-all,gpu-all
#SBATCH -c 1
#SBATCH --mem=2G
#SBATCH -t 04:00:00
#SBATCH --chdir=/export/home/fjoad/refusal-neurons
#SBATCH -o /export/home/fjoad/refusal-neurons/logs/%x-%j.out
# Everything in the shared folder open to every panther user (Faaiz, 2026-12-12: "the whole folder and everything in
# it fully public, not just for Asim but for anyone"). Folders: read, write, enter. Files: read and write; a file keeps
# its execute bit as it is, because git would otherwise show every tracked file as changed. .git is not touched (it
# stays open to the group qcri-qcai-users). A file owned by someone else can only be opened by its owner: counted below.
# Rerun any time: sbatch scripts/jobs/open_all.sh
umask 000
cd /export/home/fjoad/refusal-neurons || exit 1
for d in $(ls -A | grep -v '^\.git$'); do
  chmod -R a+rwX "$d" 2>/dev/null
  echo "$(date +%H:%M) opened $d"
done
chmod a+rwX .
echo "folders still not open to all: $(find . -path ./.git -prune -o -type d ! -perm -0777 -print | wc -l)"
echo "files still not writable by all: $(find . -path ./.git -prune -o -type f ! -perm -0666 -print | wc -l)"
echo "of these, not owned by $(whoami) (their owner has to run this script):"
find . -path ./.git -prune -o ! -user "$(whoami)" ! -perm -0666 -print | head -20
echo DONE
