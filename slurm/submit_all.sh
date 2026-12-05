#!/bin/bash
# Queue all 4 runs at the same time, each on its own GPU. Set SLURM_ACCOUNT first (or edit the ACCOUNT map to spread runs over several accounts).
# Each run is split into PIECES chained 8-hour jobs; each piece resumes from the previous checkpoint.
# Usage:  bash submit_all.sh 2 "--epochs 8 --lr_drop 6"
#         (first number = 8-hour pieces per run; quoted part = extra train.py options, the SAME for every run)
PIECES=${1:-2}
EXTRA_ARGS=${2:-}
cd ~/detr_kitti

ACCT=${SLURM_ACCOUNT:?set SLURM_ACCOUNT to your Slurm account}
declare -A ACCOUNT=([baseline]=$ACCT [quarter]=$ACCT [sizeloss]=$ACCT [both]=$ACCT)

for RUN in baseline quarter sizeloss both; do
  prev=""
  for ((i = 1; i <= PIECES; i++)); do
    dep=""
    [ -n "$prev" ] && dep="--dependency=afterany:$prev"
    jid=$(sbatch --parsable --account="${ACCOUNT[$RUN]}" -J "$RUN" $dep \
          --export="ALL,RUN=$RUN,EXTRA=$EXTRA_ARGS" run_job.sbat)
    echo "$RUN piece $i -> job $jid on ${ACCOUNT[$RUN]} ${dep}"
    prev=$jid
  done
done
echo
echo "Queued. Check with: squeue -u \$USER   (R = running, PD = waiting)"
