#!/bin/bash
# Queue all 4 runs again with another seed, in separate output folders (runs/<run>_s<seed>).
#   SLURM_ACCOUNT=<your account> bash slurm/submit_seed.sh 43 2
SEED=${1:-43}; PIECES=${2:-2}
ACCT=${SLURM_ACCOUNT:?set SLURM_ACCOUNT to your Slurm account}
cd ~/detr_kitti
for RUN in baseline quarter sizeloss both; do
  prev=""
  for ((i=1;i<=PIECES;i++)); do
    dep=""; [ -n "$prev" ] && dep="--dependency=afterany:$prev"
    jid=$(sbatch --parsable --account="$ACCT" -J "${RUN}_s${SEED}" $dep \
          --export="ALL,RUN=$RUN,OUT=runs/${RUN}_s${SEED},EXTRA=--seed $SEED" run_job.sbat)
    echo "${RUN}_s${SEED} piece $i -> job $jid"; prev=$jid
  done
done
