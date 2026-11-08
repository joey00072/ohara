#!/bin/bash
# Plan v2 copies-dropped part of a source's mid1-000 (as stack_edu_dedup: prepare_long.py derive
# --min-tokens 1; run as derive_fast.py, the same selection with buffered writes, P23) from the snapshot in
# $OHARA_AR/plan_v2/code, then CLOSED once every shard is published.
#   sbatch -J pv2-dd-arxiv scripts/plan_v2/derive.sbatch arxiv arxiv_dedup 3
# Resumable: finished shards are skipped.
#SBATCH -p main
#SBATCH --gres=gpu:0
#SBATCH --cpus-per-task=8
#SBATCH --mem=16G
#SBATCH --time=12:00:00
#SBATCH -J pv2-derive
#SBATCH -o /data/users/shubham/ohara-ar/plan_v2/logs/%x-%j.log
set -euo pipefail
OHARA_AR=/data/users/shubham/ohara-ar
. $OHARA_AR/ohara/scripts/cluster/env_pretrain.sh
SRC=$1; OUT=$2; WORKERS=${3:-4}
T=$OHARA_AR/data/tokens
SCRATCH=/tmp/ohara-pv2dd-$SLURM_JOB_ID
trap 'rm -rf $SCRATCH' EXIT
mkdir -p $SCRATCH
echo "node $(hostname) derive $SRC -> $OUT workers $WORKERS $(date -u)"
nice -n 19 ionice -c 3 $PRETRAIN_VENV/bin/python -I $OHARA_AR/plan_v2/code/derive_fast.py \
  --root $T --out $OUT --source $SRC --parts mid1-000 --min-tokens 1 --workers $WORKERS --scratch $SCRATCH
n_src=$(ls $T/$SRC/mid1-000/ | grep -c '\.json$')
n_out=$(ls $T/$OUT/part-000/ | grep -c '\.json$')
echo "shards: $SRC/mid1-000 $n_src, $OUT/part-000 $n_out"
if [ "$n_src" = "$n_out" ]; then touch $T/$OUT/part-000/CLOSED; echo "closed $OUT/part-000 $(date -u)"; fi
