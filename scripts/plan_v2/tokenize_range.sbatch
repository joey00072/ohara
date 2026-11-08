#!/bin/bash
# Plan v2 fresh-data tokenization (CPU side job: 8 cores, 16 GB, niced; one per training node, I47).
# Runs the code snapshot in $OHARA_AR/plan_v2/code (tokenize_range.py + prepare.py + sources.py).
#   sbatch -x worker-4,worker-12 scripts/plan_v2/tokenize_range.sbatch --source dclm --part v2-001 \
#       --start 840 --end 2730 --target 26e9 --workers 5
#SBATCH -p main
#SBATCH --gres=gpu:0
#SBATCH --cpus-per-task=8
#SBATCH --mem=16G
#SBATCH --time=24:00:00
#SBATCH -J pv2-tok
#SBATCH -o /data/users/shubham/ohara-ar/plan_v2/logs/%x-%j.log
set -euo pipefail
OHARA_AR=/data/users/shubham/ohara-ar
. $OHARA_AR/ohara/scripts/cluster/env_pretrain.sh
unset HF_HUB_OFFLINE TRANSFORMERS_OFFLINE HF_DATASETS_OFFLINE
HF_TOKEN="$(cat $OHARA_AR/secrets/hf_token)"; export HF_TOKEN
SCRATCH=/tmp/ohara-pv2-$SLURM_JOB_ID
export HF_HUB_CACHE=$SCRATCH/hub HF_XET_CACHE=$SCRATCH/xet HF_HUB_DISABLE_PROGRESS_BARS=1
export RAYON_NUM_THREADS=1 OMP_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false
trap 'rm -rf $SCRATCH' EXIT
mkdir -p $SCRATCH/work
echo "node $(hostname) $* $(date -u)"
exec nice -n 19 ionice -c 3 $PRETRAIN_VENV/bin/python -I $OHARA_AR/plan_v2/code/tokenize_range.py \
  --root $OHARA_AR/data/tokens --scratch $SCRATCH/work "$@"
