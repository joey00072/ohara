#!/bin/bash
# Run one plan-v2 Python script from the snapshot in $OHARA_AR/plan_v2/code as a CPU side job
# (login-1 runs no Python). HF token exported for scripts that query the Hub.
#   sbatch -J pv2-split scripts/plan_v2/py.sbatch split_dolmino.py --root ... --out ...
#SBATCH -p main
#SBATCH --gres=gpu:0
#SBATCH --cpus-per-task=8
#SBATCH --mem=16G
#SBATCH --time=4:00:00
#SBATCH -J pv2-py
#SBATCH -o /data/users/shubham/ohara-ar/plan_v2/logs/%x-%j.log
set -euo pipefail
OHARA_AR=/data/users/shubham/ohara-ar
. $OHARA_AR/ohara/scripts/cluster/env_pretrain.sh
unset HF_HUB_OFFLINE TRANSFORMERS_OFFLINE HF_DATASETS_OFFLINE
HF_TOKEN="$(cat $OHARA_AR/secrets/hf_token)"; export HF_TOKEN
SCRATCH=/tmp/ohara-pv2py-$SLURM_JOB_ID
export HF_HUB_CACHE=$SCRATCH/hub HF_XET_CACHE=$SCRATCH/xet HF_HUB_DISABLE_PROGRESS_BARS=1
trap 'rm -rf $SCRATCH' EXIT
mkdir -p $SCRATCH
SCRIPT=$1; shift
echo "node $(hostname) $SCRIPT $* $(date -u)"
cd $SCRATCH
nice -n 19 $PRETRAIN_VENV/bin/python -I $OHARA_AR/plan_v2/code/$SCRIPT "$@"
echo "done $(date -u)"
