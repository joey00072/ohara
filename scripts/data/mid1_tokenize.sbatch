#!/bin/bash
# Mid-training 1 data: val + mid1-000 parts (files taken from the end of each source's list).
#   sbatch --export=ALL,SOURCES=stack_edu -w worker-N scripts/data/mid1_tokenize.sbatch
# One job per source at a time. Resumable: just resubmit.
#SBATCH -p main
#SBATCH --gres=gpu:0
#SBATCH --cpus-per-task=140
#SBATCH --mem=400G
#SBATCH --time=1-00:00:00
#SBATCH -J mid1-data
#SBATCH -o /data/users/shubham/ohara-ar/logs/mid1-data-%j.log
set -euo pipefail
OHARA_AR=/data/users/shubham/ohara-ar
. $OHARA_AR/ohara/scripts/cluster/env_pretrain.sh
unset HF_HUB_OFFLINE TRANSFORMERS_OFFLINE HF_DATASETS_OFFLINE
HF_TOKEN="$(cat $OHARA_AR/secrets/hf_token)"; export HF_TOKEN
SCRATCH=/tmp/ohara-data-$SLURM_JOB_ID
export HF_HUB_CACHE=$SCRATCH/hub HF_XET_CACHE=$SCRATCH/xet HF_HUB_DISABLE_PROGRESS_BARS=1
export RAYON_NUM_THREADS=1 OMP_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false
ROOT=${ROOT:-$OHARA_AR/data/tokens}
mkdir -p $SCRATCH/code && cp $OHARA_AR/ohara/scripts/data/*.py $SCRATCH/code/
trap 'rm -rf $SCRATCH' EXIT
echo "node $(hostname) sources=$SOURCES $(date -u)"
cd $OHARA_AR/ohara
uv run python $SCRATCH/code/prepare.py run --mid1 --root $ROOT --sources "${SOURCES//+/,}" \
    --workers ${WORKERS:-128} --scratch $SCRATCH/work
uv run python $SCRATCH/code/prepare.py status --root $ROOT
