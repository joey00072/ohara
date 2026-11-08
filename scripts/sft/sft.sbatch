#!/bin/bash
# SFT data prep (CPU only): runs scripts/sft/<script>.py from a private, frozen copy of the code
# made at submit time by scripts/sft/submit.sh (so re-syncs of the shared tree never change a
# running job). Side-job limits on training nodes: <= 8 cores, <= 16 GB, niced, idle I/O class.
#   sbatch [--array=0-N%K] scripts/sft/sft.sbatch <code dir> <script> [args...]
# In array jobs "{task}" in the args becomes "$SLURM_ARRAY_TASK_ID/$SLURM_ARRAY_TASK_COUNT".
#SBATCH -p main
#SBATCH --gres=gpu:0
#SBATCH --cpus-per-task=8
#SBATCH --mem=16G
#SBATCH --time=24:00:00
#SBATCH -J sft-prep
#SBATCH -o /data/users/shubham/ohara-ar/sft-prep/logs/%x-%A_%a.log
set -euo pipefail
OHARA_AR=/data/users/shubham/ohara-ar
CODE=$1; SCRIPT=$2; shift 2
. $OHARA_AR/sft-prep/src/scripts/cluster/env_pretrain.sh
unset HF_HUB_OFFLINE TRANSFORMERS_OFFLINE HF_DATASETS_OFFLINE HF_XET_HIGH_PERFORMANCE
HF_TOKEN="$(cat $OHARA_AR/secrets/hf_token)"; export HF_TOKEN
export HF_XET_NUM_CONCURRENT_RANGE_GETS=4 HF_HUB_DISABLE_PROGRESS_BARS=1 RAYON_NUM_THREADS=1 OMP_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false
export HF_HUB_CACHE=/tmp/sft-hf-$SLURM_JOB_ID HF_XET_CACHE=/tmp/sft-xet-$SLURM_JOB_ID
trap 'rm -rf /tmp/sft-hf-$SLURM_JOB_ID /tmp/sft-xet-$SLURM_JOB_ID' EXIT
ARGS=()
for a in "$@"; do
  if [ -n "${SLURM_ARRAY_TASK_ID:-}" ]; then a=${a//\{task\}/$SLURM_ARRAY_TASK_ID/$SLURM_ARRAY_TASK_COUNT}; fi
  ARGS+=("$a")
done
echo "node $(hostname) cpus ${SLURM_CPUS_PER_TASK:-?} $SCRIPT ${ARGS[*]} $(date -u)"
cd $CODE
exec nice -n 19 ionice -c 3 $PRETRAIN_VENV/bin/python -I $CODE/scripts/sft/$SCRIPT.py "${ARGS[@]}"
