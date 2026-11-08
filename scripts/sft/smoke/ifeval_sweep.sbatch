#!/bin/bash
# One arm of the IFEval decode sweep (scripts/sft/smoke/ifeval_sweep.py) on one GB300 node (4 GPUs, as
# scripts/eval/posttrain_suite.sbatch):
#   sbatch -w worker-N ifeval_sweep.sbatch <ckpt> <out> <seed> [ifeval_sweep.py decode flags...]
#SBATCH -p main
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:4
#SBATCH --cpus-per-task=128
#SBATCH --mem=0
#SBATCH --time=03:00:00
#SBATCH -J sft-ifeval-sweep
set -euo pipefail
OHARA_AR=/data/users/shubham/ohara-ar
CKPT=$1; OUT=$2; SEED=$3; shift 3
cd ${OHARA_WORKDIR:-$OHARA_AR/runs/sft/evalcode}
. scripts/cluster/env_pretrain.sh
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 OMP_NUM_THREADS=8
export OHARA_EVAL_POSTTRAIN_CACHE=${OHARA_EVAL_POSTTRAIN_CACHE:-$OHARA_AR/eval_cache/posttrain}
NGPU=$(nvidia-smi -L | wc -l)
DEVICES=$(seq -s, -f "cuda:%g" 0 $(( NGPU - 1 )))
echo "[$(date -Is)] job=$SLURM_JOB_ID node=$SLURMD_NODENAME ckpt=$CKPT out=$OUT seed=$SEED decode: $*"
srun --ntasks=1 "$PRETRAIN_VENV/bin/python" scripts/sft/smoke/ifeval_sweep.py "$@" -- --ckpt "$CKPT" \
  --devices "$DEVICES" --out "$OUT" --seed "$SEED" --workers 64 ${ENGINE_ARGS:-}  # ENGINE_ARGS="--engine serve" for DCP dirs that auto-detect as HF
