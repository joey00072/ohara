#!/bin/bash
# One command on 1 GPU with the pretraining venv (no torchrun).
#   sbatch -J name scripts/cluster/run1gpu_pretrain.sbatch uv run python scripts/cluster/bench_env.py
#SBATCH -p main
#SBATCH --exclude=worker-[0-7],worker-12
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=32
#SBATCH --mem=200G
#SBATCH --time=00:30:00
#SBATCH -J ohara-pt1
#SBATCH -o /data/users/shubham/ohara-ar/logs/%x-%j.out
set -euo pipefail
cd "${OHARA_WORKDIR:-/data/users/shubham/ohara-ar/ohara}"
. scripts/cluster/env_pretrain.sh
echo "[$(date -Is)] job=$SLURM_JOB_ID node=$SLURMD_NODENAME gpu=${CUDA_VISIBLE_DEVICES:-?} cmd: $*"
srun --ntasks=1 "$@"
