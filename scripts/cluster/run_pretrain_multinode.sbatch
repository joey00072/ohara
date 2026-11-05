#!/bin/bash
# N GB300 nodes x 4 GPUs (one NVL72 domain), one torchrun per node, c10d rendezvous on the
# first node.
#   sbatch -N 2 -J name scripts/cluster/run_pretrain_multinode.sbatch examples/pretrain_hybrid.py --args
#SBATCH -p main
#SBATCH --exclude=worker-[0-7],worker-12
#SBATCH --nodes=2
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:4
#SBATCH --cpus-per-task=128
#SBATCH --mem=0
#SBATCH --time=00:30:00
#SBATCH -J ohara-pt-mn
#SBATCH -o /data/users/shubham/ohara-ar/logs/%x-%j.out
set -euo pipefail
OHARA_AR=/data/users/shubham/ohara-ar
cd "${OHARA_WORKDIR:-$OHARA_AR/ohara}"
. scripts/cluster/env_pretrain.sh
MASTER_ADDR=$(scontrol show hostnames "$SLURM_JOB_NODELIST" | head -n1)
MASTER_PORT=${MASTER_PORT:-$((29500 + SLURM_JOB_ID % 1000))}
GPUS_PER_NODE=${GPUS_PER_NODE:-4}
echo "[$(date -Is)] job=$SLURM_JOB_ID nodes=$SLURM_JOB_NODELIST rdzv=$MASTER_ADDR:$MASTER_PORT cmd: $*"
# Single quotes: SLURMD_NODENAME etc. expand per task (env_pretrain.sh is re-sourced so the
# per-node compile cache dirs are right on every node).
srun --ntasks-per-node=1 --kill-on-bad-exit=1 bash -c '
  . scripts/cluster/env_pretrain.sh
  export OMP_NUM_THREADS=$(( ${SLURM_CPUS_PER_TASK:-32} / '"$GPUS_PER_NODE"' ))
  exec "$PRETRAIN_VENV/bin/torchrun" \
    --nnodes '"$SLURM_JOB_NUM_NODES"' --nproc-per-node '"$GPUS_PER_NODE"' \
    --rdzv-id '"$SLURM_JOB_ID"' --rdzv-backend c10d \
    --rdzv-endpoint '"$MASTER_ADDR:$MASTER_PORT"' "$@"' _ "$@"
