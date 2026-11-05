#!/bin/bash
# One GB300 node, 4 GPUs, torchrun (pretraining venv).
#   sbatch -J name scripts/cluster/run_pretrain_1node.sbatch examples/pretrain_hybrid.py --args
#   sbatch --gres=gpu:2 -c 64 ... run_pretrain_1node.sbatch ...   # fewer GPUs (nproc follows gres)
# The script path + args are passed to torchrun; it runs from the cluster repo copy
# (override with OHARA_WORKDIR).
#SBATCH -p main
#SBATCH --exclude=worker-[0-7],worker-12
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:4
#SBATCH --cpus-per-task=128
#SBATCH --mem=0
#SBATCH --time=00:30:00
#SBATCH -J ohara-pt
#SBATCH -o /data/users/shubham/ohara-ar/logs/%x-%j.out
set -euo pipefail
OHARA_AR=/data/users/shubham/ohara-ar
cd "${OHARA_WORKDIR:-$OHARA_AR/ohara}"
. scripts/cluster/env_pretrain.sh
NGPU=$(nvidia-smi -L | wc -l)
echo "[$(date -Is)] job=$SLURM_JOB_ID node=$SLURMD_NODENAME gpus=$NGPU cmd: $*"
export OMP_NUM_THREADS=$(( ${SLURM_CPUS_PER_TASK:-32} / NGPU ))
srun --ntasks=1 "$PRETRAIN_VENV/bin/torchrun" --standalone --nproc-per-node "$NGPU" "$@"
