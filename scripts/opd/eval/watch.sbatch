#!/bin/bash
# OPD interval-eval watcher (scripts/opd/eval/watch.py): one exclusive 4-GPU node, polls <run>/ckpt for weights
# checkpoints, evaluates each (step 0 = the student init first) on the configured vLLM student servers,
# logs W&B + eval_table.md (versioned by suite config),
# prunes evaluated weights checkpoints down to the newest 3. Submit from login-1 with a code snapshot (sync.sh):
#   sbatch -w worker-14 scripts/opd/eval/watch.sbatch <code dir> <run dir> [extra watch.py args]
# Env: BASELINE (HF export of the init, default SFT-2's), SCRATCH (node-local export dir).
# Stop after the current round: touch <run dir>/eval/STOP (then scancel if it is idle).
#SBATCH -p main
#SBATCH -N 1
#SBATCH -w worker-14
#SBATCH --gres=gpu:4
#SBATCH --exclusive
#SBATCH --mem=0
#SBATCH --time=24:00:00
#SBATCH -J opd-evalwatch
#SBATCH -o /data/users/shubham/ohara-ar/opd/logs/%x-%j.out
set -euo pipefail
O=/data/users/shubham/ohara-ar
C=${1:?code dir}; R=${2:?run dir}; shift 2
BASELINE=${BASELINE:-$O/opd/exports/ohara-d28-a1b-sft2}
SCRATCH=${SCRATCH:-/mnt/local-scratch/shubham-opd-eval}
echo "[$(date -u)] job=$SLURM_JOB_ID node=$SLURMD_NODENAME code=$C run=$R baseline=$BASELINE scratch=$SCRATCH"
df -h /mnt/local-scratch /tmp /dev/shm 2>&1 | sed 's/^/  df: /' || true
# /mnt/local-scratch is root-owned on the workers; /tmp is the same node-local NVMe (/dev/md0).
mkdir -p "$SCRATCH" 2>/dev/null || SCRATCH=/tmp/shubham-opd-eval
mkdir -p "$SCRATCH" && df -h "$SCRATCH" | tail -1 | sed 's/^/  scratch: /'
case $(df --output=source "$SCRATCH" | tail -1) in /dev/*) ;; *) echo "scratch $SCRATCH is not a local disk"; exit 1;; esac
nvidia-smi --query-gpu=index,memory.used --format=csv,noheader | sed 's/^/  gpu: /'
# The vLLM servers get the environment from before env_pretrain.sh (watch.py restores these two).
export ORIG_PATH=$PATH ORIG_LD_LIBRARY_PATH=${LD_LIBRARY_PATH:-}
cd "$C"
export PRETRAIN_VENV=${BASE_PRETRAIN_VENV:-$O/venv-pretrain}
. scripts/cluster/env_pretrain.sh
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 OHARA_EVAL_POSTTRAIN_CACHE=$O/eval_cache/posttrain OMP_NUM_THREADS=8
export WANDB_MODE=online WANDB_CACHE_DIR=$O/cache/wandb WANDB_CONFIG_DIR=$O/cache/wandb-config WANDB_INIT_TIMEOUT=600
mkdir -p "$R/eval"
export PYTHONPATH="$C"
exec uv run --no-project --python "$PRETRAIN_VENV/bin/python" python scripts/opd/eval/watch.py --run-dir "$R" --baseline-export "$BASELINE" \
  --scratch "$SCRATCH" --code "$C" "$@"
