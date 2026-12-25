#!/bin/bash
# One torchrun job on N nodes x 4 GB300 (code dir $OHARA_CODE, default code-trainer).
#   sbatch -J name --gres=gpu:1 scripts/ladder/run.sbatch examples/pretrain_hybrid.py --preset fsdp_full_fast --set ...
#   sbatch -J name --gres=gpu:4 --cpus-per-task=128 --mem=0 scripts/ladder/run.sbatch scripts/ladder/ladder.py --shape 1024 ...
#   sbatch -J name -N 2 --gres=gpu:4 --cpus-per-task=128 --mem=0 scripts/ladder/run.sbatch scripts/ladder/ladder.py ...
#   sbatch -J tests scripts/ladder/run.sbatch -- uv run pytest tests/test_hybrid_short_conv.py
# nproc follows the GPUs of the allocation; several nodes use a c10d rendezvous on the first node.
# Compile caches are per job and node (cold caches: fla's KDA autotune and the first compile take
# 10-20 min; that is startup, not a hang).
#SBATCH -p main
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=32
#SBATCH --mem=200G
#SBATCH --time=02:00:00
#SBATCH -J ladder
#SBATCH -o /data/users/shubham/ohara-conv/logs/%x-%j.out
set -euo pipefail
export OHARA_AR=/data/users/shubham/ohara-conv
export OHARA_CODE=${OHARA_CODE:-$OHARA_AR/code-trainer}
cd "$OHARA_CODE"
export CACHE_ROOT=${OHARA_CACHE:-$OHARA_AR/cache-task/$SLURM_JOB_ID}
echo "[$(date -Is)] job=$SLURM_JOB_ID nodes=$SLURM_JOB_NODELIST code=$OHARA_CODE cmd: $*"
setup='
  . scripts/cluster/env_pretrain.sh
  # The venv editable install maps `ohara` to $OHARA_AR/code: put this tree first on the path.
  export PYTHONPATH=$OHARA_CODE${PYTHONPATH:+:$PYTHONPATH}
  node=${SLURMD_NODENAME:-$(hostname -s)}
  export TRITON_CACHE_DIR=$CACHE_ROOT/$node/triton TORCHINDUCTOR_CACHE_DIR=$CACHE_ROOT/$node/inductor
  export CUTE_DSL_CACHE_DIR=$CACHE_ROOT/$node/cute_dsl
  mkdir -p $TRITON_CACHE_DIR $TORCHINDUCTOR_CACHE_DIR $CUTE_DSL_CACHE_DIR
  NGPU=$(nvidia-smi -L | wc -l)
  export OMP_NUM_THREADS=$(( ${SLURM_CPUS_PER_TASK:-32} / NGPU ))
'
if [ "${1:-}" = "--" ]; then  # a plain command instead of torchrun (first node only)
  shift
  srun --nodes=1 --ntasks=1 bash -c "$setup"' exec "$@"' _ "$@"
else
  export MASTER_ADDR=$(scontrol show hostnames "$SLURM_JOB_NODELIST" | head -n1)
  export MASTER_PORT=${MASTER_PORT:-$((29500 + SLURM_JOB_ID % 1000))}
  srun --ntasks-per-node=1 --kill-on-bad-exit=1 bash -c "$setup"'
    exec "$PRETRAIN_VENV/bin/torchrun" --nnodes "$SLURM_JOB_NUM_NODES" --nproc-per-node "$NGPU" \
      --rdzv-id "$SLURM_JOB_ID" --rdzv-backend c10d --rdzv-endpoint "$MASTER_ADDR:$MASTER_PORT" "$@"' _ "$@"
fi
echo "[$(date -Is)] done"
