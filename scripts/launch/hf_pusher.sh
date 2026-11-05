#!/bin/bash
# Submits scripts/launch/hf_pusher.py as a small CPU-only Slurm job (4 CPUs, 16 GB, no GPU) that
# shares a training node (nodes have 880 GB for Slurm; the trainer takes --mem=860G, so <= 20 GB):
#   RUN_NAME=stage1 NODE=worker-N bash /data/users/shubham/ohara-ar/ohara/scripts/launch/hf_pusher.sh
# Never run it on the login pod: its sshd container has a 4 GiB memory limit, and a model export
# there OOM-killed login-0 (and every supervisor in it) on Nov 4.
# In the job: nice 19 + ionice, CPUS threads, streaming (bounded-memory) HF export, capped xet upload concurrency. Exports go to the node's
# local NVMe; the full state is hard-linked (no copy) from /data. Restart-safe: state in
# $RUN/hf_push/ (state.json, pushes.jsonl, pusher-<job>.log); just resubmit.
# Keeps the newest KEEP (3) full checkpoints on the state repo (+ pinned PIN milestones, default
# pre_decay) and KEEP_MODEL (3) step branches on the model repo; old ones are deleted, history squashed
# and orphaned LFS objects purged (real space reclaim). Writes $RUN/hf_push/IDLE when DONE and pushed.
# Resume elsewhere: scripts/launch/hf_fetch_checkpoint.py (docs/pretrain/hf_wandb.md).
# Knobs: NODE MEM CPUS TIME MODEL_REPO STATE_REPO STATE_EVERY_HOURS(1) KEEP(3) KEEP_MODEL(3) PIN(pre_decay)
#        TRAIN_CODE (code dir to tar; default: the launch command's --workdir) POLL UPLOAD_CONCURRENCY
#        WANDB=0 ONCE=1
set -euo pipefail
OHARA_AR=${OHARA_AR:-/data/users/shubham/ohara-ar}
RUN_NAME=${RUN_NAME:-stage1}
RUN=${RUN:-$OHARA_AR/runs/$RUN_NAME}
CODE=${CODE:-$RUN/code}
[ -d "$CODE" ] || CODE=$OHARA_AR/ohara
SECRETS=${SECRETS:-$OHARA_AR/secrets}
mkdir -p "$RUN/hf_push"
if [ -z "${SLURM_JOB_ID:-}" ]; then  # submit this script as the job
  if squeue -u "$USER" -h -n "$RUN_NAME-hfpush" | grep -q .; then
    echo "pusher job already queued/running: $(squeue -u "$USER" -h -n "$RUN_NAME-hfpush" -o '%i %T %N')" >&2; exit 1
  fi
  NODEARG=(); [ -n "${NODE:-}" ] && NODEARG=(--nodelist="$NODE")
  exec sbatch -J "$RUN_NAME-hfpush" -p main -N 1 -n 1 -c "${CPUS:-4}" --mem="${MEM:-16G}" --time="${TIME:-7-00:00:00}" \
 "${NODEARG[@]}" -o "$RUN/hf_push/pusher-%j.log" \
    --export=ALL,RUN="$RUN",RUN_NAME="$RUN_NAME",CODE="$CODE" "$0"
fi

. "$CODE/scripts/cluster/env_pretrain.sh" > /dev/null
export HF_HOME=$OHARA_AR/hf XDG_CACHE_HOME=$OHARA_AR/cache
export WANDB_DIR=$RUN/hf_push WANDB_CACHE_DIR=$OHARA_AR/cache/wandb WANDB_CONFIG_DIR=$OHARA_AR/cache/wandb-config
export HF_HUB_OFFLINE=0 HF_HUB_DISABLE_PROGRESS_BARS=1 HF_XET_HIGH_PERFORMANCE=0
export HF_XET_CLIENT_AC_MAX_UPLOAD_CONCURRENCY=${UPLOAD_CONCURRENCY:-4} HF_XET_MAX_CONCURRENT_FILE_INGESTION=2
export OMP_NUM_THREADS=${CPUS:-4} MKL_NUM_THREADS=${CPUS:-4} RAYON_NUM_THREADS=${CPUS:-4} CUDA_VISIBLE_DEVICES=""
export WANDB_MODE=online PYTHONPATH=$CODE
HF_TOKEN="$(cat "$SECRETS/hf_token")"; export HF_TOKEN
WANDB_API_KEY="$(cat "$SECRETS/wandb_key")"; export WANDB_API_KEY
mkdir -p "$WANDB_CACHE_DIR" "$WANDB_CONFIG_DIR" "/tmp/ohara-hf-export/$RUN_NAME"

ARGS=(--run-dir "$RUN" --export-dir "/tmp/ohara-hf-export/$RUN_NAME"
      --model-repo "${MODEL_REPO:-joey00072/ohara-d28-a1b-stage1}"
      --state-repo "${STATE_REPO:-joey00072/ohara-d28-a1b-stage1-state}"
      --state-every-hours "${STATE_EVERY_HOURS:-1}" --keep "${KEEP:-3}" --keep-model "${KEEP_MODEL:-3}"
      --pin "${PIN-pre_decay}" --poll "${POLL:-120}" --threads "${CPUS:-4}")
[ -n "${TRAIN_CODE:-}" ] && ARGS+=(--code-dir "$TRAIN_CODE")
[ "${WANDB:-1}" = 1 ] && [ -f "$RUN/wandb_run.json" ] && ARGS+=(--wandb)
[ "${ONCE:-0}" = 1 ] && ARGS+=(--once)
cd "$RUN/hf_push"
exec nice -n 19 ionice -c2 -n7 "$PRETRAIN_VENV/bin/python" "$CODE/scripts/launch/hf_pusher.py" "${ARGS[@]}"
