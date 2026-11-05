#!/bin/bash
# Production launcher (submitted by scripts/cluster/supervise.py; docs/pretrain/goodput.md).
# Like run_pretrain_multinode.sbatch, plus:
#  - USR1 240 s before the time limit goes to this shell, which forwards it to the trainers
#    (pkill per node); SIGTERM on preemption/scancel reaches them with the job teardown.
#    torchrun ignores both so it cannot SIGKILL the trainers 30 s into their final save.
#    Trainers agree, save synchronously, exit 143. KillWait is 180 s.
#  - hang watchdog (ohara.pretrain.resilience watch) and GPU-health sidecar per node;
#  - compile caches on node-local NVMe, seeded from and copied back to <run>/compile_cache;
#  - goodput events in <run>/goodput/batch-<job>.jsonl; `srun --label` so the supervisor can
#    attribute GPU errors in this log to nodes.
#   OHARA_RUN_DIR=<run> sbatch -N 18 scripts/cluster/run_pretrain_resilient.sbatch examples/pretrain_hybrid.py --args
#SBATCH -p main
#SBATCH --nodes=18
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:4
#SBATCH --cpus-per-task=120
# Memory per GPU (215G = 860G/node, leaving room for the 16G CPU-only HF pusher). Not --mem: the
# cluster's DefMemPerGPU=225280 (220G) still sizes --mem jobs at 880G/node when placing them, so
# they cannot share a node (I29). No --exclude here: node choice belongs to the supervisor (I25).
#SBATCH --mem-per-gpu=215G
#SBATCH --time=48:00:00
#SBATCH --signal=B:USR1@240
#SBATCH --no-requeue
#SBATCH -J ohara-run
#SBATCH -o /data/users/shubham/ohara-ar/logs/%x-%j.out
set -uo pipefail
OHARA_AR=/data/users/shubham/ohara-ar
cd "${OHARA_WORKDIR:-$OHARA_AR/ohara}"
. scripts/cluster/env_pretrain.sh
RUN=${OHARA_RUN_DIR:?set OHARA_RUN_DIR to the run directory (logging.out_dir)}
export OHARA_RUN_DIR=$RUN
mkdir -p "$RUN/goodput" "$RUN/gpu_health" "$RUN/compile_cache"
MASTER_ADDR=$(scontrol show hostnames "$SLURM_JOB_NODELIST" | head -n1)
MASTER_PORT=${MASTER_PORT:-$((29500 + SLURM_JOB_ID % 1000))}
GPUS_PER_NODE=${GPUS_PER_NODE:-4}
PY=$PRETRAIN_VENV/bin/python
event() {  # event <name> [json fields]
  printf '{"event": "%s", "time": %s, "job": "%s"%s}\n' "$1" "$(date +%s.%N)" "$SLURM_JOB_ID" "${2:+, $2}" \
    >> "$RUN/goodput/batch-$SLURM_JOB_ID.jsonl"
}
event job_start "\"nodes\": \"$SLURM_JOB_NODELIST\", \"num_nodes\": $SLURM_JOB_NUM_NODES"
echo "[$(date -Is)] job=$SLURM_JOB_ID nodes=$SLURM_JOB_NODELIST run=$RUN cmd: $*"
# The batch shell must outlive the trainers' final save: note the signal and keep waiting.
# USR1 (time limit via B:, supervisor upsize via scancel --batch) is forwarded to the trainers
# as SIGTERM (pkill per node). In the W28 drills a USR1 sent to a d28 trainer was lost (the
# Python handler is installed but never ran) while SIGTERM always arrived. TERM on
# scancel/preemption also comes with job teardown, which signals every process of every step.
forward() {
  event signal "\"signal\": \"$1\""
  srun --overlap --ntasks-per-node=1 -N "$SLURM_JOB_NUM_NODES" --kill-on-bad-exit=0 \
    pkill -TERM -u "$USER" -f -- "python[0-9.]* (-u )?$TRAIN_SCRIPT" > /dev/null 2>&1 &
}
TRAIN_SCRIPT=$1  # matches only the trainers (torchrun's own command line has torchrun before it)
trap 'forward TERM' TERM
trap 'forward USR1' USR1

srun --overlap --ntasks-per-node=1 --kill-on-bad-exit=0 bash -c 'trap "" USR1 TERM; exec "$@"' _ \
  "$PY" scripts/monitor/gpu_health.py --out "$RUN/gpu_health" --interval 30 > /dev/null 2>&1 &
HEALTH=$!

srun --label --ntasks-per-node=1 --kill-on-bad-exit=1 bash -c '
  . scripts/cluster/env_pretrain.sh
  export OMP_NUM_THREADS=$(( ${SLURM_CPUS_PER_TASK:-32} / '"$GPUS_PER_NODE"' ))
  # Compile caches on NVMe: seed from the run cache (no-clobber), copy new entries back at the end.
  LOCAL=/tmp/ohara-compile-cache
  mkdir -p $LOCAL && cp -a -n "$OHARA_RUN_DIR/compile_cache/." $LOCAL/ 2>/dev/null
  export TRITON_CACHE_DIR=$LOCAL/triton TORCHINDUCTOR_CACHE_DIR=$LOCAL/inductor CUTE_DSL_CACHE_DIR=$LOCAL/cute_dsl
  # Only the trainers handle TERM/USR1 (they install their own handlers).
  trap "" TERM USR1
  export TORCHELASTIC_SIGNALS_TO_HANDLE=SIGINT,SIGHUP,SIGQUIT
  "$PRETRAIN_VENV/bin/torchrun" \
    --nnodes '"$SLURM_JOB_NUM_NODES"' --nproc-per-node '"$GPUS_PER_NODE"' \
    --rdzv-id '"$SLURM_JOB_ID"' --rdzv-backend c10d \
    --rdzv-endpoint '"$MASTER_ADDR:$MASTER_PORT"' "$@"
  rc=$?
  [ "$SLURM_NODEID" = 0 ] && cp -a -n $LOCAL/. "$OHARA_RUN_DIR/compile_cache/" 2>/dev/null
  exit $rc' _ "$@" &
TRAIN=$!

"$PY" -m ohara.pretrain.resilience watch --run-dir "$RUN" --job "$SLURM_JOB_ID" \
  --min-s "${HANG_MIN_S:-300}" --factor "${HANG_FACTOR:-20}" --startup-s "${HANG_STARTUP_S:-2700}" &
WATCH=$!

while :; do
  wait $TRAIN; rc=$?
  kill -0 $TRAIN 2>/dev/null || break  # a trap interrupted wait: keep waiting
done
kill $WATCH $HEALTH 2>/dev/null
event job_end "\"exit_code\": $rc"
echo "[$(date -Is)] job=$SLURM_JOB_ID exit=$rc"
exit $rc
