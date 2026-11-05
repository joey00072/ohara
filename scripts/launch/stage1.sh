#!/bin/bash
# Stage-1 launch (docs/pretrain/RUNBOOK.md). Runs on the cluster login node as shubham:
#   kubectl exec -n slurm login-0 -c sshd -- su - shubham -c \
#     "bash /data/users/shubham/ohara-ar/ohara/scripts/launch/stage1.sh"
# 1. freezes the code: copies $SRC to $RUN/code once (read-only), so later syncs cannot change
#    the running job; every resubmit uses that copy (SNAPSHOT=new replaces it on purpose);
# 2. preflight (scripts/launch/preflight.py): config, plans for every fallback node count,
#    manifest decay start == LR decay start, z-loss / FP8-head support, /data space;
# 3. starts scripts/cluster/supervise.py detached (setsid): it submits
#    run_pretrain_resilient.sbatch (GPU-health sidecar per node, hang watchdog, USR1/TERM ->
#    save -> exit 143), resubmits with resume=auto, excludes bad nodes, falls back to fewer nodes.
# W&B: online from trainer rank 0 to the PUBLIC project joey00072/ohara-pretrain, group stage1-d28,
# one run for the whole run dir (id fixed in $RUN/wandb_run.json, resume="allow"); the key is
# read from $OHARA_AR/secrets/wandb_key into the environment here, never put on a command line.
# HF pushes run separately: scripts/launch/hf_pusher.sh (docs/pretrain/hf_wandb.md).
# Knobs (env): RUN_NAME BATCH NODES MIN_NODES POOL MANIFEST TOTAL_TOKENS FP8_HEAD Z_LOSS
#   CKPT_MINUTES KEEP_TEMP SRC SNAPSHOT=new DRY_RUN=1 WARN_ONLY=1 EXTRA="--set a=b ..."
#   WANDB_ENTITY WANDB_PROJECT WANDB_GROUP WANDB=0 (offline, no key)
set -euo pipefail
OHARA_AR=${OHARA_AR:-/data/users/shubham/ohara-ar}
RUN_NAME=${RUN_NAME:-stage1}
RUN=${RUN:-$OHARA_AR/runs/$RUN_NAME}
SRC=${SRC:-$OHARA_AR/ohara}
MANIFEST=${MANIFEST:-$OHARA_AR/data/stage1.json}
# 1728 x 4096: splits over 36 GPUs (mb 12 x 4), 32 (mb 9 x 6) and 24 (mb 12 x 6), so losing a
# node keeps the schedule. 8,847,360 (mb 12 x 5) has no 8-node fallback.
BATCH=${BATCH:-7077888}
NODES=${NODES:-9}
MIN_NODES=${MIN_NODES:-8}
POOL=${POOL:-worker-[8-11,13-17]}
TOTAL_TOKENS=${TOTAL_TOKENS:-3e11}
FP8_HEAD=${FP8_HEAD:-1}          # FP8 LM head until the decay, BF16 after (docs/pretrain/fp8_head.md)
Z_LOSS=${Z_LOSS:-1e-4}
CKPT_MINUTES=${CKPT_MINUTES:-15}  # temporary full state on /data (newest KEEP_TEMP kept)
KEEP_TEMP=${KEEP_TEMP:-1}
TIME_LIMIT=${TIME_LIMIT:-48:00:00}
CODE=$RUN/code
PY=$OHARA_AR/venv-pretrain/bin/python
WANDB_ENTITY=${WANDB_ENTITY:-joey00072}
WANDB_PROJECT=${WANDB_PROJECT:-ohara-pretrain}
WANDB_GROUP=${WANDB_GROUP:-stage1-d28}
# Caches and W&B state off the full home quota.
export HF_HOME=$OHARA_AR/hf XDG_CACHE_HOME=$OHARA_AR/cache
export WANDB_CACHE_DIR=$OHARA_AR/cache/wandb WANDB_CONFIG_DIR=$OHARA_AR/cache/wandb-config WANDB_DIR=$RUN
mkdir -p "$WANDB_CACHE_DIR" "$WANDB_CONFIG_DIR"

mkdir -p "$RUN"
if [ -f "$RUN/supervise.pid" ] && kill -0 "$(cat "$RUN/supervise.pid")" 2>/dev/null; then
  echo "supervisor already running (pid $(cat "$RUN/supervise.pid")); see $RUN/supervise.log" >&2
  exit 1
fi

# -- 1. frozen code snapshot ---------------------------------------------------------------
if [ "${SNAPSHOT:-}" = new ] && [ -d "$CODE" ]; then
  old=$RUN/code-$(date -u +%Y%m%dT%H%M%S)
  chmod -R u+w "$CODE" && mv "$CODE" "$old" && echo "previous snapshot moved to $old"
fi
if [ ! -d "$CODE" ]; then
  mkdir -p "$CODE.tmp"
  tar c -C "$SRC" --exclude=./results --exclude=./wandb --exclude=./.git --exclude=./.claude --exclude=./.pytest_cache --exclude=./.ruff_cache --exclude=__pycache__ \
    --exclude='*.pyc' --exclude=./.venv --exclude=./ref --exclude=./data . | tar x -C "$CODE.tmp"
  hash=$(cd "$CODE.tmp" && find ohara examples scripts -type f -name '*.py' -o -name '*.sh' -o -name '*.sbatch' \
         | sort | xargs sha1sum | sha1sum | cut -c1-12)
  printf '{"source": "%s", "time": "%s", "tree_sha1": "%s"}\n' "$SRC" "$(date -u -Is)" "$hash" > "$CODE.tmp/SNAPSHOT.json"
  mv "$CODE.tmp" "$CODE"
  chmod -R a-w "$CODE"
fi
echo "code: $CODE $(cat "$CODE/SNAPSHOT.json")"

# -- W&B identity (fixed once per run dir), public project, extra config ---------------------
if [ "${WANDB:-1}" = 1 ]; then
  WANDB_API_KEY="$(cat "$OHARA_AR/secrets/wandb_key")"; export WANDB_API_KEY
  eval "$("$PY" "$CODE/scripts/launch/wandb_setup.py" --run-dir "$RUN" --entity "$WANDB_ENTITY" \
    --project "$WANDB_PROJECT" --group "$WANDB_GROUP" --manifest "$MANIFEST" --code "$CODE" | grep '^WANDB_')"
  # (WANDB_CONFIG_PATHS fails validation in wandb 0.31: the HF pusher's ops run copies
  # $RUN/wandb_config.yaml into this run's config through the API instead.)
  export WANDB_ENTITY WANDB_INIT_TIMEOUT=600
  export WANDB_NOTES="stage-1 d28 final_v2, $TOTAL_TOKENS tokens at 4k; code $(python3 -c "import json;print(json.load(open('$CODE/SNAPSHOT.json'))['tree_sha1'])"), manifest $(sha1sum "$MANIFEST" | cut -c1-12); weights huggingface.co/joey00072/ohara-d28-a1b-stage1"
  WANDB_ARGS=(--set logging.run_name="$WANDB_RUN_NAME" --set logging.wandb_mode=online)
  # The trainer uses run_name as W&B id, name and group until logging.wandb_group exists (W15).
  grep -q 'wandb_group' "$CODE/ohara/pretrain/config.py" && WANDB_ARGS+=(--set logging.wandb_group="$WANDB_GROUP")
  echo "W&B: $WANDB_URL (group $WANDB_GROUP)"
else
  WANDB_ARGS=(--set logging.run_name="$RUN_NAME" --set logging.wandb_mode=offline)
fi

# -- 2. the training command ----------------------------------------------------------------
TRAIN=(
  examples/pretrain_hybrid.py --preset fsdp_full_fast
  --set data.source="$MANIFEST"
  --set batch.total_tokens="$TOTAL_TOKENS" --set batch.seq_len=4096
  # W7 recipe (hparams.md; also the trainer defaults, repeated so the run config records them)
  --set optim.matrix_lr=3e-3 --set optim.weight_decay=0.1 --set optim.muon_update_scale=moonlight
  --set optim.adam_matrix_lr=0.004 --set optim.adam_matrix_weight_decay=0.025
  --set optim.unembedding_lr=0.008 --set optim.embedding_lr=0.3 --set optim.ngram_weight_decay=0.0
  --set optim.grad_clip=0.5 --set optim.momentum_start=0.85 --set optim.momentum=0.95
  --set optim.momentum_warmup_steps=300
  --set schedule.warmup_steps=1000 --set schedule.decay_fraction=0.3 --set schedule.decay_shape=1-sqrt
  # Checkpoint tiers: temporary full state every CKPT_MINUTES; full permanent at pre_decay (210B)
  # and the end; bf16 weights every 10% (0.7 is the decay step itself, which is pre_decay).
  --set checkpoint.dir="$RUN/ckpt" --set checkpoint.interval_minutes="$CKPT_MINUTES"
  --set checkpoint.keep_temporary="$KEEP_TEMP" --set checkpoint.every=0 --set checkpoint.keep_last=1
  --set "checkpoint.milestones=(0.1,0.2,0.3,0.4,0.5,0.6,0.8,0.9,1.0)"
  --set "checkpoint.full_milestones=('pre_decay','100pct')" --set checkpoint.weights_dtype=bf16
  --set logging.wandb_project="$WANDB_PROJECT" "${WANDB_ARGS[@]}" --set logging.log_every=10
)
[ -n "$Z_LOSS" ] && [ "$Z_LOSS" != 0 ] && TRAIN+=(--set model.overrides.z_loss="$Z_LOSS")
[ "$FP8_HEAD" = 1 ] && TRAIN+=(--set runtime.precision=fp8_head)
# shellcheck disable=SC2206
[ -n "${EXTRA:-}" ] && TRAIN+=($EXTRA)

# -- 3. preflight ---------------------------------------------------------------------------
preflight() {
  (cd "$CODE" && . scripts/cluster/env_pretrain.sh >/dev/null && PYTHONPATH=$CODE "$PY" scripts/launch/preflight.py \
    --run-dir "$RUN" --nodes "$NODES" --min-nodes "$MIN_NODES" --max-micro-batch 12 "$@" \
    -- "${TRAIN[@]}" --set batch.batch_tokens="$BATCH" --set batch.micro_batch=12)
}
preflight --plan-only > /dev/null
plan() { python3 -c "import json,sys; print(json.load(open('$RUN/plan.json')).get(sys.argv[1]))" "$1"; }
if [ "$FP8_HEAD" = 1 ] && [ "$(plan trainer_switches_head)" != True ]; then
  # No in-loop switch: run the stable phase to the decay step (a full 'pre_decay' checkpoint),
  # then relaunch with FP8_HEAD=0 for the decay (RUNBOOK "FP8 head -> BF16").
  TRAIN+=(--set batch.max_steps="$(plan decay_step)")
  echo "FP8 head: this launch stops at the decay step $(plan decay_step); relaunch then with FP8_HEAD=0"
fi
preflight ${WARN_ONLY:+--warn-only} | tee "$RUN/preflight.txt"
[ "${PIPESTATUS[0]}" = 0 ] || { echo "preflight failed (WARN_ONLY=1 launches anyway)" >&2; exit 1; }

# -- 4. supervisor ---------------------------------------------------------------------------
SUP=(python3 "$CODE/scripts/cluster/supervise.py" --run-dir "$RUN" --workdir "$CODE" --name "$RUN_NAME"
     --pool "$POOL" --nodes "$NODES" --min-nodes "$MIN_NODES" --max-micro-batch 12
     --batch-tokens "$BATCH" --time "$TIME_LIMIT" --upsize-after 1800)
printf '%q ' "${SUP[@]}" -- "${TRAIN[@]}" > "$RUN/launch_command.sh"; echo >> "$RUN/launch_command.sh"
if [ "${DRY_RUN:-0}" = 1 ]; then
  "${SUP[@]}" --dry-run -- "${TRAIN[@]}" 2>&1 | tail -n 1
  exit 0
fi
if [ "${WANDB:-1}" = 1 ]; then export WANDB_MODE=online; else export WANDB_MODE=offline; fi
cd "$RUN"
setsid nohup "${SUP[@]}" -- "${TRAIN[@]}" >> "$RUN/supervise.log" 2>&1 < /dev/null &
echo $! > "$RUN/supervise.pid"
echo "supervisor pid $(cat "$RUN/supervise.pid"); log $RUN/supervise.log; run dir $RUN"
