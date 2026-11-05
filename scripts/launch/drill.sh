#!/bin/bash
# Supervisor drills (docs/pretrain/RUNBOOK.md, "Drills"): a short d28 run through supervise.py on 2 nodes.
#   TAG=a POOL="worker-[10-11]" STEPS=300 CKMIN=1 bash scripts/launch/drill.sh    # then signal it:
#   scancel --batch --signal=USR1 <job>   |   touch $RUN/STOP   |   RESUME=1 to continue a run dir
set -euo pipefail
OHARA_AR=/data/users/shubham/ohara-ar
TAG=${TAG:-a}
RUN=$OHARA_AR/runs/w28-drill-$TAG
[ -n "${RESUME:-}" ] || rm -rf "$RUN"; mkdir -p "$RUN"
CODE=$OHARA_AR/runs/w28-drill-code  # snapshot of the shared tree, made once
if [ ! -d "$CODE" ]; then
  mkdir -p $CODE.tmp && tar c -C $OHARA_AR/ohara --exclude=./results --exclude=__pycache__ . | tar x -C $CODE.tmp && mv $CODE.tmp $CODE
fi
cd "$RUN"
export WANDB_MODE=disabled
setsid nohup python3 $CODE/scripts/cluster/supervise.py --run-dir "$RUN" --workdir "$CODE" --name w28-drill-$TAG \
  --pool "${POOL:-worker-[8-9]}" --nodes 2 --min-nodes ${MIN_NODES:-2} --max-micro-batch 12 --batch-tokens ${BATCH:-786432} \
  --time 00:25:00 --poll 10 --retry-delay 5 --upsize-after 100000 -- \
  examples/pretrain_hybrid.py --preset fsdp_full_fast --set data.source=$OHARA_AR/data/sample.json \
  --set batch.max_steps=${STEPS:-40} --set schedule.warmup_steps=10 \
  --set checkpoint.dir=${CKDIR:-$RUN/ckpt} --set checkpoint.interval_minutes=${CKMIN:-1} --set checkpoint.keep_temporary=1 \
  --set checkpoint.every=0 --set logging.log_every=1 --set logging.wandb_mode=disabled ${EXTRA:-} \
  > "$RUN/supervise.log" 2>&1 < /dev/null &
echo $! > "$RUN/supervise.pid"; echo started $RUN
