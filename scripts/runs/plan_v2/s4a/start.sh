#!/bin/bash
# Start (or restart: it adopts the live job) the S3a supervisor on login-1 (stdlib-only supervise.py, as S2).
set -u
OHARA_AR=/data/users/shubham/ohara-ar; RUN=$OHARA_AR/runs/s4a; cd $RUN
pgrep -f "supervise.py --run-dir $RUN " && { echo "already running"; exit 1; }
test -f $OHARA_AR/data/v2-s4a.json || { echo "no manifest"; exit 1; }
test -f $OHARA_AR/runs/s3b/ckpt/step_00002384/.metadata || { echo "no S3b final checkpoint"; exit 1; }
export HF_HOME=$OHARA_AR/hf XDG_CACHE_HOME=$OHARA_AR/cache
export WANDB_CACHE_DIR=$OHARA_AR/cache/wandb WANDB_CONFIG_DIR=$OHARA_AR/cache/wandb-config WANDB_DIR=$RUN
export WANDB_API_KEY="$(cat $OHARA_AR/secrets/wandb_key)" WANDB_MODE=online WANDB_ENTITY=joey00072 WANDB_INIT_TIMEOUT=600
echo "[$(date -u '+%F %T')] coord: start s3b (plan v2), POOL=${POOL:-default}" >> $RUN/supervise.log
POOL=${POOL:-} setsid nohup bash $RUN/launch_command.sh >> $RUN/supervise.log 2>&1 < /dev/null &
sleep 20; tail -20 $RUN/supervise.log; squeue -u shubham
