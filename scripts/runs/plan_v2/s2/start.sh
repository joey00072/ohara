#!/bin/bash
# Start (or restart: it adopts the live job) the S2 supervisor. Runs on login-1: supervise.py is stdlib-only, light.
set -u
OHARA_AR=/data/users/shubham/ohara-ar; RUN=$OHARA_AR/runs/s2; cd $RUN
pgrep -f "runs/s2/code/scripts/cluster/supervise.py" && { echo "already running"; exit 1; }
test -f $OHARA_AR/data/v2-s2.json || { echo "no data/v2-s2.json"; exit 1; }
test -f $OHARA_AR/runs/stage1/ckpt/step_00029669/.metadata || { echo "no pre_decay checkpoint"; exit 1; }
export HF_HOME=$OHARA_AR/hf XDG_CACHE_HOME=$OHARA_AR/cache
export WANDB_CACHE_DIR=$OHARA_AR/cache/wandb WANDB_CONFIG_DIR=$OHARA_AR/cache/wandb-config WANDB_DIR=$RUN
export WANDB_API_KEY="$(cat $OHARA_AR/secrets/wandb_key)" WANDB_MODE=online WANDB_ENTITY=joey00072 WANDB_INIT_TIMEOUT=600
echo "[$(date -u '+%F %T')] coord: start s2 (plan v2) from stage1 pre_decay step 29669, POOL=${POOL:-default}" >> $RUN/supervise.log
POOL=${POOL:-} setsid nohup bash $RUN/launch_command.sh >> $RUN/supervise.log 2>&1 < /dev/null &
sleep 20; tail -20 $RUN/supervise.log; squeue -u shubham
