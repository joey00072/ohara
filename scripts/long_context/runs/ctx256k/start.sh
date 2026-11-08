#!/bin/bash
# Start the ctx256k supervisor (from runs/mid1/start.sh). Needs $RUN/INIT_FROM and data/ctx256k.json (chain.sh writes both).
set -u
OHARA_AR=/data/users/shubham/ohara-ar; RUN=$OHARA_AR/runs/ctx256k; cd $RUN
[ -s $RUN/INIT_FROM ] && [ -s $OHARA_AR/data/ctx256k.json ] || { echo "missing INIT_FROM or data/ctx256k.json"; exit 1; }
export HF_HOME=$OHARA_AR/hf XDG_CACHE_HOME=$OHARA_AR/cache
export WANDB_CACHE_DIR=$OHARA_AR/cache/wandb WANDB_CONFIG_DIR=$OHARA_AR/cache/wandb-config WANDB_DIR=$RUN
export WANDB_API_KEY="$(cat $OHARA_AR/secrets/wandb_key)" WANDB_MODE=online WANDB_ENTITY=joey00072 WANDB_INIT_TIMEOUT=600
echo "[$(date -u '+%F %T')] coord: start ctx256k from $(cat $RUN/INIT_FROM)" >> $RUN/supervise.log
setsid nohup bash $RUN/launch_command.sh >> $RUN/supervise.log 2>&1 < /dev/null &
sleep 20; tail -20 $RUN/supervise.log; squeue -u shubham
