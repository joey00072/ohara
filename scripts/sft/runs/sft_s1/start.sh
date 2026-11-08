#!/bin/bash
# Start the sft_s1 supervisor (from runs/ctx256k/start.sh). Needs $RUN/INIT_FROM, runs/sft-chain/plan.env and
# sft-prep/s1.json (scripts/sft/chain.sh writes the first two). Refresh $RUN/code right before the first start.
set -u
OHARA_AR=/data/users/shubham/ohara-ar; RUN=$OHARA_AR/runs/sft_s1; cd $RUN
pgrep -f "runs/sft_s1/code/scripts/cluster/supervise.py" > /dev/null && { echo "already running"; exit 1; }
# Data manifest: the one this run first started with ($RUN/MANIFEST), else $S1_MANIFEST (exported by chain.sh), else
# sft-prep/s1.json. Recorded so a later plain start.sh restarts on the same data.
[ -s $RUN/MANIFEST ] && S1_MANIFEST=$(cat $RUN/MANIFEST)
: ${S1_MANIFEST:=$OHARA_AR/sft-prep/s1.json}
[ -s $RUN/INIT_FROM ] && [ -s $OHARA_AR/runs/sft-chain/plan.env ] && [ -s $S1_MANIFEST ] \
  || { echo "missing INIT_FROM, runs/sft-chain/plan.env or $S1_MANIFEST"; exit 1; }
export HF_HOME=$OHARA_AR/hf XDG_CACHE_HOME=$OHARA_AR/cache HF_HUB_OFFLINE=1
export WANDB_CACHE_DIR=$OHARA_AR/cache/wandb WANDB_CONFIG_DIR=$OHARA_AR/cache/wandb-config WANDB_DIR=$RUN
export WANDB_API_KEY="$(cat $OHARA_AR/secrets/wandb_key)" WANDB_MODE=online WANDB_ENTITY=joey00072 WANDB_INIT_TIMEOUT=600
echo "[$(date -u '+%F %T')] coord: start sft_s1 from $(cat $RUN/INIT_FROM) data $S1_MANIFEST" >> $RUN/supervise.log
[ -s $RUN/MANIFEST ] || echo $S1_MANIFEST > $RUN/MANIFEST
S1_MANIFEST=$S1_MANIFEST setsid nohup bash $RUN/launch_command.sh >> $RUN/supervise.log 2>&1 < /dev/null &
sleep 20; tail -20 $RUN/supervise.log; squeue -u shubham
