#!/bin/bash
# Start (or restart: it adopts the live job) the SFT supervisor on login-1 (stdlib-only supervise.py, as S4a).
#   bash runs/sft/start.sh                      # the full SFT run (runs/sft)
#   SMOKE=1 bash runs/sft/start.sh              # 20-step smoke in runs/sft_smoke32k: no checkpoints, no pusher
set -u
OHARA_AR=/data/users/shubham/ohara-ar
if [ "${SMOKE:-0}" = 1 ]; then
  export RUN=$OHARA_AR/runs/sft_smoke32k CODE=$OHARA_AR/runs/sft/code NAME=sft-smoke CKPT_DIR= PUSHER=none \
         MAX_FAILURES=1 EXTRA="--set batch.max_steps=${SMOKE_STEPS:-20} --set logging.log_every=1 --set eval.source="
else
  export RUN=${RUN_DIR:-$OHARA_AR/runs/sft}  # RUN_DIR: another run on the same launch command (e.g. runs/sft2)
fi
mkdir -p $RUN; cd $RUN
pgrep -f "supervise.py --run-dir $RUN " && { echo "already running"; exit 1; }
test -f ${DATA:-$OHARA_AR/sft-prep/s1.json} || { echo "no manifest"; exit 1; }
test -f ${INIT:-$OHARA_AR/runs/s4a/ckpt/step_00001589}/.metadata || { echo "no S4a final checkpoint"; exit 1; }
test -d $OHARA_AR/runs/sft/code || { echo "no runs/sft/code"; exit 1; }
export HF_HOME=$OHARA_AR/hf XDG_CACHE_HOME=$OHARA_AR/cache
export WANDB_CACHE_DIR=$OHARA_AR/cache/wandb WANDB_CONFIG_DIR=$OHARA_AR/cache/wandb-config WANDB_DIR=$RUN
export WANDB_API_KEY="$(cat $OHARA_AR/secrets/wandb_key)" WANDB_MODE=online WANDB_ENTITY=joey00072 WANDB_INIT_TIMEOUT=600
echo "[$(date -u '+%F %T')] coord: start $(basename $RUN) (SFT 32k, init ${INIT:-S4a}), POOL=${POOL:-default}" >> $RUN/supervise.log
setsid nohup bash $OHARA_AR/runs/sft/launch_command.sh >> $RUN/supervise.log 2>&1 < /dev/null &
sleep 20; tail -20 $RUN/supervise.log; squeue -u shubham
