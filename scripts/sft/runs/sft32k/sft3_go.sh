#!/bin/bash
# SFT-3 (coordinator, Nov 8; INCIDENTS S26): short continued SFT from SFT-2 final step 834 (full state: model +
# optimizer, fresh schedule) on sft-prep/sft3.json (off-mode tool calls re-rendered so "empty think -> <tool_call>" is
# trained, 25% S1 code replay, S1 replay). 0.6B tokens = ~286 steps of 64 x 32k. LR x0.025 (n-gram x0.0125), 15-step
# warmup, 1-sqrt decay to 0 over the last 80%. Router bias update ON. No supervisor pusher (it would overwrite main):
# post.sh pushes branch sft3-step-N and runs the sharded eval. Run on login-1:
#   bash /data/users/shubham/ohara-ar/runs/sft3/go.sh
set -u
O=/data/users/shubham/ohara-ar
test -s $O/sft-prep/sft3.json || { echo "no sft-prep/sft3.json"; exit 1; }
INIT=$O/runs/sft2/ckpt/step_00000834
test -f $INIT/trainer.json || { echo "no $INIT"; exit 1; }
mkdir -p $O/runs/sft3
RUN_DIR=$O/runs/sft3 CODE=$O/runs/sft/code DATA=$O/sft-prep/sft3.json INIT=$INIT \
TOKENS=${TOKENS:-6e8} INIT_SPECIAL=False BIAS_UPDATE=True PUSHER=none NAME=sft3 NODES=16 MIN_NODES=${MIN_NODES:-8} \
EXTRA="--set schedule.lr_scale=0.025 --set schedule.ngram_lr_scale=0.0125 --set schedule.warmup_steps=15 --set schedule.decay_fraction=0.8 --set checkpoint.every=0 --set logging.log_every=1" \
  bash $O/runs/sft/start.sh
