#!/bin/bash
# SFT-2 (coordinator, Nov 8; INCIDENTS S23/S24): short continued SFT from SFT final step 6484 (full state: model +
# optimizer, fresh schedule) on sft-prep/sft2.json (loop-filtered; tool-calling, no-think chat/IF, no-think math/code,
# 40% S1 replay). 1.75B tokens = ~835 steps of 64 x 32k. LR x0.03 (n-gram x0.015), 30-step warmup, linear decay to 0 over
# the last 80%. Router bias update ON. No supervisor pusher (it would overwrite main and rotate the SFT step-* branches):
# scripts/sft/hf_push_branch.py pushes the final to branch sft2-step-N afterwards. Run on login-1:
#   bash /data/users/shubham/ohara-ar/runs/sft2/go.sh
set -u
O=/data/users/shubham/ohara-ar
test -s $O/sft-prep/sft2.json || { echo "no sft-prep/sft2.json"; exit 1; }
mkdir -p $O/runs/sft2
RUN_DIR=$O/runs/sft2 CODE=$O/runs/sft/code DATA=$O/sft-prep/sft2.json INIT=$O/runs/sft/ckpt/step_00006484 \
TOKENS=1.75e9 INIT_SPECIAL=False BIAS_UPDATE=True PUSHER=none NAME=sft2 NODES=16 MIN_NODES=${MIN_NODES:-8} \
EXTRA="--set schedule.lr_scale=0.03 --set schedule.ngram_lr_scale=0.015 --set schedule.warmup_steps=30 --set schedule.decay_fraction=0.8 --set checkpoint.every=0 --set logging.log_every=1" \
  bash $O/runs/sft/start.sh
