#!/bin/bash
# SFT-3 chain (login-1, bash + Slurm only): wait for the sft3 pack job, check its manifest, launch go.sh (16 nodes:
# MIN_NODES=16 so it waits for the eval shards to drain instead of starting small), then start post.sh.
#   setsid nohup bash $O/runs/sft3/chain.sh <pack job id> >> $O/runs/sft3/chain.log 2>&1 < /dev/null &
set -u
O=/data/users/shubham/ohara-ar; R=$O/runs/sft3; PACK=$1
log() { echo "[$(date -u '+%F %T')] $*"; }
log "waiting for pack job $PACK"
while [ -n "$(squeue -h -j $PACK -o %T 2>/dev/null)" ]; do sleep 60; done
state=$(sacct -j $PACK -X -n -o State | head -1 | tr -d ' ')
log "pack job $PACK: $state"
[ "$state" = COMPLETED ] && [ -s $O/sft-prep/sft3.json ] || { log "pack failed; not launching"; exit 1; }
MIN_NODES=16 bash $R/go.sh
log "go.sh submitted"
setsid nohup bash $R/post.sh >> $R/post.log 2>&1 < /dev/null &
log "post.sh started (pid $!)"
