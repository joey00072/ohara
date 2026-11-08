#!/bin/bash
# SFT chaining: ctx256k -> sft_s1 -> sft_s2 -> checkpoint average (opus_sft_recipe.md §3.3-3.4). Run ONCE on the login pod:
#   mkdir -p /data/users/shubham/ohara-ar/runs/sft-chain && cp scripts/sft/chain.sh /data/users/shubham/ohara-ar/runs/sft-chain/
#   setsid nohup bash /data/users/shubham/ohara-ar/runs/sft-chain/chain.sh >> /data/users/shubham/ohara-ar/runs/sft-chain/chain.log 2>&1 < /dev/null &
# Each hop waits until the previous run is finished:
#   - <prev>/DONE exists (written by its supervisor when the trainer reports done),
#   - <prev>/ckpt/milestones.json has a "100pct" milestone of kind "full" whose step dir has trainer.json,
#   - no Slurm job named <prev> is queued or running (its nodes are free),
# and the SFT manifests sft-prep/s1.json + s2.json exist (the data pipeline writes them). Before sft_s1 it writes the
# shared step plan runs/sft-chain/plan.env once (scripts/sft/runs/plan_steps.py from the manifests' token budgets;
# both runs source it, so S1 and S2 sit on one global LR schedule), then <next>/INIT_FROM and runs <next>/start.sh.
# After sft_s2: a CPU Slurm job averages its last 3 checkpoints into runs/sft_s2/avg/last3
# (scripts/sft/average_checkpoints.py), then the chain ends.
# Restart-safe: a hop whose run already started is skipped; plan.env and the averaging job (marker file) are never
# redone. One chain at a time (flock). Stop: kill $(cat runs/sft-chain/chain.pid).
# Dry run: DRY=1 bash chain.sh (logs what it would do, writes runs/sft-chain/plan.env.dry, starts/submits nothing).
set -u
OHARA_AR=${OHARA_AR:-/data/users/shubham/ohara-ar}
RUNS=$OHARA_AR/runs; DATA=$OHARA_AR/data
CHAIN=${CHAIN:-$RUNS/sft-chain}
POLL=${POLL:-120}
DRY=${DRY:-0}
FIRST=${FIRST:-ctx256k}  # the run sft_s1 starts from
# plan_steps.py needs only the stdlib when the manifests carry stage_tokens: system python3 -I (a few MB),
# never the training venv on the login pod.
PY=${PY:-/usr/bin/python3 -I}
S1=${S1_MANIFEST:-$OHARA_AR/sft-prep/s1.json}; S2=${S2_MANIFEST:-$OHARA_AR/sft-prep/s2.json}
# The runs read the same manifests (start.sh / launch_command.sh use S1_MANIFEST / S2_MANIFEST):
export S1_MANIFEST=$S1 S2_MANIFEST=$S2
mkdir -p $CHAIN
exec 9> $CHAIN/chain.lock
flock -n 9 || { echo "another chain.sh holds $CHAIN/chain.lock"; exit 1; }
echo $$ > $CHAIN/chain.pid
log() { echo "[$(date -u '+%F %T')] $*"; }

final_full() {  # run: path of the run's 100pct full milestone (with trainer.json), or nothing. jq only: no
  # Python on the login pod (INCIDENTS S15).
  local path
  path=$(jq -r '.milestones[]? | select(.name == "100pct" and .kind == "full") | .path' \
         "$1/ckpt/milestones.json" 2>/dev/null | tail -1)
  [ -n "$path" ] && [ -f "$path/trainer.json" ] && echo "$path"
  return 0
}

job_alive() { squeue -u shubham -h -n "$1" -o %i 2>/dev/null | grep -q .; }

finished() {  # prev run is DONE, has its final full checkpoint, and its job is gone
  local run=$RUNS/$1
  [ -f $run/DONE ] || return 1
  [ -n "$(final_full $run)" ] || return 1
  if job_alive "$1"; then return 1; fi
  return 0
}

started() {  # the run's supervisor already exists (pid file of a live process, or a live job)
  local run=$RUNS/$1
  if [ -s $run/supervise.pid ] && kill -0 "$(cat $run/supervise.pid)" 2>/dev/null; then return 0; fi
  job_alive "$1"
}

wait_finished() {
  log "waiting for $1 to finish (DONE + 100pct full checkpoint + job gone)"
  while ! finished $1; do sleep $POLL; done
  log "$1 finished: $(final_full $RUNS/$1)"
}

write_plan() {  # runs/sft-chain/plan.env from both manifests, once
  local out=$CHAIN/plan.env
  [ "$DRY" = 1 ] && out=$CHAIN/plan.env.dry
  if [ -s $CHAIN/plan.env ]; then log "plan.env exists: $(head -1 $CHAIN/plan.env)"; return 0; fi
  while [ ! -s $S1 ] || [ ! -s $S2 ]; do log "waiting for the SFT manifests $S1 and $S2"; sleep $POLL; done
  PYTHONPATH=$RUNS/sft_s1/code $PY $RUNS/sft_s1/code/scripts/sft/runs/plan_steps.py --s1 $S1 --s2 $S2 \
      ${PLAN_ARGS:-} > $out.tmp || { log "plan_steps.py failed; stopping"; exit 1; }
  mv $out.tmp $out
  log "plan: $(head -1 $out) -> $out"
}

hop() {  # prev next
  local prev=$1 next=$2
  if started $next; then log "$next already started; skipping hop $prev -> $next"; return 0; fi
  if [ -f $RUNS/$next/DONE ]; then log "$next already DONE; skipping hop $prev -> $next"; return 0; fi
  wait_finished $prev
  [ $next = sft_s1 ] && write_plan
  local ckpt; ckpt=$(final_full $RUNS/$prev)
  if [ "$DRY" = 1 ]; then
    log "DRY: would write $RUNS/$next/INIT_FROM = $ckpt and run $RUNS/$next/start.sh"
  else
    echo $ckpt > $RUNS/$next/INIT_FROM
    log "starting $next"
    bash $RUNS/$next/start.sh
    sleep 300
    started $next || { log "$next did not start; stopping the chain"; exit 1; }
  fi
}

average() {  # CPU Slurm job: uniform average of sft_s2's last 3 checkpoints (never on the login pod)
  local marker=$CHAIN/average.submitted out=$RUNS/sft_s2/avg/last3 code=$RUNS/sft_s2/code
  if [ -s $marker ]; then log "averaging already submitted (job $(cat $marker))"; return 0; fi
  local cmd="cd $code && . scripts/cluster/env_pretrain.sh > /dev/null && PYTHONPATH=$code nice -n 19 ionice -c2 -n7 \$PRETRAIN_VENV/bin/python \
scripts/sft/average_checkpoints.py --ckpt-dir $RUNS/sft_s2/ckpt --last ${AVERAGE_LAST:-3} --out $out --group-gb 1.5"
  if [ "$DRY" = 1 ]; then log "DRY: would sbatch the averaging job: $cmd"; return 0; fi
  mkdir -p $RUNS/sft_s2/avg
  local job
  job=$(sbatch --parsable -J sft-avg -p main -N 1 -n 1 -c 8 --mem=16G --time=6:00:00 \
        -o $RUNS/sft_s2/avg/average-%j.log --wrap "$cmd") || { log "averaging: sbatch failed"; return 1; }
  echo $job > $marker
  log "averaging submitted: job $job -> $out"
}

hop $FIRST sft_s1
hop sft_s1 sft_s2
wait_finished sft_s2
average
log "chain complete: sft_s2 done, averaging submitted"
rm -f $CHAIN/chain.pid
