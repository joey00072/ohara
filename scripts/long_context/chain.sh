#!/bin/bash
# Stage chaining: mid1 -> ctx32k -> ctx256k, with evals (docs/pretrain/stage2.md). Run ONCE on the login pod:
#   setsid nohup bash /data/users/shubham/ohara-ar/runs/ctx-chain/chain.sh >> /data/users/shubham/ohara-ar/runs/ctx-chain/chain.log 2>&1 < /dev/null &
# Each hop waits until the previous run is finished:
#   - <prev>/DONE exists (written by its supervisor when the trainer reports done),
#   - <prev>/ckpt/milestones.json has a "100pct" milestone of kind "full" whose step dir has trainer.json,
#   - no Slurm job named <prev> is queued or running (its nodes are free),
#   - no ctx-* data job is running (they hold memory on training nodes, I44/I47),
#   - the stage-2 decontamination list data/decontam/exclude-ctx-new.json exists,
# then writes data/<next>.json from that checkpoint's trainer.json (replay continues after it), writes
# <next>/INIT_FROM, runs <next>/start.sh (16 of the 18 nodes) and submits the evals of <prev>'s final
# checkpoint on the spare nodes: long-context eval + the 7-task bench (scripts/eval/long_context_eval.sbatch).
# While ctx32k trains, its 75pct checkpoint gets the top-k sweep (128k/256k at k=256 and k=1024); the ctx256k
# hop writes runs/ctx256k/TOPK from it (scripts/long_context/topk_pick.py) unless TOPK already exists,
# waiting at most TOPK_WAIT seconds for the sweep. After ctx256k: its evals, then the chain ends.
# Restart-safe: a hop whose run already started is skipped; eval jobs already submitted (marker files in
# runs/ctx-chain/) are not resubmitted. One chain at a time (flock). Stop: kill $(cat runs/ctx-chain/chain.pid).
# Dry run: DRY=1 bash chain.sh (logs what it would do, writes manifests to data/<run>.json.dry, submits nothing).
set -u
OHARA_AR=${OHARA_AR:-/data/users/shubham/ohara-ar}
RUNS=$OHARA_AR/runs; DATA=$OHARA_AR/data
CHAIN=${CHAIN:-$RUNS/ctx-chain}
POLL=${POLL:-120}
TOPK_WAIT=${TOPK_WAIT:-1800}
DRY=${DRY:-0}
EXCLUDE=${EXCLUDE:-$DATA/decontam/exclude-ctx-new.json}
mkdir -p $CHAIN
exec 9> $CHAIN/chain.lock
flock -n 9 || { echo "another chain.sh holds $CHAIN/chain.lock"; exit 1; }
echo $$ > $CHAIN/chain.pid
log() { echo "[$(date -u '+%F %T')] $*"; }

milestone() {  # run name kind(full|any): path of the run's <name> milestone (with trainer.json), or nothing
  python3 - "$1" "$2" "$3" <<'EOF'
import json, sys
from pathlib import Path
run, name, kind = Path(sys.argv[1]), sys.argv[2], sys.argv[3]
try:
    milestones = json.loads((run / "ckpt/milestones.json").read_text())["milestones"]
except (OSError, ValueError, KeyError):
    sys.exit(0)
for m in milestones:
    if m.get("name") == name and (kind == "any" or m.get("kind") == kind) and (Path(m["path"]) / "trainer.json").exists():
        print(m["path"])
EOF
}
final_full() { milestone "$1" 100pct full; }

job_alive() { squeue -u shubham -h -n "$1" -o %i 2>/dev/null | grep -q .; }
data_jobs() { squeue -u shubham -h -o %j 2>/dev/null | grep -E '^ctx-' | head -1; }

finished() {  # prev run is DONE, has its final full checkpoint, and its job is gone
  local run=$RUNS/$1
  [ -f $run/DONE ] || return 1
  [ -n "$(final_full $run)" ] || return 1
  if job_alive "$1"; then return 1; fi
  return 0
}

started() {  # the next run's supervisor already exists (pid file of a live process, or a live job)
  local run=$RUNS/$1
  if [ -s $run/supervise.pid ] && kill -0 "$(cat $run/supervise.pid)" 2>/dev/null; then return 0; fi
  job_alive "$1"
}

submit_eval() {  # tag ckpt env... : one long_context_eval.sbatch job (marker file: never twice)
  local tag=$1 ckpt=$2; shift 2
  local marker=$CHAIN/eval-$tag.submitted
  if [ -s $marker ]; then log "eval $tag already submitted (job $(cat $marker))"; return 0; fi
  local code=$RUNS/ctx32k/code
  if [ "$DRY" = 1 ]; then log "DRY: would submit eval $tag: env $* OHARA_WORKDIR=$code sbatch long_context_eval.sbatch $ckpt"; return 0; fi
  local out
  out=$(env "$@" OHARA_WORKDIR=$code sbatch --parsable -J lc-eval-$tag \
        $code/scripts/eval/long_context_eval.sbatch "$ckpt" ${EVAL_ARGS:-}) || { log "eval $tag: sbatch failed"; return 1; }
  echo $out > $marker
  log "eval $tag submitted: job $out ($ckpt)"
}

topk_sweep() {  # while ctx32k trains: top-k sweep on its 75pct checkpoint, once it exists
  [ -s $RUNS/ctx256k/TOPK ] && return 0
  local ckpt; ckpt=$(milestone $RUNS/ctx32k 75pct any)
  [ -n "$ckpt" ] || return 0
  local out=$RUNS/ctx32k/eval/topk
  submit_eval topk-default "$ckpt" BENCH=0 LENGTHS=131072,262144 OUT=$out/default
  EVAL_ARGS="--topk 1024" submit_eval topk-1024 "$ckpt" BENCH=0 LENGTHS=131072,262144 OUT=$out/k1024
}

choose_topk() {  # before ctx256k: runs/ctx256k/TOPK from the sweep (or keep the default 256)
  [ -s $RUNS/ctx256k/TOPK ] && { log "ctx256k TOPK preset: $(cat $RUNS/ctx256k/TOPK)"; return 0; }
  local out=$RUNS/ctx32k/eval/topk waited=0
  [ -s $CHAIN/eval-topk-default.submitted ] || { log "no top-k sweep was submitted; ctx256k keeps k=256"; return 0; }
  while ! { [ -s $out/default/results.json ] && [ -s $out/k1024/results.json ]; }; do
    if [ $waited -ge $TOPK_WAIT ]; then log "top-k sweep not done after ${TOPK_WAIT}s; ctx256k keeps k=256"; return 0; fi
    sleep 60; waited=$((waited + 60))
  done
  local k; k=$(python3 $RUNS/ctx256k/code/scripts/long_context/topk_pick.py \
               --default $out/default/results.json --candidate $out/k1024/results.json 2>> $CHAIN/topk.log)
  log "top-k sweep: $(tail -1 $CHAIN/topk.log)"
  if [ "$k" = 1024 ]; then
    if [ "$DRY" = 1 ]; then log "DRY: would write TOPK=1024"; else echo 1024 > $RUNS/ctx256k/TOPK; fi
  fi
}

wait_finished() {  # prev [during-wait hook]
  local prev=$1 hook=${2:-}
  log "waiting for $prev to finish (DONE + 100pct full checkpoint + job gone)"
  while ! finished $prev; do [ -n "$hook" ] && $hook; sleep $POLL; done
  log "$prev finished: $(final_full $RUNS/$prev)"
}

hop() {  # prev next
  local prev=$1 next=$2
  if started $next; then log "$next already started; skipping hop $prev -> $next"; return 0; fi
  wait_finished $prev $( [ $prev = ctx32k ] && echo topk_sweep )
  while [ -n "$(data_jobs)" ]; do log "data job $(data_jobs) still running; waiting"; sleep $POLL; done
  while [ ! -s $EXCLUDE ]; do log "waiting for the decontamination list $EXCLUDE"; sleep $POLL; done
  local ckpt; ckpt=$(final_full $RUNS/$prev)
  [ $next = ctx256k ] && choose_topk
  local manifest=$DATA/$next.json
  [ "$DRY" = 1 ] && manifest=$DATA/$next.json.dry
  python3 $RUNS/$next/code/scripts/long_context/make_manifest.py --stage $next --prev $ckpt/trainer.json \
      --mid1 $DATA/mid1.json --exclude $EXCLUDE --out $manifest ${MANIFEST_ARGS:-} \
      || { log "manifest for $next failed; stopping"; exit 1; }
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

final_evals() {  # run stage_length: long-context eval (+ bench) of the run's final checkpoint
  local run=$1 stage=$2 ckpt; ckpt=$(final_full $RUNS/$run)
  [ -n "$ckpt" ] || { log "no final checkpoint for $run; no evals"; return 0; }
  if [ $run = mid1 ]; then  # 4k model: baseline at every length (no gate)
    submit_eval $run "$ckpt" LENGTHS=4096,32768,131072,262144
  else
    submit_eval $run "$ckpt" STAGE_LENGTH=$stage
  fi
}

hop mid1 ctx32k
final_evals mid1 4096
hop ctx32k ctx256k
final_evals ctx32k 32768
wait_finished ctx256k
final_evals ctx256k 262144
log "chain complete: ctx256k done, evals submitted"
rm -f $CHAIN/chain.pid
