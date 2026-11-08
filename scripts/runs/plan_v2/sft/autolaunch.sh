#!/bin/bash
# Fire the 32k SFT as soon as its base is ready (coordinator 06:05 UTC Nov 8). Runs ONCE on login-1, bash + jq + grep +
# awk + Slurm only (no Python on the login pod, INCIDENTS S15):
#   setsid nohup bash $O/runs/sft/autolaunch.sh >> $O/runs/sft/autolaunch.log 2>&1 < /dev/null &
# Steps:
#   1. wait for $O/runs/sft/GO: one line, the base to start from: "s5b" (S5b's final full checkpoint, default plan),
#      "s4a" (S4a final, if S5 fails), or an explicit checkpoint directory. The coordinator / Plan v2 thread writes
#      it once the long-context gate on S5b passes (or says use S4a).
#   2. for "s5b": wait until runs/s5b/DONE exists and its ckpt/milestones.json "100pct" full checkpoint has
#      trainer.json + .metadata.
#   3. code: if runs/s5b/code exists, rebuild runs/sft/code from it (+ the SFT thread's ohara/serve.py,
#      ohara/models/hybrid/decode.py and scripts/sft); else keep runs/sft/code (= runs/s3b/code + the same overlay).
#   4. architecture/plan check (CPU sbatch, CHECK=1): the built model config must equal the base's config.json except
#      document_mask (P26). Fail -> FAIL file, stop.
#   5. (no separate smoke, coordinator 07:00) full run on 16 nodes with the router bias FROZEN and a step-30 gate:
#      loss steps 1-30 finite <= 2, median moe_max_load steps 11-30 <= LOAD_MAX (3.0); fail -> stop, relaunch once with
#      the bias update ON; fail again -> FAIL.
#   6. start the full SFT supervisor (runs/sft/start.sh) on 16 nodes (min 16) with INIT=<base> and the chosen BIAS_UPDATE.
#   7. post-run, in parallel as soon as runs/sft/DONE + the 100pct full checkpoint exist: the post-training eval suite
#      (chat, lite; evals/code, one free GPU node) and the CPU average of the last 3 weights checkpoints
#      (runs/sft/avg/last3). The final weights' HF push is the supervisor's pusher (100pct milestone), independent.
# Status: runs/sft/autolaunch.state (last step), FAIL (reason) or LAUNCHED (init, bias mode, time).
# Dry run: DRY=1 (logs, never submits). Restart-safe: exits if LAUNCHED exists; one copy at a time (flock).
set -u
O=${OHARA_AR:-/data/users/shubham/ohara-ar}
R=$O/runs/sft
SMOKE_DIR=$O/runs/sft_smoke32k
POLL=${POLL:-60}
LOAD_MAX=${LOAD_MAX:-3.0}
SMOKE_STEPS=${SMOKE_STEPS:-20}  # coordinator 06:40: 20 steps, bias decision on the median of steps 11-20
DRY=${DRY:-0}
exec 9> $R/autolaunch.lock
flock -n 9 || { echo "another autolaunch holds $R/autolaunch.lock"; exit 1; }
log() { echo "[$(date -u '+%F %T')] $*"; }
state() { echo "$*" > $R/autolaunch.state; log "STATE: $*"; }
fail() { echo "[$(date -u '+%F %T')] $*" > $R/FAIL; log "FAIL: $*"; exit 1; }
[ -f $R/LAUNCHED ] && { log "already launched: $(cat $R/LAUNCHED)"; exit 0; }
rm -f $R/FAIL

final_full() {  # run dir -> its 100pct full checkpoint (complete), or nothing
  local path
  path=$(jq -r '.milestones[]? | select(.name == "100pct" and .kind == "full") | .path' \
         "$1/ckpt/milestones.json" 2>/dev/null | tail -1)
  [ -n "$path" ] && [ -f "$path/trainer.json" ] && [ -f "$path/.metadata" ] && echo "$path"
  return 0
}

# 1. GO
state "waiting for $R/GO"
while [ ! -s $R/GO ]; do sleep $POLL; done
choice=$(head -1 $R/GO | tr -d '[:space:]')
log "GO: $choice"

# 2. base checkpoint
case "$choice" in
  s5b)
    state "waiting for S5b DONE + final full checkpoint"
    while :; do
      init=$(final_full $O/runs/s5b)
      [ -f $O/runs/s5b/DONE ] && [ -n "$init" ] && break
      sleep $POLL
    done ;;
  s4a) init=$O/runs/s4a/ckpt/step_00001589 ;;
  /*)  init=$choice ;;
  *)   fail "GO must be s5b, s4a or a checkpoint path, got '$choice'" ;;
esac
[ -f $init/.metadata ] || fail "base $init has no .metadata"
log "base checkpoint: $init"

# 3. code
if [ -d $O/runs/s5b/code ] && [ "$choice" = s5b ]; then
  state "rebuilding runs/sft/code from runs/s5b/code"
  if [ "$DRY" != 1 ]; then
    S=$O/sft-prep/src
    rm -rf $R/code.new && cp -a $O/runs/s5b/code $R/code.new && find $R/code.new -name __pycache__ -prune -exec rm -rf {} +
    cp $S/ohara/serve.py $R/code.new/ohara/serve.py
    # decode.py: keep S5's if it already has the E7 fix (a newer file), else the SFT thread's.
    grep -q "width:\].contiguous()" $R/code.new/ohara/models/hybrid/decode.py || \
      cp $S/ohara/models/hybrid/decode.py $R/code.new/ohara/models/hybrid/decode.py
    rm -rf $R/code.new/scripts/sft && cp -r $S/scripts/sft $R/code.new/scripts/sft
    rm -rf $R/code.prev && mv $R/code $R/code.prev && mv $R/code.new $R/code
  fi
fi
grep -q "router_bias_update" $R/code/ohara/pretrain/config.py || fail "runs/sft/code has no runtime.router_bias_update"

submit_wait() {  # name, sbatch args... -> echoes the job id after it ends
  local job
  job=$(sbatch --parsable "$@") || fail "sbatch failed: $*"
  while squeue -h -j $job 2>/dev/null | grep -q .; do sleep 15; done
  echo $job
}

# 4. architecture / plan check (CPU)
state "architecture check"
if [ "$DRY" != 1 ]; then
  mkdir -p $R/logs
  job=$(submit_wait -J sft-check -p main --gres=gpu:0 -c 4 --mem=8G --time=0:15:00 -o $R/logs/check-%j.log \
        --wrap ". $R/code/scripts/cluster/env_pretrain.sh > /dev/null; export HF_HUB_OFFLINE=1; cd $R && INIT=$init CHECK=1 PY=\$PRETRAIN_VENV/bin/python bash $R/launch_command.sh")
  grep -q "^OK: architecture matches" $R/logs/check-$job.log || fail "architecture check failed: $R/logs/check-$job.log"
  log "check OK ($(grep '^plan:' $R/logs/check-$job.log | grep -o '"total_steps": [0-9]*'))"
fi

# 5-6. full run, router bias FROZEN, with the smoke's stop logic built in (coordinator 07:00 Nov 8: no separate smoke).
#      Gate at step 30 (per-step logging): loss steps 1-30 finite and <= 2, median moe_max_load steps 11-30 <= LOAD_MAX.
#      Fail -> stop supervisor, job and pusher (no checkpoint exists yet), move the outputs aside, relaunch once with the
#      bias update ON; a second failure -> FAIL.
stop_run() {  # supervisor, job, pusher of runs/sft
  pkill -f "supervise.py --run-dir $R "; sleep 2
  local j
  j=$(grep -o '"job": *"[0-9]*"' $R/supervisor_job.json 2>/dev/null | grep -o '[0-9][0-9]*')
  [ -n "$j" ] && scancel $j
  scancel -n sft-hfpush -u shubham 2>/dev/null
  while [ -n "$j" ] && squeue -h -j $j 2>/dev/null | grep -q .; do sleep 5; done
}
gate() {  # -> 0 pass, 1 fail; echoes the numbers
  local losses load
  losses=$(grep -o '"loss": [-0-9.eEnaif]*' $R/metrics.jsonl | awk '{print $2}' | head -30)
  load=$(grep -o '"moe_max_load": [0-9.]*' $R/metrics.jsonl | awk '{print $2}' | sed -n '11,30p' | sort -g \
         | awk '{a[NR]=$1} END {print (NR%2 ? a[(NR+1)/2] : (a[NR/2]+a[NR/2+1])/2)}')
  echo "step-1 loss $(echo "$losses" | head -1), max loss steps 1-30 $(echo "$losses" | sort -g | tail -1), median moe_max_load steps 11-30 $load"
  echo "$losses" | awk '$1 != $1+0 || $1 > 2.0 {bad=1} END {exit bad}' || return 1
  awk -v l="$load" -v m="$LOAD_MAX" 'BEGIN {exit !(l <= m)}'
}
launch_and_gate() {  # bias -> 0 pass, 1 gate fail
  local bias=$1
  state "starting the full SFT on 16 nodes (init $init, router_bias_update=$bias)"
  NODES=16 MIN_NODES=16 INIT=$init BIAS_UPDATE=$bias EXTRA="--set logging.log_every=1" bash $R/start.sh
  sleep 60
  while :; do
    n=$( [ -f $R/metrics.jsonl ] && grep -c '"loss"' $R/metrics.jsonl || echo 0)
    [ "$n" -ge 30 ] && break
    pgrep -f "supervise.py --run-dir $R " > /dev/null || fail "SFT supervisor died after $n steps (see $R/supervise.log)"
    sleep 20
  done
  result=$(gate); rc=$?
  log "gate (router_bias_update=$bias): $result -> $([ $rc = 0 ] && echo PASS || echo FAIL)"
  echo "router_bias_update=$bias: $result" >> $R/gate.log
  return $rc
}
[ "$DRY" = 1 ] && { log "DRY: would launch the full run (bias frozen) and gate at step 30"; exit 0; }
bias=False
if ! launch_and_gate False; then
  state "gate failed with the bias frozen: stopping and relaunching with the update ON"
  stop_run
  mkdir -p $R/attempt-frozen && mv $R/metrics.jsonl $R/events.jsonl $R/supervise.log $R/logs $R/wandb $R/attempt-frozen/ 2>/dev/null
  rm -f $R/supervisor_job.json
  [ -d $R/ckpt ] && [ -z "$(ls -A $R/ckpt 2>/dev/null | grep -v config.json)" ] || log "WARNING: $R/ckpt not empty at relaunch"
  bias=True
  launch_and_gate True || { stop_run; fail "gate failed with the bias update on too: $(tail -1 $R/gate.log)"; }
fi
echo "init=$init router_bias_update=$bias gate=\"$(tail -1 $R/gate.log)\" started=$(date -u '+%F %T')" > $R/LAUNCHED
state "LAUNCHED: $(cat $R/LAUNCHED)"

# 7. post-run: eval + average in parallel (the pusher pushes the final weights on its own)
state "running; waiting for runs/sft/DONE + final full checkpoint"
while :; do
  final=$(final_full $R)
  [ -f $R/DONE ] && [ -n "$final" ] && break
  pgrep -f "supervise.py --run-dir $R " > /dev/null || [ -f $R/DONE ] || log "WARNING: SFT supervisor not running"
  sleep $POLL
done
log "SFT DONE: $final"
mkdir -p $R/avg $R/logs
avg=$(sbatch --parsable -J sft-avg -p main --gres=gpu:0 -c 8 --mem=16G --time=6:00:00 -o $R/avg/average-%j.log \
      --wrap "cd $R/code && . scripts/cluster/env_pretrain.sh > /dev/null && PYTHONPATH=$R/code nice -n 10 \$PRETRAIN_VENV/bin/python scripts/sft/average_checkpoints.py --ckpt-dir $R/ckpt --last 3 --out $R/avg/last3 --group-gb 1.5") \
  || log "averaging: sbatch failed"
ev=$(OHARA_WORKDIR=${EVAL_CODE:-$O/evals/code} OUT=$R/eval/posttrain/$(basename $final)_chat_lite \
     sbatch --parsable --time=8:00:00 -o $R/logs/posttrain-eval-%j.out ${EVAL_CODE:-$O/evals/code}/scripts/eval/posttrain_suite.sbatch $final chat lite) \
  || log "eval: sbatch failed"
echo "final=$final avg_job=${avg:-} eval_job=${ev:-} submitted=$(date -u '+%F %T')" > $R/POSTRUN
state "POSTRUN: $(cat $R/POSTRUN)"
