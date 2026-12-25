#!/bin/bash
#SBATCH -J opd-engbench
#SBATCH -p main
#SBATCH -N 1
#SBATCH --gres=gpu:4
#SBATCH --exclusive
#SBATCH -t 03:00:00
#SBATCH -o /data/users/shubham/ohara-ar/opd/logs/engbench-%j.out
# Student-engine serving bench (OPD traffic replay). One engine per GPU, each with its own flags, then a list
# of replays per GPU (sequential on a GPU, GPUs in parallel).
#   sbatch -w worker-7 engine_sweep.sbatch <code dir> <plan file>
# Plan file: "cfg <gpu> <env assignments for serve_student.sh>" lines, then "run <gpu> <engine_replay.py run args>".
set -euo pipefail
C=${1:?code dir}; PLAN=${2:?plan file}
O=/data/users/shubham/ohara-ar
B=$O/opd/bench/$SLURM_JOB_ID; mkdir -p $B; cp $PLAN $B/plan.txt
export PIN_TAG=${PIN_TAG:-1108c} VENV_TAG=${VENV_TAG:-1108a} OHARA_VLLM_STATS=${OHARA_VLLM_STATS:-1}
export PATH=/data/users/shubham/.local/bin:$PATH
PY=(uv run --no-project --python "$O/opd/venv-vllm-$VENV_TAG" python)
export PYTHONPATH=$C HF_HUB_OFFLINE=1
EXPORT=$O/opd/exports/ohara-d28-a1b-sft2
MIX=${MIX:-$O/opd/bench/prompts_opdmix.jsonl}  # real pool mix x effort mix (low .25/medium .6/high .15)
if [ ! -s $MIX ]; then
  "${PY[@]}" $C/scripts/opd/bench/engine_replay.py prep --tokenizer $EXPORT --prompts $O/opd/prompts --out $MIX.tmp.$SLURM_JOB_ID --n 12000 \
    && mv $MIX.tmp.$SLURM_JOB_ID $MIX
fi
echo "prompts: $(wc -l < $MIX)"
{ echo "nproc $(nproc) / $(nproc --all)"; lscpu | grep -iE "numa|socket|model name|^cpu\(s\)"; numactl -H 2>/dev/null | grep cpus
  nvidia-smi topo -m 2>/dev/null; nvidia-smi --query-gpu=index,pci.bus_id --format=csv,noheader
  for b in $(nvidia-smi --query-gpu=pci.bus_id --format=csv,noheader); do
    d=$(echo ${b#0000} | tr A-Z a-z); echo "$b numa $(cat /sys/bus/pci/devices/${d}/numa_node 2>/dev/null || cat /sys/bus/pci/devices/0000${d#00000000}/numa_node 2>/dev/null)"
  done; } > $B/topo.txt 2>&1 || true
PIDS=()
declare -A SERVER_PID
trap 'for p in "${PIDS[@]}"; do kill $p 2>/dev/null || true; done' EXIT
GPUS=()
while read -r kind g rest; do
  [ "$kind" = cfg ] || continue
  GPUS+=($g)
  env EXPORT=$EXPORT GPU=$g PORT=$((8100 + g)) MAX_LEN=33792 $rest bash $C/scripts/opd/serve_student.sh \
    > $B/engine.$g.log 2>&1 &
  PIDS+=($!)
  SERVER_PID[$g]=$!
done < $PLAN
for g in "${GPUS[@]}"; do
  for _ in $(seq 1 360); do
    curl -sf http://127.0.0.1:$((8100 + g))/health >/dev/null && break
    kill -0 "${SERVER_PID[$g]}" 2>/dev/null || { tail -30 "$B/engine.$g.log"; exit 1; }
    sleep 5
  done
  curl -sf http://127.0.0.1:$((8100 + g))/health >/dev/null || { echo "engine $g DOWN"; exit 1; }
  echo "engine $g up $(date -u +%T)"
  if [ "${DIAG:-0}" = 1 ]; then
    "${PY[@]}" "$C/scripts/opd/bench/engine_monitor.py" --url "http://127.0.0.1:$((8100 + g))" \
      --log "$B/engine.$g.log" > "$B/diagnostics.$g.log" 2>&1 &
    PIDS+=($!)
  fi
done
for p in $(pgrep -f "vllm serve|EngineCore|VLLM::"); do echo "pid $p $(taskset -pc $p 2>&1 | cut -d: -f2) $(tr '\0' ' ' < /proc/$p/cmdline | cut -c1-80)"; done > $B/affinity.txt
RUNNERS=()
for g in "${GPUS[@]}"; do
  (
    grep "^run $g " $PLAN | while read -r _ _ args; do
      echo "[gpu $g] $(date -u +%T) $args"
      "${PY[@]}" $C/scripts/opd/bench/engine_replay.py run --url http://127.0.0.1:$((8100 + g)) --prompts $MIX \
        --out $B/results.$g.jsonl $args > $B/run.$g.log.tmp 2>&1
      cat $B/run.$g.log.tmp >> $B/run.$g.log; tail -1 $B/run.$g.log.tmp | cut -c1-600
    done
  ) &
  RUNNERS+=($!)
done
FAILED=0
for p in "${RUNNERS[@]}"; do wait "$p" || FAILED=1; done
# Avoid concurrent O_APPEND writers on NFS. Each GPU writes its own file, merged once here.
cat "$B"/results.[0-9]*.jsonl > "$B/results.jsonl"
cat "$B"/results.[0-9]*.jsonl.series > "$B/results.jsonl.series"
[ "$FAILED" = 0 ] || { echo "one or more replays failed"; exit 1; }
echo "done $(date -u +%T)"
