#!/bin/bash
#SBATCH -J vllm-bvalid -p main -N 1 -n 1 --gres=gpu:4 --exclusive --time=01:30:00
#SBATCH -o /data/users/shubham/ohara-ar/vllm/logs/bvalid-%j.log
# Strict-restart validation of a published student bundle (OPD contract): fresh node-local copy,
# STRICT_PRECOMPILED=1 (compiler entry raises, compile events logged), production serve_student.sh, OPD warmup
# envelope + real-OPD replay at 256 in flight. Reports compile events and launch-to-health.
#   BUNDLE_ROOT=$O/opd/precompiled/1108d PIN=1108d PLUGIN_CODE=$O/opd/vllm_code_1108d sbatch -w worker-10 ...
set -uo pipefail
O=/data/users/shubham/ohara-ar
C=${TOOLS:-$O/vllm/code_dev}
export PATH=/data/users/shubham/.local/bin:$PATH
export PIN_TAG=${PIN:?} PLUGIN_CODE=${PLUGIN_CODE:?} VLLM_VENV=${VLLM_VENV:-$O/opd/venv-vllm-1108a}
ROLE=${ROLE:-student}
export STRICT_PRECOMPILED=${STRICT_PRECOMPILED:-1} GPU=${GPU:-0} PORT=${PORT:-8100}
if [ "$ROLE" = teacher ]; then
  export MODEL=${MODEL:-$(ls -d $O/hf/hub/models--Qwen--Qwen3-30B-A3B-Thinking-2507/snapshots/* | head -1)}
  export TEACHER_PRECOMPILED_BUNDLE=${BUNDLE_ROOT:?} SEQS=128 MAX_LEN=32768 BATCHED=65536 TP=1 PREFIX_CACHE=0
  SERVE=serve_teacher.sh
else
  export EXPORT=$O/opd/exports/ohara-d28-a1b-sft2 SEQS=${SEQS:-512} MAX_LEN=32768 BATCHED=${BATCHED:-16384} GRAPHS=FULL_AND_PIECEWISE
  export STUDENT_PRECOMPILED_BUNDLE=${BUNDLE_ROOT:?}
  SERVE=serve_student.sh
fi
export PRECOMPILED_LOCAL=/tmp/opd-precompiled-validate-$SLURM_JOB_ID   # always a NEW node-local copy
SIZES=1,2,4,8,16,24,32,40,48,56,64,72,80,88,96,104,112,120,128,136,144,152,160,168,176,184,192,200,208,216,224,232,240,248,256,272,288,304,320,336,352,368,384,400,416,432,448,464,480,496,512
[ -n "${CAPTURE_SIZES:-}" ] && export CAPTURE_SIZES && SIZES=$(echo "$CAPTURE_SIZES" | tr -d '[] ')
[ "$ROLE" = teacher ] && SIZES=1,2,4,8,16,24,32,40,48,56,64,72,80,88,96,104,112,120,128,136,144,152,160,168,176,184,192,200,208,216,224,232,240,248,256
PY=(uv run --no-project --python "$VLLM_VENV" python)
LOG=$O/vllm/logs/bvalid-$SLURM_JOB_ID-server.log
t0=$SECONDS
MARK=$O/vllm/logs/bvalid-$SLURM_JOB_ID.mark; touch $MARK
bash $C/scripts/opd/$SERVE > $LOG 2>&1 &
SP=$!
up=0
for _ in $(seq 1 900); do
  curl -sf http://127.0.0.1:$PORT/health >/dev/null && { up=1; break; }
  kill -0 $SP 2>/dev/null || break
  sleep 2
done
echo "launch: staging+start to health $((SECONDS - t0)) s; $(grep -o "PRECOMPILED health role=$ROLE elapsed_s=[0-9]*" $LOG | head -1)"
grep -m3 "PRECOMPILED role=\|staged\|ERROR PRECOMPILED" $LOG | cut -c1-250
if [ $up = 1 ]; then
  t1=$SECONDS
  "${PY[@]}" $C/scripts/opd/precompiled/warmup.py --url http://127.0.0.1:$PORT --role $ROLE --seqs $SEQS \
    --max-len $MAX_LEN --capture-sizes $SIZES 2>&1 | tail -2
  echo "warmup $((SECONDS - t1)) s"
  if [ "$ROLE" = teacher ]; then
    PYTHONPATH=$C "${PY[@]}" $C/scripts/opd/bench/teacher_bench.py throughput --url http://127.0.0.1:$PORT --tokenizer $MODEL --lengths 2048,8192,16384 \
      --conc 8,32,128 2>&1 | tail -12
    grep -o "Managed autotune cache attached[^)]*)\|hits=[0-9]*, misses=[0-9]*\|Preloaded [0-9]*/[0-9]* managed cache entries" $LOG | sort | uniq -c | head
  else
    "${PY[@]}" $C/scripts/opd/bench/engine_replay.py run --url http://127.0.0.1:$PORT --prompts $O/opd/bench/prompts_opdmix.jsonl \
      -c ${REPLAY_C:-256} --seconds 180 --ramp 20 --seed 11 --label validate${REPLAY_C:-256} > $LOG.replay 2>&1
    tail -1 $LOG.replay | cut -c1-500
  fi
fi
alive=0; kill -0 $SP 2>/dev/null && curl -sf http://127.0.0.1:$PORT/health >/dev/null && alive=1
replayed=0
if [ "$ROLE" = teacher ]; then [ $alive = 1 ] && replayed=1
else grep -q '"gen_tps_mean": [1-9]' $LOG.replay 2>/dev/null && replayed=1; fi
echo "engine alive after replay: $alive; replay completed: $replayed"
node=$(hostname -s)
echo "new files in the node-local staged copy (misses compiled locally): $(find $PRECOMPILED_LOCAL -type f -newer $MARK ! -name '*.lock' ! -path '*.runtime/*' 2>/dev/null | wc -l)"
find $PRECOMPILED_LOCAL -type f -newer $MARK ! -name '*.lock' ! -path '*.runtime/*' 2>/dev/null | sed "s#$PRECOMPILED_LOCAL/##" | head -6
echo "new files in shared caches (must be 0): $(find $O/opd/cache/$node $HOME/.cache/flashinfer $HOME/.quack $HOME/.triton -type f -newer $MARK 2>/dev/null | wc -l)"
kill $SP 2>/dev/null; wait $SP 2>/dev/null
# Convergence harvest: OPD's stage.sh opd_harvest / harvest_live.sh (canonical) handles it at engine exit.
events=$(ls $PRECOMPILED_LOCAL/*/${ROLE:-student}/gpu$GPU.runtime/compile-events.* 2>/dev/null | grep -v '\.advisory$' | xargs -r cat | wc -l)
advisory=$(ls $PRECOMPILED_LOCAL/*/${ROLE:-student}/gpu$GPU.runtime/compile-events.*.advisory 2>/dev/null | xargs -r cat | wc -l)
echo "advisory possible-compile events: $advisory; supervisor summary: $(grep -o 'fatal=[0-9]* possible_compile=[0-9]*' $LOG | tail -1)"
grep "possible-compile" $LOG | sed 's/.*possible-compile[: ]*//' | cut -c1-160 | sort | uniq -c | sort -rn | head -6
flagged=$(grep -c "ERROR PRECOMPILED" $LOG)
echo "server up: $up; compile events: $events; ERROR PRECOMPILED lines: $flagged"
grep "ERROR PRECOMPILED" $LOG | sort | uniq -c | sort -rn | head -20 | cut -c1-250
if [ $up = 1 ] && [ $alive = 1 ] && [ $replayed = 1 ] && { [ "$STRICT_PRECOMPILED" = 0 ] || { [ $events = 0 ] && [ $flagged = 0 ]; }; }; then
  echo "VALIDATION PASS (strict=$STRICT_PRECOMPILED, misses compiled locally: $events)"
  VALIDATION=$([ "$STRICT_PRECOMPILED" = 0 ] && echo "restart-replay-nonstrict-misses-$events" || echo restart-and-replay-zero-compile)
  if [ -n "${PUBLISH_AS:-}" ]; then  # finalize as validated and publish the (build-root) bundle under its name
    FINAL=$O/opd/precompiled/$PUBLISH_AS
    [ ! -e $FINAL ] || { echo "$FINAL exists"; exit 1; }
    chmod -R u+w $BUNDLE_ROOT
    "${PY[@]}" $C/scripts/opd/precompiled/bundle.py finalize $BUNDLE_ROOT --pin $PIN_TAG --role ${ROLE:-student} \
      --build-job "$(cat $BUNDLE_ROOT/${ROLE:-student}/xdg/BUILD_CONFIG.txt 2>/dev/null | head -0)$SLURM_JOB_ID $SLURMD_NODENAME validated" \
      --validation "$VALIDATION" || { chmod -R a-w $BUNDLE_ROOT; echo "finalize failed: NOT publishing"; exit 1; }
    chmod -R a-w $BUNDLE_ROOT
    mv $BUNDLE_ROOT $FINAL
    "${PY[@]}" $C/scripts/opd/precompiled/bundle.py verify $FINAL --role ${ROLE:-student} --pin $PIN_TAG
    echo "PUBLISHED $FINAL MANIFEST.md5=$(md5sum $FINAL/MANIFEST | cut -d' ' -f1)"
  fi
else
  echo "VALIDATION FAIL"
fi
