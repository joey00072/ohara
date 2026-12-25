#!/bin/bash
#SBATCH -J vllm-bundle -p main -N 1 -n 1 --gres=gpu:4 --exclusive --time=03:00:00
#SBATCH -o /data/users/shubham/ohara-ar/vllm/logs/bundle-%j.log
# Student precompiled bundle for a plugin pin (OPD contract: scripts/opd/precompiled/README.md).
#   PIN=1108e sbatch -w worker-10 scripts/vllm/build_bundle.sbatch
# 1. build (GPU 0): OPD build.sh = production serve_student.sh with isolated empty caches, warmup.py envelope,
#    real-OPD replay at 256 and 512 in flight; finalize (warmup-needs-restart-replay).
# 2. validate (GPU 1): restart from a NEW node-local copy with STRICT_PRECOMPILED=1 (compiler entry raises), same
#    warmup + replay; zero compile events required. Then validation=restart-and-replay-zero-compile, publish.
set -uo pipefail
O=/data/users/shubham/ohara-ar
PIN=${PIN:?pin tag}
C=${TOOLS:-$O/vllm/code_dev}                        # tree with scripts/opd (serve, precompiled tools, replay)
export PATH=/data/users/shubham/.local/bin:$PATH
export PIN_TAG=$PIN PLUGIN_CODE=${PLUGIN_CODE:-$O/vllm/pins/vllm_code_$PIN} VLLM_VENV=${VLLM_VENV:-$O/opd/venv-vllm-1108a}
export EXPORT=$O/opd/exports/ohara-d28-a1b-sft2 SEQS=${SEQS:-512} MAX_LEN=32768 BATCHED=${BATCHED:-16384} GRAPHS=FULL_AND_PIECEWISE
[ -n "${CAPTURE_SIZES:-}" ] && export CAPTURE_SIZES WARMUP_CAPTURE_SIZES=$(echo "$CAPTURE_SIZES" | tr -d '[] ')
[ -n "${WARMUP_CAPTURE_SIZES:-}" ] || export WARMUP_CAPTURE_SIZES=$(python3 -c "print(','.join(map(str,[1,2,4]+list(range(8,256,8))+list(range(256,513,16)))))" 2>/dev/null \
  || echo 1,2,4,8,16,24,32,40,48,56,64,72,80,88,96,104,112,120,128,136,144,152,160,168,176,184,192,200,208,216,224,232,240,248,256,272,288,304,320,336,352,368,384,400,416,432,448,464,480,496,512)
PY=(uv run --no-project --python "$VLLM_VENV" python)
MIX=$O/opd/bench/prompts_opdmix.jsonl
NAME=${BUNDLE_NAME:-$PIN}   # published directory name; MANIFEST pin stays $PIN
ROOT=$O/opd/precompiled/.build-$NAME-$SLURM_JOB_ID
FINAL=$O/opd/precompiled/$NAME
[ -d "$PLUGIN_CODE" ] || { echo "no pin $PLUGIN_CODE"; exit 1; }
[ ! -e "$FINAL" ] || { echo "bundle $FINAL already published"; exit 1; }
REPLAY=$O/vllm/jobs/replay-$SLURM_JOB_ID.sh
cat > $REPLAY <<EOF
for c in ${REPLAY_C:-256 512}; do
  ${PY[*]} $C/scripts/opd/bench/engine_replay.py run --url http://127.0.0.1:\$PORT --prompts $MIX -c \$c --seconds 120 \
    --ramp 20 --seed 11 --label bundle\$c | tail -1 | cut -c1-400
done
EOF

echo "== build $(date -u +%T)"; t0=$SECONDS
GPU=0 PORT=8100 PRECOMPILED_REPLAY_SCRIPT=$REPLAY bash $C/scripts/opd/precompiled/build.sh $ROOT student $PIN \
  $C/scripts/opd/serve_student.sh || { echo "BUILD FAILED"; tail -40 $ROOT.build.log; exit 1; }
echo "build done in $((SECONDS - t0)) s"
echo "cold bring-up (empty caches, launch to health): $(grep -o 'PRECOMPILED health role=student elapsed_s=[0-9]*' $ROOT.build.log | head -1)"
"${PY[@]}" $C/scripts/opd/precompiled/bundle.py verify $ROOT --role student --pin $PIN || exit 1

if [ "${BUILD_ONLY:-0}" = 1 ]; then echo "build root ready: $ROOT"; echo BUNDLE_DONE; exit 0; fi
echo "== strict restart $(date -u +%T)"
export STUDENT_PRECOMPILED_BUNDLE=$ROOT STRICT_PRECOMPILED=1 GPU=1 PORT=8101 PRECOMPILED_LOCAL=/tmp/opd-precompiled-validate-$SLURM_JOB_ID
t1=$SECONDS
bash $C/scripts/opd/serve_student.sh > $ROOT.strict.log 2>&1 &
SP=$!
up=0
for _ in $(seq 1 720); do
  curl -sf http://127.0.0.1:$PORT/health >/dev/null && { up=1; break; }
  kill -0 $SP 2>/dev/null || break
  sleep 2
done
[ $up = 1 ] || { echo "STRICT SERVER FAILED"; tail -40 $ROOT.strict.log; exit 1; }
echo "bundled bring-up: staging+launch to health $((SECONDS - t1)) s; $(grep -o 'PRECOMPILED health role=student elapsed_s=[0-9]*' $ROOT.strict.log | head -1)"
"${PY[@]}" $C/scripts/opd/precompiled/warmup.py --url http://127.0.0.1:$PORT --role student --seqs $SEQS \
  --max-len $MAX_LEN --capture-sizes $WARMUP_CAPTURE_SIZES | tail -2
bash $REPLAY
kill $SP; wait $SP 2>/dev/null
events=$(ls /tmp/opd-precompiled-validate-$SLURM_JOB_ID/*/student/gpu1.runtime/compile-events.* 2>/dev/null | grep -v '\.advisory$' | xargs -r cat | wc -l)
advisory=$(ls /tmp/opd-precompiled-validate-$SLURM_JOB_ID/*/student/gpu1.runtime/compile-events.*.advisory 2>/dev/null | xargs -r cat | wc -l)
echo "advisory possible-compile events: $advisory"
flagged=$(grep -c "ERROR PRECOMPILED" $ROOT.strict.log)
echo "strict: compile events $events, ERROR PRECOMPILED lines $flagged"
if [ "$events" = 0 ] && [ "$flagged" = 0 ]; then
  chmod -R u+w $ROOT
  "${PY[@]}" $C/scripts/opd/precompiled/bundle.py finalize $ROOT --pin $PIN --role student \
    --build-job "$SLURM_JOB_ID $SLURMD_NODENAME" --validation restart-and-replay-zero-compile
  chmod -R a-w $ROOT
  mv $ROOT $FINAL && mv $ROOT.build.log $FINAL.build.log && mv $ROOT.strict.log $FINAL.strict.log
  "${PY[@]}" $C/scripts/opd/precompiled/bundle.py verify $FINAL --role student --pin $PIN
  echo "PUBLISHED $FINAL MANIFEST.md5=$(md5sum $FINAL/MANIFEST | cut -d' ' -f1)"
else
  echo "NOT PUBLISHED: strict restart compiled something (see $ROOT.strict.log)"
fi
echo BUNDLE_DONE
