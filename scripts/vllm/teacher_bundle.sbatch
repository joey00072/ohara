#!/bin/bash
#SBATCH -J vllm-tbundle -p main -N 1 -n 1 --gres=gpu:4 --exclusive --time=03:30:00
#SBATCH -o /data/users/shubham/ohara-ar/vllm/logs/tbundle-%j.log
# 1. flashinfer AOT venv: opd/venv-vllm-1108a -> opd/venv-vllm-1108a-aot (same frozen packages via uv) +
#    flashinfer-cubin / flashinfer-jit-cache 0.7.2.post1 (cu130, aarch64). The live venv is never touched.
# 2. teacher bundle (stock Qwen3-30B-A3B-Thinking-2507, OPD serve_teacher.sh flags): cold build with OPD build.sh
#    (candidate-matrix warmup + scoring throughput replay), strict restart from a new node-local copy, publish
#    precompiled/teacher-v only with zero compile events.
set -uo pipefail
O=/data/users/shubham/ohara-ar
C=${TOOLS:-$O/vllm/code_dev}
export PATH=/data/users/shubham/.local/bin:$PATH UV_CACHE_DIR=$O/uv-cache-vllm UV_PYTHON_INSTALL_DIR=$O/uv-python UV_LINK_MODE=copy
LIVE=$O/opd/venv-vllm-1108a
AOT=$O/opd/venv-vllm-1108a-aot
if [ ! -x $AOT/bin/python ] && [ "${SKIP_AOT:-0}" != 1 ]; then
  echo "== AOT venv $(date -u +%T)"
  uv pip freeze --no-config --python $LIVE/bin/python > $O/vllm/jobs/freeze-1108a.txt
  uv venv --no-config --python $LIVE/bin/python $AOT.building && \
  uv pip install --no-config --python $AOT.building/bin/python --no-deps -r $O/vllm/jobs/freeze-1108a.txt 2>&1 | tail -3 && \
  uv pip install --no-config --python $AOT.building/bin/python --no-deps "flashinfer-cubin==0.7.2.post1" \
    "flashinfer-jit-cache==0.7.2.post1+cu130" --extra-index-url https://flashinfer.ai/whl/cu130 2>&1 | tail -3 && \
  mv $AOT.building $AOT || { echo "AOT VENV FAILED"; rm -rf $AOT.building; }
fi
[ -x $AOT/bin/python ] && $AOT/bin/python -c "import flashinfer, importlib.metadata as m; print('aot venv ok', flashinfer.__version__, m.version('flashinfer-cubin'), m.version('flashinfer-jit-cache'))"
TVENV=${TEACHER_VENV:-$([ -x $AOT/bin/python ] && echo $AOT || echo $LIVE)}
echo "teacher venv: $TVENV"

MODEL=${MODEL:-$(ls -d $O/hf/hub/models--Qwen--Qwen3-30B-A3B-Thinking-2507/snapshots/* 2>/dev/null | head -1)}
[ -d "$MODEL" ] || { echo "no teacher snapshot"; exit 1; }
PIN=teacher-qwen3-30b-a3b-thinking-2507
NAME=${BUNDLE_NAME:-teacher-v}
ROOT=$O/opd/precompiled/.build-$NAME-$SLURM_JOB_ID
FINAL=$O/opd/precompiled/$NAME
[ ! -e $FINAL ] || { echo "$FINAL exists"; exit 1; }
export MODEL VLLM_VENV=$TVENV SEQS=128 MAX_LEN=32768 BATCHED=65536 TP=1 PREFIX_CACHE=0
export WARMUP_CAPTURE_SIZES=1,2,4,8,16,24,32,40,48,56,64,72,80,88,96,104,112,120,128,136,144,152,160,168,176,184,192,200,208,216,224,232,240,248,256
PY=(uv run --no-project --python "$TVENV" python)
REPLAY=$O/vllm/jobs/treplay-$SLURM_JOB_ID.sh
cat > $REPLAY <<EOF
PYTHONPATH=$C ${PY[*]} $C/scripts/opd/bench/teacher_bench.py throughput --url http://127.0.0.1:\$PORT --tokenizer $MODEL --lengths 2048,8192,16384 --conc 8,32,128 2>&1 | tail -12
EOF

echo "== teacher cold build $(date -u +%T)"; t0=$SECONDS
GPU=0 PORT=8200 PRECOMPILED_REPLAY_SCRIPT=$REPLAY bash $C/scripts/opd/precompiled/build.sh $ROOT teacher $PIN \
  $C/scripts/opd/serve_teacher.sh || { echo "BUILD FAILED"; tail -40 $ROOT.build.log; exit 1; }
echo "build done in $((SECONDS - t0)) s; cold: $(grep -o 'PRECOMPILED health role=teacher elapsed_s=[0-9]*' $ROOT.build.log | head -1)"
grep -c "precompiled kernels are missing" $ROOT.build.log | sed 's/^/flashinfer missing-precompiled warnings in build: /'

if [ "${BUILD_ONLY:-0}" = 1 ]; then echo "build root ready: $ROOT"; echo TBUNDLE_DONE; exit 0; fi
echo "== teacher strict restart $(date -u +%T)"
export TEACHER_PRECOMPILED_BUNDLE=$ROOT STRICT_PRECOMPILED=1 GPU=1 PORT=8201 PRECOMPILED_LOCAL=/tmp/opd-precompiled-validate-$SLURM_JOB_ID
t1=$SECONDS
bash $C/scripts/opd/serve_teacher.sh > $ROOT.strict.log 2>&1 &
SP=$!
up=0
for _ in $(seq 1 900); do
  curl -sf http://127.0.0.1:$PORT/health >/dev/null && { up=1; break; }
  kill -0 $SP 2>/dev/null || break
  sleep 2
done
echo "bundled: staging+launch to health $((SECONDS - t1)) s; $(grep -o 'PRECOMPILED health role=teacher elapsed_s=[0-9]*' $ROOT.strict.log | head -1)"
if [ $up = 1 ]; then
  "${PY[@]}" $C/scripts/opd/precompiled/warmup.py --url http://127.0.0.1:$PORT --role teacher --seqs 128 \
    --max-len 32768 --capture-sizes $WARMUP_CAPTURE_SIZES 2>&1 | tail -2
  bash $REPLAY
fi
kill $SP 2>/dev/null; wait $SP 2>/dev/null
events=$(ls /tmp/opd-precompiled-validate-$SLURM_JOB_ID/*/teacher/gpu1.runtime/compile-events.* 2>/dev/null | grep -v '\.advisory$' | xargs -r cat | wc -l)
advisory=$(ls /tmp/opd-precompiled-validate-$SLURM_JOB_ID/*/teacher/gpu1.runtime/compile-events.*.advisory 2>/dev/null | xargs -r cat | wc -l)
echo "advisory possible-compile events: $advisory"
flagged=$(grep -c "ERROR PRECOMPILED" $ROOT.strict.log)
echo "strict: up $up; compile events $events; ERROR PRECOMPILED lines $flagged"
grep "ERROR PRECOMPILED" $ROOT.strict.log | sort | uniq -c | sort -rn | head -8 | cut -c1-250
if [ $up = 1 ] && [ "$events" = 0 ] && [ "$flagged" = 0 ]; then
  chmod -R u+w $ROOT
  "${PY[@]}" $C/scripts/opd/precompiled/bundle.py finalize $ROOT --pin $PIN --role teacher \
    --build-job "$SLURM_JOB_ID $SLURMD_NODENAME" --validation restart-and-replay-zero-compile
  chmod -R a-w $ROOT
  mv $ROOT $FINAL && mv $ROOT.build.log $FINAL.build.log && mv $ROOT.strict.log $FINAL.strict.log
  "${PY[@]}" $C/scripts/opd/precompiled/bundle.py verify $FINAL --role teacher --pin $PIN
  echo "PUBLISHED $FINAL MANIFEST.md5=$(md5sum $FINAL/MANIFEST | cut -d' ' -f1)"
else
  echo "NOT PUBLISHED (teacher strict restart compiled or failed; see $ROOT.strict.log)"
fi
echo TBUNDLE_DONE
