#!/bin/bash
# One stock vLLM 0.33 Qwen teacher per GPU. Token scoring needs V2 + scale-out.
# GPU=0 PORT=8200 MODEL=/path/to/snapshot bash scripts/opd/serve_teacher.sh
set -euo pipefail
O=/data/users/shubham/ohara-ar
export VLLM_VENV=${VLLM_VENV:-$O/opd/venv-vllm-${VENV_TAG:-1108a}}
[ -d "$VLLM_VENV" ] || { echo "teacher venv $VLLM_VENV missing"; exit 1; }
export PATH=$VLLM_VENV/bin:/data/users/shubham/.local/bin:$PATH
export UV_CACHE_DIR=$O/uv-cache-vllm UV_PYTHON_INSTALL_DIR=$O/uv-python
export HF_HOME=${HF_HOME:-$O/hf} HF_HUB_OFFLINE=${HF_HUB_OFFLINE:-1}
# Teacher is stock Qwen: do not import the student plugin or its live checkout.
export VLLM_PLUGINS='' VLLM_USE_V2_MODEL_RUNNER=1
export TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=${OMP_NUM_THREADS:-4} RAYON_NUM_THREADS=4
# Idle keep-alive above the clients' pool reuse window: vLLM's default 5 s closes pooled connections the orchestrator then reuses -> httpx.ReadError (O-D19).
export VLLM_HTTP_TIMEOUT_KEEP_ALIVE=${VLLM_HTTP_TIMEOUT_KEEP_ALIVE:-600}
_nv=$VLLM_VENV/lib/python3.12/site-packages/nvidia
for _d in cudnn/lib cu13/lib nccl/lib cusparselt/lib nvshmem/lib; do
  [ ! -d "$_nv/$_d" ] || export LD_LIBRARY_PATH=$_nv/$_d${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}
done
export CUDA_HOME=${CUDA_HOME:-/usr/local/cuda}
NCPU=$(nproc --all); Q=$((NCPU / 4)); G=${GPU:-0}; G=${G%%,*}
pin=(taskset -c "$((G * Q))-$((G * Q + Q - 1))")
[ "${NO_TASKSET:-0}" != 1 ] || pin=()
# Teacher bundle has a stable identity independent of the student plugin pin.
. "$(dirname "${BASH_SOURCE[0]}")/precompiled/stage.sh"
opd_cache_prepare teacher teacher-qwen3-30b-a3b-thinking-2507 \
  "${TEACHER_PRECOMPILED_BUNDLE:-}"
export CUDA_VISIBLE_DEVICES=${GPU:-0}
PORT=${PORT:-8200}; MAX_LEN=${MAX_LEN:-32768}
cache=(--no-enable-prefix-caching)
[ "${PREFIX_CACHE:-0}" != 1 ] || cache=(--enable-prefix-caching)
# EXTRA_ARGS is intentionally a whitespace-separated list of CLI flags (no eval).
read -r -a extra <<< "${EXTRA_ARGS:-}"
opd_server_command "${pin[@]}" uv run --no-project --python "$VLLM_VENV/bin/python" vllm serve "${MODEL:?}" \
  --port "$PORT" --host 0.0.0.0 --served-model-name teacher \
  --tensor-parallel-size "${TP:-1}" --max-model-len "$MAX_LEN" --max-num-seqs "${SEQS:-128}" \
  --max-num-batched-tokens "${BATCHED:-65536}" --gpu-memory-utilization "${MEM_UTIL:-0.90}" \
  --max-logprobs 1 --enable-scale-out --generation-config vllm "${cache[@]}" "${extra[@]}" &
PID=$!
_launch_seconds=$SECONDS
echo "PRECOMPILED launch role=teacher utc=$(date -u +%FT%TZ)"
trap 'kill "$PID" 2>/dev/null || true; wait "$PID" 2>/dev/null || true; opd_harvest' EXIT
trap 'exit 143' TERM INT
for _ in $(seq 1 720); do
  if curl -sf "http://127.0.0.1:$PORT/health" >/dev/null; then
    if [[ ${STRICT_PRECOMPILED:-0} == 1 && -s ${OPD_PRECOMPILED_EVENTS:-/dev/null} ]]; then
      echo 'ERROR PRECOMPILED compilation detected before health; refusing to publish URL'; exit 86
    fi
    echo "PRECOMPILED health role=teacher elapsed_s=$((SECONDS - _launch_seconds)) utc=$(date -u +%FT%TZ)"
    [ -z "${URLS:-}" ] || echo "http://$(hostname -i | awk '{print $1}'):$PORT" >> "$URLS"
    echo "teacher up: $MODEL on GPU $CUDA_VISIBLE_DEVICES port $PORT"; wait "$PID"; exit $?
  fi
  kill -0 "$PID" 2>/dev/null || { echo 'teacher died'; exit 1; }
  sleep 5
done
echo 'teacher not healthy after 1 h'; exit 1
