#!/bin/bash
# One single-GPU student engine (vLLM 0.33 + the ohara_vllm plugin) for OPD rollouts.
#   GPU=0 PORT=8100 EXPORT=<hf export dir> MAX_LEN=40960 bash scripts/opd/serve_student.sh
# Token-in/token-out (/inference/v1/generate: --enable-scale-out), RL endpoints (pause/resume, NCCL weight transfer:
# VLLM_SERVER_DEV_MODE=1). Writes http://<host>:<port> to $URLS (appends) once healthy.
set -euo pipefail
# Pinned plugin (coordinator, Nov 8): the engine runs the plugin AND its ohara package from PLUGIN_CODE (a frozen copy
# of $OHARA_AR/vllm/code, scripts/opd/pin_vllm.sbatch) in the matching venv; never the vLLM agent's live tree.
O=/data/users/shubham/ohara-ar
PIN_TAG=${PIN_TAG:-1108d}
# PIN_TAG selects a frozen plugin snapshot; the serving venv must import that exact snapshot.
PLUGIN_CODE=${PLUGIN_CODE:-$O/opd/vllm_code_$PIN_TAG}  # 1108d: md5-identical copy of $O/vllm/pins/vllm_code_1108d (MoE quack configs pinned, O-D11)
export VLLM_VENV=${VLLM_VENV:-$O/opd/venv-vllm-${VENV_TAG:-1108a}}  # VENV_TAG: a venv re-pointed at a newer code pin
[ -d "$PLUGIN_CODE" ] && [ -d "$VLLM_VENV" ] || { echo "pinned plugin $PLUGIN_CODE / $VLLM_VENV missing"; exit 1; }
. "$PLUGIN_CODE/scripts/vllm/env_vllm.sh"
export PATH=$VLLM_VENV/bin:$PATH  # ninja and friends for vLLM's JIT (O-D5)
_got=$(uv run --no-project --python "$VLLM_VENV" python -c "import ohara_vllm; print(ohara_vllm.__file__)" 2>/dev/null)
case "$_got" in "$PLUGIN_CODE"/*) ;; *) echo "plugin mismatch: imports $_got, expected $PLUGIN_CODE (run adopt_pin.sbatch)"; exit 1;; esac
# CPU contention slows engines 3-4x (vLLM agent, Nov 8): cap library threads, pin to this GPU's quarter of the cores.
export TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=4 RAYON_NUM_THREADS=4
# Idle keep-alive above the clients' pool reuse window: vLLM's default 5 s closes pooled connections the orchestrator then reuses -> httpx.ReadError (O-D19).
export VLLM_HTTP_TIMEOUT_KEEP_ALIVE=${VLLM_HTTP_TIMEOUT_KEEP_ALIVE:-600}
export OPENBLAS_NUM_THREADS=${OPENBLAS_NUM_THREADS:-1} MKL_NUM_THREADS=${MKL_NUM_THREADS:-1} \
  NUMEXPR_NUM_THREADS=${NUMEXPR_NUM_THREADS:-1}
# Grace topology verified on worker-7: GPU0/1 -> NUMA0 (0-71), GPU2/3 -> NUMA1 (72-143).
# Disjoint 36-core ranges keep all four servers on their GPU's local CPU socket.
NCPU=$(nproc --all); Q=$((NCPU / 4)); G=${GPU:-0}; G=${G%%,*}
CPUSET=${CPUSET:-$((G * Q))-$((G * Q + Q - 1))}
PIN=(taskset -c "$CPUSET"); [ "${NO_TASKSET:-0}" = 1 ] && PIN=()
# Immutable role bundle; BUNDLE=none retains O-D14's per-server flashinfer fallback.
. "$(dirname "${BASH_SOURCE[0]}")/precompiled/stage.sh"
opd_cache_prepare student "$PIN_TAG" "${STUDENT_PRECOMPILED_BUNDLE:-}"
export CUDA_VISIBLE_DEVICES=${GPU:-0} VLLM_SERVER_DEV_MODE=1
PORT=${PORT:-8100}; MAX_LEN=${MAX_LEN:-40960}; SEQS=${SEQS:-512}
# Blackwell otherwise defaults to captures through 1024 (2 * SEQS). Extra shapes above the
# intended decode concurrency made startup substantially slower in the real-mix sweep.
# Keep at least 512 for piecewise prefill; larger SEQS retain matching decode captures.
[ -n "${CAPTURE_SIZES:-}" ] || CAPTURE_MAX=${CAPTURE_MAX:-$((SEQS > 512 ? SEQS : 512))}
COMPILATION_CONFIG="{\"cudagraph_mode\": \"${GRAPHS:-FULL_AND_PIECEWISE}\""
[ -n "${CAPTURE_SIZES:-}" ] && COMPILATION_CONFIG+=",\"cudagraph_capture_sizes\":$CAPTURE_SIZES"
[ -n "${CAPTURE_MAX:-}" ] && COMPILATION_CONFIG+=",\"max_cudagraph_capture_size\":$CAPTURE_MAX"
COMPILATION_CONFIG+="}"
# Node-local student export (coordinator, Nov 9; opt-in OPD_LOCAL_EXPORT=1): one NFS read per node under a flock into
# /tmp/opd-export/<listing md5>, then every GPU's server loads locally (v5c: 36 engines read 48 GB from NFS at once,
# ~38 s). Keyed by the export's file list + sizes + mtimes; the copy is size-verified before use, else NFS is used.
if [[ ${OPD_LOCAL_EXPORT:-0} == 1 ]]; then
  _key=$(cd "$EXPORT" && find . -type f -printf '%P %s %T@\n' | sort | md5sum | cut -c1-16)
  _local=${OPD_LOCAL_EXPORT_ROOT:-/tmp/opd-export}/$_key
  mkdir -p "$(dirname "$_local")"
  if (
    flock -x 7
    if [[ ! -f $_local/.complete ]]; then
      rm -rf "$_local.tmp" && mkdir -p "$_local.tmp" && rsync -a "$EXPORT/" "$_local.tmp/" || exit 1
      [[ $(cd "$EXPORT" && find . -type f -printf '%P %s\n' | sort | md5sum) == \
         $(cd "$_local.tmp" && find . -type f -printf '%P %s\n' | sort | md5sum) ]] || { echo "local export size mismatch"; exit 1; }
      rm -rf "$_local" && mv "$_local.tmp" "$_local" && touch "$_local/.complete"
    fi
  ) 7>"$_local.lock"; then
    echo "LOCAL EXPORT $EXPORT -> $_local"; EXPORT=$_local
  else
    echo "LOCAL EXPORT failed; loading from $EXPORT"
  fi
fi
echo "GPU $CUDA_VISIBLE_DEVICES CPUSET=$CPUSET taskset=${NO_TASKSET:-0} threads=$OMP_NUM_THREADS compilation=$COMPILATION_CONFIG"
opd_server_command "${PIN[@]}" uv run --no-project --python "$VLLM_VENV" vllm serve "${EXPORT:?}" --port "$PORT" --host 0.0.0.0 --served-model-name student \
  --attention-backend TRITON_ATTN --max-model-len "$MAX_LEN" --max-num-seqs "$SEQS" \
  --max-num-batched-tokens "${BATCHED:-16384}" --gpu-memory-utilization "${MEM_UTIL:-0.88}" $([ "${PREFIX:-1}" = 1 ] && echo --enable-prefix-caching || echo --no-enable-prefix-caching) \
  --generation-config vllm --enable-scale-out --weight-transfer-config '{"backend": "nccl"}' \
  --compilation-config "$COMPILATION_CONFIG" ${EXTRA_ARGS:-} &
PID=$!
_launch_seconds=$SECONDS
echo "PRECOMPILED launch role=student utc=$(date -u +%FT%TZ)"
trap 'kill "$PID" 2>/dev/null || true; wait "$PID" 2>/dev/null || true; opd_harvest' EXIT
trap 'exit 143' TERM
trap 'exit 130' INT
for _ in $(seq 1 720); do
  if curl -sf "http://127.0.0.1:$PORT/health" >/dev/null; then
    if [[ ${STRICT_PRECOMPILED:-0} == 1 && -s ${OPD_PRECOMPILED_EVENTS:-/dev/null} ]]; then
      echo 'ERROR PRECOMPILED compilation detected before health; refusing to publish URL'; exit 86
    fi
    echo "PRECOMPILED health role=student elapsed_s=$((SECONDS - _launch_seconds)) utc=$(date -u +%FT%TZ)"
    [ -n "${URLS:-}" ] && echo "http://$(hostname -i | awk '{print $1}'):$PORT" >> "$URLS"
    echo "student engine up on GPU $CUDA_VISIBLE_DEVICES port $PORT"; wait $PID; exit $?
  fi
  kill -0 $PID 2>/dev/null || { echo "student engine died"; exit 1; }
  sleep 5
done
echo "student engine not healthy after 1 h"; kill $PID; exit 1
