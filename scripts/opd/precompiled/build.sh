#!/usr/bin/env bash
# Run inside a dedicated GPU allocation. Does not submit jobs or touch venvs.
# Usage: build.sh ROOT student 1108e /snapshot/scripts/opd/serve_student.sh
# Set EXPORT/MODEL, GPU, PORT and all production serving flags in the environment.
set -euo pipefail
export PATH=/data/users/shubham/.local/bin:$PATH
root=${1:?new build root}; role=${2:?role}; pin=${3:?pin}; serve=${4:?serve script}
[[ -n ${SLURM_JOB_ID:-} && ${SLURMD_NODENAME:-} != login* ]] || {
  echo 'ERROR precompiled build requires a worker GPU allocation'; exit 2;
}
[[ ! -e $root && $role =~ ^(student|teacher)$ ]] || exit 2
mkdir -p "$root"
root=$(cd "$root" && pwd)
export PRECOMPILED_BUILD_ROOT=$root BUNDLE=none
[[ $role != student ]] || export PIN_TAG=$pin
export MAX_LEN=${MAX_LEN:-32768}
# Production script creates every component under this private root.
PORT=${PORT:-8100}; export PORT
GPU=${GPU:-0}; export GPU
mkdir -p "$root/$role/xdg"
printf 'role=%s\npin=%s\nSEQS=%s\nMAX_LEN=%s\nBATCHED=%s\nCAPTURE_SIZES=%s\nCAPTURE_MAX=%s\nWARMUP_CAPTURE_SIZES=%s\nGRAPHS=%s\nPREFIX=%s\nPREFIX_CACHE=%s\n' \
  "$role" "$pin" "${SEQS:?set production SEQS}" "${MAX_LEN:-32768}" "${BATCHED:-default}" \
  "${CAPTURE_SIZES:-auto}" "${CAPTURE_MAX:-auto}" "${WARMUP_CAPTURE_SIZES:?set actual expanded capture sizes}" \
  "${GRAPHS:-FULL_AND_PIECEWISE}" "${PREFIX:-default}" "${PREFIX_CACHE:-default}" \
  > "$root/$role/xdg/BUILD_CONFIG.txt"
VLLM_VENV=${VLLM_VENV:-/data/users/shubham/ohara-ar/opd/venv-vllm-1108a}; export VLLM_VENV
bash "$serve" > "$root.build.log" 2>&1 &
pid=$!
trap 'kill "$pid" 2>/dev/null || true; wait "$pid" 2>/dev/null || true' EXIT
for ((i=0;i<720;i++)); do
  kill -0 "$pid" || { echo "ERROR build server died; see $root.build.log"; exit 1; }
  if curl -sf "http://127.0.0.1:$PORT/health" >/dev/null; then break; fi
  sleep 5
done
curl -sf "http://127.0.0.1:$PORT/health" >/dev/null
uv run --no-project --python "$VLLM_VENV" python "$(dirname "$0")/warmup.py" \
  --url "http://127.0.0.1:$PORT" --role "$role" --seqs "${SEQS:?set exact production SEQS}" \
  --max-len "${MAX_LEN:-32768}" --capture-sizes "${WARMUP_CAPTURE_SIZES:?set expanded production capture sizes}"
# Caller supplies a real OPD replay command in a shell file, without eval.
if [[ -n ${PRECOMPILED_REPLAY_SCRIPT:-} ]]; then bash "$PRECOMPILED_REPLAY_SCRIPT"; fi
kill "$pid"; wait "$pid" || true
trap - EXIT
find "$root" -type f -name '*.lock' -delete
uv run --no-project --python "$VLLM_VENV" python "$(dirname "$0")/bundle.py" finalize "$root" \
  --pin "$pin" --role "$role" --build-job "$SLURM_JOB_ID $SLURMD_NODENAME" --validation warmup-needs-restart-replay
chmod -R a-w "$root"
echo "Built $root. Acceptance still requires a clean STRICT_PRECOMPILED=1 restart and real replay."
