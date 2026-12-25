#!/bin/bash
#SBATCH -J vllm-finval -p main -N 1 -n 1 --gres=gpu:4 --exclusive --time=02:00:00
#SBATCH -o /data/users/shubham/ohara-ar/vllm/logs/finval-%j.log
# Finalize an existing (pre-MANIFEST) build root with OPD's bundle.py, then run validate_bundle.sbatch on it.
#   BUNDLE_ROOT=... PIN=... ROLE=... [validate_bundle env] sbatch -w worker-10 finalize_validate.sbatch
set -uo pipefail
O=/data/users/shubham/ohara-ar
C=${TOOLS:-$O/vllm/code_dev}
export PATH=/data/users/shubham/.local/bin:$PATH
PY=(uv run --no-project --python "${VLLM_VENV:?}" python)
if [ ! -f $BUNDLE_ROOT/MANIFEST ]; then
  find $BUNDLE_ROOT -type f -name '*.lock' -delete
  "${PY[@]}" $C/scripts/opd/precompiled/bundle.py finalize $BUNDLE_ROOT --pin $PIN --role ${ROLE:?} \
    --build-job "${BUILD_JOB:-unknown} worker-10; finalized by $SLURM_JOB_ID" --validation warmup-needs-restart-replay || exit 1
  chmod -R a-w $BUNDLE_ROOT
fi
"${PY[@]}" $C/scripts/opd/precompiled/bundle.py verify $BUNDLE_ROOT --role $ROLE --pin $PIN || exit 1
bash $C/scripts/vllm/validate_bundle.sbatch
