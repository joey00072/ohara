#!/bin/bash
# Collect a non-strict engine's locally compiled cache files (not in the bundle MANIFEST) into the shared inbox.
# Call from the serve script's EXIT trap, AFTER the engine process has exited (still inside the Slurm job: the
# staged copy lives in the job's private /tmp):
#   bash harvest_misses.sh <published bundle root> [inbox]
# Default inbox: $OHARA_AR/opd/precompiled/harvest/<bundle id>. Needs OPD_PRECOMPILED_RUNTIME (exported by
# stage.sh: <staged copy>.runtime) and VLLM_VENV. Never fails the caller (exit 0 on any error).
bundle=${1:?bundle root}
O=${OHARA_AR:-/data/users/shubham/ohara-ar}
inbox=${2:-$O/opd/precompiled/harvest/$(basename "$bundle")}
staged=${OPD_PRECOMPILED_RUNTIME%.runtime}
[[ -n ${OPD_PRECOMPILED_RUNTIME:-} && -d $staged && -f $bundle/MANIFEST ]] || { echo "harvest: nothing to do"; exit 0; }
mkdir -p "$inbox" || exit 0
PATH=/data/users/shubham/.local/bin:$PATH uv run --no-project --python "${VLLM_VENV:?}" python \
  "$(dirname "${BASH_SOURCE[0]}")/harvest_misses.py" collect --staged "$staged" --bundle "$bundle" --inbox "$inbox" || true
exit 0
