#!/usr/bin/env bash
# Pre-cancel harvest (coordinator, Nov 9): copy every live staged GPU copy's runtime-compiled cache files (non-MANIFEST)
# to the shared inbox BEFORE scancel, because Slurm's KillWait (~30 s) is too short for the EXIT-trap harvest.
# Copy-only, safe while vLLM runs. Run on every engine node from login-1 (no Python there; srun runs it on workers):
#   srun --overlap --jobid <job> -w <engine nodes> --ntasks-per-node=1 \
#     bash $O/opd/precompiled/tools/harvest_live.sh <published bundle root> [role]
# Then scancel; the EXIT-trap harvest becomes a best-effort top-up. Always exits 0.
bundle=${1:?published bundle root}
role=${2:-student}
O=${OHARA_AR:-/data/users/shubham/ohara-ar}
tools=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
export VLLM_VENV=${VLLM_VENV:-$O/opd/venv-vllm-${VENV_TAG:-1108a-aot}}
local_root=${PRECOMPILED_LOCAL:-/tmp/opd-precompiled}/$(basename "$bundle")/$role
n=0
for dest in "$local_root"/gpu[0-9]*; do
  [[ -d $dest && ! $dest == *.staging.* && ! $dest == *.runtime ]] || continue
  OPD_PRECOMPILED_RUNTIME=$dest.runtime timeout "${OPD_HARVEST_TIMEOUT:-300}" \
    bash "$tools/harvest_misses.sh" "$bundle" || true
  n=$((n + 1))
done
echo "harvest_live $(hostname -s): $n staged copies under $local_root"
exit 0
