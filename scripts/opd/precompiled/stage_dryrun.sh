#!/usr/bin/env bash
# Stage-only dry run (coordinator, Nov 9): before any restart that changes staging tools or bundles, run the NEW
# stage.sh against CLONES of this node's existing node-local copies (the state a restart would reuse), per GPU, then
# exit. Never touches the live copies (a non-strict verify failure now discards + re-stages, which would break a
# running server). Run on one engine node and one teacher node of the live job, from login-1 via:
#   srun --overlap --jobid <job> -w <node> -N1 -n1 bash <ohara snapshot>/scripts/opd/precompiled/stage_dryrun.sh \
#        <role student|teacher> <published bundle root> <expected pin>
# Env as for the serve scripts: VLLM_VENV (or VENV_TAG), STRICT_PRECOMPILED (default 0). Exit 0 = every GPU staged.
set -uo pipefail
role=${1:?role}; bundle=${2:?bundle root}; pin=${3:?expected pin}
O=${OHARA_AR:-/data/users/shubham/ohara-ar}
export VLLM_VENV=${VLLM_VENV:-$O/opd/venv-vllm-${VENV_TAG:-1108a-aot}}
export PATH=$VLLM_VENV/bin:/data/users/shubham/.local/bin:$PATH STRICT_PRECOMPILED=${STRICT_PRECOMPILED:-0}
live=${PRECOMPILED_LOCAL:-/tmp/opd-precompiled}/$(basename "$bundle")/$role
scratch=$(mktemp -d /tmp/opd-stage-dryrun.XXXXXX)
trap 'chmod -R u+w "$scratch" 2>/dev/null; rm -rf "$scratch"' EXIT
mkdir -p "$scratch/$(basename "$bundle")/$role"
if [[ -d $live ]]; then  # clone seed + per-GPU copies (hardlinks would share inodes with the live copy: use cp -a)
  for entry in "$live"/.seed-* "$live"/gpu[0-9]; do
    [[ -d $entry ]] && cp -a "$entry" "$scratch/$(basename "$bundle")/$role/"
  done
  echo "dryrun: cloned $(ls "$scratch/$(basename "$bundle")/$role" | tr '\n' ' ')from $live"
else
  echo "dryrun: no live copies under $live (fresh-stage path only)"
fi
. "$(dirname "${BASH_SOURCE[0]}")/stage.sh"
fail=0
for g in 0 1 2 3; do
  if ( GPU=$g PRECOMPILED_LOCAL=$scratch BUNDLE=$bundle opd_cache_prepare "$role" "$pin" "$bundle" ) \
       > "$scratch/gpu$g.log" 2>&1; then
    echo "dryrun $(hostname -s) $role gpu$g OK: $(grep -E 're-staging|PRECOMPILED role' "$scratch/gpu$g.log" | cut -c1-160 | tr '\n' ' ')"
  else
    fail=1; echo "dryrun $(hostname -s) $role gpu$g FAILED:"; tail -5 "$scratch/gpu$g.log"
  fi
done
exit $fail
