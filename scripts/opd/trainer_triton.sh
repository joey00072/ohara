#!/usr/bin/env bash
# Source after env_pretrain.sh, in the trainer role only. Default OFF.
_OPD_TRAINER_TRITON_TOOLS=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)

opd_trainer_triton_paths() {
  local node digest
  node=${SLURMD_NODENAME:-$(hostname -s)}
  export OPD_TRAINER_TRITON_NFS=${OPD_TRAINER_TRITON_NFS:-${TRITON_CACHE_DIR:-${OHARA_AR:-/data/users/shubham/ohara-ar}/cache-pretrain/$node/triton}}
  digest=$(printf '%s' "$OPD_TRAINER_TRITON_NFS" | sha256sum | cut -c1-16)
  export OPD_TRAINER_TRITON_LOCAL=${OPD_TRAINER_TRITON_ROOT:-/tmp/opd-trainer-triton}/$node-$digest
}

opd_trainer_triton_prepare() {
  [[ ${OPD_TRAINER_LOCAL_TRITON:-0} == 1 ]] || return 0
  opd_trainer_triton_paths
  # One seed per node/source cache, shared by every local rank. Fail closed if
  # seeding times out; never silently fall back to JIT on shared NFS.
  export OPD_TRAINER_TRITON_PYTHON=${TRAIN_VENV:-${PRETRAIN_VENV:?trainer venv required}}
  timeout -k 5 "${OPD_TRAINER_TRITON_SEED_TIMEOUT:-180}" \
    bash "$_OPD_TRAINER_TRITON_TOOLS/trainer_triton.sh" seed || return $?
  export TRITON_CACHE_DIR=$OPD_TRAINER_TRITON_LOCAL
  echo "trainer Triton local=$TRITON_CACHE_DIR seed=$OPD_TRAINER_TRITON_NFS"
}

opd_trainer_triton_harvest() {
  [[ ${OPD_TRAINER_LOCAL_TRITON:-0} == 1 ]] || return 0
  [[ -n ${OPD_TRAINER_TRITON_LOCAL:-} && -d $OPD_TRAINER_TRITON_LOCAL ]] || return 0
  PATH=/data/users/shubham/.local/bin:$PATH timeout -k 5 "${OPD_TRAINER_TRITON_HARVEST_TIMEOUT:-20}" \
    uv run --no-project --python "${TRAIN_VENV:-${PRETRAIN_VENV:-${OHARA_AR:-/data/users/shubham/ohara-ar}/opd/venv-primerl-train}}" \
    python "$_OPD_TRAINER_TRITON_TOOLS/trainer_triton.py" harvest \
    "$OPD_TRAINER_TRITON_LOCAL" "$OPD_TRAINER_TRITON_NFS" || true
  return 0
}

if [[ ${BASH_SOURCE[0]} == "$0" ]]; then
  case ${1:-} in
    seed)
      set -euo pipefail
      mkdir -p "$(dirname "$OPD_TRAINER_TRITON_LOCAL")"
      exec 9>"$OPD_TRAINER_TRITON_LOCAL.lock"
      flock -x 9
      [[ ! -f $OPD_TRAINER_TRITON_LOCAL/.seeded ]] || exit 0
      temp=$(mktemp -d "$OPD_TRAINER_TRITON_LOCAL.seed.XXXXXXXX")
      trap 'rm -rf "$temp"' EXIT
      mkdir -p "$OPD_TRAINER_TRITON_NFS"
      rsync -aL --timeout=60 --exclude='lock' --exclude='*.lock' --exclude='tmp.*' --exclude='.*' \
        "$OPD_TRAINER_TRITON_NFS/" "$temp/"
      uv run --no-project --python "$OPD_TRAINER_TRITON_PYTHON" python \
        "$_OPD_TRAINER_TRITON_TOOLS/trainer_triton.py" rebase "$temp" "$OPD_TRAINER_TRITON_LOCAL"
      touch "$temp/.seeded"
      mv -T "$temp" "$OPD_TRAINER_TRITON_LOCAL"
      ;;
    harvest)
      # Pre-cancel: run once on each TRAINER node inside the allocation's /tmp:
      # srun --overlap --jobid JOB -w TRAINER_NODES --ntasks-per-node=1 \
      #   bash OHARA_CODE/scripts/opd/trainer_triton.sh harvest
      # No scancel is performed. The helper is copy-only and always exits zero.
      export OPD_TRAINER_LOCAL_TRITON=1
      opd_trainer_triton_paths
      opd_trainer_triton_harvest
      ;;
    *) echo 'usage: trainer_triton.sh harvest' >&2 ;;
  esac
  exit 0
fi
