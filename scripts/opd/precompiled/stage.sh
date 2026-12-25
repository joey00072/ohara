#!/usr/bin/env bash
# Sourced by serve_student/teacher; no Python may run on login-1.
_PRECOMPILED_TOOLS=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
opd_cache_env() {
  local root=$1
  export FLASHINFER_WORKSPACE_BASE=$root/flashinfer
  export FLASHINFER_CUBIN_DIR=$root/flashinfer/.cache/flashinfer/cubins
  export VLLM_CACHE_ROOT=$root/vllm TRITON_CACHE_DIR=$root/triton
  export TORCHINDUCTOR_CACHE_DIR=$root/inductor CUTE_DSL_CACHE_DIR=$root/cute_dsl
  export QUACK_CACHE_DIR=$root/quack QUACK_HOME=$root/xdg/quack-home
  export XDG_CACHE_HOME=$root/xdg CUDA_CACHE_PATH=$root/cuda
  export TVM_FFI_CACHE_DIR=$root/xdg/tvm-ffi TORCH_EXTENSIONS_DIR=$root/xdg/torch_extensions
}
opd_sidecar_dirs() {
  # $1 = staged <dest>/<role>, $2 = strict (1/0). Directories only; payload files stay read-only (md5-verified).
  # Strict: the lock-taking caches. Non-strict: EVERY cache dir, so a rare miss compiles into this node-local copy.
  # (No unquoted globs: 1108d1-v non-strict job 5085 died because `for c in $caches` with caches='*' expanded
  # to the CWD's filenames and triton/ stayed read-only -> PermissionError on the first Triton miss.)
  local root=$1 strict=$2 c
  if [[ $strict == 1 ]]; then
    for c in quack flashinfer triton xdg; do
      [[ -d $root/$c ]] && find "$root/$c" -type d -exec chmod u+w {} +
    done
  else
    find "$root" -type d -exec chmod u+w {} +
  fi
  return 0
}
opd_cache_prepare() {
  local role=$1 expected_pin=$2 default_bundle=$3 node bundle dest arch digest
  node=${SLURMD_NODENAME:-$(hostname -s)}
  # Explicit build mode is ONLY for an allocated, isolated warmup job.
  if [[ -n ${PRECOMPILED_BUILD_ROOT:-} ]]; then
    [[ ${BUNDLE:-none} == none ]] || { echo 'ERROR build mode requires BUNDLE=none'; return 1; }
    opd_cache_env "$PRECOMPILED_BUILD_ROOT/$role"
    mkdir -p "$FLASHINFER_WORKSPACE_BASE" "$FLASHINFER_CUBIN_DIR" "$VLLM_CACHE_ROOT" "$TRITON_CACHE_DIR" \
      "$TORCHINDUCTOR_CACHE_DIR" "$CUTE_DSL_CACHE_DIR" "$QUACK_CACHE_DIR" "$QUACK_HOME" "$CUDA_CACHE_PATH" \
      "$TVM_FFI_CACHE_DIR" "$TORCH_EXTENSIONS_DIR"
    echo "PRECOMPILED BUILD role=$role root=$PRECOMPILED_BUILD_ROOT"
    return
  fi
  bundle=${BUNDLE:-$default_bundle}
  # Unspecified absent defaults preserve the O-D14 fallback. Explicit paths fail closed.
  local explicit_role_bundle
  if [[ $role == student ]]; then explicit_role_bundle=${STUDENT_PRECOMPILED_BUNDLE:-};
  else explicit_role_bundle=${TEACHER_PRECOMPILED_BUNDLE:-}; fi
  # Opt-in only (O-D17): without an explicit BUNDLE / <ROLE>_PRECOMPILED_BUNDLE, never stage a bundle just because it
  # exists on disk (v3 5057 silently staged the unvalidated harvested 1108d with strict=1 and every engine died).
  if [[ -z ${BUNDLE:-} && -z $explicit_role_bundle ]]; then bundle=none; fi
  if [[ $bundle == none ]]; then
    export TRITON_CACHE_DIR=$O/opd/cache/$node/triton VLLM_CACHE_ROOT=$O/opd/cache/$node/vllm \
      CUTE_DSL_CACHE_DIR=$O/opd/cache/$node/cute_dsl
    mkdir -p "$TRITON_CACHE_DIR" "$VLLM_CACHE_ROOT" "$CUTE_DSL_CACHE_DIR"
    local fi=${FLASHINFER_LOCAL:-/tmp/opd-flashinfer}/$node/gpu${GPU:-0}
    if [[ ! -d $fi/.cache/flashinfer ]]; then
      mkdir -p "$fi/.cache/flashinfer"
      rsync -a --exclude='*.lock' "${FLASHINFER_SEED:-/home/shubham/.cache/flashinfer}/" "$fi/.cache/flashinfer/"
    fi
    export FLASHINFER_WORKSPACE_BASE=$fi
    echo 'PRECOMPILED BUNDLE=none (O-D14 fallback; runtime compilation is permitted)'
    return
  fi
  arch=$(nvidia-smi -i "${GPU:-0}" --query-gpu=compute_cap --format=csv,noheader | head -1 | tr -d '.[:space:]')
  [[ -f $bundle/MANIFEST ]] || { echo "ERROR PRECOMPILED missing MANIFEST: $bundle"; return 1; }
  digest=$(md5sum "$bundle/MANIFEST" | cut -d' ' -f1)
  dest=${PRECOMPILED_LOCAL:-/tmp/opd-precompiled}/$(basename "$bundle")/$role/gpu${GPU:-0}
  local seed=$(dirname "$dest")/.seed-$digest
  mkdir -p "$(dirname "$dest")"
  # Only the first server on a node scans/copies NFS. The seed and each GPU
  # payload are verified independently and immutable; locks are sidecars.
  (
    flock -x 8
    if [[ ! -d $seed ]]; then
      uv run --no-project --python "$VLLM_VENV" python "$_PRECOMPILED_TOOLS/bundle.py" verify "$bundle" \
        --role "$role" --pin "$expected_pin" --runtime-versions --gpu-arch "sm_$arch" || exit 1
      local seed_temp=$seed.staging.$$
      mkdir "$seed_temp"
      rsync -a --exclude='*.lock' "$bundle/" "$seed_temp/" || exit 1
      chmod -R a-w "$seed_temp"
      uv run --no-project --python "$VLLM_VENV" python "$_PRECOMPILED_TOOLS/bundle.py" verify "$seed_temp" \
        --role "$role" --pin "$expected_pin" || exit 1
      mv "$seed_temp" "$seed"
    fi
  ) 8>"$seed.stage.lock" || return 1
  uv run --no-project --python "$VLLM_VENV" python "$_PRECOMPILED_TOOLS/bundle.py" verify "$seed" \
    --role "$role" --pin "$expected_pin" --runtime-versions --gpu-arch "sm_$arch" || return 1
  # Serialize only stage/reuse of the SAME GPU's copy, never other servers.
  (
    flock -x 9
    local strict=${STRICT_PRECOMPILED:-1} extra=
    [[ $strict == 1 ]] || extra=--local-extra
    stage_fresh() {
      local temp=$dest.staging.$$
      mkdir "$temp"
      rsync -a --exclude='*.lock' "$seed/" "$temp/" || return 1
      chmod -R a-w "$temp"
      uv run --no-project --python "$VLLM_VENV" python "$_PRECOMPILED_TOOLS/bundle.py" verify "$temp" \
        --role "$role" --pin "$expected_pin" || return 1
      mv "$temp" "$dest"
    }
    discard() {  # non-strict only: the node-local copy is a cache, the verified node seed is the source of truth
      echo "PRECOMPILED re-staging $dest from the node seed ($1)"
      chmod -R u+w "$dest" 2>/dev/null; rm -rf "$dest"
    }
    # Writable sidecars for locks (README): quack opens <sha>.lock O_CREAT|O_RDONLY even on a cache hit and only
    # catches RuntimeError, so a read-only dir turns every hit into a CuTeDSL compile (vLLM agent, 1108d-v strict
    # failure). Directories of lock-taking caches become user-writable; payload files stay read-only, md5-verified.
    # Non-strict (STRICT_PRECOMPILED=0, coordinator Nov 9): a rare miss compiles once INTO this node-local copy
    # (every cache dir writable), and later restarts accept those extra files. Runtime code may also MUTATE the copy
    # (FlashInfer's TRT-LLM export replaces a materialized dir with a symlink, v5e 5127/5129), so a non-strict copy
    # that no longer verifies is discarded and re-staged from the node seed instead of failing the server.
    check() {
      opd_sidecar_dirs "$dest/$role" "$strict"
      chmod u+w "$dest" "$dest/$role" 2>/dev/null || true
      uv run --no-project --python "$VLLM_VENV" python "$_PRECOMPILED_TOOLS/bundle.py" verify "$dest" \
        --role "$role" --pin "$expected_pin" --sidecars $extra
    }
    if [[ -e $dest && $(md5sum "$dest/MANIFEST" 2>/dev/null | cut -d' ' -f1) != "$digest" ]]; then
      [[ $strict == 1 ]] && { echo "ERROR PRECOMPILED stale local bundle: $dest (use a new bundle ID)"; exit 1; }
      discard "MANIFEST differs"
    fi
    [[ -e $dest ]] || stage_fresh || exit 1
    if ! check; then
      [[ $strict == 1 ]] && exit 1
      discard "verify failed"
      stage_fresh && check || exit 1
    fi
  ) 9>"$dest.stage.lock" || return 1
  opd_cache_env "$dest/$role"
  export OPD_PRECOMPILED_ACTIVE=1 STRICT_PRECOMPILED=${STRICT_PRECOMPILED:-1}
  export OPD_PRECOMPILED_RUNTIME=$dest.runtime
  mkdir -p "$OPD_PRECOMPILED_RUNTIME"
  export OPD_PRECOMPILED_EVENTS=$OPD_PRECOMPILED_RUNTIME/compile-events.${SLURM_JOB_ID:-local}.$$.log
  : > "$OPD_PRECOMPILED_EVENTS"
  export FLASHINFER_NO_DOWNLOAD=1
  # Strict forbids every JIT; non-strict lets a miss compile once into the node-local copy (all caches point there).
  if [[ $STRICT_PRECOMPILED == 1 ]]; then export FLASHINFER_DISABLE_JIT=1 CUDA_DISABLE_PTX_JIT=1 CUDA_DISABLE_JIT=1
  else unset FLASHINFER_DISABLE_JIT CUDA_DISABLE_PTX_JIT CUDA_DISABLE_JIT; fi
  export PYTHONDONTWRITEBYTECODE=1
  export PYTHONPATH=$_PRECOMPILED_TOOLS${PYTHONPATH:+:$PYTHONPATH}
  export OPD_PRECOMPILED_BUNDLE=$bundle
  echo "PRECOMPILED role=$role bundle=$bundle local=$dest MANIFEST.md5=$digest strict=$STRICT_PRECOMPILED"
}
opd_harvest() {
  # EXIT-trap helper, after the engine has exited and still inside the job (the staged copy is in the job's /tmp):
  # copy non-MANIFEST cache files (non-strict runtime misses) to the shared inbox so the bundle converges. Uses the
  # frozen copy in $O/opd/precompiled/tools, never the vLLM agent's live code_dev tree. Never fails the caller.
  [[ ${OPD_PRECOMPILED_ACTIVE:-0} == 1 && ${STRICT_PRECOMPILED:-1} == 0 && -n ${OPD_PRECOMPILED_BUNDLE:-} ]] || return 0
  local tools=${OPD_HARVEST_TOOLS:-/data/users/shubham/ohara-ar/opd/precompiled/tools}
  [[ -f $tools/harvest_misses.sh ]] || { echo "harvest: $tools/harvest_misses.sh missing"; return 0; }
  timeout "${OPD_HARVEST_TIMEOUT:-120}" bash "$tools/harvest_misses.sh" "$OPD_PRECOMPILED_BUNDLE" || true
  return 0
}
opd_server_command() {
  # Monitor even fallback servers; strict enforcement applies only with a bundle.
  exec uv run --no-project --python "$VLLM_VENV" python "$_PRECOMPILED_TOOLS/supervise.py" -- "$@"
}
