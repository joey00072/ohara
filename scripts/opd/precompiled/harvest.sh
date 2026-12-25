#!/usr/bin/env bash
# Run ONLY on a worker, via srun --overlap or an allocated build job.
# Reads live caches; writes exclusively to the NEW output bundle directory.
set -euo pipefail
export PATH=/data/users/shubham/.local/bin:$PATH
out=${1:?new bundle directory}; role=${2:?student or teacher}; pin=${3:?pin}
O=${OHARA_AR:-/data/users/shubham/ohara-ar}
node=${SLURMD_NODENAME:-$(hostname -s)}
[[ $role == student || $role == teacher ]] || exit 2
[[ ! -e $out ]] || { echo "ERROR harvest output already exists: $out"; exit 2; }
mkdir -p "$out/$role"
for c in flashinfer vllm triton inductor cute_dsl quack xdg cuda; do mkdir -p "$out/$role/$c"; done
copy() {
  [[ -d $1 ]] || { echo "harvest absent optional source: $1"; return 0; }
  # Dereference cache symlinks so a published bundle never reads old writable trees.
  # First source wins on collisions. These are snapshots, not certified warmups.
  rsync -aL --ignore-existing --exclude='*.lock' --exclude='*.tmp' --exclude='__pycache__' \
    "$1/" "$out/$role/$2/"
}
for gpu in 0 1 2 3; do
  copy "/tmp/opd-flashinfer/$node/gpu$gpu" flashinfer
done
for c in triton vllm cute_dsl; do copy "$O/opd/cache/$node/$c" "$c"; done
copy "/tmp/torchinductor_$(id -un)" inductor
copy "/tmp/$(id -un)/quack_cache" quack
copy "$HOME/.quack/cache" quack
copy "$HOME/.cache/nvidia/ComputeCache" cuda
copy "$HOME/.cache/tvm-ffi" xdg/tvm-ffi
copy "$HOME/.cache/torch_extensions" xdg/torch_extensions
# Older quack autotuning database is distinct from its compiled-object cache.
if [[ -d $HOME/.quack ]]; then
  mkdir -p "$out/$role/xdg/quack-home"
  rsync -aL --exclude='cache/' --exclude='*.lock' "$HOME/.quack/" "$out/$role/xdg/quack-home/"
fi
VLLM_VENV=${VLLM_VENV:-$O/opd/venv-vllm-1108a}
uv run --no-project --python "$VLLM_VENV" python "$(dirname "$0")/bundle.py" finalize "$out" \
  --pin "$pin" --role "$role" --build-job "${SLURM_JOB_ID:-unknown} $node; harvested live 5032"
chmod -R a-w "$out"
uv run --no-project --python "$VLLM_VENV" python "$(dirname "$0")/bundle.py" verify "$out" --role "$role" --pin "$pin"
