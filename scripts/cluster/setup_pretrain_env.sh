#!/usr/bin/env bash
# Build the GB300 pretraining venv ($OHARA_AR/venv-pretrain) from the aarch64 lock.
#
#   bash scripts/cluster/setup_pretrain_env.sh            # base env (run on a compute node)
#   INSTALL_TE=1 bash scripts/cluster/setup_pretrain_env.sh   # + Transformer Engine (source build)
#   bash scripts/cluster/setup_pretrain_env.sh --lock     # re-resolve requirements-pretrain.txt
#                                                         # (any host; cross-resolves aarch64)
# Submit from the login node (uv is not on its PATH):
#   sbatch -p main -w worker-16 -c 32 --gres=gpu:0 -t 1:00:00 -o $OHARA_AR/logs/setup-%j.out \
#     --wrap "bash $OHARA_AR/ohara/scripts/cluster/setup_pretrain_env.sh"
set -euo pipefail
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
REPO=$(cd "$HERE/../.." && pwd)
PY=3.12

if [[ "${1:-}" == --lock ]]; then
  # --no-config: the repo's [tool.uv] constraint pins torch==2.10 for the local env.
  uv pip compile --no-config "$HERE/requirements-pretrain.in" \
    --python-platform aarch64-manylinux_2_28 --python-version $PY \
    -o "$HERE/requirements-pretrain.txt" --no-header
  exit 0
fi

. "$HERE/env_pretrain.sh"
unset UV_PYTHON VIRTUAL_ENV  # the venv may not exist yet
cd "$REPO"
uv python install $PY
[[ -x "$PRETRAIN_VENV/bin/python" ]] || uv venv --no-config --python $PY "$PRETRAIN_VENV"
# Exact pins; --no-config so the repo's torch==2.10 constraint does not apply. `install -r`
# (not `pip sync`) so re-running does not uninstall the optional TE packages.
uv pip install --no-config --python "$PRETRAIN_VENV/bin/python" -r "$HERE/requirements-pretrain.txt"
# The repo itself, editable, without re-resolving its deps.
uv pip install --no-config --python "$PRETRAIN_VENV/bin/python" --no-deps -e "$REPO"

# Keep a copy of the torchao nightly wheel: nightly indexes get pruned.
mkdir -p "$OHARA_AR/wheels"
AO_URL=$(grep -o 'https://download.pytorch.org/whl/nightly/[^ ]*torchao[^ ]*\.whl' "$HERE/requirements-pretrain.txt")
AO_FILE=$OHARA_AR/wheels/$(basename "${AO_URL//%2B/+}")
[[ -f "$AO_FILE" ]] || curl -sSfL -o "$AO_FILE" "$AO_URL" || echo "warn: could not mirror $AO_URL"

if [[ "${INSTALL_TE:-0}" == 1 ]]; then
  # transformer-engine-cu13 ships an aarch64 binary; the torch extension is sdist-only and
  # is compiled here against the venv's torch with the host CUDA toolkit (nvcc 13.4).
  TE_VER=${TE_VER:-2.20.2}
  SP=$("$PRETRAIN_VENV/bin/python" -c "import site; print(site.getsitepackages()[0])")
  export NVTE_FRAMEWORK=pytorch
  export NVTE_CUDA_ARCHS=${NVTE_CUDA_ARCHS:-"100;103"}
  export MAX_JOBS=${MAX_JOBS:-$(nproc)}
  export NVTE_BUILD_THREADS_PER_JOB=${NVTE_BUILD_THREADS_PER_JOB:-2}
  export CUDNN_PATH=$SP/nvidia/cudnn
  export CPLUS_INCLUDE_PATH=$SP/nvidia/cudnn/include${CPLUS_INCLUDE_PATH:+:$CPLUS_INCLUDE_PATH}
  uv pip install --no-config --python "$PRETRAIN_VENV/bin/python" \
    "transformer-engine==$TE_VER" "transformer-engine-cu13==$TE_VER" pydantic importlib-metadata \
    pybind11 ninja setuptools wheel
  time uv pip install --no-config --python "$PRETRAIN_VENV/bin/python" --no-build-isolation \
    "transformer-engine-torch==$TE_VER"
fi

"$PRETRAIN_VENV/bin/python" - <<'EOF'
import importlib.metadata as md
for p in ["torch", "triton", "torchao", "liger-kernel", "flash-attn-4", "quack-kernels",
          "nvidia-cutlass-dsl", "nvidia-nccl-cu13", "nvidia-cudnn-cu13", "nvidia-cublas",
          "flash-linear-attention", "huggingface-hub", "hf-xet", "safetensors", "lm-eval",
          "transformers", "transformer-engine-torch", "transformer-engine-cu13"]:
    try:
        print(f"{p:26s} {md.version(p)}")
    except md.PackageNotFoundError:
        print(f"{p:26s} (not installed)")
import torch
print("torch.version.cuda", torch.version.cuda, "nccl", torch.cuda.nccl.version(),
      "cudnn", torch.backends.cudnn.version(), "archs", torch.cuda.get_arch_list())
EOF
