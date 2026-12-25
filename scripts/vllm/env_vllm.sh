# Source in vLLM jobs:  . <repo>/scripts/vllm/env_vllm.sh
# Selects the separate vLLM venv ($OHARA_AR/venv-vllm: vllm 0.33.0, torch 2.14 / CUDA 13), installs
# the ohara_vllm plugin into it (editable, entry point vllm.general_plugins) and puts the repo copy
# on PYTHONPATH. Never touches venv-pretrain.
export OHARA_AR=${OHARA_AR:-/data/users/shubham/ohara-ar}
export PATH=/data/users/shubham/.local/bin:$PATH
export VLLM_VENV=${VLLM_VENV:-$OHARA_AR/venv-vllm}
export UV_CACHE_DIR=$OHARA_AR/uv-cache-vllm UV_PYTHON_INSTALL_DIR=$OHARA_AR/uv-python UV_LINK_MODE=copy
export HF_HOME=${HF_HOME:-$OHARA_AR/hf} HF_HUB_OFFLINE=${HF_HUB_OFFLINE:-1}
_repo=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
# The plugin and the ohara package always come from THIS tree (a pin or the live copy): its scripts/vllm is
# first on sys.path, ahead of whichever tree the venv's editable install points at (the entry point only
# names the module).
export PYTHONPATH=$_repo/scripts/vllm:$_repo${PYTHONPATH:+:$PYTHONPATH}
export PYTHONUNBUFFERED=1
_node=${SLURMD_NODENAME:-$(hostname -s)}
export TRITON_CACHE_DIR=$OHARA_AR/vllm/cache/$_node/triton
export VLLM_CACHE_ROOT=$OHARA_AR/vllm/cache/$_node/vllm
export CUTE_DSL_CACHE_DIR=$OHARA_AR/vllm/cache/$_node/cute_dsl
mkdir -p "$TRITON_CACHE_DIR" "$VLLM_CACHE_ROOT" "$CUTE_DSL_CACHE_DIR"
# Same cuDNN fix as env_pretrain.sh: the image's system cuDNN on LD_LIBRARY_PATH mixes with the wheel's.
_nv=$VLLM_VENV/lib/python3.12/site-packages/nvidia
for _d in cudnn/lib cu13/lib nccl/lib cusparselt/lib nvshmem/lib; do
  [ -d "$_nv/$_d" ] && export LD_LIBRARY_PATH=$_nv/$_d${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}
done
export CUDA_HOME=${CUDA_HOME:-/usr/local/cuda}
export TRITON_DEFAULT_FP_FUSION=${TRITON_DEFAULT_FP_FUSION:-1}
if ! "$VLLM_VENV/bin/python" -c "import ohara_vllm" 2>/dev/null; then
  VIRTUAL_ENV=$VLLM_VENV uv pip install --no-deps -e "$_repo/scripts/vllm" >/dev/null
fi
unset _repo _node _nv _d
# Breakable CUDA graphs: captured per token count, with the plugin's G/P/n-gram ops and vLLM attention
# as eager breaks (what vLLM uses for DeepseekV41). Requires cudagraph_mode PIECEWISE (not enforce_eager).
export VLLM_USE_BREAKABLE_CUDAGRAPH=${VLLM_USE_BREAKABLE_CUDAGRAPH:-1}
