# Source in every pretraining job:  . <repo>/scripts/cluster/env_pretrain.sh
# Selects the GB300 pretraining venv (torch 2.15 / CUDA 13.2, see docs/pretrain/env.md),
# per-node compile caches, and NCCL settings for the NVL72 (MNNVL) domain.
# It never touches the older $OHARA_AR/venv used by other jobs.
export OHARA_AR=${OHARA_AR:-/data/users/shubham/ohara-ar}
export PATH=/data/users/shubham/.local/bin:$PATH
export PRETRAIN_VENV=${PRETRAIN_VENV:-$OHARA_AR/venv-pretrain}
export UV_PROJECT_ENVIRONMENT=$PRETRAIN_VENV
export UV_CACHE_DIR=${UV_CACHE_DIR:-$OHARA_AR/uv-cache-pretrain}
export UV_PYTHON_INSTALL_DIR=$OHARA_AR/uv-python
export UV_LINK_MODE=copy
# The venv is built from scripts/cluster/requirements-pretrain.txt, not from uv.lock (which
# pins torch 2.10). Never let `uv run` re-sync it.
export UV_NO_SYNC=1
# The repo .python-version says 3.11 (old env); the pretraining venv is 3.12.
export UV_PYTHON=$PRETRAIN_VENV/bin/python
export VIRTUAL_ENV=$PRETRAIN_VENV

export HF_HOME=${HF_HOME:-$OHARA_AR/hf}
export HF_XET_HIGH_PERFORMANCE=1
export WANDB_MODE=${WANDB_MODE:-disabled}
export PYTHONUNBUFFERED=1

# Compile caches: per node (NFS + concurrent writers from several nodes gives stale handles).
_node=${SLURMD_NODENAME:-$(hostname -s)}
export TRITON_CACHE_DIR=$OHARA_AR/cache-pretrain/$_node/triton
export TORCHINDUCTOR_CACHE_DIR=$OHARA_AR/cache-pretrain/$_node/inductor
export CUTE_DSL_CACHE_DIR=$OHARA_AR/cache-pretrain/$_node/cute_dsl
mkdir -p "$TRITON_CACHE_DIR" "$TORCHINDUCTOR_CACHE_DIR" "$CUTE_DSL_CACHE_DIR" "$OHARA_AR/logs"
unset _node

# The node image puts /usr/lib/aarch64-linux-gnu (system cuDNN 9.27) on LD_LIBRARY_PATH.
# cuDNN dlopens its sublibraries by name, so without this it mixes the wheel's 9.26 core with
# the system 9.27 engines -> CUDNN_STATUS_SUBLIBRARY_LOADING_FAILED and a segfault in SDPA.
_nv=$PRETRAIN_VENV/lib/python3.12/site-packages/nvidia
export LD_LIBRARY_PATH=$_nv/cudnn/lib:$_nv/cu13/lib:$_nv/nccl/lib:$_nv/nvshmem/lib:$_nv/cusparselt/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}
unset _nv

# CUDA toolkit on the hosts (for TE / CuTe JIT / torch cpp_extension); the torch runtime libs
# come from the wheels.
export CUDA_HOME=${CUDA_HOME:-/usr/local/cuda}

# ---- NCCL for one GB300 NVL72 domain (18 trays x 4 GPUs, all on one NVLink fabric) ----
# MNNVL: NCCL treats GPUs on different trays in the same NVLink clique as NVLink peers
# (needs IMEX; the fabric manager reports CliqueId on these nodes). 1 = force on, so a
# missing IMEX channel fails loudly instead of silently falling back to IB.
export NCCL_MNNVL_ENABLE=${NCCL_MNNVL_ENABLE:-1}
# Cross-node P2P over NVLink uses the cuMem (fabric handle) path.
export NCCL_CUMEM_ENABLE=${NCCL_CUMEM_ENABLE:-1}
# NVLink SHARP (in-switch reductions) for all-reduce / reduce-scatter / all-gather.
export NCCL_NVLS_ENABLE=${NCCL_NVLS_ENABLE:-1}
# Inter-domain traffic (not used inside one NVL72): the 4 IB HCAs. IMEX channel0 is present
# in the pods (/dev/nvidia-caps-imex-channels), which MNNVL needs.
export NCCL_IB_HCA=${NCCL_IB_HCA:-mlx5_0,mlx5_1,mlx5_2,mlx5_3}
export NCCL_SOCKET_IFNAME=${NCCL_SOCKET_IFNAME:-eth0}  # pod network (bootstrap only)
# The image's HPC-X NCCL net plugin (/opt/hpcx/nccl_rdma_sharp_plugin) fails to load
# (needs libmlx5 MLX5_1.25); skip it and use NCCL's built-in IB transport.
export NCCL_NET_PLUGIN=${NCCL_NET_PLUGIN:-none}
export NCCL_DEBUG=${NCCL_DEBUG:-WARN}
# Fail fast on comm errors instead of hanging until the watchdog.
export TORCH_NCCL_ASYNC_ERROR_HANDLING=${TORCH_NCCL_ASYNC_ERROR_HANDLING:-3}
export TORCH_NCCL_DUMP_ON_TIMEOUT=${TORCH_NCCL_DUMP_ON_TIMEOUT:-1}
export TORCH_FR_BUFFER_SIZE=${TORCH_FR_BUFFER_SIZE:-2000}  # NCCL flight recorder
# Allocator: expandable segments cut fragmentation with variable MoE token counts.
export PYTORCH_ALLOC_CONF=${PYTORCH_ALLOC_CONF:-expandable_segments:True}
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-8}
# Triton 3.9 warns that FP fusion defaults flip to off in 3.10; keep today's behaviour.
export TRITON_DEFAULT_FP_FUSION=${TRITON_DEFAULT_FP_FUSION:-1}
