#!/bin/bash
# NCCL exactness tests of context parallelism (2 GPUs; FP32 torch paths, BF16 FA4/Triton paths, model).
#   sbatch --gres=gpu:2 -w worker-16 -J w10-lc scripts/cluster/run1gpu_pretrain.sbatch \
#       bash scripts/long_context/gpu_check.sh
set -euo pipefail
uv run pytest -q tests/test_long_context.py -k "cuda or yarn or drop_in or selective"
