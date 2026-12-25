#!/bin/bash
#SBATCH -J vllm-run -p main -N 1 -n 1 --gres=gpu:1 -c 16 --mem=256G --time=02:00:00
#SBATCH -o /data/users/shubham/ohara-ar/vllm/logs/run-%j.log
# Run one Python script in the vLLM env:  sbatch -w worker-N scripts/vllm/run.sbatch scripts/vllm/X.py ARGS...
cd /data/users/shubham/ohara-ar/vllm/code
. scripts/vllm/env_vllm.sh
uv run --no-project --python $VLLM_VENV/bin/python python "$@"
echo RUN_DONE
