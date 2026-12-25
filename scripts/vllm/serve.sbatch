#!/bin/bash
#SBATCH -J ohara-vllm -p main -N 1 -n 1 --gres=gpu:1 -c 16 --mem=256G --time=12:00:00
#SBATCH -o /data/users/shubham/ohara-ar/vllm/logs/serve-%j.log
# OpenAI-compatible vLLM server for Ohara-D28-A1B SFT (ohara_vllm plugin), port 8001.
#   sbatch -w worker-N scripts/vllm/serve.sbatch
# Sampling defaults come from the export's generation_config.json (--generation-config auto):
# temperature 0.6, top_p 0.95, presence_penalty 1.0 (requests may override them).
OHARA_AR=/data/users/shubham/ohara-ar
cd $OHARA_AR/vllm/code
. scripts/vllm/env_vllm.sh
PORT=${PORT:-8001}
MODEL=${MODEL:-$OHARA_AR/opd/exports/ohara-d28-a1b-sft2}
echo "serving on $(hostname -s):$PORT"
exec uv run --no-project --python $VLLM_VENV/bin/python vllm serve "$MODEL" \
  --served-model-name ohara-d28-a1b-sft --host 0.0.0.0 --port $PORT \
  --attention-backend TRITON_ATTN -cc '{"cudagraph_mode": "FULL_AND_PIECEWISE"}' --enable-prefix-caching \
  --max-model-len ${MAX_MODEL_LEN:-32768} --max-num-seqs ${MAX_NUM_SEQS:-64} \
  --max-num-batched-tokens ${MAX_BATCHED:-8192} --gpu-memory-utilization 0.85 \
  --generation-config auto --reasoning-parser qwen3 ${EXTRA:-}
