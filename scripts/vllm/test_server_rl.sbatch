#!/bin/bash
#SBATCH -J vllm-srvtest -p main -N 1 -n 1 --gres=gpu:2 -c 32 --mem=300G --time=01:00:00
#SBATCH -o /data/users/shubham/ohara-ar/vllm/logs/srvtest-%j.log
# Server-side RL features: vllm serve (GPU 0, dev mode, scale-out, NCCL weight transfer) + test client (GPU 1).
cd /data/users/shubham/ohara-ar/vllm/code
. scripts/vllm/env_vllm.sh
M=${MODEL:-/data/users/shubham/ohara-ar/opd/exports/ohara-d28-a1b-sft2}  # old local copy deleted (identical to HF joey00072/ohara-d28-a1b-sft@5456a52)
PORT=8011
CUDA_VISIBLE_DEVICES=0 VLLM_SERVER_DEV_MODE=1 uv run --no-project --python $VLLM_VENV/bin/python vllm serve $M \
  --served-model-name ohara-d28-a1b-sft --port $PORT --attention-backend TRITON_ATTN \
  -cc '{"cudagraph_mode": "FULL_AND_PIECEWISE"}' --enable-prefix-caching --max-model-len 8192 --max-num-seqs 64 \
  --gpu-memory-utilization 0.85 --generation-config vllm --enable-scale-out \
  --weight-transfer-config '{"backend": "nccl"}' > /data/users/shubham/ohara-ar/vllm/logs/srvtest-$SLURM_JOB_ID-server.log 2>&1 &
SERVER=$!
for i in $(seq 1 120); do curl -s -m 5 localhost:$PORT/v1/models >/dev/null && break; sleep 10; done
CUDA_VISIBLE_DEVICES=1 uv run --no-project --python $VLLM_VENV/bin/python python scripts/vllm/test_server_rl.py \
  --url http://localhost:$PORT --checkpoint $M
kill $SERVER; wait
echo SRVTEST_DONE
