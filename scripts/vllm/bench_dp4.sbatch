#!/bin/bash
#SBATCH -J vllm-dp4 -p main -N 1 -n 1 --gres=gpu:4 -c 144 --mem=800G --exclusive --time=02:00:00
#SBATCH -o /data/users/shubham/ohara-ar/vllm/logs/dp4-%j.log
# Per-node RL throughput: 4 independent engines (data parallel, one per GPU) running bench_rl.py at once.
#   ARGS="--concurrency 256 512 --n 8 --prompt-tokens 1024 --gen-tokens 2048" sbatch -w worker-N scripts/vllm/bench_dp4.sbatch
cd /data/users/shubham/ohara-ar/vllm/code
. scripts/vllm/env_vllm.sh
M=/data/users/shubham/ohara-ar/vllm
ARGS=${ARGS:---concurrency 256 512 --n 8 --prompt-tokens 1024 --gen-tokens 2048}
nvidia-smi topo -m | head -8
# PIN=1: each engine on the cores of its GPU's NUMA node (36 of the 144 Grace cores), and no machine-wide
# tokenizer / OpenMP thread pools.
PIN=${PIN:-0}
if [ "$PIN" = 1 ]; then export TOKENIZERS_PARALLELISM=false RAYON_NUM_THREADS=4 OMP_NUM_THREADS=4; fi
for g in 0 1 2 3; do
  CPUS=$((36 * g))-$((36 * g + 35))
  PREFIX=""; [ "$PIN" = 1 ] && PREFIX="taskset -c $CPUS"
  CUDA_VISIBLE_DEVICES=$g VLLM_PORT=$((29500 + 100 * g)) $PREFIX uv run --no-project --python $VLLM_VENV/bin/python python \
    scripts/vllm/bench_rl.py --model $M/ohara-d28-a1b-sft --prompts $M/check2/prompts.json $ARGS \
    --out $M/check2/bench_rl_dp4_gpu$g.json > $M/logs/dp4-$SLURM_JOB_ID-gpu$g.log 2>&1 &
done
wait
grep -h "rl bench" $M/logs/dp4-$SLURM_JOB_ID-gpu*.log
echo DP4_DONE
