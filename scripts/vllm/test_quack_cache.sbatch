#!/bin/bash
#SBATCH -J vllm-qcache -p main -N 1 -n 1 --gres=gpu:1 -c 16 --mem=128G --time=00:40:00
#SBATCH -o /data/users/shubham/ohara-ar/vllm/logs/qcache-%j.log
# Two processes, one empty quack cache dir: the second must hit every key the first compiled.
O=/data/users/shubham/ohara-ar
cd $O/vllm/code_dev
export VLLM_VENV=$O/opd/venv-vllm-1108a
. scripts/vllm/env_vllm.sh
export QUACK_CACHE_DIR=/tmp/qcache-test-$SLURM_JOB_ID CUTE_DSL_CACHE_DIR=/tmp/cdsl-test-$SLURM_JOB_ID
mkdir -p $QUACK_CACHE_DIR $CUTE_DSL_CACHE_DIR
for run in 1 2; do
  echo "== run $run"
  uv run --no-project --python $VLLM_VENV/bin/python python scripts/vllm/test_quack_cache.py ${MODEL:-$O/opd/exports/ohara-d28-a1b-sft2} 2>&1 | grep -v Warning | tail -20 | cut -c1-700
done
echo "== bundle quack dir of .build-1108d-v-5042:"; find $O/opd/precompiled/.build-1108d-v-5042/student/quack -name "*.o" | sed "s#.*/quack/##"
echo QCACHE_DONE
