#!/bin/bash
#SBATCH -J vllm-gate -p main -N 1 -n 1 --gres=gpu:4 --exclusive --time=02:30:00
#SBATCH -o /data/users/shubham/ohara-ar/vllm/logs/gate-%j.log
# 1108e gates on one node: (a) correctness vs ohara.serve (GPU 0), (b) engine-vs-trainer mismatch_kl, 1108d1 vs
# 1108e on the same 20 real OPD prompts (GPU 1), (c,d) OPD replay tok/s + Triton misses at 256, 1108d1 vs 1108e
# (GPUs 2, 3; misses = Triton compiles counted from the engine's own compile hook via OHARA_VLLM_STATS-free log grep).
set -uo pipefail
O=/data/users/shubham/ohara-ar
DEV=$O/vllm/code_dev; D1=$O/vllm/pins/vllm_code_1108d1
export PATH=/data/users/shubham/.local/bin:$PATH
VENV=$O/opd/venv-vllm-1108a-aot
EXPORT=$O/opd/exports/ohara-d28-a1b-sft2
G=$O/vllm/gate-$SLURM_JOB_ID; mkdir -p $G
run() { # code-tree gpu cmd...: run in that tree's vLLM env on one GPU
  local tree=$1 gpu=$2; shift 2
  ( cd $tree; export VLLM_VENV=$VENV; . scripts/vllm/env_vllm.sh; export CUDA_VISIBLE_DEVICES=$gpu
    export TRITON_CACHE_DIR=/tmp/gate-$SLURM_JOB_ID-triton-$gpu   # cold, private: every compile is counted
    mkdir -p $TRITON_CACHE_DIR; uv run --no-project --python $VENV/bin/python "$@" )
}
if [ "${ONLY_REPLAY:-0}" != 1 ]; then
# (a) correctness
( cd $DEV; STAGE=vllm VLLM_BENCH= OUT=$O/vllm/check2 CODE=$DEV VLLM_VENV=$VENV CUDA_VISIBLE_DEVICES=0 \
  bash scripts/vllm/check.sbatch > $G/check.log 2>&1; mkdir -p $G/check ) &
# (b) mismatch
( run $D1 1 python $DEV/scripts/vllm/mismatch_check.py engine --model $EXPORT --prompts $O/opd/bench/prompts_opdmix.jsonl \
    --out $G/eng_1108d1.json --label 1108d1 > $G/mm.log 2>&1
  run $DEV 1 python $DEV/scripts/vllm/mismatch_check.py engine --model $EXPORT --prompts $O/opd/bench/prompts_opdmix.jsonl \
    --out $G/eng_1108e.json --label 1108e >> $G/mm.log 2>&1
  ( cd $D1; CUDA_VISIBLE_DEVICES=1 PYTHONPATH=$D1 uv run --no-project --python $VENV/bin/python \
    $DEV/scripts/vllm/mismatch_check.py trainer --model $EXPORT --inputs $G/eng_1108d1.json $G/eng_1108e.json >> $G/mm.log 2>&1 ) ) &
fi
# (c,d) replay + misses: engines with cold private Triton caches; misses = new Triton cache dirs after warm-up start
for spec in "2 $D1 1108d1" "3 $DEV 1108e"; do set -- $spec
  ( gpu=$1 tree=$2 label=$3
    VLLM_SERVER_DEV_MODE=1 VLLM_PORT=$((29600 + 100 * gpu)) run $tree $gpu vllm serve $EXPORT --port $((8300 + gpu)) --enable-scale-out --attention-backend TRITON_ATTN --max-model-len 32768 \
      --max-num-seqs 512 --max-num-batched-tokens 16384 --enable-prefix-caching --generation-config vllm \
      --disable-flashinfer-autotune -cc '{"cudagraph_mode": "FULL_AND_PIECEWISE", "max_cudagraph_capture_size": 512}' \
      > $G/serve_$label.log 2>&1 &
    sp=$!
    for _ in $(seq 1 400); do curl -sf localhost:$((8300 + gpu))/health >/dev/null && break; sleep 3; done
    n0=$(ls /tmp/gate-$SLURM_JOB_ID-triton-$gpu | wc -l)
    ( cd $DEV; uv run --no-project --python $VENV/bin/python scripts/opd/bench/engine_replay.py run \
      --url http://127.0.0.1:$((8300 + gpu)) --prompts $O/opd/bench/prompts_opdmix.jsonl -c 256 --seconds 240 --ramp 30 \
      --seed 7 --label $label > $G/replay_$label.log 2>&1 )
    n1=$(ls /tmp/gate-$SLURM_JOB_ID-triton-$gpu | wc -l)
    echo "REPLAY $label: $(tail -1 $G/replay_$label.log | grep -o '"gen_tps_mean": [0-9]*\|"zero_windows": [0-9]*' | tr '\n' ' ') triton specializations compiled during replay: $((n1 - n0)) (startup: $n0)"
    kill $sp; wait $sp 2>/dev/null ) &
done
wait
grep -h "tok |\|divergence" $G/check.log | cut -c1-260
grep -h "MISMATCH\|engine 1108" $G/mm.log
grep -h "Traceback\|Error" $G/mm.log $G/check.log | head -5
echo GATE_DONE
