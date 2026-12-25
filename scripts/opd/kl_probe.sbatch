#!/bin/bash
# OPD teacher / student KL probe, 1 node, 4 GPUs (scripts/opd/kl_probe.py):
#   GPU 0 student SFT final, GPU 1 student SFT-2, GPU 2 teacher Qwen3.8-27B (cross-tokenizer),
#   GPU 3 teacher Qwen3-30B-A3B-Thinking-2507 (same tokenizer). Same rollouts scored by both teachers.
#   sbatch -w <node> scripts/opd/kl_probe.sbatch <code dir>
# Knobs (env): N (100 prompts per domain), PIN_TAG (1108a), S_LEN (20992), T_LEN (24576),
#   T38_ARGS (extra vllm args for Qwen3.8-27B, default --language-model-only), T38_MEM (0.90).
#SBATCH -p main
#SBATCH --nodes=1
#SBATCH --gres=gpu:4
#SBATCH --exclusive
#SBATCH --cpus-per-task=64
#SBATCH --mem=600G
#SBATCH --time=01:15:00
#SBATCH -J opd-klprobe
#SBATCH -o /data/users/shubham/ohara-ar/opd/logs/%x-%j.out
set -uo pipefail
O=/data/users/shubham/ohara-ar
C=${1:?code dir}
OUT=$O/opd/klprobe/$SLURM_JOB_ID; mkdir -p $OUT
export PIN_TAG=${PIN_TAG:-1108a} HF_HUB_OFFLINE=1
N=${N:-80}; S_LEN=${S_LEN:-20992}; T_LEN=${T_LEN:-24576}
SFT=$O/vllm/ohara-d28-a1b-sft
SFT2=$O/opd/exports/ohara-d28-a1b-sft2
Q38=$(ls -d $O/hf/hub/models--Qwen--Qwen3.8-27B/snapshots/* | head -1)
Q30=$(ls -d $O/hf/hub/models--Qwen--Qwen3-30B-A3B-Thinking-2507/snapshots/* | head -1)
PIDS=()
cleanup() { for p in "${PIDS[@]}"; do kill "$p" 2>/dev/null; done; sleep 5; for p in "${PIDS[@]}"; do kill -9 "$p" 2>/dev/null; done; }
trap cleanup EXIT
echo "== node $(hostname) job $SLURM_JOB_ID $(date -u) code $C out $OUT"
nvidia-smi --query-gpu=index,memory.used --format=csv,noheader

# The pinned plugin copy (job 4875) must be complete before any engine starts.
for _ in $(seq 1 270); do [ -f $O/opd/vllm_code_$PIN_TAG.PIN.txt ] && break; sleep 10; done
[ -f $O/opd/vllm_code_$PIN_TAG.PIN.txt ] || { echo "pin $PIN_TAG not ready"; exit 1; }
echo "pin: $(grep 'tree md5' $O/opd/vllm_code_$PIN_TAG.PIN.txt) $(date -u)"

: > $OUT/s0.urls; : > $OUT/s1.urls; : > $OUT/t38.urls; : > $OUT/t30.urls
GPU=0 PORT=8100 EXPORT=$SFT MAX_LEN=$S_LEN SEQS=256 URLS=$OUT/s0.urls \
  bash $C/scripts/opd/serve_student.sh > $OUT/s0.log 2>&1 & PIDS+=($!)
GPU=1 PORT=8101 EXPORT=$SFT2 MAX_LEN=$S_LEN SEQS=256 URLS=$OUT/s1.urls \
  bash $C/scripts/opd/serve_student.sh > $OUT/s1.log 2>&1 & PIDS+=($!)
GPU=2 PORT=8200 MODEL=$Q38 MAX_LEN=$T_LEN SEQS=32 MEM_UTIL=${T38_MEM:-0.90} URLS=$OUT/t38.urls \
  EXTRA_ARGS="${T38_ARGS:---language-model-only}" \
  bash $C/scripts/opd/serve_teacher.sh > $OUT/t38.log 2>&1 & PIDS+=($!)
GPU=3 PORT=8201 MODEL=$Q30 MAX_LEN=$T_LEN SEQS=64 URLS=$OUT/t30.urls \
  bash $C/scripts/opd/serve_teacher.sh > $OUT/t30.log 2>&1 & PIDS+=($!)
for _ in $(seq 1 240); do
  [ -s $OUT/s0.urls ] && [ -s $OUT/s1.urls ] && [ -s $OUT/t38.urls ] && [ -s $OUT/t30.urls ] && break
  n=0; for p in "${PIDS[@]}"; do kill -0 $p 2>/dev/null && n=$((n + 1)); done; [ $n -lt 4 ] && break
  sleep 5
done
for f in s0 s1 t38 t30; do echo "$f: $(cat $OUT/$f.urls)"; [ -s $OUT/$f.urls ] || { echo "-- $f failed"; tail -40 $OUT/$f.log; }; done
echo "servers $(date -u)"; nvidia-smi --query-gpu=index,memory.used --format=csv,noheader
ARGS=()
[ -s $OUT/s0.urls ] && ARGS+=(--student sft=$(head -1 $OUT/s0.urls))
[ -s $OUT/s1.urls ] && ARGS+=(--student sft2=$(head -1 $OUT/s1.urls))
[ -s $OUT/t38.urls ] && ARGS+=(--teacher qwen38=cross@$(head -1 $OUT/t38.urls))
[ -s $OUT/t30.urls ] && ARGS+=(--teacher t30b=qwen3_thinking_2507@$(head -1 $OUT/t30.urls))
printf '%s\n' "${ARGS[@]}" | grep -q -- --student || { echo "no student engine"; exit 1; }
printf '%s\n' "${ARGS[@]}" | grep -q -- --teacher || { echo "no teacher engine"; exit 1; }

echo "== probe $(date -u)"
( . $C/scripts/cluster/env_pretrain.sh; cd $C; export PYTHONPATH=$C
  uv run --no-project --python $PRETRAIN_VENV/bin/python python scripts/opd/kl_probe.py "${ARGS[@]}" \
    --tokenizer $SFT2 --xtok-tokenizer $Q38 --prompt-dir $O/opd/prompts_quick --prompt-dir $O/opd/prompts \
    --n $N --out $OUT 2>&1 )
echo "== done $(date -u)"
for f in s0 s1 t38 t30; do echo "-- $f errors"; grep -h -E 'Traceback|Error' $OUT/$f.log | sort | uniq -c | head -10; done
