#!/bin/bash
# OPD 1-node smoke (4 GPUs): GPU 0 student engine (plugin), GPU 1 teacher (small Qwen3), GPUs 2-3 trainer (FSDP 2).
#   sbatch -w <node> scripts/opd/smoke.sbatch <code dir>
# Phases (each logs a "== phase" line; outputs in $OUT):
#   A. GPU unit tests of the policy-loss Triton kernel.
#   B. servers up; smoke_check.py: thinking rollouts, exact vs cross-tokenizer teacher scoring.
#   C. OPD training, STEPS steps at 8k rows: reverse KL, IcePop fraction, trainer-engine log-prob gap after
#      every weight push (it stays small only if the sync is right), moe_max_load, sync seconds.
# Knobs (env): STEPS (12), LR_SCALE (0.00167 = Muon 5e-6), TEACHER (Qwen/Qwen3-1.7B), SEQ (8192), ACCUM (4),
#   EXPORT/INIT (student engine export / trainer init; default SFT-2), PROBE_EXPORT (second student for the KL
#   probe in phase B, default SFT main; GPU 2 before training), XTOK (Qwen3.8-27B dir: alignment stats).
#SBATCH -p main
#SBATCH --nodes=1
#SBATCH --gres=gpu:4
#SBATCH --cpus-per-task=64
#SBATCH --mem=600G
#SBATCH --time=02:00:00
#SBATCH -J opd-smoke
#SBATCH -o /data/users/shubham/ohara-ar/opd/logs/%x-%j.out
set -uo pipefail
O=/data/users/shubham/ohara-ar
C=${1:?code dir}
OUT=$O/opd/smoke/$SLURM_JOB_ID; mkdir -p $OUT
STEPS=${STEPS:-12}; SEQ=${SEQ:-8192}; ACCUM=${ACCUM:-4}; LR_SCALE=${LR_SCALE:-0.00167}
TEACHER=${TEACHER:-Qwen/Qwen3-1.7B}
EXPORT=${EXPORT:-$O/opd/exports/ohara-d28-a1b-sft2}
INIT=${INIT:-$O/runs/sft2/ckpt/step_00000834}
PROBE_EXPORT=${PROBE_EXPORT:-$O/vllm/ohara-d28-a1b-sft}
XTOK=${XTOK:-$(ls -d $O/hf/hub/models--Qwen--Qwen3.8-27B/snapshots/* 2>/dev/null | head -1)}
PROMPTS=${PROMPTS:-$O/opd/prompts/smoke.jsonl}
PIDS=()
cleanup() { for p in "${PIDS[@]}"; do kill "$p" 2>/dev/null; done; sleep 5; for p in "${PIDS[@]}"; do kill -9 "$p" 2>/dev/null; done; }
trap cleanup EXIT
echo "== node $(hostname) job $SLURM_JOB_ID $(date -u) code $C"
nvidia-smi --query-gpu=index,memory.used --format=csv,noheader

echo "== phase A: kernel tests $(date -u)"
( . $C/scripts/cluster/env_pretrain.sh; cd $C; CUDA_VISIBLE_DEVICES=2 $PRETRAIN_VENV/bin/python -m pytest -q -p no:cacheprovider tests/test_policy_loss.py 2>&1 | tail -5 )

if ! [ -s "$PROMPTS" ]; then  # the decontaminated smoke pool is not built yet: quick fallback (smoke only)
  PROMPTS=$OUT/quick_smoke.jsonl
  ( . $C/scripts/cluster/env_pretrain.sh; cd $C; $PRETRAIN_VENV/bin/python scripts/opd/quick_smoke_pool.py \
      --norm $O/sft-prep/norm --out $PROMPTS --per-source 80 )
fi
echo "prompts $PROMPTS ($(wc -l < $PROMPTS))"
for _ in $(seq 1 240); do [ -s $O/opd/vllm_code_${PIN_TAG:-1108a}.PIN.txt ] && break; sleep 5; done  # pinned plugin
cat $O/opd/vllm_code_${PIN_TAG:-1108a}.PIN.txt | head -4
echo "== phase B: servers $(date -u)"
: > $OUT/student.urls; : > $OUT/teacher.urls
GPU=0 PORT=8100 EXPORT=$EXPORT MAX_LEN=$((SEQ + 1024)) SEQS=128 URLS=$OUT/student.urls \
  bash $C/scripts/opd/serve_student.sh > $OUT/student.log 2>&1 & PIDS+=($!)
: > $OUT/probe.urls
GPU=2 PORT=8101 EXPORT=$PROBE_EXPORT MAX_LEN=$((SEQ + 1024)) SEQS=128 URLS=$OUT/probe.urls \
  bash $C/scripts/opd/serve_student.sh > $OUT/probe.log 2>&1 & PROBE_PID=$!; PIDS+=($PROBE_PID)
GPU=1 PORT=8200 MODEL=$TEACHER MAX_LEN=$((SEQ + 1024)) URLS=$OUT/teacher.urls MEM_UTIL=0.6 \
  bash $C/scripts/opd/serve_teacher.sh > $OUT/teacher.log 2>&1 & PIDS+=($!)
for _ in $(seq 1 360); do
  [ -s $OUT/student.urls ] && [ -s $OUT/teacher.urls ] && break
  sleep 5
done
if ! [ -s $OUT/student.urls ] || ! [ -s $OUT/teacher.urls ]; then
  echo "servers failed"; tail -30 $OUT/student.log $OUT/teacher.log; exit 1
fi
echo "student $(cat $OUT/student.urls) teacher $(cat $OUT/teacher.urls) $(date -u)"
TEACHER_DIR=$(ls -d $O/hf/hub/models--${TEACHER//\//--}/snapshots/* | head -1)
for _ in $(seq 1 120); do [ -s $OUT/probe.urls ] && break; sleep 5; done
check() {  # $1 label, $2 student url
  ( . $C/scripts/cluster/env_pretrain.sh; cd $C; $PRETRAIN_VENV/bin/python scripts/opd/smoke_check.py \
    --student $2 --teacher $(cat $OUT/teacher.urls) --tokenizer $EXPORT \
    --teacher-tokenizer $TEACHER_DIR --prompts $PROMPTS --n 48 --max-tokens $((SEQ / 2)) --cross \
    ${XTOK:+--xtok-tokenizer $XTOK} --out $OUT/check_$1.json 2>&1 | tail -60 )
}
echo "-- student (training init) $EXPORT"; check main $(cat $OUT/student.urls)
if [ -s $OUT/probe.urls ]; then echo "-- probe student $PROBE_EXPORT"; check probe $(cat $OUT/probe.urls)
else echo "probe engine failed"; tail -20 $OUT/probe.log; fi
kill $PROBE_PID 2>/dev/null; sleep 15; nvidia-smi --query-gpu=index,memory.used --format=csv,noheader

echo "== phase C: OPD training $(date -u)"
cat > $OUT/loop.yaml <<YAML
tokenizer: $EXPORT
student: {urls_file: $OUT/student.urls, sampling: {temperature: 1.0, top_p: 1.0}, per_engine: 128}
teachers:
  - {name: small, urls_file: $OUT/teacher.urls, template: qwen3, pools: [smoke]}
pools:
  - {name: smoke, path: $PROMPTS, weight: 1.0, modes: {low: 0.5, medium: 0.5}, max_tokens: {low: 3072, medium: 6144, high: 6144}}
inflight: 96
max_queue: 512
max_prompt_tokens: 2048
YAML
ROWS=$((2 * ACCUM)); WARMUP=2; LOOP=$OUT/loop.yaml; NAME=opd-smoke-$SLURM_JOB_ID
. $C/scripts/opd/train_args.sh
( . $C/scripts/cluster/env_pretrain.sh; cd $C; export CUDA_VISIBLE_DEVICES=2,3 OMP_NUM_THREADS=8 WANDB_MODE=disabled PYTHONPATH=$C
  $PRETRAIN_VENV/bin/torchrun --standalone --nproc_per_node 2 "${TRAIN_ARGS[@]}" \
  2>&1 | tee $OUT/train.log | grep -v -E '^\s*$' | tail -80 )
echo "== done $(date -u)"
grep -h -E 'Traceback|Error' $OUT/student.log $OUT/teacher.log | head -20
