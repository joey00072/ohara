#!/bin/bash
# OPD stage 1 (thinking mode, all post-training pools) on N nodes, one Slurm job with four roles
# (docs/posttraining_research/opd_plan.md section 5). DO NOT SUBMIT before the coordinator's multi-node go.
#   sbatch -N 16 -w <nodes> scripts/opd/stage1.sbatch <code dir> <run dir>
# Roles by node order (env), 14-node default (coordinator): TRAIN_NODES (3) trainer, ENGINE_NODES (rest = 8) engines (4 / node,
# plugin), QWEN38_NODES (2) Qwen3.8-27B (4 / node, cross-tokenizer), TOOL_NODES (1) Qwen3-30B-A3B-Thinking-2507.
# Knobs: STEPS (300), LR_SCALE (0.00067 = Muon 2e-6), WARMUP (30), SEQ (32768), ACCUM (8: 12 GPUs x 8 = 96 rows,
# ~3M tokens / step, ~512 samples), EXPORT / INIT (student; SFT-2 default), PROMPTS dir, MAXLAG.
#SBATCH -p main
#SBATCH --gres=gpu:4
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=140
#SBATCH --mem=850G
#SBATCH --exclusive
#SBATCH --time=12:00:00
#SBATCH -J opd-stage1
#SBATCH -o /data/users/shubham/ohara-ar/opd/logs/%x-%j.out
set -uo pipefail
O=/data/users/shubham/ohara-ar
C=${1:?code dir}; R=${2:?run dir}
mkdir -p $R/logs $R/train
# TEACHERS=qwen3 (default; user, Nov 8): Qwen3-30B-A3B-Thinking-2507 (same tokenizer, exact) scores every pool on
# TOOL_NODES nodes. TEACHERS=mixed: Qwen3.8-27B (cross-tokenizer) for math/code/chat/stem + the 30B for tools.
TEACHERS=${TEACHERS:-qwen3}
TRAIN_NODES=${TRAIN_NODES:-3}
if [ "$TEACHERS" = mixed ]; then QWEN38_NODES=${QWEN38_NODES:-2}; TOOL_NODES=${TOOL_NODES:-1}
else QWEN38_NODES=0; TOOL_NODES=${TOOL_NODES:-3}; fi  # ~12 30B-A3B GPUs vs ~32 engine GPUs
ENGINE_NODES=${ENGINE_NODES:-$((SLURM_NNODES - TRAIN_NODES - QWEN38_NODES - TOOL_NODES))}  # the rest
STEPS=${STEPS:-300}; LR_SCALE=${LR_SCALE:-0.00067}; WARMUP=${WARMUP:-30}; SEQ=${SEQ:-32768}; ACCUM=${ACCUM:-8}
EXPORT=${EXPORT:-$O/opd/exports/ohara-d28-a1b-sft2}
INIT=${INIT:-$O/runs/sft2/ckpt/step_00000834}
P=${PROMPTS:-$O/opd/prompts}
# Start at 16k max generation for every effort (user, Nov 8); raise HIGH to 32k after the vLLM long-gen bench.
MAXTOK="{low: ${MAX_LOW:-8192}, medium: ${MAX_MED:-16384}, high: ${MAX_HIGH:-16384}}"
snap() { ls -d $O/hf/hub/models--${1//\//--}/snapshots/* | head -1; }
QWEN38=$(snap Qwen/Qwen3.8-27B); TOOLT=$(snap Qwen/Qwen3-30B-A3B-Thinking-2507)
mapfile -t NODES < <(scontrol show hostnames "$SLURM_JOB_NODELIST")
TRAIN=("${NODES[@]:0:TRAIN_NODES}")
ENGINES=("${NODES[@]:TRAIN_NODES:ENGINE_NODES}")
Q38=("${NODES[@]:TRAIN_NODES+ENGINE_NODES:QWEN38_NODES}")
TOOLS=("${NODES[@]:TRAIN_NODES+ENGINE_NODES+QWEN38_NODES}")
# Preflight (seconds, before the ~12 min server bring-up; O-D7): the exact trainer flags must parse against THIS
# snapshot's ohara (PYTHONPATH; the venv has an older installed ohara, P10 / S3).
ROWS=$((4 * TRAIN_NODES * ACCUM)); LOOP=$R/loop.yaml; OUT=$R; NAME=${RUN_NAME:-opd1-d28}; CKPT_DIR=$R/ckpt
EXTRA="--set opd.max_lag=${MAXLAG:-2} --set opd.pause_mode=${PAUSE_MODE:-keep} --set checkpoint.every=20 \
--set checkpoint.every_kind=weights --set checkpoint.weights_dtype=bf16 --set checkpoint.keep_last=1 \
--set checkpoint.interval_minutes=60 --set checkpoint.keep_temporary=1 --set checkpoint.async_save=False \
--set logging.wandb_project=ohara-pretrain --set logging.wandb_mode=online"
. $C/scripts/opd/train_args.sh
( . $C/scripts/cluster/env_pretrain.sh; cd $C; export PYTHONPATH=$C WORLD_SIZE=$((4 * TRAIN_NODES))
  $PRETRAIN_VENV/bin/python -c "import ohara, sys; print('ohara from', ohara.__file__)" &&
  $PRETRAIN_VENV/bin/python "${TRAIN_ARGS[@]}" --describe > $R/describe.json ) || { echo "preflight failed"; exit 1; }
grep -E '"total_steps"|"accum"' $R/describe.json | head -3
echo "trainer ${TRAIN[*]} | engines ${ENGINES[*]} | qwen3.8 ${Q38[*]} | tools ${TOOLS[*]} | $(date -u)"
: > $R/student.urls; : > $R/qwen38.urls; : > $R/tools.urls
PIDS=()
cleanup() { for p in "${PIDS[@]}"; do kill "$p" 2>/dev/null; done; }
trap cleanup EXIT
serve() {  # node, script, urls file, extra env (4 servers on the node, one per GPU)
  local node=$1 script=$2 urls=$3 env=$4
  srun --overlap -N1 -n1 -w $node --gres=gpu:4 bash -c "for g in 0 1 2 3; do
      env $env GPU=\$g PORT=\$((8100 + g)) URLS=$urls bash $C/scripts/opd/$script > $R/logs/$script.$node.\$g.log 2>&1 &
    done; wait" &
  PIDS+=($!)
}
for n in "${ENGINES[@]}"; do serve $n serve_student.sh $R/student.urls "EXPORT=$EXPORT MAX_LEN=$((SEQ + 1024)) SEQS=${PER_ENGINE:-512}"; done
for n in "${Q38[@]}"; do serve $n serve_teacher.sh $R/qwen38.urls "MODEL=$QWEN38 MAX_LEN=$((SEQ + 1024)) EXTRA_ARGS=--language-model-only"; done
for n in "${TOOLS[@]}"; do serve $n serve_teacher.sh $R/tools.urls "MODEL=$TOOLT MAX_LEN=$((SEQ + 1024))"; done
want_e=$((4 * ENGINE_NODES)); want_q=$((4 * QWEN38_NODES)); want_t=$((4 * ${#TOOLS[@]}))
# The trainer needs every engine (the weight-sync NCCL group is fixed at start); teachers may come online later:
# the producer re-reads their URL files and samples only pools whose teacher is live.
for _ in $(seq 1 180); do
  e=$(wc -l < $R/student.urls); q=$(wc -l < $R/qwen38.urls); t=$(wc -l < $R/tools.urls)
  [ "$e" -ge $want_e ] && { [ "$q" -ge 1 ] || [ "$t" -ge $((want_t / 2)) ]; } && break
  sleep 10
done
echo "servers: engines $e/$want_e qwen3.8 $q/$want_q tools $t/$want_t $(date -u)"
[ "$e" -ge $want_e ] || { echo "engines incomplete"; exit 1; }
[ "$q" -ge 1 ] || [ "$t" -ge 1 ] || { echo "no teacher online"; exit 1; }
cat > $R/loop.yaml <<YAML
tokenizer: $EXPORT
student: {urls_file: $R/student.urls, sampling: {temperature: 1.0, top_p: 1.0}, per_engine: ${PER_ENGINE:-512}}
teachers:
$(if [ "$TEACHERS" = mixed ]; then cat <<T
  - {name: qwen38, urls_file: $R/qwen38.urls, template: cross, chunks: mask, tokenizer: $QWEN38, concurrency: 48,
     pools: [math, code, chat_if, stem]}
  - {name: qwen3_30b_thinking, urls_file: $R/tools.urls, template: qwen3_thinking_2507, tools: true, concurrency: 48,
     pools: [tools]}
T
else cat <<T
  - {name: qwen3_30b_thinking, urls_file: $R/tools.urls, template: qwen3_thinking_2507, tools: true, concurrency: 64,
     pools: [math, code, chat_if, stem, tools]}
T
fi)
pools:
  - {name: math, path: $P/math.jsonl, max_tokens: $MAXTOK, weight: 0.25}
  - {name: code, path: $P/code.jsonl, max_tokens: $MAXTOK, weight: 0.20}
  - {name: chat_if, path: $P/chat_if.jsonl, max_tokens: $MAXTOK, weight: 0.20}
  - {name: stem, path: $P/stem.jsonl, max_tokens: $MAXTOK, weight: 0.15}
  - {name: tools, path: $P/tools.jsonl, max_tokens: $MAXTOK, weight: 0.15}
inflight: $(( ${PER_ENGINE:-512} * 4 * ENGINE_NODES ))
max_queue: 32768
max_prompt_tokens: 8192
YAML
HEAD=${TRAIN[0]}
# Trainer restarts without re-launching the servers: touch $R/HOLD before stopping the trainer (scancel the step,
# or a stop rule); the job then waits; edit $R/loop.yaml (or the code snapshot) and touch $R/GO to start again
# from the latest checkpoint in $R/ckpt (resume=auto). rm HOLD to let the job end.
ATTEMPT=0
while true; do
ATTEMPT=$((ATTEMPT + 1))
srun --overlap -N$TRAIN_NODES -n$TRAIN_NODES -w "$(IFS=,; echo "${TRAIN[*]}")" --gres=gpu:4 bash -c "
  . $C/scripts/cluster/env_pretrain.sh; cd $C; export PYTHONPATH=$C
  export WANDB_API_KEY=\$(cat $O/secrets/wandb_key) WANDB_MODE=online WANDB_ENTITY=joey00072 WANDB_INIT_TIMEOUT=600 \
    WANDB_CACHE_DIR=$O/cache/wandb WANDB_CONFIG_DIR=$O/cache/wandb-config WANDB_DIR=$R
  exec \$PRETRAIN_VENV/bin/torchrun --nnodes $TRAIN_NODES --nproc_per_node 4 --rdzv_backend c10d \
    --rdzv_endpoint $HEAD:29400 --rdzv_id opd1-$SLURM_JOB_ID-$ATTEMPT ${TRAIN_ARGS[*]}" 2>&1 | tee -a $R/train.log
echo "trainer exited $? $(date -u)"
[ -e $R/HOLD ] || break
echo "HOLD: servers stay up; touch $R/GO to restart the trainer"
until [ -e $R/GO ] || ! [ -e $R/HOLD ]; do sleep 10; done
[ -e $R/GO ] || break
rm -f $R/GO; echo "trainer restart $(date -u)"
done
