#!/bin/bash
# Eval node for a run (docs/pretrain/evals_observability.md, "Eval node"). One 4-GPU node runs
# scripts/eval/watch.py from the run's frozen code: each new checkpoint is exported (bf16, to
# node-local /tmp) and evaluated with the Marin-equivalent suite (scripts/eval/suites.py):
# the fast tier on periodic/temporary checkpoints, the full tier on milestones, pre_decay and
# final. Results: <run>/eval/results.jsonl and W&B <entity>/<project>, group $WANDB_GROUP,
# run $WANDB_GROUP-eval (x-axis data/tokens), project made public.
# Submit from the login node as shubham:
#   bash scripts/launch/eval_node.sh fetch                                     # once: datasets -> eval_cache
#   RUN_NAME=stage1 EVAL_NODE=worker-12 bash scripts/launch/eval_node.sh       # live: follow the run
#   RUN_NAME=stage1 ONCE=1 bash scripts/launch/eval_node.sh                    # catch-up: all saved, then exit
#   RUN_NAME=stage1 ONCE=1 STEPS=4239,8478 WANDB_RUN_ID=stage1-d28-eval-b ...   # split a catch-up over nodes
# EVAL_NODE empty: any idle node outside worker-0..7 (do not take one the training run needs).
set -euo pipefail
OHARA_AR=${OHARA_AR:-/data/users/shubham/ohara-ar}
CACHE=${OHARA_EVAL_CACHE:-$OHARA_AR/eval_cache}
SRC=${SRC:-$OHARA_AR/ohara}

if [ "${1:-}" = fetch ]; then  # login node (has internet); the gated Paloma/GPQA need HF access
  cd "$SRC" && HF_TOKEN=$(cat "$OHARA_AR/secrets/hf_token") HF_HUB_OFFLINE=0 HF_DATASETS_OFFLINE=0 \
    TRANSFORMERS_OFFLINE=0 exec "$OHARA_AR/venv-pretrain/bin/python" scripts/eval/fetch.py --cache "$CACHE"
fi

RUN_NAME=${RUN_NAME:-stage1}
RUN=${RUN:-$OHARA_AR/runs/$RUN_NAME}
CODE=${CODE:-$RUN/code}
TIME_LIMIT=${TIME_LIMIT:-48:00:00}
GPUS=${GPUS:-0,1,2,3}
WANDB_GROUP=${WANDB_GROUP:-stage1-d28}
WANDB_PROJECT=${WANDB_PROJECT:-ohara-pretrain}
WANDB_ENTITY=${WANDB_ENTITY:-joey00072}
WANDB_MODE=${WANDB_MODE:-online}
# Fast tier on a temporary checkpoint every this many tokens (~65 min at 2.55M tok/s); 0 = off.
FAST_EVERY_TOKENS=${FAST_EVERY_TOKENS:-1e10}
[ -d "$CODE" ] || { echo "no frozen code at $CODE (launch the run first, or set CODE=)" >&2; exit 1; }
[ -f "$CACHE/manifest.json" ] || { echo "no eval cache at $CACHE: run '$0 fetch' first" >&2; exit 1; }
mkdir -p "$RUN/eval/logs"

WATCH=(scripts/eval/watch.py --ckpt-root "$RUN/ckpt" --work-dir "$RUN/eval" --cache "$CACHE"
       --export-dir "/tmp/ohara-eval-exports/$RUN_NAME" --gpus "$GPUS" --keep-exports 2
       --fast-every-tokens "$FAST_EVERY_TOKENS" --wandb-group "$WANDB_GROUP" --wandb-project "$WANDB_PROJECT"
       --wandb-entity "$WANDB_ENTITY" --wandb-mode "$WANDB_MODE")
[ "${WANDB_PUBLIC:-1}" = 1 ] && WATCH+=(--wandb-public)
[ -n "${LIMIT:-}" ] && WATCH+=(--limit "$LIMIT")  # examples per task: smoke tests only
[ -n "${FAST:-}" ] && WATCH+=(--fast "$FAST")
[ -n "${FULL:-}" ] && WATCH+=(--full "$FULL")
[ -n "${STEPS:-}" ] && WATCH+=(--steps "$STEPS")
[ -n "${WANDB_RUN_ID:-}" ] && WATCH+=(--wandb-run-id "$WANDB_RUN_ID")
[ "${ONCE:-0}" = 1 ] && WATCH+=(--once --backlog 1000)

NODEARG=()
[ -n "${EVAL_NODE:-}" ] && NODEARG=(--nodelist="$EVAL_NODE")
# The W&B key is read inside the job (never on a command line).
sbatch -J "$RUN_NAME-eval" -N 1 --gres=gpu:4 --ntasks-per-node=1 --cpus-per-task=64 --mem=0 \
  --time="$TIME_LIMIT" --exclude='worker-[0-7]' "${NODEARG[@]}" -o "$RUN/eval/logs/%x-%j.out" \
  --export=ALL,PYTHONPATH="$CODE",OHARA_EVAL_CACHE="$CACHE",HF_HOME="$CACHE/hf",HF_HUB_OFFLINE=1,HF_DATASETS_OFFLINE=1,TRANSFORMERS_OFFLINE=1,WANDB_MODE="$WANDB_MODE" \
  --wrap "cd '$CODE' && . scripts/cluster/env_pretrain.sh && export HF_HOME='$CACHE/hf' \
          WANDB_MODE='$WANDB_MODE' WANDB_API_KEY=\$(cat '$OHARA_AR/secrets/wandb_key') && \
          exec nice -n 5 ionice -c2 -n7 \$PRETRAIN_VENV/bin/python $(printf '%q ' "${WATCH[@]}")"
