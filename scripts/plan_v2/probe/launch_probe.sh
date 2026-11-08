#!/bin/bash
# Probe decay (plan_v2.md §9) on one node: 1.5B tokens, 8k, 1-sqrt from LR 1.0 to 0, S3a-like mix that continues
# S2's data state at the 50% checkpoint (probe.json, make_probe_manifest.py), bf16 head.
#   bash launch_probe.sh <name> <init_from ckpt dir> <node> [extra sbatch args...]
# Output: runs/<name>/ckpt: weights milestone at step 476 (99.8%); the final step 477 is a full save (the trainer
# always saves full state at the end) and is deleted once the weights milestone exists. Micro 2 (4 GPUs only).
set -euo pipefail
O=/data/users/shubham/ohara-ar
NAME=$1 INIT=$2 NODE=$3; shift 3
R=$O/runs/$NAME; C=$O/runs/s2/code
mkdir -p $R
BT=3145728; STEPS=477; MB=${MB:-2}
ARGS="examples/pretrain_hybrid.py --preset fsdp_full_fast --set data.source=$O/runs/s2_probe50/probe.json --set batch.total_tokens=$((BT * STEPS)) --set batch.seq_len=8192 --set batch.batch_tokens=$BT --set batch.micro_batch=$MB --set optim.matrix_lr=3e-3 --set optim.weight_decay=0.1 --set optim.muon_update_scale=moonlight --set optim.adam_matrix_lr=0.004 --set optim.adam_matrix_weight_decay=0.025 --set optim.unembedding_lr=0.008 --set optim.embedding_lr=0.3 --set optim.ngram_weight_decay=0.0 --set optim.grad_clip=0.5 --set optim.momentum_start=0.95 --set optim.momentum=0.95 --set optim.momentum_warmup_steps=0 --set schedule.warmup_steps=0 --set schedule.decay_shape=1-sqrt --set schedule.final_lr_fraction=0.0 --set schedule.decay_fraction=1.0 --set checkpoint.dir=$R/ckpt --set checkpoint.init_from=$INIT --set checkpoint.resume=auto --set checkpoint.interval_minutes=0 --set checkpoint.every=0 --set checkpoint.milestones=(0.998,) --set checkpoint.full_milestones=() --set checkpoint.weights_dtype=bf16 --set checkpoint.async_save=False --set logging.out_dir=$R --set logging.run_name=$NAME --set logging.wandb_project=ohara-pretrain --set logging.wandb_mode=online --set logging.log_every=10 --set model.overrides.z_loss=1e-4 --set model.overrides.eos_token_id=151643 --set runtime.precision=bf16 --set eval.source=$O/data/val.json --set eval.seq_len=4096 --set eval.extra_seq_lens=(8192,) --set eval.every=100 --set bench.enabled=True --set bench.every=100000 --set data.prefetch=64"
echo "$ARGS" > $R/trainer_args.txt
export HF_HOME=$O/hf XDG_CACHE_HOME=$O/cache WANDB_CACHE_DIR=$O/cache/wandb WANDB_CONFIG_DIR=$O/cache/wandb-config WANDB_DIR=$R
export WANDB_API_KEY="$(cat $O/secrets/wandb_key)" WANDB_MODE=online WANDB_ENTITY=joey00072 WANDB_INIT_TIMEOUT=600
cd $C
PYTHONPATH=$C OHARA_RUN_DIR=$R OHARA_WORKDIR=$C sbatch --parsable -N 1 -w $NODE -J $NAME -o $R/slurm-%j.out --time=6:00:00 "$@" \
  $C/scripts/cluster/run_pretrain_resilient.sbatch $ARGS
