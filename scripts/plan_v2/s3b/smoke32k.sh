#!/bin/bash
# 32k smoke on one node (conservative memory: FSDP shards over 4 GPUs): native fsdp_full_fast forward, micro 1.
#   bash smoke32k.sh <name> <node> [extra --set ...] -- [extra sbatch args]
set -euo pipefail
O=/data/users/shubham/ohara-ar; C=${CODE:-$O/runs/s2/code}
NAME=$1 NODE=$2; shift 2
EXTRA=(); while [ $# -gt 0 ] && [ "$1" != "--" ]; do EXTRA+=("$1"); shift; done; [ "${1:-}" = "--" ] && shift
R=$O/runs/smoke32k/$NAME; mkdir -p $R
ARGS="examples/pretrain_hybrid.py --preset fsdp_full_fast --set data.source=$O/data/v2-s3a.json --set batch.total_tokens=3e10 --set batch.seq_len=32768 --set batch.batch_tokens=262144 --set batch.micro_batch=1 --set batch.max_steps=25 --set optim.matrix_lr=3e-3 --set optim.weight_decay=0.1 --set optim.muon_update_scale=moonlight --set optim.adam_matrix_lr=0.004 --set optim.adam_matrix_weight_decay=0.025 --set optim.unembedding_lr=0.008 --set optim.embedding_lr=0.3 --set optim.ngram_weight_decay=0.0 --set optim.grad_clip=0.5 --set optim.momentum_start=0.95 --set optim.momentum=0.95 --set optim.momentum_warmup_steps=0 --set schedule.warmup_steps=0 --set schedule.decay_shape=1-sqrt --set schedule.final_lr_fraction=0.05 --set schedule.decay_fraction=0.5238 --set schedule.global_total_steps=28610 --set schedule.global_step_tokens=7340032 --set schedule.step_offset=21798 --set checkpoint.dir= --set checkpoint.init_from=$O/runs/s2/ckpt/step_00015894 --set checkpoint.resume=none --set checkpoint.interval_minutes=0 --set checkpoint.every=0 --set checkpoint.milestones=() --set checkpoint.full_milestones=() --set checkpoint.async_save=False --set logging.out_dir=$R --set logging.run_name=smoke32k-$NAME --set logging.wandb_mode=disabled --set logging.log_every=5 --set model.overrides.z_loss=1e-4 --set model.overrides.eos_token_id=151643 --set runtime.precision=bf16 --set eval.source= --set bench.enabled=False --set data.prefetch=16 ${EXTRA[*]:-}"
echo "$ARGS" > $R/trainer_args.txt
cd $C
PYTHONPATH=$C OHARA_RUN_DIR=$R OHARA_WORKDIR=$C sbatch --parsable -N 1 -w $NODE -J smoke32k-$NAME -o $R/slurm-%j.out --time=1:00:00 "$@" \
  $C/scripts/cluster/run_pretrain_resilient.sbatch $ARGS
