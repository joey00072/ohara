#!/bin/bash
# 1-node trainer check: step-1 loss of S3b final at 32k, native vs CP forward.  cpdebug.sh <name> <node> [--set ...]
set -euo pipefail
O=/data/users/shubham/ohara-ar; C=$O/runs/s3b/code
NAME=$1 NODE=$2; shift 2
R=$O/runs/cpdebug/$NAME; mkdir -p $R
ARGS="examples/pretrain_hybrid.py --preset fsdp_full_fast --set runtime.compile=none --set runtime.cuda_graphs=False --set data.source=$O/data/v2-s3b.json --set batch.total_tokens=2e10 --set batch.seq_len=32768 --set batch.batch_tokens=262144 --set batch.micro_batch=1 --set batch.max_steps=3 --set optim.matrix_lr=3e-3 --set optim.weight_decay=0.1 --set optim.muon_update_scale=moonlight --set optim.adam_matrix_lr=0.004 --set optim.adam_matrix_weight_decay=0.025 --set optim.unembedding_lr=0.008 --set optim.embedding_lr=0.3 --set optim.ngram_weight_decay=0.0 --set optim.grad_clip=0.5 --set optim.momentum_start=0.95 --set optim.momentum=0.95 --set optim.momentum_warmup_steps=0 --set schedule.warmup_steps=0 --set schedule.decay_shape=1-sqrt --set schedule.final_lr_fraction=0.05 --set schedule.decay_fraction=0.5238 --set schedule.global_total_steps=28610 --set schedule.global_step_tokens=7340032 --set schedule.step_offset=25885 --set checkpoint.dir= --set checkpoint.init_from=$O/runs/s3b/ckpt/step_00002384 --set checkpoint.resume=none --set logging.out_dir=$R --set logging.run_name=cpdebug-$NAME --set logging.wandb_mode=disabled --set logging.log_every=1 --set model.overrides.z_loss=1e-4 --set model.overrides.eos_token_id=151643 --set model.overrides.long_rope_theta=1e6 --set runtime.precision=bf16 --set eval.source= --set bench.enabled=False --set data.prefetch=8 $*"
echo "$ARGS" > $R/trainer_args.txt
cd $C
PYTHONPATH=$C OHARA_RUN_DIR=$R OHARA_WORKDIR=$C sbatch --parsable -N 1 -w $NODE -J cpdebug-$NAME -o $R/slurm-%j.out --time=1:00:00 $C/scripts/cluster/run_pretrain_resilient.sbatch $ARGS
