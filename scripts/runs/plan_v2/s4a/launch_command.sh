R=/data/users/shubham/ohara-ar/runs/s4a
O=/data/users/shubham/ohara-ar
C=${CODE:-/data/users/shubham/ohara-ar/runs/s3b/code}   # S3b code (ABF + CP pre-hook fix)
# Plan v2 S4a (fallback for S4 while the CP path is fixed, coordinator 02:33 UTC Nov 8): the last 20B of the global decay
# (LR x0.141 -> 0.05, step_offset 25885) at 32k with S3b's exact config (native forward + ABF), from S3b's final
# global steps of 7,340,032 tokens; each S3b step = 1.714 of them), hot from S3a's final full checkpoint.
# Batch 12,582,912 = 384 x 32k, micro 1 (accum 6 on 16 nodes). Native fsdp_full_fast forward (context.forward=model).
# RoPE: ABF, theta 1e6 on F/G/P from the first S3b step (user decision Nov 7); S layers keep 10k. ABF must be set.
# Data: data/v2-s4a.json: 45% long (own S3b halves) + 55% S3a-mix replay continuing S3a's token offsets.
ABF=${ABF:?set ABF to the theta override flags, e.g. "--set model.overrides.long_rope_theta=1e6" (or ABF=none)}
[ "$ABF" = none ] && ABF=""
POOL=${POOL:-worker-[0-8,10-16]}  # worker-9: pushers (P8), worker-17: evals
cd $R && exec python3 $C/scripts/cluster/supervise.py --run-dir $R --workdir $C --name s4a \
  --pool "$POOL" --nodes 16 --min-nodes 8 --max-micro-batch 1 --batch-tokens 12582912 --seq-len 32768 \
  --time 48:00:00 --upsize-after 1800 \
  --pusher-cmd "RUN_NAME=s4a RUN=$R MODEL_REPO=joey00072/ohara-d28-a1b-s4a STATE_REPO= PIN= NODE=worker-9 MEM=96G CPUS=8 CODE=$C bash $C/scripts/launch/hf_pusher.sh" \
  -- examples/pretrain_hybrid.py --preset fsdp_full_fast --set data.source=$O/data/v2-s4a.json --set data.prefetch=128 --set batch.total_tokens=2e10 --set batch.seq_len=32768 --set optim.matrix_lr=3e-3 --set optim.weight_decay=0.1 --set optim.muon_update_scale=moonlight --set optim.adam_matrix_lr=0.004 --set optim.adam_matrix_weight_decay=0.025 --set optim.unembedding_lr=0.008 --set optim.embedding_lr=0.3 --set optim.ngram_weight_decay=0.0 --set optim.grad_clip=0.5 --set optim.momentum_start=0.95 --set optim.momentum=0.95 --set optim.momentum_warmup_steps=0 --set schedule.warmup_steps=0 --set schedule.decay_shape=1-sqrt --set schedule.final_lr_fraction=0.05 --set schedule.decay_fraction=0.5238 --set schedule.global_total_steps=28610 --set schedule.global_step_tokens=7340032 --set checkpoint.interval_minutes=20 --set checkpoint.keep_temporary=1 --set checkpoint.every=0 --set checkpoint.keep_last=1 --set checkpoint.milestones=\(0.25\,0.5\,0.75\,1.0\) --set checkpoint.full_milestones=\(\'100pct\'\,\) --set checkpoint.weights_dtype=bf16 --set checkpoint.async_save=False --set logging.wandb_project=ohara-pretrain --set logging.wandb_mode=online --set logging.log_every=10 --set model.overrides.z_loss=1e-4 --set model.overrides.eos_token_id=151643 --set runtime.precision=bf16 --set schedule.step_offset=25885 --set checkpoint.dir=$R/ckpt --set checkpoint.init_from=$O/runs/s3b/ckpt/step_00002384 --set logging.run_name=s4a-d28 --set context.forward=model --set eval.source=$O/data/val.json --set eval.seq_len=4096 --set eval.extra_seq_lens=\(8192\,32768\) --set eval.micro_batch=1 --set eval.every=250 --set bench.enabled=True --set bench.every=500 $ABF
