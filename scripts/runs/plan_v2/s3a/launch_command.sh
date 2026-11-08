R=/data/users/shubham/ohara-ar/runs/s3a
O=/data/users/shubham/ohara-ar
C=$O/runs/s2/code   # S3a runs S2's code snapshot (S2 + the P7 watchdog fix + the 4k validator, P14)
# Plan v2 S3a (docs/pretrain/plan_v2.md §3, §6): 60B at 8k, the first 60B of the global 1-sqrt decay (LR x1.0 -> 0.298),
# hot from S2's final full checkpoint (step 15894). Global schedule: 210B in 7,340,032-token steps, decay over the last
# 110B; S3a starts at global step 13624 (= 100B). Batch 6,291,456 (768 x 8k, micro 6): 9,537 steps.
# Data: data/v2-s3a.json continues S2's data state (skip = S2's consumed windows), bf16 head (S3a+).
# Pusher: weights only, on worker-9 with 96G (a 16G pusher deferred S2's full exports, P15).
POOL=${POOL:-worker-[0-8,10-17]}
cd $R && exec python3 $C/scripts/cluster/supervise.py --run-dir $R --workdir $C --name s3a \
  --pool "$POOL" --nodes 16 --min-nodes 8 --max-micro-batch 6 --batch-tokens 6291456 --seq-len 8192 \
  --time 48:00:00 --upsize-after 1800 \
  --pusher-cmd "RUN_NAME=s3a RUN=$R MODEL_REPO=joey00072/ohara-d28-a1b-s3a STATE_REPO= PIN= NODE=worker-9 MEM=96G CPUS=8 CODE=$C bash $C/scripts/launch/hf_pusher.sh" \
  -- examples/pretrain_hybrid.py --preset fsdp_full_fast --set data.source=$O/data/v2-s3a.json --set batch.total_tokens=6e10 --set batch.seq_len=8192 --set optim.matrix_lr=3e-3 --set optim.weight_decay=0.1 --set optim.muon_update_scale=moonlight --set optim.adam_matrix_lr=0.004 --set optim.adam_matrix_weight_decay=0.025 --set optim.unembedding_lr=0.008 --set optim.embedding_lr=0.3 --set optim.ngram_weight_decay=0.0 --set optim.grad_clip=0.5 --set optim.momentum_start=0.95 --set optim.momentum=0.95 --set optim.momentum_warmup_steps=0 --set schedule.warmup_steps=0 --set schedule.decay_shape=1-sqrt --set schedule.final_lr_fraction=0.05 --set schedule.decay_fraction=0.5238 --set schedule.global_total_steps=28610 --set schedule.global_step_tokens=7340032 --set schedule.step_offset=13624 --set checkpoint.dir=$R/ckpt --set checkpoint.init_from=$O/runs/s2/ckpt/step_00015894 --set checkpoint.interval_minutes=15 --set checkpoint.keep_temporary=2 --set checkpoint.every=0 --set checkpoint.keep_last=1 --set checkpoint.milestones=\(0.25\,0.5\,0.75\,1.0\) --set checkpoint.full_milestones=\(\'100pct\'\,\) --set checkpoint.weights_dtype=bf16 --set logging.wandb_project=ohara-pretrain --set logging.run_name=s3a-d28 --set logging.wandb_mode=online --set logging.log_every=10 --set model.overrides.z_loss=1e-4 --set model.overrides.eos_token_id=151643 --set runtime.precision=bf16 --set checkpoint.async_save=False --set eval.source=$O/data/val.json --set eval.seq_len=4096 --set eval.extra_seq_lens=\(8192\,\) --set bench.enabled=True --set bench.every=1000 --set data.prefetch=512
