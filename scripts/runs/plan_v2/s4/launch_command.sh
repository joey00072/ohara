R=/data/users/shubham/ohara-ar/runs/s4
O=/data/users/shubham/ohara-ar
C=${CODE:-/data/users/shubham/ohara-ar/runs/s3b/code}
# Plan v2 S4 (plan_v2.md §3, §4, §6): 20B at 128k, LR x0.141 -> 0.05 (the end of the global decay; step_offset 25885),
# hot from S3b's final full checkpoint. Context parallelism 2 (65,536 tokens per GPU) through
# ohara.pretrain.long_context.forward, selective recompute. Batch 12,582,912 = 96 x 128k (32 CP groups of 2 on 16
# nodes, 3 sequences each, micro 1). RoPE: ABF theta 1e6 on F/G/P (as S3b). In-trainer val/bench are off under CP
# (as ctx256k); the long-context eval and the full base suite run on the final checkpoint.
ABF=${ABF:?set ABF to the theta override flags (or ABF=none)}
[ "$ABF" = none ] && ABF=""
POOL=${POOL:-worker-[0-8,10-16]}  # worker-9: pushers (P8), worker-17: evals
cd $R && exec python3 $C/scripts/cluster/supervise.py --run-dir $R --workdir $C --name s4 \
  --pool "$POOL" --nodes 16 --min-nodes 8 --max-micro-batch 1 --batch-tokens 12582912 --seq-len 131072 --cp 2 \
  --time 48:00:00 --upsize-after 1800 \
  --pusher-cmd "RUN_NAME=s4 RUN=$R MODEL_REPO=joey00072/ohara-d28-a1b-s4 STATE_REPO= PIN= NODE=worker-9 MEM=96G CPUS=8 CODE=$C bash $C/scripts/launch/hf_pusher.sh" \
  -- examples/pretrain_hybrid.py --preset fsdp_full_fast --set runtime.compile=none --set runtime.cuda_graphs=False --set data.source=$O/data/v2-s4.json --set data.prefetch=32 --set batch.total_tokens=2e10 --set batch.seq_len=131072 --set optim.matrix_lr=3e-3 --set optim.weight_decay=0.1 --set optim.muon_update_scale=moonlight --set optim.adam_matrix_lr=0.004 --set optim.adam_matrix_weight_decay=0.025 --set optim.unembedding_lr=0.008 --set optim.embedding_lr=0.3 --set optim.ngram_weight_decay=0.0 --set optim.grad_clip=0.5 --set optim.momentum_start=0.95 --set optim.momentum=0.95 --set optim.momentum_warmup_steps=0 --set schedule.warmup_steps=0 --set schedule.decay_shape=1-sqrt --set schedule.final_lr_fraction=0.05 --set schedule.decay_fraction=0.5238 --set schedule.global_total_steps=28610 --set schedule.global_step_tokens=7340032 --set checkpoint.interval_minutes=20 --set checkpoint.keep_temporary=1 --set checkpoint.every=0 --set checkpoint.keep_last=1 --set checkpoint.milestones=\(0.25\,0.5\,0.75\,1.0\) --set checkpoint.full_milestones=\(\'100pct\'\,\) --set checkpoint.weights_dtype=bf16 --set checkpoint.async_save=False --set logging.wandb_project=ohara-pretrain --set logging.wandb_mode=online --set logging.log_every=10 --set model.overrides.z_loss=1e-4 --set model.overrides.eos_token_id=151643 --set runtime.precision=bf16 --set schedule.step_offset=25885 --set checkpoint.dir=$R/ckpt --set checkpoint.init_from=$O/runs/s3b/ckpt/step_00002384 --set logging.run_name=s4-d28 --set parallel.cp=2 --set context.forward=cp --set runtime.cuda_graphs=False --set runtime.compile=none --set context.recompute=selective --set context.offload=False --set eval.source= --set bench.enabled=False $ABF
