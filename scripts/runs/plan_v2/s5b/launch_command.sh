R=/data/users/shubham/ohara-ar/runs/s5b
O=/data/users/shubham/ohara-ar
C=${CODE:-/data/users/shubham/ohara-ar/runs/s3b/code}   # ABF + CP pre-hook fix (P25)
# Plan v2 S5 (s5b): gentle context extension after S4a (coordinator, Nov 8; INCIDENTS P27 recipe): 128k, 3B tokens (238 steps; cut from 6B for speed, coordinator 06:50), from S5a final.
# CP=2 (long_context.forward, selective recompute), fsdp_full_fast (architecture flags!) + compile none + no CUDA graphs,
# ABF theta 1e6. LR: constant x0.05 of the stage-1 peak (S4a's floor) with a 50-step linear warmup; routers/gates/mHC
# mixers (Adam matrices) at 0.1x for the whole stage (0.0004 instead of 0.004). Batch 12,582,912 tokens.
# Router bias FROZEN at S4a's 32k-calibrated value (runtime.router_bias_update=False): the per-step quantile solve
# oscillates past 32k (INCIDENTS P29). Retry approved by the coordinator 06:05 UTC Nov 8.
ABF=${ABF:?set ABF to the theta override flags, e.g. "--set model.overrides.long_rope_theta=1e6"}
POOL=${POOL:-worker-[0-8,10-16]}  # worker-9: pushers, worker-17: evals
cd $R && exec python3 $C/scripts/cluster/supervise.py --run-dir $R --workdir $C --name s5b \
  --pool "$POOL" --nodes 16 --min-nodes 8 --max-micro-batch 1 --batch-tokens 12582912 --seq-len 131072 --cp 2 \
  --time 48:00:00 --upsize-after 1800 \
  --pusher-cmd "RUN_NAME=s5b RUN=$R MODEL_REPO=joey00072/ohara-d28-a1b-s5 STATE_REPO= PIN= NODE=worker-9 MEM=96G CPUS=8 CODE=$C bash $C/scripts/launch/hf_pusher.sh" \
  -- examples/pretrain_hybrid.py --preset fsdp_full_fast --set runtime.compile=none --set runtime.cuda_graphs=False --set data.source=$O/data/v2-s5b.json --set data.prefetch=32 --set batch.total_tokens=3e9 --set batch.seq_len=131072 --set optim.matrix_lr=3e-3 --set optim.weight_decay=0.1 --set optim.muon_update_scale=moonlight --set optim.adam_matrix_lr=0.0004 --set optim.adam_matrix_weight_decay=0.025 --set optim.unembedding_lr=0.008 --set optim.embedding_lr=0.3 --set optim.ngram_weight_decay=0.0 --set optim.grad_clip=0.5 --set optim.momentum_start=0.95 --set optim.momentum=0.95 --set optim.momentum_warmup_steps=0 --set schedule.lr_scale=0.05 --set schedule.warmup_steps=50 --set schedule.decay_fraction=0.0 --set schedule.decay_shape=linear --set schedule.final_lr_fraction=1.0 --set checkpoint.dir=$R/ckpt --set checkpoint.init_from=$O/runs/s5a/ckpt/step_00000238 --set checkpoint.interval_minutes=20 --set checkpoint.keep_temporary=1 --set checkpoint.every=0 --set checkpoint.keep_last=1 --set checkpoint.milestones=\(0.5\,1.0\) --set checkpoint.full_milestones=\(\'100pct\'\,\) --set checkpoint.weights_dtype=bf16 --set checkpoint.async_save=False --set logging.wandb_project=ohara-pretrain --set logging.run_name=s5b-d28 --set logging.wandb_mode=online --set logging.log_every=5 --set model.overrides.z_loss=1e-4 --set model.overrides.eos_token_id=151643 --set runtime.precision=bf16 --set parallel.cp=2 --set context.forward=cp --set context.recompute=selective --set context.offload=False --set eval.source= --set bench.enabled=False $ABF
