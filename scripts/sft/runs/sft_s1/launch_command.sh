# SFT stage S1 of Ohara-D28-A1B (docs/posttraining_research/opus_sft_recipe.md §0, §3.3-3.4): 32k packed rows
# (sft-prep/s1.json, per-conversation document mask), the first ~85% of the 16B token-passes. Model's own forward
# (fsdp_full + per-block CUDA graphs, micro-batch 1 = 32k tokens per GPU, as ctx32k), 72 rows = 2,359,296 tokens per
# step (splits over 18 / 9 / 6 nodes). LR: stage-1 groups at 0.1x (Muon 3e-4), n-gram tables 0.05x, 150-step warmup,
# constant, linear decay over the last 30% of the GLOBAL S1+S2 schedule: the decay starts inside S1 (pre_decay, full)
# and continues in sft_s2. Step plan: $O/runs/sft-chain/plan.env (scripts/sft/runs/plan_steps.py, written by
# scripts/sft/chain.sh). Loss: mean over every supervised token of the global batch (sft.enabled).
# INIT_FROM: ctx256k's final full checkpoint (100pct); special-token rows re-initialised once at init_from.
# Checkpoints: weights every 250 steps (bf16; the decay ones feed averaging), full at pre_decay and 100pct (S2's init).
O=/data/users/shubham/ohara-ar; R=$O/runs/sft_s1; D=$O/data
INIT=$(cat $R/INIT_FROM) || { echo "no $R/INIT_FROM"; exit 1; }
. $O/runs/sft-chain/plan.env || { echo "no $O/runs/sft-chain/plan.env"; exit 1; }
# P-layer top-k: the value ctx256k trained with ($O/runs/ctx256k/TOPK, default 256; scripts/long_context/chain.sh).
TOPK=$(cat $O/runs/ctx256k/TOPK 2>/dev/null || echo 256)
cd $R && exec python3 $R/code/scripts/cluster/supervise.py --run-dir $R --workdir $R/code --name sft_s1 \
  --pool 'worker-[0-17]' --nodes 18 --min-nodes 6 --max-micro-batch 1 --batch-tokens $S1_BATCH --seq-len 32768 \
  --time 48:00:00 --upsize-after 1800 \
  --pusher-cmd 'RUN_NAME=sft_s1 MODEL_REPO=joey00072/ohara-d28-a1b-sft STATE_REPO= PIN= CODE=/data/users/shubham/ohara-ar/ohara bash /data/users/shubham/ohara-ar/ohara/scripts/launch/hf_pusher.sh' \
  -- examples/pretrain_hybrid.py --preset sft_s1 --set data.source=${S1_MANIFEST:-$O/sft-prep/s1.json} --set data.prefetch=64 --set batch.seq_len=32768 --set batch.total_tokens=$S1_TOKENS --set schedule.global_total_steps=$GLOBAL_STEPS --set schedule.step_offset=0 --set schedule.global_step_tokens=$GLOBAL_STEP_TOKENS --set schedule.lr_scale=0.1 --set schedule.ngram_lr_scale=0.05 --set schedule.warmup_steps=$WARMUP --set schedule.decay_fraction=$DECAY_FRACTION --set schedule.decay_shape=linear --set optim.matrix_lr=3e-3 --set optim.weight_decay=0.1 --set optim.muon_update_scale=moonlight --set optim.adam_matrix_lr=0.004 --set optim.adam_matrix_weight_decay=0.025 --set optim.unembedding_lr=0.008 --set optim.embedding_lr=0.3 --set optim.ngram_weight_decay=0.0 --set optim.grad_clip=0.5 --set optim.momentum_start=0.95 --set optim.momentum=0.95 --set optim.momentum_warmup_steps=0 --set sft.enabled=True --set sft.init_special_tokens=True --set checkpoint.dir=$R/ckpt --set checkpoint.init_from=$INIT --set checkpoint.interval_minutes=30 --set checkpoint.keep_temporary=2 --set checkpoint.every=250 --set checkpoint.every_kind=weights --set checkpoint.keep_last=1 --set checkpoint.milestones=\(0.25\,0.5\,0.75\,1.0\) --set checkpoint.full_milestones=\(\'pre_decay\'\,\'100pct\'\) --set checkpoint.weights_dtype=bf16 --set checkpoint.async_save=False --set logging.wandb_project=ohara-pretrain --set logging.run_name=sft-s1 --set logging.wandb_mode=online --set logging.log_every=10 --set model.overrides.z_loss=1e-4 --set model.overrides.router_aux_coef=1e-3 --set model.overrides.quantile_balancing=True --set model.overrides.eos_token_id=151643 --set model.overrides.document_mask=True --set model.overrides.topk=$TOPK --set runtime.precision=bf16 --set context.forward=model --set eval.source= --set bench.enabled=False
