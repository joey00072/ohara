# SFT stage S2 of Ohara-D28-A1B (opus_sft_recipe.md §3.3): 128k packed rows (sft-prep/s2.json: every 32k-128k
# example, the long slice, a 50% replay of S1's mix), the last ~15% of the token-passes, entirely inside the decay.
# Forward: long_context.forward at CP=1 (the only CP size the document mask supports), selective recompute with the
# layer inputs offloaded to pinned host memory, eager (no compile / CUDA graphs). 131,072 tokens per GPU per
# micro-batch: ~1 MiB/token of saved activations (stage2.md) ~ 128 GiB, less with offload, + ~100 GB static.
# Batch: $S2_ROWS rows (default 16 = 2,097,152 tokens, ~0.89x S1's step) on 4 nodes (16 GPUs; also 2 / 1 node with
# accumulation). CP=1 needs one row per GPU, so 18 rows (the recipe's figure) cannot fill whole 4-GPU nodes.
# LR: continues the global schedule from sft_s1 (step_offset = S1 steps, each S2 step = S2_BATCH/S1_BATCH global
# steps), linear to 0 at the end. INIT_FROM: sft_s1's final full checkpoint (optimizer state included); no
# special-token re-init. Checkpoints: fp32 weights every S2_EVERY steps (4 evenly spaced, the last = final step,
# ~250 global steps apart: the last 3 are averaged by scripts/sft/average_checkpoints.py), full at 100pct.
O=/data/users/shubham/ohara-ar; R=$O/runs/sft_s2; D=$O/data
INIT=$(cat $R/INIT_FROM) || { echo "no $R/INIT_FROM"; exit 1; }
. $O/runs/sft-chain/plan.env || { echo "no $O/runs/sft-chain/plan.env"; exit 1; }
# P-layer top-k: the value ctx256k trained with ($O/runs/ctx256k/TOPK, default 256; scripts/long_context/chain.sh).
TOPK=$(cat $O/runs/ctx256k/TOPK 2>/dev/null || echo 256)
NODES=$(( S2_ROWS / 4 ))
cd $R && exec python3 $R/code/scripts/cluster/supervise.py --run-dir $R --workdir $R/code --name sft_s2 \
  --pool 'worker-[0-17]' --nodes $NODES --min-nodes 1 --max-micro-batch 1 --batch-tokens $S2_BATCH --seq-len 131072 \
  --time 48:00:00 --upsize-after 1800 \
  --pusher-cmd 'RUN_NAME=sft_s2 MODEL_REPO=joey00072/ohara-d28-a1b-sft STATE_REPO= PIN= CODE=/data/users/shubham/ohara-ar/ohara bash /data/users/shubham/ohara-ar/ohara/scripts/launch/hf_pusher.sh' \
  -- examples/pretrain_hybrid.py --preset sft_s2 --set parallel.cp=1 --set context.forward=cp --set context.recompute=selective --set context.offload=True --set runtime.compile=none --set runtime.cuda_graphs=False --set data.source=${S2_MANIFEST:-$O/sft-prep/s2.json} --set data.prefetch=16 --set batch.seq_len=131072 --set batch.total_tokens=$S2_TOKENS --set schedule.global_total_steps=$GLOBAL_STEPS --set schedule.step_offset=$S2_OFFSET --set schedule.global_step_tokens=$GLOBAL_STEP_TOKENS --set schedule.lr_scale=0.1 --set schedule.ngram_lr_scale=0.05 --set schedule.warmup_steps=$WARMUP --set schedule.decay_fraction=$DECAY_FRACTION --set schedule.decay_shape=linear --set optim.matrix_lr=3e-3 --set optim.weight_decay=0.1 --set optim.muon_update_scale=moonlight --set optim.adam_matrix_lr=0.004 --set optim.adam_matrix_weight_decay=0.025 --set optim.unembedding_lr=0.008 --set optim.embedding_lr=0.3 --set optim.ngram_weight_decay=0.0 --set optim.grad_clip=0.5 --set optim.momentum_start=0.95 --set optim.momentum=0.95 --set optim.momentum_warmup_steps=0 --set sft.enabled=True --set sft.init_special_tokens=False --set checkpoint.dir=$R/ckpt --set checkpoint.init_from=$INIT --set checkpoint.interval_minutes=30 --set checkpoint.keep_temporary=2 --set checkpoint.every=$S2_EVERY --set checkpoint.every_kind=weights --set checkpoint.keep_last=1 --set checkpoint.milestones=\(1.0\,\) --set checkpoint.full_milestones=\(\'100pct\'\,\) --set checkpoint.weights_dtype=fp32 --set checkpoint.async_save=False --set logging.wandb_project=ohara-pretrain --set logging.run_name=sft-s2 --set logging.wandb_mode=online --set logging.log_every=5 --set model.overrides.z_loss=1e-4 --set model.overrides.router_aux_coef=1e-3 --set model.overrides.quantile_balancing=True --set model.overrides.eos_token_id=151643 --set model.overrides.document_mask=True --set model.overrides.topk=$TOPK --set runtime.precision=bf16 --set eval.source= --set bench.enabled=False
