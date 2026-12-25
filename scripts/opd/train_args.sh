# Trainer flags shared by the OPD smoke and stage runs (source it; sets TRAIN_ARGS).
# Architecture flags = the SFT launch (scripts/sft/runs/sft32k/launch_command.sh; P26 preset trap): fsdp_full_fast,
# z_loss 1e-4, eos 151643, ABF long_rope_theta 1e6, document_mask. Optimizer = SFT's with WD 0 (RL/OPD practice).
# Required env: SEQ ROWS STEPS LR_SCALE WARMUP INIT OUT LOOP NAME. Optional: CKPT_DIR, EXTRA.
# MoE router frozen during OPD (coordinator-approved default): weights (opd.freeze_router) and the quantile bias;
# the bias update switches on automatically if median max expert load > opd.bias_unfreeze_load (3).
TRAIN_ARGS=(examples/pretrain_hybrid.py --preset fsdp_full_fast
  --set data.source=synthetic --set batch.seq_len=$SEQ --set batch.micro_batch=1
  --set batch.batch_tokens=$((ROWS * SEQ)) --set batch.total_tokens=$((ROWS * SEQ * STEPS))
  --set optim.matrix_lr=3e-3 --set optim.weight_decay=0.0 --set optim.muon_update_scale=moonlight
  --set optim.adam_matrix_lr=0.004 --set optim.adam_matrix_weight_decay=0.0 --set optim.unembedding_lr=0.008
  --set optim.embedding_lr=0.3 --set optim.ngram_weight_decay=0.0 --set optim.grad_clip=0.5
  --set optim.momentum_start=0.95 --set optim.momentum=0.95 --set optim.momentum_warmup_steps=0
  --set schedule.lr_scale=$LR_SCALE --set schedule.ngram_lr_scale=0.05 --set schedule.warmup_steps=$WARMUP
  --set schedule.decay_fraction=0.0 --set checkpoint.init_from=$INIT --set checkpoint.dir=${CKPT_DIR:-}
  --set model.overrides.z_loss=1e-4 --set model.overrides.eos_token_id=151643
  --set model.overrides.long_rope_theta=1e6 --set model.overrides.document_mask=True --set runtime.precision=bf16
  --set runtime.router_bias_update=False --set opd.freeze_router=True --set context.forward=model --set eval.source=
  --set bench.enabled=False --set logging.log_every=1 --set logging.out_dir=$OUT/train
  --set logging.run_name=$NAME --set opd.enabled=True --set opd.config=$LOOP)
# shellcheck disable=SC2206
TRAIN_ARGS+=(${EXTRA:-})
