# SFT of Ohara-D28-A1B at 32k (coordinator, Nov 8): one stage (the recipe's S1) from the plan-v2 base S4a final
# (runs/s4a/ckpt/step_00001589, 32k-trained; the 128k extension failed, P27), on sft-prep/s1.json (32k packed rows,
# loss masks, per-conversation document mask). No S2: 128k rows exceed the base's trained length.
# Architecture = S4a exactly (P26 preset trap): --preset fsdp_full_fast (gated_norm, optimizer_layout=qwen,
# fused_norm_rope) + z_loss 1e-4 + eos 151643 + ABF long_rope_theta=1e6 (F/G/P; S layers 10k). SFT adds only
# document_mask=True (attention masking, no parameters).
# Batch: 64 rows x 32k = 2,097,152 tokens/step (micro 1; accum 1 on 16 nodes, 2 on 8). 13.6B tokens = 6485 steps.
# LR (opus_sft_recipe.md 3.4): stage-1 base LRs at lr_scale 0.1 (Muon 3e-4), n-gram tables 0.05x, 150-step warmup,
# constant, linear decay to 0 over the last 30%. Local schedule (no global slice).
# Checkpoints (P19: /data ~850 GB free): one 202 GB temporary every 20 min, weights (bf16, ~48 GB) every 250 steps
# keeping the last 3 (for averaging), a weights milestone at 50% and the full final (100pct).
# Code: runs/s3b/code snapshot (ABF + CP pre-hook fix + SFT trainer support), with ohara/serve.py and
# ohara/models/hybrid/decode.py from the SFT thread (E5/E7 fixes; not imported by the trainer).
# Knobs (env): RUN, CODE, POOL, NODES, MIN_NODES, DATA, INIT, TOKENS, INIT_SPECIAL, CKPT_DIR (empty = no saves),
# PUSHER (none = no HF pusher), NAME, EXTRA (extra --set args), MAX_FAILURES.
O=/data/users/shubham/ohara-ar
R=${RUN:-$O/runs/sft}
C=${CODE:-$R/code}
POOL=${POOL:-worker-[0-8,10-16]}  # worker-9: pushers (P8), worker-17: evals
DATA=${DATA:-$O/sft-prep/s1.json}
INIT=${INIT:-$O/runs/s4a/ckpt/step_00001589}
TOKENS=${TOKENS:-1.36e10}
INIT_SPECIAL=${INIT_SPECIAL:-True}
# Re-initialise only the chat tokens the base never trained. Smoke 1 (job 4742) logged the S4a rows' norms
# (trained-row mean 152): <|im_start|>/<|im_end|> 4e-5 (dead) -> re-init; <tool_call>/<tool_response> pairs 21-58
# and <think>/</think> 202/193 are trained (mid-training reasoning/agent text) -> kept.
SPECIAL_IDS=${SPECIAL_IDS:-\(151644\,151645\)}
# Router-bias (quantile balancing) update: frozen by default (coordinator 06:05 Nov 8: the bias solve oscillates on
# skewed batches, root cause of the 128k collapse; SFT chat batches are skewed too). Smoke results: INCIDENTS S20.
BIAS_UPDATE=${BIAS_UPDATE:-False}
CKPT_DIR=${CKPT_DIR-$R/ckpt}
NAME=${NAME:-sft}
PUSH=(--pusher-cmd "RUN_NAME=$NAME RUN=$R MODEL_REPO=joey00072/ohara-d28-a1b-sft STATE_REPO= PIN= NODE=worker-9 MEM=96G CPUS=8 CODE=$C bash $C/scripts/launch/hf_pusher.sh")
[ "${PUSHER:-}" = none ] && PUSH=()
TRAIN=(examples/pretrain_hybrid.py --preset fsdp_full_fast --set data.source=$DATA --set data.prefetch=64 --set batch.total_tokens=$TOKENS --set batch.seq_len=32768 --set optim.matrix_lr=3e-3 --set optim.weight_decay=0.1 --set optim.muon_update_scale=moonlight --set optim.adam_matrix_lr=0.004 --set optim.adam_matrix_weight_decay=0.025 --set optim.unembedding_lr=0.008 --set optim.embedding_lr=0.3 --set optim.ngram_weight_decay=0.0 --set optim.grad_clip=0.5 --set optim.momentum_start=0.95 --set optim.momentum=0.95 --set optim.momentum_warmup_steps=0 --set schedule.lr_scale=0.1 --set schedule.ngram_lr_scale=0.05 --set schedule.warmup_steps=150 --set schedule.decay_fraction=0.3 --set schedule.decay_shape=linear --set schedule.final_lr_fraction=0.0 --set sft.enabled=True --set sft.init_special_tokens=$INIT_SPECIAL --set sft.special_token_ids=$SPECIAL_IDS --set checkpoint.dir=$CKPT_DIR --set checkpoint.init_from=$INIT --set checkpoint.interval_minutes=20 --set checkpoint.keep_temporary=1 --set checkpoint.every=250 --set checkpoint.every_kind=weights --set checkpoint.keep_last=3 --set checkpoint.milestones=\(0.5\,1.0\) --set checkpoint.full_milestones=\(\'100pct\'\,\) --set checkpoint.weights_dtype=bf16 --set checkpoint.async_save=False --set logging.wandb_project=ohara-pretrain --set logging.wandb_mode=online --set logging.log_every=10 --set logging.run_name=$NAME-d28 --set model.overrides.z_loss=1e-4 --set model.overrides.eos_token_id=151643 --set model.overrides.long_rope_theta=1e6 --set model.overrides.document_mask=True --set runtime.precision=bf16 --set runtime.router_bias_update=$BIAS_UPDATE --set context.forward=model --set eval.source=$O/data/val.json --set eval.seq_len=4096 --set eval.micro_batch=1 --set eval.every=500 --set bench.enabled=False)
# shellcheck disable=SC2206
TRAIN+=(${EXTRA:-})
if [ "${CHECK:-0}" = 1 ]; then  # P26 guard: the model config these flags build vs the base checkpoint's (CPU)
  cd $C && exec ${PY:-python3} -I scripts/sft/runs/sft32k/check_config.py --base $(dirname $INIT)/config.json --world 64 -- "${TRAIN[@]:1}" --set batch.micro_batch=1 --set batch.batch_tokens=2097152  # (the supervisor injects these)
fi
cd $R && exec python3 $C/scripts/cluster/supervise.py --run-dir $R --workdir $C --name $NAME \
  --pool "$POOL" --nodes ${NODES:-16} --min-nodes ${MIN_NODES:-8} --max-micro-batch 1 --batch-tokens 2097152 \
  --seq-len 32768 --time 24:00:00 --upsize-after 1800 --max-failures ${MAX_FAILURES:-4} "${PUSH[@]}" \
  -- "${TRAIN[@]}"
