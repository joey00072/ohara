# Ladder result schema (`ohara.scaling.result/1`)

`scripts/ladder/ladder.py` (the scaling ladder on the production trainer, `ohara/pretrain/train.py`)
writes **one JSON file per branch**:

```
<results-dir>/<tag>_T<branch_tokens / 1e9>B.json
```

The default `tag` is `<variant>_w<width>_s<seed>`. Pass `--tag` to name trunks by study, for example
`ladder_w1024_lr4.9e-3`. A trunk's branches share the tag, which serves as the trunk id. Files are
written atomically (`.tmp` first, then a rename). A restarted job skips branches whose file exists.
Next to the branch files, `<tag>_trunk_time.json` holds the per-step trunk wall times. It is used to
account the trunk cost of a resumed job.

## What a branch is

The trunk trains with linear warmup (`schedule.warmup_steps`) and then a constant LR. Branch `T`
starts from the trunk state after `start = T_steps − round(decay_fraction · T_steps)` steps, where
`T_steps = round(T / batch_tokens)`. It then runs `1-sqrt` decay to zero over the remaining steps:
`WarmupStableDecayScheduler(max_iters=T_steps, warmdown_ratio=decay/T_steps, final_lr_fraction=0)`,
the stage-1 schedule shape. Each branch is validated, and then the full training state is restored
from host memory. That state covers FP32 masters, optimizer state, router biases, data position and
health-check state. The branch's data continues the trunk's stream, so after the restore the trunk
sees the same batches. Every branch is therefore the model a standalone WSD run of `T` tokens would
produce, given the same data order.

## Fields

| field | meaning |
|---|---|
| `schema` | `"ohara.scaling.result/1"` |
| `tag` | trunk id (shared by all branches of one trunk) |
| `arch`, `variant` | `model.variant`, e.g. `kda_final_relsfg_moe`, `final_v2_moe` |
| `layout`, `encoder_layers` | layer-kind string (K/S/F/G/P) and encoder length |
| `width`, `layers`, `heads`, `head_dim` | hidden size, layer count, query heads (`width / 128`), 128 |
| `kv_heads`, `swa_kv_heads` | KV heads of F/G layers (global) and of S layers |
| `num_experts`, `top_k`, `expert_dim` | routed MoE shape |
| `shared_expert_dim` | width of the always-on shared expert. Set it with `model.overrides.shared_expert_dim`: 0 means `expert_dim`, > 0 is an explicit width (pin it in granularity sweeps), < 0 disables the shared expert (recorded as 0) |
| `vocab_size`, `seq_len` | vocabulary rows, training sequence length |
| `params_active_nonembed` | **N**: active matmul weights of the layers, n-gram projections and readouts. Routed experts count at `top_k / num_experts`. Excludes token embedding, LM head, n-gram lookup tables and MTP. Computed as `HybridCED.num_scaling_params()["active_transformer_matrices"]` |
| `params_active_total` | `params_active_nonembed` + token embedding + LM head |
| `params_total` | every parameter, including all experts and the n-gram tables |
| `params_ngram_tables`, `params_embedding`, `params_lm_head` | the parts excluded from N |
| `fwd_flops_per_token_nonembed` | **F**: forward FLOPs per token, `2·N + attention + selection`. Excludes embeddings and the LM head. Attention counts every causal key of a full layer (no ½ for the triangle, the nanochat/PaLM convention): `4·heads·128·keys` with keys = `seq_len` (F/G), `topk + window` (P), `window` (S), or `64 + 192` (K/KDA). Source: `HybridCED.flop_counts(seq_len)["forward_nonembed"]` |
| `fwd_flops_per_token_attention` | the attention + top-k selection part of the above |
| `train_flops_per_token` | the trainer's MFU numerator: `6·(N + LM head) + 3·attention + selection` (+ MTP) |
| `train_flops_per_token_6n` | `6 · params_active_nonembed` |
| `batch_tokens`, `micro_batch` | global batch in tokens, sequences per GPU per micro-step |
| `matrix_lr` | peak Muon LR, `optim.matrix_lr`, **in the units of `muon_update_scale`** (below) |
| `muon_update_scale` | `"moonlight"` (stage-1 default) or `"nanochat"` |
| `adam_lrs` | `{group: peak lr}` for every AdamW group, as applied: `embedding`, `unembedding`, `norms_and_scalars`, `adam_matrices`, `ngram`. Width scaling is included |
| `weight_decay` | Muon decoupled weight decay |
| `warmup_steps`, `decay_shape`, `decay_fraction` | schedule (`decay_fraction` = decay steps / branch steps; CLI `--decay-fraction`, default 0.25) |
| `seed`, `data_seed` | `runtime.seed` (initialisation) and `data.seed` (data order) |
| `data_source`, `eval_source` | training data and validation set (manifest or `.bin`) |
| `branch_tokens`, `branch_steps` | total tokens and optimizer steps at the end of this branch |
| `branch_start_step`, `branch_start_tokens` | where the branch leaves the trunk |
| `val_bpb`, `val_loss` | pooled bits per byte and nats per token on the fixed validation set after the decay. All sources are pooled, weighted by bytes and tokens |
| `val_sources`, `val_loss_sources` | `{source: bpb}`, `{source: loss}` per validation source (one entry for a `.bin`) |
| `pre_decay_val_bpb` | pooled bpb of the trunk at the branch point |
| `train_loss` | mean training loss (cross-entropy plus auxiliary) over the last 10% of the branch's steps; `train_loss_last` is the last step's |
| `skipped_steps` | non-finite / health-skipped steps so far |
| `wall_clock_s` | **training-only** seconds of the equivalent standalone run: trunk step time up to `branch_start_step`, plus the branch's steps. Includes the compile/CUDA-graph warmup of the first steps. Excludes evaluations |
| (resumed trunks) | after a restart, `wall_clock_s` adds the earlier job's recorded trunk step times (`<tag>_trunk_time.json`, compile-heavy first steps included: GPU time really spent); `startup_s` is this job's only |
| `wall_clock_total_s` | `startup_s` + `wall_clock_s` + trunk evaluations up to the branch point + this branch's evaluation |
| `startup_s` | process start to the first training step (imports, NCCL, model build) |
| `gpu_count`, `gpu_type` | ranks and device name |
| `gpu_hours`, `gpu_hours_train` | `wall_clock_total_s · gpu_count / 3600` and `wall_clock_s · gpu_count / 3600`. **Cumulative**: they include the trunk cost up to the branch, see fit_inputs.md |
| `job_elapsed_s` | real elapsed seconds of this job when the branch was written. The ladder's actual cost, with the trunk shared |
| `tokens_per_s`, `tokens_per_s_per_gpu` | steady state: every step this job ran except its first 5 (trunk and this branch) |
| `mfu` | `tokens_per_s · train_flops_per_token / (gpu_count · peak_flops_per_gpu)` (the trainer's estimator) |
| `mfu_6n` | the same with `6 · params_active_nonembed` |
| `steady_steps`, `peak_flops_per_gpu` | steps behind the rates; 2.5e15 (GB300 dense BF16) |
| `peak_memory_gb` | `torch.cuda.max_memory_allocated` on rank 0 |
| `parallel` | mesh dimensions |
| `code` | `{git_commit, source_sha1}`. `source_sha1` hashes every `ohara/**/*.py`, `examples/arch_search.py` and `scripts/ladder/*.py` as run. `git_commit` is null on a copied tree |
| `command`, `slurm_job_id` | launch command line and Slurm job |
| `config`, `model_config` | the full `PretrainConfig` and hybrid `Config` |

## LR units

`optim.matrix_lr` is the absolute peak Muon rate in the units of `optim.muon_update_scale`. The
default is `"moonlight"`, the stage-1 recipe. Each orthogonalized update is multiplied by
`matrix_lr · 0.2 · sqrt(max(rows, cols))`, so the update RMS is about `0.2 · matrix_lr` at any shape.
Weight decay is decoupled as `matrix_lr · weight_decay`.

- Expert stacks are scaled per expert matrix. The `w13` layout scales the gate and up halves
  separately.
- With the stage-1 `optimizer_layout: qwen` (the trainer default), q/k/v are orthogonalized one head
  at a time, so their `rows` is 128.

These are the same units as W7's `lr* = 9.4e-3·(w/768)^-0.35·(D/1e9)^-0.16`: W7 ran
`--muon-scale moonlight`. `optim.lr_batch_scaling` is off by default, so `matrix_lr` is used as
given.

The AdamW rates are given at width 768 and multiplied by `sqrt(768 / width)`:

| group | rate at width 768 |
|---|---|
| `embedding` | 0.3 |
| `unembedding` | 0.008 |
| `adam_matrices` | 0.004 (`optim.adam_matrix_lr`) |

`norms_and_scalars` trains at `0.01 · scalar_lr` and is not width-scaled. The recorded `adam_lrs` are
the applied values.
