# Inputs to `scripts/scaling_v2/fit.py`

`fit.py` reads every `*.json` under the results directories you give it (recursively, skipping any
`analysis/` folder). It accepts three layouts:

1. **One branch per file.** This is what the trainer's `scripts/ladder/ladder.py` writes
   (`schema: "ohara.scaling.result/1"`, file `<tag>_T<tokens>B.json`). This is the primary format.
2. A **list** of branch records in one file.
3. A **trunk** record `{..., "branches": [{...}, ...]}`. Every branch inherits the trunk's top-level
   fields (`scripts/scaling_v2/synthetic.py` writes this format).

Unreadable files (for example, caught mid-write) and records missing a required field are reported
under "Input warnings" in `summary.md` and skipped. They never stop the fit.

## Fields

The canonical name comes first, followed by the aliases the reader also accepts. Only the first
three fields are required. Without the two shape fields marked † a record still counts toward the LR
fits, but not toward L(N, D), the isoflop frontier or the expert analysis.

| field | aliases | meaning |
|---|---|---|
| `width` | `hidden_size`, `d_model` | model width (required) |
| `branch_tokens` | `tokens`, `tokens_trained`, `D` | total tokens at the end of this branch's decay (required) |
| `val_bpb` | `bpb` | bits per byte on the fixed validation set at the end of the decay (required) |
| `params_active_nonembed` † | `params_active_transformer_matrices`, `active_transformer_matrices` | N: active matmul params, no embedding, LM head or n-gram tables |
| `fwd_flops_per_token_nonembed` † | `fwd_flops_nonembed` | F: forward FLOPs per token, no LM head, attention at `seq_len` (`HybridCED.flop_counts()["forward_nonembed"]`) |
| `study` | `sweep` | `lr`, `ladder`, `batch`, `experts`, `noise` or `smoke`. If absent, the tag's prefix before the first `_` or `-` is used when it is one of these, else `ladder` |
| `run_id` | `trunk_id`, `tag`, `run` | trunk identifier, shared by all branches of a trunk (default: file stem) |
| `arch` | `variant` | architecture variant, e.g. `kda_final_relsfg` |
| `num_experts`, `top_k`, `expert_dim`, `shared_expert_dim` | `experts`, `experts_per_token` | MoE shape. Together with `arch` (and `config_tag`) these define the model family |
| `config_tag` | `set` | free-form tag for any other config change (it splits the family) |
| `layers`, `heads`, `params_total`, `seq_len` | `num_layers`/`depth`, `num_heads`, `total_params`, `sequence_length` | reporting only |
| `batch_tokens` | `total_batch_size`, `global_batch_tokens` | global batch in tokens |
| `matrix_lr` | `lr`, `muon_lr`, `matrix_learning_rate` | Muon peak LR. The fit is unit-agnostic, but every run of a study must use the same units |
| `seed` | | data-order / init seed (default 0) |
| `decay_fraction` | | decay steps / branch steps (0.2 in every study) |
| `val_bpb_by_source` | `val_sources`, `val_bpb_sources` | {source: bpb}, used for the per-source checks |
| `wall_clock_s`, `gpu_count` | `train_time_sec`, `num_gpus`, `world_size` | used when `gpu_hours` is absent |
| `gpu_hours` | `branch_gpu_hours` | see "GPU-hours" below |
| `gpu_hours_train`, `branch_steps`, `branch_start_step`, `schema` | | used to split cumulative GPU-hours |
| `trunk_gpu_hours` | | trunk-format records only: trunk cost up to the last branch start |
| `tokens_per_sec` | `tokens_per_s`, `tok_per_s` | steady-state throughput, used for the expert time multiplier |
| `mfu` | | reported |

The reader also looks inside a nested `plan` or `args` dict for any missing field. This matches
the format of the older `scripts/ladder` and `examples/arch_search.py` results.

## GPU-hours

- Records with `schema` starting `ohara.scaling.result` (the trainer) have a **cumulative**
  `gpu_hours`: trunk time up to the branch start, plus the branch decay, plus startup and evals. Per
  trunk, `fit.py` counts the most expensive branch in full. For every other branch it adds only the
  decay share, `gpu_hours_train × (branch_steps − branch_start_step) / branch_steps`.
- Other records: per-branch `gpu_hours` (or `wall_clock_s × gpu_count / 3600`) are summed, plus the
  largest `trunk_gpu_hours` of the trunk.
- The report has one table per `study` and a total. Name trunks `<study>_...` (for example
  `lr_w1280_lr6e-3_s0`, `ladder_w2048_lr4.9e-3`, `experts_w768_E512`) or set `study`, so the costs
  land in the right row.

## Required conventions (from docs/scaling/method.md)

- One fixed validation set (same documents, same order) for every run of every study. Report bpb
  with Qwen3 token byte lengths.
- `decay_fraction` 0.2, 1-sqrt shape, decay to 0, for every branch the fit uses. The fit does not
  filter on these fields, so keep other shapes in a separate results directory.
- `branch_tokens` counts the trunk's tokens up to the branch start plus the decay tokens. It is the
  D of that model.
- Use the same LR units (`matrix_lr`) and the same `seq_len` (4096) within a study.

## Minimal example

```json
{"study": "ladder", "run_id": "ladder_w1280_lr6.1e-3", "arch": "kda_final_relsfg", "width": 1280,
 "num_experts": 256, "top_k": 8, "expert_dim": 320, "shared_expert_dim": 320,
 "params_active_nonembed": 261300000, "fwd_flops_per_token_nonembed": 607000000,
 "batch_tokens": 524288, "matrix_lr": 0.0061, "seed": 0,
 "branch_tokens": 4.0e9, "val_bpb": 0.93, "gpu_hours": 3.1, "tokens_per_sec": 120000}
```
