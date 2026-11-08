# Stage 2: context extension 4k -> 32k -> 256k (Ohara-D28-A1B)

> **ON HOLD (coordinator, Nov 6 23:45 UTC).** Do not start `runs/ctx-chain/chain.sh` or any ctx32k/ctx256k
> launch. The user is considering Plan v2 (branch again from stage-1 pre-decay: 100B stage 2, then a 90B decay
> with 4k->32k, then 128k). The long-context data below (`data/tokens/*`, decontam list
> `data/decontam/exclude-ctx-new.json`) is kept for reuse there.

Prepared Nov 5, 2026, to start as soon as mid-training (`runs/mid1`) ends; data and run dirs rebuilt
Nov 6 after the workspace deletion (INCIDENTS I55-I58). Background:
`docs/long_context_research/` (opus_methods.md §0/§8, opus_data.md, codex_*.md). Incidents:
`docs/pretrain/INCIDENTS.md` on the research branch, I46-I54.

## Decisions

### Positional encoding: keep stage-1 RoPE on F/G/P layers (theta 10k, unscaled), no YaRN, no temperature

The model rotates only 32 of each head's 128 dims (16 pairs, theta 10k). The other 96 dims are
NoPE. S layers never see distances over 128, so they never need scaling.

Why unscaled:

- **No unseen angles once we train at 32k.** The slowest pair has a wavelength of 35k tokens.
  Training at 32k shows it almost a full turn, and training at 256k shows every pair many full turns.
  Every rotation angle the model meets at 256k has then been trained on.
- **Short-context behaviour is unchanged at step 0.**
  - YaRN s=64 changes 4 frequency pairs and ramps 6 more.
  - Its x2 query temperature doubles every F/G/P logit at once.

  Both are distribution shifts the decayed checkpoint would have to absorb. Unscaled RoPE changes
  nothing until a sequence is longer than 4k.
- **No length ceiling.** YaRN s=64 caps the model at 256k; s=256 would be needed for 1M. Unscaled
  RoPE (like the research's NoPE arm) extrapolates without any frequency change.
- **One code path everywhere.** The 32k stage uses the model's own fused/compiled forward, which
  has no YaRN. The 256k CP forward, the eval and the HF export all use the same RoPE as stage 1.
  YaRN would have needed model, export and eval changes, all untested on GPU.
- **Why not NoPE (DroPE) or the log temperature, which the research ranks at least as high?**
  - Dropping RoPE on F/G/P removes position information the decayed model uses today.
  - A position-dependent query scale is new code in three forwards.

  Both need the ablations we cannot run before launch (no free GPUs). Unscaled RoPE is the arm
  with zero code and zero step-0 change. The QK-norm gains can learn a sharper softmax if long
  contexts need one.
- **Fallback.** YaRN on F/G/P stays available for the CP path (`context.yarn_factor`). The eval
  reads it back from the checkpoint's `trainer.json` (`--yarn run`).

### Recipe

| | ctx32k (2a) | ctx256k (2b) |
|---|---|---|
| Start | mid1 100pct (full, decayed) | ctx32k 100pct (full) |
| Tokens / steps | 25B / 1,986 | 35B / 2,781 |
| seq_len, CP | 32,768, CP=1 | 262,144, CP=4 (65,536 tokens per GPU) |
| Batch | 12,582,912 tokens (384 seqs), micro-batch 1; valid on 16/12/8 nodes | 12,582,912 (48 seqs), micro-batch 1; 16/12/8 nodes |
| Forward | model's own (`fsdp_full_fast`: per-block CUDA graphs, compile=blocks) | `long_context.forward` (`context.forward=cp`), selective recompute, eager, no graphs |
| LR (x stage-1 peak, all groups) | 20-step warmup (1%) to 0.05, constant, linear decay over the last 30% to a floor of 0.02 (`final_lr_fraction=0.4`) | starts at ctx32k's floor: 10-step warmup to 0.02, constant, linear decay over the last 30% to a floor of 0.01 (`final_lr_fraction=0.5`) |
| Data | 50% long, 7% synthetic, 43% mid1 replay | 58% long, 7% synthetic, 35% mid1 replay |
| Top-k selection | 256 (stage 1) | 256 by default; `runs/ctx256k/TOPK` overrides it (see below) |
| Precision | bf16 (FP8 head off) | bf16 |
| Evals in trainer | val.json + bench every 250/500 steps | off (they would run 256k without CP) |

LR follows Marin's 67B-A2B long-context cooldown (`ref/marin/experiments/june_tpu_67b_a2b/moe/moe_67b_a2b_d2560_cooldown_step39k_*.py`):
- hot optimizer from mid1's final full checkpoint;
- short warmup, never above the target (mid1 ends at LR 0, so step 0 is at 0);
- linear decay to an absolute floor, not to 0, so the next stage (ctx256k, then SFT) continues
  without a large re-warm.

Verified with the run code's config parser and `WarmupStableDecayScheduler`:

| Stage | Max multiplier | At 70% | End |
|---|---|---|---|
| ctx32k | 0.05 | 0.05 | 0.0200 |
| ctx256k | 0.02 | 0.02 | 0.0100 |

### Attention temperature: none at launch (Marin's qk_mult x (0.1 ln(64k/8k) + 1) not adopted)

Marin multiplied the query on every layer by 1.21 when it went from 8k to 64k. We do not, for these reasons:
- **Learnable QK-norm gains.** Marin's QK RMSNorm has no parameters, so `qk_mult` is its only logit
  scale. Ours is `x * (1 + w)` with a learned `w` per head dim on both q and k, so the model can learn
  a sharper softmax itself during 25B + 35B tokens if long contexts need one.
- **Only 5 of 28 layers see the whole context.** Layout `SSSSSFSSSSSSSFGPPPPPGPPPPPGP`:
  - 12 S layers use a 128-token window;
  - 11 P layers attend to the 128-token window plus the top-256 selected tokens.

  Their softmax covers a bounded number of keys at any length, so the log-n entropy argument does not
  apply. A fixed multiplier there is only a step-0 shift on a fully decayed model. Marin's code also has
  a long-layers-only option (`qk_mult_long_scale`). Its cooldown chose all layers because that arm tied
  for the best Paloma loss in a 20-step probe (Marin issue #6811), which is weak evidence.
- **Top-k selection ignores scale.** It ranks F/G scores, and multiplying them by a positive constant
  does not change the ranking.
- **No knob on the ctx32k path.** The model's own forward (CUDA graphs) has no temperature, and the CP
  path has one only coupled to YaRN frequency changes (`context.yarn_factor`). A log-n temperature on
  the 5 F/G layers would be new code in `ohara/pretrain/long_context.py`, the model, the eval and the
  HF export, untested on GPU.

Follow-up if wanted (needs the coordinator: shared training code):
- add `context.attn_temperature` = 1 + c ln(L/4096) on F/G layers to the CP forward and the eval;
- run the eval with it at c = 0.1 on ctx32k's 75pct checkpoint, alongside the top-k sweep;
- enable it for ctx256k only if it wins by more than 2 points at 128k/256k.

Meanwhile, the q/k-norm gains of the F/G layers are worth watching across the ctx32k checkpoints:
growing gains mean the model is learning its own temperature.

Unchanged from mid1:
- grad clip 0.5, weight decay, Muon momentum 0.95, z-loss 1e-4;
- quantile balancing over the global batch;
- `eos_token_id=151643`.

Optimizer state, Muon momentum included, comes from the previous run via `checkpoint.init_from`.

More decisions:

- **No intra-document masking.** Neither the kernels (FA4 causal, Triton selection and sparse
  attention) nor stage 1/mid1 mask across documents. Masking now would be an untested distribution
  shift that needs varlen kernels. Instead, long sources hold one document per >= 8k span, and the
  synthetic documents are exactly 32k or 256k tokens. Windows therefore align with whole documents,
  and no question is cut off from its context.
- **Top-k 256 vs 1024.** The research expects k=256, shared by 14 heads, to be too small at 128k+
  (HySparse2 uses 1,024). `select_topk` supports k <= 4096, but k changes model behaviour and needs
  a sweep first:
  - after ctx32k, run the long-context eval at 128k/256k twice, with `--topk 1024` and with the
    default;
  - if 1024 wins by more than 2 points, `echo 1024 > runs/ctx256k/TOPK` before ctx256k starts.
- **Memory.**
  - 32k: 32k tokens per GPU per micro-batch, below mid1's 37k (mid1 uses 179.7 GB/GPU with graphs).
    The native path has no (T, T) tensor.
  - 256k, CP=4: about 1 MiB/token of selective-recompute activations, so about 65 GiB, plus about
    100 GB of static state. That is roughly 180 GB of 277 GB (long_context.md §3 measurements).
    `context.offload=true` frees about 20 GB more at under 2% time.

## Data (tokens, Qwen3, EOS 151643 after every document)

New sources, built by `scripts/long_context/prepare_long.py` (CPU jobs `ctx-*` through
`prepare_long.sbatch`, logs in `ctx-prep/logs/`). Token counts: `prepare_long.py count` (Nov 6 build in
INCIDENTS). The stage-1 shards no longer exist, so the long sources are read from the HF files directly
(`raw`: the source's frozen `files.json` from the front, after its `val` files and disjoint from the
`mid1-000` files, which come from the end):

| Source | What | Tokens |
|---|---|---|
| `agent_swe` | nvidia/Open-SWE-Traces (CC-BY-4.0): resolved trajectories only, >= 8k tokens; SWE-bench repos dropped. Rendered as plain text (`System:` / `User:` / `Assistant reasoning:` / `Assistant tool call:` / `Tool result (id):`), no chat special tokens, as in docs/midtraining_research | see report |
| `agent_swe_x` | SWE-smith, nebius SWE-agent and SWE-rebench-openhands trajectories, same filters | see report |
| `arxiv_long` | whole arXiv papers >= 8k from `EleutherAI/proof-pile-2` `arxiv/train` (`raw --repo`, shuffled file order). Dolma 3's `arxiv` is the same corpus cut into 2-4k-token chunks, stored twice (INCIDENTS I66); one 17M-token shard from it remains | budget 5B |
| `books_long` | `books` (Common Pile Gutenberg + pre-1929) documents >= 8k (`raw`) | budget 5B |
| `math_long` | `finemath` (3+) and `megamath_web_pro` documents >= 8k (`raw`; 4+ is a subset of 3+) | budget 2.5B + 2B |
| `synth_32k` / `synth_256k` | synthetic retrieval, exactly 32k / 256k tokens per document (see below) | 3B / 1.6B |
| `longmino_32k/128k/256k` | Dolma 3 Longmino olmOCR PDFs, 8-64k / 64-256k / 256k-1M (`prepare.py run --parts part-000`) | 4.5B / 5B / 7.5B |
| `stack_edu_dedup` | `stack_edu/mid1-000` with the back-to-back copies dropped (`derive --min-tokens 1`): replay reads it instead of `stack_edu` | - |

**Final build (Nov 6, 21:25 UTC; `prepare_long.py count`, before decontam exclusion):**
- agent and code: agent_swe 9.50B, agent_swe_x 1.13B (44 of 45 files; SWE-rebench-openhands left out,
  INCIDENTS I69), stack_edu_dedup 11.58B;
- long documents: arxiv_long 6.27B, books_long 5.99B, math_long 4.98B, longmino 4.52 / 5.01 / 7.50B;
- synthetic: synth_32k 3.02B, synth_256k 1.63B.

The 13-gram list `data/decontam/exclude-ctx-new.json` covers 577 shards and about 187M tokens. Across both
stages no long source is read past one epoch; the highest is synth_32k at 0.58 + 0.35
(`ctx-prep/check_ctx.sbatch`).

**Synthetic documents.**
- Built from real text (`fineweb_edu`, `dclm`, `arxiv`, `wiki`, `books`, `pes2o`) or real code (`stack_edu`, 30%),
  read from their `mid1-000` shards (`--filler-parts`).
- The text is numbered `### Document k` / `### File k` and followed by 6 (32k) or 24 (256k)
  questions, each with its answer:
  - which document contains a quoted sentence;
  - which sentence follows a quoted one;
  - how document k begins;
  - which file defines function `f`.
- All formats differ from RULER's templates and from our eval's needles, so the eval still measures
  transfer.

**Replay** is the mid1 mix with the mid1 weights, at 43% (32k) and 35% (256k).
`scripts/long_context/make_manifest.py` sets each source's `skip` to the token offset where the
previous run stopped: `ceil((skip + consumed) x L_prev / L)` windows. This comes from the previous
run's final `trainer.json`, so parts mid1 finished are never re-read. Mixture weights and shares are
listed in `make_manifest.py` (`LONG`, `REPLAY`).

**Decontamination.**
- New sources (and `stack_edu_dedup`) are scanned with `scripts/data/decontam.py` (13-gram) by
  `scripts/long_context/decontam.sbatch` (STEP=evals, scan, exclude) into `data/decontam-ctx`; the list
  is `data/decontam/exclude-ctx-new.json`.
- `make_manifest.py` merges it with the list the mid1 manifest names (replay sources) into
  `data/decontam/exclude-<stage>.json`, and refuses to write a manifest without it.
- Agent traces also drop the 12 SWE-bench repos by name.

## Launch and chaining

- Run dirs `runs/ctx32k`, `runs/ctx256k`: `code/` is a copy of `runs/mid1/code` plus this change set;
  `launch_command.sh` and `start.sh` follow the mid1 templates. Each run reads `INIT_FROM` (the
  previous run's final full checkpoint) and `data/<run>.json`.
- Both runs use the pool `worker-[0-17]` with 16 nodes: 18 nodes split neither batch (384 sequences
  over 72 GPUs, 48 CP groups over 18), so 2 nodes stay free for evals.
- `runs/ctx-chain/chain.sh` hops mid1 -> ctx32k -> ctx256k.
  - It waits for: `DONE` plus a `100pct` full milestone with `trainer.json`, the Slurm job gone,
    no `ctx-*` prep job running, and `data/decontam/exclude-ctx-new.json`.
  - It then writes the manifest and `INIT_FROM`, runs `start.sh`, and submits the evals of the previous
    run's final checkpoint on the spare nodes.
  - While ctx32k trains it runs the top-k sweep on ctx32k's 75pct checkpoint (128k/256k, k=256 and
    k=1024). Before ctx256k it writes `runs/ctx256k/TOPK` from it (`topk_pick.py`, 2-point rule), waiting
    at most `TOPK_WAIT` (30 min); an existing `TOPK` file wins.
  - After ctx256k finishes it submits ctx256k's evals and exits.
  - `DRY=1` only logs (manifests go to `data/<run>.json.dry`).
- Evals (`scripts/eval/long_context_eval.sbatch <ckpt step dir>`, 1 node): the long-context eval (NIAH
  single/multikey/multivalue, kv, variable tracking; mid1 at 4k/32k/128k/256k ungated, ctx32k gated at
  32k, ctx256k at 256k), then the trainer's 7-task bench on GPU 0 at 4k (`scripts/eval/bench_ckpt.py`,
  same tasks and subsets as `bench/*` in W&B) into `<run>/eval/bench/<step>.json`.

## Fallbacks (if a stage fails at its first steps)

- **ctx32k OOM or a CUDA-graph failure at 32k.** The native path at 32k has never run on GB300 (I54).
  Switch to the CP forward at cp=1: `long_context.forward` with selective recompute, eager. The
  research branch measured it at about 60 GB peak and 21k tok/s/GPU on GB300, about 3x slower than
  the graphs path. In `runs/ctx32k/launch_command.sh`:
  - replace `--preset fsdp_full_fast` with `--preset fsdp_full`;
  - replace `--set context.forward=model` with
    `--set context.forward=cp --set runtime.compile=none --set runtime.cuda_graphs=False`.

  Then kill the supervisor (`kill $(cat runs/ctx32k/supervise.pid)`) and run `start.sh` again;
  `resume=auto` keeps any checkpoint already written.
- **ctx256k OOM at CP=4.** Add `--set context.offload=True` (pinned Grace memory; about 40 GB of host
  memory per GPU). If that is not enough, use `--set parallel.cp=8` with `--cp 8` on the supervisor:
  32k tokens per GPU, and the batch then splits over 16 or 8 nodes.
- **Slow first ctx256k steps.** The eager CP path compiles nothing. The research branch measured
  17-21k tok/s/GPU at 128k-256k, so expect about 11 s per step and about 8.5 h for 35B tokens on
  64 GPUs.
