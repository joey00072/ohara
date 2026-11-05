# Ohara-D28-A1B: a hybrid sparse-attention MoE trained on 300B tokens in under a day

**Stage 1 technical report.** Model: `ohara` `HybridCED`, depth 28. Trained 2026-11-04 to
2026-11-05 on one GB300 NVL72 domain (32 -> 36 -> 72 GPUs).

| Artifact | Location |
|---|---|
| bf16 weights | `joey00072/ohara-d28-a1b-stage1` |
| Full resumable state | `joey00072/ohara-d28-a1b-stage1-state` |
| W&B project | `joey00072/ohara-pretrain` |

Hub state at the time of writing:

- **Model repo:** the 10-90% bf16 milestones (newest 3 kept).
- **State repo:** steps 36,573 / 38,880 / 41,197, plus the pinned `pre_decay` (29,669).
- **Pending:** the final step-42,385 state upload, and the bf16 exports of `pre_decay` and the
  final step, which are deferred to a large-memory job (section 8.6).

The run is logged as three W&B runs:

| W&B run | Content |
|---|---|
| `stage1-d28-20261104-1559` | 32/36 GPUs |
| `stage1-d28-72g` | first 72-GPU segment |
| `stage1-d28` | full history imported from logs, then live; plotted against `train/step` |

## Abstract

We train a 28-layer hybrid language model that combines:

- a causal encoder-decoder (CED) split;
- 128-token sliding-window attention;
- token-sparse decoder attention that reuses one global layer's key/value cache and top-k
  selection (HySparse2-style);
- a 4-stream mHC residual with identity mixing;
- an MoE with 256 routed experts (top-8) plus one gated shared expert per layer;
- 5.6B parameters of hashed n-gram embeddings.

The model has 23.85B total parameters and 0.98B active backbone matrix parameters per token. The
active count is 1.25B including the output head, with lookups excluded; "A1B" in the name refers
to this regime.

It was trained for 300B tokens of an open English/code/math mix with Muon, using a
constant-then-decay schedule (WSD, 30% decay). By our model-FLOP estimator that is about
2.43e21 training FLOPs. The stack ran at 68k tokens/s/GPU (22% MFU by that estimator, 20.3% by
6N) on 72 GPUs.

**Results.**

- **Validation:** at step 42,000, the model reaches 0.584 bits/byte pooled over 17 held-out
  sources (0.575 averaged per source).
- **Benchmarks:** the in-training 7-task average (HellaSwag, ARC-E/C, PIQA, WinoGrande, BoolQ,
  MMLU-cloze) is 0.695 at the final step, up from 0.638 at the pre-decay checkpoint.
- **Against Qwen3 base models**, under different evaluation protocols (section 6), our point
  estimates:
  - are clearly above Qwen3-1.7B-Base on HellaSwag and PIQA;
  - are within noise of Qwen3-1.7B-Base on ARC-E/C and WinoGrande;
  - match Qwen3-8B on HellaSwag;
  - trail Qwen3-4B and Qwen3-8B on most other tasks.
- **BoolQ** is well below every Qwen3 model and was not decontaminated.

This is a stage-1 report. Context extension, full offline evaluation and controlled ablations of
the production choices are future work (section 10).

## 1. Motivation

The goal was the best model obtainable in about one day of one NVL72 rack, measured by:

- **Quality per training FLOP:** loss and downstream accuracy for a fixed compute budget.
- **Cheap long-context inference:** attention cost and KV memory that grow slowly with length,
  so that a later stage can extend context to 256k.
- **Throughput:** at fixed wall-clock, tokens/s directly buys model quality.

These were **design hypotheses** drawn from prior work, not results of this report:

1. **Most attention can be local.** Sliding-window layers with a few global layers are reported
   to approach full-attention quality (Mistral/Gemma-style SWA, HySparse). Sparse layers that
   *reuse* a global layer's KV and selection add long-range access with no extra KV cache
   (HySparse2). We ran no full-attention baseline and no long-context recall evaluation in
   stage 1.
2. **Parameters are cheaper than FLOPs.** A fine-grained MoE and large hashed n-gram tables
   (Engram-style) add capacity at small per-token compute. The cost is memory: the model holds
   24B parameters, about 3x Qwen3-8B.
3. **Optimizer and stability choices transfer.** Muon with Moonlight scaling, the Qwen3.8
   optimizer layout, gated attention and GatedNorm were adopted from published reports. The
   learning rates were tuned by a proxy ladder (section 3), but clipping, z-loss and the
   auxiliary loss were not swept.

**Architecture search.** We ran an ablation search at depths 4-16, 1e17-3e18 FLOPs and 2k-32k
context, with the GPT-2 tokenizer. The baseline was a Qwen3.8-style hybrid of Gated DeltaNet and
gated full attention. Logs are on the `research` branch: `docs/hybrid_arch_search.md`,
`examples/arch_search.py` and `scripts/ladder/`.

Against that baseline, the final variant (256 experts, 16x n-gram tables, forced local window):

- leads by about 0.004 bpb at 3e18 / 2k (single seed, LR optima not bracketed);
- is about even at 16k;
- trails by about 0.002 bpb at 1e18 for 8k-32k.

The search therefore supports "competitive with a strong hybrid baseline", not "better".

## 2. Architecture

| | |
|---|---|
| Width / heads | 1792 / 14 query heads x 128 |
| Layers | 28 = 14 encoder + 14 decoder |
| Layout | `SSSSSFSSSSSSSF` (encoder) + `GPPPPPGPPPPPGP` (decoder) |
| Attention | 1 KV head everywhere (MQA); partial RoPE on 32 of 128 dims, theta 10,000, on **all** layer kinds; QK-norm; sigmoid output gate |
| Vocabulary | Qwen3, 151,936 (padded); untied embedding and LM head |
| MoE (every layer) | 256 routed experts (top-8) + 1 shared expert with a sigmoid gate; SwiGLU, width 448; quantile balancing + aux loss 1e-3 |
| N-gram | 2 modules (layers 2 and 16); 2- and 3-grams, 4 hash heads per order; about 12.5M rows of 224 dims per module |
| Residual | mHC, 4 streams, identity mixing; per-token sigmoid read/write gates |
| Norms | RMSNorm; GatedNorm on block inputs (bottleneck 224) |
| Parameters | 23.85B total: 17.70B transformer matrices + 5.60B n-gram + 0.27B embedding + 0.27B head |
| Active per token | 0.978B backbone matrices; 1.250B with the LM head (lookups excluded) |
| Training FLOPs/token | 7.50 GFLOP (6 x 1.25B matmul) or 8.11 GFLOP including attention and selection (estimator in `HybridCED.estimate_flops`) |

**Layer kinds.** Defined in `ohara/models/hybrid/config.py`:

- **S: sliding-window attention.** Window 128, with its own K/V. Most of the encoder is S.
- **F: full causal attention** with its own K/V, at encoder layers 6 and 14. F layers give the
  encoder global mixing.
- **G: global decoder attention.** With `bridge=last`, every G layer projects its K/V from the
  final encoder output (as in DeepSeek-V4.1's CED). The decoder therefore attends to a fixed,
  fully contextualised memory. Each G layer also computes a top-k (k=256) token *selection*
  from its attention scores.
- **P: token-sparse attention.** It reuses the latest G layer's K/V and selection, attending to
  the 256 selected tokens plus a forced recent window of 128 (`decoder_local=forced`,
  HySparse2). There is no separate SWA branch, so P layers add no KV cache.

**Departures from HySparse2:**

- **RoPE on global layers.** Partial RoPE is used on F/G/P layers (`global_rope=true`). In our
  16k ablation, NoPE globals were clearly worse (1.1029 vs 1.0794 bpb at d6).
- **Gated attention.** We use a sigmoid output gate (Qwen3.8) instead of attention sinks. We did
  not ablate sinks.

**mHC identity residual.**

- The model keeps 4 residual streams.
- Each block computes per-token sigmoid read/write gates from a projection of the flattened
  streams.
- The stream-mixing matrix is fixed to identity, as in HySparse2.

**Why these choices.** All numbers are from `docs/hybrid_arch_search.md`, on proxy models.

| Choice | Evidence |
|---|---|
| **mHC-identity residual** | Beats Qwen's gated 4-branch residual by 0.006-0.009 bpb. Sinkhorn mixing adds nothing over identity; a single stream is worst. |
| **Forced local window in P layers** (no own-KV SWA branch) | -0.0017 bpb at 2k but +0.001 at 16k and +0.003 at 32k vs the gated SWA branch. Chosen for KV simplicity at a 0.001-0.003 bpb cost at 16-32k; the doc's own recommendation for long-context targets was the gated branch. |
| **CED bridging** (`bridge=last`) | About neutral in quality (-0.0003 without it, 2 seeds). Kept for its intended inference property: the decoder reads a fixed encoder memory. A shallow encoder starves the decoder at long context, hence the 14/14 split. The prefill saving is not implemented or measured here. |
| **Top-k budget** | At 2k, k from 64 to 512 is within 0.002 bpb. Selection is not exercised at short context. |
| **Expert width 448** | 512 costs 6.4% more FLOPs for no measurable gain. |

## 3. Training recipe

Learning rates come from a proxy ladder (d8/d12/d16, 0.25-4B tokens) with width transfer under
Moonlight scaling (`docs/pretrain/hparams.md` on `research`). The ladder predicted 0.724 bpb at
300B on its proxy data and tokenizer. That prediction does not transfer to this mix, so only
the LR optima and the schedule shape were used.

| | |
|---|---|
| Context | 4096 |
| Global batch | 7,077,888 tokens (1,728 sequences); constant across 32/36/72 GPUs |
| Steps / tokens | 42,385 / 299.996B |
| Schedule | 1000-step linear warmup; constant; 1-sqrt decay to 0 over the last 30% (from step 29,669). The ladder recommended 20% and found 25-30% no worse. |
| Muon | All hidden matrices, including experts. LR 3e-3 in Moonlight units (0.2 sqrt(max(A,B))); WD 0.1; momentum 0.85 -> 0.95 over 300 steps; Polar Express orthogonalization distributed across ranks; q/k/v orthogonalized per head (Qwen3.8 layout). |
| AdamW | Effective rates; the launch flags are these x sqrt(1792/768). Small matrices (routers, attention and shared-expert gates, GatedNorm and mHC projections): 2.6e-3, WD 0.025. LM head: 5.2e-3. Embedding and n-gram: 0.196 (n-gram WD 0). Norms and scalars: 5e-3. |
| Clipping / losses | Grad clip 0.5 (adopted, not tuned); z-loss 1e-4; router aux 1e-3 |
| Precision | bf16 compute with fp32 masters and reductions. LM head in FP8 (E4M3/E5M2) during the constant phase, switched to bf16 at the decay start. |

## 4. Data

- **Tokenizer:** Qwen3 (151k), stored as uint32. Every document ends with `<|endoftext|>`
  (151643). There is no BOS.
- **Sources:** open, ungated datasets only:

  | Domain | Sources |
  |---|---|
  | Web | DCLM, FineWeb-Edu |
  | Documents and academic | olmOCR PDFs, arXiv, peS2o, Wikipedia |
  | Q&A and books | StackExchange, books |
  | Code | Stack-Edu (via Dolma 3), code-web |
  | Math | FineMath, FineMath-4+, MegaMath-web-pro |
  | Decay only | Dolmino |

  412.6B tokens were tokenized. At these proportions, the first source repeats at about 308.6B
  cumulative tokens.
- **Mix** (manifest `stage1.json`):

  | Phase | Weights |
  |---|---|
  | Stable (0-210B) | DCLM 35%, FineWeb-Edu 26%, Stack-Edu 13%, PDFs 5%, FineMath 5%, peS2o 3%, StackExchange 3%, MegaMath 3%, arXiv 2%, books 2%, code-web 2%, wiki 1% |
  | Decay (210-300B) | FineWeb-Edu 21%, DCLM 20%, Dolmino 15%, Stack-Edu 14.5%, PDFs 5%, FineMath 4%, FineMath-4+ 3.5%, MegaMath 3.5%, arXiv 3.1%, peS2o 3%, StackExchange 3%, books 2%, code-web 2%, wiki 0.4% |
- **Decontamination.**
  - Benchmarks covered: GSM8K, MATH, MMLU, HellaSwag, ARC, PIQA, WinoGrande, HumanEval and
    MBPP, by 13-gram overlap. A paragraph is removed when at least 50% of its 13-grams match eval
    text and there are at least 2 matches; 29.9k documents were removed.
  - **BoolQ was not covered.**
  - The decay source Dolmino contains FLAN-format QA data. BoolQ rose from 0.686 to 0.746
    within 331 steps of the decay start, so BoolQ, and possibly ARC, results should be treated
    as potentially contaminated.
  - Validation shards are file-disjoint from training, but near-duplicates across files were not
    removed.
- **Loader:** a deterministic mixture loader with a Feistel shuffle, per-source block quotas and
  elastic resume. The data position is checkpointed, and the order is identical at any world
  size. It prefetched 8 micro-batches until step 17,628 and 512 after (section 8.4).
- **Validation:** 17 held-out sources every 500 steps, about 5 s per pass.
  - The sources include 3 long-document sets (Longmino 32k/128k/256k, cut into 4k windows) and
    2 sources that enter training only in the decay.
  - The pass reads 2 micro-batches per data rank, so the token count per source grows with
    world size: about 0.52M tokens per source at 32 GPUs and 1.18M at 72.
  - `val/bpb` is pooled (total nats / total bytes).

## 5. Systems

**Parallelism.** On one NVL72 domain, the fastest layout for a 24B-parameter model was not EP:

- Expert all-to-all dominated MoE time at expert width 448.
- **Step-level FSDP** (`ohara/distributed/zero.py`) keeps sharded fp32 masters.
- It all-gathers bf16 weights once per step and keeps them unsharded across micro-batches.
- It reduce-scatters gradients per bucket and prefetches the next step's gather.
- Every layer then compiles to a single graph.

**Kernels** (`ohara/kernels/`):

- CUDA graphs per block.
- Triton sliding-window and index-sparse attention, with a plan cache cleared per micro-batch.
- quack grouped GEMMs for experts, with a fused gather/gate-up path.
- Fused mHC read/write.
- Fused QK-norm + partial RoPE.
- Fused linear cross-entropy with z-loss and an optional FP8 path.
- A Triton quantile-balancing solver: about 205 ms -> 26 ms per step (32 x 6.4 ms rounds ->
  8 x 3.3 ms).

**Throughput.** MFU is against 2.5 PFLOPS dense bf16 per GPU. "MFU" uses the 8.11 GFLOP/token
estimator; "6N" uses 7.50 GFLOP/token. Production rows are steady-state step rates (window
averages are a few % lower).

| Setup | tok/s/GPU | MFU / 6N |
|---|---|---|
| 8 GPUs, development: step FSDP + CUDA graphs + fused norm/RoPE, batch 2.36M, early steps, sample data | 75.6-77.0k | ~24.8% / ~22.9% |
| 36 GPUs (production, FP8 head) | 72k | 23.4% / 21.7% |
| 72 GPUs (production, FP8 head) | 67.8k | 22.0% / 20.3% |
| 72 GPUs (decay, bf16 head) | 65k | 21.1% / 19.5% |

At 72 GPUs that is 4.9M tokens/s, or 300B tokens in about 17 h of pure training.

**How MFU rose from 12% to 25% at 8 GPUs** (`profile_8gpu.md`, iterations 2-13). Step-level
FSDP alone did not improve MFU (12.4% -> 11.8%). The gain came from the sequence it enabled:

1. micro-batches 8 and then 12, once the unsharded fp32 accumulator was gone;
2. the quantile-balancing solver;
3. allocator fixes;
4. Triton cross-entropy;
5. the w13 expert layout;
6. CUDA graphs.

**Resilience** (`scripts/cluster/supervise.py`, `ohara/pretrain/resilience.py`):

- A supervisor holds a single-instance lock and adopts running jobs.
- It picks the largest valid node count (18/16/12/9/8 nodes keep the batch exact).
- It excludes nodes only for *new* hard GPU faults.
- It restarts from the latest checkpoint after crashes, hangs or preemption.
- A hang watchdog needs 3 consecutive stale heartbeats before it kills a job.
- SIGUSR1 triggers save-and-exit.
- Checkpoints are torch DCP every 30 minutes (2 temporary kept), plus permanent milestones:

  | Milestone | Content |
  |---|---|
  | 10-60%, 80%, 90% | bf16 weights |
  | 70% (`pre_decay`) | full state |
  | 100% | full state |

**Hub sync** (`scripts/launch/hf_pusher.py`):

- A supervised CPU job pushes full resumable state hourly and keeps the last 3 on the Hub, plus
  the pinned `pre_decay`.
- History is squashed and LFS purged, so the space is really freed.
- A `COMPLETE.json` marker is written last, so a partial upload is never trusted.
- `hf_fetch_checkpoint.py` restores a checkpoint on any cluster.
- **Run history:** the code changed during the run. In-training validation was added at step
  242, benchmarks at about 2,564, non-blocking I/O at 15,531, and prefetch 512 at 17,628. The
  six code snapshots are listed in section 9.

## 6. Results

**Validation.** Pooled bpb over 17 sources; z-loss is excluded.

| Step | Tokens | Val loss | Pooled bpb |
|---|---|---|---|
| 4,000 | 28B | 1.983 | 0.694 |
| 10,000 | 71B | 1.897 | 0.664 |
| 16,000 | 113B | 1.874 | 0.656 |
| 23,000 | 163B | 1.858 | 0.650 |
| 29,500 (pre-decay) | 209B | 1.845 | 0.645 |
| 35,000 | 248B | 1.724 | 0.603 |
| 42,000 (last validation; final step 42,385 not validated) | 297B | **1.669** | **0.584** |

**Per-source bpb, with Qwen3 base models on the same validation set.**

- These sources are in-distribution for Ohara and not for Qwen3, so the comparison favours Ohara.
- Qwen3-8B's very low books bpb (0.059) suggests those books are in its training data.

| Source | Ohara 29,500 | **Ohara 42,000** | Qwen3-1.7B | Qwen3-4B | Qwen3-8B |
|---|---|---|---|---|---|
| dclm | 0.824 | **0.771** | 0.875 | 0.829 | 0.795 |
| fineweb_edu | 0.695 | **0.641** | 0.744 | 0.699 | 0.664 |
| wiki | 0.689 | **0.624** | 0.760 | 0.709 | 0.669 |
| stackexchange | 0.886 | **0.812** | 0.910 | 0.841 | 0.793 |
| pes2o | 0.680 | **0.632** | 0.680 | 0.640 | 0.615 |
| pdfs | 0.637 | **0.589** | 0.652 | 0.619 | 0.596 |
| arxiv | 0.513 | **0.473** | 0.293 | 0.269 | 0.254 |
| books | 0.880 | **0.787** | 0.449 | 0.170 | 0.059 |
| stack_edu | 0.212 | **0.186** | 0.179 | 0.165 | 0.159 |
| code_web | 0.783 | **0.728** | 0.848 | 0.800 | 0.766 |
| finemath | 0.592 | **0.512** | 0.602 | 0.536 | 0.491 |
| finemath_4plus | 0.563 | **0.470** | 0.521 | 0.460 | 0.414 |
| megamath_web_pro | 0.328 | **0.272** | 0.351 | 0.319 | 0.298 |
| dolmino | 0.623 | **0.489** | 0.567 | 0.530 | 0.503 |
| longmino_32k | 0.693 | **0.648** | 0.631 | 0.599 | 0.577 |
| longmino_128k | 0.600 | **0.557** | 0.655 | 0.618 | 0.594 |
| longmino_256k | 0.630 | **0.580** | 0.748 | 0.687 | 0.652 |
| **Macro (mean of sources)** | 0.637 | **0.575** | 0.616 | 0.558 | 0.523 |
| Pooled | 0.645 | **0.584** | | | |

**Benchmarks.** These are in-training numbers on fixed 1000-example random subsets per task.
Our harness ports lm-eval's prompts but draws few-shot examples per item from a seed, not with
lm-eval's sampler.

- **Standard error:** about 1.0-1.6 points per task, so a 95% interval is about ±3 points.
- **Shot counts:** HellaSwag 0-shot, ARC-E/C 10-shot, PIQA 10-shot, WinoGrande 0-shot, BoolQ
  10-shot, MMLU-cloze 0-shot (OLMES-style cloze).
- **Qwen3 numbers:** lm-eval on the full datasets, run separately (`runs/qwen3_base`).
- **Implication:** the two columns are not a paired comparison. Differences under about 3 points
  are not resolved.

| Task | Ohara pre-decay (29,669) | **Ohara final (42,385)** | Qwen3-1.7B | Qwen3-4B | Qwen3-8B |
|---|---|---|---|---|---|
| HellaSwag (acc_norm) | 0.688 | **0.782** | 0.665 | 0.738 | 0.787 |
| ARC-Easy (acc_norm) | 0.772 | **0.836** | 0.821 | 0.863 | 0.882 |
| ARC-Challenge (acc_norm) | 0.510 | **0.579** | 0.541 | 0.641 | 0.677 |
| PIQA (acc_norm) | 0.775 | **0.809** | 0.764 | 0.798 | 0.820 |
| WinoGrande (acc) | 0.625 | **0.669** | 0.644 | 0.711 | 0.720 |
| BoolQ (acc; not decontaminated) | 0.686 | **0.714** | 0.825 | 0.864 | 0.882 |
| MMLU-cloze (acc_norm) | 0.413 | **0.473** | not run | not run | not run |
| 7-task average (acc_norm where defined, else acc) | 0.638 | **0.695** | | | |

**Comparison with Qwen3.**

- **vs Qwen3-1.7B:** Ohara is clearly ahead on HellaSwag (+11.7) and PIQA (+4.5). It is within
  noise on ARC-E (+1.5), WinoGrande (+2.5) and ARC-C (+3.8, about 1.8 SE). It is well behind on
  BoolQ (-11.1).
- **vs Qwen3-8B:** Ohara matches on HellaSwag and trails on every other task.
- **vs Qwen3-4B:** Ohara matches on PIQA and trails on ARC-E/C, WinoGrande and BoolQ.
- **Context for the comparison:**
  - Ohara saw 0.3T tokens, Qwen3 about 36T (multilingual, 119 languages).
  - Ohara holds 23.85B total parameters, 14x Qwen3-1.7B and 3x Qwen3-8B. HellaSwag and PIQA are
    known to benefit from memorisation capacity.
  - Math and code (GSM8K, HumanEval) were not evaluated.

**Compute.** Estimated forward/backward model FLOPs for the 300.0B retained training tokens:

- 2.43e21 with the 8.11 GFLOP/token estimator;
- 2.25e21 with 6N.

This excludes replayed steps after restarts, evaluation and compilation. Wall-clock was 21.5 h
from the first optimizer step (2026-11-04 16:10 UTC) to the last (2026-11-05 13:39 UTC),
including restarts. The 72-GPU phase ran 18.3 h.

## 7. Observations

Production observations, not controlled ablations.

- **Throughput:** the full sequence in section 5, not any one change, took MFU from 12% to 25%
  at 8 GPUs. A 6.5 GB-per-micro-batch attention plan-cache leak had blocked gradient
  accumulation.
- **Recipe:** absolute LRs from the ladder were used instead of sqrt(batch) scaling. The scaled
  LR (x4.2 at the 8M batch) made the 36-GPU loss climb in a pre-launch run.
- **Decay phase:** over the last 90B tokens, pooled validation bpb fell 0.061 and the 7-task
  average rose 5.6 points. That change combines four things:
  - LR decay;
  - a data-mix change toward higher-quality and decay-only sources;
  - the FP8 -> bf16 head switch;
  - 90B more tokens.
- **No control was run** (a stable-mix decay branch).
- **Part of the bpb drop is domain shift:** decay-only validation sources fell the most (dolmino
  0.623 -> 0.489, finemath_4plus 0.563 -> 0.470).
- **Benchmarks moved before most of the decay:** they jumped by step 30,000, when the LR
  multiplier was still 0.84, which points at the data mix.

## 8. Production lessons

The full incident log (I1-I43) is in `docs/pretrain/INCIDENTS.md` on the `research` branch.

1. **A hang watchdog must tolerate NFS.** One failed read of a heartbeat file mid-replace killed
   a healthy 36-GPU run. Fix: three consecutive stale polls.
2. **Size Slurm memory per GPU.** With the cluster's `DefMemPerGPU`, `--mem=860G` still reserved
   the whole node at placement, so a 16 GB side job blocked the 9-node relaunch. Fix:
   `--mem-per-gpu`.
3. **Rank-0 host I/O stalls the whole job.** W&B `run.log` and NFS appends on rank 0 now run on
   background threads.
4. **Prefetch deep enough to ride out NFS latency.** Uploading a 202 GB checkpoint from the same
   NFS stalled training 2-3 min per hour. A shallow 8-micro-batch prefetch drained on whichever
   rank hit a latency spike. After raising it to 512 micro-batches (about 100 MB/rank), the
   multi-window stalls did not recur.
5. **Logged training loss across a precision switch.**
   - Training loss logged with FP8 logits was about 0.25 nats above the bf16-logit loss
     measured right after the head switched at the decay start.
   - Validation loss moved 0.040 nats (0.014 bpb) between steps 29,500 and 30,000.
   - The switch coincided with the LR and data changes, and training loss includes z-loss while
     validation does not. So the 0.25 is attributed to FP8 logit error only tentatively.
   - The FP8 head's effect on model quality was not isolated; a small-scale gate had measured
     +1.1% loss for full-run FP8.
   - Compare runs on `val/*`.
6. **Full-checkpoint exports need RAM.**
   - Exporting bf16 weights from a full checkpoint loads the 11.2 GB fp32 n-gram tensors, and
     the DCP load reads each tensor twice.
   - That OOM-killed the 16 GB uploader.
   - Fix: state uploads now go first, and exports of full checkpoints are deferred until nodes
     are free.
   - Very large tensors are exported in fp32, so the Hub repo is not purely bf16.
7. **Two config bugs shipped silently** and were caught after the fact:
   - `--set x=false` parsed as truthy; now fixed.
   - The model's `eos_token_id` was left at 50256 (the GPT-2/GPT-Neo end-of-text token from the
     ablation tokenizer) instead of Qwen3's 151643. The n-gram module uses it to reset hashes at
     document starts, so stage 1 hashed n-grams across documents and reset at an ordinary Qwen3
     token.
   - This checkpoint's config keeps 50256 because the weights were trained that way.
     `examples/arch_search.py` still defaults to 50256, so new runs must pass
     `--set model.overrides.eos_token_id=151643`.

## 9. Reproducing

The run used six code snapshots as features were added (`runs/stage1/code-*`):

| Snapshot | Used from |
|---|---|
| `code` | step 0 |
| `code-20261104T162109` | step 242 |
| `code-20261104T183621` | step 1,718 |
| `code-20261104T192055` | step 1,719, 72 GPUs |
| `code-20261104T195027` | step 2,564 |
| `code-20261105T015710` | step 15,531 |

Master contains the final state of that code. Each snapshot's exact launch command is in
`runs/stage1/launch_command*.sh` and in the state repo (`checkpoints/*/run/`).

The current equivalent:

```bash
uv sync
# data: scripts/data (sources, download+tokenize, manifests with the decay phase + decontam list)
uv run python scripts/cluster/supervise.py --run-dir $RUN --workdir $CODE --name stage1 \
  --pool 'worker-[0-17]' --nodes 18 --min-nodes 8 --max-micro-batch 12 --batch-tokens 7077888 \
  --time 48:00:00 --upsize-after 1800 \
  --pusher-cmd "RUN_NAME=stage1 CODE=$CODE bash $CODE/scripts/launch/hf_pusher.sh" \
  -- examples/pretrain_hybrid.py --preset fsdp_full_fast \
     --set data.source=$DATA/stage1.json --set eval.source=$DATA/val.json \
     --set batch.total_tokens=3e11 --set batch.seq_len=4096 \
     --set optim.matrix_lr=3e-3 --set optim.weight_decay=0.1 --set optim.muon_update_scale=moonlight \
     --set optim.adam_matrix_lr=0.004 --set optim.adam_matrix_weight_decay=0.025 \
     --set optim.unembedding_lr=0.008 --set optim.embedding_lr=0.3 --set optim.ngram_weight_decay=0.0 \
     --set optim.grad_clip=0.5 --set optim.momentum_start=0.85 --set optim.momentum=0.95 \
     --set optim.momentum_warmup_steps=300 \
     --set schedule.warmup_steps=1000 --set schedule.decay_fraction=0.3 --set schedule.decay_shape=1-sqrt \
     --set checkpoint.dir=$RUN/ckpt --set checkpoint.interval_minutes=30 --set checkpoint.keep_temporary=2 \
     --set checkpoint.every=0 --set checkpoint.keep_last=1 --set checkpoint.weights_dtype=bf16 \
     --set "checkpoint.milestones=(0.1,0.2,0.3,0.4,0.5,0.6,0.8,0.9,1.0)" \
     --set "checkpoint.full_milestones=('pre_decay','100pct')" --set checkpoint.async_save=False \
     --set logging.log_every=10 --set logging.run_name=stage1-d28 --set logging.wandb_project=ohara-pretrain \
     --set model.overrides.z_loss=1e-4 --set runtime.precision=fp8_head \
     --set data.prefetch=512 --set bench.enabled=True --set bench.every=2000 \
     --set model.overrides.eos_token_id=151643   # stage-1 used 50256; see 8.7
# resume anywhere from the Hub
uv run python scripts/launch/hf_fetch_checkpoint.py --repo joey00072/ohara-d28-a1b-stage1-state \
  --run-dir $RUN --step latest   # or pre_decay
```

## 10. Limitations and next steps

- **Context:** stage 1 trained at 4k only.
  - Long-context claims are design intent; nothing above was measured beyond 4k, except
    validation bpb on 4k windows of long documents.
  - Stage 2 is built but not run. It extends to 32k -> 128k -> 256k with:
    - YaRN on the F/G/P layers (S layers never see distances over 128);
    - context parallelism;
    - a long-context mix;
    - RULER/NIAH gates.
- **Evaluation:**
  - Run the final checkpoint through the same offline lm-eval harness and full datasets used for
    Qwen3, adding MMLU 5-shot, MMLU-Pro, GSM8K, TriviaQA, NQ and code.
  - Score Qwen3 on MMLU-cloze.
  - Validate the final step.
- **Contamination:** rerun decontamination with BoolQ, and check Dolmino's FLAN subset against
  ARC and BoolQ.
- **Ablations:** none of the production choices were ablated at scale: the FP8 head, the 30%
  decay length, the decay mix, the forced local window, and `eos_token_id`.
- **Data:** going past 308.6B tokens at these proportions means repeating sources, reweighting
  or adding sources.

## References

Named by title; versions as used during development.

| Topic | Works |
|---|---|
| Attention | HySparse / HySparse2 (hybrid sparse attention with KV reuse); DeepSeek-V4.1 (causal encoder-decoder / CED) |
| Model components | Qwen3 and Qwen3.8 technical reports (gated attention, GatedNorm, optimizer layout); mHC (multi-stream hyper-connections); Engram-style hashed n-gram memory |
| Optimizer | Muon; Moonlight (Muon scaling); Polar Express (orthogonalization) |
| Data | OLMo 3 / Dolma 3 / Dolmino (arXiv 2512.13961); DCLM; FineWeb-Edu; FineMath; MegaMath |
| Evaluation and context | Marin (CORE evaluation suite); OLMES (cloze MMLU); ProLong (arXiv 2410.02660) |
