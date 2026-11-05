# Ohara-D28-A1B: a hybrid sparse-attention MoE trained on 300B tokens in under a day

**Stage 1 technical report.** Model: `ohara` `HybridCED`, depth 28. Trained 2026-11-04 to
2026-11-05 on one GB300 NVL72 domain (32 -> 36 -> 72 GPUs).

**Released artifacts** (all uploads complete as of 2026-11-05 15:10 UTC):

| Repo | Contents |
|---|---|
| `joey00072/ohara-d28-a1b-stage1` (weights) | `main` = final step 42,385. Branches `step-042385`, `step-038146` (90%), `step-033908` (80%). Tags `final` (42,385) and `pre_decay` (29,669). The 10-60% milestone branches were rotated out (newest 3 kept). Weights are bf16, except the n-gram tables of the two exports made from full checkpoints, which are fp32 (section 8.6). |
| `joey00072/ohara-d28-a1b-stage1-state` (full resumable state) | `checkpoints/step_00042385` (final), `step_00041197`, `step_00038880`, and the pinned `step_00029669` (`pre_decay`). Each includes optimizer state, data position and RNG, plus `run/`: run config, data manifest, and the first code snapshot with its launch command. `provenance/` holds all six code snapshots and launch commands (section 9). |

**W&B** (project `joey00072/ohara-pretrain`):

| Run | Content |
|---|---|
| `stage1-d28-20261104-1559` | 32/36 GPUs |
| `stage1-d28-72g` | First 72-GPU segment |
| `stage1-d28` | Full history imported from logs, then live; x-axis `train/step` |
| `stage1-d28-ops` | Uploader and GPU telemetry |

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
2.43e21 training FLOPs. The stack ran at 68k tokens/s/GPU on 72 GPUs: 22% MFU by that estimator,
20.3% by 6N.

**Results.**

- **Validation:** at step 42,000, the model reaches 0.584 bits/byte pooled over 17 held-out
  sources.
- **Benchmarks:** the in-training 7-task average (HellaSwag, ARC-E/C, PIQA, WinoGrande, BoolQ,
  MMLU-cloze) is 0.695 at the final step, up from 0.638 at the pre-decay checkpoint.
- **Against Qwen3 base models**, under different evaluation protocols and with differences
  counted as resolved only beyond about two combined standard errors (section 6):
  - above Qwen3-1.7B-Base on HellaSwag and PIQA;
  - above Qwen3-4B-Base on HellaSwag;
  - unresolved against Qwen3-8B on HellaSwag and PIQA;
  - below Qwen3-4B/8B on ARC-C, WinoGrande and BoolQ, and below Qwen3-8B on ARC-E.
- **BoolQ** is the weakest result and was not decontaminated.

This is a stage-1 report. Context extension, a paired offline evaluation and controlled ablations
of the production choices are future work (section 10).

## 1. Motivation

The goal was the best model obtainable in about one day of one NVL72 rack, measured by:

- **Quality per training FLOP:** loss and downstream accuracy for a fixed compute budget.
- **Cheap long-context inference:** attention cost and KV memory that grow slowly with length,
  so that a later stage can extend context to 256k.
- **Throughput:** at fixed wall-clock, tokens/s directly buys model quality.

These were **design hypotheses** drawn from prior work, not results of this report:

1. **Most attention can be local.** Sliding-window layers with a few global layers are reported
   to approach full-attention quality. Sparse layers that *reuse* a global layer's KV and
   selection add long-range access with no extra KV cache (HySparse2 [1]). We ran no
   full-attention baseline and no long-context recall evaluation in stage 1.
2. **Parameters are cheaper than FLOPs.** A fine-grained MoE and large hashed n-gram tables add
   capacity at small per-token compute. The cost is memory: the model holds 24B parameters, about
   3x Qwen3-8B.
3. **Optimizer and stability choices transfer.** Muon with Moonlight scaling [4], the Qwen3.8
   optimizer layout [2], gated attention and GatedNorm were adopted from published reports.
   - Learning rates were tuned with a proxy ladder (section 3).
   - Gradient clipping (1.0 vs 0.5) was checked on proxies.
   - z-loss and the auxiliary loss were not swept.
   - None of these were ablated at production scale.

**Architecture search.** We ran an ablation search at depths 4-16, 1e17-3e18 FLOPs and 2k-32k
context, with the GPT-2 tokenizer. The baseline was the Qwen3.8-Next hybrid [2]: Gated DeltaNet
plus gated full attention. Logs are on the `research` branch: `docs/hybrid_arch_search.md`,
`examples/arch_search.py` and `scripts/ladder/`.

Against that baseline:

- **At 3e18 / 2k**, the production configuration (256 experts, 16x n-gram tables, forced local
  window) leads by about 0.004 bpb (single seed, LR optima not bracketed).
- **At 16k-32k**, the comparisons used the *gated* local branch instead of the forced window:
  that variant is about even at 16k and trails by about 0.002 bpb at 1e18 for 8k-32k.
- **The production forced window** costs a further 0.001-0.003 bpb at 16-32k, so the production
  configuration likely trails the baseline slightly at long context.

The search therefore supports "competitive with a strong hybrid baseline", not "better".

## 2. Architecture

| | |
|---|---|
| Width / heads | 1792 / 14 query heads x 128 |
| Layers | 28 = 14 encoder + 14 decoder |
| Layout | `SSSSSFSSSSSSSF` (encoder) + `GPPPPPGPPPPPGP` (decoder) |
| Attention | 1 KV head everywhere (MQA); partial RoPE on 32 of 128 dims, theta 10,000, on **all** layer kinds; QK-norm; sigmoid output gate |
| Vocabulary | Qwen3 [3], 151,936 (padded); untied embedding and LM head |
| MoE (every layer) | 256 routed experts (top-8) + 1 shared expert with a sigmoid gate; SwiGLU, width 448; quantile balancing + aux loss 1e-3 |
| N-gram | 2 modules (layers 2 and 16); 2- and 3-grams, 4 hash heads per order; about 12.5M rows of 224 dims per module |
| Residual | mHC, 4 streams, identity mixing; per-token sigmoid read/write gates |
| Norms | RMSNorm; GatedNorm on block inputs (bottleneck 224) |
| Parameters | 23.85B total: 17.70B transformer matrices + 5.60B n-gram + 0.27B embedding + 0.27B head |
| Active per token | 0.978B backbone matrices; 1.250B with the LM head (lookups excluded) |
| Training FLOPs/token | 7.50 GFLOP (6 x 1.25B matmul) or 8.11 GFLOP including attention and selection (`HybridCED.estimate_flops`; this charges F/G layers for all 4,096 keys rather than the causal half, about 0.22 GFLOP/token) |

**Layer kinds.** Defined in `ohara/models/hybrid/config.py`:

- **S: sliding-window attention.** Window 128, with its own K/V. Most of the encoder is S.
- **F: full causal attention** with its own K/V, at encoder layers 6 and 14. F layers give the
  encoder global mixing.
- **G: global decoder attention.** With `bridge=last`, every G layer projects its K/V from the
  final encoder output (the causal encoder-decoder idea of DeepSeek-V4.1). The decoder therefore
  attends to a fixed, fully contextualised memory. Each G layer also computes a top-k (k=256)
  token *selection* from its attention scores.
- **P: token-sparse attention.** It reuses the latest G layer's K/V and selection, attending to
  the 256 selected tokens plus a forced recent window of 128 (`decoder_local=forced`, HySparse2
  [1]). There is no separate SWA branch, so P layers add no KV cache.

**Departures from HySparse2:**

- **RoPE on global layers.** Partial RoPE is used on F/G/P layers (`global_rope=true`). In the
  16k ablation at d6, NoPE globals scored 1.1029 bpb against the RoPE baseline's 1.074
  (3-seed mean).
- **Gated attention.** We use a sigmoid output gate [2] instead of attention sinks. We did not
  ablate sinks.

**mHC identity residual.**

- The model keeps 4 residual streams.
- Each block computes per-token sigmoid read/write gates from a projection of the flattened
  streams.
- The stream-mixing matrix is fixed to identity, as in HySparse2.

**Why these choices.** All numbers are from `docs/hybrid_arch_search.md`, on proxy models, mostly
single seeds.

| Choice | Evidence |
|---|---|
| **mHC-identity residual** | Beats Qwen's gated 4-branch residual by 0.006-0.009 bpb. Sinkhorn mixing adds nothing over identity; a single stream is worst. |
| **Forced local window in P layers** (no own-KV SWA branch) | Against the gated SWA branch: -0.0017 bpb at 2k but +0.001 at 16k and +0.003 at 32k (1e18; d12 at 16k, d10 at 32k); +0.005 at 16k (d6); and an early finding that the forced window alone loses 0.009. The search concluded that the gated branch matters at long context. We chose the forced window for KV simplicity, **against** that long-context evidence, at an estimated 0.001-0.009 bpb cost. |
| **CED bridging** (`bridge=last`) | About neutral in quality (-0.0003 without it, 2 seeds). Kept for its intended inference property: the decoder reads a fixed encoder memory. A shallow encoder starves the decoder at long context, hence the 14/14 split. The prefill saving is not implemented or measured here. |
| **Top-k budget** | At 2k, k from 64 to 512 is within 0.002 bpb. P layers see 9-31% of a 2k context, so selection is active, but the tested budgets made little measured difference. |
| **Expert width 448** | 512 costs 6.4% more FLOPs for no measurable gain. |

## 3. Training recipe

Learning rates come from a proxy ladder (d8/d12/d16, 0.25-4B tokens) with width transfer under
Moonlight scaling [4] (`docs/pretrain/hparams.md` on `research`). The ladder predicted 0.724 bpb
at 300B on its proxy data and tokenizer. That prediction does not transfer to this mix, so only
the LR optima and the schedule shape were used.

| | |
|---|---|
| Context | 4096 |
| Global batch | 7,077,888 tokens (1,728 sequences); constant across 32/36/72 GPUs |
| Steps / tokens | 42,385 / 299.996B |
| Schedule | 1000-step linear warmup; constant; 1-sqrt decay to 0 over the last 30% (from step 29,669). The ladder recommended 20% and found 25-30% no worse. |
| Muon | All hidden matrices, including experts. LR 3e-3 in Moonlight units (0.2 sqrt(max(A,B))); WD 0.1; momentum 0.85 -> 0.95 over 300 steps; Polar Express orthogonalization [5] distributed across ranks; q/k/v orthogonalized per head (Qwen3.8 layout [2]). |
| AdamW | Effective rates; the launch flags are these x sqrt(1792/768). Small matrices (routers, attention and shared-expert gates, GatedNorm and mHC projections): 2.6e-3, WD 0.025. LM head: 5.2e-3. Embedding and n-gram: 0.196 (n-gram WD 0). Norms and scalars: 5e-3. |
| Clipping / losses | Grad clip 0.5; z-loss 1e-4; router aux 1e-3 |
| Precision | bf16 compute with fp32 masters and reductions. LM head in FP8 (E4M3/E5M2) during the constant phase, switched to bf16 at the decay start. |

**Stability.**

- No steps were skipped and the health monitor triggered no rollbacks. Restarts after failures
  did replay steps from the last checkpoint (section 8).
- The health monitor raised 10 gradient-norm spike alerts. The largest were 2.41 (z=19.1) at
  step 5,422 and 1.63 (z=22.8) at step 33,255.
- Only 4 of the 10 exceeded the 0.5 clip threshold. The other 6 were small in absolute terms:
  their high z-scores reflect decay-phase norms of about 0.03. One alert is the decay-boundary
  step itself.
- Training loss showed no corresponding spikes within 30 steps of any alert.
- Curves are in W&B run `stage1-d28` (`train/loss`, `train/grad_norm`, `val/*`, `bench/*`).

## 4. Data

- **Tokenizer:** Qwen3 (151k), stored as uint32. Every document ends with `<|endoftext|>`
  (151643). There is no BOS.
- **Sources:** open, ungated datasets only:

  | Domain | Sources |
  |---|---|
  | Web | DCLM, FineWeb-Edu |
  | Documents and academic | olmOCR PDFs, arXiv, peS2o, Wikipedia |
  | Q&A and books | StackExchange, books |
  | Code | Stack-Edu (via Dolma 3 [7]), code-web |
  | Math | FineMath, FineMath-4+, MegaMath-web-pro |
  | Decay only | Dolmino [7] |

  412.6B tokens were tokenized. At these proportions, the first source repeats at about 308.6B
  cumulative tokens. Source definitions are in `scripts/data/sources.py`.
- **Mix** (manifest `stage1.json`):

  | Phase | Weights |
  |---|---|
  | Stable (0-210B) | DCLM 35%, FineWeb-Edu 26%, Stack-Edu 13%, PDFs 5%, FineMath 5%, peS2o 3%, StackExchange 3%, MegaMath 3%, arXiv 2%, books 2%, code-web 2%, wiki 1% |
  | Decay (210-300B) | FineWeb-Edu 21%, DCLM 20%, Dolmino 15%, Stack-Edu 14.5%, PDFs 5%, FineMath 4%, FineMath-4+ 3.5%, MegaMath 3.5%, arXiv 3.1%, peS2o 3%, StackExchange 3%, books 2%, code-web 2%, wiki 0.4% |
- **Decontamination** (`scripts/data/decontam.py`):
  - Benchmarks covered: GSM8K, MATH, MMLU, HellaSwag, ARC, PIQA, WinoGrande, HumanEval and MBPP.
  - **Rule:** a whole document is flagged when one of its paragraphs has at least 50% of its
    13-grams in eval text, with at least 2 distinct matches. There is an exception for a matching
    unit that is a single 13-gram, and boilerplate n-grams are filtered out.
  - **Effect:** the loader skips every training window overlapping a flagged document. 29.9k
    documents were flagged.
  - **BoolQ was not covered.**
  - The decay source Dolmino contains FLAN-format QA data, so BoolQ, and possibly ARC, results
    should be treated as potentially contaminated.
  - Validation shards are file-disjoint from training, but near-duplicates across files were not
    removed.
- **Loader:** a deterministic mixture loader with a Feistel shuffle, per-source block quotas and
  elastic resume. The data position is checkpointed, and the order is identical at any world
  size. It prefetched 8 micro-batches until step 17,628 and 512 after (section 8.4).
- **Validation:** 17 held-out sources every 500 steps, about 5 s per pass.
  - The sources include 3 long-document sets (Longmino 32k/128k/256k, cut into 4k windows) and
    2 sources that enter training only in the decay.
  - Each pass reads 2 micro-batches per data rank of Feistel-shuffled 4k windows, so the token
    count per source grows with world size: about 0.52M tokens at 32 GPUs, 1.18M at 72.
  - `val/bpb` is pooled (total nats / total bytes), and EOS-target nats count in the numerator.
- **Not yet published:** the validation manifest `val.json`, the exclusion list
  `exclude-v1.json` and the per-source file lists with dataset revisions (`files.json`). The
  training manifest is in each state checkpoint's `run/` folder. Until all of these are released,
  the data is not fully reproducible from this report.

## 5. Systems

**Parallelism.** On one NVL72 domain, the fastest layout for a 24B-parameter model was not EP:

- Expert all-to-all dominated MoE time at expert width 448.
- **Step-level FSDP** (`ohara/distributed/zero.py`) keeps sharded fp32 masters.
- It all-gathers parameters once per step and keeps them unsharded across micro-batches.
  Attention and expert weights are gathered in bf16 and the remaining parameters in fp32. The
  row-sharded embedding and n-gram tables stay sharded.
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
estimator; with causal-halved F/G attention it would be about 21.4% instead of 22.0% at 72 GPUs.
"6N" uses 7.50 GFLOP/token. Production rows are median step rates from `metrics.jsonl`.

| Setup | tok/s/GPU | MFU / 6N |
|---|---|---|
| 8 GPUs, development: step FSDP + CUDA graphs + fused norm/RoPE, batch 2.36M, early steps, sample data | 75.6-77.0k | ~24.8% / ~22.9% |
| 36 GPUs (production, FP8 head) | 72.3k | 23.4% / 21.7% |
| 72 GPUs (production, FP8 head) | 67.7k | 22.0% / 20.3% |
| 72 GPUs (decay, bf16 head) | 65.1k | 21.1% / 19.5% |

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
  | 70% (`pre_decay`) | full state, 216 GB |
  | 100% | full state, 216 GB |

**Hub sync** (`scripts/launch/hf_pusher.py`):

- A supervised CPU job pushes full resumable state hourly and keeps the last 3 on the Hub, plus
  the pinned `pre_decay`.
- History is squashed and LFS purged, so the space is really freed.
- A `COMPLETE.json` marker is written last, so a partial upload is never trusted.
- `hf_fetch_checkpoint.py` restores a checkpoint on any cluster.

## 6. Results

**Validation.** Pooled bpb over 17 sources; z-loss is excluded. Steps 3,616-4,000 were trained
twice after a hang (section 8); this is the only replay that overlaps a validation step. The
step-4,000 row uses the surviving trajectory.

| Step | Tokens | Val loss | Pooled bpb |
|---|---|---|---|
| 4,000 | 28B | 1.981 | 0.693 |
| 10,000 | 71B | 1.897 | 0.664 |
| 16,000 | 113B | 1.874 | 0.656 |
| 23,000 | 163B | 1.858 | 0.650 |
| 29,500 (pre-decay) | 209B | 1.845 | 0.645 |
| 35,000 | 248B | 1.724 | 0.603 |
| 42,000 (last validation; final step 42,385 not validated) | 297B | **1.669** | **0.584** |

**Per-source bpb, with Qwen3 base models on the same sources but different token samples.**
This is not a paired comparison:

| | Ohara | Qwen3 |
|---|---|---|
| Evaluator | In-training validator | Offline evaluator (`scripts/eval/evaluate.py`) |
| Tokens | About 1.18M tokens per source, in Feistel-shuffled 4k windows across all of the source's validation files | The first 1M contiguous tokens of one file per source |
| Scoring | EOS-target nats counted | Zero-byte targets dropped |

Consequences:

- The long-document and books rows rest on a few documents for Qwen3, and are not comparable
  across columns.
- The per-source macro is shown for orientation only.
- A paired comparison needs both models scored by one evaluator on identical windows
  (section 10).

| Source | Ohara 29,500 | **Ohara 42,000** | Qwen3-1.7B | Qwen3-4B | Qwen3-8B |
|---|---|---|---|---|---|
| dclm | 0.824 | **0.771** | 0.875 | 0.829 | 0.795 |
| fineweb_edu | 0.695 | **0.641** | 0.744 | 0.699 | 0.664 |
| wiki | 0.689 | **0.624** | 0.760 | 0.709 | 0.669 |
| stackexchange | 0.885 | **0.812** | 0.910 | 0.841 | 0.792 |
| pes2o | 0.680 | **0.632** | 0.680 | 0.640 | 0.615 |
| pdfs | 0.637 | **0.589** | 0.652 | 0.618 | 0.596 |
| arxiv | 0.513 | **0.473** | 0.293 | 0.269 | 0.254 |
| books (few documents for Qwen3) | 0.880 | **0.787** | 0.449 | 0.170 | 0.059 |
| stack_edu | 0.212 | **0.186** | 0.179 | 0.165 | 0.158 |
| code_web | 0.783 | **0.728** | 0.848 | 0.800 | 0.766 |
| finemath | 0.592 | **0.512** | 0.602 | 0.536 | 0.491 |
| finemath_4plus | 0.563 | **0.470** | 0.521 | 0.460 | 0.414 |
| megamath_web_pro | 0.327 | **0.272** | 0.351 | 0.319 | 0.298 |
| dolmino | 0.623 | **0.489** | 0.567 | 0.530 | 0.503 |
| longmino_32k (few documents for Qwen3) | 0.693 | **0.648** | 0.631 | 0.599 | 0.577 |
| longmino_128k (few documents for Qwen3) | 0.600 | **0.557** | 0.655 | 0.617 | 0.594 |
| longmino_256k (few documents for Qwen3) | 0.630 | **0.580** | 0.748 | 0.687 | 0.652 |
| Macro (mean of sources; orientation only) | 0.637 | **0.575** | 0.616 | 0.558 | 0.523 |
| Pooled | 0.645 | **0.584** | | | |

**Benchmarks.** These are in-training numbers on fixed 1000-example random subsets per task
(`bench.seed=1234`). Our harness ports lm-eval's prompts but draws few-shot examples per item from
a seed, not with lm-eval's sampler.

- **Shot counts:** HellaSwag 0-shot, ARC-E/C 10-shot, PIQA 10-shot, WinoGrande 0-shot, BoolQ
  10-shot, MMLU-cloze 0-shot (OLMES-style cloze [6]).
- **Qwen3 numbers:** lm-eval on the full datasets, run separately (`runs/qwen3_base`).
- **Resolution rule:** a difference counts as resolved only when it exceeds about two combined
  standard errors (Ohara's 1000-example SE plus Qwen3's full-set SE). That is roughly 3-4 points
  depending on the task.
- **Fragile labels:** labels within about 0.2 SE of the threshold (ARC-E and WinoGrande vs
  Qwen3-4B) can flip with rounding. 10-shot comparisons also carry a systematic offset from the
  different few-shot samplers. HellaSwag and WinoGrande are 0-shot on both sides and are the
  cleanest comparisons.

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
| 6-task average without BoolQ | 0.631 | **0.691** | | | |

**Comparison with Qwen3**, differences in points with the resolution rule above:

| vs | Resolved, higher | Unresolved | Resolved, lower |
|---|---|---|---|
| Qwen3-1.7B | HellaSwag +11.7, PIQA +4.5 | ARC-C +3.8 (1.8 combined SE), WinoGrande +2.5, ARC-E +1.5 | BoolQ -11.1 |
| Qwen3-4B | HellaSwag +4.4 | PIQA +1.1, ARC-E -2.7 (2.0 combined SE) | ARC-C -6.2, WinoGrande -4.2 (2.1 combined SE), BoolQ -15.0 |
| Qwen3-8B | | HellaSwag -0.5, PIQA -1.1 | ARC-E -4.6, ARC-C -9.8, WinoGrande -5.1, BoolQ -16.8 |

Context for these comparisons:

- Ohara saw 0.3T tokens, Qwen3 about 36T (multilingual, 119 languages [3]).
- Ohara holds 23.85B total parameters, 14x Qwen3-1.7B and 3x Qwen3-8B. Per-token compute is the
  smaller comparison, total capacity the larger.
- Math and code (GSM8K, HumanEval) were not evaluated.

**Compute.** Estimated forward/backward model FLOPs for the 300.0B retained training tokens:

- 2.43e21 with the 8.11 GFLOP/token estimator;
- 2.25e21 with 6N.

This excludes replayed steps after restarts, evaluation and compilation. Wall-clock was 21.5 h
from the first optimizer step (2026-11-04 16:10 UTC) to the last (2026-11-05 13:39 UTC),
including restarts. The 72-GPU phase ran 18.2 h from its first step (19:28 UTC).

## 7. Observations

Production observations, not controlled ablations.

- **Throughput:** the full sequence in section 5, not any one change, took MFU from 12% to 25%
  at 8 GPUs. A 6.5 GB-per-micro-batch attention plan-cache leak had blocked gradient
  accumulation.
- **Recipe:** absolute LRs from the ladder were used instead of sqrt(batch) scaling. The scaled
  LR (x4.2 at the 8M batch) made the 36-GPU loss climb in a pre-launch run.
- **Decay phase:** over the last 90B tokens, pooled validation bpb fell 0.061 and the 7-task
  average rose 5.6 points (6-task without BoolQ: 6.1). That change combines four things:
  - LR decay;
  - a data-mix change toward higher-quality and decay-only sources;
  - the FP8 -> bf16 head switch;
  - 90B more tokens.
- **No control was run** (a stable-mix decay branch).
- **Part of the bpb drop is domain shift:** decay-only validation sources fell the most (dolmino
  0.623 -> 0.489, finemath_4plus 0.563 -> 0.470).
- **BoolQ is about a third of the early benchmark jump.** In the first 331 decay steps the 7-task
  average rose 2.6 points; BoolQ alone (+6.0) contributed 0.9 of them. Without BoolQ the average went
  0.631 -> 0.651 by step 30,000 and 0.691 at the end, so about a third of the gain (2.0 of 6.1
  points) came early.
  The BoolQ jump is consistent with Dolmino's FLAN-format data, but this is not established.

## 8. Production lessons

The full incident log (I1-I43) is in `docs/pretrain/INCIDENTS.md` on the `research` branch.

1. **A hang watchdog must tolerate NFS.** One failed read of a heartbeat file mid-replace killed
   a healthy 36-GPU run. Fix: three consecutive stale polls. A separate hang at the first
   in-training benchmark pass (step 4,000) cost a 384-step replay. It did not recur after
   restart.
2. **Size Slurm memory per GPU.** With the cluster's `DefMemPerGPU`, `--mem=860G` still reserved
   the whole node at placement, so a 16 GB side job blocked the 9-node relaunch. Fix:
   `--mem-per-gpu`.
3. **Rank-0 host I/O stalls the whole job.** W&B `run.log` and NFS appends on rank 0 now run on
   background threads.
4. **Prefetch deep enough to ride out NFS latency.** Uploading a 216 GB checkpoint from the same
   NFS stalled training 2-3 min per hour. A shallow 8-micro-batch prefetch drained on whichever
   rank hit a latency spike. After raising it to 512 micro-batches (about 100 MB/rank), the
   multi-window stalls did not recur.
5. **A training-loss cliff at a schedule boundary is mostly the data mix.**
   - At the decay start the logged training loss fell about 0.26 nats: from 2.083 (mean over steps
     29,400-29,660, FP8 head, stable mix) to 1.820 (29,670-29,700, bf16 head, decay mix). The LR
     multiplier was still at least 0.95.
   - Weighting the same model's per-source validation losses (step 29,500, bf16) by the two
     manifests predicts 2.026 for the stable mix and 1.843 for the decay mix. The mix change alone
     therefore accounts for about 0.18 nats.
   - Subtracting this held-out estimate leaves about 0.081 nats unexplained. This is an estimate,
     not a bound on FP8 error: reweighted validation losses only approximate the training-batch mix
     effect, and the remaining contributors can offset each other. Those contributors are FP8 logit
     error, z-loss, train/val differences (the stable-phase gap was about 0.06), early adaptation to
     the newly added sources (Dolmino and FineMath-4+ are 18.5% of the decay mix and fall fast once
     trained on), and the start of LR decay.
   - The FP8 head's effect on quality was not isolated; a small-scale gate measured +1.1% loss for
     full-run FP8. Compare runs on `val/*`.
6. **Full-checkpoint exports need RAM.**
   - Exporting bf16 weights from a full checkpoint loads the 11.2 GB fp32 n-gram tensors, and the
     DCP load reads each tensor twice.
   - That OOM-killed the 16 GB uploader.
   - Fix: state uploads now go first, and exports of full checkpoints are deferred to a 200 GB job
     after training.
   - Tensors over 4 GB are exported in fp32.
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

**Code.** Six code snapshots trained the model (`runs/stage1/code-*`):

| Snapshot | Used from |
|---|---|
| `code` | step 0 |
| `code-20261104T162109` | step 242 |
| `code-20261104T183621` | step 1,718 |
| `code-20261104T192055` | step 1,719, 72 GPUs |
| `code-20261104T195027` | step 2,564 |
| `code-20261105T015710` | step 15,531 |

Notes on the snapshots:

- **Unused:** a seventh directory, `code-20261104T160109`, is a pre-launch snapshot that never
  trained.
- **Metadata:** the last four snapshots carry a copied `SNAPSHOT.json` (`tree_sha1`
  f0548392d51b), so their metadata does not identify their patches.
- **Published provenance:** all six snapshots, every launch command and SHA-256 hashes are in the
  state repo under `provenance/` (`README.md`, `MANIFEST.json`). Note that the per-checkpoint
  `checkpoints/*/run/code.tar.gz` and `launch_command.sh` contain only the *first* snapshot
  (`code`, tree 9397731ffcbd) and its original command; use `provenance/` instead.
- **Master:** master matches the final snapshot byte for byte on the core model, data,
  validation, benchmark, trainer, FSDP, kernel, optimizer, supervisor and entry-point files.

**Environment.** The cluster jobs do not use the repo's `uv` environment (torch 2.10). They use
the pretraining environment `$PRETRAIN_VENV`:

- built from `scripts/cluster/requirements-pretrain.txt` (torch 2.15.0, quack, FA4);
- activated by `scripts/cluster/env_pretrain.sh`;
- invoked by `scripts/cluster/run_pretrain_resilient.sbatch` through `$PRETRAIN_VENV/bin/torchrun`.

Build that environment on the target cluster first.

**Command.** Set `RUN` (run directory), `CODE` (a checkout of this repo) and `DATA` (the directory
holding `stage1.json` and `val.json` from `scripts/data`). Then:

```bash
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
     --set model.overrides.eos_token_id=151643   # stage 1 used 50256; see 8.7
# resume anywhere from the Hub
uv run python scripts/launch/hf_fetch_checkpoint.py --repo joey00072/ohara-d28-a1b-stage1-state \
  --run-dir $RUN --step latest   # or pre_decay
```

Exact per-snapshot launch commands are in the state repo's `provenance/` folder (from
`runs/stage1/launch_command*.sh`).

## 10. Limitations and next steps

- **Context:** stage 1 trained at 4k only.
  - Long-context claims are design intent; nothing was measured beyond 4k, except validation bpb
    on 4k windows of long documents.
  - Stage 2 is built but not run. It extends to 32k -> 128k -> 256k with:
    - YaRN [8] on the F/G/P layers (S layers never see distances over 128);
    - context parallelism;
    - a long-context mix;
    - RULER/NIAH gates.
- **Evaluation:**
  - Score the final checkpoint and Qwen3 with one harness on identical examples: full datasets,
    lm-eval sampling, the same validation windows and masks.
  - Add MMLU 5-shot, MMLU-Pro, GSM8K, TriviaQA, NQ and code.
  - Score Qwen3 on MMLU-cloze, and validate the final step.
- **Contamination:** rerun decontamination with BoolQ, and check Dolmino's FLAN subset against
  ARC and BoolQ.
- **Ablations:** none of the production choices were ablated at scale: the FP8 head, the 30%
  decay length, the decay mix, the forced local window, and `eos_token_id`.
- **Data release:** publish `val.json`, `exclude-v1.json` and the dataset revisions
  (`files.json`).
- **Data supply:** going past 308.6B tokens at these proportions means repeating sources,
  reweighting or adding sources.

## References

Identifiers as recorded in the project's research notes (`research` branch, `docs/pretrain/`):

1. HySparse2 (hybrid sparse attention with KV reuse). arXiv 2609.26368.
2. Qwen3.8-Next architecture report (gated attention, GatedNorm, optimizer layout, Gated DeltaNet
   hybrid). arXiv 2608.30320.
3. Qwen3 Technical Report. arXiv 2505.09388.
4. Moonlight: "Muon is Scalable for LLM Training". arXiv 2502.16982.
5. Polar Express (Amsel et al.). arXiv 2505.16932.
6. OLMES (cloze-formulation evaluation). arXiv 2406.08446.
7. OLMo 3 / Dolma 3 / Dolmino. arXiv 2512.13961.
8. YaRN. arXiv 2309.00071.
9. ProLong (long-context data recipe). arXiv 2410.02660.
10. DeepSeek-V3. arXiv 2412.19437.

**No identifiers recorded:**

- **DeepSeek-V4.1:** the causal encoder-decoder (CED).
- **mHC:** manifold-constrained hyper-connections.
- **Engram:** hashed n-gram memory.
- **Muon:** the original optimizer write-up.
- **Marin CORE:** the evaluation suite.

These are cited by name only and should be resolved before external publication.
