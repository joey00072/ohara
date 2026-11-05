# Ohara-D28-A1B: a hybrid sparse-attention MoE trained on 300B tokens in under a day

**Stage 1 technical report.** Model: `ohara` `HybridCED`, depth 28, about 1B active / 24B total
parameters. Trained 2026-11-04 to 2026-11-05 on one GB300 NVL72 domain (32 -> 36 -> 72 GPUs).
Weights: `joey00072/ohara-d28-a1b-stage1` (bf16) and `joey00072/ohara-d28-a1b-stage1-state` (full
resumable state). W&B: `joey00072/ohara-pretrain`, run `stage1-d28`.

## Abstract

We train a 28-layer hybrid language model that combines:

- a causal encoder-decoder (CED) split,
- sliding-window attention with 128-token windows,
- token-sparse attention that reuses the key/value cache and top-k selection of the latest global layer
  (HySparse2-style),
- a 4-stream mHC residual with identity mixing,
- a 256-expert top-8 MoE with quantile load balancing, and
- 5.6B rows of hashed n-gram embeddings.

At about 1.25B effective active parameters per token (7.0 GFLOP/token at 4k) and 24B total, it
was trained for 300B tokens of an open, decontaminated mix in a constant-then-decay (WSD)
schedule with Muon. Total compute was 2.4e21 FLOPs.

The final model reaches 0.584 bits/byte on our 17-source validation set. Its benchmark macro
average is 0.696, over HellaSwag, ARC-E/C, PIQA, WinoGrande, BoolQ and MMLU-cloze. That beats
Qwen3-1.7B-Base on 5 of 6 shared tasks and is comparable to Qwen3-4B/8B on commonsense tasks,
with roughly 120x fewer training tokens.

The training stack reaches 22% MFU (68k tokens/s/GPU) at 72 GPUs, and the run survived five
classes of production failure (section 8).

## 1. Motivation

The goal was the best model obtainable in about one day of one NVL72 rack, measured by:

- **Quality per training FLOP:** loss and downstream accuracy for a fixed compute budget.
- **Cheap long-context inference:** attention cost and KV memory that grow slowly with length,
  so that a later stage can extend context to 256k.
- **Throughput:** the highest tokens/s the hardware allows, because at fixed wall-clock,
  throughput *is* model quality.

Three observations drove the design:

1. **Most attention is local.** A small number of global layers plus sliding windows recover
   full-attention quality (Gemma/Mistral-style SWA, HySparse). Sparse layers that *reuse* the
   global layer's KV and selection add long-range recall for almost no extra KV memory.
2. **Parameters are cheap; FLOPs are not.** A fine-grained MoE (256 experts, top-8, expert width
   448) and large hashed n-gram tables add capacity with almost no per-token compute.
3. **Optimizer and stability choices transfer.** Muon with Moonlight scaling, Qwen3.8's optimizer
   layout, gated attention and GatedNorm were adopted from recent reports after small-scale
   checks, not re-derived.

The architecture was chosen by an ablation search at depths 6-14 and 1e17-3e18 FLOPs, at 2k and
16k context, against a Qwen3.8-style baseline. At 3e18 FLOPs the final layout leads that baseline
by about 0.005 bpb. The full logs are on the `research` branch (`docs/hybrid_arch_search.md`,
`examples/arch_search.py`, `scripts/ladder/`).

## 2. Architecture

| | |
|---|---|
| Width / heads | 1792 / 14 query heads x 128 |
| Layers | 28 = 14 encoder + 14 decoder |
| Layout | `SSSSSFSSSSSSSF` (encoder) + `GPPPPPGPPPPPGP` (decoder) |
| Vocabulary | Qwen3, 151,936 (padded); untied embedding and LM head |
| MoE | 256 routed experts, top-8, expert width 448, SwiGLU; quantile balancing + aux 1e-3 |
| N-gram | 2 modules (layers 2 and 16), 4 hash heads, 1.56M rows each per head |
| Residual | mHC, 4 streams, identity mixing (rank-224 low-rank read/write) |
| Norms | RMSNorm, QK-norm, GatedNorm on block inputs |
| Parameters | 23.85B total = 17.70B transformer matrices + 5.60B n-gram + 0.27B embedding + 0.27B head; 0.98B active matrices (1.25B effective incl. embedding/head) |
| FLOPs | 7.0 GFLOP/token at seq 4096 (training: 8.1 GFLOP/token incl. attention) |

**Layer kinds.** Defined in `ohara/models/hybrid/config.py`:

- **S: sliding-window attention.** Window 128, own K/V with one KV head (MQA), partial RoPE on
  32 of 128 dimensions. Most of the encoder is S.
- **F: full causal attention** with its own K/V. One in the middle of the encoder (layer 6) and
  one at its end (layer 14). F layers are the "bridge" sources.
- **G: global decoder attention.** Its K/V are projected from the encoder output (`bridge=last`,
  as in DeepSeek-V4.1's CED). The decoder therefore attends to a fixed, fully contextualised
  memory. A G layer also computes a top-k (k=256) token *selection* from its scores.
- **P: token-sparse attention.** It reuses the latest G layer's K/V and selection and attends
  to the 256 selected tokens plus a forced recent window of 128 (`decoder_local=forced`,
  HySparse2). There is no separate SWA branch, so P layers add no KV cache.

**Gated attention.** Each attention output passes through a sigmoid gate (Qwen3.8), which
removes the need for attention sinks.

**mHC identity residual.** Four residual streams, each block reads a learned low-rank mix and
writes back, with the mixing matrix fixed to identity. HySparse2 found the Sinkhorn mixing
unnecessary; it was also unnecessary in our ablations.

**N-gram tables.** Hashed 2/3-gram embeddings (Engram-style) are added at layers 2 and 16: about
5.6B cheap parameters for lexical memory. They are row-sharded across all ranks.

**Why this layout** (`docs/hybrid_arch_search.md` on `research`):

- **mHC-identity residual:** beats Qwen's gated 4-branch residual by 0.006-0.009 bpb. Sinkhorn
  mixing adds nothing over identity, and a single residual stream is worst.
- **Forced local window in P layers** (no own-KV SWA branch): about a tie with the gated SWA
  branch (-0.0017 at 2k, +0.001 at 16k, 2-3 seeds) and cheaper, with no extra KV cache.
- **CED bridging** (`bridge=last`): about neutral in quality (-0.0003 at 2 seeds without it). It
  is kept because a decoder that reads a fixed encoder memory halves prefill work. A shallow
  encoder starves the decoder at long context, so the split is 14/14.
- **Top-k selection budget:** at 2k, k from 64 to 512 is within 0.002.
- **Expert width 448:** 512 costs 6.4% more FLOPs for no measurable gain.

## 3. Training recipe

All hyperparameters were set from a proxy ladder (d8/d12/d16, 0.25-4B tokens) with width
transfer under Moonlight scaling. The study is on the `research` branch (`docs/pretrain/hparams.md`).

| | |
|---|---|
| Context | 4096 |
| Global batch | 7,077,888 tokens (1,728 sequences); constant across 32/36/72 GPUs |
| Steps / tokens | 42,385 / 300.0B |
| Schedule | 1000-step linear warmup, constant, then 1-sqrt decay to 0 over the last 30% (from step 29,669) |
| Optimizer | MuonAdamW |
| Muon | all hidden matrices incl. experts; LR 3e-3 in Moonlight units (0.2 sqrt(max(A,B))); WD 0.1; momentum 0.85 -> 0.95 over 300 steps; Polar Express orthogonalization, distributed across ranks; q/k/v orthogonalized per head (Qwen3.8 layout) |
| AdamW | routers, attention gates, low-rank mixers: 2.6e-3, WD 0.025; LM head 5.2e-3; embedding and n-gram 0.196 (n-gram WD 0); norms/scalars 5e-3 |
| Clipping / losses | grad clip 0.5; z-loss 1e-4; router aux 1e-3 |
| Precision | bf16 compute, fp32 masters and reductions; FP8 (E4M3/E5M2) LM head during the constant phase, bf16 from the decay onward |

**Prediction vs outcome.** The ladder predicted the loss *shape*; absolute bpb does not transfer
across tokenizer and data. The decay delivered the predicted large drop: validation went from
0.646 bpb before decay to 0.584 at the end, and the benchmark macro average from 0.628 to 0.696.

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
  | Decay mix | Dolmino |

  412.6B tokens were tokenized and verified.
- **Mix:**

  | Phase | Mix |
  |---|---|
  | Stable (0-210B) | DCLM 35%, FineWeb-Edu 26%, Stack-Edu 13%, PDFs 5%, FineMath 5%, peS2o 3%, StackExchange 3%, MegaMath 3%, arXiv 2%, books 2%, code-web 2%, wiki 1% |
  | Decay (210-300B) | Dolmino 15% enters; DCLM drops to 20%; math (FineMath-4+ 3.5%, MegaMath 3.5%) and Stack-Edu (14.5%) go up |
- **Decontamination:** 29.9k documents overlapping eval sets were removed by an exclusion list.
- **Loader:** deterministic mixture loader with a Feistel shuffle, per-source block quotas and
  elastic resume. The data position is checkpointed, and the same order holds at any world size.
  It prefetches 512 micro-batches (see 8.4).
- **Validation:** 17 held-out sources, a fixed token budget, every 500 steps (about 5 s).

## 5. Systems

**Parallelism.** On one NVL72 domain, the fastest layout for a 24B-parameter model was not EP:

- Expert all-to-all dominated MoE time at expert width 448.
- **Step-level FSDP** (`ohara/distributed/zero.py`) keeps sharded fp32 masters.
- It all-gathers bf16 weights *once per step* and keeps them unsharded across micro-batches.
- It reduce-scatters gradients per bucket and prefetches the next step's gather.
- Every layer then compiles to a single graph.

**Kernels** (`ohara/kernels/`):

- CUDA graphs per block.
- Triton sliding-window and index-sparse attention, with a plan cache cleared per micro-batch.
- quack grouped GEMMs for experts, with a fused gather/gate-up path.
- Fused mHC read/write.
- Fused QK-norm + partial RoPE.
- Fused linear cross-entropy with z-loss and an optional FP8 path.
- A Triton quantile-balancing solver: 16-ary search, 6.4 s -> 34 ms.

**Throughput.** MFU is against 2.5 PFLOPS dense bf16 per GPU, using the model's own FLOP count.

| Setup | tok/s/GPU | MFU |
|---|---|---|
| 1 GPU baseline (start) | | 2.5% |
| 8 GPUs, step FSDP + CUDA graphs + fused norm/RoPE, FP8 head | 78k | 25.4% |
| 36 GPUs (stage 1) | 72k | 23.4% |
| 72 GPUs (stage 1, FP8 head) | 67.8k | 22.0% |
| 72 GPUs (decay, bf16 head) | 65k | 21.1% |

At 72 GPUs that is 4.9M tokens/s, or 300B tokens in about 17 h of pure training.

**Resilience** (`scripts/cluster/supervise.py`, `ohara/pretrain/resilience.py`):

- A supervisor holds a single-instance lock and adopts running jobs.
- It picks the largest valid node count (18/16/12/9/8 nodes keep the batch exact).
- It excludes nodes only for *new* hard GPU faults.
- It restarts from the latest checkpoint after crashes, hangs or preemption.
- A hang watchdog needs 3 consecutive stale heartbeats before it kills a job.
- SIGUSR1 triggers save-and-exit.
- Checkpoints are torch DCP every 30 minutes (2 temporary kept), plus permanent milestones:
  bf16 weights at every 10%, and full state at `pre_decay` and `100pct`.

**Hub sync** (`scripts/launch/hf_pusher.py`):

- A supervised CPU job pushes full resumable state hourly and keeps only the last 3 on the Hub,
  plus the pinned `pre_decay`. History is squashed and LFS purged, so the space is really freed.
- A `COMPLETE.json` marker is written last, so a partial upload is never trusted.
- `hf_fetch_checkpoint.py` restores a checkpoint on any cluster.

## 6. Results

**Validation (17-source mix; z-loss excluded).**

| Step | Tokens | Val loss | bpb |
|---|---|---|---|
| 4,000 | 28B | 1.983 | 0.694 |
| 10,000 | 71B | 1.897 | 0.664 |
| 16,000 | 113B | 1.874 | 0.656 |
| 23,000 | 163B | 1.858 | 0.650 |
| 29,500 (pre-decay) | 209B | 1.845 | 0.645 |
| 35,000 | 248B | 1.724 | 0.603 |
| 42,000 (final eval) | 297B | **1.669** | **0.584** |

**Benchmarks.**

- **Our numbers:** in-training harness, 1000-example fixed subsets per task, so about ±1.5 points
  of noise. Shots follow Marin's CORE suite.
- **Qwen3 numbers:** the same task set via lm-eval on full datasets, run on worker-0..7.
- **Shot counts:** HellaSwag 0-shot, ARC-E/C 10-shot, PIQA 10-shot, WinoGrande 0-shot, BoolQ 10-shot.

| Task | **Ohara final** | pre-decay (step 28k) | Qwen3-1.7B | Qwen3-4B | Qwen3-8B |
|---|---|---|---|---|---|
| HellaSwag (acc_norm) | **0.782** | 0.68 | 0.665 | 0.738 | 0.787 |
| ARC-Easy (acc_norm) | **0.836** | 0.77 | 0.821 | 0.863 | 0.882 |
| ARC-Challenge (acc_norm) | **0.579** | 0.51 | 0.541 | 0.641 | 0.677 |
| PIQA (acc_norm) | **0.809** | 0.77 | 0.764 | 0.798 | 0.820 |
| WinoGrande (acc) | **0.669** | 0.62 | 0.644 | 0.711 | 0.720 |
| BoolQ (acc) | 0.714 | 0.67 | 0.825 | 0.864 | 0.882 |
| MMLU (cloze, acc_norm) | 0.473 | 0.39 | n/a (letter format) | n/a | n/a |
| Macro (acc_norm where defined) | **0.696** | 0.628 | | | |

**Reading the table:**

- With 0.3T training tokens (Qwen3: ~36T) the model beats Qwen3-1.7B on five of six shared tasks.
- It matches Qwen3-4B on PIQA and Qwen3-8B on HellaSwag.
- It is weaker on knowledge and reading comprehension (BoolQ, MMLU), as expected from the token
  budget and a web-heavy mix.
- Math and code (GSM8K, HumanEval) were not evaluated in stage 1.

**Compute:** 300.0B tokens x 8.1 GFLOP/token = **2.43e21 FLOPs** (6N: 2.25e21). Wall-clock was
21.7 h from first step to last, including restarts. The 72-GPU phase ran 18.3 h.

## 7. What mattered most (measured)

- **Throughput:** step-level FSDP + CUDA graphs: 12% -> 25% MFU at 8 GPUs. Fixing a 6.5 GB per
  micro-batch attention plan-cache leak made accumulation fit.
- **Recipe:** absolute LRs from the ladder instead of sqrt(batch) scaling. The scaled LR (x4.2 at
  8M batch) made the 36-GPU loss climb.
- **Decay:** 30% 1-sqrt decay on a higher-quality mix gave -0.061 bpb and +6.8 points of
  benchmark macro average in the last 90B tokens.

## 8. Production lessons

The full incident log (42 entries) is on the `research` branch (`docs/pretrain/INCIDENTS.md`).
The ones worth knowing before running this stack again:

1. **A hang watchdog must tolerate NFS.** One failed read of a heartbeat file mid-replace killed a
   healthy 36-GPU run. Fix: three consecutive stale polls.
2. **Size Slurm memory per GPU.** With the cluster's `DefMemPerGPU`, `--mem=860G` still reserved
   the whole node at placement, so a 16 GB side job blocked the 9-node relaunch. Fix:
   `--mem-per-gpu`.
3. **Rank-0 host I/O stalls the whole job.** W&B `run.log` and NFS appends on rank 0 now run on
   background threads.
4. **Prefetch deep enough to ride out NFS latency.** Uploading a 202 GB checkpoint from the same NFS
   stalled training 2-3 min per hour. A shallow 8-micro-batch prefetch drained on whichever rank
   hit a latency spike. Fix: 512 micro-batches (about 100 MB/rank), after which there were no stalls.
5. **Don't trust training loss across a precision switch.** The FP8 LM head inflated the *logged*
   training loss by about 0.25 nats. It fell off a cliff when the head switched to bf16 at the
   decay, while validation (the trustworthy metric) moved 0.04. Compare runs on `val/*`.
6. **Full-checkpoint exports need RAM.** Exporting bf16 weights from a full checkpoint loads an
   11.2 GB fp32 n-gram tensor twice. That OOM-killed the 16 GB uploader. Exports of full
   checkpoints are deferred until nodes are free, and state uploads always go first.
7. **Two parser and config bugs** shipped silently and were caught by monitoring:
   - `--set x=false` parsed as truthy; now fixed.
   - The model's `eos_token_id` was left at 50256, the GPT-Neo end-of-text token from the ablation
     tokenizer, instead of Qwen3's 151643. The n-gram module uses it to reset hashes at document
     starts, so stage 1 hashes n-grams across documents.
   - The trained weights expect this behaviour, so this checkpoint's config keeps 50256. New runs
     should set 151643.

## 9. Reproducing

```bash
uv sync
# data: scripts/data (sources, download+tokenize, manifests with decay phase + decontam list)
# launch (one NVL72 domain, Slurm): supervisor + uploader; the supervisor relaunches on failure
python scripts/cluster/supervise.py --run-dir $RUN --workdir $CODE --name stage1 \
  --pool 'worker-[0-17]' --nodes 18 --min-nodes 8 --max-micro-batch 12 --batch-tokens 7077888 \
  --pusher-cmd 'RUN_NAME=stage1 CODE=$CODE bash $CODE/scripts/launch/hf_pusher.sh' \
  -- examples/pretrain_hybrid.py --preset fsdp_full_fast --set data.source=$DATA/stage1.json \
     --set batch.total_tokens=3e11 --set batch.seq_len=4096 --set optim.matrix_lr=3e-3 \
     --set optim.weight_decay=0.1 --set optim.muon_update_scale=moonlight \
     --set data.prefetch=512 --set bench.enabled=true --set eval.source=$DATA/val.json ...
# resume anywhere from the Hub
python scripts/launch/hf_fetch_checkpoint.py --repo joey00072/ohara-d28-a1b-stage1-state \
  --run-dir $RUN --step latest   # or pre_decay
```

The exact launch commands for every phase of the run are in `runs/stage1/launch_command_*.sh` on
the cluster and in the HF state repo (`run/`).

## 10. Limitations and next steps

- **Context:** stage 1 trained at 4k only. Stage 2 (built, not run) extends to 32k -> 128k ->
  256k:
  - YaRN on the global and sparse layers only (S layers never see a distance > 128);
  - context parallelism for activations;
  - a long-context data mix;
  - RULER/NIAH gates.
- **Evaluation coverage:** benchmarks were in-training subsets. A full offline suite (MMLU 5-shot,
  MMLU-Pro, GSM8K, TriviaQA, NQ, code) on the final checkpoint is the next measurement.
- **Data:** the decontaminated open sources cover about 308B tokens. Training past 300B needs new
  sources.
- **FP8:** the FP8 LM head's quality cost was not isolated, beyond the metric artifact in 8.5.
  Measure it before reusing it.
