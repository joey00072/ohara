# Long-context extension for Ohara-D28-A1B: 4k -> 128k -> 256k (1M stretch)

Research survey and recipe, 2026-11-05. Scope: literature from 2023-2026 plus an independent
review of the stage-2 plan on the `research` branch (`docs/pretrain/long_context.md`,
`ohara/kernels/rope.py`). Sources are numbered `[n]` and listed at the end with URLs.

Confidence markers:
- **(primary)**: read in the paper or official model card.
- **(secondary)**: from a summary or aggregator, not checked against the primary text.
- **(memory)**: from prior knowledge of the paper, not re-fetched for this report. Verify these
  before relying on them for a decision.

---

## 0. TL;DR

1. **The plan is broadly sound.** It covers the right ground: the 32k -> 128k -> 256k staging,
   context parallelism (CP) with an all-gather of the MQA KV, YaRN on F/G/P only, a short-data
   replay, and NIAH/RULER gates. The systems half (CP, memory, recompute) is the strongest part.
2. **The positional-encoding A/B misses its strongest arm.** Arm (C) is described as
   "HySparse2 found NoPE global layers need none", but (C) is *RoPE at theta 10k, unscaled*, not
   NoPE.
   - HySparse2 actually runs its full and sparse layers as **NoPE**, with RoPE only on the SWA
     layers, and extends to 256k with no RoPE change at all [1].
   - Kimi Linear (NoPE in the MLA layers) [12], Llama 4 iRoPE [17] and Cohere's RNoPE-SWA [27]
     point the same way.
   - Our own ablation found NoPE globals cost only 0.0015-0.004 bpb at short context.
   - So add an arm **(D): drop RoPE on F/G/P (DroPE-style [24]) and recalibrate**. It is the
     only arm with no positional ceiling at 1M.
3. **k = 256 is probably too small at 128k-256k.** The reference designs select more:
   - HySparse2: 1,024 tokens at up to 256k [1].
   - DeepSeek-V3.2 DSA: 2,048 [6].
   - DeepSeek-V4: top 512/1,024 compressed entries, about 2k-4k raw tokens [5].
   - NSA: about 1k tokens plus a 512 window [29]. InfLLM-v2: 64 blocks x 64 = 4k tokens [30].

   Our k is also shared by all 14 MQA heads, because selection uses the head-mean probability.
   The 2k ablation (k = 64-512 within 0.002 bpb) says nothing about 256k. Plan k = 1,024 for
   stages of 128k and above, decided by a cheap inference-time sweep first.
4. **Treat the constant x2.0 YaRN logit temperature on all 128 dims as a hypothesis, not a
   default.**
   - The 0.1 ln s + 1 rule was fitted on full-RoPE Llama models [2].
   - Only 4 of our 16 rotary pairs, i.e. 8 of 128 dims, are fully interpolated, so the entropy
     shift it corrects is much smaller for us.
   - A position-dependent log scale is a better default: exactly 1 below 4k, reaching 1.42 at
     256k, in the style of Llama 4 / SSMax [17][26]. It preserves short-context behaviour by
     construction.
5. **Use a lower LR.** Long-context continued pretraining in the literature runs at **0.03-0.05x
   the stage-1 peak**:
   - DeepSeek-V3: 7.3e-6 against a 2.2e-4 peak [7].
   - HySparse: 3e-5 against 8.3e-4 [3].
   - HySparse2: 5e-5 against 1e-3 [1].
   - ProLong: 1e-5 on Llama-3 [9].

   0.1x is the high end. Sweep {0.02, 0.05, 0.1}, not {0.03, 0.1, 0.3}.
6. **Fold 128k and 256k into one stage.** Our measured throughput is flat from 32k to 256k
   (17-21k tok/s/GPU). Two findings support training straight at 256k with mixed document
   lengths:
   - ProLong: training longer than the eval length helps at the eval length [9].
   - UltraLong: one-step extension beats multi-step [20].

   Recipe: 32k (about 25B tokens) then 256k (about 35B tokens), with an optional 1M touch-up.
7. **Data.** Use an open long mix built from:
   - Dolma 3 Longmino [15];
   - books;
   - olmOCR PDFs;
   - full arXiv papers;
   - **repo-level** code. Stack-Edu is file-level, so this needs a new source.
   - 5-10% synthetic retrieval/aggregation tasks (OLMo 3 CWE/REX [14], Qwen2.5-1M [8]).

   Train with about 50-60% long tokens, the rest replayed short decay-mix data, and
   **intra-document masking** [9][16].

---

## 1. What the frontier and open reports did

Notation:
- "ABF" = raise the RoPE base (theta).
- "PI" = position interpolation.
- "YaRN" = frequency-wise interpolation plus logit temperature.
- Long/short = fraction of tokens from long documents versus short replay.

| Model (report) | Stage lengths | Tokens per stage | RoPE method, theta / factor | LR in long stages | Long/short data | Doc masking | Reported long-context results |
|---|---|---|---|---|---|---|---|
| **Qwen2.5-1M** [8] (primary) | 4k -> 32k -> 64k -> 128k -> 256k (pretraining); 1M at inference | not stated | ABF: 10k -> 1M (32k, 64k) -> 5M (128k) -> 10M (256k); inference adds DCA + YaRN, at least 4x | not stated | Stages 3-5: 75% at the current maximum length, 25% shorter. Synthetic data: FIM, keyword- and position-based retrieval, paragraph reordering | not stated | 14B-1M RULER@128k rose 37.6 -> 56.0 -> 83.8 -> 87.6 across the 32k/64k/128k/256k stages. Instruct models: 7B-1M RULER@128k 84.4, 14B-1M 92.2 |
| **Qwen3** [10] (primary) | 4k (30T) -> 4k reasoning stage (about 5T) -> 32k | "hundreds of billions" at 32k | ABF 10k -> 1M; YaRN + DCA 4x at inference (128k) | not stated | 75% at 16-32k, 25% at 4-16k | not stated | Post-trained, non-thinking RULER@128k: 4B 66.0, 30B-A3B 79.2. Base models (from the SmolLM3 table [16], YaRN beyond 32k): 1.7B 70.6/57.2/43.0 and 4B 84.0/60.3/47.2 at 32k/64k/128k |
| **DeepSeek-V3** [7] (memory) | 4k -> 32k -> 128k | about 63B at 32k (1,000 steps x 1,920 x 32k) plus about 63B at 128k (1,000 steps x 480 x 128k) | YaRN s = 40, alpha 1, beta 32, logit scale (0.1 ln s + 1)^2; one factor for both stages; MLA decoupled RoPE on 64 dims | 7.3e-6, the final pretraining LR (peak 2.2e-4, about 0.033x); constant | not stated | not stated | NIAH strong to 128k |
| **DeepSeek-V3.2 (DSA)** [6] (primary + secondary) | continued from V3.1-Terminus at 128k | Dense warm-up (indexer only): 2.1B (1,000 steps x 16 x 128k). Sparse stage: about 944B (15,000 steps x 480 x 128k) | inherited (YaRN) | warm-up 1e-3 (indexer only); sparse 7.3e-6 | same as V3.1 long data | n/a | Parity with V3.1 on long benchmarks; top-k 2,048 |
| **DeepSeek-V4 Flash / Pro** [5] (primary) | 4k -> 16k -> 64k -> 1M (native) | 32T / 33T total; per-stage counts not found | partial RoPE on 64 dims (theta not found). CSA: compression m = 4, top-k 512 (Flash) / 1,024 (Pro), window 128. HCA: m' = 128, dense | cosine from 2.7e-4 (Flash) / 2.0e-4 (Pro) to 0.1x, over all of pretraining | long documents emphasise papers and technical reports | not stated | Dense attention for the first 1T tokens; sparse from 64k after a short indexer warm-up. Base LongBench-v2: V3.2 40.2, Flash 44.7, Pro 51.5. Post-trained MRCR@1M: 78.7 / 83.5 |
| **Kimi K2** [11] (secondary) | 4k -> 32k; YaRN to 128k | 400B at 4k (annealing), then 60B at 32k | YaRN | (MuonClip) | not stated | not stated | 128k served |
| **Kimi Linear** [12] (secondary) | to 1M | 1.4T / 5.7T runs | **NoPE in the MLA layers**; position comes from the KDA (linear) layers | not stated | not stated | not stated | RULER@128k 84.3 (MLA baseline 81.3); RULER@1M 94.8 (unverified) |
| **MiniMax-01** [18] (primary table via search) | 128k -> 512k -> 1M (after a main phase at about 8k, secondary) | 300B / 32B / 26B | RoPE on half the dims in the softmax layers; base 5M -> 10M -> 10M | not found | short (<32k) / medium (32-128k) / long (>128k): 30/70/0, then 35/35/30, then 30/30/40 | not found | Trained to 1M, inference to 4M |
| **Llama 3.1** [19] (memory) | 8k -> 128k in 6 gradual stages | about 800B total | theta 500k plus "llama3" frequency scaling (factor 8) | not detailed | not detailed | yes (document mask in long stages) | 128k; strong NIAH; RULER@128k about 77 (8B-Instruct) |
| **Llama 4** [17] (secondary) | mid-training to 256k (Scout claims 10M) | not stated | **iRoPE**: every 4th layer is NoPE with full attention; the others are RoPE with 8k chunked attention; inference-time **attention temperature** on NoPE layers (`floor_scale` 8192, `attn_scale` 0.1) | not stated | not stated | not stated | 10M claimed; independent long-recall results are mixed |
| **Gemma 3** [21] (primary + secondary) | 32k pretraining -> 128k at the end of pretraining | not stated | local layers theta 10k (window 1,024, 5:1 local:global); global layers theta 1M plus PI factor 8 at rescale | not stated | not stated | not stated | 128k (1B model: 32k) |
| **GLM-4.5** [22] (primary) | 4k -> 32k (repo-level code mid-training) -> 128k (long context and agent data) | 500B repo-level code; 100B long + agent | ABF 10k -> 1M at 32k | not found | Repo-level code: same-repo files concatenated, plus issues, PRs and commits | not found | GLM-5 later added a 200k stage (1T at 32k, 500B at 128k, 50B at 200k) [22b] |
| **SmolLM3-3B** [16] (primary) | 4k -> 32k -> 64k; YaRN x2 to 128k | 50B + 50B | ABF 1.5M (32k), then 5M (64k); **NoPE on every 4th layer** | not stated (pretraining 2e-4, WSD) | natural long documents of the decay mix. **Upsampling books, repos and long web did not improve RULER/HELMET** | **yes** (intra-document) | Base RULER 76.4 / 67.9 / 61.0 at 32k/64k/128k |
| **OLMo 3** [14][15] (secondary) | 8k -> 65k | 50B (7B), 100B (32B) | YaRN on the full-attention layers | not found | Dolma 3 Longmino: long PDFs plus synthetic CWE (7.4B) and REX (1.5B) | yes | 1B tokens nearly saturates 4-16k; 32-65k needs 10-50B. Merges the last 3 checkpoints |
| **Phi-3 / Phi-3.5-mini-128k** [23] (memory) | 4k -> 128k | not stated | LongRoPE (searched per-dimension factors), short/long factor switch | not stated | not stated | not stated | 128k |
| **Phi-4** [23b] (memory) | 4k -> 16k mid-training | about 250B | theta 250k | 0.1x pretraining peak | 30% new long data + 70% replay | not stated | 16k |
| **LongRoPE2** [25] (secondary) | Llama3-8B 8k -> 128k | 10B | Evolutionary search of per-dimension factors, guided by "needle-driven" perplexity. **Critical-dimension** fix: high dimensions are under-trained, so they need more scaling than theory predicts. Mixed context-window training (original RoPE on short inputs) | not stated | not stated | not stated | RULER@128k 82.0 (YaRN 49.4, NTK 73.2); keeps >98.5% of short-task accuracy; 80x fewer tokens than Llama 3.1 |
| **ProLong-8B** [9] (primary) | Llama-3-8B-Instruct: 64k -> 512k | 20B + 20B | ABF 8e6 -> 1.28e8 | **1e-5**, 10% warmup, cosine to 1e-6 per stage; batch 4M -> 8M | **60% long** (30% repos, 30% books, 3% textbooks) / **37-40% short** | **yes, helps short and long** | HELMET@128k avg 49.4 (recall 98.8, RAG 63.2, ICL 86.5). Training at 512k beats training at 64k when evaluated at 64k |
| **UltraLong** [20] (secondary) | Llama-3.1-8B-Instruct: 128k -> 1M / 2M / 4M | about 1B per model | YaRN, factor 128 / 256 / 512 | not found | length-upsampled corpus (docs >8k upsampled, <4k downsampled) | separate documents | One-step extension beats multi-step. 100% NIAH to 4M; short benchmarks kept |
| **Nemotron Nano 2** [28] (secondary) | Mamba-2 hybrid: continued pretraining at 512k | 18.9B | Mamba plus a few attention layers | **4.5e-6, constant** | includes synthetic long-document QA | not found | Aligned 9B RULER@128k 82.2 (Gemma3-12B 80.7) |
| **HySparse** [3] (primary) | 7B: 8k (1T) -> 32k (200B); 80B-A3B: native 32k (500B) | see left | ABF to 640k | 7B: 3e-5 (peak 8.3e-4) | not stated | not stated | RULER@32k: 7B 89.3; 80B 87.4 (full attention 82.1). Block 64, top 16 blocks (1,024 tokens), SWA 128 |
| **HySparse2** [1] (primary) | 80B-A3B: 32k pretraining (about 500B) -> 256k in "post-training" (about 100B, agentic data) | 500B + 100B | **SWA layers: partial RoPE on 64 dims, theta 10k. Full and sparse layers: NoPE. No RoPE change needed for extension** | Muon, WSD peak 1e-3; extension peak 5e-5 | not stated | not stated | RULER@32k 90.8; RULER-v2@256k 58.5 (HySparse 32.6, Hybrid SWA 35.7). k = 1,024 tokens plus a forced window of 128. Token-level beats block-level selection at equal budget (RULER-v2 56.1 vs 49.6) |
| **InfLLM-v2 / MiniCPM4** [30] (primary card) | dense to 8k, sparse beyond (`dense_len` 8192) | not found | n/a | not found | not found | not found | Block 64, top-k 64 blocks, window 2,048, plus compression kernel 32 / stride 16. Keeps 98.1% of long-context understanding at 4x speed |

**Patterns:**

- **Token budgets for the extension:**
  - 10-60B tokens is enough to reach 128k from a decent base: LongRoPE2, ProLong, Kimi K2,
    OLMo 3.
  - 100B+ buys the last few RULER points: SmolLM3, DeepSeek-V3, GLM-4.5.
  - 1-20B extends further once 128k works: UltraLong, Nemotron Nano 2.

  Our plan (70B) is generous relative to the 300B pretraining budget, about 23%.
- **Positional encoding:**
  - **Full-RoPE models use ABF to theta 1M-10M or YaRN.**
  - **Hybrids put NoPE (or long-period RoPE) on the global layers:** HySparse2, Kimi Linear,
    Llama 4, SmolLM3's 1-in-4 NoPE layers, Command A's RNoPE.
  - **Every hybrid keeps RoPE on the local layers unchanged:** Gemma 3, HySparse2.
- **LR:** typically a small constant, 0.03-0.05x the pretraining peak, or the final pretraining
  LR. A re-decay to 0 at the end is common in WSD-style recipes.
- **Long-data share:** 60-75% at the current maximum length (ProLong, Qwen2.5-1M, MiniMax),
  with 25-40% short replay.
- **Document masking:** whoever reports on it says it helps (ProLong, SmolLM3, Llama 3.1,
  OLMo 3).

---

## 2. RoPE extension theory for our partial RoPE (16 pairs, theta 10k, trained at L = 4k)

### 2.1 What our 16 rotary pairs look like

Pair i has wavelength lambda_i = 2 pi * 10000^(i/16). The columns below are computed exactly.

| Pair i | lambda (tokens) | Turns within 4k | lambda after full YaRN /64 | lambda at theta 1M |
|---|---|---|---|---|
| 0 | 6 | 652 | (kept) | 6 |
| 4 | 63 | 65 | (kept) | 199 |
| 5 | 112 | 37 | (kept) | 471 |
| 6 | 199 | 21 | ramp | 1,117 |
| 8 | 628 | 6.5 | ramp | 6,283 |
| 10 | 1,987 | 2.1 | ramp | 35,333 |
| 11 | 3,533 | 1.16 | ramp (about 86% interpolated, lambda about 22.6k) | 83,788 |
| 12 | 6,283 | 0.65 | 402,124 | 198,692 |
| 13 | 11,173 | 0.37 | 715,089 | 471,172 |
| 14 | 19,869 | 0.21 | 1,271,627 | 1,117,326 |
| 15 | 35,333 | 0.12 | 2,261,309 | 2,649,597 |

Consequences:

1. **Critical dimension.** Pairs 0-11 (24 of the 32 rotary dims) completed at least one full
   period during 4k pretraining; pairs 12-15 did not. The extrapolation scaling-law analysis [31]
   calls 24 the "critical dimension". Only the 4 slowest pairs (8 dims, **6% of each 128-dim
   head**) can produce out-of-distribution rotation angles at longer lengths. The other 96 dims
   are NoPE.
   - So our model is already **mostly NoPE** on F/G/P.
   - The long-context failure mode of full-RoPE Llama, where every dim has unseen low-frequency
     angles, is much milder here.
2. **YaRN s = 64 caps at 256k exactly.** At 256k the fully interpolated pair 12 turns 0.64
   times, matching the 0.65 turns it saw at 4k.
   - At 1M, pairs 12-15 see 2.6x their trained angle range: out of distribution again.
   - **The 1M stretch therefore needs s = 256** (a frequency change, hence retraining) or an
     inference trick such as DCA [8].
   - The plan's "one factor from the start, never change it" is right for 256k but locks in the
     256k ceiling.
3. **Theta 10k, unscaled (arm C) has no out-of-distribution angles once T is 36k or more.**
   - Fine-tuning at 32k or longer means every pair has completed at least one full turn
     (pair 15 needs 35k), so every angle has been seen.
   - What is left is periodic aliasing of distances beyond 35k: position becomes ambiguous
     modulo about 35k on the slowest pair.
   - This is the "small base plus long fine-tune extrapolates" regime of [31].
   - It is cheap and has no 1M ceiling. The cost is that RoPE gives no long-range ordering, so
     the model must rely on the causal mask and content (NoPE dims).
4. **ABF (arm B, theta 1M) moves the critical dimension the wrong way for a 4k-trained model.**
   - At theta 1M only pairs 0-7 complete a period within 4k.
   - The checkpoint must re-learn the geometry of 8 pairs instead of 4.
   - ABF works when the extension trains at the target length (Qwen, GLM, SmolLM3), so it is
     fine for us too, but it is the largest perturbation of the three RoPE arms.
5. **The "base bounds context length" result [32] does not apply directly.**
   - Men et al. fit a lower bound on theta of 0.0424 L^1.628 for full-dim RoPE. That gives
     about 1e6 at 32k, 9e6 at 128k, 3e7 at 256k and 2.5e8 at 1M. Below it, models keep low
     perplexity but lose retrieval.
   - The bound is derived from RoPE's long-term decay in q.k similarity over *all* dims.
   - With 96 NoPE dims, content similarity has no positional decay at all, so the bound should
     be far looser. This is the main theoretical reason partial-RoPE and MLA models (DeepSeek:
     64 RoPE dims plus 128 NoPE dims) get away with YaRN on a small base.
6. **The YaRN temperature.**
   - sqrt(1/t) = 0.1 ln s + 1 was fitted on full-RoPE LLaMA, where interpolation flattens every
     dim [2].
   - DeepSeek-V3 applies (0.1 ln 40 + 1)^2 = 1.87 to the whole softmax under MLA [7], which is
     the precedent the plan cites.
   - For us, interpolation touches 8 to 20 of 128 dims (8 fully, about 12 more partially). The
     entropy rise is driven mainly by the number of keys (log T), not by interpolation, so a
     **length-dependent** scale is the principled fix:
     - log-n / SSMax scaling [26];
     - Llama 4 temperature tuning: q x (1 + 0.1 ln(floor((pos + 1) / 8192) + 1)) [17].
   - A constant x2.0 applied from step 0 of stage 2 also changes 4k behaviour instantly. QK-norm
     gains can absorb it, but they have to re-learn.

### 2.2 YaRN vs ABF vs NoPE: what the evidence says for hybrids

- **NoPE on global layers, RoPE on local layers, is the dominant 2025-2026 hybrid design:**
  - HySparse2 [1] (our direct ancestor) uses NoPE on full and sparse layers and needs no RoPE
    change to reach 256k.
  - Kimi Linear [12] uses NoPE MLA.
  - Llama 4 [17] uses NoPE on 1 in 4 layers.
  - Command A / RNoPE-SWA [27] found NoPE global plus RoPE SWA beats the alternatives at long
    context.
  - SWAN-GPT [33] interleaves NoPE and SWA-RoPE and generalises in length without extension
    training (memory).
- **Pure NoPE is unstable to pretrain, but DroPE [24] shows RoPE can be dropped after
  pretraining** with a short recalibration (<1% of the pretraining budget). In their results this
  beats RoPE scaling on RULER and LongBench. The Olmo Hybrid paper also reports DroPE beating
  YaRN at the longest lengths (secondary) [14b].
- **Our model is the ideal DroPE candidate:**
  - 12 SWA layers (S) carry position into the encoder output, which is what G reads.
  - Only 8 dims per F/G/P head are low-frequency RoPE.
  - Our own ablation measured NoPE globals at only +0.0015-0.004 bpb at short context
    (`docs/hybrid_arch_search.md`, combo vs combo_rope).
- **Gated attention matters here.** Qiu et al. [34] show that sigmoid output gating removes the
  attention sink and improves length extrapolation. That makes NoPE globals and long contexts
  safer for us than for ungated models (memory).
- **Where YaRN still wins:** when the RoPE dims carry important long-range ordering, for example
  "which of two identical keys is later" (MRCR-style multi-round tasks).
  - Arm (A) keeps that signal to 256k.
  - Arm (D) relies on causal-mask counting, which degrades with length.

**Verdict on question 2:**
- The hybrid local/global structure *does* change the answer. The local RoPE never needs
  scaling: S layers never see distances over 128 (the plan has this right).
- The global layers should be compared as:
  - (A) YaRN s = 64;
  - (C) theta 10k unscaled;
  - (D) NoPE / DroPE.

  ABF (B) is the least natural fit for a 4k-trained partial-RoPE model.
- Prior: (D) or (C) >= (A) at 256k, and only (C)/(D) reach 1M without a frequency change.

---

## 3. Sparse / top-k selection at long context

| Method | Granularity | Budget | Selection signal | How it is trained at long context |
|---|---|---|---|---|
| **HySparse** [3] | 64-token blocks | 16 blocks = 1,024 + SWA 128 | Exact scores of the preceding full-attention layer (group-max under GQA) | No indexer; trained natively from scratch |
| **HySparse2** [1] | tokens | **1,024** + forced window 128 | Exact full-layer scores (oracle) | Native end-to-end, no auxiliary loss; 32k pretraining, 256k extension with k unchanged |
| **DSA (V3.2)** [6] | tokens | **2,048** at 128k | Lightning indexer (FP8, few heads, ReLU) | Indexer-only warm-up with KL to dense attention (2.1B tokens), then all parameters with sparse attention (about 944B tokens); indexer input detached, KL-only loss |
| **DeepSeek-V4 CSA** [5] | compressed entries (4 tokens each) | 512 (Flash) / 1,024 (Pro) entries, i.e. about 2k / 4k tokens, + window 128 | Lightning indexer (FP4) | Dense for the first 1T tokens; sparse from the 64k stage after a short indexer warm-up |
| **NSA** [29] (memory) | compression block 32 / stride 16; selection blocks of 64 | 16 blocks (about 1k) + window 512 + compressed branch | Compressed-branch scores | End-to-end (gated sum of 3 branches); 8k pretraining, YaRN to 32k, perfect 64k NIAH |
| **MoBA** [35] (secondary) | blocks (512 at about 32k; 4,096 at 1M) | top-3 at 32k; top-12 at 1M (about 95% sparse) | Mean-pooled keys, no parameters | Continued from full attention; 128k -> 1M with MoBA; last few layers kept full for SFT |
| **Quest** [36] (memory) | 16-token pages | 1k-4k tokens nearly lossless at 32k-128k | Per-page min/max key bound | Training-free (inference only) |
| **InfLLM-v2** [30] | 64-token blocks | 64 blocks (4k) + window 2,048 + 1 initial block | Compressed keys from the dense KV, no parameters | Dense below 8k, switching to sparse for long inputs; short-to-long adaptation |

**Budget vs length.** Every trained method uses a budget roughly *constant* in T, about 1k-4k
tokens, not proportional to it. The budget grows mildly with model and head count:
- V4 Flash 512 entries, Pro 1,024.
- DSA 2,048 at 128 heads (MQA-mode MLA).

Our P layers: k = 256 plus window 128, one selection shared by 14 query heads (head-mean
probability, `select_tokens` in `ohara/models/hybrid/model.py`). That is **4x below HySparse2 and
8x below DSA**.

The mitigating factor is that our decoder also has 3 dense G layers and the encoder 2 F layers.
Exact recall therefore never depends on P alone, as it also does not in HySparse2.

**Training implications for us:**
- Our selection is oracle-from-G (HySparse2-style). It needs **no indexer warm-up**, which is the
  main advantage over DSA/NSA.
- But selection is a non-differentiable top-k over head-mean softmax probabilities:
  - At long T these probabilities become diffuse, and head-mean ranking is dominated by the
    sharpest heads.
  - Any temperature change (YaRN or log-scale) changes *which* tokens are selected, not only
    G's own output.
  - Selection should be computed after the same temperature the G attention uses. The plan does
    this.
- Changing k at inference is free, but P layers trained at k = 256 see a different softmax
  support at k = 1,024. Train at the deployment k.
- With document masking, the selection must also be restricted to the current document.

---

## 4. Data findings

- **Domains.**
  - ProLong [9]: code repositories (files concatenated per repo) and books are the best long
    sources, best as a 1:1 mix; plain long web is weaker.
  - GLM-4.5 [22]: 500B tokens of repo-level code (files, issues, PRs, commits).
  - DeepSeek-V4 [5] emphasises papers and technical reports.
  - Counterpoint, SmolLM3 [16]: on top of a decay mix that already contained long documents,
    extra upsampling of books, repos and long web did *not* move RULER/HELMET. Natural long
    documents from a good mix may be enough.
- **Long fraction.**
  - ProLong: short-task performance falls monotonically as the long share rises. Long-task
    performance peaks around 60% long and *falls* at 100%, and perplexity keeps improving
    regardless (it is a misleading metric).
  - Qwen2.5-1M and MiniMax: 70-75% at the current maximum length with 25-30% short.
  - Phi-4 (memory): 30% new long data plus 70% replay.
- **Length upsampling vs natural distribution.**
  - Fu et al. [37] (memory): upsample long documents *within each domain*, keeping the domain
    mix, rather than just adding books. About 5B tokens sufficed for 128k retrieval on 7B models.
  - UltraLong [20]: downsample docs <4k, upsample docs >8k.
  - Both favour per-domain length reweighting over domain shift.
- **Synthetic data.** It helps retrieval and aggregation:
  - Qwen2.5-1M: keyword and position retrieval, paragraph reordering, FIM.
  - OLMo 3: CWE 7.4B and REX 1.5B tokens.
  - Nemotron Nano 2: long-document QA.

  It is a minority share (about 5-10%) in every case.
- **Short replay.** Every recipe keeps 25-40% short, high-quality data. LongRoPE2 additionally
  trains short sequences with the *original* RoPE ("mixed context window"), which keeps more
  than 98.5% of short accuracy.
- **Document masking.** ProLong reports gains on both short and long tasks. SmolLM3 reports
  faster, more stable training. Llama 3.1 and OLMo 3 use it.

  Note: our stage 1 attended across documents (EOS-separated, no masking), and the n-gram hashes
  ran across documents because of the 50256 `eos_token_id` bug (OHARA.md section 8.7).
- **Our sources.** Stack-Edu is file-level and cannot give repo-level long sequences. Books are
  only 2% of stage 1. Open long candidates:
  - `allenai/dolma3_longmino_mix-100B-1125` and the `dolma3_pool` 8k+/32k+ pools (about
    640B / 380B tokens, secondary) [15];
  - repository-grouped Stack v2 or Stack-Edu files, concatenated in dependency order;
  - full olmOCR PDFs and arXiv;
  - PG-19 and other public-domain books.

  All of these must pass the same decontamination list.

---

## 5. Evaluation for a small base model

**Meaningful without instruction tuning:**

1. **RULER** [38], completion format:
   - Use NIAH single/multi-key/multi-value, variable tracking, CWE/FWE, and QA, at 4k-256k.
   - It is the de facto comparison number for base models (SmolLM3 table [16]).
   - NIAH alone saturates and over-predicts real ability [9].
2. **HELMET** [39], base-model mode with in-context demos:
   - Use recall, RAG (NQ/TriviaQA/HotpotQA/PopQA), re-ranking, ICL (many-shot classification)
     at 8k-128k.
   - ProLong found it the most stable discriminator. It correlates better with downstream use
     than perplexity.
3. **Position-bucketed loss on held-out long books and repos.**
   - Useful as a smoke test. Plain perplexity is known to mislead [9].
   - Prefer LongPPL-style key-token perplexity [40] (memory) or loss restricted to tokens whose
     prediction depends on more than 4k of context.
4. **BABILong** [41] (memory): reasoning over facts in long distractor text, base-friendly with
   few-shot.
5. **LongBench v2** [42]: multiple choice, 8k-2M words.
   - Base models of our size sit near chance (25%); even DeepSeek-V4 base scores 44.7-51.5 [5].
   - Report it, do not gate on it.
6. **MRCR** (2/4/8 needles) and NoLiMa [43]: harder retrieval without lexical overlap, where
   HySparse2 shows large gaps between designs [1]. Use these after SFT.

**Reference points for comparable base models** (RULER, base, from [16] unless noted):

| Model (active params) | 32k | 64k | 128k | Notes |
|---|---|---|---|---|
| SmolLM3-3B (3B) | 76.4 | 67.9 | 61.0 | trained to 64k, YaRN x2 |
| Llama-3.2-3B (3B) | 77.6 | 72.9 | 71.3 | 128k native |
| Qwen2.5-3B (3B) | 75.9 | 64.9 | 62.2 | YaRN beyond 32k |
| Qwen3-1.7B-Base (1.7B) | 70.6 | 57.2 | 43.0 | trained to 32k |
| Qwen3-4B-Base (4B) | 84.0 | 60.3 | 47.2 | trained to 32k |
| HySparse2 80B-A3B [1] | 90.8 (pretrained) | | 256k RULER-v2 58.5 (post-trained) | closest architecture |
| Kimi Linear 48B-A3B [12] | | | 84.3 | 1.4T-token run |

**Realistic targets for Ohara at about 1.25B active:**
- RULER about 75 at 32k, 60-65 at 128k, 50+ at 256k.
- NIAH single-key at least 95% at every trained length.
- No more than 1 point loss on the short suite, measured on **full datasets**. Our in-training
  1,000-example subsets have about ±1.5 points of noise, larger than the plan's 1-point gate.

---

## 6. Pitfalls seen in practice, and our exposure

| Pitfall | Evidence | Our exposure and mitigation |
|---|---|---|
| Short-task regression | ProLong: monotone in long share [9]; LongRoPE2 needs mixed windows [25] | High: the extension is 23% of pretraining tokens on a model whose decay produced most of its benchmark gains. Mitigate with 40-50% short replay from the decay mix, low LR, a final re-decay, and averaging the last checkpoints (OLMo 3 soup [14]). Measure on full eval sets |
| Losing the decay gains | WSD literature (memory): re-warming a fully decayed model partially undoes the anneal | We decayed to LR 0. Re-warm to a small LR (0.02-0.05x) and re-decay at the end of the last stage. A/B against starting from `pre_decay` with long data inside a short decay |
| Lost-in-the-middle | Liu et al. [44] | Measure RULER and NIAH by depth. Synthetic position-based retrieval data (Qwen2.5-1M) targets it |
| Attention entropy and dilution at large T | log-n / SSMax [26]; Llama 4 temperature [17]; YaRN temperature [2] | G/F softmax over 256k keys. Use a position-dependent query scale and monitor attention entropy per layer by position bucket |
| Attention sinks | StreamingLLM [45]; gated attention removes them [34] | Low: sigmoid output gating is already in place. DeepSeek-V4 adds a learnable sink logit [5]; not needed with gating |
| Logit growth | Kimi K2 MuonClip [11]; DeepSeek-V4 uses QK RMSNorm instead [5] | Low: QK-norm. A x2 temperature doubles logits at once, so watch max-logit telemetry |
| Shallow-perplexity trap (low perplexity, no retrieval) | Base-bound paper [32]; ProLong [9] | Gate on RULER/HELMET, not perplexity |
| Selection collapse or dilution at long T | Budget evidence in section 3 | k = 256 shared by 14 heads; sweep k at inference first |
| MoE load balance at long context | Global-batch balancing argument (Qwen) [46] (memory); DeepSeek-V4 MoE outliers cause loss spikes [5] | One 256k sequence fills a CP group with a single document, so routing per micro-batch is domain-skewed. Keep quantile balancing **global-batch**, never per-sequence; expect EP all-to-all imbalance (time, not quality). Log per-position-bucket expert-load entropy. Note that recompute double-counts expert stats (plan section 7) |
| Muon / optimizer issues | Moonlight: switching optimizer family between pretraining and fine-tuning hurts (memory) [47] | Stay on Muon for stage 2. Its update RMS is shape-set, so the LR multiplier transfers |
| Document boundary mismatch | | Stage 1 attended and hashed across documents. Turning on document masking is a distribution shift; validate it on the 32k A/B. Fixing `eos_token_id` to 151643 at the same time changes only boundary hashes and is cheap to include |
| FP32 RoPE angle error | the plan's float64 angles | Already handled in `rope.py` |
| Export mismatch | HF folds YaRN `attention_factor` into cos/sin, so only the rotary dims would be scaled | Plan handles it (`to_hf` with `attention_factor = 1` and a whole-query scale); keep it |

---

## 7. Review of the `research`-branch stage-2 plan

**Agree:**
- CP design: all-gather of the MQA KV, zigzag balancing, halo for S layers.
- Memory policy: selective recompute plus offload.
- No scaling ever on S layers.
- Query-side temperature, if any, for an HF export.
- float64 angles.
- Starting from the decayed checkpoint, with `pre_decay` as a fallback.
- Short replay from the decay mix.
- Gates built on NIAH and RULER.

**Disagree or amend:**

1. **Positional A/B (plan section 6).**
   - Relabel arm C: it is "theta 10k unscaled RoPE", not HySparse2's NoPE.
   - Add arm **D, NoPE on F/G/P (DroPE)**.
   - Evaluate all arms at 4x extrapolation (32k-trained, eval at 128k), not only 2x. Arms differ
     most there, and it predicts 1M behaviour.
   - Drop B (ABF) unless A, C and D all fail.
2. **YaRN temperature.** Make the default the position-dependent log scale (= 1 below 4k), not
   the constant x2.005. Keep the constant as an arm.
3. **YaRN factor.** s = 64 caps the model at 256k, the end of the plan. If 1M is a real goal,
   choose now between s = 256 under arm A, or arm C/D, which have no ceiling.
4. **k.** Add a top-k decision; the plan keeps 256 implicitly. Inference sweep {256, 512, 1,024,
   2,048} on the 32k checkpoint, then train the 256k stage at the chosen k (expected 1,024).
5. **LR.** Center at 0.03-0.05x, not 0.1x. Sweep {0.02, 0.05, 0.1}. 0.3x is far outside every
   published recipe.
6. **Staging.** Throughput is flat in T, so a separate 128k stage buys little. Use 32k, then
   256k with a length-mixed batch, as ProLong and UltraLong suggest. Gate 128k inside the 256k
   stage.
7. **Long-data share.** 60-70% plus 30-40% short replay is fine. Add 5-10% synthetic
   retrieval/aggregation tasks. Note that repo-level code does not exist yet in our data.
8. **Gates.** The 1-point short gate is below the in-training eval noise; use full datasets. The
   position-loss gate ("last quarter <= first quarter's second half") is weak; replace it with
   key-token or >4k-dependent loss.

---

## 8. Recommended recipe for Ohara-D28-A1B

**Start:** the decayed stage-1 checkpoint. Keep `pre_decay` for ablation 7 below.

**Positional:**
- S layers: RoPE theta 10k, unchanged.
- F/G/P layers: decided by ablation 1. Prior ranking: D (NoPE, DroPE recalibration) ≈ C
  (theta 10k unscaled) > A (YaRN s = 64).
- If A wins, use s = 64 for 256k and plan s = 256 for 1M.
- Query temperature on F/G (and P) after QK-norm and RoPE:
  `q *= 1 + 0.1 * ln(max(1, (pos + 1) / 4096))`.
  This is 1 at or below 4k and 1.42 at 256k. Apply the same scale before selection.

**Selection:** k = 1,024 (subject to ablation 3) plus a forced window of 128, restricted to the
current document.

**Stages:**

| Stage | T | Tokens | CP | Data | LR |
|---|---|---|---|---|---|
| 2a | 32k | about 25B | 1 | 55% long (8k-32k docs, length-upsampled per domain), 5-10% synthetic retrieval, about 40% short decay-mix replay | re-warm 100 steps to 0.03-0.05x stage-1 peak (Muon and AdamW groups alike), constant |
| 2b | 256k | about 35B | 2-4 | 60% long (>=32k; 30-40% of those >=128k: books, repo-level code, PDFs/arXiv, Longmino), 5-10% synthetic, about 30-35% short replay packed into 256k sequences with document masking | constant, then 1-sqrt decay to 0 over the last 25%; average the last 3 checkpoints |
| 2c (optional) | 1M | 2-5B | 8 + offload | long documents >=256k, 50% short/medium | constant low LR (UltraLong / Nemotron-style touch-up), or skip and extrapolate 256k -> 1M at inference under C/D |

**Masking:** intra-document masking in F/G/P attention and selection. S layers are masked too for
consistency. Set `eos_token_id` = 151643.

**Fixed settings:** batch about 10.5M tokens, grad clip 0.5, weight decay unchanged, quantile
balancing on the global batch.

**Gates:**
- NIAH at least 95% up to T.
- RULER at T within 5 points of the previous T.
- HELMET recall/RAG at 32k and 128k.
- Short suite on full datasets: within 1 point and within 1% bpb.

**Telemetry:**
- Attention entropy per layer by position bucket.
- Max logits.
- Selection overlap with the dense top-k.
- Expert-load entropy by position bucket.

---

## 9. Cheapest decisive ablations, in order

1. **Zero-training positional probe (free, about 1 GPU-hour).** Evaluate the stage-1 checkpoint at
   8k/16k/32k under: as-is, YaRN s = 8/64, NoPE on F/G/P, and theta 10k unscaled. Measure
   position-bucket loss plus NIAH. This shows how far each arm starts from working and rules out
   anything catastrophic.
2. **Positional arms A / C / D at 32k.** 2-3B tokens each, from the same checkpoint and data,
   about 20-30 min each on 40 GPUs (plan's estimate for 3B). Evaluate:
   - RULER at 32k and **128k** (4x extrapolation);
   - NIAH at 256k;
   - short-suite bpb.

   This decides the 1M strategy as well.
3. **Top-k inference sweep** {256, 512, 1,024, 2,048} on the best 32k checkpoint at 32k/128k on
   RULER multi-key and MRCR-style tasks (free). Then one training pair, k = 256 vs 1,024, for 2B
   tokens at 128k only if the sweep shows a gap above 2 points.
4. **Temperature:** none / constant x2.0 / log-position, on the winning arm. Test at inference
   first; train two arms for 1B tokens only if inference shows a gap.
5. **LR multiplier** {0.02, 0.05, 0.1} for 1B tokens at 32k. Pick the lowest short-eval
   regression at equal RULER@32k.
6. **Document masking** on/off for 2B tokens at 32k: RULER plus short suite.
7. **Decayed vs pre-decay start**: 3B tokens at 32k; compare the short suite and RULER after a
   matched re-decay.
8. **Long share** 40% vs 60%, plus synthetic 0% vs 10%, at 32k for 2B tokens each. Run this only
   if time remains; the literature already brackets it.

Ablations 1-6 total under about 20B tokens (fewer if 1, 3 and 4 settle the question at
inference), which is about 5-6 hours of the 40 GPUs.

---

## References

1. HySparse2: Hybrid Sparse Attention with Two-Level KV Sharing (Xiaomi, 2026). https://arxiv.org/abs/2609.26368 ; https://arxiv.org/html/2609.26368
2. Peng et al., YaRN: Efficient Context Window Extension of LLMs (2023). https://arxiv.org/abs/2309.00071
3. HySparse: Hybrid Sparse Attention with Oracle Token Selection and KV Cache Sharing (Xiaomi, 2026). https://arxiv.org/abs/2602.03560 ; https://mimo.xiaomi.com/paper/hysparse
5. DeepSeek-V4: Towards Highly Efficient Million-Token Context Intelligence (2026). https://arxiv.org/abs/2606.19348 ; architecture notes: https://sebastianraschka.com/llm-architecture-gallery/csa-hca/
6. DeepSeek-V3.2 (DSA) (2025). https://arxiv.org/abs/2512.02556
7. DeepSeek-V3 Technical Report (2024). https://arxiv.org/abs/2412.19437
8. Qwen2.5-1M Technical Report (2025). https://arxiv.org/abs/2501.15383
9. Gao et al., How to Train Long-Context Language Models (Effectively) / ProLong (2024). https://arxiv.org/abs/2410.02660
10. Qwen3 Technical Report (2025). https://arxiv.org/abs/2505.09388
11. Kimi K2: Open Agentic Intelligence (2025). https://arxiv.org/abs/2507.20534 ; summary: https://aakashkumarnain.github.io/posts/paper_summaries/kimi_k2.html
12. Kimi Linear: An Expressive, Efficient Attention Architecture (2025). https://github.com/MoonshotAI/Kimi-Linear ; https://www.emergentmind.com/topics/kimi-linear
14. OLMo 3 Technical Report (2025). https://arxiv.org/abs/2512.13961 ; summaries: https://xinli95.github.io/AI-101/main/evaluation/olmo3/olmo3_longcontext.html
14b. Olmo Hybrid: From Theory to Practice and Back (2026). https://arxiv.org/abs/2604.03444
15. Dolma 3 Longmino mix. https://huggingface.co/datasets/allenai/dolma3_longmino_mix-100B-1125 ; https://huggingface.co/collections/allenai/olmo-3-pre-training
16. SmolLM3 blog and base model card (2025). https://huggingface.co/blog/smollm3 ; https://huggingface.co/HuggingFaceTB/SmolLM3-3B-Base
17. Llama 4 release notes (iRoPE, temperature tuning). https://huggingface.co/blog/llama4-release ; https://docs.vllm.ai/en/v0.10.2/api/vllm/model_executor/models/llama4.html
18. MiniMax-01: Scaling Foundation Models with Lightning Attention (2025). https://arxiv.org/abs/2501.08313
19. Llama 3 Herd of Models (2024). https://arxiv.org/abs/2407.21783
20. Xu et al., From 128K to 4M: Efficient Training of Ultra-Long Context LLMs (UltraLong, 2025). https://arxiv.org/abs/2504.06214 ; https://research.nvidia.com/labs/adlr/ultralong
21. Gemma 3 Technical Report (2025). https://arxiv.org/abs/2503.19786
22. GLM-4.5 (2025). https://arxiv.org/abs/2508.06471 ; 22b. GLM-5 (2026). https://arxiv.org/abs/2602.15763
23. Phi-3 Technical Report (2024). https://arxiv.org/abs/2404.14219 ; 23b. Phi-4 Technical Report (2024). https://arxiv.org/abs/2412.08905
24. Gelberg et al., Extending the Context of Pretrained LLMs by Dropping Their Positional Embeddings (DroPE, 2025/ICLR 2026). https://arxiv.org/abs/2512.12167 ; https://sakana.ai/drope/
25. LongRoPE2: Near-Lossless LLM Context Window Scaling (2025). https://arxiv.org/abs/2502.20082
26. Nakanishi, Scalable-Softmax Is Superior for Attention (SSMax, 2025). https://arxiv.org/abs/2501.19399
27. Yang et al. (Cohere), Rope to Nope and Back Again: A New Hybrid Attention Strategy (2025). https://arxiv.org/abs/2501.18795
28. NVIDIA Nemotron Nano 2 (2025). https://arxiv.org/abs/2508.14444
29. Yuan et al., Native Sparse Attention (NSA, 2025). https://arxiv.org/abs/2502.11089
30. InfLLM-V2: Dense-Sparse Switchable Attention (2025, ICLR 2026). https://arxiv.org/abs/2509.24663 ; https://huggingface.co/openbmb/InfLLM-V2-Long-Sparse-Base
31. Liu et al., Scaling Laws of RoPE-based Extrapolation (2023). https://arxiv.org/abs/2310.05209
32. Men et al., Base of RoPE Bounds Context Length (2024). https://arxiv.org/abs/2405.14591
33. SWAN-GPT: An Efficient and Scalable Approach for Long-Context Language Modeling (NVIDIA, 2025). https://arxiv.org/abs/2504.08719
34. Qiu et al., Gated Attention for LLMs: Non-linearity, Sparsity, and Attention-Sink-Free (2025). https://arxiv.org/abs/2505.06708
35. Lu et al., MoBA: Mixture of Block Attention for Long-Context LLMs (2025). https://arxiv.org/abs/2502.13189 ; https://github.com/MoonshotAI/MoBA
36. Tang et al., Quest: Query-Aware Sparsity for Efficient Long-Context LLM Inference (2024). https://arxiv.org/abs/2406.10774
37. Fu et al., Data Engineering for Scaling Language Models to 128K Context (2024). https://arxiv.org/abs/2402.10171
38. Hsieh et al., RULER (2024). https://arxiv.org/abs/2404.06654
39. Yen et al., HELMET (2024). https://arxiv.org/abs/2410.02694
40. Fang et al., What is Wrong with Perplexity for Long-context Language Modeling? (LongPPL, 2024). https://arxiv.org/abs/2410.23771
41. Kuratov et al., BABILong (2024). https://arxiv.org/abs/2406.10149
42. Bai et al., LongBench v2 (2024). https://arxiv.org/abs/2412.15204
43. Modarressi et al., NoLiMa (2025). https://arxiv.org/abs/2502.05167
44. Liu et al., Lost in the Middle (2023). https://arxiv.org/abs/2307.03172
45. Xiao et al., Efficient Streaming Language Models with Attention Sinks (2023). https://arxiv.org/abs/2309.17453
46. Qiu et al., Demons in the Detail: On Implementing Load Balancing Loss for Training Specialized MoE Models (2025). https://arxiv.org/abs/2501.11873
47. Liu et al., Muon is Scalable for LLM Training (Moonlight, 2025). https://arxiv.org/abs/2502.16982
48. Randomized YaRN Improves Length Generalization for Long-Context Reasoning (2026). https://arxiv.org/abs/2606.23687 (method only; trains with YaRN positions sampled from a larger range on short data; reports gains at 16k-128k on BABILong, MRCR and LongBench v2)
