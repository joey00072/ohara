# Scaling study v2: method

This study sets the hyperparameters of the stage-1 re-run from measured laws for our architecture,
not from habit. The architecture is `kda_final_relsfg`: KDA + F encoder with short convolutions, G/P
decoder, NoPE with relative logits, mHC with 4 branches, two n-gram modules, and a fine-grained MoE
with a shared expert. The study answers four questions:

1. **LR (and batch) law.** The Muon peak LR and the global batch as functions of width, tokens and
   batch.
2. **Compute-optimal allocation.** N\*(C), D\*(C) and L\*(C) for this architecture on the
   Qwen3-tokenized stage-1 mix. From these, the shape and token count of a ~1e21–3e21 FLOP run, and
   the loss cost of training past the optimum.
3. **Expert count.** How many routed experts (sparsity E/k, granularity, shared-expert size) at a
   fixed active compute.
4. **Wall-clock cost.** What each answer costs in GB300-hours, so that efficiency is judged in
   time, not only in FLOPs.

The run matrix is in `docs/scaling/plan.md`. The analysis code is `scripts/scaling_v2/` (inputs:
`docs/scaling/fit_inputs.md`). Citation status: **[v]** = checked against the paper or abstract this
week. **[m]** = from memory, well known, not re-checked. **[?]** = a secondary source only, or a
detail that is uncertain. Verify **[?]** items before quoting them.

## 1. Definitions and compute accounting

**N = active non-embedding parameters.** N is every matmul weight a token touches: attention
projections, routed experts × k/E, the shared expert, the router, mHC mixers, n-gram projections and
readouts. N excludes the token embedding, the LM head, and the n-gram lookup tables
(`HybridCED.num_scaling_params()["active_transformer_matrices"]`).

- Kaplan et al. (2020) **[m]** showed that excluding embeddings gives clean power laws.
- Porian et al. (2024) **[v]** traced part of the Kaplan vs Chinchilla disagreement to counting
  the last-layer (LM head) compute. With a 151,936-token vocabulary the head dominates small models.
  At width 768 the head is 0.23 GFLOP/token forward against 0.15 for the rest of the model, so
  including it would make small models look expensive and push N\* down.
- Total parameters (all experts), the n-gram tables, and memory are tracked separately. They are
  constraints, not the scaling variable. The n-gram tables are 1.56M rows × width × 2 modules
  (2.4B params at width 768, 8B at 2560). They grow with width but are excluded from N, so their
  benefit is absorbed into the fitted A and α. That is fine as long as the production model keeps
  the same table rule.

**D = training tokens** of a model: trunk tokens up to its branch start plus the decay tokens.

**C = 3 · F(N) · D**, where F is the forward non-embedding FLOPs per token. F is
`flop_counts()["forward_nonembed"]`: 2 × the active matmul params, plus attention QKᵀ/PV at the
4096 context, plus the P layers' selection rescoring. This is the same convention as DeepSeek LLM's
M = 72·n_layer·d² + 12·n_layer·d·l_seq **[v]** (full context per token, no causal halving, no
vocabulary) and as Marin's `C = 3 · flops_per_token(no lm_head) · tokens`
(`ref/marin/.../heuristic.py`). Selection rescoring is forward-only, but counting it × 3 overstates
C by under 1%.

**C is not 6ND for this model.** At 4k context, attention is 34% of forward FLOPs at width 512 and
7% at width 2560, so C/(N·D) runs from 9.1 down to 6.5. Treating C as 6ND would undercount
small-model compute by up to 1.5×, and N\*(C) would be biased toward small models (the "flawed
quick study" error). The fit code uses the measured F(N): ln F is fitted as a quadratic in ln N over
the ladder shapes.

**Loss metric: validation bits per byte** on one fixed held-out set of the stage-1 mix, with Qwen3
token byte lengths. bpb is tokenizer-independent. Each run also reports per-source bpb, so that a
law driven by one source (for example code) is visible. Absolute bpb does not transfer from the W7
FineWeb-Edu/GPT-Neo study. Exponents and the shape of the LR law are expected to transfer
approximately.

**Wall-clock compute** (GPU-hours) is reported separately and includes the LM head, n-gram lookups,
communication, and kernel efficiency. Compute-optimal is defined in FLOPs. Time-optimal is that
answer multiplied by measured throughput (§8).

## 2. Taken from literature vs measured here

| quantity | source | why |
|---|---|---|
| Functional forms: power laws in N, D; isoflop parabolas; WSD branching | Kaplan 2020 [m], Hoffmann 2022 [m], Hägele 2024 [v] | standard and validated across many settings |
| LR depends on width and tokens; batch matters mainly through D | DeepSeek LLM 2024 [v], Step Law 2025 [v, coefficients ?], Zhang et al. 2024 [v], Marin heuristic (local) | shapes the sweep. **Exponents are measured** |
| Prior LR law: lr\* = 9.4e-3 (w/768)^-0.35 (D/1e9)^-0.16 (Moonlight units, 0.5M batch) | our W7 (`git show research:docs/pretrain/hparams.md`) | centers the grid. Re-measured, because the arch, data and tokenizer changed |
| Muon (Moonlight RMS-matched update 0.2·√max(A,B), WD 0.1) | Liu et al. 2025 [m] (Moonlight), W7 | fixed. Not re-tuned |
| AdamW group LRs (embedding/n-gram 0.3, unembedding 0.008, adam_matrix 0.004 × √(768/w)), clip 0.5, warmup, 20% 1-sqrt decay | W7 | fixed. One optional check at two widths (plan.md) |
| Aspect ratio (layers vs width) matters weakly near the optimum | Kaplan 2020 [m]; Marin layer formula (local) | fixed by a rule. Not swept |
| Expert-count trends: more experts at fixed active compute helps, with diminishing returns; optimal granularity > 1 and grows with compute | Clark 2022 [m], Krajewski 2024 [v], Ludziejewski 2025 [v], Abnar 2025 [v], Tian 2025 [v], Kimi K2 [?] | designs the sweep and sets priors. **Our E is measured** |
| Seed noise ±0.003–0.004 bpb, rerun ±0.001; LR curvature 0.008 bpb/(ln lr)² | W7 | sizes the grids. **Re-measured** |
| L(N, D) exponents, N\*(C), D\*(C), L\*(C), lr\*(w, D[, B]), B_noise(D), loss vs E/k | this study | the deliverables |

## 3. Hyperparameters at every scale (Porian's lesson)

Porian et al. **[v]** show that a scale-dependent optimizer setting (LR, warmup, AdamW β2 at small
batch) that is held fixed biases the fitted compute-optimal exponent. If small models get a
relatively better LR than large ones, N\* comes out too small. So every (N, D) point the law uses
must be at its own optimal LR:

- **LR.** Every ladder width runs three trunks at lr\*(w, D_mid) × {2^-1/2, 1, 2^1/2}, centred by
  the stage-A law. All curves are fitted jointly by the **pooled LR law** (§6). The loss at the
  optimal LR for each (width, D) is the pooled fit's per-curve offset whenever the law's lr\* falls
  inside that curve's sampled LRs. Otherwise it falls back to a bracketed per-curve vertex, else to
  the best LR tried.
- **Size of the LR error.** Within one trunk, lr\* drifts as D^-0.16 across the branches. Over the
  widest ladder span (96×), lr\* moves 2.1×, which the ×2 bracket just covers. The worst-case miss
  of ×1.3 beyond an edge costs k·ln²1.3 ≈ 0.0006 bpb at k = 0.008, which is below the seed noise.
- **Batch.** One batch per trunk: 0.5M tokens for widths ≤ 1536, 1M above. This keeps ≥ 1000
  optimizer steps at each width's first branch. The W7 batch study found B_noise ≈ 2–7M at
  0.5–2B tokens, growing as D^0.5–0.8, so a fixed batch is mildly inefficient at the shortest
  branches. The stage-A batch study measures B_noise(D) on this architecture and tells us (a) whether
  ln B must enter the LR law (W7: lr\* barely moved, at most √2 from 0.5M to 8M) and (b) how much the
  short-branch points are biased. If the bias exceeds 2σ, refit with effective tokens
  D_eff = D / (1 + B/B_noise(D)) (McCandlish et al. 2018 **[m]**). That correction is a planned
  extension, not implemented yet.
- **Not swept.** Warmup (fixed steps, ≤ 5% of the shortest branch), WD, clip, AdamW group LRs and
  Muon momentum stay at the W7 values. They were flat within noise at d8–d16. The AdamW groups have
  no β2 sweep. Porian's β2 effect is strongest at small batch and in AdamW-only training. Our matrix
  weights use Muon and our batch is ≥ 0.5M, so we accept that risk and flag it.

## 4. One trunk, many models (WSD branches)

Hägele et al. (2024) **[v]** show that a constant LR followed by a short cooldown scales like cosine,
and that cooldowns branched from one constant-LR run give many training lengths for the price of one
(`scripts/ladder/ladder.py`). W7 confirmed this at d8–d16, and also that a 20% 1-sqrt decay is
within 0.002 of 30–40%.

- **Cost.** A trunk with branches at D_1 < … < D_m costs 0.8·D_m + 0.2·ΣD_i tokens. With a ×2 grid
  that is about 1.2·D_m, so 5–8 finished models cost little more than the longest one. Unique data
  is only D_m: each decay consumes the same stream the trunk continues on.
- **Resumable.** The trunk is constant-LR, so continuing a trunk past its last branch is exact.
  Stage-A trunks are extended into stage B instead of rerun.

Caveats (the analysis is designed around each one):

1. **One LR per trunk.** See §3: three trunks per width, pooled law.
2. **One batch per trunk.** See §3: the batch study bounds the bias.
3. **Correlated noise.** All branches of a trunk see the same data order, so their seed noise is
   shared. Branches of one trunk are not independent points. The bootstrap therefore draws one
   shared offset per size (σ_seed) plus independent per-point noise (σ_seed/3). Leave-one-size-out
   refits show how much each width drives the exponents.
4. **Relative decay length.** The 20% decay is relative, which matches production (20–25% of stage
   1). Absolute decay length grows with D, as it would in production.
5. **Warmup in fixed steps** is a larger fraction of short branches. Keep warmup ≤ 5% of the first
   branch's steps.
6. **Data order at long horizons.** The 24B-token branches read nearly the whole 25B sample. Every
   trunk must draw from the same shuffled stream (same data seed), so that "more tokens" never means
   "different data". No sample is repeated: Muennighoff et al. (2023) **[m]** find repetition up to
   ~4 epochs nearly harmless, but we avoid it.

## 5. Noise floor, seeds, bracketing

- **Noise.** W7: same-seed rerun ±0.001 bpb (nondeterminism); a different data order up to
  ±0.003–0.004 at d12/0.5B. Stage A re-measures it: 2 extra seeds of the centre LR at widths 768 and
  1280, across all branches. `fit.py` pools seed-to-seed variance over replicated cells and uses it
  as the bootstrap σ.
- **Common random numbers.** All LR points of a width, and all expert configurations of a width,
  share the same data seed. Their differences then carry only the ±0.001 rerun noise, not ±0.003.
  This is what makes a √2 LR grid resolvable: adjacent points near the optimum differ by only
  0.008·ln²√2 ≈ 0.001.
- **How many seeds.** One per trunk plus the noise trunks. The law's uncertainty is dominated by
  extrapolation and by the shared offset per size, not by per-point noise. Two extra seeds at two
  widths estimate σ to roughly ±35%. That is enough, because σ only scales the error bars.
- **LR bracketing rule.** A curve is usable only if its best LR is not at an edge and the fitted
  vertex lies inside the sampled range. Otherwise extend by one √2 step on the open side and rerun
  that point only. `fit.py` flags unbracketed curves (`**no: extend the grid**`).
- **Isoflop bracketing rule** (Hoffmann 2022 [m], Marin's isoflop analysis). Use a budget only if it
  has ≥ 3 sizes, the parabola in ln N is convex, and the vertex lies strictly inside the sampled N
  with the best point not at an edge. Prefer ≥ 4 sizes, with sizes on both sides ≥ 2σ worse than the
  minimum. Never extrapolate a size's loss beyond its branches: `interpolate_loss` returns None
  outside them.
- **Tokens-per-parameter coverage.** At each budget the sizes must span D/N from well below to
  well above the expected optimum. The expected optimum is ~10–40 tokens per active param (Chinchilla
  ~20 for dense [m]; Ludziejewski et al. find MoE optima at higher D/N [v]). The plan's coverage
  table shows D/N from 2 to 300 at 1e18–3e19, and 5–36 at 1e20.

## 6. Fits

All fits are in `scripts/scaling_v2/laws.py` (numpy only), and all are tested on synthetic data
generated from a known law (`tests/test_scaling_v2_fit.py`).

**LR vertex** (per curve). A quadratic in ln lr through the best point and up to two neighbours on
each side, with error bars from noise refits.

**Pooled LR law** (W7's method, generalised):

    bpb = off[curve] + k · (ln lr − ln lr*)²,   ln lr* = c + α ln(w/768) + β ln(D/1e9) [+ γ ln(B/0.5M)]

There is one offset per (config, width, batch, D) curve and one shared curvature k. Points more than
1.2 in ln lr from a curve's best point are dropped, because the loss is only quadratic near the
optimum. The batch term is included when two or more batches were swept. CIs come from noise
refits. This is the Step Law / DeepSeek idea (an LR law in N or width and D, or in C) with our own
parameterisation. We do not use a C-only law, because ladders vary N and D independently and C
conflates them.

**Approach 3 (parametric).**
L(N, D) = E + A (N/1e8)^-α + B (D/1e9)^-β, fitted to the loss envelope (best LR per width and D).

- Method: a grid over (α, β) with (E, A, B) solved by Huber-IRLS least squares (δ = 1e-3 bpb), then
  a Nelder-Mead polish.
- Hoffmann et al. used a Huber loss with L-BFGS from a grid of initialisations. Besiroglu et al.
  (2024) **[v]** showed their published fit (E 1.69, A 406.4, B 410.7, α 0.34, β 0.28) did not fit
  their own data and had implausibly narrow CIs. The refit gave E 1.82, A 482, B 2085, α 0.35,
  β 0.37, consistent with Approaches 1 and 2.
- What we take from that: always report bootstrap CIs, cross-check Approach 3 against Approach 2,
  and do not trust parameters that only one approach supports.
- Optimum: N\*(C) = argmin_N L(N, C/(3F(N))), computed on a grid with the measured F(N).
- Error bars: bootstrap with one shared offset per size plus per-point noise, plus leave-one-width-out
  refits.

**Approach 2 (isoflop frontier).**

- For each width, L(D) is interpolated along its branches with a local quadratic in ln D.
- At each budget C, every width with branches covering D = C/(3F) contributes one point.
- A parabola in ln N gives N\*(C) and L\*(C), and D\*(C) = C/(3F(N\*)).
- Power laws N\* = k C^a and D\* = k C^b are fitted over the bracketed budgets. Their CIs come from
  refitting on bootstrap vertices.
- L\*(C) = E + K (C/1e18)^-γ is fitted as a saturating law.
- This is Hägele's "isoflop from WSD branches" and matches Marin's isoflop analysis, except that we
  parameterise by N, not tokens.

**Cross-checks the report must pass before we use the numbers:**

- The Approach 2 and Approach 3 N\* exponents agree within their CIs.
- Leave-one-width-out exponents stay within the CI.
- The N\*(C) prediction for the largest budget, made from the smaller budgets only, lands inside
  its bracket.

**Batch.** McCandlish et al. **[m]**: D_B = D_min (1 + B/B_noise), fitted per target loss from the
batch study's LR envelopes, then B_noise(D) as a power law. Zhang et al. (2024) **[v]**: the critical
batch scales mainly with D, not N, so measuring at one width (1280) is acceptable.

**Extrapolation.** The target (1e21–3e21) is 1–1.5 decades past the largest bracketed budget (1e20,
if bracketed) and 1.5–2 past 3e19. Report the 16–84% and 2.5–97.5% bands of L\* and N\*, and the
loss cost of the chosen (N, D) against the optimum at equal C. The production run is usually
over-trained on purpose for inference, as W7 noted for d28. A holdout check: predict the w2560 24B
branch (or the w2048 24B branch) from fits without it, then compare.

## 7. MoE: what scales, and how to choose E

**What N is for MoE.** N is active non-embedding params. Total params affect quality at fixed N
(that is the point of MoE) and memory, so the law must hold the MoE recipe fixed. The ladder uses
one recipe (E = 256, k = 8, expert width w/4, shared w/4, so E/k = 32), and the expert sweep measures
departures from it as multipliers. Krajewski et al. **[v]** fit on total non-embedding params at a
fixed expansion E = 64. Clark et al. **[m]** and Ludziejewski et al. **[v]** use active params plus
an expert term. We follow the active-params convention, because compute and inference cost scale
with it.

**What the literature says** (this sets the sweep range and our priors):

- **Clark et al. 2022** **[m]**: log L = a log N + b log Ê + c log N log Ê + d. Gains from more
  experts diminish as N grows (c > 0), and they define an effective parameter count. Routing details
  matter less than the number of experts.
- **Krajewski et al. 2024** **[v]**: L(N, D, G) = c + (g/G^γ + a)/N^α + b/D^β, with granularity
  G = d_ff/d_expert. MoE fit: a 18.1, α 0.115, b 30.8, β 0.147, g 2.1, γ 0.58, c 0.47.
  - G = 1 (experts as wide as the dense FFN) is suboptimal at nearly every budget.
  - The optimal G rises with compute: about 8 at ~3e18, reaching 64 at ~6e24 (their Table 2).
  - Fixed E = 64; E = 16 in the appendix.
  - Ours: expert width w/4 against a 4w dense FFN gives G = 16 in their units. That is already fine
    grained for our 1e21 scale.
- **Ludziejewski et al. 2025** **[v]**: a joint law L(N_act, D, Ê), fitted on top-1, non-granular
  experts, up to 2.7B active and 5B total. The predictions over 280 runs:
  - At fixed compute, more experts always improves loss, and the optimal D/N rises with E (at 1e22:
    E = 1 → 18.8B params / 89B tokens; E = 32 → 12.2B / 137B).
  - Under a memory budget, the best E is bounded: at 1e22 FLOPs, E = 4 at 24GB, E = 16 at 80GB,
    E ≥ 32 at 640GB.
  - MoE can be more memory-efficient than dense ("E ≤ 8 with E× more tokens beats compute-optimal
    dense at equal total params").
- **Abnar et al. 2025** **[v]**: L(N, D, S) = a/N^α + b/D^β + c/(1−S)^λ + d/((1−S)^δ N^γ) + e,
  with N total and sparsity S = (E−k)/E.
  - At fixed compute, loss keeps falling as sparsity rises, with no saturation over their range.
  - The optimal sparsity grows with total size toward 1. Dense is best below ~500M.
  - Sparser models transfer slightly worse on reading comprehension.
- **Tian et al. 2025 (Ling)** **[v]**: Efficiency Leverage, the compute multiplier over dense.
  - It follows a power law in the activation ratio (which is the main driver) and grows with compute.
  - Granularity has an interior optimum. The exact optimum value is **[?]**.
- **Kimi K2** **[?]**: 384 experts, 8 active plus 1 shared (sparsity 48). A sparsity scaling study at
  fixed active params showed loss falling with total experts, and they chose 48 to balance cost.
- **Production choices** (all near E/k = 16–64):
  - DeepSeekMoE (Dai 2024) **[m]**: fine-grained segmentation plus shared-expert isolation.
  - DeepSeek-V3 **[m]**: 256 routed + 1 shared, top-8 (32).
  - Qwen3 MoE **[m]**: 128, top-8, no shared expert (16).
  - Qwen3-Next **[v, secondary]**: 512, 10 routed + 1 shared (~51).
  - OLMoE **[m]**: 64, top-8; a shared expert did not help in their ablation.
  - Moonlight-16B-A3B **[?]**: 64, top-6 + 2 shared.
  - Marin grug MoE (local): 256, top-4 + shared of width h (64). Their own E256 vs E64 result was
    "mixed": 1.17–1.25× effective speedup at d768/d1024 but a miss at d512 and an OOM at d1280, and
    finer granularity cost ~30% throughput (`ref/marin/docs/reports/agent-moe-experiments.md`).

**Implications for the design** (plan.md, stage C):

- Sweep sparsity E/k at fixed k and fixed expert width, so active compute stays constant to
  within 2% (only the router grows): E ∈ {32, 64, 128, 256, 512, (1024)}.
- Sweep granularity at fixed E/k and fixed total params: (E, k, ed) =
  (64, 2, w), (128, 4, w/2), (256, 8, w/4), (512, 16, w/8).
- Test shared-expert width ∈ {w/4, w/2, w}. "Off" needs a model change: today
  `shared_expert_dim = 0` means "= expert_dim".
- Run at two widths (768, 1280) over D/N ≈ 10–80, so that the trend with scale is measured. Every
  MoE scaling paper above finds that the benefit of sparsity and granularity changes with scale.
  Confirm the two finalists at width 1792.
- Run the extreme configurations at three LRs. The per-expert batch falls with E, so the optimal
  LR may move.

**How the analysis turns runs into an E decision** (`fit.py` "Experts"):

1. For each config, compute the **effective-parameter multiplier** N_eq/N. N_eq is the active size
   the baseline family (the ladder law) would need at the same D to reach the same loss. This is
   Clark's effective parameter count, measured against our own law. Also compute the **compute
   multiplier** at matched D: F(N_eq)/F_config, our analogue of Ling's EL. Both are in compute units,
   so they are comparable across widths and D.
2. Fit loss vs log₂(E/k) per (width, D): the slope per doubling and any interior optimum. Fit how
   the slope changes with width (Clark's log N · log E interaction).
3. Multiply by the measured throughput ratio at the **production** shape and parallelism. This
   gives the **time multiplier** (Marin's "effective speedup" gate). Proxy single-GPU throughput
   misleads for MoE: all-to-all, expert GEMM sizes and EP layout differ at scale.
4. Choose the largest E/k (and the granularity) whose time multiplier is > 1 and whose next doubling
   still gains more than ~2σ (≈ 3–5% compute). Then apply the memory and serving constraints (§8).

## 8. Wall-clock and memory as first-class outputs

- Every result records `wall_clock_s`, `gpu_count`, `gpu_hours` (cumulative per trunk; see
  fit_inputs.md), `tokens_per_s`, `mfu` (`train_flops_per_token` including the LM head), peak
  memory, and the parallel layout. `fit.py` aggregates GPU-hours per study.
- MFU today is 9.6% on the measured kda_final_relsfg d12/w768 point (183k tok/s at 4k, counting the
  LM head; 4.5% without it). The Qwen3-like reference reaches 18.6%. The plan quotes costs at 9.6%
  and at the trainer agent's target of 20%.
- Memory. With E = 256, total params at width w are dominated by experts plus n-gram tables: 23.6B
  at w2048, 42B at w2560. Training state is ~16 B/param, so widths ≥ 1536 need FSDP/EP over 2–8
  GPUs. On 72 GB300 (one NVLink domain), training memory does not bind E ≤ 512 for the target size.
  Inference memory and the EP degree may. 72 = 2³·3², so E = 256/512 allow EP ≤ 8 inside 72 GPUs;
  E = 288/576 would allow EP 24/36/72. That is an option to discuss, not a recommendation.

## 9. References

- Kaplan et al. 2020, *Scaling Laws for Neural Language Models*, arXiv:2001.08361 [m]
- Hoffmann et al. 2022, *Training Compute-Optimal LLMs* (Chinchilla), arXiv:2203.15556 [m]
- Besiroglu, Erdil, Barnett, You 2024, *Chinchilla Scaling: A replication attempt*,
  arXiv:2404.10102 [v]
- Porian et al. 2024, *Resolving Discrepancies in Compute-Optimal Scaling of Language Models*,
  NeurIPS 2024, arXiv:2406.19146 [v]
- Hägele et al. 2024, *Scaling Laws and Compute-Optimal Training Beyond Fixed Training Durations*,
  NeurIPS 2024, arXiv:2405.18392 [v]
- DeepSeek-AI (Bi et al.) 2024, *DeepSeek LLM: Scaling Open-Source Language Models with
  Longtermism*, arXiv:2401.02954 [v]. η_opt = 0.3118 C^-0.125, B_opt = 0.2920 C^0.3271,
  M_opt = 0.1715 C^0.5243, D_opt = 5.8316 C^0.4757. "Bi et al." is this paper.
- Li et al. 2025, *Predictable Scale: Part I, Step Law*, arXiv:2503.04715 [v].
  η = 1.79 N^-0.713 D^0.307 and B = 0.58 D^0.571 are as quoted by a secondary summary [?]
- McCandlish et al. 2018, *An Empirical Model of Large-Batch Training*, arXiv:1812.06162 [m]
- Zhang et al. 2024, *How Does Critical Batch Size Scale in Pre-training?*, ICLR 2025,
  arXiv:2410.21676 [v]
- Liu et al. 2025, *Muon is Scalable for LLM Training* (Moonlight), arXiv:2502.16982 [m]
- Essential AI 2025, *Practical Efficiency of Muon for Pretraining*, arXiv:2505.02222 [v,
  abstract]. Muon keeps its data efficiency past the critical batch; muP + "telescoping" transfer.
- Clark et al. 2022, *Unified Scaling Laws for Routed Language Models*, ICML 2022,
  arXiv:2202.01169 [m]
- Krajewski et al. 2024, *Scaling Laws for Fine-Grained Mixture of Experts*, arXiv:2402.07871 [v]
- Ludziejewski et al. 2025, *Joint MoE Scaling Laws: Mixture of Experts Can Be Memory Efficient*,
  ICML 2025, arXiv:2502.05172 [v]
- Abnar et al. 2025, *Parameters vs FLOPs: Scaling Laws for Optimal Sparsity for MoE LMs*,
  ICML 2025, arXiv:2501.12370 [v]
- Tian et al. (Ling Team) 2025, *Towards Greater Leverage: Scaling Laws for Efficient MoE LMs*,
  ICLR 2026, arXiv:2507.17702 [v]
- Dai et al. 2024, *DeepSeekMoE*, arXiv:2401.06066 [m]; DeepSeek-V3, arXiv:2412.19437 [m]
- Qwen Team 2025, *Qwen3 Technical Report*, arXiv:2505.09388 [m]; Qwen3-Next (512 experts, 10 + 1
  shared) [v, secondary sources]
- Muennighoff et al. 2024, *OLMoE*, arXiv:2409.02060 [m]
- Muennighoff et al. 2023, *Scaling Data-Constrained Language Models*, arXiv:2305.16264 [m]
- Kimi Team 2025, *Kimi K2*, arXiv:2507.20534 [?]. Sparsity 48 (384/8) and the sparsity study come
  from secondary summaries.
- Qwen3.8: used only as recorded in `docs/qwen38.md` and W7 (internal notes; not independently
  verified)
- 2026, abstract-level only [?]:
  - *HyperP: Rethinking LM Scaling under Transferable Hypersphere Optimization*, arXiv:2603.28743.
    LR transfer across width, depth, tokens and MoE granularity on Muon.
  - *Hyperparameter Transfer with Mixture-of-Expert Layers*, arXiv:2601.20205. Favours more,
    smaller experts.
  - *How to Set the Learning Rate for Large-Scale Pre-training?*, arXiv:2601.05049.
  - *Let's Scale Step by Step* (µP for MoE + MLA + Muon, token-dimension LR law): ID not confirmed.

  None of these changes the design. HyperP and 2601.20205 are worth reading before stage C.
- Marin (local, read-only): `ref/marin/docs/recipes/add_scaling_heuristic.md`,
  `lib/marin/src/marin/scaling_laws/isoflop_analysis.py`, `experiments/grug/moe/heuristic.py`,
  `experiments/grug/moe/README.md`, `docs/reports/agent-moe-experiments.md`
