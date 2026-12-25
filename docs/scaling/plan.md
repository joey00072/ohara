# Scaling study v2: run matrix

The method, definitions and citations are in `docs/scaling/method.md`. Every number below comes from
`uv run python scripts/scaling_v2/plan_matrix.py`, which instantiates `kda_final_relsfg` on the meta
device with the Qwen3 vocabulary at 4k context through `examples/arch_search.py:hybrid_config` with
the `width` override. Rerun it after any architecture change.

**Throughput basis for GPU-hours.**

- "Today" is 9.6% MFU, computed from the measured 183k tok/s of kda_final_relsfg d12/w768 at 4k on
  one GB300, counting the LM head in the numerator (the same numerator as the trainer's `mfu`).
- The Qwen3-like d12 at 287k tok/s computes to 18.6%. Ours at 2k context, w1024 d16, 113k tok/s,
  computes to 10.0%.
- "Target" is the trainer agent's 20% of 2.5 PFLOPS bf16.
- GPU-hours = executed training FLOPs (3 × (F + 2·w·151936) per token) / (MFU × 2.5e15).
- Real MFU will vary with width. Small widths are launch-bound, large widths need FSDP/EP. Treat the
  hours as ±30%.

## 0. Shapes

**Rule: head_dim 128, heads = width/128 (even, ≥ 4), layers from Marin's aspect rule rounded to
even.** Our encoder/decoder split needs an even depth.

| width | layers (ours) | Marin round(w/(64+4·log₂w−9)) | w / layers |
|---|---|---|---|
| 512 | 6 | 6 (5.6) | 85 |
| 768 | 8 | 8 (8.2) | 96 |
| 1024 | 10 | 11 (10.8) | 102 |
| 1280 | 14 | 13 (13.3) | 91 |
| 1536 | 16 | 16 (15.8) | 96 |
| 1792 | 18 | 18 (18.2) | 100 |
| 2048 | 20 | 21 (20.7) | 102 |
| 2560 (added) | 26 | 26 (25.5) | 98 |

Why this rule:

- The proposed rule (6/8/10/14/16/18/20) is Marin's formula rounded to even, within ±1 layer
  everywhere. Width/layers stays at 85–102, which is nearly constant.
- Kaplan et al. (2020) [m] found loss insensitive to aspect ratio over a wide range near this
  regime, so a smooth, near-constant ratio is what matters. Tuning the shape at each size would add
  a second axis that the budget does not cover.
- The old study tied width to depth (64 × depth), which gave 2–5 heads and odd head counts at small
  sizes.
- **Amendment:** add **2560 × 26** (20 heads), so that 1e20 and the 1e21 extrapolation have a size
  above the expected N\*.

The layout comes from `layout_for` (one encoder F per 8 encoder layers counted from the end, one
decoder G per 6). It changes discretely with depth:

- 1792 gets two F layers (`FKKKKKKKF…`), 1280 and 2560 get a second or third G.
- This is the same rule the production model will use, so the law describes the family we will
  actually train. A jump at one width will show up as a leave-one-width-out outlier.

| width | layers | heads | layout | N active non-emb | total non-emb | total (all) | n-gram tables | fwd GFLOP/tok non-emb | attention share | C/(N·D) | train GFLOP/tok incl. head | GPUs (memory) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 512 | 6 | 4 | `KKFGPP` | 20.3M | 0.31B | 2.07B | 1.60B | 0.061 | 34% | 9.1 | 0.65 | 1 |
| 768 | 8 | 6 | `KKKFGPPP` | 57.4M | 0.94B | 3.57B | 2.40B | 0.148 | 22% | 7.7 | 1.14 | 1 |
| 1024 | 10 | 8 | `KKKKFGPPPP` | 123.2M | 2.07B | 5.59B | 3.20B | 0.293 | 16% | 7.1 | 1.81 | 1 |
| 1280 | 14 | 10 | `KKKKKKFGPPPPPG` | 261.3M | 4.53B | 8.92B | 4.00B | 0.607 | 14% | 7.0 | 2.99 | 1 |
| 1536 | 16 | 12 | `KKKKKKKFGPPPPPGP` | 423.8M | 7.45B | 12.71B | 4.80B | 0.957 | 11% | 6.8 | 4.27 | 2 |
| 1792 | 18 | 14 | `FKKKKKKKFGPPPPPGPP` | 638.6M | 11.39B | 17.54B | 5.60B | 1.437 | 11% | 6.7 | 5.94 | 2 |
| 2048 | 20 | 16 | `KFKKKKKKKFGPPPPPGPPP` | 919.4M | 16.52B | 23.55B | 6.40B | 2.026 | 9% | 6.6 | 7.95 | 4 |
| 2560 | 26 | 20 | `KKKKFKKKKKKKFGPPPPPGPPPPPG` | 1842.8M | 33.54B | 42.32B | 8.00B | 3.977 | 7% | 6.5 | 14.27 | 4 |

- MoE recipe for every row: E = 256, top-8, expert width w/4, shared expert w/4 (E/k = 32).
- "GPUs (memory)" is a lower bound from ~16 B/param of training state plus 30% and activations. It
  assumes FSDP/EP across the GPUs. 8 GPUs per trunk at ≥ 1792 is better for wall-clock (see the
  timeline).
- Stage-1's `final_v2` d28 (1792 wide, 28 layers) has 0.98B active and 23.9B total under the same
  counting.

## 1. Coverage: which sizes land on which budget

D = C/(3F). Each cell shows tokens and, in parentheses, D/N. "-" means more than 24B tokens (the
sample is ~25B, and we never repeat data) or D/N < 1.

| C | w512 | w768 | w1024 | w1280 | w1536 | w1792 | w2048 | w2560 |
|---|---|---|---|---|---|---|---|---|
| 1e18 | 5.4B (267) | 2.3B (39) | 1.1B (9) | 0.5B (2) | - | - | - | - |
| 3e18 | 16.3B (800) | 6.8B (118) | 3.4B (28) | 1.6B (6) | 1.0B (2) | 0.7B (1) | - | - |
| 1e19 | - | 22.5B (392) | 11.4B (92) | 5.5B (21) | 3.5B (8) | 2.3B (4) | 1.6B (2) | - |
| 3e19 | - | - | - | 16.5B (63) | 10.5B (25) | 7.0B (11) | 4.9B (5) | 2.5B (1) |
| 1e20 | - | - | - | - | - | 23.2B (36) | 16.5B (18) | 8.4B (5) |

What the coverage supports:

- **1e18–3e19 are well determined.** Each has 4–6 sizes spanning D/N ≈ 2–100+, which brackets any
  plausible optimum (10–40 tokens per active param).
- **1e20 is bracketed only if D\*/N\* is about 8–30 there.** Only three sizes reach it within 24B.
  Covering D/N > 36 at 1e20 needs w1536 at 35B tokens.
- **Ask the data agent for ≥ 40B unique tokens** if possible. That adds w1536 and w1792 points at
  1e20 and a 3e20 point at w2560 (25B). With 25B, the frontier rests on 1e18–3e19, plus 1e20 if it
  brackets.
- **Extrapolation distance.** The target 1e21–3e21 is 1–1.5 decades past 1e20 and 1.5–2 past 3e19.

## 2. Stage A: LR law, batch, noise (37 trunks)

**Purpose.** Re-measure the LR law on the new architecture, data and tokenizer, and validate the
quadratic and its curvature. This centres the 3-LR stage-B ladder. Stage A also measures B_noise(D)
and whether batch must enter the LR law, and it measures seed noise.

**Grid.** 7 LRs at √2 spacing, prior × 2^{−1.5…+1.5} (0.35×–2.8×), where the prior is the W7 law
lr\* = 9.4e-3 (w/768)^−0.35 (D/1e9)^−0.16 at the geometric-mean branch. W7 found lr\* falling as
width^−0.35 in Moonlight units and found curvature 0.008 bpb/(ln lr)². ×√2 is the finest spacing
that the ±0.001 rerun noise resolves under common random numbers. **Bracketing rule:** if any
(width, D) has its best LR at an edge, add one √2 step on that side for that width only.

**Units.** W7's law is in its ladder's `--lr` (Moonlight scaling). The trainer's `matrix_lr` must
document its units. If it differs, convert the prior's constant before launching. The fit itself is
unit-agnostic.

| run group | trunks | branches | trunk tokens | GPU-h today | GPU-h @20% |
|---|---|---|---|---|---|
| LR w768 (0.5M batch), 7 LRs | 7 | 0.25, 0.5, 1, 2, 4B | 4.8B | 44 | 21 |
| LR w1280 (0.5M), 7 LRs | 7 | 0.5, 1, 2, 4, 8B | 9.5B | 230 | 110 |
| LR w2048 (1M), 7 LRs | 7 | 2, 4, 8B | 9.2B | 592 | 284 |
| batch w1280: 0.25 / 1 / 2 / 4M × 3 LRs (0.5M is the LR sweep) | 12 | 0.5, 1, 2, 4, 8B | 9.5B | 394 | 189 |
| seeds: centre LR, 2 extra seeds, w768 | 2 | 0.25–4B | 4.8B | 13 | 6 |
| seeds: centre LR, 2 extra seeds, w1280 | 2 | 0.5–8B | 9.5B | 66 | 32 |
| **total** | **37** | | | **1338** | **642** |

- **Widths.** 768, 1280 and 2048 span 2.7× in width (≈ 16× in N). Three widths are the minimum for
  a width exponent with a CI. The 7-LR sweep at 2048 is the costliest item. If w768 and w1280 agree
  with W7's exponent within its CI, w2048 can drop to the 5 LRs that bracket the predicted optimum
  (−170 GPU-h today).
- **Horizons** cover 16–32× in D per width (D/N 2–70), which is what the token exponent needs.
- **Batch study.** At w1280, run 0.25/0.5/1/2/4M, each with 3 LRs centred on the 0.5M optimum ×
  (B/0.5M)^0, because W7 found Muon's lr\* nearly batch-flat. Shift a batch's centre by √2 if its
  best LR is at an edge.
  - Output 1: B_noise(D) by McCandlish's D_B = D_min(1 + B/B_noise).
  - Output 2: whether γ (the batch exponent) is needed in the LR law.
  - Output 3: the production batch, from the smallest batch with ≤ 5–10% token overhead at the
    production D, extrapolated as D^g with g's CI. Cross-check against the anchors W7 lists (Step
    Law 0.58·D^0.571; DeepSeek 0.292·C^0.3271).
  - Warmup per batch: the same token count (~30M).
- **Seeds.** These measure σ_seed at two widths over all horizons. `fit.py` uses it as the
  bootstrap σ.
- **Reuse.** The 3 trunks of each stage-A width nearest the fitted lr\* are extended (exact, because
  the trunk is constant-LR) to the stage-B horizons. They count as that width's stage-B trunks,
  which saves ~15% of stage B. The table below does not subtract this.
- **Optional (+~4%).** AdamW-group LR × {0.5, 2} at w768 and w2048, centre Muon LR (4 trunks). This
  checks that W7's √(768/w) group rule still holds and covers Porian's optimizer-tuning caveat for
  the non-Muon groups.

**Gate to stage B:**

- Every stage-A (width, D) curve is bracketed.
- The pooled law's rmse ≤ 0.0015.
- Width and token exponents have CIs narrower than ±0.1.

If the exponents differ from W7 by more than their CI, that is a finding, not a failure. Use the
new law.

## 3. Stage B: the scaling ladder (24 trunks, 8 widths × 3 LRs)

Each width runs 3 constant-LR trunks at lr\*(w, D_mid) × {2^−1/2, 1, 2^1/2}, using the **stage-A
law** (the centres below are W7-law placeholders). Branches use 20% 1-sqrt decays on a ×2 grid,
restricted to 2 ≤ D/N ≤ 300, 1e17 ≤ C ≤ 2e20, and D ≤ 24B.

| width | batch | branches (B tokens) | D/N range | C range | trunk tokens | LR trunks | GPU-h today | GPU-h @20% |
|---|---|---|---|---|---|---|---|---|
| 512 | 0.5M | 1, 2, 4 | 49–197 | 1.8e17–7.4e17 | 4.6B | 3 (centre 9.7e-3) | 10 | 5 |
| 768 | 0.5M | 0.25, 0.5, 1, 2, 4, 8, 16 | 4–279 | 1.1e17–7.1e18 | 19.1B | 3 (8.4e-3) | 76 | 37 |
| 1024 | 0.5M | 0.25, 0.5, 1, 2, 4, 8, 16, 24 | 2–195 | 2.2e17–2.1e19 | 30.4B | 3 (7.4e-3) | 191 | 92 |
| 1280 | 0.5M | 1, 2, 4, 8, 16, 24 | 4–92 | 1.8e18–4.4e19 | 30.2B | 3 (6.1e-3) | 313 | 150 |
| 1536 | 0.5M | 1, 2, 4, 8, 16, 24 | 2–57 | 2.9e18–6.9e19 | 30.2B | 3 (5.7e-3) | 448 | 215 |
| 1792 | 1M | 2, 4, 8, 16, 24 | 3–38 | 8.6e18–1.0e20 | 30.0B | 3 (5.1e-3) | 619 | 297 |
| 2048 | 1M | 2, 4, 8, 16, 24 | 2–26 | 1.2e19–1.5e20 | 30.0B | 3 (4.9e-3) | 828 | 397 |
| 2560 | 1M | 4, 8, 16 | 2–9 | 4.8e19–1.9e20 | 18.4B | 3 (4.4e-3) | 911 | 437 |
| **total** | | | | | | **24** | **3397** | **1630** |

- **Trunk tokens vs data.** Trunk tokens (compute) exceed 24B because every branch decay is extra
  compute. The unique data per trunk is the longest branch (≤ 24B).
- **Seeds.** One per trunk (common data seed across all ladder trunks), plus the stage-A noise
  trunks.
- **Budgets where N\* and D\* will be well determined:** 1e18, 3e18, 1e19, 3e19 (4–6 sizes each),
  and 1e20 if it brackets. The fit reports N\*(C) and D\*(C) power laws over these with CIs, L\*(C),
  and the Approach-3 L(N, D) cross-check.
- **Extrapolation target.** The next stage-1 run at 1e21–3e21 non-embedding FLOPs on 72 GB300:
  10–29 h at 20% MFU and 20–60 h today (table at the end).
  - `fit.py --target-flops 1e21,3e21` gives N\*, D\* and L\* with 16–84% and 2.5–97.5% bands.
  - `--target-n/--target-d` gives the predicted loss of the planned (possibly over-trained) shape.
  - Prior expectation (W7-like exponents): N\*(1e21) ≈ 2–3B active with D\*/N\* ≈ 15–25. That would
    put the compute-optimal shape near width 2560–3072. The fit decides.
- **Holdout.** Before looking at them, predict the w2560 16B branch and the w2048 24B branch from
  fits made without them. Report the miss.

## 4. Stage C: how many experts (25 trunks)

**Question:** at fixed active compute, what E/k, granularity and shared-expert width maximize
quality per GPU-hour at the production scale?

**Baseline:** the ladder recipe (E256, k8, ed w/4, shared w/4). The baseline trunks come from stage
B at the same widths, LR and data seed, so the comparisons use common random numbers.

**Configs** (A = active non-embedding params, from the meta-device counts):

| axis | config (E, k, expert width, shared) | E/k | w768: A / total non-emb | w1280: A / total non-emb |
|---|---|---|---|---|
| sparsity | 32, 8, w/4, w/4 | 4 | 56.0M / 0.14B | 257M / 0.67B |
| sparsity | 64, 8, w/4, w/4 | 8 | 56.2M / 0.25B | 258M / 1.22B |
| sparsity | 128, 8, w/4, w/4 | 16 | 56.6M / 0.48B | 259M / 2.32B |
| baseline | 256, 8, w/4, w/4 | 32 | 57.4M / 0.94B | 261M / 4.53B |
| sparsity | 512, 8, w/4, w/4 | 64 | 59.0M / 1.84B | 266M / 8.94B |
| sparsity (w768 only) | 1024, 8, w/4, w/4 | 128 | 62.1M / 3.66B | (275M / 17.8B) |
| granularity | 64, 2, w, w/4 | 32 | 56.2M / 0.93B | ~same total |
| granularity | 128, 4, w/2, w/4 | 32 | 56.6M / 0.93B | ~same total |
| granularity | 512, 16, w/8, w/4 | 32 | 59.0M / 0.94B | ~same total |
| shared | 256, 8, w/4, **w/2** | 32 | 60.9M / 0.94B | 279M / 4.54B |
| shared | 256, 8, w/4, **w** | 32 | 68.0M / 0.95B | 313M / 4.58B |

- **Set `shared_expert_dim` explicitly.** `shared_expert_dim = 0` means "same as `expert_dim`", so
  a granularity run that changes `expert_dim` without pinning `shared_expert_dim = w/4` silently
  changes the shared expert too.
- **Shared expert off** needs a model change (a flag or a negative sentinel). It is not included
  until the trainer agent adds it. Literature disagrees on its value: DeepSeekMoE/V3 and Kimi keep
  one, Qwen3 and OLMoE do not.
- Active params vary by ≤ 3% along the sparsity and granularity axes (only the router and its
  4·w·E FLOPs grow). The shared axis changes active params by +6–20%. The effective-parameter
  multiplier compares every config against the baseline law at its own N, so this is accounted for.

| run group | trunks | branches | trunk tokens | GPU-h today | GPU-h @20% |
|---|---|---|---|---|---|
| w768 sparsity E ∈ {32, 64, 128, 512, 1024} | 5 | 0.5, 1, 2, 4B | 4.7B | 31 | 15 |
| w768 granularity (3 configs) | 3 | 0.5, 1, 2, 4B | 4.7B | 19 | 9 |
| w768 shared w/2, w | 2 | 0.5, 1, 2, 4B | 4.7B | 12 | 6 |
| w768 LR check: E32 and E512 × {2^−1/2, 2^1/2} | 4 | 0.5, 1, 2, 4B | 4.7B | 25 | 12 |
| w1280 sparsity E ∈ {32, 64, 128, 512} | 4 | 2, 4, 8, 16B | 18.8B | 260 | 125 |
| w1280 granularity (3 configs) | 3 | 2, 4, 8, 16B | 18.8B | 195 | 94 |
| w1280 shared w/2, w | 2 | 2, 4, 8, 16B | 18.8B | 130 | 62 |
| w1792 confirmation: 2 finalists vs baseline | 2 | 4, 8, 16B | 18.4B | 253 | 122 |
| **total** | **25** | | | **925** | **444** |

- **Horizons.** D/N ≈ 9–70 at w768 and 8–61 at w1280, the compute-optimal-to-over-trained range
  production cares about.
- **Production throughput benchmark** (trainer agent, not in the table, ~2 GPU-h per config). Each
  stage-C config at the candidate production shape (e.g. w2560–3072, its layers) on the real
  72-GPU layout (FSDP × EP 8). Record tokens/s and memory. This gives the time multiplier. Proxy
  single-GPU throughput is not used for the E decision.

**What gets fitted** (`fit.py` "Experts"):

- Loss vs log₂(E/k) per (width, D): the slope per doubling and any interior optimum.
- The effective-parameter multiplier (Clark) and compute multiplier (Ling's EL analogue) of every
  config against the baseline L(N, D).
- The change of the sparsity slope with width (Clark's log N · log E interaction, Abnar/Krajewski
  "optimum grows with compute").
- For granularity: loss vs G at fixed E/k. Krajewski's G-term g/G^γ can be fitted from the two
  widths if the effect is resolvable.

**Decision rule for production E:**

1. Extrapolate each axis's compute multiplier to the production (N, D). Use the w768 → w1280 → w1792
   trend. If the trend's sign is uncertain, use the w1792 value without extrapolating.
2. Multiply by the measured production throughput ratio. That gives the time multiplier.
3. Pick the largest E/k (and the granularity) whose time multiplier is > 1 and whose last doubling
   gains ≥ 2σ in loss-equivalent compute (≈ 3–5%). Otherwise keep the smaller one.
4. Check constraints:
   - (a) Training memory per GPU at EP 8 on 72 GB300. This does not bind at E ≤ 512 for a ~2–3B
     active model: ~75B total params at w2560 with E512.
   - (b) Serving memory. Total params incl. n-gram tables; FP8 serving halves it.
   - (c) EP divisibility. E must divide by the EP degree, and 72 = 2³·3², so E ∈ {256, 512} allows
     EP ≤ 8. E ∈ {288, 576} would allow EP 24/36/72 if all-to-all becomes the bottleneck.
5. Prior: the literature consensus for production MoEs is E/k ≈ 16–64 (DeepSeek-V3 32, Kimi K2 48,
   Qwen3-Next ~51) with fine granularity. **Our current 32 is in range. The live question is
   whether E512 (64) pays for its throughput and memory.** The sweep is sized to answer that at
   ≥ 2σ.

## 5. Wall-clock tracking

- **Per branch record** (`scripts/ladder/ladder.py` writes these; see `docs/scaling/fit_inputs.md`):
  `wall_clock_s`, `wall_clock_total_s`, `startup_s`, `gpu_count`, `gpu_type`, `gpu_hours`
  (cumulative per trunk), `gpu_hours_train`, `tokens_per_s`, `mfu` and `mfu_6n`, `peak_memory_gb`,
  `parallel`, `steady_steps`, `slurm_job_id`, plus the shape and FLOP fields.
- **Naming.** Prefix every tag with its study (`lr_`, `batch_`, `noise_`, `ladder_`, `experts_`)
  so that `fit.py` files costs correctly.
- **Aggregation.** `fit.py` prints a GPU-hours table per study (runs, branches, GPU-h, tokens, mean
  MFU). For cumulative records it counts each trunk's costliest branch in full and only the decay
  share of the others.
- **Not counted automatically.** Queue time and failed or restarted jobs that wrote no result. Log
  those in `docs/pretrain/INCIDENTS.md` with their GPU-hours.

## 6. Totals and timeline

| study | trunks | GPU-h today (9.6%) | GPU-h @20% |
|---|---|---|---|
| A: LR, batch, noise | 37 | 1338 | 642 |
| B: ladder | 24 | 3397 (≈ 2900 after reusing A) | 1630 (≈ 1400) |
| C: experts | 25 | 925 | 444 |
| **total** | **86** | **5660** | **2717** |
| + 20% reserve (reruns, bracket extensions) | | ~6800 | ~3300 |

On 72 GB300s that is about 79 h of perfectly packed work today, or 38 h at 20% MFU. Realistic
packing is ~75%. The longest single trunks set the critical path: w2048/w2560 stage-B trunks are
~275–300 GPU-h, which is ~35–38 h on 8 GPUs today and ~17–19 h at 20%.

| day | today's MFU | at 20% MFU |
|---|---|---|
| 0 | Stage 0 (½ day): freeze data sample and val set; trainer throughput bench per width; one 200-step smoke per width; check result JSONs parse (`fit.py` on the smoke dir) | same |
| 0–1 | Stage A w768/w1280 LR + batch + noise (1–2 GPUs each, ~40 GPUs); start w2048 LR (7 × 4–8 GPUs) | Stage A done in ~1 day |
| 1–2 | Fit LR law → gate. Launch stage B (extend A trunks; new widths); stage C w768 in parallel | Stage B big widths in flight |
| 2–4 | Stage B w1792–2560 (critical path); stage C w1280, w1792 confirmation; production-shape throughput bench per E | Stage B and C finish around day 2.5–3 |
| 4–5 | Fits, holdout check, decision memo: N, D, E, lr, batch for the 72-GPU run | day 3 |

**Target run cost** (non-embedding C; × 1.25 for the LM head and evals at a ~2.5B-active shape):

| C | hours on 72 GB300 today | at 20% MFU |
|---|---|---|
| 1e21 | 20 h | 10 h |
| 2e21 | 40 h | 19 h |
| 3e21 | 60 h | 29 h |

The whole study (~2.7–5.7k GPU-h) costs about 1–2 production runs at 1e21–3e21. That is
proportionate for a run we will extend into long context and post-training.

## 7. Running the analysis

```bash
uv run python scripts/scaling_v2/fit.py <results_dir> [--out <dir>] [--target-flops 1e21,3e21] \
    [--target-n 2.0e9 --target-d 1.5e11] [--budgets 1e18,3e18,1e19,3e19,1e20] [--noise 0.003]
uv run python scripts/scaling_v2/synthetic.py /tmp/synth && \
    uv run python scripts/scaling_v2/fit.py /tmp/synth      # dry run on known-truth data
uv run python scripts/scaling_v2/plan_matrix.py             # regenerate this plan's tables
uv run python scripts/scaling_v2/shapes.py --experts 512    # shapes for any variant / E
```

Outputs go to `<out>/summary.md` (all tables) and `<out>/fits.json`. The SVG plots are
`lr_law.svg` (lr\* vs D per width, with the law), `loss_vs_tokens.svg` (envelope and the L(N, D)
fit), `isoflop.svg`, `frontier.svg` (N\*, D\* vs C) and `experts.svg`.

## 8. Risks and open questions

1. **Data:** 25B unique tokens caps 1e20 coverage. Can the data agent provide ≥ 40B with the same
   mix and the fixed validation set? Otherwise 1e20 brackets only if D\*/N\* ≲ 30.
2. **LR units:** confirm that the trainer's `matrix_lr` is in W7's Moonlight units. Otherwise the
   grid centre must be converted.
3. **Shared expert off** needs a model flag. Is it worth adding? The literature is split.
4. **Production objective:** compute-optimal, or deliberately over-trained for inference (W7 chose
   ~5× past optimal for d28, costing ~0.01 bpb)? The fit gives the loss cost of any (N, D) at the
   target C, but the choice is the user's. Also, is there a serving-memory cap on total params? That
   bounds E.
5. **Layout steps:** F and G counts jump at some depths (1792, 2560). If leave-one-width-out flags
   those widths, consider a layout rule with fixed F/G fractions.
6. **AdamW groups / β2:** not swept except the optional check (Porian's caveat).
7. **Proxy-to-production MoE throughput:** the E decision depends on a production-shape benchmark
   on 72 GPUs, which the trainer agent must run.
