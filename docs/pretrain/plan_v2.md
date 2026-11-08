# Plan v2: Ohara-D28-A1B continued training from stage-1 pre-decay (draft, Nov 7 2026)

One continuous run from stage-1 `pre_decay` (step 29,669, 210B tokens; state
`runs/stage1/ckpt/step_00029669`, HF `joey00072/ohara-d28-a1b-stage1-state`). It has the same optimizer
state, **no warmup anywhere**, and one LR schedule across four Slurm runs:

| Run | Tokens | Seq len | Batch (tokens) | LR (x stage-1 peak) | Mix |
|---|---|---|---|---|---|
| **S2** | 100B | 8,192 | 7,340,032 (896 x 8k) | 1.0 constant | 80% pretraining + 20% mid-training |
| **S3a** | 60B | 8,192 | 7,340,032 | 1.0 -> 0.30 | 58% general + 42% mid-training |
| **S3b** | 30B | 32,768 | 12,582,912 (384 x 32k) | 0.30 -> 0.14 | 45% long + 55% S3a replay |
| **S4 (128k)** | 20B | 131,072 (CP=2) | 12,582,912 (96 x 128k) | 0.14 -> 0.05 | 60% long + 40% S3a replay |

Total: 210B more tokens (420B in the model's lifetime). Of those, 110B (52%) are decay.

Supporting scripts: `scripts/plan_v2/` (`data_ranges.py`, `dolmino_subsets.py`, `tokenize_range.py[.sbatch]`).
Cluster copies are in `$OHARA_AR/plan_v2/`.

## 1. What the model lacks, and what the plan does about it

| Weakness (stage-1 final vs Qwen3-4B-Base) | Diagnosis | Lever in this plan |
|---|---|---|
| BoolQ 71 vs 86 | Passage -> yes/no format is rare in web text. +6 in the first 331 decay steps coincided with Dolmino's FLAN. Mid1 at peak LR stayed 68-73. | QA/reading comprehension (Dolmino synth-QA, Wiki-to-RCQA, FLAN, flashcards; fresh Nemotron synth-QA): 5% in S2, 13.5% in S3a |
| ARC-C 58 vs 64, MMLU behind | Knowledge is largely there (wiki/STEM bpb beat Qwen3-4B); the MC/exam format and STEM reasoning are weak | Nemotron STEM-SFT and MCQ, FineWeb-Edu kept as the largest web source, reasoning data |
| WinoGrande 67 vs 71 | No targeted data exists | Broad web plus more tokens. FLAN (train split) is the only direct source. Expect small gains. |
| Code, math, agentic (user priority; not yet measured on GSM8K/HumanEval) | 15% code and 8% math in stage 1. Stack-Edu was in fact ~3x duplicated (Dolma 3 stores copies, I48), so unique code was ~5%. No worked solutions. | Code 22% / math 14% in S2, 21.5% / 20.5% in S3a; deduplicated Stack-Edu; synthetic code and math (CraneCode/Math, SwallowCode-v2, SwallowMath-v2, Code-Concepts); SWE/tool traces in S3a/S3b/S4 |
| HellaSwag, PIQA (strengths) | Web-driven | Keep 45-47% web in S2 and ~30% (+replay) in S3a, as Marin advises (HQ-only cooldowns hurt tasks) |

## 2. Decisions on the coordinator's suggestions

- **8k in S2+S3a, then 32k for the last 30B of the main decay: accepted.** It is Marin's "length switch inside the
  cooldown", with S2 at 8k instead of 4k (see §4).
- **Decay to a 5% floor, not 0: accepted.** The floor is reached at the end of S4, not S3b, because S4 is the tail of
  the same decay.
- **~60% general data in S3a: accepted (58%).** "General" counts web code and web math (Stack-Edu, FineMath,
  MegaMath). Narrowly defined web/academic text is 35.5% + 3% Dolmino HQ web.
- **Decontaminate everything: accepted.** The current n-gram list covers only 9 benchmarks and **not BoolQ**; see §8.

## 3. LR schedule (one schedule, four runs)

- **Shape:** WSD over 210B tokens from the branch point:
  - constant for 100B;
  - then 1-sqrt decay over 110B to a floor of 0.05: `m(f) = 1 - 0.95 sqrt(f)`, where f is the fraction of the decay done.
- **Schedule settings:** every run sets the same global schedule and its own offset (the trainer already supports this; it is how SFT S1->S2 works):

  ```
  --set schedule.warmup_steps=0 --set schedule.decay_shape=1-sqrt --set schedule.final_lr_fraction=0.05
  --set schedule.decay_fraction=0.5238            # 110/210
  --set schedule.global_total_steps=28610         # 210e9 / 7,340,032
  --set schedule.global_step_tokens=7340032
  --set schedule.step_offset=<tokens before this run / 7,340,032>
  --set optim.momentum_start=0.95 --set optim.momentum=0.95 --set optim.momentum_warmup_steps=0
  ```

| Run | step_offset | Steps (run batch) | LR start -> end |
|---|---|---|---|
| S2 | 0 | 13,624 | 1.0 -> 1.0 |
| S3a | 13,624 | 8,174 | 1.0 -> 0.298 (0.504 at 30B) |
| S3b | 21,798 | 2,384 (each = 1.714 global steps) | 0.298 -> 0.141 |
| S4 | 25,885 | 1,590 | 0.141 -> 0.050 |

- **Why 1-sqrt:** stage 1 and the ladder used it (Hägele et al.: it beats linear). Marin uses linear. The difference
  matters less than the length.
- **Why the floor is at the end of S4:** S4 still has LR to adapt to 128k (0.14 -> 0.05), and SFT starts from a
  non-zero floor (Marin: a 5% floor for MoE; their 8B found a too-high floor hurt SFT, so 5% is the upper end).
- **No warmup:** the pre-decay optimizer state was at LR 1.0, so S2 continues it exactly. Mid1's 200-step warmup is dropped.
- **Other settings:** Muon momentum is fixed at 0.95. Grad clip 0.5, WD 0.1, z-loss 1e-4 and `eos_token_id=151643`
  are as in mid1.
- **Precision:** S2 keeps the FP8 head (as in the stage-1 constant phase). S3a+ use the bf16 head (as in the stage-1 decay).
- **Batch step at S3b:** from 7.34M to 12.58M tokens at LR 0.30. Late in a decay a larger batch is harmless and keeps the
  32k/128k runs on 16 nodes with 2 eval nodes free (valid on 16/12/8 nodes).

## 4. Sequence-length schedule

| Tokens | Seq len | Why |
|---|---|---|
| 0-160B (S2, S3a) | 8k | F/G (5 of 28 layers) are the only full-context layers. S windows stay at 128, and P layers keep 256 selected + 128 local tokens. Cost is ~+3% FLOPs/token (F/G keys 4k->8k), with the same tokens per micro-batch (6 x 8k). The model trains 160B tokens at 8k at high LR, and the jump to 32k becomes 4x instead of 8x. |
| 160-190B (S3b) | 32k | The last 30B of the main decay (Marin: the length switch is inside the cooldown). Native `fsdp_full_fast` path; fallback is the CP path at cp=1 (stage2.md "Fallbacks"). |
| 190-210B (S4) | 128k | CP=2 (65,536 tokens/GPU, as tested for 256k at CP=4), `long_context.forward`, selective recompute. |

- **RoPE (user decision, Nov 7 18:50 UTC): ABF.** From S3b's first step, the F/G/P layers use rope_theta = 1,000,000
  (adjusted base frequency) instead of stage 1's base. The S layers keep theta 10k (128-token windows). No YaRN and no
  attention temperature in training. S4 keeps 1M.
  - S2 and S3a (8k) train at the stage-1 base; the switch happens with the 32k jump, the first 32k step being the
    first step at 1M.
  - Flag: the per-layer-type theta override from the context-extension thread (e.g.
    `model.overrides.long_rope_theta=1e6`). It covers the fused forward, CP, eval, serve and the HF export. It goes
    into the S3b/S4 launch commands and code snapshots. S3b does not launch without it (no unscaled fallback).
  - Supersedes the earlier "unscaled stage-1 RoPE" choice (stage2.md's reasoning: the slowest pair's 35k wavelength
    is covered at 32k). ABF lowers every F/G/P frequency, so 128k positions stay within well-trained rotation ranges.
- **Top-k:** the stage2.md top-k sweep (k=256 vs 1024 at 128k) moves to S3b's 75% checkpoint and decides `TOPK` for S4.
- **8k gate (before S2 launches, in the idle window after mid1):**
  - run a 50-step 8k smoke test from pre_decay on 16 nodes;
  - **if 8k is more than 10% slower or OOMs, run S2/S3a at 4k** (batch 7,077,888, 1,728 seqs). Nothing else in the plan
    changes except the step counts.
  - The 8k native path has not run on GB300. 4k and 32k shapes compile separately anyway.

## 5. Data partition (nothing repeats within the branch unless noted)

- **What the branch has seen:** only the stable-phase reads of stage-1 `part-000/001`: ~72% of those windows, all
  from the front of each source's frozen `files.json`.
- **What it has never seen:**
  - the stage-1 decay data (Dolmino ingredient1 part-001, FineMath-4+);
  - every `mid1-000` part;
  - the never-tokenized middle of each list.
- **Stage-1 shards and `assigned.txt` logs are gone.** The stage-1 end index K was estimated from:
  - the stage-1 token totals (windows x 4096 in the pre_decay `trainer.json`);
  - tokens/byte measured on the `mid1-000` shards.

  20% (min 4 files) margin was added (`data_ranges.py`, `$OHARA_AR/plan_v2/ranges_m20.json`). Every repo's
  current revision predates stage 1, so the shuffled order is identical.
- **No collisions with the long-context sources:** `math_long` / `books_long` read finemath 1-32, megamath 1-51 and
  books 1-18, all inside the stage-1 ranges.

| Source | Files | Stage-1 [0,K) est / safe | Fresh middle | mid1-000 (fresh to branch) |
|---|---|---|---|---|
| dclm | 2,790 | 700 / 840 | [840, 2730): ~253B | 8.1B |
| fineweb_edu | 472 | 107 / 128 | [128, 459): ~245B | 9.7B |
| stack_edu | 1,978 | 245 / 294 | [294, 1813): ~310B raw, ~1/3 unique | 33.6B raw = 11.58B deduplicated (`stack_edu_dedup`) |
| code_web | 510 | 64 / 76 | [76, 478): ~40B | 3.2B |
| pdfs | 24,807 | 532 / 638 | ~729B | 4.2B |
| finemath | 128 | 51 / 61 | [61, 112): ~14.9B | 4.7B |
| pes2o | 20 | 11 / 15 | [15, 19): ~12B (4 files of ~2.3B) | 0.8B |
| stackexchange | 44 | 20 / 24 | [24, 34): ~4.8B | 5.0B |
| books | 41 | 19 / 23 | [23, 38): ~5.8B | 1.2B |
| finemath_4plus, megamath, arxiv, wiki | | | none | 7.1 / 5.3 / 2.9 (~1.45 unique) / 0.9B |
| dolmino (ingr. 1) | 71,124 | not in the stable phase (decay only, 372 windows read) | all ~94B is fresh to the branch | 12.4B |
| dolmino_i2 | 71,125 | | ~73B | 30.9B |

**Rules:**

1. **New parts take explicit file ranges.** They are built by `tokenize_range.py`, which refuses overlaps and drops
   back-to-back duplicate documents.
2. **Each source lists its parts in read order**, e.g. `dclm: [mid1-000, v2-001, v2-002, v2-003]`. Parts may be
   appended at a restart (the loader allows it until a source wraps), and future phases may be added before they start.
3. **S3a continues S2's data state.** It uses the same 8k windows, the same parts and `skip` = S2's consumed count,
   so it is exact.
4. **S3b and S4 get dedicated shards** (symlinked sub-parts, exclusion keys remapped), never read at 8k. A skip
   converted across lengths does not keep Feistel-shuffled windows disjoint (make_manifest.py's own caveat).
5. **Dolmino is split by subset into five category sources** by symlinking `mid1-000` shards: `dolmino_qa`,
   `dolmino_math`, `dolmino_code`, `dolmino_reason`, `dolmino_web`. Dolmino subsets are directories, so the shard's
   `source_file` names the category. Tokenized totals (ingr. 1 + 2 `mid1-000`):

   | Category | Tokens | Contents |
   |---|---|---|
   | qa | ~8.8B | synth-qa, flashcards, Wiki-RCQA, FLAN, Tulu |
   | math | ~8.4B | CraneMath, dolmino-math, MegaMatt, TinyMath |
   | code | ~6.9B | CraneCode, Stack-Edu FIM |
   | reason | ~3.3B | general_reasoning_mix, OMR, meta-reasoning |
   | web | ~14B | CC-HQ, STEM crawl, HQ PDFs |

   Ingredients 1 and 2 hold mostly the same documents for the small subsets (the pool is exhausted), so i1+i2 ≈ 2
   epochs of those. That is fine for HQ synthetic data.

## 6. Mixes

**Total-epoch check:** `need` is the source's tokens across S2+S3a+S3b replay+S4 replay. "Epochs" is relative to what
this branch can read; 1.0 means read once.

### S2: 100B, 8k, constant LR (80% pretraining + 20% mid-training)

| Source | Weight | Tokens | Parts | Note |
|---|---|---|---|---|
| dclm | 23 | 23.0B | mid1-000, v2-001..003 | HellaSwag/PIQA strengths |
| fineweb_edu | 22 | 22.0B | mid1-000, v2-001..002 | MMLU/ARC; largest edu signal |
| stack_edu (deduplicated) | 13.5 | 13.5B | stack_edu_dedup, v2-001 | real unique code (stage 1 repeated it ~3x) |
| code_web | 3 | 3.0B | mid1-000, v2-001 | |
| finemath | 4 | 4.0B | mid1-000, v2-001 | |
| megamath_web_pro | 2.5 | 2.5B | mid1-000 | ~1 epoch over S2+S3a |
| finemath_4plus | 2 | 2.0B | mid1-000 | ~30% of 4+ documents were seen in stable 3+ |
| pdfs | 3.5 | 3.5B | mid1-000 (deduplicated), v2-001 | |
| stackexchange | 2.5 | 2.5B | mid1-000, v2-001 | natural Q->A |
| pes2o | 1.5 | 1.5B | mid1-000, v2-001 | |
| arxiv | 1 | 1.0B | arxiv_dedup (mid1-000) | |
| books | 1 | 1.0B | mid1-000, v2-001 | |
| wiki | 0.5 | 0.5B | wiki_dedup (mid1-000) | ~2 epochs over the run (tiny source) |
| *pretraining subtotal* | *80* | | | web 45, code 16.5, math 8.5, academic/ref 10 |
| dolmino_qa | 5 | 5.0B | symlinked | BoolQ/MMLU format |
| dolmino_math | 3.5 | 3.5B | | worked solutions |
| dolmino_code | 3.5 | 3.5B | | |
| dolmino_web | 2.5 | 2.5B | | HQ web |
| dolmino_reason | 1.5 | 1.5B | | |
| swallow_code_v2 (new) | 2 | 2.0B | v2-001 | phase B; until it is ready its weight goes to dolmino_code |
| swallow_math_v2 (new) | 2 | 2.0B | v2-001 | phase B; until then -> dolmino_math |
| *mid-training subtotal* | *20* | | | |

Totals: code 22%, math 14%, QA 5%, web 47.5%.

### S3a: 60B, 8k, LR 1.0 -> 0.30 (58% general + 42% mid-training)

| Group | Sources (weight %) |
|---|---|
| Web/academic 35.5 | dclm 12, fineweb_edu 15, pdfs 2.5, stackexchange 2.5, pes2o 1, arxiv 1, books 1, wiki 0.5 |
| Code (general) 12 | stack_edu 10, code_web 2 |
| Math (general) 10.5 | finemath_4plus 4, megamath_web_pro 3.5, finemath 3 |
| QA / knowledge 13.5 | dolmino_qa 6, nemo_synth_qa (fresh Dolmino-pool Nemotron synth-QA) 3, nemo_stem_sft 3, nemo_mcq 1.5 |
| Math (synthetic) 10 | dolmino_math 4.5, swallow_math_v2 3.5, nemo_math_textbooks 2 |
| Code (synthetic) 9.5 | dolmino_code 4, swallow_code_v2 3, nemo_code_concepts 2.5 |
| Reasoning 4 | dolmino_reason 2.5, nemo_rqa 1.5 |
| Agentic / tool use 2 | toucan (tool calls rendered as plain text, ≤8k units) |
| HQ web 3 | dolmino_web 3 |

Totals: code 21.5%, math 20.5%, QA 13.5%, web ~30%.

**Decision gate (mid1 final evals at 07:30 IST):** if mid1's decayed BoolQ stays below 0.75 with 42% Dolmino, raise QA
in S3a to 17% (take dclm 12 -> 8.5). A 40B decay with that much FLAN/QA not moving BoolQ means the format needs more weight.

### S3b: 30B, 32k, LR 0.30 -> 0.14 (45% long + 55% replay)

| Long source | % | Tokens | Supply (S3b share of shards) |
|---|---|---|---|
| agent_swe (Open-SWE-Traces, resolved, >= 8k) | 13 | 3.9B | 9.50B, 50% of shards -> 0.82 epoch |
| agent_swe_x (SWE-smith, nebius) | 2 | 0.6B | 1.13B, 50% -> ~1.06 |
| longmino_32k | 8 | 2.4B | 4.52B, 70% -> 0.76 |
| arxiv_long (proof-pile-2 whole papers) | 7 | 2.1B | 6.27B, 50% -> 0.67 |
| synth_32k | 6 | 1.8B | 3.02B -> 0.6 |
| math_long | 5 | 1.5B | 4.98B, 50% -> 0.6 |
| books_long | 4 | 1.2B | 5.99B, 50% -> 0.4 |

- **Replay (55%):** the S3a mix x 0.55, read from shards reserved for S3b.
- **Repeats:** arxiv_long, books_long and math_long are stage-1 documents again (long ones only).
- **Agentic** is 15% of S3b (~4.5B tokens), the main agentic lever before SFT.

### S4: 20B, 128k, LR 0.14 -> 0.05 (60% long + 40% replay)

| Source | % | Tokens |
|---|---|---|
| longmino_128k | 22 | 4.4B of 5.01B |
| agent_swe (other 50%) | 8 | 1.6B |
| books_long, arxiv_long (other 50%) | 7 + 7 | 1.4B + 1.4B |
| longmino_256k | 5 | 1.0B (cut into 128k windows) |
| synth_128k (new build: exactly 131,072 tokens per document, as synth_32k) | 5 | 1.0B |
| math_long, longmino_32k (rest) | 3 + 3 | 0.6B + 0.6B |
| S3a replay (reserved shards) | 40 | 8.0B |

### Total needs vs supply for the main general sources

| Source | Need (S2+S3a+replays) | Supply now | To tokenize | Branch epochs |
|---|---|---|---|---|
| dclm | ~35B | 8.1B | **30B (running, v2-001..003)** | 1.0 |
| fineweb_edu | ~36B | 9.7B | **24B (running, v2-001..002)** + 4B more | 1.0 |
| stack_edu (unique) | ~23B | 11.6B | 12B unique (~36B raw) | 1.0 |
| code_web | ~5B | 3.2B | 2B | 1.0 |
| finemath | ~6.5B | 4.7B | 2.5B | 1.0 |
| pdfs | ~6B | 4.2B (duplicates unmeasured) | 3B | ~1.0 |
| pes2o / books / stackexchange | ~2.6 / 1.9 / 4.6B | 0.8 / 1.2 / 5.0B | 2.3 / 1.2 / 1B | 1.0 |
| megamath / fm4+ | ~6.1 / 5.0B | 5.3 / 7.1B | none | 1.15 / 0.7 |
| arxiv / wiki | ~1.8 / 1.0B | 1.45 / ~0.5B unique | none | 1.2 / ~2 |
| dolmino categories | ~32B | 43.3B tokenized | 10B (ingr. 1 middle, qa/math/code/reason subsets) | ~1 per ingredient |

## 7. New sources (all ungated; see the survey notes in this thread)

| Source | HF repo / subset | Take | License / terms | Targets |
|---|---|---|---|---|
| swallow_code_v2 | `tokyotech-llm/swallow-code-v2` `stage5-auto-format/python/medium` | 6B | Apache-2.0; Qwen3-235B rewrites; The Stack v2 terms | HumanEval/MBPP |
| swallow_math_v2 | `tokyotech-llm/swallow-math-v2` `stage3-qa` + `stage3-textbook` | 6B | Apache-2.0; Qwen3-235B rewrites of FineMath (same content, new text) | GSM8K/MATH |
| nemo_stem_sft | `nvidia/Nemotron-Pretraining-Specialized-v1` `STEM-SFT` | 4B | CC-BY-4.0; R1-0528 / Qwen2.5-32B outputs (Qwen notice) | MMLU, ARC-C |
| nemo_mcq | Specialized-v1.1 and v1.2 `Multiple-Choice` | 2B | CC-BY-4.0 (some CC-BY-2.0); DeepSeek notice; **MMLU-aux-seeded, decontam mandatory** | MMLU format |
| nemo_code_concepts | Specialized-v1.1 `Code-Concepts` | 3B | CC-BY-4.0; gpt-oss outputs | HumanEval |
| nemo_math_textbooks | Specialized-v1 `Math-Textbooks` | 2B | CC-BY-4.0 | MATH, MMLU-STEM |
| nemo_rqa | Specialized-v1 `RQA` | 2B | CC-BY-4.0; Qwen3-235B-Thinking / gpt-oss | MMLU-Pro, BBH |
| nemo_synth_qa | `allenai/dolma3_dolmino_pool` `data/nemotron-synth-qa`, files not in mix-1125 | 4B | ODC-By (upstream Nemotron-CC terms; review) | BoolQ, MMLU |
| toucan | `Agent-Ark/Toucan-1.5M` | 3B (S3a <= 8k units + S3b) | Apache-2.0; Kimi-K2/Qwen3 outputs | tool calling |

- **Total:** ~32B new download (~130 GB of uint32 shards).
- **License notes:**
  - All sources are commercial-OK licenses. Several are outputs of Qwen/DeepSeek/Kimi models, whose terms allow this use.
  - **Excluded:**
    - gated NVIDIA sets (CC-Math, CC-v2, Pretraining-Code/SFT), unless the user signs the data agreement;
    - Llama-licensed SwallowCode/Math v1;
    - Gemini traces.
- **FLAN** (inside dolmino_qa) contains BoolQ, ARC and WinoGrande **train** splits. Those are kept and disclosed.
  Eval-split items are caught by the n-gram scan.

## 8. Decontamination

`data/decontam/evals.json` covers GSM8K, MATH, MMLU, HellaSwag, ARC, PIQA, WinoGrande, HumanEval and MBPP.

- **What to add:** **BoolQ (val), DROP, TriviaQA, NQ, BBH, AGIEval, CRUXEval, MMLU-Pro, MATH-500, AIME 24-26**
  (the base suite), plus the post-training list `decontam.py` already knows.
- **Coordination:** this is an edit to the shared `scripts/data/decontam.py` (`eval_items`).
- **When to rescan:** **before S2 launches**, on the idle cluster after mid1 ends (07:10-08:30 IST, 64-CPU jobs). A part's
  exclusion list cannot change inside a run (data-state digest), and changing it between S2 and S3a would shift skip
  offsets.
- **What to scan:** every part this plan reads (mid1-000 ~130B, new v2 parts, long sources). New parts appended later are
  scanned before they are appended.
- **Manifest:** one merged list, `data/decontam/exclude-v2.json`.

## 9. Eval plan

**At peak LR the benchmarks do not move.** mid1's 7-task macro was 0.636-0.647 over steps 1k-8.5k and val bpb went
0.638 -> 0.633. It jumped only after decay started (0.659, bpb 0.618 at step 9k). So S2 is judged by **probe decays**:

| When | What | Where |
|---|---|---|
| Before S2 | 8k smoke test; P0 probe: 3B tokens (~400 steps), 1-sqrt to 0, S3a mix, from pre_decay | spare 2 nodes (8 GPUs, ~1.6h) |
| S2 every 1k steps | trainer bench (7 tasks) + val bpb every 500 | in-trainer |
| S2 at 50B | P50 probe (same recipe) + base suite lite on the probe | spare nodes |
| **Gate at P50** | if P50 - P0 < 1 point on the base-suite macro and < 0.005 bpb, cut S2 to 60B and start S3a early | |
| End of S3a | base suite lite (GSM8K, MATH-500, EvalPlus, MMLU 5-shot, MMLU-Pro, BBH, DROP, TriviaQA/NQ, AGIEval, CRUXEval + 7 tasks) | spare nodes |
| S3b 75% | top-k sweep at 128k (k=256 vs 1024) -> `TOPK` for S4 | spare nodes |
| End of S3b | base suite lite + long-context eval (NIAH/RULER-style at 4k/32k) | |
| End of S4 | base suite **full** + long-context eval at 32k/64k/128k. **Gate:** <= 1 point drop on the 7-task bench vs end of S3b; NIAH single >= 90% at 128k | |

**Comparison points:** stage-1 final, mid1 final (Nov 7 07:30 IST) and Qwen3-1.7B/4B/8B-Base (published).

**Harness check (Evals thread):** score stage-1 final BoolQ with lm-eval's own sampler, to rule out a harness gap before
blaming the data. Qwen3's 86 is from lm-eval.

## 10. Data-prep commands

All run on the cluster as CPU side jobs (8 CPUs, 16 GB, one per node while training runs; up to 64 CPUs on idle nodes).
HF downloads stay well under 16 concurrent requests because downloads are a small share of each worker's time.

```bash
cd $OHARA_AR/plan_v2   # code snapshot in plan_v2/code (tokenize_range.py, prepare.py, sources.py)
X="-x worker-4,worker-12"   # nodes with other side jobs
# RUNNING since Nov 6 23:52 UTC (jobs 4371-4375): S2's general web
sbatch $X -J pv2-dclm1  tokenize_range.sbatch --source dclm --part v2-001 --start 840  --end 1000 --target 10e9 --workers 7
sbatch $X -J pv2-dclm2  tokenize_range.sbatch --source dclm --part v2-002 --start 1000 --end 1160 --target 10e9 --workers 7
sbatch $X -J pv2-dclm3  tokenize_range.sbatch --source dclm --part v2-003 --start 1160 --end 1320 --target 10e9 --workers 7
sbatch $X -J pv2-fwedu1 tokenize_range.sbatch --source fineweb_edu --part v2-001 --start 128 --end 149 --target 12e9 --workers 7
sbatch $X -J pv2-fwedu2 tokenize_range.sbatch --source fineweb_edu --part v2-002 --start 149 --end 170 --target 12e9 --workers 7
# AFTER APPROVAL: other stage-1 sources, fresh ranges (dedup of Dolma 3 copies is built in)
sbatch $X -J pv2-sedu  tokenize_range.sbatch --source stack_edu   --part v2-001 --start 294 --end 700 --target 12e9 --workers 7
sbatch $X -J pv2-cweb  tokenize_range.sbatch --source code_web    --part v2-001 --start 76  --end 140 --target 2e9 --workers 7
sbatch $X -J pv2-fmath tokenize_range.sbatch --source finemath    --part v2-001 --start 61  --end 75  --target 2.5e9 --workers 7
sbatch $X -J pv2-pdfs  tokenize_range.sbatch --source pdfs        --part v2-001 --start 638 --end 900 --target 3e9 --workers 7
sbatch $X -J pv2-pes2o tokenize_range.sbatch --source pes2o       --part v2-001 --start 15  --end 17  --target 2.3e9 --workers 2
sbatch $X -J pv2-books tokenize_range.sbatch --source books       --part v2-001 --start 23  --end 30  --target 1.2e9 --workers 7
sbatch $X -J pv2-sx    tokenize_range.sbatch --source stackexchange --part v2-001 --start 24 --end 28 --target 1e9 --workers 4
sbatch $X -J pv2-fwedu3 tokenize_range.sbatch --source fineweb_edu --part v2-003 --start 170 --end 180 --target 4e9 --workers 7
```

**To build after approval** (new code in `scripts/plan_v2/`; no shared files touched unless noted):

1. **Copies-dropped parts:** `arxiv_dedup`, `wiki_dedup`, `pdfs_dedup` from `mid1-000`, built with
   `prepare_long.py derive --min-tokens 1` (as for `stack_edu_dedup`).
2. **Dolmino category parts:** `dolmino_{qa,math,code,reason,web}` by symlinking `mid1-000` shards (`plan_v2/split_dolmino.py`).
   Plus ~10B more from ingredient 1's middle, restricted to those subsets (`tokenize_range.py --path-regex`, to add).
3. **New sources (§7):** `plan_v2/sources_v2.py` extends `SOURCES` in the snapshot only, so the shared `sources.py`
   is untouched. Each is tokenized with `tokenize_range.py`. Toucan is rendered as plain-text tool calls
   (`prepare_long.py agent` renderer: coordinate with the context-extension thread).
4. **synth_128k (~1.5B):** context-extension thread, `prepare_long.py synth` at 131,072 tokens.
5. **Long-shard split** (S3b vs S4 halves) and the manifest builder (`plan_v2/make_manifest.py`). It writes
   `data/v2-s2.json`, `v2-s3a.json`, `v2-s3b.json`, `v2-s4.json` with phases, part order, skips and the merged exclude
   list, and refuses overlapping shards across manifests.
6. **Decontam extension and rescan (§8):** shared `decontam.py`; coordinate.

**S2 launch** follows mid1's command (`runs/mid1/launch_command.sh`) with:
- `data.source=data/v2-s2.json`;
- `batch.seq_len=8192 batch.total_tokens=1e11 --batch-tokens 7340032`;
- 16 nodes;
- `checkpoint.init_from=runs/stage1/ckpt/step_00029669`;
- the §3 schedule flags;
- `runtime.precision=fp8_head`;
- `model.overrides.eos_token_id=151643`;
- `checkpoint.full_milestones` at 50% and 100%, needed for the probes and for S3a.

## 11. ETA (IST; 16 nodes for training, 2 for evals)

| Step | Duration | Window |
|---|---|---|
| mid1 ends / its evals | | Nov 7 07:10 / 07:30 |
| Decontam rescan, 8k smoke test, P0 probe start, manifests | ~1.5h | 07:15-08:45 |
| S2 (100B at ~4.1M tok/s, + 2-3 restarts to append parts) | ~7.3h | 08:45-16:00 |
| S3a (60B, bf16 head) | ~4.3h | 16:00-20:30 |
| S3b (30B at 32k; native ~55k tok/s/GPU est., CP fallback ~21k) | 2.5h (6.6h fallback) | 20:30-23:00 (or 03:00) |
| S4 (20B at 128k, ~20k tok/s/GPU) | ~4.5h | 23:00-03:30 Nov 8 (or 07:30) |
| Final evals | ~2h | by ~06:00 Nov 8 (~10:00 with fallbacks) |

**Data deadlines:**
- dclm's `mid1-000` (8.1B at 23%) lasts the first ~35B of S2 (~2.4h), so dclm v2-001 must be appended by ~11:00.
  The five running jobs (7 workers each, ~0.3M tok/s per worker) finish dclm's 30B and fineweb_edu's 24B in about
  2.5-3.5h, around 02:30-03:30 UTC.
- The other S2 sources' `mid1-000` parts last past 100B at S2 weights.
- New sources and the Dolmino categories must be ready by S3a (~16:00).
- synth_128k and the long-shard split by S4 (~23:00).

## 12. Open risks

- **8k / 32k native paths are untested on GB300.** There are gates and fallbacks (§4, stage2.md).
- **The stage-1 range estimate is approximate.** The 20% margin is 15-18B tokens on dclm/fineweb_edu. A wrong estimate
  would only repeat a few stage-1 documents.
- **BoolQ may be a harness gap, not a data gap** (§9 harness check).
- **The S2 probes cost ~3h of the 2 spare nodes and give a noisy signal** (1000-example subsets). The gate uses the base
  suite macro plus bpb, not single tasks.
- **Shared-file edits** (decontam evals, Toucan rendering, synth_128k) need the owners' sign-off before S2 launch / S3a.
