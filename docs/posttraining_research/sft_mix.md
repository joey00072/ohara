# Ohara-D28-A1B SFT: final mix, pipeline and launch

Date: 2026-11-07. This doc builds on [opus_sft_recipe.md](opus_sft_recipe.md), which covers the
recipe, template and hyperparameters. Here: the mix as actually built, how to rebuild it, how to
launch it, and what is validated. Incidents S6-S18 are in `docs/pretrain/INCIDENTS.md` on the
`research` branch.

## 1. What changed against the recipe

| Change | Why |
|---|---|
| General 11% -> 18% of tokens (code/math/agentic trimmed proportionally) | Broad benchmark coverage: chat (Arena-Hard, AlpacaEval), IF, knowledge (MMLU-Pro, GPQA via Science-v2), multilingual, safety |
| Multilingual added: Nemotron-SFT-Multilingual-v1 (STEM only), Aya (human, 32 languages), smoltalk2 multilingual | Multilingual-lite. Translated math and code are left out: translated AIME/LCB statements escape 13-gram decontam |
| Code supply added: rStar-Coder seed_sft, SYNTHETIC-1 code, Cascade-SFT-Stage-2 opc rows, OpenCodeInstruct, Magpie-Qwen2.5-Coder, Comp-Prog-v2 python_01 | Under the 16k thinking cap, the recipe's code sources supply 0.7B unique tokens against a 3B target (S17) |
| Removed: Math-Proofs-v3 (every trace >16k), Instruction-Hierarchy-v1 (RL rubrics only, no responses) | Unusable as SFT |
| Answer-length rule: 2x median for math, 3x for general, none for code | The 2x rule removed 0.94B of legitimate long code answers (S17) |
| Shortest-correct k: Comp-Prog Python 10, C++ 6, Math-v4 2, rStar/SYNTHETIC-1 4 | More verified samples per problem help small students. Selection still takes the shortest at or above p25 |
| Decontam eval set adds MMLU-Pro, HMMT 25/26, Arena-Hard v0.1+v2, AlpacaEval | Target benchmarks not covered before |

Kept from the recipe:
- native Qwen3 template, with `reasoning: off|low|medium|high` in the system prompt;
- hindsight effort labels from the kept trace length, with 10% of think samples untagged;
- ~5% budget-truncation samples;
- on/off pairs for IF/chat/safety;
- 16B token-passes: S1 = 85% in 32k rows, S2 = 15% in 128k rows (long data + 2/3 replay of S1);
- LR 0.1x stage-1 peak (n-gram tables 0.05x), 150 warmup steps, linear decay over the last 30%;
- averaging of the last 3 checkpoints.

## 2. Final mix (v2)

See §2.1. It is generated from `sft-prep/report.md` and `report-nolicensereview.md` on the
cluster. The v1 fallback (before the extra code sources) is in `sft-prep/v1/`.

### 2.1 Numbers

Built on 2026-11-07 (`sft-prep/report.md`). The stages are S1 = 13.6B token-passes in 32k rows and
S2 = 2.4B in 128k rows. "Unique" counts packed tokens; passes = token-passes / unique.

**By domain (both stages; replay is S1 data re-packed at 128k for S2):**

| Domain | Token-passes | Share | Target |
|---|---|---|---|
| Agentic (SWE, terminal, tool use) | 4.23B | 26.4% | 30% |
| Math | 3.49B | 21.8% | 26% |
| Code | 3.18B | 19.9% | 19% |
| General (chat, IF, science, multilingual, safety) | 2.44B | 15.3% | 18% |
| Long (S2) | 0.80B | 5.0% | 5% |
| Budget truncation | 0.26B | 1.6% | 2% |
| S2 replay of the S1 mix | 1.60B | 10.0% | - |

**S1 sources (`s1.json`).** R = needs license sign-off.

| Source | Unique | Token-passes | Passes |
|---|---|---|---|
| Nemotron-Math-v2 (gpt-oss low/med/high) | 2.33B | 2.05B | 0.88 |
| Open-SWE-Traces (Qwen3.8, resolved) | 0.53B | 1.42B | 2.67 |
| Nemotron-SFT-Math-v4 (V4-Pro) | 0.66B | 1.00B | 1.52 |
| IF-Chat-v3 (IF + LMArena/WildChat chat) | 0.50B | 0.74B | 1.48 |
| Comp-Prog-v2 Python (R1-0528) | 0.51B | 0.68B | 1.34 |
| Cascade-Stage-2 opc code (R1-0528) R | 0.29B | 0.52B | 1.80 |
| Science-v2 | 0.19B | 0.52B | 2.70 |
| Dolci-Think-Python R | 0.14B | 0.50B | 3.49 |
| rStar-Coder seed (QwQ, tests passed) | 0.25B | 0.48B | 1.89 |
| Math-v2 no-think | 0.28B | 0.44B | 1.58 |
| Terminal-Corpus | 0.50B | 0.44B | 0.87 |
| Agentic-v4 (tool calling, knowledge agent) | 0.50B | 0.44B | 0.87 |
| OpenCodeInstruct (no-think, tests passed) R | 0.35B | 0.35B | 1.00 |
| SWE-v3 | 0.46B | 0.35B | 0.75 |
| Dolci-Instruct (no-think) | 0.40B | 0.35B | 0.87 |
| Toucan SFT | 0.13B | 0.30B | 2.35 |
| Multilingual STEM (Nemotron, 6 languages) | 0.35B | 0.30B | 0.87 |
| SYNTHETIC-1 code (R1, tests passed) | 0.26B | 0.26B | 1.01 |
| OpenThoughts-Agent | 0.29B | 0.26B | 0.89 |
| UltraData-Agent | 0.30B | 0.26B | 0.86 |
| smoltalk2 chat R | 0.30B | 0.26B | 0.87 |
| Budget truncation | 0.17B | 0.26B | 1.52 |
| SWE-smith (Kwai) / OpenCode / CoderForge R | 0.17 / 0.21 / 0.11B | 0.17B each | 1.05 / 0.85 / 1.66 |
| Comp-Prog C++ / Dolci code no-think / Magpie-Coder R | 0.13 / 0.09 / 0.12B | 0.13B each | 1.04 / 1.45 / 1.06 |
| Dolci tool use R / smoltalk2 multilingual R | 0.15 / 0.15B | 0.13B each | 0.87 |
| Safety-v2 | 0.09B | 0.09B | 0.96 |
| SWE-v3.5, Aya, Agentic-v2 search, SWE-rebench (≤32k part) | ≤0.013B each | 0.03-0.04B each | 3.49 |

**S2 (`s2.json`)** is 1.60B of replay plus 0.80B of long data (≤128k), at 0.17 passes over a 4.7B
pool:
- SWE-v3 1.83B unique;
- UltraData 1.27B;
- Open-SWE 0.30B;
- CoderForge 0.27B;
- Long-Context-Transduction 0.24B;
- Agentic-v4 0.23B;
- SWE-rebench 0.19B;
- LongAlign 0.13B;
- smaller pools.

Agentic-v2 search and OpenThoughts-Agent fall below the loader's 1/4096 floor in S2 and are dropped
there.

**Without the license-review sources** (`*-nolicensereview.json`), the domain token-passes are the
same, but each domain's share falls to its fill source:
- Comp-Prog Python becomes 2.18B (4.3 passes);
- Open-SWE 1.73B (3.2);
- IF-Chat 1.13B (2.3).

Signing off Cascade, OpenCodeInstruct and Dolci-Think-Python gives the best code mix.

**Thinking modes and effort:**
- Think-mode samples carry hindsight `low|medium|high` tags; 10% are untagged.
- Agentic traces are mostly `low` (short per-step thinking), and the OpenHands/OpenCode-style teachers
  are `off`.
- No-think: Dolci-Instruct, smoltalk2 chat, Math-v2 no-think, OpenCodeInstruct, Magpie, Toucan, and
  half the IF/safety prompts as on/off pairs.

**Decontamination:** 8,771 conversations (45.8M tokens) removed by the 13-gram rule on rendered
conversations, the user-turn rule on competition math, and exact prompts. The largest hits were MATH
1,297, SWE-bench Verified 951, LiveCodeBench (window from 2025-02-01) 907, IFEval 404, Arena-Hard 267,
HumanEval+ 212 and MATH-500 203. Each removed conversation also drops its whole prompt group.

### 2.2 Sources that need license sign-off (`review=True`)

`prep.py manifest --exclude-license-review` builds `s1-nolicensereview.json` / `s2-nolicensereview.json`
without them. Their token share moves to the domain's fill source, capped at 4 passes.

| Source | Issue |
|---|---|
| allenai/Dolci-Think-SFT-Python, allenai/Dolci-Instruct-SFT-Tool-Use | License field unset on the card |
| HuggingFaceTB/smoltalk2 (chat, multilingual, LongAlign subsets) | License unset (per-subset) |
| togethercomputer/CoderForge-Preview | License and teacher not stated |
| nvidia/Nemotron-Cascade-SFT-Stage-2 (opc-sft-stage2 rows) | CC-BY-4.0 and R1-0528 responses, but part of the prompts come from GPT-written Magicoder sets |
| nvidia/OpenCodeInstruct | CC-BY-4.0 and Qwen2.5-Coder responses, but its seeds include OSS-Instruct (GPT-written) prompts |
| Magpie-Align/Magpie-Qwen2.5-Coder-Pro-300K-v0.1 | Qwen "other" license |

Excluded outright (`sft_sources.EXCLUDED`):
- closed-model teachers;
- tau-bench / BFCL lineage (APIGen-MT, ToolScale, xLAM, Hermes FC);
- Math-Proofs-v3;
- Instruction-Hierarchy-v1.

## 3. Pipeline (all CPU side jobs, at most 16G / 8 CPUs; never Python on the login pod)

Work dir `R=/data/users/shubham/ohara-ar/sft-prep`. The source tree is `R/src`, synced from the
workstation. `scripts/sft/submit.sh` freezes a copy per job under `R/code/` and submits
`scripts/sft/sft.sbatch`.

```bash
cd $R/src
S=scripts/sft/submit.sh
bash $S -J sft-dl  -c 4 --mem=8G  -- download --raw $R/raw --workers 2            # <= 8 HF requests
bash $S -J sft-evals -c 4 --mem=12G -- decon evals --root $R/tokenizer --out $R/decontam --suite sft --lcb-start 2025-02-01
bash $S -J sft-units -c 2 --mem=4G  -- prep units --root $R --refresh
bash $S -J sft-norm --array=0-5%6 -c 8 --mem=16G -- prep norm --root $R --task {task} --workers 2
bash $S -J sft-select -c 4 --mem=16G -- prep select --root $R                    # peak ~15.3 GB (SFT_TRACE_MEM=1)
rm -rf $R/render; bash $S -J sft-render --array=0-7%8 -c 8 --mem=16G -- prep render --root $R --task {task} --workers 3
bash $S -J sft-pack -c 4 --mem=16G -- prep pack --root $R                        # ~1h45
bash $S -J sft-manifest -c 2 --mem=8G -- prep manifest --root $R [--exclude-license-review]
bash $S -J sft-validate -c 4 --mem=12G -- validate_shards --manifest $R/s1.json --tokenizer $R/tokenizer
```

What each step does:
- **download:** pinned revisions in `raw/<src>/files.json`. Head-sampled JSONL is refetched when a
  source's `max_bytes` grows.
- **norm:** source adapters normalize to OpenAI/Qwen3 messages with native tool calls. Filters:
  structure, control tokens, thinking caps (low 1.5k / medium 6k / high 16k / chat 2k / agent step
  2k), repeated 20-grams, restarts, teacher truncation, answer caps, >128k.
- **select:**
  - exact-response dedup;
  - cross-source MinHash dedup;
  - exact eval-prompt decontam;
  - difficulty-adaptive effort;
  - answer-length rule;
  - shortest-correct selection;
  - stage routing;
  - budget truncation;
  - quotas;
  - S2 replay;
  - hindsight tags.
- **render:** Qwen3 template, ids + mask; 13-gram scan of the rendered conversation, plus the
  user-turn rule for competition math.
- **pack:** drops 13-gram-contaminated conversations and their whole prompt group, then best-fit
  packs whole conversations into 32k / 128k rows, EOS-separated and padded with EOS (mask 0).
- **manifest:** weights per source from targets and supply (at most 4 passes), with streams below
  2/4096 dropped (the loader limit), plus `stage_tokens`. Writes `report.md`.

## 4. Launch (do not run until ctx256k is done and the smoke test passes)

1. **Smoke test.** On one node, after mid1 and the ctx runs free the cluster. Follow
   `runs/sft_smoke/README.md` / `scripts/sft/runs/smoke/smoke.sbatch`. It checks:
   - init_from and special-token init;
   - document mask;
   - S1 graphs path and S2 CP=1 128k path, with memory;
   - resume;
   - averaging and export.
2. **Refresh code** in the run dirs right before the start (the trainer imports from `code/`):
   ```bash
   O=/data/users/shubham/ohara-ar
   # sync the workstation tree to $O/sft-prep/src first, then:
   for r in sft_s1 sft_s2; do rm -rf $O/runs/$r/code && cp -a $O/sft-prep/src $O/runs/$r/code; done
   ```
3. **Arm the chain** (bash + jq + one stdlib `python3 -I`; safe on login-1). It waits for
   ctx256k's DONE + 100pct full checkpoint, then:
   - writes `runs/sft-chain/plan.env` (`plan_steps.py` from the manifests' `stage_tokens`);
   - starts sft_s1, then sft_s2;
   - submits the CPU averaging job.
   ```bash
   setsid nohup bash $O/runs/sft-chain/chain.sh >> $O/runs/sft-chain/chain.log 2>&1 < /dev/null &
   # dry run first: DRY=1 bash $O/runs/sft-chain/chain.sh
   ```
   To train without the review sources, arm it with
   `S1_MANIFEST=$O/sft-prep/s1-nolicensereview.json S2_MANIFEST=$O/sft-prep/s2-nolicensereview.json`
   before `setsid`. `chain.sh` exports both. `start.sh` and `launch_command.sh` read them (default
   `sft-prep/s1.json` / `s2.json`), and each run records its choice in `runs/<run>/MANIFEST` so that
   later restarts keep the same data.
4. **What each run does** (`runs/sft_s{1,2}/launch_command.sh`):
   - `examples/pretrain_hybrid.py --preset sft_s1|sft_s2`;
   - `sft.enabled`, document mask, `eos_token_id=151643`;
   - P-layer top-k from `runs/ctx256k/TOPK`;
   - LR `schedule.lr_scale=0.1` (n-gram 0.05) on one global schedule across S1+S2 (`step_offset`);
   - weights checkpoints every 250 steps; full checkpoints at pre_decay and 100pct;
   - the HF pusher: `MODEL_REPO=joey00072/ohara-d28-a1b-sft STATE_REPO= PIN=` (weights only, no
     state repo, no pinned milestones).
5. **Plan for the 16B token-passes** at 72 x 32k rows/step in S1 and 16 x 128k in S2:

   | | Steps |
   |---|---|
   | S1 | 5,764 |
   | S2 | 1,144 |
   | Total (global, in S1 steps) | 6,781 |

   Warmup is 150 steps. The decay starts at global step 4,747 (70%), inside S1, and S2 decays to 0.
6. After sft_s2: `runs/sft_s2/avg/last3` is the uniform average of the last 3 checkpoints. Evals
   use `ohara/serve.py` + `scripts/eval/run_suite.py` (Evals thread).

## 5. Validated

- `uv run pytest` passes; see the final report for counts. SFT tests:
  - **Template:** `tests/test_qwen3_chat.py` (byte-identical to HF's Qwen3 template with tools; mask
    golden cases);
  - **Data pipeline:** `tests/test_sft_prep.py`:
    - adapters and filters;
    - numpy dedup against the pandas reference;
    - full units -> manifest pipeline;
    - loader-level shard validation;
    - decontam rules;
  - **Training:** `tests/test_sft_train.py` (loader masks/resume, global-token loss, LR slices,
    special-token init on FSDP, averaging, 2-rank CPU S1 -> resume -> S2);
  - **Model and serving:** `tests/test_document_mask.py`, `tests/test_decode.py`, `tests/test_serve.py`.
- On the cluster, v2 shards pass `validate_shards.py` through the training loader, with 0 problems
  each:

  | Manifest | Rows | Conversations | Supervised |
  |---|---|---|---|
  | `s1.json` | 120 | 1,790 | 70% |
  | `s1-nolicensereview` | 120 | 1,312 | 72% |
  | `s2.json` | 12 x 128k | 91 | 47% |
  | `s2-nolicensereview` | 12 x 128k | 88 | 49% |

  The v1 fallback (`sft-prep/v1/`) passes too.
  - A decoded row was checked by eye: `reasoning: off` system line, masked empty-think prefill,
    supervised answer + `<|im_end|>`.
- Decontamination in v1 removed about 7.5k conversations, with per-benchmark counts in `report.md`.

**Not validated (needs GPUs):**
- the document-mask Triton kernels on GB300 (the CPU reference path is tested);
- S1/S2 throughput and memory;
- real-checkpoint special-token init.

All three are covered by the smoke test.

**Serving fix (E7, 2026-11-07):** batched KV-cache decode (B>1) was wrong on GB300. `decode.py`
handed the mHC Triton kernels a strided view, so rows 1.. read shifted memory. This is fixed, with a
CPU regression test, and confirmed on GPU (`scripts/sft/smoke/diag_decode_gpu.py`, job 4564: all rows
at bf16 noise). `ohara.serve` also selects its CUDA device in the engine thread (E5). Training is
unaffected.

**Known issue, serving:** on GB300, `ohara/kernels/rope.py` `_norm_rotary` declares the shapes and
strides as `tl.constexpr`, so a plain `ohara.serve` engine recompiles (about 8 s) for every new prefill
or log-likelihood width (INCIDENTS E4). Build engines through `scripts/eval/posttrain/engines.py`,
which patches the kernel and buckets widths, until the runtime-int kernel is upstreamed into
`rope.py`. That change belongs to the owner of `ohara/kernels` and needs a GPU A/B check.
