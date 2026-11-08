# Ohara mid-training base mix (everything except agentic/reasoning)

Date: 2026-11-05. Scope: the 4k mid-training branch from the stage-1 `pre_decay` state, 50B or 100B
tokens with a WSD decay, followed by the 32k-256k context extension. The agentic, tool-use and
long-reasoning slice is owned by [codex_agentic_reasoning.md](codex_agentic_reasoning.md). This
document reserves a fixed slot for that slice and designs everything else. Open, ungated data only,
as in stage 1. Nothing in the repo was changed except this file.

**Evidence labels:**
- **[V]**: verified today with `HfApi.dataset_info`, the repo tree, or by reading samples. Applies to the
  id, license field, gating flag, directory layout and file sizes.
- **[C]**: a token count from the dataset card. Cards use other tokenizers (Llama-3, Dolma-2, Mistral,
  GPT-2). For English these are within about ±10% of Qwen3.
- **[S]**: read from a small sample I downloaded. Samples are under
  `/mnt/HC_Volume_106662354/home/joey/scratch/opus_mid/`.
- **[P]**: a number from the cited paper. A research pass read it from the arXiv HTML; spot-check it
  before quoting externally.
- **[E]**: my estimate or recollection.

## 0. Recommendation in one table (100B)

The 100B run has two phases, 60B constant LR (M) then 40B decay to 0 (D). Full per-source tables are
in section 3.

| Slice | Tokens | Share | Main sources |
|---|---|---|---|
| General replay (stage-1 sources, unseen tail) | 31.3B | 31% | DCLM, FineWeb-Edu, PDFs, arXiv, peS2o, wiki, books, StackExchange |
| New general high-quality text | 11.7B | 12% | Dolma 3 CC-HQ (top quality vigintiles), STEM crawl, HQ PDFs, Nemotron Wiki-Rewrite, open textbooks |
| QA / knowledge / task format | 13.6B | 14% | Nemotron Diverse-QA (Dolmino copy), Wiki-to-RCQA, Reddit flashcards, Nemotron MCQ and Fact-Seeking, FLAN with eval tasks removed, Tulu-3 SFT as plain text, Nemotron STEM-SFT |
| Math | 13.6B | 14% | FineMath-4+/3+, MegaMath-web-pro, CraneMath, Dolmino synth math, Nemotron Math-Textbooks, MegaMath text-code |
| Code | 14.8B | 15% | Stack-Edu, CraneCode, Stack-Edu FIM, Nemotron Code-Concepts, OpenCoder annealing, code-web |
| **Agentic/reasoning slot** | **15.0B** | **15%** | Owned by `codex_agentic_reasoning.md` |

**Where the data comes from:**
- About 45B tokens are already tokenized: the stage-1 sources' tail, which `pre_decay` never saw.
- About 41B tokens are new downloads (about 180 GB of uint32 shards).
- 15B is the slot.

**Pre-run steps (all cheap):**
- Score the existing checkpoints on the full suite (§6.1).
- Make two code changes:
  - filters in `prepare.py`;
  - a loader resume fix for added sources, since the current loader rejects them (§7.4).
- Run 4B-token screening anneals from `pre_decay` (§6).

## 1. Repo facts that change the design

Each was checked in code or on the Hub.

1. **The stage-1 "Dolmino" was the OLMo 3 mix, not `dolmino-mix-1124`.**
   - `sources.py` reads `allenai/dolma3_dolmino_mix-100B-1125`, `ingredient1-*`: a shuffled file
     subset, about 14B tokens.
   - Ingredient 1 contains:
     - QA synth: Nemotron synth QA, Wiki-to-RCQA, Reddit flashcards;
     - FLAN and Tulu-3 SFT;
     - CraneMath, CraneCode and Stack-Edu FIM;
     - thinking traces: general reasoning mix, OMR rewrites, meta-reasoning.
   - So stage 1 already saw a little of almost every category proposed here. **[V]**
2. **`pre_decay` is step 29,669, not 29.5k.**
   - 29,669 × 1,728 sequences = 51,268,032 sequences.
   - The decay phase starts at block-rounded sequence 51,265,536.
   - So the saved data state already contains **two phases**: STAGE1, then DECAY with 2,496
     sequences consumed (about 10M tokens).
   - A mid-train manifest must keep both phases bit-identical and start the new phases after them
     (§7.4). **[V]** (`ohara/pretrain/data.py`, `state_dict`/`load_state_dict`)
3. **Fresh data is already on disk.**
   - From `pre_decay`'s point of view, everything the stage-1 decay read is unseen.
   - The stage-1 tokenized sources hold about **99B tokens past the stable-phase position**: DCLM 20.7B,
     FineWeb-Edu 21.1B, Stack-Edu 14.3B, Dolmino 13.9B, PDFs 5.0B, FineMath 4.0B, MegaMath 3.4B,
     FineMath-4+ 3.2B, and about 3B each for arXiv, peS2o and StackExchange.
   - Estimate method: `needed(s) - 210B × STAGE1[s]`, from `sources.py`. **[E]** from the code.
   - Replay costs no new tokenization.
4. **FLAN in Dolmino contains training splits of our new eval targets.**
   - I read the head of all 209 FLAN files in ingredient 1. Task names include `drop:2.0.0`,
     `natural_questions_open:1.0.0`, `trivia_qa/rc:1.1.0`, `lambada:1.0.0`, NIv2 DROP tasks
     (026/027/028), `squad/v1.1`/`v2.0`, `super_glue/multirc` and `record`.
   - No `bool_q`, `ai2_arc`, `piqa`, `hellaswag` or `winogrande` names appeared, consistent with OLMo's
     FLAN decontamination for their own suite. **[S]**
   - DROP, NQ and TriviaQA scores after stage 1 are therefore not held-out-clean.
   - LAMBADA is a test-only benchmark, so a FLAN `lambada` task is a direct risk for `lambada_openai`
     in CORE. **[E]** Verify with the decontam scan.
5. **A GSM8K test file ships in the Dolmino math bundle.**
   - `ingredient{1,2}-dolmino-math/dolmino_math_gsm8k_socratic_test_0.jsonl.jsonl.zst` holds 1 document,
     a real GSM8K test item ("John arm wrestles 20 people..."). **[V][S]**
   - Our 13-gram GSM8K decontam catches it. Still, filter it by filename at listing time: this is how
     Marin's 32B Bison cooldown got contaminated.
6. **Stage-1 n-gram resets fired on the word "slash".**
   - Token 50256 decodes to `'slash'` in the Qwen3 vocabulary **[V]**. The n-gram module
     (`ohara/models/qwen38/ngram.py`) treats `eos_token_id` as a document start.
   - So stage 1 reset hashes after every "slash" token and never at real document boundaries. §7.2
     covers the fix.
7. **FIM sentinels already map to real Qwen3 tokens.**
   - Dolmino Stack-Edu FIM docs use the literal strings `<|fim_prefix|>`, `<|fim_suffix|>` and
     `<|fim_middle|>`, in about 50% of documents. **[S]**
   - In Qwen3 these are added but non-special tokens (151659-151661). They encode to single ids even
     with `encode_special_tokens=True` **[V]**. The same holds for `<think>`, `</think>` and
     `<tool_call>`.
   - `<|im_start|>`/`<|im_end|>` are special. `prepare.py` would split them into text pieces, which is
     the right default for this stage (§7.3).

## 2. Weakness diagnosis

**What we measured:**
- Strong common-sense and cloze-style multiple choice: HellaSwag +11.7 and PIQA +4.5 vs Qwen3-1.7B-Base.
- Weak BoolQ: -11 vs Qwen3-1.7B-Base, and BoolQ is not decontaminated.
- MMLU-cloze 0.473.
- Generation tasks (GSM8K, MATH, HumanEval, DROP, NQ/TriviaQA, BBH) and MMLU 5-shot were never run.

**Reference points** for Qwen3-1.7B-Base, from the Qwen3 report as I recall it **[E]**: MMLU about 62.6,
MMLU-Pro about 36.8, GSM8K about 75, MATH about 43, EvalPlus about 53, BBH about 54. These come from
36T tokens with a 5T STEM/code/reasoning "stage 2".

**What the data implies:**
- About 61% web, 8% math (about 17B stable + 10B decay math tokens) and 15% code.
- No deliberate QA/instruction data, except about 2% FLAN/Tulu inside the 15% Dolmino decay share.
- A 1B-active model with 24B total parameters has plenty of memory capacity. Our wiki/STEM bpb already
  beats Qwen3-4B.
- The gaps should therefore be **skills and formats, not raw knowledge**. **[E]**

| Weakness (expected or measured) | Why a web-heavy 300B-token model has it | Data that fixes it | Evidence |
|---|---|---|---|
| **MMLU 5-shot / MMLU-Pro** (knowledge in MC format; the cloze score 0.473 suggests the knowledge is partly there) | Few explicit question-option-answer patterns in web text. MC "letter" format is learned late. | QA rewrites of HQ web (Nemotron Diverse-QA), MC-format synthetic QA (Reddit flashcards, Nemotron MCQ), textbooks/wiki rewrites, a little FLAN. Not more raw HQ text. | **OLMo 3** [P]: flashcards microanneal MMLU 55.6→58.8. **Nemotron-CC** [P]: HQ+synthetic 8B at 1T reaches MMLU 59.0 vs DCLM 53.4. **Marin 8B** retro [V, `ref/marin/docs/reports/marin-8b-retro.md`]: oversampling "HQ" sources (arXiv, wiki) alone *did not* improve tasks; 70% PT / 15% FLAN / 15% HQ was best and 30% FLAN alone underperformed. **Nemotron Nano 2** [P]: 5% reasoning-SFT in a 100B blend raised MMLU-Pro 44.2→56.4. **Blakeney et al. 2024** [P]: domain upsampling in the last 10-20% gave up to +6.9 MMLU. |
| **BoolQ / DROP / reading comprehension** (BoolQ measured weak; DROP untested) | Passage→question→short-answer structure is rare in web text. DROP also needs arithmetic over a passage. | Passage-grounded QA: Wiki-to-RCQA, Diverse-QA, FLAN RC (with eval tasks removed), SQuAD/QuoRef/ROPES-style train data, plus math for DROP's counting and arithmetic. | **OLMo 2** [P]: mid-training took DROP 40.7→60.8 (7B) and 49.6→70.7 (13B); with GSM8K, the largest movers. **OLMo 3** [P]: Wiki-to-RCQA about +2 GenQA; over 60k DROP train examples removed from FLAN in decontam. **Instruction Pre-Training** [P]: BoolQ +2 to +4.5 at 0.5-1.3B. **Our stage 1:** BoolQ +6 in the first 331 decay steps, coinciding with Dolmino FLAN (OHARA.md §7). |
| **GSM8K / MATH** (untested; expect weak) | Only about 27B math tokens, mostly web math with no worked solutions in Q→A form. | Worked-solution synthetic math (CraneMath, Dolmino-1 math/TinyGSM-MIND, MIND-style dialogues), FineMath-4+, MegaMath web-pro, textbook-style math. Small sets work; 2-4x repeats are fine. | **OLMo 2** [P]: 1.7B-token 10/90 math anneal took GSM* 28.5→61; GSM8K 24→67.5 over mid-training. **OLMo 3** [P]: CraneMath 5.6B gave +27.4 GSM8K, +18.5 MATH; Dolmino-1 math +38.2 GSM8K. **Llama 3** [P]: annealing on small HQ code/math gave 8B +24% GSM8K, +6.4% MATH. **Nemotron-CC-Math** [P][C]: 4+ subset vs FineMath-4+, MATH 40.6 vs 35.8. **Marin 32B** [V, retro]: swapping Dolmino math for MegaMath took GSM8K 54.7→69.1, MATH 10.4→15.3. **SmolLM2** [P]: FineMath-4+ about 2x GSM8K and 6x MATH vs InfiMM. |
| **HumanEval / MBPP** (untested) | Stack-Edu is 13-15% of tokens, but there are few docstring→implementation pairs or self-contained exercises. | Synthetic Python (CraneCode, Nemotron Code-Concepts with doctest-style functions), OpenCoder algorithmic/QA annealing corpus, Stack-Edu (continued), FIM. | **OLMo 3** [P]: CraneCode +13.5 HumanEval at 12.5B tokens. **OpenCoder** annealing corpus was designed for this stage. **SmolLM2** [P]: Stack-Edu beats StarCoder2Data on MultiPL-E (Python 20.7→25.6). **Marin Mantis** [V]: HumanEval 29.3→42.7 after the code/math mix change. |
| **TriviaQA / NQ** (closed-book factual recall; untested) | Usually fine for a 24B-total model on web data. The risk is answer *format* (short span, no rambling). | Fact-seeking QA (Nemotron Fact-Seeking, from FineWiki), Wiki rewrites, Diverse-QA. Not NQ/TriviaQA train splits, which would make the evals non-held-out. | **Nemotron 3 Ultra** card [V]: Fact-Seeking raised a SimpleQA proxy from 40.2 to 50.2 on a Nano 3 checkpoint. OLMo 2 mid-training NQ 29.0→36.9 [P]. |
| **Instruction / task format** (few-shot templates, "Answer:" conventions, later SFT-ability) | No instruction data. | Small amounts of FLAN (filtered), Tulu-3 SFT as plain text, STEM-SFT. Keep it **≤6%** in total: Marin found 30% FLAN hurt, and OLMo 2 found instruction data lowered GSM* 52.0→46.5 [P]. | OLMo 3 uses 6.1% instruction data (5B FLAN + 1.1B Tulu) [P][V]. Marin Spoonbill added Tulu 0.3% + FLAN 1% for SFT-ability [V]. SmolLM3 added instruction/reasoning data in the decay [P]. |
| **Forgetting** (HellaSwag, PIQA, WinoGrande, ARC: our strengths) | Mid-training mixes far from the pretraining distribution regress these. | 30-40% general replay, with the strengths' sources (DCLM, FineWeb-Edu) at the largest weights. | **Marin**: "HQ"-heavy microanneals lost few-shot ability because web contains MC-like data; Starling/Mantis used 70% Nemotron-CC. **OLMo 3** about 32% web+PDF [P]. **SmolLM2** stage 4: 58% web [P]. |

**Programs not cited above:**
- **Qwen3** stage 2 (about 5T tokens shifted to STEM, code, reasoning and synthetic data [P]) and
  **MiMo-7B** (stage 2 about 70% math and code; stage 3 adds about 10% synthetic reasoning responses
  [P]) show the same direction at much larger scale.
- **DeepSeekMath** [P] showed corpus quality dominates: GSM8K 23.8 vs 11.5 for OWM at 1.3B/150B, and
  arXiv-only training was ineffective.
- **Taken together**: the "HQ text" lever (arXiv, peS2o, wiki) is the weakest for benchmarks. QA-formatted
  and worked-solution data is the strongest. Instruction data helps in small doses.

## 3. Mix tables

**Conventions:**
- **Status** is **T** for tokenized (a stage-1 source reading its unseen tail; no new prep) or **N**
  for new.
- **Pool** is tokens available: for T, the unseen tail at `pre_decay`; for N, the pool we would
  tokenize from.
- **Epochs** = tokens / pool. Everything is ≤1 except where noted, so this mid-train **does not repeat
  stage-1 data** except stage-1 wiki (tail 0.43B; 0.5B used means about 0.07B of stable-phase wiki is
  read again).
- **FineMath-4+ caveat:** it is a subset of FineMath-3+, and stable consumed about 31% of 3+. About 30%
  of the 4+ documents were therefore already seen once.
- **Category totals** are 100B: replay 31.3 / new HQ 11.7 / QA 13.6 / math 13.6 / code 14.8 / slot 15.

### 3.1 100B (M = 60B constant LR, D = 40B decay to 0)

| Source | Status | Pool | M % | D % | Tokens | Epochs | Why |
|---|---|---|---|---|---|---|---|
| dclm | T | 20.7B | 13.5 | 8.5 | 11.5B | 0.56 | Main replay; keeps HellaSwag/PIQA strengths; lowered in D |
| fineweb_edu | T | 21.1B | 14 | 9 | 12.0B | 0.57 | Replay; edu-filtered web also supports MMLU |
| pdfs (olmOCR) | T | 4.95B | 2.5 | 2 | 2.3B | 0.46 | Replay of academic PDFs |
| arxiv | T | 3.0B | 1.5 | 1.5 | 1.5B | 0.50 | Replay; also long-context precursor |
| pes2o | T | 2.97B | 1 | 1 | 1.0B | 0.34 | Replay |
| wiki | T | 0.43B | 0.5 | 0.5 | 0.5B | 1.16 (tail) | Replay; pool nearly exhausted, Wiki-Rewrite supplements |
| books | T | 1.98B | 1 | 1 | 1.0B | 0.51 | Replay; long-range structure |
| stackexchange | T | 2.97B | 1.5 | 1.5 | 1.5B | 0.51 | Natural Q→A |
| dolmino_cc_hq | N | 22.7B | 8 | 5 | 6.8B | 0.30 | OLMo 3's top-quality CC vigintiles (19-20), topic-stratified: HQ web distinct from DCLM-baseline |
| dolmino_stem_web | N | 5.0B | 1.5 | 1.5 | 1.5B | 0.30 | STEM-heavy crawl (OLMo 3) |
| dolmino_pdfs_hq | N | 6.7B | 1.5 | 2 | 1.7B | 0.25 | HQ olmOCR science PDFs (8-32k docs) |
| nemo_wiki_rewrite | N | 7.9B | 1 | 1.5 | 1.2B | 0.15 | LLM-cleaned Wikipedia with tables: knowledge, clean format |
| open_textbooks | N | ~3B | 0.5 | 0.5 | 0.5B | 0.17 | LibreTexts, OER Commons, Pressbooks, OpenStax, DOAB (Common Pile) |
| dolmino_synth_qa | N | 4.7B (pool 487B) | 3 | 4.5 | 3.6B | 0.77 | Nemotron Diverse-QA style: doc + QA pairs (ungated copy) |
| dolmino_rcqa | N | 3.0B | 1 | 2 | 1.4B | 0.47 | Passage→question→answer; BoolQ/DROP format |
| dolmino_flashcards | N | 3.9B | 1 | 2 | 1.4B | 0.36 | MC-format QA; MMLU format |
| nemo_mcq | N | 7.7B | 1 | 2 | 1.4B | 0.18 | Specialized v1.1 + v1.2 Multiple-Choice (MMLU-aux-seeded); decon required |
| nemo_fact_seeking | N | 35.0B | 1 | 2.5 | 1.6B | 0.05 | Short factual QA from FineWiki; TriviaQA/NQ format without their data |
| dolmino_flan_f | N | ~4B | 1.5 | 2.5 | 1.9B | 0.47 | FLAN with eval-task names removed (§5) |
| dolmino_tulu_sft | N | 1.0B | 0.5 | 1.5 | 0.9B | 0.90 | Tulu-3 SFT rendered as plain text by OLMo 3 |
| nemo_stem_sft | N | 82.5B | 1 | 2 | 1.4B | 0.02 | Short STEM Q→A (R1-0528 / Qwen2.5-32B answers) |
| finemath | T | 4.02B | 1.5 | 1 | 1.3B | 0.32 | Web math |
| finemath_4plus | T | 3.24B | 1.5 | 2.5 | 1.9B | 0.59 | Best web math (see caveat) |
| megamath_web_pro | T | 3.43B | 2 | 2.5 | 2.2B | 0.64 | LLM-refined web math |
| dolmino_cranemath | N | 5.6B | 2 | 3.5 | 2.6B | 0.46 | Worked solutions; strongest OLMo 3 math microanneal |
| dolmino_math | N | 10.7B | 1.5 | 2 | 1.7B | 0.16 | TinyGSM-MIND, MathCoder2 synth, Tulu math, MetaMath; drop `*_test*` files |
| nemo_math_textbooks | N | 25.1B | 2 | 2.5 | 2.2B | 0.09 | Textbook sections generated from Nemotron-CC-Math 4+ (ungated substitute for CC-Math) |
| megamath_text_code | N | 50.3B | 1 | 1 | 1.0B | 0.02 | Interleaved text+code math (Marin Mantis used it) |
| dolmino_megamatt | N | 2.8B | 0.5 | 1 | 0.7B | 0.25 | MegaMatt + TinyMATH (MIND/PoT) |
| stack_edu | T | 14.26B | 7 | 6 | 6.6B | 0.46 | Code replay |
| code_web | T | 1.98B | 1 | 1 | 1.0B | 0.51 | Code-related web pages |
| dolmino_cranecode | N | 10.0B | 3.5 | 3.5 | 3.5B | 0.35 | Synthetic Python; HumanEval driver |
| dolmino_fim | N | 10.0B | 1.5 | 1.5 | 1.5B | 0.15 | Stack-Edu with FIM (keeps infill ability) |
| nemo_code_concepts | N | 7.3B | 1 | 1.5 | 1.2B | 0.16 | Function + docstring + doctest problems (HumanEval shape); decon |
| opc_annealing | N | ~6B | 1 | 1 | 1.0B | 0.17 | OpenCoder algorithmic corpus, synthetic QA, snippets |
| **AGENTIC_REASONING** (slot) | — | — | **15** | **15** | **15.0B** | — | Split by `codex_agentic_reasoning.md` |
| **Total** | | | 100 | 100 | 100B | | |

**Shape of D vs M.** D lowers web replay (27.5→17.5% for DCLM+FineWeb-Edu) and raises QA (10→19%) and
math (12→16%). Two reasons:
- Data seen at the end of a WSD decay has the largest effect on final benchmarks (Blakeney et al.:
  best in the last 10-20%).
- OLMo/Marin/SmolLM all sharpen toward QA, math and code at the end.

**Consumption:** about 45B tokens from tokenized stage-1 sources and about 41B new, plus the 15B slot.

### 3.2 50B (M = 30B constant, D = 20B decay)

Same design with fewer, larger sources. Seven sources are dropped (stem_web, wiki_rewrite,
open_textbooks, megamath_text_code, megamatt, opc_annealing, stem_sft) because prep overhead
outweighs a 0.3-0.5B allocation. New downloads come to about 18B.

| Source | Status | M % | D % | Tokens | Epochs (pool as 3.1) |
|---|---|---|---|---|---|
| dclm | T | 14 | 10 | 6.2B | 0.30 |
| fineweb_edu | T | 14 | 10 | 6.2B | 0.29 |
| pdfs | T | 3 | 2.5 | 1.4B | 0.28 |
| arxiv | T | 1.5 | 1.5 | 0.75B | 0.25 |
| pes2o | T | 1 | 1 | 0.5B | 0.17 |
| wiki | T | 0.5 | 0.5 | 0.25B | 0.58 |
| books | T | 1 | 1 | 0.5B | 0.25 |
| stackexchange | T | 2 | 2 | 1.0B | 0.34 |
| dolmino_cc_hq | N | 10 | 6 | 4.2B | 0.19 |
| dolmino_pdfs_hq | N | 1.5 | 2 | 0.85B | 0.13 |
| dolmino_synth_qa | N | 4 | 5 | 2.2B | 0.47 |
| dolmino_rcqa | N | 1 | 2 | 0.7B | 0.23 |
| dolmino_flashcards | N | 1 | 2 | 0.7B | 0.18 |
| nemo_mcq | N | 1 | 2 | 0.7B | 0.09 |
| nemo_fact_seeking | N | 1 | 2.5 | 0.8B | 0.02 |
| dolmino_flan_f | N | 1.5 | 3 | 1.05B | 0.26 |
| dolmino_tulu_sft | N | 0.5 | 1.5 | 0.45B | 0.45 |
| finemath | T | 2 | 1 | 0.8B | 0.20 |
| finemath_4plus | T | 2 | 3 | 1.2B | 0.37 |
| megamath_web_pro | T | 2 | 3 | 1.2B | 0.35 |
| dolmino_cranemath | N | 2 | 3.5 | 1.3B | 0.23 |
| dolmino_math | N | 1.5 | 2 | 0.85B | 0.08 |
| nemo_math_textbooks | N | 2 | 2.5 | 1.1B | 0.04 |
| stack_edu | T | 7.5 | 7.5 | 3.75B | 0.26 |
| code_web | T | 1 | 1 | 0.5B | 0.25 |
| dolmino_cranecode | N | 4 | 4 | 2.0B | 0.20 |
| dolmino_fim | N | 1.5 | 1.5 | 0.75B | 0.08 |
| nemo_code_concepts | N | 1 | 1.5 | 0.6B | 0.08 |
| **AGENTIC_REASONING** (slot) | — | 15 | 15 | 7.5B | — |
| **Total** | | 100 | 100 | 50B | |

### 3.3 The agentic/reasoning slot, and the code accounting with the other doc

**Slot terms:**
- **Size:** fixed at **15% in both phases** (15B / 7.5B). This matches `codex_agentic_reasoning.md`'s
  recommendation.
- **Naming:** that doc names its sources (suggested prefix `ar_*`). Their weights must sum to the slot's
  15 points in each phase.
- **Formatting:** both docs agree on plain-text role labels, no Qwen3 chat special tokens, and one EOS
  per document.

**Code double-count.** That doc also proposes 10B / 5B of "supporting code (commits/diffs)" accounted
outside its 15%, leaving 75% for everything here. This doc's code slice is already 14.8%. Adding both
would make code about 25% and squeeze replay below 30%. **Recommendation:**
- Keep total code (this doc's code plus the other doc's supporting code) ≤ about 18% at 100B.
- Fund up to 3-4B of their commit/diff data by cutting `opc_annealing`, `nemo_code_concepts` and part of
  `dolmino_cranecode` here.
- Decide by the slot ablation in §6.2 (arms S0/S2).

If the reasoning slice is not ready when the run starts, fill the slot with this doc's D-phase weights,
excluding replay, rather than shrinking it. That keeps the schedule and the ablations comparable.

## 4. Candidate datasets (verified on the Hub)

**Notes on the checks:**
- **Gating** below is the API `gated` field. "auto" still means gated, and is excluded under our
  open/ungated policy. Do not click through on a whim; sign-off is needed.
- **Tokens:** card counts are in their own tokenizer. Dolmino ingredient-2 subset counts are scaled from
  the 1025 card by bytes. **[E]**

### 4.1 Dolma 3 Dolmino

| Id | License / gating | Tokens | Contents and quality evidence |
|---|---|---|---|
| `allenai/dolma3_dolmino_mix-100B-1125` (OLMo 3 32B) | ODC-By, ungated [V] | 2 × 100B "ingredients" [C] | Same 24 source families as below in `data/ingredient{1,2}-<subset>/` [V]. Our stage-1 `dolmino` = random file subset of ingredient 1. **Use ingredient 2 per subset for the mid-train** (fresh for `pre_decay`, and avoids double-reading our tokenized ingredient-1 files). Overlap between the ingredients at document level is unknown; RCQA cannot be fully disjoint (pool 4.2B < ingr1+ingr2 about 6B). [E] |
| `allenai/dolma3_dolmino_mix-100B-1025` (OLMo 3 7B) | ODC-By, ungated [V] | 99.95B [C]: CC-HQ 22.4B, CraneMath 5.62B, MegaMatt 1.73B, Dolmino Math 10.7B, TinyMATH 1.14B, Stack-Edu FIM 10.0B, CraneCode 10.0B, Reddit flashcards 5.90B, Wiki-to-RCQA 3.0B, Nemotron synth QA 5.0B, thinking traces 8.3B, Tulu-3 SFT 1.1B, FLAN 5.0B, HQ PDFs 4.99B, STEM crawl 4.99B | Reference ratios. OLMo 3 microanneals [P]: CraneMath +27.4 GSM8K / +18.5 MATH; CraneCode +13.5 HumanEval at 12.5B; flashcards MMLU +3.2 but GSM8K -1.2 and HumanEval -1.5; RCQA about +2 GenQA; synth QA +1.5 GenQA. |
| `allenai/dolma3_dolmino_mix-10B-1025` | ODC-By, ungated [V] | 10B | Same subsets; handy for 2-5B ablations without building our own mix. |
| `allenai/dolma3_dolmino_pool` | ODC-By, ungated [V] | 2.19T [C]: CC-HQ 1.32T, **Nemotron synth QA 487B**, OLMo PDFs 240B, Reddit flashcards 21.6B, Stack-Edu FIM 21.4B, Llama-Nemotron traces 20.9B, CraneCode 18.8B, FLAN 16.8B, Dolmino math 10.7B, CraneMath 5.62B, RCQA 4.22B, MegaMatt 3.88B, Tulu-3 SFT 1.61B | Unmixed pool: where to go if a subset's mix copy runs out. **Nemotron synth QA here is the only ungated large Diverse-QA source** (the NVIDIA originals are manually gated). Check that ODC-By redistribution covers the NVIDIA-derived subset before external release. [E] |
| `allenai/dolmino-mix-1124` (OLMo 2) | ODC-By (subset licenses vary), ungated [V] | 843B [C]: DCLM-HQ 752B, FLAN 17.0B, peS2o 58.6B, wiki 3.7B, SE 1.26B, math 10.7B | Older mix; its math dir is where Marin's GSM8K test leak came from. Superseded by the OLMo 3 mix for us. |

**Formats** [S]:
- FLAN: templated instruction→answer text with `metadata._task_name`, `_task_source` (Flan2021, P3,
  NIv2, CoT) and `_template_type` (zs/fs, opt/noopt).
- RCQA: `Passage: ... Question: ... Answer: ...`.
- Flashcards: `Question: ... A. ... D. ... Answer: B`.
- Nemotron synth QA: the web document followed by `Question: ... Answer: ...` pairs.
- Tulu-3 SFT: the file name says "simple concat with double new line"; prompt, then a blank line, then
  the response, with no role tokens.
- CraneMath: problem + **Answer** + step-by-step Markdown/LaTeX.
- Stack-Edu FIM: about 50% of docs carry Qwen-compatible FIM sentinels.

### 4.2 NVIDIA Nemotron

| Id | License / gating | Tokens | Notes |
|---|---|---|---|
| `nvidia/Nemotron-CC-v2`, `nvidia/Nemotron-CC-v2.1` | NVIDIA Data Agreement, **gated=manual** [V] | 6.6T + 2.5T [C]; v2.1: HQ 26.0B, HQ-Synthetic 93.5B, HQ-DQA 8.0B, ... | Excluded by policy. **Substitute:** Dolmino's Nemotron synth QA (487B, ungated) and Dolmino CC-HQ. Marin Starling/Mantis used Nemotron-CC v1 at 70% of the cooldown. |
| `nvidia/Nemotron-CC-Math-v1` | NVIDIA Data Agreement, **gated=auto** [V] | 3+: 133B, 4+: 52B, 4+_MIND: 73B [C] | Best open math web corpus per its paper (8B mid-train: MATH 44.2 vs FineMath-3+ 34.6) [C][P]. Excluded unless the user signs the agreement. **Ungated derivative:** Math-Textbooks (below). |
| `nvidia/Nemotron-Pretraining-SFT-v1`, `-Code-v1/v2`, `Nemotron-CC-Code-v1` | **gated=manual** [V] | — | Excluded. Specialized-v1 is the ungated successor of SFT-v1. |
| `nvidia/Nemotron-Pretraining-Specialized-v1` | CC-BY-4.0 (Wiki-Rewrite and Sci-Coding CC-BY-SA), **ungated** [V] | RQA 134.6B, STEM-SFT 82.5B, Math-Textbooks 25.1B, InfiniByte 19.4B, Wiki-Rewrite 7.9B, Scientific-Coding 1.2B [C] | Nemotron 3 Nano pretraining data. Samples [S]: STEM-SFT is MCQ/short-answer STEM with explanations; Math-Textbooks is clean textbook prose with LaTeX; Wiki-Rewrite is clean Wikipedia with Markdown tables. RQA and InfiniByte are reasoning rollouts and go to the reasoning slice. Card carries Qwen/DeepSeek output-license notices. |
| `nvidia/Nemotron-Pretraining-Specialized-v1.1` | CC-BY-4.0, ungated [V] | Code-Concepts 7.29B, Multiple-Choice 1.61B, Unconditional-Algorithmic 0.20B, Formal-Logic 0.13B, Economics 0.07B [C] | MC is "seeded from MMLU auxiliary_train topics" (card) → must be decontaminated against MMLU test. Code-Concepts: typed Python functions with docstrings and doctests [S]. |
| `nvidia/Nemotron-Pretraining-Specialized-v1.2` | CC-BY-4.0 (some CC-BY-2.0), ungated [V] | Fact-Seeking 35.0B, Multiple-Choice 6.10B, Generative 0.69B, Moral-Scenarios 0.02B [C] | Fact-Seeking: short MC fact questions from FineWiki; the card reports a SimpleQA proxy 40.2→50.2. "Task-seeded" MC/Generative may mirror benchmark task styles (one sample was a planning/blocksworld item) → decontaminate against BBH and MMLU-Pro. DeepSeek license notice on MC/Generative. |
| `nvidia/Nemotron-MIND` | CC-BY-4.0, ungated [V] | 126B (MIND v0) [C] | Math dialogues; superseded by CC-Math 4+_MIND (gated). Optional math alternative. |
| `nvidia/OpenMathInstruct-2` | CC-BY-4.0, ungated [V] | 14M solutions, 12.6 GB [V] | Llama-3.1-405B solutions to augmented GSM8K/MATH-train problems. Short CoT; a candidate if CraneMath underperforms. Llama-3.1 license output terms. |
| `nvidia/Nemotron-ClimbMix` | **CC-BY-NC-4.0** [V] | — | Excluded (non-commercial). |

### 4.3 Math

| Id | License / gating | Tokens | Evidence / notes |
|---|---|---|---|
| `HuggingFaceTB/finemath` | ODC-By, ungated [V] | 3+ 34B, 4+ 9.6B (subset of 3+), InfiWebMath-3+ 20.5B, InfiWebMath-4+ 8.5B [C] | In stage 1 (3+ and 4+). Decontaminated against GSM8K, MATH, MMLU and ARC (13-gram) per card. SmolLM2: 4+ gives the best GSM8K/MATH among web math [P]. **InfiWebMath-4+** is the untouched next tier if math tokens run short (Marin used the 3+ combination). |
| `LLM360/MegaMath` (= `IFM/MegaMath`, same sha) | ODC-By, ungated [V] | web 263.9B, web-pro 15.1B, code 28.1B, text-code-block 50.3B, translated-code 7.2B, QA 7.0B [C] | Web-pro in stage 1. Marin Mantis: replacing Dolmino math with MegaMath splits gave GSM8K 54.7→69.1 and MATH 10.4→15.3 at 32B [V]. |
| `open-web-math/open-web-math` | ODC-By (card text; no license tag) [V] | 14.7B [C] | Older; dominated by FineMath and MegaMath in their ablations. Skip. |
| `Infi-MM/InfiMM-WebMath-40B` | ODC-By, ungated [V] | 40B text, EN+ZH [C] | Use the FineMath re-filtered InfiWebMath splits instead. |
| `OpenCoder-LLM/opc-fineweb-math-corpus` | ODC-By, ungated [V] | 10 GB [V] | FineWeb math recall; overlaps FineMath. Skip. |
| Dolmino math subsets | see 4.1 | — | CraneMath and Dolmino math are the highest-gain items in OLMo 3 ablations. |

### 4.4 Code

| Id | License / gating | Tokens | Notes |
|---|---|---|---|
| Stack-Edu via `allenai/dolma3_mix-6T` `stack_edu-*` (our `stack_edu`) | ODC-By [V, stage 1] | about 125B+ [C] | `HuggingFaceTB/stack-edu` itself has only blob ids (text must be fetched from Software Heritage), so keep the Dolma 3 copy. `common-pile/stackv2_edu_filtered` is the openly-licensed subset with text (Marin used its Python part). |
| `OpenCoder-LLM/opc-annealing-corpus` | ODC-By, ungated [V] | algorithmic 3.9 GB, synthetic_qa 18.0 GB, synthetic snippets 5.0 GB (jsonl, about 6B tokens [E]) | OpenCoder's annealing data. `text` field ready [S]; some Chinese comments. |
| `bigcode/starcoder2data-extras` | no license tag (StarCoder2 terms), ungated [V] | 151 GB: arxiv, documentation 1.9 GB, kaggle 2.2 GB, lhq 0.3 GB, issues 16 GB, stackoverflow 17 GB, owm 27 GB, ir_* [V] | Documentation and Kaggle notebooks are small, useful optional code-adjacent text. Not in the base mix. |
| `bigcode/the-stack-v2-train-smol-ids` | other, **gated=auto**, ids only [V] | — | Excluded: gated, and needs Software Heritage downloads. |
| `bigcode/self-oss-instruct-sc2-exec-filter-50k` | ODC-By, ungated [V] | about 50k examples | Execution-filtered instruction→code; tiny. Optional for the code SFT-ability arm. |
| `OpenCoder-LLM/opc-sft-stage1/2` | MIT, ungated [V] | — | Instruction data; better left to SFT. |
| Dolmino CraneCode / Stack-Edu FIM | see 4.1 | 18.8B / 21.4B pool | CraneCode is the strongest HumanEval lever in OLMo 3. |

### 4.5 General high-quality text, reference and textbooks

| Id | License / gating | Tokens | Notes |
|---|---|---|---|
| Dolmino CC-HQ (`ingredient2-common_crawl-high-quality_{19,20}_*`) | ODC-By [V] | about 22.7B in ingredient 2, 1.32T pool [E][C] | Top-2 quality vigintiles × 24 WebOrganizer topics. Topic-balanced HQ web, a better "DCLM top-k" than re-scoring DCLM ourselves. |
| `HuggingFaceTB/smollm-corpus` | ODC-By, ungated [V] | cosmopedia-v2 122 GB (about 28B [E]), fineweb-edu-dedup 550 GB (220B [C]), python-edu 0.6 GB | SmolLM2 stage 4 used 4% Cosmopedia v2 [P]. Mixtral-8x7B synthetic textbooks; older generator than Nemotron's rewrites. Ablation arm only. |
| `HuggingFaceTB/cosmopedia` | Apache-2.0, ungated [V] | 25B [C] | v1; decontaminated against MMLU, HellaSwag, PIQA, ARC etc. per card. Superseded. |
| FineWeb-Edu "high" | ODC-By | — | Not a separate config. Filter `int_score >= 4` from our `fineweb_edu` files at tokenization if wanted. Low priority: our FineWeb-Edu bpb is already strong. |
| `HuggingFaceTB/dclm-edu` | CC-BY-4.0, ungated [V] | 5.1 TB [V] | DCLM with edu score >3. The card notes the gains did not transfer to SmolLM2-1.7B mid-training. Skip. |
| `wikimedia/wikipedia` (20231101.en) | CC-BY-SA-3.0 / GFDL, ungated [V] | about 4-5B [E] | Raw source; our `wiki` (Dolma 1.7) is nearly exhausted. |
| `marin-community/wikipedia-markdown` | CC-BY-SA-4.0, ungated [V] | 8.59B [C] | Section-aware Markdown with tables. Used in Marin Starling/Mantis at 0.3%. Alternative to Wiki-Rewrite. |
| `common-pile/wikimedia_filtered` | CC-BY-SA (per doc), ungated [V] | 21.6 GB gz [V] | All English Wikimedia wikis (Wikibooks, Wikisource, Wikiversity, ...). Use for Wikibooks if wanted. |
| `common-pile/libretexts_filtered`, `oercommons_filtered`, `pressbooks_filtered`, `doab_filtered` | open licenses per doc, ungated [V] | 0.12 / 0.02 / 0.19 / 3.3 GB gz [V]; DOAB about 2.8B tokens [E] | Open textbooks and monographs. Bundled as `open_textbooks`. |
| `HuggingFaceTB/openstax_paragraphs` | CC-BY-4.0, ungated [V] | small | OpenStax paragraphs; add to `open_textbooks`. |
| `marin-community/ar5iv-no-problem-markdown` | C-UDA-1.0, ungated [V] | 2.74B (+19.6B "warning") [C] | arXiv as Markdown; Marin Starling/Mantis at 4.5-5.2%. C-UDA allows computational use; flag for license review. Our Dolma 3 arXiv suffices. |
| `allenai/peS2o` (v2) | ODC-By [V] | in stage 1 | Replay only. Marin and OLMo 2 used peS2o at 5-10%, but in Marin's microanneals HQ papers alone did not move tasks. |

### 4.6 QA, instruction and reading comprehension

| Id | License / gating | Size | Eval overlap |
|---|---|---|---|
| Dolmino `dolmino_1-flan` | ODC-By [V] | 16.8B pool; about 4.9B in ingredient 2 [E] | **Contains `drop`, `natural_questions_open`, `trivia_qa/rc`, `lambada`, `squad`, `multirc`, `record` tasks** [S]. Filter by `_task_name`. |
| `Open-Orca/FLAN`, `Muennighoff/flan` | CC-BY-4.0 / none, ungated [V] | about 200 GB raw (Open-Orca) [V] | Raw FLAN 2022 collection, not decontaminated. Prefer the Dolmino copy. |
| `allenai/tulu-3-sft-mixture` | ODC-By, **some subsets non-commercial**, ungated [V] | 939k convs, 1.4 GB [V] | Use the Dolmino plain-text rendering (same data). Exclude NC subsets if the release must be commercial-clean (filter by `metadata.dataset`). |
| `HuggingFaceTB/smoltalk2` (`Mid` = 53.7 GB) | no license tag, ungated [V] | — | SmolLM3's mid-training reasoning data. Belongs to the reasoning slice. |
| `rajpurkar/squad`, `squad_v2` | CC-BY-SA-4.0 [V] | 88k / 130k Q | Not an eval of ours; already inside FLAN. OK to keep. |
| `ehovy/race` | other (research use) [V] | 98k Q | Inside MMLU aux_train; license is restrictive. Skip. |
| `ucinlp/drop` (train) | CC-BY-SA-4.0 [V] | 77k Q | **Do not train**: DROP is a target eval (validation split). |
| `google/boolq`, `aps/super_glue` boolq (train) | CC-BY-SA-3.0 / other [V] | 9.4k | **Do not train**: target eval. |
| `mandarjoshi/trivia_qa`, `google-research-datasets/nq_open` (train) | unknown / CC-BY-SA-3.0 [V] | 138k / 88k | **Do not train**: target evals. |
| `allenai/quoref`, `allenai/ropes` | CC-BY-4.0 [V] | 24k / 14k | Clean RC alternatives if RC data is short. Not evals of ours. |
| `cais/mmlu` `auxiliary_train` | MIT [V] | 99.8k MC (ARC, OBQA, RACE, MCTest train) | Contains ARC and OBQA *train*. Our evals use their test splits; legitimate, but disclose it. Nemotron MCQ already covers this style. |
| `allenai/sciq` | **CC-BY-NC-3.0** [V] | 13.7k | Excluded (NC). |
| `marin-community/datashop-science-qa` | "cc" (unspecified), ungated [V] | 12.6B Llama tokens [C], 25 GB [V] | WRAP-style QA rewrites of top-10% DCLM science docs (Marin Starling/Mantis at about 0.1%). License unclear; ablation arm only. |
| `TIGER-Lab/WebInstructSub` | Apache-2.0, but the Socratic part is **CC-BY-NC** [V] | 3.5 GB | Excluded unless the NC rows are filtered. |
| `facebook/natural_reasoning` | **CC-BY-NC-4.0** [V] | — | Excluded. |
| WRAP (Apple), BeyondWeb | — | not released | Method only. The ungated realization is Dolmino's Nemotron synth QA. WRAP [P]: QA-style rephrasing beat "Medium" style (48.4 vs 46.7). BeyondWeb [P]: +2.6pp over Nemotron-Synth at 8B. |

### 4.7 StackExchange, peS2o, arXiv

| Id | License / gating | Size | Notes |
|---|---|---|---|
| `common-pile/stackexchange_filtered` (ours) | CC-BY-SA, ungated [V] | 34.9 GB gz [V] | Replay. |
| `HuggingFaceTB/stackexchange_2025_md` | no tag (SE is CC-BY-SA), ungated [V] | 126.6 GB, per-site configs [V] | 2025 dump in Markdown. Use to *replace* ours in a later stage, not alongside it (duplicates). |
| `marin-community/stackexchange-markdown` | "cc", ungated [V] | 20.4B [C] | Marin cooldowns at 1.3-1.5%. Same duplicate caveat. |
| peS2o / arXiv | ours | — | Replay at 1-1.5% each; more goes to the long-context stage. |

### 4.8 Multilingual (note only)

Stage 1 and this plan are English-only, even though the Qwen3 tokenizer is multilingual.
- Small multilingual leakage already exists: Tulu-3 SFT carries Aya rows (Malagasy and Somali were seen
  in samples), FLAN has WMT translation tasks, and OpenCoder has Chinese comments.
- If multilingual becomes a goal:
  - `HuggingFaceFW/fineweb-2` (ODC-By, ungated [V]) and `HuggingFaceFW/finepdfs-edu` (ODC-By [V]) are
    the open sources;
  - start at 2-5% for 3-5 high-resource languages in the *next* pretraining stage, not in this
    mid-train;
  - add Global-MMLU / MGSM to the suite first.

## 5. Decontamination additions

The current list (`decontam.py eval_items`) covers GSM8K, MATH, MMLU, HellaSwag, ARC, PIQA, WinoGrande,
HumanEval and MBPP. `suites.py` `DECONTAMINATE_NEXT` already lists the Marin CORE/leaderboard tasks
that are missing. Add the following.

| Eval | HF source (split scored) | Texts to hash per item | Extra handling |
|---|---|---|---|
| BoolQ | `aps/super_glue` boolq, validation | passage + question; passage + question + answer | Questions are about 9 words, shorter than 13, so 13-grams only catch passages. Passages are Wikipedia, so hashing them flags the wiki paragraphs themselves. Acceptable (tiny), but the real leak path is QA-format data → add the short-question pass (below). Drop any FLAN/NIv2 task whose name contains `bool_q`/`boolq`. |
| DROP | `ucinlp/drop`, validation | passage; passage + question + answers | Drop FLAN `drop:*` and NIv2 `task02[678]_drop_*` by `_task_name` (OLMo 3 removed over 60k DROP training examples, mostly from FLAN [P]). Do not add DROP train. |
| TriviaQA | `mandarjoshi/trivia_qa` rc.nocontext, validation (+ unfiltered.nocontext) | question; question + answer value | Drop FLAN `trivia_qa/*` and NIv2 `task521_trivia_*`. Short-question pass. |
| NQ-open | `google-research-datasets/nq_open`, validation | question; question + answer | Drop FLAN `natural_questions_open*`. Short-question pass. |
| MMLU | already (test/validation/dev) | — | Add the Nemotron MCQ and Fact-Seeking sources to the scan: LLM-generated MC can regurgitate test items. |
| MMLU-Pro | `TIGER-Lab/MMLU-Pro`, test + validation | question + options; question + correct option | Overlaps MMLU (part of its source). Dedupe. |
| BBH | `SaylorTwift/bbh` (27 subtasks), test; plus the 3-shot CoT exemplars from lm-eval's `bbh_cot_fewshot` YAMLs | input; input + target | Many BBH inputs are templated (boolean expressions, dyck, word sorting). The letter filter and boilerplate DF filter will drop some n-grams; check per-subtask hit rates. Scan Nemotron Formal-Logic and Generative (planning) specifically. |
| GSM8K | already (test) | — | **New:** drop files whose path matches `(^|[/_.-])(test|validation|dev)([/_.-]|$)` at `prepare.py list` time (`dolmino_math_gsm8k_socratic_test_0`). |
| MATH / minerva_math | already (`EleutherAI/hendrycks_math` test, 5k) | — | minerva_math scores the same 5k test; MATH-500 is a subset. Train splits (7.5k) feed OpenMathInstruct/CraneMath seeds; allowed, but disclose. |
| HumanEval / MBPP | already | add `evalplus/humanevalplus`, `evalplus/mbppplus` prompts | Scan `nemo_code_concepts` and `dolmino_cranecode` with a lower threshold for single-function documents (a whole doc = 1 unit). |
| TruthfulQA (new key eval) | `truthfulqa/truthful_qa` multiple_choice + generation, validation | question; question + best answer | 817 items; mostly short → short-question pass. |
| LAMBADA | `EleutherAI/lambada_openai` test | full passage | **Drop FLAN `lambada:*`** (§1, item 4). |
| CORE/leaderboard rest | `DECONTAMINATE_NEXT` in `suites.py` (AGIEval LSAT-AR, CSQA, COPA, OBQA, WSC273, GPQA) | as listed there | Fold in now. Our evals were never decontaminated against them. |

**Pipeline changes** (descriptions only; repo is read-only for this task):
1. **Short-question pass.** Add a pass for evals whose questions are under 13 words (BoolQ, NQ,
   TriviaQA, TruthfulQA, CSQA):
   - Normalize: lowercase, strip punctuation, collapse whitespace.
   - Exact-match questions of 6 or more words against QA-format sources only: FLAN, Tulu, synth QA,
     RCQA, flashcards, Nemotron MCQ/Fact-Seeking/STEM-SFT, StackExchange and the slot.
   - Those sources total about 20B tokens, so decoding them is cheap.
   - Web-scale exact matching of short questions mostly finds unrelated text.
2. **Task-name filter at tokenization.** Add a per-source `drop_tasks` regex on `metadata._task_name`,
   and a `drop_files` path regex, to `prepare.py`. Today `iter_texts` reads only `text`. Contamination
   should be removed by construction, not only by exclusion ranges.
3. **Exclusion lists for stage-1 sources cannot change on resume.**
   - The loader stores a digest of each part's exclusions and rejects a changed list
     (`_layout` / `load_state_dict`).
   - So build the mid-train exclusion file with `decontam.py exclude --base exclude-v1.json`: new
     sources only, with stage-1 entries byte-identical.
   - Run the new eval scan over the stage-1 sources anyway, and **report** the hits.
   - If a replay source shows real contamination for a new eval, move its replay to a fresh part under a
     new source name (for example `dclm_mt/part-000` from untouched DCLM files) with the new exclusions.
4. **Train-split exposure is not contamination, but disclose it.** Record which evals' *training*
   splits are in the mix: SQuAD/MultiRC/ReCoRD in FLAN, ARC/OBQA train via MMLU-aux-style data, and
   GSM8K/MATH train seeds in synthetic math. The model card should list these next to scores.
5. **The slot must go through the same scan.** Reasoning-trace corpora commonly embed MATH/GSM8K/AIME
   test problems.

## 6. Cheap ablation protocol

### 6.1 Step 0: baseline numbers first

Run the `full` tier plus the new generation suite below on `final` (42,385) and `pre_decay` (29,669).
Use full datasets, not 1000-item subsets. Without GSM8K/MATH/HumanEval/DROP baselines we cannot size the
math and code slices. Cost: a few GPU-hours.

**Add to `scripts/eval/suites.py`** (matching Marin's `KEY_GENERATION_TASKS` and
`KEY_MULTIPLE_CHOICE_TASKS` in `ref/marin/experiments/evals/task_configs.py` [V]):

```python
# Marin KEY_GENERATION_TASKS / KEY_MULTIPLE_CHOICE_TASKS members we do not run yet.
KEY_GEN = [task("humaneval", 10), task("minerva_math", 4, "math_4shot"), task("drop", 0)]
KEY_MC = [task("truthfulqa_mc2", 6, "truthqa")]
SUITES["gen_key"] = {"kind": "harness", "tasks": KEY_GEN}          # needs HF_ALLOW_CODE_EVAL=1
SUITES["truthqa"] = {"kind": "harness", "tasks": KEY_MC}
SUITES["gen_code"] = {"kind": "harness", "tasks": [task("mbpp", 3)]}  # 500 problems: less noisy than HumanEval
TIERS["full"] += ["gen_key", "truthqa", "gen_code"]
TIERS["anneal"] = ["bpb", "ppl_fast", "core", "mmlu", "gen_qa", "gen_key", "gen_code", "truthqa"]
```

**Notes on these evals:**
- **HumanEval:** lm-eval needs `--confirm_run_unsafe_code`. With no few-shot split, `humaneval` 10-shot
  draws exemplars from the test split itself. Check what Marin's harness does, and keep our setting
  identical across checkpoints. **[E]**
- **IFEval** (also in Marin's key list) means little for a base model. Skip until SFT.

### 6.2 Screening anneals

| Setting | Value |
|---|---|
| Start | `pre_decay` full state (weights, optimizer, data position) |
| Length | **4B tokens** (565 steps at 7.08M tokens/step) |
| LR | Peak → 0 with the stage-1 1-sqrt shape over the whole anneal (a microanneal is a decay) |
| Mix | The candidate's **D-phase** weights (the end-of-decay mix is what is being tested) |
| Cost | About 15-20 min per arm on 72 GPUs at stage-1 throughput (about 14B tokens/h overall [E]). 12 arms is under 50B tokens and about 4 h. |

Method follows Llama 3 (anneal a candidate at 30% into a 70% default mix), OLMo 2/3 microanneals
(50/50, effects visible under 10B tokens [P]) and Marin microannealing (70% PT / 30% candidate) [V].

| Arm | What changes | Question answered |
|---|---|---|
| C0 | Stage-1 `DECAY` mix | The decay that produced `final`: matched-token control |
| C0' | C0 with a different data seed | **Noise floor**: any arm effect must exceed 2× \|C0 − C0'\| per metric |
| C1 | `STAGE1` stable mix (LR decay only) | How much is LR decay vs data |
| B | Proposed D-phase mix; slot filled by the reasoning slice's placeholder, or B's own non-replay weights | The proposal |
| B-qa | B minus the QA/format slice (to replay) | Does QA data move MMLU-5shot, BoolQ, DROP, TriviaQA/NQ? |
| B-flanraw | B with unfiltered Dolmino FLAN | How much of DROP/NQ/TriviaQA comes from their train splits. Report it, but never ship this. |
| B-instr0 | B minus FLAN, Tulu and STEM-SFT | Instruction-data cost/benefit (OLMo 2 saw GSM* fall) |
| B-math | B with synthetic math (CraneMath, Dolmino math, Textbooks) replaced by web math | Synthetic vs web math |
| B-code | B minus CraneCode, Code-Concepts and OPC | Synthetic code value on HumanEval/MBPP |
| B-r45 | B with replay 45% (from QA/math/code proportionally) | Forgetting vs gains |
| B-eos | B with `eos_token_id` = 50256 (stage-1 behavior) | n-gram EOS fix is neutral or better (§7.2) |
| S0 / S2 | Slot at 0% / 25% (the other doc's proposal including supporting code) | Slot sizing; shared with `codex_agentic_reasoning.md` |

**Single-source microanneals** use 70% B-replay+core, 30% candidate, for sources with weak priors:
`nemo_mcq`, `nemo_fact_seeking`, `nemo_stem_sft`, `nemo_math_textbooks`, `megamath_text_code`,
`opc_annealing`, `nemo_code_concepts`. Also Cosmopedia-v2 and Datashop-science-QA as challengers. At
4B tokens each that is 1.2B tokens of the candidate, enough per OLMo's experience.

### 6.3 Reading the results

Use the `anneal` tier on full test sets:

| Metric | Items | Approx. SE at p≈0.5 |
|---|---|---|
| MMLU 0/5-shot | 14k | ±0.4 |
| GSM8K | 1,319 | ±1.4 |
| minerva_math | 5k | ±0.7 |
| DROP | 9.5k | ±0.5 |
| BoolQ | 3.3k | ±0.9 |
| TriviaQA | 18k | ±0.4 |
| NQ | 3.6k | ±0.8 |
| HumanEval | 164 | **±3.9** |
| MBPP | 500 | ±2.2 |

**Lower-variance companions for small anneals:**
- bpb of gold answers on the decontaminated eval sets: GSM8K test solutions, MATH solutions, HumanEval
  canonical solutions, DROP answers given the passage.
- Our per-source val bpb.
- Paloma/Uncheatable, to see forgetting.

**Rules:**
- Treat HumanEval differences under 5 points as noise; decide code on MBPP plus HumanEval bpb.
- Keep a source if its target metric improves by more than 2× the C0/C0' spread, and the general block
  (HellaSwag, ARC-C, PIQA, WinoGrande, MMLU-0) does not fall more than 1 point.
- Confirm the top two mixes with a **15-20B** anneal before the full run. Short anneals overweight
  fast-learned formats; OLMo found 50B vs 100B anneals within about 0.5 points [P].

## 7. Data preparation

### 7.1 Tokenizer and shards

- Unchanged: `Qwen/Qwen3-0.6B` `tokenizer.json`, uint32 shards, one shard per input file, EOS 151643
  appended per document, no BOS, `encode_special_tokens=True`, `prepare.py` part logic.
- Every new source gets a `val` part (20M tokens from separate files) for per-source bpb. Add the names
  to `suites.py` `VAL_SOURCES`.
- **Disk.** New tokens for 100B come to about 41B. Allowing for file granularity and val parts, that is
  about 45B tokens = **about 180 GB** of uint32 shards. The 50B plan needs about 20B = about 80 GB.
  The slot is extra: 15B = 60 GB.
- **Downloads** are transient: deleted after tokenizing. For Dolmino zst that is about 2.2 bytes per
  token, so about 100 GB transient.
- The existing 412.6B tokenized (about 1.65 TB) stays as is. The 14B ingredient-1 `dolmino` source is
  not used by the mid-train, except as arm C0.

**New `SOURCES` entries** (sketch; `R = "allenai/dolma3_dolmino_mix-100B-1125"`):

```python
"dolmino_cc_hq":     dict(files=[(R, "data", "ingredient2-common_crawl-high-quality_*/*.jsonl.zst")]),
"dolmino_stem_web":  dict(files=[(R, "data", "ingredient2-stem-heavy-crawl/*.jsonl.zst")]),
"dolmino_pdfs_hq":   dict(files=[(R, "data", "ingredient2-olmocr_science_pdfs-high_quality-*/*.jsonl.zst")]),
"dolmino_synth_qa":  dict(files=[(R, "data", "ingredient2-nemotron-synth-qa/*.jsonl.zst")]),
"dolmino_rcqa":      dict(files=[(R, "data", "ingredient2-wiki_to_rcqa_part*/*.jsonl.zst")]),
"dolmino_flashcards":dict(files=[(R, "data", "ingredient2-reddit_to_flashcards/*.jsonl.zst")]),
"dolmino_flan_f":    dict(files=[(R, "data", "ingredient2-dolmino_1-flan/*.jsonl.zst")],
                          drop_tasks=r"drop|natural_questions|trivia_qa|trivia_question|lambada|bool_?q"
                                     r"|ai2_arc|piqa|hellaswag|winogrande|copa|openbookqa|wsc|commonsense_?qa"),
"dolmino_tulu_sft":  dict(files=[(R, "data", "ingredient2-tulu-3-sft/*.jsonl.zst")]),
"dolmino_cranemath": dict(files=[(R, "data", "ingredient2-cranemath/*.jsonl.zst")]),
"dolmino_math":      dict(files=[(R, "data", "ingredient2-dolmino-math/*.jsonl.zst")], drop_files=r"_test_"),
"dolmino_megamatt":  dict(files=[(R, "data", "ingredient2-megamatt/*.jsonl.zst"),
                                 (R, "data", "ingredient2-tinymath-mind/*.jsonl.zst")]),
"dolmino_cranecode": dict(files=[(R, "data", "ingredient2-cranecode/*.jsonl.zst")]),
"dolmino_fim":       dict(files=[(R, "data", "ingredient2-stack_edu-fim_*/*.jsonl.zst")]),
"nemo_wiki_rewrite": dict(files=[("nvidia/Nemotron-Pretraining-Specialized-v1", "Nemotron-Pretraining-Wiki-Rewrite", "*.parquet")]),
"nemo_math_textbooks": dict(files=[("nvidia/Nemotron-Pretraining-Specialized-v1", "Nemotron-Pretraining-Math-Textbooks", "*.parquet")]),
"nemo_stem_sft":     dict(files=[("nvidia/Nemotron-Pretraining-Specialized-v1", "Nemotron-Pretraining-STEM-SFT", "*.parquet")]),
"nemo_mcq":          dict(files=[("nvidia/Nemotron-Pretraining-Specialized-v1.1", "Nemotron-Pretraining-Multiple-Choice", "*.parquet"),
                                 ("nvidia/Nemotron-Pretraining-Specialized-v1.2", "Nemotron-Pretraining-Multiple-Choice", "*.parquet")]),
"nemo_fact_seeking": dict(files=[("nvidia/Nemotron-Pretraining-Specialized-v1.2", "Nemotron-Pretraining-Fact-Seeking", "*.parquet")]),
"nemo_code_concepts":dict(files=[("nvidia/Nemotron-Pretraining-Specialized-v1.1", "Nemotron-Pretraining-Code-Concepts", "*.parquet")]),
"megamath_text_code":dict(files=[("LLM360/MegaMath", "megamath-text-code-block", "*.parquet")]),
"opc_annealing":     dict(files=[("OpenCoder-LLM/opc-annealing-corpus", "", "*/*.jsonl")]),
"open_textbooks":    dict(files=[("common-pile/libretexts_filtered", "", "*.json.gz"), ("common-pile/oercommons_filtered", "", "*.json.gz"),
                                 ("common-pile/pressbooks_filtered", "", "*.json.gz"), ("common-pile/doab_filtered", "", "*.json.gz")]),
```

**Caveats on these entries:**
- Glob and column names were checked against the repo trees and samples, except the MegaMath text-code
  column and OpenStax. Re-check those with `prepare.py list`.
- `fnmatch` `*` crosses `/`, so the directory globs above work.
- `drop_tasks` and `drop_files` are the new `prepare.py` hooks (§5, pipeline change 2).
- The file lists are frozen with the revision sha, as today.

### 7.2 EOS fix (`eos_token_id` = 151643) for the n-gram module

Recommendation: switch to 151643 for the mid-train (pass `--set model.overrides.eos_token_id=151643`),
and keep it for the long-context stages. Reasons:
- It is required for correct document isolation of the 2/3-gram hashes once short QA/SFT documents are
  packed many per 4k window. About 300-600 char docs make 5-10 boundaries per window.
- The long-context stage must use it anyway.

**Risk is small.** Stage 1 trained:
- trigrams after the word "slash" with their history truncated;
- bigrams/trigrams across document boundaries.

Switching re-routes only those rows: under about 1% of positions in code/URL-heavy text, and 2 positions
per document. **[E]**

Validate with arm B-eos (§6.2). Watch `stack_edu` / `code_web` val bpb in the first 500 steps. A
transient bump that recovers within about 1B tokens is expected.

### 7.3 Formatting QA and SFT-style documents

- **Plain text, no chat special tokens.** Do not use `<|im_start|>`/`<|im_end|>`:
  - `prepare.py`'s `encode_special_tokens=True` would split them into text pieces anyway;
  - OLMo 3 likewise held chat tokens back until SFT [P];
  - `codex_agentic_reasoning.md` makes the same choice.
  - Keep `<think>`/`</think>` out of this slice. They are single non-special tokens [V], and the
    reasoning slice decides their use.
- **Keep source formats as shipped:**
  - Dolmino FLAN: templated text, with zero-shot and few-shot variants mixed. Good format diversity.
  - RCQA: `Passage:/Question:/Answer:`.
  - Flashcards and Nemotron MC: `Question` + `A.`-`D.` + `Answer: X`, which matches lm-eval's MMLU
    "Answer:" convention.
  - Tulu: prompt, blank line, response (OLMo 3's "simple concat with double new line"). Multi-turn is
    concatenated turn by turn with blank lines; no system prompts.
  - STEM-SFT, Fact-Seeking: `text` as shipped.
- **For any source we render ourselves** (QuoRef/ROPES, OpenMathInstruct if adopted):
  - use 3-5 templates (`Question:/Answer:`, `Q:/A:`, a passage-first form, an instruction form);
  - choose the template by hash of the doc id, so the choice is reproducible;
  - never reuse lm-eval's exact task prompt strings for the very tasks we score.
- **Loss and packing are unchanged:**
  - Loss on all tokens, no masks. The loader has none, and OLMo/Marin do the same in mid-training.
  - Packing is document-oblivious 4k windows with EOS separators.
  - Short docs will often be split across windows. Fine for this slice; trajectory-aware packing is the
    reasoning slice's concern.
- **Metadata hooks:** add a `text` renderer option to `SOURCES` (default: the `text` column) for
  datasets with structured fields. Everything in this mix except future rendered sources already has a
  ready `text` field [S].

### 7.4 Manifest and phase layout

The mid-train continues the stage-1 data state. Sources stage 1 read resume where `pre_decay`
stopped, so the replay reads data `pre_decay` has never seen.

```json
{
 "root": "<OHARA_AR>/data/tokens",
 "sources": {
   "dclm": ["dclm/part-000", "dclm/part-001"],
   "...":  "all 14 stage-1 sources, SAME ORDER and parts as the pre_decay run/manifest",
   "dolmino_cc_hq": ["dolmino_cc_hq/part-000"],
   "...":  "new sources APPENDED after the stage-1 ones (incl. the slot's ar_* sources)"
 },
 "phases": [
   {"start_tokens": 0,               "weights": "STAGE1 (unchanged)"},
   {"start_tokens": 210000000000,    "weights": "DECAY (unchanged; already started in the saved state)"},
   {"start_tokens": 210001000000,    "weights": "MID100_M"},
   {"start_tokens": 270001000000,    "weights": "MID100_D"}
 ],
 "exclude": "exclude-mid.json"
}
```

**Rules:**
- `210001000000` rounds down to sequence 51,269,632: the first block boundary after the saved state.
  So about 1,600 sequences (under one step) still use the stage-1 DECAY mix. Negligible.
- The new-source rows have weight 0 in phases 0 and 1.
- Smallest weight in the tables is 0.5% ≫ 1/4096, so every source is representable.
- Put the WSD boundary at the M/D switch: LR constant through M, then 1-sqrt to 0 over D. For 50B: M
  phase at 210.001B, D phase at 240.001B.

**Required loader change.** `MixtureBatches.load_state_dict` compares saved phase weight *vectors*
(indexed by the old source order) with the new manifest's vectors. Appending sources changes the vector
length, so the resume fails with "phase 0 changed after it started" [V].

Fix: compare by source name, treating missing names as weight 0, and accept appended sources. Order
matters:
- The per-block permutation depends only on block length.
- Largest-remainder quotas never hand a sequence to a zero-weight source.
- So appending sources after the original 14 leaves every stage-1 sequence identical. Inserting them
  elsewhere would not.

Add a test that the first 10 blocks after resume match the stage-1 run's blocks. `check_manifest.py`
should then pass on the new manifest.

**Fallback without the loader change:** load weights and optimizer only and start a fresh data state
with a new seed. The replay then re-reads stable-phase windows with probability equal to the consumed
fraction (about 75-80% for DCLM/FineWeb-Edu), i.e. about 1 extra epoch on replay. Acceptable, but it
wastes the fresh tail.

**Optimizer and LR.** `pre_decay` is at peak LR with full optimizer state, so no rewarm is needed. A
rewarm is only needed if starting from exported bf16 weights (≥200 warmup steps then).

**Downstream.** After the mid-train, point the long-context `LONG_MIXES` replay (`_with_replay`, which
currently replays `DECAY`) at `MID100_D` without the slot (or with it, per the other doc). That way the
context extension replays the mid-train distribution.

## 8. Risks and open items

- **DROP/NQ/TriviaQA/LAMBADA on `final` are already exposed** through stage-1 Dolmino FLAN train
  splits. Report post-mid-train scores relative to C0 (matched control), not only vs Qwen3.
- **Gated datasets** (Nemotron-CC-Math, Nemotron-CC v2/v2.1, Pretraining-SFT/Code, Stack v2 smol)
  would likely improve math and web quality.
  - Nemotron-CC-Math is the strongest single candidate, auto-gated.
  - Including any of them needs explicit sign-off; the plan does not assume them.
- **Synthetic-data licensing:** several sources carry upstream model-output terms (Qwen, DeepSeek,
  Llama 3.1 notices on Nemotron Specialized; Tulu NC subsets).
- **Mixture shift and MoE routing.** Expect router load shifts at the M boundary. Monitor per-expert
  load and the aux loss. Marin saw smooth transitions in Phoenix, but that was a dense model.
- **Token estimates for ingredient-2 subsets and the stage-1 tails are [E]** (scaled by bytes, or from
  `needed()`). Run `prepare.py status` and read the sidecars before freezing weights.
