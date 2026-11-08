# Long-context continued-pretraining data for Ohara (4k -> 32k -> 128k -> 256k, stretch 1M)

Date: 2026-11-05. Scope: open, ungated data only, as in stage 1 (docs/OHARA.md §4, scripts/data/sources.py).
Budgets follow `ohara.pretrain.long_context.STAGES`: 32k stage 30B tokens with 60% from docs >= 8k;
128k stage 20B with 70% from docs >= 32k; 256k stage 20B with 70% from docs >= 64k. Everything below
scales linearly if a stage grows to 70B.

## How the numbers were obtained (read this first)

- **[V] verified**: the dataset exists, plus a license, gating flag or token count read from the HF Hub API or
  the dataset card on 2026-11-05. All HF ids in the tables were checked with `HfApi.dataset_info`. Ids that
  return 401/404 are listed under "Not available".
- **[S] sampled estimate**: I streamed a few random shards per dataset over HTTP and counted characters per
  document, with no full downloads. Script: `/tmp/lcdata_q/sample.py`; for parquet with a token column,
  `/tmp/lcdata_q/rg.py`. Tokens = chars/4. Each document's tokens go into the bucket of that document's
  length (8-32k, 32-128k, 128k-1M, >1M). The dataset total is extrapolated from bytes on disk times sampled
  chars per byte. Samples were 30-250M chars (hundreds to tens of thousands of docs). The middle buckets are
  good to about ±25%. The >1M bucket rests on a handful of documents and is only an order of magnitude.
- **[C] card**: a token count from the dataset card, in the card's tokenizer (Dolma 2 / cl100k-like for
  Longmino, Llama-3.2 for FinePDFs, Llama-3 for ProLong). For English these are within about ±5-10% of Qwen3.
- **[E] estimate/judgement**: my reasoning, or paper numbers recalled rather than re-read.
- The datasets-server `/statistics` endpoint returned HTTP 500 for these large datasets, so no numbers come
  from it.

## 1. Candidate long-document datasets

Token columns are billions of tokens (B) in documents of that length.

### 1a. Natural long documents (primary sources)

| HF id | License / gating | Domain | Total | 8-32k | 32-128k | 128k-1M | >1M | Quality notes | Used by |
|---|---|---|---|---|---|---|---|---|---|
| `allenai/dolma3_longmino_pool` | ODC-By, ungated [V] | olmOCR PDFs (S2 PDF crawl), 24 topic dirs x 8 length buckets (`2e13`=8-16k ... `2e20`=1M+) | 639B [C] | 259 [C] | 202 [C] (+32.9 synthetic REX/CWE at 32-64k) | 117.4 [C] (60.8 / 35.1 / 21.5 for 128-256k / 256-512k / 512k-1M) | 26.9 [C] (12.2k docs) | Best-curated long pool. Bucketed by length and topic, so no length scan is needed. ~80% science/edu/health/law/finance. OCR'd, so it has tables and equations. Same crawl family as our stage-1 `pdfs`, so exclude those ids. | OLMo 3 7B (50B mix), OLMo 3 32B (100B mix). Mellum2 report: adding it *lowered* RULER by 2-3 pts [E] |
| `allenai/dolma3_longmino_mix-50B-1025` | ODC-By, ungated [V] | Ready-made mix: 34% long PDFs (8-64k) + synthetic + 66% OLMo midtraining | 50B [C] | 4.1 [C] | 4.8 natural + 8.0 synthetic [C] | 0 | 0 | Tops out at 64k, so it only fits the 32k stage. Useful as a reference ratio. | OLMo 3 7B |
| `allenai/dolma3_longmino_mix-100B-1125` | ODC-By, ungated [V] | Same recipe, 100B | 100B [C] | n/a | n/a | n/a | n/a | No per-source breakdown on the card | OLMo 3 32B |
| `HuggingFaceFW/finepdfs` (eng_Latn) | ODC-By, ungated [V] (CommonCrawl ToU) | CommonCrawl PDFs (2013-2025), Docling/RolmOCR. Has `token_count`, `is_truncated`, `fw_edu_scores`, `dclm_scores`, `ocr_quality_scores` columns. | 1190.7B [C] (206.9M docs) | ~340 [S] | ~315-325 [S] | ~200-250 [S] | ~30-45 [S, very noisy] | Largest open long pool. Legal/educational/government heavy. Filter with the bundled quality scores. Different crawl from Longmino, but overlap is likely: MinHash across the two. Has a `test` split, which should not be trained on. | HF ablations (1.67B models); billed by HF as a long-context resource [C] |
| `HuggingFaceFW/finepdfs-edu` | ODC-By, ungated [V] | FinePDFs filtered by edu classifier, 69 languages | 350B+ [C] (all languages; English share not on card, est. ~55-65%) | 28.5% of tokens [S] | 23.2% [S] | 14.1% [S] | 6.0% [S] | Higher quality, same length shape. Start here and fall back to full FinePDFs. | HF |
| `common-pile/uspto_filtered` | Public domain (Common Pile), ungated [V] | US patents | 151B [S] | 97.3 | 23.0 | 2.7 | 0 | Formulaic claims and boilerplate. Good for 32-128k structure. Cap at about 10% of a stage. | Comma v0.1 (short ctx) |
| `common-pile/usgpo` / `usgpo_filtered` | Public domain, ungated [V] | GovInfo: Congressional Record, Federal Register, hearings, GAO/CRS reports | 18.7B / 9.3B [S] | 1.1 / 1.7 | 1.0 / 1.6 | 7.6 / 2.5 | 7.0 / 0.84 | One of the few natural >1M sources: whole hearing volumes and register issues. Tables and lists. **GovReport contamination** (GAO/CRS reports). | Comma v0.1 |
| `common-pile/pre_1929_books_filtered` (our stage-1 `books`) | Public domain, ungated [V] | HathiTrust/IA pre-1929 books | 11.3B [S] | 0.48 | 3.3 | 6.9 | 0.59 | OCR noise. Real long-range narrative/argument. | Comma; Ohara stage 1 |
| `common-pile/project_gutenberg_filtered` (our stage-1 `books`) | Public domain, ungated [V] | Gutenberg | 4.9B [S] | 0.21 | 2.0 | 2.5 | 0.10 | Clean text. **Main contamination risk** (NarrativeQA, QuALITY, BABILong, NoCha classics, InfiniteBench). | Comma; Ohara stage 1 |
| `common-pile/library_of_congress_filtered` | Public domain, ungated [V] | LoC Selected Digitized Books (OCR) | 8.7B [S] | 0.64 | 3.35 | 4.3 | 0.32 | OCR quality varies. Likely the same books as `storytracer/LoC-PD-Books` (not verified). | Comma |
| `common-pile/doab_filtered` | CC-licensed OA books, ungated [V] | Directory of Open Access Books (academic monographs) | 2.8B [S] | 0.39 | 0.58 | 1.4 | 0 | High quality: modern academic books. | Comma |
| `common-pile/uk_hansard_filtered` | OGL, ungated [V] | UK parliamentary debates | 2.3B [S] | 0.57 | 1.26 | 0.28 | 0 | Multi-speaker transcripts. Related to QMSum's parliament data, so dedup. | Comma |
| `common-pile/regulations_filtered` | Public domain, ungated [V] | regulations.gov | 1.1B [S] | 0.25 | 0.30 | 0.13 | 0.08 | Small | Comma |
| `common-pile/arxiv_papers` (`_filtered` 4.6B) | CC-licensed arXiv subset, ungated [V] | arXiv full text | 5.0B [S] | 3.25 | 1.22 | 0.21 | 0 | Only the openly licensed papers. Our Dolma 3 arXiv (below) is larger. | Comma |
| `common-pile/pubmed_filtered` | CC (PMC OA), ungated [V] | Biomed papers | 34.7B [S] | 24.0 | 0.69 | 0 | 0 | 8-32k only | Comma |
| `common-pile/caselaw_access_project_filtered` | Public domain, ungated [V] | US case law (opinions) | 17.7B [S] | 6.1 | 1.09 | 0 | 0 | Opinions are short; stitch by case or reporter volume to go longer. Multi-LexSum overlap. | Comma |
| `common-pile/peS2o_filtered` | ODC-By, ungated [V] | S2 papers | 45.3B [S] | 25.9 | 0.15 | 0 | 0 | 8-32k only | Comma |
| `common-pile/wikimedia_filtered` | CC-BY-SA, ungated [V] | Wikipedia/Wikibooks etc. | 12.3B [S] | 2.7 | 2.0 | 0 | 0 | Wikibooks/Wikisource give the long tail | Comma |
| `common-pile/biodiversity_heritage_library_filtered` | PD, ungated [V] | BHL OCR, stored **per page** (median 506 tok) | 8.5B [S] | 0 | 0 | 0 | 0 | Stitch pages by item id to get whole books. Bad OCR. Low priority. | Comma |
| `PleIAs/SEC` | CC0, ungated [V] | Full SEC 10-K text 1993-2024, 245k filings | 7.25B words [C], about 9.5-10B tokens [E] | ~1 [S/E] | ~8 [S/E] | ~1 [S/E] | 0 | Mean 37k words per 10-K, about 50k tokens [S] (78% of words are in 32-128k-word filings). Strong financial-domain long docs. Concatenating one company's (CIK) filings across years gives natural 256k-1M documents. | Common Corpus / Pleias |
| `deepmind/pg19` (`emozilla/pg19` parquet) | Apache-2.0, ungated [V] | 28.6k pre-1919 Gutenberg books | about 2.6-2.9B [E: 1.97B words in paper] | small | ~1.3 [E] | ~1.4 [E] | ~0 | Subset of Gutenberg, so dedupe against CP Gutenberg. **BABILong uses PG19 test as haystack**: never train on test/validation. | YaRN, LongLoRA, many others |
| `eloukas/edgar-corpus` | Apache-2.0, ungated [V] | 10-K split into sections | n/a | | | | | Use `PleIAs/SEC` (whole filings) instead | - |
| `HFforLegal/case-law` | CC-BY-4.0, ungated [V] | Case law | not sampled (no `text` column) | | | | | Overlaps CAP | - |
| `HUPD/hupd` | CC-BY-SA-4.0, ungated [V] | Patent applications 2004-18 | not sampled (script/tar format) | | | | | Overlaps USPTO. Lower priority. | - |

### 1b. Stage-1-adjacent pools (also in section 2)

These were measured on the same HF files our sources point at.

| Source (repo/glob) | Pool total [S] | <8k | 8-32k | 32-128k | 128k-1M | >1M |
|---|---|---|---|---|---|---|
| `pdfs` = `dolma3_mix-6T` olmOCR science PDFs, science_math_and_technology dirs | 349B | 19.6% | 40.5% (142) | 29.2% (102) | 10.6% (37) | ~0 |
| same, education_and_jobs dirs | 46B | 18.1% | 25.8% | 29.7% | 26.4% (12) | ~0 |
| `arxiv` = `dolma3_mix-6T/rpj-proofpile-arxiv` | 37.7B on disk = **~19B unique** (every record stored twice, see 2a) | 27.5% | 53.6% (10.1 unique) | 13.4% (2.5 unique) | 5.4% (1.0 unique) | 0 |
| `books` = CP Gutenberg + pre-1929 | 16.2B | 0.5% | 4.3% (0.7) | ~33% (5.3) | ~58% (9.4) | ~4% (0.7) |
| `pes2o` = `allenai/peS2o` v2 | 68.8B | 45% | 54% (37) | 1.0% (0.7) | 0 | 0 |
| `dclm` (shard 01) | 397B per shard | 78.4% | 18.8% (75) | 2.7% (10.9) | 0 | 0 |
| `finemath` 3+ | 30.1B | 77.9% | 14.0% | 5.7% (1.7) | 2.5% (0.75) | 0 |
| `megamath_web_pro` | 14.4B | 61.3% | 38.7% | 0 | 0 | 0 |
| `wiki` = Dolma 1.7 wiki | 2.4B on disk = ~1.2B unique (2x copies) | 94% | 5.7% | 0.4% | 0 | 0 |
| `stackexchange` = CP stackexchange | 21.4B | 99.6% | 0.4% | 0 | 0 | 0 |
| `fineweb_edu` (sample/350BT) | 413B | 84.9% | 10.8% (44) | 4.4% (18) | 0 | 0 |
| `code_web` (opc-fineweb-code-corpus) | 57.5B | 92.8% | 5.9% (3.4) | 1.3% (0.8) | 0 | 0 |
| `dolmino` (ingredient1) | 129B | 94.6% | 4.8% (6.2) | 0.6% (0.8) | 0 | 0 |
| `stack_edu`, concatenated by `repo_name` (see 2b) | Stack-Edu is ~125B tokens [E, HF card from memory]; Python stored 4x, Java 2x, JS 4x in Dolma 3 | ~85% (1 shard) | ~9% | ~1.4% | ~5% (4 repos) | 0 |

### 1c. Pre-packed or derived long-context sets (recipe references; mostly not license-clean)

| HF id | License / gating | What it is | Size | Length | Notes | Used by |
|---|---|---|---|---|---|---|
| `princeton-nlp/prolong-data-64K` | No license on card; ungated [V] | Llama-3-**tokenized** MDS, packed to 64k. Long: Stack v1 concatenated by repo 6.4B, SlimPajama books 6.4B. Short: FineWeb-Edu, FineWeb, DCLM, arXiv, OpenWebMath, SE, wiki, textbooks, Tulu. | 31B [C] (148.6GB) | Long parts fixed 64k | Not reusable as-is: Llama-3 ids need decode/re-encode. SlimPajama books include **Books3** (copyrighted). Stack v1 is behind terms-of-use upstream. Use it as a **recipe** (40% code repos + books, 60% short HQ). | ProLong-8B-512k |
| `princeton-nlp/prolong-data-512K` | same [V] | Adds `thestackv1_concat_by_repo-524288` 3.2B and `book-524288` 2.1B | 31B [C] | 512k-packed long parts | Same caveats | ProLong-8B-512k |
| `orionweller/ProLong-TextFull` | No license; ungated [V] | Raw ProLong source pools (MDS dirs: arxiv 100GB, books 72GB, code_repos 136GB, fineweb ...) | 964GB [V] | n/a | Same Books3/Stack-v1 provenance problem | - |
| `emozilla/Long-Data-Collections-Pretrain-Without-Books` | No license; ungated [V] | Mirror of Together's Long-Data-Collections pretrain split without books. The original `togethercomputer/Long-Data-Collections` now returns 401. | 55.8B [S] | 8-32k 16.7, 32-128k 3.7, 128k-1M 2.5 [S] | Mostly short. Mixed provenance (RedPajama-era). Low priority. | LLaMA-2-7B-32K (Together) |
| `caskcsg/NExtLong-512K-dataset` / `-128K` / `-64K` | No license on card (built from FineWeb-Edu + Cosmopedia v2); ungated [V] | **Synthetic**: documents split into meta-chunks and interleaved with retrieved hard-negative distractors | 512K: ~16B [S]; 128K: ~5.4B [S] | 512K: 58% 128k-1M, 42% >1M (chars/4); 128K: all 128k-1M | chars/4 likely overstates Llama tokens. Raw text, so it can be retokenized. Strong reported HELMET/RULER gains. | Llama-3-8B-NExtLong-512K |
| `donmaclean/LongMIT-128K` | Apache-2.0, ungated [V] | Synthetic multi-hop long QA (`token_count` 131072) | not sampled | 128k | SFT-style instruction data, not pretraining | LongMIT paper |
| `zai-org/LongAlign-10k` | No license; ungated [V] | 10k long SFT examples, 8-64k | ~0.3B [E] | 8-64k | SFT | GLM LongAlign |
| `caskcsg/LongMagpie_*_longcontext_dataset` | ungated [V] | Synthetic long-doc SFT | - | - | SFT | LongMagpie |
| `nvidia/Nemotron-SFT-Long-Context-Transduction-v1`, `...-Translation-PG19-v1` | OpenMDW-1.1, ungated [V] | Long-context SFT | - | - | SFT, not CPT. The PG19 variant overlaps BABILong's haystack corpus. | Nemotron 3 |
| `nvidia/Nemotron-Pretraining-Specialized-v1/.1/.2`, `-Legal-v1` | CC-BY-4.0 etc., ungated [V] | Short synthetic QA (logic, econ, legal MCQ) | - | short | **Not long-context.** NVIDIA's long-context CPT blend (doc-QA + synthetic retrieval) is not released as a standalone set [E]. | Nemotron 3 |
| `placeholderlabs/pretrain-repository-v2-mix-long-context` | No license; ungated [V] | Repo-level code, Dolma-2-tokenized, 130.2B [C] | 130B [C] | packed 16k | Unknown provenance and Dolma-2 token ids. Not recommended. | Locus-1 |

### Not available or excluded

- **Gated, excluded by our rule:** `institutional/institutional-books-1.0` (gated=auto; about 983k public-domain
  volumes, ~242B tokens [E]; the single biggest book pool if the policy ever allows it), all of
  `bigcode/the-stack*`, `bigcode/starcoderdata`, `nvidia/Nemotron-Pretraining-Code-v1/v2`, `nvidia/Nemotron-CC-Math-v1`,
  `free-law/Caselaw_Access_Project`.
- **Text not included:** `storytracer/US-PD-Books` (texts removed at Internet Archive's request; metadata only),
  `nvidia/Nemotron-Pretraining-Code-v3` (metadata only), `HuggingFaceTB/stack-edu` (metadata only, text on S3;
  but Dolma 3's `stack_edu` copy, our stage-1 source, does include text).
- **Not found on HF (401/404 on the obvious ids):** `togethercomputer/Long-Data-Collections`, `big-patent/big_patent`,
  `common-pile/courtlistener_filtered`, `PleIAs/US-PD-Books`, LongWanjuan (OpenDataLab only, not HF),
  LongPajama, original LongAttn and Quest releases (only third-party tokenized derivatives such as
  `aklein4/longattn-*`), `allenai/dolma3_longmino_mix-50B-1125`.
- **Non-commercial:** `pile-of-law/pile-of-law` (CC-BY-NC-SA). Excluded.
- **SmolLM3** released no separate long-context set. Its blog says the 4k->32k->64k stages (50B tokens each) used
  the decay mixture at longer length with upsampled math/code/reasoning. Upsampling code repos, books and long
  web pages "did not further improve RULER or HELMET" [V: hf.co/blog/smollm3].

## 2. Reusing our stage-1 sources without truncation

### 2a. What we already have

`scripts/data/prepare.py` tokenizes **whole documents**: no truncation, each doc followed by EOS 151643, then
concatenated into uint32 shards. `ohara/pretrain/data.py` (`_Part`) then cuts **fixed `seq_len` windows** from
that stream. So the shards already hold every long document intact. At seq_len 4k a 200k-token book was simply
spread over 49 consecutive windows. Nothing has to be re-downloaded or re-tokenized for long-context reuse.

What is missing is *selection*. A 128k window over the raw stream of, say, `dclm` packs about 60 short docs,
which is short-context data at long length (that is fine for the replay share). For the long share:

1. **Document index**: one linear pass per shard over EOS positions writes `(start, length)` spans, as an
   `.idx` next to each `.bin`. This costs one read of the data, with no tokenizer involved.
2. **Long parts**: write new token-bin parts (e.g. `books/long-32k/`) that hold only spans with
   `length >= min_long_doc`, sorted into length buckets like Longmino's `2e13..2e20`. The existing `_Part`
   and `MixtureBatches` read them unchanged.
3. **Packing**: with plain windowing, a 256k window over a stream of >=64k docs usually contains 2-4 docs and
   cuts the first and last mid-document. Better: best-fit packing of whole docs into `seq_len` bins (OLMo 3
   does this), with intra-document attention masking. If masking isn't available, at least start windows at
   doc starts and allow cross-doc attention. Documents longer than `seq_len` should be split into consecutive
   `seq_len` windows, not dropped.
4. **Exclusions**: drop (a) the 29.9k decontam ids already in the manifest and (b) the long-context eval
   blocklist in section 4.
5. **Deduplicate the Dolma 3 sources first (important, [V]).** `allenai/dolma3_mix-6T` materializes its
   upsampling as *adjacent identical records*. In 40k-record reads I measured every record stored 4x
   back-to-back in `stack_edu-Python` (2 shards) and `stack_edu-JavaScript`, and 2x in `stack_edu-Java`,
   `rpj-proofpile-arxiv` and `dolma1_7-wiki-en`. `olmocr_science_pdfs-*` and `dolma3_longmino_pool` had no
   duplicates. `prepare.py` keeps them, so our shards hold `doc EOS doc EOS doc EOS doc EOS`. At 4k this
   already put many short code files 4x inside one window, a free copy task. At 32k-256k it is worse: whole
   2x-copied arXiv papers sit inside one window, so the second half of the context is a verbatim repeat. That
   trains copying, not long-range use, and lowers long-context loss for the wrong reason. Before building
   long parts, drop spans whose hash equals the previous span's (no source ids are kept in the shards, so
   hash the token span). Use ids (`blob_id`/`id`) when re-reading the source. This also means stage-1 arXiv,
   wiki and Stack-Edu had about 2-4x fewer *unique* tokens than counted. Record it in
   docs/pretrain/INCIDENTS.md.

### 2b. Which stage-1 sources contain long documents

Measured in 1b; tokens are in the full HF pool, not only the part we tokenized.

| Source | Long-doc content | Verdict |
|---|---|---|
| `books` (CP Gutenberg + pre-1929) | ~95% of tokens are in docs >32k; ~60% in >128k | **Best natural >128k source we already own.** Only ~6B of 16B was consumed in stage 1. |
| `pdfs` (olmOCR science PDFs in dolma3_mix-6T) | ~40% of tokens >32k, 10-26% >128k | Large pool, but the same crawl as `dolma3_longmino_pool`. Either use Longmino's ready-made buckets or index our shards, not both. |
| `arxiv` (Dolma 3 RPJ/proof-pile arXiv) | 54% 8-32k, 13% 32-128k, 5% >128k (~1B unique) | Good for 32k. Stitch by category/author for longer. Dedupe the 2x copies. |
| `pes2o` | 54% 8-32k, ~1% >32k | 32k stage only |
| `stack_edu` | Files are short, but records carry `repo_name` and `path` [V], so repos can be concatenated. Files are **not** grouped by repo, either within a Dolma 3 shard (37.5k unique files -> 35.5k repos) or in `HuggingFaceTB/stack-edu` metadata (400k rows -> 320k repos), so per-shard stats understate repo size: one shard gives 9% of tokens in 8-32k repos and ~6% in >32k [S, lower bound]. After a global group-by I'd expect ~25-40% of tokens in repos >= 8k, ~10-20% (~12-25B) >= 32k and a few B >= 128k [E, low confidence]. Stack-Edu keeps only the "educational" files of each repo, so repos are sparse. | Main open code source for long context. The repo-size histogram needs one global group-by over the `repo_name`/`length_bytes` metadata (~a few GB, 1-2 h); I didn't run it here. |
| `finemath` | 8% of tokens in >32k docs (~2.5B) | Small long tail (long math pages) |
| `dclm` | 19% 8-32k; 2.7% 32-128k | Replay. A source of 8-32k docs for the 32k stage only. |
| `megamath_web_pro`, `wiki`, `stackexchange` | ~no docs >32k | Replay only |
| `fineweb_edu` | 11% 8-32k, 4.4% 32-128k (~18B in the 350BT sample) | Useful 8-32k and 32-64k web pool for the 32k stage, and a long-ish replay source |
| `code_web`, `dolmino` | 93-95% <8k; <1.5% >32k | Replay only |

Takeaway: from what we already own, natural >32k text is about **15B (books) + 3.5B (arXiv, unique) + ~160B (PDF pool) + ~18B (FineWeb-Edu)**.
Natural >128k is about **10B books + 1B arXiv + ~50B PDFs**. Beyond the PDFs, the >128k tail is books, so
add Longmino/FinePDFs/USGPO/SEC rather than leaning on stage-1 web sources.

## 3. Recommended mixes

Rules: (i) every source in the long share has docs >= the stage's `min_long_doc`; (ii) within the long share,
weight toward docs near the target length (ProLong and OLMo 3 both find that docs much shorter than the window
add little); (iii) replay = the existing stage-1 `DECAY` mix packed at the stage length (`_with_replay` in
sources.py); (iv) no long source above ~35% of a stage, for domain diversity (PDF-only mixes did not transfer to
RULER for Mellum2, and SmolLM3 found little gain from long-doc upsampling, so diversity and replay quality
matter as much as length). All numbers are [E] allocations, with sources sized in sections 1-2.

### Stage 32k: 30B tokens, 18B (60%) from docs >= 8k

| Source | Length filter | Tokens | Notes |
|---|---|---|---|
| Longmino pool PDFs (`2e13`, `2e14`, `2e15`) | 8-64k | 7.0B | Add `2e13` (8-16k), which sources.py's `longmino_32k` currently skips |
| FinePDFs-edu (eng) | 8-64k, `is_truncated=False` | 2.5B | MinHash against Longmino |
| Code: Dolma 3 `stack_edu` concatenated by repo | repo >= 8k | 2.5B | Order files by path, dependencies first if cheap, with `# path` headers |
| arXiv (stage-1 `arxiv` + CP arXiv) | >= 8k | 1.5B | |
| Books (stage-1 `books` + PG19 train, dedup) | >= 8k | 1.5B | |
| Legal/financial/gov: SEC 10-K, USPTO, CP caselaw, Hansard | >= 8k | 1.5B | ~0.5 SEC, 0.5 USPTO, 0.3 caselaw, 0.2 Hansard |
| Longmino synthetic REX + CWE | 32-64k | 1.5B | **See section 4: CWE mirrors a RULER task.** Keep <= 5% of the stage, or replace with own synthetic. |
| **Replay** (DECAY mix incl. Dolmino, FineMath-4+, Stack-Edu files) | any | 12.0B | |

### Stage 128k: 20B tokens, 14B (70%) from docs >= 32k

| Source | Length filter | Tokens |
|---|---|---|
| Longmino PDFs `2e15`-`2e17` (32-256k), weighted to 64k+ | >= 32k | 5.0B |
| FinePDFs-edu / FinePDFs | 32k-256k | 2.5B |
| Books: stage-1 books + LoC + DOAB + PG19 train | >= 32k | 2.5B |
| Code repos (`stack_edu` by repo) | repo >= 32k | 1.5B |
| SEC 10-K (whole filings + CIK concatenations) + USGPO + USPTO + Hansard | >= 32k | 1.3B |
| arXiv >= 32k, plus papers stitched by category/author | >= 32k | 0.5B |
| Synthetic long tasks (own multi-doc QA / retrieval; see 3e) | 64-128k | 0.7B |
| Short: 8-32k long docs from the 32k pool | 8-32k | 1.5B |
| Replay (DECAY mix) | any | 4.5B |

### Stage 256k: 20B tokens, 14B (70%) from docs >= 64k

| Source | Length filter | Tokens |
|---|---|---|
| Longmino PDFs `2e16`-`2e17` (64-256k) | 64-256k | 3.0B |
| Longmino PDFs `2e18`-`2e19` (256k-1M) | 256k-1M | 3.0B |
| FinePDFs-edu / FinePDFs | 128k-1M | 2.0B |
| Books >= 64k natural (CP books, LoC, DOAB, PG19) + **stitched books** (same author/series) | >= 64k | 2.5B |
| Code: large repos >= 64k + stitched multi-repo (same org, or repo + its dependencies) | >= 64k | 1.5B |
| USGPO long volumes, SEC CIK concatenations (all 10-Ks of one company, by year) | >= 64k | 1.0B |
| Synthetic long tasks at 128-256k (stitched-context retrieval, multi-doc QA, NExtLong-style hard-negative extension) | 128-256k | 1.0B |
| Short: 32-64k docs | 32-64k | 1.5B |
| Replay (DECAY mix) | any | 4.5B |

### Stretch 1M: ~12B tokens, ~7B (60%) from docs >= 256k

| Source | Tokens |
|---|---|
| Longmino `2e19` + `2e20` (512k-1M+), after a strict quality pass (many 1M+ PDFs are catalogs, tables, data dumps) | 2.0B |
| FinePDFs >= 512k (same filtering) | 0.8B |
| USGPO unfiltered >1M volumes (Congressional Record issues, hearing collections) | 0.7B |
| Stitched books: author/series omnibus volumes of ~0.5-1M tokens (Gutenberg + pre-1929 + LoC) | 1.5B |
| Repo concatenation: org-level or monorepo + dependencies, >= 256k | 1.0B |
| Synthetic: NExtLong-512K-style, or own multi-hop retrieval over 1M stitched contexts | 1.0B |
| 64k-256k natural docs | 2.0B |
| Replay (DECAY mix) at 1M **plus a share of 4k sequences** (Nemotron 3 Nano mixed 512k and 4k sequences to keep short scores) | 3.0B |

### 3e. Is there enough natural text? (honest answer)

- **>32k:** plenty. Longmino 346B + FinePDFs ~550B + Common Pile ~70B + SEC ~9B. Most of it is PDFs, so
  diversity rather than quantity is the constraint.
- **>128k:** about **400B tokens** of open, ungated text (Longmino 144B, FinePDFs ~230-290B, Common Pile/books
  ~30B, USGPO ~15B). That is roughly 30x what the 128k stage needs. Even outside PDFs, books, government text
  and SEC give ~45B. **Enough.**
- **>256k:** roughly **150-200B tokens** (Longmino 83.5B verified; FinePDFs and USGPO estimated). Quantity is
  enough for a 14B long share. But >80% is OCR'd PDFs, and natural >256k *books* are only a few B. Natural
  >256k code effectively doesn't exist in open, ungated form. **Quantity is enough; diversity is not.** Stitch
  books and code.
- **>1M:** about **30-80B tokens, but only ~15-25k documents** (Longmino 12.2k docs / 26.9B verified, plus a few
  thousand FinePDFs/USGPO). Many are tables or registries. For 1M, natural data cannot cover the long share on
  its own; plan on stitching and synthesis for at least half of it.

Strategies for the gaps, in priority order:

1. **Repo concatenation** (ProLong, DeepSeek-Coder, Qwen2.5-Coder): files of one repo ordered by path or
   dependency, with path headers. For 256k+: one org's repos, or a repo plus its vendored dependencies.
2. **Book stitching**: concatenate by author, series, or LoC/BISAC subject, with title separators. This makes
   0.5-1M "omnibus" documents in which characters and themes recur.
3. **Paper stitching**: arXiv papers by category plus citation graph (a paper followed by its in-corpus
   references), or by author.
4. **Filings stitching**: all 10-Ks of one CIK by year, 1993-2024 (natural cross-year references), or
   USGPO hearings by committee.
5. **Synthetic tasks** (keep <= 10% of tokens): (a) retrieval/kv-lookups placed in real long text (NIAH-style,
   but **not** in RULER's exact formats); (b) multi-doc QA where questions are written about one stitched
   component and placed at the end (Quest/LongMIT/NExtLong-style); (c) hard-negative interleaving (NExtLong).
   Build them on our own replay data so that licenses stay clean.

## 4. Contamination

The eval-to-corpus mapping comes from a sub-agent's web research. RULER, HELMET, InfiniteBench, LongBench v2
and BABILong were read from the papers/repos; NoCha only at summary level; LongBench v1 and SCROLLS are from
memory and unverified.

| Benchmark (HF id) | Contexts drawn from | Our corpora at risk | Exclude |
|---|---|---|---|
| RULER (github NVIDIA/RULER) | NIAH: Paul Graham essays or noise. QA: SQuAD, HotpotQA. VT/CWE/FWE synthetic. | Web crawls (DCLM, FineWeb-Edu), Wikipedia | paulgraham.com pages and copies. SQuAD/HotpotQA dev paragraphs. **Don't train on RULER-format synthetic tasks:** Longmino's `synth_cwe` is a "common word extraction" task, the same as RULER CWE. It is fine for capability but inflates RULER, so report RULER with and without it. |
| LongBench v2 (`zai-org/LongBench-v2`) | Annotator-uploaded PDFs: papers, textbooks, novels, legal, financial and government reports, manuals, code repos at fixed commits, grammar books | FinePDFs, Longmino, arXiv, SEC, USGPO, caselaw, GitHub | No document list exists. Run 13-gram decontamination of all long sources against the released 503 contexts and drop matches. |
| HELMET (`princeton-nlp/HELMET`) | KILT Wikipedia (RAG), MS MARCO (rerank), ALCE, NarrativeQA (Gutenberg + IMSDb), InfiniteBench, Multi-LexSum (court filings), ICL sets, synthetic JSON KV | Gutenberg/PG19/CP books, caselaw, wiki | NarrativeQA test Gutenberg ids and IMSDb scripts. Multi-LexSum case documents. The Wikipedia overlap cannot be avoided; accept it. |
| NoCha | 63 novels from 2023-24 (copyrighted) + 4 classics (Anne of Green Gables, Little Women, The Great Gatsby, Sherlock Holmes) | Gutenberg/CP books for the 4 classics | Drop those 4 Gutenberg texts. Keep all post-2022 trade fiction out (we don't use Books3/SlimPajama books). |
| InfiniteBench (`xinrongzhang2022/InfiniteBench`) | Novels with names substituted, IMSDb scripts, PyPI packages (Code.Debug), synthetic kv/math | Gutenberg/PG19, code repos | Find the original novels with non-entity 13-gram matching and drop them. Drop the Code.Debug PyPI packages from repo concatenations. |
| BABILong (`RMT-team/babilong`) | bAbI facts in **PG19 test** books | PG19, Gutenberg | PG19 test (100 books) and validation (50) by Gutenberg id, from every Gutenberg-derived source |
| LongBench v1 / SCROLLS / ZeroSCROLLS (unverified) | NarrativeQA, Qasper (arXiv/S2ORC), GovReport (GAO/CRS), QMSum (meetings + parliament), QuALITY/SQuALITY (Gutenberg + Slate), MultiNews, RepoBench/LCC (GitHub) | arXiv, peS2o, USGPO, Hansard, Gutenberg, stack_edu | Test-split documents: Qasper arXiv ids, GovReport report ids (USGPO GAO/CRS), QuALITY/SQuALITY Gutenberg ids, RepoBench repos |

Action list:

1. Build **one Gutenberg-id blocklist**: NarrativeQA, QuALITY, SQuALITY, PG19 val/test, NoCha classics, and
   InfiniteBench originals as far as they can be identified. Apply it to `books`, PG19 and anything stitched
   from them.
2. Run 13-gram (or MinHash) decontamination of every long source against the released contexts of LongBench
   v1/v2, HELMET, InfiniteBench, ∞Bench, SCROLLS and ZeroSCROLLS. Fold the hits into the existing
   exclusion-list machinery (`_exclusions` in data.py).
3. URL-level drop: paulgraham.com, gao.gov/crs reports matching GovReport ids, IMSDb.
4. Keep synthetic tasks out of RULER's exact templates. Report RULER with and without Longmino CWE.

## 5. Top picks

1. `allenai/dolma3_longmino_pool`: verified bucketed 639B, 144B >128k, already wired into sources.py.
2. `HuggingFaceFW/finepdfs-edu` / `finepdfs`: 1.19T English tokens, ~45% of tokens >32k, with quality scores.
3. Our own `books`, plus `common-pile/library_of_congress_filtered`, `doab_filtered` and `pg19` train (dedup):
   the natural non-PDF >128k text.
4. Dolma 3 `stack_edu` concatenated by `repo_name`: the only open, ungated, license-clean repo-level code.
5. `PleIAs/SEC` (CC0) and `common-pile/usgpo`: financial and government long docs, including natural >1M.
6. Synthetic at <= 10%: Longmino REX (not CWE) and own NExtLong/Quest-style tasks.

## Sources consulted

- HF Hub API and dataset cards (2026-11-05): all ids above; Longmino pool/mix READMEs; FinePDFs and
  FinePDFs-Edu cards; ProLong cards; PleIAs/SEC card; storytracer/US-PD-Books card; NExtLong card.
- SmolLM3 blog: https://huggingface.co/blog/smollm3
- OLMo 3 long-context summary (secondary): https://books-1k9.pages.dev/en/olmo-3/long-context-extension;
  report arXiv:2512.13961. Mellum2 non-replication: https://arxiv.org/pdf/2605.31268
- Nemotron 3 Nano blog: https://huggingface.co/blog/nvidia/nemotron-3-nano-efficient-open-intelligent-models
- Eval sources: https://github.com/NVIDIA/RULER, https://arxiv.org/html/2412.15204 (LongBench v2),
  https://arxiv.org/html/2410.02694v3 (HELMET), https://github.com/marzenakrp/nocha,
  https://arxiv.org/html/2402.13718 (InfiniteBench), https://github.com/booydar/babilong
- Sampling scripts (not in repo): /tmp/lcdata_q/{sample,rg,tc,dupchk,d3repo,repos2}.py
