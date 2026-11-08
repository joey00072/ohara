# Long-context continued-pretraining data for Ohara-D28-A1B

Research date: 2026-11-05. Scope: open, ungated training data for 4k → 32k → 128k → 256k, optionally 1M. Repository inspected read-only except this report; no commits, pushes, branch changes, or writes to `ref/`.

## Decision

Use **`allenai/dolma3_longmino_pool` as the primary natural-document reservoir**, supplemented by the existing public-domain books, license-filtered Common Pile scientific/legal/government data, and repository reconstruction from Common Pile Stack v2. Do not mistake the 50B/100B *training mixtures* for the much larger pool. The pool reports **605.3B natural PDF tokens plus 32.87B synthetic tokens**, approximately its advertised 639B total. Natural PDFs alone include **117.4B at 128k–1M and 26.9B above 1M**. Thus raw natural supply is sufficient beyond 128k and 256k, and plausibly even for a modest 1M stage. What remains unproven is how much survives Qwen3 retokenization, quality filtering, document reconstruction, and decontamination. These are published source-token counts, not audited Qwen3 counts. [Longmino pool card](https://huggingface.co/datasets/allenai/dolma3_longmino_pool)

A 60–70% long-document share is feasible without synthetic documents at the first three stages. Synthetic retrieval/QA should teach useful dependencies rather than fill a presumed volume shortage. The final section gives both a diversified mix and a quantified Longmino fallback when optional domains underdeliver.

## Evidence conventions and method

- **V**: verified repository/API state or local code behavior. **P**: publisher-reported statistics, verified in its card/report but not independently recounted. **M**: measured on a bounded sample. **E**: explicit estimate or proposed training budget. **U**: unknown; never means zero.
- Bucket convention: `[8,192,32,768)`, `[32,768,131,072)`, `[131,072,1,048,576)`, and `≥1,048,576`. The user's “>1M” is represented by the last bucket; exact-boundary records are included there. B = 10^9 tokens. Distinguish a natural document, reconstructed repository/book, synthetic composite, and packed training sequence.
- Queried unauthenticated HF Hub dataset metadata and cards, including `gated`, license tags, revision SHA, and filenames. A **401** on a guessed ID does not establish whether it is nonexistent, private, or inaccessible. No credentials or gated mirrors were used to circumvent access.
- Used small HF dataset-viewer samples, bounded HTTP compressed prefixes, and Qwen3 retokenization with `uv run --no-sync python -I`. No complete large data shards were downloaded. Temporary research material is under `/tmp/ohara-lc-*`; source revisions below make the report independent of temporary retention.
- Sampled three initial records from one science/math shard in each Longmino exponent directory. This verifies availability/schema and catches failure modes; **it is not a representative corpus distribution**. For FinePDFs, attempted small dataset-viewer and parquet-column reads; successful measurements are distinguished below from full-corpus published statistics.
- No Weaver graph writes: the single-output-file restriction takes precedence over the general research-graph workflow.

## 1. Best quantified candidate: Longmino

All three repos below return `gated=false`, with ODC-BY licensing (underlying document rights still vary). Natural pool buckets are from the publisher's table, in the OLMo tokenizer convention. The sum of rounded entries is 638.17B including synthetic augmentation, so use “about 639B,” not an exact independently verified total.

| HF repo | Total (P) | 8–32k natural | 32–128k natural | 128k–1M natural | ≥1M natural | Report / assessment |
|---|---:|---:|---:|---:|---:|---|
| [`allenai/dolma3_longmino_pool`](https://huggingface.co/datasets/allenai/dolma3_longmino_pool) | ~639B | 259B | 202B | 117.4B | 26.9B | OLMo 3 candidate pool; long extracted PDFs, broad subjects despite `science_pdfs` prefix; highest priority |
| [`allenai/dolma3_longmino_mix-50B-1025`](https://huggingface.co/datasets/allenai/dolma3_longmino_mix-50B-1025) | 50B | 4.12B labeled PDF slice | 4.81B labeled PDF slice | U | U | OLMo 3 7B actual mixture; also 8.02B CWE/REX and 33B midtraining replay; do not treat all 50B as long natural data |
| [`allenai/dolma3_longmino_mix-100B-1125`](https://huggingface.co/datasets/allenai/dolma3_longmino_mix-100B-1125) | 100B | U (no counts in card) | U (no counts in card) | U | U | OLMo 3 32B actual mixture; use pool for custom lengths, not the Dolmino midtraining repo accidentally named in one pool-card link label |

The mixture bucket entries describe labeled ingredients, not a measured post-processing histogram. In the 50B mixture, token/doc ratios for those ingredients are below some nominal source intervals; do not use its labels to certify every emitted record's length. See the [OLMo 3 report](https://arxiv.org/abs/2512.13961) for training experiments. OLMo's recipe is evidence for this source, not evidence that our more aggressive 60–70% natural share is optimal.

### Natural pool detail and capacity

| Published source bucket | Natural tokens (P) | Documents (P) | Likely directory suffix (V/M) |
|---|---:|---:|---|
| 8–16k | 144B | 12.7M | `2e13` |
| 16–32k | 115B | 5.06M | `2e14` |
| 32–64k | 106B | 2.30M | `2e15` |
| 64–128k | 96B | 1.05M | `2e16` |
| 128–256k | 60.8B | 342K | `2e17` |
| 256–512k | 35.1B | 97.1K | `2e18` |
| 512k–1M | 21.5B | 30.2K | `2e19` |
| ≥1M | 26.9B | 12.2K | `2e20` |
| Synthetic REX / CWE, nominal 32–64k | 24.1B / 8.77B | 492K / 189K | `synth_rex` / `synth_cwe` |

`2eN` corresponds to the lower power-of-two boundary in the sampled directories. In Qwen3 tokens, observed lengths were:

| Suffix | Three measured Qwen3 document lengths (M) |
|---|---|
| `2e13` | 11,434; 9,258; 10,841 |
| `2e14` | 25,712; 26,904; 30,302 |
| `2e15` | 45,078; 36,269; 45,027 |
| `2e16` | 85,068; 73,426; 74,777 |
| `2e17` | 167,695; 274,385; **4** |
| `2e18` | 422,749; 474,793; 383,604 |
| `2e19` | 698,429; 805,824; 933,386 |
| `2e20` | 1,138,612; 2,923,021; 1,257,506 |

Retokenization crosses nominal boundaries; the four-token record is an actual short/malformed-content warning, not a valid long example. The first sampled `2e20` URL is an RCSB PDB validation PDF; its stored English score was ~0.272 and education score ~0.0044. Very large records can be repetitive tables/validation output rather than useful prose. Reject low-language-confidence, low-entropy, repetitive, numeric-dominated and empty records; inspect sampling strata independently.

Raw ≥128k capacity is 144.3B; ≥256k is 83.5B; ≥512k is 48.4B; ≥1M is 26.9B. A 14B long slice needs ~9.7%, 16.8%, 28.9%, or 52.0% retention respectively if restricted to those thresholds. Our 256k requirement is only ≥64k, so its eligible pool is still larger. A 70B stage with a strict ≥1M natural share of 70% would need 49B: **the published ≥1M pool alone cannot supply it in one pass**. Do not conflate sufficient lower-budget supply with unlimited high-quality unique data.

## 2. Other natural and reconstructed corpora

### Prepared long-context mixtures, PDFs, and books

| HF repo / access and licensing (V unless noted) | Total and requested buckets | Domain / quality / use in reports |
|---|---|---|
| [`princeton-nlp/prolong-data-64K`](https://huggingface.co/datasets/princeton-nlp/prolong-data-64K), ungated; no dataset license tag | **31B Llama-3 tokens (P)**, packed at 65,536. 6.4B repo-code + 6.4B books at fixed 64k; natural-document bucket totals U. Packed sequence length is not document length. | [How to Train Long-Context Language Models (Effectively)](https://arxiv.org/abs/2410.02660). Strong recipe baseline, but token IDs must be decoded with the original tokenizer and re-encoded; constituent rights include SlimPajama books and Stack, so not the default open-data choice. |
| [`princeton-nlp/prolong-data-512K`](https://huggingface.co/datasets/princeton-nlp/prolong-data-512K), ungated; no license tag | **31B (P)** packed at 524,288. Fixed long code 3.2B, long books 2.1B; fixed 64k code 3.2B and books 4.2B; remaining subsets variable. These are component/packing counts, **not** a 31B natural ≥128k corpus. | Same ProLong report. MDS stores `input_ids` and per-document `indices`; recover boundaries before reuse. Both releases include web, wiki, StackExchange, arXiv, OpenWebMath, textbooks, and Tulu. |
| `togethercomputer/Long-Data-Collections`: canonical API returned 401 | Original availability/license not verified; historical usage is verified via [Together's model card](https://huggingface.co/togethercomputer/LLaMA-2-7B-32K). | Earlier LLaMA-2-7B-32K recipe. Do not build a download plan around this inaccessible canonical ID. |
| [`emozilla/Long-Data-Collections-Pretrain-Without-Books`](https://huggingface.co/datasets/emozilla/Long-Data-Collections-Pretrain-Without-Books), ungated, no license tag; [`sxiong/DHSA_Long-Data-Collections`](https://huggingface.co/datasets/sxiong/DHSA_Long-Data-Collections), ungated, MIT tag | Mirror has **9,383,848 pretrain records (P)**. DHSA reports length-bin counts, enabling the numerical bounds below; aggregate tokens U. | arXiv, RedPajama, Pile, UL2/Oscar, NI and P3. Inspect original constituent permissions; a mirror's MIT tag does not settle them. DHSA's report uses its rebucketed release. |
| [`deepmind/pg19`](https://huggingface.co/datasets/deepmind/pg19), ungated, Apache-2.0 tag; public-domain source books | **28,602 train books**, 50 validation, 100 test; ~11.45GB serialized training data (P). **~2.9–3.8B subword tokens (E)** from ~3–4 bytes/token; all four natural bucket totals U. | [Compressive Transformers](https://arxiv.org/abs/1911.05507); useful coherent narrative, small and historically narrow. HF canonical repo uses a loading script/external files, not native training parquet. Reserve eval books by Gutenberg ID. |
| [`common-pile/project_gutenberg_filtered`](https://huggingface.co/datasets/common-pile/project_gutenberg_filtered), ungated; card describes public-domain Gutenberg data, no unified license tag | **55,454 records, 20.1GB** in card; consolidated training inventory reports **5.7B unique tokens (P)**. Four bucket totals U. | Common Pile / Comma v0.1; already Ohara stage 1. Strong books option; overlaps PG19 and other scans. |
| [`common-pile/pre_1929_books_filtered`](https://huggingface.co/datasets/common-pile/pre_1929_books_filtered), ungated; US public-domain selection, no uniform license tag | **124,898 records, 46.3GB**; consolidated training inventory **12.4B unique tokens (P)**. Four bucket totals U. | Common Pile / Comma; already stage 1. OCR quality and edition duplication need filtering. |
| [`institutional/institutional-books-hl`](https://huggingface.co/datasets/institutional/institutional-books-hl), **auto-gated**, license tag absent | Not counted toward available supply; gated card could not be read anonymously. Bucket totals U. | Potential institutional book reservoir, but fails our ungated requirement even if underlying books are public domain. |
| [`HuggingFaceFW/finepdfs`](https://huggingface.co/datasets/HuggingFaceFW/finepdfs), ungated, ODC-BY | **2,918.79B tokens / 475,019,140 docs**, of which English **1,190.65B / 206,917,556 docs (P)**. Full-corpus bucket totals U; measured two-shard counts and explicitly provisional projections are below. `token_count` allows a cheap column-only histogram. | [FinePDFs card and experiments](https://huggingface.co/datasets/HuggingFaceFW/finepdfs). Broad scientific, legal, educational, administrative PDFs; filtered and deduplicated, still extraction gaps. A major optional source, **not currently Ohara's `pdfs` definition**. |
| [`allenai/olmOCR-mix-0225`](https://huggingface.co/datasets/allenai/olmOCR-mix-0225), ungated, ODC-BY | **266,135 pages / 105,504 source docs (P)**; up to three randomly extracted pages per PDF. Long-document bucket totals inapplicable: these are pages, not complete books/PDFs. | [olmOCR](https://olmocr.allenai.org/papers/olmocr.pdf) OCR-model training data. Not billions of long LM training tokens. |
| [`allenai/olmOCR-mix-1025`](https://huggingface.co/datasets/allenai/olmOCR-mix-1025), ungated, ODC-BY | **270,250 pages (P)**, including 2,288 eval pages. Total LM tokens and four long-document buckets U; no basis to assume full documents. | OCR supervision across docs/books/transcripts/archives; use the Dolma extracted documents instead. |

FinePDFs has a card inconsistency: one field description calls `token_count` GPT-2 tokens, while the following explanation identifies Llama-3.2. Confirm the actual release counter before treating its counts as a tokenizer conversion oracle. Its ~8k OCR model context is a **page extraction setting**, not evidence that resulting whole documents are truncated at 8k. Respect the provided test split and verify missing-page rates. The viewer returned HTTP 500 in this audit, so no viewer-derived FinePDFs histogram is claimed.

### FinePDFs: measured parquet length-column sample

Selected three of the **579 English train parquet files** with `random.Random(42).sample(files, 3)` over the API filename order. Two reads succeeded; the third failed with a connection/BrokenPipe error and was not replaced. Read parquet metadata plus **only `token_count`**, with HTTP ranges and per-file transfer limits; successful reads transferred **3,572,766 and 4,065,868 bytes**, not whole PDF/text shards. This is a larger length sample than the text samples, but still only two shard clusters with an incomplete third draw.

| Bucket | Measured documents (M) | Measured source tokens (M) | Share of measured tokens | Provisional English-corpus tokens (E) |
|---|---:|---:|---:|---:|
| <8k | 663,228 | 1.149950B | 24.67% | ~293.7B |
| 8–32k | 87,996 | 1.328838B | 28.51% | ~339.4B |
| 32–128k | 19,293 | 1.157590B | 24.83% | ~295.7B |
| 128k–1M | 3,397 | 0.856331B | 18.37% | ~218.7B |
| ≥1M | 86 | 0.168947B | 3.62% | ~43.2B |
| **Total** | **774,000** | **4.661655B** | **100%** | **1,190.65B publisher English total** |

**Projection method:** multiply each measured token share by the card's 1,190.65B English total. Rounded projected entries are a rough planning estimate, **not verified full-corpus buckets or Qwen3 counts**; no statistical confidence interval is defensible with two successful shard clusters and possible snapshot-dependent tail variation. No text quality audit was performed on these 774k documents. Therefore these estimates support prioritizing a full length-column inventory, not promising 43B clean million-token prose. The `token_count` tokenizer ambiguity in the card remains unresolved.

Successful sample paths at the pinned FinePDFs revision: `data/eng_Latn/train/001_00014.parquet` (364,000 docs), `data/eng_Latn/train/002_00081.parquet` (410,000 docs). Failed path: `data/eng_Latn/train/000_00025.parquet`. Per-shard bucket-token vectors, including <8k first, are `[543711648, 671355201, 611346981, 414322787, 89928287]` and `[606238518, 657482495, 546242526, 442007993, 79018591]`.

### Together/DHSA numerical bucket bounds

The [DHSA mirror card](https://huggingface.co/datasets/sxiong/DHSA_Long-Data-Collections) reports, for pretraining only, 7,535,586 records below 8k; 1,130,845 at 8–16k; 513,851 at 16–32k; 164,096 at 32–64k; 32,540 at 64–128k; and 6,930 ≥128k. Multiplying counts by interval endpoints gives **hard interval bounds in the mirror's Llama-3.1 token convention** (assuming its published classification is correct):

| Requested bucket | Tokens (E from P counts) |
|---|---:|
| 8–32k | **17.68–35.37B** |
| 32–128k | **7.51–15.02B** |
| 128k–1M | U: ≥128k bucket is not split at 1M |
| ≥1M | U |
| Combined ≥128k | At least **0.908B**, no finite upper bound from counts alone |

Much of this mixture is short, and instructions may be materialized many-shot prompts. These lengths do not necessarily denote one natural document. BookSum and Natural Questions live in its separate fine-tuning portion; do not mix their statistics into the pretrain table.

### Common Pile: usable domain reservoirs with actual token totals

The umbrella guesses `common-pile/common-pile`, `/arxiv`, `/caselaw`, `/github`, and `/wiki` were inaccessible (401). Actual IDs are below. All listed actual repos were **ungated in the API**. Most omit a unified HF license tag, but their cards describe document-level licenses/provenance. The **unique-token** column comes from the [consolidated Comma training inventory](https://huggingface.co/datasets/common-pile/comma_v0.1_training_dataset), using its own 64k-vocabulary tokenizer, **before repeat weights**. For each row the inventory refers to the filtered training ingredient; raw-card docs/bytes describe a different version, not a denominator for those tokens. The four requested document-length token buckets are **U for every row** unless reconstructed and recounted. Do not invent them from the domain or its average length.

| Actual raw HF ID (filtered counterpart generally `_filtered`) | Raw docs / UTF-8 GB (P) | Unique filtered tokens (P) | Rights / domain / long-context value |
|---|---:|---:|---|
| [`common-pile/arxiv_papers`](https://huggingface.co/datasets/common-pile/arxiv_papers) | 321,336 / 21 | 6.0B | CC BY/BY-SA/CC0 subset, full papers converted from LaTeX. Good technical/math, smaller than all arXiv. |
| [`common-pile/pubmed`](https://huggingface.co/datasets/common-pile/pubmed) | 4,068,867 / 158.9 | 36.6B | CC BY/BY-SA/CC0 PMC papers, nXML → markdown. Many papers fit below 32k; select long reviews/supplements. |
| [`common-pile/uspto`](https://huggingface.co/datasets/common-pile/uspto) | 20,294,152 / 1,003.4 | 157.4B | Card describes US public-domain patents; long descriptions/claims and preserved equations; near-duplicate patent families and boilerplate are major risks. |
| [`common-pile/caselaw_access_project`](https://huggingface.co/datasets/common-pile/caselaw_access_project) | 6,919,240 / 78 | 19.7B | Public-domain selection of CAP + CourtListener. Long opinions exist; most cases are not 128k documents. |
| [`common-pile/usgpo`](https://huggingface.co/datasets/common-pile/usgpo) | 2,732,677 / 74.5 | 8.8B | US government publications: hearings, budgets, Federal Register, reports. Check package/granule boundaries before stitching. |
| [`common-pile/regulations`](https://huggingface.co/datasets/common-pile/regulations) | 225,196 / 6.1 | 1.4B | Agency regulatory documents. Preserve document-level provenance; government hosting alone does not license all public comments. |
| [`common-pile/wikimedia`](https://huggingface.co/datasets/common-pile/wikimedia) | 63,969,938 / 90.5 | 15.8B | CC BY-SA, multilingual. Usually short articles; keep as replay or explicitly reconstructed topic collections. |
| [`common-pile/wikiteam`](https://huggingface.co/datasets/common-pile/wikiteam) | 219,139,368 / 437.5 | 4.3B | CC BY/BY-SA/PD selection, noisy community wikis. Much raw data is filtered out. |
| [`common-pile/biodiversity_heritage_library`](https://huggingface.co/datasets/common-pile/biodiversity_heritage_library) | 42,418,498 / 96 | 9.8B | PD scientific/historical scans. **Viewer schema proves page records**, with `item_id`, `page_id`, `page_num`; reconstruct volumes, do not call 42M records books. |
| [`common-pile/doab`](https://huggingface.co/datasets/common-pile/doab) | 474,445 / 12.5 | 3.0B | English CC BY/BY-SA academic books; explicit license-statement checks. Record count/mean suggest inspecting segmentation before assuming full books. |
| [`common-pile/pressbooks`](https://huggingface.co/datasets/common-pile/pressbooks) | 106,881 / 1.5 | 0.14B | PD/CC BY/BY-SA textbooks; likely chapter reconstruction needed. |
| [`common-pile/stackv2`](https://huggingface.co/datasets/common-pile/stackv2) | 218,364,133 / 4,774.7 | See next row | Open-license-filtered source code, with text directly present, avoiding gated original/S3 retrieval. |
| [`common-pile/stackv2_edu_filtered`](https://huggingface.co/datasets/common-pile/stackv2_edu_filtered) | 69,588,607 / 255 | 67.8B | Educational filtered code ingredient. **File level**, not a ready repo-level corpus. |
| [`common-pile/github_archive`](https://huggingface.co/datasets/common-pile/github_archive) | 30,318,774 / 54.7 | 11.0B | License-filtered issues/PR descriptions/comments, **not repository source code**. Useful coherent threads; many are short. |
| [`common-pile/ubuntu_irc`](https://huggingface.co/datasets/common-pile/ubuntu_irc) | See card | 1.9B | Public support discussions; card provenance must accompany use. Reconstruct channel/time sessions, with careful turn chronology. |

These ingredients were used by **Common Pile / Comma v0.1** ([report](https://arxiv.org/abs/2506.05209)); not a claim that each was used in a published long-context extension. Consolidated unique total is **463.6B**, whereas the 1T model's main-stage effective count is **1,034.4B** due to repeats. Those are different quantities. BHL's 9.8B filtered tokens and 96GB raw text similarly are not contradictory.

### arXiv full LaTeX, math/proofs, finance, and code

| Candidate / access / license | Quantification and buckets | Assessment / reported use |
|---|---|---|
| [`scholarweave/arxiv-latex`](https://huggingface.co/datasets/scholarweave/arxiv-latex), ungated, `other`/dual-license metadata | Card describes ~3M-paper arXiv corpus and ~5TB upstream source archives, **not a verified text token total**. All four buckets U. `latex` field bundles `.tex`, `.bib`, `.sty`, etc.; do not convert archive bytes into training-token estimates. | Primary [ETL source](https://github.com/arthiondaena/arxivETL_sync); no specific training report verified. Per-paper `license` field; arXiv distribution license is not equivalent to CC reuse. Strip boilerplate macros/bibliography duplication; expand `\\input` logically. Common Pile's smaller license-filtered subset is easier to approve. |
| [`allenai/peS2o`](https://huggingface.co/datasets/allenai/peS2o), ungated, ODC-BY | v2 **47.37B whitespace words (P)**, **not 47.37B Qwen tokens**; train full-text S2ORC is 36.09B words, plus ~11.01B abstracts. Four long buckets U. Common Pile filtered version has 43.3B Comma tokens. | Dolma/OLMo scientific text; already stage 1. Select full papers; abstract-only records cannot provide long context. Overlaps arXiv/PMC and Longmino. |
| [`HuggingFaceTB/finemath`](https://huggingface.co/datasets/HuggingFaceTB/finemath), ungated, ODC-BY; [`IFM/MegaMath`](https://huggingface.co/datasets/IFM/MegaMath), ungated, ODC-BY | FineMath/MegaMath total quality-tier sizes do not quantify ≥32k proof documents; all requested buckets U in this audit. FineMath 4+ is nested in 3+, so not additive. | FineMath and MegaMath reports; already stage 1. Prefer complete lecture notes, textbooks, arXiv theses/proofs for long math; a concatenation of independent solved problems is replay/composite data, not a long proof. |
| [`TeraflopAI/SEC-EDGAR`](https://huggingface.co/datasets/TeraflopAI/SEC-EDGAR), ungated, Apache-2.0 tag | **43.726B Comma tokens / 8,055,455 filings (P)**. 10-K: 14.519B / 223,275 (~65k average); 20-F: 2.917B / 19,428 (~150k average); 10-Q: 17.510B / 674,240 (~26k average). **Four buckets U: an average cannot give a length histogram.** | Financial long-form diversity, tables and company boilerplate; no specific model-training use verified. Select parsed text, not raw HTML/XML; remove XBRL/numeric repetition. Filing hosting is distinct from underlying issuer/exhibit rights. |
| [`eloukas/edgar-corpus`](https://huggingface.co/datasets/eloukas/edgar-corpus), ungated, Apache-2.0 | Sectioned 10-K data; total tokens and four buckets U here. | EDGAR-CORPUS report. Reconstruct ordered sections of a filing before counting it as one document. Smaller alternative; dedup against Teraflop release. |
| [`edward-io/starcoderdata-repo`](https://huggingface.co/datasets/edward-io/starcoderdata-repo), ungated, `other` | Card says combines StarCoder data and removes repos ≤10 stars; total and all buckets U. Arrow shards, no reliable length inventory verified. | Potential prepared repo corpus, but transformation, tokenizer and licensing require inspection. No independent training-report use verified. |
| [`tingtang2/the_stack_v2_repo_level-dataset`](https://huggingface.co/datasets/tingtang2/the_stack_v2_repo_level-dataset), ungated, license absent | **100 examples, ~4.97MB serialized (P)**. All buckets U; a demonstrator, not a B-token reservoir. | Includes repo/import-graph/directory fields. Useful schema reference only; no verified model-training use. |
| [`bigcode/starcoderdata`](https://huggingface.co/datasets/bigcode/starcoderdata) / [`bigcode/the-stack-v2`](https://huggingface.co/datasets/bigcode/the-stack-v2) | **Both auto-gated (V)**, `other` license. Not counted; original Stack v2 also needs external content retrieval for its metadata representation. | StarCoder / StarCoder2 reports; fail ungated-source constraint. Use verified open Common Pile text, not an assumption that every Stack derivative is accessible. |

A 100-row Common Pile Stack v2 sample **verified actual code text plus** `repo_name`, `revision_id`, `snapshot_id`, `path`, `language`, `is_vendor`, `is_generated`, and detected licenses. This supports a practical repo reconstruction path. One sampled record was CSV: raw total bytes are not all useful source code. Stack-Edu in current Dolma sources is likewise file-level unless repo identity and revision can be recovered; do not promise dependency-order concatenation from bare token shards.

## 3. Nemotron, SmolLM3, long-data selection, and synthetic sources

| Candidate / HF ID and license/access | Amount, length buckets, quality | Reports / recommendation |
|---|---|---|
| `nvidia/Nemotron-CC` | Guessed canonical ID returned 401, not verified accessible. The [Nemotron-CC paper](https://arxiv.org/abs/2412.02595) describes 6.3T-token web curation; “long-horizon” means training duration, not naturally million-token documents. Buckets U. | Do not use the paper total as available long-document supply. |
| [`nvidia/Nemotron-CC-v2`](https://huggingface.co/datasets/nvidia/Nemotron-CC-v2), [`nvidia/Nemotron-CC-v2.1`](https://huggingface.co/datasets/nvidia/Nemotron-CC-v2.1), [`nvidia/Nemotron-Pretraining-Code-v1`](https://huggingface.co/datasets/nvidia/Nemotron-Pretraining-Code-v1) | **Manual-gated**, `other` license; cards inaccessible anonymously. Available eligible tokens = **0 for our policy**, not a claim these contain zero long tokens. | Nemotron pretraining releases; excluded from default mixes. |
| [`nvidia/Nemotron-CC-Math-v1`](https://huggingface.co/datasets/nvidia/Nemotron-CC-Math-v1), `other`; [`nvidia/Nemotron-Post-Training-Dataset-v2`](https://huggingface.co/datasets/nvidia/Nemotron-Post-Training-Dataset-v2), CC-BY-4.0 | **Auto-gated**; not eligible. Bucket totals U. | Do not equate released models or recipes with ungated long-context data. |
| [`nvidia/Nemotron-SFT-Long-Context-Translation-PG19-v1`](https://huggingface.co/datasets/nvidia/Nemotron-SFT-Long-Context-Translation-PG19-v1), ungated, OpenMDW-1.1 + Apache-2.0 | **4,335 examples / ~2.22GB JSONL (P)**; Qwen-token total and four buckets U. Multilingual translations of PG19 train books/excerpts, repeated source books possible. | Genuine open long SFT option, but small and specialized; not a natural English CPT reservoir. The card attributes translations to DeepSeek V4 Flash. |
| Nemotron long-context recipes | No verified ungated HF release of the complete document-QA/retrieval CPT blend in this audit; `nvidia/Nemotron-SFT-Long-Context-v1` returned 401. | [NVIDIA UltraLong](https://research.nvidia.com/labs/adlr/ultralong/) reaches 1–4M using continued pretraining; [official recipes](https://docs.nvidia.com/nemotron/0.2.0/nemotron/super3/pretrain.html) describe mixed lengths. Recipe evidence, not usable token inventory. |
| [`HuggingFaceTB/smollm3-configs`](https://huggingface.co/datasets/HuggingFaceTB/smollm3-configs), ungated; configs, not a corpus | **0 newly identified long-data tokens** from this repo. [SmolLM3 report](https://huggingface.co/blog/smollm3) says **50B at 32k + 50B at 64k**, using decay-mixture data; 128k is inference extrapolation. | Long-specific book/repo/web upsampling did not help their RULER/HELMET ablations. Useful packed-decay control, not evidence of a dedicated SmolLM3 long-data release. |
| [`Lyun0912/LongABC`](https://huggingface.co/datasets/Lyun0912/LongABC), ungated, MIT | **4.5B selected tokens (P)**: 1.5B each arXiv/books/code at 32k. Raw LongABC-32K described as 36B. Prepared 32k sequences fall in our 32–128k bucket, but **natural-document bucket totals U**. | [LongAttn primary repo](https://github.com/Lyun0912-wu/LongAttn), [paper](https://arxiv.org/abs/2502.16860). This is the official data ID missed by searching only “LongAttn.” Underlying books/code rights still need checking. |
| [`aklein4/longattn-Llama3-32K`](https://huggingface.co/datasets/aklein4/longattn-Llama3-32K), ungated, no license tag | 105,889 rows; **3.470B tokens (E)** = rows × 32,768; all first 100 viewer rows measured at 32,768 (M). `input_ids` only; do not infer natural length or official authorship. | Third-party processed derivative; original-tokenizer decoding and permissions required. Prefer official LongABC or port its selection method. |
| LongWanjuan, no verified HF repo | **>160B tokens (P)**, English/Chinese; requested four bucket totals U. Publisher points to [OpenDataLab](https://opendatalab.com/OpenLMLab/LongWanjuan), CC BY 4.0. Actual anonymous download/gating not verified. | [Primary repo](https://github.com/OpenLMLab/LongWanjuan), [report](https://arxiv.org/abs/2402.13583). Coherence/cohesion/complexity selection; promising but not counted as ready HF supply. |
| “LongPajama” | No matching HF dataset or identifiable primary corpus found under this name. License, tokens, buckets U. | Do not invent an ID. RedPajama/SlimPajama are different, verified source families; ProLong uses their book/arXiv ingredients. |
| [`zai-org/LongAlign-10k`](https://huggingface.co/datasets/zai-org/LongAlign-10k), ungated, no license tag | ~10k instruction examples with long contexts; total token and natural-document buckets U. **At most ~0.655B prompt tokens if all 10k were 64k**, an illustrative ceiling, not measured inventory. | [LongAlign](https://arxiv.org/abs/2401.18058), bilingual long SFT. Not enough unique scale for a 20–70B stage. |
| [`donmaclean/LongMIT-128K`](https://huggingface.co/datasets/donmaclean/LongMIT-128K), ungated, Apache-2.0 | Multi-hop instructions over `all_docs`; total token count U; nominal 128k composites, **not natural ≥128k docs**. | [LongMIT report](https://arxiv.org/abs/2409.01893); use small auxiliary QA allocation or regenerate from our clean sources. |
| [`caskcsg/NExtLong-128K-dataset`](https://huggingface.co/datasets/caskcsg/NExtLong-128K-dataset), [`caskcsg/NExtLong-512K-dataset`](https://huggingface.co/datasets/caskcsg/NExtLong-512K-dataset), ungated, no license tags | Nominal 128k/512k **synthetic composites**, not natural docs; released-token totals U in inspected cards. 64k variant is linked by authors. Retokenization changes lengths. | [NExtLong](https://arxiv.org/abs/2501.12766): original document chunks interleaved with retrieved hard negatives. Good method for extending dependencies with familiar text. Do not claim generated variants are new unique natural tokens. |
| Quest (query-centric synthesis) | [Primary project](https://github.com/caskcsg/longcontext) and [paper](https://arxiv.org/abs/2405.19846) verified; guessed HF Quest IDs returned 401. Released corpus/license/counts not verified. | Query-based grouping of relevant documents; **different from MIT's similarly named KV-cache inference method**. Reimplement over our approved pool if useful. |
| Qwen-style synthetic long QA / FIM | Public methodology, no verified downloadable full Qwen CPT dataset; license, actual available tokens, four natural buckets U. | [Qwen2.5-1M report](https://arxiv.org/abs/2501.15383) supports synthetic long-range QA/FIM and progressive extension. “Qwen-style” means generate our own, not assume proprietary training data is public. |
| RULER-style retrieval / key-value / aggregation / variable tracking | Procedurally unlimited *examples*, limited underlying text uniqueness. Arbitrary target lengths; budget explicitly counted as **synthetic**, never natural. | [RULER code](https://github.com/NVIDIA/RULER). Use fresh keys, disjoint templates/grammars and source documents; do not train on published eval instances. |
| Conversation logs: [`common-pile/ubuntu_irc`](https://huggingface.co/datasets/common-pile/ubuntu_irc), [`common-pile/github_archive`](https://huggingface.co/datasets/common-pile/github_archive) | 1.9B / 11B filtered tokens (P), four long buckets U. Session/thread boundaries matter more than concatenated length. | Common Pile/Comma. Useful small complement; chronological support threads can teach cross-turn references. |
| [`HuggingFaceH4/ultrachat_200k`](https://huggingface.co/datasets/HuggingFaceH4/ultrachat_200k), ungated, MIT; [`lmsys/lmsys-chat-1m`](https://huggingface.co/datasets/lmsys/lmsys-chat-1m), auto-gated | UltraChat train_sft 207,865 records (P), mostly short synthetic conversation; all long buckets U. LMSYS excluded by gating. | UltraChat / Zephyr, respectively LMSYS-Chat-1M reports. Concatenating unrelated chats does not create conversational memory. Keep synthetic dialogues/task state as a distinct allocation. |

## 4. Reuse of Ohara stage-1 data: yes, documents were preserved

Read `docs/OHARA.md` §4, `scripts/data/sources.py`, `scripts/data/prepare.py`, `ohara/pretrain/data.py`, and `git show research:docs/pretrain/long_context.md` §6. The research-branch recipe is 30B/20B/20B at 32k/128k/256k, with 60%/70%/70% long documents at thresholds ≥8k/≥32k/≥64k. This report retains those budgets and adds a 20B stretch example.

**There is no 4k document truncation in `prepare.py`.** `iter_texts` yields whole `text` fields; `tokenize_file` encodes each entire string and appends EOS into a uint32 stream. Its 256-doc / 2^24-character flush limit bounds batches, not document lengths. Part/shard token caps stop after flushes rather than slicing every document at 4k. Thus stage-1 4k was primarily a loader window, not a permanently shortened raw document.

The loader draws contiguous `seq_len+1` windows from each shard. Increasing `seq_len` exposes intact adjacent tokens, though windows are not document-aligned, shard tails can be dropped, and a long window can contain many short docs. Retaining a document is **not** the same as satisfying a long-doc token quota.

| Stage-1 alias | Exact upstream selection | Reuse verdict |
|---|---|---|
| `pdfs` | `allenai/dolma3_mix-6T`, `data/olmocr_science_pdfs-*/*.jsonl.zst` | Full extracted PDF text, not `olmOCR-mix` page supervision and not FinePDFs. Reuse long records; dedup against Longmino by IDs/URLs/content. |
| `books` | `common-pile/project_gutenberg_filtered` + `common-pile/pre_1929_books_filtered` | Best immediate coherent long reuse. Recover book boundaries and Qwen3 lengths, protect evaluation IDs across editions. |
| `arxiv` | `allenai/dolma3_mix-6T/data/rpj-proofpile-arxiv` | Complete processed paper strings can be reused. Upstream preprocessing can still omit content; verify main-body/appendix completeness. |
| `pes2o` | `allenai/peS2o/data/v2/train-*.json.gz` | Full-text papers and abstracts mixed. Select full-text and length-filter; no assumption all peS2o is long. |
| `stack_edu` | `allenai/dolma3_mix-6T/data/stack_edu-*` | File-level training; longer loader windows alone cannot restore repository relationships. Need raw metadata and reconstruction. |
| Other sources | DCLM, FineWeb-Edu, code-web, math, wiki, StackExchange, Dolmino | Retain as short replay and optionally select genuine long docs. Long web exists but no quantified useful tail was verified here. |

Existing token shards do not have a document-offset sidecar; EOS scanning is a practical recovery route because the preparation tokenizer encodes literal special-token strings as text (`encode_special_tokens=True`). Still verify EOS integrity against raw records and preserve the existing exclusion lists. Retokenize raw records only where boundaries/provenance or corruption make reuse unreliable. Rebuilding long-document selection is necessary; simply changing loader length cannot guarantee 60–70% long-token content.

### Existing Longmino configuration needs interpretation and validation

Current globs are `*-2e1[45]` (16–64k upstream), `*-2e1[67]` (64–256k), and `*-2e1[89]` (256k–1M). They **omit `2e13` and `2e20`**, not the same intervals one might infer from names `longmino_32k`, `_128k`, `_256k`. This can be intentional oversizing, but comments/names should not be used as length evidence. Our small Qwen samples support this interpretation; re-bucket every document after tokenization.

`LONG` prepares 18B/15B/14B. Existing mixes consume Longmino at 15B (32k), 11B + 2B (128k), and 11B + 2B (256k); aggregate preparation capacities suffice for those nominal allocations, but `books`/`arxiv` components are **not length filtered**, and the actual prepared Qwen3 inventory has not been audited here. No code was changed.

## 5. Concrete training mixes

All numbers below are **proposed consumed Qwen3 billions (E)** after filtering, deduplication and packing, not newly measured source inventory. Use 32k=32,768 etc.; 1M=1,048,576. Each eligible natural allocation must pass the stage threshold **per document**. Repo/book reconstructions are separately identified. Synthetic budgets are additional to the stated natural share.

| Source / selection | 32k stage | 128k stage | 256k stage | 1M stretch |
|---|---:|---:|---:|---:|
| Longmino natural PDFs, Qwen-rebucketed and filtered | **12.0** (≥8k) | **8.0** (≥32k) | **9.0** (≥64k) | **10.0** (prefer ≥512k, with ≥1M emphasized) |
| Existing CP Gutenberg + pre-1929 books; complete docs | **2.0** (≥8k) | **2.0** (≥32k) | **1.5** (≥64k) | **1.0** (≥512k intact volumes) |
| Scientific/math full text: CP arXiv / PMC + existing arXiv/peS2o, deduplicated | **2.0** (≥8k) | **1.0** (≥32k) | **0.5** (≥64k) | **0** |
| CP USPTO / CAP / USGPO + SEC-EDGAR long parsed docs | **2.0** (≥8k) | **1.0** (≥32k) | **1.0** (≥64k) | **0** |
| Reconstructed CP Stack v2 educational repositories | **0** | **2.0** (≥32k) | **2.0** (≥64k) | **2.0** (≥512k repo snapshots) |
| Reconstructed CP BHL volumes / other ordered PD volumes | **0** | **0** | **0** | **1.0** (≥512k) |
| Synthetic long QA, retrieval/state tracking, NExtLong-style composites, book collections | **0.6** | **0.6** | **0.8** | **2.0** |
| Short replay from the stage-1 `DECAY` proportions | **11.4** | **5.4** | **5.2** | **4.0** |
| **Total** | **30.0** | **20.0** | **20.0** | **20.0** |
| **Natural individual-document share** | **18B / 60%** | **12B / 60%** | **12B / 60%** | **11B / 55%** |
| **Natural plus coherent reconstructed share** | **18B / 60%** | **14B / 70%** | **14B / 70%** | **14B / 70%** |

For a strict interpretation requiring **70% individual natural documents**, replace repo/volume reconstruction allocations with same-threshold filtered Longmino: 128k becomes **10B Longmino**, 256k **11B**, and 1M **13B**, with other rows unchanged and reconstructed rows zeroed. Those fallbacks use measured publisher reservoir capacity rather than unverified repo/volume yields. For a strict **70% ≥1M-doc** stretch, allocate **14B Longmino ≥1M**, 2B synthetic, 4B replay; needs ~52% source-token retention before tokenizer conversion. If that retention fails, repeat a clean subset transparently or reduce the stretch budget; do not silently label stitching as natural million-token documents.

FinePDFs is an optional replacement for up to 2B/3B/4B/4B of the Longmino row at successive lengths **after** a Qwen length/quality inventory. Do not add its full advertised total to Longmino as disjoint supply: both contain web PDFs, as does existing stage-1 data. Allocate legal/patent/SEC subshares dynamically (initially 40% patents, 20% CAP, 20% government, 20% SEC) and replace a shortfall with filtered Longmino, not repetitions of short legal records.

Within the scientific row, start 50% existing arXiv/long proof material, 25% license-filtered CP arXiv, 25% PMC/peS2o, deduplicating by paper/version/DOI first. These are quotas, not a promise that the corresponding long-tail sizes are established. Reuse familiar stage-1 text deliberately; do not count overlapping views as new unique tokens.

Replay can preserve `DECAY`'s **relative** proportions at the row's token budget. If the short replay pool is required to remain “short,” explicitly filter it below the stage's long threshold, then renormalize source weights subject to availability. Keep original validation and decontamination exclusions at every length. For a 70B stage, scaling every row by 70/T is only a scheduling plan; recheck unique-token/epoch limits rather than assuming every domain scales linearly.

### Packing, upsampling, and reconstruction

1. **Build a source manifest with per-document Qwen3 length, stable ID, source URL/repo, revision, language, license/provenance, duplicate cluster and quality indicators.** Measure both unique and consumed tokens in each bucket. Stratify across domains and shards; first-100 samples are insufficient for tail estimation. Count tokens using the same special-token handling as training.
2. Sample **tokens by bucket**, not documents uniformly. At 32k, reserve at least 4.5B of the 18B long slice for ≥16k docs, including enough ≥32k docs for whole-window spans. At 128k allocate ~half of long tokens to ≥128k source documents; at 256k allocate ~half to ≥256k; at 1M use a separate ledger for ≥1M documents versus 512k–1M docs and composites. This makes the model see distant dependencies instead of only short fragments packed at new offsets.
3. Use best-fit/decreasing-length packing with EOS and a document-ID boundary map. Keep intact documents if they fit; for oversized documents sample contiguous target-length windows with controlled overlap and avoid always taking prefixes. Preserve some windows spanning chapter/section transitions. Weight documents by clipped length, then enforce bucket token quotas; do not repeatedly recycle a few longest records merely to hit a target.
4. Repo construction: group **repo + snapshot/revision**, license-filter, remove vendors/generated/minified/lockfiles and benchmark repos, dedup forks and identical blobs, retain README/path headers, parse imports, order strongly connected components topologically with dependencies before users, use deterministic order within cycles. Include tests near their implementation. Missing retained files mean a partial repo; label it so. Do not join unrelated revisions to inflate context.
5. BHL/book construction: preserve volume/item identity and physical page order; use `item_id` and authoritative sequence metadata, not lexicographic `page_num` alone (Roman numerals, plates and duplicate page labels exist). Remove repeated headers and OCR garbage, keep chapter structure. Joining parts of the **same** book is reconstruction; joining unrelated books or an author's entire bibliography is a **composite collection**, excluded from individual-natural-doc quotas.
6. Synthetic allocation: initially 40% verified long-document QA/multi-hop questions, 30% fresh key/value retrieval and state tracking, 20% NExtLong/Quest-style related/hard-negative composites, 10% book/repo cross-reference/FIM tasks. At 32k/128k/256k this is deliberately small. Generate with independent seeds and clean training sources; verify answers by exact lookup or grounded evidence spans. Vary distractor similarity, answer position, number of hops, and key namespaces. Unlimited generated keys do not provide unlimited semantic diversity.
7. Short replay: preferably attend within documents for unrelated replay examples; A/B current cross-document attention versus boundary masks on natural packing, preserving genuine cross-file attention inside one repo. Do not apply masks at synthetic retrieval boundaries that sever the intended dependency. The loader currently allows cross-document attention; this report proposes experiments, not an implemented mask change.
8. Start with ≤1 pass over each cleaned long domain per stage; allow ≤2–3 passes only for genuinely scarce high-quality >512k material, logging consumed/unique ratios and validation loss by position. Deduplicate across stages while allowing explicit replay of known IDs. Extend a stage only if the §6 gates justify it, as the existing research plan specifies.

## 6. Contamination, overlap, and evaluation leakage

The 29.9k-document stage-1 exclusion list in `docs/OHARA.md` is useful but is **not proof of stage-2 decontamination**. Expanding context can expose excluded material through another edition, PDF extraction, repo fork or packed source. Recompute exclusions over stable source identities and cross-source near-duplicates, then propagate them before packing/reconstruction.

| Evaluation / risk | Exposed candidate sources | Required exclusion / reporting |
|---|---|---|
| PG19 validation/test and held-out book perplexity | Gutenberg, pre-1929 scans, ProLong/SlimPajama books, LongABC, translations | Hold out Gutenberg IDs **and alternate editions/scans/translations** of the same work; canonical PG19 has 50 validation + 100 test books. Book-level separation, not random windows. |
| RULER NIAH / variable tracking / frequency tasks | Synthetic CWE/REX, our procedural tasks, public benchmark dumps | Exclude exact eval instances/seeds and maintain separate grammars/templates/keys for training vs reported evaluation. Report that task-family training occurred; fresh seeds alone do not establish unseen-task generalization. |
| RULER haystack and QA inputs | Web/essay text, Wikipedia, QA-bearing corpora | **Verified in current RULER source:** NIAH's default essay haystack is `PaulGrahamEssays.json`, and QA loads **SQuAD/HotpotQA**. Do not assert that standard RULER defaults use PG19. Hold out evaluator source documents plus questions/answers; alternate implementations can use different haystacks. |
| LongBench v1 | Books/scripts (NarrativeQA), papers (Qasper), wiki QA (HotpotQA/2Wiki/MuSiQue), government (GovReport), conversations (QMSum/SAMSum), code (LCC/RepoBench-P) | Exclude underlying books/papers/reports/repositories/meetings, not merely the small benchmark prompt JSON. Protect both contexts and QA outputs; reject benchmark-source repositories mirrored into code. |
| LongBench v2 / HELMET / MRCR | Broad long-doc and synthetic collections; prepared SFT releases may mirror evaluation tasks | Obtain canonical eval IDs/contexts and audit the full training manifest; split by document/repo/work before synthetic generation. Public HF “train” split names can contain evaluation material—LongBench v2's loader uses `split='train'`. |
| Legal/finance/proof holdouts | CAP, patents, EDGAR, arXiv/PMC/peS2o/Longmino | Split by case lineage, patent family, company+filing period, paper DOI/arXiv ID/version; remove duplicated underlying exhibits and proof/problem statements. For a temporal test use a real publication/filing cutoff. |
| Stage-1 and cross-source duplication | Almost all candidates | Hash normalized text and use paragraph/MinHash overlap; join PDF URLs/DOIs/book IDs/repo revision IDs. Stage-1 reuse is allowed but disclosed; eval reuse is not. |

Primary evaluation sources: [RULER NIAH code](https://github.com/NVIDIA/RULER/blob/main/scripts/data/synthetic/niah.py), [RULER QA code](https://github.com/NVIDIA/RULER/blob/main/scripts/data/synthetic/qa.py), [LongBench v1 task inventory](https://github.com/THUDM/LongBench/blob/main/LongBench/README.md), [LongBench v2](https://github.com/THUDM/LongBench), [HELMET](https://github.com/princeton-nlp/HELMET). Confirm the exact pinned evaluator revision used by Ohara before generating training data.

Do not train on benchmark answer keys or tuning prompts. Use held-out natural-doc BPB by position, unseen repo/work QA and task variants alongside RULER, so learning the procedural family cannot by itself satisfy the research conclusion. Known source overlap is a **risk requiring measurement**, not proof that a dataset is already contaminated.

## 7. Reproducibility anchors and remaining measurements

| Dataset | HF revision verified in this audit |
|---|---|
| `allenai/dolma3_longmino_pool` | `564e991b38d7114db554b608a256b7e027a027a1` |
| `allenai/dolma3_longmino_mix-50B-1025` | `8c0b3b265f95514c0f1b643c95da518e261a32a7` |
| `allenai/dolma3_longmino_mix-100B-1125` | `28fea4330d8f8e27221010d42c4bc53ba9ec3236` |
| `princeton-nlp/prolong-data-64K` | `1447128c751f0fbc7d2082b2a113a938426a9bba` |
| `princeton-nlp/prolong-data-512K` | `0bb2becdbb958cf29804da01ae615eb838170aa4` |
| `HuggingFaceFW/finepdfs` | `220bac3acbf07789502c621d2d33952f51ac7f86` |
| `common-pile/comma_v0.1_training_dataset` | `5afc546db324e7f39f297ba757c9a60547151e7c` |
| `common-pile/stackv2` | `d0e3266fce12d25de28f2576ffb7272c18b0148f` |
| `common-pile/stackv2_edu_filtered` | `c354dbe88469a1153e97c6a63ac50591849654de` |
| `scholarweave/arxiv-latex` | `3902c84488ae140d8fe4e42024cf20e6f93f2f48` |
| `TeraflopAI/SEC-EDGAR` | `43de32c4c3cd4a56c26757345a4ec6db04fccda0` |

Longmino sample filenames (all under `data/olmocr_science_pdfs-science_math_and_technology-<suffix>/`): `2e13/p020_shard_00000000.jsonl.zst`, `2e14/p020_shard_00000710.jsonl.zst`, `2e15/p020_shard_00002809.jsonl.zst`, `2e16/p020_shard_00000301.jsonl.zst`, `2e17/p020_shard_00001986.jsonl.zst`, `2e18/p020_shard_00001609.jsonl.zst`, `2e19/p020_shard_00001011.jsonl.zst`, `2e20/p020_shard_00003880.jsonl.zst`. At most a 2MiB compressed prefix per file was retained/read for parsing; HTTP responses were closed at the cap. Qwen tokenizer was fetched from `Qwen/Qwen3-0.6B`; its separate revision was not pinned, so the small-sample counts should be reproduced with the tokenizer artifact used by the actual run before making filtering decisions.

Before production: (1) inventory existing prepared shard document lengths and exclusions; (2) sample multiple random shards per Longmino domain/bucket for usable-token retention; (3) scan only FinePDFs `token_count` columns, then calibrate Qwen ratios on stratified text samples; (4) quantify CP natural tails and reconstructed repo/book yields; (5) record source overlap and unique/consumed tokens after cleaning. The report establishes a credible supply plan, **not a fully measured post-filter Qwen3 corpus**. In particular, unknown tails in Common Pile, PG19, EDGAR and synthetic releases must remain unknown until measured.
