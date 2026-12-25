# Scaling-law data: a sample of the stage-1 stable mix

Built 2026-11-14 on the Voltage Park GB300 cluster. This is the data for the scaling-law ladders.
It is a Qwen3-tokenized sample of the real stage-1 stable mixture (not ClimbMix), with the same
sources, weights, tokenizer, shard format, decontamination and loader as the production stage-1
run (`git show research:docs/pretrain/data.md`).

**Short version:** **42.17B tokens** of the stable mix can be read without any source repeating
(decontaminated manifest). Validation is file-disjoint: about 20M tokens per source, 265M in total.
Read through Zephon, the data loader runs at **12.6 to 24.4M tok/s per process**. The minimum need is 0.4M tok/s.

## Paths (cluster)

```
WS=/data/users/shubham/ohara-conv
$WS/data/stage1_sample/tokens/<source>/{val,part-000,part-001}/<i>.bin|.json   uint32 shards + sidecars
$WS/data/stage1_sample/tokens/tokenizer.json                                    Qwen/Qwen3-0.6B
$WS/data/stage1_sample/manifests/
    train_stable_ext_decon.json   <- USE THIS: 42.17B no-repeat, decontaminated (part-000 + part-001)
    train_stable_ext.json            42.17B, not decontaminated
    train_stable_decon.json          29.73B, part-000 only, decontaminated (first deliverable)
    train_stable.json                29.82B, part-000 only, not decontaminated
    val_stable.json                  every source's val shard at the stable weights
    val_<source>.json                one source's val shard (12 files)
$WS/data/stage1_sample/decontam/  eval_ngrams.npz, evals.json, exclude[_ext].json, report_{sample,ext}.json
$WS/data/stage1_sample/count_tokens.py   recount script (the numbers below)
```

On disk the data takes 241 GB: 64.3B training tokens plus 0.27B validation tokens, at 4 B per token. `/data` was 52% used afterwards.

## Sources, weights and tokens

The weights are `STAGE1` from `scripts/data/sources.py`, the 210B stable phase of the production run.
Every source is in the sample. Column meanings:

- **Train tokens** are tokenized tokens in `part-000` plus `part-001`.
- **No-repeat** is the length of the mixture stream before that source would start a second epoch:
  windows × 4096 / weight, after the decontamination exclusions.
- **Val** is the tokens in `<source>/val`.
- **Decon removed** is documents (tokens) excluded from training.

| Source | Weight | Train tokens | No-repeat | Val tokens | Decon removed |
|---|---|---|---|---|---|
| dclm | 0.35 | 15.512B (11.981 + 3.531) | 44.29B | 20,416,488 | 1003 docs (5.58M) |
| fineweb_edu | 0.26 | 10.964B (7.968 + 2.996) | **42.17B** (limit) | 20,258,504 | 35 (0.01M) |
| pdfs (olmOCR science PDFs) | 0.05 | 2.889B (1.494 + 1.395) | 57.62B | 42,686,748 (2 files) | 130 (6.91M) |
| arxiv | 0.02 | 5.876B | 293.8B | 20,068,948 | 6 (0.22M) |
| pes2o | 0.03 | 5.173B | 172.4B | 20,042,184 | 3 (0.05M) |
| wiki | 0.01 | 0.477B | 47.68B | 20,101,140 | 6 (0.01M) |
| stackexchange | 0.03 | 1.523B | 50.74B | 20,054,445 | 60 (0.22M) |
| books (Gutenberg + pre-1929) | 0.02 | 1.099B | 53.94B | 21,184,977 | 81 (19.45M) |
| stack_edu | 0.13 | 16.296B | 125.3B | 20,011,776 | 1436 (1.57M) |
| code_web | 0.02 | 0.895B (0.597 + 0.298) | 44.77B | 20,029,699 | 0 |
| finemath (3+) | 0.05 | 2.344B (2.061 + 0.283) | 46.71B | 20,286,687 | 1239 (3.61M) |
| megamath_web_pro | 0.03 | 1.272B (0.895 + 0.378) | 42.28B | 20,260,737 | 641 (1.36M) |
| **total** | 1.00 | **64.32B** | **42.17B** | **265,402,333** | 4640 docs (38.99M) |

- **No source runs short.** No weight needs rescaling. The limit is FineWeb-Edu at 42.17B,
  with megamath at 42.28B and dclm at 44.29B. Without `part-001` the limit is 29.7B (megamath, pdfs, code_web).
  Any source can be extended later: `prepare.py run --parts part-002 ...`. Every source has hundreds of GB left upstream.
- **Some sources overshoot their targets.** The scheduler assigns whole files and keeps tokenizing files that are
  already in flight, so stack_edu has 16.3B tokens (3.6B needed), arxiv 5.9B, and pes2o 5.2B (one 4.3 GB
  file). The mixture still reads each source at its weight. The extra tokens only cost disk space.
- **Some sources were left out.** Decay-only sources (`dolmino`, `finemath_4plus`) and the long-context pools are
  not tokenized. A decay branch that should use the production DECAY mix needs them. A decay branch that
  keeps the stable mix (LR decay only, `--decay-mix stable`) needs nothing more.

## Held-out validation

- **Validation is disjoint from training.** `val` is the first file of each source's frozen,
  shuffled file list (`files.json`, pinned to the repo revision), truncated to its first ~20M tokens. Training parts start
  at the next file, so train and val never share a file. Near-duplicates across files are not
  removed, and the val shards were not decontaminated, as in production. pdfs needed 2 files
  because its files are small.
- **Per source:** use `val_<source>.json`, or let the trainer split `val_stable.json` per source
  (see below).
- **Overall:** `val_stable.json` carries the stable weights. The in-trainer `Validator`
  reports loss/bpb per source only. The overall stable-mix number is Σ w_s · loss_s with the
  weights in the manifest (normalised; they already sum to 1). Read as a mixture stream through
  `MixtureBatches`, `val_stable.json` gives **58.3M tokens** before its largest-weight source (dclm, 0.35)
  repeats. Keep a mixture-read validation below that.

## Decontamination: applied

The production policy is `scripts/data/decontam.py`: 13-grams with the Marin datakit rule, where a
paragraph with ≥ 50% eval 13-grams and ≥ 2 distinct matches drops the document. It was run against the
full base suite: GSM8K, MATH, MMLU, HellaSwag, ARC, PIQA, WinoGrande, HumanEval, MBPP, BoolQ, DROP,
TriviaQA, NQ, BBH, AGIEval, CRUXEval, MMLU-Pro, MATH-500, AIME, HumanEval+ and MBPP+. That is
6.39M unique eval 13-grams; item counts are in `decontam/evals.json`.

The frozen post-training eval file (`eval_texts.jsonl`) was deleted with the old workspace, so it was not included.
Its benchmarks overlap the Hub sets above, except IFEval, BFCL and LiveCodeBench.

No shard is rewritten. `exclude_ext.json` lists the token ranges of the 4640 dropped documents, and the
loader skips every window that overlaps them (13,074 windows, 0.08% of the windows). The `*_decon`
manifests point at it. The 29.7B manifests use `exclude.json`, which covers `part-000` only. 17 boilerplate n-grams were
ignored. All 366 shards passed `prepare.py verify`: sizes, ids < 151,669, trailing EOS, and document counts.

## Pointing the trainer at it

The Zephon loader (pretokenized mode) is wired into `ohara.pretrain.loader.make_loader`:

```
data.source=zephon:/data/users/shubham/ohara-conv/data/stage1_sample/manifests/train_stable_ext_decon.json?lanes=<L>&chunk=<C>&workers=4
eval.source=/data/users/shubham/ohara-conv/data/stage1_sample/manifests/val_stable.json
```

- `lanes` must be a multiple of the data-parallel size and stays fixed for the run. With
  `chunk` dividing `global_batch_sequences / lanes`, every optimizer step holds exactly the same
  sequences as `MixtureBatches`. For example, 8 GPUs with a global batch of 64 × 4096 use
  `lanes=8&chunk=8`; 1 GPU uses `lanes=1&chunk=8`.
- **Optional keys:**
  - `aggregate=<shared dir>`: the default is `$OHARA_ZEPHON_AGGREGATE` or `torch://`.
  - `run_id=<name>`.
  - `runner=threads`.
- **The same data without Zephon:** set
  `data.source=/data/users/shubham/ohara-conv/data/stage1_sample/manifests/train_stable_ext_decon.json`.
  This uses `MixtureBatches` and gives an identical global sequence stream.
- **Per-source validation of one source:**
  `eval.source=/data/users/shubham/ohara-conv/data/stage1_sample/manifests/val_dclm.json`, and the same for other sources.
- **Seeds:** `data.seed` keys the Feistel shuffle and the mixing order, so different seeds read the same
  tokens in a different order. Runs do not need disjoint data. Several runs and seeds can share the 42B.

There are caveats for trainer owners when the Zephon path is used:

- `ZephonBatches.state_dict()` is collective, so every rank must call it at the same step.
- `load_state_dict()` must run before the first `next_batch()`. The trainer's spike-rollback path in
  `train.py` (`handle()`: `state_dict` → `load` → `load_state_dict`) calls it mid-run and
  will raise with Zephon. It is fine with `MixtureBatches`.
- `ZephonBatches` now exposes `names`, `phases` and `_phase()`, so the trainer's `data/*` metrics work.

## Loader throughput

These numbers come from `python -m ohara.pretrain.zephon_data bench` on `train_stable_ext_decon.json`, seq 4096,
micro-batch 8, 60 s per configuration. It ran on a CPU allocation on worker-8, reading over NFS, as one process.
"8-way" is rank 3 of a world of 8 with lanes=8.

| Loader | Config | tok/s per process | CPU cores |
|---|---|---|---|
| MixtureBatches | prefetch 8 | 2.12M | 0.07 |
| MixtureBatches | prefetch 8, 8-way | 2.34M | 0.08 |
| Zephon | 4 workers, chunk 8 | 12.6M | 0.57 |
| Zephon | 4 workers, chunk 32 | 19.5M | 0.97 |
| Zephon | 4 workers, chunk 8, 8-way | 12.9M | 0.58 |
| Zephon | 8 workers, chunk 8 | 21.2M | 1.13 |
| Zephon | 8 workers, chunk 32 | 24.4M | 1.11 |
| Zephon | 8 workers, chunk 8, 8-way | 18.7M | 0.87 |

- **Both loaders are well above one GPU's need.** One GPU needs about 400k tok/s, so Zephon has 30 to 60x
  headroom and MixtureBatches about 5x.
- **An earlier run had lower numbers.** That run used a manifest without pes2o and with a colder page cache, and
  measured 5.4 to 15.1M tok/s for Zephon and 0.90 to 1.05M for MixtureBatches.
- **The order of the runs inflates the later results.** The runs share one seed and run one after another, so later
  configurations re-read some windows from page cache. Zephon reads 0.8 to 1.5B tokens per 60 s, far more than the
  MixtureBatches runs before it, so most of its reads are cold.
- **Tests:** `pytest tests/test_zephon_data.py tests/test_pretrain_data.py` passed on the cluster
  venv, 39 tests (zephon 0.2.1). They also pass locally with `uv run --with "zephon[parquet]==0.2.1"`.

## How it was built (reproduce / extend)

All of this ran as CPU-only Slurm jobs (`--gres=gpu:0`), at most 2 nodes. Each job used ≤ 14 concurrent HF downloads
(`--max-downloads`), using the user's HF token through `HF_TOKEN_PATH`. All sources are ungated
(ODC-BY / CC-BY / MIT / CC-BY-SA). There were no 429s and no failed files.

```bash
E="OHARA_AR=$WS CODE=$WS/code-data ROOT=$WS/data/stage1_sample/tokens SAMPLE_TOKENS=28e9"
# val + part-000 (28B x weight per source), two jobs, disjoint source groups
env $E SOURCES=dclm+pes2o+stackexchange+books+code_web+megamath_web_pro+wiki PARTS=val+part-000 WORKERS=96 MAX_DOWNLOADS=14 \
  sbatch --export=ALL --cpus-per-task=96 --mem=400G -o $WS/logs/%x-%j.log $WS/code-data/scripts/data/tokenize.sbatch
env $E SOURCES=fineweb_edu+pdfs+arxiv+stack_edu+finemath PARTS=val+part-000 ... (same)
# part-001: tops each source up to 42B x weight (empty when part-000 already covers it)
env $E EXTEND_TOKENS=42e9 PARTS=part-001 SOURCES=... sbatch ... tokenize.sbatch
# eval n-grams, then decontam + manifests + verify (EXT=1 for the part-001 manifests), then tests + bench
STEP=evals|post|bench [EXT=1] [MANIFEST=...] sbatch --export=ALL ... $WS/code-data/scripts/data/stage1_sample.sbatch
```

The wall clock was 3h15m from the first submission to the final manifests:

- Tokenization took 13:24 to 16:12 UTC.
- The long pole was a single 4.3 GB peS2o file: 5.17B tokens, tokenized single-threaded in 2.8 h. Every other
  source finished `part-000` within about 45 min and `part-001` within about 25 min.
- Decontamination, manifests and verify took about 15 min. The bench took 9 min.

### Code changes

- `scripts/data/prepare.py`:
  - `--sample-tokens` sets the `part-000` size.
  - `--extend-tokens` adds the `part-001` top-up.
  - `--max-downloads` is a cross-process download semaphore.
  - New manifest mixes: `val_stage1` (the val shards at the stable weights) and `sample_ext`.
  - `manifest --sources` makes one-source manifests.
  - Empty closed parts are allowed.
- `scripts/data/tokenize.sbatch`: workspace, code dir, sample, extend and HF-token settings.
- `scripts/data/stage1_sample.sbatch`: new.
- `ohara/pretrain/loader.py`: `zephon:` dispatch.
- `ohara/pretrain/zephon_data.py`: trainer metric attributes.
- Tests: `tests/test_zephon_data.py::test_make_loader_dispatches_zephon` and
  `tests/test_pretrain_data.py::test_make_loader_dispatch`.
- **Note:** `scripts/data/` is matched by the `.gitignore` rule `data/`, so these scripts are untracked on this branch.
