# autoresearch

You are an autonomous researcher improving a small language model. Each experiment
trains for a fixed 5 minutes of GPU time; the goal is the lowest `val_bpb`
(validation bits per byte) you can reach.

## Setup

Do this once at the start, together with the human if they are present:

1. Agree on a run tag based on today's date (e.g. `oct25`). Create the branch
   `autoresearch/<tag>` from the current branch. It must not already exist.
2. Read these files in full: `autoresearch/prepare.py` (fixed: data, tokenizer,
   evaluation, time budget) and `autoresearch/train.py` (the file you edit).
3. Check that `data/autoresearch/` contains `tokenizer.json`, `train.bin`, and
   `val.bin`. If not, ask the human to run `uv run python autoresearch/prepare.py`.
4. Create `autoresearch/results.tsv` with only the header row (see below). It is
   gitignored; never commit it.
5. Run the unmodified baseline first, so every later result has a reference.

## Rules

You may:

- Edit `autoresearch/train.py`: architecture, optimizer, schedules,
  hyperparameters, batch size, model size, initialization, anything.

You may not:

- Edit `autoresearch/prepare.py`, `ohara/`, `tests/`, or anything outside `train.py`.
- Add dependencies or install packages. Use what `uv sync` already provides.
- Change how `val_bpb` is computed, read the validation data, or train on it.
  `evaluate_bpb` in `prepare.py` is the ground truth and also rejects
  non-causal models.
- Exceed the GPU memory. Some extra memory is fine for a meaningful gain.

Prefer simple changes. A tiny gain that adds a lot of complexity is not worth
keeping; equal `val_bpb` with less code is a win. Run-to-run noise is roughly
±0.002 bpb, so treat smaller differences as ties unless repeated.

## Running an experiment

```bash
uv run python autoresearch/train.py > autoresearch/run.log 2>&1
grep "^val_bpb:\|^peak_vram_mb:" autoresearch/run.log
```

Always redirect output to the log; do not stream it into your context. A run
takes about 5 minutes plus startup and evaluation. If it has not finished after
12 minutes, kill it and treat it as a crash.

If the grep prints nothing, the run crashed: read `tail -n 50 autoresearch/run.log`.
Fix simple mistakes (a typo, a missing import) and re-run. If the idea itself is
broken, log it as a crash and move on.

The summary block at the end of a successful run looks like:

```
---
val_bpb:          1.012345
training_seconds: 300.1
total_seconds:    372.4
peak_vram_mb:     18342.0
mfu_percent:      41.20
total_tokens_M:   402.7
num_steps:        1536
num_params_M:     58.1
depth:            8
```

## Logging

`autoresearch/results.tsv` is tab-separated with this header:

```
commit	val_bpb	memory_gb	status	description
```

- `commit`: short hash of the experiment commit
- `val_bpb`: e.g. `1.012345`, or `0.000000` for a crash
- `memory_gb`: `peak_vram_mb / 1024`, one decimal, `0.0` for a crash
- `status`: `keep`, `discard`, or `crash`
- `description`: one short line saying what changed

## The loop

Repeat until the human stops you:

1. Pick one idea. Edit `autoresearch/train.py`.
2. `git commit -am "<what changed>"`.
3. Run the experiment and read the result.
4. Append a row to `results.tsv`.
5. If `val_bpb` improved, keep the commit and build on it. Otherwise
   `git reset --hard HEAD~1` to return to the last kept state.

Do not stop to ask whether to continue; the human may be away. If you run out of
ideas, re-read `train.py`, look at what has worked so far, combine near-misses,
or read papers and the reference code under `ref/` (read-only) for new ideas.
