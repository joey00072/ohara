"""Post-training eval suite for Ohara-D28-A1B (docs/posttraining_research/opus_sft_recipe.md §4.8, §5).

One command per checkpoint (``scripts/eval/run_suite.py``) for BASE checkpoints (few-shot, no
chat template: after mid-training and context extension) and CHAT checkpoints (Qwen3 template,
reasoning off/low/medium/high: after SFT). Modules:

- ``data``: dataset sources, ``fetch`` into an offline cache, loaders, ``dump-texts``;
- ``engines``: the ``ohara.serve.Engine`` contract, a full-recompute fallback engine, a
  data-parallel wrapper (one engine process per device) and the chat helper;
- ``math_grade``, ``sandbox``, ``bfcl``, ``ifeval``: graders;
- ``tasks``: the benchmarks (prompts, settings per tier, scoring);
- ``runner``: the suite loop, ``results.json`` / ``results.md`` / per-sample logs.

Importable as ``posttrain`` with ``scripts/eval`` on ``sys.path`` (run_suite.py does that).
"""

# LiveCodeBench window: problems with contest_date >= this date. The newest official release
# (livecodebench/code_generation_lite release_v6, test6.jsonl, HF sha 0fe84c39, 2025-06-05)
# ends in 2025-04; this keeps the v6 additions from 2025-02 on (131 problems). Frozen: the SFT
# data decontamination drops competitive-programming problems dated in or after the window.
LCB_WINDOW_START = "2025-02-01"
LCB_FILES = ("test6.jsonl",)  # the release_v6 additions (2025-01..2025-04); the window is inside it

SUITE_VERSION = "posttrain-v1"
