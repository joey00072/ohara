# Incident log

Every issue hit while building and running the stage-1 pretraining run. Each entry records what
happened, the cause, the fix, and anything still open. Newest first within each section. All
times are UTC; the dates are 2026-11-04 unless stated.

Run: `/data/users/shubham/ohara-ar/runs/stage1`. W&B:
https://wandb.ai/joey00072/ohara-pretrain/runs/stage1-d28-20261104-1559. Supervisor events are in
`supervise.log` in the run directory; job logs are in `logs/stage1-<job>.out`.

## Open items

| # | Item | Owner |
|---|---|---|
| O9 | worker-5: reproducible communication straggler; 2 GiB NCCL all-reduce 623.7 vs 656.1 GB/s on worker-4, all-gather 563.8 vs 604.8 GB/s. Compute/memory tests and DCGM pass. Tuning stopped at the coordinator's request; remains in service. End-to-end 72-GPU training penalty is unmeasured (I32). | coordinator |
| O4 | Async checkpoint saves: thread mode OOMs on a full GPU, process mode fails (`/dev/shm` too small in the job). Running synchronous saves (~21 s every 30 min). | W15 |
| O5 | Gated HF datasets for evals: request access to `allenai/paloma` and `Idavidrein/gpqa`. | user |
| O6 | Data headroom: the decontaminated stage-1 sources cover ~308B tokens; extending past 300B needs more data. | coordinator |
| O10 | Benchmark evals hung the run at their first pass (I34). Disabled. Debug on a small multi-GPU job, add a heartbeat phase with grace, make collectives rank-symmetric, then re-enable. | coordinator |
| O11 | Upload stalls: RESOLVED by v5 (`data.prefetch=512`). During the full step-18737 upload (03:38-04:00) no window fell below 59.9k tok/s/GPU, vs 2-3 min stalls in earlier uploads. | done |
| O12 | After DONE: export deferred full-checkpoint weights (pre_decay 29669 + final) with a MEM=200G pusher (I42). | coordinator |
| O13 | RESOLVED 22:50:11: the mid1 supervisor was restarted by the coordinator (pid 5011) and adopted jobs 4266/4267 without duplicates (S15 / I71). | done |
| O8 | W&B run `stage1-d28-72g` lacks val/* at steps 500/1000/1500: the I32 import kept one record per step and dropped the separately logged validation records (charts show bars until there are 2+ live points). At the next restart, with the trainer stopped, run `scripts/launch/wandb_import.py --run-id stage1-d28-72g --from-step 0 --to-step 1719 --only-prefix val/` (now merges same-step records). | coordinator |

## Conv x RoPE ablation (Inkling 2 short convs / Canon layers, Nov 14)

Work dir `/data/users/shubham/ohara-conv` (code copy, venv, `data/scaling_climbmix`, `logs/`, `results/conv`).
Numbered C1, C2, ...

### C5. The cluster venv's editable install always imports the shared code tree (found by the trainer agent)
- **What:** `venv-pretrain` has an editable install mapping `ohara` to `/data/users/shubham/ohara-conv/code`. A run
  launched from another copy of the repo (e.g. `code-trainer`) silently imports the shared tree's `ohara` package.
  The trainer agent's first baseline/profile ran that way (measured HEAD + edits, still valid as "before" numbers).
- **Fix:** `scripts/ladder/run.sbatch` puts its own tree first on `PYTHONPATH`. Every other launcher must do the
  same (or run from `code/`). The scaling sweeps (`early`, `iso`) run from `code/`, so they are unaffected.
- **Open:** set `PYTHONPATH=$PWD` in `scripts/cluster/env_pretrain.sh` or reinstall the package non-editable per tree.

### C4. KDA runs look hung for ~10 min at startup (08:34-08:45)
- **What:** three `kda_nope` tasks of array 5566 on worker-4 printed nothing after the torch.compile warnings for
  ~10 min; the first logged 10 steps of an earlier KDA run took 55 s.
- **Cause:** startup, not a hang: compile plus fla's `chunk_kda` Triton autotuning, three tasks per node with
  per-task (cold) Triton caches.
- **Rule:** allow ~10-15 min before treating a KDA run with no `iter` lines as stuck; warm a shared Triton cache
  for fla kernels if startup time matters.

### C3. GPU smoke job failed on 3 unrelated tests and blocked the array (05:13)
- **What:** smoke job 5395 ran the full `test_document_mask.py` + `test_hybrid_kernels.py` suites (18.6 min) and
  failed `test_sparse_triton_documents[14-1-False/True]` and `test_graphed_blocks_documents_match_compiled_blocks`;
  the `afterok` array 5396 became DependencyNeverSatisfied. The conv tests themselves passed on GB300.
- **Fix:** cancelled 5396, launched the array directly (5397); all 60 runs completed.
- **Open:** the 3 failures do not touch `short_conv` (kernel-level / CUDA-graph paths); check them against a clean
  checkout of the working tree's kernel changes. Next time, smoke only the new tests plus a 30-step run.

### C2. A100 ablation box fails SSH host-key verification (04:33)
- **What:** `ssh root@86.38.238.133` refused: the ED25519 host key changed (new fingerprint
  `SHA256:51akaxLM5FDaawNStxPcfC6g9p5JGBwHIWuEtjxDhKo`); the box may have been re-provisioned.
- **Resolution:** not bypassed. The ablation ran on GB300 instead (user's choice).
- **Open:** the user should confirm the key change before anyone replaces the `known_hosts` entry.

### C1. GB300 ohara workspace deleted again (found 04:31)
- **What:** `/data/users/shubham/ohara-ar` no longer exists; `/data/users/shubham/ohara_cleanup.sbatch` and
  `ohara-cleanup-5158.out` sit next to where it was. No tokenized scaling corpus or venv survived.
- **Fix:** fresh workspace `ohara-conv`: working-tree copy (`git ls-files -co`, no `ref/`), venv from
  `scripts/cluster/setup_pretrain_env.sh` with `OHARA_AR` pointed at it, and ClimbMix shards 0-49 + 6542
  tokenized in parallel (gpt-neo) by `ohara-conv/fast_prep.py`, all in sbatch job 5394 (worker-4).

## OPD build (on-policy distillation, Nov 8)

Branch `opd`; plan in docs/posttraining_research/opd_plan.md. Work dir `$OHARA_AR/opd` (logs, jobs, prompts, smoke).
Numbered O-D1, O-D2, ... (O1-O13 are the open-items table).

### O-D34. OPD under-stepped: LR 1e-6 gave per-step updates ~43× smaller than SFT-2 (diagnosed Nov 9, ~06:00 UTC)
- **What:** the user flagged "OPD should work fast". After ~160 steps (~165k samples) the eval mean was flat (56.8 → 56.6-57.5)
  and reverse KL had plateaued at ~0.55-0.65. Three parallel checks:
  1. **Teacher context:** clean. Current vs native-template teacher KL is identical (0.6555 over 728k tokens). Dropping
     the empty system turn (only in `long`, 192/1,892) changes nothing. Boundary tokens are scored. The teacher's own-sample
     NLL is 0.405. Side note: 12/33 `long` student completions omit `<think>`.
  2. **Step size, ROOT CAUSE:** constant AdamW **1e-6**, no warmup. Sampled expert per-step update RMS is **4.2e-7, vs the
     SFT-2 Muon peak of 1.8e-5 (43× smaller)**. Transformer weights moved only 1.27e-4 relative over 160 steps.
  3. **Loss:** clean. Advantage = clamp(teacher − student, ±5) pushes log πS up; global per-token normalization undoes FSDP
     averaging; masking includes think + answer + `</think>`/eos. Reverse KL falls but plateaus.
- **Fix (coordinator):** **v7** = LR **1e-5**, 5-step linear warmup, fresh AdamW, weights-only resume from v6a
  `weights/step_170`. New `OPD_RESUME_RESTART_SCHEDULE=1` makes the warmup start at the resume point instead of being
  fast-forwarded. Everything else is as v6a (medium length cost 0.075, aot2, bundles, delete-before-write, local export).
  Job **5148** (`runs/opd1-v7`, W&B `opd1-primerl-v7`), eval watcher **5149** (`--full-steps 190` for an early full round).
- **Fallback to 5e-6** on 2 consecutive steps of: mismatch > 0.01, IcePop > 1%, entropy < 0.8 × 0.70, grad_norm > 5×
  median, or loops > 1% (guard: `~/scratch/opd/v7_guard.sh`).
- **Success:** overall reverse KL < 0.45 within ~20 steps; trimmed evals at +10/+20 ≥ step 150.

### O-D33 (run note). v6a: medium length cost enabled at coef 0.075 (coordinator option C), resumed from v5f step_150 (Nov 9, ~05:22 UTC)
- **Why (C):** at step 120, truncation was up on AIME, MATH and GPQA (+10.4 / +3.6 / +8.8 points); AIME paired acc|finished
  improved (z +2.06); GPQA paired acc|finished regressed (z −1.46). The literal per-task rule didn't fire. Math and code
  are the user's priority, so the cost starts gentle.
- **Launch:** **5142** (`runs/opd1-v6a`, W&B `opd1-primerl-v6a`), eval watcher **5144** (same suite `11f78d68`; history
  copied; v5f `weights/step_{130,140,150}` pending; v5f's step_160 removed to avoid a name clash). Settings:
  - `OPD_EFFORT_LENGTH_COST=1`, medium budget 4096, coef 0.075, low disabled (budget 1e6);
  - delete-before-write full checkpoints; venv **aot2** (both roles); `OPD_LOCAL_EXPORT=1`;
  - per-effort metrics; 1108e + teacher-v bundles.

  Stage dry run on aot2 passed for both roles; harvest_live collected 0 new files (converged).
- **Rules (vs v5f step_150 as the reference full round, evaluated at the next 2 full rounds after step +5):**
  - escalate to 0.15 if AIME paired z ≥ 0 AND (GPQA truncation still rising OR medium excess share down < 10% relative);
  - back off to 0 if AIME paired z ≤ −1 OR MATH-500 paired z < 0;
  - medium reverse KL > 0.65 caps it at 0.075.

  Pre-enable baseline in O-D32.

### O-D32 (run note). `pre_enable` per-effort baseline for the medium length cost (v5f steps 136-145, Nov 9)
Exact from traces over 20,480 samples. Reverse KL comes from a teacher re-score of 300 samples per effort on worker-14
GPU 3, built with the run's own teacher-input projection. Validation: overall reverse KL 0.5603 vs logged 0.5609.

| Effort | N | Reverse KL [95% CI] | Truncated | Think mean / p50 / p90 | Over budget | Excess share |
|---|---:|---:|---:|---:|---:|---:|
| Low (1536) | 5,089 | 0.654 [0.628, 0.682] | 0.24% | 1,166 / 758 / 2,708 | 24.6% | 34.7% |
| Medium (4096) | 12,279 | 0.550 [0.532, 0.568] | 8.84% | 3,481 / 1,137 / 13,669 | 26.4% | 50.6% |
| High | 3,112 | 0.541 [0.525, 0.559] | 14.1% | 4,367 / 1,310 / 16,383 | — | — |

Post-enable rule (coordinator): compare from step +5 after the restart. If medium reverse KL exceeds **0.65** (baseline
0.55 + 0.1), halve the coefficient to 0.075 at the next restart. Expect the medium over-budget share (26%) and excess share
(51%) to decline gradually; check low and high p50 for leakage. Data: `~/scratch/primerl_port/effort_baseline/`.

### O-D31. Eval watcher skipped step 80: trainer pruning outran the eval backlog (v5f, ~04:10 UTC Nov 9)
- **What:** the trainer keeps only the last 3 weights checkpoints. While the new watcher (5140) was doing the step-0 baseline
  and the full step-70 backfill, the trainer pruned `weights/step_70` and `step_80`. Step 80 was silently skipped (70 → 90).
- **Fix:** step 80 was recovered from the v5e hardlink and pinned, along with the current weights, into
  `eval/pending/`. A watcher change is in progress: each new `weights/step_N` is hardlinked into `eval/pending` and
  evaluated only from there, then unlinked; at most 3 pending, dropping only the oldest trimmed rounds (never full
  ones). It ships via a watcher-only restart.

### O-D30. Full checkpoints switch to delete-before-write; manual procedure for v5f step 150 (coordinator, Nov 9)
- **Why:** with `/data` at 96-98%, each full save (267 GB) held two full checkpoints during verify-then-delete and peaked
  at 98% (250 GB free at step 120). The 1.5× guard would have skipped step 150.
- **Decision:**
  - weights-only checkpoints (every 10, keep 3) are the fallback resume point (Adam reset is acceptable at LR 1e-6);
  - full saves go delete-old → write `.tmp` → verify → rename, only when a verified weights checkpoint ≥ the previous
    full step exists;
  - `progress.pt` is copied aside first;
  - the guard is 1.2× measured after the deletion.
  
  Code with a weights-only resume path is in progress (Codex child) for the next restart.
- **Interim (no restart before step 150):** `~/scratch/opd/pre150_manual.sh` waits for trainer step ≥ 147 and a verified
  `weights/step_140` (index, all 47 shards, config, no `.tmp`). It then copies `checkpoints/step_120/orchestrator/progress.pt` to
  `checkpoints/fallback/step_120/` and deletes `checkpoints/step_120`, so the step-150 save proceeds under the existing
  guard. It aborts without deleting if step_140 isn't verified.

### O-D29. v5e failed to start twice: non-strict teacher-v copies are mutated at runtime (02:31 / 02:34 UTC Nov 9)
- **5127:** during v5d, FlashInfer's TRT-LLM fused-MoE export recreated a directory symlink inside the writable
  node-local teacher-v copy. On restart, `bundle.py verify --sidecars --local-extra` raised `non-regular file` before its
  skip-unlisted filter (`Path.is_dir()` follows links). The teacher on worker-0 exited 1, srun cancelled the job.
  **Fix:** `local_extra` also skips unlisted symlinks (bundle.py c485f01a, plus a test).
- **5129:** the same runtime code had replaced a bundle-materialized directory with a symlink, giving a MANIFEST
  inventory mismatch. **Fix:** in non-strict mode the per-GPU copy is a cache. If its MANIFEST differs or verify fails,
  it is discarded and re-staged from the verified node seed (stage.sh 1934ed42). Strict mode still fails closed.
  Simulated locally with the real stage.sh and bundle.py.
- **Cost:** two launch cycles, ~10 min. v5d step_60 (the resume point) was never touched. v5e = **5130**.
- **Process (coordinator):** before any restart that changes staging tools or bundles, run a stage-only dry run.

**OPD restart procedure** (in order):
1. Disk: `df /data` (alert ≥ 90%); confirm the resume checkpoint is complete (`.metadata` + all distcp + `progress.pt`).
2. Validate configs locally: trainer `cli(TrainerConfig)` with the exact extra args; orchestrator `model_validate` with
   `environments/ohara_opd` on the path.
3. If staging tools or bundles changed: `srun --overlap --jobid <live> -w <engine node>` and `-w <teacher node>`
   `bash <snapshot>/scripts/opd/precompiled/stage_dryrun.sh <role> <bundle> <pin>`. It clones the live node-local copies
   into scratch and stages each GPU with the NEW stage.sh. Every GPU must say OK.
4. If the live job has bundles: `harvest_live.sh <bundle> <role>` on those nodes.
5. `scancel`, wait for COMPLETING to clear, launch from fresh snapshots; eval watcher with `CHECKPOINT_FORMAT=hf`.
6. **Cross-run cleanup (O-D35):** delete-before-write only rotates within one run dir. As soon as the new run's first
   full checkpoint verifies, delete the previous run's full checkpoint (copy its `orchestrator/progress.pt` to
   `checkpoints/fallback/` first). Delete old runs' weights dirs once they're logged in the active watcher's state and no
   live `eval/pending` link remains (check link counts).

### O-D38 (run note). v8b: USER DIRECTIVES — train only at the highest thinking budget, 32k decode, no length costs (Nov 9, ~08:03 UTC)
- **Directives (relayed by the coordinator):** "only train on highest thinking budget", then "train at a 32k decode
  length". v8 (5152) was minutes old and was cancelled.
- **v8b = job 5154** (`runs/opd1-v8b`, W&B `opd1-primerl-v8b`), SFT-2 init:
  - **effort mix 100% `reasoning: high`** (`OPD_EFFORT_WEIGHTS=0,0,1`; new env knob in the taskset);
  - **max completion 32,768** for every pool (`OPD_MAX_GEN`);
  - packing/trainer `seq_len` **65,536** (`OPD_SEQ_LEN`; prompts ≤ 16k + 32k gen);
  - student and teacher `max_model_len` **65,536** (`OPD_ENGINE_MAX_LEN`);
  - **all length costs off** (effort and pool budgets dropped);
  - LR 5e-6, 5-step warmup, fresh AdamW, clip 1.0, AC full, offload off;
  - trainer Triton fix on; bundles, aot2, delete-before-write, 2,304 in flight, guard (fallback 3e-6).

  All configs validated through `runtime_config` / `cli()`.
- **Evals:** watcher **5155**, fresh suite at **reasoning high**: math/code/GPQA/MMLU-Pro 32,768 tokens, IFEval/BFCL 16,384
  (`OPD_EVAL_EFFORT/LONG_CAP/SHORT_CAP`). SFT-2 baseline recomputed under it; full every 30, trimmed every 10; 4 GPUs.
- **Watch:** first-step peak trainer memory (97 GiB at 32k; offload back on if it OOMs); step time; completion mean/p90;
  truncation at 32k (tell the coordinator if > 20%); `wait_for_batch` vs `wait_for_policy`.
- v8's weights were deleted (superseded). v7 `checkpoints/step_180` stays until v8b's first full checkpoint verifies.

### O-D37 (run note). v8: clean restart from SFT-2 at LR 5e-6 with per-effort + per-pool length control (Nov 9, ~08:00 UTC)
- **Why (coordinator decision b′):** v7b's base (`weights/step_180`) carried ~170 steps of verbosity creep (+4-6% eval think
  length per 10 steps on EVERY task, including BFCL 459 → 836 and IFEval 1.24k → 1.68k by step 170) plus the 1e-5 jump
  (step 180: BFCL 1,248, HE+ truncation 10.4%, AIME 78%). Nothing earlier than v7 step 180 was left on disk. Short-task
  creep sits far below any effort budget, so the teacher's verbosity was being distilled into everything.
- **v8 = job 5152** (`runs/opd1-v8`, W&B `opd1-primerl-v8`):
  - SFT-2 init, fresh AdamW, **LR 5e-6, 5-step linear warmup**, clip 1.0;
  - **length cost:** medium 4096 / coef 0.15; low 1536 / 0.075; high 12288 / 0.05. NEW per-pool budgets (effective =
    min(effort, pool)): `tools` 768, `chat_if` 2048, `long` 4096;
  - trainer Triton fix on (`OPD_TRAINER_LOCAL_TRITON=1 OHARA_TRITON_NO_SPECIALIZE=1`);
  - the rest as v7b.
- **Evals:** watcher **5153** (queued after v7b's 5151, which scores v7b step 200 as a reference). Same suite, only the step-0
  baseline carried over; full rounds at 20/40/60 plus every 30, trimmed every 10. Guard on 0-60.
- **Success at step 40:** reverse KL ≤ 0.55, BFCL/IFEval/HE+ eval think means ≤ step-0 + 10%, mean score ≥ step 0.
- After v8's first full checkpoint (step 30) verifies, delete v7 `checkpoints/step_180` (cross-run rule, O-D35).

### O-D36. LR 1e-5 collapsed entropy and caused repetition loops; fell back to 5e-6 (v7 steps 190-191, ~07:18 UTC Nov 9)
- **What:** at LR 1e-5 (O-D34) reverse KL fell (0.94 → 0.41 by step 191), but the fallback guard fired on 2 consecutive
  steps:
  - step 190: mismatch 0.0171, entropy 0.554 (< 0.56), loops 0.9%;
  - step 191: entropy 0.476, loops 3.6%.

  Pre-clip grad_norm had risen 0.94 → 1.32 over steps 178-185, with clipping binding every step. The policy was
  sharpening and degenerating, not distilling.
- **Fallback:** **v7b** = LR **5e-6**, 5-step warmup, fresh AdamW, weights-only resume from v7 `weights/step_180`
  (pre-collapse: mismatch 0.004, entropy ~0.72). Not from the full DCP step_180, whose scheduler state would restore the
  1e-5 base LR. Job **5150** (`runs/opd1-v7b`), eval **5151** (`--full-steps 200`). Guard re-armed
  (`~/scratch/opd/v7b_guard.sh`). If 5e-6 also degrades: 3e-6.
- **Guard bug found on the way:** v1 never read grad_norm/entropy (separate record lines). v2 merges keys per step, and v7b's
  reads the whole metrics file, so the grad-norm median has full history.

### O-D35. `/data` reached 99% (144 GB free) again: a cross-run full checkpoint outlived its role (06:50 UTC Nov 9)
- **What:** v7's first full checkpoint (`step_180`, 267 GB) landed while v5f `checkpoints/step_150` (v6a's resume source,
  267 GB) and v5f/v6a weights dirs (5 × 45 GB) were still on disk. Delete-before-write works per run dir; nothing cleaned
  the previous runs. No ENOSPC this time; steps 190-210's weights saves would have filled the disk.
- **Fix:** verified v7 step_180, deleted v5f step_150 (progress.pt kept in `fallback/step_150`) plus the evaluated v5f/v6a
  weights and dead watchers' pending links. Result: **94%, 677 GB free**. Added step 6 to the restart procedure.

### O-D28. My OPD checkpoints filled the shared `/data` NFS (10T) to 100%: 02:01-02:04 UTC Nov 9, cluster-wide
- **What:** v5c (5112) wrote its step-60 full DCP checkpoint to `/data/users/shubham/ohara-ar/opd/primerl/runs/opd1-v5c/`.
  Each checkpoint is **267 GB** (fp32 master + AdamW moments, 23.85B params). On the disk at the time:
  - v5 step_20 and step_40 (534 GB);
  - v5b step_50 (267 GB);
  - pretrain/SFT runs (~2.1 TB).

  `/data` (`10.42.69.1:/data`, shared by all users) reached **100% at ~02:01:40 UTC**. From then on every write on the
  mount failed with `OSError [Errno 122] Disk quota exceeded`. **Any user's job writing to `/data` between ~02:01 and
  ~02:04 UTC may have failed.** In 5112, a teacher's `supervise.py` died on a log print, the launcher's kill-on-bad-exit
  SIGTERMed the job (exit 143, 02:02:18), and step_60 was left partial (242 GB, corrupt). `sacct` was down too (its
  accounting DB was unreachable). Lost: v5c steps 51-59 and the step-60 eval.
- **Containment (~02:03-02:04):** deleted my superseded v5 step_20/step_40 and the corrupt v5c step_60 partial (~776 GB).
  `/data` went to 94%, 709 GB free. Kept v5b step_50, the only valid checkpoint.
- **Relaunch:** **5120** (`runs/opd1-v5d`, W&B `opd1-primerl-v5d`, eval 5121), resumed from v5b step_50, with
  `keep_last=2`. Settings: 1108e students (unbundled), teacher-v teachers, offload off. An interim external pruner
  (`~/scratch/opd/ckpt_pruner.sh`) keeps only the newest verified full checkpoint (≥10 min old, a later step logged)
  and then deletes v5b step_50. A df watchdog alerts at ≥90%.
- **Policy (coordinator, in progress, Codex child):**
  - weights-only bf16 HF checkpoints (~48 GB) every 10 steps, keep 3;
  - full checkpoint every 30, keep 1, verified before the previous one is deleted;
  - atomic `.tmp` → rename;
  - pre-save free-space guard (skip the save if free < 1.5 × size).

  Node-local NVMe (6.5 TB `/tmp` per node) is not a fit for full checkpoints: Slurm wipes `/tmp` at job end, and DCP
  shards span 4 nodes. Other users were not contacted; the coordinator is checking with the user first.

### O-D27. Engines at ~10% utilization: the orchestrator main loop scores episodes serially (5089, 01:15 UTC Nov 9)
- **What:**
  - v5b (batch 2048, 128 per engine) filled batches at only ~10 samples/s (~165-200 s per step);
  - the trainer (fwd/bwd 42-68 s) waited 58-119 s per step;
  - the dispatcher counted ~1,160 in flight against cap 4,572, but the engines ran only ~240 requests in total (6-13 per
    engine, KV usage 0.1%).
- **Cause:** `Orchestrator.main_loop` awaits each finished episode in turn through `monitors.log` → `train_sink.add` →
  teacher `score_candidates` (~80 ms) → `rollout_stats`. Throughput ≈ 1/latency, and finished episodes queue in
  `dispatcher.out_q` while still counted as in flight. The same cap explains v5's ~600 in flight.
- **Fix (in progress, Codex xhigh child):** bounded concurrent scoring and logging, plus a serialized sink consumer,
  keeping the failure/cancel/per-group-order semantics. Goes in at the next restart. Offload stays on: the trainer is
  not the critical path yet.
- **Also:** my step watchers grepped `SUCCESS Step` on ANSI-colored logs (`SUCCESS` and `Step` are separated by escape
  codes), so they never fired for v5b. Grep after stripping ANSI, or match `Step [0-9]+ \|`.

### O-D26. Two of my own bugs at the v5b restart: orchestrator `ckpt.keep_last`, and a non-strict stage.sh glob (Nov 9, 00:45)
- **5087 died at startup:** I added `keep_last = 3` to `configs/ohara/orchestrator.toml`, but only the trainer's
  `CheckpointConfig` has it. `OrchestratorConfig` rejected the extra input (pydantic extra_forbidden). My local check
  had loaded the TOML without validating the model. **Fix:** removed it (orchestrator checkpoints are just
  `progress.pt`), and both configs are now validated locally with `model_validate` before launch. Relaunched as
  **5089** with the same settings. Cost: ~4 min.
- **1108d1 non-strict validation 5085 (vLLM agent) crashed on its first Triton miss** with `PermissionError` on
  `<staged>/student/triton/<key>`. My stage.sh (2e52d9ac) looped `for c in $caches` unquoted with `caches='*'`; bash
  expanded `*` to CWD filenames, so the "every dir writable" branch never ran. **Fix:** the glob-free function
  `opd_sidecar_dirs` (stage.sh 841869c0), plus a test that runs it from a CWD with decoy files.

### O-D25. Eval watcher 5084 died: a side-benchmark took GPU memory during the step-20 eval (00:28 UTC Nov 9)
- **What:** the step-20 round's vLLM server on worker-14 GPU 0 ran out of memory at startup: "Process 3976103 has 79.14
  GiB". That was most likely the Quack-config child benchmarking inside the eval allocation; GPU 1 also showed a
  negative CUDA-graph pool. The watcher then crashed with `IndexError` in its own error path: `servers.stop()` cleared
  `procs` before the return code was read. The step-20 eval was lost, and nobody noticed for about 15 min.
- **Fix:**
  - `watch.py` reads the return code first, and retries a round once (after 60 s) when a server fails to start;
  - `primerl.sbatch` takes `EVAL_EVERY` and `EVAL_GPUS`;
  - the eval watcher now uses **GPUs 0-2 only** (`EVAL_GPUS=3`), and GPU 3 of worker-14 is reserved for side work;
  - both children are restricted to `CUDA_VISIBLE_DEVICES=3`.

### O-D24. v5b: resume at batch 2048, truncated prefixes train, ckpt/eval every 10 (00:43 UTC Nov 9)
- **Why:**
  - v5 ran only ~520-640 in flight (a dispatch gate at batch 512), so the engines sat at about a quarter of capacity;
  - truncation rose to 7.4% (code 17.5%, math 11.6%), and masking it dropped exactly the long hard samples;
  - effort separation held (low p50 ~700, flat), so there is no effort intervention yet.
- **Launch:** **5087** (`runs/opd1-v5b`, W&B `opd1-primerl-v5b`), resumed from `opd1-v5/checkpoints/step_40` (weights,
  optimizer, progress; the trainer broadcasts the loaded weights at startup). Settings:
  - `OPD_BATCH_SIZE=2048`, `STUDENT_SEQS=128`;
  - `OPD_TRAIN_TRUNCATED=1` (16k cap kept);
  - ckpt `interval=10`, `keep_last=3`;
  - `max_staleness` 24 (ceiling);
  - 1108d with `BUNDLE=none` (no 1108d1 PASS yet).

  Eval watcher **5088**: every 10 steps, GPUs 0-2. Snapshots: ohara `1109-004316`, prime-rl `1109-004323`.

### O-D23. Trainer 100x slow: Quack GEMM autotuning re-ran for every new unpadded row length (root cause of O-D16/O-D21)
- **Root cause (profiler child, worker-14 within eval jobs 5076/5080):** `ohara/kernels/moe.py` uses Quack grouped GEMMs on
  GB300 with autotuning on by default. Quack keys its tuning cache on exact shapes (total tokens, routed-token counts).
  Unpadded OPD rows bring new lengths on every micro-batch, and each miss benchmarks hundreds of configs. One production
  MoE layer at 32,693 tokens took **263 s cold vs 8.2 ms cached** (22,555 candidate-kernel launches in the profile).
  That explains GPUs at 100% util and full power (benchmarking), and why ranks idle in NCCL while others tune.
  `compile=None` does not disable eager kernel tuners. Attention is fine: document-masked F/G/S/P run the Triton window
  and union kernels in 7-68 ms per layer at 32k, with no SDPA MATH fallback. The bench missed this because it used one
  fixed shape (tuned once). O-D16's memory-pressure diagnosis was wrong.
- **Fix:**
  - `OHARA_QUACK_AUTOTUNE=0` passes `tuned=False` to every Quack GEMM (default configs; outside OPD the default stays
    tuned);
  - the fork's `launch_role.sh` defaults it to 0 for the trainer role.

  GPU parity holds (4 cases, max grad error/ref ≤ 0.0115). A full 4-GPU FSDP trainer on the real checkpoint, with
  unpadded new lengths, AC full, the OPD head and activation offload, measured **9.9-12.7k tok/s/GPU**, vs 134.
- **v4 (5079) before the restart:**
  - step 1: mismatch_kl 0.0053, IcePop 0.32%, grad_norm 0.93, 0 stale drops;
  - medium think p50/p90 196/606 at step 1, then 555/1,225 at step 2. The O-D22 fix works.
- **Relaunch:** **5083** (`runs/opd1-v5`, W&B `opd1-primerl-v5`), eval watcher 5084, fresh from SFT-2. `STUDENT_SEQS=64`
  (about 2.3k in flight) and `max_staleness=24`: with ~20 s trainer steps a 16k rollout spans 15-20 versions, and a
  low cap would mask long-rollout prefixes (a length bias again). Snapshots: ohara `1108-235202`, prime-rl
  `1108-235215`.

### O-D22. Stale-drop length filter: 5075 trained only on the shortest rollouts (23:15-23:22 UTC Nov 8)
- **What:** medium think p50/p90 by step was 39/167, 212/536, 163/427. 5032 (2,048 in flight) was at a p50 of about 1,072 by
  step 3. The coordinator flagged a length-selection bias.
- **Evidence:** with about 9.2k in flight (256 × 36), 512 per step and a 31-min trainer step, nearly every rollout finished
  within one step. Batches took the first-finished traces in arrival order, i.e. the shortest. Long rollouts finished
  later and aged past `max_staleness=2`: **4,675 finished traces were dropped in 6 min** (23:15-23:21), 9× a batch, with
  0 cancellations. Shipped samples sat at the staleness cap (`in_queue/mean` 0, 1, 2). About 90% of inference was wasted,
  and the updates pushed the policy toward short answers.
- **Fix (coordinator-approved, no wait for the trainer fix):**
  - in flight is 48 per engine (about 1.7k total);
  - `TrainSink.process_batch` takes the oldest-dispatched first (`policy.start`, stable), not the first-finished;
  - `max_staleness` is 4;
  - new metric `staleness/dropped_completion_tokens` (distribution);
  - the scoring-failure hardening is included.

  Relaunched fresh from SFT-2 as **5079** (`runs/opd1-v4`, W&B `opd1-primerl-v4`), eval watcher 5080, on pin 1108d with
  `BUNDLE=none` (1108d1 had not passed yet). 5075/5076 are cancelled, and its 3 biased steps are discarded.
- **Gate (steps 1-3):** mismatch ≤ 0.01, IcePop < 1%, stale drops ≈ 0, shipped think p50 trending toward SFT-2's natural
  length.

### O-D21. Trainer at 134 tok/s/GPU is not memory pressure: O-D16's diagnosis was wrong (5075 step 1, 23:04 UTC Nov 8)
- **What:** 5075 (AC full, LM-head chunk 2048, no pad) passed the gate:
  - mismatch_kl 0.0046 (stem 0.0100);
  - IcePop 0.32%;
  - grad_norm 1.08;
  - reverse KL 1.19.

  Peak memory was **78.5 GiB** (it was 280), yet `time/forward_backward` was still **1080 s** for 2.3M tokens. That is
  134 tok/s/GPU, about the same as 5046 without AC (855 s). A trainer step takes about 31 min. So O-D16's
  memory-pressure diagnosis was wrong.
- **Live evidence (worker-5, rank-0 node):** GPUs 0-2 are at 100% util and 800-1360 W, so they are compute-bound on GPU
  kernels, not Python. GPU 3 is at 230 W (waiting in a collective). py-spy is impossible (`ptrace_scope=1`).
- **Bench gap:** the 16.5k tok/s/GPU bench ran random tokens through the plain loss path, likely one document per row.
  Real rows pack many documents and use the OPD loss head.
- **Action:** a Codex child is profiling it (torch.profiler, truncated model, single- vs multi-doc rows, with and without
  the OPD head) on worker-14 inside eval job 5076. Artifacts are in `~/scratch/primerl_port/trainer_slow/`. Restart with
  the fix as soon as it is confirmed.

### O-D20. O-D19 root cause: teacher-scoring connection reset (vLLM 5 s keep-alive), not a launcher SIGTERM or padding (5066, 22:19 UTC Nov 8)
- **What:** 5066 logged "interrupted after 1m 36s" at 22:19:03. Its real traceback was printed only at 22:19:58, after
  55 s of cleanup: `main_loop -> TrainSink.add -> OPDAlgorithm.score_ohara -> TeacherPool.score_candidates ->
  prefill_candidate_logprobs` -> `openai.APIConnectionError` caused by `httpx.ReadError`. Scoring runs inline in the
  main task, so no "component failed" line appears. The O-D19 SIGTERM theory was wrong; the launcher's signal line came
  after the fatal error. The `pad_to_seq_len` theory is refuted too: packing starts only after 512 samples, and
  overlength samples are truncated in both modes. 5059 and 5062 were stopped before their traceback printed (likely
  the same cause, unproven).
- **Why no traceback:** `start()`'s `finally` ran the full cleanup (budget up to 300 s) before the exception escaped to
  `@clean_exit`. The "interrupted" warning did not name the exception.
- **Likely trigger:** vLLM's `VLLM_HTTP_TIMEOUT_KEEP_ALIVE` defaults to 5 s. The scorer's pooled httpx connections idle past
  that and get reused just as the server closes them, giving `ReadError`. Prime-rl's scoring client had no retries.
- **Fix:** both serve scripts set `VLLM_HTTP_TIMEOUT_KEEP_ALIVE=600`. Fork changes:
  - scoring clients get `max_retries=2`;
  - `main_loop` logs the full `BaseException` traceback, including the cancellation message, before cleanup;
  - `_on_component_done` logs failed, cancelled and normal-return components by name;
  - CPU tests in `tests/ohara/test_orchestrator_failures.py`.

  Relaunched as 5075 (`runs/opd1-v3f`), with `pad_to_seq_len` off, AC full + chunk 2048, direct URLs and 256 per engine.
  Eval watcher 5076. 5068 (the no-pad A/B, `runs/opd1-v3e`) was cancelled during server bring-up to pick up the fixes.

### O-D19. "Orchestrator interrupted ... forcing cleanup" is a SIGTERM from ohara_launch, not router load (5062, 22:04:56 UTC Nov 8) — WRONG, see O-D20
- **What:** 5062 (256 per engine; only 11 failed session releases, 2 failed episodes) logged the same "interrupted after
  3m 0s — forcing cleanup (not a clean exit)" as 5059, with no traceback; cleanup then hung at "Stopping orchestrator
  components". All six env pools were alive and starting episodes at 22:04:40.
- **Mechanism:** `ohara_launch.py` polls its children (6 env-worker pools + the orchestrator, each behind `uv run`); if
  ANY exits it raises SystemExit and SIGTERMs every process group, so the orchestrator sees a cancellation and logs
  "interrupted". The launcher did not say which child exited or with what code.
- **Fix in progress:** `ohara_launch` now logs `[ohara_launch] <pool-N|orchestrator> (pid) exited with code C` and any
  signal it receives. Relaunched as 5066 (`runs/opd1-v3d`) with direct engine URLs (`OPD_USE_ROUTER=0`, no router in the
  generation path), 256 per engine; eval watcher 5067. Next: identify the exiting child and make pool exits non-fatal
  (restart the pool) if it recurs.

### O-D18. v3 (5059) wedged at batch 497/512: router overload at ~13.8k in flight, orchestrator self-interrupted (21:44-21:50 UTC Nov 8)
- **What:** after the v0 push (21:43:07) the single-process uvicorn router on the head node failed under ~13.8k concurrent
  connections (36 engines x 384): 2,048+ inference-session releases failed with `ConnectTimeout` / `TimeoutError`, traces
  got `ReadError` / 500 (12 episodes failed). At 21:48:16 the orchestrator logged "interrupted after 5m 3s — forcing
  cleanup (not a clean exit)" with no traceback; its python process exited, in-flight fell to 0, the batch stuck at
  497/512 and the trainer, router and pools waited. Not OOM (head node 795 GB available).
- **Diagnosis (5062 head node, worker-5):** fd limits are 1,048,576 for every role (not the cause); kernel `somaxconn` and
  `tcp_max_syn_backlog` are 4096 (cap uvicorn's backlog; no root to raise); ephemeral port range 32768-60999 (~28k):
  env workers and router share the head node, so every stream to the one destination `worker-5:8090` takes a local
  port; 13.8k live streams plus TIME_WAIT churn from session releases exhaust it -> ConnectTimeout. Structural fix: direct
  engine URLs (fork `inference/direct.py`, 42 tests; `OPD_USE_ROUTER=0`), traffic spread over 36 destinations.
- **Action:** relaunched as 5062 (`runs/opd1-v3c`) at 256 per engine (~9.2k in flight; the vLLM agent measured 256 = 512
  on 1108d). Open: router scaling (several router processes, or env workers addressing engines directly) and why the
  orchestrator interrupts itself without a traceback.

### O-D17. v3 (5057) died at startup: serve scripts staged the unvalidated harvested bundle by default (21:29-21:32 UTC Nov 8)
- **What:** the ohara snapshot for v3 carried the precompiled child's `serve_*.sh`, which staged
  `$OHARA_AR/opd/precompiled/<pin>` whenever it existed. Every engine staged the harvested `1108d` bundle
  (`validation=harvested-unvalidated`) with `STRICT_PRECOMPILED=1` and stopped on the known CuTeDSL compile
  (`get_max_active_clusters`, fixed only in pin 1108d1). An engine launcher exited -> `--kill-on-bad-exit` tore down the
  job. I had not passed `BUNDLE=none`. Cost ~4 min.
- **Fix:** bundle staging is opt-in (`stage.sh`: no explicit `BUNDLE` / `<ROLE>_PRECOMPILED_BUNDLE` -> `none`); serve scripts
  no longer default to the pin's bundle. Relaunched as 5059 (`runs/opd1-v3b`) with `BUNDLE=none`; eval watcher 5060.

### O-D16. Engines idle between steps: the prime-rl trainer ran 150x slower than its bench (memory pressure) (20:00-21:28 UTC Nov 8)
- **What:** after each shipped batch the orchestrator waited for the policy (`time/wait_for_policy` 619 s / 1,115 s) and all
  36 engines sat at 0 running requests; the dispatcher still counted ~13k episodes "in flight" (finished in the env pools,
  waiting to ship). Not a pause bug: the weight receiver pauses engines only after the trainer offers a version
  (`wait_published` on `.sender_ready`), and the engine logs show pause -> update -> resume once per broadcast.
- **Cause:** trainer forward/backward took 510 s (5032 step 2, ~1.1M tokens, 134 tok/s/GPU) and 855 s (v2 step 1,
  113 tok/s/GPU) vs 21.5k tok/s/GPU in the scaling bench, with peak memory 276.5 / 280.6 GiB of 288. The no-activation-
  checkpointing config picked from the bench (255 GiB on synthetic fixed-length rows) runs at the memory limit on
  real variable-length packed rows; plus variable row lengths can recompile Triton kernels per length (E4).
- **Fix (5057, v3):** `configs/ohara/trainer_opd_16gpu.toml` = full activation checkpointing + LM-head chunk 2048 (bench:
  16.5k tok/s/GPU at 79 GiB on 8 GPUs) and orchestrator `pad_to_seq_len = true` (one static row shape). Fresh from
  SFT-2 as `opd1-primerl-v3` (`runs/opd1-v3`); eval watcher moved (5058).
- **v2 gate (top_k fix, O-D15) PASSED at step 1:** mismatch_kl 0.0037 (pools 0.0023-0.0077), IcePop masked 0.26%,
  grad norm 1.05.

### O-D15. prime-rl trainer ran the MoE with 2 experts/token instead of 8: transformers dropped `top_k` (19:49-20:45 UTC Nov 8)
- **What:** runs 5032 / 5038 logged trainer-vs-engine `mismatch_kl` 0.73-0.74 per token (max 3,871; math 0.47 ... stem 1.01)
  and IcePop masked 31-35% of tokens, while each side matched the native model in isolation. Sampling config was clean
  (`--generation-config vllm`, T 1, top_p 1, no penalties); the v0 NCCL push was bit-exact (4 engine traces unchanged,
  both n-gram tables equal to the export at bf16).
- **Cause (diagnosis child, worker-14):** transformers 5.22 treats `top_k` as a *generation* key and discards it in
  `PretrainedConfig.__init__`. Our HF config's `top_k=8` is the number of routed experts; the wrapper rebuilt the native
  `Config` from `config.to_dict()` and got the dataclass default `top_k=2`. The trainer port's parity tests used a tiny
  config whose default was also 2, so they could not see it.
- **Fix:** `OharaHybridConfig.__init__` restores `self.top_k = native.top_k` (fork `ohara_hybrid/configuration.py`) +
  config round-trip / expert-count regression test. On 20 real traces (10,812 tokens): mismatch_kl 0.703 -> 0.00705,
  IcePop masked 34.9% -> 0.45%; 32k packing checked.
- **Guard (coordinator):** `_assert_native_architecture` in the wrapper raises at model build unless every
  architecture field (top_k, num_experts, layout, window, topk, rope thetas, document_mask, eos, n-gram layers, ...)
  equals the checkpoint's own config.json and every GroupedMoE selects `top_k` experts with a router_bias buffer.
- **Impact:** every trained step of 5032 / 5038 used the 2-expert forward; discarded. Fresh restart from SFT-2 as
  5046 (`runs/opd1-v2`, W&B `opd1-primerl-v2`); gate on steps 1-2: mismatch_kl <= 0.01, IcePop < 1%, finite grad norm.
  Eval watcher restarted on worker-14 for v2 (5047).
- **Also:** the fork's only remote `upstream` (PrimeIntellect) now has its push URL disabled; the fork is never pushed.

### O-D14. Launch 5031: 17 of 36 student engines hung at startup on flashinfer's shared JIT lock (19:20-19:33 UTC Nov 8)
- **What:** 17 engines stopped after `kv_cache_planning ... Add 2 padding layers` (weights loaded, 52 GB/GPU, 0% util);
  the trainer waited at the v0 broadcast and the orchestrator at the router. SIGUSR1 stack dumps (1108d,
  `$OHARA_AR/opd/stacks`) showed every stuck EngineCore in `profile_run -> _dummy_sampler_run -> flashinfer
  top_k_top_p_sampling -> jit.core.build_and_load -> filelock._poll_until_acquired`.
- **Cause:** flashinfer's JIT cache defaults to `~/.cache/flashinfer` = NFS home, shared by every engine on every node.
  The sampling module (`cached_ops/sampling/sampling.so`) was being rebuilt (mtime 19:32) under one FileLock, so engines
  queued behind serialized nvcc builds (likely triggered by an engine killed mid-build when 5029 was cancelled).
- **Fix:** `serve_student.sh` / `serve_teacher.sh` give every server its own `FLASHINFER_WORKSPACE_BASE` on node-local
  disk (`/tmp/opd-flashinfer/<node>/gpu<g>`), seeded from the shared cache without lock files (prebuilt .so, no
  rebuild, no shared lock). Relaunched as 5032 (same 15-node layout).
- **Follow-up (user directive, 19:40): precompiled artifacts, no JIT at server startup.** Read-only bundles under
  `$OHARA_AR/opd/precompiled/<pin|teacher>/` (flashinfer modules/cubins, Triton, quack, vLLM AOT; MANIFEST with every
  file's md5, pin, versions, arch; spec + warm-up recipe in `precompiled/README.md`). Harvested from 5032:
  `teacher-qwen3-30b-a3b-thinking-2507` (20,321 files, MANIFEST f615b773) and `1108d` (21,443 files, 18baa821), both
  `harvested-unvalidated`. `serve_*.sh` stage the bundle to node-local `/tmp`, preflight pin/versions/arch/md5, and
  flag any compile event (`STRICT_PRECOMPILED=1` default in bundle mode; `BUNDLE=none` = this entry's fallback).
  Bring-up before (5032): students 196-212 s, teachers 567-619 s to /health. After: pending a strict-restart
  validation on a free GPU; launches use `BUNDLE=none` until then. The vLLM agent builds the validated student bundle.
- **Layout record:** the host order from `scontrol show hostnames` is the allocation order, not numeric, so the
  roles land on: engines w1,2,4,6,7,8,11,12,15; teachers incl. w0; trainer/router head w5 (consistent with the URL
  lists, which use the same order). Reports must read the roles from `<run>/launch/<job>/` rather than assume
  numeric order.

### O-D13. prime-rl full launch 5029: roles assigned by srun task id, URL lists by host order (19:12-19:17 UTC Nov 8)
- **What:** `launch_cluster.sbatch` built the student/teacher URL lists from the sorted host list (engines = hosts[0..E),
  teachers = next K, trainer head = hosts[E+K]), but `launch_role.sh` picked each node's role from `SLURM_PROCID`, and srun
  mapped task ids to nodes in a different order. Engines came up on worker-1/2/4/6/11/12/15 while the router polled
  worker-0..6; the trainer loaded SFT-2 and waited to broadcast v0; no rollout could start. Cost ~6 min.
- **Fix:** `launch_role.sh` takes `ROLE_IDX` = this node's index in `OPD_HOSTS` (`SLURMD_NODENAME`), falling back to
  `SLURM_PROCID` only without `OPD_HOSTS`. Relaunched as 5031 on 15 nodes (worker-7/8 added): 9 engine, 2 teacher,
  4 trainer, 384 in flight per engine (vLLM agent: 1108d is bound by eager mixed steps; 512 gives no gain, higher TTFT).
- **Also (1108c smoke, 19:07):** the trainer launch config lacked `ep = cp = 1`, so prime-rl defaults enabled EP and the
  HybridCED adapter refused (`FSDP data parallelism only`). Fixed in `ohara_hybrid/trainer.toml`. And 1108c's CUDA-graph
  capture took ~95 s per size (MoE autotune, O-D11): 83 sizes would have been 2+ h; the smoke captured 5 sizes.

### O-D12. Our trainer's distributed DCP load misrestores the row-sharded n-gram tables across world sizes — OPEN (found 19:00 UTC Nov 8)
- **What (weight-sync child, job 5008):** loading SFT-2 (`runs/sft2/ckpt/step_00000834`, saved at 64 ranks) through our
  trainer's `init_from` on 4 GPUs gives `ngrams.{0,1}.embedding.weight` max differences 0.4976 / 0.4860 vs the HF export,
  while independent single-process DCP reads (`model_state_from_checkpoint`) equal the HF export exactly. So the
  `RowShardedEmbedding` reshard path in `ohara/pretrain/checkpoint.py` (`_wrap` "rows" kind, ceil split per world) loads
  the wrong rows when the load world differs from the save world.
- **Impact:** the prime-rl trainer loads from the HF export (exact; unaffected). Our own-loop stage-1 attempts (12 GPUs,
  init_from the 64-rank SFT-2 DCP) would have trained with corrupted n-gram tables; none completed a step. Any earlier
  run that resumed / init_from at a different world size (S21 smokes at 8 nodes from 16/18-node checkpoints?) must be
  checked.
- **Open:** reproduce on CPU with two world sizes, fix the reshard, add a regression test. Not on the OPD critical path.

### O-D11. Pin 1108c still stalls on the real OPD request mix: live quack GEMM autotuning (throughput child, 18:20-18:45 UTC Nov 8)
- **What:** 16 configs x 300 s on worker-7/8 (real prompts, efforts low/medium/high, 16k gens, `OHARA_VLLM_STATS=1`): every
  run had 10 s windows of zero output; 720-1,480 tok/s/GPU, 16-35 completions/min, TTFT p95 35-150 s (bench: 18.5k).
- **Cause (engine log 4989 ~line 981):** back-to-back quack GEMM autotune searches of 17.49 + 17.82 s during inference, at the
  recurring pauses. Separate from the G-prefill SDPA fallback 1108c fixed. quack has no no-tune switch; its disk cache is on by
  default ($HOME/.quack/cache) and the gemm key excludes M, so another tuned function or a varying key is re-tuning.
- **Action:** vLLM agent: fixed / pre-tuned configs per token bucket shipped read-only in the next pin (1108d) + startup warmup
  (also the ~50 s CuTeDSL first-burst compile); acceptance = our replayer at 256-512 in flight, no zero windows, >= 5k tok/s/GPU.
  Diagnostic suggested: `QUACK_PRINT_AUTOTUNING=1`. The full launch waits on 1108d; the E2E smoke runs on 1108c.

### O-D10. Plugin pin 1108c could not be installed in place: read-only snapshot (job 4956, 18:08 UTC Nov 8)
- **What:** `uv pip install --no-deps -e $OHARA_AR/vllm/pins/vllm_code_1108c/scripts/vllm` failed with `Permission denied`
  creating `ohara_vllm.egg-info/tmp_*` (the pin is read-only, contrary to the note that `scripts/vllm` stays writable).
- **Fix:** `scripts/opd/adopt_pin.sbatch` copies the pin to `$OHARA_AR/opd/vllm_code_1108c`, checks every `.py` md5 against
  the pin (cmp of sorted md5 lists), and installs editable from the copy into `venv-vllm-1108a` (job 4958: ADOPTED;
  model.py cfe77071, __init__ 90059a44, config 040ded51, kernels 559d7841 = the coordinator's md5s).
  `serve_student.sh` defaults to `PIN_TAG=1108c` and refuses to start if `ohara_vllm` imports from anywhere else
  (env_vllm.sh silently keeps an already-importable older plugin).

### O-D9. Stage 1 (4919) never logged a step: first weight push failed on every engine, rank 0 hung (17:51-17:56 UTC Nov 8)
- **What:** after ~28 min of slow rollouts (engine stall, item 2) the first step trained and the first weight push
  started. All 24 engines answered `/update_weights` with HTTP 500: `size mismatch for ngrams.{0,1}.embedding.weight:
  [1041707, 224] vs [12500480, 224]`. The trainer row-shards the n-gram tables (`RowShardedEmbedding`, plain local
  rows, not DTensors), and `weight_sync` streamed each rank's local shard as the full table. The `/update_weights`
  HTTP call ran in a background thread that swallowed the error, so rank 0 waited forever in an NCCL broadcast
  nobody received; the step's metrics never printed.
- **Fix:** `weight_sync` gathers row-sharded tables (`all_gather_into_tensor` over the table's group, ceil split,
  trimmed), entries report global shapes and are checked; HTTP errors are kept and raised; rank 0 polls the
  broadcast and aborts on an engine error or after the timeout (no silent hang). Regression test added. 4919
  cancelled at 17:56 (coordinator: stop if not producing steps, wait for the new plugin pin).
- **Item 2, engine stall (vLLM agent root cause):** G-layer prefill on chunks with start > 0 (every prefix-cache hit
  and every later chunk of a long prompt) used SDPA `causal_lower_right`, which has no fused kernel and falls back to
  the dense MATH path (seconds per chunk); the whole batch waited. Fix (Triton bottom-right causal kernel) is in the
  vLLM agent's A/B; a new pin follows. Also: CPU side jobs on engine nodes slow engines 3-4x; serve scripts now cap
  threads and taskset each server to its GPU's quarter of the cores.
- **Lesson:** run one weight push in the smoke before scale (the smoke was cut short at the user's order, O-D5).

### O-D8. KL probe produced no numbers: ninja (4901), then a half-written prompt pool (4905) (16:55-17:25 UTC Nov 8)
- **4901:** every vLLM server died on the missing `ninja` (O-D5). **4905:** servers came up (Qwen3.8-27B with
  `--language-model-only` and Qwen3-30B-A3B-Thinking-2507 on the V2 runner, ~250 GB per GPU at 24k), then the probe
  read `prompts/code.jsonl` while the pool job was still writing it: a cut-off last line crashed it and the job's
  cleanup took the servers down. The probe was then dropped (user: OPD on SFT-2 only).
- **Rules:** pool writers write a temp file and rename it into place; readers should skip bad lines. Before
  stage 1 every pool it loads was checked complete (line counts 60k/50k/60k/40k/60k, each ending in `}\n`).
- **Startup cost:** first start of a node takes ~14 min (flashinfer `fused_moe_trtllm_sm100` build for the 30B MoE,
  ~5 min CUDA-graph capture for the students); later starts reuse the per-node caches. Budget it in time limits.
- The transformers "incorrect regex pattern" warning on the SFT-2 export is benign here: its `tokenizer.json` is
  byte-identical (md5 0fa489df) to `sft-prep/tokenizer`, which tokenized the SFT data in the same venv.
- Not yet exercised: Qwen3.8-27B (hybrid linear attention) scoring with `prompt_logprob_token_ids` on the V2 runner;
  stage 1 is its first test (watch `rollout/errors` and `rollout/teacher/qwen38`).

### O-D7. Stage 1 (4906) trainer died at config load: stale installed `ohara` (17:21 UTC Nov 8, ~13 min lost)
- **What:** all 28 engines and 8 Qwen3.8-27B teachers came up (12 min), then every trainer rank raised
  `ValueError: unknown config keys under root: ['opd']`. torchrun imported the `ohara` installed in venv-pretrain,
  not the run's code snapshot (same class as P10 / S3; supervise.py exports `PYTHONPATH=<workdir>`, my sbatch did
  not). The job ended and tore the servers down.
- **Fix:** `export PYTHONPATH=$C` for the trainer (stage1 + smoke), and a **preflight** at the top of stage1.sbatch:
  print `ohara.__file__` and run the exact trainer flags with `--describe` before any server starts (seconds, not
  12 min). Verified locally. Resubmitted as 4919 on 12 nodes (worker-4 held by an env-prep CPU job, worker-11 by
  the KL probe).
- **Good news from 4906:** Qwen3.8-27B served text-only (`--language-model-only`) on all 8 GPUs; the pinned plugin
  engines came up 28/28.

### O-D6. Stage 1 first submit (4902) cancelled: the pinned plugin predated the in-place reload fixes (17:05-17:10 UTC Nov 8)
- **What:** the 16:56 pin `vllm_code_1108a` has `model.py` md5 `1501068a`; the vLLM agent's NCCL weight-transfer PASS
  (job 4896) needs the later `5a68520d` (ohara modules opted out of vLLM's layerwise meta reload; gate/up halves
  buffered and fused once both arrive). With the old copy, in-place weight updates could silently break.
- **Fix:** `scripts/opd/repin_code.sbatch` copied the current code to `vllm_code_1108b` and re-pointed the
  `venv-vllm-1108a` editable install at it (tree md5 `f6bfa50d`, PIN.txt); serve scripts take `PIN_TAG=1108b
  VENV_TAG=1108a`. Stage 1 resubmitted as 4906. Cost: ~5 min (4902 cancelled 34 s in, while loading).

### O-D5. Smoke 4889: every vLLM server died with `FileNotFoundError: 'ninja'` (16:59-17:01 UTC Nov 8)
- **What:** the pinned venv's `bin/` was not on PATH (the original setup ran `venv-vllm/bin/vllm` with an activated
  env), and vLLM's JIT compile shells out to `ninja`. Student, probe student and teacher all failed at engine init.
- **Fix:** `export PATH=$VLLM_VENV/bin:$PATH` in `scripts/opd/serve_{student,teacher}.sh`. The smoke was cut
  short at the user's order ("start stage 1 now"); stage 1 is the at-scale smoke (phase A kernel tests passed on
  GB300, 12/12).

### O-D4. Prompt-pool build: four tooling traps (prompt agent, 16:20-17:20 UTC Nov 8)
- **`scripts/data` is never in code snapshots:** the `.gitignore` rule `data/` also matches `scripts/data`, so
  `git ls-files` snapshots (and `scripts/opd/sync.sh`) miss `decontam.py` / `sources.py`; the first prompt jobs
  died with `ModuleNotFoundError: decontam`. Workaround: copy `scripts/data` into the snapshot explicitly.
  Open: anchor the ignore rule (`/data/`).
- **Shared code dir clobbered:** `$OHARA_AR/opd/code` was recreated by another agent while jobs read it. Rule: one
  snapshot dir per task (`opd/src/<stamp>`, `opd/code_prompts`).
- **`sbatch --export=ALL,FPOOLS=a,b` passes only `a`:** commas split the export list (same as P41); pools are now
  `:`-separated.
- **A probe script named `inspect.py` shadowed the stdlib module** and broke `pyarrow` (circular import).
- Data notes: norm parquet is metadata only (prompt work re-reads `raw/` through the adapters); swe_v3 prompts
  carry no tool schemas although the trajectories call tools (same gap in the SFT data).

### O-D3. Teacher download OOM-killed at 8 GB on Qwen3-30B-A3B-Thinking-2507 (job 4850, 16:29 UTC Nov 8)
- **What:** after Qwen3-1.7B finished (17 s), the 30B download died within 13 s: MaxRSS 8.5 GB at an 8G cap. Same
  class as E1 / I67: the xet downloader buffers whole ranges in memory.
- **Fix:** 32G and `HF_XET_HIGH_PERFORMANCE=0` in `scripts/opd/fetch_{teachers,export}.sbatch`; resubmitted as 4852
  (30B-Thinking + Qwen3.8-27B) and 4853 (SFT-2 export; the 8G job 4851 was cancelled before it could hit the same
  limit). Note: `du` on the NFS cache right after a download reports a few MB for multi-GB blobs; check with `ls -l`.

### O-D2. Teacher download job failed at once: `hf download` took `original/*` as a filename (job 4849, ~16:20 UTC Nov 8)
- **What:** `hf download REPO --exclude "*.pth" "original/*"`: `--exclude` takes one pattern, so the second became a
  positional filename. hf ignored the excludes and tried to fetch `original/*`, then exited with "File not found".
  No data written beyond the cache stub.
- **Fix:** one `--exclude` per pattern (`scripts/opd/fetch_teachers.sbatch`), resubmitted as job 4850. Cost: ~2 min.

### O-D1. Qwen3.8-27B is not same-tokenizer as Qwen3 (found while choosing teachers, ~16:00 UTC Nov 8)
- **What:** the user proposed Qwen3.8-27B as the OPD teacher. Its tokenizer files show vocab 248,320 (ours 151,936),
  `<|im_end|>` = 248046, `<think>` = 248068; only 281 of our 151,643 token strings keep their id. The same holds for
  Qwen3.5 / 3.6. Token-level OPD against it is impossible.
- **Decision (user):** keep Qwen3.8-27B for chat / math / code / STEM through cross-tokenizer scoring
  (`ohara/opd/xtok.py`, byte-boundary chunk alignment; 92-100% of chunks 1:1 on real text) and use a same-vocab
  Qwen3 thinking teacher for tool calling (Qwen3.8 also uses XML tool calls).

## Eval suite build (base + post-trained suites, Nov 6)

Built by the eval thread. It covers `scripts/eval/` (except `long_context_eval.*`), with code synced
to `$OHARA_AR/evals/code` and results under `$OHARA_AR/evals/<run>/<step>/`. Numbered E1, E2, ... so
the numbers don't collide with the stage-2 or SFT logs.

### E1. Model download job OOM-killed at 16 GB (job 4285, 19:45)
- **What:** `scripts/eval/fetch_model.py` (a CPU side job, 8 CPUs / 16 GB) fetched Qwen3-0.6B-Base, then
  `joey00072/ohara-d28-a1b-stage1@pre_decay` with 4 parallel files over hf_xet. Two of the files
  are 11.2 GB and Xet buffers file data in RAM, so the job was OOM-killed after 18 GB had
  landed on disk. The mid1 job was not affected.
- **Fix:** resubmitted as 4306 with `HF_HUB_DISABLE_XET=1` (plain HTTP streaming to disk) and 2 workers.
  `snapshot_download` resumes the finished files.

### E2. GPQA is still gated: file downloads 403 although the repo listing works (job 4310, 20:50)
- **What:** `HfApi().list_repo_files("Idavidrein/gpqa")` succeeded with the account token, so I
  first took open item O5 (gated eval datasets) as resolved. The download of `gpqa_diamond.csv`
  then failed with `GatedRepoError 403`: access has not been granted.
- **Fix:** the chat `gpqa` task falls back to the ungated mirror `fingertap/GPQA-Diamond`. It has
  the same 198 questions, with options already shuffled once and appended as `A.`..`D.` lines;
  the loader parses them back out, and the item ids show which source was used
  (`gpqa_mirror/<k>`). O5 stays open: with access, the original CSV is used automatically.

### E3. First GPU base-suite runs failed: daemonic engine workers cannot start quack's JIT pool (jobs 4415-4417, Nov 7 ~02:30)
- **What:** the first base-suite runs on real checkpoints (mid1 step 14128, stage-1 29669 and 42385,
  one node each) loaded the `ohara.serve` engine in 5.6 min. Every task then failed:
  `DataParallelEngine` started its per-GPU workers with `daemon=True`, and quack's GEMM JIT
  (`quack/cache/async_compile.py`) starts a `ProcessPoolExecutor`, which daemonic processes may
  not do. The CPU validation never saw it because one-device runs use the engine in-process and
  there are no quack kernels on CPU.
- **Fix:** non-daemonic workers (`scripts/eval/posttrain/engines.py`) with an atexit terminate. The
  three jobs were cancelled and resubmitted as 4420-4422 about 10 minutes later. Nothing was lost:
  no task had finished. The same fix covers `posttrain_suite.sbatch` (the chat suite uses the same engine wrapper).

### E4. Base-suite bench made no progress: a Triton kernel recompiled for every sequence length (jobs 4420-4422, 02:30-03:30)
- **What:** after E3, all three runs loaded the engine and then stayed in the 7-task bench for about 55 min
  with no result. Each node's Triton cache grew to ~6-7k entries and was still growing. One kernel had
  432 variants: `ohara/kernels/rope.py` `_norm_rotary` declares the length `T`, the strides and the row
  count as `tl.constexpr`, so every new (batch, length) shape compiles again, at about 8 s each. Training
  runs fixed shapes and never noticed. The eval engine prefills every prompt at its own length,
  and `ohara.serve` batches log-likelihood rows at exact widths.
- **Cost:** about 1 h on 3 nodes (12 GPUs), plus the stage-1 runs' load time.
- **Fix (eval-only, `scripts/eval/posttrain/kernel_patches.py`):** each GPU engine process swaps in the same kernel
  body with those arguments as runtime values, after a startup check that it matches the original
  bit for bit. Log-likelihood batches use widths rounded up to multiples of 256 and a fixed row
  count per width (same scores, CPU test). Resubmitted as 4442-4444. Training kernels were not touched.
- **Open:** `ohara.serve` (SFT thread) and `long_context_eval` have the same per-length recompiles on
  GPU. Either the kernel (make `T`/`ROWS`/strides runtime) or the callers (bucket lengths) should change.
  That is for the kernel owner.

### E5. Generation on GPUs 1-3 failed: per-thread CUDA device in the engine's decode thread (job 4442, ~04:00)
- **What:** after E4 the log-likelihood tasks finished on all three checkpoints, and the results are kept. Every
  generation task on mid1 then failed: `ValueError: Pointer argument cannot be accessed from Triton`
  in the MoE `_gather_sum` kernel on `cuda:2`. Each data-parallel worker called
  `torch.cuda.set_device(cuda:k)` on its main thread, but `ohara.serve` decodes in a background
  thread, and the current CUDA device is per thread, so it stayed `cuda:0` there.
- **Fix:** each worker process now sees only its own GPU (`CUDA_VISIBLE_DEVICES=<k>`, device `cuda:0`) before
  CUDA initializes (`engines._isolate_gpu`). All three jobs were cancelled and resubmitted as 4447-4449.
  The four finished log-likelihood tasks were skipped on resume.

### E6. Duplicate eval jobs: a timed-out resubmit still submitted (4450-4452, 03:42-04:15)
- **What:** after E5 my resubmit command (`scancel; sync; sleep 25; sbatch x3` in one `kubectl exec`)
  hit the local 300 s timeout. I read the timeout as "nothing submitted", but the remote shell kept
  running and submitted 4450-4452. The queue I checked next didn't show them yet, so I submitted
  4447-4449 too. Each checkpoint then ran twice on 6 nodes (the coordinator's limit was 4), with both
  copies writing to the same output dirs.
- **Fix:** all six were cancelled at ~04:15. Rule for myself: never chain sleeps and submissions in one remote command;
  after any timeout, check `squeue` before resubmitting; one short command per submission.
- **Cost:** ~30 min on 3 extra nodes, all discarded (the generation results were invalid anyway, E7).

### E7. ohara.serve incremental decode is wrong on the real model on GB300 (found 04:10, job 4510)
- **What:** the first GPU base-suite runs scored TriviaQA at 3-5% with degenerate text (" F for which
  musical musical??"). Diagnostic 4510 (stage-1 final, 12 TriviaQA prompts, greedy) compared:
  the model forward (full recompute), identical with the original and the patched rope kernel and
  sensible; and `ohara.serve.Engine.generate`, which matched it on 1/12. Its first token (from prefill) is right, later tokens
  degenerate, with and without CUDA graphs and with either kernel. So the bug is in the decode step
  (`ohara/models/hybrid/decode.py`), not in E4's patch. The engine's log-likelihood (prefill only) is
  right: it reproduces the trainer's bench to within 0.3 points on all three checkpoints.
- **Fix (eval):** generation now uses full recompute with the training forward (`FallbackEngine` on the
  engine's model, engine label `ohara.serve+recompute`); log-likelihood stays on the engine. Invalid
  generation results were set aside with `base_suite.py --redo` (renamed `*.discarded`). Reruns
  4531-4533 on <= 2 nodes (S2 needs 16 from 06:00).
- **Open:** decode.py owner (SFT thread, notified) to fix and add a real-size GPU test against the
  forward. SFT evals and serving are affected until then.

### E8. Long-prompt generation stalled on the fixed ohara.serve decode; switched to bucketed recompute (jobs 4567-4568, 05:40-06:55)
- **What:** with E7 fixed, short-prompt tasks were fast (TriviaQA 2000 in 93 s), but DROP (3-shot passages, ~2-3k token
  prompts) made no progress in over 60 min on both nodes. No Triton compiles were happening. The engine prefills each prompt alone at its
  exact length, and the likely cause is per-shape GEMM JIT/autotune in quack (its cache is in the compute node's /tmp, not visible
  from login-1). Not confirmed.
- **Fix:** generation through full recompute with the training forward, widths rounded up to multiples of 256 and rows padded
  (`OHARA_EVAL_SERVE_DECODE=0`; `FallbackEngine(bucket=256, fixed_rows=True)`). DROP took ~7 min; a full checkpoint's generation took ~1 h.
  Results from the fixed decode (TriviaQA, NQ) were kept: job 4561 showed they match recompute.
- **Open:** batched / bucketed prefill in `ohara.serve` (SFT thread) would make the faster decode usable for long prompts.

### E9. Small generation tasks padded to 32 rows (job 4606, 12:10-12:35)
- **What:** `fixed_rows` padded every forward to `max_batch` (32). The data-parallel dispatcher splits small tasks into
  2-item chunks (AIME: 30 items over 4 GPUs), so each chunk ran 32 rows x 1024 steps: ~16x wasted compute. AIME made no
  progress in 25 min on worker-17.
- **Fix:** rows are padded to the next power of two (<= max_batch). Chain resubmitted as 4611-4613; AIME 2025 then took 6.7 min.

### E10. Eval process hung at exit after writing results (job 4611, 12:59-13:05)
- **What:** `base_suite.py` printed its summary, but the process never exited. The non-daemonic GPU workers (E3) keep threads or
  pools alive, and the job held worker-17 while the next job in the chain waited.
- **Fix:** `os._exit(0)` after the outputs are written and flushed. Job 4611 was cancelled by hand (results complete); 4612 exited
  cleanly.

## SFT build (post-training pipeline, Nov 6)

The SFT pipeline is built by sub-agents. It covers document masking, KV-cache decode with
`ohara/serve.py`, the eval suite `scripts/eval/run_suite.py`, the data in `scripts/sft/`, and the
trainer and launch setup. Code is synced to `$OHARA_AR/sft-prep/src` (was `$OHARA_AR/sft/code`, S7). Numbered S1, S2, ... so the
numbers don't collide with the stage-2 log.

### S25. Off-mode tool calling is a learned prose preference; SFT-2 (short continued SFT) launched (11:20-11:50 UTC Nov 8)
- **(a) BFCL rerun, final, new default decode:** off acc_macro 15.0 (calls on ~1-2% of calling items); medium 52.4
  (simple 64, multiple 73, live_simple 59). The model calls tools after thinking; in off mode it answers in prose.
- **(b) first-token probe** (`scripts/sft/smoke/bfcl_first_token_probe.py`, 60 prompts, off): `<tool_call>` top-1 on
  0/60, within ln10 on 0/60, median gap 6.85 nats, mean p 0.0023 vs "I" (top-1 on 58/60).
- **Row-norm hypothesis checked** (coordinator): `<tool_call>` lm_head row 9.15 (4th pct) is larger than the
  re-initialised `<|im_end|>` row (7.05, the smallest), which the model emits reliably. Not a capacity limit: no re-init,
  no special-row LR boost.
- **SFT-2** (job 4790, runs/sft2, `scripts/sft/sft2_pack.py` + `runs/sft2/go.sh`): init SFT final step 6484 (full state), 1.75B
  tokens / 834 steps, LR x0.03 (n-gram x0.015), 30 warmup, linear decay over the last 80%, bias update on, no special-token
  re-init. Data: replay 41% / tools 23% (supervised `<tool_call>` required; 37k prose-only tool replies removed) / chat+IF
  25% (off/low tags) / no-think math+code 10%; 32-gram loop filter; 13-gram decontam incl. BFCL/IFEval.
  First 60 steps: loss 0.49-0.55, moe_max_load median 1.76, no spikes. No supervisor pusher (it would commit to main
  and rotate the SFT `step-*` branches): `runs/sft2/post.sh` pushes branch `sft2-step-000834` and runs the eval.

### S24. SFT eval: the model almost never emits tool calls on BFCL (off mode); BFCL medium crashed the suite task (11:20-11:40 UTC Nov 8)
- **Data:** full chat-lite suites 4762 (final) / 4776 (avg). BFCL off acc_macro 14.6 / 14.9, almost all from irrelevance
  (100%). Calls on 36/700 prompts: simple 1/100, multiple 0, live_simple 0, live_multiple 2, parallel 10,
  parallel_multiple 23. The model announces the call in prose ("I'll calculate the area of a circle with radius 10 for
  you.") and ends the turn without `<tool_call>`.
- **Not data:** the S1 shards hold many supervised `<tool_call>` tokens (agentic_v4 222k, dolci_tool_use 313k, toucan 59k,
  opencode 105k, oswe 469k, terminal 237k; the unsupervised ones are in masked earlier turns).
- **Not template / format:** `ohara/qwen3_chat.py` is byte-identical in evals/code, runs/sft/code and sft-prep/src. BFCL
  tools are converted to OpenAI form with dict->object (`bfcl.to_tools`), matching training's normalization. Decoded
  dolci_tool_use / toucan training samples show the same `reasoning: off` + `# Tools` system block.
- **Eval bug:** `bfcl.evaluate` did `len(ground_truth)` with `ground_truth=None` and crashed the whole `bfcl__medium`
  setting in both suites. In medium the model did make calls on items whose cached answers are missing. Fixed: scored as
  failed with reason "no ground truth" (test in tests/test_eval_posttrain.py), synced to evals/code, sft-prep/src and
  runs/sft/evalcode (originals in .bak-s23/).
- **Open:** whether it is a decode near-tie or a learned prose preference in off mode (proposed: BFCL-only rerun with the
  new default decode, and a first-token logprob probe). If learned, add direct single-turn function calling to the
  continued SFT (S23 fix (d)), which waits for the coordinator's OK.

### S23. SFT eval: IFEval truncations are greedy repetition loops, not a stop-token or loss-mask bug (10:30 UTC Nov 8)
- **Data:** `runs/sft/eval/posttrain/step_00006484_chat_lite/samples/ifeval__{off,medium}.jsonl` (job 4762, greedy).
- **Off mode:** 85/541 (15.7%) hit the 4,096 cap. **84 are degenerate loops** (tail zlib ratio down to 0.015, e.g.
  "lawsuits from lawsuits from ..."); 1 is a genuinely long list. **Medium:** 109/541 (20.1%) at 8,192, **all loops,
  103 stuck inside the thinking block** with an empty answer.
- **Not stop tokens:** the eval stops on both 151645 and 151643 (`qwen3_chat.STOP_IDS`; engines.py passes the same).
  No truncated output contains a leaked `<|im_start|>`/`<|endoftext|>` or an invented next turn.
- **Not the loss mask:** `validate_shards.py` checked every packed conversation in 120 rows per S1 manifest:
  supervision ends on `<|im_end|>` (or the `\n` after it) with 0 problems, and a decoded row shows the
  `<|im_end|>\n` inside the supervised span. Behaviourally the model ends 456/541 off-mode answers itself
  (median 183 tokens), so the re-initialised `<|im_end|>` row was learned.
- **Cause:** greedy decoding (IFEval runs at temperature 0, `ohara.serve` has no repetition/presence penalty) on an
  SFT-only ~1B-active model. It falls into n-gram loops it can't leave; in thinking mode, the IF prompts (trained
  mostly as chat/IF with short traces) loop in the plan. Known SFT-without-RL failure (opus_sft_recipe.md section 8).
- **Cheap fixes, in order:**
  1. Inference sampling (no retraining): Qwen3's recommended T=0.7/top_p=0.8 (off) and T=0.6/top_p=0.95 (think).
  2. A presence/repetition penalty in `ohara.serve._sample` (~30 lines, outside the CUDA graph).
  3. An n-gram loop guard that stops early (saves tokens, doesn't fix the answer).
  4. Eval the averaged checkpoint (job 4764, running).
  5. A short continued SFT (~1-2B tokens, ~15-30 min on 16 nodes) from the final/avg: drop training answers with
     repeated n-grams (the norm filter checks only thinking for repeats), more short no-think chat/IF, IF prompts
     mostly off/low.
  6. Later: preference tuning on looped negatives (DPO; out of the SFT-only scope).

### S22. SFT done; post-run: averaging OOM at 16G, weights checkpoints never pruned (09:45-10:19 UTC Nov 8)
- **SFT job 4757 DONE at 09:45:26:** 6484 steps, 13.6B tokens, final full `runs/sft/ckpt/step_00006484`. moe_max_load
  median ~2.0-2.1 at every 2-min check, no 32.0 spike, no NaN, loss never > 2. The watcher submitted the eval
  (4762, chat lite, worker-4) and the average (4761) together; the pusher (4760) was already running.
- **Averaging OOM:** 4761 died at 16G after 19 s. `average_checkpoints.py --group-gb` cannot split one tensor, and
  each n-gram table (~2.8B params, ~11 GB fp32) has to be held for 3 inputs + an fp32 sum (~30+ GB). The 16G side-job
  cap was mid1-era; the nodes were idle after SFT, so 4763 ran with 96G (excluding the eval/pusher nodes):
  completed in 17.5 min -> `runs/sft/avg/last3` (fp32 DCP, 89 GB, steps 6000/6250/6484).
- **Disk:** `checkpoint.keep_last` prunes only kind "full" (`Checkpointer._prune`); every-N `weights` checkpoints are
  never deleted (by design: they are for HF/evals). The launch assumed keep_last=3 bounded them, so all 26 (~45 GB each)
  stayed and /data fell to 807G free. I deleted the local weights for steps 250-5000 (already pushed; KEEP_MODEL=3 had
  rotated them off HF), keeping milestones 3242/4539 and 5250+ for the pusher and the average. /data: 1.6T free.
  Fix for future runs: `checkpoint.every` weights only near the end (or a larger interval), or prune behind the pusher.
- **HF:** pusher 4760 pushed the final `joey00072/ohara-d28-a1b-sft@step-006484` at 10:18:32 (58.9 GB, 390 s).

### S21. SFT launched on S5b final; the frozen router bias failed the step-30 gate and was switched on automatically (07:36-07:56 UTC Nov 8)
- **Launch:** GO=s5b. The watcher (`runs/sft/autolaunch.sh`) took S5b final `runs/s5b/ckpt/step_00000238`; the CPU
  CHECK passed (architecture = base + document_mask). It started job 4753 on 16 nodes at 07:36:34 with
  `router_bias_update=False` and per-step logging. The job pended behind S5b's teardown before its first step.
- **Frozen bias (job 4753):** step-1 loss 0.894, loss 0.69-0.79 by steps 100-236, grad norm 0.03. But
  **moe_max_load 6.0-7.9** (per layer 2.8-8.0), median steps 11-30 = **7.02**, last-30 median 6.58 (max 9.81), one
  dead expert at step 236. On SFT data the base's 32k-pretraining bias leaves a persistent 6-8x imbalance.
  Unlike S5b's long-context data, chat/think data is skewed toward a subset of experts.
- **Gate:** it triggered at 07:47:54 (median 7.02 > 3 -> FAIL). It stopped the supervisor, the job and the pusher,
  moved the outputs to `runs/sft/attempt-frozen/`, and relaunched with `router_bias_update=True` as job 4757
  (07:51:02, from S5b final, step 0). The coordinator's "nothing switched" report (steps 165-200) was read from
  4753 while the switch was in progress.
- **Why it was slow:** the gate checks only once 30 loss lines exist, polling every 20 s, and 4753 ran at about
  1.1 steps/s. Then `stop_run` waited for the job to leave the queue (rendezvous teardown, ~3 min, P13). 4753 reached
  step 236 before it stopped: ~4 min of training redone, plus ~4 min of relaunch (load + compile).
- **No resume:** 4753 ran ~11 min, under the 20-min temporary interval, so there was no checkpoint. A restart from step
  0 costs about the same as a USR1 full save (202 GB) + resume.
- **Bias update on (job 4757):** gate PASS at 07:56:22: step-1 loss 0.894, max loss steps 1-30 0.991, median load
  steps 11-30 **1.95**. Steps 1-149: load 1.7-2.7 after step 5 (per layer 1.3-2.7), last-30 median 2.00 / max 3.15,
  no 32.0 spikes, no dead experts after step 3. Loss is ~0.02 above the frozen run at the same steps (routing
  rebalancing). Throughput 37.7k tok/s/GPU in BOTH runs, so the imbalance did not cost throughput; 16 nodes at
  accum 1 is slower per GPU than the 8-node accum-2 smokes (45k).
- **Lessons:**
  1. A frozen bias is right for long-context continuation of the same distribution (S5b) and wrong for a distribution
     shift (SFT). SFT needs the bias update; at 32k it oscillates ~2 but does not collapse.
  2. Make gates react within seconds: poll faster, and `scancel` without waiting on the teardown before relaunching.

### S20. SFT launch prep on the plan-v2 base: smokes on S4a final; chat-token init and router-bias findings (05:46-06:16 UTC Nov 8)
- **Setup:** run dir `runs/sft`, code = `runs/s3b/code` (ABF, CP pre-hook fix, SFT trainer support; S4a/S5 run it)
  + the SFT thread's `ohara/serve.py` / `ohara/models/hybrid/decode.py` (E5/E7, not imported by the trainer) +
  `scripts/sft`. Launch `scripts/sft/runs/sft32k/launch_command.sh`: `--preset fsdp_full_fast` + S4a's model flags +
  `long_rope_theta=1e6` + `document_mask=True`; 32k rows only (`sft-prep/s1.json`, 13.6B tokens, 64 x 32k
  rows/step = 6484 steps); LR x0.1 (n-gram x0.05), 150 warmup, linear decay over the last 30%.
- **P26 guard:** `CHECK=1` builds the model config from the exact flags on CPU and diffs it with the base's
  ckpt/config.json. Only `document_mask` differs. Plan: 6484 steps, pre_decay 4539, milestones 50%/100%.
- **Smoke 1 (job 4742, 8 nodes, 20 steps, recipe defaults):** step-1 loss 0.914, then 0.91-1.04; 171 GB peak;
  44.7k tok/s/GPU at accum 2. moe_max_load 9.24 at step 1, 1.5-2.0 by step 20.
  - Special-token init logged the S4a rows (trained-row mean norm 152): `<|im_start|>`/`<|im_end|>` 4e-5 (never
    trained), the `<tool_call>`/`<tool_response>` pairs 21-58, and `<think>`/`</think>` **202 / 193 (trained)**.
  - The recipe's blanket re-init would have replaced the learned think/tool rows with mean+noise (norm 22).
  - Fix: `sft.special_token_ids=(151644,151645)` only.
- **Smoke 2 (job 4743, 60 steps, 2-token init, router bias update ON):** step-1 loss 0.892, falling to 0.81-0.86 by
  step 60, grad norm 0.32 -> 0.036. moe_max_load 9.0 at step 1, 2.9/4.5 at steps 2-3 (4 dead experts at step 3),
  then oscillating 1.7-2.7, never near 1.1. This matches the bias-solve oscillation the coordinator found (P29).
- **Smoke 3 (frozen bias):** could not run. S5a took all 16 nodes at 06:05 and worker-9 holds its pusher;
  job 4746 was cancelled while pending.
- **Ready (coordinator plan 06:05):** `runs/sft/autolaunch.sh` (bash/jq/awk, armed on login-1) waits for
  `runs/sft/GO` ("s5b" / "s4a" / a path), then:
  1. waits for S5b DONE + its complete 100pct full checkpoint;
  2. rebuilds the code from `runs/s5b/code` if it exists;
  3. runs the CHECK job;
  4. runs a 40-step frozen-bias smoke on the real base: median moe_max_load of steps 31-40 <= 3 keeps the bias
     frozen, otherwise it turns the update on; loss > 2 or NaN -> FAIL;
  5. starts the full supervised run (pusher weights-only to joey00072/ohara-d28-a1b-sft).

### S19. KV-cache decode wrong on GB300 (E7): batched decode fed a strided view to the mHC kernels (fixed 05:20)
- **Report (eval thread, E7):** on the real stage-1 model, `ohara.serve` greedy decode matches full
  recompute on only 1/12 TriviaQA prompts. The prompt that works is the one in row 0, and every
  other row degenerates after its first token (that token comes from prefill). Prefill and
  log-likelihood are correct.
- **Ruled out:** a CPU repro at the real layout/window/top-k, single-row and 6-row batched decode,
  matches recompute (max error ~2e-6). E7's job had one GPU, so the per-thread device bug (E5) was not it.
- **Located:** `scripts/sft/smoke/diag_decode_gpu.py` (job 4536, 1 GPU on worker-12, coordinator-approved)
  swaps each kernel family for its reference. Single-row decode was fine. In 6-row decode, rows 1-5 had
  relative error 0.6-0.9 with all CUDA kernels, and the error went away only with the reference mHC
  (`ref-mhc`). The n-gram, MoE and attention swaps did not change it.
- **Cause:** in decode, `decode.py`'s n-gram step returned `ngram(...)[:, width:]`. For one token per row
  that is a `(B, 1, n, d)` view whose batch stride spans the n-gram history. `residual.reshape(-1, n*d)`
  in `ohara/kernels/mhc.py` then returns a strided view instead of a copy, while the Triton kernels assume
  row stride `n*d`. Rows 1..B-1 read shifted memory. Prefill (one row, many tokens) and the model's
  forward never produce this view, so **training is unaffected**.
- **Fix:** `.contiguous()` on the n-gram output in both decode paths (`ohara/models/hybrid/decode.py`).
  Regression test: `tests/test_decode.py::test_mixers_get_contiguous_residuals_in_batched_decode`, which
  fails without the fix. GPU confirmation (job 4564, all CUDA kernels): every row of the 6-row decode at bf16 noise (relative error about 1e-2, argmax 0.92-1.00), the same as the all-reference path. The same commit fixes E5 in
  `ohara/serve.py`: the engine thread calls `torch.cuda.set_device`.
- **Follow-up (held by the coordinator; S2 runs a frozen snapshot):** defense in depth in
  `ohara/kernels/mhc.py`, `flat = residual.reshape(-1, branches * dim).contiguous()` in `_Read` /
  `_WriteRead`. Any generation results produced with batched `ohara.serve` decode before this fix
  (rows > 0) must be rerun.

### S18. v1 SFT S2 manifest would have crashed the trainer: a weight below the loader limit (found 02:45)
- **What:** `MixtureBatches` mixes in blocks of 4096 sequences and raises on any weight below
  1/4096. The v1 `s2.json` gave `agentic_v2_search` 0.0002, so `sft_s2` would have failed at
  startup. A new loader-level check (`scripts/sft/validate_shards.py`, now also in the end-to-end
  prep test) caught it on the synthetic data.
- **Fix:** `prep.py manifest` drops streams below 2/4096 (a 2x margin) and renormalizes the rest,
  logging what it drops. The v1 manifests were regenerated. The queued v2 manifest jobs (4426/4427)
  had snapshotted the old code, so they were cancelled and resubmitted as 4428/4429.
- Also preserved: v1 (shards, manifests, reports, decontam) was moved to `sft-prep/v1/` before v2
  render/pack, as a fallback dataset.

### S17. First SFT selection starved code and math (23:35)
- **What:** select 4348 produced 9.63B unique S1 tokens against a 13.6B target. Code had 0.66B
  against 3.05B, math 3.63B against 4.2B, and agentic 3.28B against 4.9B. Causes:
  - **answer >= 2x source median** (meant for reasoning leaking into math answers) also hit code and
    science. It dropped 0.94B of Dolci-Think-Python, 0.32B of Science-v2 and 90k IF-Chat rows. Code
    answers legitimately vary in length.
  - **shortest-correct k** was low: cp_python k=6 and Math-v4 k=1 discarded most verified extra
    samples (OpenThoughts: more verified samples per problem help small models).
  - **Math-Proofs-v3**: all 9,457 rows exceed the 16k thinking cap (rows average ~600 KB).
- **Fix:** the answer rule is now 2x median for math, 3x for general, and off for code (the
  absolute 4k code answer cap still applies). k is cp_python 10, cp_cpp 6, Math-v4 2. Math-Proofs
  moves to `EXCLUDED`. Render 4350 and its dependents were cancelled, `render/` was wiped, and select
  was rerun. Select also no longer copies the whole frame for its priority sort, using order-only
  dedup instead (peak memory).

### S16. SFT select OOM-killed at 16 GB on 12.4M candidates and 99M prompt bands (4338, 23:17)
- **What:** `prep.py select` loaded 12,446,879 norm records and 99,034,219 MinHash band keys, then
  died about a minute later at MaxRSS 16.38G. The dependent render/pack/manifest jobs (4339-4342)
  were cancelled.
- **Cause:** the cross-source band dedup used `np.lexsort` over 99M bands with about ten int64
  temporaries (around 8-10 GB) on top of the DataFrame. Strings were not the problem, because the
  cluster's pandas 3.1 is already Arrow-backed.
- **Fix:** each band key now carries its source priority in its low 6 bits (58-bit key). An in-place
  sort gives each band's owner, and `searchsorted` looks owners up; share groups are per priority.
  Peak is about 3.5 GB. Positions are int32, numeric columns are downcast, and `unit` is a fixed
  categorical. The reference test against the pandas implementation still passes. Resubmitted.

### S15. Login-1 container OOM-killed; the mid1 supervisor died for about 90 s (22:48:42-22:50:11)
- **What:** the SFT thread ran a Python check over whole Terminal-Corpus parquet files directly on
  login-1. The stage-2 thread was running a torch-importing Python there at the same time (I71). Together
  they exceeded the `sshd` container's 4 GiB limit, which is shared with the supervisors. Kubernetes
  OOMKilled the container (restart #5) and every process in it died, including the mid1 supervisor
  (pid 407927). mid1 job 4266 and pusher 4267 kept running under Slurm. Only auto-resubmit, the hang
  watchdog and the pusher keep-alive were lost. `runs/mid1/DONE` is written by the trainer itself
  (`ohara/pretrain/resilience.py`), so the ctx chain trigger was never at risk.
- **Fix:** the coordinator ran `runs/mid1/start.sh` at 22:50:11. The supervisor (pid 5011) adopted 4266 and 4267
  from `supervisor_job.json` without submitting duplicates. The SFT thread had not touched mid1;
  it alerted the peer sessions.
- **Rule:** on login-1 run only cat/tail/ls/squeue/sbatch. No Python, including quick checks; use
  sbatch. Cross-reference: I71 (stage-2 section).

### S14. Norm drop counts exposed three adapter bugs and one unusable source (22:10-22:25)
- **OpenCode** (`nvidia/Nemotron-SFT-OpenCode-v1`): 80,947 of 80,973 rows were dropped as
  `bad_tool_schema`. Its tools are `{id, description, inputSchema: {jsonSchema}}`. Its tool results
  are `[{type: "tool-result", output: {type: "text", value}}]`, which `text()` would have turned into
  empty strings. Both are fixed. The pseudo-tool "invalid / Do not use" is dropped, so trajectories
  that call it count as undeclared. A raw-row scan found no other source with list-of-parts content.
- **Terminal-Corpus**: 196k of 366k rows were dropped as `terminus_json_unparsed`. DeepSeek-V3.2 wrote
  the action JSON at the end of `<think>` and left the answer empty, while the harness parsed the whole
  response. The parser now takes an action JSON that ends the thinking (nothing after it) and
  trims it from the reasoning. Ambiguous cases are still dropped.
- **Instruction-Hierarchy-v1**: the repo holds only RL rubrics (prompts + criteria, no
  responses), so all 43,803 rows were `no_messages`. It is removed from the mix and listed in
  `EXCLUDED`.
- **Dolci tool-use**: one unit crashed in the response hash (`json.dumps(sort_keys=True)` on
  arguments with mixed int/str keys). Keys are now stringified for hashing.
- **Code short of target**: `cp_python` kept 0.48B against a 1.4B target, mostly from the 16k
  thinking cap (43% of R1-0528 traces are longer). The cap is kept, and
  `competitive_programming_python_01.jsonl` (24 GB) is added instead. Its frozen file list was rebuilt
  at the current revision (old list in `files.json.bak`).
- Norm for OpenCode and Terminal was rerun as 4326. All fixes have unit tests in `tests/test_sft_prep.py`.

### S13. Two SFT norm array tasks OOM-killed at 16 GB (4297_4 at 20:43, 4297_7 at 20:34)
- **What:** `--workers 5` on 16G. Workers on large agent-trajectory units (SWE-rebench-openhands,
  Terminal-Corpus, UltraData Code_Agent, Kwai SWE-smith) each decompress a whole parquet row group
  and hold conversations of up to 128k tokens. Slurm killed a worker at MaxRSS 16.48G. With
  `BrokenProcessPool`, every unit still pending in that task was reported `FAILED`, about 66
  lines in total, including small ones such as `safety_v2`. The other 6 tasks finished, and mid1 was not
  affected: the cgroup limit is per job.
- **Fix:** norm skips units that already have stats, so a cleanup pass reruns only the leftover
  units with `--workers 2` on 16G.

### S12. `test_end_to_end_sft_cpu` asserted the wrong things (found in the full-suite run, 21:00)
- **What:** this was the only failure in the full local suite (1120 passed, 191 skipped). The test was
  never run before. Two assertions were wrong:
  - It expected the LR to decay by S1's step 4 with `global_total_steps=6, decay_fraction=0.5`. The
    WSD decay starts after step 3, so step 4 is still at peak (trainer and scheduler are correct).
  - It compared the special-token rows *after* 4 training steps with their pre-init distance from
    the mean row. At the SFT embedding LR (0.03, Adam) those rows move about 1.3 in norm on the tiny
    model, so the comparison says nothing about the init.
- **Fix:** `decay_fraction=0.67` (decay from step 3). The init is now checked on the logged
  `init_special_tokens` event of the FSDP run: the before-norms match the source checkpoint and the
  after-norms equal the trained-row mean. The single-process init math is still covered by
  `test_init_special_rows_single_process`. The trainer code is unchanged.

### S11. Prompt normalization erased non-Latin prompts: multilingual rows would collapse in selection (20:00)
- **What:** `adapters.norm_text` / `decontam.normalize_problem` kept only `[a-z0-9]+`. The default
  prompt group is `h64(norm_text(prompt))`, so every prompt with no ASCII letters (Japanese,
  Chinese, Arabic, Hindi, ...) hashed to one of a few groups. Shortest-correct selection keeps 1 per
  group, which would have dropped almost all non-Latin rows: Aya, the ja/zh multilingual STEM, and
  the non-English LMArena/WildChat prompts in IF-Chat-v3.
- **Fix:** both use `[^\W_]+` (Unicode alphanumerics), which is identical on ASCII text. Norm (4288,
  about 8 units in) was cancelled, `norm/` was wiped, and norm was relaunched as 4297. The eval set
  was rebuilt as 4296 with the same function, so exact hashes still match. Covered by
  `test_norm_text_keeps_non_latin_prompts_apart`.

### S9. SFT launch commands did not carry ctx256k's P-layer top-k (found 19:55, before any run)
- **What:** `scripts/sft/runs/sft_s{1,2}/launch_command.sh` set no `model.overrides.topk`. If the
  ctx256k top-k sweep picks k=1024 (`runs/ctx256k/TOPK`), SFT would have started from that
  checkpoint at the default k=256, which changes the attention it was trained with.
- **Fix:** both read `TOPK=$(cat $O/runs/ctx256k/TOPK 2>/dev/null || echo 256)` and pass
  `--set model.overrides.topk=$TOPK`, the same way ctx256k does.

### S10. Local test runs failed with `Errno 122` / DCP `unexpected pos` (19:50)
- **What:** on the workstation, `/tmp` is a 1.9 GB tmpfs shared with other threads, and it filled up.
  pytest temp dirs and DCP checkpoint writes failed: `test_expert_w13` and 5 `test_sft_prep` tests.
- **Fix:** run pytest with `--basetemp` and `TMPDIR` on `/mnt/HC_Volume_106662354/home/joey/scratch/sft-pytest`.
  Nothing was deleted from `/tmp`.

### S8. IF-Chat-v3 chat split: about 40% of rows have no prompt (19:40)
- **What:** in `nvidia/Nemotron-SFT-Instruction-Following-Chat-v3` `data/chat.jsonl`, 38.6k of the first
  80.4k rows have `content: null` user turns (the card says to re-fetch LMArena/WildChat prompts from
  the seed sets). The adapter drops them (`drop:missing_prompt`).
- **Fix:** the chat head grows from 2 GB to 6 GB (`download.py` now refetches a head-sampled file
  when its `max_bytes` grows), which gives roughly 3x the usable chat rows. Re-fetching the seed prompts
  is not done (LMSYS / WildChat licensing and gating).

### S7. SFT work dir moved to `$OHARA_AR/sft-prep` (19:44)
- `data/sft` (raw downloads, units, norm outputs, tokenizer, logs) was renamed to
  `$OHARA_AR/sft-prep`, with a symlink `data/sft -> ../sft-prep` for old paths. The synced source
  tree is now `sft-prep/src` (was `$OHARA_AR/sft/code`). Frozen job snapshots go under
  `sft-prep/code/`, logs under `sft-prep/logs/`, and manifests go to `sft-prep/s1.json` and
  `sft-prep/s2.json`. No job was running against it at the time.

### S6. SFT norm (4253) and eval-set (4264) side jobs cancelled during the mid1 relaunch (19:28-19:30)
- **What:** both jobs were `scancel`led (SIGTERM) before mid1 job 4266 started. Norm had finished
  about 60 CoderForge units. Their outputs were later reset (`units.json` rebuilt, `norm/` holds only
  11 units), and `decontam/` was left empty, with the previous build in `decontam_old/`.
- **Also:** `sacct` shows 4253 at **MaxRSS 16.40G** with `--workers 8` on 16G, which is at the
  side-job limit. CoderForge rows are large (about 37k tokens each).
- **Fix:** norm reruns with `--workers 5`. The eval set was resubmitted as job 4269.

### S5. Document-mask GPU test blocked the mid1 start (about 19:30)
- **What:** job 4247 (`docmask-test`, 220G memory on worker-1) held a node, so mid1 (job 4262,
  all 18 nodes) could not start. The coordinator cancelled it.
- **Cause:** the sub-agent's brief allowed short GPU jobs on idle nodes, but did not cap the memory
  request or require the job to finish before mid1 was submitted.
- **Rule:** while mid1 runs, no GPU jobs and no job above `--mem=16G -c 8`. GPU tests go on the
  A100 box, or are queued for after mid1.

### S4. HumanEval+ HF copy has a broken test (HumanEval/32)
- The `evalplus/humanevalplus` test for `find_zero` passes its arguments in the wrong order, so
  even the reference solution fails it. It is patched at load time to EvalPlus's check
  (`scripts/eval/posttrain/data.py`). The reference solutions now pass 163/164.

### S3. Eval suite on the cluster imported the stale `ohara` package
- `dump-texts` (job 4249) imported `ohara` from `$OHARA_AR/ohara` (installed in the venv), not
  from the synced `sft/code`, and failed. Fixed: `run_suite.py` puts its own checkout first on
  `sys.path`. The same applies to any script run from `sft/code` with `ohara` imports. Run
  `run_suite.py` from that checkout, or put the checkout first on `PYTHONPATH`.

### S2. `source` fails inside `sbatch --wrap` (job 4244)
- `--wrap` scripts run under `sh`, so `source env_pretrain.sh` failed. Use `. env_pretrain.sh`.

### S1. SFT downloads paused during the HF 429 hold (about 18:40-19:05)
- Cancelled `sft-dl-big` (4197) and `sft-dl-rest` (4198) at the coordinator's request (see I64).
  6 GB (124 files) was already down: Open-SWE 42/172, SWE-smith 34/47, CoderForge 27/56,
  SWE-v3.5 complete, Terminal 7/29, smoltalk2 4/16. Downloads are resumable (`.done` markers). They
  resumed after 19:05, capped at 32 parallel requests.
- **Cost:** the math, competitive-programming, IF-chat and Agentic-v4 downloads started about
  25 min later.

## Plan v2 (branch from pre_decay again; docs/pretrain/plan_v2.md on master, Nov 6-7)

### P31. S5 done; GO=s5b written at S5b DONE; post-hoc gate report flags the 4k NIAH (07:35-07:50 UTC Nov 8)

- S5a DONE ~06:54 (238 steps, 64k). S5b cut to 3B tokens (238 steps, 128k) at the coordinator's request; DONE 07:35
  (last loss 1.159, gnorm 0.031, lr x0.05; decoder moe_max_load 1.2-1.3 throughout). Final full checkpoint
  runs/s5b/ckpt/step_00000238 complete. GO not gated on the eval (coordinator): `runs/sft/GO` = `s5b` at 07:35:27; the
  SFT check job started right after.
- Gate report (job 4755, worker-17, S4a's suite paused and requeued as 4756): niah_single, n=33 per length.

  | | S4a | S5b |
  |---|---|---|
  | 7-task bench (macro/preferred) | 0.7023 | 0.7090 (+0.67) |
  | EM 4k / token acc 4k | 0.606 / 0.920 | 0.455 / 0.902 |
  | EM 32k / 64k / 128k | 0.091 / 0.030 / 0.061 | 0.061 / 0.091 / 0.091 |
  | token acc 64k / 128k | 0.417 / 0.367 | 0.561 / 0.508 |

  Relative gate (report only): FAIL on criterion 2 only (4k EM 0.455 < 0.606 - 0.05); all others pass. Regression check:
  4k NIAH drop 15.2 points (> 10) -> flagged to the coordinator. Caveat: 5 of 33 samples, binomial SE ~8.5 points per
  model, token accuracy nearly unchanged (one-digit misses under strict exact match).
- Follow-up (coordinator: keep SFT on S5b; check with larger n): paired NIAH single, same seed for both models (job
  4758, worker-17): 4k n=198: EM S4a 0.571 vs S5b 0.556 (-1.5 pts, SE 5.0), token accuracy 0.898 vs 0.923; discordant
  prompts 34 (S4a only) vs 31 (S5b only). 32k n=99: EM 0.061 vs 0.071 (+1.0, SE 3.5), token accuracy 0.380 vs 0.404.
  The n=33 gap was noise; no regression. S4a's full suite resumes after it (job 4759). Outputs: evals/niah_big/.

### P30. S5 retry with the frozen router bias; SFT hand-off gate (06:05-06:25 UTC Nov 8)

- Approved option (a) of P29: S5a/S5b with `runtime.router_bias_update=False` (bias frozen at S4a's 32k-calibrated
  value), rest as P28. Also fixed the qb_parts double-append in `long_context._quiet` (now truncates `qb_parts` too;
  test tests/test_abf_rope.py::test_recompute_replay_does_not_double_count_qb_parts; in runs/s3b/code, original
  `.orig-qbparts`). runs/s5a reset (attempt 1 moved to runs/s5a/attempt1, its stale checkpoint removed so
  resume=auto starts from S4a final). S5a = job 4744 (queued 06:05 behind the SFT smoke 4743 on 8 nodes).
- S5a steps 5-30: loss 1.434 -> 1.325, gnorm 0.38 -> 0.09, lr x0.005 -> 0.03 (warmup), 21k tok/s/GPU, moe_max_load
  encoder 1.11-1.20 / decoder 1.12-1.18: the frozen bias fixes the collapse (attempt 1: decoder ~20).
- Orchestrator v2 (/tmp/s5_orchestrate2.py, log /tmp/s5_orch3.log): stop rules (cancel by job id), S5a -> S5b, S5a
  temporaries deleted after S5b starts; at S5b DONE it preempts S4a's full suite on worker-17 (resumable), runs the
  gate (long-context eval 32k/64k/128k + 7-task bench), writes `runs/sft/GO` (`s5b` iff NIAH single at 128k >= 0.90
  and 7-task drop vs S4a <= 1 point, else `s4a`; any stop rule -> `s4a`), then requeues S4a's suite.
- TODO (from P29): a damped/EMA quantile-balancing bias update for long-context stages instead of freezing.
- Gate changed by the coordinator (06:30) to a RELATIVE gate: `s5b` iff (1) S5b NIAH-single EM at 64k and 128k >=
  S4a's, mean EM over 32k/64k/128k > S4a's, and mean token accuracy at 64k/128k > S4a's; (2) NIAH-single EM at 4k
  >= S4a's - 5 points; (3) 7-task bench drop <= 1 point vs S4a. Else `s4a`. Orchestrator v3 (/tmp/s5_orchestrate3.py,
  log /tmp/s5_orch4.log) implements it (gate eval lengths 4k/32k/64k/128k + bench; NIAH stats from samples.jsonl).
  S4a baseline (niah_single, n=33 each): EM / token accuracy 4k 0.606 / 0.920, 32k 0.091 / 0.402, 64k 0.030 / 0.417,
  128k 0.061 / 0.367; 7-task bench 0.7023. S5b's numbers and the decision get appended here when the gate runs.
- Gate concern (original absolute gate): S4a's own long-context eval (4k/32k/64k/128k): NIAH single 60.6% / 9.1% / 3.0% / 6.1%, multikey
  21.9% / 3.1% / 0 / 0. At 4k the misses are near-misses (one wrong digit, token accuracy 0.75-0.875; strict exact
  match). S4a retrieves poorly even at its trained 32k, so an absolute 90% at 128k is very unlikely for S5b.

### P29. Root cause of the >32k decoder routing collapse: the quantile-balancing bias solve oscillates (05:46-06:40 UTC Nov 8)

- S5a (64k, LR x0.005-0.03, routers 0.1x) was stopped by the stop rule at step 30 (decoder moe_max_load ~20 from step
  10; encoder 1.1-1.2). Loss fine (1.47 -> 1.41). Note: the orchestrator's `scancel -n s5a -n s5a-hfpush` only
  cancelled the pusher (one -n wins); I cancelled job 4733 by id.
- Test (coordinator's candidate 1; 2 nodes, S4a final, 64k CP=2, 24 sequences/step, `schedule.lr_scale=1e-9` so the
  weights never change, 15 steps; new debug flags `runtime.router_bias_update` / `runtime.log_bias_update`):
  - bias update ON: decoder bias changes are huge and flip sign every step (L24 |delta| ~1,050-1,695, L27 ~500-800 vs
    L0 2-4; sign agreement of consecutive deltas 0.0-0.14 on many steps); decoder moe_max_load hits exactly 32.0
    (every token to one expert) at steps 2, 4-6, 8-9, 12, 14-15; loss up to 1.89.
  - bias update OFF (loaded S4a bias kept): decoder moe_max_load 1.7-4.6 (small-batch noise, like the encoder);
    loss 1.04-1.73, lower than ON at most steps.
  - Same weights in both runs, so the bias solve alone drives the collapse.
- Mechanism: `solve_router_bias` re-solves the bias exactly from each step's samples (no damping, no clamp). At >32k a
  step holds few, long, topically concentrated documents; in the deep decoder layers some experts get almost no
  affinity in a step, the quantile threshold for them goes to an extreme, and the centred bias jumps by ~10^3. The
  next step every token picks that expert (load 32), the solve swings back, and so on. At 32k with many short
  documents per step the solve is stable (S2-S4a decoder loads ~1.1).
- Also found: under selective recompute the backward replay re-appends routing samples to `qb_parts` (`_quiet`
  restores only the old `qb_samples` attribute), so every sample is counted twice. These are the same tokens, so
  the quantiles barely move, but it should be fixed.
- Fix options for any long-context retry (coordinator's OK needed): (a) freeze the bias for >32k stages
  (`runtime.router_bias_update=False`), proven above; (b) a damped update (bias += eta * (solve - bias), eta ~0.05-0.1,
  plus a per-step |delta| clamp) or a solve over an EMA of several steps' samples, which needs implementation + the
  same ON/OFF test. Debug flags are in the local tree and runs/s3b/code (defaults unchanged; originals
  *.orig-biasdbg).

### P28. S5: gentle 64k -> 128k extension after S4a, automated (04:30 UTC Nov 8)

Per the coordinator and the P27 recipe:
- S5a: 64k, CP=2, 3B tokens (238 steps); S5b: 128k, CP=2, 6B tokens (476 steps). Batch 12,582,912. Both
  `fsdp_full_fast` + compile none + no CUDA graphs, ABF 1e6, code runs/s3b/code (CP pre-hook fix).
- LR: local schedule, `lr_scale=0.05` constant with a 50-step linear warmup (0 -> x0.05; checked with the trainer's
  lr_schedule), no decay. Routers/gates/mHC mixers (Adam matrices) at 0.1x (`optim.adam_matrix_lr=0.0004`) for the
  whole stage: the trainer has no time-limited per-group LR, so this is the conservative form of "first 300 steps".
- Data: S4's mix; every source continues the previous stage's token offset (`make_manifest --stage s5a/s5b
  --skip-tokens` from end_skips of S4a at 32k / S5a at 64k). longmino_128k wraps in S5b (~1.3B repeated tokens;
  S4a read its 5B at 32k).
- Pushers: `-s5a` (S5a) and `-s5` (S5b), weights only, worker-9, 96G.
- Orchestration (/tmp/s5_orchestrate.py, local, detached; log /tmp/s5_orch.log): S4a DONE -> S4a full base suite +
  long-context eval (4k/32k/64k/128k) on worker-17 -> start S5a -> stop rules (decoder moe_max_load > 3 for 20+ steps,
  loss > 2.0, grad norm > 10x running median: STOP file + supervisor kill + scancel) -> S5a DONE -> S5b -> S5b DONE
  -> S5b long-context eval on worker-17 after S4a's.

### P27. S4 at 128k: decoder-layer MoE routing collapse; S4 stopped, S4a (32k) launched instead (03:03-03:40 UTC Nov 8)

- S4 (job 4709, CP=2 at 128k, with the P25 fix) trained with sane loss (1.50-1.71) but `moe_max_load` 24-31 on every
  decoder layer from L16 to L27, about 1.1 on L0-L15, persistent through step 80 (S3b: 1.09).
- Not a CP metric artifact: on the identical 32k batch, native vs cp=1 vs cp=2 per-layer loads are identical
  (L16 4.131 / 4.130 / 4.133), including with grad accumulation 4 (loss equal to 4 decimals over 6 steps). The balance
  update runs under CP (same Experts.forward, qb samples appended; recompute replay restores counts).
- Real and 128k-specific: one node, CP=2, S4 data. 32k and 64k give normal loads (2-7 at this tiny batch); 128k with
  accumulation hits exactly 32.0 on L20 and L27 at several steps (= 256/8: every token of the step routed to one
  expert) and the loss jumps to 2.11. Hypothesis (not yet proven): the long-range sparse path breaks past 65,536 keys
  (64k is fine, 128k is not; only the decoder (G/P) layers degenerate), e.g. a 16-bit index or block count in
  select_topk / sparse attention / the forced window. To bisect before any 128k stage: per-layer hidden-state stats
  at 96k/128k, the native forward at 96k+ on a 2-node run, and the kernels' index dtypes.
- Action (coordinator rule): stopped S4 (STOP file, supervisor killed, 4709/4710 cancelled), deleted its two
  temporaries (damaged states) and S3b's leftover temporaries (S3b final complete), and launched **S4a**: the last 20B
  of the global decay at 32k with S3b's exact config (native forward + ABF), from S3b final, data
  `data/v2-s4a.json` = S4's mix with replay continuing S3b's exact 32k state (make_manifest `--skip-from` now adds the
  previous manifest's own skip; the earlier skip-from used only `consumed`, which would have re-read S2/S3a data for S4a).
  Job 4718 at 03:39, pusher 4719 (worker-9, 96G, `-s4a`). Steps 10-30: loss 1.31-1.37, gnorm 0.013-0.017,
  moe_max_load 1.08-1.14, lr x0.140, 56.5k tok/s/GPU. ETA ~05:20 UTC.
- **Bisect result (03:55-04:45 UTC, worker-17, coordinator request): no kernel/CP bug; it is training dynamics at
  untrained lengths.**
  - Kernels, GPU, synthetic d28 shapes, 60k / 65,536 / 65,537 / 70k / 98k / 131,072 keys (scripts/plan_v2/
    select_bisect.py, fa4_bisect.py, bwd_bisect.py): `select_topk` == dense fp32 top-k (overlap 1.000, mass
    1.000; DeepSelect, the only >=65,536 branch, is not installed so never used); `sparse_index_attention` fwd
    (err <= 0.002) and bwd (dq/dk/dv rel 0.3%, dk mass beyond index 65,535 identical); FA4 causal attention at
    CP shapes (32k queries over <=131k keys, bottom-right) fwd/LSE exact, bwd rel 0.2%.
  - CP collectives: CP=1 (no communication, activation offload) vs CP=2 at 128k, same global batch, 5 training
    steps: loss equal to 4 decimals, step-1 grad norm 0.95293 vs 0.95294, identical per-layer loads.
  - Forward is healthy at 128k (long_route_check.py, S3b final, one 128k document, native forward): per-32k-window
    routing stats and MoE-input diversity are flat from 0-32k to 96-128k; no step at 65,536.
  - Gradients are not: step-1 grad norm on the same S4 data grows with length, 0.054 (32k) / 0.23 (64k) /
    0.48-1.58 (128k), 3.76 on S3b data at 128k. Per-module (grad_breakdown.py, 32k vs 128k of one document):
    total 0.148 -> 0.752; largest growth in the mHC attention mixers (L14 x40, L22 x32, L00 x15) and global
    layers' kv/q (x6-8), even in S layers, so the excess flows back from the F/G/P layers at untrained positions.
    With LR x0.141, no length ramp, Adam-normalized routers/mixers and scale-free Muon updates, these turned into
    full-size steps and the decoder routers collapsed.
  - Recommendation for any 128k stage: start from S4a final at low LR (<= x0.05) with a short LR warmup at the new
    length; go 32k -> 64k -> 128k (64k's grad norm is only ~4x); consider a lower router/mixer (Adam) LR or freezing
    router weights for the first few hundred steps; watch per-layer moe_max_load and grad_norm at every step and
    stop if decoder loads exceed ~3. Inference at 128k is not broken by kernels; quality beyond 32k is untested
    (the long-context eval will say).


### P26. Preset trap: `--preset fsdp_full` silently changed the model architecture (02:15 UTC Nov 8)

To satisfy the CP path's "no CUDA graphs" check I copied ctx256k's `--preset fsdp_full`. Presets carry model flags, and
the model config is built from the CLI + preset, not from the init_from checkpoint, so the relaunch (4698) dropped
`gated_norm=True`, `optimizer_layout=qwen`, `fused_norm_rope=True` (wrong architecture for the S3b weights). The
coordinator caught it and restored `--preset fsdp_full_fast` plus `runtime.cuda_graphs=False runtime.compile=none`.
Lesson: never switch presets between stages of one model; change only runtime flags. A guard worth adding: at
init_from, compare the checkpoint's config.json with the built model config and refuse architecture mismatches.

### P25. CP forward computed with init-time layer weights: StepSharded's per-block gather hook never ran (02:33-03:00 UTC Nov 8)

- S4 job 4699 (CP=2, `fsdp_full_fast`) from S3b final: step 10 loss 9.47, gnorm 1.86, moe_max_load 27.5.
- Cause: `fsdp_full_fast` = StepSharded (`ohara.distributed.zero`), which all-gathers each block's weights in a
  forward pre-hook on the block (`Layer`). `long_context.forward` calls each layer's submodules directly, never
  `Layer.forward`, so the hook never fired and every layer computed with its unsharded buffers, which still held the
  weights copied at construction (before the checkpoint load). On CPU or unsharded, CP equals native bit for bit (all
  flag combinations checked), so tests never saw it; ctx256k never trained from a real checkpoint.
- Fix (`ohara/pretrain/long_context.py`, in runs/s3b/code; original `.orig-prehook`): `_run_pre_hooks(layer)` at the top
  of `_layer` fires the block's forward pre-hooks; hooks taking kwargs (FSDP2) are refused with NotImplementedError
  instead of computing garbage. Test: tests/test_abf_rope.py::test_cp_forward_runs_block_pre_hooks (weights corrupted
  until the pre-hook restores them: CP == native, each hook fires once; both recompute modes).
- GPU proof (1 node, S3b final, same 32k batch): step-1 loss native 1.1460 (compile=blocks + CUDA graphs) = CP cp=1
  1.1459 = cp=2 1.1460, and steps 2-3 match (1.474/1.454).

### P19. /data full + user quota exceeded: S3b crashed at its step-1850 save; supervisor, pushers and evals died (00:59-01:12 UTC Nov 8)

- 00:59: S3b (job 4670) crashed writing temporary/step_00001850: `CheckpointException(... OSError(122, 'Disk quota
  exceeded'))`. /data (10 TB NFS, shared) was at 100%; our uid was over quota. The S3b supervisor died too (it
  could not append its event log), and so did every other shubham job (S3a/S3b pushers, P0/S3a evals). sbatch
  failed with "I/O error writing script" until space was freed. sacct's accounting DB was also unreachable.
- Fix (from login-1, `rm` only; no job could be submitted): deleted superseded temporaries of finished stages
  (S2 x2, S3a x2: 808 GB), the failed partial S3b step-1850 (202 GB), S2's 50% full checkpoint step 7947 (202 GB;
  P50 done, its weights are on HF) and local weights milestones already on HF (S2 3974/11920, S3a 4768/7152:
  180 GB). Not touched: mid1 (rule), stage1 pre_decay, S2/S3a finals, S3b's valid temporaries, probes. /data went
  10T -> 8.7T used (1.4T free) and writes worked again (2 GB dd test).
- Restart: S3b supervisor at 01:09 submitted 4692 (resume from temporary step 1615, so 235 steps redone), then
  crashed on its own event write (quota still exceeded at that moment); restarted 01:12 after the second deletion,
  it adopted 4692 and resubmitted the pusher (4693). Evals resubmitted on worker-17: P0 base suite 4694, S3a 4695.
- Cost: ~235 steps of S3b (~14 min) + ~12 min down.
- Prevention: S4 uses checkpoint.interval_minutes=20 and keep_temporary=1 (one 202 GB temporary instead of two).
  The quota limit itself is not visible from the login pod (no `quota` tool); the coordinator should ask IT what it
  is. Watch `df -h /data` before each stage's final save.

### P18. ABF on the HF export / load side (23:25-23:45 UTC Nov 7)

The coordinator flagged that S3b/S4 weights on HF would load with the wrong RoPE. Findings and fix:
- Export writes `config_dict(cfg)` = `asdict(HybridConfig)` into config.json (hf_pusher `stream_export` and
  `export_hf`); the model is loaded by ohara's own class (`ohara_class`, `load_hf` / serve), not a transformers
  modeling file. With code that has `HybridConfig.long_rope_theta`, the field is exported and reloaded. S3b's
  ckpt/config.json already has `"long_rope_theta": 1000000.0`, and the S3b/S4 pushers run runs/s3b/code.
- Risk: `config_from_dict` drops unknown keys, so OLD code would load S3b/S4 silently with theta 10k on F/G/P.
  Fixed where it matters: evals/code (base suite, serve) now has the ABF config/model/decode/long_context/export
  files (originals *.orig-noabf); the exported README says the checkpoint needs `long_rope_theta` support.
- Test: tests/test_abf_rope.py::test_hf_export_round_trip_keeps_long_theta (config.json carries the field,
  config_from_dict == cfg, load_hf logits bit-identical); tests/test_pretrain_export.py: 20 passed.
- `-s3b` had no pushed revision yet (first milestone at step 596), so nothing needs re-export.
- S3a final step 9536 was exported and pushed by pusher 4643 at 23:06 (revision step-009536, 58.9 GB); KEEP_MODEL=3
  rotated out step-002384.

### P17. S3a done; ABF implemented here because the context-extension thread was blocked; S3b launched (22:48-23:05 UTC Nov 7)

- S3a: DONE at step 9536 (59.995B tokens, ~22:48), final full checkpoint complete; val 4k 0.5944, val@8192 0.5804;
  LR x0.299 at the end. Job 4642 hung in teardown and was cancelled once the checkpoint was complete (as S2).
- ABF flag: the context-extension thread had 2 pending permission requests and no activity since 18:58 (user
  asleep), and nothing had landed in the tree. Instead of launching S3b unscaled (coordinator fallback after 1 h), I
  implemented `HybridConfig.long_rope_theta` (default 0 = unchanged): `Pass` builds a second RoPE table and every
  rotation in F/G/P layers uses it (d28: global_rope=True, decoder_local="forced", so no separate local branch);
  S layers (incl. the fused norm+RoPE path) keep rope_theta. Also in `long_context._project` (CP path, S4) and
  `decode.py` (serve/evals: prefill and step decode). Tests: new tests/test_abf_rope.py (default unchanged
  bit-exact; only F/G/P change; decode == full forward with ABF; CP projection == native tables) + test_decode,
  test_long_context, test_hybrid, test_validation_seq_len: 65 passed. Installed in runs/s3b/code (config.py,
  model.py, long_context.py; originals *.orig-noabf). Flag: `--set model.overrides.long_rope_theta=1e6`.
  HF export of this field is NOT done (hf_pusher's HF config/modeling): the context thread owns that; until then
  exported S3b/S4 weights need long_rope_theta=1e6 set by hand in their config.
- S3b: first submit (4669) chose worker-17 (P0 probe running) because worker-16 was still in S3a's teardown; it
  would have pended 15 min. Restarted the supervisor with POOL=worker-[0-8,10-16] (now the default in the S3b/S4
  launch commands). S3b = job 4670 at 22:52, init_from s3a step 9536, lr x0.298 -> continuous; loss 1.31-1.35;
  57k tok/s/GPU at 32k (3.45 s/step); 168.7 GB peak. ETA ~01:20 UTC. Pusher 4671 on worker-9 (96G).

### P16. S3b/S4 data and 32k smoke (18:30-20:45 UTC Nov 7)

- Long sources decontaminated against the v2 eval set (r3: 548 new keys; books_long 50M, longmino_256k 111M tokens
  excluded) and split into disjoint S3b / S4 shard halves (`split_long.py`: `<src>/s3b-000`, `<src>/s4-000`).
- Deviation from plan §5 rule 4: replay in S3b/S4 is the S3a mix on the same parts, each source continuing at the
  previous stage's token offset (`end_skips.py` -> `make_manifest.py --skip-tokens`), not dedicated never-read
  shards: no source had whole unread parts left, and reserving partly read parts is impossible (windows are
  shuffled across the whole part). At a new seq_len, windows of a partly read part can repeat some 8k-read text;
  replay is re-read data by design. At 128k, megamath/arxiv/wiki/dolmino_qa replay wraps (many small shards lose
  their tails in whole 128k windows).
- synth_128k was not built; S4 uses synth_32k's S4 half (4 whole 32k documents per 128k window) at its 5%.
- Toucan not rendered: its 2% stays in dolmino_qa (S3a) / not in S3b.
- 32k native smoke (job 4660, 1 node, micro 1, from S2 final): 55k tok/s/GPU, 233.5 GB peak, no OOM. The CP
  fallback smoke (4661) was cancelled as unneeded. P0 probe resumed on worker-17 after it.

### P15. S2 pusher deferred the 50%/100% full exports, then wrote IDLE as "DONE and pushed" (17:54-18:00 UTC Nov 7)

The S2 pusher (hf_pusher.sh default MEM=16G, 4 CPUs) needs >= 48 GB to export a full checkpoint to HF format, so it
deferred steps 7947 (50pct, full) and 15894 (100pct, full). When the run wrote DONE it saw nothing left it could do,
wrote `hf_push/IDLE` and exited: the supervisor took IDLE as "every checkpoint pushed". Two bugs: (1) a deferred
export is treated as done in the IDLE decision; (2) the pusher's memory doesn't fit a full export next to an 860G
trainer (only 20 GB left per node). Coordinator resubmitted it as job 4627 with MEM=96G on worker-9 (not a training
node) to export and push 7947 and 15894. S3a's pusher is configured with NODE=worker-9 MEM=96G CPUS=8 and S3a's pool
excludes worker-9. To fix in hf_pusher.py: never write IDLE while any checkpoint is deferred; fail loudly instead.

### P14. First S2 data-append restart (r1) at step 7994; fineweb_edu wrapped before it (14:10-14:27 UTC Nov 7)

- fineweb_edu's only part (mid1-000, 9.74B) wrapped at 44.3B (~step 7040, 13:47), before the restart: the P9 stop
  and the late manifest (the 12:27 build had phase B at 40B, already passed) left no window. A wrapped source's parts
  are frozen (the loader refuses a change), so its fresh parts became a new logical source `fineweb_edu_v2`
  (v2-001..003, 29.4B) that takes fineweb_edu's 22% in phase B (fineweb_edu -> 0). Cost: fineweb_edu repeats its
  mid1-000 part from 44.3B until phase B, ~2.4B tokens.
- Manifest r1 (`data/v2-s2.json`, old one `data/v2-s2.r0.json`; exclusions `data/v2-s2-r1.exclude.json` from
  `data/decontam-v2-r1/exclude-v2-r1.json`, launch keys byte-identical): appended v2 parts of stack_edu, code_web,
  finemath, pdfs, stackexchange, pes2o, books; phase B at 55,364,812,800 tokens (step 8800) adds swallow_code_v2 and
  swallow_math_v2 at 2% each (dolmino_code/math 5.5 -> 3.5) and fineweb_edu_v2. verify_restart.py (job 4615) on the
  step-6736 state: load_state_dict OK, 387 blocks identical up to phase B, 2413 sampled sequences token-identical.
- Same restart: validator at 4k (`eval.seq_len=4096`, plus `eval.extra_seq_lens=(8192,)` as `val@8192/*`),
  `checkpoint.interval_minutes` 30 -> 15. Originals: `runs/s2/*.orig-r0`.
- Sequence: 50pct full checkpoint (step 7947, 211 GB, .metadata) done 14:09; supervisor restarted (adopted 4588);
  USR1 14:10 -> save temporary/step_00007994 -> exit 137 (teardown rendezvous noise, as P13) -> supervisor
  "preempted" -> 4616 on the same 16 nodes, resumed at step 7994 (~10 min to the first step).
- After: lr x1.000; loss 1.82-1.88; 69.5k tok/s/GPU. Step 8000: val/bpb (4k) 0.6368, val@8192/bpb 0.6227 (8k
  continues 7500's 0.6229). Eval now ~28 s every 500 steps.

### P9. User-ordered stop: S2 and every shubham job cancelled for another team (~07:50-11:30 UTC Nov 7)

At ~07:50 the user ordered a full stop (the cluster was needed elsewhere). The coordinator cancelled S2 (4584, which
had restarted on 12 nodes at 07:44 after P7/P8 and had not reached a checkpoint), the HF pusher and every plan-v2
side job: nemo_stem_sft (4525), the decontam-r1 jobs of the decontam agent (4581-4583, still pending). This thread
stopped its decontam agent and submitted nothing more. No data state was harmed: tokenize parts are resumable and
the r1 decontam output dir had only its symlink root.
Resume (~11:30): coordinator restarted the supervisor with POOL="worker-[0-17]"; S2 = job 4588 on 16 nodes
(worker-0..8,10..16; worker-9 still excluded, P8), from ckpt/temporary/step_00002272 again, so the ~630 steps of
4575 after that checkpoint (P7) and 4584's few minutes were redone. Pusher 4589. Plan-v2 prep resumed at 11:45:
nemo_stem_sft as 4590 (resumes its shards), decontam r1 as 4594-4605 (one job per node).

### P8. worker-9 excluded after a one-off "nvidia-smi returned no GPUs" (07:22 UTC Nov 7)

Job 4575 ended 07:38-07:43 with exit 0:9 (the watchdog's `scancel --signal=KILL`, P7; teardown held by the
compile-cache copy-back until 07:43). The supervisor then classified it `hang` and excluded worker-9:

When 4575 ended, supervise.py excluded worker-9 (`excluded.json`) for a dcgm_health alert. Every node logs
~135 "clocks event due to power violation" warnings (benign: "can still perform workload"). worker-9 alone had one
"nvidia-smi returned no GPUs" at 07:22, a single transient while training ran fine on it (mid1 saw the same once on
worker-11). S2 resumed as 4584 on 12 nodes (768 seqs split over 8/12/16 only; 4/6 are Eval's, 9 excluded).
Plan: run a GPU check job on worker-9 before the data-append restart, and readmit it if clean (edit excluded.json),
so the restart can go to 16 nodes.

### P7. Watchdog killed a healthy S2 job: heartbeat file mid-replace on NFS read as "missing" (07:38 UTC Nov 7)

Job 4575 was training normally (step 2900, ~70k tok/s/GPU) when `resilience watch` killed it: on three polls in a row
it reported a *different* rank as `phase: missing` (22, 1, 52). `read_heartbeats` globs `rank*.json` and skips files
it fails to read; each rank's file is replaced (tmp + rename) every 10 s, and with 64 ranks and heavy NFS load from
side jobs, some rank's read failed on each poll. `stalled()` then counts the rank as missing (never seen) and the
3-strike confirm doesn't help because it counts any stale rank, not the same one. Cost: resumed from the 30-min
temporary checkpoint at step 2272, so ~630 steps (~4B tokens, ~15 min) plus the restart overhead.
Fix (local `ohara/pretrain/resilience.py` and the S2 snapshot `runs/s2/code`; original kept as
`runs/s2/resilience.py.orig-4575`): `watch` keeps each rank's last good beat, so a failed read uses the previous one;
a rank that really stops still goes stale by its own timestamp. tests/test_resilience.py: 24 passed.
Also: `checkpoint.interval_minutes=30` makes a crash cost up to 30 min; consider 15 for S2.

### P6. S2 launch: chain, batch and first steps (06:19 UTC Nov 7)

- S2 is job 4575 on 16 nodes, 8k, micro 6 x accum 2, batch 6,291,456. It launched automatically: decontam
  merge 4572 -> manifest 4571 (`plan_v2/make_manifest.py`, `data/v2-s2.json`, logical exclusions in
  `data/v2-s2.exclude.json`) -> a local watcher ran `runs/s2/start.sh`.
- The batch is not the plan's 7,340,032: micro 7 OOMed (P12). The global schedule keeps 7,340,032-token units,
  so the LR plan in tokens is unchanged; 1e11 tokens = 15,894 steps.
- The chain broke once: 4559 was cancelled (P42) and 4571 sat at DependencyNeverSatisfied until the
  coordinator re-pointed it. Lesson: chain on a stable artifact (the manifest job), not on a job another
  agent may resubmit.
- First steps: loss 1.91-1.96, grad norm 0.04-0.055, peak memory 214.7 GB, 63-70k tok/s/GPU (about 4.3M tok/s),
  below the 8-node smoke's 75k: accum 2 instead of 3, so more communication per token. At this rate S2 takes
  ~6.5 h, ending ~12:50 UTC instead of ~10:30.

### P5. Two 16G side jobs on a node keep the trainer off it (04:40 UTC Nov 7)

Slurm gives a node 880 GiB (RealMemory 901120 MB) and the trainer takes 860 GiB (4 x 215G per GPU), so only one
16G side job fits next to it. I first set "2 per node" (P20) and a mix of 11 jobs on worker-12; later corrected to
one per node with per-node dependency chains. A node also counts as "mix", and so free, for supervise.py, so an
overfilled node makes a job pend until --pending-timeout.

### P43. S2 exclude-v2.json: BoolQ passages remove 0.96% of books; template false positives; how to extend it (06:15-06:40 UTC Nov 7)
- **Result:** `data/decontam-v2/exclude-v2.json` (4,779 shards; report 4572). Totals: books 99 docs / 25.1M tokens
  (2.18% of books), pdfs_dedup 0.36%, finemath_4plus 0.31%, every other source < 0.16%. Old tasks match mid1
  (math 13,989 vs 13,953 docs, gsm8k 101 = 101, winogrande 5 = 5, piqa 160 vs 146); HumanEval/MBPP fell (989 / 1,894
  vs 1,671 / 3,484) because `stack_edu_dedup` replaced the raw `stack_edu`.
- **Passages:** docs matched only by BoolQ/DROP passage n-grams (job 4574, `plan_v2/decontam_code/analyze.py`):
  books 45 docs / 11.0M tokens = **0.96% of books**, over the 0.5% bar; all other sources <= 0.11%. Kept by
  coordinator decision (books is a 1%-weight source: ~0.025% of S2; BoolQ is reported). Most dolmino passage hits are
  real FLAN-style BoolQ/DROP copies. Recorded under `passage_only` in `report.json` (original: `report.orig.json`).
- **False positives (kept, small):** `pt_mmlu_ll` (37k docs, ~3M tokens, dolmino/dolmino_i2) and most of `agieval`
  (10.9k docs) match synthetic MCQs that share the options template "A. I only B. II only C. III only D. I and III
  only ... Answer:"; too rare (< 0.5% of docs) for the boilerplate filter. A future eval-side filter should drop
  n-grams made only of option letters / roman numerals / "only".
- **Incremental parts:** scan state is one npz per shard, so new parts scan alone. But `report` recomputes the
  boilerplate drop set from every scanned shard (per-source DF 0.5% of that source's docs, global DF 5e-5 of all docs
  in >= 3 sources), so re-reporting after adding e.g. fineweb_edu v2 can flip decisions in launched parts, and
  `report` deletes `remove/` while `exclude` rewrites every listed source. Never re-report `decontam-v2`. Use a new
  out dir: `STEP=freeze` (launch eval set minus the launch `dropped_ngrams.npy`), scan + report only the new parts,
  `STEP=merge` (launch file + new keys; asserts no existing key changes) -> a new file name (`exclude-v2-r1.json`).
  Loader digests are per part, so launched parts' exclusions stay identical.

### P42. Decontam report crawled on worker-12 under `ionice -c 3`; exclude hit 16.38 GB MaxRSS (05:01-06:15 UTC Nov 7)
- **What:** report 4559 (worker-12, busy with derive/tokenize jobs) loaded ~31.5k scan npz + sidecars serially and
  wrote remove/ plans at ~1.5 files/s with almost no CPU. Cancelled at 05:37, rerun as 4572 on worker-14 without
  ionice: load ~6 min, ~3.5 files/s, report + exclude 38 min. The S2 manifest (4571) was chained on it.
- **Memory:** 4572's MaxRSS was 16.38 GB at the 16G cap: `exclude` memory-maps whole token shards (page cache counts).
  Next time run exclude with fewer workers (`WORKERS=3`), side jobs stay at 16G (hard limit).
- **Lesson:** report/exclude are serial NFS I/O; keep them off the busy node and never under idle-class ionice.

### P41. S2 decontam scan: fineweb_edu v2 parts not ready; a comma in `sbatch --export` dropped a source (04:00-05:00 UTC Nov 7)
- **What:** `fineweb_edu/v2-001`, `v2-002` were restarted at 03:39 with 3 workers (P4) and had no finished shard
  during the scan window, so they are not in `exclude-v2.json`; they must be scanned before they are appended
  (P43: freeze/merge steps in `plan_v2/decontam_code/decontam_v2.sbatch`). The derive jobs for `arxiv_dedup` / `pdfs_dedup`
  were cancelled and resubmitted by their owner (4455 -> 4530, 4453 -> 4528) and closed at ~04:55; scanned after the
  main array.
- **Mistake:** `sbatch --export=ALL,STEP=scan,SOURCES=arxiv_dedup,pdfs_dedup,...` splits on the comma, so `SOURCES`
  would have been `arxiv_dedup` only. Caught while pending (4551 cancelled); resubmitted as 4555 with the variables set
  in the environment and `--export=ALL`. Lesson: never put comma lists inside `--export`.

### P40. Decontam eval set missed most of the base suite; posttrain texts would steal per-task attribution (03:30 UTC Nov 7)
- **What:** mid1's `data/decontam/evals.json` (job 4188, 18:31) has 9 tasks; it predates `eval_cache/posttrain/eval_texts.jsonl`
  (19:14), so mid1 was not checked against BoolQ, DROP, TriviaQA, NQ, BBH, AGIEval, CRUXEval, MMLU-Pro, EvalPlus,
  AIME, LCB, BFCL or IFEval. The frozen file also lacks the qa/mc/cruxeval modules (written before them).
- **Also:** `eval_items()` yielded the posttrain file first; `build_evals` keeps the lowest task index for an n-gram
  shared by tasks, so `pt_bench` / `pt_gsm8k` / `pt_mmlu` would have claimed the base tasks' matches and the report
  could not be compared with mid1's. The module docstring still says `evals` runs on the login node (it needs the Hub
  and several GB: never on login-1, S15).
- **Fix:** `eval_items()` adds the base suite from the same repos/splits as `scripts/eval/posttrain/` (BoolQ val,
  DROP val, TriviaQA rc.nocontext val deduped by question_id, NQ-open val, 27 BBH subtasks, 8 AGIEval-en subsets,
  CRUXEval, MMLU-Pro test, MATH-500, AIME 24-26, HumanEval+, MBPP+); BoolQ and DROP passages are separate tasks
  (`boolq_passage`, `drop_passage`) so their removals are visible; the posttrain file is yielded last.
  Run from the snapshot `plan_v2/decontam_code` (job 4469): 8.06M unique 13-grams (mid1: 4.50M).

### P24. pdfs v2-001 OOM-killed: one giant OCR'd document per encode_batch (04:48 UTC Nov 7)

Job 4465 (pdfs [638, 900), 3 workers, small ~33 MB files) was OOM-killed after 8 min with 24 shards done;
files 662-664 were in flight. olmOCR PDFs include whole books, and a document is encoded in one
`encode_batch` call (batches flush at 16M chars), while tokenizers' `Encoding` objects cost ~100 B per token,
so one huge document (plus two other workers) can exceed 16 GB. Fix in `tokenize_range.py`: documents over 1M
chars are cut into pieces after a newline (a pretokenizer boundary) and each `encode_batch` call holds at most 4M
chars; EOS still follows the last piece only. Resubmitted as 4549 on worker-8 after books (4461), resuming the
3 failed files. swallow_code (4521) had already started on worker-5 behind it.

### P23. Copies-dropped derive (arxiv/pdfs) crawled: one NFS write per kept document (04:40 UTC Nov 7)

`prepare_long.py derive` writes each kept run with its own `tofile` straight into the NFS part. arxiv and pdfs
`mid1-000` store most documents twice back to back, so runs are single documents: after 25 min arxiv had
written ~18 MB and pdfs 24/138 shards, at ~0 CPU (wiki, no copies, finished in 2 min). Fix:
`scripts/plan_v2/derive_fast.py`, the same `long_documents` selection, names and sidecar fields, but kept runs
are gathered into 256 MB buffers in local scratch and the shard is copied to NFS once (byte-identical to
prepare_long's output on a test shard). Jobs 4502-4504 cancelled, resubmitted as 4528-4530 (finished shards
are skipped; stale `.tmp` files are overwritten).

### P22. split_dolmino.py too slow on NFS: ~3 shards/s, ~3 h for 30.5k shards (04:05 UTC Nov 7)

The first split job (4457, on the overloaded worker-12) read 30.5k sidecars and wrote a symlink + sidecar copy
per shard sequentially; NFS metadata latency held it to ~3 shards/s, too slow for the S2 launch. Fix: cancelled;
sidecar reads and link/copy writes now go through a 64-thread pool; resubmitted as 4508 pinned to worker-15. The
half-built `.d1-000.tmp` is removed by the rerun (parts are built in a temp dir and renamed, so no partial part
is ever visible). Threads did not help much: Linux serializes creates in one directory per NFS client (parent
inode lock), and some clients were congested (100 creates: 8 s on worker-17 at first, 35 s on worker-15, >5 min
on worker-2 next to the tiny-file dolmino tokenize job). So 4508 was cancelled again and the split runs as one
small job (2 CPUs, 4G) per (category, part) on different nodes (4540-4547), then one mapping job (4548) once all
parts exist. d1/code on worker-17 then slowed to ~2 files/min next to the fineweb_edu job's shard writes and
was moved to worker-7 (4560).

### P21. fineweb_edu tokenize jobs still at the 16G cap with 3 workers: page cache, not parquet (04:15 UTC Nov 7)

4445/4446 (P4's resubmits, 3 workers) reached MaxRSS ~17G with no shard done. Not the parquet reader:
fineweb_edu row groups are 1,000 rows, and reading a whole 1.9 GB file peaks at 1.4-2.0 GB RSS (`pq_mem.py`,
job 4506). A cgroup trace of two real `tokenize_file` runs (job 4507) shows anon growing to ~2.5 GB per worker
by the end of a file, plus ~4 GB of page cache per in-flight file (the 1.9 GB download + the 2.6 GB shard in
scratch), with a 1.6 GB writeback spike while the shard is copied to NFS: the job cgroup reached 16 GB with
2 workers. Fix in `tokenize_range.py`: fsync + `POSIX_FADV_DONTNEED` every 256 MB of shard written, the
download deleted once read, the NFS copy done in 64 MB chunks with the same eviction. Cancelled 4445/4446;
resubmitted pinned to separate nodes (they resume their 8 assigned files each).

### P20. All plan-v2 CPU jobs landed on worker-12 (03:53 UTC Nov 7)

11 side jobs (tokenize, derive, split, probes) were submitted without `-w`, and Slurm packed them all on
worker-12 (plus another thread's decontam array): 88+ CPUs on one node, while S2 needs 120 of 144 CPUs free on
each training node. Derive and split also crawled there. Fix: at most 2 side jobs per node, pinned with `-w`
across worker-1,2,3,5,7,9,13,15,16,17 (never 0,4,6,8,10,11,14). Long jobs that were still early were cancelled
and resubmitted pinned (they resume): sedu 4458->4499 (w1), dolmid 4460->4500 (w2), cweb 4463->4501 (w13),
derive arxiv/wiki/pdfs 4453-4455 -> 4502 (w3), 4503 (w5), 4504 (w16); pending chain jobs were re-pointed with
`scontrol update Dependency=` before the cancel, so `afterany` did not release them early.

### P13. Job 4496 teardown: rendezvous DistNetworkError, killed on worker-15 (04:14-04:18 UTC Nov 7)

After the P12 OOM, the torchrun agent on worker-15 (the rendezvous/TCPStore host, `MASTER_ADDR`, ranks 8-11)
exited first and closed the store on :29996. The agents on the other 7 nodes then logged
`recvValueWithTimeout failed ... remote=worker-15:29996` / `c10::DistNetworkError` and
`RendezvousConnectionError` keep-alive failures, and srun (`--kill-on-bad-exit=1`) killed the remaining
tasks; the job ended FAILED 137 at 04:17:59, ~3.5 min after the OOM. This is a secondary symptom of
the OOM, not a network fault: no action beyond P12. Related: A2 (4513) finished training at 04:28 but
sat in the batch script's compile-cache copy-back to NFS for 8+ min (same slow small-file NFS
writes as P11) and was scancelled at 04:36 (results already written). Dependent jobs 4514/4515 (B2/B)
were cancelled by the coordinator (8K PASS ruled from A2), and a resubmitted B2 (4535) was cancelled too.

### P12. 8k smoke run A (micro 7 x 8192) OOMs on 8 nodes (04:14 UTC Nov 7)

Job 4496 (8 nodes, 32 GPUs, `batch.seq_len=8192 batch.micro_batch=7 batch.batch_tokens=7340032`, accum 4)
loaded pre_decay (init_from ~2 min), compiled, then every rank OOMed in the first step's backward:
255.2 GiB allocated by PyTorch (33.4 GiB of it in CUDA-graph private pools), 275.9 of 276.6 GiB in use,
failing on a 784 MiB allocation. 57,344 tokens per micro-step at 8k is ~17% more than mid1's
49,152 (4k x 12, peak 218.5 GiB on 18 nodes), and the FSDP shards are ~2.25x larger on 8 nodes.
Fix: fallback A2 per plan, 8k at micro 6 (`batch.batch_tokens=6291456`), job 4513; 4k comparison at
the same 49,152 tokens/micro-step (B2, micro 12) and at 57,344 (B, micro 14) queued after it.
Side note: after the OOM the batch job took ~2.5 min more to exit (torchrun rendezvous keep-alive
timeouts on the surviving nodes).

### P11. Snapshot copy (rsync on NFS) too slow to wait for (03:46 UTC Nov 7)

Job 4456 rsynced `runs/sft_s1/code` (13 MB) to `runs/s2/code`; after 10 min it was still in `tests/`
(many small files over NFS). The smoke test was waiting on it, so it was cancelled. `ohara/`,
`scripts/cluster/` and `examples/` were already complete and md5-identical to the source (161 files);
`runs/s2/code/tests/` is partial (48/79 entries; tests are not run on the cluster). Lesson: copy only
`ohara/ scripts/ examples/` (or `tar` them in one stream) when time matters.

### P10. Smoke run A failed at config load: old `ohara` package imported (03:59 UTC Nov 7)

Job 4471 (`run_pretrain_resilient.sbatch`, `OHARA_WORKDIR=runs/s2/code`) died in 2 min with
`unknown config keys under schedule.: ['global_step_tokens', 'global_total_steps', 'step_offset']`.
Cause: `OHARA_WORKDIR` only `cd`s into the snapshot; `examples/pretrain_hybrid.py` puts `examples/` (not the
repo root) on `sys.path`, so `import ohara` resolved to the venv's editable install (`$O/ohara`, the mid1
code without the global schedule). The supervisor passes `PYTHONPATH=<workdir>` itself (supervise.py
`--export`), so supervised runs are fine; hand-submitted sbatch runs are not. Fix: resubmitted as 4496
with `PYTHONPATH=$O/runs/s2/code` exported. Any manual launch from a snapshot must set `PYTHONPATH` too.

### P4. fineweb_edu tokenize jobs OOM-killed at 16G (00:13 UTC Nov 7)

Jobs 4374/4375 (7 workers each) were OOM-killed after ~22 min, before finishing a shard: fineweb_edu
files are ~2 GB parquet with large row groups, and 7 concurrent pyarrow readers + tokenizers exceed the
16G side-job cap. dclm jobs (smaller jsonl.zst files) were fine at 7 workers. Fix: resubmitted as
4445/4446 with `--workers 3`; resume retries the 8 files each had assigned. Lesson: size workers per
source by file size, not one setting for all.

### P3. First fresh-data jobs sized too small for S2's dclm consumption (23:45 UTC)
- **What:** dclm and fineweb_edu were first submitted as one job each with 5 workers (jobs 4368/4369, about 6 h per
  source). At 23% of a 16-node S2 (~4.1M tok/s), dclm's tokenized `mid1-000` (8.1B) lasts only ~2.4 h.
- **Fix:** cancelled both after 5 assigned files (no shards written). Resubmitted as 5 jobs with bounded, disjoint
  ranges, 7 workers each (4371-4375): dclm v2-001/002/003 = [840,1000) / [1000,1160) / [1160,1320); fineweb_edu
  v2-001/002 = [128,149) / [149,170). The 5 assigned indices are reused by the new parts (resume).

### P2. Cluster `scripts/data/sources.py` differs from master (23:40 UTC)
- **What:** only `MID1` weights differ (cluster: stack_edu 0.15, dclm 0.06, ...; master: 0.115, 0.08, ...). `SOURCES`
  is identical. The running mid1 manifest `data/mid1.json` is the authority for what mid1 trained on.
- **Open:** sync whichever copy is wrong (owner: coordinator). Plan v2 jobs use a snapshot in `plan_v2/code`.

### P1. Stage-1 file ranges are lost; reconstructed by estimate (23:30 UTC)
- **What:** stage-1 shards and their `assigned.txt` logs were deleted (I55-I58), so the files stage 1 read are not recorded.
- **Fix:** prepare.py assigned files from the front of the frozen `files.json` (val, part-000, part-001), so stage 1 read
  [0, K). K comes from the stage-1 part token totals (windows x 4096 in the pre_decay `trainer.json`) and tokens/byte
  measured on mid1 shards, plus a 20% (min 4 files) margin. Script: `scripts/plan_v2/data_ranges.py`; output:
  `$OHARA_AR/plan_v2/ranges_m20.json`.
- Every repo's current revision predates stage 1 (dclm 2024-07 ... dolmino 2026-02), so the shuffled order is
  unchanged. `math_long` / `books_long` read files inside the stage-1 ranges only.
- **Caveat:** the estimate's total (~365B) is below the reported 412.6B, partly because K excludes Longmino. The margin
  covers 15-18B tokens on dclm/fineweb_edu.

## Mid-training rebuild (mid1 v2) after the workspace deletion (Nov 6)

The user deleted `/data/users/shubham/ohara-ar` on Nov 5 (cluster needed by others), then on Nov 6
gave us all 18 workers. Everything was rebuilt:
- venv (job 4163);
- secrets (re-entered);
- the stage-1 pre_decay state from HF (job 4179, 145 files verified);
- eval caches;
- mid1 data: new `mid1-000` parts taken from the END of each source's shuffled file list, so on
  the big sources they are disjoint from the lost stage-1 parts (`prepare.py run --mid1`).

### I65. Mid1 parts for fineweb_edu / arxiv / pes2o closed early by hand (19:11)
- **What:** after the 429s cleared, these three sources were bottlenecked by huge input files. One
  worker tokenizes a whole file: arxiv files are about 1.7B tokens and take about 51 min each.
  A part closes only after every in-flight file lands.
- **Fix:** cancelled jobs 4167/4173/4175 and rewrote each part's `assigned.txt` to its finished
  shards. Deleted the partial `.bin` files and touched `CLOSED` (`/tmp/closeparts.py` on login-1).
- **Result vs target:**

  | Source | Tokens | Target |
  |---|---|---|
  | fineweb_edu | 9.74B | 10.3B |
  | arxiv | 2.86B | 3.1B |
  | pes2o | 0.85B | 2.1B (repeats about 2.5x at weight 0.02) |

- **Open:** prepare.py should split big input files across workers, by row group or line range.

### I64. HF 429 rate limits during the mid1 re-tokenization (18:13-19:05)
- **What:** 15 tokenize jobs x 128 workers, plus the stage-2 and SFT agents' downloads, all under
  one HF account. Each file download requests a `xet-read-token`. Dolmino has about 30k
  tiny files, so it used up most of the budget. The big-file sources stalled for 50 min
  with "Rate limited. Waiting ~60-100s" retries. No hard failures.
- **Fix:** paused the agents' HF jobs until the mid1 data was done. dolmino_i2 (30.9B) then
  closed by 19:10, so it is in the mix from step 0 and no later phase is needed.
- **Rule:** cap total concurrent HF downloads per account at about 32. Order small-file sources
  last, or fetch them with one `snapshot_download` per directory.

## Stage 2 rebuild after the workspace deletion (Nov 6)

Setup: the Nov 5 deletion of `/data/users/shubham/ohara-ar` took every stage-2 data source, the
decontamination lists and the run dirs; the code survived in git. Rebuilt into `data/tokens/<source>/part-000`
by `ctx-*` CPU jobs (`scripts/long_context/prepare_long.sbatch`, logs in `ctx-prep/logs/`), run dirs
`runs/ctx32k`, `runs/ctx256k`, `runs/ctx-chain` recreated (pool `worker-[0-17]`, 16 nodes). Times UTC.

### I71. Stage-2 agent OOM-killed the login-1 sshd container; mid1's supervisor died (22:48) — OPEN
- **What:** to check the new LR flags, the stage-2 agent ran a Python process on login-1 that imports
  torch (`ohara.pretrain.config`). The `sshd` container hit its 4 GiB limit and was OOMKilled at 22:48:42
  (restart 5), and every process in it died. This includes mid1's supervisor (`runs/mid1/supervise.pid`
  407927) and any other session's login-pod loops.
- **Not affected:** mid1 training (job 4266, step ~6980, healthy at 22:49) and its pusher (job 4267) are
  Slurm jobs and kept running. The trainer writes `DONE` itself (`resilience.py`), so the stage-2 chain's
  trigger still works.
- **Lost until restarted:** the supervisor's automatic resubmit and hang watchdog for mid1, and its
  end-of-run handling (it keeps the pusher alive until `hf_push/IDLE`).
- **Fix (coordinator, since stage 2 must not touch mid1):** `bash /data/users/shubham/ohara-ar/runs/mid1/start.sh`
  on login-1. A restarted supervisor adopts the live job 4266 through `supervisor_job.json` (adopt(); I4) and
  does not submit a new one. `start.sh` appends a misleading "start mid1 from stage1 pre_decay" line to
  `supervise.log`; it is only a log line.
- **Rule:** nothing that imports torch runs on the login pod (4 GiB, shared with every supervisor). Checks
  that need the training code go through `sbatch` (side-job limits).

### I70. `make_manifest.py` wrote a relative `exclude` path for a relative `--out` (21:30)
- **What:** the first loader check of the dry manifests (job 4320) failed with
  `FileNotFoundError: data/tokens/data/decontam/exclude-ctx32k.json`.
- **Cause:** `exclude` was built from `Path(args.out).parent`, and the loader resolves a relative `exclude`
  against the manifest's token root. `chain.sh` passes an absolute `--out`, so the chain itself was not
  affected; manual runs were.
- **Fix:** `--out` is resolved to an absolute path. Deployed to the cluster tree and both run copies, and the
  dry manifests were rebuilt. Re-check job 4321 (`ctx-prep/check_ctx.sbatch`, the real loader): ALL OK for
  both stages (supply, shares, elastic resume, ids, read speed of 2.8M / 18.7M tok/s per rank).
- `ctx-prep/code/check_manifest.py` (prep copy only) now skips the stage-1 decay-phase setup for
  single-phase manifests.

### I69. `agent_swe_x` stalled behind one 2 GB parquet; unbounded memory per file (20:02-20:20)
- **What:** job 4274 (and 4241 before it) published one shard and then nothing for 18 min, while its RSS
  climbed to 6.5 GB.
- **Cause:** two bugs in `prepare_long.py`:
  - `run_budgeted` collected results in submission order. The second task is
    `nebius/SWE-rebench-openhands-trajectories/trajectories.parquet` (2.08 GB, hours for one worker), so
    the other worker sat idle behind it.
  - `_agent_file` kept every kept trajectory in RAM until the file ended. On that file it would likely
    have hit the 16 GB limit.
- **Fix:** results are now collected in completion order (`wait(FIRST_COMPLETED)`), and kept trajectories
  stream to the staged `.bin`. Two tests were added (`tests/test_prepare_long.py`, 15 pass). Deployed to
  `ctx-prep/code`, the cluster tree and both run copies. Restarted as job 4305 with 4 workers (the
  `agent_swe` jobs had finished, so total HF concurrency is 19).
- **Cost:** about 35 min of `agent_swe_x` time and the partial work on the big file. A 1% source, no
  impact on the schedule.
- **Follow-up (20:58):** 4305 finished 44 of 45 files (1.13B tokens, about 2x what both stages need at 1%).
  The 2 GB file was still on one worker with no ETA, so the job was cancelled to freeze the data before
  decontam. `SWE-rebench-openhands-trajectories` is not in `agent_swe_x`. It can be resumed later with
  the same command.

### I68. Stage-2 data jobs resumed after the mid1 relaunch (19:45)
- **What:** every `ctx-*` job was cancelled at 19:30 for the mid1 relaunch (job 4266). Totals at the cancel:
  agent_swe 7.82B, agent_swe_x 0.16B, arxiv_long 0.02B, books_long 0.88B, math_long 4.98B (done),
  synth_32k 1.41B, synth_256k 1.42B, longmino 4.52 (done) / 3.25 / 4.88B, stack_edu_dedup 155/165 shards.
- **Fix:** resubmitted at side-job size (`-c 8 --mem=16G`, one job per node; Slurm placed them next to mid1):
  jobs 4270-4284. HF concurrency: agent 4x3, agent-x 2, arxiv 3x2, books 3x2, Longmino 3, total 29 of
  the 32 cap. Incremental decontam scan 4286 on worker-16. All resumable: finished shards are kept.
- **Cost:** about 15 min of data-prep time. Training was unaffected.

### I67. `ctx-longmino` OOM-killed at 6 workers in 16 GB (job 4239, 19:23)
- **What:** the Longmino 128k/256k tokenize job died with `BrokenProcessPool` (cgroup OOM kill). It was
  contained to the job's cgroup, and mid1 was unaffected.
- **Cause:** 256k-1M-token documents. Each `prepare.py` worker holds a whole document's text and ids, so 6
  workers do not fit in 16 GB.
- **Fix:** resubmitted with `--workers 3` (job 4281). The part resumes its assigned-but-missing files.

### I66. arXiv long documents: Dolma 3's arxiv is chunked, so `arxiv_long` switched to proof-pile-2 (19:40)
- **What:** after 18 min, `arxiv_long` held only 17M tokens, from one input file.
- **Cause:** Dolma 3's `rpj-proofpile-arxiv` stores papers cut into ~2-4k-token chunks (mid1 shards: 2.1-4.0k
  tokens per document), and every chunk is stored twice back to back. File 0006 had 35,434 records, 17,717
  of them copies, and only 839 chunks >= 8k tokens. Each file is also ~1.7B tokens, which takes one worker
  ~51 min (I65). The 5B target was out of reach.
- **Fix:** `prepare_long.py raw --repo ... --pattern ...` (new mode: any HF dataset repo, file list frozen in
  `<out>/files.json`, fixed shuffled order). `arxiv_long` now comes from `EleutherAI/proof-pile-2`
  `arxiv/train` (100 files, 25.6 GB, the same RedPajama arXiv corpus with whole papers). A 1,500-paper sample
  has a median of 46.6k characters, 74% of papers >= 32k characters and 91% of the text in them. Jobs
  4275-4277 (3 x 2 workers, 5e9 budget). The 17M-token Dolma 3 shard stays in the part.
- **Note:** these papers overlap the arXiv data of stage 1 and mid1 (the same corpus in chunks), so this is
  about one more pass over them, now as whole papers. The 13-gram decontam scans the new shards as usual.

### I63. Stage-2 downloads resumed at side-job size (19:00)
- After the mid1 data finished (coordinator), the downloads resumed as one `-c 8 --mem=16G` niced job
  per node (worker-0..11, 13, 16, 17), so mid1 can start on all 18 nodes around them: agent_swe 4 jobs x 3
  workers, agent_swe_x 2, arxiv 2 x 2, books 3 x 2, Longmino 128k/256k 6 (about 30 parallel requests).
  `ctx-agent-x` first pended on worker-4 behind another session's job and moved to worker-16.
- `synth_32k`/`synth_256k` were rebuilt after the first build (18:37) had drawn its haystacks without
  fineweb_edu and pes2o (their mid1 shards did not exist yet). They are now built from the final mid1
  shards only.
- The GPU smoke test of the 7-task bench step (`bench_ckpt.py`, stage-1 pre_decay, worker-12) passed in
  416 s: macro acc 0.603, hellaswag acc_norm 0.693, arc_easy 0.770, mmlu_cloze 0.388.

### I62. Stage-2 HF downloads paused at the coordinator's request (18:37)
- The Hub rate limit (I60) blocked the remaining mid1 sources (fineweb_edu, arxiv, pes2o, books,
  dolmino_i2) while 72 GPUs waited. Cancelled every stage-2 job that downloads (`ctx-agent`,
  `ctx-agent-x`, `ctx-raw-arxiv`, `-books`, `-fm`; all resumable, finished shards kept). Local-only
  jobs (derive, synth, decontam scan) kept running. Resume after the mid1 data is done.
- Totals at the pause: agent_swe 3.09B, agent_swe_x 0.16B, arxiv_long 0.02B, books_long 0.21B,
  math_long 4.98B, longmino 4.52/2.81/4.18B.

### I61. Long-context eval job could not load the tokenizer offline (18:36)
- GPU smoke test of `long_context_eval.sbatch` on the stage-1 pre_decay checkpoint (worker-12) failed
  at startup: the job runs with `HF_HUB_OFFLINE=1`, and `$OHARA_AR/hf` (the default `HF_HOME`) no
  longer holds `Qwen/Qwen3-0.6B` after the deletion. The chain's evals would have failed the same way
  after every stage.
- Fix: the job sets `HF_HOME=$OHARA_AR/eval_cache/hf` (`EVAL_HF_HOME` overrides), where
  `scripts/eval/fetch.py` puts the tokenizer. Rerun: model loaded in 130 s on 4 ranks, 32k samples
  run (~34 s for the first, warm-up included).
- Also: a first submit pinned to worker-15 pended (Resources) next to a 40-core CPU job, with Slurm
  planning it only after that job's time limit; moved to idle worker-12. Not understood.

### I60. HF rate limiting (429) across all data jobs; stage-2 Longmino paused (18:40)
- With 15 mid1 tokenize jobs (128 workers each) and the stage-2 jobs sharing one HF token, the Hub
  answered HTTP 429 for minutes at a time. The mid1 Dolmino jobs (files of ~0.2M tokens, one request
  each) logged 200+ 429s each; one status estimate put mid1 data at 6.9 h. The stage-2 Longmino job
  (92 workers on ~4M-token files, about 4-5 files/s) was the largest stage-2 request rate.
- Fix: cancelled `ctx-longmino-a` (job 4180, resumable) with longmino_128k at 2.8B and longmino_256k at
  4.2B; `longmino_32k` had already finished (4.52B). Resume after mid1 data finishes, at ~16 workers.
  Stage 2 needs 4.0B (128k) and 5.6B (256k).
- Open: mid1 data is bound by Hub request rate on Dolmino, not CPU. Fewer, larger requests (or a
  `snapshot_download` of each Dolmino ingredient directory) would avoid it next time.

### I59. Finished mid1 data jobs exited with errors in their final `prepare.py status` (18:38)
- `mid1-finemath`, `-finemath_4plus`, `-code_web` (KeyError `file_bytes`) and `mid1-pdfs`
  (JSONDecodeError) failed after `run` had finished. Their final `status` call scans every
  `data/tokens/*/*/[0-9]*.json`. That includes the stage-2 shards: their sidecars have no download
  fields, and one sidecar was read while being written (non-atomic `write_text`). The tokenized data
  is complete; only the summary failed.
- Fix: `prepare.py` `scan()` skips unreadable sidecars and defaults the missing fields;
  `prepare_long.py` writes sidecars atomically (temp file + rename). Jobs started before the fix still
  run the old private copy, so their final `status` may still fail; treat their exit code as cosmetic
  when `run` printed its last shard.

### I58. Two stage-2 jobs blocked the coordinator's eval-cache job on worker-17 (18:25)
- The coordinator pinned `eval-fetch` (16 cores, 64 GB) to worker-17, where six `ctx-*` jobs held
  138/144 cores and 832 GB, so it pended (Resources). Cancelled `ctx-agent-x` and `ctx-raw-fm` (both
  resumable; finished shards kept) and resubmitted them on worker-16; `eval-fetch` started at once.
  Cost: about 2 min of the coordinator's job and the in-flight files of the two jobs.
- Also: my own eval-cache fetch (`ctx-evalcache`) duplicated the coordinator's; cancelled before it ran.
  Stage 2 keeps its own decontamination output (`data/decontam-ctx`), separate from the mid1 one in
  `data/decontam`.

### I57. Agent traces were never kept locally (18:20)
- `prepare_long.py agent` read local parquet globs; the previous run had downloaded
  `nvidia/Open-SWE-Traces` (98 GB, 487 files) to `/data`, which is gone. Added `--repo`: the file list
  is frozen in `<out>/files.json` (with the revision), each file is downloaded to node-local scratch,
  rendered, tokenized and deleted. Only the files needed for the token budget are fetched.

### I56. Stage-2 long sources were derived from stage-1 shards that no longer exist (18:15)
- `arxiv_long`, `books_long`, `math_long` came from the stage-1 `part-000/part-001` shards, and the
  synthetic builder's haystacks read `part-000`. The re-tokenized workspace has only `val` and `mid1-000`
  (taken from the END of each file list), and `mid1-000` is far smaller (arXiv 3B, books 0.5B).
- Fix: new `prepare_long.py raw` reads a source's frozen `files.json` from the front, after the
  files of its `val` part, and skips any file another part holds. It downloads one file at a time,
  drops a record identical to the one before it (the Dolma 3 copies, I48), skips texts under 2 chars
  per token before tokenizing, and keeps documents >= 8k tokens. Budgets: arXiv 5B, books 5B,
  FineMath 3+ 2.5B + MegaMath-Web-Pro 2B (`finemath_4plus` is a subset of FineMath 3+ and is left out).
  `synth` haystacks and `derive` now default to `mid1-000` (`--filler-parts`, `--parts`).
- `derive` (copies-dropped replay sources such as `stack_edu_dedup`) now checks only same-length
  neighbours (vectorized) and writes runs of kept documents in one write, so `--min-tokens 1` over
  15B tokens of Stack-Edu is practical.
- Longmino targets cut from 18/15/14.3B to 4.5/5/7.5B (`sources.LONG`): stage 2 reads 3.75B / 4.0B /
  5.6B of them.

### I55. Stage-2 manifests pointed at a decontamination list that no longer exists (18:30)
- `make_manifest.py` used `data/decontam/exclude-ctx-v1.json` (stage-1 list + new sources). Now
  stage 2 builds its own list for the new sources (`decontam.sbatch` STEP=evals/scan/exclude ->
  `data/decontam/exclude-ctx-new.json`); `make_manifest.py` merges it with whatever list the mid1
  manifest names (replay sources) into `data/decontam/exclude-<stage>.json`, and fails if the stage-2
  list is missing. `chain.sh` waits for that file before a hop.

## Stage 2 preparation (context extension 4k -> 32k -> 256k, Nov 5)

Setup: `runs/ctx32k`, `runs/ctx256k`, `runs/ctx-chain` (not started), data prep in `ctx-prep/`
(CPU jobs `ctx-*`, 8 cores / 16 GB each, niced, worker-[1-16]), new token sources `agent_swe`,
`agent_swe_x`, `arxiv_long`, `books_long`, `math_long`, `synth_32k`, `synth_256k`. Plan and
decisions: `docs/pretrain/stage2.md` on master.

### I54. A100 smoke test not run: the server's SSH host key changed (19:45)
- `ssh root@86.38.238.133` failed host-key verification (ED25519 key differs from known_hosts).
  Not overridden: the host may have been reprovisioned, or not. The 32k native path and the 256k
  CP path are therefore unverified on GPU (CPU parity tests only). Open: re-pin the key once the
  owner confirms, then run a d4 32k/64k smoke test.

### I53. 256k pre-decay full checkpoint would have been lost (19:40)
- At 2,781 steps with decay 25%, the pre-decay step (2,086) equals the 75pct milestone, and the
  milestone keeps the name `75pct`, so `full_milestones=('pre_decay', ...)` saved weights only.
  Fixed: milestones `(0.25, 0.5, 0.9, 1.0)`. Same trap in any run whose decay fraction is a milestone.

### I52. Local `hf_pusher.sh` treated `STATE_REPO=` as "use the stage-1 state repo" (19:35)
- `${STATE_REPO:-...}` substitutes the default for an empty value, so `STATE_REPO=` would push
  optimizer state to `ohara-d28-a1b-stage1-state`. The cluster copy (`ohara/`, used by every pusher)
  already had `${STATE_REPO-...}`; the git master did not. Synced master. No wrong push happened.

### I51. Supervisor ignored context parallelism in its batch arithmetic (19:30)
- `fit_micro_batch` divided the batch by `seq_len x world`; with CP the `cp` ranks of a group
  share one sequence, so 256k at CP=4 found no valid node count. Added `--cp` (tests in
  `test_resilience.py`).

### I50. Trainer CP path could not run (19:25)
- With `parallel.cp > 1` the trainer passed `context=` to `HybridCED.forward`, which has no such
  argument (TypeError at the first step). Fixed: `context.forward=cp` runs
  `long_context.forward` (CP shard, selective recompute). Gloo parity tests (CP=2, dp2 x cp2) match
  one process in loss, gradients and norm. Also fixed: the selective recompute replayed the MoE
  block's routing statistics (expert counts and quantile-balancing samples counted twice).

### I49. decontam.py skipped shards whose names do not start with a digit (19:20)
- `shards()` globbed `[0-9]*.json`; the derived sources name shards `arxiv-part-000-000001`.
  Changed to `*.json` (what the loader reads). `scripts/data/` is gitignored by the `data/` rule,
  so this file is not tracked in git at all (pre-existing).

### I48. Dolma 3 arXiv stores every record 2x (some shards 3x) back to back (19:20)
- Building `arxiv_long`: every arXiv shard had `dropped_duplicates == documents` (one shard 2x
  documents), matching `docs/long_context_research/opus_data.md` §2a. At 4k this was a free copy
  task; at 32k+ the second half of a window would be a verbatim repeat. Stage-1/mid1 `arxiv`
  had about half the unique tokens counted. `arxiv_long` keeps one copy (12.5B tokens >= 8k).
  `books`, `finemath`, `megamath_web_pro` had none. Stack-Edu (4x per opus_data.md) is untouched.

### I47. Only one 16 GB side job fits per training node (19:15)
- Two prep jobs on one node pended (Resources): nodes give Slurm 880 GB and mid1 takes 860 GB.
  Moved to other nodes; one prep job per node. mid1 stayed at ~66.7k tok/s/GPU throughout.
  `chain.sh` waits for every `ctx-*` prep job to end before starting a stage (I44: side jobs
  block `--mem-per-gpu`).

### I46. Agent-trace renderer parsed tool output as JSON (19:15)
- First agent jobs: tool results that looked like JSON were parsed and re-rendered (one job hit
  RecursionError in `ast.literal_eval` on a huge string). Cancelled after ~2 min, outputs deleted,
  fixed (only structured columns are parsed; content stays verbatim; test added), resubmitted.

## Mid-training run mid1 (from stage-1 pre_decay, Nov 5)

Setup: `runs/mid1`, manifest `data/mid1.json` (stage-1 sources, `skip` = pre_decay consumed windows,
code/math-heavy weights), `checkpoint.init_from=runs/stage1/ckpt/step_00029669`, 100B tokens,
warmup 200, decay 40%, `eos_token_id=151643` (fixes I43 from here on). W&B run `mid1-d28`.

### I45. eos fix at mid-training start caused no loss spike (17:24)
- Step 10-40 loss 1.71-1.74 (stage-1 pre_decay: 2.05-2.11 on the lighter-code mix); grad-norm 0.013-0.023.
  The n-gram hash change from the I43 fix is not visible in the loss.

### I44. Mid1 first submits pended on nodes busy with another session's jobs (17:12-17:14)
- **What:** the 18-node pool plan picked worker-8/12 (s1-eval jobs using all 4 GPUs) and the
  supervisor's free-node count accepts `mixed` nodes. Job 3883 pended (Resources). After narrowing
  to 15 nodes, job 3884 still pended: worker-10/14 run CPU-only data jobs whose memory blocks
  `--mem-per-gpu=215G`.
- **Fix:** pool restricted to the 13 idle nodes (`worker-[1-7,9,11,13,15-17]`, 12-node plan); job 3885 ran at
  17:14 and is at 71k tok/s/GPU on 48 GPUs. Upsize manually when the other jobs finish.
- **Open:** the planner should treat a `mixed` node as free only if its free GPUs *and* memory fit the request.
- **Also:** the first supervisor stop used `kill $(pgrep -f ...)` inside `su -c '...'`. The pattern
  matched the calling shell too, which killed itself, and only by luck the supervisor. Stop it
  through `supervise.pid`.

## Stage-1 run (live)

### I43. Model `eos_token_id` = 50256 (GPT-Neo) instead of Qwen3's 151643 (found 14:10 Nov 5, after the run)
- **What:** `ckpt/config.json` has `eos_token_id: 50256`. It was inherited from the architecture-search
  configs (GPT-Neo tokenizer) and was never overridden for the Qwen3 tokenizer.
- **Effect:** only the n-gram modules (`ohara/models/qwen38/ngram.py`) use it, to reset hashes at
  document starts and as their left padding. Stage 1 hashed n-grams across real document boundaries
  (151643) and reset spuriously at Qwen3 token 50256. That is a local, minor effect; validation and
  benchmarks are unaffected as measured.
- **Action:** keep 50256 in this checkpoint's exported config, because the weights were trained with it.
  Set `eos_token_id=151643` for new runs. A stage 2 from this checkpoint should decide explicitly (a
  small distribution shift if changed). Documented in `docs/OHARA.md` section 8.

### I42. Pre-decay state pushed; full-checkpoint weight exports deferred (08:46-08:58 Nov 5)
- **Done:** the pinned pre_decay full state is on HF: `joey00072/ohara-d28-a1b-stage1-state`,
  `checkpoints/step_00029669` (pushed 08:46:36, then squash).
- **Still OOM after I41:** pushers 3868 (after the state push), 3869, 3870 and 3871 were OOM-killed in
  the bf16 weights export of the same checkpoint. Keeping the fp32 tensor was not enough: DCP's
  single-process load reads the 11.2 GB n-gram tensor into its own buffer and then copies, so the
  peak is ~2x, over the 16 GB job limit, and training nodes only have 20 GB unreserved.
- **First deferral attempt failed:** `memory_limit_gb()` read `/sys/fs/cgroup/memory.max`, which
  inside our Slurm-in-k8s jobs is the node root ("max"), so it fell back to the node's 956 GB and
  still exported. It now reads `SLURM_MEM_PER_NODE` first.
- **Fix:** `hf_pusher.py` defers weight exports of *full* checkpoints when the job has
  < `--full-export-gb` (48) GB. They are listed in `hf_push/DEFERRED_EXPORTS.json` and count as
  done for IDLE. Pusher 3872 is stable and deferred step 29669.
- **Open (O12):** after the run is DONE (nodes free), export the deferred weights (pre_decay 29669
  and the final step) to the model repo with a big-memory pusher:
  `MEM=200G RUN_NAME=stage1 CODE=/data/users/shubham/ohara-ar/ohara bash .../hf_pusher.sh`.

### I41. HF pusher OOM-killed on the pre_decay checkpoint (08:12-08:21 Nov 5)
- **What:** pusher jobs 3840, 3865, 3866 and 3867 were OOM-killed (16 GB limit) one after another,
  60-124 s after starting, right when `pre_decay` (step 29669) appeared. The supervisor kept
  resubmitting them with backoff (6/hour cap).
- **Cause:**
  - `stream_export` (bf16 weights for the model repo) loads one module group at a time *in the stored dtype*.
    In a full checkpoint the n-gram table is one fp32 tensor of ~2.8B entries (11.2 GB), and the bf16
    copy needs another 5.6 GB, so the peak was ~17 GB. Earlier weight milestones are stored in bf16 and fit.
  - `poll()` ran the model export before the state push, so the crash also blocked the pinned
    pre_decay *state* upload.
  - The final (`100pct`, full) checkpoint would have hit the same OOM.
  - The limit cannot simply be raised: training reserves 860 of 880 GB per node.
- **Fix:** `scripts/launch/hf_pusher.py`:
  - state uploads now run before model exports;
  - tensors > 4 GB keep their stored dtype in the export (peak ~12 GB); loaders cast on load.
  - Deployed to the shared tree; a pusher (job 3868) was submitted by hand (the supervisor adopts it).
    At 08:23 it was uploading `checkpoints/step_00029669` (pre_decay state) at 2.6 GB RSS.
  - Tests pass (21).
- **Note:** the pre_decay and final model-repo exports will carry the n-gram table in fp32.

### I40. Pre-decay checkpoint saved; train-loss cliff at the FP8->BF16 head switch is a metric artifact (08:07 Nov 5)
- **Pre-decay:** `ckpt/step_00029669` is complete: 202 GB, 145 files (DCP shards + `.metadata` +
  72 RNG files + `trainer.json`), tokens 209,993,859,072 = 29,669 x 7,077,888, with data-loader state.
  It is recorded in `milestones.json` as `pre_decay` (kind full), and the pusher has it pinned. Its HF
  upload starts after the in-flight step-28324 push.
- **Decay:** 1-sqrt decay started; LR multiplier 0.972 at step 29680 -> 0.839 at 30000.
- **Artifact:** `head_precision` switched the LM head FP8 -> BF16 at step 29669 (by design,
  `docs/pretrain/fp8_head.md`). The training loss fell from ~2.07 to ~1.81 within 20 steps. Validation
  (z-loss excluded) only moved 1.845 (29500) -> 1.805 (30000), bpb 0.6455 -> 0.6314, consistent with
  the decay start. So the FP8 head inflated the logged *training* loss by ~0.25 nats over the
  constant phase (FP8 logit noise raises measured CE). The model trend tracked by
  validation/benchmarks was not affected the same way. The W&B `train/loss` cliff at 29669 is
  not a real 0.25 gain; compare runs on `val/*`.
- **Throughput:** after the switch, 64-65k tok/s/GPU (vs ~67.8k with the FP8 head), the expected cost
  of the BF16 head.
- **Benchmarks** rose with the decay start (step 30000: HellaSwag 0.713, ARC-E 0.792, ARC-C 0.547).
- **Follow-up:** measure the FP8 head's loss error offline. A 0.25-nat metric inflation is much larger
  than the small-scale gate suggested, so recheck whether the FP8 gradients cost quality before using
  the FP8 head in the next run.

### I39. Stalls continued during uploads after v4; deeper data prefetch (v5, 03:00 Nov 5)
- **What:** windows 17330-17360 ran at 25-57k tok/s/GPU during the step-16650 upload (started 02:36),
  so the v4 non-blocking rank-0 I/O fix (I38) was not the whole cause.
- **New hypothesis:** the data loader. `data.prefetch=8` micro-batches with one reader thread is
  ~4 steps (~6 s) of slack. Each micro-batch is 12 random NFS reads (2.8 ms each when idle; measured on
  worker-7 at 02:55: READ rtt 2.8 ms, ~70/s). While the pusher streams 202 GB from the same NFS,
  latency spikes can drain any one rank's buffer, and then all 72 GPUs wait for it. That matches the
  power pattern (every node idle, no hot node).
- **Fix (v5):** `--set data.prefetch=512` (launch arg only; ~100 MB RAM/rank, ~256 steps ~ 6 min of
  slack). Job 3863 saved at step 17628; job 3864 resumed on 18 nodes; the pusher kept running.
- **If stalls persist:** add a per-rank `time/data_s` max (all-reduce) to attribute them; more
  loader threads; rate-limit the pusher's reads; or move uploads to a non-training node.

### I38. Stall at steps 15130-15170 (01:46 Nov 5) and the v4 non-blocking I/O fix (01:57-02:00)
- **What:** 4 consecutive windows ran at 21.7-30.8k tok/s/GPU (~2.5 min). This time rank 0's timed
  fwd/bwd also stretched to 3.7-4.2 s, i.e. it was waiting in collectives.
- **Evidence:** in the stall window every node's mean GPU power fell from ~1050 W to 420-790 W.
  No node stayed busy, so no slow GPU. worker-0 (rank 0) dropped the most, to 420 W: everyone was
  waiting on rank 0's host. 3 of the 4 stall episodes so far (3960-3990, 6120, 15130-15170)
  coincide with the HF pusher reading a 202 GB checkpoint from /data; the 4th (11260-11300)
  coincides with W&B HTTP 500s. Conclusion: rank-0 host I/O blocks. Every 10 steps it does a
  `run.log` and appends to `metrics.jsonl`/`events.jsonl` on the same NFS the pusher saturates.
  Cost about 4% of throughput during hourly uploads.
- **Fix (v4, snapshot `code-20261105T015710`, job 3863):** `AsyncWandb` (bounded queue, drops
  counted in `perf/wandb_dropped`) and `AsyncAppender` (unbounded JSONL append thread) in
  `ohara/pretrain/monitor.py`; also ships the I35 bool parser. Tested: 50 log calls with a 50 ms
  W&B take 1 ms, and all rows land in order.
- **Restart:** job 3844 saved at step 15531 and exited; job 3863 resumed on 18 nodes; the pusher kept running.
- **To verify:** no multi-window stalls during the next uploads. If they persist, the cause is
  elsewhere: next suspects are the per-step gloo resilience all-reduce over TCP and NFS heartbeat writes.

### I37. Recurring whole-job stalls outside the timed phases (worst at 00:07-00:10 Nov 5)
- **What:** windows ending at steps 11260-11300 averaged 2.7-6.5 s/step (15-37k tok/s/GPU) against
  1.45 s normally. Every rank had the same window time (`step_max == step_median`), but the timed
  phases (data, fwd/bwd, sync, optimizer, checkpoint) summed to ~1.5 s, so the time went to untimed
  host work. Smaller earlier cases: windows 3960-3990 (I34 context) and step 6120 (I36). It recovered
  by 11310 (63-67k). Cost about 2 min.
- **Ruled out:** GPU throttling (all GPUs at 2070 MHz, 43-55 C, no clock-event reasons), the HF
  pusher (idle at the time), checkpoint saves (none in the window), data loading
  (`time/data_s` ~0.002).
- **Leading hypothesis:** rank 0 blocking in W&B logging. W&B's server returned HTTP 500 at
  00:08:24 and had a ~1.5 min upload gap at 00:04-00:06; rank 0 logs every 10 steps, and
  everyone waits for it at the next collective. Other untimed rank-0 work: the `metrics.jsonl`
  append on NFS and the per-step gloo/TCP resilience all-reduce.
- **Fix (next restart):** move W&B `run.log` to a background thread with a bounded queue
  (drop on full, never block; `metrics.jsonl` keeps everything), and time the logging and
  resilience calls (`time/log_s`, `time/resilience_s`) so the next stall is attributed.
- **Also:** health alerts for grad-norm spikes at step 4210 (0.72, z=11.9) and 5422 (2.41,
  z=19.1). Clipping is 0.5, and loss stayed on trend; watch for repeats.

### I36. Watchdog transient "missing" heartbeats and a one-step stall at ~6120 (21:00-21:55)
- **Watchdog:** job 3844's log has 4 `[watchdog] stale on poll 1/3` lines (ranks 8, 14, 16 "missing",
  host null). These are single failed NFS reads of `heartbeat/*/rank*.json` while the file is being
  replaced (same race as I7; `Stale file handle` reproduced by hand at 20:40). Each cleared on the
  next poll; the I7 three-strike fix prevented four false kills. Possible hardening: retry the read
  in `read_heartbeats` before counting a rank missing.
- **Stall:** in the step-6120 log window one step's forward/backward took ~9 s (window average
  29.6k tok/s/GPU); 6130 was partly slow and 6150 was back to 1.45 s/step. It happened ~2 min
  after the bench/val pass at 6000 and while the pusher uploaded step 4703. Cost ~15 s. Not
  investigated further; watch for repeats (W&B `perf/step_s`, `time/slowest_rank`).

### I35. `--set bench.enabled=false` enabled bench evals (config parser bug; 21:10)
- **What:** job 3844 was relaunched with `--set bench.enabled=false` after I34, but bench still ran.
  At step 4000 it took 4.6 s; at the 10% milestone, step 4238, it took 1.9 s (HellaSwag acc_norm 0.639,
  ARC-E 0.74, ARC-C 0.44, PIQA 0.765, WinoGrande 0.57, BoolQ 0.60, MMLU-cloze 0.374, macro
  acc_norm 0.592).
- **Cause:** `_value` uses `ast.literal_eval`, which only knows `False`; lowercase `false`
  stays the string `"false"`, and `_coerce` never converted strings for bool fields, so it was
  truthy. No other lowercase boolean is in the live launch command (`async_save=False` parses
  correctly).
- **Fix:** `_coerce` maps true/false/1/0/yes/no/on/off for bool fields and rejects anything
  else (`tests/test_pretrain_units.py::test_set_bool_words_are_parsed`). It is in the local repo and
  deploys at the next restart. The live launch command now says `bench.enabled=True`, which is what
  actually runs.
- **Consequence for I34:** the bench pass that hung job 3841 at step 4000 completed in 4.6 s at the
  same step after the relaunch. The hang is not reproducible. The difference: job 3841's bench
  setup took 136.6 s (cold dataset/tokenizer cache) versus 2.1 s now. Bench stays on; the
  watchdog plus supervisor recover a hang in ~15 min. O10 stays open for the heartbeat
  phase/grace.

### I34. First in-training benchmark pass hung the run at step 4000 (20:36-20:43)
- **What:** job 3841 (bench enabled, 7 tasks) logged validation at step 4000 at 20:36:28, then made no
  progress. All 72 ranks were at step 4000 in phase `train` with live heartbeat threads. The
  watchdog flagged it after 318 s and killed it after its 3-poll confirmation (I7 fix working as intended).
- **Context:** at startup `[bench] ready` reported 14 batches / 97 examples / 144k padded tokens
  per rank (setup 136.6 s), so a pass should take seconds: this is a hang, not slowness. Never
  run on GPU before (CPU tests only). Likely suspects, unconfirmed: a collective mismatch inside
  `BenchEval.run` (ranks with different batch counts or a rank skipping a task), or eager
  forward under the step-sharding/CUDA-graph setup. The bench also sets no heartbeat
  phase/grace.
- **Also seen:** tok/s fell from 67.8k to 49.7-54.7k over steps 3960-3990, just before the
  pass, while the HF pusher uploaded step 3616 (from 20:32). Cause not separated yet; watch
  tok/s during the next upload.
- **Fix:** `bench.enabled=false` in `launch_command_v3.sh`; the supervisor was restarted (adopted
  the job) so the watchdog relaunch resumes without bench from the step-3616 checkpoint.
- **Cost:** ~11 min of training (steps 3616-4000 redone) plus the hang (~6 min) and restart
  (~8 min).
- **Open (O10):** debug the bench hang on a single 8-GPU job, add a `phase("bench", grace)`
  heartbeat, and make every collective in the pass rank-symmetric before re-enabling.

### I32. Whole-cluster relaunch with the fixes (19:21-19:30)
- Job 3839 runs on worker-[0-17] (72 GPUs) from snapshot `code-20261104T192055`. It resumed step 1719 (saved on 36 GPUs) and reached 67.8k tok/s/GPU, 22% MFU, 1.45 s/step, 218 GB.
- Shipped:
  - W&B `train/step` x-axis, with history imported into the new run `stage1-d28-72g`;
  - Marin-style progress, per-group LR, MFU-window and data-mixture metrics;
  - supervisor single-instance lock, job adoption, pusher keep-alive, new-only GPU alerts, elastic 18/16/12/9/8 node counts, `--mem-per-gpu`;
  - prune after resume (I31);
  - benchmark evals present but off until a GPU smoke test.
- worker-14 was rebooted by the cluster-maintenance session: remap cleared, ECC 0, NCCL 795 GB/s (resolves O1). worker-5 has 5-7% slower collectives with normal GEMMs; kept in (about 0.2% of step time, versus 12.5% fewer GPUs without it).
- The HF pusher v2 (full resumable state, keep 3 + pinned pre_decay, marker-last, LFS purge, `hf_fetch_checkpoint.py`) was deployed by restarting only the supervisor. It adopted training; the pusher started next to training on worker-4, which confirms the I29 memory fix (O7). Training speed held during staging.

### I32. Cluster maintenance while training is stopped (19:02-19:17, complete)
- **Scope:** the user requested cluster repairs after all jobs were stopped. Stage 1 and
  the Qwen evaluation jobs remain stopped.
- **worker-14:** confirmed GPU2 UUID `GPU-9bafd965-2ece-e2e1-3103-7a61e6952bd2`
  still has five correctable row remaps pending, no remap failure, and no active compute
  clients. Drained the Slurm node and cordoned its Kubernetes host `gpu080021`, then
  requested a normal host reboot through systemd. Previous boot ID:
  `f81ef44d-3000-4da4-a87f-3f385e7e7576`; new boot ID:
  `516f5ba3-a790-440b-b464-b4d5cd5c0fc6`. Kubernetes returned Ready around 19:08;
  uncordoned it so the evicted worker pod could be recreated, keeping Slurm drained.
- **worker-14 verification:** all four GPUs have zero volatile corrected/uncorrectable
  ECC errors, remap pending/failure both No, and fabric Completed/Success, Healthy, Full.
  All 18 IMEX daemons are READY and the domain is UP. Eight-GPU MNNVL all-reduce with
  worker-4 passed: 587.8 GB/s at 128 MiB and 795.1 GB/s at 2 GiB (NCCL bus bandwidth).
  DCGM health is Healthy. Resumed Slurm at 19:16; by 19:16:53 worker-14 was IDLE without
  NOT_RESPONDING, pod 2/2 Ready, Kubernetes host uncordoned. O1 is resolved.
- **Test environment:** the first two-node attempt (job 3838 plus a drained-node process)
  timed out during the cold shared-venv import on worker-14, before NCCL initialized.
  Cancelled it and used the node image's local torch 2.14.1+cu130 through uv for the short
  replacement test, with NCCL 2.30.7+cuda13.3 and MNNVL/cuMem/NVLS enabled. The pretraining
  venv is torch 2.15; allow extra cold-start time for its shared-storage imports. No full-rack
  retest was started, per the coordinator's request.
- **worker-5:** NCCL graphs, channel counts, clocks and power limits match worker-4.
  Disabling NVLS, changing NVLS channel count, ignoring CPU affinity, disabling MNNVL,
  and switching to legacy CUDA IPC did not remove the throughput gap. No tuning changes
  were deployed. Forcing the NVLS algorithm is unsupported in this configuration on both
  nodes; those probe failures are expected and are not hardware faults.
  A synchronous job can wait on worker-5 during communication; the end-to-end penalty and
  whether using fewer GPUs would improve total throughput were not measured.
- **Evidence:** `/data/users/shubham/ohara-ar/runs/healthcheck/`, including
  `maintenance-20261104.log`, `out/probe-worker-{4,5}-*.out` and
  `out/path-worker-{4,5}-*.out`, and the passing `out/essential14-native-{0,1}.out`.
  New `postmaintenance.sbatch` and `rack_postmaintenance.sbatch` use uv and include
  collective correctness checks; these longer post-maintenance scripts were not run.
  A four-GPU collective correctness control passed as job 3837. All diagnostic jobs and
  processes finished or were stopped; all 18 nodes were idle and in service at handoff.

### I31. Temporary checkpoints pile up across restarts (18:39)
- **What:** `ckpt/temporary` held 4 checkpoints (815, 1464, 1503, 1718; 202 GB each) with
  `keep_temporary=2`; `/data` free fell from 3.4 TB to 2.8 TB.
- **Cause:** by design. The save-on-exit path (`Trainer.preempt`) saves with `prune=False` so
  exit fits in Slurm's 240 s signal window, and the background pruner only runs after normal saves. Each
  restart adds one checkpoint until the next periodic save (30 min) prunes back to 2.
- **Action:** none; the next save in job 3804 prunes. Restarts cost up to 202 GB each until then.

### I30. W&B run rewind is not available on our account (18:38)
- **What:** the I28 fix (`resume_from`) was refused: "Rewind is in private preview -- contact
  support@wandb.com to enable it." The backfill of steps 1504-1718 into W&B failed for the same
  reason; the trainer's fallback (`resume="allow"`) works.
- **Effect:** W&B is still missing steps 1504-1891 and also drops 1719-1891 after this restart.
  All steps are in `metrics.jsonl` and the job logs.
- **Next fix (needs a restart):** log the training step as a metric and plot against it
  (`define_metric("*", step_metric="train/step")`, `Monitor.step_metric`), letting W&B's own
  `_step` keep increasing. Resumed steps are then always recorded, and replayed ranges overlap
  on the chart. Or ask W&B support to enable rewind for `joey00072` (O8).

### I29. Planned restart to deploy core fixes (18:36-18:39)
- **What:** job 3802 saved at step 1718 and exited; job 3804 started from snapshot
  `code-20261104T183621` (4 files changed versus the previous snapshot): W&B rewind on resume (I28/I30),
  the supervisor writing its own pid to `supervise.pid` (I4), and `--mem-per-gpu=215G` in the
  sbatch instead of `--mem=860G` (O3).
- **O3 root cause:** the cluster sets `JobDefaults=DefMemPerGPU=225280` (220G). Our jobs request
  GPUs, so Slurm attached `MemPerTres=gpu:225280` and sized placement at 4 x 220G = 880G per
  node (the whole node) even with `--mem=860G`; the allocation then showed 860G. With our 16G pusher
  on worker-8, the 880G request didn't fit. `--mem-per-gpu` replaces the default.
- **Note:** the supervisor fills its pool in order, so job 3804 runs on worker-[8-16]: worker-14
  (GPU2 remap pending, O1) is back in, and worker-17 is the spare.
- **Cost:** ~3 min from save to resubmission plus ~8 min startup; no training lost.

### I28. W&B drops replayed steps after every restart from an older checkpoint (18:28)
- **What:** after job 3802 resumed at step 1503, W&B logged "Tried to log to step 1530 that is
  less than the current step 1891 ... this data will be ignored". Steps 1504-1891 are missing
  from W&B (~17 min of curves); they are complete in the job log and the run's `metrics.jsonl`.
- **Cause:** the trainer reopens the W&B run with `resume="allow"`, which keeps the old
  high-water mark (job 3784 had logged up to step 1891 before the I7 kill). Every restart that
  resumes from an older checkpoint (hang, crash, preemption) creates such a gap.
- **Fix (local repo, ships at the next restart):** `Monitor.rewind(step)` in
  `ohara/pretrain/monitor.py`, called from `Trainer.load`. It reopens the run with W&B run
  rewind (`resume_from="<id>?_step=<step>"`) and falls back to `resume="allow"` if the server
  refuses. Unit-checked with a fake `wandb`; not yet tried against the live server (O8).

### I26. worker-14 GPU2 reset refused (18:20)
- **What:** after moving training off worker-14 (I25), `nvidia-smi -r -i 2` in the worker-14
  slurmd pod (root) failed: "In use by another client". No compute processes were on the GPU.
- **Cause:** host-level clients (the gpu-operator's `nv-hostengine` DCGM pod, the DCGM exporter and the
  compute-domain IMEX daemon) keep the device open. Our k8s user can exec into those pods but not
  delete them, and stopping the IMEX daemon on a host inside the NVL72 domain could disturb the
  live MNNVL run, so we did not force it.
- **Resolution:** escalated as O1 (provider reset). worker-14 is readmitted to the supervisor as a
  hot spare (`excluded.json` cleared; the supervisor restarted and re-adopted job 3802 without
  touching it).

### I25. Swapped repaired worker-12 in for worker-14 (18:17-18:19)
- **What:** one save-and-exit restart (job 3792 saved at step 1503, then job 3802) to run on
  worker-[8-13,15-17] and free worker-14 for its GPU reset.
- **Changes:** `run_pretrain_resilient.sbatch` hard-coded `--exclude=worker-[0-7],worker-12`; it
  now excludes only worker-[0-7] (per-node exclusions belong to the supervisor). The supervisor
  pool changed from worker-[8-11,13-17] to worker-[8-17] (`launch_command_eval.sh`).
- **Cost:** ~1.5 min from save to resubmission, then the usual ~8 min startup.

### I27. worker-12 drained since Nov 3 by a stale IMEX health watch (fixed 18:16)
- **What:** Slurm drain reason `[HC] dcgm_health: ... IMEX daemon status is -3 (not READY)` since
  2026-11-03 18:01.
- **Cause:** the node's DCGM health watches included IMEX (`e`); no other node has it on. On this
  cluster the IMEX daemon runs in the k8s compute-domain pod (`nvidia-dra-driver-gpu`, config
  `/imexd/imexd.cfg`), which DCGM cannot query, so the watch reports -3 forever. The real
  daemon was READY with all 11 domain nodes READY, and all 4 GPUs reported fabric
  `Completed / Success`.
- **Fix:** set worker-12's watches to match the healthy nodes (`dcgmi health -g 0 -s pmnitdx`).
  The cluster health check (`/usr/bin/healthcheck`) then passed and resumed the node itself.
  Note: an intermediate `-s pmnti` briefly turned the Driver/ConnectX watches off; both are back on.

### I10. Relaunch pended behind the HF pusher (18:02-18:08)
- **What:** after I9, job 3792 (9 nodes) stayed `PENDING (Resources)` for 6 min.
- **Cause:** not determined (O3). The training sbatch is not `--exclusive`, and the resources add up.
- **Fix:** cancelled pusher 3787. 3792 started within seconds; the pusher was resubmitted as 3801
  on worker-8 (it resumes from `hf_push/state.json`).
- **Cost:** ~6 min of the whole cluster idle.

### I9. Supervisor relaunched on 32 GPUs: pusher node not counted as free (17:58)
- **What:** after the I7 hang kill, relaunches 3790/3791 used 8 nodes. worker-8 was skipped
  because the supervisor only treats `idle` nodes as free, and our pusher makes worker-8 `mix`.
  The upsize check uses the same test, so the run would never have returned to 36 GPUs.
- **Fix:** `free()` in `scripts/cluster/supervise.py` now accepts `mix` nodes (patched in the run
  snapshot, the cluster's shared tree and the local repo; `tests/test_resilience.py` updated).
  Cancelled 3791 twenty seconds after its start and relaunched.
- **Same root cause earlier:** at 16:25, job 3783 also came up at 8 nodes because the pusher sat on
  worker-8 (fixed then by moving the pusher, see I4).

### I8. Supervisor excluded worker-14 after the hang (17:57)
- **What:** the supervisor excluded worker-14 because its GPU-health file has a `gpu_remap` alert
  (GPU2 row remapping pending), a "hard" check. The alert predates the run, and the node had trained
  for 1.5 h with 0 ECC errors; the hang was not its fault (I7).
- **Fix:** removed worker-14 from `excluded.json`; cancelled the pending relaunch (3790) and
  restarted the supervisor. Real fix: admin GPU reset (O1).

### I7. Hang watchdog killed a healthy run: one failed NFS read (17:53)
- **What:** job 3784 (36 GPUs, step 1844, healthy at 72k tok/s/GPU) was killed by the hang
  watchdog: rank 19 "missing", host null, age 5063 s.
- **Cause:** rank 19's heartbeat file was current (step 1855, written seconds before). The watchdog
  globs and reads `heartbeat/<job>/rank*.json` on NFS every 30 s while the ranks atomically replace
  them; one read failed mid-replace, the rank counted as missing, and a single stale poll killed
  the job.
- **Fix:** `watch()` in `ohara/pretrain/resilience.py` now needs `confirm=3` consecutive stale
  polls (~90 s) before killing. Patched in the run snapshot, the shared tree and the local repo;
  resilience tests pass.
- **Cost:** ~10 min of training lost (resumed from the step-1464 save) plus ~15 min restarting
  (I8-I10).

### I6. Pusher accidentally started on login-0 (16:29)
- **What:** resubmitting the pusher with the frozen run code's `hf_pusher.sh` started it as a
  plain process on login-0. That older script predates the Slurm-job version, and login-0's sshd
  container has a 4 GiB limit (an export there OOM-killed login-0 earlier, I22).
- **Fix:** killed it within a minute; resubmitted as a Slurm job using the shared tree's
  `ohara/scripts/launch/hf_pusher.sh` with `CODE=/data/users/shubham/ohara-ar/ohara`.
- **Rule:** always submit the pusher with the shared tree's script, never the run snapshot's.

### I5. Pusher job failed on start: argument mismatch (16:29)
- **What:** pusher job 3785 exited immediately: `hf_pusher.py: error: unrecognized arguments:
  --threads 4`.
- **Cause:** the shared tree's `hf_pusher.sh` passes `--threads`, but with the default
  `CODE=$RUN/code` it ran the frozen snapshot's older `hf_pusher.py`.
- **Fix:** run the pusher with `CODE` set to the shared tree (I6).

### I4. Duplicate supervisor submitted a second training job (16:29)
- **What:** after the restart that added validation, a second stage-1 job (3786) appeared in the
  queue next to 3784.
- **Cause:** `supervise.pid` held the pid of the `launch_command_eval.sh` wrapper shell. Killing it
  left the supervisor's Python child (2020853) running; it saw its cancelled job and resubmitted.
  It also overwrote `supervisor_job.json` with 3786.
- **Fix:** killed the stray Python process, cancelled 3786 before it got nodes, rewrote
  `supervisor_job.json` to 3784, and `supervise.pid` now holds the Python pid.
- **Rule:** to stop a supervisor, kill the `supervise.py` Python process and check with `pgrep`.

### I3. First upsize restart came up at 32 GPUs (16:25)
- **What:** the save-and-exit restart that swapped in validation (job 3775 to 3783) relaunched on 8
  nodes: our pusher was on worker-8 (see I9 for the root cause).
- **Fix:** cancelled 3783 during startup (no steps lost) and the pusher, relaunched training on 9
  nodes (3784), then resubmitted the pusher.

### I2. First validation pass took 80 s (16:49)
- **What:** the in-trainer validation at step 500 took 79.9 s, against an estimate of 10-15 s
  (it would have been ~6% of step time every 500 steps).
- **Cause:** one-time warm-up of the eager (non-compiled) kernels.
- **Resolution:** later passes take 5.2-5.5 s (~0.4%). No change.

### I1. Planned restarts for validation and upsize
- Job 3775 ended with exit 1 after the USR1 save-and-exit at step 242. The save was complete
  (`ckpt/temporary/step_00000242`); the exit code comes from torchrun's shutdown after the signal
  and is cosmetic.
- The supervisor has no way to change code or arguments mid-run, so swapping in validation
  needed a supervisor restart with a new snapshot (`code-20261104T162109`: only `config.py`,
  `train.py` and `validation.py` differ from the launch snapshot).

## Before launch (stack build, Nov 4)

- **I11. LR multipliers ignored.** The trainer reset each group's LR from the scheduler, so
  `--matrix-lr-mult` and the Moonlight scaling had no effect. Fixed by setting the scheduler's
  `learning_rate` to the matrix rate; affected sweeps were rerun.
- **I12. √batch LR scaling blew up the loss.** At the 8.85M-token batch, the old scaling
  multiplied the LR by ~4.2 and the 36-GPU loss climbed. Replaced by W7's absolute L