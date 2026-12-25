# On-policy distillation (OPD) for Ohara-D28-A1B: plan

Owner: OPD thread. Branch `opd` (from `plan-v2-repro`), no pushes. Status 2026-11-08: research done, pipeline built
and unit-tested on CPU; nothing launched on the cluster beyond a CPU probe and prompt-pool jobs. Detailed sources:
`scratch/opd_research/{methods,teachers,harness}.md` (860 / ~300 / 416 lines, every claim tagged source vs inference).

**Scope (user, 2026-11-08): thinking mode only.** Every rollout uses `reasoning: low|medium|high`; evals and gates use
`medium`. No off-mode work (no-think tool calls, BFCL-off) is in scope. **Token-efficient reasoning is a first-class
target**: fix rambling / loops (GPQA medium 20.7 < off 31.3; truncation at the cap AIME 53-58%, LCB 50%, GPQA 62%,
MMLU-Pro 18%, MATH-500 14%) and track accuracy per thinking token.

Decisions taken with the user:
1. Plain OPD in the Thinking Machines form, with train / inference mismatch correction (IcePop, TIS as fallback).
2. More inference than training GPUs; async engines (PipelineRL-style in-flight weight updates).
3. Teachers: **Qwen3.8-27B** (dense, strongest available) through **cross-tokenizer** scoring for chat / IF / math /
   code / STEM; a **same-tokenizer Qwen3-family thinking teacher** for tool calling and agentic (Qwen3.8 has another
   vocabulary and XML tool calls, section 2).
4. Our own thin loop on our trainer, not verl (section 4.1).
7. **Student = SFT-2** (`runs/sft2/ckpt/step_00000834`, HF `sft2-step-000834`; user, Nov 8). SFT final is not used.
6. MoE router frozen during OPD (weights and bias); coordinator-approved default, with the bias update switched back on automatically if median max expert load > 3.
5. Long-context OPD (long generations, then long prompts) for code / math.

## 1. Method

### 1.1 Objective (what the papers converge on)
Per student-sampled token `x_t` (prompt `c`, student prefix `x_<t`):

    A_t = clip(log pi_T(x_t | c, x_<t) - log pi_S(x_t | c, x_<t), -5, 5)        (sampled-token reverse KL, discount 0)
    r_t = pi_S_train(x_t) / pi_S_vllm(x_t)                                      (engine mismatch + policy lag)
    L   = - mean_t [ A_t * M(r_t) * log pi_S(x_t) ],  M(r) = r if 0.5 <= r <= 2 else 0   (IcePop)

- Thinking Machines (Oct 2025), MiMo-V2-Flash MOPD, GLM-5's final stage, Nemotron 3 Ultra / Cascade-2 and the MOPD
  paper use exactly this sampled-token advantage. One rollout per prompt; **no reference-model KL term** (user: none in our OPD); no group baseline.
- Full-vocab / top-k KL is disputed:
  - DeepSeek-V4 uses full-vocab reverse KL.
  - Nemotron 3 Ultra found full-vocab worse on agentic tasks.
  - In the MOPD paper, sampled-token beat top-64 (0.937 vs 0.909), and top-k diverged when the teacher was mismatched.
  - Plan: start sampled-token. vLLM 0.33's `prompt_logprob_token_ids` makes a student-top-k variant cheap later
    (one ablation run).
- IcePop (Ling / Ring-1T) masks tokens whose train/inference ratio leaves [0.5, 2]. It is the MoE-specific fix for
  routing flips between vLLM and the trainer, which our hybrid MoE has. Cascade-2 and MiMo use the same band.
  TIS (`min(r, 2)`) is the fallback.
- **Mask truncated responses** (StableOPD 2604.08527). It is the main guard against length-inflation collapse: in one
  paper a 1.7B student went from 4% to 99.4% truncation without it.

### 1.2 Hyperparameters (start; methods.md section 7.3)
| Knob | Value | Note |
|---|---|---|
| LR | Muon matrix 2e-6 equivalent | Literature 1e-6 to 3e-6 (MiMo-V2.6 Muon 3e-6). Our SFT Muon peak was 3e-4 (`lr_scale` 0.1 of 3e-3), so `schedule.lr_scale=0.00067`. Sweep {1e-6, 2e-6, 5e-6} on the smoke. n-gram tables: ×0.05 as in SFT, or frozen. |
| Warmup | 30 steps, then constant | Cascade-2: "important for stability". |
| Prompts / step | 512 (×1 rollout) | ~2.5-3.5M sequence tokens per step. |
| Steps | 200-300, eval every 20 | Cascade-2 converged in 40-50 steps, Thinking Machines ~150, Tinker 200. |
| Sampling | T = 1.0, top-p 1.0 | The estimator assumes samples from the policy itself. |
| Max new tokens | low 8k / medium 16k / high 32k | 32k is long-generation OPD. Raise only once truncation is stable. |
| Effort mix | low 0.25 / medium 0.60 / high 0.15 | Medium is the release default. |
| Grad clip, WD | 0.5, 0 | |
| MoE router | **frozen** (requested in the OPD thread Nov 8; coordinator: OK on the merits) | Router weights never move: grads zeroed before clipping, weights restored after each step (`opd.freeze_router`, metric `opd/router_drift_undone`); quantile bias solve off. Precedent: MiMo-V2.6 froze the router after load imbalance 0.78→2.0 in 20 RL steps. Risk: S21 (frozen bias under SFT shift → load 6-8×); OPD is on-policy at LR ~1/150 of SFT, so the shift should be small. Watch `moe_max_load` (gate: median ≤ 3). Routing replay (R3) needs FusedMoE routers in the plugin; out of v1. |

### 1.3 Token efficiency and loops
- Loops are degenerate text a strong teacher assigns very low probability. Their advantage is strongly negative, so
  plain OPD attacks them directly. Truncated samples are masked, so a loop that runs to the cap gives no positive
  signal either.
- Rambling is subtler. A per-token constant cost has zero expected gradient under the sampled-token estimator
  (`E[∇ log π] = 0`), so length control must be a **sequence-level** term. Phase 1b adds one on verifiable pools
  (math answers, code tests, IF checkers):
  - reward = correct − λ·think_tokens / budget, group-normalized over 4 samples per prompt;
  - added to every thinking token's advantage with weight α (MiMo's `α·A_GRPO`; GRPD-style gating as the
    alternative).
  - It is implemented by shifting `ref` in the packer (the kernel's advantage is `ref − lp`), so no kernel change is
    needed.
- Teacher effort hint: `TeacherTemplate(effort_hint=True)` tells the teacher "Think briefly" for `low`, so a
  short-trace student is not pushed toward a long-trace teacher's habits.
- Metrics, per pool and effort, every step:
  - thinking tokens, truncation rate, loop fraction (zlib ratio < 0.1 over the last 4k characters), reverse KL;
  - at the eval gates, accuracy per 1k thinking tokens.

## 2. Teachers

### 2.1 Tokenizers (verified on downloaded files)
- Same vocabulary as us (151,936; ids, merges and specials identical):
  - Qwen3 0.6B-235B, the 2507 Instruct / Thinking models, Qwen3-Coder-30B / 480B, Qwen3-Coder-Next, Qwen3-Next-80B,
    Qwen3-VL text towers.
- **Different vocabulary:** Qwen3.5 / 3.6 / **3.8** (including Qwen3.8-27B):
  - vocab 248,320; `<|im_end|>` = 248046 vs our 151645, `<think>` = 248068;
  - only 281 of our 151,643 token strings keep their id;
  - the pre-tokenizer regex changed;
  - XML `<function=…>` tool calls.

### 2.2 Cross-tokenizer scoring for Qwen3.8-27B (`ohara/opd/xtok.py`)
How it works:
1. The student continuation's **bytes** (from our byte-level BPE) are re-tokenized by the teacher.
2. Both token streams are cut at their common byte boundaries.
3. Chunk log-probs are summed on both sides: teacher T_c, student S_c. log p(chunk) is tokenization-independent up to
   the small mass of non-canonical tokenizations, so T_c − S_c is a chunk-level reverse-KL estimate.
4. Each student token gets `ref = old + (T_c − S_c)/n_c`.

On 1:1 chunks this is exactly the teacher log-prob of the same token. Measured with the real Qwen3.8 tokenizer:
92-100% of chunks are 1:1 on math, code and multilingual chat. The `<think>\n` that Qwen3.8's template prefills is
unscored, and sampled invalid-UTF-8 fragments are unscored.

Validation before scale (smoke):
- Compare per-token KL and gradients from Qwen3-8B scored through the cross path vs the exact path. They must agree;
  the cross path with a same-vocab teacher reduces to 1:1 chunks (unit test).

### 2.3 Teacher per pool
| Pool | Teacher | Why |
|---|---|---|
| chat_if, math, code, stem, long | **Qwen3.8-27B** (cross) | Strongest available; dense 27B is cheap to prefill (~54 GB bf16, 1 GPU per replica). |
| tools (BFCL-style, thinking) | **Qwen3-30B-A3B-Thinking-2507** (exact) | BFCL-v3 72.4, about equal to 235B (71.9); hermes JSON tool format = ours; 1 GPU per replica. |
| agentic_swe (stage 2) | Qwen3-235B-A22B-Thinking-2507 FP8 (TP4) or 30B-A3B-Thinking-2507 | Same tokenizer, hermes JSON, thinking. Coder / Coder-Next are non-thinking with XML tool calls, so they are out under the thinking-only scope. Pick by the KL probe. |

Pick by measurement, not leaderboard (methods.md 7.1). Several papers found the biggest teacher hurts small students:
- a 0.5B student did better with a 3B teacher than with a 7B or 14B one;
- TRL saw GPQA drop about 10% with a 235B teacher.

**Teacher probe** (first GPU job after the smoke):
- 2k student rollouts per pool;
- per-token KL and its spread for Qwen3.8-27B, Qwen3-30B-A3B-Thinking-2507 and Qwen3-235B-A22B-Thinking-2507;
- the correct-vs-incorrect gap in teacher log-ratio on verifiable pools.

Per the MOPD paper, a starting KL ≫ 0.1/token predicts trouble; then use a short off-policy warm-up (20-50M tokens of
teacher samples) or the closer teacher.

### 2.4 Template alignment (`ohara/opd/teacher.py`)
- The continuation is split into generated spans (copied as ids, never re-tokenized) and glue spans (decoded,
  rewritten by the teacher template, re-tokenized). Every student token therefore has an exact teacher position.
- The teacher prompt is the teacher's own template without our `reasoning:` line.
- Templates:
  - `qwen3` (hybrid): identical glue.
  - `qwen3_thinking_2507`: `<think>\n` is prefilled, so the student's first two tokens are unscored.
  - `cross`: section 2.2.
- vLLM scoring:
  - `/inference/v1/generate` with `prompt_logprob_token_ids` (K=1, the student's own token) and
    `prompt_logprob_start`;
  - one prefill returns a `[rows, 1]` matrix;
  - needs `VLLM_USE_V2_MODEL_RUNNER=1`. These requests skip the prefix cache.

## 3. Stage 1: OPD on all post-training tasks (thinking)

Prompt pools (`scripts/opd/prep_prompts.py`, built from `sft-prep/norm`):
- Decontaminated with the SFT 13-gram, exact-hash and competition-math rules.
- Every pool allows `low|medium|high`; outputs in `$OHARA_AR/opd/prompts/`.

| Pool | Weight | Sources | Teacher |
|---|---|---|---|
| math | 0.25 | Math-v2 / v4 (answers kept for 1b) | Qwen3.8 |
| code | 0.20 | Comp-Prog, rStar, SYNTHETIC-1, Cascade… (tests kept) | Qwen3.8 |
| chat_if | 0.20 | IF-Chat-v3, Dolci, smoltalk2, safety, multilingual | Qwen3.8 |
| stem | 0.15 | Science-v2, multilingual STEM | Qwen3.8 |
| tools | 0.15 | Agentic-v4, Toucan, Dolci tool use: **prefix replay** (context up to an assistant turn incl. tool responses; the student writes the next turn) | Qwen3-30B-A3B-Thinking-2507 |
| long | 0.05 | LongAlign, transduction, long SWE contexts (8k-120k prompts) | Qwen3.8 (256k native) |

Loop (`ohara/opd/loop.py`, `ohara/opd/trainer.py`):
1. Rank 0 of the trainer runs the producer thread. It keeps ~1-2k rollouts in flight across all student engines,
   scores each finished sample on its pool's teacher, and queues it with its oldest weight version.
2. The trainer takes enough samples to fill `rows × 32k` (92% fill target). It packs them with document-mask EOS
   separators and scatters rows to data ranks. Then one optimizer step with `policy=` (the model's forward routes to
   `linear_policy_loss`, token-weighted like SFT), and a weight push to every engine:
   - `/pause?mode=keep`;
   - NCCL broadcast of the bf16 export layout in 1 GB packed chunks;
   - `/finish_weight_update` (version = step), `/reset_prefix_cache`, `/resume`.
   Requests in flight continue on the new weights. Samples more than `max_lag = 2` versions old are dropped; the rest
   are IcePop-corrected.
3. Logged:
   - reverse KL (overall and per pool);
   - IcePop-masked and advantage-clipped fractions;
   - |trainer − engine| log-prob gap;
   - thinking tokens per pool / effort, truncation, loop fraction;
   - queue depth, wait time, weight-sync seconds;
   - moe_max_load.

Gates (chat-lite suite, `posttrain_suite.sbatch`, **medium only**; ≤ 2-point regressions allowed on non-targets):
- Every 20 steps: lite subset (IFEval, GSM8K, MATH-500, HumanEval+, MBPP+, BFCL, GPQA, MMLU-Pro 1k) plus thinking
  length and truncation.
- Release candidate: full suite + AIME/LCB.
- Targets vs SFT (medium):
  - GPQA ≥ 31.3 (at least the off-mode score);
  - truncation on GPQA / MMLU-Pro under 10%;
  - IFEval ≥ 65;
  - BFCL ≥ 55;
  - MATH-500 ≥ 70;
  - no code regression vs SFT medium.
- Stop rules (methods.md 7.4):
  - truncation or loop fraction rising for 10 steps;
  - entropy collapse;
  - length growing while eval stalls;
  - median moe_max_load > 3.

Phase 1b (after a stable 1a): the token-efficiency / verifiable-reward term of section 1.3 on math, code and IF.

Long-context OPD (phase 1c):
- (a) Long *generations* (high effort, 32k) fit the current 32k-row trainer path.
- (b) Long *prompts* > 32k need the CP forward with the policy loss (`long_context.forward`). It currently raises
  `NotImplementedError` in the trainer; building it is the main extra work.
- Teacher: Qwen3.8-27B (256k native; Qwen3 hybrids are 32k without YaRN).
- Pools:
  - `long` (LongAlign / transduction QA over 8k-120k);
  - repo-level code (concatenated repo files + task, from the SWE-smith environments);
  - long math (multi-problem and proof contexts).
- Target the weak NIAH (S5b 6-9% at 32k-128k) with retrieval-heavy prompts.

## 4. Stage 2: agentic / SWE OPD (thinking)

### 4.1 Why our own loop, not verl
Our model is not a transformers model:
- custom HybridCED with mHC, n-gram tables, Triton / quack kernels;
- trained with FSDP2 StepSharded + Muon + the quantile router-bias solve, on aarch64 GB300 with vLLM 0.33 + our
  plugin.

verl's actor expects an HF model, AdamW and Ray, with its own pinned vLLM. The OPD-specific code we need is about
1.5k lines (loss kernel, rollout / teacher clients, packer, weight sync, producer), and the vLLM 0.33 HTTP RL API
provides pause / resume / NCCL transfer. We keep verl / PipelineRL / slime as design references.

### 4.2 Harness (`ohara/opd/agent/`, built; 18 tests)
Tools (mini-swe-agent / SWE-agent style, hermes `<tool_call>` JSON):
- `bash`: stateless; `setsid` + `prlimit` + wall timeout; network cut with `unshare -rn`, which works on the nodes;
- `str_replace_editor`: view / create / str_replace / insert;
- `submit`.

Token sequence:
- Append-only. Sampled ids are never re-tokenized.
- In thinking mode it equals the template re-render (tested).
- Format errors and nudges come back as tool messages.

Tasks:
- `CodeExecTask`: code_contests with stdin/stdout tests; validated reference solutions.
- `SWETask`: SWE-smith-py. Per-repo uv venvs, because the nodes are **aarch64** and SWE docker images are x86.
  Validation requires the gold patch to score 1 and an empty patch 0; oauthlib validated in 43 s.

Open:
- Filesystem isolation: the agent could read hidden tests on disk. Before training, add a user + mount namespace
  with a tmpfs over the env store, or keep the tests out of the per-rollout copy.
- An executor service on the CPU-idle engine nodes (144 cores each) for parallel sandboxes.

### 4.3 Training signal
- At ~1B active, SWE outcome rewards are almost all zero: Qwen3-1.7B scores ~0% on SWE-bench Verified with
  mini-swe-agent, Qwen3-8B 3.6→9.4% after RL. **Dense multi-turn OPD is the main signal.** The teacher scores every
  student turn given the real observations; tool and environment tokens are masked.
- Order:
  1. **prefix-replay OPD** on the `agentic_swe` / `tools` pools (no environments; MiMo MOPD2, ReOPD), already part of
     stage 1;
  2. full-environment episodes: `CodeExecTask` first (cheapest end-to-end check), then SWE-smith-py;
  3. add the binary test reward (α·A_GRPO) on tasks the student sometimes solves.
- Episode caps: 30-50 turns, 64k total tokens, so CP is needed past 32k rows; start at a 32k cap.

### 4.4 Evaluation
- SWE-bench Verified subset (mini-swe-agent bash-only; needs x86 images, so run it off-cluster or with Epoch's arm64
  builds);
- terminal-bench-like shell tasks;
- BFCL multi-turn;
- tau2-bench.
- All in medium mode.

## 5. Compute plan (16 usable nodes: worker-17 = chat server, worker-9 flagged)

| Role | Nodes (GPUs) | Throughput estimate |
|---|---|---|
| Trainer (FSDP2, 32k rows, micro 1) | 4 (16) | ~40k tok/s/GPU fwd+bwd → a 3M-token step in ~5-8 s |
| Student engines (1 / GPU, plugin + CUDA graphs) | 8 (32) | ~4k tok/s/GPU at concurrency 256 (plugin bench) → ~130k tok/s → ~2.5M generated tokens per ~20 s |
| Qwen3.8-27B (DP, 1 / GPU, bf16 or FP8) | 3 (12) | ~20-30k prefill tok/s/GPU (estimate) → ~300k tok/s |
| Qwen3-30B-A3B-Thinking-2507 (DP, 1 / GPU) | 1 (4) | ~40k+ prefill tok/s/GPU |

- Step time is rollout-bound at ~25-35 s with the async pipeline; 300 steps ≈ 3 h.
- Stage 1 total ≈ 0.8-1B generated tokens, in line with the literature's 0.5-2B.
- Long-generation tails (32k high effort) are absorbed by the async queue.
- The split shifts toward engines if `opd/wait_s` dominates, and toward trainers if the queue fills.

Timeline:
1. 1-node smoke: Qwen3-1.7B teacher, 1 trainer GPU group, 1 engine, 1 teacher GPU:
   - loss sign / KL decreases;
   - weight sync changes engine outputs;
   - IcePop fractions sane.
2. Teacher probe: 2 nodes, about 1 h.
3. Stage 1a: 16 nodes, about 3-4 h + evals.
4. Phase 1b / 1c.
5. Stage 2: code-exec, then SWE.

HF:
- `joey00072/ohara-d28-a1b-opd1` (stage 1), `-opd2` (stage 2);
- weights only.

## 6. Risks
- **Length inflation / loop collapse:** mask truncated, clip ±5, IcePop, LR ≤ 2e-6, per-pool truncation watch. Stop
  rules in section 3. No reference-model KL is used (user decision); "reverse KL" in metrics is the teacher-student
  log-ratio itself.
- **Teacher mismatch:** our SFT came from DeepSeek-V4-Pro / gpt-oss / R1 traces, not Qwen. Measure KL first;
  off-policy warm-up on teacher samples if KL is high.
- **Cross-tokenizer bias:** chunk spreading is exact on 1:1 chunks (92-100%). Validated against an exact teacher
  in the smoke.
- **MoE routing:** router frozen (weights + bias); IcePop covers vLLM/trainer routing flips; no routing replay in v1. If `moe_max_load` rises past 3 under the frozen bias (the S21 failure mode), stop and discuss.
- **Plugin weight refresh cost:** `load_weights` rebuilds every expert `gate_up_cache` on each call, i.e. once per
  1 GB chunk (~50 times per sync). This is the request to the plugin owner below.
- **vLLM 0.33 RL endpoints with our plugin:** NCCL weight transfer, keep-mode pause, `weight_versions`, and the V2
  model runner for `prompt_logprob_token_ids` (the teacher servers only, which use stock Qwen models). Covered by the
  smoke.

## 7. Requests to the vLLM plugin owner (via the coordinator)
1. Make `load_weights` cheap for partial calls: rebuild `gate_up_cache` only for modules whose `w_gate` / `w_up`
   arrived, or once in `process_weights_after_loading`. vLLM's NCCL engine calls it per packed chunk.
2. Confirm the plugin supports:
   - `--weight-transfer-config '{"backend":"nccl"}'` with `VLLM_SERVER_DEV_MODE=1`;
   - `/pause?mode=keep` with in-flight requests (the G / P / n-gram caches must survive a pause);
   - `/reset_prefix_cache`.
3. The throughput-ready signal (CUDA graphs, concurrency 256-512 per GPU, 16-32k generations) before multi-node runs.
