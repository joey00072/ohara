# Ohara-D28-A1B post-training: SFT recipe (no RL, no on-policy distillation)

Date: 2026-11-05. Scope: the SFT stage that follows stage-1 (300B), mid-training (100B at 4k) and
context extension (to 256k). The target is a model for coding, math and agentic work (tool use,
multi-turn, SWE) that reasons briefly and under control. This is research only: nothing was run
on the GB300 cluster and no repo code was changed. It builds on
[../midtraining_research/codex_agentic_reasoning.md](../midtraining_research/codex_agentic_reasoning.md),
which owns the mid-training reasoning slice and the decontamination registry. That doc puts
OpenMathReasoning, OpenCodeReasoning, Nemotron post-training v1 and Toucan into mid-training as
plain text. SFT should therefore draw on newer teacher generations, not repeat those responses.

**Evidence labels:**
- **[V]**: verified today with `HfApi.dataset_info` and the dataset card: id, license field, gating,
  parquet size, row counts, and the teacher named on the card. Cards are saved under
  `/mnt/HC_Volume_106662354/home/joey/scratch/opus_post/cards/`.
- **[C]**: a claim from the card that I did not check against the data, such as a token count or
  a verification method.
- **[P]**: from a paper. Where it came through a search summary rather than the paper itself, it is
  marked [P?].
- **[E]**: my estimate. Token supply estimates use about 1 Qwen3 token per byte of zstd parquet.
  That ratio is calibrated on Nemotron-SFT-Math-v4 (5.5 GB, 6.31B tokens [C]) and Dolci-Think-Clean-v2
  (22 GB, 19.2B tokens [C]).

---

## 0. The recommendation on one page

- **Budget:** 16B token-passes, about 14B unique, 1.0 epoch of the mix. That is about 6.8k steps of
  2.36M tokens (72 rows of 32k). Compute is not the constraint: at roughly stage-1 throughput this
  is a few hours on 72 GB300s. The constraints are data quality and the length of reasoning.
- **Mix by tokens:**

  | Domain | Share | Main sources |
  |---|---|---|
  | Agentic | 33% | SWE, terminal, tool calling |
  | Math | 29% | |
  | Code | 20% | |
  | General / IF / science | 11% | |
  | Long-context retention | 5% | |
  | Budget-truncation examples | 2% | Derived from math and code |

- **Think/no-think split:** about 75% of tokens are think-mode and about 25% are no-think. By
  sample count it is roughly 50/50.
- **Template:** native Qwen3 (`<|im_start|>` … `<|im_end|>`, `<think>`, `<tool_call>`,
  `<tool_response>`). Every one of these tokens is already in our vocabulary (§3.1), so the
  embedding does not need resizing, and vLLM/SGLang tool parsers and every eval harness work
  unchanged. The nanochat tokens in `ohara/chat.py` should be retired.
- **Thinking control:** a system-prompt line `reasoning: off|low|medium|high`.
  - The label comes from the **length of the trace that was actually kept**, not from the
    teacher's setting (§4.3). That keeps the tags honest.
  - About 5% of think samples are cut at a random budget and closed with a fixed phrase, which lets
    us force a budget at inference.
- **Teachers favour token efficiency:**
  - Math core: gpt-oss-120b low/medium/high (Nemotron-Math-v2).
  - Hard math: DeepSeek-V4-Pro, answer-verified and length-capped.
  - Code: R1-0528 Python plus Dolci Python.
  - SWE: Qwen3.8-Flash-Next and Qwen3.8-27B traces at low/medium effort with `resolved==1`
    (Open-SWE-Traces), plus Nemotron SWE.
  - Tool use: Nemotron-Agentic-v4, Toucan, UltraData-Agent (the SFT set for a 2B model) and
    Dolci tool use.
- **Optimizer:** keep Muon with the pretraining parameter groups.
  - Peak LR is 0.1 x the stage-1 peak (Muon 3e-4), with every AdamW group scaled the same way.
    Sweep {0.05, 0.1, 0.2} x on a 1B-token pilot.
  - n-gram tables run at 0.05 x.
  - Schedule: 150-step warmup, constant, then linear decay to 0 over the last 30%.
  - Average the last 3 checkpoints of the decay.
- **Packing and lengths:**
  - S1, the first 85% of tokens: 32k rows.
  - S2, the final 15%, during the decay: 128k rows. This takes every example over 32k plus a replay
    of the 32k mix.
  - Attention needs a per-conversation mask (§7, change 9). This is the most important model-side
    change.
- **Missing tooling blocks every SFT eval:**
  - The model has **no KV-cache decode**. `scripts/eval/ohara_lm.py` recomputes the whole prefix at
    every step, so AIME, LiveCodeBench, BFCL, tau-bench and SWE-bench cannot be run.
  - Build `serve.py`: KV-cache decode behind an OpenAI-compatible server with Qwen3 tool and
    reasoning parsing. Run evals on the A100 box, not on GB300.

---

## 1. What leading open recipes do, and what they found about short and long traces

| Recipe | SFT shape | Thinking control | Findings that matter for us |
|---|---|---|---|
| **Qwen3** [P] (2505.09388) | Long-CoT cold start, then reasoning RL, then "thinking mode fusion" SFT, then general RL. Small models are trained by strong-to-weak distillation, off-policy and then on-policy. | `/think` and `/no_think` flags. No-think puts an empty `<think>\n\n</think>` in the prompt. | A budget can be imposed by cutting thinking and appending a "time is up" phrase plus `</think>`; this ability emerged from fusion SFT. The small Qwen3 models are SFT plus on-policy distillation. **We are SFT-only, so the length discipline has to come from the data.** |
| **SmolLM3** (3B) [P?] | About 35B mid-training reasoning tokens (x4 epochs), then an SFT set of about 1.8B tokens split between reasoning and non-reasoning, then APO, then merging. | `/think` and `/no_think` in the system prompt; empty think prefill. | "Reasoning traces consume a significant number of tokens," so the reasoning share was tuned carefully. Merging with an earlier checkpoint restored long-context ability lost in post-training. |
| **OLMo 3 / Dolci** [V, P?] | Dolci-Think-SFT-7B has 2.27M rows [V]. The 32B Clean-v2 has 2.05M rows and 19.2B tokens [V]. Max length 32k, about 2 epochs, LR 2.5e-5 (7B; from the Olmo Hybrid table) [P?]. Think and Instruct are separate models. | Separate Think and Instruct models. | Clean-v2 removed 203k rows: 148k contradictory OT3-math problems, 11.6k teacher-truncated code/STEM answers, plus empty or malformed thinking [V]. **Truncated and malformed traces are common even in curated sets, so filter them.** Souping helped. |
| **Nemotron Nano 2 / 3, Cascade 2** [P, V] | Nano 2: SFT stages for general, tool calling, then long-context and truncated reasoning. Cascade-2: one SFT stage packed to **256k**, **about 1.5 epochs optimal**, LR 5e-5 to 5e-6 cosine, 200 warmup steps [C/P?]. | Reasoning on/off. About **5% deliberately truncated traces** give budget control [P?]. Empty traces for direct answers. | Budget control is learnable by SFT alone. Long and short data can be trained in one packed stage. |
| **Llama-Nemotron** [P] | Reasoning data from R1 alongside non-reasoning data for the same prompts. | `detailed thinking on/off` in the system prompt. | Pairing on and off answers for the **same prompt** teaches the switch cleanly. |
| **Kimi k1.5 / K2** [P] | long2short: **shortest rejection sampling** (keep the shortest correct of N), merging, DPO, length penalty. K2: large synthesised tool-use environments, with rubric-judged trajectories kept. | n/a | The SFT-side tool is choosing the shortest correct trace. Tool-use data comes from simulated environments with judged success. |
| **DeepSeek R1 / V3.x / V4** [P] | R1 distilled roughly 800k samples into small dense models. V3.2+ trains "thinking in tool use". | Thinking and non-thinking modes; V4 has effort levels. | Our math-hard teacher is V4-Pro "high". Those traces average **about 11.6k tokens per sample** (6.31B tokens / 545k [C]), so they need capping. |
| **OpenThoughts3** [P] (2506.04178) | 1.2M rows. Many answers per question scales well. | n/a | **QwQ-32B was a better teacher than the stronger R1** for 7B students. Answer verification gave small or no gains in their setting. |
| **Small-model learnability gap** [P] (2502.12143) | Students of 3B and below learn better from **shorter CoT and smaller teachers**; mixing long and short traces helps. | n/a | Applies directly to about 1B active parameters. We prefer gpt-oss medium and low and Qwen3.8 low/medium over R1-length traces. |
| **Token-efficiency papers** [P] | 2505.07961: after SFT, models **fail to choose where to stop**, so output is verbose and repetitive. 2605.13165 (STOP): choose **intermediate-length** correct traces, not the absolute shortest, and prune each to its earliest correct conclusion. ACL Findings 2026, "When Internalization Fails": with first-k truncation SFT, the model moves the length into the **post-think** answer. 2509.05226: very compact SFT traces can lose accuracy. | n/a | Do not blindly take the shortest trace. Cap the length of the answer after `</think>` as well. Monitor answer length, not only thinking length. |

**Takeaway for a model with about 1B active parameters:**
- Long R1-style traces (8-30k tokens) are expensive to imitate and teach rambling.
- The strongest open evidence favours:
  - concise, efficient teachers;
  - many verified samples per problem;
  - effort-tagged data;
  - a minority of truncated-budget examples;
  - strict filtering of truncated or looping traces.

---

## 2. Ranked datasets

**What the columns mean:**
- **Tokens:** estimated supply in the source, not what we use. Our budget is in §3.
- **Contamination risk:** risk against our eval suite in §5.
- **License:** the license field on the dataset card. It does not settle teacher-output terms or
  per-row licenses.

The default excludes rows generated by closed models (GPT-4o, Claude or Gemini outputs), consistent
with the mid-training policy.

### 2.1 Math

| # | HF id | License [V] | Size | Teacher | Contamination | Why |
|---|---|---|---|---|---|---|
| 1 | `nvidia/Nemotron-Math-v2` | CC-BY-4.0 / CC-BY-SA-4.0 | 7.09M samples: low 1.72M, medium 2.50M, high 2.87M [V]. 205 GB, tens of billions of tokens [E] | gpt-oss-120b at **low/medium/high**, with and without Python TIR | Medium: AoPS includes AIME/AMC threads. Block by problem text and year. | **The best source for budget conditioning**: the same problems at three effort levels from a concise teacher. Answers are LLM-judge verified [C]. |
| 2 | `nvidia/Nemotron-SFT-Math-v4` | CC-BY / CC-BY-SA | 545k samples (CoT 286k, TIR 260k); **6.31B tokens** [C] | DeepSeek-V4-Pro, high mode | Medium (same AoPS pool) | The newest and strongest teacher. Only answer-matched samples are kept [C]. Long, so cap thinking at 16k and keep the shortest correct trace. |
| 3 | `nvidia/Nemotron-Math-Proofs-v3-SFT` | (check) | Small [E] | NVIDIA pipeline (see card) | Low | Proof-writing, which is otherwise missing. Small budget. |
| 4 | `nvidia/Nemotron-SFT-Math-v3` | CC-BY / CC-BY-SA | 154 GB [V] | Same problem pool; earlier generation | Medium | Backup and diversity only. Overlaps #1 and #2 by problem. |
| 5 | `HuggingFaceTB/OpenR1-Math-220k-default-verified` | (unset) | 52.7k rows [V] | R1 | Medium | Small and verified, but R1 traces are long. Fallback only. |
| ✗ | `nvidia/OpenMathReasoning` | CC-BY-4.0 | 3.2M CoT + 1.7M TIR [V] | R1 / QwQ | Medium | Already in mid-training as text; R1 traces are verbose. Skip in SFT. |

### 2.2 Code (single-turn reasoning and instruct)

| # | HF id | License [V] | Size | Teacher | Contamination | Why |
|---|---|---|---|---|---|---|
| 1 | `nvidia/Nemotron-SFT-Competitive-Programming-v2` | CC-BY-4.0 / ODC-BY / MIT | 336k+ Python and 332k+ C++ samples over 34.8k problems, plus Exercism; 97 GB [V/C] | DeepSeek-R1-0528 and others [V] | **High for LiveCodeBench**: CodeContests and Codeforces lineage. Filter by contest date and ID (§6.2). | The largest open competitive-programming reasoning set. Prefer rows with tests passed where a field exists; cap at 16k. |
| 2 | `allenai/Dolci-Think-SFT-Python` | **unset on card**, so verify | 1.09M rows [V], 9.3 GB | Mixed; see card | Medium (HumanEval/MBPP-like) | Python breadth beyond contests; used in OLMo 3. |
| 3 | `nvidia/OpenCodeReasoning-2` | CC-BY-4.0 | 1.4M Python + 1.17M C++ [V] | R1, with QwQ critiques | High (LCB) | Same 34.8k questions as #1 and already in mid-training. Use only for its critique labels if needed. |
| 4 | Code no-think: code subsets of `allenai/Dolci-Instruct-SFT`, `HuggingFaceTB/smoltalk2` no_think and `nvidia/Nemotron-SFT-Instruction-Following-Chat-v3` | ODC-BY / mixed | Small | Various open models | Low-medium | Direct-answer coding style for `reasoning: off`. |

### 2.3 Agentic: SWE, terminal and tool use

| # | HF id | License [V] | Size | Teacher | Contamination | Why |
|---|---|---|---|---|---|---|
| 1 | `nvidia/Open-SWE-Traces` (v2.0, 2026-10) | CC-BY-4.0 | 151k+ cleaned v1 trajectories plus v1.1–v2.0 additions; 98 GB [V/C] | Qwen3.8-Flash-Next (**xhigh/medium/low**), Qwen3.8-27B, DeepSeek-V4-Flash, Qwen3.6-27B, MiniMax-M2.5, Qwen3.5-122B. Harnesses: OpenHands, SWE-agent, mini-swe-agent, Claude Code, OpenCode [V]. | Tasks come from Scale-SWE and SWE-rebench-V2. **Remove SWE-bench Verified repos** (§6.2). | Has a `resolved` flag [V], effort levels and harness diversity. Git-hacking trajectories were removed [C]. Use `resolved==1` and low/medium effort. |
| 2 | `nvidia/Nemotron-SFT-SWE-v3` / `-v3.5` | CC-BY-4.0 (plus repo licenses) | 11.7 GB / 0.3 GB [V] | NVIDIA pipeline (see card) | Medium | Commercial-cleared SWE SFT used for Nemotron 3. |
| 3 | `nebius/SWE-rebench-openhands-trajectories` | CC-BY-4.0 | 2.1 GB [V] | Qwen3-Coder-480B, OpenHands [V] | Medium | Resolved flag; fresh repos. |
| 4 | `nvidia/SWE-Hero-openhands-trajectories` | CC-BY-4.0 | 2.4 GB [V] | Qwen3-Coder-480B on R2E-Gym tasks [V] | Medium | Overlaps R2E task lineage. Dedup against #1. |
| 5 | `Kwai-Klear/SWE-smith-mini_swe_agent_plus-trajectories-66k` | MIT | 66k rows [V] | See card | Medium | mini-swe-agent format. The card shows Verified solve rate rising roughly log-linearly with data on Qwen3-8B [V]. |
| 6 | `nvidia/Nemotron-Terminal-Corpus` | CC-BY-4.0 | About 226k adapter samples + 140k skill samples [V], 8.2 GB | See card | Medium: check Terminal-Bench lineage | Nemotron-Terminal-14B/32B beat much larger models on Terminal-Bench [C]. |
| 7 | `open-thoughts/OpenThoughts-Agent-SFT-100K` | Apache-2.0 | 100k rows [V], 1.7 GB | GLM-4.7-AWQ, terminus-2 harness [V] | Low-medium | The top 4 task sources from an ablation ladder [C]. Clean single-teacher set. |
| 8 | `nvidia/Nemotron-SFT-OpenCode-v1` | CC-BY-4.0 | 32.7 GB [V] | Qwen3-Coder-480B solutions in the OpenCode harness; tasks from gpt-oss-120b [V] | Low-medium | Agentic coding in a CLI harness. |
| 9 | `nvidia/Nemotron-SFT-Agentic-v4` | OpenMDW-1.1 | 18.9 GB [V] | Qwen3.5-397B-A17B and others [V] | Medium for BFCL / tau-like domains: check | Newest single- and multi-turn tool-use set (2026-10). |
| 10 | `Agent-Ark/Toucan-1.5M` (curated SFT config) | Apache-2.0 | 1.5M trajectories over real MCP servers [V] | Qwen3-32B, Kimi-K2, gpt-oss-120b [V] | Low-medium | Real MCP tool schemas with multi-server calls. Primary configs are in mid-training as text; here use the SFT view, deduped against them. |
| 11 | `openbmb/UltraData-SFT-Agent-2609` | Apache-2.0 (with a redistribution caveat on course pages) | 483,661 trajectories in 4 directions including Code-Agent [C], 54 GB | Teacher models across harnesses; outcome-verified by tests, sandbox and checks [C] | Medium | **The SFT set for MiniCPM5-2B**, which is our size class. Verified outcomes. |
| 12 | `allenai/Dolci-Instruct-SFT-Tool-Use` | **unset**, so verify | 227,579 rows [V] | See card | Medium (BFCL-like) | OLMo 3's tool-use SFT. Simple function calling. |
| 13 | `nvidia/Nemotron-SFT-Agentic-v2` (search subset) | CC-BY / Apache / MIT | 6,977 search trajectories plus tool-calling [V] | DeepSeek-V3.2; LLM-judge filtered [V] | Low | Small search-agent supplement. |
| ? | `togethercomputer/CoderForge-Preview` (`filtered_reward1`) | **unset** | 413k trajectory rows over 51k tasks [V/C] | Not stated in what I read | Medium | Test-verified; took Qwen3-32B from 23.0% to 59.4% on SWE-bench Verified [C]. **Include only after the license and teacher are confirmed.** |
| ✗ | `SWE-bench/SWE-smith-trajectories`, `allenai/TMax-SFT-16.5K`, GPT-5-nano subsets of `open-thoughts/AgentTrove` | MIT / ODC-BY / Apache | | Claude 3.7, Gemini 3.1 Pro, GPT-5-nano [V] | | Excluded by the closed-model-output policy. |
| ✗ | `Salesforce/APIGen-MT-5k`, `nvidia/ToolScale` | | | | **tau-bench domain overlap** | Excluded until audited against tau2 (§6.2). |

### 2.4 General chat, instruction following, science, safety (small)

| # | HF id | License [V] | Size | Teacher | Contamination | Why |
|---|---|---|---|---|---|---|
| 1 | `nvidia/Nemotron-SFT-Instruction-Following-Chat-v3` | ODC-BY / CC-BY / Apache / other | 20.3 GB [V] | gpt-oss-120b; the chat split uses human prompts from LMArena, LMSYS and WildChat [V] | **IFEval-style constraints: check** | Has reasoning on and off for the same data [C]. Best small IF/chat source. |
| 2 | `allenai/Dolci-Instruct-SFT` (non-tool) | ODC-BY | 2.15M rows [V], 3.1 GB | Mixed (Tülu 3 persona IF, OT3, safety, …) | IFEval / persona-IF: check | A proven non-reasoning chat mix. |
| 3 | `HuggingFaceTB/smoltalk2` (SFT configs) | **unset** (per-subset) | 87.7 GB including mid-training configs [V] | Qwen3-32B and others | Low-medium | SmolLM3's dual-mode SFT data, at our scale. |
| 4 | `nvidia/Nemotron-SFT-Science-v2` | CC-BY-SA-4.0 | 52.7 GB [V] | gpt-oss, Kimi-K2, DeepSeek-V3.2 [V] | **GPQA / MMLU risk** | STEM breadth; small slice. |
| 5 | `nvidia/Nemotron-System-User-Instruction-Hierarchy-v1` | CC-BY-4.0 | Small [V] | Qwen3.5-27B [V] | Low | Teaches system-prompt precedence, which agents need. |
| 6 | `nvidia/Nemotron-SFT-Safety-v2` | (check) | Small | | Low | A minimal safety floor. |
| 7 | `nvidia/Nemotron-SFT-Long-Context-Transduction-v1` | OpenMDW-1.1 | 1.2 GB [V]; prompts targeted at 2k–131k [V] | See card | RULER-like: check templates | Keeps the 256k ability through SFT. |
| alt | `nvidia/Nemotron-Cascade-2-SFT-Data` | NVIDIA Open Model License | 593 GB [V]: math 5.2M, science 2.7M, chat 14.0M, IF 0.8M, conversational agent 0.8M, SWE 0.44M, terminal 0.8M samples [V] | Mixed | Mixed | A complete single-source mix. It is a fallback pool if a slice is short, but its license is NVIDIA's own. |
| alt | `allenai/Dolci-Think-SFT-Clean-v2` | ODC-BY | 2.05M rows, 19.2B tokens [V] | R1 / R1-0528 / QwQ / others | Medium | Clean, but R1-length traces. A fallback pool for science and chat thinking. |

---

## 3. Format, mix and hyperparameters

### 3.1 Chat template: native Qwen3

Token ids were verified today with the Qwen3 tokenizer, length 151,669 (padded to 151,936 in the
model):

| Token | Id | Role |
|---|---|---|
| `<\|endoftext\|>` | 151643 | Document separator and padding; one at the start of each packed conversation |
| `<\|im_start\|>` / `<\|im_end\|>` | 151644 / 151645 | `<\|im_end\|>` is the chat stop token at inference |
| `<think>` / `</think>` | 151667 / 151668 | |
| `<tool_call>` / `</tool_call>` | 151657 / 151658 | |
| `<tool_response>` / `</tool_response>` | 151665 / 151666 | |

```
<|endoftext|><|im_start|>system
reasoning: medium
# Tools
<tools>{json schema}…</tools>
…system text…<|im_end|>
<|im_start|>user
Fix the failing test in …<|im_end|>
<|im_start|>assistant
<think>
…short plan…
</think>

<tool_call>
{"name": "bash", "arguments": {"command": "pytest -x tests/test_io.py"}}
</tool_call><|im_end|>
<|im_start|>user
<tool_response>
…stdout…
</tool_response><|im_end|>
<|im_start|>assistant
<think>
…
</think>

Done: …<|im_end|>
```

- **Thinking modes:**
  - **Off:** `reasoning: off`. The prompt ends with `<|im_start|>assistant\n<think>\n\n</think>\n\n`,
    as in Qwen3 with `enable_thinking=False`. That prefill is **not supervised**.
  - **On:** `low|medium|high`. The model generates `<think>` itself.
  - **No tag:** defaults to `medium`. A random 10% of think samples drop the tag so that a bare
    prompt still works.
- **History:** follow Qwen3. Reasoning from assistant turns *before the last user message* is
  stripped. Reasoning *within the current agent loop* (after the last user message) is kept. A
  whole SWE trajectory therefore renders once, with every step's thinking supervised.
- **Tools:** use the Qwen3 / Hermes format exactly, so the vLLM and SGLang `hermes` parsers, BFCL
  and tau2 work unchanged.
- **Initialise the new special-token rows before step 0.** Those eight tokens were very likely never
  seen in pretraining or mid-training, so their rows are whatever initialisation and weight decay
  left. Check their norms, then set the embedding and LM-head rows to the mean of the trained rows
  (plus a small amount of noise).

### 3.2 Loss masking

- **Supervised:**
  - every token of an assistant turn: the `<think>` block, the answer, `<tool_call>` JSON and the
    closing `<|im_end|>`;
  - the `\n` after `<|im_end|>`, so the model learns to stop.
- **Masked:**
  - system, user and tool-response turns (tool responses sit inside the user role);
  - the no-think `<think>\n\n</think>` prefill;
  - padding and the `<|endoftext|>` separators.
- **Failed tool calls:** inside successful trajectories they stay supervised, because recovery is a
  skill. Unsuccessful trajectories are not trained (§4.6).
- **Normalization:** loss is a token mean over all supervised tokens in the global batch, which is
  already how `long_context.py` normalises. Long traces would dominate the gradient, so control
  that with **token budgets per source**, not per-sample weights.
- **MTP head:** keep it (coefficient 0.1) on the same mask, since it serves speculative decoding.
  Keep router aux 1e-3, quantile balancing and z-loss 1e-4.

### 3.3 Sequence lengths and packing

- **Two stages:**

  | | Share of tokens | Row length | Data |
  |---|---|---|---|
  | S1 | 85% | 32,768 | Everything that fits |
  | S2 | Final 15%, during the decay | 131,072 | Every example of 32k-128k, a ≤256k long-context slice, and a 50% replay of the S1 mix |

  This follows Cascade-2's single packed stage, staged here for memory.
- **Packing:** offline best-fit packing with no splitting of a conversation.
  - **Never truncate.** `render_conversation` currently truncates silently. A truncated trace
    teaches the model not to stop, so drop the example or route it to S2.
- **Per-conversation masking:** each conversation starts at `<|endoftext|>`. Reset RoPE positions
  with `document_positions`, and use a **document attention mask** in F, G, P and S layers, with
  P-layer top-k selection restricted to the same conversation.
  - Pretraining packed without a document mask. For SFT, cross-conversation attention leaks
    answers between conversations, and top-k selection makes it worse.
  - If the mask is not ready, a fallback is one conversation per row up to 32k, which costs
    padding. Measure that padding against the packed version.

### 3.4 Optimizer and schedule (from the Muon base)

Moonlight reports that Muon-pretrained models fine-tune best with Muon [P]. Keep the stage-1
parameter groups and scale every LR together.

| Setting | Value |
|---|---|
| Muon peak LR | **3e-4** (0.1 x stage-1's 3e-3, Moonlight units). Sweep {1.5e-4, 3e-4, 6e-4}. |
| AdamW groups | x0.1 of stage-1 effective values: small matrices 2.6e-4, LM head 5.2e-4, embedding 1.96e-2, norms and scalars 5e-4 |
| n-gram tables | x0.05 (9.8e-3), WD 0. They hold 5.6B parameters at a huge base LR; slow them so SFT does not overwrite them. |
| Muon WD | 0.1 (inert at this LR x steps). Momentum 0.95. Grad clip 0.5. |
| Batch | 72 x 32k = 2.36M tokens per step in S1. S2 keeps about the same tokens per step (18 x 128k). |
| Schedule | 150-step warmup, constant, linear decay to 0 over the last 30% (S2 sits inside the decay). |
| Epochs | 1.0 over the 16B mix. Small verified pools are repeated inside the mix (§3.5). If evals still rise at the end, run a 1.5-epoch variant (Cascade-2's optimum). |
| Final weights | Uniform average of the last 3 checkpoints (spaced 250 steps apart in the decay). Optionally soup 2 seeds or LRs. |

**Pilot first:** 1B tokens, the full mix scaled down, 3 LRs, on a fraction of the cluster. Pick the
LR by the §5 SFT-lite suite, not by loss.

### 3.5 The mix: 16B token-passes, Qwen3 tokens after filtering

| Slice | Source | Tokens | Passes | Mode |
|---|---|---|---|---|
| **Math 4.6B** | Nemotron-Math-v2 (gpt-oss low/medium/high ± TIR) | 2.6B | 1 | Think, effort-tagged |
| | Nemotron-SFT-Math-v4 (V4-Pro, thinking ≤16k) | 1.2B | 1 | Think, mostly high |
| | Nemotron-Math-Proofs-v3-SFT | 0.2B | 1 | Think |
| | No-think math (final solutions of Math-v2 medium, think stripped, kept if answer correct) | 0.6B | 1 | Off |
| **Code 3.3B** | Nemotron-SFT-Competitive-Programming-v2 (Python 80%, C++ 20%; ≤16k) | 1.9B | 1 | Think |
| | Dolci-Think-SFT-Python (after license check) | 0.8B | 1 | Think |
| | Code no-think (Dolci-Instruct, smoltalk2, IF-Chat-v3 code) | 0.6B | 1 | Off |
| **Agentic 5.2B** | Open-SWE-Traces, `resolved==1`, low/medium effort; OpenHands + mini-swe-agent + 20% Claude Code / OpenCode harnesses | 1.6B | 1 | Think |
| | Nemotron-SFT-SWE-v3 / v3.5 | 0.5B | 1 | Think |
| | SWE-rebench-openhands (resolved) + Kwai SWE-smith mini-swe-agent | 0.5B | 1 | Mixed |
| | Nemotron-Terminal-Corpus | 0.5B | 1 | Think |
| | OpenThoughts-Agent-SFT-100K | 0.3B | 1 | Think |
| | Nemotron-SFT-OpenCode-v1 | 0.2B | 1 | Think |
| | Nemotron-SFT-Agentic-v4 | 0.5B | 1 | Mixed |
| | Toucan SFT view (deduped against mid-training) | 0.4B | 1 | Mixed |
| | UltraData-SFT-Agent-2609 | 0.4B | 1 | Mixed |
| | Dolci-Instruct-SFT-Tool-Use | 0.2B | 2 | Off |
| | Nemotron-SFT-Agentic-v2 search + Instruction-Hierarchy | 0.1B | 2 | Mixed |
| **General 1.8B** | Nemotron IF-Chat-v3 (on and off for the same prompts) | 0.6B | 1 | Both |
| | Dolci-Instruct-SFT (non-tool) | 0.4B | 1 | Off |
| | smoltalk2 SFT (think and no_think) | 0.3B | 1 | Both |
| | Nemotron-SFT-Science-v2 | 0.4B | 1 | Think |
| | Safety-v2 + identity (own, about 300 rows x5) | 0.1B | 1-5 | Off |
| **Long 0.8B** (S2) | Nemotron Long-Context-Transduction-v1 | 0.3B | 1 | Off |
| | SWE / terminal trajectories of 32k-128k (from the agentic pools, kept out of S1) | 0.3B | 1 | Think |
| | Own long-document QA on documents disjoint from validation (not RULER templates) | 0.2B | 1 | Both |
| **Budget truncation 0.3B** | Made from math and code think samples (§4.4) | 0.3B | 1 | Think |
| **Total** | | **16.0B** | | About 25% of tokens are off |

**Size:**
- The size sits between SmolLM3 (about 2B tokens per SFT pass, 3B dense) and OLMo 3 7B Think (about
  20-48B).
- Small models gain from more verified reasoning samples (OpenThoughts scaling), but every
  extra long-trace token makes the model more verbose.
- **Scale up only if the pilot shows gains** on AIME, LiveCodeBench and SWE-mini without the mean
  output length rising.

---

## 4. Token efficiency at SFT time

1. **Length caps by domain.** Thinking caps:

   | Domain | Thinking cap |
   |---|---|
   | Math / code at high effort | ≤16k |
   | Math / code at medium effort | ≤6k |
   | Math / code at low effort | ≤1.5k |
   | Chat / IF | ≤2k |
   | Each agent step | ≤2k |

   The answer after `</think>` is capped at ≤1.5k for math, ≤4k for code, and the source's p90 for
   chat. Drop examples over the cap; never truncate them.
2. **Choose the shortest correct trace, with care.** For each prompt with N≥2 verified-correct
   samples:
   - keep the **shortest one at or above the 25th percentile** of correct lengths, not the absolute
     minimum (STOP; absolute minimum loses accuracy);
   - for hard problems (pass rate below 0.3 where metadata exists) keep up to 2 diverse correct
     samples.
   - Math-v2 gives multiple efforts per problem, so choose per effort.
3. **Hindsight effort labels.** Assign `low|medium|high` from the measured thinking length (≤1.5k,
   ≤6k, >6k) after filtering, not from the teacher's setting. Then `low` always means short. Balance
   so that each label covers every domain.
4. **Budget-truncation examples (about 5% of think samples, matching Nemotron Nano 2):**
   - Cut thinking at a random budget B ∈ [256, 0.7·len].
   - Append `\n\nI have to answer now within my budget.\n</think>\n\n` and the teacher's final answer.
   - Keep the sample only if that answer is still correct when rechecked from the truncated
     reasoning. Use a cheap judge, or keep it only for problems with pass rate ≥0.5.
   - At inference, budget forcing injects the same phrase.
5. **Pair on and off for the same prompt.** For about 30% of math, code and IF prompts, include both
   a think answer and an off answer (Llama-Nemotron style). The switch then becomes a clean
   contrast.
6. **Difficulty-adaptive effort.**
   - Easy prompts (teacher pass rate ≥0.9, or GSM8K-level): train only `low` or `off`.
   - Hard prompts: `medium` or `high`.
   - This keeps the model from spending 4k tokens on arithmetic.
7. **Quality filters.** Drop traces that:
   - are malformed, with zero or several `<think>` or no `</think>`;
   - have empty thinking;
   - contain literal control tokens or stop strings (Dolci Clean-v2 categories);
   - have a repeated 20-gram ≥3 times in the thinking;
   - have more than 15 "wait"/"alternatively"-style restarts per 1k thinking tokens;
   - hit the teacher's length limit (truncated);
   - have a final answer ≥2x the domain's median length (the post-think length transfer).
8. **Measure efficiency, not only accuracy.** Every SFT eval reports mean and p90 output tokens.
   Math and code also get accuracy at forced budgets of 1k, 4k and 16k.

---

## 5. Eval suite

### 5.1 Tooling to build first

- **(a) KV-cache incremental decode for HybridCED.** Cache:
  - per-layer K/V for F layers;
  - a ring buffer of 128 for S layers;
  - G-layer K/V, which come from the final encoder output, so encoder layers are cached causally;
  - for P layers, recompute top-k selection per step from the cached G scores over the cached keys;
  - for n-gram modules, the last 2 tokens;
  - mHC streams are per-token, so nothing is cached for them.
- **(b) `scripts/eval/serve.py`:** an OpenAI-compatible `/v1/chat/completions` server.
  - Continuous batching, the Qwen3 template, `reasoning` parameter to tag, a Hermes tool-call
    parser, `reasoning_content` split out, `max_thinking_tokens` budget forcing, stop on
    `<|im_end|>`.
  - The weights (23.85B bf16, about 48 GB) fit one 80 GB A100/H100, so one replica runs per GPU on
    the A100 ablation server.
  - A vLLM model port is the long-term path, but (a) and (b) unblock everything.

**Until then:** `scripts/eval/ohara_lm.py` (`--model ohara`) handles log-likelihood tasks and short
generation tasks (≤512 tokens). Its decoding without a cache is O(n²), so it is fine for GSM8K and
HumanEval completions and unusable for reasoning evals.

### 5.2 What to run at each stage

| Stage | Task | Setting | Harness | Cost (1 A100) [E] |
|---|---|---|---|---|
| **After mid-training** (base) | Existing `full` tier: CORE, Paloma, our bpb | as is | `scripts/eval/evaluate.py` | as now |
| | MMLU 5-shot, GSM8K 8-shot CoT, MATH-500 4-shot (Minerva) | greedy | `lm_eval --model ohara` (`mmlu`, `gsm8k_cot`, `minerva_math500` or a custom yaml) | <1 h |
| | HumanEval+ / MBPP+ base completion | greedy pass@1 | `lm_eval --model ohara --tasks humaneval_plus,mbpp_plus` (check `lm_eval --tasks list`) or EvalPlus | <1 h |
| | CRUXEval-O; code and math bpb on held-out data | | lm-eval | small |
| **After context extension** | RULER at 4k/32k/64k/128k/256k (13 tasks, 100 per length) | base, no template | lm-eval `ruler` group with `--metadata '{"max_seq_lengths":[…]}'`, or NVIDIA RULER against `serve.py` | 2-6 h at 256k |
| | HELMET subset: recall, RAG, re-rank, ICL, LongQA at 32k/128k | base | princeton-nlp/HELMET, OpenAI-compatible endpoint | 2-4 h |
| | **Short-context regression**: CORE, MMLU, GSM8K, HumanEval+ against the mid-train checkpoint | | as above | <1 h |
| **After SFT** (both modes, plus `low`/`high` for math and code) | GSM8K (off), MATH-500, **AIME 2025 + AIME 2026** | avg@16, T=0.6, top-p 0.95, 32k max | evalchemy (`AIME25`, `MATH500`, …) via `serve.py`, or lm-eval `local-chat-completions --apply_chat_template` | AIME: about 30x2x16 x ≤16k tokens per run, ≈1 h |
| | HumanEval+ / MBPP+ | greedy | `evalplus.evaluate --backend openai --base-url http://host:8000/v1 --dataset humaneval --greedy` | <30 min |
| | **LiveCodeBench v6**, problems **after the SFT data cutoff only** (for example 2026-03 onward) | pass@1, n=4 | `lcb_runner` with an OpenAI-compatible model entry, `--start_date` | 1-2 h |
| | **BFCL v4** (simple, multiple, parallel, irrelevance, live, multi-turn; skip web-search and memory) | native function calling | `bfcl-eval` with an OpenAI-compatible handler (Qwen/Hermes FC handler pointed at `serve.py`) | <1 h |
| | **tau2-bench** (retail, airline, telecom) | 1 trial | `tau2 run --agent-llm openai/ohara --user-llm <self-hosted gpt-oss-120b>` | 1-3 h plus user-simulator GPU |
| | **SWE-bench Verified mini** (50-instance community subset, or a fixed seed-0 50-sample of Verified) | mini-swe-agent, 100 steps, 128k | `mini-extra swebench --subset verified --slice …` + local Docker harness on a CPU box (**not GB300**) | 2-4 h; 16-core Docker |
| | MMLU (5-shot log-likelihood, plus MMLU-Redux 0-shot generated), IFEval, GPQA-Diamond | | lm-eval (`ifeval`, `mmlu`), evalchemy (`GPQADiamond`) | <1 h |
| | RULER 32k/128k in chat mode; HELMET recall | | as above | 2 h |
| | **Efficiency metrics:** mean and p90 output tokens, accuracy at forced 1k/4k/16k | | from the logs | free |

**SFT-lite** for LR sweeps and pilots: MATH-500 at medium effort, AIME25 avg@4, HumanEval+,
LCB-recent (100 problems), BFCL simple+multiple+live, IFEval, and the SWE-mini first 20 instances.
It takes about 3 h on 1 A100.

---

## 6. Data preparation

### 6.1 Pipeline

All of this runs on the A100 or CPU boxes. Nothing touches the GB300 cluster.

1. **Download.** `snapshot_download` pinned to a revision, recorded in `sources.json`. Only the
   configs and subsets in §3.5. Start Math-v2 with only the problems that §4 selection needs.
2. **Normalize** to one schema per row:
   `{id, source, revision, task_family_id, license, teacher, effort_raw, messages:[{role, content, reasoning_content?, tool_calls?, tool_call_id?}], tools?, verified:{kind, passed, resolved}, meta}`.
   Per-source adapters convert OpenHands, SWE-agent and mini-swe-agent action formats into native
   Qwen3 tool calls, with tool schemas restated in the system prompt.
3. **Filter**, in this order:
   - license and teacher policy;
   - `verified`: math answer match, code tests passed, `resolved==1` for SWE, the outcome flag for
     agents;
   - structural validity: template round-trip, JSON-parsable tool calls, call and response
     pairing;
   - the §4 quality and length filters;
   - shortest-correct selection;
   - hindsight effort labels.
4. **Dedup.**
   - Exact hash of normalised prompt and of response.
   - MinHash on prompts within and across sources (Math-v2, v3 and v4 share problems; OCR-2 and
     Comp-Prog-v2 share questions; SWE-Hero, R2E and Open-SWE share tasks).
   - Against the mid-training registry: drop identical responses already trained as text.
5. **Decontaminate** (§6.2), with a log of every removal.
6. **Render and tokenize** with the frozen template version: ids plus a mask. Measure lengths, and
   route each example to S1 (≤32k), S2 (≤128k) or a separate ≤256k long-context file.
7. **Pack** offline (best-fit, no splits) to `.bin` (uint32 ids) + `.mask.bin` (uint8) + `.docs.npy`
   (conversation start offsets). The sidecar holds the tokenizer fingerprint
   (`tokenbin.tokenizer_fingerprint`), the template hash, per-source token counts and the
   mode/effort histogram.
8. **Sample-audit** 50 rendered examples per source with `chat.visualize`, which shows the mask
   colours.

### 6.2 Decontamination against the §5 suite

Extend `scripts/data/decontam.py` `eval_items()`. It currently covers GSM8K, MATH, MMLU, HellaSwag,
ARC, PIQA, WinoGrande, HumanEval and MBPP. Add:
- MATH-500, AIME 2024-2026, AMC 2023-2025, HMMT 2025-2026;
- HumanEval+ and MBPP+ (EvalPlus);
- LiveCodeBench (all problems in the evaluated window), CRUXEval;
- BFCL v4 prompts and function docs, tau2 task goals and policies;
- SWE-bench Verified problem statements and patches;
- IFEval prompts, GPQA, MMLU-Redux;
- RULER and HELMET templates.

Then add layers that 13-gram matching misses:

| Benchmark | Rule |
|---|---|
| SWE-bench Verified | Drop every trajectory whose **repo** is one of the 12 Verified repos, as Nemotron-Cascade-SWE did, and also by instance and PR id. This is stricter than instance level, and the coverage it loses is disclosed. |
| LiveCodeBench | Drop competitive-programming problems whose contest date falls in or after the eval window, or whose platform/contest id matches an evaluated problem. Freeze the window before data prep. |
| AIME / AMC / HMMT | Exact and normalised problem-text hash, plus the 13-gram rule run on **user turns only** (problem texts are short). Remove all samples of a matched problem family, including rephrasings. |
| tau2 / BFCL | Drop any source whose card declares tau-bench or BFCL lineage (APIGen-MT, ToolScale) until audited. Match on exact goal and action sequence. |
| IFEval | Exact prompt match. Do not drop data only because it uses the same constraint types. |
| Scope | Run the n-gram scan on the **rendered conversation**, not only on the response. |

---

## 7. Code changes

### 7.1 `ohara/sft.py` and `ohara/chat.py`

1. **Template.** Replace the nanochat tokens with the native Qwen3 template (§3.1). Messages carry
   `system`, `user`, `assistant` (with `reasoning_content` and `tool_calls`) and `tool`. The
   `reasoning` tag goes in the system prompt.
   - Remove `add_chat_tokens` and `resize_token_embeddings` from the SFT path.
   - Keep the old path behind a flag for the Llama/nanochat models.
2. **`normalize_messages`.** It currently folds the system message into the first user turn and
   requires strict user/assistant alternation. Instead:
   - keep `system`;
   - allow consecutive assistant and tool steps;
   - validate that every tool call has a matching tool response.
3. **`render_conversation`.** Return ids and mask under the §3.2 rules: think supervised, no-think
   prefill masked, tool responses masked, the `\n` after `<|im_end|>` supervised.
   - Replace silent truncation with an error so the caller can route the example by length.
   - Add a `history_reasoning="strip_before_last_user"` option.
4. **Sources.** Replace the eager `smoltalk_conversations`, `gsm8k_conversations` and
   `mmlu_conversations` lists with an offline prep script, `scripts/data/sft_prep.py`, that applies
   §6.1. At 16B tokens and millions of rows, the in-memory `build_mixture`
   (`list[Conversation]`) and the runtime render cost do not scale.
5. **Packed SFT corpus.** Add `write_sft_bin` / `SFTBin` in `ohara/tokenbin.py`: a uint32 ids bin, a
   uint8 mask bin and a docs offsets array, with a sidecar that extends today's (fingerprint, count,
   dtype) with the template hash and source stats.
   - Rows are already packed to S1 or S2 length, so the loader only slices.
6. **Loader integration.** Add an `sft_packed` source type to the `ohara/pretrain` manifest and
   `MixtureBatches`:
   - per-source quotas and passes;
   - Feistel order and elastic resume, reusing stage-1 machinery;
   - yields `(inputs, targets with -1 where mask==0, doc_starts)`.
   This retires `ConversationDataset` for HybridCED runs.
7. **Trainer config.** Add an `sft` stage preset:
   - `init_from` the context-extension checkpoint;
   - new LR scales per group (§3.4) and an `ngram_lr_scale`;
   - S1 → S2 stages;
   - checkpoint averaging at the end (`scripts/…/average_checkpoints.py`).
8. **Special-token initialisation.** One-shot in `init_from`: when `sft.init_special_tokens` is
   true, set the embedding and LM-head rows for ids
   151644/151645/151657/151658/151665/151666/151667/151668 to the mean of the trained rows plus
   noise. Log their norms before and after.
9. **Document masking in HybridCED.**
   - Use per-row `doc_starts` to build block-causal masks for F/G/P attention: flex-attention
     `BlockMask` or varlen.
   - In S layers, mask across documents.
   - Restrict P-layer top-k selection to keys in the same document.
   - Reset positions per document (`document_positions` exists).
   This is the largest change. Unit-test it by checking that a packed row's logits equal each
   conversation run alone.
10. **Metrics.** Log loss split by source and by segment (think, answer, tool-call). Also log the
    supervised-token fraction per batch and expert load on supervised tokens.
11. **Eval tooling.** Add KV-cache decode in `ohara/models/hybrid` and `scripts/eval/serve.py`
    (§5.1). Add `--apply_chat_template` support to `ohara_lm.py` for SFT models, with stop on
    `<|im_end|>` 151645.
12. **Tests:**
    - template round-trip against `transformers` `apply_chat_template` for Qwen3 (byte-identical,
      including tools);
    - mask golden files for no-think, multi-turn and agentic examples;
    - packed versus unpacked equality.

---

## 8. Risks and open questions

- **No RL.** The 2505.07961 finding (SFT models do not know when to stop) applies to us fully.
  Expect longer outputs than an RL-tuned model at equal accuracy. The §4 filters, effort tags and
  budget forcing are the only levers.
- **The S2 decay sits on agentic and long data.** That could bias the final checkpoint toward
  agent style. The 50% S1 replay is meant to stop this; check IFEval and chat.
- **Licenses need sign-off before use:**
  - unset license fields: Dolci-Think-SFT-Python, Dolci-Instruct-SFT-Tool-Use, smoltalk2,
    CoderForge;
  - NVIDIA Open Model License: Cascade-2;
  - OpenMDW: Agentic-v4, Long-Context-Transduction;
  - CC-BY-SA rows.
- **The token supply figures are estimates [E].** The prep script's first pass must report real
  post-filter counts per source. If a slice is short, take more from Math-v2, Comp-Prog-v2 or
  Open-SWE before changing the domain shares.

## Sources

- Hugging Face dataset cards, read 2026-11-05 and saved under `scratch/opus_post/cards/`. Every id in §2.
- Qwen3 Technical Report, arXiv 2505.09388.
- [SmolLM3 blog](https://huggingface.co/blog/smollm3).
- OLMo 3 Technical Report, arXiv 2512.13961.
- [Olmo Hybrid, arXiv 2604.03444](https://arxiv.org/pdf/2604.03444): SFT hyperparameter table.
- [Nemotron Nano 2, arXiv 2508.14444](https://arxiv.org/html/2508.14444v3).
- [Nemotron-Cascade 2, arXiv 2603.19220](https://arxiv.org/html/2603.19220v2) and
  [the Cascade-2 SFT card](https://huggingface.co/datasets/nvidia/Nemotron-Cascade-2-SFT-Data).
- OpenThoughts, arXiv 2506.04178.
- Small Models Struggle to Learn from Strong Reasoners, arXiv 2502.12143.
- [Token-efficiency of reasoning models, arXiv 2505.07961](https://arxiv.org/html/2505.07961v2).
- [STOP, arXiv 2605.13165](https://arxiv.org/pdf/2605.13165).
- [When Internalization Fails, ACL Findings 2026](https://aclanthology.org/2026.findings-acl.734/).
- [Difficulty-aware CoT distillation, arXiv 2509.05226](https://arxiv.org/pdf/2509.05226).
- Kimi k1.5, arXiv 2501.12599.
- Moonlight (Muon is scalable), arXiv 2502.16982.
