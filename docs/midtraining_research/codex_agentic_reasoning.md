# Agentic and reasoning data for Ohara mid-training

Research date: **2026-11-05 UTC**. Scope: the agentic/reasoning slice of a 50B or 100B continuation at 4,096 tokens, followed by 32K–256K training. This is a research/design deliverable; no training, environment execution, dataset-scale download, or repository code modification was performed.

## Recommendation

Allocate **7.5B / 15B tokens (15%)** of the 50B / 100B runs to reasoning, function calling, and short agent tasks; add **5B / 10B supporting code tokens**, accounted separately. Keep the remaining **37.5B / 75B** for the broader knowledge, reading-comprehension, math, and web mixture. Prioritize OpenMathReasoning, commercially usable subsets of Nemotron post-training v1, OpenCodeReasoning, and Toucan. Most complete SWE traces belong in context extension, not in the 4K stream.

Use **ordinary-text role labels and reasoning/answer delimiters, all-token causal loss, one EOS per document**, and defer Qwen3 chat/thinking special-token training to SFT. Preserve structured originals so this choice is reversible. Do not blindly cut reasoning or agent trajectories at 4K. Create independently executable short tasks when short agent supply is insufficient. These are proposed choices for Ohara, not claims that every lab follows this recipe.

The default excludes gated data, noncommercial/research-only sets, unknown-license material, and unreviewed GPT/Claude-generated traces. Gated datasets require explicit user sign-off; a permissive mirror does not bypass that requirement. Other exclusions reflect the proposed commercial-compatible policy, not an instruction to seek blanket approval before doing research.

## 1. Repository facts and implications

Sources read: [OHARA.md](../OHARA.md), [sources.py](../../scripts/data/sources.py), [tokenizer.py](../../ohara/tokenizer.py), [data.py](../../ohara/pretrain/data.py), and [decontam.py](../../scripts/data/decontam.py).

- Ohara-D28-A1B has 23.85B total parameters and about 0.98B active backbone matrix parameters; its untied LM head brings active matrix parameters to about 1.25B. Stage 1 consumed 300B tokens at 4K.
- Qwen3 tokens are stored as `uint32`; documents end in `<|endoftext|>` = **151643**, without BOS. Existing chat/thinking token vocabulary entries have not been deliberately trained as a protocol.
- “No instruction data” needs a qualification: there was no deliberate chat/agent training, but the stage-1 **Dolmino decay component includes instruction/FLAN-format material**. Avoid claiming zero instruction exposure or treating Dolmino as a disjoint new source.
- BoolQ 0.714 and MMLU-cloze 0.473 motivate reading comprehension, concise grounded QA, and science/general reasoning, alongside code/math. BoolQ was not decontaminated in stage 1. New filtering cannot undo previous exposure; publish that limitation.
- The pre-decay checkpoint is around **210B**, not 300B tokens. A 50B/100B branch from it has about **260B/310B cumulative tokens**. Compare against a matched continuation control as well as the 300B final checkpoint; otherwise data gains are confounded by token count and decay history.
- Stage 1 accidentally configured the n-gram reset EOS as 50256. Its checkpoints retain that historical configuration. Treat switching to 151643 as a separately tested compatibility change when resuming, not as an unnoticed data cleanup. This report changes no configuration.
- The current mixture loader slices flat token streams into fixed windows. **Adding EOS does not make packing trajectory-aware.** A new serializer/packer or pre-aligned trajectory shards are required before claiming intact 4K examples.

## 2. Verification and token-estimation method

Every HF dataset ID linked in the survey below was checked through the **anonymous Hub dataset API**, not inferred from a paper title. Metadata and cards were recorded with a revision SHA. Gating means the actual `gated` API field: `false`, `auto`, or `manual`; public landing pages alone do not establish ungated access.

Evidence is retained under:

`/mnt/HC_Volume_106662354/home/joey/scratch/codex_mid/agentic_reasoning_D7RtGmaZ/`

This new directory contains small cards/API responses, bounded viewer samples, the Qwen3 tokenizer, report HTML/text, and research scripts. All downloaded samples were read with `uv run --no-sync --frozen python -I`; no downloaded scripts were executed. No credentials or gate acceptance were used. `ref/` was untouched.

### What the numbers mean

- **M**: measured from small samples with the Qwen3 tokenizer. Initially eight rows at offsets 0%, 25%, 50%, and 75% of each selected viewer split: normally **n=32**. A few have n=24 after endpoint failures.
- **F**: a fallback of up to eight **first rows**, used after viewer 429 responses. These are particularly biased; truncated cells were excluded, sometimes leaving only two to five records. Do not mistake those estimates for representative corpus statistics.
- **P**: published counts or sizes, with an explicitly approximate conversion. When no sample was available, ranges use document count × a stated plausible mean, or uncompressed text bytes ÷ approximately **3–5 bytes/Qwen3 token**. They are capacity estimates, not measured supplies.
- **U**: no defensible length distribution was obtained. A qualitative “long expected” is a prior, not an observed percentage. For production, compute a streaming histogram after serialization and filtering.
- Token counts include prompts, schemas, assistant content, and tool observations, but exclude evaluation logs, duplicated final patches outside the conversation, hidden answers/tests, UUIDs, and scoring metadata. Samples were normalized to a lightweight ChatML-like measurement representation; proposed ordinary-text serialization has different overhead. Recount before training.
- Percentages over 4K refer to **whole records**, not assistant output alone. Their token share is usually much greater. Sampled lengths include inherently incomplete source generations; “viewer not truncated” does **not** mean the teacher finished reasoning.
- The tokenizer file came from `Qwen/Qwen3-0.6B`; its SHA-256 is `aeb13307a71acd8fe81861d94ad54ab689df773318809eed3cbe794b4492dae4`. Verify exact equality with the training tokenizer before final accounting.
- Viewer metadata can be **partial, failed, stale, or additive across duplicate configurations**. `/rows` samples were not independently proven to correspond to the pinned Hub SHA. Pin the actual files for production. Zero viewer rows is not zero corpus size.
- Estimates below are **before** deduplication, licensing filters, success filters, completion checks, and benchmark removal. Do not sum overlapping datasets into a claimed unique pool. Small nonrandom samples justify rough order-of-magnitude planning only.

## 3. Survey: SWE and repository agents

All rows are ungated unless marked otherwise. License labels are publisher claims; underlying repository and teacher terms still apply. “Used by” distinguishes demonstrated training use from references merely listed on a card.

| HF ID | License / gating | Size and estimated Qwen3 tokens | Format | Generator | Length / >4K | Quality and disposition | Reports / demonstrated use |
|---|---|---|---|---|---|---|---|
| [SWE-bench/SWE-smith](https://huggingface.co/datasets/SWE-bench/SWE-smith) | MIT; ungated | 59,136 task records; **0 rollout tokens** until solved | Repo/commit, synthesized bug/task, tests, environment references | Procedural mutations and model-assisted task descriptions | Task-text length does not measure rollout length | Excellent own-generation substrate; repo licenses and held-out repo separation matter | [SWE-smith](https://arxiv.org/abs/2504.21798) |
| [SWE-bench/SWE-smith-trajectories](https://huggingface.co/datasets/SWE-bench/SWE-smith-trajectories) | MIT; ungated; proprietary-output provenance | 76,002 rows across `tool/xml/ticks`, **not 76K independent tasks**. `tool`: 24,100, **M ~0.72B** | JSON-encoded messages; alternative action serializations; patch and resolved flag | Claude 3.7/3.5 Sonnet and GPT-4o variants; inspect `model` | M `tool` p50 ~25K; **100% >4K**, n=32 | Card's historical 5,017 training trajectories is not current total. Pick one serialization; success-filter and review provider rights. Long-stage candidate only | SWE-smith; SWE-agent-LM-32B |
| [SWE-Gym/SWE-Gym](https://huggingface.co/datasets/SWE-Gym/SWE-Gym) | MIT; ungated | 2,438 executable tasks; **0 rollout tokens** | Issues, commits, test/environment metadata | Mined human repo history | U; not trajectories | Small useful real-task pool; do not substitute SWE-bench Verified tasks | [SWE-Gym](https://arxiv.org/abs/2412.21139) |
| [SWE-Gym/OpenHands-SFT-Trajectories](https://huggingface.co/datasets/SWE-Gym/OpenHands-SFT-Trajectories) | MIT; ungated | 491 successes; **M ~0.009B** | OpenHands messages; `train.success.oss` | GPT-4o and Claude 3.5 Sonnet off-policy trajectories (SWE-Gym paper) | M p50 ~17K; **100% >4K** | Good SFT seed, negligible bulk budget. `oss` split suffix does not identify the teacher as open-weight; proprietary-output rights hold | SWE-Gym Qwen2.5-Coder agents |
| [SWE-Gym/OpenHands-Sampled-Trajectories](https://huggingface.co/datasets/SWE-Gym/OpenHands-Sampled-Trajectories) | No explicit card license; ungated | 6,055 attempts; **M ~0.124B** | Messages, attempts, execution outcomes | GPT-4o/Claude and open-policy collection stages; trace-level provenance needed | M ~69% >4K; those carry ~97% of tokens | Includes many failures and overlaps the 491 successes. Hold for license/provenance resolution | SWE-Gym release |
| [nebius/SWE-rebench](https://huggingface.co/datasets/nebius/SWE-rebench) | CC-BY-4.0; ungated | 27,878 rows across `filtered/test`; **task inventory** | Real issue/PR, patch, tests, Docker references | Mined history; collection agents | U; not rollout lengths | Freeze an allowed training partition. Treat its test/leaderboard subset as evaluation if reporting SWE-rebench | [SWE-rebench](https://arxiv.org/abs/2505.20411) |
| [nebius/SWE-rebench-V2](https://huggingface.co/datasets/nebius/SWE-rebench-V2) | CC-BY-4.0; ungated | 32,079 executable tasks; no rollout budget | Multilingual repo tasks/environment metadata | Automated mining/setup | U | Additional generation substrate; current release is distinct from V1 and not a license to train on benchmark test tasks | Publisher V2 release; adoption not independently established here |
| [nebius/SWE-rebench-openhands-trajectories](https://huggingface.co/datasets/nebius/SWE-rebench-openhands-trajectories) | CC-BY-4.0; ungated | 67,074 attempts; 32,161 successes reported; **M ~3.91B all attempts** | Structured `trajectory`, call IDs, patch, `resolved`, generated-test checks | Qwen3-Coder-480B-A35B-Instruct | M p50 ~55K, p90 ~81K; **100% >4K** | Strong long-stage source; actual repository execution. Success-only tokens < all-attempt estimate. Useful generated-test validation metadata | [Nebius OpenHands report](https://nebius.com/blog/posts/openhands-trajectories-with-qwen3-coder-480b) |
| [nebius/SWE-agent-trajectories](https://huggingface.co/datasets/nebius/SWE-agent-trajectories) | CC-BY-4.0; ungated; Llama-derived rows need review | 80,036 attempts, 13,389 successes reported; **M ~2.00B** | SWE-agent-style text/actions, masks, evaluation logs | Qwen2.5-72B-Instruct and Llama3-70B-based policies | M p50 ~29K; **100% >4K** | Keep Qwen-provenance subset; parse roles (`ai`, `user` observations) correctly. Do not train on evaluator logs or failure labels as answers | [Training and search report](https://nebius.com/blog/posts/training-and-search-for-software-engineering-agents) |
| [R2E-Gym/R2E-Gym-V1](https://huggingface.co/datasets/R2E-Gym/R2E-Gym-V1) | Apache-2.0; ungated | 8,101 tasks; no rollout tokens | Repo/version, executable tasks and tests | Procedural environment construction | U | Good substrate for fresh verified traces; tasks differ from SFT trajectory release | [R2E-Gym](https://arxiv.org/abs/2504.07164) |
| [R2E-Gym/R2EGym-SFT-Trajectories](https://huggingface.co/datasets/R2E-Gym/R2EGym-SFT-Trajectories) | No explicit dataset-card license; ungated | 3,231 successful trajectories; **M ~0.036B** | OpenHands messages | Claude 3.5 Sonnet v2 | M p50 ~10K; **100% >4K** | Framework's Apache license is not automatically a data grant. Hold for provenance/license review | R2E-Gym trained agents |
| [zai-org/SWE-Dev-train](https://huggingface.co/datasets/zai-org/SWE-Dev-train) | No explicit card license; ungated | 20,147 SFT/RFT records; **M ~0.272B** across 17,871 SFT +2,276 RFT | Conversation stored under `input`; reward and fail-to-pass metadata | Open-model-based OpenHands pipeline; exact teacher by release/record, not reliably in card | M p50 ~12–13K across SFT/RFT; **100% >4K**, n=64 | Must parse nested input; no invented teacher assignment. Resolve license before use | [SWE-Dev](https://arxiv.org/abs/2506.07636) |
| [nvidia/Nemotron-SWE-v1](https://huggingface.co/datasets/nvidia/Nemotron-SWE-v1) | CC-BY-4.0 plus repository licenses; ungated | Card ~59K trajectories; viewer only 24,875 `r2e_gym` rows, partial. **M 1.32B for visible rows; P ~2–4B full** | Messages, tools, repo/task metadata | Qwen3-Coder-480B-A35B-Instruct | M visible p50 ~55K; **100% >4K** | Do not call viewer subset full dataset. Overlaps SWE-Gym/R2E-derived collections | Nemotron 3 ecosystem; publisher dataset card |
| [nvidia/Nemotron-SFT-SWE-v2](https://huggingface.co/datasets/nvidia/Nemotron-SFT-SWE-v2) | CC-BY-4.0 / Apache / MIT / BSD; ungated | Viewer conversion failed; count not established here; **tokens U** | `agentless`, `openhands_swe` | Mixed release pipeline; not established by small sample | U; expect long SWE context | Hold until schema, count, teacher, and overlap manifest are reconstructed | Publisher Nemotron release; no specific adoption claim made |
| [nvidia/Nemotron-SFT-SWE-v3](https://huggingface.co/datasets/nvidia/Nemotron-SFT-SWE-v3) | CC-BY-4.0 plus permissive repo licenses; ungated | 237,970 records; **M ~9.09B** | Messages spanning OpenHands, SWE-agent, mini-SWE-agent | **Not identified in card**; multi-harness does not identify teacher | M p50 ~38K, p90 ~58K; **100% >4K** | Large current option, but provenance incomplete; don't assign all rows Qwen teacher merely from earlier version | Card tagged Nemotron 3 Ultra; cited precursor papers do not prove they trained on this later release |
| [nvidia/SWE-Zero-openhands-trajectories](https://huggingface.co/datasets/nvidia/SWE-Zero-openhands-trajectories) | CC-BY-4.0 plus permissive repo licenses; ungated | 318,115 trajectories / 118,092 issues; **M ~9.95B**, n=24 | OpenHands interactions, model patches | Qwen3-Coder-480B-A35B-Instruct | M p50 ~28K; **100% >4K** | **Execution-free filtering** is not test-pass verification. Lower-priority than Hero; overlapping issues and attempts | [SWE-Zero/Hero report](https://arxiv.org/abs/2604.01496) |
| [nvidia/SWE-Hero-openhands-trajectories](https://huggingface.co/datasets/nvidia/SWE-Hero-openhands-trajectories) | CC-BY-4.0 plus permissive repo licenses; ungated | 34,269 trajectories / 11,766 issues; **M ~1.67B** | OpenHands traces and final patch | Qwen3-Coder-480B-A35B-Instruct | M p50 ~46K, p90 ~68K; **100% >4K** | Execution-filtered sibling; preferred long-stage supplement after cross-source dedup | SWE-Zero/Hero report |
| [Kwai-Klear/SWE-smith-mini_swe_agent_plus-trajectories-66k](https://huggingface.co/datasets/Kwai-Klear/SWE-smith-mini_swe_agent_plus-trajectories-66k) | MIT; ungated | 65,994; **M ~1.03B** | Bash/mini-SWE-agent-plus messages | Teacher not reliably established in card | M p50 ~15K; **100% >4K** | Success reported; heavy task overlap with SWE-smith; provenance hold until teacher known | Publisher Qwen3-8B data-scaling experiments |
| [SWE-Factory/DeepSWE-Agent-Kimi-K2-Trajectories-2.8K](https://huggingface.co/datasets/SWE-Factory/DeepSWE-Agent-Kimi-K2-Trajectories-2.8K) | MIT; ungated; teacher license still relevant | 2,809; **M ~0.059B** | DeepSWE-style messages | Kimi K2 | M p50 ~21K; **100% >4K** | Community Kimi-generated traces, **not Kimi-Dev's original training data** | Publisher release; not a Kimi-Dev training disclosure |
| [OpenHands/openhands-feedback](https://huggingface.co/datasets/OpenHands/openhands-feedback) | MIT; ungated | 275 feedback records; **P <0.02B** at <~70K/record | User feedback/event/session material | Heterogeneous real users/models | U | Small, privacy/provenance review required; not a verified-success corpus | OpenHands feedback collection; no demonstrated model-training use asserted |

**Kimi-Dev availability:** the [official repository](https://github.com/MoonshotAI/Kimi-Dev) releases weights, inference/evaluation code, and example results, and describes Docker-based RL with test-suite rewards. I did **not** identify a first-party HF training-trajectory corpus. Its SWE-bench evaluation artifacts must not be repurposed as training data. An HF search for “Kimi-Dev” returning third-party evaluation runs does not establish a training-data release.

## 4. Survey: terminal, CLI, personal and computer agents

| HF ID | License / gating | Size and estimated Qwen3 tokens | Format | Generator | Length / >4K | Quality and disposition | Reports / demonstrated use |
|---|---|---|---|---|---|---|---|
| [nvidia/Nemotron-Terminal-Corpus](https://huggingface.co/datasets/nvidia/Nemotron-Terminal-Corpus) | CC-BY-4.0; ungated; adapter inputs retain original terms | 366,154 trajectories: ~226K adapters + ~140K skill-based. **M ~2.22B skill-based alone; P ~4–8B whole pool** | Terminus-style conversations and terminal observations | DeepSeek-V3.2 | Skill samples p50 ~11–19K, **100% >4K**, n=88 across 3 configs; adapters unavailable in this sample run | Important source. Adapter rows are not necessarily independently test-verified. Filter protected benchmark tasks explicitly | [Terminal-Task-Gen / Nemotron-Terminal](https://arxiv.org/abs/2602.21193) |
| [nvidia/Nemotron-Terminal-Synthetic-Tasks](https://huggingface.co/datasets/nvidia/Nemotron-Terminal-Synthetic-Tasks) | CC-BY-4.0; ungated | Task bundles; **0 completed rollout tokens** | Instructions, shared Docker environment, tests | DeepSeek-V3.2 pipeline | U; task files != trajectory length | Useful own-generation substrate, not additive to corresponding corpus traces | Same Terminal-Task-Gen report |
| [m-a-p/TerminalTraj](https://huggingface.co/datasets/m-a-p/TerminalTraj) | No explicit card license; ungated | 20,000 released records; **M ~0.167B**; paper pipeline scale is larger than this release | `query`, messages | Strong-teacher pipeline; exact rollout generator not confirmed here | M p50 ~5K, p90 ~16K; **56% >4K** | Closest sampled source to usable short CLI traces, but license/provenance hold | [TerminalTraj](https://arxiv.org/abs/2602.01244) |
| [m-a-p/TerminalTraj-5k-instances](https://huggingface.co/datasets/m-a-p/TerminalTraj-5k-instances) | `other`; ungated | 5K named task-instance release; **0 rollout tokens** | Dockerized task packages | TerminalTraj pipeline | U | Check actual license; avoid interpreting “5k instances” as five thousand successful traces | TerminalTraj |
| [open-thoughts/OpenThoughts-Agent-v1-SFT](https://huggingface.co/datasets/open-thoughts/OpenThoughts-Agent-v1-SFT) | Apache-2.0; ungated | 15,209 records; **F ~0.061B**; first-eight extrapolation only | ShareGPT/Terminus conversations | QuantTrio/GLM-4.6-AWQ, hosted vLLM (card and sampled metadata) | F p50 ~4.4K; **63% >4K**, n=8 | Useful existing CLI curriculum; confirm task licenses and outcomes. GPT-5 Codex used as an optional task difficulty filter is **not** the rollout teacher | [OpenThoughts-Agent](https://www.open-thoughts.ai/blog/agent); OpenThinker-Agent-v1 |
| [open-thoughts/AgentTrove](https://huggingface.co/datasets/open-thoughts/AgentTrove) | Apache-2.0 compilation; ungated; mixed upstream/teacher terms | 1,696,847 rows from 219 sources; **P ~10–50B** at 6–30K/row | Terminus/ShareGPT interactions, source/teacher and result metadata | GLM-4.6/4.7, Kimi, MiniMax, Qwen, **GPT-5-family**, others | U for whole heterogeneous corpus; F samples only | Useful index, not blanket-approved training pool. Dedup Nemotron/SWE descendants and exclude evaluation sources and GPT rows | OpenThoughts-Agent ecosystem; release explicitly connects data collection |
| [open-thoughts/TaskTrove](https://huggingface.co/datasets/open-thoughts/TaskTrove) | Apache-2.0 compilation; ungated; underlying terms vary | ~1.91M viewer rows including deprecated view; **task inventory**, not rollout tokens | Task/environment/verifier metadata | Automated adaptation across task families | U | Freeze nondeprecated revision; audit verifier availability and benchmark ancestry | OpenThoughts-Agent task infrastructure |
| [nlile/misc-merged-claude-code-traces-v1](https://huggingface.co/datasets/nlile/misc-merged-claude-code-traces-v1) | No explicit card license; ungated | 32,133 normalized conversations; **P ~0.2–3B** assuming 6–100K/session | `messages_json`, system/tools JSON, logs, diffs | Mostly Claude Sonnet 4.5 and Haiku 4.5 per card | U; session fragments/empty outputs possible | Real public CLI traces exist; no reliable execution-success guarantee. **Exclude default**: provider rights, contributor consent, secrets and licensing | Community merge; no first-party training-use evidence |
| [choucsan/mimo-claude-code-traces-1k](https://huggingface.co/datasets/choucsan/mimo-claude-code-traces-1k) | MIT; ungated | 1,017; **P ~0.01–0.1B** at 10–100K/session | Claude-Code-style traces | MiMo-labelled collection; harness name does not prove Claude teacher | U | Community data; establish model, task ancestry, consent, and test outcomes first | Community release only |
| [trace-commons/agent-traces](https://huggingface.co/datasets/trace-commons/agent-traces) | CC-BY-4.0 compilation; ungated | Current viewer **30 sessions**, ~70.6MB memory; **P ~0.014–0.024B upper proxy**, includes duplicated representations | Native Claude Code/Codex/Cursor/pi/opencode session files and normalized table | Per-session provider/model; current preview mainly Claude Code | U; some very long sessions | Voluntary donated traces with best-effort scrubbing, not guaranteed anonymity or rights clearance. Metadata/trace duplication makes byte proxy an overestimate | Trace Commons release; research-use resource, not official Codex training dump |
| [PotatoHD/agent-coding-traces-public](https://huggingface.co/datasets/PotatoHD/agent-coding-traces-public) | `other`/mixed upstream licenses; ungated | 4,732 records; ~24.8MB memory; **P ~0.005–0.008B** | Preformatted text/source/lang | Codex and Claude Code collections; exact underlying models need row audit | U | Includes SWE-bench-Pro/R2E-Gym ancestry; reject protected benchmark rows. Not a default commercial input | Community compilation only |
| [SALT-NLP/SWE-chat](https://huggingface.co/datasets/SALT-NLP/SWE-chat) | ODC-BY; **auto-gated** | Relational tables of real sessions/turns/code; **tokens U**, don't count all table rows as conversations | Sessions, conversations, raw logs, commits, skills and context events | Claude Code, Codex, Gemini CLI and other user-selected models | U; no gated samples read | Strong research lead for authentic workflows; **explicit sign-off required**, plus privacy/provider analysis | [SWE-chat paper](https://arxiv.org/abs/2604.20779) |
| [xlangai/AgentTrek](https://huggingface.co/datasets/xlangai/AgentTrek) | No explicit dataset-card license; ungated | 52,594 viewer records; **P ~0.3–1.6B text** at 6–30K/record, images excluded | Browser actions/observations, multimodal components | Vision-language teacher pipeline; exact version not established here | U | Text-only Ohara cannot learn screenshot grounding directly. DOM/text observations can be useful after rights and fidelity checks | [AgentTrek](https://arxiv.org/abs/2412.09605) |

### OpenClaw: what exists and what does not follow from it

[OpenClaw](https://github.com/openclaw/openclaw) is an MIT-licensed, self-hostable **personal assistant runtime**, connecting messaging channels, tools, browser/computer actions, scheduling, memory, and agent workflows. It is not an LLM or a training dataset. [Skills](https://docs.openclaw.ai/tools/skills) are instruction packages, typically `SKILL.md` with supporting resources; they describe how to use capabilities, not successful action/observation rollouts.

[ClawHub](https://github.com/openclaw/clawhub) is its public skill/plugin registry. Current [CLI documentation](https://github.com/openclaw/clawhub/blob/main/docs/cli.md) describes MIT-0 publishing; check each downloaded version and incorporated third-party assets rather than assigning the registry's code license to every historical artifact. The historical `openclaw/skills` archive URL returned **404** during this research; do not base a collection plan on its continued availability.

OpenClaw has [local session persistence](https://docs.openclaw.ai/concepts/session), currently including SQLite storage and legacy JSONL import paths. Exportable local histories do not establish permission to publish private messages or train on them. Anonymous HF search found community seed/storage/evaluation datasets, **not a verified first-party, licensed, success-labelled OpenClaw rollout corpus**. This is a scoped search result, not proof that no community traces exist.

For Ohara, use reviewed skill instructions as **task-generation seeds**, then execute fresh tasks against local mail/calendar/contact/file/browser services with synthetic identities. Include missing-argument clarification, tool failure/retry, memory retrieval, scheduled-task interpretation, cancellation, permission boundaries, and avoiding instructions embedded in tool results. Do not ingest private backups, OAuth tokens, or live personal inboxes. Textual DOM/accessible-tree observations fit this model; pixel-coordinate trajectories without images are not a substitute for visual grounding.

## 5. Survey: tools and function calling

| HF ID | License / gating | Size and estimated Qwen3 tokens | Format | Generator | Length / >4K | Quality and disposition | Reports / demonstrated use |
|---|---|---|---|---|---|---|---|
| [Salesforce/xlam-function-calling-60k](https://huggingface.co/datasets/Salesforce/xlam-function-calling-60k) | CC-BY-4.0; **auto-gated now** | 60K; **P ~0.06–0.18B** at 1–3K/row | Query, candidate API specifications, structured answers | APIGen: DeepSeek-V2/Coder and Mixtral families | U; likely short relative to agent sessions, not measured | Strong single-turn tool baseline; **zero default budget** until sign-off. Don't substitute an ungated mirror silently | [APIGen](https://arxiv.org/abs/2406.18518), xLAM |
| [Salesforce/APIGen-MT-5k](https://huggingface.co/datasets/Salesforce/APIGen-MT-5k) | **CC-BY-NC-4.0**; ungated | 5K; **M ~0.028B** | Conversations, policy/system, tools, function calls/results | GPT-4o, DeepSeek-V3/R1 in generation/validation/interplay | M p50 ~5.4K; **88% >4K** | Noncommercial and proprietary-output risks; retail/airline policy resemblance requires tau-bench decontam | [APIGen-MT](https://arxiv.org/abs/2504.03601), xLAM-2 |
| [Team-ACE/ToolACE](https://huggingface.co/datasets/Team-ACE/ToolACE) | Apache-2.0; ungated | 11,300; **M ~0.011B** | System API definitions plus dialogue/function strings | Multi-agent synthesis; exact teacher not clearly disclosed in card/report passages checked | M p50 ~0.9K; **0% >4K**, n=32 | Good compact format diversity; small. Validate function-name/argument normalization and irrelevant-tool refusals; verify teacher before admission | [ToolACE](https://arxiv.org/abs/2409.00920) |
| [Agent-Ark/Toucan-1.5M](https://huggingface.co/datasets/Agent-Ark/Toucan-1.5M) | Apache-2.0; ungated | ~1.527M primary traces; **M ~7.77B**; additional 119K `SFT` is a curated view, not new unique mass | JSON/string messages, tools, MCP metadata; SFT view | Qwen3-32B, Kimi-K2, **GPT-OSS-120B** | M 34–38% >4K by teacher; ~71–79% of tokens; p50 ~2.5–3.1K | Best sampled short tool supply: ~1.86B short tokens before filters across primary views. Real MCP calls; errors are retained unless all calls fail. GPT-OSS is open-weight, not proprietary GPT-4o | [TOUCAN](https://arxiv.org/abs/2510.01179), Toucan fine-tuned Qwen models |
| [NousResearch/hermes-function-calling-v1](https://huggingface.co/datasets/NousResearch/hermes-function-calling-v1) | Apache-2.0; ungated; Glaive/upstream provenance varies | 11,578 rows across 5 configs; **M ~0.013B**, overlapping single/multiturn views | ShareGPT calls/results, JSON mode/extraction | Mixed synthetic/Glaive; exact per-row teacher not uniformly documented | M sampled configs p50 ~0.38–1.86K; **0% >4K** | Small adapter/calibration set; dedup configs; not all JSON extraction is tool use | Hermes release; exact external training adoption not established |
| [nvidia/Nemotron-Agentic-v1](https://huggingface.co/datasets/nvidia/Nemotron-Agentic-v1) | CC-BY-4.0; ungated | Card 335,122; viewer failed, not empty. **P ~1–4B** at 3–12K/record | Interactive-agent and tool-calling conversations | Qwen3-235B, Qwen3-32B, GPT-OSS-120B; multi-role simulation/judging | U | Useful candidate; simulated tool results are not verified real-world executions | Nemotron 3 Nano agentic release |
| [nvidia/Nemotron-SFT-Agentic-v2](https://huggingface.co/datasets/nvidia/Nemotron-SFT-Agentic-v2) | CC-BY-4.0 / Apache / MIT; ungated | Card 991,900 incl. 6,977 search; **P ~3–15B** at 3–15K/record | Interactive, tool-calling and search splits; heterogeneous nested schemas | Tool subset DeepSeek-V3.2/GLM-4.6; other components differ | U; search often ~10–30 calls, expected long | Viewer CastError is not absence. Prefer validated tool subset; dedup v1 inheritance | Nemotron dataset release; later SFT family |
| [nvidia/Nemotron-SFT-Agentic-v4](https://huggingface.co/datasets/nvidia/Nemotron-SFT-Agentic-v4) | **OpenMDW-1.1**; ungated | 634,664, 18.88GB storage; **P ~2–10B** at 3–16K/record, not compressed-byte conversion | Tools, messages, `reasoning_content`; knowledge-agent subset | Qwen3.5-397B-A17B, GLM-5.2 | U | New current alternative. New license requires its own review; no default substitution for CC-BY v1/v2 | October 2026 publisher release |
| [nvidia/Nemotron-Pretraining-SFT-v1](https://huggingface.co/datasets/nvidia/Nemotron-Pretraining-SFT-v1) | `other`; **manual-gated** | Tokens/count not verified without access | SFT-style pretraining mixture | Mixed synthetic | U | Relevant lead, **excluded pending explicit sign-off** and terms inspection | Nemotron pretraining-data release |

## 6. Survey: long reasoning, math, code and science

| HF ID | License / gating | Size and estimated Qwen3 tokens | Format | Generator | Length / >4K | Quality and disposition | Reports / demonstrated use |
|---|---|---|---|---|---|---|---|
| [open-thoughts/OpenThoughts3-1.2M](https://huggingface.co/datasets/open-thoughts/OpenThoughts3-1.2M) | Apache-2.0; ungated; source prompts vary | 1.2M responses from ~75K prompts with 16 generations; **M ~19.2B**, biased sample | ShareGPT with thinking and answer text | QwQ-32B | M p50 ~16.8K; **100% >4K**, n=32 (24 math, 8 code) | **Several inspected endings are unfinished reasoning**, despite complete viewer cells. Filter completion, cap prompt multiplicity; source questions overlap OCR/other pools. No guaranteed short supply | [OpenThoughts](https://arxiv.org/abs/2506.04178), OpenThinker3; [SmolLM3](https://huggingface.co/blog/smollm3) reasoning mid-training |
| [nvidia/OpenMathReasoning](https://huggingface.co/datasets/nvidia/OpenMathReasoning) | CC-BY-4.0; ungated; AoPS/source rights still relevant | 3.20M CoT + 1.72M TIR + 0.566M GenSelect; 0.193M extra problems. **M CoT ~22.9B + TIR ~12.9B**; GenSelect separate/unmeasured | Problem/generated solution, teacher, answer/source/pass-rate metadata | DeepSeek-R1 and QwQ-32B | M CoT p50 7.4K, **72% >4K / 92% tokens**; TIR p50 6.6K, **84% / 93% tokens** | Released solutions cover **306K unique problems**, corrected from initial 540K claim. Majority agreement ≠ proof. ~2.66B estimated short CoT+TIR tokens before filters | [AIMO-2 / OpenMathReasoning](https://arxiv.org/abs/2504.16891), OpenMath-Nemotron; SmolLM3 decay |
| [nvidia/OpenCodeReasoning](https://huggingface.co/datasets/nvidia/OpenCodeReasoning) | CC-BY-4.0 with per-problem licenses; ungated | Card 735,255 / 28,319 questions; partial viewer not full. **M/P ~5–7B full** | Input/output/solution; some inputs are placeholders requiring joins | DeepSeek-R1 | M `split_0` p50 ~5.8K; **63% >4K / 91% tokens** | Never train on `input='-'`; join allowed task text. Avoid duplicate `solution` copied from `output`. Re-run code tests and LCB decontam | [OpenCodeReasoning](https://arxiv.org/abs/2504.01943); Nemotron 3 Nano code pretraining |
| [nvidia/OpenCodeReasoning-2](https://huggingface.co/datasets/nvidia/OpenCodeReasoning-2) | CC-BY-4.0 plus per-problem terms; ungated | ~2.57M responses / 34,799 questions per card; partial viewer. **P ~15–35B** at 6–14K/response | `r1_generation`, QwQ critique, pass rate, task locator | R1 solutions; QwQ critiques | F Python n=5 after excluding 3 truncated rows: p50 ~6.5K, 80% >4K; **missing question tokens**; full histogram U | Question fields deliberately blank; reconstruct from permitted upstream datasets without executing remote dataset code. Include incorrect solution only with explicit critique/correction semantics | NVIDIA release; code-distillation ecosystem |
| [nvidia/Llama-Nemotron-Post-Training-Dataset](https://huggingface.co/datasets/nvidia/Llama-Nemotron-Post-Training-Dataset) | Mostly CC-BY-4.0; ODC-BY/CC-BY-SA exceptions; ungated; explicit Llama-generated-output notice | Card ~33M across SFT/RL/math/code; **P ~40–150B** at ~1–4.5K/row; R1 subset ~3.93M. Viewer ~1.07M is partial | Input/output, generator, reasoning on/off, licenses | R1, Qwen2.5 Math/Coder, Llama3.x and Mixtral | F science p50 ~2.5K (0% >4K), math ~4.1K (50% >4K), n=8 each; U corpus-wide | Use R1-generated science rows with clear prompt rights, not all Llama-labelled data. Strong overlap with MoT/Nemotron descendants | [Llama-Nemotron](https://arxiv.org/abs/2505.00949), SmolLM3 reasoning mid-training |
| [nvidia/Nemotron-Post-Training-Dataset-v1](https://huggingface.co/datasets/nvidia/Nemotron-Post-Training-Dataset-v1) | CC-BY-4.0 mostly; per-row exceptions; ungated | 25.66M: 20.66M STEM, 2.04M math, 1.90M code, 0.31M tools, 0.75M chat. **P ~30–120B** at ~1–4.7K/row; F per-split estimates below | Messages, generator, license, reasoning and source metadata | 24.60M R1-0528; 1.06M Qwen3-235B | F STEM p50 ~2.1K (0% >4K), math ~5.1K (50% >4K), n=8 each; code n=3, all >4K | Primary science/fundamental-reasoning supply. Filter licenses, source benchmarks, empty prompts, duplicated completions; use source metadata rather than model-name inheritance | Nemotron Super v1.5 release |
| [nvidia/Nemotron-Post-Training-Dataset-v2](https://huggingface.co/datasets/nvidia/Nemotron-Post-Training-Dataset-v2) | CC-BY-4.0 mostly; **auto-gated** | Public card ~6.34M across English/multilingual splits; **P ~20–33B** from ~98GB uncompressed total ÷3–5 before removing metadata | Messages, generator, licenses; English reasoning with multilingual answers | R1-0528 and Qwen2.5/3 variants | U; no gated samples fetched | Useful multilingual extension, but **zero default allocation** and explicit sign-off needed | Nemotron Nano 2 |
| [a-m-team/AM-Thinking-v1-Distilled](https://huggingface.co/datasets/a-m-team/AM-Thinking-v1-Distilled) | No license tag; card explicitly **research only, commercial use prohibited**; ungated | Shared base 1.89M queries; **P ~10–30B** at 5–16K/response | Conversations plus verification/think/answer metadata | AM-Thinking-v1 | U; long reasoning expected | Exclude commercial-compatible default. Shared queries across two releases; verification includes tests/math checks and weaker model scoring | [Not All Correct Answers Are Equal](https://arxiv.org/abs/2505.14464) |
| [a-m-team/AM-Qwen3-Distilled](https://huggingface.co/datasets/a-m-team/AM-Qwen3-Distilled) | Same research-only restriction; ungated | Same 1.89M query base; **P ~10–30B** | Same format | Qwen3-235B-A22B | U | A permissive Qwen teacher does not override the dataset publisher's restriction; do not double-count prompt diversity | Same AM distillation report |
| [MegaScience/MegaScience](https://huggingface.co/datasets/MegaScience/MegaScience) | **CC-BY-NC-SA-4.0**; ungated | 1,253,230; **P ~2.5–10B** at 2–8K/record | Question, answer/reasoning, subject, reference | DeepSeek-V3 enrichment plus source-specific teachers | U | Science coverage valuable, but **excluded by NC/SA policy**. Contains NaturalReasoning/Nemotron derivatives; aggregation does not remove restrictions | [MegaScience](https://huggingface.co/datasets/MegaScience/MegaScience) dataset report/model experiments |
| [MegaScience/TextbookReasoning](https://huggingface.co/datasets/MegaScience/TextbookReasoning) | **CC-BY-NC-SA-4.0**; ungated | 651,840; **P ~1.3–5B** at 2–8K/record | Textbook-derived questions and worked answers | TextbookReasoning pipeline; not all answers are fresh V3 traces | U | Exclude; textbooks carry additional provenance concerns. Overlaps MegaScience | MegaScience/TextbookReasoning release |
| [facebook/natural_reasoning](https://huggingface.co/datasets/facebook/natural_reasoning) | **CC-BY-NC-4.0**; ungated | 1,145,824 released; paper's 2.8M is not public-release count. **P ~1–5B** at 1–4K/record | Questions, reference answers, model responses | Llama3.3-70B-Instruct | U | Broad general reasoning; ~18% lack reference answer. Exclude NC and review Llama terms. Released subset not the paper's full collection | [NaturalReasoning](https://arxiv.org/abs/2502.13124); Marin lists it for **SFT**, not proven mid-training |
| [open-r1/OpenR1-Math-220k](https://huggingface.co/datasets/open-r1/OpenR1-Math-220k) | Apache-2.0; ungated; upstream problem terms | ~225K problems across default/extended; `all` duplicates views; multiple generations. **P ~2–6B** at 8–25K/problem | Problems, generations, reasoning-completeness/verification flags, messages | DeepSeek-R1 | F only two untruncated rows; histogram U | Verified/completeness metadata useful. Distinguish problem count from solution count; overlap with MoT math | Open-R1 distillation/OlympicCoder ecosystem |
| [open-r1/Mixture-of-Thoughts](https://huggingface.co/datasets/open-r1/Mixture-of-Thoughts) | **No overall card license tag**; constituents have separate terms; ungated | 349,317 unique combined view, not sum including `all`. **P ~2–5B** at 6–14K/trace | Messages, provided `num_tokens`, source | DeepSeek-R1 | F science only; provided token counts are not automatically Qwen3 counts | ~93.7K math +83.1K code +173K science; almost entirely existing source subsets. Resolve constituent licenses, no additive default budget | OpenR1-Distill-7B; recipe inspired by [Phi-4-reasoning](https://arxiv.org/abs/2504.21318) |
| [simplescaling/s1K](https://huggingface.co/datasets/simplescaling/s1K) | Apache-2.0; ungated; Gemini provider provenance | 1,000; **F ~0.0042B**, biased | Questions, reasoning attempts, answers | Gemini 2.0 Flash Thinking | F p50 ~4.4K, 63% >4K, n=8 | Too small for bulk pretraining; useful study of selection/budget forcing. Zero default budget pending output-rights review | [s1](https://arxiv.org/abs/2501.19393) |
| [simplescaling/s1K-1.1](https://huggingface.co/datasets/simplescaling/s1K-1.1) | MIT; ungated; prompt terms remain | 1,000; **P ~0.005–0.03B** | Same prompts with new reasoning | DeepSeek-R1 | U | Tiny alternative; dedup s1K prompts. Not billions of unique training tokens | s1.1 release |
| [GAIR/LIMO](https://huggingface.co/datasets/GAIR/LIMO) | Apache-2.0; ungated; underlying problem terms | **817** examples; **F ~0.0049B**, highly biased | Question, solution, answer | DeepSeek-R1-derived long reasoning | F p50 ~7.1K; **63% >4K**, n=8 | Too small; avoid repeated epochs as a bulk source and inspect benchmark overlap | [LIMO](https://arxiv.org/abs/2502.03387) |

## 7. Survey: supporting code and commit/diff data

| HF ID | License / gating | Size and estimated Qwen3 tokens | Format | Generator | Length / >4K | Quality and disposition | Reports / demonstrated use |
|---|---|---|---|---|---|---|---|
| [OpenCoder-LLM/opc-annealing-corpus](https://huggingface.co/datasets/OpenCoder-LLM/opc-annealing-corpus) | ODC-BY compilation; ungated; Stack-v2/source terms | Viewer 11.64M partial; three configs; **P ~4–10B** at ~0.3–0.7K/record including unseen QA remainder | Plain `text`: algorithm code, rewritten snippets, synthetic QA | Human source code and synthetic rewriter; exact generator not established in card | F n=8/config, all ≤4K; means 215/331/313 tokens; full tail U | Directly useful annealing precedent; database license is not blanket code license. Filter per-source provenance; synthetic QA also counts toward instruction-like exposure | [OpenCoder](https://arxiv.org/abs/2411.04905), annealing stage |
| [bigcode/commitpack](https://huggingface.co/datasets/bigcode/commitpack) | MIT compilation; ungated; per-repo licenses | ~4TB multilingual commit corpus reported; **P order 0.3–1T** if uncompressed text; exact paired serialization unmeasured | Commit message, old/new file content, repo/commit/license | Human commits | U; files and old/new pairs often long | Do not include old+new+diff redundantly. Generate `before + intent -> diff`, retain repo split, opt-outs, dates. Full scale unnecessary | [OctoPack](https://arxiv.org/abs/2308.07124) |
| [bigcode/commitpackft](https://huggingface.co/datasets/bigcode/commitpackft) | MIT compilation; ungated; **row license field includes copyleft/unknown possibilities** | 702,062; ~1.55GB table text reported; **P ~0.3–0.7B**, recount chosen old/diff format | Curated old/new code and messages | Human commits | U; use complete file-local changes ≤4K | Better starting point than full CommitPack. Explicit allowlist; card's “permissive” prose is not enough to override row licenses | OctoPack / OctoCoder |
| [HuggingFaceTB/stack-edu](https://huggingface.co/datasets/HuggingFaceTB/stack-edu) | No blanket license; points to Stack-v2 terms/per-file licenses; **ungated derivative** | **125B SmolLM2 tokens**, not Qwen3. **P ~100–150B Qwen3** pending re-tokenization | Educational source-code files by language | Human code; classifier annotations from Llama3-70B | U; ordinary file length has a long tail | Already in stage 1 via Dolma. Replay needs stage-1 dedup/epoch accounting; do not call it new data. Llama-generated quality labels differ from training on Llama answer text | SmolLM training; OLMo 3 code; Ohara stage 1 |
| [allenai/dolma3_dolmino_mix-100B-1125](https://huggingface.co/datasets/allenai/dolma3_dolmino_mix-100B-1125) | ODC-BY compilation; ungated; constituent terms | 100B **OLMo-token** mid-training mix; **P ~85–115B Qwen3**, not measured | Text JSONL shards; math/code/QA/thinking/instruction ingredients | Human/rewritten sources; QwQ/R1/Llama/Gemini and other synthesis | U; many long sources transformed into shorter text | Recipe reference and existing replay; do not ingest blindly. FLAN/benchmark contamination, teacher restrictions, source overlaps; already used in stage-1 decay | [OLMo 3 §3.5](https://arxiv.org/html/2512.13961v1#S3.SS5) |

## 8. Licensing and provider-terms risk register

This is a dataset-admission assessment, not a legal determination about enforceability or derivative-model copyright. Four independent checks are required: **access permission; dataset/database license; prompt/code/content rights; generation-service or teacher-model conditions**. A public HF page or “commercial ready” statement answers only part of this.

| Risk class | Examples | Concrete issue | Default decision / evidence needed |
|---|---|---|---|
| Permissive synthetic data from open teachers | OpenMathReasoning; R1/Qwen rows of Nemotron v1; permitted OCR problems; Qwen Toucan | Attribution, prompt copyright, tests/benchmark leakage; old DeepSeek/Qwen versions can have different licenses | Admit after row/source allowlisting, revision pinning and decontam. Prefer self-hosted permissive teachers |
| Gated regardless of license | xLAM-60k, Nemotron post-training v2, Nemotron-Pretraining-SFT-v1, SWE-chat | Auto acceptance is still gating; may share contact details or add terms | **Do not accept or fetch data without explicit user sign-off.** Keep budget zero; no mirror workaround |
| Noncommercial / research-only / share-alike | APIGen-MT; NaturalReasoning; MegaScience/TextbookReasoning; AM distilled | Commercial/model-distribution use may fall outside grant; aggregation does not remove upstream restrictions | Exclude default. A separate rights grant or intentionally restricted research branch would be needed |
| GPT/Claude/Gemini API outputs under permissive uploader tag | SWE-smith trajectories; R2E traces; some SWE-Gym collection stages; CLI dumps; AgentTrove GPT subsets; s1K | Output ownership is different from permission to use a service to build competing models. Need historical account/service contract, exceptions or written permissions, and contributor rights | Quarantine default. Do not say every third-party recipient is automatically bound by the generator's contract; risk is unresolved, not proven illegality |
| Open-weight GPT-OSS | Toucan OSS, some Nemotron agents | **Not the same provenance class as GPT-4o/Codex service output**; model license/policy and input rights still apply | Eligible following exact weight-license/policy review; preserve teacher distinction |
| Llama-generated content | Llama-Nemotron teacher rows; NaturalReasoning; older Nebius policies | Llama community licenses include attribution/naming/use provisions; NVIDIA explicitly flags potential downstream redistribution/use obligations | Prefer R1/Qwen subsets. Review before retaining Llama output; do not infer an Apache grant from an aggregate card |
| Missing/ambiguous dataset grant | R2EGym trajectories, SWE-Dev, TerminalTraj, some OpenHands and Claude community datasets; MoT overall tag absent | Framework license, paper license, and downloadable files do not establish a uniform data license | Hold until data-specific/constituent licenses are resolved; no default token budget |
| Repository/code inheritance | CommitPack, Stack-Edu, SWE traces, OpenCoder | MIT metadata can coexist with GPL/AGPL/unknown rows or embedded third-party code; issue text and tool output have their own rights | Per-row repo/content allowlist (initially MIT/Apache/BSD/ISC/CC0); preserve notices, URLs, opt-outs and source hashes |
| New custom/open data license | Nemotron-SFT-Agentic-v4 OpenMDW-1.1 | Terms differ from older CC-BY releases; release date/version matters | Review exact license before substitution; default uses vetted v1/v2 subsets |
| Personal sessions and skill content | OpenClaw histories, donated CLI sessions, browser traces | Consent, private repo data, secrets/PII, third-party webpages; skills can contain malicious instructions | Use synthetic/local tasks and reviewed skills. Contributor certification helps but does not establish all embedded rights |

Primary provider evidence checked on this date:

- [OpenAI Services Agreement §3.3(e)](https://openai.com/policies/services-agreement/) restricts using output to develop competing AI models **except for a Permitted Exception**. Section 4's output assignment does not erase §3.3. Exact terms applicable at generation time, service, and any exception matter.
- [Anthropic Commercial Terms §D.4](https://www.anthropic.com/legal/commercial-terms) restrict access to build competing products, including training competing models, absent express approval. A Claude Code harness can also serve non-Claude models; inspect underlying model rather than the harness label.
- [DeepSeek-R1's official license statement](https://github.com/deepseek-ai/DeepSeek-R1#7-license) explicitly permits commercial use and distillation. That does not grant rights over every source question or automatically establish terms for every hosted reseller API.
- [Llama-Nemotron's card](https://huggingface.co/datasets/nvidia/Llama-Nemotron-Post-Training-Dataset) expressly warns about Llama redistribution/use obligations and per-sample ODC-BY/CC-BY-SA exceptions.

For **our own** generation, run exact reviewed open weights locally, archive the model/license revision, and keep APIs out of the teacher path by default. A dataset-level permissive tag should never be used as evidence that a proprietary provider approved distillation.

## 9. What the labs actually did

The stages below are deliberately distinguished: a post-training synthesis recipe is useful engineering evidence, but is not evidence that a lab put those same trajectories into base-model mid-training.

| Lab/report | Disclosed training/data practice | Implication for Ohara and limits of the analogy |
|---|---|---|
| [Qwen3 §3.2](https://arxiv.org/html/2505.09388v1#S3.SS2) | After >30T general tokens at 4K, ~5T higher-quality STEM/code/reasoning/synthetic tokens at **4K**, with faster LR decay. Final base stage uses hundreds of billions at 32K; long corpus 75% 16–32K, 25% 4–16K | Strong support for our ordering. This does **not** publish an agent-trace percentage, loss mask, or claim that all synthetic reasoning fits 4K. Its four post-training stages are separate |
| [Kimi K2 §3.1.1](https://arxiv.org/html/2507.20534v1#S3.SS1.SSS1) | Agentic **SFT** pipeline: >3,000 real MCP tools plus >20,000 synthetic tools; diversify agents/tool combinations, generate rubric-bearing tasks, simulate users and stateful tools, judge trajectories, supplement coding with real sandboxes/tests | Adopt task diversity plus grounded execution. These counts are **tools**, not “3,000 environments.” Pipeline disclosure is not an open trace release or a disclosed base-midtrain mixture |
| [GLM-4.5 §2.3](https://arxiv.org/html/2508.06471v1#S2.SS3) | Mid-training adds same-repo files and associated issues/PRs/commits in diff-like form, synthetic math/science/competitive-code reasoning, then long-context/agent data. 4K→32K→128K; best-fit packing avoids truncating reasoning/repo code | Closest direct precedent for separate short continuation and intact long trajectories. Their cosine schedule differs from our proposed WSD; the report does not establish a transferable fixed SFT percentage |
| [DeepSeek-V3](https://arxiv.org/html/2412.19437v1), [V3.2 §3.2](https://arxiv.org/html/2512.02556v1#S3.SS2) | V3 uses 14.8T pretraining, 32K/128K extension, then separate ~1.5M-example SFT including R1-assisted reasoning. V3.2 cold-starts thinking/tool use with task synthesis, followed by agent RL; >1,800 environments / ~85K prompts; mines issue/PR pairs and validates executable environments | Use verified tasks, specialist synthesis and preserved reasoning across tool turns. Do not report the V3.2 agent-RL inventory as base-midtraining data or import its policy-specific masking into all-token CPT |
| [MiniMax-M2 series §§3–6](https://arxiv.org/html/2605.26494v1) | 19.9T constant-phase pretraining; 9.3T short/long decay; context 8K→32K→192K with repo code, long PDFs, related-document packing. Later agent-driven SWE/AppDev/Terminal-Gym/cowork data; SFT and Forge RL | Actual 2026 series report now exists; original M2 model cards alone did not disclose this recipe. Supports executable workspaces/artifact rewards, but provides no verified universal 5–20% midtrain trajectory ratio |
| [Nemotron Nano 2 §§2.2–2.3](https://arxiv.org/html/2508.14444v1#S2) | 20T staged pretraining mixes synthetic code/STEM/general SFT-style data. Fundamental-reasoning ablation replaces **5% of a 100B continuation** with analytic/logical/reading-comprehension data; MMLU-Pro improves strongly in that experiment | Highly relevant to Ohara's weak comprehension/knowledge reasoning. Not proof of same gain at 1B active, and not an agentic trace ablation |
| [Nemotron 3 Nano §2](https://arxiv.org/html/2512.20848v1#S2) | 25T pretraining includes refreshed SFT-style math/code/STEM and R1 completions, with high-quality blend switch at 94%; separate long-context extension and agentic SFT/RL | Supports synthetic examples inside base training, while maintaining separation from the released post-training agent datasets |
| [OLMo 3 §§3.5, 6](https://arxiv.org/html/2512.13961v1#S3.SS5) | 100B Dolmino midtrain after 6T base; includes **OpenThoughts2**, QwQ/R1/Llama/Gemini thinking, Tulu3-SFT and FLAN. Thinking ingredients total ~8.3%; Tulu+FLAN ~6.1%. Uses dataset microanneals and post-trainability integration tests; deliberately avoids new chat special tokens | Closest fully open base-mix precedent. **OpenThoughts3 is prominent in Dolci post-training**, not the named OpenThoughts component of this Dolmino table. This distinction prevents an erroneous recipe attribution |
| [SmolLM3](https://huggingface.co/blog/smollm3) | 11T-scale staged pretraining adds instruction/reasoning in decay; 100B extension to 32K/64K; then **35B unique reasoning tokens ×4 epochs ≈140B**, from OpenThoughts3 and R1 Llama-Nemotron subset, using ChatML and wrapped packing. Later SFT masks user/tool-result loss | Clear counterexample to “everyone mixes 5–20%.” Its separate heavy reasoning stage differs from ours. Reported long-context degradation after reasoning/alignment also argues for replay and repeated long-context evaluation |
| [Marin 8B model card](https://huggingface.co/marin-community/marin-8b-base) | WSD-style phases, high-quality Dolmino/FineMath cooldowns, then reheating/Nemotron-CC and further cooldown. SFT uses reasoning/SmolTalk/Tulu sources separately | Supports reheating/cooldown experiments, not a disclosed Kimi-like agent-midtrain recipe. NaturalReasoning/OpenThoughts in its **SFT list** must not be cited as proof of base-midtrain inclusion |
| [Xiaomi MiMo §2.1](https://arxiv.org/html/2505.07608v1#S2.SS1), [MiMo-V2-Flash §3](https://arxiv.org/html/2601.02780v1) | MiMo-7B raises math/code to ~70% in stage 2, then adds ~10% synthetic math/code/creative responses and extends 8K→32K. V2-Flash: 22–26T midtrain with code upsampling and **~5% synthetic reasoning**; 26–27T extends to 256K | Strong support for deliberate reasoning exposure before RL; exact ratios are model/stage-specific. Do not extrapolate their repeated-reasoning results into unlimited epochs on a small Ohara task pool |

The defensible starting range is therefore **5–15% deliberate reasoning/instruction/agentic tokens**, with a **20% experimental arm**, rather than a claim that 5–20% is an established universal optimum. Synthetic QA inside “code” and replay ingredients must also count toward exposure. Our nominal core is 15%; supporting synthetic code can bring the broader instruction-like share slightly above that.

## 10. Serialization, loss, packing and curriculum

### 10.1 Default: ordinary text now, Qwen3 protocol at SFT

OLMo 3 explicitly compared mid-training with unseen `<|im_start|>`/`<|im_end|>` versus ordinary-text delimiters and observed disruptive token emission/answer parsing in base evaluations. SmolLM3 successfully used ChatML, but in a distinct, massive reasoning-adaptation stage. Neither establishes that chat-token training is categorically bad or good for Ohara.

Choose the conservative **base-preserving** route: keep role and causal structure in ordinary text; convert special thinking/tool wrappers to ordinary headings. Do not add vocabulary entries, resize embeddings, or assign new IDs. Existing Qwen3 IDs include `im_start=151644`, `im_end=151645`, `think=151667`, `/think=151668`, `tool_call=151657`, `/tool_call=151658`; they are available later, but their input rows lack deliberate protocol training now. Untied output rows may have received negative softmax gradients during stage 1; “completely untouched parameters” would be too strong.

Example serialized training document:

```text
System:
You can inspect and edit files using the listed tools.
Tools:
[{"name":"run","parameters":{"type":"object","properties":{"command":{"type":"string"}},"required":["command"]}}]
User:
Fix the failing parser case described below. ...
Assistant reasoning:
The failing input suggests an off-by-one boundary. I will inspect the parser and reproduce it.
Assistant tool call:
{"id":"call_1","name":"run","arguments":{"command":"sed -n '1,120p' parser.py"}}
Tool result (call_1):
...observed file content...
Assistant tool call:
{"id":"call_2","name":"run","arguments":{"command":"...apply edit and run tests..."}}
Tool result (call_2):
...actual output...
Assistant final:
The parser now handles the boundary input; the available tests pass.
```

Append token **151643** once. Labels are ordinary text. Keep tool schemas, call/result linkage, argument types, tool-error observations, terminal state, and real turn order. Represent code diffs with paths/headers and enough before-context. Strip source model identity, provider-policy boilerplate and absolute machine-specific paths only with deterministic semantics-preserving transforms; do not rewrite actual task constraints.

Parse JSON strings, nested conversations, and role aliases before rendering; never concatenate a stringified dataset row. Preserve reasoning separately from final answer; do not fabricate reasoning for answer-only rows. Remove duplicate answer copies, not the only final answer. Treat literal chat-token strings inside untrusted files as quoted/escaped data. Keep the structured source representation, source SHA, transform version, and per-span roles for later Qwen3 SFT conversion.

Before committing the full budget, compare raw labels against Qwen3 ChatML on a small matched pilot, measuring base QA parsing, EOS/role-token emission, tool-call validity and post-SFT learning. Qwen3-token alignment is a plausible alternative for an instruct-only product; the default here preserves a useful base checkpoint.

### 10.2 All-token loss in mid-training

Use ordinary causal next-token loss on **all serialized tokens**, including user prompts, tool schemas and tool outputs; mask only padding/invalid positions and cross-document next-token targets. This teaches the state transitions and code/log distribution while remaining compatible with pretraining-style token accounting. Budget input tokens and loss-bearing tokens separately if later introducing weighted objectives.

The cost is that long tool outputs can dominate gradients and encourage memorized logs or plausible-but-fabricated tool responses. Control this through source quotas, complete short contexts, removal of redundant terminal repainting/ANSI progress spam, and a cap on observation-heavy examples. Preserve diagnostic evidence and error recovery. Do not silently replace a real observation with a teacher-written “successful” observation.

At **SFT**, mask user/system/tool-result loss and optimize assistant actions/reasoning/final responses, including termination. That is a separate objective and a separate data artifact. SmolLM3 documents this mask for its SFT stage; it does not imply that prompt masking is mandatory for mid-training. An assistant-only CPT ablation is reasonable, but requires role-span masks carried through packing and recomputed token budgets. No such loader implementation is claimed here.

### 10.3 Fit complete causal units at 4K

1. Measure after final serialization, including schemas, role text, EOS and any reset/context preamble. Set the ingest limit to **≤4,095 serialized tokens plus EOS**, with trainer shift/padding semantics checked explicitly.
2. Admit a full short trace only if it ends in a meaningful completed answer/action and its observations match the available environment. Reject source generation cutoffs, unfinished thoughts, and forged success reports.
3. **Defer full >4K trajectories** to 32K/128K/256K bins. Never label a prefix missing its patch/test outcome as a successful full rollout. Never take a suffix whose tools/files depend on discarded context.
4. An optional local-task derivation is a **new example**, not a truncation: recover the original issue and relevant file/command context, define a small independently verifiable subtask, roll out a teacher within the budget, and test it in a reconstructed environment. Store ancestry and count it once. A verified concise answer can also be regenerated from a long math problem; do not cut out arbitrary middle reasoning steps.
5. Use best-fit packing of whole documents with document attention isolation and position/reset handling. If isolation is not available in Ohara, use one trace per padded sequence for a pilot, or implement segment-aware packing before scale. Flat concatenation with EOS alone can split even a 2K trajectory across windows and does not isolate attention.
6. Keep normal web/source-code replay's existing windowing behavior separate from trajectory integrity. Report actual packed utilization and effective content tokens, not padded slots as novel data.

Length selection biases training toward easy tasks. Offset that with compact but demanding deterministic tasks, cross-file microtasks, short error-recovery chains, and deliberate long-stage replay. Long reasoning ability is not trained simply by seeing the first 4K tokens of many unfinished chains.

### 10.4 WSD and evaluation controls

Rewarm from the pinned pre-decay state, then train the target continuation with WSD decay. Choose LR/warmup on a matched short pilot rather than copying another model's absolute LR. An initial curriculum can ramp deliberate trace exposure from 5% toward 15%, but the manifest must integrate to the **token budgets below**, not silently increase them in decay.

Run a matched continuation with the broader mix but no new agent/reasoning slice, and compare 5%, 15%, and optionally 20% on a reduced budget. Hold total tokens and LR history constant. Primary gates: clean BoolQ/reading-comprehension holdout, MMLU-cloze plus standard MMLU, GSM8K/MATH, code execution, tool schema validity, and small sandbox task success. Evaluate both base completion prompts and the same modest SFT adapter/checkpoint recipe on each candidate: downstream **post-trainability** is the actual objective.

Track source/domain loss, response length, repetition, incomplete-generation rate, syntax validity, base QA regressions and later RULER/long-agent results. Do not optimize only AIME or SWE-bench while comprehension is weak. This report proposes evaluation work; it does not claim math/code baselines have already been measured.

## 11. Deduplication and decontamination

### 11.1 Build one ancestry-aware registry before mixing

Store source repo/revision/file/row, underlying problem URL/ID, Git repo/base commit/issue/PR/patch hashes, teacher+license, scaffold version, tools, original outcome, normalized outcome, token lengths, transforms, and decision reasons. Dedup exact normalized conversations and tool calls first, then prompt/task families and near-duplicate answers/code. Group splits by **repo/task/prompt family**, not row. Keep multiple valid solutions only under a capped, intentional diversity policy.

Cross-source collision examples: SWE-Gym/R2E tasks inside Nemotron SWE/Hero/Zero; SWE-smith aliases and serializations; Toucan SFT versus primary configs; OpenThoughts questions sourced from OCR; MoT composed from OpenR1-Math and Llama-Nemotron science; MegaScience/NaturalReasoning/Nemotron descendants; Dolmino already consumed in stage 1. Put ancestor/descendant pools in a single registry and assign one budget owner.

Use source-text/code normalization for matching, but keep original code for execution. Whitespace-only transforms, rephrased prompts, translated variants, and regenerated answers must retain a common task-family ID. Keep benchmark/RL holdout partitions out of teacher prompt generation and model selection.

### 11.2 Protected evaluation sets and matching rules

| Protected family | What to block from training and generation | Practical matching |
|---|---|---|
| **SWE-bench Verified** (also Lite/full/multilingual if reported) | Issue/problem statement, instance IDs, gold patch, hidden test patch and any evaluation rollouts | Canonical GitHub repo/issue/PR IDs, base commits, patch/function hashes, textual issue/code matches. Strict primary evaluation excludes benchmark repos/forks from new SWE task generation; disclose lost coverage |
| **Terminal-Bench** versions used for reporting | Official task instructions, task YAML, Dockerfiles/assets, oracle solutions, tests, leaderboard/evaluation rollouts | Task IDs, source lineage, file hashes, prompt/code n-grams. Audit “adapter,” “tbench,” “oracle,” “dev,” and renamed tasks. Keep any tuning-only dev set explicitly separate |
| **BFCL** | All reported evaluation task/function/answer variants and evaluator artifacts | Exact task IDs, canonical schema+arguments and prompt text. Generic API names alone are not sufficient grounds to remove every legitimate tool example |
| **tau-bench / tau2** | Evaluation user goals, policies/databases/ground-truth action sequences and close task derivatives | Policy/version and task-family provenance plus goal/action matching. APIGen-MT retail/airline overlap requires special care; independently designed domains avoid copying the benchmark world |
| **GSM8K / MATH / AIME** | Evaluation questions, answers, solution traces, annual contest problems and translated/reformatted variants | Stable source/year/problem IDs, normalized math text/equations, exact and approximate retrieval. Keep allowed training problems only if no evaluated-family overlap; choose and freeze evaluation years before collection |
| **HumanEval / MBPP** (including EvalPlus variants) | Prompts, reference solutions and tests for all measured variants | Function/signature/problem IDs plus code AST/token fingerprints; reject full derived example on strong match |
| **LiveCodeBench** | All problem IDs/date windows being evaluated, statement/solution/editorial variants and terminal adapters | Contest/platform ID, release date and problem ancestry; temporal cutoff plus IDs. “Excluded CodeContests test split” does not prove LCB-clean |
| **BoolQ, MMLU, ARC, GPQA and other reporting suite** | Evaluated examples, templated FLAN QA and rewritten derivative completions | Question+context matching, normalized options/answer text and source lineage; remove any evaluated splits, including training splits if the evaluation uses them |

Run the repo's existing 13-gram decontamination as one layer, **not the whole policy**. Extend coverage first; use paragraph and sliding-span matching so inserted templates cannot dilute overlap below 50%. Add exact hashes/IDs, code fingerprints and approximate retrieval (e.g. MinHash candidate generation followed by explicit token-span verification). Audit semantically retrieved paraphrases with conservative human review; embedding similarity alone does not prove contamination.

If a protected task matches, remove **all attempts, all rewrites and all descendants**. Re-test the serialized artifact, since joining missing problem text can introduce matches absent from the response-only source. Log removals by benchmark/source/reason and hand-audit both accepted and rejected samples. Freeze a benchmark manifest/hash and use inaccessible evaluation-only storage for gold patches/tests; do not put hidden evaluation answers into the teacher sandbox.

Maintain an independent development set of new repos/tasks and reserve future RL prompts before mid-training. Stage-1 contamination and possible teacher pretraining exposure remain limitations even after a clean continuation; do not claim clean-room benchmark independence.

## 12. Building our own verified traces

The own-generation budget is modest because environment construction and test verification, rather than writing long prose, are the bottlenecks. Use [SWE-smith's methodology](https://arxiv.org/abs/2504.21798), real issue/PR reconstruction, [R2E-Gym](https://arxiv.org/abs/2504.07164), and [Harbor](https://github.com/harbor-framework/harbor) as implementation references. No environments are run as part of this research.

1. **Collect licensed, disjoint tasks.** Start with permitted SWE-smith-style mutations and independently mined MIT/Apache/BSD projects outside protected repos. Mine bug-fix commits with issue text and regression tests, or synthesize one localized bug at a time. Keep training, dev, evaluation and future-RL repos/tasks disjoint. For terminal tasks, create file/CLI/data-processing/SQL/config/test scenarios with deterministic graders; for personal agents, use synthetic local mail/calendar/contact/files and text-accessible web apps.
2. **Construct reproducible sandboxes.** Pin repo commits, dependencies, base-image digests and tool versions. Docker workers get bounded CPU/RAM/time/disk, nonprivileged execution, no host sockets/secrets, and restricted network; prebuild dependencies. Reject environments whose baseline tests are flaky or cannot be reconstructed. Use disposable local accounts/state for personal-agent actions.
3. **Prove each task is real.** The original clean code must pass tests; injected or pre-fix code must fail relevant fail-to-pass tests; the known repair must restore them without breaking pass-to-pass tests. Tests should distinguish an actual fix from deletion/skipping/hardcoding. Keep solution/test files outside the agent-visible workspace unless they are legitimate public task context.
4. **Use self-hosted open-weight teachers.** Start with reviewed Qwen3-Coder-30B-A3B for cheap compact tasks, Qwen3-Coder-480B for harder SWE, and QwQ-32B/Qwen3-32B for reasoning/tool simulations. Freeze exact model/license revision. For fresh tasks, request concise reasoning and a full solution within the **combined** 4K budget; reserve naturally long rollouts intact. Teacher choice is a proposal, not a claim these models were run here.
5. **Record the actual interaction.** Persist tool definitions, arguments, call IDs, real stdout/stderr/exit codes, file patches, state transitions and final response. Do not ask a language model to invent a fake terminal transcript and mark it verified. Simulated conversational tools are acceptable only when labelled simulated and backed by a deterministic stateful backend wherever possible.
6. **Sample several solutions, test, and filter.** Run independent attempts; retain completed, test-passing, regression-free solutions with valid tool syntax and no evaluation artifacts. Judge final-answer accuracy against observed state. Replay accepted short examples in fresh containers. Prefer diverse repo/task coverage over twenty near-identical attempts on the same bug; cap accepted variants per task.
7. **Handle failures deliberately.** Keep failure→diagnosis→successful-repair sequences inside successful trajectories. Store unsuccessful complete attempts separately for analysis/RL or a controlled mix ablation; do not indiscriminately teach them as correct answers. The [Nemotron-Terminal paper](https://arxiv.org/html/2602.21193v1#S5.SS4) found unfiltered synthetic-task training better than success-only in its setting, so success filtering is our initial quality policy, **not a universal empirical law**.
8. **Add compact knowledge reasoning.** For BoolQ/MMLU weakness, generate short passage-grounded yes/no with justification, multi-choice distractor reasoning, scientific calculation with executable checks, and counterexamples. Use permitted source passages, avoid benchmark-derived seeds, and balance true/false/options. Require answer evidence; a model judge alone is weaker than execution or symbolic checks.
9. **Version and cost the pipeline.** Publish environment reconstruction success, teacher attempt count, pass yield, hidden-test quality, tokens/accepted task, tokenizer histogram, license/decontam rejection rates, unique-task count and spend. Keep content-addressed manifests so later takedowns can identify affected shards/checkpoints.

At an accepted mean of 2,500 tokens, **0.585B short SWE+terminal+personal tokens need ~234K accepted traces** in the 50B case; 1.17B needs ~468K in the 100B case. At an illustrative 30% acceptance, that is ~0.78M/1.56M attempted rollouts, before retries/environment failures. These are planning estimates, not free existing supply. Start with 5–10K tasks, measure yield, then decide whether to scale; do not fill a quota by repeating the same few hundred problems indefinitely.

## 13. Concrete 4K budgets

Numbers are **B Qwen3 content tokens after filtering and serialization**, including all roles/observations. They are exposure budgets; they need not equal unique corpus size. Each row must pass the eligibility rules above. “Up to” means a hard cap, not a promise that sufficient eligible short data exists.

### 13.1 Core agentic + reasoning slice

| Budget owner / admitted subset | 50B run | 100B run | Supply/epoch constraint and role |
|---|---:|---:|---|
| OpenMathReasoning **CoT**, complete ≤4K | 1.500 | 3.000 | Sample suggests ~1.81B short tokens pre-filter; 100B case needs some replay or new supply. Cap exact-record exposure at 2× unless pilot supports more |
| OpenMathReasoning **TIR**, complete ≤4K | 0.400 | 0.800 | Sample suggests ~0.86B short tokens pre-filter; require coherent actual code/tool execution; no GenSelect double-count |
| OpenCodeReasoning v1 / v2 **union**, reconstructed prompts, allowed licenses, passing complete ≤4K | 0.500 | 1.000 | One ancestry-dedup budget; nominal v1/v2 split 0.20/0.30B (double at 100B), changed only through the fallback rule. V1 visible short estimate is partial. Need full supply count; prioritize actual tests over critique agreement |
| Nemotron post-training **v1 STEM**, permitted R1 rows | 2.000 | 4.000 | Main general/science/reading reasoning supply; large pool, inspect source and length distribution before sizing |
| Nemotron post-training **v1 math + code**, excluding OCR/OMR overlaps | 0.800 | 1.600 | Distinct tasks only; avoid relabelling the same completions as extra supply |
| Llama-Nemotron **R1-generated science only**, clear prompt rights | 0.150 | 0.300 | Exclude Llama-output rows and MoT duplicate view; reassign if rights/supply insufficient |
| OpenR1-Math complete short solutions, disjoint from above | 0.050 | 0.100 | Small cap; full streaming measurement needed. Do not count multi-generation problem rows as independent queries |
| Own short grounded QA/science/fundamental reasoning | 0.300 | 0.600 | New licensed prompts with evidence/symbolic/executable checking; protects comprehension objective |
| Toucan primary Qwen3 / OSS / reviewed Kimi union, ≤4K | 0.900 | 1.800 | Sample suggests ~1.86B short tokens pre-filter across primary configs; exclude curated SFT duplicate view; ~1–2 epochs max after filtering |
| Nemotron-Agentic v1 / SFT-Agentic-v2 **union**, short reviewed tool subset | 0.200 | 0.400 | Nominal v1/v2 split 0.075/0.125B (double at 100B); prefer CC-BY known-teacher rows; source-schema checks first. Do not automatically substitute v4 |
| ToolACE compact allowed-provenance rows | 0.015 | 0.030 | ~0.011B raw estimate; teacher review required; cap ≤3 exact-record passes |
| Hermes function/JSON subset union, allowed-provenance rows | 0.010 | 0.020 | Small formatting supplement; dedup singleturn/multiturn; ≤3 exact-record passes |
| Own verified short SWE/CLI repo-fixing tasks | 0.300 | 0.600 | New independently executable tasks, not chopped prefixes of long traces |
| OpenThoughts-Agent-v1-SFT, eligible complete short GLM traces | 0.015 | 0.030 | Existing CLI source; F suggests ~0.018B short raw tokens; recount and cap at 2× |
| Own verified terminal/data/CLI tasks | 0.185 | 0.370 | Distinct task families; local execution and stateful grading |
| Own personal-agent/OpenClaw-style local tasks | 0.100 | 0.200 | Synthetic accounts/services, text/DOM observations, skill-grounded tasks |
| New verified **local subtask rollouts** derived from permitted Qwen Nebius tasks | 0.075 | 0.150 | New compact traces with retained ancestry; no assumption that full Nebius traces fit 4K |
| **Core total** | **7.500 (15%)** | **15.000 (15%)** | Reasoning 5.70/11.40B; tools 1.125/2.250B; short coding/terminal/personal agents 0.675/1.350B |

**OpenThoughts3 gets zero guaranteed 4K allocation**: the measured sample provides no short supply and includes incomplete generations. If a full pass finds complete, eligible ≤4K OT3 traces, substitute up to 0.05B/0.10B for the OpenR1 short allocation without increasing total exposure. The dataset is primarily a long-stage resource here.

The 0.075B/0.15B local-subtask line is additional own synthesis and needs ~30K/60K accepted 2.5K-token examples. Along with the preceding three agent-generation lines, total short agent synthesis is ~264K/528K accepted traces; grounded QA generation is separate.

### 13.2 Supporting code, separately accounted

| Source | 50B run | 100B run | Condition |
|---|---:|---:|---|
| OpenCoder annealing union | 1.0 | 2.0 | Favor allowed algorithm/code snippets; count synthetic QA as instruction-like exposure too |
| CommitPackFT plus independently mined permitted commit/diff tasks | 0.5 | 1.0 | At 100B, may need fresh mined supply rather than >2× repetition; complete file-local transformations only |
| Stack-Edu replay / newly selected educational code | 3.5 | 7.0 | Existing source, explicitly replay; per-file license filters and stage-1 ancestry accounting |
| **Supporting-code total** | **5.0** | **10.0** | **10% of full run**, not included in the 15% core |
| Core + supporting code | **12.5** | **25.0** | **25%** of whole mid-training run |
| Remaining broader mixture | **37.5** | **75.0** | **75%**, planned by the broader-data research; retain substantial comprehension/knowledge replay |
| **Whole run** | **50.0** | **100.0** | No gated or NC source counted |

```mermaid
xychart-beta
    title "Proposed token budgets (B)"
    x-axis ["Reasoning", "Function/tools", "Short agents", "Supporting code", "Other replay"]
    y-axis "B tokens" 0 --> 75
    bar [5.7, 1.125, 0.675, 5, 37.5]
    bar [11.4, 2.25, 1.35, 10, 75]
```

First series: 50B run; second: 100B run. The 10B long reserve is separate from both bars.

### 13.3 Supply failures have a deterministic fallback

Before tokenization at scale, calculate **eligible unique short tokens per row**, by prompt family, and projected effective epochs. Targets are conditional; the research samples do not certify that all quotas can be met.

If a source fails license/provenance checks or lacks short complete supply: (1) substitute a vetted, domain-matched open-teacher subset; (2) generate new checked short tasks; (3) if neither is ready, **return the unmet allocation to the broader replay mixture and publish the reduced core fraction**. Do not accept a gate, weaken decontam, silently truncate a chain, or repeat tiny pools indefinitely to hit 15%. Default exact-record cap is 2×; ToolACE/Hermes formatting supplements may reach 3×. Prompt-level multiplicity also needs a cap so sixteen near-identical completions do not masquerade as sixteen novel tasks.

Use a pre-run manifest that reconciles all categories, because existing Dolmino and supporting synthetic code can push effective reasoning/instruction exposure above the nominal 15%. All named default sources are ungated, but some rows still require the specified provenance checks; those are explicit supply dependencies, not completed approvals.

## 14. Reserve for 32K → 256K

The long reserve is **outside** the 50B/100B 4K budget. The repo currently plans 30B/20B/20B for 32K/128K/256K. Replace a portion of its long/replay blend with the following **up to 10B intact reasoning/agent tokens** while keeping each stage's total unchanged. Reserve the same initial unique pool for either 4K run; 100B does not create more long data automatically.

| Long reserve owner | Token cap | Available evidence / selection |
|---|---:|---|
| OpenThoughts3, complete eligible reasoning | 2.5B | Raw sample ~19B but many unfinished chains; strict completion filtering and task caps may shrink sharply |
| OpenMathReasoning long CoT/TIR | 2.0B | ~33B estimated >4K raw tokens across sampled splits; dedup prompts and exclude short records used earlier |
| OpenCodeReasoning union, long complete verified tasks | 1.5B | Large raw supply; restore problem text, enforce task/date decontam and actual pass checks |
| Nemotron v1 / R1-science long reasoning union | 1.0B | Exclude previous short allocations and duplicate source completions |
| Nebius SWE-rebench **resolved Qwen trajectories** | 1.0B | ~3.9B raw all-attempt pool; success token supply must be recounted; many require 128K rather than 32K |
| NVIDIA SWE-Hero resolved traces | 0.5B | ~1.67B raw; execution-filtered, dedup against Nebius/Gym descendants |
| Own long SWE/terminal/personal rollouts | 0.5B | Fresh generation; budget is conditional, preserve full causal chain and evaluator separation |
| Nemotron-Terminal **eligible nonbenchmark** long traces | 0.6B | Skill-based prior to broad adapter ingestion; do not assume all are pass-filtered |
| Toucan/Nemotron-Agentic long tool conversations | 0.4B | Long tool-schema/state dependencies, known provenance; no double-count curated view |
| **Total cap** | **10.0B** | Replace existing stage allocations, never add unreported tokens |

Provisional capacity split: **up to 4B** at 32K, **up to 4B** at 128K, **up to 2B** at 256K. Final routing follows the measured whole-document length, not arbitrary source quotas. Shorter records can replay in later stages; mark repeats explicitly. A 55K SWE trajectory does not enter 32K unchanged. If too little unique 128–256K material exists, use high-quality 32–128K traces packed as independent documents alongside the natural-long pool; do not inflate logs, duplicate files, or invent dependencies to fill 256K.

For each reserved document, emit bins `(4K,32K]`, `(32K,128K]`, `(128K,256K]`, and `>256K`. Deferring to “long context” is insufficient if the trace still exceeds the target stage. `>256K` is excluded or re-derived with explicit context management and replay verification. No >4K record is assumed useful merely because it is long; long failed loops and unfinished reasoning remain rejected.

At every extension stage, retain short reasoning/tool/knowledge replay and measure both short QA/code and RULER/long-agent performance. Sparse attention's long-range behavior is unproven in this checkpoint, so a better dataset cannot substitute for architecture/context-extension validation.

## 15. Acceptance checklist for the eventual data build

The next engineering deliverable should be a reproducible manifest plus small reviewed canonical examples, not another dataset-name list. Required before a full run:

- Anonymous-access and exact license/teacher/content provenance confirmed at pinned revisions; every excluded gate stays at zero.
- Full post-filter Qwen3 token histogram, completion rate, unique prompt/task count, and >4K reserve by length bin; all exposure budgets and repeats reconciled.
- Whole-trajectory packing and EOS/position semantics verified against the actual Ohara loader and n-gram reset behavior.
- One ancestry-aware dedup/decontam report including stage-1 overlaps, all protected benchmarks, future-RL holdouts and serialized joined examples.
- Fresh-sandbox replay on a representative accepted sample; independent code/test quality checks and observed environment failure rate.
- Matched base-continuation and small SFT/RL-readiness pilots, with comprehension, math/code and agent outcomes reported separately.

The report's measured samples, revision inventory and scripts are retained in the scratch directory above. The sections below preserve the exact measurement and Hub verification audit needed to distinguish estimates from established facts.

## Appendix A. Exact small-sample length audit

These **1,122 untruncated viewer rows across 48 configurations/splits** are exploratory samples, not a statistical census. `M` = four fixed offsets; `F` = first-row fallback. The n=2/3/5 rows were selected by dropping oversized/truncated cells, so their length statistics are **biased downward**. A displayed 100% means every *sampled* row exceeded 4K, not that no short examples exist. No confidence interval can repair the nonrandom sampling or missing-source biases.

The adapters include both prompts and responses (including Llama-Nemotron's separate output), and OCR2 includes reasoning+critique rather than counting only its extracted code. OCR2's problem text remains missing in these samples, so its counts are lower bounds until the upstream join. Reasoning completeness is a separate quality gate. Corpus token projections in the survey intentionally remain ranges where these samples are inadequate.

| Dataset | Config / split | Method, retained n | Mean | p50 | p90 | >4K records | Tokens in >4K records | Truncated rows excluded |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `Agent-Ark/Toucan-1.5M` | `Kimi-K2 / train` | M, 32 | 3,752 | 2,692 | 7,715 | 34.4% | 70.7% | 0 |
| `Agent-Ark/Toucan-1.5M` | `OSS / train` | M, 32 | 7,465 | 3,082 | 10,186 | 34.4% | 78.8% | 0 |
| `Agent-Ark/Toucan-1.5M` | `Qwen3 / train` | M, 32 | 4,377 | 2,485 | 9,874 | 37.5% | 76.3% | 0 |
| `GAIR/LIMO` | `default / train` | F, 8 | 5,956 | 7,068 | 11,678 | 62.5% | 86.3% | 0 |
| `Kwai-Klear/SWE-smith-mini_swe_agent_plus-trajectories-66k` | `default / train` | M, 32 | 15,629 | 14,637 | 24,362 | 100% | 100% | 0 |
| `NousResearch/hermes-function-calling-v1` | `func_calling / train` | M, 32 | 2,154 | 1,863 | 3,390 | 0% | 0% | 0 |
| `NousResearch/hermes-function-calling-v1` | `func_calling_singleturn / train` | M, 32 | 1,717 | 1,215 | 3,390 | 0% | 0% | 0 |
| `NousResearch/hermes-function-calling-v1` | `glaive_func_calling / train` | M, 32 | 736 | 731 | 899 | 0% | 0% | 0 |
| `NousResearch/hermes-function-calling-v1` | `json_mode_agentic / train` | M, 32 | 657 | 620 | 1,069 | 0% | 0% | 0 |
| `NousResearch/hermes-function-calling-v1` | `json_mode_singleturn / train` | M, 32 | 397 | 380 | 536 | 0% | 0% | 0 |
| `OpenCoder-LLM/opc-annealing-corpus` | `algorithmic_corpus / train` | F, 8 | 215 | 211 | 467 | 0% | 0% | 0 |
| `OpenCoder-LLM/opc-annealing-corpus` | `synthetic_code_snippet / train` | F, 8 | 331 | 355 | 382 | 0% | 0% | 0 |
| `OpenCoder-LLM/opc-annealing-corpus` | `synthetic_qa / train` | F, 8 | 313 | 294 | 535 | 0% | 0% | 0 |
| `R2E-Gym/R2EGym-SFT-Trajectories` | `default / train` | M, 32 | 11,087 | 10,455 | 16,677 | 100% | 100% | 0 |
| `SWE-Factory/DeepSWE-Agent-Kimi-K2-Trajectories-2.8K` | `default / train` | M, 32 | 20,863 | 21,321 | 24,297 | 100% | 100% | 0 |
| `SWE-Gym/OpenHands-SFT-Trajectories` | `default / train.success.oss` | M, 32 | 18,971 | 17,029 | 31,634 | 100% | 100% | 0 |
| `SWE-Gym/OpenHands-Sampled-Trajectories` | `default / train.raw` | M, 32 | 20,486 | 16,049 | 42,439 | 68.8% | 96.5% | 0 |
| `SWE-bench/SWE-smith-trajectories` | `default / tool` | M, 32 | 29,885 | 24,704 | 49,743 | 100% | 100% | 0 |
| `Salesforce/APIGen-MT-5k` | `dataset / train` | M, 32 | 5,593 | 5,426 | 6,826 | 87.5% | 91.7% | 0 |
| `Team-ACE/ToolACE` | `default / train` | M, 32 | 967 | 919 | 1,536 | 0% | 0% | 0 |
| `m-a-p/TerminalTraj` | `default / train` | M, 32 | 8,344 | 5,051 | 15,761 | 56.2% | 86.4% | 0 |
| `nebius/SWE-agent-trajectories` | `default / train` | M, 32 | 25,038 | 29,093 | 34,792 | 100% | 100% | 0 |
| `nebius/SWE-rebench-openhands-trajectories` | `default / train` | M, 32 | 58,316 | 55,129 | 81,205 | 100% | 100% | 0 |
| `nvidia/Llama-Nemotron-Post-Training-Dataset` | `SFT / math` | F, 8 | 5,289 | 4,099 | 11,894 | 50% | 76.9% | 0 |
| `nvidia/Llama-Nemotron-Post-Training-Dataset` | `SFT / science` | F, 8 | 2,147 | 2,532 | 4,003 | 0% | 0% | 0 |
| `nvidia/Nemotron-Post-Training-Dataset-v1` | `default / code` | F, 3 | 13,420 | 9,853 | 23,806 | 100% | 100% | 5 |
| `nvidia/Nemotron-Post-Training-Dataset-v1` | `default / math` | F, 8 | 7,050 | 5,084 | 18,410 | 50% | 78.3% | 0 |
| `nvidia/Nemotron-Post-Training-Dataset-v1` | `default / stem` | F, 8 | 2,302 | 2,089 | 3,763 | 0% | 0% | 0 |
| `nvidia/Nemotron-Post-Training-Dataset-v1` | `default / tool_calling` | F, 8 | 3,718 | 3,488 | 7,990 | 25% | 41.9% | 0 |
| `nvidia/Nemotron-SFT-SWE-v3` | `default / train` | M, 32 | 38,205 | 37,652 | 58,069 | 100% | 100% | 0 |
| `nvidia/Nemotron-SWE-v1` | `default / r2e_gym` | M, 32 | 53,062 | 54,692 | 68,850 | 100% | 100% | 0 |
| `nvidia/Nemotron-Terminal-Corpus` | `skill_based_easy / train` | M, 32 | 12,024 | 11,277 | 18,477 | 100% | 100% | 0 |
| `nvidia/Nemotron-Terminal-Corpus` | `skill_based_medium / train` | M, 24 | 18,052 | 18,715 | 23,750 | 100% | 100% | 0 |
| `nvidia/Nemotron-Terminal-Corpus` | `skill_based_mixed / train` | M, 32 | 12,829 | 12,590 | 18,396 | 100% | 100% | 0 |
| `nvidia/OpenCodeReasoning` | `split_0 / split_0` | M, 32 | 7,460 | 5,755 | 16,339 | 62.5% | 90.9% | 0 |
| `nvidia/OpenCodeReasoning-2` | `train / python` | F, 5 | 10,315 | 6,461 | 21,446 | 80% | 94.5% | 3 |
| `nvidia/OpenMathReasoning` | `default / cot` | M, 32 | 7,155 | 7,381 | 12,805 | 71.9% | 92.1% | 0 |
| `nvidia/OpenMathReasoning` | `default / tir` | M, 32 | 7,502 | 6,563 | 12,609 | 84.4% | 93.4% | 0 |
| `nvidia/SWE-Hero-openhands-trajectories` | `default / train` | M, 32 | 48,873 | 45,941 | 67,516 | 100% | 100% | 0 |
| `nvidia/SWE-Zero-openhands-trajectories` | `default / train` | M, 24 | 31,281 | 28,396 | 43,031 | 100% | 100% | 0 |
| `open-r1/Mixture-of-Thoughts` | `science / train` | F, 8 | 1,326 | 1,366 | 2,639 | 0% | 0% | 0 |
| `open-r1/OpenR1-Math-220k` | `default / train` | F, 2 | 2,890 | 3,094 | 3,094 | 0% | 0% | 6 |
| `open-thoughts/AgentTrove` | `default / train` | F, 8 | 5,525 | 4,470 | 13,951 | 50% | 75.6% | 0 |
| `open-thoughts/OpenThoughts-Agent-v1-SFT` | `default / train` | F, 8 | 4,024 | 4,363 | 5,440 | 62.5% | 71% | 0 |
| `open-thoughts/OpenThoughts3-1.2M` | `default / train` | M, 32 | 15,987 | 16,802 | 16,803 | 100% | 100% | 0 |
| `simplescaling/s1K` | `default / train` | F, 8 | 4,224 | 4,447 | 7,356 | 62.5% | 79% | 0 |
| `zai-org/SWE-Dev-train` | `default / rft` | M, 32 | 11,862 | 12,131 | 17,467 | 100% | 100% | 0 |
| `zai-org/SWE-Dev-train` | `default / sft` | M, 32 | 13,714 | 12,944 | 19,581 | 100% | 100% | 0 |

Additional failure evidence: `/rows` returned HTTP 429 for many later requests; first-row fallback was used only for selected sources. Some configurations failed viewer conversion (e.g. AM, Nemotron Agentic) and Nemotron Terminal adapter scans exceeded the server's parquet scan cap. No unavailable row was treated as zero-length or zero-token data. See saved endpoint responses and `stats.json` for details.

The main survey's published full counts override partial viewer counts where explicitly marked. Dataset-scale Qwen3 length histograms, license filtering, success-only sizes and unique token supply are **not established by this research** and remain required before dataset acquisition/training.

## Appendix B. Hub existence, revision and gating audit

All 64 linked survey IDs returned a valid Hub metadata record with a revision SHA and gate status. Below, `false` means ungated; `auto`/`manual` mean excluded without explicit sign-off. Full SHAs are retained to make the evidence reproducible; viewer samples can lag these revisions. Metadata access does not accept a gate or establish rights to every contained record.

| HF dataset ID | Checked revision SHA | Anonymous gate status |
|---|---|---|
| `Agent-Ark/Toucan-1.5M` | `0df3cf37f2abefb380370cfb02eabea2a35ae782` | `false` |
| `GAIR/LIMO` | `b60f4462da9d927930b9c9bd43399cf875564416` | `false` |
| `HuggingFaceTB/stack-edu` | `eeec5caac5cc3758a18f1d3ba4416837a9ba814c` | `false` |
| `Kwai-Klear/SWE-smith-mini_swe_agent_plus-trajectories-66k` | `750b2c11239fd5e32f97e6cfb9bf80fb9a9a2983` | `false` |
| `MegaScience/MegaScience` | `8df5586005374acba25aecc4f5469ce30fec605c` | `false` |
| `MegaScience/TextbookReasoning` | `ca7ecbec76d01bff2e99f3dc17735b02f87d4e96` | `false` |
| `NousResearch/hermes-function-calling-v1` | `dae3e1d28cfbcf4b915c04ea1e072030529b4bda` | `false` |
| `OpenCoder-LLM/opc-annealing-corpus` | `078e4bc1d39725cccc18514d2e3278a3fe191110` | `false` |
| `OpenHands/openhands-feedback` | `facf45600d625510b98222ec584a8c9ac59272a2` | `false` |
| `PotatoHD/agent-coding-traces-public` | `8e270e8ffc141625c050556e1642001c2974e68c` | `false` |
| `R2E-Gym/R2E-Gym-V1` | `903d405799ac435061c41e72260c81ca5100f964` | `false` |
| `R2E-Gym/R2EGym-SFT-Trajectories` | `63ab4eb37668f8be0104133c21d896bedbcf8404` | `false` |
| `SALT-NLP/SWE-chat` | `202b071f18e03c79df5a7287565ce2ebc5ee7756` | `auto` |
| `SWE-Factory/DeepSWE-Agent-Kimi-K2-Trajectories-2.8K` | `2a2175e291a0606376592af08b64c25afabe72a9` | `false` |
| `SWE-Gym/OpenHands-SFT-Trajectories` | `4aaa5a4a4b5861f4799d2336908760c190ac3b17` | `false` |
| `SWE-Gym/OpenHands-Sampled-Trajectories` | `baf3a4e4bff514d48ddc08a93a2ade5c126212c7` | `false` |
| `SWE-Gym/SWE-Gym` | `bb94ed9e39bbeb96a7fcbfb533b80f25a7fd59cb` | `false` |
| `SWE-bench/SWE-smith` | `ea6d7173829c7ec8fa16c22055699ff2e9188091` | `false` |
| `SWE-bench/SWE-smith-trajectories` | `08e109b4a59eaeebf80e4675cd125d42e7ac99a4` | `false` |
| `Salesforce/APIGen-MT-5k` | `abc4a517d67c541f85f6470cbd8fd3186b36830e` | `false` |
| `Salesforce/xlam-function-calling-60k` | `26d14ebfe18b1f7b524bd39b404b50af5dc97866` | `auto` |
| `Team-ACE/ToolACE` | `6bda777c88d21e5a204703c1ee45597a8fa4f734` | `false` |
| `a-m-team/AM-Qwen3-Distilled` | `498448170567e330435019c5321faa0a15e19118` | `false` |
| `a-m-team/AM-Thinking-v1-Distilled` | `186b575b5cc2113f8ba81d4f4ac9ae2494633829` | `false` |
| `allenai/dolma3_dolmino_mix-100B-1125` | `f23aa129fda8335ba9760057bcc1f0c02f3d068b` | `false` |
| `bigcode/commitpack` | `5eee2c845bf88dbffcafedb6e80d2a72a43fe575` | `false` |
| `bigcode/commitpackft` | `fc56fe33c030c6daa414c2b112c932b8eed085e6` | `false` |
| `choucsan/mimo-claude-code-traces-1k` | `39cc3fc3ed608fff800220445bad9eb1738516f8` | `false` |
| `facebook/natural_reasoning` | `99eea5dc6bfa45a925eb42600e81dc90377ba237` | `false` |
| `m-a-p/TerminalTraj` | `5c1823f4a8b9ca0cf02c27d2db52c5b35b53a308` | `false` |
| `m-a-p/TerminalTraj-5k-instances` | `64aebe6d102053dad64d8520f078e15b8a5cb500` | `false` |
| `nebius/SWE-agent-trajectories` | `68195a1450865274106246d0d0296a1d6807b88e` | `false` |
| `nebius/SWE-rebench` | `89cdfbab4ab1bd8f5a658bb212d1b63624f4f881` | `false` |
| `nebius/SWE-rebench-V2` | `10483de0f50fe5da545942705a76c6150171af7f` | `false` |
| `nebius/SWE-rebench-openhands-trajectories` | `35455389ab51bf5e2306bfd436ef72d0f98bf882` | `false` |
| `nlile/misc-merged-claude-code-traces-v1` | `ab456b000b13563156e84d75bfa4d20acccb4f88` | `false` |
| `nvidia/Llama-Nemotron-Post-Training-Dataset` | `ab2a40d258a6a4d9d4c277d702aeea445081766c` | `false` |
| `nvidia/Nemotron-Agentic-v1` | `650d590978ca35c8f1ecea2faf136e5fac421b62` | `false` |
| `nvidia/Nemotron-Post-Training-Dataset-v1` | `74e23eb6f830fef4a9e96a92f6f6262214cbb9a8` | `false` |
| `nvidia/Nemotron-Post-Training-Dataset-v2` | `5c89e01dd720ae0f4058445ed49c5fb68a03c76e` | `auto` |
| `nvidia/Nemotron-Pretraining-SFT-v1` | `3f1a5b884d0b890f02ead979ce698dc95debd953` | `manual` |
| `nvidia/Nemotron-SFT-Agentic-v2` | `7c804833427f633ccd53b582dbf02525fd680f78` | `false` |
| `nvidia/Nemotron-SFT-Agentic-v4` | `a4593a26ea83a700035bbe0ec1edc9ef3810669d` | `false` |
| `nvidia/Nemotron-SFT-SWE-v2` | `bd151f3f2d89c4804dda0083d912bd9f6a0a9fb7` | `false` |
| `nvidia/Nemotron-SFT-SWE-v3` | `3f73de64c1fe928a8f538fe45ccc10c228cc4c6a` | `false` |
| `nvidia/Nemotron-SWE-v1` | `0fe17a965b297a9c943a59050a14c42d5f0083ce` | `false` |
| `nvidia/Nemotron-Terminal-Corpus` | `a1667c4ffdadea02a89bffe4f1bb7ca2ff19f8d9` | `false` |
| `nvidia/Nemotron-Terminal-Synthetic-Tasks` | `7e53648e183cee7bcb0aed623cc91a121d37fa38` | `false` |
| `nvidia/OpenCodeReasoning` | `20a1ca19c0d050fe9057fc08339d6b370ec1c67a` | `false` |
| `nvidia/OpenCodeReasoning-2` | `eadf535931451525f3e5621d0f960c240bc62fd9` | `false` |
| `nvidia/OpenMathReasoning` | `d3d08664755704f422af97d43a7ff0ded4bd95df` | `false` |
| `nvidia/SWE-Hero-openhands-trajectories` | `150bc119e52c647216fce285fd801f16b6fd745b` | `false` |
| `nvidia/SWE-Zero-openhands-trajectories` | `7b3cd106d00f60918e722d33a1d74bc67072a7ea` | `false` |
| `open-r1/Mixture-of-Thoughts` | `e55fa28006c0d0ec60fb3547520f775dd42d02cd` | `false` |
| `open-r1/OpenR1-Math-220k` | `e4e141ec9dea9f8326f4d347be56105859b2bd68` | `false` |
| `open-thoughts/AgentTrove` | `b395a4307a2bc9950a90dc899438f149e115fc60` | `false` |
| `open-thoughts/OpenThoughts-Agent-v1-SFT` | `c5dc896981f4e3b7c5382669b1d1be0bc4b6a1a6` | `false` |
| `open-thoughts/OpenThoughts3-1.2M` | `61bcf9d4eb38b30295efc2021227a63cc5bb34c8` | `false` |
| `open-thoughts/TaskTrove` | `946884702046be1a7dcea2638186ad6b0d2ea103` | `false` |
| `simplescaling/s1K` | `278d72baaa2b887a7e76a70a0ae254a5a45536e4` | `false` |
| `simplescaling/s1K-1.1` | `96c411f1fe4c49d20f0e2a1565f61e1a28b0b84d` | `false` |
| `trace-commons/agent-traces` | `112ebd4d03ce852b00e935d523107c3d0c9a65bf` | `false` |
| `xlangai/AgentTrek` | `32aabe6fb48d8e2e7dae1678e6ff05ba23725b2c` | `false` |
| `zai-org/SWE-Dev-train` | `5888e5864886590ead78a69b6e60490a0d89a594` | `false` |
