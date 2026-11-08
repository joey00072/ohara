"""SFT source registry (docs/posttraining_research/opus_sft_recipe.md §2, §3.5).

Each source: the HF repo, the raw files to fetch (``(glob, max_bytes)``: ``max_bytes`` > 0 fetches
only the first bytes of a JSONL file, cut at the last full line), the adapter that turns a raw row
into normalized records (``adapters.py``), its domain and token target (the §3.5 table, Qwen3
tokens after filtering), the card license, and ``review=True`` for sources whose card license is
unset (kept out of the manifests by ``--exclude-license-review``).

Order is priority: cross-source prompt dedup keeps a prompt in the earliest source, except
between sources of the same ``share`` group (Math-v2 and Math-v4 share AoPS problems by design).
"""

from __future__ import annotations

from dataclasses import dataclass, field

B = 1_000_000_000
GB = 1_000_000_000

DOMAINS = ("agentic", "math", "code", "general", "long", "budget")
# Domain shares of the 16B token-passes and the stage split (§3.3). Revised 2026-11-06 from the §0 shares
# (33/29/20/11) for broad benchmark coverage: general (chat, IF, knowledge/science, multilingual, safety)
# 11% -> 18%, taken proportionally from agentic, math and code (docs/posttraining_research/sft_mix.md).
DOMAIN_SHARE = {"agentic": 0.30, "math": 0.26, "code": 0.19, "general": 0.18, "long": 0.05, "budget": 0.02}
TOTAL_TOKENS = 16 * B
S1_SHARE, S2_SHARE = 0.85, 0.15
S1_LEN, S2_LEN = 32768, 131072


@dataclass(frozen=True)
class Source:
    name: str
    repo: str
    files: tuple            # ((glob, max_bytes), ...)
    adapter: str
    domain: str
    target: float           # tokens (S1 + S2 pool), §3.5
    mode: str               # think | off | mixed
    license: str
    teacher: str
    review: bool = False    # card license unset: needs the user's sign-off
    share: str = ""         # cross-source dedup group
    k_per_prompt: int = 1   # samples kept per prompt group (shortest-correct selection)
    caps: dict = field(default_factory=dict)  # overrides of filters.CAPS for this source
    note: str = ""


def _swe_tail(*dirs):
    return tuple((f"data/{d}/train-*.parquet", 0) for d in dirs)


SOURCES = [
    # ------------------------------------------------------------------ math (4.6B)
    Source("math_v2", "nvidia/Nemotron-Math-v2",
           (("data/low.parquet", 0), ("data/medium.parquet", 0), ("data/high_part00.parquet", 0)),
           "nemotron_math_v2", "math", 2.35 * B, "think", "cc-by-4.0 / cc-by-sa-4.0", "gpt-oss-120b",
           share="math", k_per_prompt=2),
    Source("math_v2_nothink", "nvidia/Nemotron-Math-v2", (), "derived", "math", 0.5 * B, "off",
           "cc-by-4.0 / cc-by-sa-4.0", "gpt-oss-120b", share="math",
           note="final solutions of Math-v2 medium rows with the thinking stripped (answer-verified rows)"),
    Source("math_v4", "nvidia/Nemotron-SFT-Math-v4", (("data/train-*.parquet", 0),),
           "nemotron_messages", "math", 1.15 * B, "think", "cc-by-4.0 / cc-by-sa-4.0", "DeepSeek-V4-Pro",
           share="math", k_per_prompt=2),
    # ------------------------------------------------------------------ code (3.3B)
    Source("cp_python", "nvidia/Nemotron-SFT-Competitive-Programming-v2",
           (("data/competitive_programming_python_00.jsonl", 0), ("data/competitive_programming_python_01.jsonl", 0),
            ("data/exercism.jsonl", 0)),
           "nemotron_messages", "code", 0.6 * B, "think", "cc-by-4.0 / odc-by / mit", "DeepSeek-R1-0528",
           share="cp", k_per_prompt=10),
    Source("cp_cpp", "nvidia/Nemotron-SFT-Competitive-Programming-v2",
           (("data/competitive_programming_cpp_00.jsonl", 9 * GB),),
           "nemotron_messages", "code", 0.15 * B, "think", "cc-by-4.0 / odc-by / mit", "DeepSeek-R1-0528",
           share="cp", k_per_prompt=6),
    Source("dolci_think_python", "allenai/Dolci-Think-SFT-Python",
           tuple((f"data/train-{i:05d}-of-00045.parquet", 0) for i in range(0, 45, 2)),
           "messages", "code", 0.75 * B, "think", "unset (card)", "mixed (see card)", review=True),
    Source("code_nothink", "allenai/Dolci-Instruct-SFT", (), "derived", "code", 0.15 * B, "off", "odc-by",
           "mixed open models", note="code rows of Dolci-Instruct-SFT (no-think) + IF-Chat-v3 code rows"),
    # Extra code (S17; scouted 2026-11-07, docs/posttraining_research/sft_mix.md): verified reasoning traces from
    # open teachers on the competitive-programming pool (share "cp": a second teacher's solution of the same
    # problem is kept), function-level R1-0528 traces, and test-passing no-think code.
    Source("rstar_code", "microsoft/rStar-Coder", (("seed_sft/*.parquet", 0),), "rstar", "code", 0.55 * B, "think",
           "cc-by-4.0", "QwQ-32B (rStar-Coder paper)", share="cp", k_per_prompt=4,
           note="seed_sft only (human-written problems; synthetic_sft has GPT-4o problems); is_passed rows"),
    Source("synthetic1_code", "open-r1/SYNTHETIC-1-SFT-Data-Code_decontaminated", (("data/train-*.parquet", 0),),
           "messages", "code", 0.3 * B, "think", "apache-2.0 (PrimeIntellect/SYNTHETIC-1 parent)", "DeepSeek-R1",
           share="cp", k_per_prompt=4, note="unit-test score >= 0.9; open-r1 removed LiveCodeBench overlaps"),
    Source("cascade_code", "nvidia/Nemotron-Cascade-SFT-Stage-2",
           tuple((f"code/code_{i}.jsonl", 0) for i in range(1, 7)),
           "messages", "code", 0.6 * B, "mixed", "cc-by-4.0", "DeepSeek-R1-0528 / DeepSeek-V3-0324", review=True,
           k_per_prompt=2, note="opc-sft-stage2 rows only; part of its prompts are Magicoder (GPT-written) prompts"),
    Source("oci_nothink", "nvidia/OpenCodeInstruct", tuple((f"data/train-{i:05d}-of-00050.parquet", 0)
                                                           for i in range(0, 50, 2)),
           "oci", "code", 0.4 * B, "off", "cc-by-4.0", "Qwen2.5-Coder-32B-Instruct", review=True,
           note="average_test_score == 1; seeds include OSS-Instruct (GPT-written) prompts"),
    Source("magpie_coder", "Magpie-Align/Magpie-Qwen2.5-Coder-Pro-300K-v0.1", (("data/train-*.parquet", 0),),
           "messages", "code", 0.15 * B, "off", "other (Qwen license)", "Qwen2.5-Coder-32B-Instruct (Magpie)",
           review=True, note="good/excellent input quality, no repeats"),
    # ------------------------------------------------------------------ agentic (5.2B)
    Source("oswe", "nvidia/Open-SWE-Traces",
           _swe_tail(*(f"{h}/qwen38_flash_next/{t}/thinking-{e}" for h in
                       ("openhands", "minisweagent", "sweagent", "opencode", "claudecode")
                       for t in ("scale-swe", "swe-rebench-v2") for e in ("low", "medium")),
                     "openhands/qwen38_27b/scale-swe", "openhands/qwen38_27b/swe-rebench-v2",
                     "minisweagent/qwen38_27b/scale-swe"),
           "openai_traj", "agentic", 1.35 * B, "think", "cc-by-4.0", "Qwen3.8-Flash-Next / Qwen3.8-27B",
           share="swe", k_per_prompt=2),
    Source("swe_v3", "nvidia/Nemotron-SFT-SWE-v3",
           tuple((f"data/train-{i:05d}-of-00096.parquet", 0) for i in range(0, 96, 3)),
           "openai_traj", "agentic", 0.4 * B, "think", "cc-by-4.0 (+repo licenses)", "NVIDIA pipeline",
           share="swe", k_per_prompt=2),
    Source("swe_v35", "nvidia/Nemotron-SFT-SWE-v3.5", (("data/train-*.jsonl.gz", 0),),
           "openai_traj", "agentic", 0.1 * B, "think", "cc-by-4.0", "NVIDIA pipeline", share="swe",
           k_per_prompt=2),
    Source("swe_nebius", "nebius/SWE-rebench-openhands-trajectories", (("trajectories.parquet", 0),),
           "openai_traj", "agentic", 0.25 * B, "mixed", "cc-by-4.0", "Qwen3-Coder-480B", share="swe",
           k_per_prompt=2),
    Source("swe_smith_kwai", "Kwai-Klear/SWE-smith-mini_swe_agent_plus-trajectories-66k",
           (("data/train-*.parquet", 0),), "openai_traj", "agentic", 0.2 * B, "mixed", "mit",
           "see card", share="swe", k_per_prompt=2),
    Source("terminal", "nvidia/Nemotron-Terminal-Corpus",
           (("dataset_adapters/*.parquet", 0), ("synthetic_tasks/**/*.parquet", 0)),
           "terminus", "agentic", 0.5 * B, "think", "cc-by-4.0", "DeepSeek-V3.2", k_per_prompt=2),
    Source("ot_agent", "open-thoughts/OpenThoughts-Agent-SFT-100K", (("data/train-*.parquet", 0),),
           "terminus", "agentic", 0.3 * B, "think", "apache-2.0", "GLM-4.7-AWQ", k_per_prompt=2),
    Source("opencode", "nvidia/Nemotron-SFT-OpenCode-v1",
           tuple((f"{d}/data.jsonl", 1 * GB) for d in ("agent_skills", "agent_skills_question_tool",
                                                         "bash_only_tool", "bash_only_tool_skills", "general",
                                                         "question_tool")),
           "openai_traj", "agentic", 0.2 * B, "think", "cc-by-4.0", "Qwen3-Coder-480B"),
    Source("agentic_v4", "nvidia/Nemotron-SFT-Agentic-v4",
           (("data/tool_calling.jsonl", 5 * GB), ("data/knowledge_agent.jsonl", 3 * GB)),
           "openai_traj", "agentic", 0.5 * B, "mixed", "openmdw-1.1", "Qwen3.5-397B-A17B / GLM-5.2"),
    Source("toucan_sft", "Agent-Ark/Toucan-1.5M", (("SFT/train-*.parquet", 0),),
           "openai_traj", "agentic", 0.35 * B, "mixed", "apache-2.0", "Qwen3-32B / Kimi-K2 / gpt-oss-120b"),
    Source("ultradata_agent", "openbmb/UltraData-SFT-Agent-2609",
           (("data/Code_Agent/Code_Agent_part-[123]-of-7.jsonl", 0), ("data/Tool_Use/*.jsonl", 0),
            ("data/Search_Agent/*.jsonl", 0), ("data/General_Agent/General_Agent_part-0[1-4]-of-32.jsonl", 0)),
           "openai_traj", "agentic", 0.3 * B, "mixed", "apache-2.0 (redistribution caveat)", "various"),
    Source("dolci_tool_use", "allenai/Dolci-Instruct-SFT-Tool-Use", (("data/train-*.parquet", 0),),
           "messages", "agentic", 0.15 * B, "off", "unset (card)", "see card", review=True),
    Source("agentic_v2_search", "nvidia/Nemotron-SFT-Agentic-v2", (("data/search.jsonl", 0),),
           "openai_traj", "agentic", 0.05 * B, "mixed", "cc-by-4.0 / apache-2.0 / mit", "DeepSeek-V3.2"),
    Source("coderforge", "togethercomputer/CoderForge-Preview",
           tuple((f"trajectories/filtered_reward1-{i:05d}-of-00224.parquet", 0) for i in range(0, 224, 4)),
           "openai_traj", "agentic", 0.2 * B, "mixed", "unset (card)", "not stated", review=True,
           share="swe", k_per_prompt=2),
    # ------------------------------------------------------------------ general (1.8B)
    Source("ifchat_v3", "nvidia/Nemotron-SFT-Instruction-Following-Chat-v3",
           (("data/instruction_following.jsonl", 0), ("data/chat.jsonl", 6 * GB)),
           "nemotron_messages", "general", 0.85 * B, "mixed", "odc-by / cc-by-4.0 / apache-2.0 / other",
           "gpt-oss-120b / GLM-5"),
    Source("dolci_instruct", "allenai/Dolci-Instruct-SFT", (("data/train-*.parquet", 0),),
           "messages", "general", 0.4 * B, "off", "odc-by", "mixed open models"),
    Source("smoltalk2", "HuggingFaceTB/smoltalk2",
           tuple((f"SFT/{n}-*.parquet", 0) for n in (
               "multi_turn_reasoning_if_think", "smolagents_toolcalling_traces_think",
               "smoltalk_systemchats_Qwen3_32B_think", "smoltalk_everyday_convs_reasoning_Qwen3_32B_think",
               "table_gpt_Qwen3_32B_think", "smoltalk_smollm3_smol_magpie_ultra_no_think",
               "smoltalk_smollm3_systemchats_30k_no_think", "smoltalk_smollm3_smol_summarize_no_think",
               "smoltalk_smollm3_smol_rewrite_no_think", "smoltalk_smollm3_everyday_conversations_no_think",
               "smoltalk_smollm3_explore_instruct_rewriting_no_think")),
           "messages", "general", 0.3 * B, "mixed", "unset (card; per-subset)", "Qwen3-32B and others",
           review=True),
    Source("science_v2", "nvidia/Nemotron-SFT-Science-v2",
           (("syn_mcq.jsonl", 0), ("rqa.jsonl", 2 * GB), ("so.jsonl", 2 * GB), ("vendor.jsonl", 2 * GB)),
           "nemotron_messages", "general", 0.6 * B, "think", "cc-by-sa-4.0", "gpt-oss / Kimi-K2 / DeepSeek-V3.2"),
    Source("safety_v2", "nvidia/Nemotron-SFT-Safety-v2", (("data/train.jsonl", 0),),
           "nemotron_messages", "general", 0.1 * B, "mixed", "cc-by-4.0 / apache-2.0 / mit", "see card"),
    # multilingual-lite (general): translated STEM MCQ (reasoning in English, answer in de/es/fr/it/ja/zh;
    # the math and code translations are left out: translated AIME / LCB statements escape 13-gram decontam),
    # human-written Aya prompts and answers (major languages only), smoltalk2's multilingual Qwen3-32B chats.
    Source("ml_nemotron", "nvidia/Nemotron-SFT-Multilingual-v1",
           tuple((f"data/super-v3_stem_{lang}_translated_postedit_final.jsonl", 700 * 1024 * 1024)
                 for lang in ("de", "es", "fr", "it", "ja", "zh")),
           "nemotron_messages", "general", 0.35 * B, "think", "cc-by-4.0", "Nemotron 3 Super pipeline (see card)"),
    Source("ml_aya", "CohereLabs/aya_dataset", (("data/train-00000-of-00001.parquet", 0),),
           "aya", "general", 0.05 * B, "off", "apache-2.0", "human annotators"),
    Source("smoltalk2_ml", "HuggingFaceTB/smoltalk2",
           tuple((f"SFT/{n}-*.parquet", 0) for n in (
               "smoltalk_multilingual8_Qwen3_32B_think", "aya_dataset_Qwen3_32B_think",
               "smoltalk_multilingual_8languages_lang_5_no_think")),
           "messages", "general", 0.15 * B, "mixed", "unset (card; per-subset)", "Qwen3-32B and others",
           review=True),
    # ------------------------------------------------------------------ long (S2)
    Source("lc_transduction", "nvidia/Nemotron-SFT-Long-Context-Transduction-v1", (("data/train.jsonl", 0),),
           "messages", "long", 0.3 * B, "off", "openmdw-1.1", "see card"),
    Source("lc_longalign", "HuggingFaceTB/smoltalk2", (("SFT/LongAlign_64k_Qwen3_32B_yarn_131k_think-*.parquet", 0),),
           "messages", "long", 0.1 * B, "think", "unset (card; per-subset)", "Qwen3-32B (YaRN 131k)", review=True),
    # ------------------------------------------------------------------ budget truncation (derived)
    Source("budget_trunc", "", (), "derived", "budget", 0.3 * B, "think", "as parent", "as parent",
           note="math/code think samples cut at a random budget + BUDGET_PHRASE + the teacher's answer"),
]

BY_NAME = {s.name: s for s in SOURCES}
PRIORITY = {s.name: i for i, s in enumerate(SOURCES)}

# Sources excluded from SFT entirely (§2.3, §6.2): closed-model teachers, tau-bench / BFCL lineage.
EXCLUDED = {
    "Salesforce/APIGen-MT-5k": "tau-bench lineage",
    "nvidia/Nemotron-Math-Proofs-v3-SFT": "every trace exceeds the 16k thinking cap (rows average ~600 KB)",
    "nvidia/Nemotron-System-User-Instruction-Hierarchy-v1": "RL rubrics only (prompts + criteria, no responses)",
    "nvidia/ToolScale": "tau-bench lineage",
    "SWE-bench/SWE-smith-trajectories": "closed-model teacher (Claude 3.7)",
    "allenai/TMax-SFT-16.5K": "closed-model teacher",
    "smoltalk2/xlam_traces_no_think": "APIGen / BFCL lineage (xLAM)",
    "smoltalk2/hermes_function_calling_v1_no_think": "GPT-4 generated function-calling data",
}

# Closed-model teachers: rows that name one of these generators are dropped.
CLOSED_TEACHER_RE = r"(?i)\b(gpt-4|gpt-4o|gpt-5|o1-|o3-|o4-mini|claude|gemini|anthropic|openai/gpt-(?!oss))"
