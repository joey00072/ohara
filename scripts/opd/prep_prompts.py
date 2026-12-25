"""Prompt pools for on-policy distillation (OPD) of Ohara-D28-A1B, from the normalized SFT data.

    R=$OHARA_AR/sft-prep  O=$OHARA_AR/opd/prompts
    python prep_prompts.py gen      --root R --out O --pool math     # one job per pool
    python prep_prompts.py finalize --root R --out O                 # decontam, dedup, quotas, manifest

OPD samples a prompt, the student answers in a thinking mode, the teacher scores every token. A
prompt is the context of the next assistant turn: ``messages`` end with a user or tool message
(system kept, no reasoning line, earlier assistant turns without ``reasoning_content``).

``gen``: the norm metadata (``norm/<source>/*.parquet``: row/sub/group/ph/n, no messages) picks
records per source (seeded shuffle, one per prompt group, eval exact-hash matches dropped); only
the units holding them are re-read from ``raw/`` and re-adapted (``scripts/sft/adapters.py``, same
row/sub numbering as ``prep.py norm``). Single-turn pools keep the context up to the last user
turn; agent pools use prefix replay (cuts right before an assistant turn: the first assistant
turn always, plus up to 2 random later ones). Prompts longer than the pool cap but within the
long-context range go to the ``long`` pool. Exact-hash and competition-math user-turn decontam
are applied here; the system + user text of every record is 13-gram scanned
(``scripts/data/decontam.py``: ``scan_shard``) and the scans are decided in ``finalize``.

``finalize``: 13-gram decision over all scans (``decontam.decide``: paragraph rule, boilerplate
n-grams ignored), dedup by prompt group and normalized prompt hash across pools in priority order,
per-source quotas (shortfall goes to ``fill`` sources), ``<pool>.jsonl`` + ``.stats.json``, the
``smoke`` pool and ``manifest.json``.

Line schema: id, pool, domain, source, messages, tools, modes (thinking modes only: OPD is
thinking-mode), answer (math final answer or null), tests (code tests or null), prompt_tokens
(``qwen3_chat.generation_prompt`` with ``reasoning="medium"``), meta (group, ref, license,
license_review, verifiable, next for agent cuts, ...).
"""

from __future__ import annotations

import argparse
import collections
import gzip
import hashlib
import json
import math
import random
import re
import sys
import time
from dataclasses import dataclass, field, replace
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
for p in (REPO / "scripts" / "sft", REPO / "scripts" / "data", REPO):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import adapters as A  # noqa: E402
import sft_sources as S  # noqa: E402

from ohara import qwen3_chat as Q  # noqa: E402

MODES = ["low", "medium", "high"]  # OPD is thinking-mode only
COUNT_REASONING = "medium"         # reasoning line used for prompt_tokens
LONG_MIN, LONG_MAX = 8192, 120_000
OVERSAMPLE = 1.35                  # candidates per final slot (decontam / dedup / length losses)
MAX_CUTS = 3
CHARS_PER_TOKEN = 3.0              # conservative estimate for choosing cut points (exact count after)
EOS = 151643


@dataclass(frozen=True)
class Pool:
    name: str
    domain: str
    kind: str                       # single | replay
    cap: int
    max_tokens: int
    weights: dict                   # source -> share of the cap; "*" = any other source (long pool)
    fill: tuple = ()                # sources that take the shortfall of the others
    min_tokens: int = 0
    long_records: int = 0           # replay pools: extra long trajectories cut for the long pool
    cuts_per_record: float = 1.0
    gen_sources: tuple = field(default=())  # sources read by this pool's gen job (default: weights)

    def sources(self):
        return self.gen_sources or tuple(s for s in self.weights if s != "*")


# No-think-only sources (dolci_instruct, smoltalk2 chat, oci_nothink, magpie_coder, dolci_tool_use)
# still give prompts, at lower shares and never as fill.
POOLS = {p.name: p for p in [
    Pool("chat_if", "general", "single", 60_000, 8192,
         {"ifchat_v3": 0.50, "safety_v2": 0.10, "smoltalk2_ml": 0.12, "smoltalk2": 0.10, "dolci_instruct": 0.10,
          "ml_aya": 0.08}, fill=("ifchat_v3", "smoltalk2_ml", "safety_v2")),
    Pool("math", "math", "single", 60_000, 4096, {"math_v2": 0.55, "math_v4": 0.45}, fill=("math_v2", "math_v4")),
    Pool("code", "code", "single", 50_000, 8192,
         {"cp_python": 0.20, "cp_cpp": 0.08, "rstar_code": 0.12, "synthetic1_code": 0.12, "cascade_code": 0.14,
          "dolci_think_python": 0.14, "oci_nothink": 0.12, "magpie_coder": 0.08},
         fill=("cp_python", "cascade_code", "dolci_think_python", "synthetic1_code")),
    Pool("stem", "stem", "single", 40_000, 8192, {"science_v2": 0.70, "ml_nemotron": 0.30},
         fill=("science_v2", "ml_nemotron")),
    Pool("tools", "agentic", "replay", 60_000, 16_384,
         {"agentic_v4": 0.40, "toucan_sft": 0.25, "ultradata_agent": 0.20, "dolci_tool_use": 0.12,
          "agentic_v2_search": 0.03}, fill=("agentic_v4", "toucan_sft", "ultradata_agent"),
         long_records=600, cuts_per_record=2.0),
    Pool("agentic_swe", "agentic", "replay", 20_000, 24_576,
         {"oswe": 0.22, "swe_v3": 0.15, "terminal": 0.18, "ot_agent": 0.15, "swe_smith_kwai": 0.10,
          "opencode": 0.10, "coderforge": 0.10}, fill=("oswe", "terminal", "swe_v3", "ot_agent"),
         long_records=2500, cuts_per_record=2.5),
    Pool("long", "long", "single", 10_000, LONG_MAX,
         {"lc_longalign": 0.30, "lc_transduction": 0.30, "*": 0.40}, fill=("*", "lc_longalign", "lc_transduction"),
         min_tokens=LONG_MIN, gen_sources=("lc_longalign", "lc_transduction")),
]}
# finalize order: dedup keeps a prompt in the first pool that has it.
PRIORITY = ["math", "code", "stem", "tools", "agentic_swe", "chat_if", "long"]
SMOKE_SIZE, SMOKE_MAX_TOKENS = 500, 2048
# non-tool pools: rows that offer tools (Math-v2 TIR, Science-v2 code tool) are skipped (no executor).
_LCB_ID = re.compile(r"\b((?:abc|arc|agc)\d{3}_[a-h]\d?)\b")


# ---------------------------------------------------------------- small helpers
def h64(text: str) -> str:
    return A.h64(text)


def norm_hash(text: str) -> str:
    """decontam.problem_hash / the norm ``ph``: blake2b-8 of the lower-cased alphanumeric words."""
    return A.h64(A.norm_text(text or ""))


def stable_unit(key: str) -> float:
    """Deterministic number in [0, 1) from a string."""
    return int(hashlib.blake2b(key.encode(), digest_size=8).hexdigest(), 16) / 2.0 ** 64


def percentiles(values) -> dict:
    if not values:
        return {}
    a = np.asarray(values)
    out = {f"p{q}": int(np.percentile(a, q)) for q in (1, 5, 25, 50, 75, 95, 99)}
    out.update(min=int(a.min()), max=int(a.max()), mean=round(float(a.mean()), 1))
    return out


def strip_history(messages) -> list[dict]:
    """Copies with ``reasoning_content`` removed from assistant turns (Qwen3 drops history reasoning)."""
    out = []
    for m in messages:
        m = {k: v for k, v in m.items() if k != "reasoning_content"}
        out.append(m)
    return out


def last_user_index(messages) -> int:
    for i in range(len(messages) - 1, -1, -1):
        if messages[i]["role"] == "user":
            return i
    return -1


def single_context(messages) -> list[dict] | None:
    """Context up to (and including) the last user turn; None when there is no user turn."""
    i = last_user_index(messages)
    if i < 0:
        return None
    return strip_history(messages[:i + 1])


def cut_points(messages) -> list[int]:
    """Indices of assistant turns that follow a user or tool message (valid replay cuts)."""
    return [i for i, m in enumerate(messages)
            if m["role"] == "assistant" and i > 0 and messages[i - 1]["role"] in ("user", "tool")
            and any(x["role"] == "user" for x in messages[:i])]


def _est_tokens(messages, tools) -> list[int]:
    """Estimated prompt tokens before each message index (index i -> tokens of messages[:i])."""
    base = len(json.dumps(tools, ensure_ascii=False)) if tools else 0
    out, total = [], base
    for m in messages:
        out.append(int(total / CHARS_PER_TOKEN))
        size = len(m.get("content") or "") + len(json.dumps(m.get("tool_calls") or [], ensure_ascii=False)) + 20
        total += size
    out.append(int(total / CHARS_PER_TOKEN))
    return out


def choose_cuts(messages, tools, rng: random.Random, max_tokens: int, max_cuts: int = MAX_CUTS,
                min_tokens: int = 0) -> list[int]:
    """Up to ``max_cuts`` replay cuts whose estimated context is within [min_tokens, max_tokens]:
    the first valid cut always, the rest uniformly from the later ones."""
    est = _est_tokens(messages, tools)
    cuts = [i for i in cut_points(messages) if min_tokens <= est[i] <= max_tokens]
    if not cuts:
        return []
    if min_tokens:  # long cuts: any one
        return sorted(rng.sample(cuts, min(max_cuts, len(cuts))))
    first, rest = cuts[0], cuts[1:]
    return sorted([first] + rng.sample(rest, min(max_cuts - 1, len(rest))))


def replay_context(messages, cut: int) -> tuple[list[dict], str]:
    """(context before assistant turn ``cut``, ``"tool_call"`` | ``"answer"``)."""
    nxt = "tool_call" if messages[cut].get("tool_calls") else "answer"
    return strip_history(messages[:cut]), nxt


def decon_text(messages) -> str:
    """The text the 13-gram rule reads: system + every user turn (tool results excluded)."""
    parts = [m.get("content") or "" for m in messages if m["role"] in ("system", "user")]
    return "\n\n".join(p for p in parts if p.strip())


def verifiable(answer, tests) -> str | None:
    if answer not in (None, ""):
        return "math_answer"
    if tests:
        return "code_tests"
    return None


def _meta_small(meta: dict) -> dict:
    out = {}
    for k, v in (meta or {}).items():
        if k == "problem" or v is None:
            continue
        if isinstance(v, (str, int, float, bool)):
            out[k] = v[:200] if isinstance(v, str) else v
    return out


# ---------------------------------------------------------------- answers / tests from raw rows
def raw_answer(source: str, row: dict):
    if source in ("math_v2", "math_v4"):
        ans = row.get("expected_answer")
        return str(ans).strip() if ans not in (None, "") else None
    return None


def raw_tests(source: str, row: dict):
    if source == "oci_nothink":
        tests = A.parse(row.get("unit_tests"))
        if isinstance(tests, list) and tests:
            return {"kind": "python_asserts", "asserts": [str(t).strip() for t in tests if str(t).strip()]}
    return None


def lcb_hit(row: dict, lcb_ids: set) -> bool:
    """Competitive-programming rows that name a LiveCodeBench-window AtCoder task id."""
    if not lcb_ids:
        return False
    for k, v in row.items():
        if k in ("messages", "conversations") or not isinstance(v, str):
            continue
        for m in _LCB_ID.findall(v.lower()):
            if m in lcb_ids:
                return True
    return False


# ---------------------------------------------------------------- decontam
class Decon:
    """Exact-hash, competition-math user-turn and LCB-id rules (applied in gen) and the 13-gram
    scan buffers (decided in finalize). ``user_check(text) -> bool`` and ``scan(path) -> arrays``
    are injectable for tests."""

    def __init__(self, exact: set, user_check=None, lcb_ids: set | None = None):
        self.exact = exact
        self.user_check = user_check
        self.lcb_ids = lcb_ids or set()

    @classmethod
    def from_root(cls, root: Path):
        import decontam as D
        from tokenizers import Tokenizer

        d = root / "decontam"
        exact = set(json.loads((d / "exact_hashes.json").read_text()))
        tables = D.token_tables(root / "tokenizer" / "tokenizer.json")
        tok = Tokenizer.from_file(str(root / "tokenizer" / "tokenizer.json"))
        tok.encode_special_tokens = True
        user_set = D.EvalSet(d / "user_ngrams.npz")

        def user_check(text: str) -> bool:
            grams = D.text_ngrams([text], tok, tables)
            return bool(grams.size) and int(user_set.member(grams).sum()) >= 2

        lcb = json.loads((d / "lcb_window.json").read_text()) if (d / "lcb_window.json").exists() else {}
        lcb_ids = {str(x).lower() for x in lcb.get("problems", []) if _LCB_ID.fullmatch(str(x).lower())}
        return cls(exact, user_check, lcb_ids)

    def rule_hits(self, messages, problem: str | None = None, row: dict | None = None) -> list[str]:
        """Exact prompt hash (first user turn, last user turn, the source's problem field),
        competition-math 13-gram user-turn rule, LiveCodeBench window ids."""
        users = [m.get("content") or "" for m in messages if m["role"] == "user"]
        texts = [t for t in {users[0] if users else "", users[-1] if users else "", problem or ""} if t]
        hits = []
        if any(norm_hash(t) in self.exact for t in texts):
            hits.append("exact_prompt")
        if self.user_check is not None and any(self.user_check(t) for t in texts):
            hits.append("user_13gram_math")
        if row is not None and lcb_hit(row, self.lcb_ids):
            hits.append("lcb_window_id")
        return hits


class ScanBuffer:
    """Per-source buffers of (ref, token ids) written as EOS-separated .bin chunks and 13-gram
    scanned with ``decontam.scan_shard``; the scans (+ ref lists) are kept as npz/json."""

    def __init__(self, out_dir: Path, tokenizer, scan_fn, chunk_tokens: int = 4_000_000):
        self.dir = out_dir
        self.dir.mkdir(parents=True, exist_ok=True)
        self.tok, self.scan_fn, self.chunk_tokens = tokenizer, scan_fn, chunk_tokens
        self.buf: dict[str, list] = collections.defaultdict(list)
        self.size: collections.Counter = collections.Counter()
        self.index: collections.Counter = collections.Counter()

    def add(self, source: str, ref: str, text: str):
        self.buf[source].append((ref, text))
        self.size[source] += len(text) // 3
        if self.size[source] >= self.chunk_tokens:
            self.flush(source)

    def flush(self, source: str | None = None):
        for s in [source] if source else list(self.buf):
            items = self.buf.pop(s, [])
            self.size[s] = 0
            if not items:
                continue
            ids = encode_texts(self.tok, [t for _, t in items])
            arr = np.concatenate([np.asarray(x + [EOS], dtype="<u4") for x in ids])
            k = self.index[s]
            self.index[s] += 1
            stem = self.dir / f"{s}__{k:04d}"
            arr.tofile(stem.with_suffix(".bin"))
            sc = self.scan_fn(stem.with_suffix(".bin"))
            np.savez(stem.with_suffix(".npz"), **sc)
            stem.with_suffix(".refs.json").write_text(json.dumps([r for r, _ in items]))
            stem.with_suffix(".bin").unlink()


def encode_texts(tok, texts: list[str]) -> list[list[int]]:
    """Token ids per text (``tokenizers.Tokenizer`` batch encode, or any callable for tests)."""
    if hasattr(tok, "encode_batch"):
        return [e.ids for e in tok.encode_batch(texts, add_special_tokens=False)]
    return [tok(t) for t in texts]


def load_scans(scan_dirs: list[Path]) -> tuple[dict, dict, dict]:
    """({(source, "prompt", stem): scan arrays}, {source: docs}, {stem: [refs]})."""
    scans, docs, refs = {}, collections.Counter(), {}
    for d in scan_dirs:
        for npz in sorted(d.glob("*.npz")):
            source = npz.stem.split("__")[0]
            sc = dict(np.load(npz))
            key = (source, "prompt", f"{d.name}/{npz.stem}")
            scans[key] = sc
            docs[source] += int(sc["docs"])
            refs[key[2]] = json.loads(npz.with_suffix(".refs.json").read_text())
    return scans, dict(docs), refs


def contaminated_refs(scans: dict, docs: dict, refs: dict, evals) -> dict[str, list[str]]:
    """{ref: [eval tasks]} for prompts that the 13-gram policy (``decontam.decide``) removes."""
    import decontam as D

    if not scans:
        return {}
    _, removed = D.decide(scans, docs, evals)
    out: dict[str, list[str]] = {}
    for key, tasks in removed.items():
        names = refs[key[2]]
        for doc, t in tasks.items():
            out.setdefault(names[int(doc)], [])
            out[names[int(doc)]] = sorted(set(out[names[int(doc)]]) | set(t))
    return out


# ---------------------------------------------------------------- raw rows
def iter_wanted_rows(root: Path, unit: dict, wanted: set):
    """(row index, raw row) for the wanted row indices of a unit; numbering matches
    ``prep.iter_rows`` (non-blank lines / parquet rows, counted from the unit start)."""
    path = root / unit["path"]
    if not wanted:
        return
    last = max(wanted)
    if path.suffix == ".parquet":
        import pyarrow.parquet as pq

        pf = pq.ParquetFile(path)
        lo, hi = unit["rg"]
        start = 0
        for g in range(lo, hi):
            n = pf.metadata.row_group(g).num_rows
            if any(start <= r < start + n for r in wanted):
                pos = start
                for b in pf.iter_batches(batch_size=64, row_groups=[g]):
                    here = [r for r in range(pos, pos + b.num_rows) if r in wanted]
                    for r in here:
                        yield r, b.slice(r - pos, 1).to_pylist()[0]
                    pos += b.num_rows
            start += n
            if start > last:
                return
        return
    if path.name.endswith(".gz"):
        r = 0
        with gzip.open(path, "rt") as f:
            for line in f:
                if not line.strip():
                    continue
                if r in wanted:
                    yield r, json.loads(line)
                r += 1
                if r > last:
                    return
        return
    lo, hi = unit["bytes"]
    r = 0
    with open(path, "rb") as f:
        if lo > 0:
            f.seek(lo - 1)
            if f.read(1) != b"\n":
                f.readline()
        while f.tell() < hi:
            line = f.readline()
            if not line:
                break
            if not line.strip():
                continue
            if r in wanted:
                try:
                    yield r, json.loads(line)
                except ValueError:
                    pass
            r += 1
            if r > last:
                return


def load_norm_meta(root: Path, source: str):
    """Norm metadata of one source as a DataFrame (+ ``unit``): one row per kept SFT record."""
    import pandas as pd
    import pyarrow.parquet as pq

    cols = ["source", "row", "sub", "id", "group", "ph", "variant", "n", "tir", "pass_rate", "difficulty", "mode"]
    frames = []
    for f in sorted((root / "norm" / source).glob("*.parquet")):
        if not f.with_suffix(".stats.json").exists():
            continue
        pf = pq.ParquetFile(f)
        have = [c for c in cols if c in pf.schema_arrow.names]
        if "source" not in have:
            continue
        t = pq.read_table(f, columns=have).to_pandas()
        t["unit"] = f"{source}/{f.stem}"
        frames.append(t)
    if not frames:
        return pd.DataFrame(columns=cols + ["unit"])
    return pd.concat(frames, ignore_index=True)


# ---------------------------------------------------------------- gen
def quota(pool: Pool, source: str) -> int:
    return int(math.ceil(pool.cap * pool.weights.get(source, 0)))


def prepare_records(df, pool: Pool, source: str, exact: set, rng: np.random.Generator, log: collections.Counter):
    """Candidate records of one source in a seeded random order: the source's own non-variant,
    non-TIR records, one per prompt group / normalized prompt hash, eval exact hashes dropped."""
    if df.empty:
        return df
    log["norm_records"] += len(df)
    df = df[(df["source"] == source) & (df["variant"].fillna("") == "")]
    if "tir" in df:
        df = df[~df["tir"].fillna(False).astype(bool)]
    ex = df["ph"].isin(exact)
    log["decontam:exact_prompt(norm)"] += int(ex.sum())
    df = df[~ex]
    df = df.iloc[rng.permutation(len(df))]
    df = df.drop_duplicates("group").drop_duplicates("ph")
    log["unique_prompts"] += len(df)
    if pool.min_tokens:  # long pool: only records that can reach the range
        df = df[df["n"] >= pool.min_tokens // 2]
    return df


def source_targets(pool: Pool, source: str) -> tuple[int, int]:
    """(prompt items, long records) one gen job aims for from ``source``."""
    share = quota(pool, source) if source in pool.weights else pool.cap
    if source in pool.fill:
        share = int(share * 1.6)  # fill sources also cover other sources' shortfall
    long = int(math.ceil(pool.long_records * pool.weights.get(source, 0) * 3)) if pool.long_records else 0
    return int(math.ceil(share * OVERSAMPLE)), long


def unit_plan(df, rng: np.random.Generator) -> list[tuple[str, object]]:
    """(unit, its candidate records in random order) for the units in a random order."""
    groups = dict(list(df.groupby("unit", sort=False)))
    names = list(groups)
    rng.shuffle(names)
    return [(u, groups[u]) for u in names]


def make_item(pool: Pool, src: S.Source, rec: dict, messages, tools, *, cut=None, nxt=None, answer=None,
              tests=None, ref: str, norm: dict) -> dict:
    rid = f"{src.name}:{rec['id']}" + (f"@{cut}" if cut is not None else "")
    meta = {"group": str(rec["group"]), "ph": norm_hash(rec["meta"].get("problem") or rec["prompt"]),
            "ref": ref, "license": src.license, "license_review": bool(src.review),
            "verifiable": verifiable(answer, tests), "source_mode": rec["mode"], "turns": sum(
                m["role"] == "user" for m in messages)}
    if nxt is not None:
        meta["next"] = nxt
        meta["cut"] = cut
        nxt_msg = rec["messages"][cut]
        if nxt_msg.get("tool_calls"):
            meta["ref_tools"] = [c["function"]["name"] for c in nxt_msg["tool_calls"]][:8]
    for k in ("difficulty", "pass_rate"):
        v = norm.get(k)
        if v is not None and not (isinstance(v, float) and math.isnan(v)):
            meta[k] = round(float(v), 4)
    meta.update({f"src_{k}": v for k, v in _meta_small(rec["meta"]).items()})
    return {"id": rid, "pool": pool.name, "domain": pool.domain, "source": src.name, "messages": messages,
            "tools": tools or None, "modes": list(MODES), "answer": answer, "tests": tests,
            "prompt_tokens": None, "meta": meta}


def build_items(pool: Pool, src: S.Source, rec: dict, row: dict, rng: random.Random, *, long_only: bool,
                log: collections.Counter) -> list[dict]:
    """Prompt items of one adapted record (before token counting)."""
    tools = rec["tools"] or None
    norm = rec.pop("_norm", {})
    ref = rec.pop("_ref")
    answer, tests = raw_answer(src.name, row), raw_tests(src.name, row)
    msgs = rec["messages"]
    if pool.kind == "single":
        if tools and any(m.get("tool_calls") for m in msgs):
            log["skip:uses_tools"] += 1
            return []
        if tools:
            log["tools_dropped_unused"] += 1
        ctx = single_context(msgs)
        if ctx is None:
            log["skip:no_user"] += 1
            return []
        return [make_item(pool, src, rec, ctx, None, answer=answer, tests=tests, ref=ref, norm=norm)]
    if long_only:
        cuts = choose_cuts(msgs, tools, rng, LONG_MAX, max_cuts=1, min_tokens=LONG_MIN)
    else:
        cuts = choose_cuts(msgs, tools, rng, pool.max_tokens)
    if not cuts:
        log["skip:no_cut_in_range"] += 1
        return []
    out = []
    for c in cuts:
        ctx, nxt = replay_context(msgs, c)
        it = make_item(pool, src, rec, ctx, tools, cut=c, nxt=nxt, ref=ref, norm=norm)
        if long_only:
            it["pool"], it["domain"] = "long", "long"
            it["meta"]["origin_pool"] = pool.name
        out.append(it)
    return out


def gen(args):
    from tokenizers import Tokenizer

    import decontam as D

    root, out = Path(args.root), Path(args.out)
    pool = scaled(POOLS[args.pool], args.scale)
    cand = out / "cand"
    cand.mkdir(parents=True, exist_ok=True)
    tok = Tokenizer.from_file(str(root / "tokenizer" / "tokenizer.json"))
    tables = D.token_tables(root / "tokenizer" / "tokenizer.json")
    evals = D.EvalSet(root / "decontam" / "eval_ngrams.npz")
    decon = Decon.from_root(root)
    scan_dir = cand / f"{pool.name}.scan"
    if scan_dir.exists():
        for f in scan_dir.iterdir():
            f.unlink()
    scans = ScanBuffer(scan_dir, tok, lambda p: D.scan_shard(p, tables, evals))
    units = {u["name"]: u for u in json.loads((root / "units.json").read_text())}
    stats = {"pool": pool.name, "sources": {}}
    files = {"main": open(cand / f"{pool.name}.jsonl.tmp", "w"), "long": open(cand / f"{pool.name}.long.jsonl.tmp", "w")}
    t0 = time.time()
    for si, source in enumerate(pool.sources()):
        src = S.BY_NAME[source]
        log = collections.Counter()
        rng_np = np.random.default_rng(args.seed + si)
        rng = random.Random(args.seed * 1000 + si)
        df = prepare_records(load_norm_meta(root, source), pool, source, decon.exact, rng_np, log)
        target, long_target = source_targets(pool, source)
        plan = unit_plan(df, rng_np) if len(df) else []
        del df
        per_unit = max(64, int(math.ceil(target / pool.cuts_per_record / max(1, min(len(plan), 4)))))
        adapter = A.ADAPTERS[src.adapter]
        long_left = long_target
        for uname, recs_df in plan:
            made = log["items:main"] if pool.name != "long" else log["items:long"]
            if made >= target and long_left <= 0:
                break
            left = max(0, target - made)
            k = min(per_unit, int(math.ceil(left / pool.cuts_per_record * 1.15))) if left else 0
            main = recs_df.iloc[:k]
            long = recs_df.iloc[k:]
            long = long[long["n"] >= 12_000].iloc[:max(0, long_left)] if long_left > 0 else long.iloc[:0]
            long_left -= len(long)
            log["sampled"] += len(main)
            log["sampled_long"] += len(long)
            log["units_read"] += 1
            wanted = {}
            for kind, frame in (("main", main), ("long", long)):
                for r in frame.itertuples(index=False):
                    wanted[(int(r.row), int(r.sub))] = (kind, {"difficulty": r.difficulty, "pass_rate": r.pass_rate})
            unit = units[uname]
            ctx = {"file_tag": unit["tag"], "harness": unit["path"].split("/data/")[-1].split("/")[0]
                   if source == "oswe" else None}
            rows = {r for r, _ in wanted}
            pending = []
            for r, row in iter_wanted_rows(root, unit, rows):
                try:
                    recs = list(adapter(src, row, ctx))
                except Exception as e:  # noqa: BLE001
                    log[f"skip:adapter:{type(e).__name__}:{str(e)[:30]}"] += 1
                    continue
                for k2, rec in enumerate(recs):
                    if (r, k2) not in wanted or rec["source"] != source:
                        continue
                    kind, norm = wanted[(r, k2)]
                    ref = f"{uname}#{r}#{k2}"
                    rec["_norm"], rec["_ref"] = norm, ref
                    hits = decon.rule_hits(rec["messages"], rec["meta"].get("problem"), row)
                    if hits:
                        for h in hits:
                            log[f"decontam:{h}"] += 1
                        continue
                    items = build_items(pool, src, rec, row, rng, long_only=(kind == "long"), log=log)
                    if items:
                        scans.add(source, ref, decon_text(rec["messages"]))
                    pending.extend(items)
                    if len(pending) >= 512:
                        write_items(pending, tok, pool, files, log)
                        pending = []
            write_items(pending, tok, pool, files, log)
            print(f"[{pool.name}] {source}: unit {uname}: {len(main)}+{len(long)} records, "
                  f"items main {log['items:main']} long {log['items:long']} / {target} ({time.time() - t0:.0f}s)",
                  flush=True)
        scans.flush(source)
        stats["sources"][source] = dict(log)
        print(f"[{pool.name}] {source}: {json.dumps(dict(log))}", flush=True)
    for f in files.values():
        f.close()
    for k in ("main", "long"):
        name = f"{pool.name}.jsonl" if k == "main" else f"{pool.name}.long.jsonl"
        (cand / f"{name}.tmp").replace(cand / name)
    stats["seconds"] = round(time.time() - t0, 1)
    (cand / f"{pool.name}.gen.json").write_text(json.dumps(stats, indent=1))
    print(json.dumps(stats)[:4000], flush=True)


def count_prompt_tokens(tok, items: list[dict]) -> list[int]:
    texts = [Q.generation_prompt(it["messages"], it["tools"], reasoning=COUNT_REASONING) for it in items]
    return [len(x) for x in encode_texts(tok, texts)]


def route(pool: Pool, it: dict) -> str | None:
    """``"main"``, ``"long"`` or None (dropped) from the prompt length."""
    n = it["prompt_tokens"]
    if it["pool"] == "long":
        return "long" if LONG_MIN <= n <= LONG_MAX else None
    if pool.min_tokens <= n <= pool.max_tokens:
        return "main"
    if pool.name != "long" and LONG_MIN <= n <= LONG_MAX and pool.kind == "single":
        return "long"
    return None


def write_items(items, tok, pool: Pool, files, log):
    if not items:
        return
    for it, n in zip(items, count_prompt_tokens(tok, items)):
        it["prompt_tokens"] = n
        dest = route(pool, it)
        if dest is None:
            log["skip:length"] += 1
            continue
        if dest == "long" and it["pool"] != "long":
            it["meta"]["origin_pool"] = it["pool"]
            it["pool"], it["domain"] = "long", "long"
        log[f"items:{dest}"] += 1
        files[dest].write(json.dumps(it, ensure_ascii=False) + "\n")


# ---------------------------------------------------------------- finalize
def plan_quotas(pool: Pool, supply: dict) -> dict:
    """Per-source counts: the weighted share capped by supply; the shortfall goes to fill sources
    (in order of remaining supply), never above the pool cap."""
    def w(s):
        return pool.weights.get(s, pool.weights.get("*", 0))

    other = [s for s in supply if s not in pool.weights]
    star = pool.weights.get("*", 0)
    want = {}
    for s in supply:
        if s in pool.weights:
            want[s] = int(pool.cap * w(s))
        else:
            sup_other = sum(supply[o] for o in other) or 1
            want[s] = int(pool.cap * star * supply[s] / sup_other)
    got = {s: min(want[s], supply[s]) for s in supply}
    short = pool.cap - sum(got.values())
    fills = [s for s in supply if s in pool.fill or ("*" in pool.fill and s not in pool.weights)]
    while short > 0:
        room = {s: supply[s] - got[s] for s in fills if supply[s] > got[s]}
        if not room:
            break
        total = sum(room.values())
        step = 0
        for s, r in room.items():
            add = min(r, max(1, short * r // total))
            add = min(add, short - step)
            got[s] += add
            step += add
            if step >= short:
                break
        short -= step
        if step == 0:
            break
    return got


def finalize(args):
    import decontam as D

    root, out = Path(args.root), Path(args.out)
    cand = out / "cand"
    evals = D.EvalSet(root / "decontam" / "eval_ngrams.npz")
    scans, docs, refs = load_scans(sorted(p for p in cand.glob("*.scan") if p.is_dir()))
    bad = contaminated_refs(scans, docs, refs, evals)
    print(f"13-gram: {len(bad)} contaminated prompts of {sum(docs.values())} scanned", flush=True)
    del scans
    rng = random.Random(args.seed)
    seen_group, seen_ph, seen_id, owner = set(), set(), set(), {}
    todo = [p for p in PRIORITY if p in (args.pools.split(",") if args.pools else PRIORITY)]
    # Pools finalized earlier (not in this run): their prompts stay theirs.
    for name in PRIORITY:
        f = out / f"{name}.jsonl"
        if name in todo or not f.exists():
            continue
        for line in open(f):
            it = json.loads(line)
            m = it["meta"]
            seen_group.add(f"{it['source']}|{m['group']}")
            seen_ph.add(m["ph"])
            seen_id.add(it["id"])
            owner[m["ref"]] = name
        print(f"dedup against existing {f}: {len(seen_id)} ids so far", flush=True)
    old = out / "manifest.json"
    manifest = json.loads(old.read_text()) if old.exists() else {"pools": {}}
    manifest.update({"updated": time.strftime("%Y-%m-%d %H:%M:%S"), "modes": MODES,
                     "count_reasoning": COUNT_REASONING})
    manifest.setdefault("decontam_13gram_runs", []).append({"pools": todo, "contaminated_prompts": len(bad),
                                                           "scanned": sum(docs.values())})
    smoke_pool: list[dict] = []
    gen_stats = {p.stem.removesuffix(".gen"): json.loads(p.read_text()) for p in cand.glob("*.gen.json")}
    for name in todo:
        pool = scaled(POOLS[name], args.scale)
        paths = [cand / f"{name}.jsonl"] if name != "long" else \
            [cand / "long.jsonl"] + sorted(p for p in cand.glob("*.long.jsonl"))
        paths = [p for p in paths if p.exists()]
        log = collections.Counter()
        removed_tasks = collections.Counter()
        eligible = collections.defaultdict(list)  # source -> [(path index, offset)]
        keys = {}  # (path index, offset) -> (group key, ph, ref, id)
        local_group, local_ph, local_id, local_owner = set(), set(), set(), set()
        for pi, path in enumerate(paths):
            with open(path, "rb") as f:
                while True:
                    off = f.tell()
                    line = f.readline()
                    if not line:
                        break
                    it = json.loads(line)
                    m = it["meta"]
                    if m["ref"] in bad:
                        log["decontam:13gram"] += 1
                        for t in bad[m["ref"]]:
                            removed_tasks[t] += 1
                        continue
                    if it["id"] in seen_id or it["id"] in local_id:
                        log["dup:id"] += 1
                        continue
                    if m["ref"] in owner:
                        log["dup:cross_pool_record"] += 1
                        continue
                    g = f"{it['source']}|{m['group']}"
                    if m["ref"] not in local_owner:
                        if g in seen_group or m["ph"] in seen_ph or g in local_group or m["ph"] in local_ph:
                            log["dup:prompt"] += 1
                            continue
                        local_group.add(g)
                        local_ph.add(m["ph"])
                        local_owner.add(m["ref"])
                    local_id.add(it["id"])
                    eligible[it["source"]].append((pi, off))
                    keys[(pi, off)] = (g, m["ph"], m["ref"], it["id"])
        supply = {s: len(v) for s, v in eligible.items()}
        quotas = plan_quotas(pool, supply)
        picked = []
        for s, v in eligible.items():
            picked += rng.sample(v, quotas.get(s, 0))
        picked.sort()
        for key in picked:
            g, ph, ref, iid = keys[key]
            seen_group.add(g)
            seen_ph.add(ph)
            seen_id.add(iid)
            owner[ref] = name
        del keys
        lengths, by_source, by_next, verif, review, multi, with_tools = [], collections.Counter(), \
            collections.Counter(), collections.Counter(), 0, 0, 0
        origin = collections.Counter()
        examples = []
        handles = [open(p, "rb") for p in paths]
        tmp = out / f".{name}.jsonl.tmp"
        with open(tmp, "w") as fo:
            for pi, off in picked:
                handles[pi].seek(off)
                it = json.loads(handles[pi].readline())
                m = it["meta"]
                fo.write(json.dumps(it, ensure_ascii=False) + "\n")
                lengths.append(it["prompt_tokens"])
                by_source[it["source"]] += 1
                verif[m.get("verifiable") or "none"] += 1
                review += bool(m.get("license_review"))
                multi += m.get("turns", 1) > 1
                with_tools += bool(it["tools"])
                if "next" in m:
                    by_next[m["next"]] += 1
                if "origin_pool" in m:
                    origin[m["origin_pool"]] += 1
                if len(examples) < 5 and rng.random() < 0.01:
                    examples.append(it["id"])
                if name != "long" and it["prompt_tokens"] < SMOKE_MAX_TOKENS:
                    smoke_pool.append(it)
                    if len(smoke_pool) > 50_000:
                        smoke_pool = rng.sample(smoke_pool, 25_000)
        for h in handles:
            h.close()
        tmp.replace(out / f"{name}.jsonl")
        st = {"pool": name, "count": len(picked), "cap": pool.cap, "by_source": dict(by_source),
              "supply_after_filters": supply, "prompt_tokens": percentiles(lengths),
              "verifiable": dict(verif), "license_review": review, "multi_turn": multi, "with_tools": with_tools,
              "next": dict(by_next), "origin_pool": dict(origin), "removed": dict(log),
              "decontam_13gram_by_task": dict(removed_tasks), "example_ids": examples,
              "gen": {k: v for k, v in gen_stats.items() if k == name}}
        if name == "long":
            st["length_hist"] = dict(collections.Counter(f"{(n // 8192) * 8}k" for n in lengths))
        _write_json_atomic(out / f"{name}.stats.json", st)
        manifest["pools"][name] = {k: st[k] for k in ("count", "cap", "by_source", "prompt_tokens", "verifiable",
                                                      "license_review", "next", "removed",
                                                      "decontam_13gram_by_task")}
        _write_json_atomic(out / "manifest.json", manifest)
        print(f"{name}: {len(picked)} prompts {json.dumps(st['prompt_tokens'])}", flush=True)
    if args.smoke:
        smoke = pick_smoke(smoke_pool, rng)
        with open(out / ".smoke.jsonl.tmp", "w") as fo:
            for it in smoke:
                it = dict(it, meta=dict(it["meta"], origin_pool=it["pool"]), pool="smoke")
                fo.write(json.dumps(it, ensure_ascii=False) + "\n")
        (out / ".smoke.jsonl.tmp").replace(out / "smoke.jsonl")
        sst = {"pool": "smoke", "count": len(smoke), "by_origin": dict(collections.Counter(i["pool"] for i in smoke)),
               "prompt_tokens": percentiles([i["prompt_tokens"] for i in smoke])}
        (out / "smoke.stats.json").write_text(json.dumps(sst, indent=1))
        manifest["pools"]["smoke"] = sst
    gen_decon = collections.Counter()
    for g in gen_stats.values():
        for s in g["sources"].values():
            for k, v in s.items():
                if k.startswith("decontam:"):
                    gen_decon[k] += v
    manifest["decontam_rules_gen"] = dict(gen_decon)
    manifest["license_review_sources"] = sorted(s.name for s in S.SOURCES if s.review)
    _write_json_atomic(out / "manifest.json", manifest)
    print(json.dumps(manifest)[:3000], flush=True)


def _write_json_atomic(path: Path, obj):
    tmp = path.with_name(f".{path.name}.tmp")
    tmp.write_text(json.dumps(obj, indent=1))
    tmp.replace(path)


def scaled(pool: Pool, scale: float) -> Pool:
    """The pool with its caps scaled (quick runs, e.g. the smoke pool before the full build)."""
    if scale == 1:
        return pool
    return replace(pool, cap=max(1, int(pool.cap * scale)), long_records=int(pool.long_records * scale))


def pick_smoke(items: list[dict], rng: random.Random) -> list[dict]:
    """``SMOKE_SIZE`` prompts, as even as possible across the origin pools."""
    by = collections.defaultdict(list)
    for it in items:
        by[it["pool"]].append(it)
    for v in by.values():
        rng.shuffle(v)
    out, k = [], 0
    while len(out) < SMOKE_SIZE and any(by.values()):
        for p in sorted(by):
            if by[p] and len(out) < SMOKE_SIZE:
                out.append(by[p].pop())
        k += 1
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["gen", "finalize"])
    ap.add_argument("--root", required=True, help="sft-prep root (norm/, raw/, units.json, decontam/, tokenizer/)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--pool", choices=sorted(POOLS))
    ap.add_argument("--seed", type=int, default=1234)
    ap.add_argument("--scale", type=float, default=1.0, help="scale every pool cap (quick runs)")
    ap.add_argument("--pools", default="", help="finalize: only these pools (comma list); pools already "
                    "written in --out keep their prompts (dedup against them)")
    ap.add_argument("--smoke", action="store_true", help="finalize: also write the smoke pool")
    args = ap.parse_args()
    if args.cmd == "gen":
        if not args.pool:
            ap.error("gen needs --pool")
        gen(args)
    else:
        finalize(args)


if __name__ == "__main__":
    main()
