"""SFT data pipeline (docs/posttraining_research/opus_sft_recipe.md §6): raw rows -> packed shards.

    R=$OHARA_AR/sft-prep
    python prep.py units  --root R                          # work units from the raw files (frozen)
    python prep.py norm   --root R --task I/N --workers 8   # adapt + filter + measure (per unit)
    python prep.py select --root R                          # dedup, selection, effort, quotas -> plans
    python prep.py render --root R --task I/N --workers 8   # encode planned records + 13-gram scan
    python prep.py pack   --root R [--sources a,b]          # decontam drop + best-fit packing -> shards
    python prep.py manifest --root R [--exclude-license-review]   # s1.json, s2.json, report.{json,md}

Layout under ``R``: ``raw/<source>/...`` (download.py), ``units.json``, ``norm/<source>/<unit>.parquet``
(+ ``.stats.json``, written last), ``plan/<unit>.json``, ``render/<unit>.*``, ``decontam/``,
``s1/<source>/part-000/<index>.{bin,mask,json}``, ``s2/...``. Every step is resumable: a unit whose
output marker exists is skipped. ``--task I/N`` shards units over Slurm array tasks.

Shards (contract with ``ohara.pretrain.data``): R rows of exactly L tokens + one trailing EOS (mask 0);
rows are best-fit packed whole conversations (each ends with EOS), padded with EOS (mask 0); the
sidecar ``.json`` is written last.
"""

from __future__ import annotations

import argparse
import bisect
import collections
import gzip
import json
import os
import re
import sys
import time
import traceback
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "data"))
sys.path.insert(0, str(HERE.parents[1]))
import adapters as A  # noqa: E402
import filters as F  # noqa: E402
import sft_sources as S  # noqa: E402

EOS = 151643
UNIT_BYTES = 768 * 1024 * 1024    # JSONL byte range per unit
UNIT_ROWGROUPS_BYTES = 768 * 1024 * 1024


# ---------------------------------------------------------------- io helpers
def write_json(path: Path, obj, indent=None):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp{os.getpid()}")
    tmp.write_text(json.dumps(obj, indent=indent, default=str))
    tmp.replace(path)


def split_task(items, task):
    index, count = (int(x) for x in task.split("/"))
    return [x for i, x in enumerate(items) if i % count == index]


# ---------------------------------------------------------------- units
def file_tag(src: S.Source, path: str) -> str:
    if src.name == "math_v2":
        return os.path.basename(path).split("_")[0].split(".")[0]  # low / medium / high
    return os.path.basename(os.path.dirname(path)) or os.path.basename(path)


def make_units(args):
    root = Path(args.root)
    out = root / "units.json"
    units = json.loads(out.read_text()) if out.exists() and not args.refresh else []
    have = {u["name"] for u in units}
    for src in S.SOURCES:
        flist = root / "raw" / src.name / "files.json"
        if not src.files or not flist.exists():
            continue
        for e in json.loads(flist.read_text()):
            path = root / "raw" / src.name / e["path"]
            if not Path(str(path) + ".done").exists():
                continue
            base = f"{src.name}/" + re.sub(r"[^A-Za-z0-9]+", "_", e["path"]).strip("_")
            size = path.stat().st_size
            pieces = []
            if path.suffix == ".parquet":
                import pyarrow.parquet as pq

                md = pq.ParquetFile(path).metadata
                start, acc = 0, 0
                for g in range(md.num_row_groups):
                    acc += md.row_group(g).total_byte_size
                    if acc >= UNIT_ROWGROUPS_BYTES or g == md.num_row_groups - 1:
                        pieces.append({"rg": [start, g + 1]})
                        start, acc = g + 1, 0
            elif path.name.endswith(".gz"):
                pieces.append({})
            else:
                for lo in range(0, size, UNIT_BYTES):
                    pieces.append({"bytes": [lo, min(size, lo + UNIT_BYTES)]})
            for i, p in enumerate(pieces):
                name = f"{base}-{i:03d}"
                if name in have:
                    continue
                units.append({"name": name, "source": src.name, "path": str(path.relative_to(root)),
                              "tag": file_tag(src, e["path"]), **p})
                have.add(name)
    write_json(out, units, indent=0)
    counts = collections.Counter(u["source"] for u in units)
    print(json.dumps(counts, indent=1))


def iter_rows(root: Path, unit: dict):
    path = root / unit["path"]
    if path.suffix == ".parquet":
        import pyarrow.parquet as pq

        pf = pq.ParquetFile(path)
        lo, hi = unit["rg"]
        # Stream 64 rows at a time: a whole row group of agent trajectories decoded at once is several
        # GB per worker (S13 in docs/pretrain/INCIDENTS.md).
        for b in pf.iter_batches(batch_size=64, row_groups=list(range(lo, hi))):
            yield from b.to_pylist()
    elif path.name.endswith(".gz"):
        with gzip.open(path, "rt") as f:
            for line in f:
                if line.strip():
                    yield json.loads(line)
    else:
        lo, hi = unit["bytes"]
        with open(path, "rb") as f:
            if lo > 0:
                f.seek(lo - 1)
                if f.read(1) != b"\n":
                    f.readline()  # the line that started before lo belongs to the previous unit
            while f.tell() < hi:
                line = f.readline()
                if not line:
                    break
                if line.strip():
                    try:
                        yield json.loads(line)
                    except ValueError:
                        yield {"__bad__": True}


def unit_records(root: Path, unit: dict, stats: collections.Counter):
    """(row index, sub index, record) of a unit; adapter rejections counted in ``stats``."""
    src = S.BY_NAME[unit["source"]]
    adapter = A.ADAPTERS[src.adapter]
    ctx = {"file_tag": unit["tag"], "harness": unit["path"].split("/data/")[-1].split("/")[0]
           if src.name == "oswe" else None}
    for r, row in enumerate(iter_rows(root, unit)):
        stats["raw_rows"] += 1
        if row.get("__bad__"):
            stats["drop:bad_json"] += 1
            continue
        try:
            for k, rec in enumerate(adapter(src, row, ctx)):
                yield r, k, rec
        except A.Reject as e:
            stats[f"drop:{e}"] += 1
        except (KeyError, TypeError, ValueError, AttributeError, RecursionError) as e:
            stats[f"drop:adapter_error:{type(e).__name__}"] += 1


# ---------------------------------------------------------------- tokenizers
_TOK = {}


def fast_tokenizer(root: Path):
    if "fast" not in _TOK:
        from tokenizers import Tokenizer

        _TOK["fast"] = Tokenizer.from_file(str(root / "tokenizer" / "tokenizer.json"))
    return _TOK["fast"]


def hf_tokenizer(root: Path):
    if "hf" not in _TOK:
        from transformers import AutoTokenizer

        _TOK["hf"] = AutoTokenizer.from_pretrained(str(root / "tokenizer"))
    return _TOK["hf"]


def count_tokens(tok, texts: list[str]) -> list[int]:
    if not texts:
        return []
    return [len(e.ids) for e in tok.encode_batch(texts, add_special_tokens=False)]


# ---------------------------------------------------------------- measure + filter one record
def measure(rec: dict, tok, domain: str) -> tuple[str | None, dict]:
    """Removal reason (or None) and the record's measurements."""
    from ohara import qwen3_chat as Q

    msgs, tools = rec["messages"], rec["tools"]
    reason = F.structural(msgs, tools) or F.control_tokens(msgs, tools)
    if reason:
        return reason, {}
    last_q = Q.last_query_index(msgs)
    loop = [m for m in msgs[last_q + 1:] if m["role"] == "assistant"]
    thinks = [m.get("reasoning_content") or "" for m in loop]
    final = msgs[-1]
    texts = thinks + [final.get("content") or ""]
    counts = count_tokens(tok, texts)
    think_counts, answer = counts[:-1], counts[-1]
    think_total, think_max = sum(think_counts), max(think_counts or [0])
    agentic = bool(rec.get("agentic"))
    m = {"think": think_total, "think_max": think_max, "answer": answer, "steps": len(loop)}
    if rec["mode"] == "think":
        if think_total == 0:
            return "empty_think", m
        if not agentic and not (final.get("reasoning_content") or "").strip():
            return "empty_think", m
        cap = F.THINK_CAP.get(rec["effort_raw"], F.THINK_CAP["high"])
        if agentic:
            if think_max > F.THINK_CAP["agent"]:
                return "think_cap", m
        elif think_total > cap:
            return "think_cap", m
        joined = "\n".join(thinks)
        q = F.think_quality(joined, think_total)
        if q:
            return q, m
    if F.truncated(domain, final, rec["meta"]):
        return "teacher_truncated", m
    if not agentic and answer > F.ANSWER_CAP.get(domain, 1 << 30):
        return "answer_cap", m
    effort = Q.effort_label(think_max if agentic else think_total) if rec["mode"] == "think" else "off"
    text = Q.render(msgs, tools, reasoning=effort)
    n = count_tokens(tok, [text])[0] + 1
    m.update(n=n, effort=effort)
    if n > S.S2_LEN:
        return "too_long_128k", m
    return None, m


def _str_keys(obj):
    """JSON-ready copy with string keys (Dolci arguments can mix int and str keys; sort_keys fails)."""
    if isinstance(obj, dict):
        return {str(k): _str_keys(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_str_keys(v) for v in obj]
    return obj


def _response_hash(rec) -> str:
    parts = []
    for m in rec["messages"]:
        if m["role"] == "assistant":
            parts.append((m.get("reasoning_content") or "") + "\x00" + (m.get("content") or "") + "\x00" +
                         json.dumps(_str_keys(m.get("tool_calls") or []), sort_keys=True, ensure_ascii=False))
    return A.h64("\x01".join(parts))


def norm_unit(task) -> dict:
    root, unit = Path(task["root"]), task["unit"]
    out = root / "norm" / f"{unit['name']}.parquet"
    stats_path = out.with_suffix(".stats.json")
    if stats_path.exists():
        return json.loads(stats_path.read_text())
    import pyarrow as pa
    import pyarrow.parquet as pq

    tok = fast_tokenizer(root)
    stats = collections.Counter()
    rows = []
    t0 = time.time()
    too_long = []
    for r, k, rec in unit_records(root, unit, stats):
        src = S.BY_NAME[rec["source"]]
        stats[f"{rec['source']}:candidates"] += 1
        try:
            reason, m = measure(rec, tok, src.domain)
        except Exception as e:  # noqa: BLE001
            reason, m = f"measure_error:{type(e).__name__}", {}
        if reason:
            stats[f"{rec['source']}:drop:{reason}"] += 1
            if reason == "too_long_128k":
                too_long.append(rec["id"])
            continue
        problem = rec["meta"].get("problem")
        rows.append({
            "source": rec["source"], "row": r, "sub": k, "id": rec["id"], "group": rec["group"],
            "ph": A.h64(A.norm_text(problem or rec["prompt"])), "bands": F.minhash_bands(rec["prompt"][:20000]),
            "rh": _response_hash(rec), "mode": rec["mode"], "variant": rec["variant"],
            "effort_raw": str(rec["effort_raw"]), "effort": m["effort"], "think": m["think"],
            "think_max": m["think_max"], "answer": m["answer"], "steps": m["steps"], "n": m["n"],
            "pass_rate": rec["pass_rate"], "difficulty": rec["difficulty"], "agentic": bool(rec.get("agentic")),
            "teacher": str(rec["teacher"] or "")[:80], "harness": str(rec["meta"].get("harness") or ""),
            "repo": str(rec["meta"].get("repo") or ""), "tir": bool(rec["meta"].get("tir")),
        })
        stats[f"{rec['source']}:kept"] += 1
        stats[f"{rec['source']}:kept_tokens"] += m["n"]
    out.parent.mkdir(parents=True, exist_ok=True)
    if rows:
        table = pa.Table.from_pylist(rows)
    else:
        table = pa.table({"source": pa.array([], pa.string())})
    tmp = out.with_name(f".{out.name}.tmp")
    pq.write_table(table, tmp, compression="zstd")
    tmp.replace(out)
    if too_long:
        write_json(out.with_suffix(".too_long.json"), too_long)
    result = {"unit": unit["name"], "seconds": round(time.time() - t0, 1), **stats}
    write_json(stats_path, result)
    return result


def _task_name(task) -> str:
    unit = task.get("unit")
    return unit.get("name") if isinstance(unit, dict) else str(unit)


def run_pool(fn, tasks, workers, label):
    if workers <= 1:
        for t in tasks:
            try:
                print(json.dumps(fn(t))[:2000], flush=True)
            except Exception:  # noqa: BLE001
                print(f"{label} FAILED {_task_name(t)}\n{traceback.format_exc()}", flush=True)
        return
    with ProcessPoolExecutor(workers) as pool:
        futs = {pool.submit(fn, t): t for t in tasks}
        for f, t in futs.items():
            try:
                print(json.dumps(f.result())[:2000], flush=True)
            except Exception:  # noqa: BLE001
                print(f"{label} FAILED {_task_name(t)}\n{traceback.format_exc()}", flush=True)


def norm(args):
    root = Path(args.root)
    units = json.loads((root / "units.json").read_text())
    if args.sources:
        units = [u for u in units if u["source"] in args.sources.split(",")]
    units = [u for u in units if not (root / "norm" / f"{u['name']}.stats.json").exists()]
    # Big units first so the array tasks finish together.
    units = split_task(units, args.task)
    print(f"norm: {len(units)} units", flush=True)
    run_pool(norm_unit, [{"root": str(root), "unit": u} for u in units], args.workers, "norm")


# ---------------------------------------------------------------- select
COLS = ["source", "row", "sub", "id", "group", "ph", "rh", "mode", "variant", "effort_raw", "effort",
        "think", "answer", "n", "pass_rate", "difficulty", "agentic"]
ANSWER_MEDIAN_X = {"math": 2.0, "general": 3.0}
FILL = {"math": "math_v2", "code": "cp_python", "agentic": "oswe", "general": "ifchat_v3"}
MAX_PASSES = 4.0


def band_values(bands_col) -> tuple[np.ndarray, np.ndarray]:
    """A pyarrow ``list<string>`` column of 16-hex-digit MinHash band keys -> (uint64 keys, the row
    of each key). Keeps millions of rows x 8 bands as flat arrays instead of Python strings."""
    col = bands_col.combine_chunks() if hasattr(bands_col, "combine_chunks") else bands_col
    offsets = col.offsets.to_numpy()
    flat = col.values.to_numpy(zero_copy_only=False)
    if flat.size == 0:
        return np.zeros(0, np.uint64), np.zeros(0, np.int64)
    if any(len(x) != 16 for x in flat[:64]):
        raise ValueError("band keys must be 16 hex digits")
    vals = np.frombuffer(bytes.fromhex("".join(flat)), dtype=">u8").astype(np.uint64)
    rows = np.repeat(np.arange(len(offsets) - 1, dtype=np.int64), np.diff(offsets))
    return vals, rows


def hex64(values) -> np.ndarray:
    """16-hex-digit hash strings (pyarrow / numpy / list) -> uint64."""
    flat = values.to_numpy(zero_copy_only=False) if hasattr(values, "to_numpy") else np.asarray(values, object)
    if flat.size == 0:
        return np.zeros(0, np.uint64)
    return np.frombuffer(bytes.fromhex("".join(flat)), dtype=">u8").astype(np.uint64)


def mem(tag: str):
    """RSS trace for select (``SFT_TRACE_MEM=1``)."""
    if os.environ.get("SFT_TRACE_MEM"):
        rss = next((line.split()[1] for line in open("/proc/self/status") if line.startswith("VmRSS")), "?")
        print(f"[mem] {tag}: {int(rss) / 1e6:.2f} GB", flush=True)


def load_norm(root: Path, sources: set[str] | None = None):
    """Every norm row as a DataFrame (``pos``: its position at load; ``ph`` / ``rh`` as uint64) and
    the MinHash bands as flat arrays ``(band keys uint64, pos int32)``. Per-unit tables are joined in
    Arrow and converted once (no pandas concat copy)."""
    import pandas as pd
    import pyarrow as pa
    import pyarrow.parquet as pq

    units = json.loads((root / "units.json").read_text())
    unit_names = [u["name"] for u in units]  # one categorical over every unit: concat keeps the dtype
    unit_code = {name: i for i, name in enumerate(unit_names)}
    tables, band_keys, band_pos, base = [], [], [], 0
    for u in units:
        p = root / "norm" / f"{u['name']}.parquet"
        if not p.with_suffix(".stats.json").exists():
            continue
        t = pq.read_table(p)
        if t.num_rows == 0:
            continue
        if sources:
            import pyarrow.compute as pc

            t = t.filter(pc.is_in(t.column("source"), value_set=pa_array(sorted(sources))))
            if t.num_rows == 0:
                continue
        n = t.num_rows
        if "bands" in t.column_names:
            keys, rows = band_values(t.column("bands"))
            band_keys.append(keys)
            band_pos.append((rows + base).astype(np.int32))
        cols = {c: t.column(c) for c in COLS if c in t.column_names and c not in ("ph", "rh")}
        for c in ("ph", "rh"):
            cols[c] = pa.array(hex64(t.column(c).combine_chunks()), pa.uint64())
        cols["unit_code"] = pa.array(np.full(n, unit_code[u["name"]], np.int32))
        cols["pos"] = pa.array(np.arange(base, base + n, dtype=np.int32))
        tables.append(pa.table(cols))
        base += n
        del t
    mem("norm tables read")
    if not tables:
        return pd.DataFrame(columns=COLS + ["unit", "pos"]), (np.zeros(0, np.uint64), np.zeros(0, np.int32))
    table = pa.concat_tables(tables, promote_options="default")
    del tables
    df = table.to_pandas()
    del table
    for col, dtype in NARROW.items():
        if col in df:
            df[col] = df[col].astype(dtype)
    df["unit"] = pd.Categorical.from_codes(df.pop("unit_code").to_numpy(), unit_names)
    mem("dataframe built")
    keys = np.concatenate(band_keys) if band_keys else np.zeros(0, np.uint64)
    del band_keys
    pos = np.concatenate(band_pos) if band_pos else np.zeros(0, np.int32)
    del band_pos
    mem("bands concatenated")
    return df, (keys, pos)


# Narrow dtypes of the norm columns (12M+ rows in select must fit a 16 GB side job).
NARROW = {"row": "int32", "sub": "int16", "think": "int32", "answer": "int32", "n": "int32",
          "pass_rate": "float32", "difficulty": "float32"}


def pa_array(values):
    import pyarrow as pa

    return pa.array(values)


def cross_source_dups(df, bands) -> np.ndarray:
    """``pos`` of rows whose prompt shares a MinHash band with a row of an earlier-priority source,
    unless both sources are in the same non-empty ``share`` group (designed overlaps). ``share`` is
    a property of the source, hence of its priority.

    Memory-lean for ~10^8 bands (S16): each band key keeps its top 58 bits and carries the row's
    priority in the low 6; one in-place sort gives each band's lowest priority (its owner), and
    every band looks its owner up with ``searchsorted``. No positional sort."""
    keys, pos = bands
    if not len(df) or not keys.size:
        return np.zeros(0, np.int64)
    prios = df["prio"].to_numpy()
    if prios.max() >= 64:
        raise ValueError("more than 64 source priorities")
    size = int(max(df["pos"].max(), pos.max())) + 1
    prio = np.full(size, -1, np.int8)
    prio[df["pos"].to_numpy()] = prios
    codes = {"": -1}
    share_of = np.full(64, -1, np.int16)    # priority -> share group code (-1: none)
    for pr, sh in zip(prios, df["share"]):
        share_of[pr] = codes.setdefault(sh, len(codes))
    p = prio[pos]
    alive = p >= 0
    if not alive.all():
        keys, pos, p = keys[alive], pos[alive], p[alive]
    del alive
    # comp = 58-bit band key | 6-bit priority, built in place in ``keys`` (the caller's copy is consumed)
    comp = keys if keys.flags.writeable and keys.base is None else keys.copy()
    comp &= ~np.uint64(63)
    comp |= p.astype(np.uint64)
    unsorted = comp.copy()
    comp.sort()
    sorted_group = comp >> np.uint64(6)
    first = np.empty(comp.size, bool)
    first[0] = True
    np.not_equal(sorted_group[1:], sorted_group[:-1], out=first[1:])
    owner_group = sorted_group[first]
    del sorted_group
    owner_prio = (comp[first] & np.uint64(63)).astype(np.int8)
    del comp, first
    unsorted >>= np.uint64(6)               # every band's own 58-bit group
    owner = owner_prio[np.searchsorted(owner_group, unsorted)]
    del owner_group, owner_prio, unsorted
    mine = share_of[p]
    bad = (owner < p) & ((share_of[owner] != mine) | (mine == -1))
    return np.unique(pos[bad]).astype(np.int64)


def _drop(df, mask, reason, log):
    """Drop the rows of ``mask`` (a boolean Series aligned by index, or an array in ``df`` order) and
    log counts and tokens per source."""
    if hasattr(mask, "reindex"):  # masks built before an earlier drop: align by index
        mask = mask.reindex(df.index, fill_value=False)
    mask = np.asarray(mask, bool)
    dropped = df.loc[mask, ["source", "n"]]
    for src, g in dropped.groupby("source", observed=True):
        log[src][reason] += int(len(g))
        log[src][reason + "_tokens"] += int(g["n"].sum())
    return df[~mask]


def select(args):
    import pandas as pd

    root = Path(args.root)
    df, bands = load_norm(root)
    print(f"select: {len(df)} candidate records, {bands[0].size} prompt bands", flush=True)
    mem("loaded")
    log = collections.defaultdict(collections.Counter)
    for src, g in df.groupby("source"):
        log[src]["after_filters"] = len(g)
        log[src]["after_filters_tokens"] = int(g["n"].sum())
    df["prio"] = df["source"].map(S.PRIORITY)
    df["share"] = df["source"].map(lambda s: S.BY_NAME[s].share)

    # 1. exact duplicate responses (same prompt group and response) anywhere: the first in priority /
    #    unit / row order is kept. Only the order is computed (no sorted copy of the frame, S16).
    order = np.lexsort((df["sub"].to_numpy(), df["row"].to_numpy(), df["unit"].cat.codes.to_numpy(),
                        df["prio"].to_numpy()))
    dup = np.empty(len(df), bool)
    dup[order] = df[["ph", "rh", "mode"]].iloc[order].duplicated(keep="first").to_numpy()
    del order
    df = _drop(df, dup, "dup_exact", log)
    del dup
    mem("dup_exact")

    # 2. cross-source near-duplicate prompts (MinHash bands): kept in the earliest source unless
    #    both sources share a group (designed overlaps: Math-v2/v4, SWE pools).
    df = _drop(df, df["pos"].isin(cross_source_dups(df, bands)), "dup_cross_source", log)
    del bands
    mem("dup_cross_source")

    # 3. exact eval-prompt matches (AIME/AMC/IFEval/...: normalized problem hash).
    exact = root / "decontam" / "exact_hashes.json"
    if exact.exists():
        hashes = hex64(json.loads(exact.read_text()))
        df = _drop(df, df["ph"].isin(hashes), "decontam_exact_prompt", log)
    else:
        print("WARNING: no decontam/exact_hashes.json yet: exact prompt decontam skipped", flush=True)

    mem("decontam_exact")
    # 4. difficulty-adaptive effort (§4.6), Math-v2: easy (low-effort pass rate >= 0.9) keeps only
    #    low/off; hard (< 0.3) drops low.
    mv = df["source"] == "math_v2"
    easy = mv & (df["difficulty"].fillna(0.5) >= 0.9) & df["effort_raw"].isin(["medium", "high"])
    hard = mv & (df["difficulty"].fillna(0.5) < 0.3) & (df["effort_raw"] == "low")
    df = _drop(df, easy, "easy_prompt_high_effort", log)
    df = _drop(df, hard, "hard_prompt_low_effort", log)

    # 5. post-think answer length transfer (§4.7): drop think samples whose answer is >= ANSWER_MEDIAN_X
    #    x the source median (math 2x, general 3x). Code is exempt: program length varies legitimately
    #    and the absolute cap (filters.ANSWER_CAP) already applies (S17).
    domain = df["source"].map(lambda s: S.BY_NAME[s].domain)
    factor = domain.map(ANSWER_MEDIAN_X).astype("float64")
    think = (df["mode"] == "think") & ~df["agentic"] & factor.notna()
    med = df[think].groupby("source")["answer"].median()
    lim = df["source"].map(med).astype("float64").fillna(1e9).clip(lower=128) * factor
    df = _drop(df, think & (df["answer"] >= lim), "answer_x_median", log)
    del domain, factor

    mem("answer_rule")
    # 6. shortest-correct selection (§4.2): per prompt group (per effort for Math-v2, per mode),
    #    the k shortest at/above the 25th percentile; hard prompts (pass rate < 0.3) keep >= 2.
    sel = (df["source"].astype("str") + "|" + df["group"].astype("str").fillna("None") + "|"
           + df["mode"].astype("str") + "|" + df["variant"].astype("str").fillna(""))
    is_mv = (df["source"] == "math_v2").to_numpy()
    sel = sel.where(~is_mv, sel + "|" + df["effort_raw"].astype("str"))
    df["sel_key"] = sel
    k_src = {s.name: s.k_per_prompt for s in S.SOURCES}
    k = np.where(df["mode"].to_numpy() == "think", df["source"].map(k_src).fillna(1).to_numpy(), 1).astype(int)
    hard = (df.groupby("sel_key")["pass_rate"].transform("mean") < 0.3).to_numpy()  # NaN-skipping mean
    k = np.where(hard, np.maximum(k, 2), k)
    size = df.groupby("sel_key")["n"].transform("size").to_numpy()
    keep = size <= k                       # groups with at most k samples keep everything (vectorized)
    big = df[~keep]
    k_of = dict(zip(df.index[~keep], k[~keep]))
    for _key, g in big.groupby("sel_key", sort=False):
        idx = F.p25_shortest(g["n"].tolist(), int(k_of[g.index[0]]))
        keep[df.index.get_indexer(g.index[idx])] = True
    df = _drop(df, ~keep, "not_shortest_correct", log)

    mem("shortest_correct")
    # 7. stage routing.
    df["stage"] = np.where(df["n"] <= S.S1_LEN, "s1", "s2")
    long_src = df["source"].map(lambda s: S.BY_NAME[s].domain == "long")
    long_ok = df["agentic"] | long_src
    df = _drop(df, (df["stage"] == "s2") & ~long_ok, "over_32k_non_agentic", log)
    df.loc[long_src, "stage"] = "s2"

    # 8. budget-truncation candidates (§4.4): math/code single-turn think samples with a long enough
    #    trace and pass rate >= 0.5 where known; ~5% of think samples, up to the budget target.
    bt_src = S.BY_NAME["budget_trunc"]
    cand = df[(df["stage"] == "s1") & (df["mode"] == "think") & ~df["agentic"] & (df["think"] >= 768)
              & df["source"].map(lambda s: S.BY_NAME[s].domain in ("math", "code"))
              & (df["pass_rate"].fillna(1.0) >= 0.5)].copy()
    cand["u"] = cand["id"].map(lambda x: F.stable_unit(x, "bt"))
    cand = cand[cand["u"] < 0.10].sort_values("u")
    cuts = [F.budget_cut(int(t), i) or 0 for t, i in zip(cand["think"], cand["id"])]
    cand["bt_n"] = (cand["n"] - cand["think"] + 16 + np.asarray(cuts, dtype=np.int64)).astype(np.int64)
    bt = cand[cand["bt_n"].cumsum() <= bt_src.target * 1.15].copy()
    bt["source"], bt["variant"], bt["n"] = "budget_trunc", "budget", bt["bt_n"].astype(int)
    df = pd.concat([df, bt[df.columns]], ignore_index=True)

    mem("budget")
    # 9. quotas: available tokens vs targets (S1 pool); deficits move to the domain's fill source;
    #    license-review sources also reserve their share in the fill source (for the manifest
    #    built with --exclude-license-review).
    avail = df[df["stage"] == "s1"].groupby("source")["n"].sum().to_dict()
    target = {s.name: s.target for s in S.SOURCES if s.domain != "long"}
    extra = collections.Counter()
    for s in S.SOURCES:
        if s.domain == "long" or s.name in FILL.values() or s.domain not in FILL:
            continue
        deficit = max(0.0, s.target - avail.get(s.name, 0) * MAX_PASSES / 2)
        extra[FILL[s.domain]] += deficit + (s.target if s.review else 0)
    quota = {name: target[name] + extra.get(name, 0) for name in target}
    keep = np.ones(len(df), bool)
    df["u"] = df["group"].astype(str).map(lambda x: F.stable_unit(x, "quota"))
    for src, g in df[df["stage"] == "s1"].groupby("source"):
        if g["n"].sum() <= quota.get(src, 0):
            continue
        g = g.sort_values(["u", "id"])
        over = g["n"].cumsum() > quota[src]
        keep[df.index.get_indexer(g.index[over.values])] = False
    df = _drop(df, ~keep, "over_quota", log)

    mem("quotas")
    # 10. S2 replay: a uniform sample of the S1 selection, repacked at 128k (§3.3).
    s2_long = df[df["stage"] == "s2"]["n"].sum()
    replay_target = max(0.5 * S.S2_SHARE * S.TOTAL_TOKENS, S.S2_SHARE * S.TOTAL_TOKENS - s2_long * 2)
    s1 = df[(df["stage"] == "s1") & ~df["source"].isin([s.name for s in S.SOURCES if s.review])].copy()
    s1["r"] = s1["id"].map(lambda x: F.stable_unit(x, "replay"))
    s1 = s1.sort_values("r")
    rp = s1[s1["n"].cumsum() <= replay_target / 1.0].copy()
    rp["replay_of"], rp["stage"] = rp["source"], "s2"
    rp["source"] = "replay"
    df["replay_of"] = ""
    df = pd.concat([df, rp[df.columns]], ignore_index=True)

    mem("replay")
    # 11. reasoning tags: hindsight label, dropped for 10% of think samples.
    df["tag"] = [F.reasoning_tag(e, m, i) for e, m, i in zip(df["effort"], df["mode"], df["id"])]
    df.loc[df["variant"] == "budget", "tag"] = None  # recomputed at render from the kept budget

    # plans per unit
    plan_dir = root / "plan"
    if plan_dir.exists():
        for p in plan_dir.glob("*.json"):
            p.unlink()
    for unit, g in df.groupby("unit", observed=True):
        recs = g[["row", "sub", "id", "source", "stage", "tag", "variant", "group", "replay_of", "think"]]
        write_json(plan_dir / (unit.replace("/", "__") + ".json"),
                   {"unit": unit, "records": json.loads(recs.to_json(orient="records"))})
    summary = {
        "selected": {f"{st}/{src}": {"records": int(len(g)), "tokens": int(g["n"].sum())}
                     for (st, src), g in df.groupby(["stage", "source"])},
        "quota": quota, "available_s1_before_quota": {k: int(v) for k, v in avail.items()},
        "log": {k: dict(v) for k, v in log.items()},
        "effort_hist": {src: g["tag"].fillna("none").value_counts().to_dict() for src, g in df.groupby("source")},
        "mode_hist": {src: g["mode"].value_counts().to_dict() for src, g in df.groupby("source")},
    }
    write_json(root / "select.json", summary, indent=1)
    print(json.dumps(summary["selected"], indent=1))


# ---------------------------------------------------------------- render
def budget_variant(rec: dict, think_tokens: int, tok) -> dict | None:
    """Cut the final turn's thinking at B tokens and close it with BUDGET_PHRASE (§4.4)."""
    from ohara import qwen3_chat as Q

    B = F.budget_cut(think_tokens, rec["id"])
    if B is None:
        return None
    final = dict(rec["messages"][-1])
    enc = tok.encode(final.get("reasoning_content") or "", add_special_tokens=False)
    if len(enc.ids) <= B:
        return None
    cut = final["reasoning_content"][: enc.offsets[B - 1][1]]
    # Q.BUDGET_PHRASE is "\n\n<sentence>\n</think>\n\n"; the template adds "\n</think>\n\n" itself.
    final["reasoning_content"] = cut.rstrip() + "\n\n" + Q.BUDGET_PHRASE.strip("\n").split("\n")[0]
    out = dict(rec, messages=rec["messages"][:-1] + [final], variant="budget", source="budget_trunc")
    out["budget_tokens"] = B
    return out


def render_unit(task) -> dict:
    from decontam import EvalSet, scan_shard  # scripts/data/decontam.py

    from ohara import qwen3_chat as Q

    root, unit_name = Path(task["root"]), task["unit"]
    plan = json.loads(Path(task["plan"]).read_text())
    out = root / "render" / unit_name.replace("/", "__")
    done = out.with_suffix(".done.json")
    if done.exists():
        return json.loads(done.read_text())
    units = {u["name"]: u for u in json.loads((root / "units.json").read_text())}
    unit = units[unit_name]
    want = collections.defaultdict(list)
    for p in plan["records"]:
        want[(p["row"], p["sub"])].append(p)
    tok = hf_tokenizer(root)
    fast = fast_tokenizer(root)
    exact = set(json.loads((root / "decontam" / "exact_hashes.json").read_text())) \
        if (root / "decontam" / "exact_hashes.json").exists() else set()
    user_set = None
    if (root / "decontam" / "user_ngrams.npz").exists():
        from decontam import text_ngrams
        user_set = EvalSet(root / "decontam" / "user_ngrams.npz")
    ids_all, mask_all, meta = [], [], []
    stats = collections.Counter()
    for r, k, rec in unit_records(root, unit, collections.Counter()):
        for p in want.get((r, k), []):
            rr = dict(rec)
            tag = p["tag"]
            if p["variant"] == "budget":
                rr = budget_variant(rec, int(p["think"]), fast)
                if rr is None:
                    stats["budget_too_short"] += 1
                    continue
                kept = rr["budget_tokens"]
                tag = F.reasoning_tag(Q.effort_label(kept), "think", rr["id"])
            src_name = p["source"]
            # 13-gram user-turn check for competition math (AIME/AMC: problem texts are short).
            flags = []
            if A.h64(A.norm_text(rr["prompt"])) in exact:
                flags.append("exact_prompt")
            if user_set is not None and S.BY_NAME.get(p["replay_of"] or src_name, S.BY_NAME["math_v2"]).domain == "math":
                from decontam import text_ngrams
                grams = text_ngrams([rr["prompt"]], _user_tok(root), _tables(root))
                if grams.size and int(user_set.member(grams).sum()) >= 2:
                    flags.append("user_13gram_math")
            supervise = "all" if (rr["mode"] == "off" and not rr.get("agentic")) else "loop"
            try:
                ids, mask = Q.encode(tok, rr["messages"], rr["tools"] or None, reasoning=tag, supervise=supervise,
                                     eos=True, max_tokens=S.S1_LEN if p["stage"] == "s1" else S.S2_LEN)
            except ValueError:
                stats["render_too_long"] += 1
                continue
            if sum(mask) == 0:
                stats["render_no_supervised"] += 1
                continue
            ids_all.append(np.asarray(ids, dtype="<u4"))
            mask_all.append(np.asarray(mask, dtype="u1"))
            meta.append({"id": p["id"], "source": src_name, "stage": p["stage"], "group": p["group"],
                         "n": len(ids), "sup": int(sum(mask)), "tag": tag or "none", "mode": rr["mode"],
                         "flags": flags, "replay_of": p["replay_of"]})
            stats[f"{p['stage']}/{src_name}"] += 1
    out.parent.mkdir(parents=True, exist_ok=True)
    ids = np.concatenate(ids_all) if ids_all else np.zeros(0, "<u4")
    mask = np.concatenate(mask_all) if mask_all else np.zeros(0, "u1")
    ids.tofile(out.with_suffix(".bin"))
    mask.tofile(out.with_suffix(".mask"))
    write_json(out.with_suffix(".meta.json"), meta)
    # 13-gram scan of the rendered conversations (scripts/data/decontam.py policy).
    evals_path = root / "decontam" / "eval_ngrams.npz"
    if evals_path.exists() and ids.size:
        sc = scan_shard(out.with_suffix(".bin"), _tables(root), _evalset(evals_path))
        np.savez(out.with_suffix(".scan.npz"), **sc)
    result = {"unit": unit_name, "conversations": len(meta), "tokens": int(ids.size), **stats}
    write_json(done, result)
    return result


def _tables(root):
    if "tables" not in _TOK:
        from decontam import token_tables
        _TOK["tables"] = token_tables(root / "tokenizer" / "tokenizer.json")
    return _TOK["tables"]


def _evalset(path):
    if "evals" not in _TOK:
        from decontam import EvalSet
        _TOK["evals"] = EvalSet(path)
    return _TOK["evals"]


def _user_tok(root):
    if "user_tok" not in _TOK:
        from tokenizers import Tokenizer
        t = Tokenizer.from_file(str(root / "tokenizer" / "tokenizer.json"))
        t.encode_special_tokens = True
        _TOK["user_tok"] = t
    return _TOK["user_tok"]


def render(args):
    root = Path(args.root)
    plans = sorted((root / "plan").glob("*.json"))
    tasks = []
    for p in plans:
        unit = p.stem.replace("__", "/", 1)
        if args.sources and unit.split("/")[0] not in args.sources.split(","):
            continue
        if not (root / "render" / (p.stem + ".done.json")).exists():
            tasks.append({"root": str(root), "unit": unit, "plan": str(p)})
    tasks = split_task(tasks, args.task)
    print(f"render: {len(tasks)} units", flush=True)
    run_pool(render_unit, tasks, args.workers, "render")


# ---------------------------------------------------------------- pack
class BestFit:
    """Best-fit bin packing over a fixed row length: rows indexed by remaining capacity."""

    def __init__(self, row_len: int):
        self.L = row_len
        self.caps: list[int] = []          # sorted remaining capacities (with repeats)
        self.rows_by_cap: dict[int, list[int]] = collections.defaultdict(list)
        self.rows: list[list[int]] = []
        self.fill: list[int] = []

    def add(self, item: int, length: int):
        if length > self.L:
            raise ValueError("conversation longer than the row")
        i = bisect.bisect_left(self.caps, length)
        if i < len(self.caps):
            cap = self.caps.pop(i)
            row = self.rows_by_cap[cap].pop()
        else:
            row = len(self.rows)
            self.rows.append([])
            self.fill.append(0)
            cap = self.L
        self.rows[row].append(item)
        self.fill[row] += length
        new = cap - length
        if new > 0:
            bisect.insort(self.caps, new)
            self.rows_by_cap[new].append(row)


def pack_rows(lengths: list[int], row_len: int) -> list[list[int]]:
    """Best-fit decreasing: list of rows, each a list of item indices (order within a row: as placed)."""
    bf = BestFit(row_len)
    for i in sorted(range(len(lengths)), key=lambda i: -lengths[i]):
        bf.add(i, lengths[i])
    return bf.rows


def write_shard(directory: Path, index: int, row_len: int, rows_ids: list[np.ndarray],
                rows_mask: list[np.ndarray], extra: dict) -> dict:
    """R rows of exactly ``row_len`` + one trailing EOS (mask 0); ``.bin`` / ``.mask`` then the sidecar."""
    directory.mkdir(parents=True, exist_ok=True)
    stem = directory / f"{index:06d}"
    ids = np.concatenate(rows_ids + [np.array([EOS], "<u4")])
    mask = np.concatenate(rows_mask + [np.zeros(1, "u1")])
    assert ids.size == mask.size == len(rows_ids) * row_len + 1
    for suffix, arr in ((".bin", ids), (".mask", mask)):
        tmp = stem.with_name(f".{stem.name}{suffix}.tmp")
        arr.tofile(tmp)
        tmp.replace(stem.with_suffix(suffix))
    meta = {"tokens": int(ids.size), "sft": True, "row_len": row_len, "rows": len(rows_ids),
            "supervised_tokens": int(mask.sum()), **extra}
    write_json(stem.with_suffix(".json"), meta)
    return meta


def decontam_removed(root: Path, renders: list[Path]) -> tuple[dict, dict]:
    """{render stem: set(conversation index)} removed by the 13-gram policy, and per-task counts."""
    from decontam import EvalSet, decide

    evals_path = root / "decontam" / "eval_ngrams.npz"
    if not evals_path.exists():
        return {}, {}
    scans, docs = {}, collections.Counter()
    for r in renders:
        p = r.with_suffix(".scan.npz")
        if p.exists():
            sc = dict(np.load(p))
            scans[(r.name.split("__")[0], "render", r.name)] = sc
            docs[r.name.split("__")[0]] += int(sc["docs"])
    _, removed = decide(scans, dict(docs), EvalSet(evals_path))
    out, per_task = {}, collections.Counter()
    for (_, _, name), tasks in removed.items():
        out[name] = {int(d): sorted(t) for d, t in tasks.items()}
        for t in tasks.values():
            for x in t:
                per_task[x] += 1
    return out, dict(per_task)


def pack(args):
    root = Path(args.root)
    renders = sorted(p.with_suffix("") for p in (root / "render").glob("*.done.json"))
    renders = [Path(str(p).removesuffix(".done")) for p in renders]
    removed, per_task = decontam_removed(root, renders)
    convs = collections.defaultdict(list)   # (stage, source) -> [(render, offset, n, meta)]
    contaminated_groups = collections.defaultdict(set)
    dlog = collections.defaultdict(collections.Counter)
    for r in renders:
        meta = json.loads(r.with_suffix(".meta.json").read_text())
        rem = removed.get(r.name, {})
        off = 0
        for i, m in enumerate(meta):
            bad = list(m["flags"]) + (["13gram:" + ",".join(rem[i])] if i in rem else [])
            if bad:
                contaminated_groups[m["source"]].add(m["group"])
                for b in bad:
                    dlog[m["source"]][b.split(":")[0] if not b.startswith("13gram") else b] += 1
            m["_bad"] = bool(bad)
            convs[(m["stage"], m["source"])].append((r, off, m["n"], m))
            off += m["n"]
    want = set(args.sources.split(",")) if args.sources else None
    report = {}
    for (stage, source), items in sorted(convs.items()):
        if want and source not in want:
            continue
        row_len = S.S1_LEN if stage == "s1" else S.S2_LEN
        kept = []
        for it in items:
            m = it[3]
            if m["_bad"] or m["group"] in contaminated_groups[m["source"]]:
                dlog[source]["decontam_removed_total"] += 1
                dlog[source]["decontam_removed_tokens"] += m["n"]
                continue
            kept.append(it)
        directory = root / stage / source / "part-000"
        if directory.exists():
            for f in directory.iterdir():
                f.unlink()
        rows = pack_rows([it[2] for it in kept], row_len)
        rng = F.rng_for(f"{stage}/{source}")
        rng.shuffle(rows)
        per_shard = max(1, (1 << 27) // row_len)  # ~134M tokens per shard
        effort, modes = collections.Counter(), collections.Counter()
        mmaps = {}
        shard_rows_i, shard_rows_m, index, totals = [], [], 0, collections.Counter()
        conv_in_shard = 0
        for row in rows:
            ids_parts, mask_parts = [], []
            for j in row:
                r, off, n, m = kept[j]
                if r not in mmaps:
                    mmaps[r] = (np.memmap(r.with_suffix(".bin"), dtype="<u4", mode="r"),
                                np.memmap(r.with_suffix(".mask"), dtype="u1", mode="r"))
                ids_parts.append(np.asarray(mmaps[r][0][off:off + n]))
                mask_parts.append(np.asarray(mmaps[r][1][off:off + n]))
                effort[m["tag"]] += 1
                modes[m["mode"]] += 1
                conv_in_shard += 1
            used = sum(len(x) for x in ids_parts)
            ids_parts.append(np.full(row_len - used, EOS, "<u4"))
            mask_parts.append(np.zeros(row_len - used, "u1"))
            shard_rows_i.append(np.concatenate(ids_parts))
            shard_rows_m.append(np.concatenate(mask_parts))
            totals["pad"] += row_len - used
            if len(shard_rows_i) == per_shard:
                write_shard(directory, index, row_len, shard_rows_i, shard_rows_m, _sidecar(
                    source, conv_in_shard, effort, modes))
                index, shard_rows_i, shard_rows_m, conv_in_shard = index + 1, [], [], 0
                effort, modes = collections.Counter(), collections.Counter()
        if shard_rows_i:
            write_shard(directory, index, row_len, shard_rows_i, shard_rows_m, _sidecar(
                source, conv_in_shard, effort, modes))
        tokens = sum(it[2] for it in kept)
        sup = sum(it[3]["sup"] for it in kept)
        report[f"{stage}/{source}"] = {
            "conversations": len(kept), "tokens": int(tokens), "supervised_tokens": int(sup),
            "rows": len(rows), "row_tokens": len(rows) * row_len, "padding": int(totals["pad"]),
            "effort_hist": dict(collections.Counter(it[3]["tag"] for it in kept)),
            "mode_hist": dict(collections.Counter(it[3]["mode"] for it in kept)),
            "replay_of": dict(collections.Counter(it[3]["replay_of"] for it in kept if it[3]["replay_of"])),
        }
        print(f"{stage}/{source}: {len(kept)} conversations, {tokens / 1e9:.3f}B tokens, {len(rows)} rows, "
              f"padding {totals['pad'] / max(1, len(rows) * row_len):.3f}", flush=True)
    old = json.loads((root / "pack.json").read_text()) if (root / "pack.json").exists() else {}
    old.setdefault("streams", {}).update(report)
    old["decontam"] = {"per_source": {k: dict(v) for k, v in dlog.items()}, "per_task_13gram": per_task}
    write_json(root / "pack.json", old, indent=1)
    (root / "decontam").mkdir(parents=True, exist_ok=True)
    write_json(root / "decontam" / "removals.json", old["decontam"], indent=1)


def _sidecar(source, conversations, effort, modes):
    from ohara import qwen3_chat as Q

    return {"template": Q.TEMPLATE_VERSION, "tokenizer": _FINGERPRINT.get("fp"), "conversations": conversations,
            "effort_hist": dict(effort), "mode_hist": dict(modes), "source": source}


_FINGERPRINT: dict = {}


# ---------------------------------------------------------------- manifest + report
def manifest(args):
    root = Path(args.root)
    packed = json.loads((root / "pack.json").read_text())["streams"]
    review = {s.name for s in S.SOURCES if s.review}
    out = {}
    for stage in ("s1", "s2"):
        streams = {k.split("/", 1)[1]: v for k, v in packed.items() if k.startswith(stage + "/") and v["rows"]}
        if args.exclude_license_review:
            streams = {k: v for k, v in streams.items() if k not in review}
        stage_total = (S.S1_SHARE if stage == "s1" else S.S2_SHARE) * S.TOTAL_TOKENS
        weights = {}
        if stage == "s1":
            tgt = {s.name: s.target for s in S.SOURCES if s.domain != "long"}
            moved = collections.Counter()
            for name in list(tgt):
                src = S.BY_NAME[name]
                have = streams.get(name, {}).get("row_tokens", 0)
                if name not in streams:
                    if src.domain in FILL:
                        moved[FILL[src.domain]] += tgt[name]
                    tgt.pop(name)
                    continue
                cap = have * MAX_PASSES
                if tgt[name] > cap and src.domain in FILL and FILL[src.domain] != name:
                    moved[FILL[src.domain]] += tgt[name] - cap
                    tgt[name] = cap
            for name, extra in moved.items():
                if name in tgt:
                    tgt[name] += extra
            total = sum(tgt.values())
            weights = {k: v / total for k, v in tgt.items()}
        else:
            long_target = S.DOMAIN_SHARE["long"] * S.TOTAL_TOKENS
            longs = {k: v["row_tokens"] for k, v in streams.items() if k != "replay"}
            have = sum(longs.values())
            long_tokens = min(long_target, have * MAX_PASSES / 2) if have else 0
            rest = stage_total - long_tokens
            for k, v in longs.items():
                weights[k] = long_tokens * v / max(have, 1) / stage_total
            if "replay" in streams:
                weights["replay"] = rest / stage_total
            s = sum(weights.values())
            weights = {k: v / s for k, v in weights.items()}
        weights, tiny = drop_tiny_weights(weights)
        if tiny:
            print(f"{stage}: dropped streams below {MIN_WEIGHT:.6f} of the mix (loader limit 1/4096): {tiny}",
                  flush=True)
        man = {"root": str((root / stage).resolve()), "sources": {k: [f"{k}/part-000"] for k in weights},
               "phases": [{"start_tokens": 0, "weights": {k: round(v, 8) for k, v in sorted(weights.items())}}],
               "row_len": S.S1_LEN if stage == "s1" else S.S2_LEN, "stage_tokens": int(stage_total)}
        name = f"{stage}{'-nolicensereview' if args.exclude_license_review else ''}.json"
        write_json(root / name, man, indent=1)
        out[stage] = {k: {"weight": w, "token_passes": w * stage_total,
                          "unique_row_tokens": streams[k]["row_tokens"],
                          "passes": w * stage_total / max(1, streams[k]["row_tokens"])} for k, w in weights.items()}
        print(f"wrote {root / name}")
    write_report(root, packed, out, args.exclude_license_review)


# ohara.pretrain.data.MixtureBatches mixes in blocks of 4096 sequences and rejects weights below 1/4096;
# keep a 2x margin. Smaller streams are dropped from the stage and the rest renormalized.
MIN_WEIGHT = 2 / 4096


def drop_tiny_weights(weights: dict) -> tuple[dict, dict]:
    """(renormalized weights without streams below MIN_WEIGHT, the dropped ones)."""
    weights, dropped = dict(weights), {}
    while weights:
        total = sum(weights.values())
        small = {k: v / total for k, v in weights.items() if v / total < MIN_WEIGHT}
        if not small:
            return {k: v / total for k, v in weights.items()}, dropped
        for k, v in small.items():
            dropped[k] = round(v, 8)
            weights.pop(k)
    return weights, dropped


def write_report(root: Path, packed: dict, weights: dict, excl: bool):
    sel = json.loads((root / "select.json").read_text()) if (root / "select.json").exists() else {}
    norm_stats = collections.defaultdict(collections.Counter)
    for p in (root / "norm").rglob("*.stats.json"):
        st = json.loads(p.read_text())
        src = p.parent.name
        for k, v in st.items():
            if isinstance(v, (int, float)) and k not in ("seconds",):
                norm_stats[src][k] += v
    dec = json.loads((root / "pack.json").read_text()).get("decontam", {})
    domains = collections.Counter()
    for stage, ws in weights.items():
        for k, v in ws.items():
            d = "long" if (stage == "s2" and k != "replay") else ("replay" if k == "replay" else S.BY_NAME[k].domain)
            domains[d] += v["token_passes"]
    rep = {"norm": {k: dict(v) for k, v in norm_stats.items()}, "select": sel.get("log", {}),
           "selected": sel.get("selected", {}), "packed": packed, "weights": weights,
           "decontam": dec, "domain_token_passes": dict(domains),
           "license_review": sorted(s.name for s in S.SOURCES if s.review),
           "sources": {s.name: {"repo": s.repo, "license": s.license, "teacher": s.teacher, "domain": s.domain,
                                "target": s.target, "review": s.review} for s in S.SOURCES}}
    suffix = "-nolicensereview" if excl else ""
    write_json(root / f"report{suffix}.json", rep, indent=1)
    lines = [f"# SFT data report{suffix}", "", f"Generated {time.strftime('%Y-%m-%d %H:%M UTC', time.gmtime())}.", "",
             "## Stages", ""]
    for stage, ws in weights.items():
        tot = sum(v["token_passes"] for v in ws.values())
        lines += [f"### {stage} ({tot / 1e9:.2f}B token-passes)", "",
                  "| source | license | unique tokens (rows) | supervised | conversations | weight | passes | effort | mode |",
                  "|---|---|---|---|---|---|---|---|---|"]
        for k, v in sorted(ws.items(), key=lambda kv: -kv[1]["weight"]):
            p = packed.get(f"{stage}/{k}", {})
            lic = S.BY_NAME[k].license if k in S.BY_NAME else "mixed (replay)"
            lines.append(f"| {k} | {lic} | {v['unique_row_tokens'] / 1e9:.3f}B | {p.get('supervised_tokens', 0) / 1e9:.3f}B "
                         f"| {p.get('conversations', 0)} | {v['weight']:.4f} | {v['passes']:.2f} | "
                         f"{p.get('effort_hist', {})} | {p.get('mode_hist', {})} |")
        lines.append("")
    lines += ["## Domain token-passes (both stages)", "", "| domain | token-passes | share | target share |", "|---|---|---|---|"]
    tot = sum(domains.values()) or 1
    for d, v in sorted(domains.items()):
        lines.append(f"| {d} | {v / 1e9:.2f}B | {v / tot:.3f} | {S.DOMAIN_SHARE.get(d, '-')} |")
    lines += ["", "## Per-source filtering (raw rows -> kept)", ""]
    for src in [s.name for s in S.SOURCES]:
        ns = norm_stats.get(src, {})
        drops = {k: v for k, v in ns.items() if ":drop:" in k or k.startswith("drop:")}
        sl = sel.get("log", {}).get(src, {})
        lines.append(f"- **{src}**: raw rows {ns.get('raw_rows', 0)}; norm kept "
                     f"{sum(v for k, v in ns.items() if k.endswith(':kept'))}; drops {dict(sorted(drops.items()))}; "
                     f"select {dict(sl)}")
    lines += ["", "## Decontamination removals", "", "```", json.dumps(dec, indent=1), "```", "",
              "## Needs license sign-off", ""]
    for s in S.SOURCES:
        if s.review:
            lines.append(f"- `{s.name}` ({s.repo}): card license {s.license}")
    write_json(root / f"report{suffix}.json", rep, indent=1)
    (root / f"report{suffix}.md").write_text("\n".join(lines) + "\n")


# ---------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("command", choices=["units", "norm", "select", "render", "pack", "manifest"])
    ap.add_argument("--root", required=True)
    ap.add_argument("--task", default="0/1")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--sources", default="")
    ap.add_argument("--refresh", action="store_true", help="units: rebuild the list")
    ap.add_argument("--exclude-license-review", action="store_true")
    args = ap.parse_args()
    if args.command in ("pack",):
        from ohara.tokenbin import tokenizer_fingerprint

        _FINGERPRINT["fp"] = tokenizer_fingerprint(hf_tokenizer(Path(args.root)))
    {"units": make_units, "norm": norm, "select": select, "render": render, "pack": pack,
     "manifest": manifest}[args.command](args)


if __name__ == "__main__":
    main()
