"""SFT-2 data (coordinator, Nov 8; INCIDENTS S23/S24): a short continued SFT on filtered re-weighted streams, packed from
the existing v2 render outputs (no re-norm). Run as a CPU job:

    python scripts/sft/sft2_pack.py --root $R [--tokens 1.75e9] [--out sft2]

Streams (share of --tokens):
  replay      40%  the S1 mix (sources at their sft-prep/s1.json weights)
  tools       25%  agentic_v4 / dolci_tool_use / toucan_sft conversations with >= 1 supervised <tool_call>
  chat_if     25%  no-think / low-effort chat + IF: ifchat_v3, smoltalk2, smoltalk2_ml (tags off/low only), dolci_instruct,
                   safety_v2, ml_aya
  nothink_mc  10%  math_v2_nothink, code_nothink, oci_nothink, magpie_coder
Filters on every stream:
  - loops: drop a conversation whose supervised tokens (thinking + answers + tool calls) contain a token 32-gram
    repeated >= LOOP_REPEATS (4) times;
  - prose-only tool replies: in tool-using sources, drop conversations without a supervised <tool_call>;
  - decontamination: prep.py's 13-gram removals (whole prompt groups) and exact-prompt flags, as in pack.
Outputs: <root>/<out>/<stream>/part-000/*.{bin,mask,json} (32k rows), <root>/<out>.json (manifest, stage_tokens),
<root>/<out>-report.json.
"""

from __future__ import annotations

import argparse
import collections
import json
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "data"))
sys.path.insert(0, str(HERE.parents[1]))
import filters as F  # noqa: E402
import prep  # noqa: E402
import sft_sources as S  # noqa: E402

TOOL_CALL = 151657
LOOP_N, LOOP_REPEATS = 32, 4
TOOL_SOURCES = {"agentic_v4", "dolci_tool_use", "toucan_sft", "ultradata_agent", "opencode", "oswe", "swe_v3", "swe_v35",
                "swe_nebius", "swe_smith_kwai", "terminal", "ot_agent", "coderforge", "agentic_v2_search"}
STREAMS = {
    "tools": (0.25, {"agentic_v4": 0.45, "dolci_tool_use": 0.40, "toucan_sft": 0.15}),
    "chat_if": (0.25, {"ifchat_v3": 0.40, "dolci_instruct": 0.25, "smoltalk2": 0.15, "smoltalk2_ml": 0.08,
                       "safety_v2": 0.07, "ml_aya": 0.05}),
    "nothink_mc": (0.10, {"math_v2_nothink": 0.5, "code_nothink": 0.2, "oci_nothink": 0.2, "magpie_coder": 0.1}),
}
REPLAY_SHARE = 0.40
CHAT_TAGS = {"off", "low"}  # IF / chat prompts mostly off or low effort
CHAT_TAG_SOURCES = {"ifchat_v3", "smoltalk2", "smoltalk2_ml"}
_RNG = np.random.default_rng(1234)
_MULT = _RNG.integers(1, 2**63 - 1, size=LOOP_N, dtype=np.uint64) | np.uint64(1)


def looping(tokens: np.ndarray) -> bool:
    """Some token LOOP_N-gram occurs >= LOOP_REPEATS times."""
    if tokens.size < LOOP_N * LOOP_REPEATS:
        return False
    windows = np.lib.stride_tricks.sliding_window_view(tokens.astype(np.uint64), LOOP_N)
    with np.errstate(over="ignore"):
        hashes = (windows * _MULT).sum(axis=1)
    _, counts = np.unique(hashes, return_counts=True)
    return int(counts.max()) >= LOOP_REPEATS


def load_candidates(root: Path, renders: list[Path], wanted: set[str]):
    """Rendered s1 conversations of the wanted sources and the decontaminated prompt groups of every source."""
    removed, _ = prep.decontam_removed(root, renders)
    candidates = collections.defaultdict(list)  # source -> [(render, offset, n, meta)]
    bad_groups = collections.defaultdict(set)
    for r in renders:
        meta = json.loads(r.with_suffix(".meta.json").read_text())
        rem = removed.get(r.name, {})
        off = 0
        for i, m in enumerate(meta):
            if m["flags"] or i in rem:
                bad_groups[m["source"]].add(m["group"])
            if m["stage"] == "s1" and m["source"] in wanted:
                candidates[m["source"]].append((r, off, m["n"], {k: m[k] for k in ("source", "group", "tag", "mode")}))
            off += m["n"]
    return candidates, bad_groups


class Picker:
    """Draws conversations per (stream, source) up to a token budget through the SFT-2 filters."""

    def __init__(self, candidates, bad_groups, salt: str = "sft2"):
        self.candidates, self.bad_groups, self.salt = candidates, bad_groups, salt
        self.mmaps, self.used = {}, set()
        self.log = collections.defaultdict(collections.Counter)

    def arrays(self, r):
        if r not in self.mmaps:
            self.mmaps[r] = (np.memmap(r.with_suffix(".bin"), dtype="<u4", mode="r"),
                             np.memmap(r.with_suffix(".mask"), dtype="u1", mode="r"))
        return self.mmaps[r]

    def take(self, stream, source, budget, *, items=None, reuse=None, tags=None):
        """``items`` overrides the candidate list; ``reuse`` (default: replay only) allows already-used items;
        ``tags`` keeps only these reasoning tags."""
        items = self.candidates.get(source, []) if items is None else items
        reuse = stream == "replay" if reuse is None else reuse
        order = F.rng_for(f"{self.salt}/{stream}/{source}").sample(range(len(items)), len(items))
        picked, tokens, log = [], 0, self.log[source]
        for k in order:
            if tokens >= budget:
                break
            r, off, n, m = items[k]
            key = (r.name, off)
            if key in self.used and not reuse:
                continue
            if m["group"] in self.bad_groups[m["source"]]:
                log["decontam"] += 1
                continue
            if tags is not None and m["tag"] not in tags:
                log["tag_filtered"] += 1
                continue
            ids, mask = self.arrays(r)
            sup = np.asarray(ids[off:off + n])[np.asarray(mask[off:off + n]) == 1]
            if m["source"] in TOOL_SOURCES and m.get("kind") != "no_call" and not (sup == TOOL_CALL).any():
                log["prose_only_tool"] += 1
                continue
            if looping(sup):
                log["loop"] += 1
                continue
            self.used.add(key)
            picked.append((r, off, n, m))
            tokens += n
        log[f"{stream}_kept"] += len(picked)
        log[f"{stream}_tokens"] += tokens
        return picked


def write_stream(out_root: Path, stream: str, picked: list, arrays, salt: str = "sft2") -> int:
    """Pack conversations into 32k rows (EOS / mask-0 padding) under <out_root>/<stream>/part-000; returns rows."""
    rows = prep.pack_rows([p[2] for p in picked], S.S1_LEN)
    F.rng_for(f"{salt}/{stream}").shuffle(rows)
    directory = out_root / stream / "part-000"
    if directory.exists():
        for f in directory.iterdir():
            f.unlink()
    per_shard = max(1, (1 << 27) // S.S1_LEN)
    shard_i, shard_m, index, convs = [], [], 0, 0
    for row in rows:
        ids_parts, mask_parts = [], []
        for j in row:
            r, off, n, _m = picked[j]
            ids, mask = arrays(r)
            ids_parts.append(np.asarray(ids[off:off + n]))
            mask_parts.append(np.asarray(mask[off:off + n]))
            convs += 1
        used_tokens = sum(len(x) for x in ids_parts)
        ids_parts.append(np.full(S.S1_LEN - used_tokens, prep.EOS, "<u4"))
        mask_parts.append(np.zeros(S.S1_LEN - used_tokens, "u1"))
        shard_i.append(np.concatenate(ids_parts))
        shard_m.append(np.concatenate(mask_parts))
        if len(shard_i) == per_shard:
            prep.write_shard(directory, index, S.S1_LEN, shard_i, shard_m, {"source": stream, "conversations": convs})
            index, shard_i, shard_m, convs = index + 1, [], [], 0
    if shard_i:
        prep.write_shard(directory, index, S.S1_LEN, shard_i, shard_m, {"source": stream, "conversations": convs})
    return len(rows)


def write_manifest(root: Path, out: str, tokens: float, weights: dict, report: dict, log: dict):
    total = sum(weights.values())
    weights, dropped = prep.drop_tiny_weights({k: v / total for k, v in weights.items()})
    manifest = {"root": str((root / out).resolve()), "sources": {k: [f"{k}/part-000"] for k in weights},
                "phases": [{"start_tokens": 0, "weights": {k: round(v, 8) for k, v in sorted(weights.items())}}],
                "row_len": S.S1_LEN, "stage_tokens": int(tokens)}
    prep.write_json(root / f"{out}.json", manifest, indent=1)
    report["filters"] = {k: dict(v) for k, v in log.items()}
    report["weights"], report["dropped"] = weights, dropped
    prep.write_json(root / f"{out}-report.json", report, indent=1)
    print(json.dumps({"weights": weights, "filters": report["filters"]}, indent=1)[:4000])


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--tokens", type=float, default=1.75e9)
    ap.add_argument("--out", default="sft2")
    args = ap.parse_args(argv)
    root = Path(args.root)
    t0 = time.time()
    s1 = json.loads((root / "s1.json").read_text())
    s1_weights = s1["phases"][0]["weights"]
    targets = collections.defaultdict(dict)  # stream -> source -> tokens
    for source, w in s1_weights.items():
        targets["replay"][source] = REPLAY_SHARE * args.tokens * w
    for stream, (share, mix) in STREAMS.items():
        for source, w in mix.items():
            targets[stream][source] = share * args.tokens * w
    wanted = {src for mix in targets.values() for src in mix}

    renders = sorted(Path(str(p).removesuffix(".done.json")) for p in (root / "render").glob("*.done.json"))
    candidates, bad_groups = load_candidates(root, renders, wanted)
    print(f"candidates loaded in {time.time() - t0:.0f}s: "
          f"{ {k: len(v) for k, v in candidates.items()} }", flush=True)
    picker = Picker(candidates, bad_groups)
    out_root = root / args.out
    report = {"targets": {k: dict(v) for k, v in targets.items()}, "streams": {}}
    weights = {}
    for stream, mix in targets.items():
        picked = []
        for source, budget in mix.items():
            tags = CHAT_TAGS if stream == "chat_if" and source in CHAT_TAG_SOURCES else None
            picked += picker.take(stream, source, budget, tags=tags)
        if not picked:
            continue
        n_rows = write_stream(out_root, stream, picked, picker.arrays)
        tokens = sum(p[2] for p in picked)
        weights[stream] = tokens
        report["streams"][stream] = {"conversations": len(picked), "tokens": int(tokens), "rows": n_rows,
                                     "by_source": dict(collections.Counter(p[3]["source"] for p in picked))}
        print(f"{stream}: {len(picked)} conversations, {tokens / 1e9:.3f}B tokens, {n_rows} rows", flush=True)
    write_manifest(root, args.out, args.tokens, weights, report, picker.log)
    print(f"wrote {root / (args.out + '.json')} in {time.time() - t0:.0f}s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
