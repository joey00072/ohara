"""A tiny but valid SFT shard set + manifest for smoke tests (no dependence on the real SFT data).

    python scripts/sft/smoke/make_synthetic.py --out data/sft/smoke --row-len 32768 [--row-len 131072]
        [--conversations 3000] [--tokenizer Qwen/Qwen3-0.6B]

Renders a few thousand learnable conversations with the native Qwen3 template
(``ohara.qwen3_chat.encode``: think / no-think, multi-turn, tool calls), packs them first-fit into
rows of exactly ``row_len`` tokens (conversations never cross rows; padding is EOS with mask 0)
and writes, per row length, the layout ``ohara.pretrain.data`` reads::

    <out>/L<row_len>/<source>/part-000/000000.bin    uint32 ids: rows x row_len + 1 trailing EOS
    <out>/L<row_len>/<source>/part-000/000000.mask   uint8, same length, 1 = supervised target
    <out>/L<row_len>/<source>/part-000/000000.json   sidecar (written last): tokens, sft, row_len, rows
    <out>/L<row_len>.json                            manifest (two sources: think, chat)

The loader repeats a source once it is used up (epochs), so a few rows are enough for 50 steps.
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from ohara.qwen3_chat import ENDOFTEXT, encode  # noqa: E402

WORDS = ("alpha bravo charlie delta echo foxtrot golf hotel india juliet kilo lima mike november oscar papa "
         "quebec romeo sierra tango uniform victor whiskey xray yankee zulu").split()
TOOLS = [{"type": "function", "function": {
    "name": "add", "description": "Add two integers.",
    "parameters": {"type": "object", "properties": {"a": {"type": "integer"}, "b": {"type": "integer"}},
                   "required": ["a", "b"]}}}]


def conversation(rng: random.Random) -> tuple[list[dict], list | None, str]:
    """(messages, tools, reasoning effort): arithmetic, word reversal or a tool call; all learnable."""
    kind = rng.choice(("math", "math_off", "reverse", "multi", "tool"))
    a, b = rng.randint(10, 999), rng.randint(10, 999)
    words = rng.sample(WORDS, rng.randint(3, 8))
    if kind in ("math", "math_off"):
        think = kind == "math"
        msg = {"role": "assistant", "content": f"The answer is {a + b}."}
        if think:
            msg["reasoning_content"] = f"I need {a} + {b}. {a} + {b} = {a + b}."
        return [{"role": "user", "content": f"What is {a} + {b}?"}, msg], None, "low" if think else "off"
    if kind == "reverse":
        return [{"role": "system", "content": "You reverse lists of words."},
                {"role": "user", "content": "Reverse: " + " ".join(words)},
                {"role": "assistant", "content": " ".join(reversed(words))}], None, "off"
    if kind == "multi":
        return [{"role": "user", "content": "Repeat: " + " ".join(words)},
                {"role": "assistant", "content": " ".join(words)},
                {"role": "user", "content": "Now uppercase it."},
                {"role": "assistant", "reasoning_content": "Uppercase every word.",
                 "content": " ".join(w.upper() for w in words)}], None, "low"
    call = {"type": "function", "function": {"name": "add", "arguments": {"a": a, "b": b}}}
    return [{"role": "user", "content": f"Use the tool to add {a} and {b}."},
            {"role": "assistant", "reasoning_content": "I should call add.", "content": "", "tool_calls": [call]},
            {"role": "tool", "content": str(a + b)},
            {"role": "assistant", "content": f"{a} + {b} = {a + b}."}], TOOLS, "low"


def pack(examples: list[tuple[list[int], list[int]]], row_len: int, eos: int = ENDOFTEXT) -> list[tuple[np.ndarray, np.ndarray]]:
    """First-fit packing into rows of exactly ``row_len`` tokens; padding is EOS with mask 0."""
    rows: list[tuple[list[int], list[int]]] = []
    for ids, mask in examples:
        if len(ids) > row_len:
            continue  # never truncate
        for row in rows:
            if len(row[0]) + len(ids) <= row_len:
                row[0].extend(ids)
                row[1].extend(mask)
                break
        else:
            rows.append((list(ids), list(mask)))
    out = []
    for ids, mask in rows:
        pad = row_len - len(ids)
        out.append((np.array(ids + [eos] * pad, dtype="<u4"), np.array(mask + [0] * pad, dtype="u1")))
    return out


def write_shard(directory: Path, index: int, rows: list[tuple[np.ndarray, np.ndarray]], row_len: int,
                eos: int = ENDOFTEXT, **extra) -> Path:
    """One SFT shard: R rows + one trailing EOS (mask 0); the sidecar is written last."""
    directory.mkdir(parents=True, exist_ok=True)
    stem = directory / f"{index:06d}"
    ids = np.concatenate([r[0] for r in rows] + [np.array([eos], dtype="<u4")])
    mask = np.concatenate([r[1] for r in rows] + [np.zeros(1, dtype="u1")])
    assert ids.size == len(rows) * row_len + 1 == mask.size
    ids.astype("<u4").tofile(stem.with_suffix(".bin"))
    mask.astype("u1").tofile(stem.with_suffix(".mask"))
    meta = {"tokens": int(ids.size), "sft": True, "row_len": row_len, "rows": len(rows),
            "supervised": int(mask.sum()), **extra}
    stem.with_suffix(".json").write_text(json.dumps(meta) + "\n")
    return stem


def build(out: Path, tokenizer, row_len: int, conversations: int, seed: int = 0) -> Path:
    rng = random.Random(seed)
    by_source: dict[str, list] = {"think": [], "chat": []}
    for _ in range(conversations):
        messages, tools, effort = conversation(rng)
        ids, mask = encode(tokenizer, messages, tools, reasoning=effort)
        by_source["think" if effort != "off" else "chat"].append((ids, mask))
    root = out / f"L{row_len}"
    sources = {}
    for name, examples in by_source.items():
        rows = pack(examples, row_len)
        write_shard(root / name / "part-000", 0, rows, row_len, conversations=len(examples), synthetic=True)
        sources[name] = [f"{name}/part-000"]
    manifest = {"root": str(root.resolve()), "sources": sources,
                "phases": [{"start_tokens": 0, "weights": {"think": 0.6, "chat": 0.4}}]}
    path = out / f"L{row_len}.json"
    path.write_text(json.dumps(manifest, indent=2) + "\n")
    return path


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--row-len", type=int, action="append", help="repeatable; default 32768")
    parser.add_argument("--conversations", type=int, default=3000)
    parser.add_argument("--tokenizer", default="Qwen/Qwen3-0.6B")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args(argv)
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer)
    for row_len in args.row_len or [32768]:
        path = build(args.out, tokenizer, row_len, args.conversations, args.seed)
        manifest = json.loads(path.read_text())
        for name in manifest["sources"]:
            meta = json.loads((Path(manifest["root"]) / name / "part-000" / "000000.json").read_text())
            print(f"{path}: {name} {meta['rows']} rows x {row_len}, {meta['conversations']} conversations, "
                  f"supervised {meta['supervised'] / meta['tokens']:.3f}")


if __name__ == "__main__":
    main()
