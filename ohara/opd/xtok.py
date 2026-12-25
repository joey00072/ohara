"""Cross-tokenizer teacher scoring (e.g. Qwen3.8-27B, vocab 248k, for our Qwen3-vocab student).

Token-level OPD needs the teacher's log-prob of each student token. With a different tokenizer we
score the same *bytes* instead: the student's continuation is decoded to text, the teacher
tokenizes it, and both token streams are cut at the byte offsets where both have a token boundary.
Each such chunk has a student log-prob S_c = sum of the student's token log-probs and a teacher
log-prob T_c = sum of the teacher's. log p(chunk) is tokenization-independent up to the
(small) mass of non-canonical tokenizations, so T_c - S_c is a chunk-level reverse-KL estimate.

The trainer kernel wants a per-token reference ``ref_t`` with advantage ``ref_t - lp_t``. For a 1:1
chunk (same token in both vocabularies, the common case: ~131k of Qwen3's 151k strings exist in the
Qwen3.5+ vocabulary) ``ref_t`` is exactly the teacher's log-prob of that token. Other chunks
(``chunks="mask"``, the default) are left unscored (NaN: not trained), so no per-token value is
guessed; with ``chunks="spread"`` a chunk of n student tokens gets ``ref_t = old_t + (T_c - S_c_old) / n``
(``old`` = rollout log-probs), the chunk-level estimate spread evenly.

Unscored (NaN) positions: tokens whose bytes are not valid UTF-8 on their own span (a sampled byte
fragment), and the think opener the teacher's template prefills (``<think>\\n``).

Only single- and multi-turn samples without tools: the Qwen3.5+ templates use XML tool calls, so
tool-calling samples go to a same-tokenizer (Qwen3-family) teacher.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from typing import Sequence

from ohara.opd.teacher import spans
from ohara.opd.types import Sample


@lru_cache(maxsize=1)
def _byte_decoder() -> dict[str, int]:
    # GPT-2 byte-level BPE alphabet (bytes_to_unicode), inverted.
    bs = list(range(ord("!"), ord("~") + 1)) + list(range(ord("¡"), ord("¬") + 1)) + list(range(ord("®"), ord("ÿ") + 1))
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return {chr(c): b for b, c in zip(bs, cs)}


def token_bytes(tokenizer) -> list[bytes]:
    """Byte string of every token id (byte-level BPE vocab + added/special tokens)."""
    cached = getattr(tokenizer, "_ohara_token_bytes", None)
    if cached is not None:
        return cached
    decoder = _byte_decoder()
    added = {t.content if hasattr(t, "content") else str(t): i
             for i, t in getattr(tokenizer, "added_tokens_decoder", {}).items()}
    added = {v: k for k, v in added.items()}
    size = max(len(tokenizer), max(added, default=0) + 1)
    out = [b""] * size
    for piece, i in tokenizer.get_vocab().items():
        if i in added:
            out[i] = added[i].encode()
        else:
            try:
                out[i] = bytes(decoder[c] for c in piece)
            except KeyError:
                out[i] = piece.encode()
    tokenizer._ohara_token_bytes = out
    return out


@dataclass
class XSequence:
    token_ids: list[int]
    start: int
    # (student indices, teacher positions) per chunk; teacher positions are absolute indices into token_ids
    chunks: list[tuple[list[int], list[int]]]
    unscored: int = 0
    policy: str = "mask"   # mask | spread (multi-token chunks)

    @property
    def stats(self) -> dict[str, int]:
        one = sum(1 for a, b in self.chunks if len(a) == 1 and len(b) == 1)
        multi_tokens = sum(len(a) for a, b in self.chunks if not (len(a) == 1 and len(b) == 1))
        return {"chunks": len(self.chunks), "chunks_1to1": one, "multi_chunk_tokens": multi_tokens,
                "unscored_tokens": self.unscored + (multi_tokens if self.policy == "mask" else 0)}

    def assign(self, rows: Sequence[float], sample: Sample) -> list[float]:
        """Per-student-token reference log-probs from the teacher's per-row log-probs (row i scores
        token start + i). NaN = not scored."""
        ref = [float("nan")] * len(sample.tokens)
        for students, teachers in self.chunks:
            if self.policy == "mask" and (len(students) != 1 or len(teachers) != 1):
                continue
            t_sum = sum(float(rows[p - self.start]) for p in teachers)
            s_sum = sum(sample.logprobs[i] for i in students)
            shift = (t_sum - s_sum) / len(students)
            for i in students:
                ref[i] = sample.logprobs[i] + shift
        return ref


def _boundaries(pieces: Sequence[bytes]) -> list[int]:
    out, pos = [], 0
    for p in pieces:
        pos += len(p)
        out.append(pos)
    return out


def align(student_pieces: Sequence[bytes], teacher_pieces: Sequence[bytes]) -> list[tuple[list[int], list[int]]]:
    """Chunks (student token indices, teacher token indices) between common byte boundaries of two
    tokenizations of the same byte string."""
    if b"".join(student_pieces) != b"".join(teacher_pieces):
        raise ValueError("tokenizations cover different bytes")
    sb, tb = _boundaries(student_pieces), _boundaries(teacher_pieces)
    chunks, i, j, si, ti = [], 0, 0, [], []
    while i < len(sb) or j < len(tb):
        if j >= len(tb) or (i < len(sb) and sb[i] < tb[j]):
            si.append(i)
            i += 1
        elif i >= len(sb) or tb[j] < sb[i]:
            ti.append(j)
            j += 1
        else:  # common boundary: close the chunk
            si.append(i)
            ti.append(j)
            chunks.append((si, ti))
            si, ti = [], []
            i += 1
            j += 1
    return chunks


class CrossTokenizerTemplate:
    """Teacher prompt via the teacher tokenizer's own chat template (``enable_thinking``)."""

    def __init__(self, teacher_tokenizer, *, think_open: str = "<think>\n", chunks: str = "mask"):
        if chunks not in ("mask", "spread"):
            raise ValueError("chunks must be mask or spread")
        self.tokenizer = teacher_tokenizer
        self.think_open, self.chunks = think_open, chunks

    def prompt(self, messages, reasoning: str) -> str:
        return self.tokenizer.apply_chat_template(list(messages), tokenize=False, add_generation_prompt=True,
                                                  enable_thinking=reasoning != "off")


def build_cross_sequence(sample: Sample, student_tokenizer, template: CrossTokenizerTemplate) -> XSequence:
    if sample.tools:
        raise ValueError("cross-tokenizer scoring does not take tool samples (use a Qwen3-family teacher)")
    teacher_tok = template.tokenizer
    s_bytes, t_bytes = token_bytes(student_tokenizer), token_bytes(teacher_tok)
    prompt = template.prompt(sample.messages, sample.reasoning)
    ids = list(teacher_tok.encode(prompt, add_special_tokens=False))
    start = len(ids)
    skip = template.think_open.encode() if prompt.endswith(template.think_open) else b""
    chunks, unscored = [], 0
    for begin, end, generated in spans(sample.mask, sample.prompt_len):
        pieces = [s_bytes[t] for t in sample.tokens[begin:end]]
        index = list(range(begin, end))
        if skip and generated:
            # Student tokens that spell the prefilled think opener: unscored, not sent to the teacher.
            done, k = b"", 0
            while k < len(pieces) and len(done) < len(skip):
                done += pieces[k]
                k += 1
            if done[:len(skip)] != skip:
                raise ValueError("thinking sample does not start with the think opener")
            unscored += k
            leftover = done[len(skip):]
            pieces, index = pieces[k:], index[k:]
            if leftover:  # the last skipped token ran past the opener: keep its tail as glue
                ids.extend(teacher_tok.encode(leftover.decode("utf-8"), add_special_tokens=False))
            skip = b""
        data = b"".join(pieces)
        try:
            text = data.decode("utf-8")
        except UnicodeDecodeError:
            unscored += len(pieces) if generated else 0
            text = data.decode("utf-8", errors="replace")
            ids.extend(teacher_tok.encode(text, add_special_tokens=False))
            continue
        t_ids = list(teacher_tok.encode(text, add_special_tokens=False)) if text else []
        if generated and pieces:
            for students, teachers in align(pieces, [t_bytes[t] for t in t_ids]):
                chunks.append(([index[k] for k in students], [len(ids) + k for k in teachers]))
        ids.extend(t_ids)
    return XSequence(ids, start, chunks, unscored, template.chunks)
