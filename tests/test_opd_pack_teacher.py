import math

import pytest
import torch

from ohara import qwen3_chat
from ohara.opd.pack import pack
from ohara.opd.teacher import TEMPLATES, build_teacher_sequence, spans
from ohara.opd.types import Sample


def _sample(tokens, mask, prompt_len, teacher=None, reasoning="off"):
    return Sample(tokens=tokens, mask=mask, logprobs=[-0.5 * m for m in mask], prompt_len=prompt_len,
                  messages=[{"role": "user", "content": "hi"}], tools=None, reasoning=reasoning,
                  teacher_logprobs=teacher)


def test_spans():
    assert spans([0, 0, 1, 1, 0, 1], 2) == [(2, 4, True), (4, 5, False), (5, 6, True)]


def test_pack_alignment_and_leftover():
    a = _sample([1, 2, 3, 4, 5], [0, 0, 1, 1, 1], 2, [math.nan, math.nan, -1.0, math.nan, -3.0])
    b = _sample([7, 8, 9], [0, 1, 1], 1, [math.nan, -4.0, -5.0])
    c = _sample(list(range(20)), [0] + [1] * 19, 1, [0.0] * 20)  # too long for seq_len 8
    batch, leftover, dropped = pack([a, b, c, b], rows=2, seq_len=8)
    assert dropped == [c] and len(leftover) == 0
    row0 = batch.inputs[0].tolist()
    assert row0[:6] == [1, 2, 3, 4, 5, qwen3_chat.ENDOFTEXT]
    # targets: position j predicts token j+1; token 2 (3) and token 4 (5) trained, token 3 had NaN teacher.
    assert batch.targets[0, :5].tolist() == [-1, 3, -1, 5, -1]
    assert batch.ref[0, 1].item() == -1.0 and batch.ref[0, 3].item() == -3.0
    assert batch.old[0, 1].item() == -0.5
    assert batch.trained_tokens == 2 + 2 + 2


def _tokenizer():
    transformers = pytest.importorskip("transformers")
    try:
        return transformers.AutoTokenizer.from_pretrained("Qwen/Qwen3-0.6B", local_files_only=True)
    except Exception:
        pytest.skip("Qwen3 tokenizer not cached")


@pytest.mark.parametrize("reasoning", ["off", "medium"])
def test_qwen3_teacher_sequence_drops_only_the_reasoning_line(reasoning):
    tok = _tokenizer()
    messages = [{"role": "system", "content": "Be nice."}, {"role": "user", "content": "2+2?"}]
    prompt = tok.encode(qwen3_chat.generation_prompt(messages, None, reasoning=reasoning), add_special_tokens=False)
    gen = tok.encode(("<think>\nfour\n</think>\n\n" if reasoning != "off" else "") + "4", add_special_tokens=False)
    gen += [qwen3_chat.IM_END]
    s = Sample(prompt + gen, [0] * len(prompt) + [1] * len(gen), [0.0] * (len(prompt) + len(gen)), len(prompt),
               messages, None, reasoning)
    seq = build_teacher_sequence(s, tok, TEMPLATES["qwen3"])
    expected = tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True,
                                       enable_thinking=reasoning != "off")
    assert tok.decode(seq.token_ids[:seq.start]) == expected
    assert seq.token_ids[seq.start:] == gen
    assert [seq.token_ids[p] for p in seq.positions] == gen


def test_thinking_2507_marks_the_think_opener_unscored():
    tok = _tokenizer()
    messages = [{"role": "user", "content": "2+2?"}]
    prompt = tok.encode(qwen3_chat.generation_prompt(messages, None, reasoning="low"), add_special_tokens=False)
    gen = tok.encode("<think>\nfour\n</think>\n\n4", add_special_tokens=False) + [qwen3_chat.IM_END]
    s = Sample(prompt + gen, [0] * len(prompt) + [1] * len(gen), [0.0] * (len(prompt) + len(gen)), len(prompt),
               messages, None, "low")
    seq = build_teacher_sequence(s, tok, TEMPLATES["qwen3_thinking_2507"])
    assert seq.positions[:2] == [-1, -1] and all(p >= 0 for p in seq.positions[2:])
    assert [seq.token_ids[p] for p in seq.positions[2:]] == gen[2:]


def test_instruct_2507_drops_empty_think_from_prompt_and_glue():
    tok = _tokenizer()
    messages = [{"role": "user", "content": "call it"}]
    prompt = tok.encode(qwen3_chat.generation_prompt(messages, None, reasoning="off"), add_special_tokens=False)
    turn1 = tok.encode("<tool_call>\n{}\n</tool_call>", add_special_tokens=False) + [qwen3_chat.IM_END]
    glue = tok.encode("\n<|im_start|>user\n<tool_response>\nok\n</tool_response><|im_end|>\n<|im_start|>assistant\n"
                      + qwen3_chat.EMPTY_THINK, add_special_tokens=False)
    turn2 = tok.encode("done", add_special_tokens=False) + [qwen3_chat.IM_END]
    tokens = prompt + turn1 + glue + turn2
    mask = [0] * len(prompt) + [1] * len(turn1) + [0] * len(glue) + [1] * len(turn2)
    s = Sample(tokens, mask, [0.0] * len(tokens), len(prompt), messages, None, "off")
    seq = build_teacher_sequence(s, tok, TEMPLATES["qwen3_instruct_2507"])
    text = tok.decode(seq.token_ids)
    assert "<think>" not in text
    assert [seq.token_ids[p] for p in seq.positions] == turn1 + turn2
    assert torch.tensor(seq.positions).diff().min() >= 1


def test_align_chunks():
    from ohara.opd.xtok import align
    s = [b"ab", b"c", b"de", b"f"]
    t = [b"a", b"bc", b"def"]
    assert align(s, t) == [([0, 1], [0, 1]), ([2, 3], [2])]
    assert align([b"x", b"y"], [b"x", b"y"]) == [([0], [0]), ([1], [1])]


def test_cross_tokenizer_with_same_tokenizer_is_exact():
    """A 'cross' teacher that happens to share our vocabulary must reduce to 1:1 chunks."""
    from ohara.opd.xtok import CrossTokenizerTemplate, build_cross_sequence
    tok = _tokenizer()
    messages = [{"role": "user", "content": "Write ünïcode: 日本語 and 2+2"}]
    prompt = tok.encode(qwen3_chat.generation_prompt(messages, None, reasoning="low"), add_special_tokens=False)
    gen = tok.encode("<think>\nfour 日本\n</think>\n\n4 ✓", add_special_tokens=False) + [qwen3_chat.IM_END]
    s = Sample(prompt + gen, [0] * len(prompt) + [1] * len(gen), [-0.1] * (len(prompt) + len(gen)), len(prompt),
               messages, None, "low")
    template = CrossTokenizerTemplate(tok)  # Qwen3's own template does not prefill <think>
    seq = build_cross_sequence(s, tok, template)
    assert seq.unscored == 0
    assert seq.token_ids[seq.start:] == gen
    assert all(len(a) == 1 and len(b) == 1 for a, b in seq.chunks)
    rows = [-(k + 1) * 0.01 for k in range(len(seq.token_ids) - seq.start)]
    ref = seq.assign(rows, s)
    assert ref[len(prompt):] == pytest.approx(rows)


def test_cross_tokenizer_spreads_chunk_difference():
    from ohara.opd.xtok import XSequence
    s = Sample([5, 1, 2, 3], [0, 1, 1, 1], [0.0, -1.0, -2.0, -3.0], 1, [], None, "off")
    seq = XSequence(token_ids=[9, 9, 7, 8], start=2, chunks=[([1, 2], [2]), ([3], [3])], policy="spread")
    ref = seq.assign([-1.0, -4.0], s)
    assert math.isnan(ref[0])
    assert ref[1:] == pytest.approx([-1.0 + 1.0, -2.0 + 1.0, -4.0])  # chunk1: T=-1, S=-3 -> +1 each


def test_cross_tokenizer_masks_multi_token_chunks_by_default():
    from ohara.opd.xtok import XSequence
    s = Sample([5, 1, 2, 3], [0, 1, 1, 1], [0.0, -1.0, -2.0, -3.0], 1, [], None, "off")
    seq = XSequence(token_ids=[9, 9, 7, 8], start=2, chunks=[([1, 2], [2]), ([3], [3])])
    ref = seq.assign([-1.0, -4.0], s)
    assert math.isnan(ref[1]) and math.isnan(ref[2]) and ref[3] == -4.0
    assert seq.stats == {"chunks": 2, "chunks_1to1": 1, "multi_chunk_tokens": 2, "unscored_tokens": 2}
