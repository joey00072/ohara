import json

import pytest

from ohara import qwen3_chat as qc

TOOLS = [{"type": "function", "function": {"name": "bash", "description": "Run a command",
                                           "parameters": {"type": "object", "properties": {"command": {"type": "string"}},
                                                          "required": ["command"]}}}]
CONVERSATIONS = [
    ([{"role": "user", "content": "What is 2+2?"}, {"role": "assistant", "content": "4"}], None),
    ([{"role": "system", "content": "Be brief."}, {"role": "user", "content": "Hi"},
      {"role": "assistant", "content": "Hello", "reasoning_content": "greet"},
      {"role": "user", "content": "Sum 1..3"},
      {"role": "assistant", "content": "6", "reasoning_content": "1+2+3=6"}], None),
    ([{"role": "system", "content": "You fix bugs."}, {"role": "user", "content": "Fix test"},
      {"role": "assistant", "content": "", "reasoning_content": "run tests",
       "tool_calls": [{"type": "function", "function": {"name": "bash", "arguments": {"command": "pytest -x"}}}]},
      {"role": "tool", "content": "1 failed"},
      {"role": "assistant", "content": "Looking.", "reasoning_content": "inspect",
       "tool_calls": [{"type": "function", "function": {"name": "bash", "arguments": {"command": "cat a.py"}}},
                      {"type": "function", "function": {"name": "bash", "arguments": {"command": "ls"}}}]},
      {"role": "tool", "content": "x=1"}, {"role": "tool", "content": "a.py"},
      {"role": "assistant", "content": "Done.", "reasoning_content": "ok"}], TOOLS),
]


@pytest.fixture(scope="module")
def tokenizer():
    transformers = pytest.importorskip("transformers")
    try:
        return transformers.AutoTokenizer.from_pretrained("Qwen/Qwen3-0.6B", local_files_only=True)
    except Exception:
        pytest.skip("Qwen3 tokenizer not cached")


@pytest.mark.parametrize("index", range(len(CONVERSATIONS)))
@pytest.mark.parametrize("generation", [False, True])
def test_render_matches_hf_template(tokenizer, index, generation):
    messages, tools = CONVERSATIONS[index]
    if generation:
        messages = messages[:-1]
    expected = tokenizer.apply_chat_template(messages, tools=tools, tokenize=False,
                                             add_generation_prompt=generation)
    assert qc.render(messages, tools, add_generation_prompt=generation) == expected
    if generation:
        off = tokenizer.apply_chat_template(messages, tools=tools, tokenize=False, add_generation_prompt=True,
                                            enable_thinking=False)
        # reasoning="off" adds the system tag; without it, the prompt is Qwen3's enable_thinking=False.
        segments = qc.render_segments(messages, tools, add_generation_prompt=True)
        assert "".join(t for t, _ in segments) + qc.EMPTY_THINK == off


def test_special_token_ids(tokenizer):
    for text, i in [("<|endoftext|>", qc.ENDOFTEXT), ("<|im_start|>", qc.IM_START), ("<|im_end|>", qc.IM_END),
                    ("<think>", qc.THINK), ("</think>", qc.THINK_END), ("<tool_call>", qc.TOOL_CALL),
                    ("</tool_call>", qc.TOOL_CALL_END), ("<tool_response>", qc.TOOL_RESPONSE),
                    ("</tool_response>", qc.TOOL_RESPONSE_END)]:
        assert tokenizer.convert_tokens_to_ids(text) == i


def _supervised_text(tokenizer, ids, mask):
    return tokenizer.decode([i for i, m in zip(ids, mask) if m])


def test_mask_agentic(tokenizer):
    messages, tools = CONVERSATIONS[2]
    ids, mask = qc.encode(tokenizer, messages, tools, reasoning="medium")
    assert ids == tokenizer(qc.render(messages, tools, reasoning="medium"))["input_ids"] + [qc.ENDOFTEXT]
    sup = _supervised_text(tokenizer, ids, mask)
    assert "pytest -x" in sup and "cat a.py" in sup and "Done." in sup and "inspect" in sup
    assert "1 failed" not in sup and "x=1" not in sup and "Fix test" not in sup and "reasoning:" not in sup
    assert "assistant" not in sup  # headers masked
    assert sup.count("<|im_end|>") == 3 and mask[-1] == 0 and ids[-1] == qc.ENDOFTEXT
    # The newline after every supervised <|im_end|> is supervised too.
    for k, i in enumerate(ids[:-1]):
        if i == qc.IM_END and mask[k]:
            assert mask[k + 1] == 1


def test_mask_no_think_prefill_and_history(tokenizer):
    messages, _ = CONVERSATIONS[1]
    plain = [{k: v for k, v in m.items() if k != "reasoning_content"} for m in messages]
    ids, mask = qc.encode(tokenizer, plain, reasoning="off")
    sup = _supervised_text(tokenizer, ids, mask)
    assert sup == "6<|im_end|>\n"  # history turn not supervised in "loop" mode; empty think masked
    assert "<think>\n\n</think>" in tokenizer.decode(ids)
    ids, mask = qc.encode(tokenizer, plain, reasoning="off", supervise="all")
    assert _supervised_text(tokenizer, ids, mask) == "Hello<|im_end|>\n6<|im_end|>\n"
    ids, mask = qc.encode(tokenizer, messages, reasoning="high")
    assert _supervised_text(tokenizer, ids, mask) == "<think>\n1+2+3=6\n</think>\n\n6<|im_end|>\n"


def test_encode_never_truncates(tokenizer):
    with pytest.raises(ValueError):
        qc.encode(tokenizer, CONVERSATIONS[2][0], CONVERSATIONS[2][1], max_tokens=10)


def test_parse_assistant():
    text = "<think>\nplan\n</think>\n\nSure.\n<tool_call>\n{\"name\": \"bash\", \"arguments\": {\"command\": \"ls\"}}\n</tool_call>"
    out = qc.parse_assistant(text)
    assert out["reasoning_content"] == "plan" and out["content"] == "Sure."
    assert out["tool_calls"][0]["function"]["name"] == "bash"
    assert json.loads(out["tool_calls"][0]["function"]["arguments"]) == {"command": "ls"}
    assert qc.parse_assistant("plain")["tool_calls"] is None
    assert qc.parse_assistant("<think>\nstill going")["reasoning_content"] == "still going"
    assert qc.parse_assistant("x\n</think>\n\ny", prefilled_think=True) == {
        "reasoning_content": "x", "content": "y", "tool_calls": None}


def test_reasoning_tag_and_effort():
    assert qc.with_reasoning_tag([{"role": "user", "content": "a"}], "low")[0] == {"role": "system", "content": "reasoning: low"}
    assert qc.with_reasoning_tag([{"role": "system", "content": "S"}], "high")[0]["content"] == "reasoning: high\nS"
    assert [qc.effort_label(n) for n in (10, 1536, 1537, 6145)] == ["low", "low", "medium", "high"]
