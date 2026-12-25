import json
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pytest

pytest.importorskip("zephon")

from ohara.pretrain.data import BLOCK, EOS_ID, MixtureBatches  # noqa: E402
from ohara.pretrain.zephon_data import ZephonBatches  # noqa: E402

SEQ = 16


def write_part(root, source, part, docs, seed, tag):
    rng = np.random.default_rng(seed)
    path = root / source / part
    path.mkdir(parents=True)
    tokens = np.concatenate([np.append(rng.integers(tag, tag + 1_000, n), EOS_ID) for n in docs])
    tokens.astype("<u4").tofile(path / "000000.bin")
    (path / "000000.json").write_text(json.dumps({"tokens": int(tokens.size)}))
    return f"{source}/{part}"


@pytest.fixture
def manifest(tmp_path):
    sources = {s: [write_part(tmp_path, s, "part-000", [n] * 300, i, 1_000 * (i + 1))]
               for i, (s, n) in enumerate({"a": 30, "b": 200, "c": 7}.items())}
    return {"root": str(tmp_path), "sources": sources,
            "phases": [{"start_tokens": 0, "weights": {"a": 0.6, "b": 0.3, "c": 0.1}},
                       {"start_tokens": BLOCK * SEQ, "weights": {"a": 0.1, "b": 0.1, "c": 0.8}}]}


def loaders(manifest, world, tmp_path, micro_batch=2, lanes=4, chunk=2, state=None):
    out = [ZephonBatches(manifest, SEQ, micro_batch, r, world, seed=3, lanes=lanes, chunk=chunk,
                         coord=(r, world), aggregate=str(tmp_path / "agg"), run_id=f"t{world}")
           for r in range(world)]
    if state is not None:
        for loader in out:
            loader.load_state_dict(json.loads(json.dumps(state)))
    return out


def steps(group, n, accum=2):
    """Per optimizer step: the multiset of sequences (as tuples) over all ranks and micro-steps."""
    out = []
    for _ in range(n):
        rows = []
        for loader in group:
            for _ in range(accum):
                inputs, targets = loader.next_batch()
                assert inputs.shape == targets.shape == (loader.micro_batch, SEQ)
                assert (inputs[:, 1:] == targets[:, :-1]).all()
                rows += [tuple(i) + (int(t[-1]),) for i, t in zip(inputs.tolist(), targets.tolist())]
        out.append(sorted(rows))
    return out


def save(group):
    with ThreadPoolExecutor(len(group)) as pool:
        states = list(pool.map(lambda loader: loader.state_dict(), group))
    assert all(s == states[0] for s in states)  # identical on every rank
    for loader in group:
        loader.close()
    return states[0]


def test_steps_equal_the_mixture_stream(manifest, tmp_path):
    """chunk divides global_batch / lanes: step t is exactly MixtureBatches' sequences [tN, (t+1)N)."""
    group = loaders(manifest, 2, tmp_path)
    got = steps(group, 4)
    save(group)
    mix = MixtureBatches(manifest, SEQ, 1, 0, 1, seed=3, prefetch=0)
    n = 2 * 2 * 2
    want = [sorted(tuple(mix.sequence(g).tolist()) for g in range(t * n, (t + 1) * n)) for t in range(4)]
    assert got == want


def test_phase_switch_at_the_token_offset(manifest, tmp_path):
    (loader,) = loaders(manifest, 1, tmp_path, micro_batch=64, lanes=4, chunk=16)
    mix = MixtureBatches(manifest, SEQ, 1, 0, 1, seed=3, prefetch=0)
    rows = [r for _ in range(BLOCK // 64 + 2) for r in steps([loader], 1, accum=1)[0]]
    assert sorted(rows) == sorted(tuple(mix.sequence(g).tolist()) for g in range(BLOCK + 128))
    assert loader.consumed() == mix.consumed(BLOCK + 128)
    late = [r for r in rows if r in {tuple(mix.sequence(g).tolist()) for g in range(BLOCK, BLOCK + 128)}]
    assert sum(r[0] // 1_000 == 3 for r in late) > 0.6 * len(late)  # decay weights (c: 0.8) in effect
    loader.close()


def test_elastic_resume_continues_the_global_stream(manifest, tmp_path):
    """4 -> 2 -> 1 data-parallel ranks (and micro-batch 1 -> 2 -> 4): every step holds the same
    sequences as an uninterrupted single-rank run; the state round-trips through JSON."""
    reference = loaders(manifest, 1, tmp_path, micro_batch=8)
    want = steps(reference, 9, accum=1)
    save(reference)
    got, state = [], None
    for world, micro_batch in ((4, 1), (2, 2), (1, 4)):
        group = loaders(manifest, world, tmp_path, micro_batch=micro_batch, state=state)
        got += steps(group, 3, accum=8 // (world * micro_batch))
        state = save(group)
        assert state["sequences"] == len(got) * 8
    assert got == want
    assert len({r for s in got for r in s}) == 9 * 8  # nothing repeated


def test_resume_is_exact_per_rank(manifest, tmp_path):
    group = loaders(manifest, 2, tmp_path)
    steps(group, 2)
    state = save(group)
    a = [[b[0].tolist() for b in (loader.next_batch() for _ in range(5))] for loader in loaders(manifest, 2, tmp_path, state=state)]
    b = [[b[0].tolist() for b in (loader.next_batch() for _ in range(5))] for loader in loaders(manifest, 2, tmp_path, state=state)]
    assert a == b


def test_rejects_bad_configs(manifest, tmp_path):
    with pytest.raises(ValueError, match="divisible"):
        loaders(manifest, 3, tmp_path, lanes=4)
    group = loaders(manifest, 1, tmp_path)
    steps(group, 1)
    state = save(group)
    with pytest.raises(ValueError, match="does not match"):
        loaders(manifest, 1, tmp_path, lanes=8, state=state)
    with pytest.raises(ValueError, match="phase 0 changed"):
        manifest["phases"][0]["weights"]["a"] = 0.9
        loaders(manifest, 1, tmp_path, state=state)


@pytest.fixture
def text_spec(tmp_path):
    """Two local JSONL sources and a word-level tokenizer whose EOS is Qwen3's id."""
    from tokenizers import Tokenizer, models, pre_tokenizers

    words = [f"w{i}" for i in range(50)]
    vocab = {"[UNK]": 0, **{w: i + 1 for i, w in enumerate(words)}, "<|endoftext|>": EOS_ID}
    tok = Tokenizer(models.WordLevel(vocab, unk_token="[UNK]"))
    tok.pre_tokenizer = pre_tokenizers.Whitespace()
    tok.add_special_tokens(["<|endoftext|>"])
    path = tmp_path / "tokenizer.json"
    tok.save(str(path))
    rng = np.random.default_rng(0)
    sources = {}
    for name, length in (("short", 5), ("long", 60)):
        d = tmp_path / name
        d.mkdir()
        for shard in range(3):
            with open(d / f"{shard}.jsonl", "w") as f:
                for _ in range(200):
                    text = " ".join(rng.choice(words, rng.integers(1, 2 * length)))
                    f.write(json.dumps({"text": text + (" <|endoftext|>" if name == "short" else "")}) + "\n")
        sources[name] = str(d)
    return {"sources": sources, "phases": [{"start_tokens": 0, "weights": {"short": 0.5, "long": 0.5}}],
            "tokens_per_byte": {"short": 0.3, "long": 0.3}}, path


def test_streaming_tokenizes_packs_and_resumes(text_spec, tmp_path):
    from ohara.pretrain.zephon_data import qwen3_tokenizer

    spec, path = text_spec
    tok = qwen3_tokenizer(path)

    def group(state=None):
        g = [ZephonBatches(spec, SEQ, 2, r, 2, mode="streaming", lanes=2, chunk=64, tokenizer=tok,
                           coord=(r, 2), aggregate=str(tmp_path / "agg"), workers=1) for r in range(2)]
        for loader in g if state else []:
            loader.load_state_dict(state)
        return g

    first = group()
    a = steps(first, 3)
    state = save(first)
    resumed = group(state)
    tail = steps(resumed, 2)
    save(resumed)
    again = group()
    full = steps(again, 5)
    save(again)
    assert full == a + tail
    tokens = np.array([r for s in full for r in s])
    assert tokens.max() == EOS_ID and (tokens == EOS_ID).any()
    assert not ((tokens > 50) & (tokens != EOS_ID)).any()  # "<|endoftext|>" inside text is not EOS


def test_from_source(manifest, tmp_path):
    from ohara.pretrain.zephon_data import from_source

    path = tmp_path / "m.json"
    path.write_text(json.dumps(manifest))
    loader = from_source(f"zephon:{path}?lanes=4&chunk=1", SEQ, 2, 0, 1, seed=3)
    assert (loader.lanes, loader.chunk) == (4, 1)
    mix = MixtureBatches(manifest, SEQ, 1, 0, 1, seed=3, prefetch=0)
    assert sorted(steps([loader], 1)[0]) == sorted(tuple(mix.sequence(g).tolist()) for g in range(4))
    loader.close()


def test_make_loader_dispatches_zephon(manifest, tmp_path):
    """cfg.data.source = "zephon:<manifest>?..." builds a pretokenized ZephonBatches whose steps equal
    MixtureBatches over the same manifest; a plain manifest path still gives MixtureBatches."""
    from types import SimpleNamespace as NS

    from ohara.pretrain.loader import make_loader

    path = tmp_path / "m.json"
    path.write_text(json.dumps(manifest))

    def build(source, rank, world):
        cfg = NS(data=NS(source=source, seed=3, prefetch=0), batch=NS(seq_len=SEQ, micro_batch=2))
        return make_loader(NS(vocab_size=500), cfg, NS(batch_rank=rank, dims=NS(batch=world)))

    agg = tmp_path / "agg-dispatch"
    group = [build(f"zephon:{path}?lanes=4&chunk=2&workers=2&aggregate={agg}&run_id=d", r, 2) for r in range(2)]
    assert all(isinstance(g, ZephonBatches) for g in group)
    assert [(g.lanes, g.chunk, g.rank, g.world, g.seed) for g in group] == [(4, 2, r, 2, 3) for r in range(2)]
    got = steps(group, 3)
    assert group[0].names == ["a", "b", "c"] and group[0]._phase(0) == 0 and len(group[0].phases) == 2
    save(group)
    mix = MixtureBatches(manifest, SEQ, 1, 0, 1, seed=3, prefetch=0)
    assert got == [sorted(tuple(mix.sequence(g).tolist()) for g in range(t * 8, (t + 1) * 8)) for t in range(3)]
    assert isinstance(build(str(path), 0, 1), MixtureBatches)
