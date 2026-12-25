import json

import numpy as np
import pytest
import torch

from ohara.pretrain import data
from ohara.pretrain.data import BLOCK, EOS_ID, Feistel, MixtureBatches, document_positions, long_context_hook

SEQ = 16


def write_part(root, source, part, shards, seed):
    """Shards of random documents (+EOS); tokens encode the source so tests can identify it."""
    rng = np.random.default_rng(seed)
    path = root / source / part
    path.mkdir(parents=True)
    tag = {"a": 1_000, "b": 2_000, "c": 3_000}[source]
    for i, docs in enumerate(shards):
        tokens = np.concatenate([np.append(rng.integers(tag, tag + 1_000, n), EOS_ID) for n in docs])
        tokens.astype("<u4").tofile(path / f"{i:06d}.bin")
        (path / f"{i:06d}.json").write_text(json.dumps({"tokens": int(tokens.size)}))
    return f"{source}/{part}"


@pytest.fixture
def manifest(tmp_path):
    sources = {
        "a": [write_part(tmp_path, "a", "part-000", [[30] * 300, [50] * 200], 0)],
        "b": [write_part(tmp_path, "b", "part-000", [[200] * 40], 1)],
        "c": [write_part(tmp_path, "c", "part-000", [[7] * 500], 2)],
    }
    return {"root": str(tmp_path), "sources": sources,
            "phases": [{"start_tokens": 0, "weights": {"a": 0.6, "b": 0.3, "c": 0.1}}]}


def source_of(row):
    return int(row[row != EOS_ID][0]) // 1_000


def take(loader, n):
    return [loader.next_batch() for _ in range(n)]


def test_deterministic_and_shapes(manifest):
    x = take(MixtureBatches(manifest, SEQ, 4, 0, 2, seed=3), 5)
    y = take(MixtureBatches(manifest, SEQ, 4, 0, 2, seed=3, prefetch=0), 5)
    for (i1, t1), (i2, t2) in zip(x, y):
        assert i1.shape == (4, SEQ) and i1.dtype == torch.int64
        assert torch.equal(i1, i2) and torch.equal(t1, t2)
        assert torch.equal(i1[:, 1:], t1[:, :-1])
    other = take(MixtureBatches(manifest, SEQ, 4, 0, 2, seed=4), 5)
    assert not all(torch.equal(a[0], b[0]) for a, b in zip(x, other))


def test_resume_mid_epoch_exact(manifest):
    loader = MixtureBatches(manifest, SEQ, 3, 1, 2)
    take(loader, 7)
    state = json.loads(json.dumps(loader.state_dict()))
    expected = take(loader, 6)
    resumed = MixtureBatches(manifest, SEQ, 3, 1, 2)
    resumed.load_state_dict(state)
    for (a, _), (b, _) in zip(expected, take(resumed, 6)):
        assert torch.equal(a, b)


def test_rank_sharding_and_elastic_resume(manifest):
    full = take(MixtureBatches(manifest, SEQ, 8, 0, 1), 4)
    ranks = [take(MixtureBatches(manifest, SEQ, 2, r, 4), 4) for r in range(4)]
    for step in range(4):
        joined = torch.cat([ranks[r][step][0] for r in range(4)])
        assert torch.equal(joined, full[step][0])
    # Saved on 4 ranks x 2, resumed on 2 ranks x 4: same global micro-batch, same data.
    four = MixtureBatches(manifest, SEQ, 2, 0, 4)
    take(four, 3)
    two = [MixtureBatches(manifest, SEQ, 4, r, 2) for r in range(2)]
    for loader in two:
        loader.load_state_dict(four.state_dict())
    assert torch.equal(torch.cat([lo.next_batch()[0] for lo in two]), full[3][0])


def test_resume_on_any_world_size_continues_the_global_stream(manifest):
    # One global sequence order: any (world, micro_batch) sequence of restarts reads it once, in order.
    stream = torch.cat([b[0] for b in take(MixtureBatches(manifest, SEQ, 1, 0, 1, seed=5), 60)])
    got, state = [], None
    for world, micro, steps in [(3, 2, 3), (5, 1, 2), (7, 3, 1), (1, 4, 2)]:
        loaders = [MixtureBatches(manifest, SEQ, micro, r, world, seed=5) for r in range(world)]
        for loader in loaders:
            if state is not None:
                loader.load_state_dict(state)
        for _ in range(steps):
            got += [loader.next_batch()[0] for loader in loaders]
        state = json.loads(json.dumps(loaders[0].state_dict()))
        assert all(lo.state_dict() == loaders[0].state_dict() for lo in loaders)
    got = torch.cat(got)
    assert state["sequences"] == got.shape[0] == 18 + 10 + 21 + 8
    assert torch.equal(got, stream[:got.shape[0]])


def test_packing_keeps_every_token_once(manifest):
    part = MixtureBatches(manifest, SEQ, 1, 0, 1).sources[1].parts[0]
    stream = np.fromfile(part.files[0], dtype="<u4")
    windows = [part.read(i) for i in range(part.windows)]
    # Consecutive windows overlap by exactly the one target token; EOS separators survive.
    rebuilt = np.concatenate([windows[0]] + [w[1:] for w in windows[1:]])
    assert np.array_equal(rebuilt, stream[:rebuilt.size])
    assert stream.size - rebuilt.size < SEQ
    assert (rebuilt == EOS_ID).sum() >= 39


def test_mixture_proportions(manifest):
    loader = MixtureBatches(manifest, SEQ, 64, 0, 1, prefetch=0)
    counts = np.zeros(4)
    for _ in range(2 * BLOCK // 64):
        for row in loader.next_batch()[0]:
            counts[source_of(row)] += 1
    assert np.allclose(counts[1:] / counts.sum(), [0.6, 0.3, 0.1], atol=1e-3)
    assert loader.consumed() == {"a": int(counts[1]), "b": int(counts[2]), "c": int(counts[3])}


def test_epochs_and_unique_windows(manifest):
    loader = MixtureBatches(manifest, SEQ, 1, 0, 1)
    src = loader.sources[loader.names.index("c")]
    first = {src.read(k).tobytes() for k in range(src.windows)}
    assert len(first) == src.windows  # a permutation: every window exactly once per epoch
    second = [src.read(src.windows + k).tobytes() for k in range(src.windows)]
    assert set(second) == first and second != [src.read(k).tobytes() for k in range(src.windows)]


def test_phases_do_not_replay_and_append_parts(manifest, tmp_path):
    manifest["phases"].append({"start_tokens": 2 * BLOCK * SEQ, "weights": {"a": 0.2, "c": 0.8}})
    loader = MixtureBatches(manifest, SEQ, 64, 0, 1, prefetch=0)
    before = loader.consumed(2 * BLOCK)
    assert loader.locate(2 * BLOCK)[1] >= before[loader.names[loader.locate(2 * BLOCK)[0]]]
    seen = {loader.locate(g) for g in range(3 * BLOCK)}
    assert len(seen) == 3 * BLOCK  # no (source, index) pair is used twice across the switch
    take(loader, 10)
    state = loader.state_dict()
    # A new part appended to a source that has not wrapped is accepted.
    manifest["sources"]["a"].append(write_part(tmp_path, "a", "part-001", [[30] * 100], 9))
    MixtureBatches(manifest, SEQ, 64, 0, 1).load_state_dict(state)
    # Changing data that was already read is rejected.
    manifest["sources"]["a"] = manifest["sources"]["a"][1:]
    with pytest.raises(ValueError):
        MixtureBatches(manifest, SEQ, 64, 0, 1).load_state_dict(state)


def test_document_positions():
    x = torch.tensor([[5, 6, EOS_ID, 7, 8, 9, EOS_ID, 1]])
    assert document_positions(x).tolist() == [[0, 1, 2, 0, 1, 2, 3, 0]]


def test_quota_monotone():
    w = np.array([0.5, 0.3, 0.15, 0.05])
    prev = data._quota(w, 0)
    for j in range(1, 50):
        cur = data._quota(w, j * BLOCK)
        assert cur.sum() == j * BLOCK and (cur >= prev).all()
        assert np.abs(cur - w * j * BLOCK).max() < 1
        prev = cur


def test_unpublished_shards_are_ignored(manifest, tmp_path):
    before = MixtureBatches(manifest, SEQ, 1, 0, 1).sources[0].windows
    np.arange(1_000, dtype="<u4").tofile(tmp_path / "a" / "part-000" / "000009.bin")  # no sidecar yet
    assert MixtureBatches(manifest, SEQ, 1, 0, 1).sources[0].windows == before


def test_long_context_hook(manifest):
    stage = type("Stage", (), {"name": "32k", "seq_len": 64})()
    loader = long_context_hook({"32k": manifest}, micro_batch=2)(stage, 1, 3, 7)
    inputs, targets = next(loader)
    assert inputs.shape == (2, 64) and loader.state_dict()["sequences"] == 6
    reference = MixtureBatches(manifest, 64, 2, 1, 3, seed=7)
    assert torch.equal(reference.next_batch()[0], inputs)


@pytest.mark.parametrize("n", [1, 2, 3, 5, 16, 17, 1000, 4097, 65537])
def test_feistel_is_a_permutation(n):
    for seed in (0, 12345):
        perm = Feistel(n, seed)
        assert sorted(perm(i) for i in range(n)) == list(range(n))
    with pytest.raises(IndexError):
        perm(n)


def test_feistel_is_keyed_and_deterministic():
    a, b, c = Feistel(10_007, [1, 2]), Feistel(10_007, [1, 2]), Feistel(10_007, [1, 3])
    assert [a(i) for i in range(500)] == [b(i) for i in range(500)]
    assert sum(a(i) == c(i) for i in range(500)) < 10
    assert len(a.keys) == Feistel.ROUNDS  # O(1) state


def _stats(y):
    n = y.size
    gaps = np.unique((y[1:] - y[:-1]) % n).size / (n - 1)  # distinct neighbour steps
    neighbour = abs(np.corrcoef(y[:-1], y[1:])[0, 1])
    trend = abs(np.corrcoef(np.arange(n), y)[0, 1])
    head = np.bincount(y[:2000] * 20 // n, minlength=20)  # where the first 2000 draws land
    chi2 = ((head - 100) ** 2 / 100).sum()
    return gaps, neighbour, trend, chi2


def test_feistel_has_no_linear_structure():
    n = 50_021
    bound = 4 / np.sqrt(n)
    for seed in range(3):
        perm = Feistel(n, seed)
        gaps, neighbour, trend, chi2 = _stats(np.array([perm(i) for i in range(n)]))
        assert gaps > 0.5 and neighbour < bound and trend < bound and chi2 < 50
    # The affine map it replaces: one constant neighbour step, and a small multiplier walks
    # the shard slowly (the first 2000 draws cover a fraction of it).
    gaps, _, _, chi2 = _stats((7 * np.arange(n) + 11) % n)
    assert gaps * (n - 1) == 1 and chi2 > 1000


def test_rejects_state_from_a_different_shuffle(manifest):
    loader = MixtureBatches(manifest, SEQ, 2, 0, 1)
    take(loader, 2)
    state = loader.state_dict()
    del state["shuffle"]  # written by the affine-shuffle loader
    with pytest.raises(ValueError, match="shuffle"):
        MixtureBatches(manifest, SEQ, 2, 0, 1).load_state_dict(state)


# ---------------------------------------------------------------- decontamination (scripts/data/decontam.py)
def _decontam():
    import importlib.util
    from pathlib import Path

    path = Path(__file__).resolve().parents[1] / "scripts" / "data" / "decontam.py"
    spec = importlib.util.spec_from_file_location("decontam", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def dc(tmp_path_factory):
    """decontam module + a tiny byte-level tokenizer: single characters plus a few merges."""
    D = _decontam()
    enc = {b: c for c, b in D._byte_decoder().items()}
    pieces = [chr(c) for c in range(32, 127)] + ["\n", " hel", "lo", "Hel", "\n\n", " the", ".\n\n"]
    vocab = {"".join(enc[b] for b in p.encode()): i for i, p in enumerate(pieces)}
    path = tmp_path_factory.mktemp("tok") / "tokenizer.json"
    path.write_text(json.dumps({"model": {"vocab": vocab}, "added_tokens": [{"id": EOS_ID, "content": "<eos>"}]}))
    by_piece = {p: i for i, p in enumerate(pieces)}

    def encode(text, merges=True):
        ids, i = [], 0
        while i < len(text):
            for size in (4, 3, 2, 1):
                piece = text[i:i + size]
                if (merges or size == 1) and piece in by_piece:
                    ids.append(by_piece[piece])
                    i += size
                    break
        return np.array(ids, dtype=np.uint32)

    return D, D.token_tables(path), encode


EVAL_TEXT = ("Natalia sold clips to 48 of her friends in April and then she sold half as many "
             "clips in May so how many clips did Natalia sell altogether hello")
FILLER = " ".join(f"word{i}" for i in range(400))


def _grams(dc, text, merges=True):
    D, tables, encode = dc
    return D.ngrams(np.append(encode(text, merges), EOS_ID).astype(np.uint32), tables)[0]


def test_decontam_words_ignore_segmentation_case_and_spacing(dc):
    reference = _grams(dc, "Say hello to the world " + EVAL_TEXT)
    assert reference.size > 10
    assert np.array_equal(np.sort(reference), np.sort(_grams(dc, "Say hello to the world " + EVAL_TEXT, merges=False)))
    assert np.isin(_grams(dc, EVAL_TEXT), reference).all()
    shouted = _grams(dc, "(" + EVAL_TEXT.upper().replace(" ", "  ") + ")")
    assert np.isin(_grams(dc, EVAL_TEXT), shouted).all()


def test_decontam_removes_contaminated_documents(dc, tmp_path):
    D, tables, encode = dc
    docs = [
        "A clean document. " + FILLER,                                        # 0 kept
        "Intro paragraph about shopping.\n\n" + EVAL_TEXT + ".\n\n" + FILLER,  # 1 removed (own paragraph)
        "Mentions it in passing " + EVAL_TEXT + " " + FILLER,                 # 2 kept (< 50% of its paragraph)
        EVAL_TEXT,                                                            # 3 removed (starts right after EOS)
        FILLER,                                                               # 4 kept
    ]
    tokens = np.concatenate([np.append(encode(d), EOS_ID) for d in docs]).astype("<u4")
    shard = tmp_path / "src" / "part-001" / "000000.bin"
    shard.parent.mkdir(parents=True)
    tokens.tofile(shard)
    shard.with_suffix(".json").write_text(json.dumps({"tokens": int(tokens.size), "documents": len(docs)}))
    flat = dict(tables, flags=tables["flags"] & (D.START | D.LETTER))
    evals = np.unique(D.ngrams(np.append(encode(EVAL_TEXT), EOS_ID).astype(np.uint32), flat)[0])
    out = tmp_path / "decontam"
    out.mkdir()
    np.savez(out / "eval_ngrams.npz", hashes=evals, tasks=np.zeros(evals.size, np.int16), names=np.array(["gsm8k"]))
    evalset = D.EvalSet(out / "eval_ngrams.npz")
    for chunk in (D.CHUNK, 64):  # chunking at document boundaries does not change the result
        D.CHUNK = chunk
        scan = D.scan_shard(shard, tables, evalset)
        assert int(scan["docs"]) == 5 and set(scan["doc"].tolist()) == {1, 2, 3}
        drop, removed = D.decide({("src", "part-001", "000000"): scan}, {"src": 10**6}, evalset)
        assert drop.size == 0 and removed == {("src", "part-001", "000000"): {1: {"gsm8k"}, 3: {"gsm8k"}}}
    # Text in >= 0.5% (and >= 5) of a source's documents is boilerplate: ignored.
    common = tmp_path / "src" / "part-001" / "000001.bin"
    np.concatenate([np.append(encode(EVAL_TEXT), EOS_ID)] * 6).astype("<u4").tofile(common)
    drop, removed = D.decide({("src", "part-001", "000001"): D.scan_shard(common, tables, evalset)}, {"src": 100}, evalset)
    assert drop.size == evals.size and removed == {}
    lengths = [encode(d).size + 1 for d in docs]
    ends = np.cumsum(lengths).tolist()
    assert D.document_ranges(shard, [3, 1]) == [[ends[0], ends[1]], [ends[2], ends[3]]]
    common.write_bytes(b"")  # empty upstream file -> empty shard
    assert int(D.scan_shard(common, tables, evalset)["docs"]) == 0
    common.unlink()


def _exclusion_manifest(tmp_path, exclude):
    """One source, one shard of 0..999 (+EOS every 50): token value = position."""
    path = tmp_path / "x" / "part-000"
    path.mkdir(parents=True)
    tokens = np.arange(1000, dtype="<u4")
    tokens[49::50] = EOS_ID
    tokens.tofile(path / "000000.bin")
    (path / "000000.json").write_text(json.dumps({"tokens": 1000}))
    (tmp_path / "exclude.json").write_text(json.dumps({"x/part-000/000000": exclude}))
    return {"root": str(tmp_path), "sources": {"x": ["x/part-000"]}, "exclude": "exclude.json",
            "phases": [{"start_tokens": 0, "weights": {"x": 1}}]}


def test_excluded_documents_are_never_read(tmp_path):
    ranges = [[100, 150], [0, 50], [990, 1000], [432, 433]]
    loader = MixtureBatches(_exclusion_manifest(tmp_path, ranges), SEQ, 1, 0, 1, prefetch=0)
    raw = (1000 - 1) // SEQ
    seen = np.stack([loader.sequence(g) for g in range(loader.sources[0].windows)])
    banned = np.zeros(1000, bool)
    for a, b in ranges:
        banned[a:b] = True
    banned[49::50] = False  # EOS ids are not positions
    values = seen[seen != EOS_ID]
    assert not banned[values].any()
    # Only windows overlapping a range are dropped; every other window is read exactly once.
    overlap = {w for w in range(raw) for a, b in ranges if w * SEQ < b and w * SEQ + SEQ + 1 > a}
    assert loader.sources[0].windows == raw - len(overlap)
    assert len({int(r[0]) for r in seen}) == len(seen)
    # The removal list is part of the layout: a changed list is rejected on resume.
    state = loader.state_dict()
    state["consumed"] = {"x": 1}
    other = MixtureBatches(_exclusion_manifest(tmp_path / "o", ranges[:3] + [[500, 501]]), SEQ, 1, 0, 1)
    with pytest.raises(ValueError, match="parts changed"):
        other.load_state_dict(state)


def test_decontam_ignores_ngrams_without_letters(dc):
    numbers = " ".join(str(i) for i in range(1, 30))
    assert _grams(dc, numbers).size == 0
    assert _grams(dc, numbers + " and then the count stops here today").size > 0


def test_skip_continues_an_earlier_run(tmp_path):
    """A manifest ``skip`` makes a fresh run read exactly what an earlier run (same parts and
    seed) would have read next, and is pinned in the data state."""

    import numpy as np
    import pytest

    from ohara.pretrain.data import MixtureBatches

    root = tmp_path / "tokens"
    for name in ("a", "b"):
        part = root / name / "part-000"
        part.mkdir(parents=True)
        for i in range(3):
            tokens = np.arange(i * 10_000, i * 10_000 + 4096 * 40, dtype=np.uint32) + (0 if name == "a" else 7)
            tokens.tofile(part / f"{i:06d}.bin")
            (part / f"{i:06d}.json").write_text("{}")
    sources = {"a": ["a/part-000"], "b": ["b/part-000"]}
    phases = [{"start_tokens": 0, "weights": {"a": 0.5, "b": 0.5}}]
    first = MixtureBatches({"root": str(root), "sources": sources, "phases": phases}, 64, 2, 0, 1, prefetch=0)
    for _ in range(25):
        next(first)
    consumed = first.consumed()
    reads = {name: [first.sources[i].read(consumed[name] + j).tolist() for j in range(5)]
             for i, name in enumerate(first.names)}
    second = MixtureBatches({"root": str(root), "sources": sources, "phases": phases, "skip": consumed},
                            64, 2, 0, 1, prefetch=0)
    for i, name in enumerate(second.names):
        assert [second.sources[i].read(j).tolist() for j in range(5)] == reads[name]
    state = second.state_dict()
    assert state["skip"] == consumed
    third = MixtureBatches({"root": str(root), "sources": sources, "phases": phases}, 64, 2, 0, 1, prefetch=0)
    with pytest.raises(ValueError, match="skip"):
        third.load_state_dict(state)


def test_sources_can_be_appended_for_a_later_phase(tmp_path):
    """Mid-training adds new sources at a later phase: the restart accepts the appended source
    (weight 0 in started phases) and reproduces the same batches up to the new phase."""
    import numpy as np
    import pytest

    from ohara.pretrain.data import MixtureBatches

    root = tmp_path / "tokens"
    for name in ("a", "b", "c"):
        part = root / name / "part-000"
        part.mkdir(parents=True)
        for i in range(2):
            (np.arange(4096 * 30, dtype=np.uint32) + i * 100 + ord(name)).tofile(part / f"{i:06d}.bin")
            (part / f"{i:06d}.json").write_text("{}")
    base = {"root": str(root), "sources": {"a": ["a/part-000"], "b": ["b/part-000"]},
            "phases": [{"start_tokens": 0, "weights": {"a": 0.5, "b": 0.5}}]}
    first = MixtureBatches(base, 64, 2, 0, 1, prefetch=0)
    for _ in range(10):
        next(first)
    state = first.state_dict()
    expected = [[np.asarray(t).tolist() for t in next(first)] for _ in range(5)]
    grown = {"root": str(root), "sources": {"a": ["a/part-000"], "b": ["b/part-000"], "c": ["c/part-000"]},
             "phases": [{"start_tokens": 0, "weights": {"a": 0.5, "b": 0.5}},
                        {"start_tokens": 64 * 1024 * 1000, "weights": {"a": 0.3, "b": 0.3, "c": 0.4}}]}
    second = MixtureBatches(grown, 64, 2, 0, 1, prefetch=0)
    second.load_state_dict(state)
    assert [[np.asarray(t).tolist() for t in next(second)] for _ in range(5)] == expected
    inserted = dict(grown, sources={"c": ["c/part-000"], "a": ["a/part-000"], "b": ["b/part-000"]})
    with pytest.raises(ValueError, match="appended"):
        MixtureBatches(inserted, 64, 2, 0, 1, prefetch=0).load_state_dict(state)


def _loader_cfg(source, seq_len=SEQ, micro_batch=2, rank=0, world=1):
    from types import SimpleNamespace as NS

    cfg = NS(data=NS(source=source, seed=3, prefetch=0), batch=NS(seq_len=seq_len, micro_batch=micro_batch))
    mesh = NS(batch_rank=rank, dims=NS(batch=world))
    return NS(vocab_size=500), cfg, mesh


def test_make_loader_dispatch(manifest, tmp_path):
    """synthetic, a manifest (.json) and a single uint32 shard keep their loaders."""
    from ohara.pretrain.loader import SyntheticBatches, TokenBinBatches, make_loader

    path = tmp_path / "m.json"
    path.write_text(json.dumps(manifest))
    assert isinstance(make_loader(*_loader_cfg("synthetic")), SyntheticBatches)
    loader = make_loader(*_loader_cfg(str(path), rank=1, world=2))
    assert isinstance(loader, MixtureBatches)
    ref = MixtureBatches(manifest, SEQ, 2, 1, 2, seed=3, prefetch=0)
    assert all(torch.equal(x, y) for x, y in zip(loader.next_batch(), ref.next_batch()))
    shard = tmp_path / "a" / "part-000" / "000000.bin"
    assert isinstance(make_loader(*_loader_cfg(str(shard))), TokenBinBatches)
