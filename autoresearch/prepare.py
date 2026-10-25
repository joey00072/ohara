"""Fixed data, tokenizer, and evaluation for autoresearch. Do not modify.

Run once to download ClimbMix shards, train the tokenizer, and pre-tokenize:

    uv run python autoresearch/prepare.py

Then train.py imports the constants, the train-batch sampler, and
``evaluate_bpb`` from here. Everything that decides the score lives in this
file, so experiments in train.py stay comparable.
"""
from __future__ import annotations

import argparse
import math
import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

# -----------------------------------------------------------------------------
# Fixed constants. Changing any of these makes results incomparable.

SEQ_LEN = 2048  # context length of every training and evaluation row
TIME_BUDGET = 300  # seconds of optimizer-step time per run, excluding warmup steps
EVAL_TOKENS = 20 * 2**19  # validation target tokens scored by evaluate_bpb (~10.5M)
VOCAB_SIZE = 8192  # tokenizer vocabulary, including the BOS token
BOS_TOKEN = "<|bos|>"

DATA_REPO = "karpathy/climbmix-400b-shuffle"
VAL_SHARD = 6542  # the last ClimbMix shard is held out for validation
DATA_DIR = Path(os.environ.get("AUTORESEARCH_DATA", Path(__file__).resolve().parents[1] / "data" / "autoresearch"))
TOKENIZER_PATH = DATA_DIR / "tokenizer.json"
TRAIN_BIN = DATA_DIR / "train.bin"
VAL_BIN = DATA_DIR / "val.bin"

# GPT-4 style pre-tokenization with numbers split into at most two digits.
SPLIT_PATTERN = (
    r"""'(?i:[sdmt]|ll|ve|re)|[^\r\n\p{L}\p{N}]?+\p{L}+|\p{N}{1,2}| ?[^\s\p{L}\p{N}]++[\r\n]*"""
    r"""|\s*[\r\n]|\s+(?!\S)|\s+"""
)

# -----------------------------------------------------------------------------
# Data preparation


def shard_name(index: int) -> str:
    return f"shard_{index:05d}.parquet"


def download_shards(indices: list[int], workers: int = 8) -> list[Path]:
    from huggingface_hub import hf_hub_download

    raw_dir = DATA_DIR / "raw"

    def fetch(index: int) -> Path:
        return Path(hf_hub_download(DATA_REPO, shard_name(index), repo_type="dataset", local_dir=raw_dir))

    with ThreadPoolExecutor(workers) as pool:
        return list(pool.map(fetch, indices))


def iter_documents(paths: list[Path], max_chars: int | None = None):
    import pyarrow.parquet as pq

    seen = 0
    for path in paths:
        for batch in pq.ParquetFile(path).iter_batches(columns=["text"], batch_size=1024):
            for text in batch.column(0).to_pylist():
                if not text:
                    continue
                yield text
                seen += len(text)
                if max_chars is not None and seen >= max_chars:
                    return


def train_tokenizer(paths: list[Path], max_chars: int, doc_cap: int = 10_000):
    from tokenizers import Regex, Tokenizer, decoders, models, pre_tokenizers, trainers

    tokenizer = Tokenizer(models.BPE(byte_fallback=False))
    tokenizer.pre_tokenizer = pre_tokenizers.Sequence([
        pre_tokenizers.Split(Regex(SPLIT_PATTERN), behavior="isolated"),
        pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=False),
    ])
    tokenizer.decoder = decoders.ByteLevel()
    trainer = trainers.BpeTrainer(
        vocab_size=VOCAB_SIZE,
        special_tokens=[BOS_TOKEN],
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
        show_progress=True,
    )
    texts = (text[:doc_cap] for text in iter_documents(paths, max_chars))
    tokenizer.train_from_iterator(texts, trainer)
    TOKENIZER_PATH.parent.mkdir(parents=True, exist_ok=True)
    tokenizer.save(str(TOKENIZER_PATH))


def load_tokenizer():
    from transformers import PreTrainedTokenizerFast

    if not TOKENIZER_PATH.exists():
        raise FileNotFoundError(f"{TOKENIZER_PATH} is missing; run autoresearch/prepare.py first")
    return PreTrainedTokenizerFast(tokenizer_file=str(TOKENIZER_PATH), bos_token=BOS_TOKEN)


def prepare(num_shards: int, tokenizer_chars: int) -> None:
    from ohara.tokenbin import write_token_bin

    train_indices = list(range(num_shards))
    print(f"downloading {num_shards} train shards + validation shard {VAL_SHARD} to {DATA_DIR}")
    train_paths = download_shards(train_indices)
    (val_path,) = download_shards([VAL_SHARD])

    if not TOKENIZER_PATH.exists():
        print(f"training a {VOCAB_SIZE}-token BPE tokenizer on {tokenizer_chars:,} characters")
        train_tokenizer(train_paths, tokenizer_chars)
    tokenizer = load_tokenizer()
    if len(tokenizer) != VOCAB_SIZE:
        raise RuntimeError(f"tokenizer has {len(tokenizer)} tokens, expected {VOCAB_SIZE}")

    for name, paths, path in (("val", [val_path], VAL_BIN), ("train", train_paths, TRAIN_BIN)):
        if path.exists() and path.with_suffix(".json").exists():
            print(f"reuse {path}")
            continue
        print(f"tokenizing {name} -> {path}")
        write_token_bin(iter_documents(paths), tokenizer, path)
    if read_tokens(VAL_BIN).size < EVAL_TOKENS + 1:
        raise RuntimeError("validation shard has fewer tokens than EVAL_TOKENS")
    print("done")


# -----------------------------------------------------------------------------
# Runtime helpers imported by train.py


def read_tokens(path: Path) -> np.ndarray:
    from ohara.tokenbin import read_token_bin_metadata

    metadata = read_token_bin_metadata(path)
    return np.memmap(path, dtype=np.dtype(str(metadata["dtype"])), mode="r")


def check_prepared() -> None:
    from ohara.tokenbin import tokenizer_fingerprint, read_token_bin_metadata

    fingerprint = tokenizer_fingerprint(load_tokenizer())
    for path in (TRAIN_BIN, VAL_BIN):
        if not path.exists():
            raise FileNotFoundError(f"{path} is missing; run autoresearch/prepare.py first")
        if read_token_bin_metadata(path)["tokenizer_fingerprint"] != fingerprint:
            raise ValueError(f"{path} was not built with {TOKENIZER_PATH}; re-run prepare.py")


class TrainBatches:
    """Sample random ``SEQ_LEN + 1`` windows from the training tokens.

    Windows start anywhere, so they may span document boundaries; every
    document starts with BOS, which marks the boundary for the model.
    """

    def __init__(self, batch_size: int, device: torch.device, seed: int = 0):
        self.tokens = read_tokens(TRAIN_BIN)
        self.batch_size = batch_size
        self.device = device
        self.rng = np.random.default_rng(seed)

    def __iter__(self):
        return self

    def __next__(self) -> tuple[torch.Tensor, torch.Tensor]:
        starts = self.rng.integers(0, len(self.tokens) - SEQ_LEN - 1, size=self.batch_size)
        rows = np.stack([self.tokens[start:start + SEQ_LEN + 1] for start in starts])
        batch = torch.from_numpy(rows.astype(np.int64))
        if self.device.type == "cuda":
            # A fresh pinned block per batch: the caching host allocator will not
            # reuse it until this asynchronous copy has finished.
            batch = batch.pin_memory().to(self.device, non_blocking=True)
        return batch[:, :-1], batch[:, 1:]


@torch.no_grad()
def check_causal(model: torch.nn.Module, device: torch.device) -> None:
    """Fail if any logit depends on a later input token."""
    generator = torch.Generator().manual_seed(0)
    idx = torch.randint(1, VOCAB_SIZE, (2, SEQ_LEN), generator=generator).to(device)
    changed = idx.clone()
    split = SEQ_LEN // 2
    changed[:, split:] = torch.randint(1, VOCAB_SIZE, (2, SEQ_LEN - split), generator=generator).to(device)
    with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
        before, after = model(idx)[:, :split].float(), model(changed)[:, :split].float()
    if not torch.allclose(before, after, atol=1e-2, rtol=1e-2):
        raise RuntimeError("model is not causal: earlier logits depend on later tokens")


@torch.no_grad()
def evaluate_bpb(model: torch.nn.Module, batch_size: int = 32) -> float:
    """Bits per byte over the first ``EVAL_TOKENS`` validation targets.

    ``model(idx)`` must return logits of shape ``(B, T, VOCAB_SIZE)``. The
    loss and byte counts are computed here, not by the model, and the BOS token
    counts zero bytes so it is excluded from both sums.
    """
    from ohara.tokenizer import get_token_bytes

    device = next(model.parameters()).device
    token_bytes = get_token_bytes(load_tokenizer(), device=device)
    tokens = torch.from_numpy(read_tokens(VAL_BIN)[:EVAL_TOKENS + 1].astype(np.int64))
    rows = EVAL_TOKENS // SEQ_LEN
    was_training = model.training
    model.eval()
    check_causal(model, device)
    total_nats = torch.zeros((), dtype=torch.float64, device=device)
    total_bytes = torch.zeros((), dtype=torch.int64, device=device)
    for start_row in range(0, rows, batch_size):
        count = min(batch_size, rows - start_row)
        flat = tokens[start_row * SEQ_LEN:(start_row + count) * SEQ_LEN + 1].to(device)
        inputs = flat[:-1].view(count, SEQ_LEN)
        targets = flat[1:].view(count, SEQ_LEN)
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
            logits = model(inputs)
        if logits.shape != (count, SEQ_LEN, VOCAB_SIZE):
            raise ValueError(f"model returned logits of shape {tuple(logits.shape)}")
        losses = F.cross_entropy(logits.float().flatten(0, 1), targets.flatten(), reduction="none")
        if not torch.isfinite(losses).all():
            model.train(was_training)
            return float("inf")
        num_bytes = token_bytes[targets.flatten()]
        total_nats += (losses * (num_bytes > 0)).sum()
        total_bytes += num_bytes.sum()
    model.train(was_training)
    return float(total_nats) / (math.log(2) * float(total_bytes))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--num-shards", type=int, default=12, help="ClimbMix train shards to download")
    parser.add_argument("--tokenizer-chars", type=int, default=1_000_000_000,
                        help="characters of training text used to fit the tokenizer")
    args = parser.parse_args()
    prepare(args.num_shards, args.tokenizer_chars)
