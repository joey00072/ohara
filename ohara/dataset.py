from __future__ import annotations


from datasets import load_from_disk, load_dataset, IterableDataset as HFIterableDataset
from datasets.distributed import split_dataset_by_node

import torch
import torch.nn.functional as F
from torch.utils.data import IterableDataset, get_worker_info
import torch.distributed as dist
from pathlib import Path

import requests
import random
import copy

from transformers import PreTrainedTokenizerBase

from ohara.tokenizer import load_tokenizer, TokenizerLoadResult
from ohara.data_parallel import DataParallelIterableDataset

PATH = Path("./data")
# "google/byt5-small"
# "NeelNanda/gpt-neox-tokenizer-digits"


def _resolve_tokenizer(
    tokenizer: PreTrainedTokenizerBase | str | None,
    *,
    cache_dir: str | Path | None = None,
) -> PreTrainedTokenizerBase:
    if tokenizer is None:
        tokenizer = "NeelNanda/gpt-neox-tokenizer-digits"
    if isinstance(tokenizer, str):
        result: TokenizerLoadResult = load_tokenizer(
            hf_name=tokenizer,
            prefer_hf=True,
            cache_dir=cache_dir,
            use_fast=True,
        )
        tokenizer = result.tokenizer
    if tokenizer.pad_token_id is None and tokenizer.eos_token_id is not None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"
    return tokenizer


def get_tokenizer(
    tokenizer: PreTrainedTokenizerBase | str | None = None,
    *,
    cache_dir: str | Path | None = None,
) -> PreTrainedTokenizerBase:
    """Backward-compatible tokenizer loader used by older scripts."""
    return _resolve_tokenizer(tokenizer, cache_dir=cache_dir)


class PreTokenizedDataset(DataParallelIterableDataset, IterableDataset):
    def __init__(
        self,
        dataset_name: str = "JeanKaddour/minipile",
        tokenizer: PreTrainedTokenizerBase | str | None = None,
        split: str = "train",
        path: Path = PATH,
        microbatch_size: int = 32,
        min_length: int = 512,
        max_length: int = 2048,
        hf=False,
        cache_dir=None,
        data_rank: int | None = None,
        data_world_size: int | None = None,
    ):
        if (data_rank is None) != (data_world_size is None):
            raise ValueError("data_rank and data_world_size must be provided together")
        if data_world_size is not None and data_world_size < 1:
            raise ValueError("data_world_size must be at least 1")
        if data_rank is not None and not 0 <= data_rank < data_world_size:
            raise ValueError("data_rank must be between 0 and data_world_size - 1")
        self.tokenizer = _resolve_tokenizer(tokenizer, cache_dir=cache_dir)
        self.length = len(self.tokenizer)
        self.PAD = self.tokenizer.pad_token_id
        if self.PAD is None:
            raise ValueError("tokenizer must define a PAD or EOS token")

        self.microbatch_size = microbatch_size
        self.vocab_size = len(self.tokenizer)
        self.min_length = min_length
        self.max_length = max_length + 1
        self.cache_dir = cache_dir
        self.dataset_name = dataset_name
        self.data_rank = data_rank
        self.data_world_size = data_world_size

        fpath = path
        if path == PATH:
            fpath = str(
                f"{self.dataset_name.replace('/','-')}--{self.tokenizer.name_or_path.replace('/','-')}"
            )
            fpath = str(path.joinpath(fpath).joinpath(split))
        if hf:
            self.ds = load_dataset(dataset_name)[split]
        else:
            self.ds = load_from_disk(fpath)
        if len(self.ds) == 0:
            raise ValueError(f"dataset split is empty: {fpath}")

    def __iter__(self) -> torch.Tensor:
        self._mark_iterator_started()
        worker = get_worker_info()
        worker_id = worker.id if worker is not None else 0
        num_workers = worker.num_workers if worker is not None else 1
        rank = getattr(self, "data_rank", None)
        world_size = getattr(self, "data_world_size", None)
        if rank is None or world_size is None:
            distributed = dist.is_available() and dist.is_initialized()
            rank = dist.get_rank() if distributed else 0
            world_size = dist.get_world_size() if distributed else 1
        shard_id = rank * num_workers + worker_id
        num_shards = world_size * num_workers

        if len(self.ds) < num_shards:
            raise ValueError(f"dataset has {len(self.ds)} rows for {num_shards} rank/worker shards")
        while True:
            for index in range(shard_id, len(self.ds), num_shards):
                x = torch.tensor(self.ds[index]["input_ids"], dtype=torch.long)
                if x.shape[0] > self.max_length:
                    x = x[: self.max_length]
                valid_length = x.shape[0]
                x = F.pad(x, (0, self.max_length - x.shape[0]), "constant", value=self.PAD)
                targets = x[1:].clone()
                targets[max(valid_length - 1, 0):] = -1
                yield x[:-1], targets


class StreamingTextDataset(DataParallelIterableDataset, IterableDataset):
    """Tokenize and greedily pack a streaming Hugging Face text dataset."""

    def __init__(
        self,
        dataset_name: str,
        tokenizer: PreTrainedTokenizerBase | str,
        *,
        split: str,
        max_length: int,
        name: str | None = None,
        revision: str | None = None,
        text_column: str = "text",
        shuffle: bool = False,
        shuffle_buffer_size: int = 1_000,
        seed: int = 42,
        cache_dir: str | Path | None = None,
        data_rank: int | None = None,
        data_world_size: int | None = None,
        start_block: int = 0,
    ) -> None:
        super().__init__()
        if max_length < 2:
            raise ValueError("max_length must be at least 2")
        if shuffle_buffer_size < 1:
            raise ValueError("shuffle_buffer_size must be at least 1")
        if (data_rank is None) != (data_world_size is None):
            raise ValueError("data_rank and data_world_size must be provided together")
        if data_world_size is not None and data_world_size < 1:
            raise ValueError("data_world_size must be at least 1")
        if data_rank is not None and not 0 <= data_rank < data_world_size:
            raise ValueError("data_rank must be between 0 and data_world_size - 1")
        if start_block < 0:
            raise ValueError("start_block cannot be negative")
        self.dataset_name = dataset_name
        self.name = name
        self.revision = revision
        self.split = split
        self.max_length = max_length
        self.text_column = text_column
        self.shuffle = shuffle
        self.shuffle_buffer_size = shuffle_buffer_size
        self.seed = seed
        self.cache_dir = cache_dir
        self.data_rank = data_rank
        self.data_world_size = data_world_size
        self.start_block = start_block
        self.tokenizer = _resolve_tokenizer(tokenizer, cache_dir=cache_dir)
        self.boundary_token_id = self.tokenizer.bos_token_id
        if self.boundary_token_id is None:
            self.boundary_token_id = self.tokenizer.eos_token_id
        if self.boundary_token_id is None:
            raise ValueError("tokenizer must define a BOS or EOS token for document boundaries")

    def _load_stream(self):
        local_path = Path(self.dataset_name).expanduser()
        if local_path.exists():
            builders = {
                ".txt": "text",
                ".jsonl": "json",
                ".json": "json",
                ".parquet": "parquet",
            }
            if local_path.is_file():
                suffix = local_path.suffix.lower()
                if suffix not in builders:
                    raise ValueError(f"unsupported local dataset file: {local_path}")
                data_files = {self.split: str(local_path)}
                builder = builders[suffix]
            else:
                matches = []
                builder = None
                for suffix, candidate_builder in builders.items():
                    candidates = sorted(
                        path for path in local_path.glob(f"{self.split}*{suffix}")
                        if not (suffix == ".json" and (
                            path.with_suffix(".bin").exists() or path.name.endswith(".bin.json")
                        ))
                    )
                    if candidates:
                        matches = candidates
                        builder = candidate_builder
                        break
                if not matches or builder is None:
                    raise FileNotFoundError(
                        f"no {self.split!r} text, JSONL, JSON, or Parquet files in {local_path}"
                    )
                data_files = {self.split: [str(path) for path in matches]}
            self._source_files = data_files[self.split]
            if isinstance(self._source_files, str):
                self._source_files = [self._source_files]
            return load_dataset(
                builder,
                data_files=data_files,
                split=self.split,
                streaming=True,
                cache_dir=self.cache_dir,
            )

        kwargs = {
            "path": self.dataset_name,
            "split": self.split,
            "streaming": True,
            "cache_dir": self.cache_dir,
        }
        if self.name is not None:
            kwargs["name"] = self.name
        if self.revision is not None:
            kwargs["revision"] = self.revision
        return load_dataset(**kwargs)

    def __iter__(self):
        self._mark_iterator_started()
        worker = get_worker_info()
        worker_id = worker.id if worker is not None else 0
        num_workers = worker.num_workers if worker is not None else 1
        distributed = dist.is_available() and dist.is_initialized()
        rank = self.data_rank
        world_size = self.data_world_size
        if rank is None or world_size is None:
            rank = dist.get_rank() if distributed else 0
            world_size = dist.get_world_size() if distributed else 1
        shard_id = rank * num_workers + worker_id
        num_shards = world_size * num_workers

        base_stream = self._load_stream()
        if isinstance(base_stream, HFIterableDataset):
            # HF owns worker sharding; applying it again drops documents.
            base_stream = split_dataset_by_node(base_stream, rank=rank, world_size=world_size)
            shard_id, num_shards = 0, 1
        self._source_checkpointable = hasattr(base_stream, "state_dict") and hasattr(base_stream, "load_state_dict")
        pristine_stream = copy.deepcopy(base_stream)
        restored = copy.deepcopy(getattr(self, "_resume_state", None))
        epoch = restored["epoch"] if restored else 0
        token_buffer = restored["token_buffer"] if restored else []
        buffer_start = restored.get("buffer_start", 0) if restored else 0
        rng = random.Random(self.seed + epoch)
        shuffle_buffer = restored["shuffle_buffer"] if restored else []
        if restored:
            rng.setstate(restored["rng_state"])
            if not hasattr(base_stream, "load_state_dict"):
                raise ValueError("stream source cannot restore iterator state")
            if hasattr(base_stream, "set_epoch"):
                base_stream.set_epoch(epoch)
            base_stream.load_state_dict(restored["source"])
        blocks_to_skip = self.start_block if restored is None else 0
        block_size = self.max_length + 1
        while True:
            source_iter = iter(base_stream)
            # HF applies load_state_dict lazily on the first read. A checkpoint
            # while draining packed leftovers must retain the restored cursor.
            source_state = restored["source"] if restored else None
            source_done = restored["source_done"] if restored else False
            yielded_document = restored["yielded_document"] if restored else False
            document_index = restored["document_index"] if restored else 0
            restored = None
            while True:
                # Packing leftovers are consumed before advancing the source. The
                # source cursor already includes the document that produced them.
                while len(token_buffer) - buffer_start >= block_size:
                    block = torch.tensor(token_buffer[buffer_start:buffer_start + block_size], dtype=torch.long)
                    buffer_start += block_size
                    if hasattr(base_stream, "state_dict"):
                        if source_state is None:
                            source_state = copy.deepcopy(base_stream.state_dict())
                        self._iterator_state = {
                            "version": 1, "epoch": epoch,
                            "source": source_state,
                            "source_done": source_done, "document_index": document_index,
                            "yielded_document": yielded_document,
                            "token_buffer": token_buffer, "buffer_start": buffer_start,
                            "shuffle_buffer": shuffle_buffer,
                            "rng_state": rng.getstate(),
                        }
                    if blocks_to_skip:
                        blocks_to_skip -= 1
                    else:
                        yield block[:-1], block[1:]
                if buffer_start:
                    token_buffer = token_buffer[buffer_start:]
                    buffer_start = 0
                # Own the shuffle buffer: HF's shuffle state excludes buffered
                # examples, so using it would silently lose data on restoration.
                capacity = self.shuffle_buffer_size if self.shuffle else 1
                while not source_done and len(shuffle_buffer) < capacity:
                    try:
                        row = next(source_iter)
                    except StopIteration:
                        source_done = True
                        break
                    source_state = None
                    selected = document_index % num_shards == shard_id
                    document_index += 1
                    if selected:
                        shuffle_buffer.append(row)
                if not shuffle_buffer:
                    break
                index = rng.randrange(len(shuffle_buffer)) if self.shuffle else 0
                row = shuffle_buffer.pop(index)
                if self.text_column not in row:
                    raise KeyError(f"dataset row does not contain text column {self.text_column!r}")
                text = row[self.text_column]
                if not isinstance(text, str) or not text:
                    continue
                yielded_document = True
                token_buffer.append(self.boundary_token_id)
                token_buffer.extend(self.tokenizer.encode(text, add_special_tokens=False))
            if not yielded_document:
                if worker is not None:
                    return
                raise RuntimeError(
                    f"no usable documents found in {self.dataset_name!r} split {self.split!r}"
                )
            epoch += 1
            rng = random.Random(self.seed + epoch)
            base_stream = copy.deepcopy(pristine_stream)
            if hasattr(base_stream, "set_epoch"):
                base_stream.set_epoch(epoch)

    def state_dict(self) -> dict:
        if getattr(self, "_source_checkpointable", True) is False:
            raise ValueError("stream source does not support checkpointable iterator state")
        if not hasattr(self, "_iterator_state"):
            return {"version": 1, "unstarted": True, "start_block": self.start_block}
        return copy.deepcopy(self._iterator_state)

    def load_state_dict(self, state: dict) -> None:
        if state.get("version") != 1:
            raise ValueError("unsupported streaming cursor version")
        if state.get("unstarted"):
            self.__dict__.pop("_resume_state", None)
            self.__dict__.pop("_iterator_state", None)
            self.__dict__.pop("_ohara_iterator_started", None)
            self.start_block = state.get("start_block", 0)
            return
        self._ohara_iterator_started = True
        self._resume_state = copy.deepcopy(state)
        self._iterator_state = copy.deepcopy(state)


class TinyShakespeareDataset(DataParallelIterableDataset, IterableDataset):
    def __init__(
        self,
        tokenizer: PreTrainedTokenizerBase | str | None = None,
        path: Path = PATH,
        min_length: int = 512,
        max_length: int = 512,
        cache_dir=None,
        seed: int = 42,
        data_rank: int | None = None,
        data_world_size: int | None = None,
    ):
        if (data_rank is None) != (data_world_size is None):
            raise ValueError("data_rank and data_world_size must be provided together")
        if data_world_size is not None and data_world_size < 1:
            raise ValueError("data_world_size must be at least 1")
        if data_rank is not None and not 0 <= data_rank < data_world_size:
            raise ValueError("data_rank must be between 0 and data_world_size - 1")
        self.seed = seed
        self.data_rank = data_rank
        self.data_world_size = data_world_size
        self.tokenizer = _resolve_tokenizer(tokenizer, cache_dir=cache_dir)
        self.length = len(self.tokenizer)
        self.PAD = self.tokenizer.pad_token_id

        self.vocab_size = len(self.tokenizer)
        self.min_length = min_length
        self.max_length = max_length
        self.cache_dir = cache_dir
        self.dataset_name = "tinyshakespeare"

        self.data_path = path.joinpath(self.dataset_name + ".txt")

        try:
            with open(self.data_path) as f:
                self.data = torch.tensor(self.tokenizer.encode(f.read()), dtype=torch.long)
        except FileNotFoundError:
            self.download_data()
            with open(self.data_path) as f:
                self.data = torch.tensor(self.tokenizer.encode(f.read()), dtype=torch.long)

        self.length = len(self.data)

    def __iter__(self) -> torch.Tensor:
        self._mark_iterator_started()
        rank = self.data_rank
        if rank is None:
            distributed = dist.is_available() and dist.is_initialized()
            rank = dist.get_rank() if distributed else 0
        worker = get_worker_info()
        worker_id = worker.id if worker is not None else 0
        num_workers = worker.num_workers if worker is not None else 1
        rng = random.Random(self.seed + rank * num_workers + worker_id)
        while True:
            idx = rng.randint(0, (self.length - self.max_length - 1))
            x = self.data[idx : idx + self.max_length + 1]
            yield x[:-1][: self.max_length], x[1:][: self.max_length]

    def download_data(self):
        url = "https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt"
        response = requests.get(url)
        self.data_path.parent.mkdir(parents=True, exist_ok=True)
        if response.status_code == 200:
            with open(self.data_path, "w", encoding="utf-8") as file:
                file.write(response.text)
        else:
            raise Exception(f"Failed to download data. Status code: {response.status_code}")
