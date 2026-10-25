from __future__ import annotations

import os
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
from transformers import AutoTokenizer, PreTrainedTokenizerBase


LOCAL_TOKENIZER_FILES = (
    "tokenizer.json",
    "tokenizer_config.json",
    "special_tokens_map.json",
    "vocab.json",
    "merges.txt",
)


@dataclass
class TokenizerLoadResult:
    tokenizer: PreTrainedTokenizerBase
    source: str
    identifier: str


def _has_local_tokenizer(path: Path) -> bool:
    if not path.exists() or not path.is_dir():
        return False
    return any(path.joinpath(fname).exists() for fname in LOCAL_TOKENIZER_FILES)


def _load_hf_tokenizer(
    identifier: str,
    *,
    use_fast: bool = True,
    local_files_only: bool = False,
    cache_dir: str | Path | None = None,
    **kwargs: Any,
) -> PreTrainedTokenizerBase:
    tokenizer = AutoTokenizer.from_pretrained(
        identifier,
        use_fast=use_fast,
        local_files_only=local_files_only,
        cache_dir=cache_dir,
        **kwargs,
    )
    if tokenizer.pad_token_id is None and tokenizer.eos_token is not None:
        tokenizer.pad_token = tokenizer.eos_token
    if tokenizer.padding_side is None:
        tokenizer.padding_side = "right"
    return tokenizer


def load_tokenizer(
    *,
    hf_name: str | None = None,
    tokenizer_dir: str | Path = "./tokenizer",
    prefer_hf: bool = True,
    fallback_hf_name: str | None = None,
    use_fast: bool = True,
    local_files_only: bool = False,
    cache_dir: str | Path | None = None,
    **kwargs: Any,
) -> TokenizerLoadResult:
    """
    Load tokenizer with explicit priority order.

    Priority order:
    - prefer_hf=True:  HF -> local -> fallback HF
    - prefer_hf=False: local -> HF -> fallback HF
    """
    local_dir = Path(tokenizer_dir)
    has_local = _has_local_tokenizer(local_dir)

    attempts: list[tuple[str, str, bool]] = []
    if prefer_hf:
        if hf_name:
            attempts.append(("hf", hf_name, False))
        if has_local:
            attempts.append(("local", str(local_dir), True))
    else:
        if has_local:
            attempts.append(("local", str(local_dir), True))
        if hf_name:
            attempts.append(("hf", hf_name, False))

    if fallback_hf_name and fallback_hf_name not in {hf_name, None}:
        attempts.append(("fallback_hf", fallback_hf_name, False))

    errors: list[str] = []
    for source, identifier, local_only in attempts:
        try:
            tokenizer = _load_hf_tokenizer(
                identifier,
                use_fast=use_fast,
                local_files_only=local_only or local_files_only,
                cache_dir=cache_dir,
                **kwargs,
            )
            return TokenizerLoadResult(tokenizer=tokenizer, source=source, identifier=identifier)
        except Exception as exc:  # noqa: BLE001
            errors.append(f"{source}({identifier}): {type(exc).__name__}: {exc}")

    if not attempts:
        raise RuntimeError(
            "No tokenizer source configured. Pass `hf_name` or provide local tokenizer files in "
            f"`{local_dir}`."
        )
    raise RuntimeError("Failed to load tokenizer. " + " | ".join(errors))


def get_tokenizer(
    *,
    hf_name: str | None = None,
    tokenizer_dir: str | Path = "./tokenizer",
    prefer_hf: bool = True,
    fallback_hf_name: str | None = None,
    use_fast: bool = True,
    local_files_only: bool = False,
    cache_dir: str | Path | None = None,
    **kwargs: Any,
) -> PreTrainedTokenizerBase:
    result = load_tokenizer(
        hf_name=hf_name,
        tokenizer_dir=tokenizer_dir,
        prefer_hf=prefer_hf,
        fallback_hf_name=fallback_hf_name,
        use_fast=use_fast,
        local_files_only=local_files_only,
        cache_dir=cache_dir,
        **kwargs,
    )
    return result.tokenizer


def get_token_bytes(
    tokenizer: PreTrainedTokenizerBase,
    *,
    device: str | torch.device = "cpu",
    cache_path: str | Path | None = None,
    include_special: bool = False,
) -> torch.Tensor:
    """
    Build a token_id -> utf8 byte-length tensor.
    Special tokens are zeroed by default for BPB-style evaluation.
    """
    if cache_path is not None:
        cache_file = Path(cache_path)
        if cache_file.exists():
            with open(cache_file, "rb") as f:
                payload = torch.load(f, map_location="cpu", weights_only=True)
            if isinstance(payload, dict):
                token_bytes = payload.get("token_bytes")
                if not isinstance(token_bytes, torch.Tensor):
                    raise ValueError(f"invalid token-byte cache: {cache_file}")
                expected_identifier = str(getattr(tokenizer, "name_or_path", "unknown"))
                if payload.get("tokenizer") != expected_identifier:
                    raise ValueError(f"token-byte cache tokenizer mismatch: {cache_file}")
                if bool(payload.get("include_special")) != include_special:
                    raise ValueError(f"token-byte cache special-token mode mismatch: {cache_file}")
            elif isinstance(payload, torch.Tensor):
                # Backward compatibility with the original tensor-only cache.
                token_bytes = payload
            else:
                raise ValueError(f"invalid token-byte cache: {cache_file}")
            if token_bytes.ndim != 1 or token_bytes.numel() != len(tokenizer):
                raise ValueError(f"token-byte cache vocabulary mismatch: {cache_file}")
            if isinstance(payload, dict) and payload.get("byte_count_version") == 3:
                return token_bytes.to(device=device)

    vocab_size = len(tokenizer)
    special_ids = set(getattr(tokenizer, "all_special_ids", []) or [])
    token_bytes = torch.zeros(vocab_size, dtype=torch.int32, device="cpu")

    backend = getattr(tokenizer, "backend_tokenizer", None)
    decoder_state = backend.decoder.__getstate__() if backend is not None and backend.decoder else b"{}"
    decoder_config = json.loads(decoder_state)

    def has_bytelevel(value):
        if isinstance(value, dict):
            return value.get("type") == "ByteLevel" or any(has_bytelevel(v) for v in value.values())
        return isinstance(value, list) and any(has_bytelevel(v) for v in value)

    bytelevel = has_bytelevel(decoder_config) or hasattr(tokenizer, "byte_decoder")
    # SentencePiece-style vocabularies mark a word-initial space with U+2581.
    # Decoding a lone token strips that space, which would drop a byte per word.
    # Counting the marker instead adds at most the one dummy prefix per document.
    metaspace = not bytelevel and (
        "\u2581" in json.dumps(decoder_config, ensure_ascii=False) or hasattr(tokenizer, "sp_model")
    )
    added_ids = set(getattr(tokenizer, "get_added_vocab", dict)().values())
    for token_id in range(vocab_size):
        if not include_special and token_id in special_ids:
            continue
        if bytelevel and token_id not in added_ids and token_id not in special_ids:
            # ByteLevel's reversible alphabet maps one character to one byte,
            # even when this token is only a fragment of a UTF-8 character.
            token_bytes[token_id] = len(tokenizer.convert_ids_to_tokens(token_id))
        else:
            token = getattr(tokenizer, "convert_ids_to_tokens", lambda _: "")(token_id)
            if len(token) == 6 and token.startswith("<0x") and token.endswith(">"):
                token_bytes[token_id] = 1
            elif metaspace and token_id not in added_ids and token_id not in special_ids:
                token_bytes[token_id] = len(token.replace("\u2581", " ").encode("utf-8"))
            else:
                text = tokenizer.decode([token_id], skip_special_tokens=False)
                token_bytes[token_id] = len(text.encode("utf-8"))

    if cache_path is not None:
        cache_file = Path(cache_path)
        cache_file.parent.mkdir(parents=True, exist_ok=True)
        temporary = cache_file.with_name(f".{cache_file.name}.tmp-{os.getpid()}")
        try:
            with open(temporary, "wb") as f:
                torch.save(
                    {
                        "byte_count_version": 3,
                        "tokenizer": str(getattr(tokenizer, "name_or_path", "unknown")),
                        "include_special": include_special,
                        "token_bytes": token_bytes,
                    },
                    f,
                )
            os.replace(temporary, cache_file)
        finally:
            temporary.unlink(missing_ok=True)

    return token_bytes.to(device=device)


def tokenizer_info(tokenizer: PreTrainedTokenizerBase) -> dict[str, Any]:
    return {
        "name_or_path": getattr(tokenizer, "name_or_path", "unknown"),
        "vocab_size": len(tokenizer),
        "pad_token_id": tokenizer.pad_token_id,
        "eos_token_id": tokenizer.eos_token_id,
        "bos_token_id": tokenizer.bos_token_id,
        "special_tokens": list(getattr(tokenizer, "all_special_tokens", []) or []),
    }
