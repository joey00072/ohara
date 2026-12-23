"""PyTorch language models and training tools, imported on first use."""

from __future__ import annotations

import importlib
from typing import TYPE_CHECKING

_EXPORTS = {
    "Backend": "ohara.runtime",
    "ChatEngine": "ohara.chat_engine",
    "Config": "ohara.models.llama",
    "ConversationDataset": "ohara.sft",
    "CosineScheduler": "ohara.lr_scheduler",
    "DistributedConfig": "ohara.runtime",
    "EngineConfig": "ohara.runtime",
    "Llama": "ohara.models.llama",
    "Qwen3": "ohara.models.qwen3",
    "Qwen3Config": "ohara.models.qwen3",
    "OharaEngine": "ohara.runtime",
    "ParallelConfig": "ohara.runtime",
    "PipelinePlan": "ohara.runtime",
    "PipelineScheduleType": "ohara.runtime",
    "PipelineStageSpec": "ohara.runtime",
    "PreTokenizedDataset": "ohara.dataset",
    "PrecisionConfig": "ohara.runtime",
    "PrecisionMode": "ohara.runtime",
    "ReduceType": "ohara.runtime",
    "SamplingConfig": "ohara.chat_engine",
    "Scheduler": "ohara.lr_scheduler",
    "StrategyType": "ohara.runtime",
    "StreamingTextDataset": "ohara.dataset",
    "TensorParallelPlan": "ohara.runtime",
    "TensorParallelRule": "ohara.runtime",
    "TensorParallelStyle": "ohara.runtime",
    "TinyShakespeareDataset": "ohara.dataset",
    "Trainer": "ohara.trainer",
    "load_chat_tokenizer": "ohara.chat",
    "render_conversation": "ohara.chat",
}

__all__ = list(_EXPORTS)


def __getattr__(name: str):
    try:
        module = _EXPORTS[name]
    except KeyError:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}") from None
    value = getattr(importlib.import_module(module), name)
    globals()[name] = value  # cache so later lookups skip this path
    return value


def __dir__() -> list[str]:
    return __all__


if TYPE_CHECKING:  # let type checkers and IDEs see the real symbols
    from .chat import load_chat_tokenizer, render_conversation
    from .chat_engine import ChatEngine, SamplingConfig
    from .dataset import PreTokenizedDataset, StreamingTextDataset, TinyShakespeareDataset
    from .lr_scheduler import CosineScheduler, Scheduler
    from .sft import ConversationDataset
    from .models.llama import Config, Llama
    from .models.qwen3 import Qwen3, Qwen3Config
    from .runtime import (
        Backend,
        DistributedConfig,
        EngineConfig,
        OharaEngine,
        ParallelConfig,
        PipelinePlan,
        PipelineScheduleType,
        PipelineStageSpec,
        PrecisionConfig,
        PrecisionMode,
        ReduceType,
        StrategyType,
        TensorParallelPlan,
        TensorParallelRule,
        TensorParallelStyle,
    )
    from .trainer import Trainer
