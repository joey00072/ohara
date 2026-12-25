"""HF config class for the ``ohara_hybrid`` export (``config.json`` = ``asdict(HybridConfig)``)."""

import copy

from transformers import PretrainedConfig


class OharaHybridConfig(PretrainedConfig):
    """Keeps the raw ohara config in ``ohara_config`` (the model rebuilds ``HybridConfig`` from it)
    and adds the standard attribute names vLLM reads. No ``sliding_window`` attribute: the window
    is per layer (S layers only), declared by the model's attention layers."""

    model_type = "ohara_hybrid"

    def __init__(self, **kwargs):
        raw = copy.deepcopy(kwargs.pop("ohara_config", None) or {k: v for k, v in kwargs.items()
                                                                 if not k.startswith("_")})
        layout = raw.get("layout", "")
        kwargs.setdefault("num_hidden_layers", len(layout))
        kwargs.setdefault("num_attention_heads", raw.get("num_heads", 1))
        kwargs.setdefault("num_key_value_heads", raw.get("global_kv_heads", 1))
        kwargs.setdefault("max_position_embeddings", raw.get("max_position_embeddings", 40960))
        kwargs.setdefault("tie_word_embeddings", False)
        kwargs.pop("top_k", None)  # the MoE top-k, not a sampling default; kept in ohara_config
        super().__init__(**kwargs)
        self.ohara_config = raw
        self.head_dim = raw.get("head_dim", 128)
