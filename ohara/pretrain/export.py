"""Export hybrid checkpoints as self-contained Hugging Face folders, and optionally push them.

    state = model_state_from_checkpoint("ckpt/step_0010000", cfg)   # DCP dir or torch file
    export_hf(state, cfg, "export/step_0010000", tokenizer="Qwen/Qwen3-0.6B", info={"step": 10000})
    model = load_hf("export/step_0010000", device="cuda")            # back into HybridCED

A folder holds sharded safetensors (bf16 by default; ``router_bias`` stays FP32 because
rounding it changes which experts win), ``config.json`` (the ``Config`` dataclass plus
``info``), the tokenizer files and a model card. The weights are ohara-native: load them
with ``load_hf``, not ``transformers.AutoModel``. Routed experts are always written split
(``w_gate`` / ``w_up`` (E, d, h), i.e. HF ``gate_proj = w13[..., 0::2].mT``), whatever
``expert_layout`` the model trained with; loading converts to the config's layout.

Pushing is opt-in (``PushConfig.repo_id``), private by default and never includes the full
training state unless ``artifacts="full"``. ``record_checkpoint`` appends to the manifest
the eval node watches (scripts/eval/watch.py).
"""

from __future__ import annotations

import json
import os
import time
from dataclasses import asdict, dataclass, fields
from pathlib import Path

import torch
from huggingface_hub import save_torch_state_dict
from safetensors.torch import load_file

from ohara.models.hybrid import Config, HybridCED
from ohara.modules.moe_grouped import convert_expert_layout

KEEP_FP32 = ("router_bias",)
WRAPPERS = {"_orig_mod", "module", "_checkpoint_wrapped_module", "_fsdp_wrapped_module"}  # compile/DDP/AC/FSDP1
TRANSIENT = ("expert_counts",)
MANIFEST = "manifest.jsonl"


def clean_state_dict(state):
    """Strip compile/DDP prefixes and gather DTensors into plain CPU tensors."""
    cleaned = {}
    for key, value in state.items():
        if not isinstance(value, torch.Tensor):
            continue
        key = _strip(key)
        if hasattr(value, "full_tensor"):
            value = value.full_tensor()
        cleaned[key] = value.detach().cpu()
    return cleaned


def _meta_model(cfg):
    with torch.device("meta"):
        return HybridCED(cfg)


def _strip(name):
    return ".".join(part for part in name.split(".") if part not in WRAPPERS)


def convert_experts(state, layout):
    """Rewrite every routed-expert stack in a model state dict to ``layout`` ("split" or "w13")."""
    for key in [k for k in state if k.endswith((".w13", ".w_gate"))]:
        if key in state:
            convert_expert_layout(state, layout, key.rsplit(".", 1)[0] + ".")
    return state


def model_state_from_checkpoint(path, cfg, *, key="model"):
    """Read only the model weights from a DCP directory or a ``torch.save`` file.

    ``key`` is the (dotted) location of the model state inside the saved dict, e.g.
    ``"model"`` for ``dcp.save({"model": ..., "optim": ...})`` or W3's flat ``model.<name>``
    keys. Optimizer state is never read. DCP stores every tensor by its global shape, so a
    checkpoint saved under any mesh (EP/FSDP/TP DTensor shards, row-sharded tables) is read
    back as full tensors in one process, in the dtype it was saved in.
    """
    path = Path(path)
    if path.is_dir():
        import torch.distributed.checkpoint as dcp
        from torch.distributed.checkpoint import FileSystemReader

        stored = FileSystemReader(str(path)).read_metadata().state_dict_metadata
        prefix = f"{key}." if key else ""
        found = {_strip(fqn[len(prefix):]): (fqn, meta) for fqn, meta in stored.items()
                 if fqn.startswith(prefix) and hasattr(meta, "size")}
        expected = _meta_model(cfg).state_dict()
        # Either expert layout loads: stored names decide what is read, cfg's layout what is returned.
        stored_layout = "w13" if any(name.endswith(".w13") for name in found) else "split"
        expected = convert_experts(_shapes(expected), stored_layout)
        template, state = {}, {}
        for name, reference in expected.items():
            if name not in found:
                if name.endswith(TRANSIENT):  # MoE counters: not needed for inference.
                    state[name] = torch.zeros(reference.shape, dtype=reference.dtype)
                continue
            fqn, meta = found[name]
            if tuple(meta.size) != tuple(reference.shape):
                raise ValueError(f"{name}: checkpoint shape {tuple(meta.size)} != model {tuple(reference.shape)}")
            template[fqn] = state[name] = torch.empty(meta.size, dtype=meta.properties.dtype)
        if missing := set(expected) - set(state):
            raise KeyError(f"{path} lacks {len(missing)} model tensors under {key!r}, e.g. {sorted(missing)[:3]}")
        dcp.load(template, checkpoint_id=str(path), no_dist=True)
        return convert_experts(state, cfg.expert_layout)
    payload = torch.load(path, map_location="cpu", weights_only=False, mmap=True)
    for part in key.split(".") if key else []:
        payload = payload[part] if isinstance(payload, dict) and part in payload else payload
    return convert_experts(clean_state_dict(payload), cfg.expert_layout)


def _shapes(state):
    return {name: torch.empty(value.shape, dtype=value.dtype, device="meta") for name, value in state.items()}


def config_dict(cfg):
    values = asdict(cfg)
    values["ngram_layers"] = list(values["ngram_layers"])
    return values


def config_from_dict(values):
    names = {f.name for f in fields(Config)}
    return Config(**{k: v for k, v in values.items() if k in names})


def read_config(path):
    """A Config from a JSON file, or from the ``config`` event of a training ``metrics.jsonl``."""
    path = Path(path)
    if path.suffix == ".jsonl":
        for line in path.read_text().splitlines():
            record = json.loads(line)
            if record.get("event") == "config":
                return config_from_dict(record["model"])
        raise ValueError(f"no config event in {path}")
    return config_from_dict(json.loads(path.read_text()))


def export_hf(state, cfg, out_dir, *, tokenizer=None, dtype=torch.bfloat16, max_shard_size="5GB",
              info=None):
    """Write ``state`` (a HybridCED state_dict) and ``cfg`` as a loadable folder; returns its path."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    state = convert_experts(clean_state_dict(state), "split")
    expected = set(convert_experts(_shapes(_meta_model(cfg).state_dict()), "split"))
    if missing := expected - set(state):
        raise KeyError(f"state is missing {len(missing)} keys, e.g. {sorted(missing)[:3]}")
    tensors = {}
    for name in sorted(expected):
        value = state[name]
        if dtype is not None and value.is_floating_point() and not name.endswith(KEEP_FP32):
            value = value.to(dtype)
        tensors[name] = value.contiguous()
    save_torch_state_dict(tensors, out, max_shard_size=max_shard_size, metadata={"format": "pt"})
    info = dict(info or {})
    payload = {"architectures": ["HybridCED"], "model_type": "ohara_hybrid",
               "ohara_class": "ohara.models.hybrid.HybridCED",
               "torch_dtype": str(dtype).removeprefix("torch.") if dtype else "float32",
               **config_dict(cfg), "ohara_info": info}
    (out / "config.json").write_text(json.dumps(payload, indent=2) + "\n")
    if tokenizer is not None:
        if isinstance(tokenizer, (str, Path)):
            from transformers import AutoTokenizer

            tokenizer = AutoTokenizer.from_pretrained(str(tokenizer))
        tokenizer.save_pretrained(out)
    (out / "README.md").write_text(model_card(cfg, tensors, info))
    return out


def _rope_note(cfg):
    long = getattr(cfg, "long_rope_theta", 0.0)
    if not long:
        return ""
    return (f" RoPE: base {cfg.rope_theta:g} on the S (sliding-window) layers and {long:g} on the F/G/P layers"
            f" (ABF, `long_rope_theta` in config.json); load it with ohara code that has"
            f" `HybridConfig.long_rope_theta`, since older code drops the field and runs the wrong RoPE.")


def model_card(cfg, tensors, info):
    params = sum(t.numel() for t in tensors.values())
    facts = "\n".join(f"| {k} | {v} |" for k, v in info.items())
    return f"""---
library_name: ohara
tags: [ohara, hybrid, moe, pretraining-checkpoint]
---

# ohara HybridCED checkpoint

Intermediate pretraining checkpoint of the ohara hybrid causal encoder-decoder
(SWA + KV-bridged global + token-sparse attention, mHC residual, n-gram memory, MoE).
Not instruction tuned.{_rope_note(cfg)} {params / 1e9:.2f}B stored parameters,
layout `{cfg.layout}` ({cfg.encoder_layers} encoder layers), hidden {cfg.hidden_size},
{cfg.num_experts} experts top-{cfg.top_k}, vocab {cfg.vocab_size}.

| field | value |
|---|---|
{facts}

```python
from ohara.pretrain.export import load_hf
model = load_hf("<this folder or a snapshot_download of the repo>", device="cuda")
```
"""


def load_hf(path, *, device="cpu", dtype=None):
    """Load an exported folder into ``HybridCED`` in eval mode (``dtype=None`` keeps stored dtypes)."""
    path = Path(path)
    cfg = config_from_dict(json.loads((path / "config.json").read_text()))
    index = path / "model.safetensors.index.json"
    files = (sorted(set(json.loads(index.read_text())["weight_map"].values())) if index.exists()
             else ["model.safetensors"])
    state = {k: v for name in files for k, v in load_file(path / name).items()}
    model = _meta_model(cfg)
    model.load_state_dict(state, strict=True, assign=True)
    for module in model.modules():  # Transient MoE statistics are not exported.
        if "expert_counts" in module._buffers:
            module.expert_counts = torch.zeros(module.num_experts, dtype=torch.long)
            module.qb_samples = torch.empty(0, module.num_experts)
    if dtype is not None:
        model.to(dtype)
    return model.to(device).eval()


@torch.no_grad()
def max_logit_difference(model, other, tokens):
    return (model(tokens).logits.float() - other(tokens).logits.float()).abs().max().item()


# -- manifest the eval node watches ---------------------------------------------------------


def save_run_config(root, cfg, **extra):
    """Write ``root/config.json`` once per run so exporters can rebuild the model."""
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    (root / "config.json").write_text(json.dumps(config_dict(cfg) | extra, indent=2) + "\n")


def record_checkpoint(root, step, path, *, tokens=None, kind="periodic", **extra):
    """Append a finished checkpoint to ``root/manifest.jsonl``. Call on rank 0 after the save completes.

    ``kind``: "periodic", "milestone", "pre_decay", "ema" or "final".
    """
    entry = {"step": int(step), "path": str(path), "tokens": tokens, "kind": kind,
             "time": time.time(), **extra}
    with open(Path(root) / MANIFEST, "a") as f:
        f.write(json.dumps(entry) + "\n")
        f.flush()
        os.fsync(f.fileno())
    return entry


def read_manifest(root):
    path = Path(root) / MANIFEST
    if not path.exists():
        return []
    entries = []
    for line in path.read_text().splitlines():
        try:
            entries.append(json.loads(line))
        except json.JSONDecodeError:  # A line still being written.
            continue
    return entries


# -- Hugging Face push ------------------------------------------------------------------------


@dataclass
class PushConfig:
    """When and what to push. ``repo_id=None`` disables pushing entirely.

    ``fractions`` of the stage's total steps (plus ``extra_steps``, e.g. the step before decay)
    are milestones. Each milestone is uploaded to ``main`` and tagged by a ``step-NNNNNNN``
    branch; only the newest ``keep_last`` branches are kept (0 keeps all). ``artifacts``:
    "weights" (bf16 safetensors export) or "full" (also the DCP training state; large).
    """

    repo_id: str | None = None
    private: bool = True
    fractions: tuple = (0.25, 0.5, 0.75, 1.0)
    extra_steps: tuple = ()
    artifacts: str = "weights"
    keep_last: int = 2
    attempts: int = 5
    token: str | None = None

    def __post_init__(self):
        if self.artifacts not in {"weights", "full"}:
            raise ValueError("artifacts must be weights or full")
        if any(not 0 < f <= 1 for f in self.fractions):
            raise ValueError("fractions must lie in (0, 1]")


def milestone_steps(total_steps, fractions, extra_steps=()):
    return sorted({max(1, round(total_steps * f)) for f in fractions} | {int(s) for s in extra_steps})


def is_milestone(step, total_steps, push):
    return push.repo_id is not None and step in milestone_steps(total_steps, push.fractions, push.extra_steps)


def _retry(fn, attempts, delay=10.0):
    for attempt in range(attempts):
        try:
            return fn()
        except Exception as error:  # noqa: BLE001 - network and Hub errors are all retryable here
            if attempt == attempts - 1:
                raise
            print(f"hf push failed ({type(error).__name__}: {error}); retry {attempt + 1}/{attempts - 1}")
            time.sleep(delay * 2**attempt)
    return None


def push_checkpoint(export_dir, push, *, step, state_dir=None, api=None, delay=10.0):
    """Upload an export (and the training state if ``push.artifacts == "full"``); returns the branch."""
    if push.repo_id is None:
        raise ValueError("PushConfig.repo_id is not set")
    if api is None:
        from huggingface_hub import HfApi

        api = HfApi(token=push.token)
    repo, branch = push.repo_id, f"step-{int(step):07d}"
    _retry(lambda: api.create_repo(repo, private=push.private, exist_ok=True), push.attempts, delay)
    commit = _retry(lambda: api.upload_folder(
        repo_id=repo, folder_path=str(export_dir), commit_message=f"step {step}: weights"),
        push.attempts, delay)
    if push.artifacts == "full" and state_dir is not None:
        commit = _retry(lambda: api.upload_folder(
            repo_id=repo, folder_path=str(state_dir), path_in_repo="training_state",
            commit_message=f"step {step}: training state"), push.attempts, delay)
    revision = getattr(commit, "oid", None)
    _retry(lambda: api.create_branch(repo, branch=branch, revision=revision, exist_ok=True),
           push.attempts, delay)
    if push.keep_last:
        branches = sorted(b.name for b in api.list_repo_refs(repo).branches if b.name.startswith("step-"))
        for old in branches[:-push.keep_last]:
            _retry(lambda old=old: api.delete_branch(repo, branch=old), push.attempts, delay)
    return branch
