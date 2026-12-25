from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.checkpoint import checkpoint

from ohara.kernels import moe
from ohara.modules.moe_grouped import GroupedMoE, _pre_hopper, count_experts

from .attention import GatedDeltaNet, SparseAttention
from .config import Config
from .ngram import NGram
from .ops import RMSNorm


class GatedResidual(nn.Module):
    def __init__(self, cfg, write=True):
        super().__init__()
        self.branches = cfg.branches
        self.norm = RMSNorm((cfg.branches, cfg.hidden_size), cfg.rms_eps)
        self.down = nn.Linear(cfg.branches * cfg.hidden_size, cfg.residual_rank, bias=False)
        self.up = nn.Linear(cfg.residual_rank, cfg.branches * cfg.hidden_size, bias=False)
        self.write = nn.Linear(cfg.branches * cfg.hidden_size, cfg.branches, bias=False) if write else None

    def forward(self, residual):
        normalized = self.norm(residual)
        flat = normalized.flatten(-2)
        gate = self.up(F.silu(self.down(flat) / self.branches)).sigmoid().reshape_as(residual)
        read = (normalized * gate).mean(-2)
        write = 2 * (self.write(flat) / self.branches).sigmoid() if self.write is not None else None
        return read, write


class PlainResidual(nn.Module):
    """Pre-norm residual on a single branch: read the normalized stream, add outputs back."""

    def __init__(self, cfg, write=True):
        super().__init__()
        self.norm = RMSNorm(cfg.hidden_size, cfg.rms_eps)
        self.write = write

    def forward(self, residual):
        read = self.norm(residual.squeeze(-2))
        return read, residual.new_ones(residual.shape[:-1]) if self.write else None


def residual_block(cfg, write=True):
    return (GatedResidual if cfg.residual == "gated" else PlainResidual)(cfg, write)


class DenseMLP(nn.Module):
    """SwiGLU as wide as the routed plus shared experts a token activates."""

    def __init__(self, cfg):
        super().__init__()
        width = (cfg.top_k + 1) * cfg.expert_dim
        self.gate = nn.Linear(cfg.hidden_size, width, bias=False)
        self.up = nn.Linear(cfg.hidden_size, width, bias=False)
        self.down = nn.Linear(width, cfg.hidden_size, bias=False)

    def forward(self, x, context=None):
        return self.down(F.silu(self.gate(x)) * self.up(x)), x.new_zeros((), dtype=torch.float32)


class Experts(GroupedMoE):
    def __init__(self, cfg):
        # ``shared_expert_dim`` (hybrid Config): 0 = one routed expert's width, > 0 = that width,
        # < 0 = no shared expert (and no shared output gate).
        shared = getattr(cfg, "shared_expert_dim", 0) or cfg.expert_dim
        super().__init__(
            cfg.hidden_size, cfg.expert_dim, cfg.num_experts, cfg.top_k,
            num_shared_experts=int(shared > 0), gate_fn="softmax", quantile_balancing=cfg.quantile_balancing,
            expert_layout=getattr(cfg, "expert_layout", "split"),
        )
        self.backend = cfg.backend
        if shared > 0 and shared != cfg.expert_dim:  # a shared expert wider or narrower than one routed expert
            self.shared_gate = nn.Linear(cfg.hidden_size, shared, bias=False)
            self.shared_up = nn.Linear(cfg.hidden_size, shared, bias=False)
            self.shared_down = nn.Linear(shared, cfg.hidden_size, bias=False)
        self.shared_output_gate = nn.Linear(cfg.hidden_size, 1, bias=False) if shared > 0 else None
        if self.expert_layout == "split":
            # Optional ``moe.gate_up_cache(w_gate, w_up)``, set by the trainer after each weight update.
            # A stale cache silently runs old weights; None rebuilds the fused copy every call.
            # "w13" needs no cache (the parameter is the layout the kernels read), so it has no slot.
            self.register_buffer("gate_up_cache", None, persistent=False)

    def forward(self, x, context=None):
        flat = x.reshape(-1, self.dim)
        if self.quantile_balancing:
            # The bias picks the experts; the weights stay a softmax over the
            # selected unbiased logits, which is what the renormalized top-k is.
            # FP32 logits: in BF16 too many of the quantile thresholds collide.
            with torch.autocast(flat.device.type, enabled=False):
                indices, weights, logits, alpha = self._route(flat.float())
        else:
            probabilities = self.router(flat).float().softmax(-1)
            weights, indices = probabilities.topk(self.num_experts_per_tok, dim=-1)
            weights = weights / weights.sum(-1, keepdim=True)
        out = self.routed(flat, indices, weights)
        if self.shared_output_gate is not None:
            out = out + self._shared(flat) * self.shared_output_gate(flat).sigmoid()
        if self.training:
            # Feeds the inherited ``expert_load`` monitor, like GroupedMoE and the EP block.
            self.expert_counts += count_experts(indices, self.num_experts)
            if self.quantile_balancing:
                # No aux loss: the trainer solves the bias once per optimizer step.
                self._accumulate_qb(logits.detach(), alpha.detach())
                auxiliary = flat.new_zeros((), dtype=torch.float32)
            elif context is not None:
                auxiliary = context.router_loss(probabilities, indices, x.shape[:2])
            else:
                load = count_experts(indices, self.num_experts).float()
                load = load / indices.numel()
                auxiliary = self.num_experts * (load * probabilities.mean(0)).sum()
        else:
            auxiliary = flat.new_zeros(())
        return out.reshape_as(x), auxiliary

    def routed(self, flat, indices, weights):
        """Weighted sum of each token's routed experts; expert parallelism overrides this."""
        dtype = torch.get_autocast_dtype("cuda") if torch.is_autocast_enabled("cuda") else flat.dtype
        if flat.is_cuda and self.backend != "torch":
            if dtype != torch.bfloat16 or self.dim % 8 or self.hidden_dim % 8:
                raise ValueError("grouped CUDA experts require BF16 and dimensions divisible by 8")
            # A precision recipe's instance override (ohara.quantization) or pre-Hopper padding.
            if "_dispatch_grouped" in vars(self) or _pre_hopper(flat.device.index or 0):
                return self._dispatch_grouped(flat, indices, weights)
            if self.expert_layout == "w13":
                return moe.routed_experts_w13(flat, indices, weights, self.w13, self.w_down).to(flat.dtype)
            cache = self.gate_up_cache
            # A cache built from FP32 masters still works, at the cost of a per-call cast.
            cache = cache if cache is None or cache.dtype == dtype else cache.to(dtype)
            return moe.routed_experts(flat, indices, weights, self.w_gate, self.w_up, self.w_down,
                                      cache).to(flat.dtype)
        return self._dispatch_reference(flat, indices, weights)


class Layer(nn.Module):
    def __init__(self, cfg, index):
        super().__init__()
        self.attention = (SparseAttention(cfg) if (index + 1) % cfg.attention_interval == 0
                          else GatedDeltaNet(cfg))
        self.attention_residual = residual_block(cfg)
        self.experts = DenseMLP(cfg) if index < cfg.dense_layers else Experts(cfg)
        self.expert_residual = residual_block(cfg)

    def forward(self, residual, context=None):
        x, write = self.attention_residual(residual)
        output, index_loss = self.attention(x, context)
        residual = residual + output.unsqueeze(-2) * write.unsqueeze(-1)
        x, write = self.expert_residual(residual)
        output, router_loss = self.experts(x, context)
        residual = residual + output.unsqueeze(-2) * write.unsqueeze(-1)
        return residual, index_loss, router_loss


@dataclass
class Output:
    logits: torch.Tensor | None
    loss: torch.Tensor | None
    auxiliary_loss: torch.Tensor


class MultiTokenPrediction(nn.Module):
    """One shared QSA/MoE layer unrolled over teacher-forced future tokens."""

    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg
        self.embedding_norm = RMSNorm(cfg.hidden_size, cfg.rms_eps)
        # MTP normalizes the widened hidden vector before a per-branch projection.
        self.hidden_norm = RMSNorm(cfg.branches * cfg.hidden_size, cfg.rms_eps)
        self.embedding_proj = nn.Linear(cfg.hidden_size, cfg.hidden_size, bias=False)
        self.hidden_proj = nn.Linear(cfg.hidden_size, cfg.hidden_size, bias=False)
        self.layer = Layer(cfg, cfg.attention_interval - 1)
        self.readout = residual_block(cfg, write=False)

    def forward(self, residual, next_embeddings, context=None):
        hidden = self.hidden_norm(residual.flatten(-2)).reshape_as(residual)
        fused = self.hidden_proj(hidden) + self.embedding_proj(self.embedding_norm(next_embeddings)).unsqueeze(-2)
        residual, index_loss, router_loss = self.layer(fused, context)
        hidden, _ = self.readout(residual)
        return residual, hidden, index_loss, router_loss


class Qwen38(nn.Module):
    """Trainable text-backbone example; see docs/qwen38.md for scope and kernels."""

    def __init__(self, cfg: Config):
        super().__init__()
        self.config = cfg
        self.embedding = nn.Embedding(cfg.vocab_size, cfg.hidden_size)
        self.ngram = NGram(cfg) if cfg.ngram_layer else None
        self.layers = nn.ModuleList(Layer(cfg, i) for i in range(cfg.num_layers))
        self.readout = residual_block(cfg, write=False)
        self.lm_head = nn.Linear(cfg.hidden_size, cfg.vocab_size, bias=False)
        self.mtp = MultiTokenPrediction(cfg) if cfg.mtp_steps else None
        self.apply(self._initialize)
        for module in self.modules():
            if isinstance(module, Experts):
                for weight in module.expert_parameters():
                    nn.init.normal_(weight, std=cfg.init_std)

    def _initialize(self, module):
        if isinstance(module, (nn.Linear, nn.Embedding, nn.Conv1d)):
            nn.init.normal_(module.weight, std=self.config.init_std)
            if getattr(module, "bias", None) is not None:
                nn.init.zeros_(module.bias)

    def optimizer_roles(self):
        """Parameters by optimizer role: lookup tables, output head, and hidden matrices.

        Norm gains are 2-D here (one row per residual branch) and convolution
        kernels are 3-D, so shape alone cannot pick Muon's matrices.
        """
        experts = [m for m in self.modules() if isinstance(m, Experts)]
        return {
            "embedding": [self.embedding.weight] + ([self.ngram.embedding.weight] if self.ngram else []),
            "unembedding": [self.lm_head.weight],
            "matrix": [m.weight for m in self.modules() if isinstance(m, nn.Linear) and m is not self.lm_head],
            "stacked_matrix": [w for m in experts for w in m.expert_parameters()],
            "interleave": [(m.w13, 2) for m in experts if m.expert_layout == "w13"],
            "hidden_size": self.config.hidden_size,
        }

    @staticmethod
    def _matmul_parameters(modules, active):
        total = 0
        for module in modules:
            for child in module.modules():
                if isinstance(child, nn.Linear):
                    total += child.weight.numel()
                elif isinstance(child, Experts):
                    # Router and shared expert are Linear children, counted above.
                    routed = sum(w.numel() for w in child.expert_parameters())
                    total += routed * child.num_experts_per_tok // child.num_experts if active else routed
        return total

    def num_scaling_params(self):
        """Parameter counts in the scaling-law convention (see ohara.models.llama).

        ``effective`` counts every hidden matrix plus the output head and
        ``active_effective`` only the experts a token is routed to. Lookup
        tables (token and n-gram embeddings) and the training-only MTP block
        are excluded from both.
        """
        backbone = [m for m in (self.ngram, self.layers, self.readout) if m is not None]
        lm_head = self.lm_head.weight.numel()
        matrices = self._matmul_parameters(backbone, active=False)
        active = self._matmul_parameters(backbone, active=True)
        return {
            "token_embeddings": self.embedding.weight.numel(),
            "ngram_tables": self.ngram.embedding.weight.numel() if self.ngram else 0,
            "lm_head": lm_head,
            "transformer_matrices": matrices,
            "active_transformer_matrices": active,
            "mtp": sum(p.numel() for p in self.mtp.parameters()) if self.mtp else 0,
            "total": sum(p.numel() for p in self.parameters()),
            "effective": matrices + lm_head,
            "active_effective": active + lm_head,
        }

    def estimate_flops(self, sequence_length):
        """Forward+backward FLOPs per training token, MTP included (nanochat convention)."""
        cfg = self.config
        matmul = self._matmul_parameters([m for m in (self.ngram, self.layers, self.readout) if m is not None],
                                         active=True)
        matmul += self.lm_head.weight.numel()
        attention_layers = [layer.attention for layer in self.layers]
        if self.mtp is not None:
            # Each MTP step reruns one layer and the output head.
            matmul += cfg.mtp_steps * (self._matmul_parameters([self.mtp], active=True) + self.lm_head.weight.numel())
            attention_layers += [self.mtp.layer.attention] * cfg.mtp_steps
        mixing = 0
        for attention in attention_layers:
            if isinstance(attention, SparseAttention):
                keys = min(cfg.token_budget, sequence_length)
                mixing += 12 * cfg.num_heads * cfg.head_dim * keys
                # The indexer scores every block, with gradients through its KL loss.
                mixing += 6 * cfg.index_heads * cfg.index_dim * (sequence_length // cfg.block_size)
            else:
                # Delta-rule read and rank-one state update, about 3 dk*dv MACs per head.
                mixing += 18 * cfg.linear_value_heads * cfg.linear_key_dim * cfg.linear_value_dim
        return float(6 * matmul + mixing)

    def forward(self, tokens, targets=None, *, loss_chunk_size=128, ignore_index=-1, context=None):
        if tokens.ndim != 2 or tokens.size(1) < 1:
            raise ValueError("tokens must have shape (batch, nonempty sequence)")
        if tokens.dtype not in (torch.int32, torch.int64):
            raise ValueError("tokens must contain integer IDs")
        if targets is not None and (targets.shape != tokens.shape or loss_chunk_size < 1):
            raise ValueError("targets must match tokens and loss_chunk_size must be positive")
        if self.config.backend == "cuda" and not tokens.is_cuda:
            raise ValueError("backend=cuda requires CUDA tensors")
        residual = self.embedding(tokens).unsqueeze(-2).expand(-1, -1, self.config.branches, -1)
        # Launch the lookup before the first layer; the table can reside on the host.
        ngrams = self.ngram.lookup(tokens, context) if self.ngram else None
        index_losses, router_losses = [], []
        for i, layer in enumerate(self.layers):
            if self.ngram is not None and i + 1 == self.config.ngram_layer:
                residual = self.ngram(residual, ngrams, context)
            residual, index_loss, router_loss = (
                checkpoint(layer, residual, context, use_reentrant=False)
                if self.config.activation_checkpointing and self.training
                else layer(residual, context)
            )
            if isinstance(layer.attention, SparseAttention):
                index_losses.append(index_loss)
            router_losses.append(router_loss)
        hidden, _ = self.readout(residual)
        auxiliary = self.config.router_aux_coef * torch.stack(router_losses).mean()
        if index_losses:
            auxiliary = auxiliary + self.config.index_aux_coef * torch.stack(index_losses).mean()
        if targets is None:
            return Output(self.lm_head(hidden), None, auxiliary)

        loss = self._loss(hidden, targets, loss_chunk_size, ignore_index, context)
        if self.mtp is not None and self.training:
            mtp_losses = []
            total_length = tokens.size(1) * (context.size if context else 1)
            for step in range(1, min(self.config.mtp_steps + 1, total_length)):
                mtp_context = context.for_mtp(step) if context else None
                next_tokens = context.shift(tokens, step, self.config.eos_token_id) if context else tokens[:, step:]
                next_targets = context.shift(targets, step, ignore_index) if context else targets[:, step:]
                args = (residual if context else residual[:, :-1], self.embedding(next_tokens), mtp_context)
                residual, draft, index_loss, router_loss = (
                    checkpoint(self.mtp, *args, use_reentrant=False)
                    if self.config.activation_checkpointing else self.mtp(*args)
                )
                mtp_losses.append(self._loss(draft, next_targets, loss_chunk_size, ignore_index, mtp_context))
                mtp_losses[-1] = mtp_losses[-1] + self.config.index_aux_coef * index_loss
                mtp_losses[-1] = mtp_losses[-1] + self.config.router_aux_coef * router_loss
            if mtp_losses:
                auxiliary = auxiliary + self.config.mtp_loss_coef * torch.stack(mtp_losses).mean()
        return Output(None, loss + auxiliary, auxiliary)

    def _loss(self, hidden, targets, loss_chunk_size, ignore_index, context=None):
        flat_hidden, flat_targets = hidden.flatten(0, 1), targets.flatten()

        def score(features, labels):
            return F.cross_entropy(self.lm_head(features).float(), labels,
                                   reduction="sum", ignore_index=ignore_index)

        losses = []
        for start in range(0, flat_targets.numel(), loss_chunk_size):
            args = (flat_hidden[start:start + loss_chunk_size], flat_targets[start:start + loss_chunk_size])
            loss = (checkpoint(score, *args, use_reentrant=False)
                    if self.training and torch.is_grad_enabled() else score(*args))
            losses.append(loss)
        count = (flat_targets != ignore_index).sum()
        total = torch.stack(losses).sum()
        return total / count.clamp_min(1) if context is None else context.mean_loss(total, count)
