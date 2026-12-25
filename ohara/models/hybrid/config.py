import re
from dataclasses import dataclass

LAYER_KINDS = {
    "S": "sliding-window attention with its own KV and partial RoPE",
    "F": "full causal attention with its own KV (NoPE); a KV-bridging source",
    "G": "global attention whose KV is projected from a bridged hidden state (NoPE)",
    "P": "token-sparse attention reusing the latest F/G layer's KV and selection",
    "K": "Kimi Delta Attention (gated delta rule, per-channel decay): a linear-time recurrent mixer, no KV",
}


@dataclass
class Config:
    """A causal encoder-decoder with SWA, KV bridging and token-sparse KV reuse.

    ``layout`` has one letter per layer (see ``LAYER_KINDS``); ``encoder_layers``
    marks where the encoder ends. The encoder sees only local (S) and full (F)
    attention. In the decoder, G layers build global KV from encoder hidden
    states and P layers attend to a forced recent window plus the ``topk``
    highest-scoring tokens of the latest F/G layer, reusing its KV.
    """

    vocab_size: int = 256
    hidden_size: int = 128
    layout: str = "SSSFGPPP"
    encoder_layers: int = 4
    num_heads: int = 4
    head_dim: int = 32
    swa_kv_heads: int = 1
    global_kv_heads: int = 1  # MQA, as in HySparse2.
    rotary_dim: int = 16
    rope_theta: float = 10_000.0
    # ABF (adjusted base frequency) for context extension: > 0 = the RoPE base of the F/G/P (global) layers; the S
    # (sliding-window) layers keep ``rope_theta``. 0 = every layer uses ``rope_theta`` (stage 1).
    long_rope_theta: float = 0.0
    # HySparse2 runs F/G/P attention without positions (NoPE); True applies partial RoPE there too.
    global_rope: bool = False
    window: int = 128
    topk: int = 256
    # "fa": each G layer reads the input of an encoder F layer (HySparse2);
    # "last": every G layer reads the encoder output (DeepSeek-V4.1 CED);
    # "none": G layers read their own input, i.e. no encoder-decoder split.
    bridge: str = "fa"
    # "forced": sparse layers always select the recent window (HySparse2);
    # "gated": G/P layers also add a gated own-KV SWA branch (HySparse, CED).
    decoder_local: str = "forced"
    # "gated": Qwen3.8 multi-branch gated residual; "mhc": DeepSeek mHC with
    # Sinkhorn mixing; "mhc_identity": mHC with the mixing fixed to identity
    # (HySparse2's simplification); "plain": one pre-norm residual stream.
    residual: str = "gated"
    branches: int = 4
    # Under autocast the residual is stored in the compute dtype; True keeps it in FP32.
    fp32_residual: bool = False
    residual_rank: int = 16
    sinkhorn_iters: int = 20
    num_experts: int = 8
    top_k: int = 2
    expert_dim: int = 64
    # Width of the always-on shared expert: 0 = ``expert_dim`` (one routed expert's width), > 0 = that
    # width (pin it when sweeping expert granularity), < 0 = no shared expert.
    shared_expert_dim: int = 0
    # Routed gate/up storage: "split" (w_gate, w_up) or "w13" (one interleaved parameter, no
    # per-step gate/up cache or gradient split; see GroupedMoE).
    expert_layout: str = "split"
    fused_norm_rope: bool = False  # Fused QK RMSNorm + partial RoPE on S layers (same math).
    z_loss: float = 0.0  # Logit z-loss coefficient (training loss only).
    quantile_balancing: bool = False
    router_aux_coef: float = 0.001
    ngram_layers: tuple = (2,)  # One-based layers that receive an n-gram module each.
    ngram_vocab: int = 257
    ngram_heads: int = 2
    ngram_dim: int = 128
    ngram_seed: int = 1234
    conv_size: int = 4
    eos_token_id: int = 0
    rms_eps: float = 1e-6
    init_std: float = 0.02
    backend: str = "auto"  # "torch" runs every op through its reference path (attention and experts).
    # Sliding-window kernel (ohara.kernels.attention.sliding_window_attention): "triton", "fa4",
    # "auto" (FA4 on SM100 when installed), "flex", "flex_flash", or "torch" for dense masked
    # SDPA in every attention kind. F/G layers run cuDNN SDPA ("auto"/"fa4": FA4 where the
    # selection needs the LSE), P layers the index kernel. FA4 breaks the torch.compile graph.
    attention_backend: str = "triton"
    mtp_steps: int = 1
    mtp_loss_coef: float = 0.1
    selection_chunk: int = 256
    # Exclusive self attention (Zhai 2026): drop each head's output component along the
    # token's own value. "none", "all", "swa" (S layers), "global" (F/G/P layers),
    # "encoder", "decoder", or "lastN" for the final N layers.
    xsa: str = "none"
    # "fused": one q+gate and one k+v matrix, all on Muon. "qwen": Qwen3.8 §3.1 layout, with
    # separate q and gate projections, Muon orthogonalizing q/k/v one head at a time, and
    # routers, attention gates and low-rank projections on AdamW.
    optimizer_layout: str = "fused"
    # Qwen3.8 GatedNorm on each block's pre-norm: RMSNorm(u) * sigmoid(W2 SiLU(W1 RMSNorm(u))).
    gated_norm: bool = False
    # Packed rows (SFT): every token attends only within its document, a new one starting right
    # after each ``eos_token_id``. RoPE positions restart per document; S/F/G/P attention, the
    # top-k selection, the n-gram convolution and MTP are all restricted (MTP predictions whose
    # input straddles a boundary are ignored), so each document's logits equal running it alone.
    document_mask: bool = False
    # Short causal depthwise convolutions over ``short_conv_size`` tokens, each ``x + conv(x)``; a
    # "+"-joined set of: "kv", the keys and values of every S/F/G layer before the K norm (Inkling's
    # k/v sconv); "canon", each sublayer's input (Canon-A before attention, Canon-C before the MoE;
    # Allen-Zhu, Physics of LMs 4.1); "post", each sublayer's output before the residual write
    # (Inkling's post-attention/post-MLP convolution). "none" = off.
    short_conv: str = "none"
    short_conv_size: int = 4
    # "all", or "encoder": the decoder keeps no "canon"/"post" convolution on its own hidden states, so
    # prefill can skip the decoder layers (G layers' "kv" convolution reads the encoder output and stays).
    short_conv_scope: str = "all"
    # Inkling's learned relative logits: each token projects a ``rel_dim`` vector per head (learned
    # per-head scale, L2-clipped at ``rel_clip``) that mixes a layer's (rel_dim, extent) table of
    # bias-vs-distance profiles into one additive logit per backward distance; zero beyond the extent
    # (``rel_extent``, the window on S layers). Runs every attention kind densely in PyTorch (a quality
    # screen, not a fast path); top-k selection still scores content only.
    rel_bias: bool = False
    rel_dim: int = 16
    rel_extent: int = 1024
    rel_clip: float = 8.0
    # Layer kinds that get the relative logits (subset of "SFGP"). S/F/G run them fused on
    # FlexAttention; P layers only on the dense reference path (their per-step top-k selection has no
    # fast biased kernel yet), so "SFG" keeps P on the Triton sparse-index kernel.
    rel_layers: str = "SFGP"
    # Storage dtype of the fused path's (B, T, H, E) relative logits and their gradient: "float32", or
    # "bfloat16" (half the memory traffic, ~2 ms per layer at 12 x 4k, width 1024; logits rounded to BF16).
    rel_logits_dtype: str = "float32"
    # Sigmoid gate on each head's attention output (Qwen3-Next / Qwen3.8); False = plain Qwen3 attention.
    attn_output_gate: bool = True

    @property
    def short_convs(self):
        return frozenset() if self.short_conv == "none" else frozenset(self.short_conv.split("+"))

    def __post_init__(self):
        self.ngram_layers = tuple(self.ngram_layers)
        if set(self.layout) - set(LAYER_KINDS):
            raise ValueError(f"layout letters must be in {''.join(LAYER_KINDS)}")
        if not 0 <= self.encoder_layers <= len(self.layout):
            raise ValueError("encoder_layers must split the layout")
        if set(self.layout[:self.encoder_layers]) & {"G"}:
            raise ValueError("G layers belong to the decoder")
        first_global = min((self.layout.find(c) for c in "FG" if c in self.layout), default=len(self.layout))
        if "P" in self.layout[:first_global]:
            raise ValueError("a P layer needs an earlier F or G layer to reuse")
        if self.bridge not in {"fa", "last", "none"}:
            raise ValueError("bridge must be fa, last or none")
        if self.bridge == "fa" and "G" in self.layout and "F" not in self.layout[:self.encoder_layers]:
            raise ValueError("bridge=fa needs an F layer in the encoder")
        if self.decoder_local not in {"forced", "gated"}:
            raise ValueError("decoder_local must be forced or gated")
        if self.residual not in {"gated", "mhc", "mhc_identity", "plain"}:
            raise ValueError("residual must be gated, mhc, mhc_identity or plain")
        if self.residual == "plain":
            self.branches = 1
        if self.num_heads % self.swa_kv_heads or self.num_heads % self.global_kv_heads:
            raise ValueError("query heads must be divisible by KV heads")
        if self.rotary_dim % 2 or not 0 <= self.rotary_dim <= self.head_dim:
            raise ValueError("rotary_dim must be even and fit the head (0 = no RoPE anywhere)")
        if not self.short_convs <= {"kv", "canon", "post"} or self.short_conv_size < 1:
            raise ValueError("short_conv must be none or a +-joined set of kv, canon, post")
        if self.short_conv_scope not in {"all", "encoder"}:
            raise ValueError("short_conv_scope must be all or encoder")
        if self.rel_logits_dtype not in {"float32", "bfloat16"}:
            raise ValueError("rel_logits_dtype must be float32 or bfloat16")
        if not set(self.rel_layers) <= set("SFGP"):
            raise ValueError("rel_layers must be a subset of SFGP")
        if self.window < 1 or self.topk < 0:
            raise ValueError("window must be positive and topk nonnegative")
        if self.top_k > self.num_experts:
            raise ValueError("top_k exceeds num_experts")
        if self.expert_layout not in {"split", "w13"}:
            raise ValueError("expert_layout must be split or w13")
        if any(not 1 <= layer <= len(self.layout) for layer in self.ngram_layers):
            raise ValueError("ngram_layers must name existing layers (one-based)")
        if self.ngram_dim % (2 * self.ngram_heads):
            raise ValueError("ngram_dim must be divisible by twice ngram_heads")
        if self.attention_backend not in {"auto", "triton", "fa4", "flex", "flex_flash", "torch"}:
            raise ValueError("attention_backend must be auto, triton, fa4, flex, flex_flash or torch")
        if self.optimizer_layout not in {"fused", "qwen"}:
            raise ValueError("optimizer_layout must be fused or qwen")
        if not (self.xsa in {"none", "all", "swa", "global", "encoder", "decoder"}
                or re.fullmatch(r"last\d+", self.xsa)):
            raise ValueError("xsa must be none, all, swa, global, encoder, decoder or lastN")

    @property
    def num_layers(self):
        return len(self.layout)

    def exclusive(self, layer):
        """Whether the zero-based ``layer`` uses exclusive self attention."""
        if self.xsa.startswith("last"):
            return layer >= self.num_layers - int(self.xsa[4:])
        kind = self.layout[layer]
        return {
            "none": False,
            "all": True,
            "swa": kind == "S",
            "global": kind in "FGP",
            "encoder": layer < self.encoder_layers,
            "decoder": layer >= self.encoder_layers,
        }[self.xsa]
