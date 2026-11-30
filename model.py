"""Decoder-only Transformer language model, written from scratch in PyTorch.

Architecture (the baseline required by the course):
  - causal multi-head self-attention
  - pre-normalization with RMSNorm
  - rotary position embeddings (RoPE), applied to queries and keys
  - SwiGLU feed-forward network

The feed-forward network is created through a small registry (`FFN_REGISTRY`),
so a different FFN (for example a mixture of experts) can be added without
touching the rest of the model. See `register_ffn` below.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F


# --------------------------------------------------------------------------- #
# Config
# --------------------------------------------------------------------------- #


@dataclass
class ModelConfig:
    vocab_size: int = 8192
    d_model: int = 384
    n_layers: int = 8
    n_heads: int = 6
    max_seq_len: int = 256
    # Hidden size of the SwiGLU FFN. None -> 8/3 * d_model, rounded up to a
    # multiple of 64 (keeps the parameter count close to a 4*d_model ReLU FFN).
    ffn_hidden: int | None = None
    ffn_type: str = "swiglu"
    dropout: float = 0.0
    tie_embeddings: bool = True
    rope_base: float = 10000.0
    norm_eps: float = 1e-6
    # True  -> F.scaled_dot_product_attention (fused kernel, faster)
    # False -> the explicit implementation below (same maths, easier to read)
    use_sdpa: bool = True
    n_experts: int = 4
    moe_top_k: int = 2

    def __post_init__(self) -> None:
        if self.d_model % self.n_heads != 0:
            raise ValueError("d_model must be divisible by n_heads")
        if (self.d_model // self.n_heads) % 2 != 0:
            raise ValueError("head dimension must be even for RoPE")
        if self.ffn_hidden is None:
            self.ffn_hidden = 64 * math.ceil((8 * self.d_model / 3) / 64)
        if not 1 <= self.moe_top_k <= self.n_experts:
            raise ValueError("moe_top_k must be between 1 and n_experts")

    def to_dict(self) -> dict:
        return asdict(self)


# --------------------------------------------------------------------------- #
# Building blocks
# --------------------------------------------------------------------------- #


class RMSNorm(nn.Module):
    """Root-mean-square layer norm: x / sqrt(mean(x^2) + eps) * gain."""

    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Normalise in float32: x^2 can overflow in float16 under autocast.
        xf = x.float()
        xf = xf * torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return xf.type_as(x) * self.weight


def precompute_rope(head_dim: int, max_seq_len: int, base: float = 10000.0):
    """Return cos and sin tables of shape (max_seq_len, head_dim / 2)."""
    inv_freq = 1.0 / (base ** (torch.arange(0, head_dim, 2).float() / head_dim))
    positions = torch.arange(max_seq_len).float()
    angles = torch.outer(positions, inv_freq)
    return angles.cos(), angles.sin()


def apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """Rotate pairs of channels of x by a position-dependent angle.

    x:        (batch, heads, seq, head_dim)
    cos, sin: (seq, head_dim / 2)
    """
    x1, x2 = x[..., 0::2], x[..., 1::2]
    cos, sin = cos[None, None], sin[None, None]
    rotated = torch.stack((x1 * cos - x2 * sin, x1 * sin + x2 * cos), dim=-1)
    return rotated.flatten(-2)


class CausalSelfAttention(nn.Module):
    def __init__(self, cfg: ModelConfig) -> None:
        super().__init__()
        self.n_heads = cfg.n_heads
        self.head_dim = cfg.d_model // cfg.n_heads
        self.use_sdpa = cfg.use_sdpa
        self.dropout = cfg.dropout
        self.qkv = nn.Linear(cfg.d_model, 3 * cfg.d_model, bias=False)
        self.out_proj = nn.Linear(cfg.d_model, cfg.d_model, bias=False)
        self.resid_dropout = nn.Dropout(cfg.dropout)

    def forward(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        B, T, C = x.shape
        q, k, v = self.qkv(x).split(C, dim=-1)
        # (B, T, C) -> (B, heads, T, head_dim)
        q = q.view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        k = k.view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        v = v.view(B, T, self.n_heads, self.head_dim).transpose(1, 2)

        # Position information enters only here, through q and k.
        q = apply_rope(q, cos[:T], sin[:T])
        k = apply_rope(k, cos[:T], sin[:T])

        if self.use_sdpa:
            y = F.scaled_dot_product_attention(
                q, k, v, is_causal=True, dropout_p=self.dropout if self.training else 0.0
            )
        else:
            scores = (q @ k.transpose(-2, -1)) / math.sqrt(self.head_dim)
            future = torch.triu(torch.ones(T, T, dtype=torch.bool, device=x.device), diagonal=1)
            scores = scores.masked_fill(future, float("-inf"))
            weights = F.softmax(scores, dim=-1)
            weights = F.dropout(weights, p=self.dropout, training=self.training)
            y = weights @ v

        y = y.transpose(1, 2).contiguous().view(B, T, C)
        return self.resid_dropout(self.out_proj(y))


class SwiGLU(nn.Module):
    """FFN(x) = W_out( SiLU(W_gate x) * (W_up x) )."""

    def __init__(self, cfg: ModelConfig) -> None:
        super().__init__()
        self.w_gate = nn.Linear(cfg.d_model, cfg.ffn_hidden, bias=False)
        self.w_up = nn.Linear(cfg.d_model, cfg.ffn_hidden, bias=False)
        self.out_proj = nn.Linear(cfg.ffn_hidden, cfg.d_model, bias=False)
        self.dropout = nn.Dropout(cfg.dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.dropout(self.out_proj(F.silu(self.w_gate(x)) * self.w_up(x)))


# FFN registry -------------------------------------------------------------- #
#
# To add a new FFN (e.g. MoE):
#   1. write an nn.Module whose __init__ takes a ModelConfig and whose forward
#      maps (B, T, d_model) -> (B, T, d_model);
#   2. decorate it with @register_ffn("moe");
#   3. set `ffn_type: moe` in the config.
# If the module needs an extra loss term (e.g. load balancing), store it in
# `self.aux_loss` during forward; `LanguageModel.aux_loss()` sums these.

FFN_REGISTRY: dict[str, type[nn.Module]] = {"swiglu": SwiGLU}


def register_ffn(name: str):
    def decorator(cls: type[nn.Module]) -> type[nn.Module]:
        FFN_REGISTRY[name] = cls
        return cls

    return decorator


def build_ffn(cfg: ModelConfig) -> nn.Module:
    if cfg.ffn_type not in FFN_REGISTRY:
        raise ValueError(f"unknown ffn_type {cfg.ffn_type!r}; known: {sorted(FFN_REGISTRY)}")
    return FFN_REGISTRY[cfg.ffn_type](cfg)

@register_ffn("moe")
class MoE(nn.Module):
    """Token başına top-k expert seçen MoE. Her expert bir SwiGLU."""

    def __init__(self, cfg: ModelConfig) -> None:
        super().__init__()
        self.n_experts = cfg.n_experts
        self.top_k = cfg.moe_top_k
        self.router = nn.Linear(cfg.d_model, cfg.n_experts, bias=False)
        self.experts = nn.ModuleList(SwiGLU(cfg) for _ in range(cfg.n_experts))
        self.aux_loss = None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T, C = x.shape
        flat = x.reshape(-1, C)                                  # (N, C)
        probs = F.softmax(self.router(flat).float(), dim=-1)     # (N, E), fp32
        top_p, top_i = probs.topk(self.top_k, dim=-1)            # (N, k)
        if self.top_k > 1:  # top-1'de normalize etmek router gradyanını sıfırlar
            top_p = top_p / top_p.sum(dim=-1, keepdim=True)

        out = torch.zeros_like(flat)
        for e, expert in enumerate(self.experts):
            token_idx, slot = (top_i == e).nonzero(as_tuple=True)
            if token_idx.numel() == 0:
                continue
            y = expert(flat[token_idx]) * top_p[token_idx, slot, None]
            out.index_add_(0, token_idx, y.to(out.dtype))

        # Load-balancing kaybı (Switch Transformer): E * sum_e f_e * P_e
        # f_e: expert e'ye giden atama oranı, P_e: ortalama router olasılığı
        frac = F.one_hot(top_i, self.n_experts).float().sum(dim=1).mean(dim=0) / self.top_k
        self.aux_loss = self.n_experts * (frac * probs.mean(dim=0)).sum()
        return out.view(B, T, C)


class Block(nn.Module):
    """Pre-norm Transformer block: x + Attn(Norm(x)), then x + FFN(Norm(x))."""

    def __init__(self, cfg: ModelConfig) -> None:
        super().__init__()
        self.attn_norm = RMSNorm(cfg.d_model, cfg.norm_eps)
        self.attn = CausalSelfAttention(cfg)
        self.ffn_norm = RMSNorm(cfg.d_model, cfg.norm_eps)
        self.ffn = build_ffn(cfg)

    def forward(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(self.attn_norm(x), cos, sin)
        x = x + self.ffn(self.ffn_norm(x))
        return x


# --------------------------------------------------------------------------- #
# Full model
# --------------------------------------------------------------------------- #


class LanguageModel(nn.Module):
    def __init__(self, cfg: ModelConfig) -> None:
        super().__init__()
        self.cfg = cfg
        self.tok_emb = nn.Embedding(cfg.vocab_size, cfg.d_model)
        self.emb_dropout = nn.Dropout(cfg.dropout)
        self.blocks = nn.ModuleList(Block(cfg) for _ in range(cfg.n_layers))
        self.final_norm = RMSNorm(cfg.d_model, cfg.norm_eps)
        self.lm_head = nn.Linear(cfg.d_model, cfg.vocab_size, bias=False)
        if cfg.tie_embeddings:
            self.lm_head.weight = self.tok_emb.weight

        cos, sin = precompute_rope(cfg.d_model // cfg.n_heads, cfg.max_seq_len, cfg.rope_base)
        self.register_buffer("rope_cos", cos, persistent=False)
        self.register_buffer("rope_sin", sin, persistent=False)

        self.apply(self._init_weights)
        # Scale down the last linear layer of every residual branch so the
        # residual stream does not grow with depth at initialisation.
        for name, p in self.named_parameters():
            if name.endswith("out_proj.weight"):
                nn.init.normal_(p, mean=0.0, std=0.02 / math.sqrt(2 * cfg.n_layers))

    @staticmethod
    def _init_weights(module: nn.Module) -> None:
        if isinstance(module, (nn.Linear, nn.Embedding)):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if isinstance(module, nn.Linear) and module.bias is not None:
                nn.init.zeros_(module.bias)

    def forward(self, idx: torch.Tensor, targets: torch.Tensor | None = None):
        """idx, targets: (batch, seq) token ids. Returns (logits, loss or None)."""
        B, T = idx.shape
        if T > self.cfg.max_seq_len:
            raise ValueError(f"sequence length {T} > max_seq_len {self.cfg.max_seq_len}")
        x = self.emb_dropout(self.tok_emb(idx))
        for block in self.blocks:
            x = block(x, self.rope_cos, self.rope_sin)
        logits = self.lm_head(self.final_norm(x))
        loss = None
        if targets is not None:
            loss = F.cross_entropy(logits.view(-1, logits.size(-1)).float(), targets.view(-1))
        return logits, loss

    def aux_loss(self) -> torch.Tensor | None:
        """Sum of auxiliary losses exposed by FFN modules (None for dense FFNs)."""
        terms = [b.ffn.aux_loss for b in self.blocks if getattr(b.ffn, "aux_loss", None) is not None]
        return sum(terms) if terms else None

    def param_counts(self) -> dict[str, int]:
        """Parameter counts. Shared (tied) parameters are counted once.

        `non_embedding` is the number the course limit (< 100M) refers to:
        everything except the token-embedding matrix. With untied embeddings
        the separate output matrix is reported as `lm_head` and is NOT
        subtracted, so the number stays on the conservative side.
        """
        total = sum(p.numel() for p in self.parameters())  # parameters() de-duplicates
        embedding = self.tok_emb.weight.numel()
        counts = {"total": total, "embedding": embedding, "non_embedding": total - embedding}
        if not self.cfg.tie_embeddings:
            counts["lm_head"] = self.lm_head.weight.numel()
        return counts

    @torch.no_grad()
    def generate(
        self,
        idx: torch.Tensor,
        max_new_tokens: int,
        temperature: float = 1.0,
        top_k: int | None = None,
        eos_id: int | None = None,
    ) -> torch.Tensor:
        """Autoregressive sampling. idx: (batch, seq). No KV cache yet.

        temperature == 0 means greedy decoding. Generation stops early when
        every sequence in the batch has produced `eos_id`.
        """
        was_training = self.training
        self.eval()
        finished = torch.zeros(idx.size(0), dtype=torch.bool, device=idx.device)
        for _ in range(max_new_tokens):
            context = idx[:, -self.cfg.max_seq_len :]
            logits, _ = self(context)
            logits = logits[:, -1, :].float()
            if temperature == 0:
                next_id = logits.argmax(dim=-1, keepdim=True)
            else:
                logits = logits / temperature
                if top_k is not None:
                    kth = torch.topk(logits, min(top_k, logits.size(-1))).values[:, [-1]]
                    logits = logits.masked_fill(logits < kth, float("-inf"))
                next_id = torch.multinomial(F.softmax(logits, dim=-1), num_samples=1)
            idx = torch.cat((idx, next_id), dim=1)
            if eos_id is not None:
                finished |= next_id.squeeze(1) == eos_id
                if finished.all():
                    break
        self.train(was_training)
        return idx
