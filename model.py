"""Decoder-only Transformer language model, written from scratch in PyTorch.

Architecture:
  - causal multi-head self-attention (with optional KV-cache for fast generation)
  - pre-normalization with RMSNorm
  - rotary position embeddings (RoPE), applied to queries and keys
  - SwiGLU / MoE feed-forward network with Router Z-loss and expert utilization tracking
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class ModelConfig:
    vocab_size: int = 8192
    d_model: int = 384
    n_layers: int = 8
    n_heads: int = 6
    max_seq_len: int = 256
    ffn_hidden: int | None = None
    ffn_type: str = "swiglu"
    dropout: float = 0.0
    tie_embeddings: bool = True
    rope_base: float = 10000.0
    norm_eps: float = 1e-6
    use_sdpa: bool = True
    n_experts: int = 4
    moe_top_k: int = 2
    z_loss_weight: float = 0.001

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


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xf = x.float()
        xf = xf * torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return xf.type_as(x) * self.weight


def precompute_rope(head_dim: int, max_seq_len: int, base: float = 10000.0):
    inv_freq = 1.0 / (base ** (torch.arange(0, head_dim, 2).float() / head_dim))
    positions = torch.arange(max_seq_len).float()
    angles = torch.outer(positions, inv_freq)
    return angles.cos(), angles.sin()


def apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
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
        self.max_seq_len = cfg.max_seq_len
        self.qkv = nn.Linear(cfg.d_model, 3 * cfg.d_model, bias=False)
        self.out_proj = nn.Linear(cfg.d_model, cfg.d_model, bias=False)
        self.resid_dropout = nn.Dropout(cfg.dropout)

    def forward(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        kv_cache: tuple[torch.Tensor, torch.Tensor] | None = None,
    ) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor] | None]:
        B, T, C = x.shape
        q, k, v = self.qkv(x).split(C, dim=-1)
        q = q.view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        k = k.view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        v = v.view(B, T, self.n_heads, self.head_dim).transpose(1, 2)

        past_len = kv_cache[0].size(2) if kv_cache is not None else 0
        q = apply_rope(q, cos[past_len : past_len + T], sin[past_len : past_len + T])
        k = apply_rope(k, cos[past_len : past_len + T], sin[past_len : past_len + T])

        if kv_cache is not None:
            k = torch.cat([kv_cache[0], k], dim=2)
            v = torch.cat([kv_cache[1], v], dim=2)
            if k.size(2) > self.max_seq_len:
                k = k[:, :, -self.max_seq_len :]
                v = v[:, :, -self.max_seq_len :]
            new_cache = (k, v)
        else:
            new_cache = None

        if self.use_sdpa:
            is_causal = kv_cache is None or T > 1
            y = F.scaled_dot_product_attention(
                q, k, v, is_causal=is_causal, dropout_p=self.dropout if self.training else 0.0
            )
        else:
            scores = (q @ k.transpose(-2, -1)) / math.sqrt(self.head_dim)
            if kv_cache is None or T > 1:
                S = k.size(2)
                future = torch.triu(torch.ones(T, S, dtype=torch.bool, device=x.device), diagonal=S - T + 1)
                scores = scores.masked_fill(future, float("-inf"))
            weights = F.softmax(scores, dim=-1)
            weights = F.dropout(weights, p=self.dropout, training=self.training)
            y = weights @ v

        y = y.transpose(1, 2).contiguous().view(B, T, C)
        return self.resid_dropout(self.out_proj(y)), new_cache


class SwiGLU(nn.Module):
    def __init__(self, cfg: ModelConfig) -> None:
        super().__init__()
        self.w_gate = nn.Linear(cfg.d_model, cfg.ffn_hidden, bias=False)
        self.w_up = nn.Linear(cfg.d_model, cfg.ffn_hidden, bias=False)
        self.out_proj = nn.Linear(cfg.ffn_hidden, cfg.d_model, bias=False)
        self.dropout = nn.Dropout(cfg.dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.dropout(self.out_proj(F.silu(self.w_gate(x)) * self.w_up(x)))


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
        self.z_loss_weight = cfg.z_loss_weight
        self.router = nn.Linear(cfg.d_model, cfg.n_experts, bias=False)
        self.experts = nn.ModuleList(SwiGLU(cfg) for _ in range(cfg.n_experts))
        self.aux_loss = None

        # Expert kullanım yoğunluğu takibi
        self.register_buffer("expert_counts", torch.zeros(cfg.n_experts, dtype=torch.long), persistent=False)
        self.register_buffer("expert_prob_sums", torch.zeros(cfg.n_experts, dtype=torch.float32), persistent=False)
        self.track_experts = False

    def reset_expert_stats(self) -> None:
        self.expert_counts.zero_()
        self.expert_prob_sums.zero_()

    def expert_usage_stats(self) -> dict[str, list[float]]:
        total = self.expert_counts.sum().item()
        if total == 0:
            return {
                "selection_pct": [0.0] * self.n_experts,
                "avg_weight_pct": [0.0] * self.n_experts,
            }
        sel_pct = [round(c / total * 100.0, 2) for c in self.expert_counts.tolist()]
        weight_total = self.expert_prob_sums.sum().item()
        w_pct = [round(w / max(weight_total, 1e-9) * 100.0, 2) for w in self.expert_prob_sums.tolist()]
        return {"selection_pct": sel_pct, "avg_weight_pct": w_pct}

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T, C = x.shape
        flat = x.reshape(-1, C)
        router_logits = self.router(flat).float()
        probs = F.softmax(router_logits, dim=-1)
        top_p, top_i = probs.topk(self.top_k, dim=-1)
        if self.top_k > 1:
            top_p = top_p / top_p.sum(dim=-1, keepdim=True)

        if self.track_experts:
            with torch.no_grad():
                self.expert_counts += torch.bincount(top_i.reshape(-1), minlength=self.n_experts)
                self.expert_prob_sums.scatter_add_(0, top_i.reshape(-1), top_p.reshape(-1))

        out = torch.zeros_like(flat)
        for e, expert in enumerate(self.experts):
            token_idx, slot = (top_i == e).nonzero(as_tuple=True)
            if token_idx.numel() == 0:
                continue
            y = expert(flat[token_idx]) * top_p[token_idx, slot, None]
            out.index_add_(0, token_idx, y.to(out.dtype))

        # Load-balancing loss + Router Z-loss
        frac = F.one_hot(top_i, self.n_experts).float().sum(dim=1).mean(dim=0) / self.top_k
        lb_loss = self.n_experts * (frac * probs.mean(dim=0)).sum()
        z_loss = torch.logsumexp(router_logits, dim=-1).pow(2).mean()
        self.aux_loss = lb_loss + self.z_loss_weight * z_loss
        return out.view(B, T, C)


class Block(nn.Module):
    def __init__(self, cfg: ModelConfig) -> None:
        super().__init__()
        self.attn_norm = RMSNorm(cfg.d_model, cfg.norm_eps)
        self.attn = CausalSelfAttention(cfg)
        self.ffn_norm = RMSNorm(cfg.d_model, cfg.norm_eps)
        self.ffn = build_ffn(cfg)

    def forward(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        kv_cache: tuple[torch.Tensor, torch.Tensor] | None = None,
    ) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor] | None]:
        attn_out, new_cache = self.attn(self.attn_norm(x), cos, sin, kv_cache=kv_cache)
        x = x + attn_out
        x = x + self.ffn(self.ffn_norm(x))
        return x, new_cache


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
        B, T = idx.shape
        if T > self.cfg.max_seq_len:
            raise ValueError(f"sequence length {T} > max_seq_len {self.cfg.max_seq_len}")
        x = self.emb_dropout(self.tok_emb(idx))
        for block in self.blocks:
            x, _ = block(x, self.rope_cos, self.rope_sin)
        logits = self.lm_head(self.final_norm(x))
        loss = None
        if targets is not None:
            loss = F.cross_entropy(logits.view(-1, logits.size(-1)).float(), targets.view(-1))
        return logits, loss

    def aux_loss(self) -> torch.Tensor | None:
        terms = [b.ffn.aux_loss for b in self.blocks if getattr(b.ffn, "aux_loss", None) is not None]
        return sum(terms) if terms else None

    def param_counts(self) -> dict[str, int]:
        total = sum(p.numel() for p in self.parameters())
        embedding = self.tok_emb.weight.numel()
        non_embedding = total - embedding

        expert_params = sum(p.numel() for name, p in self.named_parameters() if ".experts." in name)
        if expert_params > 0 and self.cfg.ffn_type == "moe":
            inactive_expert_params = int(expert_params * (1.0 - self.cfg.moe_top_k / self.cfg.n_experts))
        else:
            inactive_expert_params = 0

        counts = {
            "total": total,
            "embedding": embedding,
            "non_embedding": non_embedding,
            "active_total": total - inactive_expert_params,
            "active_non_embedding": non_embedding - inactive_expert_params,
            "expert_total": expert_params,
        }
        if not self.cfg.tie_embeddings:
            counts["lm_head"] = self.lm_head.weight.numel()
        return counts

    def set_expert_tracking(self, enabled: bool, reset: bool = False) -> None:
        for b in self.blocks:
            if hasattr(b.ffn, "expert_counts"):
                if reset:
                    b.ffn.reset_expert_stats()
                b.ffn.track_experts = enabled

    def get_expert_report(self) -> dict[str, dict[str, list[float]]]:
        report = {}
        for idx, b in enumerate(self.blocks):
            if hasattr(b.ffn, "expert_usage_stats"):
                report[f"layer_{idx}"] = b.ffn.expert_usage_stats()
        return report

    @torch.no_grad()
    def generate(
        self,
        idx: torch.Tensor,
        max_new_tokens: int,
        temperature: float = 1.0,
        top_k: int | None = None,
        eos_id: int | None = None,
    ) -> torch.Tensor:
        """KV-cache destekli hızlı autoregressive sampling."""
        was_training = self.training
        self.eval()
        finished = torch.zeros(idx.size(0), dtype=torch.bool, device=idx.device)
        kv_caches: list[tuple[torch.Tensor, torch.Tensor] | None] = [None] * len(self.blocks)

        for step in range(max_new_tokens):
            if step == 0:
                inp = idx[:, -self.cfg.max_seq_len :]
            else:
                inp = idx[:, -1:]
                # Eğer toplam cache max_seq_len sınırına ulaştıysa RoPE pozisyonlarının taşmaması için sıfırla
                if kv_caches[0] is not None and kv_caches[0][0].size(2) >= self.cfg.max_seq_len:
                    kv_caches = [None] * len(self.blocks)
                    inp = idx[:, -self.cfg.max_seq_len :]

            x = self.emb_dropout(self.tok_emb(inp))
            for i, block in enumerate(self.blocks):
                x, kv_caches[i] = block(x, self.rope_cos, self.rope_sin, kv_cache=kv_caches[i])
            logits = self.lm_head(self.final_norm(x))[:, -1, :].float()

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
