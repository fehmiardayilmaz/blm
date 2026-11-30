"""Sanity tests for the model. Run with:  pytest -q"""

import math
import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from model import LanguageModel, ModelConfig, RMSNorm, SwiGLU, apply_rope, precompute_rope, register_ffn  # noqa: E402


def small_cfg(**overrides) -> ModelConfig:
    base = dict(vocab_size=101, d_model=48, n_layers=2, n_heads=4, max_seq_len=32)
    base.update(overrides)
    return ModelConfig(**base)


def test_shapes_and_loss():
    torch.manual_seed(0)
    cfg = small_cfg()
    model = LanguageModel(cfg)
    idx = torch.randint(0, cfg.vocab_size, (3, 20))
    targets = torch.randint(0, cfg.vocab_size, (3, 20))
    logits, loss = model(idx, targets)
    assert logits.shape == (3, 20, cfg.vocab_size)
    # At initialisation the model is close to a uniform predictor: loss ~ ln(vocab).
    assert abs(loss.item() - math.log(cfg.vocab_size)) < 0.3


@pytest.mark.parametrize("use_sdpa", [True, False])
def test_causality(use_sdpa):
    """Changing a future token must not change logits at earlier positions."""
    torch.manual_seed(0)
    cfg = small_cfg(use_sdpa=use_sdpa)
    model = LanguageModel(cfg).eval()
    a = torch.randint(0, cfg.vocab_size, (1, 16))
    b = a.clone()
    b[0, 10] = (b[0, 10] + 1) % cfg.vocab_size
    la, _ = model(a)
    lb, _ = model(b)
    assert torch.allclose(la[:, :10], lb[:, :10], atol=1e-5)
    assert not torch.allclose(la[:, 10:], lb[:, 10:], atol=1e-5)


def test_manual_attention_matches_sdpa():
    torch.manual_seed(0)
    fused = LanguageModel(small_cfg(use_sdpa=True)).eval()
    manual = LanguageModel(small_cfg(use_sdpa=False)).eval()
    manual.load_state_dict(fused.state_dict())
    idx = torch.randint(0, 101, (2, 24))
    assert torch.allclose(fused(idx)[0], manual(idx)[0], atol=1e-5)


def test_rope_preserves_norm_and_is_relative():
    torch.manual_seed(0)
    head_dim, T = 16, 12
    cos, sin = precompute_rope(head_dim, T + 5)
    q = torch.randn(1, 1, T, head_dim)
    k = torch.randn(1, 1, T, head_dim)
    rq = apply_rope(q, cos[:T], sin[:T])
    assert torch.allclose(rq.norm(dim=-1), q.norm(dim=-1), atol=1e-5)
    # Dot products depend only on the position difference: shifting both
    # positions by the same offset leaves q_i . k_j unchanged.
    q0, k0 = q[..., :1, :].expand(-1, -1, T, -1), k[..., :1, :].expand(-1, -1, T, -1)
    a = apply_rope(q0, cos[:T], sin[:T]) * apply_rope(k0, cos[2 : T + 2], sin[2 : T + 2])
    b = apply_rope(q0, cos[3 : T + 3], sin[3 : T + 3]) * apply_rope(k0, cos[5 : T + 5], sin[5 : T + 5])
    assert torch.allclose(a.sum(-1), b.sum(-1), atol=1e-4)


def test_rmsnorm_output_has_unit_rms():
    x = torch.randn(4, 7, 32) * 13.0
    y = RMSNorm(32)(x)
    assert torch.allclose(y.pow(2).mean(-1).sqrt(), torch.ones(4, 7), atol=1e-4)


def test_param_counts_and_tying():
    cfg = small_cfg()
    tied = LanguageModel(cfg)
    assert tied.lm_head.weight is tied.tok_emb.weight
    counts = tied.param_counts()
    emb = cfg.vocab_size * cfg.d_model
    per_layer = 4 * cfg.d_model**2 + 3 * cfg.d_model * cfg.ffn_hidden + 2 * cfg.d_model
    assert counts["embedding"] == emb
    assert counts["non_embedding"] == cfg.n_layers * per_layer + cfg.d_model
    assert counts["total"] == counts["embedding"] + counts["non_embedding"]

    untied = LanguageModel(small_cfg(tie_embeddings=False))
    assert untied.param_counts()["total"] == counts["total"] + emb


def test_default_ffn_hidden():
    assert ModelConfig(d_model=384, n_heads=6).ffn_hidden == 1024
    assert ModelConfig(d_model=768, n_heads=12).ffn_hidden == 2048


def test_generate_and_eos():
    torch.manual_seed(0)
    cfg = small_cfg()
    model = LanguageModel(cfg)
    start = torch.randint(0, cfg.vocab_size, (2, 4))
    out = model.generate(start, max_new_tokens=40, temperature=0.8, top_k=10)
    assert out.shape == (2, 44)  # longer than max_seq_len -> context is cropped
    assert torch.equal(out[:, :4], start)
    greedy_a = model.generate(start, max_new_tokens=5, temperature=0)
    greedy_b = model.generate(start, max_new_tokens=5, temperature=0)
    assert torch.equal(greedy_a, greedy_b)


def test_ffn_registry_and_aux_loss():
    """A custom FFN can be plugged in by name and can expose an auxiliary loss."""

    @register_ffn("test_ffn_with_aux")
    class FFNWithAux(SwiGLU):
        def forward(self, x):
            out = super().forward(x)
            self.aux_loss = out.pow(2).mean()
            return out

    dense = LanguageModel(small_cfg())
    custom = LanguageModel(small_cfg(ffn_type="test_ffn_with_aux"))
    idx = torch.randint(0, 101, (2, 8))
    dense(idx)
    custom(idx)
    assert dense.aux_loss() is None
    aux = custom.aux_loss()
    assert aux is not None and aux.requires_grad and aux.ndim == 0
    with pytest.raises(ValueError):
        LanguageModel(small_cfg(ffn_type="does_not_exist"))
