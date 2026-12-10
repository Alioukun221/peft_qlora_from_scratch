"""Prefix-Tuning (Li & Liang, 2021) & He et al. (2021) Softmax-Gated Attention Equivalence.

He et al. (2021, Eq. 3-5) prove that prepending `l` learnable key/value vectors (P_K, P_V) to
(K, V) in Multi-Head / Grouped-Query Attention is algebraically equivalent to a parallel
data-dependent gated adapter on the attention output:

    Attn(Q, [P_K; K], [P_V; V]) = (1 - lambda(x)) * Attn(Q, K, V) + lambda(x) * Attn(Q, P_K, P_V)

where:
    lambda(x) = sum_i exp(Q P_{K,i}^T / sqrt(d_h)) /
                (sum_i exp(Q P_{K,i}^T / sqrt(d_h)) + sum_j exp(Q K_j^T / sqrt(d_h))).

This module implements:
  1. `PrefixEncoder` compatible with modern Grouped-Query Attention (GQA) backbones
     (e.g., Qwen2.5, Llama-3.2, SmolLM2) and `transformers.DynamicCache`.
  2. MLP reparameterization during optimization (`E -> Linear -> Tanh -> Linear`) with exact
     inference-time weight folding (`export_folded_kv()`) down to `2 * L * l * n_kv * d_h` floats.
  3. `gated_prefix_attention_decomposition()`, used by our test suite to verify He et al. (2021)
     Eq. (5) to machine precision (< 1e-6).
"""

from __future__ import annotations

import math
import torch
from torch import Tensor, nn
from transformers import DynamicCache


class PrefixEncoder(nn.Module):
    """Generates per-layer virtual `(P_K, P_V)` prefix states for MHA / GQA causal Transformers."""

    def __init__(
        self,
        num_layers: int,
        num_kv_heads: int,
        head_dim: int,
        hidden_size: int,
        prefix_length: int = 16,
        mid_dim: int = 256,
        dropout: float = 0.0,
        use_mlp: bool = True,
    ) -> None:
        super().__init__()
        if prefix_length <= 0:
            raise ValueError(f"prefix_length must be > 0, got {prefix_length}")

        self.num_layers = num_layers
        self.num_kv_heads = num_kv_heads
        self.head_dim = head_dim
        self.hidden_size = hidden_size
        self.prefix_length = prefix_length
        self.mid_dim = mid_dim
        self.use_mlp = use_mlp

        kv_total_dim = num_layers * 2 * num_kv_heads * head_dim
        self.register_buffer(
            "prefix_tokens", torch.arange(prefix_length, dtype=torch.long), persistent=False
        )

        if use_mlp:
            self.embedding = nn.Embedding(prefix_length, hidden_size, dtype=torch.float32)
            self.mlp = nn.Sequential(
                nn.Linear(hidden_size, mid_dim, dtype=torch.float32),
                nn.Tanh(),
                nn.Linear(mid_dim, kv_total_dim, dtype=torch.float32),
            )
            # Small output initialization prevents initial prefix keys from saturating softmax gate lambda(x)
            nn.init.normal_(self.embedding.weight, mean=0.0, std=0.02)
            nn.init.normal_(self.mlp[2].weight, mean=0.0, std=0.02)
            nn.init.zeros_(self.mlp[2].bias)
        else:
            self.direct_kv = nn.Parameter(
                torch.randn(prefix_length, kv_total_dim, dtype=torch.float32) * 0.02
            )

        self.dropout = nn.Dropout(p=dropout) if dropout > 0.0 else nn.Identity()

    def effective_inference_params(self) -> int:
        """Number of parameters after folding the training-time MLP into static `(P_K, P_V)` tensors."""
        return self.prefix_length * self.num_layers * 2 * self.num_kv_heads * self.head_dim

    def compute_raw_kv(self) -> Tensor:
        """Return unbatched prefix tensor of shape `(prefix_len, num_layers, 2, num_kv_heads, head_dim)`."""
        if self.use_mlp:
            emb = self.embedding(self.prefix_tokens)
            flat = self.mlp(emb)
        else:
            flat = self.direct_kv
        flat = self.dropout(flat)
        return flat.view(
            self.prefix_length,
            self.num_layers,
            2,
            self.num_kv_heads,
            self.head_dim,
        )

    @torch.no_grad()
    def export_folded_kv(self, dtype: torch.dtype = torch.float16) -> Tensor:
        """Fold the MLP reparameterization into a static `(num_layers, 2, num_kv_heads, prefix_len, head_dim)` tensor."""
        was_training = self.training
        self.eval()
        raw = self.compute_raw_kv()  # (l, L, 2, n_kv, d_h)
        folded = raw.permute(1, 2, 3, 0, 4).contiguous().to(dtype=dtype)
        if was_training:
            self.train()
        return folded

    def build_cache(self, batch_size: int, target_dtype: torch.dtype) -> DynamicCache:
        """Materialize a `DynamicCache` populated with `(P_K, P_V)` for all `num_layers` layers."""
        raw = self.compute_raw_kv().to(dtype=target_dtype)
        # Permute to (num_layers, 2, 1, num_kv_heads, prefix_len, head_dim) then expand across batch
        per_layer = raw.permute(1, 2, 3, 0, 4).unsqueeze(2)
        per_layer = per_layer.expand(-1, -1, batch_size, -1, -1, -1)

        cache = DynamicCache()
        for layer_idx in range(self.num_layers):
            pk = per_layer[layer_idx, 0].contiguous()  # (B, n_kv_heads, l, d_h)
            pv = per_layer[layer_idx, 1].contiguous()  # (B, n_kv_heads, l, d_h)
            cache.update(pk, pv, layer_idx)
        return cache


def gated_prefix_attention_decomposition(
    q: Tensor,
    k: Tensor,
    v: Tensor,
    p_k: Tensor,
    p_v: Tensor,
    causal_mask: Tensor | None = None,
) -> tuple[Tensor, Tensor, Tensor]:
    """Verify He et al. (2021) Eq. (3)-(5): concatenated prefix attention == convex gated sum.

    Args:
        q: Query tensor `(B, H, S, D)`
        k, v: Content key/value tensors `(B, H, S, D)`
        p_k, p_v: Prefix key/value tensors `(B, H, L_p, D)`
        causal_mask: Optional additive mask `(1, 1, S, S)` for content tokens (`0.0` or `-inf`).

    Returns:
        `(concat_out, gated_out, lambda_gate)` where `concat_out` and `gated_out` match to < 1e-6.
    """
    scale = 1.0 / math.sqrt(q.size(-1))

    # 1. Standard Prefix-Tuning formulation: concatenate [P_K; K] and [P_V; V]
    k_cat = torch.cat([p_k, k], dim=-2)  # (B, H, L_p + S, D)
    v_cat = torch.cat([p_v, v], dim=-2)
    scores_cat = torch.matmul(q, k_cat.transpose(-2, -1)) * scale
    if causal_mask is not None:
        prefix_zeros = torch.zeros(
            (1, 1, q.size(-2), p_k.size(-2)), dtype=scores_cat.dtype, device=scores_cat.device
        )
        full_mask = torch.cat([prefix_zeros, causal_mask], dim=-1)
        scores_cat = scores_cat + full_mask
    attn_cat = torch.softmax(scores_cat, dim=-1)
    concat_out = torch.matmul(attn_cat, v_cat)

    # 2. He et al. (2021) Unified Gated Adapter formulation (Eq. 5):
    #    h_out = (1 - lambda(x)) * Attn(Q, K, V) + lambda(x) * Attn(Q, P_K, P_V)
    scores_content = torch.matmul(q, k.transpose(-2, -1)) * scale
    if causal_mask is not None:
        scores_content = scores_content + causal_mask
    scores_prefix = torch.matmul(q, p_k.transpose(-2, -1)) * scale

    # Stabilized log-sum-exp computation of scalar gate lambda(x) per (B, H, S, 1)
    lse_prefix = torch.logsumexp(scores_prefix, dim=-1, keepdim=True)
    lse_content = torch.logsumexp(scores_content, dim=-1, keepdim=True)
    lse_total = torch.logaddexp(lse_prefix, lse_content)
    lambda_gate = torch.exp(lse_prefix - lse_total)  # (B, H, S, 1)

    h_content = torch.matmul(torch.softmax(scores_content, dim=-1), v)
    delta_h_prefix = torch.matmul(torch.softmax(scores_prefix, dim=-1), p_v)
    gated_out = (1.0 - lambda_gate) * h_content + lambda_gate * delta_h_prefix

    return concat_out, gated_out, lambda_gate
