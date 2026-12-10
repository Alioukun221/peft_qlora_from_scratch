"""Analytical parameter-budget equations & iso-parameter solver for He et al. (2021) ablations.

To compare LoRA, Bottleneck Adapters, Prefix-Tuning, and MAM Adapter fairly, He et al. (2021)
match the *effective trainable/inference parameter budget* across methods. This module computes
analytical parameter counts and solves for ranks/bottlenecks matching a target budget ratio.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class BackboneDims:
    """Structural dimensions of a decoder-only Transformer (MHA or GQA + SwiGLU/MLP)."""

    num_layers: int
    hidden_size: int
    intermediate_size: int
    num_attention_heads: int
    num_key_value_heads: int
    vocab_size: int = 151936

    @property
    def head_dim(self) -> int:
        return self.hidden_size // self.num_attention_heads

    @property
    def kv_dim(self) -> int:
        return self.num_key_value_heads * self.head_dim


def analytical_lora_params(
    dims: BackboneDims,
    rank: int,
    target_modules: list[str],
) -> int:
    """Exact trainable parameter count for LoRA across selected projection matrices."""
    proj_shapes: dict[str, tuple[int, int]] = {
        "q_proj": (dims.hidden_size, dims.hidden_size),
        "k_proj": (dims.hidden_size, dims.kv_dim),
        "v_proj": (dims.hidden_size, dims.kv_dim),
        "o_proj": (dims.hidden_size, dims.hidden_size),
        "gate_proj": (dims.hidden_size, dims.intermediate_size),
        "up_proj": (dims.hidden_size, dims.intermediate_size),
        "down_proj": (dims.intermediate_size, dims.hidden_size),
    }
    per_layer = 0
    for mod in target_modules:
        if mod not in proj_shapes:
            raise ValueError(f"Unknown target module '{mod}'. Known: {list(proj_shapes)}")
        d_in, d_out = proj_shapes[mod]
        per_layer += rank * (d_in + d_out)
    return dims.num_layers * per_layer


def analytical_adapter_params(
    dims: BackboneDims,
    bottleneck_dim: int,
    adapter_target: str = "ffn",
) -> int:
    """Exact trainable parameter count for Sequential or Parallel Bottleneck Adapters."""
    mult = 2 if adapter_target == "both" else 1
    return dims.num_layers * mult * (2 * dims.hidden_size * bottleneck_dim)


def analytical_prefix_params(
    dims: BackboneDims,
    prefix_length: int,
    use_mlp: bool = False,
    mid_dim: int = 256,
) -> int:
    """Trainable (or folded inference) parameter count for Prefix-Tuning."""
    kv_total = dims.num_layers * 2 * dims.kv_dim
    if not use_mlp:
        return prefix_length * kv_total
    # Embedding (l * d) + Linear1 (d * m + m) + Linear2 (m * kv_total + kv_total)
    return (
        prefix_length * dims.hidden_size
        + (dims.hidden_size * mid_dim + mid_dim)
        + (mid_dim * kv_total + kv_total)
    )


def solve_iso_parameter_configs(
    dims: BackboneDims,
    target_trainable_params: int,
    mam_prefix_length: int = 16,
) -> dict[str, dict[str, int]]:
    """Solve for LoRA rank, Adapter bottleneck, and MAM bottleneck matching `target_trainable_params`.

    Note: Prefix-Tuning's folded inference footprint (`2 * L * l * d_kv`) is matched here when
    allocating the remaining FFN parallel adapter budget in MAM, mirroring He et al. (2021, Sec. 4).
    """
    attn_mods = ["q_proj", "k_proj", "v_proj", "o_proj"]
    all_mods = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]

    unit_lora_attn = analytical_lora_params(dims, rank=1, target_modules=attn_mods)
    unit_lora_all = analytical_lora_params(dims, rank=1, target_modules=all_mods)
    unit_ffn_adapter = analytical_adapter_params(dims, bottleneck_dim=1, adapter_target="ffn")
    unit_prefix_folded = analytical_prefix_params(dims, prefix_length=1, use_mlp=False)

    mam_prefix_folded = mam_prefix_length * unit_prefix_folded
    remaining_for_mam_ffn = max(target_trainable_params - mam_prefix_folded, unit_ffn_adapter)

    return {
        "lora_attn": {"rank": max(1, round(target_trainable_params / unit_lora_attn))},
        "lora_all": {"rank": max(1, round(target_trainable_params / unit_lora_all))},
        "parallel_adapter_ffn": {
            "bottleneck_dim": max(1, round(target_trainable_params / unit_ffn_adapter))
        },
        "prefix_tuning_folded": {
            "prefix_length": max(1, round(target_trainable_params / unit_prefix_folded))
        },
        "mam_adapter": {
            "prefix_length": mam_prefix_length,
            "bottleneck_dim": max(1, round(remaining_for_mam_ffn / unit_ffn_adapter)),
        },
    }
