"""Algebraic invariant & structural parity tests for He et al. (2021) Unified PEFT."""

from __future__ import annotations

import pytest
import torch
from torch import nn
from transformers import Qwen2Config, Qwen2ForCausalLM

from peft_qlora.config import UnifiedPEFTConfig
from peft_qlora.peft import (
    BackboneDims,
    LoRALinear,
    ParallelAdapterWrapper,
    SequentialAdapterWrapper,
    UnifiedPEFTModel,
    analytical_adapter_params,
    analytical_lora_params,
    analytical_prefix_params,
    gated_prefix_attention_decomposition,
)
from peft_qlora.quantization import NF4Linear


def _make_tiny_qwen2() -> tuple[Qwen2ForCausalLM, BackboneDims]:
    dims = BackboneDims(
        num_layers=2,
        hidden_size=64,
        intermediate_size=128,
        num_attention_heads=4,
        num_key_value_heads=2,
        vocab_size=128,
    )
    cfg = Qwen2Config(
        vocab_size=dims.vocab_size,
        hidden_size=dims.hidden_size,
        intermediate_size=dims.intermediate_size,
        num_hidden_layers=dims.num_layers,
        num_attention_heads=dims.num_attention_heads,
        num_key_value_heads=dims.num_key_value_heads,
    )
    return Qwen2ForCausalLM(cfg), dims


def test_he2021_eq5_prefix_gated_attention_equivalence() -> None:
    """Prove He et al. (2021) Eq. (3)-(5): Prefix-Tuning == Softmax-Gated Parallel Adapter."""
    torch.manual_seed(7)
    B, H, S, L_p, D = 3, 4, 10, 6, 16
    q = torch.randn(B, H, S, D, dtype=torch.float64)
    k = torch.randn(B, H, S, D, dtype=torch.float64)
    v = torch.randn(B, H, S, D, dtype=torch.float64)
    p_k = torch.randn(B, H, L_p, D, dtype=torch.float64)
    p_v = torch.randn(B, H, L_p, D, dtype=torch.float64)

    causal = torch.triu(torch.full((S, S), float("-inf"), dtype=torch.float64), diagonal=1)
    causal = causal.view(1, 1, S, S)

    concat_out, gated_out, lambda_gate = gated_prefix_attention_decomposition(
        q, k, v, p_k, p_v, causal_mask=causal
    )
    assert lambda_gate.shape == (B, H, S, 1)
    assert torch.all((lambda_gate >= 0.0) & (lambda_gate <= 1.0))
    assert torch.allclose(concat_out, gated_out, atol=1e-10, rtol=1e-10)


def test_zero_init_identity_invariance() -> None:
    """At step t=0, LoRA, Sequential Adapter, and Parallel Adapter must be exact no-ops."""
    torch.manual_seed(11)
    x = torch.randn(2, 5, 32)
    base = nn.Linear(32, 32)
    expected = base(x)

    lora = LoRALinear(base, rank=8, alpha=16.0, dropout=0.1)
    seq_ad = SequentialAdapterWrapper(base, hidden_size=32, bottleneck_dim=8, scaling=4.0)
    par_ad = ParallelAdapterWrapper(base, hidden_size=32, bottleneck_dim=8, scaling=4.0)

    assert torch.equal(lora(x), expected)
    assert torch.equal(seq_ad(x), expected)
    assert torch.equal(par_ad(x), expected)


def test_lora_weight_merge_equivalence_dense_and_nf4() -> None:
    """Merged `nn.Linear` must match unmerged `LoRALinear` on both dense and NF4 base layers."""
    torch.manual_seed(19)
    x = torch.randn(4, 7, 64)
    dense_base = nn.Linear(64, 48, bias=True)

    # 1. Dense LoRA merge
    lora_dense = LoRALinear(dense_base, rank=8, alpha=24.0, dropout=0.0).eval()
    nn.init.normal_(lora_dense.lora_B, std=0.05)
    unmerged_out = lora_dense(x)
    merged_dense = lora_dense.merge_weights()
    assert torch.allclose(unmerged_out, merged_dense(x), atol=1e-5, rtol=1e-5)

    # 2. 4-bit NF4 QLoRA merge (FP16 compute)
    x_fp16 = x.to(torch.float16)
    nf4_base = NF4Linear.from_linear(dense_base, block_size=64, double_quant=True)
    qlora = LoRALinear(nf4_base, rank=8, alpha=24.0, dropout=0.0).eval()
    nn.init.normal_(qlora.lora_B, std=0.05)
    unmerged_q_out = qlora(x_fp16)
    merged_q = qlora.merge_weights()
    assert torch.allclose(unmerged_q_out, merged_q(x_fp16), atol=2e-3, rtol=2e-3)


def test_left_padded_batched_decode_rope_invariance() -> None:
    """Left-padded batched forward + KV-cache decode with MAM Adapter must match single sequence."""
    torch.manual_seed(23)
    base, _ = _make_tiny_qwen2()
    peft_cfg = UnifiedPEFTConfig(
        method="mam_adapter",
        prefix_length=5,
        prefix_mid_dim=32,
        bottleneck_dim=12,
        adapter_dropout=0.0,
    )
    model = UnifiedPEFTModel(base, peft_cfg).eval()
    # Give non-zero FFN adapter weights so both branches actively contribute
    for mod in model.modules():
        if isinstance(mod, ParallelAdapterWrapper):
            nn.init.normal_(mod.adapter.up_proj.weight, std=0.05)

    short_seq = torch.tensor([[10, 20, 30]])
    out_single = model(input_ids=short_seq, attention_mask=torch.ones_like(short_seq), use_cache=True)
    cache_single = model.extract_cache(out_single)
    step2_single = model(
        input_ids=torch.tensor([[40]]),
        attention_mask=torch.ones((1, 5 + 3 + 1), dtype=torch.long),
        past_cache=cache_single,
        use_cache=True,
    )

    batch_ids = torch.tensor([[0, 0, 0, 10, 20, 30], [4, 5, 6, 10, 20, 30]])
    batch_mask = torch.tensor([[0, 0, 0, 1, 1, 1], [1, 1, 1, 1, 1, 1]])
    out_batch = model(input_ids=batch_ids, attention_mask=batch_mask, use_cache=True)
    cache_batch = model.extract_cache(out_batch)

    ext_mask = torch.cat(
        [
            torch.ones((2, 5), dtype=torch.long),
            batch_mask,
            torch.ones((2, 1), dtype=torch.long),
        ],
        dim=1,
    )
    step2_batch = model(
        input_ids=torch.tensor([[40], [41]]),
        attention_mask=ext_mask,
        past_cache=cache_batch,
        use_cache=True,
    )

    assert torch.allclose(out_single.logits[0, -1], out_batch.logits[0, -1], atol=1e-5)
    assert torch.allclose(step2_single.logits[0, -1], step2_batch.logits[0, -1], atol=1e-5)


@pytest.mark.parametrize(
    "method",
    ["lora", "sequential_adapter", "parallel_adapter", "prefix_tuning", "mam_adapter"],
)
def test_analytical_budget_equations_match_actual_modules(method: str) -> None:
    """Analytical parameter formulas in `budget.py` must match actual PyTorch parameter counts."""
    base, dims = _make_tiny_qwen2()
    cfg = UnifiedPEFTConfig(
        method=method,  # type: ignore[arg-type]
        rank=6,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
        bottleneck_dim=10,
        adapter_target="ffn",
        prefix_length=8,
        prefix_mid_dim=32,
        use_prefix_mlp=True,
    )
    model = UnifiedPEFTModel(base, cfg)
    summary = model.parameter_summary()

    if method == "lora":
        expected = analytical_lora_params(dims, rank=6, target_modules=cfg.target_modules)
        assert summary.trainable_params == expected
    elif method in {"sequential_adapter", "parallel_adapter"}:
        expected = analytical_adapter_params(dims, bottleneck_dim=10, adapter_target="ffn")
        assert summary.trainable_params == expected
    elif method == "prefix_tuning":
        expected_train = analytical_prefix_params(dims, prefix_length=8, use_mlp=True, mid_dim=32)
        expected_folded = analytical_prefix_params(dims, prefix_length=8, use_mlp=False)
        assert summary.trainable_params == expected_train
        assert summary.effective_inference_trainable_params == expected_folded
    elif method == "mam_adapter":
        expected_train = analytical_prefix_params(
            dims, prefix_length=8, use_mlp=True, mid_dim=32
        ) + analytical_adapter_params(dims, bottleneck_dim=10, adapter_target="ffn")
        expected_folded = analytical_prefix_params(
            dims, prefix_length=8, use_mlp=False
        ) + analytical_adapter_params(dims, bottleneck_dim=10, adapter_target="ffn")
        assert summary.trainable_params == expected_train
        assert summary.effective_inference_trainable_params == expected_folded
