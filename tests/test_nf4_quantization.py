"""Unit & numerical error-bound tests for from-scratch 4-bit NormalFloat (NF4) & Double Quantization."""

from __future__ import annotations

import torch
from torch import nn

from peft_qlora.quantization import (
    NF4Linear,
    build_nf4_codebook,
    dequantize_nf4,
    pack_4bit,
    quantize_nf4,
    unpack_4bit,
)


def test_nf4_codebook_properties() -> None:
    cb = build_nf4_codebook()
    assert cb.shape == (16,)
    # Strictly increasing in [-1, 1] with exact 0.0 entry
    assert torch.all(cb[1:] > cb[:-1])
    assert torch.isclose(cb[0], torch.tensor(-1.0), atol=1e-6)
    assert torch.isclose(cb[-1], torch.tensor(1.0), atol=1e-6)
    assert (cb == 0.0).sum().item() == 1


def test_pack_unpack_4bit_roundtrip_even_and_odd() -> None:
    for length in (128, 129, 513):
        idx = torch.randint(0, 16, (length,), dtype=torch.uint8)
        packed = pack_4bit(idx)
        assert packed.dtype == torch.uint8
        assert packed.numel() == (length + 1) // 2
        unpacked = unpack_4bit(packed, length)
        assert torch.equal(idx, unpacked)


def test_nf4_beats_uniform_int4_on_gaussian_weights() -> None:
    """Information-theoretic NF4 quantiles must yield strictly lower RMSE than uniform INT4 on N(0, sigma^2)."""
    torch.manual_seed(123)
    w = torch.randn(512, 512, dtype=torch.float32) * 0.03
    block_size = 64

    packed, state = quantize_nf4(w, block_size=block_size, double_quant=True)
    w_nf4 = dequantize_nf4(packed, state, target_dtype=torch.float32)
    nf4_rmse = (w - w_nf4).pow(2).mean().sqrt().item()

    # Uniform 16-bin symmetric [-1, 1] blockwise baseline
    blocks = w.reshape(-1, block_size)
    c1 = blocks.abs().amax(dim=-1, keepdim=True).clamp_min(1e-12)
    u_grid = torch.linspace(-1.0, 1.0, steps=16)
    u_mids = 0.5 * (u_grid[:-1] + u_grid[1:])
    u_idx = torch.bucketize((blocks / c1).contiguous(), u_mids)
    w_uniform = (u_grid[u_idx] * c1).reshape_as(w)
    uniform_rmse = (w - w_uniform).pow(2).mean().sqrt().item()

    assert nf4_rmse < uniform_rmse


def test_double_quantization_effective_bits_and_frozen_linear() -> None:
    """Verify Dettmers et al. (2023) bit-budget: ~4.50 bits (single) vs ~4.127 bits (Double Quant)."""
    torch.manual_seed(99)
    linear = nn.Linear(1024, 1024, bias=False)

    nf4_single = NF4Linear.from_linear(linear, block_size=64, double_quant=False)
    nf4_double = NF4Linear.from_linear(linear, block_size=64, double_quant=True, dq_block_size=256)

    # Single quant: 4.0 + 32/64 = 4.50 bits/weight
    assert abs(nf4_single.effective_bits_per_param() - 4.50) < 0.01
    # Double quant: 4.0 + 8/64 + 32/(64*256) = 4.12695 bits/weight (+ 1 scalar FP32 mean)
    assert abs(nf4_double.effective_bits_per_param() - 4.127) < 0.01
    assert sum(p.numel() for p in nf4_double.parameters()) == 0

    x = torch.randn(3, 10, 1024, dtype=torch.float16)
    y_ref = torch.nn.functional.linear(x.float(), linear.weight.detach().float())
    y_nf4 = nf4_double(x).float()
    rel_err = (y_ref - y_nf4).norm() / y_ref.norm()
    assert rel_err.item() < 0.12
