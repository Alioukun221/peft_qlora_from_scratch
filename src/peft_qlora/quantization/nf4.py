"""Pure-PyTorch 4-bit NormalFloat (NF4) & Double Quantization (Dettmers et al., 2023).

Implements information-theoretically optimal 4-bit normal quantile quantization from scratch:
  1. Asymmetric 16-level NF4 codebook derived from N(0, 1) inverse CDF with exact 0.0 representation.
  2. Contiguous blockwise absmax normalization (default B1 = 64 weights/block).
  3. Double Quantization (DQ) compressing FP32 block scales c1 into INT8 with super-block
     FP32 scales c2 (default B2 = 256), reducing metadata from 0.500 to 0.127 bits/param.
  4. Bit-packed uint8 storage (two 4-bit indices per byte) and drop-in frozen `NF4Linear`.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
import torch
from torch import Tensor, nn
import torch.nn.functional as F


def _normal_icdf(p: Tensor) -> Tensor:
    """Inverse CDF (probit) of standard normal N(0, 1): Phi^{-1}(p) = sqrt(2) * erfinv(2p - 1)."""
    return math.sqrt(2.0) * torch.erfinv(2.0 * p - 1.0)


def build_nf4_codebook(offset: float = 0.9677083, dtype: torch.dtype = torch.float32) -> Tensor:
    """Derive the 16-entry NormalFloat4 (NF4) codebook in [-1, 1] with an exact 0.0 bin.

    Following Dettmers et al. (2023, Sec. 2.1):
      - To ensure an exact 0 representation for zero-padding/sparsity while allocating 2^4 = 16
        bins across [-1, 1], the negative half uses 2^3 = 8 quantiles (7 negative + 0) and the
        positive half uses 2^3 + 1 = 9 quantiles (0 + 8 positive), sharing the single 0.0 entry.
      - Probability endpoints are bounded by `offset` (~0.9677083, i.e. 1 - 1/(2*31)).
    """
    # Positive side: 9 quantile midpoints on [0.5, offset] -> normalize so max == +1.0, first == 0.0
    p_pos = torch.linspace(0.5, offset, steps=9, dtype=torch.float64)
    q_pos = _normal_icdf(p_pos)
    q_pos[0] = 0.0
    q_pos = q_pos / q_pos[-1].abs()

    # Negative side: 8 quantile midpoints on [1 - offset, 0.5] -> normalize so min == -1.0, last == 0.0
    p_neg = torch.linspace(1.0 - offset, 0.5, steps=8, dtype=torch.float64)
    q_neg = _normal_icdf(p_neg)
    q_neg[-1] = 0.0
    q_neg = q_neg / q_neg[0].abs()

    # Merge negative[:-1] (7 values) + [0.0] + positive[1:] (8 values) = 16 sorted values in [-1, 1]
    codebook = torch.cat([q_neg[:-1], torch.zeros(1, dtype=torch.float64), q_pos[1:]], dim=0)
    return codebook.to(dtype=dtype)


def pack_4bit(indices: Tensor) -> Tensor:
    """Pack a 1D uint8 tensor of 4-bit indices (values in 0..15) into half-length uint8 bytes."""
    flat = indices.reshape(-1).to(torch.uint8)
    if flat.numel() % 2 != 0:
        flat = F.pad(flat, (0, 1), value=0)
    high = (flat[0::2] & 0x0F) << 4
    low = flat[1::2] & 0x0F
    return (high | low).contiguous()


def unpack_4bit(packed: Tensor, numel: int) -> Tensor:
    """Unpack bit-packed uint8 bytes back into `numel` 4-bit uint8 indices (0..15)."""
    high = (packed >> 4) & 0x0F
    low = packed & 0x0F
    unpacked = torch.stack([high, low], dim=-1).reshape(-1)
    return unpacked[:numel]


@dataclass
class NF4QuantState:
    """Metadata required to reconstruct an NF4-quantized weight tensor."""

    original_shape: tuple[int, ...]
    numel: int
    block_size: int
    double_quant: bool
    dq_block_size: int
    codebook: Tensor
    # Single quantization stores FP32 absmax directly; Double Quantization stores int8 + c2 + mean
    absmax_fp32: Tensor | None = None
    dq_qscales_int8: Tensor | None = None
    dq_c2_fp32: Tensor | None = None
    dq_mean_fp32: Tensor | None = None

    def metadata_bytes(self) -> int:
        total = 0
        if self.absmax_fp32 is not None:
            total += self.absmax_fp32.numel() * self.absmax_fp32.element_size()
        if self.dq_qscales_int8 is not None:
            total += self.dq_qscales_int8.numel() * self.dq_qscales_int8.element_size()
        if self.dq_c2_fp32 is not None:
            total += self.dq_c2_fp32.numel() * self.dq_c2_fp32.element_size()
        if self.dq_mean_fp32 is not None:
            total += self.dq_mean_fp32.numel() * self.dq_mean_fp32.element_size()
        return total


def quantize_nf4(
    weight: Tensor,
    block_size: int = 64,
    double_quant: bool = True,
    dq_block_size: int = 256,
) -> tuple[Tensor, NF4QuantState]:
    """Quantize a floating-point tensor into bit-packed 4-bit NF4 + (optional) Double Quantization."""
    if block_size <= 0:
        raise ValueError(f"block_size must be positive, got {block_size}")

    device = weight.device
    orig_shape = tuple(weight.shape)
    numel = weight.numel()
    flat = weight.detach().to(torch.float32).reshape(-1)

    remainder = numel % block_size
    pad_len = (block_size - remainder) % block_size
    if pad_len > 0:
        flat = F.pad(flat, (0, pad_len), value=0.0)

    blocks = flat.reshape(-1, block_size)  # (num_blocks, block_size)
    c1 = blocks.abs().amax(dim=-1)  # (num_blocks,)
    safe_c1 = torch.where(c1 > 0.0, c1, torch.ones_like(c1))
    normalized = blocks / safe_c1.unsqueeze(-1)  # in [-1, 1]

    codebook = build_nf4_codebook(dtype=torch.float32).to(device)
    # Nearest-neighbor lookup via midpoint decision boundaries between sorted codebook entries
    midpoints = 0.5 * (codebook[:-1] + codebook[1:])  # (15,)
    q_indices = torch.bucketize(normalized.contiguous(), midpoints).to(torch.uint8)
    packed = pack_4bit(q_indices.reshape(-1)[:numel])

    if not double_quant:
        state = NF4QuantState(
            original_shape=orig_shape,
            numel=numel,
            block_size=block_size,
            double_quant=False,
            dq_block_size=dq_block_size,
            codebook=codebook,
            absmax_fp32=c1,
        )
        return packed, state

    # Double Quantization (Dettmers et al., 2023 Sec. 2.2): center c1 and quantize to symmetric INT8
    c1_mean = c1.mean()
    centered = c1 - c1_mean
    num_blocks = centered.numel()
    dq_rem = num_blocks % dq_block_size
    dq_pad = (dq_block_size - dq_rem) % dq_block_size
    if dq_pad > 0:
        centered_padded = F.pad(centered, (0, dq_pad), value=0.0)
    else:
        centered_padded = centered

    super_blocks = centered_padded.reshape(-1, dq_block_size)
    c2 = super_blocks.abs().amax(dim=-1)  # FP32 super-block scales
    safe_c2 = torch.where(c2 > 0.0, c2, torch.ones_like(c2))
    q_c1 = torch.round((super_blocks / safe_c2.unsqueeze(-1)) * 127.0).clamp(-127, 127).to(torch.int8)
    q_c1_flat = q_c1.reshape(-1)[:num_blocks].contiguous()

    state = NF4QuantState(
        original_shape=orig_shape,
        numel=numel,
        block_size=block_size,
        double_quant=True,
        dq_block_size=dq_block_size,
        codebook=codebook,
        dq_qscales_int8=q_c1_flat,
        dq_c2_fp32=c2.contiguous(),
        dq_mean_fp32=c1_mean.reshape(1),
    )
    return packed, state


def _reconstruct_block_scales(state: NF4QuantState) -> Tensor:
    """Reconstruct FP32 per-block absmax scales c1 from single or double quantization state."""
    if not state.double_quant:
        assert state.absmax_fp32 is not None
        return state.absmax_fp32

    assert (
        state.dq_qscales_int8 is not None
        and state.dq_c2_fp32 is not None
        and state.dq_mean_fp32 is not None
    )
    num_blocks = state.dq_qscales_int8.numel()
    dq_rem = num_blocks % state.dq_block_size
    dq_pad = (state.dq_block_size - dq_rem) % state.dq_block_size
    q_c1 = state.dq_qscales_int8.to(torch.float32)
    if dq_pad > 0:
        q_c1 = F.pad(q_c1, (0, dq_pad), value=0.0)

    super_blocks = q_c1.reshape(-1, state.dq_block_size)
    dequant_centered = (super_blocks / 127.0) * state.dq_c2_fp32.unsqueeze(-1)
    c1 = dequant_centered.reshape(-1)[:num_blocks] + state.dq_mean_fp32
    return c1.clamp_min(0.0)


def dequantize_nf4(
    packed: Tensor,
    state: NF4QuantState,
    target_dtype: torch.dtype = torch.float16,
) -> Tensor:
    """Dequantize bit-packed NF4 bytes back to `state.original_shape` in `target_dtype`."""
    indices = unpack_4bit(packed, state.numel).to(torch.long)
    values = state.codebook[indices]  # FP32 values in [-1, 1]

    remainder = state.numel % state.block_size
    pad_len = (state.block_size - remainder) % state.block_size
    if pad_len > 0:
        values = F.pad(values, (0, pad_len), value=0.0)

    c1 = _reconstruct_block_scales(state)
    scaled = (values.reshape(-1, state.block_size) * c1.unsqueeze(-1)).reshape(-1)[: state.numel]
    return scaled.reshape(state.original_shape).to(dtype=target_dtype)


class NF4Linear(nn.Module):
    """Frozen 4-bit NormalFloat (`NF4`) linear layer with on-the-fly dequantization.

    Stores weights as bit-packed `uint8` nibbles + Double-Quantized scale buffers, achieving
    ~4.127 effective bits/weight (3.88x memory compression over FP16, 7.75x over FP32).
    """

    def __init__(
        self,
        in_features: int,
        out_features: int,
        packed_weight: Tensor,
        quant_state: NF4QuantState,
        bias: Tensor | None = None,
    ) -> None:
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.original_shape = quant_state.original_shape
        self.numel = quant_state.numel
        self.block_size = quant_state.block_size
        self.double_quant = quant_state.double_quant
        self.dq_block_size = quant_state.dq_block_size

        self.register_buffer("packed_weight", packed_weight)
        self.register_buffer("codebook", quant_state.codebook)

        if quant_state.double_quant:
            self.register_buffer("absmax_fp32", None)
            self.register_buffer("dq_qscales_int8", quant_state.dq_qscales_int8)
            self.register_buffer("dq_c2_fp32", quant_state.dq_c2_fp32)
            self.register_buffer("dq_mean_fp32", quant_state.dq_mean_fp32)
        else:
            self.register_buffer("absmax_fp32", quant_state.absmax_fp32)
            self.register_buffer("dq_qscales_int8", None)
            self.register_buffer("dq_c2_fp32", None)
            self.register_buffer("dq_mean_fp32", None)

        if bias is not None:
            self.register_buffer("bias", bias.detach().clone())
        else:
            self.register_buffer("bias", None)

    @classmethod
    def from_linear(
        cls,
        linear: nn.Linear,
        block_size: int = 64,
        double_quant: bool = True,
        dq_block_size: int = 256,
    ) -> "NF4Linear":
        """Convert a pretrained `nn.Linear` layer into a frozen 4-bit `NF4Linear` layer."""
        packed, state = quantize_nf4(
            linear.weight.data,
            block_size=block_size,
            double_quant=double_quant,
            dq_block_size=dq_block_size,
        )
        bias = linear.bias.data if linear.bias is not None else None
        return cls(
            in_features=linear.in_features,
            out_features=linear.out_features,
            packed_weight=packed,
            quant_state=state,
            bias=bias,
        )

    def _quant_state(self) -> NF4QuantState:
        return NF4QuantState(
            original_shape=self.original_shape,
            numel=self.numel,
            block_size=self.block_size,
            double_quant=self.double_quant,
            dq_block_size=self.dq_block_size,
            codebook=self.codebook,
            absmax_fp32=self.absmax_fp32,
            dq_qscales_int8=self.dq_qscales_int8,
            dq_c2_fp32=self.dq_c2_fp32,
            dq_mean_fp32=self.dq_mean_fp32,
        )

    def dequantize_weight(self, dtype: torch.dtype = torch.float16) -> Tensor:
        return dequantize_nf4(self.packed_weight, self._quant_state(), target_dtype=dtype)

    def storage_bytes(self) -> int:
        """Total physical bytes stored for quantized weights + quantization scale buffers."""
        weight_bytes = self.packed_weight.numel() * self.packed_weight.element_size()
        meta_bytes = self._quant_state().metadata_bytes()
        bias_bytes = self.bias.numel() * self.bias.element_size() if self.bias is not None else 0
        return weight_bytes + meta_bytes + bias_bytes

    def effective_bits_per_param(self) -> float:
        """Effective bits per weight parameter (excluding bias): ~4.127 bits with DQ (B1=64, B2=256)."""
        weight_bytes = self.packed_weight.numel() * self.packed_weight.element_size()
        meta_bytes = self._quant_state().metadata_bytes()
        return (8.0 * (weight_bytes + meta_bytes)) / max(self.numel, 1)

    def forward(self, x: Tensor) -> Tensor:
        compute_dtype = x.dtype if x.is_floating_point() else torch.float16
        w = self.dequantize_weight(dtype=compute_dtype)
        b = self.bias.to(dtype=compute_dtype) if self.bias is not None else None
        return F.linear(x, w, b)

    def extra_repr(self) -> str:
        return (
            f"in_features={self.in_features}, out_features={self.out_features}, "
            f"block_size={self.block_size}, double_quant={self.double_quant}, "
            f"bits_per_weight={self.effective_bits_per_param():.3f}"
        )


def quantize_model_nf4(
    model: nn.Module,
    block_size: int = 64,
    double_quant: bool = True,
    dq_block_size: int = 256,
    skip_names: tuple[str, ...] = ("lm_head",),
) -> int:
    """In-place replace `nn.Linear` layers inside a Transformer backbone with `NF4Linear`.

    Skips token output heads (`lm_head`) to preserve full logit dynamic range, matching QLoRA.
    Returns the number of quantized linear layers.
    """
    replaced = 0
    for parent_name, parent in list(model.named_modules()):
        for child_name, child in list(parent.named_children()):
            full_name = f"{parent_name}.{child_name}".strip(".")
            if any(skip in full_name.split(".") for skip in skip_names):
                continue
            if isinstance(child, nn.Linear):
                nf4_layer = NF4Linear.from_linear(
                    child,
                    block_size=block_size,
                    double_quant=double_quant,
                    dq_block_size=dq_block_size,
                )
                setattr(parent, child_name, nf4_layer)
                replaced += 1
    return replaced
