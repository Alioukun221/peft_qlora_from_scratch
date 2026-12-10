"""From-scratch Low-Rank Adaptation (`LoRALinear`) for both FP16/FP32 and 4-bit NF4 backbones.

Follows Hu et al. (2021) and He et al. (2021)'s Unified View:
  h = W_0 x + (alpha / r) * B(A(Dropout(x)))
where W_0 is frozen (either `nn.Linear` or `NF4Linear`), A ~ KaimingUniform, and B = 0 at t = 0.
Trainable matrices A, B are kept in FP32 master precision for numerical stability with FP16 AMP
on NVIDIA Pascal (P100) and Turing (T4) GPUs.
"""

from __future__ import annotations

import math
import torch
from torch import Tensor, nn
import torch.nn.functional as F

from peft_qlora.quantization.nf4 import NF4Linear


class LoRALinear(nn.Module):
    """Parallel low-rank adapter wrapping a frozen `nn.Linear` or 4-bit `NF4Linear` layer."""

    def __init__(
        self,
        base_layer: nn.Linear | NF4Linear,
        rank: int = 16,
        alpha: float = 32.0,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        if rank <= 0:
            raise ValueError(f"LoRA rank must be > 0, got {rank}")

        self.base_layer = base_layer
        self.in_features = base_layer.in_features
        self.out_features = base_layer.out_features
        self.rank = rank
        self.alpha = float(alpha)
        self.scaling = self.alpha / float(rank)
        self.merged = False

        # Freeze base weights & biases
        for param in self.base_layer.parameters():
            param.requires_grad = False

        device = self._infer_device(base_layer)
        # Keep trainable adapter weights in FP32 master precision (critical for FP16 GradScaler!)
        self.lora_A = nn.Parameter(torch.empty((rank, self.in_features), dtype=torch.float32, device=device))
        self.lora_B = nn.Parameter(torch.zeros((self.out_features, rank), dtype=torch.float32, device=device))
        self.lora_dropout = nn.Dropout(p=dropout) if dropout > 0.0 else nn.Identity()

        self.reset_lora_parameters()

    @staticmethod
    def _infer_device(module: nn.Module) -> torch.device:
        for p in module.parameters():
            return p.device
        for b in module.buffers():
            return b.device
        return torch.device("cpu")

    def reset_lora_parameters(self) -> None:
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))
        nn.init.zeros_(self.lora_B)

    def delta_weight(self, dtype: torch.dtype = torch.float32) -> Tensor:
        """Compute effective low-rank update matrix (alpha / r) * (B @ A) of shape (d_out, d_in)."""
        delta = (self.lora_B @ self.lora_A) * self.scaling
        return delta.to(dtype=dtype)

    @torch.no_grad()
    def merge_weights(self) -> nn.Linear:
        """Fold LoRA delta into a single dense `nn.Linear` for zero-latency inference."""
        if isinstance(self.base_layer, NF4Linear):
            base_w = self.base_layer.dequantize_weight(dtype=torch.float16)
            target_dtype = torch.float16
            base_b = self.base_layer.bias
        else:
            base_w = self.base_layer.weight.data
            target_dtype = base_w.dtype
            base_b = self.base_layer.bias.data if self.base_layer.bias is not None else None

        merged_w = base_w + self.delta_weight(dtype=target_dtype)
        dense = nn.Linear(
            self.in_features,
            self.out_features,
            bias=base_b is not None,
            device=merged_w.device,
            dtype=target_dtype,
        )
        dense.weight.data.copy_(merged_w)
        if base_b is not None:
            dense.bias.data.copy_(base_b.to(dtype=target_dtype))
        return dense

    def forward(self, x: Tensor) -> Tensor:
        base_out = self.base_layer(x)
        x_fp32 = self.lora_dropout(x.to(torch.float32))
        lora_out = F.linear(F.linear(x_fp32, self.lora_A), self.lora_B) * self.scaling
        return base_out + lora_out.to(dtype=base_out.dtype)

    def extra_repr(self) -> str:
        quant_tag = "NF4" if isinstance(self.base_layer, NF4Linear) else "Dense"
        return (
            f"in={self.in_features}, out={self.out_features}, rank={self.rank}, "
            f"alpha={self.alpha}, scaling={self.scaling:.3f}, base={quant_tag}"
        )
