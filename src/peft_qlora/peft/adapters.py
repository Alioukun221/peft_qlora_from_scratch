"""Sequential (Houlsby et al., 2019) & Parallel (He et al., 2021) Bottleneck Adapters.

In He et al. (2021)'s unified taxonomy:
  - Functional form : Delta_h(x) = phi(Dropout(x) W_down) W_up
  - Sequential form : h_out = SubLayer(x) + s * Delta_h(SubLayer(x))
  - Parallel form   : h_out = SubLayer(x) + s * Delta_h(x)

He et al. (2021) show empirically that Parallel insertion around the FFN sublayer consistently
outperforms Sequential insertion and forms the FFN backbone of the Mix-and-Match (MAM) Adapter.
"""

from __future__ import annotations

from typing import Literal
import math
import torch
from torch import Tensor, nn


def _make_activation(name: Literal["relu", "gelu", "silu"]) -> nn.Module:
    if name == "relu":
        return nn.ReLU()
    if name == "gelu":
        return nn.GELU()
    if name == "silu":
        return nn.SiLU()
    raise ValueError(f"Unsupported adapter activation: {name}")


class BottleneckAdapter(nn.Module):
    """Non-linear bottleneck module Delta_h(z) = s * W_up(phi(W_down(Dropout(z)))).

    Zero-initialized `up_proj` guarantees exact identity mapping at initialization (t = 0).
    """

    def __init__(
        self,
        hidden_size: int,
        bottleneck_dim: int = 64,
        scaling: float = 4.0,
        activation: Literal["relu", "gelu", "silu"] = "silu",
        dropout: float = 0.0,
        device: torch.device | None = None,
    ) -> None:
        super().__init__()
        if bottleneck_dim <= 0:
            raise ValueError(f"bottleneck_dim must be > 0, got {bottleneck_dim}")

        self.hidden_size = hidden_size
        self.bottleneck_dim = bottleneck_dim
        self.scaling = float(scaling)

        # FP32 master weights for stable AMP GradScaler training on P100 / T4 GPUs
        self.down_proj = nn.Linear(
            hidden_size, bottleneck_dim, bias=False, dtype=torch.float32, device=device
        )
        self.act = _make_activation(activation)
        self.dropout = nn.Dropout(p=dropout) if dropout > 0.0 else nn.Identity()
        self.up_proj = nn.Linear(
            bottleneck_dim, hidden_size, bias=False, dtype=torch.float32, device=device
        )
        self.reset_parameters()

    def reset_parameters(self) -> None:
        nn.init.kaiming_uniform_(self.down_proj.weight, a=math.sqrt(5))
        nn.init.zeros_(self.up_proj.weight)

    def forward(self, z: Tensor) -> Tensor:
        z_fp32 = self.dropout(z.to(torch.float32))
        delta = self.up_proj(self.act(self.down_proj(z_fp32))) * self.scaling
        return delta.to(dtype=z.dtype)


def _infer_module_device(module: nn.Module) -> torch.device:
    for p in module.parameters():
        return p.device
    for b in module.buffers():
        return b.device
    return torch.device("cpu")


class SequentialAdapterWrapper(nn.Module):
    """Houlsby-style Sequential Adapter: applies `BottleneckAdapter` to the sublayer output."""

    def __init__(
        self,
        sublayer: nn.Module,
        hidden_size: int,
        bottleneck_dim: int = 64,
        scaling: float = 1.0,
        activation: Literal["relu", "gelu", "silu"] = "silu",
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        self.sublayer = sublayer
        for p in self.sublayer.parameters():
            p.requires_grad = False
        self.adapter = BottleneckAdapter(
            hidden_size=hidden_size,
            bottleneck_dim=bottleneck_dim,
            scaling=scaling,
            activation=activation,
            dropout=dropout,
            device=_infer_module_device(sublayer),
        )

    def forward(self, hidden_states: Tensor, *args, **kwargs):
        out = self.sublayer(hidden_states, *args, **kwargs)
        if isinstance(out, tuple):
            h = out[0]
            return (h + self.adapter(h), *out[1:])
        return out + self.adapter(out)


class ParallelAdapterWrapper(nn.Module):
    """He et al. (2021) Parallel Adapter: computes `Delta_h(x)` in parallel with `SubLayer(x)`."""

    def __init__(
        self,
        sublayer: nn.Module,
        hidden_size: int,
        bottleneck_dim: int = 64,
        scaling: float = 4.0,
        activation: Literal["relu", "gelu", "silu"] = "silu",
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        self.sublayer = sublayer
        for p in self.sublayer.parameters():
            p.requires_grad = False
        self.adapter = BottleneckAdapter(
            hidden_size=hidden_size,
            bottleneck_dim=bottleneck_dim,
            scaling=scaling,
            activation=activation,
            dropout=dropout,
            device=_infer_module_device(sublayer),
        )

    def forward(self, hidden_states: Tensor, *args, **kwargs):
        delta = self.adapter(hidden_states)
        out = self.sublayer(hidden_states, *args, **kwargs)
        if isinstance(out, tuple):
            h = out[0]
            return (h + delta.to(dtype=h.dtype), *out[1:])
        return out + delta.to(dtype=out.dtype)
