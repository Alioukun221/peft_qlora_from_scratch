"""Unified PEFT & QLoRA Model Wrapper (He et al., 2021 + Dettmers et al., 2023).

Transforms any HuggingFace decoder-only Causal LM (e.g., Qwen2.5, Llama-3.2, Mistral, SmolLM2)
into any point in He et al. (2021)'s unified design space — optionally backed by bit-packed
4-bit NF4 + Double Quantization weights:
  - `zero_shot`          : Frozen pretrained model (0 trainable params)
  - `full_ft`            : Full Fine-Tuning baseline (100% trainable params)
  - `lora`               : Parallel low-rank linear updates on target projections
  - `sequential_adapter` : Houlsby sequential bottleneck adapters on FFN / Attention
  - `parallel_adapter`   : He et al. (2021) parallel bottleneck adapters on FFN / Attention
  - `prefix_tuning`      : Virtual prefix (P_K, P_V) attention states via DynamicCache
  - `mam_adapter`        : Mix-and-Match (Prefix-Tuning on Attention + Parallel Adapter on FFN)
  - `qlora`              : 4-bit NF4 + Double Quantization backbone + FP32 LoRA adapters
  - `qmam`               : 4-bit NF4 + Double Quantization backbone + FP32 MAM Adapter
"""

from __future__ import annotations

from dataclasses import dataclass
import inspect
from pathlib import Path
from typing import Any
import torch
from torch import Tensor, nn
from transformers import DynamicCache

from peft_qlora.config import UnifiedPEFTConfig
from peft_qlora.peft.adapters import ParallelAdapterWrapper, SequentialAdapterWrapper
from peft_qlora.peft.lora import LoRALinear
from peft_qlora.peft.prefix_tuning import PrefixEncoder
from peft_qlora.quantization.nf4 import NF4Linear, quantize_model_nf4


@dataclass
class ParameterSummary:
    """Detailed breakdown of trainable vs. frozen parameters and physical storage footprint."""

    method: str
    trainable_params: int
    frozen_dense_params: int
    frozen_nf4_weights: int
    total_logical_params: int
    trainable_ratio_pct: float
    effective_inference_trainable_params: int
    model_storage_mb: float
    trainable_storage_mb: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "method": self.method,
            "trainable_params": self.trainable_params,
            "frozen_dense_params": self.frozen_dense_params,
            "frozen_nf4_weights": self.frozen_nf4_weights,
            "total_logical_params": self.total_logical_params,
            "trainable_ratio_pct": round(self.trainable_ratio_pct, 4),
            "effective_inference_trainable_params": self.effective_inference_trainable_params,
            "model_storage_mb": round(self.model_storage_mb, 3),
            "trainable_storage_mb": round(self.trainable_storage_mb, 3),
        }


def _find_decoder_layers(base_model: nn.Module) -> nn.ModuleList:
    """Locate the list of Transformer blocks across Qwen2 / Llama / Mistral / GPT-NeoX / GPT-2."""
    if hasattr(base_model, "model") and hasattr(base_model.model, "layers"):
        return base_model.model.layers
    if hasattr(base_model, "transformer") and hasattr(base_model.transformer, "h"):
        return base_model.transformer.h
    if hasattr(base_model, "gpt_neox") and hasattr(base_model.gpt_neox, "layers"):
        return base_model.gpt_neox.layers
    raise ValueError(
        f"Could not locate decoder layers on `{type(base_model).__name__}`. "
        "Expected `.model.layers`, `.transformer.h`, or `.gpt_neox.layers`."
    )


class UnifiedPEFTModel(nn.Module):
    """Unified parameter-efficient wrapper around a HuggingFace Causal LM."""

    def __init__(self, base_model: nn.Module, peft_config: UnifiedPEFTConfig) -> None:
        super().__init__()
        self.base_model = base_model
        self.peft_config = peft_config
        self.prefix_encoder: PrefixEncoder | None = None
        self.quantized_layers_count = 0

        # Detect transformers 4.x (`past_key_values`) vs transformers 5.x (`cache`) signature
        forward_params = inspect.signature(self.base_model.forward).parameters
        self._cache_kwarg = "cache" if "cache" in forward_params else "past_key_values"

        layers = _find_decoder_layers(self.base_model)
        cfg = self.base_model.config
        hidden_size = int(cfg.hidden_size)
        num_layers = int(cfg.num_hidden_layers)
        num_heads = int(cfg.num_attention_heads)
        num_kv_heads = int(getattr(cfg, "num_key_value_heads", num_heads))
        head_dim = int(getattr(cfg, "head_dim", None) or (hidden_size // num_heads))

        # 1. Optional 4-bit NormalFloat (NF4) + Double Quantization of decoder linear blocks
        if peft_config.uses_quantization:
            self.quantized_layers_count = quantize_model_nf4(
                layers,
                block_size=peft_config.nf4_block_size,
                double_quant=peft_config.double_quant,
                dq_block_size=peft_config.double_quant_block_size,
            )

        # 2. Configure backbone gradient requirements
        if peft_config.method == "full_ft":
            if peft_config.uses_quantization:
                raise ValueError("`full_ft` cannot be combined with 4-bit NF4 quantization.")
            for p in self.base_model.parameters():
                if p.is_floating_point():
                    p.requires_grad = True
        else:
            for p in self.base_model.parameters():
                p.requires_grad = False

        # 3. Inject trainable PEFT modules according to He et al. (2021) taxonomy
        method = peft_config.method
        if method in {"lora", "qlora"}:
            self._inject_lora(layers)
        elif method == "sequential_adapter":
            self._inject_bottleneck_adapters(layers, hidden_size=hidden_size, parallel=False)
        elif method == "parallel_adapter":
            self._inject_bottleneck_adapters(layers, hidden_size=hidden_size, parallel=True)
        elif method == "prefix_tuning":
            self._init_prefix_encoder(
                num_layers=num_layers,
                num_kv_heads=num_kv_heads,
                head_dim=head_dim,
                hidden_size=hidden_size,
            )
        elif method in {"mam_adapter", "qmam"}:
            # He et al. (2021) MAM Adapter: Prefix-Tuning on Attention + Parallel Adapter on FFN
            self._init_prefix_encoder(
                num_layers=num_layers,
                num_kv_heads=num_kv_heads,
                head_dim=head_dim,
                hidden_size=hidden_size,
            )
            self._inject_bottleneck_adapters(
                layers,
                hidden_size=hidden_size,
                parallel=True,
                target_override="ffn",
            )
        elif method not in {"zero_shot", "full_ft"}:
            raise ValueError(f"Unsupported PEFT method: {method}")

    def _backbone_device(self) -> torch.device:
        for p in self.base_model.parameters():
            return p.device
        for b in self.base_model.buffers():
            return b.device
        return torch.device("cpu")

    def _backbone_compute_dtype(self) -> torch.dtype:
        for p in self.base_model.parameters():
            if p.is_floating_point():
                return p.dtype
        return torch.float16

    def _inject_lora(self, layers: nn.ModuleList) -> None:
        targets = set(self.peft_config.target_modules)
        injected = 0
        for layer in layers:
            for parent_name, parent in list(layer.named_modules()):
                for child_name, child in list(parent.named_children()):
                    if child_name in targets and isinstance(child, (nn.Linear, NF4Linear)):
                        wrapped = LoRALinear(
                            base_layer=child,
                            rank=self.peft_config.rank,
                            alpha=self.peft_config.lora_alpha,
                            dropout=self.peft_config.lora_dropout,
                        )
                        setattr(parent, child_name, wrapped)
                        injected += 1
        if injected == 0:
            raise ValueError(
                f"No linear layers matched `target_modules={self.peft_config.target_modules}`."
            )

    def _inject_bottleneck_adapters(
        self,
        layers: nn.ModuleList,
        hidden_size: int,
        parallel: bool,
        target_override: str | None = None,
    ) -> None:
        wrapper_cls = ParallelAdapterWrapper if parallel else SequentialAdapterWrapper
        target = target_override or self.peft_config.adapter_target
        injected = 0

        for layer in layers:
            if target in {"ffn", "both"} and hasattr(layer, "mlp"):
                layer.mlp = wrapper_cls(
                    sublayer=layer.mlp,
                    hidden_size=hidden_size,
                    bottleneck_dim=self.peft_config.bottleneck_dim,
                    scaling=self.peft_config.adapter_scaling,
                    activation=self.peft_config.adapter_activation,
                    dropout=self.peft_config.adapter_dropout,
                )
                injected += 1
            if target in {"attn", "both"} and hasattr(layer, "self_attn"):
                layer.self_attn = wrapper_cls(
                    sublayer=layer.self_attn,
                    hidden_size=hidden_size,
                    bottleneck_dim=self.peft_config.bottleneck_dim,
                    scaling=self.peft_config.adapter_scaling,
                    activation=self.peft_config.adapter_activation,
                    dropout=self.peft_config.adapter_dropout,
                )
                injected += 1

        if injected == 0:
            raise ValueError(f"Could not inject bottleneck adapters for target='{target}'.")

    def _init_prefix_encoder(
        self,
        num_layers: int,
        num_kv_heads: int,
        head_dim: int,
        hidden_size: int,
    ) -> None:
        device = self._backbone_device()
        self.prefix_encoder = PrefixEncoder(
            num_layers=num_layers,
            num_kv_heads=num_kv_heads,
            head_dim=head_dim,
            hidden_size=hidden_size,
            prefix_length=self.peft_config.prefix_length,
            mid_dim=self.peft_config.prefix_mid_dim,
            dropout=self.peft_config.prefix_dropout,
            use_mlp=self.peft_config.use_prefix_mlp,
        ).to(device)

    @property
    def has_prefix(self) -> bool:
        return self.prefix_encoder is not None

    @property
    def prefix_length(self) -> int:
        return self.prefix_encoder.prefix_length if self.prefix_encoder is not None else 0

    def extract_cache(self, model_outputs: Any) -> DynamicCache | None:
        """Extract returned KV-cache seamlessly across `transformers` 4.x and 5.x."""
        cache = getattr(model_outputs, "cache", None)
        if cache is not None:
            return cache
        return getattr(model_outputs, "past_key_values", None)

    def forward(
        self,
        input_ids: Tensor,
        attention_mask: Tensor | None = None,
        position_ids: Tensor | None = None,
        labels: Tensor | None = None,
        past_cache: DynamicCache | None = None,
        use_cache: bool = False,
    ) -> Any:
        batch_size = input_ids.size(0)
        seq_len = input_ids.size(1)
        active_cache = past_cache

        if self.prefix_encoder is not None and active_cache is None:
            # Prefill / training pass: materialize virtual (P_K, P_V) prefix states
            active_cache = self.prefix_encoder.build_cache(
                batch_size=batch_size,
                target_dtype=self._backbone_compute_dtype(),
            )
            if attention_mask is not None:
                prefix_mask = torch.ones(
                    (batch_size, self.prefix_length),
                    dtype=attention_mask.dtype,
                    device=attention_mask.device,
                )
                attention_mask = torch.cat([prefix_mask, attention_mask], dim=1)

        if position_ids is None and attention_mask is not None:
            # Padding-invariant RoPE positions for both right-padded SFT and left-padded batched decode
            full_pos = (attention_mask.long().cumsum(dim=-1) - 1).clamp_min(0)
            position_ids = full_pos[:, -seq_len:]

        kwargs: dict[str, Any] = {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "use_cache": use_cache or (active_cache is not None),
        }
        if position_ids is not None:
            kwargs["position_ids"] = position_ids
        if labels is not None:
            kwargs["labels"] = labels
        if active_cache is not None:
            kwargs[self._cache_kwarg] = active_cache

        return self.base_model(**kwargs)

    def trainable_parameters(self) -> list[nn.Parameter]:
        return [p for p in self.parameters() if p.requires_grad]

    def parameter_summary(self) -> ParameterSummary:
        """Compute exact logical parameter counts and physical memory footprints (MB)."""
        trainable = 0
        frozen_dense = 0
        trainable_bytes = 0
        total_bytes = 0

        for p in self.parameters():
            n = p.numel()
            b = n * p.element_size()
            total_bytes += b
            if p.requires_grad:
                trainable += n
                trainable_bytes += b
            else:
                frozen_dense += n

        for buf in self.buffers():
            total_bytes += buf.numel() * buf.element_size()

        frozen_nf4 = 0
        for mod in self.modules():
            if isinstance(mod, NF4Linear):
                frozen_nf4 += mod.numel

        total_logical = trainable + frozen_dense + frozen_nf4
        ratio_pct = (100.0 * trainable / max(total_logical, 1))

        # Effective inference trainable count folds the Prefix MLP into static (P_K, P_V) tensors
        eff_inf = trainable
        if self.prefix_encoder is not None and self.prefix_encoder.use_mlp:
            mlp_params = sum(p.numel() for p in self.prefix_encoder.parameters() if p.requires_grad)
            eff_inf = (trainable - mlp_params) + self.prefix_encoder.effective_inference_params()

        return ParameterSummary(
            method=self.peft_config.method,
            trainable_params=trainable,
            frozen_dense_params=frozen_dense,
            frozen_nf4_weights=frozen_nf4,
            total_logical_params=total_logical,
            trainable_ratio_pct=ratio_pct,
            effective_inference_trainable_params=eff_inf,
            model_storage_mb=total_bytes / (1024.0 * 1024.0),
            trainable_storage_mb=trainable_bytes / (1024.0 * 1024.0),
        )

    def adapter_state_dict(self) -> dict[str, Tensor]:
        """Extract ONLY trainable PEFT tensors (typically 2-15 MB instead of >1 GB)."""
        state: dict[str, Tensor] = {}
        for name, param in self.named_parameters():
            if param.requires_grad:
                state[name] = param.detach().cpu()
        if self.prefix_encoder is not None:
            state["__folded_prefix_kv__"] = self.prefix_encoder.export_folded_kv(
                dtype=torch.float16
            ).cpu()
        return state

    def save_adapter(self, path: str | Path) -> Path:
        """Save lightweight PEFT adapter checkpoint + config metadata."""
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "peft_config": self.peft_config.__dict__,
            "he2021_taxonomy": self.peft_config.he2021_taxonomy(),
            "adapter_state_dict": self.adapter_state_dict(),
        }
        torch.save(payload, target)
        return target

    def load_adapter(self, path: str | Path, strict: bool = True) -> None:
        """Load saved trainable PEFT tensors into this `UnifiedPEFTModel`."""
        payload = torch.load(Path(path), map_location=self._backbone_device(), weights_only=False)
        saved_state: dict[str, Tensor] = payload["adapter_state_dict"]
        current_params = dict(self.named_parameters())

        missing: list[str] = []
        for name, param in current_params.items():
            if not param.requires_grad:
                continue
            if name in saved_state:
                param.data.copy_(saved_state[name].to(device=param.device, dtype=param.dtype))
            elif strict:
                missing.append(name)

        if strict and missing:
            raise RuntimeError(f"Missing trainable adapter keys in checkpoint: {missing[:5]}")
