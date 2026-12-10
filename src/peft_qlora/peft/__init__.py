"""Unified PEFT modules (He et al., 2021): LoRA, Bottleneck Adapters, Prefix-Tuning, MAM."""

from peft_qlora.peft.adapters import (
    BottleneckAdapter,
    ParallelAdapterWrapper,
    SequentialAdapterWrapper,
)
from peft_qlora.peft.budget import (
    BackboneDims,
    analytical_adapter_params,
    analytical_lora_params,
    analytical_prefix_params,
    solve_iso_parameter_configs,
)
from peft_qlora.peft.lora import LoRALinear
from peft_qlora.peft.prefix_tuning import (
    PrefixEncoder,
    gated_prefix_attention_decomposition,
)
from peft_qlora.peft.unified import ParameterSummary, UnifiedPEFTModel

__all__ = [
    "BackboneDims",
    "BottleneckAdapter",
    "LoRALinear",
    "ParallelAdapterWrapper",
    "ParameterSummary",
    "PrefixEncoder",
    "SequentialAdapterWrapper",
    "UnifiedPEFTModel",
    "analytical_adapter_params",
    "analytical_lora_params",
    "analytical_prefix_params",
    "gated_prefix_attention_decomposition",
    "solve_iso_parameter_configs",
]
