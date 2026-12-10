"""Typed experiment & Unified PEFT (He et al., 2021) configuration schemas."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Literal
import yaml

PEFTMethod = Literal[
    "zero_shot",
    "full_ft",
    "lora",
    "sequential_adapter",
    "parallel_adapter",
    "prefix_tuning",
    "mam_adapter",
    "qlora",
    "qmam",
]


@dataclass
class UnifiedPEFTConfig:
    """Unified PEFT specification following He et al. (2021) Table 1 + QLoRA NF4 extension.

    He et al. (2021) decompose parameter-efficient transfer learning into four axes:
      1. Functional form      : low_rank_linear | bottleneck_mlp | prefix_kv | mix_and_match
      2. Modified module      : attention | ffn | both
      3. Insertion form       : parallel | sequential
      4. Scaling factor       : s = lora_alpha / rank (or explicit adapter_scaling)
    """

    method: PEFTMethod = "mam_adapter"

    # LoRA / Low-Rank parameters
    rank: int = 16
    lora_alpha: float = 32.0
    lora_dropout: float = 0.05
    target_modules: list[str] = field(
        default_factory=lambda: ["q_proj", "k_proj", "v_proj", "o_proj"]
    )

    # Bottleneck Adapter (Houlsby Sequential / He 2021 Parallel) parameters
    bottleneck_dim: int = 64
    adapter_scaling: float = 4.0
    adapter_activation: Literal["relu", "gelu", "silu"] = "silu"
    adapter_dropout: float = 0.05
    adapter_target: Literal["ffn", "attn", "both"] = "ffn"

    # Prefix-Tuning (Li & Liang 2021 / He 2021 Gated Attention) parameters
    prefix_length: int = 16
    prefix_mid_dim: int = 256
    prefix_dropout: float = 0.0
    use_prefix_mlp: bool = True

    # 4-bit NormalFloat (NF4) + Double Quantization (Dettmers et al., 2023)
    quantize_4bit: bool = False
    nf4_block_size: int = 64
    double_quant: bool = True
    double_quant_block_size: int = 256

    @property
    def uses_quantization(self) -> bool:
        return self.quantize_4bit or self.method in {"qlora", "qmam"}

    def he2021_taxonomy(self) -> dict[str, str]:
        """Return the 4-tuple coordinates in He et al. (2021)'s unified taxonomy."""
        table: dict[str, dict[str, str]] = {
            "zero_shot": {
                "functional_form": "none",
                "modified_representation": "none",
                "insertion_form": "none",
                "scaling": "0.0",
            },
            "full_ft": {
                "functional_form": "full_weight_update",
                "modified_representation": "all_layers",
                "insertion_form": "direct",
                "scaling": "1.0",
            },
            "lora": {
                "functional_form": f"low_rank_linear (r={self.rank})",
                "modified_representation": ",".join(self.target_modules),
                "insertion_form": "parallel",
                "scaling": f"{self.lora_alpha / max(self.rank, 1):.2f}",
            },
            "sequential_adapter": {
                "functional_form": f"bottleneck_{self.adapter_activation} (r={self.bottleneck_dim})",
                "modified_representation": self.adapter_target,
                "insertion_form": "sequential (output)",
                "scaling": f"{self.adapter_scaling:.2f}",
            },
            "parallel_adapter": {
                "functional_form": f"bottleneck_{self.adapter_activation} (r={self.bottleneck_dim})",
                "modified_representation": self.adapter_target,
                "insertion_form": "parallel (input)",
                "scaling": f"{self.adapter_scaling:.2f}",
            },
            "prefix_tuning": {
                "functional_form": f"gated_prefix_kv (l={self.prefix_length})",
                "modified_representation": "attention_kv",
                "insertion_form": "parallel (softmax-gated)",
                "scaling": "lambda(x) data-dependent",
            },
            "mam_adapter": {
                "functional_form": (
                    f"prefix_kv (l={self.prefix_length}) + "
                    f"bottleneck_{self.adapter_activation} (r={self.bottleneck_dim})"
                ),
                "modified_representation": "attention_kv + ffn",
                "insertion_form": "parallel + parallel",
                "scaling": f"lambda(x) & {self.adapter_scaling:.2f}",
            },
            "qlora": {
                "functional_form": f"NF4_frozen + low_rank_linear (r={self.rank})",
                "modified_representation": ",".join(self.target_modules),
                "insertion_form": "parallel",
                "scaling": f"{self.lora_alpha / max(self.rank, 1):.2f}",
            },
            "qmam": {
                "functional_form": (
                    f"NF4_frozen + prefix_kv (l={self.prefix_length}) + "
                    f"bottleneck_{self.adapter_activation} (r={self.bottleneck_dim})"
                ),
                "modified_representation": "attention_kv + ffn",
                "insertion_form": "parallel + parallel",
                "scaling": f"lambda(x) & {self.adapter_scaling:.2f}",
            },
        }
        return table.get(self.method, table["lora"])


@dataclass
class DataConfig:
    """Text-to-SQL dataset preparation and tokenization configuration."""

    dataset_name: str = "b-mc2/sql-create-context"
    train_size: int = 10000
    val_size: int = 1000
    test_size: int = 1000
    max_seq_len: int = 384
    max_new_tokens: int = 128
    seed: int = 42
    num_workers: int = 2
    cache_dir: str = ""


@dataclass
class TrainConfig:
    """Optimization, mixed-precision, and evaluation schedule configuration."""

    epochs: int = 3
    batch_size: int = 8
    eval_batch_size: int = 16
    grad_accum_steps: int = 4
    lr: float = 2e-4
    weight_decay: float = 0.01
    warmup_ratio: float = 0.06
    max_grad_norm: float = 1.0
    precision: Literal["auto", "fp16", "bf16", "fp32"] = "auto"
    gradient_checkpointing: bool = False
    log_every: int = 25
    eval_gen_samples: int = 200
    final_test_samples: int = 500
    save_adapter: bool = True
    save_full_weights: bool = False
    seed: int = 42


@dataclass
class ExperimentConfig:
    """Top-level experiment configuration combining backbone, PEFT, data, and training."""

    run_name: str = "qwen25_05b_mam_adapter"
    model_name: str = "Qwen/Qwen2.5-0.5B"
    output_dir: str = "artifacts"
    peft: UnifiedPEFTConfig = field(default_factory=UnifiedPEFTConfig)
    data: DataConfig = field(default_factory=DataConfig)
    train: TrainConfig = field(default_factory=TrainConfig)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def save_yaml(self, path: str | Path) -> Path:
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(
            yaml.safe_dump(self.to_dict(), sort_keys=False, allow_unicode=True),
            encoding="utf-8",
        )
        return target

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> "ExperimentConfig":
        peft_cfg = UnifiedPEFTConfig(**raw.get("peft", {}))
        data_cfg = DataConfig(**raw.get("data", {}))
        train_cfg = TrainConfig(**raw.get("train", {}))
        return cls(
            run_name=str(raw.get("run_name", f"sql_{peft_cfg.method}")),
            model_name=str(raw.get("model_name", "Qwen/Qwen2.5-0.5B")),
            output_dir=str(raw.get("output_dir", "artifacts")),
            peft=peft_cfg,
            data=data_cfg,
            train=train_cfg,
        )

    @classmethod
    def from_yaml(cls, path: str | Path) -> "ExperimentConfig":
        raw = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
        return cls.from_dict(raw)
