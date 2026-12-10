#!/usr/bin/env python3
"""Top-level He et al. (2021) + QLoRA ablation sweep runner (supports Dual-GPU Kaggle 2xT4).

Examples:
  # Run all Unified PEFT & QLoRA configs concurrently across 2x Tesla T4 GPUs on Kaggle:
  krun run --gpu 2xT4 sweep.py --parallel-gpus

  # Run sequentially on a single Tesla P100 GPU:
  krun run --gpu P100 sweep.py
"""

from pathlib import Path
import sys

SRC_DIR = Path(__file__).resolve().parent / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from peft_qlora.cli import sweep_main  # noqa: E402

if __name__ == "__main__":
    raise SystemExit(sweep_main())
