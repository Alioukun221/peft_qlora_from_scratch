#!/usr/bin/env python3
"""Top-level training & evaluation entrypoint for local runs and `krun` Kaggle GPUs.

Examples:
  # Local 3-second bundle & pipeline verification (0 GPU quota used):
  krun check train.py --smoke-test

  # Train He et al. (2021) MAM Adapter on a free Kaggle Tesla P100 (16 GB):
  krun run --gpu P100 train.py --config configs/mam_adapter.yaml

  # Train 4-bit NF4 QLoRA on Kaggle:
  krun run --gpu P100 train.py --config configs/qlora.yaml
"""

from pathlib import Path
import sys

SRC_DIR = Path(__file__).resolve().parent / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from peft_qlora.cli import train_main  # noqa: E402

if __name__ == "__main__":
    raise SystemExit(train_main())
