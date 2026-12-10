#!/usr/bin/env python3
"""Top-level Text-to-SQL dataset download, split, and SQLite verification script."""

from pathlib import Path
import sys

SRC_DIR = Path(__file__).resolve().parent / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from peft_qlora.cli import prepare_main  # noqa: E402

if __name__ == "__main__":
    raise SystemExit(prepare_main())
