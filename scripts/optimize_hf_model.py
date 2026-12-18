#!/usr/bin/env python3
"""
Standalone HuggingFace Model Optimizer & Exporter (`scripts/optimize_hf_model.py`)
Usage:
  python3 scripts/optimize_hf_model.py TinyLlama/TinyLlama-1.1B-Chat-v1.0 -o ./exported_hf_model
"""

from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from surfaceos.llm.cli import main  # noqa: E402

if __name__ == "__main__":
    raise SystemExit(main(["export-hf", *sys.argv[1:]]))
