#!/usr/bin/env python3
"""
Standalone LM Studio / llama.cpp GGUF v3 Optimizer (`scripts/optimize_gguf_lmstudio.py`)
Usage:
  python3 scripts/optimize_gguf_lmstudio.py <path/to/model.gguf> -o <path/to/lmstudio/output_folder>
"""

from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from surfaceos.llm.cli import main  # noqa: E402

if __name__ == "__main__":
    raise SystemExit(main(["optimize-gguf", *sys.argv[1:]]))
