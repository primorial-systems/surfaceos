#!/usr/bin/env python3
"""
Standalone HuggingFace Hub Uploader (`scripts/upload_to_huggingface.py`)
Usage:
  python3 scripts/upload_to_huggingface.py ./exported_hf_model --repo-id lonestar108/TinyLlama-1.1B-Chat-Primorial-MX-W4A4
"""

from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from surfaceos.llm.cli import main  # noqa: E402

if __name__ == "__main__":
    raise SystemExit(main(["upload-hf", *sys.argv[1:]]))
