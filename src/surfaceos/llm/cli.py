#!/usr/bin/env python3
"""
SurfaceOS / Primorial Public LLM Optimizer CLI (`primorial-llm` / `surfaceos-llm`)
==================================================================================

Subcommands:
  - `primorial-llm inspect <hf_model_id>`
  - `primorial-llm export-hf <hf_model_id> -o <dir> [--repo-id user/model]`
  - `primorial-llm upload-hf <local_dir> --repo-id <user/model>`
  - `primorial-llm optimize-gguf <input.gguf> -o <lm_studio_output_dir>`
"""

from __future__ import annotations

import argparse
from dataclasses import asdict
import json
from pathlib import Path
from typing import Optional, Sequence


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        prog="primorial-llm",
        description="Primorial Systems Open-Core LLM Optimizer (32-BOP MX-W4A4, RoPE Q/K Gauge, HuggingFace Hub & LM Studio GGUF)",
    )
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_ins = sub.add_parser("inspect", help="Measure activation outliers, BOS sinks, and Key channel skew on a HuggingFace model.")
    p_ins.add_argument("model_id", help="HuggingFace repo ID or local snapshot path.")
    p_ins.add_argument("--allow-download", action="store_true", help="Allow downloading uncached models.")

    p_exp = sub.add_parser("export-hf", help="Convert a HuggingFace model into a standalone .safetensors MX-W4A4 Hub package.")
    p_exp.add_argument("model_id", help="HuggingFace repo ID or local snapshot path.")
    p_exp.add_argument("-o", "--output", required=True, help="Output directory for HuggingFace Hub package.")
    p_exp.add_argument("--repo-id", default="lonestar108/TinyLlama-1.1B-Chat-Primorial-MX-W4A4", help="Target HuggingFace repo ID for Model Card.")
    p_exp.add_argument("--allow-download", action="store_true", help="Allow downloading uncached models.")

    p_up = sub.add_parser("upload-hf", help="Create/update a HuggingFace Hub model repository and upload an exported directory.")
    p_up.add_argument("folder", help="Local directory exported by `primorial-llm export-hf`.")
    p_up.add_argument("--repo-id", required=True, help="Destination HuggingFace repo ID (e.g. lonestar108/TinyLlama-1.1B-Chat-Primorial-MX-W4A4).")
    p_up.add_argument("--private", action="store_true", help="Create repository as private instead of public.")

    p_gg = sub.add_parser("optimize-gguf", help="Optimize an LM Studio / llama.cpp GGUF v3 model (lossless QK-Norm M-RoPE gauge + Q8_0->Q4_K).")
    p_gg.add_argument("input_gguf", help="Path to input .gguf file (or shard 00001).")
    p_gg.add_argument("-o", "--output-dir", required=True, help="Destination LM Studio model folder (original files are untouched).")
    p_gg.add_argument("--no-q4k-repack", action="store_true", help="Only apply lossless FP32 QK-Norm M-RoPE gauge without Q8_0->Q4_K repacking.")
    p_gg.add_argument("--json-out", default=None, help="Optional JSON receipt output file.")

    # Optional Enterprise Plugin CLI Extension Hook (0 proprietary identifiers in Open-Core)
    from ..enterprise import load_enterprise

    ent = load_enterprise()
    reg_fn = getattr(ent, "register_enterprise_llm_cli", None) if ent is not None else None
    if callable(reg_fn):
        reg_fn(sub)

    args = parser.parse_args(argv)
    if hasattr(args, "func") and callable(args.func):
        return int(args.func(args))

    if args.cmd == "inspect":
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
        from .hf_optimizer import inspect_and_calibrate

        local_only = not args.allow_download
        tok = AutoTokenizer.from_pretrained(args.model_id, local_files_only=local_only)
        mod = AutoModelForCausalLM.from_pretrained(
            args.model_id, dtype=torch.float32, local_files_only=local_only
        )
        prof = inspect_and_calibrate(mod, tok)
        print(f"Model             : {args.model_id} ({prof.model_class}, arch={prof.arch_family})")
        print(f"Parameters        : {prof.total_params:,} ({prof.fp16_model_bytes / (1024**2):.1f} MB FP16)")
        print(f"Layers / Hidden   : {prof.num_layers} layers, d_model={prof.hidden_size}")
        print(f"Act Outlier Ratio : max={prof.max_activation_outlier_ratio:.1f}x, mean={prof.mean_activation_outlier_ratio:.1f}x")
        print(f"BOS Sink Ratio    : {prof.bos_attention_sink_ratio:.2f}x")
        print(f"Key Channel Skew  : {prof.max_key_channel_skew_ratio:.1f}x")
        return 0

    if args.cmd == "export-hf":
        from .hf_optimizer import export_hf_hub_package

        manifest = export_hf_hub_package(
            model_id=args.model_id,
            output_dir=Path(args.output),
            repo_id=args.repo_id,
            local_files_only=(not args.allow_download),
        )
        print(json.dumps(manifest, indent=2))
        return 0

    if args.cmd == "upload-hf":
        from huggingface_hub import HfApi

        api = HfApi()
        url = api.create_repo(repo_id=args.repo_id, repo_type="model", private=args.private, exist_ok=True)
        print(f"Uploading {args.folder} -> {url} ...")
        commit_info = api.upload_folder(
            folder_path=str(Path(args.folder).resolve()),
            repo_id=args.repo_id,
            repo_type="model",
            commit_message="Upload Primorial-Systems 32-BOP MX-W4A4 + RoPE Q/K Gauge checkpoint",
        )
        print(f"Uploaded successfully: https://huggingface.co/{args.repo_id} ({commit_info.oid})")
        return 0

    if args.cmd == "optimize-gguf":
        from .gguf_optimizer import optimize_gguf_for_lmstudio

        rec = optimize_gguf_for_lmstudio(
            input_gguf_path=args.input_gguf,
            output_dir=args.output_dir,
            repack_q8_to_q4k=(not args.no_q4k_repack),
            apply_qk_norm_gauge=True,
        )
        print(json.dumps(asdict(rec), indent=2))
        if args.json_out:
            out_p = Path(args.json_out)
            out_p.parent.mkdir(parents=True, exist_ok=True)
            out_p.write_text(json.dumps(asdict(rec), indent=2) + "\n", encoding="utf-8")
        return 0

    return 1


if __name__ == "__main__":
    raise SystemExit(main())
