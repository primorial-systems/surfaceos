"""
SurfaceOS Open-Core LLM Optimization Suite (`surfaceos.llm` / `primorial.llm`)
==============================================================================

Provides post-training compression & surgical optimization tools for both:
  - **HuggingFace / PyTorch Models**: `32-BOP` `TorchMXW4A4Linear`, offline `RoPE`-commuting
    `Q/K` gauge surgery, `QuantizedINT4DynamicCache`, `TorchPrimorialRingSSMAttention`,
    and standalone `.safetensors` HuggingFace Hub export (`export_hf_hub_package`).
  - **LM Studio / `llama.cpp` GGUF v3 Models**: Lossless `FP32` `QK-Norm` `M-RoPE` gauge
    equalization + streaming `Q8_0 -> Q4_K` super-block compression (`optimize_gguf_for_lmstudio`).
"""

from __future__ import annotations

from ..enterprise import has_enterprise, load_enterprise, require_enterprise


def enterprise_llm():
    """Return the unified Enterprise LLM module when `surfaceos-enterprise` is installed."""
    pro = require_enterprise("SurfaceOS-Enterprise LLM Suite")
    return getattr(pro, "llm", pro)


__all__ = ["has_enterprise", "load_enterprise", "require_enterprise", "enterprise_llm"]

try:
    import numpy as _np  # noqa: F401
    from .gguf_optimizer import (
        GGUFOptimizationReceipt,
        GGUFTensorRecord,
        compute_mrope_commuting_qk_norm_gauge,
        dequantize_q4_k_bytes,
        dequantize_q8_0_bytes,
        optimize_gguf_for_lmstudio,
        quantize_f32_to_q4_k_bytes,
    )

    __all__.extend(
        [
            "GGUFTensorRecord",
            "GGUFOptimizationReceipt",
            "dequantize_q8_0_bytes",
            "quantize_f32_to_q4_k_bytes",
            "dequantize_q4_k_bytes",
            "compute_mrope_commuting_qk_norm_gauge",
            "optimize_gguf_for_lmstudio",
        ]
    )
except ImportError:
    pass

try:
    import torch as _torch  # noqa: F401
    from .torch_layers import (
        PRIMORIAL_LAGS_10,
        QuantizedINT4DynamicCache,
        TorchMXW4A4Linear,
        TorchPrimorialRingSSMAttention,
        pack_signed_int4_to_uint8,
        unpack_uint8_to_signed_int4,
    )
    from .hf_optimizer import (
        CalibrationProfile,
        OptimizationSummary,
        apply_offline_qk_gauge_surgery,
        evaluate_perplexity,
        export_hf_hub_package,
        inspect_and_calibrate,
        optimize_hf_model,
        patch_diophantine_rope_tail,
    )

    __all__.extend(
        [
            "PRIMORIAL_LAGS_10",
            "pack_signed_int4_to_uint8",
            "unpack_uint8_to_signed_int4",
            "TorchMXW4A4Linear",
            "QuantizedINT4DynamicCache",
            "TorchPrimorialRingSSMAttention",
            "CalibrationProfile",
            "OptimizationSummary",
            "inspect_and_calibrate",
            "apply_offline_qk_gauge_surgery",
            "patch_diophantine_rope_tail",
            "optimize_hf_model",
            "evaluate_perplexity",
            "export_hf_hub_package",
        ]
    )
except ImportError:
    pass
