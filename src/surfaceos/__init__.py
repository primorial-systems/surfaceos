"""
SurfaceOS Open-Core SDK (`surfaceos`)
=====================================

Write-once physical & representational computing library by Primorial Systems.
Program once against `ExecutionContext` and run seamlessly on commodity CPUs/GPUs
(`$0` custom BOM) or attached Primorial `UMA` computational metasurfaces.
"""

from __future__ import annotations

__version__ = "1.3.0"

from .enterprise import (
    EnterpriseFeatureError,
    enterprise_status,
    has_enterprise,
    load_enterprise,
    require_enterprise,
)
from .hal import (
    ExecutionContext,
    HAS_NUMPY,
    HAS_PYSERIAL,
    HAS_TORCH,
    SubstrateAdvisor,
    SubstrateDecision,
    UMADigitalTwin,
    UMASerialHardwareDriver,
    build_perimeter_port_incidence,
)
from .quant import (
    ChannelEquilibrator,
    GaugeFoldedINT4KVCache,
    MXW4A4Linear,
    delta_sigma_int4_slices,
    quantize_signed_b_bit,
)
from .relaxation import (
    Chiral108GraphLayer,
    DarkTrapOptimizer,
)
from .routing import (
    KerrBeckmannMoERouter,
    MoERoutingResult,
)
from .sequence import (
    DEFAULT_PRIMES_10,
    DiophantineRoPE1D,
    DivisorHasseEmbedding,
    PrimeRootVideoRoPE3D,
    PrimorialLinearAttention,
    PrimorialRingSSM,
    build_octave_23_fractions,
    primorial_horizon,
)
from .surfaces import (
    DtNSchurLayer2D,
    PlaquetteVortexRegister2D,
    ReciprocalWaveLayer2D,
    build_orthonormal_fourier_modes,
)

__all__ = [
    "__version__",
    "ExecutionContext",
    "SubstrateAdvisor",
    "SubstrateDecision",
    "UMADigitalTwin",
    "UMASerialHardwareDriver",
    "build_perimeter_port_incidence",
    "HAS_NUMPY",
    "HAS_TORCH",
    "HAS_PYSERIAL",
    "quantize_signed_b_bit",
    "delta_sigma_int4_slices",
    "ChannelEquilibrator",
    "MXW4A4Linear",
    "GaugeFoldedINT4KVCache",
    "DEFAULT_PRIMES_10",
    "primorial_horizon",
    "build_octave_23_fractions",
    "DiophantineRoPE1D",
    "PrimeRootVideoRoPE3D",
    "PrimorialRingSSM",
    "PrimorialLinearAttention",
    "DivisorHasseEmbedding",
    "KerrBeckmannMoERouter",
    "MoERoutingResult",
    "DarkTrapOptimizer",
    "Chiral108GraphLayer",
    "build_orthonormal_fourier_modes",
    "DtNSchurLayer2D",
    "ReciprocalWaveLayer2D",
    "PlaquetteVortexRegister2D",
    "EnterpriseFeatureError",
    "has_enterprise",
    "load_enterprise",
    "require_enterprise",
    "enterprise_status",
    "llm",
]


def __getattr__(name: str):
    if name == "llm":
        import importlib

        mod = importlib.import_module(".llm", __name__)
        globals()["llm"] = mod
        return mod
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
