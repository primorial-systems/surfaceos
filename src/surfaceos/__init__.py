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
    ChowLiuBetheCoupler,
    ChowLiuTreeResult,
    DarkTrapOptimizer,
    chow_liu_mutual_info_mst,
    chow_liu_tree_entropy,
)
from .routing import (
    KerrBeckmannMoERouter,
    MoERoutingResult,
)
from .sequence import (
    DEFAULT_PRIMES_10,
    DEFAULT_SHINGLE_PRIMES_1024,
    DiophantineRoPE1D,
    DivisorHasseEmbedding,
    FIRST_64_PRIMES,
    MercerTanimotoResonantAttention,
    MignotteCRTBounds,
    PRMemoryNode,
    PrimeRootVideoRoPE3D,
    PrimorialLinearAttention,
    PrimorialRingSSM,
    QuaternionS3Telemetry,
    ShingledPRGraphMemory,
    build_octave_23_fractions,
    encode_mignotte_crt_shards,
    first_n_primes,
    hamilton_product,
    inverse_south_pole_stereographic_s3,
    mignotte_crt_bounds,
    normalize_quaternion,
    primorial_horizon,
    reconstruct_mignotte_crt,
    signed_quaternion_alignment,
    south_pole_stereographic_s3,
)
from .surfaces import (
    BoundedOscillatorSchurNetwork,
    DtNSchurLayer2D,
    PlaquetteVortexRegister2D,
    ReciprocalWaveLayer2D,
    RingSizeSelectionResult,
    build_orthonormal_fourier_modes,
    select_optimal_ring_size,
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
    "FIRST_64_PRIMES",
    "DEFAULT_SHINGLE_PRIMES_1024",
    "first_n_primes",
    "primorial_horizon",
    "build_octave_23_fractions",
    "DiophantineRoPE1D",
    "PrimeRootVideoRoPE3D",
    "PrimorialRingSSM",
    "PrimorialLinearAttention",
    "DivisorHasseEmbedding",
    "normalize_quaternion",
    "hamilton_product",
    "signed_quaternion_alignment",
    "south_pole_stereographic_s3",
    "inverse_south_pole_stereographic_s3",
    "QuaternionS3Telemetry",
    "MercerTanimotoResonantAttention",
    "MignotteCRTBounds",
    "mignotte_crt_bounds",
    "encode_mignotte_crt_shards",
    "reconstruct_mignotte_crt",
    "PRMemoryNode",
    "ShingledPRGraphMemory",
    "KerrBeckmannMoERouter",
    "MoERoutingResult",
    "DarkTrapOptimizer",
    "Chiral108GraphLayer",
    "ChowLiuBetheCoupler",
    "ChowLiuTreeResult",
    "chow_liu_mutual_info_mst",
    "chow_liu_tree_entropy",
    "build_orthonormal_fourier_modes",
    "DtNSchurLayer2D",
    "BoundedOscillatorSchurNetwork",
    "RingSizeSelectionResult",
    "select_optimal_ring_size",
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
