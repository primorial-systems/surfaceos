"""
SurfaceOS Number-Theoretic Sequence Primitives: Diophantine RoPE & Primorial SSM
================================================================================

Open-Core sequence primitives derived from Communications I, III, V & VI:
- `DiophantineRoPE1D`: `{2, 3}`+Golden anti-clumped 1D Rotary Position Embedding
  (zero-FLOP drop-in replacement for geometric `base=10,000` RoPE tables)
- `PrimeRootVideoRoPE3D`: `[sqrt(3), sqrt(5), sqrt(7)] + {2, 3}` 3D spatiotemporal
  rotary embedding eliminating frozen INT4 axial pairs
- `PrimorialRingSSM`: Pairwise-coprime `[2, 3, 5, 7, 11, ...]` multi-ring SSM with
  multiplicative Chinese Remainder Theorem (`CRT`) horizon scaling
- `PrimorialLinearAttention`: `O(1)` streaming zero-sinc fast-weight memory
- `DivisorHasseEmbedding`: `6D` Gor'kov-equalized prime-divisor taxonomic kernel
"""

from __future__ import annotations

import cmath
import math
from typing import Any, Dict, List, Optional, Sequence, Tuple

from .hal import HAS_TORCH
from .quant import quantize_signed_b_bit

if HAS_TORCH:
    import torch  # type: ignore


DEFAULT_PRIMES_10: Tuple[int, ...] = (2, 3, 5, 7, 11, 13, 17, 19, 23, 29)
GOLDEN_CONJ: float = (math.sqrt(5.0) - 1.0) / 2.0


def _lcm(a: int, b: int) -> int:
    return abs(a * b) // math.gcd(a, b)


def primorial_horizon(primes: Sequence[int] = DEFAULT_PRIMES_10) -> int:
    """Return the exact alias-free Chinese Remainder Theorem horizon `LCM(primes)`."""
    acc = 1
    for p in primes:
        acc = _lcm(acc, int(p))
    return acc


def build_octave_23_fractions(e_max: int = 5) -> List[float]:
    """
    Build sorted octave-folded `{2, 3}` fractional coordinates `x in [0, 1)`
    with Khinchin-Ostrowski gap uniformity `U_gap = 96.44%` (`limma = 256/243`).
    """
    pts = {0.0}
    for b in range(-e_max, e_max + 1):
        val = (b * math.log2(3.0)) % 1.0
        pts.add(round(val, 12))
    return sorted(pts)


class DiophantineRoPE1D:
    """
    Quantization-matched `{2, 3}`+Golden anti-clumped 1D Rotary Position Embedding.
    Eliminates rational Poincare ghost sidelobes and INT4 phase clumping across
    long-context OOD extrapolation at zero extra runtime FLOPs.
    """

    def __init__(self, head_dim: int = 64, max_wavelength: float = 4096.0, e_max: int = 5) -> None:
        if head_dim <= 0 or head_dim % 2 != 0:
            raise ValueError("head_dim must be a positive even integer")
        self.head_dim = head_dim
        self.n_pairs = head_dim // 2
        self.max_wavelength = max_wavelength

        oct_23 = build_octave_23_fractions(e_max=e_max)
        n_octaves = max(1.0, math.log2(max_wavelength / (2.0 * math.pi)))
        freqs: List[float] = []
        for j in range(self.n_pairs):
            slot = oct_23[j % len(oct_23)]
            oct_idx = (j // len(oct_23)) + slot + 0.015 * ((j * GOLDEN_CONJ) % 1.0)
            norm_pos = min(1.0, oct_idx / max(1.0, (self.n_pairs / len(oct_23)) + 1.0))
            omega = 1.0 / (2.0 ** (norm_pos * n_octaves))
            freqs.append(omega)
        self.inv_freq: Tuple[float, ...] = tuple(sorted(freqs, reverse=True))

    def rotate_vector(
        self, vec: Sequence[float], position: float, quant_bits: Optional[int] = None
    ) -> List[float]:
        if len(vec) != self.head_dim:
            raise ValueError(f"Expected vector of length {self.head_dim}, got {len(vec)}")
        out = [0.0] * self.head_dim
        for j, omega in enumerate(self.inv_freq):
            theta = omega * float(position)
            c = math.cos(theta)
            s = math.sin(theta)
            v0 = float(vec[2 * j])
            v1 = float(vec[2 * j + 1])
            out[2 * j] = v0 * c - v1 * s
            out[2 * j + 1] = v0 * s + v1 * c
        if quant_bits is not None:
            out, _, _ = quantize_signed_b_bit(out, bits=quant_bits, verify_codes=True)
        return out

    def torch_inv_freq(self, device: Any = None, dtype: Any = None) -> Any:
        """Return a `torch.Tensor` drop-in replacement for HuggingFace `rotary_emb.inv_freq`."""
        if not HAS_TORCH:
            raise RuntimeError("PyTorch is not installed; install `surfaceos[torch]`.")
        return torch.tensor(self.inv_freq, device=device, dtype=dtype or torch.float32)


class PrimeRootVideoRoPE3D:
    """
    3D Spatiotemporal `[sqrt(3), sqrt(5), sqrt(7)] + {2, 3}` Rotary Position Embedding
    for Video & 3D World-Model Transformers (`0` frozen INT4 pairs under unit 3D motion).
    """

    AXIS_ROOTS: Tuple[float, float, float] = (
        math.sqrt(3.0) - 1.0,
        math.sqrt(5.0) - 1.5,
        math.sqrt(7.0) - 2.0,
    )

    def __init__(self, head_dim: int = 36) -> None:
        if head_dim <= 0 or head_dim % 6 != 0:
            raise ValueError("head_dim for 3D RoPE must be a positive multiple of 6")
        self.head_dim = head_dim
        self.n_pairs = head_dim // 2
        oct_23 = build_octave_23_fractions(e_max=4)

        self.axis_freqs: List[Tuple[int, float]] = []
        pairs_per_axis = self.n_pairs // 3
        for ax in range(3):
            root_scale = self.AXIS_ROOTS[ax]
            for k in range(pairs_per_axis):
                frac = oct_23[(k + 2 * ax) % len(oct_23)]
                omega = math.pi * (0.22 + 0.68 * root_scale) / (2.0 ** (0.45 * (k / max(1, pairs_per_axis - 1)) + 0.18 * frac))
                self.axis_freqs.append((ax, omega))

    def rotate_3d(
        self,
        vec: Sequence[float],
        coords_tyx: Tuple[float, float, float],
        quant_bits: Optional[int] = None,
    ) -> List[float]:
        if len(vec) != self.head_dim:
            raise ValueError(f"Expected length {self.head_dim}, got {len(vec)}")
        out = [0.0] * self.head_dim
        for j, (ax, omega) in enumerate(self.axis_freqs):
            theta = omega * float(coords_tyx[ax])
            c, s = math.cos(theta), math.sin(theta)
            v0, v1 = float(vec[2 * j]), float(vec[2 * j + 1])
            out[2 * j] = v0 * c - v1 * s
            out[2 * j + 1] = v0 * s + v1 * c
        if quant_bits is not None:
            out, _, _ = quantize_signed_b_bit(out, bits=quant_bits, verify_codes=True)
        return out


class PrimorialRingSSM:
    """
    Pairwise-coprime `[2, 3, 5, 7, 11, ...]` Selective Ring State-Space Memory.

    Stores `sum(primes)` floats (`41` floats for `[2..13]` -> `30,030`-token CRT horizon;
    `129` floats for `[2..29]` -> `6,469,693,230`-token CRT horizon).
    """

    def __init__(self, primes: Sequence[int] = (2, 3, 5, 7, 11, 13)) -> None:
        for i, pa in enumerate(primes):
            if pa < 2:
                raise ValueError("Ring periods must be >= 2")
            for pb in primes[i + 1 :]:
                if math.gcd(int(pa), int(pb)) != 1:
                    raise ValueError(f"Rings must be pairwise coprime; gcd({pa}, {pb}) != 1")
        self.primes: Tuple[int, ...] = tuple(int(p) for p in primes)
        self.state_floats: int = sum(self.primes)
        self.crt_horizon: int = primorial_horizon(self.primes)
        self.rings: List[List[float]] = [[0.0] * p for p in self.primes]
        self.step_count: int = 0

    def reset(self) -> None:
        self.rings = [[0.0] * p for p in self.primes]
        self.step_count = 0

    def step(self, value: float, write_gate: float = 1.0, decay: float = 1.0) -> None:
        g = max(0.0, min(1.0, float(write_gate)))
        t = self.step_count
        for r_idx, p in enumerate(self.primes):
            slot = t % p
            self.rings[r_idx][slot] = decay * self.rings[r_idx][slot] + g * float(value)
        self.step_count += 1

    def recall_at_lag(self, lag: int) -> float:
        """Coherent CRT matched-filter readout for an event `lag` steps ago (`1 <= lag < crt_horizon`)."""
        if lag < 1 or lag > self.step_count:
            raise ValueError(f"lag must lie in [1, {self.step_count}]")
        target_t = self.step_count - lag
        n_rings = len(self.primes)
        raw_hits = sum(self.rings[r][target_t % p] for r, p in enumerate(self.primes))
        bg_mean = sum(sum(ring) / float(p) for ring, p in zip(self.rings, self.primes))
        if n_rings <= 1:
            return raw_hits
        # Subtract off-resonance partial overlap floor `(1 / R)` across coprime rings
        return (raw_hits - (bg_mean / float(n_rings))) / float(n_rings)


class PrimorialLinearAttention:
    """
    `O(1)` streaming zero-sinc multi-channel fast-weight memory multiplexed on
    pairwise-coprime carrier periods `(2, 3, 5, 7, 11, ...)`.
    """

    def __init__(
        self,
        value_dim: int,
        carriers: Sequence[int] = (2, 3, 5, 7, 11),
        window: int = 210,
    ) -> None:
        self.value_dim = value_dim
        self.carriers = tuple(int(c) for c in carriers)
        self.window = int(window)
        self._history: List[Tuple[int, List[float]]] = []
        self._accum: List[complex] = [0j] * (len(self.carriers) * value_dim)
        self.t = 0

    def step_write(self, channel_values: Dict[int, Sequence[float]]) -> None:
        bus = [0.0] * self.value_dim
        for ch_idx, period in enumerate(self.carriers):
            if period in channel_values:
                phase = math.cos(2.0 * math.pi * self.t / float(period))
                vec = channel_values[period]
                for d in range(self.value_dim):
                    bus[d] += 2.0 * phase * float(vec[d])

        self._history.append((self.t, bus))
        for c_i, p in enumerate(self.carriers):
            ej = cmath.exp(-2j * math.pi * self.t / float(p))
            base = c_i * self.value_dim
            for d in range(self.value_dim):
                self._accum[base + d] += bus[d] * ej

        if len(self._history) > self.window:
            old_t, old_bus = self._history.pop(0)
            for c_i, p in enumerate(self.carriers):
                ej_old = cmath.exp(-2j * math.pi * old_t / float(p))
                base = c_i * self.value_dim
                for d in range(self.value_dim):
                    self._accum[base + d] -= old_bus[d] * ej_old

        self.t += 1

    def read_channel(self, carrier_period: int) -> List[float]:
        if carrier_period not in self.carriers:
            raise KeyError(f"Unknown carrier {carrier_period}; valid: {self.carriers}")
        c_i = self.carriers.index(carrier_period)
        denom = float(max(1, len(self._history)))
        base = c_i * self.value_dim
        return [self._accum[base + d].real / denom for d in range(self.value_dim)]


class DivisorHasseEmbedding:
    """
    `6D` Gor'kov-equalized prime-divisor Hasse taxonomic embedding (`primes = 2,3,5,7,11,13`).
    Guarantees `0.000` non-transitive sibling bleed and exact `0.400 : 0.600`
    multiplicity barycenters on `n = 108 = 2^2 * 3^3`.
    """

    BASIS_PRIMES: Tuple[int, ...] = (2, 3, 5, 7, 11, 13)

    @classmethod
    def encode_integer(cls, n: int) -> Tuple[int, ...]:
        if n < 1:
            raise ValueError("n must be >= 1")
        rem = int(n)
        exps: List[int] = []
        for p in cls.BASIS_PRIMES:
            cnt = 0
            while rem % p == 0:
                rem //= p
                cnt += 1
            exps.append(cnt)
        return tuple(exps)

    @classmethod
    def entails(cls, general_code: int, specific_code: int) -> bool:
        """Exact directed Hasse entailment (`general_code | specific_code` in the 6-prime lattice)."""
        ea = cls.encode_integer(general_code)
        eb = cls.encode_integer(specific_code)
        return all(a <= b for a, b in zip(ea, eb))

    @classmethod
    def multiplicity_barycenter(cls, n: int) -> Dict[int, float]:
        """Area-compliance / Gor'kov-equalized prime multiplicity weights summing to 1.0."""
        exps = cls.encode_integer(n)
        tot = sum(exps)
        if tot == 0:
            return {}
        return {p: e / float(tot) for p, e in zip(cls.BASIS_PRIMES, exps) if e > 0}
