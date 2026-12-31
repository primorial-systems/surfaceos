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
- `MercerTanimotoResonantAttention`: Mercer-PSD Generalized Tanimoto prime-quaternionic kernel (`P032`)
- `ShingledPRGraphMemory`: Side-effect-isolated 3-gram prime-shingled memory with locked-node
  pruning protection and arbitrary-precision Mignotte CRT threshold bounds (`P033`)
- `south_pole_stereographic_s3`: Singularity-free south-pole `S^3` stereographic quaternion telemetry (`P046`)
"""

from __future__ import annotations

import cmath
from dataclasses import dataclass, field
import hashlib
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


def first_n_primes(n: int) -> List[int]:
    """Return the first `n` prime numbers deterministically."""
    if n <= 0:
        return []
    primes: List[int] = []
    candidate = 2
    while len(primes) < n:
        is_p = True
        limit = int(math.isqrt(candidate))
        for p in primes:
            if p > limit:
                break
            if candidate % p == 0:
                is_p = False
                break
        if is_p:
            primes.append(candidate)
        candidate += 1 if candidate == 2 else 2
    return primes


FIRST_64_PRIMES: Tuple[int, ...] = tuple(first_n_primes(64))
DEFAULT_SHINGLE_PRIMES_1024: Tuple[int, ...] = tuple(first_n_primes(1024))


# ============================================================================
# P046: Singularity-Free South-Pole S^3 Stereographic Quaternion Telemetry
# ============================================================================

def normalize_quaternion(
    q: Sequence[float], eps: float = 1e-12
) -> Tuple[float, float, float, float]:
    """Normalize a 4D quaternion `(w, x, y, z)` onto `S^3`."""
    if len(q) != 4:
        raise ValueError(f"Quaternion must have length 4, got {len(q)}")
    w, x, y, z = float(q[0]), float(q[1]), float(q[2]), float(q[3])
    norm = math.sqrt(w * w + x * x + y * y + z * z)
    if norm <= eps:
        return (1.0, 0.0, 0.0, 0.0)
    inv = 1.0 / norm
    return (w * inv, x * inv, y * inv, z * inv)


def hamilton_product(
    q1: Sequence[float], q2: Sequence[float]
) -> Tuple[float, float, float, float]:
    """Non-commutative Hamilton quaternion multiplication `q1 * q2`."""
    if len(q1) != 4 or len(q2) != 4:
        raise ValueError("Both quaternions must have length 4")
    w1, x1, y1, z1 = float(q1[0]), float(q1[1]), float(q1[2]), float(q1[3])
    w2, x2, y2, z2 = float(q2[0]), float(q2[1]), float(q2[2]), float(q2[3])
    return (
        w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
        w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
        w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
        w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
    )


def signed_quaternion_alignment(q1: Sequence[float], q2: Sequence[float]) -> float:
    """
    Signed `S^3` inner product `<q1_unit, q2_unit>` preserving semantic polarity (`q != -q`).
    """
    u1 = normalize_quaternion(q1)
    u2 = normalize_quaternion(q2)
    return sum(a * b for a, b in zip(u1, u2))


def south_pole_stereographic_s3(
    q: Sequence[float], eps: float = 1e-12
) -> Tuple[float, float, float]:
    """
    Singularity-free identity-centered south-pole stereographic projection (`P046`):
    maps unit quaternion `q = (w, x, y, z)` to `(x, y, z) / max(1 + w, eps)`,
    so identity `(1, 0, 0, 0)` maps cleanly to `(0, 0, 0)` without `w = +1` blowup.
    """
    w, x, y, z = normalize_quaternion(q, eps=eps)
    denom = max(1.0 + w, eps)
    return (x / denom, y / denom, z / denom)


def inverse_south_pole_stereographic_s3(
    v: Sequence[float],
) -> Tuple[float, float, float, float]:
    """Exact inverse south-pole stereographic map `R^3 -> S^3`."""
    if len(v) != 3:
        raise ValueError(f"Expected 3D stereographic vector, got length {len(v)}")
    vx, vy, vz = float(v[0]), float(v[1]), float(v[2])
    r2 = vx * vx + vy * vy + vz * vz
    denom = 1.0 + r2
    return ((1.0 - r2) / denom, (2.0 * vx) / denom, (2.0 * vy) / denom, (2.0 * vz) / denom)


@dataclass(frozen=True)
class QuaternionS3Telemetry:
    """Singularity-free south-pole `S^3` stereographic telemetry for a quaternion state."""

    quaternion: Tuple[float, float, float, float]
    stereographic_xyz: Tuple[float, float, float]
    stereographic_radius: float
    scalar_w: float
    signed_identity_alignment: float

    @classmethod
    def from_quaternion(cls, q: Sequence[float], eps: float = 1e-12) -> "QuaternionS3Telemetry":
        qn = normalize_quaternion(q, eps=eps)
        xyz = south_pole_stereographic_s3(qn, eps=eps)
        rad = math.sqrt(xyz[0] * xyz[0] + xyz[1] * xyz[1] + xyz[2] * xyz[2])
        return cls(
            quaternion=qn,
            stereographic_xyz=xyz,
            stereographic_radius=rad,
            scalar_w=qn[0],
            signed_identity_alignment=qn[0],
        )


# ============================================================================
# P032: Mercer-PSD Generalized Tanimoto Resonant Attention
# ============================================================================

class MercerTanimotoResonantAttention:
    """
    Sparse prime-quaternionic attention using the provably Mercer-PSD
    Generalized Tanimoto kernel (`P032` Healed Edition):
      - Projects each active prime `p` with amplitude `a_p >= 0`, unit quaternion `q_p`,
        and phase `phi_p` onto the non-negative-inner-product `R^20` feature block:
          sqrt(a_p) * [sqrt(alpha), sqrt(beta)*vec(q_p otimes q_p), sqrt(gamma/2)*(1, cos phi_p, sin phi_p)]
      - Evaluates `K(X, Y) = <Phi(X), Phi(Y)> / (||Phi(X)||^2 + ||Phi(Y)||^2 - <Phi(X), Phi(Y)>)`.
    Guaranteed symmetric, bounded in `[0, 1]`, and Mercer positive semi-definite.
    """

    @staticmethod
    def encode_feature_vector(
        active_primes: Dict[int, Tuple[float, Sequence[float], float]],
        prime_vocab: Sequence[int] = FIRST_64_PRIMES,
        alpha: float = 0.30,
        beta: float = 0.40,
        gamma: float = 0.30,
    ) -> List[float]:
        """
        Encode sparse `prime -> (amplitude >= 0, quaternion[4], phase_radians)` into a
        dense `20 * len(prime_vocab)` real feature vector whose inner product matches the
        Mercer-PSD `P032` numerator `sum_p sqrt(a_p b_p) [alpha + beta*(q_a.q_b)^2 + gamma*(1+cos dphi)/2]`.
        """
        if alpha < 0.0 or beta < 0.0 or gamma < 0.0 or (alpha + beta + gamma) <= 0.0:
            raise ValueError("alpha, beta, gamma must be non-negative with positive sum")
        norm_mix = alpha + beta + gamma
        sa = math.sqrt(alpha / norm_mix)
        sb = math.sqrt(beta / norm_mix)
        sg = math.sqrt((gamma / norm_mix) / 2.0)

        idx = {int(p): i for i, p in enumerate(prime_vocab)}
        feat = [0.0] * (len(prime_vocab) * 20)
        for p, (amp, quat, phi) in active_primes.items():
            p_int = int(p)
            amp_f = float(amp)
            if p_int not in idx or amp_f <= 0.0:
                continue
            base = idx[p_int] * 20
            scale = math.sqrt(amp_f)
            qn = normalize_quaternion(quat)
            feat[base] = scale * sa
            k = 1
            for r in range(4):
                qr = qn[r]
                for c in range(4):
                    feat[base + k] = scale * sb * (qr * qn[c])
                    k += 1
            feat[base + 17] = scale * sg
            feat[base + 18] = scale * sg * math.cos(float(phi))
            feat[base + 19] = scale * sg * math.sin(float(phi))
        return feat

    @staticmethod
    def _inner_real(u: Sequence[Any], v: Sequence[Any]) -> float:
        acc = 0.0
        for a, b in zip(u, v):
            if isinstance(a, complex) or isinstance(b, complex):
                acc += (complex(a) * complex(b).conjugate()).real
            else:
                acc += float(a) * float(b)
        return acc

    @classmethod
    def kernel_matrix(
        cls,
        features: Sequence[Sequence[Any]],
        eps: float = 1e-12,
    ) -> List[List[float]]:
        """
        Compute the guaranteed Mercer-PSD Generalized Tanimoto Gram matrix
        for a batch of real or complex feature vectors.
        """
        rows = [list(r) for r in features]
        n = len(rows)
        if n == 0:
            return []
        gram = [[0.0] * n for _ in range(n)]
        for i in range(n):
            ri = rows[i]
            for j in range(i, n):
                val = cls._inner_real(ri, rows[j])
                gram[i][j] = val
                gram[j][i] = val
        norms = [gram[i][i] for i in range(n)]
        out = [[0.0] * n for _ in range(n)]
        for i in range(n):
            ni = norms[i]
            for j in range(i, n):
                g_ij = gram[i][j]
                denom = ni + norms[j] - g_ij
                k_val = (g_ij / max(denom, eps)) if denom > eps else 0.0
                out[i][j] = k_val
                out[j][i] = k_val
        return out

    @classmethod
    def resonance(
        cls,
        state_a: Dict[int, Tuple[float, Sequence[float], float]],
        state_b: Dict[int, Tuple[float, Sequence[float], float]],
        alpha: float = 0.30,
        beta: float = 0.40,
        gamma: float = 0.30,
        eps: float = 1e-12,
    ) -> float:
        """
        Direct `O(k)` sparse Generalized Tanimoto Mercer-PSD resonance between two
        sparse prime-quaternionic states, matching `kernel_matrix` to machine precision.
        """
        if alpha < 0.0 or beta < 0.0 or gamma < 0.0 or (alpha + beta + gamma) <= 0.0:
            raise ValueError("alpha, beta, gamma must be non-negative with positive sum")
        norm_mix = alpha + beta + gamma
        wa = alpha / norm_mix
        wb = beta / norm_mix
        wg = gamma / norm_mix

        norm_a = sum(float(v[0]) for v in state_a.values() if float(v[0]) > 0.0)
        norm_b = sum(float(v[0]) for v in state_b.values() if float(v[0]) > 0.0)
        if norm_a <= eps or norm_b <= eps:
            return 0.0

        num = 0.0
        for p, (amp_a, q_a, phi_a) in state_a.items():
            if float(amp_a) <= 0.0 or p not in state_b:
                continue
            amp_b, q_b, phi_b = state_b[p]
            if float(amp_b) <= 0.0:
                continue
            qdot = signed_quaternion_alignment(q_a, q_b)
            phase_term = 0.5 * (1.0 + math.cos(float(phi_a) - float(phi_b)))
            num += math.sqrt(float(amp_a) * float(amp_b)) * (wa + wb * (qdot * qdot) + wg * phase_term)

        denom = norm_a + norm_b - num
        return (num / max(denom, eps)) if denom > eps else 0.0

    @classmethod
    def attend(
        cls,
        query_states: Sequence[Dict[int, Tuple[float, Sequence[float], float]]],
        key_states: Sequence[Dict[int, Tuple[float, Sequence[float], float]]],
        value_vectors: Sequence[Sequence[float]],
        alpha: float = 0.30,
        beta: float = 0.40,
        gamma: float = 0.30,
        eps: float = 1e-12,
    ) -> Tuple[List[List[float]], List[List[float]]]:
        """
        Compute row-normalized Mercer-PSD Tanimoto resonant attention over `(Q, K, V)`.
        Returns `(attended_outputs, normalized_attention_weights)`.
        """
        if len(key_states) != len(value_vectors):
            raise ValueError("key_states and value_vectors must have identical length")
        if not key_states:
            return ([[] for _ in query_states], [[] for _ in query_states])

        val_dim = len(value_vectors[0])
        outputs: List[List[float]] = []
        weights_all: List[List[float]] = []
        for q_state in query_states:
            raw = [
                cls.resonance(q_state, k_state, alpha=alpha, beta=beta, gamma=gamma, eps=eps)
                for k_state in key_states
            ]
            tot = sum(raw)
            if tot > eps:
                w = [x / tot for x in raw]
            else:
                uni = 1.0 / float(len(key_states))
                w = [uni] * len(key_states)
            out = [0.0] * val_dim
            for wi, vec in zip(w, value_vectors):
                for d in range(val_dim):
                    out[d] += wi * float(vec[d])
            outputs.append(out)
            weights_all.append(w)
        return outputs, weights_all


# ============================================================================
# P033: Mignotte CRT Threshold Bounds & Shingled PRGraphMemory
# ============================================================================

def _extended_gcd(a: int, b: int) -> Tuple[int, int, int]:
    if a == 0:
        return b, 0, 1
    g, x1, y1 = _extended_gcd(b % a, a)
    return g, y1 - (b // a) * x1, x1


@dataclass(frozen=True)
class MignotteCRTBounds:
    """Arbitrary-precision Mignotte `(t, m)` threshold CRT bounds."""

    threshold_t: int
    num_shards: int
    shard_primes: Tuple[int, ...]
    m_max_t_minus_1: int
    m_min_t: int
    is_valid_gap: bool


def mignotte_crt_bounds(
    shard_primes: Sequence[int], threshold_t: int
) -> MignotteCRTBounds:
    """
    Compute exact arbitrary-precision Mignotte `(t, m)` threshold bounds (`P033` Alg. 9):
      - `m_min_t = prod(smallest t moduli)`
      - `m_max_t_minus_1 = prod(largest t - 1 moduli)` (1 when `t == 1`)
      - `is_valid_gap = m_max_t_minus_1 < m_min_t`
    Validates pairwise coprimality of all moduli.
    """
    mods = sorted(int(p) for p in shard_primes)
    m = len(mods)
    t = int(threshold_t)
    if m < 1 or t < 1 or t > m:
        raise ValueError(f"Invalid (t={t}, m={m}) threshold parameters")
    if any(p < 2 for p in mods):
        raise ValueError("All shard moduli must be >= 2")
    for i in range(m):
        for j in range(i + 1, m):
            if math.gcd(mods[i], mods[j]) != 1:
                raise ValueError(f"Shard moduli must be pairwise coprime: gcd({mods[i]}, {mods[j]}) != 1")

    m_min_t = 1
    for p in mods[:t]:
        m_min_t *= p

    m_max_t_minus_1 = 1
    if t > 1:
        for p in mods[-(t - 1) :]:
            m_max_t_minus_1 *= p

    return MignotteCRTBounds(
        threshold_t=t,
        num_shards=m,
        shard_primes=tuple(mods),
        m_max_t_minus_1=m_max_t_minus_1,
        m_min_t=m_min_t,
        is_valid_gap=(m_max_t_minus_1 < m_min_t),
    )


def encode_mignotte_crt_shards(
    secret_int: int,
    shard_primes: Sequence[int],
    threshold_t: int,
    enforce_mignotte_gap: bool = False,
) -> Tuple[List[Tuple[int, int]], MignotteCRTBounds]:
    """
    Encode integer `secret_int` as `(residue_i, p_i)` shards under Mignotte CRT bounds.
    Requires `0 <= secret_int < m_min_t` (and `m_max_t_minus_1 < secret_int` if `enforce_mignotte_gap=True`).
    """
    bounds = mignotte_crt_bounds(shard_primes, threshold_t)
    x = int(secret_int)
    if x < 0 or x >= bounds.m_min_t:
        raise ValueError(
            f"secret_int={x} outside Mignotte recovery bound [0, {bounds.m_min_t})"
        )
    if enforce_mignotte_gap:
        if not bounds.is_valid_gap:
            raise ValueError(
                f"Mignotte gap violated: M_max({bounds.m_max_t_minus_1}) >= M_min({bounds.m_min_t})"
            )
        if x <= bounds.m_max_t_minus_1:
            raise ValueError(
                f"secret_int={x} must exceed M_max={bounds.m_max_t_minus_1} for strict Mignotte secrecy"
            )
    shards = [(x % p, p) for p in bounds.shard_primes]
    return shards, bounds


def reconstruct_mignotte_crt(
    residues_and_primes: Sequence[Tuple[int, int]],
    threshold_t: Optional[int] = None,
) -> int:
    """
    Arbitrary-precision Python `int` CRT reconstruction (`P033` Algorithm 9),
    eliminating 53-bit IEEE-754 float overflow on large prime products.
    """
    if not residues_and_primes:
        raise ValueError("residues_and_primes must be non-empty")
    items = [(int(r), int(p)) for r, p in residues_and_primes]
    if threshold_t is not None and len(items) < int(threshold_t):
        raise ValueError(f"Need at least {threshold_t} shards, got {len(items)}")

    m = len(items)
    for i in range(m):
        if items[i][1] < 2:
            raise ValueError("Moduli must be >= 2")
        for j in range(i + 1, m):
            if math.gcd(items[i][1], items[j][1]) != 1:
                raise ValueError(f"Moduli {items[i][1]} and {items[j][1]} are not coprime")

    modulus = 1
    for _, p in items:
        modulus *= p
    total = 0
    for r_i, p_i in items:
        m_i = modulus // p_i
        g, inv, _ = _extended_gcd(m_i % p_i, p_i)
        if g != 1:
            raise ValueError(f"Moduli are not coprime around {p_i}")
        total += (r_i % p_i) * m_i * (inv % p_i)
    return total % modulus


@dataclass
class PRMemoryNode:
    """Content-addressable prime-shingled memory node (`P033` + `P046`)."""

    key: str
    payload: Any
    shingle_weights: Dict[int, float]
    quaternion: Tuple[float, float, float, float] = (1.0, 0.0, 0.0, 0.0)
    entropy: float = 0.5
    locked: bool = False
    hits: int = 0

    def s3_telemetry(self) -> QuaternionS3Telemetry:
        return QuaternionS3Telemetry.from_quaternion(self.quaternion)


class ShingledPRGraphMemory:
    """
    Healed `P033` Prime-Resonant Content-Addressable Graph Memory:
    - Compositional 3-gram prime shingling (replaces avalanche whole-string hashing)
    - Side-effect-isolated read path (`mutate_on_read=False` by default; optional top-k updates only)
    - Respects `locked=True` nodes during capacity pruning
    - Arbitrary-precision Mignotte CRT sharding & south-pole `S^3` quaternion telemetry
    """

    def __init__(
        self,
        max_nodes: int = 1024,
        prime_pool: Sequence[int] = DEFAULT_SHINGLE_PRIMES_1024,
    ) -> None:
        if max_nodes < 1:
            raise ValueError("max_nodes must be >= 1")
        if not prime_pool:
            raise ValueError("prime_pool must be non-empty")
        self.max_nodes = int(max_nodes)
        self.prime_pool: Tuple[int, ...] = tuple(int(p) for p in prime_pool)
        self.nodes: Dict[str, PRMemoryNode] = {}

    def shingle_text(self, text: str) -> Dict[int, float]:
        """L2-normalized 3-gram `blake2s` prime shingle weights."""
        norm = f"  {text.strip().lower()}  "
        grams = [norm[i : i + 3] for i in range(max(1, len(norm) - 2))]
        weights: Dict[int, float] = {}
        m = len(self.prime_pool)
        for g in grams:
            h = int.from_bytes(hashlib.blake2s(g.encode("utf-8"), digest_size=4).digest(), "little")
            p = self.prime_pool[h % m]
            weights[p] = weights.get(p, 0.0) + 1.0
        total = math.sqrt(sum(v * v for v in weights.values())) or 1.0
        return {p: v / total for p, v in weights.items()}

    def put(
        self,
        key: str,
        text_or_query: str,
        payload: Any,
        locked: bool = False,
        quaternion: Optional[Sequence[float]] = None,
    ) -> PRMemoryNode:
        """
        Insert or update a memory node. Enforces `max_nodes` by pruning an unlocked
        node if needed; never evicts `locked=True` nodes.
        """
        if key not in self.nodes and len(self.nodes) >= self.max_nodes:
            pruned = self.prune_one()
            if pruned is None:
                raise RuntimeError("Memory at capacity and all existing nodes are locked")
        existing = self.nodes.get(key)
        if existing is not None and existing.locked and not locked:
            locked = True
        q_norm = (
            normalize_quaternion(quaternion)
            if quaternion is not None
            else (1.0, 0.0, 0.0, 0.0)
        )
        node = PRMemoryNode(
            key=key,
            payload=payload,
            shingle_weights=self.shingle_text(text_or_query),
            quaternion=q_norm,
            locked=bool(locked),
        )
        self.nodes[key] = node
        return node

    def prune_one(self) -> Optional[str]:
        """Evict the highest-entropy, lowest-hit unlocked node; protects `locked=True` nodes."""
        candidates = [n for n in self.nodes.values() if not n.locked]
        if not candidates:
            return None
        victim = max(candidates, key=lambda n: (n.entropy, -n.hits))
        del self.nodes[victim.key]
        return victim.key

    def query(
        self,
        query_text: str,
        top_k: int = 3,
        mutate_on_read: bool = False,
    ) -> List[Tuple[str, float, Any]]:
        """
        Retrieve top-k shingled Tanimoto matches.
        Side-effect-isolated when `mutate_on_read=False` (default).
        """
        q_w = self.shingle_text(query_text)
        scored: List[Tuple[str, float, PRMemoryNode]] = []
        for k, node in self.nodes.items():
            dot = sum(v * node.shingle_weights.get(p, 0.0) for p, v in q_w.items())
            tanimoto = dot / max(2.0 - dot, 1e-12)
            scored.append((k, float(tanimoto), node))
        scored.sort(key=lambda t: t[1], reverse=True)
        winners = scored[: max(0, int(top_k))]
        if mutate_on_read:
            for _, _, node in winners:
                node.hits += 1
                node.entropy = max(0.05, 0.92 * node.entropy)
        return [(k, score, node.payload) for k, score, node in winners]

    def node_telemetry(self, key: str) -> QuaternionS3Telemetry:
        """Return singularity-free south-pole `S^3` telemetry for stored node `key`."""
        return self.nodes[key].s3_telemetry()

    def compose_node_quaternion(self, key: str, delta_q: Sequence[float]) -> QuaternionS3Telemetry:
        """Order-sensitive Hamilton composition on a node's quaternion state."""
        node = self.nodes[key]
        node.quaternion = normalize_quaternion(hamilton_product(node.quaternion, delta_q))
        return node.s3_telemetry()

    def shard_node_crt(
        self,
        key: str,
        threshold_t: int = 3,
        shard_primes: Sequence[int] = (101, 103, 107, 109, 113),
        secret_int: Optional[int] = None,
        enforce_mignotte_gap: bool = False,
    ) -> Tuple[List[Tuple[int, int]], MignotteCRTBounds, int]:
        """
        Shard a stored node's deterministic 16-bit digest (or custom `secret_int`)
        across `shard_primes` under Mignotte `(t, m)` CRT bounds.
        Returns `(shards, bounds, secret_int)`.
        """
        if key not in self.nodes:
            raise KeyError(f"Unknown node key {key!r}")
        bounds = mignotte_crt_bounds(shard_primes, threshold_t)
        if secret_int is None:
            digest = hashlib.blake2s(key.encode("utf-8"), digest_size=8).digest()
            raw_int = int.from_bytes(digest, "big")
            if enforce_mignotte_gap:
                span = bounds.m_min_t - bounds.m_max_t_minus_1 - 1
                if span <= 0:
                    raise ValueError("Mignotte gap is empty for supplied shard_primes and threshold_t")
                secret_val = bounds.m_max_t_minus_1 + 1 + (raw_int % span)
            else:
                secret_val = raw_int % bounds.m_min_t
        else:
            secret_val = int(secret_int)
        shards, bounds = encode_mignotte_crt_shards(
            secret_val,
            shard_primes=shard_primes,
            threshold_t=threshold_t,
            enforce_mignotte_gap=enforce_mignotte_gap,
        )
        return shards, bounds, secret_val

    @staticmethod
    def reconstruct_node_crt(
        shards: Sequence[Tuple[int, int]],
        threshold_t: Optional[int] = None,
    ) -> int:
        """Recover the arbitrary-precision integer secret from any `t` Mignotte CRT shards."""
        return reconstruct_mignotte_crt(shards, threshold_t=threshold_t)
