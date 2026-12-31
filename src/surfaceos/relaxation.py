"""
SurfaceOS Foundational Absorbing-State Dark-Trap, 108-Deg Chiral & Chow-Liu Layers
===================================================================================

Open-Core relaxation primitives from Communications III, VIII, and P071:
- `DarkTrapOptimizer`: Two-stage operator-split absorbing-state optimizer with
  quadratic-zero saturable agitation `T_eff(U) = alpha * U^2 / (U_c + U)`
  shutting off noise identically at valid solutions `U = 0`.
- `Chiral108GraphLayer`: Basic `+18.2 dB` forward-biased `108-deg` directed
  graph message-passing step suppressing downstream reverse contamination.
- `ChowLiuBetheCoupler`: Non-negative Chow-Liu maximum-spanning-tree (MST)
  Bethe-entropy estimator and adaptive phase-oscillator coupling operator (`P071`),
  eliminating cyclic mutual-information double counting.
"""

from __future__ import annotations

import cmath
from dataclasses import dataclass
import math
import random
from typing import Callable, List, Sequence, Tuple


class DarkTrapOptimizer:
    """
    Two-stage operator-split absorbing-state continuous optimizer (`Comm. VIII` Eqs. 4-5).
    Stage 1: Tamed gradient contraction (prevents high-curvature Euler catapulting).
    Stage 2: State-dependent agitation `T_eff(U) = alpha_agit * U^2 / (u_c + U)`
             vanishing quadratically at `U = 0` (eliminating Ito centrifugal expulsion).
    """

    def __init__(
        self,
        lr: float = 0.08,
        alpha_agit: float = 0.65,
        u_c: float = 0.25,
        dt: float = 0.05,
        grad_clip: float = 6.0,
    ) -> None:
        self.lr = float(lr)
        self.alpha_agit = float(alpha_agit)
        self.u_c = float(u_c)
        self.dt = float(dt)
        self.grad_clip = float(grad_clip)

    def effective_temperature(self, energy_u: float) -> float:
        u_pos = max(0.0, float(energy_u))
        return self.alpha_agit * (u_pos * u_pos) / (self.u_c + u_pos + 1e-30)

    def step(
        self,
        z: Sequence[float],
        energy_and_grad_fn: Callable[[Sequence[float]], Tuple[float, Sequence[float]]],
        rng: random.Random,
    ) -> Tuple[List[float], float]:
        _, grad = energy_and_grad_fn(z)
        g_norm = math.sqrt(sum(float(g) * float(g) for g in grad))
        tame = 1.0 / (1.0 + (self.lr * g_norm / max(1e-9, self.grad_clip)))
        z_half = [float(zi) - self.lr * tame * float(gi) for zi, gi in zip(z, grad)]

        u_half, _ = energy_and_grad_fn(z_half)
        t_eff = self.effective_temperature(u_half)
        sigma = math.sqrt(2.0 * t_eff * self.dt)
        if sigma <= 1e-15:
            return z_half, u_half
        z_next = [zh + sigma * rng.gauss(0.0, 1.0) for zh in z_half]
        u_next, _ = energy_and_grad_fn(z_next)
        return z_next, u_next


class Chiral108GraphLayer:
    """
    Foundational `108-deg` Bosma forward-biased directed graph message-passing layer
    (`|S_21|^2 = 0.8194` forward gain vs. `|S_12|^2 = 0.0123` reverse leak, `+18.25 dB`).
    """

    S21_POWER: float = 0.8194
    S12_POWER: float = 0.0123

    def __init__(self, step_gain: float = 0.45) -> None:
        self.step_gain = float(step_gain)
        self.fwd_amp = math.sqrt(self.S21_POWER)
        self.rev_amp = math.sqrt(self.S12_POWER)

    def propagate(
        self,
        node_states_n_x_d: Sequence[Sequence[float]],
        directed_edges: Sequence[Tuple[int, int]],
    ) -> List[List[float]]:
        """Propagate one directed chiral step along `(u -> v)` edges."""
        n = len(node_states_n_x_d)
        if n == 0:
            return []
        dim = len(node_states_n_x_d[0])
        delta = [[0.0] * dim for _ in range(n)]
        deg = [0.0] * n

        for u, v in directed_edges:
            su = node_states_n_x_d[u]
            sv = node_states_n_x_d[v]
            for d in range(dim):
                delta[v][d] += self.fwd_amp * (float(su[d]) - float(sv[d]))
                delta[u][d] += self.rev_amp * (float(sv[d]) - float(su[d]))
            deg[v] += self.fwd_amp
            deg[u] += self.rev_amp

        out: List[List[float]] = []
        for i in range(n):
            scale = self.step_gain / max(1.0, deg[i])
            out.append(
                [float(node_states_n_x_d[i][d]) + scale * delta[i][d] for d in range(dim)]
            )
        return out


@dataclass(frozen=True)
class ChowLiuTreeResult:
    """Result of Chow-Liu maximum-spanning-tree Bethe-entropy phase-network analysis."""

    bethe_entropy: float
    node_entropies: List[float]
    mst_edges: List[Tuple[int, int, float]]
    total_mst_mutual_info: float


def _bin_phase_angle(angle: float, n_bins: int) -> int:
    two_pi = 2.0 * math.pi
    wrapped = float(angle) % two_pi
    b = int(wrapped / two_pi * n_bins)
    return n_bins - 1 if b >= n_bins else b


def chow_liu_mutual_info_mst(
    phases_history: Sequence[Sequence[float]],
    n_bins: int = 8,
) -> ChowLiuTreeResult:
    """
    Compute the non-negative Chow-Liu maximum-spanning-tree (MST) Bethe entropy (`P071`),
    eliminating negative double-counted cyclic mutual information:
        S_Bethe = max(0, sum_i H(theta_i) - sum_{(u,v) in MST} I(theta_u; theta_v)).

    `phases_history`: shape `(T, N)` angles in radians.
    """
    if n_bins < 2:
        raise ValueError("n_bins must be >= 2")
    rows = [[float(v) for v in row] for row in phases_history]
    t_steps = len(rows)
    if t_steps == 0:
        raise ValueError("phases_history must contain at least one time step")
    n_nodes = len(rows[0])
    if n_nodes == 0:
        raise ValueError("phases_history must contain at least one oscillator node")
    if any(len(r) != n_nodes for r in rows):
        raise ValueError("All rows in phases_history must have identical length")

    binned = [[_bin_phase_angle(rows[t][i], n_bins) for i in range(n_nodes)] for t in range(t_steps)]
    inv_t = 1.0 / float(t_steps)

    h_node: List[float] = []
    for i in range(n_nodes):
        counts = [0] * n_bins
        for t in range(t_steps):
            counts[binned[t][i]] += 1
        ent = 0.0
        for c in counts:
            if c > 0:
                p = c * inv_t
                ent -= p * math.log(p)
        h_node.append(ent)

    if n_nodes == 1:
        return ChowLiuTreeResult(
            bethe_entropy=max(0.0, h_node[0]),
            node_entropies=h_node,
            mst_edges=[],
            total_mst_mutual_info=0.0,
        )

    candidates: List[Tuple[float, int, int]] = []
    n_joint = n_bins * n_bins
    for i in range(n_nodes):
        for j in range(i + 1, n_nodes):
            j_counts = [0] * n_joint
            for t in range(t_steps):
                j_counts[binned[t][i] * n_bins + binned[t][j]] += 1
            h_ij = 0.0
            for c in j_counts:
                if c > 0:
                    p = c * inv_t
                    h_ij -= p * math.log(p)
            mi = max(0.0, h_node[i] + h_node[j] - h_ij)
            candidates.append((mi, i, j))

    candidates.sort(reverse=True, key=lambda item: item[0])
    parent = list(range(n_nodes))

    def find(a: int) -> int:
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    mst_edges: List[Tuple[int, int, float]] = []
    mst_mi = 0.0
    for mi, u, v in candidates:
        ru, rv = find(u), find(v)
        if ru != rv:
            parent[ru] = rv
            mst_edges.append((u, v, mi))
            mst_mi += mi
            if len(mst_edges) == n_nodes - 1:
                break

    s_bethe = max(0.0, sum(h_node) - mst_mi)
    return ChowLiuTreeResult(
        bethe_entropy=s_bethe,
        node_entropies=h_node,
        mst_edges=mst_edges,
        total_mst_mutual_info=mst_mi,
    )


def chow_liu_tree_entropy(
    phases_history: Sequence[Sequence[float]],
    n_bins: int = 8,
) -> float:
    """Return non-negative Chow-Liu MST Bethe entropy for `(T, N)` phase trajectories."""
    return chow_liu_mutual_info_mst(phases_history, n_bins=n_bins).bethe_entropy


class ChowLiuBetheCoupler:
    """
    Adaptive phase-oscillator coupling layer guided by Chow-Liu MST Bethe entropy (`P071`).

    Constructs a symmetric, non-negative, cutoff-normalized tree-sparse coupling matrix
    `K_ij` weighted by pairwise phase mutual information along the Chow-Liu MST so high
    synergy pairs synchronize without cyclic over-counting or divergent cutoff scaling.
    """

    def __init__(
        self,
        base_coupling: float = 1.0,
        entropy_gain: float = 0.5,
        n_bins: int = 8,
        normalize_rows: bool = True,
    ) -> None:
        if base_coupling < 0.0 or entropy_gain < 0.0:
            raise ValueError("base_coupling and entropy_gain must be non-negative")
        self.base_coupling = float(base_coupling)
        self.entropy_gain = float(entropy_gain)
        self.n_bins = int(n_bins)
        self.normalize_rows = bool(normalize_rows)

    @staticmethod
    def order_parameter(phases: Sequence[float]) -> float:
        """Return phase coherence magnitude `r = |(1/N) sum_j exp(i * theta_j)|` in `[0, 1]`."""
        n = len(phases)
        if n == 0:
            return 0.0
        z_sum = sum(cmath.exp(1j * float(th)) for th in phases)
        return abs(z_sum) / float(n)

    def adaptive_coupling_matrix(
        self,
        phases_history: Sequence[Sequence[float]],
    ) -> Tuple[List[List[float]], ChowLiuTreeResult]:
        """Build the `(N, N)` symmetric non-negative MST coupling matrix from phase history."""
        tree = chow_liu_mutual_info_mst(phases_history, n_bins=self.n_bins)
        n = len(tree.node_entropies)
        k_mat = [[0.0] * n for _ in range(n)]
        for u, v, mi in tree.mst_edges:
            w = self.base_coupling + self.entropy_gain * mi
            k_mat[u][v] = w
            k_mat[v][u] = w

        if self.normalize_rows and n > 0:
            # Degree/row-sum normalization keeps effective coupling O(1) across N
            for i in range(n):
                row_sum = sum(k_mat[i])
                if row_sum > 1e-15:
                    scale = self.base_coupling / row_sum
                    for j in range(n):
                        k_mat[i][j] *= scale
            # Re-symmetrize after row scaling while preserving non-negativity
            for i in range(n):
                for j in range(i + 1, n):
                    sym = 0.5 * (k_mat[i][j] + k_mat[j][i])
                    k_mat[i][j] = sym
                    k_mat[j][i] = sym
        return k_mat, tree

    def step_oscillators(
        self,
        phases: Sequence[float],
        natural_freqs: Sequence[float],
        coupling_matrix: Sequence[Sequence[float]],
        dt: float = 0.05,
    ) -> Tuple[List[float], float]:
        """Advance coupled oscillators one Heun (RK2) step; return `(phases_mod_2pi, r)`."""
        n = len(phases)
        if len(natural_freqs) != n or len(coupling_matrix) != n:
            raise ValueError("phases, natural_freqs, and coupling_matrix dimensions must match")
        two_pi = 2.0 * math.pi
        theta = [float(p) for p in phases]
        omega = [float(w) for w in natural_freqs]

        def rhs(th: Sequence[float]) -> List[float]:
            dth = [0.0] * n
            for i in range(n):
                acc = omega[i]
                row = coupling_matrix[i]
                ti = th[i]
                for j in range(n):
                    k_ij = row[j]
                    if k_ij != 0.0 and i != j:
                        acc += k_ij * math.sin(th[j] - ti)
                dth[i] = acc
            return dth

        k1 = rhs(theta)
        mid = [theta[i] + dt * k1[i] for i in range(n)]
        k2 = rhs(mid)
        nxt = [(theta[i] + 0.5 * dt * (k1[i] + k2[i])) % two_pi for i in range(n)]
        return nxt, self.order_parameter(nxt)
