"""
SurfaceOS Foundational Absorbing-State Dark-Trap & 108-Deg Directed Graph Layer
===============================================================================

Open-Core relaxation primitives from Communications III and VIII:
- `DarkTrapOptimizer`: Two-stage operator-split absorbing-state optimizer with
  quadratic-zero saturable agitation `T_eff(U) = alpha * U^2 / (U_c + U)`
  shutting off noise identically at valid solutions `U = 0`.
- `Chiral108GraphLayer`: Basic `+18.2 dB` forward-biased `108-deg` directed
  graph message-passing step suppressing downstream reverse contamination.
"""

from __future__ import annotations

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
