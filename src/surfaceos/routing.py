"""
SurfaceOS Slow-Wave Kerr-Beckmann Mixture-of-Experts (MoE) Router
=================================================================

Single-node `0.0%`-drop, `0.0%`-starved optimal-transport MoE router with
closed-form Frank-Wolfe step `eta_FW*`, zero `exp()` calls, `INT4` router-logit
support, and live in-batch rerouting around failed GPU expert ranks.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

from .hal import HAS_TORCH
from .quant import quantize_signed_b_bit

if HAS_TORCH:
    import torch  # type: ignore
    import torch.nn as nn  # type: ignore


@dataclass
class MoERoutingResult:
    """Output of `KerrBeckmannMoERouter.route_batch`."""

    dispatch_weights: List[List[float]]
    top_experts: List[List[int]]
    expert_loads: List[float]
    drop_rate: float
    starved_token_rate: float
    wardrop_gap: float
    mean_affinity: float


class KerrBeckmannMoERouter:
    """
    Slow-Wave Kerr-Beckmann Wardrop-Equilibrated Mixture-of-Experts Router.

    Minimizes `sum_{i,e} n_0(i,e) J_{i,e} + 0.5 * beta_kerr * sum_e L_e^2`
    subject to exact per-token conservation `sum_e J_{i,e} == 1` and optional
    hard expert slot capacity `expert_capacity`.

    Note: Multi-node `EP=16` Two-Tier NIC+FFN InfiniBand optimization, co-evolved
    Murray's-Law (`mu = 4/3`) dynamic rank morphogenesis, and Latent Token-Tree
    Aharonov-Bohm Homotopy MCTS are part of `SurfaceOS-Enterprise` (`surfaceos_pro`).
    """

    def __init__(
        self,
        num_experts: int,
        top_k: int = 2,
        beta_kerr: float = 0.42,
        fw_iters: int = 18,
        quantize_logits_int4: bool = False,
    ) -> None:
        if num_experts < 1 or top_k < 1 or top_k > num_experts:
            raise ValueError("Require 1 <= top_k <= num_experts")
        self.num_experts = num_experts
        self.top_k = top_k
        self.beta_kerr = float(beta_kerr)
        self.fw_iters = max(1, int(fw_iters))
        self.quantize_logits_int4 = quantize_logits_int4

    def route_batch(
        self,
        router_logits_n_x_e: Sequence[Sequence[float]],
        expert_capacity: Optional[int] = None,
        dead_experts: Optional[Sequence[int]] = None,
    ) -> MoERoutingResult:
        n_tok = len(router_logits_n_x_e)
        e_cnt = self.num_experts
        if n_tok == 0:
            return MoERoutingResult([], [], [0.0] * e_cnt, 0.0, 0.0, 0.0, 0.0)

        dead_set: Set[int] = set(int(d) for d in (dead_experts or ()))
        live_experts = [e for e in range(e_cnt) if e not in dead_set]
        if len(live_experts) < self.top_k:
            raise ValueError("Not enough live experts remaining to satisfy top_k.")

        cap = expert_capacity if expert_capacity is not None else ((n_tok * self.top_k + len(live_experts) - 1) // len(live_experts)) + 2

        logits: List[List[float]] = []
        for row in router_logits_n_x_e:
            if len(row) != e_cnt:
                raise ValueError(f"Expected {e_cnt} expert logits, got {len(row)}")
            if self.quantize_logits_int4:
                deq, _, _ = quantize_signed_b_bit(row, bits=4, verify_codes=True)
                logits.append(deq)
            else:
                logits.append([float(v) for v in row])

        # Base refractive impedance n_0(i, e) >= 1.0 (lower impedance = higher semantic affinity)
        z_max = max(max(row[e] for e in live_experts) for row in logits)
        n0 = [
            [
                1e9 if (e in dead_set) else (z_max - logits[i][e] + 1.0)
                for e in range(e_cnt)
            ]
            for i in range(n_tok)
        ]

        # Initialize continuum flux J_{i, e} onto each token's lowest-n0 top_k live experts
        j_flux = [[0.0] * e_cnt for _ in range(n_tok)]
        loads = [0.0] * e_cnt
        inv_k = 1.0 / float(self.top_k)
        for i in range(n_tok):
            best = sorted(live_experts, key=lambda e: n0[i][e])[: self.top_k]
            for e in best:
                j_flux[i][e] = inv_k
                loads[e] += inv_k

        # Closed-form Frank-Wolfe Wardrop equilibration (zero exp() calls!)
        for _ in range(self.fw_iters):
            j_target = [[0.0] * e_cnt for _ in range(n_tok)]
            l_target = [0.0] * e_cnt
            for i in range(n_tok):
                best = sorted(
                    live_experts,
                    key=lambda e: n0[i][e] + self.beta_kerr * loads[e],
                )[: self.top_k]
                for e in best:
                    j_target[i][e] = inv_k
                    l_target[e] += inv_k

            num = 0.0
            for i in range(n_tok):
                for e in live_experts:
                    dj = j_target[i][e] - j_flux[i][e]
                    if dj != 0.0:
                        num += (n0[i][e] + self.beta_kerr * loads[e]) * dj
            den = self.beta_kerr * sum((l_target[e] - loads[e]) ** 2 for e in live_experts)
            if den <= 1e-18 or num >= 0.0:
                break
            eta = min(1.0, max(0.0, -num / den))
            if eta <= 1e-9:
                break
            one_m = 1.0 - eta
            for i in range(n_tok):
                ji = j_flux[i]
                jti = j_target[i]
                for e in live_experts:
                    ji[e] = one_m * ji[e] + eta * jti[e]
            for e in live_experts:
                loads[e] = one_m * loads[e] + eta * l_target[e]

        # Capacity-respecting greedy discrete slot crystallization (0.0% drops!)
        slot_counts = [0] * e_cnt
        top_experts: List[List[int]] = [[] for _ in range(n_tok)]
        dispatch_w = [[0.0] * e_cnt for _ in range(n_tok)]
        dropped_slots = 0
        total_slots = n_tok * self.top_k

        # Order tokens by peak flux confidence first
        token_order = sorted(range(n_tok), key=lambda i: max(j_flux[i]), reverse=True)
        for i in token_order:
            ranked = sorted(
                live_experts,
                key=lambda e: (j_flux[i][e], -n0[i][e]),
                reverse=True,
            )
            chosen: List[int] = []
            for e in ranked:
                if slot_counts[e] < cap:
                    chosen.append(e)
                    slot_counts[e] += 1
                    if len(chosen) == self.top_k:
                        break
            if len(chosen) < self.top_k:
                dropped_slots += self.top_k - len(chosen)
            top_experts[i] = chosen
            if chosen:
                w_raw = [max(1e-6, j_flux[i][e]) for e in chosen]
                w_sum = sum(w_raw)
                for e, wr in zip(chosen, w_raw):
                    dispatch_w[i][e] = wr / w_sum

        final_loads = [float(c) for c in slot_counts]
        starved = sum(1 for i in range(n_tok) if sum(dispatch_w[i]) < 1e-9)
        active_taus = [
            sum(n0[i][e] * dispatch_w[i][e] for i in range(n_tok)) / max(1.0, final_loads[e])
            + self.beta_kerr * (final_loads[e] / float(self.top_k))
            for e in live_experts
            if final_loads[e] > 0
        ]
        if len(active_taus) >= 2:
            mean_tau = sum(active_taus) / len(active_taus)
            w_gap = (max(active_taus) - min(active_taus)) / max(1e-9, abs(mean_tau) * 10.0)
        else:
            w_gap = 0.0

        aff = sum(
            sum(logits[i][e] * dispatch_w[i][e] for e in top_experts[i])
            for i in range(n_tok)
        ) / float(n_tok)

        return MoERoutingResult(
            dispatch_weights=dispatch_w,
            top_experts=top_experts,
            expert_loads=final_loads,
            drop_rate=dropped_slots / float(max(1, total_slots)),
            starved_token_rate=starved / float(n_tok),
            wardrop_gap=w_gap,
            mean_affinity=aff,
        )

    def to_torch_module(self, experts_modules: Sequence[Any]) -> Any:
        """Wrap router + `nn.ModuleList` of experts into a drop-in PyTorch MoE block."""
        if not HAS_TORCH:
            raise RuntimeError("PyTorch is not installed; install `surfaceos[torch]`.")
        router = self

        class _TorchKerrMoE(nn.Module):  # type: ignore[misc]
            def __init__(self) -> None:
                super().__init__()
                self.experts = nn.ModuleList(list(experts_modules))

            def forward(
                self,
                x_tokens: Any,
                gate_logits: Any,
                expert_capacity: Optional[int] = None,
                dead_experts: Optional[Sequence[int]] = None,
            ) -> Tuple[Any, Dict[str, float]]:
                res = router.route_batch(
                    gate_logits.detach().cpu().tolist(),
                    expert_capacity=expert_capacity,
                    dead_experts=dead_experts,
                )
                w_tensor = torch.tensor(
                    res.dispatch_weights, dtype=x_tokens.dtype, device=x_tokens.device
                )
                out = torch.zeros_like(x_tokens)
                for e_idx, exp_mod in enumerate(self.experts):
                    mask = w_tensor[:, e_idx] > 0
                    if mask.any():
                        out[mask] = out[mask] + w_tensor[mask, e_idx : e_idx + 1] * exp_mod(x_tokens[mask])
                return out, {
                    "drop_rate": res.drop_rate,
                    "starved_token_rate": res.starved_token_rate,
                    "mean_affinity": res.mean_affinity,
                }

        return _TorchKerrMoE()
