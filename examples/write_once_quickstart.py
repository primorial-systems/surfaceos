#!/usr/bin/env python3
"""
SurfaceOS / Primorial Write-Once Quickstart Demo
================================================

Demonstrates identical user code running on both representational software
(`$0` hardware BOM) and the UMA physical hardware / digital-twin backend.
"""

from __future__ import annotations

import primorial as pri


def main() -> None:
    print(f"=== Primorial Systems — SurfaceOS v{pri.__version__} Write-Once Demo ===")
    ctx_sw = pri.ExecutionContext(backend="auto", modality="digital", dofs=1024)
    ctx_hw = pri.ExecutionContext(backend="hardware:uma64")
    print("Software Context :", ctx_sw.summary()["active_backend"])
    print("Hardware Context :", ctx_hw.summary()["active_backend"])

    # 1. Write-Once 2D DtN Schur & Kron Effective Resistance
    dtn_sw = pri.DtNSchurLayer2D(n_grid=8, p_ports=16, context=ctx_sw)
    dtn_hw = pri.DtNSchurLayer2D(n_grid=8, p_ports=16, context=ctx_hw)
    r_sw = dtn_sw.kron_effective_resistance(0, 8)
    r_hw = dtn_hw.kron_effective_resistance(0, 8)
    print(f"16-Port UMA-64 Kron R_eff(E01, E09): Software={r_sw:.6f} | Hardware={r_hw:.6f}")

    # 2. 0.0%-Drop INT4 Kerr-Beckmann MoE Routing under Skewed Burst + Failed GPU Rank 0
    moe = pri.KerrBeckmannMoERouter(num_experts=8, top_k=2, quantize_logits_int4=True)
    skewed_logits = [[6.0, 5.2, 0.4, 0.1, -0.3, -0.5, 0.2, 0.0] for _ in range(32)]
    res = moe.route_batch(skewed_logits, expert_capacity=12, dead_experts=[0])
    print(
        f"INT4 Kerr-Beckmann MoE (Dead Rank 0): drop_rate={res.drop_rate * 100:.1f}%, "
        f"starved={res.starved_token_rate * 100:.1f}%, loads={res.expert_loads}"
    )

    # 3. Primorial Ring SSM Multiplicative CRT Horizon
    ssm = pri.PrimorialRingSSM(primes=pri.DEFAULT_PRIMES_10)
    print(
        f"10-Prime SSM {ssm.primes}: state={ssm.state_floats} floats -> "
        f"CRT Horizon={ssm.crt_horizon:,} tokens"
    )


if __name__ == "__main__":
    main()
