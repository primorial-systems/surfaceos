"""
SurfaceOS CLI Diagnostic & Quick-Benchmark Tool (`surfaceos-doctor`)
====================================================================
"""

from __future__ import annotations

import argparse
import json
from typing import Optional, Sequence

from . import __version__
from .enterprise import enterprise_status
from .hal import ExecutionContext, SubstrateAdvisor


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="Inspect SurfaceOS runtime backends, attached UMA hardware, and Enterprise plugin status."
    )
    parser.add_argument("--json", action="store_true", help="Emit JSON diagnostic report.")
    parser.add_argument("--dofs", type=int, default=2048, help="Problem DoFs for SubstrateAdvisor check.")
    parser.add_argument(
        "--modality",
        type=str,
        default="digital",
        choices=["digital", "physical"],
        help="Workload modality ('digital' or 'physical').",
    )
    args = parser.parse_args(argv)

    ctx = ExecutionContext(backend="auto", modality=args.modality, dofs=args.dofs)
    decision = SubstrateAdvisor.decide(modality=args.modality, dofs=args.dofs)
    report = {
        "surfaceos_version": __version__,
        "context": ctx.summary(),
        "substrate_decision": {
            "recommended_backend": decision.recommended_backend,
            "regime": decision.regime,
            "net_representational_gain": round(decision.net_representational_gain, 2),
            "rationale": decision.rationale,
        },
        "enterprise": enterprise_status(),
    }

    if args.json:
        print(json.dumps(report, indent=2))
    else:
        print(f"SurfaceOS SDK v{__version__} — Primorial Systems (https://primorialsystems.com)")
        print(f"  Active Execution Backend : {report['context']['active_backend']} ({decision.regime})")
        print(f"  Optional Accelerators    : numpy={report['context']['has_numpy']}, torch={report['context']['has_torch']}, pyserial={report['context']['has_pyserial']}")
        print(f"  Detected UMA USB Port    : {report['context']['detected_usb_port'] or 'None (Digital-Twin ready)'}")
        print(f"  Enterprise Tier Status   : {report['enterprise']['tier']}")
        print(f"  Advisor Rationale        : {decision.rationale}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
