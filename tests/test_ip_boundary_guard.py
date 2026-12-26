"""
IP-Boundary Security Guard for the Public `surfaceos` GitHub Repository
=======================================================================

Programmatically verifies that ZERO held-back `SurfaceOS-Enterprise` (`Bucket B`)
implementations, proprietary hardware CAD/Gerber artifacts, or confidential business
files exist inside the public `surfaceos` source tree.
"""

from __future__ import annotations

from pathlib import Path
import unittest


REPO_ROOT = Path(__file__).resolve().parent.parent
SRC_ROOT = REPO_ROOT / "src"

# Forbidden symbols/implementations belonging strictly to `surfaceos-enterprise` / `primorial-vault`
FORBIDDEN_CODE_IDENTIFIERS = (
    "NotayFlexibleCG",
    "solve_caret_f1_certified_neural",
    "benchmark_full_w4a4g4_nonlinear_mlp_training",
    "ArtinBraidHolonomyRegister",
    "benchmark_non_abelian_braid_ssm",
    "AharonovBohmHomotopySearchEngine",
    "benchmark_multinode_ep16_alltoall_kerr_router",
    "benchmark_discrete_token_tree_ab_mcts",
    "benchmark_homeostatic_spectroscopic_model_editing",
    "benchmark_port_sigma_multiagent_quarantine",
    "SpatiotemporalTimeMirrorEngine",
    "ExceptionalPointPuiseuxHead",
    "MurrayAngiogenesisNetwork",
    "HopfionGaussLinkingRegister3D",
    "VolumetricDtNWorldTokenizer3D",
    "TrainedDtN3DWorldPredictor",
    "benchmark_cryogenic_josephson_qutrit_bus_and_108_jja",
    "CrownSurface",
    "ResoWave",
    "SeedFieldLinear",
    "HoloDB",
    "FWHT256",
    "PrimorialIPFirewall",
)

FORBIDDEN_FILE_EXTENSIONS = (
    ".kicad_pcb",
    ".gbr",
    ".drl",
    ".stl",
    ".scad",
    ".dxf",
)


class TestPublicIPBoundaryGuard(unittest.TestCase):
    def test_no_proprietary_identifiers_in_public_src(self) -> None:
        py_files = list(SRC_ROOT.rglob("*.py"))
        self.assertGreaterEqual(len(py_files), 8)
        for path in py_files:
            content = path.read_text(encoding="utf-8")
            for ident in FORBIDDEN_CODE_IDENTIFIERS:
                self.assertNotIn(
                    ident,
                    content,
                    msg=f"Held-back Enterprise identifier '{ident}' leaked into {path}!",
                )

    def test_no_hardware_cad_or_patent_files_in_public_repo(self) -> None:
        for path in REPO_ROOT.rglob("*"):
            if ".git" in path.parts or "tests" in path.parts:
                continue
            if path.is_file():
                self.assertNotIn(
                    path.suffix.lower(),
                    FORBIDDEN_FILE_EXTENSIONS,
                    msg=f"Hardware CAD/Gerber artifact '{path}' must not be in public surfaceos!",
                )
                lower_name = path.name.lower()
                self.assertNotIn("patent", lower_name)
                self.assertNotIn("crm_", lower_name)
                self.assertNotIn("nda", lower_name)


if __name__ == "__main__":
    unittest.main()
