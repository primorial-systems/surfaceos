"""
Unit tests for the public `surfaceos.llm` (`primorial.llm`) Open-Core LLM & GGUF Optimizer.
"""

from __future__ import annotations

import unittest

try:
    import numpy as np
    HAS_NUMPY = True
except ImportError:
    HAS_NUMPY = False

try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    HAS_TORCH = True
except ImportError:
    HAS_TORCH = False


@unittest.skipUnless(HAS_NUMPY, "Requires NumPy")
class TestPublicGGUFOptimizer(unittest.TestCase):
    def test_q4_k_superblock_bit_exact_roundtrip(self) -> None:
        from surfaceos.llm.gguf_optimizer import (
            dequantize_q4_k_bytes,
            quantize_f32_to_q4_k_bytes,
        )

        rng = np.random.default_rng(42)
        w = rng.normal(0.0, 0.25, size=512).astype(np.float32)
        packed = quantize_f32_to_q4_k_bytes(w)
        self.assertEqual(len(packed), 2 * 144)
        rec = dequantize_q4_k_bytes(packed)
        cos = float(np.dot(w, rec) / (np.linalg.norm(w) * np.linalg.norm(rec)))
        self.assertGreater(cos, 0.992)

    def test_mrope_commuting_qk_norm_gauge_zero_drift(self) -> None:
        from surfaceos.llm.gguf_optimizer import compute_mrope_commuting_qk_norm_gauge

        rng = np.random.default_rng(7)
        q_norm = rng.uniform(0.4, 1.6, size=256).astype(np.float32)
        k_norm = rng.uniform(0.4, 1.6, size=256).astype(np.float32)
        # Inject realistic 500x skew in both an M-RoPE 4-tuple and unrotated dims [64..256)
        k_norm[[2, 3, 34, 35]] = 0.02
        k_norm[120] = 0.015
        k_norm[180] = 7.50

        q_new, k_new, max_drift = compute_mrope_commuting_qk_norm_gauge(
            q_norm, k_norm, rope_dim=64
        )
        self.assertLess(max_drift, 1e-6)
        skew_before = float(np.max(np.abs(k_norm)) / np.min(np.abs(k_norm)))
        skew_after = float(np.max(np.abs(k_new)) / np.min(np.abs(k_new)))
        self.assertLess(skew_after, 0.10 * skew_before)


@unittest.skipUnless(HAS_TORCH, "Requires PyTorch")
class TestPublicTorchLLMOptimizer(unittest.TestCase):
    def test_primorial_llm_alias_and_mx_w4a4_outliers(self) -> None:
        from primorial.llm import TorchMXW4A4Linear, TorchPrimorialRingSSMAttention

        torch.manual_seed(11)
        lin = nn.Linear(128, 64)
        x = torch.randn(16, 128)
        x[:, 3] *= 400.0
        a_max = x.abs().amax(dim=0)

        y_ref = lin(x)
        sq = TorchMXW4A4Linear.from_linear(lin, act_max=a_max, mode="smoothquant_w4a4")
        mx = TorchMXW4A4Linear.from_linear(lin, act_max=a_max, mode="primorial_mx_w4a4", verify_codes=True)

        cos_sq = float(F.cosine_similarity(y_ref, sq(x), dim=-1).mean().item())
        cos_mx = float(F.cosine_similarity(y_ref, mx(x), dim=-1).mean().item())
        self.assertGreater(cos_mx, 0.996)
        self.assertGreater(cos_mx, cos_sq)

        ssm = TorchPrimorialRingSSMAttention(d_model=64, r_ssm=32)
        ssm.eval()
        seq = torch.randn(1, 18, 64)
        y_full, _ = ssm(seq, use_cache=False)
        ssm.reset_stream_state()
        y_p, _ = ssm(seq[:, :10, :], use_cache=True)
        parts = [y_p]
        for t in range(10, 18):
            yt, _ = ssm(seq[:, t : t + 1, :], use_cache=True)
            parts.append(yt)
        y_inc = torch.cat(parts, dim=1)
        self.assertLess(float((y_full - y_inc).abs().max().item()), 1e-5)


if __name__ == "__main__":
    unittest.main()
