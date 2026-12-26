"""
Unit tests verifying the public `surfaceos` / `primorial` Open-Core SDK.
"""

from __future__ import annotations

import math
import random
import unittest

import primorial as pri
import surfaceos as sos


class TestSurfaceOSPublicSDK(unittest.TestCase):
    def test_brand_alias_parity(self) -> None:
        self.assertEqual(sos.__version__, "1.3.0")
        self.assertEqual(sos.__version__, pri.__version__)
        self.assertIs(sos.ExecutionContext, pri.ExecutionContext)
        self.assertIs(sos.KerrBeckmannMoERouter, pri.KerrBeckmannMoERouter)
        self.assertIs(sos.DtNSchurLayer2D, pri.DtNSchurLayer2D)

    def test_write_once_software_vs_hardware_parity(self) -> None:
        ctx_sw = sos.ExecutionContext(backend="python")
        ctx_hw = sos.ExecutionContext(backend="hardware:uma64")
        dtn_sw = sos.DtNSchurLayer2D(n_grid=8, p_ports=16, context=ctx_sw)
        dtn_hw = sos.DtNSchurLayer2D(n_grid=8, p_ports=16, context=ctx_hw)

        lam_sw = dtn_sw.reconstruct_dtn_matrix()
        lam_hw = dtn_hw.reconstruct_dtn_matrix()
        max_diff = max(
            abs(lam_sw[r][c] - lam_hw[r][c]) for r in range(16) for c in range(16)
        )
        self.assertLess(max_diff, 1e-12)

        r_sw = dtn_sw.kron_effective_resistance(0, 8)
        r_hw = dtn_hw.kron_effective_resistance(0, 8)
        self.assertAlmostEqual(r_sw, r_hw, places=10)
        self.assertGreater(r_sw, 0.1)

    def test_substrate_advisor_regimes(self) -> None:
        dec_dig = sos.SubstrateAdvisor.decide(modality="digital", dofs=2048)
        self.assertEqual(dec_dig.regime, "REGIME_A_REPRESENTATIONAL_SILICON")
        dec_phys = sos.SubstrateAdvisor.decide(modality="physical", dofs=169)
        self.assertEqual(dec_phys.regime, "REGIME_C_PHYSICAL_TRANSDUCTION")

    def test_mx_w4a4_linear_under_400x_outliers(self) -> None:
        rng = random.Random(42)
        in_dim, out_dim = 24, 12
        w = [[rng.gauss(0.0, 0.35) for _ in range(in_dim)] for _ in range(out_dim)]
        samples = []
        for _ in range(16):
            row = [rng.gauss(0.0, 1.0) for _ in range(in_dim)]
            row[0] *= 400.0  # Extreme 400:1 outlier channel!
            samples.append(row)

        layer = sos.MXW4A4Linear(w, sample_inputs=samples, n_weight_slices=1, n_act_slices=2)
        self.assertEqual(layer.bops_per_mac, 32)
        x_test = samples[0]
        y_hat = layer(x_test)
        y_ref = [sum(w[r][c] * x_test[c] for c in range(in_dim)) for r in range(out_dim)]

        num = sum(a * b for a, b in zip(y_hat, y_ref))
        den = math.sqrt(sum(a * a for a in y_hat) * sum(b * b for b in y_ref))
        cos_sim = num / max(1e-12, den)
        self.assertGreater(cos_sim, 0.992)

    def test_gauge_folded_int4_kv_cache_under_sinks_and_outliers(self) -> None:
        rng = random.Random(7)
        d = 16
        keys = []
        vals = []
        for t in range(48):
            k = [rng.gauss(0.0, 1.0) for _ in range(d)]
            k[2] *= 250.0  # Persistent 250x Key channel outlier
            if t < 2:
                k = [v * 600.0 for v in k]  # 600x StreamingLLM Attention Sink
            v = [1.0 if i == (t % d) else 0.0 for i in range(d)]
            keys.append(k)
            vals.append(v)

        kv = sos.GaugeFoldedINT4KVCache(head_dim=d, bits=4, rope_commuting_pairs=True)
        kv.calibrate_from_keys(keys, skip_sink_tokens=2)
        for k, v in zip(keys, vals):
            kv.append(k, v)

        target_idx = 29
        # Query matching target_idx inversely weighted by channel variance so target dominates
        q = [
            keys[target_idx][c] / (kv.key_gauge[c] ** 2)
            for c in range(d)
        ]
        _, probs = kv.attend(q)
        best_t = max(range(len(probs)), key=lambda i: probs[i])
        self.assertEqual(best_t, target_idx)

    def test_diophantine_rope_1d_3d_and_primorial_ssm(self) -> None:
        r1 = sos.DiophantineRoPE1D(head_dim=32)
        v = [1.0] * 32
        rot = r1.rotate_vector(v, position=17.0, quant_bits=4)
        self.assertEqual(len(rot), 32)

        r3 = sos.PrimeRootVideoRoPE3D(head_dim=18)
        rot_a = r3.rotate_3d([1.0] * 18, (0.0, 0.0, 0.0), quant_bits=4)
        rot_b = r3.rotate_3d([1.0] * 18, (1.0, 1.0, 1.0), quant_bits=4)
        self.assertNotEqual(rot_a, rot_b)

        ssm = sos.PrimorialRingSSM(primes=(2, 3, 5, 7, 11, 13))
        self.assertEqual(ssm.state_floats, 41)
        self.assertEqual(ssm.crt_horizon, 30030)
        for step in range(250):
            ssm.step(10.0 if step == 50 else 0.0)
        hit = ssm.recall_at_lag(200)
        miss = ssm.recall_at_lag(199)
        self.assertGreater(hit, 8.0)
        self.assertLess(abs(miss), 3.0)

        bary = sos.DivisorHasseEmbedding.multiplicity_barycenter(108)
        self.assertAlmostEqual(bary[2], 0.4, places=9)
        self.assertAlmostEqual(bary[3], 0.6, places=9)

    def test_kerr_beckmann_moe_zero_drops_and_live_outage(self) -> None:
        moe = sos.KerrBeckmannMoERouter(num_experts=8, top_k=2, quantize_logits_int4=True)
        logits = [[8.0, 7.0, 1.0, 0.5, 0.2, -0.1, -0.4, 0.0] for _ in range(40)]
        res = moe.route_batch(logits, expert_capacity=16, dead_experts=[0, 1])
        self.assertEqual(res.drop_rate, 0.0)
        self.assertEqual(res.starved_token_rate, 0.0)
        self.assertEqual(res.expert_loads[0], 0.0)
        self.assertEqual(res.expert_loads[1], 0.0)

    def test_plaquette_vortex_register_and_wave_xor(self) -> None:
        reg = sos.PlaquetteVortexRegister2D(n_grid=14)
        field = reg.encode_vortices([(4.5, 4.5, +1), (9.5, 9.5, -1)], quantize_agc_int4=True)
        w_map = reg.decode_plaquette_map(field)
        self.assertEqual(w_map[4][4], +1)
        self.assertEqual(w_map[9][9], -1)

        xor_tbl = sos.ReciprocalWaveLayer2D.wave_xor_truth_table()
        self.assertEqual(xor_tbl[(0, 0)][0], 0)
        self.assertEqual(xor_tbl[(0, 1)][0], 1)
        self.assertEqual(xor_tbl[(1, 0)][0], 1)
        self.assertEqual(xor_tbl[(1, 1)][0], 0)


if __name__ == "__main__":
    unittest.main()
