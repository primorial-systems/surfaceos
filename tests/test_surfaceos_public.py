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

    def test_dynamic_dtn_schur_ring_selector_and_w_struct(self) -> None:
        self.assertIs(sos.BoundedOscillatorSchurNetwork, pri.BoundedOscillatorSchurNetwork)
        self.assertIs(sos.ChowLiuBetheCoupler, pri.ChowLiuBetheCoupler)

        # 8-node ring Laplacian with boundary ports {0, 4}
        n = 8
        lap = [[0.0] * n for _ in range(n)]
        for i in range(n):
            lap[i][i] = 2.0
            lap[i][(i - 1) % n] = -1.0
            lap[i][(i + 1) % n] = -1.0

        net = sos.BoundedOscillatorSchurNetwork(
            lap, boundary_indices=[0, 4], mass=1.0, damping=0.8
        )
        s = 0.35 + 1.1j
        l_eff = net.dynamic_dtn_schur(s)
        self.assertEqual(len(l_eff), 2)
        self.assertAlmostEqual(l_eff[0][1].real, l_eff[1][0].real, places=12)
        self.assertAlmostEqual(l_eff[0][1].imag, l_eff[1][0].imag, places=12)

        # Verify Schur equivalence against full-network solve
        u_b = [1.0 + 0.0j, -0.5 + 0.25j]
        x_schur = net.schur_boundary_response(s, u_b)
        d_s = net.inertial_admittance(s)
        full_sys = [
            [complex(lap[r][c]) + (d_s if r == c else 0j) for c in range(n)]
            for r in range(n)
        ]
        u_full = [0j] * n
        u_full[0], u_full[4] = u_b[0], u_b[1]
        from surfaceos.surfaces import _solve_complex_linear_multi

        x_full = _solve_complex_linear_multi(full_sys, [u_full])[0]
        self.assertLess(abs(x_schur[0] - x_full[0]), 1e-12)
        self.assertLess(abs(x_schur[1] - x_full[4]), 1e-12)

        # Verify DtNSchurLayer2D DC limit matches reconstruct_dtn_matrix() and AC adds reactance
        dtn = sos.DtNSchurLayer2D(n_grid=8, p_ports=16)
        lam_dc = dtn.reconstruct_dtn_matrix()
        lam_s0 = dtn.dynamic_dtn_schur(0.0 + 0.0j)
        max_dc_err = max(
            abs(lam_s0[r][c] - lam_dc[r][c]) for r in range(16) for c in range(16)
        )
        self.assertLess(max_dc_err, 1e-12)
        lam_ac = dtn.dynamic_dtn_schur(0.2 + 0.8j, mass=0.5, damping=1.2)
        max_imag = max(abs(lam_ac[r][c].imag) for r in range(16) for c in range(16))
        self.assertGreater(max_imag, 1e-2)

        # Optimal ring-size selector N* in [12, 16] and exact P012 barriers
        sel = net.select_optimal_ring_size(
            candidate_sizes=(5, 8, 12, 14, 16, 24, 30),
            coupling_k=1.0,
            damping_gamma=2.5,
            n_trials=300,
            seed=42,
        )
        self.assertGreaterEqual(sel.optimal_n, 12)
        self.assertLessEqual(sel.optimal_n, 16)
        self.assertAlmostEqual(
            sos.BoundedOscillatorSchurNetwork.ring_saddle_barrier(5), 0.045085, places=5
        )
        self.assertAlmostEqual(
            sos.BoundedOscillatorSchurNetwork.ring_saddle_barrier(8),
            4.0 * math.sqrt(2.0) - 3.0 * math.sqrt(3.0),
            places=12,
        )
        self.assertAlmostEqual(
            sos.BoundedOscillatorSchurNetwork.winding_eigenvalue_scale(1, 8),
            math.sqrt(2.0) / 2.0,
            places=12,
        )

        # Structural-memory thermodynamic work bound W_struct
        w_min = sos.BoundedOscillatorSchurNetwork.structural_memory_min_work(
            delta_couplings=[0.4, -0.2],
            stiffnesses=[2.0, 2.0],
            retained_nats=math.log(2.0),
            kT=1.0,
        )
        self.assertAlmostEqual(w_min, (0.16 + 0.04) / 4.0 + math.log(2.0), places=12)

    def test_chow_liu_bethe_entropy_and_adaptive_coupling(self) -> None:
        rng = random.Random(7)
        # Highly correlated 4-oscillator trajectories (where naive cyclic MI would go negative)
        history = []
        for _ in range(240):
            base = rng.uniform(0.0, 2.0 * math.pi)
            history.append(
                [base + rng.gauss(0.0, 0.06) for _ in range(4)]
            )

        s_bethe = sos.BoundedOscillatorSchurNetwork.chow_liu_tree_entropy(history, n_bins=8)
        self.assertGreaterEqual(s_bethe, 0.0)

        coupler = sos.ChowLiuBetheCoupler(base_coupling=1.8, entropy_gain=0.6, n_bins=8)
        k_mat, tree = coupler.adaptive_coupling_matrix(history)
        self.assertEqual(len(tree.mst_edges), 3)
        self.assertGreaterEqual(tree.bethe_entropy, 0.0)
        for i in range(4):
            for j in range(4):
                self.assertGreaterEqual(k_mat[i][j], 0.0)
                self.assertAlmostEqual(k_mat[i][j], k_mat[j][i], places=12)

        # Adaptive MST oscillator coupling synchronizes initially dispersed phases
        phases = [0.1, 1.7, 3.3, 4.9]
        freqs = [0.2, -0.15, 0.1, -0.15]
        r_init = coupler.order_parameter(phases)
        for _ in range(80):
            phases, r_now = coupler.step_oscillators(phases, freqs, k_mat, dt=0.08)
        self.assertGreater(r_now, r_init)
        self.assertGreater(r_now, 0.90)

    @staticmethod
    def _min_sym_eigenvalue(mat: list[list[float]]) -> float:
        if sos.HAS_NUMPY:
            import numpy as np  # type: ignore

            return float(np.linalg.eigvalsh(np.asarray(mat, dtype=np.float64)).min())
        # Pure-Python cyclic Jacobi eigenvalue solver for symmetric PSD verification
        n = len(mat)
        a = [list(row) for row in mat]
        for _ in range(60):
            max_off = 0.0
            for p in range(n):
                for q in range(p + 1, n):
                    val = abs(a[p][q])
                    if val > max_off:
                        max_off = val
                    if val <= 1e-14:
                        continue
                    diff = a[q][q] - a[p][p]
                    if abs(diff) < 1e-15:
                        theta = math.pi / 4.0
                    else:
                        tau = diff / (2.0 * a[p][q])
                        t = (1.0 if tau >= 0.0 else -1.0) / (abs(tau) + math.sqrt(1.0 + tau * tau))
                        theta = math.atan(t)
                    c = math.cos(theta)
                    s = math.sin(theta)
                    app, aqq, apq = a[p][p], a[q][q], a[p][q]
                    a[p][p] = c * c * app - 2.0 * s * c * apq + s * s * aqq
                    a[q][q] = s * s * app + 2.0 * s * c * apq + c * c * aqq
                    a[p][q] = 0.0
                    a[q][p] = 0.0
                    for r in range(n):
                        if r == p or r == q:
                            continue
                        arp, arq = a[r][p], a[r][q]
                        a[r][p] = c * arp - s * arq
                        a[p][r] = a[r][p]
                        a[r][q] = s * arp + c * arq
                        a[q][r] = a[r][q]
            if max_off <= 1e-13:
                break
        return min(a[i][i] for i in range(n))

    def test_mercer_tanimoto_attention_120_random_gram_psd(self) -> None:
        self.assertIs(sos.MercerTanimotoResonantAttention, pri.MercerTanimotoResonantAttention)
        rng = random.Random(2026)
        primes_pool = sos.FIRST_64_PRIMES[:12]

        min_eig_seen = float("inf")
        for trial in range(120):
            n_states = 8
            alpha = rng.uniform(0.1, 0.5)
            beta = rng.uniform(0.1, 0.5)
            gamma = rng.uniform(0.1, 0.5)
            states = []
            feats = []
            for _ in range(n_states):
                k_active = rng.randint(2, 5)
                chosen = rng.sample(primes_pool, k_active)
                ap = {
                    p: (
                        rng.uniform(0.1, 2.5),
                        [rng.gauss(0.0, 1.0) for _ in range(4)],
                        rng.uniform(0.0, 2.0 * math.pi),
                    )
                    for p in chosen
                }
                states.append(ap)
                feats.append(
                    sos.MercerTanimotoResonantAttention.encode_feature_vector(
                        ap, prime_vocab=primes_pool, alpha=alpha, beta=beta, gamma=gamma
                    )
                )

            k_mat = sos.MercerTanimotoResonantAttention.kernel_matrix(feats)
            for i in range(n_states):
                self.assertAlmostEqual(k_mat[i][i], 1.0, places=12)
                for j in range(n_states):
                    self.assertGreaterEqual(k_mat[i][j], -1e-12)
                    self.assertLessEqual(k_mat[i][j], 1.0 + 1e-12)
                    res_ij = sos.MercerTanimotoResonantAttention.resonance(
                        states[i], states[j], alpha=alpha, beta=beta, gamma=gamma
                    )
                    self.assertAlmostEqual(k_mat[i][j], res_ij, places=12)

            min_eig = self._min_sym_eigenvalue(k_mat)
            min_eig_seen = min(min_eig_seen, min_eig)
            self.assertGreaterEqual(
                min_eig, -1e-12, msg=f"Trial {trial} Gram matrix non-PSD: min_eig={min_eig}"
            )

        self.assertGreaterEqual(min_eig_seen, -1e-12)

        # Verify end-to-end attend() returns convex combination of values
        vals = [[1.0, 0.0], [0.0, 1.0], [0.5, 0.5]]
        q_states = [
            {2: (1.0, [1.0, 0.0, 0.0, 0.0], 0.0), 3: (1.0, [1.0, 0.0, 0.0, 0.0], 0.0)},
        ]
        k_states = [
            {2: (1.0, [1.0, 0.0, 0.0, 0.0], 0.0), 3: (1.0, [1.0, 0.0, 0.0, 0.0], 0.0)},
            {5: (1.0, [0.0, 1.0, 0.0, 0.0], 1.5), 7: (1.0, [0.0, 0.0, 1.0, 0.0], 2.5)},
            {2: (1.0, [0.0, 1.0, 0.0, 0.0], 3.1), 11: (1.0, [1.0, 0.0, 0.0, 0.0], 0.0)},
        ]
        outs, w_rows = sos.MercerTanimotoResonantAttention.attend(q_states, k_states, vals)
        self.assertAlmostEqual(sum(w_rows[0]), 1.0, places=12)
        self.assertGreater(w_rows[0][0], w_rows[0][1])
        self.assertGreater(outs[0][0], outs[0][1])

    def test_shingled_pr_graph_memory_mignotte_and_s3_telemetry(self) -> None:
        self.assertIs(sos.ShingledPRGraphMemory, pri.ShingledPRGraphMemory)
        self.assertIs(sos.south_pole_stereographic_s3, pri.south_pole_stereographic_s3)

        # 1. South-pole S^3 stereographic telemetry: identity -> (0,0,0), inverse roundtrip, polarity
        id_proj = sos.south_pole_stereographic_s3((1.0, 0.0, 0.0, 0.0))
        self.assertEqual(id_proj, (0.0, 0.0, 0.0))
        q_sample = sos.normalize_quaternion((0.7, -0.3, 0.5, 0.4))
        xyz = sos.south_pole_stereographic_s3(q_sample)
        q_back = sos.inverse_south_pole_stereographic_s3(xyz)
        for a, b in zip(q_sample, q_back):
            self.assertAlmostEqual(a, b, places=12)
        self.assertAlmostEqual(
            sos.signed_quaternion_alignment(q_sample, tuple(-v for v in q_sample)), -1.0, places=12
        )

        # 2. ShingledPRGraphMemory: >=10x near-neighbor vs unrelated contrast, read isolation, lock protection
        mem = sos.ShingledPRGraphMemory(max_nodes=2)
        mem.put(
            "core",
            "primorial metasurface schur boundary operator",
            {"tier": 1},
            locked=True,
            quaternion=q_sample,
        )
        mem.put(
            "ephemeral",
            "quantum banana helicopter symphony",
            {"tier": 0},
            locked=False,
        )
        # Third insert must prune 'ephemeral', never 'core'
        mem.put(
            "extra",
            "quaternionic resonant attention kernel",
            {"tier": 1},
            locked=False,
        )
        self.assertIn("core", mem.nodes)
        self.assertNotIn("ephemeral", mem.nodes)
        self.assertIn("extra", mem.nodes)

        # Contrast check with an unrelated unlocked node in a larger memory
        mem2 = sos.ShingledPRGraphMemory(max_nodes=16)
        mem2.put("near", "primorial metasurface schur boundary operator", "v_near", locked=True)
        mem2.put("unrel", "quantum banana helicopter symphony", "v_unrel", locked=False)
        hits = mem2.query("primorial schur metasurface boundary", top_k=2, mutate_on_read=False)
        self.assertEqual(hits[0][0], "near")
        contrast = hits[0][1] / max(hits[1][1], 1e-12)
        self.assertGreaterEqual(contrast, 10.0)
        # Side-effect-isolated default query did not mutate hits or entropy
        self.assertEqual(mem2.nodes["near"].hits, 0)
        self.assertEqual(mem2.nodes["near"].entropy, 0.5)

        # Opt-in mutate_on_read=True updates only top_k winners
        _ = mem2.query("primorial schur metasurface boundary", top_k=1, mutate_on_read=True)
        self.assertEqual(mem2.nodes["near"].hits, 1)
        self.assertLess(mem2.nodes["near"].entropy, 0.5)
        self.assertEqual(mem2.nodes["unrel"].hits, 0)

        # All-locked capacity refusal
        locked_mem = sos.ShingledPRGraphMemory(max_nodes=1)
        locked_mem.put("only", "locked entry", "ok", locked=True)
        with self.assertRaises(RuntimeError):
            locked_mem.put("overflow", "another", "fail", locked=False)
        self.assertIn("only", locked_mem.nodes)

        # Telemetry check
        tel = mem.node_telemetry("core")
        self.assertAlmostEqual(tel.stereographic_xyz[0], xyz[0], places=12)

        # 3. Arbitrary-precision Mignotte (t=3, m=5) CRT bounds & large-integer recovery (> 2^53)
        big_primes = (1000003, 1000033, 1000037, 1000039, 1000081)
        shards, bounds, secret_val = mem.shard_node_crt(
            "core",
            threshold_t=3,
            shard_primes=big_primes,
            secret_int=(1 << 58) + 123456789,
            enforce_mignotte_gap=True,
        )
        self.assertTrue(bounds.is_valid_gap)
        self.assertGreater(secret_val, bounds.m_max_t_minus_1)
        self.assertLess(secret_val, bounds.m_min_t)
        # Recover exact >2^53 secret from any 3-subset of the 5 shards
        self.assertEqual(mem.reconstruct_node_crt(shards[:3], threshold_t=3), secret_val)
        self.assertEqual(mem.reconstruct_node_crt(shards[2:], threshold_t=3), secret_val)
        self.assertEqual(
            mem.reconstruct_node_crt([shards[0], shards[2], shards[4]], threshold_t=3),
            secret_val,
        )


if __name__ == "__main__":
    unittest.main()
