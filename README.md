# `surfaceos` (`primorial`) — Write-Once Physical & Representational AI SDK

[![License: Apache-2.0](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](./LICENSE)
[![Python 3.9+](https://img.shields.io/badge/Python-3.9%2B-emerald.svg)](https://www.python.org/)
[![Zero Dependencies](https://img.shields.io/badge/Core_Dependencies-Zero-gold.svg)](./pyproject.toml)
[![Lean 4 Verified](https://img.shields.io/badge/Lean_4_Proofs-primorial--lean-purple.svg)](https://github.com/primorial-systems/primorial-lean)

**`surfaceos`** (also importable as **`primorial`**) is the open-core Python & hardware library from [**Primorial Systems**](https://primorialsystems.com). It implements the **Substrate Cost & Representational Compression Principle**:

> Whenever a physical wave, topological, or admittance computer computes via an inherent structural compression mechanism ($\Gamma_{\text{comp}}(N) > \kappa_{\text{emul}}(N)$), running its compressed operator in software on commodity digital silicon beats conventional digital algorithms on that exact same silicon (`$0` custom BOM)—while the exact same Python code drives physical **Primorial `UMA` Computational Surfaces** over USB-Serial whenever interacting directly with real-world RF, ultrasonic, impedance, or microfluidic fields.

---

## Installation

```bash
# Install directly from GitHub (zero required dependencies!)
pip install git+https://github.com/primorial-systems/surfaceos.git

# Or install with optional NumPy, PyTorch, and USB-Serial hardware extras:
pip install "surfaceos[all] @ git+https://github.com/primorial-systems/surfaceos.git"

# Or download the prebuilt wheel / source archive from:
# https://primorialsystems.com/#sdk
```

Verify your runtime backends and attached `UMA` hardware at any time:
```bash
surfaceos-doctor
```

---

## Write-Once Quickstart: Software Silicon (`$0` BOM) $\leftrightarrow$ `UMA` Physical Hardware

```python
import primorial as pri  # or: import surfaceos as sos

# 1. Unified ExecutionContext ("auto" selects representational software for digital data
#    and physical USB / Digital-Twin transport for physical surface workloads)
ctx_sw = pri.ExecutionContext(backend="auto", modality="digital", dofs=2048)
ctx_hw = pri.ExecutionContext(backend="hardware:uma64")  # USB-Serial UMA-64 (auto-twin fallback)

# 2. Write-Once 2D Dirichlet-to-Neumann (DtN) Schur & Kron Resistance Operator
dtn_sw = pri.DtNSchurLayer2D(n_grid=8, p_ports=16, context=ctx_sw)
dtn_hw = pri.DtNSchurLayer2D(n_grid=8, p_ports=16, context=ctx_hw)
print("Kron R_eff (Software vs Hardware Twin):",
      dtn_sw.kron_effective_resistance(0, 8),
      dtn_hw.kron_effective_resistance(0, 8))

# 3. Drop-In Low-Bit LLM & Sequence Upgrades (Zero Extra Runtime FLOPs)
rope_1d = pri.DiophantineRoPE1D(head_dim=64)            # {2,3}+Golden anti-clumped 1D RoPE
rope_3d = pri.PrimeRootVideoRoPE3D(head_dim=36)         # [sqrt3,sqrt5,sqrt7]+{2,3} 3D Video RoPE
ssm     = pri.PrimorialRingSSM(primes=(2, 3, 5, 7, 11, 13))  # 41 floats -> 30,030-token CRT horizon!
moe     = pri.KerrBeckmannMoERouter(num_experts=8, top_k=2, quantize_logits_int4=True)  # 0.0% drops!
kv      = pri.GaugeFoldedINT4KVCache(head_dim=16, rope_commuting_pairs=True)            # 100% sink-immune
```

---

## `primorial-llm` (`surfaceos.llm`) — Open-Core Pretrained LLM & GGUF Optimizer (`v1.3.0`)

`surfaceos` `v1.3.0` includes our zero-shot post-training LLM surgery CLI (`primorial-llm` / `surfaceos-llm`) and standalone scripts (`scripts/optimize_hf_model.py`, `scripts/upload_to_huggingface.py`, `scripts/optimize_gguf_lmstudio.py`) for **HuggingFace / PyTorch** (`331M` to `56.4B` parameters) and **LM Studio / `llama.cpp` GGUF v3**, zero-code-change plugin auto-discovery (`surfaceos.llm_plugins`) for licensed `SurfaceOS-Enterprise` environments, **8 executed operator quickstart notebooks** (`notebooks/01`–`08`), and the **[SDK & UMA Hardware Manual (`PDF`)](./docs/SurfaceOS_v1.2_SDK_and_Hardware_Manual.pdf)**:

```bash
# 1. Inspect activation outliers, t=0 BOS Attention Sinks, and Key skew on any HuggingFace model
primorial-llm inspect TinyLlama/TinyLlama-1.1B-Chat-v1.0

# 2. Export a standalone .safetensors 32-BOP MX-W4A4 + RoPE Q/K Gauge HuggingFace Hub package
primorial-llm export-hf TinyLlama/TinyLlama-1.1B-Chat-v1.0 -o ./TinyLlama-1.1B-Primorial-MX-W4A4

# 3. Upload directly to HuggingFace Hub
primorial-llm upload-hf ./TinyLlama-1.1B-Primorial-MX-W4A4 --repo-id lonestar108/TinyLlama-1.1B-Chat-Primorial-MX-W4A4

# 4. Optimize an LM Studio / llama.cpp GGUF v3 model (lossless QK-Norm M-RoPE gauge + Q8_0->Q4_K)
primorial-llm optimize-gguf ~/.cache/lm-studio/models/.../model.gguf -o ~/.cache/lm-studio/models/Primorial-Systems/model-optimized
```

Pre-optimized open-weight checkpoints on HuggingFace Hub:
- **[`lonestar108/Qwen4-35B-A3B-Primorial-Sub8pct-GGUF`](https://huggingface.co/lonestar108/Qwen4-35B-A3B-Primorial-Sub8pct-GGUF)** (`15.81 GiB` language / `17.87 GB` w/ `mmproj-BF16` = **`7.53%` of `FP32` [`13.29×` vs `FP32`, `2.025×` smaller than `Q4_K`], `2.41 bpw`** — `56.38B`-parameter native Apple Metal / LM Studio / `llama.cpp` `GGUF v3` running at `1M` context on `24 GB` / `32 GB` unified RAM).
- **[`lonestar108/Qwen4-35B-A3B-Primorial-Gauge-Q4K-GGUF`](https://huggingface.co/lonestar108/Qwen4-35B-A3B-Primorial-Gauge-Q4K-GGUF)** (`35.27 GB` native LM Studio / `llama.cpp` `GGUF v3`, `-821 MB` smaller, `11`-layer `QK-Norm` `M-RoPE` gauge folded for `1M`-context KV quantization).
- **[`lonestar108/TinyLlama-1.1B-Chat-Primorial-MX-W4A4`](https://huggingface.co/lonestar108/TinyLlama-1.1B-Chat-Primorial-MX-W4A4)** (`771 MB` `.safetensors`, `2.72×` smaller than `FP16`, `32 BOPs/MAC = 8×` BOP cut, `+0.085` ΔPPL).
- Standalone Preprint Paper: [`docs/papers/Capacity_Matched_MX_W4A4_and_RoPE_Gauge_LLM_Optimization.md`](./docs/papers/Capacity_Matched_MX_W4A4_and_RoPE_Gauge_LLM_Optimization.md) (`.tex` / `.pdf`).

---

## Machine-Checked Lean 4 Formal Verification ([`primorial-lean`](https://github.com/primorial-systems/primorial-lean))

The mathematical invariants underlying `surfaceos` Open-Core and *Communications I–IX* are machine-verified in **Lean 4 (`v4.37.1`) + Mathlib4** with **zero `sorry`s** and pure kernel axioms (`[propext, Classical.choice, Quot.sound]`) in our companion public repository [**`primorial-systems/primorial-lean`**](https://github.com/primorial-systems/primorial-lean) (`PrimorialLean/Papers/CommunicationsI_IX.lean`):

| `surfaceos` Open-Core Module | Formally Verified Invariants (`primorial-lean`, `Apache-2.0`) |
| :--- | :--- |
| `DiophantineRoPE1D`, `PrimorialRingSSM` | Pairwise-coprime subharmonic freedom (`coprime_subharmonic_freedom`), Diophantine comma chain $1 < \frac{225}{224} < \frac{81}{80} < \frac{64}{63} < \frac{256}{243}$ (`diophantine_comma_hierarchy`), and `41`-float $\to 30{,}030$-step CRT horizon (`twist_and_totient_invariants`) |
| `DtNSchurLayer2D` | Kirchhoff Laplacian symmetry, zero-row-sum conservation, bond-disorder PSD/SPD invariance (`kirchhoff_bond_disorder_psd`, `kirchhoff_strict_spd_of_pos_shunt`), exact interior Schur complement (`schur_dtn_elimination`), and Tellegen boundary-bulk energy (`tellegen_dtn_bulk_energy_identity`) |
| `ReciprocalWaveLayer2D` | Exact non-asymptotic finite-$\beta$ contrastive polarization gradient (`contrastive_nudge_polarization_exact`, zero $O(\beta^2)$ error) and $U(1)$ source-phase invariance (`contrastive_gradient_phase_invariance`) |
| `DarkTrapOptimizer`, `Chiral108GraphLayer` | Curvature-tamed funnel contraction vs. degenerate quintic repulsion (`dark_trap_tamed_funnel_negative_drift`), `12V-24E` planar 3-coloring / Miura-ori Maekawa flat-foldability (`cdtn01_planar_3coloring_and_maekawa_certificate`), skew-gyrator Cayley passivity (`skew_gyrator_cayley_passivity`), and First-Law $\mathrm{COP}_{\mathrm{total}} < 1$ (`closed_box_first_law_and_subunity_cop`) |

---

## Open-Core (`surfaceos`) vs. `SurfaceOS-Enterprise` (`surfaceos_pro`)

Primorial Systems maintains a clear two-tier architecture matching our open scientific corpus (*Communications I–IX*) and commercial/defense systems:

| Capability Area | **`surfaceos` Open-Core (`Apache-2.0`, This Repo)** | **`SurfaceOS-Enterprise` (`surfaceos_pro`, Commercial / NDA)** |
| :--- | :--- | :--- |
| **Write-Once HAL & Hardware** | `ExecutionContext` (`auto`, `python`, `numpy`, `torch`, `hardware:usb`, `hardware:twin`), `SubstrateAdvisor`, `Day-1 5×5` & `UMA-64` Serial Driver | `64 GSa/s` On-Die Chiplet Driver, Automated `Super-Q` Backplane Trim, Closed-Loop First-Law Calorimetry Controller, `UMA-169` Multi-Board 3D Cube Bus |
| **Unified 4-Rung LLM Compression & Compact Training** | **Rung 1 (`~30–35%` Size, `0`-Shot):** `primorial-llm` `32-BOP` `MX-W4A4` (`8×` BOP cut), lossless `1M`-context `RoPE`/`M-RoPE` `QK-Norm` KV gauge surgery, and public HuggingFace / `GGUF v3` checkpoints | **Rung 2 (`< 10%` `FP16` SafeTensors & `7.53%` `FP32` `56.4B` MoE Native Metal `GGUF v3` + `9.14×` `3-Bit` KV + `79.9 tok/s` Metal `W4A4` + `50%` `O(1)` `PrimorialRingSSM` KV Hybrid)**, **Rung 3 (`105×` `< 1%` Teacher-to-Wave-Ternary Distillation)**, and **Rung 4 (`10%` $\to$ `0.36%` `FP16` [`277×` shrink] Compact Wave-Cavity & `DtN` Episodic Pretraining beating `100%` dense Transformer PPL)** (*USPTO Patent Pending*) |
| **Low-Bit Quantization & PDEs** | `INT4`/`INT8` Flash & $\Delta\Sigma$ Slices, `32-BOP` `MX-W4A4Linear`, `RoPE`-Commuting `GaugeFoldedINT4KVCache` | **`INT4 → 10⁻¹² FP64` Certified Scientific PDE Notay-FCG Co-Processor**, `DataMUX-F1` `[3,5,7]` 3-PDE Bus, **`W4A4G4` Nonlinear Training Engine** |
| **Sequence, `SSM` & `RoPE`** | `DiophantineRoPE1D` (`{2,3}`+Golden), `PrimeRootVideoRoPE3D`, `PrimorialRingSSM` (`6.47B` CRT horizon), `PrimorialLinearAttention`, `DivisorHasseEmbedding` | **Non-Abelian `[3,5,7]` Artin $\mathcal{B}_3$ Clutched Braid `SSM`** (`TC^0`-breaking state tracking) & `+24 dB` Off-Lattice Spectral-Silence Glitch Filter |
| **`MoE` Routing & Test-Time Search** | Single-Node `0.0%`-Drop `INT4` `KerrBeckmannMoERouter` + Live GPU-Outage Rerouting | **Multi-Node `EP=16` Two-Tier NIC+FFN InfiniBand Optimizer (`7.0×` traffic cut)**, **Murray ($\mu=4/3$) Dynamic Rank Morphogenesis**, **Latent Token-Tree Aharonov–Bohm Homotopy `MCTS` & Counterexample Vortex Nucleation** |
| **Diffusion, GNNs & Continual Editing** | Foundational Operator-Split `DarkTrapOptimizer` & `Chiral108GraphLayer` | **`2-Hop` Waveguide Kempe Discrete Diffusion & `2.96×` Chiral Speculative Decoder**, **Port-$\Sigma$ Multi-Agent Rogue Quarantine**, **`{2,3}`-Transparent `[5,7,11]` Homeostatic Model Knowledge Editor (`0%` syntax forgetting)** |
| **Implicit Layers, Self-Healing, 3D & Quantum** | 2D `DtNSchurLayer2D`, `ReciprocalWaveLayer2D` (`Wave-XOR`), 2D `PlaquetteVortexRegister2D` (`36%` noise plateau) | **Theorem 1 `128×`-Memory-Cut `INT8` Implicit `DEQ` Trainer**, **Live `50%`-Dead Weight Self-Healing & Murray Angiogenesis**, **4D Mirror-Free Time-Refraction**, **Passive-Pedestal $\mathcal{PT}$ $\text{EP}_2/\text{EP}_3$ (`+459×` SNR) Heads**, **`2-Bit` 3D Hopfion Pointer Machine**, **`24`-Skin Occluded 3D `DtN` World Model & `19:1` 3D Faraday Peeling**, **`4 K` `[2,3,5,7]` Qutrit / $108^\circ$ JJA Engine** |

When `surfaceos-enterprise` (`v1.3.0+`) is installed in an authorized environment, `surfaceos` discovers it automatically (`sos.has_enterprise() == True`, `sos.llm.enterprise_llm()`) and extends `primorial-llm` across all 4 rungs with zero code changes. For Enterprise licensing, `UMA-169` Developer Workstations, or SBIR/Defense teaming, visit **[primorialsystems.com](https://primorialsystems.com/#contact)**.

---

## Running Tests

```bash
PYTHONPATH=src python3 -m unittest discover -s tests -v
```
