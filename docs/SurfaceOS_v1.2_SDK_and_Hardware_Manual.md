---
title: "SurfaceOS v1.2 — SDK & UMA Hardware Operator Manual"
subtitle: "Write-Once Physical & Representational Computing (`surfaceos` / `primorial`, Apache-2.0)"
author: "Primorial Systems (Sebastian Schepis)"
date: "December 2026"
geometry: margin=0.85in
fontsize: 10.5pt
toc: true
toc-depth: 2
---

# 1. Overview & The Substrate Cost Principle

**`surfaceos`** (also importable as **`primorial`**) is the Open-Core (`Apache-2.0`) Python and physical hardware SDK from **Primorial Systems** (`https://primorialsystems.com`). It implements the **Theorem-II Substrate Cost & Representational Compression Principle**:

- **Regime A (Representational Silicon, `$0` Custom BOM):** Whenever a physical wave, topological, or admittance operator achieves structural compression $\Gamma_{\mathrm{comp}}(N) > \kappa_{\mathrm{emul}}(N)$ on a digital-in to digital-out workload below the converter crossover $M_{\mathrm{cross}}$, executing that compressed operator in software (`python`, `numpy`, or `torch`) outperforms conventional digital algorithms on the exact same commodity silicon.
- **Regime C (Physical Transduction):** When interacting directly with live RF, ultrasonic, microfluidic, or impedance fields (`modality="physical"`), `ExecutionContext` dispatches the exact same Python operator code to attached **Primorial `UMA` Computational Surfaces** over USB-Serial (with automatic calibrated fallback to `UMADigitalTwin` when no board is attached).

All mathematical invariants in the Open-Core SDK are machine-verified in **Lean 4 + Mathlib4** with zero `sorry`s and pure kernel axioms in [`primorial-systems/primorial-lean`](https://github.com/primorial-systems/primorial-lean).

---

# 2. Installation & Runtime Diagnostics

## 2.1 Installing `surfaceos` v1.2.0

```bash
# Zero-dependency pure-Python core (Python >= 3.9)
pip install surfaceos

# Full optional accelerators (NumPy, PyTorch, HuggingFace Transformers, PySerial)
pip install "surfaceos[all]"
```

## 2.2 Verifying Installation (`surfaceos-doctor`)

```bash
surfaceos-doctor
surfaceos-doctor --json --modality physical --dofs 2048
```

`surfaceos-doctor` reports:
1. Active `ExecutionContext` backend (`torch`, `numpy`, `python`, or `hardware:usb`).
2. Installed optional accelerators (`numpy`, `torch`, `pyserial`).
3. Auto-discovered `UMA` USB-Serial port (`/dev/cu.usbserial*`, `/dev/cu.usbmodem*`, `/dev/ttyACM*`, `/dev/ttyUSB*`).
4. `SurfaceOS-Enterprise` (`surfaceos_pro`) plugin discovery status (`sos.has_enterprise()`).

---

# 3. Write-Once Hardware Abstraction Layer (`surfaceos.hal`)

## 3.1 `ExecutionContext` & `SubstrateAdvisor`

`ExecutionContext` accepts `backend` in:
`"auto"`, `"python"`, `"numpy"`, `"torch"`, `"hardware:usb"`, `"hardware:twin"`, `"hardware:uma64"`, `"hardware:uma169"`.

```python
import primorial as pri

ctx_sw = pri.ExecutionContext(backend="auto", modality="digital", dofs=2048)
ctx_hw = pri.ExecutionContext(backend="hardware:uma64")  # 8x8 interior, 16 perimeter ports

dtn_sw = pri.DtNSchurLayer2D(n_grid=8, p_ports=16, context=ctx_sw)
dtn_hw = pri.DtNSchurLayer2D(n_grid=8, p_ports=16, context=ctx_hw)
assert abs(dtn_sw.kron_effective_resistance(0, 8) - dtn_hw.kron_effective_resistance(0, 8)) < 1e-10
```

## 3.2 `UMA` USB-Serial / WebSerial JSON Protocol (`v1.1+`)

`UMASerialHardwareDriver` communicates at `115200` baud over USB-Serial with `Day-1 5x5` ESP32 (`uma-hardware-starter`) and `UMA-64` ESP32 firmware (`SurfaceOS_ESP32_Hardware_Console.html`).

| Command | Payload Example | MCU Response / Behavior |
| :--- | :--- | :--- |
| `PING` | `{"cmd":"PING"}` | Returns liveness ack and firmware version |
| `STATUS` | `{"cmd":"STATUS"}` | Returns active mode, NVS calibration state, and stream Hz |
| `DTN` | `{"cmd":"DTN","V":[[...]]}` | Clamps boundary port voltages and returns `{"I_ports":...,"phi_grid":...}` |
| `STREAM` | `{"cmd":"STREAM","enabled":true,"fast":true,"compact":true,"hz":25}` | Enables $\ge 20\text{ FPS}$ compact telemetry frames |
| `CAL_SAVE` | `{"cmd":"CAL_SAVE"}` | Saves baseline calibration to ESP32 NVS flash (`Preferences.h`) |
| `CAL_LOAD` | `{"cmd":"CAL_LOAD"}` | Restores baseline calibration from ESP32 NVS flash |

When `UMASerialHardwareDriver._read_json_reply()` awaits a command response, it automatically skips unsolicited compact streaming frames (`{"m":...,"g":...}`) so `DTN`, `PING`, `STATUS`, and NVS calls remain deterministic even during `25 Hz` live WebSerial streaming.

---

# 4. Core Surface, Sequence, Routing & Quantization Operators

## 4.1 `surfaceos.surfaces`

- **`DtNSchurLayer2D(n_grid=15, p_ports=24, gamma_leak=0.0, context=None)`**
  Eliminates $(n_{\mathrm{grid}}-2)^2$ interior nodes onto $p_{\mathrm{ports}}$ perimeter ports via exact Cholesky Schur elimination (or live Kelvin-port hardware measurement). Provides `.forward()`, `.reconstruct_dtn_matrix()`, and `.kron_effective_resistance(port_a, port_b)`.
- **`build_orthonormal_fourier_modes(p_ports=24)`**
  Generates $(p_{\mathrm{ports}} - 1) \times p_{\mathrm{ports}}$ orthonormal zero-mean boundary excitation modes.
- **`ReciprocalWaveLayer2D.wave_xor_truth_table()`**
  Evaluates quadratic wave intensity interference at the antisymmetric dark port across $\{0,1\}^2$.
- **`PlaquetteVortexRegister2D(n_grid=16)`**
  Encodes integer topological charges $w \in \{-1, 0, +1\}$ and decodes them blindly via discrete $2\times 2$ contour phase circulation under AGC `INT4` I/Q quantization.

## 4.2 `surfaceos.sequence`

- **`DiophantineRoPE1D(head_dim=64, max_wavelength=4096.0, e_max=5)`**
  `{2,3}`+Golden anti-clumped 1D rotary embedding (`torch_inv_freq()` drop-in for HuggingFace models).
- **`PrimeRootVideoRoPE3D(head_dim=36)`**
  $[\sqrt{3}, \sqrt{5}, \sqrt{7}] + \{2,3\}$ spatiotemporal 3D RoPE eliminating frozen `INT4` axial pairs under unit 3D motion.
- **`PrimorialRingSSM(primes=(2, 3, 5, 7, 11, 13))`**
  Pairwise-coprime multi-ring state-space memory achieving multiplicative Chinese Remainder Theorem horizon $\mathrm{LCM}(p_1,\dots,p_R)$ (`41` floats $\to 30{,}030$ tokens; `129` floats for first 10 primes $\to 6.47\times 10^9$ tokens).
- **`PrimorialLinearAttention(value_dim, carriers=(2, 3, 5, 7, 11), window=210)`**
  $O(1)$ streaming frequency-multiplexed fast-weight memory across coprime carrier periods.
- **`DivisorHasseEmbedding`**
  `6D` prime-divisor Hasse entailment (`entails(a, b)`) and Gor'kov-equalized multiplicity barycenters (`multiplicity_barycenter(n)`).

## 4.3 `surfaceos.routing`

- **`KerrBeckmannMoERouter(num_experts, top_k=2, beta_kerr=0.42, fw_iters=18, quantize_logits_int4=False)`**
  Closed-form Frank-Wolfe Wardrop equilibration with zero `exp()` calls, `INT4` router-logit support, strict capacity compliance (`0.0%` token drops, `0.0%` starvation), and live `dead_experts` failover.

## 4.4 `surfaceos.quant`

- **`quantize_signed_b_bit(vec, bits=4)`** and **`delta_sigma_int4_slices(vec, n_slices=2, bits=4)`**
  Hardware-honest symmetric signed quantization (`[-7, +7]` at `INT4`) and causal residual `Delta-Sigma` slicing.
- **`ChannelEquilibrator(n_weight_slices=1, n_act_slices=2)`**
  Capacity-matched diagonal equilibration $D_{cc} = (\|X_c\| / \|W_c\|)^{\alpha^*}$ with $\alpha^* = n_w / (n_w + n_x) = 1/3$ for `32-BOP` `1x2` `MX-W4A4`.
- **`MXW4A4Linear`** & **`TorchMXW4A4Linear`**
  `32 BOPs/MAC` (`INT4 x INT4`) linear projection surviving `400x+` activation outliers.
- **`GaugeFoldedINT4KVCache(head_dim, bits=4, rope_commuting_pairs=True)`**
  Zero-bit-overhead `RoPE`-commuting `INT4` KV-cache immune to `600x` Attention Sinks and `250x` Key channel outliers.

## 4.5 `surfaceos.relaxation`

- **`DarkTrapOptimizer(lr=0.08, alpha_agit=0.65, u_c=0.25, dt=0.05, grad_clip=6.0)`**
  Two-stage operator-split absorbing-state optimizer with tamed gradient contraction and quadratic-zero agitation $T_{\mathrm{eff}}(U) = \alpha U^2 / (U_c + U)$.
- **`Chiral108GraphLayer(step_gain=0.45)`**
  `108°` Bosma forward-biased directed graph layer (`|S21|^2 = 0.8194`, `|S12|^2 = 0.0123`, `+18.25 dB` forward isolation).

---

# 5. `primorial-llm` CLI & Post-Training LLM Optimization (`surfaceos.llm`)

The `primorial-llm` (alias `surfaceos-llm`) CLI provides zero-shot post-training optimization for HuggingFace PyTorch checkpoints and LM Studio / `llama.cpp` `GGUF v3` models:

```bash
# Inspect outlier channels, t=0 Attention Sinks, and Key skew
primorial-llm inspect TinyLlama/TinyLlama-1.1B-Chat-v1.0

# Export standalone .safetensors MX-W4A4 + RoPE Q/K gauge package
primorial-llm export-hf TinyLlama/TinyLlama-1.1B-Chat-v1.0 -o ./TinyLlama-MX-W4A4

# Optimize a GGUF v3 model (lossless M-RoPE QK-Norm gauge + Q8_0 -> Q4_K)
primorial-llm optimize-gguf model.gguf -o ./model-optimized
```

---

# 6. Operator Quickstart Notebooks (`notebooks/`)

All 8 interactive operator notebooks ship pre-executed in `notebooks/`:

1. `01_execution_context_and_substrate_advisor.ipynb` — `ExecutionContext` & Theorem-II `SubstrateAdvisor`
2. `02_dtn_schur_and_kron_resistance.ipynb` — `DtNSchurLayer2D` & Kron $R_{\mathrm{eff}}$ parity
3. `03_diophantine_rope_1d_and_3d_video.ipynb` — `DiophantineRoPE1D` & `PrimeRootVideoRoPE3D`
4. `04_primorial_ring_ssm_and_linear_attention.ipynb` — `PrimorialRingSSM`, `PrimorialLinearAttention` & `DivisorHasseEmbedding`
5. `05_kerr_beckmann_moe_routing.ipynb` — `KerrBeckmannMoERouter` (`0%` drops + dead-rank failover)
6. `06_mx_w4a4_and_gauge_folded_int4_kv_cache.ipynb` — `MXW4A4Linear`, `TorchMXW4A4Linear` & `GaugeFoldedINT4KVCache`
7. `07_dark_trap_chiral_108_and_plaquette_vortex.ipynb` — `DarkTrapOptimizer`, `Chiral108GraphLayer`, `ReciprocalWaveLayer2D` & `PlaquetteVortexRegister2D`
8. `08_primorial_llm_and_uma_hardware_serial.ipynb` — `GGUF` M-RoPE gauge, `Q4_K` quantization & `UMASerialHardwareDriver`

---

# 7. `SurfaceOS-Enterprise` Plugin Bridge (`surfaceos_pro`)

`surfaceos` discovers `surfaceos-enterprise` (`surfaceos_pro`) automatically via the `surfaceos.plugins` entrypoint:

```python
import surfaceos as sos

print(sos.enterprise_status())
if sos.has_enterprise():
    pro = sos.require_enterprise()
```

Commercial `surfaceos-enterprise` distributions include vectorized PyTorch/NumPy backends across Modules `01`–`06` and offline Ed25519 cryptographic license validation. Contact `https://primorialsystems.com/#contact` for commercial licensing or hardware developer kits.
