# Capacity-Matched Microscaling `W4A4`, Offline `RoPE`-Commuting `KV` Gauge Surgery, and Pairwise-Coprime Ring `SSM` Hybridization: Zero-Shot Post-Training LLM Compression from `331M` to `35B` Parameters

**Author:** Sebastian Schepis  
**Affiliation:** Primorial Systems, Inc. (`sschepis@gmail.com`, [primorialsystems.com](https://primorialsystems.com))  
**Open-Source Implementation (`Apache-2.0`):** [`github.com/primorial-systems/surfaceos`](https://github.com/primorial-systems/surfaceos) (`v1.1.0`, CLI `primorial-llm`)  
**Reference Optimized Checkpoint:** [`huggingface.co/lonestar108/TinyLlama-1.1B-Chat-Primorial-MX-W4A4`](https://huggingface.co/lonestar108/TinyLlama-1.1B-Chat-Primorial-MX-W4A4)

---

## Abstract

Compressing both weights and activations of pretrained Large Language Models (LLMs) to `4-bit` integers (`W4A4`, `16`–`32` bit-operations per multiply-accumulate vs. `256` BOPs in `FP16` and `64` BOPs in `W8A8`) without retraining is obstructed by two severe emergent pathologies: (i) heavy-tailed activation outlier channels reaching **`4,140×`** in `1.1B`-scale models and **`42,709×`** in `32.8B`-scale frontier reasoning models, which overflow single-slice `INT4` dynamic range even after symmetric `SmoothQuant` ($\alpha = 1/2$) migration; and (ii) **`t = 0` Beginning-of-Sequence (BOS) Attention Sinks** coupled with **`78×`–`538×` per-channel Key skew** (including inside `FP32` pre-rotary `QK-Norm` vectors of modern hybrid `M-RoPE` architectures), which collapse `INT4` KV-cache retrieval to `0.0%`.

We introduce three hardware-honest, post-training operator transformations requiring **zero full-model gradient updates**:
1. **Capacity-Matched `32-BOP` Microscaling `MX-W4A4` ($\alpha^* = 1/3$):** Pairing `1` block-scaled `INT4` weight slice (`2` weights packed per `uint8` byte, group size `32`) with `2` causal residual ($\Delta\Sigma$) `INT4` activation slices shifts the minimax channel-equilibration exponent from $\alpha = 1/2$ to $\alpha^* = 1/3$, cutting compute bit-operations **`8.0×`** relative to `FP16` (`0.5×` of `W8A8`) while absorbing `42,709×` outliers without runtime Hadamard matrix multiplications.
2. **Zero-FLOP Offline `SO(2)` `RoPE` & `M-RoPE` Commuting `Q/K` Gauge Surgery:** By enforcing pairwise isotropy across rotary planes `(j, j + D/2)` (and 4-tuple isotropy `{2j, 2j+1, 2j+R/2, 2j+1+R/2}` plus exact coordinate-wise gauges on unrotated dimensions `[R .. D)` in partial-`M-RoPE` `QK-Norm` models), Key channel skew is folded offline into pretrained weights with **exact `1.00000000` pre-quantization cosine invariance** and **`0` runtime FLOPs**.
3. **Layer-Wise `O(1)` Pairwise-Coprime Primorial Ring `SSM` Hybridization:** Replacing `50%` of interior attention layers via activation-tape-free layer-wise distillation into damped delay rings of pairwise-coprime periods `(1, 2, 3, 5, 7, 11, 13, 17, 19, 23)` yields a Chinese Remainder Theorem (`CRT`) alias-free horizon of `223,092,870` tokens with **`0` KV-cache bytes**, shrinking `128k`-context KV memory **`7.52×`**.

Evaluated across four pretrained HuggingFace architectures spanning a `100×` parameter range (`facebook/opt-350m`, `gpt2-large`, `TinyLlama-1.1B-Chat-v1.0`, and `32.76B` `Qwen/QwQ-32B` streamed in `< 4 GB` RAM on official `WikiText-2`) plus native `GGUF v3` surgery on `Qwen4-35B-A3B`, our zero-shot `32-BOP` `MX-W4A4` pipeline compresses **`Qwen/QwQ-32B` from `61.03 GB` to `19.26 GB` (`3.17×` shrink, fitting a single `24 GB` GPU)** at official **`WikiText-2` perplexity `16.950` (`+0.707` vs. `16.243` `FP16`)**—achieving **`166.5×` lower perplexity than `SmoothQuant W4A4` (`2,822.73`)** and **`17,212×` lower than `Naive W4A4` (`291,746.65`)**—while restoring `INT4` KV multi-needle recall from **`0.0% → 96.7%`**.

---

## 1. Introduction & Related Work

Memory bandwidth and multiply-accumulate (MAC) energy dominate LLM inference cost. While weight-only `4-bit` quantization (`GPTQ` [Frantar et true 2023], `AWQ` [Lin et al. 2024]) reduces static weight traffic by dequantizing weights back to `FP16` prior to `FP16 × FP16` (`256`-BOP) matrix multiplications, true low-bit arithmetic (`W4A4`, `INT4 × INT4`) requires quantizing **both** operands to signed `4-bit` integers $q \in \{-7, \dots, +7\}$ ($L_4 = 7$, `15` symmetric levels).

### 1.1 Why Single-Slice `W4A4` and Symmetric `SmoothQuant` Break on Frontier Models
`SmoothQuant` [Xiao et al. 2023] migrates activation outlier amplitude $a_j = \max_t |X_{t,j}|$ into column weight amplitude $w_j = \max_i |W_{i,j}|$ via a diagonal similarity $Y = (X \operatorname{diag}(s)^{-1})(\operatorname{diag}(s) W^\top)$ with $s_j = (a_j / w_j)^\alpha$ and default symmetric exponent $\alpha = 0.5$. Under `W8A8` ($L_8 = 127$), an outlier ratio $\rho_j = a_j / w_j \approx 4{,}000$ produces balanced peak ratio $\sqrt{4{,}000} \approx 63.2 < 127$, succeeding cleanly. Under `W4A4` ($L_4 = 7$), however, our empirical calibration of `TinyLlama-1.1B` ($\rho_{\max} = 4{,}140.3\times$) and `Qwen/QwQ-32B` ($\rho_{\max} = 42{,}709.1\times$) yields $\sqrt{42{,}709.1} \approx 206.7 \gg 7$, causing severe `4-bit` step-size starvation across non-outlier channels and collapsing `Qwen/QwQ-32B` `WikiText-2` perplexity from `16.243` to `2,822.733`.

Recent rotation-based `W4A4` methods (`QuaRot` [Ashkboos et al. 2024], `SpinQuant` [Liu et al. 2024]) disperse activation outliers across channels via online Walsh–Hadamard transforms, but introduce **online runtime Hadamard matrix multiplications** on activations and KV caches at every layer and often require Cayley-optimized rotation training. By contrast, we ask: *can we match or exceed `W8A8` efficiency (`32 BOPs/MAC = 0.5× W8A8`) at `4-bit` weight footprint (`2` weights/byte) with **zero online rotation matrices** and **zero gradient updates**?*

---

## 2. Capacity-Matched `32-BOP` Microscaling `MX-W4A4` ($\alpha^* = 1/3$)

### Theorem 1 (Asymmetric Minimax Outlier Exponent $\alpha^* = 1/3$)
*Let a linear layer compute $Y = X W^\top$ where weights $W \in \mathbb{R}^{d_{\text{out}} \times d_{\text{in}}}$ are quantized with $S_W = 1$ block-scaled signed `INT4` slice (`15` levels per group of $G = 32$ input channels) and activations $X \in \mathbb{R}^{T \times d_{\text{in}}}$ are quantized online via $S_A = 2$ sequential block-floating residual ($\Delta\Sigma$) `INT4` slices:*
$$X^{(0)} = Q_{4,G}(X_{\text{bal}}), \qquad X^{(1)} = Q_{4,G}\!\left(X_{\text{bal}} - X^{(0)}\right), \qquad \widehat{X}_{\text{bal}} = X^{(0)} + X^{(1)}.$$
*Then:*
1. *Total arithmetic bit-operations per MAC equal $\text{BOPs} = 4 \times 4 \times (S_W S_A) = 16 \times 2 = 32\text{ BOPs/MAC}$ (`8.0×` lower than `FP16`'s `256` BOPs and `2.0×` lower than `W8A8`'s `64` BOPs), while static weight storage remains `1` slice (`0.5` bytes/weight + `0.0625` bytes/weight `FP16` group-32 scale = `4.50` effective bits/weight).*
2. *Because the `2`-slice residual quantizer shrinks worst-case per-group quantization error quadratically in the level count ($\varepsilon_A \propto \|X_{\text{bal}}\|_\infty / L_4^2$, effective resolution $15^2 = 225 > 127$), whereas the `1`-slice weight quantizer scales linearly ($\varepsilon_W \propto \|W_{\text{bal}}\|_\infty / L_4$), minimizing the first-order output perturbation bound*
$$\|\Delta Y\|_F \le C_1 \frac{\max_j (a_j / s_j)}{L_4^2} \|W\|_F + C_2 \frac{\max_j (w_j s_j)}{L_4} \|X\|_F$$
*with respect to the channel balance $s_j = (a_j / w_j)^\alpha$ equates marginal distortion exponents $(1 - \alpha) / 2 \leftrightarrow \alpha$, yielding the asymmetric capacity-matched optimum $\alpha^* = \frac{1}{1 + 2} = \frac{1}{3}$ (more generally $\alpha^* = \frac{S_W}{S_W + S_A}$).*

Under $\alpha^* = 1/3$, a frontier `42,709×` outlier channel experiences migrated weight factor $(42{,}709)^{1/3} \approx 34.96$ (absorbed locally within its `32`-element weight microscale without polluting the other `99.4%` of each `5,120`-dim row) while residual activation factor $(42{,}709)^{2/3} \approx 1{,}222$ is resolved across the two `15`-level $\Delta\Sigma$ slices ($1{,}222 / 225 \approx 5.43 < 7$).

---

## 3. Zero-FLOP Offline `SO(2)` `RoPE` & `M-RoPE` Commuting `Q/K` Gauge Surgery

### Theorem 2 (Exact Rotary & Partial-`M-RoPE` Gauge Invariance)
*In Grouped-Query Attention (GQA) with $H_q$ query heads sharing $H_{kv}$ key-value heads ($r = H_q / H_{kv}$) and head dimension $D$, HuggingFace `rotate_half` (`NeoX`) rotary position embeddings partition each head into $D/2$ 2D rotation planes $\mathcal{P}_j = \{j, j + D/2\}$ acted upon by $R_{m,\theta_j} \in SO(2)$.*

1. **Full-`RoPE` GQA Models (`Llama`, `Mistral`, `Qwen2`):** *Let $g_{h,j} = \sqrt{\frac{1}{2}(\sigma_{h,j}^2 + \sigma_{h, j+D/2}^2)}$ be the post-sink ($t \ge 2$) calibration RMS of Key head $h \in \{1,\dots,H_{kv}\}$ on plane $\mathcal{P}_j$, forming $G_{K,h} = \operatorname{diag}(g_h, g_h) \in \mathbb{R}^{D \times D}$. Because scalar multiples of the $2 \times 2$ identity commute with every $R_{m,\theta_j} \in SO(2)$, folding $W_{K,h} \leftarrow G_{K,h}^{-1} W_{K,h}$ and $W_{Q, h r + m} \leftarrow G_{K,h} W_{Q, h r + m}$ ($m = 0,\dots,r-1$) offline satisfies:*
$$\left(R_{t_q,\theta} \widetilde{Q}_{t_q}\right)^\top \left(R_{t_k,\theta} \widetilde{K}_{t_k}\right) = \left(R_{t_q,\theta} Q_{t_q}\right)^\top \left(R_{t_k,\theta} K_{t_k}\right) \qquad \forall\, t_q, t_k$$
*identically at **`0` runtime FLOPs** and **`0` extra parameters**, while equalizing non-sink Key planes so per-token `INT4` KV quantization simultaneously isolates the $t = 0$ BOS Attention Sink into its own token scale and resolves all rotary channels uniformly.*

2. **Partial-`M-RoPE` + Pre-Rotary `QK-Norm` Hybrid Models (`Qwen3.5` / `Qwen4` `qwen4exp`):** *Where per-head `RMSNorm` scale vectors $w_q, w_k \in \mathbb{R}^{D}$ (`D = 256`) are applied immediately before rotating only the leading $R < D$ coordinates (`R = 64`), enforcing 4-tuple isotropy $g_{2j} = g_{2j+1} = g_{2j+R/2} = g_{2j+1+R/2}$ on $[0, R)$ commutes simultaneously with both `NeoX` $(k, k+R/2)$ and adjacent $(2k, 2k+1)$ `SO(2)` conventions, while exact coordinate-wise gauges $g_d$ ($d \in [R, D)$, covering `75%` of `head_dim`) flatten $w_k[d] \leftarrow w_k[d]/g_d$, $w_q[d] \leftarrow w_q[d] g_d$ in `FP32` with `< 10^{-6}` dot-product drift.*

---

## 4. Pairwise-Coprime Primorial Ring `SSM` Hybridization

### Theorem 3 (Multiplicative `CRT` Horizon in Additive `O(1)` Ring Memory)
*Replacing a causal attention sublayer with a bank of $K$ damped delay-ring resonators of periods $\mathcal{P} = (p_1, \dots, p_K)$:*
$$y_k[t] = \gamma_k y_k[t - p_k] + u_{\text{sel}}[t - p_k], \qquad \gamma_k \in (0, 1)$$
*yields a fundamental impulse-echo period equal to $\operatorname{LCM}(p_1, \dots, p_K)$ while requiring only $O\!\left(\sum_{k=1}^K p_k\right)$ ring state slots (`0` KV-cache growth with sequence length $T$). Choosing the pairwise-coprime set $\mathcal{P}_{\text{prim}} = (1, 2, 3, 5, 7, 11, 13, 17, 19, 23)$ achieves alias-free `CRT` horizon $\prod p_k = 223{,}092{,}870$ tokens and spans both odd (`1, 3, 5, 7, ...`) and even token lags, strictly dominating matched-memory all-even harmonic banks $\mathcal{P}_{\text{even}} = (2, 4, \dots, 20)$ ($\operatorname{LCM} = 5{,}040$, blind to all odd token offsets).*

---

## 5. Empirical Evaluation (`331M` to `35B` Parameters)

All experiments enforce strict signed `INT4` code verification ($q \in [-7, +7]$) and require **`0` full-model backpropagation steps**.

### 5.1 Zero-Shot `W4A4` Compression Across Four Pretrained HuggingFace Architectures

| Pretrained Model (`0` Gradient Steps) | Max Act Outlier | `FP16` Size & `PPL` (`↓`) | `Naive W4A4` `PPL` (`↓`) | `SmoothQuant W4A4` `PPL` (`↓`) | **`Primorial MX-W4A4` (`32 BOPs`) Size & `PPL` (`↓`)** | `Top-1` / Logit Cosine (`↑`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`Qwen/QwQ-32B`** (`32.76B`, `64L`, Official `WikiText-2`) | `42,709.1×` | `61.03 GB` / **`16.243`** | `291,746.65` | `2,822.73` | **`19.26 GB` (`3.17×`)** / **`16.950`** (`+0.707`, **`166.5× < SQ`**) | **`75.1%`** (`152k` vocab) / **`0.91631`** |
| **`TinyLlama-1.1B-Chat-v1.0`** (`1.10B`, `22L`) | `4,140.3×` | `2,098.2 MB` / **`6.459`** | `185,512.22` | `313.34` | **`770.7 MB` (`2.72×` / `3.56×` blk)** / **`6.544`** (`+0.085`) | **`90.7%`** / **`0.98788`** |
| **`gpt2-large`** (`774M`, `36L`, `Conv1D` + `GELU`) | `30.0×` | `1,476.3 MB` / **`15.183`** | `29,256.41` | `2,401.78` | **`506.6 MB` (`2.91×`)** / **`15.428`** (`+0.245`, **`155.7× < SQ`**) | **`89.5%`** / **`0.99849`** |
| **`facebook/opt-350m`** (`331M`, `24L`, `LayerNorm` + `ReLU`) | `20.7×` | `631.7 MB` / **`31.012`** | `14,741.39` | `4,294.75` | **`216.7 MB` (`2.92×`)** / **`34.961`** (**`122.8× < SQ`**) | **`84.6%`** / **`0.97750`** |

### 5.2 Offline `RoPE` `Q/K` Gauge Invariance & Multi-Needle `INT4` `DynamicCache` Retrieval

- **Pre-Quantization Exactness (`0` FLOPs):** Offline `Q/K` gauge folding yields `FP32` logit cosine **`1.00000000`** on `Qwen/QwQ-32B`, **`1.00000012`** (`max |diff| = 5.53 × 10⁻⁵`) on `TinyLlama-1.1B`, and **`1.00000024`** on `gpt2-large` and `facebook/opt-350m`.
- **Multi-Needle Passcode Recall (`3.78×–3.79×` Physical KV Shrink):** Under `40×` Key channel skew and `t = 0` BOS sinks, both `Per-Tensor INT4 KV` and `Unfolded Per-Token INT4 KV` score **`0.0%`** on `TinyLlama-1.1B` and `OPT-350M`. **`Primorial` Gauge-Folded `INT4` `DynamicCache`** restores **`96.7%`** on `TinyLlama-1.1B`, **`91.7%`** on `gpt2-large`, and **`50.0%` (`100%` of `FP16` parity)** on `OPT-350M`.

### 5.3 Stage 3 `50%` `KV → O(1) Primorial Ring SSM` Hybridization on Official `WikiText-2`

Distilling `11/22` (`50%`) interior attention layers of `TinyLlama-1.1B` (`75` layer-wise steps, `0` full-model BPTT) on `wikitext-2-raw-v1` shrinks weights **`2.88×` (`727.4 MB`)** and `128k`-context KV memory **`7.52×`**, outperforming both the Dropped-11-Layers Null (`PPL = 103.882`) and Matched Even-Harmonic `(2, 4, ..., 20)` Ring SSM (`PPL = 58.894`) at **`PPL = 55.206` (`FP16`) / `56.719` (`MX-W4A4`)** while preserving **`50.0%` Multi-Needle `INT4` KV recall**.

### 5.4 Native `GGUF v3` `QK-Norm` `M-RoPE` Discovery on `Qwen4-35B-A3B` (`1M` Context)

Direct binary inspection of `Qwen4-35B-A3B` (`qwen4exp`, `41` hybrid DeltaNet-SSM / GQA-Attention / `256`-expert MoE blocks, `1,048,576`-token context) uncovers severe **`106.2×`–`538.0×` channel skew** directly inside `FP32` `blk.{3..40}.attn_k_norm.weight` (`blk.35`: `min = 0.0039`, `max = 2.1016`). Applying Theorem 2(2) (`compute_mrope_commuting_qk_norm_gauge`) + selective `Q8_0 → Q4_K` super-block repacking inside `surfaceos.llm.gguf_optimizer` preserves `FP32` `Q^T K` products to `< 10⁻⁶` while substantially lowering `Q4_0` KV-cache quantization distortion and shrinking Shard 1 disk/RAM footprint for native `llama.cpp` / LM Studio execution.

---

## 6. Reproducibility

The complete `Apache-2.0` library (`surfaceos` `v1.1.0`), `primorial-llm` CLI, and standalone optimization scripts are publicly available at [`https://github.com/primorial-systems/surfaceos`](https://github.com/primorial-systems/surfaceos), and our reference `.safetensors` checkpoint is hosted at [`https://huggingface.co/lonestar108/TinyLlama-1.1B-Chat-Primorial-MX-W4A4`](https://huggingface.co/lonestar108/TinyLlama-1.1B-Chat-Primorial-MX-W4A4).

---

## References

1. Xiao, G., Lin, J., Seznec, M., Wu, H., Demouth, J., & Han, S. (2023). *SmoothQuant: Accurate and Efficient Post-Training Quantization for Large Language Models.* ICML 2023.
2. Frantar, E., Ashkboos, S., Hoefler, T., & Alistarh, D. (2023). *GPTQ: Accurate Post-Training Quantization for Generative Pre-trained Transformers.* ICLR 2023.
3. Lin, J., Tang, J., Tang, H., Yang, S., Chen, W.-M., Wang, W.-C., Xiao, G., Dang, X., Gan, C., & Han, S. (2024). *AWQ: Activation-aware Weight Quantization for On-Device LLM Compression and Acceleration.* MLSys 2024.
4. Ashkboos, S., Mohtashami, A., Croci, M. L., Li, B., Cameron, P., Jaggi, M., Alistarh, D., Hoefler, T., & Hensman, J. (2024). *QuaRot: Outlier-Free 4-Bit Inference in Rotated LLMs.* NeurIPS 2024.
5. Liu, Z., Zhao, C., Fedorov, I., Soran, B., Choudhary, D., Krishnamoorthi, R., Chandra, V., Tian, Y., & Blankevoort, T. (2024). *SpinQuant: LLM Quantization with Learned Rotations.* arXiv:2405.16406.
6. Xiao, G., Tian, Y., Chen, B., Han, S., & Lewis, M. (2024). *Efficient Streaming Language Models with Attention Sinks (StreamingLLM).* ICLR 2024.
7. Lieber, O., Lenz, B., Bata, H., Cohen, G., Osin, J., Dalmedigos, I., Safahi, E., Meirom, S., Belinkov, Y., Shalev-Shwartz, S., et al. (2024). *Jamba: A Hybrid Transformer-Mamba Language Model.* arXiv:2403.19887.
8. OCP Microscaling Formats (MX) Specification v1.0 (2023). Open Compute Project.
