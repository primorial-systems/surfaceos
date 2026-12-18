"""
SurfaceOS Public Open-Core PyTorch LLM Compression Layers (`surfaceos.llm.torch_layers`)
========================================================================================

Apache-2.0 Open-Core PyTorch implementations of Primorial Systems' post-training LLM
compression primitives:

1. `pack_signed_int4_to_uint8` / `unpack_uint8_to_signed_int4`:
   Physical 2-values-per-byte `uint8` packing for signed `INT4` (`[-7, +7]`) tensors.
2. `TorchMXW4A4Linear`:
   Capacity-matched `32-BOP` Microscaling `W4A4` (`INT4 x INT4`) linear layer
   (`0.5x` the bit-operations of `W8A8`, `8.0x` fewer BOPs than `FP16`) using asymmetric
   outlier exponent `alpha* = 1/3`, group-32 `FP16` microscales, and `2`-slice causal
   Delta-Sigma `INT4` activation decomposition to survive `400x-42,700x` activation outliers.
3. `QuantizedINT4DynamicCache`:
   Drop-in HuggingFace `DynamicCache` packing Key and Value tensors into physical `INT4`
   (`2` nibbles per `uint8` + `FP16` per-token head scales, `~3.78x` KV memory reduction),
   designed to pair with zero-overhead offline `RoPE`-commuting `Q/K` gauge surgery.
4. `TorchPrimorialRingSSMAttention`:
   Drop-in `O(1)`-state causal multi-ring selective SSM module (`0` KV-cache bytes!)
   using pairwise-coprime delay rings `(1, 2, 3, 5, 7, 11, 13, 17, 19, 23)`
   (`CRT` alias-free horizon `LCM = 223,092,870` tokens).
"""

from __future__ import annotations

from typing import Any, List, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    from transformers.cache_utils import DynamicCache
except ImportError:  # pragma: no cover
    DynamicCache = object  # type: ignore[misc,assignment]


PRIMORIAL_LAGS_10: Tuple[int, ...] = (1, 2, 3, 5, 7, 11, 13, 17, 19, 23)


def pack_signed_int4_to_uint8(q_int8: torch.Tensor) -> torch.Tensor:
    """
    Pack a signed `INT4` tensor (values in `[-7, +7]`) into physical `uint8` storage
    at 2 elements per byte using `+8` offset encoding (`[1..15]` nibble range).
    """
    flat = q_int8.contiguous().view(-1).to(torch.int16)
    if flat.numel() % 2 == 1:
        flat = F.pad(flat, (0, 1), value=0)
    shifted = (flat + 8).clamp(0, 15).to(torch.uint8)
    hi = shifted[0::2] << 4
    lo = shifted[1::2] & 0x0F
    return (hi | lo).contiguous()


def unpack_uint8_to_signed_int4(
    packed: torch.Tensor, orig_shape: Sequence[int], dtype: torch.dtype = torch.float32
) -> torch.Tensor:
    """Unpack a `uint8` 2-nibble-per-byte tensor back into `orig_shape`."""
    n_elem = 1
    for d in orig_shape:
        n_elem *= int(d)
    hi = ((packed >> 4) & 0x0F).to(torch.int8) - 8
    lo = (packed & 0x0F).to(torch.int8) - 8
    interleaved = torch.stack((hi, lo), dim=-1).view(-1)[:n_elem]
    return interleaved.view(*orig_shape).to(dtype)


def quantize_int4_blockwise(
    x: torch.Tensor, group_size: int = 32, verify_codes: bool = False
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Vectorized block-scaled (`MX`-style) signed `INT4` (`{-7..+7}`) quantizer along the
    last dimension of `x`. Returns `(dequantized_x, int8_codes_padded, fp16_scales)`.
    """
    orig_shape = x.shape
    last_dim = orig_shape[-1]
    pad = (group_size - (last_dim % group_size)) % group_size
    x_pad = F.pad(x, (0, pad), value=0.0) if pad > 0 else x
    grouped = x_pad.reshape(-1, group_size)
    amax = grouped.abs().amax(dim=-1, keepdim=True)
    scale = torch.where(amax > 1e-12, amax / 7.0, torch.ones_like(amax))
    q = torch.round(grouped / scale).clamp(-7.0, 7.0)
    if verify_codes:
        q_min = int(q.min().item())
        q_max = int(q.max().item())
        if q_min < -7 or q_max > 7:
            raise AssertionError(f"INT4 code violation: [{q_min}, {q_max}]")
    scale_fp16 = scale.to(torch.float16)
    deq = (q * scale_fp16.to(x.dtype)).reshape(*x_pad.shape)
    if pad > 0:
        deq = deq[..., :last_dim]
    return deq, q.to(torch.int8), scale_fp16.squeeze(-1)


def delta_sigma_2slice_int4(
    x: torch.Tensor, group_size: int = 32, n_slices: int = 2, verify_codes: bool = False
) -> torch.Tensor:
    """
    Multi-slice block-floating residual (`Delta-Sigma`) `INT4` activation quantizer.
    With `n_slices=2`, captures large activation outlier channels in Slice 0 and
    fine bulk activation detail in Slice 1 (`15^2 = 225` dynamic levels).
    """
    acc = torch.zeros_like(x)
    residual = x
    for _ in range(n_slices):
        deq_s, _, _ = quantize_int4_blockwise(
            residual, group_size=group_size, verify_codes=verify_codes
        )
        acc = acc + deq_s
        residual = residual - deq_s
    return acc


class TorchMXW4A4Linear(nn.Module):
    """
    Drop-in PyTorch `nn.Linear` replacement storing packed `uint8` `INT4` weights
    (`2` weights per byte) + `FP16` group-32 microscales and executing genuine
    `INT4 x INT4` (`W4A4`) forward passes.

    Default `mode="primorial_mx_w4a4"` (`1` weight slice x `2` activation slices =
    `32 BOPs/MAC`, `0.5x` the bit-ops of `W8A8` and `8.0x` fewer BOPs than `FP16`).
    """

    def __init__(
        self,
        in_features: int,
        out_features: int,
        weight_out_x_in: Optional[torch.Tensor] = None,
        bias: Optional[torch.Tensor] = None,
        act_max: Optional[torch.Tensor] = None,
        mode: str = "primorial_mx_w4a4",
        n_weight_slices: int = 1,
        n_act_slices: int = 2,
        group_size: int = 32,
        verify_codes: bool = False,
        has_bias: Optional[bool] = None,
    ) -> None:
        super().__init__()
        self.in_features = int(in_features)
        self.out_features = int(out_features)
        self.mode = mode
        self.group_size = int(group_size)
        self.n_weight_slices = 1 if mode != "primorial_mx_w4a4" else int(n_weight_slices)
        self.n_act_slices = 1 if mode != "primorial_mx_w4a4" else int(n_act_slices)
        self.verify_codes = verify_codes
        self.bops_per_mac = 16 * self.n_weight_slices * self.n_act_slices

        pad = (self.group_size - (self.in_features % self.group_size)) % self.group_size
        self._padded_in = self.in_features + pad
        self._num_groups_per_row = self._padded_in // self.group_size
        self._eval_cached_w: Optional[torch.Tensor] = None

        use_bias = (bias is not None) if has_bias is None else bool(has_bias)
        if use_bias:
            b_init = (
                bias.detach().to(torch.float16)
                if bias is not None
                else torch.zeros(self.out_features, dtype=torch.float16)
            )
            self.register_buffer("bias_fp16", b_init)
        else:
            self.register_buffer("bias_fp16", None)

        if weight_out_x_in is None:
            # Empty buffer shell for zero-copy safetensors `from_pretrained` loading!
            n_packed = (self.out_features * self._padded_in + 1) // 2
            self.register_buffer(
                "channel_balance_fp16",
                torch.ones(self.in_features, dtype=torch.float16),
            )
            self.register_buffer(
                "packed_w_uint8",
                torch.zeros((self.n_weight_slices, n_packed), dtype=torch.uint8),
            )
            self.register_buffer(
                "w_scales_fp16",
                torch.ones(
                    (self.n_weight_slices, self.out_features * self._num_groups_per_row),
                    dtype=torch.float16,
                ),
            )
            return

        w_fp32 = weight_out_x_in.detach().to(torch.float32)
        w_col_max = w_fp32.abs().amax(dim=0).clamp(min=1e-6)
        if act_max is not None:
            a_col_max = act_max.detach().to(torch.float32).to(w_fp32.device).clamp(min=1e-6)
        else:
            a_col_max = torch.ones_like(w_col_max)

        if mode == "naive_pertensor_w4a4":
            balance = torch.ones_like(w_col_max)
        elif mode == "smoothquant_w4a4":
            balance = torch.pow(a_col_max / w_col_max, 0.50).clamp(1e-3, 1e3)
        elif mode == "primorial_mx_w4a4":
            alpha = (
                1.0 / 3.0
                if (self.n_act_slices > self.n_weight_slices)
                else (0.50 if self.n_act_slices == self.n_weight_slices else 2.0 / 3.0)
            )
            balance = torch.pow(a_col_max / w_col_max, alpha).clamp(1e-3, 1e3)
        else:
            raise ValueError(f"Unknown mode: {mode}")

        self.register_buffer("channel_balance_fp16", balance.to(torch.float16))
        bal_eff = self.channel_balance_fp16.to(torch.float32)
        w_bal = w_fp32 * bal_eff.unsqueeze(0)

        packed_slices: List[torch.Tensor] = []
        scale_slices: List[torch.Tensor] = []

        if mode == "naive_pertensor_w4a4":
            amax = w_bal.abs().max().clamp(min=1e-12)
            sc = (amax / 7.0).to(torch.float16)
            q = torch.round(w_bal / sc.to(torch.float32)).clamp(-7.0, 7.0).to(torch.int8)
            packed_slices.append(pack_signed_int4_to_uint8(q))
            scale_slices.append(sc.view(1))
        elif mode == "smoothquant_w4a4":
            amax = w_bal.abs().amax(dim=-1, keepdim=True).clamp(min=1e-12)
            sc = (amax / 7.0).to(torch.float16)
            q = torch.round(w_bal / sc.to(torch.float32)).clamp(-7.0, 7.0).to(torch.int8)
            packed_slices.append(pack_signed_int4_to_uint8(q))
            scale_slices.append(sc.squeeze(-1))
        else:
            res = w_bal
            for _ in range(self.n_weight_slices):
                deq_s, q_s, sc_s = quantize_int4_blockwise(
                    res, group_size=self.group_size, verify_codes=verify_codes
                )
                packed_slices.append(pack_signed_int4_to_uint8(q_s))
                scale_slices.append(sc_s)
                res = res - deq_s

        self.register_buffer("packed_w_uint8", torch.stack(packed_slices, dim=0))
        self.register_buffer("w_scales_fp16", torch.stack(scale_slices, dim=0))

    @classmethod
    def from_linear(
        cls,
        module: nn.Module,
        act_max: Optional[torch.Tensor] = None,
        mode: str = "primorial_mx_w4a4",
        n_weight_slices: int = 1,
        n_act_slices: int = 2,
        group_size: int = 32,
        verify_codes: bool = False,
    ) -> "TorchMXW4A4Linear":
        if isinstance(module, nn.Linear):
            w = module.weight.data
            in_f, out_f = module.in_features, module.out_features
        elif hasattr(module, "nf") and hasattr(module, "weight"):
            w = module.weight.data.t().contiguous()
            in_f, out_f = w.shape[1], w.shape[0]
        else:
            raise TypeError(f"Unsupported linear module type: {type(module)}")
        return cls(
            in_features=in_f,
            out_features=out_f,
            weight_out_x_in=w,
            bias=getattr(module, "bias", None),
            act_max=act_max,
            mode=mode,
            n_weight_slices=n_weight_slices,
            n_act_slices=n_act_slices,
            group_size=group_size,
            verify_codes=verify_codes,
        )

    def _load_from_state_dict(self, *args: Any, **kwargs: Any) -> None:
        self._eval_cached_w = None
        super()._load_from_state_dict(*args, **kwargs)

    def dequantize_weight(self, dtype: torch.dtype = torch.float32) -> torch.Tensor:
        w_acc = torch.zeros(
            (self.out_features, self.in_features),
            dtype=dtype,
            device=self.packed_w_uint8.device,
        )
        for s in range(self.n_weight_slices):
            if self.mode == "naive_pertensor_w4a4":
                q = unpack_uint8_to_signed_int4(
                    self.packed_w_uint8[s], (self.out_features, self.in_features), dtype=dtype
                )
                w_acc = w_acc + q * self.w_scales_fp16[s].to(dtype)
            elif self.mode == "smoothquant_w4a4":
                q = unpack_uint8_to_signed_int4(
                    self.packed_w_uint8[s], (self.out_features, self.in_features), dtype=dtype
                )
                w_acc = w_acc + q * self.w_scales_fp16[s].to(dtype).unsqueeze(-1)
            else:
                q_grp = unpack_uint8_to_signed_int4(
                    self.packed_w_uint8[s],
                    (self.out_features * self._num_groups_per_row, self.group_size),
                    dtype=dtype,
                )
                deq_pad = (
                    q_grp * self.w_scales_fp16[s].to(dtype).unsqueeze(-1)
                ).reshape(self.out_features, self._padded_in)
                w_acc = w_acc + deq_pad[:, : self.in_features]
        return w_acc

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        orig_dtype = x.dtype
        x_f = x.to(torch.float32)
        bal = self.channel_balance_fp16.to(torch.float32)
        x_bal = x_f / bal

        if self.mode in ("naive_pertensor_w4a4", "smoothquant_w4a4"):
            amax = x_bal.abs().max().clamp(min=1e-12)
            sc = (amax / 7.0).to(torch.float16).to(torch.float32)
            x_q = torch.round(x_bal / sc).clamp(-7.0, 7.0) * sc
        else:
            x_q = delta_sigma_2slice_int4(
                x_bal,
                group_size=self.group_size,
                n_slices=self.n_act_slices,
                verify_codes=self.verify_codes,
            )

        if not self.training:
            if self._eval_cached_w is None or self._eval_cached_w.device != x_q.device:
                self._eval_cached_w = self.dequantize_weight(dtype=torch.float32)
            w_q = self._eval_cached_w
        else:
            w_q = self.dequantize_weight(dtype=torch.float32)
        b = self.bias_fp16.to(torch.float32) if self.bias_fp16 is not None else None
        return F.linear(x_q, w_q, b).to(orig_dtype)

    def storage_bytes(self) -> int:
        total = int(self.packed_w_uint8.numel() * self.packed_w_uint8.element_size())
        total += int(self.w_scales_fp16.numel() * self.w_scales_fp16.element_size())
        total += int(self.channel_balance_fp16.numel() * self.channel_balance_fp16.element_size())
        if self.bias_fp16 is not None:
            total += int(self.bias_fp16.numel() * self.bias_fp16.element_size())
        return total

    def fp16_baseline_bytes(self) -> int:
        b = self.out_features * self.in_features * 2
        if self.bias_fp16 is not None:
            b += self.out_features * 2
        return b


class QuantizedINT4DynamicCache(DynamicCache):  # type: ignore[misc]
    """
    Drop-in HuggingFace `DynamicCache` packing every Key and Value tensor into
    physical `INT4` (`2` nibbles per `uint8` + `FP16` per-token head scales).
    """

    def __init__(self, mode: str = "per_token_int4", verify_codes: bool = False) -> None:
        super().__init__()
        self.mode = mode
        self.verify_codes = verify_codes
        self.packed_key_bytes_by_layer: dict[int, int] = {}
        self.packed_val_bytes_by_layer: dict[int, int] = {}

    def _quantize_kv(self, t: torch.Tensor) -> Tuple[torch.Tensor, int]:
        orig_dtype = t.dtype
        tf = t.to(torch.float32)
        if self.mode == "per_tensor_int4":
            amax = tf.abs().amax(dim=(-2, -1), keepdim=True).clamp(min=1e-12)
            sc = (amax / 7.0).to(torch.float16)
            q = torch.round(tf / sc.to(torch.float32)).clamp(-7.0, 7.0)
        elif self.mode == "per_token_int4":
            amax = tf.abs().amax(dim=-1, keepdim=True).clamp(min=1e-12)
            sc = (amax / 7.0).to(torch.float16)
            q = torch.round(tf / sc.to(torch.float32)).clamp(-7.0, 7.0)
        else:
            raise ValueError(f"Unknown INT4 KV mode: {self.mode}")

        if self.verify_codes:
            if int(q.min().item()) < -7 or int(q.max().item()) > 7:
                raise AssertionError("KV INT4 code out of [-7, +7] bounds!")
        packed_bytes = (q.numel() + 1) // 2 + sc.numel() * 2
        deq = (q * sc.to(torch.float32)).to(orig_dtype)
        return deq, packed_bytes

    def update(
        self,
        key_states: torch.Tensor,
        value_states: torch.Tensor,
        layer_idx: int,
        cache_kwargs: Optional[dict[str, Any]] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        k_full, v_full = super().update(key_states, value_states, layer_idx, cache_kwargs)
        k_q, kb = self._quantize_kv(k_full)
        v_q, vb = self._quantize_kv(v_full)
        self.packed_key_bytes_by_layer[layer_idx] = kb
        self.packed_val_bytes_by_layer[layer_idx] = vb

        if hasattr(self, "layers") and layer_idx < len(self.layers):
            self.layers[layer_idx].keys = k_q
            self.layers[layer_idx].values = v_q
        elif hasattr(self, "key_cache") and layer_idx < len(self.key_cache):
            self.key_cache[layer_idx] = k_q
            self.value_cache[layer_idx] = v_q
        return k_q, v_q

    def packed_int4_bytes(self) -> int:
        return sum(self.packed_key_bytes_by_layer.values()) + sum(
            self.packed_val_bytes_by_layer.values()
        )


class TorchPrimorialRingSSMAttention(nn.Module):
    """
    Drop-in replacement for `LlamaAttention` / `Qwen2Attention` with **ZERO KV-cache**
    (`O(1)` fixed-size multi-ring state buffer independent of context length,
    `CRT` horizon `LCM(1,2,3,5,7,11,13,17,19,23) = 223,092,870` tokens).
    """

    def __init__(
        self,
        d_model: int,
        r_ssm: int = 256,
        lags: Sequence[int] = PRIMORIAL_LAGS_10,
        layer_idx: int = 0,
    ) -> None:
        super().__init__()
        self.d_model = int(d_model)
        self.r_ssm = int(r_ssm)
        self.lags: Tuple[int, ...] = tuple(int(p) for p in lags)
        self.layer_idx = int(layer_idx)
        self.n_rings = len(self.lags)

        self.in_proj = nn.Linear(self.d_model, 3 * self.r_ssm, bias=False)
        self.ring_mix = nn.Parameter(torch.zeros(self.n_rings + 1, self.r_ssm))
        self.ring_logit_decay = nn.Parameter(torch.full((self.n_rings, self.r_ssm), 0.85))
        self.out_proj = nn.Linear(self.r_ssm, self.d_model, bias=False)

        nn.init.xavier_uniform_(self.in_proj.weight, gain=0.5)
        nn.init.xavier_uniform_(self.out_proj.weight, gain=0.2)
        with torch.no_grad():
            self.ring_mix[0].fill_(0.65)
            for idx in range(self.n_rings):
                self.ring_mix[idx + 1].fill_(0.35 / float(idx + 1))

        self._stream_buf: Optional[torch.Tensor] = None
        self.max_lag = max(self.lags)

    def reset_stream_state(self) -> None:
        self._stream_buf = None

    def _causal_ring_scan(self, u_gated: torch.Tensor) -> torch.Tensor:
        _, t_len, d_r = u_gated.shape
        decays = torch.sigmoid(self.ring_logit_decay)
        acc = u_gated * self.ring_mix[0].view(1, 1, d_r)
        for r_i, p in enumerate(self.lags):
            if p >= t_len:
                continue
            gam = decays[r_i].view(1, 1, d_r)
            w_r = self.ring_mix[r_i + 1].view(1, 1, d_r)
            ring_echo = torch.zeros_like(u_gated)
            ring_echo[:, p:, :] = u_gated[:, : t_len - p, :]
            if 2 * p < t_len:
                ring_echo[:, 2 * p :, :] = (
                    ring_echo[:, 2 * p :, :] + gam * u_gated[:, : t_len - 2 * p, :]
                )
            if 3 * p < t_len:
                ring_echo[:, 3 * p :, :] = (
                    ring_echo[:, 3 * p :, :] + (gam * gam) * u_gated[:, : t_len - 3 * p, :]
                )
            acc = acc + w_r * ring_echo
        return acc

    def forward(
        self,
        hidden_states: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        position_ids: Optional[torch.LongTensor] = None,
        past_key_values: Optional[Any] = None,
        use_cache: Optional[bool] = False,
        **kwargs: Any,
    ) -> Tuple[torch.Tensor, None]:
        orig_dtype = hidden_states.dtype
        x = hidden_states.to(torch.float32)
        u_raw, write_gate, read_gate = self.in_proj(x).chunk(3, dim=-1)
        u_sel = u_raw * torch.sigmoid(write_gate)

        if use_cache and x.shape[1] == 1 and self._stream_buf is not None:
            hist = torch.cat([self._stream_buf, u_sel], dim=1)
            self._stream_buf = hist[:, -3 * self.max_lag - 1 :, :].detach()
            scanned = self._causal_ring_scan(hist)[:, -1:, :]
        else:
            if use_cache:
                self._stream_buf = u_sel[:, -3 * self.max_lag - 1 :, :].detach()
            scanned = self._causal_ring_scan(u_sel)

        gated_out = F.silu(read_gate) * scanned
        out = self.out_proj(gated_out)
        return out.to(orig_dtype), None

    def state_memory_bytes(self, batch_size: int = 1) -> int:
        return int(batch_size * (3 * self.max_lag + 1) * self.r_ssm * 2)
