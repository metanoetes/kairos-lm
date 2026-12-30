"""Kairos v0.5: Scaling-Ready `16:4` GQA Architecture (`350M` & `1.2B`, `T=4,096`, `Muon-Kairos`) + `Kairos-Serve` `T=1` Decode.

Incorporates all Phase-0 Truth-Serum laws & dual-audit scaling guards:
  1. Subspace-Pure Unfused `Muon` Projections (`w_q`, `w_k`, `w_v`, `o_proj`, `w_gate_up`, `w_down` all `% 16 == 0`,
     strictly separated from AdamW `u_chron_proj`, `clock`, `chron_clock`, `q_v_shift`, `k_v_shift`, `consult_gate`).
  2. `16:4` GQA Shared-K Vault (`hk=0`, `L2..L_{N-1}`, `0` extra KV bytes):
       - `Q_0, Q_1`: Pure-NoPE (`lam = 0`, `q_tail = 0`, full `SSMax`).
       - `Q_2, Q_3`: Dual-Rate B1 Torque-EMA Chronicle (`1` shared `d_g=16` clock `C_0`), supporting BOTH
         `chron_decay="linear"` (default 1A) AND `chron_decay="cft_powerlaw"` (`log(1 + C_0/32)`, Paper 1/3 challenger 1B).
       - Truth-Serum lesson locked in: static `tau` (`s_chron = 0`) default prevents Chronicle Free-Riding;
         detached Discourse `clock` + `lam` VF slashes non-vault distant mass `3x+`.
  3. Toggleable Zero-KV-Byte Overwrite Arbitration (`arb_mode`):
       - `"none"`          : Qiu et al. (2025) query-conditioned output consult gate.
       - `"delta_consult"` : Post-Attention Vault-Chronicle Contradiction Gate (`12` scalars/Vault layer = `264` total at 24L).
       - `"gqa_tdiff"`     : Shared-KV Temporal `DIFF-V2` (`y_3 <- rho_3 * y_3 - gamma(x) * y_1`).
  4. Hardened `T=4,096` Discourse Floor (`disc_eps_min = 0.20, disc_lam_min = 0.006`) for lossless `W=2048`/`4096` ring eviction.
  5. `Kairos-Serve` Exact `T=1` Streaming & Zero-Mask `CUDAGraph` Decode:
       - Exact 3-token causal shift-conv ring buffers for BOTH `q_v_shift` AND `k_v_shift`.
       - Zero-mask `W=2048` permutation-invariant ring buffer for Non-Vault KV (`hk=1..3`, and `hk=0..3` on `L0-L1`).
       - Hybrid `124 FP8 E4M3 + 4 BF16` Vault KV quantization helper (`~14.7 GB` at `1.2B, B=32, 64k` = `7x` vs `16:4` GQA `bf16`!).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from .clock_ops import (
    DeepFlooredRoleSplitClock,
    HeadRMSNorm,
    RMSNorm,
    SwiGLU,
    TorqueEMAChronicleClock,
    VaultShiftConv4,
    _inv_sigmoid,
    _inv_softplus,
    apply_standard_rope_yarn,
    chunked_ema_prev_scan,
)
from .model import _chunked_exact_sdpa_audit, _sdpa_block_local, _sdpa_true_swa
from .triton_dekker_gqa import (
    _S_BF16_MAP,
    kairos_gqa_decode_attn,
    kairos_gqa_decode_attn_fp8_hybrid,
    kairos_gqa_dekker_pack,
)


def _shift_conv4_step(
    conv: VaultShiftConv4,
    x_t: torch.Tensor,
    hist: torch.Tensor,
) -> torch.Tensor:
    """Exact `T=1` step of `VaultShiftConv4` (`x_t`: `(B, C)`, `hist`: `(B, 3, C)` mutated in-place, `CUDAGraph`-safe)."""
    w = conv.weight.to(x_t.dtype)  # (4, C)
    b = conv.bias.to(x_t.dtype)
    h_prev = hist[:, 0] * w[1] + hist[:, 1] * w[2] + hist[:, 2] * w[3]
    h = x_t * w[0] + h_prev + b
    out = x_t + F.silu(h)
    if conv.use_complex_bind and conv.alpha_bind is not None:
        B, C = x_t.shape
        if conv.split_half_bind:
            a, bb = x_t.view(B, -1, 2, 2).unbind(dim=2)
            c, dd = h_prev.view(B, -1, 2, 2).unbind(dim=2)
            re = a * c - bb * dd
            im = a * dd + bb * c
            inv_r = torch.rsqrt(re.float().square() + im.float().square() + 1e-6).to(x_t.dtype)
            conj = torch.cat([re * inv_r, im * inv_r], dim=-1).reshape(B, C)
            out = out + conv.alpha_bind.to(x_t.dtype) * conj
        else:
            xf, hf = x_t.float(), h_prev.float()
            a, bb = xf[..., 0::2], xf[..., 1::2]
            c, dd = hf[..., 0::2], hf[..., 1::2]
            re = a * c - bb * dd
            im = a * dd + bb * c
            inv_r = torch.rsqrt(re * re + im * im + 1e-6)
            conj = torch.stack([re * inv_r, im * inv_r], dim=-1).flatten(-2)
            out = out + (conv.alpha_bind.float() * conj).to(x_t.dtype)
    # In-place shift register update (`hist[:, 0] = x_t`, `hist[:, 1] = old hist[:, 0]`, `hist[:, 2] = old hist[:, 1]`)
    h0 = hist[:, 0].clone()
    h1 = hist[:, 1].clone()
    hist[:, 2].copy_(h1)
    hist[:, 1].copy_(h0)
    hist[:, 0].copy_(x_t)
    return out


def quantize_hybrid_fp8_bf16_k(
    k_vault: torch.Tensor, pad_to_head: bool = False
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Quantize Vault `K` (`(B, H, T, d_head)`) to hybrid `d_c FP8 E4M3FN + 4 BF16` Dekker tail (`0` clock loss!).

    When `pad_to_head=True`, pads the FP8 content row with 4 zero bytes to `d_head` (`128B` aligned Hopper loads!).
    """
    d_c = k_vault.shape[-1] - 4
    k_c = k_vault[..., :d_c]
    k_tail = k_vault[..., d_c:].to(torch.bfloat16)
    scale = (k_c.float().abs().amax(dim=-1, keepdim=True) / 448.0).clamp(min=1e-8).to(torch.bfloat16)
    k_fp8 = (k_c.float() / scale.float()).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
    if pad_to_head:
        pad = torch.zeros(k_fp8.shape[:-1] + (4,), device=k_fp8.device, dtype=torch.float8_e4m3fn)
        k_fp8 = torch.cat([k_fp8, pad], dim=-1)
    return k_fp8, scale, k_tail


def dequantize_hybrid_fp8_bf16_k(
    k_fp8: torch.Tensor, scale: torch.Tensor, k_tail: torch.Tensor, out_dtype: torch.dtype = torch.bfloat16
) -> torch.Tensor:
    k_c_dim = k_fp8.shape[-1] - 4 if (k_fp8.shape[-1] % 16 == 0) else k_fp8.shape[-1]
    k_c = k_fp8[..., :k_c_dim].to(out_dtype) * scale.to(out_dtype)
    return torch.cat([k_c, k_tail.to(out_dtype)], dim=-1)


def quantize_fp8_v(v_vault: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    scale = (v_vault.float().abs().amax(dim=-1, keepdim=True) / 448.0).clamp(min=1e-8).to(torch.bfloat16)
    v_fp8 = (v_vault.float() / scale.float()).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
    return v_fp8, scale


def dequantize_fp8_v(v_fp8: torch.Tensor, scale: torch.Tensor, out_dtype: torch.dtype = torch.bfloat16) -> torch.Tensor:
    return v_fp8.to(out_dtype) * scale.to(out_dtype)


class DualRateTorqueEMAChronicle(nn.Module):
    """Single shared `d_g=16` Dead-Zoned Torque-EMA clock driving `n_chron_q = 2` Dual-Rate Chronicle Q heads.

    Supports:
      - `chron_decay="linear"`       : `clock_eff = C_t`; `Q_slow in [1e-4, 8e-4]`, `Q_fast in [1e-3, 5e-3]`, `lam_ref = 0.01`.
      - `chron_decay="cft_powerlaw"` : `clock_eff = log(1 + C_t / 32.0)` (Paper 1/3 scale-free power-law kernel
        `((32 + C_n)/(32 + C_m))^alpha_h`), `alpha_slow in [0.25, 1.5]`, `alpha_fast in [1.5, 5.0]`, `lam_ref = 1.0`.
    """

    def __init__(
        self,
        d_gate: int = 16,
        n_chron_q: int = 2,
        chron_decay: str = "linear",
        cft_c0: float = 32.0,
        gamma_min: float = 0.80,
        gamma_max: float = 0.98,
    ) -> None:
        super().__init__()
        assert chron_decay in ("linear", "cft_powerlaw")
        assert n_chron_q >= 1
        self.d_gate = d_gate
        self.n_chron_q = n_chron_q
        self.chron_decay = chron_decay
        self.cft_c0 = float(cft_c0)
        self.gamma_min = float(gamma_min)
        self.gamma_max = float(gamma_max)
        self.lam_ref = 1.0 if chron_decay == "cft_powerlaw" else 0.01

        init_g_frac = (0.92 - gamma_min) / max(1e-6, gamma_max - gamma_min)
        self.gamma_logit = nn.Parameter(_inv_sigmoid(torch.tensor([init_g_frac], dtype=torch.float32)))
        self.tau_raw = nn.Parameter(torch.zeros(1, dtype=torch.float32))
        self.kappa_raw = nn.Parameter(_inv_softplus(torch.tensor([1.5], dtype=torch.float32)))

        if chron_decay == "cft_powerlaw":
            lo = [0.25, 1.50][:n_chron_q]
            hi = [1.50, 5.00][:n_chron_q]
            init = [0.60, 2.50][:n_chron_q]
        else:
            lo = [0.0001, 0.0010][:n_chron_q]
            hi = [0.0008, 0.0050][:n_chron_q]
            init = [0.0003, 0.0018][:n_chron_q]
        if n_chron_q > 2:
            lo = [lo[0]] + [lo[-1]] * (n_chron_q - 1)
            hi = [hi[0]] + [hi[-1]] * (n_chron_q - 1)
            init = [init[0]] + [init[-1]] * (n_chron_q - 1)

        self.register_buffer("lam_min_vec", torch.tensor(lo, dtype=torch.float32), persistent=False)
        self.register_buffer("lam_max_vec", torch.tensor(hi, dtype=torch.float32), persistent=False)
        fracs = [
            math.log(max(i_v, l_v) / max(1e-12, l_v)) / max(1e-12, math.log(h_v / max(1e-12, l_v)))
            for i_v, l_v, h_v in zip(init, lo, hi)
        ]
        self.lam_eta = nn.Parameter(_inv_sigmoid(torch.tensor(fracs, dtype=torch.float32)))

    def get_lambdas(self) -> torch.Tensor:
        log_ratio = torch.log(self.lam_max_vec / self.lam_min_vec.clamp(min=1e-12))
        return self.lam_min_vec * torch.exp(torch.sigmoid(self.lam_eta.float()) * log_ratio)

    def get_gamma(self) -> torch.Tensor:
        return self.gamma_min + (self.gamma_max - self.gamma_min) * torch.sigmoid(self.gamma_logit.float())

    def transform_clock(self, raw_clock: torch.Tensor) -> torch.Tensor:
        if self.chron_decay == "cft_powerlaw":
            return torch.log1p(raw_clock / self.cft_c0)
        return raw_clock

    def forward(self, u_chron: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return `(g_f32 (B,1,T), clock_eff_f32 (B,1,T), lam_q_f32 (n_chron_q,))`."""
        u_f = F.normalize(u_chron.float().unsqueeze(1), p=2.0, dim=-1, eps=1e-8)
        gamma = self.get_gamma()
        use_bf16_tc = bool(u_chron.is_cuda and (u_chron.dtype == torch.bfloat16 or torch.is_autocast_enabled()))
        s_prev, _ = chunked_ema_prev_scan(u_f, gamma, chunk_size=128, fast_bf16_intra=use_bf16_tc)
        s_hat = s_prev * torch.rsqrt(s_prev.pow(2).sum(dim=-1, keepdim=True) + 1e-6)
        c_t = (u_f * s_hat).sum(dim=-1)
        tau_c = 0.4 * torch.tanh(self.tau_raw.float()).view(1, 1, 1)
        kappa = F.softplus(self.kappa_raw.float()).view(1, 1, 1)
        g = torch.tanh(kappa * (F.softplus(4.0 * (tau_c - c_t)) * 0.25))
        raw_clock = torch.cumsum(g, dim=-1)
        return g, self.transform_clock(raw_clock), self.get_lambdas()

    def step(
        self,
        u_chron_t: torch.Tensor,
        ema_state: torch.Tensor,
        raw_clock_state: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Exact `T=1` step mutating `ema_state (B,1,d_g)` & `raw_clock_state (B,1)` in-place (`CUDAGraph`-safe)."""
        u_f = F.normalize(u_chron_t.float().unsqueeze(1), p=2.0, dim=-1, eps=1e-8)  # (B, 1, d_g)
        s_hat = ema_state * torch.rsqrt(ema_state.pow(2).sum(dim=-1, keepdim=True) + 1e-6)
        c_t = (u_f * s_hat).sum(dim=-1)  # (B, 1)
        tau_c = 0.4 * torch.tanh(self.tau_raw.float()).view(1, 1)
        kappa = F.softplus(self.kappa_raw.float()).view(1, 1)
        g = torch.tanh(kappa * (F.softplus(4.0 * (tau_c - c_t)) * 0.25))  # (B, 1)
        gamma = self.get_gamma().view(1, 1, 1)
        ema_state.mul_(gamma).add_(u_f * (1.0 - gamma))
        raw_clock_state.add_(g)
        return self.transform_clock(raw_clock_state), self.get_lambdas()


class KairosV05Attention(nn.Module):
    """`16:4` GQA Attention for `Kairos v0.5` (`kairos_early`, `kairos_vault`, `rope_gqa`)."""

    def __init__(
        self,
        d_model: int,
        n_q_heads: int,
        n_kv_heads: int,
        layer_kind: str,
        rope_base: float = 500000.0,
        d_gate: int = 16,
        disc_eps_min: float = 0.20,
        disc_lam_min: float = 0.006,
        chron_decay: str = "linear",
        chron_ssmax_mode: str = "static",
        arb_mode: str = "none",
        has_v0_residual: bool = False,
        ring_window: int = 2048,
    ) -> None:
        super().__init__()
        assert layer_kind in ("kairos_early", "kairos_vault", "rope_gqa")
        assert d_model % n_q_heads == 0 and n_q_heads % n_kv_heads == 0
        self.d_model = d_model
        self.n_q_heads = n_q_heads
        self.n_kv_heads = n_kv_heads
        self.n_rep = n_q_heads // n_kv_heads
        self.d_head = d_model // n_q_heads
        assert self.d_head in (64, 128) or self.d_head % 16 == 0
        self.layer_kind = layer_kind
        self.rope_base = float(rope_base)
        self.chron_decay = chron_decay
        self.chron_ssmax_mode = chron_ssmax_mode
        self.arb_mode = arb_mode
        self.has_v0_residual = bool(has_v0_residual)
        self.ring_window = int(ring_window)

        self.n_vault_kv = 1 if layer_kind == "kairos_vault" else 0
        self.n_nv_kv = n_kv_heads - self.n_vault_kv
        self.n_vault_q = self.n_vault_kv * self.n_rep
        self.n_nope_q = (self.n_rep // 2) if self.n_vault_kv > 0 else 0
        self.n_chron_q = self.n_vault_q - self.n_nope_q
        # eval_suite.py compatibility attributes
        self.mode = f"kairos_v05_{layer_kind.split('_')[-1]}" if layer_kind.startswith("kairos_") else "rope_gqa_v05"
        self.n_vault = self.n_vault_q if layer_kind.startswith("kairos_") else n_q_heads
        self.n_pure_nope = self.n_nope_q
        self.n_chronicle = self.n_chron_q
        self.head_mute_mask: Optional[torch.Tensor] = None

        if self.has_v0_residual:
            self.v_res_logit = nn.Parameter(torch.full((n_kv_heads,), -2.2))
        else:
            self.register_parameter("v_res_logit", None)

        if layer_kind == "rope_gqa":
            self.d_c = self.d_head
            self.w_q = nn.Linear(d_model, n_q_heads * self.d_head, bias=False)
            self.w_k = nn.Linear(d_model, n_kv_heads * self.d_head, bias=False)
            self.w_v = nn.Linear(d_model, n_kv_heads * self.d_head, bias=False)
            self.q_norm = HeadRMSNorm(self.d_head)
            self.k_norm = HeadRMSNorm(self.d_head)
            self.ssmax_logit = nn.Parameter(_inv_softplus(torch.full((n_q_heads,), 0.18)))
            self.ssmax_log_tau = nn.Parameter(torch.zeros(n_q_heads))
            inv_freq = 1.0 / (self.rope_base ** (torch.arange(0, self.d_head, 2, dtype=torch.float32) / self.d_head))
            self.register_buffer("inv_freq", inv_freq, persistent=False)
        else:
            self.d_c = self.d_head - 4
            # Subspace-pure unfused Muon projections — ALL `% 16 == 0` for H_q=16, H_kv=4, d_head in {64, 128}!
            self.w_q = nn.Linear(d_model, n_q_heads * self.d_c, bias=False)
            self.w_k = nn.Linear(d_model, n_kv_heads * self.d_c, bias=False)
            self.w_v = nn.Linear(d_model, n_kv_heads * self.d_head, bias=False)

            inv_freq = 1.0 / (self.rope_base ** (torch.arange(0, self.d_c, 2, dtype=torch.float32) / self.d_head))
            self.register_buffer("inv_freq", inv_freq, persistent=False)

            self.q_norm_nv = HeadRMSNorm(self.d_c)
            self.k_norm_nv = HeadRMSNorm(self.d_c)

            if layer_kind == "kairos_early":
                # L0-L1: 0 vaults, all H_kv Deep-Floored EMA KV heads (hk=0..H_kv-2 discourse, hk=H_kv-1 ruler)
                self.q_norm_nope = HeadRMSNorm(self.d_c)
                self.q_norm_chron = HeadRMSNorm(self.d_c)
                self.k_norm_vault = HeadRMSNorm(self.d_c)
                self.clock = DeepFlooredRoleSplitClock(
                    d_model,
                    n_kv_heads,
                    mode="ema",
                    d_gate=d_gate,
                    n_vault_override=0,
                    disc_eps_min=disc_eps_min,
                    disc_lam_min=disc_lam_min,
                    n_ruler_override=1,
                )
                vf_disc = torch.zeros((1, n_kv_heads, 1), dtype=torch.bool)
                vf_disc[:, : self.clock.n_disc, :] = True
                self.register_buffer("vf_disc_mask", vf_disc, persistent=False)
                self.register_buffer("lam_ref_kv", torch.full((n_kv_heads,), 0.05, dtype=torch.float32), persistent=False)
                self.register_parameter("ssmax_logit", None)
                self.register_parameter("ssmax_log_tau", None)
            else:
                # L2+: hk=0 Shared-K Global Vault (Q_0,1 Pure-NoPE + Q_2,3 Dual-Rate Chronicle), hk=1..H_kv-1 Ring Local
                self.q_v_shift = VaultShiftConv4(
                    self.n_vault_q * self.d_c, use_complex_bind=True, split_half_bind=True, n_bind_groups=2
                )
                self.k_v_shift = VaultShiftConv4(
                    self.n_vault_kv * self.d_c, use_complex_bind=True, split_half_bind=True, n_bind_groups=2
                )
                self.q_norm_nope = HeadRMSNorm(self.d_c)
                self.q_norm_chron = HeadRMSNorm(self.d_c)
                self.k_norm_vault = HeadRMSNorm(self.d_c)
                self.u_chron_proj = nn.Linear(d_model, d_gate, bias=False)
                nn.init.normal_(self.u_chron_proj.weight, mean=0.0, std=0.02 / math.sqrt(d_model))
                self.chron_clock = DualRateTorqueEMAChronicle(
                    d_gate=d_gate, n_chron_q=self.n_chron_q, chron_decay=chron_decay
                )
                self.clock = DeepFlooredRoleSplitClock(
                    d_model,
                    self.n_nv_kv,
                    mode="linear",
                    d_gate=d_gate,
                    n_vault_override=0,
                    disc_eps_min=disc_eps_min,
                    disc_lam_min=disc_lam_min,
                    n_ruler_override=1,
                )
                vf_disc = torch.zeros((1, self.n_nv_kv, 1), dtype=torch.bool)
                vf_disc[:, : self.clock.n_disc, :] = True
                self.register_buffer("vf_disc_mask", vf_disc, persistent=False)
                lref = [self.chron_clock.lam_ref] + [0.05] * self.n_nv_kv
                self.register_buffer("lam_ref_kv", torch.tensor(lref, dtype=torch.float32), persistent=False)

                n_ssm_s = self.n_vault_q if chron_ssmax_mode == "bounded" else self.n_nope_q
                self.ssmax_logit = nn.Parameter(_inv_softplus(torch.full((n_ssm_s,), 0.18)))
                self.ssmax_log_tau = nn.Parameter(torch.zeros(self.n_vault_q))

                if arb_mode == "delta_consult":
                    # 12 zero-init fp32 scalars/Vault layer: (w_delta, w_r, w_delta_r) x 4 Vault Q heads (264 params at 24L!)
                    self.delta_consult_w = nn.Parameter(torch.zeros(self.n_vault_q, 3, dtype=torch.float32))
                elif arb_mode == "gqa_tdiff":
                    # Shared-KV Temporal DIFF-V2: y_fast <- rho_fast * y_fast - sigma(w_gamma^T x + b_gamma) * y_nope_ref
                    self.tdiff_gate = nn.Linear(d_model, 1, bias=True)
                    nn.init.normal_(self.tdiff_gate.weight, mean=0.0, std=0.02 / math.sqrt(d_model))
                    nn.init.constant_(self.tdiff_gate.bias, -3.0)

        # Qiu et al. (NeurIPS 2025 Oral) query-conditioned per-head output consult gate (AdamW no_decay!)
        self.consult_gate = nn.Linear(d_model, n_q_heads, bias=True)
        nn.init.normal_(self.consult_gate.weight, mean=0.0, std=0.02 / math.sqrt(d_model))
        nn.init.constant_(self.consult_gate.bias, 2.0)

        self.o_proj = nn.Linear(d_model, d_model, bias=False)
        self.vault_mscale_enabled: bool = False
        self.yarn_apply_mscale: bool = True
        self.orig_max_len: int = 4096

    def _apply(self, *args, **kwargs):
        ret = super()._apply(*args, **kwargs)
        if hasattr(self, "inv_freq") and self.inv_freq is not None:
            self.inv_freq = self.inv_freq.to(dtype=torch.float32)
        if hasattr(self, "lam_ref_kv") and self.lam_ref_kv is not None:
            self.lam_ref_kv = self.lam_ref_kv.to(dtype=torch.float32)
        return ret

    def _blend_v0(self, v_full: torch.Tensor, v_0: Optional[torch.Tensor]) -> torch.Tensor:
        if self.has_v0_residual and v_0 is not None and self.v_res_logit is not None:
            alpha = torch.sigmoid(self.v_res_logit.float()).to(v_full.dtype).view(1, self.n_kv_heads, 1, 1)
            return torch.lerp(v_full, v_0, alpha)
        return v_full

    def _build_vault_ssmax(
        self, pos: torch.Tensor, lam_chron: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        """Build `(n_vault_q, T)` SSMax table for `pos` (`(T,)` float32 tensor)."""
        T = pos.shape[0]
        tau = torch.exp(self.ssmax_log_tau.float().clamp(-2.0, 2.0)).view(self.n_vault_q, 1)
        s = F.softplus(self.ssmax_logit.float()).view(-1, 1)
        nope_sc = tau[: self.n_nope_q] * (1.0 + s[: self.n_nope_q] * torch.log1p(pos.view(1, T) / 16.0))
        if self.chron_ssmax_mode == "bounded" and lam_chron is not None and self.chron_decay == "linear":
            lam_d = lam_chron.detach().float().view(self.n_chron_q, 1).clamp(min=0.0)
            n_eff = pos.view(1, T) / (1.0 + lam_d * pos.view(1, T))
            chron_sc = tau[self.n_nope_q :] * (1.0 + s[self.n_nope_q :] * torch.log1p(n_eff / 16.0))
        else:
            # Static tau on Chronicle (Truth-Serum verified: prevents Chronicle Free-Riding!)
            chron_sc = tau[self.n_nope_q :].expand(self.n_chron_q, T)
        return torch.cat([nope_sc, chron_sc], dim=0)

    def _apply_arbitration_and_consult(
        self,
        x_norm: torch.Tensor,
        attn_out: torch.Tensor,
        diag: Optional[Dict[str, torch.Tensor]] = None,
    ) -> torch.Tensor:
        """Apply Qiu consult gate + optional `delta_consult` (264-scalar) or `gqa_tdiff` overwrite arbitration."""
        c_logits = self.consult_gate(x_norm).float().transpose(1, 2)  # (B, H_q, T)

        if self.layer_kind == "kairos_vault" and self.arb_mode == "delta_consult":
            y_nope = attn_out[:, : self.n_nope_q].float().mean(dim=1)  # (B, T, Dh)
            y_chron = attn_out[:, self.n_nope_q : self.n_vault_q].float().mean(dim=1)  # (B, T, Dh)
            n_nope = torch.linalg.norm(y_nope, dim=-1).clamp(min=1e-6)
            n_chron = torch.linalg.norm(y_chron, dim=-1).clamp(min=1e-6)
            cos_nc = (y_nope * y_chron).sum(dim=-1) / (n_nope * n_chron)
            delta = (1.0 - cos_nc).clamp(0.0, 2.0)  # (B, T)
            r_log = torch.log(n_chron / n_nope).clamp(-6.0, 6.0)  # (B, T)
            inter = delta * torch.sigmoid(r_log)  # (B, T)
            feats = torch.stack([delta, r_log, inter], dim=-1)  # (B, T, 3)
            adj = torch.einsum("btk,hk->bht", feats, self.delta_consult_w.float())  # (B, n_vault_q, T)
            c_logits = torch.cat([c_logits[:, : self.n_vault_q] + adj, c_logits[:, self.n_vault_q :]], dim=1)
            if diag is not None:
                diag["delta_consult_disagree"] = delta.mean().detach()
                diag["delta_consult_w_abs"] = self.delta_consult_w.float().abs().mean().detach()

        rho = torch.sigmoid(c_logits)  # (B, H_q, T)
        if self.head_mute_mask is not None:
            rho = rho * self.head_mute_mask
        out = attn_out * rho.to(attn_out.dtype).unsqueeze(-1)

        if self.layer_kind == "kairos_vault" and self.arb_mode == "gqa_tdiff" and self.n_chron_q >= 1:
            gamma_diff = torch.sigmoid(self.tdiff_gate(x_norm).float()).transpose(1, 2).unsqueeze(-1).to(out.dtype)  # (B,1,T,1)
            fast_idx = self.n_vault_q - 1
            ref_idx = self.n_nope_q - 1
            y_fast_new = out[:, fast_idx : fast_idx + 1] - gamma_diff * attn_out[:, ref_idx : ref_idx + 1]
            out = torch.cat([out[:, :fast_idx], y_fast_new, out[:, fast_idx + 1 :]], dim=1)
            if diag is not None:
                diag["tdiff_gamma_mean"] = gamma_diff.float().mean().detach()

        if diag is not None:
            diag["consult_rho_mean"] = rho.mean().detach()
        return out

    def _prep_qkv_train(
        self,
        x_norm: torch.Tensor,
        return_diagnostics: bool = False,
        vf_mask_bool: Optional[torch.Tensor] = None,
        vf_mult: float = 4.0,
        v_0: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, Optional[Dict[str, torch.Tensor]]]:
        B, T, _ = x_norm.shape
        H_q, H_kv, G, Dh = self.n_q_heads, self.n_kv_heads, self.n_rep, self.d_head
        diag: Optional[Dict[str, torch.Tensor]] = {} if return_diagnostics else None

        v_full = self.w_v(x_norm).view(B, T, H_kv, Dh).transpose(1, 2)
        v_full = self._blend_v0(v_full, v_0)

        if self.layer_kind == "rope_gqa":
            q = self.q_norm(self.w_q(x_norm).view(B, T, H_q, Dh).transpose(1, 2))
            k = self.k_norm(self.w_k(x_norm).view(B, T, H_kv, Dh).transpose(1, 2))
            q, k = apply_standard_rope_yarn(
                q,
                k,
                self.inv_freq,
                use_yarn=self.vault_mscale_enabled,
                orig_max_len=self.orig_max_len,
                rope_base=self.rope_base,
                apply_mscale=self.yarn_apply_mscale,
            )
            pos = torch.arange(T, device=x_norm.device, dtype=torch.float32).view(1, 1, T, 1)
            s = F.softplus(self.ssmax_logit.float()).view(1, H_q, 1, 1)
            tau = torch.exp(self.ssmax_log_tau.float().clamp(-2.0, 2.0)).view(1, H_q, 1, 1)
            q = (q.float() * (tau * (1.0 + s * torch.log1p(pos / 16.0)))).to(v_full.dtype)
            return q.contiguous(), k.contiguous(), v_full.contiguous(), diag

        if self.layer_kind == "kairos_early":
            q_raw = self.w_q(x_norm)
            k_raw = self.w_k(x_norm)
            g_nv, clock_nv, lam_nv = self.clock(x_norm)
            lam_nv_b = lam_nv.view(1, H_kv, 1).expand(B, H_kv, 1)
            if self.training and vf_mask_bool is not None:
                is_f = vf_mask_bool & self.vf_disc_mask
                lam_nv_eff = torch.where(is_f, (lam_nv_b * vf_mult).detach(), lam_nv_b).squeeze(-1)
                clock_eff = torch.where(is_f, clock_nv.detach(), clock_nv)
            else:
                lam_nv_eff = lam_nv_b.squeeze(-1)
                clock_eff = clock_nv
            lam_q = lam_nv_eff.repeat_interleave(G, dim=1)
            dummy_ssm = clock_eff.new_empty((1, 1))
            q, k = kairos_gqa_dekker_pack(
                q_raw,
                k_raw,
                self.q_norm_nope.weight,
                self.q_norm_chron.weight,
                self.q_norm_nv.weight,
                self.k_norm_vault.weight,
                self.k_norm_nv.weight,
                clock_eff,
                lam_q,
                self.lam_ref_kv,
                self.inv_freq,
                dummy_ssm,
                n_nope_q=0,
                n_vault_kv=0,
                n_q_heads=H_q,
                n_kv_heads=H_kv,
                d_head=Dh,
            )
            if diag is not None:
                diag["g_nonvault_mean"] = g_nv.mean().detach()
                diag["eps_nonvault_min"] = self.clock.get_epsilons().min().detach()
                diag["lam_nonvault_min"] = lam_nv.min().detach()
            return q, k, v_full.contiguous(), diag

        # kairos_vault
        q_all = self.w_q(x_norm)
        k_all = self.w_k(x_norm)
        dq_v = self.n_vault_q * self.d_c
        dk_v = self.n_vault_kv * self.d_c
        q_v_ctx = self.q_v_shift(q_all[..., :dq_v])
        k_v_ctx = self.k_v_shift(k_all[..., :dk_v])
        q_in = torch.cat([q_v_ctx, q_all[..., dq_v:]], dim=-1)
        k_in = torch.cat([k_v_ctx, k_all[..., dk_v:]], dim=-1)

        u_chron = self.u_chron_proj(x_norm)
        g_ch, clock_ch, lam_ch = self.chron_clock(u_chron)
        g_nv, clock_nv, lam_nv = self.clock(x_norm)

        lam_ch_b = lam_ch.view(1, self.n_chron_q).expand(B, self.n_chron_q)
        lam_nv_b = lam_nv.view(1, self.n_nv_kv, 1).expand(B, self.n_nv_kv, 1)
        if self.training and vf_mask_bool is not None:
            vf_b = vf_mask_bool.squeeze(-1)
            if self.chron_decay == "cft_powerlaw":
                lam_ch_vf = torch.clamp(lam_ch_b * 3.0, min=4.0).detach()
            else:
                lam_ch_vf = torch.clamp(lam_ch_b * 6.0, min=4.0 / float(T)).detach()
            lam_ch_eff = torch.where(vf_b, lam_ch_vf, lam_ch_b)
            is_disc = vf_mask_bool & self.vf_disc_mask
            lam_nv_eff = torch.where(is_disc, (lam_nv_b * vf_mult).detach(), lam_nv_b).squeeze(-1)
            clock_nv_eff = torch.where(is_disc, clock_nv.detach(), clock_nv)
        else:
            lam_ch_eff = lam_ch_b
            lam_nv_eff = lam_nv_b.squeeze(-1)
            clock_nv_eff = clock_nv

        lam_nope = torch.zeros((B, self.n_nope_q), device=x_norm.device, dtype=torch.float32)
        lam_q = torch.cat([lam_nope, lam_ch_eff, lam_nv_eff.repeat_interleave(G, dim=1)], dim=1)
        clock_kv = torch.cat([clock_ch, clock_nv_eff], dim=1)
        pos = torch.arange(T, device=x_norm.device, dtype=torch.float32)
        ssm_v = self._build_vault_ssmax(pos, lam_chron=lam_ch)

        q, k = kairos_gqa_dekker_pack(
            q_in,
            k_in,
            self.q_norm_nope.weight,
            self.q_norm_chron.weight,
            self.q_norm_nv.weight,
            self.k_norm_vault.weight,
            self.k_norm_nv.weight,
            clock_kv,
            lam_q,
            self.lam_ref_kv,
            self.inv_freq,
            ssm_v,
            n_nope_q=self.n_nope_q,
            n_vault_kv=self.n_vault_kv,
            n_q_heads=H_q,
            n_kv_heads=H_kv,
            d_head=Dh,
        )
        if diag is not None:
            diag["g_chron_mean"] = g_ch.mean().detach()
            diag["lam_chron_slow"] = lam_ch[0].detach()
            diag["lam_chron_fast"] = lam_ch[-1].detach()
            diag["g_nonvault_mean"] = g_nv.mean().detach()
            diag["eps_nonvault_min"] = self.clock.get_epsilons().min().detach()
            diag["lam_nonvault_min"] = lam_nv.min().detach()
        return q, k, v_full.contiguous(), diag

    def forward(
        self,
        x_norm: torch.Tensor,
        return_diagnostics: bool = False,
        vf_mask_bool: Optional[torch.Tensor] = None,
        vf_mult: float = 4.0,
        v_0: Optional[torch.Tensor] = None,
        return_v: bool = False,
    ) -> Tuple[torch.Tensor, Optional[Dict[str, torch.Tensor]], Optional[torch.Tensor]]:
        B, T, D = x_norm.shape
        q, k, v_full, diag = self._prep_qkv_train(
            x_norm,
            return_diagnostics=return_diagnostics,
            vf_mask_bool=vf_mask_bool,
            vf_mult=vf_mult,
            v_0=v_0,
        )
        attn_out = F.scaled_dot_product_attention(q, k, v_full, is_causal=True, enable_gqa=(self.n_rep > 1))
        out = self._apply_arbitration_and_consult(x_norm, attn_out, diag=diag)
        merged = out.transpose(1, 2).contiguous().view(B, T, D)
        return self.o_proj(merged), diag, (v_full if return_v else None)

    @torch.no_grad()
    def forward_audit(
        self,
        x_norm: torch.Tensor,
        local_start: int,
        target_start: int,
        audit_mode: str = "intact_exact",
        swa_window: int = 2048,
        v_0: Optional[torch.Tensor] = None,
        return_v: bool = False,
    ) -> Tuple[torch.Tensor, Optional[Dict[str, torch.Tensor]], Optional[torch.Tensor]]:
        """Exact `eval_suite.py` D2a/D2b audit with full GQA head expansion."""
        B, T, D = x_norm.shape
        q, k_kv, v_kv, _ = self._prep_qkv_train(x_norm, return_diagnostics=False, v_0=v_0)
        k = k_kv.repeat_interleave(self.n_rep, dim=1) if self.n_rep > 1 else k_kv
        v = v_kv.repeat_interleave(self.n_rep, dim=1) if self.n_rep > 1 else v_kv
        nv = self.n_vault_q if self.layer_kind.startswith("kairos_") else min(4, self.n_q_heads)
        stats: Optional[Dict[str, torch.Tensor]] = None

        if audit_mode == "intact_exact":
            attn_out, stats = _chunked_exact_sdpa_audit(q, k, v, local_start=local_start, target_start=target_start)
        elif audit_mode == "mask_all_heads":
            attn_out = _sdpa_block_local(q, k, v, local_start=local_start)
        elif audit_mode == "mask_vault_only":
            if nv <= 0:
                attn_out = F.scaled_dot_product_attention(q, k, v, is_causal=True)
            else:
                out_v = _sdpa_block_local(q[:, :nv], k[:, :nv], v[:, :nv], local_start=local_start)
                out_nv = F.scaled_dot_product_attention(q[:, nv:], k[:, nv:], v[:, nv:], is_causal=True)
                attn_out = torch.cat([out_v, out_nv], dim=1)
        elif audit_mode == "mask_nonvault_only":
            if nv <= 0:
                attn_out = _sdpa_block_local(q, k, v, local_start=local_start)
            else:
                out_v = F.scaled_dot_product_attention(q[:, :nv], k[:, :nv], v[:, :nv], is_causal=True)
                out_nv = _sdpa_block_local(q[:, nv:], k[:, nv:], v[:, nv:], local_start=local_start)
                attn_out = torch.cat([out_v, out_nv], dim=1)
        elif audit_mode == "true_swa_nonvault":
            if nv <= 0:
                attn_out = _sdpa_true_swa(q, k, v, window=swa_window)
            else:
                out_v = F.scaled_dot_product_attention(q[:, :nv], k[:, :nv], v[:, :nv], is_causal=True)
                out_nv = _sdpa_true_swa(q[:, nv:], k[:, nv:], v[:, nv:], window=swa_window)
                attn_out = torch.cat([out_v, out_nv], dim=1)
        else:
            raise ValueError(f"Unknown audit_mode={audit_mode!r}")

        out = self._apply_arbitration_and_consult(x_norm, attn_out)
        merged = out.transpose(1, 2).contiguous().view(B, T, D)
        return self.o_proj(merged), stats, (v_kv if return_v else None)

    @torch.no_grad()
    def forward_decode_step(
        self,
        x_norm: torch.Tensor,
        layer_cache: Dict[str, Any],
        pos_idx: int,
        pos_tensor: Optional[torch.Tensor] = None,
        fixed_vault_len: Optional[int] = None,
        v_0: Optional[torch.Tensor] = None,
        return_v: bool = False,
        use_splitk_decode: bool = True,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        """Exact `T=1` streaming & `CUDAGraph`-capturable decode step (`x_norm`: `(B, 1, D)`).

        When `fixed_vault_len` and `pos_tensor` are provided, executes with zero host syncs and zero dynamic shapes:
          - Vault KV (`hk=0`) attends to `fixed_vault_len` slots (`enable_gqa=True, attn_mask=None`).
          - Non-Vault KV (`hk=1..3` or `0..3` on `L0-L1`) writes in-place to slot `pos % W` and attends to all `W`
            ring slots with `is_causal=False, attn_mask=None, enable_gqa=True` (100% permutation-invariant exact SWA!).
        """
        B, T, D = x_norm.shape
        assert T == 1
        H_q, H_kv, G, Dh = self.n_q_heads, self.n_kv_heads, self.n_rep, self.d_head
        v_t = self.w_v(x_norm).view(B, 1, H_kv, Dh).transpose(1, 2)  # (B, H_kv, 1, Dh)
        v_t = self._blend_v0(v_t, v_0)
        dev = x_norm.device

        if self.layer_kind == "rope_gqa":
            q_t = self.q_norm(self.w_q(x_norm).view(B, 1, H_q, Dh).transpose(1, 2))
            k_t = self.k_norm(self.w_k(x_norm).view(B, 1, H_kv, Dh).transpose(1, 2))
            pos_f = (pos_tensor.float() if pos_tensor is not None else torch.tensor([float(pos_idx)], device=dev)).view(1, 1, 1, 1)
            ang = pos_f * self.inv_freq.view(1, 1, 1, -1)
            cp, sp = torch.cos(ang), torch.sin(ang)
            q0, q1 = q_t.float()[..., 0::2], q_t.float()[..., 1::2]
            k0, k1 = k_t.float()[..., 0::2], k_t.float()[..., 1::2]
            q_rot = torch.stack([q0 * cp - q1 * sp, q0 * sp + q1 * cp], dim=-1).flatten(-2)
            k_rot = torch.stack([k0 * cp - k1 * sp, k0 * sp + k1 * cp], dim=-1).flatten(-2).to(v_t.dtype)
            s = F.softplus(self.ssmax_logit.float()).view(1, H_q, 1, 1)
            tau = torch.exp(self.ssmax_log_tau.float().clamp(-2.0, 2.0)).view(1, H_q, 1, 1)
            q_rot = (q_rot * (tau * (1.0 + s * torch.log1p(pos_f / 16.0)))).to(v_t.dtype)

            k_buf, v_buf = layer_cache["k_full"], layer_cache["v_full"]
            if pos_tensor is not None:
                k_buf.index_copy_(2, pos_tensor, k_rot)
                v_buf.index_copy_(2, pos_tensor, v_t)
                kv_len = fixed_vault_len if fixed_vault_len is not None else (pos_idx + 1)
            else:
                k_buf[:, :, pos_idx : pos_idx + 1].copy_(k_rot)
                v_buf[:, :, pos_idx : pos_idx + 1].copy_(v_t)
                kv_len = pos_idx + 1
            if use_splitk_decode and q_rot.is_cuda:
                attn_out = kairos_gqa_decode_attn(q_rot, k_buf[:, :, :kv_len], v_buf[:, :, :kv_len])
            else:
                attn_out = F.scaled_dot_product_attention(
                    q_rot, k_buf[:, :, :kv_len], v_buf[:, :, :kv_len], is_causal=False, enable_gqa=(G > 1)
                )
            out = self._apply_arbitration_and_consult(x_norm, attn_out)
            return self.o_proj(out.transpose(1, 2).contiguous().view(B, 1, D)), (v_t if return_v else None)

        # Kairos `T=1` packing helpers (exact fp32 clock & bf16 Dekker matching parallel prefill!)
        s_bf16 = _S_BF16_MAP[Dh]
        z_scale = math.sqrt(float(Dh)) / s_bf16
        scale_q = math.sqrt(float(Dh) / float(self.d_c))
        split_bf16 = x_norm.dtype == torch.bfloat16

        def _pack_dekker_step(
            q_c: torch.Tensor,
            k_c: torch.Tensor,
            clk: torch.Tensor,
            lam_q_vec: torch.Tensor,
            lref_vec: torch.Tensor,
            apply_rope: bool,
            ssm_q: Optional[torch.Tensor] = None,
            n_nope_local: int = 0,
        ) -> Tuple[torch.Tensor, torch.Tensor]:
            # q_c: (B, Hq_sub, 1, d_c), k_c: (B, Hkv_sub, 1, d_c), clk: (B, Hkv_sub)
            Hq_s, Hkv_s = q_c.shape[1], k_c.shape[1]
            qf, kf = q_c.float(), k_c.float()
            if apply_rope:
                ang_k = clk.unsqueeze(-1).unsqueeze(-1) * self.inv_freq.view(1, 1, 1, -1)
                ck, sk = torch.cos(ang_k), torch.sin(ang_k)
                k0, k1 = kf[..., 0::2], kf[..., 1::2]
                kf = torch.stack([k0 * ck - k1 * sk, k0 * sk + k1 * ck], dim=-1).flatten(-2)
                cq = ck.repeat_interleave(G, dim=1)
                sq = sk.repeat_interleave(G, dim=1)
                q0, q1 = qf[..., 0::2], qf[..., 1::2]
                qf = torch.stack([(q0 * cq - q1 * sq) * scale_q, (q0 * sq + q1 * cq) * scale_q], dim=-1).flatten(-2)
            else:
                qf = qf * (scale_q * ssm_q.view(1, Hq_s, 1, 1))

            zk = (lref_vec.view(1, Hkv_s) * clk) * z_scale  # (B, Hkv_s)
            if split_bf16:
                zk_hi = zk.to(torch.bfloat16).float()
                zk_lo = (zk - zk_hi).to(torch.bfloat16).float()
            else:
                zk_hi, zk_lo = zk, torch.zeros_like(zk)
            sk_t = torch.full_like(zk_hi, s_bf16)
            k_tail = torch.stack([sk_t, zk_hi, sk_t, zk_lo], dim=-1).unsqueeze(2)
            k_pk = torch.cat([kf, k_tail], dim=-1).to(v_t.dtype)

            lref_rep = lref_vec.repeat_interleave(G).view(1, Hq_s)
            r_h = lam_q_vec.view(1, Hq_s) / lref_rep.clamp(min=1e-12)
            zk_rep = zk.repeat_interleave(G, dim=1)
            if split_bf16:
                qs_q = (r_h * s_bf16).to(torch.bfloat16).float()
                r_eff = qs_q / s_bf16
                rz = r_eff * zk_rep
                q0_t = (-rz).to(torch.bfloat16).float()
                q2_t = ((-rz) - q0_t).to(torch.bfloat16).float()
                qs_b = qs_q.expand(B, Hq_s)
            else:
                rz = r_h * zk_rep
                q0_t, q2_t = -rz, torch.zeros_like(rz)
                qs_b = (r_h * s_bf16).expand(B, Hq_s)
            q_tail = torch.stack([q0_t, qs_b, q2_t, qs_b], dim=-1).unsqueeze(2)
            if n_nope_local > 0:
                q_tail[:, :n_nope_local].zero_()
            q_pk = torch.cat([qf, q_tail], dim=-1).to(v_t.dtype)
            return q_pk, k_pk

        if self.layer_kind == "kairos_early":
            # Exact T=1 EMA clock step on all H_kv heads
            u_raw = self.clock.u_proj(x_norm).view(B, H_kv, self.clock.d_gate)
            u_f = F.normalize(u_raw.float(), p=2.0, dim=-1, eps=1e-8)
            ema_st = layer_cache["nv_ema"]  # (B, H_kv, d_gate) fp32
            s_hat = ema_st * torch.rsqrt(ema_st.pow(2).sum(dim=-1, keepdim=True) + 1e-6)
            nov = (1.0 - (u_f * s_hat).sum(dim=-1)).clamp(0.0, 2.0)
            kappa = F.softplus(self.clock.alpha.float()).view(1, H_kv)
            eps_v = self.clock.get_epsilons().view(1, H_kv)
            g_nv = eps_v + (1.0 - eps_v) * torch.tanh(kappa * nov)
            gam = self.clock.get_gammas().view(1, H_kv, 1)
            ema_st.mul_(gam).add_(u_f * (1.0 - gam))
            clk_nv = layer_cache["nv_clock"]
            clk_nv.add_(g_nv)
            lam_nv = self.clock.get_lambdas()

            q_c = self.q_norm_nv(self.w_q(x_norm).view(B, 1, H_q, self.d_c).transpose(1, 2))
            k_c = self.k_norm_nv(self.w_k(x_norm).view(B, 1, H_kv, self.d_c).transpose(1, 2))
            q_pk, k_pk = _pack_dekker_step(
                q_c, k_c, clk_nv, lam_nv.repeat_interleave(G), self.lam_ref_kv, apply_rope=True
            )
            k_ring, v_ring = layer_cache["k_ring"], layer_cache["v_ring"]
            W = k_ring.shape[2]
            if pos_tensor is not None:
                slot = pos_tensor % W
                k_ring.index_copy_(2, slot, k_pk)
                v_ring.index_copy_(2, slot, v_t)
                k_use, v_use = (k_ring, v_ring) if (fixed_vault_len is not None and fixed_vault_len >= W) else (k_ring[:, :, : min(pos_idx + 1, W)], v_ring[:, :, : min(pos_idx + 1, W)])
            else:
                slot_i = pos_idx % W
                k_ring[:, :, slot_i : slot_i + 1].copy_(k_pk)
                v_ring[:, :, slot_i : slot_i + 1].copy_(v_t)
                eff_len = min(pos_idx + 1, W)
                k_use, v_use = k_ring[:, :, :eff_len], v_ring[:, :, :eff_len]
            if use_splitk_decode and q_pk.is_cuda:
                attn_out = kairos_gqa_decode_attn(q_pk, k_use, v_use)
            else:
                attn_out = F.scaled_dot_product_attention(q_pk, k_use, v_use, is_causal=False, enable_gqa=(G > 1))
        else:
            # L2+: Split Vault (hk=0, global) + Ring Non-Vault (hk=1..H_kv-1, W=2048 zero-mask ring!)
            q_all = self.w_q(x_norm).squeeze(1)  # (B, H_q * d_c)
            k_all = self.w_k(x_norm).squeeze(1)  # (B, H_kv * d_c)
            dq_v, dk_v = self.n_vault_q * self.d_c, self.n_vault_kv * self.d_c
            q_v_ctx = _shift_conv4_step(self.q_v_shift, q_all[:, :dq_v], layer_cache["q_v_hist"])
            k_v_ctx = _shift_conv4_step(self.k_v_shift, k_all[:, :dk_v], layer_cache["k_v_hist"])

            # 1. Vault (hk=0) step
            u_ch = self.u_chron_proj(x_norm).squeeze(1)
            clk_ch, lam_ch = self.chron_clock.step(u_ch, layer_cache["chron_ema"], layer_cache["chron_raw_clock"])
            pos_f = pos_tensor.float() if pos_tensor is not None else torch.tensor([float(pos_idx)], device=dev)
            ssm_v = self._build_vault_ssmax(pos_f, lam_chron=lam_ch).squeeze(-1)  # (n_vault_q,)

            qv_4d = q_v_ctx.view(B, 1, self.n_vault_q, self.d_c).transpose(1, 2)
            qv_norm = torch.cat(
                [self.q_norm_nope(qv_4d[:, : self.n_nope_q]), self.q_norm_chron(qv_4d[:, self.n_nope_q :])], dim=1
            )
            kv_norm = self.k_norm_vault(k_v_ctx.view(B, 1, self.n_vault_kv, self.d_c).transpose(1, 2))
            lam_vq = torch.cat([torch.zeros(self.n_nope_q, device=dev), lam_ch], dim=0)
            q_v_pk, k_v_pk = _pack_dekker_step(
                qv_norm, kv_norm, clk_ch, lam_vq, self.lam_ref_kv[:1], apply_rope=False, ssm_q=ssm_v, n_nope_local=self.n_nope_q
            )

            if "k_vault_fp8" in layer_cache:
                kf8_buf, ksc_buf, kt_buf = layer_cache["k_vault_fp8"], layer_cache["k_vault_scale"], layer_cache["k_vault_tail"]
                vf8_buf, vsc_buf = layer_cache["v_vault_fp8"], layer_cache["v_vault_scale"]
                pad_fp8 = bool(kf8_buf.shape[-1] == Dh)
                kf8_t, ksc_t, kt_t = quantize_hybrid_fp8_bf16_k(k_v_pk, pad_to_head=pad_fp8)
                vf8_t, vsc_t = quantize_fp8_v(v_t[:, :1])
                if pos_tensor is not None:
                    kf8_buf.view(torch.uint8).index_copy_(2, pos_tensor, kf8_t.view(torch.uint8))
                    ksc_buf.index_copy_(2, pos_tensor, ksc_t)
                    kt_buf.index_copy_(2, pos_tensor, kt_t)
                    vf8_buf.view(torch.uint8).index_copy_(2, pos_tensor, vf8_t.view(torch.uint8))
                    vsc_buf.index_copy_(2, pos_tensor, vsc_t)
                    v_len = fixed_vault_len if fixed_vault_len is not None else (pos_idx + 1)
                else:
                    kf8_buf[:, :, pos_idx : pos_idx + 1].copy_(kf8_t)
                    ksc_buf[:, :, pos_idx : pos_idx + 1].copy_(ksc_t)
                    kt_buf[:, :, pos_idx : pos_idx + 1].copy_(kt_t)
                    vf8_buf[:, :, pos_idx : pos_idx + 1].copy_(vf8_t)
                    vsc_buf[:, :, pos_idx : pos_idx + 1].copy_(vsc_t)
                    v_len = pos_idx + 1
                out_v = kairos_gqa_decode_attn_fp8_hybrid(
                    q_v_pk,
                    kf8_buf[:, :, :v_len],
                    ksc_buf[:, :, :v_len],
                    kt_buf[:, :, :v_len],
                    vf8_buf[:, :, :v_len],
                    vsc_buf[:, :, :v_len],
                )
            else:
                k_vbuf, v_vbuf = layer_cache["k_vault"], layer_cache["v_vault"]
                if pos_tensor is not None:
                    k_vbuf.index_copy_(2, pos_tensor, k_v_pk)
                    v_vbuf.index_copy_(2, pos_tensor, v_t[:, :1])
                    v_len = fixed_vault_len if fixed_vault_len is not None else (pos_idx + 1)
                else:
                    k_vbuf[:, :, pos_idx : pos_idx + 1].copy_(k_v_pk)
                    v_vbuf[:, :, pos_idx : pos_idx + 1].copy_(v_t[:, :1])
                    v_len = pos_idx + 1
                if use_splitk_decode and q_v_pk.is_cuda:
                    out_v = kairos_gqa_decode_attn(q_v_pk, k_vbuf[:, :, :v_len], v_vbuf[:, :, :v_len])
                else:
                    out_v = F.scaled_dot_product_attention(
                        q_v_pk, k_vbuf[:, :, :v_len], v_vbuf[:, :, :v_len], is_causal=False, enable_gqa=(G > 1)
                    )

            # 2. Ring Non-Vault (hk=1..H_kv-1) step — ZERO mask!
            raw_g = torch.sigmoid(self.clock.lin_gate(x_norm).float()).squeeze(1)  # (B, n_nv_kv)
            eps_v = self.clock.get_epsilons().view(1, self.n_nv_kv)
            g_nv = eps_v + (1.0 - eps_v) * raw_g
            clk_nv = layer_cache["nv_clock"]
            clk_nv.add_(g_nv)
            lam_nv = self.clock.get_lambdas()

            qnv_norm = self.q_norm_nv(q_all[:, dq_v:].view(B, 1, H_q - self.n_vault_q, self.d_c).transpose(1, 2))
            knv_norm = self.k_norm_nv(k_all[:, dk_v:].view(B, 1, self.n_nv_kv, self.d_c).transpose(1, 2))
            q_nv_pk, k_nv_pk = _pack_dekker_step(
                qnv_norm, knv_norm, clk_nv, lam_nv.repeat_interleave(G), self.lam_ref_kv[1:], apply_rope=True
            )
            k_ring, v_ring = layer_cache["k_ring"], layer_cache["v_ring"]
            W = k_ring.shape[2]
            if pos_tensor is not None:
                slot = pos_tensor % W
                k_ring.index_copy_(2, slot, k_nv_pk)
                v_ring.index_copy_(2, slot, v_t[:, 1:])
                k_use, v_use = (k_ring, v_ring) if (fixed_vault_len is not None and fixed_vault_len >= W) else (k_ring[:, :, : min(pos_idx + 1, W)], v_ring[:, :, : min(pos_idx + 1, W)])
            else:
                slot_i = pos_idx % W
                k_ring[:, :, slot_i : slot_i + 1].copy_(k_nv_pk)
                v_ring[:, :, slot_i : slot_i + 1].copy_(v_t[:, 1:])
                eff_len = min(pos_idx + 1, W)
                k_use, v_use = k_ring[:, :, :eff_len], v_ring[:, :, :eff_len]
            if use_splitk_decode and q_nv_pk.is_cuda:
                out_nv = kairos_gqa_decode_attn(q_nv_pk, k_use, v_use)
            else:
                out_nv = F.scaled_dot_product_attention(q_nv_pk, k_use, v_use, is_causal=False, enable_gqa=(G > 1))
            attn_out = torch.cat([out_v, out_nv], dim=1)

        out = self._apply_arbitration_and_consult(x_norm, attn_out)
        return self.o_proj(out.transpose(1, 2).contiguous().view(B, 1, D)), (v_t if return_v else None)


class KairosV05Block(nn.Module):
    def __init__(self, cfg: "KairosV05Config", layer_idx: int) -> None:
        super().__init__()
        if cfg.arch == "rope_gqa_v05":
            kind = "rope_gqa"
        else:
            kind = "kairos_early" if layer_idx < cfg.n_early_layers else "kairos_vault"
        self.layer_kind = kind
        self.is_softmax = True
        self.norm1 = RMSNorm(cfg.d_model)
        self.mixer = KairosV05Attention(
            d_model=cfg.d_model,
            n_q_heads=cfg.n_q_heads,
            n_kv_heads=cfg.n_kv_heads,
            layer_kind=kind,
            rope_base=cfg.rope_base,
            d_gate=cfg.d_gate,
            disc_eps_min=cfg.disc_eps_min,
            disc_lam_min=cfg.disc_lam_min,
            chron_decay=cfg.chron_decay,
            chron_ssmax_mode=cfg.chron_ssmax_mode,
            arb_mode=cfg.arb_mode,
            has_v0_residual=bool(cfg.use_v0_residual and layer_idx >= 1),
            ring_window=cfg.ring_window,
        )
        self.norm2 = RMSNorm(cfg.d_model)
        self.mlp = SwiGLU(d_model=cfg.d_model, d_ff=cfg.d_ff_per_layer[layer_idx])

    def forward(
        self,
        x: torch.Tensor,
        return_diagnostics: bool = False,
        vf_mask_bool: Optional[torch.Tensor] = None,
        vf_mult: float = 4.0,
        v_0: Optional[torch.Tensor] = None,
        return_v: bool = False,
    ) -> Tuple[torch.Tensor, Optional[Dict[str, torch.Tensor]], Optional[torch.Tensor]]:
        h, diag, v_out = self.mixer(
            self.norm1(x),
            return_diagnostics=return_diagnostics,
            vf_mask_bool=vf_mask_bool,
            vf_mult=vf_mult,
            v_0=v_0,
            return_v=return_v,
        )
        x = x + h
        x = x + self.mlp(self.norm2(x))
        return x, diag, v_out

    @torch.no_grad()
    def forward_decode_step(
        self,
        x: torch.Tensor,
        layer_cache: Dict[str, Any],
        pos_idx: int,
        pos_tensor: Optional[torch.Tensor] = None,
        fixed_vault_len: Optional[int] = None,
        v_0: Optional[torch.Tensor] = None,
        return_v: bool = False,
        use_splitk_decode: bool = True,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        h, v_out = self.mixer.forward_decode_step(
            self.norm1(x),
            layer_cache,
            pos_idx=pos_idx,
            pos_tensor=pos_tensor,
            fixed_vault_len=fixed_vault_len,
            v_0=v_0,
            return_v=return_v,
            use_splitk_decode=use_splitk_decode,
        )
        x = x + h
        x = x + self.mlp(self.norm2(x))
        return x, v_out


@dataclass
class KairosV05Config:
    arch: str = "kairos_v05"  # "kairos_v05" | "rope_gqa_v05"
    vocab_size: int = 50304
    d_model: int = 1024
    n_q_heads: int = 16
    n_kv_heads: int = 4
    n_layers: int = 24
    n_early_layers: int = 2
    d_ff_per_layer: Tuple[int, ...] = (3200,) * 24
    rope_base: float = 500000.0
    d_gate: int = 16
    disc_eps_min: float = 0.20
    disc_lam_min: float = 0.006
    chron_decay: str = "linear"  # "linear" | "cft_powerlaw"
    chron_ssmax_mode: str = "static"  # "static" (Truth-Serum default) | "bounded"
    arb_mode: str = "none"  # "none" | "delta_consult" | "gqa_tdiff"
    use_v0_residual: bool = True
    vault_forcing_prob: float = 0.30
    vault_forcing_mult: float = 4.0
    ring_window: int = 2048

    @property
    def n_heads(self) -> int:
        return self.n_q_heads


def preset_v05_config(
    scale: str = "350m",
    arch: str = "kairos_v05",
    chron_decay: str = "linear",
    arb_mode: str = "none",
    chron_ssmax_mode: str = "static",
    ring_window: int = 2048,
) -> KairosV05Config:
    """Return parameter-matched (`<= 0.05%`), WGMMA-aligned (`d_ff % 16 == 0`) `124M`, `350M`, or `1.2B` GQA config."""
    assert scale in ("124m", "350m", "1.2b", "tiny")
    assert arch in ("kairos_v05", "rope_gqa_v05")
    if scale == "124m":
        # 12:3 GQA (exact 4:1 group ratio matching 16:4!) with d_ff=2416 (%16==0) -> ~123.9M exact parity with v0.4.2!
        d_model, n_q, n_kv, n_layers, base_dff, vocab, rope_b = 768, 12, 3, 12, 2416, 50304, 10000.0
        disc_eps, disc_lam = 0.15, 0.004
    elif scale == "350m":
        d_model, n_q, n_kv, n_layers, base_dff, vocab, rope_b = 1024, 16, 4, 24, 3200, 50304, 500000.0
        disc_eps, disc_lam = 0.20, 0.006
    elif scale == "1.2b":
        d_model, n_q, n_kv, n_layers, base_dff, vocab, rope_b = 2048, 16, 4, 24, 5888, 50304, 500000.0
        disc_eps, disc_lam = 0.20, 0.006
    else:
        d_model, n_q, n_kv, n_layers, base_dff, vocab, rope_b = 512, 8, 2, 4, 1024, 256, 10000.0
        disc_eps, disc_lam = 0.15, 0.004

    ref_cfg = KairosV05Config(
        arch="rope_gqa_v05",
        vocab_size=vocab,
        d_model=d_model,
        n_q_heads=n_q,
        n_kv_heads=n_kv,
        n_layers=n_layers,
        d_ff_per_layer=(base_dff,) * n_layers,
        rope_base=rope_b,
        disc_eps_min=disc_eps,
        disc_lam_min=disc_lam,
        use_v0_residual=True,
        vault_forcing_prob=0.0,
        ring_window=ring_window,
    )
    if arch == "rope_gqa_v05":
        return ref_cfg

    with torch.device("meta"):
        target = KairosV05LM(ref_cfg).count_parameters()
    probe = KairosV05Config(
        arch="kairos_v05",
        vocab_size=vocab,
        d_model=d_model,
        n_q_heads=n_q,
        n_kv_heads=n_kv,
        n_layers=n_layers,
        d_ff_per_layer=(base_dff,) * n_layers,
        rope_base=rope_b,
        disc_eps_min=disc_eps,
        disc_lam_min=disc_lam,
        chron_decay=chron_decay,
        chron_ssmax_mode=chron_ssmax_mode,
        arb_mode=arb_mode,
        use_v0_residual=True,
        vault_forcing_prob=0.30,
        ring_window=ring_window,
    )
    with torch.device("meta"):
        base_p = KairosV05LM(probe).count_parameters()
    step_p = 3 * d_model * 16
    n_steps = int(round((base_p - target) / float(step_p)))
    dffs = [base_dff] * n_layers
    if n_steps != 0:
        sign = -1 if n_steps > 0 else 1
        k = abs(n_steps)
        base_adj, rem = divmod(k, n_layers)
        for i in range(n_layers):
            dffs[i] += sign * 16 * base_adj
        for j in range(rem):
            idx = (j * n_layers) // rem
            dffs[idx] += sign * 16
    assert all(d > 0 and d % 16 == 0 for d in dffs)
    probe.d_ff_per_layer = tuple(dffs)
    return probe


def preset_v05_flagship(scale: str = "350m", ring_window: int = 2048) -> KairosV05Config:
    """Return the empirically promoted `Kairos v0.5` flagship config (`V05K-G5`: linear + `gqa_tdiff` + static tau)."""
    return preset_v05_config(
        scale=scale,
        arch="kairos_v05",
        chron_decay="linear",
        arb_mode="gqa_tdiff",
        chron_ssmax_mode="static",
        ring_window=ring_window,
    )


class KairosV05LM(nn.Module):
    """Kairos v0.5 (`350M` / `1.2B`, `16:4` GQA, `Muon-Kairos`, `Kairos-Serve` `T=1` `CUDAGraph` Decode)."""

    def __init__(self, cfg: KairosV05Config) -> None:
        super().__init__()
        assert cfg.d_model % 16 == 0 and (cfg.d_model // cfg.n_q_heads) % 16 == 0
        assert len(cfg.d_ff_per_layer) == cfg.n_layers
        assert all(d % 16 == 0 for d in cfg.d_ff_per_layer)
        self.cfg = cfg
        self.tok_emb = nn.Embedding(cfg.vocab_size, cfg.d_model)
        nn.init.normal_(self.tok_emb.weight, mean=0.0, std=0.02)
        self.blocks = nn.ModuleList([KairosV05Block(cfg, i) for i in range(cfg.n_layers)])
        self.final_norm = RMSNorm(cfg.d_model)
        self.lm_head = nn.Linear(cfg.d_model, cfg.vocab_size, bias=False)
        self.lm_head.weight = self.tok_emb.weight

        res_std = 0.02 / math.sqrt(2.0 * cfg.n_layers)
        for blk in self.blocks:
            nn.init.normal_(blk.mixer.o_proj.weight, mean=0.0, std=res_std)
            nn.init.normal_(blk.mlp.w_down.weight, mean=0.0, std=res_std)

    def count_parameters(self) -> int:
        seen = set()
        tot = 0
        for p in self.parameters():
            if p.requires_grad and id(p) not in seen:
                seen.add(id(p))
                tot += p.numel()
        return tot

    def serving_memory_bytes(
        self, batch_size: int = 32, seq_len: int = 65536, ring_window: Optional[int] = None
    ) -> Dict[str, float]:
        """Exact `B=32, 64k` serving KV breakdown: full `bf16` vs `Kairos` `bf16` ring vs Hybrid `FP8+BF16` Vault!"""
        H_kv = self.cfg.n_kv_heads
        Dh = self.cfg.d_model // self.cfg.n_q_heads
        W = min(seq_len, ring_window if ring_window is not None else self.cfg.ring_window)
        full_bf16 = self.cfg.n_layers * 2 * batch_size * H_kv * seq_len * Dh * 2

        if self.cfg.arch == "rope_gqa_v05":
            return {
                "full_bf16_gb": round(full_bf16 / 1e9, 3),
                "kairos_bf16_gb": round(full_bf16 / 1e9, 3),
                "kairos_hybrid_fp8_gb": round((full_bf16 * 0.51) / 1e9, 3),
                "compression_bf16_vs_gqa": 1.0,
                "compression_fp8_vs_gqa_bf16": 1.96,
            }

        n_v_layers = self.cfg.n_layers - self.cfg.n_early_layers
        n_ring_heads = self.cfg.n_early_layers * H_kv + n_v_layers * (H_kv - 1)
        vault_bf16 = n_v_layers * 2 * batch_size * 1 * seq_len * Dh * 2
        ring_bf16 = n_ring_heads * 2 * batch_size * W * Dh * 2
        # Hybrid Vault: K = d_c*1B (fp8) + 4*2B (bf16) + 2B (scale); V = Dh*1B (fp8) + 2B (scale)
        bytes_per_vault_tok = (Dh - 4) + 8 + 2 + Dh + 2
        vault_hybrid_fp8 = n_v_layers * batch_size * 1 * seq_len * bytes_per_vault_tok
        ring_hybrid_fp8 = n_ring_heads * batch_size * W * bytes_per_vault_tok
        tot_bf16 = vault_bf16 + ring_bf16
        tot_hybrid_fp8 = vault_hybrid_fp8 + ring_bf16  # keep tiny ring in bf16 for zero ring overhead!
        tot_all_fp8 = vault_hybrid_fp8 + ring_hybrid_fp8
        return {
            "full_gqa_bf16_gb": round(full_bf16 / 1e9, 3),
            "kairos_bf16_gb": round(tot_bf16 / 1e9, 3),
            "kairos_hybrid_fp8_vault_gb": round(tot_hybrid_fp8 / 1e9, 3),
            "kairos_hybrid_fp8_all_gb": round(tot_all_fp8 / 1e9, 3),
            "compression_bf16_vs_gqa": round(full_bf16 / max(1, tot_bf16), 2),
            "compression_fp8_vs_gqa_bf16": round(full_bf16 / max(1, tot_hybrid_fp8), 2),
        }

    def set_vault_mscale(self, enabled: bool, orig_max_len: int = 1024, yarn_apply_mscale: bool = True) -> None:
        for blk in self.blocks:
            blk.mixer.vault_mscale_enabled = enabled
            blk.mixer.orig_max_len = orig_max_len
            blk.mixer.yarn_apply_mscale = yarn_apply_mscale

    def set_head_mute(self, muted_heads: Optional[List[int]], min_layer: int = 2) -> None:
        dev = self.tok_emb.weight.device
        for i, blk in enumerate(self.blocks):
            if muted_heads is None or i < min_layer:
                blk.mixer.head_mute_mask = None
            else:
                m = torch.ones((1, self.cfg.n_q_heads, 1), device=dev, dtype=torch.float32)
                for h in muted_heads:
                    m[0, int(h), 0] = 0.0
                blk.mixer.head_mute_mask = m

    def kv_and_state_bytes(
        self, batch_size: int = 32, seq_len: int = 65536, kv_dtype_bytes: int = 2, ring_window: int = 2048
    ) -> Dict[str, float]:
        return self.serving_memory_bytes(batch_size=batch_size, seq_len=seq_len, ring_window=ring_window)

    def forward(
        self,
        input_ids: torch.Tensor,
        targets: Optional[torch.Tensor] = None,
        return_diagnostics: bool = False,
        vf_prob_override: Optional[float | torch.Tensor] = None,
        logits_positions: Optional[torch.Tensor] = None,
        last_only: bool = False,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor], Optional[List[Dict[str, torch.Tensor]]]]:
        x = self.tok_emb(input_ids)
        vf_mask_bool: Optional[torch.Tensor] = None
        if self.training and self.cfg.arch == "kairos_v05":
            if isinstance(vf_prob_override, torch.Tensor):
                # 0-D tensor path: 0 Dynamo recompiles across WSD VF anneal!
                vf_mask_bool = (
                    torch.rand((input_ids.shape[0], 1, 1), device=input_ids.device, dtype=torch.float32)
                    < vf_prob_override.to(device=input_ids.device, dtype=torch.float32)
                )
            else:
                vf_prob = self.cfg.vault_forcing_prob if vf_prob_override is None else float(vf_prob_override)
                if vf_prob > 0.0:
                    vf_mask_bool = (
                        torch.rand((input_ids.shape[0], 1, 1), device=input_ids.device, dtype=torch.float32) < vf_prob
                    )
        diags: Optional[List[Dict[str, torch.Tensor]]] = [] if return_diagnostics else None
        v_0: Optional[torch.Tensor] = None
        for li, blk in enumerate(self.blocks):
            want_v = bool(self.cfg.use_v0_residual and li == 0)
            x, d, v_out = blk(
                x,
                return_diagnostics=return_diagnostics,
                vf_mask_bool=vf_mask_bool,
                vf_mult=self.cfg.vault_forcing_mult,
                v_0=v_0,
                return_v=want_v,
            )
            if want_v:
                v_0 = v_out
            if diags is not None:
                diags.append(d if d is not None else {})
        if logits_positions is not None:
            x_sel = self.final_norm(x[:, logits_positions, :])
        elif last_only:
            x_sel = self.final_norm(x[:, -1:, :])
        else:
            x_sel = self.final_norm(x)
        logits = self.lm_head(x_sel)
        loss = F.cross_entropy(logits.view(-1, logits.size(-1)), targets.view(-1)) if targets is not None else None
        return logits, loss, diags

    @torch.no_grad()
    def forward_with_softmax_audit(
        self,
        input_ids: torch.Tensor,
        logits_positions: torch.Tensor,
        local_start: int,
        target_start: int,
        audit_mode: str = "intact_exact",
        use_fla: bool = True,
        swa_window: int = 2048,
    ) -> Tuple[torch.Tensor, List[Tuple[int, Dict[str, torch.Tensor]]]]:
        """Full `eval_suite.py` D2a/D2b audit hook for `KairosV05LM`."""
        x = self.tok_emb(input_ids)
        sm_stats: List[Tuple[int, Dict[str, torch.Tensor]]] = []
        v_0: Optional[torch.Tensor] = None
        for li, blk in enumerate(self.blocks):
            want_v = bool(self.cfg.use_v0_residual and li == 0)
            h, st, v_out = blk.mixer.forward_audit(
                blk.norm1(x),
                local_start=local_start,
                target_start=target_start,
                audit_mode=audit_mode,
                swa_window=swa_window,
                v_0=v_0,
                return_v=want_v,
            )
            if want_v:
                v_0 = v_out
            if st is not None:
                sm_stats.append((li, st))
            x = x + h
            x = x + blk.mlp(blk.norm2(x))
        x_sel = self.final_norm(x[:, logits_positions, :])
        return self.lm_head(x_sel), sm_stats

    @torch.no_grad()
    def init_decode_cache(
        self,
        batch_size: int,
        max_vault_len: int,
        device: torch.device | str = "cuda",
        dtype: torch.dtype = torch.bfloat16,
        vault_fp8: bool = False,
    ) -> Dict[str, Any]:
        """Allocate exact `Kairos-Serve` static KV + ring + shift-conv + clock cache for `T=1` & `CUDAGraph` decode."""
        Dh = self.cfg.d_model // self.cfg.n_q_heads
        H_kv = self.cfg.n_kv_heads
        W = min(max_vault_len, self.cfg.ring_window)
        layers: List[Dict[str, Any]] = []
        for blk in self.blocks:
            mx = blk.mixer
            if mx.layer_kind == "rope_gqa":
                layers.append(
                    {
                        "k_full": torch.zeros((batch_size, H_kv, max_vault_len, Dh), device=device, dtype=dtype),
                        "v_full": torch.zeros((batch_size, H_kv, max_vault_len, Dh), device=device, dtype=dtype),
                    }
                )
            elif mx.layer_kind == "kairos_early":
                layers.append(
                    {
                        "k_ring": torch.zeros((batch_size, H_kv, W, Dh), device=device, dtype=dtype),
                        "v_ring": torch.zeros((batch_size, H_kv, W, Dh), device=device, dtype=dtype),
                        "nv_ema": torch.zeros((batch_size, H_kv, mx.clock.d_gate), device=device, dtype=torch.float32),
                        "nv_clock": torch.zeros((batch_size, H_kv), device=device, dtype=torch.float32),
                    }
                )
            else:
                entry: Dict[str, Any] = {
                    "k_ring": torch.zeros((batch_size, H_kv - 1, W, Dh), device=device, dtype=dtype),
                    "v_ring": torch.zeros((batch_size, H_kv - 1, W, Dh), device=device, dtype=dtype),
                    "q_v_hist": torch.zeros((batch_size, 3, mx.n_vault_q * mx.d_c), device=device, dtype=dtype),
                    "k_v_hist": torch.zeros((batch_size, 3, mx.n_vault_kv * mx.d_c), device=device, dtype=dtype),
                    "chron_ema": torch.zeros((batch_size, 1, mx.chron_clock.d_gate), device=device, dtype=torch.float32),
                    "chron_raw_clock": torch.zeros((batch_size, 1), device=device, dtype=torch.float32),
                    "nv_clock": torch.zeros((batch_size, H_kv - 1), device=device, dtype=torch.float32),
                }
                if vault_fp8:
                    entry.update(
                        {
                            # 128-byte aligned FP8 content K (cols d_c..Dh-1 zeroed -> vectorized Hopper loads!)
                            "k_vault_fp8": torch.zeros((batch_size, 1, max_vault_len, Dh), device=device, dtype=torch.float8_e4m3fn),
                            "k_vault_scale": torch.ones((batch_size, 1, max_vault_len, 1), device=device, dtype=torch.bfloat16),
                            "k_vault_tail": torch.zeros((batch_size, 1, max_vault_len, 4), device=device, dtype=torch.bfloat16),
                            "v_vault_fp8": torch.zeros((batch_size, 1, max_vault_len, Dh), device=device, dtype=torch.float8_e4m3fn),
                            "v_vault_scale": torch.ones((batch_size, 1, max_vault_len, 1), device=device, dtype=torch.bfloat16),
                        }
                    )
                else:
                    entry.update(
                        {
                            "k_vault": torch.zeros((batch_size, 1, max_vault_len, Dh), device=device, dtype=dtype),
                            "v_vault": torch.zeros((batch_size, 1, max_vault_len, Dh), device=device, dtype=dtype),
                        }
                    )
                layers.append(entry)
        return {"pos": 0, "layers": layers}

    @torch.no_grad()
    def forward_decode_step(
        self,
        token_ids: torch.Tensor,
        cache: Dict[str, Any],
        pos_tensor: Optional[torch.Tensor] = None,
        fixed_vault_len: Optional[int] = None,
        use_splitk_decode: bool = True,
    ) -> torch.Tensor:
        """Execute ONE `T=1` streaming / `torch.compile` + `CUDAGraph` step (`token_ids`: `(B, 1)` -> logits)."""
        pos_idx = 0 if (pos_tensor is not None and fixed_vault_len is not None) else int(cache["pos"])
        x = self.tok_emb(token_ids)
        v_0: Optional[torch.Tensor] = None
        for li, blk in enumerate(self.blocks):
            want_v = bool(self.cfg.use_v0_residual and li == 0)
            x, v_out = blk.forward_decode_step(
                x,
                cache["layers"][li],
                pos_idx=pos_idx,
                pos_tensor=pos_tensor,
                fixed_vault_len=fixed_vault_len,
                v_0=v_0,
                return_v=want_v,
                use_splitk_decode=use_splitk_decode,
            )
            if want_v:
                v_0 = v_out
        if pos_tensor is None:
            cache["pos"] = pos_idx + 1
        return self.lm_head(self.final_norm(x))
