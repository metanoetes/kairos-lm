"""Kairos-LM 124M 4-Arm Architecture Suite (`PREREG_P0.md`).

All four arms share an identical 12L, d_model=768, n_heads=12, d_head=64, V=50304 weight-tied GPT-2 BPE
SwiGLU backbone (`d_ff % 16 == 0` on every block, `<= 0.02%` total parameter parity):
  1. `kairos_softmax_deepfloor`   — 12L Softmax: L0-L1 Deep-Floored EMA + L2-L11 Deep-Floored Linear
                                    Role-Split Q/K (60+4 Dekker) + QK-Norm + Vault SSMax + Output Gate.
  2. `hybrid3to1_gdn_nope_gated`  — 9L FLA GDN (slow-alpha h=8,9) + 3L Pure NoPE + QK-Norm + SSMax + Output Gate.
  3. `kairos_hybrid3to1`          — 9L FLA GDN (slow-alpha h=8,9) + 3L Kairos Deep-Floored Role-Split Q/K EMA
                                    (60+4 Dekker) + QK-Norm + Vault SSMax + Output Gate.
  4. `kairos_hybrid3to1_so3`      — Arm 3 + half-angle (<2.5 rad) sparse-gated V-only SO(3)+1 on GDN h=8..11.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from .clock_ops import (
    DeepFlooredRoleSplitClock,
    HeadRMSNorm,
    RMSNorm,
    SwiGLU,
    _inv_softplus,
    apply_standard_rope_yarn,
    dekker_60_4_qk_pack,
    run_unmodified_gdn,
)
from .quat_ops import apply_ko_omega, smooth_norm_clamp
from .triton_quat import fast_quat_act_so3, fast_quat_exp_scan

VALID_ARMS = (
    "kairos_softmax_deepfloor",
    "hybrid3to1_gdn_nope_gated",
    "kairos_hybrid3to1",
    "kairos_hybrid3to1_so3",
    "kairos_v02_softmax",
    "softmax_rope_gated",
    "kairos_v02_hybrid3to1",
    "hybrid3to1_gdn_partialrope_gated",
    "kairos_v03_softmax",
    "softmax_rope_gated_ssmax",
    "kairos_v03_hybrid3to1",
)

NO_DECAY_OR_FP32_TOKENS = (
    "norm",
    "bias",
    "eps_logit",
    "spiral_eta",
    "gamma_logit",
    "clock.alpha",
    "u_proj",
    "ssmax_logit",
    "ssmax_log_tau",
    "v_q_conv",
    "v_k_conv",
    "axis_proj",
    "band_mix",
    "so3_gate",
    "consult_gate",
    "lin_gate",
)


def is_no_decay_or_fp32_param(name: str, param: torch.Tensor) -> bool:
    """Unified predicate for zero weight-decay and fp32 checkpoint save/reload hygiene."""
    return param.ndim < 2 or any(tok in name for tok in NO_DECAY_OR_FP32_TOKENS)

_dynamo_disable = getattr(getattr(torch, "_dynamo", None), "disable", lambda fn: fn)


@_dynamo_disable
def _run_gdn_eager(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    log_alpha: torch.Tensor,
    beta: torch.Tensor,
    use_fla: bool,
) -> torch.Tensor:
    return run_unmodified_gdn(q, k, v, log_alpha, beta, use_fla=use_fla)


@_dynamo_disable
def _run_vonly_gauge_gdn_eager(
    q_gd: torch.Tensor,
    k_gd: torch.Tensor,
    v_gd: torch.Tensor,
    log_alpha: torch.Tensor,
    beta: torch.Tensor,
    omega_v: torch.Tensor,
    n_plain: int,
    use_fla: bool,
) -> torch.Tensor:
    """Single-graph-break fused V-only half-angle SO(3)+1 Gauge-GDN wrapping unmodified FLA."""
    g_v = fast_quat_exp_scan(omega_v, half_angle=True)
    v_plain = v_gd[:, :n_plain]
    v_rot = fast_quat_act_so3(g_v, v_gd[:, n_plain:], conj=True)
    y_til = run_unmodified_gdn(
        q_gd,
        k_gd,
        torch.cat([v_plain, v_rot], dim=1),
        log_alpha,
        beta,
        use_fla=use_fla,
    )
    y_v = fast_quat_act_so3(g_v, y_til[:, n_plain:], conj=False)
    return torch.cat([y_til[:, :n_plain], y_v], dim=1)


def _effective_rank_3d(omega: torch.Tensor) -> torch.Tensor:
    """Mean per-chain `(H, B4)` Shannon effective rank of 3D Lie generators in `[1, 3]`."""
    # omega: (B, H, T, B4, 3) -> disable autocast so matmul + eigvalsh always run in exact fp32
    with torch.autocast(device_type=omega.device.type, enabled=False):
        w = omega.detach().float()
        B, H, T, B4, _ = w.shape
        w_ch = w.permute(1, 3, 0, 2, 4).reshape(H * B4, B * T, 3)
        gram = torch.matmul(w_ch.transpose(1, 2), w_ch).float() / max(1, B * T)  # (C, 3, 3)
        eig = torch.linalg.eigvalsh(gram).clamp(min=1e-12)
        p = eig / eig.sum(dim=-1, keepdim=True).clamp(min=1e-12)
        ent = -(p * torch.log(p.clamp(min=1e-12))).sum(dim=-1)
        return torch.exp(ent).mean()


def _sdpa_block_local(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    local_start: int,
) -> torch.Tensor:
    """Exact block-local causal SDPA masking queries `m >= local_start` strictly to keys `[local_start:T]`."""
    T = q.shape[2]
    if local_start <= 0 or local_start >= T:
        return F.scaled_dot_product_attention(q, k, v, is_causal=True)
    out_pre = F.scaled_dot_product_attention(
        q[:, :, :local_start], k[:, :, :local_start], v[:, :, :local_start], is_causal=True
    )
    out_loc = F.scaled_dot_product_attention(
        q[:, :, local_start:], k[:, :, local_start:], v[:, :, local_start:], is_causal=True
    )
    return torch.cat([out_pre, out_loc], dim=2)


def _chunked_exact_sdpa_audit(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    local_start: int,
    target_start: int,
    chunk_q: int = 256,
) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
    """Prefix FA3 + exact fp32 chunked SDPA over `[local_start:T]` collecting per-head distant mass."""
    B, H, T, Dh = q.shape
    device, dtype = q.device, q.dtype
    scale = 1.0 / math.sqrt(float(Dh))

    out_pre = F.scaled_dot_product_attention(
        q[:, :, :local_start], k[:, :, :local_start], v[:, :, :local_start], is_causal=True
    )
    kf = k.float()
    vf = v.float()
    key_idx = torch.arange(T, device=device)

    out_loc = torch.empty((B, H, T - local_start, Dh), device=device, dtype=dtype)
    L_tgt = T - target_start
    dist_mass = torch.zeros((B, H, L_tgt), device=device, dtype=torch.float32)
    max_dist_w = torch.zeros((B, H, L_tgt), device=device, dtype=torch.float32)

    for q0 in range(local_start, T, chunk_q):
        q1 = min(T, q0 + chunk_q)
        qc = q[:, :, q0:q1].float()
        scores = torch.matmul(qc, kf.transpose(-2, -1)) * scale
        q_pos = torch.arange(q0, q1, device=device).view(1, 1, -1, 1)
        scores = scores.masked_fill(key_idx.view(1, 1, 1, -1) > q_pos, float("-inf"))
        probs = torch.softmax(scores, dim=-1)
        out_loc[:, :, q0 - local_start : q1 - local_start] = torch.matmul(probs, vf).to(dtype)

        if q1 > target_start:
            s_lo = max(q0, target_start)
            c_lo, c_hi = s_lo - q0, q1 - q0
            t_lo, t_hi = s_lo - target_start, q1 - target_start
            p_dist = probs[:, :, c_lo:c_hi, :local_start]
            dist_mass[:, :, t_lo:t_hi] = p_dist.sum(dim=-1)
            max_dist_w[:, :, t_lo:t_hi] = p_dist.max(dim=-1).values if local_start > 0 else 0.0

    return torch.cat([out_pre, out_loc], dim=2), {"dist_mass": dist_mass, "max_dist_w": max_dist_w}


class KairosSoftmaxLayer(nn.Module):
    """Softmax attention supporting `kairos_dekker`, `kairos_v02`, `kairos_v03` (`early`/full), & SOTA controls."""

    def __init__(
        self,
        d_model: int = 768,
        n_heads: int = 12,
        mode: str = "kairos_dekker",
        clock_mode: str = "ema",
        rope_base: float = 10000.0,
        d_gate: int = 32,
    ) -> None:
        super().__init__()
        assert mode in (
            "kairos_dekker",
            "kairos_v02",
            "kairos_v03_early",
            "kairos_v03",
            "nope_sota",
            "rope_sota",
            "rope_sota_ssmax",
            "partial_rope_sota",
        )
        assert d_model % n_heads == 0 and (d_model // n_heads) % 16 == 0
        self.d_model = d_model
        self.n_heads = n_heads
        self.d_head = d_model // n_heads
        self.mode = mode
        self.clock_mode = clock_mode
        self.rope_base = rope_base
        self.n_pure_nope = 0
        self.n_chronicle = 0
        if mode in ("kairos_dekker", "kairos_v02"):
            self.n_vault = max(1, n_heads // 4) if n_heads > 1 else 0
        elif mode == "kairos_v03_early":
            self.n_vault = 0
        elif mode == "kairos_v03":
            self.n_vault = max(2, n_heads // 4) if n_heads >= 4 else (1 if n_heads > 1 else 0)
            self.n_chronicle = 1 if self.n_vault >= 2 else 0
            self.n_pure_nope = self.n_vault - self.n_chronicle
        else:
            self.n_vault = n_heads
        self.n_nonvault = n_heads - self.n_vault

        if mode == "kairos_dekker":
            self.d_c = self.d_head - 4
            self.qkv = nn.Linear(d_model, n_heads * (2 * self.d_c + self.d_head), bias=False)
            self.q_norm = HeadRMSNorm(self.d_c)
            self.k_norm = HeadRMSNorm(self.d_c)
            self.clock = DeepFlooredRoleSplitClock(d_model, n_heads, mode=clock_mode, d_gate=d_gate)
            inv_freq = 1.0 / (rope_base ** (torch.arange(0, self.d_c, 2, dtype=torch.float32) / self.d_head))
            self.register_buffer("inv_freq", inv_freq, persistent=False)
            self.ssmax_logit = nn.Parameter(_inv_softplus(torch.full((self.n_vault,), 0.05)))
        elif mode == "kairos_v02":
            # Vault heads (0..n_vault-1): strictly Pure NoPE (full d_head content, 0 rot, 0 decay) + SSMax
            # Non-vault heads (n_vault..H-1): Deep-Floored Kairos Event-Clock + 60+4 Dekker
            self.d_c = self.d_head - 4
            self.vault_qkv = nn.Linear(d_model, self.n_vault * 3 * self.d_head, bias=False)
            self.nv_qkv = nn.Linear(d_model, self.n_nonvault * (2 * self.d_c + self.d_head), bias=False)
            self.q_norm_v = HeadRMSNorm(self.d_head)
            self.k_norm_v = HeadRMSNorm(self.d_head)
            self.q_norm_nv = HeadRMSNorm(self.d_c)
            self.k_norm_nv = HeadRMSNorm(self.d_c)
            self.clock = DeepFlooredRoleSplitClock(
                d_model, self.n_nonvault, mode=clock_mode, d_gate=d_gate, n_vault_override=0
            )
            inv_freq = 1.0 / (rope_base ** (torch.arange(0, self.d_c, 2, dtype=torch.float32) / self.d_head))
            self.register_buffer("inv_freq", inv_freq, persistent=False)
            self.ssmax_logit = nn.Parameter(_inv_softplus(torch.full((self.n_vault,), 0.05)))
        elif mode == "kairos_v03_early":
            # L0-L1: 0 vaults, all H Deep-Floored Kairos heads, single fused WGMMA-aligned QKV (2208 % 16 == 0)
            self.d_c = self.d_head - 4
            self.d_q_total = n_heads * self.d_c
            self.qkv = nn.Linear(d_model, 2 * self.d_q_total + n_heads * self.d_head, bias=False)
            self.q_norm = HeadRMSNorm(self.d_c)
            self.k_norm = HeadRMSNorm(self.d_c)
            self.clock = DeepFlooredRoleSplitClock(
                d_model, n_heads, mode=clock_mode, d_gate=d_gate, n_vault_override=0
            )
            inv_freq = 1.0 / (rope_base ** (torch.arange(0, self.d_c, 2, dtype=torch.float32) / self.d_head))
            self.register_buffer("inv_freq", inv_freq, persistent=False)
        elif mode == "kairos_v03":
            # L2-L11 (or L3,7,11): 2 Pure-NoPE Global Vaults + 1 Zero-RoPE Chronicle Vault + 9 Deep-Floor Rulers
            # Single fused WGMMA-aligned QKV (2*728 + 768 = 2224 % 16 == 0), contiguous V, ShortConv1d(4) on Vault Q/K
            self.d_c = self.d_head - 4
            self.n_dekker = self.n_chronicle + self.n_nonvault
            self.d_q_nope = self.n_pure_nope * self.d_head
            self.d_q_chron = self.n_chronicle * self.d_c
            self.d_q_vault = self.d_q_nope + self.d_q_chron
            self.d_q_nv = self.n_nonvault * self.d_c
            self.d_q_total = self.d_q_vault + self.d_q_nv
            self.qkv = nn.Linear(d_model, 2 * self.d_q_total + n_heads * self.d_head, bias=False)
            self.v_q_conv = nn.Conv1d(
                self.d_q_vault, self.d_q_vault, kernel_size=4, padding=3, groups=self.d_q_vault, bias=True
            )
            self.v_k_conv = nn.Conv1d(
                self.d_q_vault, self.d_q_vault, kernel_size=4, padding=3, groups=self.d_q_vault, bias=True
            )
            nn.init.normal_(self.v_q_conv.weight, mean=0.0, std=0.02)
            nn.init.zeros_(self.v_q_conv.bias)
            nn.init.normal_(self.v_k_conv.weight, mean=0.0, std=0.02)
            nn.init.zeros_(self.v_k_conv.bias)
            self.q_norm_v = HeadRMSNorm(self.d_head)
            self.k_norm_v = HeadRMSNorm(self.d_head)
            self.q_norm_chron = HeadRMSNorm(self.d_c)
            self.k_norm_chron = HeadRMSNorm(self.d_c)
            self.q_norm_nv = HeadRMSNorm(self.d_c)
            self.k_norm_nv = HeadRMSNorm(self.d_c)
            self.clock = DeepFlooredRoleSplitClock(
                d_model,
                self.n_dekker,
                mode=clock_mode,
                d_gate=d_gate,
                n_vault_override=0,
                n_chronicle=self.n_chronicle,
            )
            inv_freq = 1.0 / (rope_base ** (torch.arange(0, self.d_c, 2, dtype=torch.float32) / self.d_head))
            self.register_buffer("inv_freq", inv_freq, persistent=False)
            rot_mask = torch.ones((1, self.n_dekker, 1), dtype=torch.float32)
            if self.n_chronicle > 0:
                rot_mask[:, : self.n_chronicle, :] = 0.0
            self.register_buffer("dekker_rot_mask", rot_mask, persistent=False)
            self.ssmax_logit = nn.Parameter(_inv_softplus(torch.full((self.n_vault,), 0.18)))
            self.ssmax_log_tau = nn.Parameter(torch.zeros(self.n_vault))
        elif mode in ("rope_sota", "rope_sota_ssmax"):
            self.d_c = self.d_head
            self.qkv = nn.Linear(d_model, 3 * d_model, bias=False)
            self.q_norm = HeadRMSNorm(self.d_head)
            self.k_norm = HeadRMSNorm(self.d_head)
            inv_freq = 1.0 / (rope_base ** (torch.arange(0, self.d_head, 2, dtype=torch.float32) / self.d_head))
            self.register_buffer("inv_freq", inv_freq, persistent=False)
            if mode == "rope_sota_ssmax":
                self.ssmax_logit = nn.Parameter(_inv_softplus(torch.full((n_heads,), 0.18)))
                self.ssmax_log_tau = nn.Parameter(torch.zeros(n_heads))
        elif mode == "partial_rope_sota":
            # Qwen3-Next style: 25% Partial RoPE (d_rot = d_head // 4 = 16) + 75% NoPE (48) + QK-Norm + SSMax
            self.d_c = self.d_head
            self.d_rot = max(2, (self.d_head // 4) // 2 * 2)
            self.qkv = nn.Linear(d_model, 3 * d_model, bias=False)
            self.q_norm = HeadRMSNorm(self.d_head)
            self.k_norm = HeadRMSNorm(self.d_head)
            inv_freq = 1.0 / (rope_base ** (torch.arange(0, self.d_rot, 2, dtype=torch.float32) / self.d_rot))
            self.register_buffer("inv_freq", inv_freq, persistent=False)
            self.ssmax_logit = nn.Parameter(_inv_softplus(torch.full((n_heads,), 0.05)))
        else:  # nope_sota
            self.d_c = self.d_head
            self.qkv = nn.Linear(d_model, 3 * d_model, bias=False)
            self.q_norm = HeadRMSNorm(self.d_head)
            self.k_norm = HeadRMSNorm(self.d_head)
            self.ssmax_logit = nn.Parameter(_inv_softplus(torch.full((n_heads,), 0.05)))

        # Qiu et al. (NeurIPS 2025 Oral) query-conditioned per-head output consult gate (zero T+1 sink overhead)
        self.consult_gate = nn.Linear(d_model, n_heads, bias=True)
        nn.init.normal_(self.consult_gate.weight, mean=0.0, std=0.02 / math.sqrt(d_model))
        nn.init.constant_(self.consult_gate.bias, 2.0)

        self.o_proj = nn.Linear(d_model, d_model, bias=False)
        self.vault_mscale_enabled: bool = False
        self.orig_max_len: int = 1024

    def _apply(self, *args, **kwargs):
        ret = super()._apply(*args, **kwargs)
        if hasattr(self, "inv_freq") and self.inv_freq is not None:
            self.inv_freq = self.inv_freq.to(dtype=torch.float32)
        if hasattr(self, "dekker_rot_mask") and self.dekker_rot_mask is not None:
            self.dekker_rot_mask = self.dekker_rot_mask.to(dtype=torch.float32)
        return ret

    def _build_ssmax(self, T: int, device: torch.device) -> torch.Tensor:
        s = F.softplus(self.ssmax_logit.float()).view(1, -1, 1, 1)
        pos = torch.arange(T, device=device, dtype=torch.float32).view(1, 1, T, 1)
        if hasattr(self, "ssmax_log_tau"):
            tau = torch.exp(self.ssmax_log_tau.float().clamp(-2.0, 2.5)).view(1, -1, 1, 1)
            return tau * (1.0 + s * torch.log1p(pos / 16.0))
        return 1.0 + s * torch.log1p(pos / 64.0)

    def _prep_qkv(
        self,
        x_norm: torch.Tensor,
        return_diagnostics: bool = False,
        vf_scale: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, Optional[Dict[str, torch.Tensor]]]:
        B, T, _ = x_norm.shape
        H, Dh = self.n_heads, self.d_head
        diag: Optional[Dict[str, torch.Tensor]] = {} if return_diagnostics else None

        if self.mode == "kairos_dekker":
            qkv = self.qkv(x_norm).view(B, T, H, 2 * self.d_c + Dh)
            q_c = self.q_norm(qkv[..., : self.d_c].transpose(1, 2))
            k_c = self.k_norm(qkv[..., self.d_c : 2 * self.d_c].transpose(1, 2))
            v = qkv[..., 2 * self.d_c :].transpose(1, 2)
            g, clock, lambdas = self.clock(x_norm)
            ssmax = self._build_ssmax(T, x_norm.device)
            q_full, k_full, v_full = dekker_60_4_qk_pack(
                q_c,
                k_c,
                v,
                clock,
                lambdas,
                self.inv_freq,
                vault_ssmax=ssmax,
                n_vault=self.n_vault,
                vault_mscale=self.vault_mscale_enabled,
                orig_max_len=self.orig_max_len,
            )
            if diag is not None:
                diag["g_vault_mean"] = g[:, : self.n_vault].mean().detach()
                diag["g_nonvault_mean"] = g[:, self.n_vault :].mean().detach()
                diag["g_nonvault_min"] = g[:, self.n_vault :].min().detach()
                diag["eps_nonvault_min"] = self.clock.get_epsilons()[self.n_vault :].min().detach()
                diag["lam_vault_mean"] = lambdas[: self.n_vault].mean().detach()
                diag["lam_nonvault_min"] = lambdas[self.n_vault :].min().detach()
                diag["ssmax_s_mean"] = F.softplus(self.ssmax_logit.float()).mean().detach()
            return q_full, k_full, v_full, diag

        if self.mode == "kairos_v02":
            # 1. Pure-NoPE Vault heads (0..n_vault-1): full Dh content, 0 rotation, 0 decay
            vq, vk, vv = self.vault_qkv(x_norm).view(B, T, 3, self.n_vault, Dh).permute(2, 0, 3, 1, 4).unbind(dim=0)
            vq = self.q_norm_v(vq)
            vk = self.k_norm_v(vk)
            ssmax = self._build_ssmax(T, x_norm.device)
            if self.vault_mscale_enabled and T > self.orig_max_len:
                pos = torch.arange(1, T + 1, device=x_norm.device, dtype=torch.float32)
                extra = torch.where(
                    pos > float(self.orig_max_len),
                    torch.sqrt(torch.log(pos.clamp(min=2.0)) / math.log(float(self.orig_max_len))),
                    torch.ones_like(pos),
                ).view(1, 1, T, 1)
                ssmax = ssmax * extra
            vq = (vq.float() * ssmax).to(vv.dtype)
            vk = vk.to(vv.dtype)

            # 2. Deep-Floored Kairos Non-Vault heads (n_vault..H-1): 60+4 Dekker, strict eps>=0.15, lam>=0.004
            nv_qkv = self.nv_qkv(x_norm).view(B, T, self.n_nonvault, 2 * self.d_c + Dh)
            nv_qc = self.q_norm_nv(nv_qkv[..., : self.d_c].transpose(1, 2))
            nv_kc = self.k_norm_nv(nv_qkv[..., self.d_c : 2 * self.d_c].transpose(1, 2))
            nv_v = nv_qkv[..., 2 * self.d_c :].transpose(1, 2)
            g_nv, clock_nv, lam_nv = self.clock(x_norm)
            nv_q, nv_k, nv_v = dekker_60_4_qk_pack(
                nv_qc, nv_kc, nv_v, clock_nv, lam_nv, self.inv_freq, vault_ssmax=None, n_vault=0, vault_mscale=False
            )
            q_full = torch.cat([vq, nv_q], dim=1).contiguous()
            k_full = torch.cat([vk, nv_k], dim=1).contiguous()
            v_full = torch.cat([vv, nv_v], dim=1).contiguous()
            if diag is not None:
                diag["g_nonvault_mean"] = g_nv.mean().detach()
                diag["g_nonvault_min"] = g_nv.min().detach()
                diag["eps_nonvault_min"] = self.clock.get_epsilons().min().detach()
                diag["lam_nonvault_min"] = lam_nv.min().detach()
                diag["ssmax_s_mean"] = F.softplus(self.ssmax_logit.float()).mean().detach()
            return q_full, k_full, v_full, diag

        if self.mode == "kairos_v03_early":
            qkv = self.qkv(x_norm)
            dq = self.d_q_total
            q_c = self.q_norm(qkv[..., :dq].view(B, T, H, self.d_c).transpose(1, 2))
            k_c = self.k_norm(qkv[..., dq : 2 * dq].view(B, T, H, self.d_c).transpose(1, 2))
            v = qkv[..., 2 * dq :].view(B, T, H, Dh).transpose(1, 2)
            g_nv, clock_nv, lam_nv = self.clock(x_norm)
            lam_eff = lam_nv.view(1, H, 1) * vf_scale if (self.training and vf_scale is not None) else lam_nv
            q_full, k_full, v_full = dekker_60_4_qk_pack(
                q_c, k_c, v, clock_nv, lam_eff, self.inv_freq, vault_ssmax=None, n_vault=0, vault_mscale=False
            )
            if diag is not None:
                diag["g_nonvault_mean"] = g_nv.mean().detach()
                diag["g_nonvault_min"] = g_nv.min().detach()
                diag["eps_nonvault_min"] = self.clock.get_epsilons().min().detach()
                diag["lam_nonvault_min"] = lam_nv.min().detach()
            return q_full, k_full, v_full, diag

        if self.mode == "kairos_v03":
            qkv = self.qkv(x_norm)
            dq_v, dq_tot = self.d_q_vault, self.d_q_total
            q_vault_raw = qkv[..., :dq_v]
            q_nv_raw = qkv[..., dq_v:dq_tot]
            k_vault_raw = qkv[..., dq_tot : dq_tot + dq_v]
            k_nv_raw = qkv[..., dq_tot + dq_v : 2 * dq_tot]
            v_full = qkv[..., 2 * dq_tot :].view(B, T, H, Dh).transpose(1, 2).contiguous()

            # Causal residual ShortConv1d(k=4) on Vault Q & K BEFORE QK-RMSNorm
            q_v_ctx = q_vault_raw + F.silu(self.v_q_conv(q_vault_raw.transpose(1, 2))[..., :T].transpose(1, 2))
            k_v_ctx = k_vault_raw + F.silu(self.v_k_conv(k_vault_raw.transpose(1, 2))[..., :T].transpose(1, 2))

            # Split Vault Q/K into Pure-NoPE (h=0..n_pure_nope-1) and Chronicle (h=n_pure_nope..n_vault-1)
            dq_n = self.d_q_nope
            vq = self.q_norm_v(q_v_ctx[..., :dq_n].view(B, T, self.n_pure_nope, Dh).transpose(1, 2))
            vk = self.k_norm_v(k_v_ctx[..., :dq_n].view(B, T, self.n_pure_nope, Dh).transpose(1, 2))

            ssmax = self._build_ssmax(T, x_norm.device)
            if self.vault_mscale_enabled and T > self.orig_max_len:
                pos = torch.arange(1, T + 1, device=x_norm.device, dtype=torch.float32)
                extra = torch.where(
                    pos > float(self.orig_max_len),
                    torch.sqrt(torch.log(pos.clamp(min=2.0)) / math.log(float(self.orig_max_len))),
                    torch.ones_like(pos),
                ).view(1, 1, T, 1)
                ssmax = ssmax * extra

            vq = (vq.float() * ssmax[:, : self.n_pure_nope]).to(v_full.dtype)
            vk = vk.to(v_full.dtype)

            # Dekker heads: [Chronicle (Zero-RoPE, slow-decay, SSMax on 0:60), Non-Vault (Deep-Floor RoPE+Dekker)]
            nv_qc = self.q_norm_nv(q_nv_raw.view(B, T, self.n_nonvault, self.d_c).transpose(1, 2))
            nv_kc = self.k_norm_nv(k_nv_raw.view(B, T, self.n_nonvault, self.d_c).transpose(1, 2))
            if self.n_chronicle > 0:
                ch_qc = self.q_norm_chron(q_v_ctx[..., dq_n:].view(B, T, self.n_chronicle, self.d_c).transpose(1, 2))
                ch_kc = self.k_norm_chron(k_v_ctx[..., dq_n:].view(B, T, self.n_chronicle, self.d_c).transpose(1, 2))
                dk_qc = torch.cat([ch_qc, nv_qc], dim=1)
                dk_kc = torch.cat([ch_kc, nv_kc], dim=1)
                ssmax_chron = ssmax[:, self.n_pure_nope :]
            else:
                dk_qc, dk_kc = nv_qc, nv_kc
                ssmax_chron = None

            g_dk, clock_dk, lam_dk = self.clock(x_norm)
            if self.training and vf_scale is not None:
                lam_b = lam_dk.view(1, self.n_dekker, 1)
                if self.n_chronicle > 0:
                    vf_mask = torch.cat(
                        [
                            torch.ones((B, self.n_chronicle, 1), device=lam_b.device, dtype=torch.float32),
                            vf_scale.expand(B, self.n_nonvault, 1),
                        ],
                        dim=1,
                    )
                else:
                    vf_mask = vf_scale.expand(B, self.n_nonvault, 1)
                lam_eff = lam_b * vf_mask
            else:
                lam_eff = lam_dk

            dk_q, dk_k, _ = dekker_60_4_qk_pack(
                dk_qc,
                dk_kc,
                v_full[:, self.n_pure_nope :],
                clock_dk,
                lam_eff,
                self.inv_freq,
                vault_ssmax=ssmax_chron,
                n_vault=self.n_chronicle,
                vault_mscale=False,
                rot_mask_f32=self.dekker_rot_mask,
            )
            q_full = torch.cat([vq, dk_q], dim=1).contiguous()
            k_full = torch.cat([vk, dk_k], dim=1).contiguous()
            if diag is not None:
                if self.n_chronicle > 0:
                    diag["g_chron_mean"] = g_dk[:, : self.n_chronicle].mean().detach()
                    diag["lam_chron_mean"] = lam_dk[: self.n_chronicle].mean().detach()
                diag["g_nonvault_mean"] = g_dk[:, self.n_chronicle :].mean().detach()
                diag["g_nonvault_min"] = g_dk[:, self.n_chronicle :].min().detach()
                diag["eps_nonvault_min"] = self.clock.get_epsilons()[self.n_chronicle :].min().detach()
                diag["lam_nonvault_min"] = lam_dk[self.n_chronicle :].min().detach()
                diag["ssmax_s_mean"] = F.softplus(self.ssmax_logit.float()).mean().detach()
                diag["ssmax_tau_mean"] = torch.exp(self.ssmax_log_tau.float().clamp(-2.0, 2.5)).mean().detach()
            return q_full, k_full, v_full, diag

        if self.mode in ("rope_sota", "rope_sota_ssmax"):
            q, k, v = self.qkv(x_norm).view(B, T, 3, H, Dh).permute(2, 0, 3, 1, 4).unbind(dim=0)
            q = self.q_norm(q)
            k = self.k_norm(k)
            q, k = apply_standard_rope_yarn(
                q,
                k,
                self.inv_freq,
                use_yarn=self.vault_mscale_enabled,
                orig_max_len=self.orig_max_len,
                rope_base=self.rope_base,
            )
            if self.mode == "rope_sota_ssmax":
                ssmax = self._build_ssmax(T, x_norm.device)
                q = (q.float() * ssmax).to(v.dtype)
                if diag is not None:
                    diag["ssmax_s_mean"] = F.softplus(self.ssmax_logit.float()).mean().detach()
                    diag["ssmax_tau_mean"] = torch.exp(self.ssmax_log_tau.float().clamp(-2.0, 2.5)).mean().detach()
            return q.contiguous(), k.contiguous(), v.contiguous(), diag

        if self.mode == "partial_rope_sota":
            q, k, v = self.qkv(x_norm).view(B, T, 3, H, Dh).permute(2, 0, 3, 1, 4).unbind(dim=0)
            q = self.q_norm(q)
            k = self.k_norm(k)
            dr = self.d_rot
            q_rot, k_rot = apply_standard_rope_yarn(
                q[..., :dr],
                k[..., :dr],
                self.inv_freq,
                use_yarn=self.vault_mscale_enabled,
                orig_max_len=self.orig_max_len,
                rope_base=self.rope_base,
                apply_mscale=False,
            )
            ssmax = self._build_ssmax(T, x_norm.device)
            q_nope = (q[..., dr:].float() * ssmax).to(q.dtype)
            if self.vault_mscale_enabled and T > self.orig_max_len:
                pos = torch.arange(1, T + 1, device=x_norm.device, dtype=torch.float32)
                extra = torch.where(
                    pos > float(self.orig_max_len),
                    torch.sqrt(torch.log(pos.clamp(min=2.0)) / math.log(float(self.orig_max_len))),
                    torch.ones_like(pos),
                ).view(1, 1, T, 1)
                q_rot = (q_rot.float() * extra).to(q.dtype)
                q_nope = (q_nope.float() * extra).to(q.dtype)
            q_full = torch.cat([q_rot, q_nope], dim=-1).contiguous()
            k_full = torch.cat([k_rot, k[..., dr:]], dim=-1).contiguous()
            if diag is not None:
                diag["ssmax_s_mean"] = F.softplus(self.ssmax_logit.float()).mean().detach()
            return q_full, k_full, v.contiguous(), diag

        # nope_sota
        q, k, v = self.qkv(x_norm).view(B, T, 3, H, Dh).permute(2, 0, 3, 1, 4).unbind(dim=0)
        q = self.q_norm(q)
        k = self.k_norm(k)
        ssmax = self._build_ssmax(T, x_norm.device)
        if self.vault_mscale_enabled and T > self.orig_max_len:
            pos = torch.arange(1, T + 1, device=x_norm.device, dtype=torch.float32)
            extra = torch.where(
                pos > float(self.orig_max_len),
                torch.sqrt(torch.log(pos.clamp(min=2.0)) / math.log(float(self.orig_max_len))),
                torch.ones_like(pos),
            ).view(1, 1, T, 1)
            ssmax = ssmax * extra
        q = (q.float() * ssmax).to(q.dtype)
        if diag is not None:
            diag["ssmax_s_mean"] = F.softplus(self.ssmax_logit.float()).mean().detach()
        return q.contiguous(), k.contiguous(), v.contiguous(), diag

    def forward(
        self,
        x_norm: torch.Tensor,
        use_fla: bool = True,
        return_diagnostics: bool = False,
        vf_scale: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, Optional[Dict[str, torch.Tensor]]]:
        B, T, D = x_norm.shape
        q, k, v, diag = self._prep_qkv(x_norm, return_diagnostics=return_diagnostics, vf_scale=vf_scale)
        attn_out = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        rho = torch.sigmoid(self.consult_gate(x_norm).float()).transpose(1, 2)  # (B, H, T)
        attn_out = attn_out * rho.to(attn_out.dtype).unsqueeze(-1)
        if diag is not None:
            diag["consult_rho_mean"] = rho.mean().detach()
        merged = attn_out.transpose(1, 2).contiguous().view(B, T, D)
        return self.o_proj(merged), diag

    @torch.no_grad()
    def forward_audit(
        self,
        x_norm: torch.Tensor,
        local_start: int,
        target_start: int,
        audit_mode: str = "intact_exact",
    ) -> Tuple[torch.Tensor, Optional[Dict[str, torch.Tensor]]]:
        """Head-selective masking (`mask_all_heads`, `mask_vault_only`, `mask_nonvault_only`) or `intact_exact` D2a."""
        B, T, D = x_norm.shape
        q, k, v, _ = self._prep_qkv(x_norm, return_diagnostics=False)
        nv = (
            self.n_vault
            if self.mode in ("kairos_dekker", "kairos_v02", "kairos_v03", "kairos_v03_early")
            else min(3, self.n_heads)
        )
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
        else:
            raise ValueError(f"Unknown audit_mode={audit_mode!r}")

        rho = torch.sigmoid(self.consult_gate(x_norm).float()).transpose(1, 2)
        attn_out = attn_out * rho.to(attn_out.dtype).unsqueeze(-1)
        merged = attn_out.transpose(1, 2).contiguous().view(B, T, D)
        return self.o_proj(merged), stats


class KairosGDNLayer(nn.Module):
    """Unmodified FLA Gated DeltaNet layer with optional half-angle sparse-gated V-only SO(3)+1."""

    def __init__(
        self,
        d_model: int = 768,
        n_heads: int = 12,
        use_so3_vonly: bool = False,
        n_so3_heads: int = 4,
        n_basis: int = 2,
    ) -> None:
        super().__init__()
        assert d_model % n_heads == 0 and (d_model // n_heads) % 16 == 0
        self.d_model = d_model
        self.n_heads = n_heads
        self.d_head = d_model // n_heads
        self.n_blocks = self.d_head // 4
        self.use_so3_vonly = use_so3_vonly
        self.n_so3 = n_so3_heads if use_so3_vonly else 0
        self.n_plain = n_heads - self.n_so3
        self.n_basis = n_basis

        # Identical slow-alpha protection on heads h=8,9 across ALL 3:1 hybrid arms!
        self.slow_start = max(0, n_heads - 4)
        self.slow_end = min(n_heads, self.slow_start + 2)

        self.qkv = nn.Linear(d_model, 3 * d_model, bias=False)
        self.q_conv = nn.Conv1d(d_model, d_model, kernel_size=4, padding=3, groups=d_model)
        self.k_conv = nn.Conv1d(d_model, d_model, kernel_size=4, padding=3, groups=d_model)
        self.v_conv = nn.Conv1d(d_model, d_model, kernel_size=4, padding=3, groups=d_model)

        self.alpha_proj = nn.Linear(d_model, n_heads, bias=True)
        nn.init.normal_(self.alpha_proj.weight, 0.0, 0.02)
        nn.init.constant_(self.alpha_proj.bias, 3.0)

        self.beta_proj = nn.Linear(d_model, n_heads, bias=True)
        nn.init.normal_(self.beta_proj.weight, 0.0, 0.02)
        nn.init.constant_(self.beta_proj.bias, 0.0)

        self.out_norm = HeadRMSNorm(self.d_head)
        self.o_proj = nn.Linear(d_model, d_model, bias=False)

        self.ko_mode: Optional[str] = None
        self.ko_axis: Optional[torch.Tensor] = None

        if use_so3_vonly:
            self.axis_proj = nn.Linear(d_model, self.n_so3 * n_basis * 3, bias=False)
            nn.init.normal_(self.axis_proj.weight, 0.0, 0.02 / math.sqrt(d_model))
            freqs = torch.logspace(math.log10(0.15), math.log10(1.0), steps=self.n_blocks)
            mix_init = torch.zeros(self.n_so3, self.n_blocks, n_basis)
            mix_init[:, :, 0] = freqs.unsqueeze(0)
            if n_basis >= 2:
                mix_init[:, :, 1] = freqs.flip(0).unsqueeze(0) * 0.5
            self.band_mix = nn.Parameter(mix_init)
            # Sparse gate initialized quiet (sigmoid(-2.0) ~= 0.119) so flat prose stays undisturbed
            self.so3_gate = nn.Linear(d_model, self.n_so3, bias=True)
            nn.init.normal_(self.so3_gate.weight, 0.0, 0.02 / math.sqrt(d_model))
            nn.init.constant_(self.so3_gate.bias, -2.0)

    def _compute_log_alpha(self, x_norm: torch.Tensor) -> torch.Tensor:
        logits = self.alpha_proj(x_norm).float().transpose(1, 2)
        log_alpha = F.logsigmoid(logits)
        s0, s1 = self.slow_start, self.slow_end
        a_slow = 0.998 + 0.002 * torch.sigmoid(logits[:, s0:s1])
        log_a_slow = torch.log(a_slow.clamp(min=1e-6, max=1.0))
        return torch.cat([log_alpha[:, :s0], log_a_slow, log_alpha[:, s1:]], dim=1)

    def _compute_omega_v(self, x_norm: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        B, T, _ = x_norm.shape
        basis = self.axis_proj(x_norm).view(B, T, self.n_so3, self.n_basis, 3).permute(0, 2, 1, 3, 4)
        raw = torch.einsum("nhtkc,hbk->nhtbc", basis.float(), self.band_mix.float())
        g_sparse = torch.sigmoid(self.so3_gate(x_norm).float()).transpose(1, 2)  # (B, n_so3, T)
        bounded = g_sparse.unsqueeze(-1).unsqueeze(-1) * smooth_norm_clamp(raw, max_norm=2.5)
        omega = apply_ko_omega(bounded.to(x_norm.dtype), self.ko_mode, self.ko_axis)
        return omega, g_sparse

    def forward(
        self,
        x_norm: torch.Tensor,
        use_fla: bool = True,
        return_diagnostics: bool = False,
        vf_scale: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, Optional[Dict[str, torch.Tensor]]]:
        B, T, D = x_norm.shape
        H, Dh = self.n_heads, self.d_head
        diag: Optional[Dict[str, torch.Tensor]] = {} if return_diagnostics else None

        q_flat, k_flat, v_flat = self.qkv(x_norm).chunk(3, dim=-1)
        q_c = self.q_conv(q_flat.transpose(1, 2))[..., :T].view(B, H, Dh, T).transpose(2, 3)
        k_c = self.k_conv(k_flat.transpose(1, 2))[..., :T].view(B, H, Dh, T).transpose(2, 3)
        v_gd = self.v_conv(v_flat.transpose(1, 2))[..., :T].view(B, H, Dh, T).transpose(2, 3)
        q_gd = F.normalize(F.silu(q_c), p=2.0, dim=-1, eps=1e-6)
        k_gd = F.normalize(F.silu(k_c), p=2.0, dim=-1, eps=1e-6)

        log_alpha = self._compute_log_alpha(x_norm)
        beta = 2.0 * torch.sigmoid(self.beta_proj(x_norm)).transpose(1, 2)

        if self.use_so3_vonly:
            omega_v, g_sparse = self._compute_omega_v(x_norm)
            attn_out = _run_vonly_gauge_gdn_eager(
                q_gd, k_gd, v_gd, log_alpha, beta, omega_v, self.n_plain, use_fla=use_fla
            )
            if diag is not None:
                wn = torch.linalg.norm(omega_v.float(), dim=-1)
                diag["omega_norm_mean"] = wn.mean().detach()
                diag["omega_norm_max"] = wn.max().detach()
                diag["so3_gate_mean"] = g_sparse.mean().detach()
                diag["eff_rank_omega"] = _effective_rank_3d(omega_v)
                diag["omega_raw"] = omega_v.detach()
        else:
            attn_out = _run_gdn_eager(q_gd, k_gd, v_gd, log_alpha, beta, use_fla=use_fla)

        if diag is not None:
            alpha = torch.exp(log_alpha)
            diag["alpha_mean"] = alpha.mean().detach()
            diag["alpha_min"] = alpha.min().detach()
            diag["beta_mean"] = beta.mean().detach()

        attn_out = self.out_norm(attn_out)
        merged = attn_out.transpose(1, 2).contiguous().view(B, T, D)
        return self.o_proj(merged), diag


class KairosBlock(nn.Module):
    def __init__(
        self,
        d_model: int,
        n_heads: int,
        d_ff: int,
        layer_type: str,  # "gdn" | "gdn_so3" | "kairos_ema" | "kairos_linear" | "nope_sota"
        rope_base: float = 10000.0,
        d_gate: int = 32,
    ) -> None:
        super().__init__()
        self.layer_type = layer_type
        self.is_softmax = layer_type in (
            "kairos_ema",
            "kairos_linear",
            "kairos_v02_ema",
            "kairos_v02_linear",
            "kairos_v03_early_ema",
            "kairos_v03_linear",
            "nope_sota",
            "rope_sota",
            "rope_sota_ssmax",
            "partial_rope_sota",
        )
        self.norm1 = RMSNorm(d_model)
        if layer_type == "gdn":
            self.mixer: nn.Module = KairosGDNLayer(d_model=d_model, n_heads=n_heads, use_so3_vonly=False)
        elif layer_type == "gdn_so3":
            self.mixer = KairosGDNLayer(d_model=d_model, n_heads=n_heads, use_so3_vonly=True)
        elif layer_type == "kairos_ema":
            self.mixer = KairosSoftmaxLayer(
                d_model=d_model, n_heads=n_heads, mode="kairos_dekker", clock_mode="ema", rope_base=rope_base, d_gate=d_gate
            )
        elif layer_type == "kairos_linear":
            self.mixer = KairosSoftmaxLayer(
                d_model=d_model, n_heads=n_heads, mode="kairos_dekker", clock_mode="linear", rope_base=rope_base, d_gate=d_gate
            )
        elif layer_type == "kairos_v02_ema":
            self.mixer = KairosSoftmaxLayer(
                d_model=d_model, n_heads=n_heads, mode="kairos_v02", clock_mode="ema", rope_base=rope_base, d_gate=d_gate
            )
        elif layer_type == "kairos_v02_linear":
            self.mixer = KairosSoftmaxLayer(
                d_model=d_model, n_heads=n_heads, mode="kairos_v02", clock_mode="linear", rope_base=rope_base, d_gate=d_gate
            )
        elif layer_type == "kairos_v03_early_ema":
            self.mixer = KairosSoftmaxLayer(
                d_model=d_model, n_heads=n_heads, mode="kairos_v03_early", clock_mode="ema", rope_base=rope_base, d_gate=d_gate
            )
        elif layer_type == "kairos_v03_linear":
            self.mixer = KairosSoftmaxLayer(
                d_model=d_model, n_heads=n_heads, mode="kairos_v03", clock_mode="linear", rope_base=rope_base, d_gate=d_gate
            )
        elif layer_type in ("nope_sota", "rope_sota", "rope_sota_ssmax", "partial_rope_sota"):
            self.mixer = KairosSoftmaxLayer(
                d_model=d_model, n_heads=n_heads, mode=layer_type, rope_base=rope_base, d_gate=d_gate
            )
        else:
            raise ValueError(f"Unknown layer_type={layer_type!r}")
        self.norm2 = RMSNorm(d_model)
        self.mlp = SwiGLU(d_model=d_model, d_ff=d_ff)

    def forward(
        self,
        x: torch.Tensor,
        use_fla: bool = True,
        return_diagnostics: bool = False,
        vf_scale: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, Optional[Dict[str, torch.Tensor]]]:
        h, diag = self.mixer(self.norm1(x), use_fla=use_fla, return_diagnostics=return_diagnostics, vf_scale=vf_scale)
        x = x + h
        x = x + self.mlp(self.norm2(x))
        return x, diag


@dataclass
class KairosConfig:
    arm: str = "kairos_hybrid3to1"
    vocab_size: int = 50304
    d_model: int = 768
    n_heads: int = 12
    n_layers: int = 12
    d_ff_per_layer: Tuple[int, ...] = (2048,) * 12
    rope_base: float = 10000.0
    d_gate: int = 32
    vault_forcing_prob: float = 0.0
    vault_forcing_mult: float = 4.0


def _layer_schedule(arm: str, n_layers: int) -> List[str]:
    if arm == "kairos_softmax_deepfloor":
        return [("kairos_ema" if i < 2 else "kairos_linear") for i in range(n_layers)]
    if arm == "kairos_v02_softmax":
        return [("kairos_v02_ema" if i < 2 else "kairos_v02_linear") for i in range(n_layers)]
    if arm == "kairos_v03_softmax":
        n_early = min(2, max(1, n_layers - 1)) if n_layers >= 2 else 0
        return [("kairos_v03_early_ema" if i < n_early else "kairos_v03_linear") for i in range(n_layers)]
    if arm == "softmax_rope_gated":
        return ["rope_sota"] * n_layers
    if arm == "softmax_rope_gated_ssmax":
        return ["rope_sota_ssmax"] * n_layers
    softmax_set = {i for i in range(n_layers) if (i + 1) % 4 == 0}
    if not softmax_set:
        softmax_set = {n_layers - 1}
    if arm == "hybrid3to1_gdn_nope_gated":
        return [("nope_sota" if i in softmax_set else "gdn") for i in range(n_layers)]
    if arm == "hybrid3to1_gdn_partialrope_gated":
        return [("partial_rope_sota" if i in softmax_set else "gdn") for i in range(n_layers)]
    if arm == "kairos_hybrid3to1":
        return [("kairos_ema" if i in softmax_set else "gdn") for i in range(n_layers)]
    if arm == "kairos_v02_hybrid3to1":
        return [("kairos_v02_ema" if i in softmax_set else "gdn") for i in range(n_layers)]
    if arm == "kairos_v03_hybrid3to1":
        return [("kairos_v03_linear" if i in softmax_set else "gdn") for i in range(n_layers)]
    if arm == "kairos_hybrid3to1_so3":
        return [("kairos_ema" if i in softmax_set else "gdn_so3") for i in range(n_layers)]
    raise ValueError(f"Unknown arm={arm!r}; valid: {VALID_ARMS}")


def compute_matched_layer_dffs(
    arm: str,
    target_params: int,
    vocab_size: int = 50304,
    d_model: int = 768,
    n_heads: int = 12,
    n_layers: int = 12,
    base_d_ff: int = 2048,
    d_gate: int = 32,
) -> Tuple[int, ...]:
    """Compute per-layer `d_ff` (`% 16 == 0`) matching `target_params` within <= 18,432 params (<= 0.015%)."""
    probe_cfg = KairosConfig(
        arm=arm,
        vocab_size=vocab_size,
        d_model=d_model,
        n_heads=n_heads,
        n_layers=n_layers,
        d_ff_per_layer=(base_d_ff,) * n_layers,
        d_gate=d_gate,
    )
    base_params = KairosLM(probe_cfg).count_parameters()
    step_params = 3 * d_model * 16  # 36,864 params per 16-width SwiGLU step on one layer
    diff = base_params - target_params
    n_steps = int(round(diff / float(step_params)))
    dffs = [base_d_ff] * n_layers
    if n_steps != 0:
        sign = -1 if n_steps > 0 else 1
        k = abs(n_steps)
        base_adj, rem = divmod(k, n_layers)
        for i in range(n_layers):
            dffs[i] += sign * 16 * base_adj
        if rem > 0:
            # Spread remaining -16/+16 steps evenly across layers
            for j in range(rem):
                idx = (j * n_layers) // rem
                dffs[idx] += sign * 16
    assert all(d > 0 and d % 16 == 0 for d in dffs)
    return tuple(dffs)


_TARGET_124M_PARAMS: Optional[int] = None


def default_config(arm: str, n_layers: int = 12, d_model: int = 768, n_heads: int = 12, base_d_ff: int = 2048) -> KairosConfig:
    """Return strictly parameter-matched (`<= 0.015%`), WGMMA-aligned (`d_ff % 16 == 0`) config for `arm`."""
    assert arm in VALID_ARMS, f"Unknown arm={arm!r}; valid: {VALID_ARMS}"
    global _TARGET_124M_PARAMS
    if n_layers == 12 and d_model == 768 and n_heads == 12 and base_d_ff == 2048:
        if _TARGET_124M_PARAMS is None:
            ref = KairosLM(
                KairosConfig(
                    arm="hybrid3to1_gdn_nope_gated",
                    vocab_size=50304,
                    d_model=768,
                    n_heads=12,
                    n_layers=12,
                    d_ff_per_layer=(2048,) * 12,
                )
            )
            _TARGET_124M_PARAMS = ref.count_parameters()
        target = _TARGET_124M_PARAMS
    else:
        ref = KairosLM(
            KairosConfig(
                arm="hybrid3to1_gdn_nope_gated",
                vocab_size=50304,
                d_model=d_model,
                n_heads=n_heads,
                n_layers=n_layers,
                d_ff_per_layer=(base_d_ff,) * n_layers,
            )
        )
        target = ref.count_parameters()
    dffs = compute_matched_layer_dffs(
        arm=arm, target_params=target, vocab_size=50304, d_model=d_model, n_heads=n_heads, n_layers=n_layers, base_d_ff=base_d_ff
    )
    vf_prob = 0.30 if arm in ("kairos_v03_softmax", "kairos_v03_hybrid3to1") else 0.0
    return KairosConfig(
        arm=arm,
        vocab_size=50304,
        d_model=d_model,
        n_heads=n_heads,
        n_layers=n_layers,
        d_ff_per_layer=dffs,
        vault_forcing_prob=vf_prob,
        vault_forcing_mult=4.0,
    )


class KairosLM(nn.Module):
    """Kairos-LM: 124M+ hybrid and full-softmax event-clock language model."""

    def __init__(self, cfg: KairosConfig) -> None:
        super().__init__()
        assert cfg.arm in VALID_ARMS
        assert cfg.d_model % 16 == 0 and (cfg.d_model // cfg.n_heads) % 16 == 0
        assert len(cfg.d_ff_per_layer) == cfg.n_layers
        assert all(d % 16 == 0 for d in cfg.d_ff_per_layer)

        self.cfg = cfg
        self.arm = cfg.arm
        self.tok_emb = nn.Embedding(cfg.vocab_size, cfg.d_model)
        nn.init.normal_(self.tok_emb.weight, mean=0.0, std=0.02)

        sched = _layer_schedule(cfg.arm, cfg.n_layers)
        self.layer_types = tuple(sched)
        self.blocks = nn.ModuleList(
            [
                KairosBlock(
                    d_model=cfg.d_model,
                    n_heads=cfg.n_heads,
                    d_ff=cfg.d_ff_per_layer[i],
                    layer_type=sched[i],
                    rope_base=cfg.rope_base,
                    d_gate=cfg.d_gate,
                )
                for i in range(cfg.n_layers)
            ]
        )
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

    def set_vault_mscale(self, enabled: bool, orig_max_len: int = 1024) -> None:
        for blk in self.blocks:
            if blk.is_softmax:
                blk.mixer.vault_mscale_enabled = enabled
                blk.mixer.orig_max_len = orig_max_len

    def set_knockout(self, ko_mode: Optional[str], ko_axes: Optional[Sequence[Optional[torch.Tensor]]] = None) -> None:
        for i, blk in enumerate(self.blocks):
            if not blk.is_softmax:
                blk.mixer.ko_mode = ko_mode
                blk.mixer.ko_axis = ko_axes[i] if (ko_axes is not None and i < len(ko_axes)) else None

    def kv_and_state_bytes(
        self, batch_size: int = 32, seq_len: int = 65536, kv_dtype_bytes: int = 2, ring_window: int = 2048
    ) -> Dict[str, Any]:
        """Exact serving state footprint (full KV AND lossless W=2048 non-vault ring-buffer KV + fp32 GDN)."""
        H = self.cfg.n_heads
        Dh = self.cfg.d_model // H
        n_sm = sum(1 for blk in self.blocks if blk.is_softmax)
        n_gdn = self.cfg.n_layers - n_sm
        kv_bytes = n_sm * 2 * batch_size * H * seq_len * Dh * kv_dtype_bytes
        gdn_m_bytes = n_gdn * batch_size * H * Dh * Dh * 4  # production fp32 recurrent state
        conv_bytes = n_gdn * 3 * batch_size * self.cfg.d_model * 4 * 2

        ring_kv_bytes = 0
        vault_conv_bytes = 0
        eff_ring = min(seq_len, ring_window)
        for blk in self.blocks:
            if not blk.is_softmax:
                continue
            m = blk.mixer
            if m.mode in ("kairos_dekker", "kairos_v02", "kairos_v03", "kairos_v03_early"):
                n_v = m.n_vault
                n_nv = H - n_v
                ring_kv_bytes += 2 * batch_size * (n_v * seq_len + n_nv * eff_ring) * Dh * kv_dtype_bytes
                if m.mode == "kairos_v03":
                    vault_conv_bytes += 2 * batch_size * m.d_q_vault * 3 * kv_dtype_bytes
            else:
                ring_kv_bytes += 2 * batch_size * H * seq_len * Dh * kv_dtype_bytes

        total = kv_bytes + gdn_m_bytes + conv_bytes + vault_conv_bytes
        ring_total = ring_kv_bytes + gdn_m_bytes + conv_bytes + vault_conv_bytes
        return {
            "n_softmax_layers": n_sm,
            "n_gdn_layers": n_gdn,
            "kv_gb": round(kv_bytes / 1e9, 4),
            "gdn_fp32_state_gb": round((gdn_m_bytes + conv_bytes) / 1e9, 4),
            "total_gb": round(total / 1e9, 4),
            "ring2048_kv_gb": round(ring_kv_bytes / 1e9, 4),
            "ring2048_total_gb": round(ring_total / 1e9, 4),
        }

    def build_param_groups(self, weight_decay: float = 0.1) -> List[Dict[str, Any]]:
        decay, no_decay = [], []
        seen = set()
        for name, p in self.named_parameters():
            if not p.requires_grad or id(p) in seen:
                continue
            seen.add(id(p))
            if is_no_decay_or_fp32_param(name, p):
                no_decay.append(p)
            else:
                decay.append(p)
        return [{"params": decay, "weight_decay": weight_decay}, {"params": no_decay, "weight_decay": 0.0}]

    def forward(
        self,
        input_ids: torch.Tensor,
        targets: Optional[torch.Tensor] = None,
        use_fla: bool = True,
        return_diagnostics: bool = False,
        logits_positions: Optional[torch.Tensor] = None,
        last_only: bool = False,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor], Optional[List[Dict[str, torch.Tensor]]]]:
        x = self.tok_emb(input_ids)
        vf_scale: Optional[torch.Tensor] = None
        if self.training and self.cfg.vault_forcing_prob > 0.0:
            m = (
                torch.rand((input_ids.shape[0], 1, 1), device=input_ids.device, dtype=torch.float32)
                < self.cfg.vault_forcing_prob
            ).float()
            vf_scale = 1.0 + (self.cfg.vault_forcing_mult - 1.0) * m

        diags: Optional[List[Dict[str, torch.Tensor]]] = [] if return_diagnostics else None
        for blk in self.blocks:
            x, d = blk(x, use_fla=use_fla, return_diagnostics=return_diagnostics, vf_scale=vf_scale)
            if diags is not None:
                diags.append(d if d is not None else {})
        if logits_positions is not None:
            x_sel = self.final_norm(x[:, logits_positions, :])
        elif last_only:
            x_sel = self.final_norm(x[:, -1:, :])
        else:
            x_sel = self.final_norm(x)
        logits = self.lm_head(x_sel)
        loss = None
        if targets is not None:
            loss = F.cross_entropy(logits.view(-1, logits.size(-1)), targets.view(-1))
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
    ) -> Tuple[torch.Tensor, List[Tuple[int, Dict[str, torch.Tensor]]]]:
        """Run softmax-layer audit (`intact_exact`, `mask_all_heads`, `mask_vault_only`, `mask_nonvault_only`).

        For hybrid arms, linear GDN layers run normally while softmax layers run under `audit_mode`
        (for `mask_all_heads` pure local comparison, linear GDN layers run strictly on `[local_start:T]`
        when `audit_mode == "truncate_local"` — handled cleanly at the evaluator level!).
        """
        x = self.tok_emb(input_ids)
        sm_stats: List[Tuple[int, Dict[str, torch.Tensor]]] = []
        for li, blk in enumerate(self.blocks):
            if blk.is_softmax:
                h, st = blk.mixer.forward_audit(
                    blk.norm1(x), local_start=local_start, target_start=target_start, audit_mode=audit_mode
                )
                if st is not None:
                    sm_stats.append((li, st))
            else:
                h, _ = blk.mixer(blk.norm1(x), use_fla=use_fla, return_diagnostics=False)
            x = x + h
            x = x + blk.mlp(blk.norm2(x))
        x_sel = self.final_norm(x[:, logits_positions, :])
        return self.lm_head(x_sel), sm_stats
