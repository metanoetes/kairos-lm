"""Core Event-Clock, 14-Bit Dekker Packing, Normalization, & Unmodified FLA Ops for `kairos-lm`.

Key invariants enforced by construction:
1. Strictly causal O(T) chunked EMA scan (0.000000 future-token leak) with H100 bf16 TensorCore fast path.
2. Deep-floored role-split clocks across EVERY softmax layer (`L0..L_max`):
   - Vault heads (`0..n_vault-1`): hard zero floor `eps_h == 0`, `lam_min == 0`.
   - Discourse heads (`n_vault..H-n_ruler-1`): strict floor `eps_h >= 0.15`, `lam_h >= 0.004`.
   - Syntactic rulers (`H-n_ruler..H-1`): strict floor `eps_h >= 0.50`, `lam_h >= 0.015`.
3. 14-bit Dekker double-`bf16` Q/K-only (`d_c = d_head - 4`, `4` tail dims) packing with exact `1.0x`
   straight-through gradients and untouched tail channels under `QK-RMSNorm` & vault `SSMax`.
4. 100% unmodified `fla.ops.gated_delta_rule.chunk_gated_delta_rule` on CUDA with exact CPU/fp64 fallback.
"""

from __future__ import annotations

import math
from typing import Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from .quat_ops import gated_deltanet_recurrence

try:
    from fla.ops.gated_delta_rule import chunk_gated_delta_rule as _fla_chunk_gdn

    HAS_FLA = True
except Exception:
    _fla_chunk_gdn = None
    HAS_FLA = False


class RMSNorm(nn.Module):
    """Standard fp32-accumulated RMSNorm."""

    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        rms = torch.rsqrt(x.float().pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return (x.float() * rms).to(x.dtype) * self.weight


class HeadRMSNorm(nn.Module):
    """Per-head fp32-accumulated RMSNorm (for QK-Norm and GDN output stabilization)."""

    def __init__(self, d_head: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(d_head))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        rms = torch.rsqrt(x.float().pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return (x.float() * rms).to(x.dtype) * self.weight


class SwiGLU(nn.Module):
    """TensorCore-aligned SwiGLU MLP (`d_ff % 16 == 0`)."""

    def __init__(self, d_model: int, d_ff: int) -> None:
        super().__init__()
        assert d_model % 16 == 0 and d_ff % 16 == 0, f"WGMMA alignment violated: d_model={d_model}, d_ff={d_ff}"
        self.d_model = d_model
        self.d_ff = d_ff
        self.w_gate_up = nn.Linear(d_model, 2 * d_ff, bias=False)
        self.w_down = nn.Linear(d_ff, d_model, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        gate, up = self.w_gate_up(x).chunk(2, dim=-1)
        return self.w_down(F.silu(gate) * up)


def run_unmodified_gdn(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    log_alpha: torch.Tensor,
    beta: torch.Tensor,
    use_fla: bool = True,
    return_final_state: bool = False,
) -> torch.Tensor | Tuple[torch.Tensor, torch.Tensor]:
    """Run 100% unmodified `fla.ops.gated_delta_rule.chunk_gated_delta_rule` on CUDA (PyTorch ref on CPU)."""
    if use_fla and HAS_FLA and q.is_cuda and q.dtype in (torch.bfloat16, torch.float16, torch.float32):
        orig_dtype = q.dtype
        work_dtype = torch.bfloat16 if orig_dtype == torch.float32 else orig_dtype
        qf = q.transpose(1, 2).contiguous().to(work_dtype)
        kf = k.transpose(1, 2).contiguous().to(work_dtype)
        vf = v.transpose(1, 2).contiguous().to(work_dtype)
        gf = log_alpha.transpose(1, 2).contiguous().float()
        bf = beta.transpose(1, 2).contiguous().to(work_dtype)
        o_fla, st = _fla_chunk_gdn(
            q=qf,
            k=kf,
            v=vf,
            g=gf,
            beta=bf,
            scale=1.0,
            output_final_state=return_final_state,
        )
        out = o_fla.transpose(1, 2).contiguous().to(orig_dtype)
        if return_final_state:
            return out, st.transpose(-1, -2).contiguous().to(orig_dtype)
        return out

    return gated_deltanet_recurrence(
        q, k, v, torch.exp(log_alpha.float()), beta, return_final_state=return_final_state
    )


def chunked_ema_prev_scan(
    u: torch.Tensor,
    gamma: torch.Tensor,
    chunk_size: int = 128,
    fast_bf16_intra: bool = False,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Strictly causal O(T) two-level parallel EMA scan returning `(S_{t-1}, S_{T-1})`.

    Recurrence:
        S_{-1} = 0,
        S_t = gamma * S_{t-1} + (1 - gamma) * u_t.
    Returns:
        s_prev: `(B, H, T, D)` containing `S_{t-1}` at index `t` (`0.000000` future leak).
        last_state: `(B, H, D)` containing exact `S_{T-1}`.
    """
    B, H, T, D = u.shape
    g = gamma.float().reshape(1, H, 1, 1).clamp(1e-7, 1.0 - 1e-7)
    log_g = torch.log(g)

    if T <= chunk_size:
        t_idx = torch.arange(T, device=u.device, dtype=torch.float32)
        dt = (t_idx.view(T, 1) - 1.0 - t_idx.view(1, T)).view(1, 1, T, T)
        lower = (t_idx.view(T, 1) > t_idx.view(1, T)).view(1, 1, T, T)
        w = torch.where(
            lower,
            (1.0 - g) * torch.exp(log_g * dt.clamp(min=0.0)),
            torch.zeros((1, H, T, T), device=u.device, dtype=torch.float32),
        )
        u_f = u.float()
        s_prev = torch.matmul(w, u_f)
        last_state = g.squeeze(2) * s_prev[:, :, -1, :] + (1.0 - g.squeeze(2)) * u_f[:, :, -1, :]
        return s_prev, last_state

    C = chunk_size
    n_chunks = (T + C - 1) // C
    T_pad = n_chunks * C
    use_bf16 = bool(fast_bf16_intra and u.is_cuda)
    work_dtype = torch.bfloat16 if use_bf16 else torch.float32

    u_work = u.to(work_dtype)
    if T_pad > T:
        u_work = F.pad(u_work, (0, 0, 0, T_pad - T), value=0.0)
    u_chunks = u_work.view(B, H, n_chunks, C, D)

    j_idx = torch.arange(C, device=u.device, dtype=torch.float32)
    g_5d = g.view(1, H, 1, 1, 1)
    log_g_5d = log_g.view(1, H, 1, 1, 1)

    # 1. Intra-chunk end state via (1 x C) GEMM
    w_end = ((1.0 - g_5d) * torch.exp(log_g_5d * (C - 1.0 - j_idx).view(1, 1, 1, 1, C))).to(work_dtype)
    local_end = torch.matmul(w_end, u_chunks).squeeze(3).float()  # (B, H, Nc, D) fp32

    # 2. Exact fp32 inter-chunk scan across Nc chunks
    c_idx = torch.arange(n_chunks, device=u.device, dtype=torch.float32)
    c_dt = (c_idx.view(n_chunks, 1) - 1.0 - c_idx.view(1, n_chunks)).view(1, 1, n_chunks, n_chunks)
    c_lower = (c_idx.view(n_chunks, 1) > c_idx.view(1, n_chunks)).view(1, 1, n_chunks, n_chunks)
    w_inter = torch.where(
        c_lower,
        torch.exp((log_g * float(C)) * c_dt.clamp(min=0.0)),
        torch.zeros((1, H, n_chunks, n_chunks), device=u.device, dtype=torch.float32),
    )
    h_enter = torch.matmul(w_inter, local_end)  # (B, H, Nc, D) fp32

    # 3. Intra-chunk strict-lower GEMM + decayed chunk-entry state
    dt_intra = (j_idx.view(C, 1) - 1.0 - j_idx.view(1, C)).view(1, 1, 1, C, C)
    lower_intra = (j_idx.view(C, 1) > j_idx.view(1, C)).view(1, 1, 1, C, C)
    w_strict = torch.where(
        lower_intra,
        (1.0 - g_5d) * torch.exp(log_g_5d * dt_intra.clamp(min=0.0)),
        torch.zeros((1, H, 1, C, C), device=u.device, dtype=torch.float32),
    ).to(work_dtype)
    intra_prev = torch.matmul(w_strict, u_chunks).float()  # (B, H, Nc, C, D)
    decay_j = torch.exp(log_g_5d * j_idx.view(1, 1, 1, C, 1))
    s_prev_pad = intra_prev + decay_j * h_enter.unsqueeze(3)
    s_prev = s_prev_pad.reshape(B, H, T_pad, D)[:, :, :T, :].contiguous()
    last_state = g.squeeze(2) * s_prev[:, :, -1, :] + (1.0 - g.squeeze(2)) * u.float()[:, :, -1, :]
    return s_prev, last_state


def _inv_sigmoid(y: torch.Tensor) -> torch.Tensor:
    yc = y.clamp(1e-4, 1.0 - 1e-4)
    return torch.log(yc / (1.0 - yc))


def _inv_softplus(y: torch.Tensor) -> torch.Tensor:
    yc = y.clamp(min=1e-5)
    return torch.log(torch.expm1(yc))


class DeepFlooredRoleSplitClock(nn.Module):
    """Role-split event clock with mathematically enforced anti-shadow-vault floors across ALL layers.

    Head partition (e.g. `H = 12`):
      - `0 .. n_vault - 1` (`3` heads): Vault (`eps == 0.0`, `lam_min == 0.0`).
      - `n_vault .. H - n_ruler - 1` (`7` heads): Discourse (`eps >= 0.15`, `lam >= 0.004`).
      - `H - n_ruler .. H - 1` (`2` heads): Syntactic rulers (`eps >= 0.50`, `lam >= 0.015`).

    Supports `mode="ema"` (causal cosine-novelty EMA clock) and `mode="linear"` (1-float linear clock).
    """

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        mode: str = "ema",
        d_gate: int = 32,
        max_gamma: float = 0.95,
        disc_eps_min: float = 0.15,
        ruler_eps_min: float = 0.50,
        disc_lam_min: float = 0.004,
        ruler_lam_min: float = 0.015,
        n_vault_override: Optional[int] = None,
        n_chronicle: int = 0,
        chronicle_lam_min: float = 0.0002,
        chronicle_lam_init: float = 0.0008,
    ) -> None:
        super().__init__()
        if mode not in ("ema", "linear"):
            raise ValueError(f"Unknown DeepFlooredRoleSplitClock mode: {mode!r}")
        self.d_model = d_model
        self.n_heads = n_heads
        self.mode = mode
        self.d_gate = d_gate
        self.max_gamma = max_gamma

        if n_vault_override is not None:
            self.n_vault = int(n_vault_override)
        else:
            self.n_vault = max(1, n_heads // 4) if n_heads > 1 else 0
        self.n_chronicle = int(n_chronicle)
        self.n_free_eps = self.n_vault + self.n_chronicle
        assert self.n_free_eps <= n_heads
        rem = n_heads - self.n_free_eps
        self.n_ruler = min(2, rem) if rem > 1 else rem
        self.n_disc = max(0, rem - self.n_ruler)

        # Build strict floor & lambda-min buffers
        eps_min_parts = []
        lam_min_parts = []
        eps_init_floored = []
        lam_init_parts = []

        if self.n_vault > 0:
            eps_min_parts.append(torch.zeros(self.n_vault, dtype=torch.float32))
            lam_min_parts.append(torch.zeros(self.n_vault, dtype=torch.float32))
            lam_init_parts.append(
                torch.logspace(math.log10(0.0005), math.log10(0.0012), steps=self.n_vault)
                if self.n_vault > 1
                else torch.tensor([0.0008])
            )
        if self.n_chronicle > 0:
            eps_min_parts.append(torch.zeros(self.n_chronicle, dtype=torch.float32))
            lam_min_parts.append(torch.full((self.n_chronicle,), chronicle_lam_min, dtype=torch.float32))
            lam_init_parts.append(torch.full((self.n_chronicle,), chronicle_lam_init, dtype=torch.float32))
        if self.n_disc > 0:
            eps_min_parts.append(torch.full((self.n_disc,), disc_eps_min, dtype=torch.float32))
            lam_min_parts.append(torch.full((self.n_disc,), disc_lam_min, dtype=torch.float32))
            eps_init_floored.append(
                torch.logspace(math.log10(disc_eps_min + 0.03), math.log10(0.42), steps=self.n_disc)
                if self.n_disc > 1
                else torch.tensor([disc_eps_min + 0.08])
            )
            lam_init_parts.append(
                torch.logspace(math.log10(disc_lam_min + 0.002), math.log10(0.025), steps=self.n_disc)
                if self.n_disc > 1
                else torch.tensor([disc_lam_min + 0.006])
            )
        if self.n_ruler > 0:
            eps_min_parts.append(torch.full((self.n_ruler,), ruler_eps_min, dtype=torch.float32))
            lam_min_parts.append(torch.full((self.n_ruler,), ruler_lam_min, dtype=torch.float32))
            eps_init_floored.append(
                torch.linspace(max(ruler_eps_min + 0.12, 0.65), 0.85, steps=self.n_ruler)
                if self.n_ruler > 1
                else torch.tensor([0.85])
            )
            lam_init_parts.append(
                torch.linspace(max(ruler_lam_min + 0.020, 0.035), 0.060, steps=self.n_ruler)
                if self.n_ruler > 1
                else torch.tensor([0.050])
            )

        eps_min_vec = torch.cat(eps_min_parts, dim=0)
        lam_min_vec = torch.cat(lam_min_parts, dim=0)
        lam_init_vec = torch.cat(lam_init_parts, dim=0)

        self.register_buffer("eps_min", eps_min_vec, persistent=False)
        self.register_buffer("lam_min", lam_min_vec, persistent=False)

        n_floored = self.n_disc + self.n_ruler
        if n_floored > 0:
            e_init = torch.cat(eps_init_floored, dim=0)
            e_min_f = eps_min_vec[self.n_free_eps :]
            frac = (e_init - e_min_f) / (1.0 - e_min_f).clamp(min=1e-4)
            self.eps_logit = nn.Parameter(_inv_sigmoid(frac))
        else:
            self.register_parameter("eps_logit", None)

        self.spiral_eta = nn.Parameter(_inv_softplus((lam_init_vec - lam_min_vec).clamp(min=1e-4)))

        if mode == "ema":
            self.u_proj = nn.Linear(d_model, n_heads * d_gate, bias=False)
            init_gammas = (
                torch.linspace(max_gamma * 0.95, 0.18, steps=n_heads)
                if n_heads > 1
                else torch.tensor([0.70])
            )
            self.gamma_logit = nn.Parameter(_inv_sigmoid(init_gammas / max_gamma))
            target_kappa = math.atanh(0.65)
            self.alpha = nn.Parameter(torch.full((n_heads,), math.log(math.exp(target_kappa) - 1.0)))
        else:
            self.lin_gate = nn.Linear(d_model, n_heads, bias=True)
            nn.init.normal_(self.lin_gate.weight, mean=0.0, std=0.02 / math.sqrt(d_model))
            with torch.no_grad():
                b_parts = []
                if self.n_vault > 0:
                    b_parts.append(torch.full((self.n_vault,), -1.5))
                if self.n_chronicle > 0:
                    b_parts.append(torch.full((self.n_chronicle,), -0.8))
                if self.n_disc > 0:
                    b_parts.append(torch.linspace(-0.3, 0.3, steps=self.n_disc))
                if self.n_ruler > 0:
                    b_parts.append(torch.full((self.n_ruler,), 0.5))
                self.lin_gate.bias.copy_(torch.cat(b_parts, dim=0))

    def _apply(self, *args, **kwargs):
        ret = super()._apply(*args, **kwargs)
        self.eps_min = self.eps_min.to(dtype=torch.float32)
        self.lam_min = self.lam_min.to(dtype=torch.float32)
        return ret

    def get_epsilons(self) -> torch.Tensor:
        if self.eps_logit is None:
            return torch.zeros(self.n_heads, device=self.eps_min.device, dtype=torch.float32)
        e_min_f = self.eps_min[self.n_free_eps :]
        floored = e_min_f + (1.0 - e_min_f) * torch.sigmoid(self.eps_logit.float())
        if self.n_free_eps > 0:
            zeros = torch.zeros(self.n_free_eps, device=floored.device, dtype=torch.float32)
            return torch.cat([zeros, floored], dim=0)
        return floored

    def get_lambdas(self) -> torch.Tensor:
        return self.lam_min + F.softplus(self.spiral_eta.float())

    def get_gammas(self) -> Optional[torch.Tensor]:
        if self.mode != "ema":
            return None
        return self.max_gamma * torch.sigmoid(self.gamma_logit.float())

    def forward(self, x_norm: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return `(g_f32, clock_f32, lambdas_f32)` with shapes `(B, H, T)`, `(B, H, T)`, `(H,)`."""
        B, T, _ = x_norm.shape
        H = self.n_heads
        eps = self.get_epsilons().view(1, H, 1)
        lambdas = self.get_lambdas()

        if self.mode == "ema":
            u = self.u_proj(x_norm).view(B, T, H, self.d_gate).transpose(1, 2)
            u_f = F.normalize(u.float(), p=2.0, dim=-1, eps=1e-8)
            gammas = self.get_gammas()
            assert gammas is not None
            use_bf16_tc = bool(x_norm.is_cuda and (x_norm.dtype == torch.bfloat16 or torch.is_autocast_enabled()))
            s_prev, _ = chunked_ema_prev_scan(u_f, gammas, chunk_size=128, fast_bf16_intra=use_bf16_tc)
            s_prev_norm = s_prev * torch.rsqrt(s_prev.pow(2).sum(dim=-1, keepdim=True) + 1e-6)
            novelty = (1.0 - (u_f * s_prev_norm).sum(dim=-1)).clamp(min=0.0, max=2.0)
            kappa = F.softplus(self.alpha.float()).view(1, H, 1)
            raw_g = torch.tanh(kappa * novelty)
        else:
            raw_g = torch.sigmoid(self.lin_gate(x_norm).float()).transpose(1, 2)

        g = eps + (1.0 - eps) * raw_g
        clock = torch.cumsum(g, dim=-1)
        return g, clock, lambdas


def apply_clock_rotary_f32(
    x: torch.Tensor,
    clock_f32: torch.Tensor,
    inv_freq_f32: torch.Tensor,
) -> torch.Tensor:
    """Apply fp32 rotary phase `clock * inv_freq` to content tensor `x` of shape `(B, H, T, d_c)`."""
    P = x.shape[-1] // 2
    angles = clock_f32.unsqueeze(-1) * inv_freq_f32[:P].view(1, 1, 1, P)
    cos_p = torch.cos(angles)
    sin_p = torch.sin(angles)
    xf = x.float()
    x0 = xf[..., 0::2]
    x1 = xf[..., 1::2]
    y0 = x0 * cos_p - x1 * sin_p
    y1 = x0 * sin_p + x1 * cos_p
    return torch.stack([y0, y1], dim=-1).flatten(-2)


_S_BF16_CACHE: dict[int, float] = {
    32: float(torch.tensor(32.0 ** 0.25, dtype=torch.bfloat16).item()),
    64: float(torch.tensor(64.0 ** 0.25, dtype=torch.bfloat16).item()),
    128: float(torch.tensor(128.0 ** 0.25, dtype=torch.bfloat16).item()),
    256: float(torch.tensor(256.0 ** 0.25, dtype=torch.bfloat16).item()),
}


def dekker_60_4_qk_pack(
    q_c: torch.Tensor,
    k_c: torch.Tensor,
    v_full: torch.Tensor,
    clock_f32: torch.Tensor,
    lambdas_f32: torch.Tensor,
    inv_freq_f32: torch.Tensor,
    vault_ssmax: Optional[torch.Tensor] = None,
    n_vault: int = 3,
    vault_mscale: bool = False,
    orig_max_len: int = 1024,
    rot_mask_f32: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Pack rotated content `(q_c, k_c)` + 14-bit Dekker tail `[d_head-4:d_head]` for unmodified FlashAttention.

    `q_c` and `k_c` have shape `(B, H, T, d_head - 4)` (already `QK-RMSNorm`'d).
    `v_full` has shape `(B, H, T, d_head)`.
    `lambdas_f32` has shape `(H,)` or `(B, H, 1)` (supporting per-sequence Vault-Forcing).
    `rot_mask_f32` (optional `(1, H, 1)`) sets `0.0` on Zero-RoPE Chronicle heads and `1.0` on rotated heads.
    Exact dot-product identity:
        `<q_tail_m, k_tail_n> / sqrt(d_head) == -lambda_h * (C_{m,h} - C_{n,h})`
    with 14-bit double-`bf16` forward precision and exact `1.0x` autograd derivative wrt `z_full`.
    """
    B, H, T, d_c = q_c.shape
    d_head = v_full.shape[-1]
    assert d_head - d_c == 4
    out_dtype = v_full.dtype

    scale_q = math.sqrt(float(d_head) / float(d_c))
    clock_rot = clock_f32 if rot_mask_f32 is None else (clock_f32 * rot_mask_f32)
    q_rot = apply_clock_rotary_f32(q_c, clock_rot, inv_freq_f32) * scale_q
    k_rot = apply_clock_rotary_f32(k_c, clock_rot, inv_freq_f32)

    if n_vault > 0 and (vault_ssmax is not None or (vault_mscale and T > orig_max_len)):
        mult = torch.ones((1, n_vault, T, 1), device=q_rot.device, dtype=torch.float32)
        if vault_ssmax is not None:
            mult = mult * vault_ssmax
        if vault_mscale and T > orig_max_len:
            pos = torch.arange(T, device=q_rot.device, dtype=torch.float32).view(1, 1, T, 1)
            scales = ((pos + 1.0) / float(orig_max_len)).clamp(min=1.0)
            mult = mult * (1.0 + 0.1 * torch.log(scales)).pow(2)
        q_rot = torch.cat([q_rot[:, :n_vault] * mult, q_rot[:, n_vault:]], dim=1)

    s_bf16 = _S_BF16_CACHE.get(d_head)
    if s_bf16 is None:
        s_bf16 = float(torch.tensor(float(d_head) ** 0.25, dtype=torch.bfloat16).item())
        _S_BF16_CACHE[d_head] = s_bf16
    z_scale = math.sqrt(float(d_head)) / s_bf16
    lam_b = lambdas_f32.view(1, H, 1) if lambdas_f32.ndim == 1 else lambdas_f32
    z_full = (lam_b * clock_f32) * z_scale

    if out_dtype == torch.bfloat16:
        z_hi = z_full.detach().to(torch.bfloat16)
        z_lo = (z_full - z_hi.float()).to(torch.bfloat16)
    else:
        z_hi = z_full.to(out_dtype)
        z_lo = torch.zeros_like(z_hi)

    s_t = torch.full_like(z_hi, s_bf16)
    q_tail = torch.stack([-z_hi, s_t, -z_lo, s_t], dim=-1)
    k_tail = torch.stack([s_t, z_hi, s_t, z_lo], dim=-1)

    q_full = torch.cat([q_rot.to(out_dtype), q_tail], dim=-1).contiguous()
    k_full = torch.cat([k_rot.to(out_dtype), k_tail], dim=-1).contiguous()
    return q_full, k_full, v_full.contiguous()


def dekker_60_4_gqa_shared_k_pack(
    q_c: torch.Tensor,
    k_c: torch.Tensor,
    v_full: torch.Tensor,
    clock_kv_f32: torch.Tensor,
    lambdas_q_f32: torch.Tensor,
    inv_freq_f32: torch.Tensor,
    lam_ref: float = 0.01,
    rot_mask_kv_f32: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Exact-`r_eff` Shared-K GQA 14-bit Dekker packing (100% unmodified FA3, verified up to C=65k in bf16).

    Allows multiple Q heads with distinct `lam_h` (including `lam_h = 0` Pure-NoPE Q heads and `lam_h > 0`
    Chronicle/Discourse/Ruler Q heads) to share ONE K head carrying reference clock `lam_ref * C_kv` without
    catastrophic bf16 diagonal cancellation.
    """
    B, H_q, T, d_c = q_c.shape
    H_kv = k_c.shape[1]
    assert H_q % H_kv == 0
    G = H_q // H_kv
    d_head = v_full.shape[-1]
    assert d_head - d_c == 4
    out_dtype = v_full.dtype

    scale_q = math.sqrt(float(d_head) / float(d_c))
    clock_rot_kv = clock_kv_f32 if rot_mask_kv_f32 is None else (clock_kv_f32 * rot_mask_kv_f32)
    clock_rot_q = clock_rot_kv.repeat_interleave(G, dim=1)
    q_rot = apply_clock_rotary_f32(q_c, clock_rot_q, inv_freq_f32) * scale_q
    k_rot = apply_clock_rotary_f32(k_c, clock_rot_kv, inv_freq_f32)

    s_bf16 = _S_BF16_CACHE.get(d_head)
    if s_bf16 is None:
        s_bf16 = float(torch.tensor(float(d_head) ** 0.25, dtype=torch.bfloat16).item())
        _S_BF16_CACHE[d_head] = s_bf16
    z_scale = math.sqrt(float(d_head)) / s_bf16

    z_k = (lam_ref * clock_kv_f32) * z_scale  # (B, H_kv, T)
    if out_dtype == torch.bfloat16:
        z_k_hi = z_k.detach().to(torch.bfloat16)
        z_k_lo = (z_k - z_k_hi.float()).to(torch.bfloat16)
    else:
        z_k_hi = z_k.to(out_dtype)
        z_k_lo = torch.zeros_like(z_k_hi)
    s_k = torch.full_like(z_k_hi, s_bf16)
    k_tail = torch.stack([s_k, z_k_hi, s_k, z_k_lo], dim=-1)

    lam_q = lambdas_q_f32.view(1, H_q, 1) if lambdas_q_f32.ndim == 1 else lambdas_q_f32
    r_h = lam_q / lam_ref  # (1 or B, H_q, 1)
    z_k_rep = z_k.repeat_interleave(G, dim=1)  # (B, H_q, T)

    if out_dtype == torch.bfloat16:
        q_s_raw = r_h * s_bf16
        q_s_quant = q_s_raw.detach().to(torch.bfloat16)
        # Straight-through exact gradient wrt lam_q while matching bf16 scalar applied to k_tail
        q_s_ste = (q_s_raw + (q_s_quant.float() - q_s_raw.detach())).to(torch.bfloat16).expand(B, H_q, T)
        r_eff = (q_s_quant.float() / s_bf16) + (r_h - r_h.detach())
        rz = r_eff * z_k_rep
        q0 = (-rz).detach().to(torch.bfloat16)
        q2 = (-rz - q0.float()).to(torch.bfloat16)
        q_tail = torch.stack([q0, q_s_ste, q2, q_s_ste], dim=-1)
    else:
        q_s = (r_h * s_bf16).to(out_dtype).expand(B, H_q, T)
        rz = (r_h * z_k_rep).to(out_dtype)
        zeros = torch.zeros_like(rz)
        q_tail = torch.stack([-rz, q_s, zeros, q_s], dim=-1)

    q_full = torch.cat([q_rot.to(out_dtype), q_tail], dim=-1).contiguous()
    k_full = torch.cat([k_rot.to(out_dtype), k_tail], dim=-1).contiguous()
    return q_full, k_full, v_full.contiguous()


def apply_standard_rope_yarn(
    q: torch.Tensor,
    k: torch.Tensor,
    inv_freq_f32: torch.Tensor,
    use_yarn: bool = False,
    orig_max_len: int = 1024,
    rope_base: float = 10000.0,
    apply_mscale: bool = True,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Apply standard RoPE (or exact Peng et al. Eq. 18 Static YaRN with log-frequency dimension ramp).

    `q, k`: `(B, H, T, d_rot)`. When `use_yarn=True` and `T > orig_max_len`, ramps linearly in dimension
    index `i` (log-frequency space) between `beta_fast = 32` (`low`) and `beta_slow = 1` (`high`), and
    when `apply_mscale=True` scales BOTH `q` and `k` by `mscale = 0.1 * ln(T / orig_max_len) + 1.0` to
    yield exact `mscale^2` logit temperature.
    """
    T = q.shape[2]
    d_rot = q.shape[-1]
    P = d_rot // 2
    out_dtype = q.dtype
    eff_freq = inv_freq_f32[:P]
    mscale = 1.0
    if use_yarn and T > orig_max_len:
        scale = float(T) / float(orig_max_len)
        dim_idx = torch.arange(P, device=q.device, dtype=torch.float32)
        denom = 2.0 * math.log(rope_base)
        low = (float(d_rot) * math.log(float(orig_max_len) / (2.0 * math.pi * 32.0))) / denom
        high = (float(d_rot) * math.log(float(orig_max_len) / (2.0 * math.pi * 1.0))) / denom
        # ramp_interp = 0 for high-freq (i <= low, keep unscaled); 1 for low-freq (i >= high, divide by scale)
        ramp_interp = ((dim_idx - low) / max(1e-6, high - low)).clamp(0.0, 1.0)
        eff_freq = (1.0 - ramp_interp) * eff_freq + ramp_interp * (eff_freq / scale)
        if apply_mscale:
            mscale = 0.1 * math.log(scale) + 1.0

    pos = torch.arange(T, device=q.device, dtype=torch.float32)
    angles = pos.view(1, 1, T, 1) * eff_freq.view(1, 1, 1, P)
    cos_p = torch.cos(angles)
    sin_p = torch.sin(angles)

    def _rot(x: torch.Tensor) -> torch.Tensor:
        xf = x.float()
        x0, x1 = xf[..., 0::2], xf[..., 1::2]
        y0 = (x0 * cos_p - x1 * sin_p) * mscale
        y1 = (x0 * sin_p + x1 * cos_p) * mscale
        return torch.stack([y0, y1], dim=-1).flatten(-2).to(out_dtype)

    return _rot(q), _rot(k)

