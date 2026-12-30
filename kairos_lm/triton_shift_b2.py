"""Fused single-launch Triton 4-tap shift-add + B2 complex paired conjunctive binding (`triton_vault_shift_b2`).

Replaces pure-PyTorch `F.pad` + 20 strided `0::2/1::2` `fp32` casts + `2.46 GB` saved autograd activations
with a register-level Triton forward pass and recomputed-activation 2-stage Triton backward pass (zero `bf16`
atomics, zero Dynamo graph breaks via `torch.library.custom_op`).

Works for any even channel width `C` (e.g. `C = 376` packed `[Q_vault, K_vault]` in 124M MHA, or
`C = 320 / 640` in `16:4` GQA at `350M / 1.2B`).
"""

from __future__ import annotations

from typing import Tuple

import torch
import torch.nn.functional as F

try:
    import triton
    import triton.language as tl

    HAS_TRITON = True
except Exception:
    triton = None
    tl = None
    HAS_TRITON = False


def _pytorch_vault_shift_b2_ref(
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor,
    alpha_bind: torch.Tensor,
    eps: float = 1e-6,
) -> torch.Tensor:
    """Exact fp32-accumulated PyTorch reference matching `VaultShiftConv4(use_complex_bind=True)`."""
    xf = x.float()
    wf = weight.float()
    bf = bias.float()
    af = alpha_bind.float()
    xp = F.pad(xf, (0, 0, 3, 0))
    h_prev = xp[:, 2:-1] * wf[1] + xp[:, 1:-2] * wf[2] + xp[:, :-3] * wf[3]
    h = xp[:, 3:] * wf[0] + h_prev + bf
    out = xf + F.silu(h)
    a, bb = xf[..., 0::2], xf[..., 1::2]
    c, dd = h_prev[..., 0::2], h_prev[..., 1::2]
    re = a * c - bb * dd
    im = a * dd + bb * c
    inv_r = torch.rsqrt(re * re + im * im + eps)
    conj = torch.stack([re * inv_r, im * inv_r], dim=-1).flatten(-2)
    return (out + af * conj).to(x.dtype)


if HAS_TRITON:

    @triton.jit
    def _vault_shift_b2_fwd_kernel(
        X_ptr,
        W_ptr,
        B_ptr,
        A_ptr,
        OUT_ptr,
        stride_xb,
        stride_xt,
        stride_ob,
        stride_ot,
        T,
        C: tl.constexpr,
        C_HALF: tl.constexpr,
        BLOCK_T: tl.constexpr,
        BLOCK_P: tl.constexpr,
        eps,
    ):
        b = tl.program_id(0).to(tl.int64)
        pid_t = tl.program_id(1)
        pid_p = tl.program_id(2)

        offs_t = pid_t * BLOCK_T + tl.arange(0, BLOCK_T)
        offs_p = pid_p * BLOCK_P + tl.arange(0, BLOCK_P)
        mask_t = offs_t < T
        mask_p = offs_p < C_HALF
        mask = mask_t[:, None] & mask_p[None, :]

        p2 = (2 * offs_p[None, :]).to(tl.int64)
        c_stride = tl.full([], C, dtype=tl.int64)

        # Load paired weights (4 taps), bias, and alpha_bind once per CTA
        w0_0 = tl.load(W_ptr + 0 * c_stride + p2, mask=mask_p[None, :], other=0.0).to(tl.float32)
        w0_1 = tl.load(W_ptr + 0 * c_stride + p2 + 1, mask=mask_p[None, :], other=0.0).to(tl.float32)
        w1_0 = tl.load(W_ptr + 1 * c_stride + p2, mask=mask_p[None, :], other=0.0).to(tl.float32)
        w1_1 = tl.load(W_ptr + 1 * c_stride + p2 + 1, mask=mask_p[None, :], other=0.0).to(tl.float32)
        w2_0 = tl.load(W_ptr + 2 * c_stride + p2, mask=mask_p[None, :], other=0.0).to(tl.float32)
        w2_1 = tl.load(W_ptr + 2 * c_stride + p2 + 1, mask=mask_p[None, :], other=0.0).to(tl.float32)
        w3_0 = tl.load(W_ptr + 3 * c_stride + p2, mask=mask_p[None, :], other=0.0).to(tl.float32)
        w3_1 = tl.load(W_ptr + 3 * c_stride + p2 + 1, mask=mask_p[None, :], other=0.0).to(tl.float32)
        b0 = tl.load(B_ptr + p2, mask=mask_p[None, :], other=0.0).to(tl.float32)
        b1 = tl.load(B_ptr + p2 + 1, mask=mask_p[None, :], other=0.0).to(tl.float32)
        a0 = tl.load(A_ptr + p2, mask=mask_p[None, :], other=0.0).to(tl.float32)
        a1 = tl.load(A_ptr + p2 + 1, mask=mask_p[None, :], other=0.0).to(tl.float32)

        t0 = offs_t.to(tl.int64)
        tm1 = (offs_t - 1).to(tl.int64)
        tm2 = (offs_t - 2).to(tl.int64)
        tm3 = (offs_t - 3).to(tl.int64)
        m1 = ((offs_t >= 1) & mask_t)[:, None] & mask_p[None, :]
        m2 = ((offs_t >= 2) & mask_t)[:, None] & mask_p[None, :]
        m3 = ((offs_t >= 3) & mask_t)[:, None] & mask_p[None, :]

        xb = b * stride_xb
        x0_0 = tl.load(X_ptr + xb + t0[:, None] * stride_xt + p2, mask=mask, other=0.0).to(tl.float32)
        x0_1 = tl.load(X_ptr + xb + t0[:, None] * stride_xt + p2 + 1, mask=mask, other=0.0).to(tl.float32)
        x1_0 = tl.load(X_ptr + xb + tm1[:, None] * stride_xt + p2, mask=m1, other=0.0).to(tl.float32)
        x1_1 = tl.load(X_ptr + xb + tm1[:, None] * stride_xt + p2 + 1, mask=m1, other=0.0).to(tl.float32)
        x2_0 = tl.load(X_ptr + xb + tm2[:, None] * stride_xt + p2, mask=m2, other=0.0).to(tl.float32)
        x2_1 = tl.load(X_ptr + xb + tm2[:, None] * stride_xt + p2 + 1, mask=m2, other=0.0).to(tl.float32)
        x3_0 = tl.load(X_ptr + xb + tm3[:, None] * stride_xt + p2, mask=m3, other=0.0).to(tl.float32)
        x3_1 = tl.load(X_ptr + xb + tm3[:, None] * stride_xt + p2 + 1, mask=m3, other=0.0).to(tl.float32)

        hp0 = x1_0 * w1_0 + x2_0 * w2_0 + x3_0 * w3_0
        hp1 = x1_1 * w1_1 + x2_1 * w2_1 + x3_1 * w3_1
        h0 = x0_0 * w0_0 + hp0 + b0
        h1 = x0_1 * w0_1 + hp1 + b1

        s0 = h0 * tl.sigmoid(h0)
        s1 = h1 * tl.sigmoid(h1)

        re = x0_0 * hp0 - x0_1 * hp1
        im = x0_0 * hp1 + x0_1 * hp0
        inv_r = tl.rsqrt(re * re + im * im + eps)

        y0 = x0_0 + s0 + a0 * (re * inv_r)
        y1 = x0_1 + s1 + a1 * (im * inv_r)

        ob = b * stride_ob + t0[:, None] * stride_ot + p2
        tl.store(OUT_ptr + ob, y0, mask=mask)
        tl.store(OUT_ptr + ob + 1, y1, mask=mask)

    @triton.jit
    def _vault_shift_b2_bwd1_kernel(
        DY_ptr,
        X_ptr,
        W_ptr,
        B_ptr,
        A_ptr,
        DX_SELF_ptr,
        G_HP_ptr,
        DW_ptr,
        DB_ptr,
        DA_ptr,
        stride_dyb,
        stride_dyt,
        stride_xb,
        stride_xt,
        stride_gb,
        stride_gt,
        T,
        C: tl.constexpr,
        C_HALF: tl.constexpr,
        BLOCK_T: tl.constexpr,
        BLOCK_P: tl.constexpr,
        eps,
    ):
        b = tl.program_id(0).to(tl.int64)
        pid_t = tl.program_id(1)
        pid_p = tl.program_id(2)

        offs_t = pid_t * BLOCK_T + tl.arange(0, BLOCK_T)
        offs_p = pid_p * BLOCK_P + tl.arange(0, BLOCK_P)
        mask_t = offs_t < T
        mask_p = offs_p < C_HALF
        mask = mask_t[:, None] & mask_p[None, :]

        p2_1d = (2 * offs_p).to(tl.int64)
        p2 = p2_1d[None, :]
        c_stride = tl.full([], C, dtype=tl.int64)

        w0_0 = tl.load(W_ptr + 0 * c_stride + p2, mask=mask_p[None, :], other=0.0).to(tl.float32)
        w0_1 = tl.load(W_ptr + 0 * c_stride + p2 + 1, mask=mask_p[None, :], other=0.0).to(tl.float32)
        w1_0 = tl.load(W_ptr + 1 * c_stride + p2, mask=mask_p[None, :], other=0.0).to(tl.float32)
        w1_1 = tl.load(W_ptr + 1 * c_stride + p2 + 1, mask=mask_p[None, :], other=0.0).to(tl.float32)
        w2_0 = tl.load(W_ptr + 2 * c_stride + p2, mask=mask_p[None, :], other=0.0).to(tl.float32)
        w2_1 = tl.load(W_ptr + 2 * c_stride + p2 + 1, mask=mask_p[None, :], other=0.0).to(tl.float32)
        w3_0 = tl.load(W_ptr + 3 * c_stride + p2, mask=mask_p[None, :], other=0.0).to(tl.float32)
        w3_1 = tl.load(W_ptr + 3 * c_stride + p2 + 1, mask=mask_p[None, :], other=0.0).to(tl.float32)
        b0 = tl.load(B_ptr + p2, mask=mask_p[None, :], other=0.0).to(tl.float32)
        b1 = tl.load(B_ptr + p2 + 1, mask=mask_p[None, :], other=0.0).to(tl.float32)
        a0 = tl.load(A_ptr + p2, mask=mask_p[None, :], other=0.0).to(tl.float32)
        a1 = tl.load(A_ptr + p2 + 1, mask=mask_p[None, :], other=0.0).to(tl.float32)

        t0 = offs_t.to(tl.int64)
        tm1 = (offs_t - 1).to(tl.int64)
        tm2 = (offs_t - 2).to(tl.int64)
        tm3 = (offs_t - 3).to(tl.int64)
        m1 = ((offs_t >= 1) & mask_t)[:, None] & mask_p[None, :]
        m2 = ((offs_t >= 2) & mask_t)[:, None] & mask_p[None, :]
        m3 = ((offs_t >= 3) & mask_t)[:, None] & mask_p[None, :]

        xb = b * stride_xb
        x0_0 = tl.load(X_ptr + xb + t0[:, None] * stride_xt + p2, mask=mask, other=0.0).to(tl.float32)
        x0_1 = tl.load(X_ptr + xb + t0[:, None] * stride_xt + p2 + 1, mask=mask, other=0.0).to(tl.float32)
        x1_0 = tl.load(X_ptr + xb + tm1[:, None] * stride_xt + p2, mask=m1, other=0.0).to(tl.float32)
        x1_1 = tl.load(X_ptr + xb + tm1[:, None] * stride_xt + p2 + 1, mask=m1, other=0.0).to(tl.float32)
        x2_0 = tl.load(X_ptr + xb + tm2[:, None] * stride_xt + p2, mask=m2, other=0.0).to(tl.float32)
        x2_1 = tl.load(X_ptr + xb + tm2[:, None] * stride_xt + p2 + 1, mask=m2, other=0.0).to(tl.float32)
        x3_0 = tl.load(X_ptr + xb + tm3[:, None] * stride_xt + p2, mask=m3, other=0.0).to(tl.float32)
        x3_1 = tl.load(X_ptr + xb + tm3[:, None] * stride_xt + p2 + 1, mask=m3, other=0.0).to(tl.float32)

        dyb = b * stride_dyb + t0[:, None] * stride_dyt + p2
        dy0 = tl.load(DY_ptr + dyb, mask=mask, other=0.0).to(tl.float32)
        dy1 = tl.load(DY_ptr + dyb + 1, mask=mask, other=0.0).to(tl.float32)

        # Recompute forward quantities purely in registers
        hp0 = x1_0 * w1_0 + x2_0 * w2_0 + x3_0 * w3_0
        hp1 = x1_1 * w1_1 + x2_1 * w2_1 + x3_1 * w3_1
        h0 = x0_0 * w0_0 + hp0 + b0
        h1 = x0_1 * w0_1 + hp1 + b1

        sig0 = tl.sigmoid(h0)
        sig1 = tl.sigmoid(h1)
        dh0 = tl.where(mask, dy0 * (sig0 * (1.0 + h0 * (1.0 - sig0))), 0.0)
        dh1 = tl.where(mask, dy1 * (sig1 * (1.0 + h1 * (1.0 - sig1))), 0.0)

        re = x0_0 * hp0 - x0_1 * hp1
        im = x0_0 * hp1 + x0_1 * hp0
        inv_r = tl.rsqrt(re * re + im * im + eps)
        c0 = re * inv_r
        c1 = im * inv_r

        dc0 = tl.where(mask, dy0 * a0, 0.0)
        dc1 = tl.where(mask, dy1 * a1, 0.0)
        cdot = dc0 * c0 + dc1 * c1
        dre = inv_r * (dc0 - c0 * cdot)
        dim = inv_r * (dc1 - c1 * cdot)

        dx0_b2 = dre * hp0 + dim * hp1
        dx1_b2 = -dre * hp1 + dim * hp0
        dhp0_b2 = dre * x0_0 + dim * x0_1
        dhp1_b2 = -dre * x0_1 + dim * x0_0

        dx_self0 = dy0 + dh0 * w0_0 + dx0_b2
        dx_self1 = dy1 + dh1 * w0_1 + dx1_b2
        g_hp0 = dh0 + dhp0_b2
        g_hp1 = dh1 + dhp1_b2

        gb = b * stride_gb + t0[:, None] * stride_gt + p2
        tl.store(DX_SELF_ptr + gb, dx_self0, mask=mask)
        tl.store(DX_SELF_ptr + gb + 1, dx_self1, mask=mask)
        tl.store(G_HP_ptr + gb, g_hp0, mask=mask)
        tl.store(G_HP_ptr + gb + 1, g_hp1, mask=mask)

        # Accumulate parameter grads into fp32 buffers
        tl.atomic_add(DA_ptr + p2_1d, tl.sum(tl.where(mask, dy0 * c0, 0.0), axis=0), mask=mask_p)
        tl.atomic_add(DA_ptr + p2_1d + 1, tl.sum(tl.where(mask, dy1 * c1, 0.0), axis=0), mask=mask_p)
        tl.atomic_add(DB_ptr + p2_1d, tl.sum(dh0, axis=0), mask=mask_p)
        tl.atomic_add(DB_ptr + p2_1d + 1, tl.sum(dh1, axis=0), mask=mask_p)
        tl.atomic_add(DW_ptr + 0 * c_stride + p2_1d, tl.sum(dh0 * x0_0, axis=0), mask=mask_p)
        tl.atomic_add(DW_ptr + 0 * c_stride + p2_1d + 1, tl.sum(dh1 * x0_1, axis=0), mask=mask_p)
        tl.atomic_add(DW_ptr + 1 * c_stride + p2_1d, tl.sum(g_hp0 * x1_0, axis=0), mask=mask_p)
        tl.atomic_add(DW_ptr + 1 * c_stride + p2_1d + 1, tl.sum(g_hp1 * x1_1, axis=0), mask=mask_p)
        tl.atomic_add(DW_ptr + 2 * c_stride + p2_1d, tl.sum(g_hp0 * x2_0, axis=0), mask=mask_p)
        tl.atomic_add(DW_ptr + 2 * c_stride + p2_1d + 1, tl.sum(g_hp1 * x2_1, axis=0), mask=mask_p)
        tl.atomic_add(DW_ptr + 3 * c_stride + p2_1d, tl.sum(g_hp0 * x3_0, axis=0), mask=mask_p)
        tl.atomic_add(DW_ptr + 3 * c_stride + p2_1d + 1, tl.sum(g_hp1 * x3_1, axis=0), mask=mask_p)

    @triton.jit
    def _vault_shift_b2_bwd2_kernel(
        DX_SELF_ptr,
        G_HP_ptr,
        W_ptr,
        DX_ptr,
        stride_gb,
        stride_gt,
        stride_dxb,
        stride_dxt,
        T,
        C: tl.constexpr,
        BLOCK_T: tl.constexpr,
        BLOCK_C: tl.constexpr,
    ):
        b = tl.program_id(0).to(tl.int64)
        pid_t = tl.program_id(1)
        pid_c = tl.program_id(2)

        offs_t = pid_t * BLOCK_T + tl.arange(0, BLOCK_T)
        offs_c = pid_c * BLOCK_C + tl.arange(0, BLOCK_C)
        mask_t = offs_t < T
        mask_c = offs_c < C
        mask = mask_t[:, None] & mask_c[None, :]
        c64 = offs_c[None, :].to(tl.int64)
        c_stride = tl.full([], C, dtype=tl.int64)

        w1 = tl.load(W_ptr + 1 * c_stride + c64, mask=mask_c[None, :], other=0.0).to(tl.float32)
        w2 = tl.load(W_ptr + 2 * c_stride + c64, mask=mask_c[None, :], other=0.0).to(tl.float32)
        w3 = tl.load(W_ptr + 3 * c_stride + c64, mask=mask_c[None, :], other=0.0).to(tl.float32)

        gb = b * stride_gb
        t0 = offs_t.to(tl.int64)
        tp1 = (offs_t + 1).to(tl.int64)
        tp2 = (offs_t + 2).to(tl.int64)
        tp3 = (offs_t + 3).to(tl.int64)
        m1 = (offs_t + 1 < T)[:, None] & mask_c[None, :]
        m2 = (offs_t + 2 < T)[:, None] & mask_c[None, :]
        m3 = (offs_t + 3 < T)[:, None] & mask_c[None, :]

        dx = tl.load(DX_SELF_ptr + gb + t0[:, None] * stride_gt + c64, mask=mask, other=0.0).to(tl.float32)
        dx += w1 * tl.load(G_HP_ptr + gb + tp1[:, None] * stride_gt + c64, mask=m1, other=0.0).to(tl.float32)
        dx += w2 * tl.load(G_HP_ptr + gb + tp2[:, None] * stride_gt + c64, mask=m2, other=0.0).to(tl.float32)
        dx += w3 * tl.load(G_HP_ptr + gb + tp3[:, None] * stride_gt + c64, mask=m3, other=0.0).to(tl.float32)

        tl.store(DX_ptr + b * stride_dxb + t0[:, None] * stride_dxt + c64, dx, mask=mask)


@torch.library.custom_op("kairos::vault_shift_b2_fwd", mutates_args=())
def _vault_shift_b2_fwd_op(
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor,
    alpha_bind: torch.Tensor,
    eps: float = 1e-6,
) -> torch.Tensor:
    B, T, C = x.shape
    out = torch.empty((B, T, C), device=x.device, dtype=x.dtype)
    w_c = weight.contiguous()
    b_c = bias.contiguous()
    a_c = alpha_bind.contiguous()
    BLOCK_T = 64 if T >= 64 else triton.next_power_of_2(max(1, T))
    BLOCK_P = 64
    c_half = C // 2
    _vault_shift_b2_fwd_kernel[(B, triton.cdiv(T, BLOCK_T), triton.cdiv(c_half, BLOCK_P))](
        x,
        w_c,
        b_c,
        a_c,
        out,
        x.stride(0),
        x.stride(1),
        out.stride(0),
        out.stride(1),
        T=T,
        C=C,
        C_HALF=c_half,
        BLOCK_T=BLOCK_T,
        BLOCK_P=BLOCK_P,
        eps=eps,
    )
    return out


@_vault_shift_b2_fwd_op.register_fake
def _(x: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor, alpha_bind: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    return torch.empty_like(x, memory_format=torch.contiguous_format)


@torch.library.custom_op("kairos::vault_shift_b2_bwd", mutates_args=())
def _vault_shift_b2_bwd_op(
    dy: torch.Tensor,
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor,
    alpha_bind: torch.Tensor,
    eps: float = 1e-6,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    B, T, C = x.shape
    dy_c = dy.contiguous()
    w_c = weight.contiguous()
    b_c = bias.contiguous()
    a_c = alpha_bind.contiguous()

    dx_self = torch.empty((B, T, C), device=x.device, dtype=torch.float32)
    g_hp = torch.empty((B, T, C), device=x.device, dtype=torch.float32)
    dx = torch.empty((B, T, C), device=x.device, dtype=x.dtype)
    dw = torch.zeros((4, C), device=x.device, dtype=torch.float32)
    db = torch.zeros((C,), device=x.device, dtype=torch.float32)
    da = torch.zeros((C,), device=x.device, dtype=torch.float32)

    BLOCK_T = 64 if T >= 64 else triton.next_power_of_2(max(1, T))
    BLOCK_P = 64
    c_half = C // 2
    _vault_shift_b2_bwd1_kernel[(B, triton.cdiv(T, BLOCK_T), triton.cdiv(c_half, BLOCK_P))](
        dy_c,
        x,
        w_c,
        b_c,
        a_c,
        dx_self,
        g_hp,
        dw,
        db,
        da,
        dy_c.stride(0),
        dy_c.stride(1),
        x.stride(0),
        x.stride(1),
        g_hp.stride(0),
        g_hp.stride(1),
        T=T,
        C=C,
        C_HALF=c_half,
        BLOCK_T=BLOCK_T,
        BLOCK_P=BLOCK_P,
        eps=eps,
    )
    BLOCK_C = 64
    _vault_shift_b2_bwd2_kernel[(B, triton.cdiv(T, BLOCK_T), triton.cdiv(C, BLOCK_C))](
        dx_self,
        g_hp,
        w_c,
        dx,
        g_hp.stride(0),
        g_hp.stride(1),
        dx.stride(0),
        dx.stride(1),
        T=T,
        C=C,
        BLOCK_T=BLOCK_T,
        BLOCK_C=BLOCK_C,
    )
    return dx, dw.to(weight.dtype), db.to(bias.dtype), da.to(alpha_bind.dtype)


@_vault_shift_b2_bwd_op.register_fake
def _(dy: torch.Tensor, x: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor, alpha_bind: torch.Tensor, eps: float = 1e-6):
    return (
        torch.empty_like(x, memory_format=torch.contiguous_format),
        torch.empty_like(weight, memory_format=torch.contiguous_format),
        torch.empty_like(bias, memory_format=torch.contiguous_format),
        torch.empty_like(alpha_bind, memory_format=torch.contiguous_format),
    )


def _setup_ctx(ctx, inputs, output):
    x, weight, bias, alpha_bind, eps = inputs
    ctx.save_for_backward(x, weight, bias, alpha_bind)
    ctx.eps = eps


def _bwd_fn(ctx, dy):
    x, weight, bias, alpha_bind = ctx.saved_tensors
    dx, dw, db, da = _vault_shift_b2_bwd_op(dy, x, weight, bias, alpha_bind, ctx.eps)
    return dx, dw, db, da, None


_vault_shift_b2_fwd_op.register_autograd(_bwd_fn, setup_context=_setup_ctx)


def triton_vault_shift_b2(
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor,
    alpha_bind: torch.Tensor,
    eps: float = 1e-6,
) -> torch.Tensor:
    """Fused Triton 4-tap causal shift-add + B2 complex paired binding (CPU fallback to exact PyTorch)."""
    if HAS_TRITON and x.is_cuda and x.stride(-1) == 1 and (x.shape[-1] % 2 == 0):
        return _vault_shift_b2_fwd_op(x, weight, bias, alpha_bind, float(eps))
    return _pytorch_vault_shift_b2_ref(x, weight, bias, alpha_bind, float(eps))
