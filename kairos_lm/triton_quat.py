"""Unified Fused Triton O(log T) Quaternion Exp-Scan & SO(3)+1 Conjugation Kernels.

- Exact half-angle convention (`half_angle=True` default): adjoint SO(3) rotation angle == `||omega||`.
- Recursive multi-level `tl.associative_scan` with `BLOCK_T = 128` tiles (3 levels through `T = 65,536`).
- Exact closed-form O(T) Lie-algebra VJP backward: `S_t = sum_{s >= t} Im(G_s^* (*) dG_s)`.
- 18-FLOP Rodrigues single and paired `(q, k)` rotation kernels with exact CPU/fp64 fallback.
"""

from __future__ import annotations

from typing import Tuple

import torch

from .quat_ops import quat_conj, quat_exp, quat_mul, quat_normalize

try:
    import triton
    import triton.language as tl

    HAS_TRITON = True
except Exception:
    HAS_TRITON = False


def _rodrigues_act_pytorch(g: torch.Tensor, x: torch.Tensor, conj: bool = False) -> torch.Tensor:
    orig_dtype = x.dtype
    work_dtype = torch.float64 if (x.dtype == torch.float64 or g.dtype == torch.float64) else torch.float32
    gf = g.to(work_dtype)
    xf = x.view(*g.shape[:-1], 4).to(work_dtype)
    g0 = gf[..., 0:1]
    gv = -gf[..., 1:4] if conj else gf[..., 1:4]
    x0 = xf[..., 0:1]
    xv = xf[..., 1:4]
    t = 2.0 * torch.linalg.cross(gv, xv, dim=-1)
    yv = xv + g0 * t + torch.linalg.cross(gv, t, dim=-1)
    return torch.cat([x0, yv], dim=-1).view_as(x).to(orig_dtype)


def _rodrigues_act_bwd_pytorch(
    g: torch.Tensor,
    x: torch.Tensor,
    dy: torch.Tensor,
    conj: bool = False,
) -> Tuple[torch.Tensor, torch.Tensor]:
    work_dtype = torch.float64 if (x.dtype == torch.float64 or g.dtype == torch.float64) else torch.float32
    gf = g.to(work_dtype)
    xf = x.view(*g.shape[:-1], 4).to(work_dtype)
    dyf = dy.view(*g.shape[:-1], 4).to(work_dtype)

    g0 = gf[..., 0:1]
    gv = -gf[..., 1:4] if conj else gf[..., 1:4]
    xv = xf[..., 1:4]
    dy0 = dyf[..., 0:1]
    dyv = dyf[..., 1:4]

    t = 2.0 * torch.linalg.cross(gv, xv, dim=-1)
    dt = g0 * dyv + torch.linalg.cross(dyv, gv, dim=-1)
    dg0 = (dyv * t).sum(dim=-1, keepdim=True)
    dgv = torch.linalg.cross(t, dyv, dim=-1) + 2.0 * torch.linalg.cross(xv, dt, dim=-1)
    if conj:
        dgv = -dgv
    dxv = dyv + 2.0 * torch.linalg.cross(dt, gv, dim=-1)

    dg = torch.cat([dg0, dgv], dim=-1).to(g.dtype)
    dx = torch.cat([dy0, dxv], dim=-1).view_as(x).to(x.dtype)
    return dg, dx


def _quat_exp_vjp_pytorch(omega: torch.Tensor, du: torch.Tensor, half_angle: bool = True) -> torch.Tensor:
    """Exact singularity-free analytical VJP of `quat_exp(omega, half_angle=half_angle)`."""
    wf = omega if omega.dtype == torch.float64 else omega.float()
    hf = 0.5 * wf if half_angle else wf
    duf = du.to(hf.dtype)
    theta_sq = (hf * hf).sum(dim=-1, keepdim=True)
    small = theta_sq < 1e-4
    safe_sq = torch.where(small, torch.ones_like(theta_sq), theta_sq)
    theta = torch.sqrt(safe_sq)
    sinc = torch.where(small, 1.0 - theta_sq / 6.0 + (theta_sq * theta_sq) / 120.0, torch.sin(theta) / theta)
    d_sinc = torch.where(
        small,
        -1.0 / 3.0 + theta_sq / 30.0 - (theta_sq * theta_sq) / 840.0,
        (theta * torch.cos(theta) - torch.sin(theta)) / (safe_sq * theta),
    )
    du0 = duf[..., 0:1]
    duv = duf[..., 1:4]
    dot = (duv * hf).sum(dim=-1, keepdim=True)
    dh = sinc * duv + (-sinc * du0 + d_sinc * dot) * hf
    dw = 0.5 * dh if half_angle else dh
    return dw.to(omega.dtype)


if HAS_TRITON:

    @triton.jit
    def _qmul_combine_rev(a0, a1, a2, a3, b0, b1, b2, b3):
        r0 = b0 * a0 - b1 * a1 - b2 * a2 - b3 * a3
        r1 = b0 * a1 + b1 * a0 + b2 * a3 - b3 * a2
        r2 = b0 * a2 - b1 * a3 + b2 * a0 + b3 * a1
        r3 = b0 * a3 + b1 * a2 - b2 * a1 + b3 * a0
        inv_n = tl.rsqrt(tl.maximum(r0 * r0 + r1 * r1 + r2 * r2 + r3 * r3, 1e-12))
        return r0 * inv_n, r1 * inv_n, r2 * inv_n, r3 * inv_n

    @triton.jit
    def _add3_combine(a1, a2, a3, b1, b2, b3):
        return a1 + b1, a2 + b2, a3 + b3

    @triton.jit
    def _exp_chunk_scan_fwd_kernel(
        W_ptr, P_ptr, M_ptr, T, N_CHUNKS, SCALE: tl.constexpr, BLOCK_T: tl.constexpr
    ):
        chain = tl.program_id(0).to(tl.int64)
        chunk = tl.program_id(1).to(tl.int64)
        offs_t = (chunk * BLOCK_T + tl.arange(0, BLOCK_T)).to(tl.int64)
        mask = offs_t < T
        base3 = (chain * T + offs_t) * 3
        base4 = (chain * T + offs_t) * 4

        h1 = tl.load(W_ptr + base3 + 0, mask=mask, other=0.0).to(tl.float32) * SCALE
        h2 = tl.load(W_ptr + base3 + 1, mask=mask, other=0.0).to(tl.float32) * SCALE
        h3 = tl.load(W_ptr + base3 + 2, mask=mask, other=0.0).to(tl.float32) * SCALE

        r2 = h1 * h1 + h2 * h2 + h3 * h3
        small = r2 < 1e-5
        safe_r2 = tl.where(small, 1.0, r2)
        th = tl.sqrt(safe_r2)
        cos_t = tl.where(small, 1.0 - 0.5 * r2 + (r2 * r2) * (1.0 / 24.0), tl.cos(th))
        sinc_t = tl.where(small, 1.0 - r2 * (1.0 / 6.0) + (r2 * r2) * (1.0 / 120.0), tl.sin(th) / th)
        p0, p1, p2, p3 = tl.associative_scan(
            (cos_t, sinc_t * h1, sinc_t * h2, sinc_t * h3), axis=0, combine_fn=_qmul_combine_rev
        )

        tl.store(P_ptr + base4 + 0, p0, mask=mask)
        tl.store(P_ptr + base4 + 1, p1, mask=mask)
        tl.store(P_ptr + base4 + 2, p2, mask=mask)
        tl.store(P_ptr + base4 + 3, p3, mask=mask)

        is_last = tl.arange(0, BLOCK_T) == (BLOCK_T - 1)
        m_off = (chain * N_CHUNKS + chunk) * 4
        tl.store(M_ptr + m_off + 0, tl.sum(tl.where(is_last, p0, 0.0), axis=0))
        tl.store(M_ptr + m_off + 1, tl.sum(tl.where(is_last, p1, 0.0), axis=0))
        tl.store(M_ptr + m_off + 2, tl.sum(tl.where(is_last, p2, 0.0), axis=0))
        tl.store(M_ptr + m_off + 3, tl.sum(tl.where(is_last, p3, 0.0), axis=0))

    @triton.jit
    def _u_chunk_scan_fwd_kernel(U_ptr, P_ptr, M_ptr, T, N_CHUNKS, BLOCK_T: tl.constexpr):
        chain = tl.program_id(0).to(tl.int64)
        chunk = tl.program_id(1).to(tl.int64)
        offs_t = (chunk * BLOCK_T + tl.arange(0, BLOCK_T)).to(tl.int64)
        mask = offs_t < T
        base4 = (chain * T + offs_t) * 4
        u0 = tl.load(U_ptr + base4 + 0, mask=mask, other=1.0).to(tl.float32)
        u1 = tl.load(U_ptr + base4 + 1, mask=mask, other=0.0).to(tl.float32)
        u2 = tl.load(U_ptr + base4 + 2, mask=mask, other=0.0).to(tl.float32)
        u3 = tl.load(U_ptr + base4 + 3, mask=mask, other=0.0).to(tl.float32)
        p0, p1, p2, p3 = tl.associative_scan((u0, u1, u2, u3), axis=0, combine_fn=_qmul_combine_rev)
        tl.store(P_ptr + base4 + 0, p0, mask=mask)
        tl.store(P_ptr + base4 + 1, p1, mask=mask)
        tl.store(P_ptr + base4 + 2, p2, mask=mask)
        tl.store(P_ptr + base4 + 3, p3, mask=mask)
        is_last = tl.arange(0, BLOCK_T) == (BLOCK_T - 1)
        m_off = (chain * N_CHUNKS + chunk) * 4
        tl.store(M_ptr + m_off + 0, tl.sum(tl.where(is_last, p0, 0.0), axis=0))
        tl.store(M_ptr + m_off + 1, tl.sum(tl.where(is_last, p1, 0.0), axis=0))
        tl.store(M_ptr + m_off + 2, tl.sum(tl.where(is_last, p2, 0.0), axis=0))
        tl.store(M_ptr + m_off + 3, tl.sum(tl.where(is_last, p3, 0.0), axis=0))

    @triton.jit
    def _inter_chunk_apply_inplace_kernel(P_ptr, E_ptr, T, N_CHUNKS, BLOCK_T: tl.constexpr):
        chain = tl.program_id(0).to(tl.int64)
        chunk = tl.program_id(1).to(tl.int64)
        if chunk == 0:
            return
        offs_t = (chunk * BLOCK_T + tl.arange(0, BLOCK_T)).to(tl.int64)
        mask = offs_t < T
        base4 = (chain * T + offs_t) * 4
        p0 = tl.load(P_ptr + base4 + 0, mask=mask, other=1.0).to(tl.float32)
        p1 = tl.load(P_ptr + base4 + 1, mask=mask, other=0.0).to(tl.float32)
        p2 = tl.load(P_ptr + base4 + 2, mask=mask, other=0.0).to(tl.float32)
        p3 = tl.load(P_ptr + base4 + 3, mask=mask, other=0.0).to(tl.float32)
        e_off = (chain * N_CHUNKS + (chunk - 1)) * 4
        e0 = tl.load(E_ptr + e_off + 0).to(tl.float32)
        e1 = tl.load(E_ptr + e_off + 1).to(tl.float32)
        e2 = tl.load(E_ptr + e_off + 2).to(tl.float32)
        e3 = tl.load(E_ptr + e_off + 3).to(tl.float32)
        r0 = p0 * e0 - p1 * e1 - p2 * e2 - p3 * e3
        r1 = p0 * e1 + p1 * e0 + p2 * e3 - p3 * e2
        r2 = p0 * e2 - p1 * e3 + p2 * e0 + p3 * e1
        r3 = p0 * e3 + p1 * e2 - p2 * e1 + p3 * e0
        inv_n = tl.rsqrt(tl.maximum(r0 * r0 + r1 * r1 + r2 * r2 + r3 * r3, 1e-12))
        tl.store(P_ptr + base4 + 0, r0 * inv_n, mask=mask)
        tl.store(P_ptr + base4 + 1, r1 * inv_n, mask=mask)
        tl.store(P_ptr + base4 + 2, r2 * inv_n, mask=mask)
        tl.store(P_ptr + base4 + 3, r3 * inv_n, mask=mask)

    @triton.jit
    def _exp_bwd_chunk_revsum_kernel(G_ptr, DG_ptr, R_ptr, M_ptr, T, N_CHUNKS, BLOCK_T: tl.constexpr):
        chain = tl.program_id(0).to(tl.int64)
        chunk = tl.program_id(1).to(tl.int64)
        offs_t = (chunk * BLOCK_T + tl.arange(0, BLOCK_T)).to(tl.int64)
        mask = offs_t < T
        base4 = (chain * T + offs_t) * 4
        g0 = tl.load(G_ptr + base4 + 0, mask=mask, other=1.0).to(tl.float32)
        g1 = tl.load(G_ptr + base4 + 1, mask=mask, other=0.0).to(tl.float32)
        g2 = tl.load(G_ptr + base4 + 2, mask=mask, other=0.0).to(tl.float32)
        g3 = tl.load(G_ptr + base4 + 3, mask=mask, other=0.0).to(tl.float32)
        dg0 = tl.load(DG_ptr + base4 + 0, mask=mask, other=0.0).to(tl.float32)
        dg1 = tl.load(DG_ptr + base4 + 1, mask=mask, other=0.0).to(tl.float32)
        dg2 = tl.load(DG_ptr + base4 + 2, mask=mask, other=0.0).to(tl.float32)
        dg3 = tl.load(DG_ptr + base4 + 3, mask=mask, other=0.0).to(tl.float32)
        # Im(G^* (*) dG)
        im1 = g0 * dg1 - g1 * dg0 - g2 * dg3 + g3 * dg2
        im2 = g0 * dg2 + g1 * dg3 - g2 * dg0 - g3 * dg1
        im3 = g0 * dg3 - g1 * dg2 + g2 * dg1 - g3 * dg0
        r1, r2, r3 = tl.associative_scan((im1, im2, im3), axis=0, combine_fn=_add3_combine, reverse=True)
        base3 = (chain * T + offs_t) * 3
        tl.store(R_ptr + base3 + 0, r1, mask=mask)
        tl.store(R_ptr + base3 + 1, r2, mask=mask)
        tl.store(R_ptr + base3 + 2, r3, mask=mask)
        is_first = tl.arange(0, BLOCK_T) == 0
        m_off = (chain * N_CHUNKS + chunk) * 3
        tl.store(M_ptr + m_off + 0, tl.sum(tl.where(is_first, r1, 0.0), axis=0))
        tl.store(M_ptr + m_off + 1, tl.sum(tl.where(is_first, r2, 0.0), axis=0))
        tl.store(M_ptr + m_off + 2, tl.sum(tl.where(is_first, r3, 0.0), axis=0))

    @triton.jit
    def _exp_bwd_apply_kernel(
        W_ptr, G_ptr, R_ptr, SUF_ptr, DW_ptr, T, N_CHUNKS, HAS_SUFFIX: tl.constexpr, SCALE: tl.constexpr, BLOCK_T: tl.constexpr
    ):
        chain = tl.program_id(0).to(tl.int64)
        chunk = tl.program_id(1).to(tl.int64)
        offs_t = (chunk * BLOCK_T + tl.arange(0, BLOCK_T)).to(tl.int64)
        mask = offs_t < T
        base3 = (chain * T + offs_t) * 3
        base4 = (chain * T + offs_t) * 4

        s1 = tl.load(R_ptr + base3 + 0, mask=mask, other=0.0).to(tl.float32)
        s2 = tl.load(R_ptr + base3 + 1, mask=mask, other=0.0).to(tl.float32)
        s3 = tl.load(R_ptr + base3 + 2, mask=mask, other=0.0).to(tl.float32)
        if HAS_SUFFIX:
            suf_off = (chain * N_CHUNKS + chunk) * 3
            s1 += tl.load(SUF_ptr + suf_off + 0).to(tl.float32)
            s2 += tl.load(SUF_ptr + suf_off + 1).to(tl.float32)
            s3 += tl.load(SUF_ptr + suf_off + 2).to(tl.float32)

        g0 = tl.load(G_ptr + base4 + 0, mask=mask, other=1.0).to(tl.float32)
        g1 = tl.load(G_ptr + base4 + 1, mask=mask, other=0.0).to(tl.float32)
        g2 = tl.load(G_ptr + base4 + 2, mask=mask, other=0.0).to(tl.float32)
        g3 = tl.load(G_ptr + base4 + 3, mask=mask, other=0.0).to(tl.float32)
        a0 = -g1 * s1 - g2 * s2 - g3 * s3
        a1 = g0 * s1 + g2 * s3 - g3 * s2
        a2 = g0 * s2 - g1 * s3 + g3 * s1
        a3 = g0 * s3 + g1 * s2 - g2 * s1

        prev_t = offs_t - 1
        prev_mask = mask & (prev_t >= 0)
        prev_base4 = (chain * T + tl.maximum(prev_t, 0)) * 4
        gp0 = tl.load(G_ptr + prev_base4 + 0, mask=prev_mask, other=1.0).to(tl.float32)
        gp1 = -tl.load(G_ptr + prev_base4 + 1, mask=prev_mask, other=0.0).to(tl.float32)
        gp2 = -tl.load(G_ptr + prev_base4 + 2, mask=prev_mask, other=0.0).to(tl.float32)
        gp3 = -tl.load(G_ptr + prev_base4 + 3, mask=prev_mask, other=0.0).to(tl.float32)

        du0 = a0 * gp0 - a1 * gp1 - a2 * gp2 - a3 * gp3
        du1 = a0 * gp1 + a1 * gp0 + a2 * gp3 - a3 * gp2
        du2 = a0 * gp2 - a1 * gp3 + a2 * gp0 + a3 * gp1
        du3 = a0 * gp3 + a1 * gp2 - a2 * gp1 + a3 * gp0

        h1 = tl.load(W_ptr + base3 + 0, mask=mask, other=0.0).to(tl.float32) * SCALE
        h2 = tl.load(W_ptr + base3 + 1, mask=mask, other=0.0).to(tl.float32) * SCALE
        h3 = tl.load(W_ptr + base3 + 2, mask=mask, other=0.0).to(tl.float32) * SCALE
        r2 = h1 * h1 + h2 * h2 + h3 * h3
        small = r2 < 1e-4
        safe_r2 = tl.where(small, 1.0, r2)
        th = tl.sqrt(safe_r2)
        sinc = tl.where(small, 1.0 - r2 * (1.0 / 6.0) + (r2 * r2) * (1.0 / 120.0), tl.sin(th) / th)
        d_sinc = tl.where(
            small,
            -1.0 / 3.0 + r2 * (1.0 / 30.0) - (r2 * r2) * (1.0 / 840.0),
            (th * tl.cos(th) - tl.sin(th)) / (safe_r2 * th),
        )
        dot = du1 * h1 + du2 * h2 + du3 * h3
        coeff = -sinc * du0 + d_sinc * dot
        tl.store(DW_ptr + base3 + 0, (sinc * du1 + coeff * h1) * SCALE, mask=mask)
        tl.store(DW_ptr + base3 + 1, (sinc * du2 + coeff * h2) * SCALE, mask=mask)
        tl.store(DW_ptr + base3 + 2, (sinc * du3 + coeff * h3) * SCALE, mask=mask)

    @triton.jit
    def _quat_act_so3_fwd_kernel(G_ptr, X_ptr, Y_ptr, N_BLOCKS_TOTAL, CONJ: tl.constexpr, BLOCK_N: tl.constexpr):
        offs = (tl.program_id(0).to(tl.int64) * BLOCK_N + tl.arange(0, BLOCK_N)).to(tl.int64)
        mask = offs < N_BLOCKS_TOTAL
        base = offs * 4
        g0 = tl.load(G_ptr + base + 0, mask=mask, other=1.0).to(tl.float32)
        g1 = tl.load(G_ptr + base + 1, mask=mask, other=0.0).to(tl.float32)
        g2 = tl.load(G_ptr + base + 2, mask=mask, other=0.0).to(tl.float32)
        g3 = tl.load(G_ptr + base + 3, mask=mask, other=0.0).to(tl.float32)
        if CONJ:
            g1, g2, g3 = -g1, -g2, -g3
        x0 = tl.load(X_ptr + base + 0, mask=mask, other=0.0).to(tl.float32)
        x1 = tl.load(X_ptr + base + 1, mask=mask, other=0.0).to(tl.float32)
        x2 = tl.load(X_ptr + base + 2, mask=mask, other=0.0).to(tl.float32)
        x3 = tl.load(X_ptr + base + 3, mask=mask, other=0.0).to(tl.float32)
        t1 = 2.0 * (g2 * x3 - g3 * x2)
        t2 = 2.0 * (g3 * x1 - g1 * x3)
        t3 = 2.0 * (g1 * x2 - g2 * x1)
        tl.store(Y_ptr + base + 0, x0, mask=mask)
        tl.store(Y_ptr + base + 1, x1 + g0 * t1 + (g2 * t3 - g3 * t2), mask=mask)
        tl.store(Y_ptr + base + 2, x2 + g0 * t2 + (g3 * t1 - g1 * t3), mask=mask)
        tl.store(Y_ptr + base + 3, x3 + g0 * t3 + (g1 * t2 - g2 * t1), mask=mask)

    @triton.jit
    def _quat_act_so3_bwd_kernel(G_ptr, X_ptr, DY_ptr, DG_ptr, DX_ptr, N_BLOCKS_TOTAL, CONJ: tl.constexpr, BLOCK_N: tl.constexpr):
        offs = (tl.program_id(0).to(tl.int64) * BLOCK_N + tl.arange(0, BLOCK_N)).to(tl.int64)
        mask = offs < N_BLOCKS_TOTAL
        base = offs * 4
        g0 = tl.load(G_ptr + base + 0, mask=mask, other=1.0).to(tl.float32)
        g1 = tl.load(G_ptr + base + 1, mask=mask, other=0.0).to(tl.float32)
        g2 = tl.load(G_ptr + base + 2, mask=mask, other=0.0).to(tl.float32)
        g3 = tl.load(G_ptr + base + 3, mask=mask, other=0.0).to(tl.float32)
        if CONJ:
            g1, g2, g3 = -g1, -g2, -g3
        x1 = tl.load(X_ptr + base + 1, mask=mask, other=0.0).to(tl.float32)
        x2 = tl.load(X_ptr + base + 2, mask=mask, other=0.0).to(tl.float32)
        x3 = tl.load(X_ptr + base + 3, mask=mask, other=0.0).to(tl.float32)
        dy0 = tl.load(DY_ptr + base + 0, mask=mask, other=0.0).to(tl.float32)
        dy1 = tl.load(DY_ptr + base + 1, mask=mask, other=0.0).to(tl.float32)
        dy2 = tl.load(DY_ptr + base + 2, mask=mask, other=0.0).to(tl.float32)
        dy3 = tl.load(DY_ptr + base + 3, mask=mask, other=0.0).to(tl.float32)
        t1 = 2.0 * (g2 * x3 - g3 * x2)
        t2 = 2.0 * (g3 * x1 - g1 * x3)
        t3 = 2.0 * (g1 * x2 - g2 * x1)
        dt1 = g0 * dy1 + (dy2 * g3 - dy3 * g2)
        dt2 = g0 * dy2 + (dy3 * g1 - dy1 * g3)
        dt3 = g0 * dy3 + (dy1 * g2 - dy2 * g1)
        dg0 = dy1 * t1 + dy2 * t2 + dy3 * t3
        dg1 = (t2 * dy3 - t3 * dy2) + 2.0 * (x2 * dt3 - x3 * dt2)
        dg2 = (t3 * dy1 - t1 * dy3) + 2.0 * (x3 * dt1 - x1 * dt3)
        dg3 = (t1 * dy2 - t2 * dy1) + 2.0 * (x1 * dt2 - x2 * dt1)
        if CONJ:
            dg1, dg2, dg3 = -dg1, -dg2, -dg3
        tl.store(DG_ptr + base + 0, dg0, mask=mask)
        tl.store(DG_ptr + base + 1, dg1, mask=mask)
        tl.store(DG_ptr + base + 2, dg2, mask=mask)
        tl.store(DG_ptr + base + 3, dg3, mask=mask)
        tl.store(DX_ptr + base + 0, dy0, mask=mask)
        tl.store(DX_ptr + base + 1, dy1 + 2.0 * (dt2 * g3 - dt3 * g2), mask=mask)
        tl.store(DX_ptr + base + 2, dy2 + 2.0 * (dt3 * g1 - dt1 * g3), mask=mask)
        tl.store(DX_ptr + base + 3, dy3 + 2.0 * (dt1 * g2 - dt2 * g1), mask=mask)

    @triton.jit
    def _quat_act_so3_pair_fwd_kernel(
        G_ptr, Q_ptr, K_ptr, YQ_ptr, YK_ptr, N_BLOCKS_TOTAL, CONJ: tl.constexpr, BLOCK_N: tl.constexpr
    ):
        """Single-launch fused Q+K Rodrigues rotation loading holonomy `g` ONCE from HBM."""
        offs = (tl.program_id(0).to(tl.int64) * BLOCK_N + tl.arange(0, BLOCK_N)).to(tl.int64)
        mask = offs < N_BLOCKS_TOTAL
        base = offs * 4
        g0 = tl.load(G_ptr + base + 0, mask=mask, other=1.0).to(tl.float32)
        g1 = tl.load(G_ptr + base + 1, mask=mask, other=0.0).to(tl.float32)
        g2 = tl.load(G_ptr + base + 2, mask=mask, other=0.0).to(tl.float32)
        g3 = tl.load(G_ptr + base + 3, mask=mask, other=0.0).to(tl.float32)
        if CONJ:
            g1, g2, g3 = -g1, -g2, -g3

        q0 = tl.load(Q_ptr + base + 0, mask=mask, other=0.0).to(tl.float32)
        q1 = tl.load(Q_ptr + base + 1, mask=mask, other=0.0).to(tl.float32)
        q2 = tl.load(Q_ptr + base + 2, mask=mask, other=0.0).to(tl.float32)
        q3 = tl.load(Q_ptr + base + 3, mask=mask, other=0.0).to(tl.float32)
        tq1 = 2.0 * (g2 * q3 - g3 * q2)
        tq2 = 2.0 * (g3 * q1 - g1 * q3)
        tq3 = 2.0 * (g1 * q2 - g2 * q1)
        tl.store(YQ_ptr + base + 0, q0, mask=mask)
        tl.store(YQ_ptr + base + 1, q1 + g0 * tq1 + (g2 * tq3 - g3 * tq2), mask=mask)
        tl.store(YQ_ptr + base + 2, q2 + g0 * tq2 + (g3 * tq1 - g1 * tq3), mask=mask)
        tl.store(YQ_ptr + base + 3, q3 + g0 * tq3 + (g1 * tq2 - g2 * tq1), mask=mask)

        k0 = tl.load(K_ptr + base + 0, mask=mask, other=0.0).to(tl.float32)
        k1 = tl.load(K_ptr + base + 1, mask=mask, other=0.0).to(tl.float32)
        k2 = tl.load(K_ptr + base + 2, mask=mask, other=0.0).to(tl.float32)
        k3 = tl.load(K_ptr + base + 3, mask=mask, other=0.0).to(tl.float32)
        tk1 = 2.0 * (g2 * k3 - g3 * k2)
        tk2 = 2.0 * (g3 * k1 - g1 * k3)
        tk3 = 2.0 * (g1 * k2 - g2 * k1)
        tl.store(YK_ptr + base + 0, k0, mask=mask)
        tl.store(YK_ptr + base + 1, k1 + g0 * tk1 + (g2 * tk3 - g3 * tk2), mask=mask)
        tl.store(YK_ptr + base + 2, k2 + g0 * tk2 + (g3 * tk1 - g1 * tk3), mask=mask)
        tl.store(YK_ptr + base + 3, k3 + g0 * tk3 + (g1 * tk2 - g2 * tk1), mask=mask)

    @triton.jit
    def _quat_act_so3_pair_bwd_kernel(
        G_ptr, Q_ptr, K_ptr, DYQ_ptr, DYK_ptr, DG_ptr, DQ_ptr, DK_ptr, N_BLOCKS_TOTAL, CONJ: tl.constexpr, BLOCK_N: tl.constexpr
    ):
        """Single-launch fused Q+K Rodrigues VJP accumulating `dg = dg_q + dg_k` in registers."""
        offs = (tl.program_id(0).to(tl.int64) * BLOCK_N + tl.arange(0, BLOCK_N)).to(tl.int64)
        mask = offs < N_BLOCKS_TOTAL
        base = offs * 4
        g0 = tl.load(G_ptr + base + 0, mask=mask, other=1.0).to(tl.float32)
        g1 = tl.load(G_ptr + base + 1, mask=mask, other=0.0).to(tl.float32)
        g2 = tl.load(G_ptr + base + 2, mask=mask, other=0.0).to(tl.float32)
        g3 = tl.load(G_ptr + base + 3, mask=mask, other=0.0).to(tl.float32)
        if CONJ:
            g1, g2, g3 = -g1, -g2, -g3

        q1 = tl.load(Q_ptr + base + 1, mask=mask, other=0.0).to(tl.float32)
        q2 = tl.load(Q_ptr + base + 2, mask=mask, other=0.0).to(tl.float32)
        q3 = tl.load(Q_ptr + base + 3, mask=mask, other=0.0).to(tl.float32)
        dyq0 = tl.load(DYQ_ptr + base + 0, mask=mask, other=0.0).to(tl.float32)
        dyq1 = tl.load(DYQ_ptr + base + 1, mask=mask, other=0.0).to(tl.float32)
        dyq2 = tl.load(DYQ_ptr + base + 2, mask=mask, other=0.0).to(tl.float32)
        dyq3 = tl.load(DYQ_ptr + base + 3, mask=mask, other=0.0).to(tl.float32)
        tq1 = 2.0 * (g2 * q3 - g3 * q2)
        tq2 = 2.0 * (g3 * q1 - g1 * q3)
        tq3 = 2.0 * (g1 * q2 - g2 * q1)
        dtq1 = g0 * dyq1 + (dyq2 * g3 - dyq3 * g2)
        dtq2 = g0 * dyq2 + (dyq3 * g1 - dyq1 * g3)
        dtq3 = g0 * dyq3 + (dyq1 * g2 - dyq2 * g1)
        dg0 = dyq1 * tq1 + dyq2 * tq2 + dyq3 * tq3
        dg1 = (tq2 * dyq3 - tq3 * dyq2) + 2.0 * (q2 * dtq3 - q3 * dtq2)
        dg2 = (tq3 * dyq1 - tq1 * dyq3) + 2.0 * (q3 * dtq1 - q1 * dtq3)
        dg3 = (tq1 * dyq2 - tq2 * dyq1) + 2.0 * (q1 * dtq2 - q2 * dtq1)
        tl.store(DQ_ptr + base + 0, dyq0, mask=mask)
        tl.store(DQ_ptr + base + 1, dyq1 + 2.0 * (dtq2 * g3 - dtq3 * g2), mask=mask)
        tl.store(DQ_ptr + base + 2, dyq2 + 2.0 * (dtq3 * g1 - dtq1 * g3), mask=mask)
        tl.store(DQ_ptr + base + 3, dyq3 + 2.0 * (dtq1 * g2 - dtq2 * g1), mask=mask)

        k1 = tl.load(K_ptr + base + 1, mask=mask, other=0.0).to(tl.float32)
        k2 = tl.load(K_ptr + base + 2, mask=mask, other=0.0).to(tl.float32)
        k3 = tl.load(K_ptr + base + 3, mask=mask, other=0.0).to(tl.float32)
        dyk0 = tl.load(DYK_ptr + base + 0, mask=mask, other=0.0).to(tl.float32)
        dyk1 = tl.load(DYK_ptr + base + 1, mask=mask, other=0.0).to(tl.float32)
        dyk2 = tl.load(DYK_ptr + base + 2, mask=mask, other=0.0).to(tl.float32)
        dyk3 = tl.load(DYK_ptr + base + 3, mask=mask, other=0.0).to(tl.float32)
        tk1 = 2.0 * (g2 * k3 - g3 * k2)
        tk2 = 2.0 * (g3 * k1 - g1 * k3)
        tk3 = 2.0 * (g1 * k2 - g2 * k1)
        dtk1 = g0 * dyk1 + (dyk2 * g3 - dyk3 * g2)
        dtk2 = g0 * dyk2 + (dyk3 * g1 - dyk1 * g3)
        dtk3 = g0 * dyk3 + (dyk1 * g2 - dyk2 * g1)
        dg0 = dg0 + (dyk1 * tk1 + dyk2 * tk2 + dyk3 * tk3)
        dg1 = dg1 + ((tk2 * dyk3 - tk3 * dyk2) + 2.0 * (k2 * dtk3 - k3 * dtk2))
        dg2 = dg2 + ((tk3 * dyk1 - tk1 * dyk3) + 2.0 * (k3 * dtk1 - k1 * dtk3))
        dg3 = dg3 + ((tk1 * dyk2 - tk2 * dyk1) + 2.0 * (k1 * dtk2 - k2 * dtk1))
        if CONJ:
            dg1, dg2, dg3 = -dg1, -dg2, -dg3
        tl.store(DG_ptr + base + 0, dg0, mask=mask)
        tl.store(DG_ptr + base + 1, dg1, mask=mask)
        tl.store(DG_ptr + base + 2, dg2, mask=mask)
        tl.store(DG_ptr + base + 3, dg3, mask=mask)
        tl.store(DK_ptr + base + 0, dyk0, mask=mask)
        tl.store(DK_ptr + base + 1, dyk1 + 2.0 * (dtk2 * g3 - dtk3 * g2), mask=mask)
        tl.store(DK_ptr + base + 2, dyk2 + 2.0 * (dtk3 * g1 - dtk1 * g3), mask=mask)
        tl.store(DK_ptr + base + 3, dyk3 + 2.0 * (dtk1 * g2 - dtk2 * g1), mask=mask)


def _triton_u_scan_recursive(u_nct4: torch.Tensor) -> torch.Tensor:
    N, T, _ = u_nct4.shape
    if T <= 1:
        return quat_normalize(u_nct4.float())
    if not (HAS_TRITON and u_nct4.is_cuda) or T < 32:
        g = quat_normalize(u_nct4.float())
        step = 1
        while step < T:
            g_hi = quat_normalize(quat_mul(g[:, step:], g[:, :-step]))
            g = torch.cat([g[:, :step], g_hi], dim=1)
            step <<= 1
        return g
    BLOCK_T = 128
    n_chunks = (T + BLOCK_T - 1) // BLOCK_T
    p_buf = torch.empty((N, T, 4), dtype=torch.float32, device=u_nct4.device)
    m_buf = torch.empty((N, n_chunks, 4), dtype=torch.float32, device=u_nct4.device)
    _u_chunk_scan_fwd_kernel[(N, n_chunks)](u_nct4.contiguous(), p_buf, m_buf, T=T, N_CHUNKS=n_chunks, BLOCK_T=BLOCK_T)
    if n_chunks > 1:
        e_buf = _triton_u_scan_recursive(m_buf).contiguous()
        _inter_chunk_apply_inplace_kernel[(N, n_chunks)](p_buf, e_buf, T=T, N_CHUNKS=n_chunks, BLOCK_T=BLOCK_T)
    return p_buf


class _FusedQuatExpScanFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, omega: torch.Tensor, half_angle: bool) -> torch.Tensor:
        B, H, T, B4, _ = omega.shape
        scale = 0.5 if half_angle else 1.0
        use_triton = HAS_TRITON and omega.is_cuda and T >= 32 and omega.dtype != torch.float64
        ctx.half_angle = half_angle
        ctx.orig_dtype = omega.dtype
        ctx.use_triton = use_triton
        if use_triton:
            w_flat = omega.permute(0, 1, 3, 2, 4).contiguous().view(-1, T, 3)
            N = w_flat.shape[0]
            BLOCK_T = 128
            n_chunks = (T + BLOCK_T - 1) // BLOCK_T
            p_buf = torch.empty((N, T, 4), dtype=torch.float32, device=omega.device)
            m_buf = torch.empty((N, n_chunks, 4), dtype=torch.float32, device=omega.device)
            _exp_chunk_scan_fwd_kernel[(N, n_chunks)](
                w_flat, p_buf, m_buf, T=T, N_CHUNKS=n_chunks, SCALE=scale, BLOCK_T=BLOCK_T
            )
            if n_chunks > 1:
                e_buf = _triton_u_scan_recursive(m_buf).contiguous()
                _inter_chunk_apply_inplace_kernel[(N, n_chunks)](p_buf, e_buf, T=T, N_CHUNKS=n_chunks, BLOCK_T=BLOCK_T)
            ctx.save_for_backward(w_flat, p_buf)
            ctx.shape_info = (B, H, T, B4)
            return p_buf.view(B, H, B4, T, 4).permute(0, 1, 3, 2, 4).contiguous()

        wf = omega if omega.dtype == torch.float64 else omega.float()
        u = quat_exp(wf, half_angle=half_angle)
        g = quat_normalize(u)
        step = 1
        while step < T:
            g_hi = quat_normalize(quat_mul(g[:, :, step:], g[:, :, :-step]))
            g = torch.cat([g[:, :, :step], g_hi], dim=2)
            step <<= 1
        ctx.save_for_backward(wf, g)
        return g

    @staticmethod
    def backward(ctx, grad_g: torch.Tensor):
        if ctx.use_triton:
            w_flat, g_flat = ctx.saved_tensors
            B, H, T, B4 = ctx.shape_info
            scale = 0.5 if ctx.half_angle else 1.0
            dg_flat = grad_g.permute(0, 1, 3, 2, 4).contiguous().view(-1, T, 4)
            N = w_flat.shape[0]
            BLOCK_T = 128
            n_chunks = (T + BLOCK_T - 1) // BLOCK_T
            r_buf = torch.empty((N, T, 3), dtype=torch.float32, device=w_flat.device)
            m_buf = torch.empty((N, n_chunks, 3), dtype=torch.float32, device=w_flat.device)
            _exp_bwd_chunk_revsum_kernel[(N, n_chunks)](g_flat, dg_flat, r_buf, m_buf, T=T, N_CHUNKS=n_chunks, BLOCK_T=BLOCK_T)
            if n_chunks > 1:
                m_shift = torch.cat([m_buf[:, 1:, :], torch.zeros_like(m_buf[:, :1, :])], dim=1)
                suf_buf = torch.flip(torch.cumsum(torch.flip(m_shift, dims=[1]), dim=1), dims=[1]).contiguous()
                has_suf = True
            else:
                suf_buf = m_buf
                has_suf = False
            dw_flat = torch.empty((N, T, 3), dtype=ctx.orig_dtype, device=w_flat.device)
            _exp_bwd_apply_kernel[(N, n_chunks)](
                w_flat, g_flat, r_buf, suf_buf, dw_flat, T=T, N_CHUNKS=n_chunks, HAS_SUFFIX=has_suf, SCALE=scale, BLOCK_T=BLOCK_T
            )
            return dw_flat.view(B, H, B4, T, 3).permute(0, 1, 3, 2, 4).contiguous(), None

        wf, g = ctx.saved_tensors
        dg = grad_g.to(wf.dtype)
        terms = quat_mul(quat_conj(g), dg)
        terms_im = torch.cat([torch.zeros_like(terms[..., :1]), terms[..., 1:]], dim=-1)
        s_rev = torch.flip(torch.cumsum(torch.flip(terms_im, dims=[2]), dim=2), dims=[2])
        adj = quat_mul(g, s_rev)
        ident = torch.zeros_like(g[:, :, :1])
        ident[..., 0] = 1.0
        g_prev = torch.cat([ident, g[:, :, :-1]], dim=2)
        du = quat_mul(adj, quat_conj(g_prev))
        dw = _quat_exp_vjp_pytorch(wf, du, half_angle=ctx.half_angle)
        return dw.to(ctx.orig_dtype), None


class _FusedQuatActSO3Fn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, g: torch.Tensor, x: torch.Tensor, conj: bool) -> torch.Tensor:
        ctx.conj = conj
        use_triton = HAS_TRITON and g.is_cuda and x.is_cuda and x.dtype != torch.float64 and g.dtype != torch.float64
        ctx.use_triton = use_triton
        if use_triton:
            gc, xc = g.contiguous(), x.contiguous()
            y = torch.empty_like(xc)
            n_blks = gc.numel() // 4
            BLOCK_N = 256
            _quat_act_so3_fwd_kernel[((n_blks + BLOCK_N - 1) // BLOCK_N,)](
                gc, xc, y, N_BLOCKS_TOTAL=n_blks, CONJ=conj, BLOCK_N=BLOCK_N
            )
            ctx.save_for_backward(gc, xc)
            return y
        ctx.save_for_backward(g, x)
        return _rodrigues_act_pytorch(g, x, conj=conj)

    @staticmethod
    def backward(ctx, dy: torch.Tensor):
        g, x = ctx.saved_tensors
        if ctx.use_triton:
            dyc = dy.contiguous()
            dg = torch.empty_like(g)
            dx = torch.empty_like(x)
            n_blks = g.numel() // 4
            BLOCK_N = 256
            _quat_act_so3_bwd_kernel[((n_blks + BLOCK_N - 1) // BLOCK_N,)](
                g, x, dyc, dg, dx, N_BLOCKS_TOTAL=n_blks, CONJ=ctx.conj, BLOCK_N=BLOCK_N
            )
            return dg, dx, None
        dg, dx = _rodrigues_act_bwd_pytorch(g, x, dy, conj=ctx.conj)
        return dg, dx, None


class _FusedQuatActSO3PairFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, g: torch.Tensor, q: torch.Tensor, k: torch.Tensor, conj: bool):
        ctx.conj = conj
        use_triton = (
            HAS_TRITON
            and g.is_cuda
            and q.is_cuda
            and k.is_cuda
            and q.shape == k.shape
            and q.dtype != torch.float64
            and k.dtype != torch.float64
            and g.dtype != torch.float64
        )
        ctx.use_triton = use_triton
        if use_triton:
            gc, qc, kc = g.contiguous(), q.contiguous(), k.contiguous()
            yq = torch.empty_like(qc)
            yk = torch.empty_like(kc)
            n_blks = gc.numel() // 4
            BLOCK_N = 256
            _quat_act_so3_pair_fwd_kernel[((n_blks + BLOCK_N - 1) // BLOCK_N,)](
                gc, qc, kc, yq, yk, N_BLOCKS_TOTAL=n_blks, CONJ=conj, BLOCK_N=BLOCK_N
            )
            ctx.save_for_backward(gc, qc, kc)
            return yq, yk
        ctx.save_for_backward(g, q, k)
        return _rodrigues_act_pytorch(g, q, conj=conj), _rodrigues_act_pytorch(g, k, conj=conj)

    @staticmethod
    def backward(ctx, dyq: torch.Tensor, dyk: torch.Tensor):
        g, q, k = ctx.saved_tensors
        if ctx.use_triton:
            dyqc, dykc = dyq.contiguous(), dyk.contiguous()
            dg = torch.empty_like(g)
            dq = torch.empty_like(q)
            dk = torch.empty_like(k)
            n_blks = g.numel() // 4
            BLOCK_N = 256
            _quat_act_so3_pair_bwd_kernel[((n_blks + BLOCK_N - 1) // BLOCK_N,)](
                g, q, k, dyqc, dykc, dg, dq, dk, N_BLOCKS_TOTAL=n_blks, CONJ=ctx.conj, BLOCK_N=BLOCK_N
            )
            return dg, dq, dk, None
        dg_q, dq = _rodrigues_act_bwd_pytorch(g, q, dyq, conj=ctx.conj)
        dg_k, dk = _rodrigues_act_bwd_pytorch(g, k, dyk, conj=ctx.conj)
        return dg_q + dg_k, dq, dk, None


def fast_quat_exp_scan(omega: torch.Tensor, half_angle: bool = True) -> torch.Tensor:
    """Fused `quat_exp` + O(log T) causal left-product scan on `(B, H, T, B4, 3)` -> `(B, H, T, B4, 4)`."""
    return _FusedQuatExpScanFn.apply(omega, half_angle)


def fast_quat_act_so3(g: torch.Tensor, x: torch.Tensor, conj: bool = False) -> torch.Tensor:
    """Fused 18-FLOP Rodrigues SO(3)+1 action `T_g(x)` preserving lane 0."""
    return _FusedQuatActSO3Fn.apply(g, x, conj)


def fast_quat_act_so3_pair(
    g: torch.Tensor, q: torch.Tensor, k: torch.Tensor, conj: bool = True
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Single-launch fused Q+K Rodrigues rotation loading holonomy `g` once from HBM."""
    return _FusedQuatActSO3PairFn.apply(g, q, k, conj)
