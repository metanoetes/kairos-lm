"""Fused GQA Triton QK-RMSNorm + SSMax + Single-Trig RoPE + Exact-`r_eff` 14-bit Dekker Packer (`Kairos v0.5`).

Supports arbitrary `H_q : H_kv` GQA (`16:4`, `16:8`, `8:2`) and `D_HEAD in {64, 128}` (`D_C = D_HEAD - 4`)
inside ONE `torch.library.custom_op` (`0` Dynamo graph breaks under `torch.compile`) via two clean, zero-atomic
Triton kernels (`pack_k_gqa` over `H_kv` + `pack_q_gqa` over `H_q`).

Layout across `H_kv` KV heads (`G = H_q // H_kv` Q heads per KV head):
  - `L0-L1` (`N_VAULT_KV = 0`): all `H_kv` KV heads & `H_q` Q heads are Deep-Floored Non-Vault (RoPE + Dekker).
  - `L2+`   (`N_VAULT_KV = 1`):
      * `hk = 0` (Global Zero-RoPE Vault): `0` RoPE, `K_0` packs reference clock `lam_ref_kv[0] * C_0`
        (where `C_0` can be linear `C_t` OR CFT log-time `log(1 + C_t / c_0)`!).
        - `hq in [0, N_NOPE_Q)`: Pure-NoPE (`lam_q == 0` -> exact `[0, 0, 0, 0]` Dekker tail, `SSMax`).
        - `hq in [N_NOPE_Q, G)`: Dual-Rate Chronicle (`lam_q > 0` -> exact `r_eff` STE Dekker tail, `SSMax`).
      * `hk >= 1` (Deep-Floored Non-Vault, ring-evictable): single-trig RoPE + 14-bit Dekker tail.
"""

from __future__ import annotations

import math
from typing import Tuple

import torch

try:
    import triton
    import triton.language as tl

    HAS_TRITON = True
except Exception:
    triton = None
    tl = None
    HAS_TRITON = False


_S_BF16_MAP: dict[int, float] = {
    16: float(torch.tensor(16.0 ** 0.25, dtype=torch.bfloat16).item()),
    32: float(torch.tensor(32.0 ** 0.25, dtype=torch.bfloat16).item()),
    64: float(torch.tensor(64.0 ** 0.25, dtype=torch.bfloat16).item()),
    128: float(torch.tensor(128.0 ** 0.25, dtype=torch.bfloat16).item()),
    256: float(torch.tensor(256.0 ** 0.25, dtype=torch.bfloat16).item()),
}


def _rms_norm_ref(x: torch.Tensor, w: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    xf = x.float()
    rms = torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + eps)
    return xf * rms * w.float()


def _pytorch_gqa_dekker_pack_ref(
    q_in: torch.Tensor,
    k_in: torch.Tensor,
    qw_nope: torch.Tensor,
    qw_chron: torch.Tensor,
    qw_nv: torch.Tensor,
    kw_vault: torch.Tensor,
    kw_nv: torch.Tensor,
    clock_kv: torch.Tensor,
    lam_q: torch.Tensor,
    lam_ref_kv: torch.Tensor,
    inv_freq: torch.Tensor,
    ssmax_vault: torch.Tensor,
    n_nope_q: int,
    n_vault_kv: int,
    n_q_heads: int,
    n_kv_heads: int,
    d_head: int,
    split_bf16: bool,
    eps: float = 1e-6,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Exact PyTorch reference (used on CPU and for pure-fp32 Triton forward/backward parity tests)."""
    B, T, _ = q_in.shape
    out_dtype = q_in.dtype
    d_c = d_head - 4
    G = n_q_heads // n_kv_heads
    n_vault_q = n_vault_kv * G
    s_bf16 = _S_BF16_MAP[d_head]
    z_scale = math.sqrt(float(d_head)) / s_bf16
    scale_q = math.sqrt(float(d_head) / float(d_c))
    P = d_c // 2

    q_4d = q_in.reshape(B, T, n_q_heads, d_c).transpose(1, 2)  # (B, H_q, T, d_c)
    k_4d = k_in.reshape(B, T, n_kv_heads, d_c).transpose(1, 2)  # (B, H_kv, T, d_c)

    # --- 1. Pack K across H_kv heads ---
    k_parts = []
    z_k_all = (lam_ref_kv.float().view(1, n_kv_heads, 1) * clock_kv.float()) * z_scale  # (B, H_kv, T)
    if split_bf16:
        zk_hi_v = z_k_all.to(torch.bfloat16).float()
        zk_hi = z_k_all + (zk_hi_v - z_k_all).detach()
        zk_lo = (z_k_all - zk_hi_v).to(torch.bfloat16).float().detach()
    else:
        zk_hi = z_k_all
        zk_lo = torch.zeros_like(z_k_all)
    s_k = torch.full_like(zk_hi, s_bf16)

    if n_vault_kv > 0:
        kv_n = _rms_norm_ref(k_4d[:, :n_vault_kv], kw_vault, eps)
        kt_v = torch.stack(
            [s_k[:, :n_vault_kv], zk_hi[:, :n_vault_kv], s_k[:, :n_vault_kv], zk_lo[:, :n_vault_kv]], dim=-1
        )
        k_parts.append(torch.cat([kv_n, kt_v], dim=-1))

    if n_kv_heads > n_vault_kv:
        knv_n = _rms_norm_ref(k_4d[:, n_vault_kv:], kw_nv, eps)
        ang_k = clock_kv[:, n_vault_kv:].float().unsqueeze(-1) * inv_freq[:P].float().view(1, 1, 1, P)
        ck, sk = torch.cos(ang_k), torch.sin(ang_k)
        k0, k1 = knv_n[..., 0::2], knv_n[..., 1::2]
        knv_rot = torch.stack([k0 * ck - k1 * sk, k0 * sk + k1 * ck], dim=-1).flatten(-2)
        kt_nv = torch.stack(
            [s_k[:, n_vault_kv:], zk_hi[:, n_vault_kv:], s_k[:, n_vault_kv:], zk_lo[:, n_vault_kv:]], dim=-1
        )
        k_parts.append(torch.cat([knv_rot, kt_nv], dim=-1))

    k_out = torch.cat(k_parts, dim=1).to(out_dtype).contiguous()

    # --- 2. Pack Q across H_q heads (exact r_eff STE against quantized K tail!) ---
    q_parts = []
    lam_ref_rep = lam_ref_kv.float().repeat_interleave(G).view(1, n_q_heads, 1)  # (1, H_q, 1)
    r_h = lam_q.float().unsqueeze(-1) / lam_ref_rep.clamp(min=1e-12)  # (B, H_q, 1)
    z_k_rep = z_k_all.repeat_interleave(G, dim=1)  # (B, H_q, T)

    if split_bf16:
        qs_raw = r_h * s_bf16
        qs_quant = qs_raw.to(torch.bfloat16).float()
        qs_ste = (qs_raw + (qs_quant - qs_raw).detach()).expand(B, n_q_heads, T)
        r_eff = (qs_quant / s_bf16) + (r_h - r_h.detach())
        rz = r_eff * z_k_rep
        q0_v = (-rz).to(torch.bfloat16).float()
        q0_ste = (-rz) + (q0_v - (-rz)).detach()
        q2_lo = ((-rz) - q0_v).to(torch.bfloat16).float().detach()
    else:
        qs_ste = (r_h * s_bf16).expand(B, n_q_heads, T)
        rz = r_h * z_k_rep
        q0_ste = -rz
        q2_lo = torch.zeros_like(rz)

    if n_nope_q > 0:
        qn_n = _rms_norm_ref(q_4d[:, :n_nope_q], qw_nope, eps)
        ssm_n = ssmax_vault[:n_nope_q].float().unsqueeze(0).unsqueeze(-1)
        qn_sc = qn_n * (scale_q * ssm_n)
        zeros_t = torch.zeros((B, n_nope_q, T, 4), device=q_in.device, dtype=torch.float32)
        q_parts.append(torch.cat([qn_sc, zeros_t], dim=-1))

    if n_vault_q > n_nope_q:
        qc_n = _rms_norm_ref(q_4d[:, n_nope_q:n_vault_q], qw_chron, eps)
        ssm_c = ssmax_vault[n_nope_q:n_vault_q].float().unsqueeze(0).unsqueeze(-1)
        qc_sc = qc_n * (scale_q * ssm_c)
        qt_c = torch.stack(
            [
                q0_ste[:, n_nope_q:n_vault_q],
                qs_ste[:, n_nope_q:n_vault_q],
                q2_lo[:, n_nope_q:n_vault_q],
                qs_ste[:, n_nope_q:n_vault_q],
            ],
            dim=-1,
        )
        q_parts.append(torch.cat([qc_sc, qt_c], dim=-1))

    if n_q_heads > n_vault_q:
        qnv_n = _rms_norm_ref(q_4d[:, n_vault_q:], qw_nv, eps)
        clk_nv_rep = clock_kv[:, n_vault_kv:].float().repeat_interleave(G, dim=1)
        ang_q = clk_nv_rep.unsqueeze(-1) * inv_freq[:P].float().view(1, 1, 1, P)
        cq, sq = torch.cos(ang_q), torch.sin(ang_q)
        q0, q1 = qnv_n[..., 0::2], qnv_n[..., 1::2]
        qnv_rot = torch.stack([(q0 * cq - q1 * sq) * scale_q, (q0 * sq + q1 * cq) * scale_q], dim=-1).flatten(-2)
        qt_nv = torch.stack(
            [q0_ste[:, n_vault_q:], qs_ste[:, n_vault_q:], q2_lo[:, n_vault_q:], qs_ste[:, n_vault_q:]], dim=-1
        )
        q_parts.append(torch.cat([qnv_rot, qt_nv], dim=-1))

    q_out = torch.cat(q_parts, dim=1).to(out_dtype).contiguous()
    return q_out, k_out


if HAS_TRITON:

    @triton.jit
    def _gqa_dekker_pack_k_fwd_kernel(
        KIN_ptr,
        KW_V_ptr,
        KW_NV_ptr,
        CLK_ptr,
        LREF_ptr,
        INVF_ptr,
        KOUT_ptr,
        stride_kb,
        stride_kt,
        stride_kob,
        stride_koh,
        stride_kot,
        T,
        s_bf16,
        z_scale,
        eps,
        N_VAULT_KV: tl.constexpr,
        H_KV: tl.constexpr,
        D_HEAD: tl.constexpr,
        D_C: tl.constexpr,
        P_C: tl.constexpr,
        P_PAD: tl.constexpr,
        BLOCK_T: tl.constexpr,
        SPLIT_BF16: tl.constexpr,
    ):
        pid_t = tl.program_id(0)
        pid_bh = tl.program_id(1)
        b = pid_bh // H_KV
        hk = pid_bh % H_KV

        offs_t = pid_t * BLOCK_T + tl.arange(0, BLOCK_T)
        offs_t64 = offs_t.to(tl.int64)
        mask_t = offs_t < T
        offs_p = tl.arange(0, P_PAD)
        is_c = offs_p < P_C
        mask = mask_t[:, None] & is_c[None, :]
        p2 = (2 * offs_p)[None, :]

        in_off = hk * D_C + p2
        k_row = b * stride_kb + offs_t64[:, None] * stride_kt + in_off
        ko_base = b * stride_kob + hk * stride_koh + offs_t64[:, None] * stride_kot

        k0 = tl.load(KIN_ptr + k_row, mask=mask, other=0.0).to(tl.float32)
        k1 = tl.load(KIN_ptr + k_row + 1, mask=mask, other=0.0).to(tl.float32)
        inv_rk = tl.rsqrt(tl.sum(k0 * k0 + k1 * k1, axis=1) * (1.0 / D_C) + eps)[:, None]

        if hk < N_VAULT_KV:
            kw0 = tl.load(KW_V_ptr + p2, mask=is_c[None, :], other=0.0).to(tl.float32)
            kw1 = tl.load(KW_V_ptr + p2 + 1, mask=is_c[None, :], other=0.0).to(tl.float32)
            ky0 = k0 * inv_rk * kw0
            ky1 = k1 * inv_rk * kw1
        else:
            kw0 = tl.load(KW_NV_ptr + p2, mask=is_c[None, :], other=0.0).to(tl.float32)
            kw1 = tl.load(KW_NV_ptr + p2 + 1, mask=is_c[None, :], other=0.0).to(tl.float32)
            kn0 = k0 * inv_rk * kw0
            kn1 = k1 * inv_rk * kw1
            c_off = (b * H_KV + hk) * T + offs_t64
            clk = tl.load(CLK_ptr + c_off, mask=mask_t, other=0.0).to(tl.float32)
            invf = tl.load(INVF_ptr + offs_p, mask=is_c, other=0.0).to(tl.float32)
            ang = clk[:, None] * invf[None, :]
            cp, sp = tl.cos(ang), tl.sin(ang)
            ky0 = kn0 * cp - kn1 * sp
            ky1 = kn0 * sp + kn1 * cp

        tl.store(KOUT_ptr + ko_base + p2, ky0, mask=mask)
        tl.store(KOUT_ptr + ko_base + p2 + 1, ky1, mask=mask)

        # 14-bit Dekker K tail: [s_k, z_hi, s_k, z_lo]
        c_off = (b * H_KV + hk) * T + offs_t64
        clk = tl.load(CLK_ptr + c_off, mask=mask_t, other=0.0).to(tl.float32)
        lref = tl.load(LREF_ptr + hk).to(tl.float32)
        zk = (lref * clk) * z_scale
        if SPLIT_BF16:
            zk_hi = zk.to(tl.bfloat16)
            zk_lo = (zk - zk_hi.to(tl.float32)).to(tl.bfloat16)
        else:
            zk_hi = zk
            zk_lo = tl.zeros_like(zk)
        ko_t = b * stride_kob + hk * stride_koh + offs_t64 * stride_kot
        s_vec = tl.full([BLOCK_T], s_bf16, dtype=tl.float32)
        tl.store(KOUT_ptr + ko_t + D_C + 0, s_vec, mask=mask_t)
        tl.store(KOUT_ptr + ko_t + D_C + 1, zk_hi, mask=mask_t)
        tl.store(KOUT_ptr + ko_t + D_C + 2, s_vec, mask=mask_t)
        tl.store(KOUT_ptr + ko_t + D_C + 3, zk_lo, mask=mask_t)

    @triton.jit
    def _gqa_dekker_pack_q_fwd_kernel(
        QIN_ptr,
        QW_NOPE_ptr,
        QW_CHRON_ptr,
        QW_NV_ptr,
        CLK_ptr,
        LAMQ_ptr,
        LREF_ptr,
        INVF_ptr,
        SSMAX_ptr,
        QOUT_ptr,
        stride_qb,
        stride_qt,
        stride_qob,
        stride_qoh,
        stride_qot,
        T,
        s_bf16,
        z_scale,
        scale_q,
        eps,
        N_NOPE_Q: tl.constexpr,
        N_VAULT_Q: tl.constexpr,
        H_Q: tl.constexpr,
        H_KV: tl.constexpr,
        G: tl.constexpr,
        D_HEAD: tl.constexpr,
        D_C: tl.constexpr,
        P_C: tl.constexpr,
        P_PAD: tl.constexpr,
        BLOCK_T: tl.constexpr,
        SPLIT_BF16: tl.constexpr,
    ):
        pid_t = tl.program_id(0)
        pid_bh = tl.program_id(1)
        b = pid_bh // H_Q
        hq = pid_bh % H_Q
        hk = hq // G

        offs_t = pid_t * BLOCK_T + tl.arange(0, BLOCK_T)
        offs_t64 = offs_t.to(tl.int64)
        mask_t = offs_t < T
        offs_p = tl.arange(0, P_PAD)
        is_c = offs_p < P_C
        mask = mask_t[:, None] & is_c[None, :]
        p2 = (2 * offs_p)[None, :]

        in_off = hq * D_C + p2
        q_row = b * stride_qb + offs_t64[:, None] * stride_qt + in_off
        qo_base = b * stride_qob + hq * stride_qoh + offs_t64[:, None] * stride_qot
        qo_t = b * stride_qob + hq * stride_qoh + offs_t64 * stride_qot

        q0 = tl.load(QIN_ptr + q_row, mask=mask, other=0.0).to(tl.float32)
        q1 = tl.load(QIN_ptr + q_row + 1, mask=mask, other=0.0).to(tl.float32)
        inv_rq = tl.rsqrt(tl.sum(q0 * q0 + q1 * q1, axis=1) * (1.0 / D_C) + eps)[:, None]

        if hq < N_NOPE_Q:
            qw0 = tl.load(QW_NOPE_ptr + p2, mask=is_c[None, :], other=0.0).to(tl.float32)
            qw1 = tl.load(QW_NOPE_ptr + p2 + 1, mask=is_c[None, :], other=0.0).to(tl.float32)
            ssm = tl.load(SSMAX_ptr + hq * T + offs_t64, mask=mask_t, other=1.0).to(tl.float32)[:, None]
            sc = scale_q * ssm
            tl.store(QOUT_ptr + qo_base + p2, q0 * inv_rq * qw0 * sc, mask=mask)
            tl.store(QOUT_ptr + qo_base + p2 + 1, q1 * inv_rq * qw1 * sc, mask=mask)
            z0 = tl.zeros([BLOCK_T], dtype=tl.float32)
            tl.store(QOUT_ptr + qo_t + D_C + 0, z0, mask=mask_t)
            tl.store(QOUT_ptr + qo_t + D_C + 1, z0, mask=mask_t)
            tl.store(QOUT_ptr + qo_t + D_C + 2, z0, mask=mask_t)
            tl.store(QOUT_ptr + qo_t + D_C + 3, z0, mask=mask_t)
        else:
            c_off = (b * H_KV + hk) * T + offs_t64
            clk = tl.load(CLK_ptr + c_off, mask=mask_t, other=0.0).to(tl.float32)
            if hq < N_VAULT_Q:
                qw0 = tl.load(QW_CHRON_ptr + p2, mask=is_c[None, :], other=0.0).to(tl.float32)
                qw1 = tl.load(QW_CHRON_ptr + p2 + 1, mask=is_c[None, :], other=0.0).to(tl.float32)
                ssm = tl.load(SSMAX_ptr + hq * T + offs_t64, mask=mask_t, other=1.0).to(tl.float32)[:, None]
                sc = scale_q * ssm
                qy0 = q0 * inv_rq * qw0 * sc
                qy1 = q1 * inv_rq * qw1 * sc
            else:
                qw0 = tl.load(QW_NV_ptr + p2, mask=is_c[None, :], other=0.0).to(tl.float32)
                qw1 = tl.load(QW_NV_ptr + p2 + 1, mask=is_c[None, :], other=0.0).to(tl.float32)
                qn0 = q0 * inv_rq * qw0
                qn1 = q1 * inv_rq * qw1
                invf = tl.load(INVF_ptr + offs_p, mask=is_c, other=0.0).to(tl.float32)
                ang = clk[:, None] * invf[None, :]
                cp, sp = tl.cos(ang), tl.sin(ang)
                qy0 = (qn0 * cp - qn1 * sp) * scale_q
                qy1 = (qn0 * sp + qn1 * cp) * scale_q

            tl.store(QOUT_ptr + qo_base + p2, qy0, mask=mask)
            tl.store(QOUT_ptr + qo_base + p2 + 1, qy1, mask=mask)

            lam_q = tl.load(LAMQ_ptr + b * H_Q + hq).to(tl.float32)
            lref = tl.load(LREF_ptr + hk).to(tl.float32)
            r_h = lam_q / tl.maximum(lref, 1e-12)
            zk = (lref * clk) * z_scale
            if SPLIT_BF16:
                qs_q = (r_h * s_bf16).to(tl.bfloat16)
                r_eff = qs_q.to(tl.float32) / s_bf16
                rz = r_eff * zk
                q0_t = (-rz).to(tl.bfloat16)
                q2_t = ((-rz) - q0_t.to(tl.float32)).to(tl.bfloat16)
                qs_vec = tl.full([BLOCK_T], 0.0, dtype=tl.float32) + qs_q.to(tl.float32)
                tl.store(QOUT_ptr + qo_t + D_C + 0, q0_t, mask=mask_t)
                tl.store(QOUT_ptr + qo_t + D_C + 1, qs_vec, mask=mask_t)
                tl.store(QOUT_ptr + qo_t + D_C + 2, q2_t, mask=mask_t)
                tl.store(QOUT_ptr + qo_t + D_C + 3, qs_vec, mask=mask_t)
            else:
                rz = r_h * zk
                qs_vec = tl.full([BLOCK_T], 0.0, dtype=tl.float32) + (r_h * s_bf16)
                z0 = tl.zeros([BLOCK_T], dtype=tl.float32)
                tl.store(QOUT_ptr + qo_t + D_C + 0, -rz, mask=mask_t)
                tl.store(QOUT_ptr + qo_t + D_C + 1, qs_vec, mask=mask_t)
                tl.store(QOUT_ptr + qo_t + D_C + 2, z0, mask=mask_t)
                tl.store(QOUT_ptr + qo_t + D_C + 3, qs_vec, mask=mask_t)

    @triton.jit
    def _gqa_dekker_pack_k_bwd_kernel(
        DKOUT_ptr,
        KIN_ptr,
        KW_V_ptr,
        KW_NV_ptr,
        CLK_ptr,
        LREF_ptr,
        INVF_ptr,
        DKIN_ptr,
        DKW_V_ptr,
        DKW_NV_ptr,
        DCLK_ptr,
        stride_kb,
        stride_kt,
        stride_dkb,
        stride_dkt,
        stride_kob,
        stride_koh,
        stride_kot,
        T,
        z_scale,
        eps,
        N_VAULT_KV: tl.constexpr,
        H_KV: tl.constexpr,
        D_HEAD: tl.constexpr,
        D_C: tl.constexpr,
        P_C: tl.constexpr,
        P_PAD: tl.constexpr,
        BLOCK_T: tl.constexpr,
    ):
        pid_t = tl.program_id(0)
        pid_bh = tl.program_id(1)
        b = pid_bh // H_KV
        hk = pid_bh % H_KV

        offs_t = pid_t * BLOCK_T + tl.arange(0, BLOCK_T)
        offs_t64 = offs_t.to(tl.int64)
        mask_t = offs_t < T
        offs_p = tl.arange(0, P_PAD)
        is_c = offs_p < P_C
        mask = mask_t[:, None] & is_c[None, :]
        p2 = (2 * offs_p)[None, :]

        in_off = hk * D_C + p2
        k_row = b * stride_kb + offs_t64[:, None] * stride_kt + in_off
        dk_row = b * stride_dkb + offs_t64[:, None] * stride_dkt + in_off
        ko_base = b * stride_kob + hk * stride_koh + offs_t64[:, None] * stride_kot
        ko_t = b * stride_kob + hk * stride_koh + offs_t64 * stride_kot

        dky0 = tl.load(DKOUT_ptr + ko_base + p2, mask=mask, other=0.0).to(tl.float32)
        dky1 = tl.load(DKOUT_ptr + ko_base + p2 + 1, mask=mask, other=0.0).to(tl.float32)
        k0 = tl.load(KIN_ptr + k_row, mask=mask, other=0.0).to(tl.float32)
        k1 = tl.load(KIN_ptr + k_row + 1, mask=mask, other=0.0).to(tl.float32)
        inv_rk = tl.rsqrt(tl.sum(k0 * k0 + k1 * k1, axis=1) * (1.0 / D_C) + eps)[:, None]
        kh0, kh1 = k0 * inv_rk, k1 * inv_rk

        c_off = (b * H_KV + hk) * T + offs_t64
        lref = tl.load(LREF_ptr + hk).to(tl.float32)
        dzk = tl.load(DKOUT_ptr + ko_t + D_C + 1, mask=mask_t, other=0.0).to(tl.float32)
        dclk_k = dzk * (lref * z_scale)

        if hk < N_VAULT_KV:
            kw0 = tl.load(KW_V_ptr + p2, mask=is_c[None, :], other=0.0).to(tl.float32)
            kw1 = tl.load(KW_V_ptr + p2 + 1, mask=is_c[None, :], other=0.0).to(tl.float32)
            dkn0, dkn1 = dky0, dky1
            tl.atomic_add(DKW_V_ptr + (2 * offs_p), tl.sum(dkn0 * kh0, axis=0), mask=is_c)
            tl.atomic_add(DKW_V_ptr + (2 * offs_p) + 1, tl.sum(dkn1 * kh1, axis=0), mask=is_c)
        else:
            kw0 = tl.load(KW_NV_ptr + p2, mask=is_c[None, :], other=0.0).to(tl.float32)
            kw1 = tl.load(KW_NV_ptr + p2 + 1, mask=is_c[None, :], other=0.0).to(tl.float32)
            clk = tl.load(CLK_ptr + c_off, mask=mask_t, other=0.0).to(tl.float32)
            invf = tl.load(INVF_ptr + offs_p, mask=is_c, other=0.0).to(tl.float32)
            ang = clk[:, None] * invf[None, :]
            cp, sp = tl.cos(ang), tl.sin(ang)
            kn0, kn1 = kh0 * kw0, kh1 * kw1
            ky0 = kn0 * cp - kn1 * sp
            ky1 = kn0 * sp + kn1 * cp
            dphi = tl.sum(tl.where(mask, (dky1 * ky0 - dky0 * ky1) * invf[None, :], 0.0), axis=1)
            dclk_k = dclk_k + dphi
            dkn0 = tl.where(mask, dky0 * cp + dky1 * sp, 0.0)
            dkn1 = tl.where(mask, -dky0 * sp + dky1 * cp, 0.0)
            tl.atomic_add(DKW_NV_ptr + (2 * offs_p), tl.sum(dkn0 * kh0, axis=0), mask=is_c)
            tl.atomic_add(DKW_NV_ptr + (2 * offs_p) + 1, tl.sum(dkn1 * kh1, axis=0), mask=is_c)

        dkh0, dkh1 = dkn0 * kw0, dkn1 * kw1
        kdot = (tl.sum(dkh0 * kh0 + dkh1 * kh1, axis=1) * (1.0 / D_C))[:, None]
        tl.store(DKIN_ptr + dk_row, inv_rk * (dkh0 - kh0 * kdot), mask=mask)
        tl.store(DKIN_ptr + dk_row + 1, inv_rk * (dkh1 - kh1 * kdot), mask=mask)
        tl.atomic_add(DCLK_ptr + c_off, dclk_k, mask=mask_t)

    @triton.jit
    def _gqa_dekker_pack_q_bwd_kernel(
        DQOUT_ptr,
        QIN_ptr,
        QW_NOPE_ptr,
        QW_CHRON_ptr,
        QW_NV_ptr,
        CLK_ptr,
        LAMQ_ptr,
        LREF_ptr,
        INVF_ptr,
        SSMAX_ptr,
        DQIN_ptr,
        DQW_NOPE_ptr,
        DQW_CHRON_ptr,
        DQW_NV_ptr,
        DCLK_ptr,
        DLAMQ_ptr,
        DSSMAX_ptr,
        stride_qb,
        stride_qt,
        stride_dqb,
        stride_dqt,
        stride_qob,
        stride_qoh,
        stride_qot,
        T,
        s_bf16,
        z_scale,
        scale_q,
        eps,
        N_NOPE_Q: tl.constexpr,
        N_VAULT_Q: tl.constexpr,
        H_Q: tl.constexpr,
        H_KV: tl.constexpr,
        G: tl.constexpr,
        D_HEAD: tl.constexpr,
        D_C: tl.constexpr,
        P_C: tl.constexpr,
        P_PAD: tl.constexpr,
        BLOCK_T: tl.constexpr,
        SPLIT_BF16: tl.constexpr,
    ):
        pid_t = tl.program_id(0)
        pid_bh = tl.program_id(1)
        b = pid_bh // H_Q
        hq = pid_bh % H_Q
        hk = hq // G

        offs_t = pid_t * BLOCK_T + tl.arange(0, BLOCK_T)
        offs_t64 = offs_t.to(tl.int64)
        mask_t = offs_t < T
        offs_p = tl.arange(0, P_PAD)
        is_c = offs_p < P_C
        mask = mask_t[:, None] & is_c[None, :]
        p2 = (2 * offs_p)[None, :]

        in_off = hq * D_C + p2
        q_row = b * stride_qb + offs_t64[:, None] * stride_qt + in_off
        dq_row = b * stride_dqb + offs_t64[:, None] * stride_dqt + in_off
        qo_base = b * stride_qob + hq * stride_qoh + offs_t64[:, None] * stride_qot
        qo_t = b * stride_qob + hq * stride_qoh + offs_t64 * stride_qot

        dqy0 = tl.load(DQOUT_ptr + qo_base + p2, mask=mask, other=0.0).to(tl.float32)
        dqy1 = tl.load(DQOUT_ptr + qo_base + p2 + 1, mask=mask, other=0.0).to(tl.float32)
        q0 = tl.load(QIN_ptr + q_row, mask=mask, other=0.0).to(tl.float32)
        q1 = tl.load(QIN_ptr + q_row + 1, mask=mask, other=0.0).to(tl.float32)
        inv_rq = tl.rsqrt(tl.sum(q0 * q0 + q1 * q1, axis=1) * (1.0 / D_C) + eps)[:, None]
        qh0, qh1 = q0 * inv_rq, q1 * inv_rq

        if hq < N_NOPE_Q:
            qw0 = tl.load(QW_NOPE_ptr + p2, mask=is_c[None, :], other=0.0).to(tl.float32)
            qw1 = tl.load(QW_NOPE_ptr + p2 + 1, mask=is_c[None, :], other=0.0).to(tl.float32)
            ssm = tl.load(SSMAX_ptr + hq * T + offs_t64, mask=mask_t, other=1.0).to(tl.float32)[:, None]
            sc = scale_q * ssm
            dssm = tl.sum(tl.where(mask, (dqy0 * qh0 * qw0 + dqy1 * qh1 * qw1) * scale_q, 0.0), axis=1)
            tl.atomic_add(DSSMAX_ptr + hq * T + offs_t64, dssm, mask=mask_t)
            dqn0 = tl.where(mask, dqy0 * sc, 0.0)
            dqn1 = tl.where(mask, dqy1 * sc, 0.0)
            tl.atomic_add(DQW_NOPE_ptr + (2 * offs_p), tl.sum(dqn0 * qh0, axis=0), mask=is_c)
            tl.atomic_add(DQW_NOPE_ptr + (2 * offs_p) + 1, tl.sum(dqn1 * qh1, axis=0), mask=is_c)
            dqh0, dqh1 = dqn0 * qw0, dqn1 * qw1
            qdot = (tl.sum(dqh0 * qh0 + dqh1 * qh1, axis=1) * (1.0 / D_C))[:, None]
            tl.store(DQIN_ptr + dq_row, inv_rq * (dqh0 - qh0 * qdot), mask=mask)
            tl.store(DQIN_ptr + dq_row + 1, inv_rq * (dqh1 - qh1 * qdot), mask=mask)
        else:
            c_off = (b * H_KV + hk) * T + offs_t64
            clk = tl.load(CLK_ptr + c_off, mask=mask_t, other=0.0).to(tl.float32)
            dclk_q = tl.zeros([BLOCK_T], dtype=tl.float32)
            if hq < N_VAULT_Q:
                qw0 = tl.load(QW_CHRON_ptr + p2, mask=is_c[None, :], other=0.0).to(tl.float32)
                qw1 = tl.load(QW_CHRON_ptr + p2 + 1, mask=is_c[None, :], other=0.0).to(tl.float32)
                ssm = tl.load(SSMAX_ptr + hq * T + offs_t64, mask=mask_t, other=1.0).to(tl.float32)[:, None]
                sc = scale_q * ssm
                dssm = tl.sum(tl.where(mask, (dqy0 * qh0 * qw0 + dqy1 * qh1 * qw1) * scale_q, 0.0), axis=1)
                tl.atomic_add(DSSMAX_ptr + hq * T + offs_t64, dssm, mask=mask_t)
                dqn0 = tl.where(mask, dqy0 * sc, 0.0)
                dqn1 = tl.where(mask, dqy1 * sc, 0.0)
                tl.atomic_add(DQW_CHRON_ptr + (2 * offs_p), tl.sum(dqn0 * qh0, axis=0), mask=is_c)
                tl.atomic_add(DQW_CHRON_ptr + (2 * offs_p) + 1, tl.sum(dqn1 * qh1, axis=0), mask=is_c)
            else:
                qw0 = tl.load(QW_NV_ptr + p2, mask=is_c[None, :], other=0.0).to(tl.float32)
                qw1 = tl.load(QW_NV_ptr + p2 + 1, mask=is_c[None, :], other=0.0).to(tl.float32)
                invf = tl.load(INVF_ptr + offs_p, mask=is_c, other=0.0).to(tl.float32)
                ang = clk[:, None] * invf[None, :]
                cp, sp = tl.cos(ang), tl.sin(ang)
                qn0, qn1 = qh0 * qw0, qh1 * qw1
                qy0 = (qn0 * cp - qn1 * sp) * scale_q
                qy1 = (qn0 * sp + qn1 * cp) * scale_q
                dphi = tl.sum(tl.where(mask, (dqy1 * qy0 - dqy0 * qy1) * invf[None, :], 0.0), axis=1)
                dclk_q = dclk_q + dphi
                dqn0 = tl.where(mask, (dqy0 * cp + dqy1 * sp) * scale_q, 0.0)
                dqn1 = tl.where(mask, (-dqy0 * sp + dqy1 * cp) * scale_q, 0.0)
                tl.atomic_add(DQW_NV_ptr + (2 * offs_p), tl.sum(dqn0 * qh0, axis=0), mask=is_c)
                tl.atomic_add(DQW_NV_ptr + (2 * offs_p) + 1, tl.sum(dqn1 * qh1, axis=0), mask=is_c)

            dqh0, dqh1 = dqn0 * qw0, dqn1 * qw1
            qdot = (tl.sum(dqh0 * qh0 + dqh1 * qh1, axis=1) * (1.0 / D_C))[:, None]
            tl.store(DQIN_ptr + dq_row, inv_rq * (dqh0 - qh0 * qdot), mask=mask)
            tl.store(DQIN_ptr + dq_row + 1, inv_rq * (dqh1 - qh1 * qdot), mask=mask)

            # Dekker tail backward wrt (lam_q, clk): q_tail = [-r_eff*zk, r_h*s, q2_detached, r_h*s]
            lam_q = tl.load(LAMQ_ptr + b * H_Q + hq).to(tl.float32)
            lref = tl.load(LREF_ptr + hk).to(tl.float32)
            lref_s = tl.maximum(lref, 1e-12)
            r_h = lam_q / lref_s
            if SPLIT_BF16:
                r_eff_val = (r_h * s_bf16).to(tl.bfloat16).to(tl.float32) / s_bf16
            else:
                r_eff_val = r_h

            dq0 = tl.load(DQOUT_ptr + qo_t + D_C + 0, mask=mask_t, other=0.0).to(tl.float32)
            dq1 = tl.load(DQOUT_ptr + qo_t + D_C + 1, mask=mask_t, other=0.0).to(tl.float32)
            dq3 = tl.load(DQOUT_ptr + qo_t + D_C + 3, mask=mask_t, other=0.0).to(tl.float32)

            # d(-r_eff * (lref * clk * z_scale)) / dclk = -r_eff_val * lref * z_scale
            dclk_q = dclk_q - dq0 * (r_eff_val * lref * z_scale)
            tl.atomic_add(DCLK_ptr + c_off, dclk_q, mask=mask_t)

            # d(-r_eff * zk)/dlam_q = -clk * z_scale; d(r_h * s_bf16)/dlam_q = s_bf16 / lref_s
            dlam_t = tl.where(mask_t, -dq0 * (clk * z_scale) + (dq1 + dq3) * (s_bf16 / lref_s), 0.0)
            tl.atomic_add(DLAMQ_ptr + b * H_Q + hq, tl.sum(dlam_t, axis=0))


def _can_use_triton_gqa(q_in: torch.Tensor, d_head: int) -> bool:
    return bool(HAS_TRITON and q_in.is_cuda and d_head in (64, 128))


@torch.library.custom_op("kairos_lm::gqa_dekker_pack", mutates_args=())
def _gqa_dekker_pack_op(
    q_in: torch.Tensor,
    k_in: torch.Tensor,
    qw_nope: torch.Tensor,
    qw_chron: torch.Tensor,
    qw_nv: torch.Tensor,
    kw_vault: torch.Tensor,
    kw_nv: torch.Tensor,
    clock_kv: torch.Tensor,
    lam_q: torch.Tensor,
    lam_ref_kv: torch.Tensor,
    inv_freq: torch.Tensor,
    ssmax_vault: torch.Tensor,
    n_nope_q: int,
    n_vault_kv: int,
    n_q_heads: int,
    n_kv_heads: int,
    d_head: int,
) -> Tuple[torch.Tensor, torch.Tensor]:
    split_bf16 = q_in.dtype == torch.bfloat16
    if not _can_use_triton_gqa(q_in, d_head):
        return _pytorch_gqa_dekker_pack_ref(
            q_in,
            k_in,
            qw_nope,
            qw_chron,
            qw_nv,
            kw_vault,
            kw_nv,
            clock_kv,
            lam_q,
            lam_ref_kv,
            inv_freq,
            ssmax_vault,
            n_nope_q,
            n_vault_kv,
            n_q_heads,
            n_kv_heads,
            d_head,
            split_bf16=split_bf16,
        )

    B, T, _ = q_in.shape
    d_c = d_head - 4
    G = n_q_heads // n_kv_heads
    n_vault_q = n_vault_kv * G
    p_c = d_c // 2
    p_pad = 32 if p_c <= 32 else 64
    block_t = 32 if d_head <= 64 else 16
    s_bf16 = _S_BF16_MAP[d_head]
    z_scale = math.sqrt(float(d_head)) / s_bf16
    scale_q = math.sqrt(float(d_head) / float(d_c))

    clock_c = clock_kv.contiguous()
    lamq_c = lam_q.contiguous()
    lref_c = lam_ref_kv.contiguous()
    invf_c = inv_freq.contiguous()
    ssm_c = ssmax_vault.contiguous()

    q_out = torch.empty((B, n_q_heads, T, d_head), device=q_in.device, dtype=q_in.dtype)
    k_out = torch.empty((B, n_kv_heads, T, d_head), device=k_in.device, dtype=k_in.dtype)

    grid_k = (triton.cdiv(T, block_t), B * n_kv_heads)
    _gqa_dekker_pack_k_fwd_kernel[grid_k](
        k_in,
        kw_vault,
        kw_nv,
        clock_c,
        lref_c,
        invf_c,
        k_out,
        k_in.stride(0),
        k_in.stride(1),
        k_out.stride(0),
        k_out.stride(1),
        k_out.stride(2),
        T,
        s_bf16,
        z_scale,
        1e-6,
        N_VAULT_KV=n_vault_kv,
        H_KV=n_kv_heads,
        D_HEAD=d_head,
        D_C=d_c,
        P_C=p_c,
        P_PAD=p_pad,
        BLOCK_T=block_t,
        SPLIT_BF16=split_bf16,
        num_warps=4,
    )
    grid_q = (triton.cdiv(T, block_t), B * n_q_heads)
    _gqa_dekker_pack_q_fwd_kernel[grid_q](
        q_in,
        qw_nope,
        qw_chron,
        qw_nv,
        clock_c,
        lamq_c,
        lref_c,
        invf_c,
        ssm_c,
        q_out,
        q_in.stride(0),
        q_in.stride(1),
        q_out.stride(0),
        q_out.stride(1),
        q_out.stride(2),
        T,
        s_bf16,
        z_scale,
        scale_q,
        1e-6,
        N_NOPE_Q=n_nope_q,
        N_VAULT_Q=n_vault_q,
        H_Q=n_q_heads,
        H_KV=n_kv_heads,
        G=G,
        D_HEAD=d_head,
        D_C=d_c,
        P_C=p_c,
        P_PAD=p_pad,
        BLOCK_T=block_t,
        SPLIT_BF16=split_bf16,
        num_warps=4,
    )
    return q_out, k_out


@_gqa_dekker_pack_op.register_fake
def _gqa_dekker_pack_fake(
    q_in,
    k_in,
    qw_nope,
    qw_chron,
    qw_nv,
    kw_vault,
    kw_nv,
    clock_kv,
    lam_q,
    lam_ref_kv,
    inv_freq,
    ssmax_vault,
    n_nope_q: int,
    n_vault_kv: int,
    n_q_heads: int,
    n_kv_heads: int,
    d_head: int,
):
    B, T, _ = q_in.shape
    return (
        q_in.new_empty((B, n_q_heads, T, d_head)),
        k_in.new_empty((B, n_kv_heads, T, d_head)),
    )


@torch.library.custom_op("kairos_lm::gqa_dekker_pack_bwd", mutates_args=())
def _gqa_dekker_pack_bwd_op(
    dq_out: torch.Tensor,
    dk_out: torch.Tensor,
    q_in: torch.Tensor,
    k_in: torch.Tensor,
    qw_nope: torch.Tensor,
    qw_chron: torch.Tensor,
    qw_nv: torch.Tensor,
    kw_vault: torch.Tensor,
    kw_nv: torch.Tensor,
    clock_kv: torch.Tensor,
    lam_q: torch.Tensor,
    lam_ref_kv: torch.Tensor,
    inv_freq: torch.Tensor,
    ssmax_vault: torch.Tensor,
    n_nope_q: int,
    n_vault_kv: int,
    n_q_heads: int,
    n_kv_heads: int,
    d_head: int,
) -> Tuple[
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
]:
    split_bf16 = q_in.dtype == torch.bfloat16
    if not _can_use_triton_gqa(q_in, d_head):
        with torch.enable_grad():
            t_in = [
                q_in.detach().requires_grad_(True),
                k_in.detach().requires_grad_(True),
                qw_nope.detach().requires_grad_(True),
                qw_chron.detach().requires_grad_(True),
                qw_nv.detach().requires_grad_(True),
                kw_vault.detach().requires_grad_(True),
                kw_nv.detach().requires_grad_(True),
                clock_kv.detach().requires_grad_(True),
                lam_q.detach().requires_grad_(True),
                ssmax_vault.detach().requires_grad_(True),
            ]
            qf, kf = _pytorch_gqa_dekker_pack_ref(
                t_in[0],
                t_in[1],
                t_in[2],
                t_in[3],
                t_in[4],
                t_in[5],
                t_in[6],
                t_in[7],
                t_in[8],
                lam_ref_kv.detach(),
                inv_freq.detach(),
                t_in[9],
                n_nope_q,
                n_vault_kv,
                n_q_heads,
                n_kv_heads,
                d_head,
                split_bf16=split_bf16,
            )
            grads = torch.autograd.grad(
                (qf, kf),
                t_in,
                grad_outputs=(dq_out, dk_out),
                allow_unused=True,
            )
        return tuple(
            (g if g is not None else torch.zeros_like(orig))
            for g, orig in zip(grads, [q_in, k_in, qw_nope, qw_chron, qw_nv, kw_vault, kw_nv, clock_kv, lam_q, ssmax_vault])
        )

    B, T, _ = q_in.shape
    d_c = d_head - 4
    G = n_q_heads // n_kv_heads
    n_vault_q = n_vault_kv * G
    p_c = d_c // 2
    p_pad = 32 if p_c <= 32 else 64
    block_t = 32 if d_head <= 64 else 16
    s_bf16 = _S_BF16_MAP[d_head]
    z_scale = math.sqrt(float(d_head)) / s_bf16
    scale_q = math.sqrt(float(d_head) / float(d_c))

    dqo_c = dq_out.contiguous()
    dko_c = dk_out.contiguous()
    clock_c = clock_kv.contiguous()
    lamq_c = lam_q.contiguous()
    lref_c = lam_ref_kv.contiguous()
    invf_c = inv_freq.contiguous()
    ssm_c = ssmax_vault.contiguous()

    dq_in = torch.empty(q_in.shape, device=q_in.device, dtype=q_in.dtype)
    dk_in = torch.empty(k_in.shape, device=k_in.device, dtype=k_in.dtype)
    dqw_nope = torch.zeros(qw_nope.shape, device=q_in.device, dtype=torch.float32)
    dqw_chron = torch.zeros(qw_chron.shape, device=q_in.device, dtype=torch.float32)
    dqw_nv = torch.zeros(qw_nv.shape, device=q_in.device, dtype=torch.float32)
    dkw_v = torch.zeros(kw_vault.shape, device=q_in.device, dtype=torch.float32)
    dkw_nv = torch.zeros(kw_nv.shape, device=q_in.device, dtype=torch.float32)
    dclock = torch.zeros(clock_c.shape, device=q_in.device, dtype=torch.float32)
    dlamq = torch.zeros(lamq_c.shape, device=q_in.device, dtype=torch.float32)
    dssmax = torch.zeros(ssm_c.shape, device=q_in.device, dtype=torch.float32)

    grid_k = (triton.cdiv(T, block_t), B * n_kv_heads)
    _gqa_dekker_pack_k_bwd_kernel[grid_k](
        dko_c,
        k_in,
        kw_vault,
        kw_nv,
        clock_c,
        lref_c,
        invf_c,
        dk_in,
        dkw_v,
        dkw_nv,
        dclock,
        k_in.stride(0),
        k_in.stride(1),
        dk_in.stride(0),
        dk_in.stride(1),
        dko_c.stride(0),
        dko_c.stride(1),
        dko_c.stride(2),
        T,
        z_scale,
        1e-6,
        N_VAULT_KV=n_vault_kv,
        H_KV=n_kv_heads,
        D_HEAD=d_head,
        D_C=d_c,
        P_C=p_c,
        P_PAD=p_pad,
        BLOCK_T=block_t,
        num_warps=4,
    )
    grid_q = (triton.cdiv(T, block_t), B * n_q_heads)
    _gqa_dekker_pack_q_bwd_kernel[grid_q](
        dqo_c,
        q_in,
        qw_nope,
        qw_chron,
        qw_nv,
        clock_c,
        lamq_c,
        lref_c,
        invf_c,
        ssm_c,
        dq_in,
        dqw_nope,
        dqw_chron,
        dqw_nv,
        dclock,
        dlamq,
        dssmax,
        q_in.stride(0),
        q_in.stride(1),
        dq_in.stride(0),
        dq_in.stride(1),
        dqo_c.stride(0),
        dqo_c.stride(1),
        dqo_c.stride(2),
        T,
        s_bf16,
        z_scale,
        scale_q,
        1e-6,
        N_NOPE_Q=n_nope_q,
        N_VAULT_Q=n_vault_q,
        H_Q=n_q_heads,
        H_KV=n_kv_heads,
        G=G,
        D_HEAD=d_head,
        D_C=d_c,
        P_C=p_c,
        P_PAD=p_pad,
        BLOCK_T=block_t,
        SPLIT_BF16=split_bf16,
        num_warps=4,
    )
    return (
        dq_in,
        dk_in,
        dqw_nope.to(qw_nope.dtype),
        dqw_chron.to(qw_chron.dtype),
        dqw_nv.to(qw_nv.dtype),
        dkw_v.to(kw_vault.dtype),
        dkw_nv.to(kw_nv.dtype),
        dclock.to(clock_kv.dtype),
        dlamq.to(lam_q.dtype),
        dssmax.to(ssmax_vault.dtype),
    )


@_gqa_dekker_pack_bwd_op.register_fake
def _gqa_dekker_pack_bwd_fake(
    dq_out,
    dk_out,
    q_in,
    k_in,
    qw_nope,
    qw_chron,
    qw_nv,
    kw_vault,
    kw_nv,
    clock_kv,
    lam_q,
    lam_ref_kv,
    inv_freq,
    ssmax_vault,
    n_nope_q: int,
    n_vault_kv: int,
    n_q_heads: int,
    n_kv_heads: int,
    d_head: int,
):
    return (
        torch.empty(q_in.shape, device=q_in.device, dtype=q_in.dtype),
        torch.empty(k_in.shape, device=k_in.device, dtype=k_in.dtype),
        torch.empty(qw_nope.shape, device=qw_nope.device, dtype=qw_nope.dtype),
        torch.empty(qw_chron.shape, device=qw_chron.device, dtype=qw_chron.dtype),
        torch.empty(qw_nv.shape, device=qw_nv.device, dtype=qw_nv.dtype),
        torch.empty(kw_vault.shape, device=kw_vault.device, dtype=kw_vault.dtype),
        torch.empty(kw_nv.shape, device=kw_nv.device, dtype=kw_nv.dtype),
        torch.empty(clock_kv.shape, device=clock_kv.device, dtype=clock_kv.dtype),
        torch.empty(lam_q.shape, device=lam_q.device, dtype=lam_q.dtype),
        torch.empty(ssmax_vault.shape, device=ssmax_vault.device, dtype=ssmax_vault.dtype),
    )


def _setup_gqa_ctx(ctx, inputs, output):
    (
        q_in,
        k_in,
        qw_nope,
        qw_chron,
        qw_nv,
        kw_vault,
        kw_nv,
        clock_kv,
        lam_q,
        lam_ref_kv,
        inv_freq,
        ssmax_vault,
        n_nope_q,
        n_vault_kv,
        n_q_heads,
        n_kv_heads,
        d_head,
    ) = inputs
    ctx.save_for_backward(
        q_in, k_in, qw_nope, qw_chron, qw_nv, kw_vault, kw_nv, clock_kv, lam_q, lam_ref_kv, inv_freq, ssmax_vault
    )
    ctx.meta = (n_nope_q, n_vault_kv, n_q_heads, n_kv_heads, d_head)


def _backward_gqa(ctx, dq_out, dk_out):
    q_in, k_in, qw_nope, qw_chron, qw_nv, kw_vault, kw_nv, clock_kv, lam_q, lam_ref_kv, inv_freq, ssmax_vault = (
        ctx.saved_tensors
    )
    n_nope_q, n_vault_kv, n_q_heads, n_kv_heads, d_head = ctx.meta
    dq_in, dk_in, dqw_n, dqw_c, dqw_nv, dkw_v, dkw_nv, dclk, dlamq, dssm = _gqa_dekker_pack_bwd_op(
        dq_out,
        dk_out,
        q_in,
        k_in,
        qw_nope,
        qw_chron,
        qw_nv,
        kw_vault,
        kw_nv,
        clock_kv,
        lam_q,
        lam_ref_kv,
        inv_freq,
        ssmax_vault,
        n_nope_q,
        n_vault_kv,
        n_q_heads,
        n_kv_heads,
        d_head,
    )
    return (dq_in, dk_in, dqw_n, dqw_c, dqw_nv, dkw_v, dkw_nv, dclk, dlamq, None, None, dssm, None, None, None, None, None)


_gqa_dekker_pack_op.register_autograd(_backward_gqa, setup_context=_setup_gqa_ctx)


def kairos_gqa_dekker_pack(
    q_in: torch.Tensor,
    k_in: torch.Tensor,
    qw_nope: torch.Tensor,
    qw_chron: torch.Tensor,
    qw_nv: torch.Tensor,
    kw_vault: torch.Tensor,
    kw_nv: torch.Tensor,
    clock_kv: torch.Tensor,
    lam_q: torch.Tensor,
    lam_ref_kv: torch.Tensor,
    inv_freq: torch.Tensor,
    ssmax_vault: torch.Tensor,
    *,
    n_nope_q: int,
    n_vault_kv: int,
    n_q_heads: int,
    n_kv_heads: int,
    d_head: int,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Fused GQA Dekker QK packer (`0` Dynamo breaks, exact fp32 GPU/CPU parity, `d_head in {64, 128}`)."""
    if not _can_use_triton_gqa(q_in, d_head):
        return _pytorch_gqa_dekker_pack_ref(
            q_in,
            k_in,
            qw_nope,
            qw_chron,
            qw_nv,
            kw_vault,
            kw_nv,
            clock_kv,
            lam_q,
            lam_ref_kv,
            inv_freq,
            ssmax_vault,
            n_nope_q,
            n_vault_kv,
            n_q_heads,
            n_kv_heads,
            d_head,
            split_bf16=(q_in.dtype == torch.bfloat16),
        )
    return _gqa_dekker_pack_op(
        q_in,
        k_in,
        qw_nope,
        qw_chron,
        qw_nv,
        kw_vault,
        kw_nv,
        clock_kv,
        lam_q,
        lam_ref_kv,
        inv_freq,
        ssmax_vault,
        n_nope_q,
        n_vault_kv,
        n_q_heads,
        n_kv_heads,
        d_head,
    )


# ---------------------------------------------------------------------------
# Fair, CUDAGraph-Safe Triton Split-K FlashDecoding (`BF16` & Hybrid `124 FP8 + 4 BF16` Vault)
# ---------------------------------------------------------------------------

if HAS_TRITON:

    @triton.jit
    def _gqa_flash_decode_splitk_kernel(
        Q_ptr,
        K_ptr,
        V_ptr,
        OP_ptr,
        LSE_ptr,
        stride_qb,
        stride_qh,
        stride_kb,
        stride_kh,
        stride_kn,
        stride_vb,
        stride_vh,
        stride_vn,
        stride_ob,
        stride_oh,
        stride_os,
        stride_lb,
        stride_lh,
        L,
        sm_scale,
        H_KV: tl.constexpr,
        G: tl.constexpr,
        G_PAD: tl.constexpr,
        D: tl.constexpr,
        S: tl.constexpr,
        BLOCK_N: tl.constexpr,
        USE_IEEE: tl.constexpr,
    ):
        pid_s = tl.program_id(0)
        pid_bh = tl.program_id(1)
        b = (pid_bh // H_KV).to(tl.int64)
        hk = (pid_bh % H_KV).to(tl.int64)
        s64 = pid_s.to(tl.int64)

        blocks_total = tl.cdiv(L, BLOCK_N)
        blocks_per_split = tl.cdiv(blocks_total, S)
        start_n = pid_s * blocks_per_split * BLOCK_N
        end_n = tl.minimum(start_n + blocks_per_split * BLOCK_N, L)

        offs_g = tl.arange(0, G_PAD)
        mask_g = offs_g < G
        offs_d = tl.arange(0, D)
        hq_idx = (hk * G + offs_g).to(tl.int64)

        q_ptrs = Q_ptr + b * stride_qb + hq_idx[:, None] * stride_qh + offs_d[None, :]
        q_mat = tl.load(q_ptrs, mask=mask_g[:, None], other=0.0)

        m_i = tl.full([G_PAD], -float("inf"), dtype=tl.float32)
        l_i = tl.zeros([G_PAD], dtype=tl.float32)
        acc = tl.zeros([G_PAD, D], dtype=tl.float32)

        k_base = K_ptr + b * stride_kb + hk * stride_kh
        v_base = V_ptr + b * stride_vb + hk * stride_vh

        for n_blk in range(start_n, end_n, BLOCK_N):
            offs_n = n_blk + tl.arange(0, BLOCK_N)
            mask_n = offs_n < end_n
            offs_n64 = offs_n.to(tl.int64)
            k_tile = tl.load(k_base + offs_n64[:, None] * stride_kn + offs_d[None, :], mask=mask_n[:, None], other=0.0)
            if USE_IEEE:
                qk = tl.dot(q_mat, tl.trans(k_tile), input_precision="ieee", out_dtype=tl.float32) * sm_scale
            else:
                qk = tl.dot(q_mat, tl.trans(k_tile), out_dtype=tl.float32) * sm_scale
            qk = tl.where(mask_n[None, :], qk, -float("inf"))
            m_ij = tl.max(qk, axis=1)
            m_new = tl.maximum(m_i, m_ij)
            alpha = tl.where(m_i == -float("inf"), 0.0, tl.exp(m_i - m_new))
            p = tl.exp(qk - m_new[:, None])
            l_i = l_i * alpha + tl.sum(p, axis=1)
            v_tile = tl.load(v_base + offs_n64[:, None] * stride_vn + offs_d[None, :], mask=mask_n[:, None], other=0.0)
            if USE_IEEE:
                pv = tl.dot(p.to(v_tile.dtype), v_tile, input_precision="ieee", out_dtype=tl.float32)
            else:
                pv = tl.dot(p.to(v_tile.dtype), v_tile, out_dtype=tl.float32)
            acc = acc * alpha[:, None] + pv
            m_i = m_new

        valid = l_i > 0.0
        o_out = tl.where(valid[:, None], acc / tl.maximum(l_i[:, None], 1e-20), 0.0)
        lse_out = tl.where(valid, m_i + tl.log(tl.maximum(l_i, 1e-20)), -float("inf"))

        o_ptrs = OP_ptr + b * stride_ob + hq_idx[:, None] * stride_oh + s64 * stride_os + offs_d[None, :]
        l_ptrs = LSE_ptr + b * stride_lb + hq_idx * stride_lh + s64
        tl.store(o_ptrs, o_out, mask=mask_g[:, None])
        tl.store(l_ptrs, lse_out, mask=mask_g)

    @triton.jit
    def _gqa_flash_decode_splitk_fp8_hybrid_kernel(
        Q_ptr,
        KFP8_ptr,
        KSC_ptr,
        KTAIL_ptr,
        VFP8_ptr,
        VSC_ptr,
        OP_ptr,
        LSE_ptr,
        stride_qb,
        stride_qh,
        stride_kfb,
        stride_kfh,
        stride_kfn,
        stride_ksb,
        stride_ksh,
        stride_ksn,
        stride_ktb,
        stride_kth,
        stride_ktn,
        stride_vfb,
        stride_vfh,
        stride_vfn,
        stride_vsb,
        stride_vsh,
        stride_vsn,
        stride_ob,
        stride_oh,
        stride_os,
        stride_lb,
        stride_lh,
        L,
        sm_scale,
        H_KV: tl.constexpr,
        G: tl.constexpr,
        G_PAD: tl.constexpr,
        D: tl.constexpr,
        D_C: tl.constexpr,
        S: tl.constexpr,
        BLOCK_N: tl.constexpr,
        K_ALIGNED_D: tl.constexpr,
    ):
        """Fused Split-K FlashDecoding directly over `D_C FP8 E4M3 + 4 BF16` Dekker Vault K & `FP8` V (zero dequant HBM!)."""
        pid_s = tl.program_id(0)
        pid_bh = tl.program_id(1)
        b = (pid_bh // H_KV).to(tl.int64)
        hk = (pid_bh % H_KV).to(tl.int64)
        s64 = pid_s.to(tl.int64)

        blocks_total = tl.cdiv(L, BLOCK_N)
        blocks_per_split = tl.cdiv(blocks_total, S)
        start_n = pid_s * blocks_per_split * BLOCK_N
        end_n = tl.minimum(start_n + blocks_per_split * BLOCK_N, L)

        offs_g = tl.arange(0, G_PAD)
        mask_g = offs_g < G
        offs_d = tl.arange(0, D)
        is_c = offs_d < D_C
        hq_idx = (hk * G + offs_g).to(tl.int64)

        # Load content Q padded with 4 zeros (for TensorCore dot) + exact fp32 4-channel Dekker tail
        q_row = Q_ptr + b * stride_qb + hq_idx * stride_qh
        q_c = tl.load(q_row[:, None] + offs_d[None, :], mask=(mask_g[:, None] & is_c[None, :]), other=0.0).to(tl.bfloat16)
        qt0 = tl.load(q_row + D_C + 0, mask=mask_g, other=0.0).to(tl.float32)
        qt1 = tl.load(q_row + D_C + 1, mask=mask_g, other=0.0).to(tl.float32)
        qt2 = tl.load(q_row + D_C + 2, mask=mask_g, other=0.0).to(tl.float32)
        qt3 = tl.load(q_row + D_C + 3, mask=mask_g, other=0.0).to(tl.float32)

        m_i = tl.full([G_PAD], -float("inf"), dtype=tl.float32)
        l_i = tl.zeros([G_PAD], dtype=tl.float32)
        acc = tl.zeros([G_PAD, D], dtype=tl.float32)

        kf_base = KFP8_ptr + b * stride_kfb + hk * stride_kfh
        ks_base = KSC_ptr + b * stride_ksb + hk * stride_ksh
        kt_base = KTAIL_ptr + b * stride_ktb + hk * stride_kth
        vf_base = VFP8_ptr + b * stride_vfb + hk * stride_vfh
        vs_base = VSC_ptr + b * stride_vsb + hk * stride_vsh

        for n_blk in range(start_n, end_n, BLOCK_N):
            offs_n = n_blk + tl.arange(0, BLOCK_N)
            mask_n = offs_n < end_n
            offs_n64 = offs_n.to(tl.int64)

            k_sc = tl.load(ks_base + offs_n64 * stride_ksn, mask=mask_n, other=0.0).to(tl.float32)
            if K_ALIGNED_D:
                # 128-byte aligned vectorized load (cols D_C..D-1 are zero; q_c already zero there!)
                k_c_raw = tl.load(kf_base + offs_n64[:, None] * stride_kfn + offs_d[None, :], mask=mask_n[:, None], other=0.0).to(tl.bfloat16)
            else:
                k_c_raw = tl.load(
                    kf_base + offs_n64[:, None] * stride_kfn + offs_d[None, :],
                    mask=(mask_n[:, None] & is_c[None, :]),
                    other=0.0,
                ).to(tl.bfloat16)
            # Factor per-token k_sc AFTER dot product (8x less ALU than scaling 128 elems before dot!)
            qk_c = tl.dot(q_c, tl.trans(k_c_raw), out_dtype=tl.float32) * k_sc[None, :]

            kt_off = kt_base + offs_n64 * stride_ktn
            kt0 = tl.load(kt_off + 0, mask=mask_n, other=0.0).to(tl.float32)
            kt1 = tl.load(kt_off + 1, mask=mask_n, other=0.0).to(tl.float32)
            kt2 = tl.load(kt_off + 2, mask=mask_n, other=0.0).to(tl.float32)
            kt3 = tl.load(kt_off + 3, mask=mask_n, other=0.0).to(tl.float32)
            qk_t = qt0[:, None] * kt0[None, :] + qt1[:, None] * kt1[None, :] + qt2[:, None] * kt2[None, :] + qt3[:, None] * kt3[None, :]

            qk = (qk_c + qk_t) * sm_scale
            qk = tl.where(mask_n[None, :], qk, -float("inf"))
            m_ij = tl.max(qk, axis=1)
            m_new = tl.maximum(m_i, m_ij)
            alpha = tl.where(m_i == -float("inf"), 0.0, tl.exp(m_i - m_new))
            p = tl.exp(qk - m_new[:, None])
            l_i = l_i * alpha + tl.sum(p, axis=1)

            # Factor per-token v_sc onto p BEFORE dot product (8x less ALU than scaling 128-wide V tile!)
            v_sc = tl.load(vs_base + offs_n64 * stride_vsn, mask=mask_n, other=0.0).to(tl.float32)
            p_v = (p * v_sc[None, :]).to(tl.bfloat16)
            v_raw = tl.load(vf_base + offs_n64[:, None] * stride_vfn + offs_d[None, :], mask=mask_n[:, None], other=0.0).to(tl.bfloat16)
            acc = acc * alpha[:, None] + tl.dot(p_v, v_raw, out_dtype=tl.float32)
            m_i = m_new

        valid = l_i > 0.0
        o_out = tl.where(valid[:, None], acc / tl.maximum(l_i[:, None], 1e-20), 0.0)
        lse_out = tl.where(valid, m_i + tl.log(tl.maximum(l_i, 1e-20)), -float("inf"))

        o_ptrs = OP_ptr + b * stride_ob + hq_idx[:, None] * stride_oh + s64 * stride_os + offs_d[None, :]
        l_ptrs = LSE_ptr + b * stride_lb + hq_idx * stride_lh + s64
        tl.store(o_ptrs, o_out, mask=mask_g[:, None])
        tl.store(l_ptrs, lse_out, mask=mask_g)


def _choose_decode_splits(B: int, H_kv: int, L: int, block_n: int = 128) -> int:
    """Pick static Split-K factor saturating H100's 132 SMs (`~256` active blocks, power-of-two)."""
    max_splits = max(1, (L + block_n - 1) // block_n)
    target_blocks = 256
    raw = max(1, (target_blocks + (B * H_kv) - 1) // max(1, B * H_kv))
    s = 1
    while s < raw and s < 32:
        s *= 2
    return min(s, max_splits)


@torch.library.custom_op("kairos_lm::gqa_decode_attn", mutates_args=())
def _gqa_decode_attn_op(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    num_splits: int = 0,
) -> torch.Tensor:
    B, H_q, Tq, D = q.shape
    H_kv = k.shape[1]
    L = k.shape[2]
    G = H_q // H_kv
    if (not HAS_TRITON) or (not q.is_cuda) or Tq != 1 or D not in (64, 128) or L < 512:
        return torch.nn.functional.scaled_dot_product_attention(q, k, v, is_causal=False, enable_gqa=(G > 1))

    block_n = 128 if L >= 2048 else 64
    S = num_splits if num_splits > 0 else _choose_decode_splits(B, H_kv, L, block_n=block_n)
    g_pad = max(16, 1 << (G - 1).bit_length())
    sm_scale = 1.0 / math.sqrt(float(D))

    o_part = torch.empty((B, H_q, S, D), device=q.device, dtype=torch.float32)
    lse_part = torch.empty((B, H_q, S), device=q.device, dtype=torch.float32)
    grid = (S, B * H_kv)
    _gqa_flash_decode_splitk_kernel[grid](
        q,
        k,
        v,
        o_part,
        lse_part,
        q.stride(0),
        q.stride(1),
        k.stride(0),
        k.stride(1),
        k.stride(2),
        v.stride(0),
        v.stride(1),
        v.stride(2),
        o_part.stride(0),
        o_part.stride(1),
        o_part.stride(2),
        lse_part.stride(0),
        lse_part.stride(1),
        L,
        sm_scale,
        H_KV=H_kv,
        G=G,
        G_PAD=g_pad,
        D=D,
        S=S,
        BLOCK_N=block_n,
        USE_IEEE=(q.dtype == torch.float32),
        num_warps=4,
        num_stages=2,
    )
    if S == 1:
        return o_part.to(q.dtype)
    w = torch.softmax(lse_part, dim=2).unsqueeze(-1)
    return (o_part * w).sum(dim=2, keepdim=True).to(q.dtype)


@_gqa_decode_attn_op.register_fake
def _gqa_decode_attn_fake(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, num_splits: int = 0) -> torch.Tensor:
    return q.new_empty((q.shape[0], q.shape[1], q.shape[2], v.shape[3]))


def kairos_gqa_decode_attn(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    num_splits: int = 0,
) -> torch.Tensor:
    """Fair `torch.compile` + `CUDAGraph`-safe Split-K GQA FlashDecoding (`q`: `(B, H_q, 1, D)`)."""
    if (not HAS_TRITON) or (not q.is_cuda) or q.shape[2] != 1 or q.shape[3] not in (64, 128) or k.shape[2] < 512:
        G = q.shape[1] // k.shape[1]
        return torch.nn.functional.scaled_dot_product_attention(q, k, v, is_causal=False, enable_gqa=(G > 1))
    return _gqa_decode_attn_op(q, k, v, num_splits)


@torch.library.custom_op("kairos_lm::gqa_decode_attn_fp8_hybrid", mutates_args=())
def _gqa_decode_attn_fp8_hybrid_op(
    q: torch.Tensor,
    k_fp8: torch.Tensor,
    k_scale: torch.Tensor,
    k_tail: torch.Tensor,
    v_fp8: torch.Tensor,
    v_scale: torch.Tensor,
    num_splits: int = 0,
) -> torch.Tensor:
    B, H_q, Tq, D = q.shape
    H_kv = k_fp8.shape[1]
    L = k_fp8.shape[2]
    D_C = D - 4
    G = H_q // H_kv
    if (not HAS_TRITON) or (not q.is_cuda) or Tq != 1 or D not in (64, 128):
        k_dq = torch.cat([k_fp8[..., :D_C].to(q.dtype) * k_scale.to(q.dtype), k_tail.to(q.dtype)], dim=-1)
        v_dq = v_fp8.to(q.dtype) * v_scale.to(q.dtype)
        return torch.nn.functional.scaled_dot_product_attention(q, k_dq, v_dq, is_causal=False, enable_gqa=(G > 1))

    block_n = 128 if L >= 2048 else 64
    S = num_splits if num_splits > 0 else _choose_decode_splits(B, H_kv, L, block_n=block_n)
    g_pad = max(16, 1 << (G - 1).bit_length())
    sm_scale = 1.0 / math.sqrt(float(D))
    k_aligned_d = bool(k_fp8.shape[-1] == D)

    o_part = torch.empty((B, H_q, S, D), device=q.device, dtype=torch.float32)
    lse_part = torch.empty((B, H_q, S), device=q.device, dtype=torch.float32)
    grid = (S, B * H_kv)
    _gqa_flash_decode_splitk_fp8_hybrid_kernel[grid](
        q,
        k_fp8,
        k_scale,
        k_tail,
        v_fp8,
        v_scale,
        o_part,
        lse_part,
        q.stride(0),
        q.stride(1),
        k_fp8.stride(0),
        k_fp8.stride(1),
        k_fp8.stride(2),
        k_scale.stride(0),
        k_scale.stride(1),
        k_scale.stride(2),
        k_tail.stride(0),
        k_tail.stride(1),
        k_tail.stride(2),
        v_fp8.stride(0),
        v_fp8.stride(1),
        v_fp8.stride(2),
        v_scale.stride(0),
        v_scale.stride(1),
        v_scale.stride(2),
        o_part.stride(0),
        o_part.stride(1),
        o_part.stride(2),
        lse_part.stride(0),
        lse_part.stride(1),
        L,
        sm_scale,
        H_KV=H_kv,
        G=G,
        G_PAD=g_pad,
        D=D,
        D_C=D_C,
        S=S,
        BLOCK_N=block_n,
        K_ALIGNED_D=k_aligned_d,
        num_warps=4,
        num_stages=3,
    )
    if S == 1:
        return o_part.to(q.dtype)
    w = torch.softmax(lse_part, dim=2).unsqueeze(-1)
    return (o_part * w).sum(dim=2, keepdim=True).to(q.dtype)


if HAS_TRITON:

    @triton.jit
    def _write_fp8_vault_slot_kernel(
        K_ptr,
        V_ptr,
        POS_ptr,
        KFP8_ptr,
        KSC_ptr,
        KTAIL_ptr,
        VFP8_ptr,
        VSC_ptr,
        stride_kb,
        stride_vb,
        stride_kfb,
        stride_kfn,
        stride_ksb,
        stride_ksn,
        stride_ktb,
        stride_ktn,
        stride_vfb,
        stride_vfn,
        stride_vsb,
        stride_vsn,
        D: tl.constexpr,
        D_C: tl.constexpr,
    ):
        b = tl.program_id(0).to(tl.int64)
        slot = tl.load(POS_ptr).to(tl.int64)
        offs_d = tl.arange(0, D)
        is_c = offs_d < D_C

        k_row = tl.load(K_ptr + b * stride_kb + offs_d).to(tl.float32)
        k_c = tl.where(is_c, k_row, 0.0)
        k_sc = tl.maximum(tl.max(tl.abs(k_c), axis=0) / 448.0, 1e-8).to(tl.bfloat16)
        k_q = tl.minimum(tl.maximum(k_c / k_sc.to(tl.float32), -448.0), 448.0).to(tl.float8e4nv)
        tl.store(KFP8_ptr + b * stride_kfb + slot * stride_kfn + offs_d, k_q)
        tl.store(KSC_ptr + b * stride_ksb + slot * stride_ksn, k_sc)

        offs_t = tl.arange(0, 4)
        kt = tl.load(K_ptr + b * stride_kb + D_C + offs_t).to(tl.bfloat16)
        tl.store(KTAIL_ptr + b * stride_ktb + slot * stride_ktn + offs_t, kt)

        v_row = tl.load(V_ptr + b * stride_vb + offs_d).to(tl.float32)
        v_sc = tl.maximum(tl.max(tl.abs(v_row), axis=0) / 448.0, 1e-8).to(tl.bfloat16)
        v_q = tl.minimum(tl.maximum(v_row / v_sc.to(tl.float32), -448.0), 448.0).to(tl.float8e4nv)
        tl.store(VFP8_ptr + b * stride_vfb + slot * stride_vfn + offs_d, v_q)
        tl.store(VSC_ptr + b * stride_vsb + slot * stride_vsn, v_sc)


@torch.library.custom_op(
    "kairos_lm::write_fp8_vault_slot",
    mutates_args=("k_fp8_buf", "k_sc_buf", "k_tail_buf", "v_fp8_buf", "v_sc_buf"),
)
def _write_fp8_vault_slot_op(
    k_v: torch.Tensor,
    v_v: torch.Tensor,
    pos_tensor: torch.Tensor,
    k_fp8_buf: torch.Tensor,
    k_sc_buf: torch.Tensor,
    k_tail_buf: torch.Tensor,
    v_fp8_buf: torch.Tensor,
    v_sc_buf: torch.Tensor,
) -> None:
    B = k_v.shape[0]
    D = k_v.shape[-1]
    D_C = D - 4
    if HAS_TRITON and k_v.is_cuda and D in (64, 128) and k_fp8_buf.shape[-1] == D:
        kv_c = k_v.contiguous()
        vv_c = v_v.contiguous()
        _write_fp8_vault_slot_kernel[(B,)](
            kv_c,
            vv_c,
            pos_tensor,
            k_fp8_buf,
            k_sc_buf,
            k_tail_buf,
            v_fp8_buf,
            v_sc_buf,
            kv_c.stride(0),
            vv_c.stride(0),
            k_fp8_buf.stride(0),
            k_fp8_buf.stride(2),
            k_sc_buf.stride(0),
            k_sc_buf.stride(2),
            k_tail_buf.stride(0),
            k_tail_buf.stride(2),
            v_fp8_buf.stride(0),
            v_fp8_buf.stride(2),
            v_sc_buf.stride(0),
            v_sc_buf.stride(2),
            D=D,
            D_C=D_C,
            num_warps=2,
        )
        return
    # CPU / non-aligned fallback
    k_c = k_v[..., :D_C]
    k_tail = k_v[..., D_C:].to(torch.bfloat16)
    k_sc = (k_c.float().abs().amax(dim=-1, keepdim=True) / 448.0).clamp(min=1e-8).to(torch.bfloat16)
    k_fp8 = (k_c.float() / k_sc.float()).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
    if k_fp8_buf.shape[-1] == D:
        k_fp8 = torch.cat([k_fp8, torch.zeros(k_fp8.shape[:-1] + (4,), device=k_fp8.device, dtype=torch.float8_e4m3fn)], dim=-1)
    v_sc = (v_v.float().abs().amax(dim=-1, keepdim=True) / 448.0).clamp(min=1e-8).to(torch.bfloat16)
    v_fp8 = (v_v.float() / v_sc.float()).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
    k_fp8_buf.view(torch.uint8).index_copy_(2, pos_tensor, k_fp8.view(torch.uint8))
    k_sc_buf.index_copy_(2, pos_tensor, k_sc)
    k_tail_buf.index_copy_(2, pos_tensor, k_tail)
    v_fp8_buf.view(torch.uint8).index_copy_(2, pos_tensor, v_fp8.view(torch.uint8))
    v_sc_buf.index_copy_(2, pos_tensor, v_sc)


@_write_fp8_vault_slot_op.register_fake
def _write_fp8_vault_slot_fake(
    k_v, v_v, pos_tensor, k_fp8_buf, k_sc_buf, k_tail_buf, v_fp8_buf, v_sc_buf
) -> None:
    return None


def kairos_write_fp8_vault_slot(
    k_v: torch.Tensor,
    v_v: torch.Tensor,
    pos_tensor: torch.Tensor,
    k_fp8_buf: torch.Tensor,
    k_sc_buf: torch.Tensor,
    k_tail_buf: torch.Tensor,
    v_fp8_buf: torch.Tensor,
    v_sc_buf: torch.Tensor,
) -> None:
    """Single-kernel `torch.compile` + `CUDAGraph`-safe fused `124 FP8 + 4 BF16` Vault slot writer."""
    _write_fp8_vault_slot_op(k_v, v_v, pos_tensor, k_fp8_buf, k_sc_buf, k_tail_buf, v_fp8_buf, v_sc_buf)


@_gqa_decode_attn_fp8_hybrid_op.register_fake
def _gqa_decode_attn_fp8_hybrid_fake(
    q: torch.Tensor,
    k_fp8: torch.Tensor,
    k_scale: torch.Tensor,
    k_tail: torch.Tensor,
    v_fp8: torch.Tensor,
    v_scale: torch.Tensor,
    num_splits: int = 0,
) -> torch.Tensor:
    return q.new_empty((q.shape[0], q.shape[1], q.shape[2], v_fp8.shape[3]))


def kairos_gqa_decode_attn_fp8_hybrid(
    q: torch.Tensor,
    k_fp8: torch.Tensor,
    k_scale: torch.Tensor,
    k_tail: torch.Tensor,
    v_fp8: torch.Tensor,
    v_scale: torch.Tensor,
    num_splits: int = 0,
) -> torch.Tensor:
    """`torch.compile` + `CUDAGraph`-safe Split-K FlashDecoding over aligned `D_C FP8 E4M3 + 4 BF16` Vault K & `FP8` V."""
    D = q.shape[3]
    D_C = D - 4
    if (not HAS_TRITON) or (not q.is_cuda) or q.shape[2] != 1 or D not in (64, 128):
        G = q.shape[1] // k_fp8.shape[1]
        k_dq = torch.cat([k_fp8[..., :D_C].to(q.dtype) * k_scale.to(q.dtype), k_tail.to(q.dtype)], dim=-1)
        v_dq = v_fp8.to(q.dtype) * v_scale.to(q.dtype)
        return torch.nn.functional.scaled_dot_product_attention(q, k_dq, v_dq, is_causal=False, enable_gqa=(G > 1))
    return _gqa_decode_attn_fp8_hybrid_op(q, k_fp8, k_scale, k_tail, v_fp8, v_scale, num_splits)
