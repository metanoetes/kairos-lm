"""Fused single-launch Triton QK-RMSNorm + SSMax + Rotary + 14-bit Dekker (+ B3a Salience) packer for Kairos v0.3.1/v0.4.

Replaces 6 separate `HeadRMSNorm`s, `SSMax`, `cos/sin` RoPE, two Dekker packers, `stack`, and 3-way `torch.cat`
with ONE fused Triton kernel per layer (forward + backward), registered via `torch.library.custom_op` for
zero-graph-break `torch.compile` integration.

Head layout across `H` heads (head dim `D_HEAD` in `{64, 128}`):
  - `0 <= h < N_NOPE`          : Pure-NoPE Vault (`D_C_NOPE = D_HEAD` or `D_HEAD - 2` with 2-ch B3a key salience `b_sal`).
  - `N_NOPE <= h < N_VAULT`    : Zero-RoPE Chronicle (`D_HEAD - 4` content + 4-ch 14-bit Dekker + optional `b_sal` in `k_tail`).
  - `N_VAULT <= h < H`         : Deep-Floored Non-Vault (`D_HEAD - 4` content + single-trig RoPE + 4-ch 14-bit Dekker).
For `L0-L1` (`N_NOPE = 0, N_VAULT = 0`), all `H` heads follow the Non-Vault path directly from `qkv` slices.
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


def _pytorch_fused_qk_pack_ref(
    qv: torch.Tensor,
    kv: torch.Tensor,
    qnv: torch.Tensor,
    knv: torch.Tensor,
    qw_nope: torch.Tensor,
    kw_nope: torch.Tensor,
    qw_chron: torch.Tensor,
    kw_chron: torch.Tensor,
    qw_nv: torch.Tensor,
    kw_nv: torch.Tensor,
    clock_dk: torch.Tensor,
    lam_dk: torch.Tensor,
    inv_freq: torch.Tensor,
    ssmax: torch.Tensor,
    b_sal: torch.Tensor,
    n_nope: int,
    n_vault: int,
    n_heads: int,
    d_head: int,
    has_bsal: bool,
    split_bf16: bool,
    eps: float = 1e-6,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Exact PyTorch reference (used on CPU / non-Triton shapes and fp32 parity verification)."""
    B, T, _ = qnv.shape
    out_dtype = qnv.dtype
    d_c = d_head - 4
    d_c_nope = (d_head - 2) if has_bsal else d_head
    s_bf16 = _S_BF16_MAP[d_head]
    z_scale = math.sqrt(float(d_head)) / s_bf16
    scale_q_60 = math.sqrt(float(d_head) / float(d_c))
    scale_q_nope = math.sqrt(float(d_head) / float(d_c_nope))

    q_parts = []
    k_parts = []

    # 1. Pure-NoPE Vault heads [0 .. n_nope)
    if n_nope > 0:
        dq_n = n_nope * d_c_nope
        vq_in = qv[..., :dq_n].reshape(B, T, n_nope, d_c_nope).transpose(1, 2)
        vk_in = kv[..., :dq_n].reshape(B, T, n_nope, d_c_nope).transpose(1, 2)
        vq_n = _rms_norm_ref(vq_in, qw_nope, eps) * (scale_q_nope * ssmax[:n_nope].unsqueeze(0).unsqueeze(-1))
        vk_n = _rms_norm_ref(vk_in, kw_nope, eps)
        if has_bsal:
            b_sc = b_sal[:, :n_nope] * z_scale
            if split_bf16:
                b_hi_v = b_sc.to(torch.bfloat16).float()
                b_hi = b_sc + (b_hi_v - b_sc).detach()
                b_lo = (b_sc - b_hi_v).to(torch.bfloat16).float().detach()
            else:
                b_hi = b_sc
                b_lo = torch.zeros_like(b_sc)
            s_t = torch.full_like(b_hi, s_bf16)
            q_parts.append(torch.cat([vq_n, torch.stack([s_t, s_t], dim=-1)], dim=-1).to(out_dtype))
            k_parts.append(torch.cat([vk_n, torch.stack([b_hi, b_lo], dim=-1)], dim=-1).to(out_dtype))
        else:
            q_parts.append(vq_n.to(out_dtype))
            k_parts.append(vk_n.to(out_dtype))

    # 2. Zero-RoPE Chronicle head(s) [n_nope .. n_vault)
    n_chron = n_vault - n_nope
    if n_chron > 0:
        dq_n = n_nope * d_c_nope
        ch_qin = qv[..., dq_n : dq_n + n_chron * d_c].reshape(B, T, n_chron, d_c).transpose(1, 2)
        ch_kin = kv[..., dq_n : dq_n + n_chron * d_c].reshape(B, T, n_chron, d_c).transpose(1, 2)
        ch_qn = _rms_norm_ref(ch_qin, qw_chron, eps) * (scale_q_60 * ssmax[n_nope:n_vault].unsqueeze(0).unsqueeze(-1))
        ch_kn = _rms_norm_ref(ch_kin, kw_chron, eps)
        c_ch = clock_dk[:, :n_chron]
        l_ch = lam_dk[:, :n_chron].unsqueeze(-1)
        zq = (l_ch * c_ch) * z_scale
        zk = (l_ch * c_ch + b_sal[:, n_nope:n_vault]) * z_scale if has_bsal else zq
        if split_bf16:
            zq_hi_v = zq.to(torch.bfloat16).float()
            zq_hi = zq + (zq_hi_v - zq).detach()
            zq_lo = (zq - zq_hi_v).to(torch.bfloat16).float().detach()
            zk_hi_v = zk.to(torch.bfloat16).float()
            zk_hi = zk + (zk_hi_v - zk).detach()
            zk_lo = (zk - zk_hi_v).to(torch.bfloat16).float().detach()
        else:
            zq_hi, zq_lo = zq, torch.zeros_like(zq)
            zk_hi, zk_lo = zk, torch.zeros_like(zk)
        s_t = torch.full_like(zq_hi, s_bf16)
        q_parts.append(torch.cat([ch_qn, torch.stack([-zq_hi, s_t, -zq_lo, s_t], dim=-1)], dim=-1).to(out_dtype))
        k_parts.append(torch.cat([ch_kn, torch.stack([s_t, zk_hi, s_t, zk_lo], dim=-1)], dim=-1).to(out_dtype))

    # 3. Deep-Floored Non-Vault heads [n_vault .. n_heads)
    n_nv = n_heads - n_vault
    if n_nv > 0:
        nv_qin = qnv.reshape(B, T, n_nv, d_c).transpose(1, 2)
        nv_kin = knv.reshape(B, T, n_nv, d_c).transpose(1, 2)
        nv_qn = _rms_norm_ref(nv_qin, qw_nv, eps)
        nv_kn = _rms_norm_ref(nv_kin, kw_nv, eps)
        c_nv = clock_dk[:, n_chron:]
        l_nv = lam_dk[:, n_chron:].unsqueeze(-1)
        P = d_c // 2
        angles = c_nv.unsqueeze(-1) * inv_freq[:P].view(1, 1, 1, P)
        cos_p = torch.cos(angles)
        sin_p = torch.sin(angles)
        q0, q1 = nv_qn[..., 0::2], nv_qn[..., 1::2]
        k0, k1 = nv_kn[..., 0::2], nv_kn[..., 1::2]
        qy = torch.stack([(q0 * cos_p - q1 * sin_p) * scale_q_60, (q0 * sin_p + q1 * cos_p) * scale_q_60], dim=-1).flatten(-2)
        ky = torch.stack([k0 * cos_p - k1 * sin_p, k0 * sin_p + k1 * cos_p], dim=-1).flatten(-2)
        z = (l_nv * c_nv) * z_scale
        if split_bf16:
            z_hi_v = z.to(torch.bfloat16).float()
            z_hi = z + (z_hi_v - z).detach()
            z_lo = (z - z_hi_v).to(torch.bfloat16).float().detach()
        else:
            z_hi, z_lo = z, torch.zeros_like(z)
        s_t = torch.full_like(z_hi, s_bf16)
        q_parts.append(torch.cat([qy, torch.stack([-z_hi, s_t, -z_lo, s_t], dim=-1)], dim=-1).to(out_dtype))
        k_parts.append(torch.cat([ky, torch.stack([s_t, z_hi, s_t, z_lo], dim=-1)], dim=-1).to(out_dtype))

    q_out = torch.cat(q_parts, dim=1).contiguous() if len(q_parts) > 1 else q_parts[0].contiguous()
    k_out = torch.cat(k_parts, dim=1).contiguous() if len(k_parts) > 1 else k_parts[0].contiguous()
    return q_out, k_out


if HAS_TRITON:

    @triton.jit
    def _kairos_fused_qk_pack_fwd_kernel(
        QV_ptr,
        KV_ptr,
        QNV_ptr,
        KNV_ptr,
        QW_NOPE_ptr,
        KW_NOPE_ptr,
        QW_CHRON_ptr,
        KW_CHRON_ptr,
        QW_NV_ptr,
        KW_NV_ptr,
        CLK_ptr,
        LAM_ptr,
        FREQ_ptr,
        SSMAX_ptr,
        BSAL_ptr,
        Q_OUT_ptr,
        K_OUT_ptr,
        stride_qvb,
        stride_qvt,
        stride_kvb,
        stride_kvt,
        stride_qnvb,
        stride_qnvt,
        stride_knvb,
        stride_knvt,
        T,
        H: tl.constexpr,
        N_NOPE: tl.constexpr,
        N_VAULT: tl.constexpr,
        D_HEAD: tl.constexpr,
        D_HALF: tl.constexpr,
        HAS_BSAL: tl.constexpr,
        SPLIT_BF16: tl.constexpr,
        BLOCK_T: tl.constexpr,
        scale_q_60,
        scale_q_nope,
        s_bf16,
        z_scale,
        eps,
    ):
        pid_bh = tl.program_id(0)
        pid_t = tl.program_id(1)
        b = (pid_bh // H).to(tl.int64)
        h = (pid_bh % H).to(tl.int64)

        offs_t = pid_t * BLOCK_T + tl.arange(0, BLOCK_T)
        offs_t64 = offs_t.to(tl.int64)
        offs_p = tl.arange(0, D_HALF)
        p2 = (2 * offs_p[None, :]).to(tl.int64)
        mask_t = offs_t < T
        mask = mask_t[:, None]

        D_C: tl.constexpr = D_HEAD - 4
        P_C: tl.constexpr = D_C // 2
        D_C_NOPE: tl.constexpr = (D_HEAD - 2) if HAS_BSAL else D_HEAD
        P_NOPE: tl.constexpr = D_C_NOPE // 2
        H_DK: tl.constexpr = H - N_NOPE

        out_base = ((b * H + h) * T + offs_t64[:, None]) * D_HEAD + p2

        if h < N_NOPE:
            # --- Pure-NoPE Vault head ---
            is_c = offs_p[None, :] < P_NOPE
            in_off = h * D_C_NOPE + p2
            q_row = b * stride_qvb + offs_t64[:, None] * stride_qvt + in_off
            k_row = b * stride_kvb + offs_t64[:, None] * stride_kvt + in_off

            q0 = tl.load(QV_ptr + q_row, mask=mask & is_c, other=0.0).to(tl.float32)
            q1 = tl.load(QV_ptr + q_row + 1, mask=mask & is_c, other=0.0).to(tl.float32)
            k0 = tl.load(KV_ptr + k_row, mask=mask & is_c, other=0.0).to(tl.float32)
            k1 = tl.load(KV_ptr + k_row + 1, mask=mask & is_c, other=0.0).to(tl.float32)

            inv_rq = tl.rsqrt(tl.sum(q0 * q0 + q1 * q1, axis=1) * (1.0 / D_C_NOPE) + eps)[:, None]
            inv_rk = tl.rsqrt(tl.sum(k0 * k0 + k1 * k1, axis=1) * (1.0 / D_C_NOPE) + eps)[:, None]

            qw0 = tl.load(QW_NOPE_ptr + p2, mask=is_c, other=0.0).to(tl.float32)
            qw1 = tl.load(QW_NOPE_ptr + p2 + 1, mask=is_c, other=0.0).to(tl.float32)
            kw0 = tl.load(KW_NOPE_ptr + p2, mask=is_c, other=0.0).to(tl.float32)
            kw1 = tl.load(KW_NOPE_ptr + p2 + 1, mask=is_c, other=0.0).to(tl.float32)

            ssm = tl.load(SSMAX_ptr + h * T + offs_t64, mask=mask_t, other=1.0).to(tl.float32)[:, None]
            sc = scale_q_nope * ssm
            qy0 = (q0 * inv_rq) * qw0 * sc
            qy1 = (q1 * inv_rq) * qw1 * sc
            ky0 = (k0 * inv_rk) * kw0
            ky1 = (k1 * inv_rk) * kw1

            if HAS_BSAL:
                bs = tl.load(BSAL_ptr + (b * N_VAULT + h) * T + offs_t64, mask=mask_t, other=0.0).to(tl.float32)
                b_sc = bs * z_scale
                if SPLIT_BF16:
                    b_hi = b_sc.to(tl.bfloat16).to(tl.float32)
                    b_lo = (b_sc - b_hi).to(tl.bfloat16).to(tl.float32)
                else:
                    b_hi = b_sc
                    b_lo = tl.zeros_like(b_sc)
                tl.store(Q_OUT_ptr + out_base, tl.where(is_c, qy0, s_bf16), mask=mask)
                tl.store(Q_OUT_ptr + out_base + 1, tl.where(is_c, qy1, s_bf16), mask=mask)
                tl.store(K_OUT_ptr + out_base, tl.where(is_c, ky0, b_hi[:, None]), mask=mask)
                tl.store(K_OUT_ptr + out_base + 1, tl.where(is_c, ky1, b_lo[:, None]), mask=mask)
            else:
                tl.store(Q_OUT_ptr + out_base, qy0, mask=mask)
                tl.store(Q_OUT_ptr + out_base + 1, qy1, mask=mask)
                tl.store(K_OUT_ptr + out_base, ky0, mask=mask)
                tl.store(K_OUT_ptr + out_base + 1, ky1, mask=mask)

        elif h < N_VAULT:
            # --- Zero-RoPE Chronicle head (60+4 Dekker, SSMax on 0:d_c, optional B3a b_sal in k_tail) ---
            is_c = offs_p[None, :] < P_C
            is_hi = offs_p[None, :] == P_C
            h_ch = h - N_NOPE
            in_off = N_NOPE * D_C_NOPE + h_ch * D_C + p2
            q_row = b * stride_qvb + offs_t64[:, None] * stride_qvt + in_off
            k_row = b * stride_kvb + offs_t64[:, None] * stride_kvt + in_off

            q0 = tl.load(QV_ptr + q_row, mask=mask & is_c, other=0.0).to(tl.float32)
            q1 = tl.load(QV_ptr + q_row + 1, mask=mask & is_c, other=0.0).to(tl.float32)
            k0 = tl.load(KV_ptr + k_row, mask=mask & is_c, other=0.0).to(tl.float32)
            k1 = tl.load(KV_ptr + k_row + 1, mask=mask & is_c, other=0.0).to(tl.float32)

            inv_rq = tl.rsqrt(tl.sum(q0 * q0 + q1 * q1, axis=1) * (1.0 / D_C) + eps)[:, None]
            inv_rk = tl.rsqrt(tl.sum(k0 * k0 + k1 * k1, axis=1) * (1.0 / D_C) + eps)[:, None]

            qw0 = tl.load(QW_CHRON_ptr + p2, mask=is_c, other=0.0).to(tl.float32)
            qw1 = tl.load(QW_CHRON_ptr + p2 + 1, mask=is_c, other=0.0).to(tl.float32)
            kw0 = tl.load(KW_CHRON_ptr + p2, mask=is_c, other=0.0).to(tl.float32)
            kw1 = tl.load(KW_CHRON_ptr + p2 + 1, mask=is_c, other=0.0).to(tl.float32)

            ssm = tl.load(SSMAX_ptr + h * T + offs_t64, mask=mask_t, other=1.0).to(tl.float32)[:, None]
            sc = scale_q_60 * ssm
            qy0 = (q0 * inv_rq) * qw0 * sc
            qy1 = (q1 * inv_rq) * qw1 * sc
            ky0 = (k0 * inv_rk) * kw0
            ky1 = (k1 * inv_rk) * kw1

            h_dk = h - N_NOPE
            c = tl.load(CLK_ptr + (b * H_DK + h_dk) * T + offs_t64, mask=mask_t, other=0.0).to(tl.float32)
            lam = tl.load(LAM_ptr + b * H_DK + h_dk).to(tl.float32)
            zq = (lam * c) * z_scale
            if HAS_BSAL:
                bs = tl.load(BSAL_ptr + (b * N_VAULT + h) * T + offs_t64, mask=mask_t, other=0.0).to(tl.float32)
                zk = (lam * c + bs) * z_scale
            else:
                zk = zq

            if SPLIT_BF16:
                zq_hi = zq.to(tl.bfloat16).to(tl.float32)
                zq_lo = (zq - zq_hi).to(tl.bfloat16).to(tl.float32)
                zk_hi = zk.to(tl.bfloat16).to(tl.float32)
                zk_lo = (zk - zk_hi).to(tl.bfloat16).to(tl.float32)
            else:
                zq_hi, zq_lo = zq, tl.zeros_like(zq)
                zk_hi, zk_lo = zk, tl.zeros_like(zk)
            zq_pair = tl.where(is_hi, zq_hi[:, None], zq_lo[:, None])
            zk_pair = tl.where(is_hi, zk_hi[:, None], zk_lo[:, None])

            tl.store(Q_OUT_ptr + out_base, tl.where(is_c, qy0, -zq_pair), mask=mask)
            tl.store(Q_OUT_ptr + out_base + 1, tl.where(is_c, qy1, s_bf16), mask=mask)
            tl.store(K_OUT_ptr + out_base, tl.where(is_c, ky0, s_bf16), mask=mask)
            tl.store(K_OUT_ptr + out_base + 1, tl.where(is_c, ky1, zk_pair), mask=mask)

        else:
            # --- Deep-Floored Non-Vault head (60+4 single-trig RoPE + Dekker) ---
            is_c = offs_p[None, :] < P_C
            is_hi = offs_p[None, :] == P_C
            h_nv = h - N_VAULT
            in_off = h_nv * D_C + p2
            q_row = b * stride_qnvb + offs_t64[:, None] * stride_qnvt + in_off
            k_row = b * stride_knvb + offs_t64[:, None] * stride_knvt + in_off

            q0 = tl.load(QNV_ptr + q_row, mask=mask & is_c, other=0.0).to(tl.float32)
            q1 = tl.load(QNV_ptr + q_row + 1, mask=mask & is_c, other=0.0).to(tl.float32)
            k0 = tl.load(KNV_ptr + k_row, mask=mask & is_c, other=0.0).to(tl.float32)
            k1 = tl.load(KNV_ptr + k_row + 1, mask=mask & is_c, other=0.0).to(tl.float32)

            inv_rq = tl.rsqrt(tl.sum(q0 * q0 + q1 * q1, axis=1) * (1.0 / D_C) + eps)[:, None]
            inv_rk = tl.rsqrt(tl.sum(k0 * k0 + k1 * k1, axis=1) * (1.0 / D_C) + eps)[:, None]

            qw0 = tl.load(QW_NV_ptr + p2, mask=is_c, other=0.0).to(tl.float32)
            qw1 = tl.load(QW_NV_ptr + p2 + 1, mask=is_c, other=0.0).to(tl.float32)
            kw0 = tl.load(KW_NV_ptr + p2, mask=is_c, other=0.0).to(tl.float32)
            kw1 = tl.load(KW_NV_ptr + p2 + 1, mask=is_c, other=0.0).to(tl.float32)

            qn0 = (q0 * inv_rq) * qw0
            qn1 = (q1 * inv_rq) * qw1
            kn0 = (k0 * inv_rk) * kw0
            kn1 = (k1 * inv_rk) * kw1

            h_dk = h - N_NOPE
            c = tl.load(CLK_ptr + (b * H_DK + h_dk) * T + offs_t64, mask=mask_t, other=0.0).to(tl.float32)
            lam = tl.load(LAM_ptr + b * H_DK + h_dk).to(tl.float32)
            freq = tl.load(FREQ_ptr + offs_p, mask=offs_p < P_C, other=0.0).to(tl.float32)
            phi = c[:, None] * freq[None, :]
            cos_p = tl.cos(phi)
            sin_p = tl.sin(phi)

            qy0 = (qn0 * cos_p - qn1 * sin_p) * scale_q_60
            qy1 = (qn0 * sin_p + qn1 * cos_p) * scale_q_60
            ky0 = kn0 * cos_p - kn1 * sin_p
            ky1 = kn0 * sin_p + kn1 * cos_p

            z = (lam * c) * z_scale
            if SPLIT_BF16:
                z_hi = z.to(tl.bfloat16).to(tl.float32)
                z_lo = (z - z_hi).to(tl.bfloat16).to(tl.float32)
            else:
                z_hi, z_lo = z, tl.zeros_like(z)
            z_pair = tl.where(is_hi, z_hi[:, None], z_lo[:, None])

            tl.store(Q_OUT_ptr + out_base, tl.where(is_c, qy0, -z_pair), mask=mask)
            tl.store(Q_OUT_ptr + out_base + 1, tl.where(is_c, qy1, s_bf16), mask=mask)
            tl.store(K_OUT_ptr + out_base, tl.where(is_c, ky0, s_bf16), mask=mask)
            tl.store(K_OUT_ptr + out_base + 1, tl.where(is_c, ky1, z_pair), mask=mask)

    @triton.jit
    def _kairos_fused_qk_pack_bwd_kernel(
        DQ_ptr,
        DK_ptr,
        QV_ptr,
        KV_ptr,
        QNV_ptr,
        KNV_ptr,
        QW_NOPE_ptr,
        KW_NOPE_ptr,
        QW_CHRON_ptr,
        KW_CHRON_ptr,
        QW_NV_ptr,
        KW_NV_ptr,
        CLK_ptr,
        LAM_ptr,
        FREQ_ptr,
        SSMAX_ptr,
        DQV_ptr,
        DKV_ptr,
        DQNV_ptr,
        DKNV_ptr,
        DQW_NOPE_ptr,
        DKW_NOPE_ptr,
        DQW_CHRON_ptr,
        DKW_CHRON_ptr,
        DQW_NV_ptr,
        DKW_NV_ptr,
        DCLK_ptr,
        DLAM_ptr,
        DSSMAX_ptr,
        DBSAL_ptr,
        stride_qvb,
        stride_qvt,
        stride_kvb,
        stride_kvt,
        stride_qnvb,
        stride_qnvt,
        stride_knvb,
        stride_knvt,
        stride_dqvb,
        stride_dqvt,
        stride_dqnvb,
        stride_dqnvt,
        T,
        H: tl.constexpr,
        N_NOPE: tl.constexpr,
        N_VAULT: tl.constexpr,
        D_HEAD: tl.constexpr,
        D_HALF: tl.constexpr,
        HAS_BSAL: tl.constexpr,
        BLOCK_T: tl.constexpr,
        scale_q_60,
        scale_q_nope,
        z_scale,
        eps,
    ):
        pid_bh = tl.program_id(0)
        pid_t = tl.program_id(1)
        b = (pid_bh // H).to(tl.int64)
        h = (pid_bh % H).to(tl.int64)

        offs_t = pid_t * BLOCK_T + tl.arange(0, BLOCK_T)
        offs_t64 = offs_t.to(tl.int64)
        offs_p = tl.arange(0, D_HALF)
        p2 = (2 * offs_p[None, :]).to(tl.int64)
        mask_t = offs_t < T
        mask = mask_t[:, None]

        D_C: tl.constexpr = D_HEAD - 4
        P_C: tl.constexpr = D_C // 2
        D_C_NOPE: tl.constexpr = (D_HEAD - 2) if HAS_BSAL else D_HEAD
        P_NOPE: tl.constexpr = D_C_NOPE // 2
        H_DK: tl.constexpr = H - N_NOPE

        out_base = ((b * H + h) * T + offs_t64[:, None]) * D_HEAD + p2
        dqy0 = tl.load(DQ_ptr + out_base, mask=mask, other=0.0).to(tl.float32)
        dqy1 = tl.load(DQ_ptr + out_base + 1, mask=mask, other=0.0).to(tl.float32)
        dky0 = tl.load(DK_ptr + out_base, mask=mask, other=0.0).to(tl.float32)
        dky1 = tl.load(DK_ptr + out_base + 1, mask=mask, other=0.0).to(tl.float32)

        if h < N_NOPE:
            is_c = offs_p[None, :] < P_NOPE
            in_off = h * D_C_NOPE + p2
            q_row = b * stride_qvb + offs_t64[:, None] * stride_qvt + in_off
            k_row = b * stride_kvb + offs_t64[:, None] * stride_kvt + in_off
            dq_row = b * stride_dqvb + offs_t64[:, None] * stride_dqvt + in_off

            q0 = tl.load(QV_ptr + q_row, mask=mask & is_c, other=0.0).to(tl.float32)
            q1 = tl.load(QV_ptr + q_row + 1, mask=mask & is_c, other=0.0).to(tl.float32)
            k0 = tl.load(KV_ptr + k_row, mask=mask & is_c, other=0.0).to(tl.float32)
            k1 = tl.load(KV_ptr + k_row + 1, mask=mask & is_c, other=0.0).to(tl.float32)

            inv_rq = tl.rsqrt(tl.sum(q0 * q0 + q1 * q1, axis=1) * (1.0 / D_C_NOPE) + eps)[:, None]
            inv_rk = tl.rsqrt(tl.sum(k0 * k0 + k1 * k1, axis=1) * (1.0 / D_C_NOPE) + eps)[:, None]
            qh0, qh1 = q0 * inv_rq, q1 * inv_rq
            kh0, kh1 = k0 * inv_rk, k1 * inv_rk

            qw0 = tl.load(QW_NOPE_ptr + p2, mask=is_c, other=0.0).to(tl.float32)
            qw1 = tl.load(QW_NOPE_ptr + p2 + 1, mask=is_c, other=0.0).to(tl.float32)
            kw0 = tl.load(KW_NOPE_ptr + p2, mask=is_c, other=0.0).to(tl.float32)
            kw1 = tl.load(KW_NOPE_ptr + p2 + 1, mask=is_c, other=0.0).to(tl.float32)

            ssm = tl.load(SSMAX_ptr + h * T + offs_t64, mask=mask_t, other=1.0).to(tl.float32)[:, None]
            sc = scale_q_nope * ssm

            # d_ssmax = sum_c dqy * (qh * qw) * scale_q_nope
            dssm = tl.sum(tl.where(mask & is_c, (dqy0 * qh0 * qw0 + dqy1 * qh1 * qw1) * scale_q_nope, 0.0), axis=1)
            tl.atomic_add(DSSMAX_ptr + h * T + offs_t64, dssm, mask=mask_t)

            # RMSNorm backward for Q and K
            dqn0 = tl.where(mask & is_c, dqy0 * sc, 0.0)
            dqn1 = tl.where(mask & is_c, dqy1 * sc, 0.0)
            dkn0 = tl.where(mask & is_c, dky0, 0.0)
            dkn1 = tl.where(mask & is_c, dky1, 0.0)

            tl.atomic_add(DQW_NOPE_ptr + (2 * offs_p), tl.sum(dqn0 * qh0, axis=0), mask=offs_p < P_NOPE)
            tl.atomic_add(DQW_NOPE_ptr + (2 * offs_p) + 1, tl.sum(dqn1 * qh1, axis=0), mask=offs_p < P_NOPE)
            tl.atomic_add(DKW_NOPE_ptr + (2 * offs_p), tl.sum(dkn0 * kh0, axis=0), mask=offs_p < P_NOPE)
            tl.atomic_add(DKW_NOPE_ptr + (2 * offs_p) + 1, tl.sum(dkn1 * kh1, axis=0), mask=offs_p < P_NOPE)

            dqh0, dqh1 = dqn0 * qw0, dqn1 * qw1
            dkh0, dkh1 = dkn0 * kw0, dkn1 * kw1
            qdot = (tl.sum(dqh0 * qh0 + dqh1 * qh1, axis=1) * (1.0 / D_C_NOPE))[:, None]
            kdot = (tl.sum(dkh0 * kh0 + dkh1 * kh1, axis=1) * (1.0 / D_C_NOPE))[:, None]
            tl.store(DQV_ptr + dq_row, inv_rq * (dqh0 - qh0 * qdot), mask=mask & is_c)
            tl.store(DQV_ptr + dq_row + 1, inv_rq * (dqh1 - qh1 * qdot), mask=mask & is_c)
            tl.store(DKV_ptr + dq_row, inv_rk * (dkh0 - kh0 * kdot), mask=mask & is_c)
            tl.store(DKV_ptr + dq_row + 1, inv_rk * (dkh1 - kh1 * kdot), mask=mask & is_c)

            if HAS_BSAL:
                is_bs = offs_p[None, :] == P_NOPE
                dbs = tl.sum(tl.where(mask & is_bs, dky0, 0.0), axis=1) * z_scale
                tl.store(DBSAL_ptr + (b * N_VAULT + h) * T + offs_t64, dbs, mask=mask_t)

        elif h < N_VAULT:
            is_c = offs_p[None, :] < P_C
            is_hi = offs_p[None, :] == P_C
            h_ch = h - N_NOPE
            in_off = N_NOPE * D_C_NOPE + h_ch * D_C + p2
            q_row = b * stride_qvb + offs_t64[:, None] * stride_qvt + in_off
            k_row = b * stride_kvb + offs_t64[:, None] * stride_kvt + in_off
            dq_row = b * stride_dqvb + offs_t64[:, None] * stride_dqvt + in_off

            q0 = tl.load(QV_ptr + q_row, mask=mask & is_c, other=0.0).to(tl.float32)
            q1 = tl.load(QV_ptr + q_row + 1, mask=mask & is_c, other=0.0).to(tl.float32)
            k0 = tl.load(KV_ptr + k_row, mask=mask & is_c, other=0.0).to(tl.float32)
            k1 = tl.load(KV_ptr + k_row + 1, mask=mask & is_c, other=0.0).to(tl.float32)

            inv_rq = tl.rsqrt(tl.sum(q0 * q0 + q1 * q1, axis=1) * (1.0 / D_C) + eps)[:, None]
            inv_rk = tl.rsqrt(tl.sum(k0 * k0 + k1 * k1, axis=1) * (1.0 / D_C) + eps)[:, None]
            qh0, qh1 = q0 * inv_rq, q1 * inv_rq
            kh0, kh1 = k0 * inv_rk, k1 * inv_rk

            qw0 = tl.load(QW_CHRON_ptr + p2, mask=is_c, other=0.0).to(tl.float32)
            qw1 = tl.load(QW_CHRON_ptr + p2 + 1, mask=is_c, other=0.0).to(tl.float32)
            kw0 = tl.load(KW_CHRON_ptr + p2, mask=is_c, other=0.0).to(tl.float32)
            kw1 = tl.load(KW_CHRON_ptr + p2 + 1, mask=is_c, other=0.0).to(tl.float32)

            ssm = tl.load(SSMAX_ptr + h * T + offs_t64, mask=mask_t, other=1.0).to(tl.float32)[:, None]
            sc = scale_q_60 * ssm

            dssm = tl.sum(tl.where(mask & is_c, (dqy0 * qh0 * qw0 + dqy1 * qh1 * qw1) * scale_q_60, 0.0), axis=1)
            tl.atomic_add(DSSMAX_ptr + h * T + offs_t64, dssm, mask=mask_t)

            dqn0 = tl.where(mask & is_c, dqy0 * sc, 0.0)
            dqn1 = tl.where(mask & is_c, dqy1 * sc, 0.0)
            dkn0 = tl.where(mask & is_c, dky0, 0.0)
            dkn1 = tl.where(mask & is_c, dky1, 0.0)

            tl.atomic_add(DQW_CHRON_ptr + (2 * offs_p), tl.sum(dqn0 * qh0, axis=0), mask=offs_p < P_C)
            tl.atomic_add(DQW_CHRON_ptr + (2 * offs_p) + 1, tl.sum(dqn1 * qh1, axis=0), mask=offs_p < P_C)
            tl.atomic_add(DKW_CHRON_ptr + (2 * offs_p), tl.sum(dkn0 * kh0, axis=0), mask=offs_p < P_C)
            tl.atomic_add(DKW_CHRON_ptr + (2 * offs_p) + 1, tl.sum(dkn1 * kh1, axis=0), mask=offs_p < P_C)

            dqh0, dqh1 = dqn0 * qw0, dqn1 * qw1
            dkh0, dkh1 = dkn0 * kw0, dkn1 * kw1
            qdot = (tl.sum(dqh0 * qh0 + dqh1 * qh1, axis=1) * (1.0 / D_C))[:, None]
            kdot = (tl.sum(dkh0 * kh0 + dkh1 * kh1, axis=1) * (1.0 / D_C))[:, None]
            tl.store(DQV_ptr + dq_row, inv_rq * (dqh0 - qh0 * qdot), mask=mask & is_c)
            tl.store(DQV_ptr + dq_row + 1, inv_rq * (dqh1 - qh1 * qdot), mask=mask & is_c)
            tl.store(DKV_ptr + dq_row, inv_rk * (dkh0 - kh0 * kdot), mask=mask & is_c)
            tl.store(DKV_ptr + dq_row + 1, inv_rk * (dkh1 - kh1 * kdot), mask=mask & is_c)

            # Dekker tail backward: q_hi=(-zq, s), k_hi=(s, zk)
            h_dk = h - N_NOPE
            c_off = (b * H_DK + h_dk) * T + offs_t64
            c = tl.load(CLK_ptr + c_off, mask=mask_t, other=0.0).to(tl.float32)
            lam = tl.load(LAM_ptr + b * H_DK + h_dk).to(tl.float32)
            dzq = tl.sum(tl.where(mask & is_hi, -dqy0, 0.0), axis=1)
            dzk = tl.sum(tl.where(mask & is_hi, dky1, 0.0), axis=1)
            dz_tot = dzq + dzk
            tl.store(DCLK_ptr + c_off, dz_tot * (lam * z_scale), mask=mask_t)
            tl.atomic_add(DLAM_ptr + b * H_DK + h_dk, tl.sum(dz_tot * c * z_scale, axis=0))
            if HAS_BSAL:
                tl.store(DBSAL_ptr + (b * N_VAULT + h) * T + offs_t64, dzk * z_scale, mask=mask_t)

        else:
            is_c = offs_p[None, :] < P_C
            is_hi = offs_p[None, :] == P_C
            h_nv = h - N_VAULT
            in_off = h_nv * D_C + p2
            q_row = b * stride_qnvb + offs_t64[:, None] * stride_qnvt + in_off
            k_row = b * stride_knvb + offs_t64[:, None] * stride_knvt + in_off
            dq_row = b * stride_dqnvb + offs_t64[:, None] * stride_dqnvt + in_off

            q0 = tl.load(QNV_ptr + q_row, mask=mask & is_c, other=0.0).to(tl.float32)
            q1 = tl.load(QNV_ptr + q_row + 1, mask=mask & is_c, other=0.0).to(tl.float32)
            k0 = tl.load(KNV_ptr + k_row, mask=mask & is_c, other=0.0).to(tl.float32)
            k1 = tl.load(KNV_ptr + k_row + 1, mask=mask & is_c, other=0.0).to(tl.float32)

            inv_rq = tl.rsqrt(tl.sum(q0 * q0 + q1 * q1, axis=1) * (1.0 / D_C) + eps)[:, None]
            inv_rk = tl.rsqrt(tl.sum(k0 * k0 + k1 * k1, axis=1) * (1.0 / D_C) + eps)[:, None]
            qh0, qh1 = q0 * inv_rq, q1 * inv_rq
            kh0, kh1 = k0 * inv_rk, k1 * inv_rk

            qw0 = tl.load(QW_NV_ptr + p2, mask=is_c, other=0.0).to(tl.float32)
            qw1 = tl.load(QW_NV_ptr + p2 + 1, mask=is_c, other=0.0).to(tl.float32)
            kw0 = tl.load(KW_NV_ptr + p2, mask=is_c, other=0.0).to(tl.float32)
            kw1 = tl.load(KW_NV_ptr + p2 + 1, mask=is_c, other=0.0).to(tl.float32)

            qn0, qn1 = qh0 * qw0, qh1 * qw1
            kn0, kn1 = kh0 * kw0, kh1 * kw1

            h_dk = h - N_NOPE
            c_off = (b * H_DK + h_dk) * T + offs_t64
            c = tl.load(CLK_ptr + c_off, mask=mask_t, other=0.0).to(tl.float32)
            lam = tl.load(LAM_ptr + b * H_DK + h_dk).to(tl.float32)
            freq = tl.load(FREQ_ptr + offs_p, mask=offs_p < P_C, other=0.0).to(tl.float32)
            phi = c[:, None] * freq[None, :]
            cos_p = tl.cos(phi)
            sin_p = tl.sin(phi)

            qy0 = (qn0 * cos_p - qn1 * sin_p) * scale_q_60
            qy1 = (qn0 * sin_p + qn1 * cos_p) * scale_q_60
            ky0 = kn0 * cos_p - kn1 * sin_p
            ky1 = kn0 * sin_p + kn1 * cos_p

            # Inverse RoPE -> grad w.r.t. qn, kn
            dqn0 = tl.where(mask & is_c, (dqy0 * cos_p + dqy1 * sin_p) * scale_q_60, 0.0)
            dqn1 = tl.where(mask & is_c, (-dqy0 * sin_p + dqy1 * cos_p) * scale_q_60, 0.0)
            dkn0 = tl.where(mask & is_c, dky0 * cos_p + dky1 * sin_p, 0.0)
            dkn1 = tl.where(mask & is_c, -dky0 * sin_p + dky1 * cos_p, 0.0)

            tl.atomic_add(DQW_NV_ptr + (2 * offs_p), tl.sum(dqn0 * qh0, axis=0), mask=offs_p < P_C)
            tl.atomic_add(DQW_NV_ptr + (2 * offs_p) + 1, tl.sum(dqn1 * qh1, axis=0), mask=offs_p < P_C)
            tl.atomic_add(DKW_NV_ptr + (2 * offs_p), tl.sum(dkn0 * kh0, axis=0), mask=offs_p < P_C)
            tl.atomic_add(DKW_NV_ptr + (2 * offs_p) + 1, tl.sum(dkn1 * kh1, axis=0), mask=offs_p < P_C)

            dqh0, dqh1 = dqn0 * qw0, dqn1 * qw1
            dkh0, dkh1 = dkn0 * kw0, dkn1 * kw1
            qdot = (tl.sum(dqh0 * qh0 + dqh1 * qh1, axis=1) * (1.0 / D_C))[:, None]
            kdot = (tl.sum(dkh0 * kh0 + dkh1 * kh1, axis=1) * (1.0 / D_C))[:, None]
            tl.store(DQNV_ptr + dq_row, inv_rq * (dqh0 - qh0 * qdot), mask=mask & is_c)
            tl.store(DQNV_ptr + dq_row + 1, inv_rq * (dqh1 - qh1 * qdot), mask=mask & is_c)
            tl.store(DKNV_ptr + dq_row, inv_rk * (dkh0 - kh0 * kdot), mask=mask & is_c)
            tl.store(DKNV_ptr + dq_row + 1, inv_rk * (dkh1 - kh1 * kdot), mask=mask & is_c)

            dphi = tl.where(mask & is_c, ((dqy1 * qy0 - dqy0 * qy1) + (dky1 * ky0 - dky0 * ky1)) * freq[None, :], 0.0)
            dz = tl.sum(tl.where(mask & is_hi, dky1 - dqy0, 0.0), axis=1)
            dc_t = tl.sum(dphi, axis=1) + dz * (lam * z_scale)
            tl.store(DCLK_ptr + c_off, dc_t, mask=mask_t)
            tl.atomic_add(DLAM_ptr + b * H_DK + h_dk, tl.sum(dz * c * z_scale, axis=0))


# ---------------------------------------------------------------------------
# `torch.library.custom_op` Registration (0 Dynamo Graph Breaks under torch.compile)
# ---------------------------------------------------------------------------

@torch.library.custom_op("kairos::fused_qk_pack_fwd", mutates_args=())
def _kairos_fused_qk_pack_fwd_op(
    qv: torch.Tensor,
    kv: torch.Tensor,
    qnv: torch.Tensor,
    knv: torch.Tensor,
    qw_nope: torch.Tensor,
    kw_nope: torch.Tensor,
    qw_chron: torch.Tensor,
    kw_chron: torch.Tensor,
    qw_nv: torch.Tensor,
    kw_nv: torch.Tensor,
    clock_dk: torch.Tensor,
    lam_dk: torch.Tensor,
    inv_freq: torch.Tensor,
    ssmax: torch.Tensor,
    b_sal: torch.Tensor,
    n_nope: int,
    n_vault: int,
    n_heads: int,
    d_head: int,
    has_bsal: bool,
    split_bf16: bool,
    eps: float = 1e-6,
) -> Tuple[torch.Tensor, torch.Tensor]:
    if (
        HAS_TRITON
        and qnv.is_cuda
        and d_head in (64, 128)
        and qnv.stride(-1) == 1
        and knv.stride(-1) == 1
        and qv.stride(-1) == 1
        and kv.stride(-1) == 1
    ):
        B, T, _ = qnv.shape
        d_c = d_head - 4
        d_c_nope = (d_head - 2) if has_bsal else d_head
        s_bf16 = _S_BF16_MAP[d_head]
        z_scale = math.sqrt(float(d_head)) / s_bf16
        scale_q_60 = math.sqrt(float(d_head) / float(d_c))
        scale_q_nope = math.sqrt(float(d_head) / float(d_c_nope))

        c_c = clock_dk.contiguous()
        l_c = lam_dk.contiguous()
        f_c = inv_freq.contiguous()
        s_c = ssmax.contiguous()
        b_c = b_sal.contiguous()

        q_out = torch.empty((B, n_heads, T, d_head), device=qnv.device, dtype=qnv.dtype)
        k_out = torch.empty((B, n_heads, T, d_head), device=qnv.device, dtype=qnv.dtype)
        BLOCK_T = 32 if T >= 32 else triton.next_power_of_2(max(1, T))
        _kairos_fused_qk_pack_fwd_kernel[(B * n_heads, triton.cdiv(T, BLOCK_T))](
            qv,
            kv,
            qnv,
            knv,
            qw_nope,
            kw_nope,
            qw_chron,
            kw_chron,
            qw_nv,
            kw_nv,
            c_c,
            l_c,
            f_c,
            s_c,
            b_c,
            q_out,
            k_out,
            qv.stride(0),
            qv.stride(1),
            kv.stride(0),
            kv.stride(1),
            qnv.stride(0),
            qnv.stride(1),
            knv.stride(0),
            knv.stride(1),
            T=T,
            H=n_heads,
            N_NOPE=n_nope,
            N_VAULT=n_vault,
            D_HEAD=d_head,
            D_HALF=d_head // 2,
            HAS_BSAL=bool(has_bsal),
            SPLIT_BF16=bool(split_bf16),
            BLOCK_T=BLOCK_T,
            scale_q_60=scale_q_60,
            scale_q_nope=scale_q_nope,
            s_bf16=s_bf16,
            z_scale=z_scale,
            eps=eps,
        )
        return q_out, k_out

    return _pytorch_fused_qk_pack_ref(
        qv,
        kv,
        qnv,
        knv,
        qw_nope,
        kw_nope,
        qw_chron,
        kw_chron,
        qw_nv,
        kw_nv,
        clock_dk,
        lam_dk,
        inv_freq,
        ssmax,
        b_sal,
        n_nope,
        n_vault,
        n_heads,
        d_head,
        has_bsal,
        split_bf16,
        eps,
    )


@_kairos_fused_qk_pack_fwd_op.register_fake
def _(
    qv: torch.Tensor,
    kv: torch.Tensor,
    qnv: torch.Tensor,
    knv: torch.Tensor,
    qw_nope: torch.Tensor,
    kw_nope: torch.Tensor,
    qw_chron: torch.Tensor,
    kw_chron: torch.Tensor,
    qw_nv: torch.Tensor,
    kw_nv: torch.Tensor,
    clock_dk: torch.Tensor,
    lam_dk: torch.Tensor,
    inv_freq: torch.Tensor,
    ssmax: torch.Tensor,
    b_sal: torch.Tensor,
    n_nope: int,
    n_vault: int,
    n_heads: int,
    d_head: int,
    has_bsal: bool,
    split_bf16: bool,
    eps: float = 1e-6,
) -> Tuple[torch.Tensor, torch.Tensor]:
    B, T, _ = qnv.shape
    return (
        qnv.new_empty((B, n_heads, T, d_head)),
        qnv.new_empty((B, n_heads, T, d_head)),
    )


@torch.library.custom_op("kairos::fused_qk_pack_bwd", mutates_args=())
def _kairos_fused_qk_pack_bwd_op(
    dq: torch.Tensor,
    dk: torch.Tensor,
    qv: torch.Tensor,
    kv: torch.Tensor,
    qnv: torch.Tensor,
    knv: torch.Tensor,
    qw_nope: torch.Tensor,
    kw_nope: torch.Tensor,
    qw_chron: torch.Tensor,
    kw_chron: torch.Tensor,
    qw_nv: torch.Tensor,
    kw_nv: torch.Tensor,
    clock_dk: torch.Tensor,
    lam_dk: torch.Tensor,
    inv_freq: torch.Tensor,
    ssmax: torch.Tensor,
    b_sal: torch.Tensor,
    n_nope: int,
    n_vault: int,
    n_heads: int,
    d_head: int,
    has_bsal: bool,
    split_bf16: bool,
    eps: float = 1e-6,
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
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
]:
    if (
        HAS_TRITON
        and qnv.is_cuda
        and d_head in (64, 128)
        and qnv.stride(-1) == 1
        and knv.stride(-1) == 1
        and qv.stride(-1) == 1
        and kv.stride(-1) == 1
    ):
        B, T, _ = qnv.shape
        d_c = d_head - 4
        d_c_nope = (d_head - 2) if has_bsal else d_head
        s_bf16 = _S_BF16_MAP[d_head]
        z_scale = math.sqrt(float(d_head)) / s_bf16
        scale_q_60 = math.sqrt(float(d_head) / float(d_c))
        scale_q_nope = math.sqrt(float(d_head) / float(d_c_nope))

        dq_c = dq.contiguous()
        dk_c = dk.contiguous()
        c_c = clock_dk.contiguous()
        l_c = lam_dk.contiguous()
        f_c = inv_freq.contiguous()
        s_c = ssmax.contiguous()

        dqv = torch.zeros_like(qv) if n_vault == 0 else torch.empty(qv.shape, device=qv.device, dtype=qv.dtype)
        dkv = torch.zeros_like(kv) if n_vault == 0 else torch.empty(kv.shape, device=kv.device, dtype=kv.dtype)
        dqnv = torch.empty(qnv.shape, device=qnv.device, dtype=qnv.dtype)
        dknv = torch.empty(knv.shape, device=knv.device, dtype=knv.dtype)

        dqw_nope = torch.zeros_like(qw_nope, dtype=torch.float32)
        dkw_nope = torch.zeros_like(kw_nope, dtype=torch.float32)
        dqw_chron = torch.zeros_like(qw_chron, dtype=torch.float32)
        dkw_chron = torch.zeros_like(kw_chron, dtype=torch.float32)
        dqw_nv = torch.zeros_like(qw_nv, dtype=torch.float32)
        dkw_nv = torch.zeros_like(kw_nv, dtype=torch.float32)

        dclk = torch.zeros(c_c.shape, device=c_c.device, dtype=torch.float32)
        dlam = torch.zeros(l_c.shape, device=l_c.device, dtype=torch.float32)
        dssm = torch.zeros(s_c.shape, device=s_c.device, dtype=torch.float32)
        dbsal = torch.zeros(b_sal.shape, device=b_sal.device, dtype=torch.float32)

        BLOCK_T = 32 if T >= 32 else triton.next_power_of_2(max(1, T))
        _kairos_fused_qk_pack_bwd_kernel[(B * n_heads, triton.cdiv(T, BLOCK_T))](
            dq_c,
            dk_c,
            qv,
            kv,
            qnv,
            knv,
            qw_nope,
            kw_nope,
            qw_chron,
            kw_chron,
            qw_nv,
            kw_nv,
            c_c,
            l_c,
            f_c,
            s_c,
            dqv,
            dkv,
            dqnv,
            dknv,
            dqw_nope,
            dkw_nope,
            dqw_chron,
            dkw_chron,
            dqw_nv,
            dkw_nv,
            dclk,
            dlam,
            dssm,
            dbsal,
            qv.stride(0),
            qv.stride(1),
            kv.stride(0),
            kv.stride(1),
            qnv.stride(0),
            qnv.stride(1),
            knv.stride(0),
            knv.stride(1),
            dqv.stride(0),
            dqv.stride(1),
            dqnv.stride(0),
            dqnv.stride(1),
            T=T,
            H=n_heads,
            N_NOPE=n_nope,
            N_VAULT=n_vault,
            D_HEAD=d_head,
            D_HALF=d_head // 2,
            HAS_BSAL=bool(has_bsal),
            BLOCK_T=BLOCK_T,
            scale_q_60=scale_q_60,
            scale_q_nope=scale_q_nope,
            z_scale=z_scale,
            eps=eps,
        )
        return (
            dqv,
            dkv,
            dqnv,
            dknv,
            dqw_nope.to(qw_nope.dtype),
            dkw_nope.to(kw_nope.dtype),
            dqw_chron.to(qw_chron.dtype),
            dkw_chron.to(kw_chron.dtype),
            dqw_nv.to(qw_nv.dtype),
            dkw_nv.to(kw_nv.dtype),
            dclk,
            dlam,
            dssm,
            dbsal,
        )

    # Exact PyTorch autograd fallback (CPU / non-Triton shapes)
    with torch.enable_grad():
        qv_ = qv.detach().requires_grad_(True)
        kv_ = kv.detach().requires_grad_(True)
        qnv_ = qnv.detach().requires_grad_(True)
        knv_ = knv.detach().requires_grad_(True)
        qwn_ = qw_nope.detach().requires_grad_(True)
        kwn_ = kw_nope.detach().requires_grad_(True)
        qwc_ = qw_chron.detach().requires_grad_(True)
        kwc_ = kw_chron.detach().requires_grad_(True)
        qwnv_ = qw_nv.detach().requires_grad_(True)
        kwnv_ = kw_nv.detach().requires_grad_(True)
        clk_ = clock_dk.detach().requires_grad_(True)
        lam_ = lam_dk.detach().requires_grad_(True)
        ssm_ = ssmax.detach().requires_grad_(True)
        bs_ = b_sal.detach().requires_grad_(True)
        qo, ko = _pytorch_fused_qk_pack_ref(
            qv_,
            kv_,
            qnv_,
            knv_,
            qwn_,
            kwn_,
            qwc_,
            kwc_,
            qwnv_,
            kwnv_,
            clk_,
            lam_,
            inv_freq,
            ssm_,
            bs_,
            n_nope,
            n_vault,
            n_heads,
            d_head,
            has_bsal,
            split_bf16,
            eps,
        )
        grads = torch.autograd.grad(
            (qo, ko),
            (qv_, kv_, qnv_, knv_, qwn_, kwn_, qwc_, kwc_, qwnv_, kwnv_, clk_, lam_, ssm_, bs_),
            (dq, dk),
            allow_unused=True,
        )
        inputs = (qv, kv, qnv, knv, qw_nope, kw_nope, qw_chron, kw_chron, qw_nv, kw_nv, clock_dk, lam_dk, ssmax, b_sal)
        return tuple(g if g is not None else torch.zeros_like(t) for g, t in zip(grads, inputs))


@_kairos_fused_qk_pack_bwd_op.register_fake
def _(
    dq: torch.Tensor,
    dk: torch.Tensor,
    qv: torch.Tensor,
    kv: torch.Tensor,
    qnv: torch.Tensor,
    knv: torch.Tensor,
    qw_nope: torch.Tensor,
    kw_nope: torch.Tensor,
    qw_chron: torch.Tensor,
    kw_chron: torch.Tensor,
    qw_nv: torch.Tensor,
    kw_nv: torch.Tensor,
    clock_dk: torch.Tensor,
    lam_dk: torch.Tensor,
    inv_freq: torch.Tensor,
    ssmax: torch.Tensor,
    b_sal: torch.Tensor,
    n_nope: int,
    n_vault: int,
    n_heads: int,
    d_head: int,
    has_bsal: bool,
    split_bf16: bool,
    eps: float = 1e-6,
):
    return (
        torch.empty_like(qv, memory_format=torch.contiguous_format),
        torch.empty_like(kv, memory_format=torch.contiguous_format),
        torch.empty_like(qnv, memory_format=torch.contiguous_format),
        torch.empty_like(knv, memory_format=torch.contiguous_format),
        torch.empty_like(qw_nope, memory_format=torch.contiguous_format),
        torch.empty_like(kw_nope, memory_format=torch.contiguous_format),
        torch.empty_like(qw_chron, memory_format=torch.contiguous_format),
        torch.empty_like(kw_chron, memory_format=torch.contiguous_format),
        torch.empty_like(qw_nv, memory_format=torch.contiguous_format),
        torch.empty_like(kw_nv, memory_format=torch.contiguous_format),
        torch.empty_like(clock_dk, memory_format=torch.contiguous_format),
        torch.empty_like(lam_dk, memory_format=torch.contiguous_format),
        torch.empty_like(ssmax, memory_format=torch.contiguous_format),
        torch.empty_like(b_sal, memory_format=torch.contiguous_format),
    )


def _setup_ctx(ctx, inputs, output):
    (
        qv,
        kv,
        qnv,
        knv,
        qw_nope,
        kw_nope,
        qw_chron,
        kw_chron,
        qw_nv,
        kw_nv,
        clock_dk,
        lam_dk,
        inv_freq,
        ssmax,
        b_sal,
        n_nope,
        n_vault,
        n_heads,
        d_head,
        has_bsal,
        split_bf16,
        eps,
    ) = inputs
    ctx.save_for_backward(
        qv,
        kv,
        qnv,
        knv,
        qw_nope,
        kw_nope,
        qw_chron,
        kw_chron,
        qw_nv,
        kw_nv,
        clock_dk,
        lam_dk,
        inv_freq,
        ssmax,
        b_sal,
    )
    ctx.n_nope = n_nope
    ctx.n_vault = n_vault
    ctx.n_heads = n_heads
    ctx.d_head = d_head
    ctx.has_bsal = has_bsal
    ctx.split_bf16 = split_bf16
    ctx.eps = eps


def _bwd_fn(ctx, dq, dk):
    (
        qv,
        kv,
        qnv,
        knv,
        qw_nope,
        kw_nope,
        qw_chron,
        kw_chron,
        qw_nv,
        kw_nv,
        clock_dk,
        lam_dk,
        inv_freq,
        ssmax,
        b_sal,
    ) = ctx.saved_tensors
    grads = _kairos_fused_qk_pack_bwd_op(
        dq,
        dk,
        qv,
        kv,
        qnv,
        knv,
        qw_nope,
        kw_nope,
        qw_chron,
        kw_chron,
        qw_nv,
        kw_nv,
        clock_dk,
        lam_dk,
        inv_freq,
        ssmax,
        b_sal,
        ctx.n_nope,
        ctx.n_vault,
        ctx.n_heads,
        ctx.d_head,
        ctx.has_bsal,
        ctx.split_bf16,
        ctx.eps,
    )
    (
        dqv,
        dkv,
        dqnv,
        dknv,
        dqw_nope,
        dkw_nope,
        dqw_chron,
        dkw_chron,
        dqw_nv,
        dkw_nv,
        dclk,
        dlam,
        dssm,
        dbsal,
    ) = grads
    return (
        dqv,
        dkv,
        dqnv,
        dknv,
        dqw_nope,
        dkw_nope,
        dqw_chron,
        dkw_chron,
        dqw_nv,
        dkw_nv,
        dclk,
        dlam,
        None,  # inv_freq
        dssm,
        dbsal,
        None,
        None,
        None,
        None,
        None,
        None,
        None,
    )


_kairos_fused_qk_pack_fwd_op.register_autograd(_bwd_fn, setup_context=_setup_ctx)


def kairos_fused_qk_pack(
    qv: torch.Tensor,
    kv: torch.Tensor,
    qnv: torch.Tensor,
    knv: torch.Tensor,
    qw_nope: torch.Tensor,
    kw_nope: torch.Tensor,
    qw_chron: torch.Tensor,
    kw_chron: torch.Tensor,
    qw_nv: torch.Tensor,
    kw_nv: torch.Tensor,
    clock_dk: torch.Tensor,
    lam_dk: torch.Tensor,
    inv_freq: torch.Tensor,
    ssmax: torch.Tensor,
    b_sal: torch.Tensor,
    n_nope: int,
    n_vault: int,
    n_heads: int,
    d_head: int,
    has_bsal: bool = False,
    eps: float = 1e-6,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Single-launch fused QK-RMSNorm + SSMax + RoPE + 14-bit Dekker (+ optional B3a salience) packer."""
    split_bf16 = bool(qnv.dtype == torch.bfloat16)
    if (
        HAS_TRITON
        and qnv.is_cuda
        and d_head in (64, 128)
        and qnv.stride(-1) == 1
        and knv.stride(-1) == 1
        and qv.stride(-1) == 1
        and kv.stride(-1) == 1
    ):
        return _kairos_fused_qk_pack_fwd_op(
            qv,
            kv,
            qnv,
            knv,
            qw_nope,
            kw_nope,
            qw_chron,
            kw_chron,
            qw_nv,
            kw_nv,
            clock_dk,
            lam_dk,
            inv_freq,
            ssmax,
            b_sal,
            int(n_nope),
            int(n_vault),
            int(n_heads),
            int(d_head),
            bool(has_bsal),
            split_bf16,
            float(eps),
        )
    return _pytorch_fused_qk_pack_ref(
        qv,
        kv,
        qnv,
        knv,
        qw_nope,
        kw_nope,
        qw_chron,
        kw_chron,
        qw_nv,
        kw_nv,
        clock_dk,
        lam_dk,
        inv_freq,
        ssmax,
        b_sal,
        int(n_nope),
        int(n_vault),
        int(n_heads),
        int(d_head),
        bool(has_bsal),
        split_bf16,
        float(eps),
    )
