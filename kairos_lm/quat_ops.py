"""Exact SU(2) / SO(3)+1 Quaternion Lie Algebra, Scans, and Reference Recurrences.

Mathematical Conventions (Strictly Verified Against Unit Tests):
- Quaternions are `(w, x, y, z)` in `R^4` with unit norm `w^2 + x^2 + y^2 + z^2 = 1`.
- Adjoint SO(3)+1 action `T_g(v) = g (*) v (*) g*` preserves scalar lane `v[..., 0]` and
  rotates `v[..., 1:4]` in `SO(3)`.
- `quat_exp(omega, half_angle=True)` (DEFAULT):
      U = (cos(||omega|| / 2), sinc(||omega|| / 2) * (omega / 2))
  Under `T_U`, the SO(3) rotation angle is EXACTLY `||omega||` (hitting 180 deg at `||omega|| = pi`).
  Therefore `smooth_norm_clamp(omega, max_norm=2.5)` strictly caps single-step SO(3) rotation angles
  below `2.5 rad (< pi)`, eliminating wrap-around aliasing.
  Pass `half_angle=False` only when loading legacy `gauge-gdn v1.0` checkpoints (where angle = 2*||omega||).
- `quat_cayley2(omega)`:
      Cay_H(omega / 2) = (1 - 0.25*||omega||^2, omega) / (1 + 0.25*||omega||^2)
  Hits exact 180 deg (w = 0) at finite `||omega|| = 2` (conformal radial slope 0.500x origin) and
  approaches 360 deg = I (w = -1) as `||omega|| -> inf`.
- `quat_cayley2x2(omega1, omega2)`:
      Cay_H(omega2 / 2) (*) Cay_H(omega1 / 2)
  Hits exact 180 deg at small equal norms `||omega1|| = ||omega2|| = 2*(sqrt(2) - 1) ~= 0.8284`
  (conformal radial slope 0.854x origin), preventing equator stall on discrete involutions.
- `parallel_quat_scan(u)`:
  Exact O(log T) causal left prefix product `G_0 = u_0`, `G_t = u_t (*) G_{t-1}` along `dim=2`,
  with exact O(T) Lie-algebra reverse-cumsum backward:
      S_t = sum_{s >= t} Im(G_s^* (*) dG_s),   dU_t = (G_t (*) S_t) (*) G_{t-1}^*.
"""

from __future__ import annotations

from typing import Optional, Tuple

import torch
import torch.nn.functional as F


def quat_mul(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """Hamilton product `a (*) b` on last dim `(..., 4)`."""
    aw, ax, ay, az = a.unbind(dim=-1)
    bw, bx, by, bz = b.unbind(dim=-1)
    return torch.stack(
        [
            aw * bw - ax * bx - ay * by - az * bz,
            aw * bx + ax * bw + ay * bz - az * by,
            aw * by - ax * bz + ay * bw + az * bx,
            aw * bz + ax * by - ay * bx + az * bw,
        ],
        dim=-1,
    )


def quat_conj(q: torch.Tensor) -> torch.Tensor:
    """Quaternion conjugate `(w, -x, -y, -z)`."""
    return torch.cat([q[..., :1], -q[..., 1:]], dim=-1)


def quat_normalize(q: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    norm = torch.sqrt((q * q).sum(dim=-1, keepdim=True).clamp(min=eps * eps))
    return q / norm


def smooth_norm_clamp(omega: torch.Tensor, max_norm: float = 2.5, eps: float = 1e-8) -> torch.Tensor:
    """C-infinity radial norm bound: `max_norm * tanh(||w|| / max_norm) * (w / ||w||)`.

    Slope == 1.0 at origin; with `quat_exp(..., half_angle=True)`, `max_norm = 2.5` bounds
    the SO(3) single-step rotation angle strictly below `2.5 rad < pi`.
    """
    norm = torch.sqrt((omega * omega).sum(dim=-1, keepdim=True) + eps * eps)
    scale = (max_norm * torch.tanh(norm / max_norm)) / norm
    return omega * scale


def quat_exp(omega: torch.Tensor, half_angle: bool = True) -> torch.Tensor:
    """Singularity-free exponential map `su(2) ~ R^3 -> SU(2)`.

    When `half_angle=True` (default): `U = (cos(||w||/2), sinc(||w||/2) * (w/2))`,
    so the adjoint SO(3) rotation angle is exact `||w||` (`||w|| = pi` is 180 deg).
    """
    h = 0.5 * omega if half_angle else omega
    theta_sq = (h * h).sum(dim=-1, keepdim=True)
    small = theta_sq < 1e-6
    safe_sq = torch.where(small, torch.ones_like(theta_sq), theta_sq)
    theta = torch.sqrt(safe_sq)
    cos_t = torch.where(
        small,
        1.0 - 0.5 * theta_sq + (theta_sq * theta_sq) / 24.0,
        torch.cos(theta),
    )
    sinc_t = torch.where(
        small,
        1.0 - theta_sq / 6.0 + (theta_sq * theta_sq) / 120.0,
        torch.sin(theta) / theta,
    )
    return torch.cat([cos_t, sinc_t * h], dim=-1)


def quat_cayley2(omega: torch.Tensor) -> torch.Tensor:
    """Conformal 1-step quaternion Cayley map `Cay_H(w/2)`: hits 180 deg SO(3) at finite `||w|| = 2`."""
    r_sq = (omega * omega).sum(dim=-1, keepdim=True)
    q_r2 = 0.25 * r_sq
    inv_denom = 1.0 / (1.0 + q_r2)
    w = (1.0 - q_r2) * inv_denom
    xyz = omega * inv_denom
    return torch.cat([w, xyz], dim=-1)


def quat_cayley2x2(omega1: torch.Tensor, omega2: torch.Tensor) -> torch.Tensor:
    """Two-factor conformal Cayley map `Cay_H(w2/2) (*) Cay_H(w1/2)`.

    Hits exact 180 deg SO(3) at small equal norms `||w1|| = ||w2|| = 2*(sqrt(2)-1) ~= 0.8284`
    (conformal radial slope `0.854` vs `0.500` for 1-step `quat_cayley2`).
    """
    return quat_mul(quat_cayley2(omega2), quat_cayley2(omega1))


def quat_act_so3(g: torch.Tensor, v: torch.Tensor, conj: bool = False) -> torch.Tensor:
    """Exact 18-FLOP Rodrigues SO(3)+1 conjugation `T_g(v) = g (*) v (*) g*` (or `g* (*) v (*) g`).

    Preserves channel 0 (`v[..., 0]`) and rotates channels `(1, 2, 3)`.
    Accepts `v` with shape `(*g.shape[:-1], 4)` or `(*g.shape[:-2], B4*4)`.
    """
    reshaped = False
    orig_shape = v.shape
    if v.shape[-1] != 4:
        v = v.view(*v.shape[:-1], v.shape[-1] // 4, 4)
        reshaped = True
    g0 = g[..., 0:1]
    gv = -g[..., 1:4] if conj else g[..., 1:4]
    v0 = v[..., 0:1]
    vv = v[..., 1:4]
    t = 2.0 * torch.linalg.cross(gv, vv, dim=-1)
    yv = vv + g0 * t + torch.linalg.cross(gv, t, dim=-1)
    out = torch.cat([v0, yv], dim=-1)
    return out.view(orig_shape) if reshaped else out


def quat_to_rotmat(g: torch.Tensor) -> torch.Tensor:
    """Convert unit quaternion `(..., 4)` into exact 3x3 SO(3) rotation matrix `(..., 3, 3)`."""
    w, x, y, z = quat_normalize(g).unbind(dim=-1)
    r00 = 1.0 - 2.0 * (y * y + z * z)
    r01 = 2.0 * (x * y - w * z)
    r02 = 2.0 * (x * z + w * y)
    r10 = 2.0 * (x * y + w * z)
    r11 = 1.0 - 2.0 * (x * x + z * z)
    r12 = 2.0 * (y * z - w * x)
    r20 = 2.0 * (x * z - w * y)
    r21 = 2.0 * (y * z + w * x)
    r22 = 1.0 - 2.0 * (x * x + y * y)
    row0 = torch.stack([r00, r01, r02], dim=-1)
    row1 = torch.stack([r10, r11, r12], dim=-1)
    row2 = torch.stack([r20, r21, r22], dim=-1)
    return torch.stack([row0, row1, row2], dim=-2)


class _FastQuatScanFn(torch.autograd.Function):
    """Exact O(log T) Kogge-Stone forward + O(T) su(2) reverse-cumsum backward."""

    @staticmethod
    def forward(ctx, u: torch.Tensor) -> torch.Tensor:
        T = u.shape[2]
        g = quat_normalize(u)
        step = 1
        while step < T:
            g_hi = quat_normalize(quat_mul(g[:, :, step:], g[:, :, :-step]))
            g = torch.cat([g[:, :, :step], g_hi], dim=2)
            step <<= 1
        ctx.save_for_backward(u, g)
        return g

    @staticmethod
    def backward(ctx, grad_g: torch.Tensor):
        u_in, g = ctx.saved_tensors
        # Exact left-accumulated Lie VJP: S_t = sum_{s>=t} Im(G_s^* (*) dG_s)
        terms = quat_mul(quat_conj(g), grad_g)
        terms_im = torch.cat([torch.zeros_like(terms[..., :1]), terms[..., 1:]], dim=-1)
        s_rev = torch.flip(torch.cumsum(torch.flip(terms_im, dims=[2]), dim=2), dims=[2])
        adj = quat_mul(g, s_rev)

        ident = torch.zeros_like(g[:, :, :1])
        ident[..., 0] = 1.0
        g_prev = torch.cat([ident, g[:, :, :-1]], dim=2)
        du_unit = quat_mul(adj, quat_conj(g_prev))

        u_norm_sq = (u_in * u_in).sum(dim=-1, keepdim=True).clamp(min=1e-16)
        u_norm = torch.sqrt(u_norm_sq)
        u_hat = u_in / u_norm
        du = (du_unit - (du_unit * u_hat).sum(dim=-1, keepdim=True) * u_hat) / u_norm
        return du


def parallel_quat_scan(u: torch.Tensor) -> torch.Tensor:
    """Exact O(log T) causal prefix product `G_0 = u_0`, `G_t = u_t (*) G_{t-1}` along `dim=2`."""
    return _FastQuatScanFn.apply(u)


def apply_so2_graded(theta: torch.Tensor, x: torch.Tensor, conj: bool = False) -> torch.Tensor:
    """Graded 1+3 Abelian SO(2) control: preserves lanes (0, 3) and rotates (1, 2) by `theta`."""
    B, H, T, B4 = theta.shape
    xv = x.view(B, H, T, B4, 4)
    c = torch.cos(theta)
    s = -torch.sin(theta) if conj else torch.sin(theta)
    x0 = xv[..., 0]
    x1 = xv[..., 1]
    x2 = xv[..., 2]
    x3 = xv[..., 3]
    y1 = c * x1 - s * x2
    y2 = s * x1 + c * x2
    return torch.stack([x0, y1, y2, x3], dim=-1).view_as(x)


def apply_ko_omega(
    omega: torch.Tensor,
    ko_mode: Optional[str],
    u1_axis: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Zero-retrain causal knockout on `omega: (..., 3)`:
    - `None`: intact 3D SO(3).
    - `'zero_gauge'`: identically zero (no rotation).
    - `'abelianize_rank1'` (`I2b`): norm-preserving projection onto 1D axis `u1_axis`.
    """
    if ko_mode is None:
        return omega
    if ko_mode == "zero_gauge":
        return torch.zeros_like(omega)
    if ko_mode == "abelianize_rank1":
        if u1_axis is None:
            u1 = torch.zeros_like(omega)
            u1[..., 0] = 1.0
        else:
            u1 = u1_axis.to(device=omega.device, dtype=omega.dtype)
            while u1.dim() < omega.dim():
                u1 = u1.unsqueeze(0)
        dot = (omega * u1).sum(dim=-1, keepdim=True)
        sign = torch.where(dot >= 0.0, torch.ones_like(dot), -torch.ones_like(dot))
        mag = torch.linalg.norm(omega, dim=-1, keepdim=True)
        return (sign * mag) * u1
    raise ValueError(f"Unknown ko_mode: {ko_mode}")


def effective_rank_3d(omega: torch.Tensor) -> torch.Tensor:
    """Shannon effective rank of 3D generator covariance in `[1, 3]`."""
    flat = omega.detach().float().reshape(-1, 3)
    gram = (flat.T @ flat) / max(1, flat.shape[0])
    eig = torch.linalg.eigvalsh(gram).clamp(min=1e-12)
    p = eig / eig.sum()
    return torch.exp(-(p * torch.log(p)).sum())


def gated_deltanet_recurrence(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    alpha: torch.Tensor,
    beta: torch.Tensor,
    initial_state: Optional[torch.Tensor] = None,
    return_final_state: bool = False,
) -> torch.Tensor | Tuple[torch.Tensor, torch.Tensor]:
    """Exact sequential reference Gated DeltaNet recurrence (CPU & fp64 verification).

    Args:
        q, k: `(B, H, T, Dk)` (k L2-normalized).
        v: `(B, H, T, Dv)`.
        alpha, beta: `(B, H, T)`.
        initial_state: optional `(B, H, Dv, Dk)`.
    """
    orig_dtype = q.dtype
    work_dtype = torch.float64 if q.dtype == torch.float64 else torch.float32
    qf = q.to(work_dtype)
    kf = k.to(work_dtype)
    vf = v.to(work_dtype)
    af = alpha.to(work_dtype)
    bf = beta.to(work_dtype)

    B, H, T, Dk = qf.shape
    Dv = vf.shape[-1]
    if initial_state is None:
        M = torch.zeros((B, H, Dv, Dk), dtype=work_dtype, device=qf.device)
    else:
        M = initial_state.to(work_dtype).clone()

    outs = []
    for t in range(T):
        M_prev = af[:, :, t].unsqueeze(-1).unsqueeze(-1) * M
        kt = kf[:, :, t]
        vt = vf[:, :, t]
        qt = qf[:, :, t]
        bt = bf[:, :, t].unsqueeze(-1)
        pred = torch.einsum("bhvk,bhk->bhv", M_prev, kt)
        err = bt * (vt - pred)
        M = M_prev + torch.einsum("bhv,bhk->bhvk", err, kt)
        outs.append(torch.einsum("bhvk,bhk->bhv", M, qt))

    out = torch.stack(outs, dim=2).to(orig_dtype)
    if return_final_state:
        return out, M.to(orig_dtype)
    return out


def deltaproduct2_recurrence(
    q: torch.Tensor,
    k1: torch.Tensor,
    v1: torch.Tensor,
    beta1: torch.Tensor,
    k2: torch.Tensor,
    v2: torch.Tensor,
    beta2: torch.Tensor,
    alpha: torch.Tensor,
) -> torch.Tensor:
    """Exact sequential 2-reflection DeltaProduct(2) reference recurrence."""
    orig_dtype = q.dtype
    work_dtype = torch.float64 if q.dtype == torch.float64 else torch.float32
    qf, k1f, v1f = q.to(work_dtype), k1.to(work_dtype), v1.to(work_dtype)
    k2f, v2f = k2.to(work_dtype), v2.to(work_dtype)
    b1f, b2f, af = beta1.to(work_dtype), beta2.to(work_dtype), alpha.to(work_dtype)

    B, H, T, Dk = qf.shape
    Dv = v1f.shape[-1]
    M = torch.zeros((B, H, Dv, Dk), dtype=work_dtype, device=qf.device)
    outs = []
    for t in range(T):
        M = af[:, :, t].unsqueeze(-1).unsqueeze(-1) * M
        for kf, vf, bf in ((k1f[:, :, t], v1f[:, :, t], b1f[:, :, t]), (k2f[:, :, t], v2f[:, :, t], b2f[:, :, t])):
            pred = torch.einsum("bhvk,bhk->bhv", M, kf)
            err = bf.unsqueeze(-1) * (vf - pred)
            M = M + torch.einsum("bhv,bhk->bhvk", err, kf)
        outs.append(torch.einsum("bhvk,bhk->bhv", M, qf[:, :, t]))
    return torch.stack(outs, dim=2).to(orig_dtype)
