"""Subspace-Pure `Muon-Kairos` Optimizer, Norm-Aware Logit Clipping & WSD VF Anneal (`Kairos v0.5`).

Strict Scaling Guard #1 (Dual Independent Audit):
  - Newton-Schulz orthogonalized momentum (`Muon`) touches ONLY whitelisted 2D linear projections:
      `w_q`, `w_k`, `w_v`, `o_proj`, `w_gate_up`, `w_down`
    (NEVER fused with `u_chron_proj`, `u_proj`, `lin_gate`, `consult_gate`, `tdiff_gate`, `VaultShiftConv4`,
    norms, clocks, embeddings, or scalars!).
  - Every other parameter routes strictly to fused `AdamW` (`weight_decay = 0.0` for all non-embedding params).
  - Replaces no-op `QK-Clip` behind `HeadRMSNorm` with exact Norm-Aware Logit Clipping bounding
    `L_max_h = (||w_q_h||_2 * ||w_k_h||_2 / sqrt(d_c)) * max_{t <= T} ssmax_h(t) <= tau_clip`.
"""

from __future__ import annotations

import math
from typing import Any, Dict, Iterable, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

MUON_WHITELIST_SUFFIXES = (
    ".w_q.weight",
    ".w_k.weight",
    ".w_v.weight",
    ".o_proj.weight",
    ".w_gate_up.weight",
    ".w_down.weight",
)


def is_muon_whitelisted(name: str, param: torch.Tensor) -> bool:
    """True iff `param` is a pure 2D attention/MLP projection safe for Newton-Schulz orthogonalization."""
    return param.ndim == 2 and name.endswith(MUON_WHITELIST_SUFFIXES)


def newton_schulz_5(G: torch.Tensor, steps: int = 5, eps: float = 1e-7) -> torch.Tensor:
    """Quintic Newton-Schulz orthogonalization (`a=3.4445, b=-4.7750, c=2.0315`) in `bf16` (fp32 on CPU)."""
    assert G.ndim == 2
    a, b, c = 3.4445, -4.7750, 2.0315
    work_dtype = torch.bfloat16 if G.is_cuda else torch.float32
    X = G.to(work_dtype)
    transposed = X.shape[0] > X.shape[1]
    if transposed:
        X = X.T
    X = X / (X.float().norm().clamp(min=eps).to(work_dtype))
    for _ in range(steps):
        A = X @ X.T
        B = b * A + c * (A @ A)
        X = a * X + B @ X
    if transposed:
        X = X.T
    return X.to(G.dtype)


def newton_schulz_5_batched(G: torch.Tensor, steps: int = 5, eps: float = 1e-7) -> torch.Tensor:
    """Batched quintic Newton-Schulz orthogonalization over `(K, M, N)` same-shape 2D projections via `bmm`."""
    assert G.ndim == 3
    a, b, c = 3.4445, -4.7750, 2.0315
    work_dtype = torch.bfloat16 if G.is_cuda else torch.float32
    X = G.to(work_dtype)
    transposed = X.shape[1] > X.shape[2]
    if transposed:
        X = X.transpose(1, 2).contiguous()
    norms = X.float().flatten(1).norm(dim=1).clamp(min=eps).view(X.shape[0], 1, 1).to(work_dtype)
    X = X / norms
    for _ in range(steps):
        A = torch.bmm(X, X.transpose(1, 2))
        B = b * A + c * torch.bmm(A, A)
        X = a * X + torch.bmm(B, X)
    if transposed:
        X = X.transpose(1, 2)
    return X.to(G.dtype)


class MuonKairosOptimizer:
    """Hybrid Subspace-Pure Muon (whitelisted 2D matrices) + AdamW (embeddings, convs, clocks, gates, norms)."""

    def __init__(
        self,
        model: nn.Module,
        lr_muon: float = 0.02,
        lr_adam: float = 3e-4,
        momentum: float = 0.95,
        nesterov: bool = True,
        ns_steps: int = 5,
        weight_decay_muon: float = 0.01,
        weight_decay_emb: float = 0.0,
        betas_adam: Tuple[float, float] = (0.9, 0.95),
    ) -> None:
        muon_params: List[torch.Tensor] = []
        adam_emb_params: List[torch.Tensor] = []
        adam_nodecay_params: List[torch.Tensor] = []
        self.muon_names: List[str] = []
        self.adam_names: List[str] = []

        seen = set()
        for name, p in model.named_parameters():
            if not p.requires_grad or id(p) in seen:
                continue
            seen.add(id(p))
            if is_muon_whitelisted(name, p):
                muon_params.append(p)
                self.muon_names.append(name)
            else:
                self.adam_names.append(name)
                if "tok_emb" in name or "lm_head" in name:
                    adam_emb_params.append(p)
                else:
                    adam_nodecay_params.append(p)

        self.muon_params = muon_params
        self.base_lr_muon = float(lr_muon)
        self.base_lr_adam = float(lr_adam)
        self.lr_muon = float(lr_muon)
        self.momentum = float(momentum)
        self.nesterov = bool(nesterov)
        self.ns_steps = int(ns_steps)
        self.weight_decay_muon = float(weight_decay_muon)
        self._buf: Dict[int, torch.Tensor] = {}
        # Group same-shape Muon matrices into batched `bmm` buckets (~6-8 launches/step instead of 144+)
        buckets: Dict[Tuple[Tuple[int, ...], torch.dtype, torch.device], List[torch.Tensor]] = {}
        for p in muon_params:
            key = (tuple(p.shape), p.dtype, p.device)
            buckets.setdefault(key, []).append(p)
        self._muon_buckets: List[List[torch.Tensor]] = list(buckets.values())
        self._bucket_bufs: Dict[int, torch.Tensor] = {}

        adam_groups = []
        if adam_emb_params:
            adam_groups.append({"params": adam_emb_params, "weight_decay": weight_decay_emb, "lr": lr_adam})
        if adam_nodecay_params:
            adam_groups.append({"params": adam_nodecay_params, "weight_decay": 0.0, "lr": lr_adam})
        use_fused = bool(any(p.is_cuda for p in adam_emb_params + adam_nodecay_params))
        self.adam = torch.optim.AdamW(adam_groups, lr=lr_adam, betas=betas_adam, fused=use_fused)

    def zero_grad(self, set_to_none: bool = True) -> None:
        self.adam.zero_grad(set_to_none=set_to_none)
        for p in self.muon_params:
            if set_to_none:
                p.grad = None
            elif p.grad is not None:
                p.grad.zero_()

    def set_lr_scale(self, scale: float) -> None:
        self.lr_muon = self.base_lr_muon * scale
        for pg in self.adam.param_groups:
            pg["lr"] = self.base_lr_adam * scale

    @torch.no_grad()
    def step(self) -> None:
        self.adam.step()
        lr = self.lr_muon
        mom = self.momentum
        wd = self.weight_decay_muon
        for bi, plist in enumerate(self._muon_buckets):
            if all(p.grad is not None for p in plist):
                g_stack = torch.stack([p.grad for p in plist], dim=0)
                buf = self._bucket_bufs.get(bi)
                if buf is None or buf.shape != g_stack.shape or buf.device != g_stack.device:
                    buf = torch.zeros_like(g_stack)
                    self._bucket_bufs[bi] = buf
                buf.mul_(mom).add_(g_stack)
                g_eff = g_stack.add(buf, alpha=mom) if self.nesterov else buf
                orth = newton_schulz_5_batched(g_eff, steps=self.ns_steps)
                rms_scale = 0.2 * math.sqrt(max(plist[0].shape[0], plist[0].shape[1]))
                if wd > 0.0:
                    torch._foreach_mul_(plist, 1.0 - lr * wd)
                torch._foreach_add_(plist, list(orth.unbind(0)), alpha=-lr * rms_scale)
            else:
                # Sparse-grad fallback (e.g., partial layer updates in unit tests)
                for p in plist:
                    g = p.grad
                    if g is None:
                        continue
                    pid = id(p)
                    buf = self._buf.get(pid)
                    if buf is None:
                        buf = torch.zeros_like(g)
                        self._buf[pid] = buf
                    buf.mul_(mom).add_(g)
                    g_eff = g.add(buf, alpha=mom) if self.nesterov else buf
                    orth = newton_schulz_5(g_eff, steps=self.ns_steps)
                    rms_scale = 0.2 * math.sqrt(max(p.shape[0], p.shape[1]))
                    if wd > 0.0:
                        p.mul_(1.0 - lr * wd)
                    p.add_(orth, alpha=-lr * rms_scale)


@torch.no_grad()
def apply_norm_aware_logit_clip_(
    model: nn.Module,
    max_seq_len: int = 4096,
    tau_clip: float = 80.0,
    return_stats: bool = True,
) -> Dict[str, float]:
    """Zero-sync on-GPU post-step Norm-Aware Logit Clipping for `HeadRMSNorm` layers.

    Bounds exact post-norm content dot-product ceiling:
        L_max_h = (||w_q||_2 * ||w_k||_2 / sqrt(d_c)) * max_{t <= max_seq_len} ssmax_h(t) <= tau_clip
    and clamps `ssmax_log_tau in [-2.0, 2.0]` with at most ONE GPU->CPU sync if `return_stats=True`.
    """
    blocks = getattr(model, "blocks", [])
    if len(blocks) == 0:
        return {"max_logit_bound": 0.0, "n_clipped": 0}
    dev = next(model.parameters()).device
    log_pos = math.log1p(max_seq_len / 16.0)
    one_t = torch.ones((), device=dev, dtype=torch.float32)
    tau_t = torch.tensor(float(tau_clip), device=dev, dtype=torch.float32)
    lmax_tensors: List[torch.Tensor] = []

    for blk in blocks:
        mx = blk.mixer
        ssm_l = getattr(mx, "ssmax_logit", None)
        ssm_t = getattr(mx, "ssmax_log_tau", None)
        if ssm_t is not None:
            ssm_t.data.clamp_(-2.0, 2.0)
        d_c = float(getattr(mx, "d_c", getattr(mx, "d_head", 64)))
        inv_sqrt_dc = 1.0 / math.sqrt(max(1.0, d_c))

        pairs: List[Tuple[nn.Parameter, nn.Parameter, torch.Tensor]] = []
        n_nope = int(getattr(mx, "n_nope_q", 0))
        if n_nope > 0 and hasattr(mx, "q_norm_nope") and hasattr(mx, "k_norm_vault"):
            s_max = one_t
            if ssm_l is not None and ssm_t is not None:
                s = F.softplus(ssm_l[:n_nope].float()).max()
                tau = torch.exp(ssm_t[:n_nope].float().clamp(-2.0, 2.0).max())
                s_max = tau * (1.0 + s * log_pos)
            pairs.append((mx.q_norm_nope.weight, mx.k_norm_vault.weight, s_max))
        if int(getattr(mx, "n_chron_q", 0)) > 0 and hasattr(mx, "q_norm_chron") and hasattr(mx, "k_norm_vault"):
            tau_c = one_t
            if ssm_t is not None:
                tau_c = torch.exp(ssm_t[n_nope:].float().clamp(-2.0, 2.0).max())
            if ssm_l is not None and ssm_l.numel() > n_nope:
                sc = F.softplus(ssm_l[n_nope:].float()).max()
                tau_c = tau_c * (1.0 + sc * log_pos)
            pairs.append((mx.q_norm_chron.weight, mx.k_norm_vault.weight, tau_c))
        if hasattr(mx, "q_norm_nv") and hasattr(mx, "k_norm_nv"):
            pairs.append((mx.q_norm_nv.weight, mx.k_norm_nv.weight, one_t))
        if hasattr(mx, "q_norm") and hasattr(mx, "k_norm"):
            s_max = one_t
            if ssm_l is not None and ssm_t is not None:
                s = F.softplus(ssm_l.float()).max()
                tau = torch.exp(ssm_t.float().clamp(-2.0, 2.0).max())
                s_max = tau * (1.0 + s * log_pos)
            pairs.append((mx.q_norm.weight, mx.k_norm.weight, s_max))

        for wq, wk, s_mult in pairs:
            l_max = (wq.float().norm() * wk.float().norm()) * inv_sqrt_dc * s_mult
            lmax_tensors.append(l_max)
            scale = torch.where(l_max > tau_t, torch.sqrt(tau_t / l_max.clamp(min=1e-8)), one_t)
            wq.data.mul_(scale.to(wq.dtype))
            wk.data.mul_(scale.to(wk.dtype))

    if not return_stats or not lmax_tensors:
        return {"max_logit_bound": 0.0, "n_clipped": 0}
    stacked = torch.stack(lmax_tensors)
    stats_cpu = torch.stack([stacked.max(), (stacked > tau_t).sum().float()]).cpu()
    return {"max_logit_bound": round(float(stats_cpu[0].item()), 2), "n_clipped": int(stats_cpu[1].item())}


def wsd_lr_and_vf_prob(
    step: int,
    total_steps: int,
    warmup_frac: float = 0.02,
    decay_frac: float = 0.10,
    min_lr_ratio: float = 0.05,
    base_vf_prob: float = 0.30,
) -> Tuple[float, float]:
    """Warmup-Stable-Decay LR multiplier + linear VF anneal (`base_vf_prob -> 0.0`) over final `decay_frac`."""
    warmup_steps = max(1, int(total_steps * warmup_frac))
    decay_steps = max(1, int(total_steps * decay_frac))
    decay_start = max(warmup_steps, total_steps - decay_steps)
    if step <= warmup_steps:
        lr_scale = float(step) / float(warmup_steps)
        vf_prob = base_vf_prob
    elif step < decay_start:
        lr_scale = 1.0
        vf_prob = base_vf_prob
    else:
        prog = min(1.0, max(0.0, float(step - decay_start) / float(max(1, total_steps - decay_start))))
        # Smooth cosine decay in final 10% + linear VF anneal to 0.0 so final weights match inference clocks 100%!
        lr_scale = min_lr_ratio + 0.5 * (1.0 - min_lr_ratio) * (1.0 + math.cos(math.pi * prog))
        vf_prob = base_vf_prob * (1.0 - prog)
    return lr_scale, vf_prob
