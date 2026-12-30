"""$0 Local Pre-Flight Test Suite for `kairos-lm` (`PREFLIGHT_CHECKLIST.md` & `PREREG_P0.md`)."""

from __future__ import annotations

import math

import numpy as np
import pytest
import torch
import torch.nn.functional as F

from kairos_lm.clock_ops import (
    DeepFlooredRoleSplitClock,
    TorqueEMAChronicleClock,
    VaultShiftConv4,
    apply_standard_rope_yarn,
    chunked_ema_prev_scan,
    dekker_60_4_gqa_shared_k_pack,
    dekker_60_4_qk_pack,
    pack_nope_62_2_salience,
)
from kairos_lm.eval_suite import (
    build_bpe_indentation_tables,
    build_clean_counterfactual_suite,
    build_prefix_utilization_masks,
    evaluate_d1a_calibrated,
    evaluate_d2_shadow_vault_and_mask2k,
    stratify_code_losses_numpy,
)
from kairos_lm.model import VALID_ARMS, KairosConfig, KairosLM, _sdpa_true_swa, default_config, is_no_decay_or_fp32_param


def _tiny_cfg(arm: str) -> KairosConfig:
    return KairosConfig(
        arm=arm,
        vocab_size=256,
        d_model=128,
        n_heads=8,
        n_layers=4,
        d_ff_per_layer=(256,) * 4,
        d_gate=16,
        vault_forcing_prob=0.30 if ("v03" in arm or "v04" in arm) else 0.0,
        vault_forcing_mult=4.0,
        use_v0_residual=(
            arm
            in (
                "kairos_v04_full",
                "kairos_v031_noconv_vres",
                "kairos_v041",
                "kairos_v042",
                "kairos_v042b",
                "headwise_swa512_nope_canon_v0",
                "rope_ssmax_canon_v0",
            )
        ),
    )


def test_124m_wgmma_alignment_and_param_parity() -> None:
    counts = {}
    cfgs = {}
    for arm in VALID_ARMS:
        cfg = default_config(arm)
        cfgs[arm] = cfg
        assert cfg.d_model % 16 == 0
        assert (cfg.d_model // cfg.n_heads) % 16 == 0
        assert all(d % 16 == 0 for d in cfg.d_ff_per_layer)
        m = KairosLM(cfg)
        counts[arm] = m.count_parameters()
        # Strict WGMMA % 16 == 0 on ALL QKV / O / MLP Linear GEMMs in every v0.3 / v0.3.1 / v0.4 / truth-serum arm
        if "v03" in arm or "v04" in arm or arm in ("softmax_rope_gated_ssmax", "headwise_swa512_nope_canon_v0", "rope_ssmax_canon_v0"):
            for blk in m.blocks:
                for proj_name in ("qkv", "o_proj"):
                    lin = getattr(blk.mixer, proj_name)
                    assert lin.in_features % 16 == 0 and lin.out_features % 16 == 0, (
                        f"{arm}.{proj_name}: ({lin.in_features}, {lin.out_features}) violates % 16 == 0"
                    )
                assert blk.mlp.w_gate_up.out_features % 16 == 0
                assert blk.mlp.w_down.in_features % 16 == 0

    ref = counts["hybrid3to1_gdn_nope_gated"]
    for arm, n in counts.items():
        rel_diff = abs(n - ref) / float(ref)
        assert rel_diff <= 0.0002, f"{arm}: {n:,} vs ref {ref:,} (rel={rel_diff:.6f} > 0.0002)"
    # Verify hybrid v0.3 lin_gate refunds >= +256 total d_ff to SwiGLU vs v0.2 EMA hybrid
    assert sum(cfgs["kairos_v03_hybrid3to1"].d_ff_per_layer) >= sum(cfgs["kairos_v02_hybrid3to1"].d_ff_per_layer) + 256
    # Verify 4x KV reduction on 3:1 hybrid AND 4.29x lossless W=2048 ring eviction on kairos_v03/v031/v04 softmax
    sm_mem = KairosLM(cfgs["kairos_softmax_deepfloor"]).kv_and_state_bytes(32, 65536, 2)
    hyb_mem = KairosLM(cfgs["kairos_hybrid3to1"]).kv_and_state_bytes(32, 65536, 2)
    v03_sm_mem = KairosLM(cfgs["kairos_v03_softmax"]).kv_and_state_bytes(32, 65536, 2)
    v04_sm_mem = KairosLM(cfgs["kairos_v04_full"]).kv_and_state_bytes(32, 65536, 2)
    v03_hyb_mem = KairosLM(cfgs["kairos_v03_hybrid3to1"]).kv_and_state_bytes(32, 65536, 2)
    assert hyb_mem["kv_gb"] == pytest.approx(sm_mem["kv_gb"] / 4.0, rel=1e-4)
    assert hyb_mem["total_gb"] < sm_mem["total_gb"] * 0.30
    assert v03_sm_mem["ring2048_total_gb"] < 19.0, f"Expected < 19 GB ring2048 KV, got {v03_sm_mem}"
    assert v04_sm_mem["ring2048_total_gb"] < 19.0, f"Expected < 19 GB ring2048 KV, got {v04_sm_mem}"
    assert v03_hyb_mem["ring2048_total_gb"] < 6.0, f"Expected < 6 GB ring2048 hybrid state, got {v03_hyb_mem}"


@pytest.mark.parametrize("arm", VALID_ARMS)
def test_exact_causality_zero_future_leak(arm: str) -> None:
    torch.manual_seed(42)
    m = KairosLM(_tiny_cfg(arm)).eval()
    x1 = torch.randint(0, 256, (2, 24))
    x2 = x1.clone()
    x2[:, 12:] = (x2[:, 12:] + 17) % 256
    with torch.no_grad():
        l1, _, _ = m(x1, use_fla=False)
        l2, _, _ = m(x2, use_fla=False)
    diff_pre = float((l1[:, :12] - l2[:, :12]).abs().max().item())
    diff_post = float((l1[:, 12:] - l2[:, 12:]).abs().max().item())
    assert diff_pre == 0.0, f"{arm} leaked future tokens: max diff={diff_pre}"
    assert diff_post > 1e-4, f"{arm} outputs insensitive to suffix perturbation"


@pytest.mark.parametrize("T", [17, 128, 129, 300])
def test_chunked_ema_scan_exactness_and_backward(T: int) -> None:
    torch.manual_seed(7)
    B, H, D = 2, 4, 8
    u = torch.randn(B, H, T, D, requires_grad=True)
    gamma = torch.linspace(0.2, 0.92, steps=H, requires_grad=True)

    # Naive reference
    s_ref = []
    cur = torch.zeros(B, H, D)
    g_v = gamma.view(1, H, 1)
    for t in range(T):
        s_ref.append(cur)
        cur = g_v * cur + (1.0 - g_v) * u[:, :, t, :]
    s_prev_ref = torch.stack(s_ref, dim=2)
    last_ref = cur

    s_prev_fast, last_fast = chunked_ema_prev_scan(u, gamma, chunk_size=128)
    assert float((s_prev_fast - s_prev_ref).abs().max().item()) < 1e-5
    assert float((last_fast - last_ref).abs().max().item()) < 1e-5

    # Backward parity
    w = torch.randn_like(s_prev_ref)
    w_last = torch.randn_like(last_ref)
    loss_ref = (s_prev_ref * w).sum() + (last_ref * w_last).sum()
    du_ref, dg_ref = torch.autograd.grad(loss_ref, (u, gamma), retain_graph=True)
    loss_fast = (s_prev_fast * w).sum() + (last_fast * w_last).sum()
    du_fast, dg_fast = torch.autograd.grad(loss_fast, (u, gamma))
    assert float((du_fast - du_ref).abs().max().item()) < 1e-4
    assert float((dg_fast - dg_ref).abs().max().item()) < 1e-3


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_dekker_60_4_precision_and_grad_flow(dtype: torch.dtype) -> None:
    torch.manual_seed(11)
    B, H, T, Dh = 1, 4, 32, 64
    q_c = torch.randn(B, H, T, 60, dtype=dtype)
    k_c = torch.randn(B, H, T, 60, dtype=dtype)
    v = torch.randn(B, H, T, Dh, dtype=dtype)
    # Test huge 16k-like clock values (~10,000) where single-bf16 collapses!
    clock = torch.linspace(10000.0, 10031.0, steps=T).view(1, 1, T).expand(B, H, T).clone().requires_grad_(True)
    lambdas = torch.tensor([0.001, 0.01, 0.03, 0.06], requires_grad=True)
    inv_freq = 1.0 / (10000.0 ** (torch.arange(0, 60, 2, dtype=torch.float32) / 64.0))
    ssmax = torch.full((1, 1, T, 1), 1.35)

    qf, kf, _ = dekker_60_4_qk_pack(q_c, k_c, v, clock, lambdas, inv_freq, vault_ssmax=ssmax, n_vault=1)
    # Tail inner product / sqrt(64) must equal exact -lam * (C_m - C_n)
    q_tail = qf[..., 60:].float()
    k_tail = kf[..., 60:].float()
    dots = torch.matmul(q_tail, k_tail.transpose(-2, -1)) / math.sqrt(64.0)
    expected = -lambdas.view(1, H, 1, 1) * (clock.unsqueeze(-1) - clock.unsqueeze(-2))
    tol = 2e-4 if dtype == torch.float32 else 1e-2
    err = float((dots - expected).abs().max().item())
    assert err < tol, f"Dekker error {err:.6f} >= {tol} for {dtype}"
    if dtype == torch.bfloat16:
        # Compare against naive single-bf16 rounding at lambda*C = 600 (error ~ 4.0 nats vs ~0.005 for Dekker!)
        s_bf = float(torch.tensor(64.0 ** 0.25, dtype=torch.bfloat16).item())
        z_single = (lambdas.view(1, H, 1) * clock * (8.0 / s_bf)).to(torch.bfloat16).float()
        single_dots = (-(z_single.unsqueeze(-1) - z_single.unsqueeze(-2)) * s_bf) / 8.0
        single_err = float((single_dots - expected).abs().max().item())
        assert single_err > 100.0 * err, f"Expected >100x Dekker advantage over single-bf16: {single_err} vs {err}"

    # Exact gradient wrt clock & lambdas (must be non-zero and match analytical formula without 2x double-count)
    loss = (dots * torch.triu(torch.ones(T, T), diagonal=1)).sum()
    dc, dlam = torch.autograd.grad(loss, (clock, lambdas))
    loss_ref = (expected * torch.triu(torch.ones(T, T), diagonal=1)).sum()
    dc_ref, dlam_ref = torch.autograd.grad(loss_ref, (clock, lambdas))
    assert float((dc - dc_ref).abs().max().item() / max(1e-6, dc_ref.abs().max().item())) < 2e-2
    assert float((dlam - dlam_ref).abs().max().item() / max(1e-6, dlam_ref.abs().max().item())) < 2e-2


@pytest.mark.parametrize("clock_mode", ["ema", "linear"])
def test_deep_floor_anti_shadow_vault_invariant(clock_mode: str) -> None:
    clk = DeepFlooredRoleSplitClock(d_model=128, n_heads=12, mode=clock_mode, d_gate=16)
    # Adversarially drive all learnable floor/lambda/gate parameters to -100!
    with torch.no_grad():
        clk.eps_logit.fill_(-100.0)
        clk.spiral_eta.fill_(-100.0)
        if clock_mode == "linear":
            clk.lin_gate.bias.fill_(-100.0)
        else:
            clk.alpha.fill_(-100.0)
    x = torch.randn(2, 32, 128)
    g, _, lam = clk(x)
    eps = clk.get_epsilons()

    # Vault heads h=0..2 stay hard-zero floor
    assert float(eps[:3].abs().max().item()) == 0.0
    assert float(lam[:3].max().item()) < 1e-6
    # Discourse heads h=3..9 obey strict >= 0.15 floor & >= 0.004 lambda
    assert float(g[:, 3:10].min().item()) >= 0.15 - 1e-6
    assert float(lam[3:10].min().item()) >= 0.004 - 1e-6
    # Rulers h=10..11 obey strict >= 0.50 floor & >= 0.015 lambda
    assert float(g[:, 10:].min().item()) >= 0.50 - 1e-6
    assert float(lam[10:].min().item()) >= 0.015 - 1e-6
    # Guaranteed >= 8.6 nats minimum damping at Delta_t = 14,336 for all non-vault heads
    min_damp_14k = float((lam[3:] * eps[3:]).min().item()) * 14336.0
    assert min_damp_14k >= 8.6 - 1e-3


@pytest.mark.parametrize("arm", VALID_ARMS)
def test_zero_dead_weights_and_clean_gradients(arm: str) -> None:
    torch.manual_seed(123)
    m = KairosLM(_tiny_cfg(arm))
    x = torch.randint(0, 256, (2, 32))
    y = torch.randint(0, 256, (2, 32))
    _, loss, _ = m(x, targets=y, use_fla=False)
    assert torch.isfinite(loss)
    loss.backward()
    dead = []
    for name, p in m.named_parameters():
        if not p.requires_grad:
            continue
        if p.grad is None or not torch.isfinite(p.grad).all() or float(p.grad.abs().max().item()) == 0.0:
            dead.append(name)
    assert not dead, f"{arm} has dead/NaN parameter gradients: {dead}"


def test_arm4_so3_knockouts_and_restore() -> None:
    torch.manual_seed(99)
    m = KairosLM(_tiny_cfg("kairos_hybrid3to1_so3")).eval()
    x = torch.randint(0, 256, (2, 24))
    with torch.no_grad():
        base_logits, _, diags = m(x, use_fla=False, return_diagnostics=True)
    assert diags is not None and "omega_raw" in diags[0]

    # Build rank-1 u1 axes matching modal_p0_124m.py
    u1_axes = []
    for d in diags:
        if "omega_raw" in d:
            w = d["omega_raw"].float()
            _, H_, _, B4_, _ = w.shape
            u1 = torch.zeros(1, H_, 1, B4_, 3)
            for hi in range(H_):
                for bi in range(B4_):
                    _, _, vh = torch.linalg.svd(w[:, hi, :, bi, :].reshape(-1, 3), full_matrices=False)
                    u1[0, hi, 0, bi] = vh[0]
            u1_axes.append(u1)
        else:
            u1_axes.append(None)

    m.set_knockout("abelianize_rank1", u1_axes)
    with torch.no_grad():
        ko_r1_logits, _, ko_r1_diags = m(x, use_fla=False, return_diagnostics=True)
    assert float(ko_r1_diags[0]["eff_rank_omega"].item()) <= 1.05
    assert float((ko_r1_logits - base_logits).abs().max().item()) > 1e-6

    m.set_knockout("zero_gauge")
    with torch.no_grad():
        ko_z_logits, _, ko_z_diags = m(x, use_fla=False, return_diagnostics=True)
    assert float(ko_z_diags[0]["omega_norm_max"].item()) == 0.0
    assert float((ko_z_logits - base_logits).abs().max().item()) > 1e-6

    m.set_knockout(None)
    with torch.no_grad():
        restored, _, _ = m(x, use_fla=False)
    assert float((restored - base_logits).abs().max().item()) == 0.0


@pytest.mark.parametrize("arm", VALID_ARMS)
def test_d2_audit_parity_and_eval_suite_smoke(arm: str) -> None:
    torch.manual_seed(7)
    m = KairosLM(_tiny_cfg(arm)).eval()
    docs = np.random.default_rng(0).integers(0, 256, size=(4, 65), dtype=np.int64)
    bundle = build_prefix_utilization_masks(docs, target_len=16, local_len=16, top_k_common=10)
    res = evaluate_d2_shadow_vault_and_mask2k(m, docs, bundle, device="cpu", use_bf16=False)
    assert res["d2a_mass"]["parity_max_doc_nll_diff"] < 1e-4
    assert "truncate_2k_minus_intact" in res["d2b_losses"]["all_target"]["paired_deltas"]


def test_d1a_and_bpe_indentation_smoke() -> None:
    import tiktoken

    enc = tiktoken.get_encoding("gpt2")
    tables = build_bpe_indentation_tables(enc, enc.eot_token)
    sample_py = "def foo():\n    if True:\n        for i in range(3):\n            x = i + 1\n"
    ids = np.asarray(enc.encode_ordinary(sample_py), dtype=np.int64)
    xs = ids[:-1][None, :]
    ys = ids[1:][None, :]
    losses = np.ones_like(xs, dtype=np.float64) * 2.5
    strat = stratify_code_losses_numpy(xs, ys, losses, tables)
    assert strat["ind8_cnt"] >= 1 and strat["ind12_cnt"] >= 1

    # D1a builder + evaluator on tiny GPT-2 vocab model
    cfg = KairosConfig(
        arm="kairos_hybrid3to1",
        vocab_size=50304,
        d_model=64,
        n_heads=4,
        n_layers=2,
        d_ff_per_layer=(128, 128),
        d_gate=8,
    )
    m = KairosLM(cfg).eval()
    prose = enc.encode_ordinary("The quick brown fox jumps over the lazy dog in a peaceful green forest. " * 20)
    docs = np.asarray([prose[:193], prose[5:198]], dtype=np.int64)
    suite = build_clean_counterfactual_suite(docs, enc, horizons=(128, 192), n_pairs=4, fact_offset=16)
    res = evaluate_d1a_calibrated(m, docs, suite, device="cpu", use_bf16=False)
    assert "T128" in res and "T192" in res
    assert "cal_neutral" in res["T192"] and "cal_nobind" in res["T192"]


def test_yarn_anti_strawman_qk_mscale2() -> None:
    """PREFLIGHT Rule 1.2: Peng et al. YaRN MUST scale BOTH q and k by mscale -> mscale^2 logit temp."""
    torch.manual_seed(5)
    q = torch.randn(1, 4, 64, 64)
    k = torch.randn(1, 4, 64, 64)
    inv_freq = 1.0 / (10000.0 ** (torch.arange(0, 64, 2, dtype=torch.float32) / 64.0))
    q_raw, k_raw = apply_standard_rope_yarn(q, k, inv_freq, use_yarn=False, orig_max_len=16)
    q_yn, k_yn = apply_standard_rope_yarn(q, k, inv_freq, use_yarn=True, orig_max_len=16)
    expected_mscale = 0.1 * math.log(4.0) + 1.0
    # At pos 0 angles are identically 0, so ratio of norms and dot products isolates exact mscale & mscale^2
    assert float(q_yn[:, :, 0].norm() / q_raw[:, :, 0].norm()) == pytest.approx(expected_mscale, rel=1e-5)
    assert float(k_yn[:, :, 0].norm() / k_raw[:, :, 0].norm()) == pytest.approx(expected_mscale, rel=1e-5)
    dot_raw = (q_raw[:, :, 0] * k_raw[:, :, 0]).sum(dim=-1)
    dot_yn = (q_yn[:, :, 0] * k_yn[:, :, 0]).sum(dim=-1)
    assert torch.allclose(dot_yn, dot_raw * (expected_mscale ** 2), rtol=1e-5, atol=1e-5)


def test_kairos_v02_pure_nope_vault_and_nonvault_floor() -> None:
    """Verify Kairos v0.2 vault heads have zero rotation/zero decay while non-vault heads enforce floors."""
    from kairos_lm.model import KairosSoftmaxLayer

    layer = KairosSoftmaxLayer(d_model=192, n_heads=12, mode="kairos_v02", clock_mode="ema", d_gate=16).eval()
    with torch.no_grad():
        # Push SSMax -> 0 so vault Q/K should be strictly position-independent (identical tokens -> identical Q/K)
        layer.ssmax_logit.fill_(-50.0)
        # Adversarially crush non-vault clock params to verify floor invariant holds
        layer.clock.eps_logit.fill_(-100.0)
        layer.clock.spiral_eta.fill_(-100.0)
        layer.clock.alpha.fill_(-100.0)

    x_const = torch.randn(1, 1, 192).expand(1, 32, 192).contiguous()
    with torch.no_grad():
        q, k, _, diag, _ = layer._prep_qkv(x_const, return_diagnostics=True)
    # Vault heads 0..2: Q and K at t=0 and t=31 must be bit-identical (zero rotation, zero decay!)
    assert float((q[:, :3, 0] - q[:, :3, 31]).abs().max().item()) < 1e-6
    assert float((k[:, :3, 0] - k[:, :3, 31]).abs().max().item()) < 1e-6
    # Non-vault heads 3..11: strict floors enforced
    assert diag is not None
    assert float(diag["g_nonvault_min"].item()) >= 0.15 - 1e-6
    assert float(diag["lam_nonvault_min"].item()) >= 0.004 - 1e-6


def test_yarn_peng_eq18_log_frequency_ramp() -> None:
    """Verify exact Peng et al. (2023) Eq. 18 log-frequency dimension ramp (NOT linear-in-rotations)."""
    d_rot = 64
    orig_max_len = 1024
    T = 16384  # scale = 16
    rope_base = 10000.0
    inv_freq = 1.0 / (rope_base ** (torch.arange(0, d_rot, 2, dtype=torch.float32) / d_rot))
    # Unit-basis vector [1, 0, 1, 0, ...] lets us read out exact rotation angle at pos=1 via atan2(y1, y0)!
    q = torch.zeros(1, 1, T, d_rot)
    q[:, :, :, 0::2] = 1.0
    k = q.clone()
    q_yn, _ = apply_standard_rope_yarn(
        q, k, inv_freq, use_yarn=True, orig_max_len=orig_max_len, rope_base=rope_base, apply_mscale=False
    )
    y0 = q_yn[0, 0, 1, 0::2]
    y1 = q_yn[0, 0, 1, 1::2]
    eff_freq = torch.atan2(y1, y0)
    # Pair i=10: low=5.6558, high=17.6970 -> keep_frac = 1 - (10-low)/(high-low) = 0.6392
    # eff_freq[10] / inv_freq[10] = 0.6392 + 0.3608 / 16 = 0.66175 (bugged linear-in-rotations gave ~0.309!)
    ratio_10 = float((eff_freq[10] / inv_freq[10]).item())
    assert ratio_10 == pytest.approx(0.66175, rel=2e-3), f"Expected Peng Eq.18 ratio ~0.6618 at i=10, got {ratio_10}"
    assert float((eff_freq[4] / inv_freq[4]).item()) == pytest.approx(1.0, rel=1e-4)
    assert float((eff_freq[20] / inv_freq[20]).item()) == pytest.approx(1.0 / 16.0, rel=1e-3)


def test_kairos_v03_architecture_invariants() -> None:
    """Verify v0.3 L0-L1 0-vaults, L2+ 2-NoPE+1-ZeroRoPE-Chronicle, ShortConv1d, Vault-Forcing, & optimizer hygiene."""
    cfg_sm = default_config("kairos_v03_softmax")
    m_sm = KairosLM(cfg_sm)
    assert m_sm.blocks[0].mixer.n_vault == 0 and m_sm.blocks[0].mixer.qkv.out_features == 2208
    assert m_sm.blocks[1].mixer.n_vault == 0 and m_sm.blocks[1].mixer.qkv.out_features == 2208
    assert m_sm.blocks[2].mixer.n_vault == 3 and m_sm.blocks[2].mixer.n_pure_nope == 2
    assert m_sm.blocks[2].mixer.n_chronicle == 1 and m_sm.blocks[2].mixer.qkv.out_features == 2224

    layer = m_sm.blocks[2].mixer.eval()
    with torch.no_grad():
        layer.ssmax_logit.fill_(-50.0)
        layer.ssmax_log_tau.fill_(0.0)
        layer.clock.eps_logit.fill_(-100.0)
        layer.clock.spiral_eta.fill_(-100.0)
        layer.clock.lin_gate.bias.fill_(-100.0)
    x_const = torch.randn(1, 1, cfg_sm.d_model).expand(1, 32, cfg_sm.d_model).contiguous()
    with torch.no_grad():
        q, k, _, diag, _ = layer._prep_qkv(x_const, return_diagnostics=True)
    # After ShortConv1d(k=4) warmup (t >= 4), constant x gives identical Pure-NoPE Q/K (h=0,1)
    assert float((q[:, :2, 5] - q[:, :2, 31]).abs().max().item()) < 1e-5
    assert float((k[:, :2, 5] - k[:, :2, 31]).abs().max().item()) < 1e-5
    # Chronicle head h=2: content channels 0:60 have ZERO rotary phase, while Dekker tail carries lam >= 0.0002
    assert float((q[:, 2, 5, :60] - q[:, 2, 31, :60]).abs().max().item()) < 1e-5
    assert float((k[:, 2, 5, :60] - k[:, 2, 31, :60]).abs().max().item()) < 1e-5
    assert diag is not None
    assert float(diag["lam_chron_mean"].item()) >= 0.0002 - 1e-6
    assert float(diag["g_nonvault_min"].item()) >= 0.15 - 1e-6
    assert float(diag["lam_nonvault_min"].item()) >= 0.004 - 1e-6

    # Vault-Forcing strictly active ONLY in train() mode and scales ONLY non-vault heads (leaving h=0,1,2 untouched!)
    layer.train()
    with torch.no_grad():
        vf_one = torch.ones((1, 1, 1))
        vf_four = torch.full((1, 1, 1), 4.0)
        q1, k1, _, _, _ = layer._prep_qkv(x_const, vf_scale=vf_one)
        q4, k4, _, _, _ = layer._prep_qkv(x_const, vf_scale=vf_four)
    assert float((q1[:, :3] - q4[:, :3]).abs().max().item()) == 0.0
    assert float((k1[:, :3] - k4[:, :3]).abs().max().item()) == 0.0
    assert float((q1[:, 3:, 10, 60] * 4.0 - q4[:, 3:, 10, 60]).abs().max().item()) < 1e-4

    # Eval mode must be 100% deterministic (Vault-Forcing off!)
    tiny_v03 = KairosLM(_tiny_cfg("kairos_v03_softmax")).eval()
    x_id = torch.randint(0, 256, (4, 16))
    with torch.no_grad():
        la, _, _ = tiny_v03(x_id, use_fla=False)
        lb, _, _ = tiny_v03(x_id, use_fla=False)
    assert float((la - lb).abs().max().item()) == 0.0

    # Optimizer hygiene: u_proj, v_q_conv, v_k_conv, ssmax_log_tau -> no_decay; GDN alpha_proj & beta_proj -> BOTH decay!
    m_hyb = KairosLM(default_config("kairos_v03_hybrid3to1"))
    pm_sm = dict(m_sm.named_parameters())
    pm_hyb = dict(m_hyb.named_parameters())
    assert is_no_decay_or_fp32_param("blocks.0.mixer.clock.u_proj.weight", pm_sm["blocks.0.mixer.clock.u_proj.weight"])
    assert is_no_decay_or_fp32_param("blocks.2.mixer.v_q_conv.weight", pm_sm["blocks.2.mixer.v_q_conv.weight"])
    assert is_no_decay_or_fp32_param("blocks.2.mixer.ssmax_log_tau", pm_sm["blocks.2.mixer.ssmax_log_tau"])
    assert not is_no_decay_or_fp32_param("blocks.0.mixer.alpha_proj.weight", pm_hyb["blocks.0.mixer.alpha_proj.weight"])
    assert not is_no_decay_or_fp32_param("blocks.0.mixer.beta_proj.weight", pm_hyb["blocks.0.mixer.beta_proj.weight"])


def test_gqa_shared_k_dekker_65k_precision_and_grad() -> None:
    """Verify Exact-r_eff Shared-K 4:1 GQA Dekker packing in bf16 up to C=65,000 + clean autograd."""
    torch.manual_seed(19)
    B, H_q, H_kv, T, Dh = 1, 8, 2, 16, 64
    q_c = torch.randn(B, H_q, T, 60, dtype=torch.bfloat16)
    k_c = torch.randn(B, H_kv, T, 60, dtype=torch.bfloat16)
    v = torch.randn(B, H_kv, T, Dh, dtype=torch.bfloat16)
    clock_kv = torch.linspace(65000.0, 65015.0, steps=T).view(1, 1, T).expand(B, H_kv, T).clone().requires_grad_(True)
    lambdas_q = torch.tensor([0.0, 0.0, 0.0005, 0.001, 0.004, 0.015, 0.03, 0.06], requires_grad=True)
    inv_freq = 1.0 / (10000.0 ** (torch.arange(0, 60, 2, dtype=torch.float32) / 64.0))
    rot_mask_kv = torch.tensor([[[0.0], [1.0]]], dtype=torch.float32)

    qf, kf, _ = dekker_60_4_gqa_shared_k_pack(
        q_c, k_c, v, clock_kv, lambdas_q, inv_freq, lam_ref=0.01, rot_mask_kv_f32=rot_mask_kv
    )
    kf_rep = kf.repeat_interleave(H_q // H_kv, dim=1)
    dots = torch.matmul(qf[..., 60:].float(), kf_rep[..., 60:].float().transpose(-2, -1)) / math.sqrt(64.0)
    c_rep = clock_kv.repeat_interleave(H_q // H_kv, dim=1)
    expected = -lambdas_q.view(1, H_q, 1, 1) * (c_rep.unsqueeze(-1) - c_rep.unsqueeze(-2))
    err = (dots - expected).abs()
    assert float(err[:, :2].max().item()) == 0.0
    assert float(err[:, 2].max().item()) < 2e-3
    diag_err_ruler = float(torch.diagonal(err[0, 7]).max().item())
    assert diag_err_ruler < 0.05, f"Expected <0.05 diag error at C=65k, got {diag_err_ruler}"

    loss = (dots * torch.triu(torch.ones(T, T), diagonal=1)).sum()
    dc, dlam = torch.autograd.grad(loss, (clock_kv, lambdas_q))
    assert torch.isfinite(dc).all() and float(dc.abs().max().item()) > 1e-4
    assert torch.isfinite(dlam).all() and float(dlam[2:].abs().min().item()) > 1e-2


def test_true_swa_exactness_vs_dense_mask() -> None:
    """Verify `_sdpa_true_swa` matches exact dense token-wise causal sliding window `0 <= m - n < W`."""
    torch.manual_seed(29)
    B, H, T, Dh, W = 2, 4, 64, 32, 12
    q = torch.randn(B, H, T, Dh)
    k = torch.randn(B, H, T, Dh)
    v = torch.randn(B, H, T, Dh)
    idx = torch.arange(T)
    dense_mask = (idx.view(1, T) <= idx.view(T, 1)) & ((idx.view(T, 1) - idx.view(1, T)) < W)
    ref = F.scaled_dot_product_attention(q, k, v, attn_mask=dense_mask)
    got = _sdpa_true_swa(q, k, v, window=W, chunk_q=9)
    assert float((got - ref).abs().max().item()) < 1e-5


def test_detached_discourse_only_vault_forcing() -> None:
    """Verify v0.3.1/v0.4 Vault-Forcing touches ONLY L2+ Discourse heads and detaches 4x downward grad!"""
    for arm in ("kairos_v031", "kairos_v031_b1", "kairos_v04_full"):
        m = KairosLM(default_config(arm)).train()
        x = torch.randn(2, 16, 768)
        m_false = torch.zeros((2, 1, 1), dtype=torch.bool)
        m_true = torch.ones((2, 1, 1), dtype=torch.bool)

        # 1. L0 (0 vaults) must completely ignore vf_mask_bool
        with torch.no_grad():
            q0_f, k0_f, _, _, _ = m.blocks[0].mixer._prep_qkv(x, vf_mask_bool=m_false)
            q0_t, k0_t, _, _, _ = m.blocks[0].mixer._prep_qkv(x, vf_mask_bool=m_true)
        assert float((q0_f - q0_t).abs().max().item()) == 0.0
        assert float((k0_f - k0_t).abs().max().item()) == 0.0

        # 2. L2: h=0,1,2 (Vault+Chronicle) & h=10,11 (Rulers) bit-identical; h=3..9 (Discourse) 4x in fwd; ZERO grad wrt spiral_eta!
        l2 = m.blocks[2].mixer
        with torch.no_grad():
            q_f, k_f, _, _, _ = l2._prep_qkv(x, vf_mask_bool=m_false)
            q_t, k_t, _, _, _ = l2._prep_qkv(x, vf_mask_bool=m_true)
        assert float((q_f[:, :3] - q_t[:, :3]).abs().max().item()) == 0.0
        assert float((q_f[:, 10:] - q_t[:, 10:]).abs().max().item()) == 0.0
        assert float((q_f[:, 3:10, 8, 60] * 4.0 - q_t[:, 3:10, 8, 60]).abs().max().item()) < 1e-4

        # Verify ZERO 4x perverse backward gradient on Discourse spiral_eta when vf_mask_bool is all-True!
        l2.zero_grad(set_to_none=True)
        q_gt, k_gt, _, _, _ = l2._prep_qkv(x, vf_mask_bool=m_true)
        loss_disc = (q_gt[:, 3:10, :, 60:] * k_gt[:, 3:10, :, 60:]).sum()
        loss_disc.backward()
        g_eta = l2.clock.spiral_eta.grad
        assert g_eta is None or float(g_eta[:7].abs().max().item()) == 0.0, f"{arm}: leaked VF grad {g_eta[:7]}"

    # 3. kairos_v041: Detached Discourse-Only VF on BOTH L0-L1 (h=0..9 forced & detached, rulers 10..11 untouched) & L2+!
    m41 = KairosLM(default_config("kairos_v041")).train()
    x = torch.randn(2, 16, 768)
    m_false = torch.zeros((2, 1, 1), dtype=torch.bool)
    m_true = torch.ones((2, 1, 1), dtype=torch.bool)
    l0 = m41.blocks[0].mixer
    with torch.no_grad():
        q0_f, _, _, _, _ = l0._prep_qkv(x, vf_mask_bool=m_false)
        q0_t, _, _, _, _ = l0._prep_qkv(x, vf_mask_bool=m_true)
    assert float((q0_f[:, 10:] - q0_t[:, 10:]).abs().max().item()) == 0.0, "v041 L0 rulers must be untouched by VF"
    assert float((q0_f[:, :10, 8, 60] * 4.0 - q0_t[:, :10, 8, 60]).abs().max().item()) < 1e-4, "v041 L0 discourse must 4x"
    l0.zero_grad(set_to_none=True)
    q0_g, k0_g, _, _, _ = l0._prep_qkv(x, vf_mask_bool=m_true)
    (q0_g[:, :10, :, 60:] * k0_g[:, :10, :, 60:]).sum().backward()
    g0_eta = l0.clock.spiral_eta.grad
    assert g0_eta is None or float(g0_eta[:10].abs().max().item()) == 0.0, f"v041 L0 leaked VF grad {g0_eta[:10]}"
    # Verify log-space B1 Chronicle bounds [0.0001, 0.0018]
    c2 = m41.blocks[2].mixer.chron_clock
    with torch.no_grad():
        c2.lam_eta.fill_(100.0)
        assert abs(float(c2.get_lambda().item()) - 0.0018) < 1e-6
        c2.lam_eta.fill_(-100.0)
        assert abs(float(c2.get_lambda().item()) - 0.0001) < 1e-6

    # 4. kairos_v042: Detached Chronicle + Discourse VF, depth-stratified B1 bounds, & static tau on Chronicle!
    m42 = KairosLM(default_config("kairos_v042")).train()
    l2_42 = m42.blocks[2].mixer  # even -> med [0.0005, 0.0030]
    l3_42 = m42.blocks[3].mixer  # odd -> slow [0.0001, 0.0008]
    assert abs(float(l2_42.chron_clock.get_lambda().item()) - 0.0012) < 1e-5
    assert abs(float(l3_42.chron_clock.get_lambda().item()) - 0.0003) < 1e-5
    # Verify static tau on Chronicle (s_chron == 0 -> constant across positions T!)
    ssm42 = l2_42._build_ssmax(64, x.device)
    assert float((ssm42[0, 2, 0, 0] - ssm42[0, 2, 63, 0]).abs().item()) == 0.0
    assert float(ssm42[0, 0, 63, 0].item()) > float(ssm42[0, 0, 0, 0].item())
    # Verify Pure-NoPE (0,1) & Rulers (10,11) untouched, Chronicle (2) forced >= 4/T, ZERO grad leak to chron_clock!
    with torch.no_grad():
        q2_f, _, _, _, _ = l2_42._prep_qkv(x, vf_mask_bool=m_false)
        q2_t, _, _, _, _ = l2_42._prep_qkv(x, vf_mask_bool=m_true)
    assert float((q2_f[:, :2] - q2_t[:, :2]).abs().max().item()) == 0.0
    assert float((q2_f[:, 10:] - q2_t[:, 10:]).abs().max().item()) == 0.0
    assert float(q2_t[:, 2, 8, 60].abs().mean().item()) > 10.0 * float(q2_f[:, 2, 8, 60].abs().mean().item())
    l2_42.zero_grad(set_to_none=True)
    q2_g, k2_g, _, _, _ = l2_42._prep_qkv(x, vf_mask_bool=m_true)
    (q2_g[:, 2:10, :, 60:] * k2_g[:, 2:10, :, 60:]).sum().backward()
    assert l2_42.chron_clock.lam_eta.grad is None or float(l2_42.chron_clock.lam_eta.grad.abs().max().item()) == 0.0
    g2_eta = l2_42.clock.spiral_eta.grad
    assert g2_eta is None or float(g2_eta[:7].abs().max().item()) == 0.0

    # 5. kairos_v042b: Bounded-Window Chronicle SSMax + ZERO VF grad leak to ALL chron_clock & forced discourse clock params!
    m42b = KairosLM(default_config("kairos_v042b")).train()
    l0_42b = m42b.blocks[0].mixer
    l2_42b = m42b.blocks[2].mixer  # even -> med [0.0005, 0.0030]
    l3_42b = m42b.blocks[3].mixer  # odd -> slow [0.0001, 0.0008]
    # Bounded-Window Chronicle SSMax grows from t=0..1024 and saturates cleanly at 1/lam as t -> 1e6!
    ssm_short = l2_42b._build_ssmax(64, x.device, lam_chron=l2_42b.chron_clock.get_lambda())
    ssm_long = l2_42b._build_ssmax(16384, x.device, lam_chron=l2_42b.chron_clock.get_lambda())
    assert float(ssm_short[0, 2, 63, 0].item()) > float(ssm_short[0, 2, 0, 0].item())
    # At 16k, Chronicle SSMax must be strictly smaller than Pure-NoPE SSMax (bounded at 1/lam!)
    assert float(ssm_long[0, 2, -1, 0].item()) < float(ssm_long[0, 0, -1, 0].item())
    # Assert ZERO grad leak into ALL chron_clock params (lam_eta, tau_raw, kappa_raw, gamma_logit) on VF batches!
    l2_42b.zero_grad(set_to_none=True)
    q2b, k2b, _, _, _ = l2_42b._prep_qkv(x, vf_mask_bool=m_true)
    (q2b[:, 2:10, :, 60:] * k2b[:, 2:10, :, 60:]).sum().backward()
    for pname, p in l2_42b.chron_clock.named_parameters():
        assert p.grad is None or float(p.grad.abs().max().item()) == 0.0, f"v042b leaked VF grad to chron_clock.{pname}: {p.grad}"
    assert l2_42b.clock.spiral_eta.grad is None or float(l2_42b.clock.spiral_eta.grad[:7].abs().max().item()) == 0.0
    assert l2_42b.clock.lin_gate.weight.grad is None or float(l2_42b.clock.lin_gate.weight.grad[:7].abs().max().item()) == 0.0
    # Also assert L0-L1 forced discourse clocks get ZERO VF grad leak!
    l0_42b.zero_grad(set_to_none=True)
    q0b, k0b, _, _, _ = l0_42b._prep_qkv(x, vf_mask_bool=m_true)
    (q0b[:, :10, :, 60:] * k0b[:, :10, :, 60:]).sum().backward()
    assert l0_42b.clock.spiral_eta.grad is None or float(l0_42b.clock.spiral_eta.grad[:10].abs().max().item()) == 0.0
    assert l0_42b.clock.gamma_logit.grad is None or float(l0_42b.clock.gamma_logit.grad[:10].abs().max().item()) == 0.0
    assert l0_42b.clock.alpha.grad is None or float(l0_42b.clock.alpha.grad[:10].abs().max().item()) == 0.0


def test_truth_serum_arms_swa_and_suffix_kv() -> None:
    """Verify headwise_swa512_nope_canon_v0 audit parity + native SWA(512) and suffix-demo KV builder."""
    from kairos_lm.eval_suite import evaluate_bpe_fewshot_unadapted_kv

    torch.manual_seed(42)
    # 1. headwise_swa512_nope_canon_v0: exact intact_native vs intact_exact parity and zero nonvault distant mass
    cfg_swa = _tiny_cfg("headwise_swa512_nope_canon_v0")
    m_swa = KairosLM(cfg_swa).eval()
    # Shrink swa_window to 8 on tiny seq_len=32 to exercise SWA boundary directly
    for blk in m_swa.blocks:
        blk.mixer.swa_window = 8
    x = torch.randint(0, cfg_swa.vocab_size, (1, 32))
    pos = torch.arange(24, 32)
    with torch.no_grad():
        lg_nat, _, _ = m_swa(x, logits_positions=pos)
        lg_ex, st_list = m_swa.forward_with_softmax_audit(x, pos, local_start=16, target_start=24, audit_mode="intact_exact", swa_window=16)
        lg_tswa, _ = m_swa.forward_with_softmax_audit(x, pos, local_start=16, target_start=24, audit_mode="true_swa_nonvault", swa_window=16)
    assert float((lg_nat - lg_ex).abs().max().item()) < 1e-4
    assert float((lg_nat - lg_tswa).abs().max().item()) < 1e-4
    # On L0-L1 (0 vaults) all heads have 0 dist_mass; on L2-L3 non-vault heads (2..7) have 0 dist_mass!
    for li, st in st_list:
        dm = st["dist_mass"]
        nv = m_swa.blocks[li].mixer.n_vault
        assert float(dm[:, nv:].abs().max().item()) == 0.0, f"L{li} SWA nonvault leaked dist_mass={dm[:, nv:].max()}"

    # 2. Suffix-demo KV evaluation runs cleanly on tiny model and preserves exact sequence length
    m_rc = KairosLM(_tiny_cfg("rope_ssmax_canon_v0")).eval()
    val_toks = np.random.default_rng(7).integers(0, 200, size=4096, dtype=np.int64)
    cues = {"prefix": [201, 202], "assign": [203], "query": [204, 205], "keys": list(range(210, 230)), "vals": list(range(230, 250))}
    res_suf = evaluate_bpe_fewshot_unadapted_kv(
        m_rc, val_toks, cues, seq_lens=(256,), batch_size=2, n_samples=2, n_demos=2, device="cpu", demo_position="suffix"
    )
    assert res_suf["demo_position"] == "suffix"
    assert "T256_overwritten_acc" in res_suf and "T256_untouched_acc" in res_suf


def test_b1_b2_b3a_exact_identities() -> None:
    """Verify B1 Torque-EMA Chronicle pause/tick + bounds, B2 shift-add exactness vs Conv1d, & B3a 62+2 salience."""
    torch.manual_seed(31)
    # B1: Torque-EMA pauses on constant resonant input and ticks sharply on opposing torque!
    b1 = TorqueEMAChronicleClock(d_gate=16, lam_min=0.0001, lam_max=0.0006)
    u = torch.ones(1, 32, 16)
    u[:, 20:, :] = -1.0  # sudden 180-deg torque flip at t=20!
    g, _, lam, _ = b1(u)
    assert float(g[0, 0, 10:19].mean().item()) < 0.02, f"Expected near-zero resonant tick, got {g[0, 0, 10:19].mean()}"
    assert float(g[0, 0, 20].item()) > 0.40, f"Expected strong torque tick at flip, got {g[0, 0, 20]}"
    # Adversarial lambda clamp check
    with torch.no_grad():
        b1.lam_eta.fill_(100.0)
        assert float(b1.get_lambda().item()) <= 0.0006 + 1e-7
        b1.lam_eta.fill_(-100.0)
        assert float(b1.get_lambda().item()) >= 0.0001 - 1e-7

    # B2: VaultShiftConv4 (use_complex_bind=False) bit-matches nn.Conv1d(k=4, pad=3, groups=C)!
    C = 32
    sc = VaultShiftConv4(C, use_complex_bind=False)
    conv = torch.nn.Conv1d(C, C, kernel_size=4, padding=3, groups=C, bias=True)
    with torch.no_grad():
        # Conv1d kernel order is [t-3, t-2, t-1, t] -> flip of VaultShiftConv4 [w0=t, w1=t-1, w2=t-2, w3=t-3]
        conv.weight.copy_(sc.weight.flip(0).T.unsqueeze(1))
        conv.bias.copy_(sc.bias)
    x = torch.randn(2, 24, C)
    y_sc = sc(x)
    y_ref = x + F.silu(conv(x.transpose(1, 2))[..., :24].transpose(1, 2))
    assert float((y_sc - y_ref).abs().max().item()) < 1e-5

    # B3a: 62+2 Pure-NoPE key-folded salience exact dot product in bf16 + clean grad
    q_c = torch.randn(1, 2, 16, 62, dtype=torch.bfloat16)
    k_c = torch.randn(1, 2, 16, 62, dtype=torch.bfloat16)
    b_sal = torch.linspace(-3.5, 3.5, steps=16).view(1, 1, 16).expand(1, 2, 16).clone().requires_grad_(True)
    ssmax = torch.ones(1, 2, 16, 1)
    qf, kf = pack_nope_62_2_salience(q_c, k_c, b_sal, ssmax, d_head=64, out_dtype=torch.bfloat16)
    tail_dots = torch.matmul(qf[..., 62:].float(), kf[..., 62:].float().transpose(-2, -1)) / math.sqrt(64.0)
    expected = b_sal.unsqueeze(2).expand(1, 2, 16, 16)
    assert float((tail_dots - expected).abs().max().item()) < 1e-2
    db = torch.autograd.grad(tail_dots.sum(), b_sal)[0]
    assert torch.isfinite(db).all() and float(db.abs().min().item()) > 10.0

    # Verify WGMMA fused widths for all 4 v0.3.1 / v0.4 arms
    assert KairosLM(default_config("kairos_v031")).blocks[0].mixer.qkv.out_features == 2592
    assert KairosLM(default_config("kairos_v031")).blocks[2].mixer.qkv.out_features == 2224
    assert KairosLM(default_config("kairos_v031_b1")).blocks[2].mixer.qkv.out_features == 2240
    assert KairosLM(default_config("kairos_v04_full")).blocks[2].mixer.qkv.out_features == 2256

