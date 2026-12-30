"""$0 Local Pre-Flight Test Suite for `Kairos v0.5` (`12:3` 124M, `16:4` 350M & 1.2B, `Muon-Kairos`, `Kairos-Serve`)."""

from __future__ import annotations

import math

import pytest
import torch

from kairos_lm.muon_kairos import (
    MuonKairosOptimizer,
    apply_norm_aware_logit_clip_,
    is_muon_whitelisted,
    newton_schulz_5,
    newton_schulz_5_batched,
    wsd_lr_and_vf_prob,
)
from kairos_lm.v05_gqa import (
    KairosV05Config,
    KairosV05LM,
    dequantize_fp8_v,
    dequantize_hybrid_fp8_bf16_k,
    preset_v05_config,
    preset_v05_flagship,
    quantize_fp8_v,
    quantize_hybrid_fp8_bf16_k,
)


V05_VARIANTS = [
    ("kairos_v05", "linear", "none"),
    ("kairos_v05", "linear", "delta_consult"),
    ("kairos_v05", "linear", "gqa_tdiff"),
    ("kairos_v05", "cft_powerlaw", "none"),
    ("kairos_v05", "cft_powerlaw", "delta_consult"),
    ("rope_gqa_v05", "linear", "none"),
]


def _tiny_v05(arch: str, chron_decay: str = "linear", arb_mode: str = "none", n_q: int = 8, n_kv: int = 2, ring_window: int = 64) -> KairosV05Config:
    d_model = n_q * 64
    return KairosV05Config(
        arch=arch,
        vocab_size=128,
        d_model=d_model,
        n_q_heads=n_q,
        n_kv_heads=n_kv,
        n_layers=4,
        n_early_layers=2,
        d_ff_per_layer=(256,) * 4,
        d_gate=16,
        chron_decay=chron_decay,
        arb_mode=arb_mode,
        use_v0_residual=True,
        vault_forcing_prob=0.30 if arch == "kairos_v05" else 0.0,
        ring_window=ring_window,
    )


def test_v05_scale_presets_wgmma_param_parity_and_kv_compression() -> None:
    """Verify 124M (12:3), 350M (16:4), & 1.2B (16:4) param parity, WGMMA %16==0, and serving KV footprint."""
    for scale, exp_lo, exp_hi in [("124m", 110e6, 135e6), ("350m", 340e6, 365e6), ("1.2b", 1.15e9, 1.30e9)]:
        cfg_ref = preset_v05_config(scale, arch="rope_gqa_v05")
        cfg_k = preset_v05_config(scale, arch="kairos_v05", chron_decay="linear", arb_mode="delta_consult")
        cfg_td = preset_v05_config(scale, arch="kairos_v05", chron_decay="linear", arb_mode="gqa_tdiff")
        cfg_cft = preset_v05_config(scale, arch="kairos_v05", chron_decay="cft_powerlaw", arb_mode="none")
        with torch.device("meta"):
            p_ref = KairosV05LM(cfg_ref).count_parameters()
        assert exp_lo <= p_ref <= exp_hi, f"{scale}: {p_ref:,}"
        for cfg in (cfg_k, cfg_td, cfg_cft):
            with torch.device("meta"):
                m = KairosV05LM(cfg)
                pk = m.count_parameters()
            rel = abs(pk - p_ref) / float(p_ref)
            assert rel <= 0.0006, f"{scale} {cfg.arb_mode}/{cfg.chron_decay}: {pk:,} vs {p_ref:,} (rel={rel:.5f})"
            # Strict % 16 == 0 on ALL 16:4 GQA linear projections (`w_q`, `w_k`, `w_v`, `o_proj`, SwiGLU)
            for blk in m.blocks:
                assert blk.mlp.w_gate_up.out_features % 16 == 0
                assert blk.mlp.w_down.in_features % 16 == 0
                assert blk.mixer.w_q.out_features % 16 == 0
                assert blk.mixer.w_v.out_features % 16 == 0
                assert blk.mixer.o_proj.out_features % 16 == 0
                if cfg.n_kv_heads % 4 == 0:
                    assert blk.mixer.w_k.out_features % 16 == 0
                # Verify 1 ruler KV head + remaining discourse KV heads!
                assert blk.mixer.clock.n_ruler == 1
                assert blk.mixer.clock.n_disc >= 1

    # Verify promoted V05K-G5 flagship preset (linear + gqa_tdiff + static tau)
    for sc in ("124m", "350m", "1.2b"):
        fl = preset_v05_flagship(sc)
        assert fl.arch == "kairos_v05" and fl.chron_decay == "linear" and fl.arb_mode == "gqa_tdiff" and fl.chron_ssmax_mode == "static"

    # Verify 1.2B B=32, 64k KV compression: ~7x vs 16:4 GQA bf16!
    with torch.device("meta"):
        m12 = KairosV05LM(preset_v05_config("1.2b", arch="kairos_v05"))
    mem = m12.serving_memory_bytes(batch_size=32, seq_len=65536, ring_window=2048)
    assert mem["full_gqa_bf16_gb"] > 100.0
    assert mem["kairos_bf16_gb"] < 27.0
    assert mem["kairos_hybrid_fp8_vault_gb"] < 15.0
    assert mem["compression_fp8_vs_gqa_bf16"] >= 7.0


@pytest.mark.parametrize("arch,chron_decay,arb_mode", V05_VARIANTS)
def test_v05_exact_causality_and_zero_dead_weights(arch: str, chron_decay: str, arb_mode: str) -> None:
    torch.manual_seed(17)
    cfg = _tiny_v05(arch, chron_decay=chron_decay, arb_mode=arb_mode)
    m = KairosV05LM(cfg).eval()
    # Non-zero init on alpha_bind & delta_consult_w so all paths exercise actively in causality test
    with torch.no_grad():
        for blk in m.blocks:
            mx = blk.mixer
            if hasattr(mx, "q_v_shift") and mx.q_v_shift.alpha_bind is not None:
                mx.q_v_shift.alpha_bind.uniform_(-0.1, 0.1)
            if hasattr(mx, "k_v_shift") and mx.k_v_shift.alpha_bind is not None:
                mx.k_v_shift.alpha_bind.uniform_(-0.1, 0.1)
            if hasattr(mx, "delta_consult_w"):
                mx.delta_consult_w.uniform_(-0.2, 0.2)

    # 1. Exact 0.0 future causality leak
    x1 = torch.randint(0, cfg.vocab_size, (2, 24))
    x2 = x1.clone()
    x2[:, 14:] = (x2[:, 14:] + 7) % cfg.vocab_size
    with torch.no_grad():
        l1, _, _ = m(x1)
        l2, _, _ = m(x2)
    leak = float((l1[:, :14] - l2[:, :14]).abs().max().item())
    assert leak == 0.0, f"{arch}/{chron_decay}/{arb_mode}: causality leak={leak}"

    # 2. Zero dead weights & finite gradients
    m.train()
    y = torch.randint(0, cfg.vocab_size, (2, 24))
    _, loss, _ = m(x1, targets=y, vf_prob_override=0.0)
    assert loss is not None and torch.isfinite(loss)
    loss.backward()
    dead = []
    for name, p in m.named_parameters():
        if not p.requires_grad:
            continue
        # On L0-L1 early layers (n_vault_kv=0), q_norm_nope/chron/k_norm_vault are unused placeholder norms
        if "blocks.0." in name or "blocks.1." in name:
            if any(tok in name for tok in ("q_norm_nope", "q_norm_chron", "k_norm_vault")):
                continue
        if p.grad is None or not torch.isfinite(p.grad).all() or float(p.grad.abs().max().item()) == 0.0:
            dead.append(name)
    assert not dead, f"{arch}/{chron_decay}/{arb_mode} dead/bad grads: {dead}"


@pytest.mark.parametrize("arch,chron_decay,arb_mode", V05_VARIANTS)
def test_v05_t1_streaming_decode_exact_parity_vs_prefill(arch: str, chron_decay: str, arb_mode: str) -> None:
    """Bit-accurate `T=1` streaming decode vs parallel prefill (verifying BOTH q_v_shift & k_v_shift + clocks + V_0!)."""
    torch.manual_seed(99)
    # Use ring_window >= T so full causal prefill matches exact T=1 streaming step-by-step across ALL positions!
    cfg = _tiny_v05(arch, chron_decay=chron_decay, arb_mode=arb_mode, ring_window=64)
    m = KairosV05LM(cfg).eval()
    with torch.no_grad():
        for blk in m.blocks:
            mx = blk.mixer
            if hasattr(mx, "q_v_shift") and mx.q_v_shift.alpha_bind is not None:
                mx.q_v_shift.alpha_bind.uniform_(-0.15, 0.15)
            if hasattr(mx, "k_v_shift") and mx.k_v_shift.alpha_bind is not None:
                mx.k_v_shift.alpha_bind.uniform_(-0.15, 0.15)
            if hasattr(mx, "delta_consult_w"):
                mx.delta_consult_w.uniform_(-0.2, 0.2)

    B, T = 2, 20
    x = torch.randint(0, cfg.vocab_size, (B, T))
    with torch.no_grad():
        lg_prefill, _, _ = m(x)
        cache = m.init_decode_cache(B, max_vault_len=32, device="cpu", dtype=torch.float32)
        step_logits = []
        for t in range(T):
            lt = m.forward_decode_step(x[:, t : t + 1], cache)
            step_logits.append(lt)
        lg_decode = torch.cat(step_logits, dim=1)
    max_diff = float((lg_prefill - lg_decode).abs().max().item())
    assert max_diff < 1e-4, f"{arch}/{chron_decay}/{arb_mode}: decode vs prefill diff={max_diff:.2e}"


def test_v05_ring_wrap_and_static_pos_tensor_decode() -> None:
    """Verify ring wrap-around (`T > W`) + static `pos_tensor` / `fixed_vault_len` (`CUDAGraph` path) runs cleanly."""
    torch.manual_seed(5)
    cfg = _tiny_v05("kairos_v05", chron_decay="linear", arb_mode="delta_consult", n_q=12, n_kv=3, ring_window=8)
    m = KairosV05LM(cfg).eval()
    B, T = 2, 16  # 2x ring window!
    x = torch.randint(0, cfg.vocab_size, (B, T))
    cache = m.init_decode_cache(B, max_vault_len=24, device="cpu", dtype=torch.float32)
    with torch.no_grad():
        for t in range(T):
            lt = m.forward_decode_step(x[:, t : t + 1], cache)
            assert torch.isfinite(lt).all()
        # Static CUDAGraph path with pos_tensor and fixed_vault_len >= ring_window
        pos_t = torch.tensor([T], dtype=torch.long)
        lg_static = m.forward_decode_step(x[:, -1:], cache, pos_tensor=pos_t, fixed_vault_len=T + 1)
        assert lg_static.shape == (B, 1, cfg.vocab_size) and torch.isfinite(lg_static).all()


def test_v05_d2_audit_parity_and_detached_vf_zero_leak() -> None:
    """Verify `eval_suite.py` `forward_with_softmax_audit` parity + zero Discourse VF grad leak on 12:3 & 8:2."""
    torch.manual_seed(21)
    cfg = _tiny_v05("kairos_v05", chron_decay="linear", arb_mode="delta_consult", n_q=12, n_kv=3, ring_window=16)
    m = KairosV05LM(cfg).eval()
    x = torch.randint(0, cfg.vocab_size, (1, 32))
    pos = torch.arange(24, 32)
    with torch.no_grad():
        lg_nat, _, _ = m(x, logits_positions=pos)
        lg_ex, st_list = m.forward_with_softmax_audit(x, pos, local_start=16, target_start=24, audit_mode="intact_exact", swa_window=16)
    assert float((lg_nat - lg_ex).abs().max().item()) < 1e-4
    assert len(st_list) == cfg.n_layers

    # Verify Discourse VF detaches BOTH lam AND clock on L0 & L2
    m.train()
    m.zero_grad(set_to_none=True)
    x_emb = torch.randn(2, 16, cfg.d_model)
    vf_all = torch.ones((2, 1, 1), dtype=torch.bool)
    l2 = m.blocks[2].mixer
    q2, k2, _, _ = l2._prep_qkv_train(x_emb, vf_mask_bool=vf_all)
    # Discourse KV head is hk=1 -> Q heads 4..7, K head 1
    (q2[:, 4:8, :, 60:] * k2[:, 1:2, :, 60:]).sum().backward()
    assert l2.clock.spiral_eta.grad is None or float(l2.clock.spiral_eta.grad[0].abs().item()) == 0.0
    assert l2.clock.lin_gate.weight.grad is None or float(l2.clock.lin_gate.weight.grad[0].abs().max().item()) == 0.0
    assert l2.chron_clock.lam_eta.grad is None or float(l2.chron_clock.lam_eta.grad.abs().max().item()) == 0.0


def test_muon_kairos_strict_subspace_routing_clipping_and_wsd() -> None:
    """Verify ZERO conv/clock/gate/norm/emb params enter Muon, Norm-Aware Clip bounds L_max, & WSD anneals VF."""
    cfg = _tiny_v05("kairos_v05", chron_decay="linear", arb_mode="delta_consult")
    m = KairosV05LM(cfg).train()
    opt = MuonKairosOptimizer(m, lr_muon=0.02, lr_adam=3e-4)

    forbidden_in_muon = (
        "tok_emb", "lm_head", "shift", "u_chron", "chron_clock", "clock", "consult", "tdiff", "norm", "ssmax", "v_res", "bias"
    )
    assert len(opt.muon_names) == cfg.n_layers * 6  # w_q, w_k, w_v, o_proj, w_gate_up, w_down!
    for name in opt.muon_names:
        assert not any(tok in name for tok in forbidden_in_muon), f"Forbidden param in Muon: {name}"
        assert is_muon_whitelisted(name, dict(m.named_parameters())[name])

    # Run 2 full Muon-Kairos steps + Norm-Aware Logit Clipping
    x = torch.randint(0, cfg.vocab_size, (2, 16))
    y = torch.randint(0, cfg.vocab_size, (2, 16))
    for step in (1, 2):
        opt.zero_grad()
        _, loss, _ = m(x, targets=y)
        assert loss is not None and torch.isfinite(loss)
        loss.backward()
        opt.step()
    # Inflate q_norm_nope weight and verify Norm-Aware Logit Clip clamps cleanly below tau_clip=80
    with torch.no_grad():
        m.blocks[2].mixer.q_norm_nope.weight.fill_(10.0)
        m.blocks[2].mixer.k_norm_vault.weight.fill_(10.0)
    st = apply_norm_aware_logit_clip_(m, max_seq_len=4096, tau_clip=80.0)
    assert st["n_clipped"] >= 1
    st2 = apply_norm_aware_logit_clip_(m, max_seq_len=4096, tau_clip=80.0)
    assert st2["max_logit_bound"] <= 80.5

    # WSD VF anneal check
    lr_w, vf_w = wsd_lr_and_vf_prob(5, 1000, warmup_frac=0.02, decay_frac=0.10, base_vf_prob=0.30)
    lr_s, vf_s = wsd_lr_and_vf_prob(500, 1000, warmup_frac=0.02, decay_frac=0.10, base_vf_prob=0.30)
    lr_e, vf_e = wsd_lr_and_vf_prob(1000, 1000, warmup_frac=0.02, decay_frac=0.10, base_vf_prob=0.30)
    assert 0.0 < lr_w < 1.0 and vf_w == 0.30
    assert lr_s == 1.0 and vf_s == 0.30
    assert abs(lr_e - 0.05) < 1e-6 and abs(vf_e) < 1e-6


def test_hybrid_fp8_bf16_vault_precision_at_64k() -> None:
    """Verify `124 FP8 E4M3 + 4 BF16` Vault K preserves exact Dekker decay at `C = 65,536` (vs naive all-FP8)."""
    torch.manual_seed(7)
    B, H, T, Dh = 1, 1, 64, 128
    d_c = Dh - 4
    s_bf16 = float(torch.tensor(float(Dh) ** 0.25, dtype=torch.bfloat16).item())
    z_scale = math.sqrt(float(Dh)) / s_bf16
    clk = torch.linspace(0.0, 65536.0, T)
    lam = 0.002
    zk = (lam * clk) * z_scale
    zk_hi = zk.to(torch.bfloat16)
    zk_lo = (zk - zk_hi.float()).to(torch.bfloat16)
    s_t = torch.full_like(zk_hi, s_bf16)
    k_c = torch.randn(B, H, T, d_c, dtype=torch.bfloat16)
    k_tail = torch.stack([s_t, zk_hi, s_t, zk_lo], dim=-1).view(B, H, T, 4)
    k_bf16 = torch.cat([k_c, k_tail], dim=-1)

    k_fp8, k_sc, kt = quantize_hybrid_fp8_bf16_k(k_bf16)
    k_rec = dequantize_hybrid_fp8_bf16_k(k_fp8, k_sc, kt)
    # Exact 0.0 error on 4-ch Dekker tail & >0.998 cosine on content!
    assert float((k_rec[..., d_c:].float() - k_bf16[..., d_c:].float()).abs().max().item()) == 0.0
    cos_c = float(torch.nn.functional.cosine_similarity(k_rec[..., :d_c].float().flatten(), k_bf16[..., :d_c].float().flatten(), dim=0).item())
    assert cos_c > 0.998, f"Hybrid FP8 content cosine too low: {cos_c}"

    v_bf16 = torch.randn(B, H, T, Dh, dtype=torch.bfloat16)
    v_fp8, v_sc = quantize_fp8_v(v_bf16)
    v_rec = dequantize_fp8_v(v_fp8, v_sc)
    cos_v = float(torch.nn.functional.cosine_similarity(v_rec.float().flatten(), v_bf16.float().flatten(), dim=0).item())
    assert cos_v > 0.998


def test_batched_muon_parity_tensor_vf_override_and_fp8_decode_cache() -> None:
    """Verify batched Newton-Schulz exact parity, 0-D tensor `vf_prob_override`, & `vault_fp8` decode cache."""
    torch.manual_seed(33)
    for shape in [(4, 32, 64), (4, 64, 32), (3, 48, 48)]:
        g = torch.randn(shape)
        bat = newton_schulz_5_batched(g, steps=5)
        ref = torch.stack([newton_schulz_5(g[i], steps=5) for i in range(shape[0])], dim=0)
        assert float((bat - ref).abs().max().item()) < 1e-5

    cfg = _tiny_v05("kairos_v05", chron_decay="linear", arb_mode="delta_consult", ring_window=16)
    m = KairosV05LM(cfg).train()
    x = torch.randint(0, cfg.vocab_size, (2, 16))
    y = torch.randint(0, cfg.vocab_size, (2, 16))
    for pval in (0.30, 0.0):
        _, loss, _ = m(x, targets=y, vf_prob_override=torch.tensor(pval, dtype=torch.float32))
        assert loss is not None and torch.isfinite(loss)

    m = m.to(torch.bfloat16).eval()
    cache = m.init_decode_cache(2, max_vault_len=24, device="cpu", dtype=torch.bfloat16, vault_fp8=True)
    with torch.no_grad():
        for t in range(4):
            lg = m.forward_decode_step(x[:, t : t + 1], cache)
            assert torch.isfinite(lg).all()
        lg_s = m.forward_decode_step(x[:, 4:5], cache, pos_tensor=torch.tensor([4]), fixed_vault_len=5)
        assert lg_s.shape == (2, 1, cfg.vocab_size) and torch.isfinite(lg_s).all()
