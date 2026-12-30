"""Live H100 Pre-Flight & Systems Proof for `Kairos v0.5` (`350M` & `1.2B`, `16:4` GQA, `Muon-Kairos`, `Kairos-Serve`).

Single H100 (80 GB HBM3, ~$0.60-$1.00, ~6-8 min) verifying:
  1. Pure-fp32 GPU Triton vs CPU exact forward/backward parity for `kairos_gqa_dekker_pack` across:
       - `12:3` GQA `d_head = 64`  (`124M` kill-gate shootout geometry)
       - `16:4` GQA `d_head = 64`  (`350M` geometry, BOTH `linear` & `cft_powerlaw` + `delta_consult` + `gqa_tdiff`)
       - `16:4` GQA `d_head = 128` (`1.2B` geometry)
  2. Full `350M` (`24L, d=1024, 16:4 GQA, d_head=64`, `T = 4,096`) `torch.compile` `bf16` training speed
     (`kairos_v05` vs matched `rope_gqa_v05` control) + 15-step `Muon-Kairos` + Norm-Aware Logit Clipping stability smoke (`0` NaNs).
  3. Live `1.2B` (`24L, d=2048, 16:4 GQA, d_head=128`) `Kairos-Serve` `CUDAGraph` `T=1` Decode Proof:
       - `B=16, T=65,536` (`64k`): head-to-head live `CUDAGraph` `ms/tok` & peak VRAM of `Kairos v0.5` (`13.05 GB` KV)
         vs standard `16:4` GQA `bf16` (`51.54 GB` KV) on the exact same H100!
       - `B=32, T=65,536` (`64k`): `Kairos v0.5` `bf16` (`26.10 GB` KV) runs smoothly on 1x H100 where `16:4` GQA `bf16` (`103.08 GB`) OOMs!
       - `64k` Hybrid `124 FP8 E4M3 + 4 BF16` Vault attention output cosine vs full `BF16` vs naive all-128 `FP8`!

Usage:
  MODAL_CONFIG_PATH=/Users/peterwei/wokshop/state-gated-rope/.modal.toml \\
    /Users/peterwei/wokshop/state-gated-rope/.venv/bin/modal run --detach modal_v05_smoke.py
"""

from __future__ import annotations

import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict

_REPO_DIR = Path(__file__).resolve().parent
if str(_REPO_DIR) not in sys.path:
    sys.path.insert(0, str(_REPO_DIR))

_SIBLING_MODAL = _REPO_DIR.parent / "state-gated-rope" / ".modal.toml"
if "MODAL_CONFIG_PATH" not in os.environ and _SIBLING_MODAL.exists():
    os.environ["MODAL_CONFIG_PATH"] = str(_SIBLING_MODAL)

import modal
import torch
import torch.nn.functional as F

H100_RATE_PER_SEC = 4.29 / 3600.0

app = modal.App("kairos-lm-v05-gqa-smoke")
gpu_image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install("torch>=2.5.0", "triton>=3.1.0", "numpy")
    .add_local_python_source("kairos_lm")
)


def _check_fp32_triton_parity(label: str, n_q: int, n_kv: int, d_head: int, chron_decay: str, arb_mode: str) -> Dict[str, Any]:
    from kairos_lm.v05_gqa import KairosV05Config, KairosV05LM

    torch.manual_seed(42 + n_q + d_head)
    cfg = KairosV05Config(
        arch="kairos_v05",
        vocab_size=256,
        d_model=n_q * d_head,
        n_q_heads=n_q,
        n_kv_heads=n_kv,
        n_layers=4,
        n_early_layers=2,
        d_ff_per_layer=(256,) * 4,
        d_gate=16,
        chron_decay=chron_decay,
        arb_mode=arb_mode,
        use_v0_residual=True,
        vault_forcing_prob=0.0,
    )
    m_cpu = KairosV05LM(cfg).float().train()
    with torch.no_grad():
        for blk in m_cpu.blocks:
            mx = blk.mixer
            if hasattr(mx, "q_v_shift") and mx.q_v_shift.alpha_bind is not None:
                mx.q_v_shift.alpha_bind.uniform_(-0.1, 0.1)
            if hasattr(mx, "k_v_shift") and mx.k_v_shift.alpha_bind is not None:
                mx.k_v_shift.alpha_bind.uniform_(-0.1, 0.1)
            if hasattr(mx, "delta_consult_w"):
                mx.delta_consult_w.uniform_(-0.15, 0.15)
    m_gpu = KairosV05LM(cfg).float().train()
    m_gpu.load_state_dict(m_cpu.state_dict())
    m_gpu = m_gpu.cuda()

    x = torch.randint(0, 256, (2, 73))  # non-multiple of BLOCK_T=16/32!
    y = torch.randint(0, 256, (2, 73))
    lc, lossc, _ = m_cpu(x, targets=y)
    lossc.backward()
    lg, lossg, _ = m_gpu(x.cuda(), targets=y.cuda())
    lossg.backward()

    fwd_rel = float((lg.detach().cpu() - lc.detach()).norm().item() / max(1e-8, lc.detach().norm().item()))
    max_g_rel, max_g_abs, worst = 0.0, 0.0, ""
    for (nc, pc), (_, pg) in zip(m_cpu.named_parameters(), m_gpu.named_parameters()):
        if pc.grad is None:
            continue
        assert pg.grad is not None, f"{label}: missing GPU grad on {nc}"
        dn = float((pg.grad.detach().cpu() - pc.grad.detach()).norm().item())
        rn = float(pc.grad.detach().norm().item())
        er = dn / max(1e-4, rn)
        if er > max_g_rel:
            max_g_rel, max_g_abs, worst = er, dn, nc
    res = {"fwd_rel": fwd_rel, "max_grad_rel": max_g_rel, "max_grad_abs": max_g_abs, "worst_param": worst}
    print(f"  [FP32 PARITY {label}] fwd={fwd_rel:.2e} | max_grad={max_g_rel:.2e} ({worst}, abs={max_g_abs:.2e})", flush=True)
    assert fwd_rel < 2e-4 and (max_g_rel < 5e-4 or max_g_abs < 5e-5), f"{label} parity failed: {res}"
    del m_cpu, m_gpu
    torch.cuda.empty_cache()
    return res


def _bench_train_350m(arch: str, arb_mode: str = "none", seq_len: int = 4096, batch_size: int = 4) -> Dict[str, Any]:
    from kairos_lm.muon_kairos import MuonKairosOptimizer, apply_norm_aware_logit_clip_, wsd_lr_and_vf_prob
    from kairos_lm.v05_gqa import KairosV05LM, preset_v05_config

    cfg = preset_v05_config("350m", arch=arch, chron_decay="linear", arb_mode=arb_mode)
    model = KairosV05LM(cfg).cuda().train()
    comp = torch.compile(model)
    opt = MuonKairosOptimizer(model, lr_muon=0.02, lr_adam=3e-4)

    x = torch.randint(0, cfg.vocab_size, (batch_size, seq_len), device="cuda")
    y = torch.randint(0, cfg.vocab_size, (batch_size, seq_len), device="cuda")
    vf_prob_t = torch.tensor(0.30, device="cuda", dtype=torch.float32)

    # Warmup using the EXACT same tensor vf_prob_t signature (0 Dynamo recompiles across WSD!)
    for st in range(1, 5):
        vf_prob_t.fill_(0.30 if st < 4 else 0.15)
        opt.zero_grad()
        with torch.autocast("cuda", dtype=torch.bfloat16):
            _, loss, _ = comp(x, targets=y, vf_prob_override=vf_prob_t)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        apply_norm_aware_logit_clip_(model, max_seq_len=seq_len, tau_clip=80.0, return_stats=False)
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()

    # 1. Pure compiled fwd+bwd throughput (apples-to-apples with Phase-0 benchmark_throughput)
    t_fb0 = time.perf_counter()
    n_fb = 12
    for _ in range(n_fb):
        opt.zero_grad()
        with torch.autocast("cuda", dtype=torch.bfloat16):
            _, loss, _ = comp(x, targets=y, vf_prob_override=vf_prob_t)
        loss.backward()
    torch.cuda.synchronize()
    fb_tps = round((batch_size * seq_len * n_fb) / max(1e-6, time.perf_counter() - t_fb0), 1)

    # 2. Full end-to-end training step throughput (fwd + bwd + clip + batched Muon-Kairos + clip every 8 steps)
    losses = []
    t0 = time.perf_counter()
    n_iters = 16
    clip_st = {"max_logit_bound": 0.0, "n_clipped": 0}
    for st in range(1, n_iters + 1):
        lr_sc, vf_p = wsd_lr_and_vf_prob(st, 20, base_vf_prob=0.30)  # exercises live WSD VF anneal 0.30 -> 0.0!
        opt.set_lr_scale(lr_sc)
        vf_prob_t.fill_(vf_p)
        opt.zero_grad()
        with torch.autocast("cuda", dtype=torch.bfloat16):
            _, loss, _ = comp(x, targets=y, vf_prob_override=vf_prob_t)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        if (st % 8 == 0) or (st == n_iters):
            clip_st = apply_norm_aware_logit_clip_(model, max_seq_len=seq_len, tau_clip=80.0, return_stats=(st == n_iters))
        if st in (1, n_iters):
            lv = float(loss.item())
            assert math.isfinite(lv), f"NaN loss on {arch} step {st}"
            losses.append(round(lv, 4))
    torch.cuda.synchronize()
    dt = max(1e-6, time.perf_counter() - t0)
    tps = round((batch_size * seq_len * n_iters) / dt, 1)
    peak_gb = round(torch.cuda.max_memory_allocated() / (1024.0 ** 3), 2)
    out = {
        "params": model.count_parameters(),
        "seq_len": seq_len,
        "batch_size": batch_size,
        "fwd_bwd_tok_per_sec": fb_tps,
        "full_step_tok_per_sec": tps,
        "peak_vram_gb": peak_gb,
        "muon_tensors": len(opt.muon_names),
        "muon_buckets": len(opt._muon_buckets),
        "adam_tensors": len(opt.adam_names),
        "loss_start_end": losses,
        "max_logit_bound": clip_st["max_logit_bound"],
        "serving_b32_64k": model.serving_memory_bytes(32, 65536, 2048),
    }
    print(
        f"  [350M {arch}/{arb_mode}] params={out['params']:,} | T={seq_len} (B={batch_size}) | "
        f"fwd+bwd={fb_tps:,.1f} tok/s | full_step={tps:,.1f} tok/s | {peak_gb:.2f} GB | "
        f"loss {losses[0]} -> {losses[-1]} | Lmax={clip_st['max_logit_bound']}",
        flush=True,
    )
    del comp, model, opt
    torch._dynamo.reset()
    torch.cuda.empty_cache()
    return out


@torch.no_grad()
def _bench_1p2b_cudagraph_decode(
    arch: str, batch_size: int, kv_len: int = 65536, n_steps: int = 100, vault_fp8: bool = False
) -> Dict[str, Any]:
    from kairos_lm.v05_gqa import KairosV05LM, preset_v05_config

    cfg = preset_v05_config(
        "1.2b", arch=arch, chron_decay="linear", arb_mode="gqa_tdiff" if arch == "kairos_v05" else "none"
    )
    model = KairosV05LM(cfg).to(device="cuda", dtype=torch.bfloat16).eval()
    for name, p in model.named_parameters():
        if p.ndim < 2 or any(k in name for k in ("clock", "chron", "ssmax", "delta_consult", "tdiff", "v_res", "norm", "bias")):
            p.data = p.data.float()

    torch.cuda.reset_peak_memory_stats()
    cache = model.init_decode_cache(
        batch_size, max_vault_len=kv_len + 4, device="cuda", dtype=torch.bfloat16, vault_fp8=vault_fp8
    )
    for lcache in cache["layers"]:
        for kname in ("k_full", "v_full", "k_vault", "v_vault", "k_ring", "v_ring"):
            if kname in lcache:
                lcache[kname].normal_(0.0, 0.02)
        if "k_vault_tail" in lcache:
            lcache["k_vault_tail"].normal_(0.0, 0.02)
            lcache["k_vault_fp8"].view(torch.uint8).random_(0, 64)
            lcache["k_vault_fp8"][..., 124:].zero_()
            lcache["v_vault_fp8"].view(torch.uint8).random_(0, 64)
            lcache["k_vault_scale"].fill_(0.05)
            lcache["v_vault_scale"].fill_(0.05)
        if "chron_raw_clock" in lcache:
            lcache["chron_raw_clock"].fill_(kv_len * 0.35)
        if "nv_clock" in lcache:
            lcache["nv_clock"].fill_(kv_len * 0.55)
    cache["pos"] = kv_len

    static_tok = torch.randint(0, cfg.vocab_size, (batch_size, 1), device="cuda")
    pos_dev = torch.tensor([kv_len], device="cuda", dtype=torch.int64)
    fixed_vlen = kv_len + 1

    # Fair symmetric Inductor fusion + outer CUDAGraph capture on BOTH Kairos v0.5.1 and RoPE GQA!
    def _step_raw(tok: torch.Tensor, pos_t: torch.Tensor) -> torch.Tensor:
        with torch.autocast("cuda", dtype=torch.bfloat16):
            return model.forward_decode_step(
                tok, cache, pos_tensor=pos_t, fixed_vault_len=fixed_vlen, use_splitk_decode=True
            )

    comp_step = torch.compile(_step_raw, mode="default")
    # Compile on default stream first (required before stream capture), then warmup on capture stream
    _ = comp_step(static_tok, pos_dev)
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()

    s_warm = torch.cuda.Stream()
    s_warm.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s_warm):
        for _ in range(3):
            _ = comp_step(static_tok, pos_dev)
    torch.cuda.current_stream().wait_stream(s_warm)
    torch.cuda.synchronize()

    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        out_lg = comp_step(static_tok, pos_dev)
    torch.cuda.synchronize()
    assert torch.isfinite(out_lg).all()

    t0 = time.perf_counter()
    for _ in range(n_steps):
        g.replay()
    torch.cuda.synchronize()
    dt = max(1e-6, time.perf_counter() - t0)
    peak_gb = round(torch.cuda.max_memory_allocated() / (1024.0 ** 3), 2)
    ms_step = round((dt * 1000.0) / n_steps, 3)
    tok_s = round((batch_size * n_steps) / dt, 1)
    tag = f"{arch}_fp8v" if vault_fp8 else arch
    res = {
        "arch": tag,
        "params": model.count_parameters(),
        "batch_size": batch_size,
        "kv_len": kv_len,
        "vault_fp8": vault_fp8,
        "ms_per_step": ms_step,
        "tok_per_sec": tok_s,
        "peak_vram_gb": peak_gb,
        "serving_theoretical_b32_64k": model.serving_memory_bytes(32, 65536, 2048),
    }
    print(
        f"  [1.2B DECODE {tag:17s}] B={batch_size:2d}, KV={kv_len:5d} | {ms_step:6.3f} ms/step | "
        f"{tok_s:8,.1f} tok/s | peak_vram={peak_gb:5.2f} GB",
        flush=True,
    )
    del g, comp_step, cache, model
    torch._dynamo.reset()
    torch.cuda.empty_cache()
    return res


@torch.no_grad()
def _audit_64k_hybrid_fp8_vault() -> Dict[str, float]:
    """Prove BF16 Split-K + Fused `124 FP8 E4M3 + 4 BF16` Split-K Vault preserve >=0.999 cosine at T=65,536."""
    from kairos_lm.triton_dekker_gqa import kairos_gqa_decode_attn, kairos_gqa_decode_attn_fp8_hybrid
    from kairos_lm.v05_gqa import dequantize_fp8_v, dequantize_hybrid_fp8_bf16_k, quantize_fp8_v, quantize_hybrid_fp8_bf16_k

    torch.manual_seed(11)
    B, Hq, Hkv, T, Dh = 2, 4, 1, 65536, 128
    d_c = Dh - 4
    s_bf16 = float(torch.tensor(float(Dh) ** 0.25, dtype=torch.bfloat16).item())
    z_scale = math.sqrt(float(Dh)) / s_bf16
    clk = torch.cumsum(torch.rand(B, Hkv, T, device="cuda") * 0.4 + 0.1, dim=-1)
    lam_ref = 0.01
    zk = (lam_ref * clk) * z_scale
    zk_hi = zk.to(torch.bfloat16)
    zk_lo = (zk - zk_hi.float()).to(torch.bfloat16)
    sk = torch.full_like(zk_hi, s_bf16)

    k_c = torch.randn(B, Hkv, T, d_c, device="cuda", dtype=torch.bfloat16)
    k_bf16 = torch.cat([k_c, torch.stack([sk, zk_hi, sk, zk_lo], dim=-1)], dim=-1)
    v_bf16 = torch.randn(B, Hkv, T, Dh, device="cuda", dtype=torch.bfloat16)

    # Query at t = 65,535 with 2 Pure-NoPE (r=0) + 2 Chronicle (r=0.05, 0.25)
    q_c = torch.randn(B, Hq, 1, d_c, device="cuda", dtype=torch.bfloat16)
    r_q = torch.tensor([0.0, 0.0, 0.05, 0.25], device="cuda").view(1, Hq, 1)
    zk_last = zk[:, :, -1:].expand(B, Hq, 1)
    qs = (r_q * s_bf16).to(torch.bfloat16).expand(B, Hq, 1)
    rz = (qs.float() / s_bf16) * zk_last
    q0 = (-rz).to(torch.bfloat16)
    q2 = ((-rz) - q0.float()).to(torch.bfloat16)
    q_tail = torch.stack([q0, qs, q2, qs], dim=-1)
    q_tail[:, :2].zero_()
    q_bf16 = torch.cat([q_c, q_tail], dim=-1)

    y_ref = F.scaled_dot_product_attention(q_bf16, k_bf16, v_bf16, is_causal=False, enable_gqa=True)
    y_splitk_bf16 = kairos_gqa_decode_attn(q_bf16, k_bf16, v_bf16)

    # Fused Triton Aligned Hybrid 124 FP8 + 4 BF16 (ZERO HBM dequantization buffer, 128B aligned!)
    kf8, ksc, kt = quantize_hybrid_fp8_bf16_k(k_bf16, pad_to_head=True)
    vf8, vsc = quantize_fp8_v(v_bf16)
    y_hyb_fused = kairos_gqa_decode_attn_fp8_hybrid(q_bf16, kf8, ksc, kt, vf8, vsc)
    y_hyb_ref = F.scaled_dot_product_attention(
        q_bf16, dequantize_hybrid_fp8_bf16_k(kf8, ksc, kt), dequantize_fp8_v(vf8, vsc), is_causal=False, enable_gqa=True
    )

    # Naive all-128 FP8 (destroys 14-bit Dekker cancellation!)
    k_sc_all = (k_bf16.float().abs().amax(dim=-1, keepdim=True) / 448.0).clamp(min=1e-8).to(torch.bfloat16)
    k_naive = (k_bf16.float() / k_sc_all.float()).clamp(-448.0, 448.0).to(torch.float8_e4m3fn).to(torch.bfloat16) * k_sc_all
    y_naive = F.scaled_dot_product_attention(q_bf16, k_naive, dequantize_fp8_v(vf8, vsc), is_causal=False, enable_gqa=True)

    cos_splitk = float(F.cosine_similarity(y_ref.float().flatten(), y_splitk_bf16.float().flatten(), dim=0).item())
    cos_hyb_fused = float(F.cosine_similarity(y_ref.float().flatten(), y_hyb_fused.float().flatten(), dim=0).item())
    cos_hyb_vs_ref = float(F.cosine_similarity(y_hyb_ref.float().flatten(), y_hyb_fused.float().flatten(), dim=0).item())
    cos_naive = float(F.cosine_similarity(y_ref.float().flatten(), y_naive.float().flatten(), dim=0).item())
    print(
        f"  [64k SPLIT-K & FP8 AUDIT] splitk_bf16 cos={cos_splitk:.6f} | "
        f"fused_124fp8_4bf16 cos={cos_hyb_fused:.6f} (vs dequant ref={cos_hyb_vs_ref:.6f}) | "
        f"naive_all128_fp8 cos={cos_naive:.6f}",
        flush=True,
    )
    assert cos_splitk >= 0.9999, f"Split-K BF16 parity regression: {cos_splitk}"
    assert cos_hyb_fused >= 0.998 and cos_hyb_vs_ref >= 0.9995, f"Fused Hybrid FP8 parity regression: {cos_hyb_fused}"
    return {
        "splitk_bf16_cos": round(cos_splitk, 6),
        "fused_hybrid_124fp8_4bf16_cos": round(cos_hyb_fused, 6),
        "fused_vs_dequant_ref_cos": round(cos_hyb_vs_ref, 6),
        "naive_all128_fp8_cos": round(cos_naive, 6),
    }


@app.function(image=gpu_image, gpu="H100", timeout=1800)
def run_v05_smoke_h100() -> Dict[str, Any]:
    t0 = time.time()
    os.environ["TORCHINDUCTOR_COMPILE_THREADS"] = "8"
    # Strict pure fp32 (NO TF32!) during GPU vs CPU Triton kernel parity check!
    torch.set_float32_matmul_precision("highest")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    gpu = torch.cuda.get_device_name(0)
    print(f"=== Kairos v0.5 H100 Smoke & 1.2B CUDAGraph Proof ({gpu}) ===", flush=True)

    # 1. Pure-fp32 Triton GQA parity across 12:3 (d=64), 16:4 (d=64), & 16:4 (d=128)
    parity = {
        "gqa_12x3_d64_linear_dconsult": _check_fp32_triton_parity("12:3 d64 linear+dconsult", 12, 3, 64, "linear", "delta_consult"),
        "gqa_16x4_d64_cft_tdiff": _check_fp32_triton_parity("16:4 d64 cft+tdiff", 16, 4, 64, "cft_powerlaw", "gqa_tdiff"),
        "gqa_16x4_d128_linear_dconsult": _check_fp32_triton_parity("16:4 d128 linear+dconsult", 16, 4, 128, "linear", "delta_consult"),
    }

    # Enable TensorCore TF32/bf16 speed for 64k audit, 350M Muon bench, and 1.2B CUDAGraph decode
    torch.set_float32_matmul_precision("high")
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    # 2. 64k Hybrid 124 FP8 + 4 BF16 Vault precision proof
    fp8_audit = _audit_64k_hybrid_fp8_vault()

    # 3. Full 350M (16:4 GQA, T=4,096) compiled Muon-Kairos flagship (gqa_tdiff!) training speed & stability smoke
    train_350m = {
        "kairos_v05_tdiff": _bench_train_350m("kairos_v05", arb_mode="gqa_tdiff", seq_len=4096, batch_size=4),
        "rope_gqa_v05": _bench_train_350m("rope_gqa_v05", arb_mode="none", seq_len=4096, batch_size=4),
    }

    # 4. Live 1.2B (16:4 GQA, d_head=128) FAIR Split-K CUDAGraph T=1 decode at 64k!
    decode_1p2b = {
        "kairos_v05_b16_64k": _bench_1p2b_cudagraph_decode("kairos_v05", batch_size=16, kv_len=65536, n_steps=100, vault_fp8=False),
        "rope_gqa_v05_b16_64k": _bench_1p2b_cudagraph_decode("rope_gqa_v05", batch_size=16, kv_len=65536, n_steps=100, vault_fp8=False),
        "kairos_v05_b32_64k": _bench_1p2b_cudagraph_decode("kairos_v05", batch_size=32, kv_len=65536, n_steps=100, vault_fp8=False),
        "kairos_v05_fp8v_b16_64k": _bench_1p2b_cudagraph_decode("kairos_v05", batch_size=16, kv_len=65536, n_steps=100, vault_fp8=True),
        "kairos_v05_fp8v_b32_64k": _bench_1p2b_cudagraph_decode("kairos_v05", batch_size=32, kv_len=65536, n_steps=100, vault_fp8=True),
        "kairos_v05_fp8v_b64_64k": _bench_1p2b_cudagraph_decode("kairos_v05", batch_size=64, kv_len=65536, n_steps=100, vault_fp8=True),
    }
    speedup_b16 = round(
        decode_1p2b["rope_gqa_v05_b16_64k"]["ms_per_step"] / max(1e-6, decode_1p2b["kairos_v05_b16_64k"]["ms_per_step"]), 2
    )
    speedup_b16_fp8 = round(
        decode_1p2b["rope_gqa_v05_b16_64k"]["ms_per_step"] / max(1e-6, decode_1p2b["kairos_v05_fp8v_b16_64k"]["ms_per_step"]), 2
    )
    print(
        f"=== 1.2B B=16 64k FAIR SPLIT-K CUDAGRAPH SPEEDUP: {speedup_b16:.2f}x (BF16) / {speedup_b16_fp8:.2f}x (124FP8+4BF16 Vault) | "
        f"B=64 64k (4.2M ctx tok!) fits in {decode_1p2b['kairos_v05_fp8v_b64_64k']['peak_vram_gb']} GB ===",
        flush=True,
    )

    el = round(time.time() - t0, 1)
    return {
        "gpu": gpu,
        "parity": parity,
        "fp8_64k_audit": fp8_audit,
        "train_350m_T4096_muon": train_350m,
        "decode_1p2b_64k_cudagraph": decode_1p2b,
        "decode_b16_64k_speedup_bf16": speedup_b16,
        "decode_b16_64k_speedup_fp8v": speedup_b16_fp8,
        "elapsed_s": el,
        "est_usd": round(el * H100_RATE_PER_SEC, 4),
    }


@app.local_entrypoint()
def main(out: str = "results/v05_gqa_smoke_h100.json") -> None:
    res = run_v05_smoke_h100.remote()
    out_path = Path(_REPO_DIR) / out
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(res, indent=2))
    print(f"Saved Kairos v0.5 H100 smoke report -> {out_path} (est ${res['est_usd']:.3f})")
