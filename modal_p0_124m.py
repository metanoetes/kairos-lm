"""Phase 0 Modal H100 Runner for `kairos-lm` (`PREREG_P0.md`).

Strictly isolated from sibling paper repos:
- Mounts `state-gated-rope-fineweb-cache` (`/cache`, READ-ONLY) for 100% apples-to-apples shards.
- Persists checkpoints & JSONs strictly to `kairos-lm-vol` (`/vol/kairos_p0_124m/`).

Usage:
  # 1. Fast H100 pre-flight parity + 4-arm 124M throughput check (~$0.10, ~60s):
  MODAL_CONFIG_PATH=/Users/peterwei/wokshop/state-gated-rope/.modal.toml \\
    /Users/peterwei/wokshop/state-gated-rope/.venv/bin/modal run modal_p0_124m.py --mode smoke

  # 2. Full 4-arm Seed-0 500M-token H100 pre-flight (~$10-$11 total, parallel H100s):
  MODAL_CONFIG_PATH=/Users/peterwei/wokshop/state-gated-rope/.modal.toml \\
    /Users/peterwei/wokshop/state-gated-rope/.venv/bin/modal run modal_p0_124m.py --mode train
"""

from __future__ import annotations

import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

_REPO_DIR = Path(__file__).resolve().parent
if str(_REPO_DIR) not in sys.path:
    sys.path.insert(0, str(_REPO_DIR))

_SIBLING_MODAL = _REPO_DIR.parent / "state-gated-rope" / ".modal.toml"
if "MODAL_CONFIG_PATH" not in os.environ and _SIBLING_MODAL.exists():
    os.environ["MODAL_CONFIG_PATH"] = str(_SIBLING_MODAL)

import modal
import numpy as np
import torch

H100_RATE_PER_SEC = 4.29 / 3600.0
DATA_VOL_NAME = "state-gated-rope-fineweb-cache"  # strictly READ-ONLY!
OUT_VOL_NAME = "kairos-lm-vol"

app = modal.App("kairos-lm-p0-124m")
data_vol = modal.Volume.from_name(DATA_VOL_NAME, create_if_missing=False)
out_vol = modal.Volume.from_name(OUT_VOL_NAME, create_if_missing=True)

gpu_image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install(
        "torch>=2.5.0",
        "triton>=3.1.0",
        "numpy",
        "einops",
        "flash-linear-attention",
        "tiktoken",
        "datasets",
    )
    .add_local_python_source("kairos_lm")
)


def benchmark_throughput(model: Any, seq_len: int, batch_size: int, device: str = "cuda", n_warmup: int = 3, n_iters: int = 8) -> float:
    model.train()
    x = torch.randint(0, 50304, (batch_size, seq_len), device=device)
    y = torch.randint(0, 50304, (batch_size, seq_len), device=device)
    for _ in range(n_warmup):
        model.zero_grad(set_to_none=True)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            _, loss, _ = model(x, targets=y)
        loss.backward()
    torch.cuda.synchronize()
    t0 = time.time()
    for _ in range(n_iters):
        model.zero_grad(set_to_none=True)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            _, loss, _ = model(x, targets=y)
        loss.backward()
    torch.cuda.synchronize()
    dt = time.time() - t0
    model.zero_grad(set_to_none=True)
    return round((n_iters * batch_size * seq_len) / dt, 1)


@app.function(
    image=gpu_image,
    gpu="H100",
    volumes={"/cache": data_vol, "/vol": out_vol},
    timeout=900,
)
def run_p0_smoke_h100() -> Dict[str, Any]:
    """H100 pre-flight: fp32 Triton/SO(3) parity vs CPU + 4-arm 124M compiled bf16 throughput at 1k/4k/16k."""
    from kairos_lm.model import VALID_ARMS, KairosConfig, KairosLM, default_config

    t0 = time.time()
    data_vol.reload()
    cache_dir = Path("/cache/fineweb_edu_gpt2")
    shards = sorted(p.name for p in cache_dir.iterdir())
    print(f"Verified read-only cache shards: {shards}", flush=True)

    # 1. Pure-fp32 GPU Triton half-angle SO(3) vs CPU exact ref parity on 4L Arm 4
    torch.set_float32_matmul_precision("highest")
    torch.manual_seed(2026)
    scfg = KairosConfig(
        arm="kairos_hybrid3to1_so3", vocab_size=256, d_model=128, n_heads=8, n_layers=4, d_ff_per_layer=(256,) * 4, d_gate=16
    )
    m_cpu = KairosLM(scfg).float()
    m_gpu = KairosLM(scfg).float()
    m_gpu.load_state_dict(m_cpu.state_dict())
    m_gpu = m_gpu.cuda()
    xc = torch.randint(0, 256, (2, 64))
    yc = torch.randint(0, 256, (2, 64))
    lc, lossc, _ = m_cpu(xc, targets=yc, use_fla=False)
    lossc.backward()
    lg, lossg, _ = m_gpu(xc.cuda(), targets=yc.cuda(), use_fla=False)
    lossg.backward()
    fwd_err = float((lg.detach().cpu() - lc.detach()).norm().item() / max(1e-8, lc.detach().norm().item()))
    ax_err = float(
        (m_gpu.blocks[0].mixer.axis_proj.weight.grad.cpu() - m_cpu.blocks[0].mixer.axis_proj.weight.grad).norm().item()
        / max(1e-8, m_cpu.blocks[0].mixer.axis_proj.weight.grad.norm().item())
    )
    print(f"Pure-fp32 GPU Triton vs CPU parity (Arm 4, T=64): fwd_rel={fwd_err:.2e}, axis_bwd_rel={ax_err:.2e}", flush=True)
    assert fwd_err < 1e-4 and ax_err < 1e-4
    del m_cpu, m_gpu
    torch.cuda.empty_cache()

    # 2. Full 4-arm 124M compiled bf16 throughput + VRAM across T=1k, 4k, 16k
    torch.set_float32_matmul_precision("high")
    bench: Dict[str, Any] = {}
    for arm in VALID_ARMS:
        cfg = default_config(arm)
        m = KairosLM(cfg).cuda()
        cm = torch.compile(m)
        row: Dict[str, Any] = {
            "params": m.count_parameters(),
            "d_ff_per_layer": list(cfg.d_ff_per_layer),
            "serving_state_b32_64k": m.kv_and_state_bytes(batch_size=32, seq_len=65536, kv_dtype_bytes=2),
        }
        for T_b, bs_b in [(1024, 32), (4096, 8), (16384, 2)]:
            torch.cuda.reset_peak_memory_stats()
            tps = benchmark_throughput(cm, seq_len=T_b, batch_size=bs_b, device="cuda")
            vram = round(torch.cuda.max_memory_allocated() / (1024 ** 3), 2)
            row[f"T{T_b}_tok_s"] = tps
            row[f"T{T_b}_vram_gb"] = vram
            print(f"  124M {arm:28s} | T={T_b:5d} (B={bs_b:2d}) | {tps:10,.1f} tok/s | {vram:5.2f} GB", flush=True)
        bench[arm] = row
        del cm, m
        torch.cuda.empty_cache()

    el = round(time.time() - t0, 1)
    return {
        "gpu": torch.cuda.get_device_name(0),
        "fp32_parity": {"fwd_rel": fwd_err, "axis_bwd_rel": ax_err},
        "bench_124m": bench,
        "elapsed_s": el,
        "est_usd": round(el * H100_RATE_PER_SEC, 4),
    }


@app.function(
    image=gpu_image,
    gpu="H100",
    volumes={"/cache": data_vol, "/vol": out_vol},
    timeout=1800,
)
def run_v04_smoke_and_reaudit(bench_only: bool = False) -> Dict[str, Any]:
    """H100 `$0.40` pre-flight: compiled speed on v0.3.1/v0.4 arms + saved v0.3 true-SWA & YaRN(apply_mscale=False) re-audit."""
    import tiktoken
    from kairos_lm.eval_suite import (
        build_clean_counterfactual_suite,
        build_prefix_utilization_masks,
        eval_single_doc_16k,
        evaluate_bpe_fewshot_unadapted_kv,
        evaluate_d1a_calibrated,
        evaluate_d2_shadow_vault_and_mask2k,
    )
    from kairos_lm.model import KairosLM, default_config, is_no_decay_or_fp32_param

    torch.set_float32_matmul_precision("high")
    t0 = time.time()
    data_vol.reload()
    out_vol.reload()

    # 1. Compiled bf16 throughput benchmark across RoPE+SSMax + all 4 v0.3.1 / v0.4 arms
    bench_arms = ("softmax_rope_gated_ssmax", "kairos_v031", "kairos_v031_b1", "kairos_v04_full", "kairos_v031_noconv_vres")
    bench: Dict[str, Any] = {}
    for arm in bench_arms:
        cfg = default_config(arm)
        m = KairosLM(cfg).cuda()
        cm = torch.compile(m)
        row: Dict[str, Any] = {
            "params": m.count_parameters(),
            "d_ff_per_layer": list(cfg.d_ff_per_layer),
            "serving_state_b32_64k": m.kv_and_state_bytes(batch_size=32, seq_len=65536, kv_dtype_bytes=2),
        }
        for T_b, bs_b in [(1024, 32), (4096, 8), (16384, 2)]:
            torch.cuda.reset_peak_memory_stats()
            tps = benchmark_throughput(cm, seq_len=T_b, batch_size=bs_b, device="cuda")
            vram = round(torch.cuda.max_memory_allocated() / (1024 ** 3), 2)
            row[f"T{T_b}_tok_s"] = tps
            row[f"T{T_b}_vram_gb"] = vram
            print(f"  124M {arm:26s} | T={T_b:5d} (B={bs_b:2d}) | {tps:10,.1f} tok/s | {vram:5.2f} GB", flush=True)
        bench[arm] = row
        del cm, m
        torch.cuda.empty_cache()

    if bench_only:
        el = round(time.time() - t0, 1)
        return {
            "gpu": torch.cuda.get_device_name(0),
            "bench_124m": bench,
            "elapsed_s": el,
            "est_usd": round(el * H100_RATE_PER_SEC, 4),
        }

    # 2. Re-audit saved v0.3 checkpoints: (a) true_swa_nonvault on kairos_v03_softmax, (b) Peng YaRN(apply_mscale=False) on RoPE+SSMax
    cache_dir = Path("/cache/fineweb_edu_gpt2")
    val_mm = np.memmap(cache_dir / "val_5M.bin", dtype=np.uint16, mode="r")
    docs16k = np.load(cache_dir / "val_single_doc_16k_n64.npy")
    cues = json.loads((cache_dir / "cues_meta.json").read_text())
    enc = tiktoken.get_encoding("gpt2")
    mask_bundle = build_prefix_utilization_masks(docs16k, target_len=1024, local_len=1024)
    cf_suite = build_clean_counterfactual_suite(docs16k, enc, horizons=(1024, 2048, 4096, 8192, 16384), n_pairs=128)
    ckpt_dir = Path("/vol/kairos_p0_124m/checkpoints")

    def _load_ckpt(arm_name: str, ckpt_steps: int) -> Any:
        p = ckpt_dir / f"{arm_name}_py15_{ckpt_steps}steps_s0.pt"
        obj = torch.load(p, map_location="cpu", weights_only=False)
        m = KairosLM(default_config(arm_name))
        m.load_state_dict(obj["state_dict"], strict=True)
        m = m.to(device="cuda", dtype=torch.bfloat16).eval()
        for n, param in m.named_parameters():
            if is_no_decay_or_fp32_param(n, param):
                param.data = param.data.float()
        return m

    reaudit: Dict[str, Any] = {}
    # (a) True token-wise SWA(W=2048) on saved kairos_v03_softmax@7630
    if (ckpt_dir / "kairos_v03_softmax_py15_7630steps_s0.pt").exists():
        m_v03 = _load_ckpt("kairos_v03_softmax", 7630)
        d2_v03 = evaluate_d2_shadow_vault_and_mask2k(m_v03, docs16k, mask_bundle, device="cuda")
        all_d = d2_v03["d2b_losses"]["all_target"]["paired_deltas"]
        print(
            f"  [REAUDIT kairos_v03_softmax@7630] tr2k-16k={all_d['truncate_2k_minus_intact']['mean']:+.5f} | "
            f"blockRing2k={all_d['mask_nonvault_only_minus_intact']['mean']:+.5f} | "
            f"TRUE_SWA_2048={all_d['true_swa_nonvault_minus_intact']['mean']:+.5f} (t={all_d['true_swa_nonvault_minus_intact']['t']})",
            flush=True,
        )
        reaudit["kairos_v03_softmax_7630_true_swa"] = d2_v03
        del m_v03
        torch.cuda.empty_cache()

    # (b) Peng Eq.18 YaRN(apply_mscale=False) on saved softmax_rope_gated_ssmax@7630 & @8200
    for stp in (7630, 8200):
        if (ckpt_dir / f"softmax_rope_gated_ssmax_py15_{stp}steps_s0.pt").exists():
            m_rp = _load_ckpt("softmax_rope_gated_ssmax", stp)
            m_rp.set_vault_mscale(True, orig_max_len=1024, yarn_apply_mscale=False)
            doc16k_yn = eval_single_doc_16k(m_rp, docs16k, device="cuda")
            d2_yn = evaluate_d2_shadow_vault_and_mask2k(m_rp, docs16k, mask_bundle, device="cuda")
            d1a_yn = evaluate_d1a_calibrated(m_rp, docs16k, cf_suite, device="cuda")
            kv_yn = evaluate_bpe_fewshot_unadapted_kv(m_rp, val_mm, cues, (4096, 8192, 16384), 16, 128, 3, "cuda")
            tr2k_m = d2_yn["d2b_losses"]["all_target"]["paired_deltas"]["truncate_2k_minus_intact"]["mean"]
            print(
                f"  [REAUDIT RoPE+SSMax@{stp} YaRN(mscale=False)] 16kQ4={doc16k_yn['quarter_means_nats'][3]:.4f} "
                f"(Q1..4={doc16k_yn['quarter_means_nats']}) | tr2k-16k={tr2k_m:+.4f} | "
                f"D1a16k(rawB={d1a_yn['T16384']['raw_both_way_acc']:.3f}, calN={d1a_yn['T16384']['cal_neutral']['both_way_acc']:.3f}, dCF={d1a_yn['T16384']['delta_cf_doc_clustered']['mean']:+.2f}) | "
                f"KV16k={kv_yn['T16384_overwritten_acc']:.3f} (stale={kv_yn['T16384_overwritten_stale_err']:.3f}, unt={kv_yn['T16384_untouched_acc']:.3f})",
                flush=True,
            )
            reaudit[f"rope_ssmax_{stp}_yarn_nomscale"] = {
                "doc16k": doc16k_yn,
                "d2": d2_yn,
                "d1a": d1a_yn,
                "kv": kv_yn,
            }
            del m_rp
            torch.cuda.empty_cache()

    el = round(time.time() - t0, 1)
    return {
        "gpu": torch.cuda.get_device_name(0),
        "bench_124m": bench,
        "reaudit": reaudit,
        "elapsed_s": el,
        "est_usd": round(el * H100_RATE_PER_SEC, 4),
    }


@app.function(
    image=gpu_image,
    gpu="H100",
    volumes={"/cache": data_vol, "/vol": out_vol},
    timeout=7200,
)
def train_and_audit_p0_arm(
    arm: str,
    seed: int = 0,
    steps: int = 7630,
    python_mix_frac: float = 0.15,
    force_retrain: bool = False,
) -> Dict[str, Any]:
    """Train 500M-token 124M arm (85% FineWeb-Edu + 15% Python) + full D1a/D2a/D2b/KV/code audit."""
    import tiktoken
    from datasets import load_dataset
    from kairos_lm.eval_suite import (
        build_bpe_indentation_tables,
        build_clean_counterfactual_suite,
        build_prefix_utilization_masks,
        eval_full_disjoint_shard,
        eval_lambada_openai,
        eval_per_position_lm_loss,
        eval_single_doc_16k,
        eval_structured_code_stratified,
        evaluate_bpe_fewshot_unadapted_kv,
        evaluate_d1a_calibrated,
        evaluate_d2_shadow_vault_and_mask2k,
        evaluate_lm_loss_131m,
    )
    from kairos_lm.model import KairosLM, default_config, is_no_decay_or_fp32_param

    torch.set_float32_matmul_precision("high")
    t_total0 = time.time()
    data_vol.reload()
    out_vol.reload()

    cache_dir = Path("/cache/fineweb_edu_gpt2")
    train_mm = np.memmap(cache_dir / "train_505M.bin", dtype=np.uint16, mode="r")
    val_mm = np.memmap(cache_dir / "val_5M.bin", dtype=np.uint16, mode="r")
    code_mm = np.memmap(cache_dir / "val_python_structured_2M.bin", dtype=np.uint16, mode="r")
    py_train_mm = np.memmap(cache_dir / "train_python_85M_preflight.bin", dtype=np.uint16, mode="r") if python_mix_frac > 0 else None
    docs16k = np.load(cache_dir / "val_single_doc_16k_n64.npy")
    cues = json.loads((cache_dir / "cues_meta.json").read_text())

    mix_tag = f"_py{int(round(python_mix_frac * 100))}" if python_mix_frac > 0 else ""
    ckpt_dir = Path("/vol/kairos_p0_124m/checkpoints")
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = ckpt_dir / f"{arm}{mix_tag}_{steps}steps_s{seed}.pt"

    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)

    cfg = default_config(arm)

    if ckpt_path.exists() and not force_retrain:
        obj = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        train_wall_sec = float(obj["train_wall_sec"])
        val_131m = obj["val_131m"]
        tps_1k = obj["throughput"]["tok_per_sec_T1024"]
        tps_4k = obj["throughput"]["tok_per_sec_T4096"]
        tps_16k = obj["throughput"]["tok_per_sec_T16384"]
        nan_steps = int(obj.get("nan_steps", 0))
        print(f"[{arm}{mix_tag} s{seed}] Loaded cached ckpt (FW 1.31M={val_131m['val_loss_nats']:.4f})", flush=True)
    else:
        raw_model = KairosLM(cfg).cuda()
        comp_model = torch.compile(raw_model)
        opt = torch.optim.AdamW(raw_model.build_param_groups(weight_decay=0.1), lr=6e-4, betas=(0.9, 0.95), fused=True)

        seq_len, micro_bs, grad_accum = 1024, 32, 2
        lr_max, lr_min = 6e-4, 6e-5
        warmup = min(200, max(1, steps // 10))
        rng = np.random.default_rng(1000 + 31 * seed)
        py_rng = np.random.default_rng(2000 + 31 * seed) if py_train_mm is not None else None
        tokens_per_step = micro_bs * grad_accum * seq_len
        max_start = max(1, len(train_mm) - seq_len - 2)
        max_py_start = max(1, len(py_train_mm) - seq_len - 2) if py_train_mm is not None else 0

        t_train0 = time.time()
        running_loss = 0.0
        nan_steps = 0
        comp_model.train()

        for step in range(1, steps + 1):
            if step <= warmup:
                lr = lr_max * (step / warmup)
            else:
                prog = (step - warmup) / max(1, steps - warmup)
                lr = lr_min + 0.5 * (lr_max - lr_min) * (1.0 + math.cos(math.pi * prog))
            for pg in opt.param_groups:
                pg["lr"] = lr

            opt.zero_grad(set_to_none=True)
            step_loss = 0.0
            for _ in range(grad_accum):
                if py_train_mm is None or py_rng is None:
                    starts = rng.integers(0, max_start, size=micro_bs)
                    x_np = np.stack([train_mm[s : s + seq_len] for s in starts]).astype(np.int64)
                    y_np = np.stack([train_mm[s + 1 : s + 1 + seq_len] for s in starts]).astype(np.int64)
                else:
                    is_py = py_rng.random(micro_bs) < python_mix_frac
                    n_py = int(is_py.sum())
                    n_fw = micro_bs - n_py
                    px, py_ = [], []
                    if n_fw > 0:
                        fs = rng.integers(0, max_start, size=n_fw)
                        px.append(np.stack([train_mm[s : s + seq_len] for s in fs]))
                        py_.append(np.stack([train_mm[s + 1 : s + 1 + seq_len] for s in fs]))
                    if n_py > 0:
                        ps = py_rng.integers(0, max_py_start, size=n_py)
                        px.append(np.stack([py_train_mm[s : s + seq_len] for s in ps]))
                        py_.append(np.stack([py_train_mm[s + 1 : s + 1 + seq_len] for s in ps]))
                    x_np = np.concatenate(px, axis=0).astype(np.int64)
                    y_np = np.concatenate(py_, axis=0).astype(np.int64)
                x = torch.from_numpy(x_np).to("cuda", non_blocking=True)
                y = torch.from_numpy(y_np).to("cuda", non_blocking=True)
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    _, loss, _ = comp_model(x, targets=y)
                (loss / grad_accum).backward()
                lv = float(loss.item())
                if not math.isfinite(lv):
                    nan_steps += 1
                step_loss += lv / grad_accum

            torch.nn.utils.clip_grad_norm_(raw_model.parameters(), 1.0)
            opt.step()
            running_loss += step_loss

            if step % 500 == 0 or step == steps:
                denom = 500 if (step % 500 == 0) else (step % 500)
                avg_l = running_loss / max(1, denom)
                running_loss = 0.0
                el = time.time() - t_train0
                tps = (step * tokens_per_step) / max(1e-3, el)
                print(f"[{arm}{mix_tag} s{seed}] step {step:4d}/{steps} | loss={avg_l:.4f} | lr={lr:.2e} | {tps:,.0f} tok/s ({el:.0f}s)", flush=True)

        train_wall_sec = round(time.time() - t_train0, 2)
        val_131m = evaluate_lm_loss_131m(raw_model, val_mm, seq_len=1024, batch_size=32, n_batches=40, device="cuda")
        tps_1k = benchmark_throughput(comp_model, seq_len=1024, batch_size=32, device="cuda")
        tps_4k = benchmark_throughput(comp_model, seq_len=4096, batch_size=8, device="cuda")
        tps_16k = benchmark_throughput(comp_model, seq_len=16384, batch_size=2, device="cuda")

        sd_save = {}
        param_map = dict(raw_model.named_parameters())
        for k, v in raw_model.state_dict().items():
            p = param_map.get(k)
            keep_fp32 = (p is not None and is_no_decay_or_fp32_param(k, p)) or (v.ndim < 2)
            if v.is_floating_point() and not keep_fp32:
                sd_save[k] = v.detach().to(torch.bfloat16).cpu()
            else:
                sd_save[k] = v.detach().to(torch.float32).cpu()
        torch.save(
            {
                "arm": arm,
                "seed": seed,
                "steps": steps,
                "python_mix_frac": python_mix_frac,
                "params": raw_model.count_parameters(),
                "d_ff_per_layer": list(cfg.d_ff_per_layer),
                "nan_steps": nan_steps,
                "val_131m": val_131m,
                "train_wall_sec": train_wall_sec,
                "throughput": {"tok_per_sec_T1024": tps_1k, "tok_per_sec_T4096": tps_4k, "tok_per_sec_T16384": tps_16k},
                "state_dict": sd_save,
            },
            ckpt_path,
        )
        out_vol.commit()
        del comp_model, raw_model, opt
        torch.cuda.empty_cache()

    # Reload saved checkpoint for 100% unified post-training audit
    obj = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    model = KairosLM(cfg)
    model.load_state_dict(obj["state_dict"], strict=True)
    model = model.to(device="cuda", dtype=torch.bfloat16).eval()
    for n, p in model.named_parameters():
        if is_no_decay_or_fp32_param(n, p):
            p.data = p.data.float()

    enc = tiktoken.get_encoding("gpt2")
    indent_tables = build_bpe_indentation_tables(enc, enc.eot_token)
    lambada_rows = [r["text"] for r in load_dataset("EleutherAI/lambada_openai", split="test")]
    wt_ds = load_dataset("Salesforce/wikitext", "wikitext-103-raw-v1", split="test")
    wt_tokens = np.asarray(enc.encode_ordinary("\n\n".join(t for t in wt_ds["text"] if t)), dtype=np.uint16)

    fw5m = eval_full_disjoint_shard(model, val_mm, seq_len=1024, device="cuda")
    wt = eval_full_disjoint_shard(model, wt_tokens, seq_len=1024, device="cuda")
    lam = eval_lambada_openai(model, enc, lambada_rows, device="cuda")
    py_res = eval_structured_code_stratified(model, code_mm, indent_tables, seq_len=1024, device="cuda")

    horizon = {
        f"T{T_ext}": eval_per_position_lm_loss(model, val_mm, seq_len=T_ext, batch_size=bs, n_seqs=ns, device="cuda")
        for T_ext, ns, bs in [(4096, 128, 4), (8192, 64, 2), (16384, 32, 1)]
    }

    doc16k_raw = eval_single_doc_16k(model, docs16k, device="cuda")
    mask_bundle = build_prefix_utilization_masks(docs16k, target_len=1024, local_len=1024)
    d2_raw = evaluate_d2_shadow_vault_and_mask2k(model, docs16k, mask_bundle, device="cuda")
    cf_suite = build_clean_counterfactual_suite(docs16k, enc, horizons=(1024, 2048, 4096, 8192, 16384), n_pairs=128)
    d1a_raw = evaluate_d1a_calibrated(model, docs16k, cf_suite, device="cuda")
    fs_kv_raw = evaluate_bpe_fewshot_unadapted_kv(
        model, val_mm, cues, (1024, 4096, 8192, 16384), 16, 128, 3, "cuda", demo_position="prefix"
    )
    fs_kv_suffix_raw = evaluate_bpe_fewshot_unadapted_kv(
        model, val_mm, cues, (1024, 4096, 8192, 16384), 16, 128, 3, "cuda", demo_position="suffix"
    )

    rope_arms = ("softmax_rope_gated", "softmax_rope_gated_ssmax", "rope_ssmax_canon_v0")
    skip_vm = arm in (
        "kairos_v031",
        "kairos_v031_b1",
        "kairos_v04_full",
        "kairos_v031_noconv_vres",
        "kairos_v041",
        "kairos_v042",
        "kairos_v042b",
        "headwise_swa512_nope_canon_v0",
    )
    yarn_dual: Dict[str, Any] = {}
    if skip_vm:
        doc16k_vm = doc16k_raw
        d2_vm = d2_raw
        d1a_vm = d1a_raw
        fs_kv_vm = fs_kv_raw
        fs_kv_suffix_vm = fs_kv_suffix_raw
    elif arm in rope_arms:
        # Anti-strawman dual YaRN audit: evaluate BOTH YaRN(apply_mscale=True) AND YaRN(apply_mscale=False) including Horizon!
        for ym_tag, ym_flag in (("yarn_msT", True), ("yarn_msF", False)):
            model.set_vault_mscale(True, orig_max_len=1024, yarn_apply_mscale=ym_flag)
            hor_y = {
                f"T{T_ext}": eval_per_position_lm_loss(model, val_mm, seq_len=T_ext, batch_size=bs, n_seqs=ns, device="cuda")
                for T_ext, ns, bs in [(4096, 128, 4), (8192, 64, 2), (16384, 32, 1)]
            }
            doc_y = eval_single_doc_16k(model, docs16k, device="cuda")
            d2_y = evaluate_d2_shadow_vault_and_mask2k(model, docs16k, mask_bundle, device="cuda")
            d1a_y = evaluate_d1a_calibrated(model, docs16k, cf_suite, device="cuda")
            kv_p_y = evaluate_bpe_fewshot_unadapted_kv(
                model, val_mm, cues, (4096, 8192, 16384), 16, 128, 3, "cuda", demo_position="prefix"
            )
            kv_s_y = evaluate_bpe_fewshot_unadapted_kv(
                model, val_mm, cues, (4096, 8192, 16384), 16, 128, 3, "cuda", demo_position="suffix"
            )
            yarn_dual[ym_tag] = {
                "horizon_4k_8k_16k": hor_y,
                "doc16k_n64": doc_y,
                "d2_audit": d2_y,
                "d1a_counterfactual": d1a_y,
                "fewshot3_kv_prefix": kv_p_y,
                "fewshot3_kv_suffix": kv_s_y,
            }
        model.set_vault_mscale(False, orig_max_len=1024, yarn_apply_mscale=True)
        # Keep top-level *_vault_mscale pointing to standard Peng Eq. 18 YaRN(apply_mscale=True) for backward compat
        doc16k_vm = yarn_dual["yarn_msT"]["doc16k_n64"]
        d2_vm = yarn_dual["yarn_msT"]["d2_audit"]
        d1a_vm = yarn_dual["yarn_msT"]["d1a_counterfactual"]
        fs_kv_vm = yarn_dual["yarn_msT"]["fewshot3_kv_prefix"]
        fs_kv_suffix_vm = yarn_dual["yarn_msT"]["fewshot3_kv_suffix"]
    else:
        model.set_vault_mscale(True, orig_max_len=1024, yarn_apply_mscale=True)
        doc16k_vm = eval_single_doc_16k(model, docs16k, device="cuda")
        d2_vm = evaluate_d2_shadow_vault_and_mask2k(model, docs16k, mask_bundle, device="cuda")
        d1a_vm = evaluate_d1a_calibrated(model, docs16k, cf_suite, device="cuda")
        fs_kv_vm = evaluate_bpe_fewshot_unadapted_kv(
            model, val_mm, cues, (4096, 8192, 16384), 16, 128, 3, "cuda", demo_position="prefix"
        )
        fs_kv_suffix_vm = evaluate_bpe_fewshot_unadapted_kv(
            model, val_mm, cues, (4096, 8192, 16384), 16, 128, 3, "cuda", demo_position="suffix"
        )
        model.set_vault_mscale(False, orig_max_len=1024, yarn_apply_mscale=True)

    # 12-Layer X-Ray on mixed FW + Python batch
    rng_x = np.random.default_rng(777)
    x_fw = np.stack([val_mm[s : s + 512] for s in rng_x.integers(0, len(val_mm) - 514, size=8)])
    x_py = np.stack([code_mm[s : s + 512] for s in rng_x.integers(0, len(code_mm) - 514, size=8)])
    x_probe = torch.from_numpy(np.concatenate([x_fw, x_py], axis=0).astype(np.int64)).cuda()
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        _, _, diags = model(x_probe, return_diagnostics=True)
    xray: Dict[str, Any] = {}
    u1_axes: List[Optional[torch.Tensor]] = []
    for li, d in enumerate(diags or []):
        for k, v in d.items():
            if k != "omega_raw":
                xray[f"L{li}_{k}"] = round(float(v.item()), 4)
        if "omega_raw" in d:
            w = d["omega_raw"].float()
            _, H_, _, B4_, _ = w.shape
            u1 = torch.zeros(1, H_, 1, B4_, 3, device="cuda", dtype=torch.float32)
            for hi in range(H_):
                for bi in range(B4_):
                    _, _, vh = torch.linalg.svd(w[:, hi, :, bi, :].reshape(-1, 3), full_matrices=False)
                    u1[0, hi, 0, bi] = vh[0]
            u1_axes.append(u1)
        else:
            u1_axes.append(None)

    # Zero-retrain causal knockouts on Arm 4 (SO(3)) or Kairos v0.4.2b (Chronicle vs Pure-NoPE head mute)
    knockouts: Dict[str, Any] = {}
    if arm == "kairos_v042b":
        cf_ko_suite = build_clean_counterfactual_suite(docs16k, enc, horizons=(1024, 4096, 16384), n_pairs=64)
        for ko_lbl, muted in (("mute_chron_h2", [2]), ("mute_nope_h01", [0, 1])):
            model.set_head_mute(muted, min_layer=2)
            d1a_ko = evaluate_d1a_calibrated(model, docs16k, cf_ko_suite, device="cuda")
            kv_p_ko = evaluate_bpe_fewshot_unadapted_kv(
                model, val_mm, cues, (16384,), 16, 128, 3, "cuda", demo_position="prefix"
            )
            kv_s_ko = evaluate_bpe_fewshot_unadapted_kv(
                model, val_mm, cues, (16384,), 16, 128, 3, "cuda", demo_position="suffix"
            )
            knockouts[ko_lbl] = {
                "d1a": {
                    h: {
                        "dCF": d1a_ko[h]["delta_cf_doc_clustered"]["mean"],
                        "rawB": d1a_ko[h]["raw_both_way_acc"],
                        "calN": d1a_ko[h]["cal_neutral"]["both_way_acc"],
                    }
                    for h in ("T1024", "T4096", "T16384")
                },
                "kv16k_prefix": kv_p_ko,
                "kv16k_suffix": kv_s_ko,
            }
        model.set_head_mute(None)
    if arm == "kairos_hybrid3to1_so3":
        for ko_name in ("abelianize_rank1", "zero_gauge"):
            model.set_knockout(ko_name, u1_axes if ko_name == "abelianize_rank1" else None)
            ko_fw = evaluate_lm_loss_131m(model, val_mm, seq_len=1024, batch_size=32, n_batches=40, device="cuda")
            ko_py = eval_structured_code_stratified(model, code_mm, indent_tables, seq_len=1024, device="cuda", max_chunks=600)
            ko_4k = eval_per_position_lm_loss(model, val_mm, seq_len=4096, batch_size=4, n_seqs=64, device="cuda")
            knockouts[f"KO_{ko_name}"] = {
                "fw_131m_nats": ko_fw["val_loss_nats"],
                "fw_131m_delta": round(ko_fw["val_loss_nats"] - val_131m["val_loss_nats"], 4),
                "py_all_nll": ko_py["code_all_nll"],
                "py_all_delta": round(ko_py["code_all_nll"] - py_res["code_all_nll"], 4),
                "py_ind12_nll": ko_py["code_first_tok_indent12_nll"],
                "py_ind12_delta": round(ko_py["code_first_tok_indent12_nll"] - py_res["code_first_tok_indent12_nll"], 4),
                "stream4k_q4_nats": ko_4k["stream_quarter_means_nats"][3],
                "stream4k_q4_delta": round(ko_4k["stream_quarter_means_nats"][3] - horizon["T4096"]["stream_quarter_means_nats"][3], 4),
            }
        model.set_knockout(None)

    total_sec = round(time.time() - t_total0, 2)
    out = {
        "arm": arm,
        "seed": seed,
        "steps": steps,
        "python_mix_frac": python_mix_frac,
        "params": int(obj["params"]),
        "d_ff_per_layer": list(cfg.d_ff_per_layer),
        "serving_state_b32_64k": model.kv_and_state_bytes(batch_size=32, seq_len=65536, kv_dtype_bytes=2),
        "nan_steps": nan_steps,
        "train_wall_sec": train_wall_sec,
        "total_wall_sec": total_sec,
        "est_usd": round(total_sec * H100_RATE_PER_SEC, 3),
        "throughput": {"T1024": tps_1k, "T4096": tps_4k, "T16384": tps_16k},
        "fineweb_1_31M": val_131m,
        "fineweb_full_5M": fw5m,
        "wikitext103": wt,
        "lambada": lam,
        "python_code": py_res,
        "horizon_4k_8k_16k": horizon,
        "doc16k_n64_raw": doc16k_raw,
        "doc16k_n64_vault_mscale": doc16k_vm,
        "d2_audit_raw": d2_raw,
        "d2_audit_vault_mscale": d2_vm,
        "d1a_counterfactual_raw": d1a_raw,
        "d1a_counterfactual_vault_mscale": d1a_vm,
        "fewshot3_kv_raw": fs_kv_raw,
        "fewshot3_kv_vault_mscale": fs_kv_vm,
        "fewshot3_kv_suffix_raw": fs_kv_suffix_raw,
        "fewshot3_kv_suffix_vault_mscale": fs_kv_suffix_vm,
        "yarn_dual": yarn_dual,
        "xray": xray,
        "knockouts": knockouts,
    }
    res_dir = Path("/vol/kairos_p0_124m/results")
    res_dir.mkdir(parents=True, exist_ok=True)
    (res_dir / f"{arm}{mix_tag}_{steps}steps_s{seed}.json").write_text(json.dumps(out, indent=2))
    out_vol.commit()

    nv_dm = d2_raw["d2a_mass"]["buckets"]["all_target"]["nonvault_mean_dist_mass"]
    nv_maxh = d2_raw["d2a_mass"]["buckets"]["all_target"]["nonvault_max_head_dist_mass"]
    tr2k_all = d2_raw["d2b_losses"]["all_target"]["paired_deltas"]["truncate_2k_minus_intact"]["mean"]
    ring_all = d2_raw["d2b_losses"]["all_target"]["paired_deltas"]["mask_nonvault_only_minus_intact"]["mean"]
    swa_all = d2_raw["d2b_losses"]["all_target"]["paired_deltas"]["true_swa_nonvault_minus_intact"]["mean"]
    cf16_raw = d1a_raw["T16384"]["cal_neutral"]["both_way_acc"]
    cf16_vm = d1a_vm["T16384"]["cal_neutral"]["both_way_acc"]
    raw_both16 = d1a_raw["T16384"]["raw_both_way_acc"]
    dcf16 = d1a_raw["T16384"]["delta_cf_doc_clustered"]["mean"]
    kv16_raw = fs_kv_raw["T16384_overwritten_acc"]
    kv16_stale = fs_kv_raw["T16384_overwritten_stale_err"]
    kv16_unt = fs_kv_raw["T16384_untouched_acc"]
    kv16_suf = fs_kv_suffix_raw["T16384_overwritten_acc"]
    kv16_suf_st = fs_kv_suffix_raw["T16384_overwritten_stale_err"]
    print(
        f"=== DONE {arm}@{steps} ({total_sec:.0f}s, ~${out['est_usd']:.2f}) | tok/s={tps_1k/1e3:.1f}k/{tps_4k/1e3:.1f}k | "
        f"FW5M={fw5m['nll_nats']:.4f} | WT103={wt['ppl']} | LAM={lam['acc']:.4f}/{lam['ppl']} | "
        f"Py={py_res['code_all_nll']:.4f} (ind12={py_res['code_first_tok_indent12_nll']:.4f}) | "
        f"16kQ4={doc16k_raw['quarter_means_nats'][3]}/{doc16k_vm['quarter_means_nats'][3]} | "
        f"nvDM={nv_dm:.4f}(max={nv_maxh:.4f}) | tr2k={tr2k_all:+.4f} | ring={ring_all:+.5f} | trueSWA={swa_all:+.5f} | "
        f"D1a16k(rawB={raw_both16:.3f}, calN={cf16_raw:.3f}/{cf16_vm:.3f}, dCF={dcf16:+.2f}) | "
        f"KV16k-pre={kv16_raw:.3f}(st={kv16_stale:.3f}, unt={kv16_unt:.3f}) | KV16k-suf={kv16_suf:.3f}(st={kv16_suf_st:.3f}) ===",
        flush=True,
    )
    return out


@app.function(
    image=gpu_image,
    gpu="H100",
    volumes={"/cache": data_vol, "/vol": out_vol},
    timeout=900,
)
def run_triton_verify_h100() -> Dict[str, Any]:
    """Fast (~90s, ~$0.12) H100 verification: fp32 GPU Triton vs CPU parity on all 4 v0.4 arms + 1k/4k tok/s."""
    from kairos_lm.model import KairosConfig, KairosLM, default_config

    t0 = time.time()
    torch.set_float32_matmul_precision("highest")
    parity: Dict[str, Any] = {}
    for arm in ("kairos_v031", "kairos_v031_b1", "kairos_v04_full", "kairos_v031_noconv_vres"):
        torch.manual_seed(2026)
        cfg = default_config(arm, n_layers=4, d_model=512, n_heads=8, base_d_ff=1024)
        cfg.vocab_size = 256
        cfg.vault_forcing_prob = 0.0  # deterministic parity
        m_cpu = KairosLM(cfg).float().train()
        m_gpu = KairosLM(cfg).float().train()
        m_gpu.load_state_dict(m_cpu.state_dict())
        m_gpu = m_gpu.cuda()
        x = torch.randint(0, 256, (2, 96))
        y = torch.randint(0, 256, (2, 96))
        lc, lossc, _ = m_cpu(x, targets=y)
        lossc.backward()
        lg, lossg, _ = m_gpu(x.cuda(), targets=y.cuda())
        lossg.backward()
        fwd_rel = float((lg.detach().cpu() - lc.detach()).norm().item() / max(1e-8, lc.detach().norm().item()))
        max_grad_rel = 0.0
        max_grad_abs = 0.0
        worst_param = ""
        worst_info = ""
        for (nc, pc), (_, pg) in zip(m_cpu.named_parameters(), m_gpu.named_parameters()):
            assert pc.grad is not None and pg.grad is not None, f"Missing grad on {arm}.{nc}"
            diff_n = float((pg.grad.detach().cpu() - pc.grad.detach()).norm().item())
            ref_n = float(pc.grad.detach().norm().item())
            # Standard allclose-style metric: exact relative error when ref_n is non-trivial, abs-bounded near 0
            eff_rel = diff_n / max(1e-4, ref_n)
            if eff_rel > max_grad_rel:
                max_grad_rel = eff_rel
                max_grad_abs = diff_n
                worst_param = nc
                worst_info = f"abs={diff_n:.2e}, ref={ref_n:.2e}"
        parity[arm] = {"fwd_rel": fwd_rel, "max_grad_rel": max_grad_rel, "max_grad_abs": max_grad_abs, "worst_param": worst_param}
        print(f"  [FP32 PARITY {arm:24s}] fwd_rel={fwd_rel:.2e} | max_grad_rel={max_grad_rel:.2e} ({worst_param}: {worst_info})", flush=True)
        assert fwd_rel < 2e-4 and (max_grad_rel < 5e-4 or max_grad_abs < 5e-5), f"Parity failed on {arm}: {parity[arm]}"
        del m_cpu, m_gpu
        torch.cuda.empty_cache()

    # Fast 1k & 4k compiled bf16 benchmark (skips 16k cold compile -> 2x faster turnaround!)
    torch.set_float32_matmul_precision("high")
    bench: Dict[str, Any] = {}
    for arm in ("kairos_v031", "kairos_v031_b1", "kairos_v04_full", "kairos_v031_noconv_vres"):
        cfg = default_config(arm)
        m = KairosLM(cfg).cuda()
        cm = torch.compile(m)
        row: Dict[str, Any] = {}
        for T_b, bs_b in [(1024, 32), (4096, 8)]:
            torch.cuda.reset_peak_memory_stats()
            tps = benchmark_throughput(cm, seq_len=T_b, batch_size=bs_b, device="cuda")
            vram = round(torch.cuda.max_memory_allocated() / (1024 ** 3), 2)
            row[f"T{T_b}_tok_s"] = tps
            row[f"T{T_b}_vram_gb"] = vram
            print(f"  124M {arm:26s} | T={T_b:5d} (B={bs_b:2d}) | {tps:10,.1f} tok/s | {vram:5.2f} GB", flush=True)
        bench[arm] = row
        del cm, m
        torch.cuda.empty_cache()

    el = round(time.time() - t0, 1)
    return {"gpu": torch.cuda.get_device_name(0), "parity": parity, "bench_124m": bench, "elapsed_s": el, "est_usd": round(el * H100_RATE_PER_SEC, 4)}


@app.function(
    image=gpu_image,
    gpu="H100",
    volumes={"/cache": data_vol, "/vol": out_vol},
    timeout=900,
)
def run_v042_preflight_h100() -> Dict[str, Any]:
    """Step 0 (~$0.15, ~90s): Zero-retrain Chronicle-vs-NoPE D1a knockout on v0.3 & v041 + fp32 Triton parity + v042 speed."""
    import tiktoken
    from kairos_lm.eval_suite import build_clean_counterfactual_suite, evaluate_d1a_calibrated
    from kairos_lm.model import KairosLM, default_config, is_no_decay_or_fp32_param

    t0 = time.time()
    data_vol.reload()
    out_vol.reload()

    # 1. Zero-retrain causal knockout on saved v0.3 & v041 checkpoints (proves Chronicle Free-Riding directly!)
    cache_dir = Path("/cache/fineweb_edu_gpt2")
    docs16k = np.load(cache_dir / "val_single_doc_16k_n64.npy")
    enc = tiktoken.get_encoding("gpt2")
    cf_suite = build_clean_counterfactual_suite(docs16k, enc, horizons=(1024, 4096, 16384), n_pairs=128)
    ckpt_dir = Path("/vol/kairos_p0_124m/checkpoints")
    knockouts: Dict[str, Any] = {}
    for arm_name in ("kairos_v03_softmax", "kairos_v041"):
        p = ckpt_dir / f"{arm_name}_py15_7630steps_s0.pt"
        if not p.exists():
            continue
        obj = torch.load(p, map_location="cpu", weights_only=False)
        m = KairosLM(default_config(arm_name))
        m.load_state_dict(obj["state_dict"], strict=True)
        m = m.to(device="cuda", dtype=torch.bfloat16).eval()
        for n, param in m.named_parameters():
            if is_no_decay_or_fp32_param(n, param):
                param.data = param.data.float()
        arm_ko: Dict[str, Any] = {}
        for ko_label, muted in [("intact", None), ("mute_chron_h2", [2]), ("mute_nope_h01", [0, 1])]:
            m.set_head_mute(muted, min_layer=2)
            res_d1 = evaluate_d1a_calibrated(m, docs16k, cf_suite, device="cuda")
            summary = {
                f"T{h}": {
                    "dCF": round(res_d1[f"T{h}"]["delta_cf_doc_clustered"]["mean"], 2),
                    "rawB": round(res_d1[f"T{h}"]["raw_both_way_acc"], 3),
                    "calN": round(res_d1[f"T{h}"]["cal_neutral"]["both_way_acc"], 3),
                }
                for h in (1024, 4096, 16384)
            }
            arm_ko[ko_label] = summary
            print(
                f"  [KNOCKOUT {arm_name:18s} | {ko_label:14s}] "
                f"1k: dCF={summary['T1024']['dCF']:+.2f}({summary['T1024']['rawB']:.2f}) | "
                f"4k: dCF={summary['T4096']['dCF']:+.2f}({summary['T4096']['rawB']:.2f}) | "
                f"16k: dCF={summary['T16384']['dCF']:+.2f}({summary['T16384']['rawB']:.2f})",
                flush=True,
            )
        m.set_head_mute(None)
        knockouts[arm_name] = arm_ko
        del m
        torch.cuda.empty_cache()

    # 2. Pure-fp32 GPU Triton vs CPU parity on kairos_v042 (exercises BOTH triton_vault_shift_b2 & kairos_fused_qk_pack!)
    torch.set_float32_matmul_precision("highest")
    torch.manual_seed(2026)
    cfg4 = default_config("kairos_v042", n_layers=4, d_model=512, n_heads=8, base_d_ff=1024)
    cfg4.vocab_size = 256
    cfg4.vault_forcing_prob = 0.0
    m_cpu = KairosLM(cfg4).float().train()
    # Set non-zero alpha_bind so B2 backward gradient path is fully exercised in fp32 parity!
    with torch.no_grad():
        for blk in m_cpu.blocks:
            if blk.is_softmax and hasattr(blk.mixer, "qk_v_shift"):
                blk.mixer.qk_v_shift.alpha_bind.uniform_(-0.1, 0.1)
    m_gpu = KairosLM(cfg4).float().train()
    m_gpu.load_state_dict(m_cpu.state_dict())
    m_gpu = m_gpu.cuda()
    x = torch.randint(0, 256, (2, 96))
    y = torch.randint(0, 256, (2, 96))
    lc, lossc, _ = m_cpu(x, targets=y)
    lossc.backward()
    lg, lossg, _ = m_gpu(x.cuda(), targets=y.cuda())
    lossg.backward()
    fwd_rel = float((lg.detach().cpu() - lc.detach()).norm().item() / max(1e-8, lc.detach().norm().item()))
    max_grad_rel, max_grad_abs, worst_param, worst_info = 0.0, 0.0, "", ""
    for (nc, pc), (_, pg) in zip(m_cpu.named_parameters(), m_gpu.named_parameters()):
        assert pc.grad is not None and pg.grad is not None, f"Missing grad on {nc}"
        dn = float((pg.grad.detach().cpu() - pc.grad.detach()).norm().item())
        rn = float(pc.grad.detach().norm().item())
        er = dn / max(1e-4, rn)
        if er > max_grad_rel:
            max_grad_rel, max_grad_abs, worst_param, worst_info = er, dn, nc, f"abs={dn:.2e}, ref={rn:.2e}"
    parity = {"fwd_rel": fwd_rel, "max_grad_rel": max_grad_rel, "max_grad_abs": max_grad_abs, "worst_param": worst_param}
    print(f"  [FP32 PARITY kairos_v042] fwd_rel={fwd_rel:.2e} | max_grad_rel={max_grad_rel:.2e} ({worst_param}: {worst_info})", flush=True)
    assert fwd_rel < 2e-4 and (max_grad_rel < 5e-4 or max_grad_abs < 5e-5), f"Parity failed: {parity}"
    del m_cpu, m_gpu
    torch.cuda.empty_cache()

    # 3. Compiled H100 bf16 throughput on 124M kairos_v042 (T=1k, 4k, 16k)
    torch.set_float32_matmul_precision("high")
    cfg124 = default_config("kairos_v042")
    m124 = KairosLM(cfg124).cuda()
    cm124 = torch.compile(m124)
    bench: Dict[str, Any] = {"params": m124.count_parameters(), "d_ff": list(cfg124.d_ff_per_layer)}
    for T_b, bs_b in [(1024, 32), (4096, 8), (16384, 2)]:
        torch.cuda.reset_peak_memory_stats()
        tps = benchmark_throughput(cm124, seq_len=T_b, batch_size=bs_b, device="cuda")
        vram = round(torch.cuda.max_memory_allocated() / (1024 ** 3), 2)
        bench[f"T{T_b}_tok_s"] = tps
        bench[f"T{T_b}_vram_gb"] = vram
        print(f"  124M kairos_v042 | T={T_b:5d} (B={bs_b:2d}) | {tps:10,.1f} tok/s | {vram:5.2f} GB", flush=True)

    el = round(time.time() - t0, 1)
    return {"gpu": torch.cuda.get_device_name(0), "knockouts": knockouts, "parity": parity, "bench_v042": bench, "elapsed_s": el, "est_usd": round(el * H100_RATE_PER_SEC, 4)}


@app.function(
    image=gpu_image,
    gpu="H100",
    volumes={"/cache": data_vol, "/vol": out_vol},
    timeout=900,
)
def run_truth_serum_smoke_h100() -> Dict[str, Any]:
    """Fast (~60s, ~$0.07) H100 pre-flight: fp32 Triton parity on kairos_v042b + compiled 1k/4k tok/s on all 3 Truth-Serum arms."""
    from kairos_lm.model import KairosConfig, KairosLM, default_config

    t0 = time.time()
    # 1. Pure-fp32 GPU vs CPU parity on kairos_v042b (4L)
    torch.manual_seed(77)
    cfg4 = KairosConfig(
        arm="kairos_v042b",
        vocab_size=256,
        d_model=128,
        n_heads=8,
        n_layers=4,
        d_ff_per_layer=(256,) * 4,
        d_gate=16,
        vault_forcing_prob=0.0,
        use_v0_residual=True,
    )
    m_cpu = KairosLM(cfg4).float().train()
    with torch.no_grad():
        for blk in m_cpu.blocks:
            if blk.is_softmax and hasattr(blk.mixer, "qk_v_shift"):
                blk.mixer.qk_v_shift.alpha_bind.uniform_(-0.1, 0.1)
    m_gpu = KairosLM(cfg4).float().train()
    m_gpu.load_state_dict(m_cpu.state_dict())
    m_gpu = m_gpu.cuda()
    x = torch.randint(0, 256, (2, 96))
    y = torch.randint(0, 256, (2, 96))
    lc, lossc, _ = m_cpu(x, targets=y)
    lossc.backward()
    lg, lossg, _ = m_gpu(x.cuda(), targets=y.cuda())
    lossg.backward()
    fwd_rel = float((lg.detach().cpu() - lc.detach()).norm().item() / max(1e-8, lc.detach().norm().item()))
    max_grad_rel, max_grad_abs, worst_param = 0.0, 0.0, ""
    for (nc, pc), (_, pg) in zip(m_cpu.named_parameters(), m_gpu.named_parameters()):
        assert pc.grad is not None and pg.grad is not None, f"Missing grad on {nc}"
        dn = float((pg.grad.detach().cpu() - pc.grad.detach()).norm().item())
        rn = float(pc.grad.detach().norm().item())
        er = dn / max(1e-4, rn)
        if er > max_grad_rel:
            max_grad_rel, max_grad_abs, worst_param = er, dn, nc
    parity = {"fwd_rel": fwd_rel, "max_grad_rel": max_grad_rel, "max_grad_abs": max_grad_abs, "worst_param": worst_param}
    print(f"  [FP32 PARITY kairos_v042b] fwd_rel={fwd_rel:.2e} | max_grad_rel={max_grad_rel:.2e} ({worst_param})", flush=True)
    assert fwd_rel < 2e-4 and (max_grad_rel < 5e-4 or max_grad_abs < 5e-5), f"Parity failed: {parity}"
    del m_cpu, m_gpu
    torch.cuda.empty_cache()

    # 2. Compiled H100 bf16 throughput (1k & 4k) + zero-break check on all 3 Truth-Serum arms
    torch.set_float32_matmul_precision("high")
    bench: Dict[str, Any] = {}
    for aname in ("kairos_v042b", "headwise_swa512_nope_canon_v0", "rope_ssmax_canon_v0"):
        cfg124 = default_config(aname)
        m124 = KairosLM(cfg124).cuda()
        cm124 = torch.compile(m124)
        row: Dict[str, Any] = {
            "params": m124.count_parameters(),
            "d_ff": list(cfg124.d_ff_per_layer),
            "serving_state_b32_64k": m124.kv_and_state_bytes(32, 65536, 2),
        }
        for T_b, bs_b in [(1024, 32), (4096, 8)]:
            torch.cuda.reset_peak_memory_stats()
            tps = benchmark_throughput(cm124, seq_len=T_b, batch_size=bs_b, device="cuda")
            vram = round(torch.cuda.max_memory_allocated() / (1024 ** 3), 2)
            row[f"T{T_b}_tok_s"] = tps
            row[f"T{T_b}_vram_gb"] = vram
            print(f"  124M {aname:30s} | T={T_b:4d} (B={bs_b:2d}) | {tps:10,.1f} tok/s | {vram:5.2f} GB", flush=True)
        bench[aname] = row
        del cm124, m124
        torch.cuda.empty_cache()

    el = round(time.time() - t0, 1)
    return {"gpu": torch.cuda.get_device_name(0), "parity": parity, "bench": bench, "elapsed_s": el, "est_usd": round(el * H100_RATE_PER_SEC, 4)}


@app.local_entrypoint()
def main(
    mode: str = "smoke",
    arms: str = "",
    steps: int = 7630,
    seed: int = 0,
    python_mix_frac: float = 0.15,
    out: str = "results/p0_124m_seed0.json",
) -> None:
    from kairos_lm.model import VALID_ARMS

    out_path = Path(_REPO_DIR) / out
    out_path.parent.mkdir(parents=True, exist_ok=True)

    if mode == "smoke":
        res = run_p0_smoke_h100.remote()
        smoke_path = Path(_REPO_DIR) / "results/p0_124m_smoke_h100.json"
        smoke_path.write_text(json.dumps(res, indent=2))
        print(f"Saved H100 smoke report -> {smoke_path} (est ${res['est_usd']:.3f})")
        return

    if mode == "smoke_v04":
        res = run_v04_smoke_and_reaudit.remote(bench_only=False)
        smoke_path = Path(_REPO_DIR) / "results/p0_v04_smoke_and_reaudit.json"
        smoke_path.write_text(json.dumps(res, indent=2))
        print(f"Saved H100 v0.4 smoke + re-audit report -> {smoke_path} (est ${res['est_usd']:.3f})")
        return

    if mode == "bench_v04":
        res = run_v04_smoke_and_reaudit.remote(bench_only=True)
        smoke_path = Path(_REPO_DIR) / "results/p0_v04_bench_h100.json"
        smoke_path.write_text(json.dumps(res, indent=2))
        print(f"Saved H100 v0.4 speed bench -> {smoke_path} (est ${res['est_usd']:.3f})")
        return

    if mode == "verify_triton":
        res = run_triton_verify_h100.remote()
        vpath = Path(_REPO_DIR) / "results/p0_v04_triton_verify_h100.json"
        vpath.write_text(json.dumps(res, indent=2))
        print(f"Saved H100 Triton parity + speed report -> {vpath} (est ${res['est_usd']:.3f})")
        return

    if mode == "verify_v042":
        res = run_v042_preflight_h100.remote()
        vpath = Path(_REPO_DIR) / "results/p0_v042_preflight_h100.json"
        vpath.write_text(json.dumps(res, indent=2))
        print(f"Saved H100 v0.4.2 knockout + Triton + speed report -> {vpath} (est ${res['est_usd']:.3f})")
        return

    if mode == "verify_truth_serum":
        res = run_truth_serum_smoke_h100.remote()
        vpath = Path(_REPO_DIR) / "results/p0_truth_serum_smoke_h100.json"
        vpath.write_text(json.dumps(res, indent=2))
        print(f"Saved H100 Truth-Serum pre-flight report -> {vpath} (est ${res['est_usd']:.3f})")
        return

    raw_specs = [a.strip() for a in arms.split(",") if a.strip()] if arms.strip() else list(VALID_ARMS)
    arm_specs: List[tuple[str, int, int]] = []
    for spec in raw_specs:
        parts = [p.strip() for p in spec.split(":")]
        if len(parts) == 3:
            arm_specs.append((parts[0], int(parts[1]), int(parts[2])))
        elif len(parts) == 2:
            arm_specs.append((parts[0], int(parts[1]), seed))
        else:
            arm_specs.append((parts[0], steps, seed))

    futs = [
        train_and_audit_p0_arm.spawn(arm=aname, seed=aseed, steps=asteps, python_mix_frac=python_mix_frac)
        for aname, asteps, aseed in arm_specs
    ]
    results = [f.get() for f in futs]
    total_usd = round(sum(r["est_usd"] for r in results), 3)
    payload = {
        "mode": "p0_124m_multiseed",
        "seed": seed,
        "steps": steps,
        "arm_specs": [{"arm": a, "steps": s, "seed": sd} for a, s, sd in arm_specs],
        "python_mix_frac": python_mix_frac,
        "total_est_usd": total_usd,
        "runs": results,
    }
    out_path.write_text(json.dumps(payload, indent=2))
    print(f"Saved Kairos Phase-0 124M results -> {out_path} (total est ${total_usd:.2f})")
