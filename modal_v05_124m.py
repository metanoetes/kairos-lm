"""Phase-0 `124M` (`12:3` GQA + `Muon-Kairos` + WSD) `Kairos v0.5` 4-Arm Kill-Gate Runner (`PREREG_P0_v05_124M.md`).

Strictly isolated from sibling `kairos05` core files (`v05_gqa.py`, `triton_dekker_gqa.py`, `muon_kairos.py`):
- Mounts `state-gated-rope-fineweb-cache` (`/cache`, READ-ONLY) for 100% apples-to-apples shards.
- Persists checkpoints & JSONs strictly to `kairos-lm-vol` (`/vol/kairos_v05_124m/`).

Usage:
  MODAL_CONFIG_PATH=/Users/peterwei/wokshop/state-gated-rope/.modal.toml \\
    /Users/peterwei/wokshop/state-gated-rope/.venv/bin/modal run --detach modal_v05_124m.py \\
      --arms "v05_124m_base:7630:0,v05_124m_dconsult:7630:0,v05_124m_tdiff:7630:0,v05_124m_cft:7630:0" \\
      --out results/p0_v05_124m_killgate_seed0.json
"""

from __future__ import annotations

import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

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

app = modal.App("kairos-lm-v05-124m")
data_vol = modal.Volume.from_name(DATA_VOL_NAME, create_if_missing=False)
out_vol = modal.Volume.from_name(OUT_VOL_NAME, create_if_missing=True)

gpu_image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install(
        "torch>=2.5.0",
        "triton>=3.1.0",
        "numpy",
        "einops",
        "tiktoken",
        "datasets",
    )
    .add_local_python_source("kairos_lm")
)

V05_124M_ARMS: Dict[str, Dict[str, str]] = {
    "v05_124m_base": {"arch": "kairos_v05", "chron_decay": "linear", "arb_mode": "none", "chron_ssmax_mode": "static"},
    "v05_124m_dconsult": {"arch": "kairos_v05", "chron_decay": "linear", "arb_mode": "delta_consult", "chron_ssmax_mode": "static"},
    "v05_124m_tdiff": {"arch": "kairos_v05", "chron_decay": "linear", "arb_mode": "gqa_tdiff", "chron_ssmax_mode": "static"},
    "v05_124m_cft": {"arch": "kairos_v05", "chron_decay": "cft_powerlaw", "arb_mode": "none", "chron_ssmax_mode": "static"},
    "v05_124m_rope_gqa": {"arch": "rope_gqa_v05", "chron_decay": "linear", "arb_mode": "none", "chron_ssmax_mode": "static"},
}


def _keep_fp32_v05(name: str, param: torch.Tensor) -> bool:
    """Keep all non-Muon, non-embedding params (clocks, convs, norms, gates, scalars) strictly fp32."""
    from kairos_lm.muon_kairos import is_muon_whitelisted

    if is_muon_whitelisted(name, param):
        return False
    if "tok_emb" in name or "lm_head" in name:
        return False
    return True


def benchmark_throughput_v05(
    model: Any, seq_len: int, batch_size: int, device: str = "cuda", n_warmup: int = 3, n_iters: int = 8
) -> float:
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
    return round((n_iters * batch_size * seq_len) / max(1e-6, dt), 1)


@app.function(
    image=gpu_image,
    gpu="H100",
    volumes={"/cache": data_vol, "/vol": out_vol},
    timeout=10800,
)
def train_and_audit_v05_124m_arm(
    arm: str,
    seed: int = 0,
    steps: int = 7630,
    python_mix_frac: float = 0.15,
    lr_muon: float = 0.015,
    lr_adam: float = 6e-4,
    tau_clip: float = 80.0,
) -> Dict[str, Any]:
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
    from kairos_lm.muon_kairos import (
        MuonKairosOptimizer,
        apply_norm_aware_logit_clip_,
        wsd_lr_and_vf_prob,
    )
    from kairos_lm.v05_gqa import KairosV05LM, preset_v05_config

    assert arm in V05_124M_ARMS, f"Unknown arm={arm!r}; valid: {list(V05_124M_ARMS)}"
    t_total0 = time.time()
    torch.set_float32_matmul_precision("high")
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    # Read-only shard mounts (exact same paths as modal_p0_124m.py!)
    data_vol.reload()
    out_vol.reload()
    cache_dir = Path("/cache/fineweb_edu_gpt2")
    train_mm = np.memmap(cache_dir / "train_505M.bin", dtype=np.uint16, mode="r")
    val_mm = np.memmap(cache_dir / "val_5M.bin", dtype=np.uint16, mode="r")
    code_mm = np.memmap(cache_dir / "val_python_structured_2M.bin", dtype=np.uint16, mode="r")
    py_train_mm = np.memmap(cache_dir / "train_python_85M_preflight.bin", dtype=np.uint16, mode="r") if python_mix_frac > 0.0 else None
    docs16k = np.load(cache_dir / "val_single_doc_16k_n64.npy")
    cues = json.loads((cache_dir / "cues_meta.json").read_text())

    spec = V05_124M_ARMS[arm]
    cfg = preset_v05_config(
        scale="124m",
        arch=spec["arch"],
        chron_decay=spec["chron_decay"],
        arb_mode=spec["arb_mode"],
        chron_ssmax_mode=spec["chron_ssmax_mode"],
        ring_window=2048,
    )

    ckpt_dir = Path("/vol/kairos_v05_124m/checkpoints")
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    mix_tag = f"_py{int(round(python_mix_frac * 100))}" if python_mix_frac > 0.0 else ""
    ckpt_path = ckpt_dir / f"{arm}{mix_tag}_{steps}steps_s{seed}.pt"

    seq_len = 1024
    micro_bs = 32
    grad_accum = 2
    tokens_per_step = micro_bs * grad_accum * seq_len  # 65,536 tok/step -> 7,630 steps = 500.0M tok

    if ckpt_path.exists():
        print(f"[{arm}] Reusing saved checkpoint {ckpt_path}", flush=True)
        obj = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        train_wall_sec = float(obj["train_wall_sec"])
        nan_steps = int(obj["nan_steps"])
        val_131m = obj["val_131m"]
        tps_1k = obj["throughput"]["tok_per_sec_T1024"]
        tps_4k = obj["throughput"]["tok_per_sec_T4096"]
        tps_16k = obj["throughput"]["tok_per_sec_T16384"]
        clip_stats = obj.get("clip_stats", {})
    else:
        raw_model = KairosV05LM(cfg).cuda()
        comp_model = torch.compile(raw_model)
        opt = MuonKairosOptimizer(
            raw_model,
            lr_muon=lr_muon,
            lr_adam=lr_adam,
            momentum=0.95,
            nesterov=True,
            ns_steps=5,
            weight_decay_muon=0.01,
            weight_decay_emb=0.0,
        )
        print(
            f"[{arm}{mix_tag} s{seed}] params={raw_model.count_parameters():,} | "
            f"muon_tensors={len(opt.muon_names)} adam_tensors={len(opt.adam_names)} | "
            f"d_ff={list(cfg.d_ff_per_layer)} | steps={steps} ({steps * tokens_per_step / 1e6:.1f}M tok)",
            flush=True,
        )

        rng = np.random.default_rng(1000 + 31 * seed)
        py_rng = np.random.default_rng(2000 + 31 * seed)
        max_start = len(train_mm) - seq_len - 2
        max_py_start = (len(py_train_mm) - seq_len - 2) if py_train_mm is not None else 0

        nan_steps = 0
        running_loss_t = torch.zeros((), device="cuda", dtype=torch.float32)
        vf_prob_t = torch.tensor(cfg.vault_forcing_prob, device="cuda", dtype=torch.float32)
        total_clips = 0
        peak_logit_bound = 0.0
        last_lmax = 0.0
        t_train0 = time.time()
        comp_model.train()

        for step in range(1, steps + 1):
            lr_scale, vf_prob = wsd_lr_and_vf_prob(
                step=step,
                total_steps=steps,
                warmup_frac=0.02,
                decay_frac=0.10,
                min_lr_ratio=0.05,
                base_vf_prob=cfg.vault_forcing_prob,
            )
            opt.set_lr_scale(lr_scale)
            vf_prob_t.fill_(vf_prob)
            opt.zero_grad(set_to_none=True)

            for _ in range(grad_accum):
                if py_train_mm is None or python_mix_frac <= 0.0:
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
                    _, loss, _ = comp_model(x, targets=y, vf_prob_override=vf_prob_t)
                (loss / grad_accum).backward()
                running_loss_t.add_(loss.detach().float(), alpha=(1.0 / grad_accum))

            torch.nn.utils.clip_grad_norm_(raw_model.parameters(), 1.0)
            opt.step()
            log_now = (step % 500 == 0) or (step == steps)
            if (step % 8 == 0) or log_now:
                cs = apply_norm_aware_logit_clip_(raw_model, max_seq_len=seq_len, tau_clip=tau_clip, return_stats=log_now)
                if log_now:
                    total_clips += int(cs["n_clipped"])
                    last_lmax = float(cs["max_logit_bound"])
                    peak_logit_bound = max(peak_logit_bound, last_lmax)

            if log_now:
                denom = 500 if (step % 500 == 0) else (step % 500)
                rl_val = float(running_loss_t.item())
                if not math.isfinite(rl_val):
                    nan_steps += 1
                avg_l = rl_val / max(1, denom)
                running_loss_t.zero_()
                el = time.time() - t_train0
                tps = (step * tokens_per_step) / max(1e-3, el)
                print(
                    f"[{arm}{mix_tag} s{seed}] step {step:4d}/{steps} | loss={avg_l:.4f} | "
                    f"lr_m={opt.lr_muon:.2e} vf={vf_prob:.2f} lmax={last_lmax:.1f} | "
                    f"{tps:,.0f} tok/s ({el:.0f}s)",
                    flush=True,
                )

        train_wall_sec = round(time.time() - t_train0, 2)
        clip_stats = {"total_clips": total_clips, "peak_logit_bound": round(peak_logit_bound, 2)}
        val_131m = evaluate_lm_loss_131m(raw_model, val_mm, seq_len=1024, batch_size=32, n_batches=40, device="cuda")
        tps_1k = benchmark_throughput_v05(comp_model, seq_len=1024, batch_size=32, device="cuda")
        tps_4k = benchmark_throughput_v05(comp_model, seq_len=4096, batch_size=8, device="cuda")
        tps_16k = benchmark_throughput_v05(comp_model, seq_len=16384, batch_size=2, device="cuda")

        sd_save = {}
        param_map = dict(raw_model.named_parameters())
        for k, v in raw_model.state_dict().items():
            p = param_map.get(k)
            keep_fp32 = (p is not None and _keep_fp32_v05(k, p)) or (v.ndim < 2)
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
                "clip_stats": clip_stats,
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
    model = KairosV05LM(cfg)
    model.load_state_dict(obj["state_dict"], strict=True)
    model = model.to(device="cuda", dtype=torch.bfloat16).eval()
    for n, p in model.named_parameters():
        if _keep_fp32_v05(n, p):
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
    fs_kv_pre_raw = evaluate_bpe_fewshot_unadapted_kv(
        model, val_mm, cues, (1024, 4096, 8192, 16384), 16, 128, 3, "cuda", demo_position="prefix"
    )
    fs_kv_suf_raw = evaluate_bpe_fewshot_unadapted_kv(
        model, val_mm, cues, (1024, 4096, 8192, 16384), 16, 128, 3, "cuda", demo_position="suffix"
    )

    yarn_dual: Dict[str, Any] = {}
    if cfg.arch == "rope_gqa_v05":
        for ym_tag, ym_flag in (("yarn_msT", True), ("yarn_msF", False)):
            model.set_vault_mscale(True, orig_max_len=1024, yarn_apply_mscale=ym_flag)
            hor_y = {
                f"T{T_ext}": eval_per_position_lm_loss(model, val_mm, seq_len=T_ext, batch_size=bs, n_seqs=ns, device="cuda")
                for T_ext, ns, bs in [(4096, 128, 4), (8192, 64, 2), (16384, 32, 1)]
            }
            yarn_dual[ym_tag] = {
                "horizon_4k_8k_16k": hor_y,
                "doc16k_n64": eval_single_doc_16k(model, docs16k, device="cuda"),
                "d2_audit": evaluate_d2_shadow_vault_and_mask2k(model, docs16k, mask_bundle, device="cuda"),
                "d1a_counterfactual": evaluate_d1a_calibrated(model, docs16k, cf_suite, device="cuda"),
                "fewshot3_kv_prefix": evaluate_bpe_fewshot_unadapted_kv(
                    model, val_mm, cues, (4096, 8192, 16384), 16, 128, 3, "cuda", demo_position="prefix"
                ),
                "fewshot3_kv_suffix": evaluate_bpe_fewshot_unadapted_kv(
                    model, val_mm, cues, (4096, 8192, 16384), 16, 128, 3, "cuda", demo_position="suffix"
                ),
            }
        model.set_vault_mscale(False, orig_max_len=1024, yarn_apply_mscale=True)

    # 12-Layer X-Ray on mixed FW + Python probe
    rng_x = np.random.default_rng(777)
    x_fw = np.stack([val_mm[s : s + 512] for s in rng_x.integers(0, len(val_mm) - 514, size=8)])
    x_py = np.stack([code_mm[s : s + 512] for s in rng_x.integers(0, len(code_mm) - 514, size=8)])
    x_probe = torch.from_numpy(np.concatenate([x_fw, x_py], axis=0).astype(np.int64)).cuda()
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        _, _, diags = model(x_probe, return_diagnostics=True)
    xray: Dict[str, Any] = {}
    for li, d in enumerate(diags or []):
        for k, v in d.items():
            xray[f"L{li}_{k}"] = round(float(v.item()), 4)

    # Zero-retrain causal knockouts on Kairos v0.5 arms (Q_0,1 Pure-NoPE vs Q_2,3 Dual-Rate Chronicle)
    knockouts: Dict[str, Any] = {}
    if cfg.arch == "kairos_v05":
        cf_ko_suite = build_clean_counterfactual_suite(docs16k, enc, horizons=(1024, 4096, 16384), n_pairs=64)
        for ko_lbl, muted in (("mute_chron_q23", [2, 3]), ("mute_nope_q01", [0, 1])):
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

    total_sec = round(time.time() - t_total0, 2)
    out = {
        "arm": arm,
        "spec": spec,
        "seed": seed,
        "steps": steps,
        "python_mix_frac": python_mix_frac,
        "params": int(obj["params"]),
        "d_ff_per_layer": list(cfg.d_ff_per_layer),
        "serving_state_b32_64k": model.serving_memory_bytes(batch_size=32, seq_len=65536, ring_window=2048),
        "nan_steps": nan_steps,
        "clip_stats": clip_stats,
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
        "d2_audit_raw": d2_raw,
        "d1a_counterfactual_raw": d1a_raw,
        "fewshot3_kv_raw": fs_kv_pre_raw,
        "fewshot3_kv_suffix_raw": fs_kv_suf_raw,
        "yarn_dual": yarn_dual,
        "xray": xray,
        "knockouts": knockouts,
    }
    res_dir = Path("/vol/kairos_v05_124m/results")
    res_dir.mkdir(parents=True, exist_ok=True)
    (res_dir / f"{arm}{mix_tag}_{steps}steps_s{seed}.json").write_text(json.dumps(out, indent=2))
    out_vol.commit()

    nv_dm = d2_raw["d2a_mass"]["buckets"]["all_target"]["nonvault_mean_dist_mass"]
    tr2k_all = d2_raw["d2b_losses"]["all_target"]["paired_deltas"]["truncate_2k_minus_intact"]["mean"]
    swa_all = d2_raw["d2b_losses"]["all_target"]["paired_deltas"]["true_swa_nonvault_minus_intact"]["mean"]
    raw_both16 = d1a_raw["T16384"]["raw_both_way_acc"]
    dcf16 = d1a_raw["T16384"]["delta_cf_doc_clustered"]["mean"]
    kvp16 = fs_kv_pre_raw["T16384_overwritten_acc"]
    kvp16_st = fs_kv_pre_raw["T16384_overwritten_stale_err"]
    kvs16 = fs_kv_suf_raw["T16384_overwritten_acc"]
    kvs16_st = fs_kv_suf_raw["T16384_overwritten_stale_err"]
    print(
        f"=== DONE {arm}@{steps} ({total_sec:.0f}s, ~${out['est_usd']:.2f}) | tok/s={tps_1k/1e3:.1f}k/{tps_4k/1e3:.1f}k | "
        f"FW5M={fw5m['nll_nats']:.4f} | WT103={wt['ppl']:.2f} | LAM={lam['acc']:.4f}/{lam['ppl']:.2f} | "
        f"Py={py_res['code_all_nll']:.4f} (ind12={py_res['code_first_tok_indent12_nll']:.4f}) | "
        f"16kQ4={doc16k_raw['quarter_means_nats'][3]:.4f} | nvDM={nv_dm:.4f} | tr2k={tr2k_all:+.4f} | trueSWA={swa_all:+.5f} | "
        f"D1a16k(rawB={raw_both16:.3f}, dCF={dcf16:+.2f}) | "
        f"KV16k-pre={kvp16:.3f}(st={kvp16_st:.3f}) | KV16k-suf={kvs16:.3f}(st={kvs16_st:.3f}) ===",
        flush=True,
    )
    return out


@app.local_entrypoint()
def main(
    arms: str = "v05_124m_base:7630:0,v05_124m_dconsult:7630:0,v05_124m_tdiff:7630:0,v05_124m_cft:7630:0",
    steps: int = 7630,
    seed: int = 0,
    python_mix_frac: float = 0.15,
    lr_muon: float = 0.015,
    lr_adam: float = 6e-4,
    out: str = "results/p0_v05_124m_killgate_seed0.json",
) -> None:
    out_path = Path(_REPO_DIR) / out
    out_path.parent.mkdir(parents=True, exist_ok=True)

    raw_specs = [a.strip() for a in arms.split(",") if a.strip()]
    arm_specs: List[Tuple[str, int, int]] = []
    for spec in raw_specs:
        parts = [p.strip() for p in spec.split(":")]
        if len(parts) == 3:
            arm_specs.append((parts[0], int(parts[1]), int(parts[2])))
        elif len(parts) == 2:
            arm_specs.append((parts[0], int(parts[1]), seed))
        else:
            arm_specs.append((parts[0], steps, seed))

    futs = [
        train_and_audit_v05_124m_arm.spawn(
            arm=aname,
            seed=aseed,
            steps=asteps,
            python_mix_frac=python_mix_frac,
            lr_muon=lr_muon,
            lr_adam=lr_adam,
        )
        for aname, asteps, aseed in arm_specs
    ]
    results = [f.get() for f in futs]
    total_usd = round(sum(r["est_usd"] for r in results), 3)
    payload = {
        "mode": "p0_v05_124m_killgate",
        "seed": seed,
        "steps": steps,
        "lr_muon": lr_muon,
        "lr_adam": lr_adam,
        "arm_specs": [{"arm": a, "steps": s, "seed": sd} for a, s, sd in arm_specs],
        "python_mix_frac": python_mix_frac,
        "total_est_usd": total_usd,
        "runs": results,
    }
    out_path.write_text(json.dumps(payload, indent=2))
    print(f"Saved Kairos v0.5 124M Kill-Gate results -> {out_path} (total est ${total_usd:.2f})")
