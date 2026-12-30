# `kairos-lm`

**Event-Clock (`Kairos`) Role-Split Language Models — Depth-Gated Pure-NoPE + Zero-RoPE Chronicle Vaults, `GQA-TDIFF`, & Lossless `13.3×–23.5×` Ring-Evictable Deep-Floored Attention**

**Author:** Peter Wei (`peterwei.org`)  
**Pre-Registrations & Audited Results:**
- **Phase-0 `124M` MHA (`v0.1` → `v0.4.2` + Area-Chair Truth Serum):** [`PREREG_P0.md`](PREREG_P0.md) · [`results/SUMMARY_P0.md`](results/SUMMARY_P0.md) · [`results/SUMMARY_P0_v02.md`](results/SUMMARY_P0_v02.md) · [`results/SUMMARY_P0_v03.md`](results/SUMMARY_P0_v03.md) · [`results/SUMMARY_P0_v04.md`](results/SUMMARY_P0_v04.md) · **[`results/SUMMARY_P0_TRUTH_SERUM.md`](results/SUMMARY_P0_TRUTH_SERUM.md)**
- **Promoted `Kairos v0.5` (`4:1` Shared-K GQA + `GQA-TDIFF` + `Muon-Kairos` + WSD) & `350M / 1.22B 64k` H100 Proof:** [`PREREG_P0_v05_124M.md`](PREREG_P0_v05_124M.md) · **[`results/SUMMARY_P0_v05_124M.md`](results/SUMMARY_P0_v05_124M.md)** · **[`results/SUMMARY_V05_SMOKE.md`](results/SUMMARY_V05_SMOKE.md)**

**Built From Verified 2026 Open-Science Foundations (MIT License):**
- [`state-gated-rope`](https://github.com/metanoetes/state-gated-rope) (`v0.6.13`) — 1D Event-Clock Role-Split Q/K Attention (`22.6B` LM tokens), 14-bit Dekker tail, `D1a` calibrated counterfactuals, `D2a/D2b` shadow-vault audit, `OLMo-2-1B` RoPE lock-in proof
- [`helical-mrope`](https://github.com/metanoetes/helical-mrope) (`v2.1.3`) — 2D+T video event-clock indexing & decay-free zero-mask physical KV eviction (`52` public checkpoints on Hugging Face)
- [`gauge-sequence-models`](https://github.com/metanoetes/gauge-sequence-models) (`v1.1.3`) — Unified non-Abelian $SO(3)\oplus 1$ moving-frame conjugation (`Gauge-RoPE` + `Gauge-GDN` inside unmodified FA3 & FLA)

## Headline Audited H100 Results (`Seed 0`, `85%` FineWeb-Edu + `15%` Python, `0` NaNs)

1. **`Kairos v0.4.2` Truth-Serum Closure ([`SUMMARY_P0_TRUTH_SERUM.md`](results/SUMMARY_P0_TRUTH_SERUM.md)):**
   - Crushes the matched Gemma-3 head-split control (`headwise_swa512_nope_canon_v0`, identical `500M` tok & `Canon-B+B2`) across **4/4 axes** while running **`7.2%` faster** in a single unmodified FA3 call: `FineWeb 5M 3.4526` vs. `3.4767`, `Python All 1.5852` vs. `1.6109`, `16k Q4 3.3280` vs. `3.3585`, `D1a 16k +8.12` (`98.4%` raw) vs. `+6.31`, and `KV 16k` prefix `12.5%` vs. `0.8%`.
   - Beats a `+20%` extra wall-clock `RoPE+SSMax+12h-Canon` baseline (`1,780s` vs. `1,490s`) decisively past `1k` under both YaRN variants: `16k Q4 3.3280` RAW vs. `3.5662` best YaRN, `D1a 16k +8.12` (`98.4%` raw) vs. `+0.77` (`27.3%`), and `18.02 GB` lossless ring KV (`trueSWA = +0.00010` nats) vs. `77.31 GB`.
2. **Promoted `Kairos v0.5` `GQA-TDIFF` (`12:3` GQA + `Muon-Kairos` + WSD; [`SUMMARY_P0_v05_124M.md`](results/SUMMARY_P0_v05_124M.md)):**
   - **`D1a 16k = +9.62` nats (`99.2%` raw / `100.0%` calN)**, **`Python All = 1.5835` (`ind8 = 2.7089`, `ind12 = 2.7915`)**, **`16k Q4 = 3.3313`**, **`dbig = +0.4006` (`2.573` NLL)**, **`trueSWA(W=2048) = -0.00014` nats**, cutting serving KV **`13.3×–23.5×` vs. MHA** (`5.81 GB` BF16 / `3.29 GB` Hybrid `124 FP8 + 4 BF16` at `B=32, 64k`) at `396.3k / 326.6k / 208.2k` tok/s.
3. **Live `350M` & `1.22B` (`16:4` GQA, `64k`) H100 Scaling Proof ([`SUMMARY_V05_SMOKE.md`](results/SUMMARY_V05_SMOKE.md)):**
   - Pure-`fp32` Triton GQA fwd/bwd parity `< 1.8e-5` across `124M / 350M / 1.2B`; fused `124 FP8 E4M3 + 4 BF16` Vault cosine `0.999227` vs. full `BF16` at `64k` (vs. `0.897` naive all-FP8).
   - **`350M` (`24L, d=1024, 16:4` GQA, `T=4096`) compiled `Muon-Kairos`:** `93.6k tok/s` full step on `1× H100` (`24.23 GB` VRAM, `~20.8 H100-hrs` per `7B`-token Chinchilla run).
   - **`1.22B` (`24L, d=2048, 16:4` GQA, `KV=65,536`) `CUDAGraph` `T=1` Split-K Decode:** `BF16` runs **`1.21×` faster and `3.47×` less VRAM** than matched `16:4` GQA RoPE at `B=16` (`14.49 GB` vs. `50.34 GB`); Hybrid `124 FP8 + 4 BF16` Vault cuts VRAM **`5.49×` (`9.17 GB` at `B=16`)** and scales to **`B=64` (`4.19M` live tokens, `1,645 tok/s`, `29.67 GB`)** where `16:4` GQA RoPE OOMs at `B=32`.

## Why `kairos-lm`?

Ancient Greek separates **χρόνος** (*chronos*, uniform wall-clock ticks) from **καιρός** (*kairos*, decisive event-driven time). `kairos-lm` synthesizes our 2026 findings into a single unmodified-FlashAttention `4:1` GQA scaling architecture:

1. **Deep-Floored Role-Split Event Clocks (Fixing `v0.6.7` Shadow Vaults):** Hard zero clock floor ($\varepsilon_0 \equiv 0$) on shared Zero-RoPE Vault KV Group 0 (`Q_0, Q_1` Pure-NoPE + `Q_2, Q_3` Dual-Rate B1 Torque-EMA Chronicle + `GQA-TDIFF` subtraction) paired with guaranteed positive floors on non-vault Discourse/Ruler KV groups across every layer, making `W=2048` ring eviction lossless (`-0.00014` nats at `16k`).
2. **Zero-Overhead Stabilization & Precision Hygiene:** Per-head `QK-RMSNorm`, query-dependent output consult gating, Pure-NoPE-only `SSMax`, norm-aware logit clipping (`tau_clip=80`), and 14-bit Dekker double-`bf16` tails preserved under Hybrid `124 FP8 + 4 BF16` Vault KV quantization.
3. **Subspace-Pure `Muon-Kairos` + WSD:** Applies Newton-Schulz orthogonalized Muon strictly to dense 2D projections while keeping clocks, convs, norms, gates, and embeddings in fused AdamW.

## Quickstart

```bash
# 1. Run $0 local pre-flight test suite (causality, WGMMA alignment, param parity, Dekker, GQA v0.5, floors)
PYTHONPATH=. pytest -v tests/

# 2. Live 124M / 350M / 1.2B H100 pre-flight smoke (~$0.51 on 1x H100)
modal run modal_v05_smoke.py

# 3. 124M (12:3 GQA) 4-arm kill-gate runner
modal run modal_v05_124m.py --arms v05_124m_tdiff
```

## License

MIT License — see [`LICENSE`](LICENSE).
