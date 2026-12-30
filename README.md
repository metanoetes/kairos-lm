# `kairos-lm`

**Event-Clock (`Kairos`) Role-Split Language Models — Depth-Gated Pure-NoPE + Zero-RoPE Chronicle Vaults, `GQA-TDIFF`, & Lossless `13.3×–23.5×` Ring-Evictable Deep-Floored Attention**

**Author:** Peter Wei (`peterwei.org`)  
**Pre-Registrations & Audited Results:**
- **Phase-0 `124M` MHA (`v0.1` → `v0.4.2` + Area-Chair Truth Serum):** [`PREREG_P0.md`](PREREG_P0.md) · [`results/SUMMARY_P0.md`](results/SUMMARY_P0.md) · [`results/SUMMARY_P0_v02.md`](results/SUMMARY_P0_v02.md) · [`results/SUMMARY_P0_v03.md`](results/SUMMARY_P0_v03.md) · [`results/SUMMARY_P0_v04.md`](results/SUMMARY_P0_v04.md) · **[`results/SUMMARY_P0_TRUTH_SERUM.md`](results/SUMMARY_P0_TRUTH_SERUM.md)**
- **Promoted `Kairos v0.5.1` (`4:1` Shared-K GQA + `GQA-TDIFF` + `Muon-Kairos` + WSD) & `350M / 1.22B 64k` H100 Proof:** [`PREREG_P0_v05_124M.md`](PREREG_P0_v05_124M.md) · **[`results/SUMMARY_P0_v05_124M.md`](results/SUMMARY_P0_v05_124M.md)** · **[`results/SUMMARY_V05_SMOKE.md`](results/SUMMARY_V05_SMOKE.md)** · [`GRANT_PACKET_V05.md`](GRANT_PACKET_V05.md)

**Built From Verified 2026 Open-Science Foundations (MIT License):**
- [`state-gated-rope`](https://github.com/metanoetes/state-gated-rope) (`v0.6.13`) — 1D Event-Clock Role-Split Q/K Attention (`22.6B` LM tokens), 14-bit Dekker tail, `D1a` calibrated counterfactuals, `D2a/D2b` shadow-vault audit, `OLMo-2-1B` RoPE lock-in proof
- [`helical-mrope`](https://github.com/metanoetes/helical-mrope) (`v2.1.3`) — 2D+T video event-clock indexing & decay-free zero-mask physical KV eviction (`52` public checkpoints on Hugging Face)
- [`gauge-sequence-models`](https://github.com/metanoetes/gauge-sequence-models) (`v1.1.3`) — Unified non-Abelian $SO(3)\oplus 1$ moving-frame conjugation (`Gauge-RoPE` + `Gauge-GDN` inside unmodified FA3 & FLA)

## Headline Audited H100 Results (`Seed 0`, `85%` FineWeb-Edu + `15%` Python, `0` NaNs)

1. **`Kairos v0.4.2` Truth-Serum Closure ([`SUMMARY_P0_TRUTH_SERUM.md`](results/SUMMARY_P0_TRUTH_SERUM.md)):**
   - Crushes the matched Gemma-3 head-split control (`headwise_swa512_nope_canon_v0`, identical `500M` tok & `Canon-B+B2`) across **4/4 axes** while running **`7.2%` faster** in a single unmodified FA3 call: `FineWeb 5M 3.4526` vs. `3.4767`, `Python All 1.5852` vs. `1.6109`, `16k Q4 3.3280` vs. `3.3585`, `D1a 16k +8.12` (`98.4%` raw) vs. `+6.31`, and `KV 16k` prefix `12.5%` vs. `0.8%`.
   - Beats a `+20%` extra wall-clock `RoPE+SSMax+12h-Canon` baseline (`1,780s` vs. `1,490s`) decisively past `1k` under both YaRN variants: `16k Q4 3.3280` RAW vs. `3.5662` best YaRN, `D1a 16k +8.12` (`98.4%` raw) vs. `+0.77` (`27.3%`), and `18.02 GB` lossless ring KV (`trueSWA = +0.00010` nats) vs. `77.31 GB`.
2. **Promoted `Kairos v0.5` `GQA-TDIFF` (`12:3` GQA + `Muon-Kairos` + WSD vs. Matched `12:3` `RoPE GQA + Muon` Control; [`SUMMARY_P0_v05_124M.md`](results/SUMMARY_P0_v05_124M.md)):**
   - **Crushes matched `12:3` `v05_124m_rope_gqa` (`Muon-Kairos` + `SSMax` + `V_0` + Qiu `consult_gate` + WSD, identical `500M` tok & `123.26M` params):** **`FineWeb 5M 3.4615`** vs. `3.4929` (**`-0.0314` nats**), **`WikiText-103 59.19`** vs. `60.44`, **`Python All 1.5835`** (`ind8 = 2.7089`, `ind12 = 2.7915`) vs. `1.6205` (**`-0.0370` nats**, all-time Kairos record!), **`16k Q4 3.3313` RAW** vs. `3.6735` RAW / `3.7347` YaRN `msT` (**`-0.342` nats**), **`D2b tr2k +0.060`** vs. `-0.229`, **`D1a 16k +9.62` (`99.2%` raw / `100.0%` calN)** vs. `+0.13` (`3.9%` best YaRN), **`KV 16k` Suffix `14.8%`** vs. `8.6%` (`+72%`), and **`trueSWA(W=2048) = -0.00014` nats** (lossless) vs. `-0.15709`, while cutting serving KV **`3.33×–5.87×` vs. `12:3` GQA RoPE (`13.3×–23.5×` vs. MHA)** (`5.81 GB` BF16 / `3.29 GB` Hybrid FP8 at `B=32, 64k`) at `396.3k / 326.6k / 208.2k` tok/s.
3. **Live `350M` & `1.22B` (`16:4` GQA, `64k`) H100 `Kairos-Serve v0.5.1` Proof ([`SUMMARY_V05_SMOKE.md`](results/SUMMARY_V05_SMOKE.md)):**
   - Pure-`fp32` Triton GQA fwd/bwd parity `< 1.8e-5` across `124M / 350M / 1.2B`; fused 128B-aligned `124 FP8 E4M3 + 4 BF16` Vault cosine **`0.999238`** vs. full `BF16` at `64k` (vs. `0.897` naive all-FP8).
   - **`350M` (`24L, d=1024, 16:4` GQA, `T=4096`) compiled `Muon-Kairos` (`gqa_tdiff`):** **`124.5k tok/s` (`fwd+bwd`, `92.3%` of RoPE) / `99.3k tok/s` (`full_step`, `91.8%` of RoPE)** on `1× H100` (`24.21 GB` vs. `25.01 GB` RoPE → **`~19.6 H100-hrs` per `7B`-token Chinchilla run**).
   - **`1.22B` (`24L, d=2048, 16:4` GQA, `KV=65,536`) Symmetric Compiled Split-K `CUDAGraph` `T=1` Decode:**
     - `B=16, 64k` (`BF16`): **`8.370 ms/step` (`1,912 tok/s`, `14.49 GB`)** vs. `16:4` GQA RoPE **`18.564 ms/step` (`862 tok/s`, `50.34 GB`)** → **`2.22×` faster at `3.47×` less VRAM**.
     - `B=32, 64k` (`BF16`): **`12.464 ms/step` (`2,567 tok/s`, `26.64 GB`)** → **`2.98×` higher throughput** than RoPE's max `B=16` (where RoPE OOMs `80 GB`), with `1.49×` lower latency at `2×` batch.
     - `124 FP8 + 4 BF16` Vault: **`9.25 GB` at `B=16, 64k`** (`8.699 ms`, **`2.13×` faster & `5.44×` less VRAM** — fits on a `12 GB` GPU!) and scales to **`B=64, 64k` (`4.19M` live tokens, `3,025.6 tok/s`, `30.01 GB`, `50 GB` still free = `3.51×` max H100 throughput)**.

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
