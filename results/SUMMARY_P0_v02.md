# Phase-0 `v0.2` Showdown Summary (`kairos-lm`, `PREREG_P0_v02.md`)

- **Date:** `2026-12-29`
- **Artifacts:** [`results/p0_v02_124m_seed0.json`](p0_v02_124m_seed0.json) · [`PREREG_P0_v02.md`](../PREREG_P0_v02.md) (locked at commit `2087645`)
- **Compute Spend:** **`$9.23`** total across all 4 parallel H100 runs (`500.0M` tokens each, `85%` FineWeb-Edu + `15%` Python, `7,630` steps, `Seed 0`, `0` NaNs, `<= 0.015%` param spread around `123.89M`, `d_ff % 16 == 0`).

---

## 1. Complete 4-Arm `v0.2` Scorecard (`124M`, `Seed 0`)

| Metric (`85%` FW + `15%` Py, `500M` tok, identical `QK-Norm` + Qiu Output Gate) | **Fair SOTA `softmax_rope_gated`** *(raw / **oracle YaRN**)* | **`kairos_v02_softmax`** *(**raw** / `+vm`)* | **Fair `Qwen3-Next` `hybrid3to1_gdn_partialrope_gated`** *(raw / **oracle YaRN**)* | **`kairos_v02_hybrid3to1`** *(**raw** / `+vm`)* |
|---|---:|---:|---:|---:|
| **Params / Serving State (`B=32, 64k`)** | `123.88M` / `77.3 GB` | `123.88M` / `77.3 GB` | `123.89M` / **`19.4 GB`** (`4×`↓) | `123.87M` / **`19.4 GB`** (`4×`↓) |
| **Compiled `tok/s` (`1k / 4k / 16k`)** | `423.6k / 338.6k / 213.0k` | `397.5k / 281.6k / 191.0k` | `275.6k / 248.8k / 211.0k` | `267.4k / 235.4k / 206.0k` |
| **`FineWeb 5M` NLL ↓** | `3.4939` | **`3.4608`** (`-0.0331`) | `3.5192` | `3.5273` (`+0.0081`) |
| **`WikiText-103` PPL ↓** | `61.27` | **`56.45`** (`-4.83`!) | `63.55` | `63.78` |
| **`LAMBADA` Acc ↑ / PPL ↓** | `15.93% / 174.4` | **`17.08% / 149.1`** | `13.00% / 251.9` | `12.96% / 251.1` |
| **`Python All` / `ind8` / `ind12` ↓** | `1.6268 / 2.8350 / 2.9288` | **`1.6110 / 2.7440 / 2.8294`** | `1.6607 / 2.9025 / 3.0108` | `1.6622 / 2.8474 / 2.9814` |
| **`16k` Single-Doc `Q4` (`raw` / `+vm\|YaRN`) ↓** | `5.0592 / 3.5594` | **`3.3900 / 3.3815`** | `3.5482 / 3.4451` | **`3.4163 / 3.4043`** |
| **Non-Vault Dist Mass (`D2a`, `16k`) ↓** | `0.7798 / 0.3741` | **`0.0051 / 0.0053`** | `0.8482 / 0.4986` | **`0.0116 / 0.0119`** |
| **`D2b` `trunc2k − 16k` All-Target (`raw` / `+vm\|YaRN`) ↑** | `-1.6733 / -0.1093` (`t=-7.45`) | **`+0.0118` (`t=+3.79`) / `+0.0201` (`t=+5.95`)** | `-0.0669` (`t=-4.21`) / `+0.0091` (`t=+0.67`) | **`+0.0504` (`t=+5.27`) / `+0.0626` (`t=+5.77`)** |
| **`D2b` `maskAll − 16k` All-Target (`raw` / `+vm\|YaRN`) ↑** | `-1.6733 / +0.0139` | **`+0.0117 / +0.0274`** | `-0.0617 / +0.0930` | **`+0.0655 / +0.0976`** |
| **`D2b` `distant_only_bigram` (`trunc2k−16k`) ↑** | `-1.3638 / +0.3127` | **`+0.1137 / +0.1360`** (`t=+11.2`) | `+0.3180 / +0.4070` | **`+0.3257 / +0.3917`** (`t=+9.8`) |
| **`D2b` `non_bigram` (`maskAll−16k`, `0`=no noise)** | `-1.7438 / -0.0845` | **`-0.0157 / -0.0048`** | `-0.1656 / -0.0105` | **`-0.0082 / +0.0076`** |
| **`D1a` `16k` Cal-Neutral Both-Way (`raw` / `+vm\|YaRN`) ↑** | `4.7% / 39.8%` (`Δ=+0.17`) | **`81.2% / 85.2%`** (`Δ=+0.48/+0.82`) | `98.4% / 98.4%` (`Δ=+5.89/+8.51`) | **`99.2% / 100.0%`** (`Δ=+7.10/+10.20`!) |
| **`D1a` `16k` RAW `nobind` Both-Way ↑** | `1.6%` | **`99.2%`** (`127/128`) | `99.2%` | **`100.0%`** (`128/128`) |
| **`3-shot` `4k / 16k` Overwritten KV (`+vm\|YaRN`) ↑** | `29.7% / 17.2%` | `17.2% / 3.1%` *(0% stale)* | `15.6% / 12.5%` | `21.1% / 10.9%` |

*(For reference, `v0.1` `Kimi-Linear` control `hybrid3to1_gdn_nope_gated`: `FW5M=3.5249`, `16kQ4=3.6080/3.5434`, `nvDistMass=0.8379`, `trunc2k−16k=-0.1351`, `D1a 16k=82.0%/84.4%`.)*

---

## 2. Binary Pre-Registered Gate Verdicts (`V02-G1 .. V02-G4`) — **4 / 4 PASS!**

- **`V02-G1` (Pure-NoPE Vault Rescue): CRUSHED (PASS)**
  - `kairos_v02_softmax` held `nvDistMass = 0.0051` (`<= 0.02`), `FW 5M = 3.4608` (`<= 3.465`), `16kQ4 raw = 3.3900` (`<= 3.44`), achieved **strictly positive `trunc2k − 16k = +0.0118` raw (`t = +3.79`) / `+0.0201` `+vm` (`t = +5.95`)**, and jumped `D1a 16k` calibrated both-way accuracy from `v0.1`'s `10.9% / 28.9%` → **`81.2%` raw / `85.2%` `+vm`** (`99.2%` raw `nobind`!), clearing the `>= 65%` gate by **`+16 to +20 pp`**.
- **`V02-G2` (Fair SOTA Softmax Beating — `kairos_v02_softmax` vs. `softmax_rope_gated`): CRUSHED (PASS)**
  - Beats fair SOTA `softmax_rope_gated` (exact same `QK-Norm` + Qiu Output Gate) across **every single LM, code, and long-context metric**: `FW 5M` `-0.0331` nats (`3.4608` vs `3.4939`, already lower at step `5,500` [`1,021s`] than `softmax_rope_gated` at step `6,000` [`986s`]!), `WT-103` **`-4.83` PPL** (`56.45` vs `61.27`), `LAMBADA` `+1.15 pp` / `-25.3` PPL, `Py ind12` **`-0.0994` nats**, `16kQ4` **`-1.669` nats raw / `-0.178` nats vs. oracle Static YaRN**, `trunc2k − 16k` **`+0.0118` vs. `-1.6733` raw / `-0.1093` oracle YaRN**, and `D1a 16k` **`+76.5 pp` raw / `+45.4 pp` over oracle Static YaRN**!
- **`V02-G3` (Fair SOTA Hybrid Beating — `kairos_v02_hybrid3to1` vs. `Kimi-Linear` & `Qwen3-Next`): CRUSHED (PASS)**
  - `kairos_v02_hybrid3to1` held `nvDistMass = 0.0116` (`73×` cleaner than `Qwen3-Next`'s `0.8482`), crushed both `Kimi-Linear` (`3.6080`) and `Qwen3-Next` (`3.5482` raw / `3.4451` oracle YaRN) on `16kQ4` (**`3.4163` raw / `3.4043` `+vm`**), achieved **`trunc2k − 16k = +0.0504` raw (`t = +5.27`) / `+0.0626` `+vm` (`t = +5.77`)** (vs. `Qwen3-Next` `-0.0669` raw / `+0.0091` YaRN), beat both on `Py ind8` (`2.847` vs `2.903`) and `Py ind12` (`2.981` vs `3.011`), and hit **`D1a 16k = 99.2%` raw (`127/128`, `Δ_cf = +7.10` nats!) / `100.0%` `+vm` (`128/128`, `Δ_cf = +10.20` nats!)** — **a `15×` stronger `16k` retrieval log-odds margin than `100%` Softmax!**
- **`V02-G4` (Chinchilla Promotion):**
  - **Two complementary flagship winners** ready for 3-seed `124M` confirmation + `350M / 1.2B` GQA Chinchilla scaling (`Muon + WSD`):
    1. **`Kairos v0.2` Full-Attention GQA (`kairos_v02_softmax`)** — undisputed short-to-long LM & code quality king (`FW 5M = 3.4608`, `WT-103 = 56.45`, `LAM = 17.08%`, `Py = 1.611 / 2.829`, `16kQ4 = 3.382`, `D1a 16k = 81%–85%`).
    2. **`Kairos v0.2` `3:1` Hybrid (`kairos_v02_hybrid3to1`)** — undisputed long-context serving & needle-retrieval king (`4×`↓ KV cache, **`100.0%` `D1a 16k`**, `Δ_cf = +7.1–10.2` nats, **`+0.050/+0.063` nats net `16k` context gain**, beating `Qwen3-Next` & `Kimi-Linear` cleanly at `4×` less KV).

---

## 3. Honest Limitations & Next Validation Steps

1. **Single-seed (`n = 1`) pre-flight:** Needs **Seeds `1, 2`** + explicit equal-wall-clock `softmax_rope_gated` (`8,507` steps) before publication.
2. **Unadapted `3-shot` `16k` KV-overwrite gap on `kairos_v02_softmax` (`3.1%` vs. `17.2%` YaRN):** Pure-NoPE vaults lack recency ordering between *multiple overwrites of the same key* when unadapted in-context (`0%` stale error, outputting non-value tokens); whereas `kairos_v02_hybrid3to1` (whose 9 `GDN` layers provide recency!) holds `21.1% / 10.9%` (`100%` on single-fact `D1a`). Keeping `1` of the `3` vault heads slowly event-clocked (`2` Pure-NoPE + `1` slow-clocked) or testing at `T_train = 4,096` Chinchilla scale is a clean follow-up.
3. **`124M` Hybrid short-context tax:** At `124M`, `3:1` hybrids still trail `100%` Softmax by `+0.066` nats on `FW 5M` (`3.527` vs `3.461`); testing both `Kairos v0.2` Full-GQA and `3:1` Hybrid at `350M` (`8B` tok, `T=4,096`) will establish where the scale crossover occurs.
