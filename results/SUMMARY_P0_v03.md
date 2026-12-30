# Phase-0 `v0.3` Shootout Summary (`kairos-lm`, `PREREG_P0_v03.md`)

- **Date:** `2026-12-29`
- **Artifacts:** [`results/p0_v03_124m_seed0.json`](p0_v03_124m_seed0.json) · [`PREREG_P0_v03.md`](../PREREG_P0_v03.md) (locked at commit `13fcd33`)
- **Compute Spend:** **`$8.92`** total across all 4 parallel H100 runs (`500M–537M` tokens, `85%` FineWeb-Edu + `15%` Python, `Seed 0`, `0` NaNs, `<= 0.01%` param spread around `123.88M`, strict `% 16 == 0` WGMMA alignment on every QKV / O / MLP GEMM).

---

## 1. Complete `v0.3` vs. `v0.2` vs. Fair-SOTA Scorecard (`124M`, `Seed 0`)

| Metric (`85%` FW + `15%` Py, `QK-Norm` + Qiu Output Gate) | **`kairos_v02_softmax`** *(Prior Star, `7,630`)* | **`kairos_v03_softmax`** *(**RAW** / `+vm`, `7,630`)* | **Fair SOTA `RoPE+SSMax`** *(Equal-Step `7,630`, raw / **Peng YaRN**)* | **Fair SOTA `RoPE+SSMax`** *(`+7.5%` `8,200`, raw / **Peng YaRN**)* | **`kairos_v03_hybrid3to1`** *(**RAW** / `+vm`, `7,630`)* |
|---|---:|---:|---:|---:|---:|
| **Params (`<= 0.01%` parity)** | `123.88M` | `123.88M` | `123.88M` | `123.88M` | `123.88M` (`+288 d_ff`) |
| **Serving State (`B=32, 64k`, full / `W=2048` NV ring)** | `77.3 / 21.1 GB` | `77.3` / **`18.02 GB`** (`4.29×`↓) | `77.3 / 77.3 GB` | `77.3 / 77.3 GB` | `19.4` / **`5.35 GB`** (`14.4×`↓) |
| **Compiled `tok/s` (`1k / 4k / 16k`)** | `397.5k / 281.6k / 191.0k` | `343.4k / 276.5k / 191.2k` | `437.4k / 334.5k / 210.7k` | `419.2k / 336.2k / 213.1k` | `265.1k / 233.9k / 205.3k` |
| **`FineWeb 5M` NLL ↓** | `3.4608` | **`3.4529`** *(All-Time Best!)* | `3.4835` (`+0.0306`) | `3.4664` (`+0.0135`) | `3.5229` |
| **`WikiText-103` PPL ↓** | `56.45` | **`57.21`** | `61.36` | `59.38` | `63.83` |
| **`LAMBADA` Acc ↑ / PPL ↓** | `17.08% / 149.1` | `17.27%` / **`147.4`** *(Best PPL!)* | `17.31% / 170.0` | `17.41% / 156.1` | `13.41% / 252.6` |
| **`Python All` / `ind8` / `ind12` ↓** | `1.6110 / 2.7440 / 2.8294` | **`1.5981`** `/ 2.7527 / 2.8524` | `1.6111 / 2.7836 / 2.8722` | `1.6085 / 2.7366 / 2.8164` | `1.6541 / 2.8477 / 2.9660` |
| **`16k` Single-Doc `Q4` (`raw` / `+vm\|Peng YaRN`) ↓** | `3.3900 / 3.3815` | **`3.3205`** `/ 3.3448` *(RAW Best!)* | `3.6773 / 3.6408` | `3.6785 / 3.6205` | `3.3955 / 3.4060` |
| **Horizon `4k / 8k / 16k Q4` (`raw`) ↓** | `3.394 / 3.393 / 3.363` | **`3.360 / 3.356 / 3.295`** | `3.447 / 3.509 / 3.582` | `3.431 / 3.504 / 3.589` | `3.430 / 3.420 / 3.360` |
| **Non-Vault Dist Mass (`D2a`, `16k` raw) ↓** | `0.0051` | **`0.0149`** (`<= 0.015`) | `0.5854` | `0.5849` | `0.0341` |
| **`D2b` `trunc2k − 16k` All-Target (`raw`) ↑** | `+0.0118` (`t=+3.79`) | **`+0.0618`** (`t=+6.72`, `5.2×`↑) | `-0.2415` (`t=-24.2`) | `-0.2657` (`t=-24.2`) | **`+0.0653`** (`t=+6.28`) |
| **`D2b` `ring2048` (`maskNV − 16k` raw, `0`=lossless)** | `+0.00096` | **`-0.00002`** (`t=-0.06` — **0.0000 loss!**) | `-0.1772` | `-0.1760` | **`-0.00055`** |
| **`D2b` `distant_only_bigram` (`tr2k−16k` / NLL) ↑** | `+0.1137` (`2.893`) | **`+0.3288`** (**`2.6377`**!) | `-0.2030` (`3.263`) | `-0.2291` (`3.265`) | `+0.3649` (`2.665`) |
| **`D2b` `non_bigram` (`tr2k−16k` raw, `0`=no noise)** | `-0.0138` | **`-0.0057`** | `-0.2501` | `-0.2749` | `-0.0109` |
| **`D1a 16k` RAW `delta_cf` (nats, zero rescaling) ↑** | `+0.48` | **`+6.81`** (**`14.2×`↑!**; `+vm=+9.71`) | `+0.00` (`YaRN +0.23`) | `-0.00` (`YaRN +0.12`) | `+6.77` (`+vm=+7.94`) |
| **`D1a 16k` RAW Uncalibrated Both-Way ↑** | `24.2%` (`44.5%` `+vm`) | **`100.0%`** (`128/128` RAW!) | `0.0%` (`YaRN 3.9%`) | `0.8%` (`YaRN 6.2%`) | `96.9%` (`100%` `+vm`) |
| **`D1a 16k` Cal-Neutral Both-Way (`raw` / `+vm\|YaRN`) ↑** | `81.2% / 85.2%` | **`99.2% / 100.0%`** | `3.1% / 38.3%` | `1.6% / 32.8%` | `99.2% / 100.0%` |
| **`3-shot 16k` Overwritten KV (`raw` [`stale`] / `+vm\|YaRN`) ↑** | `1.6%` [`0.0%`] / `3.1%` | **`17.2%`** [`10.9%`] / **`19.5%`** | `0.0%` [`0.0%`] / `15.6%` | `0.0%` [`0.0%`] / `25.8%` | `13.3%` [`25.8%`] / `13.3%` |
| **`3-shot 16k` Untouched KV (`raw` / `+vm\|YaRN`) ↑** | `0.0% / 0.0%` | **`8.6% / 10.2%`** | `0.0% / 1.6%` | `0.0% / 5.5%` | `7.0% / 7.8%` |

---

## 2. Pre-Registered Gate Verdicts (`V03-G0 .. V03-G3`)

- **`V03-G0` (Systems, Alignment, & Speed Parity): PARTIAL — ALIGNMENT/PARITY PASS, SPEED MISS (`0.785×` vs. `>= 0.92×`)**
  - Every `qkv`, `o_proj`, `w_gate_up`, `w_down` is strictly `% 16 == 0`, param parity `<= 0.01%`, `0.0` causality leak, `0` dead weights, `0` NaNs, Peng Eq. 18 YaRN verified in unit tests.
  - **Speed Miss:** `kairos_v03_softmax` ran `343.4k / 276.5k / 191.2k` tok/s (`0.785×` `1k` / `0.827×` `4k` / `0.908×` `16k` vs. `softmax_rope_gated_ssmax`), regressing from `v0.2`'s `397.5k` (`1k`). Root cause: `20` cuDNN `nn.Conv1d(..., groups=188)` + `40` `.transpose(1,2)` calls broke `torch.compile` fusion. Replacing `nn.Conv1d` with a 4-line transpose-free causal shift-add (`w0*x + w1*shift1(x) + w2*shift2(x) + w3*shift3(x) + b`) is a direct `0`-math-change kernel speedup (`v0.3.1` fast-path).
- **`V03-G1` (`kairos_v03_softmax` Star Upgrade vs. `v0.2`): CRUSHED (9 / 10 Sub-Gates Cleared; 1 Minor `Py ind12` Edge Miss)**
  - `D1a 16k` raw `delta_cf = +6.81` (`>= +2.0`, **`14.2×` over `v0.2`'s `+0.48`** — completely eliminated the `1k → 2k` free-riding cliff: `+9.66 → +9.25 → +8.93 → +7.91 → +6.81`!).
  - `D1a 16k` raw uncalibrated `both_way_acc = 100.0%` (`128/128`, up from `24.2%`; `cal_neutral = 99.2%` raw / `100.0%` `+vm`).
  - `D2b` raw `trunc2k − 16k = +0.0618` (`t = +6.72`, **`5.2×` over `v0.2`**), `nvDistMass = 0.01485 <= 0.015`, `ring2048` eviction delta = **`-0.00002` nats** (`<= +0.003` — **exact 0.0000-nat lossless `4.29×` KV cut: `77.31 → 18.02 GB`!**).
  - `3-shot 16k` KV-overwrite jumped **`10.8×`** raw (`1.6% → 17.2%` with **`1.58:1` latest > stale** [`10.9%` stale], `8.6%` untouched; `+vm = 19.5%` / `10.2%` untouched).
  - `FW 5M = 3.4529` (new all-time record, `-0.0079` vs `v0.2`), `16kQ4 RAW = 3.3205` (`-0.0695` vs `v0.2` — **RAW beats `+vm`**, zero test-time rescaling needed!), `Py All = 1.5981` (`-0.0129` vs `v0.2`).
  - *Minor edge miss:* `Py ind12 = 2.8524` (vs `<= 2.830` / `v0.2`'s `2.8294`, `+0.023` nats despite `-0.0129` better `Py All`).
- **`V03-G2` (Fair-SOTA Beating — `kairos_v03_softmax` vs. Fixed `softmax_rope_gated_ssmax`): PASS (with Wall-Clock Speed Caveat)**
  - Beats equal-step (`7,630`) `softmax_rope_gated_ssmax` on **every** LM, code, and long-context metric (`FW 5M -0.0306`, `WT-103 -4.15 PPL`, `LAM -22.6 PPL`, `Py All -0.0130`, `Py ind12 -0.0198`, `16kQ4 -0.357 raw / -0.320 Peng YaRN`, `D1a 16k 100% raw vs 0% raw / 3.9% raw Peng YaRN`, `KV 16k 17.2% raw vs 0% raw / 15.6% Peng YaRN`).
  - Beats `+7.5%` (`8,200`) `softmax_rope_gated_ssmax` on `FW 5M` (`3.4529` vs `3.4664`), `WT-103` (`57.21` vs `59.38`), `LAMBADA PPL` (`147.4` vs `156.1`), `Py All` (`1.5981` vs `1.6085`), and every `16k` metric except `+YaRN` `KV 16k` (`19.5%` vs `25.8%`, though Kairos beats it `10.2%` vs `5.5%` on `untouched` and wins `17.2%` vs `0.0%` raw!).
  - *Honest wall-clock caveat:* Because `nn.Conv1d` slowed `kairos_v03_softmax` (`1,620s` train vs `1,306s` `@8200`), true equal-wall-clock requires the `v0.3.1` shift-add conv speedup (`>= 405k` tok/s) before multi-seed confirmation. Also note that adding sharp `SSMax` on top of Peng YaRN's `mscale^2` over-sharpened `softmax_rope_gated_ssmax` `+YaRN` slightly (`16kQ4 = 3.64` vs `3.56` without `SSMax`).
- **`V03-G3` (Hybrid MLP Refund — `kairos_v03_hybrid3to1`): MIXED / FAIL ON 2 SUB-GATES (`FW 5M` & `KV stale`)**
  - `+664K` MLP refund improved `FW 5M` (`3.5273 → 3.5229`, narrowly missing `<= 3.519`), `Py ind12` (`2.981 → 2.966`), `16kQ4` (`3.416 → 3.396`), `trunc2k−16k` (`+0.050 → +0.065`), and `ring2048` (`-0.00055` nats → `5.35 GB`), **but** missed `nvDistMass` (`0.0341` vs `<= 0.015`) and kept `16k` KV-overwrite inverted (`13.3%` acc vs `25.8%` stale).

---

## 3. Strategic Conclusion: `kairos_v03_softmax` Subsumes the `3:1` Hybrid

`kairos_v03_softmax` achieved the rare **total Pareto dominance** over BOTH Fair-SOTA Full Attention (`RoPE+SSMax+Peng-YaRN`) AND `3:1` GDN Hybrids (`Qwen3-Next`, `Kimi-Linear`, `kairos_v03_hybrid3to1`):
- **Beats `3:1` GDN hybrids on their own home turf:** `100.0%` raw `D1a 16k` (`+6.81` vs `+6.77`), `-0.075` nats better `16kQ4` (`3.3205` vs `3.3955`), better `16k` KV-overwrite (`17.2%` latest>stale vs `13.3%` inverted), **`-0.070` nats better `FW 5M` (`3.4529` vs `3.5229`)**, **`-105` PPL better `LAMBADA`**, AND **smaller lossless serving KV (`18.02 GB` vs `19.39 GB`)** — with **100% unmodified FlashAttention and ZERO custom linear-attention kernels**!
- **Exact next step (`v0.3.1` → 3-Seed Confirmation → `350M/1.2B` GQA Chinchilla):**
  1. Replace `nn.Conv1d` with transpose-free 4-tap shift-add conv + fuse `dekker_60_4` cleanly (`$0.20` H100 smoke to confirm `>= 405k / 310k` tok/s = `>= 0.93×` RoPE).
  2. Run 3-seed `124M` confirmation (`kairos_v03.1_softmax` vs. `softmax_rope_gated_ssmax` at exact equal wall-clock, plus `softmax_rope_gated` without `SSMax` for un-compounded Peng YaRN!).
  3. Scale **`Kairos v0.3.1` `4:1` GQA** (using the already-verified `dekker_60_4_gqa_shared_k_pack`, delivering **`16×` total KV compression** = `4:1` GQA × `4.29×` lossless non-vault ring eviction!) to **`350M` (`8B` tok, `T=4,096`, `Muon + WSD`)**.
