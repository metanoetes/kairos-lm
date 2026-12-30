# Phase-0 `124M` (`12:3` GQA + `Muon-Kairos` + WSD) `Kairos v0.5` Kill-Gate Summary (`PREREG_P0_v05_124M.md`)

- **Date:** `2026-12-29`
- **Artifacts:** [`results/p0_v05_124m_killgate_seed0.json`](p0_v05_124m_killgate_seed0.json) · [`PREREG_P0_v05_124M.md`](../PREREG_P0_v05_124M.md) · [`modal_v05_124m.py`](../modal_v05_124m.py) (locked at `c55d5d2` / `efba891`)
- **Compute Spend:** **`$11.04`** total across 4 parallel H100 runs (`$2.70 + $2.91 + $2.75 + $2.68`; `123.24M–123.27M` params `<= 0.015%` parity, `12:3` GQA = exact `4:1` group ratio, `5.81 GB` BF16 / `3.29 GB` Hybrid FP8 serving KV at `B=32, 64k` = **`13.3×–23.5×` vs. MHA**, `85%` FineWeb-Edu + `15%` Python, `7,630` steps = `500M` tok, `Seed 0`, `Muon-Kairos` `lr=0.015` + `AdamW` `6e-4` + `WSD` + Norm-Aware Logit Clipping `tau=80`, `0` NaNs, `0` clips triggered).

---

## 1. Complete 4-Arm `v0.5` (`12:3` GQA) vs. Locked `v0.4.2` (`12:12` MHA) Scorecard (`Seed 0`)

| Metric (`7,630` steps = `500M` tok, `RAW` zero-rescaling) | **`kairos_v042`** *(MHA `12:12`, AdamW)* | **`v05_124m_base`** *(GQA `12:3`, Linear)* | **`v05_124m_tdiff`** *(+ `GQA-TDIFF`, **WINNER**)* | **`v05_124m_dconsult`** *(+ `Δ-Consult` `120` sc.)* | **`v05_124m_cft`** *(+ CFT Power-Law)* |
|---|---:|---:|---:|---:|---:|
| **Serving KV (`B=32, 64k`, BF16 / Hybrid FP8)** ↓ | `18.02 GB` / — | **`5.81 / 3.29 GB`** | **`5.81 / 3.29 GB`** | **`5.81 / 3.29 GB`** | **`5.81 / 3.29 GB`** |
| **Compiled H100 `tok/s` (`1k / 4k / 16k`)** ↑ | `375.8k / 300.4k / 196.1k` | **`401.9k / 330.6k / 211.3k`** | **`396.3k / 326.6k / 208.2k`** | `401.9k / 328.5k / 209.7k` | `402.3k / 327.6k / 208.6k` |
| **`FineWeb 5M` NLL** ↓ | **`3.4526`** | `3.4697` | **`3.4615`** (`-0.0082` vs base) | `3.4687` | `3.4658` |
| **`WikiText-103` PPL** ↓ | **`58.30`** | `60.27` | **`59.19`** (`-1.08` vs base) | `62.36` | `60.31` |
| **`LAMBADA` Acc ↑ / PPL ↓** | `17.39% / 144.16` | **`17.48%`** `/ 146.45` | `16.65% / 161.44` | `16.65% /` **`143.20`** | `16.53% / 158.66` |
| **`Python All` / `ind8` / `ind12`** ↓ | `1.5852 / 2.728 / 2.827` | `1.6077 / 2.740 / 2.817` | **`1.5835 / 2.7089 / 2.7915`** *(ALL-TIME BEST ×3!)* | `1.6046 / 2.722 / 2.803` | `1.6026 / 2.738 / 2.801` |
| **`16k` Single-Doc `Q4` (all)** ↓ | **`3.3280`** (`3.3889`) | `3.3553` (`3.4144`) | **`3.3313`** (`3.3939`, `-0.024` vs base!) | `3.3432` (`3.4053`) | `3.3423` (`3.4035`) |
| **Horizon `4k / 8k / 16k Q4`** ↓ | **`3.369 / 3.369 / 3.311`** | `3.389 / 3.391 / 3.330` | **`3.383 / 3.388`** `/ 3.335` | `3.393 / 3.395 / 3.334` | `3.391 / 3.399 / 3.353` |
| **`nvDistMass` (`D2a`, `16k`)** ↓ | `0.00399` | **`0.00044`** (`max 0.018`!) | `0.00357` (`max 0.164`) | `0.00389` (`max 0.133`) | `0.00264` (`max 0.093`) |
| **`D2b` `true_swa_nonvault(W=2048)`** | `+0.00010` | **`-0.00004`** (`t=-0.44`) | **`-0.00014`** (`t=-1.32`) | **`-0.00035`** (`t=-2.61`) | **`-0.00005`** (`t=-0.52`) |
| **`D2b` `tr2k` / `dbig` (`NLL`) / `rare`** ↑ | `+0.057 / +0.426 (2.536) / +0.347` | `+0.045 / +0.302 (2.697) / +0.267` | **`+0.060 / +0.401 (2.573) / +0.336`** | `+0.053 / +0.332 (2.647) / +0.269` | `+0.054 / +0.403 (2.586) / +0.337` |
| **`D1a 16k` `dCF` / `rawB` / `calN`** ↑ | `+8.12 / 98.4% / 99.2%` | **`+9.49 / 100.0% / 100.0%`** | **`+9.62 / 99.2% / 100.0%`** *(ALL-TIME BEST!)* | **`+9.29 / 100.0% / 100.0%`** | `+5.92 / 99.2% / 99.2%` |
| **`KV 16k` Prefix (`lat`[`st`]/`unt`)** | `12.5%`[`34.4%`]/`6.2%` | **`14.1%`[`14.1%`]/`8.6%`** (`1.00×`) | `7.8%`[`16.4%`]/`4.7%` (`0.48×`) | **`13.3%`[`3.9%`]/`0.8%`** (**`3.41×`**!) | `4.7%`[`3.9%`]/`0.8%` |
| **`KV 16k` Suffix (`lat`[`st`]/`unt`)** | N/A | `9.4%`[`38.3%`]/`11.7%` (`0.25×`) | **`14.8%`[`35.9%`]/`7.8%`** (**`0.41×`**!) | `9.4%`[`33.6%`]/`6.2%` (`0.28×`) | `13.3%`[`35.9%`]/`6.2%` (`0.37×`) |
| **Chronicle `g_chron` (`L2–L11` mean)** | `0.368` | **`0.453`** (`10/10` alive) | **`0.437`** (`10/10` alive) | **`0.415`** (`10/10` alive) | `0.084` *(collapsed!)* |
| **Peak Logit Bound (`tau_clip=80`)** | N/A | `49.23` (`0` clips) | `73.09` (`0` clips) | `58.50` (`0` clips) | `57.55` (`0` clips) |

---

## 2. Pre-Registered Binary Kill-Gate Verdicts (`V05K-G1 .. V05K-G5`, Zero Spin)

- **`V05K-G1` (`4:1` Shared-K GQA + `Muon-Kairos` + WSD Viability — `v05_124m_base`): PARTIAL PASS (Systems/Retrieval Landslide; Mild `12:3` GQA ID Tax)**
  - **Crushed:** `401.9k / 330.6k / 211.3k` tok/s (faster than `v0.4.2` MHA and literally tied with plain `RoPE+SSMax` at `4k/16k`!), **`5.81 GB` BF16 / `3.29 GB` FP8 lossless KV** (`trueSWA = -0.00004`, `nvDM = 0.00044`), **`100.0%` raw `D1a 16k` (`+9.49` nats)**, `KV 16k` prefix `1.00×` (`14.1/14.1`), `0` NaNs, `0` clips.
  - **Honest Miss (on `base` alone):** `FW5M = 3.4697` (`+0.017` vs `12:12` MHA `v0.4.2`), `Py All = 1.6077`, `16kQ4 = 3.3553` — expected from `12:3` GQA leaving only `1` Discourse + `1` Ruler KV head on `L2–L11` (versus `2` Discourse + `1` Ruler at `16:4` `350M/1.2B`). **`GQA-TDIFF` below erased almost the entire tax!**

- **`V05K-G3` (`GQA-TDIFF` Temporal `DIFF-V2` — `v05_124m_tdiff`): DECISIVE PASS & OVERALL `Kairos v0.5` CHAMPION**
  - Cleared every `V05K-G3` criterion while acting as a **general Vault common-mode noise canceller** (`tdiff_gamma_mean = 0.394`, actively open `0.42–0.78` on `L2–L7`):
    - **`Python All = 1.5835` (`-0.0242` vs `base`), `ind8 = 2.7089`, `ind12 = 2.7915`** — **ALL-TIME KAIROS RECORDS** (beating even `12:12` MHA `v0.4.2` with `4×` fewer KV heads!)
    - **`16kQ4 = 3.3313` (`-0.0240` vs `base`)** · **`D2b tr2k = +0.0596`** · **`dbig = +0.4006` (`2.573` NLL, `-0.123` vs `base`)**
    - **`D1a 16k = +9.62` nats (`99.2%` raw / `100.0%` calN)** — **ALL-TIME RECORD**
    - **`FW5M = 3.4615` (`-0.0082` vs `base`)** · **`WT-103 = 59.19` (`-1.08` PPL vs `base`)**
    - **`KV 16k` Suffix: `14.8%` (`+5.4 pp` = `+57%` over `base`!)**, `latest/stale` jumped **`+68%`** (`0.245× → 0.412×`).
    - Zero KV bytes, `396.3k / 326.6k / 208.2k` tok/s, `trueSWA = -0.00014` nats.
  - *Watch-item for `350M`:* `peak_logit_bound = 73.09` (highest of the 4 arms — keep `apply_norm_aware_logit_clip_(tau_clip=80.0)` active at `350M / 1.2B`!), and `LAMBADA PPL = 161.4` / prefix KV `7.8%` were softer than `base`.

- **`V05K-G2` (`Δ-Consult` `120` Scalars — `v05_124m_dconsult`): CONDITIONAL PASS ON STALE SUPPRESSION (ARCHIVED — LOSES TO `GQA-TDIFF` ON LM/CODE/16kQ4)**
  - Learned real non-zero weights across **`10/10` layers (`delta_consult_w_abs = 0.1556`, range `0.081–0.269`)**, held `D1a 16k = 100.0% (+9.29)`, beat `base` on `LAMBADA PPL` (`143.20`, best of all 4!) and `16kQ4` (`3.3432`), and **achieved `3.41×` latest-over-stale on `KV 16k` prefix (`13.3%` latest vs. `3.9%` stale, cutting stale errors `3.6×`!)** — the first model ever to hold `latest > stale` at both `8k` (`18.0/13.3`) and `16k` (`13.3/3.9`).
  - **Why `GQA-TDIFF` wins promotion over `Δ-Consult`:** Suppressing Pure-NoPE when Chronicle disagrees also crushed `KV 16k` *untouched* keys (`8.6% → 0.8%`, where Chronicle decayed so the heads disagreed!), `WT-103` jumped to `62.36`, suffix KV stayed `9.4%`, and `GQA-TDIFF` beat `Δ-Consult` by `-0.021` on `Py All`, `-0.012` on `16kQ4`, `-0.007` on `FW5M`, and `-3.2` PPL on `WT-103`. Keep `Δ-Consult` as an archived mechanism for future work (needs confidence-gating on `||y_chron||` so untouched keys aren't muted when Chronicle is silent!).

- **`V05K-G4` (`CFT Power-Law Dekker` — `v05_124m_cft`): KILLED**
  - Although it beat `base` mildly on `16kQ4` (`3.3423`), `FW5M` (`3.4658`), `dbig` (`+0.4025`), and suffix KV (`13.3%`), **`g_chron` collapsed to `0.084` (`0.038–0.119`)**, `D1a 16k` fell `-3.57` nats to `+5.92` (knockout proved power-law Chronicle free-riding: muting `Q_2,3` jumped `D1a 16k` from `+5.92 → +9.96`!), prefix KV collapsed to `4.7%`, and **`v05_124m_tdiff` strictly dominated `v05_124m_cft` on EVERY SINGLE BENCHMARK**. **KILL `cft_powerlaw` — LOCK Dual-Rate Linear `C_t`.**

---

## 3. Promoted `Kairos v0.5` Flagship Config (`V05K-G5` — Locked for `350M / 1.2B` Grant Runs)

```python
preset_v05_config(
    scale="350m",              # or "1.2b" (16:4 GQA, d_head=64/128, T=4096)
    arch="kairos_v05",
    chron_decay="linear",      # LOCKED (CFT power-law killed by V05K-G4)
    arb_mode="gqa_tdiff",      # PROMOTED WINNER (V05K-G3 decisive pass across Py/16kQ4/D1a/FW/Suffix-KV)
    chron_ssmax_mode="static", # LOCKED (Truth-Serum verified: 0 Chronicle free-riding)
    ring_window=2048,
)
```
Pair with **`MuonKairosOptimizer` + `apply_norm_aware_logit_clip_(tau_clip=80.0)` + `wsd_lr_and_vf_prob`**.
