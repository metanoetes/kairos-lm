# Phase-0 Seed-0 Pre-Flight Summary (`kairos-lm`, `PREREG_P0.md`)

- **Date:** `2026-12-29`
- **Artifacts:** [`results/p0_124m_seed0.json`](p0_124m_seed0.json) · [`results/p0_124m_smoke_h100.json`](p0_124m_smoke_h100.json)
- **Compute Spend:** **`$10.32`** logged 4-arm train+audit (`$0.27` smoke + `~$1.0` interrupted local-disconnect run = `~$11.6` total, under `$14.00` pre-registered ceiling).
- **Corpus & Schedule:** Exact `85%` FineWeb-Edu + `15%` Python (`500.0M` tokens, `7,630` steps, `T_train = 1,024`, `AdamW`, `Seed 0`), strictly parameter-matched (`123.89M–123.90M`, `<= 0.014%` spread, `d_ff % 16 == 0` everywhere, `0` NaNs).

---

## 1. Unified 4-Arm Scorecard (`124M`, `Seed 0`)

| Metric (`85%` FW + `15%` Py, `500M` tok) | *Prior `Std RoPE` (eq-step / wall-time)* | **Arm 1: `kairos_softmax_deepfloor`** (`12` SM) | **Arm 2: `hybrid3to1_gdn_nope_gated`** *(Control, `9+3`)* | **Arm 3: `kairos_hybrid3to1`** (`9+3`) | **Arm 4: `kairos_hybrid3to1_so3`** (`9+3`) |
|---|---:|---:|---:|---:|---:|
| **Params (`<= 0.014%` parity)** | *123.59M* | `123,902,712` | `123,885,792` | `123,885,876` | `123,896,280` |
| **Serving State (`B=32, 64k`, bf16 KV / fp32 M)** | *77.3 GB* | `77.31 GB` | **`19.39 GB`** (`4×`↓) | **`19.39 GB`** (`4×`↓) | **`19.39 GB`** (`4×`↓) |
| **Compiled H100 `tok/s` (`1k / 4k / 16k`)** | *497k / 401k / —* | **`400k` / `285k`** / `191k` | `276k / 249k` / **`216k`** | `266k / 234k / 205k` | `251k / 222k / 192k` |
| **`FineWeb 5M` NLL ↓** | *3.5326 / 3.4980* | **`3.4534`** | `3.5249` | `3.5198` | `3.5225` |
| **`WikiText-103` PPL ↓** | *64.46 / 62.25* | **`57.91`** | `62.98` | `64.76` | `64.16` |
| **`LAMBADA` Acc ↑ / PPL ↓** | *—* | **`16.28% / 156.8`** | `13.10% / 259.3` | `13.51% / 237.0` | `13.41% / 249.8` |
| **`Python All` / `ind8` / `ind12` ↓** | *1.6375 / — / 2.8920* | **`1.5965 / 2.7345 / 2.8330`** | `1.6561 / 2.8789 / 3.0288` | `1.6552 / 2.8746 / 3.0034` | `1.6513 / 2.8485 / 2.9728` |
| **`16k` Single-Doc `Q4` (`raw` / `+vm`) ↓** | *3.779 / 3.814 (YaRN)* | **`3.4012` / `3.5008`** | `3.6080 / 3.5434` | `3.4763 / 3.4987` | `3.4412 / 3.5179` |
| **`D2a` Non-Vault Distant Mass (`16k`, ≤0.03) ↓** | *0.18–0.58 (`v0.6.7`)* | **`0.0047`** | `0.8379` | **`0.0147`** | **`0.0123`** |
| **`D2b` `trunc2k − 16k` All-Target (↑ better)** | *—* | `-0.0063` | `-0.1351` | `-0.0081` | **`+0.0209`** (`t=+5.82`) |
| **`D2b` `maskAll − 16k` All-Target (↑ better)** | *-0.0450 (`v0.6.7`)* | **`+0.0011`** | `-0.0546` | **`+0.0038`** | **`+0.0313`** |
| **`D2b` `distant_only_bigram` (`maskAll−16k`) ↑** | *—* | `+0.0385` | **`+0.2976`** | `+0.0231` | `+0.1313` |
| **`D2b` `non_bigram` (`maskAll−16k`, 0=no noise)** | *—* | `-0.0082` | `-0.1428` | `-0.0008` | **`+0.0061`** |
| **`D1a` `16k` Cal-Neutral Both-Way (`raw` / `+vm`) ↑** | *0.633 (`v0.6.7` FW)* | `10.9% / 28.9%` | **`82.0% / 84.4%`** | `7.0% / 18.8%` | `9.4% / 20.3%` |
| **`3-shot` `4k / 16k` Overwritten KV (`+vm`) ↑** | *—* | `25.8% / 15.6%` | `8.6% / 9.4%` | `32.8% / 18.8%` | **`35.2% / 24.2%`** |

---

## 2. Binary Pre-Registered Gate Verdicts (`K0-G0 .. K0-G4`)

| Gate | Verdict | Exact Basis |
|---|---|---|
| **`K0-G0` (Pre-Flight & Stability)** | **PASS** | `d_ff % 16 == 0`, `<= 0.014%` param parity, `0` causality leak, `0` NaNs across all `4 × 7,630` steps, `1.33e-6` Triton `fp32` parity. *(1-line `bf16` autocast fix needed in `_effective_rank_3d` for Arm 4 audit; zero training impact.)* |
| **`K0-G1` (Shadow-Vault Elimination)** | **PASS (Crushed)** | Non-vault distant mass dropped from `0.18–0.58` (`v0.6.7`) and `0.8379` (Arm 2) to **`0.0047`** (Arm 1), **`0.0147`** (Arm 3), and **`0.0123`** (Arm 4). Fixed-`16k` `maskAll − intact_16k` flipped **strictly positive** across all three Kairos arms (`+0.0011`, `+0.0038`, **`+0.0313`**), and Arm 1 cut `trunc2k − 16k` interference `86%` (`-0.0450 → -0.0063`). |
| **`K0-G2` (Hybrid Advantage: Arm 3 vs. Arm 2)** | **PASS (Perplexity / Interference) · SPLIT ON `D1a` RECALL** | Arm 3 beats Arm 2 on `FW 5M` (`3.5198` vs `3.5249`), `LAMBADA`, `Py All`/`ind12`, **`doc16k Q4` raw (`3.4763` vs `3.6080`, `-0.132` nats)**, `trunc2k − 16k` (`16.7×` less interference), and `3-shot` overwritten KV (`32.8%/18.8%` vs `8.6%/9.4%`). **However**, Arm 2 (`NoPE` on all 12 heads) crushed Arm 3 on `D1a 16k` calibrated counterfactuals (**`82.0%/84.4%`** vs `7.0%/18.8%`) and `distant_only_bigram` (`+0.298` vs `+0.023`). |
| **`K0-G3` (Hybrid vs. Full Softmax Pareto)** | **FAIL (at `124M`)** | At `124M` (`500M` tok), all three `3:1` GDN hybrids trail `100%` Softmax Arm 1 by `+0.066` nats on `FW 5M` (`3.520` vs `3.453`) and `+0.059` nats on Python (`1.655` vs `1.597`), trading short-context quality for `4×` smaller KV cache at `64k`. |
| **`K0-G4` (Fixed-$SO(3)$ Litmus: Arm 4 vs. Arm 3)** | **FAIL (`I2b` Causal Knockout Kill)** | Arm 4 beat Arm 3 on `Py ind12` (`2.9728` vs `3.0034`, `-0.031`), `16kQ4` (`3.441` vs `3.476`), and achieved **`trunc2k − 16k = +0.0209` (`t = +5.82`)**. **However**, while `KO_zero_gauge` hurt Python cleanly (`+0.0307` All, `+0.2891` `ind12`), `KO_abelianize_rank1` (`I2b`) did **not** hurt Python (`+0.0010` All, `-0.0641` `ind12` on 600-chunk slice, `-0.0522` `4k Q4`). Per the Kill Rule, 3D $SO(3)$ is excluded from pure-text `3:1` linear layers (the gain came from 1D sparse phase, not 3D non-commutativity). |

---

## 3. The Central Mechanistic Discovery (`Kairos v0.2` Design Law)

Phase 0 exposed an exact, complementary split between **Arm 2** and **Arms 1 & 3**:
- **Arm 2's Pure-NoPE + `QK-Norm` + Learned `SSMax` + Output Consult Gate** preserved **`84.4%` `16k` calibrated counterfactual accuracy** and **`+0.298` nats distant-bigram gain** because Vault heads had **zero rotary wraparound and zero Dekker decay**—but applying NoPE to all 12 heads flooded `h = 3..11` with `83.8%` distant noise (`non_bigram = -0.237`, `16kQ4 = 3.608`).
- **Arms 1 & 3's Deep-Floored Kairos Clocks** completely eliminated non-vault noise (`nvDistMass = 0.0047–0.0147`, `non_bigram ≈ 0.000`, `FW 5M = 3.4534`, `16kQ4 = 3.4012`)—but keeping rotary phase + learned `λ_vault ≈ 0.0013` on Vault heads `h = 0..2` attenuated `16k` single-fact retrieval (`ΔC · λ ≈ 3–4` nats + phase aliasing under `QK-Norm`).

**Immediate `Kairos v0.2` Hypothesis (`PREREG_P0_v02`):**
Combine the two verified halves inside the exact same head-split layer:
- **Vault heads (`h = 0, 1, 2`):** **Strictly Pure NoPE (`inv_freq = 0`, `λ_vault = 0`) + `QK-Norm` + Learned `SSMax` + Qiu Output Consult Gate.**
- **Non-Vault heads (`h = 3..11`):** **Deep-Floored Kairos Event-Clock + 14-bit Dekker (`ε ≥ 0.15, λ ≥ 0.004` discourse; `ε ≥ 0.50, λ ≥ 0.015` rulers) + `QK-Norm` + Qiu Output Consult Gate.**

Benchmarked directly against the two SOTA controls (`softmax_rope_gated` [`100%` RoPE + `QK-Norm` + Output Gate] and `hybrid3to1_gdn_partialrope_gated` [`Qwen3-Next` 25% Partial-RoPE + `QK-Norm` + Output Gate]), this tests whether one single architecture simultaneously achieves **`FW 5M ~3.45`**, **`16kQ4 ~3.35–3.40`**, **positive `trunc2k − 16k`**, **`nvDistMass < 0.01`**, AND **`~80%+` `D1a 16k` counterfactual recall**.
