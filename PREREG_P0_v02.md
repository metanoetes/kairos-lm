# Pre-Registration Addendum `v0.2` (`kairos-lm`): Pure-NoPE Vaults + Deep-Floored Kairos Rulers vs. Fair SOTA Controls

- **Date:** `2026-12-29`
- **Status:** LOCKED BEFORE ANY GPU EXECUTION
- **Parent:** [`PREREG_P0.md`](PREREG_P0.md) & [`results/SUMMARY_P0.md`](results/SUMMARY_P0.md) (commit `67a97f7`)
- **Compute Budget:** **`~$8.50–$10.00` Modal H100** (`4` matched `124M` arms × `500M` tokens, Seed 0 + full audit; hard ceiling **`$12.00`**).

---

## 1. Scientific Motivation (Directly Triggered by Phase-0 `v0.1` Audit)

Phase-0 `v0.1` (`results/SUMMARY_P0.md`) revealed two exact, complementary laws:
1. **Arm 2 (`hybrid3to1_gdn_nope_gated`, pure `NoPE` + `QK-Norm` + `SSMax` + Output Gate)** achieved **`82.0%` raw / `84.4%` `+vm`** calibrated `16k` counterfactual both-way accuracy (`D1a`) and **`+0.298` nats** `distant_only_bigram` gain—yet suffered `nvDistMass = 0.838`, `non_bigram = -0.237`, and `16kQ4 = 3.608` because *all 12 heads* had zero decay.
2. **Arm 1 (`kairos_softmax_deepfloor`) & Arm 3 (`kairos_hybrid3to1`)** annihilated non-vault noise (`nvDistMass = 0.0047–0.0147`), achieved **`FW 5M = 3.4534` / `WT-103 = 57.91` / `Py = 1.5965` / `16kQ4 = 3.4012`**, and flipped fixed-`16k` `maskAll − intact_16k` strictly positive—yet retained rotary phase + learned `λ_vault ≈ 0.0013` decay on Vault heads `h = 0..2`, cutting `D1a 16k` both-way recall to `11%–29%`.

**`Kairos v0.2` unites both halves inside one head-split layer** (100% unmodified FlashAttention, zero extra kernel cost):
- **Vault heads (`h = 0, 1, 2`, `25%`):** Strictly **Pure NoPE** (`64` full content dims, zero rotary phase, zero Dekker decay, zero clock params) + `QK-RMSNorm(64)` + Learned `SSMax` + Qiu Output Consult Gate.
- **Non-Vault heads (`h = 3..11`, `75%`):** **Deep-Floored Kairos Event-Clock + `60+4` 14-bit Dekker** (`ε ≥ 0.15, λ ≥ 0.004` discourse; `ε ≥ 0.50, λ ≥ 0.015` rulers) + `QK-RMSNorm(60)` + Qiu Output Consult Gate.

Simultaneously, `v0.2` closes both fair-SOTA control gaps against `v0.1`:
- **`softmax_rope_gated`**: Exact SOTA Full-Attention control (`100%` Standard RoPE + `QK-RMSNorm` + Qiu Output Consult Gate, evaluated raw AND with exact Peng et al. `q & k` `mscale^2` Static YaRN).
- **`hybrid3to1_gdn_partialrope_gated`**: Exact `Qwen3-Next`-class hybrid control (`9L` FLA `GDN` + `3L` `25%` Partial RoPE [`16` rot + `48` NoPE] + `QK-RMSNorm` + `SSMax` + Qiu Output Consult Gate, evaluated raw AND with Static YaRN on the `16` rotary dims).

---

## 2. Four Strictly Parameter-Matched `124M` Arms (`<= 0.02%` vs. `123.89M`, `d_ff % 16 == 0`)

| Arm (`124M`, `Seed 0`, `500M` tok `85/15`) | Macro Mix | Attention Geometry (`QK-Norm` + Qiu Output Gate on ALL arms) |
|---|---|---|
| **1. `kairos_v02_softmax`** | `100%` Softmax (`12L`) | `h=0..2`: Pure NoPE + `SSMax`; `h=3..11`: Deep-Floored Kairos (`L0-L1` EMA, `L2-L11` Linear) + `60+4` Dekker |
| **2. `softmax_rope_gated`** *(SOTA Full-Attn Control)* | `100%` Softmax (`12L`) | `h=0..11`: Standard RoPE (`base=10k`); audited raw AND with true `q & k` `mscale^2` Static YaRN |
| **3. `kairos_v02_hybrid3to1`** | `3:1` Hybrid (`9L` GDN + `3L` SM) | `L3,7,11`: `h=0..2` Pure NoPE + `SSMax`; `h=3..11` Deep-Floored Kairos EMA + `60+4` Dekker |
| **4. `hybrid3to1_gdn_partialrope_gated`** *(`Qwen3-Next` Control)* | `3:1` Hybrid (`9L` GDN + `3L` SM) | `L3,7,11`: `25%` Partial RoPE (`16` rot + `48` NoPE) + `SSMax`; audited raw AND with Static YaRN |

Exact same `85%` FineWeb-Edu + `15%` Python shards, `7,630` steps (`500M` tok), `AdamW`, `Seed 0`, and unified `D1a / D2a / D2b / 3-shot KV / Python` audit suite as `PREREG_P0.md`.

---

## 3. Binary Pass / Kill Gates (`V02-G1 .. V02-G4`)

- **`V02-G1` (Pure-NoPE Vault Rescue — Simultaneous Clean Perplexity + High `16k` Recall):**
  - `kairos_v02_softmax` holds `nvDistMass <= 0.02`, keeps `FW 5M <= 3.465` and `16kQ4 raw <= 3.44`, achieves **`trunc2k − 16k > 0.0` (strictly positive all-target `16k` net gain!)**, AND lifts `D1a 16k` calibrated both-way accuracy from `v0.1`'s `10.9%/28.9%` to **`>= 65%`**.
- **`V02-G2` (Fair SOTA Softmax Beating — `kairos_v02_softmax` vs. `softmax_rope_gated`):**
  - `kairos_v02_softmax` stays within `<= +0.015` nats of (or beats!) `softmax_rope_gated` on `FW 5M` & `Py All` while beating **both raw AND Static-YaRN** `softmax_rope_gated` by **`>= 0.15` nats** on `doc16k Q4` and **`>= +15 pp`** on zero-rescaling `16k` `D1a` counterfactuals (and staying competitive or winning against oracle Static YaRN!).
- **`V02-G3` (Fair SOTA Hybrid Beating — `kairos_v02_hybrid3to1` vs. `Kimi-Linear` Arm 2 & `Qwen3-Next` Arm 4):**
  - `kairos_v02_hybrid3to1` holds `nvDistMass <= 0.03`, beats `hybrid3to1_gdn_nope_gated` (`3.608`) and `hybrid3to1_gdn_partialrope_gated` raw on `doc16k Q4` (`<= 3.48`), achieves **`trunc2k − 16k > 0.0`**, AND lifts `D1a 16k` calibrated both-way accuracy from `v0.1`'s `7.0%/18.8%` to **`>= 60%`** (matching or approaching Arm 2's `82%` without its `-0.135`-nat interference!).
- **`V02-G4` (Chinchilla Promotion Decision):**
  - Whatever arm clears its gates with the best `(FW 5M, Py, 16kQ4, trunc2k−16k, D1a 16k, serving memory)` Pareto frontier becomes the locked flagship architecture for `350M` / `1.2B` Chinchilla scaling (`Muon + WSD`).
