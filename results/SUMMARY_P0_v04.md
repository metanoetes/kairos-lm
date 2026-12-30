# Phase-0 `v0.4` Shootout Summary (`kairos-lm`, `PREREG_P0_v04.md`)

- **Date:** `2026-12-29`
- **Artifacts:** [`results/p0_v04_124m_seed0.json`](p0_v04_124m_seed0.json) · [`results/p0_v04_smoke_and_reaudit.json`](p0_v04_smoke_and_reaudit.json) · [`PREREG_P0_v04.md`](../PREREG_P0_v04.md) (locked at commit `05f76b3`; fused Triton kernel in [`kairos_lm/triton_dekker.py`](../kairos_lm/triton_dekker.py) verified to `1.4e-6` fwd / `<9e-5` max grad at `1bb14a9` / `bfcaa57`)
- **Compute Spend:** **`$7.93`** total across all 4 parallel H100 `500M`-token runs (`$1.90 + $2.03 + $2.19 + $1.81`; `85%` FineWeb-Edu + `15%` Python, `Seed 0`, `7,630` steps, `0` NaNs, `<= 0.015%` param parity around `123.89M`, strict `% 16 == 0` WGMMA alignment on every QKV / O / MLP GEMM).

---

## 1. Complete `v0.4` vs. `v0.3` vs. Re-Audited Fair-SOTA Scorecard (`124M`, `Seed 0`)

| Metric (`85%` FW + `15%` Py, `RAW` zero-rescaling unless noted) | **`kairos_v03_softmax`** *(Prior Star, `7,630`)* | **`kairos_v031`** *(Pure-ML Anchor, `7,630`)* | **`kairos_v031_b1`** *(+ B1 Torque-EMA, `7,630`)* | **`kairos_v04_full`** *(B1+B2+B3a+V₀, `7,630`)* | **`kairos_v031_noconv_vres`** *(0 conv + V₀, `7,630`)* | **Fair SOTA `RoPE+SSMax`** *(`7,630` / `+7.5% 8,200`, raw / `YaRN mscale=F`)* |
|---|---:|---:|---:|---:|---:|---:|
| **Serving KV (`B=32, 64k`, full / `W=2048` true SWA)** | `77.3 /` **`18.02 GB`** | `77.3 /` **`18.02 GB`** | `77.3 /` **`18.02 GB`** | `77.3 /` **`18.02 GB`** | `77.3 /` **`18.02 GB`** | `77.3 / 77.3 GB` |
| **Compiled H100 `tok/s` (`1k / 4k / 16k`)** | `343.4k / 276.5k / 191.2k` | **`400.4k / 330.7k / 211.3k`** | **`390.3k / 326.2k / 209.6k`** | `373.0k / 300.0k / 198.0k` | **`407.0k / 331.3k / 211.1k`** | `437.4k / 334.5k / 210.7k` |
| **Speed vs. Plain `RoPE+SSMax` (`1k / 4k / 16k`)** | `78.5% / 82.7% / 90.8%` | **`91.5% / 98.9% / 100.3%`** | **`89.2% / 97.5% / 99.5%`** | `85.3% / 89.7% / 94.0%` | **`93.1% / 99.0% / 100.2%`** | `100% / 100% / 100%` |
| **`FineWeb 5M` NLL ↓** | `3.4529` | `3.4557` | **`3.4510`** *(All-Time Best!)* | **`3.4514`** | `3.4569` | `3.4835` / `3.4664` |
| **`WikiText-103` PPL ↓** | `57.21` | `57.84` | **`56.64`** | **`56.35`** *(All-Time Best!)* | `57.61` | `61.36` / `59.38` |
| **`LAMBADA` Acc ↑ / PPL ↓** | `17.27% / 147.4` | `17.35% / 142.5` | `16.73% / 157.2` | **`17.64% / 137.0`** *(Best PPL!)* | **`17.66%`** `/ 143.3` | `17.31%/170.0` · `17.41%/156.1` |
| **`Python All` / `ind8` / `ind12` ↓** | `1.5981 / 2.7527 / 2.8524` | `1.5993 / 2.7500 / 2.8233` | `1.5984 /` **`2.7236 / 2.8126`** | **`1.5899`** `/ 2.7331 / 2.8296` | `1.6074 / 2.7589 / 2.8604` | `1.6111/2.872` · `1.6085/2.816` |
| **`16k` Single-Doc `Q4` (RAW) ↓** | **`3.3205`** | `3.3421` | **`3.3261`** | `3.3901` *(B3a magnet sink)* | `3.3305` | `3.677/3.668` · `3.679/3.621` |
| **Horizon `4k / 8k / 16k Q4` (RAW) ↓** | **`3.360 / 3.356 / 3.295`** | `3.369 / 3.364 / 3.304` | `3.367 / 3.362 / 3.304` | `3.369 / 3.388 / 3.356` | `3.369 / 3.362 / 3.298` | `3.447/3.509/3.582` · `3.431/3.504/3.589` |
| **Non-Vault Dist Mass (`D2a`, `16k`) ↓** | `0.01485` (`max 0.149`) | **`0.00428`** (`max 0.103`) | **`0.00449`** (`max 0.078`) | **`0.00375`** (`max 0.082`) | **`0.00344`** (`max 0.060`) | `0.5854` / `0.5849` |
| **`D2b` `true_swa_nonvault(W=2048)` (`0`=lossless)** | **`-0.00011`** (`t=-0.95`) | **`+0.00001`** (`t=+0.16`) | **`-0.00002`** (`t=-0.24`) | **`-0.00129`** (`t=-9.96`) | **`+0.00013`** (`t=+1.38`) | N/A (`-0.177` block-ring) |
| **`D2b` `trunc2k − 16k` All-Target (RAW) ↑** | `+0.0618` (`t=+6.72`) | `+0.0424` (`t=+5.10`) | `+0.0556` (`t=+4.98`) | `-0.0231` (`t=-1.60`) | **`+0.0644`** (`t=+6.63`) | `-0.242/-0.223` · `-0.266/-0.195` |
| **`D2b` `distant_only_bigram` (`tr2k−16k` / NLL) ↑** | `+0.3288` (`2.638`) | `+0.2987` (`2.674`) | **`+0.4119` (`2.554`)** | **`+0.4201` (`2.539`!)** | `+0.3603` (`2.613`) | `-0.203/+0.269` · `-0.229/+0.261` |
| **`D2b` `non_bigram_complement` (`0`=clean)** | **`-0.0057`** | `-0.0218` | `-0.0346` | `-0.1360` *(B3a `|b|≈3.0`)* | `-0.0101` | `-0.250/-0.346` · `-0.275/-0.310` |
| **`D1a 16k` RAW `dCF` (nats) / `rawB` / `calN` ↑** | **`+6.81` / `100%` / `99.2%`** | `+0.49` / `21.9%` / `84.4%` | `+2.18` / `68.0%` / `93.0%` | **`+5.80` / `97.7%` / `100%`** | `+2.01` / `68.0%` / `99.2%` | `0.0/0%/3%` · `YaRN +0.10/4.7%/54.7%` |
| **`3-shot 16k` KV Overwritten [`stale`] / `unt` ↑** | **`17.2%`** [`10.9%`] / `8.6%` | `16.4%` [`17.2%`] / `0.8%` | `11.7%` [`21.1%`] / `3.9%` | `7.8%` [`32.8%`!] / `8.6%` | `1.6%` [`4.7%`] / `0.8%` | `0%/0%` · `YaRN 1.6%/0.0%` |
| **Chronicle `g_chron` (`L2–L11` unsaturated)** | `1/10` (`0.9999` collapse) | `2/10` (`0.9999` collapse) | **`10/10` alive (`0.45–0.87`)** | **`10/10` alive (`0.33–0.77`)** | `3/10` (`0.9999` collapse) | N/A |

*(Saved `RoPE+SSMax` re-audit under uncompounded `Peng Eq. 18 YaRN(apply_mscale=False)` in `results/p0_v04_smoke_and_reaudit.json` confirmed it still collapses at `16k`: `16kQ4 = 3.668 / 3.621`, `tr2k = -0.223 / -0.195`, `D1a 16k rawB = 4.7% / 0.0%`, `KV 16k = 1.6% / 0.0%`.)*

---

## 2. Pre-Registered Gate Verdicts (`V04-G0 .. V04-G4`)

- **`V04-G0` (Speed & True SWA Recovery): CRUSHED**
  - Single-launch fused Triton QK packer ([`kairos_lm/triton_dekker.py`](../kairos_lm/triton_dekker.py)) verified to **`1.4e-6` fwd / `<9e-5` max grad** in pure `fp32` vs CPU across all 4 arms (`0` Dynamo breaks, `-37%` FX ops, `0` NaNs).
  - **`kairos_v031` hit `400.4k / 330.7k / 211.3k` tok/s** (`91.5% / 98.9% / 100.3%` of plain `RoPE+SSMax` — **literally faster than RoPE at `16k` and tied within `1.1%` at `4k`!**). **`kairos_v031_b1` hit `390.3k / 326.2k / 209.6k`** (`89.2% / 97.5% / 99.5%` of RoPE!).
  - **True token-wise `SWA(W=2048)` non-vault eviction** across ALL `16,384` tokens cleared `<= +0.003` nats on **every single arm** (`-0.00011` on `v0.3`, `+0.00001` on `v031`, `-0.00002` on `v031_b1`, `-0.00129` on `v04_full`, `+0.00013` on `noconv_vres`), making **`4.29×` serving KV compression (`77.31 → 18.02 GB`)** 100% airtight.

- **`V04-G1` (`v0.3.1` Bug-Fix Proof — `kairos_v031` vs. `v0.3`): PARTIAL PASS + MAJOR CAUSAL FINDING**
  - **Cleared:** Detached Discourse-Only VF slashed `nvDistMass` **`-71%`** (`0.01485 → 0.00428`), restored `Py ind12` (`2.8524 → 2.8233`), improved `LAMBADA PPL` (`147.4 → 142.5`), and recovered full speed (`400.4k / 330.7k / 211.3k`).
  - **Missed (`D1a 16k`):** Dropping Vault-Forcing on `L0–L1` caused `D1a 16k` RAW to fall from `100% (+6.81)` → `21.9% (+0.49)` while `D1a 1k` jumped to `+11.34` (a classic `2k → 4k` free-riding cliff: `+11.34 → +9.22 → +3.70 → +0.94 → +0.49`). **Mechanism:** With `L0–L1` unforced (`lam_min ≈ 0.0053`), `L0–L1` (`0` Vaults) absorbed `1k` induction copying instead of forcing `L2–L11` Vaults to own it. **Fix:** Restore **Detached Discourse-Only VF on `L0–L1` (`h=0..9`, rulers `h=10,11` untouched)** so `L0–L1` cannot free-ride induction while `lam_nv` stays un-distorted and `Py ind12` stays clean!

- **`V04-G2` (Chronicle Duel — Consciousness `kairos_v031_b1` vs. Pure-ML `kairos_v031`): DECISIVE WIN FOR B1 TORQUE-EMA**
  - Auditor A's bounded log-space linear Chronicle **still saturated at `g_chron = 0.9999` on `8/10` layers**.
  - Auditor B's consciousness-informed **B1 Dead-Zoned Torque-EMA Chronicle** stayed unsaturated on **`10/10` layers (`g_chron = 0.45–0.87`, `lam = 0.0005`)** and beat `kairos_v031` across **nearly every benchmark** at only `-1.4%` (`4k`) / `-0.8%` (`16k`) speed cost:
    - **`FW 5M = 3.4510`** (new all-time record, `-0.0047` vs `v031`, `-0.0154` vs `RoPE@8200`)
    - **`WT-103 = 56.64`** (`-1.20` PPL vs `v031`)
    - **`Py ind8 / ind12 = 2.7236 / 2.8126`** (new all-time records, beating even `+7.5%` `RoPE@8200` `2.7366 / 2.8164`!)
    - **`16kQ4 = 3.3261`** (`-0.0160` vs `v031`) · **`distant_only_bigram = +0.4119` (`2.554` NLL, `+0.113` over `v031`!)** · **`distant_only_rare_unigram = +0.3281`**
    - **`D1a 16k` RAW `dCF = +2.18` (`68.0%` rawB, `93.0%` calN)** — `4.4×` stronger than `v031` (`+0.49`)
    - **`nvDistMass = 0.00449` (`nv_maxh = 0.0781 <= 0.08`)** · **`trueSWA = -0.00002` nats**.

- **`V04-G3` (`kairos_v04_full` & `kairos_v031_noconv_vres`): TWO DECISIVE ABLATION VERDICTS**
  1. **Vault Shift-Conv (`VaultShiftConv4`) is LOCKED IN — `noconv` killed KV copying:** Removing conv collapsed `3-shot 16k KV` from `16.4% → 1.6%`, hurt `Py All` (`1.5993 → 1.6074`) and `Py ind12` (`2.8233 → 2.8604`), and cut `D1a 1k` in half (`11.34 → 5.75`).
  2. **`V_0` Value Residual (`ResFormer`, `132` scalars, `0` KV bytes) is a FREE WIN:** Even with `0` convs, `V_0` lifted `LAMBADA` (`17.66% / 143.3`), `tr2k` (`+0.0644`, all-time best!), `nvDistMass` (`0.00344`, `maxh = 0.0600`), and `D1a 16k calN` (`84.4% → 99.2%`).
  3. **`kairos_v04_full` (`B1 + B2 + B3a ±4.0 + V_0`) — FAIL on `16kQ4 / tr2k / KV stale` (KILLS `B3a ±4.0`):**
     - Set **5 all-time records** (`WT-103 = 56.35`, `LAMBADA = 17.64% / 137.03` PPL [`-10.4` PPL!], `Py All = 1.5899`, `dbig = +0.4201 / 2.539`, `D1a 16k = 97.7% raw / 100.0% calN / +5.80` even without `L0–L1` VF!), **AND** achieved the highest total `16k` KV recall ever (`7.8% + 32.8% = 40.6%`).
     - **Fatal `16k` flaw caught by X-ray:** `|b_sal|` grew to **`2.9–3.2` nats** (`e^6 ≈ 403×` key-weight ratio!). At `16×` length extrapolation, `16×` more `+3.0` magnet keys pulled `78.6%` of Vault mass onto distant noise tokens (`non_bigram = -0.1360`, dragging `16kQ4` to `3.3901` and `tr2k` to `-0.0231`), and `b_sal_gamma * nov_ch` stamped the *first* (stale) KV value with a permanent `+3.0` bias (`32.8%` stale vs `7.8%` latest!).

---

## 3. `Kairos v0.4.1` Lock Result (`results/p0_v041_124m_seed0.json`, `$2.21`) & Final Mechanistic Discovery

Testing **`kairos_v041`** (`kairos_v031_b1` + B2 complex binding + `V_0` value residual + log-space B1 `[1e-4, 1.8e-3]` + Detached `L0–L11` Discourse-Only VF, NO `B3a ±4.0`; `123.89M` params, `372.3k / 303.4k / 200.9k` tok/s, `0` NaNs) produced **four new all-time records** AND solved the final mystery of `D1a 16k`!

| Metric | `kairos_v03_softmax` | `kairos_v031_b1` | `kairos_v04_full` | **`kairos_v041`** | Fair `RoPE+SSMax` (`7630` / `8200`) |
|---|---:|---:|---:|---:|---:|
| **`FW 5M` NLL ↓** | `3.4529` | **`3.4510`** | `3.4514` | **`3.4517`** | `3.4835` / `3.4664` |
| **`WT-103` PPL ↓** | `57.21` | `56.64` | `56.35` | **`56.04`** *(All-Time Best!)* | `61.36` / `59.38` |
| **`LAMBADA` Acc / PPL ↓** | `17.27% / 147.4` | `16.73% / 157.2` | **`17.64% / 137.0`** | `17.31% / 147.8` | `17.3%/170` · `17.4%/156` |
| **`Python All` / `ind8` / `ind12` ↓** | `1.5981 / 2.753 / 2.852` | `1.5984 / 2.724 / 2.813` | `1.5899 / 2.733 / 2.830` | **`1.5894 / 2.7148 / 2.7972`** *(All-Time Best ×3!)* | `1.611/2.872` · `1.609/2.816` |
| **`16kQ4` RAW ↓** | **`3.3205`** | `3.3261` | `3.3901` | **`3.3308`** | `3.677/3.668` · `3.679/3.621` |
| **`nvDistMass` / `trueSWA(2048)`** | `0.0149` / `-0.00011` | `0.0045` / `-0.00002` | `0.0038` / `-0.00129` | **`0.0040` / `-0.00021`** | `0.585` / N/A |
| **`D2b` `tr2k` / `dbig` / `nbig`** | `+0.062 / +0.329 / -0.006` | `+0.056 / +0.412 / -0.035` | `-0.023 / +0.420 / -0.136` | **`+0.053 / +0.362 / -0.025`** | `-0.223 / +0.269 / -0.346` |
| **`D1a 16k` `dCF` / `rawB` / `calN`** | **`+6.81 / 100% / 99.2%`** | `+2.18 / 68.0% / 93.0%` | `+5.80 / 97.7% / 100%` | `+0.90 / 36.7% / 90.6%` | `+0.10 / 4.7% / 54.7%` |
| **`KV 16k` (`latest` [`stale`] / `unt`)** | **`17.2%`** [`10.9%`] / `8.6%` | `11.7%` [`21.1%`] / `3.9%` | `7.8%` [`32.8%`] / `8.6%` | `11.7%` [`24.2%`] / `3.1%` | `1.6%` [`4.7%`] / `0.0%` |

### Two Definitive Causal Proofs Unlocked by `kairos_v041`
1. **B2 Complex Paired Binding (`3.7K` params) causally drove the Python code breakthrough:** Every non-B2 arm (`v0.3`, `v031`, `v031_b1`) sat at `Py All = 1.5981–1.5993`. Both B2 arms (`v04_full = 1.5899`, `v041 = 1.5894`) leaped **`-0.009` nats on `Py All`**, with `v041` smashing `Py ind8 = 2.7148` and `Py ind12 = 2.7972` (first model ever `< 2.800`, `-0.075` nats better than equal-step RoPE!) and `WT-103 = 56.04` PPL!
2. **True root cause of the `v0.3` vs `v0.3.1/v0.4.1` `D1a 16k` & `KV 16k` gap — *"Chronicle Free-Riding"* (verified by dual independent `Neon (XHigh)` code audits):**
   - *(Correction: `kairos_v03` explicitly initialized `nn.Conv1d` to `N(0, 0.02)` and `bias = 0` at `kairos_lm/model.py:354-363` — bit-identical to `VaultShiftConv4`; conv init was NOT the cause!)*
   - `kairos_v041` also falsified the `L0–L1` VF hypothesis (`D1a 16k` stayed `+0.90` / `36.7%` even with `L0–L1` VF restored).
   - **Exact mechanism:** `v031 / v031_b1 / v041` slowed Chronicle (`g × λ = 0.00036–0.00078`, only `-0.37` to `-0.80` nats across `T_train = 1,024`) while leaving `Chronicle (h=2)` **exempt** from Vault-Forcing. On the `30%` VF batches, Chronicle stole the `1k` induction circuit from `λ = 0` Pure-NoPE (`h=0,1`) (`BIG−ALL` `max_dist_w` and `ssmax_s` inverted above Pure-NoPE in `v031`/`v041`), then died exponentially at `4k–16k`! Simultaneously, `0.00036–0.00067` was too gentle to overcome `5:1` stale write multiplicity on `KV 16k`. In `v0.3`, hot Chronicle (`g × λ = 0.00175`, `-1.79` nats = `83%` attenuation at `1k`) accidentally self-ejected from `1k` induction and provided `+4.1`–`+14` nats latest-over-stale margin!
   - **Exact 0-param fix (`Kairos v0.4.2`):** (1) **Detached Chronicle VF** on `h=2` (`max(6·λ_ch, 4.0 / T_train).detach()`); (2) **Depth-Stratified B1 Torque-EMA** (even layers `[5e-4, 3e-3]` `init 1.2e-3`, odd layers `[1e-4, 8e-4]` `init 3e-4`) + **static `τ` on Chronicle (`s_chron = 0`)**; (3) Inductor-fused head-local `2+2` `bf16` B2 binding on contiguous `[qk_vault]`.

---

## 4. `Kairos v0.4.2` Flagship Lock (`results/p0_v042_124m_seed0.json`, `$2.10`) + Step-0 Causal Knockout Proof (`results/p0_v042_preflight_h100.json`)

### Step-0 Zero-Retrain Knockout Proof (`v0.3` vs. `v041`, `$0.04`)
| Saved Checkpoint | Head Knockout (`L2–L11`) | `D1a 1k` (`rawB`) | `D1a 4k` (`rawB`) | `D1a 16k` (`rawB`) |
|---|---|---:|---:|---:|
| **`kairos_v03_softmax`** | Intact | `+9.66` (`100%`) | `+8.93` (`100%`) | `+6.81` (`100%`) |
| **`kairos_v03_softmax`** | **Mute Chronicle `h=2`** | **`+8.82` (`100%`)** | **`+8.52` (`100%`)** | **`+8.10` (`100%`!)** |
| **`kairos_v03_softmax`** | Mute Pure-NoPE `h=0,1` | `+1.43` (`68%`) | `+1.27` (`60%`) | `+0.37` (`16%`) |
| **`kairos_v041`** | Intact | `+9.39` (`100%`) | `+3.75` (`89%`) | `+0.90` (`37%`) |
| **`kairos_v041`** | **Mute Chronicle `h=2`** | **`+2.85` (`81%`, `-70%`!)** | `+1.75` (`59%`) | **`+1.27` (`48%`↑)** |
| **`kairos_v041`** | **Mute Pure-NoPE `h=0,1`** | **`+3.61` (`95%`!)** | `+1.31` (`45%`) | **`+0.00` (`0%`!)** |

### `Kairos v0.4.2` Final Scorecard (`123.89M`, `7,630` steps, `Seed 0`, `0` NaNs, `$2.10`)
- **`D1a 16k` RAW `dCF = +8.12` nats (`10.91 → 10.38 → 9.61 → 8.56 → 8.12`, `98.4%` raw / `99.2%` cal-neutral)** — **NEW ALL-TIME RECORD** (`+1.31` nats over `v0.3`, **`9.0×`** over `v041`!)
- **`Python All = 1.5852`** (`ind8 = 2.7275`, `ind12 = 2.8269`) — **NEW ALL-TIME RECORD** (`-0.013` vs `v0.3`, `-0.026` vs equal-step RoPE!)
- **`D2b` `distant_only_bigram = +0.4255` (`2.5356` NLL)** & **`distant_only_rare_unigram = +0.3466`** — **NEW ALL-TIME RECORDS**
- **`FineWeb 5M = 3.4526`** (`-0.0309` vs `RoPE@7630`, `-0.0138` vs `RoPE@8200`) · **`WT-103 = 58.30`** · **`LAMBADA = 17.39% / 144.16` PPL** (`-25.9` PPL vs `RoPE@7630`)
- **`16kQ4` RAW `= 3.3280`** (`tr2k = +0.0569`, `t = +4.75`) · **`nvDistMass = 0.00399`** (`-73%` vs `v0.3`) · **`true_swa_nonvault(W=2048) = +0.00010` nats** (`4.29×` lossless serving KV: `77.31 → 18.02 GB`)
- **Chronicle X-ray (`10/10` alive in dead-zoned sweet spot):** `g_chron = 0.26–0.46` (pausing on ~65% of filler tokens!), clean alternating `lam_chron` (`even = 0.0015–0.0022`, `odd = 0.0004–0.0006`).
- **KV `16k`:** `46.9%` all-time highest total recall (`12.5%` latest, `34.4%` stale, `6.2%` untouched — vs `RoPE+SSMax` `0.0% / 0.0%` raw & `1.6% / 0.0%` YaRN). Stale polarity stayed inverted solely because B1 Torque-EMA paused so effectively (`g ≈ 0.35`) that `0.35 × 0.0019 = 0.00067` was still `2.6×` gentler in token space than `v0.3`'s `0.00175` against `+8.12`-nat Pure-NoPE `5:1` stale writes.
- **Speed:** `375.8k / 300.4k / 196.1k` tok/s (`1,490s` train — only `+3.5%` end-to-end wall time over `v031_b1`).
- **Verdict:** **`Kairos v0.4.2` is LOCKED as our `124M` flagship** — ready for 3-seed confirmation and **`350M` (`16:4` GQA, `T=4,096`, `Muon + WSD`)** scaling.


