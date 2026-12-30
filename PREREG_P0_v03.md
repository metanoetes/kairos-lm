# Pre-Registration Addendum `v0.3` (`kairos-lm`): Surgical Upgrades to `Kairos` + Fair-Control Bug Fixes

- **Date:** `2026-12-29`
- **Status:** LOCKED BEFORE ANY GPU EXECUTION
- **Parent:** [`PREREG_P0_v02.md`](PREREG_P0_v02.md) & [`results/SUMMARY_P0_v02.md`](results/SUMMARY_P0_v02.md) (commit `aa04fdd`)
- **Compute Budget:** **`~$8.50–$9.50` Modal H100** (`4` parallel `124M` arms × `500M`–`537M` tokens, Seed 0 + full diagnostic suite; hard ceiling **`$12.00`**).

---

## 1. Scientific Motivation (Triggered by Fresh Independent Adversarial Audit of `v0.2`)

An independent adversarial audit of `v0.2` (`results/p0_v02_124m_seed0.json`) confirmed that `kairos_v02`'s core wins are real (zero causality leaks, `D2a` exact-vs-FA3 parity `< 1e-4`, `nvDistMass` suppressed `153×`/`73×`, and serving-time `W=2048` eviction of non-vault heads costing only `+0.00096` nats at `16k`!), while exposing **3 control/systems bugs** and **2 root-cause architectural bottlenecks**:

### A. Mandatory Fair-Control & Systems Fixes
1. **Fix Peng et al. (2023) Eq. 18 Static YaRN ramp (`kairos_lm/clock_ops.py`):** `v0.2` ramped linearly in `rotations` instead of linearly in dimension index `i` (log-frequency space), over-interpolating pairs `i = 7..17` by ~3× and inflating `softmax_rope_gated` (+ YaRN) local `2k` NLL at `T=16k` by `+0.123` nats. `v0.3` implements exact Peng Eq. 18 log-frequency dimension ramping + exact `q & k` `mscale^2`, and removes rotary-vs-NoPE energy skew in `partial_rope_sota` `+vm`.
2. **Close `SSMax` & equal-wall-clock confounds on the SOTA Full-Attention control:** Add matched per-head learned `SSMax` to `softmax_rope_gated_ssmax` across all 12 heads AND run BOTH an equal-step (`7,630` steps) AND an equal-wall-clock (`8,200` steps, `+7.5%` tokens) control arm in parallel.
3. **Fix WGMMA misalignment & optimizer hygiene:** Fuse `vault_qkv` + misaligned `nv_qkv` (`1656 % 16 == 8`) into a single WGMMA-aligned (`% 16 == 0`) QKV GEMM (`2208` on `L0–L1`, `2224` on `L2–L11`, zero `V` `torch.cat`), unify `no_decay`/`fp32_keep` param predicates (`u_proj`, `v_q_conv`, `v_k_conv`, `ssmax_log_tau`), and replace broad `"alpha"` matching with `"clock.alpha"` so GDN `alpha_proj` and `beta_proj` are treated identically. Always report **`raw_both_way_acc`** and **`delta_cf`** alongside `cal_neutral` and `cal_nobind`.

### B. Four Surgical `Kairos v0.3` Upgrades (100% Unmodified FlashAttention / FLA, `d_ff % 16 == 0`)
1. **Depth-Gated Vault Placement (`0` Vaults on `L0–L1`) + Causal Residual `ShortConv1d(k=4)` on Vault `Q, K` (`L2–L11`):**
   - `L0–L1` ran `0.905` uniform BoW averaging on raw unigrams; switching `L0–L1` to `12` Deep-Floored Kairos EMA heads (`qkv = 2208 % 16 == 0`) gives `+33%` early local capacity and makes `L0–L1` 100% ring-evictable (`4.29×` total serving KV cut: `77.3 → 18.0 GB` at `B=32, 64k`!).
   - On `L2–L11`, a residual causal depthwise `Conv1d(k=4, padding=3)` on Vault `Q, K` (`h = 0..2`) before `QK-RMSNorm` builds multi-token phrase keys (`~15K` params total, `< 0.5%` tok/s).
2. **Whole-Stack "Vault-Forcing" Stochastic Non-Vault Decay Boost (Training-Only, `0` params, `0%` speed cost):**
   - In `v0.2`, `kairos_v02_softmax` suffered a `6.5×` `D1a` cliff at `1k → 2k` (`+8.69 → +1.33`) because non-vault heads `h=3..9` (`3-nat reach = 847` tok) free-rode on `T_train = 1024` induction.
   - During `self.training` only, draw a per-sequence mask `m ~ Bern(0.30)` shared across all layers (`(B, 1, 1)`) and multiply non-vault `lam` by `(1.0 + 3.0 * m)` (shrinking `h=3` `1/e` from `282 → 70` tok on 30% of sequences so 100% of `Δt > 150` retrieval gradient concentrates onto Vaults `h=0..2`). Eval uses `m = 0`.
3. **`2` Pure-NoPE Global Vaults (`h=0,1`) + `1` Zero-RoPE Slow-Decay "Chronicle" Vault (`h=2`) + Sharp Per-Head `SSMax`:**
   - Bridges the `850 → 16,000`-token spectral dead zone that killed `16k` multi-write KV (`1.6%/3.1%` in `v0.2`): `h = 0, 1` remain Pure-NoPE (`64` dims, `λ = 0`) for infinite-horizon untouched lookup, while `h = 2` is a **Zero-RoPE Chronicle Vault** (`60` content + `4` Dekker tail, **`inv_freq = 0`**, `eps_min = 0.0`, `lam_min = 0.0002`, `lam_init = 0.0008`, `1/e ≈ 2k–6k` tok) for filler suppression and `latest > stale` recency without rotary wraparound.
   - Sharp per-head `SSMax`: `mult_h(t) = exp(log_tau_h) * (1.0 + softplus(s_h) * log1p(t / 16.0))` (`log_tau_init = 0.0`, `s_init = 0.18`), applied strictly to content dims (`0:64` on `h=0,1`; `0:60` on `h=2` so Dekker tail `60:64` stays exact).
4. **Fused WGMMA-Aligned QKV (`2208` / `2224`) + Hybrid `lin_gate` MLP Refund (`+643K` params) + GQA-Ready `exact_r_eff` Dekker:**
   - Fuses `qkv` into one `% 16 == 0` GEMM with contiguous `V` (zero `V` `torch.cat`).
   - On `kairos_v03_hybrid3to1`, replaces `3 × EMA u_proj` on `L3, L7, L11` with `clock_mode="linear"`, refunding `+643K` params (`+272` total `d_ff`) directly back to SwiGLU MLP.

---

## 2. Four Strictly Parameter-Matched `124M` Shootout Arms (`<= 0.02%` vs. `123.89M`, `d_ff % 16 == 0`, `qkv % 16 == 0`)

| Arm (`124M`, `Seed 0`, `85%` FW + `15%` Py) | Steps (`Tok`) | Architecture | Serving State (`B=32, 64k`, `W=2048` NV Ring) |
|---|---:|---|---:|
| **1. `kairos_v03_softmax`** | `7,630` (`500M`) | `L0-L1`: `12` Deep-Floor EMA (`2208`); `L2-L11`: `2` NoPE + `1` Zero-RoPE Chronicle + `ShortConv1d(4)` + Sharp `SSMax` + `9` Deep-Floor Linear (`2224`) + Vault-Forcing | **`18.02 GB`** (`4.29×`↓ vs. `77.3 GB`) |
| **2. `softmax_rope_gated_ssmax`** *(Fair Equal-Step SOTA)* | `7,630` (`500M`) | `12L` Standard RoPE + `QK-Norm` + Qiu Output Gate + **Matched Sharp `SSMax`**; audited raw AND with **Fixed Peng Eq. 18 YaRN** | `77.31 GB` |
| **3. `softmax_rope_gated_ssmax`** *(Fair Equal-Wall-Clock SOTA)* | `8,200` (`537M`, `+7.5%`) | Identical to Arm 2, given `+7.5%` extra steps to match/exceed `kairos_v03_softmax` H100 wall-clock seconds | `77.31 GB` |
| **4. `kairos_v03_hybrid3to1`** | `7,630` (`500M`) | `9L` FLA `GDN` + `3L` (`L3,7,11`) `kairos_v03` Linear (`+643K` MLP refund, `2` NoPE + `1` Chronicle + `ShortConv1d(4)` + Vault-Forcing) | **`5.35 GB`** (`14.4×`↓; `19.39 GB` un-evicted) |

---

## 3. Binary Pass / Kill Gates (`V03-G0 .. V03-G3`)

- **`V03-G0` (Systems, Alignment, & Speed Parity):**
  - Every `qkv`, `o_proj`, `w_gate_up`, `w_down` is `% 16 == 0`, param parity `<= 0.02%`, `0.000000` causality leak, `0` dead weights, `0` NaNs, Peng Eq. 18 YaRN verified in unit tests, and `kairos_v03_softmax` compiled H100 throughput reaches **`>= 0.92×`** `softmax_rope_gated_ssmax` (`>= 405k / 310k tok/s` at `1k / 4k`, closing `v0.2`'s `-16.8%` `4k` slowdown).
- **`V03-G1` (`kairos_v03_softmax` Star Upgrade vs. `v0.2`):**
  - `D1a 16k` raw `delta_cf >= +2.0` (`>= 4×` over `v0.2`'s `+0.48`), `raw_both_way_acc >= 60%` (vs. `24.2%`), `cal_neutral >= 90%`;
  - `D2b` raw `trunc2k − 16k >= +0.025` nats (vs. `+0.0118`), `nvDistMass <= 0.015`, AND serving-time ring eviction `mask_nonvault_only − intact <= +0.003` nats (verifying lossless `4.29×` KV compression);
  - `3-shot` `16k` KV-overwrite `>= 12%` with `acc > stale_err` (vs. `v0.2`'s `1.6%/3.1%`);
  - Short-context quality held or improved: `FW 5M <= 3.462`, `Py ind12 <= 2.830`.
- **`V03-G2` (Bulletproof Fair-SOTA Beating — `kairos_v03_softmax` vs. Fixed `softmax_rope_gated_ssmax`):**
  - Beats equal-step (`7,630`) AND remains ahead/competitive (`<= +0.005` nats) against equal-wall-clock (`8,200`) `softmax_rope_gated_ssmax` on `FW 5M`, `WT-103`, `LAMBADA`, and `Python`, while beating **both raw and Fixed Peng Eq. 18 YaRN** on `doc16k Q4`, `trunc2k − 16k`, and `D1a 16k` — at `4.29×` lower serving KV!
- **`V03-G3` (Hybrid MLP Refund & Recency — `kairos_v03_hybrid3to1` vs. `v0.2` & `Qwen3-Next`):**
  - Drops `FW 5M` from `3.5273` → **`<= 3.519`** (matching/beating `Qwen3-Next` `partialrope` `3.5192`), holds `nvDistMass <= 0.015`, `trunc2k − 16k >= +0.050`, `D1a 16k >= 98%`, and flips `3-shot 16k` KV-overwrite to `acc > stale_err` (reversing `v0.2`'s `10.9% vs 19.5%` inversion).
