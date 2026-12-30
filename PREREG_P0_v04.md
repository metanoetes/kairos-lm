# Pre-Registration Addendum `v0.4` (`kairos-lm`): `v0.3.1` Speed/Bug Fixes + Consciousness-Informed vs. Minimalist Shootout

- **Date:** `2026-12-29`
- **Status:** LOCKED BEFORE ANY GPU EXECUTION
- **Parent:** [`PREREG_P0_v03.md`](PREREG_P0_v03.md) & [`results/SUMMARY_P0_v03.md`](results/SUMMARY_P0_v03.md) (commit `2436b2d`)
- **Compute Budget:** **`~$0.40`** H100 speed smoke + saved-checkpoint `true_swa_nonvault` / `YaRN(apply_mscale=False)` re-audit, followed by **`~$8.00–$9.00`** `4`-arm `124M` Seed-0 parallel H100 shootout (`500M` tok each; hard ceiling **`$12.00`**).

---

## 1. Scientific Motivation (Dual Independent Adversarial Audits of `v0.3`)

Two fresh, independent `Gemini Neon (XHigh)` audits (Auditor A: pure ML systems + full portfolio + 2025–2026 literature; Auditor B: identical empirical base + formal geometry from the author's consciousness/memory-engine writings) converged on **4 verified systems/math bugs** in `v0.3` and yielded **4 testable architectural hypotheses**:

### A. Locked Systems & Fair-Control Fixes (`v0.3.1` — Shared Across All Arms)
1. **Speed Surgery (`343.4k / 276.5k` → `>= 405k / 305k` tok/s = `>= 0.93×` RoPE):**
   - Replace `20` cuDNN `nn.Conv1d(188, g=188)` + `40` `.transpose(1,2)` copies with **transpose-free causal 4-tap shift-add** on `(B, T, d_v)`.
   - Unify `q_norm_chron`/`q_norm_nv` (and `k_norm_*`) into a single per-role `HeadRMSNorm(60)` (`6 → 4` norms/layer); fuse `L0–L1` `qkv + u_proj` (`2,592 = 162 × 16`); compute `apply_clock_rotary_qk_f32` `cos/sin` **once** per layer skipping Chronicle (`24/24 → 12/12` trig ops); delete dead `v_full.contiguous()` and redundant `fp32` `torch.cat`s inside `dekker_60_4_qk_pack`.
2. **Fix Un-Detached Vault-Forcing `4×` Perverse Gradient Bug:**
   - In `v0.3`, `lam_eff = lam_nv * 4.0` pushed `4×`-amplified downward gradients into `lam_nv` on 30% of sequences, dragging `lam_nv` down `-28%` (`nvDistMass` tripled `0.0051 → 0.0149`, max leak `L4 h4 = 0.1494`) and blinding `L0–L1` (`0` vaults) and syntactic rulers `h=10,11` (`Py ind12` dipped `+0.023`).
   - **Exact Fix:** Apply Vault-Forcing ONLY on `L2+` Discourse heads (`h = n_vault .. H - n_ruler - 1`) with detached forced branch: `lam_eff = torch.where(m_bool, (4.0 * lam_disc).detach(), lam_disc)`.
3. **Retire `3:1` GDN Hybrids & Drop `+vm` on `kairos_v03.1+`:**
   - `kairos_v03_softmax` strictly Pareto-dominated `3:1` GDN across every quality metric AND serving KV (`18.02 GB` vs `19.39 GB`), and `RAW` beat `+vm` (`3.3205` vs `3.3448`).
4. **Airtight Eval Additions (Re-audited on Saved `v0.3` Checkpoints for `$0.40`):**
   - Add **true token-wise causal `SWA(W=2048)` non-vault eviction** (`true_swa_nonvault` across all `t ∈ [0..16383]`, not just block-local boundary `14336`) in `eval_suite.py` / `model.py`.
   - Re-audit saved `softmax_rope_gated_ssmax` (`7,630` & `8,200`) under **`Peng Eq. 18 YaRN(apply_mscale=False)`** (eliminating `SSMax × YaRN mscale²` `3.93×` double-sharpening).

### B. Architectural Hypotheses Tested Head-to-Head (`124M`, `Seed 0`, `500M` tok `85/15`, 100% Unmodified FA3)
- **Bounded Log-Space Linear Chronicle (Auditor A):** Fixes `g_chron = 0.9999` / `lam → 0.0025` collapse via `lam_chron = 0.00015 * exp(sigmoid(eta) * log(0.0015 / 0.00015))` and `b_init = 0.0`.
- **B1 — Dead-Zoned `1`-Head (`d_g=16`) Torque-EMA Chronicle (Auditor B):** Reference-based novelty (`c_t = <u_t, S_{t-1}>`) with dead-zoned Torque gate `g = tanh(κ · softplus_4(τ - c_t))` and `lam_chron ∈ [0.0001, 0.0006]` (pauses on filler/whitespace; ticks on topic shifts & key overwrites).
- **B2 — Complex Paired Conjunctive Vault Binding (Auditor B):** On top of transpose-free 4-tap shift-add, adds zero-init paired complex multiplication `α_bind ⊙ RMSNorm_pair(z_t ⊗_C h_prev)` (`3.7K` params, `<0.2%` tok/s) for single-cycle `(key, cue)` phrase binding.
- **B3a — Key-Folded Bounded `Aji` Salience (`b_n ∈ (-4, +4)`, Auditor B):** Folded free into Chronicle `k_tail` (`60+4`) + `62+2` Pure-NoPE tail, breaking `QK-RMSNorm`'s uniform-norm filler dilution in ONE fused `2,256 = 141 × 16` WGMMA GEMM (`0` extra KV bytes).
- **B3b — Direct `V_0` Value Residual (`ResFormer`, Both Auditors):** `v_l = (1 - σ(β_l)) v_l + σ(β_l) v_0` (`132` scalars, `0` extra KV bytes, `<0.3%` speed).

---

## 2. Four Strictly Parameter-Matched `124M` Shootout Arms (`<= 0.02%`, `% 16 == 0` Everywhere)

| Arm (`124M`, `Seed 0`, `7,630` steps, `500M` tok `85/15`) | Vault Conv / Binding | Chronicle (`h=2`) | Salience / `V_0` Res | Fused `L2-L11` GEMM | Serving KV (`B=32, 64k`, `W=2048` SWA) |
|---|---|---|---|---:|---:|
| **1. `kairos_v031`** *(Auditor A Clean Anchor)* | Shift-add 4-tap | Bounded Log-Space Linear | None | `2,224` (`139×16`) | `18.02 GB` |
| **2. `kairos_v031_b1`** *(A vs. B Chronicle Duel)* | Shift-add 4-tap | **B1 Torque-EMA (`d_g=16`)** | None | `2,240` (`140×16`) | `18.02 GB` |
| **3. `kairos_v04_full`** *(Full B1+B2+B3a+B3b)* | Shift-add + **B2 Complex `⊗_C`** | **B1 Torque-EMA (`d_g=16`)** | **B3a `b_n` + B3b `V_0`** | `2,256` (`141×16`) | `18.02 GB` |
| **4. `kairos_v031_noconv_vres`** *(Anti-Bloat Challenger)* | **None (`0` convs)** | Bounded Log-Space Linear | **B3b `V_0` only** | `2,224` (`139×16`) | `18.02 GB` |

*(All 4 arms share `L0–L1` `0`-vault fused `2,592` EMA, Detached Discourse-Only Vault-Forcing, sharp Vault `SSMax`, and Qiu Output Consult Gate.)*

---

## 3. Binary Pass / Kill Gates (`V04-G0 .. V04-G4`)

- **`V04-G0` (Speed & True SWA Recovery — Smoke Gate Before Full Training):**
  - All 4 arms pass `% 16 == 0` on every GEMM, `<= 0.02%` param parity, `0.0` causality leak, `0` dead weights, `0` NaNs;
  - `kairos_v031` reaches **`>= 395k tok/s` (`>= 0.90×` RoPE)** at `1k` and **`>= 295k tok/s`** at `4k` in pure PyTorch (closing `v0.3`'s `343k` regression; Tier-2 Triton kernel optional if `4k < 310k`);
  - Saved `kairos_v03_softmax` checkpoint clears **true token-wise `SWA(W=2048)`** eviction within **`<= +0.003` nats** of intact `16k` NLL.
- **`V04-G1` (`v0.3.1` Bug-Fix Proof — `kairos_v031` vs. `v0.3`):**
  - Detached Discourse-Only VF cuts `nvDistMass` from `0.0149` → **`<= 0.0075`** (`nv_maxh <= 0.08`) AND restores `Py ind12 <= 2.830`, while holding `D1a 16k` RAW `both_way >= 98%` (`dCF >= +6.0`), `16kQ4 RAW <= 3.325`, `FW 5M <= 3.455`, and true `SWA(W=2048) <= +0.003` nats.
- **`V04-G2` (Chronicle Duel — `kairos_v031_b1` vs. `kairos_v031`):**
  - B1 Torque-EMA promotes ONLY if `>= 6/10` layers remain unsaturated (`g_chron ∈ [0.15, 0.70]`), `3-shot 16k` RAW KV improves by `>= +3 pp` (`>= 22%`, `>= 1.8:1` latest>stale) OR `16kQ4` / `Py ind12` beats `kairos_v031` cleanly at `<= 2%` speed cost.
- **`V04-G3` (Full `v0.4` vs. Anti-Bloat Minimalist — `kairos_v04_full` vs. `kairos_v031` & `kairos_v031_noconv_vres`):**
  - `kairos_v04_full` promotes ONLY if it beats BOTH `kairos_v031` AND `kairos_v031_noconv_vres` on `FW 5M` (`<= 3.445`) OR `16kQ4` (`<= 3.305`) AND `3-shot 16k` RAW KV (`>= 22%`, `acc > stale`), while holding `tok/s >= 0.96× kairos_v031` and `true_swa_nonvault <= +0.003` nats.
  - Conversely, if `kairos_v031_noconv_vres` matches `kairos_v031` within `0.005` on `FW 5M` / `16kQ4` and holds `D1a 16k >= 95%`, delete Vault convs permanently for speed and simplicity!
- **`V04-G4` (Chinchilla Flagship Lock):**
  - The Pareto-winning arm locks immediately for 3-seed `124M` confirmation against true equal-wall-clock fair `RoPE` controls (`YaRN(apply_mscale=False)` + non-SSMax `YaRN(apply_mscale=True)`), then scales to **`350M` (`16:4` GQA, `d_head=64`, `12.0 GB` KV) / `1.2B` (`16:4` GQA, `d_head=128`, `12.4 GB` `FP8+BF16` KV)** with `Muon + WSD`.
