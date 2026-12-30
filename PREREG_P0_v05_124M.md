# Pre-Registration: `124M` (`12:3` GQA + `Muon-Kairos` + WSD) `Kairos v0.5` 4-Arm Kill-Gate Shootout

- **Date:** `2026-12-29`
- **Status:** LOCKED BEFORE ANY GPU EXECUTION (coordinated with sibling thread `kairos05`, using unified `kairos_lm/v05_gqa.py`, `kairos_lm/triton_dekker_gqa.py`, and `kairos_lm/muon_kairos.py`)
- **Parent:** [`results/SUMMARY_P0_TRUTH_SERUM.md`](results/SUMMARY_P0_TRUTH_SERUM.md) (locked `124M` MHA flagship `kairos_v042`)
- **Compute Budget:** **`~$8.50`** (`4` parallel H100 runs × `~22–26 min`, `7,630` steps = `500.0M` tok, `85%` FineWeb-Edu + `15%` Python, `Seed 0`; hard ceiling `$10.50`).

---

## 1. Scientific Rationale: De-Risk Every `v0.5` Bet at `100×` Lower Cost Before `350M / 1.2B`

At `124M` (`12L, d_model=768, H_q=12, H_kv=3, d_head=64`), **`12:3` GQA** matches the **exact `4:1` query-to-KV group geometry** of `16:4` GQA (`350M / 1.2B`):
- **`L0–L1` (`kairos_early`):** `0` Vaults; `3` Deep-Floored EMA KV groups (`2` Discourse + `1` Ruler), `W=2048` ring-evictable, Detached Discourse `clock + lam` VF.
- **`L2–L11` (`kairos_vault`):**
  - `KV Group 0` (1 Global Zero-RoPE Vault KV head) shared across `Q_0, Q_1` (Pure-NoPE, `λ = 0`, full `SSMax`) + `Q_2, Q_3` (Dual-Rate B1 Torque-EMA Chronicle, static `τ` default per Truth-Serum proof!) — **all 4 heads share ONE `V_0` Value subspace at `0` extra KV bytes**.
  - `KV Groups 1–2` (`1` Discourse + `1` Ruler, `W=2048` ring-evictable, Detached Discourse `clock + lam` VF).
- **Serving KV (`B=32, 64k`):** Drops from `77.31 GB` (`12:12` MHA) / `18.02 GB` (`v0.4.2`) → **`~6.4 GB` BF16 / `~3.4 GB` Hybrid FP8+BF16** (`12×–23×` vs. MHA!).
- **Optimizer & Schedule (identical across all 4 arms):** Subspace-pure **`MuonKairosOptimizer`** (`w_q, w_k, w_v, o_proj, w_gate_up, w_down` in Muon `lr=0.015, wd=0.01`; all clocks, convs, norms, gates, scalars, embeddings in AdamW `lr=6e-4, wd=0.0`), **Norm-Aware Logit Clipping (`tau_clip = 80.0`)**, and **WSD Schedule (`2%` warmup, `88%` stable, `10%` cosine decay + linear VF anneal `0.30 → 0.0`)**.

---

## 2. Exact Four-Arm Kill-Gate Factorial (`Seed 0`, `7,630` Steps = `500.0M` Tok)

| Arm ID | `preset_v05_config("124m", ...)` | Hypothesis Tested |
|---|---|---|
| **`v05_124m_base`** | `chron_decay="linear", arb_mode="none"` | Clean `4:1` Shared-K GQA Dual-Rate Linear + `Muon-Kairos` + WSD baseline |
| **`v05_124m_dconsult`** | `chron_decay="linear", arb_mode="delta_consult"` | **Auditor 2 (`§3 ⊂ §4` + Constraint #4):** Post-attention Vault–Chronicle cosine disagreement gate (`120` scalars at `12L` / `264` at `24L`, `0` KV bytes) |
| **`v05_124m_tdiff`** | `chron_decay="linear", arb_mode="gqa_tdiff"` | **Auditor 1 (Temporal `DIFF-V2`):** Pre-attention query-gated subtraction `y_fast ← ρ_fast y_fast − γ(x) y_nope_ref` (`0` KV bytes) |
| **`v05_124m_cft`** | `chron_decay="cft_powerlaw", arb_mode="none"` | **Auditor 2 (Physics Papers 1 & 3):** CFT Scale-Free Power-Law Dekker `log(1 + C_t / 32)` (`0` KV bytes, `< 12` nats at `1M` tok) |

---

## 3. Binary Kill-Gates (`V05K-G1 .. V05K-G5`)

- **`V05K-G1` (`4:1` GQA + `Muon-Kairos` + WSD Scaling Gate vs. Locked `v0.4.2` MHA):**
  - `v05_124m_base` finishes with `0` NaNs, `0` Dynamo breaks, `FW5M <= 3.455` (matching/beating `v0.4.2`'s `3.4526` despite `4×` smaller KV!), `Python All <= 1.592`, `16kQ4 <= 3.340`, `D1a 16k >= 95%` raw (`dCF >= +6.0`), `nvDM <= 0.006`, and exact `true_swa_nonvault(W=2048) <= +0.002` nats.
- **`V05K-G2` (`Δ-Consult` Kill-Gate — `v05_124m_dconsult` vs. `v05_124m_base`):**
  - **PASS** iff `3-shot 16k KV` (prefix and/or suffix) improves `overwritten_acc` by `>= +3.0 pp` OR improves `latest/stale` ratio by `>= +30%`, with non-zero learned `delta_consult_w_abs >= 0.05`, `FW5M / 16kQ4` regression `<= +0.002` nats, and `D1a 16k` regression `<= 1.0 pp`. Otherwise **KILL `Δ-Consult`**.
- **`V05K-G3` (`GQA-TDIFF` Kill-Gate — `v05_124m_tdiff` vs. `v05_124m_base`):**
  - **PASS** iff `3-shot 16k KV` (prefix and/or suffix) improves `overwritten_acc` by `>= +3.0 pp` OR improves `latest/stale` ratio by `>= +30%`, with `FW5M / 16kQ4` regression `<= +0.002` nats and `D1a 16k` regression `<= 1.0 pp`. Otherwise **KILL `GQA-TDIFF`**.
  - *(If BOTH `Δ-Consult` and `GQA-TDIFF` pass, promote strictly the cleaner/stronger winner — never stack both without an interaction test.)*
- **`V05K-G4` (`CFT Power-Law Dekker` Kill-Gate — `v05_124m_cft` vs. `v05_124m_base`):**
  - **PASS** iff `v05_124m_cft` beats `v05_124m_base` on `16kQ4` (`<= -0.005` nats) OR `3-shot 16k KV` (`>= +3.0 pp` / `+30%` `latest/stale` ratio) while holding `FW5M` within `<= +0.003` nats and `D1a 16k >= 95%` raw. Otherwise **KILL CFT Power-Law** and lock Dual-Rate Linear `C_t`.
- **`V05K-G5` (Promotion Rule to `350M / 1.2B` Grant Compute):**
  - Lock ONLY the surviving `V05K` winners into `Kairos v0.5` (`16:4` GQA, `350M → 1.2B`, `T=4,096`, `Muon-Kairos`) and hand the exact verified configuration back to `kairos05` for grant scaling.
