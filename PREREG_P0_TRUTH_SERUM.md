# Pre-Registration: `124M` Area-Chair Truth Serum (`Kairos v0.4.2b` vs. Two Lethal Anti-Confound Controls)

- **Date:** `2026-12-29`
- **Status:** LOCKED BEFORE ANY GPU EXECUTION
- **Parent:** Dual Independent Deep Audits (`Auditor 1` Pure-ML + `Auditor 2` Physics/Consciousness/AI) of [`results/SUMMARY_P0_v04.md`](results/SUMMARY_P0_v04.md)
- **Compute Budget:** **`~$6.30`** (`3` parallel H100 runs × `~25–30 min`, plus `~$0.08` 60s H100 smoke check; hard ceiling `$8.50`).

---

## 1. Exact Three-Arm Truth-Serum Design (Zero Confounds, Zero Strawmen)

All 3 arms share identical `12L, d_model=768, H=12, d_head=64, V=50304` GPT-2 BPE SwiGLU backbone, strict **`% 16 == 0` WGMMA alignment** on every Linear GEMM, **`<= 0.02%` param parity** around `123.89M`, `85%` FineWeb-Edu + `15%` Python (`Seed 0`), `QK-RMSNorm`, Qiu et al. (2025) query-conditioned output consult gating, **`V_0` Value Residual (`ResFormer`, `L1–L11`)**, AND **`Canon-B + B2` (`VaultShiftConv4` on `L2–L11`)**:

1. **`kairos_v042b` (`7,630` steps = `500.0M` tok):**
   - Exact `kairos_v042` (`L0–L1` Deep-Floored EMA + `L2–L11` `2` Pure-NoPE + `1` Depth-Stratified B1 Torque-EMA Chronicle + `7` Discourse + `2` Rulers, fused single-launch Triton `triton_dekker.py`, Inductor-fused `2+2` `bf16` B2 shift-conv on `3` Vaults), **plus the 2 verified zero-param bugfixes**:
     1. **Fully-Detached VF (`clock` + `lam`):** Detaches BOTH `lam_vf` AND `clock_vf` on forced Chronicle + Discourse heads (`L0–L11`), eliminating the `6×–13×` VF gradient leak that crushed `g_chron` (`0.695 → 0.368`) in `v0.4.2`.
     2. **Bounded-Window Chronicle `SSMax`:** Restores learned `s_chron` on Chronicle with bounded effective length `N_eff(t) = t / (1 + lam_ch.detach() * t)` (`10` scalars total; restores `16k` peak sharpness while saturating at `1/lam_ch` at `128k–1M`).
2. **`headwise_swa512_nope_canon_v0` (`7,630` steps = `500.0M` tok) — Lethal Gemma-3 / iRoPE Head-Split Control:**
   - Identical `L0–L1` (`0` Vaults: `12` hard `SWA(512)` RoPE + `SSMax`) and `L2–L11` (`3` global Pure-NoPE + `SSMax` + identical `Canon-B + B2` `VaultShiftConv4` + `9` hard `SWA(512)` RoPE + `SSMax`), + `V_0` Value Residual + Qiu consult gate.
   - **Zero event clocks, zero Dekker tails, zero Vault-Forcing, zero RoPE OOD extrapolation (`Δt < 512`), `13.38 GB` native `SWA(512)` serving KV (`5.78×` vs MHA)!**
   - *Tests the sharpest Area-Chair question:* Do Kairos's continuous event clocks + B1 Torque-EMA + Dekker decay actually beat a clean hard `SWA(512) + Pure-NoPE` head split when given the exact same `Canon-B + B2 + V_0`?
3. **`rope_ssmax_canon_v0` (`9,200` steps = `602.9M` tok = true `1.204×` equal wall-clock) — Anti-Confound Fair SOTA RoPE Control:**
   - Standard `12`-head RoPE + `QK-RMSNorm` + `SSMax` + Qiu consult gate + **`Canon-B + B2` (`VaultShiftConv4` on ALL `12` heads' Q & K on `L2–L11`)** + **`V_0` Value Residual (`L1–L11`)**, trained for **`+20.4%` extra tokens** matching exact `train_wall_sec` (`1,490s / 1,238s`).
   - Audited under **ALL THREE**: `RAW`, **`Peng Eq. 18 YaRN(apply_mscale=True)`**, AND **`Peng Eq. 18 YaRN(apply_mscale=False)`** — including **`Horizon 4k/8k/16k` under BOTH YaRNs** and **both prefix-demo and suffix-demo `3-shot KV`**!

---

## 2. Binary Truth-Serum Gates (`TS-G1 .. TS-G5`)

- **`TS-G1` (`v0.4.2b` Bugfix Verification vs. `v0.4.2`):**
  - `g_chron` rebounds into healthy `[0.50, 0.85]` (`>= 8/10` layers unsaturated), `WT-103` recovers `<= 57.0` PPL (vs `58.30`), `D2b maskV_nbig >= -0.003` (vs `-0.0137`), `D1a 16k` holds `dCF >= +7.0` (`>= 96%` raw), AND `3-shot 16k KV` (prefix and/or suffix) improves `latest/stale` ratio over `v0.4.2` (`12.5/34.4 = 0.36×`).
- **`TS-G2` (Beating the Anti-Confound Equal-Wall-Clock RoPE Control `rope_ssmax_canon_v0@9200`):**
  - `kairos_v042b` (`500M` tok, `RAW`) holds **in-distribution parity** against `rope_ssmax_canon_v0` (`603M` tok, `+20.4%` extra tokens + full `12`-head Canon-B + `V_0`: `FW5M <= +0.010`, `Py All <= +0.005`), **demolishes** best-of-(RAW, YaRN-T, YaRN-F) on `16kQ4` (`<= -0.20` nats), `Horizon 16k Q4` (`<= -0.15` nats), `D2b tr2k` (`>= +0.045` vs negative RoPE), and `D1a 16k` (`>= 96%` raw vs `< 25%`), AND achieves lossless `true_swa_nonvault(W=2048)` (`<= +0.002` nats → `4.29×` KV compression).
- **`TS-G3` (Beating the Lethal Head-Wise Gemma-3 Control `headwise_swa512_nope_canon_v0`):**
  - `kairos_v042b` beats `headwise_swa512_nope_canon_v0` on at least **3 of 4** core dimensions where continuous event clocks + B1 Chronicle should dominate hard `SWA(512) + Pure-NoPE`:
    1. In-distribution LM & code (`FW5M <= -0.005` OR `Py All <= -0.005` OR `WT-103 <= -1.0` PPL),
    2. `16k` single-doc `Q4` & `D2b tr2k` (`16kQ4 <= -0.010` nats),
    3. `3-shot 16k KV` (prefix & suffix `overwritten_acc` and `latest/stale` polarity — where `headwise_swa512` has NO Chronicle head to break Pure-NoPE's `5:1` stale superposition!),
    4. `D2b distant_only_bigram` (`>= +0.02`) without regressing `D1a 16k` (`>= 96%` raw).
- **`TS-G4` (Strict Systems Hygiene):** `0` NaNs, `0` Dynamo breaks, `true_swa_nonvault(W=2048) <= +0.002` nats, `nvDistMass <= 0.006`.
- **`TS-G5` (Decision Rule):**
  - **If `TS-G1..G4` PASS:** Run `2` additional paired seeds (`Seeds 1, 2`, `~$8.40`) of `kairos_v042b` vs. the stronger control to lock a bulletproof 3-seed `124M` table, OR advance directly into `Kairos v0.5` (`350M`, `16:4` GQA, `Muon`) for grant compute!
  - **If `headwise_swa512_nope_canon_v0` ties/beats `kairos_v042b` on LM/16kQ4:** Immediately extract *why* (e.g., soft Dekker vs hard SWA window, or whether `B1 Chronicle` + `GQA-TDIFF`/`Δ-Consult` is the unique differentiator) BEFORE writing `Kairos v0.5`.
