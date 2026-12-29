# Pre-Registration: Phase 0 (`kairos-lm`) — `124M` Seed-0 SOTA Hybrid & Deep-Floor Pre-Flight

- **Date:** `2026-12-29`
- **Status:** LOCKED BEFORE ANY GPU EXECUTION
- **Repository:** `/Users/peterwei/wokshop/kairos-lm` (strictly isolated; zero modifications to frozen sibling paper repos `state-gated-rope`, `helical-mrope`, `gauge-sequence-models`, `gauge-gdn`)
- **Compute Budget:** **`~$9.00–$11.50` Modal H100** (`4` strictly parameter-matched `124M` arms × `500M` tokens, Seed 0 + full diagnostic suite + `~$0.10` smoke; hard ceiling **`$14.00`**). Multi-seed (`s1, s2`) and `350M/1.2B` Chinchilla scaling remain strictly gated on clearing `K0-G0..K0-G4`.

---

## 1. Scientific Questions (De-Risking `350M`/`1.2B` Chinchilla Scaling)

Two open empirical questions separate our frozen 2026 papers (`state-gated-rope v0.6.10`, `gauge-sequence-models v1.1.0`, `gauge-gdn v1.0`) from a unified frontier hybrid LLM:

1. **Q1 — Does fixing `v0.6.7` "Shadow Vaults" + SOTA Output Gating unlock positive `16k` all-target context gain in Softmax Event-Clock Attention?**
   Zero-retrain `12×12` attention audits (`state-gated-rope v0.6.7`, `D2a/D2b`) showed unfloored deep linear heads (`L2–L11`, `h=3..6`) drifted into unscaled shadow vaults causing **`80.5%`** of remaining fixed-`16k` interference, while `T+1` virtual sinks (`C3`) absorbed only `0.016%` mass at `+28%` wall-time overhead. Enforcing strict positive floors ($\varepsilon_h \ge \varepsilon_{\min} > 0$, $\lambda_h \ge \lambda_{\min} > 0$) on all non-vault heads across **all** layers (`L0..L11`) plus `QK-RMSNorm`, Qiu et al. (2025) query-dependent output consult gating (zero `T+1` concat), and vault-only `SSMax` ($\log(1+t/64)$) directly tests this causal fix.
2. **Q2 — Does a `3:1` FLA `Gated DeltaNet` + Deep-Floored Kairos Event-Clock Softmax hybrid beat both `3:1` FLA `GDN + NoPE` (`Qwen3-Next`/`Kimi-Linear` SOTA control) and `100%` Softmax at `4×` smaller KV cache?**
   Combining `9` $O(1)$ FLA `GDN` layers (with `fp32` recurrent state hygiene and slow-alpha protection `h=8,9`) with `3` Deep-Floored Role-Split Kairos Softmax layers (`L3, L7, L11`) has never been tested.
3. **Q3 — Does fixing the legacy `5.0 rad` ungated bug in `Gauge-GDN` unlock a text+code $SO(3)$ wedge inside the `3:1` hybrid?**
   Legacy `gauge-gdn` Phase 2 ran ungated full-angle (`5.0 rad`) $SO(3)$ across `8/12` heads on all `9` linear layers, hurting `16k` prose (`3.625` vs. `3.579`). Replacing it with **half-angle (`< 2.5 rad < π`) sparse-gated `V-only` $SO(3)\oplus 1$** (initialized quiet at $\sigma(-2) \approx 0.12$) on just `4/12` linear heads (`h=8..11`) gives a clean, final text+code litmus test for $SO(3)$ inside linear LM layers.

---

## 2. Four Strictly Parameter-Matched `124M` Arms (`<= 0.02%` Spread, `d_ff % 16 == 0`)

All four arms share an identical `12L, d_model=768, n_heads=12, d_head=64, V=50304` weight-tied GPT-2 BPE SwiGLU backbone (`~123.59M` matched params, `d_ff % 16 == 0` on every layer via `compute_matched_layer_dffs`, identical `RMSNorm`, identical `0.02 / sqrt(24)` residual init, identical `QK-RMSNorm`, identical Qiu output consult gate initialized at `b=+2.0`, and identical `SSMax` query scaling `1 + softplus(s_h) * log(1 + t/64)`):

| Arm (`124M`, `Seed 0`, `500M` tok `85/15`) | Macro Mix | Linear Layers (`9L`) | Softmax Layers (`12L` or `3L`) |
|---|---|---|---|
| **1. `kairos_softmax_deepfloor`** | `100%` Softmax (`12L`) | — | `L0–L1` Deep-Floored EMA + `L2–L11` Deep-Floored Linear Role-Split Q/K (`60+4` Dekker, `QK-Norm` on `0:60`, Vault `SSMax`, Output Gate) |
| **2. `hybrid3to1_gdn_nope_gated`** *(SOTA Control)* | `3:1` Hybrid (`9L` + `3L`) | `9` Stock FLA `GDN` (`ShortConv1d(4)`, `L2-SiLU`, slow-`α` `h=8,9`, `HeadRMSNorm`) | `3` (`L3, L7, L11`) Pure `NoPE` + `QK-Norm` + `SSMax` + Output Gate |
| **3. `kairos_hybrid3to1`** *(Config A Candidate)* | `3:1` Hybrid (`9L` + `3L`) | Identical `9` Stock FLA `GDN` | `3` (`L3, L7, L11`) Kairos Deep-Floored Role-Split Q/K EMA (`60+4` Dekker, `QK-Norm` on `0:60`, Vault `SSMax`, Output Gate) |
| **4. `kairos_hybrid3to1_so3`** *(Fixed-$SO(3)$ Probe)* | `3:1` Hybrid (`9L` + `3L`) | `9` FLA `GDN` with **half-angle `<2.5 rad` sparse-gated `V-only` `SO(3)⊕1`** on `h=8..11` (fused Triton `gauge-sequence-models` kernel) | Identical `3` (`L3, L7, L11`) Kairos Deep-Floored Role-Split Q/K EMA |

### Deep-Floor Anti-Shadow-Vault Invariant (Enforced Across Every Kairos Softmax Layer)
- **Vault heads (`h = 0, 1, 2`):** Hard zero floor $\varepsilon_h \equiv 0$, $\lambda_{\min} = 0$ (init $\lambda \in [0.0005, 0.0012]$) + `SSMax` on content dims `0:60`.
- **Discourse heads (`h = 3..9`):** Strict positive floor $\varepsilon_h = 0.15 + 0.85\sigma(\text{logit}_h)$ and $\lambda_h = 0.004 + \mathrm{softplus}(\eta_h)$, guaranteeing $\ge 8.6$ nats minimum helical decay at $\Delta t = 14{,}336$.
- **Syntactic rulers (`h = 10, 11`):** Strict positive floor $\varepsilon_h = 0.50 + 0.50\sigma(\text{logit}_h)$ and $\lambda_h = 0.015 + \mathrm{softplus}(\eta_h)$.

---

## 3. Data, Optimization, & Unified Apples-to-Apples Evaluation Suite

- **Read-Only Shards (`state-gated-rope-fineweb-cache` -> `/cache/fineweb_edu_gpt2`):**
  - Exact same `85%` `train_505M.bin` (FineWeb-Edu) + `15%` `train_python_85M_preflight.bin` (Python) mixture and RNG streams (`rng(1000 + 31*seed)`, `py_rng(2000 + 31*seed)`) as `gauge-gdn` Phase 2 and `gauge-rope` Stage 2.
  - Schedule: `7,630` steps × `65,536` tok/step (`micro_bs=32`, `grad_accum=2`, `seq_len=1024`) = **`500.0M` tokens**, `AdamW(lr=6e-4 -> 6e-5 cosine, warmup=200, betas=(0.9, 0.95), wd=0.1; wd=0.0 on 1D/norms/biases/clocks/Lie generators)`, `grad_clip=1.0`, `bf16` autocast + `torch.compile`.
  - Checkpoints & results written exclusively to `kairos-lm-vol` (`/vol/kairos_p0_124m/`).
- **Unified Post-Training Audit (Reloaded `bf16` Checkpoint with `fp32` 1D/clock/gauge params):**
  1. `FineWeb-Edu` (`1.31M` & full disjoint `5M`), `WikiText-103` test, `LAMBADA-OpenAI` acc/PPL.
  2. Exact GPT-2 BPE **Stratified Python** (`Py All`, `indent >= 8`, `indent >= 12`, `rep4`, `rep8`).
  3. **Unprobed Long-Context Extrapolation:** `T = 4k, 8k, 16k` stream LM + `n=64` single-doc `16k` (`raw` and `+vault_mscale`).
  4. **Position-Matched `intact_16k` vs. `mask2k` All-Target NLL (`n=64` docs):** Split into `all_target`, `distant_only_bigram`, and `non_bigram_complement`.
  5. **Direct Softmax Distant Attention-Mass Audit (`D2a`):** Measures `vault (0:3)` vs. `non-vault (3:12)` distant attention mass (`n < 14,336`) across every softmax layer to verify zero shadow vaults.
  6. **Full-16k-Filler-Clean Neutral-Calibrated Counterfactual Distant-Fact Recall (`D1a`, `n=128` pairs on `64` docs across `1k, 2k, 4k, 8k, 16k`):** Logs both `X_0_neutral` and `X_0_nobind` calibrated side & both-way accuracy with 64-doc clustered SEs.
  7. **Unadapted `3-shot` Multi-Key KV Overwrite (`1k, 4k, 8k, 16k`)** (`overwritten` & `untouched`).
  8. **Zero-Retrain Causal Knockouts on Arm 4:** `KO_abelianize_rank1` (`I2b`) and `KO_zero_gauge` on `FineWeb 1.31M`, `Python stratified`, and `4k` stream LM.
  9. **H100 Throughput (`tok/s` at `T=1k, 4k, 16k`) & Exact 12-Layer KV/State Memory Footprint (`B=32, T=64k`).**

---

## 4. Pre-Registered Binary Pass / Kill Gates (`K0-G0 .. K0-G4`)

- **`K0-G0` (Pre-Flight & Stability):** `d_ff % 16 == 0` everywhere, total param spread `<= 0.02%`, `0.000000` causality leak, `0` dead weights, `0` NaNs over `7,630` steps, and H100 smoke forward/backward parity verified before launch.
- **`K0-G1` (Shadow-Vault Elimination — Arm 1 & Arm 3):** On `D2a` (`16k`, `n=64` docs), non-vault heads (`h=3..11`) across all Kairos softmax layers hold mean distant mass **`<= 0.03`** (vs. `0.18–0.58` shadow vaults in unfloored `v0.6.7`), and Arm 1 cuts `mask2k - intact_16k` all-target interference by **`>= 50%`** relative to `v0.6.7` (`-0.0450` nats -> `>= -0.0225` nats, ideally `> 0.0`).
- **`K0-G2` (SOTA Hybrid Advantage — Arm 3 vs. Arm 2 Control):** At equal `4×`-lower KV cache, `kairos_hybrid3to1` stays within `<= +0.010` nats of `hybrid3to1_gdn_nope_gated` on `FineWeb 5M` AND beats Arm 2 by **`>= +10 pp`** on `16k` neutral-calibrated `D1a` both-way counterfactuals OR **`>= +10 pp`** on `16k` KV-overwrite untouched/overwritten recall OR **`>= 0.025` nats** on `doc16k Q4` / `distant_only_bigram`.
- **`K0-G3` (Hybrid vs. Full Softmax Pareto — Arm 3 vs. Arm 1 & Wall-Clock RoPE):** `kairos_hybrid3to1` stays competitive with `kairos_softmax_deepfloor` on `FW 5M` & `Py All` (`<= +0.025` nats) while delivering `4×` smaller KV cache and strong `16k` retrieval (`>= 50%` `D1a` calibrated both-way or `>= 70%` `16k` KV recall).
- **`K0-G4` (Fixed-$SO(3)$ Text+Code Litmus — Arm 4 vs. Arm 3):** `kairos_hybrid3to1_so3` stays within `<= +0.010` nats of Arm 3 on `FW 5M` AND improves `Py All` or `Py >=12-indent` by **`>= 0.015` nats** with `I2b` rank-1 abelianization hurting Python cleanly (`>= +0.015` nats). **Kill Rule:** If Arm 4 is neutral or regresses `16k` prose, permanently exclude $SO(3)$ from pure-text `3:1` linear layers (retaining $SO(3)$ strictly for 3D/multimodal/embodied streams) and promote Arm 3 or Arm 1 cleanly.
