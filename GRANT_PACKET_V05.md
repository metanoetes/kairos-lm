# Compute Grant Application Packet — `Kairos v0.5.1` + 3-Paper TMLR Wave-1 Trilogy

Ready-to-paste plain-text fields (no raw LaTeX `$` or backticks inside copy-paste boxes) for all 5 target compute portals:
1. **Modal for Builders / Research (`research@modal.com`)** — `$2,000–$4,000` staged H100 credits
2. **Nebius AI Builder Program** — `~580` H100 GPU-hours (`1x8 H100` node, 3 days)
3. **Lambda Research Grant** — `$3,500–$5,000` H100 cloud credits
4. **Prime Intellect Fast Compute Grants** — surgical follow-up (`490` H100 GPU-hours, `~$1,500`)
5. **Google TPU Research Cloud (TRC)** — factual milestone addendum (`v5e-64` / `v4-64` 30-day slice)

---

## 0. Complete MIT Open-Source Portfolio (4 Repos + 3 TMLR Manuscripts)

Replace `[DOI_1A]`, `[DOI_1B]`, `[DOI_2]`, `[DOI_KAIROS]` after minting Zenodo DOIs (or link the GitHub Release PDFs directly):

| Repo | Scope / Venue Target | Headline Verified Proof | Link |
| :--- | :--- | :--- | :--- |
| **`kairos-lm`** (`v0.5.1`) | **`350M → 1.22B` GQA Flagship** | Beats matched `12:3` RoPE+Muon (`-0.031` FW5M, `-0.037` Py, `-0.342` `16kQ4`, `99.2%` vs `3.9%` `D1a 16k`), beats Gemma-3 `SWA+NoPE` `4/4`, `350M` `99.3k` tok/s (`~19.6 H100-hrs/7B`), live `1.22B` `64k` `CUDAGraph` **`2.22×` faster & `3.47×` less VRAM (`BF16`)**, **`9.25 GB` at `B=16`** and **`3,026 tok/s` at `B=64` (`4.19M` ctx tokens in `30.0 GB`, `3.51×` max throughput)** via `124FP8+4BF16` Vault | `https://github.com/metanoetes/kairos-lm` · `[DOI_KAIROS]` |
| **`state-gated-rope`** | Wave-1 Paper 1A (**TMLR**, 14p) | `22.6B` LM tokens across 1D text/code/speech, 14-bit Dekker tail in unmodified FA3, Prop-2 deep-floor + `OLMo-2-1B` lock-in proof | `https://github.com/metanoetes/state-gated-rope` · `[DOI_1A]` |
| **`helical-mrope`** | Wave-1 Paper 1B (**TMLR**, 15p) | `82M–197M` DROID/robot video world models, `89%–94%` zero-mask PhysKV eviction, `0/96` post-pause freezes, `5/5` fresh held-out Stage-17 pass, `52` public HF checkpoints | `https://github.com/metanoetes/helical-mrope` · `[DOI_1B]` |
| **`gauge-sequence-models`** | Wave-1 Paper 2 (**TMLR**, 19p) | Unified non-Abelian `SO(3)+1` parallel transport inside unmodified FA3 (`Gauge-RoPE`) & FLA (`Gauge-GDN`), `+3.10 to +3.92 dB` over Abelian `SO(2)` on 40 unseen `360°` panoramas, `4.57×` `64k` `CUDAGraph` decode | `https://github.com/metanoetes/gauge-sequence-models` · `[DOI_2]` |

---

## 1. Portal #1 — Modal for Builders / Research (`research@modal.com`)

- **Ask:** `$2,000–$4,000` staged H100 credits (Stage 1 `350M` Chinchilla milestone -> unlock Stage 2 `1.22B` scaling) + optional Modal engineering blog post.
- **Subject:** `Kairos v0.5.1 + 3 TMLR papers built 100% on Modal H100s — staged Research/Builders credits`

```text
Hi Modal team,

I am an independent AI researcher (Modal profile: metanoetes) who has built and audited my entire 2026 long-context sequence architecture program serverlessly on Modal H100s across four MIT-licensed repositories — three manuscripts now submitted to TMLR plus our unified scaling flagship, Kairos v0.5.1:

1. Kairos-LM v0.5.1 (https://github.com/metanoetes/kairos-lm): A 4:1 GQA Event-Clock Softmax Transformer with shared-K Zero-RoPE Vaults (Pure-NoPE + Dual-Rate Linear Chronicle + GQA-TDIFF), deep-floored ring-evictable local heads, subspace-pure Muon-Kairos, and 100% unmodified FlashAttention.
   - 124M matched 12:3 GQA control (500M tok, 85% FineWeb-Edu + 15% Python, Muon+WSD): beats matched 12:3 RoPE+SSMax+V0+Qiu+Muon by -0.0314 nats on FineWeb 5M (3.4615 vs 3.4929), -0.0370 nats on Python (1.5835 vs 1.6205), -0.342 nats on unseen 16k docs (3.3313 RAW vs 3.6735 RAW / 3.7347 YaRN), and +9.49 nats on 16k counterfactual retrieval (99.2% raw / 100% cal vs 3.9% best YaRN), with lossless W=2048 ring eviction (-0.00014 nats) and 3.33x-5.87x smaller KV cache. Also beats a matched Gemma-3 head-split SWA(512)+NoPE+Canon control across 4/4 axes while training 7.2% faster.
   - Live H100 350M & 1.22B (16:4 GQA, 64k) proof (modal_v05_smoke.py): pure-fp32 Triton parity <1.8e-5; 350M T=4096 full-step Muon-Kairos at 99.3k tok/s (91.8% of RoPE using 0.80 GB less VRAM -> ~19.6 H100-hrs per 7B-token Chinchilla run); live symmetric compiled Split-K CUDAGraph 1.22B decode at 64k is 2.22x faster at 3.47x less VRAM in BF16 (8.37 ms / 14.49 GB vs 18.56 ms / 50.34 GB at B=16), fits B=16 64k in 9.25 GB (2.13x faster, 5.44x less VRAM) via fused 124 FP8 + 4 BF16 Vault (0.99924 cosine vs 0.897 naive FP8), and reaches 3,025.6 tok/s at B=64 64k (4.19M live context tokens in 30.01 GB = 3.51x RoPE's max H100 throughput, where RoPE OOMs 80 GB at B=32).

2. Wave-1 TMLR Trilogy (MIT code, raw JSONs, reproducible modal_*.py harnesses):
   - State-Gated RoPE (22.6B LM tokens, 1D event clocks & 14-bit Dekker FA3): https://github.com/metanoetes/state-gated-rope | [DOI_1A]
   - Helical M-RoPE (197M robot video world models, 94% zero-mask KV eviction, 52 HF checkpoints): https://github.com/metanoetes/helical-mrope | [DOI_1B]
   - Gauge Sequence Models (unified SO(3)+1 parallel transport in unmodified FA3 & FLA): https://github.com/metanoetes/gauge-sequence-models | [DOI_2]

I am applying for staged Modal for Builders / Research credits ($2,000-$4,000):
- Stage 1 (~$450, ~100 H100-hrs): Pre-registered 350M (16:4 GQA, T=4096, 8B tokens/arm) Chinchilla comparison of Kairos v0.5.1 vs RoPE GQA and Gemma-3 Head-Split SWA+NoPE on 85% FineWeb-Edu + 15% Python (zero-shot 64k RULER, RepoBench, D1a/D2).
- Stage 2 (~$1,600-$3,000, ~380 H100-hrs, gated on Stage 1 clearing kill gates): 1.22B (16:4 GQA, 28B tokens) flagship open-weight MIT release with Kairos-Serve 4M-token single-H100 inference.

I would also love to co-author a Modal engineering post showcasing how an independent researcher built custom Hopper Triton kernels, ran >22B tokens, and served 4.19M live 64k tokens on one H100 serverlessly on Modal.

Best,
Peter Wei
peterwei.org
```

---

## 2. Portal #2 — Nebius AI Builder Program (`~580` H100 GPU-Hours) & Portal #3 — Lambda Research Grant (`$3,500–$5,000` H100 Credits)

- **Project Title:** `Kairos v0.5.1: Event-Clock Role-Split 16:4 GQA Transformers with Lossless 7x KV Compression Inside Unmodified FlashAttention (350M & 1.22B Chinchilla Scaling)`

```text
Abstract & Preliminary Proof:
Standard RoPE advances phase by uniform token index and degrades past training length, while hard Sliding-Window Attention + NoPE hybrids (Gemma-3 / Llama-4 style) sacrifice in-distribution language/code modeling and require multi-mask attention dispatches. Building on three completed MIT-licensed TMLR manuscripts totaling >22.6B LM tokens and >6.2M robot video frames (state-gated-rope [DOI_1A], helical-mrope [DOI_1B], gauge-sequence-models [DOI_2]), we introduce Kairos v0.5.1 (https://github.com/metanoetes/kairos-lm): a 4:1 GQA Event-Clock Transformer running inside 100% unmodified FlashAttention with write-once KV caches, depth-gated shared-K Zero-RoPE Vaults (Pure-NoPE + Dual-Rate Linear Chronicle + zero-KV-byte GQA-TDIFF), deep-floored ring-evictable local heads, and subspace-pure Muon-Kairos.

Verified live H100 results (0 NaNs, 18/18 preflight tests, pure-fp32 Triton parity <1.8e-5):
1. 124M Matched 12:3 GQA Shootout (500M tok, 85% FineWeb-Edu + 15% Python, Muon+WSD): Kairos v0.5.1 (GQA-TDIFF) beats matched 12:3 RoPE+SSMax+V0+Qiu+Muon by -0.0314 nats on FineWeb 5M (3.4615 vs 3.4929), -1.25 PPL on WikiText-103 (59.19 vs 60.44), -0.0370 nats on Python (1.5835 vs 1.6205), -0.342 nats on unseen 16k documents (3.3313 RAW vs 3.6735 RAW / 3.7347 YaRN), and +9.49 nats on 16k counterfactual retrieval (99.2% raw / 100% calibrated vs 3.9% best YaRN), with lossless W=2048 ring eviction (-0.00014 nats) and 3.33x-5.87x smaller KV cache. In our companion Truth-Serum audit, Kairos also beats a matched Gemma-3 head-split SWA(512)+NoPE+Canon control across 4/4 axes while training 7.2% faster.
2. Live 350M & 1.22B (16:4 GQA, 64k) Systems Proof on 1x H100: 350M (T=4096) full-step Muon-Kairos reaches 99.3k tok/s (91.8% of RoPE using 0.80 GB less VRAM -> ~19.6 H100-hrs per 7B-token Chinchilla run). In symmetric compiled Split-K CUDAGraph T=1 decode at 64k, 1.22B Kairos BF16 is 2.22x faster at 3.47x less VRAM than 16:4 GQA RoPE at B=16 (8.37 ms / 14.49 GB vs 18.56 ms / 50.34 GB) and hits 2,567 tok/s at B=32 (26.64 GB, where RoPE OOMs 80 GB at 103.1 GB KV alone). Fused 128B-aligned 124 FP8 E4M3 + 4 BF16 Vault quantization preserves 0.99924 attention cosine at 64k (vs 0.897 naive all-FP8), fits B=16 64k in 9.25 GB (2.13x faster, 5.44x less VRAM), and serves B=64 64k (4.19M live context tokens) at 3,025.6 tok/s in 30.01 GB (3.51x RoPE's max H100 throughput, 50 GB still free).

Compute Request (~580 H100 GPU-hours on Nebius / $3,500-$5,000 H100 credits on Lambda):
- Stage 1 (~110 H100-hrs): 350M (24L, d=1024, 16:4 GQA, T_train=4096, 8B non-overlapping tokens/arm on 85% FineWeb-Edu + 15% StarCoder Python) pre-registered factorial comparing RoPE+SSMax+YaRN, Gemma-3 Head-Split SWA+NoPE, and Kairos v0.5.1 (GQA-TDIFF), audited zero-shot out to 64k on RULER, RepoBench, D1a/D2, and standard LM evals.
- Stage 2 (~420 H100-hrs): 1.22B (24L, d=2048, 16:4 GQA, 28B tokens/arm) Chinchilla flagship training (RoPE GQA vs Kairos v0.5.1) + open MIT release of all checkpoints, Triton kernels, raw JSON logs, and 4M-token single-H100 Kairos-Serve inference demo.
```

---

## 3. Portal #4 — Prime Intellect Fast Compute Grants (ONE Surgical Follow-Up Email)

- **When to send:** Once all 3 Wave-1 Zenodo DOIs + `kairos-lm` `v0.5.1` tag are live AND `>= 4–5` business days after your initial submission. Do NOT re-submit the form.
- **To:** `contact@primeintellect.ai`
- **Subject:** `Update (3 TMLR papers + Kairos v0.5.1 1.22B 64k 2.22x/3.51x H100 proof): 490 H100-hr Grant`

```text
Hi Prime Intellect team,

Following up briefly on my Fast Compute Grant application ("Helical State-Gated RoPE: 350M & 1.2B Chinchilla Scaling", submitted [ORIGINAL_DATE]). Since submitting, all three Wave-1 MIT papers have been finalized for TMLR, and we synthesized their findings into our unified 16:4 GQA scaling flagship, Kairos v0.5.1:

1. Kairos-LM v0.5.1 (https://github.com/metanoetes/kairos-lm | [DOI_KAIROS]):
   - 124M matched 12:3 GQA Muon+WSD shootout: beats matched 12:3 RoPE GQA by -0.0314 nats on FineWeb 5M, -0.0370 nats on Python (1.5835 vs 1.6205), -0.342 nats on unseen 16k docs (3.3313 RAW vs 3.6735 RAW / 3.7347 YaRN), and +9.49 nats on 16k counterfactual retrieval (99.2% vs 3.9% best YaRN) with lossless W=2048 ring eviction (-0.00014 nats) and 3.33x-5.87x smaller KV; also beats Gemma-3 head-split SWA(512)+NoPE+Canon 4/4 while training 7.2% faster.
   - Live H100 350M & 1.22B proof: 350M T=4096 full-step Muon-Kairos hits 99.3k tok/s (~19.6 H100-hrs per 7B Chinchilla run, 0.80 GB less VRAM than RoPE); symmetric compiled Split-K CUDAGraph 1.22B decode at 64k runs 2.22x faster at 3.47x less VRAM in BF16 (8.37 ms / 14.49 GB vs 18.56 ms / 50.34 GB at B=16) and reaches 3,025.6 tok/s at B=64 64k (4.19M live tokens in 30.01 GB = 3.51x max RoPE throughput) via fused 124 FP8 + 4 BF16 Vault (0.99924 cosine).
2. Wave-1 TMLR Trilogy (MIT code + compiled PDFs + DOIs):
   - State-Gated RoPE (22.6B LM tokens): https://github.com/metanoetes/state-gated-rope | [DOI_1A]
   - Helical M-RoPE (197M video world models, 52 HF checkpoints): https://github.com/metanoetes/helical-mrope | [DOI_1B]
   - Gauge Sequence Models (unified SO(3)+1 in unmodified FA3 & FLA): https://github.com/metanoetes/gauge-sequence-models | [DOI_2]

The compute request remains unchanged at 490 H100 GPU-hours (~$1,500) — now even more efficient at ~19.6 H100-hrs per 350M Chinchilla arm, covering Stage 1 350M (8B tok factorial) and Stage 2 1.22B (28B tok flagship) with full MIT open-weight release.

Best,
Peter Wei
peterwei.org
```

---

## 4. Portal #5 — Google TPU Research Cloud (TRC) Milestone Addendum

- **To:** `trc-support@google.com` (factual update ONLY, once DOIs are live; do NOT re-submit the Google Form).
- **Subject:** `Application Addendum (3 TMLR Papers + Kairos v0.5.1 16:4 GQA Scaling Architecture): Peter Wei`

```text
Hello TRC team,

Sharing a brief factual milestone update for my pending TRC application ("Helical State-Gated RoPE: 350M & 1.2B Chinchilla Scaling", submitted [ORIGINAL_DATE] under [YOUR_GCP_EMAIL]):

1. All three Wave-1 MIT companion manuscripts are complete and submitted to TMLR with public code and permanent DOIs:
   - State-Gated RoPE (22.6B LM tokens, 1D event clocks + OLMo-2-1B lock-in proof): https://github.com/metanoetes/state-gated-rope | [DOI_1A]
   - Helical M-RoPE (197M video world models, 94% zero-mask KV eviction, 52 HF checkpoints): https://github.com/metanoetes/helical-mrope | [DOI_1B]
   - Gauge Sequence Models (non-Abelian SO(3)+1 in unmodified FA3 & FLA + pure-JAX jax_graded_gqa_128.py): https://github.com/metanoetes/gauge-sequence-models | [DOI_2]
2. We synthesized these findings into Kairos v0.5.1 (https://github.com/metanoetes/kairos-lm | [DOI_KAIROS]), a 16:4 GQA Event-Clock Transformer with lossless W=2048 ring eviction that beats matched 12:3 RoPE GQA+Muon (-0.0314 FineWeb 5M, -0.0370 Python, -0.342 unseen 16k docs, 99.2% vs 3.9% 16k counterfactual retrieval) and Gemma-3 head-split SWA+NoPE 4/4, runs inside 100% unmodified attention (directly compatible with our existing JAX/Pallas SplashAttention runner train_jax_tpu_scale.py), and reaches 2.22x faster latency / 3.51x max throughput at 1.22B 64k decode.

All 350M and 1.22B checkpoints, eval logs, and JAX/Pallas/PyTorch kernels will be released openly under MIT. Thank you for considering the application.

Best regards,
Peter Wei
```
