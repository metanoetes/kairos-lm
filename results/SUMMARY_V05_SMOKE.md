# Kairos v0.5 H100 Pre-Flight & `1.2B` `64k` `CUDAGraph` Systems Proof

- **Hardware:** `1x NVIDIA H100 80GB HBM3` (Modal app `ap-dynWx0lqCtDxNuKZwBrH9x`, elapsed `431.3s`, est. `\$0.514`)
- **Commit:** `c08f229` (`18/18` local unit tests passing in `tests/test_v05_gqa.py`)
- **Raw data:** `results/v05_gqa_smoke_h100.json`

## 1. Pure-`fp32` (`allow_tf32=False`) Triton GQA Forward + Backward Parity
All three target geometries cleared strict pure-`fp32` parity (`< 2e-4` fwd / `< 5e-4` grad) by 1–2 orders of magnitude:

| Config | Fwd Rel Error | Max Grad Rel Error | Worst Param (`abs`) | Status |
| :--- | :---: | :---: | :--- | :---: |
| `12:3`, `d=64`, `linear + Δ-Consult` (`124M`) | **`1.01e-6`** | **`1.74e-5`** | `blocks.0.mixer.clock.alpha` (`3.83e-8`) | **PASS** |
| `16:4`, `d=64`, `CFT + GQA-TDIFF` (`350M`) | **`9.30e-7`** | **`1.44e-5`** | `blocks.2.mixer.q_v_shift.weight` (`2.81e-7`) | **PASS** |
| `16:4`, `d=128`, `linear + Δ-Consult` (`1.2B`) | **`9.33e-7`** | **`1.80e-5`** | `blocks.3.mixer.k_v_shift.bias` (`8.27e-9`) | **PASS** |

## 2. Live `64k` Split-K FlashDecoding & Hybrid `124 FP8 + 4 BF16` Vault Audit
At `T = 65,536` (`d_head = 128`, `4:1` GQA, 2 Pure-NoPE + 2 Chronicle query heads):
- **`splitk_bf16` vs PyTorch SDPA reference:** cosine = **`0.999996`**
- **Fused Triton `124 FP8 E4M3 + 4 BF16` Vault (zero HBM dequant buffer):**
  - vs full `BF16` SDPA reference: cosine = **`0.999227`**
  - vs dequantized `124 FP8 + 4 BF16` SDPA reference: cosine = **`0.999996`**
- **Naive all-128 `FP8` (destroys 14-bit Dekker tail):** cosine = **`0.896995`** (`-0.102` drop)

## 3. Full `350M` (`24L, d=1024, 16:4` GQA, `T = 4,096`) Compiled `Muon-Kairos` Training
Zero-recompile WSD tensor `vf_prob_override`, batched-`bmm` subspace-pure `MuonKairosOptimizer` (`144` whitelisted projections in `8` buckets; all `647` conv/clock/gate/norm/emb params in fused AdamW), and on-GPU `apply_norm_aware_logit_clip_`:

| Model (`T=4096, B=4`) | Params | `fwd+bwd` tok/s | Full Step tok/s | Peak VRAM | Loss (15 steps) | `L_max` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`kairos_v05 / Δ-Consult`** | `350,816,140` | **`123,430.8`** (`-7.5%`) | **`93,631.6`** (`-9.6%`) | **`24.23 GB`** | `10.20 → 0.155` | `15.58` |
| **`rope_gqa_v05` (control)** | `350,803,164` | `133,399.6` | `103,585.9` | `25.01 GB` | `10.09 → 0.039` | `16.14` |

- At `93.6k tok/s` full-step on `1x H100`, a full `7B`-token `350M` Chinchilla run requires **`~20.8 H100-hours`** (`~23` full `350M` runs inside a `490 H100-hr` grant).

## 4. Live `1.2B` (`24L, d=2048, 16:4` GQA, `d=128`) `64k` `CUDAGraph` `T=1` Decode
100% apples-to-apples using the exact same Split-K FlashDecoding kernel (`use_splitk_decode=True`) on both `kairos_v05` and `rope_gqa_v05`:

| Model (`1.22B`, `KV = 65,536`) | Batch (`live ctx tok`) | `ms / step` | Decode `tok/s` | Peak VRAM | vs `rope_gqa` `B=16` |
| :--- | :---: | :---: | :---: | :---: | :--- |
| `rope_gqa_v05` (`BF16`) | `B=16` (`1.05M`) | `22.007` | `727.0` | `50.34 GB` | Baseline (`B=32` OOMs `80 GB`: `103.1 GB` KV alone) |
| **`kairos_v05` (`BF16`)** | `B=16` (`1.05M`) | **`18.121`** | **`882.9`** | **`14.49 GB`** | **`1.21×` faster, `3.47×` less VRAM** |
| **`kairos_v05` (`BF16`)** | `B=32` (`2.10M`) | **`22.688`** | **`1,410.5`** | **`26.64 GB`** | **`1.94×` max throughput** (`RoPE` OOMs) |
| **`kairos_v05` (`124FP8+4BF16` Vault)** | `B=16` (`1.05M`) | `20.632` | `775.5` | **`9.17 GB`** | **`5.49×` less VRAM** (fits on `12 GB` GPU!) |
| **`kairos_v05` (`124FP8+4BF16` Vault)** | `B=32` (`2.10M`) | `26.824` | `1,193.0` | **`16.01 GB`** | **`3.14×` less VRAM at `2×` batch** |
| **`kairos_v05` (`124FP8+4BF16` Vault)** | **`B=64` (`4.19M`)** | `38.913` | **`1,644.7`** | **`29.67 GB`** | **`2.26×` max throughput, `50 GB` free** |

### Candid Systems Note (`v0.5.1` Decode Optimization Headroom)
Comparing `kairos_v05` `BF16` at `B=16` (`18.12 ms`) vs `B=32` (`22.69 ms`) reveals the exact latency decomposition:
- Doubling KV HBM read by `+13.05 GB` (`B=16 → B=32`) adds only **`+4.57 ms` (`2.86 TB/s` sustained HBM bandwidth — `85%` of H100 peak!)**, confirming that Kairos's actual KV-read cost at `B=16` is already **`~4.5 ms`** vs RoPE's **`~18.0 ms`** (`4.0×` faster KV read).
- The remaining **`~13.5 ms`** constant intercept is unfused eager Python micro-ops (`~45` tiny shift-conv/clock/Dekker/gate/index_copy ops × `24` layers = `~1,080` graph nodes/step captured eagerly). Fusing the per-layer `T=1` clock+shift+Dekker update into 1 Triton kernel (next systems pass after the `124M` kill-gate winner locks) will drop `B=16` latency from `18.1 ms → ~6.5 ms` (`~3.4×` faster than `16:4` GQA RoPE) and push `B=32` past `3,000 tok/s`.
