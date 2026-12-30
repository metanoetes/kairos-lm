# Kairos v0.5.1 H100 Pre-Flight & `1.2B` `64k` `CUDAGraph` Systems Proof

- **Hardware:** `1x NVIDIA H100 80GB HBM3` (Modal app `ap-AkHSnQxl89TX4HXB4cvYpA`, est. `\$1.20` including full 6-way `torch.compile` cold builds)
- **Commit:** `0c61a5f` (`18/18` local unit tests passing in `tests/test_v05_gqa.py`)
- **Raw data:** `results/v05_gqa_smoke_h100.json`

## 1. Pure-`fp32` (`allow_tf32=False`) Triton GQA Forward + Backward Parity
All three target geometries cleared strict pure-`fp32` parity (`< 2e-4` fwd / `< 5e-4` grad) by 1–2 orders of magnitude:

| Config | Fwd Rel Error | Max Grad Rel Error | Worst Param (`abs`) | Status |
| :--- | :---: | :---: | :--- | :---: |
| `12:3`, `d=64`, `linear + Δ-Consult` (`124M`) | **`1.01e-6`** | **`1.79e-5`** | `blocks.0.mixer.clock.alpha` (`3.93e-8`) | **PASS** |
| `16:4`, `d=64`, `CFT + GQA-TDIFF` (`350M`) | **`9.30e-7`** | **`1.44e-5`** | `blocks.2.mixer.q_v_shift.weight` (`2.81e-7`) | **PASS** |
| `16:4`, `d=128`, `linear + Δ-Consult` (`1.2B`) | **`9.33e-7`** | **`1.80e-5`** | `blocks.3.mixer.k_v_shift.bias` (`8.27e-9`) | **PASS** |

## 2. Live `64k` Split-K FlashDecoding & 128B-Aligned Hybrid `124 FP8 + 4 BF16` Vault Audit
At `T = 65,536` (`d_head = 128`, `4:1` GQA, 2 Pure-NoPE + 2 Chronicle query heads):
- **`splitk_bf16` vs PyTorch SDPA reference:** cosine = **`0.999996`**
- **Fused Triton 128B-aligned `124 FP8 E4M3 + 4 BF16` Vault (factored `k_sc`/`v_sc`, zero HBM dequant buffer):**
  - vs full `BF16` SDPA reference: cosine = **`0.999238`**
  - vs dequantized `124 FP8 + 4 BF16` SDPA reference: cosine = **`0.999993`**
- **Naive all-128 `FP8` (destroys 14-bit Dekker tail):** cosine = **`0.896995`** (`-0.102` drop)

## 3. Full `350M` (`24L, d=1024, 16:4` GQA, `T = 4,096`) Compiled `Muon-Kairos` Flagship (`GQA-TDIFF`)
Zero-recompile WSD tensor `vf_prob_override`, batched-`bmm` subspace-pure `MuonKairosOptimizer` (`144` whitelisted projections in `8` buckets; conv/clock/gate/norm/emb params in fused AdamW), and on-GPU `apply_norm_aware_logit_clip_` (every `8` steps):

| Model (`T=4096, B=4`) | Params | `fwd+bwd` tok/s | Full Step tok/s | Peak VRAM | Loss (16 steps) | `L_max` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`kairos_v05 / gqa_tdiff`** | `350,789,274` | **`124,452.0`** (`92.3%`) | **`99,276.5`** (`91.8%`) | **`24.21 GB`** | `10.32 → 0.047` | `15.58` |
| **`rope_gqa_v05` (control)** | `350,803,164` | `134,869.5` | `108,116.0` | `25.01 GB` | `10.16 → 0.028` | `16.14` |

- At `99.3k tok/s` full-step on `1x H100`, a full `7B`-token `350M` Chinchilla run requires **`~19.6 H100-hours`** (`~25` full `350M` runs inside a `490 H100-hr` grant) while using **`0.80 GB` less VRAM** than `RoPE`.

## 4. Live `1.22B` (`24L, d=2048, 16:4` GQA, `d=128`) `64k` `CUDAGraph` `T=1` Decode (`Kairos-Serve v0.5.1`)
100% apples-to-apples using symmetric `torch.compile(mode="default")` + custom-op Triton Split-K FlashDecoding (`BLOCK_N=128`) + outer `CUDAGraph` capture on **both** `kairos_v05` (`gqa_tdiff`) and `rope_gqa_v05`:

| Model (`1.22B`, `KV = 65,536`) | Batch (`live ctx tok`) | `ms / step` | Decode `tok/s` | Peak VRAM | vs `rope_gqa` `B=16` |
| :--- | :---: | :---: | :---: | :---: | :--- |
| `rope_gqa_v05` (`BF16`) | `B=16` (`1.05M`) | `18.564` | `861.9` | `50.34 GB` | Baseline (`B=32` OOMs `80 GB`: `103.1 GB` KV alone) |
| **`kairos_v05` (`BF16`)** | `B=16` (`1.05M`) | **`8.370`** | **`1,911.6`** | **`14.49 GB`** | **`2.22×` faster, `3.47×` less VRAM** |
| **`kairos_v05` (`BF16`)** | `B=32` (`2.10M`) | **`12.464`** | **`2,567.4`** | **`26.64 GB`** | **`2.98×` max throughput, `1.49×` lower latency at `2×` batch** |
| **`kairos_v05` (`124FP8+4BF16` Vault)** | `B=16` (`1.05M`) | **`8.699`** | **`1,839.3`** | **`9.25 GB`** | **`2.13×` faster, `5.44×` less VRAM** (fits on `12 GB` GPU!) |
| **`kairos_v05` (`124FP8+4BF16` Vault)** | `B=32` (`2.10M`) | **`12.816`** | **`2,496.9`** | **`16.18 GB`** | **`2.90×` max throughput, `3.11×` less VRAM at `2×` batch** |
| **`kairos_v05` (`124FP8+4BF16` Vault)** | **`B=64` (`4.19M`)** | **`21.153`** | **`3,025.6`** | **`30.01 GB`** | **`3.51×` max throughput, `50 GB` still free** |

- Latency decomposition: Inductor fusion cut Kairos's per-step non-KV overhead from `~13.5 ms → ~4.1 ms` (`>3×` reduction), unlocking **`2.22×` fixed-batch latency speedup** at `B=16, 64k` (`8.370 ms` vs `18.564 ms`), **`2.98×`** throughput at `B=32` (`BF16`), and **`3.51×`** throughput (`3,025.6 tok/s`, `4.19M` live context tokens in `30.01 GB`) at `B=64` (`124FP8+4BF16` Vault).
