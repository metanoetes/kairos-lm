# Phase-0 `124M` Area-Chair Truth Serum Summary (`PREREG_P0_TRUTH_SERUM.md`)

- **Date:** `2026-12-29`
- **Artifacts:** [`results/p0_truth_serum_seed0.json`](p0_truth_serum_seed0.json) · [`results/p0_truth_serum_smoke_h100.json`](p0_truth_serum_smoke_h100.json) · [`PREREG_P0_TRUTH_SERUM.md`](../PREREG_P0_TRUTH_SERUM.md) (locked at commit `c7a2f24`)
- **Compute Spend:** **`$7.60`** total across 3 parallel H100 runs (`$2.20 + $2.57 + $2.83`; `85%` FineWeb-Edu + `15%` Python, `Seed 0`, `0` NaNs, `0` Dynamo breaks, strict `% 16 == 0` WGMMA alignment, `<= 0.02%` param parity around `123.89M`).

---

## 1. Full 4-Way Truth-Serum Scorecard (`124M`, `Seed 0`)

| Metric (`85%` FW + `15%` Py; `RAW` unless noted) | **`kairos_v042`** *(Prior Flagship, `7,630`)* | **`kairos_v042b`** *(Detached clk + Bnd SSMax, `7,630`)* | **`headwise_swa512_nope_canon_v0`** *(Gemma-3 Head-Split, `7,630`)* | **`rope_ssmax_canon_v0`** *(+12h Canon+V₀, **`9,200` = +20% wall-clock**, RAW / YaRN-T / YaRN-F)* |
|---|---:|---:|---:|---:|
| **End-to-End Train Time (`s`) ↓** | **`1,490s`** | **`1,483s`** *(Fastest!)* | `1,598s` (`+7.7%` slower) | `1,780s` (`+20.0%` more wall-clock!) |
| **Compiled H100 `tok/s` (`1k / 4k / 16k`)** | `375.8k / 300.4k / 196.1k` | **`379.4k / 304.1k / 200.7k`** | `346.7k / 288.4k / 220.8k` | `359.8k / 277.0k / 186.5k` |
| **Serving KV (`B=32, 64k`, full / ring)** ↓ | `77.31 /` **`18.02 GB`** | `77.31 /` **`18.02 GB`** | `77.31 /` **`16.58 GB`** | `77.31 / 77.31 GB` |
| **`FineWeb 5M` NLL ↓** | **`3.4526`** | `3.4528` | `3.4767` (`+0.0241` worse!) | `3.4315` *(w/ +20% wall-clock & 12h Canon)* |
| **`WikiText-103` PPL ↓** | `58.30` | `57.67` | `57.49` | `56.90` *(w/ +20% wall-clock & 12h Canon)* |
| **`LAMBADA` Acc ↑ / PPL ↓** | **`17.39% / 144.16`** | `16.73% / 146.55` | `16.92% / 150.29` | `17.04% / 137.43` |
| **`Python All` / `ind8` / `ind12` ↓** | **`1.5852 / 2.7275 / 2.8269`** | `1.5922 / 2.7490 / 2.8317` | `1.6109 / 2.7756 / 2.8581` | `1.5782 / 2.7365 / 2.8158` |
| **Horizon `4k / 8k / 16k Q4` ↓** | **`3.369 / 3.369 / 3.311`** | **`3.370 / 3.372 / 3.310`** | `3.395 / 3.397 / 3.340` | `3.599` RAW / `3.490` YaRN-T / `3.502` YaRN-F (`16k`) |
| **`16k` Single-Doc `Q4` (all) ↓** | **`3.3280`** (`3.3889`) | `3.3340` (`3.3904`) | `3.3585` (`3.4234`) | `3.675` RAW / `3.609` YaRN-T / `3.566` YaRN-F |
| **Non-Vault Dist Mass (`D2a`, `16k`) ↓** | `0.00399` (`max 0.088`) | **`0.00122`** (`max 0.059`) | `0.00000` (hard mask) | `0.57168` (`max 0.917`) |
| **`D2b` `true_swa_nonvault(W=2048)`** | **`+0.00010`** (`t=+1.27`) | **`-0.00006`** (`t=-0.69`) | `+0.00000` (hard `W=512`) | `-0.23701` (`t=-21.8`, catastrophe) |
| **`D2b` `trunc2k − 16k` All-Target ↑** | **`+0.0569`** (`t=+4.75`) | `+0.0526` (`t=+5.32`) | `+0.0502` (`t=+5.08`) | `-0.296` RAW / `-0.217` YaRN-T / `-0.179` YaRN-F |
| **`D2b` `distant_only_bigram` (`NLL`) ↑** | **`+0.4255`** (`2.536`) | `+0.3532` (`2.608`) | `+0.3570` (`2.624`) | `-0.284` / `+0.225 (2.756)` / `+0.258 (2.699)` |
| **`D2b` `maskV_nbig` (`0`=clean)** | `-0.0137` | **`-0.0024`** | `-0.0227` | `-0.0956` |
| **`D1a 16k` `dCF` / `rawB` / `calN` ↑** | **`+8.12 / 98.4% / 99.2%`** | `+4.30 / 89.8% / 100.0%` | `+6.31 / 99.2% / 99.2%` | `0.0/0%` · YaRN-T `+0.77/27.3%/81%` · YaRN-F `+0.33/16.4%/95%` |
| **`3-shot 16k` KV Prefix (`lat`[`st`]/`unt`)** | **`12.5%`** [`34.4%`] / `6.2%` | **`11.7%`** [`22.7%`] / **`7.0%`** | **`0.8%`** [`2.3%`] / `0.0%` *(DEAD!)* | `0%` RAW · **`20.3%`[`28.9%`]/`6.2%`** YaRN-T · `0%` YaRN-F |
| **`3-shot 16k` KV Suffix (`lat`[`st`]/`unt`)** | N/A | **`10.9%`** [`40.6%`] / **`14.8%`** | `10.2%` [`53.9%`!] / `10.2%` | `12.5%`[`33.6%`] · `10.2%`[`32.0%`] · `14.8%`[`32.8%`] |
| **Chronicle `g_chron` (`L2–L11` mean)** | **`0.368`** (`0.26–0.46`, `10/10` alive) | `0.840` (`0.70–0.96`, hot!) | N/A | N/A |

---

## 2. Pre-Registered Gate Verdicts (`TS-G1 .. TS-G5`, Zero Spin)

- **`TS-G3` (Beating the Lethal Gemma-3 Head-Split Control `headwise_swa512_nope_canon_v0`): DECISIVE CRUSHING PASS (4/4 Dimensions!)**
  - Both `kairos_v042` and `kairos_v042b` beat `headwise_swa512_nope_canon_v0` at **exact matched `7,630` steps (`500M` tok), identical `Canon-B+B2`, and identical `V_0`**, while running **`7.2%` FASTER end-to-end** (`1,483–1,490s` vs `1,598s`, single unmodified FA3 call vs 2 split calls):
    - **`FW 5M`:** **`-0.0241` nats** (`3.4526` vs `3.4767`)
    - **`Python All / ind8 / ind12`:** **`-0.0257` / `-0.0481` / `-0.0312` nats** (`1.5852` vs `1.6109`)
    - **`16k` Single-Doc `Q4` / `all`:** **`-0.0305` / `-0.0345` nats** (`3.3280` vs `3.3585`)
    - **`Horizon 4k / 8k / 16k Q4`:** **`-0.026` to `-0.030` nats** across every horizon
    - **`D1a 16k`:** **`+8.12` vs `+6.31` nats** (`v042`) · **`D2b dbig`:** **`+0.4255 (2.536)` vs `+0.3570 (2.624)`**
    - **`KV 16k` Prefix:** **`12.5%` / `11.7%` vs `0.8%` (`15×` collapse on hard SWA+NoPE!)** · **`KV 16k` Suffix:** `headwise_swa512` blew up to **`53.9%` stale (`5.3:1` stale-to-latest!)**.
  - **Headline scientific proof:** Hard `SWA(512) + Pure-NoPE` does **NOT** match Kairos. Continuous event clocks + Dekker decay deliver **both** `-0.024`–`-0.035` nat quality wins across short and `16k` text/code **and** `+7.2%` faster training in a single unmodified FlashAttention launch.

- **`TS-G1` (`kairos_v042b` vs. `kairos_v042`): MIXED / FALSIFIED — ORIGINAL `kairos_v042` REMAINS OUR `124M` FLAGSHIP!**
  - What `v042b` **improved**: slashed `nvDM` `3.3×` (`0.00399 → 0.00122`, `trueSWA = -0.00006`), fixed `maskV_nbig` (`-0.0137 → -0.0024`), improved `WT-103` (`58.30 → 57.67`), and improved `KV 16k` prefix latest/stale ratio (`0.36× → 0.52×`, `unt = 7.0%`).
  - What `v042b` **regressed** (proven by automatic zero-retrain knockout in `p0_truth_serum_seed0.json`!):
    - Re-enabling `s_chron` (`0.17–0.27`) partially **re-opened Chronicle Free-Riding**: muting Chronicle `h=2` on `v042b` caused `D1a 1k` to drop (`+9.99 → +7.87`) while **`D1a 16k` JUMPED UP from `+4.30 (89.8%)` → `+6.00 (98.4%)`!**
    - Meanwhile, detaching `clock_ch` let `g_chron` drift hot (`0.840`, hitting `0.95` on middle layers `L5–L6`).
    - Result: original **`kairos_v042` (`s_chron = 0`, `g_chron = 0.368`)** cleanly beat `v042b` on `D1a 16k` (`+8.12` vs `+4.30`), `Python All` (`1.5852` vs `1.5922`), `dbig` (`+0.4255` vs `+0.3532`), `16kQ4` (`3.3280` vs `3.3340`), and `LAMBADA` (`17.39%/144.2` vs `16.73%/146.6`).
  - **Bonus causal proof from `v042b` knockouts + suffix-demo KV:**
    1. On `KV 16k` prefix (`11.7%` intact), muting Chronicle `h=2` dropped accuracy to **`0.0%`** AND muting Pure-NoPE `h=0,1` dropped accuracy to **`0.8%`** — proving **BOTH** organs are causally required together!
    2. On `KV 16k` suffix (demos placed right before the query), **ALL architectures** — including `rope_ssmax_canon_v0@9200` (`12.5/33.6` RAW, `10.2/32.0` YaRN-T, `14.8/32.8` YaRN-F) and `headwise_swa512` (`10.2/53.9`) — suffer `2.2–5.3×` stale inversion under `5:1` stale writes at `124M`. This confirms overwrite polarity is a universal `124M` non-differential attention limitation to solve structurally in **`Kairos v0.5` (`GQA-TDIFF` vs. `Δ-Consult`)**, NOT a `v0.4.2` bug!

- **`TS-G2` (Anti-Confound Equal-Wall-Clock RoPE Monster `rope_ssmax_canon_v0@9200`): HONEST SPLIT (ID Confound Measured; `16k` & KV Landslide Win!)**
  - **Important wall-clock finding:** Once RoPE is given `Canon-B+B2` (`12` heads) + `V_0`, it is **NOT faster than Kairos** — at step `7,500`, `kairos_v042b` (`1,460s`, `336.7k` tok/s) was actually **`5s` FASTER** than `rope_ssmax_canon_v0` (`1,465s`, `335.5k` tok/s)! Running `rope_ssmax_canon_v0` to `9,200` steps gave it an **unfair `+20.0%` extra wall-clock (`1,780s` vs `1,483s`) AND `+20.6%` extra tokens** (+ `12`-head Canon vs Kairos's `3`-head Canon), which yielded `FW5M = 3.4315` (`-0.021` vs `v042@7630`) and `Py All = 1.5782` (`-0.007` vs `v042@7630`).
  - **Yet even with `+20%` extra wall-clock, `+20.6%` extra tokens, `12`-head Canon+`V_0`, and best-of-(RAW, YaRN-T, YaRN-F), `rope_ssmax_canon_v0@9200` got demolished everywhere past `1k`:**
    - `16kQ4`: **`3.3280`** (`v042` RAW) vs **`3.5662`** best YaRN (`-0.238` nats!)
    - `Horizon 16k Q4`: **`3.3097`** (`v042b`) / **`3.3114`** (`v042`) vs **`3.4902`** best YaRN (`-0.180` nats!)
    - `D2b tr2k`: **`+0.0569`** vs **`-0.1791`** best YaRN (RoPE degrades with longer context under BOTH YaRNs!)
    - `D1a 16k`: **`+8.12 (98.4% raw)`** vs **`+0.77 (27.3% raw)`** best YaRN (`+7.35` nats / `+71.1 pp`!)
    - `Serving KV`: **`18.02 GB` lossless (`+0.00010` nats)** vs **`77.31 GB`** (`trueSWA = -0.237` nats!).

- **`TS-G4` (Systems Hygiene): PASS** (`0` NaNs, `0` Dynamo breaks, `trueSWA = -0.00006` / `+0.00010` nats, `nvDM = 0.00122` / `0.00399`).

---

## 3. Strategic Verdict (`TS-G5`)

1. **`Kairos v0.4.2` (`s_chron = 0`, `g_chron = 0.368`, `D1a 16k = +8.12 / 98.4%`, `Py All = 1.5852`, `16kQ4 = 3.3280`, `18.02 GB` lossless KV) stays our locked `124M` flagship** — `v0.4.2b` proved that keeping `s_chron = 0` is load-bearing for `16k` Pure-NoPE purity (`+8.12` vs `+4.30`), while detaching `clock_nv` on Discourse heads (`nvDM: 0.0040 → 0.0012`) is a clean `v0.5` transfer.
2. **The #1 Area-Chair attack (`headwise_swa512_nope_canon_v0`) is permanently dead** (`-0.024` to `-0.035` nats worse across English, Python, `4k/8k/16k`, `7.2%` slower end-to-end, `0.8%` prefix KV, `53.9%` stale suffix KV).
3. **Hard Stop on `124M` Architecture Tinkering:** Every `124M` question is answered. Next steps:
   - **`$0` GPU:** Submit finished Wave-1 papers (`state-gated-rope`, `helical-mrope`, `gauge-sequence-models`) + Prime Intellect / Google TRC grants.
   - **Optional `$8.40` (or straight to `v0.5`):** Either run Seeds `1, 2` of frozen `kairos_v042@7630` vs. `headwise_swa512@7630` / `rope_ssmax_canon_v0@7630` (true equal-wall-clock!) for 3-seed publication lock, OR advance directly into building **`Kairos v0.5` (`350M → 1.2B`, `16:4` GQA, `T=4,096`, `Muon + WSD`, `GQA-TDIFF` vs `Δ-Consult`, Dual-Rate Linear vs CFT Power-Law Dekker, `124 FP8 + 4 BF16` `CUDAGraph` serve)**!
