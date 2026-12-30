# `kairos-lm`

**Event-Clock (`Kairos`) Role-Split Language Models — Depth-Gated Pure-NoPE + Zero-RoPE Chronicle Vaults & Lossless `4.29×` Ring-Evictable Deep-Floored Attention**

**Author:** Peter Wei (`peterwei.org`)  
**Pre-Registrations & Results:** [`PREREG_P0.md`](PREREG_P0.md) · [`results/SUMMARY_P0.md`](results/SUMMARY_P0.md) · [`PREREG_P0_v02.md`](PREREG_P0_v02.md) · [`results/SUMMARY_P0_v02.md`](results/SUMMARY_P0_v02.md) · [`PREREG_P0_v03.md`](PREREG_P0_v03.md) · [`results/SUMMARY_P0_v03.md`](results/SUMMARY_P0_v03.md) · [`PREREG_P0_v04.md`](PREREG_P0_v04.md) · **[`results/SUMMARY_P0_v04.md`](results/SUMMARY_P0_v04.md)** (**Locked `Kairos v0.4.2` flagship: `D1a 16k = +8.12` nats [`98.4%` raw / `99.2%` cal], `Python All = 1.5852`, `FW 5M = 3.4526`, `dbig = +0.4255` [`2.536` NLL], `16kQ4 = 3.3280` RAW, `nvDM = 0.0040`, and `+0.00010`-nat lossless `W=2048` true SWA `4.29×` KV compression!**)  
**Built From Verified 2026 Foundations:**
- [`state-gated-rope`](https://github.com/metanoetes/state-gated-rope) (`v0.6.10`) — 1D Event-Clock Role-Split Q/K Attention, 14-bit Dekker tail, `D1a` calibrated counterfactuals, `D2a/D2b` shadow-vault audit
- [`gauge-sequence-models`](https://github.com/metanoetes/gauge-sequence-models) (`v1.1.0`) — Unmodified FLA `Gated DeltaNet` + fused 3-level half-angle Triton $SO(3)\oplus 1$ moving-frame engine (`fp32` state hygiene)
- [`helical-mrope`](https://github.com/metanoetes/helical-mrope) (`v2.1`) — Decay-free 2-ch + 2-NoPE sensory KV compaction & `CUDAGraph` serving discipline

## Why `kairos-lm`?

Ancient Greek separates **χρόνος** (*chronos*, uniform wall-clock ticks) from **καιρός** (*kairos*, decisive event-driven time). `kairos-lm` combines frontier `3:1` linear-plus-attention hybrid serving (`75%` $O(1)$ FLA `Gated DeltaNet` + `25%` $O(T)$ GQA/MHA Softmax) with our three sharpest empirical discoveries from 2026:

1. **Deep-Floored Role-Split Event Clocks (Fixing `v0.6.7` Shadow Vaults):** Hard zero clock floor ($\varepsilon_0 \equiv 0$) on Vault heads (`h=0..2`) paired with guaranteed positive floors ($\varepsilon_h \ge 0.15, \lambda_h \ge 0.004$) on all non-vault heads across **every** layer (`L0..L_max`), eliminating the unfloored deep linear heads responsible for `80.5%` of fixed-`16k` interference.
2. **Zero-Overhead SOTA Attention Stabilization:** Per-head `QK-RMSNorm` (strictly on content dims `0:60`), Qiu et al. (2025) query-dependent output consult gating (zero `T+1` virtual sink overhead), and vault-only `SSMax` ($\log(1+t/64)$).
3. **Clean $SO(3)$ Text+Code Litmus:** Tests half-angle (`< 2.5 rad`) sparse-gated `V-only` $SO(3)\oplus 1$ on `4/12` linear heads against stock FLA `GDN` inside the exact same `3:1` hybrid.

## Quickstart

```bash
# 1. Run full $0 local pre-flight test suite (causality, WGMMA alignment, param parity, Dekker, floors, eval smoke)
PYTHONPATH=. /Users/peterwei/wokshop/state-gated-rope/.venv/bin/pytest -v tests/

# 2. Fast H100 pre-flight smoke (~$0.10, ~60s)
MODAL_CONFIG_PATH=/Users/peterwei/wokshop/state-gated-rope/.modal.toml \
  /Users/peterwei/wokshop/state-gated-rope/.venv/bin/modal run modal_p0_124m.py --mode smoke

# 3. Full 4-arm Seed-0 500M-token H100 pre-flight (~$10-$11 total, parallel H100s)
MODAL_CONFIG_PATH=/Users/peterwei/wokshop/state-gated-rope/.modal.toml \
  /Users/peterwei/wokshop/state-gated-rope/.venv/bin/modal run modal_p0_124m.py --mode train
```

## License

MIT License — see [`LICENSE`](LICENSE).
