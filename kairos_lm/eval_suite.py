"""Unified Apples-to-Apples Evaluation Suite for `kairos-lm` (`PREREG_P0.md`).

Exact parity with `state-gated-rope` (`v0.6.7` D1a/D2a/D2b) and `gauge-gdn` (`Phase 2`):
- FineWeb `1.31M` & full disjoint `5M`, WikiText-103, LAMBADA-OpenAI.
- Exact GPT-2 BPE Stratified Python (`all`, `indent >= 8`, `indent >= 12`, `rep4`, `rep8`).
- Unprobed `4k / 8k / 16k` stream LM & `n = 64` single-doc `16k` (`raw` & `+vault_mscale`).
- `D2a / D2b`: Direct softmax distant attention-mass audit (shadow-vault check) + position-matched
  `intact_16k` vs. `truncate_2k` vs. `mask_all_heads` / `mask_vault_only` / `mask_nonvault_only`
  split into `all_target`, `distant_only_bigram`, and `non_bigram_complement`.
- `D1a`: Full-16k-filler-clean neutral-calibrated counterfactual distant-fact recall (`X_0_neutral`
  & `X_0_nobind`, 64-doc clustered SEs) across `1k, 2k, 4k, 8k, 16k`.
- Unadapted `3-shot` `1k / 4k / 8k / 16k` multi-key KV overwrite (`overwritten` & `untouched`).
"""

from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F

_CF_ENTITY_CANDIDATES = [
    " Austin", " Boston", " Denver", " Seattle", " Portland", " Chicago", " Dallas", " Miami",
    " Phoenix", " Atlanta", " Detroit", " Houston", " London", " Paris", " Berlin", " Madrid",
    " Rome", " Vienna", " Prague", " Dublin", " Lisbon", " Athens", " Geneva", " Milan",
    " Tokyo", " Seoul", " Sydney", " Toronto", " Ottawa", " Cairo", " Bristol", " Oxford",
]

_CF_VALUE_CANDIDATES = [
    " silver", " copper", " cedar", " ivory", " coral", " bronze", " marble", " velvet",
    " quartz", " golden", " granite", " nickel", " maple", " willow", " walnut", " falcon",
    " harbor", " summit", " canyon", " valley", " meadow", " beacon", " compass", " amber",
    " crimson", " emerald", " violet", " scarlet", " indigo", " cobalt", " oak", " pine",
]


def _amp_ctx(device: str, use_bf16: bool = True):
    if use_bf16 and str(device).startswith("cuda"):
        return torch.autocast(device_type="cuda", dtype=torch.bfloat16)
    return torch.autocast(device_type="cpu", enabled=False)


def _paired_summary(diffs: np.ndarray) -> Dict[str, Any]:
    d = np.asarray(diffs, dtype=np.float64)
    d = d[np.isfinite(d)]
    n = int(len(d))
    if n == 0:
        return {"n": 0, "mean": None, "se": None, "t": None, "win_frac": None}
    mean = float(d.mean())
    std = float(d.std(ddof=1)) if n > 1 else 0.0
    se = std / math.sqrt(n) if n > 1 else 0.0
    t_stat = (mean / se) if se > 1e-12 else (0.0 if abs(mean) < 1e-12 else math.copysign(999.0, mean))
    return {
        "n": n,
        "mean": round(mean, 5),
        "se": round(se, 5),
        "t": round(t_stat, 3),
        "win_frac": round(float((d > 0.0).mean()), 4),
    }


def _clustered_summary(values: np.ndarray, cluster_ids: np.ndarray) -> Dict[str, Any]:
    v = np.asarray(values, dtype=np.float64)
    c = np.asarray(cluster_ids, dtype=np.int64)
    uniq = np.unique(c)
    c_means = np.array([v[c == u].mean() for u in uniq], dtype=np.float64)
    res = _paired_summary(c_means)
    res["n_clusters"] = int(len(uniq))
    res["n_trials"] = int(len(v))
    return res


# ---------------------------------------------------------------------------
# 1. Exact GPT-2 BPE Indentation & Repetition Stratifier
# ---------------------------------------------------------------------------


def build_bpe_indentation_tables(enc: Any, eot_token: int) -> Tuple[np.ndarray, ...]:
    n_v = int(enc.n_vocab)
    has_nl = np.zeros(n_v + 64, dtype=bool)
    tail_is_pure_ws = np.zeros(n_v + 64, dtype=bool)
    tail_ws_cols = np.zeros(n_v + 64, dtype=np.int32)
    starts_code = np.zeros(n_v + 64, dtype=bool)
    leading_ws_cols = np.zeros(n_v + 64, dtype=np.int32)
    ws_chars = {" ", "\t", "\r"}

    for tid in range(n_v):
        if tid == eot_token:
            has_nl[tid] = True
            tail_is_pure_ws[tid] = True
            tail_ws_cols[tid] = 0
            continue
        try:
            s = enc.decode([tid])
        except Exception:
            continue
        if not s:
            continue
        if not s.startswith("\n"):
            n_lead = 0
            for ch in s:
                if ch == " ":
                    n_lead += 1
                elif ch == "\t":
                    n_lead = ((n_lead // 4) + 1) * 4
                elif ch == "\r":
                    continue
                else:
                    break
            first_nl = s.find("\n")
            prefix = s if first_nl == -1 else s[:first_nl]
            if any(c not in ws_chars and c != "\n" for c in prefix):
                starts_code[tid] = True
                leading_ws_cols[tid] = n_lead
        if "\n" in s:
            has_nl[tid] = True
            tail = s.split("\n")[-1]
            if set(tail) <= ws_chars:
                tail_is_pure_ws[tid] = True
                tail_ws_cols[tid] = len(tail.replace("\r", "").expandtabs(4))
        elif set(s) <= ws_chars:
            tail_is_pure_ws[tid] = True
            tail_ws_cols[tid] = len(s.replace("\r", "").expandtabs(4))
    return has_nl, tail_is_pure_ws, tail_ws_cols, starts_code, leading_ws_cols


def stratify_code_losses_numpy(
    xs: np.ndarray, ys: np.ndarray, tok_losses: np.ndarray, tables: Tuple[np.ndarray, ...]
) -> Dict[str, float | int]:
    has_nl, tail_is_pure_ws, tail_ws_cols, starts_code, leading_ws_cols = tables
    B, T = xs.shape
    ind8_sum = ind12_sum = rep4_sum = rep8_sum = 0.0
    ind8_cnt = ind12_cnt = rep4_cnt = rep8_cnt = 0

    for bi in range(B):
        row, yrow, lrow = xs[bi], ys[bi], tok_losses[bi]
        at_line_start = False
        line_ws_cols = 0
        run_len = 1
        for t in range(T):
            tid = int(row[t])
            run_len = (run_len + 1) if (t > 0 and tid == int(row[t - 1])) else 1
            if has_nl[tid]:
                if tail_is_pure_ws[tid]:
                    at_line_start = True
                    line_ws_cols = int(tail_ws_cols[tid])
                else:
                    at_line_start = False
                    line_ws_cols = 0
            elif at_line_start:
                if tail_is_pure_ws[tid]:
                    line_ws_cols += int(tail_ws_cols[tid])
                else:
                    at_line_start = False
                    line_ws_cols = 0
            lv = float(lrow[t])
            ytid = int(yrow[t])
            if at_line_start and starts_code[ytid]:
                eff = line_ws_cols + int(leading_ws_cols[ytid])
                if eff >= 8:
                    ind8_sum += lv
                    ind8_cnt += 1
                if eff >= 12:
                    ind12_sum += lv
                    ind12_cnt += 1
            if run_len >= 4:
                rep4_sum += lv
                rep4_cnt += 1
            if run_len >= 8:
                rep8_sum += lv
                rep8_cnt += 1
    return {
        "ind8_sum": ind8_sum, "ind8_cnt": ind8_cnt,
        "ind12_sum": ind12_sum, "ind12_cnt": ind12_cnt,
        "rep4_sum": rep4_sum, "rep4_cnt": rep4_cnt,
        "rep8_sum": rep8_sum, "rep8_cnt": rep8_cnt,
    }


# ---------------------------------------------------------------------------
# 2. Standard LM, Code, LAMBADA, & Long-Context Horizon Evaluators
# ---------------------------------------------------------------------------


@torch.no_grad()
def evaluate_lm_loss_131m(
    model: Any, val_tokens: np.ndarray, seq_len: int = 1024, batch_size: int = 32, n_batches: int = 40, device: str = "cuda"
) -> Dict[str, float]:
    model.eval()
    rng = np.random.default_rng(12345)
    losses: List[float] = []
    max_start = max(1, len(val_tokens) - seq_len - 2)
    for _ in range(n_batches):
        starts = rng.integers(0, max_start, size=batch_size)
        x = torch.from_numpy(np.stack([val_tokens[s : s + seq_len] for s in starts]).astype(np.int64)).to(device)
        y = torch.from_numpy(np.stack([val_tokens[s + 1 : s + 1 + seq_len] for s in starts]).astype(np.int64)).to(device)
        with _amp_ctx(device):
            _, loss, _ = model(x, targets=y)
        losses.append(float(loss.item()))
    m = float(np.mean(losses))
    return {"val_loss_nats": round(m, 4), "val_ppl": round(math.exp(min(20.0, m)), 3)}


@torch.no_grad()
def eval_full_disjoint_shard(model: Any, tokens: np.ndarray, seq_len: int = 1024, device: str = "cuda") -> Dict[str, float]:
    model.eval()
    n_chunks = (len(tokens) - 1) // seq_len
    nll_sum, tok_count = 0.0, 0
    bs = 32 if seq_len <= 1024 else 4
    for i in range(0, n_chunks, bs):
        b_end = min(n_chunks, i + bs)
        x = torch.from_numpy(np.stack([tokens[c * seq_len : (c + 1) * seq_len] for c in range(i, b_end)]).astype(np.int64)).to(device)
        y = torch.from_numpy(np.stack([tokens[c * seq_len + 1 : (c + 1) * seq_len + 1] for c in range(i, b_end)]).astype(np.int64)).to(device)
        with _amp_ctx(device):
            logits, _, _ = model(x)
            nll_sum += F.cross_entropy(logits.float().view(-1, logits.size(-1)), y.view(-1), reduction="sum").item()
        tok_count += int(y.numel())
    m = nll_sum / max(1, tok_count)
    return {"nll_nats": round(m, 4), "ppl": round(math.exp(min(20.0, m)), 3), "n_tokens": tok_count}


@torch.no_grad()
def eval_structured_code_stratified(
    model: Any, code_tokens: np.ndarray, tables: Tuple[np.ndarray, ...], seq_len: int = 1024, device: str = "cuda", max_chunks: int = 1800
) -> Dict[str, Any]:
    model.eval()
    n_chunks = min(max_chunks, (len(code_tokens) - 1) // seq_len)
    bs = 16
    total_nll, total_cnt = 0.0, 0
    agg: Dict[str, float | int] = {k: 0.0 if k.endswith("_sum") else 0 for k in ("ind8_sum", "ind8_cnt", "ind12_sum", "ind12_cnt", "rep4_sum", "rep4_cnt", "rep8_sum", "rep8_cnt")}
    for i in range(0, n_chunks, bs):
        b_end = min(n_chunks, i + bs)
        xs = np.stack([code_tokens[c * seq_len : (c + 1) * seq_len] for c in range(i, b_end)]).astype(np.int64)
        ys = np.stack([code_tokens[c * seq_len + 1 : (c + 1) * seq_len + 1] for c in range(i, b_end)]).astype(np.int64)
        x = torch.from_numpy(xs).to(device)
        y = torch.from_numpy(ys).to(device)
        with _amp_ctx(device):
            logits, _, _ = model(x)
            tl = F.cross_entropy(logits.float().view(-1, logits.size(-1)), y.view(-1), reduction="none").view(b_end - i, seq_len).cpu().numpy()
        total_nll += float(tl.sum())
        total_cnt += int(tl.size)
        part = stratify_code_losses_numpy(xs, ys, tl, tables)
        for k, v in part.items():
            agg[k] += v
    am = total_nll / max(1, total_cnt)
    return {
        "code_all_nll": round(am, 4),
        "code_all_ppl": round(math.exp(min(20.0, am)), 3),
        "code_first_tok_indent8_nll": round(float(agg["ind8_sum"]) / max(1, int(agg["ind8_cnt"])), 4),
        "code_first_tok_indent8_tokens": int(agg["ind8_cnt"]),
        "code_first_tok_indent12_nll": round(float(agg["ind12_sum"]) / max(1, int(agg["ind12_cnt"])), 4),
        "code_first_tok_indent12_tokens": int(agg["ind12_cnt"]),
        "code_after_rep4_bpe_nll": round(float(agg["rep4_sum"]) / max(1, int(agg["rep4_cnt"])), 4),
        "code_after_rep8_bpe_nll": round(float(agg["rep8_sum"]) / max(1, int(agg["rep8_cnt"])), 4),
        "code_total_tokens": total_cnt,
    }


@torch.no_grad()
def eval_lambada_openai(model: Any, enc: Any, rows: Sequence[str], device: str = "cuda", batch_size: int = 32) -> Dict[str, float]:
    model.eval()
    examples: List[Tuple[List[int], List[int], int]] = []
    for text in rows:
        text = text.strip()
        ls = text.rfind(" ")
        if ls <= 0:
            continue
        p_ids = enc.encode_ordinary(text[:ls])
        t_ids = enc.encode_ordinary(text[ls:])
        if not p_ids or not t_ids:
            continue
        full_ids = (p_ids + t_ids)[-1024:]
        if len(full_ids) <= len(t_ids):
            continue
        examples.append((full_ids[:-1], full_ids[1:], len(t_ids)))
    order = sorted(range(len(examples)), key=lambda i: len(examples[i][0]))
    correct, total, nll_sum, tok_count = 0, 0, 0.0, 0
    for i in range(0, len(order), batch_size):
        chunk = [examples[j] for j in order[i : i + batch_size]]
        max_l = max(len(c[0]) for c in chunk)
        x_arr = np.zeros((len(chunk), max_l), dtype=np.int64)
        for bi, (inp, _, _) in enumerate(chunk):
            x_arr[bi, : len(inp)] = inp
        x = torch.from_numpy(x_arr).to(device)
        with _amp_ctx(device):
            logits, _, _ = model(x)
        logp = F.log_softmax(logits.float(), dim=-1)
        for bi, (inp, tgt, n_t) in enumerate(chunk):
            L = len(inp)
            sl = slice(L - n_t, L)
            tgt_t = torch.tensor(tgt[sl], device=device, dtype=torch.long)
            if bool((logits[bi, sl].argmax(dim=-1) == tgt_t).all().item()):
                correct += 1
            nll_sum += float(-logp[bi, sl].gather(-1, tgt_t.unsqueeze(-1)).sum().item())
            tok_count += n_t
            total += 1
    mn = nll_sum / max(1, tok_count)
    return {"acc": round(correct / max(1, total), 4), "ppl": round(math.exp(min(20.0, mn)), 3), "n_examples": total}


@torch.no_grad()
def eval_per_position_lm_loss(
    model: Any, val_tokens: np.ndarray, seq_len: int, batch_size: int, n_seqs: int, device: str = "cuda"
) -> Dict[str, Any]:
    model.eval()
    max_start = max(1, len(val_tokens) - seq_len - 2)
    stride = max(1, max_start // max(1, n_seqs))
    starts = (np.arange(min(n_seqs, max_start)) * stride)[:n_seqs]
    pos_sum = np.zeros(seq_len, dtype=np.float64)
    count = 0
    for i in range(0, len(starts), max(1, batch_size)):
        bs_s = starts[i : i + max(1, batch_size)]
        x = torch.from_numpy(np.stack([val_tokens[s : s + seq_len] for s in bs_s]).astype(np.int64)).to(device)
        y = torch.from_numpy(np.stack([val_tokens[s + 1 : s + 1 + seq_len] for s in bs_s]).astype(np.int64)).to(device)
        with _amp_ctx(device):
            logits, _, _ = model(x)
            tl = F.cross_entropy(logits.float().view(-1, logits.size(-1)), y.view(-1), reduction="none").view(len(bs_s), seq_len)
        pos_sum += tl.cpu().numpy().sum(axis=0)
        count += len(bs_s)
    pm = pos_sum / max(1, count)
    q = seq_len // 4
    qm = [round(float(pm[qi * q : (qi + 1) * q].mean()), 4) for qi in range(4)]
    return {
        "seq_len": seq_len,
        "n_seqs": count,
        "all_mean_nats": round(float(pm.mean()), 4),
        "stream_quarter_means_nats": qm,
        "q4_ppl": round(math.exp(min(20.0, qm[3])), 2),
    }


@torch.no_grad()
def eval_single_doc_16k(model: Any, docs_arr: np.ndarray, device: str = "cuda") -> Dict[str, Any]:
    model.eval()
    n_docs, cols = docs_arr.shape
    seq_len = cols - 1
    q = seq_len // 4
    per_doc_q = np.zeros((n_docs, 4), dtype=np.float64)
    per_doc_all = np.zeros(n_docs, dtype=np.float64)
    for i in range(n_docs):
        x = torch.from_numpy(docs_arr[i, :seq_len].astype(np.int64)).unsqueeze(0).to(device)
        y = torch.from_numpy(docs_arr[i, 1 : seq_len + 1].astype(np.int64)).unsqueeze(0).to(device)
        with _amp_ctx(device):
            logits, _, _ = model(x)
            tl = F.cross_entropy(logits.float().view(-1, logits.size(-1)), y.view(-1), reduction="none").cpu().numpy()
        per_doc_all[i] = float(tl.mean())
        for qi in range(4):
            per_doc_q[i, qi] = float(tl[qi * q : (qi + 1) * q].mean())
    qm = [round(float(per_doc_q[:, qi].mean()), 4) for qi in range(4)]
    return {
        "n_docs": int(n_docs),
        "quarter_means_nats": qm,
        "q4_ppl": round(math.exp(min(20.0, qm[3])), 2),
        "all_mean_nats": round(float(per_doc_all.mean()), 4),
    }


# ---------------------------------------------------------------------------
# 3. D2a / D2b: Shadow-Vault Softmax Mass Audit & Position-Matched `16k vs 2k`
# ---------------------------------------------------------------------------


def build_prefix_utilization_masks(
    docs_arr: np.ndarray,
    target_len: int = 1024,
    local_len: int = 1024,
    top_k_common: int = 200,
) -> Dict[str, Any]:
    n_docs, cols = docs_arr.shape
    seq_len = cols - 1
    target_start = seq_len - target_len
    local_start = target_start - local_len
    assert local_start > 0

    vals, counts = np.unique(docs_arr, return_counts=True)
    common_set = set(int(v) for v in vals[np.argsort(-counts)[:top_k_common]])

    m_all = np.ones((n_docs, target_len), dtype=bool)
    m_dist_bi = np.zeros((n_docs, target_len), dtype=bool)
    m_dist_rare = np.zeros((n_docs, target_len), dtype=bool)

    for d in range(n_docs):
        doc = docs_arr[d]
        dist_slice = doc[:local_start]
        dist_tokens = set(int(t) for t in dist_slice)
        dist_bigrams = set(zip(dist_slice[:-1].tolist(), dist_slice[1:].tolist()))
        for j in range(target_len):
            t = target_start + j
            x_t, y_t = int(doc[t]), int(doc[t + 1])
            loc_win = doc[t - local_len : t + 1]
            if y_t in dist_tokens and y_t not in loc_win and y_t not in common_set:
                m_dist_rare[d, j] = True
            if (x_t, y_t) in dist_bigrams:
                found_loc = False
                for k in range(len(loc_win) - 1):
                    if int(loc_win[k]) == x_t and int(loc_win[k + 1]) == y_t:
                        found_loc = True
                        break
                if not found_loc:
                    m_dist_bi[d, j] = True

    return {
        "seq_len": seq_len,
        "target_len": target_len,
        "local_len": local_len,
        "target_start": target_start,
        "local_start": local_start,
        "masks": {
            "all_target": m_all,
            "distant_only_bigram": m_dist_bi,
            "non_bigram_complement": ~m_dist_bi,
            "distant_only_rare_unigram": m_dist_rare,
        },
    }


@torch.no_grad()
def evaluate_d2_shadow_vault_and_mask2k(
    model: Any,
    docs_arr: np.ndarray,
    mask_bundle: Dict[str, Any],
    device: str = "cuda",
    use_bf16: bool = True,
) -> Dict[str, Any]:
    """Run D2a per-softmax-layer distant attention mass + D2b `intact_16k` vs `truncate_2k` & head-selective masks."""
    model.eval()
    n_docs, _ = docs_arr.shape
    seq_len = int(mask_bundle["seq_len"])
    local_start = int(mask_bundle["local_start"])
    target_len = int(mask_bundle["target_len"])
    target_start = int(mask_bundle["target_start"])
    ext_masks = mask_bundle["masks"]

    sm_layer_ids = [i for i, blk in enumerate(model.blocks) if blk.is_softmax]
    n_sm = len(sm_layer_ids)
    n_heads = model.cfg.n_heads
    layer_n_vault: List[int] = []
    layer_n_pure_nope: List[int] = []
    layer_n_chronicle: List[int] = []
    for lid in sm_layer_ids:
        mx = model.blocks[lid].mixer
        if mx.mode.startswith("kairos_") or mx.mode in ("swa512_rope_early", "headwise_swa512_nope"):
            layer_n_vault.append(int(mx.n_vault))
            layer_n_pure_nope.append(int(getattr(mx, "n_pure_nope", 0)))
            layer_n_chronicle.append(int(getattr(mx, "n_chronicle", 0)))
        else:
            layer_n_vault.append(int(min(3, n_heads)))
            layer_n_pure_nope.append(0)
            layer_n_chronicle.append(0)

    vault_mask = np.zeros((n_sm, n_heads), dtype=bool)
    nope_mask = np.zeros((n_sm, n_heads), dtype=bool)
    chron_mask = np.zeros((n_sm, n_heads), dtype=bool)
    for si in range(n_sm):
        nv_i = layer_n_vault[si]
        vault_mask[si, :nv_i] = True
        if layer_n_chronicle[si] > 0:
            np_i = layer_n_pure_nope[si]
            nope_mask[si, :np_i] = True
            chron_mask[si, np_i : np_i + layer_n_chronicle[si]] = True
    nonvault_mask = ~vault_mask

    swa_window = int(mask_bundle["local_len"]) + int(mask_bundle["target_len"])
    cond_names = (
        "intact_native",
        "intact_exact",
        "truncate_2k",
        "mask_all_heads",
        "mask_vault_only",
        "mask_nonvault_only",
        "true_swa_nonvault",
    )
    cond_losses: Dict[str, np.ndarray] = {c: np.zeros((n_docs, target_len), dtype=np.float64) for c in cond_names}
    pos_tail = torch.arange(target_start, seq_len, device=device, dtype=torch.long)
    pos_tail_trunc = torch.arange(target_start - local_start, seq_len - local_start, device=device, dtype=torch.long)

    stat_buckets = ("all_target", "distant_only_bigram", "non_bigram_complement")
    sum_dm = {b: np.zeros((n_sm, n_heads), dtype=np.float64) for b in stat_buckets}
    sum_mw = {b: np.zeros((n_sm, n_heads), dtype=np.float64) for b in stat_buckets}
    cnt_b = {b: 0 for b in stat_buckets}

    for d in range(n_docs):
        doc = docs_arr[d]
        x = torch.from_numpy(doc[:seq_len].astype(np.int64)).unsqueeze(0).to(device)
        x_tr = torch.from_numpy(doc[local_start:seq_len].astype(np.int64)).unsqueeze(0).to(device)
        y_tail = torch.from_numpy(doc[target_start + 1 : seq_len + 1].astype(np.int64)).to(device)

        with _amp_ctx(device, use_bf16=use_bf16):
            lg_nat, _, _ = model(x, logits_positions=pos_tail)
            cond_losses["intact_native"][d] = F.cross_entropy(lg_nat.float().squeeze(0), y_tail, reduction="none").cpu().numpy()

            lg_tr, _, _ = model(x_tr, logits_positions=pos_tail_trunc)
            cond_losses["truncate_2k"][d] = F.cross_entropy(lg_tr.float().squeeze(0), y_tail, reduction="none").cpu().numpy()

            for amode in ("intact_exact", "mask_all_heads", "mask_vault_only", "mask_nonvault_only", "true_swa_nonvault"):
                lg_a, st_list = model.forward_with_softmax_audit(
                    x, pos_tail, local_start=local_start, target_start=target_start, audit_mode=amode, swa_window=swa_window
                )
                cond_losses[amode][d] = F.cross_entropy(lg_a.float().squeeze(0), y_tail, reduction="none").cpu().numpy()
                if amode == "intact_exact" and st_list:
                    dm = torch.stack([st["dist_mass"].squeeze(0) for _, st in st_list], dim=0).cpu().numpy()
                    mw = torch.stack([st["max_dist_w"].squeeze(0) for _, st in st_list], dim=0).cpu().numpy()
                    for b in stat_buckets:
                        bm = ext_masks[b][d]
                        k_tok = int(bm.sum())
                        if k_tok > 0:
                            cnt_b[b] += k_tok
                            sum_dm[b] += dm[:, :, bm].sum(axis=-1)
                            sum_mw[b] += mw[:, :, bm].sum(axis=-1)

    parity_max_diff = float(np.abs(cond_losses["intact_native"].mean(axis=1) - cond_losses["intact_exact"].mean(axis=1)).max())

    mass_summary: Dict[str, Any] = {
        "softmax_layer_ids": sm_layer_ids,
        "n_heads": n_heads,
        "n_vault_heads": int(max(layer_n_vault)) if layer_n_vault else 0,
        "n_vault_heads_per_layer": layer_n_vault,
        "parity_max_doc_nll_diff": round(parity_max_diff, 6),
        "buckets": {},
    }
    for b in stat_buckets:
        denom = max(1, cnt_b[b])
        mdm = sum_dm[b] / denom
        mmw = sum_mw[b] / denom
        b_row: Dict[str, Any] = {
            "total_tokens": int(cnt_b[b]),
            "vault_mean_dist_mass": round(float(mdm[vault_mask].mean()), 5) if vault_mask.any() else 0.0,
            "nonvault_mean_dist_mass": round(float(mdm[nonvault_mask].mean()), 5) if nonvault_mask.any() else 0.0,
            "nonvault_max_head_dist_mass": round(float(mdm[nonvault_mask].max()), 5) if nonvault_mask.any() else 0.0,
            "vault_mean_max_dist_w": round(float(mmw[vault_mask].mean()), 5) if vault_mask.any() else 0.0,
            "nonvault_mean_max_dist_w": round(float(mmw[nonvault_mask].mean()), 5) if nonvault_mask.any() else 0.0,
            "per_head_avg_dist_mass": [round(float(v), 5) for v in mdm.mean(axis=0).tolist()],
            "dist_mass_by_layer": [[round(float(x), 5) for x in row] for row in mdm.tolist()],
        }
        if chron_mask.any():
            b_row["pure_nope_mean_dist_mass"] = round(float(mdm[nope_mask].mean()), 5) if nope_mask.any() else 0.0
            b_row["pure_nope_mean_max_dist_w"] = round(float(mmw[nope_mask].mean()), 5) if nope_mask.any() else 0.0
            b_row["chronicle_mean_dist_mass"] = round(float(mdm[chron_mask].mean()), 5)
            b_row["chronicle_mean_max_dist_w"] = round(float(mmw[chron_mask].mean()), 5)
        mass_summary["buckets"][b] = b_row

    buckets_loss: Dict[str, Any] = {}
    for bname, bmask in ext_masks.items():
        per_doc: Dict[str, np.ndarray] = {}
        tok_means: Dict[str, Optional[float]] = {}
        cnt = int(bmask.sum())
        for cname, mat in cond_losses.items():
            tok_means[cname] = round(float(mat[bmask].mean()), 5) if cnt > 0 else None
            dv = np.full(n_docs, np.nan, dtype=np.float64)
            for d in range(n_docs):
                if bmask[d].any():
                    dv[d] = float(mat[d, bmask[d]].mean())
            per_doc[cname] = dv
        deltas: Dict[str, Any] = {}
        for cname in cond_names:
            if cname != "intact_native":
                # Positive `(baseline - intact)` means intact 16k HELPED!
                deltas[f"{cname}_minus_intact"] = _paired_summary(per_doc[cname] - per_doc["intact_native"])
        buckets_loss[bname] = {"token_count": cnt, "token_weighted_nll": tok_means, "paired_deltas": deltas}

    return {"d2a_mass": mass_summary, "d2b_losses": buckets_loss}


# ---------------------------------------------------------------------------
# 4. D1a: Full-16k-Filler-Clean Neutral-Calibrated Counterfactual Recall
# ---------------------------------------------------------------------------


def build_clean_counterfactual_suite(
    docs_arr: np.ndarray,
    enc: Any,
    horizons: Sequence[int] = (1024, 2048, 4096, 8192, 16384),
    n_pairs: int = 128,
    fact_offset: int = 128,
) -> Dict[str, Any]:
    entities = [e for e in _CF_ENTITY_CANDIDATES if len(enc.encode_ordinary(e)) == 1]
    values = [v for v in _CF_VALUE_CANDIDATES if len(enc.encode_ordinary(v)) == 1]
    tok_n1 = int(enc.encode_ordinary(" pending")[0])
    n_docs, doc_cols = docs_arr.shape
    max_seq = doc_cols - 1
    valid_horizons = [int(h) for h in horizons if int(h) <= max_seq]
    val_tok_map = {v: int(enc.encode_ordinary(v)[0]) for v in values}
    rng = np.random.default_rng(2026067)

    trials: List[Dict[str, Any]] = []
    clean_cnt = 0
    for ti in range(n_pairs):
        doc_idx = ti % n_docs
        doc = docs_arr[doc_idx]
        full_set = set(int(x) for x in doc[:max_seq])
        cand = [v for v in values if val_tok_map[v] not in full_set]
        if len(cand) >= 2:
            clean_cnt += 1
        else:
            cand = values
        idx_ab = rng.choice(len(cand), size=2, replace=False)
        va, vb = cand[int(idx_ab[0])], cand[int(idx_ab[1])]
        ta, tb = val_tok_map[va], val_tok_map[vb]
        ent = entities[ti % len(entities)]

        fp1 = f"\nNote: The assigned code word for{ent} is"
        fs1 = ".\n"
        qm = f"\nReminder: The assigned code word for{ent} is"
        fp1_ids = enc.encode_ordinary(fp1)
        fs1_ids = enc.encode_ordinary(fs1)
        qm_ids = enc.encode_ordinary(qm)

        trials.append(
            {
                "trial_id": ti,
                "doc_idx": int(doc_idx),
                "tok_a": ta,
                "tok_b": tb,
                "fact_a": np.asarray(fp1_ids + [ta] + fs1_ids, dtype=np.int64),
                "fact_b": np.asarray(fp1_ids + [tb] + fs1_ids, dtype=np.int64),
                "fact_0": np.asarray(fp1_ids + [tok_n1] + fs1_ids, dtype=np.int64),
                "query_matched": np.asarray(qm_ids, dtype=np.int64),
            }
        )
    return {
        "n_pairs": len(trials),
        "n_docs": int(n_docs),
        "full_filler_clean_pairs": int(clean_cnt),
        "horizons": valid_horizons,
        "fact_offset": int(fact_offset),
        "trials": trials,
    }


def _assemble_cf_seq(doc: np.ndarray, fact_arr: Optional[np.ndarray], q_arr: np.ndarray, seq_len: int, fact_offset: int) -> np.ndarray:
    tail = doc[len(doc) - 1 - seq_len : len(doc) - 1].astype(np.int64).copy()
    if fact_arr is not None:
        fo = min(fact_offset, seq_len - len(q_arr) - len(fact_arr) - 8)
        tail[fo : fo + len(fact_arr)] = fact_arr
    tail[seq_len - len(q_arr) :] = q_arr
    return tail


@torch.no_grad()
def evaluate_d1a_calibrated(
    model: Any,
    docs_arr: np.ndarray,
    suite: Dict[str, Any],
    device: str = "cuda",
    use_bf16: bool = True,
) -> Dict[str, Any]:
    model.eval()
    trials = suite["trials"]
    fact_offset = int(suite["fact_offset"])
    doc_ids = np.array([tr["doc_idx"] for tr in trials], dtype=np.int64)
    out: Dict[str, Any] = {}

    for H_len in suite["horizons"]:
        s_a = np.zeros(len(trials), dtype=np.float64)
        s_b = np.zeros(len(trials), dtype=np.float64)
        s_0n = np.zeros(len(trials), dtype=np.float64)
        s_0nb = np.zeros(len(trials), dtype=np.float64)
        pos_pos = torch.tensor([H_len - 1], device=device, dtype=torch.long)

        for ti, tr in enumerate(trials):
            doc = docs_arr[tr["doc_idx"]]
            qa = tr["query_matched"]
            xb = torch.from_numpy(
                np.stack(
                    [
                        _assemble_cf_seq(doc, tr["fact_a"], qa, H_len, fact_offset),
                        _assemble_cf_seq(doc, tr["fact_b"], qa, H_len, fact_offset),
                        _assemble_cf_seq(doc, tr["fact_0"], qa, H_len, fact_offset),
                        _assemble_cf_seq(doc, None, qa, H_len, fact_offset),
                    ]
                )
            ).to(device)
            with _amp_ctx(device, use_bf16=use_bf16):
                lg, _, _ = model(xb, logits_positions=pos_pos)
            lp = F.log_softmax(lg.float().squeeze(1), dim=-1)
            ta, tb = tr["tok_a"], tr["tok_b"]
            sv = (lp[:, ta] - lp[:, tb]).cpu().numpy()
            s_a[ti], s_b[ti], s_0n[ti], s_0nb[ti] = float(sv[0]), float(sv[1]), float(sv[2]), float(sv[3])

        deltas = 0.5 * (s_a - s_b)
        raw_side = 0.5 * ((s_a > 0.0).astype(np.float64) + (s_b < 0.0).astype(np.float64))
        raw_both = ((s_a > 0.0) & (s_b < 0.0)).astype(np.float64)
        row: Dict[str, Any] = {
            "delta_cf_doc_clustered": _clustered_summary(deltas, doc_ids),
            "raw_side_acc": round(float(raw_side.mean()), 5),
            "raw_both_way_acc": round(float(raw_both.mean()), 5),
            "raw_both_way_hits": int(raw_both.sum()),
        }
        for lbl, s0 in (("cal_neutral", s_0n), ("cal_nobind", s_0nb)):
            sac, sbc = s_a - s0, s_b - s0
            cs = 0.5 * ((sac > 0.0).astype(np.float64) + (sbc < 0.0).astype(np.float64))
            cb = ((sac > 0.0) & (sbc < 0.0)).astype(np.float64)
            row[lbl] = {
                "side_acc": round(float(cs.mean()), 5),
                "both_way_acc": round(float(cb.mean()), 5),
                "both_way_hits": int(cb.sum()),
                "both_way_doc_clustered": _clustered_summary(cb, doc_ids),
            }
        out[f"T{H_len}"] = row
    return out


# ---------------------------------------------------------------------------
# 5. Unadapted 3-Shot `1k..16k` Multi-Key KV Overwrite
# ---------------------------------------------------------------------------


def _build_kv_batch(
    filler_tokens: np.ndarray,
    key_tokens: Sequence[int],
    val_tokens: Sequence[int],
    cue_prefix: Sequence[int],
    cue_assign: Sequence[int],
    cue_query: Sequence[int],
    batch_size: int,
    target_seq_len: int,
    n_keys: int,
    n_updates: int,
    query_split: str,
    rng: np.random.Generator,
) -> Tuple[torch.Tensor, torch.Tensor, List[List[int]]]:
    write_len = len(cue_prefix) + 1 + len(cue_assign) + 1
    query_len = len(cue_query) + 1 + len(cue_assign)
    total_writes = n_keys + n_updates
    filler_budget = target_seq_len - (total_writes * write_len + query_len)
    xs = np.zeros((batch_size, target_seq_len), dtype=np.int64)
    ys = np.zeros((batch_size,), dtype=np.int64)
    stale_all: List[List[int]] = []
    key_arr = np.asarray(key_tokens, dtype=np.int64)
    val_arr = np.asarray(val_tokens, dtype=np.int64)

    for b in range(batch_size):
        chosen = rng.choice(key_arr, size=n_keys, replace=False)
        active, untouched = chosen[: n_keys // 2], chosen[n_keys // 2 :]
        latest: Dict[int, int] = {}
        hist: Dict[int, List[int]] = {int(k): [] for k in chosen}
        events: List[Tuple[int, int]] = []
        for ik in rng.permutation(n_keys):
            k = int(chosen[ik])
            v = int(rng.choice(val_arr))
            latest[k] = v
            hist[k].append(v)
            events.append((k, v))
        for ui in range(n_updates):
            k = int(active[ui % len(active)])
            cands = val_arr[val_arr != latest[k]]
            v = int(rng.choice(cands))
            latest[k] = v
            hist[k].append(v)
            events.append((k, v))
        gaps = rng.multinomial(filler_budget, np.ones(total_writes) / total_writes)
        seq: List[int] = []
        for (k, v), gl in zip(events, gaps):
            seq.extend(cue_prefix)
            seq.append(k)
            seq.extend(cue_assign)
            seq.append(v)
            if gl > 0:
                st = int(rng.integers(0, max(1, len(filler_tokens) - gl - 1)))
                seq.extend(filler_tokens[st : st + gl].tolist())
        qk = int(rng.choice(active if query_split == "overwritten" else untouched))
        seq.extend(cue_query)
        seq.append(qk)
        seq.extend(cue_assign)
        xs[b] = np.asarray(seq[:target_seq_len], dtype=np.int64)
        ys[b] = latest[qk]
        stale_all.append([v for v in hist[qk][:-1] if v != latest[qk]])
    return torch.from_numpy(xs), torch.from_numpy(ys), stale_all


@torch.no_grad()
def evaluate_bpe_fewshot_unadapted_kv(
    model: Any,
    val_tokens: np.ndarray,
    cue_bundle: Dict[str, Any],
    seq_lens: Sequence[int] = (1024, 4096, 8192, 16384),
    batch_size: int = 16,
    n_samples: int = 128,
    n_demos: int = 3,
    device: str = "cuda",
    demo_position: str = "prefix",
) -> Dict[str, float]:
    assert demo_position in ("prefix", "suffix"), f"Invalid demo_position={demo_position!r}"
    model.eval()
    all_keys = list(cue_bundle["keys"])
    all_vals = list(cue_bundle.get("vals", cue_bundle.get("values", [])))
    demo_keys, demo_vals = all_keys[: 2 * n_demos], all_vals[: 2 * n_demos]
    doc_keys = all_keys[2 * n_demos :] if len(all_keys) >= 2 * n_demos + 8 else all_keys
    doc_vals = all_vals[2 * n_demos :] if len(all_vals) >= 2 * n_demos + 8 else all_vals
    demo_seq: List[int] = []
    for si in range(n_demos):
        k0, k1 = demo_keys[2 * si], demo_keys[2 * si + 1]
        v0, v1, v0_new = demo_vals[2 * si], demo_vals[2 * si + 1], demo_vals[(2 * si + 2) % len(demo_vals)]
        demo_seq.extend(cue_bundle["prefix"] + [k0] + cue_bundle["assign"] + [v0])
        demo_seq.extend(cue_bundle["prefix"] + [k1] + cue_bundle["assign"] + [v1])
        demo_seq.extend(cue_bundle["prefix"] + [k0] + cue_bundle["assign"] + [v0_new])
        if si % 2 == 0:
            demo_seq.extend(cue_bundle["query"] + [k0] + cue_bundle["assign"] + [v0_new])
        else:
            demo_seq.extend(cue_bundle["query"] + [k1] + cue_bundle["assign"] + [v1])
    demo_arr = np.asarray(demo_seq, dtype=np.int64)
    demo_len = len(demo_arr)
    query_len = len(cue_bundle["query"]) + 1 + len(cue_bundle["assign"])

    results: Dict[str, Any] = {"n_shots": n_demos, "demo_position": demo_position}
    for T_eval in seq_lens:
        doc_len = T_eval - demo_len
        eff_bs = max(1, min(batch_size, (batch_size * 1024) // max(1024, T_eval)))
        n_batches = max(1, n_samples // eff_bs)
        for split in ("overwritten", "untouched"):
            rng = np.random.default_rng(19000 + T_eval + (0 if split == "overwritten" else 53))
            correct = stale_hits = total = 0
            for _ in range(n_batches):
                x_doc, y, stale = _build_kv_batch(
                    val_tokens, doc_keys, doc_vals, cue_bundle["prefix"], cue_bundle["assign"], cue_bundle["query"],
                    eff_bs, doc_len, 8, 12 if T_eval <= 2048 else 20, split, rng,
                )
                demo_rep = torch.from_numpy(np.broadcast_to(demo_arr, (eff_bs, demo_len)).copy())
                if demo_position == "prefix":
                    x_full = torch.cat([demo_rep, x_doc], dim=1).to(device)
                else:
                    # Suffix demos: insert 3-shot overwrite rule immediately BEFORE the final query so local heads see it!
                    x_full = torch.cat([x_doc[:, :-query_len], demo_rep, x_doc[:, -query_len:]], dim=1).to(device)
                with _amp_ctx(device):
                    logits, _, _ = model(x_full, last_only=True)
                preds = logits[:, -1, :].argmax(dim=-1).cpu().tolist()
                for p, yt, stl in zip(preds, y.tolist(), stale):
                    if p == yt:
                        correct += 1
                    elif p in stl:
                        stale_hits += 1
                    total += 1
            results[f"T{T_eval}_{split}_acc"] = round(correct / max(1, total), 4)
            if split == "overwritten":
                results[f"T{T_eval}_{split}_stale_err"] = round(stale_hits / max(1, total), 4)
    return results
