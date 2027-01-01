# -*- coding: utf-8 -*-
"""L2 检索诊断（GaussMax / AABB）与 KDA+ 遗忘半衰期画像探针。

核心能力：
1. ``evaluate_l2_diagnostics``：只读提炼自 ``scripts/run_v040_cloud_ablation.py``，
   在未见长书上测量 L2 章页检索质量：``scorer`` (``gaussmax`` / ``aabb``)、
   ``recall_at_4`` / ``recall_at_8``、``tightness_gap``、``active_heads``、
   ``avg_page_slots``（同时导出 ``aps`` 别名）、``page_rate``、``pages_per_head_mean``、
   ``slot_min_head_rate`` / ``slot_max_head_rate``；
2. ``evaluate_kda_profile``：遍历模型全部 KDA+ 层，计算各层与全局遗忘半衰期分位数
   （``hl_min / p10 / p25 / p50 / p75 / p90 / max``）、写门基线（``beta0_mean / beta0_max``）
   与活跃度画像，口径与历史 ``ablate_v040_kda_fixed`` 的 ``final_kda_profile`` 完全对齐。
"""
from __future__ import annotations

import inspect
import math
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F

from ..data.long_books import load_unseen_val_books
from ..spec import call_with_supported_kwargs


def _round_opt(val: float | None, ndigits: int = 6) -> float | None:
    if val is None or not math.isfinite(val):
        return None
    return round(float(val), ndigits)


def _infer_device(model: torch.nn.Module, device: torch.device | str | None = None) -> torch.device:
    if device is not None:
        return torch.device(device)
    for p in model.parameters():
        return p.device
    for b in model.buffers():
        return b.device
    return torch.device("cpu")


@torch.no_grad()
def evaluate_l2_diagnostics(
    model: torch.nn.Module,
    books: list[tuple[torch.Tensor, torch.Tensor]] | None = None,
    device: torch.device | str | None = None,
    *,
    long_books_dir: Path | str | None = None,
    max_diag_len: int = 8192,
    max_books: int = 4,
    min_book_len: int = 256,
    seed: int = 20260410,
) -> dict[str, Any]:
    """L2 检索诊断：``recall@4/8``、``tightness_gap``、``active_heads``、``aps`` (``avg_page_slots``) 等。"""
    if not hasattr(model, "core") or not hasattr(model, "forward_waking_prelude"):
        return {}

    loaded_books = list(books) if books is not None else []
    if not loaded_books and long_books_dir is not None:
        loaded_books = load_unseen_val_books(
            long_books_dir,
            min_len=min(4096, int(max_diag_len)),
            n_books=int(max_books),
            seed=int(seed),
        )
    if not loaded_books:
        return {}

    dev = _infer_device(model, device)
    was_training = bool(model.training)
    has_lp = hasattr(model, "last_probes")
    saved_probes = getattr(model, "last_probes", None)
    model.eval()
    try:
        l2_sm = model.core[0].attn
        H = int(l2_sm.n_head)
        dh = int(l2_sm.head_dim)
        inv_sqrt_dh = 1.0 / math.sqrt(float(dh))
        try:
            prep_params = set(inspect.signature(l2_sm.prepare_kv_cache).parameters)
        except (TypeError, ValueError):
            prep_params = set()

        rec4_list: list[float] = []
        rec8_list: list[float] = []
        gap_list: list[float] = []
        page_rates: list[float] = []
        avg_slots_list: list[float] = []
        pages_per_head: list[float] = []
        active_heads_list: list[float] = []
        slot_min_head_rates: list[float] = []
        slot_max_head_rates: list[float] = []
        scorer_used: str | None = None

        for xb_cpu, _ in loaded_books[: int(max_books)]:
            L = min(int(max_diag_len), int(xb_cpu.size(1)))
            if L < int(min_book_len):
                continue
            x = xb_cpu[:, :L].to(dev)
            rst = torch.zeros_like(x, dtype=torch.bool)
            rst[:, 0] = True
            doc = torch.zeros_like(x, dtype=torch.int32)

            pre = model.forward_waking_prelude(
                x, doc_id=doc, reset_mask=rst, enable_multimodal=False, record_stats=False
            )
            xn2 = model.core[0].pre_attn_norm(pre["e_anchor"])
            prep_kw: dict[str, Any] = {
                "eta_tilde": pre["eta_l1"],
                "doc_id": doc,
                "modality_id": pre["modality_id"],
                "enable_slot_compression": True,
                "enable_l2_pages": True,
                "record_stats": False,
                "precompress": True,
            }
            if "tau_cold" in prep_params and hasattr(model, "tau_cold"):
                prep_kw["tau_cold"] = model.tau_cold
            if "tau_hot" in prep_params and hasattr(model, "tau_hot"):
                prep_kw["tau_hot"] = (
                    model.tau_hot if getattr(l2_sm, "enable_adaptive_l2_pages", True) else None
                )
            kv_c = l2_sm.prepare_kv_cache(xn2, **prep_kw)
            comp = kv_c.get("compressed")
            l2p = kv_c.get("l2_pages")
            if comp is None or l2p is None:
                continue

            slot_k = comp["K_slot"].float()         # [S_arena, dh]
            s_offs = comp.get("head_offs")          # [H+1]
            use_gaussmax = (
                "page_k_mean" in l2p
                and "page_disp" in l2p
                and torch.is_tensor(l2p["page_k_mean"])
                and torch.is_tensor(l2p["page_disp"])
            )
            if use_gaussmax:
                p_kmean = l2p["page_k_mean"].float()    # [P_tot, dh]
                p_disp = l2p["page_disp"].float()       # [P_tot]
                scorer_used = "gaussmax"
            elif "page_k_min" in l2p and "page_k_max" in l2p:
                p_kmin = l2p["page_k_min"].float()      # [P_tot, dh]
                p_kmax = l2p["page_k_max"].float()      # [P_tot, dh]
                scorer_used = scorer_used or "aabb"
            else:
                continue

            p_st = l2p["page_slot_start"]           # [P_tot]
            p_cnt = l2p["page_slot_cnt"]            # [P_tot]
            p_offs = l2p["page_head_offs"]          # [H+1]
            p_close = l2p.get("page_close_pos")     # [P_tot] int32 or None

            used_s = (
                int(s_offs[-1].item())
                if (torch.is_tensor(s_offs) and s_offs.numel() > 0)
                else int(slot_k.size(0))
            )
            used_p = (
                int(p_offs[-1].item())
                if (torch.is_tensor(p_offs) and p_offs.numel() > 0)
                else int(p_cnt.numel())
            )
            if torch.is_tensor(s_offs) and s_offs.numel() >= H + 1:
                denom_tok = float(max(L - 1, 1))
                head_rates = [
                    float(int(s_offs[h + 1].item()) - int(s_offs[h].item())) / denom_tok
                    for h in range(H)
                ]
                slot_min_head_rates.append(min(head_rates))
                slot_max_head_rates.append(max(head_rates))

            if used_p > 0:
                avg_slots_list.append(float(p_cnt[:used_p].float().mean().item()))
            if "page_hard_open" in l2p and torch.is_tensor(l2p["page_hard_open"]) and used_s > 0:
                pho = l2p["page_hard_open"][:used_s].float()
                page_rates.append(float(pho.mean().item()))
            elif used_s > 0 and used_p > 0:
                page_rates.append(float(used_p) / float(used_s))

            q_pos = torch.linspace(L // 2, L - 1, steps=min(256, max(16, L // 2)), device=dev).long()
            q_in = xn2[:, q_pos, :]  # [1, Q, d]
            q_all = l2_sm.q_norm(l2_sm.wq(q_in).view(1, -1, H, dh))[0].float()  # [Q, H, dh]

            book_active_heads = 0
            for h in range(H):
                p0, p1 = int(p_offs[h].item()), int(p_offs[h + 1].item())
                n_p = p1 - p0
                pages_per_head.append(float(n_p))
                if n_p < 2:
                    continue
                book_active_heads += 1
                qh = q_all[:, h, :]                   # [Q, dh]
                if use_gaussmax:
                    kmean_h = p_kmean[p0:p1]          # [P, dh]
                    disp_h = p_disp[p0:p1]            # [P]
                    cnt_h = p_cnt[p0:p1].float().clamp_min(1.0)
                    q_norm = qh.norm(dim=-1, keepdim=True)  # [Q, 1]
                    pred_sc = (qh @ kmean_h.T) + (q_norm * inv_sqrt_dh) * (
                        disp_h * torch.sqrt(2.0 * torch.log(cnt_h))
                    ).unsqueeze(0)                    # [Q, P]
                else:
                    kmin_h = p_kmin[p0:p1]            # [P, dh]
                    kmax_h = p_kmax[p0:p1]            # [P, dh]
                    pred_sc = torch.maximum(
                        qh.unsqueeze(1) * kmin_h.unsqueeze(0),
                        qh.unsqueeze(1) * kmax_h.unsqueeze(0),
                    ).sum(dim=-1)                     # [Q, P]

                true_sc = torch.full((qh.size(0), n_p), -1e9, dtype=torch.float32, device=dev)
                for pi in range(n_p):
                    s0_p = int(p_st[p0 + pi].item())
                    sc_p = int(p_cnt[p0 + pi].item())
                    if sc_p > 0:
                        sk_p = slot_k[s0_p : s0_p + sc_p]
                        true_sc[:, pi] = (qh @ sk_p.T).amax(dim=-1)

                if p_close is not None and torch.is_tensor(p_close):
                    pc_h = p_close[p0:p1].to(dtype=torch.int64)  # [P]
                    causal_valid = pc_h.unsqueeze(0) < q_pos.unsqueeze(1)  # [Q, P]
                else:
                    n_hist = max(1, n_p // 2)
                    causal_valid = torch.zeros((qh.size(0), n_p), dtype=torch.bool, device=dev)
                    causal_valid[:, :n_hist] = True

                n_valid_q = causal_valid.sum(dim=-1)  # [Q]
                keep_q = n_valid_q >= 2
                if not bool(keep_q.any().item()):
                    continue

                pred_m = pred_sc[keep_q].masked_fill(~causal_valid[keep_q], -1e9)
                true_m = true_sc[keep_q].masked_fill(~causal_valid[keep_q], -1e9)
                oracle_p = true_m.argmax(dim=-1)  # [Q']
                k8 = min(8, n_p)
                k4 = min(4, n_p)
                top8 = pred_m.topk(k8, dim=-1).indices
                top4 = top8[:, :k4]
                rec4_list.append(float((top4 == oracle_p.unsqueeze(-1)).any(dim=-1).float().mean().item()))
                rec8_list.append(float((top8 == oracle_p.unsqueeze(-1)).any(dim=-1).float().mean().item()))
                cv_k = causal_valid[keep_q]
                if use_gaussmax:
                    gap_vals = (pred_sc[keep_q] - true_sc[keep_q]).abs()[cv_k]
                else:
                    gap_vals = (pred_sc[keep_q] - true_sc[keep_q]).clamp_min(0.0)[cv_k]
                if gap_vals.numel() > 0:
                    gap_list.append(float(gap_vals.mean().item()))

            active_heads_list.append(float(book_active_heads))
            del x, rst, doc, pre, xn2, kv_c
            if dev.type == "cuda":
                torch.cuda.empty_cache()

        aps_val = _round_opt(sum(avg_slots_list) / len(avg_slots_list), 3) if avg_slots_list else None
        return {
            "scorer": scorer_used,
            "active_heads": _round_opt(sum(active_heads_list) / len(active_heads_list), 2) if active_heads_list else None,
            "slot_min_head_rate": _round_opt(sum(slot_min_head_rates) / len(slot_min_head_rates), 5) if slot_min_head_rates else None,
            "slot_max_head_rate": _round_opt(sum(slot_max_head_rates) / len(slot_max_head_rates), 5) if slot_max_head_rates else None,
            "page_rate": _round_opt(sum(page_rates) / len(page_rates), 5) if page_rates else None,
            "avg_page_slots": aps_val,
            "aps": aps_val,
            "pages_per_head_mean": _round_opt(sum(pages_per_head) / len(pages_per_head), 2) if pages_per_head else None,
            "recall_at_4": _round_opt(sum(rec4_list) / len(rec4_list), 5) if rec4_list else None,
            "recall_at_8": _round_opt(sum(rec8_list) / len(rec8_list), 5) if rec8_list else None,
            "tightness_gap": _round_opt(sum(gap_list) / len(gap_list), 5) if gap_list else None,
        }
    finally:
        if has_lp:
            model.last_probes = saved_probes
        model.train(was_training)


def _discover_kda_layers(model: torch.nn.Module) -> list[tuple[str, torch.nn.Module]]:
    """按声明顺序发现模型内全部 KDA+ 模块（具备 ``a_log`` 与 ``a_bias`` / ``dt_bias``）。"""
    found: list[tuple[str, torch.nn.Module]] = []
    seen: set[int] = set()
    for name, mod in model.named_modules():
        if id(mod) in seen:
            continue
        has_alog = hasattr(mod, "a_log") and torch.is_tensor(getattr(mod, "a_log"))
        has_abias = (
            (hasattr(mod, "a_bias") and torch.is_tensor(getattr(mod, "a_bias")))
            or (hasattr(mod, "dt_bias") and torch.is_tensor(getattr(mod, "dt_bias")))
        )
        if has_alog and has_abias:
            seen.add(id(mod))
            found.append((name, mod))
    return found


@torch.no_grad()
def evaluate_kda_profile(
    model: torch.nn.Module,
    *,
    active_hl_threshold: float = 1.0,
    long_hl_threshold: float = 64.0,
) -> dict[str, Any]:
    """统计模型各层 KDA+ 遗忘半衰期分位数（``min/p10/p25/p50/p75/p90/max``）与活跃度画像。

    半衰期按 Kimi Linear KDA 零输入基线精确计算：
        ``rate = exp(a_log)[:, None] * softplus(a_bias.reshape(H, dh))``
        ``half_life = ln(2) / max(rate, 1e-8)``
    写门基线 ``beta0 = sigmoid(w_beta.bias)``（无偏置时回退 0.5）。
    """
    layers = _discover_kda_layers(model)
    if not layers:
        return {
            "num_layers": 0,
            "global_hl_min": None,
            "global_hl_p10": None,
            "global_hl_p25": None,
            "global_hl_p50": None,
            "global_hl_p75": None,
            "global_hl_p90": None,
            "global_hl_max": None,
            "global_active_frac": None,
            "global_long_mem_frac": None,
            "per_layer": [],
        }

    ln2 = math.log(2.0)
    all_hl_chunks: list[torch.Tensor] = []
    per_layer: list[dict[str, Any]] = []

    for layer_idx, (layer_name, mod) in enumerate(layers):
        a_log = getattr(mod, "a_log").detach().float().reshape(-1)  # [H]
        a_bias_raw = getattr(mod, "a_bias", None)
        if not torch.is_tensor(a_bias_raw):
            a_bias_raw = getattr(mod, "dt_bias")
        a_bias = a_bias_raw.detach().float()
        H = int(a_log.numel())
        if a_bias.ndim == 1 and int(a_bias.numel()) % H == 0:
            a_bias_2d = a_bias.reshape(H, -1)
        elif a_bias.ndim == 2 and int(a_bias.size(0)) == H:
            a_bias_2d = a_bias
        else:
            a_bias_2d = a_bias.reshape(1, -1).expand(H, -1)

        rate = torch.exp(a_log.clamp(-20.0, 20.0)).unsqueeze(-1) * F.softplus(a_bias_2d)
        hl = (ln2 / rate.clamp_min(1e-8)).reshape(-1)
        all_hl_chunks.append(hl.cpu())

        q_probs = torch.tensor([0.10, 0.25, 0.50, 0.75, 0.90], dtype=torch.float32, device=hl.device)
        qs = torch.quantile(hl, q_probs)

        beta0_mean = 0.5
        beta0_max = 0.5
        w_beta = getattr(mod, "w_beta", None)
        if w_beta is not None and torch.is_tensor(getattr(w_beta, "bias", None)):
            b0 = torch.sigmoid(w_beta.bias.detach().float())
            beta0_mean = float(b0.mean().item())
            beta0_max = float(b0.max().item())

        active_frac = float((hl >= float(active_hl_threshold)).float().mean().item())
        long_mem_frac = float((hl >= float(long_hl_threshold)).float().mean().item())

        entry: dict[str, Any] = {
            "layer_idx": int(layer_idx),
            "layer_name": str(layer_name),
            "n_head": H,
            "head_dim": int(a_bias_2d.size(-1)),
            "hl_min": _round_opt(float(hl.min().item()), 2),
            "hl_p10": _round_opt(float(qs[0].item()), 2),
            "hl_p25": _round_opt(float(qs[1].item()), 2),
            "hl_p50": _round_opt(float(qs[2].item()), 2),
            "hl_p75": _round_opt(float(qs[3].item()), 2),
            "hl_p90": _round_opt(float(qs[4].item()), 2),
            "hl_max": _round_opt(float(hl.max().item()), 2),
            "beta0_mean": _round_opt(beta0_mean, 4),
            "beta0_max": _round_opt(beta0_max, 4),
            "active_frac": _round_opt(active_frac, 4),
            "long_mem_frac": _round_opt(long_mem_frac, 4),
        }

        for buf_attr, out_key in (
            ("_last_beta_e_max", "last_beta_e_max"),
            ("_last_beta_e_gt1_frac", "last_beta_e_gt1_frac"),
            ("_last_state_norm_max", "last_state_norm_max"),
        ):
            buf = getattr(mod, buf_attr, None)
            if torch.is_tensor(buf) and buf.numel() == 1:
                entry[out_key] = _round_opt(float(buf.detach().float().item()), 5)

        per_layer.append(entry)

    all_hl = torch.cat(all_hl_chunks, dim=0)
    g_probs = torch.tensor([0.10, 0.25, 0.50, 0.75, 0.90], dtype=torch.float32)
    g_qs = torch.quantile(all_hl, g_probs)
    return {
        "num_layers": len(per_layer),
        "global_hl_min": _round_opt(float(all_hl.min().item()), 2),
        "global_hl_p10": _round_opt(float(g_qs[0].item()), 2),
        "global_hl_p25": _round_opt(float(g_qs[1].item()), 2),
        "global_hl_p50": _round_opt(float(g_qs[2].item()), 2),
        "global_hl_p75": _round_opt(float(g_qs[3].item()), 2),
        "global_hl_p90": _round_opt(float(g_qs[4].item()), 2),
        "global_hl_max": _round_opt(float(all_hl.max().item()), 2),
        "global_active_frac": _round_opt(float((all_hl >= float(active_hl_threshold)).float().mean().item()), 4),
        "global_long_mem_frac": _round_opt(float((all_hl >= float(long_hl_threshold)).float().mean().item()), 4),
        "per_layer": per_layer,
    }


# ---------------------------------------------------------------------------
# PROBE_REGISTRY 适配入口
# ---------------------------------------------------------------------------

def run_l2_diagnostics_probe(
    model: torch.nn.Module,
    cfg: Any = None,
    bundle: Any = None,
    *,
    books: list[tuple[torch.Tensor, torch.Tensor]] | None = None,
    long_books_dir: Path | str | None = None,
    device: torch.device | str | None = None,
    max_diag_len: int = 8192,
    max_books: int = 4,
    seed: int = 20260410,
) -> dict[str, Any]:
    lb_dir = long_books_dir if long_books_dir is not None else getattr(bundle, "long_books_dir", None)
    dev = device if device is not None else getattr(bundle, "device", None)
    return evaluate_l2_diagnostics(
        model,
        books=books,
        device=dev,
        long_books_dir=lb_dir,
        max_diag_len=max_diag_len,
        max_books=max_books,
        seed=seed,
    )


def run_kda_profile_probe(
    model: torch.nn.Module,
    cfg: Any = None,
    bundle: Any = None,
    **kwargs: Any,
) -> dict[str, Any]:
    _ = (cfg, bundle)
    return call_with_supported_kwargs(evaluate_kda_profile, model, **kwargs)


__all__ = [
    "evaluate_kda_profile",
    "evaluate_l2_diagnostics",
    "run_kda_profile_probe",
    "run_l2_diagnostics_probe",
]
