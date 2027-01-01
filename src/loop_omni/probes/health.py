# -*- coding: utf-8 -*-
"""统一健康探针判定（``HealthVerdict``）与 DDP 精确 token 加权归约。

只读提炼自 ``src/train.py``，为 Stage 3 ``engine/trainer.py`` 与 ``probes`` 注册表提供：
1. ``HealthVerdict`` 结构化判定结果（兼容 dict 下标访问与 ``to_dict()``）；
2. ``HealthAbortError`` Tier-3 健康熔断异常；
3. ``evaluate_health_probe`` (v2)、``evaluate_v3_health_probe`` (v3)、
   ``evaluate_v4_health_probe`` (v4) 与 ``evaluate_adaptive_health_probe``
   （统一适配 v2 / v3 / v4 / v5 动态 K·M / GPT）；
4. ``preserve_model_probes`` 与 ``extract_probes_ddp``（DDP 下对
   ``core_active_rate_{text,vis,aud}`` 与 ``loop_depth_mean_{text,vis,aud}`` 执行精确全局
   token 加权归约，禁止把 ``-1.0`` 缺失哨兵混入均值，并统一处理 MAX/MIN/SUM 与长度对齐）。
"""
from __future__ import annotations

from collections.abc import Iterator, Mapping
import contextlib
from dataclasses import dataclass, field
import math
from pathlib import Path
from typing import Any, Callable

import torch
import torch.distributed as dist

from ..engine.dist import (
    DistContext,
    all_reduce_min_int64,
    is_distributed,
    reduce_mean_tensor,
    reduce_sum_tensor,
)

CORE_ACTIVE_RATE_MOD_KEYS: tuple[str, str, str] = (
    "core_active_rate_text",
    "core_active_rate_vis",
    "core_active_rate_aud",
)

LOOP_DEPTH_MEAN_MOD_KEYS: tuple[str, str, str] = (
    "loop_depth_mean_text",
    "loop_depth_mean_vis",
    "loop_depth_mean_aud",
)

COUNT_PROBE_KEYS: frozenset[str] = frozenset({
    "slot_overflow_count",
    "mm_skip_count",
    "mm_active_count",
})


class HealthAbortError(RuntimeError):
    """Tier-3 健康探针自动熔断异常（保存 abort 检查点并以 health_abort 非零退出）。"""

    def __init__(
        self,
        step: int,
        reasons: list[str],
        stats: dict[str, Any] | None = None,
        abort_checkpoint: Path | None = None,
    ) -> None:
        self.step = int(step)
        self.reasons = list(reasons)
        self.stats = dict(stats or {})
        self.abort_checkpoint = abort_checkpoint
        super().__init__(f"step {step} 触发健康熔断: {'; '.join(self.reasons)}")


@dataclass(frozen=True)
class HealthVerdict(Mapping[str, Any]):
    """统一结构化健康探针裁决（同时满足 ``Mapping`` 接口以便零成本兼容旧 ``dict`` 用法）。"""

    status: str  # "ok" | "warn" | "redline" | "critical"
    warnings: tuple[str, ...] = field(default_factory=tuple)
    redlines: tuple[str, ...] = field(default_factory=tuple)
    criticals: tuple[str, ...] = field(default_factory=tuple)
    arch: str = ""
    step_done: int = 0

    def __post_init__(self) -> None:
        st = str(self.status)
        if st not in ("ok", "warn", "redline", "critical"):
            raise ValueError(f"非法 HealthVerdict.status: {st!r}")
        object.__setattr__(self, "status", st)
        object.__setattr__(self, "warnings", tuple(str(x) for x in self.warnings))
        object.__setattr__(self, "redlines", tuple(str(x) for x in self.redlines))
        object.__setattr__(self, "criticals", tuple(str(x) for x in self.criticals))

    @property
    def is_ok(self) -> bool:
        return self.status == "ok"

    @property
    def is_redline(self) -> bool:
        return self.status == "redline"

    @property
    def is_critical(self) -> bool:
        return self.status == "critical"

    @property
    def should_abort(self) -> bool:
        return self.status == "critical"

    @property
    def reasons(self) -> list[str]:
        if self.criticals:
            return list(self.criticals)
        if self.redlines:
            return list(self.redlines)
        return list(self.warnings)

    def to_dict(self) -> dict[str, Any]:
        return {
            "status": self.status,
            "warnings": list(self.warnings),
            "redlines": list(self.redlines),
            "criticals": list(self.criticals),
        }

    # Mapping protocol for seamless compatibility with dict consumers
    def __getitem__(self, key: str) -> Any:
        d = self.to_dict()
        if key in d:
            return d[key]
        if key == "arch":
            return self.arch
        if key == "step_done":
            return self.step_done
        raise KeyError(key)

    def __iter__(self) -> Iterator[str]:
        return iter(("status", "warnings", "redlines", "criticals"))

    def __len__(self) -> int:
        return 4


def _status_from_lists(
    warnings: list[str],
    redlines: list[str],
    criticals: list[str],
) -> str:
    if criticals:
        return "critical"
    if redlines:
        return "redline"
    if warnings:
        return "warn"
    return "ok"


def to_python_probe_value(val: Any) -> Any:
    """将探针张量/容器转换为紧凑 JSON 安全 Python 标量或列表。"""
    if torch.is_tensor(val):
        t = val.detach()
        if t.numel() == 1:
            v = float(t.item())
            return round(v, 6) if math.isfinite(v) else v
        return [round(float(x), 6) if math.isfinite(float(x)) else float(x) for x in t.reshape(-1).tolist()]
    if isinstance(val, dict):
        return {str(k): to_python_probe_value(v) for k, v in val.items()}
    if isinstance(val, (list, tuple)):
        return [to_python_probe_value(v) for v in val]
    if isinstance(val, bool):
        return val
    if isinstance(val, int):
        return int(val)
    if isinstance(val, float):
        return round(val, 6) if math.isfinite(val) else val
    return val


@contextlib.contextmanager
def preserve_model_probes(raw_model: torch.nn.Module):
    """在 eval / sample 期间保存并还原模型探针及分模态分子/分母缓冲，防止单卡评估覆盖状态。"""
    has_lp = hasattr(raw_model, "last_probes")
    prev_lp = getattr(raw_model, "last_probes", None)
    if isinstance(prev_lp, dict):
        snap_lp: Any = {
            k: (v.detach().clone() if torch.is_tensor(v) else v)
            for k, v in prev_lp.items()
        }
    else:
        snap_lp = prev_lp

    buf_attrs = (
        "_last_core_active_num",
        "_last_core_active_den",
        "_last_loop_depth_num",
        "_last_loop_depth_den",
        "_last_va_to_text_num",
        "_last_va_to_text_den",
    )
    snaps: dict[str, torch.Tensor] = {}
    for attr in buf_attrs:
        t = getattr(raw_model, attr, None)
        if torch.is_tensor(t):
            snaps[attr] = t.detach().clone()
    try:
        yield
    finally:
        if has_lp:
            raw_model.last_probes = snap_lp
        for attr, saved_t in snaps.items():
            cur = getattr(raw_model, attr, None)
            if torch.is_tensor(cur):
                cur.copy_(saved_t)


def _all_reduce_op(t: torch.Tensor, op: Any, dist_ctx: DistContext | None) -> torch.Tensor:
    backend = dist.get_backend()
    if backend == "nccl" and not t.is_cuda and torch.cuda.is_available():
        comm_dev = (
            dist_ctx.device
            if (dist_ctx is not None and dist_ctx.device.type == "cuda")
            else torch.device("cuda", torch.cuda.current_device())
        )
        t_dev = t.to(comm_dev)
        dist.all_reduce(t_dev, op=op)
        return t_dev.to(t.device)
    dist.all_reduce(t, op=op)
    return t


@torch.no_grad()
def extract_probes_ddp(
    raw_model: torch.nn.Module,
    dist_ctx: DistContext | None = None,
    *,
    reduce_sum_fn: Callable[[torch.Tensor], torch.Tensor] | None = None,
    reduce_mean_fn: Callable[[torch.Tensor], torch.Tensor] | None = None,
    all_reduce_min_int64_fn: Callable[..., int] | None = None,
) -> dict[str, Any]:
    """收集并归约 ``raw_model.last_probes``（DDP 下对分模态活跃率与循环深度做精确 token 加权归约）。

    - 单卡 / ``dist_ctx.distributed == False`` 时零通信开销直接转换 Python 标量；
    - 多卡 DDP 下优先使用 ``_last_core_active_{num,den}``、``_last_loop_depth_{num,den}`` 与
      ``_last_va_to_text_{num,den}`` 做全局 ``SUM(num) / SUM(den)`` 精确 token 加权归约；
      若缺失缓冲则按 ``t >= 0`` 有效卡掩码归约，杜绝 ``-1.0`` 哨兵污染均值；
    - 变长向量探针先经 ``all_reduce_min_int64`` 对齐长度防 DDP 死锁；
    - 按键语义自动选择 ``MAX`` / ``MIN`` / ``SUM`` / ``MEAN`` 归约。
    """
    raw = getattr(raw_model, "last_probes", None)
    has_raw = isinstance(raw, dict) and bool(raw)
    is_dist = bool(dist_ctx.distributed) if dist_ctx is not None else is_distributed()

    def _min_i64(val: int) -> int:
        if all_reduce_min_int64_fn is not None:
            return int(all_reduce_min_int64_fn(val, dist_ctx))
        return all_reduce_min_int64(val, dist_ctx)

    def _sum_t(t: torch.Tensor) -> torch.Tensor:
        if reduce_sum_fn is not None:
            res = reduce_sum_fn(t)
            return t if res is None else res
        if dist.is_available() and dist.is_initialized():
            return _all_reduce_op(t, dist.ReduceOp.SUM, dist_ctx)
        return reduce_sum_tensor(t)

    def _mean_t(t: torch.Tensor) -> torch.Tensor:
        if reduce_mean_fn is not None:
            res = reduce_mean_fn(t)
            return t if res is None else res
        return reduce_mean_tensor(t)

    if is_dist:
        if _min_i64(1 if has_raw else 0) == 0:
            return {}
    elif not has_raw:
        return {}
    assert isinstance(raw, dict)

    global_mod_rates: dict[str, float] = {}
    if is_dist:
        c_num = getattr(raw_model, "_last_core_active_num", None)
        c_den = getattr(raw_model, "_last_core_active_den", None)
        if torch.is_tensor(c_num) and torch.is_tensor(c_den) and c_num.numel() == 3 and c_den.numel() == 3:
            packed = torch.cat([c_num.detach().float().reshape(3), c_den.detach().float().reshape(3)], dim=0)
            packed = _sum_t(packed)
            g_num, g_den = packed[:3], packed[3:]
            for idx_m, m_key in enumerate(CORE_ACTIVE_RATE_MOD_KEYS):
                d_val = float(g_den[idx_m].item())
                if d_val > 0.0:
                    r_val = float(g_num[idx_m].item()) / d_val
                    global_mod_rates[m_key] = round(r_val, 6) if math.isfinite(r_val) else r_val
                else:
                    global_mod_rates[m_key] = -1.0

        l_num = getattr(raw_model, "_last_loop_depth_num", None)
        l_den = getattr(raw_model, "_last_loop_depth_den", None)
        if torch.is_tensor(l_num) and torch.is_tensor(l_den) and l_num.numel() == 3 and l_den.numel() == 3:
            packed_l = torch.cat([l_num.detach().float().reshape(3), l_den.detach().float().reshape(3)], dim=0)
            packed_l = _sum_t(packed_l)
            g_lnum, g_lden = packed_l[:3], packed_l[3:]
            for idx_m, m_key in enumerate(LOOP_DEPTH_MEAN_MOD_KEYS):
                d_val = float(g_lden[idx_m].item())
                if d_val > 0.0:
                    r_val = float(g_lnum[idx_m].item()) / d_val
                    global_mod_rates[m_key] = round(r_val, 6) if math.isfinite(r_val) else r_val
                else:
                    global_mod_rates[m_key] = -1.0

        b_num = getattr(raw_model, "_last_va_to_text_num", None)
        b_den = getattr(raw_model, "_last_va_to_text_den", None)
        if torch.is_tensor(b_num) and torch.is_tensor(b_den) and b_num.numel() == 1 and b_den.numel() == 1:
            packed_b = torch.stack([b_num.detach().float().reshape(()), b_den.detach().float().reshape(())])
            packed_b = _sum_t(packed_b)
            d_val = float(packed_b[1].item())
            if d_val > 0.0:
                r_val = float(packed_b[0].item()) / d_val
                global_mod_rates["va_to_text_boundary_active_rate"] = round(r_val, 6) if math.isfinite(r_val) else r_val
            else:
                global_mod_rates["va_to_text_boundary_active_rate"] = -1.0

    out: dict[str, Any] = {}
    for raw_key in sorted(raw.keys(), key=str):
        v = raw[raw_key]
        key = str(raw_key)
        if key in global_mod_rates:
            out[key] = global_mod_rates[key]
            continue
        if torch.is_tensor(v):
            t = v.detach().float().clone()
            if is_dist and t.numel() > 0:
                if key in CORE_ACTIVE_RATE_MOD_KEYS or key in LOOP_DEPTH_MEAN_MOD_KEYS:
                    valid = (t >= 0.0).float()
                    v_sum = torch.where(t >= 0.0, t, torch.zeros_like(t))
                    packed = torch.stack([v_sum.reshape(()), valid.reshape(())])
                    packed = _sum_t(packed)
                    t = torch.where(
                        packed[1] > 0.0,
                        packed[0] / packed[1].clamp_min(1.0),
                        t.new_full((), -1.0),
                    )
                else:
                    if t.numel() > 1:
                        t = t.reshape(-1)
                        min_len = _min_i64(int(t.numel()))
                        if min_len <= 0:
                            out[key] = []
                            continue
                        t = t[:min_len].contiguous()
                    if "max" in key and "min" not in key:
                        t = _all_reduce_op(t, dist.ReduceOp.MAX, dist_ctx)
                    elif "min" in key and "max" not in key:
                        t = _all_reduce_op(t, dist.ReduceOp.MIN, dist_ctx)
                    elif key in COUNT_PROBE_KEYS or key.endswith("_count"):
                        t = _sum_t(t)
                    else:
                        t = _mean_t(t)
            out[key] = to_python_probe_value(t)
        else:
            out[key] = to_python_probe_value(v)
    return out


def format_v4_probe_summary(probes: dict[str, Any]) -> str:
    """格式化 Loop-Omni v0.4.0 紧凑单行探针摘要（兼容新旧探针键，缺失回退 ``'-'``）。"""
    depth = probes.get("depth_mean", probes.get("loop_depth_mean", "-"))
    slot = probes.get("slot_rate", "-")
    s_min = probes.get("slot_min_head_rate", "-")
    s_max = probes.get("slot_max_head_rate", "-")
    page = probes.get("page_rate", "-")
    aps = probes.get("avg_page_slots", "-")
    hot = probes.get("hot_pages_per_tok", "-")
    fetch = probes.get("fetch_rate", "-")
    bw = probes.get("bw_slots_per_tok", "-")
    tau_c = probes.get("tau_cold", "-")
    tau_h = probes.get("tau_hot", "-")
    tau_b = probes.get("tau_bw", "-")
    b_l = probes.get("b_ctrl_loop", probes.get("b_loop", "-"))
    alpha_l = probes.get("alpha_loop", "-")
    lam_l = probes.get("lambda_loop_kkt", probes.get("lambda_loop", "-"))
    w_beta_l = probes.get("w_beta_loop", "-")
    return (
        f"depth={depth} "
        f"slot={slot}({s_min}/{s_max}) "
        f"page={page}(s={aps}) "
        f"hot={hot} "
        f"fetch={fetch}(bw={bw}) "
        f"tau(c/h/b)={tau_c}/{tau_h}/{tau_b} "
        f"b_l={b_l} "
        f"alpha_l={alpha_l} "
        f"lam_l={lam_l} "
        f"w_beta_l={w_beta_l}"
    )


def evaluate_health_probe(
    stats: dict[str, Any],
    *,
    step_done: int,
    warmup_steps: int,
    bias_clamp: float = 2.0,
    loop_steps: int = 4,
    progress: float = 0.0,
    grad_high_frac_50: float | None = None,
) -> dict[str, Any]:
    """按 Loop-Omni v0.2.0 健康探针规则判定结构状态（``ok / warn / redline / critical``）。"""
    warnings: list[str] = []
    redlines: list[str] = []
    criticals: list[str] = []

    loss_val = stats.get("loss")
    if loss_val is not None and not math.isfinite(float(loss_val)):
        criticals.append(f"loss={loss_val} (NaN/Inf)")

    grad_norm = stats.get("grad_norm")
    gh_frac = float(
        grad_high_frac_50
        if grad_high_frac_50 is not None
        else stats.get("grad_high_frac_50", 0.0)
    )
    gh_win_steps = int(stats.get("grad_high_window_steps", 50))
    if grad_norm is not None:
        gn = float(grad_norm)
        if not math.isfinite(gn):
            criticals.append(f"grad_norm={gn} (NaN/Inf)")
        elif gh_win_steps >= 10 and gh_frac >= 0.25:
            criticals.append(
                f"grad_high_frac_50={gh_frac:.2f} >= 0.25 (近{gh_win_steps}步 grad_norm>15 占比越严重线)"
            )
        elif gh_win_steps >= 10 and gh_frac >= 0.10:
            redlines.append(
                f"grad_high_frac_50={gh_frac:.2f} >= 0.10 (近{gh_win_steps}步 grad_norm>15 占比越红线)"
            )
        elif gn > 5.0:
            warnings.append(f"grad_norm={gn:.2f} > 5.0")
    elif gh_win_steps >= 10 and gh_frac >= 0.25:
        criticals.append(
            f"grad_high_frac_50={gh_frac:.2f} >= 0.25 (近{gh_win_steps}步 grad_norm>15 占比越严重线)"
        )
    elif gh_win_steps >= 10 and gh_frac >= 0.10:
        redlines.append(
            f"grad_high_frac_50={gh_frac:.2f} >= 0.10 (近{gh_win_steps}步 grad_norm>15 占比越红线)"
        )

    loss_std_50 = stats.get("loss_std_50")
    if loss_std_50 is not None:
        ls = float(loss_std_50)
        if ls > 0.80:
            warnings.append(f"loss_std_50={ls:.3f} > 0.80 (疑似数据混排异常)")
        elif ls > 0.50:
            warnings.append(f"loss_std_50={ls:.3f} > 0.50")

    gamma_r = stats.get("infi_gamma_r")
    s_abs_mean = float(stats.get("infi_s_abs_mean", 0.0))
    if isinstance(gamma_r, (list, tuple)) and len(gamma_r) >= 1:
        g1 = float(gamma_r[0])
        if g1 < 0.999:
            criticals.append(f"infi_gamma_r[0]={g1:.6f} < 0.999 (违反 D_0=0 硬锁)")
        if len(gamma_r) >= 2:
            g_tail = [float(x) for x in gamma_r[1:]]
            g_tail_mean = sum(g_tail) / len(g_tail)
            g_tail_min = min(g_tail)
            if g_tail_mean < 0.05 or g_tail_min < 0.03:
                redlines.append(
                    f"infi_gamma_r 过低 (tail_mean={g_tail_mean:.4f}, tail_min={g_tail_min:.4f})"
                )
            elif g_tail_min < 0.08 or s_abs_mean > 1.7:
                warnings.append(
                    f"infi_gamma 偏紧 (tail_min={g_tail_min:.4f}, |s|_mean={s_abs_mean:.3f})"
                )

    core_rd = stats.get("core_rel_diff")
    if loop_steps >= 2 and core_rd is not None:
        crd = float(core_rd)
        if crd < 0.015 or crd > 3.0:
            criticals.append(f"core_rel_diff={crd:.5f} 越临界线 [0.015, 3.0]")
        elif crd < 0.03:
            redlines.append(f"core_rel_diff={crd:.5f} < 0.03 (Core 循环死锁风险)")
        elif crd < 0.06 or crd > 2.0:
            warnings.append(f"core_rel_diff={crd:.5f} 偏离健康区 [0.06, 2.0]")

    h_orth = stats.get("h_orth_ratio")
    if h_orth is not None and float(h_orth) > 2.5:
        warnings.append(f"h_orth_ratio={float(h_orth):.3f} > 2.5 (正交工作区范数偏高)")

    delta_bpb = stats.get("loop_depth_delta_bpb")
    if delta_bpb is not None and progress >= 0.30 and float(delta_bpb) <= 0.0:
        warnings.append(f"loop_depth_delta_bpb={float(delta_bpb):.4f} <= 0 (30% 进度后无深度净收益)")

    in_warmup = warmup_steps > 0 and step_done <= warmup_steps
    moe_core_act = stats.get("moe_core_active_ratio")
    moe_pc_act = stats.get("moe_pc_active_ratio")
    moe_max_load = stats.get("moe_core_max_load")
    moe_bias_max = stats.get("moe_bias_abs_max")
    moe_win_toks = int(stats.get("moe_window_tokens", 32768))
    has_moe_sample = moe_win_toks >= 4096

    if moe_core_act is not None:
        act_c = float(moe_core_act)
        act_pc = float(moe_pc_act) if moe_pc_act is not None else 1.0
        mload = float(moe_max_load) if moe_max_load is not None else 1.0
        if has_moe_sample and (act_c < 0.70 or act_pc < 0.80 or mload > 10.0):
            redlines.append(
                f"MoE 活跃度/负载越红线 (core_act={act_c:.3f}, pc_act={act_pc:.3f}, max_load={mload:.2f}x)"
            )
        elif act_c < 0.80 or (not in_warmup and mload > 4.0):
            warnings.append(f"MoE 均衡告警 (core_act={act_c:.3f}, max_load={mload:.2f}x)")
        if moe_bias_max is not None:
            bmax = float(moe_bias_max)
            if bmax >= 0.95 * bias_clamp and act_c < 0.80:
                redlines.append(
                    f"moe_bias_abs_max={bmax:.3f} 逼近上限 {bias_clamp} 且 active_ratio={act_c:.3f} < 0.80"
                )
            elif bmax > 1.20:
                warnings.append(f"moe_bias_abs_max={bmax:.3f} > 1.20")

    jacc = stats.get("moe_core_loop_jaccard")
    if jacc is not None and progress >= 0.30 and float(jacc) > 0.85:
        warnings.append(f"moe_core_loop_jaccard={float(jacc):.3f} > 0.85")

    mla_peak = stats.get("mla_max_logit_peak")
    clip_rate = stats.get("muon_clip_rate")
    clip_win_steps = int(stats.get("muon_clip_window_steps", 100))
    if mla_peak is not None and float(mla_peak) > 200.0:
        criticals.append(f"mla_max_logit_peak={float(mla_peak):.2f} > 200")
    elif clip_rate is not None and clip_win_steps >= 10 and float(clip_rate) > 0.20:
        redlines.append(f"muon_clip_rate={float(clip_rate):.3f} > 0.20 (win={clip_win_steps} steps)")
    elif (mla_peak is not None and float(mla_peak) > 90.0) or (
        clip_rate is not None and float(clip_rate) > 0.10
    ):
        warnings.append(f"MLA 偏热 (peak={mla_peak}, clip_rate={clip_rate})")

    return {
        "status": _status_from_lists(warnings, redlines, criticals),
        "warnings": warnings,
        "redlines": redlines,
        "criticals": criticals,
    }


def evaluate_v3_health_probe(
    probes: dict[str, Any],
    *,
    step_done: int,
    warmup_steps: int,
    v3_cfg: dict[str, Any],
    loss_val: float,
    grad_norm_val: float,
) -> dict[str, Any]:
    """按 Loop-Omni v0.3.0 §5.3 九项生死探针判定健康状态。"""
    warnings: list[str] = []
    redlines: list[str] = []
    criticals: list[str] = []

    if not math.isfinite(loss_val):
        criticals.append(f"loss={loss_val} (NaN/Inf)")
    if not math.isfinite(grad_norm_val):
        criticals.append(f"grad_norm={grad_norm_val} (NaN/Inf)")

    if probes.get("raw_leak_check_passed") is False:
        criticals.append(
            f"G=16 vs G=1 原文表因果泄漏检验失败 (max_diff={probes.get('raw_leak_check_max_diff')})"
        )

    kda_s_norm = probes.get("kda_state_norm_max")
    if isinstance(kda_s_norm, (int, float)) and not isinstance(kda_s_norm, bool):
        if not math.isfinite(float(kda_s_norm)) or float(kda_s_norm) > 1e4:
            criticals.append(f"kda_state_norm_max={kda_s_norm} 异常爆炸")

    in_warmup = warmup_steps > 0 and step_done <= warmup_steps
    sat_frac = probes.get("slot_gate_tanh_saturation_frac")
    if isinstance(sat_frac, (int, float)) and not isinstance(sat_frac, bool) and not in_warmup:
        if float(sat_frac) > 0.90:
            redlines.append(f"slot_gate_tanh_saturation_frac={float(sat_frac):.3f} > 0.90")
        elif float(sat_frac) > 0.70:
            warnings.append(f"slot_gate_tanh_saturation_frac={float(sat_frac):.3f} > 0.70")

    loop_sat_frac = probes.get("loop_gate_tanh_saturation_frac")
    if isinstance(loop_sat_frac, (int, float)) and not isinstance(loop_sat_frac, bool) and not in_warmup:
        if float(loop_sat_frac) > 0.90:
            redlines.append(f"loop_gate_tanh_saturation_frac={float(loop_sat_frac):.3f} > 0.90")
        elif float(loop_sat_frac) > 0.70:
            warnings.append(f"loop_gate_tanh_saturation_frac={float(loop_sat_frac):.3f} > 0.70")

    ovf_cnt = probes.get("slot_overflow_count")
    if isinstance(ovf_cnt, (int, float)) and not isinstance(ovf_cnt, bool) and math.isfinite(float(ovf_cnt)) and float(ovf_cnt) > 0:
        warnings.append(f"slot_overflow_count={max(1, int(round(float(ovf_cnt))))} > 0")

    if not in_warmup and v3_cfg.get("enable_core_skip", False):
        if "loop_depth_mean_vis" in probes or "loop_depth_mean_aud" in probes:
            min_d = float(v3_cfg.get("loop_min_mod_depth", 0.15))
            vis_d = probes.get("loop_depth_mean_vis")
            aud_d = probes.get("loop_depth_mean_aud")
            if isinstance(vis_d, (int, float)) and float(vis_d) >= 0.0 and float(vis_d) < 0.5 * min_d:
                warnings.append(f"loop_depth_mean_vis={float(vis_d):.3f} < 0.5*floor({min_d:.2f})")
            if isinstance(aud_d, (int, float)) and float(aud_d) >= 0.0 and float(aud_d) < 0.5 * min_d:
                warnings.append(f"loop_depth_mean_aud={float(aud_d):.3f} < 0.5*floor({min_d:.2f})")
        else:
            min_vis = float(v3_cfg.get("core_min_vis_rate", 0.15))
            min_aud = float(v3_cfg.get("core_min_aud_rate", 0.15))
            vis_r = probes.get("core_active_rate_vis")
            aud_r = probes.get("core_active_rate_aud")
            if isinstance(vis_r, (int, float)) and float(vis_r) >= 0.0 and float(vis_r) < 0.5 * min_vis:
                warnings.append(f"core_active_rate_vis={float(vis_r):.3f} < 0.5*floor({min_vis:.2f})")
            if isinstance(aud_r, (int, float)) and float(aud_r) >= 0.0 and float(aud_r) < 0.5 * min_aud:
                warnings.append(f"core_active_rate_aud={float(aud_r):.3f} < 0.5*floor({min_aud:.2f})")

    return {
        "status": _status_from_lists(warnings, redlines, criticals),
        "warnings": warnings,
        "redlines": redlines,
        "criticals": criticals,
    }


_V4_FINITE_SCALAR_KEYS: tuple[str, ...] = (
    "kda_beta_e_max",
    "depth_mean",
    "slot_rate",
    "slot_min_head_rate",
    "slot_max_head_rate",
    "page_rate",
    "avg_page_slots",
    "hot_pages_per_tok",
    "fetch_rate",
    "bw_slots_per_tok",
    "tau_cold",
    "tau_hot",
    "tau_bw",
    "b_ctrl_loop",
    "b_loop",
    "alpha_loop",
    "loop_w_depth",
    "loop_b_r0",
    "lambda_loop",
    "lambda_loop_kkt",
    "w_beta_loop",
    # 向后兼容旧版探针键
    "lambda_slot",
    "lambda_page",
    "lambda_bw",
    "lambda_loop_eff",
    "lambda_slot_eff",
    "lambda_page_eff",
    "lambda_bw_eff",
    "w_beta_slot",
    "w_beta_page",
    "w_beta_bw",
)

_V5_EXTRA_FINITE_KEYS: tuple[str, ...] = (
    "mean_k_text",
    "mean_k_vis",
    "mean_k_aud",
    "std_k_text",
    "mean_m_text",
    "mean_m_vis",
    "mean_m_aud",
    "std_m_text",
    "boundary_scanner_loss",
    "width_gate_lambda",
    "b_ctrl_width",
    "va_to_text_boundary_active_rate",
)


def evaluate_v4_health_probe(
    probes: dict[str, Any],
    *,
    step_done: int,
    warmup_steps: int,
    v4_cfg: dict[str, Any],
    loss_val: float,
    grad_norm_val: float,
) -> dict[str, Any]:
    """按 Loop-Omni v0.4.0 生死监控探针判定健康状态（兼容新全几何探针与旧键缺失）。"""
    _ = v4_cfg
    warnings: list[str] = []
    redlines: list[str] = []
    criticals: list[str] = []

    if not math.isfinite(loss_val):
        criticals.append(f"loss={loss_val} (NaN/Inf)")
    if not math.isfinite(grad_norm_val):
        criticals.append(f"grad_norm={grad_norm_val} (NaN/Inf)")

    if "raw_leak_check_passed" in probes and probes.get("raw_leak_check_passed") is False:
        criticals.append(
            f"原文表因果泄漏检验失败 (max_diff={probes.get('raw_leak_check_max_diff')})"
        )

    kda_s_norm = probes.get("kda_state_norm_max")
    if isinstance(kda_s_norm, (int, float)) and not isinstance(kda_s_norm, bool):
        if not math.isfinite(float(kda_s_norm)) or float(kda_s_norm) > 1e4:
            criticals.append(f"kda_state_norm_max={kda_s_norm} 异常爆炸")

    for scalar_key in _V4_FINITE_SCALAR_KEYS:
        v = probes.get(scalar_key)
        if isinstance(v, (int, float)) and not isinstance(v, bool) and not math.isfinite(float(v)):
            criticals.append(f"{scalar_key}={v} (NaN/Inf)")

    in_warmup = warmup_steps > 0 and step_done <= warmup_steps
    for sat_key in (
        "loop_gate_tanh_saturation_frac",
        "slot_gate_tanh_saturation_frac",
        "page_gate_tanh_saturation_frac",
        "fetch_gate_tanh_saturation_frac",
    ):
        sat_val = probes.get(sat_key)
        if isinstance(sat_val, (int, float)) and not isinstance(sat_val, bool):
            if not math.isfinite(float(sat_val)):
                criticals.append(f"{sat_key}={sat_val} (NaN/Inf)")
            elif not in_warmup:
                if float(sat_val) > 0.90:
                    redlines.append(f"{sat_key}={float(sat_val):.3f} > 0.90")
                elif float(sat_val) > 0.70:
                    warnings.append(f"{sat_key}={float(sat_val):.3f} > 0.70")

    return {
        "status": _status_from_lists(warnings, redlines, criticals),
        "warnings": warnings,
        "redlines": redlines,
        "criticals": criticals,
    }


def evaluate_adaptive_health_probe(
    probes: dict[str, Any],
    *,
    arch: str = "loop_omni_v4",
    step_done: int = 0,
    warmup_steps: int = 0,
    cfg_section: dict[str, Any] | None = None,
    loss_val: float = 0.0,
    grad_norm_val: float = 0.0,
    bias_clamp: float = 2.0,
    loop_steps: int = 4,
    progress: float = 0.0,
    grad_high_frac_50: float | None = None,
) -> HealthVerdict:
    """统一自适应健康探针判定器：自动按架构分派 v2 / v3 / v4 / v5(动态 K·M) / gpt 规则并返回 ``HealthVerdict``。"""
    arch_low = str(arch or "loop_omni_v4").strip().lower()
    sec = dict(cfg_section or {})

    if arch_low in ("loop_omni_v4", "loop_omni_v5") or arch_low.startswith("loop_omni_v4") or arch_low.startswith("loop_omni_v5"):
        raw_v = evaluate_v4_health_probe(
            probes,
            step_done=step_done,
            warmup_steps=warmup_steps,
            v4_cfg=sec,
            loss_val=loss_val,
            grad_norm_val=grad_norm_val,
        )
        warnings = list(raw_v["warnings"])
        redlines = list(raw_v["redlines"])
        criticals = list(raw_v["criticals"])

        # v5 动态 K/M 专项健康守卫
        in_warmup = warmup_steps > 0 and step_done <= warmup_steps
        for k5 in _V5_EXTRA_FINITE_KEYS:
            v = probes.get(k5)
            if isinstance(v, (int, float)) and not isinstance(v, bool) and not math.isfinite(float(v)):
                criticals.append(f"{k5}={v} (NaN/Inf)")
        w_sat = probes.get("width_gate_tanh_saturation_frac")
        if isinstance(w_sat, (int, float)) and not isinstance(w_sat, bool):
            if not math.isfinite(float(w_sat)):
                criticals.append(f"width_gate_tanh_saturation_frac={w_sat} (NaN/Inf)")
            elif not in_warmup:
                if float(w_sat) > 0.90:
                    redlines.append(f"width_gate_tanh_saturation_frac={float(w_sat):.3f} > 0.90")
                elif float(w_sat) > 0.70:
                    warnings.append(f"width_gate_tanh_saturation_frac={float(w_sat):.3f} > 0.70")

        return HealthVerdict(
            status=_status_from_lists(warnings, redlines, criticals),
            warnings=tuple(warnings),
            redlines=tuple(redlines),
            criticals=tuple(criticals),
            arch=arch_low,
            step_done=int(step_done),
        )

    if arch_low == "loop_omni_v3":
        raw_v = evaluate_v3_health_probe(
            probes,
            step_done=step_done,
            warmup_steps=warmup_steps,
            v3_cfg=sec,
            loss_val=loss_val,
            grad_norm_val=grad_norm_val,
        )
        return HealthVerdict(
            status=raw_v["status"],
            warnings=tuple(raw_v["warnings"]),
            redlines=tuple(raw_v["redlines"]),
            criticals=tuple(raw_v["criticals"]),
            arch=arch_low,
            step_done=int(step_done),
        )

    if arch_low == "loop_omni":
        merged_stats = dict(probes)
        merged_stats.setdefault("loss", loss_val)
        merged_stats.setdefault("grad_norm", grad_norm_val)
        raw_v = evaluate_health_probe(
            merged_stats,
            step_done=step_done,
            warmup_steps=warmup_steps,
            bias_clamp=bias_clamp,
            loop_steps=loop_steps,
            progress=progress,
            grad_high_frac_50=grad_high_frac_50,
        )
        return HealthVerdict(
            status=raw_v["status"],
            warnings=tuple(raw_v["warnings"]),
            redlines=tuple(raw_v["redlines"]),
            criticals=tuple(raw_v["criticals"]),
            arch=arch_low,
            step_done=int(step_done),
        )

    # 通用基线（如 GPT）
    warnings = []
    redlines = []
    criticals = []
    if not math.isfinite(loss_val):
        criticals.append(f"loss={loss_val} (NaN/Inf)")
    if not math.isfinite(grad_norm_val):
        criticals.append(f"grad_norm={grad_norm_val} (NaN/Inf)")
    elif float(grad_norm_val) > 15.0:
        warnings.append(f"grad_norm={float(grad_norm_val):.2f} > 15.0")
    return HealthVerdict(
        status=_status_from_lists(warnings, redlines, criticals),
        warnings=tuple(warnings),
        redlines=tuple(redlines),
        criticals=tuple(criticals),
        arch=arch_low,
        step_done=int(step_done),
    )


# ---------------------------------------------------------------------------
# PROBE_REGISTRY 适配入口
# ---------------------------------------------------------------------------

def run_health_probe(
    model: torch.nn.Module,
    cfg: Any = None,
    bundle: Any = None,
    *,
    probes: dict[str, Any] | None = None,
    dist_ctx: DistContext | None = None,
    arch: str | None = None,
    step_done: int = 0,
    warmup_steps: int = 0,
    loss_val: float = 0.0,
    grad_norm_val: float = 0.0,
) -> dict[str, Any]:
    """统一 ``health`` 探针入口：提取并归约 ``model.last_probes`` 后返回结构化判定字典。"""
    _ = bundle
    extracted = dict(probes) if probes is not None else extract_probes_ddp(model, dist_ctx=dist_ctx)
    resolved_arch = arch
    if resolved_arch is None and cfg is not None:
        resolved_arch = getattr(getattr(cfg, "model", cfg), "arch", None)
    if resolved_arch is None:
        resolved_arch = getattr(getattr(model, "cfg", None), "arch", None) or "loop_omni_v4"

    cfg_sec: dict[str, Any] | None = None
    if cfg is not None and hasattr(cfg, "model"):
        sec_val = getattr(cfg.model, str(resolved_arch), None)
        if isinstance(sec_val, dict):
            cfg_sec = sec_val

    verdict = evaluate_adaptive_health_probe(
        extracted,
        arch=str(resolved_arch),
        step_done=step_done,
        warmup_steps=warmup_steps,
        cfg_section=cfg_sec,
        loss_val=loss_val,
        grad_norm_val=grad_norm_val,
    )
    return {
        **verdict.to_dict(),
        "arch": verdict.arch,
        "step_done": verdict.step_done,
        "probes": extracted,
    }


__all__ = [
    "CORE_ACTIVE_RATE_MOD_KEYS",
    "COUNT_PROBE_KEYS",
    "HealthAbortError",
    "HealthVerdict",
    "LOOP_DEPTH_MEAN_MOD_KEYS",
    "evaluate_adaptive_health_probe",
    "evaluate_health_probe",
    "evaluate_v3_health_probe",
    "evaluate_v4_health_probe",
    "extract_probes_ddp",
    "format_v4_probe_summary",
    "preserve_model_probes",
    "run_health_probe",
    "to_python_probe_value",
]
