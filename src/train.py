"""训练循环与命令行入口。

用法：
    python -m src.train --config configs/<配置名>.json
    python -m src.train --config <intent.json> --run-dir runs/<目录>   # 控制台启动路径

停止协议：控制面（控制台）向 run 目录写入 stop.flag 请求停止；训练循环在步边界
响应，正常收尾并记录终态事件 {"event": "exit", "reason": "done"|"stopped"|"error"|"health_abort"}。
"""
from __future__ import annotations

import argparse
from collections import deque
from dataclasses import replace
import gc
import inspect
import json
import math
import os
from pathlib import Path
import statistics
import time
import traceback
from typing import Any

import torch

from .checkpoint import (assert_matches, checkpoint_name, latest_checkpoint,
                         load_checkpoint, restore_rng, save_checkpoint)
from .common import Timer, pick_compute_dtype, pick_device, seed_all, supports_fp8
from .config import Config, config_to_dict, load_config
from .dataloader import AsyncCudaPrefetcher, TokenStream, take_eval_batches
from .dataset import prepare_corpus
from .evaluate import EVAL_BATCH_ROWS, evaluate_bpb, sample_and_save
from .experiment import RunLogger, plan_run_dir
from .model import build_model, enable_matmul_fp8
from .optim import build_optimizer, format_optimizer_ledger, lr_multiplier, set_lr
from .tokenizer import load_tokenizer

PROJECT_ROOT = Path(__file__).resolve().parents[1]


class HealthAbortError(RuntimeError):
    """Tier-3 健康探针自动熔断异常（保存 abort 检查点并以 health_abort 非零退出）。"""

    def __init__(
        self,
        step: int,
        reasons: list[str],
        stats: dict[str, Any] | None = None,
        abort_checkpoint: Path | None = None,
    ):
        self.step = int(step)
        self.reasons = list(reasons)
        self.stats = dict(stats or {})
        self.abort_checkpoint = abort_checkpoint
        super().__init__(f"step {step} 触发健康熔断: {'; '.join(self.reasons)}")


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
    """按 Loop-Omni v0.2.0 健康探针规则判定结构状态（ok / warn / redline / critical）。"""
    warnings: list[str] = []
    redlines: list[str] = []
    criticals: list[str] = []

    loss_val = stats.get("loss")
    if loss_val is not None and not math.isfinite(float(loss_val)):
        criticals.append(f"loss={loss_val} (NaN/Inf)")

    # 1. 梯度范数与 50 步滑窗高梯度占比（防随机深度下浅步插花掩盖深步连炸）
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

    # 2. InfiLoop gamma_r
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

    # 3. Core 有效差分（仅 R >= 2 有意义）与正交工作区稳态指标 h_orth_ratio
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

    # 4. 循环深度净收益（仅告警，不熔断）
    delta_bpb = stats.get("loop_depth_delta_bpb")
    if delta_bpb is not None and progress >= 0.30 and float(delta_bpb) <= 0.0:
        warnings.append(f"loop_depth_delta_bpb={float(delta_bpb):.4f} <= 0 (30% 进度后无深度净收益)")

    # 5. MoE 活跃度、最大负载与偏置幅值（warmup 期内豁免 max_load > 4.0x warn，保留 > 10.0x 红线）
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
            warnings.append(
                f"MoE 均衡告警 (core_act={act_c:.3f}, max_load={mload:.2f}x)"
            )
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

    # 6. MLA Logit 峰值 & MuonClip 触发率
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

    if criticals:
        status = "critical"
    elif redlines:
        status = "redline"
    elif warnings:
        status = "warn"
    else:
        status = "ok"
    return {
        "status": status,
        "warnings": warnings,
        "redlines": redlines,
        "criticals": criticals,
    }


def _check_mix_manifest_gate(derived_dir: Path | None, run: RunLogger) -> None:
    """若语料目录下存在 mix_manifest.json，强制校验 gate_passed is True 才允许开训。"""
    if derived_dir is None:
        return
    manifest_path = Path(derived_dir) / "mix_manifest.json"
    if not manifest_path.is_file():
        return
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"无法读取语料门禁清单 {manifest_path}: {exc}") from exc
    if not isinstance(manifest, dict) or manifest.get("gate_passed") is not True:
        val = manifest.get("gate_passed") if isinstance(manifest, dict) else None
        raise ValueError(
            f"语料门禁未通过（mix_manifest.json 中 gate_passed={val!r}），拒绝开训: {manifest_path}"
        )
    run.log_line(f"[data] mix_manifest.json 门禁校验通过 (gate_passed=True): {manifest_path.name}")


def _merge_env_json(env_path: Path, extra: dict[str, Any]) -> None:
    """将启动期自检摘要（如 KDA 核信息）合并写入 env.json。"""
    if not env_path.is_file():
        return
    try:
        obj = json.loads(env_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return
    if not isinstance(obj, dict):
        return
    obj.update(extra)
    env_path.write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding="utf-8")


@torch.no_grad()
def _eval_loop_bpb_at_depths(
    model,
    x: torch.Tensor,
    y: torch.Tensor,
    token_bytes: torch.Tensor,
    depths: tuple[int, ...],
) -> dict[int, float]:
    """轻量评估多个循环深度 R 下的 bpb（逐行前向防峰值显存膨胀，结束后恢复 train/eval 模式）。"""
    was_training = model.training
    out: dict[int, float] = {}
    try:
        for r in dict.fromkeys(int(d) for d in depths if int(d) >= 1):
            out[r] = evaluate_bpb(model, [(x, y)], token_bytes, loop_steps=r)
    finally:
        model.train(was_training)
    return out


def _assess_wddm_step(
    *,
    dt_s: float,
    tok_per_sec: float,
    eff_layers: int,
    vram_res_gib: float,
    norm_tps_window: deque[float],
    dt_per_layer_window: deque[float],
) -> dict[str, Any]:
    """按等效层数 P + C * R + D 归一化判定 WDDM 自身换页风险与外部桌面抢显存停顿。"""
    eff_l = max(1, int(eff_layers))
    norm_tps = float(tok_per_sec) * eff_l
    dt_per_layer = float(dt_s) / eff_l
    med_norm_tps = statistics.median(norm_tps_window) if len(norm_tps_window) >= 20 else None
    med_dt = (
        statistics.median(dt_per_layer_window) * eff_l
        if len(dt_per_layer_window) >= 20
        else None
    )
    vram_warn = vram_res_gib > 5.0
    paging_risk = (vram_res_gib > 5.5) or (
        med_norm_tps is not None
        and vram_res_gib > 5.2
        and norm_tps < 0.70 * med_norm_tps
    )
    ext_gpu_contention = (
        med_dt is not None
        and vram_res_gib <= 5.0
        and dt_s > max(30.0, 10.0 * med_dt)
    )
    return {
        "vram_warn": bool(vram_warn or paging_risk),
        "wddm_paging_risk": bool(paging_risk),
        "ext_gpu_contention": bool(ext_gpu_contention),
        "norm_tps": norm_tps,
        "dt_per_layer": dt_per_layer,
        "med_dt": med_dt,
    }


def _apply_micro_batch_override(cfg: Config, micro_batch_size: int | None) -> Config:
    """按 CLI --micro-batch-size 覆写微批大小并自动重算 grad_accum_steps。

    仅当 micro_batch_size >= 1 且 batch_tokens % (sequence_len * micro_batch_size) == 0 时放行，
    保持 batch_tokens / rows_per_batch / sequence_len 严格不变以匹配 checkpoint 执行等价白名单。
    """
    if micro_batch_size is None:
        return cfg
    mb = int(micro_batch_size)
    denom = cfg.model.sequence_len * mb
    if mb < 1 or cfg.train.batch_tokens % denom != 0:
        raise ValueError(
            f"--micro-batch-size={mb} 非法：必须 >= 1 且满足 "
            f"batch_tokens ({cfg.train.batch_tokens}) % "
            f"(sequence_len ({cfg.model.sequence_len}) * micro_batch_size) == 0"
        )
    new_accum = cfg.train.batch_tokens // denom
    return replace(
        cfg,
        train=replace(cfg.train, micro_batch_size=mb, grad_accum_steps=new_accum),
    )


VALID_CKPT_MODES: tuple[str, ...] = ("all", "kda", "deep3", "kda+deep3", "none")


@torch.no_grad()
def _compute_grad_norm(parameters) -> torch.Tensor:
    """仅计算梯度 L2 范数（复用 torch.nn.utils.get_total_norm，不原地改写 p.grad）。"""
    grads = [p.grad for p in parameters if p.grad is not None]
    if not grads:
        return torch.tensor(0.0)
    return torch.nn.utils.get_total_norm(
        grads, norm_type=2.0, error_if_nonfinite=False, foreach=None,
    )


def _apply_grad_checkpoint_override(cfg: Config, grad_checkpoint: bool | None) -> Config:
    """按 CLI --grad-checkpoint / --no-grad-checkpoint 覆写 model.loop_omni.grad_checkpoint。

    缺省 None 不改动配置；显式传值时与 checkpoint.py `_EXEC_EQUIV_FIELDS` 协同放行续训切换。
    """
    if grad_checkpoint is None:
        return cfg
    if cfg.model.arch != "loop_omni" or cfg.model.loop_omni is None:
        raise ValueError("--grad-checkpoint / --no-grad-checkpoint 仅适用于 arch=loop_omni 模型")
    return replace(
        cfg,
        model=replace(
            cfg.model,
            loop_omni={**cfg.model.loop_omni, "grad_checkpoint": bool(grad_checkpoint)},
        ),
    )


def _resolve_ckpt_mode(
    cfg: Config,
    grad_checkpoint: bool | None,
    ckpt_mode: str | None,
) -> tuple[Config, str | None]:
    """校验并合并 --grad-checkpoint 与 --ckpt-mode，不向 config.loop_omni 写入未声明键。"""
    if ckpt_mode is None:
        return _apply_grad_checkpoint_override(cfg, grad_checkpoint), None
    mode = str(ckpt_mode)
    if mode not in VALID_CKPT_MODES:
        raise ValueError(
            f"--ckpt-mode={mode!r} 非法：仅支持 {', '.join(VALID_CKPT_MODES)}"
        )
    if cfg.model.arch != "loop_omni" or cfg.model.loop_omni is None:
        raise ValueError("--ckpt-mode 仅适用于 arch=loop_omni 模型")
    mode_enables_ckpt = (mode != "none")
    if grad_checkpoint is not None and bool(grad_checkpoint) != mode_enables_ckpt:
        raise ValueError(
            f"--ckpt-mode={mode} 与 --{'grad-checkpoint' if grad_checkpoint else 'no-grad-checkpoint'} 冲突"
        )
    return _apply_grad_checkpoint_override(cfg, mode_enables_ckpt), mode


class _CudaGraphMicroStep:
    """Windows WDDM 安全的单 micro-step torch.cuda.CUDAGraph 捕获与复放管理器。

    设计要点：
    - 前 `warmup_steps`（默认 2）个训练步在专用侧流 `capture_stream` 上 eager 执行，确保全部
      NVRTC .cubin 编译、cuBLAS/cuDNN workspace、p.grad 与优化器状态在同流上完全就位；
    - 配合 `optimizer.zero_grad(set_to_none=False)` 固定所有活跃 `p.grad` 地址与共享 `loss_acc`
      地址，捕获单次 `forward + (loss / accum).backward() + loss_acc.add_(loss.detach())`；
    - 使用 `capture_error_mode="thread_local"` 避免后台 `AsyncCudaPrefetcher` 线程在独立
      `copy_stream` 上执行异步 H2D 时误触全局捕获冲突；
    - 多微步 `grad_accum` 逐微步 `static_x/y.copy_(..., non_blocking=True); graph.replay()`，
      累加 `p.grad`、`loss_acc`、MLA `_max_logit` 与 MoE `_step_counts/_window_counts` 与 eager
      严格等价，且单次 replay 耗时极短（<< 0.5s），绝不触碰 WDDM 2s TDR；
    - CPU / `--no-cuda-graph` / FP8 / 非目标 shape / 捕获异常时自动无缝回退 eager。
    """

    def __init__(
        self,
        model: torch.nn.Module,
        *,
        device: torch.device,
        target_shape: tuple[int, int],
        accum: int,
        enabled: bool,
        run: RunLogger | None = None,
        warmup_steps: int = 2,
        max_graph_loop_steps: int | None = 8,
    ):
        self.model = model
        self.device = device
        self.target_shape = (int(target_shape[0]), int(target_shape[1]))
        self.accum = int(accum)
        self.enabled = bool(enabled and device.type == "cuda" and torch.cuda.is_available())
        self.run = run
        self.warmup_steps = max(1, int(warmup_steps))
        self.max_graph_loop_steps = (
            int(max_graph_loop_steps) if max_graph_loop_steps is not None else None
        )
        self.capture_stream: torch.cuda.Stream | None = (
            torch.cuda.Stream(device=device) if self.enabled else None
        )
        self._supports_mem_pool = bool(
            self.enabled
            and hasattr(torch.cuda, "MemPool")
            and hasattr(torch.cuda, "use_mem_pool")
        )
        self.pool: Any = None
        self.graphs: dict[int | None, torch.cuda.CUDAGraph] = {}
        self.static_x: torch.Tensor | None = None
        self.static_y: torch.Tensor | None = None
        self._loss_acc_ptr: int | None = None
        self._warmed_up = False
        self._capture_count = 0
        self._logged_loop_steps: set[int | None] = set()
        self.failed = False
        try:
            self._supports_grad_scale = "grad_scale" in inspect.signature(model.forward).parameters
        except (TypeError, ValueError):
            self._supports_grad_scale = False
        self._micro_grad_scale = 1.0 / float(self.accum)

    @property
    def is_captured(self) -> bool:
        return bool(self.graphs)

    @property
    def zero_grad_set_to_none(self) -> bool:
        # 启用且未失败时固定 p.grad 地址（set_to_none=False）供 CUDAGraph 原地累加梯度
        return not (self.enabled and not self.failed)

    def _run_eager(
        self,
        x: torch.Tensor,
        y: torch.Tensor,
        loss_acc: torch.Tensor,
        *,
        loop_steps: int | None = None,
    ) -> None:
        if self._supports_grad_scale:
            if loop_steps is not None:
                _, loss = self.model(x, y, loop_steps=loop_steps, grad_scale=self._micro_grad_scale)
            else:
                _, loss = self.model(x, y, grad_scale=self._micro_grad_scale)
            loss.backward()
        else:
            if loop_steps is not None:
                _, loss = self.model(x, y, loop_steps=loop_steps)
            else:
                _, loss = self.model(x, y)
            (loss / self.accum).backward()
        loss_acc.add_(loss.detach())
        del loss

    def _compact_active_grads(self) -> None:
        """紧缩活跃参数的 p.grad，清除 eager warmup 期间与激活块交错造成的段碎片。

        仅在每步首个微批（p.grad 刚清零）捕获前调用；严格保持休眠参数 p.grad is None 不变。
        """
        active_ps = [p for p in self.model.parameters() if p.grad is not None]
        if not active_ps:
            return
        for p in active_ps:
            p.grad = None
        gc.collect()
        torch.cuda.synchronize(self.device)
        torch.cuda.empty_cache()
        for p in active_ps:
            p.grad = torch.zeros_like(p)

    def run_micro_step(
        self,
        x: torch.Tensor,
        y: torch.Tensor,
        loss_acc: torch.Tensor,
        *,
        step_index: int,
        mb_index: int = 0,
        loop_steps: int | None = None,
    ) -> None:
        shape_ok = (tuple(x.shape) == self.target_shape and tuple(y.shape) == self.target_shape)
        graph_allowed = not (
            loop_steps is not None
            and self.max_graph_loop_steps is not None
            and loop_steps > self.max_graph_loop_steps
        )
        # 深尾 (loop_steps > max_graph_loop_steps) 复用已捕获图共享 MemPool 跑完整 eager，避免默认池双份激活显存
        if (
            not graph_allowed
            and self.enabled
            and not self.failed
            and shape_ok
            and bool(self.graphs)
            and self.pool is not None
            and self.capture_stream is not None
        ):
            cur = torch.cuda.current_stream(self.device)
            self.capture_stream.wait_stream(cur)
            x.record_stream(self.capture_stream)
            y.record_stream(self.capture_stream)
            with torch.cuda.stream(self.capture_stream), torch.cuda.use_mem_pool(self.pool):
                self._run_eager(x, y, loss_acc, loop_steps=loop_steps)
            cur.wait_stream(self.capture_stream)
            return
        if not self.enabled or self.failed or not shape_ok or not graph_allowed:
            self._run_eager(x, y, loss_acc, loop_steps=loop_steps)
            return

        graph = self.graphs.get(loop_steps)
        if graph is not None:
            if loss_acc.data_ptr() != self._loss_acc_ptr:
                self._run_eager(x, y, loss_acc, loop_steps=loop_steps)
                return
            assert self.static_x is not None and self.static_y is not None
            self.static_x.copy_(x, non_blocking=True)
            self.static_y.copy_(y, non_blocking=True)
            graph.replay()
            return

        assert self.capture_stream is not None
        if not self._warmed_up and step_index < self.warmup_steps:
            cur = torch.cuda.current_stream(self.device)
            self.capture_stream.wait_stream(cur)
            x.record_stream(self.capture_stream)
            y.record_stream(self.capture_stream)
            with torch.cuda.stream(self.capture_stream):
                self._run_eager(x, y, loss_acc, loop_steps=loop_steps)
            cur.wait_stream(self.capture_stream)
            return

        self._warmed_up = True
        # 仅在步首微批（p.grad 为全零）执行捕获，防止中途覆盖已累加梯度
        if mb_index != 0:
            self._run_eager(x, y, loss_acc, loop_steps=loop_steps)
            return

        # 致命内存红线：仅在首次捕获任何图前执行一次梯度紧缩、静态张量与共享 MemPool 创建；
        # 后续遇到新 loop_steps 绝不再调用 _compact_active_grads()，防止旧图内 p.grad 地址失效。
        if not self.graphs:
            self._compact_active_grads()
            self.static_x = x.detach().clone()
            self.static_y = y.detach().clone()
            self._loss_acc_ptr = int(loss_acc.data_ptr())
            self.pool = torch.cuda.MemPool() if self._supports_mem_pool else None
            gc.collect()
        else:
            if loss_acc.data_ptr() != self._loss_acc_ptr:
                self._run_eager(x, y, loss_acc, loop_steps=loop_steps)
                return
            assert self.static_x is not None and self.static_y is not None
            self.static_x.copy_(x, non_blocking=True)
            self.static_y.copy_(y, non_blocking=True)

        graph = torch.cuda.CUDAGraph()
        try:
            graph_kwargs: dict[str, Any] = {
                "stream": self.capture_stream,
                "capture_error_mode": "thread_local",
            }
            if self.pool is not None:
                graph_kwargs["pool"] = self.pool
            with torch.cuda.graph(graph, **graph_kwargs):
                if self._supports_grad_scale:
                    if loop_steps is not None:
                        _, g_loss = self.model(
                            self.static_x, self.static_y,
                            loop_steps=loop_steps, grad_scale=self._micro_grad_scale,
                        )
                    else:
                        _, g_loss = self.model(
                            self.static_x, self.static_y, grad_scale=self._micro_grad_scale,
                        )
                    g_loss.backward()
                else:
                    if loop_steps is not None:
                        _, g_loss = self.model(self.static_x, self.static_y, loop_steps=loop_steps)
                    else:
                        _, g_loss = self.model(self.static_x, self.static_y)
                    (g_loss / self.accum).backward()
                loss_acc.add_(g_loss.detach())
                del g_loss
            self.graphs[loop_steps] = graph
            self._capture_count += 1
            if self.run is not None and loop_steps not in self._logged_loop_steps:
                self._logged_loop_steps.add(loop_steps)
                loop_tag = f" loop_steps={loop_steps}" if loop_steps is not None else ""
                self.run.log_line(
                    f"[cuda-graph] 已捕获训练微步图{loop_tag} shape={self.target_shape} accum={self.accum}"
                )
        except Exception as exc:
            self.failed = True
            self.pause()
            if self.run is not None:
                self.run.log_line(f"[cuda-graph] 捕获失败，自动回退 eager：{exc!r}")
            try:
                torch.cuda.synchronize(self.device)
                torch.cuda.empty_cache()
            except Exception:
                pass
            # 捕获失败时原微批未实际执行计算，立即走 eager 补跑保证零丢批
            self._run_eager(x, y, loss_acc, loop_steps=loop_steps)
            return

        # 捕获本身仅录制不执行：立即复放完成当前微批
        graph.replay()

    def run_optimizer_and_post_step(
        self,
        optimizer,
        post_step_fn=None,
        *,
        grad_scale: torch.Tensor | float | None = None,
    ) -> None:
        """在图就绪时于同流共享 MemPool 内执行 optimizer.step() + post_step()，避免默认池双份峰值。"""
        def _do_step() -> None:
            if grad_scale is not None:
                optimizer.step(grad_scale=grad_scale)
            else:
                optimizer.step()
            if post_step_fn is not None:
                post_step_fn()

        if bool(self.graphs) and self.pool is not None and self.capture_stream is not None:
            cur = torch.cuda.current_stream(self.device)
            self.capture_stream.wait_stream(cur)
            if isinstance(grad_scale, torch.Tensor) and grad_scale.is_cuda:
                grad_scale.record_stream(self.capture_stream)
            with torch.cuda.stream(self.capture_stream), torch.cuda.use_mem_pool(self.pool):
                _do_step()
            cur.wait_stream(self.capture_stream)
            return
        _do_step()

    def pause(self) -> None:
        """在评估/健康探针/采样前临时释放图私有显存池（保留预热态，下步首微批即时重捕）。"""
        had_graph = bool(self.graphs) or self.pool is not None
        for g in self.graphs.values():
            try:
                g.reset()
            except Exception:
                pass
        self.graphs.clear()
        self.pool = None
        self.static_x = None
        self.static_y = None
        self._loss_acc_ptr = None
        if had_graph and self.device.type == "cuda":
            try:
                torch.cuda.empty_cache()
            except Exception:
                pass

    def close(self) -> None:
        """释放已捕获图及其私有显存池（幂等）。"""
        self.pause()
        self.capture_stream = None


def _build_geometric_loop_probs(
    r_min: int, r_max: int, decay: float, peak: int = 0,
) -> torch.Tensor:
    """构造几何采样概率：peak>0 时为中心对称衰减 w_r=λ^|r-peak|；peak=0 时峰值=1 单调递减。"""
    if peak > 0:
        exps = (torch.arange(r_min, r_max + 1, dtype=torch.float64) - peak).abs()
    else:
        exps = torch.arange(0, r_max - r_min + 1, dtype=torch.float64)
    weights = float(decay) ** exps
    return weights / weights.sum()


def run_training(cfg: Config, run: RunLogger, device: torch.device | None = None,
                 max_steps: int | None = None,
                 project_root: Path | None = None,
                 resume: bool = False,
                 use_cuda_graph: bool = True,
                 kda_ckpt_step: int | None = None,
                 ckpt_mode: str | None = None) -> dict:
    """跑一次完整训练。max_steps 非空时截断步数（冒烟 / 测试用）。

    resume=True 时从 run 目录的最新检查点恢复全部状态（模型 / 优化器 / 数据流
    位置 / 随机状态）并从已完成步数继续；检查点与当前配置不一致时立即报错。

    返回：{"final_bpb", "steps", "stopped"}——steps 为实际完成步数；
    stopped 表示因停止请求提前退出（步边界响应）。
    """
    root = project_root if project_root is not None else PROJECT_ROOT
    device = device if device is not None else pick_device("auto")
    compute_dtype = pick_compute_dtype(device)
    seed_all(cfg.train.seed)

    if not resume:
        # 续训保留首段的配置与环境快照（意图由 run 目录的 intent.json 提供）
        run.write_config_snapshot(config_to_dict(cfg))
        run.write_env_info(device, compute_dtype)

    # ---- 数据 ----
    tok_dir = cfg.data.tokenizer_dir
    if tok_dir is not None and not Path(tok_dir).is_absolute():
        tok_dir = root / tok_dir
    tokenizer = load_tokenizer(cfg.data.kind, tok_dir)
    cfg.model.vocab_size = tokenizer.vocab_size          # 装配期注入
    data = prepare_corpus(cfg.data, tokenizer, root)
    _check_mix_manifest_gate(data.get("derived_dir"), run)
    if data["kind"] == "encoded":
        files = data["files"]
        train_stream = TokenStream(files, cfg.model.sequence_len, device,
                                   stop=data["val_start"])
        val_stream = TokenStream(files, cfg.model.sequence_len, device,
                                 start=data["val_start"])
        run.log_line(f"语料 {data['derived_dir'].name} | 文件 {len(files)} 个 | "
                     f"文档 {data['total_docs']:,} 篇 | "
                     f"val 起点 {data['val_start'][0]}:{data['val_start'][1]}")
    else:
        train_stream = TokenStream([data["train_path"]], cfg.model.sequence_len, device)
        val_stream = TokenStream([data["val_path"]], cfg.model.sequence_len, device)
    token_bytes = torch.tensor(tokenizer.token_bytes(), dtype=torch.float32, device=device)

    # ---- 模型与优化器 ----
    model = build_model(cfg.model, compute_dtype=compute_dtype).to(device)
    if hasattr(model, "set_bos_id"):
        model.set_bos_id(tokenizer.bos_id)
    effective_ckpt_mode = ckpt_mode
    if effective_ckpt_mode is None and isinstance(cfg.model.loop_omni, dict):
        cfg_cm = cfg.model.loop_omni.get("ckpt_mode")
        if cfg_cm is not None:
            effective_ckpt_mode = str(cfg_cm)
    if effective_ckpt_mode is not None:
        if effective_ckpt_mode not in VALID_CKPT_MODES:
            raise ValueError(
                f"ckpt_mode={effective_ckpt_mode!r} 非法：仅支持 {', '.join(VALID_CKPT_MODES)}"
            )
        if hasattr(model, "set_ckpt_mode"):
            model.set_ckpt_mode(effective_ckpt_mode)
            run.log_line(f"[loop_omni] ckpt_mode={effective_ckpt_mode}")
    if hasattr(model, "set_kda_ckpt_step"):
        if kda_ckpt_step is not None:
            model.set_kda_ckpt_step(kda_ckpt_step)
        elif (
            device.type == "cuda"
            and cfg.model.head_dim == 64
            and cfg.train.micro_batch_size >= 4
            and not os.environ.get("KDA_CKPT_STEP", "").strip()
        ):
            # D=64 且 micro>=4 (B*H*8>=128 块) 自动启用 ckpt_step=8 -> 22.8KB SMEM / 4 blks/SM 单波跑满
            model.set_kda_ckpt_step(8)
    if cfg.train.compute == "fp8":
        if not supports_fp8(device):
            raise RuntimeError(
                f"配置要求 FP8 训练（train.compute=fp8），但设备不支持：{device}"
                "（需要 CUDA 且算力 >= 8.9）"
            )
        enable_matmul_fp8(model)
    optimizer = build_optimizer(model, cfg.train)

    # ---- KDA NVRTC 核自检（§6.4.3 零溢出门禁）----
    if cfg.model.arch == "loop_omni" and device.type == "cuda" and cfg.model.head_dim in (64, 128):
        try:
            from .kda_nvrtc import get_kda_kernel_info
            kda_info = get_kda_kernel_info(
                cfg.model.head_dim,
                ckpt_step=getattr(model, "kda_ckpt_step", None),
            )
            run.log_line(
                f"[kda] sm={kda_info.get('sm')} bin={kda_info.get('bin_kind')} "
                f"cache_hit={kda_info.get('cache_hit')} "
                f"ckpt_step={kda_info.get('ckpt_step')} "
                f"fwd_spill={kda_info.get('fwd_local_spill_bytes')}B "
                f"bwd_spill={kda_info.get('bwd_local_spill_bytes')}B "
                f"red_spill={kda_info.get('reduce_local_spill_bytes', 0)}B "
                f"bwd_smem={kda_info.get('bwd_shared_bytes')}B "
                f"bwd_occ={kda_info.get('bwd_blocks_per_sm', -1)}blks/SM"
            )
            if not resume:
                _merge_env_json(run.run_dir / "env.json", {"kda_kernel": kda_info})
            if kda_info.get("available") and (
                int(kda_info.get("fwd_local_spill_bytes", 0)) > 0
                or int(kda_info.get("bwd_local_spill_bytes", 0)) > 0
                or int(kda_info.get("reduce_local_spill_bytes", 0)) > 0
            ):
                raise RuntimeError(
                    f"NVRTC KDA 核存在局部内存溢出（违反 §6.4.3 零溢出门禁）：{kda_info}"
                )
        except RuntimeError:
            raise
        except Exception as exc:
            run.log_line(f"[kda] NVRTC 核信息采集跳过：{exc!r}")

    total_steps = cfg.train.num_steps if max_steps is None else min(cfg.train.num_steps, max_steps)
    micro = cfg.train.micro_batch_size
    accum = cfg.train.grad_accum_steps

    # ---- 续训：从检查点恢复全部状态 ----
    start_step = 0
    plan_diffs: list[str] = []
    if resume:
        ckpt_path = latest_checkpoint(run.run_dir)
        if ckpt_path is None:
            raise FileNotFoundError(
                f"续训需要检查点，但 {run.run_dir / 'checkpoints'} 下没有 step_*.pt")
        payload = load_checkpoint(ckpt_path, device="cpu")
        plan_diffs = assert_matches(payload, cfg=cfg, tokenizer=tokenizer)
        start_step = int(payload["step"])
        if start_step >= total_steps:
            raise ValueError(
                f"检查点已完成 {start_step} 步，达到目标 {total_steps} 步，无需续训")
        model.load_state_dict(payload.pop("model"))
        optimizer.load_state_dict(payload.pop("optimizer"))
        # ---- 数据位置续点 ----
        old_state = payload.get("data_state") or {}
        if old_state.get("kind") == "stream-position":
            train_stream.load_state(old_state)          # 同代：精确恢复（含语料前缀校验）
        else:
            # 旧代位置记录（文档水位线）已废弃：按「已训 token 数」恒等式续点——
            # 每步推进 = 行数 × 行长（行 = sequence_len + 1 个连续 token）。
            pos = start_step * cfg.train.rows_per_batch * (cfg.model.sequence_len + 1)
            train_stream.seek(pos)
            run.log_line(f"旧代数据位置记录已废弃：按已训 {start_step} 步续点（流位置 {pos:,}）")
        restore_rng(payload["rng"])
        run.log_line(f"从检查点恢复：{ckpt_path.name}（已完成 {start_step} 步）")
        if plan_diffs:
            run.log_line("训练计划已变更（延长）：" + "；".join(plan_diffs))
        run.log_metrics({"event": "resume", "step": start_step, "checkpoint": ckpt_path.name})
        if plan_diffs:
            run.log_metrics({"event": "extend", "step": start_step, "diffs": plan_diffs})

    loop_omni_cfg = cfg.model.loop_omni or {}
    bias_clamp_val = float(getattr(getattr(model, "cfg", None), "bias_clamp", 2.0))
    prelude_layers_val = int(loop_omni_cfg.get("prelude_layers", 4))
    core_layers_val = int(loop_omni_cfg.get("core_layers", 4))
    coda_layers_val = int(loop_omni_cfg.get("coda_layers", 4))
    loop_steps_val = int(loop_omni_cfg.get("loop_steps", 1))
    loop_train_min = int(loop_omni_cfg.get("loop_train_min", 0))
    loop_train_max = int(loop_omni_cfg.get("loop_train_max", 0))
    loop_train_peak = int(loop_omni_cfg.get("loop_train_peak", 0))
    loop_train_decay = float(loop_omni_cfg.get("loop_train_decay", 0.0))
    muon_clip_tau_val = float(loop_omni_cfg.get("muon_clip_tau", 0.0))
    use_random_loop_steps = bool(
        cfg.model.arch == "loop_omni"
        and loop_train_min > 0
        and loop_train_max > loop_train_min
    )
    loop_probs = (
        _build_geometric_loop_probs(
            loop_train_min, loop_train_max, loop_train_decay, peak=loop_train_peak,
        )
        if (use_random_loop_steps and loop_train_decay > 0.0)
        else None
    )

    precision_note = "（矩阵乘 FP8 实验）" if cfg.train.compute == "fp8" else ""
    run.log_line(f"配置 {cfg.name} | 设备 {device} | 计算精度 {compute_dtype}{precision_note}")
    run.log_line(f"模型参数 {model.num_params():,}（推导基准 {model.num_scaling_params():,}）")
    if cfg.train.optimizer == "normuon":
        run.log_line(f"[optim] {format_optimizer_ledger(optimizer)}")
    if cfg.model.arch == "loop_omni":
        if loop_probs is not None:
            r_vals = torch.arange(loop_train_min, loop_train_max + 1, dtype=torch.float64)
            mean_r = float((r_vals * loop_probs).sum().item())
            if loop_train_peak > 0:
                loop_desc = (
                    f"峰值={loop_train_peak} 对称衰减 [{loop_train_min}, {loop_train_max}] "
                    f"(decay={loop_train_decay}, E[R]={mean_r:.2f})"
                )
            else:
                loop_desc = (
                    f"峰值=1 几何递减 [{loop_train_min}, {loop_train_max}] "
                    f"(decay={loop_train_decay}, E[R]={mean_r:.2f})"
                )
        elif use_random_loop_steps:
            loop_desc = f"随机循环 [{loop_train_min}, {loop_train_max}] (基准 {loop_steps_val})"
        else:
            loop_desc = f"固定循环 {loop_steps_val}"
        run.log_line(f"[loop_omni] {loop_desc} | muon_clip_tau={muon_clip_tau_val}")
    run.log_line(f"数据 train {data['train_tokens']:,} / val {data['val_tokens']:,} token")
    run.log_line(f"训练 {total_steps} 步 × {cfg.train.batch_tokens} token"
                 f"（micro {micro} × 累积 {accum}）")

    # 学习率取用函数：默认原曲线原坐标；计划延长时切换为「接管段」——
    # 段坐标（自 start_step 起）+ 起点倍率接管，与旧段终点连续衔接。
    if plan_diffs:
        snap_train = replace(
            cfg.train, num_steps=int(payload["config"]["train"]["num_steps"]))
        start_frac = lr_multiplier(max(start_step - 1, 0), snap_train)
        seg_train = replace(cfg.train, num_steps=cfg.train.num_steps - start_step)
        run.log_line(f"[lr] 延长接管段：段长 {seg_train.num_steps} 步，"
                     f"起点倍率 {start_frac:.3f}（自检查点末步连续接入）")

        def lr_at(step: int) -> float:
            return lr_multiplier(step - start_step, seg_train,
                                 start_frac=start_frac)
    else:
        def lr_at(step: int) -> float:
            return lr_multiplier(step, cfg.train)

    timer = Timer(device)
    is_wddm_8gb = False
    if device.type == "cuda":
        total_vram_gib = torch.cuda.get_device_properties(device).total_memory / (1024 ** 3)
        is_wddm_8gb = (os.name == "nt" and total_vram_gib <= 9.0)

    def _empty_cuda_cache() -> None:
        if device.type == "cuda":
            torch.cuda.empty_cache()

    def do_eval(step: int) -> float:
        # 评估集大小 = eval_batches × EVAL_BATCH_ROWS（固定行数，与 micro 无关）
        batches = take_eval_batches(val_stream, cfg.eval.eval_batches, EVAL_BATCH_ROWS)
        bpb = evaluate_bpb(model, batches, token_bytes)
        run.log_line(f"[eval] step {step} | val bpb {bpb:.4f}")
        run.log_metrics({"event": "eval", "step": step, "val_bpb": bpb})
        _empty_cuda_cache()
        return bpb

    def do_sample(step: int) -> None:
        path = sample_and_save(model, tokenizer, cfg.eval.sample_prompts,
                               device, run.run_dir / "samples", step)
        run.log_line(f"[sample] step {step} -> {path.name}")
        run.log_metrics({"event": "sample", "step": step, "file": path.name})
        _empty_cuda_cache()

    last_saved = start_step if resume else 0

    def save_step(step_done: int, *, data_state_override: dict | None = None) -> None:
        """保存一次检查点（原子写；更新 last_saved 供收尾去重）。"""
        nonlocal last_saved
        path = run.run_dir / "checkpoints" / checkpoint_name(step_done)
        ds = data_state_override if data_state_override is not None else train_stream.state()
        save_checkpoint(path, step=step_done, model=model, optimizer=optimizer,
                        data_state=ds, cfg=cfg, tokenizer=tokenizer)
        last_saved = step_done
        run.log_line(f"[ckpt] step {step_done} -> {path.name}")
        run.log_metrics({"event": "ckpt", "step": step_done, "file": path.name})
        _empty_cuda_cache()

    def abort_with_checkpoint(
        step_done: int,
        reasons: list[str],
        stats: dict[str, Any],
        *,
        data_state_override: dict | None = None,
    ) -> None:
        """Tier-3 自动熔断：落盘 step_XXXXXX_abort.pt，写 health_abort 事件并抛 HealthAbortError。"""
        nonlocal last_saved
        abort_path = run.run_dir / "checkpoints" / f"step_{step_done:06d}_abort.pt"
        ds = data_state_override if data_state_override is not None else train_stream.state()
        try:
            save_checkpoint(
                abort_path, step=step_done, model=model, optimizer=optimizer,
                data_state=ds, cfg=cfg, tokenizer=tokenizer,
            )
            last_saved = step_done
        except Exception as exc:
            run.log_line(f"[health][ABORT] 熔断快照保存失败：{exc!r}")
            abort_path = None
        run.log_line(f"[health][ABORT] step {step_done} | {'; '.join(reasons)}")
        run.log_metrics({
            "event": "health_abort",
            "step": step_done,
            "reasons": reasons,
            "checkpoint": abort_path.name if abort_path is not None else None,
            "stats": stats,
        })
        _empty_cuda_cache()
        raise HealthAbortError(step_done, reasons, stats=stats, abort_checkpoint=abort_path)

    # ---- Tier-1 / Tier-2 滑动统计缓冲 ----
    has_diag = hasattr(model, "diagnostic_stats")
    has_step_stats = hasattr(model, "step_window_stats") or hasattr(model, "pop_step_stats")
    loss_window: deque[float] = deque(maxlen=50)
    grad_high_window: deque[int] = deque(maxlen=50)
    norm_tps_window: deque[float] = deque(maxlen=100)
    dt_per_layer_window: deque[float] = deque(maxlen=100)
    # 近期 ~100 步 MLA 峰值与 MuonClip 触发窗口：(prev_step_done, step_done, peak, triggers, steps)
    mla_history: deque[tuple[int, int, float, int, int]] = deque(maxlen=128)
    mla_last_pop_step = start_step
    consecutive_redlines = 0
    wddm_warn_last_step = -1000

    def _window_mla_summary(cur_step: int) -> tuple[float, float, int]:
        cutoff = cur_step - 100
        matched = [row for row in mla_history if row[0] >= cutoff and row[1] <= cur_step]
        if not matched:
            matched = [row for row in mla_history if row[1] > cutoff and row[1] <= cur_step]
        peak = 0.0
        trigs = 0
        steps_cnt = 0
        for _, _, pk, tr, sc in matched:
            peak = max(peak, pk)
            trigs += tr
            steps_cnt += sc
        rate = (trigs / steps_cnt) if steps_cnt > 0 else 0.0
        return peak, rate, steps_cnt

    def _collect_tier1_mla(step_done: int) -> dict[str, float | int] | None:
        nonlocal mla_last_pop_step
        if not has_step_stats:
            return None
        if hasattr(model, "step_window_stats"):
            s = model.step_window_stats(reset=True)
        else:
            s = model.pop_step_stats()
        mla_history.append((
            mla_last_pop_step,
            step_done,
            float(s["mla_max_logit_peak"]),
            int(s["muon_clip_triggers"]),
            int(s["muon_clip_steps"]),
        ))
        mla_last_pop_step = step_done
        return s

    def do_health_probe(step_done: int, loss_val: float, grad_norm_val: float) -> dict[str, Any]:
        nonlocal consecutive_redlines

        # 直接从 val_stream 取 2 行固定验证样本（不调 take_eval_batches，不干扰评估行契约）
        val_stream.reset()
        diag_x, diag_y = val_stream.next_batch(2)
        # 关键时序：先调 diagnostic_stats 读取未清零的训练期 MLA 窗口统计，再由 _collect_tier1_mla 归档清零
        stats = model.diagnostic_stats(diag_x, reset_moe_window=True)
        _collect_tier1_mla(step_done)

        # 多深度 bpb 增益与 2×/4× 外推观测（如 R=1->4, R=4->8, R=4->16）
        r_base = max(1, loop_steps_val)
        r_2x = 2 * r_base
        r_4x = 4 * r_base
        bpbs = _eval_loop_bpb_at_depths(
            model, diag_x, diag_y, token_bytes, (1, r_base, r_2x, r_4x)
        )
        delta_bpb = round(bpbs[1] - bpbs[r_base], 6) if r_base > 1 else None
        extrap_delta_bpb = round(bpbs[r_base] - bpbs[r_2x], 6)
        extrap16_delta_bpb = round(bpbs[r_base] - bpbs[r_4x], 6)
        if delta_bpb is not None:
            stats["loop_depth_delta_bpb"] = delta_bpb
        stats["loop_extrap_delta_bpb"] = extrap_delta_bpb
        stats["loop_extrap16_delta_bpb"] = extrap16_delta_bpb

        win_peak, win_clip_rate, win_clip_steps = _window_mla_summary(step_done)
        stats["mla_max_logit_peak"] = round(max(float(stats.get("mla_max_logit_peak", 0.0)), win_peak), 4)
        if win_clip_steps > 0:
            stats["muon_clip_rate"] = round(win_clip_rate, 6)
        stats["muon_clip_window_steps"] = win_clip_steps
        stats["grad_norm"] = round(grad_norm_val, 4)
        stats["loss"] = round(loss_val, 6)
        grad_high_frac = (
            sum(grad_high_window) / len(grad_high_window)
            if grad_high_window
            else 0.0
        )
        stats["grad_high_frac_50"] = round(grad_high_frac, 6)
        stats["grad_high_window_steps"] = len(grad_high_window)
        if len(loss_window) >= 20:
            l_list = list(loss_window)
            stats["loss_std_50"] = round(statistics.pstdev(l_list), 6)
            jumps = sum(1 for a, b in zip(l_list, l_list[1:]) if abs(b - a) > 0.5)
            stats["loss_jump_frac_50"] = round(jumps / max(1, len(l_list) - 1), 6)

        progress = step_done / max(1, cfg.train.num_steps)
        verdict = evaluate_health_probe(
            stats,
            step_done=step_done,
            warmup_steps=cfg.train.warmup_steps,
            bias_clamp=bias_clamp_val,
            loop_steps=loop_steps_val,
            progress=progress,
            grad_high_frac_50=grad_high_frac,
        )
        status = verdict["status"]
        record = {
            "event": "health",
            "step": step_done,
            "status": status,
            **stats,
            "warnings": verdict["warnings"],
            "redlines": verdict["redlines"],
            "criticals": verdict["criticals"],
        }
        run.log_metrics(record)
        h_orth_v = stats.get("h_orth_ratio")
        h_orth_str = f"{float(h_orth_v):.3f}" if h_orth_v is not None else "n/a"
        depth_str = f"{delta_bpb:+.4f}" if delta_bpb is not None else "n/a"
        extrap_str = f"{extrap_delta_bpb:+.4f}"
        extrap16_str = f"{extrap16_delta_bpb:+.4f}"
        pkm_str = ""
        if "pkm_slot_active_ratio" in stats:
            pkm_str = (
                f" | pkm_act={float(stats['pkm_slot_active_ratio']):.2f} "
                f"mload={float(stats.get('pkm_slot_max_load', 0.0)):.2f}x "
                f"bmax={float(stats.get('pkm_bias_abs_max', 0.0)):.3f} "
                f"g={float(stats.get('pkm_gate_prelude', 0.0)):.2f}/{float(stats.get('pkm_gate_core_mean', 0.0)):.2f} "
                f"qcos={float(stats.get('pkm_adj_query_cos', 0.0)):.3f}"
            )
        run.log_line(
            f"[health] step {step_done} | status={status} | "
            f"core_rd={float(stats.get('core_rel_diff', 0.0)):.3f} h_orth={h_orth_str} | "
            f"gamma={stats.get('infi_gamma_r', [])} | "
            f"moe_act={float(stats.get('moe_core_active_ratio', 0.0)):.2f} "
            f"mload={float(stats.get('moe_core_max_load', 0.0)):.2f}x "
            f"bmax={float(stats.get('moe_bias_abs_max', 0.0)):.3f} "
            f"jacc={float(stats.get('moe_core_loop_jaccard', 0.0)):.2f} | "
            f"mla_pk={float(stats.get('mla_max_logit_peak', 0.0)):.1f} | "
            f"dbpb(1->R/R->2R/R->4R)={depth_str}/{extrap_str}/{extrap16_str}{pkm_str}"
        )
        _empty_cuda_cache()

        if verdict["criticals"]:
            abort_with_checkpoint(step_done, verdict["criticals"], stats)
        if verdict["redlines"]:
            if step_done >= cfg.train.warmup_steps:
                consecutive_redlines += 1
                if consecutive_redlines >= 2:
                    abort_with_checkpoint(
                        step_done,
                        [f"连续 {consecutive_redlines} 次红线越界: " + "; ".join(verdict["redlines"])],
                        stats,
                    )
        else:
            consecutive_redlines = 0
        return record

    final_bpb: float | None = None
    completed = start_step
    stopped = False
    prefetcher = AsyncCudaPrefetcher(train_stream, micro, device=device, num_buffers=4)
    cg_enabled = bool(
        use_cuda_graph
        and device.type == "cuda"
        and cfg.train.compute != "fp8"
        and (total_steps - start_step) > 2
    )
    cg_runner = _CudaGraphMicroStep(
        model,
        device=device,
        target_shape=(micro, cfg.model.sequence_len),
        accum=accum,
        enabled=cg_enabled,
        run=run,
        warmup_steps=2,
        max_graph_loop_steps=8,
    )
    loss_acc = torch.zeros((), dtype=torch.float32, device=device)
    post_step_fn = model.post_step if hasattr(model, "post_step") else None
    use_folded_clip = bool(getattr(optimizer, "supports_grad_scale", False))

    use_async_cuda_readback = (device.type == "cuda")
    gpu_scalars: list[torch.Tensor] = []
    host_scalars: list[torch.Tensor] = []
    start_evts: list[torch.cuda.Event] = []
    end_evts: list[torch.cuda.Event] = []
    if use_async_cuda_readback:
        gpu_scalars = [torch.empty(2, dtype=torch.float32, device=device) for _ in range(2)]
        host_scalars = [torch.empty(2, dtype=torch.float32, pin_memory=True) for _ in range(2)]
        start_evts = [torch.cuda.Event(enable_timing=True) for _ in range(2)]
        end_evts = [torch.cuda.Event(enable_timing=True) for _ in range(2)]

    pending_step: dict[str, Any] | None = None
    defer_wddm_pause = False

    def _should_pause_graph_for_aux() -> bool:
        if device.type != "cuda" or not cg_runner.is_captured:
            return False
        return (torch.cuda.memory_reserved(device) / (1024 ** 3)) > 3.5

    def _run_with_graph_oom_fallback(fn, *args, **kwargs):
        try:
            return fn(*args, **kwargs)
        except torch.OutOfMemoryError:
            if device.type == "cuda" and cg_runner.is_captured:
                run.log_line("[cuda-graph] 辅助阶段 OOM，释放图池并清理缓存后重试")
                cg_runner.pause()
                _empty_cuda_cache()
                return fn(*args, **kwargs)
            raise

    def _finalize_step_record(
        meta: dict[str, Any],
        loss_val: float,
        grad_norm_val: float,
        dt: float,
        *,
        allow_pause_now: bool,
    ) -> tuple[float, float]:
        nonlocal wddm_warn_last_step, defer_wddm_pause
        dt_safe = max(float(dt), 1e-6)
        tok_per_sec = cfg.train.batch_tokens / dt_safe
        step_done = int(meta["completed"])
        lr_now = float(meta["lr_now"])
        step_loop_steps_m = meta["step_loop_steps"]
        eff_layers = int(meta["eff_layers"])
        is_log_m = bool(meta["is_log_step"])
        ds_override = meta.get("data_state")

        step_record: dict[str, Any] = {
            "event": "step",
            "step": step_done,
            "loss": loss_val,
            "lr": lr_now,
            "tok_per_sec": tok_per_sec,
            "epoch": int(meta["epoch"]),
            "dt_s": dt_safe,
            "grad_norm": round(grad_norm_val, 4) if math.isfinite(grad_norm_val) else None,
        }
        if cfg.model.arch == "loop_omni":
            eff_r = step_loop_steps_m if step_loop_steps_m is not None else loop_steps_val
            step_record["loop_steps"] = eff_r

        # Tier-1 WDDM 显存与外部抢占监控（纯分配器查询，按等效层数归一化）
        if device.type == "cuda":
            vram_alloc = torch.cuda.memory_allocated(device) / (1024 ** 3)
            vram_res = torch.cuda.memory_reserved(device) / (1024 ** 3)
            step_record["vram_alloc_gib"] = round(vram_alloc, 3)
            step_record["vram_res_gib"] = round(vram_res, 3)
            if is_wddm_8gb:
                wddm = _assess_wddm_step(
                    dt_s=dt_safe,
                    tok_per_sec=tok_per_sec,
                    eff_layers=eff_layers,
                    vram_res_gib=vram_res,
                    norm_tps_window=norm_tps_window,
                    dt_per_layer_window=dt_per_layer_window,
                )
                if wddm["vram_warn"]:
                    step_record["vram_warn"] = True
                if wddm["wddm_paging_risk"]:
                    step_record["wddm_paging_risk"] = True
                    if step_done - wddm_warn_last_step >= max(1, cfg.train.log_every):
                        wddm_warn_last_step = step_done
                        run.log_line(
                            f"[WDDM-PAGING-RISK] step {step_done} | reserved={vram_res:.2f} GiB "
                            f"alloc={vram_alloc:.2f} GiB | L_eff={eff_layers} {tok_per_sec:,.0f} tok/s — 强制清理缓存"
                        )
                    if allow_pause_now:
                        cg_runner.pause()
                        _empty_cuda_cache()
                    else:
                        # 图复放已在流上排队：延迟至本步末尾同步后再释放图池，避免释放正在执行的图内存
                        defer_wddm_pause = True
                if wddm["ext_gpu_contention"]:
                    step_record["ext_gpu_contention"] = True
                    run.log_line(
                        f"[WDDM-EXT-CONTENTION] step {step_done} | dt={dt_safe:.1f}s "
                        f"(med≈{wddm['med_dt']:.2f}s, L_eff={eff_layers}) | "
                        f"reserved={vram_res:.2f} GiB alloc={vram_alloc:.2f} GiB — 外部进程抢占 GPU/显存"
                    )
                else:
                    norm_tps_window.append(wddm["norm_tps"])
                    dt_per_layer_window.append(wddm["dt_per_layer"])

        if math.isfinite(loss_val):
            loss_window.append(loss_val)
        if math.isfinite(grad_norm_val):
            grad_high_window.append(1 if grad_norm_val > 15.0 else 0)

        if is_log_m and has_step_stats:
            s1 = _collect_tier1_mla(step_done)
            if s1 is not None:
                step_record["mla_max_logit_peak"] = round(float(s1["mla_max_logit_peak"]), 3)
                step_record["muon_clip_triggers"] = int(s1["muon_clip_triggers"])
                if float(s1["mla_max_logit_peak"]) > 200.0:
                    run.log_metrics(step_record)
                    abort_with_checkpoint(
                        step_done,
                        [f"mla_max_logit_peak={float(s1['mla_max_logit_peak']):.2f} > 200"],
                        {"mla_max_logit_peak": float(s1["mla_max_logit_peak"]), "loss": loss_val},
                        data_state_override=ds_override,
                    )

        run.log_metrics(step_record)
        if is_log_m:
            run.log_line(f"step {step_done}/{total_steps} | loss {loss_val:.4f} | "
                         f"lr {lr_now:.2e} | {tok_per_sec:,.0f} tok/s")

        # Tier-1 致命数值熔断（NaN/Inf 立即落盘退出）
        if not math.isfinite(loss_val) or not math.isfinite(grad_norm_val):
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            abort_with_checkpoint(
                step_done,
                [f"数值溢出 loss={loss_val}, grad_norm={grad_norm_val}"],
                {"loss": loss_val, "grad_norm": grad_norm_val},
                data_state_override=ds_override,
            )
        return loss_val, grad_norm_val

    def _flush_pending_step(*, allow_pause_now: bool) -> tuple[float, float] | None:
        nonlocal pending_step
        if pending_step is None:
            return None
        meta = pending_step
        pending_step = None
        pslot = int(meta["slot"])
        end_evts[pslot].synchronize()
        dt_p = max(float(start_evts[pslot].elapsed_time(end_evts[pslot])) / 1000.0, 1e-6)
        loss_p = float(host_scalars[pslot][0].item()) / accum
        gn_p = float(host_scalars[pslot][1].item())
        return _finalize_step_record(
            meta, loss_p, gn_p, dt_p, allow_pause_now=allow_pause_now,
        )

    try:
        for step in range(start_step, total_steps):
            set_lr(optimizer, lr_at(step))
            step_in_run = step - start_step
            slot = step_in_run & 1
            if loop_probs is not None:
                step_loop_steps = loop_train_min + int(torch.multinomial(loop_probs, 1).item())
            elif use_random_loop_steps:
                step_loop_steps = int(torch.randint(loop_train_min, loop_train_max + 1, (1,)).item())
            else:
                step_loop_steps = None

            if use_async_cuda_readback and pending_step is not None:
                # 首次捕获新 R 的图会触发流同步：提前清空上一步挂起读回，避免中段 WDDM 冲突
                will_capture_new = (
                    cg_runner.enabled
                    and not cg_runner.failed
                    and step_in_run >= cg_runner.warmup_steps
                    and (
                        cg_runner.max_graph_loop_steps is None
                        or step_loop_steps is None
                        or step_loop_steps <= cg_runner.max_graph_loop_steps
                    )
                    and step_loop_steps not in cg_runner.graphs
                )
                if will_capture_new:
                    _flush_pending_step(allow_pause_now=True)

            optimizer.zero_grad(set_to_none=cg_runner.zero_grad_set_to_none)
            if use_async_cuda_readback:
                start_evts[slot].record()
            else:
                timer.start()
            loss_acc.zero_()

            for mb_idx in range(accum):
                x, y = prefetcher.next_batch(micro)
                cg_runner.run_micro_step(
                    x, y, loss_acc,
                    step_index=step_in_run, mb_index=mb_idx,
                    loop_steps=step_loop_steps,
                )
                if use_async_cuda_readback and mb_idx == 0 and pending_step is not None:
                    # 下一步首微批已入 GPU 队列，此时同步并读回上一步标量零空闲气泡
                    _flush_pending_step(allow_pause_now=False)

            if use_folded_clip:
                grad_norm_t = _compute_grad_norm(model.parameters())
                clip_coef_t = torch.clamp(
                    float(cfg.train.grad_clip) / (grad_norm_t + 1e-6), max=1.0,
                )
                cg_runner.run_optimizer_and_post_step(
                    optimizer, post_step_fn, grad_scale=clip_coef_t,
                )
            else:
                grad_norm_t = torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.train.grad_clip)
                cg_runner.run_optimizer_and_post_step(optimizer, post_step_fn)

            lr_now = max(g["lr"] for g in optimizer.param_groups)
            completed = step + 1
            if cfg.model.arch == "loop_omni":
                eff_r = step_loop_steps if step_loop_steps is not None else loop_steps_val
                eff_layers = prelude_layers_val + core_layers_val * eff_r + coda_layers_val
            else:
                eff_layers = cfg.model.depth

            is_log_step = (step % cfg.train.log_every == 0 or step == total_steps - 1)
            need_eval = (completed % cfg.eval.eval_every == 0 or step == total_steps - 1)
            is_warmup_probe = (cfg.train.warmup_steps > 0 and completed == cfg.train.warmup_steps)
            need_health = bool(has_diag and (need_eval or is_warmup_probe))
            need_sample = bool(
                cfg.eval.sample_every > 0
                and (completed % cfg.eval.sample_every == 0 or step == total_steps - 1)
            )
            need_save = bool(
                cfg.checkpoint.save_every > 0
                and completed % cfg.checkpoint.save_every == 0
                and completed > last_saved
            )
            stop_now = run.stop_requested()

            if use_async_cuda_readback:
                gn_dev = grad_norm_t.to(device=device, dtype=torch.float32, non_blocking=True)
                torch.stack((loss_acc, gn_dev), out=gpu_scalars[slot])
                host_scalars[slot].copy_(gpu_scalars[slot], non_blocking=True)
                end_evts[slot].record()
                must_sync_now = bool(
                    step_in_run < cg_runner.warmup_steps
                    or is_log_step
                    or need_eval
                    or need_health
                    or need_sample
                    or need_save
                    or stop_now
                    or step == total_steps - 1
                    or defer_wddm_pause
                )
                pending_step = {
                    "slot": slot,
                    "step": step,
                    "completed": completed,
                    "lr_now": lr_now,
                    "epoch": train_stream.epoch,
                    "step_loop_steps": step_loop_steps,
                    "eff_layers": eff_layers,
                    "is_log_step": is_log_step,
                    "data_state": None if must_sync_now else train_stream.state(),
                }
                if not must_sync_now:
                    continue
                flushed = _flush_pending_step(allow_pause_now=True)
                assert flushed is not None
                loss_val, grad_norm_val = flushed
                if defer_wddm_pause:
                    defer_wddm_pause = False
                    cg_runner.pause()
                    _empty_cuda_cache()
            else:
                dt = timer.stop()
                grad_norm_val = float(grad_norm_t)
                loss_val = float(loss_acc) / accum
                meta_cpu = {
                    "step": step,
                    "completed": completed,
                    "lr_now": lr_now,
                    "epoch": train_stream.epoch,
                    "step_loop_steps": step_loop_steps,
                    "eff_layers": eff_layers,
                    "is_log_step": is_log_step,
                    "data_state": None,
                }
                loss_val, grad_norm_val = _finalize_step_record(
                    meta_cpu, loss_val, grad_norm_val, dt, allow_pause_now=True,
                )

            if stop_now:
                stopped = True
                run.log_line("收到停止请求，提前收尾")
                break

            did_eval = False
            if (need_eval or need_health or need_sample) and _should_pause_graph_for_aux():
                # 仅在显存保留量 > 3.5 GiB 时主动释放 CUDAGraph 私有池，避免每次 eval/sample 白白重捕
                cg_runner.pause()

            if need_eval:
                final_bpb = _run_with_graph_oom_fallback(do_eval, completed)
                did_eval = True

            # Tier-2 健康探针：warmup_steps 首次 + eval_every（及末步）执行
            if has_diag and (did_eval or is_warmup_probe):
                _run_with_graph_oom_fallback(do_health_probe, completed, loss_val, grad_norm_val)

            if (cfg.checkpoint.save_every > 0
                    and completed % cfg.checkpoint.save_every == 0
                    and completed > last_saved):
                save_step(completed)
            if need_sample:
                _run_with_graph_oom_fallback(do_sample, completed)
    finally:
        fallback_data_state = None
        if use_async_cuda_readback and pending_step is not None:
            fallback_data_state = pending_step.get("data_state")
            pending_step = None
            try:
                torch.cuda.synchronize(device)
            except Exception:
                pass
        # 先释放 CUDAGraph 私有显存池并安全停止后台预取线程（确保 TokenStream 游标严格对齐最后消费批）
        cg_runner.close()
        prefetcher.close()
        # 收尾检查点：正常完成 / 停止 / 异常均尽力保存（失败不影响退出流程）
        if completed > last_saved:
            try:
                save_step(completed, data_state_override=fallback_data_state)
            except Exception as exc:
                run.log_line(f"[ckpt] 收尾保存失败（不影响退出）：{exc!r}")

    if stopped:
        run.log_line(f"训练停止（已跑 {completed}/{total_steps} 步）")
    else:
        run.log_line(f"训练结束 | 最终 val bpb {final_bpb}")
    return {"final_bpb": final_bpb, "steps": completed, "stopped": stopped}


def _read_intent(path: Path) -> dict | None:
    """读取意图配置原文（供 run 目录留档）；不可读时返回 None。"""
    try:
        obj = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    return obj if isinstance(obj, dict) else None


def _apply_cuda_memory_fraction(device: torch.device, fraction: float | None) -> int | None:
    """在独立 CLI 进程对 CUDA 设备启用显存上限（兼容无 index 的 torch.device('cuda')）。"""
    if device.type != "cuda" or fraction is None or not (0.0 < fraction <= 1.0):
        return None
    dev_idx = device.index if device.index is not None else torch.cuda.current_device()
    torch.cuda.set_per_process_memory_fraction(fraction, device=dev_idx)
    return int(dev_idx)


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description="训练入口")
    parser.add_argument("--config", default=None,
                        help="意图配置 JSON 路径（新训练必填；--resume 时不用）")
    parser.add_argument("--resume", action="store_true",
                        help="从 run 目录的最新检查点续训（意图从 run 目录的 intent.json 读取）")
    parser.add_argument("--runs-dir", default=str(PROJECT_ROOT / "runs"),
                        help="run 根目录（未指定 --run-dir 时使用）")
    parser.add_argument("--run-dir", default=None,
                        help="显式指定 run 目录（控制台启动时预分配）")
    parser.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])
    parser.add_argument("--max-steps", type=int, default=None,
                        help="截断步数（冒烟用；缺省跑完配置全部步数）")
    parser.add_argument("--micro-batch-size", type=int, default=None,
                        help="覆盖配置微批大小并自动重算 grad_accum_steps（需整除 batch_tokens / sequence_len；支持 --resume 一键切换微批）")
    parser.add_argument("--grad-checkpoint", action=argparse.BooleanOptionalAction, default=None,
                        help="覆盖 model.loop_omni.grad_checkpoint（--grad-checkpoint 开启 / --no-grad-checkpoint 关闭；支持 --resume 切换）")
    parser.add_argument("--ckpt-mode", default=None, choices=list(VALID_CKPT_MODES),
                        help="覆盖 Loop-Omni 选择性激活重算模式（all/kda/deep3/kda+deep3/none；支持 --resume 切换）")
    parser.add_argument("--no-cuda-graph", action="store_true", default=False,
                        help="禁用 CUDA 训练微步 CUDAGraph 捕获，回退至 eager 执行（调试/对账用）")
    parser.add_argument(
        "--cuda-mem-fraction",
        type=float,
        default=(0.75 if os.name == "nt" else 0.0),
        help="独立 CLI 进程 CUDA 显存上限比例（Windows WDDM 默认 0.75 防静默换页；<=0 关闭）",
    )
    args = parser.parse_args(argv)
    t_started = time.time()          # 进程启动时刻：用于区分陈旧停止标记与用户新请求

    # ---- 意图来源：新训练用 --config；续训用 run 目录内 intent.json（与 --config 互斥） ----
    if args.resume:
        if args.run_dir is None:
            parser.error("--resume 需要 --run-dir（要续训的 run 目录）")
        if args.config is not None:
            parser.error("--resume 与 --config 互斥：续训的意图从 run 目录的 intent.json 读取")
        run_dir = Path(args.run_dir)
        intent_path = run_dir / "intent.json"
        if not intent_path.is_file():
            parser.error(f"续训需要 {intent_path}（启动意图），但文件不存在")
        cfg = load_config(intent_path)
    else:
        if args.config is None:
            parser.error("缺少 --config（新训练需要意图配置；续训请用 --resume）")
        cfg = load_config(args.config)
        if args.run_dir is not None:
            run_dir = Path(args.run_dir)
            run_dir.mkdir(parents=True, exist_ok=True)
        else:
            run_dir = plan_run_dir(Path(args.runs_dir), cfg.name)
            run_dir.mkdir(parents=True)

    if args.micro_batch_size is not None:
        try:
            cfg = _apply_micro_batch_override(cfg, args.micro_batch_size)
        except ValueError as exc:
            parser.error(str(exc))
    effective_ckpt_mode: str | None = None
    if args.grad_checkpoint is not None or args.ckpt_mode is not None:
        try:
            cfg, effective_ckpt_mode = _resolve_ckpt_mode(cfg, args.grad_checkpoint, args.ckpt_mode)
        except ValueError as exc:
            parser.error(str(exc))

    run = RunLogger(run_dir)

    # 启动意图原文留档（控制台启动时已写入同一份，不覆盖；续训沿用已有 intent.json）
    if not args.resume:
        intent = _read_intent(Path(args.config))
        if intent is not None:
            if args.micro_batch_size is not None or args.grad_checkpoint is not None or args.ckpt_mode is not None:
                intent = json.loads(json.dumps(intent))
            if args.micro_batch_size is not None and isinstance(intent.get("train"), dict):
                intent["train"]["micro_batch_size"] = cfg.train.micro_batch_size
            if (
                (args.grad_checkpoint is not None or args.ckpt_mode is not None)
                and isinstance(intent.get("model"), dict)
                and isinstance(intent["model"].get("loop_omni"), dict)
                and isinstance(cfg.model.loop_omni, dict)
            ):
                intent["model"]["loop_omni"]["grad_checkpoint"] = bool(
                    cfg.model.loop_omni["grad_checkpoint"]
                )
            run.write_intent(intent)
    run.write_job_info()
    run.clear_stale_stop_flag(t_started)
    run.log_line(f"run 目录 {run.run_dir}")

    reason = "done"
    try:
        device = pick_device(args.device)
        dev_idx = _apply_cuda_memory_fraction(device, args.cuda_mem_fraction)
        if dev_idx is not None:
            run.log_line(
                f"[cuda] 独立训练进程显存上限已锁定 device=cuda:{dev_idx} fraction={args.cuda_mem_fraction:.2f}"
            )
        result = run_training(cfg, run, device=device, max_steps=args.max_steps,
                              resume=args.resume, use_cuda_graph=(not args.no_cuda_graph),
                              ckpt_mode=effective_ckpt_mode)
        if result["stopped"]:
            reason = "stopped"
    except HealthAbortError as exc:
        reason = "health_abort"
        run.log_line(f"健康探针熔断退出：{exc}")
        raise SystemExit(2) from exc
    except KeyboardInterrupt:
        reason = "stopped"
        run.log_line("收到键盘中断（Ctrl+C），收尾退出")
    except Exception as exc:
        reason = "error"
        run.log_line(f"训练异常退出：{exc!r}")
        traceback.print_exc()
        raise
    finally:
        run.log_metrics({"event": "exit", "reason": reason})
        run.close()


if __name__ == "__main__":
    main()
