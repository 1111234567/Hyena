# -*- coding: utf-8 -*-
"""Windows WDDM 安全的单 micro-step ``torch.cuda.CUDAGraph`` 捕获与复放管理器。

从 ``src/train.py`` 独立抽离为可复用引擎组件，供 Stage 3 ``engine/trainer.py`` 与外部训评壳
直接调用；同时保留 ``_CudaGraphMicroStep`` 历史别名以兼容既有测试与调用方。
"""
from __future__ import annotations

import gc
import inspect
from typing import Any, Protocol

import torch


class _LogLineSink(Protocol):
    def log_line(self, msg: str) -> None: ...


class CudaGraphMicroStep:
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
        run: _LogLineSink | None = None,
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


_CudaGraphMicroStep = CudaGraphMicroStep

__all__ = [
    "CudaGraphMicroStep",
    "_CudaGraphMicroStep",
]
