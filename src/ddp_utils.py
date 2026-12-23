# -*- coding: utf-8 -*-
"""轻量多卡 DDP 与 Loop-Omni v0.3.0 分布式同步原语 + WSD 学习率调度。

设计约束：
- 单卡（world_size <= 1）零开销直通，不初始化进程组；
- 多卡仅使用单机 PCIe DDP（gradient_as_bucket_view=True, bucket_cap_mb=64,
  find_unused_parameters=False），不开 TP / EP / ZeRO-2/3；
- Sync-R：全卡同步抽取 InfiLoop 循环次数 R（dist.broadcast 或确定性种子），消除木桶效应；
- reduce_mean_tensor：供 model.post_step(reduce_fn=...) 跨卡平均无梯度控制器缓冲
  （lambda_loop、mu_loop_mod[3]、lambda_slot、mu_slot_head[H]、expert_bias 与 DynPKM 计数）；
- WSD（Warmup -> Stable -> Cosine Decay）学习率调度与平台期拐点定位。
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import timedelta
import hashlib
import inspect
import math
import os
from typing import Any

import numpy as np
import torch
import torch.distributed as dist
import torch.nn as nn

from .common import pick_device
from .dataloader import TokenStream
from .optim import lr_multiplier as _legacy_lr_multiplier


@dataclass(frozen=True)
class DistContext:
    """当前训练进程的分布式上下文描述。"""

    distributed: bool
    rank: int
    local_rank: int
    world_size: int
    backend: str | None
    device: torch.device

    @property
    def is_main(self) -> bool:
        return self.rank == 0


def is_distributed() -> bool:
    """是否处于多卡分布式进程组中（world_size > 1）。"""
    return bool(dist.is_available() and dist.is_initialized() and dist.get_world_size() > 1)


def get_rank() -> int:
    """当前全局 rank（非分布式时恒为 0）。"""
    if dist.is_available() and dist.is_initialized():
        return int(dist.get_rank())
    return int(os.environ.get("RANK", "0"))


def get_world_size() -> int:
    """全局进程数（非分布式时恒为 1）。"""
    if dist.is_available() and dist.is_initialized():
        return int(dist.get_world_size())
    return int(os.environ.get("WORLD_SIZE", "1"))


def get_local_rank() -> int:
    """本机卡号（LOCAL_RANK，缺省 0）。"""
    return int(os.environ.get("LOCAL_RANK", "0"))


def is_main_process(rank: int | None = None) -> bool:
    """是否为主进程（rank == 0，负责落盘日志、指标与检查点）。"""
    if rank is not None:
        return int(rank) == 0
    return get_rank() == 0


def _resolve_backend(backend: str | None, prefer_device: str) -> str:
    if backend is not None:
        return str(backend)
    if (
        prefer_device != "cpu"
        and torch.cuda.is_available()
        and hasattr(dist, "is_nccl_available")
        and dist.is_nccl_available()
    ):
        return "nccl"
    return "gloo"


def _resolve_dist_device(prefer_device: str, local_rank: int, distributed: bool) -> torch.device:
    if not distributed:
        return pick_device(prefer_device)
    if prefer_device == "cpu" or (prefer_device == "auto" and not torch.cuda.is_available()):
        return torch.device("cpu")
    if not torch.cuda.is_available():
        raise RuntimeError("请求 CUDA 分布式训练，但当前环境 torch.cuda.is_available() 为 False")
    n_devs = torch.cuda.device_count()
    if local_rank < 0 or local_rank >= n_devs:
        raise RuntimeError(
            f"LOCAL_RANK={local_rank} 超出可见 CUDA 设备数量 {n_devs}（请检查 CUDA_VISIBLE_DEVICES 或 nproc_per_node）"
        )
    torch.cuda.set_device(local_rank)
    return torch.device("cuda", local_rank)


def _resolve_dist_timeout(timeout_minutes: int) -> timedelta:
    raw = os.environ.get("TORCH_NCCL_TIMEOUT_SEC", "").strip()
    if raw:
        try:
            sec = int(raw)
        except ValueError:
            sec = 0
        if sec > 0:
            return timedelta(seconds=sec)
    return timedelta(minutes=int(timeout_minutes))


def init_distributed(
    backend: str | None = None,
    *,
    prefer_device: str = "auto",
    timeout_minutes: int = 30,
) -> DistContext:
    """初始化分布式环境：单卡零开销直通；WORLD_SIZE > 1（torchrun）才建组并绑卡。"""
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    rank = int(os.environ.get("RANK", "0"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))

    if dist.is_available() and dist.is_initialized():
        ws = int(dist.get_world_size())
        rk = int(dist.get_rank())
        dev = _resolve_dist_device(prefer_device, local_rank, distributed=(ws > 1))
        return DistContext(
            distributed=(ws > 1),
            rank=rk,
            local_rank=local_rank,
            world_size=ws,
            backend=dist.get_backend(),
            device=dev,
        )

    if world_size <= 1:
        dev = _resolve_dist_device(prefer_device, 0, distributed=False)
        return DistContext(
            distributed=False,
            rank=0,
            local_rank=0,
            world_size=1,
            backend=None,
            device=dev,
        )

    chosen_backend = _resolve_backend(backend, prefer_device)
    dev = _resolve_dist_device(prefer_device, local_rank, distributed=True)

    init_kwargs: dict[str, Any] = {
        "backend": chosen_backend,
        "timeout": _resolve_dist_timeout(timeout_minutes),
    }
    if chosen_backend == "nccl" and dev.type == "cuda":
        try:
            if "device_id" in inspect.signature(dist.init_process_group).parameters:
                init_kwargs["device_id"] = dev
        except (TypeError, ValueError):
            pass

    dist.init_process_group(**init_kwargs)
    return DistContext(
        distributed=True,
        rank=int(dist.get_rank()),
        local_rank=local_rank,
        world_size=int(dist.get_world_size()),
        backend=dist.get_backend(),
        device=dev,
    )


def barrier() -> None:
    """进程组同步栅栏（单卡直接返回）。"""
    if not is_distributed():
        return
    if dist.get_backend() == "nccl" and torch.cuda.is_available():
        try:
            dist.barrier(device_ids=[torch.cuda.current_device()])
            return
        except TypeError:
            pass
    dist.barrier()


def cleanup_distributed() -> None:
    """安全销毁分布式进程组（幂等）。"""
    if dist.is_available() and dist.is_initialized():
        dist.destroy_process_group()


def unwrap_model(model: nn.Module) -> nn.Module:
    """剥离 DistributedDataParallel 包装，返回原始模型实例。"""
    cur: nn.Module = model
    while hasattr(cur, "module") and isinstance(getattr(cur, "module"), nn.Module):
        cur = getattr(cur, "module")
    return cur


def wrap_ddp_model(
    model: nn.Module,
    dist_ctx: DistContext,
    *,
    bucket_cap_mb: float = 64.0,
    gradient_as_bucket_view: bool = True,
    find_unused_parameters: bool = False,
) -> nn.Module:
    """单机 PCIe DDP 包装（单卡直接原样返回；严禁开启 TP/EP/ZeRO）。"""
    if not dist_ctx.distributed or dist_ctx.world_size <= 1:
        return model
    kwargs: dict[str, Any] = {
        "bucket_cap_mb": float(bucket_cap_mb),
        "gradient_as_bucket_view": bool(gradient_as_bucket_view),
        "find_unused_parameters": bool(find_unused_parameters),
    }
    if dist_ctx.device.type == "cuda":
        dev_idx = (
            dist_ctx.device.index
            if dist_ctx.device.index is not None
            else torch.cuda.current_device()
        )
        kwargs["device_ids"] = [dev_idx]
        kwargs["output_device"] = dev_idx
    return torch.nn.parallel.DistributedDataParallel(model, **kwargs)


def _comm_device(preferred: torch.device | None = None) -> torch.device:
    if dist.is_available() and dist.is_initialized() and dist.get_backend() == "nccl":
        if preferred is not None and preferred.type == "cuda":
            return preferred
        if torch.cuda.is_available():
            return torch.device("cuda", torch.cuda.current_device())
    return torch.device("cpu")


@torch.no_grad()
def reduce_mean_tensor(tensor: torch.Tensor) -> torch.Tensor:
    """全卡原地平均张量（供 model.post_step(reduce_fn=...) 同步控制器偏置与计数）。

    兼容：
    - 单卡 / 未初始化进程组：零开销原样返回；
    - NCCL（优先 ReduceOp.AVG）与 Gloo（SUM + 除以 world_size）；
    - 整型计数张量（先转 fp32 求平均再回填）与非连续 / CPU 张量。
    """
    if not is_distributed() or tensor.numel() == 0:
        return tensor
    ws = dist.get_world_size()
    backend = dist.get_backend()
    need_cuda = (backend == "nccl" and not tensor.is_cuda and torch.cuda.is_available())
    is_fp = tensor.is_floating_point()

    if is_fp and tensor.is_contiguous() and not need_cuda:
        if backend == "nccl" and hasattr(dist.ReduceOp, "AVG"):
            dist.all_reduce(tensor, op=dist.ReduceOp.AVG)
        else:
            dist.all_reduce(tensor, op=dist.ReduceOp.SUM)
            tensor.div_(float(ws))
        return tensor

    work_dev = _comm_device(tensor.device)
    work = tensor.detach().to(device=work_dev, dtype=(tensor.dtype if is_fp else torch.float32), copy=True).contiguous()
    if is_fp and backend == "nccl" and hasattr(dist.ReduceOp, "AVG"):
        dist.all_reduce(work, op=dist.ReduceOp.AVG)
    else:
        dist.all_reduce(work, op=dist.ReduceOp.SUM)
        work.div_(float(ws))
    if not is_fp:
        work = work.round().to(dtype=tensor.dtype)
    else:
        work = work.to(dtype=tensor.dtype)
    tensor.copy_(work.to(device=tensor.device))
    return tensor


@torch.no_grad()
def reduce_sum_tensor(tensor: torch.Tensor) -> torch.Tensor:
    """全卡原地求和张量（用于全局 loss/bytes/overflow 等计数聚合）。"""
    if not is_distributed() or tensor.numel() == 0:
        return tensor
    backend = dist.get_backend()
    need_cuda = (backend == "nccl" and not tensor.is_cuda and torch.cuda.is_available())
    if tensor.is_contiguous() and not need_cuda:
        dist.all_reduce(tensor, op=dist.ReduceOp.SUM)
        return tensor
    work_dev = _comm_device(tensor.device)
    work = tensor.detach().to(device=work_dev, copy=True).contiguous()
    dist.all_reduce(work, op=dist.ReduceOp.SUM)
    tensor.copy_(work.to(device=tensor.device))
    return tensor


def broadcast_int(value: int, *, src: int = 0, device: torch.device | None = None) -> int:
    """全卡同步一个整数标量（NCCL 自动走 CUDA 张量，Gloo 走 CPU 张量）。"""
    if not is_distributed():
        return int(value)
    cdev = _comm_device(device)
    buf = torch.tensor([int(value)], dtype=torch.int64, device=cdev)
    dist.broadcast(buf, src=int(src))
    return int(buf.item())


def broadcast_object(obj: Any, *, src: int = 0) -> Any:
    """全卡广播任意可序列化 Python 对象（如 run_dir 路径或 stop_now 标志）。"""
    if not is_distributed():
        return obj
    box = [obj if get_rank() == int(src) else None]
    dist.broadcast_object_list(box, src=int(src))
    return box[0]


def build_geometric_loop_probs(
    r_min: int,
    r_max: int,
    decay: float,
    peak: int = 0,
) -> torch.Tensor:
    """构造 InfiLoop 循环次数几何采样概率（peak>0 对称衰减；peak=0 单调递减）。"""
    if peak > 0:
        exps = (torch.arange(r_min, r_max + 1, dtype=torch.float64) - peak).abs()
    else:
        exps = torch.arange(0, r_max - r_min + 1, dtype=torch.float64)
    weights = float(decay) ** exps
    return weights / weights.sum()


def sync_loop_steps(
    *,
    r_min: int,
    r_max: int,
    probs: torch.Tensor | None = None,
    fixed_r: int | None = None,
    device: torch.device | None = None,
    src: int = 0,
    deterministic_seed: int | None = None,
    step: int | None = None,
    micro_step: int = 0,
) -> int | None:
    """Sync-R：全卡同步抽取 InfiLoop 循环次数 R，彻底消除 8 卡木桶效应。

    - 若 fixed_r 非空且未启用随机范围（r_max <= r_min），返回 fixed_r；
    - 若传入 deterministic_seed 与 step，使用跨卡一致的 CPU 确定性生成器零通信抽取；
    - 否则由 src (rank 0) 按 probs（或均匀分布）抽取并经 dist.broadcast 全卡对齐。
    """
    if r_min <= 0 or r_max <= r_min:
        return int(fixed_r) if fixed_r is not None else None

    if deterministic_seed is not None and step is not None:
        key = f"{int(deterministic_seed)}:{int(step)}:{int(micro_step)}".encode("utf-8")
        seed_64 = int.from_bytes(hashlib.blake2b(key, digest_size=8).digest(), "little") & 0x7FFFFFFFFFFFFFFF
        gen = torch.Generator(device="cpu")
        gen.manual_seed(seed_64)
        if probs is not None:
            return int(r_min) + int(torch.multinomial(probs.cpu(), 1, generator=gen).item())
        return int(torch.randint(int(r_min), int(r_max) + 1, (1,), generator=gen).item())

    if is_distributed():
        if get_rank() == int(src):
            if probs is not None:
                r = int(r_min) + int(torch.multinomial(probs, 1).item())
            else:
                r = int(torch.randint(int(r_min), int(r_max) + 1, (1,)).item())
        else:
            r = 0
        return broadcast_int(r, src=src, device=device)

    if probs is not None:
        return int(r_min) + int(torch.multinomial(probs, 1).item())
    return int(torch.randint(int(r_min), int(r_max) + 1, (1,)).item())


# ---------------------------------------------------------------------------
# WSD / Cosine 学习率调度
# ---------------------------------------------------------------------------

def _resolve_wsd_decay_steps(cfg) -> int:
    """解析 WSD 退火段总步数（优先显式 wsd_decay_steps/decay_steps/wsd_decay_ratio，回退 warmdown_ratio）。"""
    num_steps = int(cfg.num_steps)
    for attr in ("wsd_decay_steps", "decay_steps"):
        val = getattr(cfg, attr, None)
        if val is not None:
            return max(0, int(val))
    decay_ratio = getattr(cfg, "wsd_decay_ratio", None)
    if decay_ratio is not None:
        return max(0, int(round(num_steps * float(decay_ratio))))
    stable_ratio = getattr(cfg, "wsd_stable_ratio", None)
    if stable_ratio is not None:
        warmup = max(0, int(cfg.warmup_steps))
        stable_steps = int(round(num_steps * float(stable_ratio)))
        return max(0, num_steps - warmup - stable_steps)
    return max(0, int(round(num_steps * float(getattr(cfg, "warmdown_ratio", 0.0)))))


def wsd_decay_start_step(cfg) -> int:
    """返回 WSD 恒定平台结束 / 余弦退火开始的步号（0 起；即平台期末步数 completed）。"""
    num_steps = int(cfg.num_steps)
    warmup_steps = max(0, int(cfg.warmup_steps))
    decay_steps = _resolve_wsd_decay_steps(cfg)
    if decay_steps <= 0:
        return num_steps
    return max(warmup_steps, min(num_steps, num_steps - decay_steps))


def lr_phase(step: int, cfg) -> str:
    """返回第 step 步的学习率阶段标签：warmup / stable / decay。"""
    if step < int(cfg.warmup_steps):
        return "warmup"
    sched = str(getattr(cfg, "lr_schedule", "linear")).lower()
    if sched == "wsd":
        return "stable" if step < wsd_decay_start_step(cfg) else "decay"
    if sched == "cosine":
        return "decay"
    warmdown_steps = int(round(int(cfg.num_steps) * float(cfg.warmdown_ratio)))
    warmdown_start = int(cfg.num_steps) - warmdown_steps
    return "stable" if step < warmdown_start else "decay"


def wsd_lr_multiplier(step: int, cfg, start_frac: float = 0.0) -> float:
    """WSD（Warmup -> 恒定平台 Stable -> 余弦退火 Cosine Decay）学习率倍率。"""
    warmup_steps = int(cfg.warmup_steps)
    if step < warmup_steps:
        t = (step + 1) / max(warmup_steps, 1)
        return float(start_frac) + (1.0 - float(start_frac)) * t

    num_steps = int(cfg.num_steps)
    decay_start = wsd_decay_start_step(cfg)
    if step < decay_start or decay_start >= num_steps:
        return 1.0

    final_frac = float(cfg.final_lr_frac)
    if step >= num_steps - 1:
        return final_frac
    t = (step - decay_start) / max(num_steps - 1 - decay_start, 1)
    cosine_decay = 0.5 * (1.0 + math.cos(math.pi * t))
    return final_frac + (1.0 - final_frac) * cosine_decay


def cosine_lr_multiplier(step: int, cfg, start_frac: float = 0.0) -> float:
    """标准 Warmup + 余弦退火学习率倍率。"""
    warmup_steps = int(cfg.warmup_steps)
    if step < warmup_steps:
        t = (step + 1) / max(warmup_steps, 1)
        return float(start_frac) + (1.0 - float(start_frac)) * t
    num_steps = int(cfg.num_steps)
    final_frac = float(cfg.final_lr_frac)
    if step >= num_steps - 1:
        return final_frac
    t = (step - warmup_steps) / max(num_steps - 1 - warmup_steps, 1)
    cosine_decay = 0.5 * (1.0 + math.cos(math.pi * t))
    return final_frac + (1.0 - final_frac) * cosine_decay


def compute_lr_multiplier(step: int, cfg, start_frac: float = 0.0) -> float:
    """统一学习率调度入口：兼容 v0.2.1 梯形线性（缺省）及 v0.3.0 WSD / Cosine。"""
    sched = str(getattr(cfg, "lr_schedule", "linear")).lower()
    if sched == "wsd":
        return wsd_lr_multiplier(step, cfg, start_frac=start_frac)
    if sched == "cosine":
        return cosine_lr_multiplier(step, cfg, start_frac=start_frac)
    return _legacy_lr_multiplier(step, cfg, start_frac=start_frac)


# ---------------------------------------------------------------------------
# DDP 分片 TokenStream（兼容纯文 Phase 1a/1b/2 多卡零重叠读取）
# ---------------------------------------------------------------------------

class StridedTokenStream:
    """极小语料无法按连续区间切分时的 DDP 步进包装（保持单卡状态格式兼容）。"""

    def __init__(self, stream: TokenStream, *, rank: int, world_size: int) -> None:
        self._stream = stream
        self.rank = int(rank)
        self.world_size = int(world_size)
        self.row_len = stream.row_len
        self.device = stream.device
        self._batches_served = 0

    @property
    def pos(self) -> int:
        return self._stream.pos

    @property
    def epoch(self) -> int:
        return self._stream.epoch

    def next_batch(self, n_rows: int) -> tuple[torch.Tensor, torch.Tensor]:
        if self._batches_served == 0 and self.rank > 0:
            for _ in range(self.rank):
                self._stream.next_batch(n_rows)
        batch = self._stream.next_batch(n_rows)
        for _ in range(self.world_size - 1):
            self._stream.next_batch(n_rows)
        self._batches_served += 1
        return batch

    def state(self) -> dict:
        s = self._stream.state()
        s["batches_served"] = int(self._batches_served)
        s["rank"] = int(self.rank)
        s["world_size"] = int(self.world_size)
        return s

    def state_dict(self) -> dict:
        return self.state()

    def load_state(self, s: dict) -> None:
        self._stream.load_state(s)
        self._batches_served = int(s.get("batches_served", 1))

    def load_state_dict(self, s: dict) -> None:
        self.load_state(s)

    def seek(self, pos: int) -> None:
        self._stream.seek(pos)

    def reset(self) -> None:
        self._stream.reset()
        self._batches_served = 0


def _linear_to_file_pos(prefix: np.ndarray, linear_pos: int) -> tuple[int, int]:
    if linear_pos <= 0:
        return 0, 0
    if linear_pos >= int(prefix[-1]):
        fi = len(prefix) - 2
        return fi, int(prefix[-1] - prefix[-2])
    fi = int(np.searchsorted(prefix, linear_pos, side="right")) - 1
    off = int(linear_pos - int(prefix[fi]))
    return fi, off


def build_sharded_token_stream(
    files,
    sequence_len: int,
    device: torch.device,
    *,
    start=None,
    stop=None,
    rank: int = 0,
    world_size: int = 1,
):
    """构造按 rank/world_size 分片的 TokenStream；单卡直接返回原生 TokenStream。"""
    base = TokenStream(files, sequence_len, device, start=start, stop=stop)
    if world_size <= 1:
        return base
    span = base._stop - base._start
    per_rank = span // world_size
    if per_rank >= base.row_len:
        r_start_lin = base._start + rank * per_rank
        r_stop_lin = base._stop if rank == world_size - 1 else (base._start + (rank + 1) * per_rank)
        r_start = _linear_to_file_pos(base._prefix, r_start_lin)
        r_stop = _linear_to_file_pos(base._prefix, r_stop_lin)
        return TokenStream(files, sequence_len, device, start=r_start, stop=r_stop)
    return StridedTokenStream(base, rank=rank, world_size=world_size)


def gather_data_states(local_state: dict | None, dist_ctx: DistContext) -> dict:
    """将各卡数据游标收集至统一检查点字典（单卡保持原生格式不变）。"""
    if local_state is None:
        local_state = {}
    if not dist_ctx.distributed or dist_ctx.world_size <= 1:
        return dict(local_state)
    gathered: list[Any] = [None] * dist_ctx.world_size
    dist.all_gather_object(gathered, dict(local_state))
    return {
        "kind": "ddp-sharded-state",
        "world_size": int(dist_ctx.world_size),
        "ranks": gathered,
    }


def extract_rank_data_state(saved_state: dict | None, rank: int, world_size: int) -> dict | None:
    """从检查点中提取当前 rank 对应的数据游标状态（拓扑变更时返回 None 交由重分片路径处理）。"""
    if not isinstance(saved_state, dict):
        return None
    if saved_state.get("kind") == "ddp-sharded-state":
        ranks = saved_state.get("ranks")
        if isinstance(ranks, list) and int(saved_state.get("world_size", 0)) == world_size:
            if 0 <= rank < len(ranks) and isinstance(ranks[rank], dict):
                return ranks[rank]
        return None
    old_ws = int(saved_state.get("world_size", 1))
    old_rk = int(saved_state.get("rank", 0))
    if old_ws == world_size and old_rk == rank:
        return saved_state
    return None


def extract_all_rank_data_states(saved_state: dict | None) -> list[dict]:
    """提取检查点中保存的全部 rank 数据游标字典列表（兼容单卡与 DDP 分片断点）。"""
    if not isinstance(saved_state, dict) or not saved_state:
        return []
    if saved_state.get("kind") == "ddp-sharded-state":
        ranks = saved_state.get("ranks")
        if isinstance(ranks, list):
            return [r for r in ranks if isinstance(r, dict)]
        return []
    return [saved_state]


def align_batch_tokens_for_world_size(
    batch_tokens: int,
    micro_batch_size: int,
    sequence_len: int,
    world_size: int,
) -> tuple[int, bool]:
    """将 batch_tokens 对齐到 world_size * micro_batch_size * sequence_len 的最近正整数倍。"""
    unit = int(world_size) * int(micro_batch_size) * int(sequence_len)
    if unit <= 0:
        raise ValueError(
            f"无效批对齐单元: world_size={world_size}, micro_batch_size={micro_batch_size}, sequence_len={sequence_len}"
        )
    target = int(batch_tokens)
    if target <= 0:
        raise ValueError(f"batch_tokens 必须为正整数，收到 {batch_tokens}")
    if target % unit == 0:
        return target, False
    local_accum = max(1, int(round(target / unit)))
    return local_accum * unit, True
