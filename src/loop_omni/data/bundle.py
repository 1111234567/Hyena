# -*- coding: utf-8 -*-
"""统一数据流装配工厂：`DataBundle` 与 `build_data_bundle(...)`。

将 `text/encoded`、`raw`、`mm_v3`（多模态三池二进制分片）、`long_books`（Tier-1 整本长书流
与 `LongShortTokenScheduler`）、`val_loader`、`token_bytes` 及多卡 `rank / world_size`
分片逻辑统一收口至单一工厂入口，供 `engine/trainer.py`、`probes/`、`engine/ablation.py`
与离线评估脚本零样板复用。
"""
from __future__ import annotations

from dataclasses import dataclass, field
import json
from pathlib import Path
from typing import Any, Callable

import torch

from .long_books import (
    LongBookLaneStream,
    LongShortTokenScheduler,
    load_unseen_val_books,
)
from .mm_stream import MMBatchPrefetcher, MMShardedDataset
from .text_stream import (
    AsyncCudaPrefetcher,
    StridedTokenStream,
    TokenStream,
    build_sharded_token_stream,
    take_eval_batches,
)

DEFAULT_EVAL_BATCH_ROWS = 8
_REPO_ROOT = Path(__file__).resolve().parents[3]


# ---------------------------------------------------------------------------
# 通用数据辅助：门禁校验 / 清单元数据 / 设备搬运 / 断点状态抽取
# ---------------------------------------------------------------------------

def _resolve_log_fn(
    run: Any = None,
    log_fn: Callable[[str], None] | None = None,
) -> Callable[[str], None]:
    if log_fn is not None:
        return log_fn
    if run is not None and hasattr(run, "log_line") and callable(run.log_line):
        return run.log_line
    return lambda _msg: None


def check_mix_manifest_gate(
    derived_dir: Path | str | None,
    *,
    run: Any = None,
    log_fn: Callable[[str], None] | None = None,
) -> None:
    """若语料目录下存在 ``mix_manifest.json``，强制校验 ``gate_passed is True`` 才允许使用。"""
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
    _resolve_log_fn(run, log_fn)(
        f"[data] mix_manifest.json 门禁校验通过 (gate_passed=True): {manifest_path.name}"
    )


def read_mm_manifest_meta(
    corpus_path: Path | str,
    *,
    run: Any = None,
    log_fn: Callable[[str], None] | None = None,
) -> dict[str, Any]:
    """读取多模态分片目录下的 ``mix_manifest.json`` token 统计元数据。"""
    cpath = Path(corpus_path)
    meta_info: dict[str, Any] = {
        "kind": "mm_v3",
        "derived_dir": cpath,
        "train_tokens": 0,
        "val_tokens": 0,
    }
    manifest_path = cpath / "mix_manifest.json"
    if manifest_path.is_file():
        try:
            m = json.loads(manifest_path.read_text(encoding="utf-8"))
            total_tok = int(m.get("total_tokens", 0))
            val_tok = int(
                m.get(
                    "val_tokens",
                    (m.get("audit") or {}).get("val_split", {}).get("total_tokens", 0),
                )
            )
            train_tok = int(m.get("train_tokens", max(0, total_tok - val_tok)))
            meta_info["train_tokens"] = train_tok
            meta_info["val_tokens"] = val_tok
            meta_info["total_tokens"] = total_tok
        except Exception as exc:
            _resolve_log_fn(run, log_fn)(
                f"[mm_v3][warn] 读取/解析 {manifest_path} 元数据失败 "
                f"({type(exc).__name__}: {exc})，token 统计回退为 0"
            )
    return meta_info


def move_batch_to_device(
    batch: Any,
    device: torch.device | str,
    *,
    non_blocking: bool = True,
) -> Any:
    """递归将 tensor / dict / tuple / list 批次搬运至目标设备。"""
    dev = torch.device(device)
    if torch.is_tensor(batch):
        return batch.to(dev, non_blocking=non_blocking) if batch.device != dev else batch
    if isinstance(batch, dict):
        return {k: move_batch_to_device(v, dev, non_blocking=non_blocking) for k, v in batch.items()}
    if isinstance(batch, tuple):
        return tuple(move_batch_to_device(v, dev, non_blocking=non_blocking) for v in batch)
    if isinstance(batch, list):
        return [move_batch_to_device(v, dev, non_blocking=non_blocking) for v in batch]
    return batch


def _extract_rank_data_state(
    saved_state: dict[str, Any] | None,
    rank: int,
    world_size: int,
) -> dict[str, Any] | None:
    """从检查点字典中提取本 rank 对应的数据游标状态（拓扑变化时返回 None）。"""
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


def _extract_all_rank_data_states(saved_state: dict[str, Any] | None) -> list[dict[str, Any]]:
    """提取检查点中保存的全部 rank 数据游标字典列表（兼容单卡与 DDP 分片）。"""
    if not isinstance(saved_state, dict) or not saved_state:
        return []
    if saved_state.get("kind") == "ddp-sharded-state":
        ranks = saved_state.get("ranks")
        if isinstance(ranks, list):
            return [r for r in ranks if isinstance(r, dict)]
        return []
    return [saved_state]


def _set_multi_lane_on_stream(stream: Any, enabled: bool) -> None:
    if hasattr(stream, "set_multi_lane") and callable(stream.set_multi_lane):
        stream.set_multi_lane(bool(enabled))
    elif hasattr(stream, "_stream") and hasattr(stream._stream, "set_multi_lane"):
        stream._stream.set_multi_lane(bool(enabled))


def _close_quietly(obj: Any, seen: set[int]) -> None:
    if obj is None:
        return
    oid = id(obj)
    if oid in seen:
        return
    seen.add(oid)
    close_fn = getattr(obj, "close", None)
    if callable(close_fn):
        close_fn()


# ---------------------------------------------------------------------------
# 统一数据包 DataBundle
# ---------------------------------------------------------------------------

@dataclass
class DataBundle:
    """统一封装训练/验证/长书数据流、分词器与设备元信息的资源包。

    支持 ``with build_data_bundle(...) as bundle:`` 上下文管理，退出时幂等释放全部后台
    预取线程与只读 mmap 句柄。
    """

    kind: str                                              # "mm_v3" | "encoded" | "raw"
    tokenizer: Any
    token_bytes: torch.Tensor                              # [vocab_size] float32 on device
    train_stream: Any = None                               # TokenStream / StridedTokenStream / MMBatchPrefetcher / MMShardedDataset
    train_loader: Any = None                               # AsyncCudaPrefetcher / MMBatchPrefetcher / train_stream
    val_loader: Any = None                                 # TokenStream / MMShardedDataset
    long_book_stream: LongBookLaneStream | None = None
    long_scheduler: LongShortTokenScheduler | None = None
    data_meta: dict[str, Any] = field(default_factory=dict)
    device: torch.device = field(default_factory=lambda: torch.device("cpu"))
    rank: int = 0
    world_size: int = 1
    sequence_len: int = 0
    micro_batch_size: int = 1
    multi_lane_batch: bool = False
    long_books_dir: Path | None = None
    long_seq_len: int = 0
    long_book_ratio: float = 0.0
    long_ckpt_mode: str = ""
    text_prefetch_buffers: int = 4
    _closed: bool = field(default=False, init=False, repr=False)

    @property
    def is_multimodal(self) -> bool:
        return self.kind == "mm_v3"

    @property
    def is_mm_v3(self) -> bool:
        return self.kind == "mm_v3"

    @property
    def has_long_books(self) -> bool:
        return self.long_book_stream is not None

    @property
    def val_stream(self) -> Any:
        """兼容 ``train.py`` 命名习惯的 ``val_loader`` 别名。"""
        return self.val_loader

    @property
    def prefetcher(self) -> Any:
        """兼容 ``train.py`` 命名习惯的 ``train_loader`` 别名。"""
        return self.train_loader

    @property
    def train_tokens(self) -> int:
        return int(self.data_meta.get("train_tokens", 0))

    @property
    def val_tokens(self) -> int:
        return int(self.data_meta.get("val_tokens", 0))

    def ensure_prefetcher(self, *, num_buffers: int | None = None) -> Any:
        """若当前为文本训练流且尚未包裹 ``AsyncCudaPrefetcher``，按需启动异步预取器。"""
        if self._closed:
            raise RuntimeError("DataBundle 已关闭，无法启动预取器")
        if self.train_loader is None and self.train_stream is None:
            raise RuntimeError("DataBundle 未装配训练流（include_train=False）")
        if self.is_mm_v3:
            if self.train_loader is None:
                self.train_loader = self.train_stream
            return self.train_loader
        if isinstance(self.train_loader, AsyncCudaPrefetcher):
            return self.train_loader
        base = self.train_stream if self.train_stream is not None else self.train_loader
        nb = int(num_buffers) if num_buffers is not None else int(self.text_prefetch_buffers)
        self.train_loader = AsyncCudaPrefetcher(
            base,
            self.micro_batch_size,
            device=self.device,
            num_buffers=nb,
        )
        return self.train_loader

    def next_train_batch(self, batch_size: int | None = None) -> Any:
        """从主训练加载器读取下一微批。"""
        loader = self.train_loader if self.train_loader is not None else self.train_stream
        if loader is None:
            raise RuntimeError("DataBundle 未装配训练流（include_train=False）")
        if batch_size is not None:
            return loader.next_batch(int(batch_size))
        if isinstance(loader, (AsyncCudaPrefetcher, MMBatchPrefetcher)):
            return loader.next_batch()
        return loader.next_batch(self.micro_batch_size)

    def next_long_batch(
        self, batch_size: int = 1
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """从整本长书流读取下一微批 ``(x, y, doc_id, lane_continued)``。"""
        if self.long_book_stream is None:
            raise RuntimeError("DataBundle 未挂载 long_book_stream")
        return self.long_book_stream.next_batch(int(batch_size))

    def take_val_batches(
        self,
        n_batches: int,
        rows_per_batch: int = DEFAULT_EVAL_BATCH_ROWS,
        *,
        take_eval_batches_fn: Callable[..., list[Any]] | None = None,
    ) -> list[Any]:
        """从验证流起点顺序抽取固定数量评估批次（兼容 ``mm_v3`` 与文本 ``TokenStream``）。"""
        if self.val_loader is None:
            raise RuntimeError("DataBundle 未装配验证流（include_val=False）")
        n_b = int(n_batches)
        rows = int(rows_per_batch)
        if self.is_mm_v3:
            if hasattr(self.val_loader, "reset"):
                self.val_loader.reset()
            out: list[Any] = []
            for _ in range(n_b):
                b_raw = (
                    self.val_loader.next_batch(rows)
                    if hasattr(self.val_loader, "next_batch")
                    else next(self.val_loader)
                )
                out.append(move_batch_to_device(b_raw, self.device))
            return out
        fn = take_eval_batches_fn if take_eval_batches_fn is not None else take_eval_batches
        return fn(self.val_loader, n_b, rows)

    def load_val_books(
        self,
        *,
        min_len: int,
        n_books: int,
        seed: int = 20260410,
    ) -> list[tuple[torch.Tensor, torch.Tensor]]:
        """从 ``long_books_dir`` 抽样未见 ``split='val'`` 整本长书切片。"""
        if self.long_books_dir is None:
            return []
        return load_unseen_val_books(
            self.long_books_dir,
            min_len=min_len,
            n_books=n_books,
            seed=seed,
        )

    def local_state_dict(self) -> dict[str, Any]:
        """采集本 rank 全部数据流游标与长短书调度器状态（与 ``train.py`` 断点格式一致）。"""
        base_st: dict[str, Any] = {}
        for src in (self.train_loader, self.train_stream):
            if src is None:
                continue
            if hasattr(src, "state") and callable(src.state):
                st = src.state()
                if isinstance(st, dict):
                    base_st = dict(st)
                    break
            elif hasattr(src, "state_dict") and callable(src.state_dict):
                st = src.state_dict()
                if isinstance(st, dict):
                    base_st = dict(st)
                    break
        if self.world_size > 1 and base_st:
            base_st.setdefault("rank", int(self.rank))
            base_st.setdefault("world_size", int(self.world_size))
        if self.long_book_stream is not None:
            base_st = dict(base_st)
            base_st["long_book_state"] = self.long_book_stream.state_dict()
            if self.long_scheduler is not None:
                base_st["long_scheduler_state"] = self.long_scheduler.state_dict()
        return base_st

    def state_dict(self) -> dict[str, Any]:
        return self.local_state_dict()

    def state(self) -> dict[str, Any]:
        return self.local_state_dict()

    def restore_state(
        self,
        saved_state: dict[str, Any] | None,
        *,
        start_step: int = 0,
        saved_rows_per_batch: int | None = None,
        run: Any = None,
        log_fn: Callable[[str], None] | None = None,
    ) -> dict[str, Any]:
        """从单卡或 DDP 检查点 ``data_state`` 精确恢复（含跨卡数拓扑重分片与长书恢复）。"""
        log = _resolve_log_fn(run, log_fn)
        info: dict[str, Any] = {"mode": "none"}
        old_state = _extract_rank_data_state(saved_state, self.rank, self.world_size) or {}
        target = self.train_loader if self.train_loader is not None else self.train_stream

        if target is not None:
            if self.is_mm_v3:
                if old_state:
                    if hasattr(target, "load_state_dict"):
                        target.load_state_dict(old_state)
                    elif hasattr(target, "load_state"):
                        target.load_state(old_state)
                    info = {"mode": "exact", "kind": "mm_v3"}
                else:
                    all_states = _extract_all_rank_data_states(saved_state)
                    if all_states and hasattr(target, "load_state_from_ranks"):
                        repart = target.load_state_from_ranks(all_states)
                        info = {"mode": repart.get("mode", "repartitioned"), "kind": "mm_v3", **repart}
                        log(
                            f"[mm_v3] 跨卡数续训重分片：{repart.get('old_world_size')} 卡 -> "
                            f"{repart.get('new_world_size')} 卡 | mode={repart.get('mode')} | "
                            f"progress={repart.get('progress')}"
                        )
            elif old_state.get("kind") == "stream-position":
                if hasattr(target, "load_state"):
                    target.load_state(old_state)
                else:
                    target.load_state_dict(old_state)
                info = {"mode": "exact", "kind": self.kind}
            else:
                rows = int(saved_rows_per_batch) if saved_rows_per_batch is not None else int(self.micro_batch_size)
                total_consumed = int(start_step) * rows * (int(self.sequence_len) + 1)
                base_ts = target
                for _ in range(3):
                    nxt = getattr(base_ts, "_stream", None)
                    if nxt is None:
                        break
                    base_ts = nxt
                if hasattr(base_ts, "_start") and hasattr(base_ts, "_stop"):
                    r_start = int(base_ts._start)
                    r_stop = int(base_ts._stop)
                    span = max(1, r_stop - r_start)
                    per_rank_consumed = total_consumed // max(1, self.world_size)
                    pos = r_start + (per_rank_consumed % span)
                else:
                    pos = total_consumed
                if hasattr(target, "seek"):
                    target.seek(pos)
                info = {"mode": "seek_fallback", "kind": self.kind, "pos": int(pos)}
                log(f"跨拓扑/旧代数据位置已重映射：按已训 {start_step} 步续点（本卡流位置 {pos:,}）")

        if self.long_book_stream is not None:
            lb_saved = old_state.get("long_book_state") if isinstance(old_state, dict) else None
            if isinstance(lb_saved, dict):
                self.long_book_stream.load_state_dict(lb_saved)
                info["long_book_mode"] = "exact"
            else:
                all_lb = [
                    st["long_book_state"]
                    for st in _extract_all_rank_data_states(saved_state)
                    if isinstance(st.get("long_book_state"), dict)
                ]
                if all_lb:
                    lb_info = self.long_book_stream.load_state_from_ranks(all_lb)
                    info["long_book_mode"] = lb_info.get("mode", "repartitioned")
                    info["long_book_info"] = lb_info
                    log(f"[tier1-long] 长书流续训重分片：{lb_info}")
            sched_saved = old_state.get("long_scheduler_state") if isinstance(old_state, dict) else None
            if self.long_scheduler is not None and isinstance(sched_saved, dict):
                self.long_scheduler.load_state_dict(sched_saved)

        return info

    def load_state_dict(self, saved_state: dict[str, Any] | None, **kwargs: Any) -> dict[str, Any]:
        return self.restore_state(saved_state, **kwargs)

    def close(self) -> None:
        """幂等停止全部后台预取线程并释放只读 mmap 句柄。"""
        if self._closed:
            return
        self._closed = True
        seen: set[int] = set()
        _close_quietly(self.train_loader, seen)
        _close_quietly(self.train_stream, seen)
        _close_quietly(self.long_book_stream, seen)
        _close_quietly(self.val_loader, seen)

    def __enter__(self) -> DataBundle:
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()


# ---------------------------------------------------------------------------
# 工厂函数：build_data_bundle(...)
# ---------------------------------------------------------------------------

def build_data_bundle(
    cfg: Any,
    tokenizer: Any = None,
    root: Path | str | None = None,
    device: torch.device | str | None = None,
    dist_ctx: Any = None,
    *,
    rank: int | None = None,
    world_size: int | None = None,
    include_train: bool = True,
    include_val: bool = True,
    include_long_books: bool | None = None,
    prefetch: bool = True,
    text_prefetch_buffers: int = 4,
    mm_prefetch_buffers: int = 2,
    require_gate: bool = True,
    inject_vocab_size: bool = True,
    long_books_dir: Path | str | None = None,
    local_accum: int | None = None,
    run: Any = None,
    log_fn: Callable[[str], None] | None = None,
) -> DataBundle:
    """统一装配训练/验证/长书数据流与多卡分片的工厂函数。

    支持：
    - ``cfg.data.kind == "mm_v3"``：挂载多模态三池二进制分片（训练支持 ``MMBatchPrefetcher``
      或同步 ``MMShardedDataset``；验证为 rank=0 ``MMShardedDataset``）；
    - ``cfg.data.kind in ("byte", "bpe")``：经 ``src.dataset.prepare_corpus`` 自动识别
      ``encoded`` 多分片文档流与 ``raw`` 原始语料，按 ``(rank, world_size)`` 构造无重叠
      分片 ``TokenStream`` / ``StridedTokenStream`` 并按需包裹 ``AsyncCudaPrefetcher``；
    - 可选整本长书流（``LongBookLaneStream`` + 严格 token 守恒 ``LongShortTokenScheduler``）；
    - 仅验证模式（``include_train=False``）供 ``probes/``、``sample.py`` 与消融完训评测复用，
      不启动任何训练后台预取线程。
    """
    log = _resolve_log_fn(run, log_fn)
    root_path = Path(root) if root is not None else _REPO_ROOT

    eff_rank = int(rank) if rank is not None else int(getattr(dist_ctx, "rank", 0) if dist_ctx is not None else 0)
    eff_ws = (
        int(world_size)
        if world_size is not None
        else int(getattr(dist_ctx, "world_size", 1) if dist_ctx is not None else 1)
    )
    if eff_ws < 1 or not (0 <= eff_rank < eff_ws):
        raise ValueError(f"非法分布式参数: rank={eff_rank}, world_size={eff_ws}")

    if device is not None:
        dev = torch.device(device)
    elif dist_ctx is not None and getattr(dist_ctx, "device", None) is not None:
        dev = torch.device(dist_ctx.device)
    else:
        dev = torch.device("cpu")

    if tokenizer is None:
        from src.tokenizer import load_tokenizer

        tok_dir = cfg.data.tokenizer_dir
        if tok_dir is not None and not Path(tok_dir).is_absolute():
            tok_dir = root_path / tok_dir
        tok_kind = "bpe" if cfg.data.kind == "mm_v3" else cfg.data.kind
        tokenizer = load_tokenizer(tok_kind, tok_dir)

    if inject_vocab_size and hasattr(cfg, "model"):
        cfg.model.vocab_size = tokenizer.vocab_size

    token_bytes = torch.tensor(tokenizer.token_bytes(), dtype=torch.float32, device=dev)

    data_kind = str(cfg.data.kind)
    seq_len = int(cfg.model.sequence_len)
    micro = int(cfg.train.micro_batch_size)
    seed = int(cfg.train.seed)
    multi_lane = bool(getattr(cfg.train, "multi_lane_batch", False))

    train_stream: Any = None
    train_loader: Any = None
    val_loader: Any = None
    long_book_stream: LongBookLaneStream | None = None
    long_scheduler: LongShortTokenScheduler | None = None
    data_meta: dict[str, Any] = {}
    resolved_kind = data_kind

    try:
        if data_kind == "mm_v3":
            corpus_path = Path(cfg.data.corpus)
            if not corpus_path.is_absolute():
                corpus_path = root_path / corpus_path
            if require_gate:
                check_mix_manifest_gate(corpus_path, log_fn=log)
            data_meta = read_mm_manifest_meta(corpus_path, log_fn=log)
            resolved_kind = "mm_v3"

            if include_train:
                if prefetch:
                    train_stream = MMBatchPrefetcher(
                        corpus_path,
                        batch_size=micro,
                        sequence_len=seq_len,
                        split="train",
                        rank=eff_rank,
                        world_size=eff_ws,
                        seed=seed,
                        device=dev,
                        num_buffers=int(mm_prefetch_buffers),
                        require_gate=require_gate,
                        multi_lane_text=multi_lane,
                    )
                else:
                    train_stream = MMShardedDataset(
                        corpus_path,
                        sequence_len=seq_len,
                        split="train",
                        rank=eff_rank,
                        world_size=eff_ws,
                        seed=seed,
                        device=dev,
                        require_gate=require_gate,
                        multi_lane_text=multi_lane,
                    )
                train_loader = train_stream

            if include_val:
                val_loader = MMShardedDataset(
                    corpus_path,
                    sequence_len=seq_len,
                    split="val",
                    rank=0,
                    world_size=1,
                    seed=seed,
                    device=dev,
                    require_gate=require_gate,
                )

            log(
                f"[mm_v3] 挂载多模态分片目录 {corpus_path.name} "
                f"(rank={eff_rank}/{eff_ws}, train={data_meta['train_tokens']:,}, "
                f"val={data_meta['val_tokens']:,})"
            )
        else:
            from src.dataset import prepare_corpus

            data_meta = prepare_corpus(cfg.data, tokenizer, root_path)
            if require_gate:
                check_mix_manifest_gate(data_meta.get("derived_dir"), log_fn=log)
            resolved_kind = str(data_meta["kind"])

            if resolved_kind == "encoded":
                files = data_meta["files"]
                if include_train:
                    train_stream = build_sharded_token_stream(
                        files,
                        seq_len,
                        dev,
                        stop=data_meta["val_start"],
                        rank=eff_rank,
                        world_size=eff_ws,
                    )
                if include_val:
                    val_loader = TokenStream(
                        files,
                        seq_len,
                        dev,
                        start=data_meta["val_start"],
                    )
                log(
                    f"语料 {data_meta['derived_dir'].name} | 文件 {len(files)} 个 | "
                    f"文档 {data_meta['total_docs']:,} 篇 | "
                    f"val 起点 {data_meta['val_start'][0]}:{data_meta['val_start'][1]}"
                )
            else:
                if include_train:
                    train_stream = build_sharded_token_stream(
                        [data_meta["train_path"]],
                        seq_len,
                        dev,
                        rank=eff_rank,
                        world_size=eff_ws,
                    )
                if include_val:
                    val_loader = TokenStream(
                        [data_meta["val_path"]],
                        seq_len,
                        dev,
                    )

            if include_train and train_stream is not None:
                if multi_lane:
                    _set_multi_lane_on_stream(train_stream, True)
                if prefetch:
                    train_loader = AsyncCudaPrefetcher(
                        train_stream,
                        micro,
                        device=dev,
                        num_buffers=int(text_prefetch_buffers),
                    )
                else:
                    train_loader = train_stream

        # ---- 可选 Tier-1 整本长书流与短+长 token 守恒调度器 ----
        lb_raw = long_books_dir if long_books_dir is not None else getattr(cfg.train, "long_books_dir", "")
        lb_str = str(lb_raw or "").strip()
        lb_path: Path | None = None
        if lb_str:
            lb_path = Path(lb_str)
            if not lb_path.is_absolute():
                lb_path = root_path / lb_path

        long_seq_len_cfg = int(getattr(cfg.train, "long_seq_len", 0))
        long_book_ratio_cfg = float(getattr(cfg.train, "long_book_ratio", 0.0))
        long_ckpt_mode_cfg = str(getattr(cfg.train, "long_ckpt_mode", "all") or "")

        if include_long_books is None:
            want_long = bool(
                include_train
                and lb_path is not None
                and long_seq_len_cfg > 0
                and long_book_ratio_cfg > 0.0
            )
        else:
            want_long = bool(include_long_books)

        if want_long:
            if lb_path is None:
                raise ValueError("启用长书流时必须提供 long_books_dir")
            if long_seq_len_cfg < 2:
                raise ValueError(f"启用长书流时 long_seq_len 必须 >= 2，收到 {long_seq_len_cfg}")
            long_book_stream = LongBookLaneStream(
                lb_path,
                seq_len=long_seq_len_cfg,
                split="train",
                rank=eff_rank,
                world_size=eff_ws,
                seed=seed + 17,
                device=dev,
                require_gate=require_gate,
            )

            eff_local_accum: int
            if local_accum is not None:
                eff_local_accum = int(local_accum)
            else:
                accum = int(getattr(cfg.train, "grad_accum_steps", 0))
                if accum > 0:
                    if accum % eff_ws != 0:
                        raise ValueError(
                            f"DDP world_size={eff_ws} 必须整除 grad_accum_steps={accum}"
                        )
                    eff_local_accum = accum // eff_ws
                else:
                    eff_local_accum = 0

            if eff_local_accum > 0 and long_book_ratio_cfg > 0.0:
                short_mb_tokens = micro * seq_len
                local_step_tokens = eff_local_accum * short_mb_tokens
                long_scheduler = LongShortTokenScheduler(
                    local_step_tokens=local_step_tokens,
                    short_mb_tokens=short_mb_tokens,
                    long_mb_tokens=long_seq_len_cfg,
                    long_book_ratio=long_book_ratio_cfg,
                )

            log(
                f"[tier1-long] 挂载整本长书流 {lb_path.name} | long_seq_len={long_seq_len_cfg} | "
                f"ratio={long_book_ratio_cfg:.3f} | long_ckpt_mode={long_ckpt_mode_cfg!r} | "
                f"books={len(long_book_stream.book_ids):,} (rank={eff_rank}/{eff_ws})"
            )

        return DataBundle(
            kind=resolved_kind,
            tokenizer=tokenizer,
            token_bytes=token_bytes,
            train_stream=train_stream,
            train_loader=train_loader,
            val_loader=val_loader,
            long_book_stream=long_book_stream,
            long_scheduler=long_scheduler,
            data_meta=data_meta,
            device=dev,
            rank=eff_rank,
            world_size=eff_ws,
            sequence_len=seq_len,
            micro_batch_size=micro,
            multi_lane_batch=multi_lane,
            long_books_dir=lb_path,
            long_seq_len=long_seq_len_cfg,
            long_book_ratio=long_book_ratio_cfg,
            long_ckpt_mode=long_ckpt_mode_cfg,
            text_prefetch_buffers=int(text_prefetch_buffers),
        )
    except Exception:
        seen: set[int] = set()
        _close_quietly(train_loader, seen)
        _close_quietly(train_stream, seen)
        _close_quietly(long_book_stream, seen)
        _close_quietly(val_loader, seen)
        raise


__all__ = [
    "DEFAULT_EVAL_BATCH_ROWS",
    "DataBundle",
    "build_data_bundle",
    "check_mix_manifest_gate",
    "move_batch_to_device",
    "read_mm_manifest_meta",
]
