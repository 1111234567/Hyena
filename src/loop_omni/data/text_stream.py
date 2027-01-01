"""数据流：多文件顺序窗口流（文档流模型）。

语料的物理形态是「带 BOS 的文档流」（编码产物：每个 .npy 为 [BOS]+文档 顺序拼接）。
装载与消费不再做「文档打包」，而是把一组分片视为一条长流（跨文件自然拼接），
从流上按序切窗：

- 每个 token 恰好被消费一次（零丢弃——仅区间末端不足一行的残段例外）；
- 行 = row_len（sequence_len + 1）个连续 token；x = 行[:-1]，y = 行[1:]；
- 区间 [start, stop)：训练流止于 val 切点、验证流起于 val 切点；
- 位置状态 = 流位置（线性索引）+ epoch + 语料前缀指纹：
  状态 → 恢复逐位一致（无重放、无遗漏）；语料前缀（已消费区涉及的分片）
  发生变化时恢复显式报错（防位置错配）；语料追加（在前缀之外新增分片）
  不影响已有位置的恢复。
- 读到区间末端不足一行时回绕到区间起点（epoch += 1；每轮至多丢弃
  row_len - 1 个末端 token）。
"""
from __future__ import annotations

from collections import deque
import copy
import hashlib
from pathlib import Path
import threading

import numpy as np
import torch


class TokenStream:
    """多文件顺序窗口流。

    files：分片路径序列（单个路径也接受）；start/stop 为 (文件序, 文件内偏移)
    的区间端点（缺省 = 整条流）。
    """

    def __init__(
        self,
        files,
        sequence_len: int,
        device,
        *,
        start=None,
        stop=None,
        multi_lane: bool = False,
    ):
        if isinstance(files, (str, Path)):
            files = [files]
        self.files = [Path(f) for f in files]
        if not self.files:
            raise ValueError("TokenStream 至少需要一个分片文件")
        self.sequence_len = int(sequence_len)
        self.row_len = self.sequence_len + 1
        self.device = device
        self.multi_lane = bool(multi_lane)
        self._lengths = [int(np.load(f, mmap_mode="r").shape[0]) for f in self.files]
        self._sizes = [int(f.stat().st_size) for f in self.files]
        self._prefix = np.concatenate(
            [[0], np.cumsum(np.array(self._lengths, dtype=np.int64))]
        )
        self._total = int(self._prefix[-1])
        self._start = self._linear(start) if start is not None else 0
        self._stop = self._linear(stop) if stop is not None else self._total
        if not (0 <= self._start <= self._stop <= self._total):
            raise ValueError(
                f"区间非法：[{self._start}, {self._stop})（流长 {self._total}）"
            )
        if self._stop - self._start < self.row_len:
            raise ValueError(
                f"区间过短：{self._stop - self._start} < 行长 {self.row_len}"
            )
        self._pos = self._start
        self.epoch = 0
        self._fi: int | None = None
        self._mm_cache: dict[int, np.ndarray] = {}
        self._prefix_hash_cache: dict[int, str] = {}
        self._lane_positions: list[int] | None = None
        self._lane_continued_next: list[bool] | None = None
        self.last_lane_continued: np.ndarray | None = None

    # ---- 位置换算 ----

    def _linear(self, file_pos) -> int:
        """(文件序, 文件内偏移) → 线性位置。"""
        fi, off = file_pos
        if not 0 <= fi < len(self.files):
            raise ValueError(f"文件序越界：{fi}")
        if not 0 <= off <= self._lengths[fi]:
            raise ValueError(
                f"文件内偏移越界：{off}（文件 {fi} 长 {self._lengths[fi]}）"
            )
        return int(self._prefix[fi]) + int(off)

    def _file_of(self, g: int) -> int:
        """线性位置 g 所在的分片序。"""
        if self._fi is not None and self._prefix[self._fi] <= g < self._prefix[self._fi + 1]:
            return self._fi
        fi = int(np.searchsorted(self._prefix, g, side="right")) - 1
        self._fi = fi
        return fi

    def _mm(self, fi: int) -> np.ndarray:
        arr = self._mm_cache.get(fi)
        if arr is None:
            arr = np.load(self.files[fi], mmap_mode="r")
            self._mm_cache[fi] = arr
        return arr

    # ---- 读取 ----

    def _read_span_into(self, pos: int, dst: np.ndarray) -> None:
        """从线性位置 pos 顺序读取 row_len 个连续 token（跨文件自然拼接）写入 dst。"""
        cur = int(pos)
        filled = 0
        while filled < self.row_len:
            fi = self._file_of(cur)
            off = cur - int(self._prefix[fi])
            arr = self._mm(fi)
            take = min(len(arr) - off, self.row_len - filled)
            dst[filled:filled + take] = arr[off:off + take]
            filled += take
            cur += take

    def _read_row_into(self, dst: np.ndarray) -> None:
        """将一行（row_len 个连续 token，跨文件拼接）直接写入预分配数组 dst；末端不足一行时回绕。"""
        if self._pos + self.row_len > self._stop:
            self._pos = self._start
            self._fi = None
            self.epoch += 1
        self._read_span_into(self._pos, dst)
        self._pos += self.row_len

    def _read_row(self) -> np.ndarray:
        """读一行（row_len 个连续 token，跨文件拼接）；末端不足一行时回绕。"""
        row = np.empty(self.row_len, dtype=np.int64)
        self._read_row_into(row)
        return row

    def set_multi_lane(self, enabled: bool) -> None:
        """开启/关闭多路去相关泳道模式（切换时重置泳道缓存以便按需均匀错开）。"""
        en = bool(enabled)
        if en != self.multi_lane:
            self.multi_lane = en
            self._lane_positions = None
            self._lane_continued_next = None
            self.last_lane_continued = None

    def _init_lanes(self, n_rows: int) -> None:
        """在 [self._start, self._stop) 上初始化 n_rows 条均匀错开的独立泳道游标。"""
        n = int(n_rows)
        if n < 1:
            raise ValueError(f"n_rows 必须 >= 1，得到 {n_rows}")
        span = self._stop - self._start
        base_pos = self._pos
        if base_pos < self._start or base_pos + self.row_len > self._stop:
            base_pos = self._start
        if n == 1:
            positions = [int(base_pos)]
        elif span >= n * self.row_len:
            stride = span // n
            base_off = base_pos - self._start
            max_off = max(1, span - self.row_len + 1)
            positions = []
            for i in range(n):
                p = self._start + ((base_off + i * stride) % span)
                if p + self.row_len > self._stop:
                    p = self._start + ((p - self._start) % max_off)
                positions.append(int(p))
        else:
            avail = span - self.row_len
            positions = [
                int(self._start + ((i * avail) // (n - 1) if avail > 0 else 0))
                for i in range(n)
            ]
            if base_pos != self._start:
                positions[0] = int(base_pos)
        self._lane_positions = positions
        self._lane_continued_next = [False] * n
        self._pos = positions[0]

    def _read_lane_batch_into(self, dst: np.ndarray) -> np.ndarray:
        """多路去相关泳道读取：每条泳道连续推进 sequence_len，返回 [n_rows] bool 续接掩码。"""
        n_rows = int(dst.shape[0])
        if self._lane_positions is None or len(self._lane_positions) != n_rows:
            self._init_lanes(n_rows)
        assert self._lane_positions is not None and self._lane_continued_next is not None
        cont = np.empty(n_rows, dtype=np.bool_)
        for i in range(n_rows):
            pos = self._lane_positions[i]
            is_cont = self._lane_continued_next[i]
            if pos + self.row_len > self._stop:
                pos = self._start
                is_cont = False
                self._fi = None
                self.epoch += 1
            self._read_span_into(pos, dst[i])
            cont[i] = is_cont
            self._lane_positions[i] = pos + self.sequence_len
            self._lane_continued_next[i] = True
        self._pos = self._lane_positions[0]
        self.last_lane_continued = cont
        return cont

    def _clone_cursor(self) -> TokenStream:
        """克隆一个独立 CPU 游标（共享不可变分片元数据，独立 _pos/epoch/_fi/_mm_cache/泳道游标）。"""
        clone = object.__new__(TokenStream)
        clone.files = list(self.files)
        clone.sequence_len = self.sequence_len
        clone.row_len = self.row_len
        clone.device = torch.device("cpu")
        clone.multi_lane = self.multi_lane
        clone._lengths = self._lengths
        clone._sizes = self._sizes
        clone._prefix = self._prefix
        clone._total = self._total
        clone._start = self._start
        clone._stop = self._stop
        clone._pos = self._pos
        clone.epoch = self.epoch
        clone._fi = None
        clone._mm_cache = {}
        clone._prefix_hash_cache = dict(self._prefix_hash_cache)
        clone._lane_positions = (
            list(self._lane_positions) if self._lane_positions is not None else None
        )
        clone._lane_continued_next = (
            list(self._lane_continued_next) if self._lane_continued_next is not None else None
        )
        clone.last_lane_continued = (
            self.last_lane_continued.copy() if self.last_lane_continued is not None else None
        )
        return clone

    # ---- 对外协议 ----

    @property
    def pos(self) -> int:
        """当前线性流位置（下一个待读 token）。"""
        return self._pos

    def seek(self, pos: int) -> None:
        """设定流位置（线性索引；供按已训 token 数续点等场景使用）。"""
        if not 0 <= pos <= self._stop:
            raise ValueError(f"位置越界：{pos}（可用区间 [0, {self._stop}]）")
        self._pos = int(pos)
        self._fi = None
        self._lane_positions = None
        self._lane_continued_next = None
        self.last_lane_continued = None

    def next_batch(self, n_rows: int) -> tuple[torch.Tensor, torch.Tensor]:
        """取一批 [n_rows, sequence_len] 的 (x, y)。"""
        rows = np.empty((n_rows, self.row_len), dtype=np.int64)
        if self.multi_lane:
            self._read_lane_batch_into(rows)
        else:
            for i in range(n_rows):
                self._read_row_into(rows[i])
            self.last_lane_continued = np.zeros(n_rows, dtype=np.bool_)
        block = torch.from_numpy(rows)
        x = block[:, :-1].contiguous().to(self.device)
        y = block[:, 1:].contiguous().to(self.device)
        return x, y

    def state(self) -> dict:
        """位置状态（精确）：pos + epoch + 语料前缀指纹（multi_lane=True 时同时保存全部泳道游标）。"""
        if self.multi_lane:
            max_pos = max(self._lane_positions) if self._lane_positions else self._pos
            k = 0 if max_pos == 0 else self._file_of(max_pos - 1) + 1
            return {
                "kind": "stream-position",
                "pos": int(self._pos),
                "epoch": int(self.epoch),
                "prefix_files": int(k),
                "prefix_hash": self._prefix_hash(k),
                "multi_lane": True,
                "lane_positions": (
                    [int(p) for p in self._lane_positions]
                    if self._lane_positions is not None
                    else None
                ),
                "lane_continued_next": (
                    [bool(c) for c in self._lane_continued_next]
                    if self._lane_continued_next is not None
                    else None
                ),
            }
        k = 0 if self._pos == 0 else self._file_of(self._pos - 1) + 1
        return {
            "kind": "stream-position",
            "pos": int(self._pos),
            "epoch": int(self.epoch),
            "prefix_files": int(k),
            "prefix_hash": self._prefix_hash(k),
        }

    def _prefix_hash(self, k: int) -> str:
        """前 k 个分片的 (name, size) 指纹（按分片数 k 缓存，消除每批重复 SHA-256 开销）。"""
        cached = self._prefix_hash_cache.get(k)
        if cached is not None:
            return cached
        h = hashlib.sha256()
        for i in range(k):
            h.update(f"{self.files[i].name}:{self._sizes[i]}\n".encode("utf-8"))
        digest = h.hexdigest()
        self._prefix_hash_cache[k] = digest
        return digest

    def load_state(self, s: dict) -> None:
        """恢复位置状态；语料前缀变化或格式不符时显式报错（multi_lane 兼容加载旧单游标 state）。"""
        if not isinstance(s, dict) or s.get("kind") != "stream-position":
            raise ValueError("无法恢复：位置记录不是流位置格式（旧代记录已废弃）")
        k = int(s.get("prefix_files", 0))
        if not 0 <= k <= len(self.files):
            raise ValueError(f"位置记录的前缀分片数越界：{k}")
        if self._prefix_hash(k) != s.get("prefix_hash"):
            raise ValueError(
                f"无法恢复：语料前缀（前 {k} 个分片）已发生变化——位置语义失效"
            )
        pos = int(s["pos"])
        if not 0 <= pos <= self._stop:
            raise ValueError(f"位置越界：{pos}（可用区间 [0, {self._stop}]）")
        self.epoch = int(s.get("epoch", 0))
        self._fi = None
        if self.multi_lane:
            lp = s.get("lane_positions")
            if isinstance(lp, list) and len(lp) > 0:
                parsed_lp: list[int] = []
                for p in lp:
                    pi = int(p)
                    if not 0 <= pi <= self._stop:
                        raise ValueError(f"泳道位置越界：{pi}（可用区间 [0, {self._stop}]）")
                    parsed_lp.append(pi)
                self._lane_positions = parsed_lp
                lc = s.get("lane_continued_next")
                if isinstance(lc, list) and len(lc) == len(parsed_lp):
                    self._lane_continued_next = [bool(c) for c in lc]
                else:
                    self._lane_continued_next = [False] * len(parsed_lp)
                self._pos = parsed_lp[0]
                self.last_lane_continued = np.zeros(len(parsed_lp), dtype=np.bool_)
            else:
                # 兼容加载旧单游标 state：下次 next_batch 时以 pos 为首泳道自动均匀错开
                self._pos = pos
                self._lane_positions = None
                self._lane_continued_next = None
                self.last_lane_continued = None
        else:
            self._pos = pos
            self._lane_positions = None
            self._lane_continued_next = None
            self.last_lane_continued = None

    def state_dict(self) -> dict:
        """与 state() 等价的标准状态字典接口。"""
        return self.state()

    def load_state_dict(self, s: dict) -> None:
        """与 load_state() 等价的标准状态字典恢复接口。"""
        self.load_state(s)

    def reset(self) -> None:
        """回到区间起点（供验证流生成固定评估批次）。"""
        self._pos = self._start
        self.epoch = 0
        self._fi = None
        self._lane_positions = None
        self._lane_continued_next = None
        self.last_lane_continued = None

    def close(self) -> None:
        """释放只读 mmap 句柄缓存（Windows 下便于立即清理临时分片文件）。"""
        for arr in self._mm_cache.values():
            mm = getattr(arr, "_mmap", None)
            if mm is not None:
                try:
                    mm.close()
                except Exception:
                    pass
        self._mm_cache.clear()


# ---------------------------------------------------------------------------
# 异步双缓冲预取器（单后台线程 + Pinned CPU 双缓冲 + CUDA non_blocking=True）
# ---------------------------------------------------------------------------

def _snapshot_loader_state(loader) -> dict | None:
    """采集底层数据流的状态快照（兼容 state() 与 state_dict()）。"""
    if hasattr(loader, "state") and callable(loader.state):
        return copy.deepcopy(loader.state())
    if hasattr(loader, "state_dict") and callable(loader.state_dict):
        return copy.deepcopy(loader.state_dict())
    return None


def _restore_loader_state(loader, state: dict) -> None:
    """将状态恢复到底层数据流（兼容 load_state() 与 load_state_dict()）。"""
    if hasattr(loader, "load_state") and callable(loader.load_state):
        loader.load_state(state)
    elif hasattr(loader, "load_state_dict") and callable(loader.load_state_dict):
        loader.load_state_dict(state)
    else:
        raise AttributeError(f"底层数据流 {type(loader).__name__} 不支持 load_state / load_state_dict")


def _record_stream_tree(obj, stream: torch.cuda.Stream) -> None:
    """对批次结构中的每个 CUDA 张量调用 record_stream，防止缓存分配器提前回收。"""
    if torch.is_tensor(obj):
        if obj.is_cuda:
            obj.record_stream(stream)
    elif isinstance(obj, (tuple, list)):
        for item in obj:
            _record_stream_tree(item, stream)
    elif isinstance(obj, dict):
        for item in obj.values():
            _record_stream_tree(item, stream)


class AsyncCudaPrefetcher:
    """单后台线程双缓冲异步预取引擎。

    特性：
    - 后台单线程预先读取下一批次（支持 TokenStream 的 (x, y) 及任意 loader 返回的
      (x, y, reset_mask) / tuple / dict 结构）写入双缓冲 pinned CPU tensor；
    - CUDA 上通过独立 copy_stream 以 non_blocking=True 异步 H2D 并以 CUDA Event 同步，
      消费端 wait_event + record_stream 零 CPU 阻塞、零显存别名；
    - CPU-only 环境下安全运行（自动关闭 pin_memory 与 CUDA stream）；
    - 游标状态严格锁定在「已消费的最后一个 batch」，绝不因后台超前预取污染续训断点；
      对 TokenStream 使用独立私有游标预读，仅在消费时同步推进原流；对泛型 loader 维护
      逐批状态快照并在 close() 时回滚底层游标；
    - 支持 __enter__ / __exit__ / close() 优雅停线程与释放句柄，零线程泄露。
    """

    def __init__(
        self,
        stream,
        n_rows: int | None = None,
        *,
        device: str | torch.device | None = None,
        num_buffers: int = 4,
    ):
        if num_buffers < 1:
            raise ValueError(f"num_buffers 必须 >= 1，得到 {num_buffers}")
        self._is_token_stream = isinstance(stream, TokenStream)
        if self._is_token_stream:
            if n_rows is None or int(n_rows) < 1:
                raise ValueError(f"TokenStream 预取必须指定 n_rows >= 1，得到 {n_rows!r}")
            self.n_rows: int | None = int(n_rows)
        else:
            if n_rows is not None and int(n_rows) < 1:
                raise ValueError(f"n_rows 必须 >= 1，得到 {n_rows!r}")
            self.n_rows = int(n_rows) if n_rows is not None else None

        self._stream = stream
        self._num_buffers = int(num_buffers)

        raw_dev = device if device is not None else getattr(stream, "device", torch.device("cpu"))
        dev = torch.device(raw_dev)
        if dev.type == "cuda" and torch.cuda.is_available() and dev.index is None:
            dev = torch.device("cuda", torch.cuda.current_device())
        self.device = dev
        self._use_cuda = (self.device.type == "cuda" and torch.cuda.is_available())

        self._cond = threading.Condition()
        self._free_slots: deque[int] = deque()
        self._ready: deque[tuple[int, object, dict | None, np.ndarray | None]] = deque()
        self._stop_flag = False
        self._closed = False
        self._exhausted = False
        self._error: BaseException | None = None
        self._thread: threading.Thread | None = None
        self.last_lane_continued: np.ndarray | None = None

        self._copy_stream: torch.cuda.Stream | None = None
        self._cpu_slots: list[torch.Tensor] = []
        self._cpu_slots_np: list[np.ndarray] = []
        self._generic_pinned: list[dict[int, torch.Tensor]] = []
        self._h2d_events: list[torch.cuda.Event] = []
        self._slot_h2d_pending: list[bool] = []
        self._shadow_stream: TokenStream | None = None
        self._iter = None

        self._last_state: dict | None = _snapshot_loader_state(self._stream)
        self._start_worker()

    # ---- 内部生命周期 ----

    def _allocate_buffers(self) -> None:
        self._cpu_slots = []
        self._cpu_slots_np = []
        self._generic_pinned = [{} for _ in range(self._num_buffers)]
        self._h2d_events = []
        self._slot_h2d_pending = [False] * self._num_buffers

        if self._use_cuda:
            if self._copy_stream is None:
                self._copy_stream = torch.cuda.Stream(device=self.device)
            self._h2d_events = [torch.cuda.Event() for _ in range(self._num_buffers)]
            if self._is_token_stream:
                assert self.n_rows is not None
                row_len = self._stream.row_len
                for _ in range(self._num_buffers):
                    buf = torch.empty((self.n_rows, row_len), dtype=torch.int64, pin_memory=True)
                    self._cpu_slots.append(buf)
                    self._cpu_slots_np.append(buf.numpy())

    def _start_worker(self) -> None:
        self._stop_flag = False
        self._exhausted = False
        self._error = None
        self._ready.clear()
        self._free_slots = deque(range(self._num_buffers))
        self._allocate_buffers()

        if self._is_token_stream:
            self._shadow_stream = self._stream._clone_cursor()
            self._iter = None
        else:
            self._shadow_stream = None
            if not hasattr(self._stream, "next_batch") and not callable(self._stream):
                self._iter = iter(self._stream)
            else:
                self._iter = None

        self._thread = threading.Thread(
            target=self._worker_loop,
            name="AsyncCudaPrefetcher",
            daemon=True,
        )
        self._thread.start()

    def _stop_worker(self, *, rewind_generic: bool = False) -> None:
        with self._cond:
            self._stop_flag = True
            self._cond.notify_all()
        t = self._thread
        if t is not None and t.is_alive() and t is not threading.current_thread():
            t.join(timeout=5.0)
        self._thread = None

        if self._copy_stream is not None:
            self._copy_stream.synchronize()

        self._ready.clear()
        self._free_slots.clear()
        self._cpu_slots.clear()
        self._cpu_slots_np.clear()
        self._generic_pinned.clear()
        self._h2d_events.clear()
        self._slot_h2d_pending.clear()

        if self._shadow_stream is not None:
            self._shadow_stream._mm_cache.clear()
            self._shadow_stream = None
        elif rewind_generic and self._last_state is not None:
            if hasattr(self._stream, "load_state") or hasattr(self._stream, "load_state_dict"):
                _restore_loader_state(self._stream, copy.deepcopy(self._last_state))

    def _stage_generic_tree(self, slot: int, obj, leaf_counter: list[int]):
        """递归将任意批次树（含 x, y, reset_mask 等）经 pinned 双缓冲异步搬至目标设备。"""
        if torch.is_tensor(obj):
            if not self._use_cuda:
                return obj.to(self.device) if obj.device != self.device else obj
            if obj.is_cuda:
                return obj.to(self.device, non_blocking=True) if obj.device != self.device else obj
            idx = leaf_counter[0]
            leaf_counter[0] = idx + 1
            slot_cache = self._generic_pinned[slot]
            pinned = slot_cache.get(idx)
            if pinned is None or pinned.shape != obj.shape or pinned.dtype != obj.dtype:
                pinned = torch.empty(obj.shape, dtype=obj.dtype, pin_memory=True)
                slot_cache[idx] = pinned
            pinned.copy_(obj)
            return pinned.to(self.device, non_blocking=True)
        if isinstance(obj, tuple):
            return tuple(self._stage_generic_tree(slot, x, leaf_counter) for x in obj)
        if isinstance(obj, list):
            return [self._stage_generic_tree(slot, x, leaf_counter) for x in obj]
        if isinstance(obj, dict):
            return {k: self._stage_generic_tree(slot, v, leaf_counter) for k, v in obj.items()}
        return obj

    def _produce_one(self, slot: int) -> tuple[int, object, dict | None, np.ndarray | None]:
        if self._use_cuda and self._slot_h2d_pending[slot]:
            # 等待该槽位上一次 H2D DMA 完成，再覆写 pinned CPU 缓冲（零数据竞争）
            self._h2d_events[slot].synchronize()
            self._slot_h2d_pending[slot] = False

        if self._is_token_stream:
            assert self._shadow_stream is not None and self.n_rows is not None
            if self._use_cuda:
                assert self._copy_stream is not None
                rows_np = self._cpu_slots_np[slot]
                if self._shadow_stream.multi_lane:
                    lane_cont = self._shadow_stream._read_lane_batch_into(rows_np).copy()
                else:
                    for i in range(self.n_rows):
                        self._shadow_stream._read_row_into(rows_np[i])
                    lane_cont = np.zeros(self.n_rows, dtype=np.bool_)
                post_state = self._shadow_stream.state()
                with torch.cuda.stream(self._copy_stream):
                    gpu_block = self._cpu_slots[slot].to(self.device, non_blocking=True)
                    x = gpu_block[:, :-1].contiguous()
                    y = gpu_block[:, 1:].contiguous()
                    self._h2d_events[slot].record(self._copy_stream)
                    self._slot_h2d_pending[slot] = True
                return slot, (x, y), post_state, lane_cont
            else:
                block = torch.empty((self.n_rows, self._shadow_stream.row_len), dtype=torch.int64)
                rows_np = block.numpy()
                if self._shadow_stream.multi_lane:
                    lane_cont = self._shadow_stream._read_lane_batch_into(rows_np).copy()
                else:
                    for i in range(self.n_rows):
                        self._shadow_stream._read_row_into(rows_np[i])
                    lane_cont = np.zeros(self.n_rows, dtype=np.bool_)
                post_state = self._shadow_stream.state()
                return slot, (block[:, :-1].contiguous(), block[:, 1:].contiguous()), post_state, lane_cont

        # 泛型 loader 路径（兼容返回 (x, y) / (x, y, reset_mask) / dict 的任意数据源）
        if hasattr(self._stream, "next_batch"):
            raw = self._stream.next_batch(self.n_rows) if self.n_rows is not None else self._stream.next_batch()
        elif callable(self._stream):
            raw = self._stream()
        else:
            assert self._iter is not None
            raw = next(self._iter)
        raw_lc = getattr(self._stream, "last_lane_continued", None)
        lane_cont = np.asarray(raw_lc, dtype=np.bool_).copy() if raw_lc is not None else None
        post_state = _snapshot_loader_state(self._stream)

        if self._use_cuda:
            assert self._copy_stream is not None
            with torch.cuda.stream(self._copy_stream):
                staged = self._stage_generic_tree(slot, raw, [0])
                self._h2d_events[slot].record(self._copy_stream)
                self._slot_h2d_pending[slot] = True
            return slot, staged, post_state, lane_cont
        return slot, self._stage_generic_tree(slot, raw, [0]), post_state, lane_cont

    def _worker_loop(self) -> None:
        if self._use_cuda:
            torch.cuda.set_device(self.device)
        while True:
            with self._cond:
                while not self._free_slots and not self._stop_flag:
                    self._cond.wait()
                if self._stop_flag:
                    return
                slot = self._free_slots.popleft()
            try:
                item = self._produce_one(slot)
            except StopIteration:
                with self._cond:
                    self._free_slots.append(slot)
                    self._exhausted = True
                    self._cond.notify_all()
                return
            except BaseException as exc:
                with self._cond:
                    self._free_slots.append(slot)
                    self._error = exc
                    self._cond.notify_all()
                return
            with self._cond:
                if self._stop_flag:
                    self._free_slots.append(slot)
                    self._cond.notify_all()
                    return
                self._ready.append(item)
                self._cond.notify_all()

    # ---- 对外消费与状态协议 ----

    def next_batch(self, n_rows: int | None = None):
        """取出下一个预取完成的批次，并将游标状态推进到该已消费批次。"""
        if self._closed:
            raise RuntimeError("AsyncCudaPrefetcher 已关闭，无法继续读取")
        if n_rows is not None:
            n_rows_int = int(n_rows)
            if n_rows_int < 1:
                raise ValueError(f"n_rows 必须 >= 1，得到 {n_rows!r}")
            if n_rows_int != self.n_rows:
                # 动态改变批大小：安全停线程、从最后已消费断点以新 n_rows 重启预取
                self._stop_worker(rewind_generic=True)
                self.n_rows = n_rows_int
                self._start_worker()

        with self._cond:
            while not self._ready and self._error is None and not self._exhausted and not self._closed:
                self._cond.wait()
            if self._ready:
                slot, batch, post_state, lane_cont = self._ready.popleft()
            elif self._error is not None:
                err = self._error
                self._error = None
                raise err
            elif self._exhausted:
                raise StopIteration
            else:
                raise RuntimeError("AsyncCudaPrefetcher 已关闭，无法继续读取")

        if self._use_cuda:
            cur_stream = torch.cuda.current_stream(self.device)
            cur_stream.wait_event(self._h2d_events[slot])
            _record_stream_tree(batch, cur_stream)

        # 游标状态严格在消费时刻同步推进（绝不超前）
        self._last_state = post_state
        self.last_lane_continued = lane_cont
        if self._is_token_stream and post_state is not None:
            self._stream._pos = int(post_state["pos"])
            self._stream.epoch = int(post_state["epoch"])
            self._stream._fi = None
            if self._stream.multi_lane:
                lp = post_state.get("lane_positions")
                lc = post_state.get("lane_continued_next")
                self._stream._lane_positions = (
                    [int(p) for p in lp] if isinstance(lp, list) else None
                )
                self._stream._lane_continued_next = (
                    [bool(c) for c in lc] if isinstance(lc, list) else None
                )
            self._stream.last_lane_continued = lane_cont

        with self._cond:
            if not self._closed and not self._stop_flag:
                self._free_slots.append(slot)
                self._cond.notify_all()
        return batch

    def __iter__(self) -> AsyncCudaPrefetcher:
        return self

    def __next__(self):
        return self.next_batch()

    @property
    def pos(self) -> int:
        if isinstance(self._last_state, dict) and "pos" in self._last_state:
            return int(self._last_state["pos"])
        return int(self._stream.pos)

    @property
    def epoch(self) -> int:
        if isinstance(self._last_state, dict) and "epoch" in self._last_state:
            return int(self._last_state["epoch"])
        return int(self._stream.epoch)

    def state(self) -> dict | None:
        """返回严格对应「已消费的最后一个 batch」的游标状态。"""
        return copy.deepcopy(self._last_state)

    def state_dict(self) -> dict | None:
        """与 state() 等价的标准状态字典接口。"""
        return self.state()

    def load_state(self, s: dict) -> None:
        """恢复游标状态；若预取器仍在运行则丢弃旧预取缓冲并从新位置重启。"""
        was_closed = self._closed
        if not was_closed:
            self._stop_worker(rewind_generic=True)
        try:
            _restore_loader_state(self._stream, s)
            self._last_state = _snapshot_loader_state(self._stream)
        finally:
            if not was_closed:
                self._start_worker()

    def load_state_dict(self, s: dict) -> None:
        """与 load_state() 等价的标准状态字典恢复接口。"""
        self.load_state(s)

    def reset(self) -> None:
        """重置到区间起点并刷新预取队列。"""
        was_closed = self._closed
        if not was_closed:
            self._stop_worker(rewind_generic=True)
        try:
            self._stream.reset()
            self._last_state = _snapshot_loader_state(self._stream)
        finally:
            if not was_closed:
                self._start_worker()

    def seek(self, pos: int) -> None:
        """设定线性流位置并刷新预取队列。"""
        was_closed = self._closed
        if not was_closed:
            self._stop_worker(rewind_generic=True)
        try:
            self._stream.seek(pos)
            self._last_state = _snapshot_loader_state(self._stream)
        finally:
            if not was_closed:
                self._start_worker()

    def is_alive(self) -> bool:
        """后台预取线程是否仍在运行。"""
        return bool(self._thread is not None and self._thread.is_alive())

    def close(self) -> None:
        """优雅停止后台线程、同步异步拷贝、释放 mmap 句柄并确保游标不超前（幂等）。"""
        with self._cond:
            if self._closed:
                return
            self._closed = True
        self._stop_worker(rewind_generic=True)
        self._copy_stream = None

    def __enter__(self) -> AsyncCudaPrefetcher:
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass


# ---------------------------------------------------------------------------
# 评估批次
# ---------------------------------------------------------------------------

def take_eval_batches(stream, n_batches: int,
                      rows_per_batch: int) -> list[tuple[torch.Tensor, torch.Tensor]]:
    """从流区间开头顺序取 n 个批次（固定评估集）。

    会改变该流的内部位置；请由验证专用的流实例调用。
    """
    stream.reset()
    batches = []
    for _ in range(n_batches):
        batches.append(stream.next_batch(rows_per_batch))
    return batches


# ---------------------------------------------------------------------------
# DDP 分片 TokenStream（兼容纯文多卡零重叠读取）
# ---------------------------------------------------------------------------

class StridedTokenStream:
    """极小语料无法按连续区间切分时的 DDP 步进包装（保持单卡状态格式兼容）。"""

    def __init__(self, stream: TokenStream, *, rank: int, world_size: int) -> None:
        self._stream = stream
        self.rank = int(rank)
        self.world_size = int(world_size)
        self.row_len = stream.row_len
        self.sequence_len = stream.sequence_len
        self.device = stream.device
        self._batches_served = 0

    @property
    def pos(self) -> int:
        return self._stream.pos

    @property
    def epoch(self) -> int:
        return self._stream.epoch

    @property
    def multi_lane(self) -> bool:
        return self._stream.multi_lane

    @property
    def last_lane_continued(self) -> np.ndarray | None:
        return self._stream.last_lane_continued

    def set_multi_lane(self, enabled: bool) -> None:
        self._stream.set_multi_lane(enabled)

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

    def close(self) -> None:
        self._stream.close()

    def __enter__(self) -> StridedTokenStream:
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()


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
    multi_lane: bool = False,
) -> TokenStream | StridedTokenStream:
    """构造按 rank/world_size 分片的 TokenStream；单卡直接返回原生 TokenStream。"""
    rk = int(rank)
    ws = int(world_size)
    if ws < 1 or not (0 <= rk < ws):
        raise ValueError(f"非法 DDP 参数: rank={rank}, world_size={world_size}")
    base = TokenStream(
        files,
        sequence_len,
        device,
        start=start,
        stop=stop,
        multi_lane=multi_lane,
    )
    if ws <= 1:
        return base
    span = base._stop - base._start
    per_rank = span // ws
    if per_rank >= base.row_len:
        r_start_lin = base._start + rk * per_rank
        r_stop_lin = base._stop if rk == ws - 1 else (base._start + (rk + 1) * per_rank)
        r_start = _linear_to_file_pos(base._prefix, r_start_lin)
        r_stop = _linear_to_file_pos(base._prefix, r_stop_lin)
        base.close()
        return TokenStream(
            files,
            sequence_len,
            device,
            start=r_start,
            stop=r_stop,
            multi_lane=multi_lane,
        )
    return StridedTokenStream(base, rank=rk, world_size=ws)
