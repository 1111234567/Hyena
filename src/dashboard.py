"""训练控制台：本地 WebUI（标准库 http.server，零依赖）。

用法：
    python -m src.dashboard [--runs-dir runs] [--configs-dir configs] [--port 8901]

读取接口：
    GET /                              → webui/index.html
    GET /<静态文件>                     → webui/ 下静态文件
    GET /api/runs                      → run 列表 + 摘要（含状态分类）
    GET /api/run/<name>/metrics        → metrics.jsonl 解析数组
    GET /api/run/<name>/config         → 配置快照（推导后）
    GET /api/run/<name>/env            → 环境信息
    GET /api/run/<name>/intent         → 启动意图原文
    GET /api/run/<name>/samples        → 采样文件列表
    GET /api/run/<name>/samples/<file> → 采样文本
    GET /api/run/<name>/checkpoints    → 检查点列表（名称 / 步数 / 大小）
    GET /api/run/<name>/manual-log     → 手动采样日志尾部
    GET /api/run/<name>/log            → {"stdout": 尾部, "launch": 尾部}
    GET /api/configs                   → configs/ 列表
    GET /api/configs/<name>            → 意图配置原文
    GET /api/gpu                       → GPU 状态（nvidia-smi）
    GET /api/overview                  → 总览聚合（作业 + 资产 + 磁盘 + 阶段 + runs）
    GET /api/disk                      → 磁盘余量（项目盘 + 数据源盘）
    GET /api/sources                   → 数据源列表（含分片数/大小/格式/分桶）
    GET /api/sources/<name>/preview    → 数据源原文抽样预览（?limit=3&bucket=）
    GET /api/derived                   → 编码产物列表（含统计与状态）
    GET /api/derived/<name>            → 产物详情（分片清单 + 潜在引用）
    GET /api/tokenizers                → 词表列表（含指纹 / SuperBPE 属性 / 实时训练进度）
    GET /api/jobs                      → 作业聚合列表（含 alive 标记）
    GET /api/compare?runs=a,b,c        → 对比数据（序列 + 指标摘要 + 配置差异）
    GET /api/monitor                   → 资源监视（CPU/内存/每任务 IO 速率/磁盘域）
    GET /api/files?domain=&name=&path= → 文件域列目录（四资产域白名单）
    GET /api/queue                      → 训练队列（条目 + 繁忙标记）
    GET /api/resume-candidates         → 可续训 run 列表（有检查点 / 未跑满 / 非运行中）
    GET /api/stream                    → SSE 推送长流（per-客户端消息序列 + 流式 gzip）
    GET /api/activity                  → 作业活性快照（进程 / 自述 / 文件三源合并）

控制接口：
    POST /api/jobs                     → 提交训练（{config|intent, device?, max_steps?}；空闲立即启动，忙则排队）
    POST /api/stream/resync            → 流式推送缺口重发请求（{client, last}）
    POST /api/run/<name>/stop          → 停止（{"force": true} 时强制终止）
    POST /api/run/<name>/rerun         → 用 intent.json 原文重跑
    POST /api/run/<name>/resume        → 从最新检查点续训
    POST /api/run/<name>/sample        → 手动采样 / 评估（{eval?}）
    POST /api/run/<name>/generate      → 单次试跑推理（{prompt, max_new_tokens?, ...}）
    POST /api/run/<name>/generate_stream → NDJSON 流式试跑推理（start / token / done）
    DELETE /api/run/<name>/checkpoints/<file> → 删除检查点
    POST /api/configs/derive           → 校验并推导预览（body = 意图本体）
    PUT  /api/configs/<name>           → 保存意图配置（body = 意图本体）
    DELETE /api/run/<name>             → 删除 run（运行中拒绝）
    POST /api/sources                  → 登记数据源（{name, path}）
    DELETE /api/sources/<name>         → 移除登记（不碰文件）
    POST /api/activity/stop            → 按活性条目停止作业（{type, name}）
    POST /api/encode                   → 发起编码作业（{source, tokenizer, limit?, workers?, out?, pin?, segment_chars?, overwrite?}）
    POST /api/tok_train                → 发起 BPE/SuperBPE 词表训练（同 /api/jobs/tok_train）
    POST /api/jobs/tok_train           → 发起 BPE/SuperBPE 词表训练（{name, corpus, vocab_size?, max_chars?, superbpe_transition?, num_special?}）
    POST /api/tokenizers/<name>/inspect → 词表实时试切实验室（{text, dropout?}）
    POST /api/derived/<name>/stop      → 停止编码作业（强杀，pid 校验）
    POST /api/derived/<name>/verify    → 编码产物校验（结构 + token 统计 + 抽样 decode）
    POST /api/files/open               → 资源管理器打开（{domain, name, path?}）
    POST /api/files/delete             → 删除文件（{domain, name, path}；运行中拒绝）
    POST /api/queue/<id>/remove        → 移除队列条目
    POST /api/queue/reorder            → 队列重排（{ids}——等待条目的新顺序）
    POST /api/queue/pump               → 手动触发一次泵
    DELETE /api/derived/<name>         → 删除编码产物（运行中拒绝）
    DELETE /api/tokenizers/<name>      → 删除词表目录（运行中拒绝）
"""
from __future__ import annotations

import argparse
import gzip
import json
import math
import os
import queue
import re
import shutil
import socket
import subprocess
import threading
import time
from collections import OrderedDict
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, unquote

from . import activity, console_data, files, jobs
from .compare import build_comparison
from .config import ConfigError, config_to_dict, derive
from .monitor import MonitorSampler
from .queue import TrainingQueue
from .stream import GzipStream, PING_FRAME, StreamHub

PROJECT_ROOT = Path(__file__).resolve().parents[1]
WEBUI_DIR = PROJECT_ROOT / "webui"

# 试跑（生成）并发防呆：同步子进程耗时较长，本地单人工具同一时刻只允许一个
_GENERATE_STATE = {"lock": threading.Lock(), "busy": False}


class _ChunkedWriter:
    """HTTP/1.1 Transfer-Encoding: chunked 底层写封装（供 GzipStream 包裹）。

    解决 Windows loopback 下 HTTP/1.0 短流关连接作 EOF 偶发 WinError 10054 的问题。
    """

    def __init__(self, wfile):
        self._wfile = wfile
        self._closed = False

    def write(self, data: bytes) -> int:
        if not data:
            return 0
        self._wfile.write(f"{len(data):x}\r\n".encode("ascii"))
        self._wfile.write(data)
        self._wfile.write(b"\r\n")
        return len(data)

    def flush(self) -> None:
        self._wfile.flush()

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        self._wfile.write(b"0\r\n\r\n")
        self._wfile.flush()

CONTENT_TYPES = {
    ".html": "text/html; charset=utf-8",
    ".css": "text/css; charset=utf-8",
    ".js": "text/javascript; charset=utf-8",
    ".json": "application/json; charset=utf-8",
    ".svg": "image/svg+xml",
    ".png": "image/png",
    ".ico": "image/x-icon",
}

LIVE_WINDOW_S = 30.0          # 无终态事件时，心跳新鲜度窗口（秒）
LOG_TAIL_LINES = 400          # 日志接口返回的最大行数
MAX_BODY_BYTES = 2 * 1024 * 1024
MAX_INSPECT_CHARS = 8192      # 词表试切文本长度上限（防 DoS）


# ---------------------------------------------------------------------------
# 数据读取（纯函数，独立于 HTTP 层，便于测试）
# ---------------------------------------------------------------------------

def resolve_run_dir(runs_dir: Path, name: str) -> Path | None:
    """把 run 名解析为 runs_dir 内的目录；非法名或越界返回 None。"""
    if not name or name in (".", ".."):
        return None
    if any(c in name for c in ("/", "\\")):
        return None
    candidate = (runs_dir / name).resolve()
    try:
        candidate.relative_to(runs_dir.resolve())
    except ValueError:
        return None
    return candidate if candidate.is_dir() else None


def _read_json(path: Path):
    if not path.is_file():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError):
        return None


class _FileLRUCache:
    """按 (path, size, mtime_ns) 精确失效的轻量线程安全内存 LRU 缓存。

    以规范化路径为键，条目内记录 (size, mtime_ns) 版本戳：文件大小或
    mtime_ns 任意变化即自动失效并原地替换，避免同一文件历史版本挤占槽位。
    """

    def __init__(self, maxsize: int = 6):
        self.maxsize = int(maxsize)
        self._lock = threading.Lock()
        self._data: OrderedDict[str, tuple[int, int, object]] = OrderedDict()

    @staticmethod
    def _key(path: Path) -> str:
        try:
            return str(path.resolve())
        except OSError:
            return str(path)

    def get(self, path: Path, size: int, mtime_ns: int):
        key = self._key(path)
        with self._lock:
            entry = self._data.get(key)
            if entry is not None and entry[0] == size and entry[1] == mtime_ns:
                self._data.move_to_end(key)
                return entry[2]
        return None

    def put(self, path: Path, size: int, mtime_ns: int, value) -> None:
        key = self._key(path)
        with self._lock:
            self._data[key] = (size, mtime_ns, value)
            self._data.move_to_end(key)
            while len(self._data) > self.maxsize:
                self._data.popitem(last=False)

    def invalidate(self, path: Path) -> None:
        key = self._key(path)
        with self._lock:
            self._data.pop(key, None)

    def clear(self) -> None:
        with self._lock:
            self._data.clear()

    def __len__(self) -> int:
        with self._lock:
            return len(self._data)


_METRICS_CACHE_MAX = 6
_METRICS_EVENTS_CACHE = _FileLRUCache(maxsize=_METRICS_CACHE_MAX)
_METRICS_PAYLOAD_CACHE = _FileLRUCache(maxsize=_METRICS_CACHE_MAX)
_METRICS_GZIP_LEVEL = 2


def _parse_jsonl_text(text: str) -> list[dict]:
    """解析 JSONL 文本为 dict 列表（坏行与非 dict 行跳过）。

    正常文件（所有非空行均为 {...} 合法 JSON 对象）走单次 C 侧 json.loads
    快路径；命中坏行或非对象行时无缝回退逐行解析，语义与原逐行逻辑一致。
    """
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    if not lines:
        return []
    if all(ln[0] == "{" and ln[-1] == "}" for ln in lines):
        try:
            arr = json.loads("[" + ",".join(lines) + "]")
        except json.JSONDecodeError:
            arr = None
        if (isinstance(arr, list) and len(arr) == len(lines)
                and all(type(x) is dict for x in arr)):
            return arr
    out: list[dict] = []
    for line in lines:
        try:
            obj = json.loads(line)
        except json.JSONDecodeError:
            continue
        if isinstance(obj, dict):
            out.append(obj)
    return out


def _build_valid_jsonl_array_bytes(raw_slice: bytes) -> bytes:
    """将完整行 JSONL 字节切片校验并拼装为合法 JSON 数组字节（跳过坏行与非 dict）。

    相比解析为数十万 Python dict 再 json.dumps，省去完整重序列化与大量临时对象开销。
    """
    text = raw_slice.decode("utf-8", errors="replace")
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    if not lines:
        return b"[]"
    if all(ln[0] == "{" and ln[-1] == "}" for ln in lines):
        joined = "[" + ",".join(lines) + "]"
        try:
            arr = json.loads(joined)
        except json.JSONDecodeError:
            arr = None
        if (isinstance(arr, list) and len(arr) == len(lines)
                and all(type(x) is dict for x in arr)):
            return joined.encode("utf-8")
    valid: list[str] = []
    for line in lines:
        try:
            obj = json.loads(line)
        except json.JSONDecodeError:
            continue
        if isinstance(obj, dict):
            valid.append(line)
    return ("[" + ",".join(valid) + "]").encode("utf-8")


def read_metrics_http_payload(path: Path, *, reset: bool = False,
                              accept_gzip: bool = False) -> tuple[bytes, bool] | None:
    """构造并缓存 `/api/run/<name>/metrics` 全量 HTTP 响应体（bytes, is_gzip）。

    按 (path, size, mtime_ns) 精确命中内存 LRU；文件不存在或不可读返回 None。
    """
    try:
        st = path.stat()
    except OSError:
        return None
    entry = _METRICS_PAYLOAD_CACHE.get(path, st.st_size, st.st_mtime_ns)
    if entry is None:
        try:
            with open(path, "rb") as fh:
                st1 = os.fstat(fh.fileno())
                raw = fh.read()
                st2 = os.fstat(fh.fileno())
        except OSError:
            return None
        cut = raw.rfind(b"\n")
        if cut < 0:
            offset = 0
            events_json = b"[]"
        else:
            offset = cut + 1
            events_json = _build_valid_jsonl_array_bytes(raw[:offset])
        mtime_json = json.dumps(st2.st_mtime).encode("ascii")
        json_bytes = (
            b'{"events":' + events_json
            + b',"offset":' + str(offset).encode("ascii")
            + b',"mtime":' + mtime_json + b"}"
        )
        entry = {"json": json_bytes, "gzip": None}
        if (st1.st_size == st2.st_size == len(raw)
                and st1.st_mtime_ns == st2.st_mtime_ns):
            _METRICS_PAYLOAD_CACHE.put(path, st2.st_size, st2.st_mtime_ns, entry)
    if reset:
        reset_json = b'{"reset":true,' + entry["json"][1:]
        if accept_gzip:
            return gzip.compress(reset_json, compresslevel=_METRICS_GZIP_LEVEL), True
        return reset_json, False
    if accept_gzip:
        gz = entry["gzip"]
        if gz is None:
            gz = gzip.compress(entry["json"], compresslevel=_METRICS_GZIP_LEVEL)
            entry["gzip"] = gz
        return gz, True
    return entry["json"], False


def read_metrics(run_dir: Path) -> list[dict]:
    """解析 metrics.jsonl；容忍坏行（训练进行中可能读到半行）；带 (path, size, mtime_ns) LRU。"""
    path = run_dir / "metrics.jsonl"
    try:
        st = path.stat()
    except OSError:
        return []
    if not path.is_file():
        return []
    cached = _METRICS_EVENTS_CACHE.get(path, st.st_size, st.st_mtime_ns)
    if cached is not None:
        return list(cached)
    try:
        with open(path, "rb") as fh:
            st1 = os.fstat(fh.fileno())
            raw = fh.read()
            st2 = os.fstat(fh.fileno())
    except OSError:
        return []
    out = _parse_jsonl_text(raw.decode("utf-8", errors="replace"))
    if (st1.st_size == st2.st_size == len(raw)
            and st1.st_mtime_ns == st2.st_mtime_ns):
        _METRICS_EVENTS_CACHE.put(path, st2.st_size, st2.st_mtime_ns, out)
    return list(out)


# ---------------------------------------------------------------------------
# 增量读取（统计缓存与明细增量共用同一原语；成本与文件历史大小解耦）
# ---------------------------------------------------------------------------

_METRICS_STATS: dict[str, dict] = {}
_METRICS_STATS_LOCK = threading.Lock()
_STATS_HEAD_BYTES = 256       # 重写检测的首部采样字节数


def read_jsonl_range(path: Path, start_byte: int,
                     max_bytes: int | None = None) -> tuple[list[dict], int]:
    """从 start_byte 读 JSONL；只消费到最后一个换行（半行留待下轮）。

    max_bytes 限制单次读取的字节上限（分段读取用）；None = 读到 EOF。
    段内无完整行（超长行）时继续扩读，保证至少消费一行或到 EOF。

    返回 (events, end_byte)——end_byte 为「最后完整行」的字节边界（不是文件
    大小）；起点处若没有完整行（尚在半行中），返回空列表、end_byte 不变。
    坏行跳过。
    """
    try:
        size = path.stat().st_size
    except OSError:
        return [], start_byte
    if start_byte > size:
        return [], start_byte
    try:
        with open(path, "rb") as fh:
            fh.seek(start_byte)
            raw = fh.read() if max_bytes is None else fh.read(max_bytes)
            if max_bytes is not None and b"\n" not in raw:
                # 段内无完整行（超长行）：继续扩读（上限 8x 保护）
                budget = max_bytes * 8
                while raw and budget > 0:
                    chunk = fh.read(min(max_bytes, budget))
                    if not chunk:
                        break
                    raw += chunk
                    budget -= len(chunk)
                    if b"\n" in raw:
                        break
    except OSError:
        return [], start_byte
    cut = raw.rfind(b"\n")
    if cut < 0:
        return [], start_byte
    end_byte = start_byte + cut + 1
    out = _parse_jsonl_text(raw[:cut + 1].decode("utf-8", errors="replace"))
    return out, end_byte


def _stats_empty() -> dict:
    """空统计（增量缓存条目）。"""
    return {"offset": 0, "mtime": None, "head": None,
            "n_steps": 0, "train_time_s": 0.0, "n_samples": 0,
            "last_step": None, "last_eval": None, "last_gen": None}


def _stats_accumulate(stats: dict, events: list[dict]) -> None:
    """把新增事件累计进统计（step / eval / sample / 代际事件）。"""
    for e in events:
        ev = e.get("event")
        if ev == "step":
            stats["n_steps"] += 1
            dt = e.get("dt_s")
            if isinstance(dt, (int, float)) and not isinstance(dt, bool):
                stats["train_time_s"] += float(dt)
            stats["last_step"] = e
        elif ev == "eval":
            stats["last_eval"] = e
        elif ev == "sample":
            stats["n_samples"] += 1
        elif ev in ("exit", "resume", "extend"):
            stats["last_gen"] = e


def _read_head(path: Path, limit: int = _STATS_HEAD_BYTES) -> bytes | None:
    """文件首部采样（重写检测用）；不可读返回 None。

    limit 为采样字节数（默认 256）——比较方用「已消费区前缀」定长采样，
    使追加场景下首部字节稳定（小文件全文采样曾导致追加误判重写——已修）。
    """
    try:
        with open(path, "rb") as fh:
            return fh.read(limit)
    except OSError:
        return None


def metrics_stats(run_dir: Path) -> dict:
    """run 的 metrics 统计（增量解析；文件增长只读新增段）。

    重置判据（任一命中即全量重算）：文件大小回退（截断）；首部字节变化
    （重写）；大小不变但 mtime 变化（等长重写）。正常追加只解析新增段。
    """
    path = run_dir / "metrics.jsonl"
    with _METRICS_STATS_LOCK:
        try:
            st = path.stat()
        except OSError:
            return _stats_empty()
        cache = _METRICS_STATS.get(str(path))
        if cache is None:
            cache = _stats_empty()
            _METRICS_STATS[str(path)] = cache
        prev_off = cache["offset"]
        head = (_read_head(path, min(prev_off, _STATS_HEAD_BYTES))
                if prev_off > 0 else None)
        prev_head = cache["head"]
        changed = False
        if head is not None and prev_head is not None:
            k = min(len(head), len(prev_head))
            changed = prev_head[:k] != head[:k]        # 已消费区前缀被改（重写嫌疑）
        if (prev_off > st.st_size
                or changed
                or (st.st_size == prev_off and prev_off > 0
                    and cache["mtime"] is not None
                    and abs(st.st_mtime - cache["mtime"]) > 1e-6)):
            cache.clear()
            cache.update(_stats_empty())
        if st.st_size > cache["offset"]:
            events, end_off = read_jsonl_range(path, cache["offset"])
            _stats_accumulate(cache, events)
            cache["offset"] = end_off
        new_off = cache["offset"]
        cache["head"] = (_read_head(path, min(new_off, _STATS_HEAD_BYTES))
                          if new_off > 0 else None)     # 消费进度内前缀（下轮比较基准）
        cache["mtime"] = st.st_mtime
        return dict(cache)


def last_step_no_from_stats(stats: dict) -> int | None:
    """统计中最后一条 step 事件的步数。"""
    last = stats.get("last_step")
    if isinstance(last, dict):
        s = last.get("step")
        return s if isinstance(s, int) else None
    return None


def terminal_status_from_stats(stats: dict) -> str | None:
    """统计 → 终态词（与 terminal_status 全量扫描同语义）。

    增量维护的 last_gen 即「从尾部看到的第一条代际事件」：exit → 该代终结
    （按 reason 归类）；resume / extend → 新代开始且未终结（None）。
    """
    gen = stats.get("last_gen")
    if not isinstance(gen, dict):
        return None
    if gen.get("event") == "exit":
        reason = gen.get("reason")
        return reason if reason in ("done", "stopped", "error", "health_abort") else "ended"
    return None


def list_checkpoints(run_dir: Path) -> list[dict]:
    """检查点列表（按文件名升序）：文件名 / 步数 / 大小 / 修改时间。"""
    ckpt_dir = run_dir / "checkpoints"
    entries = []
    try:
        with os.scandir(ckpt_dir) as it:
            for e in it:
                if e.name.startswith("step_") and e.name.endswith(".pt"):
                    try:
                        st = e.stat()
                    except OSError:
                        continue
                    m = re.match(r"step_(\d+)\.pt$", e.name)
                    entries.append({"name": e.name,
                                    "step": int(m.group(1)) if m else None,
                                    "size": st.st_size, "mtime": st.st_mtime})
    except OSError:
        return []
    entries.sort(key=lambda item: item["name"])
    return entries


def read_file_tail(path: Path, max_bytes: int = 16384) -> str:
    """读文件尾部（手动日志等）；不存在或不可读返回空串。"""
    if not path.is_file():
        return ""
    try:
        size = path.stat().st_size
        with path.open("rb") as fh:
            if size > max_bytes:
                fh.seek(size - max_bytes)
            return fh.read().decode("utf-8", errors="replace")
    except OSError:
        return ""


def queue_run_status(runs_dir: Path, run_name: str | None) -> str | None:
    """队列用：run 的当前状态词（job.json pid 存活 + 终态事件；不扫进程表）。

    - pid 存活（job.json，~毫秒级）→ running；
    - 无存活进程：有终态事件 → done / stopped / error / ended；
    - 无终态事件 → 步数达标补判 done；否则活动时间兜底（新鲜→running / 陈旧→ended）。
    """
    if not run_name:
        return None
    run_dir = resolve_run_dir(runs_dir, run_name)
    if run_dir is None:
        return None
    if jobs.run_process_alive(run_dir):
        return "running"
    stats = metrics_stats(run_dir)
    st = terminal_status_from_stats(stats)
    if st is not None:
        return "error" if st == "health_abort" else st
    has_trace = any(p.is_file() for p in
                    (run_dir / "metrics.jsonl", run_dir / "job.json",
                     run_dir / "intent.json"))
    if not has_trace:
        return "empty"
    total = target_steps(run_dir)
    last = last_step_no_from_stats(stats)
    if isinstance(total, int) and isinstance(last, int) and last >= total:
        return "done"
    if (time.time() - _latest_mtime(run_dir)) < LIVE_WINDOW_S:
        return "running"
    return "ended"


def run_terminal_status(runs_dir: Path, run_name: str | None) -> str | None:
    """run 的终态词（仅读文件；无终态记录 / 不可读 → None）——供队列退出事件用。"""
    if not run_name:
        return None
    run_dir = resolve_run_dir(runs_dir, run_name)
    if run_dir is None:
        return None
    st = terminal_status_from_stats(metrics_stats(run_dir))
    return "error" if st == "health_abort" else st


def classify_status(run_dir: Path, stats: dict, *,
                    active_job: dict | None = None) -> str:
    """状态分类：running / done / stopped / error / ended / empty（stats＝增量统计）。

    - 进程在（active_job）→ running；
    - 有终态事件（exit）→ 按 reason 归类；
    - 无终态事件：步数达目标补判 done；否则按活动时间判 running / ended。
      活动时间取统一定义（_latest_mtime）——启动空窗期（metrics / job 尚未
      写出）取目录 mtime 判 running。
    """
    if active_job is not None:
        return "running"
    st = terminal_status_from_stats(stats)
    if st is not None:
        return st
    has_trace = any(p.is_file() for p in
                    (run_dir / "metrics.jsonl", run_dir / "job.json",
                     run_dir / "intent.json"))
    if not has_trace:
        return "empty"
    last_activity = _latest_mtime(run_dir)
    total = target_steps(run_dir)
    last = last_step_no_from_stats(stats)
    if isinstance(total, int) and isinstance(last, int) and last >= total:
        return "done"
    if (time.time() - last_activity) < LIVE_WINDOW_S:
        return "running"
    return "ended"


def target_steps(run_dir: Path) -> int | None:
    """目标步数：job.json 的 --max-steps 优先，否则配置快照的 train.num_steps。"""
    info = jobs.read_job_info(run_dir)
    argv = info.get("argv")
    if isinstance(argv, list):
        for i, a in enumerate(argv):
            if a == "--max-steps" and i + 1 < len(argv):
                try:
                    n = int(argv[i + 1])
                except (TypeError, ValueError):
                    return None
                return n if n > 0 else None
    cfg = _read_json(run_dir / "config.json")
    if isinstance(cfg, dict):
        t = cfg.get("train")
        if isinstance(t, dict) and isinstance(t.get("num_steps"), int):
            return t["num_steps"]
    return None


def resume_target_steps(run_dir: Path) -> int | None:
    """续训目标步数：以 intent.json 推导为准（训练计划可演化——延长）；
    不可读时回退配置快照。"""
    try:
        return derive(_read_json(run_dir / "intent.json")).train.num_steps
    except Exception:      # noqa: BLE001（intent 不可读 / 缺字段时退回快照）
        config = _read_json(run_dir / "config.json") or {}
        t = (config.get("train") or {}).get("num_steps")
        return t if isinstance(t, int) else None


def _latest_mtime(run_dir: Path) -> float:
    """run 目录内活动时间（metrics / job 取新；缺省目录 mtime）。"""
    mtimes = [p.stat().st_mtime for p in
              (run_dir / "metrics.jsonl", run_dir / "job.json") if p.is_file()]
    return max(mtimes) if mtimes else run_dir.stat().st_mtime


def summarize_run(run_dir: Path, *, active_job: dict | None = None) -> dict:
    """摘要：状态分类 / 最后一步 / 最后评估 / 累计耗时；活跃时含实时字段。

    统计取自增量缓存（metrics_stats）——成本与 metrics 历史大小解耦。
    """
    stats = metrics_stats(run_dir)
    last_step = stats["last_step"] or {}
    last_eval = stats["last_eval"] or {}
    out = {
        "name": run_dir.name,
        "mtime": _latest_mtime(run_dir),
        "status": classify_status(run_dir, stats, active_job=active_job),
        "steps": last_step.get("step"),
        "loss": last_step.get("loss"),
        "bpb": last_eval.get("val_bpb"),
        "train_time_s": round(stats["train_time_s"], 1),
        "n_steps": stats["n_steps"],
        "n_samples": stats["n_samples"],
        "active": active_job is not None,
        "progress": None,
        "eta_seconds": None,
    }
    done = last_step.get("step")
    total = target_steps(run_dir)
    if isinstance(done, int) and isinstance(total, int) and total > 0:
        out["progress"] = {"done": done, "total": total,
                           "fraction": min(1.0, done / total)}
    if active_job is not None:
        out["pid"] = active_job.get("pid")
        out["external"] = bool(active_job.get("external"))
        out["workers"] = active_job.get("workers")
        out["eta_seconds"] = active_job.get("eta_seconds")
        if isinstance(active_job.get("progress"), dict):
            out["progress"] = active_job["progress"]
        m = active_job.get("metrics")
        if isinstance(m, dict):
            if isinstance(m.get("tok_per_sec"), (int, float)):
                out["tok_per_sec"] = m["tok_per_sec"]
            if isinstance(m.get("loss"), (int, float)):
                out["loss"] = m["loss"]
            if isinstance(m.get("bpb"), (int, float)):
                out["bpb"] = m["bpb"]
    return out


def list_runs(runs_dir: Path, *, active_by_run: dict[str, dict] | None = None) -> list[dict]:
    if not runs_dir.is_dir():
        return []
    active_map = active_by_run or {}
    runs = [summarize_run(p, active_job=active_map.get(p.name))
            for p in runs_dir.iterdir() if p.is_dir()]
    runs.sort(key=lambda r: r["mtime"], reverse=True)
    return runs

def list_samples(run_dir: Path) -> list[str]:
    d = run_dir / "samples"
    try:
        with os.scandir(d) as it:
            return sorted(e.name for e in it
                          if e.name.endswith(".txt") and e.is_file())
    except OSError:
        return []


def read_sample_text(run_dir: Path, fname: str) -> str | None:
    if not fname or any(c in fname for c in ("/", "\\")):
        return None
    samples_dir = (run_dir / "samples").resolve()
    path = (samples_dir / fname).resolve()
    try:
        path.relative_to(samples_dir)
    except ValueError:
        return None
    if not path.is_file():
        return None
    return path.read_text(encoding="utf-8", errors="replace")


_LOG_TAIL_BYTES = 262144       # 日志尾部读取窗口（字节）


def read_log_tail(run_dir: Path, tail: int = LOG_TAIL_LINES) -> dict:
    """读取 stdout.log / launch.log 的尾部文本（只读文件尾部窗口，不读全文）。"""
    out: dict[str, str] = {}
    for key, fname in (("stdout", "stdout.log"), ("launch", "launch.log")):
        path = run_dir / fname
        out[key] = ""
        try:
            size = path.stat().st_size
        except OSError:
            continue
        try:
            with path.open("rb") as fh:
                if size > _LOG_TAIL_BYTES:
                    fh.seek(size - _LOG_TAIL_BYTES)
                raw = fh.read()
        except OSError:
            continue
        lines = raw.decode("utf-8", errors="replace").splitlines()
        if size > _LOG_TAIL_BYTES and lines:
            lines = lines[1:]              # 首行可能从中间截断
        out[key] = "\n".join(lines[-tail:])
    return out


# ---------------------------------------------------------------------------
# GPU 状态
# ---------------------------------------------------------------------------

_GPU_CACHE: dict = {"t": 0.0, "data": None}
GPU_CACHE_TTL_S = 3.0
_NVIDIA_SMI_FALLBACKS = (
    Path(r"C:\Windows\System32\nvidia-smi.exe"),
    Path(r"C:\Program Files\NVIDIA Corporation\NVSMI\nvidia-smi.exe"),
)


def _find_nvidia_smi() -> str:
    """定位 nvidia-smi 可执行文件（PATH 优先，再探测 Windows 常见安装路径）。"""
    found = shutil.which("nvidia-smi")
    if found:
        return found
    for candidate in _NVIDIA_SMI_FALLBACKS:
        if Path(candidate).is_file():
            return str(candidate)
    return "nvidia-smi"


def _parse_gpu_int(raw: str) -> int:
    val = float(raw)
    if not math.isfinite(val):
        raise ValueError(f"non-finite gpu metric: {raw!r}")
    return int(round(val))


def read_gpu_status() -> dict:
    """nvidia-smi 查询 GPU 状态（3 秒进程内缓存；不可用时返回 available=False）。"""
    now = time.time()
    cached = _GPU_CACHE["data"]
    if cached is not None and now - _GPU_CACHE["t"] < GPU_CACHE_TTL_S:
        return cached
    data: dict = {"available": False, "gpus": []}
    try:
        proc = subprocess.run(
            [_find_nvidia_smi(),
             "--query-gpu=name,utilization.gpu,memory.used,memory.total,temperature.gpu",
             "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=3)
        if proc.returncode == 0:
            gpus = []
            for line in proc.stdout.strip().splitlines():
                parts = [p.strip() for p in line.split(",")]
                if len(parts) == 5:
                    gpus.append({
                        "name": parts[0],
                        "util": _parse_gpu_int(parts[1]),
                        "mem_used": _parse_gpu_int(parts[2]),
                        "mem_total": _parse_gpu_int(parts[3]),
                        "temp": _parse_gpu_int(parts[4]),
                    })
            data = {"available": bool(gpus), "gpus": gpus}
    except (OSError, subprocess.TimeoutExpired, ValueError, OverflowError):
        data = {"available": False, "gpus": []}
    _GPU_CACHE["t"] = now
    _GPU_CACHE["data"] = data
    return data


_CHECKPOINT_FILE_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*\.pt$")


def resolve_generate_checkpoint(raw: str | None,
                                run_dir: Path | None = None) -> str | None:
    """校验并规范化试跑的 checkpoint 参数（相对 run_dir 的 checkpoints/<file>.pt）。

    - None 或空白字符串 → None（缺省取最新检查点）；
    - 裸文件名（如 step_003200.pt）→ 自动补全为 checkpoints/step_003200.pt；
    - checkpoints/<file>.pt → 规范化为正斜杠形式；
    - 严格拦截 .. / 绝对路径 / 盘符 / 越界子目录 / 非 .pt 文件名（抛 ValueError）。
    """
    if raw is None:
        return None
    if not isinstance(raw, str):
        raise ValueError("checkpoint 必须是字符串或省略")
    s = raw.strip()
    if not s:
        return None
    if "\x00" in s or ":" in s or s.startswith(("/", "\\")):
        raise ValueError("checkpoint 路径非法（禁止绝对路径、盘符或空字符）")
    parts = s.replace("\\", "/").split("/")
    if any(p in ("", ".", "..") for p in parts):
        raise ValueError("checkpoint 路径非法（禁止 .. 或非法路径段）")
    if len(parts) == 1:
        fname = parts[0]
    elif len(parts) == 2 and parts[0] == "checkpoints":
        fname = parts[1]
    else:
        raise ValueError("checkpoint 必须位于 checkpoints/ 目录下")
    if not _CHECKPOINT_FILE_RE.fullmatch(fname):
        raise ValueError("checkpoint 文件名非法（仅允许 checkpoints/<名称>.pt）")
    if run_dir is not None:
        ckpt_root = (run_dir / "checkpoints").resolve()
        candidate = (ckpt_root / fname).resolve()
        try:
            candidate.relative_to(ckpt_root)
        except ValueError as exc:
            raise ValueError("checkpoint 路径越界") from exc
    return f"checkpoints/{fname}"


def _terminate_proc(proc, *, wait_timeout: float = 2.0,
                    kill_timeout: float = 5.0) -> None:
    """安全终止并回收子进程（terminate → 短等 → 必要时 kill + wait）。"""
    poll = getattr(proc, "poll", None)
    already_done = callable(poll) and poll() is not None
    if not already_done:
        terminate = getattr(proc, "terminate", None)
        if callable(terminate):
            try:
                terminate()
            except OSError:
                pass
        try:
            proc.wait(timeout=wait_timeout)
        except subprocess.TimeoutExpired:
            kill = getattr(proc, "kill", None)
            if callable(kill):
                try:
                    kill()
                except OSError:
                    pass
            try:
                proc.wait(timeout=kill_timeout)
            except (OSError, subprocess.TimeoutExpired):
                pass
        except OSError:
            pass
    else:
        try:
            proc.wait(timeout=wait_timeout)
        except (OSError, subprocess.TimeoutExpired):
            pass


# ---------------------------------------------------------------------------
# 配置库（configs/）
# ---------------------------------------------------------------------------

def resolve_config_path(configs_dir: Path, name: str) -> Path | None:
    """把配置名解析为 configs_dir 内的 <name>.json；非法名返回 None。"""
    if not name or name in (".", ".."):
        return None
    if any(c in name for c in '\\/:*?"<>|'):
        return None
    return configs_dir / f"{name}.json"


def _is_training_config_json(path: Path) -> bool:
    """判断 JSON 是否为合法训练配置（顶层 dict 且包含 'model' 与 'train' 字典键）。"""
    try:
        obj = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError, ValueError):
        return False
    return (
        isinstance(obj, dict)
        and isinstance(obj.get("model"), dict)
        and isinstance(obj.get("train"), dict)
    )


def list_configs(configs_dir: Path) -> list[dict]:
    if not configs_dir.is_dir():
        return []
    items: list[dict] = []
    for p in sorted(configs_dir.glob("*.json")):
        if not _is_training_config_json(p):
            continue
        try:
            mtime = p.stat().st_mtime
        except OSError:
            continue
        items.append({"name": p.stem, "mtime": mtime})
    return items


# ---------------------------------------------------------------------------
# 推送组装（REST 端点与推送循环共用；单一来源）
# ---------------------------------------------------------------------------

def overview_payload(*, runs_dir: Path, data_dir: Path, tokenizer_dir: Path,
                     console_dir: Path, snapshot: dict | None = None) -> dict:
    """总览聚合：活跃作业 + 资产统计 + 磁盘 + 阶段 + 最近训练。"""
    snap = snapshot if snapshot is not None else activity.snapshot(
        runs_dir=runs_dir, derived_dir=data_dir / "derived",
        tokenizer_dir=tokenizer_dir)
    jobs_list = jobs.list_jobs(runs_dir=runs_dir,
                               derived_dir=data_dir / "derived",
                               tokenizer_dir=tokenizer_dir)
    sources = [console_data.describe_source(s)
               for s in console_data.load_sources(console_dir)]
    derived = console_data.scan_derived(
        data_dir / "derived", jobs_list=jobs_list,
        active_encode={j["name"]: j for j in snap["jobs"]
                       if j["type"] == "encode" and j.get("name")})
    active_tok = {j["name"]: j for j in snap["jobs"]
                  if j["type"] == "tok_train" and j.get("name")}
    tokenizers = console_data.scan_tokenizers(tokenizer_dir,
                                              active_tok_train=active_tok)
    runs = list_runs(runs_dir, active_by_run=snap.get("by_run") or {})
    disk_paths = [PROJECT_ROOT] + [s["path"] for s in sources]
    stages = console_data.stages_overview(
        tokenizers=tokenizers, derived=derived, n_runs=len(runs),
        jobs_list=snap["jobs"])
    return {
        "jobs": snap["jobs"],
        "sources": sources,
        "derived": derived,
        "tokenizers": tokenizers,
        "disk": console_data.disk_usage(disk_paths),
        "stages": stages,
        "runs": runs[:12],
        "n_runs": len(runs),
    }


def monitor_payload(monitor, *, runs_dir: Path, data_dir: Path,
                    tokenizer_dir: Path, console_dir: Path,
                    snapshot: dict | None = None) -> dict:
    """资源监视采样：CPU / 内存 / 每任务 IO 速率 / 磁盘域。"""
    snap = snapshot if snapshot is not None else activity.snapshot(
        runs_dir=runs_dir, derived_dir=data_dir / "derived",
        tokenizer_dir=tokenizer_dir)
    tasks = [{"type": j.get("type"), "name": j.get("name"),
              "pids": j.get("pids") or []} for j in snap.get("jobs") or []]
    source_paths: list[Path] = []
    for s in console_data.load_sources(console_dir):
        raw = s.get("path")
        if raw:
            source_paths.append(Path(raw))
    return monitor.sample(tasks, data_source_paths=source_paths)


def queue_payload(queue, runs_dir: Path) -> dict:
    """训练队列（条目 + 繁忙标记）。"""
    if queue is None:
        return {"items": [], "busy": False}
    busy = jobs.any_active_training(runs_dir)
    return {"items": queue.load(), "busy": busy}


def _assemble_run_low(run_dir: Path) -> dict:
    """run 详情低频件（推送 run-files 帧）：检查点 / 采样 / 文件 / 手动日志。"""
    return {
        "checkpoints": list_checkpoints(run_dir),
        "samples": list_samples(run_dir),
        "files": files.list_dir(run_dir),
        "manualLog": read_file_tail(run_dir / "samples" / "manual.log"),
    }


# HTTP 层
# ---------------------------------------------------------------------------

class DashboardHandler(BaseHTTPRequestHandler):
    runs_dir: Path        # 由 serve() 注入（测试可覆盖）
    configs_dir: Path
    data_dir: Path = PROJECT_ROOT / "data"
    tokenizer_dir: Path = PROJECT_ROOT / "assets" / "tokenizer"
    console_dir: Path = PROJECT_ROOT / "console"
    monitor: MonitorSampler | None = None    # 由 serve() 装配（跨请求保持差分状态）
    queue: TrainingQueue | None = None       # 由 serve() 装配（队列与泵线程）
    hub: StreamHub | None = None             # 由 serve() 装配（SSE 推送流）
    server_version = "ModelTrainingConsole/0.6"

    # ---- 工具 ----

    def _send_preencoded(self, body: bytes, status: int = 200,
                         content_type: str = "application/json; charset=utf-8",
                         *, gzipped: bool = False) -> None:
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        if gzipped:
            self.send_header("Content-Encoding", "gzip")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def _send_bytes(self, body: bytes, status: int = 200,
                    content_type: str = "application/octet-stream") -> None:
        """统一编码出口：按 Accept-Encoding 协商 gzip（不按大小 / 类型区分）。"""
        accept = self.headers.get("Accept-Encoding", "") if self.headers else ""
        use_gzip = "gzip" in accept
        if use_gzip:
            body = gzip.compress(body, compresslevel=6)
        self._send_preencoded(body, status, content_type, gzipped=use_gzip)

    def _send_json(self, obj, status: int = 200) -> None:
        body = json.dumps(obj, ensure_ascii=False).encode("utf-8")
        self._send_bytes(body, status, "application/json; charset=utf-8")

    def _send_text(self, text: str, status: int = 200) -> None:
        self._send_bytes(text.encode("utf-8"), status, "text/plain; charset=utf-8")

    def _send_file(self, path: Path) -> None:
        if not path.is_file():
            return self._send_json({"error": "not found"}, 404)
        ctype = CONTENT_TYPES.get(path.suffix.lower(), "application/octet-stream")
        self._send_bytes(path.read_bytes(), 200, ctype)

    def _read_body_json(self) -> tuple[dict | None, bool]:
        """读取并解析请求体；返回（对象或 None, 是否提供了请求体）。"""
        try:
            length = int(self.headers.get("Content-Length") or 0)
        except ValueError:
            return None, True
        if length <= 0:
            return None, False
        if length > MAX_BODY_BYTES:
            return None, True
        raw = self.rfile.read(length)
        try:
            obj = json.loads(raw.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError):
            return None, True
        return (obj if isinstance(obj, dict) else None), True

    # ---- HTTP 方法 ----

    def do_GET(self) -> None:  # noqa: N802（BaseHTTPRequestHandler 约定命名）
        raw = self.path.split("?", 1)
        path = unquote(raw[0])
        query = parse_qs(raw[1]) if len(raw) > 1 else {}
        try:
            self._route("GET", path, None, False, query=query)
        except Exception as exc:  # 服务端兜底：不让异常打断连接
            self._send_json({"error": str(exc)}, 500)

    def do_POST(self) -> None:  # noqa: N802
        path = unquote(self.path.split("?", 1)[0])
        body, present = self._read_body_json()
        try:
            self._route("POST", path, body, present)
        except Exception as exc:
            self._send_json({"error": str(exc)}, 500)
        finally:
            self._wake_hub()

    def do_PUT(self) -> None:  # noqa: N802
        path = unquote(self.path.split("?", 1)[0])
        body, present = self._read_body_json()
        try:
            self._route("PUT", path, body, present)
        except Exception as exc:
            self._send_json({"error": str(exc)}, 500)
        finally:
            self._wake_hub()

    def do_DELETE(self) -> None:  # noqa: N802
        path = unquote(self.path.split("?", 1)[0])
        try:
            self._route("DELETE", path, None, False)
        except Exception as exc:
            self._send_json({"error": str(exc)}, 500)
        finally:
            self._wake_hub()

    def _wake_hub(self) -> None:
        """写动作后唤醒推送观察循环（立即跑一轮；未装配 hub 时静默跳过）。"""
        hub = type(self).hub
        if hub is not None:
            hub.wake()

    # ---- 路由 ----

    def _route(self, method: str, path: str, body: dict | None,
               body_present: bool, query: dict | None = None) -> None:
        if method == "GET" and path == "/":
            return self._send_file(WEBUI_DIR / "index.html")
        if path.startswith("/api/"):
            return self._route_api(method, path, body, body_present, query=query or {})
        if method == "GET":
            return self._serve_static(path)
        self._send_json({"error": "not found"}, 404)

    def _serve_static(self, path: str) -> None:
        rel = path.lstrip("/")
        target = (WEBUI_DIR / rel).resolve()
        try:
            target.relative_to(WEBUI_DIR.resolve())
        except ValueError:
            return self._send_json({"error": "forbidden"}, 403)
        self._send_file(target)

    def _route_api(self, method: str, path: str, body: dict | None,
                   body_present: bool, *, query: dict | None = None) -> None:
        parts = [p for p in path.split("/") if p]        # ["api", ...]
        if method == "GET":
            if parts == ["api", "stream"]:
                return self._get_stream()
            if parts == ["api", "activity"]:
                return self._get_activity()
            if parts == ["api", "compare"]:
                return self._get_compare(query or {})
            if parts == ["api", "monitor"]:
                return self._get_monitor()
            if parts == ["api", "files"]:
                return self._get_files(query or {})
            if parts == ["api", "queue"]:
                return self._get_queue()
            if parts == ["api", "resume-candidates"]:
                return self._get_resume_candidates()
            if parts == ["api", "runs"]:
                return self._send_json(self._list_runs())
            if parts == ["api", "gpu"]:
                return self._send_json(read_gpu_status())
            if parts == ["api", "configs"]:
                return self._send_json(list_configs(self.configs_dir))
            if len(parts) == 3 and parts[1] == "configs":
                return self._get_config(parts[2])
            if len(parts) >= 3 and parts[1] == "run":
                return self._get_run(parts[2], parts[3:], query or {})
            if parts == ["api", "overview"]:
                return self._get_overview()
            if parts == ["api", "disk"]:
                return self._get_disk()
            if parts == ["api", "sources"]:
                return self._get_sources()
            if len(parts) == 4 and parts[1] == "sources" and parts[3] == "preview":
                return self._get_source_preview(parts[2], query or {})
            if parts == ["api", "derived"]:
                return self._get_derived()
            if len(parts) == 3 and parts[1] == "derived":
                return self._get_derived_detail(parts[2])
            if parts == ["api", "tokenizers"]:
                return self._get_tokenizers()
            if parts == ["api", "jobs"]:
                return self._get_jobs()
        elif method == "POST":
            if parts == ["api", "jobs"]:
                return self._post_jobs(body)
            if parts == ["api", "configs", "derive"]:
                return self._post_derive(body)
            if parts == ["api", "stream", "resync"]:
                return self._post_stream_resync(body)
            if len(parts) == 4 and parts[1] == "run" and parts[3] == "stop":
                return self._post_stop(parts[2], body, body_present)
            if len(parts) == 4 and parts[1] == "run" and parts[3] == "rerun":
                return self._post_rerun(parts[2])
            if len(parts) == 4 and parts[1] == "run" and parts[3] == "resume":
                return self._post_resume(parts[2])
            if len(parts) == 4 and parts[1] == "run" and parts[3] == "sample":
                return self._post_sample(parts[2], body)
            if len(parts) == 4 and parts[1] == "run" and parts[3] == "generate":
                return self._post_generate(parts[2], body)
            if len(parts) == 4 and parts[1] == "run" and parts[3] == "generate_stream":
                return self._post_generate_stream(parts[2], body)
            if parts == ["api", "sources"]:
                return self._post_sources(body)
            if parts == ["api", "activity", "stop"]:
                return self._post_activity_stop(body)
            if parts == ["api", "encode"]:
                return self._post_encode(body)
            if parts == ["api", "tok_train"] or parts == ["api", "jobs", "tok_train"]:
                return self._post_tok_train(body)
            if len(parts) == 4 and parts[1] == "tokenizers" and parts[3] == "inspect":
                return self._post_tokenizer_inspect(parts[2], body)
            if parts == ["api", "files", "open"]:
                return self._post_files_open(body)
            if parts == ["api", "files", "delete"]:
                return self._post_files_delete(body)
            if len(parts) == 4 and parts[1] == "queue" and parts[3] == "remove":
                return self._post_queue_remove(parts[2])
            if parts == ["api", "queue", "reorder"]:
                return self._post_queue_reorder(body)
            if parts == ["api", "queue", "pump"]:
                return self._post_queue_pump()
            if len(parts) == 4 and parts[1] == "derived" and parts[3] == "stop":
                return self._post_derived_stop(parts[2])
            if len(parts) == 4 and parts[1] == "derived" and parts[3] == "verify":
                return self._post_derived_verify(parts[2])
        elif method == "PUT":
            if len(parts) == 3 and parts[1] == "configs":
                return self._put_config(parts[2], body)
        elif method == "DELETE":
            if len(parts) == 3 and parts[1] == "run":
                return self._delete_run(parts[2])
            if len(parts) == 3 and parts[1] == "sources":
                return self._delete_source(parts[2])
            if len(parts) == 3 and parts[1] == "derived":
                return self._delete_derived(parts[2])
            if len(parts) == 5 and parts[1] == "run" and parts[3] == "checkpoints":
                return self._delete_checkpoint(parts[2], parts[4])
            if len(parts) == 3 and parts[1] == "tokenizers":
                return self._delete_tokenizer(parts[2])
        self._send_json({"error": "not found"}, 404)

    # ---- GET 子路由 ----

    def _get_config(self, name: str) -> None:
        path = resolve_config_path(self.configs_dir, name)
        if path is None or not path.is_file():
            return self._send_json({"error": "no such config"}, 404)
        obj = _read_json(path)
        if obj is None:
            return self._send_json({"error": "配置文件不是合法 JSON"}, 400)
        self._send_json(obj)

    def _get_run(self, name: str, subs: list[str], query: dict | None = None) -> None:
        run_dir = resolve_run_dir(self.runs_dir, name)
        if run_dir is None:
            return self._send_json({"error": "no such run"}, 404)
        sub = subs[0] if subs else ""
        if sub == "metrics":
            return self._get_run_metrics(run_dir, query or {})
        if sub == "config":
            return self._send_json(_read_json(run_dir / "config.json") or {})
        if sub == "env":
            return self._send_json(_read_json(run_dir / "env.json") or {})
        if sub == "intent":
            return self._send_json(_read_json(run_dir / "intent.json") or {})
        if sub == "log":
            return self._send_json(read_log_tail(run_dir))
        if sub == "samples":
            if len(subs) >= 2:
                text = read_sample_text(run_dir, subs[1])
                if text is None:
                    return self._send_json({"error": "no such sample"}, 404)
                return self._send_text(text)
            return self._send_json(list_samples(run_dir))
        if sub == "checkpoints":
            return self._send_json(list_checkpoints(run_dir))
        if sub == "manual-log":
            return self._send_text(
                read_file_tail(run_dir / "samples" / "manual.log") or "（暂无手动采样日志）")
        self._send_json({"error": "not found"}, 404)

    def _get_run_metrics(self, run_dir: Path, query: dict) -> None:
        """metrics 接口：无参 = 全量包裹；?since=<offset>&mtime=<m> = 增量。

        返回 {events, offset, mtime}；offset 为「最后完整行」的字节边界。
        重置场景（文件回退 / 改写 / 等长重写）返回 {reset: true, events: 全量}。
        全量路径命中按 (path, size, mtime_ns) 精确失效的轻量内存 LRU 缓存。
        """
        path = run_dir / "metrics.jsonl"
        try:
            st = path.stat()
        except OSError:
            return self._send_json({"events": [], "offset": 0, "mtime": None})
        accept = self.headers.get("Accept-Encoding", "") if self.headers else ""
        use_gzip = "gzip" in accept
        since_raw = (query.get("since") or [None])[0]
        if since_raw is None:
            res = read_metrics_http_payload(path, reset=False, accept_gzip=use_gzip)
            if res is None:
                return self._send_json({"events": [], "offset": 0, "mtime": None})
            body, gzipped = res
            return self._send_preencoded(body, 200, "application/json; charset=utf-8",
                                         gzipped=gzipped)
        try:
            since = int(since_raw)
        except (TypeError, ValueError):
            return self._send_json({"error": "since 必须是整数（字节偏移）"}, 400)
        reset = st.st_size < since
        if not reset and since > 0 and st.st_size == since:
            mtime_raw = (query.get("mtime") or [None])[0]
            if mtime_raw is not None:
                try:
                    if abs(st.st_mtime - float(mtime_raw)) > 1e-6:
                        reset = True
                except (TypeError, ValueError):
                    pass
        if reset:
            res = read_metrics_http_payload(path, reset=True, accept_gzip=use_gzip)
            if res is None:
                return self._send_json({"reset": True, "events": [],
                                        "offset": 0, "mtime": None})
            body, gzipped = res
            return self._send_preencoded(body, 200, "application/json; charset=utf-8",
                                         gzipped=gzipped)
        if since == 0:
            res = read_metrics_http_payload(path, reset=False, accept_gzip=use_gzip)
            if res is None:
                return self._send_json({"events": [], "offset": 0, "mtime": None})
            body, gzipped = res
            return self._send_preencoded(body, 200, "application/json; charset=utf-8",
                                         gzipped=gzipped)
        events, offset = read_jsonl_range(path, since)
        return self._send_json({"events": events, "offset": offset,
                                "mtime": st.st_mtime})

    # ---- 控制子路由 ----

    def _post_jobs(self, body: dict | None) -> None:
        """提交训练：{config|intent, device?, max_steps?}（唯一的发起入口）。

        提交 = 入队 + 立即尝试启动（空闲时当场启动；忙则排队、空闲自动衔接）；
        返回的 item 为提交条目最新状态（running → 已启动；queued → 已排队）。
        """
        if body is None:
            return self._send_json({"error": "请求体必须是 JSON 对象"}, 400)
        try:
            if "intent" in body:
                intent = body["intent"]
                if not isinstance(intent, dict):
                    return self._send_json({"error": "intent 必须是 JSON 对象"}, 400)
            elif "config" in body:
                path = resolve_config_path(self.configs_dir, str(body["config"]))
                if path is None or not path.is_file():
                    return self._send_json({"error": "配置不存在"}, 404)
                intent = _read_json(path)
                if intent is None:
                    return self._send_json({"error": "配置文件不是合法 JSON"}, 400)
            else:
                return self._send_json({"error": "需要 config 或 intent 字段"}, 400)
            try:
                derive(intent)
            except ConfigError as exc:
                return self._send_json({"error": str(exc)}, 400)
            device = str(body.get("device", "auto"))
            if device not in ("auto", "cpu", "cuda"):
                return self._send_json({"error": "device 仅支持 auto / cpu / cuda"}, 400)
            max_steps = body.get("max_steps")
            if max_steps is not None and (isinstance(max_steps, bool)
                                          or not isinstance(max_steps, int) or max_steps < 1):
                return self._send_json({"error": "max_steps 必须是 >= 1 的整数"}, 400)
            return self._submit({"kind": "train",
                                 "name": str(intent.get("name") or "unnamed"),
                                 "intent": intent, "device": device,
                                 "max_steps": max_steps})
        except OSError as exc:
            return self._send_json({"error": f"提交失败：{exc}"}, 500)

    def _submit(self, task: dict) -> None:
        """提交训练任务（唯一路径）：入队 + 立即尝试启动；返回条目最新状态。

        空闲 → 当场启动（item.status="running"）；忙 → 排队（"queued"）；
        启动失败 → "failed"（item.error 含原因）。
        """
        if self.queue is None:
            return self._send_json({"error": "队列未初始化"}, 500)
        item = self.queue.add(**task)
        self.queue.pump_once()
        item = next((i for i in self.queue.load() if i.get("id") == item["id"]),
                    item)
        return self._send_json({"item": item}, 201)

    def _post_stop(self, name: str, body: dict | None, body_present: bool) -> None:
        run_dir = resolve_run_dir(self.runs_dir, name)
        if run_dir is None:
            return self._send_json({"error": "no such run"}, 404)
        if body_present and body is None:
            return self._send_json({"error": "请求体必须是合法 JSON 对象"}, 400)
        if body and body.get("force"):
            snap = self._snapshot()
            act = (snap.get("by_run") or {}).get(name)
            if act is not None:
                # 进程发现路径：从进程树根终止（覆盖 venv 启动器与 worker）
                result = jobs.kill_pid_tree(act.get("root_pid") or act.get("pid"),
                                            act.get("started_at"))
            else:
                result = jobs.force_kill(run_dir)
            if not result.get("ok"):
                return self._send_json({"ok": False, "error": result.get("error")}, 409)
            return self._send_json({"ok": True, "mode": "force"})
        jobs.request_stop(run_dir)
        return self._send_json({"ok": True, "mode": "graceful"})

    def _post_rerun(self, name: str) -> None:
        """重跑：以该 run 的 intent.json 为内容提交一个训练任务（同一队列路径）。"""
        run_dir = resolve_run_dir(self.runs_dir, name)
        if run_dir is None:
            return self._send_json({"error": "no such run"}, 404)
        intent = _read_json(run_dir / "intent.json")
        if intent is None:
            return self._send_json({"error": "该 run 没有 intent.json（无法重跑）"}, 400)
        try:
            derive(intent)
        except ConfigError as exc:
            return self._send_json({"error": str(exc)}, 400)
        return self._submit({"kind": "train",
                             "name": str(intent.get("name") or "unnamed"),
                             "intent": intent})

    def _post_derive(self, body: dict | None) -> None:
        if body is None:
            return self._send_json({"error": "请求体必须是 JSON 对象"}, 400)
        try:
            cfg = derive(body)
        except ConfigError as exc:
            return self._send_json({"ok": False, "error": str(exc)}, 400)
        return self._send_json({"ok": True, "derived": config_to_dict(cfg)})

    def _put_config(self, name: str, body: dict | None) -> None:
        path = resolve_config_path(self.configs_dir, name)
        if path is None:
            return self._send_json({"error": "非法的配置名"}, 400)
        if body is None:
            return self._send_json({"error": "请求体必须是 JSON 对象（意图本体）"}, 400)
        try:
            derive(body)
        except ConfigError as exc:
            return self._send_json({"error": str(exc)}, 400)
        self.configs_dir.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(body, ensure_ascii=False, indent=2) + "\n",
                        encoding="utf-8")
        return self._send_json({"ok": True, "name": name})

    def _post_resume(self, name: str) -> None:
        """续训：校验（非运行中 / 有检查点 / 未跑满 / 无重复在队）后提交续训任务。"""
        run_dir = resolve_run_dir(self.runs_dir, name)
        if run_dir is None:
            return self._send_json({"error": "no such run"}, 404)
        if queue_run_status(self.runs_dir, name) == "running":
            return self._send_json({"error": "该 run 正在运行中"}, 409)
        ckpts = list_checkpoints(run_dir)
        if not ckpts:
            return self._send_json({"error": "该 run 没有检查点"}, 400)
        num_steps = resume_target_steps(run_dir)
        last = next((c["step"] for c in reversed(ckpts) if c["step"] is not None), None)
        if isinstance(num_steps, int) and last is not None and last >= num_steps:
            return self._send_json(
                {"error": f"已跑满（{last}/{num_steps} 步），无需续训"}, 409)
        if self.queue is not None and any(
                i.get("kind") == "resume" and i.get("run") == name
                and i.get("status") in ("queued", "running")
                for i in self.queue.load()):
            return self._send_json({"error": "该 run 的续训任务已在队列中"}, 409)
        return self._submit({"kind": "resume", "name": name, "run": name})

    def _parse_generate_body(self, body: dict | None,
                             run_dir: Path | None = None):
        """试跑参数校验（同步 / 流式两个端点共用）。

        校验失败时已发送错误响应并返回 None；成功返回
        (prompt, max_new_tokens, temperature, top_k, checkpoint)。
        """
        if body is None:
            self._send_json({"error": "请求体必须是 JSON 对象"}, 400)
            return None
        prompt = body.get("prompt")
        if not isinstance(prompt, str) or not prompt.strip():
            self._send_json({"error": "prompt 必填（非空字符串）"}, 400)
            return None
        mn = body.get("max_new_tokens", 120)
        if isinstance(mn, bool) or not isinstance(mn, int) or not 1 <= mn <= 2000:
            self._send_json({"error": "max_new_tokens 必须是 [1, 2000] 的整数"}, 400)
            return None
        temp = body.get("temperature", 0.8)
        if (isinstance(temp, bool) or not isinstance(temp, (int, float))
                or not 0.0 <= float(temp) <= 5.0):
            self._send_json({"error": "temperature 必须在 [0, 5] 范围内"}, 400)
            return None
        tk = body.get("top_k", 50)
        if isinstance(tk, bool) or not isinstance(tk, int) or tk < 1:
            self._send_json({"error": "top_k 必须是 >= 1 的整数"}, 400)
            return None
        try:
            ck = resolve_generate_checkpoint(body.get("checkpoint"), run_dir)
        except ValueError as exc:
            self._send_json({"error": str(exc)}, 400)
            return None
        return prompt, mn, float(temp), tk, ck

    def _generate_cmd(self, run_dir: Path, prompt: str, mn: int, temp: float,
                      tk: int, ck: str | None, *, stream: bool) -> list[str]:
        cmd = [jobs.default_python(PROJECT_ROOT), "-m", "src.generate",
               "--run-dir", str(run_dir), "--prompt", prompt,
               "--max-new-tokens", str(mn),
               "--temperature", str(temp),
               "--top-k", str(tk)]
        norm_ck = resolve_generate_checkpoint(ck, run_dir)
        if norm_ck:
            cmd += ["--checkpoint", norm_ck]
        if stream:
            cmd += ["--stream"]
        return cmd

    def _post_generate(self, name: str, body: dict | None) -> None:
        """简易推理：对提示词续写生成（同步子进程；本机单人工具）。

        body：{prompt, max_new_tokens?, temperature?, top_k?, checkpoint?}。
        生成需加载模型（首次约几秒），无 KV 缓存时逐 token 重算——小模型
        试跑足够；训练运行时共享 GPU（并发由 _GENERATE_STATE 防呆）。
        """
        run_dir = resolve_run_dir(self.runs_dir, name)
        if run_dir is None:
            return self._send_json({"error": "no such run"}, 404)
        args = self._parse_generate_body(body, run_dir)
        if args is None:
            return
        prompt, mn, temp, tk, ck = args

        with _GENERATE_STATE["lock"]:
            if _GENERATE_STATE["busy"]:
                return self._send_json(
                    {"error": "已有生成任务在进行，请等它完成"}, 409)
            _GENERATE_STATE["busy"] = True
        try:
            cmd = self._generate_cmd(run_dir, prompt, mn, temp, tk, ck, stream=False)
            try:
                proc = subprocess.run(cmd, capture_output=True, text=True,
                                      encoding="utf-8", errors="replace",
                                      timeout=300, cwd=str(PROJECT_ROOT))
            except subprocess.TimeoutExpired:
                return self._send_json({"error": "生成超时（超过 300 秒）"}, 504)
            if proc.returncode != 0:
                tail = [ln for ln in (proc.stderr or "").strip().splitlines()
                        if ln.strip()][-3:]
                return self._send_json(
                    {"error": "生成失败：" + " / ".join(tail)}, 500)
            payload = None
            for line in reversed((proc.stdout or "").splitlines()):
                line = line.strip()
                if not line:
                    continue
                try:
                    payload = json.loads(line)
                    break
                except json.JSONDecodeError:
                    continue
            if not isinstance(payload, dict):
                return self._send_json({"error": "生成结果解析失败"}, 500)
            return self._send_json({"ok": True, **payload})
        finally:
            with _GENERATE_STATE["lock"]:
                _GENERATE_STATE["busy"] = False

    def _post_generate_stream(self, name: str, body: dict | None) -> None:
        """试跑（流式）：把子进程的 NDJSON 事件逐行转发给客户端。

        仅当前实例走 HTTP/1.1 + Transfer-Encoding: chunked + Connection: close，
        由显式 0\\r\\n\\r\\n 终结符标明 EOF（兼容 gzip / fetch / urllib，避免 Windows
        loopback 短流以关连接作 EOF 触发 WinError 10054）。
        子进程启动失败 / 中途失败时以 error 事件收尾（头已发出，无法改状态码）。
        客户端断连或异常退出时，在释放 _GENERATE_STATE['busy'] 前安全终止并回收子进程。
        """
        run_dir = resolve_run_dir(self.runs_dir, name)
        if run_dir is None:
            return self._send_json({"error": "no such run"}, 404)
        args = self._parse_generate_body(body, run_dir)
        if args is None:
            return
        prompt, mn, temp, tk, ck = args

        with _GENERATE_STATE["lock"]:
            if _GENERATE_STATE["busy"]:
                return self._send_json(
                    {"error": "已有生成任务在进行，请等它完成"}, 409)
            _GENERATE_STATE["busy"] = True
        chunked = None
        writer = None
        proc = None
        reaped = False
        try:
            use_gzip = "gzip" in (self.headers.get("Accept-Encoding") or "")
            self.protocol_version = "HTTP/1.1"
            self.close_connection = True
            self.send_response(200)
            self.send_header("Content-Type", "application/x-ndjson; charset=utf-8")
            self.send_header("Transfer-Encoding", "chunked")
            self.send_header("Connection", "close")
            if use_gzip:
                self.send_header("Content-Encoding", "gzip")
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            chunked = _ChunkedWriter(self.wfile)
            writer = GzipStream(chunked, use_gzip)

            def send_event(obj: dict) -> None:
                line = json.dumps(obj, ensure_ascii=False, separators=(",", ":"))
                writer.write((line + "\n").encode("utf-8"))

            cmd = self._generate_cmd(run_dir, prompt, mn, temp, tk, ck, stream=True)
            try:
                proc = subprocess.Popen(cmd, stdout=subprocess.PIPE,
                                        stderr=subprocess.PIPE, text=True,
                                        encoding="utf-8", errors="replace",
                                        cwd=str(PROJECT_ROOT))
            except OSError as exc:
                send_event({"event": "error",
                            "message": f"无法启动生成进程：{exc}"})
                return
            for line in proc.stdout:
                line = line.strip()
                if not line:
                    continue
                # 原样转发子进程的事件行（它们本身就是 NDJSON）
                writer.write((line + "\n").encode("utf-8"))
            try:
                rc = proc.wait(timeout=30)
                reaped = True
            except subprocess.TimeoutExpired:
                send_event({"event": "error",
                            "message": "生成进程收尾超时，已终止"})
                return
            if rc != 0:
                tail = [ln for ln in proc.stderr.read().strip().splitlines()
                        if ln.strip()][-3:]
                send_event({"event": "error",
                            "message": "生成进程异常退出：" + " / ".join(tail)})
        except OSError:
            # 客户端断连（BrokenPipeError / ConnectionResetError 等）：在 finally 终止子进程
            pass
        finally:
            if proc is not None:
                if not reaped:
                    _terminate_proc(proc)
                for pipe in (getattr(proc, "stdout", None),
                             getattr(proc, "stderr", None)):
                    if pipe is not None:
                        try:
                            pipe.close()
                        except OSError:
                            pass
            if writer is not None:
                try:
                    writer.close()
                except OSError:
                    pass
            if chunked is not None:
                try:
                    chunked.close()
                except OSError:
                    pass
            with _GENERATE_STATE["lock"]:
                _GENERATE_STATE["busy"] = False

    def _post_sample(self, name: str, body: dict | None) -> None:
        """手动采样 / 评估：起子进程（src.sample；日志 → samples/manual.log）。"""
        run_dir = resolve_run_dir(self.runs_dir, name)
        if run_dir is None:
            return self._send_json({"error": "no such run"}, 404)
        eval_flag = bool((body or {}).get("eval"))
        try:
            jobs.start_sample(run_dir, eval=eval_flag)
        except ValueError as exc:
            return self._send_json({"error": str(exc)}, 400)
        return self._send_json({"ok": True, "eval": eval_flag}, 201)

    def _delete_checkpoint(self, name: str, fname: str) -> None:
        """删除单个检查点（运行中拒绝；文件名形态校验）。"""
        run_dir = resolve_run_dir(self.runs_dir, name)
        if run_dir is None:
            return self._send_json({"error": "no such run"}, 404)
        snap = self._snapshot()
        if (snap.get("by_run") or {}).get(name) is not None:
            return self._send_json({"error": "运行中不能删除检查点"}, 409)
        if not re.fullmatch(r"step_\d+\.pt", fname):
            return self._send_json({"error": "文件名非法"}, 400)
        path = run_dir / "checkpoints" / fname
        if not path.is_file():
            return self._send_json({"error": "no such checkpoint"}, 404)
        path.unlink()
        return self._send_json({"ok": True})

    def _delete_run(self, name: str) -> None:
        run_dir = resolve_run_dir(self.runs_dir, name)
        if run_dir is None:
            return self._send_json({"error": "no such run"}, 404)
        if queue_run_status(self.runs_dir, name) == "running":
            return self._send_json({"error": "运行中的 run 不能删除（请先停止）"}, 409)
        metrics_path = run_dir / "metrics.jsonl"
        shutil.rmtree(run_dir)
        _METRICS_EVENTS_CACHE.invalidate(metrics_path)
        _METRICS_PAYLOAD_CACHE.invalidate(metrics_path)
        return self._send_json({"ok": True})

    def _all_jobs(self) -> list[dict]:
        """作业聚合扫描（一次，供各接口复用）。"""
        return jobs.list_jobs(runs_dir=self.runs_dir,
                              derived_dir=self.data_dir / "derived",
                              tokenizer_dir=self.tokenizer_dir)

    def _snapshot(self) -> dict:
        """作业快照（三域 job.json 记录 + 毫秒级存活探测）。"""
        return activity.snapshot(runs_dir=self.runs_dir,
                                 derived_dir=self.data_dir / "derived",
                                 tokenizer_dir=self.tokenizer_dir)

    def _get_compare(self, query: dict) -> None:
        """对比数据：?runs=a,b,c。"""
        raw = (query.get("runs") or [""])[0]
        names: list[str] = []
        for name in raw.split(","):
            name = name.strip()
            if name and name not in names:
                names.append(name)
        if not names:
            return self._send_json({"error": "缺少 runs 参数（?runs=a,b,c）"}, 400)
        entries = []
        for name in names:
            run_dir = resolve_run_dir(self.runs_dir, name)
            if run_dir is None:
                return self._send_json({"error": f"no such run: {name}"}, 404)
            stdout_head = ""
            log_path = run_dir / "stdout.log"
            if log_path.is_file():
                try:
                    with log_path.open("r", encoding="utf-8", errors="replace") as fh:
                        stdout_head = fh.read(8192)
                except OSError:
                    stdout_head = ""
            entries.append({
                "name": name,
                "metrics": read_metrics(run_dir),
                "config": _read_json(run_dir / "config.json"),
                "stdout_head": stdout_head,
            })
        return self._send_json(build_comparison(entries))

    def _get_monitor(self) -> None:
        self._send_json(monitor_payload(
            self.monitor, runs_dir=self.runs_dir, data_dir=self.data_dir,
            tokenizer_dir=self.tokenizer_dir, console_dir=self.console_dir))

    def _list_runs(self) -> list[dict]:
        snap = self._snapshot()
        return list_runs(self.runs_dir, active_by_run=snap.get("by_run") or {})

    def _get_overview(self) -> None:
        self._send_json(overview_payload(
            runs_dir=self.runs_dir, data_dir=self.data_dir,
            tokenizer_dir=self.tokenizer_dir, console_dir=self.console_dir))

    def _get_disk(self) -> None:
        paths = [PROJECT_ROOT] + [s["path"]
                                 for s in console_data.load_sources(self.console_dir)]
        self._send_json(console_data.disk_usage(paths))

    def _get_sources(self) -> None:
        sources = [console_data.describe_source(s)
                   for s in console_data.load_sources(self.console_dir)]
        self._send_json(sources)

    def _get_source_preview(self, name: str, query: dict) -> None:
        """数据源原文抽样预览：?limit=3&bucket=<可选>。"""
        src = next((s for s in console_data.load_sources(self.console_dir)
                    if s["name"] == name), None)
        if src is None:
            return self._send_json({"error": f"数据源未登记：{name!r}"}, 404)
        raw_limit = (query.get("limit") or [None])[0]
        if raw_limit in (None, ""):
            limit = console_data.PREVIEW_DEFAULT_LIMIT
        else:
            try:
                limit = int(raw_limit)
            except (TypeError, ValueError):
                return self._send_json({"error": "limit 必须是整数"}, 400)
            if limit < 1:
                return self._send_json({"error": "limit 必须是 >= 1 的整数"}, 400)
            limit = min(limit, console_data.PREVIEW_MAX_LIMIT)
        bucket = ((query.get("bucket") or [""])[0] or "").strip() or None
        try:
            res = console_data.preview_source(src, limit=limit, bucket=bucket)
        except ValueError as exc:
            return self._send_json({"error": str(exc)}, 400)
        except FileNotFoundError as exc:
            return self._send_json({"error": str(exc)}, 404)
        return self._send_json(res)

    def _get_tokenizers(self) -> None:
        snap = self._snapshot()
        active_tok = {j["name"]: j for j in snap["jobs"]
                      if j["type"] == "tok_train" and j.get("name")}
        self._send_json(console_data.scan_tokenizers(
            self.tokenizer_dir, active_tok_train=active_tok))

    def _post_tokenizer_inspect(self, name: str, body: dict | None) -> None:
        """词表实时试切实验室：{text, dropout?}。"""
        tok_dir = console_data.resolve_child(self.tokenizer_dir, name)
        if tok_dir is None or not (tok_dir / "tokenizer.json").is_file():
            return self._send_json({"error": f"词表不存在或尚未就绪：{name!r}"}, 404)
        if body is None:
            return self._send_json({"error": "请求体必须是 JSON 对象"}, 400)
        text = body.get("text")
        if not isinstance(text, str):
            return self._send_json({"error": "text 必须是字符串"}, 400)
        if len(text) > MAX_INSPECT_CHARS:
            return self._send_json(
                {"error": f"text 长度超过上限（最多 {MAX_INSPECT_CHARS} 字符）"}, 400)
        raw_dropout = body.get("dropout", 0.0)
        if raw_dropout is None:
            raw_dropout = 0.0
        if (isinstance(raw_dropout, bool)
                or not isinstance(raw_dropout, (int, float))
                or not (0.0 <= float(raw_dropout) <= 0.5)):
            return self._send_json({"error": "dropout 必须在 [0.0, 0.5] 范围内"}, 400)
        try:
            res = console_data.inspect_tokenizer(
                tok_dir, name, text, dropout=float(raw_dropout))
        except (FileNotFoundError, ValueError, OSError, json.JSONDecodeError) as exc:
            return self._send_json({"error": str(exc)}, 400)
        return self._send_json(res)

    def _post_sources(self, body: dict | None) -> None:
        if body is None:
            return self._send_json({"error": "请求体必须是 JSON 对象"}, 400)
        try:
            s = console_data.add_source(self.console_dir,
                                        str(body.get("name") or ""),
                                        str(body.get("path") or ""))
        except ValueError as exc:
            return self._send_json({"error": str(exc)}, 400)
        return self._send_json({"ok": True, **s}, 201)

    def _delete_source(self, name: str) -> None:
        if not console_data.remove_source(self.console_dir, name):
            return self._send_json({"error": "no such source"}, 404)
        return self._send_json({"ok": True})

    def _get_derived(self) -> None:
        jobs_list = self._all_jobs()
        snap = self._snapshot()
        self._send_json(console_data.scan_derived(
            self.data_dir / "derived", jobs_list=jobs_list,
            active_encode={j["name"]: j for j in snap["jobs"]
                           if j["type"] == "encode" and j.get("name")}))

    def _get_derived_detail(self, name: str) -> None:
        detail = console_data.read_derived_detail(self.data_dir / "derived", name,
                                                  runs_dir=self.runs_dir)
        if detail is None:
            return self._send_json({"error": "no such derived"}, 404)
        self._send_json(detail)

    def _post_tok_train(self, body: dict | None) -> None:
        """启动词表训练：{name, corpus, vocab_size?, max_chars?,
        superbpe_transition?, num_special?}。

        name 为词表目录名（assets/tokenizer/<name>）；corpus 为单路径字符串或
        多路径数组（相对项目根或绝对路径）。词表训练为单次长跑（不支持续算）。
        """
        if body is None:
            return self._send_json({"error": "请求体必须是 JSON 对象"}, 400)
        name = str(body.get("name") or "").strip()
        if not name:
            return self._send_json({"error": "name 必填"}, 400)
        raw_corpus = body.get("corpus")
        if isinstance(raw_corpus, str):
            c = raw_corpus.strip()
            if not c:
                return self._send_json({"error": "corpus 必填"}, 400)
            p = Path(c)
            corpus_arg: Path | list[Path] = p if p.is_absolute() else PROJECT_ROOT / p
        elif isinstance(raw_corpus, list):
            if not raw_corpus:
                return self._send_json({"error": "corpus 列表不能为空"}, 400)
            paths: list[Path] = []
            for item in raw_corpus:
                if not isinstance(item, str) or not item.strip():
                    return self._send_json(
                        {"error": "corpus 列表元素必须是非空路径字符串"}, 400)
                p = Path(item.strip())
                paths.append(p if p.is_absolute() else PROJECT_ROOT / p)
            corpus_arg = paths
        else:
            return self._send_json({"error": "corpus 必填（路径字符串或路径数组）"}, 400)
        out_dir = console_data.resolve_new_child(self.tokenizer_dir, name)
        if out_dir is None:
            return self._send_json({"error": f"词表目录名非法：{name!r}"}, 400)
        try:
            out = jobs.start_tok_train(
                corpus=corpus_arg,
                out_dir=out_dir,
                vocab_size=body.get("vocab_size", 32768),
                max_chars=body.get("max_chars"),
                superbpe_transition=body.get("superbpe_transition", 0),
                num_special=body.get("num_special", 1),
            )
        except ValueError as exc:
            return self._send_json({"error": str(exc)}, 400)
        return self._send_json({"name": out.name, "dir": str(out)}, 201)

    def _post_encode(self, body: dict | None) -> None:
        """发起编码作业：{source, tokenizer, limit?, workers?, out?, pin?,
        segment_chars?, overwrite?}。"""
        if body is None:
            return self._send_json({"error": "请求体必须是 JSON 对象"}, 400)
        src_name = str(body.get("source") or "")
        source = next((s for s in console_data.load_sources(self.console_dir)
                       if s["name"] == src_name), None)
        if source is None:
            return self._send_json({"error": f"数据源未登记：{src_name!r}"}, 404)
        tok_name = str(body.get("tokenizer") or "")
        tok_dir = console_data.resolve_child(self.tokenizer_dir, tok_name)
        if tok_dir is None:
            return self._send_json({"error": f"词表不存在：{tok_name!r}"}, 404)
        infos = {t["name"]: t for t in console_data.scan_tokenizers(self.tokenizer_dir)}
        fp = (infos.get(tok_name) or {}).get("fingerprint") or tok_name
        out_name = str(body.get("out") or f"{src_name}-{fp}")
        out_dir = console_data.resolve_new_child(self.data_dir / "derived", out_name)
        if out_dir is None:
            return self._send_json({"error": f"输出目录名非法：{out_name!r}"}, 400)
        pin = body.get("pin", False)
        overwrite = body.get("overwrite", False)
        segment_chars = body.get("segment_chars")
        if not isinstance(pin, bool) or not isinstance(overwrite, bool):
            return self._send_json({"error": "pin / overwrite 必须是布尔值"}, 400)
        if segment_chars is not None and (
                isinstance(segment_chars, bool) or not isinstance(segment_chars, int)
                or segment_chars < 100000):
            return self._send_json(
                {"error": "segment_chars 必须是 >= 100000 的整数（或省略）"}, 400)
        snap = self._snapshot()
        if any(j["type"] == "encode" and j.get("name") == out_name
               for j in snap["jobs"]):
            return self._send_json({"error": f"该输出已有运行中的编码作业：{out_name}"}, 409)
        # 目录内近期有编码写入（可能存在外部编码进程）——防并发写同一分片
        if out_dir.is_dir():
            fresh = [f for f in out_dir.glob("*.tmp")
                     if time.time() - f.stat().st_mtime < 600]
            if fresh:
                return self._send_json(
                    {"error": "目标目录近期有编码写入（可能有编码进程在运行），请确认后再发起"}, 409)
        try:
            out = jobs.start_encode(source=source["path"], out_dir=out_dir,
                                    tokenizer_dir=tok_dir, limit=body.get("limit"),
                                    workers=body.get("workers", 8), pin=pin,
                                    segment_chars=segment_chars, overwrite=overwrite)
        except ValueError as exc:
            return self._send_json({"error": str(exc)}, 400)
        return self._send_json({"out": out.name, "dir": str(out)}, 201)

    def _domain_base(self, domain: str, name: str) -> Path | None:
        """四资产域 + 条目名 → 基目录（白名单）；未知域或条目不存在返回 None。"""
        if domain == "derived":
            return console_data.resolve_child(self.data_dir / "derived", name)
        if domain == "runs":
            return resolve_run_dir(self.runs_dir, name)
        if domain == "tokenizers":
            return console_data.resolve_child(self.tokenizer_dir, name)
        if domain == "sources":
            src = next((s for s in console_data.load_sources(self.console_dir)
                        if s.get("name") == name), None)
            if src is None:
                return None
            path = Path(str(src.get("path") or ""))
            return path if path.is_dir() else None
        return None

    def _get_files(self, query: dict) -> None:
        """文件域列目录：?domain=&name=&path=。"""
        domain = (query.get("domain") or [""])[0]
        name = (query.get("name") or [""])[0]
        rel = (query.get("path") or [""])[0]
        if not files.is_valid_domain(domain):
            return self._send_json({"error": f"未知文件域：{domain!r}"}, 400)
        base = self._domain_base(domain, name)
        if base is None:
            return self._send_json({"error": f"条目不存在：{name!r}"}, 404)
        result = files.list_dir(base, rel)
        if result is None:
            return self._send_json({"error": "目录不存在或路径非法"}, 404)
        result["domain"] = domain
        result["name"] = name
        return self._send_json(result)

    def _resolve_file_target(self, body: dict | None):
        """解析 files 请求的（base, target）；失败返回（None, None, 错误文本）。"""
        if body is None:
            return None, None, "请求体必须是 JSON 对象"
        domain = str(body.get("domain") or "")
        name = str(body.get("name") or "")
        rel = str(body.get("path") or "")
        if not files.is_valid_domain(domain):
            return None, None, f"未知文件域：{domain!r}"
        base = self._domain_base(domain, name)
        if base is None:
            return None, None, f"条目不存在：{name!r}"
        target = files.resolve_in_base(base, rel)
        if target is None:
            return None, None, "路径非法"
        return base, target, None

    def _post_files_open(self, body: dict | None) -> None:
        base, target, err = self._resolve_file_target(body)
        if err is not None:
            return self._send_json({"error": err}, 400)
        if not target.exists():
            return self._send_json({"error": "路径不存在"}, 404)
        files.open_in_explorer(target)
        return self._send_json({"ok": True})

    def _post_files_delete(self, body: dict | None) -> None:
        base, target, err = self._resolve_file_target(body)
        if err is not None:
            return self._send_json({"error": err}, 400)
        domain = str((body or {}).get("domain") or "")
        name = str((body or {}).get("name") or "")
        rel = str((body or {}).get("path") or "")
        snap = self._snapshot()
        active = snap.get("jobs") or []
        if domain == "runs" and (snap.get("by_run") or {}).get(name) is not None:
            return self._send_json({"error": "该 run 运行中，不能删除"}, 409)
        if domain == "derived" and (snap.get("by_encode") or {}).get(name) is not None:
            return self._send_json({"error": "该产物编码中，不能删除"}, 409)
        if domain == "tokenizers" and any(
                j.get("type") == "tok_train" and j.get("name") == name for j in active):
            return self._send_json({"error": "该词表训练中，不能删除"}, 409)
        if domain == "sources" and any(
                j.get("type") == "encode"
                and str((j.get("params") or {}).get("source") or "").lower().startswith(
                    str(base).lower())
                for j in active):
            return self._send_json({"error": "有编码作业正在使用该数据源，不能删除"}, 409)
        try:
            files.delete_file(base, rel)
        except ValueError as exc:
            return self._send_json({"error": str(exc)}, 400)
        return self._send_json({"ok": True})

    def _post_derived_verify(self, name: str) -> None:
        """编码产物校验：结构 + token 总量 + 抽样 decode 预览。"""
        d = console_data.resolve_child(self.data_dir / "derived", name)
        if d is None:
            return self._send_json({"error": "no such derived"}, 404)
        return self._send_json(
            console_data.verify_derived(d, tokenizer_dir=self.tokenizer_dir))

    def _post_derived_stop(self, name: str) -> None:
        d = console_data.resolve_child(self.data_dir / "derived", name)
        if d is None:
            return self._send_json({"error": "no such derived"}, 404)
        snap = self._snapshot()
        act = (snap.get("by_encode") or {}).get(name)
        if act is not None:
            result = jobs.kill_pid_tree(act.get("root_pid") or act.get("pid"),
                                        act.get("started_at"))
        else:
            result = jobs.force_kill(d)
        if not result.get("ok"):
            return self._send_json({"ok": False, "error": result.get("error")}, 409)
        return self._send_json({"ok": True})

    def _delete_tokenizer(self, name: str) -> None:
        """删除词表目录（运行中拒绝）。"""
        d = console_data.resolve_child(self.tokenizer_dir, name)
        if d is None or not d.is_dir():
            return self._send_json({"error": "no such tokenizer"}, 404)
        snap = self._snapshot()
        if any(j.get("type") == "tok_train" and j.get("name") == name
               for j in snap.get("jobs") or []):
            return self._send_json({"error": "该词表训练中，不能删除"}, 409)
        shutil.rmtree(d)
        return self._send_json({"ok": True})

    def _delete_derived(self, name: str) -> None:
        d = console_data.resolve_child(self.data_dir / "derived", name)
        if d is None:
            return self._send_json({"error": "no such derived"}, 404)
        snap = self._snapshot()
        if (snap.get("by_encode") or {}).get(name) is not None:
            return self._send_json(
                {"error": "该产物有运行中的作业，不能删除（请先停止）"}, 409)
        info = jobs.read_job_info(d)
        pid = info.get("pid")
        started = info.get("started_at")
        if (isinstance(pid, int) and not isinstance(pid, bool) and pid > 0
                and jobs.is_process_alive(
                    pid, started if isinstance(started, (int, float)) else None)):
            return self._send_json(
                {"error": "该产物有运行中的作业，不能删除（请先停止）"}, 409)
        try:
            shutil.rmtree(d)
        except OSError as exc:
            return self._send_json(
                {"error": f"目录内文件被占用，可能正在写入：{exc}"}, 409)
        return self._send_json({"ok": True})

    def _get_stream(self) -> None:
        """推送流（SSE 下行长流）：每客户端一条消息序列。

        连接参数：client（客户端标识——同页重连沿用以续传；缺省=匿名新会话）、
        last（已收最大消息 id——重连/续传对账）。

        本侧为发送循环：只消费本连接的消息队列、只写自己的 socket（心跳
        与 gzip 状态归本循环）；消息生成 / 编号 / 入队全在观察线程。
        HTTP/1.0：不设 Content-Length，响应体随连接关闭结束；心跳防静默死链。
        无推送中枢（未装配）时显式 503。
        """
        hub = type(self).hub
        if hub is None:
            return self._send_json({"error": "推送未启用"}, 503)
        raw = self.path.split("?", 1)
        query = parse_qs(raw[1]) if len(raw) > 1 else {}
        client_id = (query.get("client") or [None])[0] or None
        last_raw = (query.get("last") or [None])[0]
        try:
            last = int(last_raw) if last_raw not in (None, "") else None
        except (TypeError, ValueError):
            last = None
        cid, q = hub.connect(client_id, last)
        use_gzip = "gzip" in (self.headers.get("Accept-Encoding") or "")
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream; charset=utf-8")
        if use_gzip:
            self.send_header("Content-Encoding", "gzip")
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        writer = GzipStream(self.wfile, use_gzip)
        last_hb = time.time()
        try:
            while True:
                try:
                    item = q.get(timeout=1.0)
                except queue.Empty:
                    if time.time() - last_hb >= hub.heartbeat:
                        writer.write(PING_FRAME)
                        last_hb = time.time()
                    continue
                if item is None:
                    break                  # 关闭标记（替换 / 停机）：本循环退出
                writer.write(item)
                last_hb = time.time()
        except OSError:
            pass                           # 客户端断开 / 写失败：连接随之清理
        finally:
            hub.disconnect(cid, q)
            try:
                writer.close()
            except OSError:
                pass

    def _post_stream_resync(self, body: dict | None) -> None:
        """客户端报告缺口（跳号 / 落后）：服务端在下一条连接动作中重发缺口。"""
        hub = type(self).hub
        if hub is None:
            return self._send_json({"error": "推送未启用"}, 503)
        if body is None:
            return self._send_json({"error": "请求体必须是 JSON 对象"}, 400)
        client_id = str(body.get("client") or "")
        last = body.get("last")
        if (not client_id or isinstance(last, bool)
                or not isinstance(last, int) or last < 0):
            return self._send_json({"error": "需要 client 与 last（>=0 整数）"}, 400)
        ok = hub.request_resend(client_id, last)
        return self._send_json({"ok": True, "resend": ok})

    def _get_activity(self) -> None:
        self._send_json(self._snapshot())

    def _post_activity_stop(self, body: dict | None) -> None:
        """停止进程发现的作业（编码 / 词表训练；训练走 /api/run/<name>/stop）。"""
        if body is None:
            return self._send_json({"error": "请求体必须是 JSON 对象"}, 400)
        jtype = str(body.get("type") or "")
        name = str(body.get("name") or "")
        if jtype not in ("train", "encode", "tok_train") or not name:
            return self._send_json({"error": "需要 type 与 name 字段"}, 400)
        snap = self._snapshot()
        act = next((j for j in snap["jobs"]
                    if j["type"] == jtype and j["name"] == name), None)
        if act is None:
            return self._send_json({"ok": False, "error": "未发现该运行中的作业"}, 409)
        result = jobs.kill_pid_tree(act.get("root_pid") or act.get("pid"),
                                    act.get("started_at"))
        if not result.get("ok"):
            return self._send_json({"ok": False, "error": result.get("error")}, 409)
        return self._send_json({"ok": True})

    def _get_jobs(self) -> None:
        self._send_json(self._all_jobs())

    # ---- 队列 ----

    def _get_queue(self) -> None:
        self._send_json(queue_payload(self.queue, self.runs_dir))

    def _get_resume_candidates(self) -> None:
        """可续训 run 列表：有检查点、未跑满、非运行中（供统一入口「续训」选择）。"""
        snap = self._snapshot()
        running = snap.get("by_run") or {}
        out = []
        if self.runs_dir.is_dir():
            for d in self.runs_dir.iterdir():
                if not d.is_dir() or d.name in running:
                    continue
                ckpts = list_checkpoints(d)
                if not ckpts:
                    continue
                last = next((c["step"] for c in reversed(ckpts)
                             if c["step"] is not None), None)
                num_steps = resume_target_steps(d)
                if (isinstance(num_steps, int) and last is not None
                        and last >= num_steps):
                    continue
                out.append({"name": d.name, "last_step": last,
                            "total_steps": num_steps,
                            "checkpoints": len(ckpts),
                            "mtime": _latest_mtime(d)})
        out.sort(key=lambda x: x["mtime"] or 0, reverse=True)
        return self._send_json({"items": out})

    def _post_queue_remove(self, item_id: str) -> None:
        if self.queue is None or not self.queue.remove(item_id):
            return self._send_json({"error": "no such queue item"}, 404)
        return self._send_json({"ok": True})

    def _post_queue_reorder(self, body: dict | None) -> None:
        """队列重排：{ids: [...]}——ids 为等待条目的完整新顺序。"""
        if self.queue is None:
            return self._send_json({"error": "队列未初始化"}, 500)
        ids = (body or {}).get("ids")
        if (not isinstance(ids, list) or not ids
                or not all(isinstance(x, str) for x in ids)):
            return self._send_json({"error": "ids 必须是非空字符串数组"}, 400)
        try:
            self.queue.reorder(ids)
        except ValueError as exc:
            return self._send_json({"error": str(exc)}, 409)
        self.queue.pump_once()
        return self._send_json({"ok": True})

    def _post_queue_pump(self) -> None:
        if self.queue is None:
            return self._send_json({"error": "队列未初始化"}, 500)
        launched = self.queue.pump_once()
        return self._send_json({"launched": launched})

    # ---- 日志（精简） ----

    def log_message(self, fmt: str, *args) -> None:
        print(f"[{self.log_date_time_string()}] {fmt % args}")


# ---------------------------------------------------------------------------
# 启动
# ---------------------------------------------------------------------------

def _port_in_use(port: int) -> bool:
    """探测端口是否已被监听（Windows 下双实例可同时绑定同一端口，需主动防呆）。"""
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.settimeout(0.5)
        return s.connect_ex(("127.0.0.1", port)) == 0


def serve(runs_dir: Path, configs_dir: Path, port: int = 8901) -> None:
    if _port_in_use(port):
        raise SystemExit(f"端口 {port} 已被占用（控制台可能已在运行）；如需另起请换 --port")
    DashboardHandler.runs_dir = Path(runs_dir)
    DashboardHandler.configs_dir = Path(configs_dir)
    DashboardHandler.monitor = MonitorSampler(project_root=PROJECT_ROOT)
    queue = TrainingQueue(PROJECT_ROOT / "console" / "queue.json")

    def launch_task(item: dict):
        """按任务类型分派启动（train → 新 run；resume → 目标 run 续训）。

        经 spawn 注入点捕获进程句柄（Popen）——队列据此挂退出事件，
        进程结束瞬间衔接下一个任务。句柄缺失时（异常路径）返回 None。
        """
        holder: dict = {}

        def _spawn(cmd, *, cwd, log_path):
            proc = jobs.spawn_detached(cmd, cwd=cwd, log_path=log_path)
            holder["proc"] = proc
            return proc

        if (item.get("kind") or "train") == "resume":
            run_dir = resolve_run_dir(DashboardHandler.runs_dir,
                                      str(item.get("run") or ""))
            if run_dir is None:
                raise ValueError(f"run 不存在：{item.get('run')!r}")
            run_dir = jobs.start_resume(run_dir,
                                        device=item.get("device") or "auto",
                                        spawn=_spawn)
        else:
            run_dir = jobs.start_training(item.get("intent") or {},
                                          runs_dir=DashboardHandler.runs_dir,
                                          device=item.get("device") or "auto",
                                          max_steps=item.get("max_steps"),
                                          spawn=_spawn)
        return run_dir, holder.get("proc")

    queue.configure(
        active_getter=lambda: jobs.active_training_procs(DashboardHandler.runs_dir),
        launcher=launch_task,
        status_getter=lambda name: queue_run_status(DashboardHandler.runs_dir, name),
        terminal_getter=lambda name: run_terminal_status(DashboardHandler.runs_dir, name),
        waiter_factory=lambda pid, started_at: jobs.ProcessWaiter(pid, started_at),
    )
    queue.start()
    DashboardHandler.queue = queue

    # ---- 推送装配（SSE 下行流：组装器 + 增量源 + 观察循环）----
    p_runs = DashboardHandler.runs_dir
    p_data = DashboardHandler.data_dir
    p_tok = DashboardHandler.tokenizer_dir
    p_console = DashboardHandler.console_dir

    snap_memo: dict = {}

    def _snapshot_memo() -> dict:
        """同轮共享一份作业快照（短窗复用；activity / runs / monitor 同源）。"""
        now = time.time()
        if "v" in snap_memo and now - snap_memo.get("t", 0.0) <= 0.5:
            return snap_memo["v"]
        snap = activity.snapshot(runs_dir=p_runs, derived_dir=p_data / "derived",
                                 tokenizer_dir=p_tok)
        snap_memo["v"], snap_memo["t"] = snap, now
        return snap

    def assemble_operational() -> dict:
        snap = _snapshot_memo()
        return {"activity": snap,
                "runs": list_runs(p_runs, active_by_run=snap.get("by_run") or {})}

    def assemble_queue() -> dict:
        return {"queue": queue_payload(queue, p_runs)}

    def assemble_resources() -> dict:
        return {"monitor": monitor_payload(
                    DashboardHandler.monitor, runs_dir=p_runs, data_dir=p_data,
                    tokenizer_dir=p_tok, console_dir=p_console,
                    snapshot=_snapshot_memo()),
                "gpu": read_gpu_status()}

    def assemble_overview() -> dict:
        return {"overview": overview_payload(
            runs_dir=p_runs, data_dir=p_data, tokenizer_dir=p_tok,
            console_dir=p_console, snapshot=_snapshot_memo())}

    hub = StreamHub(assemblers=[
        (1.0, assemble_operational),
        (1.0, assemble_queue),
        (2.0, assemble_resources),
        (5.0, assemble_overview),
    ], tick=0.5, heartbeat=15.0,
        read_jsonl_range=read_jsonl_range,
        read_head=_read_head,
        read_log_tail=read_log_tail,
        read_json=_read_json,
        resolve_run=lambda name: resolve_run_dir(p_runs, name),
        assemble_low=_assemble_run_low,
        running_runs=lambda: (_snapshot_memo().get("by_run") or {}),
        read_sample_text=read_sample_text,
    )
    hub.start()
    DashboardHandler.hub = hub

    httpd = ThreadingHTTPServer(("127.0.0.1", port), DashboardHandler)
    httpd.daemon_threads = True
    print(f"控制台: http://127.0.0.1:{port}  (runs: {runs_dir} / configs: {configs_dir})")
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        print("\n控制台: 停止")
    finally:
        hub.stop()
        queue.stop()
        httpd.server_close()


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description="训练控制台")
    parser.add_argument("--runs-dir", default=str(PROJECT_ROOT / "runs"))
    parser.add_argument("--configs-dir", default=str(PROJECT_ROOT / "configs"))
    parser.add_argument("--port", type=int, default=8901)
    args = parser.parse_args(argv)
    serve(Path(args.runs_dir), Path(args.configs_dir), args.port)


if __name__ == "__main__":
    main()
