# -*- coding: utf-8 -*-
"""控制台数据域：数据源登记 / 编码产物 / 词表 / 磁盘 / 阶段状态。

纯读取 + 数据源登记文件读写；供 dashboard（HTTP 层）调用。
不依赖 torch；numpy 仅用于读取 npy 头部（mmap 方式，不读数据体）。
"""
from __future__ import annotations

import hashlib
import inspect
import json
import os
import shutil
import threading
import time
from pathlib import Path

import numpy as np


# ---------------------------------------------------------------------------
# 工具
# ---------------------------------------------------------------------------

def resolve_child(base: Path, name: str) -> Path | None:
    """把名称解析为 base 内的已有子目录；非法名或越界返回 None。"""
    if not name or name in (".", ".."):
        return None
    if any(c in name for c in ("/", "\\")):
        return None
    candidate = (base / name).resolve()
    try:
        candidate.relative_to(base.resolve())
    except ValueError:
        return None
    return candidate if candidate.is_dir() else None


def resolve_new_child(base: Path, name: str) -> Path | None:
    """把名称解析为 base 下的目标路径（不要求存在）；非法名或越界返回 None。"""
    if not name or name in (".", ".."):
        return None
    if any(c in name for c in ("/", "\\", ":", "*", "?", '"', "<", ">", "|")):
        return None
    candidate = (base / name).resolve()
    try:
        candidate.relative_to(base.resolve())
    except ValueError:
        return None
    return candidate


def _read_json_file(path: Path):
    """读 JSON 文件（不存在或损坏时返回 None）。"""
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None


def _npy_size(path: Path) -> int | None:
    """读取 npy 数组元素总数（mmap 只读头部，不读数据体）；失败返回 None。"""
    try:
        arr = np.load(path, mmap_mode="r")
        return int(arr.size)
    except (OSError, ValueError):
        return None


# ---------------------------------------------------------------------------
# 数据源登记（console/data-sources.json）
# ---------------------------------------------------------------------------

def _sources_path(console_dir: Path) -> Path:
    return Path(console_dir) / "data-sources.json"


def load_sources(console_dir: Path) -> list[dict]:
    """读取数据源登记（不存在或损坏时返回空列表）。"""
    obj = _read_json_file(_sources_path(console_dir))
    if not isinstance(obj, list):
        return []
    out = []
    for item in obj:
        if (isinstance(item, dict) and isinstance(item.get("name"), str)
                and isinstance(item.get("path"), str)):
            out.append({"name": item["name"], "path": item["path"]})
    return out


def save_sources(console_dir: Path, sources: list[dict]) -> None:
    """原子写数据源登记（临时文件 + replace）。"""
    path = _sources_path(console_dir)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.parent / (path.name + ".tmp")
    tmp.write_text(json.dumps(sources, ensure_ascii=False, indent=2) + "\n",
                   encoding="utf-8")
    tmp.replace(path)


def add_source(console_dir: Path, name: str, path: str) -> dict:
    """登记数据源；校验名称与路径（绝对、存在、目录）；重名/重复路径拒绝。"""
    if not name or not isinstance(name, str):
        raise ValueError("数据源名称不能为空")
    if any(c in name for c in '\\/:*?"<>|'):
        raise ValueError(f"数据源名称含非法字符：{name!r}")
    p = Path(path)
    if not p.is_absolute():
        raise ValueError("数据源路径必须是绝对路径")
    if not p.is_dir():
        raise ValueError(f"数据源路径不存在或不是目录：{p}")
    sources = load_sources(console_dir)
    if any(s["name"] == name for s in sources):
        raise ValueError(f"数据源名称已存在：{name}")
    if any(Path(s["path"]) == p for s in sources):
        raise ValueError(f"数据源路径已登记：{p}")
    sources.append({"name": name, "path": str(p)})
    save_sources(console_dir, sources)
    return {"name": name, "path": str(p)}


def remove_source(console_dir: Path, name: str) -> bool:
    """移除登记（不触碰磁盘上的文件）；返回是否存在。"""
    sources = load_sources(console_dir)
    kept = [s for s in sources if s["name"] != name]
    if len(kept) == len(sources):
        return False
    save_sources(console_dir, kept)
    return True


_SOURCE_CACHE: dict[str, dict] = {}
_SOURCE_CACHE_LOCK = threading.Lock()
SOURCE_CACHE_TTL_S = 30.0
MAX_SOURCE_BUCKETS = 30
PREVIEW_DEFAULT_LIMIT = 3
PREVIEW_MAX_LIMIT = 10
PREVIEW_MAX_CHARS = 360


def _classify_corpus_format(name: str) -> str | None:
    """识别语料文件格式（.parquet / .jsonl.gz / .jsonl），忽略临时文件。"""
    low = name.lower()
    if low.endswith((".part", ".tmp")):
        return None
    if low.endswith(".parquet"):
        return "parquet"
    if low.endswith(".jsonl.gz"):
        return "jsonl.gz"
    if low.endswith(".jsonl"):
        return "jsonl"
    return None


def _dir_shallow_sig(d: Path) -> tuple[int, int, int, int]:
    """目录浅层快速签名：(dir_mtime_ns, 子项数量, 字节总和, 子项最大 mtime_ns)。

    兼容 Windows NTFS ~15.6ms 目录 mtime 量子化：在同一滴答内新增/删除/写改文件
    会立即体现在子项数量或字节总和中，避免缓存命中陈旧目录快照。
    """
    dir_mtime = d.stat(follow_symlinks=False).st_mtime_ns
    cnt = 0
    size_sum = 0
    max_child_mtime = 0
    with os.scandir(d) as it:
        for entry in it:
            cnt += 1
            try:
                st = entry.stat(follow_symlinks=False)
                size_sum += int(st.st_size)
                if st.st_mtime_ns > max_child_mtime:
                    max_child_mtime = int(st.st_mtime_ns)
            except OSError:
                continue
    return (int(dir_mtime), cnt, size_sum, max_child_mtime)


def _source_dir_sig(p: Path) -> tuple:
    """轻量目录签名：根目录 + 顶层子目录的浅层签名（单层 scandir，毫秒级）。"""
    root_sig = _dir_shallow_sig(p)
    sub_sigs: list[tuple[str, tuple[int, int, int, int]]] = []
    with os.scandir(p) as it:
        for entry in it:
            try:
                if entry.is_dir(follow_symlinks=False):
                    sub_sigs.append((entry.name, _dir_shallow_sig(Path(entry.path))))
            except OSError:
                continue
    sub_sigs.sort()
    return (root_sig, tuple(sub_sigs))


def _scan_corpus_tree(root: Path) -> tuple[int, int, float, dict[str, int]]:
    """递归扫描目录下语料文件（os.scandir 复用 Windows WIN32_FIND_DATA，零额外 stat）。"""
    n_files = 0
    total_bytes = 0
    newest = 0.0
    formats = {"parquet": 0, "jsonl.gz": 0, "jsonl": 0}
    stack = [root]
    while stack:
        cur = stack.pop()
        try:
            with os.scandir(cur) as it:
                for entry in it:
                    try:
                        if entry.is_dir(follow_symlinks=False):
                            stack.append(Path(entry.path))
                            continue
                        if not entry.is_file(follow_symlinks=False):
                            continue
                        fmt = _classify_corpus_format(entry.name)
                        if fmt is None:
                            continue
                        st = entry.stat(follow_symlinks=False)
                        n_files += 1
                        total_bytes += st.st_size
                        if st.st_mtime > newest:
                            newest = st.st_mtime
                        formats[fmt] += 1
                    except OSError:
                        continue
        except OSError:
            continue
    return n_files, total_bytes, newest, formats


def _scan_source_dir(p: Path) -> dict:
    """扫描数据源目录：总文件/字节/最新修改 + 格式统计 + 顶层子桶（按字节降序前 30）。"""
    n_files = 0
    total_bytes = 0
    newest = 0.0
    formats = {"parquet": 0, "jsonl.gz": 0, "jsonl": 0}
    buckets: list[dict] = []
    try:
        with os.scandir(p) as it:
            entries = list(it)
    except OSError:
        entries = []
    for entry in entries:
        try:
            if entry.is_dir(follow_symlinks=False):
                bn, bbytes, bnew, bfmts = _scan_corpus_tree(Path(entry.path))
                n_files += bn
                total_bytes += bbytes
                if bnew > newest:
                    newest = bnew
                for k, v in bfmts.items():
                    formats[k] += v
                if bn > 0:
                    buckets.append({"name": entry.name, "n_files": bn, "bytes": bbytes})
                continue
            if not entry.is_file(follow_symlinks=False):
                continue
            fmt = _classify_corpus_format(entry.name)
            if fmt is None:
                continue
            st = entry.stat(follow_symlinks=False)
            n_files += 1
            total_bytes += st.st_size
            if st.st_mtime > newest:
                newest = st.st_mtime
            formats[fmt] += 1
        except OSError:
            continue
    buckets.sort(key=lambda b: (-b["bytes"], b["name"]))
    return {
        "n_files": n_files,
        "total_bytes": total_bytes,
        "mtime": newest or None,
        "formats": formats,
        "buckets": buckets[:MAX_SOURCE_BUCKETS],
    }


def describe_source(src: dict) -> dict:
    """数据源现状：存在性 / 分片数 / 总大小 / 最新修改 / 格式统计 / 顶层分桶。

    支持 .jsonl / .jsonl.gz / .parquet；按目录 mtime 签名 + TTL 缓存，
    避免数千文件目录反复递归扫描卡顿 SSE 观察线程。
    """
    p = Path(src["path"])
    if not p.is_dir():
        return {
            "name": src["name"], "path": str(p), "exists": False,
            "n_files": 0, "total_bytes": 0, "mtime": None,
            "formats": {"parquet": 0, "jsonl.gz": 0, "jsonl": 0},
            "buckets": [],
        }

    key = str(p)
    now = time.monotonic()
    try:
        sig = _source_dir_sig(p)
    except OSError:
        sig = None

    with _SOURCE_CACHE_LOCK:
        cached = _SOURCE_CACHE.get(key)
        if (cached is not None and sig is not None
                and cached["sig"] == sig
                and (now - cached["t"]) < SOURCE_CACHE_TTL_S):
            stat = cached["stat"]
            return {
                "name": src["name"], "path": str(p), "exists": True,
                "n_files": stat["n_files"],
                "total_bytes": stat["total_bytes"],
                "mtime": stat["mtime"],
                "formats": dict(stat["formats"]),
                "buckets": [dict(b) for b in stat["buckets"]],
            }

    stat = _scan_source_dir(p)
    if sig is not None:
        with _SOURCE_CACHE_LOCK:
            _SOURCE_CACHE[key] = {"sig": sig, "t": now, "stat": stat}
    return {
        "name": src["name"], "path": str(p), "exists": True,
        "n_files": stat["n_files"],
        "total_bytes": stat["total_bytes"],
        "mtime": stat["mtime"],
        "formats": dict(stat["formats"]),
        "buckets": [dict(b) for b in stat["buckets"]],
    }


def _sample_from_file(path: Path, *, max_docs: int, max_chars: int) -> list[str]:
    """安全从单个语料文件抽样至多 max_docs 条非空预览文本（每条截断 max_chars）。"""
    from .corpus_io import iter_texts_from_file

    out: list[str] = []
    try:
        for raw in iter_texts_from_file(path, doc_cap=max_chars + 128,
                                        parquet_batch_size=16):
            text = raw.strip()
            if not text:
                continue
            out.append(text[:max_chars])
            if len(out) >= max_docs:
                break
    except Exception:          # noqa: BLE001（非文本列 parquet / 坏文件跳过）
        return out
    return out


def preview_source(src: dict, *, limit: int = PREVIEW_DEFAULT_LIMIT,
                   bucket: str | None = None,
                   max_chars: int = PREVIEW_MAX_CHARS) -> dict:
    """安全抽样返回数据源真实文档预览。

    返回 {"name", "buckets": [{"name", "n_files", "bytes"}], "samples": [{"bucket", "file", "text"}]}。
    """
    from .corpus_io import iter_corpus_files

    limit = max(1, min(PREVIEW_MAX_LIMIT, int(limit)))
    base = Path(src["path"])
    if not base.is_dir():
        raise FileNotFoundError(f"数据源目录不存在：{base}")

    desc = describe_source(src)
    buckets = desc["buckets"]
    samples: list[dict] = []

    if bucket:
        if any(c in bucket for c in ("/", "\\")) or bucket in (".", ".."):
            raise ValueError(f"非法分桶名：{bucket!r}")
        bdir = resolve_child(base, bucket)
        if bdir is None:
            raise FileNotFoundError(f"分桶不存在：{bucket!r}")
        files = iter_corpus_files(bdir, recursive=True)
        for f in files[:max(15, limit * 3)]:
            need = limit - len(samples)
            if need <= 0:
                break
            rel_file = f.relative_to(bdir).as_posix()
            for text in _sample_from_file(f, max_docs=need, max_chars=max_chars):
                samples.append({"bucket": bucket, "file": rel_file, "text": text})
                if len(samples) >= limit:
                    break
        return {"name": src["name"], "buckets": buckets, "samples": samples}

    if buckets:
        # 优先按字节降序轮询各子桶（每桶先取 1 条展示多样性；自动跳过无文本列分桶）
        working_files: list[tuple[str, Path, Path]] = []
        for b in buckets:
            if len(samples) >= limit:
                break
            bname = b["name"]
            bdir = base / bname
            if not bdir.is_dir():
                continue
            files = iter_corpus_files(bdir, recursive=True)
            for f in files[:3]:
                docs = _sample_from_file(f, max_docs=1, max_chars=max_chars)
                if docs:
                    rel_file = f.relative_to(bdir).as_posix()
                    samples.append({"bucket": bname, "file": rel_file, "text": docs[0]})
                    working_files.append((bname, bdir, f))
                    break
        # 若可用桶数少于 limit，从已验证可读的桶补齐剩余条数
        if len(samples) < limit and working_files:
            seen_texts = {(s["bucket"], s["file"], s["text"]) for s in samples}
            for bname, bdir, f in working_files:
                if len(samples) >= limit:
                    break
                rel_file = f.relative_to(bdir).as_posix()
                docs = _sample_from_file(f, max_docs=limit + 1, max_chars=max_chars)
                for text in docs:
                    key = (bname, rel_file, text)
                    if key in seen_texts:
                        continue
                    seen_texts.add(key)
                    samples.append({"bucket": bname, "file": rel_file, "text": text})
                    if len(samples) >= limit:
                        break
        return {"name": src["name"], "buckets": buckets, "samples": samples}

    # 扁平目录（无子桶）
    files = iter_corpus_files(base, recursive=True)
    for f in files[:max(15, limit * 3)]:
        need = limit - len(samples)
        if need <= 0:
            break
        rel_file = f.relative_to(base).as_posix()
        for text in _sample_from_file(f, max_docs=need, max_chars=max_chars):
            samples.append({"bucket": "", "file": rel_file, "text": text})
            if len(samples) >= limit:
                break
    return {"name": src["name"], "buckets": buckets, "samples": samples}


# ---------------------------------------------------------------------------
# 编码产物（data/derived/）
# ---------------------------------------------------------------------------

_DERIVED_CACHE: dict[str, dict] = {}


def _scan_derived_dir(d: Path) -> dict:
    """目录内的 .npy 统计（计数 / token / 字节 / 最新时间）。"""
    count = 0
    tokens = 0
    total_bytes = 0
    newest = 0.0
    for f in d.glob("*.npy"):
        try:
            st = f.stat()
        except OSError:
            continue
        count += 1
        total_bytes += st.st_size
        newest = max(newest, st.st_mtime)
        n = _npy_size(f)
        if n:
            tokens += n
    return {"count": count, "tokens": tokens,
            "total_bytes": total_bytes, "newest": newest}


def scan_derived(data_dir: Path, jobs_list: list[dict] | None = None,
                    active_encode: dict[str, dict] | None = None) -> list[dict]:
    """扫描编码产物目录。

    jobs_list 为 jobs.list_jobs 的输出（可选）；active_encode 为进程事实层
    （activity.snapshot 的 by_encode，可选）——活跃状态与目标分片数优先取自
    进程层，其次 job.json；二者都没有时仅给出产出统计。
    目录统计按目录 mtime 缓存（目录内容增删/替换时失效）。
    """
    data_dir = Path(data_dir)
    if not data_dir.is_dir():
        return []
    job_map = {j["name"]: j for j in (jobs_list or [])
               if j.get("type") == "encode"}
    out = []
    for d in sorted(data_dir.iterdir()):
        if not d.is_dir():
            continue
        try:
            dir_mtime = d.stat().st_mtime
        except OSError:
            continue
        cached = _DERIVED_CACHE.get(str(d))
        if cached is None or cached["mtime"] != dir_mtime:
            cached = {"mtime": dir_mtime, "stat": _scan_derived_dir(d)}
            _DERIVED_CACHE[str(d)] = cached
        st = cached["stat"]

        job = job_map.get(d.name) or _read_json_file(d / "job.json")
        if not isinstance(job, dict):
            job = None
        act_job = (active_encode or {}).get(d.name)
        total = None
        alive = False
        if job:
            params = job.get("params") if isinstance(job.get("params"), dict) else {}
            t = params.get("total")
            if isinstance(t, int) and not isinstance(t, bool) and t > 0:
                total = t
            alive = bool(job.get("alive"))
        if act_job is not None:
            alive = True
            prog = act_job.get("progress")
            t = prog.get("total") if isinstance(prog, dict) else None
            if isinstance(t, int) and not isinstance(t, bool) and t > 0:
                total = t
            else:
                t = (act_job.get("params") or {}).get("limit")
                if isinstance(t, int) and not isinstance(t, bool) and t > 0:
                    total = t
        if alive:
            status = "running"
        elif total is not None:
            status = "complete" if st["count"] >= total else "partial"
        elif st["count"] > 0:
            # 有产物、无目标分片数记录（如命令行发起的编码）——完整性无法判定，
            # 不误标「部分」；以中性状态「ready（就绪）」呈现
            status = "ready"
        else:
            status = "empty"
        out.append({
            "name": d.name,
            "path": str(d),
            "count": st["count"],
            "total": total,
            "tokens": st["tokens"],
            "bytes": st["total_bytes"],
            "mtime": st["newest"] or dir_mtime,
            "status": status,
            "active": alive,
            "eta_seconds": (act_job or {}).get("eta_seconds"),
            "rate_per_s": (act_job or {}).get("rate"),
            "job": ({"started_at": job.get("started_at"),
                     "params": job.get("params") or {}} if job else None),
        })
    out.sort(key=lambda r: r["mtime"], reverse=True)
    return out


def read_derived_detail(data_dir: Path, name: str,
                        runs_dir: Path | None = None) -> dict | None:
    """产物详情：分片清单 + 潜在引用 run（按 corpus 文件名前缀匹配）。"""
    d = resolve_child(Path(data_dir), name)
    if d is None:
        return None
    files = []
    for f in sorted(d.glob("*.npy")):
        try:
            st = f.stat()
        except OSError:
            continue
        files.append({"name": f.name, "tokens": _npy_size(f),
                      "bytes": st.st_size, "mtime": st.st_mtime})
    refs = _find_run_refs(d.name, Path(runs_dir)) if runs_dir is not None else []
    return {"name": name, "path": str(d), "files": files, "references": refs}


def _find_run_refs(derived_name: str, runs_dir: Path) -> list[str]:
    """潜在引用：run 配置的 data.corpus 文件名前缀与产物名匹配（仅供参考）。"""
    out = []
    if not runs_dir.is_dir():
        return out
    for r in sorted(runs_dir.iterdir()):
        if not r.is_dir():
            continue
        cfg = _read_json_file(r / "config.json")
        if not isinstance(cfg, dict):
            continue
        data = cfg.get("data")
        corpus = data.get("corpus") if isinstance(data, dict) else None
        if isinstance(corpus, str):
            stem = Path(corpus).stem
            if stem and derived_name.startswith(stem):
                out.append(r.name)
    return out


# ---------------------------------------------------------------------------
# 词表（assets/tokenizer/）
# ---------------------------------------------------------------------------

_TOK_META_CACHE: dict[str, tuple[int, int, dict]] = {}
_TOK_META_LOCK = threading.Lock()
_TOK_OBJ_CACHE: dict[str, tuple[int, int, object, threading.Lock]] = {}
_TOK_OBJ_LOCK = threading.Lock()


def _is_single_digit_isolated(pattern: object) -> bool:
    """判断预分词正则是否实行单数字隔离（含 |\\d 且不含 \\d{1,2} 等多位数字匹配）。"""
    if not isinstance(pattern, str):
        return False
    return ("|\\d" in pattern
            and "\\d{1,2}" not in pattern
            and "\\d{" not in pattern
            and "\\d+" not in pattern)


def _extract_special_info(payload: dict) -> tuple[int, list[str]]:
    raw = payload.get("special_tokens")
    if isinstance(raw, list) and raw:
        return len(raw), [str(s) for s in raw[:24]]
    if isinstance(raw, dict) and raw:
        keys = [str(k) for k in raw.keys()]
        return len(keys), keys[:24]
    return 1, ["<|bos|>"]


def _parse_tokenizer_meta(p: Path, st) -> dict:
    """解析 tokenizer.json 元数据（按 mtime_ns + size 缓存；fingerprint 口径锁定）。"""
    key = str(p)
    sig = (st.st_mtime_ns, st.st_size)
    with _TOK_META_LOCK:
        cached = _TOK_META_CACHE.get(key)
        if cached is not None and cached[0] == sig[0] and cached[1] == sig[1]:
            meta = dict(cached[2])
            if "special_preview" in meta:
                meta["special_preview"] = list(meta["special_preview"])
            return meta

    payload = json.loads(p.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError("tokenizer.json 顶层必须是对象")
    merges = payload.get("merges") or []
    vocab_size = payload.get("vocab_size")
    blob = json.dumps(merges, separators=(",", ":")).encode("utf-8")
    digest = hashlib.md5(blob).hexdigest()[:8]

    raw_ver = payload.get("version", 1)
    version = int(raw_ver) if isinstance(raw_ver, int) and not isinstance(raw_ver, bool) else 1
    raw_t = payload.get("superbpe_transition", 0)
    superbpe_transition = (int(raw_t) if isinstance(raw_t, int)
                           and not isinstance(raw_t, bool) and raw_t > 0 else 0)
    is_superbpe = superbpe_transition > 0
    n_merges = len(merges)
    if is_superbpe:
        n_stage1 = max(0, min(n_merges, superbpe_transition - 256))
        n_stage2 = max(0, n_merges - n_stage1)
    else:
        n_stage1 = n_merges
        n_stage2 = 0
    n_special, special_preview = _extract_special_info(payload)

    meta = {
        "vocab_size": vocab_size,
        "bos_id": payload.get("bos_id"),
        "n_merges": n_merges,
        "fingerprint": f"bpe-{vocab_size}-{digest}",
        "version": version,
        "is_superbpe": is_superbpe,
        "superbpe_transition": superbpe_transition,
        "n_stage1_merges": n_stage1,
        "n_stage2_merges": n_stage2,
        "n_special": n_special,
        "special_preview": special_preview,
        "single_digit_isolated": _is_single_digit_isolated(payload.get("pattern")),
    }
    with _TOK_META_LOCK:
        _TOK_META_CACHE[key] = (sig[0], sig[1], meta)
    out = dict(meta)
    out["special_preview"] = list(meta["special_preview"])
    return out


def _tok_job_state(d: Path, job: dict | None,
                   active_tok_train: dict[str, dict] | None) -> tuple[bool, bool]:
    """返回 (alive, has_dead_pid)：判断词表目录关联的训练进程是否存活。"""
    if active_tok_train is not None and d.name in active_tok_train:
        return True, False
    if isinstance(job, dict):
        pid = job.get("pid")
        if isinstance(pid, int) and not isinstance(pid, bool) and pid > 0:
            started = job.get("started_at")
            started_ok = (isinstance(started, (int, float))
                          and not isinstance(started, bool))
            from . import jobs
            if jobs.is_process_alive(pid, started if started_ok else None):
                return True, False
            return False, True
    return False, False


def _running_tokenizer_entry(d: Path, job: dict | None, prog: dict | None) -> dict:
    """为正在训练、尚未写出 tokenizer.json 的词表目录构造实时条目。"""
    params = (job.get("params") if isinstance(job, dict)
              and isinstance(job.get("params"), dict) else {})
    prog_dict = prog if isinstance(prog, dict) else None

    vocab_size = (prog_dict.get("vocab_size") if prog_dict else None) or params.get("vocab_size")
    total_merges = prog_dict.get("total_merges") if prog_dict else None
    s1 = prog_dict.get("stage1_merges") if prog_dict else None
    s2 = prog_dict.get("stage2_merges") if prog_dict else None
    sbpe_t = params.get("superbpe_transition")
    if (not isinstance(sbpe_t, int) or isinstance(sbpe_t, bool) or sbpe_t <= 0):
        if isinstance(s2, int) and s2 > 0 and isinstance(s1, int):
            sbpe_t = 256 + s1
        else:
            sbpe_t = 0
    is_superbpe = sbpe_t > 0 or (isinstance(s2, int) and s2 > 0)

    n_special = params.get("num_special")
    if not isinstance(n_special, int) or isinstance(n_special, bool) or n_special < 1:
        if (isinstance(vocab_size, int) and isinstance(total_merges, int)
                and vocab_size > 256 + total_merges):
            n_special = vocab_size - 256 - total_merges
        else:
            n_special = 1

    n_merges = total_merges if isinstance(total_merges, int) else 0
    if isinstance(s1, int) and isinstance(s2, int):
        n_stage1, n_stage2 = s1, s2
    elif is_superbpe and n_merges > 0:
        n_stage1 = max(0, min(n_merges, sbpe_t - 256))
        n_stage2 = max(0, n_merges - n_stage1)
    else:
        n_stage1, n_stage2 = n_merges, 0

    mtime = None
    for cand in (d / "progress.json", d / "job.json", d):
        try:
            if cand.exists():
                mtime = cand.stat().st_mtime
                break
        except OSError:
            continue

    return {
        "name": d.name,
        "path": str(d),
        "bytes": 0,
        "mtime": mtime,
        "vocab_size": vocab_size,
        "bos_id": None,
        "n_merges": n_merges,
        "fingerprint": None,
        "version": 2 if (is_superbpe or n_special > 1) else 1,
        "is_superbpe": bool(is_superbpe),
        "superbpe_transition": sbpe_t,
        "n_stage1_merges": n_stage1,
        "n_stage2_merges": n_stage2,
        "n_special": n_special,
        "special_preview": [],
        "single_digit_isolated": True,
        "status": "running",
        "progress": prog_dict,
    }


def scan_tokenizers(tok_dir: Path,
                    active_tok_train: dict[str, dict] | None = None) -> list[dict]:
    """扫描词表目录（每个含 tokenizer.json 或正在训练中的子目录一条记录）。

    fingerprint 算法与 src/bpe.py 的 _compute_fingerprint 保持同步（测试锁定）。
    """
    tok_dir = Path(tok_dir)
    if not tok_dir.is_dir():
        return []
    out = []
    for d in sorted(tok_dir.iterdir()):
        if not d.is_dir():
            continue
        p = d / "tokenizer.json"
        job = _read_json_file(d / "job.json")
        if not isinstance(job, dict):
            job = None
        prog = _read_json_file(d / "progress.json")
        if not isinstance(prog, dict):
            prog = None
        alive, has_dead_pid = _tok_job_state(d, job, active_tok_train)

        if not p.is_file():
            prog_active = (prog is not None
                           and prog.get("status") not in ("done", "error", "failed"))
            if alive or (prog_active and not has_dead_pid):
                out.append(_running_tokenizer_entry(d, job, prog))
            continue

        try:
            st = p.stat()
        except OSError:
            out.append({"name": d.name, "path": str(d), "error": "tokenizer.json 读取失败"})
            continue

        info: dict = {"name": d.name, "path": str(d),
                      "bytes": st.st_size, "mtime": st.st_mtime}
        try:
            meta = _parse_tokenizer_meta(p, st)
            info.update(meta)
            info["status"] = "running" if alive else "ready"
            info["progress"] = prog if alive else None
        except (OSError, json.JSONDecodeError):
            info["error"] = "tokenizer.json 读取失败"
        except (TypeError, ValueError):
            info["error"] = "词表字段解析失败"
        out.append(info)
    return out


def _load_cached_bpe(tok_dir: Path) -> tuple[object, threading.Lock]:
    """按 tokenizer.json mtime_ns + size 缓存加载好的 BPETokenizer 实例。"""
    p = tok_dir / "tokenizer.json"
    st = p.stat()
    key = str(tok_dir.resolve())
    sig = (st.st_mtime_ns, st.st_size)
    with _TOK_OBJ_LOCK:
        cached = _TOK_OBJ_CACHE.get(key)
        if cached is not None and cached[0] == sig[0] and cached[1] == sig[1]:
            return cached[2], cached[3]

    from .tokenizer import load_tokenizer
    tok = load_tokenizer("bpe", tok_dir)
    lock = threading.Lock()
    with _TOK_OBJ_LOCK:
        _TOK_OBJ_CACHE[key] = (sig[0], sig[1], tok, lock)
    return tok, lock


def inspect_tokenizer(tok_dir: Path, name: str, text: str, *,
                      dropout: float = 0.0) -> dict:
    """词表实时试切：编码 + 无损往返校验 + 逐 token 分类与字节视图。"""
    tok, lock = _load_cached_bpe(tok_dir)
    sig = inspect.signature(tok.encode)
    accepts_dropout = (
        "dropout" in sig.parameters
        or any(p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values())
    )
    with lock:
        if accepts_dropout:
            ids = tok.encode(text, dropout=dropout)
        else:
            ids = tok.encode(text)
        decoded = tok.decode(ids)

    vocab_size = int(getattr(tok, "vocab_size", 0))
    n_merges = int(getattr(tok, "num_merges", len(getattr(tok, "merges", ()))))
    raw_t = getattr(tok, "superbpe_transition", 0) or 0
    superbpe_transition = int(raw_t) if isinstance(raw_t, int) and not isinstance(raw_t, bool) and raw_t > 0 else 0
    is_superbpe = superbpe_transition > 0

    special_start = 256 + n_merges
    raw_special = getattr(tok, "special_tokens", None)
    special_id_to_name: dict[int, str] = {}
    if isinstance(raw_special, (list, tuple)) and raw_special:
        n_special = len(raw_special)
        special_id_to_name = {special_start + i: str(s) for i, s in enumerate(raw_special)}
    elif isinstance(raw_special, dict) and raw_special:
        n_special = len(raw_special)
        if all(isinstance(v, int) and not isinstance(v, bool) for v in raw_special.values()):
            special_id_to_name = {int(v): str(k) for k, v in raw_special.items()}
        else:
            special_id_to_name = {special_start + i: str(k) for i, k in enumerate(raw_special.keys())}
    else:
        n_special = max(1, vocab_size - 256 - n_merges)
        special_id_to_name = {special_start: "<|bos|>"}

    id_bytes = getattr(tok, "_id_bytes", None)
    bos_id = getattr(tok, "bos_id", special_start)

    tokens_out: list[dict] = []
    for raw_id in ids:
        tid = int(raw_id)
        if tid < 256:
            kind = "byte"
        elif tid >= special_start:
            kind = "special"
        elif is_superbpe and tid >= superbpe_transition:
            kind = "stage2"
        else:
            kind = "stage1"

        if kind == "special":
            tok_text = special_id_to_name.get(
                tid, "<|bos|>" if tid == bos_id else f"<|special_{tid}|>"
            )
            tokens_out.append({
                "id": tid, "text": tok_text, "hex": "", "n_bytes": 0, "kind": kind,
            })
        else:
            if id_bytes is not None and 0 <= tid < len(id_bytes):
                b = bytes(id_bytes[tid])
            else:
                b = tok.decode([tid]).encode("utf-8")
            tokens_out.append({
                "id": tid,
                "text": b.decode("utf-8", errors="replace"),
                "hex": b.hex(),
                "n_bytes": len(b),
                "kind": kind,
            })

    n_bytes = len(text.encode("utf-8"))
    n_tokens = len(tokens_out)
    return {
        "name": name,
        "vocab_size": vocab_size,
        "is_superbpe": is_superbpe,
        "superbpe_transition": superbpe_transition,
        "n_special": n_special,
        "bytes": n_bytes,
        "n_tokens": n_tokens,
        "bytes_per_token": round(n_bytes / n_tokens, 4) if n_tokens > 0 else 0.0,
        "roundtrip_ok": decoded == text,
        "tokens": tokens_out,
    }


# ---------------------------------------------------------------------------
# 磁盘
# ---------------------------------------------------------------------------

def disk_usage(paths: list[str | Path]) -> list[dict]:
    """各路径所在盘的容量（按盘符去重；不可用盘跳过）。"""
    seen: dict[str, dict] = {}
    for p in paths:
        try:
            drive = Path(p).drive
        except (OSError, ValueError):
            continue
        if not drive or drive in seen:
            continue
        try:
            usage = shutil.disk_usage(drive + "\\")
        except OSError:
            continue
        seen[drive] = {"drive": drive, "total": usage.total,
                       "used": usage.used, "free": usage.free}
    return list(seen.values())


# ---------------------------------------------------------------------------
# 阶段状态（从事实推导，不引入手动状态字段）
# ---------------------------------------------------------------------------

def _fmt_tokens(n: int) -> str:
    """token 数量的中文自适应格式（万 / 亿）。"""
    if n >= 100_000_000:
        return f"{n / 100_000_000:.2f} 亿"
    if n >= 10_000:
        return f"{n / 10_000:.1f} 万"
    return str(n)


def _is_active(j: dict) -> bool:
    """作业记录是否活跃：兼容 job.json 层（alive）与进程事实层（status）。"""
    return bool(j.get("alive")) or j.get("status") == "running"

def stages_overview(*, tokenizers: list[dict], derived: list[dict],
                    n_runs: int, jobs_list: list[dict]) -> list[dict]:
    """三段状态：BPE / 预训练 / 后训练。

    BPE：有活跃词表训练 → running；有词表 → ready；否则 empty。
    预训练：有活跃编码/训练作业 → running；有产物或 runs → started；否则 empty。
    后训练：planned（静态，直至未来接入）。
    """
    bpe_active = (any(j.get("type") == "tok_train" and _is_active(j)
                      for j in jobs_list)
                  or any(t.get("status") == "running" for t in tokenizers))
    ready_toks = [t for t in tokenizers if t.get("status") != "running"]
    pt_active = any(j.get("type") in ("encode", "train") and _is_active(j)
                    for j in jobs_list)
    n_tokens = sum(int(d.get("tokens") or 0) for d in derived)
    return [
        {"key": "bpe", "label": "BPE / 词表",
         "status": "running" if bpe_active else ("ready" if ready_toks else "empty"),
         "summary": f"词表 {len(ready_toks)} 个"},
        {"key": "pretrain", "label": "预训练",
         "status": "running" if pt_active else ("started" if (derived or n_runs) else "empty"),
         "summary": (f"编码产物 {len(derived)} 个 · {_fmt_tokens(n_tokens)} token · "
                     f"训练 {n_runs}")},
        {"key": "post", "label": "后训练",
         "status": "planned", "summary": "未开始（预留）"},
    ]


def _fingerprint_from_tokenizer_json(path: Path) -> str | None:
    """从 tokenizer.json 计算词表指纹（与 bpe.BPETokenizer 的口径一致）。"""
    payload = _read_json_file(path)
    if not isinstance(payload, dict):
        return None
    merges = payload.get("merges")
    vocab = payload.get("vocab_size")
    if not isinstance(merges, list) or isinstance(vocab, bool) or not isinstance(vocab, int):
        return None
    try:
        blob = json.dumps(merges, separators=(",", ":")).encode("utf-8")
    except (TypeError, ValueError):
        return None
    return f"bpe-{vocab}-{hashlib.md5(blob).hexdigest()[:8]}"


def resolve_derived_tokenizer(d: Path, tokenizer_dir: Path | None) -> Path | None:
    """产物对应词表目录：优先 job.json 记录；回退目录名尾部与词表指纹匹配。"""
    record = _read_json_file(d / "job.json") or {}
    raw = (record.get("params") or {}).get("tokenizer")
    if isinstance(raw, str) and Path(raw).is_dir():
        return Path(raw)
    if tokenizer_dir is None or not Path(tokenizer_dir).is_dir():
        return None
    for sub in sorted(Path(tokenizer_dir).iterdir()):
        if not sub.is_dir():
            continue
        fp = _fingerprint_from_tokenizer_json(sub / "tokenizer.json")
        if fp and d.name.endswith(fp):
            return sub
    return None


def verify_derived(d: Path, *, tokenizer_dir: Path | None = None,
                   decode_tokens: int = 240) -> dict:
    """编码产物校验：结构完整性 + token 总量 + 抽样 decode 预览。

    decode 使用产物 job.json 记录的词表（params.tokenizer）；不可用时跳过预览。
    """
    npy_files = sorted(d.glob("*.npy"))
    issues: list[str] = []
    total_tokens = 0
    total_bytes = 0
    ok_files = 0
    first_ids = None
    for p in npy_files:
        try:
            arr = np.load(p, mmap_mode="r")
        except Exception as exc:          # noqa: BLE001（坏文件的异常形态不定）
            issues.append(f"{p.name}: 无法读取（{exc}）")
            continue
        if arr.ndim != 1:
            issues.append(f"{p.name}: 形状非一维 {arr.shape}")
            continue
        if arr.dtype != np.uint16:
            issues.append(f"{p.name}: dtype {arr.dtype}（预期 uint16）")
        total_tokens += int(arr.shape[0])
        try:
            total_bytes += p.stat().st_size
        except OSError:
            pass
        ok_files += 1
        if first_ids is None and arr.shape[0]:
            first_ids = np.asarray(arr[:decode_tokens], dtype=np.int64).tolist()

    decode_preview = None
    if first_ids is not None:
        tok_path = resolve_derived_tokenizer(d, tokenizer_dir)
        if tok_path is None:
            decode_preview = "（未找到词表记录，跳过 decode 预览）"
        else:
            try:
                from .tokenizer import load_tokenizer
                tokenizer = load_tokenizer("bpe", tok_path)
                decode_preview = tokenizer.decode(first_ids)
            except Exception as exc:      # noqa: BLE001
                decode_preview = f"（decode 失败：{exc}）"

    return {
        "dir": str(d),
        "files": len(npy_files),
        "ok_files": ok_files,
        "tokens": total_tokens,
        "bytes": total_bytes,
        "issues": issues,
        "decode_preview": decode_preview,
    }
