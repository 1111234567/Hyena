# -*- coding: utf-8 -*-
"""控制台数据域：数据源登记 / 编码产物 / 词表 / 磁盘 / 阶段状态。

纯读取 + 数据源登记文件读写；供 dashboard（HTTP 层）调用。
不依赖 torch；numpy 仅用于读取 npy 头部（mmap 方式，不读数据体）。
"""
from __future__ import annotations

import hashlib
import json
import shutil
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


def describe_source(src: dict) -> dict:
    """数据源现状：存在性 / 分片数 / 总大小 / 最新修改（支持 .jsonl / .jsonl.gz / .parquet）。"""
    from .corpus_io import iter_corpus_files

    p = Path(src["path"])
    info = {"name": src["name"], "path": str(p), "exists": p.is_dir(),
            "n_files": 0, "total_bytes": 0, "mtime": None}
    if not p.is_dir():
        return info
    total = 0
    newest = 0.0
    n = 0
    for f in iter_corpus_files(p, recursive=True):
        try:
            st = f.stat()
        except OSError:
            continue
        n += 1
        total += st.st_size
        newest = max(newest, st.st_mtime)
    info["n_files"] = n
    info["total_bytes"] = total
    info["mtime"] = newest or None
    return info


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

def scan_tokenizers(tok_dir: Path) -> list[dict]:
    """扫描词表目录（每个含 tokenizer.json 的子目录一条记录）。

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
        if not p.is_file():
            continue
        try:
            st = p.stat()
            payload = json.loads(p.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            out.append({"name": d.name, "path": str(d), "error": "tokenizer.json 读取失败"})
            continue
        info = {"name": d.name, "path": str(d),
                "bytes": st.st_size, "mtime": st.st_mtime}
        try:
            merges = payload.get("merges") or []
            vocab_size = payload.get("vocab_size")
            blob = json.dumps(merges, separators=(",", ":")).encode("utf-8")
            digest = hashlib.md5(blob).hexdigest()[:8]
            info.update({
                "vocab_size": vocab_size,
                "bos_id": payload.get("bos_id"),
                "n_merges": len(merges),
                "fingerprint": f"bpe-{vocab_size}-{digest}",
            })
        except (TypeError, ValueError):
            info["error"] = "词表字段解析失败"
        out.append(info)
    return out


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
    bpe_active = any(j.get("type") == "tok_train" and _is_active(j)
                     for j in jobs_list)
    pt_active = any(j.get("type") in ("encode", "train") and _is_active(j)
                    for j in jobs_list)
    n_tokens = sum(int(d.get("tokens") or 0) for d in derived)
    return [
        {"key": "bpe", "label": "BPE / 词表",
         "status": "running" if bpe_active else ("ready" if tokenizers else "empty"),
         "summary": f"词表 {len(tokenizers)} 个"},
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
