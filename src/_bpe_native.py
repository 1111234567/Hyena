# -*- coding: utf-8 -*-
"""原生 C++17 BPE 训练加速桥接层（可选加速，不可用时无缝回退纯 Python）。

编译产物缓存在 gitignored 的 `src/__pycache__/_bpe_native_<hash>.dll`（Linux/macOS 为 .so），
按 `_bpe_native.cpp` 内容 SHA-256 寻址，首次按需编译、后续毫秒级复用。
"""
from __future__ import annotations

import ctypes
import hashlib
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Callable, Iterable

import numpy as np

_SRC_DIR = Path(__file__).resolve().parent
_CPP_PATH = _SRC_DIR / "_bpe_native.cpp"
_CACHE_DIR = _SRC_DIR / "__pycache__"

_PROGRESS_CB_TYPE = ctypes.CFUNCTYPE(None, ctypes.c_int32, ctypes.c_int32, ctypes.c_int64)

_LIB_LOADED = False
_LIB: ctypes.CDLL | None = None
_LOAD_ERROR: str | None = None


def _source_hash() -> str:
    data = _CPP_PATH.read_bytes()
    return hashlib.sha256(data).hexdigest()[:12]


def _dll_path() -> Path:
    ext = ".dll" if sys.platform == "win32" else ".so"
    return _CACHE_DIR / f"_bpe_native_{_source_hash()}{ext}"


def _find_vcvars64() -> Path | None:
    """定位 MSVC x64 开发环境脚本 vcvars64.bat。"""
    vswhere = Path(os.environ.get("ProgramFiles(x86)", r"C:\Program Files (x86)")) / (
        r"Microsoft Visual Studio\Installer\vswhere.exe"
    )
    candidates: list[Path] = []
    if vswhere.is_file():
        try:
            res = subprocess.run(
                [
                    str(vswhere),
                    "-latest",
                    "-products",
                    "*",
                    "-requires",
                    "Microsoft.VisualStudio.Component.VC.Tools.x86.x64",
                    "-property",
                    "installationPath",
                ],
                capture_output=True,
                text=True,
                timeout=10,
                check=False,
            )
            inst = res.stdout.strip()
            if inst:
                candidates.append(Path(inst) / r"VC\Auxiliary\Build\vcvars64.bat")
        except (OSError, subprocess.SubprocessError):
            pass

    for root in (
        Path(r"C:\Program Files\Microsoft Visual Studio"),
        Path(r"C:\Program Files (x86)\Microsoft Visual Studio"),
    ):
        if root.is_dir():
            for hit in sorted(root.glob(r"*\*\VC\Auxiliary\Build\vcvars64.bat"), reverse=True):
                candidates.append(hit)

    for p in candidates:
        if p.is_file():
            return p
    return None


def _compile_dll(target: Path) -> bool:
    """编译 _bpe_native.cpp 到 target（原子替换，不在源码目录残留中间文件）。"""
    if not _CPP_PATH.is_file():
        return False
    target.parent.mkdir(parents=True, exist_ok=True)

    with tempfile.TemporaryDirectory(prefix="bpe_native_build_") as tmpdir:
        tmp_out = Path(tmpdir) / target.name
        if sys.platform == "win32":
            vcvars = _find_vcvars64()
            if vcvars is None:
                return False
            build_bat = Path(tmpdir) / "build.bat"
            build_bat.write_text(
                f'@echo off\r\n'
                f'call "{vcvars}" >nul\r\n'
                f'if errorlevel 1 exit /b 1\r\n'
                f'cl.exe /nologo /O2 /W3 /EHsc /std:c++17 /LD /MD "{_CPP_PATH}" /Fe:"{tmp_out}"\r\n',
                encoding="utf-8",
            )
            res = subprocess.run(
                ["cmd.exe", "/d", "/c", str(build_bat)],
                cwd=tmpdir,
                capture_output=True,
                text=True,
                timeout=120,
                check=False,
            )
        else:
            compiler = shutil.which("g++") or shutil.which("clang++")
            if not compiler:
                return False
            res = subprocess.run(
                [
                    compiler,
                    "-O3",
                    "-std=c++17",
                    "-shared",
                    "-fPIC",
                    str(_CPP_PATH),
                    "-o",
                    str(tmp_out),
                ],
                cwd=tmpdir,
                capture_output=True,
                text=True,
                timeout=120,
                check=False,
            )

        if res.returncode != 0 or not tmp_out.is_file():
            global _LOAD_ERROR
            _LOAD_ERROR = (res.stdout + "\n" + res.stderr).strip()[:600]
            return False

        # 原子写入目标缓存路径（若多进程并发竞争，已存在直接复用）
        stage_tmp = target.parent / f"{target.name}.{os.getpid()}.tmp"
        shutil.copy2(tmp_out, stage_tmp)
        try:
            os.replace(stage_tmp, target)
        except OSError:
            stage_tmp.unlink(missing_ok=True)
            if not target.is_file():
                return False
    return True


def _configure_signatures(lib: ctypes.CDLL) -> None:
    p_i32 = ctypes.POINTER(ctypes.c_int32)
    p_u32 = ctypes.POINTER(ctypes.c_uint32)

    lib.bpe_train_stage.argtypes = [
        p_i32,               # in_tokens
        p_i32,               # in_offsets
        p_u32,               # in_freqs
        ctypes.c_int32,      # num_seqs
        ctypes.c_int32,      # target_merges
        ctypes.c_int32,      # start_id
        ctypes.c_int64,      # min_count
        p_i32,               # forbidden_a
        p_i32,               # forbidden_b
        ctypes.c_int32,      # num_forbidden
        p_i32,               # out_merges_a
        p_i32,               # out_merges_b
        p_i32,               # out_final_tokens
        p_i32,               # out_final_offsets
        ctypes.c_int32,      # progress_interval
        _PROGRESS_CB_TYPE,   # progress_cb
    ]
    lib.bpe_train_stage.restype = ctypes.c_int32

    lib.bpe_train_stage2_from_chunks.argtypes = [
        p_i32,               # seg_chunk_ids
        p_i32,               # seg_chunk_offsets
        ctypes.c_int32,      # num_raw_segs
        p_i32,               # chunk_tokens
        p_i32,               # chunk_offsets
        ctypes.c_int32,      # target_merges
        ctypes.c_int32,      # start_id
        ctypes.c_int64,      # min_count
        p_i32,               # forbidden_a
        p_i32,               # forbidden_b
        ctypes.c_int32,      # num_forbidden
        p_i32,               # out_merges_a
        p_i32,               # out_merges_b
        ctypes.c_int32,      # progress_interval
        _PROGRESS_CB_TYPE,   # progress_cb
    ]
    lib.bpe_train_stage2_from_chunks.restype = ctypes.c_int32


def load_native() -> ctypes.CDLL | None:
    """加载（必要时自动编译）原生加速 DLL；失败返回 None。"""
    global _LIB_LOADED, _LIB, _LOAD_ERROR
    if _LIB_LOADED:
        return _LIB
    _LIB_LOADED = True
    try:
        path = _dll_path()
        if not path.is_file():
            if not _compile_dll(path):
                return None
        lib = ctypes.CDLL(str(path))
        _configure_signatures(lib)
        _LIB = lib
    except Exception as exc:  # noqa: BLE001
        _LOAD_ERROR = str(exc)
        _LIB = None
    return _LIB


def is_available() -> bool:
    return load_native() is not None


def last_error() -> str | None:
    return _LOAD_ERROR


def _as_i32_ptr(arr: np.ndarray | None):
    if arr is None or arr.size == 0:
        return ctypes.POINTER(ctypes.c_int32)()
    return arr.ctypes.data_as(ctypes.POINTER(ctypes.c_int32))


def _as_u32_ptr(arr: np.ndarray | None):
    if arr is None or arr.size == 0:
        return ctypes.POINTER(ctypes.c_uint32)()
    return arr.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32))


def train_stage(
    in_tokens: np.ndarray,
    in_offsets: np.ndarray,
    in_freqs: np.ndarray,
    *,
    target_merges: int,
    start_id: int,
    min_count: int = 1,
    forbidden_pairs: Iterable[tuple[int, int]] = (),
    return_final: bool = False,
    progress_interval: int = 200,
    progress_cb: Callable[[int, int, int], None] | None = None,
) -> tuple[list[tuple[int, int]], np.ndarray | None, np.ndarray | None]:
    """调用原生 C++ 内核执行单阶段 BPE 合并训练。"""
    lib = load_native()
    if lib is None:
        raise RuntimeError(f"原生 BPE 加速库不可用: {_LOAD_ERROR}")

    tokens_arr = np.ascontiguousarray(in_tokens, dtype=np.int32)
    offsets_arr = np.ascontiguousarray(in_offsets, dtype=np.int32)
    freqs_arr = np.ascontiguousarray(in_freqs, dtype=np.uint32)
    num_seqs = int(freqs_arr.shape[0])

    forb_list = list(forbidden_pairs)
    if forb_list:
        forb_a = np.ascontiguousarray([a for a, _ in forb_list], dtype=np.int32)
        forb_b = np.ascontiguousarray([b for _, b in forb_list], dtype=np.int32)
    else:
        forb_a = None
        forb_b = None

    out_a = np.empty(max(1, target_merges), dtype=np.int32)
    out_b = np.empty(max(1, target_merges), dtype=np.int32)

    if return_final:
        out_final_tokens = np.empty(max(1, int(tokens_arr.shape[0])), dtype=np.int32)
        out_final_offsets = np.empty(num_seqs + 1, dtype=np.int32)
    else:
        out_final_tokens = None
        out_final_offsets = None

    c_cb = (
        _PROGRESS_CB_TYPE(lambda done, total, best_c: progress_cb(int(done), int(total), int(best_c)))
        if progress_cb is not None
        else _PROGRESS_CB_TYPE()
    )

    actual = lib.bpe_train_stage(
        _as_i32_ptr(tokens_arr),
        _as_i32_ptr(offsets_arr),
        _as_u32_ptr(freqs_arr),
        ctypes.c_int32(num_seqs),
        ctypes.c_int32(target_merges),
        ctypes.c_int32(start_id),
        ctypes.c_int64(min_count),
        _as_i32_ptr(forb_a),
        _as_i32_ptr(forb_b),
        ctypes.c_int32(len(forb_list)),
        _as_i32_ptr(out_a),
        _as_i32_ptr(out_b),
        _as_i32_ptr(out_final_tokens) if return_final else ctypes.POINTER(ctypes.c_int32)(),
        _as_i32_ptr(out_final_offsets) if return_final else ctypes.POINTER(ctypes.c_int32)(),
        ctypes.c_int32(progress_interval if progress_cb is not None else 0),
        c_cb,
    )
    if actual < 0:
        raise RuntimeError(f"bpe_train_stage 执行失败（返回码 {actual}）")

    merges = list(zip(out_a[:actual].tolist(), out_b[:actual].tolist()))
    if return_final and out_final_tokens is not None and out_final_offsets is not None:
        used = int(out_final_offsets[num_seqs])
        return merges, out_final_tokens[:used].copy(), out_final_offsets
    return merges, None, None


def train_stage2_from_chunks(
    seg_chunk_ids: np.ndarray,
    seg_chunk_offsets: np.ndarray,
    chunk_tokens: np.ndarray,
    chunk_offsets: np.ndarray,
    *,
    target_merges: int,
    start_id: int,
    min_count: int = 1,
    forbidden_pairs: Iterable[tuple[int, int]] = (),
    progress_interval: int = 100,
    progress_cb: Callable[[int, int, int], None] | None = None,
) -> list[tuple[int, int]]:
    """展开 Stage-1 块结果为去重 Stage-2 序列并在原生 C++ 中执行 Stage-2 合并。"""
    lib = load_native()
    if lib is None:
        raise RuntimeError(f"原生 BPE 加速库不可用: {_LOAD_ERROR}")

    seg_ids_arr = np.ascontiguousarray(seg_chunk_ids, dtype=np.int32)
    seg_off_arr = np.ascontiguousarray(seg_chunk_offsets, dtype=np.int32)
    chk_tok_arr = np.ascontiguousarray(chunk_tokens, dtype=np.int32)
    chk_off_arr = np.ascontiguousarray(chunk_offsets, dtype=np.int32)
    num_raw_segs = int(seg_off_arr.shape[0]) - 1

    forb_list = list(forbidden_pairs)
    if forb_list:
        forb_a = np.ascontiguousarray([a for a, _ in forb_list], dtype=np.int32)
        forb_b = np.ascontiguousarray([b for _, b in forb_list], dtype=np.int32)
    else:
        forb_a = None
        forb_b = None

    out_a = np.empty(max(1, target_merges), dtype=np.int32)
    out_b = np.empty(max(1, target_merges), dtype=np.int32)

    c_cb = (
        _PROGRESS_CB_TYPE(lambda done, total, best_c: progress_cb(int(done), int(total), int(best_c)))
        if progress_cb is not None
        else _PROGRESS_CB_TYPE()
    )

    actual = lib.bpe_train_stage2_from_chunks(
        _as_i32_ptr(seg_ids_arr),
        _as_i32_ptr(seg_off_arr),
        ctypes.c_int32(num_raw_segs),
        _as_i32_ptr(chk_tok_arr),
        _as_i32_ptr(chk_off_arr),
        ctypes.c_int32(target_merges),
        ctypes.c_int32(start_id),
        ctypes.c_int64(min_count),
        _as_i32_ptr(forb_a),
        _as_i32_ptr(forb_b),
        ctypes.c_int32(len(forb_list)),
        _as_i32_ptr(out_a),
        _as_i32_ptr(out_b),
        ctypes.c_int32(progress_interval if progress_cb is not None else 0),
        c_cb,
    )
    if actual < 0:
        raise RuntimeError(f"bpe_train_stage2_from_chunks 执行失败（返回码 {actual}）")
    return list(zip(out_a[:actual].tolist(), out_b[:actual].tolist()))
