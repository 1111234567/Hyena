# -*- coding: utf-8 -*-
"""零第三方依赖 NVRTC CUDA C++ 弹性压槽全 MHA 与共享 MQA 原文微注意核模块。

契约 B（Loop-Omni v0.3.0）：
1. 导出函数：
   - `slot_mha_available() -> bool`
   - `get_slot_mha_kernel_info(head_dim=None, arch=None) -> dict`
   - `compile_slot_mha_offline(arch=None) -> dict`
   - `slot_compress_and_attn_eager(...)`
   - `slot_compress_and_attn(...)`
   - `raw_mqa_micro_attn_eager(...)`
   - `raw_mqa_micro_attn(...)`
2. 核心红线对齐：
   - `frame_id < 0`（统一 `-1`）表示纯文本/音频非图像帧仅走因果，`frame_id >= 0` 表示同帧双向可见；
   - `query_indices` / `query_pos` 遇 `< 0`（`-1` 哨兵填充）安全跳过，输出 0 且零梯度；
   - `slot_compress_and_attn`：
     - 前向硬开槽 `b = (sigmoid(u_b) >= 0.5) | forced_open | rand_open`，`w_eff = b + (1 - b) * sigmoid(w_raw)`；
     - 5 元组仿射扫描压实闭槽，`age` 严格按位置个数计数（`<= m_max=64`）；静态 Arena `S_cap = ceil(s_cap_ratio * 0.25 * B * H * T)` 溢出时就地并入尾槽（记录 `overflow_count` 零崩）；
     - 读侧质量守恒：已封存因果/同帧合法槽 + 开放尾槽（自身质量 `m` 绝不写 0）+ 常数 Sink `sink_sigma` + 默认 `SSMax` 对数槽数缩放；
     - 反向红线：① 仅在 `forced_open == 0` 的 `b=1` 位置传导有限差分合并 STE 梯度（绝不写 `b=0` 绝对值伪梯度）；② `∂L/∂w` 同时累加“封存槽”和“开放尾槽（前缀均值读取）”双路径；③ `aux` 返回 `slot_starts`, `slot_lens`, `slot_disp`, `slot_head_offs`, `top_slot_starts`, `top_slot_lens`, `top_slot_alpha`, `top_slot_disp`, `hard_rate_layer`, `hard_rate_per_head`, `overflow_count`（全张量零 `.item()`）。
   - `raw_mqa_micro_attn`：
     - `group_size=16` 仅用于 SMEM 合并访存加载（并集上限 256 / 分块流式兼容更长并集），Softmax 内部每个查询仅对自身独立选中的 `top_k_raw` 槽内且满足 `(idx < q_pos || (q_frame >= 0 && frame_id[idx] == q_frame)) && doc_id[idx] == doc_id[q_pos]` 的原文词分配非零权重，实现 `G=16` 与 `G=1` 数学等价（误差 `< 1e-5`）；
     - 常数空槽 `theta_raw` + 中心化路由 STE `lambda_route * (log(alpha) - sg(log(alpha)))`。
"""
from __future__ import annotations

import ctypes
import glob
import hashlib
import math
import os
import struct
import tempfile
import threading
from pathlib import Path
from typing import Any

import torch

# ---------------------------------------------------------------------------
# CUDA Driver API / NVRTC ctypes 封装
# ---------------------------------------------------------------------------

CU_FUNC_ATTRIBUTE_MAX_THREADS_PER_BLOCK = 0
CU_FUNC_ATTRIBUTE_SHARED_SIZE_BYTES = 1
CU_FUNC_ATTRIBUTE_CONST_SIZE_BYTES = 2
CU_FUNC_ATTRIBUTE_LOCAL_SIZE_BYTES = 3
CU_FUNC_ATTRIBUTE_NUM_REGS = 4

_INIT_LOCK = threading.Lock()
_CUDA_INITIALIZED = False
_NVRTC_LIB = None
_NVRTC_PATH: str | None = None
_NVRTC_VERSION: tuple[int, int] | None = None
_CU_LIB = None
_CU_LAUNCH = None
_CU_CONTEXT = ctypes.c_void_p()
_CU_TLS = threading.local()
_DEVICE_CAP_CACHE: dict[int, tuple[int, int]] = {}
_SLOT_KERNEL_CACHE: dict[tuple[int, int, int], dict[str, Any]] = {}
_RAW_KERNEL_CACHE: dict[tuple[int, int], dict[str, Any]] = {}


class _LaunchScratch:
    """线程私有零分配 cuLaunchKernel 参数槽缓冲。"""

    __slots__ = ("u64", "i32", "f32", "ptrs_arr", "u64_addr", "i32_addr", "f32_addr")

    def __init__(self) -> None:
        self.u64 = [ctypes.c_uint64(0) for _ in range(38)]
        self.i32 = [ctypes.c_int32(0) for _ in range(16)]
        self.f32 = [ctypes.c_float(0.0) for _ in range(4)]
        self.ptrs_arr = (ctypes.c_void_p * 56)()
        self.u64_addr = [ctypes.addressof(x) for x in self.u64]
        self.i32_addr = [ctypes.addressof(x) for x in self.i32]
        self.f32_addr = [ctypes.addressof(x) for x in self.f32]


def _get_scratch() -> _LaunchScratch:
    sc = getattr(_CU_TLS, "scratch", None)
    if sc is None:
        sc = _LaunchScratch()
        _CU_TLS.scratch = sc
    return sc


def _device_cap(device: torch.device) -> tuple[int, int]:
    idx = 0 if device.index is None else int(device.index)
    cap = _DEVICE_CAP_CACHE.get(idx)
    if cap is None:
        cap = torch.cuda.get_device_capability(device)
        _DEVICE_CAP_CACHE[idx] = cap
    return cap


def _parse_arch(arch: Any) -> tuple[int, int]:
    if arch is None:
        env = os.environ.get("LOOP_OMNI_NVRTC_ARCH", "").strip()
        if env:
            arch = env
        elif torch.cuda.is_available():
            return torch.cuda.get_device_capability()
        else:
            return (8, 9)
    if isinstance(arch, (tuple, list)) and len(arch) == 2:
        return int(arch[0]), int(arch[1])
    if isinstance(arch, int):
        return arch // 10, arch % 10
    s = str(arch).strip().lower()
    for prefix in ("sm_", "compute_"):
        if s.startswith(prefix):
            s = s[len(prefix):]
    if "." in s:
        p = s.split(".", 1)
        return int(p[0]), int(p[1])
    val = int(s)
    return val // 10, val % 10


def _find_nvrtc_dll() -> str:
    torch_lib = Path(torch.__file__).resolve().parent / "lib"
    candidates: list[str] = []
    if os.name == "nt":
        if torch_lib.is_dir():
            candidates.extend(sorted(glob.glob(str(torch_lib / "nvrtc64_*.dll"))))
        cuda_path = os.environ.get("CUDA_PATH", "")
        if cuda_path:
            candidates.extend(
                sorted(glob.glob(str(Path(cuda_path) / "bin" / "**" / "nvrtc64_*.dll"), recursive=True))
            )
        candidates.extend(
            sorted(glob.glob(r"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\**\nvrtc64_*.dll", recursive=True))
        )
    else:
        if torch_lib.is_dir():
            candidates.extend(sorted(glob.glob(str(torch_lib / "libnvrtc.so*"))))
        candidates.extend(["libnvrtc.so"])

    for p in candidates:
        base = os.path.basename(p).lower()
        if "builtins" in base or "caffe2" in base or ".alt." in base:
            continue
        if Path(p).exists() or os.name != "nt":
            return p
    raise RuntimeError("未找到可用的 NVRTC 动态库（nvrtc64_*.dll / libnvrtc.so）")


def _load_nvrtc_only():
    global _NVRTC_LIB, _NVRTC_PATH, _NVRTC_VERSION
    if _NVRTC_LIB is not None:
        return _NVRTC_LIB
    with _INIT_LOCK:
        if _NVRTC_LIB is not None:
            return _NVRTC_LIB
        nvrtc_path = _find_nvrtc_dll()
        if os.name == "nt" and hasattr(os, "add_dll_directory"):
            nvrtc_dir = str(Path(nvrtc_path).resolve().parent)
            if os.path.isdir(nvrtc_dir):
                os.add_dll_directory(nvrtc_dir)
        nvrtc = ctypes.CDLL(nvrtc_path) if os.name != "nt" else ctypes.WinDLL(nvrtc_path)

        nvrtc.nvrtcVersion.argtypes = [ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_int)]
        nvrtc.nvrtcVersion.restype = ctypes.c_int
        nvrtc.nvrtcGetErrorString.argtypes = [ctypes.c_int]
        nvrtc.nvrtcGetErrorString.restype = ctypes.c_char_p
        nvrtc.nvrtcCreateProgram.argtypes = [
            ctypes.POINTER(ctypes.c_void_p),
            ctypes.c_char_p,
            ctypes.c_char_p,
            ctypes.c_int,
            ctypes.c_void_p,
            ctypes.c_void_p,
        ]
        nvrtc.nvrtcCreateProgram.restype = ctypes.c_int
        nvrtc.nvrtcDestroyProgram.argtypes = [ctypes.POINTER(ctypes.c_void_p)]
        nvrtc.nvrtcDestroyProgram.restype = ctypes.c_int
        nvrtc.nvrtcCompileProgram.argtypes = [
            ctypes.c_void_p,
            ctypes.c_int,
            ctypes.POINTER(ctypes.c_char_p),
        ]
        nvrtc.nvrtcCompileProgram.restype = ctypes.c_int
        nvrtc.nvrtcGetProgramLogSize.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_size_t)]
        nvrtc.nvrtcGetProgramLogSize.restype = ctypes.c_int
        nvrtc.nvrtcGetProgramLog.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
        nvrtc.nvrtcGetProgramLog.restype = ctypes.c_int
        nvrtc.nvrtcGetPTXSize.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_size_t)]
        nvrtc.nvrtcGetPTXSize.restype = ctypes.c_int
        nvrtc.nvrtcGetPTX.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
        nvrtc.nvrtcGetPTX.restype = ctypes.c_int
        if hasattr(nvrtc, "nvrtcGetCUBINSize") and hasattr(nvrtc, "nvrtcGetCUBIN"):
            nvrtc.nvrtcGetCUBINSize.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_size_t)]
            nvrtc.nvrtcGetCUBINSize.restype = ctypes.c_int
            nvrtc.nvrtcGetCUBIN.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
            nvrtc.nvrtcGetCUBIN.restype = ctypes.c_int

        maj, min_ = ctypes.c_int(), ctypes.c_int()
        rc = nvrtc.nvrtcVersion(ctypes.byref(maj), ctypes.byref(min_))
        if rc != 0:
            raise RuntimeError(f"nvrtcVersion 调用失败：{rc}")
        _NVRTC_LIB = nvrtc
        _NVRTC_PATH = nvrtc_path
        _NVRTC_VERSION = (maj.value, min_.value)
        return nvrtc


def _init_cuda_and_nvrtc() -> None:
    global _CUDA_INITIALIZED, _CU_LIB, _CU_LAUNCH
    if _CUDA_INITIALIZED:
        return
    _load_nvrtc_only()
    with _INIT_LOCK:
        if _CUDA_INITIALIZED:
            return
        cu = ctypes.CDLL("libcuda.so") if os.name != "nt" else ctypes.WinDLL("nvcuda.dll")

        cu.cuInit.argtypes = [ctypes.c_uint]
        cu.cuInit.restype = ctypes.c_int
        cu.cuCtxGetCurrent.argtypes = [ctypes.POINTER(ctypes.c_void_p)]
        cu.cuCtxGetCurrent.restype = ctypes.c_int
        cu.cuDevicePrimaryCtxRetain.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_int]
        cu.cuDevicePrimaryCtxRetain.restype = ctypes.c_int
        cu.cuCtxSetCurrent.argtypes = [ctypes.c_void_p]
        cu.cuCtxSetCurrent.restype = ctypes.c_int
        cu.cuModuleLoadData.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_void_p]
        cu.cuModuleLoadData.restype = ctypes.c_int
        cu.cuModuleUnload.argtypes = [ctypes.c_void_p]
        cu.cuModuleUnload.restype = ctypes.c_int
        cu.cuModuleGetFunction.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_void_p, ctypes.c_char_p]
        cu.cuModuleGetFunction.restype = ctypes.c_int
        cu.cuFuncGetAttribute.argtypes = [ctypes.POINTER(ctypes.c_int), ctypes.c_int, ctypes.c_void_p]
        cu.cuFuncGetAttribute.restype = ctypes.c_int
        cu.cuLaunchKernel.argtypes = [
            ctypes.c_void_p,
            ctypes.c_uint, ctypes.c_uint, ctypes.c_uint,
            ctypes.c_uint, ctypes.c_uint, ctypes.c_uint,
            ctypes.c_uint,
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_void_p),
            ctypes.c_void_p,
        ]
        cu.cuLaunchKernel.restype = ctypes.c_int

        rc = cu.cuInit(0)
        if rc != 0:
            raise RuntimeError(f"cuInit 失败：{rc}")

        torch.cuda.init()
        _ = torch.empty(1, device="cuda")
        rc = cu.cuCtxGetCurrent(ctypes.byref(_CU_CONTEXT))
        if rc != 0 or not _CU_CONTEXT.value:
            dev = torch.cuda.current_device()
            rc = cu.cuDevicePrimaryCtxRetain(ctypes.byref(_CU_CONTEXT), dev)
            if rc != 0:
                raise RuntimeError(f"cuDevicePrimaryCtxRetain 失败：{rc}")
            cu.cuCtxSetCurrent(_CU_CONTEXT)

        _CU_LIB = cu
        _CU_LAUNCH = cu.cuLaunchKernel
        _CU_TLS.ctx_bound = True
        _CUDA_INITIALIZED = True


def _ensure_thread_ctx() -> None:
    if getattr(_CU_TLS, "ctx_bound", False):
        return
    cur = ctypes.c_void_p()
    rc = _CU_LIB.cuCtxGetCurrent(ctypes.byref(cur))
    if rc != 0 or not cur.value:
        rc = _CU_LIB.cuCtxSetCurrent(_CU_CONTEXT)
        if rc != 0:
            raise RuntimeError(f"cuCtxSetCurrent 失败：{rc}")
    _CU_TLS.ctx_bound = True


def _cache_dir() -> Path:
    env = os.environ.get("NVRTC_CACHE_DIR", "").strip()
    if env:
        return Path(env)
    return Path(tempfile.gettempdir()) / "nvrtc_cache"


def _parse_cubin_elf_metrics(cubin: bytes) -> dict[str, dict[str, int]]:
    if len(cubin) < 64 or cubin[:4] != b"\x7fELF" or cubin[4] != 2:
        return {}
    e_shoff = struct.unpack_from("<Q", cubin, 40)[0]
    e_shentsize, e_shnum, e_shstrndx = struct.unpack_from("<HHH", cubin, 58)
    if e_shoff == 0 or e_shnum == 0 or e_shstrndx >= e_shnum:
        return {}

    sections: list[tuple[int, int, int, int, int, int]] = []
    for i in range(e_shnum):
        off = e_shoff + i * e_shentsize
        sh_name, sh_type = struct.unpack_from("<II", cubin, off)
        sh_offset, sh_size = struct.unpack_from("<QQ", cubin, off + 24)
        sh_link, sh_info = struct.unpack_from("<II", cubin, off + 40)
        sections.append((sh_name, sh_type, sh_offset, sh_size, sh_link, sh_info))

    str_off = sections[e_shstrndx][2]
    str_sz = sections[e_shstrndx][3]
    shstrtab = cubin[str_off:str_off + str_sz]

    def _sec_name(idx: int) -> str:
        end = shstrtab.find(b"\x00", idx)
        return shstrtab[idx:end].decode("ascii", "replace") if end >= 0 else ""

    sym_names_by_sec: dict[int, dict[int, str]] = {}
    for sec_i, (sh_name, sh_type, sh_offset, sh_size, sh_link, _sh_info) in enumerate(sections):
        if sh_type == 2 or _sec_name(sh_name) == ".symtab":  # SHT_SYMTAB
            if 0 <= sh_link < e_shnum and sh_size >= 24:
                _, _, str_o, str_s, _, _ = sections[sh_link]
                strtab = cubin[str_o:str_o + str_s]
                n_syms = sh_size // 24
                smap: dict[int, str] = {}
                for si in range(n_syms):
                    st_name = struct.unpack_from("<I", cubin, sh_offset + si * 24)[0]
                    end = strtab.find(b"\x00", st_name)
                    smap[si] = strtab[st_name:end].decode("ascii", "replace") if end >= 0 else ""
                sym_names_by_sec[sec_i] = smap

    metrics: dict[str, dict[str, int]] = {}
    for sh_name, _sh_type, sh_offset, sh_size, sh_link, sh_info in sections:
        name = _sec_name(sh_name)
        if name.startswith(".text."):
            kname = name[len(".text."):]
            entry = metrics.setdefault(kname, {"regs": 0, "shared_bytes": 0, "local_spill_bytes": 0})
            entry["regs"] = max(entry["regs"], (sh_info >> 24) & 0xFF)
        elif name.startswith(".nv.shared."):
            kname = name[len(".nv.shared."):]
            entry = metrics.setdefault(kname, {"regs": 0, "shared_bytes": 0, "local_spill_bytes": 0})
            entry["shared_bytes"] = int(sh_size)
        elif name.startswith(".nv.local."):
            kname = name[len(".nv.local."):]
            entry = metrics.setdefault(kname, {"regs": 0, "shared_bytes": 0, "local_spill_bytes": 0})
            entry["local_spill_bytes"] = max(entry["local_spill_bytes"], int(sh_size))
        elif name == ".nv.info":
            smap = sym_names_by_sec.get(sh_link, {})
            data = cubin[sh_offset:sh_offset + sh_size]
            pos = 0
            while pos + 4 <= len(data):
                fmt, attr, val_or_sz = struct.unpack_from("<BBH", data, pos)
                pos += 4
                if fmt == 4:
                    payload = data[pos:pos + val_or_sz]
                    pos += val_or_sz
                    if len(payload) >= 8 and attr in (0x11, 0x12, 0x2F):
                        sym_idx, val = struct.unpack_from("<II", payload, 0)
                        kname = smap.get(sym_idx, "")
                        if kname in metrics or (kname and not kname.startswith("$")):
                            entry = metrics.setdefault(kname, {"regs": 0, "shared_bytes": 0, "local_spill_bytes": 0})
                            if attr == 0x2F:
                                entry["regs"] = max(entry["regs"], int(val))
                            else:
                                entry["local_spill_bytes"] = max(entry["local_spill_bytes"], int(val))
                elif fmt in (1, 2, 3):
                    pass
                else:
                    break
        elif name.startswith(".nv.info."):
            kname = name[len(".nv.info."):]
            entry = metrics.setdefault(kname, {"regs": 0, "shared_bytes": 0, "local_spill_bytes": 0})
            data = cubin[sh_offset:sh_offset + sh_size]
            pos = 0
            while pos + 4 <= len(data):
                fmt, attr, val_or_sz = struct.unpack_from("<BBH", data, pos)
                pos += 4
                if fmt == 4:
                    payload = data[pos:pos + val_or_sz]
                    pos += val_or_sz
                    if attr == 0x11 and len(payload) >= 4:
                        frame_sz = struct.unpack_from("<I", payload, 4 if len(payload) >= 8 else 0)[0]
                        entry["local_spill_bytes"] = max(entry["local_spill_bytes"], int(frame_sz))
                    elif attr == 0x12 and len(payload) >= 8:
                        st_sz = struct.unpack_from("<I", payload, 4)[0]
                        entry["local_spill_bytes"] = max(entry["local_spill_bytes"], int(st_sz))
                    elif attr == 0x2F and len(payload) >= 8:
                        reg_cnt = struct.unpack_from("<I", payload, 4)[0]
                        entry["regs"] = max(entry["regs"], int(reg_cnt))
                elif fmt in (1, 2, 3):
                    pass
                else:
                    break
    return metrics


def _compile_source_offline(
    source: str,
    sm_major: int,
    sm_minor: int,
    flags: list[str],
    *,
    tag: str,
    prefer_cubin: bool = True,
    use_cache: bool = True,
) -> tuple[bytes, str, bool, str]:
    nvrtc = _load_nvrtc_only()
    disable_cache = (not use_cache) or (os.environ.get("NVRTC_DISABLE_CACHE", "0") == "1")

    key_payload = (
        f"tag={tag}|nvrtc={_NVRTC_VERSION}|torch_cuda={torch.version.cuda}|"
        f"sm={sm_major}{sm_minor}|flags={' '.join(flags)}|\n{source}"
    )
    digest = hashlib.sha256(key_payload.encode("utf-8")).hexdigest()
    cdir = _cache_dir()
    cubin_path = cdir / f"{tag}_{digest}.cubin"
    ptx_path = cdir / f"{tag}_{digest}.ptx"

    if not disable_cache:
        if prefer_cubin and cubin_path.is_file():
            return cubin_path.read_bytes(), "cubin", True, ""
        if (not prefer_cubin) and ptx_path.is_file():
            return ptx_path.read_bytes(), "ptx", True, ""
        if prefer_cubin and ptx_path.is_file():
            return ptx_path.read_bytes(), "ptx", True, ""

    can_cubin = prefer_cubin and hasattr(nvrtc, "nvrtcGetCUBINSize") and hasattr(nvrtc, "nvrtcGetCUBIN")
    attempts: list[tuple[str, list[str]]] = []
    if can_cubin:
        attempts.append(("cubin", [f"--gpu-architecture=sm_{sm_major}{sm_minor}", *flags]))
    attempts.append(("ptx", [f"--gpu-architecture=compute_{sm_major}{sm_minor}", *flags]))

    last_err = ""
    for kind, opts in attempts:
        prog = ctypes.c_void_p()
        src_bytes = source.encode("utf-8")
        prog_name = f"{tag}_kernel.cu".encode("utf-8")
        rc = nvrtc.nvrtcCreateProgram(ctypes.byref(prog), src_bytes, prog_name, 0, None, None)
        if rc != 0:
            raise RuntimeError(f"nvrtcCreateProgram ({tag}) 失败：{rc}")
        try:
            c_opts = (ctypes.c_char_p * len(opts))(*[o.encode("utf-8") for o in opts])
            rc = nvrtc.nvrtcCompileProgram(prog, len(opts), c_opts)
            log_sz = ctypes.c_size_t()
            nvrtc.nvrtcGetProgramLogSize(prog, ctypes.byref(log_sz))
            log_text = ""
            if log_sz.value > 1:
                log_buf = ctypes.create_string_buffer(log_sz.value)
                nvrtc.nvrtcGetProgramLog(prog, ctypes.cast(log_buf, ctypes.c_void_p))
                log_text = log_buf.value.decode("utf-8", "replace").strip()

            if rc != 0:
                last_err = (
                    f"{tag}/{kind} 编译失败 ({nvrtc.nvrtcGetErrorString(rc).decode('utf-8', 'replace')}):\n"
                    f"{log_text}"
                )
                continue

            sz = ctypes.c_size_t()
            if kind == "cubin":
                rc = nvrtc.nvrtcGetCUBINSize(prog, ctypes.byref(sz))
                if rc != 0 or sz.value == 0:
                    last_err = f"nvrtcGetCUBINSize 失败：{rc}"
                    continue
                buf = (ctypes.c_ubyte * sz.value)()
                rc = nvrtc.nvrtcGetCUBIN(prog, ctypes.cast(buf, ctypes.c_void_p))
                if rc != 0:
                    last_err = f"nvrtcGetCUBIN 失败：{rc}"
                    continue
                raw = bytes(buf)
                target_path = cubin_path
            else:
                rc = nvrtc.nvrtcGetPTXSize(prog, ctypes.byref(sz))
                if rc != 0 or sz.value == 0:
                    last_err = f"nvrtcGetPTXSize 失败：{rc}"
                    continue
                buf = (ctypes.c_ubyte * sz.value)()
                rc = nvrtc.nvrtcGetPTX(prog, ctypes.cast(buf, ctypes.c_void_p))
                if rc != 0:
                    last_err = f"nvrtcGetPTX 失败：{rc}"
                    continue
                raw = bytes(buf)
                target_path = ptx_path

            if not disable_cache:
                cdir.mkdir(parents=True, exist_ok=True)
                tmp = target_path.with_name(f"{target_path.name}.{os.getpid()}.{threading.get_ident()}.tmp")
                tmp.write_bytes(raw)
                os.replace(tmp, target_path)
            return raw, kind, False, log_text
        finally:
            nvrtc.nvrtcDestroyProgram(ctypes.byref(prog))

    raise RuntimeError(f"NVRTC 编译 ({tag}) 全部失败：\n{last_err}")


def _compile_with_cache(source: str, sm_major: int, sm_minor: int, flags: list[str], *, tag: str) -> tuple[bytes, str, bool]:
    _init_cuda_and_nvrtc()
    raw, kind, hit, _ = _compile_source_offline(source, sm_major, sm_minor, flags, tag=tag, prefer_cubin=True, use_cache=True)
    return raw, kind, hit


def _launch_raw(
    fn: ctypes.c_void_p,
    gx: int,
    gy: int,
    gz: int,
    bx: int,
    by: int,
    bz: int,
    stream_ptr: int,
    c_params: Any,
) -> None:
    if not getattr(_CU_TLS, "ctx_bound", False):
        _ensure_thread_ctx()
    rc = _CU_LAUNCH(fn, gx, gy, gz, bx, by, bz, 0, stream_ptr, c_params, None)
    if rc == 201:
        _CU_TLS.ctx_bound = False
        _ensure_thread_ctx()
        rc = _CU_LAUNCH(fn, gx, gy, gz, bx, by, bz, 0, stream_ptr, c_params, None)
    if rc != 0:
        raise RuntimeError(f"cuLaunchKernel 失败：{rc}")


# ---------------------------------------------------------------------------
# NVRTC CUDA C++ 核源码：Slot MHA 压槽与 Raw MQA 微注意
# ---------------------------------------------------------------------------

_COMMON_IO_HEADER = r"""
static __device__ __forceinline__ float load_elem(const void* base, long long idx, int dtype_code) {
    if (dtype_code == 0) {
        return reinterpret_cast<const float*>(base)[idx];
    } else if (dtype_code == 1) {
        unsigned short h = reinterpret_cast<const unsigned short*>(base)[idx];
        return __uint_as_float(((unsigned int)h) << 16);
    } else {
        unsigned short h = reinterpret_cast<const unsigned short*>(base)[idx];
        float r;
        asm("cvt.f32.f16 %0, %1;" : "=f"(r) : "h"(h));
        return r;
    }
}

static __device__ __forceinline__ void store_elem(void* base, long long idx, float val, int dtype_code) {
    if (dtype_code == 0) {
        reinterpret_cast<float*>(base)[idx] = val;
    } else if (dtype_code == 1) {
        unsigned short h;
        asm("cvt.rn.bf16.f32 %0, %1;" : "=h"(h) : "f"(val));
        reinterpret_cast<unsigned short*>(base)[idx] = h;
    } else {
        unsigned short h;
        asm("cvt.rn.f16.f32 %0, %1;" : "=h"(h) : "f"(val));
        reinterpret_cast<unsigned short*>(base)[idx] = h;
    }
}

static __device__ __forceinline__ float sigmoid_f32(float u) {
    if (u >= 0.0f) {
        return 1.0f / (1.0f + expf(-u));
    } else {
        const float e = expf(u);
        return e / (1.0f + e);
    }
}

static __device__ __forceinline__ float warp_sum_32(float v) {
    v += __shfl_xor_sync(0xffffffffu, v, 16);
    v += __shfl_xor_sync(0xffffffffu, v, 8);
    v += __shfl_xor_sync(0xffffffffu, v, 4);
    v += __shfl_xor_sync(0xffffffffu, v, 2);
    v += __shfl_xor_sync(0xffffffffu, v, 1);
    return v;
}
"""

_SLOT_CUDA_SOURCE = _COMMON_IO_HEADER + r"""
#ifndef HEAD_DIM
#define HEAD_DIM 64
#endif

#ifndef TOP_K
#define TOP_K 4
#endif

#define SLOT_TILE 16

// Kernel 1a: 每 (b, h) 统计闭槽需求与硬开槽率
extern "C" __global__ __launch_bounds__(32) void slot_count_heads_kernel(
    const float* __restrict__ u_b,
    const unsigned char* __restrict__ forced_open,
    const unsigned char* __restrict__ rand_open,
    const int* __restrict__ doc_id,
    const int* __restrict__ frame_id,
    int* __restrict__ raw_n_closed,
    float* __restrict__ head_hard_cnt,
    float* __restrict__ head_nonforced_cnt,
    int B,
    int T,
    int H,
    int m_max
) {
    if (threadIdx.x != 0) return;
    const int bh = blockIdx.x;
    const int b = bh / H;
    const int h = bh - b * H;
    (void)B;

    int cur_age = 0;
    int closed_cnt = 0;
    int hard_cnt = 0;
    int nonf_cnt = 0;
    int prev_doc = 0;
    int prev_frame = -1;

    for (int t = 0; t < T; ++t) {
        const long long bt = (long long)b * T + t;
        const long long bth = bt * H + h;
        const int cur_doc = doc_id[bt];
        const int cur_frame = frame_id[bt];
        const bool doc_chg = (t > 0) && (cur_doc != prev_doc);
        const bool frm_chg = (t > 0) && (cur_frame != prev_frame);
        const bool age_frc = (t > 0) && (cur_age >= m_max);
        const bool eff_forced = (t == 0) || doc_chg || frm_chg || age_frc || (forced_open[bth] != 0);
        const float pb = sigmoid_f32(u_b[bth]);
        const bool hard_bit = (pb >= 0.5f);
        const bool b_open = hard_bit || eff_forced || (rand_open[bth] != 0);

        if (!eff_forced) {
            nonf_cnt += 1;
            if (hard_bit) hard_cnt += 1;
        }
        if (t > 0 && b_open) {
            closed_cnt += 1;
        }
        cur_age = b_open ? 1 : (cur_age + 1);
        prev_doc = cur_doc;
        prev_frame = cur_frame;
    }
    raw_n_closed[bh] = closed_cnt;
    head_hard_cnt[bh] = (float)hard_cnt;
    head_nonforced_cnt[bh] = (float)nonf_cnt;
}

// Kernel 1b: 单 CTA 规划 Arena 偏移、溢出统计、硬开槽率与 LPT 排序
extern "C" __global__ __launch_bounds__(128) void slot_plan_arena_kernel(
    const int* __restrict__ raw_n_closed,
    const float* __restrict__ head_hard_cnt,
    const float* __restrict__ head_nonf_cnt,
    int* __restrict__ head_offs,
    int* __restrict__ cap_bh,
    int* __restrict__ overflow_count_out,
    float* __restrict__ hard_rate_layer_out,
    float* __restrict__ hard_rate_head_out,
    int* __restrict__ slot_starts,
    int* __restrict__ slot_lens,
    float* __restrict__ slot_disp,
    int* __restrict__ sorted_bh_list,
    int* __restrict__ worklist_cursor,
    int B,
    int H,
    int S_cap
) {
    const int tid = threadIdx.x;
    const int BH = B * H;

    if (tid == 0) {
        const int per_bh_cap = max(1, S_cap / max(1, BH));
        long long ovf = 0;
        int off = 0;
        head_offs[0] = 0;
        for (int bh = 0; bh < BH; ++bh) {
            const int raw_c = raw_n_closed[bh];
            const int c = (raw_c <= per_bh_cap) ? raw_c : per_bh_cap;
            if (raw_c > per_bh_cap) {
                ovf += (long long)(raw_c - per_bh_cap);
            }
            cap_bh[bh] = c;
            off += c;
            head_offs[bh + 1] = off;
        }
        *overflow_count_out = (int)ovf;

        float tot_hard = 0.0f;
        float tot_nonf = 0.0f;
        for (int h = 0; h < H; ++h) {
            float hh = 0.0f;
            float hn = 0.0f;
            for (int b = 0; b < B; ++b) {
                const int bh = b * H + h;
                hh += head_hard_cnt[bh];
                hn += head_nonf_cnt[bh];
            }
            hard_rate_head_out[h] = hh / fmaxf(hn, 1.0f);
            tot_hard += hh;
            tot_nonf += hn;
        }
        *hard_rate_layer_out = tot_hard / fmaxf(tot_nonf, 1.0f);

        for (int i = 0; i < BH; ++i) {
            sorted_bh_list[i] = i;
        }
        for (int i = 0; i < BH; ++i) {
            int best = i;
            int best_n = cap_bh[sorted_bh_list[i]];
            for (int j = i + 1; j < BH; ++j) {
                const int nj = cap_bh[sorted_bh_list[j]];
                if (nj > best_n) {
                    best_n = nj;
                    best = j;
                }
            }
            const int tmp = sorted_bh_list[i];
            sorted_bh_list[i] = sorted_bh_list[best];
            sorted_bh_list[best] = tmp;
        }
        *worklist_cursor = 0;
    }
    __syncthreads();

    const int used_end = head_offs[BH];
    for (int s = used_end + tid; s < S_cap; s += 128) {
        slot_starts[s] = -1;
        slot_lens[s] = 0;
        slot_disp[s] = 0.0f;
    }
}

// Kernel 1c: 5 元组仿射扫描压实闭槽并保存每 64 步 Tail_ckpt
extern "C" __global__ __launch_bounds__(128) void slot_scan_compact_fwd_kernel(
    const void* __restrict__ k_in,
    const void* __restrict__ v_in,
    const float* __restrict__ u_b,
    const float* __restrict__ w_raw,
    const unsigned char* __restrict__ forced_open,
    const unsigned char* __restrict__ rand_open,
    const int* __restrict__ doc_id,
    const int* __restrict__ frame_id,
    const int* __restrict__ head_offs,
    const int* __restrict__ cap_bh,
    float* __restrict__ K_slot,
    float* __restrict__ V_slot,
    float* __restrict__ M_slot,
    int* __restrict__ slot_starts,
    int* __restrict__ slot_lens,
    float* __restrict__ slot_disp,
    int* __restrict__ slot_docs,
    int* __restrict__ slot_frames,
    float* __restrict__ Tail_ckpt,
    unsigned char* __restrict__ b_flags,
    float* __restrict__ w_eff_buf,
    float* __restrict__ w_sig_buf,
    float* __restrict__ p_b_buf,
    int B,
    int T,
    int H,
    int m_max,
    int n_ckpt,
    int dtype_code
) {
    __shared__ float sh_k_nrm2;
    __shared__ float sh_cur_m;
    __shared__ float sh_cur_Q;
    __shared__ int sh_cur_start;
    __shared__ int sh_cur_len;
    __shared__ int sh_cur_doc;
    __shared__ int sh_cur_frame;
    __shared__ int sh_slots_emitted;
    __shared__ float sh_reduce[4];
    __shared__ int sh_action;
    __shared__ int sh_seal_slot_idx;
    __shared__ float sh_w_eff;
    __shared__ unsigned char sh_flag;

    const int tid = threadIdx.x;
    const int bh = blockIdx.x;
    const int b = bh / H;
    const int h = bh - b * H;
    (void)B;

    const int off_base = head_offs[bh];
    const int my_cap = cap_bh[bh];
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const bool active_d = (tid < HEAD_DIM);

    float reg_U = 0.0f;
    float reg_V = 0.0f;

    if (tid == 0) {
        sh_cur_m = 0.0f;
        sh_cur_Q = 0.0f;
        sh_cur_start = 0;
        sh_cur_len = 0;
        sh_cur_doc = 0;
        sh_cur_frame = -1;
        sh_slots_emitted = 0;
    }
    __syncthreads();

    for (int t = 0; t < T; ++t) {
        const long long bt = (long long)b * T + t;
        const long long bth = bt * H + h;
        const long long bht = (long long)bh * T + t;

        const float k_d = active_d ? load_elem(k_in, bth * HEAD_DIM + tid, dtype_code) : 0.0f;
        const float v_d = active_d ? load_elem(v_in, bth * HEAD_DIM + tid, dtype_code) : 0.0f;

        float k2 = warp_sum_32(k_d * k_d);
        if (lane == 0) sh_reduce[warp] = k2;
        __syncthreads();

        if (tid == 0) {
            float tot_k2 = sh_reduce[0] + sh_reduce[1];
            if (HEAD_DIM > 64) {
                tot_k2 += sh_reduce[2] + sh_reduce[3];
            }
            sh_k_nrm2 = tot_k2;

            const int cur_doc = doc_id[bt];
            const int cur_frame = frame_id[bt];
            const bool doc_chg = (t > 0) && (cur_doc != sh_cur_doc);
            const bool frm_chg = (t > 0) && (cur_frame != sh_cur_frame);
            const bool age_frc = (t > 0) && (sh_cur_len >= m_max);
            const bool eff_forced = (t == 0) || doc_chg || frm_chg || age_frc || (forced_open[bth] != 0);
            const float pb = sigmoid_f32(u_b[bth]);
            const float ws = sigmoid_f32(w_raw[bth]);
            const bool b_orig = (pb >= 0.5f) || eff_forced || (rand_open[bth] != 0);
            const float weff = b_orig ? 1.0f : ws;

            p_b_buf[bht] = pb;
            w_sig_buf[bht] = ws;
            w_eff_buf[bht] = weff;
            sh_w_eff = weff;

            int act = 0;
            bool b_seal = false;
            bool rst_flag = (t == 0) || doc_chg || frm_chg;
            if (t == 0) {
                b_seal = true;
                act = 0;
            } else if (b_orig) {
                if (sh_slots_emitted < my_cap) {
                    act = 1;
                    b_seal = true;
                    rst_flag = true;
                    sh_seal_slot_idx = off_base + sh_slots_emitted;
                    sh_slots_emitted += 1;
                } else if (doc_chg || frm_chg) {
                    act = 2;
                    b_seal = false;
                    rst_flag = true;
                    sh_seal_slot_idx = (my_cap > 0) ? (off_base + my_cap - 1) : -1;
                } else {
                    act = 0;
                    b_seal = false;
                }
            }
            sh_action = act;
            sh_flag = (unsigned char)(
                (b_seal ? 1 : 0) |
                (rst_flag ? 2 : 0) |
                (eff_forced ? 4 : 0) |
                (b_orig ? 8 : 0)
            );
            sh_cur_doc = cur_doc;
            sh_cur_frame = cur_frame;
        }
        __syncthreads();

        if ((t & 63) == 0) {
            const int ck_idx = t >> 6;
            const long long ck_base = ((long long)bh * n_ckpt + ck_idx) * (2 * HEAD_DIM + 4);
            if (active_d) {
                Tail_ckpt[ck_base + tid] = reg_U;
                Tail_ckpt[ck_base + HEAD_DIM + tid] = reg_V;
            }
            if (tid == 0) {
                Tail_ckpt[ck_base + 2 * HEAD_DIM + 0] = sh_cur_m;
                Tail_ckpt[ck_base + 2 * HEAD_DIM + 1] = sh_cur_Q;
                Tail_ckpt[ck_base + 2 * HEAD_DIM + 2] = __int_as_float(sh_cur_start);
                Tail_ckpt[ck_base + 2 * HEAD_DIM + 3] = __int_as_float(sh_cur_len);
            }
        }
        __syncthreads();

        const int act = sh_action;
        if (act == 1) {
            const int s_idx = sh_seal_slot_idx;
            const float m_prev = fmaxf(sh_cur_m, 1e-6f);
            const float k_bar = reg_U / m_prev;
            const float v_bar = reg_V / m_prev;
            float kn2 = warp_sum_32(active_d ? (k_bar * k_bar) : 0.0f);
            if (lane == 0) sh_reduce[warp] = kn2;
            __syncthreads();

            if (active_d) {
                K_slot[(long long)s_idx * HEAD_DIM + tid] = k_bar;
                V_slot[(long long)s_idx * HEAD_DIM + tid] = v_bar;
            }
            if (tid == 0) {
                float tot_kb2 = sh_reduce[0] + sh_reduce[1];
                if (HEAD_DIM > 64) tot_kb2 += sh_reduce[2] + sh_reduce[3];
                const float disp = sqrtf(fmaxf(0.0f, sh_cur_Q / m_prev - tot_kb2));
                M_slot[s_idx] = sh_cur_m;
                slot_starts[s_idx] = sh_cur_start;
                slot_lens[s_idx] = sh_cur_len;
                slot_disp[s_idx] = disp;
                const long long sbt = (long long)b * T + sh_cur_start;
                slot_docs[s_idx] = doc_id[sbt];
                slot_frames[s_idx] = frame_id[sbt];
            }
            for (int tt = sh_cur_start + tid; tt < t; tt += 128) {
                b_flags[(long long)bh * T + tt] |= (unsigned char)16;
            }
            __syncthreads();
            reg_U = 0.0f;
            reg_V = 0.0f;
            if (tid == 0) {
                sh_cur_m = 0.0f;
                sh_cur_Q = 0.0f;
                sh_cur_start = t;
                sh_cur_len = 0;
            }
            __syncthreads();
        } else if (act == 2) {
            // 满上限后遇 doc/frame 切换仅就地清零开启新开放尾段，绝不回溯改写已封存槽（严格因果零泄漏）
            reg_U = 0.0f;
            reg_V = 0.0f;
            if (tid == 0) {
                sh_cur_m = 0.0f;
                sh_cur_Q = 0.0f;
                sh_cur_start = t;
                sh_cur_len = 0;
            }
            __syncthreads();
        }

        const float weff = sh_w_eff;
        reg_U += weff * k_d;
        reg_V += weff * v_d;
        if (tid == 0) {
            if (sh_cur_len == 0) sh_cur_start = t;
            sh_cur_m += weff;
            sh_cur_Q += weff * sh_k_nrm2;
            sh_cur_len += 1;
            b_flags[bht] = sh_flag;
        }
        __syncthreads();
    }
}

static __device__ __forceinline__ void reconstruct_open_tail_warp(
    const void* __restrict__ k_in,
    const void* __restrict__ v_in,
    const float* __restrict__ Tail_ckpt,
    const unsigned char* __restrict__ b_flags,
    const float* __restrict__ w_eff_buf,
    int b,
    int h,
    int bh,
    int T,
    int H,
    int n_ckpt,
    int q_pos,
    int dtype_code,
    float& u0, float& u1, float& u2, float& u3,
    float& v0, float& v1, float& v2, float& v3,
    float& out_m,
    float& out_Q,
    int& out_start,
    int& out_len
) {
    const int lane = threadIdx.x & 31;
    const int ck_idx = q_pos >> 6;
    const int t0 = ck_idx << 6;
    const long long ck_base = ((long long)bh * n_ckpt + ck_idx) * (2 * HEAD_DIM + 4);

    u0 = Tail_ckpt[ck_base + lane];
    u1 = Tail_ckpt[ck_base + 32 + lane];
    v0 = Tail_ckpt[ck_base + HEAD_DIM + lane];
    v1 = Tail_ckpt[ck_base + HEAD_DIM + 32 + lane];
#if HEAD_DIM == 128
    u2 = Tail_ckpt[ck_base + 64 + lane];
    u3 = Tail_ckpt[ck_base + 96 + lane];
    v2 = Tail_ckpt[ck_base + HEAD_DIM + 64 + lane];
    v3 = Tail_ckpt[ck_base + HEAD_DIM + 96 + lane];
#else
    u2 = 0.0f; u3 = 0.0f; v2 = 0.0f; v3 = 0.0f;
#endif

    out_m = Tail_ckpt[ck_base + 2 * HEAD_DIM + 0];
    out_Q = Tail_ckpt[ck_base + 2 * HEAD_DIM + 1];
    out_start = __float_as_int(Tail_ckpt[ck_base + 2 * HEAD_DIM + 2]);
    out_len = __float_as_int(Tail_ckpt[ck_base + 2 * HEAD_DIM + 3]);

    for (int t = t0; t <= q_pos; ++t) {
        const long long bht = (long long)bh * T + t;
        const unsigned char flg = b_flags[bht];
        if ((flg & 3) != 0) {
            u0 = 0.0f; u1 = 0.0f; v0 = 0.0f; v1 = 0.0f;
#if HEAD_DIM == 128
            u2 = 0.0f; u3 = 0.0f; v2 = 0.0f; v3 = 0.0f;
#endif
            out_m = 0.0f;
            out_Q = 0.0f;
            out_start = t;
            out_len = 0;
        }
        const float weff = w_eff_buf[bht];
        const long long kv_base = (((long long)b * T + t) * H + h) * HEAD_DIM;
        const float k0 = load_elem(k_in, kv_base + lane, dtype_code);
        const float k1 = load_elem(k_in, kv_base + 32 + lane, dtype_code);
        const float vv0 = load_elem(v_in, kv_base + lane, dtype_code);
        const float vv1 = load_elem(v_in, kv_base + 32 + lane, dtype_code);
        u0 += weff * k0; u1 += weff * k1;
        v0 += weff * vv0; v1 += weff * vv1;
        float k2_sum = k0 * k0 + k1 * k1;
#if HEAD_DIM == 128
        const float k2 = load_elem(k_in, kv_base + 64 + lane, dtype_code);
        const float k3 = load_elem(k_in, kv_base + 96 + lane, dtype_code);
        const float vv2 = load_elem(v_in, kv_base + 64 + lane, dtype_code);
        const float vv3 = load_elem(v_in, kv_base + 96 + lane, dtype_code);
        u2 += weff * k2; u3 += weff * k3;
        v2 += weff * vv2; v3 += weff * vv3;
        k2_sum += k2 * k2 + k3 * k3;
#endif
        const float kn2 = warp_sum_32(k2_sum);
        out_m += weff;
        out_Q += weff * kn2;
        out_len += 1;
    }
}

// Kernel 2: 持久化 LPT FlashAttention 前向
extern "C" __global__ __launch_bounds__(128, 2) void slot_attn_fwd_kernel(
    const void* __restrict__ q_in,
    const void* __restrict__ k_in,
    const void* __restrict__ v_in,
    const int* __restrict__ query_indices,
    const int* __restrict__ doc_id,
    const int* __restrict__ frame_id,
    const float* __restrict__ sink_sigma,
    const float* __restrict__ ssmax_gamma,
    const float* __restrict__ expand_b0,
    const float* __restrict__ expand_b1,
    const int* __restrict__ head_offs,
    const float* __restrict__ K_slot,
    const float* __restrict__ V_slot,
    const float* __restrict__ M_slot,
    const int* __restrict__ slot_starts,
    const int* __restrict__ slot_lens,
    const float* __restrict__ slot_disp,
    const int* __restrict__ slot_docs,
    const int* __restrict__ slot_frames,
    const float* __restrict__ Tail_ckpt,
    const unsigned char* __restrict__ b_flags,
    const float* __restrict__ w_eff_buf,
    const int* __restrict__ sorted_bh_list,
    int* __restrict__ worklist_cursor,
    void* __restrict__ out,
    float* __restrict__ lse_out,
    float* __restrict__ scale_ss_out,
    int* __restrict__ n_vis_out,
    int* __restrict__ open_start_out,
    int* __restrict__ open_len_out,
    float* __restrict__ open_m_out,
    int* __restrict__ top_slot_starts,
    int* __restrict__ top_slot_lens,
    float* __restrict__ top_slot_alpha,
    float* __restrict__ top_slot_disp,
    int B,
    int T,
    int T_q,
    int H,
    int n_ckpt,
    int n_q_blks,
    int has_qidx,
    int has_eb0,
    int has_eb1,
    int dtype_code
) {
    __shared__ float sh_K[SLOT_TILE][HEAD_DIM];
    __shared__ float sh_V[SLOT_TILE][HEAD_DIM];
    __shared__ float sh_M[SLOT_TILE];
    __shared__ int sh_st[SLOT_TILE];
    __shared__ int sh_ln[SLOT_TILE];
    __shared__ float sh_dp[SLOT_TILE];
    __shared__ int sh_dc[SLOT_TILE];
    __shared__ int sh_fr[SLOT_TILE];
    __shared__ int sh_task_idx;

    __shared__ float sh_top_score[4][TOP_K];
    __shared__ int sh_top_st[4][TOP_K];
    __shared__ int sh_top_ln[4][TOP_K];
    __shared__ float sh_top_al[4][TOP_K];
    __shared__ float sh_top_dp[4][TOP_K];

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int total_tasks = B * H * n_q_blks;
    const float inv_sqrt_d = rsqrtf((float)HEAD_DIM);

    while (true) {
        if (tid == 0) {
            sh_task_idx = atomicAdd(worklist_cursor, 1);
        }
        __syncthreads();
        const int widx = sh_task_idx;
        if (widx >= total_tasks) break;

        const int rank_bh = widx / n_q_blks;
        const int q_blk = widx - rank_bh * n_q_blks;
        const int bh = sorted_bh_list[rank_bh];
        const int b = bh / H;
        const int h = bh - b * H;
        const int iq = q_blk * 4 + warp;

        const int s_off = head_offs[bh];
        const int s_end = head_offs[bh + 1];
        const int n_closed = s_end - s_off;

        bool valid_q = (iq < T_q);
        int q_pos = -1;
        if (valid_q) {
            q_pos = has_qidx ? query_indices[(long long)b * T_q + iq] : iq;
            if (q_pos < 0 || q_pos >= T) valid_q = false;
        }

        const long long bqh = ((long long)b * T_q + iq) * H + h;
        const int q_doc = valid_q ? doc_id[(long long)b * T + q_pos] : -1;
        const int q_frame = valid_q ? frame_id[(long long)b * T + q_pos] : -1;

        float q0 = 0.0f, q1 = 0.0f, q2 = 0.0f, q3 = 0.0f;
        if (valid_q) {
            const long long q_base = bqh * HEAD_DIM;
            q0 = load_elem(q_in, q_base + lane, dtype_code);
            q1 = load_elem(q_in, q_base + 32 + lane, dtype_code);
#if HEAD_DIM == 128
            q2 = load_elem(q_in, q_base + 64 + lane, dtype_code);
            q3 = load_elem(q_in, q_base + 96 + lane, dtype_code);
#endif
        }

        bool include_open = false;
        float u0 = 0.0f, u1 = 0.0f, u2 = 0.0f, u3 = 0.0f;
        float v0 = 0.0f, v1 = 0.0f, v2 = 0.0f, v3 = 0.0f;
        float om = 0.0f, oQ = 0.0f;
        int o_start = -1, o_len = 0;
        if (valid_q) {
            const bool tok_closed = ((b_flags[(long long)bh * T + q_pos] & 16) != 0);
            include_open = !((q_frame >= 0) && tok_closed);
            if (include_open) {
                reconstruct_open_tail_warp(
                    k_in, v_in, Tail_ckpt, b_flags, w_eff_buf,
                    b, h, bh, T, H, n_ckpt, q_pos, dtype_code,
                    u0, u1, u2, u3, v0, v1, v2, v3, om, oQ, o_start, o_len
                );
            }
        }

        int n_vis = include_open ? 1 : 0;
        if (valid_q) {
            int cnt_lane = 0;
            for (int s = lane; s < n_closed; s += 32) {
                const int gs = s_off + s;
                const int st = slot_starts[gs];
                const int ln = slot_lens[gs];
                const int dc = slot_docs[gs];
                const int fr = slot_frames[gs];
                if (dc == q_doc && ((st + ln - 1 < q_pos) || (q_frame >= 0 && fr == q_frame))) {
                    cnt_lane += 1;
                }
            }
            n_vis += (int)warp_sum_32((float)cnt_lane);
        }
        const float scale_ss = (1.0f + ssmax_gamma[h] * logf((float)max(1, n_vis))) * inv_sqrt_d;

        float m_max = sink_sigma[h];
        float l_sum = 1.0f;
        float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;

        for (int tile0 = 0; tile0 < n_closed; tile0 += SLOT_TILE) {
            const int t_cnt = min(SLOT_TILE, n_closed - tile0);
            for (int idx = tid; idx < t_cnt * HEAD_DIM; idx += 128) {
                const int sl = idx / HEAD_DIM;
                const int d = idx - sl * HEAD_DIM;
                const long long g_idx = (long long)(s_off + tile0 + sl) * HEAD_DIM + d;
                sh_K[sl][d] = K_slot[g_idx];
                sh_V[sl][d] = V_slot[g_idx];
            }
            if (tid < t_cnt) {
                const int gs = s_off + tile0 + tid;
                sh_M[tid] = M_slot[gs];
                sh_st[tid] = slot_starts[gs];
                sh_ln[tid] = slot_lens[gs];
                sh_dc[tid] = slot_docs[gs];
                sh_fr[tid] = slot_frames[gs];
            }
            __syncthreads();

            if (valid_q) {
                for (int sl = 0; sl < t_cnt; ++sl) {
                    const int st = sh_st[sl];
                    const int ln = sh_ln[sl];
                    const int dc = sh_dc[sl];
                    const int fr = sh_fr[sl];
                    if (dc == q_doc && ((st + ln - 1 < q_pos) || (q_frame >= 0 && fr == q_frame))) {
                        float dot = q0 * sh_K[sl][lane] + q1 * sh_K[sl][32 + lane];
#if HEAD_DIM == 128
                        dot += q2 * sh_K[sl][64 + lane] + q3 * sh_K[sl][96 + lane];
#endif
                        dot = warp_sum_32(dot);
                        const float lgt = scale_ss * dot + logf(fmaxf(sh_M[sl], 1e-12f));
                        if (lgt > m_max) {
                            const float sc = expf(m_max - lgt);
                            o0 *= sc; o1 *= sc;
#if HEAD_DIM == 128
                            o2 *= sc; o3 *= sc;
#endif
                            l_sum = l_sum * sc + 1.0f;
                            m_max = lgt;
                            o0 += sh_V[sl][lane]; o1 += sh_V[sl][32 + lane];
#if HEAD_DIM == 128
                            o2 += sh_V[sl][64 + lane]; o3 += sh_V[sl][96 + lane];
#endif
                        } else {
                            const float wt = expf(lgt - m_max);
                            l_sum += wt;
                            o0 += wt * sh_V[sl][lane]; o1 += wt * sh_V[sl][32 + lane];
#if HEAD_DIM == 128
                            o2 += wt * sh_V[sl][64 + lane]; o3 += wt * sh_V[sl][96 + lane];
#endif
                        }
                    }
                }
            }
            __syncthreads();
        }

        float ok0 = 0.0f, ok1 = 0.0f, ok2 = 0.0f, ok3 = 0.0f;
        float open_disp = 0.0f, lgt_open = -1e30f;
        if (valid_q && include_open) {
            const float inv_om = 1.0f / fmaxf(om, 1e-6f);
            ok0 = u0 * inv_om; ok1 = u1 * inv_om;
            const float ov0 = v0 * inv_om, ov1 = v1 * inv_om;
            float kn2 = ok0 * ok0 + ok1 * ok1;
            float dot = q0 * ok0 + q1 * ok1;
#if HEAD_DIM == 128
            ok2 = u2 * inv_om; ok3 = u3 * inv_om;
            const float ov2 = v2 * inv_om, ov3 = v3 * inv_om;
            kn2 += ok2 * ok2 + ok3 * ok3;
            dot += q2 * ok2 + q3 * ok3;
#endif
            kn2 = warp_sum_32(kn2);
            dot = warp_sum_32(dot);
            open_disp = sqrtf(fmaxf(0.0f, oQ * inv_om - kn2));
            lgt_open = scale_ss * dot + logf(fmaxf(om, 1e-12f));
            if (lgt_open > m_max) {
                const float sc = expf(m_max - lgt_open);
                o0 *= sc; o1 *= sc;
#if HEAD_DIM == 128
                o2 *= sc; o3 *= sc;
#endif
                l_sum = l_sum * sc + 1.0f;
                m_max = lgt_open;
                o0 += ov0; o1 += ov1;
#if HEAD_DIM == 128
                o2 += ov2; o3 += ov3;
#endif
            } else {
                const float wt = expf(lgt_open - m_max);
                l_sum += wt;
                o0 += wt * ov0; o1 += wt * ov1;
#if HEAD_DIM == 128
                o2 += wt * ov2; o3 += wt * ov3;
#endif
            }
        }

        const float lse = m_max + logf(l_sum);
        if (iq < T_q) {
            if (valid_q) {
                const float inv_l = 1.0f / l_sum;
                const long long out_base = bqh * HEAD_DIM;
                store_elem(out, out_base + lane, o0 * inv_l, dtype_code);
                store_elem(out, out_base + 32 + lane, o1 * inv_l, dtype_code);
#if HEAD_DIM == 128
                store_elem(out, out_base + 64 + lane, o2 * inv_l, dtype_code);
                store_elem(out, out_base + 96 + lane, o3 * inv_l, dtype_code);
#endif
                if (lane == 0) {
                    lse_out[bqh] = lse;
                    scale_ss_out[bqh] = scale_ss;
                    n_vis_out[bqh] = n_vis;
                    open_start_out[bqh] = include_open ? o_start : -1;
                    open_len_out[bqh] = include_open ? o_len : 0;
                    open_m_out[bqh] = include_open ? om : 0.0f;
                }
            } else {
                const long long out_base = bqh * HEAD_DIM;
                store_elem(out, out_base + lane, 0.0f, dtype_code);
                store_elem(out, out_base + 32 + lane, 0.0f, dtype_code);
#if HEAD_DIM == 128
                store_elem(out, out_base + 64 + lane, 0.0f, dtype_code);
                store_elem(out, out_base + 96 + lane, 0.0f, dtype_code);
#endif
                if (lane == 0) {
                    lse_out[bqh] = 0.0f;
                    scale_ss_out[bqh] = 0.0f;
                    n_vis_out[bqh] = 0;
                    open_start_out[bqh] = -1;
                    open_len_out[bqh] = 0;
                    open_m_out[bqh] = 0.0f;
                }
            }
        }

        // Top-K 选槽（仅 len >= 2）
        if (lane < TOP_K) {
            sh_top_score[warp][lane] = -1e30f;
            sh_top_st[warp][lane] = 0;
            sh_top_ln[warp][lane] = 0;
            sh_top_al[warp][lane] = 0.0f;
            sh_top_dp[warp][lane] = 0.0f;
        }
        __syncwarp();

        const float eb0 = has_eb0 ? expand_b0[h] : 1.0f;
        const float eb1 = has_eb1 ? expand_b1[h] : 1.0f;

        for (int tile0 = 0; tile0 < n_closed; tile0 += SLOT_TILE) {
            const int t_cnt = min(SLOT_TILE, n_closed - tile0);
            for (int idx = tid; idx < t_cnt * HEAD_DIM; idx += 128) {
                const int sl = idx / HEAD_DIM;
                const int d = idx - sl * HEAD_DIM;
                sh_K[sl][d] = K_slot[(long long)(s_off + tile0 + sl) * HEAD_DIM + d];
            }
            if (tid < t_cnt) {
                const int gs = s_off + tile0 + tid;
                sh_M[tid] = M_slot[gs];
                sh_st[tid] = slot_starts[gs];
                sh_ln[tid] = slot_lens[gs];
                sh_dp[tid] = slot_disp[gs];
                sh_dc[tid] = slot_docs[gs];
                sh_fr[tid] = slot_frames[gs];
            }
            __syncthreads();

            if (valid_q) {
                for (int sl = 0; sl < t_cnt; ++sl) {
                    const int st = sh_st[sl];
                    const int ln = sh_ln[sl];
                    const int dc = sh_dc[sl];
                    const int fr = sh_fr[sl];
                    if (ln >= 2 && dc == q_doc && ((st + ln - 1 < q_pos) || (q_frame >= 0 && fr == q_frame))) {
                        float dot = q0 * sh_K[sl][lane] + q1 * sh_K[sl][32 + lane];
#if HEAD_DIM == 128
                        dot += q2 * sh_K[sl][64 + lane] + q3 * sh_K[sl][96 + lane];
#endif
                        dot = warp_sum_32(dot);
                        if (lane == 0) {
                            const float alpha = expf(scale_ss * dot + logf(fmaxf(sh_M[sl], 1e-12f)) - lse);
                            const float dp = sh_dp[sl];
                            const float sc = alpha * (eb0 + eb1 * dp);
                            int pos = TOP_K;
                            for (int r = TOP_K - 1; r >= 0; --r) {
                                const float rs = sh_top_score[warp][r];
                                if (sc > rs || (sc == rs && st < sh_top_st[warp][r])) {
                                    pos = r;
                                }
                            }
                            if (pos < TOP_K) {
                                for (int r = TOP_K - 1; r > pos; --r) {
                                    sh_top_score[warp][r] = sh_top_score[warp][r - 1];
                                    sh_top_st[warp][r] = sh_top_st[warp][r - 1];
                                    sh_top_ln[warp][r] = sh_top_ln[warp][r - 1];
                                    sh_top_al[warp][r] = sh_top_al[warp][r - 1];
                                    sh_top_dp[warp][r] = sh_top_dp[warp][r - 1];
                                }
                                sh_top_score[warp][pos] = sc;
                                sh_top_st[warp][pos] = st;
                                sh_top_ln[warp][pos] = ln;
                                sh_top_al[warp][pos] = alpha;
                                sh_top_dp[warp][pos] = dp;
                            }
                        }
                        __syncwarp();
                    }
                }
            }
            __syncthreads();
        }

        if (valid_q && include_open && o_len >= 2 && lane == 0) {
            const float alpha_o = expf(lgt_open - lse);
            const float sc = alpha_o * (eb0 + eb1 * open_disp);
            int pos = TOP_K;
            for (int r = TOP_K - 1; r >= 0; --r) {
                const float rs = sh_top_score[warp][r];
                if (sc > rs || (sc == rs && o_start < sh_top_st[warp][r])) {
                    pos = r;
                }
            }
            if (pos < TOP_K) {
                for (int r = TOP_K - 1; r > pos; --r) {
                    sh_top_score[warp][r] = sh_top_score[warp][r - 1];
                    sh_top_st[warp][r] = sh_top_st[warp][r - 1];
                    sh_top_ln[warp][r] = sh_top_ln[warp][r - 1];
                    sh_top_al[warp][r] = sh_top_al[warp][r - 1];
                    sh_top_dp[warp][r] = sh_top_dp[warp][r - 1];
                }
                sh_top_score[warp][pos] = sc;
                sh_top_st[warp][pos] = o_start;
                sh_top_ln[warp][pos] = o_len;
                sh_top_al[warp][pos] = alpha_o;
                sh_top_dp[warp][pos] = open_disp;
            }
        }
        __syncwarp();

        if (iq < T_q && lane < TOP_K) {
            const long long top_off = bqh * TOP_K + lane;
            top_slot_starts[top_off] = sh_top_st[warp][lane];
            top_slot_lens[top_off] = sh_top_ln[warp][lane];
            top_slot_alpha[top_off] = sh_top_al[warp][lane];
            top_slot_disp[top_off] = sh_top_dp[warp][lane];
        }
        __syncthreads();
    }
}

// Kernel 3a: 反向 Q 侧与开放尾槽梯度（1 warp 负责 1 个 query，无 dq 原子写）
extern "C" __global__ __launch_bounds__(128) void slot_attn_bwd_q_kernel(
    const void* __restrict__ q_in,
    const void* __restrict__ k_in,
    const void* __restrict__ v_in,
    const void* __restrict__ out_in,
    const void* __restrict__ d_out_in,
    const int* __restrict__ query_indices,
    const int* __restrict__ doc_id,
    const int* __restrict__ frame_id,
    const float* __restrict__ sink_sigma,
    const float* __restrict__ lse_in,
    const float* __restrict__ scale_ss_in,
    const int* __restrict__ n_vis_in,
    const void* __restrict__ open_start_in,
    const int* __restrict__ top_slot_starts,
    const int* __restrict__ top_slot_lens,
    const float* __restrict__ top_slot_alpha,
    const float* __restrict__ d_top_alpha,
    const int* __restrict__ head_offs,
    const float* __restrict__ K_slot,
    const float* __restrict__ V_slot,
    const float* __restrict__ M_slot,
    const int* __restrict__ slot_starts,
    const int* __restrict__ slot_lens,
    const int* __restrict__ slot_docs,
    const int* __restrict__ slot_frames,
    const float* __restrict__ Tail_ckpt,
    const unsigned char* __restrict__ b_flags,
    const float* __restrict__ w_eff_buf,
    void* __restrict__ dq_out,
    float* __restrict__ D_q_out,          // [B, T_q, H]
    float* __restrict__ d_sink_out,       // [H]
    float* __restrict__ d_gamma_out,      // [H]
    float* __restrict__ G_k_by_t,         // [BH, T, HEAD_DIM]
    float* __restrict__ G_v_by_t,         // [BH, T, HEAD_DIM]
    float* __restrict__ G_c_by_t,         // [BH, T]
    float* __restrict__ d_k_open_by_t,    // [BH, T, HEAD_DIM]
    float* __restrict__ d_v_open_by_t,    // [BH, T, HEAD_DIM]
    int B,
    int T,
    int T_q,
    int H,
    int n_ckpt,
    int has_qidx,
    int has_dtop,
    int dtype_code
) {
    __shared__ float sh_K[SLOT_TILE][HEAD_DIM];
    __shared__ float sh_V[SLOT_TILE][HEAD_DIM];
    __shared__ float sh_M[SLOT_TILE];
    __shared__ int sh_st[SLOT_TILE];
    __shared__ int sh_ln[SLOT_TILE];
    __shared__ int sh_dc[SLOT_TILE];
    __shared__ int sh_fr[SLOT_TILE];
    __shared__ int sh_top_st[4][TOP_K];
    __shared__ int sh_top_ln[4][TOP_K];
    __shared__ float sh_top_da[4][TOP_K];

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int bh = blockIdx.x;
    const int b = bh / H;
    const int h = bh - b * H;
    const int iq = blockIdx.y * 4 + warp;
    const float inv_sqrt_d = rsqrtf((float)HEAD_DIM);
    (void)B;

    const int s_off = head_offs[bh];
    const int s_end = head_offs[bh + 1];
    const int n_closed = s_end - s_off;

    if (lane < TOP_K) {
        sh_top_st[warp][lane] = -1;
        sh_top_ln[warp][lane] = 0;
        sh_top_da[warp][lane] = 0.0f;
    }

    bool valid_q = (iq < T_q);
    int q_pos = -1;
    if (valid_q) {
        q_pos = has_qidx ? query_indices[(long long)b * T_q + iq] : iq;
        if (q_pos < 0 || q_pos >= T) valid_q = false;
    }

    const long long bqh = ((long long)b * T_q + iq) * H + h;
    const int q_doc = valid_q ? doc_id[(long long)b * T + q_pos] : -1;
    const int q_frame = valid_q ? frame_id[(long long)b * T + q_pos] : -1;

    float q0 = 0.0f, q1 = 0.0f, q2 = 0.0f, q3 = 0.0f;
    float do0 = 0.0f, do1 = 0.0f, do2 = 0.0f, do3 = 0.0f;
    float D_q = 0.0f;
    float lse = 0.0f, scale_ss = 0.0f;
    int n_vis = 1;

    if (valid_q) {
        const long long q_base = bqh * HEAD_DIM;
        q0 = load_elem(q_in, q_base + lane, dtype_code);
        q1 = load_elem(q_in, q_base + 32 + lane, dtype_code);
        do0 = load_elem(d_out_in, q_base + lane, dtype_code);
        do1 = load_elem(d_out_in, q_base + 32 + lane, dtype_code);
        const float o0 = load_elem(out_in, q_base + lane, dtype_code);
        const float o1 = load_elem(out_in, q_base + 32 + lane, dtype_code);
        float d_part = do0 * o0 + do1 * o1;
#if HEAD_DIM == 128
        q2 = load_elem(q_in, q_base + 64 + lane, dtype_code);
        q3 = load_elem(q_in, q_base + 96 + lane, dtype_code);
        do2 = load_elem(d_out_in, q_base + 64 + lane, dtype_code);
        do3 = load_elem(d_out_in, q_base + 96 + lane, dtype_code);
        const float o2 = load_elem(out_in, q_base + 64 + lane, dtype_code);
        const float o3 = load_elem(out_in, q_base + 96 + lane, dtype_code);
        d_part += do2 * o2 + do3 * o3;
#endif
        D_q = warp_sum_32(d_part);
        float td = 0.0f;
        if (lane < TOP_K) {
            const long long top_off = bqh * TOP_K + lane;
            sh_top_st[warp][lane] = top_slot_starts[top_off];
            sh_top_ln[warp][lane] = top_slot_lens[top_off];
            const float da = (has_dtop && sh_top_ln[warp][lane] >= 2) ? d_top_alpha[top_off] : 0.0f;
            sh_top_da[warp][lane] = da;
            const float ta = top_slot_alpha[top_off];
            td = ta * da;
        }
        D_q += warp_sum_32(td);
        lse = lse_in[bqh];
        scale_ss = scale_ss_in[bqh];
        n_vis = n_vis_in[bqh];
        if (lane == 0) {
            D_q_out[bqh] = D_q;
            const float a_sink = expf(sink_sigma[h] - lse);
            atomicAdd(&d_sink_out[h], -a_sink * D_q);
        }
    } else if (iq < T_q && lane == 0) {
        D_q_out[bqh] = 0.0f;
    }
    __syncwarp();

    float dq0 = 0.0f, dq1 = 0.0f, dq2 = 0.0f, dq3 = 0.0f;
    float d_scale_ss = 0.0f;

    // 开放尾槽部分梯度
    if (valid_q && reinterpret_cast<const int*>(open_start_in)[bqh] >= 0) {
        float u0, u1, u2, u3, v0, v1, v2, v3, om, oQ;
        int o_start, o_len;
        reconstruct_open_tail_warp(
            k_in, v_in, Tail_ckpt, b_flags, w_eff_buf,
            b, h, bh, T, H, n_ckpt, q_pos, dtype_code,
            u0, u1, u2, u3, v0, v1, v2, v3, om, oQ, o_start, o_len
        );
        const float inv_om = 1.0f / fmaxf(om, 1e-6f);
        const float ok0 = u0 * inv_om, ok1 = u1 * inv_om;
        const float ov0 = v0 * inv_om, ov1 = v1 * inv_om;
        float dot = q0 * ok0 + q1 * ok1;
        float da_v = do0 * ov0 + do1 * ov1;
#if HEAD_DIM == 128
        const float ok2 = u2 * inv_om, ok3 = u3 * inv_om;
        const float ov2 = v2 * inv_om, ov3 = v3 * inv_om;
        dot += q2 * ok2 + q3 * ok3;
        da_v += do2 * ov2 + do3 * ov3;
#endif
        dot = warp_sum_32(dot);
        float d_alpha = warp_sum_32(da_v);
        if (has_dtop) {
            for (int r = 0; r < TOP_K; ++r) {
                if (sh_top_ln[warp][r] >= 2 && sh_top_st[warp][r] == o_start) {
                    d_alpha += sh_top_da[warp][r];
                }
            }
        }
        const float alpha = expf(scale_ss * dot + logf(fmaxf(om, 1e-12f)) - lse);
        const float d_lgt = alpha * (d_alpha - D_q);
        const float d_m_o = d_lgt * inv_om;

        dq0 += scale_ss * d_lgt * ok0;
        dq1 += scale_ss * d_lgt * ok1;
        const float dk_o0 = scale_ss * d_lgt * q0;
        const float dk_o1 = scale_ss * d_lgt * q1;
        const float dv_o0 = alpha * do0;
        const float dv_o1 = alpha * do1;
        float gc_dot = dk_o0 * ok0 + dk_o1 * ok1 + dv_o0 * ov0 + dv_o1 * ov1;
#if HEAD_DIM == 128
        dq2 += scale_ss * d_lgt * ok2;
        dq3 += scale_ss * d_lgt * ok3;
        const float dk_o2 = scale_ss * d_lgt * q2;
        const float dk_o3 = scale_ss * d_lgt * q3;
        const float dv_o2 = alpha * do2;
        const float dv_o3 = alpha * do3;
        gc_dot += dk_o2 * ok2 + dk_o3 * ok3 + dv_o2 * ov2 + dv_o3 * ov3;
#endif
        gc_dot = warp_sum_32(gc_dot);
        d_scale_ss += d_lgt * dot;

        const long long bt_vec = ((long long)bh * T + q_pos) * HEAD_DIM;
        atomicAdd(&G_k_by_t[bt_vec + lane], dk_o0 * inv_om);
        atomicAdd(&G_k_by_t[bt_vec + 32 + lane], dk_o1 * inv_om);
        atomicAdd(&G_v_by_t[bt_vec + lane], dv_o0 * inv_om);
        atomicAdd(&G_v_by_t[bt_vec + 32 + lane], dv_o1 * inv_om);
        atomicAdd(&d_k_open_by_t[bt_vec + lane], dk_o0);
        atomicAdd(&d_k_open_by_t[bt_vec + 32 + lane], dk_o1);
        atomicAdd(&d_v_open_by_t[bt_vec + lane], dv_o0);
        atomicAdd(&d_v_open_by_t[bt_vec + 32 + lane], dv_o1);
#if HEAD_DIM == 128
        atomicAdd(&G_k_by_t[bt_vec + 64 + lane], dk_o2 * inv_om);
        atomicAdd(&G_k_by_t[bt_vec + 96 + lane], dk_o3 * inv_om);
        atomicAdd(&G_v_by_t[bt_vec + 64 + lane], dv_o2 * inv_om);
        atomicAdd(&G_v_by_t[bt_vec + 96 + lane], dv_o3 * inv_om);
        atomicAdd(&d_k_open_by_t[bt_vec + 64 + lane], dk_o2);
        atomicAdd(&d_k_open_by_t[bt_vec + 96 + lane], dk_o3);
        atomicAdd(&d_v_open_by_t[bt_vec + 64 + lane], dv_o2);
        atomicAdd(&d_v_open_by_t[bt_vec + 96 + lane], dv_o3);
#endif
        if (lane == 0) {
            atomicAdd(&G_c_by_t[(long long)bh * T + q_pos], d_m_o - gc_dot * inv_om);
        }
    }

    // 闭槽对 d_q 与 d_scale_ss 的贡献
    for (int tile0 = 0; tile0 < n_closed; tile0 += SLOT_TILE) {
        const int t_cnt = min(SLOT_TILE, n_closed - tile0);
        for (int idx = tid; idx < t_cnt * HEAD_DIM; idx += 128) {
            const int sl = idx / HEAD_DIM;
            const int d = idx - sl * HEAD_DIM;
            const long long g_idx = (long long)(s_off + tile0 + sl) * HEAD_DIM + d;
            sh_K[sl][d] = K_slot[g_idx];
            sh_V[sl][d] = V_slot[g_idx];
        }
        if (tid < t_cnt) {
            const int gs = s_off + tile0 + tid;
            sh_M[tid] = M_slot[gs];
            sh_st[tid] = slot_starts[gs];
            sh_ln[tid] = slot_lens[gs];
            sh_dc[tid] = slot_docs[gs];
            sh_fr[tid] = slot_frames[gs];
        }
        __syncthreads();

        if (valid_q) {
            for (int sl = 0; sl < t_cnt; ++sl) {
                const int st = sh_st[sl];
                const int ln = sh_ln[sl];
                const int dc = sh_dc[sl];
                const int fr = sh_fr[sl];
                if (dc == q_doc && ((st + ln - 1 < q_pos) || (q_frame >= 0 && fr == q_frame))) {
                    float dot = q0 * sh_K[sl][lane] + q1 * sh_K[sl][32 + lane];
                    float da_v = do0 * sh_V[sl][lane] + do1 * sh_V[sl][32 + lane];
#if HEAD_DIM == 128
                    dot += q2 * sh_K[sl][64 + lane] + q3 * sh_K[sl][96 + lane];
                    da_v += do2 * sh_V[sl][64 + lane] + do3 * sh_V[sl][96 + lane];
#endif
                    dot = warp_sum_32(dot);
                    float d_alpha = warp_sum_32(da_v);
                    if (has_dtop) {
                        for (int r = 0; r < TOP_K; ++r) {
                            if (sh_top_ln[warp][r] >= 2 && sh_top_st[warp][r] == st) {
                                d_alpha += sh_top_da[warp][r];
                            }
                        }
                    }
                    const float alpha = expf(scale_ss * dot + logf(fmaxf(sh_M[sl], 1e-12f)) - lse);
                    const float d_lgt = alpha * (d_alpha - D_q);
                    dq0 += scale_ss * d_lgt * sh_K[sl][lane];
                    dq1 += scale_ss * d_lgt * sh_K[sl][32 + lane];
#if HEAD_DIM == 128
                    dq2 += scale_ss * d_lgt * sh_K[sl][64 + lane];
                    dq3 += scale_ss * d_lgt * sh_K[sl][96 + lane];
#endif
                    d_scale_ss += d_lgt * dot;
                }
            }
        }
        __syncthreads();
    }

    if (iq < T_q) {
        const long long q_base = bqh * HEAD_DIM;
        store_elem(dq_out, q_base + lane, dq0, dtype_code);
        store_elem(dq_out, q_base + 32 + lane, dq1, dtype_code);
#if HEAD_DIM == 128
        store_elem(dq_out, q_base + 64 + lane, dq2, dtype_code);
        store_elem(dq_out, q_base + 96 + lane, dq3, dtype_code);
#endif
        if (valid_q && lane == 0) {
            atomicAdd(&d_gamma_out[h], d_scale_ss * logf((float)max(1, n_vis)) * inv_sqrt_d);
        }
    }
}

// Kernel 3b: KV-Outer 反向闭槽梯度（1 warp 守 1 闭槽，对 dK_slot, dV_slot, dM_slot 零原子写）
#define Q_BWD_TILE 8
extern "C" __global__ __launch_bounds__(128, 2) void slot_attn_bwd_kv_kernel(
    const void* __restrict__ q_in,
    const void* __restrict__ d_out_in,
    const int* __restrict__ query_indices,
    const int* __restrict__ doc_id,
    const int* __restrict__ frame_id,
    const float* __restrict__ lse_in,
    const float* __restrict__ scale_ss_in,
    const float* __restrict__ D_q_in,
    const int* __restrict__ top_slot_starts,
    const int* __restrict__ top_slot_lens,
    const float* __restrict__ d_top_alpha,
    const int* __restrict__ head_offs,
    const float* __restrict__ K_slot,
    const float* __restrict__ V_slot,
    const float* __restrict__ M_slot,
    const int* __restrict__ slot_starts,
    const int* __restrict__ slot_lens,
    const int* __restrict__ slot_docs,
    const int* __restrict__ slot_frames,
    float* __restrict__ dK_slot,
    float* __restrict__ dV_slot,
    float* __restrict__ dM_slot,
    int B,
    int T,
    int T_q,
    int H,
    int has_qidx,
    int has_dtop,
    int dtype_code
) {
    __shared__ float sh_Q[Q_BWD_TILE][HEAD_DIM];
    __shared__ float sh_dO[Q_BWD_TILE][HEAD_DIM];
    __shared__ float sh_lse[Q_BWD_TILE];
    __shared__ float sh_ss[Q_BWD_TILE];
    __shared__ float sh_Dq[Q_BWD_TILE];
    __shared__ int sh_qp[Q_BWD_TILE];
    __shared__ int sh_qdoc[Q_BWD_TILE];
    __shared__ int sh_qfrm[Q_BWD_TILE];
    __shared__ int sh_top_st[Q_BWD_TILE][TOP_K];
    __shared__ int sh_top_ln[Q_BWD_TILE][TOP_K];
    __shared__ float sh_top_da[Q_BWD_TILE][TOP_K];

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int bh = blockIdx.x;
    const int b = bh / H;
    const int h = bh - b * H;
    (void)B;

    const int s_off = head_offs[bh];
    const int n_closed = head_offs[bh + 1] - s_off;
    const int s_loc = blockIdx.y * 4 + warp;
    const bool valid_s = (s_loc < n_closed);
    const int gs = valid_s ? (s_off + s_loc) : 0;

    float ks0 = 0.0f, ks1 = 0.0f, ks2 = 0.0f, ks3 = 0.0f;
    float vs0 = 0.0f, vs1 = 0.0f, vs2 = 0.0f, vs3 = 0.0f;
    float m_s = 1.0f;
    int st_s = 0, ln_s = 0, dc_s = -1, fr_s = -1;
    if (valid_s) {
        const long long s_base = (long long)gs * HEAD_DIM;
        ks0 = K_slot[s_base + lane];
        ks1 = K_slot[s_base + 32 + lane];
        vs0 = V_slot[s_base + lane];
        vs1 = V_slot[s_base + 32 + lane];
#if HEAD_DIM == 128
        ks2 = K_slot[s_base + 64 + lane];
        ks3 = K_slot[s_base + 96 + lane];
        vs2 = V_slot[s_base + 64 + lane];
        vs3 = V_slot[s_base + 96 + lane];
#endif
        m_s = fmaxf(M_slot[gs], 1e-12f);
        st_s = slot_starts[gs];
        ln_s = slot_lens[gs];
        dc_s = slot_docs[gs];
        fr_s = slot_frames[gs];
    }

    float dks0 = 0.0f, dks1 = 0.0f, dks2 = 0.0f, dks3 = 0.0f;
    float dvs0 = 0.0f, dvs1 = 0.0f, dvs2 = 0.0f, dvs3 = 0.0f;
    float dms = 0.0f;
    const float log_ms = logf(m_s);
    const float inv_ms = 1.0f / m_s;

    for (int iq0 = 0; iq0 < T_q; iq0 += Q_BWD_TILE) {
        const int q_cnt = min(Q_BWD_TILE, T_q - iq0);
        for (int idx = tid; idx < q_cnt * HEAD_DIM; idx += 128) {
            const int ql = idx / HEAD_DIM;
            const int d = idx - ql * HEAD_DIM;
            const long long g_idx = (((long long)b * T_q + (iq0 + ql)) * H + h) * HEAD_DIM + d;
            sh_Q[ql][d] = load_elem(q_in, g_idx, dtype_code);
            sh_dO[ql][d] = load_elem(d_out_in, g_idx, dtype_code);
        }
        if (tid < q_cnt) {
            const int iq = iq0 + tid;
            const long long bqh = ((long long)b * T_q + iq) * H + h;
            const int qp = has_qidx ? query_indices[(long long)b * T_q + iq] : iq;
            sh_qp[tid] = (qp >= 0 && qp < T) ? qp : -1;
            sh_qdoc[tid] = (qp >= 0 && qp < T) ? doc_id[(long long)b * T + qp] : -2;
            sh_qfrm[tid] = (qp >= 0 && qp < T) ? frame_id[(long long)b * T + qp] : -1;
            sh_lse[tid] = lse_in[bqh];
            sh_ss[tid] = scale_ss_in[bqh];
            sh_Dq[tid] = D_q_in[bqh];
            for (int r = 0; r < TOP_K; ++r) {
                sh_top_st[tid][r] = top_slot_starts[bqh * TOP_K + r];
                sh_top_ln[tid][r] = top_slot_lens[bqh * TOP_K + r];
                sh_top_da[tid][r] = (has_dtop && sh_top_ln[tid][r] >= 2) ? d_top_alpha[bqh * TOP_K + r] : 0.0f;
            }
        }
        __syncthreads();

        if (valid_s) {
            for (int ql = 0; ql < q_cnt; ++ql) {
                const int qp = sh_qp[ql];
                const int qd = sh_qdoc[ql];
                const int qf = sh_qfrm[ql];
                if (qp >= 0 && dc_s == qd && ((st_s + ln_s - 1 < qp) || (qf >= 0 && fr_s == qf))) {
                    float dot = sh_Q[ql][lane] * ks0 + sh_Q[ql][32 + lane] * ks1;
                    float da_v = sh_dO[ql][lane] * vs0 + sh_dO[ql][32 + lane] * vs1;
#if HEAD_DIM == 128
                    dot += sh_Q[ql][64 + lane] * ks2 + sh_Q[ql][96 + lane] * ks3;
                    da_v += sh_dO[ql][64 + lane] * vs2 + sh_dO[ql][96 + lane] * vs3;
#endif
                    dot = warp_sum_32(dot);
                    float d_alpha = warp_sum_32(da_v);
                    if (has_dtop) {
                        for (int r = 0; r < TOP_K; ++r) {
                            if (sh_top_ln[ql][r] >= 2 && sh_top_st[ql][r] == st_s) {
                                d_alpha += sh_top_da[ql][r];
                            }
                        }
                    }
                    const float ss = sh_ss[ql];
                    const float alpha = expf(ss * dot + log_ms - sh_lse[ql]);
                    const float d_lgt = alpha * (d_alpha - sh_Dq[ql]);

                    dvs0 += alpha * sh_dO[ql][lane];
                    dvs1 += alpha * sh_dO[ql][32 + lane];
                    dks0 += ss * d_lgt * sh_Q[ql][lane];
                    dks1 += ss * d_lgt * sh_Q[ql][32 + lane];
#if HEAD_DIM == 128
                    dvs2 += alpha * sh_dO[ql][64 + lane];
                    dvs3 += alpha * sh_dO[ql][96 + lane];
                    dks2 += ss * d_lgt * sh_Q[ql][64 + lane];
                    dks3 += ss * d_lgt * sh_Q[ql][96 + lane];
#endif
                    dms += d_lgt * inv_ms;
                }
            }
        }
        __syncthreads();
    }

    if (valid_s) {
        const long long s_base = (long long)gs * HEAD_DIM;
        dK_slot[s_base + lane] = dks0;
        dK_slot[s_base + 32 + lane] = dks1;
        dV_slot[s_base + lane] = dvs0;
        dV_slot[s_base + 32 + lane] = dvs1;
#if HEAD_DIM == 128
        dK_slot[s_base + 64 + lane] = dks2;
        dK_slot[s_base + 96 + lane] = dks3;
        dV_slot[s_base + 64 + lane] = dvs2;
        dV_slot[s_base + 96 + lane] = dvs3;
#endif
        if (lane == 0) {
            dM_slot[gs] = dms;
        }
    }
}

// Kernel 3c: 逆向写侧扫描（合并闭槽与开放尾槽双路径 dw + 无伪梯度仅非强开 b=1 合并 STE du_b）
extern "C" __global__ __launch_bounds__(128) void slot_scan_bwd_kernel(
    const void* __restrict__ k_in,
    const void* __restrict__ v_in,
    const int* __restrict__ head_offs,
    const float* __restrict__ K_slot,
    const float* __restrict__ V_slot,
    const float* __restrict__ M_slot,
    const int* __restrict__ slot_starts,
    const int* __restrict__ slot_lens,
    const float* __restrict__ dK_slot,
    const float* __restrict__ dV_slot,
    const float* __restrict__ dM_slot,
    const float* __restrict__ G_k_by_t,
    const float* __restrict__ G_v_by_t,
    const float* __restrict__ G_c_by_t,
    const float* __restrict__ d_k_open_by_t,
    const float* __restrict__ d_v_open_by_t,
    const unsigned char* __restrict__ b_flags,
    const float* __restrict__ w_eff_buf,
    const float* __restrict__ w_sig_buf,
    const float* __restrict__ p_b_buf,
    void* __restrict__ dk_out,
    void* __restrict__ dv_out,
    float* __restrict__ dw_raw_out,
    float* __restrict__ du_b_out,
    int B,
    int T,
    int H,
    int dtype_code
) {
    __shared__ float sh_reduce[4];
    __shared__ float sh_suf_Gc;
    __shared__ float sh_cur_m;
    __shared__ int sh_slot_cursor;
    __shared__ bool sh_cur_closed;
    __shared__ float sh_dot_dw;
    __shared__ float sh_dot_ste;

    const int tid = threadIdx.x;
    const int bh = blockIdx.x;
    const int b = bh / H;
    const int h = bh - b * H;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const bool active_d = (tid < HEAD_DIM);
    (void)B;

    const int s_off = head_offs[bh];
    const int s_end = head_offs[bh + 1];

    float suf_Gk = 0.0f;
    float suf_Gv = 0.0f;
    float cur_dk_sum = 0.0f;
    float cur_dv_sum = 0.0f;
    float cur_U = 0.0f;
    float cur_V = 0.0f;

    if (tid == 0) {
        sh_suf_Gc = 0.0f;
        sh_cur_m = 0.0f;
        sh_slot_cursor = s_end - 1;
        sh_cur_closed = false;
    }
    __syncthreads();

    for (int t = T - 1; t >= 0; --t) {
        const long long bht = (long long)bh * T + t;
        const long long bth = ((long long)b * T + t) * H + h;
        const long long bt_vec = bht * HEAD_DIM;

        // 1. 若 t 为某个闭槽末端，则注入闭槽梯度进后缀与 cur_dk_sum
        const int sc = sh_slot_cursor;
        if (sc >= s_off && (slot_starts[sc] + slot_lens[sc] - 1 == t)) {
            const long long s_base = (long long)sc * HEAD_DIM;
            const float m_c = fmaxf(M_slot[sc], 1e-12f);
            const float dkc = active_d ? dK_slot[s_base + tid] : 0.0f;
            const float dvc = active_d ? dV_slot[s_base + tid] : 0.0f;
            const float kc = active_d ? K_slot[s_base + tid] : 0.0f;
            const float vc = active_d ? V_slot[s_base + tid] : 0.0f;

            suf_Gk = dkc / m_c;
            suf_Gv = dvc / m_c;
            cur_dk_sum = dkc;
            cur_dv_sum = dvc;
            cur_U = 0.0f;
            cur_V = 0.0f;

            float gcdot = warp_sum_32(dkc * kc + dvc * vc);
            if (lane == 0) sh_reduce[warp] = gcdot;
            __syncthreads();
            if (tid == 0) {
                float tot = sh_reduce[0] + sh_reduce[1];
                if (HEAD_DIM > 64) tot += sh_reduce[2] + sh_reduce[3];
                sh_suf_Gc = dM_slot[sc] - tot / m_c;
                sh_cur_m = 0.0f;
                sh_cur_closed = true;
            }
            __syncthreads();
        }

        // 2. 累加开放尾槽在前向被查询读取的前缀梯度
        const float gk_o = active_d ? G_k_by_t[bt_vec + tid] : 0.0f;
        const float gv_o = active_d ? G_v_by_t[bt_vec + tid] : 0.0f;
        const float dko = active_d ? d_k_open_by_t[bt_vec + tid] : 0.0f;
        const float dvo = active_d ? d_v_open_by_t[bt_vec + tid] : 0.0f;
        suf_Gk += gk_o;
        suf_Gv += gv_o;
        cur_dk_sum += dko;
        cur_dv_sum += dvo;

        const float weff = w_eff_buf[bht];
        const float k_d = active_d ? load_elem(k_in, bth * HEAD_DIM + tid, dtype_code) : 0.0f;
        const float v_d = active_d ? load_elem(v_in, bth * HEAD_DIM + tid, dtype_code) : 0.0f;
        cur_U += weff * k_d;
        cur_V += weff * v_d;

        if (active_d) {
            store_elem(dk_out, bth * HEAD_DIM + tid, weff * suf_Gk, dtype_code);
            store_elem(dv_out, bth * HEAD_DIM + tid, weff * suf_Gv, dtype_code);
        }

        float dw_part = warp_sum_32(suf_Gk * k_d + suf_Gv * v_d);
        if (lane == 0) sh_reduce[warp] = dw_part;
        __syncthreads();
        if (tid == 0) {
            float tot_dw = sh_reduce[0] + sh_reduce[1];
            if (HEAD_DIM > 64) tot_dw += sh_reduce[2] + sh_reduce[3];
            sh_suf_Gc += G_c_by_t[bht];
            sh_cur_m += weff;
            sh_dot_dw = tot_dw + sh_suf_Gc;

            const unsigned char flg = b_flags[bht];
            const bool b_orig = ((flg & 8) != 0);
            const float ws = w_sig_buf[bht];
            dw_raw_out[bth] = b_orig ? 0.0f : (ws * (1.0f - ws) * sh_dot_dw);
        }
        __syncthreads();

        // 3. 处理槽起点边界 & 仅在 forced_open==0 的 b_seal==1 处算有限差分合并 STE
        const unsigned char flg = b_flags[bht];
        const bool is_seal = ((flg & 1) != 0);
        const bool is_rst = ((flg & 2) != 0);
        const bool is_forced = ((flg & 4) != 0);

        if (is_seal) {
            const int s_prev = sh_cur_closed ? (sh_slot_cursor - 1) : sh_slot_cursor;
            if (t > 0 && !is_forced && s_prev >= s_off && (slot_starts[s_prev] + slot_lens[s_prev] - 1 == t - 1)) {
                const long long sp_base = (long long)s_prev * HEAD_DIM;
                const float ms = M_slot[s_prev];
                const bool nxt_closed = sh_cur_closed;
                const int s_nxt = sh_slot_cursor;
                const float m_nxt = nxt_closed ? M_slot[s_nxt] : sh_cur_m;
                const float ks = active_d ? K_slot[sp_base + tid] : 0.0f;
                const float vs = active_d ? V_slot[sp_base + tid] : 0.0f;
                const float dks = active_d ? dK_slot[sp_base + tid] : 0.0f;
                const float dvs = active_d ? dV_slot[sp_base + tid] : 0.0f;
                const float inv_mn = 1.0f / fmaxf(m_nxt, 1e-12f);
                const float kn = active_d ? (nxt_closed ? K_slot[(long long)s_nxt * HEAD_DIM + tid] : (cur_U * inv_mn)) : 0.0f;
                const float vn = active_d ? (nxt_closed ? V_slot[(long long)s_nxt * HEAD_DIM + tid] : (cur_V * inv_mn)) : 0.0f;
                const float inv_sum = 1.0f / fmaxf(ms + m_nxt, 1e-12f);

                const float term = active_d ? (
                    ((m_nxt * dks - ms * cur_dk_sum) * inv_sum) * (ks - kn) +
                    ((m_nxt * dvs - ms * cur_dv_sum) * inv_sum) * (vs - vn)
                ) : 0.0f;
                float st_part = warp_sum_32(term);
                if (lane == 0) sh_reduce[warp] = st_part;
                __syncthreads();
                if (tid == 0) {
                    float tot_ste = sh_reduce[0] + sh_reduce[1];
                    if (HEAD_DIM > 64) tot_ste += sh_reduce[2] + sh_reduce[3];
                    const float pb = p_b_buf[bht];
                    du_b_out[bth] = pb * (1.0f - pb) * tot_ste;
                }
            } else if (tid == 0) {
                du_b_out[bth] = 0.0f;
            }
            __syncthreads();

            suf_Gk = 0.0f; suf_Gv = 0.0f;
            cur_dk_sum = 0.0f; cur_dv_sum = 0.0f;
            cur_U = 0.0f; cur_V = 0.0f;
            if (tid == 0) {
                if (sh_cur_closed) sh_slot_cursor -= 1;
                sh_cur_closed = false;
                sh_suf_Gc = 0.0f;
                sh_cur_m = 0.0f;
            }
            __syncthreads();
        } else {
            if (tid == 0) {
                du_b_out[bth] = 0.0f;
            }
            if (is_rst) {
                suf_Gk = 0.0f; suf_Gv = 0.0f;
                cur_dk_sum = 0.0f; cur_dv_sum = 0.0f;
                cur_U = 0.0f; cur_V = 0.0f;
                if (tid == 0) {
                    sh_suf_Gc = 0.0f;
                    sh_cur_m = 0.0f;
                }
            }
            __syncthreads();
        }
    }
}
"""

_RAW_MQA_CUDA_SOURCE = _COMMON_IO_HEADER + r"""
#define RAW_D 64
#define MAX_G 16
#define MAX_RAW_CAP 64
#define U_TILE 32
#define U_TILE_BWD 16
#define HT_SIZE 2048

static __device__ __forceinline__ int smem_ht_insert(
    int* ht_keys,
    int* ht_vals,
    int* union_idx,
    int& union_cnt,
    int key
) {
    unsigned int h = ((unsigned int)key * 2654435761u) & (HT_SIZE - 1);
    while (true) {
        const int cur = ht_keys[h];
        if (cur == key) {
            return ht_vals[h];
        }
        if (cur == -1) {
            const int u = union_cnt++;
            ht_keys[h] = key;
            ht_vals[h] = u;
            union_idx[u] = key;
            return u;
        }
        h = (h + 1u) & (HT_SIZE - 1);
    }
}

// 前向核：G=16 仅做 SMEM 并集加载，每查询严格独立因果掩码 + 空槽 theta_raw
extern "C" __global__ __launch_bounds__(128) void raw_mqa_fwd_kernel(
    const void* __restrict__ q_raw,           // [B, T_q, H, 64]
    const void* __restrict__ k_raw,           // [B, T, 64]
    const void* __restrict__ v_raw,           // [B, T, 64]
    const int* __restrict__ top_slot_starts,  // [B, T_q, H, K]
    const int* __restrict__ top_slot_lens,    // [B, T_q, H, K]
    const int* __restrict__ query_pos,        // [B, T_q]
    const int* __restrict__ doc_id,           // [B, T]
    const int* __restrict__ frame_id,         // [B, T]
    const float* __restrict__ theta_raw,      // [H]
    void* __restrict__ out,                   // [B, T_q, H, 64]
    float* __restrict__ lse_out,              // [B, T_q, H]
    float* __restrict__ null_prob_out,        // [B, T_q, H]
    int* __restrict__ raw_counts_out,         // [B, T_q, H]
    int B,
    int T,
    int T_q,
    int H,
    int K,
    int max_raw_tokens,
    int group_size,
    int dtype_code
) {
    __shared__ union {
        struct {
            int ht_keys[HT_SIZE];
            int ht_vals[HT_SIZE];
            int q_idx[MAX_G][MAX_RAW_CAP];
        } sel;
        struct {
            float k[U_TILE][65];
            float v[U_TILE][65];
        } kv;
    } sh_mem;

    __shared__ int sh_union[MAX_G * MAX_RAW_CAP];
    __shared__ short sh_q_upos[MAX_G][MAX_RAW_CAP];
    __shared__ unsigned char sh_q_slot[MAX_G][MAX_RAW_CAP];
    __shared__ int sh_q_cnt[MAX_G];
    __shared__ int sh_union_cnt;
    __shared__ float sh_out[MAX_G][65];
    __shared__ float sh_q[MAX_G][65];
    __shared__ float sh_m[MAX_G];
    __shared__ float sh_l[MAX_G];
    __shared__ int sh_qp[MAX_G];

    const int tid = threadIdx.x;
    const int n_grp = (T_q + group_size - 1) / group_size;
    const int bh_grp = blockIdx.x;
    const int bh = bh_grp / n_grp;
    const int grp = bh_grp - bh * n_grp;
    const int b = bh / H;
    const int h = bh - b * H;
    const int iq_base = grp * group_size;
    const int g_cnt = min(group_size, T_q - iq_base);
    (void)B;

    const float scale = rsqrtf((float)RAW_D);
    const int cap_tok = min(max_raw_tokens, MAX_RAW_CAP);

    for (int i = tid; i < HT_SIZE; i += 128) {
        sh_mem.sel.ht_keys[i] = -1;
    }
    if (tid < MAX_G) {
        sh_q_cnt[tid] = 0;
        sh_m[tid] = theta_raw[h];
        sh_l[tid] = 1.0f;
        sh_qp[tid] = (tid < g_cnt) ? query_pos[(long long)b * T_q + iq_base + tid] : -1;
    }
    __syncthreads();
    for (int i = tid; i < MAX_G * 65; i += 128) {
        const int gg = i / 65;
        const int dd = i - gg * 65;
        sh_out[gg][dd] = 0.0f;
        if (dd < 64 && gg < g_cnt && sh_qp[gg] >= 0 && sh_qp[gg] < T) {
            const long long q_off = (((long long)b * T_q + iq_base + gg) * H + h) * 64 + dd;
            sh_q[gg][dd] = load_elem(q_raw, q_off, dtype_code);
        } else {
            sh_q[gg][dd] = 0.0f;
        }
    }
    __syncthreads();

    // 1. 每个查询 g 严格独立选出自己合法的原文词（绝对不看同组其他查询！）
    if (tid < g_cnt) {
        const int g = tid;
        const int qp = sh_qp[g];
        int cnt = 0;
        if (qp >= 0 && qp < T) {
            const int q_doc = doc_id[(long long)b * T + qp];
            const int q_frm = frame_id[(long long)b * T + qp];
            const long long slot_base = (((long long)b * T_q + iq_base + g) * H + h) * K;
            for (int r = 0; r < K && cnt < cap_tok; ++r) {
                const int s0 = top_slot_starts[slot_base + r];
                const int slen = top_slot_lens[slot_base + r];
                if (s0 < 0 || slen <= 0) continue;
                for (int off = 0; off < slen && cnt < cap_tok; ++off) {
                    const int idx = s0 + off;
                    if (idx < 0 || idx >= T) continue;
                    const long long bt_idx = (long long)b * T + idx;
                    if (doc_id[bt_idx] != q_doc) continue;
                    if (!((idx < qp) || (q_frm >= 0 && frame_id[bt_idx] == q_frm))) continue;
                    // 去重（确保即使有重叠槽也不重复选）
                    bool dup = false;
                    for (int prev = 0; prev < cnt; ++prev) {
                        if (sh_mem.sel.q_idx[g][prev] == idx) {
                            dup = true;
                            break;
                        }
                    }
                    if (!dup) {
                        sh_mem.sel.q_idx[g][cnt] = idx;
                        sh_q_slot[g][cnt] = (unsigned char)r;
                        cnt += 1;
                    }
                }
            }
        }
        sh_q_cnt[g] = cnt;
    }
    __syncthreads();

    // 2. 构建去重并集映射表（仅用于后续 SMEM 合并加载！）
    if (tid == 0) {
        int u_cnt = 0;
        for (int g = 0; g < g_cnt; ++g) {
            const int cnt = sh_q_cnt[g];
            for (int m = 0; m < cnt; ++m) {
                const int key = sh_mem.sel.q_idx[g][m];
                const int u = smem_ht_insert(sh_mem.sel.ht_keys, sh_mem.sel.ht_vals, sh_union, u_cnt, key);
                sh_q_upos[g][m] = (short)u;
            }
        }
        sh_union_cnt = u_cnt;
    }
    __syncthreads();

    const int u_total = sh_union_cnt;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    // 3. 分块载入并集 k_raw, v_raw 至 SMEM，各查询仅对自身选中词更新在线 Softmax
    for (int u0 = 0; u0 < u_total; u0 += U_TILE_BWD) {
        const int u_cnt = min(U_TILE_BWD, u_total - u0);
        for (int idx = tid; idx < u_cnt * 64; idx += 128) {
            const int ul = idx >> 6;
            const int d = idx & 63;
            const int tok_i = sh_union[u0 + ul];
            const long long kv_off = ((long long)b * T + tok_i) * 64 + d;
            sh_mem.kv.k[ul][d] = load_elem(k_raw, kv_off, dtype_code);
            sh_mem.kv.v[ul][d] = load_elem(v_raw, kv_off, dtype_code);
        }
        __syncthreads();

        for (int g = warp; g < g_cnt; g += 4) {
            const int cnt = sh_q_cnt[g];
            const float q0 = sh_q[g][lane];
            const float q1 = sh_q[g][32 + lane];
            for (int m = 0; m < cnt; ++m) {
                const int up = (int)sh_q_upos[g][m];
                if (up >= u0 && up < u0 + u_cnt) {
                    const int ul = up - u0;
                    const float dot = warp_sum_32(q0 * sh_mem.kv.k[ul][lane] + q1 * sh_mem.kv.k[ul][32 + lane]);
                    const float lgt = scale * dot;
                    const float m_old = sh_m[g];
                    if (lgt > m_old) {
                        const float sc = expf(m_old - lgt);
                        sh_out[g][lane] = sh_out[g][lane] * sc + sh_mem.kv.v[ul][lane];
                        sh_out[g][32 + lane] = sh_out[g][32 + lane] * sc + sh_mem.kv.v[ul][32 + lane];
                        if (lane == 0) {
                            sh_l[g] = sh_l[g] * sc + 1.0f;
                            sh_m[g] = lgt;
                        }
                    } else {
                        const float wt = expf(lgt - m_old);
                        sh_out[g][lane] += wt * sh_mem.kv.v[ul][lane];
                        sh_out[g][32 + lane] += wt * sh_mem.kv.v[ul][32 + lane];
                        if (lane == 0) {
                            sh_l[g] += wt;
                        }
                    }
                    __syncwarp();
                }
            }
        }
        __syncthreads();
    }

    // 4. 写出结果与元数据
    for (int g = warp; g < g_cnt; g += 4) {
        const long long bqh = ((long long)b * T_q + iq_base + g) * H + h;
        const float inv_l = 1.0f / sh_l[g];
        const float lse = sh_m[g] + logf(sh_l[g]);
        const bool valid = (sh_qp[g] >= 0 && sh_qp[g] < T);
        const long long out_off = bqh * 64;
        store_elem(out, out_off + lane, valid ? (sh_out[g][lane] * inv_l) : 0.0f, dtype_code);
        store_elem(out, out_off + 32 + lane, valid ? (sh_out[g][32 + lane] * inv_l) : 0.0f, dtype_code);
        if (lane == 0) {
            lse_out[bqh] = valid ? lse : 0.0f;
            null_prob_out[bqh] = valid ? expf(theta_raw[h] - lse) : 1.0f;
            raw_counts_out[bqh] = sh_q_cnt[g];
        }
    }
}

// 反向核：SMEM 归约去重后写回 shared k_raw, v_raw，同时回传中心化路由 STE 至 top_slot_alpha
extern "C" __global__ __launch_bounds__(128) void raw_mqa_bwd_kernel(
    const void* __restrict__ q_raw,
    const void* __restrict__ k_raw,
    const void* __restrict__ v_raw,
    const int* __restrict__ top_slot_starts,
    const int* __restrict__ top_slot_lens,
    const float* __restrict__ top_slot_alpha,
    const int* __restrict__ query_pos,
    const int* __restrict__ doc_id,
    const int* __restrict__ frame_id,
    const float* __restrict__ theta_raw,
    const void* __restrict__ out_in,
    const float* __restrict__ lse_in,
    const void* __restrict__ d_out_in,
    void* __restrict__ dq_raw_out,
    float* __restrict__ dk_raw_acc,         // [B, T, 64] FP32
    float* __restrict__ dv_raw_acc,         // [B, T, 64] FP32
    float* __restrict__ d_top_alpha_out,    // [B, T_q, H, K]
    float* __restrict__ d_theta_raw_out,    // [H]
    int B,
    int T,
    int T_q,
    int H,
    int K,
    float lambda_route,
    int max_raw_tokens,
    int group_size,
    int dtype_code
) {
    __shared__ union {
        struct {
            int ht_keys[HT_SIZE];
            int ht_vals[HT_SIZE];
            int q_idx[MAX_G][MAX_RAW_CAP];
        } sel;
        struct {
            float k[U_TILE_BWD][65];
            float v[U_TILE_BWD][65];
            float dk[U_TILE_BWD][65];
            float dv[U_TILE_BWD][65];
        } kv;
    } sh_mem;

    __shared__ int sh_union[MAX_G * MAX_RAW_CAP];
    __shared__ short sh_q_upos[MAX_G][MAX_RAW_CAP];
    __shared__ unsigned char sh_q_slot[MAX_G][MAX_RAW_CAP];
    __shared__ int sh_q_cnt[MAX_G];
    __shared__ int sh_union_cnt;
    __shared__ float sh_q[MAX_G][65];
    __shared__ float sh_do[MAX_G][65];
    __shared__ float sh_dq[MAX_G][65];
    __shared__ float sh_Dq[MAX_G];
    __shared__ float sh_lse[MAX_G];
    __shared__ int sh_qp[MAX_G];
    __shared__ float sh_d_alpha_slot[MAX_G][16]; // 兼容 K <= 16
    __shared__ float sh_d_theta_grp;

    const int tid = threadIdx.x;
    const int n_grp = (T_q + group_size - 1) / group_size;
    const int bh_grp = blockIdx.x;
    const int bh = bh_grp / n_grp;
    const int grp = bh_grp - bh * n_grp;
    const int b = bh / H;
    const int h = bh - b * H;
    const int iq_base = grp * group_size;
    const int g_cnt = min(group_size, T_q - iq_base);
    (void)B;

    const float scale = rsqrtf((float)RAW_D);
    const int cap_tok = min(max_raw_tokens, MAX_RAW_CAP);
    const int warp = tid >> 5;
    const int lane = tid & 31;

    for (int i = tid; i < HT_SIZE; i += 128) {
        sh_mem.sel.ht_keys[i] = -1;
    }
    if (tid == 0) sh_d_theta_grp = 0.0f;
    if (tid < MAX_G) {
        sh_q_cnt[tid] = 0;
        sh_qp[tid] = (tid < g_cnt) ? query_pos[(long long)b * T_q + iq_base + tid] : -1;
        sh_Dq[tid] = 0.0f;
        sh_lse[tid] = 0.0f;
        for (int r = 0; r < 16; ++r) sh_d_alpha_slot[tid][r] = 0.0f;
    }
    __syncthreads();
    for (int i = tid; i < MAX_G * 65; i += 128) {
        const int gg = i / 65;
        const int dd = i - gg * 65;
        sh_dq[gg][dd] = 0.0f;
        if (dd < 64 && gg < g_cnt && sh_qp[gg] >= 0 && sh_qp[gg] < T) {
            const long long q_off = (((long long)b * T_q + iq_base + gg) * H + h) * 64 + dd;
            sh_q[gg][dd] = load_elem(q_raw, q_off, dtype_code);
            sh_do[gg][dd] = load_elem(d_out_in, q_off, dtype_code);
        } else {
            sh_q[gg][dd] = 0.0f;
            sh_do[gg][dd] = 0.0f;
        }
    }
    __syncthreads();

    for (int g = warp; g < g_cnt; g += 4) {
        if (sh_qp[g] >= 0 && sh_qp[g] < T) {
            const long long bqh = ((long long)b * T_q + iq_base + g) * H + h;
            const long long q_off = bqh * 64;
            const float o0 = load_elem(out_in, q_off + lane, dtype_code);
            const float o1 = load_elem(out_in, q_off + 32 + lane, dtype_code);
            const float Dq = warp_sum_32(sh_do[g][lane] * o0 + sh_do[g][32 + lane] * o1);
            if (lane == 0) {
                const float lse = lse_in[bqh];
                sh_Dq[g] = Dq;
                sh_lse[g] = lse;
                const float p_null = expf(theta_raw[h] - lse);
                atomicAdd(&sh_d_theta_grp, -p_null * Dq);
            }
        }
    }

    if (tid < g_cnt) {
        const int g = tid;
        const int qp = sh_qp[g];
        int cnt = 0;
        if (qp >= 0 && qp < T) {
            const int q_doc = doc_id[(long long)b * T + qp];
            const int q_frm = frame_id[(long long)b * T + qp];
            const long long slot_base = (((long long)b * T_q + iq_base + g) * H + h) * K;
            for (int r = 0; r < K && cnt < cap_tok; ++r) {
                const int s0 = top_slot_starts[slot_base + r];
                const int slen = top_slot_lens[slot_base + r];
                if (s0 < 0 || slen <= 0) continue;
                for (int off = 0; off < slen && cnt < cap_tok; ++off) {
                    const int idx = s0 + off;
                    if (idx < 0 || idx >= T) continue;
                    const long long bt_idx = (long long)b * T + idx;
                    if (doc_id[bt_idx] != q_doc) continue;
                    if (!((idx < qp) || (q_frm >= 0 && frame_id[bt_idx] == q_frm))) continue;
                    bool dup = false;
                    for (int prev = 0; prev < cnt; ++prev) {
                        if (sh_mem.sel.q_idx[g][prev] == idx) {
                            dup = true;
                            break;
                        }
                    }
                    if (!dup) {
                        sh_mem.sel.q_idx[g][cnt] = idx;
                        sh_q_slot[g][cnt] = (unsigned char)r;
                        cnt += 1;
                    }
                }
            }
        }
        sh_q_cnt[g] = cnt;
    }
    __syncthreads();

    if (tid == 0) {
        int u_cnt = 0;
        for (int g = 0; g < g_cnt; ++g) {
            const int cnt = sh_q_cnt[g];
            for (int m = 0; m < cnt; ++m) {
                const int key = sh_mem.sel.q_idx[g][m];
                const int u = smem_ht_insert(sh_mem.sel.ht_keys, sh_mem.sel.ht_vals, sh_union, u_cnt, key);
                sh_q_upos[g][m] = (short)u;
            }
        }
        sh_union_cnt = u_cnt;
    }
    __syncthreads();

    const int u_total = sh_union_cnt;

    for (int u0 = 0; u0 < u_total; u0 += U_TILE_BWD) {
        const int u_cnt = min(U_TILE_BWD, u_total - u0);
        for (int idx = tid; idx < u_cnt * 64; idx += 128) {
            const int ul = idx >> 6;
            const int d = idx & 63;
            const int tok_i = sh_union[u0 + ul];
            const long long kv_off = ((long long)b * T + tok_i) * 64 + d;
            sh_mem.kv.k[ul][d] = load_elem(k_raw, kv_off, dtype_code);
            sh_mem.kv.v[ul][d] = load_elem(v_raw, kv_off, dtype_code);
            sh_mem.kv.dk[ul][d] = 0.0f;
            sh_mem.kv.dv[ul][d] = 0.0f;
        }
        __syncthreads();

        // 逐个处理 g（用全部 4 warp 并行按 token 或 per-warp? 注意同一 ul 可能被多个 g 命中，所以先逐 g 或 atomicAdd SMEM！）
        for (int g = warp; g < g_cnt; g += 4) {
            const int cnt = sh_q_cnt[g];
            const float q0 = sh_q[g][lane];
            const float q1 = sh_q[g][32 + lane];
            const float do0 = sh_do[g][lane];
            const float do1 = sh_do[g][32 + lane];
            const float Dq = sh_Dq[g];
            const float lse = sh_lse[g];
            for (int m = 0; m < cnt; ++m) {
                const int up = (int)sh_q_upos[g][m];
                if (up >= u0 && up < u0 + u_cnt) {
                    const int ul = up - u0;
                    const float k0 = sh_mem.kv.k[ul][lane];
                    const float k1 = sh_mem.kv.k[ul][32 + lane];
                    const float v0 = sh_mem.kv.v[ul][lane];
                    const float v1 = sh_mem.kv.v[ul][32 + lane];
                    const float dot = warp_sum_32(q0 * k0 + q1 * k1);
                    const float dv_dot = warp_sum_32(do0 * v0 + do1 * v1);
                    const float P = expf(scale * dot - lse);
                    const float d_lgt = P * (dv_dot - Dq);

                    sh_dq[g][lane] += scale * d_lgt * k0;
                    sh_dq[g][32 + lane] += scale * d_lgt * k1;
                    atomicAdd(&sh_mem.kv.dk[ul][lane], scale * d_lgt * q0);
                    atomicAdd(&sh_mem.kv.dk[ul][32 + lane], scale * d_lgt * q1);
                    atomicAdd(&sh_mem.kv.dv[ul][lane], P * do0);
                    atomicAdd(&sh_mem.kv.dv[ul][32 + lane], P * do1);
                    if (lane == 0) {
                        const int sl = (int)sh_q_slot[g][m];
                        sh_d_alpha_slot[g][sl] += lambda_route * d_lgt;
                    }
                    __syncwarp();
                }
            }
        }
        __syncthreads();

        for (int idx = tid; idx < u_cnt * 64; idx += 128) {
            const int ul = idx >> 6;
            const int d = idx & 63;
            const int tok_i = sh_union[u0 + ul];
            const long long kv_off = ((long long)b * T + tok_i) * 64 + d;
            atomicAdd(&dk_raw_acc[kv_off], sh_mem.kv.dk[ul][d]);
            atomicAdd(&dv_raw_acc[kv_off], sh_mem.kv.dv[ul][d]);
        }
        __syncthreads();
    }

    if (tid == 0 && sh_d_theta_grp != 0.0f) {
        atomicAdd(&d_theta_raw_out[h], sh_d_theta_grp);
    }
    for (int g = warp; g < g_cnt; g += 4) {
        const long long bqh = ((long long)b * T_q + iq_base + g) * H + h;
        const bool valid = (sh_qp[g] >= 0 && sh_qp[g] < T);
        const long long out_off = bqh * 64;
        store_elem(dq_raw_out, out_off + lane, valid ? sh_dq[g][lane] : 0.0f, dtype_code);
        store_elem(dq_raw_out, out_off + 32 + lane, valid ? sh_dq[g][32 + lane] : 0.0f, dtype_code);
        if (lane < K) {
            const long long top_off = bqh * K + lane;
            const float al = top_slot_alpha[top_off];
            const float da = (valid && al >= 1e-6f) ? (sh_d_alpha_slot[g][lane] / al) : 0.0f;
            d_top_alpha_out[top_off] = da;
        }
    }
}
"""

_SLOT_FUNC_NAMES = [
    "slot_count_heads_kernel",
    "slot_plan_arena_kernel",
    "slot_scan_compact_fwd_kernel",
    "slot_attn_fwd_kernel",
    "slot_attn_bwd_q_kernel",
    "slot_attn_bwd_kv_kernel",
    "slot_scan_bwd_kernel",
]

_RAW_FUNC_NAMES = [
    "raw_mqa_fwd_kernel",
    "raw_mqa_bwd_kernel",
]


def _get_slot_kernels(head_dim: int, sm_major: int, sm_minor: int, top_k: int = 4) -> dict[str, Any]:
    if head_dim not in (64, 128):
        raise ValueError(f"slot_mha NVRTC 仅支持 head_dim in (64, 128)，得到 {head_dim}")
    key = (head_dim, sm_major, sm_minor) if top_k == 4 else (head_dim * 1000 + top_k, sm_major, sm_minor)
    cached = _SLOT_KERNEL_CACHE.get(key)
    if cached is not None:
        return cached

    flags = [f"-DHEAD_DIM={head_dim}", f"-DTOP_K={top_k}", "--use_fast_math"]
    raw_bin, bin_kind, cache_hit = _compile_with_cache(_SLOT_CUDA_SOURCE, sm_major, sm_minor, flags, tag="slot_mha")
    _ensure_thread_ctx()

    cu = _CU_LIB
    mod = ctypes.c_void_p()
    bin_buf = (ctypes.c_ubyte * len(raw_bin)).from_buffer_copy(raw_bin)
    rc = cu.cuModuleLoadData(ctypes.byref(mod), ctypes.cast(bin_buf, ctypes.c_void_p))
    if rc != 0:
        raise RuntimeError(f"cuModuleLoadData (slot_mha/{bin_kind}) 失败：{rc}")

    funcs: dict[str, ctypes.c_void_p] = {}
    meta: dict[str, dict[str, int]] = {}
    for name in _SLOT_FUNC_NAMES:
        fn = ctypes.c_void_p()
        rc = cu.cuModuleGetFunction(ctypes.byref(fn), mod, name.encode("utf-8"))
        if rc != 0:
            cu.cuModuleUnload(mod)
            raise RuntimeError(f"cuModuleGetFunction (slot_mha/{name}) 失败：{rc}")
        funcs[name] = fn

        def _attr(a: int) -> int:
            v = ctypes.c_int()
            cu.cuFuncGetAttribute(ctypes.byref(v), a, fn)
            return int(v.value)

        meta[name] = {
            "local_spill_bytes": _attr(CU_FUNC_ATTRIBUTE_LOCAL_SIZE_BYTES),
            "regs": _attr(CU_FUNC_ATTRIBUTE_NUM_REGS),
            "shared_bytes": _attr(CU_FUNC_ATTRIBUTE_SHARED_SIZE_BYTES),
        }

    sm_count = int(torch.cuda.get_device_properties(torch.cuda.current_device()).multi_processor_count)
    entry = {
        "module": mod,
        "funcs": funcs,
        "meta": meta,
        "bin_kind": bin_kind,
        "cache_hit": cache_hit,
        "sm_count": sm_count,
    }
    _SLOT_KERNEL_CACHE[key] = entry
    return entry


def _get_raw_kernels(sm_major: int, sm_minor: int) -> dict[str, Any]:
    key = (sm_major, sm_minor)
    cached = _RAW_KERNEL_CACHE.get(key)
    if cached is not None:
        return cached

    flags = ["--use_fast_math"]
    raw_bin, bin_kind, cache_hit = _compile_with_cache(_RAW_MQA_CUDA_SOURCE, sm_major, sm_minor, flags, tag="raw_mqa")
    _ensure_thread_ctx()

    cu = _CU_LIB
    mod = ctypes.c_void_p()
    bin_buf = (ctypes.c_ubyte * len(raw_bin)).from_buffer_copy(raw_bin)
    rc = cu.cuModuleLoadData(ctypes.byref(mod), ctypes.cast(bin_buf, ctypes.c_void_p))
    if rc != 0:
        raise RuntimeError(f"cuModuleLoadData (raw_mqa/{bin_kind}) 失败：{rc}")

    funcs: dict[str, ctypes.c_void_p] = {}
    meta: dict[str, dict[str, int]] = {}
    for name in _RAW_FUNC_NAMES:
        fn = ctypes.c_void_p()
        rc = cu.cuModuleGetFunction(ctypes.byref(fn), mod, name.encode("utf-8"))
        if rc != 0:
            cu.cuModuleUnload(mod)
            raise RuntimeError(f"cuModuleGetFunction (raw_mqa/{name}) 失败：{rc}")
        funcs[name] = fn

        def _attr(a: int) -> int:
            v = ctypes.c_int()
            cu.cuFuncGetAttribute(ctypes.byref(v), a, fn)
            return int(v.value)

        meta[name] = {
            "local_spill_bytes": _attr(CU_FUNC_ATTRIBUTE_LOCAL_SIZE_BYTES),
            "regs": _attr(CU_FUNC_ATTRIBUTE_NUM_REGS),
            "shared_bytes": _attr(CU_FUNC_ATTRIBUTE_SHARED_SIZE_BYTES),
        }

    entry = {
        "module": mod,
        "funcs": funcs,
        "meta": meta,
        "bin_kind": bin_kind,
        "cache_hit": cache_hit,
    }
    _RAW_KERNEL_CACHE[key] = entry
    return entry


def slot_mha_available() -> bool:
    """检查当前环境是否支持 NVRTC Slot MHA 与 Raw MQA 核执行。"""
    if not torch.cuda.is_available():
        return False
    try:
        _load_nvrtc_only()
        return True
    except Exception:
        return False


def compile_slot_mha_offline(arch: Any = None) -> dict[str, Any]:
    """纯 CPU 离线编译 Slot MHA（dh=64/128）与 Raw MQA 核，写入 SHA-256 缓存并返回 ELF 指标。"""
    maj, min_ = _parse_arch(arch)
    all_kernels: dict[str, dict[str, int]] = {}
    logs: list[str] = []
    bin_kind = "cubin"
    max_spill = 0
    max_regs = 0

    for dh in (64, 128):
        flags = [f"-DHEAD_DIM={dh}", "-DTOP_K=4", "--use_fast_math"]
        raw, kind, _hit, log_text = _compile_source_offline(
            _SLOT_CUDA_SOURCE, maj, min_, flags, tag="slot_mha", prefer_cubin=True, use_cache=True,
        )
        if kind != "cubin":
            bin_kind = kind
        if log_text:
            logs.append(f"[slot dh={dh}] {log_text}")
        elf = _parse_cubin_elf_metrics(raw) if kind == "cubin" else {}
        for kname in _SLOT_FUNC_NAMES:
            if kname in elf:
                m = elf[kname]
                all_kernels[f"dh{dh}_{kname}"] = m
                max_spill = max(max_spill, int(m.get("local_spill_bytes", 0)))
                max_regs = max(max_regs, int(m.get("regs", 0)))

    raw_mqa, kind_mqa, _hit_mqa, log_mqa = _compile_source_offline(
        _RAW_MQA_CUDA_SOURCE, maj, min_, ["--use_fast_math"], tag="raw_mqa", prefer_cubin=True, use_cache=True,
    )
    if kind_mqa != "cubin":
        bin_kind = kind_mqa
    if log_mqa:
        logs.append(f"[raw_mqa] {log_mqa}")
    elf_mqa = _parse_cubin_elf_metrics(raw_mqa) if kind_mqa == "cubin" else {}
    for kname in _RAW_FUNC_NAMES:
        if kname in elf_mqa:
            m = elf_mqa[kname]
            all_kernels[kname] = m
            max_spill = max(max_spill, int(m.get("local_spill_bytes", 0)))
            max_regs = max(max_regs, int(m.get("regs", 0)))

    return {
        "nvrtc_path": _NVRTC_PATH,
        "nvrtc_version": _NVRTC_VERSION,
        "sm": f"sm_{maj}{min_}",
        "bin_kind": bin_kind,
        "compile_log": "\n".join(logs),
        "local_spill_bytes": max_spill,
        "max_regs": max_regs,
        "expected_kernels": list(_SLOT_FUNC_NAMES) + list(_RAW_FUNC_NAMES),
        "kernels": all_kernels,
    }


def get_slot_mha_kernel_info(head_dim: int | None = None, arch: Any = None) -> dict[str, Any]:
    """返回已加载 Slot MHA 与 Raw MQA NVRTC 核的架构、缓存命中、寄存器与溢出状态。"""
    if not torch.cuda.is_available():
        return {"available": False}
    maj, min_ = _parse_arch(arch) if arch is not None else torch.cuda.get_device_capability()
    dims = (64, 128) if head_dim is None else (int(head_dim),)
    all_kernels: dict[str, dict[str, int]] = {}
    max_spill = 0
    max_regs = 0
    bin_kind = "cubin"
    cache_hit = True

    for dh in dims:
        info = _get_slot_kernels(dh, maj, min_)
        if info["bin_kind"] != "cubin":
            bin_kind = info["bin_kind"]
        cache_hit = cache_hit and bool(info["cache_hit"])
        for kname, m in info["meta"].items():
            all_kernels[f"dh{dh}_{kname}"] = m
            max_spill = max(max_spill, int(m["local_spill_bytes"]))
            max_regs = max(max_regs, int(m["regs"]))

    raw_info = _get_raw_kernels(maj, min_)
    if raw_info["bin_kind"] != "cubin":
        bin_kind = raw_info["bin_kind"]
    cache_hit = cache_hit and bool(raw_info["cache_hit"])
    for kname, m in raw_info["meta"].items():
        all_kernels[kname] = m
        max_spill = max(max_spill, int(m["local_spill_bytes"]))
        max_regs = max(max_regs, int(m["regs"]))

    return {
        "available": True,
        "nvrtc_path": _NVRTC_PATH,
        "nvrtc_version": _NVRTC_VERSION,
        "sm": f"sm_{maj}{min_}",
        "bin_kind": bin_kind,
        "cache_hit": cache_hit,
        "local_spill_bytes": max_spill,
        "max_regs": max_regs,
        "kernels": all_kernels,
    }


def _dtype_to_code(dtype: torch.dtype) -> int:
    if dtype == torch.float32:
        return 0
    if dtype == torch.bfloat16:
        return 1
    if dtype == torch.float16:
        return 2
    raise ValueError(f"不支持的数据类型：{dtype}")


# ---------------------------------------------------------------------------
# Eager PyTorch 参考实现：slot_compress_and_attn_eager（含精确无偏 STE 自定义反传）
# ---------------------------------------------------------------------------

def _slot_eager_forward_core(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    u_b: torch.Tensor,
    w_raw: torch.Tensor,
    forced_open: torch.Tensor,
    rand_open: torch.Tensor,
    doc_id: torch.Tensor,
    frame_id: torch.Tensor,
    sink_sigma: torch.Tensor,
    ssmax_gamma: torch.Tensor,
    query_indices: torch.Tensor | None,
    m_max: int,
    s_cap_ratio: float,
    expand_beta0: torch.Tensor | None,
    expand_beta1: torch.Tensor | None,
    top_k: int,
    *,
    return_intermediates: bool = False,
):
    B, T, H, dh = q.shape[0], k.shape[1], q.shape[2], q.shape[3]
    T_q = q.shape[1]
    device = q.device
    out_dtype = q.dtype

    q_f = q.float()
    k_f = k.float()
    v_f = v.float()
    u_f = u_b.float()
    w_f = w_raw.float()
    fo_b = forced_open.to(torch.bool)
    ro_b = rand_open.to(torch.bool)
    doc_i = doc_id.to(torch.int64)
    frm_i = frame_id.to(torch.int64)
    sink_f = sink_sigma.float()
    gam_f = ssmax_gamma.float()
    eb0 = expand_beta0.float() if expand_beta0 is not None else torch.ones((H,), dtype=torch.float32, device=device)
    eb1 = expand_beta1.float() if expand_beta1 is not None else torch.ones((H,), dtype=torch.float32, device=device)

    if T == 0 or B == 0 or H == 0:
        S_cap = max(max(1, B * H), math.ceil(s_cap_ratio * 0.25 * max(1, B) * max(1, H) * max(1, T)))
        out_empty = torch.zeros((B, T_q, H, dh), dtype=out_dtype, device=device)
        top_al = torch.zeros((B, T_q, H, top_k), dtype=torch.float32, device=device)
        aux = {
            "slot_starts": torch.full((S_cap,), -1, dtype=torch.int32, device=device),
            "slot_lens": torch.zeros((S_cap,), dtype=torch.int32, device=device),
            "slot_disp": torch.zeros((S_cap,), dtype=torch.float32, device=device),
            "slot_head_offs": torch.zeros((B * H + 1,), dtype=torch.int32, device=device),
            "top_slot_starts": torch.zeros((B, T_q, H, top_k), dtype=torch.int32, device=device),
            "top_slot_lens": torch.zeros((B, T_q, H, top_k), dtype=torch.int32, device=device),
            "top_slot_alpha": top_al,
            "top_slot_disp": torch.zeros((B, T_q, H, top_k), dtype=torch.float32, device=device),
            "hard_rate_layer": torch.zeros((), dtype=torch.float32, device=device),
            "hard_rate_per_head": torch.zeros((H,), dtype=torch.float32, device=device),
            "overflow_count": torch.zeros((), dtype=torch.int32, device=device),
        }
        return out_empty, aux

    S_cap = max(max(1, B * H), math.ceil(s_cap_ratio * 0.25 * B * H * T))

    # 1. CPU/GPU 参考扫描（向量化到 [B, H] 上，仅沿 T 循环）
    p_b = torch.sigmoid(u_f)
    w_sig = torch.sigmoid(w_f)

    # 先逐 (b, h) 统计需求（用 Python 列表存标量路径以避免图内奇异，仅 eager 使用）
    raw_n_closed = [0] * (B * H)
    head_hard = [0] * (B * H)
    head_nonf = [0] * (B * H)

    # 先转到 CPU 做索引结构扫描以保证与 CUDA 控制流 100% 比特对齐（张量计算保持在 device）
    pb_cpu = p_b.detach().cpu()
    fo_cpu = fo_b.detach().cpu()
    ro_cpu = ro_b.detach().cpu()
    doc_cpu = doc_i.detach().cpu()
    frm_cpu = frm_i.detach().cpu()

    for b in range(B):
        d_row = doc_cpu[b].tolist()
        f_row = frm_cpu[b].tolist()
        for h in range(H):
            bh = b * H + h
            cur_age = 0
            closed_cnt = 0
            h_cnt = 0
            nf_cnt = 0
            pb_list = pb_cpu[b, :, h].tolist()
            fo_list = fo_cpu[b, :, h].tolist()
            ro_list = ro_cpu[b, :, h].tolist()
            for t in range(T):
                doc_chg = (t > 0) and (d_row[t] != d_row[t - 1])
                frm_chg = (t > 0) and (f_row[t] != f_row[t - 1])
                age_frc = (t > 0) and (cur_age >= m_max)
                eff_f = (t == 0) or doc_chg or frm_chg or age_frc or bool(fo_list[t])
                hard_bit = pb_list[t] >= 0.5
                b_open = hard_bit or eff_f or bool(ro_list[t])
                if not eff_f:
                    nf_cnt += 1
                    if hard_bit:
                        h_cnt += 1
                if t > 0 and b_open:
                    closed_cnt += 1
                cur_age = 1 if b_open else (cur_age + 1)
            raw_n_closed[bh] = closed_cnt
            head_hard[bh] = h_cnt
            head_nonf[bh] = nf_cnt

    per_bh_cap = max(1, S_cap // max(1, B * H))
    cap_bh = [min(c, per_bh_cap) for c in raw_n_closed]
    overflow_val = sum(max(0, c - per_bh_cap) for c in raw_n_closed)

    head_offs = [0]
    for c in cap_bh:
        head_offs.append(head_offs[-1] + c)

    hard_rate_head = torch.zeros((H,), dtype=torch.float32, device=device)
    tot_h, tot_nf = 0, 0
    for h in range(H):
        hh = sum(head_hard[b * H + h] for b in range(B))
        hn = sum(head_nonf[b * H + h] for b in range(B))
        hard_rate_head[h] = float(hh) / max(1.0, float(hn))
        tot_h += hh
        tot_nf += hn
    hard_rate_layer = torch.tensor(float(tot_h) / max(1.0, float(tot_nf)), dtype=torch.float32, device=device)
    overflow_tensor = torch.tensor(overflow_val, dtype=torch.int32, device=device)

    # 2. 构建闭槽表与开放尾槽序列状态（可微）
    total_used = head_offs[-1]
    slot_starts = torch.full((S_cap,), -1, dtype=torch.int32, device=device)
    slot_lens = torch.zeros((S_cap,), dtype=torch.int32, device=device)
    slot_disp = torch.zeros((S_cap,), dtype=torch.float32, device=device)

    K_slots_list = [None] * total_used
    V_slots_list = [None] * total_used
    M_slots_list = [None] * total_used
    slot_doc_list = [0] * total_used
    slot_frm_list = [-1] * total_used

    tok_closed_mask = [[False] * T for _ in range(B * H)]
    open_U_tok = [[None] * T for _ in range(B * H)]
    open_V_tok = [[None] * T for _ in range(B * H)]
    open_m_tok = [[None] * T for _ in range(B * H)]
    open_Q_tok = [[None] * T for _ in range(B * H)]
    open_st_tok = [[0] * T for _ in range(B * H)]
    open_ln_tok = [[0] * T for _ in range(B * H)]

    for b in range(B):
        d_row = doc_cpu[b].tolist()
        f_row = frm_cpu[b].tolist()
        for h in range(H):
            bh = b * H + h
            off_base = head_offs[bh]
            my_cap = cap_bh[bh]
            pb_list = pb_cpu[b, :, h].tolist()
            fo_list = fo_cpu[b, :, h].tolist()
            ro_list = ro_cpu[b, :, h].tolist()

            cur_U = torch.zeros((dh,), dtype=torch.float32, device=device)
            cur_V = torch.zeros((dh,), dtype=torch.float32, device=device)
            cur_m = torch.zeros((), dtype=torch.float32, device=device)
            cur_Q = torch.zeros((), dtype=torch.float32, device=device)
            cur_st = 0
            cur_ln = 0
            emitted = 0

            for t in range(T):
                doc_chg = (t > 0) and (d_row[t] != d_row[t - 1])
                frm_chg = (t > 0) and (f_row[t] != f_row[t - 1])
                age_frc = (t > 0) and (cur_ln >= m_max)
                eff_f = (t == 0) or doc_chg or frm_chg or age_frc or bool(fo_list[t])
                b_orig = (pb_list[t] >= 0.5) or eff_f or bool(ro_list[t])
                weff = torch.ones((), dtype=torch.float32, device=device) if b_orig else w_sig[b, t, h]

                if t > 0 and b_orig:
                    if emitted < my_cap:
                        s_idx = off_base + emitted
                        emitted += 1
                        m_safe = cur_m.clamp_min(1e-6)
                        kb = cur_U / m_safe
                        vb = cur_V / m_safe
                        K_slots_list[s_idx] = kb
                        V_slots_list[s_idx] = vb
                        M_slots_list[s_idx] = cur_m
                        slot_starts[s_idx] = cur_st
                        slot_lens[s_idx] = cur_ln
                        with torch.no_grad():
                            disp_v = torch.sqrt((cur_Q / m_safe - (kb * kb).sum()).clamp_min(0.0))
                        slot_disp[s_idx] = disp_v
                        slot_doc_list[s_idx] = d_row[cur_st]
                        slot_frm_list[s_idx] = f_row[cur_st]
                        for tt in range(cur_st, t):
                            tok_closed_mask[bh][tt] = True
                        cur_U = torch.zeros((dh,), dtype=torch.float32, device=device)
                        cur_V = torch.zeros((dh,), dtype=torch.float32, device=device)
                        cur_m = torch.zeros((), dtype=torch.float32, device=device)
                        cur_Q = torch.zeros((), dtype=torch.float32, device=device)
                        cur_st = t
                        cur_ln = 0
                    elif doc_chg or frm_chg:
                        cur_U = torch.zeros((dh,), dtype=torch.float32, device=device)
                        cur_V = torch.zeros((dh,), dtype=torch.float32, device=device)
                        cur_m = torch.zeros((), dtype=torch.float32, device=device)
                        cur_Q = torch.zeros((), dtype=torch.float32, device=device)
                        cur_st = t
                        cur_ln = 0

                if cur_ln == 0:
                    cur_st = t
                kt = k_f[b, t, h]
                vt = v_f[b, t, h]
                cur_U = cur_U + weff * kt
                cur_V = cur_V + weff * vt
                cur_m = cur_m + weff
                with torch.no_grad():
                    cur_Q = cur_Q + weff.detach() * (kt.detach() * kt.detach()).sum()
                cur_ln += 1

                open_U_tok[bh][t] = cur_U
                open_V_tok[bh][t] = cur_V
                open_m_tok[bh][t] = cur_m
                open_Q_tok[bh][t] = cur_Q
                open_st_tok[bh][t] = cur_st
                open_ln_tok[bh][t] = cur_ln

    if total_used > 0:
        K_slot_all = torch.stack(K_slots_list, dim=0)  # [total_used, dh]
        V_slot_all = torch.stack(V_slots_list, dim=0)
        M_slot_all = torch.stack(M_slots_list, dim=0)
        if return_intermediates:
            K_slot_all.retain_grad()
            V_slot_all.retain_grad()
    else:
        K_slot_all = torch.empty((0, dh), dtype=torch.float32, device=device)
        V_slot_all = torch.empty((0, dh), dtype=torch.float32, device=device)
        M_slot_all = torch.empty((0,), dtype=torch.float32, device=device)

    # 3. 读侧注意 + Top-K 选槽
    qidx_cpu = (
        query_indices.detach().cpu().tolist()
        if query_indices is not None
        else [list(range(T)) for _ in range(B)]
    )

    out_rows = []
    top_starts = torch.zeros((B, T_q, H, top_k), dtype=torch.int32, device=device)
    top_lens = torch.zeros((B, T_q, H, top_k), dtype=torch.int32, device=device)
    top_disp_t = torch.zeros((B, T_q, H, top_k), dtype=torch.float32, device=device)
    top_alpha_rows = []
    open_ok_by_bh_q = [[None] * T for _ in range(B * H)] if return_intermediates else None
    open_ov_by_bh_q = [[None] * T for _ in range(B * H)] if return_intermediates else None

    inv_sqrt_d = 1.0 / math.sqrt(dh)

    for b in range(B):
        d_row = doc_cpu[b].tolist()
        f_row = frm_cpu[b].tolist()
        b_out_q = []
        b_top_a_q = []
        for iq in range(T_q):
            qp = int(qidx_cpu[b][iq])
            valid_q = (0 <= qp < T)
            q_out_h = []
            q_top_a_h = []
            for h in range(H):
                if not valid_q:
                    q_out_h.append(torch.zeros((dh,), dtype=torch.float32, device=device))
                    q_top_a_h.append(torch.zeros((top_k,), dtype=torch.float32, device=device))
                    continue
                bh = b * H + h
                qd = d_row[qp]
                qf = f_row[qp]
                s0, s1 = head_offs[bh], head_offs[bh + 1]

                vis_idx = []
                for gs in range(s0, s1):
                    st = int(slot_starts[gs].item())
                    ln = int(slot_lens[gs].item())
                    if slot_doc_list[gs] == qd and ((st + ln - 1 < qp) or (qf >= 0 and slot_frm_list[gs] == qf)):
                        vis_idx.append(gs)

                include_open = not ((qf >= 0) and tok_closed_mask[bh][qp])
                n_vis = len(vis_idx) + (1 if include_open else 0)
                scale_ss = (1.0 + gam_f[h] * math.log(max(1, n_vis))) * inv_sqrt_d

                cand_k = []
                cand_v = []
                cand_m = []
                cand_meta = []  # (start, len, disp)
                for gs in vis_idx:
                    cand_k.append(K_slot_all[gs])
                    cand_v.append(V_slot_all[gs])
                    cand_m.append(M_slot_all[gs])
                    cand_meta.append((int(slot_starts[gs].item()), int(slot_lens[gs].item()), slot_disp[gs]))

                if include_open:
                    om = open_m_tok[bh][qp]
                    om_safe = om.clamp_min(1e-6)
                    ok = open_U_tok[bh][qp] / om_safe
                    ov = open_V_tok[bh][qp] / om_safe
                    if return_intermediates:
                        ok.retain_grad()
                        ov.retain_grad()
                        open_ok_by_bh_q[bh][qp] = (open_ok_by_bh_q[bh][qp] or [])
                        open_ok_by_bh_q[bh][qp].append(ok)
                        open_ov_by_bh_q[bh][qp] = (open_ov_by_bh_q[bh][qp] or [])
                        open_ov_by_bh_q[bh][qp].append(ov)
                    with torch.no_grad():
                        odisp = torch.sqrt((open_Q_tok[bh][qp] / om_safe - (ok.detach() * ok.detach()).sum()).clamp_min(0.0))
                    cand_k.append(ok)
                    cand_v.append(ov)
                    cand_m.append(om)
                    cand_meta.append((open_st_tok[bh][qp], open_ln_tok[bh][qp], odisp))

                qv = q_f[b, iq, h]
                if len(cand_k) > 0:
                    K_mat = torch.stack(cand_k, dim=0)
                    V_mat = torch.stack(cand_v, dim=0)
                    M_vec = torch.stack(cand_m, dim=0)
                    logits_vis = scale_ss * torch.matmul(K_mat, qv) + torch.log(M_vec.clamp_min(1e-12))
                    all_logits = torch.cat([logits_vis, sink_f[h].view(1)], dim=0)
                    probs = torch.softmax(all_logits, dim=0)
                    alpha_vis = probs[:-1]
                    o_h = torch.matmul(alpha_vis, V_mat)
                else:
                    alpha_vis = torch.empty((0,), dtype=torch.float32, device=device)
                    o_h = torch.zeros((dh,), dtype=torch.float32, device=device)
                q_out_h.append(o_h)

                # Top-K 选槽（保持对 alpha_vis 的梯度连接）
                scored = []
                for idx_c, (cst, cln, cdp) in enumerate(cand_meta):
                    if cln >= 2:
                        sc_val = float((alpha_vis[idx_c] * (eb0[h] + eb1[h] * cdp)).detach().item())
                        scored.append((sc_val, -cst, idx_c, cst, cln, cdp))
                scored.sort(reverse=True)
                sel = scored[:top_k]
                a_list = []
                for r in range(top_k):
                    if r < len(sel):
                        _, _, idx_c, cst, cln, cdp = sel[r]
                        top_starts[b, iq, h, r] = cst
                        top_lens[b, iq, h, r] = cln
                        top_disp_t[b, iq, h, r] = cdp
                        a_list.append(alpha_vis[idx_c])
                    else:
                        a_list.append(torch.zeros((), dtype=torch.float32, device=device))
                q_top_a_h.append(torch.stack(a_list, dim=0))
            b_out_q.append(torch.stack(q_out_h, dim=0))
            b_top_a_q.append(torch.stack(q_top_a_h, dim=0))
        out_rows.append(torch.stack(b_out_q, dim=0))
        top_alpha_rows.append(torch.stack(b_top_a_q, dim=0))

    out_f = torch.stack(out_rows, dim=0)
    top_alpha_t = torch.stack(top_alpha_rows, dim=0)
    aux = {
        "slot_starts": slot_starts,
        "slot_lens": slot_lens,
        "slot_disp": slot_disp,
        "slot_head_offs": torch.tensor(head_offs, dtype=torch.int32, device=device),
        "top_slot_starts": top_starts,
        "top_slot_lens": top_lens,
        "top_slot_alpha": top_alpha_t,
        "top_slot_disp": top_disp_t,
        "hard_rate_layer": hard_rate_layer,
        "hard_rate_per_head": hard_rate_head,
        "overflow_count": overflow_tensor,
    }
    if return_intermediates:
        intermediates = {
            "K_slot_all": K_slot_all,
            "V_slot_all": V_slot_all,
            "M_slot_all": M_slot_all,
            "open_U_tok": open_U_tok,
            "open_V_tok": open_V_tok,
            "open_m_tok": open_m_tok,
            "open_st_tok": open_st_tok,
            "open_ok_by_bh_q": open_ok_by_bh_q,
            "open_ov_by_bh_q": open_ov_by_bh_q,
            "head_offs_list": head_offs,
            "cap_bh": cap_bh,
            "pb_cpu": pb_cpu,
            "fo_cpu": fo_cpu,
            "ro_cpu": ro_cpu,
            "doc_cpu": doc_cpu,
            "frm_cpu": frm_cpu,
        }
        return out_f.to(dtype=out_dtype), aux, intermediates
    return out_f.to(dtype=out_dtype), aux


def slot_compress_and_attn_eager(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    u_b: torch.Tensor,
    w_raw: torch.Tensor,
    forced_open: torch.Tensor,
    rand_open: torch.Tensor,
    doc_id: torch.Tensor,
    frame_id: torch.Tensor,
    sink_sigma: torch.Tensor,
    ssmax_gamma: torch.Tensor,
    query_indices: torch.Tensor | None = None,
    m_max: int = 64,
    s_cap_ratio: float = 1.25,
    expand_beta0: torch.Tensor | None = None,
    expand_beta1: torch.Tensor | None = None,
    top_k: int = 4,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """纯 PyTorch Eager 参考实现：严格质量守恒 + 开放尾槽双路径 dw + 仅非强开 b=1 有限差分合并 STE。"""
    B, T, H, dh = q.shape[0], k.shape[1], q.shape[2], q.shape[3]
    if T == 0 or q.shape[1] == 0 or B == 0 or H == 0:
        return _slot_eager_forward_core(
            q, k, v, u_b, w_raw, forced_open, rand_open, doc_id, frame_id,
            sink_sigma, ssmax_gamma, query_indices, m_max, s_cap_ratio,
            expand_beta0, expand_beta1, top_k,
        )

    out, s_st, s_ln, s_dp, s_ho, t_st, t_ln, t_al, t_dp, hrl, hrh, ovc = _SlotEagerWithExactSTE.apply(
        q, k, v, u_b, w_raw, forced_open, rand_open, doc_id, frame_id,
        sink_sigma, ssmax_gamma, query_indices, int(m_max), float(s_cap_ratio),
        expand_beta0, expand_beta1, int(top_k),
    )
    aux = {
        "slot_starts": s_st,
        "slot_lens": s_ln,
        "slot_disp": s_dp,
        "slot_head_offs": s_ho,
        "top_slot_starts": t_st,
        "top_slot_lens": t_ln,
        "top_slot_alpha": t_al,
        "top_slot_disp": t_dp,
        "hard_rate_layer": hrl,
        "hard_rate_per_head": hrh,
        "overflow_count": ovc,
    }
    return out, aux


class _SlotEagerWithExactSTE(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        q, k, v, u_b, w_raw, forced_open, rand_open, doc_id, frame_id,
        sink_sigma, ssmax_gamma, query_indices, m_max, s_cap_ratio,
        expand_beta0, expand_beta1, top_k,
    ):
        with torch.enable_grad():
            q_d = q.detach().requires_grad_(True)
            k_d = k.detach().requires_grad_(True)
            v_d = v.detach().requires_grad_(True)
            w_d = w_raw.detach().requires_grad_(True)
            ss_d = sink_sigma.detach().requires_grad_(True)
            sg_d = ssmax_gamma.detach().requires_grad_(True)
            eb0_d = expand_beta0.detach() if expand_beta0 is not None else None
            eb1_d = expand_beta1.detach() if expand_beta1 is not None else None
            out, aux, inter = _slot_eager_forward_core(
                q_d, k_d, v_d, u_b.detach(), w_d, forced_open, rand_open, doc_id, frame_id,
                ss_d, sg_d, query_indices, m_max, s_cap_ratio, eb0_d, eb1_d, top_k,
                return_intermediates=True,
            )

        ctx._inner = (
            q_d, k_d, v_d, w_d, ss_d, sg_d, out, aux["top_slot_alpha"],
            aux["slot_starts"], aux["slot_lens"], inter,
            (q.requires_grad, k.requires_grad, v.requires_grad, u_b.requires_grad,
             w_raw.requires_grad, sink_sigma.requires_grad, ssmax_gamma.requires_grad),
            u_b.dtype, w_raw.dtype, sink_sigma.dtype, ssmax_gamma.dtype,
            m_max, k.shape,
        )
        for name, val in aux.items():
            if name != "top_slot_alpha":
                ctx.mark_non_differentiable(val)
        return (
            out.detach(),
            aux["slot_starts"],
            aux["slot_lens"],
            aux["slot_disp"],
            aux["slot_head_offs"],
            aux["top_slot_starts"],
            aux["top_slot_lens"],
            aux["top_slot_alpha"].detach(),
            aux["top_slot_disp"],
            aux["hard_rate_layer"],
            aux["hard_rate_per_head"],
            aux["overflow_count"],
        )

    @staticmethod
    def backward(ctx, grad_out, _g1, _g2, _g3, _g4, _g5, _g6, grad_top_alpha, _g8, _g9, _g10, _g11):
        (
            q_d, k_d, v_d, w_d, ss_d, sg_d, out, top_alpha,
            slot_starts, slot_lens, inter, reqs,
            dt_u, dt_w, dt_ss, dt_sg, m_max, k_shape,
        ) = ctx._inner
        B, T, H, dh = k_shape
        device = q_d.device

        with torch.enable_grad():
            loss_terms = []
            if grad_out is not None:
                loss_terms.append((out * grad_out.to(dtype=out.dtype)).sum())
            if grad_top_alpha is not None and grad_top_alpha.abs().max().item() > 0.0:
                loss_terms.append((top_alpha * grad_top_alpha.to(dtype=top_alpha.dtype)).sum())

            if not loss_terms:
                return (
                    torch.zeros_like(q_d) if reqs[0] else None,
                    torch.zeros_like(k_d) if reqs[1] else None,
                    torch.zeros_like(v_d) if reqs[2] else None,
                    torch.zeros((B, T, H), dtype=dt_u, device=device) if reqs[3] else None,
                    torch.zeros((B, T, H), dtype=dt_w, device=device) if reqs[4] else None,
                    None, None, None, None,
                    torch.zeros_like(ss_d, dtype=dt_ss) if reqs[5] else None,
                    torch.zeros_like(sg_d, dtype=dt_sg) if reqs[6] else None,
                    None, None, None, None, None, None,
                )

            tot_loss = sum(loss_terms)
            tot_loss.backward()

        # 精确注入 u_b 的仅非强开 b=1 有限差分合并 STE 梯度
        du_b = None
        if reqs[3]:
            du_f = torch.zeros((B, T, H), dtype=torch.float32, device=device)
            K_slot_all = inter["K_slot_all"]
            V_slot_all = inter["V_slot_all"]
            M_slot_all = inter["M_slot_all"]
            dK_slot = K_slot_all.grad if (K_slot_all.numel() > 0 and K_slot_all.grad is not None) else None
            dV_slot = V_slot_all.grad if (V_slot_all.numel() > 0 and V_slot_all.grad is not None) else None
            head_offs = inter["head_offs_list"]
            cap_bh = inter["cap_bh"]
            pb_cpu = inter["pb_cpu"]
            fo_cpu = inter["fo_cpu"]
            ro_cpu = inter["ro_cpu"]
            doc_cpu = inter["doc_cpu"]
            frm_cpu = inter["frm_cpu"]
            open_U_tok = inter["open_U_tok"]
            open_V_tok = inter["open_V_tok"]
            open_m_tok = inter["open_m_tok"]
            open_ok_by_bh_q = inter["open_ok_by_bh_q"]
            open_ov_by_bh_q = inter["open_ov_by_bh_q"]

            for b in range(B):
                d_row = doc_cpu[b].tolist()
                f_row = frm_cpu[b].tolist()
                for h in range(H):
                    bh = b * H + h
                    s_off, s_end = head_offs[bh], head_offs[bh + 1]
                    my_cap = cap_bh[bh]
                    pb_list = pb_cpu[b, :, h].tolist()
                    fo_list = fo_cpu[b, :, h].tolist()
                    ro_list = ro_cpu[b, :, h].tolist()

                    # 重放一次边界判定找出所有 (t*, is_seal, is_forced) 与对应槽区间
                    seal_starts = []
                    cur_ln = 0
                    emitted = 0
                    for t in range(T):
                        doc_chg = (t > 0) and (d_row[t] != d_row[t - 1])
                        frm_chg = (t > 0) and (f_row[t] != f_row[t - 1])
                        age_frc = (t > 0) and (cur_ln >= m_max)
                        eff_f = (t == 0) or doc_chg or frm_chg or age_frc or bool(fo_list[t])
                        b_orig = (pb_list[t] >= 0.5) or eff_f or bool(ro_list[t])
                        b_seal = (t == 0)
                        if t > 0 and b_orig and emitted < my_cap:
                            b_seal = True
                            emitted += 1
                        if b_seal and t > 0:
                            seal_starts.append((t, eff_f))
                        if (t > 0 and b_orig and (emitted <= my_cap or doc_chg or frm_chg)) or t == 0:
                            cur_ln = 1
                        else:
                            cur_ln += 1

                    # 逆向匹配闭槽与槽 s+1 的起止区间
                    s_idx = s_end - 1
                    # 构建槽 [start .. end] 区间表（从后向前）
                    for idx_b in range(len(seal_starts)):
                        t_star, is_forced = seal_starts[idx_b]
                        if is_forced:
                            continue
                        # 前一个闭槽 s 结束于 t_star - 1
                        s_prev = s_off + idx_b  # seal_starts[0] 对应封存 slot[0] (结束于 seal_starts[0][0] - 1)
                        if s_prev >= s_end:
                            continue
                        # 下一个槽 s+1：如果还有下一个 seal，它就是闭槽 s_prev + 1；否则是开放尾槽结束于 T - 1
                        if idx_b + 1 < len(seal_starts):
                            t_end_next = seal_starts[idx_b + 1][0] - 1
                            s_next = s_prev + 1
                            is_next_closed = (s_next < s_end)
                        else:
                            t_end_next = T - 1
                            for tt in range(t_star + 1, T):
                                if (d_row[tt] != d_row[tt - 1]) or (f_row[tt] != f_row[tt - 1]):
                                    t_end_next = tt - 1
                                    break
                            s_next = -1
                            is_next_closed = False

                        ms = M_slot_all[s_prev].detach()
                        ks = K_slot_all[s_prev].detach()
                        vs = V_slot_all[s_prev].detach()
                        dks = dK_slot[s_prev].detach() if dK_slot is not None else torch.zeros_like(ks)
                        dvs = dV_slot[s_prev].detach() if dV_slot is not None else torch.zeros_like(vs)

                        if is_next_closed:
                            mn = M_slot_all[s_next].detach()
                            kn = K_slot_all[s_next].detach()
                            vn = V_slot_all[s_next].detach()
                            dkn = (dK_slot[s_next].detach() if dK_slot is not None else torch.zeros_like(ks)).clone()
                            dvn = (dV_slot[s_next].detach() if dV_slot is not None else torch.zeros_like(vs)).clone()
                        else:
                            mn = open_m_tok[bh][t_end_next].detach()
                            mn_safe = mn.clamp_min(1e-6)
                            kn = open_U_tok[bh][t_end_next].detach() / mn_safe
                            vn = open_V_tok[bh][t_end_next].detach() / mn_safe
                            dkn = torch.zeros_like(ks)
                            dvn = torch.zeros_like(vs)

                        for qq in range(t_star, t_end_next + 1):
                            ok_list = open_ok_by_bh_q[bh][qq]
                            if ok_list:
                                for ok_t in ok_list:
                                    if ok_t.grad is not None:
                                        dkn = dkn + ok_t.grad.detach()
                            ov_list = open_ov_by_bh_q[bh][qq]
                            if ov_list:
                                for ov_t in ov_list:
                                    if ov_t.grad is not None:
                                        dvn = dvn + ov_t.grad.detach()

                        inv_sum = 1.0 / (ms + mn).clamp_min(1e-12)
                        ste_dot = (((mn * dks - ms * dkn) * inv_sum) * (ks - kn)).sum() + (
                            ((mn * dvs - ms * dvn) * inv_sum) * (vs - vn)
                        ).sum()
                        pb_val = pb_list[t_star]
                        du_f[b, t_star, h] = pb_val * (1.0 - pb_val) * ste_dot
            du_b = du_f.to(dtype=dt_u)

        return (
            q_d.grad if reqs[0] else None,
            k_d.grad if reqs[1] else None,
            v_d.grad if reqs[2] else None,
            du_b,
            w_d.grad.to(dtype=dt_w) if (reqs[4] and w_d.grad is not None) else (torch.zeros((B, T, H), dtype=dt_w, device=device) if reqs[4] else None),
            None, None, None, None,
            ss_d.grad.to(dtype=dt_ss) if (reqs[5] and ss_d.grad is not None) else (torch.zeros_like(ss_d, dtype=dt_ss) if reqs[5] else None),
            sg_d.grad.to(dtype=dt_sg) if (reqs[6] and sg_d.grad is not None) else (torch.zeros_like(sg_d, dtype=dt_sg) if reqs[6] else None),
            None, None, None, None, None, None,
        )


# ---------------------------------------------------------------------------
# NVRTC 桥接：slot_compress_and_attn
# ---------------------------------------------------------------------------

class _SlotCompressAndAttnNVRTC(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        u_b: torch.Tensor,
        w_raw: torch.Tensor,
        forced_open: torch.Tensor,
        rand_open: torch.Tensor,
        doc_id: torch.Tensor,
        frame_id: torch.Tensor,
        sink_sigma: torch.Tensor,
        ssmax_gamma: torch.Tensor,
        query_indices: torch.Tensor | None,
        m_max: int,
        s_cap_ratio: float,
        expand_beta0: torch.Tensor | None,
        expand_beta1: torch.Tensor | None,
        top_k: int,
    ):
        B, T_q, H, dh = q.shape
        T = k.shape[1]
        device = q.device
        io_dtype = q.dtype
        dtype_code = _dtype_to_code(io_dtype)
        BH = B * H
        S_cap = max(max(1, BH), math.ceil(s_cap_ratio * 0.25 * max(1, B) * max(1, H) * max(1, T)))
        n_ckpt = max(1, (T + 63) // 64)
        n_q_blks = max(1, (T_q + 3) // 4)

        q_c = q if q.is_contiguous() else q.contiguous()
        k_c = k if (k.dtype == io_dtype and k.is_contiguous()) else k.to(dtype=io_dtype).contiguous()
        v_c = v if (v.dtype == io_dtype and v.is_contiguous()) else v.to(dtype=io_dtype).contiguous()
        ub_f = u_b if (u_b.dtype == torch.float32 and u_b.is_contiguous()) else u_b.to(dtype=torch.float32).contiguous()
        wr_f = w_raw if (w_raw.dtype == torch.float32 and w_raw.is_contiguous()) else w_raw.to(dtype=torch.float32).contiguous()
        fo_u8 = forced_open.contiguous() if forced_open.dtype in (torch.bool, torch.uint8) else forced_open.to(torch.uint8).contiguous()
        ro_u8 = rand_open.contiguous() if rand_open.dtype in (torch.bool, torch.uint8) else rand_open.to(torch.uint8).contiguous()
        doc_i = doc_id if (doc_id.dtype == torch.int32 and doc_id.is_contiguous()) else doc_id.to(dtype=torch.int32).contiguous()
        frm_i = frame_id if (frame_id.dtype == torch.int32 and frame_id.is_contiguous()) else frame_id.to(dtype=torch.int32).contiguous()
        ss_f = sink_sigma if (sink_sigma.dtype == torch.float32 and sink_sigma.is_contiguous()) else sink_sigma.to(dtype=torch.float32).contiguous()
        sg_f = ssmax_gamma if (ssmax_gamma.dtype == torch.float32 and ssmax_gamma.is_contiguous()) else ssmax_gamma.to(dtype=torch.float32).contiguous()

        has_qidx = 1 if query_indices is not None else 0
        if query_indices is not None:
            qidx_i = query_indices if (query_indices.dtype == torch.int32 and query_indices.is_contiguous()) else query_indices.to(dtype=torch.int32).contiguous()
            qidx_ptr = int(qidx_i.data_ptr())
        else:
            qidx_i = torch.empty(0, dtype=torch.int32, device=device)
            qidx_ptr = 0

        has_eb0 = 1 if expand_beta0 is not None else 0
        eb0_f = (expand_beta0 if (expand_beta0.dtype == torch.float32 and expand_beta0.is_contiguous()) else expand_beta0.to(dtype=torch.float32).contiguous()) if has_eb0 else torch.empty(0, dtype=torch.float32, device=device)
        eb0_ptr = int(eb0_f.data_ptr()) if has_eb0 else 0

        has_eb1 = 1 if expand_beta1 is not None else 0
        eb1_f = (expand_beta1 if (expand_beta1.dtype == torch.float32 and expand_beta1.is_contiguous()) else expand_beta1.to(dtype=torch.float32).contiguous()) if has_eb1 else torch.empty(0, dtype=torch.float32, device=device)
        eb1_ptr = int(eb1_f.data_ptr()) if has_eb1 else 0

        out = torch.empty((B, T_q, H, dh), dtype=io_dtype, device=device)
        slot_starts = torch.empty((S_cap,), dtype=torch.int32, device=device)
        slot_lens = torch.empty((S_cap,), dtype=torch.int32, device=device)
        slot_disp = torch.empty((S_cap,), dtype=torch.float32, device=device)
        head_offs = torch.empty((BH + 1,), dtype=torch.int32, device=device)
        top_slot_starts = torch.empty((B, T_q, H, top_k), dtype=torch.int32, device=device)
        top_slot_lens = torch.empty((B, T_q, H, top_k), dtype=torch.int32, device=device)
        top_slot_alpha = torch.empty((B, T_q, H, top_k), dtype=torch.float32, device=device)
        top_slot_disp = torch.empty((B, T_q, H, top_k), dtype=torch.float32, device=device)
        hard_rate_layer = torch.empty((), dtype=torch.float32, device=device)
        hard_rate_per_head = torch.empty((H,), dtype=torch.float32, device=device)
        overflow_count = torch.empty((), dtype=torch.int32, device=device)

        K_slot = torch.empty((S_cap, dh), dtype=torch.float32, device=device)
        V_slot = torch.empty((S_cap, dh), dtype=torch.float32, device=device)
        M_slot = torch.empty((S_cap,), dtype=torch.float32, device=device)
        slot_docs = torch.empty((S_cap,), dtype=torch.int32, device=device)
        slot_frames = torch.empty((S_cap,), dtype=torch.int32, device=device)
        cap_bh = torch.empty((BH,), dtype=torch.int32, device=device)
        Tail_ckpt = torch.empty((BH, n_ckpt, 2 * dh + 4), dtype=torch.float32, device=device)
        b_flags = torch.empty((BH, T), dtype=torch.uint8, device=device)
        w_eff_buf = torch.empty((BH, T), dtype=torch.float32, device=device)
        w_sig_buf = torch.empty((BH, T), dtype=torch.float32, device=device)
        p_b_buf = torch.empty((BH, T), dtype=torch.float32, device=device)
        lse_out = torch.empty((B, T_q, H), dtype=torch.float32, device=device)
        scale_ss_out = torch.empty((B, T_q, H), dtype=torch.float32, device=device)
        n_vis_out = torch.empty((B, T_q, H), dtype=torch.int32, device=device)
        open_start_out = torch.empty((B, T_q, H), dtype=torch.int32, device=device)
        open_len_out = torch.empty((B, T_q, H), dtype=torch.int32, device=device)
        open_m_out = torch.empty((B, T_q, H), dtype=torch.float32, device=device)

        if B > 0 and T > 0 and T_q > 0 and H > 0:
            maj, min_ = _device_cap(device)
            kern = _get_slot_kernels(dh, maj, min_, top_k=top_k)
            funcs = kern["funcs"]
            stream_ptr = int(torch.cuda.current_stream(device).cuda_stream)
            sc = _get_scratch()
            u64, i32, pa = sc.u64, sc.i32, sc.ptrs_arr

            raw_n_closed = torch.empty((BH,), dtype=torch.int32, device=device)
            head_hard_cnt = torch.empty((BH,), dtype=torch.float32, device=device)
            head_nonf_cnt = torch.empty((BH,), dtype=torch.float32, device=device)
            sorted_bh_list = torch.empty((BH,), dtype=torch.int32, device=device)
            worklist_cursor = torch.empty((1,), dtype=torch.int32, device=device)

            # 1a. slot_count_heads_kernel
            u64[0].value = ub_f.data_ptr()
            u64[1].value = fo_u8.data_ptr()
            u64[2].value = ro_u8.data_ptr()
            u64[3].value = doc_i.data_ptr()
            u64[4].value = frm_i.data_ptr()
            u64[5].value = raw_n_closed.data_ptr()
            u64[6].value = head_hard_cnt.data_ptr()
            u64[7].value = head_nonf_cnt.data_ptr()
            i32[0].value = B
            i32[1].value = T
            i32[2].value = H
            i32[3].value = int(m_max)
            for i in range(8):
                pa[i] = sc.u64_addr[i]
            for j in range(4):
                pa[8 + j] = sc.i32_addr[j]
            _launch_raw(funcs["slot_count_heads_kernel"], BH, 1, 1, 32, 1, 1, stream_ptr, pa)

            # 1b. slot_plan_arena_kernel
            u64[0].value = raw_n_closed.data_ptr()
            u64[1].value = head_hard_cnt.data_ptr()
            u64[2].value = head_nonf_cnt.data_ptr()
            u64[3].value = head_offs.data_ptr()
            u64[4].value = cap_bh.data_ptr()
            u64[5].value = overflow_count.data_ptr()
            u64[6].value = hard_rate_layer.data_ptr()
            u64[7].value = hard_rate_per_head.data_ptr()
            u64[8].value = slot_starts.data_ptr()
            u64[9].value = slot_lens.data_ptr()
            u64[10].value = slot_disp.data_ptr()
            u64[11].value = sorted_bh_list.data_ptr()
            u64[12].value = worklist_cursor.data_ptr()
            i32[0].value = B
            i32[1].value = H
            i32[2].value = S_cap
            for i in range(13):
                pa[i] = sc.u64_addr[i]
            for j in range(3):
                pa[13 + j] = sc.i32_addr[j]
            _launch_raw(funcs["slot_plan_arena_kernel"], 1, 1, 1, 128, 1, 1, stream_ptr, pa)

            # 1c. slot_scan_compact_fwd_kernel
            u64[0].value = k_c.data_ptr()
            u64[1].value = v_c.data_ptr()
            u64[2].value = ub_f.data_ptr()
            u64[3].value = wr_f.data_ptr()
            u64[4].value = fo_u8.data_ptr()
            u64[5].value = ro_u8.data_ptr()
            u64[6].value = doc_i.data_ptr()
            u64[7].value = frm_i.data_ptr()
            u64[8].value = head_offs.data_ptr()
            u64[9].value = cap_bh.data_ptr()
            u64[10].value = K_slot.data_ptr()
            u64[11].value = V_slot.data_ptr()
            u64[12].value = M_slot.data_ptr()
            u64[13].value = slot_starts.data_ptr()
            u64[14].value = slot_lens.data_ptr()
            u64[15].value = slot_disp.data_ptr()
            u64[16].value = slot_docs.data_ptr()
            u64[17].value = slot_frames.data_ptr()
            u64[18].value = Tail_ckpt.data_ptr()
            u64[19].value = b_flags.data_ptr()
            u64[20].value = w_eff_buf.data_ptr()
            u64[21].value = w_sig_buf.data_ptr()
            u64[22].value = p_b_buf.data_ptr()
            i32[0].value = B
            i32[1].value = T
            i32[2].value = H
            i32[3].value = int(m_max)
            i32[4].value = n_ckpt
            i32[5].value = dtype_code
            for i in range(23):
                pa[i] = sc.u64_addr[i]
            for j in range(6):
                pa[23 + j] = sc.i32_addr[j]
            _launch_raw(funcs["slot_scan_compact_fwd_kernel"], BH, 1, 1, 128, 1, 1, stream_ptr, pa)

            # 2. slot_attn_fwd_kernel（持久化 LPT 网格）
            total_tasks = BH * n_q_blks
            grid_p = max(1, min(total_tasks, kern["sm_count"] * 4))
            u64[0].value = q_c.data_ptr()
            u64[1].value = k_c.data_ptr()
            u64[2].value = v_c.data_ptr()
            u64[3].value = qidx_ptr
            u64[4].value = doc_i.data_ptr()
            u64[5].value = frm_i.data_ptr()
            u64[6].value = ss_f.data_ptr()
            u64[7].value = sg_f.data_ptr()
            u64[8].value = eb0_ptr
            u64[9].value = eb1_ptr
            u64[10].value = head_offs.data_ptr()
            u64[11].value = K_slot.data_ptr()
            u64[12].value = V_slot.data_ptr()
            u64[13].value = M_slot.data_ptr()
            u64[14].value = slot_starts.data_ptr()
            u64[15].value = slot_lens.data_ptr()
            u64[16].value = slot_disp.data_ptr()
            u64[17].value = slot_docs.data_ptr()
            u64[18].value = slot_frames.data_ptr()
            u64[19].value = Tail_ckpt.data_ptr()
            u64[20].value = b_flags.data_ptr()
            u64[21].value = w_eff_buf.data_ptr()
            u64[22].value = sorted_bh_list.data_ptr()
            u64[23].value = worklist_cursor.data_ptr()
            u64[24].value = out.data_ptr()
            u64[25].value = lse_out.data_ptr()
            u64[26].value = scale_ss_out.data_ptr()
            u64[27].value = n_vis_out.data_ptr()
            u64[28].value = open_start_out.data_ptr()
            u64[29].value = open_len_out.data_ptr()
            u64[30].value = open_m_out.data_ptr()
            u64[31].value = top_slot_starts.data_ptr()
            u64[32].value = top_slot_lens.data_ptr()
            u64[33].value = top_slot_alpha.data_ptr()
            u64[34].value = top_slot_disp.data_ptr()
            i32[0].value = B
            i32[1].value = T
            i32[2].value = T_q
            i32[3].value = H
            i32[4].value = n_ckpt
            i32[5].value = n_q_blks
            i32[6].value = has_qidx
            i32[7].value = has_eb0
            i32[8].value = has_eb1
            i32[9].value = dtype_code
            for i in range(35):
                pa[i] = sc.u64_addr[i]
            for j in range(10):
                pa[35 + j] = sc.i32_addr[j]
            _launch_raw(funcs["slot_attn_fwd_kernel"], grid_p, 1, 1, 128, 1, 1, stream_ptr, pa)
        else:
            out.zero_()
            slot_starts.fill_(-1)
            slot_lens.zero_()
            slot_disp.zero_()
            head_offs.zero_()
            top_slot_starts.zero_()
            top_slot_lens.zero_()
            top_slot_alpha.zero_()
            top_slot_disp.zero_()
            hard_rate_layer.zero_()
            hard_rate_per_head.zero_()
            overflow_count.zero_()

        ctx.mark_non_differentiable(
            slot_starts, slot_lens, slot_disp, head_offs,
            top_slot_starts, top_slot_lens, top_slot_disp,
            hard_rate_layer, hard_rate_per_head, overflow_count,
        )
        ctx.save_for_backward(
            q_c, k_c, v_c, out, ss_f, doc_i, frm_i, qidx_i,
            head_offs, K_slot, V_slot, M_slot, slot_starts, slot_lens, slot_docs, slot_frames,
            Tail_ckpt, b_flags, w_eff_buf, w_sig_buf, p_b_buf,
            lse_out, scale_ss_out, n_vis_out, open_start_out, top_slot_starts, top_slot_lens, top_slot_alpha,
        )
        ctx.meta = (
            B, T, T_q, H, dh, S_cap, n_ckpt, n_q_blks, has_qidx, dtype_code, io_dtype, top_k,
            k.dtype, v.dtype, u_b.dtype, w_raw.dtype, sink_sigma.dtype, ssmax_gamma.dtype,
        )
        return (
            out, slot_starts, slot_lens, slot_disp, head_offs,
            top_slot_starts, top_slot_lens, top_slot_alpha, top_slot_disp,
            hard_rate_layer, hard_rate_per_head, overflow_count,
        )

    @staticmethod
    def backward(ctx, grad_out, _g1, _g2, _g3, _g4, _g5, _g6, grad_top_alpha, _g8, _g9, _g10, _g11):
        (
            q_c, k_c, v_c, out, ss_f, doc_i, frm_i, qidx_i,
            head_offs, K_slot, V_slot, M_slot, slot_starts, slot_lens, slot_docs, slot_frames,
            Tail_ckpt, b_flags, w_eff_buf, w_sig_buf, p_b_buf,
            lse_in, scale_ss_in, n_vis_in, open_start_in, top_slot_starts, top_slot_lens, top_slot_alpha,
        ) = ctx.saved_tensors
        (
            B, T, T_q, H, dh, S_cap, n_ckpt, n_q_blks, has_qidx, dtype_code, io_dtype, top_k,
            dt_k, dt_v, dt_u, dt_w, dt_ss, dt_sg,
        ) = ctx.meta
        device = q_c.device

        if B == 0 or T == 0 or T_q == 0 or H == 0:
            return (
                torch.zeros_like(q_c) if ctx.needs_input_grad[0] else None,
                torch.zeros((B, T, H, dh), dtype=dt_k, device=device) if ctx.needs_input_grad[1] else None,
                torch.zeros((B, T, H, dh), dtype=dt_v, device=device) if ctx.needs_input_grad[2] else None,
                torch.zeros((B, T, H), dtype=dt_u, device=device) if ctx.needs_input_grad[3] else None,
                torch.zeros((B, T, H), dtype=dt_w, device=device) if ctx.needs_input_grad[4] else None,
                None, None, None, None,
                torch.zeros((H,), dtype=dt_ss, device=device) if ctx.needs_input_grad[9] else None,
                torch.zeros((H,), dtype=dt_sg, device=device) if ctx.needs_input_grad[10] else None,
                None, None, None, None, None, None,
            )

        do_c = (
            torch.zeros((B, T_q, H, dh), dtype=io_dtype, device=device)
            if grad_out is None
            else (grad_out if (grad_out.dtype == io_dtype and grad_out.is_contiguous()) else grad_out.to(dtype=io_dtype).contiguous())
        )
        has_dtop = 1 if (grad_top_alpha is not None and grad_top_alpha.numel() > 0) else 0
        if has_dtop:
            dtop_f = grad_top_alpha if (grad_top_alpha.dtype == torch.float32 and grad_top_alpha.is_contiguous()) else grad_top_alpha.to(dtype=torch.float32).contiguous()
            dtop_ptr = int(dtop_f.data_ptr())
        else:
            dtop_f = torch.empty(0, dtype=torch.float32, device=device)
            dtop_ptr = 0

        BH = B * H
        dq_out = torch.empty((B, T_q, H, dh), dtype=io_dtype, device=device)
        dk_out = torch.empty((B, T, H, dh), dtype=io_dtype, device=device)
        dv_out = torch.empty((B, T, H, dh), dtype=io_dtype, device=device)
        dw_raw_out = torch.empty((B, T, H), dtype=torch.float32, device=device)
        du_b_out = torch.empty((B, T, H), dtype=torch.float32, device=device)
        d_sink_out = torch.zeros((H,), dtype=torch.float32, device=device)
        d_gamma_out = torch.zeros((H,), dtype=torch.float32, device=device)

        D_q_buf = torch.empty((B, T_q, H), dtype=torch.float32, device=device)
        dK_slot = torch.empty((S_cap, dh), dtype=torch.float32, device=device)
        dV_slot = torch.empty((S_cap, dh), dtype=torch.float32, device=device)
        dM_slot = torch.empty((S_cap,), dtype=torch.float32, device=device)
        G_k_by_t = torch.zeros((BH, T, dh), dtype=torch.float32, device=device)
        G_v_by_t = torch.zeros((BH, T, dh), dtype=torch.float32, device=device)
        G_c_by_t = torch.zeros((BH, T), dtype=torch.float32, device=device)
        d_k_open_by_t = torch.zeros((BH, T, dh), dtype=torch.float32, device=device)
        d_v_open_by_t = torch.zeros((BH, T, dh), dtype=torch.float32, device=device)

        maj, min_ = _device_cap(device)
        kern = _get_slot_kernels(dh, maj, min_, top_k=top_k)
        funcs = kern["funcs"]
        stream_ptr = int(torch.cuda.current_stream(device).cuda_stream)
        qidx_ptr = int(qidx_i.data_ptr()) if has_qidx else 0
        sc = _get_scratch()
        u64, i32, pa = sc.u64, sc.i32, sc.ptrs_arr

        # 3a. slot_attn_bwd_q_kernel
        u64[0].value = q_c.data_ptr()
        u64[1].value = k_c.data_ptr()
        u64[2].value = v_c.data_ptr()
        u64[3].value = out.data_ptr()
        u64[4].value = do_c.data_ptr()
        u64[5].value = qidx_ptr
        u64[6].value = doc_i.data_ptr()
        u64[7].value = frm_i.data_ptr()
        u64[8].value = ss_f.data_ptr()
        u64[9].value = lse_in.data_ptr()
        u64[10].value = scale_ss_in.data_ptr()
        u64[11].value = n_vis_in.data_ptr()
        u64[12].value = open_start_in.data_ptr()
        u64[13].value = top_slot_starts.data_ptr()
        u64[14].value = top_slot_lens.data_ptr()
        u64[15].value = top_slot_alpha.data_ptr()
        u64[16].value = dtop_ptr
        u64[17].value = head_offs.data_ptr()
        u64[18].value = K_slot.data_ptr()
        u64[19].value = V_slot.data_ptr()
        u64[20].value = M_slot.data_ptr()
        u64[21].value = slot_starts.data_ptr()
        u64[22].value = slot_lens.data_ptr()
        u64[23].value = slot_docs.data_ptr()
        u64[24].value = slot_frames.data_ptr()
        u64[25].value = Tail_ckpt.data_ptr()
        u64[26].value = b_flags.data_ptr()
        u64[27].value = w_eff_buf.data_ptr()
        u64[28].value = dq_out.data_ptr()
        u64[29].value = D_q_buf.data_ptr()
        u64[30].value = d_sink_out.data_ptr()
        u64[31].value = d_gamma_out.data_ptr()
        u64[32].value = G_k_by_t.data_ptr()
        u64[33].value = G_v_by_t.data_ptr()
        u64[34].value = G_c_by_t.data_ptr()
        u64[35].value = d_k_open_by_t.data_ptr()
        u64[36].value = d_v_open_by_t.data_ptr()
        i32[0].value = B
        i32[1].value = T
        i32[2].value = T_q
        i32[3].value = H
        i32[4].value = n_ckpt
        i32[5].value = has_qidx
        i32[6].value = has_dtop
        i32[7].value = dtype_code
        for i in range(37):
            pa[i] = sc.u64_addr[i]
        for j in range(8):
            pa[37 + j] = sc.i32_addr[j]
        _launch_raw(funcs["slot_attn_bwd_q_kernel"], BH, n_q_blks, 1, 128, 1, 1, stream_ptr, pa)

        # 3b. slot_attn_bwd_kv_kernel（静态网格上限 (S_cap + 3) // 4 保 CUDAGraph 兼容）
        max_slot_warps = max(1, min(T, S_cap))
        n_slot_blks = (max_slot_warps + 3) // 4
        u64[0].value = q_c.data_ptr()
        u64[1].value = do_c.data_ptr()
        u64[2].value = qidx_ptr
        u64[3].value = doc_i.data_ptr()
        u64[4].value = frm_i.data_ptr()
        u64[5].value = lse_in.data_ptr()
        u64[6].value = scale_ss_in.data_ptr()
        u64[7].value = D_q_buf.data_ptr()
        u64[8].value = top_slot_starts.data_ptr()
        u64[9].value = top_slot_lens.data_ptr()
        u64[10].value = dtop_ptr
        u64[11].value = head_offs.data_ptr()
        u64[12].value = K_slot.data_ptr()
        u64[13].value = V_slot.data_ptr()
        u64[14].value = M_slot.data_ptr()
        u64[15].value = slot_starts.data_ptr()
        u64[16].value = slot_lens.data_ptr()
        u64[17].value = slot_docs.data_ptr()
        u64[18].value = slot_frames.data_ptr()
        u64[19].value = dK_slot.data_ptr()
        u64[20].value = dV_slot.data_ptr()
        u64[21].value = dM_slot.data_ptr()
        i32[0].value = B
        i32[1].value = T
        i32[2].value = T_q
        i32[3].value = H
        i32[4].value = has_qidx
        i32[5].value = has_dtop
        i32[6].value = dtype_code
        for i in range(22):
            pa[i] = sc.u64_addr[i]
        for j in range(7):
            pa[22 + j] = sc.i32_addr[j]
        _launch_raw(funcs["slot_attn_bwd_kv_kernel"], BH, n_slot_blks, 1, 128, 1, 1, stream_ptr, pa)

        # 3c. slot_scan_bwd_kernel
        u64[0].value = k_c.data_ptr()
        u64[1].value = v_c.data_ptr()
        u64[2].value = head_offs.data_ptr()
        u64[3].value = K_slot.data_ptr()
        u64[4].value = V_slot.data_ptr()
        u64[5].value = M_slot.data_ptr()
        u64[6].value = slot_starts.data_ptr()
        u64[7].value = slot_lens.data_ptr()
        u64[8].value = dK_slot.data_ptr()
        u64[9].value = dV_slot.data_ptr()
        u64[10].value = dM_slot.data_ptr()
        u64[11].value = G_k_by_t.data_ptr()
        u64[12].value = G_v_by_t.data_ptr()
        u64[13].value = G_c_by_t.data_ptr()
        u64[14].value = d_k_open_by_t.data_ptr()
        u64[15].value = d_v_open_by_t.data_ptr()
        u64[16].value = b_flags.data_ptr()
        u64[17].value = w_eff_buf.data_ptr()
        u64[18].value = w_sig_buf.data_ptr()
        u64[19].value = p_b_buf.data_ptr()
        u64[20].value = dk_out.data_ptr()
        u64[21].value = dv_out.data_ptr()
        u64[22].value = dw_raw_out.data_ptr()
        u64[23].value = du_b_out.data_ptr()
        i32[0].value = B
        i32[1].value = T
        i32[2].value = H
        i32[3].value = dtype_code
        for i in range(24):
            pa[i] = sc.u64_addr[i]
        for j in range(4):
            pa[24 + j] = sc.i32_addr[j]
        _launch_raw(funcs["slot_scan_bwd_kernel"], BH, 1, 1, 128, 1, 1, stream_ptr, pa)

        return (
            dq_out if ctx.needs_input_grad[0] else None,
            (dk_out if dt_k == io_dtype else dk_out.to(dtype=dt_k)) if ctx.needs_input_grad[1] else None,
            (dv_out if dt_v == io_dtype else dv_out.to(dtype=dt_v)) if ctx.needs_input_grad[2] else None,
            (du_b_out if dt_u == torch.float32 else du_b_out.to(dtype=dt_u)) if ctx.needs_input_grad[3] else None,
            (dw_raw_out if dt_w == torch.float32 else dw_raw_out.to(dtype=dt_w)) if ctx.needs_input_grad[4] else None,
            None, None, None, None,
            (d_sink_out if dt_ss == torch.float32 else d_sink_out.to(dtype=dt_ss)) if ctx.needs_input_grad[9] else None,
            (d_gamma_out if dt_sg == torch.float32 else d_gamma_out.to(dtype=dt_sg)) if ctx.needs_input_grad[10] else None,
            None, None, None, None, None, None,
        )


def slot_compress_and_attn(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    u_b: torch.Tensor,
    w_raw: torch.Tensor,
    forced_open: torch.Tensor,
    rand_open: torch.Tensor,
    doc_id: torch.Tensor,
    frame_id: torch.Tensor,
    sink_sigma: torch.Tensor,
    ssmax_gamma: torch.Tensor,
    query_indices: torch.Tensor | None = None,
    m_max: int = 64,
    s_cap_ratio: float = 1.25,
    expand_beta0: torch.Tensor | None = None,
    expand_beta1: torch.Tensor | None = None,
    top_k: int = 4,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """每头弹性压槽全 MHA：CUDA 且 dh in (64, 128) 自动走 NVRTC，否则回退 eager。"""
    if q.ndim != 4 or k.ndim != 4 or v.ndim != 4:
        raise ValueError("q/k/v 必须为 4D 张量")
    B, T_q, H, dh = q.shape
    T = k.shape[1]
    if k.shape != (B, T, H, dh) or v.shape != (B, T, H, dh):
        raise ValueError(f"k/v 形状 {(k.shape, v.shape)} 与 q {q.shape} 不匹配")
    if u_b.shape != (B, T, H) or w_raw.shape != (B, T, H):
        raise ValueError(f"u_b/w_raw 形状必须为 {(B, T, H)}")
    if forced_open.shape != (B, T, H) or rand_open.shape != (B, T, H):
        raise ValueError(f"forced_open/rand_open 形状必须为 {(B, T, H)}")
    if doc_id.shape != (B, T) or frame_id.shape != (B, T):
        raise ValueError(f"doc_id/frame_id 形状必须为 {(B, T)}")
    if sink_sigma.shape != (H,) or ssmax_gamma.shape != (H,):
        raise ValueError(f"sink_sigma/ssmax_gamma 形状必须为 {(H,)}")
    if query_indices is not None and query_indices.shape != (B, T_q):
        raise ValueError(f"query_indices 形状必须为 {(B, T_q)}")

    if (
        q.is_cuda
        and dh in (64, 128)
        and top_k in (4, 8)
        and q.dtype in (torch.float32, torch.bfloat16, torch.float16)
    ):
        out, s_st, s_ln, s_dp, s_ho, t_st, t_ln, t_al, t_dp, hrl, hrh, ovc = _SlotCompressAndAttnNVRTC.apply(
            q, k, v, u_b, w_raw, forced_open, rand_open, doc_id, frame_id,
            sink_sigma, ssmax_gamma, query_indices, int(m_max), float(s_cap_ratio),
            expand_beta0, expand_beta1, int(top_k),
        )
        aux = {
            "slot_starts": s_st,
            "slot_lens": s_ln,
            "slot_disp": s_dp,
            "slot_head_offs": s_ho,
            "top_slot_starts": t_st,
            "top_slot_lens": t_ln,
            "top_slot_alpha": t_al,
            "top_slot_disp": t_dp,
            "hard_rate_layer": hrl,
            "hard_rate_per_head": hrh,
            "overflow_count": ovc,
        }
        return out, aux

    return slot_compress_and_attn_eager(
        q, k, v, u_b, w_raw, forced_open, rand_open, doc_id, frame_id,
        sink_sigma, ssmax_gamma,
        query_indices=query_indices,
        m_max=m_max,
        s_cap_ratio=s_cap_ratio,
        expand_beta0=expand_beta0,
        expand_beta1=expand_beta1,
        top_k=top_k,
    )


# ---------------------------------------------------------------------------
# Eager PyTorch 参考与 NVRTC 实现：raw_mqa_micro_attn
# ---------------------------------------------------------------------------

def raw_mqa_micro_attn_eager(
    q_raw: torch.Tensor,
    k_raw: torch.Tensor,
    v_raw: torch.Tensor,
    top_slot_starts: torch.Tensor,
    top_slot_lens: torch.Tensor,
    top_slot_alpha: torch.Tensor,
    query_pos: torch.Tensor,
    doc_id: torch.Tensor,
    frame_id: torch.Tensor,
    theta_raw: torch.Tensor,
    lambda_route: float = 0.1,
    max_raw_tokens: int = 64,
    group_size: int = 16,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """共享 MQA 原文微注意纯 PyTorch 参考实现（每查询严格因果隔离 + 空槽 + 中心化路由 STE）。"""
    del group_size  # 数学结果严格与 group_size 无关
    B, T_q, H, D = q_raw.shape
    T = k_raw.shape[1]
    K = top_slot_starts.shape[3]
    device = q_raw.device
    out_dtype = q_raw.dtype

    if B == 0 or T == 0 or T_q == 0 or H == 0:
        out_empty = torch.zeros((B, T_q, H, D), dtype=out_dtype, device=device)
        aux = {
            "raw_expand_ratio": torch.zeros((), dtype=torch.float32, device=device),
            "raw_token_counts": torch.zeros((B, T_q, H), dtype=torch.int32, device=device),
            "null_prob": torch.ones((B, T_q, H), dtype=torch.float32, device=device),
        }
        return out_empty, aux

    q_f = q_raw.float()
    k_f = k_raw.float()
    v_f = v_raw.float()
    theta_f = theta_raw.float()
    alpha_f = top_slot_alpha.float()
    scale = 1.0 / math.sqrt(D)

    starts_cpu = top_slot_starts.detach().cpu().tolist()
    lens_cpu = top_slot_lens.detach().cpu().tolist()
    qp_cpu = query_pos.detach().cpu().tolist()
    doc_cpu = doc_id.detach().cpu().tolist()
    frm_cpu = frame_id.detach().cpu().tolist()

    counts = torch.zeros((B, T_q, H), dtype=torch.int32, device=device)
    null_prob = torch.ones((B, T_q, H), dtype=torch.float32, device=device)
    out_b = []
    valid_q_cnt = 0
    expanded_q_cnt = 0

    for b in range(B):
        d_row = doc_cpu[b]
        f_row = frm_cpu[b]
        out_q = []
        for iq in range(T_q):
            qp = int(qp_cpu[b][iq])
            out_h = []
            for h in range(H):
                if qp < 0 or qp >= T:
                    out_h.append(torch.zeros((D,), dtype=torch.float32, device=device))
                    continue
                valid_q_cnt += 1
                qd = d_row[qp]
                qf = f_row[qp]
                seen = set()
                sel_idx = []
                sel_slot = []
                for r in range(K):
                    if len(sel_idx) >= max_raw_tokens:
                        break
                    s0 = int(starts_cpu[b][iq][h][r])
                    slen = int(lens_cpu[b][iq][h][r])
                    if s0 < 0 or slen <= 0:
                        continue
                    for off in range(slen):
                        if len(sel_idx) >= max_raw_tokens:
                            break
                        idx = s0 + off
                        if idx < 0 or idx >= T or idx in seen:
                            continue
                        if d_row[idx] != qd:
                            continue
                        if not ((idx < qp) or (qf >= 0 and f_row[idx] == qf)):
                            continue
                        seen.add(idx)
                        sel_idx.append(idx)
                        sel_slot.append(r)

                cnt = len(sel_idx)
                counts[b, iq, h] = cnt
                if cnt > 0:
                    expanded_q_cnt += 1
                    idx_t = torch.tensor(sel_idx, dtype=torch.int64, device=device)
                    slot_t = torch.tensor(sel_slot, dtype=torch.int64, device=device)
                    k_sel = k_f[b, idx_t, :]  # [cnt, D]
                    v_sel = v_f[b, idx_t, :]  # [cnt, D]
                    al_sel = alpha_f[b, iq, h, slot_t]
                    log_al = torch.log(al_sel.clamp_min(1e-6))
                    ste_bias = float(lambda_route) * (log_al - log_al.detach())
                    logits = torch.matmul(k_sel, q_f[b, iq, h]) * scale + ste_bias
                    all_logits = torch.cat([logits, theta_f[h].view(1)], dim=0)
                    probs = torch.softmax(all_logits, dim=0)
                    null_prob[b, iq, h] = probs[-1].detach()
                    out_h.append(torch.matmul(probs[:-1], v_sel))
                else:
                    out_h.append(torch.zeros((D,), dtype=torch.float32, device=device))
            out_q.append(torch.stack(out_h, dim=0))
        out_b.append(torch.stack(out_q, dim=0))

    out_f = torch.stack(out_b, dim=0)
    ratio = torch.tensor(float(expanded_q_cnt) / max(1.0, float(valid_q_cnt)), dtype=torch.float32, device=device)
    aux = {
        "raw_expand_ratio": ratio,
        "raw_token_counts": counts,
        "null_prob": null_prob,
    }
    return out_f.to(dtype=out_dtype), aux


class _RawMQAMicroAttnNVRTC(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        q_raw: torch.Tensor,
        k_raw: torch.Tensor,
        v_raw: torch.Tensor,
        top_slot_starts: torch.Tensor,
        top_slot_lens: torch.Tensor,
        top_slot_alpha: torch.Tensor,
        query_pos: torch.Tensor,
        doc_id: torch.Tensor,
        frame_id: torch.Tensor,
        theta_raw: torch.Tensor,
        lambda_route: float,
        max_raw_tokens: int,
        group_size: int,
    ):
        B, T_q, H, D = q_raw.shape
        T = k_raw.shape[1]
        K = top_slot_starts.shape[3]
        device = q_raw.device
        io_dtype = q_raw.dtype
        dtype_code = _dtype_to_code(io_dtype)

        q_c = q_raw if q_raw.is_contiguous() else q_raw.contiguous()
        k_c = k_raw if (k_raw.dtype == io_dtype and k_raw.is_contiguous()) else k_raw.to(dtype=io_dtype).contiguous()
        v_c = v_raw if (v_raw.dtype == io_dtype and v_raw.is_contiguous()) else v_raw.to(dtype=io_dtype).contiguous()
        ts_i = top_slot_starts if (top_slot_starts.dtype == torch.int32 and top_slot_starts.is_contiguous()) else top_slot_starts.to(dtype=torch.int32).contiguous()
        tl_i = top_slot_lens if (top_slot_lens.dtype == torch.int32 and top_slot_lens.is_contiguous()) else top_slot_lens.to(dtype=torch.int32).contiguous()
        ta_f = top_slot_alpha if (top_slot_alpha.dtype == torch.float32 and top_slot_alpha.is_contiguous()) else top_slot_alpha.to(dtype=torch.float32).contiguous()
        qp_i = query_pos if (query_pos.dtype == torch.int32 and query_pos.is_contiguous()) else query_pos.to(dtype=torch.int32).contiguous()
        doc_i = doc_id if (doc_id.dtype == torch.int32 and doc_id.is_contiguous()) else doc_id.to(dtype=torch.int32).contiguous()
        frm_i = frame_id if (frame_id.dtype == torch.int32 and frame_id.is_contiguous()) else frame_id.to(dtype=torch.int32).contiguous()
        th_f = theta_raw if (theta_raw.dtype == torch.float32 and theta_raw.is_contiguous()) else theta_raw.to(dtype=torch.float32).contiguous()

        out = torch.empty((B, T_q, H, D), dtype=io_dtype, device=device)
        lse_out = torch.empty((B, T_q, H), dtype=torch.float32, device=device)
        null_prob = torch.empty((B, T_q, H), dtype=torch.float32, device=device)
        raw_counts = torch.empty((B, T_q, H), dtype=torch.int32, device=device)

        G = max(1, min(16, int(group_size)))
        cap_tok = max(1, min(64, int(max_raw_tokens)))

        if B > 0 and T > 0 and T_q > 0 and H > 0:
            maj, min_ = _device_cap(device)
            kern = _get_raw_kernels(maj, min_)
            funcs = kern["funcs"]
            stream_ptr = int(torch.cuda.current_stream(device).cuda_stream)
            n_grp = (T_q + G - 1) // G

            sc = _get_scratch()
            u64, i32, pa = sc.u64, sc.i32, sc.ptrs_arr
            u64[0].value = q_c.data_ptr()
            u64[1].value = k_c.data_ptr()
            u64[2].value = v_c.data_ptr()
            u64[3].value = ts_i.data_ptr()
            u64[4].value = tl_i.data_ptr()
            u64[5].value = qp_i.data_ptr()
            u64[6].value = doc_i.data_ptr()
            u64[7].value = frm_i.data_ptr()
            u64[8].value = th_f.data_ptr()
            u64[9].value = out.data_ptr()
            u64[10].value = lse_out.data_ptr()
            u64[11].value = null_prob.data_ptr()
            u64[12].value = raw_counts.data_ptr()
            i32[0].value = B
            i32[1].value = T
            i32[2].value = T_q
            i32[3].value = H
            i32[4].value = K
            i32[5].value = cap_tok
            i32[6].value = G
            i32[7].value = dtype_code
            for i in range(13):
                pa[i] = sc.u64_addr[i]
            for j in range(8):
                pa[13 + j] = sc.i32_addr[j]
            _launch_raw(funcs["raw_mqa_fwd_kernel"], B * H * n_grp, 1, 1, 128, 1, 1, stream_ptr, pa)

            valid_mask = (qp_i >= 0) & (qp_i < T)
            valid_q_f = valid_mask.unsqueeze(-1).expand(B, T_q, H).float()
            exp_q_f = ((raw_counts > 0) & valid_mask.unsqueeze(-1)).float()
            raw_expand_ratio = exp_q_f.sum() / valid_q_f.sum().clamp_min(1.0)
        else:
            out.zero_()
            null_prob.fill_(1.0)
            raw_counts.zero_()
            raw_expand_ratio = torch.zeros((), dtype=torch.float32, device=device)

        ctx.mark_non_differentiable(raw_expand_ratio, raw_counts, null_prob)
        ctx.save_for_backward(q_c, k_c, v_c, ts_i, tl_i, ta_f, qp_i, doc_i, frm_i, th_f, out, lse_out)
        ctx.meta = (
            B, T, T_q, H, D, K, float(lambda_route), cap_tok, G, dtype_code, io_dtype,
            k_raw.dtype, v_raw.dtype, top_slot_alpha.dtype, theta_raw.dtype,
        )
        return out, raw_expand_ratio, raw_counts, null_prob

    @staticmethod
    def backward(ctx, grad_out, _g1, _g2, _g3):
        q_c, k_c, v_c, ts_i, tl_i, ta_f, qp_i, doc_i, frm_i, th_f, out, lse_in = ctx.saved_tensors
        (
            B, T, T_q, H, D, K, lam, cap_tok, G, dtype_code, io_dtype,
            dt_k, dt_v, dt_ta, dt_th,
        ) = ctx.meta
        device = q_c.device

        if B == 0 or T == 0 or T_q == 0 or H == 0:
            return (
                torch.zeros_like(q_c) if ctx.needs_input_grad[0] else None,
                torch.zeros((B, T, D), dtype=dt_k, device=device) if ctx.needs_input_grad[1] else None,
                torch.zeros((B, T, D), dtype=dt_v, device=device) if ctx.needs_input_grad[2] else None,
                None, None,
                torch.zeros((B, T_q, H, K), dtype=dt_ta, device=device) if ctx.needs_input_grad[5] else None,
                None, None, None,
                torch.zeros((H,), dtype=dt_th, device=device) if ctx.needs_input_grad[9] else None,
                None, None, None,
            )

        do_c = (
            torch.zeros((B, T_q, H, D), dtype=io_dtype, device=device)
            if grad_out is None
            else (grad_out if (grad_out.dtype == io_dtype and grad_out.is_contiguous()) else grad_out.to(dtype=io_dtype).contiguous())
        )
        dq_out = torch.empty((B, T_q, H, D), dtype=io_dtype, device=device)
        dk_acc = torch.zeros((B, T, D), dtype=torch.float32, device=device)
        dv_acc = torch.zeros((B, T, D), dtype=torch.float32, device=device)
        d_top_alpha = torch.empty((B, T_q, H, K), dtype=torch.float32, device=device)
        d_theta = torch.zeros((H,), dtype=torch.float32, device=device)

        maj, min_ = _device_cap(device)
        kern = _get_raw_kernels(maj, min_)
        funcs = kern["funcs"]
        stream_ptr = int(torch.cuda.current_stream(device).cuda_stream)
        n_grp = (T_q + G - 1) // G

        sc = _get_scratch()
        u64, i32, f32, pa = sc.u64, sc.i32, sc.f32, sc.ptrs_arr
        u64[0].value = q_c.data_ptr()
        u64[1].value = k_c.data_ptr()
        u64[2].value = v_c.data_ptr()
        u64[3].value = ts_i.data_ptr()
        u64[4].value = tl_i.data_ptr()
        u64[5].value = ta_f.data_ptr()
        u64[6].value = qp_i.data_ptr()
        u64[7].value = doc_i.data_ptr()
        u64[8].value = frm_i.data_ptr()
        u64[9].value = th_f.data_ptr()
        u64[10].value = out.data_ptr()
        u64[11].value = lse_in.data_ptr()
        u64[12].value = do_c.data_ptr()
        u64[13].value = dq_out.data_ptr()
        u64[14].value = dk_acc.data_ptr()
        u64[15].value = dv_acc.data_ptr()
        u64[16].value = d_top_alpha.data_ptr()
        u64[17].value = d_theta.data_ptr()
        i32[0].value = B
        i32[1].value = T
        i32[2].value = T_q
        i32[3].value = H
        i32[4].value = K
        f32[0].value = lam
        i32[5].value = cap_tok
        i32[6].value = G
        i32[7].value = dtype_code

        for i in range(18):
            pa[i] = sc.u64_addr[i]
        pa[18] = sc.i32_addr[0]
        pa[19] = sc.i32_addr[1]
        pa[20] = sc.i32_addr[2]
        pa[21] = sc.i32_addr[3]
        pa[22] = sc.i32_addr[4]
        pa[23] = sc.f32_addr[0]
        pa[24] = sc.i32_addr[5]
        pa[25] = sc.i32_addr[6]
        pa[26] = sc.i32_addr[7]
        _launch_raw(funcs["raw_mqa_bwd_kernel"], B * H * n_grp, 1, 1, 128, 1, 1, stream_ptr, pa)

        return (
            dq_out if ctx.needs_input_grad[0] else None,
            (dk_acc if dt_k == torch.float32 else dk_acc.to(dtype=dt_k)) if ctx.needs_input_grad[1] else None,
            (dv_acc if dt_v == torch.float32 else dv_acc.to(dtype=dt_v)) if ctx.needs_input_grad[2] else None,
            None, None,
            (d_top_alpha if dt_ta == torch.float32 else d_top_alpha.to(dtype=dt_ta)) if ctx.needs_input_grad[5] else None,
            None, None, None,
            (d_theta if dt_th == torch.float32 else d_theta.to(dtype=dt_th)) if ctx.needs_input_grad[9] else None,
            None, None, None,
        )


def raw_mqa_micro_attn(
    q_raw: torch.Tensor,
    k_raw: torch.Tensor,
    v_raw: torch.Tensor,
    top_slot_starts: torch.Tensor,
    top_slot_lens: torch.Tensor,
    top_slot_alpha: torch.Tensor,
    query_pos: torch.Tensor,
    doc_id: torch.Tensor,
    frame_id: torch.Tensor,
    theta_raw: torch.Tensor,
    lambda_route: float = 0.1,
    max_raw_tokens: int = 64,
    group_size: int = 16,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """共享 MQA 原文微注意统一入口：CUDA 且 D=64 走 NVRTC，否则回退 eager。"""
    if q_raw.ndim != 4 or k_raw.ndim != 3 or v_raw.ndim != 3:
        raise ValueError("q_raw 必须为 4D [B,T_q,H,64]，k_raw/v_raw 必须为 3D [B,T,64]")
    B, T_q, H, D = q_raw.shape
    T = k_raw.shape[1]
    if k_raw.shape != (B, T, D) or v_raw.shape != (B, T, D):
        raise ValueError(f"k_raw/v_raw 形状 {(k_raw.shape, v_raw.shape)} 与 {(B, T, D)} 不匹配")
    K = top_slot_starts.shape[3]
    if (
        top_slot_starts.shape != (B, T_q, H, K)
        or top_slot_lens.shape != (B, T_q, H, K)
        or top_slot_alpha.shape != (B, T_q, H, K)
    ):
        raise ValueError("top_slot_* 形状不匹配")
    if query_pos.shape != (B, T_q) or doc_id.shape != (B, T) or frame_id.shape != (B, T):
        raise ValueError("query_pos/doc_id/frame_id 形状不匹配")
    if theta_raw.shape != (H,):
        raise ValueError(f"theta_raw 形状必须为 {(H,)}")

    if (
        q_raw.is_cuda
        and D == 64
        and K <= 16
        and 1 <= max_raw_tokens <= 64
        and 1 <= group_size <= 16
        and q_raw.dtype in (torch.float32, torch.bfloat16, torch.float16)
    ):
        out, ratio, counts, null_p = _RawMQAMicroAttnNVRTC.apply(
            q_raw, k_raw, v_raw, top_slot_starts, top_slot_lens, top_slot_alpha,
            query_pos, doc_id, frame_id, theta_raw,
            float(lambda_route), int(max_raw_tokens), int(group_size),
        )
        return out, {
            "raw_expand_ratio": ratio,
            "raw_token_counts": counts,
            "null_prob": null_p,
        }

    return raw_mqa_micro_attn_eager(
        q_raw, k_raw, v_raw, top_slot_starts, top_slot_lens, top_slot_alpha,
        query_pos, doc_id, frame_id, theta_raw,
        lambda_route=lambda_route,
        max_raw_tokens=max_raw_tokens,
        group_size=group_size,
    )


__all__ = [
    "slot_mha_available",
    "get_slot_mha_kernel_info",
    "compile_slot_mha_offline",
    "slot_compress_and_attn_eager",
    "slot_compress_and_attn",
    "raw_mqa_micro_attn_eager",
    "raw_mqa_micro_attn",
]

