# -*- coding: utf-8 -*-
"""零第三方依赖 NVRTC CUDA C++ Loop-Omni v0.4.0 无滑窗三级 SlotMHA + L2 零参数章页两跳核模块。

契约 B-v4（Loop-Omni v0.4.0）：
1. 导出函数：
   - `slot_mha_v4_available() -> bool`
   - `get_slot_mha_v4_kernel_info(head_dim=None, arch=None) -> dict`
   - `compile_slot_mha_v4_offline(arch=None) -> dict`
   - `slot_compress_kv_v4`, `slot_compress_kv_v4_eager`
   - `slot_attend_cached_v4`
   - `slot_compress_and_attn_v4`, `slot_compress_and_attn_v4_eager`
   - `raw_mqa_micro_attn_v4`, `raw_mqa_micro_attn_v4_eager`
   - `fused_slot_prepare_kv_gate_nvrtc`
   - `l2_pack_pages_v4`, `l2_pack_pages_v4_eager`
   - `l2_hot_read_v4`, `l2_hot_read_v4_eager`
   - `l2_twohop_expand_attn_v4`, `l2_twohop_expand_attn_v4_eager`
2. 核心数学升级：
   - 全线纯因果（`frame_id=None` 缺省内部填 `-1`）；
   - 解耦纯 `w_eff = sigmoid(w_raw)`（无 `0.05` 地板、与 `b` 彻底解耦）；
   - `M_1 = inf`（取消人工年龄硬切槽，默认 `m_max=1_000_000`）；
   - 纯因果 token 计数 `SSMax(N_vis)`（单调 `doc_id` 二分查找，调高开槽率零温度漂移）；
   - `alpha / len` 分数背包 `ExpandScore` + `MAX_RAW_CAP = 96`（固定 32 近距 + 64 历史，全 `group_size<=16` 位图安全）；
   - BF16 `slot_attn_bwd_kv_bf16_tc_kernel` `qsub` 完整子块循环修复（覆盖 `dh=64` 与 `dh=128`）；
   - `L2` 零参数定长 16 槽章页打包 + `[k_min, k_max]` 严格上界包围盒 + 单 Softmax 精确质量守恒热路与两跳展开（零重复计权、零原子写冲突、完整链式反传回 `compressed["bwd_accum"]`）。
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
_L2_KERNEL_CACHE: dict[tuple[int, int, int, int], dict[str, Any]] = {}


class _LaunchScratch:
    """线程私有零分配 cuLaunchKernel 参数槽缓冲。"""

    __slots__ = ("u64", "i32", "f32", "ptrs_arr", "u64_addr", "i32_addr", "f32_addr")

    def __init__(self) -> None:
        self.u64 = [ctypes.c_uint64(0) for _ in range(48)]
        self.i32 = [ctypes.c_int32(0) for _ in range(16)]
        self.f32 = [ctypes.c_float(0.0) for _ in range(4)]
        self.ptrs_arr = (ctypes.c_void_p * 64)()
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

static __device__ __forceinline__ float softplus_f32(float x) {
    return (x > 20.0f) ? x : log1pf(expf(x));
}

static __device__ __forceinline__ float warp_sum_32(float v) {
    v += __shfl_xor_sync(0xffffffffu, v, 16);
    v += __shfl_xor_sync(0xffffffffu, v, 8);
    v += __shfl_xor_sync(0xffffffffu, v, 4);
    v += __shfl_xor_sync(0xffffffffu, v, 2);
    v += __shfl_xor_sync(0xffffffffu, v, 1);
    return v;
}

static __device__ __forceinline__ unsigned int smem_u32(const void* p) {
    return (unsigned int)__cvta_generic_to_shared(p);
}

static __device__ __forceinline__ unsigned short f32_to_bf16_bits(float v) {
    unsigned short h;
    asm("cvt.rn.bf16.f32 %0, %1;" : "=h"(h) : "f"(v));
    return h;
}

static __device__ __forceinline__ float bf16_bits_to_f32(unsigned short h) {
    return __uint_as_float(((unsigned int)h) << 16);
}

static __device__ __forceinline__ unsigned int pack_bf16x2(float f0, float f1) {
    unsigned short h0, h1;
    asm("cvt.rn.bf16.f32 %0, %1;" : "=h"(h0) : "f"(f0));
    asm("cvt.rn.bf16.f32 %0, %1;" : "=h"(h1) : "f"(f1));
    return ((unsigned int)h1 << 16) | (unsigned int)h0;
}

static __device__ __forceinline__ void ldmatrix_x4(
    unsigned int &r0, unsigned int &r1, unsigned int &r2, unsigned int &r3,
    unsigned int smem_addr
) {
    asm volatile(
        "ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
        : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
        : "r"(smem_addr)
    );
}

static __device__ __forceinline__ void ldmatrix_x4_trans(
    unsigned int &r0, unsigned int &r1, unsigned int &r2, unsigned int &r3,
    unsigned int smem_addr
) {
    asm volatile(
        "ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0, %1, %2, %3}, [%4];\n"
        : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
        : "r"(smem_addr)
    );
}

static __device__ __forceinline__ void mma_m16n8k16_bf16(
    float &d0, float &d1, float &d2, float &d3,
    unsigned int a0, unsigned int a1, unsigned int a2, unsigned int a3,
    unsigned int b0, unsigned int b1,
    float c0, float c1, float c2, float c3
) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n"
        : "=f"(d0), "=f"(d1), "=f"(d2), "=f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3),
          "r"(b0), "r"(b1),
          "f"(c0), "f"(c1), "f"(c2), "f"(c3)
    );
}
"""

_SLOT_CUDA_SOURCE = _COMMON_IO_HEADER + r"""
#ifndef HEAD_DIM
#define HEAD_DIM 64
#endif

#ifndef TOP_K
#define TOP_K 4
#endif

#define C_SCAN 64
#define CHUNK_META_STRIDE 12
#define LOG2E 1.4426950408889634f
#define LN2 0.6931471805599453f

static __device__ __forceinline__ int swz_d_off(int r, int c) {
    const int chunk = c >> 3;
    return r * HEAD_DIM + (((chunk ^ (r & 7)) << 3) | (c & 7));
}

static __device__ __forceinline__ float ex2_fast(float x) {
    float y;
    asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
    return y;
}

// Kernel 1a: 并行分块统计闭槽需求、硬开槽率与单调性标志（每 warp 负责 1 个 64-token 块）
extern "C" __global__ __launch_bounds__(128) void slot_count_heads_kernel(
    const float* __restrict__ u_b,
    const unsigned char* __restrict__ forced_open,
    const unsigned char* __restrict__ rand_open,
    const int* __restrict__ doc_id,
    const int* __restrict__ frame_id,
    int* __restrict__ chunk_meta,
    int B,
    int T,
    int H,
    int m_max,
    int n_chunks
) {
    const int warp_gid = (blockIdx.x << 2) + (threadIdx.x >> 5);
    const int total_chunks = B * H * n_chunks;
    if (warp_gid >= total_chunks) return;

    const int lane = threadIdx.x & 31;
    const int bh = warp_gid / n_chunks;
    const int c = warp_gid - bh * n_chunks;
    const int b = bh / H;
    const int h = bh - b * H;
    const int t0 = c * C_SCAN;
    const int len = min(C_SCAN, T - t0);

    // Half 0: [t0 .. t0+31], Half 1: [t0+32 .. t0+63]
    const int t_glb0 = t0 + lane;
    const bool valid0 = (lane < len);
    const long long bt0 = (long long)b * T + t_glb0;
    const long long bth0 = bt0 * H + h;
    const int cur_doc0 = valid0 ? doc_id[bt0] : 0;
    const int prev_doc0 = (valid0 && t_glb0 > 0) ? doc_id[bt0 - 1] : cur_doc0;
    const int cur_frm0 = valid0 ? frame_id[bt0] : -1;
    const int prev_frm0 = (valid0 && t_glb0 > 0) ? frame_id[bt0 - 1] : -1;
    const bool doc_chg0 = valid0 && (t_glb0 > 0) && (cur_doc0 != prev_doc0);
    const bool frm_chg0 = valid0 && (t_glb0 > 0) && (cur_frm0 != prev_frm0);
    const bool eff_f_sl0 = valid0 && ((t_glb0 == 0) || doc_chg0 || frm_chg0 || (forced_open[bth0] != 0));
    const bool hard_bit0 = valid0 && (sigmoid_f32(u_b[bth0]) >= 0.5f);
    const bool b_sl0 = valid0 && (hard_bit0 || eff_f_sl0 || (rand_open[bth0] != 0));

    const int t_glb1 = t0 + 32 + lane;
    const bool valid1 = ((32 + lane) < len);
    const long long bt1 = (long long)b * T + t_glb1;
    const long long bth1 = bt1 * H + h;
    const int cur_doc1 = valid1 ? doc_id[bt1] : 0;
    const int prev_doc1 = valid1 ? doc_id[bt1 - 1] : cur_doc1;
    const int cur_frm1 = valid1 ? frame_id[bt1] : -1;
    const int prev_frm1 = valid1 ? frame_id[bt1 - 1] : -1;
    const bool doc_chg1 = valid1 && (cur_doc1 != prev_doc1);
    const bool frm_chg1 = valid1 && (cur_frm1 != prev_frm1);
    const bool eff_f_sl1 = valid1 && (doc_chg1 || frm_chg1 || (forced_open[bth1] != 0));
    const bool hard_bit1 = valid1 && (sigmoid_f32(u_b[bth1]) >= 0.5f);
    const bool b_sl1 = valid1 && (hard_bit1 || eff_f_sl1 || (rand_open[bth1] != 0));

    const unsigned int m0 = __ballot_sync(0xffffffffu, b_sl0);
    const unsigned int m1 = __ballot_sync(0xffffffffu, b_sl1);
    const int first_b = (m0 != 0u) ? (__ffs((int)m0) - 1) : ((m1 != 0u) ? (32 + __ffs((int)m1) - 1) : len);

    const unsigned int lt_mask = (lane == 0) ? 0u : ((1u << lane) - 1u);
    const unsigned int m0_lt = m0 & lt_mask;
    const int po_prev0 = (m0_lt != 0u) ? (31 - __clz(m0_lt)) : -1;
    const int last_m0 = (m0 != 0u) ? (31 - __clz(m0)) : -1;
    const unsigned int m1_lt = m1 & lt_mask;
    const int po_prev1 = (m1_lt != 0u) ? (32 + 31 - __clz(m1_lt)) : last_m0;

    const bool is_post0 = valid0 && (lane > first_b);
    const int age_ent0 = is_post0 ? (1 + ((lane - 1 - po_prev0) % m_max)) : 0;
    const bool afrc0 = is_post0 && (age_ent0 >= m_max);
    const bool ef0 = eff_f_sl0 || afrc0;
    const bool bo0 = b_sl0 || afrc0;

    const bool is_post1 = valid1 && ((32 + lane) > first_b);
    const int age_ent1 = is_post1 ? (1 + ((32 + lane - 1 - po_prev1) % m_max)) : 0;
    const bool afrc1 = is_post1 && (age_ent1 >= m_max);
    const bool ef1 = eff_f_sl1 || afrc1;
    const bool bo1 = b_sl1 || afrc1;

    const int post_closed =
        __popc(__ballot_sync(0xffffffffu, is_post0 && bo0)) +
        __popc(__ballot_sync(0xffffffffu, is_post1 && bo1));
    const int post_nonf =
        __popc(__ballot_sync(0xffffffffu, is_post0 && !ef0)) +
        __popc(__ballot_sync(0xffffffffu, is_post1 && !ef1));
    const int post_hard =
        __popc(__ballot_sync(0xffffffffu, is_post0 && !ef0 && hard_bit0)) +
        __popc(__ballot_sync(0xffffffffu, is_post1 && !ef1 && hard_bit1));

    const int last_m1 = (m1 != 0u) ? (32 + 31 - __clz(m1)) : -1;
    const int last_sl = (last_m1 >= 0) ? last_m1 : last_m0;
    const int post_age = (first_b < len) ? (1 + ((len - 1 - last_sl) % m_max)) : 0;

    const unsigned int hm0 = __ballot_sync(0xffffffffu, hard_bit0);
    const unsigned int hm1 = __ballot_sync(0xffffffffu, hard_bit1);
    const unsigned int em0 = __ballot_sync(0xffffffffu, eff_f_sl0);
    const unsigned int em1 = __ballot_sync(0xffffffffu, eff_f_sl1);
    const bool f_hard = (first_b < len) &&
        (((first_b < 32) ? ((hm0 >> first_b) & 1u) : ((hm1 >> (first_b - 32)) & 1u)) != 0u);
    const bool f_ef_sl = (first_b < len) &&
        (((first_b < 32) ? ((em0 >> first_b) & 1u) : ((em1 >> (first_b - 32)) & 1u)) != 0u);
    const bool f_is_t0 = (t0 == 0) && (first_b == 0);

    // 单调 doc_id 与同 doc 帧不重复检查（O(1) warp 扫描，无条件 shuffle 避免 sm_89 栈溢出）
    const bool doc_mono =
        __all_sync(0xffffffffu, (!valid0) || (t_glb0 == 0) || (cur_doc0 >= prev_doc0)) &&
        __all_sync(0xffffffffu, (!valid1) || (cur_doc1 >= prev_doc1));
    const bool has_frm =
        __any_sync(0xffffffffu, valid0 && cur_frm0 >= 0) ||
        __any_sync(0xffffffffu, valid1 && cur_frm1 >= 0);

    const int first_doc = __shfl_sync(0xffffffffu, cur_doc0, 0);
    const int ld_lane = (len <= 32) ? max(0, len - 1) : max(0, len - 33);
    const int ld0 = __shfl_sync(0xffffffffu, cur_doc0, ld_lane);
    const int ld1 = __shfl_sync(0xffffffffu, cur_doc1, ld_lane);
    const int last_doc = (len <= 32) ? ld0 : ld1;

    const unsigned int dc_m0 = __ballot_sync(0xffffffffu, valid0 && doc_chg0);
    const unsigned int dc_m1 = __ballot_sync(0xffffffffu, valid1 && doc_chg1);
    const bool has_doc_chg = (dc_m0 != 0u) || (dc_m1 != 0u);
    const int dc_pos = (dc_m0 != 0u) ? (__ffs((int)dc_m0) - 1) : ((dc_m1 != 0u) ? (32 + __ffs((int)dc_m1) - 1) : len);

    int val0 = (valid0 && cur_frm0 >= 0) ? cur_frm0 : -1;
    bool rst0 = (lane == 0) ? false : doc_chg0;
    #pragma unroll
    for (int off = 1; off <= 16; off <<= 1) {
        const int ov = __shfl_up_sync(0xffffffffu, val0, off);
        const bool orst = __shfl_up_sync(0xffffffffu, rst0, off);
        if (lane >= off) {
            if (!rst0 && ov > val0) val0 = ov;
            rst0 = rst0 || orst;
        }
    }
    int prev_mx0 = __shfl_up_sync(0xffffffffu, val0, 1);
    if (lane == 0 || doc_chg0) prev_mx0 = -1;
    const bool f_ok0 = (!valid0) || (lane == 0) || doc_chg0 || !frm_chg0 || (cur_frm0 < 0) || (cur_frm0 > prev_mx0);

    const int val0_31 = __shfl_sync(0xffffffffu, val0, 31);
    int val1 = (valid1 && cur_frm1 >= 0) ? cur_frm1 : -1;
    bool rst1 = doc_chg1;
    #pragma unroll
    for (int off = 1; off <= 16; off <<= 1) {
        const int ov = __shfl_up_sync(0xffffffffu, val1, off);
        const bool orst = __shfl_up_sync(0xffffffffu, rst1, off);
        if (lane >= off) {
            if (!rst1 && ov > val1) val1 = ov;
            rst1 = rst1 || orst;
        }
    }
    if (!rst1 && val0_31 > val1) val1 = val0_31;
    int prev_mx1 = __shfl_up_sync(0xffffffffu, val1, 1);
    if (lane == 0) prev_mx1 = val0_31;
    if (doc_chg1) prev_mx1 = -1;
    const bool f_ok1 = (!valid1) || doc_chg1 || !frm_chg1 || (cur_frm1 < 0) || (cur_frm1 > prev_mx1);
    const bool frm_all0 = __all_sync(0xffffffffu, f_ok0);
    const bool frm_all1 = __all_sync(0xffffffffu, f_ok1);
    const bool frm_simple = (!has_frm) || (frm_all0 && frm_all1);

    const bool is_nf0 = valid0 && (lane < dc_pos) && frm_chg0 && (cur_frm0 >= 0);
    const bool is_nf1 = valid1 && ((32 + lane) < dc_pos) && frm_chg1 && (cur_frm1 >= 0);
    const unsigned int nf_m0 = __ballot_sync(0xffffffffu, is_nf0);
    const unsigned int nf_m1 = __ballot_sync(0xffffffffu, is_nf1);
    const int nf_pos = (nf_m0 != 0u) ? (__ffs((int)nf_m0) - 1) : ((nf_m1 != 0u) ? (32 + __ffs((int)nf_m1) - 1) : len);
    const int nf_lane = (nf_pos < len) ? ((nf_pos < 32) ? nf_pos : (nf_pos - 32)) : 0;
    const int nf_val0 = __shfl_sync(0xffffffffu, cur_frm0, nf_lane);
    const int nf_val1 = __shfl_sync(0xffffffffu, cur_frm1, nf_lane);
    const int first_new_frm = (has_frm && nf_pos < len) ? ((nf_pos < 32) ? nf_val0 : nf_val1) : -1;

    const int ldf_lane = (len <= 32) ? max(0, len - 1) : max(0, len - 33);
    const int ldf0 = __shfl_sync(0xffffffffu, val0, ldf_lane);
    const int ldf1 = __shfl_sync(0xffffffffu, val1, ldf_lane);
    const int last_doc_max_frm = has_frm ? ((len <= 32) ? ldf0 : ldf1) : -1;

    const unsigned int df_m0 = __ballot_sync(0xffffffffu, valid0 && (doc_chg0 || frm_chg0));
    const unsigned int df_m1 = __ballot_sync(0xffffffffu, valid1 && (doc_chg1 || frm_chg1));
    const int df_rel = (df_m1 != 0u) ? (32 + 31 - __clz(df_m1)) : ((df_m0 != 0u) ? (31 - __clz(df_m0)) : -1);
    const int df_last_pos = (df_rel >= 0) ? (t0 + df_rel) : -1;

    if (lane == 0) {
        const long long base = (long long)warp_gid * CHUNK_META_STRIDE;
        chunk_meta[base + 0] = post_closed;
        chunk_meta[base + 1] = post_hard;
        chunk_meta[base + 2] = post_nonf;
        chunk_meta[base + 3] = post_age;
        chunk_meta[base + 4] = first_b;
        chunk_meta[base + 5] =
            (f_hard ? 1 : 0) |
            (f_ef_sl ? 2 : 0) |
            (f_is_t0 ? 4 : 0) |
            (doc_mono ? 8 : 0) |
            (frm_simple ? 16 : 0) |
            (has_frm ? 32 : 0) |
            (has_doc_chg ? 64 : 0);
        chunk_meta[base + 6] = first_doc;
        chunk_meta[base + 7] = last_doc;
        chunk_meta[base + 8] = first_new_frm;
        chunk_meta[base + 9] = last_doc_max_frm;
        chunk_meta[base + 10] = len;
        chunk_meta[base + 11] = df_last_pos;
    }
}

// Kernel 1b: 合并分块摘要 + 单 CTA 规划 Arena 偏移、溢出统计、硬开槽率与并行 LPT 排序
extern "C" __global__ __launch_bounds__(128) void slot_plan_arena_kernel(
    const int* __restrict__ chunk_meta,
    int* __restrict__ chunk_age_in,
    int* __restrict__ chunk_slots_before,
    int* __restrict__ bh_flags,
    int* __restrict__ raw_n_closed,
    float* __restrict__ head_hard_cnt,
    float* __restrict__ head_nonf_cnt,
    int* __restrict__ head_offs,
    int* __restrict__ cap_bh,
    int* __restrict__ overflow_count_out,
    float* __restrict__ hard_rate_layer_out,
    float* __restrict__ hard_rate_head_out,
    int* __restrict__ slot_starts,
    int* __restrict__ slot_lens,
    int* __restrict__ slot_ends,
    float* __restrict__ slot_disp,
    float* __restrict__ log_M_slot,
    int* __restrict__ sorted_bh_list,
    int* __restrict__ worklist_cursor,
    int* __restrict__ bh_has_ovf_neg,
    int B,
    int H,
    int S_cap,
    int m_max,
    int n_chunks
) {
    const int tid = threadIdx.x;
    const int BH = B * H;

    // 1. 每线程并行负责 1 个 (b, h)（128x 并行度，替代原仅 4 线程串行）
    for (int bh = tid; bh < BH; bh += 128) {
        int age = 0;
        int closed_cnt = 0;
        int hard_cnt = 0;
        int nonf_cnt = 0;
        bool simple = true;
        bool any_frm = false;
        int prev_last_doc = 0;
        int run_max_frm = -1;

        for (int c = 0; c < n_chunks; ++c) {
            const long long idx_c = (long long)bh * n_chunks + c;
            chunk_age_in[idx_c] = age;
            chunk_slots_before[idx_c] = closed_cnt;

            const long long base = idx_c * CHUNK_META_STRIDE;
            const int post_closed = chunk_meta[base + 0];
            const int post_hard = chunk_meta[base + 1];
            const int post_nonf = chunk_meta[base + 2];
            const int post_age = chunk_meta[base + 3];
            const int first_b = chunk_meta[base + 4];
            const int flg = chunk_meta[base + 5];
            const bool f_hard = (flg & 1) != 0;
            const bool f_ef_sl = (flg & 2) != 0;
            const bool f_is_t0 = (flg & 4) != 0;
            const bool doc_mono = (flg & 8) != 0;
            const bool frm_simple = (flg & 16) != 0;
            const bool has_frm = (flg & 32) != 0;
            const bool has_doc_chg = (flg & 64) != 0;
            const int first_doc = chunk_meta[base + 6];
            const int last_doc = chunk_meta[base + 7];
            const int first_new_frm = chunk_meta[base + 8];
            const int last_doc_max_frm = chunk_meta[base + 9];
            const int len = chunk_meta[base + 10];

            if (!doc_mono || !frm_simple) simple = false;
            if (has_frm) any_frm = true;
            if (c > 0) {
                if (first_doc < prev_last_doc) simple = false;
                if (first_doc == prev_last_doc && first_new_frm >= 0 && first_new_frm <= run_max_frm) {
                    simple = false;
                }
            }
            if (c == 0 || has_doc_chg || last_doc != prev_last_doc) {
                run_max_frm = last_doc_max_frm;
            } else if (last_doc_max_frm > run_max_frm) {
                run_max_frm = last_doc_max_frm;
            }
            prev_last_doc = last_doc;

            if (first_b == len) {
                int n_trig = 0;
                if (age + len > m_max) {
                    const int k0 = max(0, m_max - age);
                    n_trig = 1 + (len - 1 - k0) / m_max;
                    age = 1 + ((len - 1 - k0) % m_max);
                } else {
                    age = age + len;
                }
                closed_cnt += n_trig;
                nonf_cnt += (len - n_trig);
            } else {
                int age_at_fb = age;
                if (first_b > 0) {
                    int n_trig = 0;
                    if (age + first_b > m_max) {
                        const int k0 = max(0, m_max - age);
                        n_trig = 1 + (first_b - 1 - k0) / m_max;
                        age_at_fb = 1 + ((first_b - 1 - k0) % m_max);
                    } else {
                        age_at_fb = age + first_b;
                    }
                    closed_cnt += n_trig;
                    nonf_cnt += (first_b - n_trig);
                }
                const bool f_age_frc = (!f_is_t0) && (age_at_fb >= m_max);
                const bool f_eff = f_ef_sl || f_age_frc;
                if (!f_eff) {
                    nonf_cnt += 1;
                    if (f_hard) hard_cnt += 1;
                }
                if (!f_is_t0) closed_cnt += 1;
                closed_cnt += post_closed;
                hard_cnt += post_hard;
                nonf_cnt += post_nonf;
                age = post_age;
            }
        }
        raw_n_closed[bh] = closed_cnt;
        head_hard_cnt[bh] = (float)hard_cnt;
        head_nonf_cnt[bh] = (float)nonf_cnt;
        bh_flags[bh] = (simple ? 1 : 0) | (any_frm ? 2 : 0);
        bh_has_ovf_neg[bh] = 0;
    }
    __syncthreads();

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
        *worklist_cursor = 0;
    }
    __syncthreads();

    // 2. 并行秩排序生成 LPT sorted_bh_list（替代 O(BH^2) 串行选择排序）
    for (int i = tid; i < BH; i += 128) {
        const int ni = cap_bh[i];
        int rank = 0;
        for (int j = 0; j < BH; ++j) {
            const int nj = cap_bh[j];
            if (nj > ni || (nj == ni && j < i)) rank += 1;
        }
        sorted_bh_list[rank] = i;
    }

    // 3. 溢出头回退标记与 age_in 修正
    for (int bh = tid; bh < BH; bh += 128) {
        const int my_cap = cap_bh[bh];
        if (raw_n_closed[bh] > my_cap) {
            int c_ovf = -1;
            int last_df = -1;
            int has_neg = 0;
            for (int c = 0; c < n_chunks; ++c) {
                const long long idx_c = (long long)bh * n_chunks + c;
                const int sb = chunk_slots_before[idx_c];
                if (sb >= my_cap) {
                    if (last_df >= (c_ovf + 1) * C_SCAN) {
                        chunk_age_in[idx_c] = min(m_max, c * C_SCAN - last_df);
                    } else if (c * C_SCAN - ((c_ovf + 1) * C_SCAN - 1) >= m_max) {
                        chunk_age_in[idx_c] = m_max;
                    } else {
                        chunk_age_in[idx_c] = -1;
                        has_neg = 1;
                    }
                } else {
                    const int next_sb = (c + 1 < n_chunks) ? chunk_slots_before[idx_c + 1] : raw_n_closed[bh];
                    if (next_sb >= my_cap) c_ovf = c;
                }
                const int dfp = chunk_meta[idx_c * CHUNK_META_STRIDE + 11];
                if (dfp > last_df) last_df = dfp;
            }
            if (has_neg) bh_has_ovf_neg[bh] = 1;
        }
    }

    const int used_end = head_offs[BH];
    for (int s = used_end + tid; s < S_cap; s += 128) {
        slot_starts[s] = -1;
        slot_lens[s] = 0;
        slot_ends[s] = -1;
        slot_disp[s] = 0.0f;
        log_M_slot[s] = -27.631021f;
    }
}

// 写入单条闭槽记录（warp 合作写 K_slot/V_slot FP32 + 可选 BF16 + log_M_slot + 元数据）
static __device__ __forceinline__ void emit_closed_slot_warp(
    int s_idx,
    int b,
    int T,
    int st,
    int ln,
    float m_val,
    float Q_val,
    float reg_U0, float reg_U1, float reg_U2, float reg_U3,
    float reg_V0, float reg_V1, float reg_V2, float reg_V3,
    const int* __restrict__ doc_id,
    const int* __restrict__ frame_id,
    float* __restrict__ K_slot,
    float* __restrict__ V_slot,
    unsigned short* __restrict__ K_slot_bf16,
    unsigned short* __restrict__ V_slot_bf16,
    float* __restrict__ M_slot,
    float* __restrict__ log_M_slot,
    int* __restrict__ slot_starts,
    int* __restrict__ slot_lens,
    int* __restrict__ slot_ends,
    float* __restrict__ slot_disp,
    int* __restrict__ slot_docs,
    int* __restrict__ slot_frames,
    int dtype_code
) {
    const int lane = threadIdx.x & 31;
    const float m_prev = fmaxf(m_val, 1e-6f);
    const float inv_m = 1.0f / m_prev;
    const float k0 = reg_U0 * inv_m;
    const float k1 = reg_U1 * inv_m;
    const float v0 = reg_V0 * inv_m;
    const float v1 = reg_V1 * inv_m;
    float kn2_part = k0 * k0 + k1 * k1;
    const long long base = (long long)s_idx * HEAD_DIM;
    K_slot[base + lane] = k0;
    K_slot[base + 32 + lane] = k1;
    V_slot[base + lane] = v0;
    V_slot[base + 32 + lane] = v1;
    if (dtype_code == 1) {
        K_slot_bf16[base + lane] = f32_to_bf16_bits(k0);
        K_slot_bf16[base + 32 + lane] = f32_to_bf16_bits(k1);
        V_slot_bf16[base + lane] = f32_to_bf16_bits(v0);
        V_slot_bf16[base + 32 + lane] = f32_to_bf16_bits(v1);
    }
#if HEAD_DIM == 128
    const float k2 = reg_U2 * inv_m;
    const float k3 = reg_U3 * inv_m;
    const float v2 = reg_V2 * inv_m;
    const float v3 = reg_V3 * inv_m;
    kn2_part += k2 * k2 + k3 * k3;
    K_slot[base + 64 + lane] = k2;
    K_slot[base + 96 + lane] = k3;
    V_slot[base + 64 + lane] = v2;
    V_slot[base + 96 + lane] = v3;
    if (dtype_code == 1) {
        K_slot_bf16[base + 64 + lane] = f32_to_bf16_bits(k2);
        K_slot_bf16[base + 96 + lane] = f32_to_bf16_bits(k3);
        V_slot_bf16[base + 64 + lane] = f32_to_bf16_bits(v2);
        V_slot_bf16[base + 96 + lane] = f32_to_bf16_bits(v3);
    }
#endif
    const float tot_kb2 = warp_sum_32(kn2_part);
    if (lane == 0) {
        const float disp = sqrtf(fmaxf(0.0f, Q_val * inv_m - tot_kb2));
        M_slot[s_idx] = m_val;
        log_M_slot[s_idx] = logf(fmaxf(m_val, 1e-12f));
        slot_starts[s_idx] = st;
        slot_lens[s_idx] = ln;
        slot_ends[s_idx] = st + ln - 1;
        slot_disp[s_idx] = disp;
        const long long sbt = (long long)b * T + st;
        slot_docs[s_idx] = doc_id[sbt];
        slot_frames[s_idx] = frame_id[sbt];
    }
}

// Kernel 1c: 并行分块 5 元组仿射扫描 Pass 1（每 warp 1 个 64-token 块，零 __syncthreads()）
// chunk_buf_stride = 2 * HEAD_DIM + 8 (U[D], V[D], m, Q, st, ln, t_first_rst, s_idx_first)
extern "C" __global__ __launch_bounds__(128, 4) void slot_scan_compact_fwd_kernel(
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
    const int* __restrict__ chunk_age_in,
    const int* __restrict__ chunk_slots_before,
    float* __restrict__ K_slot,
    float* __restrict__ V_slot,
    unsigned short* __restrict__ K_slot_bf16,
    unsigned short* __restrict__ V_slot_bf16,
    float* __restrict__ M_slot,
    float* __restrict__ log_M_slot,
    int* __restrict__ slot_starts,
    int* __restrict__ slot_lens,
    int* __restrict__ slot_ends,
    float* __restrict__ slot_disp,
    int* __restrict__ slot_docs,
    int* __restrict__ slot_frames,
    float* __restrict__ Tail_ckpt,
    float* __restrict__ chunk_pref_buf,
    float* __restrict__ chunk_out_buf,
    unsigned char* __restrict__ b_flags,
    float* __restrict__ w_eff_buf,
    float* __restrict__ w_sig_buf,
    float* __restrict__ p_b_buf,
    int B,
    int T,
    int H,
    int m_max,
    int n_ckpt,
    int n_chunks,
    int dtype_code
) {
    const int warp_gid = (blockIdx.x << 2) + (threadIdx.x >> 5);
    const int total_chunks = B * H * n_chunks;
    if (warp_gid >= total_chunks) return;

    const int lane = threadIdx.x & 31;
    const int bh = warp_gid / n_chunks;
    const int c = warp_gid - bh * n_chunks;
    const int b = bh / H;
    const int h = bh - b * H;
    const int t0 = c * C_SCAN;
    const int len = min(C_SCAN, T - t0);

    const int off_base = head_offs[bh];
    const int my_cap = cap_bh[bh];
    const long long idx_c = (long long)bh * n_chunks + c;
    const int age_in = chunk_age_in[idx_c];
    const int slots_before = chunk_slots_before[idx_c];

    // 1. 并行计算该 64-token 块所有位置元数据（无循环）
    const int t_glb0 = t0 + lane;
    const bool valid0 = (lane < len);
    const long long bt0 = (long long)b * T + t_glb0;
    const long long bth0 = bt0 * H + h;
    const long long bht0 = (long long)bh * T + t_glb0;
    const int cur_doc0 = valid0 ? doc_id[bt0] : 0;
    const int prev_doc0 = (valid0 && t_glb0 > 0) ? doc_id[bt0 - 1] : cur_doc0;
    const int cur_frm0 = valid0 ? frame_id[bt0] : -1;
    const int prev_frm0 = (valid0 && t_glb0 > 0) ? frame_id[bt0 - 1] : -1;
    const bool doc_chg0 = valid0 && (t_glb0 > 0) && (cur_doc0 != prev_doc0);
    const bool frm_chg0 = valid0 && (t_glb0 > 0) && (cur_frm0 != prev_frm0);
    const bool eff_f_sl0 = valid0 && ((t_glb0 == 0) || doc_chg0 || frm_chg0 || (forced_open[bth0] != 0));
    const float pb0 = valid0 ? sigmoid_f32(u_b[bth0]) : 0.0f;
    const float ws0 = valid0 ? sigmoid_f32(w_raw[bth0]) : 0.0f;
    const bool hard_bit0 = valid0 && (pb0 >= 0.5f);
    const bool b_sl0 = valid0 && (hard_bit0 || eff_f_sl0 || (rand_open[bth0] != 0));

    const int t_glb1 = t0 + 32 + lane;
    const bool valid1 = ((32 + lane) < len);
    const long long bt1 = (long long)b * T + t_glb1;
    const long long bth1 = bt1 * H + h;
    const long long bht1 = (long long)bh * T + t_glb1;
    const int cur_doc1 = valid1 ? doc_id[bt1] : 0;
    const int prev_doc1 = valid1 ? doc_id[bt1 - 1] : cur_doc1;
    const int cur_frm1 = valid1 ? frame_id[bt1] : -1;
    const int prev_frm1 = valid1 ? frame_id[bt1 - 1] : -1;
    const bool doc_chg1 = valid1 && (cur_doc1 != prev_doc1);
    const bool frm_chg1 = valid1 && (cur_frm1 != prev_frm1);
    const bool eff_f_sl1 = valid1 && (doc_chg1 || frm_chg1 || (forced_open[bth1] != 0));
    const float pb1 = valid1 ? sigmoid_f32(u_b[bth1]) : 0.0f;
    const float ws1 = valid1 ? sigmoid_f32(w_raw[bth1]) : 0.0f;
    const bool hard_bit1 = valid1 && (pb1 >= 0.5f);
    const bool b_sl1 = valid1 && (hard_bit1 || eff_f_sl1 || (rand_open[bth1] != 0));

    const unsigned int m0 = __ballot_sync(0xffffffffu, b_sl0);
    const unsigned int m1 = __ballot_sync(0xffffffffu, b_sl1);
    const int first_b = (m0 != 0u) ? (__ffs((int)m0) - 1) : ((m1 != 0u) ? (32 + __ffs((int)m1) - 1) : len);

    const unsigned int lt_mask = (lane == 0) ? 0u : ((1u << lane) - 1u);
    const unsigned int m0_lt = m0 & lt_mask;
    const int po_prev0 = (m0_lt != 0u) ? (31 - __clz(m0_lt)) : -1;
    const int last_m0 = (m0 != 0u) ? (31 - __clz(m0)) : -1;
    const unsigned int m1_lt = m1 & lt_mask;
    const int po_prev1 = (m1_lt != 0u) ? (32 + 31 - __clz(m1_lt)) : last_m0;

    const unsigned int df_m0 = __ballot_sync(0xffffffffu, valid0 && (t_glb0 > 0) && (doc_chg0 || frm_chg0));
    const unsigned int df_m1 = __ballot_sync(0xffffffffu, valid1 && (doc_chg1 || frm_chg1));
    const bool is_ovf_c = (slots_before >= my_cap);
    const int age_in_eff = is_ovf_c ? max(0, age_in) : age_in;
    const int first_df = (df_m0 != 0u) ? (__ffs((int)df_m0) - 1) : ((df_m1 != 0u) ? (32 + __ffs((int)df_m1) - 1) : len);
    const unsigned int df0_lt = df_m0 & lt_mask;
    const int po_df0 = (df0_lt != 0u) ? (31 - __clz(df0_lt)) : -1;
    const int last_df0 = (df_m0 != 0u) ? (31 - __clz(df_m0)) : -1;
    const unsigned int df1_lt = df_m1 & lt_mask;
    const int po_df1 = (df1_lt != 0u) ? (32 + 31 - __clz(df1_lt)) : last_df0;

    int age_ent0 = 0;
    if (valid0) {
        if (is_ovf_c) {
            age_ent0 = (lane <= first_df) ? (age_in_eff + lane) : (lane - po_df0);
        } else if (lane <= first_b) {
            if (age_in + lane > m_max) {
                const int k0 = max(0, m_max - age_in);
                age_ent0 = (lane == k0) ? m_max : (1 + ((lane - 1 - k0) % m_max));
            } else {
                age_ent0 = age_in + lane;
            }
        } else {
            age_ent0 = 1 + ((lane - 1 - po_prev0) % m_max);
        }
    }
    bool afrc0 = valid0 && (t_glb0 > 0) && (age_ent0 >= m_max);
    bool eff_f0 = eff_f_sl0 || afrc0;
    bool b_orig0 = b_sl0 || afrc0;

    int age_ent1 = 0;
    if (valid1) {
        const int idx1 = 32 + lane;
        if (is_ovf_c) {
            age_ent1 = (idx1 <= first_df) ? (age_in_eff + idx1) : (idx1 - po_df1);
        } else if (idx1 <= first_b) {
            if (age_in + idx1 > m_max) {
                const int k0 = max(0, m_max - age_in);
                age_ent1 = (idx1 == k0) ? m_max : (1 + ((idx1 - 1 - k0) % m_max));
            } else {
                age_ent1 = age_in + idx1;
            }
        } else {
            age_ent1 = 1 + ((idx1 - 1 - po_prev1) % m_max);
        }
    }
    bool afrc1 = valid1 && (age_ent1 >= m_max);
    bool eff_f1 = eff_f_sl1 || afrc1;
    bool b_orig1 = b_sl1 || afrc1;

    const unsigned int mo0 = __ballot_sync(0xffffffffu, valid0 && (t_glb0 > 0) && b_orig0);
    const unsigned int mo1 = __ballot_sync(0xffffffffu, valid1 && b_orig1);
    const int slots_so_far0 = slots_before + __popc(mo0 & lt_mask);
    const int slots_so_far1 = slots_before + __popc(mo0) + __popc(mo1 & lt_mask);
    const unsigned int ovf_m0 = __ballot_sync(0xffffffffu, valid0 && (t_glb0 > 0) && b_orig0 && (slots_so_far0 == my_cap - 1));
    const unsigned int ovf_m1 = __ballot_sync(0xffffffffu, valid1 && b_orig1 && (slots_so_far1 == my_cap - 1));
    const int rel_ovf = (ovf_m0 != 0u) ? (__ffs((int)ovf_m0) - 1) : ((ovf_m1 != 0u) ? (32 + __ffs((int)ovf_m1) - 1) : len);

    int act0 = 0, sidx0 = -1;
    bool bseal0 = (t_glb0 == 0), rst0 = (t_glb0 == 0);
    int act1 = 0, sidx1 = -1;
    bool bseal1 = false, rst1 = false;
    int ovf_age_end = 0;

    if (is_ovf_c) {
        if (valid0 && t_glb0 > 0 && (doc_chg0 || frm_chg0)) {
            act0 = 2; rst0 = true;
        }
        if (valid1 && (doc_chg1 || frm_chg1)) {
            act1 = 2; rst1 = true;
        }
    } else {
        if (valid0 && t_glb0 > 0 && b_orig0) {
            if (slots_so_far0 < my_cap) {
                act0 = 1; bseal0 = true; rst0 = true; sidx0 = off_base + slots_so_far0;
            } else if (doc_chg0 || frm_chg0) {
                act0 = 2; bseal0 = false; rst0 = true;
            }
        }
        if (valid1 && b_orig1) {
            if (slots_so_far1 < my_cap) {
                act1 = 1; bseal1 = true; rst1 = true; sidx1 = off_base + slots_so_far1;
            } else if (doc_chg1 || frm_chg1) {
                act1 = 2; bseal1 = false; rst1 = true;
            }
        }
        if (rel_ovf < len) {
            const unsigned int rst_ovf_m0 = df_m0 | ((rel_ovf < 32) ? (1u << rel_ovf) : 0u);
            const unsigned int rst_ovf_m1 = df_m1 | ((rel_ovf >= 32) ? (1u << (rel_ovf - 32)) : 0u);
            const unsigned int r0_lt = rst_ovf_m0 & lt_mask;
            const int last_r0 = (rst_ovf_m0 != 0u) ? (31 - __clz(rst_ovf_m0)) : -1;
            const unsigned int r1_lt = rst_ovf_m1 & lt_mask;
            const int last_r1 = (rst_ovf_m1 != 0u) ? (32 + 31 - __clz(rst_ovf_m1)) : -1;
            const int ovf_last_r = (last_r1 >= 0) ? last_r1 : last_r0;
            ovf_age_end = len - ovf_last_r;
            if (valid0 && lane > rel_ovf) {
                const int po_r0 = 31 - __clz(r0_lt);
                const int ae = lane - po_r0;
                afrc0 = (ae >= m_max);
                eff_f0 = eff_f_sl0 || afrc0;
                b_orig0 = b_sl0 || afrc0;
            }
            if (valid1 && (32 + lane) > rel_ovf) {
                const int po_r1 = (r1_lt != 0u) ? (32 + 31 - __clz(r1_lt)) : last_r0;
                const int ae = (32 + lane) - po_r1;
                afrc1 = (ae >= m_max);
                eff_f1 = eff_f_sl1 || afrc1;
                b_orig1 = b_sl1 || afrc1;
            }
        }
    }
    const float weff0 = ws0;
    const float weff1 = ws1;

    if (valid0) {
        p_b_buf[bht0] = pb0;
        w_sig_buf[bht0] = ws0;
        w_eff_buf[bht0] = weff0;
        b_flags[bht0] = (unsigned char)((bseal0 ? 1 : 0) | (rst0 ? 2 : 0) | (eff_f0 ? 4 : 0) | (b_orig0 ? 8 : 0) | (b_sl0 ? 16 : 0) | (eff_f_sl0 ? 32 : 0));
    }
    if (valid1) {
        p_b_buf[bht1] = pb1;
        w_sig_buf[bht1] = ws1;
        w_eff_buf[bht1] = weff1;
        b_flags[bht1] = (unsigned char)((bseal1 ? 1 : 0) | (rst1 ? 2 : 0) | (eff_f1 ? 4 : 0) | (b_orig1 ? 8 : 0) | (b_sl1 ? 16 : 0) | (eff_f_sl1 ? 32 : 0));
    }

    const unsigned int r_m0 = __ballot_sync(0xffffffffu, valid0 && rst0);
    const unsigned int r_m1 = __ballot_sync(0xffffffffu, valid1 && rst1);
    const int t_first_rst = (r_m0 != 0u) ? (__ffs((int)r_m0) - 1) : ((r_m1 != 0u) ? (32 + __ffs((int)r_m1) - 1) : len);

    // 2. 沿 64-token 块做寄存器扫描
    float reg_U0 = 0.0f, reg_U1 = 0.0f, reg_U2 = 0.0f, reg_U3 = 0.0f;
    float reg_V0 = 0.0f, reg_V1 = 0.0f, reg_V2 = 0.0f, reg_V3 = 0.0f;
    float cur_m = 0.0f, cur_Q = 0.0f;
    int cur_start = t0;
    int cur_len = 0;

    const int buf_stride = 2 * HEAD_DIM + 8;
    bool pref_saved = false;
    int s_idx_first = -1;

    for (int tt = 0; tt < len; ++tt) {
        const int half = tt >> 5;
        const int src_lane = tt & 31;
        const float weff = __shfl_sync(0xffffffffu, (half == 0) ? weff0 : weff1, src_lane);
        const int act = __shfl_sync(0xffffffffu, (half == 0) ? act0 : act1, src_lane);
        const int s_idx = __shfl_sync(0xffffffffu, (half == 0) ? sidx0 : sidx1, src_lane);
        const int t = t0 + tt;

        if (act == 1 || act == 2) {
            if (!pref_saved && c > 0 && tt == t_first_rst) {
                const long long pbase = idx_c * buf_stride;
                chunk_pref_buf[pbase + lane] = reg_U0;
                chunk_pref_buf[pbase + 32 + lane] = reg_U1;
                chunk_pref_buf[pbase + HEAD_DIM + lane] = reg_V0;
                chunk_pref_buf[pbase + HEAD_DIM + 32 + lane] = reg_V1;
#if HEAD_DIM == 128
                chunk_pref_buf[pbase + 64 + lane] = reg_U2;
                chunk_pref_buf[pbase + 96 + lane] = reg_U3;
                chunk_pref_buf[pbase + HEAD_DIM + 64 + lane] = reg_V2;
                chunk_pref_buf[pbase + HEAD_DIM + 96 + lane] = reg_V3;
#endif
                if (lane == 0) {
                    chunk_pref_buf[pbase + 2 * HEAD_DIM + 0] = cur_m;
                    chunk_pref_buf[pbase + 2 * HEAD_DIM + 1] = cur_Q;
                    chunk_pref_buf[pbase + 2 * HEAD_DIM + 2] = __int_as_float(cur_start);
                    chunk_pref_buf[pbase + 2 * HEAD_DIM + 3] = __int_as_float(cur_len);
                    chunk_pref_buf[pbase + 2 * HEAD_DIM + 4] = __int_as_float(t_first_rst);
                    chunk_pref_buf[pbase + 2 * HEAD_DIM + 5] = __int_as_float(s_idx);
                }
                s_idx_first = s_idx;
                pref_saved = true;
            } else if (act == 1) {
                emit_closed_slot_warp(
                    s_idx, b, T, cur_start, cur_len, cur_m, cur_Q,
                    reg_U0, reg_U1, reg_U2, reg_U3,
                    reg_V0, reg_V1, reg_V2, reg_V3,
                    doc_id, frame_id,
                    K_slot, V_slot, K_slot_bf16, V_slot_bf16, M_slot, log_M_slot,
                    slot_starts, slot_lens, slot_ends, slot_disp, slot_docs, slot_frames,
                    dtype_code
                );
            }
            reg_U0 = 0.0f; reg_U1 = 0.0f;
            reg_V0 = 0.0f; reg_V1 = 0.0f;
#if HEAD_DIM == 128
            reg_U2 = 0.0f; reg_U3 = 0.0f;
            reg_V2 = 0.0f; reg_V3 = 0.0f;
#endif
            cur_m = 0.0f; cur_Q = 0.0f;
            cur_start = t;
            cur_len = 0;
        }

        const long long kv_base = (((long long)b * T + t) * H + h) * HEAD_DIM;
        const float k0 = load_elem(k_in, kv_base + lane, dtype_code);
        const float k1 = load_elem(k_in, kv_base + 32 + lane, dtype_code);
        const float v0 = load_elem(v_in, kv_base + lane, dtype_code);
        const float v1 = load_elem(v_in, kv_base + 32 + lane, dtype_code);
        reg_U0 += weff * k0; reg_U1 += weff * k1;
        reg_V0 += weff * v0; reg_V1 += weff * v1;
        float k2_part = k0 * k0 + k1 * k1;
#if HEAD_DIM == 128
        const float k2 = load_elem(k_in, kv_base + 64 + lane, dtype_code);
        const float k3 = load_elem(k_in, kv_base + 96 + lane, dtype_code);
        const float v2 = load_elem(v_in, kv_base + 64 + lane, dtype_code);
        const float v3 = load_elem(v_in, kv_base + 96 + lane, dtype_code);
        reg_U2 += weff * k2; reg_U3 += weff * k3;
        reg_V2 += weff * v2; reg_V3 += weff * v3;
        k2_part += k2 * k2 + k3 * k3;
#endif
        const float kn2 = warp_sum_32(k2_part);
        if (cur_len == 0) cur_start = t;
        cur_m += weff;
        cur_Q += weff * kn2;
        cur_len += 1;
    }

    if (n_chunks == 1) {
        // 仅 1 个分块时直接写出 Tail_ckpt[bh, 0] = 0
        const long long ck_base = ((long long)bh * n_ckpt + 0) * (2 * HEAD_DIM + 4);
        Tail_ckpt[ck_base + lane] = 0.0f;
        Tail_ckpt[ck_base + 32 + lane] = 0.0f;
        Tail_ckpt[ck_base + HEAD_DIM + lane] = 0.0f;
        Tail_ckpt[ck_base + HEAD_DIM + 32 + lane] = 0.0f;
#if HEAD_DIM == 128
        Tail_ckpt[ck_base + 64 + lane] = 0.0f;
        Tail_ckpt[ck_base + 96 + lane] = 0.0f;
        Tail_ckpt[ck_base + HEAD_DIM + 64 + lane] = 0.0f;
        Tail_ckpt[ck_base + HEAD_DIM + 96 + lane] = 0.0f;
#endif
        if (lane == 0) {
            Tail_ckpt[ck_base + 2 * HEAD_DIM + 0] = 0.0f;
            Tail_ckpt[ck_base + 2 * HEAD_DIM + 1] = 0.0f;
            Tail_ckpt[ck_base + 2 * HEAD_DIM + 2] = __int_as_float(0);
            Tail_ckpt[ck_base + 2 * HEAD_DIM + 3] = __int_as_float(0);
        }
    } else {
        const long long obase = idx_c * buf_stride;
        if (t_first_rst == len && c > 0) {
            chunk_pref_buf[obase + lane] = reg_U0;
            chunk_pref_buf[obase + 32 + lane] = reg_U1;
            chunk_pref_buf[obase + HEAD_DIM + lane] = reg_V0;
            chunk_pref_buf[obase + HEAD_DIM + 32 + lane] = reg_V1;
#if HEAD_DIM == 128
            chunk_pref_buf[obase + 64 + lane] = reg_U2;
            chunk_pref_buf[obase + 96 + lane] = reg_U3;
            chunk_pref_buf[obase + HEAD_DIM + 64 + lane] = reg_V2;
            chunk_pref_buf[obase + HEAD_DIM + 96 + lane] = reg_V3;
#endif
            if (lane == 0) {
                chunk_pref_buf[obase + 2 * HEAD_DIM + 0] = cur_m;
                chunk_pref_buf[obase + 2 * HEAD_DIM + 1] = cur_Q;
                chunk_pref_buf[obase + 2 * HEAD_DIM + 2] = __int_as_float(cur_start);
                chunk_pref_buf[obase + 2 * HEAD_DIM + 3] = __int_as_float(cur_len);
                chunk_pref_buf[obase + 2 * HEAD_DIM + 4] = __int_as_float(len);
                chunk_pref_buf[obase + 2 * HEAD_DIM + 5] = __int_as_float(-1);
            }
        } else {
            if (!pref_saved && c > 0 && lane == 0) {
                chunk_pref_buf[obase + 2 * HEAD_DIM + 4] = __int_as_float(t_first_rst);
                chunk_pref_buf[obase + 2 * HEAD_DIM + 5] = __int_as_float(-1);
            }
            chunk_out_buf[obase + lane] = reg_U0;
            chunk_out_buf[obase + 32 + lane] = reg_U1;
            chunk_out_buf[obase + HEAD_DIM + lane] = reg_V0;
            chunk_out_buf[obase + HEAD_DIM + 32 + lane] = reg_V1;
#if HEAD_DIM == 128
            chunk_out_buf[obase + 64 + lane] = reg_U2;
            chunk_out_buf[obase + 96 + lane] = reg_U3;
            chunk_out_buf[obase + HEAD_DIM + 64 + lane] = reg_V2;
            chunk_out_buf[obase + HEAD_DIM + 96 + lane] = reg_V3;
#endif
            if (lane == 0) {
                chunk_out_buf[obase + 2 * HEAD_DIM + 0] = cur_m;
                chunk_out_buf[obase + 2 * HEAD_DIM + 1] = cur_Q;
                chunk_out_buf[obase + 2 * HEAD_DIM + 2] = __int_as_float(cur_start);
                chunk_out_buf[obase + 2 * HEAD_DIM + 3] = __int_as_float(cur_len);
                chunk_out_buf[obase + 2 * HEAD_DIM + 4] = __int_as_float(t_first_rst);
                chunk_out_buf[obase + 2 * HEAD_DIM + 5] = __int_as_float(s_idx_first);
                chunk_out_buf[obase + 2 * HEAD_DIM + 6] = __int_as_float(ovf_age_end);
            }
        }
    }
}

// Kernel 1d: O(1) 并行分块前缀合并 Pass 2（常规头每 (bh, chunk) 1 warp 全并行；溢出负 age 头走精确顺序回退）
extern "C" __global__ __launch_bounds__(128, 4) void slot_scan_fwd_pass2_kernel(
    const void* __restrict__ k_in,
    const void* __restrict__ v_in,
    const int* __restrict__ doc_id,
    const int* __restrict__ frame_id,
    const int* __restrict__ cap_bh,
    const int* __restrict__ chunk_age_in,
    const int* __restrict__ chunk_slots_before,
    unsigned char* __restrict__ b_flags,
    float* __restrict__ w_eff_buf,
    const float* __restrict__ w_sig_buf,
    const float* __restrict__ chunk_pref_buf,
    const float* __restrict__ chunk_out_buf,
    float* __restrict__ K_slot,
    float* __restrict__ V_slot,
    unsigned short* __restrict__ K_slot_bf16,
    unsigned short* __restrict__ V_slot_bf16,
    float* __restrict__ M_slot,
    float* __restrict__ log_M_slot,
    int* __restrict__ slot_starts,
    int* __restrict__ slot_lens,
    int* __restrict__ slot_ends,
    float* __restrict__ slot_disp,
    int* __restrict__ slot_docs,
    int* __restrict__ slot_frames,
    float* __restrict__ Tail_ckpt,
    const int* __restrict__ bh_has_ovf_neg,
    int B,
    int T,
    int H,
    int m_max,
    int n_ckpt,
    int n_chunks,
    int dtype_code
) {
    const int warp_gid = (blockIdx.x << 2) + (threadIdx.x >> 5);
    if (warp_gid >= B * H * n_chunks) return;
    const int bh = warp_gid / n_chunks;
    const int c = warp_gid - bh * n_chunks;
    const int b = bh / H;
    const int h = bh - b * H;
    const int lane = threadIdx.x & 31;
    const int buf_stride = 2 * HEAD_DIM + 8;

    // 溢出负 age 罕见路径：仅 c == 0 的 warp 顺序执行完整头扫描
    if (bh_has_ovf_neg[bh] != 0) {
        if (c != 0) return;
        const int my_cap = cap_bh[bh];
        float u0 = 0.0f, u1 = 0.0f, u2 = 0.0f, u3 = 0.0f;
        float v0 = 0.0f, v1 = 0.0f, v2 = 0.0f, v3 = 0.0f;
        float cur_m = 0.0f, cur_Q = 0.0f;
        int cur_st = 0, cur_ln = 0;
        int ovf_age = 0;

        for (int cc = 0; cc < n_chunks; ++cc) {
            const long long ck_base = ((long long)bh * n_ckpt + cc) * (2 * HEAD_DIM + 4);
            Tail_ckpt[ck_base + lane] = u0;
            Tail_ckpt[ck_base + 32 + lane] = u1;
            Tail_ckpt[ck_base + HEAD_DIM + lane] = v0;
            Tail_ckpt[ck_base + HEAD_DIM + 32 + lane] = v1;
#if HEAD_DIM == 128
            Tail_ckpt[ck_base + 64 + lane] = u2;
            Tail_ckpt[ck_base + 96 + lane] = u3;
            Tail_ckpt[ck_base + HEAD_DIM + 64 + lane] = v2;
            Tail_ckpt[ck_base + HEAD_DIM + 96 + lane] = v3;
#endif
            if (lane == 0) {
                Tail_ckpt[ck_base + 2 * HEAD_DIM + 0] = cur_m;
                Tail_ckpt[ck_base + 2 * HEAD_DIM + 1] = cur_Q;
                Tail_ckpt[ck_base + 2 * HEAD_DIM + 2] = __int_as_float(cur_st);
                Tail_ckpt[ck_base + 2 * HEAD_DIM + 3] = __int_as_float(cur_ln);
            }

            const int t0 = cc * C_SCAN;
            const int len = min(C_SCAN, T - t0);
            const long long idx_c = (long long)bh * n_chunks + cc;
            const long long pbase = idx_c * buf_stride;
            const int sb = chunk_slots_before[idx_c];
            const int age_in_c = chunk_age_in[idx_c];

            if (sb >= my_cap && age_in_c < 0) {
                for (int tt = 0; tt < len; ++tt) {
                    const int t = t0 + tt;
                    const long long bht = (long long)bh * T + t;
                    const unsigned char flg = b_flags[bht];
                    const bool rst = (flg & 2) != 0;
                    const bool afrc = (t > 0) && (ovf_age >= m_max);
                    const bool eff_f = ((flg & 32) != 0) || afrc;
                    const bool b_orig = ((flg & 16) != 0) || afrc;
                    const float weff = w_sig_buf[bht];
                    if (lane == 0) {
                        w_eff_buf[bht] = weff;
                        b_flags[bht] = (unsigned char)((flg & 3) | (eff_f ? 4 : 0) | (b_orig ? 8 : 0) | (flg & 48));
                    }
                    if (rst) {
                        u0 = 0.0f; u1 = 0.0f; v0 = 0.0f; v1 = 0.0f;
#if HEAD_DIM == 128
                        u2 = 0.0f; u3 = 0.0f; v2 = 0.0f; v3 = 0.0f;
#endif
                        cur_m = 0.0f; cur_Q = 0.0f; cur_st = t; cur_ln = 0; ovf_age = 0;
                    }
                    const long long kv_base = (((long long)b * T + t) * H + h) * HEAD_DIM;
                    const float k0 = load_elem(k_in, kv_base + lane, dtype_code);
                    const float k1 = load_elem(k_in, kv_base + 32 + lane, dtype_code);
                    const float vv0 = load_elem(v_in, kv_base + lane, dtype_code);
                    const float vv1 = load_elem(v_in, kv_base + 32 + lane, dtype_code);
                    u0 += weff * k0; u1 += weff * k1;
                    v0 += weff * vv0; v1 += weff * vv1;
                    float k2_part = k0 * k0 + k1 * k1;
#if HEAD_DIM == 128
                    const float k2 = load_elem(k_in, kv_base + 64 + lane, dtype_code);
                    const float k3 = load_elem(k_in, kv_base + 96 + lane, dtype_code);
                    const float vv2 = load_elem(v_in, kv_base + 64 + lane, dtype_code);
                    const float vv3 = load_elem(v_in, kv_base + 96 + lane, dtype_code);
                    u2 += weff * k2; u3 += weff * k3;
                    v2 += weff * vv2; v3 += weff * vv3;
                    k2_part += k2 * k2 + k3 * k3;
#endif
                    const float kn2 = warp_sum_32(k2_part);
                    if (cur_ln == 0) cur_st = t;
                    cur_m += weff;
                    cur_Q += weff * kn2;
                    cur_ln += 1;
                    ovf_age += 1;
                }
                continue;
            }

            const int t_first = (cc == 0) ? 0 : __float_as_int(chunk_pref_buf[pbase + 2 * HEAD_DIM + 4]);
            const int s_first = (cc == 0) ? -1 : __float_as_int(chunk_pref_buf[pbase + 2 * HEAD_DIM + 5]);

            if (cc > 0 && t_first == len) {
                u0 += chunk_pref_buf[pbase + lane];
                u1 += chunk_pref_buf[pbase + 32 + lane];
                v0 += chunk_pref_buf[pbase + HEAD_DIM + lane];
                v1 += chunk_pref_buf[pbase + HEAD_DIM + 32 + lane];
#if HEAD_DIM == 128
                u2 += chunk_pref_buf[pbase + 64 + lane];
                u3 += chunk_pref_buf[pbase + 96 + lane];
                v2 += chunk_pref_buf[pbase + HEAD_DIM + 64 + lane];
                v3 += chunk_pref_buf[pbase + HEAD_DIM + 96 + lane];
#endif
                cur_m += chunk_pref_buf[pbase + 2 * HEAD_DIM + 0];
                cur_Q += chunk_pref_buf[pbase + 2 * HEAD_DIM + 1];
                cur_ln += __float_as_int(chunk_pref_buf[pbase + 2 * HEAD_DIM + 3]);
            } else {
                if (cc > 0 && s_first >= 0) {
                    const float pu0 = u0 + chunk_pref_buf[pbase + lane];
                    const float pu1 = u1 + chunk_pref_buf[pbase + 32 + lane];
                    const float pv0 = v0 + chunk_pref_buf[pbase + HEAD_DIM + lane];
                    const float pv1 = v1 + chunk_pref_buf[pbase + HEAD_DIM + 32 + lane];
                    float pu2 = 0.0f, pu3 = 0.0f, pv2 = 0.0f, pv3 = 0.0f;
#if HEAD_DIM == 128
                    pu2 = u2 + chunk_pref_buf[pbase + 64 + lane];
                    pu3 = u3 + chunk_pref_buf[pbase + 96 + lane];
                    pv2 = v2 + chunk_pref_buf[pbase + HEAD_DIM + 64 + lane];
                    pv3 = v3 + chunk_pref_buf[pbase + HEAD_DIM + 96 + lane];
#endif
                    const float pm = cur_m + chunk_pref_buf[pbase + 2 * HEAD_DIM + 0];
                    const float pQ = cur_Q + chunk_pref_buf[pbase + 2 * HEAD_DIM + 1];
                    const int pln = cur_ln + __float_as_int(chunk_pref_buf[pbase + 2 * HEAD_DIM + 3]);
                    emit_closed_slot_warp(
                        s_first, b, T, cur_st, pln, pm, pQ,
                        pu0, pu1, pu2, pu3, pv0, pv1, pv2, pv3,
                        doc_id, frame_id,
                        K_slot, V_slot, K_slot_bf16, V_slot_bf16, M_slot, log_M_slot,
                        slot_starts, slot_lens, slot_ends, slot_disp, slot_docs, slot_frames,
                        dtype_code
                    );
                }
                u0 = chunk_out_buf[pbase + lane];
                u1 = chunk_out_buf[pbase + 32 + lane];
                v0 = chunk_out_buf[pbase + HEAD_DIM + lane];
                v1 = chunk_out_buf[pbase + HEAD_DIM + 32 + lane];
#if HEAD_DIM == 128
                u2 = chunk_out_buf[pbase + 64 + lane];
                u3 = chunk_out_buf[pbase + 96 + lane];
                v2 = chunk_out_buf[pbase + HEAD_DIM + 64 + lane];
                v3 = chunk_out_buf[pbase + HEAD_DIM + 96 + lane];
#endif
                cur_m = chunk_out_buf[pbase + 2 * HEAD_DIM + 0];
                cur_Q = chunk_out_buf[pbase + 2 * HEAD_DIM + 1];
                cur_st = __float_as_int(chunk_out_buf[pbase + 2 * HEAD_DIM + 2]);
                cur_ln = __float_as_int(chunk_out_buf[pbase + 2 * HEAD_DIM + 3]);
                const int end_ovf = __float_as_int(chunk_out_buf[pbase + 2 * HEAD_DIM + 6]);
                if (end_ovf > 0) ovf_age = end_ovf;
            }
        }
        return;
    }

    // 常规快速全并行路径：向后最多走 ceil(m_max / 64) 步（m_max=64 时 <= 2 步）
    float u0 = 0.0f, u1 = 0.0f, u2 = 0.0f, u3 = 0.0f;
    float v0 = 0.0f, v1 = 0.0f, v2 = 0.0f, v3 = 0.0f;
    float cur_m = 0.0f, cur_Q = 0.0f;
    int cur_st = 0, cur_ln = 0;

    if (c > 0) {
        for (int k = c - 1; k >= 0; --k) {
            const long long kbase = ((long long)bh * n_chunks + k) * buf_stride;
            const int len_k = min(C_SCAN, T - k * C_SCAN);
            const int t_first_k = (k == 0) ? 0 : __float_as_int(chunk_pref_buf[kbase + 2 * HEAD_DIM + 4]);
            if (k == 0 || t_first_k < len_k) {
                u0 += chunk_out_buf[kbase + lane];
                u1 += chunk_out_buf[kbase + 32 + lane];
                v0 += chunk_out_buf[kbase + HEAD_DIM + lane];
                v1 += chunk_out_buf[kbase + HEAD_DIM + 32 + lane];
#if HEAD_DIM == 128
                u2 += chunk_out_buf[kbase + 64 + lane];
                u3 += chunk_out_buf[kbase + 96 + lane];
                v2 += chunk_out_buf[kbase + HEAD_DIM + 64 + lane];
                v3 += chunk_out_buf[kbase + HEAD_DIM + 96 + lane];
#endif
                cur_m += chunk_out_buf[kbase + 2 * HEAD_DIM + 0];
                cur_Q += chunk_out_buf[kbase + 2 * HEAD_DIM + 1];
                cur_st = __float_as_int(chunk_out_buf[kbase + 2 * HEAD_DIM + 2]);
                cur_ln += __float_as_int(chunk_out_buf[kbase + 2 * HEAD_DIM + 3]);
                break;
            } else {
                u0 += chunk_pref_buf[kbase + lane];
                u1 += chunk_pref_buf[kbase + 32 + lane];
                v0 += chunk_pref_buf[kbase + HEAD_DIM + lane];
                v1 += chunk_pref_buf[kbase + HEAD_DIM + 32 + lane];
#if HEAD_DIM == 128
                u2 += chunk_pref_buf[kbase + 64 + lane];
                u3 += chunk_pref_buf[kbase + 96 + lane];
                v2 += chunk_pref_buf[kbase + HEAD_DIM + 64 + lane];
                v3 += chunk_pref_buf[kbase + HEAD_DIM + 96 + lane];
#endif
                cur_m += chunk_pref_buf[kbase + 2 * HEAD_DIM + 0];
                cur_Q += chunk_pref_buf[kbase + 2 * HEAD_DIM + 1];
                cur_ln += __float_as_int(chunk_pref_buf[kbase + 2 * HEAD_DIM + 3]);
            }
        }
    }

    const long long ck_base = ((long long)bh * n_ckpt + c) * (2 * HEAD_DIM + 4);
    Tail_ckpt[ck_base + lane] = u0;
    Tail_ckpt[ck_base + 32 + lane] = u1;
    Tail_ckpt[ck_base + HEAD_DIM + lane] = v0;
    Tail_ckpt[ck_base + HEAD_DIM + 32 + lane] = v1;
#if HEAD_DIM == 128
    Tail_ckpt[ck_base + 64 + lane] = u2;
    Tail_ckpt[ck_base + 96 + lane] = u3;
    Tail_ckpt[ck_base + HEAD_DIM + 64 + lane] = v2;
    Tail_ckpt[ck_base + HEAD_DIM + 96 + lane] = v3;
#endif
    if (lane == 0) {
        Tail_ckpt[ck_base + 2 * HEAD_DIM + 0] = cur_m;
        Tail_ckpt[ck_base + 2 * HEAD_DIM + 1] = cur_Q;
        Tail_ckpt[ck_base + 2 * HEAD_DIM + 2] = __int_as_float(cur_st);
        Tail_ckpt[ck_base + 2 * HEAD_DIM + 3] = __int_as_float(cur_ln);
    }

    if (c > 0) {
        const long long pbase = ((long long)bh * n_chunks + c) * buf_stride;
        const int len_c = min(C_SCAN, T - c * C_SCAN);
        const int t_first = __float_as_int(chunk_pref_buf[pbase + 2 * HEAD_DIM + 4]);
        const int s_first = __float_as_int(chunk_pref_buf[pbase + 2 * HEAD_DIM + 5]);
        if (t_first < len_c && s_first >= 0) {
            const float pu0 = u0 + chunk_pref_buf[pbase + lane];
            const float pu1 = u1 + chunk_pref_buf[pbase + 32 + lane];
            const float pv0 = v0 + chunk_pref_buf[pbase + HEAD_DIM + lane];
            const float pv1 = v1 + chunk_pref_buf[pbase + HEAD_DIM + 32 + lane];
            float pu2 = 0.0f, pu3 = 0.0f, pv2 = 0.0f, pv3 = 0.0f;
#if HEAD_DIM == 128
            pu2 = u2 + chunk_pref_buf[pbase + 64 + lane];
            pu3 = u3 + chunk_pref_buf[pbase + 96 + lane];
            pv2 = v2 + chunk_pref_buf[pbase + HEAD_DIM + 64 + lane];
            pv3 = v3 + chunk_pref_buf[pbase + HEAD_DIM + 96 + lane];
#endif
            const float pm = cur_m + chunk_pref_buf[pbase + 2 * HEAD_DIM + 0];
            const float pQ = cur_Q + chunk_pref_buf[pbase + 2 * HEAD_DIM + 1];
            const int pln = cur_ln + __float_as_int(chunk_pref_buf[pbase + 2 * HEAD_DIM + 3]);
            emit_closed_slot_warp(
                s_first, b, T, cur_st, pln, pm, pQ,
                pu0, pu1, pu2, pu3, pv0, pv1, pv2, pv3,
                doc_id, frame_id,
                K_slot, V_slot, K_slot_bf16, V_slot_bf16, M_slot, log_M_slot,
                slot_starts, slot_lens, slot_ends, slot_disp, slot_docs, slot_frames,
                dtype_code
            );
        }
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

static __device__ __forceinline__ void reconstruct_open_tail_warp_noQ(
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
    int& out_start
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
    out_start = __float_as_int(Tail_ckpt[ck_base + 2 * HEAD_DIM + 2]);

    for (int t = t0; t <= q_pos; ++t) {
        const long long bht = (long long)bh * T + t;
        if ((b_flags[bht] & 3) != 0) {
            u0 = 0.0f; u1 = 0.0f; v0 = 0.0f; v1 = 0.0f;
#if HEAD_DIM == 128
            u2 = 0.0f; u3 = 0.0f; v2 = 0.0f; v3 = 0.0f;
#endif
            out_m = 0.0f;
            out_start = t;
        }
        const float weff = w_eff_buf[bht];
        const long long kv_base = (((long long)b * T + t) * H + h) * HEAD_DIM;
        u0 += weff * load_elem(k_in, kv_base + lane, dtype_code);
        u1 += weff * load_elem(k_in, kv_base + 32 + lane, dtype_code);
        v0 += weff * load_elem(v_in, kv_base + lane, dtype_code);
        v1 += weff * load_elem(v_in, kv_base + 32 + lane, dtype_code);
#if HEAD_DIM == 128
        u2 += weff * load_elem(k_in, kv_base + 64 + lane, dtype_code);
        u3 += weff * load_elem(k_in, kv_base + 96 + lane, dtype_code);
        v2 += weff * load_elem(v_in, kv_base + 64 + lane, dtype_code);
        v3 += weff * load_elem(v_in, kv_base + 96 + lane, dtype_code);
#endif
        out_m += weff;
    }
}

// O(log S) 二分查找辅助（仅在 bh_simple == 1 时使用）
static __device__ __forceinline__ int lower_bound_i32(const int* __restrict__ arr, int lo, int hi, int target) {
    while (lo < hi) {
        const int mid = lo + ((hi - lo) >> 1);
        if (arr[mid] < target) lo = mid + 1;
        else hi = mid;
    }
    return lo;
}

static __device__ __forceinline__ int upper_bound_i32(const int* __restrict__ arr, int lo, int hi, int target) {
    while (lo < hi) {
        const int mid = lo + ((hi - lo) >> 1);
        if (arr[mid] <= target) lo = mid + 1;
        else hi = mid;
    }
    return lo;
}

static __device__ __forceinline__ void compute_vis_range_simple(
    const int* __restrict__ slot_docs,
    const int* __restrict__ slot_ends,
    const int* __restrict__ slot_frames,
    int s_off,
    int s_end,
    int q_doc,
    int q_pos,
    int q_frame,
    int has_frames,
    int& out_lo,
    int& out_hi
) {
    const int d_lo = lower_bound_i32(slot_docs, s_off, s_end, q_doc);
    const int d_hi = upper_bound_i32(slot_docs, d_lo, s_end, q_doc);
    int v_hi = lower_bound_i32(slot_ends, d_lo, d_hi, q_pos);
    if (has_frames && q_frame >= 0) {
        while (v_hi < d_hi && slot_frames[v_hi] == q_frame) {
            v_hi += 1;
        }
    }
    out_lo = d_lo;
    out_hi = v_hi;
}

static __device__ __forceinline__ void topk_insert_sorted(
    signed char* t_sgn,
    float* t_key,
    float* t_lgt,
    int* t_st,
    int* t_ln,
    float* t_dp,
    signed char cand_sgn,
    float cand_key,
    float cand_lgt,
    int cand_st,
    int cand_ln,
    float cand_dp
) {
    int pos = TOP_K;
    #pragma unroll
    for (int r = TOP_K - 1; r >= 0; --r) {
        const signed char rs = t_sgn[r];
        const float rk = t_key[r];
        const int rst = t_st[r];
        bool better = false;
        if (cand_sgn != rs) {
            better = (cand_sgn > rs);
        } else if (cand_sgn > 0) {
            better = (cand_key > rk) || (cand_key == rk && cand_st < rst);
        } else if (cand_sgn < 0) {
            better = (cand_key < rk) || (cand_key == rk && cand_st < rst);
        } else {
            better = (cand_st < rst);
        }
        if (better) pos = r;
    }
    if (pos < TOP_K) {
        #pragma unroll
        for (int r = TOP_K - 1; r > 0; --r) {
            if (r > pos) {
                t_sgn[r] = t_sgn[r - 1];
                t_key[r] = t_key[r - 1];
                t_lgt[r] = t_lgt[r - 1];
                t_st[r] = t_st[r - 1];
                t_ln[r] = t_ln[r - 1];
                t_dp[r] = t_dp[r - 1];
            }
        }
        t_sgn[pos] = cand_sgn;
        t_key[pos] = cand_key;
        t_lgt[pos] = cand_lgt;
        t_st[pos] = cand_st;
        t_ln[pos] = cand_ln;
        t_dp[pos] = cand_dp;
    }
}

// Kernel 2a: 精确 FP32/FP16 单遍 FlashAttention 前向（O(log S) n_vis + 因果截断 + 单遍在线 Top-K）
#define SLOT_TILE 16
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
    const int* __restrict__ bh_flags,
    const float* __restrict__ K_slot,
    const float* __restrict__ V_slot,
    const float* __restrict__ log_M_slot,
    const int* __restrict__ slot_starts,
    const int* __restrict__ slot_lens,
    const int* __restrict__ slot_ends,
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
    __shared__ float sh_logM[SLOT_TILE];
    __shared__ int sh_st[SLOT_TILE];
    __shared__ int sh_ln[SLOT_TILE];
    __shared__ int sh_end[SLOT_TILE];
    __shared__ float sh_dp[SLOT_TILE];
    __shared__ int sh_dc[SLOT_TILE];
    __shared__ int sh_fr[SLOT_TILE];
    __shared__ float sh_log_mult[SLOT_TILE];
    __shared__ signed char sh_mult_sgn[SLOT_TILE];
    __shared__ int sh_task_idx;
    __shared__ int sh_blk_lo;
    __shared__ int sh_blk_hi;

    __shared__ signed char sh_top_sgn[4][TOP_K];
    __shared__ float sh_top_key[4][TOP_K];
    __shared__ float sh_top_lgt[4][TOP_K];
    __shared__ int sh_top_st[4][TOP_K];
    __shared__ int sh_top_ln[4][TOP_K];
    __shared__ float sh_top_dp[4][TOP_K];

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int total_tasks = B * H * n_q_blks;
    const float inv_sqrt_d = rsqrtf((float)HEAD_DIM);

    while (true) {
        if (tid == 0) {
            sh_task_idx = atomicAdd(worklist_cursor, 1);
            sh_blk_lo = 0x7fffffff;
            sh_blk_hi = 0;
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
        const int bflg = bh_flags[bh];
        const bool is_simple = (bflg & 1) != 0;
        const int has_frames = (bflg & 2) ? 1 : 0;
        const int last_closed_end = (n_closed > 0) ? (slot_ends[s_end - 1] + 1) : 0;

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
            const bool tok_closed = (q_pos < last_closed_end);
            include_open = !((q_frame >= 0) && tok_closed);
            if (include_open) {
                reconstruct_open_tail_warp(
                    k_in, v_in, Tail_ckpt, b_flags, w_eff_buf,
                    b, h, bh, T, H, n_ckpt, q_pos, dtype_code,
                    u0, u1, u2, u3, v0, v1, v2, v3, om, oQ, o_start, o_len
                );
            }
        }

        int q_lo = s_off, q_hi = s_end;
        int n_vis = include_open ? 1 : 0;
        if (valid_q) {
            if (is_simple) {
                compute_vis_range_simple(
                    slot_docs, slot_ends, slot_frames,
                    s_off, s_end, q_doc, q_pos, q_frame, has_frames,
                    q_lo, q_hi
                );
                n_vis += (q_hi - q_lo);
            } else {
                int cnt_lane = 0;
                for (int s = lane; s < n_closed; s += 32) {
                    const int gs = s_off + s;
                    const int end_s = slot_ends[gs];
                    const int dc = slot_docs[gs];
                    const int fr = slot_frames[gs];
                    if (dc == q_doc && ((end_s < q_pos) || (q_frame >= 0 && fr == q_frame))) {
                        cnt_lane += 1;
                    }
                }
                n_vis += (int)warp_sum_32((float)cnt_lane);
            }
            if (lane == 0) {
                if (is_simple) {
                    atomicMin(&sh_blk_lo, q_lo - s_off);
                    atomicMax(&sh_blk_hi, q_hi - s_off);
                } else {
                    sh_blk_lo = 0;
                    sh_blk_hi = n_closed;
                }
            }
        }
        __syncthreads();

        const int loop_lo = max(0, sh_blk_lo);
        const int loop_hi = min(n_closed, sh_blk_hi);
        if (valid_q) {
            int lo_d = 0, hi_d = q_pos;
            while (lo_d < hi_d) {
                const int mid = (lo_d + hi_d) >> 1;
                if (doc_id[(long long)b * T + mid] == q_doc) hi_d = mid;
                else lo_d = mid + 1;
            }
            n_vis = max(1, q_pos - lo_d + 1);
        }
        const float scale_ss = (1.0f + ssmax_gamma[h] * logf((float)max(1, n_vis))) * inv_sqrt_d;
        const float eb0 = has_eb0 ? expand_b0[h] : 1.0f;
        const float eb1 = has_eb1 ? expand_b1[h] : 1.0f;

        if (lane < TOP_K) {
            sh_top_sgn[warp][lane] = (signed char)-2;
            sh_top_key[warp][lane] = -1e30f;
            sh_top_lgt[warp][lane] = -1e30f;
            sh_top_st[warp][lane] = 0;
            sh_top_ln[warp][lane] = 0;
            sh_top_dp[warp][lane] = 0.0f;
        }
        __syncwarp();

        float m_max = sink_sigma[h];
        float l_sum = 1.0f;
        float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;

        for (int tile0 = loop_lo; tile0 < loop_hi; tile0 += SLOT_TILE) {
            const int t_cnt = min(SLOT_TILE, loop_hi - tile0);
            for (int idx = tid; idx < t_cnt * HEAD_DIM; idx += 128) {
                const int sl = idx / HEAD_DIM;
                const int d = idx - sl * HEAD_DIM;
                const long long g_idx = (long long)(s_off + tile0 + sl) * HEAD_DIM + d;
                sh_K[sl][d] = K_slot[g_idx];
                sh_V[sl][d] = V_slot[g_idx];
            }
            if (tid < t_cnt) {
                const int gs = s_off + tile0 + tid;
                sh_logM[tid] = log_M_slot[gs];
                sh_st[tid] = slot_starts[gs];
                sh_ln[tid] = slot_lens[gs];
                sh_end[tid] = slot_ends[gs];
                const float dp = slot_disp[gs];
                sh_dp[tid] = dp;
                sh_dc[tid] = slot_docs[gs];
                sh_fr[tid] = slot_frames[gs];
                const float mult = softplus_f32(eb0 + eb1 * dp);
                const signed char msgn = (mult > 0.0f) ? (signed char)1 : (signed char)0;
                sh_mult_sgn[tid] = msgn;
                sh_log_mult[tid] = (msgn != 0) ? (logf(mult) - logf((float)max(1, sh_ln[tid]))) : -logf((float)max(1, sh_ln[tid]));
            }
            __syncthreads();

            if (valid_q) {
                for (int sl = 0; sl < t_cnt; ++sl) {
                    const int gs = s_off + tile0 + sl;
                    const bool vis = is_simple
                        ? (gs >= q_lo && gs < q_hi)
                        : (sh_dc[sl] == q_doc && ((sh_end[sl] < q_pos) || (q_frame >= 0 && sh_fr[sl] == q_frame)));
                    if (vis) {
                        float dot = q0 * sh_K[sl][lane] + q1 * sh_K[sl][32 + lane];
#if HEAD_DIM == 128
                        dot += q2 * sh_K[sl][64 + lane] + q3 * sh_K[sl][96 + lane];
#endif
                        dot = warp_sum_32(dot);
                        const float lgt = scale_ss * dot + sh_logM[sl];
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
                        if (lane == 0 && sh_ln[sl] >= 2) {
                            topk_insert_sorted(
                                sh_top_sgn[warp], sh_top_key[warp], sh_top_lgt[warp],
                                sh_top_st[warp], sh_top_ln[warp], sh_top_dp[warp],
                                sh_mult_sgn[sl], lgt + sh_log_mult[sl], lgt,
                                sh_st[sl], sh_ln[sl], sh_dp[sl]
                            );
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
            if (lane == 0 && o_len >= 2) {
                const float mult_o = softplus_f32(eb0 + eb1 * open_disp);
                const signed char sgn_o = (mult_o > 0.0f) ? (signed char)1 : (signed char)0;
                const float key_o = lgt_open + ((sgn_o != 0) ? logf(mult_o) : 0.0f) - logf((float)max(1, o_len));
                topk_insert_sorted(
                    sh_top_sgn[warp], sh_top_key[warp], sh_top_lgt[warp],
                    sh_top_st[warp], sh_top_ln[warp], sh_top_dp[warp],
                    sgn_o, key_o, lgt_open, o_start, o_len, open_disp
                );
            }
        }
        __syncwarp();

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
            if (lane < TOP_K) {
                const long long top_off = bqh * TOP_K + lane;
                const int tln = sh_top_ln[warp][lane];
                top_slot_starts[top_off] = sh_top_st[warp][lane];
                top_slot_lens[top_off] = tln;
                top_slot_alpha[top_off] = (valid_q && tln >= 2) ? expf(sh_top_lgt[warp][lane] - lse) : 0.0f;
                top_slot_disp[top_off] = sh_top_dp[warp][lane];
            }
        }
        __syncthreads();
    }
}

#if HEAD_DIM == 64
// Kernel 2b: 原生 BF16 Tensor Core mma.sync.aligned.m16n8k16 持久化 FlashAttention 前向
// dh=64: BQ=64, BS=32, 128 thr (4 warps x 16 rows x 64 cols -> 32 acc regs)
// dh=128: BQ=64, BS=16, 256 thr (2-warp col-split: 4 pairs x 16 rows x 64 cols -> 32 acc regs, SMEM ~41KB)
#if HEAD_DIM == 64
#define TC_FWD_BQ 64
#define TC_FWD_BS 32
#define TC_FWD_THREADS 128
#define TC_FWD_MIN_BLK 4
#else
#define TC_FWD_BQ 64
#define TC_FWD_BS 16
#define TC_FWD_THREADS 256
#define TC_FWD_MIN_BLK 2
#endif

extern "C" __global__ __launch_bounds__(TC_FWD_THREADS, TC_FWD_MIN_BLK) void slot_attn_fwd_bf16_tc_kernel(
    const unsigned short* __restrict__ q_in,
    const unsigned short* __restrict__ k_in,
    const unsigned short* __restrict__ v_in,
    const int* __restrict__ query_indices,
    const int* __restrict__ doc_id,
    const int* __restrict__ frame_id,
    const float* __restrict__ sink_sigma,
    const float* __restrict__ ssmax_gamma,
    const float* __restrict__ expand_b0,
    const float* __restrict__ expand_b1,
    const int* __restrict__ head_offs,
    const int* __restrict__ bh_flags,
    const unsigned short* __restrict__ K_slot_bf16,
    const unsigned short* __restrict__ V_slot_bf16,
    const float* __restrict__ log_M_slot,
    const int* __restrict__ slot_starts,
    const int* __restrict__ slot_lens,
    const int* __restrict__ slot_ends,
    const float* __restrict__ slot_disp,
    const int* __restrict__ slot_docs,
    const int* __restrict__ slot_frames,
    const float* __restrict__ Tail_ckpt,
    const unsigned char* __restrict__ b_flags,
    const float* __restrict__ w_eff_buf,
    const int* __restrict__ sorted_bh_list,
    int* __restrict__ worklist_cursor,
    unsigned short* __restrict__ out,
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
    int has_eb1
) {
    __shared__ __align__(16) unsigned short sh_Q[TC_FWD_BQ * HEAD_DIM];
    __shared__ union {
        uint4 _align16;
        unsigned short sh_K[TC_FWD_BS * HEAD_DIM];
        float sh_row_open[TC_FWD_THREADS >> 5][HEAD_DIM];
    } sh_k_open;
    __shared__ __align__(16) unsigned short sh_V[TC_FWD_BS * HEAD_DIM];
#if HEAD_DIM == 128
    __shared__ float sh_S_part[TC_FWD_THREADS >> 5][8][32];
#endif

    __shared__ int sh_q_pos[TC_FWD_BQ];
    __shared__ int sh_q_doc[TC_FWD_BQ];
    __shared__ int sh_q_frm[TC_FWD_BQ];
    __shared__ int sh_q_lo[TC_FWD_BQ];
    __shared__ int sh_q_hi[TC_FWD_BQ];
    __shared__ float sh_q_ss[TC_FWD_BQ];
    __shared__ int sh_q_nvis[TC_FWD_BQ];
    __shared__ unsigned char sh_q_valid[TC_FWD_BQ];
    __shared__ unsigned char sh_q_inc_open[TC_FWD_BQ];

    __shared__ float sh_logM[TC_FWD_BS];
#if !(HEAD_DIM == 64 && TOP_K == 4)
    __shared__ int sh_st[TC_FWD_BS];
    __shared__ float sh_dp[TC_FWD_BS];
#endif
    __shared__ int sh_ln[TC_FWD_BS];
    __shared__ int sh_end[TC_FWD_BS];
    __shared__ int sh_dc[TC_FWD_BS];
    __shared__ int sh_fr[TC_FWD_BS];
    __shared__ float sh_log_mult[TC_FWD_BS];
    __shared__ signed char sh_mult_sgn[TC_FWD_BS];

    __shared__ signed char sh_top_sgn[TC_FWD_BQ][TOP_K];
    __shared__ float sh_top_key[TC_FWD_BQ][TOP_K];
    __shared__ float sh_top_lgt[TC_FWD_BQ][TOP_K];
    __shared__ int sh_top_st[TC_FWD_BQ][TOP_K];
    __shared__ int sh_top_ln[TC_FWD_BQ][TOP_K];
    __shared__ float sh_top_dp[TC_FWD_BQ][TOP_K];

    __shared__ int sh_task_idx;
    __shared__ int sh_blk_lo;
    __shared__ int sh_blk_hi;

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int gid = lane >> 2;
    const int t4 = lane & 3;
    const int total_tasks = B * H * n_q_blks;
    const float inv_sqrt_d = rsqrtf((float)HEAD_DIM);

    const int r_a = lane & 15;
    const int c_a = (lane >> 4) * 8;
    const int r_b = (lane & 7) + ((lane >> 4) * 8);
    const int c_b = ((lane >> 3) & 1) * 8;
    const int r_v = lane & 15;
    const int blk_v = (lane >> 4) * 8;

#if HEAD_DIM == 64
    const int qw_base = warp * 16;
    const int d_off = 0;
    const bool is_owner = true;
#else
    const int pair = warp >> 1;
    const int half = warp & 1;
    const int qw_base = pair * 16;
    const int d_off = half * 64;
    const bool is_owner = (half == 0);
#endif
    const int rowA = qw_base + gid;
    const int rowB = qw_base + gid + 8;

    const bool q_aligned = ((((unsigned long long)q_in) & 15ULL) == 0ULL);
    const bool kv_aligned = ((((unsigned long long)K_slot_bf16) & 15ULL) == 0ULL) && ((((unsigned long long)V_slot_bf16) & 15ULL) == 0ULL);

    while (true) {
        if (tid == 0) {
            sh_task_idx = atomicAdd(worklist_cursor, 1);
            sh_blk_lo = 0x7fffffff;
            sh_blk_hi = 0;
        }
        __syncthreads();
        const int widx = sh_task_idx;
        if (widx >= total_tasks) break;

        const int rank_bh = widx / n_q_blks;
        const int q_blk = widx - rank_bh * n_q_blks;
        const int bh = sorted_bh_list[rank_bh];
        const int b = bh / H;
        const int h = bh - b * H;
        const int iq_base = q_blk * TC_FWD_BQ;

        const int s_off = head_offs[bh];
        const int s_end = head_offs[bh + 1];
        const int n_closed = s_end - s_off;
        const int bflg = bh_flags[bh];
        const bool is_simple = (bflg & 1) != 0;
        const int has_frames = (bflg & 2) ? 1 : 0;
        const int last_closed_end = (n_closed > 0) ? (slot_ends[s_end - 1] + 1) : 0;
        const float sink_h_l2 = sink_sigma[h] * LOG2E;
        const float gamma_h = ssmax_gamma[h];
        const float eb0 = has_eb0 ? expand_b0[h] : 1.0f;
        const float eb1 = has_eb1 ? expand_b1[h] : 1.0f;

        if (tid < TC_FWD_BQ) {
            const int iq = iq_base + tid;
            bool vq = (iq < T_q);
            int qp = -1;
            if (vq) {
                qp = has_qidx ? query_indices[(long long)b * T_q + iq] : iq;
                if (qp < 0 || qp >= T) vq = false;
            }
            sh_q_valid[tid] = vq ? (unsigned char)1 : (unsigned char)0;
            sh_q_pos[tid] = qp;
            const int qd = vq ? doc_id[(long long)b * T + qp] : -1;
            const int qf = vq ? frame_id[(long long)b * T + qp] : -1;
            sh_q_doc[tid] = qd;
            sh_q_frm[tid] = qf;
            const bool inc_o = vq && !((qf >= 0) && (qp < last_closed_end));
            sh_q_inc_open[tid] = inc_o ? (unsigned char)1 : (unsigned char)0;

            int q_lo = s_off, q_hi = s_end;
            int n_vis = inc_o ? 1 : 0;
            if (vq) {
                if (is_simple) {
                    compute_vis_range_simple(
                        slot_docs, slot_ends, slot_frames,
                        s_off, s_end, qd, qp, qf, has_frames,
                        q_lo, q_hi
                    );
                    n_vis += (q_hi - q_lo);
                } else {
                    for (int gs = s_off; gs < s_end; ++gs) {
                        if (slot_docs[gs] == qd && ((slot_ends[gs] < qp) || (qf >= 0 && slot_frames[gs] == qf))) {
                            n_vis += 1;
                        }
                    }
                }
                if (is_simple) {
                    atomicMin(&sh_blk_lo, q_lo - s_off);
                    atomicMax(&sh_blk_hi, q_hi - s_off);
                } else {
                    sh_blk_lo = 0;
                    sh_blk_hi = n_closed;
                }
            }
            if (vq) {
                int lo_d = 0, hi_d = qp;
                while (lo_d < hi_d) {
                    const int mid = (lo_d + hi_d) >> 1;
                    if (doc_id[(long long)b * T + mid] == qd) hi_d = mid;
                    else lo_d = mid + 1;
                }
                n_vis = max(1, qp - lo_d + 1);
            }
            sh_q_lo[tid] = q_lo;
            sh_q_hi[tid] = q_hi;
            sh_q_nvis[tid] = n_vis;
            sh_q_ss[tid] = (1.0f + gamma_h * logf((float)max(1, n_vis))) * inv_sqrt_d;
        }
        for (int idx = tid; idx < TC_FWD_BQ * TOP_K; idx += TC_FWD_THREADS) {
            const int qr = idx / TOP_K;
            const int rk = idx - qr * TOP_K;
            sh_top_sgn[qr][rk] = (signed char)-2;
            sh_top_key[qr][rk] = -1e30f;
            sh_top_lgt[qr][rk] = -1e30f;
            sh_top_st[qr][rk] = 0;
            sh_top_ln[qr][rk] = 0;
            sh_top_dp[qr][rk] = 0.0f;
        }
        __syncthreads();

        const int vecs_per_row = HEAD_DIM >> 3;
        for (int idx = tid; idx < TC_FWD_BQ * vecs_per_row; idx += TC_FWD_THREADS) {
            const int r = idx / vecs_per_row;
            const int c = (idx - r * vecs_per_row) * 8;
            unsigned short* dst = &sh_Q[swz_d_off(r, c)];
            if (sh_q_valid[r]) {
                const long long q_off = (((long long)b * T_q + (iq_base + r)) * H + h) * HEAD_DIM + c;
                if (q_aligned) {
                    *reinterpret_cast<uint4*>(dst) = *reinterpret_cast<const uint4*>(q_in + q_off);
                } else {
                    #pragma unroll
                    for (int j = 0; j < 8; ++j) dst[j] = q_in[q_off + j];
                }
            } else {
                *reinterpret_cast<uint4*>(dst) = make_uint4(0u, 0u, 0u, 0u);
            }
        }
        __syncthreads();

        const int loop_lo = max(0, sh_blk_lo);
        const int loop_hi = min(n_closed, sh_blk_hi);
        const bool valA = (sh_q_valid[rowA] != 0);
        const bool valB = (sh_q_valid[rowB] != 0);
        const float ssA_l2 = sh_q_ss[rowA] * LOG2E;
        const float ssB_l2 = sh_q_ss[rowB] * LOG2E;

        float mA = sink_h_l2, lA = 1.0f;
        float mB = sink_h_l2, lB = 1.0f;
#if HEAD_DIM == 64 && TOP_K == 4
        // 4-lane 分布式寄存器 Top-4：lane t4 持有 rank t4 (降序)，零 SMEM 移位与 __syncwarp()！
        float tA_key = -1e30f, tA_lgt = -1e30f;
        int tA_gs_s = 0; // (sgn + 2) << 29 | (gs + 1); gs == -1 => empty (gs orders identically to slot_starts!)
        float tB_key = -1e30f, tB_lgt = -1e30f;
        int tB_gs_s = 0;
        auto ranks_ahead_r = [](int cs, float ck, int cgs, int rs, float rk, int rgs) -> bool {
            if (cs != rs) return cs > rs;
            if (cs > 0) return (ck > rk) || (ck == rk && cgs < rgs);
            if (cs < 0) return (ck < rk) || (ck == rk && cgs < rgs);
            return cgs < rgs;
        };
        auto warp_topk4_push = [&](float& my_k, float& my_l, int& my_gs_s,
                                   bool cand_v, int c_s, float c_k, float c_l, int c_gs) {
            const int row_base = gid * 4;
            const int r3_gs_s = __shfl_sync(0xffffffffu, my_gs_s, row_base + 3);
            const float r3_k = __shfl_sync(0xffffffffu, my_k, row_base + 3);
            const int r3_s = (int)((unsigned int)r3_gs_s >> 29) - 2;
            const int r3_gs = (r3_gs_s & 0x1FFFFFFF) - 1;
            const bool b_me = cand_v && ranks_ahead_r(c_s, c_k, c_gs, r3_s, r3_k, r3_gs);
            const unsigned int bm = __ballot_sync(0xffffffffu, b_me);
            if (bm == 0u) return;
            #pragma unroll
            for (int t = 0; t < 4; ++t) {
                if ((bm & (0x11111111u << t)) == 0u) continue;
                const int src = row_base + t;
                const int bs = __shfl_sync(0xffffffffu, c_s, src);
                const float bk = __shfl_sync(0xffffffffu, c_k, src);
                const float bl = __shfl_sync(0xffffffffu, c_l, src);
                const int bgs = __shfl_sync(0xffffffffu, c_gs, src);
                const int bgs_s = ((bs + 2) << 29) | (bgs + 1);
                const int my_s = (int)((unsigned int)my_gs_s >> 29) - 2;
                const int my_gs = (my_gs_s & 0x1FFFFFFF) - 1;
                const bool active_row = ((bm >> src) & 1u) != 0u;
                const bool take = active_row && ranks_ahead_r(bs, bk, bgs, my_s, my_k, my_gs);
                const bool pt_raw = __shfl_up_sync(0xffffffffu, take, 1);
                const float p_k = __shfl_up_sync(0xffffffffu, my_k, 1);
                const float p_l = __shfl_up_sync(0xffffffffu, my_l, 1);
                const int p_gs_s = __shfl_up_sync(0xffffffffu, my_gs_s, 1);
                if (t4 > 0 && pt_raw) {
                    my_k = p_k; my_l = p_l; my_gs_s = p_gs_s;
                } else if (take) {
                    my_k = bk; my_l = bl; my_gs_s = bgs_s;
                }
            }
        };
#else
        signed char cut_sgnA = (signed char)-2, cut_sgnB = (signed char)-2;
        float cut_keyA = -1e30f, cut_keyB = -1e30f;
        int cut_stA = 0, cut_stB = 0;
#endif

        float o0=0,o1=0,o2=0,o3=0, o4=0,o5=0,o6=0,o7=0;
        float o8=0,o9=0,o10=0,o11=0, o12=0,o13=0,o14=0,o15=0;
        float o16=0,o17=0,o18=0,o19=0, o20=0,o21=0,o22=0,o23=0;
        float o24=0,o25=0,o26=0,o27=0, o28=0,o29=0,o30=0,o31=0;

        auto beats_cut = [](signed char cs, float ck, int cst, signed char rs, float rk, int rst) {
            if (cs != rs) return cs > rs;
            if (cs > 0) return (ck > rk) || (ck == rk && cst <= rst);
            if (cs < 0) return (ck < rk) || (ck == rk && cst <= rst);
            return cst <= rst;
        };

        for (int tile0 = loop_lo; tile0 < loop_hi; tile0 += TC_FWD_BS) {
            const int t_cnt = min(TC_FWD_BS, loop_hi - tile0);
            for (int idx = tid; idx < TC_FWD_BS * vecs_per_row; idx += TC_FWD_THREADS) {
                const int r = idx / vecs_per_row;
                const int c = (idx - r * vecs_per_row) * 8;
                unsigned short* dstK = &sh_k_open.sh_K[swz_d_off(r, c)];
                unsigned short* dstV = &sh_V[swz_d_off(r, c)];
                if (r < t_cnt) {
                    const long long g_off = (long long)(s_off + tile0 + r) * HEAD_DIM + c;
                    if (kv_aligned) {
                        *reinterpret_cast<uint4*>(dstK) = *reinterpret_cast<const uint4*>(K_slot_bf16 + g_off);
                        *reinterpret_cast<uint4*>(dstV) = *reinterpret_cast<const uint4*>(V_slot_bf16 + g_off);
                    } else {
                        #pragma unroll
                        for (int j = 0; j < 8; ++j) {
                            dstK[j] = K_slot_bf16[g_off + j];
                            dstV[j] = V_slot_bf16[g_off + j];
                        }
                    }
                } else {
                    *reinterpret_cast<uint4*>(dstK) = make_uint4(0u, 0u, 0u, 0u);
                    *reinterpret_cast<uint4*>(dstV) = make_uint4(0u, 0u, 0u, 0u);
                }
            }
            if (tid < t_cnt) {
                const int gs = s_off + tile0 + tid;
                sh_logM[tid] = log_M_slot[gs];
#if !(HEAD_DIM == 64 && TOP_K == 4)
                sh_st[tid] = slot_starts[gs];
#endif
                sh_ln[tid] = slot_lens[gs];
                sh_end[tid] = slot_ends[gs];
                const float dp = slot_disp[gs];
#if !(HEAD_DIM == 64 && TOP_K == 4)
                sh_dp[tid] = dp;
#endif
                sh_dc[tid] = slot_docs[gs];
                sh_fr[tid] = slot_frames[gs];
                const float mult = softplus_f32(eb0 + eb1 * dp);
                const signed char msgn = (mult > 0.0f) ? (signed char)1 : (signed char)0;
                sh_mult_sgn[tid] = msgn;
                sh_log_mult[tid] = (msgn != 0) ? (logf(mult) - logf((float)max(1, sh_ln[tid]))) : -logf((float)max(1, sh_ln[tid]));
            }
            __syncthreads();

#if HEAD_DIM == 64
            #pragma unroll 1
            for (int sb = 0; sb < TC_FWD_BS; sb += 16) {
                if (sb >= t_cnt) break;
                const int sub_cnt = min(16, t_cnt - sb);
                float s0=0,s1=0,s2=0,s3=0, s4=0,s5=0,s6=0,s7=0;
                #pragma unroll
                for (int k = 0; k < 64; k += 16) {
                    unsigned int qa0, qa1, qa2, qa3, kb0, kb1, kb2, kb3;
                    ldmatrix_x4(qa0, qa1, qa2, qa3, smem_u32(&sh_Q[swz_d_off(qw_base + r_a, k + c_a)]));
                    ldmatrix_x4(kb0, kb1, kb2, kb3, smem_u32(&sh_k_open.sh_K[swz_d_off(sb + r_b, k + c_b)]));
                    mma_m16n8k16_bf16(s0,s1,s2,s3, qa0,qa1,qa2,qa3, kb0,kb1, s0,s1,s2,s3);
                    mma_m16n8k16_bf16(s4,s5,s6,s7, qa0,qa1,qa2,qa3, kb2,kb3, s4,s5,s6,s7);
                }
#else
            {
                const int sb = 0;
                const int sub_cnt = t_cnt;
                float s0=0,s1=0,s2=0,s3=0, s4=0,s5=0,s6=0,s7=0;
                #pragma unroll
                for (int k = 0; k < 64; k += 16) {
                    unsigned int qa0, qa1, qa2, qa3, kb0, kb1, kb2, kb3;
                    ldmatrix_x4(qa0, qa1, qa2, qa3, smem_u32(&sh_Q[swz_d_off(qw_base + r_a, d_off + k + c_a)]));
                    ldmatrix_x4(kb0, kb1, kb2, kb3, smem_u32(&sh_k_open.sh_K[swz_d_off(r_b, d_off + k + c_b)]));
                    mma_m16n8k16_bf16(s0,s1,s2,s3, qa0,qa1,qa2,qa3, kb0,kb1, s0,s1,s2,s3);
                    mma_m16n8k16_bf16(s4,s5,s6,s7, qa0,qa1,qa2,qa3, kb2,kb3, s4,s5,s6,s7);
                }
                sh_S_part[warp][0][lane] = s0; sh_S_part[warp][1][lane] = s1;
                sh_S_part[warp][2][lane] = s2; sh_S_part[warp][3][lane] = s3;
                sh_S_part[warp][4][lane] = s4; sh_S_part[warp][5][lane] = s5;
                sh_S_part[warp][6][lane] = s6; sh_S_part[warp][7][lane] = s7;
                __syncthreads();
                const int peer = warp ^ 1;
                s0 += sh_S_part[peer][0][lane]; s1 += sh_S_part[peer][1][lane];
                s2 += sh_S_part[peer][2][lane]; s3 += sh_S_part[peer][3][lane];
                s4 += sh_S_part[peer][4][lane]; s5 += sh_S_part[peer][5][lane];
                s6 += sh_S_part[peer][6][lane]; s7 += sh_S_part[peer][7][lane];
#endif
                const int sl0 = sb + 2 * t4;
                const int sl1 = sb + 2 * t4 + 1;
                const int sl2 = sb + 8 + 2 * t4;
                const int sl3 = sb + 8 + 2 * t4 + 1;
                const int g_base = s_off + tile0;

                const bool vA0 = valA && ((sl0 - sb) < sub_cnt) && (is_simple ? (g_base + sl0 >= sh_q_lo[rowA] && g_base + sl0 < sh_q_hi[rowA]) : (sh_dc[sl0] == sh_q_doc[rowA] && ((sh_end[sl0] < sh_q_pos[rowA]) || (sh_q_frm[rowA] >= 0 && sh_fr[sl0] == sh_q_frm[rowA]))));
                const bool vA1 = valA && ((sl1 - sb) < sub_cnt) && (is_simple ? (g_base + sl1 >= sh_q_lo[rowA] && g_base + sl1 < sh_q_hi[rowA]) : (sh_dc[sl1] == sh_q_doc[rowA] && ((sh_end[sl1] < sh_q_pos[rowA]) || (sh_q_frm[rowA] >= 0 && sh_fr[sl1] == sh_q_frm[rowA]))));
                const bool vA2 = valA && ((sl2 - sb) < sub_cnt) && (is_simple ? (g_base + sl2 >= sh_q_lo[rowA] && g_base + sl2 < sh_q_hi[rowA]) : (sh_dc[sl2] == sh_q_doc[rowA] && ((sh_end[sl2] < sh_q_pos[rowA]) || (sh_q_frm[rowA] >= 0 && sh_fr[sl2] == sh_q_frm[rowA]))));
                const bool vA3 = valA && ((sl3 - sb) < sub_cnt) && (is_simple ? (g_base + sl3 >= sh_q_lo[rowA] && g_base + sl3 < sh_q_hi[rowA]) : (sh_dc[sl3] == sh_q_doc[rowA] && ((sh_end[sl3] < sh_q_pos[rowA]) || (sh_q_frm[rowA] >= 0 && sh_fr[sl3] == sh_q_frm[rowA]))));

                const bool vB0 = valB && ((sl0 - sb) < sub_cnt) && (is_simple ? (g_base + sl0 >= sh_q_lo[rowB] && g_base + sl0 < sh_q_hi[rowB]) : (sh_dc[sl0] == sh_q_doc[rowB] && ((sh_end[sl0] < sh_q_pos[rowB]) || (sh_q_frm[rowB] >= 0 && sh_fr[sl0] == sh_q_frm[rowB]))));
                const bool vB1 = valB && ((sl1 - sb) < sub_cnt) && (is_simple ? (g_base + sl1 >= sh_q_lo[rowB] && g_base + sl1 < sh_q_hi[rowB]) : (sh_dc[sl1] == sh_q_doc[rowB] && ((sh_end[sl1] < sh_q_pos[rowB]) || (sh_q_frm[rowB] >= 0 && sh_fr[sl1] == sh_q_frm[rowB]))));
                const bool vB2 = valB && ((sl2 - sb) < sub_cnt) && (is_simple ? (g_base + sl2 >= sh_q_lo[rowB] && g_base + sl2 < sh_q_hi[rowB]) : (sh_dc[sl2] == sh_q_doc[rowB] && ((sh_end[sl2] < sh_q_pos[rowB]) || (sh_q_frm[rowB] >= 0 && sh_fr[sl2] == sh_q_frm[rowB]))));
                const bool vB3 = valB && ((sl3 - sb) < sub_cnt) && (is_simple ? (g_base + sl3 >= sh_q_lo[rowB] && g_base + sl3 < sh_q_hi[rowB]) : (sh_dc[sl3] == sh_q_doc[rowB] && ((sh_end[sl3] < sh_q_pos[rowB]) || (sh_q_frm[rowB] >= 0 && sh_fr[sl3] == sh_q_frm[rowB]))));

                const float lA0 = vA0 ? (ssA_l2 * s0 + sh_logM[sl0] * LOG2E) : -1e38f;
                const float lA1 = vA1 ? (ssA_l2 * s1 + sh_logM[sl1] * LOG2E) : -1e38f;
                const float lA2 = vA2 ? (ssA_l2 * s4 + sh_logM[sl2] * LOG2E) : -1e38f;
                const float lA3 = vA3 ? (ssA_l2 * s5 + sh_logM[sl3] * LOG2E) : -1e38f;

                const float lB0 = vB0 ? (ssB_l2 * s2 + sh_logM[sl0] * LOG2E) : -1e38f;
                const float lB1 = vB1 ? (ssB_l2 * s3 + sh_logM[sl1] * LOG2E) : -1e38f;
                const float lB2 = vB2 ? (ssB_l2 * s6 + sh_logM[sl2] * LOG2E) : -1e38f;
                const float lB3 = vB3 ? (ssB_l2 * s7 + sh_logM[sl3] * LOG2E) : -1e38f;

                // Top-K check before P@V so lA/lB/vA/vB die early
                if (is_owner) {
#if HEAD_DIM == 64 && TOP_K == 4
                    warp_topk4_push(tA_key, tA_lgt, tA_gs_s, vA0 && sh_ln[sl0] >= 2, (int)sh_mult_sgn[sl0], lA0 * LN2 + sh_log_mult[sl0], lA0 * LN2, g_base + sl0);
                    warp_topk4_push(tA_key, tA_lgt, tA_gs_s, vA1 && sh_ln[sl1] >= 2, (int)sh_mult_sgn[sl1], lA1 * LN2 + sh_log_mult[sl1], lA1 * LN2, g_base + sl1);
                    warp_topk4_push(tA_key, tA_lgt, tA_gs_s, vA2 && sh_ln[sl2] >= 2, (int)sh_mult_sgn[sl2], lA2 * LN2 + sh_log_mult[sl2], lA2 * LN2, g_base + sl2);
                    warp_topk4_push(tA_key, tA_lgt, tA_gs_s, vA3 && sh_ln[sl3] >= 2, (int)sh_mult_sgn[sl3], lA3 * LN2 + sh_log_mult[sl3], lA3 * LN2, g_base + sl3);

                    warp_topk4_push(tB_key, tB_lgt, tB_gs_s, vB0 && sh_ln[sl0] >= 2, (int)sh_mult_sgn[sl0], lB0 * LN2 + sh_log_mult[sl0], lB0 * LN2, g_base + sl0);
                    warp_topk4_push(tB_key, tB_lgt, tB_gs_s, vB1 && sh_ln[sl1] >= 2, (int)sh_mult_sgn[sl1], lB1 * LN2 + sh_log_mult[sl1], lB1 * LN2, g_base + sl1);
                    warp_topk4_push(tB_key, tB_lgt, tB_gs_s, vB2 && sh_ln[sl2] >= 2, (int)sh_mult_sgn[sl2], lB2 * LN2 + sh_log_mult[sl2], lB2 * LN2, g_base + sl2);
                    warp_topk4_push(tB_key, tB_lgt, tB_gs_s, vB3 && sh_ln[sl3] >= 2, (int)sh_mult_sgn[sl3], lB3 * LN2 + sh_log_mult[sl3], lB3 * LN2, g_base + sl3);
#else
                    const bool beatA =
                        (vA0 && sh_ln[sl0] >= 2 && beats_cut(sh_mult_sgn[sl0], lA0 * LN2 + sh_log_mult[sl0], sh_st[sl0], cut_sgnA, cut_keyA, cut_stA)) ||
                        (vA1 && sh_ln[sl1] >= 2 && beats_cut(sh_mult_sgn[sl1], lA1 * LN2 + sh_log_mult[sl1], sh_st[sl1], cut_sgnA, cut_keyA, cut_stA)) ||
                        (vA2 && sh_ln[sl2] >= 2 && beats_cut(sh_mult_sgn[sl2], lA2 * LN2 + sh_log_mult[sl2], sh_st[sl2], cut_sgnA, cut_keyA, cut_stA)) ||
                        (vA3 && sh_ln[sl3] >= 2 && beats_cut(sh_mult_sgn[sl3], lA3 * LN2 + sh_log_mult[sl3], sh_st[sl3], cut_sgnA, cut_keyA, cut_stA));
                    if (__ballot_sync(0xffffffffu, beatA) != 0u) {
                        for (int t = 0; t < 4; ++t) {
                            if (t4 == t && beatA) {
                                if (vA0 && sh_ln[sl0] >= 2) topk_insert_sorted(sh_top_sgn[rowA], sh_top_key[rowA], sh_top_lgt[rowA], sh_top_st[rowA], sh_top_ln[rowA], sh_top_dp[rowA], sh_mult_sgn[sl0], lA0 * LN2 + sh_log_mult[sl0], lA0 * LN2, sh_st[sl0], sh_ln[sl0], sh_dp[sl0]);
                                if (vA1 && sh_ln[sl1] >= 2) topk_insert_sorted(sh_top_sgn[rowA], sh_top_key[rowA], sh_top_lgt[rowA], sh_top_st[rowA], sh_top_ln[rowA], sh_top_dp[rowA], sh_mult_sgn[sl1], lA1 * LN2 + sh_log_mult[sl1], lA1 * LN2, sh_st[sl1], sh_ln[sl1], sh_dp[sl1]);
                                if (vA2 && sh_ln[sl2] >= 2) topk_insert_sorted(sh_top_sgn[rowA], sh_top_key[rowA], sh_top_lgt[rowA], sh_top_st[rowA], sh_top_ln[rowA], sh_top_dp[rowA], sh_mult_sgn[sl2], lA2 * LN2 + sh_log_mult[sl2], lA2 * LN2, sh_st[sl2], sh_ln[sl2], sh_dp[sl2]);
                                if (vA3 && sh_ln[sl3] >= 2) topk_insert_sorted(sh_top_sgn[rowA], sh_top_key[rowA], sh_top_lgt[rowA], sh_top_st[rowA], sh_top_ln[rowA], sh_top_dp[rowA], sh_mult_sgn[sl3], lA3 * LN2 + sh_log_mult[sl3], lA3 * LN2, sh_st[sl3], sh_ln[sl3], sh_dp[sl3]);
                            }
                            __syncwarp();
                        }
                        cut_sgnA = sh_top_sgn[rowA][TOP_K - 1];
                        cut_keyA = sh_top_key[rowA][TOP_K - 1];
                        cut_stA = sh_top_st[rowA][TOP_K - 1];
                    }

                    const bool beatB =
                        (vB0 && sh_ln[sl0] >= 2 && beats_cut(sh_mult_sgn[sl0], lB0 * LN2 + sh_log_mult[sl0], sh_st[sl0], cut_sgnB, cut_keyB, cut_stB)) ||
                        (vB1 && sh_ln[sl1] >= 2 && beats_cut(sh_mult_sgn[sl1], lB1 * LN2 + sh_log_mult[sl1], sh_st[sl1], cut_sgnB, cut_keyB, cut_stB)) ||
                        (vB2 && sh_ln[sl2] >= 2 && beats_cut(sh_mult_sgn[sl2], lB2 * LN2 + sh_log_mult[sl2], sh_st[sl2], cut_sgnB, cut_keyB, cut_stB)) ||
                        (vB3 && sh_ln[sl3] >= 2 && beats_cut(sh_mult_sgn[sl3], lB3 * LN2 + sh_log_mult[sl3], sh_st[sl3], cut_sgnB, cut_keyB, cut_stB));
                    if (__ballot_sync(0xffffffffu, beatB) != 0u) {
                        for (int t = 0; t < 4; ++t) {
                            if (t4 == t && beatB) {
                                if (vB0 && sh_ln[sl0] >= 2) topk_insert_sorted(sh_top_sgn[rowB], sh_top_key[rowB], sh_top_lgt[rowB], sh_top_st[rowB], sh_top_ln[rowB], sh_top_dp[rowB], sh_mult_sgn[sl0], lB0 * LN2 + sh_log_mult[sl0], lB0 * LN2, sh_st[sl0], sh_ln[sl0], sh_dp[sl0]);
                                if (vB1 && sh_ln[sl1] >= 2) topk_insert_sorted(sh_top_sgn[rowB], sh_top_key[rowB], sh_top_lgt[rowB], sh_top_st[rowB], sh_top_ln[rowB], sh_top_dp[rowB], sh_mult_sgn[sl1], lB1 * LN2 + sh_log_mult[sl1], lB1 * LN2, sh_st[sl1], sh_ln[sl1], sh_dp[sl1]);
                                if (vB2 && sh_ln[sl2] >= 2) topk_insert_sorted(sh_top_sgn[rowB], sh_top_key[rowB], sh_top_lgt[rowB], sh_top_st[rowB], sh_top_ln[rowB], sh_top_dp[rowB], sh_mult_sgn[sl2], lB2 * LN2 + sh_log_mult[sl2], lB2 * LN2, sh_st[sl2], sh_ln[sl2], sh_dp[sl2]);
                                if (vB3 && sh_ln[sl3] >= 2) topk_insert_sorted(sh_top_sgn[rowB], sh_top_key[rowB], sh_top_lgt[rowB], sh_top_st[rowB], sh_top_ln[rowB], sh_top_dp[rowB], sh_mult_sgn[sl3], lB3 * LN2 + sh_log_mult[sl3], lB3 * LN2, sh_st[sl3], sh_ln[sl3], sh_dp[sl3]);
                            }
                            __syncwarp();
                        }
                        cut_sgnB = sh_top_sgn[rowB][TOP_K - 1];
                        cut_keyB = sh_top_key[rowB][TOP_K - 1];
                        cut_stB = sh_top_st[rowB][TOP_K - 1];
                    }
#endif
                }

                float mxA = fmaxf(fmaxf(lA0, lA1), fmaxf(lA2, lA3));
                float mxB = fmaxf(fmaxf(lB0, lB1), fmaxf(lB2, lB3));
                mxA = fmaxf(mxA, __shfl_xor_sync(0xffffffffu, mxA, 1));
                mxA = fmaxf(mxA, __shfl_xor_sync(0xffffffffu, mxA, 2));
                mxB = fmaxf(mxB, __shfl_xor_sync(0xffffffffu, mxB, 1));
                mxB = fmaxf(mxB, __shfl_xor_sync(0xffffffffu, mxB, 2));

                if (mxA > mA) {
                    const float scA = ex2_fast(mA - mxA);
                    o0*=scA; o1*=scA; o4*=scA; o5*=scA; o8*=scA; o9*=scA; o12*=scA; o13*=scA;
                    o16*=scA; o17*=scA; o20*=scA; o21*=scA; o24*=scA; o25*=scA; o28*=scA; o29*=scA;
                    lA *= scA;
                    mA = mxA;
                }
                if (mxB > mB) {
                    const float scB = ex2_fast(mB - mxB);
                    o2*=scB; o3*=scB; o6*=scB; o7*=scB; o10*=scB; o11*=scB; o14*=scB; o15*=scB;
                    o18*=scB; o19*=scB; o22*=scB; o23*=scB; o26*=scB; o27*=scB; o30*=scB; o31*=scB;
                    lB *= scB;
                    mB = mxB;
                }

                const float pA0 = vA0 ? ex2_fast(lA0 - mA) : 0.0f;
                const float pA1 = vA1 ? ex2_fast(lA1 - mA) : 0.0f;
                const float pA2 = vA2 ? ex2_fast(lA2 - mA) : 0.0f;
                const float pA3 = vA3 ? ex2_fast(lA3 - mA) : 0.0f;
                const float pB0 = vB0 ? ex2_fast(lB0 - mB) : 0.0f;
                const float pB1 = vB1 ? ex2_fast(lB1 - mB) : 0.0f;
                const float pB2 = vB2 ? ex2_fast(lB2 - mB) : 0.0f;
                const float pB3 = vB3 ? ex2_fast(lB3 - mB) : 0.0f;
                float sumA = pA0 + pA1 + pA2 + pA3;
                float sumB = pB0 + pB1 + pB2 + pB3;
                sumA += __shfl_xor_sync(0xffffffffu, sumA, 1);
                sumA += __shfl_xor_sync(0xffffffffu, sumA, 2);
                sumB += __shfl_xor_sync(0xffffffffu, sumB, 1);
                sumB += __shfl_xor_sync(0xffffffffu, sumB, 2);
                lA += sumA;
                lB += sumB;

                const unsigned int ap0 = pack_bf16x2(pA0, pA1);
                const unsigned int ap1 = pack_bf16x2(pB0, pB1);
                const unsigned int ap2 = pack_bf16x2(pA2, pA3);
                const unsigned int ap3 = pack_bf16x2(pB2, pB3);

                unsigned int vb0, vb1, vb2, vb3;
                ldmatrix_x4_trans(vb0, vb1, vb2, vb3, smem_u32(&sh_V[swz_d_off(sb + r_v, d_off + 0 + blk_v)]));
                mma_m16n8k16_bf16(o0,o1,o2,o3, ap0,ap1,ap2,ap3, vb0,vb1, o0,o1,o2,o3);
                mma_m16n8k16_bf16(o4,o5,o6,o7, ap0,ap1,ap2,ap3, vb2,vb3, o4,o5,o6,o7);
                ldmatrix_x4_trans(vb0, vb1, vb2, vb3, smem_u32(&sh_V[swz_d_off(sb + r_v, d_off + 16 + blk_v)]));
                mma_m16n8k16_bf16(o8,o9,o10,o11, ap0,ap1,ap2,ap3, vb0,vb1, o8,o9,o10,o11);
                mma_m16n8k16_bf16(o12,o13,o14,o15, ap0,ap1,ap2,ap3, vb2,vb3, o12,o13,o14,o15);
                ldmatrix_x4_trans(vb0, vb1, vb2, vb3, smem_u32(&sh_V[swz_d_off(sb + r_v, d_off + 32 + blk_v)]));
                mma_m16n8k16_bf16(o16,o17,o18,o19, ap0,ap1,ap2,ap3, vb0,vb1, o16,o17,o18,o19);
                mma_m16n8k16_bf16(o20,o21,o22,o23, ap0,ap1,ap2,ap3, vb2,vb3, o20,o21,o22,o23);
                ldmatrix_x4_trans(vb0, vb1, vb2, vb3, smem_u32(&sh_V[swz_d_off(sb + r_v, d_off + 48 + blk_v)]));
                mma_m16n8k16_bf16(o24,o25,o26,o27, ap0,ap1,ap2,ap3, vb0,vb1, o24,o25,o26,o27);
                mma_m16n8k16_bf16(o28,o29,o30,o31, ap0,ap1,ap2,ap3, vb2,vb3, o28,o29,o30,o31);
            }
            __syncthreads();
        }

        // 将寄存器 Top-4 一次性落入 sh_top_*（供 Step 4 开放尾槽合并 & Step 5 矢量写出）
#if HEAD_DIM == 64 && TOP_K == 4
        {
            const int gsA = (tA_gs_s & 0x1FFFFFFF) - 1;
            const int sA = (int)((unsigned int)tA_gs_s >> 29) - 2;
            sh_top_sgn[rowA][t4] = (signed char)sA;
            sh_top_key[rowA][t4] = tA_key;
            sh_top_lgt[rowA][t4] = tA_lgt;
            sh_top_st[rowA][t4] = (gsA >= 0) ? slot_starts[gsA] : 0;
            sh_top_ln[rowA][t4] = (gsA >= 0) ? slot_lens[gsA] : 0;
            sh_top_dp[rowA][t4] = (gsA >= 0) ? slot_disp[gsA] : 0.0f;

            const int gsB = (tB_gs_s & 0x1FFFFFFF) - 1;
            const int sB = (int)((unsigned int)tB_gs_s >> 29) - 2;
            sh_top_sgn[rowB][t4] = (signed char)sB;
            sh_top_key[rowB][t4] = tB_key;
            sh_top_lgt[rowB][t4] = tB_lgt;
            sh_top_st[rowB][t4] = (gsB >= 0) ? slot_starts[gsB] : 0;
            sh_top_ln[rowB][t4] = (gsB >= 0) ? slot_lens[gsB] : 0;
            sh_top_dp[rowB][t4] = (gsB >= 0) ? slot_disp[gsB] : 0.0f;
            __syncwarp();
        }
#endif

        // 4. 开放尾槽合并（复用 sh_k_open.sh_row_open）
        const bool lane_inc_open = (lane < 16) && (sh_q_inc_open[qw_base + lane] != 0);
        unsigned int open_mask = __ballot_sync(0xffffffffu, lane_inc_open);
        int open_st_reg = -1, open_ln_reg = 0;
        float open_m_reg = 0.0f;

#if HEAD_DIM == 64
        // 4-warp 协同分块扫描（has_qidx == 0 时 4 个 warp 各扫 16 个 token，消除 warp 3 独跑 64 步!）
        const bool cta_coop_open = (has_qidx == 0);
        if (cta_coop_open && __syncthreads_or(open_mask != 0u)) {
            const int ck_cta = iq_base >> 6;
            const int t0_cta = ck_cta << 6;
            const int t_hi_cta = min(T, min(T_q, iq_base + 64)) - 1;
            float* sh_wsum = reinterpret_cast<float*>(sh_V); // 3 * 132 * 4 = 1,584 B <= 4,096 B
            const int t_w0 = t0_cta + warp * 16;
            const int t_w1 = min(t_hi_cta, t_w0 + 15);
            const long long ck_base = ((long long)bh * n_ckpt + ck_cta) * (2 * HEAD_DIM + 4);

            // Phase 4a: 4 warps 并行扫描各自 16-token 切片摘要
            float su0 = 0.0f, su1 = 0.0f, sv0 = 0.0f, sv1 = 0.0f, som = 0.0f, soQ = 0.0f;
            int so_st = t_w0, so_ln = 0, w_rst = 0;
            if (warp == 0) {
                su0 = Tail_ckpt[ck_base + lane];
                su1 = Tail_ckpt[ck_base + 32 + lane];
                sv0 = Tail_ckpt[ck_base + HEAD_DIM + lane];
                sv1 = Tail_ckpt[ck_base + HEAD_DIM + 32 + lane];
                som = Tail_ckpt[ck_base + 2 * HEAD_DIM + 0];
                soQ = Tail_ckpt[ck_base + 2 * HEAD_DIM + 1];
                so_st = __float_as_int(Tail_ckpt[ck_base + 2 * HEAD_DIM + 2]);
                so_ln = __float_as_int(Tail_ckpt[ck_base + 2 * HEAD_DIM + 3]);
                w_rst = 1;
            }
            if (warp < 3 && t_w0 <= t_w1) {
                for (int t = t_w0; t <= t_w1; ++t) {
                    const long long bht = (long long)bh * T + t;
                    if ((b_flags[bht] & 3) != 0) {
                        su0 = 0.0f; su1 = 0.0f; sv0 = 0.0f; sv1 = 0.0f;
                        som = 0.0f; soQ = 0.0f; so_st = t; so_ln = 0; w_rst = 1;
                    }
                    const float weff = w_eff_buf[bht];
                    const long long kv_base = (((long long)b * T + t) * H + h) * HEAD_DIM;
                    const float k0 = bf16_bits_to_f32(k_in[kv_base + lane]);
                    const float k1 = bf16_bits_to_f32(k_in[kv_base + 32 + lane]);
                    const float vv0 = bf16_bits_to_f32(v_in[kv_base + lane]);
                    const float vv1 = bf16_bits_to_f32(v_in[kv_base + 32 + lane]);
                    su0 += weff * k0; su1 += weff * k1;
                    sv0 += weff * vv0; sv1 += weff * vv1;
                    const float kn2 = warp_sum_32(k0 * k0 + k1 * k1);
                    som += weff;
                    soQ += weff * kn2;
                    so_ln += 1;
                }
            }
            if (warp < 3) {
                float* dst = sh_wsum + warp * 133;
                dst[lane] = su0; dst[32 + lane] = su1;
                dst[64 + lane] = sv0; dst[96 + lane] = sv1;
                if (lane == 0) {
                    dst[128] = som;
                    dst[129] = soQ;
                    dst[130] = __int_as_float(so_st);
                    dst[131] = __int_as_float(so_ln);
                    dst[132] = __int_as_float(w_rst);
                }
            }
            __syncthreads();

            if (open_mask != 0u) {
                const int qp_lane = (lane < 16) ? sh_q_pos[qw_base + lane] : 0;
                float u0 = 0.0f, u1 = 0.0f, v0 = 0.0f, v1 = 0.0f, om = 0.0f, oQ = 0.0f;
                int o_st = t_w0, o_ln = 0;
                if (warp == 0) {
                    u0 = Tail_ckpt[ck_base + lane];
                    u1 = Tail_ckpt[ck_base + 32 + lane];
                    v0 = Tail_ckpt[ck_base + HEAD_DIM + lane];
                    v1 = Tail_ckpt[ck_base + HEAD_DIM + 32 + lane];
                    om = Tail_ckpt[ck_base + 2 * HEAD_DIM + 0];
                    oQ = Tail_ckpt[ck_base + 2 * HEAD_DIM + 1];
                    o_st = __float_as_int(Tail_ckpt[ck_base + 2 * HEAD_DIM + 2]);
                    o_ln = __float_as_int(Tail_ckpt[ck_base + 2 * HEAD_DIM + 3]);
                } else {
                    for (int pw = warp - 1; pw >= 0; --pw) {
                        const float* src = sh_wsum + pw * 133;
                        u0 += src[lane]; u1 += src[32 + lane];
                        v0 += src[64 + lane]; v1 += src[96 + lane];
                        om += src[128]; oQ += src[129];
                        o_ln += __float_as_int(src[131]);
                        if (__float_as_int(src[132]) != 0) {
                            o_st = __float_as_int(src[130]);
                            break;
                        }
                    }
                }
                auto apply_open_row = [&](int r, float ok0, float ok1,
                                          float ov0, float ov1,
                                          float om_, float oQ_, int o_start, int o_len) {
                    const int qr = qw_base + r;
                    const float inv_om = 1.0f / fmaxf(om_, 1e-6f);
                    const float k0 = ok0 * inv_om, k1 = ok1 * inv_om;
                    const float vv0 = ov0 * inv_om, vv1 = ov1 * inv_om;
                    const float q0 = bf16_bits_to_f32(sh_Q[swz_d_off(qr, lane)]);
                    const float q1 = bf16_bits_to_f32(sh_Q[swz_d_off(qr, 32 + lane)]);
                    const float kn2 = warp_sum_32(k0 * k0 + k1 * k1);
                    const float dot = warp_sum_32(q0 * k0 + q1 * k1);
                    const float open_disp = sqrtf(fmaxf(0.0f, oQ_ * inv_om - kn2));
                    const float lgt_open_nat = sh_q_ss[qr] * dot + logf(fmaxf(om_, 1e-12f));
                    const float lgt_open = lgt_open_nat * LOG2E;
                    sh_k_open.sh_row_open[warp][lane] = vv0;
                    sh_k_open.sh_row_open[warp][32 + lane] = vv1;
                    __syncwarp();
                    if (r < 8 && gid == r) {
                        const float sc = (lgt_open > mA) ? ex2_fast(mA - lgt_open) : 1.0f;
                        const float wt = (lgt_open > mA) ? 1.0f : ex2_fast(lgt_open - mA);
                        if (lgt_open > mA) {
                            o0*=sc; o1*=sc; o4*=sc; o5*=sc; o8*=sc; o9*=sc; o12*=sc; o13*=sc;
                            o16*=sc; o17*=sc; o20*=sc; o21*=sc; o24*=sc; o25*=sc; o28*=sc; o29*=sc;
                            lA = lA * sc + 1.0f; mA = lgt_open;
                        } else { lA += wt; }
                        const int c0 = d_off + 2 * t4;
                        o0 += wt * sh_k_open.sh_row_open[warp][c0 + 0];  o1 += wt * sh_k_open.sh_row_open[warp][c0 + 1];
                        o4 += wt * sh_k_open.sh_row_open[warp][c0 + 8];  o5 += wt * sh_k_open.sh_row_open[warp][c0 + 9];
                        o8 += wt * sh_k_open.sh_row_open[warp][c0 + 16]; o9 += wt * sh_k_open.sh_row_open[warp][c0 + 17];
                        o12+= wt * sh_k_open.sh_row_open[warp][c0 + 24]; o13+= wt * sh_k_open.sh_row_open[warp][c0 + 25];
                        o16+= wt * sh_k_open.sh_row_open[warp][c0 + 32]; o17+= wt * sh_k_open.sh_row_open[warp][c0 + 33];
                        o20+= wt * sh_k_open.sh_row_open[warp][c0 + 40]; o21+= wt * sh_k_open.sh_row_open[warp][c0 + 41];
                        o24+= wt * sh_k_open.sh_row_open[warp][c0 + 48]; o25+= wt * sh_k_open.sh_row_open[warp][c0 + 49];
                        o28+= wt * sh_k_open.sh_row_open[warp][c0 + 56]; o29+= wt * sh_k_open.sh_row_open[warp][c0 + 57];
                    } else if (r >= 8 && gid == (r - 8)) {
                        const float sc = (lgt_open > mB) ? ex2_fast(mB - lgt_open) : 1.0f;
                        const float wt = (lgt_open > mB) ? 1.0f : ex2_fast(lgt_open - mB);
                        if (lgt_open > mB) {
                            o2*=sc; o3*=sc; o6*=sc; o7*=sc; o10*=sc; o11*=sc; o14*=sc; o15*=sc;
                            o18*=sc; o19*=sc; o22*=sc; o23*=sc; o26*=sc; o27*=sc; o30*=sc; o31*=sc;
                            lB = lB * sc + 1.0f; mB = lgt_open;
                        } else { lB += wt; }
                        const int c0 = d_off + 2 * t4;
                        o2 += wt * sh_k_open.sh_row_open[warp][c0 + 0];  o3 += wt * sh_k_open.sh_row_open[warp][c0 + 1];
                        o6 += wt * sh_k_open.sh_row_open[warp][c0 + 8];  o7 += wt * sh_k_open.sh_row_open[warp][c0 + 9];
                        o10+= wt * sh_k_open.sh_row_open[warp][c0 + 16]; o11+= wt * sh_k_open.sh_row_open[warp][c0 + 17];
                        o14+= wt * sh_k_open.sh_row_open[warp][c0 + 24]; o15+= wt * sh_k_open.sh_row_open[warp][c0 + 25];
                        o18+= wt * sh_k_open.sh_row_open[warp][c0 + 32]; o19+= wt * sh_k_open.sh_row_open[warp][c0 + 33];
                        o22+= wt * sh_k_open.sh_row_open[warp][c0 + 40]; o23+= wt * sh_k_open.sh_row_open[warp][c0 + 41];
                        o26+= wt * sh_k_open.sh_row_open[warp][c0 + 48]; o27+= wt * sh_k_open.sh_row_open[warp][c0 + 49];
                        o30+= wt * sh_k_open.sh_row_open[warp][c0 + 56]; o31+= wt * sh_k_open.sh_row_open[warp][c0 + 57];
                    }
                    if (lane == r) { open_st_reg = o_start; open_ln_reg = o_len; open_m_reg = om_; }
                    if (lane == 0 && o_len >= 2) {
                        const float mult_o = softplus_f32(eb0 + eb1 * open_disp);
                        const signed char sgn_o = (mult_o > 0.0f) ? (signed char)1 : (signed char)0;
                        const float key_o = lgt_open_nat + ((sgn_o != 0) ? logf(mult_o) : 0.0f) - logf((float)max(1, o_len));
                        topk_insert_sorted(sh_top_sgn[qr], sh_top_key[qr], sh_top_lgt[qr], sh_top_st[qr], sh_top_ln[qr], sh_top_dp[qr], sgn_o, key_o, lgt_open_nat, o_start, o_len, open_disp);
                    }
                    __syncwarp();
                };
                int max_qp_w = lane_inc_open ? qp_lane : -1;
                #pragma unroll
                for (int off = 16; off >= 1; off >>= 1) max_qp_w = max(max_qp_w, __shfl_xor_sync(0xffffffffu, max_qp_w, off));
                for (int t = t_w0; t <= max_qp_w; ++t) {
                    const long long bht = (long long)bh * T + t;
                    if ((b_flags[bht] & 3) != 0) {
                        u0 = 0.0f; u1 = 0.0f; v0 = 0.0f; v1 = 0.0f;
                        om = 0.0f; oQ = 0.0f; o_st = t; o_ln = 0;
                    }
                    const float weff = w_eff_buf[bht];
                    const long long kv_base = (((long long)b * T + t) * H + h) * HEAD_DIM;
                    const float k0 = bf16_bits_to_f32(k_in[kv_base + lane]);
                    const float k1 = bf16_bits_to_f32(k_in[kv_base + 32 + lane]);
                    const float vv0 = bf16_bits_to_f32(v_in[kv_base + lane]);
                    const float vv1 = bf16_bits_to_f32(v_in[kv_base + 32 + lane]);
                    u0 += weff * k0; u1 += weff * k1;
                    v0 += weff * vv0; v1 += weff * vv1;
                    om += weff;
                    oQ += weff * warp_sum_32(k0 * k0 + k1 * k1);
                    o_ln += 1;
                    unsigned int hit_m = __ballot_sync(0xffffffffu, lane_inc_open && (qp_lane == t));
                    while (hit_m != 0u) {
                        const int r = __ffs((int)hit_m) - 1;
                        hit_m &= (hit_m - 1u);
                        apply_open_row(r, u0, u1, v0, v1, om, oQ, o_st, o_ln);
                    }
                }
            }
        } else if (open_mask != 0u) {
#else
        if (open_mask != 0u) {
#endif
            const int r_first = __ffs((int)open_mask) - 1;
            const int qp_lane = (lane < 16) ? sh_q_pos[qw_base + lane] : 0;
            const int ck_first = __shfl_sync(0xffffffffu, qp_lane, r_first) >> 6;
            const bool same_ck = __all_sync(0xffffffffu, (!lane_inc_open) || ((qp_lane >> 6) == ck_first));

            auto apply_open_row = [&](int r, float ok0, float ok1, float ok2, float ok3,
                                      float ov0, float ov1, float ov2, float ov3,
                                      float om, float oQ, int o_start, int o_len) {
                const int qr = qw_base + r;
                const float inv_om = 1.0f / fmaxf(om, 1e-6f);
                const float k0 = ok0 * inv_om, k1 = ok1 * inv_om;
                const float v0 = ov0 * inv_om, v1 = ov1 * inv_om;
                const float q0 = bf16_bits_to_f32(sh_Q[swz_d_off(qr, lane)]);
                const float q1 = bf16_bits_to_f32(sh_Q[swz_d_off(qr, 32 + lane)]);
                float kn2 = k0 * k0 + k1 * k1;
                float dot = q0 * k0 + q1 * k1;
#if HEAD_DIM == 128
                const float k2 = ok2 * inv_om, k3 = ok3 * inv_om;
                const float v2 = ov2 * inv_om, v3 = ov3 * inv_om;
                const float q2 = bf16_bits_to_f32(sh_Q[swz_d_off(qr, 64 + lane)]);
                const float q3 = bf16_bits_to_f32(sh_Q[swz_d_off(qr, 96 + lane)]);
                kn2 += k2 * k2 + k3 * k3;
                dot += q2 * k2 + q3 * k3;
#endif
                kn2 = warp_sum_32(kn2);
                dot = warp_sum_32(dot);
                const float open_disp = sqrtf(fmaxf(0.0f, oQ * inv_om - kn2));
                const float lgt_open_nat = sh_q_ss[qr] * dot + logf(fmaxf(om, 1e-12f));
                const float lgt_open = lgt_open_nat * LOG2E;

                sh_k_open.sh_row_open[warp][lane] = v0;
                sh_k_open.sh_row_open[warp][32 + lane] = v1;
#if HEAD_DIM == 128
                sh_k_open.sh_row_open[warp][64 + lane] = v2;
                sh_k_open.sh_row_open[warp][96 + lane] = v3;
#endif
                __syncwarp();

                if (r < 8 && gid == r) {
                    const float sc = (lgt_open > mA) ? ex2_fast(mA - lgt_open) : 1.0f;
                    const float wt = (lgt_open > mA) ? 1.0f : ex2_fast(lgt_open - mA);
                    if (lgt_open > mA) {
                        o0*=sc; o1*=sc; o4*=sc; o5*=sc; o8*=sc; o9*=sc; o12*=sc; o13*=sc;
                        o16*=sc; o17*=sc; o20*=sc; o21*=sc; o24*=sc; o25*=sc; o28*=sc; o29*=sc;
                        lA = lA * sc + 1.0f;
                        mA = lgt_open;
                    } else {
                        lA += wt;
                    }
                    const int c0 = d_off + 2 * t4;
                    o0 += wt * sh_k_open.sh_row_open[warp][c0 + 0];  o1 += wt * sh_k_open.sh_row_open[warp][c0 + 1];
                    o4 += wt * sh_k_open.sh_row_open[warp][c0 + 8];  o5 += wt * sh_k_open.sh_row_open[warp][c0 + 9];
                    o8 += wt * sh_k_open.sh_row_open[warp][c0 + 16]; o9 += wt * sh_k_open.sh_row_open[warp][c0 + 17];
                    o12+= wt * sh_k_open.sh_row_open[warp][c0 + 24]; o13+= wt * sh_k_open.sh_row_open[warp][c0 + 25];
                    o16+= wt * sh_k_open.sh_row_open[warp][c0 + 32]; o17+= wt * sh_k_open.sh_row_open[warp][c0 + 33];
                    o20+= wt * sh_k_open.sh_row_open[warp][c0 + 40]; o21+= wt * sh_k_open.sh_row_open[warp][c0 + 41];
                    o24+= wt * sh_k_open.sh_row_open[warp][c0 + 48]; o25+= wt * sh_k_open.sh_row_open[warp][c0 + 49];
                    o28+= wt * sh_k_open.sh_row_open[warp][c0 + 56]; o29+= wt * sh_k_open.sh_row_open[warp][c0 + 57];
                } else if (r >= 8 && gid == (r - 8)) {
                    const float sc = (lgt_open > mB) ? ex2_fast(mB - lgt_open) : 1.0f;
                    const float wt = (lgt_open > mB) ? 1.0f : ex2_fast(lgt_open - mB);
                    if (lgt_open > mB) {
                        o2*=sc; o3*=sc; o6*=sc; o7*=sc; o10*=sc; o11*=sc; o14*=sc; o15*=sc;
                        o18*=sc; o19*=sc; o22*=sc; o23*=sc; o26*=sc; o27*=sc; o30*=sc; o31*=sc;
                        lB = lB * sc + 1.0f;
                        mB = lgt_open;
                    } else {
                        lB += wt;
                    }
                    const int c0 = d_off + 2 * t4;
                    o2 += wt * sh_k_open.sh_row_open[warp][c0 + 0];  o3 += wt * sh_k_open.sh_row_open[warp][c0 + 1];
                    o6 += wt * sh_k_open.sh_row_open[warp][c0 + 8];  o7 += wt * sh_k_open.sh_row_open[warp][c0 + 9];
                    o10+= wt * sh_k_open.sh_row_open[warp][c0 + 16]; o11+= wt * sh_k_open.sh_row_open[warp][c0 + 17];
                    o14+= wt * sh_k_open.sh_row_open[warp][c0 + 24]; o15+= wt * sh_k_open.sh_row_open[warp][c0 + 25];
                    o18+= wt * sh_k_open.sh_row_open[warp][c0 + 32]; o19+= wt * sh_k_open.sh_row_open[warp][c0 + 33];
                    o22+= wt * sh_k_open.sh_row_open[warp][c0 + 40]; o23+= wt * sh_k_open.sh_row_open[warp][c0 + 41];
                    o26+= wt * sh_k_open.sh_row_open[warp][c0 + 48]; o27+= wt * sh_k_open.sh_row_open[warp][c0 + 49];
                    o30+= wt * sh_k_open.sh_row_open[warp][c0 + 56]; o31+= wt * sh_k_open.sh_row_open[warp][c0 + 57];
                }
                if (is_owner && lane == r) {
                    open_st_reg = o_start;
                    open_ln_reg = o_len;
                    open_m_reg = om;
                }
                if (is_owner && lane == 0 && o_len >= 2) {
                    const float mult_o = softplus_f32(eb0 + eb1 * open_disp);
                    const signed char sgn_o = (mult_o > 0.0f) ? (signed char)1 : (signed char)0;
                    const float key_o = lgt_open_nat + ((sgn_o != 0) ? logf(mult_o) : 0.0f) - logf((float)max(1, o_len));
                    topk_insert_sorted(
                        sh_top_sgn[qr], sh_top_key[qr], sh_top_lgt[qr],
                        sh_top_st[qr], sh_top_ln[qr], sh_top_dp[qr],
                        sgn_o, key_o, lgt_open_nat, o_start, o_len, open_disp
                    );
                }
                __syncwarp();
            };

            if (same_ck) {
                int max_qp = lane_inc_open ? qp_lane : -1;
                #pragma unroll
                for (int off = 16; off >= 1; off >>= 1) {
                    max_qp = max(max_qp, __shfl_xor_sync(0xffffffffu, max_qp, off));
                }
                const int t0 = ck_first << 6;
                const long long ck_base = ((long long)bh * n_ckpt + ck_first) * (2 * HEAD_DIM + 4);
                float u0 = Tail_ckpt[ck_base + lane];
                float u1 = Tail_ckpt[ck_base + 32 + lane];
                float v0 = Tail_ckpt[ck_base + HEAD_DIM + lane];
                float v1 = Tail_ckpt[ck_base + HEAD_DIM + 32 + lane];
                float u2 = 0.0f, u3 = 0.0f, v2 = 0.0f, v3 = 0.0f;
#if HEAD_DIM == 128
                u2 = Tail_ckpt[ck_base + 64 + lane];
                u3 = Tail_ckpt[ck_base + 96 + lane];
                v2 = Tail_ckpt[ck_base + HEAD_DIM + 64 + lane];
                v3 = Tail_ckpt[ck_base + HEAD_DIM + 96 + lane];
#endif
                float om = Tail_ckpt[ck_base + 2 * HEAD_DIM + 0];
                float oQ = Tail_ckpt[ck_base + 2 * HEAD_DIM + 1];
                int o_st = __float_as_int(Tail_ckpt[ck_base + 2 * HEAD_DIM + 2]);
                int o_ln = __float_as_int(Tail_ckpt[ck_base + 2 * HEAD_DIM + 3]);

                for (int t = t0; t <= max_qp; ++t) {
                    const long long bht = (long long)bh * T + t;
                    if ((b_flags[bht] & 3) != 0) {
                        u0 = 0.0f; u1 = 0.0f; v0 = 0.0f; v1 = 0.0f;
#if HEAD_DIM == 128
                        u2 = 0.0f; u3 = 0.0f; v2 = 0.0f; v3 = 0.0f;
#endif
                        om = 0.0f; oQ = 0.0f; o_st = t; o_ln = 0;
                    }
                    const float weff = w_eff_buf[bht];
                    const long long kv_base = (((long long)b * T + t) * H + h) * HEAD_DIM;
                    const float k0 = bf16_bits_to_f32(k_in[kv_base + lane]);
                    const float k1 = bf16_bits_to_f32(k_in[kv_base + 32 + lane]);
                    const float vv0 = bf16_bits_to_f32(v_in[kv_base + lane]);
                    const float vv1 = bf16_bits_to_f32(v_in[kv_base + 32 + lane]);
                    u0 += weff * k0; u1 += weff * k1;
                    v0 += weff * vv0; v1 += weff * vv1;
                    float k2_sum = k0 * k0 + k1 * k1;
#if HEAD_DIM == 128
                    const float k2 = bf16_bits_to_f32(k_in[kv_base + 64 + lane]);
                    const float k3 = bf16_bits_to_f32(k_in[kv_base + 96 + lane]);
                    const float vv2 = bf16_bits_to_f32(v_in[kv_base + 64 + lane]);
                    const float vv3 = bf16_bits_to_f32(v_in[kv_base + 96 + lane]);
                    u2 += weff * k2; u3 += weff * k3;
                    v2 += weff * vv2; v3 += weff * vv3;
                    k2_sum += k2 * k2 + k3 * k3;
#endif
                    const float kn2 = warp_sum_32(k2_sum);
                    om += weff;
                    oQ += weff * kn2;
                    o_ln += 1;

                    unsigned int hit_m = __ballot_sync(0xffffffffu, lane_inc_open && (qp_lane == t));
                    while (hit_m != 0u) {
                        const int r = __ffs((int)hit_m) - 1;
                        hit_m &= (hit_m - 1u);
                        apply_open_row(r, u0, u1, u2, u3, v0, v1, v2, v3, om, oQ, o_st, o_ln);
                    }
                }
            } else {
                unsigned int m_rem = open_mask;
                while (m_rem != 0u) {
                    const int r = __ffs((int)m_rem) - 1;
                    m_rem &= (m_rem - 1u);
                    const int qp_r = sh_q_pos[qw_base + r];
                    float u0, u1, u2, u3, v0, v1, v2, v3, om, oQ;
                    int o_st, o_ln;
                    reconstruct_open_tail_warp(
                        k_in, v_in, Tail_ckpt, b_flags, w_eff_buf,
                        b, h, bh, T, H, n_ckpt, qp_r, 1,
                        u0, u1, u2, u3, v0, v1, v2, v3, om, oQ, o_st, o_ln
                    );
                    apply_open_row(r, u0, u1, u2, u3, v0, v1, v2, v3, om, oQ, o_st, o_ln);
                }
            }
        }

        // 5. 写出 O (32-bit packed bf16x2 stores), lse, scale_ss, n_vis, open_*, top_slot_*
        const float lseA = (mA + log2f(lA)) * LN2;
        const float lseB = (mB + log2f(lB)) * LN2;
        const float inv_lA = valA ? (1.0f / lA) : 0.0f;
        const float inv_lB = valB ? (1.0f / lB) : 0.0f;

        if (iq_base + rowA < T_q) {
            const long long obA = (((long long)b * T_q + (iq_base + rowA)) * H + h) * HEAD_DIM + d_off;
            const int c0 = 2 * t4;
            unsigned int* out_u = reinterpret_cast<unsigned int*>(out + obA + c0);
            out_u[0]  = pack_bf16x2(o0 * inv_lA,  o1 * inv_lA);
            out_u[4]  = pack_bf16x2(o4 * inv_lA,  o5 * inv_lA);
            out_u[8]  = pack_bf16x2(o8 * inv_lA,  o9 * inv_lA);
            out_u[12] = pack_bf16x2(o12 * inv_lA, o13 * inv_lA);
            out_u[16] = pack_bf16x2(o16 * inv_lA, o17 * inv_lA);
            out_u[20] = pack_bf16x2(o20 * inv_lA, o21 * inv_lA);
            out_u[24] = pack_bf16x2(o24 * inv_lA, o25 * inv_lA);
            out_u[28] = pack_bf16x2(o28 * inv_lA, o29 * inv_lA);
        }
        if (iq_base + rowB < T_q) {
            const long long obB = (((long long)b * T_q + (iq_base + rowB)) * H + h) * HEAD_DIM + d_off;
            const int c0 = 2 * t4;
            unsigned int* out_u = reinterpret_cast<unsigned int*>(out + obB + c0);
            out_u[0]  = pack_bf16x2(o2 * inv_lB,  o3 * inv_lB);
            out_u[4]  = pack_bf16x2(o6 * inv_lB,  o7 * inv_lB);
            out_u[8]  = pack_bf16x2(o10 * inv_lB, o11 * inv_lB);
            out_u[12] = pack_bf16x2(o14 * inv_lB, o15 * inv_lB);
            out_u[16] = pack_bf16x2(o18 * inv_lB, o19 * inv_lB);
            out_u[20] = pack_bf16x2(o22 * inv_lB, o23 * inv_lB);
            out_u[24] = pack_bf16x2(o26 * inv_lB, o27 * inv_lB);
            out_u[28] = pack_bf16x2(o30 * inv_lB, o31 * inv_lB);
        }

        if (is_owner) {
            if (t4 == 0) {
                sh_q_ss[rowA] = valA ? lseA : 0.0f;
                sh_q_ss[rowB] = valB ? lseB : 0.0f;
                if (iq_base + rowA < T_q) {
                    const long long bqhA = ((long long)b * T_q + (iq_base + rowA)) * H + h;
                    lse_out[bqhA] = valA ? lseA : 0.0f;
                    scale_ss_out[bqhA] = valA ? (ssA_l2 * LN2) : 0.0f;
                    n_vis_out[bqhA] = valA ? sh_q_nvis[rowA] : 0;
                }
                if (iq_base + rowB < T_q) {
                    const long long bqhB = ((long long)b * T_q + (iq_base + rowB)) * H + h;
                    lse_out[bqhB] = valB ? lseB : 0.0f;
                    scale_ss_out[bqhB] = valB ? (ssB_l2 * LN2) : 0.0f;
                    n_vis_out[bqhB] = valB ? sh_q_nvis[rowB] : 0;
                }
            }
            __syncwarp();
            if (lane < 16) {
                const int qr = qw_base + lane;
                const int iq = iq_base + qr;
                if (iq < T_q) {
                    const long long bqh = ((long long)b * T_q + iq) * H + h;
                    const bool vq = (sh_q_valid[qr] != 0);
                    const bool io = (sh_q_inc_open[qr] != 0);
                    open_start_out[bqh] = (vq && io) ? open_st_reg : -1;
                    open_len_out[bqh] = (vq && io) ? open_ln_reg : 0;
                    open_m_out[bqh] = (vq && io) ? open_m_reg : 0.0f;
                    const float lse_q = sh_q_ss[qr];
#if TOP_K == 4
                    const long long top_off4 = bqh * 4;
                    int4 v_st, v_ln;
                    float4 v_al, v_dp;
                    v_st.x = sh_top_st[qr][0]; v_st.y = sh_top_st[qr][1]; v_st.z = sh_top_st[qr][2]; v_st.w = sh_top_st[qr][3];
                    v_ln.x = sh_top_ln[qr][0]; v_ln.y = sh_top_ln[qr][1]; v_ln.z = sh_top_ln[qr][2]; v_ln.w = sh_top_ln[qr][3];
                    v_al.x = (vq && v_ln.x >= 2) ? ex2_fast((sh_top_lgt[qr][0] - lse_q) * LOG2E) : 0.0f;
                    v_al.y = (vq && v_ln.y >= 2) ? ex2_fast((sh_top_lgt[qr][1] - lse_q) * LOG2E) : 0.0f;
                    v_al.z = (vq && v_ln.z >= 2) ? ex2_fast((sh_top_lgt[qr][2] - lse_q) * LOG2E) : 0.0f;
                    v_al.w = (vq && v_ln.w >= 2) ? ex2_fast((sh_top_lgt[qr][3] - lse_q) * LOG2E) : 0.0f;
                    v_dp.x = sh_top_dp[qr][0]; v_dp.y = sh_top_dp[qr][1]; v_dp.z = sh_top_dp[qr][2]; v_dp.w = sh_top_dp[qr][3];
                    *reinterpret_cast<int4*>(top_slot_starts + top_off4) = v_st;
                    *reinterpret_cast<int4*>(top_slot_lens + top_off4) = v_ln;
                    *reinterpret_cast<float4*>(top_slot_alpha + top_off4) = v_al;
                    *reinterpret_cast<float4*>(top_slot_disp + top_off4) = v_dp;
#else
                    #pragma unroll
                    for (int r = 0; r < TOP_K; ++r) {
                        const long long top_off = bqh * TOP_K + r;
                        const int tln = sh_top_ln[qr][r];
                        top_slot_starts[top_off] = sh_top_st[qr][r];
                        top_slot_lens[top_off] = tln;
                        top_slot_alpha[top_off] = (vq && tln >= 2) ? expf(sh_top_lgt[qr][r] - lse_q) : 0.0f;
                        top_slot_disp[top_off] = sh_top_dp[qr][r];
                    }
#endif
                }
            }
        }
        __syncthreads();
    }
}

#else
// Kernel 2b: 原生 BF16 Tensor Core mma.sync.aligned.m16n8k16 持久化 FlashAttention 前向（BQ=64）
#if HEAD_DIM == 64
#define TC_FWD_BS 32
#else
#define TC_FWD_BS 16
#endif

extern "C" __global__ __launch_bounds__(128, 2) void slot_attn_fwd_bf16_tc_kernel(
    const unsigned short* __restrict__ q_in,
    const unsigned short* __restrict__ k_in,
    const unsigned short* __restrict__ v_in,
    const int* __restrict__ query_indices,
    const int* __restrict__ doc_id,
    const int* __restrict__ frame_id,
    const float* __restrict__ sink_sigma,
    const float* __restrict__ ssmax_gamma,
    const float* __restrict__ expand_b0,
    const float* __restrict__ expand_b1,
    const int* __restrict__ head_offs,
    const int* __restrict__ bh_flags,
    const unsigned short* __restrict__ K_slot_bf16,
    const unsigned short* __restrict__ V_slot_bf16,
    const float* __restrict__ log_M_slot,
    const int* __restrict__ slot_starts,
    const int* __restrict__ slot_lens,
    const int* __restrict__ slot_ends,
    const float* __restrict__ slot_disp,
    const int* __restrict__ slot_docs,
    const int* __restrict__ slot_frames,
    const float* __restrict__ Tail_ckpt,
    const unsigned char* __restrict__ b_flags,
    const float* __restrict__ w_eff_buf,
    const int* __restrict__ sorted_bh_list,
    int* __restrict__ worklist_cursor,
    unsigned short* __restrict__ out,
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
    int has_eb1
) {
    __shared__ unsigned short sh_Q[64 * HEAD_DIM];
    __shared__ unsigned short sh_K[TC_FWD_BS * HEAD_DIM];
    __shared__ unsigned short sh_V[TC_FWD_BS * HEAD_DIM];
    __shared__ float sh_row_open[4][HEAD_DIM];

    __shared__ int sh_q_pos[64];
    __shared__ int sh_q_doc[64];
    __shared__ int sh_q_frm[64];
    __shared__ int sh_q_lo[64];
    __shared__ int sh_q_hi[64];
    __shared__ float sh_q_ss[64];
    __shared__ int sh_q_nvis[64];
    __shared__ unsigned char sh_q_valid[64];
    __shared__ unsigned char sh_q_inc_open[64];

    __shared__ float sh_logM[TC_FWD_BS];
    __shared__ int sh_st[TC_FWD_BS];
    __shared__ float sh_dp[TC_FWD_BS];
    __shared__ int sh_ln[TC_FWD_BS];
    __shared__ int sh_end[TC_FWD_BS];
    __shared__ int sh_dc[TC_FWD_BS];
    __shared__ int sh_fr[TC_FWD_BS];
    __shared__ float sh_log_mult[TC_FWD_BS];
    __shared__ signed char sh_mult_sgn[TC_FWD_BS];

    __shared__ signed char sh_top_sgn[64][TOP_K];
    __shared__ float sh_top_key[64][TOP_K];
    __shared__ float sh_top_lgt[64][TOP_K];
    __shared__ int sh_top_st[64][TOP_K];
    __shared__ int sh_top_ln[64][TOP_K];
    __shared__ float sh_top_dp[64][TOP_K];

    __shared__ int sh_task_idx;
    __shared__ int sh_blk_lo;
    __shared__ int sh_blk_hi;

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int gid = lane >> 2;
    const int t4 = lane & 3;
    const int total_tasks = B * H * n_q_blks;
    const float inv_sqrt_d = rsqrtf((float)HEAD_DIM);

    const int r_a = lane & 15;
    const int c_a = (lane >> 4) * 8;
    const int r_b = (lane & 7) + ((lane >> 4) * 8);
    const int c_b = ((lane >> 3) & 1) * 8;
    const int r_v = lane & 15;
    const int blk_v = (lane >> 4) * 8;

    const bool q_aligned = ((((unsigned long long)q_in) & 15ULL) == 0ULL);
    const bool kv_aligned = ((((unsigned long long)K_slot_bf16) & 15ULL) == 0ULL) && ((((unsigned long long)V_slot_bf16) & 15ULL) == 0ULL);

    while (true) {
        if (tid == 0) {
            sh_task_idx = atomicAdd(worklist_cursor, 1);
            sh_blk_lo = 0x7fffffff;
            sh_blk_hi = 0;
        }
        __syncthreads();
        const int widx = sh_task_idx;
        if (widx >= total_tasks) break;

        const int rank_bh = widx / n_q_blks;
        const int q_blk = widx - rank_bh * n_q_blks;
        const int bh = sorted_bh_list[rank_bh];
        const int b = bh / H;
        const int h = bh - b * H;
        const int iq_base = q_blk * 64;

        const int s_off = head_offs[bh];
        const int s_end = head_offs[bh + 1];
        const int n_closed = s_end - s_off;
        const int bflg = bh_flags[bh];
        const bool is_simple = (bflg & 1) != 0;
        const int has_frames = (bflg & 2) ? 1 : 0;
        const int last_closed_end = (n_closed > 0) ? (slot_ends[s_end - 1] + 1) : 0;
        const float sink_h = sink_sigma[h];
        const float gamma_h = ssmax_gamma[h];
        const float eb0 = has_eb0 ? expand_b0[h] : 1.0f;
        const float eb1 = has_eb1 ? expand_b1[h] : 1.0f;

        // 1. 64 查询元数据与 O(log S) n_vis 初始化（并行 64 线程）
        if (tid < 64) {
            const int iq = iq_base + tid;
            bool vq = (iq < T_q);
            int qp = -1;
            if (vq) {
                qp = has_qidx ? query_indices[(long long)b * T_q + iq] : iq;
                if (qp < 0 || qp >= T) vq = false;
            }
            sh_q_valid[tid] = vq ? (unsigned char)1 : (unsigned char)0;
            sh_q_pos[tid] = qp;
            const int qd = vq ? doc_id[(long long)b * T + qp] : -1;
            const int qf = vq ? frame_id[(long long)b * T + qp] : -1;
            sh_q_doc[tid] = qd;
            sh_q_frm[tid] = qf;
            const bool inc_o = vq && !((qf >= 0) && (qp < last_closed_end));
            sh_q_inc_open[tid] = inc_o ? (unsigned char)1 : (unsigned char)0;

            int q_lo = s_off, q_hi = s_end;
            int n_vis = inc_o ? 1 : 0;
            if (vq) {
                if (is_simple) {
                    compute_vis_range_simple(
                        slot_docs, slot_ends, slot_frames,
                        s_off, s_end, qd, qp, qf, has_frames,
                        q_lo, q_hi
                    );
                    n_vis += (q_hi - q_lo);
                } else {
                    for (int gs = s_off; gs < s_end; ++gs) {
                        if (slot_docs[gs] == qd && ((slot_ends[gs] < qp) || (qf >= 0 && slot_frames[gs] == qf))) {
                            n_vis += 1;
                        }
                    }
                }
                if (is_simple) {
                    atomicMin(&sh_blk_lo, q_lo - s_off);
                    atomicMax(&sh_blk_hi, q_hi - s_off);
                } else {
                    sh_blk_lo = 0;
                    sh_blk_hi = n_closed;
                }
            }
            if (vq) {
                int lo_d = 0, hi_d = qp;
                while (lo_d < hi_d) {
                    const int mid = (lo_d + hi_d) >> 1;
                    if (doc_id[(long long)b * T + mid] == qd) hi_d = mid;
                    else lo_d = mid + 1;
                }
                n_vis = max(1, qp - lo_d + 1);
            }
            sh_q_lo[tid] = q_lo;
            sh_q_hi[tid] = q_hi;
            sh_q_nvis[tid] = n_vis;
            sh_q_ss[tid] = (1.0f + gamma_h * logf((float)max(1, n_vis))) * inv_sqrt_d;
        }
        // 初始化 Top-K
        for (int idx = tid; idx < 64 * TOP_K; idx += 128) {
            const int qr = idx / TOP_K;
            const int rk = idx - qr * TOP_K;
            sh_top_sgn[qr][rk] = (signed char)-2;
            sh_top_key[qr][rk] = -1e30f;
            sh_top_lgt[qr][rk] = -1e30f;
            sh_top_st[qr][rk] = 0;
            sh_top_ln[qr][rk] = 0;
            sh_top_dp[qr][rk] = 0.0f;
        }
        __syncthreads();

        // 2. 加载 Q[64, HEAD_DIM] BF16 至 swizzled SMEM
        const int vecs_per_row = HEAD_DIM >> 3;
        for (int idx = tid; idx < 64 * vecs_per_row; idx += 128) {
            const int r = idx / vecs_per_row;
            const int c = (idx - r * vecs_per_row) * 8;
            unsigned short* dst = &sh_Q[swz_d_off(r, c)];
            if (sh_q_valid[r]) {
                const long long q_off = (((long long)b * T_q + (iq_base + r)) * H + h) * HEAD_DIM + c;
                if (q_aligned) {
                    *reinterpret_cast<uint4*>(dst) = *reinterpret_cast<const uint4*>(q_in + q_off);
                } else {
                    #pragma unroll
                    for (int j = 0; j < 8; ++j) dst[j] = q_in[q_off + j];
                }
            } else {
                *reinterpret_cast<uint4*>(dst) = make_uint4(0u, 0u, 0u, 0u);
            }
        }
        __syncthreads();

        const int loop_lo = max(0, sh_blk_lo);
        const int loop_hi = min(n_closed, sh_blk_hi);

        const int qw_base = warp * 16;
        const int rowA = qw_base + gid;
        const int rowB = qw_base + gid + 8;

        const bool valA = (sh_q_valid[rowA] != 0);
        const bool valB = (sh_q_valid[rowB] != 0);
        const int q_posA = sh_q_pos[rowA], q_docA = sh_q_doc[rowA], q_frmA = sh_q_frm[rowA];
        const int q_posB = sh_q_pos[rowB], q_docB = sh_q_doc[rowB], q_frmB = sh_q_frm[rowB];
        const int q_loA = sh_q_lo[rowA], q_hiA = sh_q_hi[rowA];
        const int q_loB = sh_q_lo[rowB], q_hiB = sh_q_hi[rowB];
        const float ssA = sh_q_ss[rowA];
        const float ssB = sh_q_ss[rowB];

        float mA = sink_h, lA = 1.0f;
        float mB = sink_h, lB = 1.0f;
        signed char cut_sgnA = (signed char)-2, cut_sgnB = (signed char)-2;
        float cut_keyA = -1e30f, cut_keyB = -1e30f;
        int cut_stA = 0, cut_stB = 0;

        float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;
        float o4 = 0.0f, o5 = 0.0f, o6 = 0.0f, o7 = 0.0f;
        float o8 = 0.0f, o9 = 0.0f, o10 = 0.0f, o11 = 0.0f;
        float o12 = 0.0f, o13 = 0.0f, o14 = 0.0f, o15 = 0.0f;
        float o16 = 0.0f, o17 = 0.0f, o18 = 0.0f, o19 = 0.0f;
        float o20 = 0.0f, o21 = 0.0f, o22 = 0.0f, o23 = 0.0f;
        float o24 = 0.0f, o25 = 0.0f, o26 = 0.0f, o27 = 0.0f;
        float o28 = 0.0f, o29 = 0.0f, o30 = 0.0f, o31 = 0.0f;
#if HEAD_DIM == 128
        float o32 = 0.0f, o33 = 0.0f, o34 = 0.0f, o35 = 0.0f;
        float o36 = 0.0f, o37 = 0.0f, o38 = 0.0f, o39 = 0.0f;
        float o40 = 0.0f, o41 = 0.0f, o42 = 0.0f, o43 = 0.0f;
        float o44 = 0.0f, o45 = 0.0f, o46 = 0.0f, o47 = 0.0f;
        float o48 = 0.0f, o49 = 0.0f, o50 = 0.0f, o51 = 0.0f;
        float o52 = 0.0f, o53 = 0.0f, o54 = 0.0f, o55 = 0.0f;
        float o56 = 0.0f, o57 = 0.0f, o58 = 0.0f, o59 = 0.0f;
        float o60 = 0.0f, o61 = 0.0f, o62 = 0.0f, o63 = 0.0f;
#endif

        // 3. 闭槽分块循环：mma.m16n8k16 + 在线 Softmax + 单遍 Top-K
        for (int tile0 = loop_lo; tile0 < loop_hi; tile0 += TC_FWD_BS) {
            const int t_cnt = min(TC_FWD_BS, loop_hi - tile0);
            for (int idx = tid; idx < TC_FWD_BS * vecs_per_row; idx += 128) {
                const int r = idx / vecs_per_row;
                const int c = (idx - r * vecs_per_row) * 8;
                unsigned short* dstK = &sh_K[swz_d_off(r, c)];
                unsigned short* dstV = &sh_V[swz_d_off(r, c)];
                if (r < t_cnt) {
                    const long long g_off = (long long)(s_off + tile0 + r) * HEAD_DIM + c;
                    if (kv_aligned) {
                        *reinterpret_cast<uint4*>(dstK) = *reinterpret_cast<const uint4*>(K_slot_bf16 + g_off);
                        *reinterpret_cast<uint4*>(dstV) = *reinterpret_cast<const uint4*>(V_slot_bf16 + g_off);
                    } else {
                        #pragma unroll
                        for (int j = 0; j < 8; ++j) {
                            dstK[j] = K_slot_bf16[g_off + j];
                            dstV[j] = V_slot_bf16[g_off + j];
                        }
                    }
                } else {
                    *reinterpret_cast<uint4*>(dstK) = make_uint4(0u, 0u, 0u, 0u);
                    *reinterpret_cast<uint4*>(dstV) = make_uint4(0u, 0u, 0u, 0u);
                }
            }
            if (tid < t_cnt) {
                const int gs = s_off + tile0 + tid;
                sh_logM[tid] = log_M_slot[gs];
                sh_st[tid] = slot_starts[gs];
                sh_ln[tid] = slot_lens[gs];
                sh_end[tid] = slot_ends[gs];
                const float dp = slot_disp[gs];
                sh_dp[tid] = dp;
                sh_dc[tid] = slot_docs[gs];
                sh_fr[tid] = slot_frames[gs];
                const float mult = softplus_f32(eb0 + eb1 * dp);
                const signed char msgn = (mult > 0.0f) ? (signed char)1 : (signed char)0;
                sh_mult_sgn[tid] = msgn;
                sh_log_mult[tid] = (msgn != 0) ? (logf(mult) - logf((float)max(1, sh_ln[tid]))) : -logf((float)max(1, sh_ln[tid]));
            }
            __syncthreads();

            // Q [16, D] @ K [TC_FWD_BS, D]^T
            float s0=0,s1=0,s2=0,s3=0, s4=0,s5=0,s6=0,s7=0;
#if HEAD_DIM == 64
            float s8=0,s9=0,s10=0,s11=0, s12=0,s13=0,s14=0,s15=0;
#endif
            #pragma unroll
            for (int k = 0; k < HEAD_DIM; k += 16) {
                unsigned int qa0, qa1, qa2, qa3;
                unsigned int kb0, kb1, kb2, kb3;
                ldmatrix_x4(qa0, qa1, qa2, qa3, smem_u32(&sh_Q[swz_d_off(qw_base + r_a, k + c_a)]));
                ldmatrix_x4(kb0, kb1, kb2, kb3, smem_u32(&sh_K[swz_d_off(r_b, k + c_b)]));
                mma_m16n8k16_bf16(s0,s1,s2,s3, qa0,qa1,qa2,qa3, kb0,kb1, s0,s1,s2,s3);
                mma_m16n8k16_bf16(s4,s5,s6,s7, qa0,qa1,qa2,qa3, kb2,kb3, s4,s5,s6,s7);
#if HEAD_DIM == 64
                ldmatrix_x4(kb0, kb1, kb2, kb3, smem_u32(&sh_K[swz_d_off(16 + r_b, k + c_b)]));
                mma_m16n8k16_bf16(s8,s9,s10,s11, qa0,qa1,qa2,qa3, kb0,kb1, s8,s9,s10,s11);
                mma_m16n8k16_bf16(s12,s13,s14,s15, qa0,qa1,qa2,qa3, kb2,kb3, s12,s13,s14,s15);
#endif
            }

            // 逐槽可见性、对数 logit 与在线 Softmax
            const int sl0 = 2 * t4;
            const int sl1 = 2 * t4 + 1;
            const int sl2 = 8 + 2 * t4;
            const int sl3 = 8 + 2 * t4 + 1;
            const bool vA0 = valA && (sl0 < t_cnt) && (is_simple ? (s_off + tile0 + sl0 >= q_loA && s_off + tile0 + sl0 < q_hiA) : (sh_dc[sl0] == q_docA && ((sh_end[sl0] < q_posA) || (q_frmA >= 0 && sh_fr[sl0] == q_frmA))));
            const bool vA1 = valA && (sl1 < t_cnt) && (is_simple ? (s_off + tile0 + sl1 >= q_loA && s_off + tile0 + sl1 < q_hiA) : (sh_dc[sl1] == q_docA && ((sh_end[sl1] < q_posA) || (q_frmA >= 0 && sh_fr[sl1] == q_frmA))));
            const bool vA2 = valA && (sl2 < t_cnt) && (is_simple ? (s_off + tile0 + sl2 >= q_loA && s_off + tile0 + sl2 < q_hiA) : (sh_dc[sl2] == q_docA && ((sh_end[sl2] < q_posA) || (q_frmA >= 0 && sh_fr[sl2] == q_frmA))));
            const bool vA3 = valA && (sl3 < t_cnt) && (is_simple ? (s_off + tile0 + sl3 >= q_loA && s_off + tile0 + sl3 < q_hiA) : (sh_dc[sl3] == q_docA && ((sh_end[sl3] < q_posA) || (q_frmA >= 0 && sh_fr[sl3] == q_frmA))));

            const bool vB0 = valB && (sl0 < t_cnt) && (is_simple ? (s_off + tile0 + sl0 >= q_loB && s_off + tile0 + sl0 < q_hiB) : (sh_dc[sl0] == q_docB && ((sh_end[sl0] < q_posB) || (q_frmB >= 0 && sh_fr[sl0] == q_frmB))));
            const bool vB1 = valB && (sl1 < t_cnt) && (is_simple ? (s_off + tile0 + sl1 >= q_loB && s_off + tile0 + sl1 < q_hiB) : (sh_dc[sl1] == q_docB && ((sh_end[sl1] < q_posB) || (q_frmB >= 0 && sh_fr[sl1] == q_frmB))));
            const bool vB2 = valB && (sl2 < t_cnt) && (is_simple ? (s_off + tile0 + sl2 >= q_loB && s_off + tile0 + sl2 < q_hiB) : (sh_dc[sl2] == q_docB && ((sh_end[sl2] < q_posB) || (q_frmB >= 0 && sh_fr[sl2] == q_frmB))));
            const bool vB3 = valB && (sl3 < t_cnt) && (is_simple ? (s_off + tile0 + sl3 >= q_loB && s_off + tile0 + sl3 < q_hiB) : (sh_dc[sl3] == q_docB && ((sh_end[sl3] < q_posB) || (q_frmB >= 0 && sh_fr[sl3] == q_frmB))));

            const float lA0 = vA0 ? (ssA * s0 + sh_logM[sl0]) : -1e38f;
            const float lA1 = vA1 ? (ssA * s1 + sh_logM[sl1]) : -1e38f;
            const float lA2 = vA2 ? (ssA * s4 + sh_logM[sl2]) : -1e38f;
            const float lA3 = vA3 ? (ssA * s5 + sh_logM[sl3]) : -1e38f;

            const float lB0 = vB0 ? (ssB * s2 + sh_logM[sl0]) : -1e38f;
            const float lB1 = vB1 ? (ssB * s3 + sh_logM[sl1]) : -1e38f;
            const float lB2 = vB2 ? (ssB * s6 + sh_logM[sl2]) : -1e38f;
            const float lB3 = vB3 ? (ssB * s7 + sh_logM[sl3]) : -1e38f;

            float mxA = fmaxf(fmaxf(lA0, lA1), fmaxf(lA2, lA3));
            float mxB = fmaxf(fmaxf(lB0, lB1), fmaxf(lB2, lB3));

#if HEAD_DIM == 64
            const int sl4 = 16 + 2 * t4;
            const int sl5 = 16 + 2 * t4 + 1;
            const int sl6 = 24 + 2 * t4;
            const int sl7 = 24 + 2 * t4 + 1;
            const bool vA4 = valA && (sl4 < t_cnt) && (is_simple ? (s_off + tile0 + sl4 >= q_loA && s_off + tile0 + sl4 < q_hiA) : (sh_dc[sl4] == q_docA && ((sh_end[sl4] < q_posA) || (q_frmA >= 0 && sh_fr[sl4] == q_frmA))));
            const bool vA5 = valA && (sl5 < t_cnt) && (is_simple ? (s_off + tile0 + sl5 >= q_loA && s_off + tile0 + sl5 < q_hiA) : (sh_dc[sl5] == q_docA && ((sh_end[sl5] < q_posA) || (q_frmA >= 0 && sh_fr[sl5] == q_frmA))));
            const bool vA6 = valA && (sl6 < t_cnt) && (is_simple ? (s_off + tile0 + sl6 >= q_loA && s_off + tile0 + sl6 < q_hiA) : (sh_dc[sl6] == q_docA && ((sh_end[sl6] < q_posA) || (q_frmA >= 0 && sh_fr[sl6] == q_frmA))));
            const bool vA7 = valA && (sl7 < t_cnt) && (is_simple ? (s_off + tile0 + sl7 >= q_loA && s_off + tile0 + sl7 < q_hiA) : (sh_dc[sl7] == q_docA && ((sh_end[sl7] < q_posA) || (q_frmA >= 0 && sh_fr[sl7] == q_frmA))));

            const bool vB4 = valB && (sl4 < t_cnt) && (is_simple ? (s_off + tile0 + sl4 >= q_loB && s_off + tile0 + sl4 < q_hiB) : (sh_dc[sl4] == q_docB && ((sh_end[sl4] < q_posB) || (q_frmB >= 0 && sh_fr[sl4] == q_frmB))));
            const bool vB5 = valB && (sl5 < t_cnt) && (is_simple ? (s_off + tile0 + sl5 >= q_loB && s_off + tile0 + sl5 < q_hiB) : (sh_dc[sl5] == q_docB && ((sh_end[sl5] < q_posB) || (q_frmB >= 0 && sh_fr[sl5] == q_frmB))));
            const bool vB6 = valB && (sl6 < t_cnt) && (is_simple ? (s_off + tile0 + sl6 >= q_loB && s_off + tile0 + sl6 < q_hiB) : (sh_dc[sl6] == q_docB && ((sh_end[sl6] < q_posB) || (q_frmB >= 0 && sh_fr[sl6] == q_frmB))));
            const bool vB7 = valB && (sl7 < t_cnt) && (is_simple ? (s_off + tile0 + sl7 >= q_loB && s_off + tile0 + sl7 < q_hiB) : (sh_dc[sl7] == q_docB && ((sh_end[sl7] < q_posB) || (q_frmB >= 0 && sh_fr[sl7] == q_frmB))));

            const float lA4 = vA4 ? (ssA * s8 + sh_logM[sl4]) : -1e38f;
            const float lA5 = vA5 ? (ssA * s9 + sh_logM[sl5]) : -1e38f;
            const float lA6 = vA6 ? (ssA * s12 + sh_logM[sl6]) : -1e38f;
            const float lA7 = vA7 ? (ssA * s13 + sh_logM[sl7]) : -1e38f;

            const float lB4 = vB4 ? (ssB * s10 + sh_logM[sl4]) : -1e38f;
            const float lB5 = vB5 ? (ssB * s11 + sh_logM[sl5]) : -1e38f;
            const float lB6 = vB6 ? (ssB * s14 + sh_logM[sl6]) : -1e38f;
            const float lB7 = vB7 ? (ssB * s15 + sh_logM[sl7]) : -1e38f;

            mxA = fmaxf(mxA, fmaxf(fmaxf(lA4, lA5), fmaxf(lA6, lA7)));
            mxB = fmaxf(mxB, fmaxf(fmaxf(lB4, lB5), fmaxf(lB6, lB7)));
#endif
            mxA = fmaxf(mxA, __shfl_xor_sync(0xffffffffu, mxA, 1));
            mxA = fmaxf(mxA, __shfl_xor_sync(0xffffffffu, mxA, 2));
            mxB = fmaxf(mxB, __shfl_xor_sync(0xffffffffu, mxB, 1));
            mxB = fmaxf(mxB, __shfl_xor_sync(0xffffffffu, mxB, 2));

            const float mA_new = fmaxf(mA, mxA);
            const float mB_new = fmaxf(mB, mxB);
            const float scA = (mA_new > mA) ? expf(mA - mA_new) : 1.0f;
            const float scB = (mB_new > mB) ? expf(mB - mB_new) : 1.0f;
            if (mA_new > mA) {
                o0*=scA; o1*=scA; o4*=scA; o5*=scA; o8*=scA; o9*=scA; o12*=scA; o13*=scA;
                o16*=scA; o17*=scA; o20*=scA; o21*=scA; o24*=scA; o25*=scA; o28*=scA; o29*=scA;
#if HEAD_DIM == 128
                o32*=scA; o33*=scA; o36*=scA; o37*=scA; o40*=scA; o41*=scA; o44*=scA; o45*=scA;
                o48*=scA; o49*=scA; o52*=scA; o53*=scA; o56*=scA; o57*=scA; o60*=scA; o61*=scA;
#endif
                lA *= scA;
                mA = mA_new;
            }
            if (mB_new > mB) {
                o2*=scB; o3*=scB; o6*=scB; o7*=scB; o10*=scB; o11*=scB; o14*=scB; o15*=scB;
                o18*=scB; o19*=scB; o22*=scB; o23*=scB; o26*=scB; o27*=scB; o30*=scB; o31*=scB;
#if HEAD_DIM == 128
                o34*=scB; o35*=scB; o38*=scB; o39*=scB; o42*=scB; o43*=scB; o46*=scB; o47*=scB;
                o50*=scB; o51*=scB; o54*=scB; o55*=scB; o58*=scB; o59*=scB; o62*=scB; o63*=scB;
#endif
                lB *= scB;
                mB = mB_new;
            }

            const float pA0 = vA0 ? expf(lA0 - mA) : 0.0f;
            const float pA1 = vA1 ? expf(lA1 - mA) : 0.0f;
            const float pA2 = vA2 ? expf(lA2 - mA) : 0.0f;
            const float pA3 = vA3 ? expf(lA3 - mA) : 0.0f;
            const float pB0 = vB0 ? expf(lB0 - mB) : 0.0f;
            const float pB1 = vB1 ? expf(lB1 - mB) : 0.0f;
            const float pB2 = vB2 ? expf(lB2 - mB) : 0.0f;
            const float pB3 = vB3 ? expf(lB3 - mB) : 0.0f;
            float sumA = pA0 + pA1 + pA2 + pA3;
            float sumB = pB0 + pB1 + pB2 + pB3;

            const unsigned int ap0 = pack_bf16x2(pA0, pA1);
            const unsigned int ap1 = pack_bf16x2(pB0, pB1);
            const unsigned int ap2 = pack_bf16x2(pA2, pA3);
            const unsigned int ap3 = pack_bf16x2(pB2, pB3);

            {
                unsigned int vb0, vb1, vb2, vb3;
                ldmatrix_x4_trans(vb0, vb1, vb2, vb3, smem_u32(&sh_V[swz_d_off(r_v, 0 + blk_v)]));
                mma_m16n8k16_bf16(o0,o1,o2,o3, ap0,ap1,ap2,ap3, vb0,vb1, o0,o1,o2,o3);
                mma_m16n8k16_bf16(o4,o5,o6,o7, ap0,ap1,ap2,ap3, vb2,vb3, o4,o5,o6,o7);
                ldmatrix_x4_trans(vb0, vb1, vb2, vb3, smem_u32(&sh_V[swz_d_off(r_v, 16 + blk_v)]));
                mma_m16n8k16_bf16(o8,o9,o10,o11, ap0,ap1,ap2,ap3, vb0,vb1, o8,o9,o10,o11);
                mma_m16n8k16_bf16(o12,o13,o14,o15, ap0,ap1,ap2,ap3, vb2,vb3, o12,o13,o14,o15);
                ldmatrix_x4_trans(vb0, vb1, vb2, vb3, smem_u32(&sh_V[swz_d_off(r_v, 32 + blk_v)]));
                mma_m16n8k16_bf16(o16,o17,o18,o19, ap0,ap1,ap2,ap3, vb0,vb1, o16,o17,o18,o19);
                mma_m16n8k16_bf16(o20,o21,o22,o23, ap0,ap1,ap2,ap3, vb2,vb3, o20,o21,o22,o23);
                ldmatrix_x4_trans(vb0, vb1, vb2, vb3, smem_u32(&sh_V[swz_d_off(r_v, 48 + blk_v)]));
                mma_m16n8k16_bf16(o24,o25,o26,o27, ap0,ap1,ap2,ap3, vb0,vb1, o24,o25,o26,o27);
                mma_m16n8k16_bf16(o28,o29,o30,o31, ap0,ap1,ap2,ap3, vb2,vb3, o28,o29,o30,o31);
#if HEAD_DIM == 128
                ldmatrix_x4_trans(vb0, vb1, vb2, vb3, smem_u32(&sh_V[swz_d_off(r_v, 64 + blk_v)]));
                mma_m16n8k16_bf16(o32,o33,o34,o35, ap0,ap1,ap2,ap3, vb0,vb1, o32,o33,o34,o35);
                mma_m16n8k16_bf16(o36,o37,o38,o39, ap0,ap1,ap2,ap3, vb2,vb3, o36,o37,o38,o39);
                ldmatrix_x4_trans(vb0, vb1, vb2, vb3, smem_u32(&sh_V[swz_d_off(r_v, 80 + blk_v)]));
                mma_m16n8k16_bf16(o40,o41,o42,o43, ap0,ap1,ap2,ap3, vb0,vb1, o40,o41,o42,o43);
                mma_m16n8k16_bf16(o44,o45,o46,o47, ap0,ap1,ap2,ap3, vb2,vb3, o44,o45,o46,o47);
                ldmatrix_x4_trans(vb0, vb1, vb2, vb3, smem_u32(&sh_V[swz_d_off(r_v, 96 + blk_v)]));
                mma_m16n8k16_bf16(o48,o49,o50,o51, ap0,ap1,ap2,ap3, vb0,vb1, o48,o49,o50,o51);
                mma_m16n8k16_bf16(o52,o53,o54,o55, ap0,ap1,ap2,ap3, vb2,vb3, o52,o53,o54,o55);
                ldmatrix_x4_trans(vb0, vb1, vb2, vb3, smem_u32(&sh_V[swz_d_off(r_v, 112 + blk_v)]));
                mma_m16n8k16_bf16(o56,o57,o58,o59, ap0,ap1,ap2,ap3, vb0,vb1, o56,o57,o58,o59);
                mma_m16n8k16_bf16(o60,o61,o62,o63, ap0,ap1,ap2,ap3, vb2,vb3, o60,o61,o62,o63);
#endif
            }

#if HEAD_DIM == 64
            const float pA4 = vA4 ? expf(lA4 - mA) : 0.0f;
            const float pA5 = vA5 ? expf(lA5 - mA) : 0.0f;
            const float pA6 = vA6 ? expf(lA6 - mA) : 0.0f;
            const float pA7 = vA7 ? expf(lA7 - mA) : 0.0f;
            const float pB4 = vB4 ? expf(lB4 - mB) : 0.0f;
            const float pB5 = vB5 ? expf(lB5 - mB) : 0.0f;
            const float pB6 = vB6 ? expf(lB6 - mB) : 0.0f;
            const float pB7 = vB7 ? expf(lB7 - mB) : 0.0f;
            sumA += pA4 + pA5 + pA6 + pA7;
            sumB += pB4 + pB5 + pB6 + pB7;
            {
                const unsigned int ap4 = pack_bf16x2(pA4, pA5);
                const unsigned int ap5 = pack_bf16x2(pB4, pB5);
                const unsigned int ap6 = pack_bf16x2(pA6, pA7);
                const unsigned int ap7 = pack_bf16x2(pB6, pB7);
                unsigned int vb0, vb1, vb2, vb3;
                ldmatrix_x4_trans(vb0, vb1, vb2, vb3, smem_u32(&sh_V[swz_d_off(16 + r_v, 0 + blk_v)]));
                mma_m16n8k16_bf16(o0,o1,o2,o3, ap4,ap5,ap6,ap7, vb0,vb1, o0,o1,o2,o3);
                mma_m16n8k16_bf16(o4,o5,o6,o7, ap4,ap5,ap6,ap7, vb2,vb3, o4,o5,o6,o7);
                ldmatrix_x4_trans(vb0, vb1, vb2, vb3, smem_u32(&sh_V[swz_d_off(16 + r_v, 16 + blk_v)]));
                mma_m16n8k16_bf16(o8,o9,o10,o11, ap4,ap5,ap6,ap7, vb0,vb1, o8,o9,o10,o11);
                mma_m16n8k16_bf16(o12,o13,o14,o15, ap4,ap5,ap6,ap7, vb2,vb3, o12,o13,o14,o15);
                ldmatrix_x4_trans(vb0, vb1, vb2, vb3, smem_u32(&sh_V[swz_d_off(16 + r_v, 32 + blk_v)]));
                mma_m16n8k16_bf16(o16,o17,o18,o19, ap4,ap5,ap6,ap7, vb0,vb1, o16,o17,o18,o19);
                mma_m16n8k16_bf16(o20,o21,o22,o23, ap4,ap5,ap6,ap7, vb2,vb3, o20,o21,o22,o23);
                ldmatrix_x4_trans(vb0, vb1, vb2, vb3, smem_u32(&sh_V[swz_d_off(16 + r_v, 48 + blk_v)]));
                mma_m16n8k16_bf16(o24,o25,o26,o27, ap4,ap5,ap6,ap7, vb0,vb1, o24,o25,o26,o27);
                mma_m16n8k16_bf16(o28,o29,o30,o31, ap4,ap5,ap6,ap7, vb2,vb3, o28,o29,o30,o31);
            }
#endif
            sumA += __shfl_xor_sync(0xffffffffu, sumA, 1);
            sumA += __shfl_xor_sync(0xffffffffu, sumA, 2);
            sumB += __shfl_xor_sync(0xffffffffu, sumB, 1);
            sumB += __shfl_xor_sync(0xffffffffu, sumB, 2);
            lA += sumA;
            lB += sumB;

            // 单遍在线 Top-K 门控筛选（>95% 分块零 SMEM 访问）
            auto beats_cut = [](signed char cs, float ck, int cst, signed char rs, float rk, int rst) {
                if (cs != rs) return cs > rs;
                if (cs > 0) return (ck > rk) || (ck == rk && cst <= rst);
                if (cs < 0) return (ck < rk) || (ck == rk && cst <= rst);
                return cst <= rst;
            };
            bool beatA = false;
            if (vA0 && sh_ln[sl0] >= 2 && beats_cut(sh_mult_sgn[sl0], lA0 + sh_log_mult[sl0], sh_st[sl0], cut_sgnA, cut_keyA, cut_stA)) beatA = true;
            if (vA1 && sh_ln[sl1] >= 2 && beats_cut(sh_mult_sgn[sl1], lA1 + sh_log_mult[sl1], sh_st[sl1], cut_sgnA, cut_keyA, cut_stA)) beatA = true;
            if (vA2 && sh_ln[sl2] >= 2 && beats_cut(sh_mult_sgn[sl2], lA2 + sh_log_mult[sl2], sh_st[sl2], cut_sgnA, cut_keyA, cut_stA)) beatA = true;
            if (vA3 && sh_ln[sl3] >= 2 && beats_cut(sh_mult_sgn[sl3], lA3 + sh_log_mult[sl3], sh_st[sl3], cut_sgnA, cut_keyA, cut_stA)) beatA = true;
#if HEAD_DIM == 64
            if (vA4 && sh_ln[sl4] >= 2 && beats_cut(sh_mult_sgn[sl4], lA4 + sh_log_mult[sl4], sh_st[sl4], cut_sgnA, cut_keyA, cut_stA)) beatA = true;
            if (vA5 && sh_ln[sl5] >= 2 && beats_cut(sh_mult_sgn[sl5], lA5 + sh_log_mult[sl5], sh_st[sl5], cut_sgnA, cut_keyA, cut_stA)) beatA = true;
            if (vA6 && sh_ln[sl6] >= 2 && beats_cut(sh_mult_sgn[sl6], lA6 + sh_log_mult[sl6], sh_st[sl6], cut_sgnA, cut_keyA, cut_stA)) beatA = true;
            if (vA7 && sh_ln[sl7] >= 2 && beats_cut(sh_mult_sgn[sl7], lA7 + sh_log_mult[sl7], sh_st[sl7], cut_sgnA, cut_keyA, cut_stA)) beatA = true;
#endif
            const unsigned int winA = __ballot_sync(0xffffffffu, beatA);
            if (winA != 0u) {
                for (int t = 0; t < 4; ++t) {
                    if (t4 == t && beatA) {
                        if (vA0 && sh_ln[sl0] >= 2) topk_insert_sorted(sh_top_sgn[rowA], sh_top_key[rowA], sh_top_lgt[rowA], sh_top_st[rowA], sh_top_ln[rowA], sh_top_dp[rowA], sh_mult_sgn[sl0], lA0 + sh_log_mult[sl0], lA0, sh_st[sl0], sh_ln[sl0], sh_dp[sl0]);
                        if (vA1 && sh_ln[sl1] >= 2) topk_insert_sorted(sh_top_sgn[rowA], sh_top_key[rowA], sh_top_lgt[rowA], sh_top_st[rowA], sh_top_ln[rowA], sh_top_dp[rowA], sh_mult_sgn[sl1], lA1 + sh_log_mult[sl1], lA1, sh_st[sl1], sh_ln[sl1], sh_dp[sl1]);
                        if (vA2 && sh_ln[sl2] >= 2) topk_insert_sorted(sh_top_sgn[rowA], sh_top_key[rowA], sh_top_lgt[rowA], sh_top_st[rowA], sh_top_ln[rowA], sh_top_dp[rowA], sh_mult_sgn[sl2], lA2 + sh_log_mult[sl2], lA2, sh_st[sl2], sh_ln[sl2], sh_dp[sl2]);
                        if (vA3 && sh_ln[sl3] >= 2) topk_insert_sorted(sh_top_sgn[rowA], sh_top_key[rowA], sh_top_lgt[rowA], sh_top_st[rowA], sh_top_ln[rowA], sh_top_dp[rowA], sh_mult_sgn[sl3], lA3 + sh_log_mult[sl3], lA3, sh_st[sl3], sh_ln[sl3], sh_dp[sl3]);
#if HEAD_DIM == 64
                        if (vA4 && sh_ln[sl4] >= 2) topk_insert_sorted(sh_top_sgn[rowA], sh_top_key[rowA], sh_top_lgt[rowA], sh_top_st[rowA], sh_top_ln[rowA], sh_top_dp[rowA], sh_mult_sgn[sl4], lA4 + sh_log_mult[sl4], lA4, sh_st[sl4], sh_ln[sl4], sh_dp[sl4]);
                        if (vA5 && sh_ln[sl5] >= 2) topk_insert_sorted(sh_top_sgn[rowA], sh_top_key[rowA], sh_top_lgt[rowA], sh_top_st[rowA], sh_top_ln[rowA], sh_top_dp[rowA], sh_mult_sgn[sl5], lA5 + sh_log_mult[sl5], lA5, sh_st[sl5], sh_ln[sl5], sh_dp[sl5]);
                        if (vA6 && sh_ln[sl6] >= 2) topk_insert_sorted(sh_top_sgn[rowA], sh_top_key[rowA], sh_top_lgt[rowA], sh_top_st[rowA], sh_top_ln[rowA], sh_top_dp[rowA], sh_mult_sgn[sl6], lA6 + sh_log_mult[sl6], lA6, sh_st[sl6], sh_ln[sl6], sh_dp[sl6]);
                        if (vA7 && sh_ln[sl7] >= 2) topk_insert_sorted(sh_top_sgn[rowA], sh_top_key[rowA], sh_top_lgt[rowA], sh_top_st[rowA], sh_top_ln[rowA], sh_top_dp[rowA], sh_mult_sgn[sl7], lA7 + sh_log_mult[sl7], lA7, sh_st[sl7], sh_ln[sl7], sh_dp[sl7]);
#endif
                    }
                    __syncwarp();
                }
                cut_sgnA = sh_top_sgn[rowA][TOP_K - 1];
                cut_keyA = sh_top_key[rowA][TOP_K - 1];
                cut_stA = sh_top_st[rowA][TOP_K - 1];
            }

            bool beatB = false;
            if (vB0 && sh_ln[sl0] >= 2 && beats_cut(sh_mult_sgn[sl0], lB0 + sh_log_mult[sl0], sh_st[sl0], cut_sgnB, cut_keyB, cut_stB)) beatB = true;
            if (vB1 && sh_ln[sl1] >= 2 && beats_cut(sh_mult_sgn[sl1], lB1 + sh_log_mult[sl1], sh_st[sl1], cut_sgnB, cut_keyB, cut_stB)) beatB = true;
            if (vB2 && sh_ln[sl2] >= 2 && beats_cut(sh_mult_sgn[sl2], lB2 + sh_log_mult[sl2], sh_st[sl2], cut_sgnB, cut_keyB, cut_stB)) beatB = true;
            if (vB3 && sh_ln[sl3] >= 2 && beats_cut(sh_mult_sgn[sl3], lB3 + sh_log_mult[sl3], sh_st[sl3], cut_sgnB, cut_keyB, cut_stB)) beatB = true;
#if HEAD_DIM == 64
            if (vB4 && sh_ln[sl4] >= 2 && beats_cut(sh_mult_sgn[sl4], lB4 + sh_log_mult[sl4], sh_st[sl4], cut_sgnB, cut_keyB, cut_stB)) beatB = true;
            if (vB5 && sh_ln[sl5] >= 2 && beats_cut(sh_mult_sgn[sl5], lB5 + sh_log_mult[sl5], sh_st[sl5], cut_sgnB, cut_keyB, cut_stB)) beatB = true;
            if (vB6 && sh_ln[sl6] >= 2 && beats_cut(sh_mult_sgn[sl6], lB6 + sh_log_mult[sl6], sh_st[sl6], cut_sgnB, cut_keyB, cut_stB)) beatB = true;
            if (vB7 && sh_ln[sl7] >= 2 && beats_cut(sh_mult_sgn[sl7], lB7 + sh_log_mult[sl7], sh_st[sl7], cut_sgnB, cut_keyB, cut_stB)) beatB = true;
#endif
            const unsigned int winB = __ballot_sync(0xffffffffu, beatB);
            if (winB != 0u) {
                for (int t = 0; t < 4; ++t) {
                    if (t4 == t && beatB) {
                        if (vB0 && sh_ln[sl0] >= 2) topk_insert_sorted(sh_top_sgn[rowB], sh_top_key[rowB], sh_top_lgt[rowB], sh_top_st[rowB], sh_top_ln[rowB], sh_top_dp[rowB], sh_mult_sgn[sl0], lB0 + sh_log_mult[sl0], lB0, sh_st[sl0], sh_ln[sl0], sh_dp[sl0]);
                        if (vB1 && sh_ln[sl1] >= 2) topk_insert_sorted(sh_top_sgn[rowB], sh_top_key[rowB], sh_top_lgt[rowB], sh_top_st[rowB], sh_top_ln[rowB], sh_top_dp[rowB], sh_mult_sgn[sl1], lB1 + sh_log_mult[sl1], lB1, sh_st[sl1], sh_ln[sl1], sh_dp[sl1]);
                        if (vB2 && sh_ln[sl2] >= 2) topk_insert_sorted(sh_top_sgn[rowB], sh_top_key[rowB], sh_top_lgt[rowB], sh_top_st[rowB], sh_top_ln[rowB], sh_top_dp[rowB], sh_mult_sgn[sl2], lB2 + sh_log_mult[sl2], lB2, sh_st[sl2], sh_ln[sl2], sh_dp[sl2]);
                        if (vB3 && sh_ln[sl3] >= 2) topk_insert_sorted(sh_top_sgn[rowB], sh_top_key[rowB], sh_top_lgt[rowB], sh_top_st[rowB], sh_top_ln[rowB], sh_top_dp[rowB], sh_mult_sgn[sl3], lB3 + sh_log_mult[sl3], lB3, sh_st[sl3], sh_ln[sl3], sh_dp[sl3]);
#if HEAD_DIM == 64
                        if (vB4 && sh_ln[sl4] >= 2) topk_insert_sorted(sh_top_sgn[rowB], sh_top_key[rowB], sh_top_lgt[rowB], sh_top_st[rowB], sh_top_ln[rowB], sh_top_dp[rowB], sh_mult_sgn[sl4], lB4 + sh_log_mult[sl4], lB4, sh_st[sl4], sh_ln[sl4], sh_dp[sl4]);
                        if (vB5 && sh_ln[sl5] >= 2) topk_insert_sorted(sh_top_sgn[rowB], sh_top_key[rowB], sh_top_lgt[rowB], sh_top_st[rowB], sh_top_ln[rowB], sh_top_dp[rowB], sh_mult_sgn[sl5], lB5 + sh_log_mult[sl5], lB5, sh_st[sl5], sh_ln[sl5], sh_dp[sl5]);
                        if (vB6 && sh_ln[sl6] >= 2) topk_insert_sorted(sh_top_sgn[rowB], sh_top_key[rowB], sh_top_lgt[rowB], sh_top_st[rowB], sh_top_ln[rowB], sh_top_dp[rowB], sh_mult_sgn[sl6], lB6 + sh_log_mult[sl6], lB6, sh_st[sl6], sh_ln[sl6], sh_dp[sl6]);
                        if (vB7 && sh_ln[sl7] >= 2) topk_insert_sorted(sh_top_sgn[rowB], sh_top_key[rowB], sh_top_lgt[rowB], sh_top_st[rowB], sh_top_ln[rowB], sh_top_dp[rowB], sh_mult_sgn[sl7], lB7 + sh_log_mult[sl7], lB7, sh_st[sl7], sh_ln[sl7], sh_dp[sl7]);
#endif
                    }
                    __syncwarp();
                }
                cut_sgnB = sh_top_sgn[rowB][TOP_K - 1];
                cut_keyB = sh_top_key[rowB][TOP_K - 1];
                cut_stB = sh_top_st[rowB][TOP_K - 1];
            }
            __syncthreads();
        }

        // 4. 开放尾槽合并（单 warp 共享扫描同一检查点 <= 64 步！）
        const bool lane_inc_open = (lane < 16) && (sh_q_inc_open[qw_base + lane] != 0);
        unsigned int open_mask = __ballot_sync(0xffffffffu, lane_inc_open);
        int open_st_reg = -1, open_ln_reg = 0;
        float open_m_reg = 0.0f;

        if (open_mask != 0u) {
            const int r_first = __ffs((int)open_mask) - 1;
            const int qp_lane = (lane < 16) ? sh_q_pos[qw_base + lane] : 0;
            const int ck_first = __shfl_sync(0xffffffffu, qp_lane, r_first) >> 6;
            const bool same_ck = __all_sync(0xffffffffu, (!lane_inc_open) || ((qp_lane >> 6) == ck_first));

            auto apply_open_row = [&](int r, float ok0, float ok1, float ok2, float ok3,
                                      float ov0, float ov1, float ov2, float ov3,
                                      float om, float oQ, int o_start, int o_len) {
                const int qr = qw_base + r;
                const float inv_om = 1.0f / fmaxf(om, 1e-6f);
                const float k0 = ok0 * inv_om, k1 = ok1 * inv_om;
                const float v0 = ov0 * inv_om, v1 = ov1 * inv_om;
                const float q0 = bf16_bits_to_f32(sh_Q[swz_d_off(qr, lane)]);
                const float q1 = bf16_bits_to_f32(sh_Q[swz_d_off(qr, 32 + lane)]);
                float kn2 = k0 * k0 + k1 * k1;
                float dot = q0 * k0 + q1 * k1;
#if HEAD_DIM == 128
                const float k2 = ok2 * inv_om, k3 = ok3 * inv_om;
                const float v2 = ov2 * inv_om, v3 = ov3 * inv_om;
                const float q2 = bf16_bits_to_f32(sh_Q[swz_d_off(qr, 64 + lane)]);
                const float q3 = bf16_bits_to_f32(sh_Q[swz_d_off(qr, 96 + lane)]);
                kn2 += k2 * k2 + k3 * k3;
                dot += q2 * k2 + q3 * k3;
#endif
                kn2 = warp_sum_32(kn2);
                dot = warp_sum_32(dot);
                const float open_disp = sqrtf(fmaxf(0.0f, oQ * inv_om - kn2));
                const float lgt_open = sh_q_ss[qr] * dot + logf(fmaxf(om, 1e-12f));

                sh_row_open[warp][lane] = v0;
                sh_row_open[warp][32 + lane] = v1;
#if HEAD_DIM == 128
                sh_row_open[warp][64 + lane] = v2;
                sh_row_open[warp][96 + lane] = v3;
#endif
                __syncwarp();

                if (r < 8 && gid == r) {
                    const float sc = (lgt_open > mA) ? expf(mA - lgt_open) : 1.0f;
                    const float wt = (lgt_open > mA) ? 1.0f : expf(lgt_open - mA);
                    if (lgt_open > mA) {
                        o0*=sc; o1*=sc; o4*=sc; o5*=sc; o8*=sc; o9*=sc; o12*=sc; o13*=sc;
                        o16*=sc; o17*=sc; o20*=sc; o21*=sc; o24*=sc; o25*=sc; o28*=sc; o29*=sc;
#if HEAD_DIM == 128
                        o32*=sc; o33*=sc; o36*=sc; o37*=sc; o40*=sc; o41*=sc; o44*=sc; o45*=sc;
                        o48*=sc; o49*=sc; o52*=sc; o53*=sc; o56*=sc; o57*=sc; o60*=sc; o61*=sc;
#endif
                        lA = lA * sc + 1.0f;
                        mA = lgt_open;
                    } else {
                        lA += wt;
                    }
                    const int c0 = 2 * t4;
                    o0 += wt * sh_row_open[warp][0 + c0]; o1 += wt * sh_row_open[warp][0 + c0 + 1];
                    o4 += wt * sh_row_open[warp][8 + c0]; o5 += wt * sh_row_open[warp][8 + c0 + 1];
                    o8 += wt * sh_row_open[warp][16 + c0]; o9 += wt * sh_row_open[warp][16 + c0 + 1];
                    o12 += wt * sh_row_open[warp][24 + c0]; o13 += wt * sh_row_open[warp][24 + c0 + 1];
                    o16 += wt * sh_row_open[warp][32 + c0]; o17 += wt * sh_row_open[warp][32 + c0 + 1];
                    o20 += wt * sh_row_open[warp][40 + c0]; o21 += wt * sh_row_open[warp][40 + c0 + 1];
                    o24 += wt * sh_row_open[warp][48 + c0]; o25 += wt * sh_row_open[warp][48 + c0 + 1];
                    o28 += wt * sh_row_open[warp][56 + c0]; o29 += wt * sh_row_open[warp][56 + c0 + 1];
#if HEAD_DIM == 128
                    o32 += wt * sh_row_open[warp][64 + c0]; o33 += wt * sh_row_open[warp][64 + c0 + 1];
                    o36 += wt * sh_row_open[warp][72 + c0]; o37 += wt * sh_row_open[warp][72 + c0 + 1];
                    o40 += wt * sh_row_open[warp][80 + c0]; o41 += wt * sh_row_open[warp][80 + c0 + 1];
                    o44 += wt * sh_row_open[warp][88 + c0]; o45 += wt * sh_row_open[warp][88 + c0 + 1];
                    o48 += wt * sh_row_open[warp][96 + c0]; o49 += wt * sh_row_open[warp][96 + c0 + 1];
                    o52 += wt * sh_row_open[warp][104 + c0]; o53 += wt * sh_row_open[warp][104 + c0 + 1];
                    o56 += wt * sh_row_open[warp][112 + c0]; o57 += wt * sh_row_open[warp][112 + c0 + 1];
                    o60 += wt * sh_row_open[warp][120 + c0]; o61 += wt * sh_row_open[warp][120 + c0 + 1];
#endif
                } else if (r >= 8 && gid == (r - 8)) {
                    const float sc = (lgt_open > mB) ? expf(mB - lgt_open) : 1.0f;
                    const float wt = (lgt_open > mB) ? 1.0f : expf(lgt_open - mB);
                    if (lgt_open > mB) {
                        o2*=sc; o3*=sc; o6*=sc; o7*=sc; o10*=sc; o11*=sc; o14*=sc; o15*=sc;
                        o18*=sc; o19*=sc; o22*=sc; o23*=sc; o26*=sc; o27*=sc; o30*=sc; o31*=sc;
#if HEAD_DIM == 128
                        o34*=sc; o35*=sc; o38*=sc; o39*=sc; o42*=sc; o43*=sc; o46*=sc; o47*=sc;
                        o50*=sc; o51*=sc; o54*=sc; o55*=sc; o58*=sc; o59*=sc; o62*=sc; o63*=sc;
#endif
                        lB = lB * sc + 1.0f;
                        mB = lgt_open;
                    } else {
                        lB += wt;
                    }
                    const int c0 = 2 * t4;
                    o2 += wt * sh_row_open[warp][0 + c0]; o3 += wt * sh_row_open[warp][0 + c0 + 1];
                    o6 += wt * sh_row_open[warp][8 + c0]; o7 += wt * sh_row_open[warp][8 + c0 + 1];
                    o10 += wt * sh_row_open[warp][16 + c0]; o11 += wt * sh_row_open[warp][16 + c0 + 1];
                    o14 += wt * sh_row_open[warp][24 + c0]; o15 += wt * sh_row_open[warp][24 + c0 + 1];
                    o18 += wt * sh_row_open[warp][32 + c0]; o19 += wt * sh_row_open[warp][32 + c0 + 1];
                    o22 += wt * sh_row_open[warp][40 + c0]; o23 += wt * sh_row_open[warp][40 + c0 + 1];
                    o26 += wt * sh_row_open[warp][48 + c0]; o27 += wt * sh_row_open[warp][48 + c0 + 1];
                    o30 += wt * sh_row_open[warp][56 + c0]; o31 += wt * sh_row_open[warp][56 + c0 + 1];
#if HEAD_DIM == 128
                    o34 += wt * sh_row_open[warp][64 + c0]; o35 += wt * sh_row_open[warp][64 + c0 + 1];
                    o38 += wt * sh_row_open[warp][72 + c0]; o39 += wt * sh_row_open[warp][72 + c0 + 1];
                    o42 += wt * sh_row_open[warp][80 + c0]; o43 += wt * sh_row_open[warp][80 + c0 + 1];
                    o46 += wt * sh_row_open[warp][88 + c0]; o47 += wt * sh_row_open[warp][88 + c0 + 1];
                    o50 += wt * sh_row_open[warp][96 + c0]; o51 += wt * sh_row_open[warp][96 + c0 + 1];
                    o54 += wt * sh_row_open[warp][104 + c0]; o55 += wt * sh_row_open[warp][104 + c0 + 1];
                    o58 += wt * sh_row_open[warp][112 + c0]; o59 += wt * sh_row_open[warp][112 + c0 + 1];
                    o62 += wt * sh_row_open[warp][120 + c0]; o63 += wt * sh_row_open[warp][120 + c0 + 1];
#endif
                }
                if (lane == r) {
                    open_st_reg = o_start;
                    open_ln_reg = o_len;
                    open_m_reg = om;
                }
                if (lane == 0 && o_len >= 2) {
                    const float mult_o = softplus_f32(eb0 + eb1 * open_disp);
                    const signed char sgn_o = (mult_o > 0.0f) ? (signed char)1 : (signed char)0;
                    const float key_o = lgt_open + ((sgn_o != 0) ? logf(mult_o) : 0.0f) - logf((float)max(1, o_len));
                    topk_insert_sorted(
                        sh_top_sgn[qr], sh_top_key[qr], sh_top_lgt[qr],
                        sh_top_st[qr], sh_top_ln[qr], sh_top_dp[qr],
                        sgn_o, key_o, lgt_open, o_start, o_len, open_disp
                    );
                }
                __syncwarp();
            };

            if (same_ck) {
                int max_qp = lane_inc_open ? qp_lane : -1;
                #pragma unroll
                for (int off = 16; off >= 1; off >>= 1) {
                    max_qp = max(max_qp, __shfl_xor_sync(0xffffffffu, max_qp, off));
                }
                const int t0 = ck_first << 6;
                const long long ck_base = ((long long)bh * n_ckpt + ck_first) * (2 * HEAD_DIM + 4);
                float u0 = Tail_ckpt[ck_base + lane];
                float u1 = Tail_ckpt[ck_base + 32 + lane];
                float v0 = Tail_ckpt[ck_base + HEAD_DIM + lane];
                float v1 = Tail_ckpt[ck_base + HEAD_DIM + 32 + lane];
                float u2 = 0.0f, u3 = 0.0f, v2 = 0.0f, v3 = 0.0f;
#if HEAD_DIM == 128
                u2 = Tail_ckpt[ck_base + 64 + lane];
                u3 = Tail_ckpt[ck_base + 96 + lane];
                v2 = Tail_ckpt[ck_base + HEAD_DIM + 64 + lane];
                v3 = Tail_ckpt[ck_base + HEAD_DIM + 96 + lane];
#endif
                float om = Tail_ckpt[ck_base + 2 * HEAD_DIM + 0];
                float oQ = Tail_ckpt[ck_base + 2 * HEAD_DIM + 1];
                int o_st = __float_as_int(Tail_ckpt[ck_base + 2 * HEAD_DIM + 2]);
                int o_ln = __float_as_int(Tail_ckpt[ck_base + 2 * HEAD_DIM + 3]);

                for (int t = t0; t <= max_qp; ++t) {
                    const long long bht = (long long)bh * T + t;
                    if ((b_flags[bht] & 3) != 0) {
                        u0 = 0.0f; u1 = 0.0f; v0 = 0.0f; v1 = 0.0f;
#if HEAD_DIM == 128
                        u2 = 0.0f; u3 = 0.0f; v2 = 0.0f; v3 = 0.0f;
#endif
                        om = 0.0f; oQ = 0.0f; o_st = t; o_ln = 0;
                    }
                    const float weff = w_eff_buf[bht];
                    const long long kv_base = (((long long)b * T + t) * H + h) * HEAD_DIM;
                    const float k0 = bf16_bits_to_f32(k_in[kv_base + lane]);
                    const float k1 = bf16_bits_to_f32(k_in[kv_base + 32 + lane]);
                    const float vv0 = bf16_bits_to_f32(v_in[kv_base + lane]);
                    const float vv1 = bf16_bits_to_f32(v_in[kv_base + 32 + lane]);
                    u0 += weff * k0; u1 += weff * k1;
                    v0 += weff * vv0; v1 += weff * vv1;
                    float k2_sum = k0 * k0 + k1 * k1;
#if HEAD_DIM == 128
                    const float k2 = bf16_bits_to_f32(k_in[kv_base + 64 + lane]);
                    const float k3 = bf16_bits_to_f32(k_in[kv_base + 96 + lane]);
                    const float vv2 = bf16_bits_to_f32(v_in[kv_base + 64 + lane]);
                    const float vv3 = bf16_bits_to_f32(v_in[kv_base + 96 + lane]);
                    u2 += weff * k2; u3 += weff * k3;
                    v2 += weff * vv2; v3 += weff * vv3;
                    k2_sum += k2 * k2 + k3 * k3;
#endif
                    const float kn2 = warp_sum_32(k2_sum);
                    om += weff;
                    oQ += weff * kn2;
                    o_ln += 1;

                    unsigned int hit_m = __ballot_sync(0xffffffffu, lane_inc_open && (qp_lane == t));
                    while (hit_m != 0u) {
                        const int r = __ffs((int)hit_m) - 1;
                        hit_m &= (hit_m - 1u);
                        apply_open_row(r, u0, u1, u2, u3, v0, v1, v2, v3, om, oQ, o_st, o_ln);
                    }
                }
            } else {
                unsigned int m_rem = open_mask;
                while (m_rem != 0u) {
                    const int r = __ffs((int)m_rem) - 1;
                    m_rem &= (m_rem - 1u);
                    const int qp_r = sh_q_pos[qw_base + r];
                    float u0, u1, u2, u3, v0, v1, v2, v3, om, oQ;
                    int o_st, o_ln;
                    reconstruct_open_tail_warp(
                        k_in, v_in, Tail_ckpt, b_flags, w_eff_buf,
                        b, h, bh, T, H, n_ckpt, qp_r, 1,
                        u0, u1, u2, u3, v0, v1, v2, v3, om, oQ, o_st, o_ln
                    );
                    apply_open_row(r, u0, u1, u2, u3, v0, v1, v2, v3, om, oQ, o_st, o_ln);
                }
            }
        }

        // 5. 写出 O, lse, scale_ss, n_vis, open_*, top_slot_*
        const float lseA = mA + logf(lA);
        const float lseB = mB + logf(lB);
        const float inv_lA = valA ? (1.0f / lA) : 0.0f;
        const float inv_lB = valB ? (1.0f / lB) : 0.0f;

        if (iq_base + rowA < T_q) {
            const long long obA = (((long long)b * T_q + (iq_base + rowA)) * H + h) * HEAD_DIM;
            const int c0 = 2 * t4;
            out[obA + 0 + c0] = f32_to_bf16_bits(o0 * inv_lA); out[obA + 0 + c0 + 1] = f32_to_bf16_bits(o1 * inv_lA);
            out[obA + 8 + c0] = f32_to_bf16_bits(o4 * inv_lA); out[obA + 8 + c0 + 1] = f32_to_bf16_bits(o5 * inv_lA);
            out[obA + 16 + c0] = f32_to_bf16_bits(o8 * inv_lA); out[obA + 16 + c0 + 1] = f32_to_bf16_bits(o9 * inv_lA);
            out[obA + 24 + c0] = f32_to_bf16_bits(o12 * inv_lA); out[obA + 24 + c0 + 1] = f32_to_bf16_bits(o13 * inv_lA);
            out[obA + 32 + c0] = f32_to_bf16_bits(o16 * inv_lA); out[obA + 32 + c0 + 1] = f32_to_bf16_bits(o17 * inv_lA);
            out[obA + 40 + c0] = f32_to_bf16_bits(o20 * inv_lA); out[obA + 40 + c0 + 1] = f32_to_bf16_bits(o21 * inv_lA);
            out[obA + 48 + c0] = f32_to_bf16_bits(o24 * inv_lA); out[obA + 48 + c0 + 1] = f32_to_bf16_bits(o25 * inv_lA);
            out[obA + 56 + c0] = f32_to_bf16_bits(o28 * inv_lA); out[obA + 56 + c0 + 1] = f32_to_bf16_bits(o29 * inv_lA);
#if HEAD_DIM == 128
            out[obA + 64 + c0] = f32_to_bf16_bits(o32 * inv_lA); out[obA + 64 + c0 + 1] = f32_to_bf16_bits(o33 * inv_lA);
            out[obA + 72 + c0] = f32_to_bf16_bits(o36 * inv_lA); out[obA + 72 + c0 + 1] = f32_to_bf16_bits(o37 * inv_lA);
            out[obA + 80 + c0] = f32_to_bf16_bits(o40 * inv_lA); out[obA + 80 + c0 + 1] = f32_to_bf16_bits(o41 * inv_lA);
            out[obA + 88 + c0] = f32_to_bf16_bits(o44 * inv_lA); out[obA + 88 + c0 + 1] = f32_to_bf16_bits(o45 * inv_lA);
            out[obA + 96 + c0] = f32_to_bf16_bits(o48 * inv_lA); out[obA + 96 + c0 + 1] = f32_to_bf16_bits(o49 * inv_lA);
            out[obA + 104 + c0] = f32_to_bf16_bits(o52 * inv_lA); out[obA + 104 + c0 + 1] = f32_to_bf16_bits(o53 * inv_lA);
            out[obA + 112 + c0] = f32_to_bf16_bits(o56 * inv_lA); out[obA + 112 + c0 + 1] = f32_to_bf16_bits(o57 * inv_lA);
            out[obA + 120 + c0] = f32_to_bf16_bits(o60 * inv_lA); out[obA + 120 + c0 + 1] = f32_to_bf16_bits(o61 * inv_lA);
#endif
        }
        if (iq_base + rowB < T_q) {
            const long long obB = (((long long)b * T_q + (iq_base + rowB)) * H + h) * HEAD_DIM;
            const int c0 = 2 * t4;
            out[obB + 0 + c0] = f32_to_bf16_bits(o2 * inv_lB); out[obB + 0 + c0 + 1] = f32_to_bf16_bits(o3 * inv_lB);
            out[obB + 8 + c0] = f32_to_bf16_bits(o6 * inv_lB); out[obB + 8 + c0 + 1] = f32_to_bf16_bits(o7 * inv_lB);
            out[obB + 16 + c0] = f32_to_bf16_bits(o10 * inv_lB); out[obB + 16 + c0 + 1] = f32_to_bf16_bits(o11 * inv_lB);
            out[obB + 24 + c0] = f32_to_bf16_bits(o14 * inv_lB); out[obB + 24 + c0 + 1] = f32_to_bf16_bits(o15 * inv_lB);
            out[obB + 32 + c0] = f32_to_bf16_bits(o18 * inv_lB); out[obB + 32 + c0 + 1] = f32_to_bf16_bits(o19 * inv_lB);
            out[obB + 40 + c0] = f32_to_bf16_bits(o22 * inv_lB); out[obB + 40 + c0 + 1] = f32_to_bf16_bits(o23 * inv_lB);
            out[obB + 48 + c0] = f32_to_bf16_bits(o26 * inv_lB); out[obB + 48 + c0 + 1] = f32_to_bf16_bits(o27 * inv_lB);
            out[obB + 56 + c0] = f32_to_bf16_bits(o30 * inv_lB); out[obB + 56 + c0 + 1] = f32_to_bf16_bits(o31 * inv_lB);
#if HEAD_DIM == 128
            out[obB + 64 + c0] = f32_to_bf16_bits(o34 * inv_lB); out[obB + 64 + c0 + 1] = f32_to_bf16_bits(o35 * inv_lB);
            out[obB + 72 + c0] = f32_to_bf16_bits(o38 * inv_lB); out[obB + 72 + c0 + 1] = f32_to_bf16_bits(o39 * inv_lB);
            out[obB + 80 + c0] = f32_to_bf16_bits(o42 * inv_lB); out[obB + 80 + c0 + 1] = f32_to_bf16_bits(o43 * inv_lB);
            out[obB + 88 + c0] = f32_to_bf16_bits(o46 * inv_lB); out[obB + 88 + c0 + 1] = f32_to_bf16_bits(o47 * inv_lB);
            out[obB + 96 + c0] = f32_to_bf16_bits(o50 * inv_lB); out[obB + 96 + c0 + 1] = f32_to_bf16_bits(o51 * inv_lB);
            out[obB + 104 + c0] = f32_to_bf16_bits(o54 * inv_lB); out[obB + 104 + c0 + 1] = f32_to_bf16_bits(o55 * inv_lB);
            out[obB + 112 + c0] = f32_to_bf16_bits(o58 * inv_lB); out[obB + 112 + c0 + 1] = f32_to_bf16_bits(o59 * inv_lB);
            out[obB + 120 + c0] = f32_to_bf16_bits(o62 * inv_lB); out[obB + 120 + c0 + 1] = f32_to_bf16_bits(o63 * inv_lB);
#endif
        }

        // 写 lse, open_*, top_* (每 warp 16 行由 lane 0..15 写出)
        if (t4 == 0) {
            sh_q_ss[rowA] = valA ? lseA : 0.0f;
            sh_q_ss[rowB] = valB ? lseB : 0.0f;
            if (iq_base + rowA < T_q) {
                const long long bqhA = ((long long)b * T_q + (iq_base + rowA)) * H + h;
                lse_out[bqhA] = valA ? lseA : 0.0f;
                scale_ss_out[bqhA] = valA ? ssA : 0.0f;
                n_vis_out[bqhA] = valA ? sh_q_nvis[rowA] : 0;
            }
            if (iq_base + rowB < T_q) {
                const long long bqhB = ((long long)b * T_q + (iq_base + rowB)) * H + h;
                lse_out[bqhB] = valB ? lseB : 0.0f;
                scale_ss_out[bqhB] = valB ? ssB : 0.0f;
                n_vis_out[bqhB] = valB ? sh_q_nvis[rowB] : 0;
            }
        }
        __syncwarp();
        if (lane < 16) {
            const int qr = qw_base + lane;
            const int iq = iq_base + qr;
            if (iq < T_q) {
                const long long bqh = ((long long)b * T_q + iq) * H + h;
                const bool vq = (sh_q_valid[qr] != 0);
                const bool io = (sh_q_inc_open[qr] != 0);
                open_start_out[bqh] = (vq && io) ? open_st_reg : -1;
                open_len_out[bqh] = (vq && io) ? open_ln_reg : 0;
                open_m_out[bqh] = (vq && io) ? open_m_reg : 0.0f;
                const float lse_q = sh_q_ss[qr];
                #pragma unroll
                for (int r = 0; r < TOP_K; ++r) {
                    const long long top_off = bqh * TOP_K + r;
                    const int tln = sh_top_ln[qr][r];
                    top_slot_starts[top_off] = sh_top_st[qr][r];
                    top_slot_lens[top_off] = tln;
                    top_slot_alpha[top_off] = (vq && tln >= 2) ? expf(sh_top_lgt[qr][r] - lse_q) : 0.0f;
                    top_slot_disp[top_off] = sh_top_dp[qr][r];
                }
            }
        }
        __syncthreads();
    }
}

#endif

// Kernel 3a-fp32: 反向 Q 侧与开放尾槽梯度（FP32/FP16 路径 + 因果范围剪枝 + CTA 归约）
extern "C" __global__ __launch_bounds__(128, 4) void slot_attn_bwd_q_kernel(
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
    const int* __restrict__ bh_flags,
    const float* __restrict__ K_slot,
    const float* __restrict__ V_slot,
    const float* __restrict__ log_M_slot,
    const int* __restrict__ slot_starts,
    const int* __restrict__ slot_lens,
    const int* __restrict__ slot_ends,
    const int* __restrict__ slot_docs,
    const int* __restrict__ slot_frames,
    const float* __restrict__ Tail_ckpt,
    const unsigned char* __restrict__ b_flags,
    const float* __restrict__ w_eff_buf,
    void* __restrict__ dq_out,
    float* __restrict__ D_q_out,
    float* __restrict__ d_sink_out,
    float* __restrict__ d_gamma_out,
    float* __restrict__ G_k_by_t,
    float* __restrict__ G_v_by_t,
    float* __restrict__ G_c_by_t,
    float* __restrict__ inv_om_by_t,
    int B,
    int T,
    int T_q,
    int H,
    int n_ckpt,
    int has_qidx,
    int has_dtop,
    int dtype_code,
    int direct_store
) {
    __shared__ float sh_K[SLOT_TILE][HEAD_DIM];
    __shared__ float sh_V[SLOT_TILE][HEAD_DIM];
    __shared__ float sh_logM[SLOT_TILE];
    __shared__ int sh_st[SLOT_TILE];
    __shared__ int sh_ln[SLOT_TILE];
    __shared__ int sh_end[SLOT_TILE];
    __shared__ int sh_dc[SLOT_TILE];
    __shared__ int sh_fr[SLOT_TILE];
    __shared__ int sh_top_st[4][TOP_K];
    __shared__ int sh_top_ln[4][TOP_K];
    __shared__ float sh_top_da[4][TOP_K];
    __shared__ float sh_q_lse[4];
    __shared__ float sh_q_ss[4];
    __shared__ float sh_q_Dq[4];
    __shared__ int sh_q_lo[4];
    __shared__ int sh_q_hi[4];
    __shared__ int sh_q_pos[4];
    __shared__ int sh_q_doc[4];
    __shared__ int sh_q_frm[4];
    __shared__ int sh_blk_lo;
    __shared__ int sh_blk_hi;
    __shared__ float sh_dsink_cta;
    __shared__ float sh_dgamma_cta;

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int bh = blockIdx.y;
    const int b = bh / H;
    const int h = bh - b * H;
    const int iq = blockIdx.x * 4 + warp;
    const float inv_sqrt_d = rsqrtf((float)HEAD_DIM);
    (void)B;

    const int s_off = head_offs[bh];
    const int n_closed = head_offs[bh + 1] - s_off;
    const int bflg = bh_flags[bh];
    const bool is_simple = (bflg & 1) != 0;
    const int has_frames = (bflg & 2) ? 1 : 0;

    if (tid == 0) {
        sh_blk_lo = 0x7fffffff;
        sh_blk_hi = 0;
        sh_dsink_cta = 0.0f;
        sh_dgamma_cta = 0.0f;
    }
    if (lane < TOP_K) {
        sh_top_st[warp][lane] = -1;
        sh_top_ln[warp][lane] = 0;
        sh_top_da[warp][lane] = 0.0f;
    }
    __syncthreads();

    bool valid_q = (iq < T_q);
    int q_pos = -1;
    if (valid_q) {
        q_pos = has_qidx ? query_indices[(long long)b * T_q + iq] : iq;
        if (q_pos < 0 || q_pos >= T) valid_q = false;
    }

    const long long bqh = ((long long)b * T_q + iq) * H + h;
    float q0 = 0.0f, q1 = 0.0f, q2 = 0.0f, q3 = 0.0f;
    float do0 = 0.0f, do1 = 0.0f, do2 = 0.0f, do3 = 0.0f;
    int n_vis = 1;

    if (valid_q) {
        const long long q_base = bqh * HEAD_DIM;
        q0 = load_elem(q_in, q_base + lane, dtype_code);
        q1 = load_elem(q_in, q_base + 32 + lane, dtype_code);
        do0 = load_elem(d_out_in, q_base + lane, dtype_code);
        do1 = load_elem(d_out_in, q_base + 32 + lane, dtype_code);
        float d_part = do0 * load_elem(out_in, q_base + lane, dtype_code)
                     + do1 * load_elem(out_in, q_base + 32 + lane, dtype_code);
#if HEAD_DIM == 128
        q2 = load_elem(q_in, q_base + 64 + lane, dtype_code);
        q3 = load_elem(q_in, q_base + 96 + lane, dtype_code);
        do2 = load_elem(d_out_in, q_base + 64 + lane, dtype_code);
        do3 = load_elem(d_out_in, q_base + 96 + lane, dtype_code);
        d_part += do2 * load_elem(out_in, q_base + 64 + lane, dtype_code)
                + do3 * load_elem(out_in, q_base + 96 + lane, dtype_code);
#endif
        float D_q = warp_sum_32(d_part);
        float td = 0.0f;
        if (lane < TOP_K) {
            const long long top_off = bqh * TOP_K + lane;
            sh_top_st[warp][lane] = top_slot_starts[top_off];
            sh_top_ln[warp][lane] = top_slot_lens[top_off];
            const float da = (has_dtop && sh_top_ln[warp][lane] >= 2) ? d_top_alpha[top_off] : 0.0f;
            sh_top_da[warp][lane] = da;
            td = top_slot_alpha[top_off] * da;
        }
        D_q += warp_sum_32(td);
        const float lse = lse_in[bqh];
        n_vis = n_vis_in[bqh];
        if (lane == 0) {
            const int q_doc = doc_id[(long long)b * T + q_pos];
            const int q_frm = frame_id[(long long)b * T + q_pos];
            int q_lo = s_off, q_hi = s_off + n_closed;
            if (is_simple) {
                compute_vis_range_simple(
                    slot_docs, slot_ends, slot_frames,
                    s_off, s_off + n_closed, q_doc, q_pos, q_frm, has_frames,
                    q_lo, q_hi
                );
                atomicMin(&sh_blk_lo, q_lo - s_off);
                atomicMax(&sh_blk_hi, q_hi - s_off);
            } else {
                sh_blk_lo = 0;
                sh_blk_hi = n_closed;
            }
            sh_q_pos[warp] = q_pos;
            sh_q_doc[warp] = q_doc;
            sh_q_frm[warp] = q_frm;
            sh_q_lo[warp] = q_lo;
            sh_q_hi[warp] = q_hi;
            sh_q_lse[warp] = lse;
            sh_q_ss[warp] = scale_ss_in[bqh];
            sh_q_Dq[warp] = D_q;
            D_q_out[bqh] = D_q;
            atomicAdd(&sh_dsink_cta, -expf(sink_sigma[h] - lse) * D_q);
        }
    } else if (iq < T_q && lane == 0) {
        D_q_out[bqh] = 0.0f;
    }
    __syncthreads();

    const int loop_lo = max(0, sh_blk_lo);
    const int loop_hi = min(n_closed, sh_blk_hi);

    float dq0 = 0.0f, dq1 = 0.0f, dq2 = 0.0f, dq3 = 0.0f;
    float d_scale_ss = 0.0f;

    if (valid_q) {
        const long long bt_vec = ((long long)bh * T + q_pos) * HEAD_DIM;
        if (reinterpret_cast<const int*>(open_start_in)[bqh] >= 0) {
            float u0, u1, u2, u3, v0, v1, v2, v3, om;
            int o_start;
            reconstruct_open_tail_warp_noQ(
                k_in, v_in, Tail_ckpt, b_flags, w_eff_buf,
                b, h, bh, T, H, n_ckpt, q_pos, dtype_code,
                u0, u1, u2, u3, v0, v1, v2, v3, om, o_start
            );
            const float inv_om = 1.0f / fmaxf(om, 1e-6f);
            const float ss = sh_q_ss[warp];
            const float lse = sh_q_lse[warp];
            const float D_q = sh_q_Dq[warp];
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
            const float alpha = expf(ss * dot + logf(fmaxf(om, 1e-12f)) - lse);
            const float d_lgt = alpha * (d_alpha - D_q);
            const float d_m_o = d_lgt * inv_om;
            const float ss_dlgt = ss * d_lgt;
            d_scale_ss += d_lgt * dot;

            dq0 += ss_dlgt * ok0;
            dq1 += ss_dlgt * ok1;
            const float dk_o0 = ss_dlgt * q0, dk_o1 = ss_dlgt * q1;
            const float dv_o0 = alpha * do0, dv_o1 = alpha * do1;
            float gc_dot = dk_o0 * ok0 + dk_o1 * ok1 + dv_o0 * ov0 + dv_o1 * ov1;
            if (direct_store) {
                G_k_by_t[bt_vec + lane] = dk_o0;
                G_k_by_t[bt_vec + 32 + lane] = dk_o1;
                G_v_by_t[bt_vec + lane] = dv_o0;
                G_v_by_t[bt_vec + 32 + lane] = dv_o1;
            } else {
                atomicAdd(&G_k_by_t[bt_vec + lane], dk_o0);
                atomicAdd(&G_k_by_t[bt_vec + 32 + lane], dk_o1);
                atomicAdd(&G_v_by_t[bt_vec + lane], dv_o0);
                atomicAdd(&G_v_by_t[bt_vec + 32 + lane], dv_o1);
            }
#if HEAD_DIM == 128
            dq2 += ss_dlgt * ok2;
            dq3 += ss_dlgt * ok3;
            const float dk_o2 = ss_dlgt * q2, dk_o3 = ss_dlgt * q3;
            const float dv_o2 = alpha * do2, dv_o3 = alpha * do3;
            gc_dot += dk_o2 * ok2 + dk_o3 * ok3 + dv_o2 * ov2 + dv_o3 * ov3;
            if (direct_store) {
                G_k_by_t[bt_vec + 64 + lane] = dk_o2;
                G_k_by_t[bt_vec + 96 + lane] = dk_o3;
                G_v_by_t[bt_vec + 64 + lane] = dv_o2;
                G_v_by_t[bt_vec + 96 + lane] = dv_o3;
            } else {
                atomicAdd(&G_k_by_t[bt_vec + 64 + lane], dk_o2);
                atomicAdd(&G_k_by_t[bt_vec + 96 + lane], dk_o3);
                atomicAdd(&G_v_by_t[bt_vec + 64 + lane], dv_o2);
                atomicAdd(&G_v_by_t[bt_vec + 96 + lane], dv_o3);
            }
#endif
            gc_dot = warp_sum_32(gc_dot);
            if (lane == 0) {
                inv_om_by_t[(long long)bh * T + q_pos] = inv_om;
                if (direct_store) {
                    G_c_by_t[(long long)bh * T + q_pos] = d_m_o - gc_dot * inv_om;
                } else {
                    atomicAdd(&G_c_by_t[(long long)bh * T + q_pos], d_m_o - gc_dot * inv_om);
                }
            }
        } else if (direct_store) {
            G_k_by_t[bt_vec + lane] = 0.0f;
            G_k_by_t[bt_vec + 32 + lane] = 0.0f;
            G_v_by_t[bt_vec + lane] = 0.0f;
            G_v_by_t[bt_vec + 32 + lane] = 0.0f;
#if HEAD_DIM == 128
            G_k_by_t[bt_vec + 64 + lane] = 0.0f;
            G_k_by_t[bt_vec + 96 + lane] = 0.0f;
            G_v_by_t[bt_vec + 64 + lane] = 0.0f;
            G_v_by_t[bt_vec + 96 + lane] = 0.0f;
#endif
            if (lane == 0) {
                inv_om_by_t[(long long)bh * T + q_pos] = 0.0f;
                G_c_by_t[(long long)bh * T + q_pos] = 0.0f;
            }
        }
    }

    for (int tile0 = loop_lo; tile0 < loop_hi; tile0 += SLOT_TILE) {
        const int t_cnt = min(SLOT_TILE, loop_hi - tile0);
        for (int idx = tid; idx < t_cnt * HEAD_DIM; idx += 128) {
            const int sl = idx / HEAD_DIM;
            const int d = idx - sl * HEAD_DIM;
            const long long g_idx = (long long)(s_off + tile0 + sl) * HEAD_DIM + d;
            sh_K[sl][d] = K_slot[g_idx];
            sh_V[sl][d] = V_slot[g_idx];
        }
        if (tid < t_cnt) {
            const int gs = s_off + tile0 + tid;
            sh_logM[tid] = log_M_slot[gs];
            sh_st[tid] = slot_starts[gs];
            sh_ln[tid] = slot_lens[gs];
            sh_end[tid] = slot_ends[gs];
            sh_dc[tid] = slot_docs[gs];
            sh_fr[tid] = slot_frames[gs];
        }
        __syncthreads();

        if (valid_q) {
            const int q_lo = sh_q_lo[warp];
            const int q_hi = sh_q_hi[warp];
            const int q_doc = sh_q_doc[warp];
            const int q_frm = sh_q_frm[warp];
            const int qp_w = sh_q_pos[warp];
            const float ss = sh_q_ss[warp];
            const float lse = sh_q_lse[warp];
            const float D_q = sh_q_Dq[warp];
            for (int sl = 0; sl < t_cnt; ++sl) {
                const int gs = s_off + tile0 + sl;
                const bool vis = is_simple
                    ? (gs >= q_lo && gs < q_hi)
                    : (sh_dc[sl] == q_doc && ((sh_end[sl] < qp_w) || (q_frm >= 0 && sh_fr[sl] == q_frm)));
                if (vis) {
                    const int st = sh_st[sl];
                    const int ln = sh_ln[sl];
                    float dot = q0 * sh_K[sl][lane] + q1 * sh_K[sl][32 + lane];
                    float da_v = do0 * sh_V[sl][lane] + do1 * sh_V[sl][32 + lane];
#if HEAD_DIM == 128
                    dot += q2 * sh_K[sl][64 + lane] + q3 * sh_K[sl][96 + lane];
                    da_v += do2 * sh_V[sl][64 + lane] + do3 * sh_V[sl][96 + lane];
#endif
                    dot = warp_sum_32(dot);
                    float d_alpha = warp_sum_32(da_v);
                    if (has_dtop && ln >= 2) {
                        for (int r = 0; r < TOP_K; ++r) {
                            if (sh_top_ln[warp][r] >= 2 && sh_top_st[warp][r] == st) {
                                d_alpha += sh_top_da[warp][r];
                            }
                        }
                    }
                    const float alpha = expf(ss * dot + sh_logM[sl] - lse);
                    const float d_lgt = alpha * (d_alpha - D_q);
                    dq0 += ss * d_lgt * sh_K[sl][lane];
                    dq1 += ss * d_lgt * sh_K[sl][32 + lane];
#if HEAD_DIM == 128
                    dq2 += ss * d_lgt * sh_K[sl][64 + lane];
                    dq3 += ss * d_lgt * sh_K[sl][96 + lane];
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
            atomicAdd(&sh_dgamma_cta, d_scale_ss * logf((float)max(1, n_vis)) * inv_sqrt_d);
        }
    }
    __syncthreads();
    if (tid == 0) {
        if (sh_dsink_cta != 0.0f) atomicAdd(&d_sink_out[h], sh_dsink_cta);
        if (sh_dgamma_cta != 0.0f) atomicAdd(&d_gamma_out[h], sh_dgamma_cta);
    }
}

#if HEAD_DIM == 64
// Kernel 3a-bf16: 原生 BF16 Tensor Core 反向 Q 侧与开放尾槽梯度
// dh=64: BQ=64, BS=16, 128 thr (4 warps x 16 rows x 64 cols -> 32 acc regs)
// dh=128: BQ=64, BS=16, 256 thr (2-warp col-split: 4 pairs x 16 rows x 64 cols -> 32 acc regs, static SMEM <48KB)
#if HEAD_DIM == 64
#define TC_BWDQ_BQ 64
#define TC_BWDQ_THREADS 128
#define TC_BWDQ_MIN_BLK 4
#else
#define TC_BWDQ_BQ 64
#define TC_BWDQ_THREADS 256
#define TC_BWDQ_MIN_BLK 2
#endif
#define TC_BWDQ_BS 16
extern "C" __global__ __launch_bounds__(TC_BWDQ_THREADS, TC_BWDQ_MIN_BLK) void slot_attn_bwd_q_bf16_tc_kernel(
    const unsigned short* __restrict__ q_in,
    const unsigned short* __restrict__ k_in,
    const unsigned short* __restrict__ v_in,
    const unsigned short* __restrict__ out_in,
    const unsigned short* __restrict__ d_out_in,
    const int* __restrict__ query_indices,
    const int* __restrict__ doc_id,
    const int* __restrict__ frame_id,
    const float* __restrict__ sink_sigma,
    const float* __restrict__ lse_in,
    const float* __restrict__ scale_ss_in,
    const int* __restrict__ n_vis_in,
    const int* __restrict__ open_start_in,
    const int* __restrict__ top_slot_starts,
    const int* __restrict__ top_slot_lens,
    const float* __restrict__ top_slot_alpha,
    const float* __restrict__ d_top_alpha,
    const int* __restrict__ head_offs,
    const int* __restrict__ bh_flags,
    const unsigned short* __restrict__ K_slot_bf16,
    const unsigned short* __restrict__ V_slot_bf16,
    const float* __restrict__ log_M_slot,
    const int* __restrict__ slot_starts,
    const int* __restrict__ slot_lens,
    const int* __restrict__ slot_ends,
    const int* __restrict__ slot_docs,
    const int* __restrict__ slot_frames,
    const float* __restrict__ Tail_ckpt,
    const unsigned char* __restrict__ b_flags,
    const float* __restrict__ w_eff_buf,
    unsigned short* __restrict__ dq_out,
    float* __restrict__ D_q_out,
    float* __restrict__ d_sink_out,
    float* __restrict__ d_gamma_out,
    void* __restrict__ G_k_by_t,
    void* __restrict__ G_v_by_t,
    float* __restrict__ G_c_by_t,
    float* __restrict__ inv_om_by_t,
    int B,
    int T,
    int T_q,
    int H,
    int n_ckpt,
    int has_qidx,
    int has_dtop,
    int direct_store,
    int gv_is_bf16
) {
    __shared__ __align__(16) unsigned short sh_Q[TC_BWDQ_BQ * HEAD_DIM];
    __shared__ __align__(16) unsigned short sh_dO[TC_BWDQ_BQ * HEAD_DIM];
    __shared__ __align__(16) unsigned short sh_K[TC_BWDQ_BS * HEAD_DIM];
    __shared__ union {
        uint4 _align16;
        unsigned short sh_V[TC_BWDQ_BS * HEAD_DIM];
        float sh_row_dq[TC_BWDQ_THREADS >> 5][HEAD_DIM];
    } sh_v_dq;
#if HEAD_DIM == 128
    __shared__ float sh_S_part[TC_BWDQ_THREADS >> 6][4][32];
#endif

    __shared__ int sh_q_pos[TC_BWDQ_BQ];
    __shared__ int sh_q_doc[TC_BWDQ_BQ];
    __shared__ int sh_q_frm[TC_BWDQ_BQ];
    __shared__ int sh_q_lo[TC_BWDQ_BQ];
    __shared__ int sh_q_hi[TC_BWDQ_BQ];
    __shared__ float sh_q_lse[TC_BWDQ_BQ];
    __shared__ float sh_q_ss[TC_BWDQ_BQ];
    __shared__ float sh_q_Dq[TC_BWDQ_BQ];
    __shared__ unsigned char sh_q_valid[TC_BWDQ_BQ];
    __shared__ unsigned char sh_q_has_open[TC_BWDQ_BQ];

    __shared__ float sh_logM[TC_BWDQ_BS];
    __shared__ int sh_st[TC_BWDQ_BS];
    __shared__ int sh_ln[TC_BWDQ_BS];
    __shared__ int sh_end[TC_BWDQ_BS];
    __shared__ int sh_dc[TC_BWDQ_BS];
    __shared__ int sh_fr[TC_BWDQ_BS];

    __shared__ int sh_top_st[TC_BWDQ_BQ][TOP_K];
    __shared__ float sh_top_da[TC_BWDQ_BQ][TOP_K];

    __shared__ int sh_blk_lo;
    __shared__ int sh_blk_hi;
    __shared__ float sh_dsink_cta;
    __shared__ float sh_dgamma_cta;

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int gid = lane >> 2;
    const int t4 = lane & 3;
    const int bh = blockIdx.y;
    const int b = bh / H;
    const int h = bh - b * H;
    const int iq_base = blockIdx.x * TC_BWDQ_BQ;
    const float inv_sqrt_d = rsqrtf((float)HEAD_DIM);
    (void)B;

    const int s_off = head_offs[bh];
    const int n_closed = head_offs[bh + 1] - s_off;
    const int s_end = s_off + n_closed;
    const int bflg = bh_flags[bh];
    const bool is_simple = (bflg & 1) != 0;
    const int has_frames = (bflg & 2) ? 1 : 0;

    if (tid == 0) {
        sh_blk_lo = 0x7fffffff;
        sh_blk_hi = 0;
        sh_dsink_cta = 0.0f;
        sh_dgamma_cta = 0.0f;
    }
    if (tid < TC_BWDQ_BQ) {
        const int iq = iq_base + tid;
        bool vq = (iq < T_q);
        int qp = -1;
        if (vq) {
            qp = has_qidx ? query_indices[(long long)b * T_q + iq] : iq;
            if (qp < 0 || qp >= T) vq = false;
        }
        sh_q_valid[tid] = vq ? (unsigned char)1 : (unsigned char)0;
        sh_q_pos[tid] = qp;
        const long long bqh = ((long long)b * T_q + iq) * H + h;
        const int qd = vq ? doc_id[(long long)b * T + qp] : -1;
        const int qf = vq ? frame_id[(long long)b * T + qp] : -1;
        sh_q_doc[tid] = qd;
        sh_q_frm[tid] = qf;
        sh_q_has_open[tid] = (vq && open_start_in[bqh] >= 0) ? (unsigned char)1 : (unsigned char)0;
        sh_q_lse[tid] = vq ? lse_in[bqh] : 0.0f;
        sh_q_ss[tid] = vq ? scale_ss_in[bqh] : 0.0f;

        int q_lo = s_off, q_hi = s_end;
        if (vq) {
            if (is_simple) {
                compute_vis_range_simple(
                    slot_docs, slot_ends, slot_frames,
                    s_off, s_end, qd, qp, qf, has_frames,
                    q_lo, q_hi
                );
                atomicMin(&sh_blk_lo, q_lo - s_off);
                atomicMax(&sh_blk_hi, q_hi - s_off);
            } else {
                sh_blk_lo = 0;
                sh_blk_hi = n_closed;
            }
            for (int r = 0; r < TOP_K; ++r) {
                const long long top_off = bqh * TOP_K + r;
                const int tln = top_slot_lens[top_off];
                sh_top_st[tid][r] = (tln >= 2) ? top_slot_starts[top_off] : -1;
                sh_top_da[tid][r] = (has_dtop && tln >= 2) ? d_top_alpha[top_off] : 0.0f;
            }
        } else {
            for (int r = 0; r < TOP_K; ++r) {
                sh_top_st[tid][r] = -1;
                sh_top_da[tid][r] = 0.0f;
            }
        }
        sh_q_lo[tid] = q_lo;
        sh_q_hi[tid] = q_hi;
    }
    __syncthreads();

    const int vecs_per_row = HEAD_DIM >> 3;
    const bool q_aligned = ((((unsigned long long)q_in) & 15ULL) == 0ULL) && ((((unsigned long long)d_out_in) & 15ULL) == 0ULL);
    for (int idx = tid; idx < TC_BWDQ_BQ * vecs_per_row; idx += TC_BWDQ_THREADS) {
        const int r = idx / vecs_per_row;
        const int c = (idx - r * vecs_per_row) * 8;
        unsigned short* dstQ = &sh_Q[swz_d_off(r, c)];
        unsigned short* dstDO = &sh_dO[swz_d_off(r, c)];
        if (sh_q_valid[r]) {
            const long long q_off = (((long long)b * T_q + (iq_base + r)) * H + h) * HEAD_DIM + c;
            if (q_aligned) {
                *reinterpret_cast<uint4*>(dstQ) = *reinterpret_cast<const uint4*>(q_in + q_off);
                *reinterpret_cast<uint4*>(dstDO) = *reinterpret_cast<const uint4*>(d_out_in + q_off);
            } else {
                #pragma unroll
                for (int j = 0; j < 8; ++j) {
                    dstQ[j] = q_in[q_off + j];
                    dstDO[j] = d_out_in[q_off + j];
                }
            }
        } else {
            *reinterpret_cast<uint4*>(dstQ) = make_uint4(0u, 0u, 0u, 0u);
            *reinterpret_cast<uint4*>(dstDO) = make_uint4(0u, 0u, 0u, 0u);
        }
    }
    // Vectorized D_q computation (uint4 = 8 bf16 per load)
    {
        const bool out_al = ((((unsigned long long)d_out_in | (unsigned long long)out_in) & 15ULL) == 0ULL);
#if HEAD_DIM == 64
        const int qr = tid >> 1;
        const int sub = tid & 1;
        const int n_sub = 2;
        const int shfl_cnt = 1;
#else
        const int qr = tid >> 2;
        const int sub = tid & 3;
        const int n_sub = 4;
        const int shfl_cnt = 2;
#endif
        float dpart = 0.0f;
        const int iq = iq_base + qr;
        const bool vq_r = (sh_q_valid[qr] != 0);
        if (vq_r) {
            const long long bqh = ((long long)b * T_q + iq) * H + h;
            const long long row_off = bqh * HEAD_DIM;
            const int chunk_len = HEAD_DIM / n_sub;
            const int c_start = sub * chunk_len;
            if (out_al) {
                for (int c = c_start; c < c_start + chunk_len; c += 8) {
                    const uint4 vd = *reinterpret_cast<const uint4*>(d_out_in + row_off + c);
                    const uint4 vo = *reinterpret_cast<const uint4*>(out_in + row_off + c);
                    const unsigned int dd[4] = {vd.x, vd.y, vd.z, vd.w};
                    const unsigned int oo[4] = {vo.x, vo.y, vo.z, vo.w};
                    #pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        dpart += bf16_bits_to_f32((unsigned short)(dd[j] & 0xFFFFu)) * bf16_bits_to_f32((unsigned short)(oo[j] & 0xFFFFu));
                        dpart += bf16_bits_to_f32((unsigned short)(dd[j] >> 16)) * bf16_bits_to_f32((unsigned short)(oo[j] >> 16));
                    }
                }
            } else {
                for (int c = c_start; c < c_start + chunk_len; ++c) {
                    dpart += bf16_bits_to_f32(d_out_in[row_off + c]) * bf16_bits_to_f32(out_in[row_off + c]);
                }
            }
        }
        dpart += __shfl_xor_sync(0xffffffffu, dpart, 1);
        if (shfl_cnt == 2) dpart += __shfl_xor_sync(0xffffffffu, dpart, 2);
        if (sub == 0) {
            if (vq_r) {
                const long long bqh = ((long long)b * T_q + iq) * H + h;
                float td = 0.0f;
                if (has_dtop) {
                    for (int r = 0; r < TOP_K; ++r) {
                        if (sh_top_st[qr][r] >= 0) {
                            td += top_slot_alpha[bqh * TOP_K + r] * sh_top_da[qr][r];
                        }
                    }
                }
                const float dq_tot = dpart + td;
                sh_q_Dq[qr] = dq_tot;
                D_q_out[bqh] = dq_tot;
                atomicAdd(&sh_dsink_cta, -expf(sink_sigma[h] - sh_q_lse[qr]) * dq_tot);
            } else {
                sh_q_Dq[qr] = 0.0f;
                if (iq < T_q) {
                    D_q_out[((long long)b * T_q + iq) * H + h] = 0.0f;
                }
            }
        }
    }
    __syncthreads();

    const int loop_lo = max(0, sh_blk_lo);
    const int loop_hi = min(n_closed, sh_blk_hi);
#if HEAD_DIM == 64
    const int qw_base = warp * 16;
    const int d_off = 0;
    const bool is_owner = true;
#else
    const int pair = warp >> 1;
    const int half = warp & 1;
    const int qw_base = pair * 16;
    const int d_off = half * 64;
    const bool is_owner = (half == 0);
#endif
    const int rowA = qw_base + gid;
    const int rowB = qw_base + gid + 8;
    const bool valA = (sh_q_valid[rowA] != 0);
    const bool valB = (sh_q_valid[rowB] != 0);

    float dssA = 0.0f, dssB = 0.0f;
    float dq0=0,dq1=0,dq2=0,dq3=0, dq4=0,dq5=0,dq6=0,dq7=0;
    float dq8=0,dq9=0,dq10=0,dq11=0, dq12=0,dq13=0,dq14=0,dq15=0;
    float dq16=0,dq17=0,dq18=0,dq19=0, dq20=0,dq21=0,dq22=0,dq23=0;
    float dq24=0,dq25=0,dq26=0,dq27=0, dq28=0,dq29=0,dq30=0,dq31=0;

    const int r_a = lane & 15;
    const int c_a = (lane >> 4) * 8;
    const int r_b = (lane & 7) + ((lane >> 4) * 8);
    const int c_b = ((lane >> 3) & 1) * 8;
    const int r_v = lane & 15;
    const int blk_v = (lane >> 4) * 8;
    const bool kv_aligned = ((((unsigned long long)K_slot_bf16) & 15ULL) == 0ULL) && ((((unsigned long long)V_slot_bf16) & 15ULL) == 0ULL);

    for (int tile0 = loop_lo; tile0 < loop_hi; tile0 += TC_BWDQ_BS) {
        const int t_cnt = min(TC_BWDQ_BS, loop_hi - tile0);
        for (int idx = tid; idx < TC_BWDQ_BS * vecs_per_row; idx += TC_BWDQ_THREADS) {
            const int r = idx / vecs_per_row;
            const int c = (idx - r * vecs_per_row) * 8;
            unsigned short* dstK = &sh_K[swz_d_off(r, c)];
            unsigned short* dstV = &sh_v_dq.sh_V[swz_d_off(r, c)];
            if (r < t_cnt) {
                const long long g_off = (long long)(s_off + tile0 + r) * HEAD_DIM + c;
                if (kv_aligned) {
                    *reinterpret_cast<uint4*>(dstK) = *reinterpret_cast<const uint4*>(K_slot_bf16 + g_off);
                    *reinterpret_cast<uint4*>(dstV) = *reinterpret_cast<const uint4*>(V_slot_bf16 + g_off);
                } else {
                    #pragma unroll
                    for (int j = 0; j < 8; ++j) {
                        dstK[j] = K_slot_bf16[g_off + j];
                        dstV[j] = V_slot_bf16[g_off + j];
                    }
                }
            } else {
                *reinterpret_cast<uint4*>(dstK) = make_uint4(0u, 0u, 0u, 0u);
                *reinterpret_cast<uint4*>(dstV) = make_uint4(0u, 0u, 0u, 0u);
            }
        }
        if (tid < t_cnt) {
            const int gs = s_off + tile0 + tid;
            sh_logM[tid] = log_M_slot[gs];
            sh_st[tid] = slot_starts[gs];
            sh_ln[tid] = slot_lens[gs];
            sh_end[tid] = slot_ends[gs];
            sh_dc[tid] = slot_docs[gs];
            sh_fr[tid] = slot_frames[gs];
        }
        __syncthreads();

        float s0=0,s1=0,s2=0,s3=0, s4=0,s5=0,s6=0,s7=0;
        float a0=0,a1=0,a2=0,a3=0, a4=0,a5=0,a6=0,a7=0;
        #pragma unroll
        for (int k = 0; k < 64; k += 16) {
            unsigned int qa0, qa1, qa2, qa3, kb0, kb1, kb2, kb3;
            ldmatrix_x4(qa0, qa1, qa2, qa3, smem_u32(&sh_Q[swz_d_off(qw_base + r_a, d_off + k + c_a)]));
            ldmatrix_x4(kb0, kb1, kb2, kb3, smem_u32(&sh_K[swz_d_off(r_b, d_off + k + c_b)]));
            mma_m16n8k16_bf16(s0,s1,s2,s3, qa0,qa1,qa2,qa3, kb0,kb1, s0,s1,s2,s3);
            mma_m16n8k16_bf16(s4,s5,s6,s7, qa0,qa1,qa2,qa3, kb2,kb3, s4,s5,s6,s7);

            unsigned int doa0, doa1, doa2, doa3, vb0, vb1, vb2, vb3;
            ldmatrix_x4(doa0, doa1, doa2, doa3, smem_u32(&sh_dO[swz_d_off(qw_base + r_a, d_off + k + c_a)]));
            ldmatrix_x4(vb0, vb1, vb2, vb3, smem_u32(&sh_v_dq.sh_V[swz_d_off(r_b, d_off + k + c_b)]));
            mma_m16n8k16_bf16(a0,a1,a2,a3, doa0,doa1,doa2,doa3, vb0,vb1, a0,a1,a2,a3);
            mma_m16n8k16_bf16(a4,a5,a6,a7, doa0,doa1,doa2,doa3, vb2,vb3, a4,a5,a6,a7);
        }
#if HEAD_DIM == 128
        if (half == 0) {
            sh_S_part[pair][0][lane] = s0; sh_S_part[pair][1][lane] = s1;
            sh_S_part[pair][2][lane] = s2; sh_S_part[pair][3][lane] = s3;
        }
        __syncthreads();
        if (half == 1) {
            s0 += sh_S_part[pair][0][lane]; s1 += sh_S_part[pair][1][lane];
            s2 += sh_S_part[pair][2][lane]; s3 += sh_S_part[pair][3][lane];
            sh_S_part[pair][0][lane] = s0; sh_S_part[pair][1][lane] = s1;
            sh_S_part[pair][2][lane] = s2; sh_S_part[pair][3][lane] = s3;
        }
        __syncthreads();
        if (half == 0) {
            s0 = sh_S_part[pair][0][lane]; s1 = sh_S_part[pair][1][lane];
            s2 = sh_S_part[pair][2][lane]; s3 = sh_S_part[pair][3][lane];
            sh_S_part[pair][0][lane] = s4; sh_S_part[pair][1][lane] = s5;
            sh_S_part[pair][2][lane] = s6; sh_S_part[pair][3][lane] = s7;
        }
        __syncthreads();
        if (half == 1) {
            s4 += sh_S_part[pair][0][lane]; s5 += sh_S_part[pair][1][lane];
            s6 += sh_S_part[pair][2][lane]; s7 += sh_S_part[pair][3][lane];
            sh_S_part[pair][0][lane] = s4; sh_S_part[pair][1][lane] = s5;
            sh_S_part[pair][2][lane] = s6; sh_S_part[pair][3][lane] = s7;
        }
        __syncthreads();
        if (half == 0) {
            s4 = sh_S_part[pair][0][lane]; s5 = sh_S_part[pair][1][lane];
            s6 = sh_S_part[pair][2][lane]; s7 = sh_S_part[pair][3][lane];
        }
        __syncthreads();
        if (half == 0) {
            sh_S_part[pair][0][lane] = a0; sh_S_part[pair][1][lane] = a1;
            sh_S_part[pair][2][lane] = a2; sh_S_part[pair][3][lane] = a3;
        }
        __syncthreads();
        if (half == 1) {
            a0 += sh_S_part[pair][0][lane]; a1 += sh_S_part[pair][1][lane];
            a2 += sh_S_part[pair][2][lane]; a3 += sh_S_part[pair][3][lane];
            sh_S_part[pair][0][lane] = a0; sh_S_part[pair][1][lane] = a1;
            sh_S_part[pair][2][lane] = a2; sh_S_part[pair][3][lane] = a3;
        }
        __syncthreads();
        if (half == 0) {
            a0 = sh_S_part[pair][0][lane]; a1 = sh_S_part[pair][1][lane];
            a2 = sh_S_part[pair][2][lane]; a3 = sh_S_part[pair][3][lane];
            sh_S_part[pair][0][lane] = a4; sh_S_part[pair][1][lane] = a5;
            sh_S_part[pair][2][lane] = a6; sh_S_part[pair][3][lane] = a7;
        }
        __syncthreads();
        if (half == 1) {
            a4 += sh_S_part[pair][0][lane]; a5 += sh_S_part[pair][1][lane];
            a6 += sh_S_part[pair][2][lane]; a7 += sh_S_part[pair][3][lane];
            sh_S_part[pair][0][lane] = a4; sh_S_part[pair][1][lane] = a5;
            sh_S_part[pair][2][lane] = a6; sh_S_part[pair][3][lane] = a7;
        }
        __syncthreads();
        if (half == 0) {
            a4 = sh_S_part[pair][0][lane]; a5 = sh_S_part[pair][1][lane];
            a6 = sh_S_part[pair][2][lane]; a7 = sh_S_part[pair][3][lane];
        }
#endif

        const int sl0 = 2 * t4, sl1 = 2 * t4 + 1, sl2 = 8 + 2 * t4, sl3 = 8 + 2 * t4 + 1;
        auto eval_dlgt = [&](bool vq, int qr, int sl, float dot_v, float da_v, float& dss_acc) -> float {
            if (!vq || sl >= t_cnt) return 0.0f;
            const int gs = s_off + tile0 + sl;
            const bool vis = is_simple
                ? (gs >= sh_q_lo[qr] && gs < sh_q_hi[qr])
                : (sh_dc[sl] == sh_q_doc[qr] && ((sh_end[sl] < sh_q_pos[qr]) || (sh_q_frm[qr] >= 0 && sh_fr[sl] == sh_q_frm[qr])));
            if (!vis) return 0.0f;
            float d_alpha = da_v;
            if (has_dtop && sh_ln[sl] >= 2) {
                const int st = sh_st[sl];
                for (int r = 0; r < TOP_K; ++r) {
                    if (sh_top_st[qr][r] == st) d_alpha += sh_top_da[qr][r];
                }
            }
            const float ss = sh_q_ss[qr];
            const float alpha = ex2_fast((ss * dot_v + sh_logM[sl] - sh_q_lse[qr]) * LOG2E);
            const float d_lgt = alpha * (d_alpha - sh_q_Dq[qr]);
            dss_acc += d_lgt * dot_v;
            return ss * d_lgt;
        };

        const float dsA0 = eval_dlgt(valA, rowA, sl0, s0, a0, dssA);
        const float dsA1 = eval_dlgt(valA, rowA, sl1, s1, a1, dssA);
        const float dsA2 = eval_dlgt(valA, rowA, sl2, s4, a4, dssA);
        const float dsA3 = eval_dlgt(valA, rowA, sl3, s5, a5, dssA);

        const float dsB0 = eval_dlgt(valB, rowB, sl0, s2, a2, dssB);
        const float dsB1 = eval_dlgt(valB, rowB, sl1, s3, a3, dssB);
        const float dsB2 = eval_dlgt(valB, rowB, sl2, s6, a6, dssB);
        const float dsB3 = eval_dlgt(valB, rowB, sl3, s7, a7, dssB);

        const unsigned int sp0 = pack_bf16x2(dsA0, dsA1);
        const unsigned int sp1 = pack_bf16x2(dsB0, dsB1);
        const unsigned int sp2 = pack_bf16x2(dsA2, dsA3);
        const unsigned int sp3 = pack_bf16x2(dsB2, dsB3);

        unsigned int kb0, kb1, kb2, kb3;
        ldmatrix_x4_trans(kb0, kb1, kb2, kb3, smem_u32(&sh_K[swz_d_off(r_v, d_off + 0 + blk_v)]));
        mma_m16n8k16_bf16(dq0,dq1,dq2,dq3, sp0,sp1,sp2,sp3, kb0,kb1, dq0,dq1,dq2,dq3);
        mma_m16n8k16_bf16(dq4,dq5,dq6,dq7, sp0,sp1,sp2,sp3, kb2,kb3, dq4,dq5,dq6,dq7);
        ldmatrix_x4_trans(kb0, kb1, kb2, kb3, smem_u32(&sh_K[swz_d_off(r_v, d_off + 16 + blk_v)]));
        mma_m16n8k16_bf16(dq8,dq9,dq10,dq11, sp0,sp1,sp2,sp3, kb0,kb1, dq8,dq9,dq10,dq11);
        mma_m16n8k16_bf16(dq12,dq13,dq14,dq15, sp0,sp1,sp2,sp3, kb2,kb3, dq12,dq13,dq14,dq15);
        ldmatrix_x4_trans(kb0, kb1, kb2, kb3, smem_u32(&sh_K[swz_d_off(r_v, d_off + 32 + blk_v)]));
        mma_m16n8k16_bf16(dq16,dq17,dq18,dq19, sp0,sp1,sp2,sp3, kb0,kb1, dq16,dq17,dq18,dq19);
        mma_m16n8k16_bf16(dq20,dq21,dq22,dq23, sp0,sp1,sp2,sp3, kb2,kb3, dq20,dq21,dq22,dq23);
        ldmatrix_x4_trans(kb0, kb1, kb2, kb3, smem_u32(&sh_K[swz_d_off(r_v, d_off + 48 + blk_v)]));
        mma_m16n8k16_bf16(dq24,dq25,dq26,dq27, sp0,sp1,sp2,sp3, kb0,kb1, dq24,dq25,dq26,dq27);
        mma_m16n8k16_bf16(dq28,dq29,dq30,dq31, sp0,sp1,sp2,sp3, kb2,kb3, dq28,dq29,dq30,dq31);
        __syncthreads();
    }

    // 开放尾槽部分梯度（复写 G_k/G_v/G_c/inv_om 由 owner warp 执行；direct_store=1 免 atomic）
    const bool lane_has_open = (lane < 16) && (sh_q_has_open[qw_base + lane] != 0);
    unsigned int open_mask = __ballot_sync(0xffffffffu, lane_has_open);
#if HEAD_DIM == 64
    // 4-warp 协同分块扫描（has_qidx == 0 时 4 个 warp 各扫 16 个 token，消除 warp 3 独跑 64 步!）
    if (has_qidx == 0 && __syncthreads_or(open_mask != 0u)) {
        const int ck_cta = iq_base >> 6;
        const int t0_cta = ck_cta << 6;
        const int t_hi_cta = min(T, min(T_q, iq_base + 64)) - 1;
        float* sh_wsum = reinterpret_cast<float*>(sh_K); // 3 * 130 * 4 = 1,560 B <= 2,048 B
        const int t_w0 = t0_cta + warp * 16;
        const int t_w1 = min(t_hi_cta, t_w0 + 15);
        const long long ck_base = ((long long)bh * n_ckpt + ck_cta) * (2 * HEAD_DIM + 4);

        float su0 = 0.0f, su1 = 0.0f, sv0 = 0.0f, sv1 = 0.0f, som = 0.0f;
        int so_st = t_w0, w_rst = 0;
        if (warp == 0) {
            su0 = Tail_ckpt[ck_base + lane];
            su1 = Tail_ckpt[ck_base + 32 + lane];
            sv0 = Tail_ckpt[ck_base + HEAD_DIM + lane];
            sv1 = Tail_ckpt[ck_base + HEAD_DIM + 32 + lane];
            som = Tail_ckpt[ck_base + 2 * HEAD_DIM + 0];
            so_st = __float_as_int(Tail_ckpt[ck_base + 2 * HEAD_DIM + 2]);
            w_rst = 1;
        }
        if (warp < 3 && t_w0 <= t_w1) {
            for (int t = t_w0; t <= t_w1; ++t) {
                const long long bht = (long long)bh * T + t;
                if ((b_flags[bht] & 3) != 0) {
                    su0 = 0.0f; su1 = 0.0f; sv0 = 0.0f; sv1 = 0.0f;
                    som = 0.0f; so_st = t; w_rst = 1;
                }
                const float weff = w_eff_buf[bht];
                const long long kv_base = (((long long)b * T + t) * H + h) * HEAD_DIM;
                su0 += weff * bf16_bits_to_f32(k_in[kv_base + lane]);
                su1 += weff * bf16_bits_to_f32(k_in[kv_base + 32 + lane]);
                sv0 += weff * bf16_bits_to_f32(v_in[kv_base + lane]);
                sv1 += weff * bf16_bits_to_f32(v_in[kv_base + 32 + lane]);
                som += weff;
            }
        }
        if (warp < 3) {
            float* dst = sh_wsum + warp * 131;
            dst[lane] = su0; dst[32 + lane] = su1;
            dst[64 + lane] = sv0; dst[96 + lane] = sv1;
            if (lane == 0) {
                dst[128] = som;
                dst[129] = __int_as_float(so_st);
                dst[130] = __int_as_float(w_rst);
            }
        }
        __syncthreads();

        if (open_mask != 0u) {
            const int qp_lane = (lane < 16) ? sh_q_pos[qw_base + lane] : 0;
            float u0 = 0.0f, u1 = 0.0f, v0 = 0.0f, v1 = 0.0f, om = 0.0f;
            int o_st = t_w0;
            if (warp == 0) {
                u0 = Tail_ckpt[ck_base + lane];
                u1 = Tail_ckpt[ck_base + 32 + lane];
                v0 = Tail_ckpt[ck_base + HEAD_DIM + lane];
                v1 = Tail_ckpt[ck_base + HEAD_DIM + 32 + lane];
                om = Tail_ckpt[ck_base + 2 * HEAD_DIM + 0];
                o_st = __float_as_int(Tail_ckpt[ck_base + 2 * HEAD_DIM + 2]);
            } else {
                for (int pw = warp - 1; pw >= 0; --pw) {
                    const float* src = sh_wsum + pw * 131;
                    u0 += src[lane]; u1 += src[32 + lane];
                    v0 += src[64 + lane]; v1 += src[96 + lane];
                    om += src[128];
                    if (__float_as_int(src[130]) != 0) {
                        o_st = __float_as_int(src[129]);
                        break;
                    }
                }
            }
            int max_qp_w = lane_has_open ? qp_lane : -1;
            #pragma unroll
            for (int off = 16; off >= 1; off >>= 1) max_qp_w = max(max_qp_w, __shfl_xor_sync(0xffffffffu, max_qp_w, off));
            for (int t = t_w0; t <= max_qp_w; ++t) {
                const long long bht = (long long)bh * T + t;
                if ((b_flags[bht] & 3) != 0) {
                    u0 = 0.0f; u1 = 0.0f; v0 = 0.0f; v1 = 0.0f;
                    om = 0.0f; o_st = t;
                }
                const float weff = w_eff_buf[bht];
                const long long kv_base = (((long long)b * T + t) * H + h) * HEAD_DIM;
                u0 += weff * bf16_bits_to_f32(k_in[kv_base + lane]);
                u1 += weff * bf16_bits_to_f32(k_in[kv_base + 32 + lane]);
                v0 += weff * bf16_bits_to_f32(v_in[kv_base + lane]);
                v1 += weff * bf16_bits_to_f32(v_in[kv_base + 32 + lane]);
                om += weff;
                unsigned int hit_m = __ballot_sync(0xffffffffu, lane_has_open && (qp_lane == t));
                while (hit_m != 0u) {
                    const int r = __ffs((int)hit_m) - 1;
                    hit_m &= (hit_m - 1u);
                    const int qr = qw_base + r;
                    const float inv_om = 1.0f / fmaxf(om, 1e-6f);
                    const float ok0 = u0 * inv_om, ok1 = u1 * inv_om;
                    const float ov0 = v0 * inv_om, ov1 = v1 * inv_om;
                    const float q0 = bf16_bits_to_f32(sh_Q[swz_d_off(qr, lane)]);
                    const float q1 = bf16_bits_to_f32(sh_Q[swz_d_off(qr, 32 + lane)]);
                    const float do0 = bf16_bits_to_f32(sh_dO[swz_d_off(qr, lane)]);
                    const float do1 = bf16_bits_to_f32(sh_dO[swz_d_off(qr, 32 + lane)]);
                    const float dot = warp_sum_32(q0 * ok0 + q1 * ok1);
                    float d_alpha = warp_sum_32(do0 * ov0 + do1 * ov1);
                    if (has_dtop) {
                        for (int k = 0; k < TOP_K; ++k) {
                            if (sh_top_st[qr][k] == o_st) d_alpha += sh_top_da[qr][k];
                        }
                    }
                    const float ss = sh_q_ss[qr];
                    const float lse = sh_q_lse[qr];
                    const float Dq = sh_q_Dq[qr];
                    const float alpha = ex2_fast((ss * dot + logf(fmaxf(om, 1e-12f)) - lse) * LOG2E);
                    const float d_lgt = alpha * (d_alpha - Dq);
                    const float ss_dlgt = ss * d_lgt;
                    sh_v_dq.sh_row_dq[warp][lane] = ss_dlgt * ok0;
                    sh_v_dq.sh_row_dq[warp][32 + lane] = ss_dlgt * ok1;
                    const float dk_o0 = ss_dlgt * q0, dk_o1 = ss_dlgt * q1;
                    const float dv_o0 = alpha * do0, dv_o1 = alpha * do1;
                    const float gc_dot = warp_sum_32(dk_o0 * ok0 + dk_o1 * ok1 + dv_o0 * ov0 + dv_o1 * ov1);
                    const long long bt_vec = ((long long)bh * T + t) * HEAD_DIM;
                    if (direct_store) {
                        if (gv_is_bf16) {
                            unsigned short* gk_bf = reinterpret_cast<unsigned short*>(G_k_by_t);
                            unsigned short* gv_bf = reinterpret_cast<unsigned short*>(G_v_by_t);
                            gk_bf[bt_vec + lane] = f32_to_bf16_bits(dk_o0);
                            gk_bf[bt_vec + 32 + lane] = f32_to_bf16_bits(dk_o1);
                            gv_bf[bt_vec + lane] = f32_to_bf16_bits(dv_o0);
                            gv_bf[bt_vec + 32 + lane] = f32_to_bf16_bits(dv_o1);
                        } else {
                            float* gk_fp = reinterpret_cast<float*>(G_k_by_t);
                            float* gv_fp = reinterpret_cast<float*>(G_v_by_t);
                            gk_fp[bt_vec + lane] = dk_o0;
                            gk_fp[bt_vec + 32 + lane] = dk_o1;
                            gv_fp[bt_vec + lane] = dv_o0;
                            gv_fp[bt_vec + 32 + lane] = dv_o1;
                        }
                    } else {
                        float* gk_fp = reinterpret_cast<float*>(G_k_by_t);
                        float* gv_fp = reinterpret_cast<float*>(G_v_by_t);
                        atomicAdd(&gk_fp[bt_vec + lane], dk_o0);
                        atomicAdd(&gk_fp[bt_vec + 32 + lane], dk_o1);
                        atomicAdd(&gv_fp[bt_vec + lane], dv_o0);
                        atomicAdd(&gv_fp[bt_vec + 32 + lane], dv_o1);
                    }
                    if (lane == 0) {
                        inv_om_by_t[(long long)bh * T + t] = inv_om;
                        if (direct_store) {
                            G_c_by_t[(long long)bh * T + t] = d_lgt * inv_om - gc_dot * inv_om;
                        } else {
                            atomicAdd(&G_c_by_t[(long long)bh * T + t], d_lgt * inv_om - gc_dot * inv_om);
                        }
                    }
                    __syncwarp();
                    if (r < 8 && gid == r) {
                        if (t4 == 0) dssA += d_lgt * dot;
                        const int c0 = d_off + 2 * t4;
                        dq0 += sh_v_dq.sh_row_dq[warp][c0 + 0];  dq1 += sh_v_dq.sh_row_dq[warp][c0 + 1];
                        dq4 += sh_v_dq.sh_row_dq[warp][c0 + 8];  dq5 += sh_v_dq.sh_row_dq[warp][c0 + 9];
                        dq8 += sh_v_dq.sh_row_dq[warp][c0 + 16]; dq9 += sh_v_dq.sh_row_dq[warp][c0 + 17];
                        dq12+= sh_v_dq.sh_row_dq[warp][c0 + 24]; dq13+= sh_v_dq.sh_row_dq[warp][c0 + 25];
                        dq16+= sh_v_dq.sh_row_dq[warp][c0 + 32]; dq17+= sh_v_dq.sh_row_dq[warp][c0 + 33];
                        dq20+= sh_v_dq.sh_row_dq[warp][c0 + 40]; dq21+= sh_v_dq.sh_row_dq[warp][c0 + 41];
                        dq24+= sh_v_dq.sh_row_dq[warp][c0 + 48]; dq25+= sh_v_dq.sh_row_dq[warp][c0 + 49];
                        dq28+= sh_v_dq.sh_row_dq[warp][c0 + 56]; dq29+= sh_v_dq.sh_row_dq[warp][c0 + 57];
                    } else if (r >= 8 && gid == (r - 8)) {
                        if (t4 == 0) dssB += d_lgt * dot;
                        const int c0 = d_off + 2 * t4;
                        dq2 += sh_v_dq.sh_row_dq[warp][c0 + 0];  dq3 += sh_v_dq.sh_row_dq[warp][c0 + 1];
                        dq6 += sh_v_dq.sh_row_dq[warp][c0 + 8];  dq7 += sh_v_dq.sh_row_dq[warp][c0 + 9];
                        dq10+= sh_v_dq.sh_row_dq[warp][c0 + 16]; dq11+= sh_v_dq.sh_row_dq[warp][c0 + 17];
                        dq14+= sh_v_dq.sh_row_dq[warp][c0 + 24]; dq15+= sh_v_dq.sh_row_dq[warp][c0 + 25];
                        dq18+= sh_v_dq.sh_row_dq[warp][c0 + 32]; dq19+= sh_v_dq.sh_row_dq[warp][c0 + 33];
                        dq22+= sh_v_dq.sh_row_dq[warp][c0 + 40]; dq23+= sh_v_dq.sh_row_dq[warp][c0 + 41];
                        dq26+= sh_v_dq.sh_row_dq[warp][c0 + 48]; dq27+= sh_v_dq.sh_row_dq[warp][c0 + 49];
                        dq30+= sh_v_dq.sh_row_dq[warp][c0 + 56]; dq31+= sh_v_dq.sh_row_dq[warp][c0 + 57];
                    }
                    __syncwarp();
                }
            }
        }
    } else if (has_qidx != 0 && open_mask != 0u) {
#else
    if (open_mask != 0u) {
#endif
        const int r_first = __ffs((int)open_mask) - 1;
        const int qp_lane = (lane < 16) ? sh_q_pos[qw_base + lane] : 0;
        const int ck_first = __shfl_sync(0xffffffffu, qp_lane, r_first) >> 6;
        const bool same_ck = __all_sync(0xffffffffu, (!lane_has_open) || ((qp_lane >> 6) == ck_first));

        auto apply_open_bwd_row = [&](int r, int qp_r, float u0, float u1, float u2, float u3,
                                      float v0, float v1, float v2, float v3,
                                      float om, int o_start) {
            const int qr = qw_base + r;
            const float inv_om = 1.0f / fmaxf(om, 1e-6f);
            const float ok0 = u0 * inv_om, ok1 = u1 * inv_om;
            const float ov0 = v0 * inv_om, ov1 = v1 * inv_om;
            const float q0 = bf16_bits_to_f32(sh_Q[swz_d_off(qr, lane)]);
            const float q1 = bf16_bits_to_f32(sh_Q[swz_d_off(qr, 32 + lane)]);
            const float do0 = bf16_bits_to_f32(sh_dO[swz_d_off(qr, lane)]);
            const float do1 = bf16_bits_to_f32(sh_dO[swz_d_off(qr, 32 + lane)]);
            float dot = q0 * ok0 + q1 * ok1;
            float da_v = do0 * ov0 + do1 * ov1;
#if HEAD_DIM == 128
            const float ok2 = u2 * inv_om, ok3 = u3 * inv_om;
            const float ov2 = v2 * inv_om, ov3 = v3 * inv_om;
            const float q2 = bf16_bits_to_f32(sh_Q[swz_d_off(qr, 64 + lane)]);
            const float q3 = bf16_bits_to_f32(sh_Q[swz_d_off(qr, 96 + lane)]);
            const float do2 = bf16_bits_to_f32(sh_dO[swz_d_off(qr, 64 + lane)]);
            const float do3 = bf16_bits_to_f32(sh_dO[swz_d_off(qr, 96 + lane)]);
            dot += q2 * ok2 + q3 * ok3;
            da_v += do2 * ov2 + do3 * ov3;
#endif
            dot = warp_sum_32(dot);
            float d_alpha = warp_sum_32(da_v);
            if (has_dtop) {
                for (int k = 0; k < TOP_K; ++k) {
                    if (sh_top_st[qr][k] == o_start) d_alpha += sh_top_da[qr][k];
                }
            }
            const float ss = sh_q_ss[qr];
            const float lse = sh_q_lse[qr];
            const float Dq = sh_q_Dq[qr];
            const float alpha = ex2_fast((ss * dot + logf(fmaxf(om, 1e-12f)) - lse) * LOG2E);
            const float d_lgt = alpha * (d_alpha - Dq);
            const float d_m_o = d_lgt * inv_om;
            const float ss_dlgt = ss * d_lgt;

            sh_v_dq.sh_row_dq[warp][lane] = ss_dlgt * ok0;
            sh_v_dq.sh_row_dq[warp][32 + lane] = ss_dlgt * ok1;
#if HEAD_DIM == 128
            sh_v_dq.sh_row_dq[warp][64 + lane] = ss_dlgt * ok2;
            sh_v_dq.sh_row_dq[warp][96 + lane] = ss_dlgt * ok3;
#endif
            if (is_owner) {
                const float dk_o0 = ss_dlgt * q0, dk_o1 = ss_dlgt * q1;
                const float dv_o0 = alpha * do0, dv_o1 = alpha * do1;
                float gc_dot = dk_o0 * ok0 + dk_o1 * ok1 + dv_o0 * ov0 + dv_o1 * ov1;
                const long long bt_vec = ((long long)bh * T + qp_r) * HEAD_DIM;
                if (direct_store) {
                    if (gv_is_bf16) {
                        unsigned short* gk_bf = reinterpret_cast<unsigned short*>(G_k_by_t);
                        unsigned short* gv_bf = reinterpret_cast<unsigned short*>(G_v_by_t);
                        gk_bf[bt_vec + lane] = f32_to_bf16_bits(dk_o0);
                        gk_bf[bt_vec + 32 + lane] = f32_to_bf16_bits(dk_o1);
                        gv_bf[bt_vec + lane] = f32_to_bf16_bits(dv_o0);
                        gv_bf[bt_vec + 32 + lane] = f32_to_bf16_bits(dv_o1);
                    } else {
                        float* gk_fp = reinterpret_cast<float*>(G_k_by_t);
                        float* gv_fp = reinterpret_cast<float*>(G_v_by_t);
                        gk_fp[bt_vec + lane] = dk_o0;
                        gk_fp[bt_vec + 32 + lane] = dk_o1;
                        gv_fp[bt_vec + lane] = dv_o0;
                        gv_fp[bt_vec + 32 + lane] = dv_o1;
                    }
                } else {
                    float* gk_fp = reinterpret_cast<float*>(G_k_by_t);
                    float* gv_fp = reinterpret_cast<float*>(G_v_by_t);
                    atomicAdd(&gk_fp[bt_vec + lane], dk_o0);
                    atomicAdd(&gk_fp[bt_vec + 32 + lane], dk_o1);
                    atomicAdd(&gv_fp[bt_vec + lane], dv_o0);
                    atomicAdd(&gv_fp[bt_vec + 32 + lane], dv_o1);
                }
#if HEAD_DIM == 128
                const float dk_o2 = ss_dlgt * q2, dk_o3 = ss_dlgt * q3;
                const float dv_o2 = alpha * do2, dv_o3 = alpha * do3;
                gc_dot += dk_o2 * ok2 + dk_o3 * ok3 + dv_o2 * ov2 + dv_o3 * ov3;
                if (direct_store) {
                    if (gv_is_bf16) {
                        unsigned short* gk_bf = reinterpret_cast<unsigned short*>(G_k_by_t);
                        unsigned short* gv_bf = reinterpret_cast<unsigned short*>(G_v_by_t);
                        gk_bf[bt_vec + 64 + lane] = f32_to_bf16_bits(dk_o2);
                        gk_bf[bt_vec + 96 + lane] = f32_to_bf16_bits(dk_o3);
                        gv_bf[bt_vec + 64 + lane] = f32_to_bf16_bits(dv_o2);
                        gv_bf[bt_vec + 96 + lane] = f32_to_bf16_bits(dv_o3);
                    } else {
                        float* gk_fp = reinterpret_cast<float*>(G_k_by_t);
                        float* gv_fp = reinterpret_cast<float*>(G_v_by_t);
                        gk_fp[bt_vec + 64 + lane] = dk_o2;
                        gk_fp[bt_vec + 96 + lane] = dk_o3;
                        gv_fp[bt_vec + 64 + lane] = dv_o2;
                        gv_fp[bt_vec + 96 + lane] = dv_o3;
                    }
                } else {
                    float* gk_fp = reinterpret_cast<float*>(G_k_by_t);
                    float* gv_fp = reinterpret_cast<float*>(G_v_by_t);
                    atomicAdd(&gk_fp[bt_vec + 64 + lane], dk_o2);
                    atomicAdd(&gk_fp[bt_vec + 96 + lane], dk_o3);
                    atomicAdd(&gv_fp[bt_vec + 64 + lane], dv_o2);
                    atomicAdd(&gv_fp[bt_vec + 96 + lane], dv_o3);
                }
#endif
                gc_dot = warp_sum_32(gc_dot);
                if (lane == 0) {
                    inv_om_by_t[(long long)bh * T + qp_r] = inv_om;
                    if (direct_store) {
                        G_c_by_t[(long long)bh * T + qp_r] = d_m_o - gc_dot * inv_om;
                    } else {
                        atomicAdd(&G_c_by_t[(long long)bh * T + qp_r], d_m_o - gc_dot * inv_om);
                    }
                }
            }
            __syncwarp();

            if (r < 8 && gid == r) {
                if (t4 == 0) dssA += d_lgt * dot;
                const int c0 = d_off + 2 * t4;
                dq0 += sh_v_dq.sh_row_dq[warp][c0 + 0];  dq1 += sh_v_dq.sh_row_dq[warp][c0 + 1];
                dq4 += sh_v_dq.sh_row_dq[warp][c0 + 8];  dq5 += sh_v_dq.sh_row_dq[warp][c0 + 9];
                dq8 += sh_v_dq.sh_row_dq[warp][c0 + 16]; dq9 += sh_v_dq.sh_row_dq[warp][c0 + 17];
                dq12+= sh_v_dq.sh_row_dq[warp][c0 + 24]; dq13+= sh_v_dq.sh_row_dq[warp][c0 + 25];
                dq16+= sh_v_dq.sh_row_dq[warp][c0 + 32]; dq17+= sh_v_dq.sh_row_dq[warp][c0 + 33];
                dq20+= sh_v_dq.sh_row_dq[warp][c0 + 40]; dq21+= sh_v_dq.sh_row_dq[warp][c0 + 41];
                dq24+= sh_v_dq.sh_row_dq[warp][c0 + 48]; dq25+= sh_v_dq.sh_row_dq[warp][c0 + 49];
                dq28+= sh_v_dq.sh_row_dq[warp][c0 + 56]; dq29+= sh_v_dq.sh_row_dq[warp][c0 + 57];
            } else if (r >= 8 && gid == (r - 8)) {
                if (t4 == 0) dssB += d_lgt * dot;
                const int c0 = d_off + 2 * t4;
                dq2 += sh_v_dq.sh_row_dq[warp][c0 + 0];  dq3 += sh_v_dq.sh_row_dq[warp][c0 + 1];
                dq6 += sh_v_dq.sh_row_dq[warp][c0 + 8];  dq7 += sh_v_dq.sh_row_dq[warp][c0 + 9];
                dq10+= sh_v_dq.sh_row_dq[warp][c0 + 16]; dq11+= sh_v_dq.sh_row_dq[warp][c0 + 17];
                dq14+= sh_v_dq.sh_row_dq[warp][c0 + 24]; dq15+= sh_v_dq.sh_row_dq[warp][c0 + 25];
                dq18+= sh_v_dq.sh_row_dq[warp][c0 + 32]; dq19+= sh_v_dq.sh_row_dq[warp][c0 + 33];
                dq22+= sh_v_dq.sh_row_dq[warp][c0 + 40]; dq23+= sh_v_dq.sh_row_dq[warp][c0 + 41];
                dq26+= sh_v_dq.sh_row_dq[warp][c0 + 48]; dq27+= sh_v_dq.sh_row_dq[warp][c0 + 49];
                dq30+= sh_v_dq.sh_row_dq[warp][c0 + 56]; dq31+= sh_v_dq.sh_row_dq[warp][c0 + 57];
            }
            __syncwarp();
        };

        if (same_ck) {
            int max_qp = lane_has_open ? qp_lane : -1;
            #pragma unroll
            for (int off = 16; off >= 1; off >>= 1) {
                max_qp = max(max_qp, __shfl_xor_sync(0xffffffffu, max_qp, off));
            }
            const int t0 = ck_first << 6;
            const long long ck_base = ((long long)bh * n_ckpt + ck_first) * (2 * HEAD_DIM + 4);
            float u0 = Tail_ckpt[ck_base + lane];
            float u1 = Tail_ckpt[ck_base + 32 + lane];
            float v0 = Tail_ckpt[ck_base + HEAD_DIM + lane];
            float v1 = Tail_ckpt[ck_base + HEAD_DIM + 32 + lane];
            float u2 = 0.0f, u3 = 0.0f, v2 = 0.0f, v3 = 0.0f;
#if HEAD_DIM == 128
            u2 = Tail_ckpt[ck_base + 64 + lane];
            u3 = Tail_ckpt[ck_base + 96 + lane];
            v2 = Tail_ckpt[ck_base + HEAD_DIM + 64 + lane];
            v3 = Tail_ckpt[ck_base + HEAD_DIM + 96 + lane];
#endif
            float om = Tail_ckpt[ck_base + 2 * HEAD_DIM + 0];
            int o_st = __float_as_int(Tail_ckpt[ck_base + 2 * HEAD_DIM + 2]);

            for (int t = t0; t <= max_qp; ++t) {
                const long long bht = (long long)bh * T + t;
                if ((b_flags[bht] & 3) != 0) {
                    u0 = 0.0f; u1 = 0.0f; v0 = 0.0f; v1 = 0.0f;
#if HEAD_DIM == 128
                    u2 = 0.0f; u3 = 0.0f; v2 = 0.0f; v3 = 0.0f;
#endif
                    om = 0.0f; o_st = t;
                }
                const float weff = w_eff_buf[bht];
                const long long kv_base = (((long long)b * T + t) * H + h) * HEAD_DIM;
                u0 += weff * bf16_bits_to_f32(k_in[kv_base + lane]);
                u1 += weff * bf16_bits_to_f32(k_in[kv_base + 32 + lane]);
                v0 += weff * bf16_bits_to_f32(v_in[kv_base + lane]);
                v1 += weff * bf16_bits_to_f32(v_in[kv_base + 32 + lane]);
#if HEAD_DIM == 128
                u2 += weff * bf16_bits_to_f32(k_in[kv_base + 64 + lane]);
                u3 += weff * bf16_bits_to_f32(k_in[kv_base + 96 + lane]);
                v2 += weff * bf16_bits_to_f32(v_in[kv_base + 64 + lane]);
                v3 += weff * bf16_bits_to_f32(v_in[kv_base + 96 + lane]);
#endif
                om += weff;

                unsigned int hit_m = __ballot_sync(0xffffffffu, lane_has_open && (qp_lane == t));
                while (hit_m != 0u) {
                    const int r = __ffs((int)hit_m) - 1;
                    hit_m &= (hit_m - 1u);
                    apply_open_bwd_row(r, t, u0, u1, u2, u3, v0, v1, v2, v3, om, o_st);
                }
            }
        } else {
            unsigned int m_rem = open_mask;
            while (m_rem != 0u) {
                const int r = __ffs((int)m_rem) - 1;
                m_rem &= (m_rem - 1u);
                const int qp_r = sh_q_pos[qw_base + r];
                float u0, u1, u2, u3, v0, v1, v2, v3, om;
                int o_st;
                reconstruct_open_tail_warp_noQ(
                    k_in, v_in, Tail_ckpt, b_flags, w_eff_buf,
                    b, h, bh, T, H, n_ckpt, qp_r, 1,
                    u0, u1, u2, u3, v0, v1, v2, v3, om, o_st
                );
                apply_open_bwd_row(r, qp_r, u0, u1, u2, u3, v0, v1, v2, v3, om, o_st);
            }
        }
    }

    // direct_store=1 时清零无开放尾槽行的 inv_om/G_c（scan_bwd_step_warp 在 inv_om==0 时跳过读 G_k/G_v，省 HBM 写入！）
    if (direct_store && is_owner) {
        const unsigned int no_open_mask = __ballot_sync(0xffffffffu, (lane < 16) && sh_q_valid[qw_base + lane] && !sh_q_has_open[qw_base + lane]);
        unsigned int m_z = no_open_mask;
        while (m_z != 0u) {
            const int r = __ffs((int)m_z) - 1;
            m_z &= (m_z - 1u);
            const int qp_r = sh_q_pos[qw_base + r];
            if (lane == 0) {
                inv_om_by_t[(long long)bh * T + qp_r] = 0.0f;
                G_c_by_t[(long long)bh * T + qp_r] = 0.0f;
            }
        }
    }

    // 写出 dQ (32-bit packed bf16x2 stores)
    if (iq_base + rowA < T_q) {
        const long long qbA = (((long long)b * T_q + (iq_base + rowA)) * H + h) * HEAD_DIM + d_off;
        unsigned int* dq_u = reinterpret_cast<unsigned int*>(dq_out + qbA + 2 * t4);
        dq_u[0]  = pack_bf16x2(dq0,  dq1);
        dq_u[4]  = pack_bf16x2(dq4,  dq5);
        dq_u[8]  = pack_bf16x2(dq8,  dq9);
        dq_u[12] = pack_bf16x2(dq12, dq13);
        dq_u[16] = pack_bf16x2(dq16, dq17);
        dq_u[20] = pack_bf16x2(dq20, dq21);
        dq_u[24] = pack_bf16x2(dq24, dq25);
        dq_u[28] = pack_bf16x2(dq28, dq29);
    }
    if (iq_base + rowB < T_q) {
        const long long qbB = (((long long)b * T_q + (iq_base + rowB)) * H + h) * HEAD_DIM + d_off;
        unsigned int* dq_u = reinterpret_cast<unsigned int*>(dq_out + qbB + 2 * t4);
        dq_u[0]  = pack_bf16x2(dq2,  dq3);
        dq_u[4]  = pack_bf16x2(dq6,  dq7);
        dq_u[8]  = pack_bf16x2(dq10, dq11);
        dq_u[12] = pack_bf16x2(dq14, dq15);
        dq_u[16] = pack_bf16x2(dq18, dq19);
        dq_u[20] = pack_bf16x2(dq22, dq23);
        dq_u[24] = pack_bf16x2(dq26, dq27);
        dq_u[28] = pack_bf16x2(dq30, dq31);
    }

    if (is_owner) {
        dssA += __shfl_xor_sync(0xffffffffu, dssA, 1);
        dssA += __shfl_xor_sync(0xffffffffu, dssA, 2);
        dssB += __shfl_xor_sync(0xffffffffu, dssB, 1);
        dssB += __shfl_xor_sync(0xffffffffu, dssB, 2);
        if (t4 == 0) {
            if (valA) atomicAdd(&sh_dgamma_cta, dssA * logf((float)max(1, n_vis_in[((long long)b * T_q + (iq_base + rowA)) * H + h])) * inv_sqrt_d);
            if (valB) atomicAdd(&sh_dgamma_cta, dssB * logf((float)max(1, n_vis_in[((long long)b * T_q + (iq_base + rowB)) * H + h])) * inv_sqrt_d);
        }
    }
    __syncthreads();
    if (tid == 0) {
        if (sh_dsink_cta != 0.0f) atomicAdd(&d_sink_out[h], sh_dsink_cta);
        if (sh_dgamma_cta != 0.0f) atomicAdd(&d_gamma_out[h], sh_dgamma_cta);
    }
}

#else
// Kernel 3a-bf16: 原生 BF16 Tensor Core 反向 Q 侧与开放尾槽梯度（BQ=64, BS=16）
#define TC_BWDQ_BS 16
#if HEAD_DIM == 64
extern "C" __global__ __launch_bounds__(128, 2) void slot_attn_bwd_q_bf16_tc_kernel(
#else
extern "C" __global__ __launch_bounds__(128, 1) void slot_attn_bwd_q_bf16_tc_kernel(
#endif
    const unsigned short* __restrict__ q_in,
    const unsigned short* __restrict__ k_in,
    const unsigned short* __restrict__ v_in,
    const unsigned short* __restrict__ out_in,
    const unsigned short* __restrict__ d_out_in,
    const int* __restrict__ query_indices,
    const int* __restrict__ doc_id,
    const int* __restrict__ frame_id,
    const float* __restrict__ sink_sigma,
    const float* __restrict__ lse_in,
    const float* __restrict__ scale_ss_in,
    const int* __restrict__ n_vis_in,
    const int* __restrict__ open_start_in,
    const int* __restrict__ top_slot_starts,
    const int* __restrict__ top_slot_lens,
    const float* __restrict__ top_slot_alpha,
    const float* __restrict__ d_top_alpha,
    const int* __restrict__ head_offs,
    const int* __restrict__ bh_flags,
    const unsigned short* __restrict__ K_slot_bf16,
    const unsigned short* __restrict__ V_slot_bf16,
    const float* __restrict__ log_M_slot,
    const int* __restrict__ slot_starts,
    const int* __restrict__ slot_lens,
    const int* __restrict__ slot_ends,
    const int* __restrict__ slot_docs,
    const int* __restrict__ slot_frames,
    const float* __restrict__ Tail_ckpt,
    const unsigned char* __restrict__ b_flags,
    const float* __restrict__ w_eff_buf,
    unsigned short* __restrict__ dq_out,
    float* __restrict__ D_q_out,
    float* __restrict__ d_sink_out,
    float* __restrict__ d_gamma_out,
    void* __restrict__ G_k_by_t,
    void* __restrict__ G_v_by_t,
    float* __restrict__ G_c_by_t,
    float* __restrict__ inv_om_by_t,
    int B,
    int T,
    int T_q,
    int H,
    int n_ckpt,
    int has_qidx,
    int has_dtop,
    int direct_store,
    int gv_is_bf16
) {
    __shared__ __align__(16) unsigned short sh_Q[64 * HEAD_DIM];
    __shared__ __align__(16) unsigned short sh_dO[64 * HEAD_DIM];
    __shared__ __align__(16) unsigned short sh_K[TC_BWDQ_BS * HEAD_DIM];
    __shared__ union {
        uint4 _align16;
        unsigned short sh_V[TC_BWDQ_BS * HEAD_DIM];
        float sh_row_dq[4][HEAD_DIM];
    } sh_v_dq;

    __shared__ int sh_q_pos[64];
    __shared__ int sh_q_doc[64];
    __shared__ int sh_q_frm[64];
    __shared__ int sh_q_lo[64];
    __shared__ int sh_q_hi[64];
    __shared__ float sh_q_lse[64];
    __shared__ float sh_q_ss[64];
    __shared__ float sh_q_Dq[64];
    __shared__ int sh_q_nvis[64];
    __shared__ unsigned char sh_q_valid[64];
    __shared__ unsigned char sh_q_has_open[64];

    __shared__ float sh_logM[TC_BWDQ_BS];
    __shared__ int sh_st[TC_BWDQ_BS];
    __shared__ int sh_ln[TC_BWDQ_BS];
    __shared__ int sh_end[TC_BWDQ_BS];
    __shared__ int sh_dc[TC_BWDQ_BS];
    __shared__ int sh_fr[TC_BWDQ_BS];

    __shared__ int sh_top_st[64][TOP_K];
    __shared__ float sh_top_da[64][TOP_K];

    __shared__ int sh_blk_lo;
    __shared__ int sh_blk_hi;
    __shared__ float sh_dsink_cta;
    __shared__ float sh_dgamma_cta;

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int gid = lane >> 2;
    const int t4 = lane & 3;
    const int bh = blockIdx.y;
    const int b = bh / H;
    const int h = bh - b * H;
    const int iq_base = blockIdx.x * 64;
    const float inv_sqrt_d = rsqrtf((float)HEAD_DIM);
    (void)B;

    const int s_off = head_offs[bh];
    const int s_end = head_offs[bh + 1];
    const int n_closed = s_end - s_off;
    const int bflg = bh_flags[bh];
    const bool is_simple = (bflg & 1) != 0;
    const int has_frames = (bflg & 2) ? 1 : 0;

    if (tid == 0) {
        sh_blk_lo = 0x7fffffff;
        sh_blk_hi = 0;
        sh_dsink_cta = 0.0f;
        sh_dgamma_cta = 0.0f;
    }
    if (tid < 64) {
        const int iq = iq_base + tid;
        bool vq = (iq < T_q);
        int qp = -1;
        if (vq) {
            qp = has_qidx ? query_indices[(long long)b * T_q + iq] : iq;
            if (qp < 0 || qp >= T) vq = false;
        }
        sh_q_valid[tid] = vq ? (unsigned char)1 : (unsigned char)0;
        sh_q_pos[tid] = qp;
        const long long bqh = ((long long)b * T_q + iq) * H + h;
        const int qd = vq ? doc_id[(long long)b * T + qp] : -1;
        const int qf = vq ? frame_id[(long long)b * T + qp] : -1;
        sh_q_doc[tid] = qd;
        sh_q_frm[tid] = qf;
        sh_q_has_open[tid] = (vq && open_start_in[bqh] >= 0) ? (unsigned char)1 : (unsigned char)0;
        sh_q_lse[tid] = vq ? lse_in[bqh] : 0.0f;
        sh_q_ss[tid] = vq ? scale_ss_in[bqh] : 0.0f;
        sh_q_nvis[tid] = vq ? n_vis_in[bqh] : 1;

        int q_lo = s_off, q_hi = s_end;
        if (vq) {
            if (is_simple) {
                compute_vis_range_simple(
                    slot_docs, slot_ends, slot_frames,
                    s_off, s_end, qd, qp, qf, has_frames,
                    q_lo, q_hi
                );
                atomicMin(&sh_blk_lo, q_lo - s_off);
                atomicMax(&sh_blk_hi, q_hi - s_off);
            } else {
                sh_blk_lo = 0;
                sh_blk_hi = n_closed;
            }
            for (int r = 0; r < TOP_K; ++r) {
                const long long top_off = bqh * TOP_K + r;
                const int tln = top_slot_lens[top_off];
                sh_top_st[tid][r] = (tln >= 2) ? top_slot_starts[top_off] : -1;
                sh_top_da[tid][r] = (has_dtop && tln >= 2) ? d_top_alpha[top_off] : 0.0f;
            }
        } else {
            for (int r = 0; r < TOP_K; ++r) {
                sh_top_st[tid][r] = -1;
                sh_top_da[tid][r] = 0.0f;
            }
        }
        sh_q_lo[tid] = q_lo;
        sh_q_hi[tid] = q_hi;
    }
    __syncthreads();

    // 加载 Q, dO 到 swizzled SMEM，并并行计算 D_q（2 线程负责 1 查询）
    const int vecs_per_row = HEAD_DIM >> 3;
    const bool q_aligned = ((((unsigned long long)q_in) & 15ULL) == 0ULL) && ((((unsigned long long)d_out_in) & 15ULL) == 0ULL);
    for (int idx = tid; idx < 64 * vecs_per_row; idx += 128) {
        const int r = idx / vecs_per_row;
        const int c = (idx - r * vecs_per_row) * 8;
        unsigned short* dstQ = &sh_Q[swz_d_off(r, c)];
        unsigned short* dstDO = &sh_dO[swz_d_off(r, c)];
        if (sh_q_valid[r]) {
            const long long q_off = (((long long)b * T_q + (iq_base + r)) * H + h) * HEAD_DIM + c;
            if (q_aligned) {
                *reinterpret_cast<uint4*>(dstQ) = *reinterpret_cast<const uint4*>(q_in + q_off);
                *reinterpret_cast<uint4*>(dstDO) = *reinterpret_cast<const uint4*>(d_out_in + q_off);
            } else {
                #pragma unroll
                for (int j = 0; j < 8; ++j) {
                    dstQ[j] = q_in[q_off + j];
                    dstDO[j] = d_out_in[q_off + j];
                }
            }
        } else {
            *reinterpret_cast<uint4*>(dstQ) = make_uint4(0u, 0u, 0u, 0u);
            *reinterpret_cast<uint4*>(dstDO) = make_uint4(0u, 0u, 0u, 0u);
        }
    }
    // 64 个查询的 D_q：用 128 线程（每 2 个线程负责 1 查询，D/2 维）
    {
        const int qr = tid >> 1;
        const int half = tid & 1;
        float dpart = 0.0f;
        const int iq = iq_base + qr;
        const bool vq_r = (sh_q_valid[qr] != 0);
        if (vq_r) {
            const long long bqh = ((long long)b * T_q + iq) * H + h;
            const long long q_off = bqh * HEAD_DIM + half * (HEAD_DIM >> 1);
            for (int j = 0; j < (HEAD_DIM >> 1); ++j) {
                dpart += bf16_bits_to_f32(d_out_in[q_off + j]) * bf16_bits_to_f32(out_in[q_off + j]);
            }
        }
        dpart += __shfl_xor_sync(0xffffffffu, dpart, 1);
        if (vq_r) {
            if (half == 0) {
                const long long bqh = ((long long)b * T_q + iq) * H + h;
                float td = 0.0f;
                if (has_dtop) {
                    for (int r = 0; r < TOP_K; ++r) {
                        if (sh_top_st[qr][r] >= 0) {
                            td += top_slot_alpha[bqh * TOP_K + r] * sh_top_da[qr][r];
                        }
                    }
                }
                const float dq_tot = dpart + td;
                sh_q_Dq[qr] = dq_tot;
                D_q_out[bqh] = dq_tot;
                const float a_sink = expf(sink_sigma[h] - sh_q_lse[qr]);
                atomicAdd(&sh_dsink_cta, -a_sink * dq_tot);
            }
        } else {
            if (half == 0) {
                sh_q_Dq[qr] = 0.0f;
                if (iq < T_q) {
                    D_q_out[((long long)b * T_q + iq) * H + h] = 0.0f;
                }
            }
        }
    }
    __syncthreads();

    const int loop_lo = max(0, sh_blk_lo);
    const int loop_hi = min(n_closed, sh_blk_hi);
    const int qw_base = warp * 16;
    const int rowA = qw_base + gid;
    const int rowB = qw_base + gid + 8;

    const bool valA = (sh_q_valid[rowA] != 0);
    const bool valB = (sh_q_valid[rowB] != 0);
    const int q_posA = sh_q_pos[rowA], q_docA = sh_q_doc[rowA], q_frmA = sh_q_frm[rowA];
    const int q_posB = sh_q_pos[rowB], q_docB = sh_q_doc[rowB], q_frmB = sh_q_frm[rowB];
    const int q_loA = sh_q_lo[rowA], q_hiA = sh_q_hi[rowA];
    const int q_loB = sh_q_lo[rowB], q_hiB = sh_q_hi[rowB];
    const float ssA = sh_q_ss[rowA], lseA = sh_q_lse[rowA], DqA = sh_q_Dq[rowA];
    const float ssB = sh_q_ss[rowB], lseB = sh_q_lse[rowB], DqB = sh_q_Dq[rowB];

    float dssA = 0.0f, dssB = 0.0f;
    float dq0=0,dq1=0,dq2=0,dq3=0, dq4=0,dq5=0,dq6=0,dq7=0;
    float dq8=0,dq9=0,dq10=0,dq11=0, dq12=0,dq13=0,dq14=0,dq15=0;
    float dq16=0,dq17=0,dq18=0,dq19=0, dq20=0,dq21=0,dq22=0,dq23=0;
    float dq24=0,dq25=0,dq26=0,dq27=0, dq28=0,dq29=0,dq30=0,dq31=0;
#if HEAD_DIM == 128
    float dq32=0,dq33=0,dq34=0,dq35=0, dq36=0,dq37=0,dq38=0,dq39=0;
    float dq40=0,dq41=0,dq42=0,dq43=0, dq44=0,dq45=0,dq46=0,dq47=0;
    float dq48=0,dq49=0,dq50=0,dq51=0, dq52=0,dq53=0,dq54=0,dq55=0;
    float dq56=0,dq57=0,dq58=0,dq59=0, dq60=0,dq61=0,dq62=0,dq63=0;
#endif

    const int r_a = lane & 15;
    const int c_a = (lane >> 4) * 8;
    const int r_b = (lane & 7) + ((lane >> 4) * 8);
    const int c_b = ((lane >> 3) & 1) * 8;
    const int r_v = lane & 15;
    const int blk_v = (lane >> 4) * 8;
    const bool kv_aligned = ((((unsigned long long)K_slot_bf16) & 15ULL) == 0ULL) && ((((unsigned long long)V_slot_bf16) & 15ULL) == 0ULL);

    // 闭槽循环（Q@K^T, dO@V^T, dQ += dS@K）
    for (int tile0 = loop_lo; tile0 < loop_hi; tile0 += TC_BWDQ_BS) {
        const int t_cnt = min(TC_BWDQ_BS, loop_hi - tile0);
        for (int idx = tid; idx < TC_BWDQ_BS * vecs_per_row; idx += 128) {
            const int r = idx / vecs_per_row;
            const int c = (idx - r * vecs_per_row) * 8;
            unsigned short* dstK = &sh_K[swz_d_off(r, c)];
            unsigned short* dstV = &sh_v_dq.sh_V[swz_d_off(r, c)];
            if (r < t_cnt) {
                const long long g_off = (long long)(s_off + tile0 + r) * HEAD_DIM + c;
                if (kv_aligned) {
                    *reinterpret_cast<uint4*>(dstK) = *reinterpret_cast<const uint4*>(K_slot_bf16 + g_off);
                    *reinterpret_cast<uint4*>(dstV) = *reinterpret_cast<const uint4*>(V_slot_bf16 + g_off);
                } else {
                    #pragma unroll
                    for (int j = 0; j < 8; ++j) {
                        dstK[j] = K_slot_bf16[g_off + j];
                        dstV[j] = V_slot_bf16[g_off + j];
                    }
                }
            } else {
                *reinterpret_cast<uint4*>(dstK) = make_uint4(0u, 0u, 0u, 0u);
                *reinterpret_cast<uint4*>(dstV) = make_uint4(0u, 0u, 0u, 0u);
            }
        }
        if (tid < t_cnt) {
            const int gs = s_off + tile0 + tid;
            sh_logM[tid] = log_M_slot[gs];
            sh_st[tid] = slot_starts[gs];
            sh_ln[tid] = slot_lens[gs];
            sh_end[tid] = slot_ends[gs];
            sh_dc[tid] = slot_docs[gs];
            sh_fr[tid] = slot_frames[gs];
        }
        __syncthreads();

        float s0=0,s1=0,s2=0,s3=0, s4=0,s5=0,s6=0,s7=0;
        float a0=0,a1=0,a2=0,a3=0, a4=0,a5=0,a6=0,a7=0;
        #pragma unroll
        for (int k = 0; k < HEAD_DIM; k += 16) {
            unsigned int qa0, qa1, qa2, qa3, kb0, kb1, kb2, kb3;
            ldmatrix_x4(qa0, qa1, qa2, qa3, smem_u32(&sh_Q[swz_d_off(qw_base + r_a, k + c_a)]));
            ldmatrix_x4(kb0, kb1, kb2, kb3, smem_u32(&sh_K[swz_d_off(r_b, k + c_b)]));
            mma_m16n8k16_bf16(s0,s1,s2,s3, qa0,qa1,qa2,qa3, kb0,kb1, s0,s1,s2,s3);
            mma_m16n8k16_bf16(s4,s5,s6,s7, qa0,qa1,qa2,qa3, kb2,kb3, s4,s5,s6,s7);

            unsigned int doa0, doa1, doa2, doa3, vb0, vb1, vb2, vb3;
            ldmatrix_x4(doa0, doa1, doa2, doa3, smem_u32(&sh_dO[swz_d_off(qw_base + r_a, k + c_a)]));
            ldmatrix_x4(vb0, vb1, vb2, vb3, smem_u32(&sh_v_dq.sh_V[swz_d_off(r_b, k + c_b)]));
            mma_m16n8k16_bf16(a0,a1,a2,a3, doa0,doa1,doa2,doa3, vb0,vb1, a0,a1,a2,a3);
            mma_m16n8k16_bf16(a4,a5,a6,a7, doa0,doa1,doa2,doa3, vb2,vb3, a4,a5,a6,a7);
        }

        const int sl0 = 2 * t4, sl1 = 2 * t4 + 1, sl2 = 8 + 2 * t4, sl3 = 8 + 2 * t4 + 1;
        auto eval_dlgt = [&](bool vq, int qr, int qpos, int qdoc, int qfrm, int qlo, int qhi,
                             float ss, float lse, float Dq, int sl, float dot_v, float da_v, float& dss_acc) -> float {
            if (!vq || sl >= t_cnt) return 0.0f;
            const int gs = s_off + tile0 + sl;
            const bool vis = is_simple
                ? (gs >= qlo && gs < qhi)
                : (sh_dc[sl] == qdoc && ((sh_end[sl] < qpos) || (qfrm >= 0 && sh_fr[sl] == qfrm)));
            if (!vis) return 0.0f;
            float d_alpha = da_v;
            if (has_dtop && sh_ln[sl] >= 2) {
                const int st = sh_st[sl];
                for (int r = 0; r < TOP_K; ++r) {
                    if (sh_top_st[qr][r] == st) {
                        d_alpha += sh_top_da[qr][r];
                    }
                }
            }
            const float alpha = ex2_fast((ss * dot_v + sh_logM[sl] - lse) * LOG2E);
            const float d_lgt = alpha * (d_alpha - Dq);
            dss_acc += d_lgt * dot_v;
            return ss * d_lgt;
        };

        const float dsA0 = eval_dlgt(valA, rowA, q_posA, q_docA, q_frmA, q_loA, q_hiA, ssA, lseA, DqA, sl0, s0, a0, dssA);
        const float dsA1 = eval_dlgt(valA, rowA, q_posA, q_docA, q_frmA, q_loA, q_hiA, ssA, lseA, DqA, sl1, s1, a1, dssA);
        const float dsA2 = eval_dlgt(valA, rowA, q_posA, q_docA, q_frmA, q_loA, q_hiA, ssA, lseA, DqA, sl2, s4, a4, dssA);
        const float dsA3 = eval_dlgt(valA, rowA, q_posA, q_docA, q_frmA, q_loA, q_hiA, ssA, lseA, DqA, sl3, s5, a5, dssA);

        const float dsB0 = eval_dlgt(valB, rowB, q_posB, q_docB, q_frmB, q_loB, q_hiB, ssB, lseB, DqB, sl0, s2, a2, dssB);
        const float dsB1 = eval_dlgt(valB, rowB, q_posB, q_docB, q_frmB, q_loB, q_hiB, ssB, lseB, DqB, sl1, s3, a3, dssB);
        const float dsB2 = eval_dlgt(valB, rowB, q_posB, q_docB, q_frmB, q_loB, q_hiB, ssB, lseB, DqB, sl2, s6, a6, dssB);
        const float dsB3 = eval_dlgt(valB, rowB, q_posB, q_docB, q_frmB, q_loB, q_hiB, ssB, lseB, DqB, sl3, s7, a7, dssB);

        const unsigned int sp0 = pack_bf16x2(dsA0, dsA1);
        const unsigned int sp1 = pack_bf16x2(dsB0, dsB1);
        const unsigned int sp2 = pack_bf16x2(dsA2, dsA3);
        const unsigned int sp3 = pack_bf16x2(dsB2, dsB3);

        {
            unsigned int kb0, kb1, kb2, kb3;
            ldmatrix_x4_trans(kb0, kb1, kb2, kb3, smem_u32(&sh_K[swz_d_off(r_v, 0 + blk_v)]));
            mma_m16n8k16_bf16(dq0,dq1,dq2,dq3, sp0,sp1,sp2,sp3, kb0,kb1, dq0,dq1,dq2,dq3);
            mma_m16n8k16_bf16(dq4,dq5,dq6,dq7, sp0,sp1,sp2,sp3, kb2,kb3, dq4,dq5,dq6,dq7);
            ldmatrix_x4_trans(kb0, kb1, kb2, kb3, smem_u32(&sh_K[swz_d_off(r_v, 16 + blk_v)]));
            mma_m16n8k16_bf16(dq8,dq9,dq10,dq11, sp0,sp1,sp2,sp3, kb0,kb1, dq8,dq9,dq10,dq11);
            mma_m16n8k16_bf16(dq12,dq13,dq14,dq15, sp0,sp1,sp2,sp3, kb2,kb3, dq12,dq13,dq14,dq15);
            ldmatrix_x4_trans(kb0, kb1, kb2, kb3, smem_u32(&sh_K[swz_d_off(r_v, 32 + blk_v)]));
            mma_m16n8k16_bf16(dq16,dq17,dq18,dq19, sp0,sp1,sp2,sp3, kb0,kb1, dq16,dq17,dq18,dq19);
            mma_m16n8k16_bf16(dq20,dq21,dq22,dq23, sp0,sp1,sp2,sp3, kb2,kb3, dq20,dq21,dq22,dq23);
            ldmatrix_x4_trans(kb0, kb1, kb2, kb3, smem_u32(&sh_K[swz_d_off(r_v, 48 + blk_v)]));
            mma_m16n8k16_bf16(dq24,dq25,dq26,dq27, sp0,sp1,sp2,sp3, kb0,kb1, dq24,dq25,dq26,dq27);
            mma_m16n8k16_bf16(dq28,dq29,dq30,dq31, sp0,sp1,sp2,sp3, kb2,kb3, dq28,dq29,dq30,dq31);
#if HEAD_DIM == 128
            ldmatrix_x4_trans(kb0, kb1, kb2, kb3, smem_u32(&sh_K[swz_d_off(r_v, 64 + blk_v)]));
            mma_m16n8k16_bf16(dq32,dq33,dq34,dq35, sp0,sp1,sp2,sp3, kb0,kb1, dq32,dq33,dq34,dq35);
            mma_m16n8k16_bf16(dq36,dq37,dq38,dq39, sp0,sp1,sp2,sp3, kb2,kb3, dq36,dq37,dq38,dq39);
            ldmatrix_x4_trans(kb0, kb1, kb2, kb3, smem_u32(&sh_K[swz_d_off(r_v, 80 + blk_v)]));
            mma_m16n8k16_bf16(dq40,dq41,dq42,dq43, sp0,sp1,sp2,sp3, kb0,kb1, dq40,dq41,dq42,dq43);
            mma_m16n8k16_bf16(dq44,dq45,dq46,dq47, sp0,sp1,sp2,sp3, kb2,kb3, dq44,dq45,dq46,dq47);
            ldmatrix_x4_trans(kb0, kb1, kb2, kb3, smem_u32(&sh_K[swz_d_off(r_v, 96 + blk_v)]));
            mma_m16n8k16_bf16(dq48,dq49,dq50,dq51, sp0,sp1,sp2,sp3, kb0,kb1, dq48,dq49,dq50,dq51);
            mma_m16n8k16_bf16(dq52,dq53,dq54,dq55, sp0,sp1,sp2,sp3, kb2,kb3, dq52,dq53,dq54,dq55);
            ldmatrix_x4_trans(kb0, kb1, kb2, kb3, smem_u32(&sh_K[swz_d_off(r_v, 112 + blk_v)]));
            mma_m16n8k16_bf16(dq56,dq57,dq58,dq59, sp0,sp1,sp2,sp3, kb0,kb1, dq56,dq57,dq58,dq59);
            mma_m16n8k16_bf16(dq60,dq61,dq62,dq63, sp0,sp1,sp2,sp3, kb2,kb3, dq60,dq61,dq62,dq63);
#endif
        }
        __syncthreads();
    }

    // 开放尾槽部分梯度（单 warp 共享扫描同一检查点 <= 64 步！）
    const bool lane_has_open = (lane < 16) && (sh_q_has_open[qw_base + lane] != 0);
    unsigned int open_mask = __ballot_sync(0xffffffffu, lane_has_open);
    if (open_mask != 0u) {
        const int r_first = __ffs((int)open_mask) - 1;
        const int qp_lane = (lane < 16) ? sh_q_pos[qw_base + lane] : 0;
        const int ck_first = __shfl_sync(0xffffffffu, qp_lane, r_first) >> 6;
        const bool same_ck = __all_sync(0xffffffffu, (!lane_has_open) || ((qp_lane >> 6) == ck_first));

        auto apply_open_bwd_row = [&](int r, int qp_r, float u0, float u1, float u2, float u3,
                                      float v0, float v1, float v2, float v3,
                                      float om, int o_start) {
            const int qr = qw_base + r;
            const float inv_om = 1.0f / fmaxf(om, 1e-6f);
            const float ok0 = u0 * inv_om, ok1 = u1 * inv_om;
            const float ov0 = v0 * inv_om, ov1 = v1 * inv_om;
            const float q0 = bf16_bits_to_f32(sh_Q[swz_d_off(qr, lane)]);
            const float q1 = bf16_bits_to_f32(sh_Q[swz_d_off(qr, 32 + lane)]);
            const float do0 = bf16_bits_to_f32(sh_dO[swz_d_off(qr, lane)]);
            const float do1 = bf16_bits_to_f32(sh_dO[swz_d_off(qr, 32 + lane)]);
            float dot = q0 * ok0 + q1 * ok1;
            float da_v = do0 * ov0 + do1 * ov1;
#if HEAD_DIM == 128
            const float ok2 = u2 * inv_om, ok3 = u3 * inv_om;
            const float ov2 = v2 * inv_om, ov3 = v3 * inv_om;
            const float q2 = bf16_bits_to_f32(sh_Q[swz_d_off(qr, 64 + lane)]);
            const float q3 = bf16_bits_to_f32(sh_Q[swz_d_off(qr, 96 + lane)]);
            const float do2 = bf16_bits_to_f32(sh_dO[swz_d_off(qr, 64 + lane)]);
            const float do3 = bf16_bits_to_f32(sh_dO[swz_d_off(qr, 96 + lane)]);
            dot += q2 * ok2 + q3 * ok3;
            da_v += do2 * ov2 + do3 * ov3;
#endif
            dot = warp_sum_32(dot);
            float d_alpha = warp_sum_32(da_v);
            if (has_dtop) {
                for (int k = 0; k < TOP_K; ++k) {
                    if (sh_top_st[qr][k] == o_start) {
                        d_alpha += sh_top_da[qr][k];
                    }
                }
            }
            const float ss = sh_q_ss[qr];
            const float lse = sh_q_lse[qr];
            const float Dq = sh_q_Dq[qr];
            const float alpha = ex2_fast((ss * dot + logf(fmaxf(om, 1e-12f)) - lse) * LOG2E);
            const float d_lgt = alpha * (d_alpha - Dq);
            const float d_m_o = d_lgt * inv_om;

            const float dk_o0 = ss * d_lgt * q0;
            const float dk_o1 = ss * d_lgt * q1;
            const float dv_o0 = alpha * do0;
            const float dv_o1 = alpha * do1;
            float gc_dot = dk_o0 * ok0 + dk_o1 * ok1 + dv_o0 * ov0 + dv_o1 * ov1;

            sh_v_dq.sh_row_dq[warp][lane] = ss * d_lgt * ok0;
            sh_v_dq.sh_row_dq[warp][32 + lane] = ss * d_lgt * ok1;
            const long long bt_vec = ((long long)bh * T + qp_r) * HEAD_DIM;
            const float dk_o2 = ss * d_lgt * q2;
            const float dk_o3 = ss * d_lgt * q3;
            const float dv_o2 = alpha * do2;
            const float dv_o3 = alpha * do3;
            gc_dot += dk_o2 * ok2 + dk_o3 * ok3 + dv_o2 * ov2 + dv_o3 * ov3;
            sh_v_dq.sh_row_dq[warp][64 + lane] = ss * d_lgt * ok2;
            sh_v_dq.sh_row_dq[warp][96 + lane] = ss * d_lgt * ok3;
            if (direct_store) {
                if (gv_is_bf16) {
                    unsigned short* gk_bf = reinterpret_cast<unsigned short*>(G_k_by_t);
                    unsigned short* gv_bf = reinterpret_cast<unsigned short*>(G_v_by_t);
                    gk_bf[bt_vec + lane] = f32_to_bf16_bits(dk_o0);
                    gk_bf[bt_vec + 32 + lane] = f32_to_bf16_bits(dk_o1);
                    gv_bf[bt_vec + lane] = f32_to_bf16_bits(dv_o0);
                    gv_bf[bt_vec + 32 + lane] = f32_to_bf16_bits(dv_o1);
                    gk_bf[bt_vec + 64 + lane] = f32_to_bf16_bits(dk_o2);
                    gk_bf[bt_vec + 96 + lane] = f32_to_bf16_bits(dk_o3);
                    gv_bf[bt_vec + 64 + lane] = f32_to_bf16_bits(dv_o2);
                    gv_bf[bt_vec + 96 + lane] = f32_to_bf16_bits(dv_o3);
                } else {
                    float* gk_fp = reinterpret_cast<float*>(G_k_by_t);
                    float* gv_fp = reinterpret_cast<float*>(G_v_by_t);
                    gk_fp[bt_vec + lane] = dk_o0;
                    gk_fp[bt_vec + 32 + lane] = dk_o1;
                    gv_fp[bt_vec + lane] = dv_o0;
                    gv_fp[bt_vec + 32 + lane] = dv_o1;
                    gk_fp[bt_vec + 64 + lane] = dk_o2;
                    gk_fp[bt_vec + 96 + lane] = dk_o3;
                    gv_fp[bt_vec + 64 + lane] = dv_o2;
                    gv_fp[bt_vec + 96 + lane] = dv_o3;
                }
            } else {
                float* gk_fp = reinterpret_cast<float*>(G_k_by_t);
                float* gv_fp = reinterpret_cast<float*>(G_v_by_t);
                atomicAdd(&gk_fp[bt_vec + lane], dk_o0);
                atomicAdd(&gk_fp[bt_vec + 32 + lane], dk_o1);
                atomicAdd(&gv_fp[bt_vec + lane], dv_o0);
                atomicAdd(&gv_fp[bt_vec + 32 + lane], dv_o1);
                atomicAdd(&gk_fp[bt_vec + 64 + lane], dk_o2);
                atomicAdd(&gk_fp[bt_vec + 96 + lane], dk_o3);
                atomicAdd(&gv_fp[bt_vec + 64 + lane], dv_o2);
                atomicAdd(&gv_fp[bt_vec + 96 + lane], dv_o3);
            }
            gc_dot = warp_sum_32(gc_dot);
            if (lane == 0) {
                inv_om_by_t[(long long)bh * T + qp_r] = inv_om;
                if (direct_store) {
                    G_c_by_t[(long long)bh * T + qp_r] = d_m_o - gc_dot * inv_om;
                } else {
                    atomicAdd(&G_c_by_t[(long long)bh * T + qp_r], d_m_o - gc_dot * inv_om);
                }
            }
            __syncwarp();

            if (r < 8 && gid == r) {
                if (t4 == 0) dssA += d_lgt * dot;
                const int c0 = 2 * t4;
                dq0 += sh_v_dq.sh_row_dq[warp][0 + c0]; dq1 += sh_v_dq.sh_row_dq[warp][0 + c0 + 1];
                dq4 += sh_v_dq.sh_row_dq[warp][8 + c0]; dq5 += sh_v_dq.sh_row_dq[warp][8 + c0 + 1];
                dq8 += sh_v_dq.sh_row_dq[warp][16 + c0]; dq9 += sh_v_dq.sh_row_dq[warp][16 + c0 + 1];
                dq12 += sh_v_dq.sh_row_dq[warp][24 + c0]; dq13 += sh_v_dq.sh_row_dq[warp][24 + c0 + 1];
                dq16 += sh_v_dq.sh_row_dq[warp][32 + c0]; dq17 += sh_v_dq.sh_row_dq[warp][32 + c0 + 1];
                dq20 += sh_v_dq.sh_row_dq[warp][40 + c0]; dq21 += sh_v_dq.sh_row_dq[warp][40 + c0 + 1];
                dq24 += sh_v_dq.sh_row_dq[warp][48 + c0]; dq25 += sh_v_dq.sh_row_dq[warp][48 + c0 + 1];
                dq28 += sh_v_dq.sh_row_dq[warp][56 + c0]; dq29 += sh_v_dq.sh_row_dq[warp][56 + c0 + 1];
#if HEAD_DIM == 128
                dq32 += sh_v_dq.sh_row_dq[warp][64 + c0]; dq33 += sh_v_dq.sh_row_dq[warp][64 + c0 + 1];
                dq36 += sh_v_dq.sh_row_dq[warp][72 + c0]; dq37 += sh_v_dq.sh_row_dq[warp][72 + c0 + 1];
                dq40 += sh_v_dq.sh_row_dq[warp][80 + c0]; dq41 += sh_v_dq.sh_row_dq[warp][80 + c0 + 1];
                dq44 += sh_v_dq.sh_row_dq[warp][88 + c0]; dq45 += sh_v_dq.sh_row_dq[warp][88 + c0 + 1];
                dq48 += sh_v_dq.sh_row_dq[warp][96 + c0]; dq49 += sh_v_dq.sh_row_dq[warp][96 + c0 + 1];
                dq52 += sh_v_dq.sh_row_dq[warp][104 + c0]; dq53 += sh_v_dq.sh_row_dq[warp][104 + c0 + 1];
                dq56 += sh_v_dq.sh_row_dq[warp][112 + c0]; dq57 += sh_v_dq.sh_row_dq[warp][112 + c0 + 1];
                dq60 += sh_v_dq.sh_row_dq[warp][120 + c0]; dq61 += sh_v_dq.sh_row_dq[warp][120 + c0 + 1];
#endif
            } else if (r >= 8 && gid == (r - 8)) {
                if (t4 == 0) dssB += d_lgt * dot;
                const int c0 = 2 * t4;
                dq2 += sh_v_dq.sh_row_dq[warp][0 + c0]; dq3 += sh_v_dq.sh_row_dq[warp][0 + c0 + 1];
                dq6 += sh_v_dq.sh_row_dq[warp][8 + c0]; dq7 += sh_v_dq.sh_row_dq[warp][8 + c0 + 1];
                dq10 += sh_v_dq.sh_row_dq[warp][16 + c0]; dq11 += sh_v_dq.sh_row_dq[warp][16 + c0 + 1];
                dq14 += sh_v_dq.sh_row_dq[warp][24 + c0]; dq15 += sh_v_dq.sh_row_dq[warp][24 + c0 + 1];
                dq18 += sh_v_dq.sh_row_dq[warp][32 + c0]; dq19 += sh_v_dq.sh_row_dq[warp][32 + c0 + 1];
                dq22 += sh_v_dq.sh_row_dq[warp][40 + c0]; dq23 += sh_v_dq.sh_row_dq[warp][40 + c0 + 1];
                dq26 += sh_v_dq.sh_row_dq[warp][48 + c0]; dq27 += sh_v_dq.sh_row_dq[warp][48 + c0 + 1];
                dq30 += sh_v_dq.sh_row_dq[warp][56 + c0]; dq31 += sh_v_dq.sh_row_dq[warp][56 + c0 + 1];
#if HEAD_DIM == 128
                dq34 += sh_v_dq.sh_row_dq[warp][64 + c0]; dq35 += sh_v_dq.sh_row_dq[warp][64 + c0 + 1];
                dq38 += sh_v_dq.sh_row_dq[warp][72 + c0]; dq39 += sh_v_dq.sh_row_dq[warp][72 + c0 + 1];
                dq42 += sh_v_dq.sh_row_dq[warp][80 + c0]; dq43 += sh_v_dq.sh_row_dq[warp][80 + c0 + 1];
                dq46 += sh_v_dq.sh_row_dq[warp][88 + c0]; dq47 += sh_v_dq.sh_row_dq[warp][88 + c0 + 1];
                dq50 += sh_v_dq.sh_row_dq[warp][96 + c0]; dq51 += sh_v_dq.sh_row_dq[warp][96 + c0 + 1];
                dq54 += sh_v_dq.sh_row_dq[warp][104 + c0]; dq55 += sh_v_dq.sh_row_dq[warp][104 + c0 + 1];
                dq58 += sh_v_dq.sh_row_dq[warp][112 + c0]; dq59 += sh_v_dq.sh_row_dq[warp][112 + c0 + 1];
                dq62 += sh_v_dq.sh_row_dq[warp][120 + c0]; dq63 += sh_v_dq.sh_row_dq[warp][120 + c0 + 1];
#endif
            }
            __syncwarp();
        };

        if (same_ck) {
            int max_qp = lane_has_open ? qp_lane : -1;
            #pragma unroll
            for (int off = 16; off >= 1; off >>= 1) {
                max_qp = max(max_qp, __shfl_xor_sync(0xffffffffu, max_qp, off));
            }
            const int t0 = ck_first << 6;
            const long long ck_base = ((long long)bh * n_ckpt + ck_first) * (2 * HEAD_DIM + 4);
            float u0 = Tail_ckpt[ck_base + lane];
            float u1 = Tail_ckpt[ck_base + 32 + lane];
            float v0 = Tail_ckpt[ck_base + HEAD_DIM + lane];
            float v1 = Tail_ckpt[ck_base + HEAD_DIM + 32 + lane];
            float u2 = 0.0f, u3 = 0.0f, v2 = 0.0f, v3 = 0.0f;
#if HEAD_DIM == 128
            u2 = Tail_ckpt[ck_base + 64 + lane];
            u3 = Tail_ckpt[ck_base + 96 + lane];
            v2 = Tail_ckpt[ck_base + HEAD_DIM + 64 + lane];
            v3 = Tail_ckpt[ck_base + HEAD_DIM + 96 + lane];
#endif
            float om = Tail_ckpt[ck_base + 2 * HEAD_DIM + 0];
            int o_st = __float_as_int(Tail_ckpt[ck_base + 2 * HEAD_DIM + 2]);

            for (int t = t0; t <= max_qp; ++t) {
                const long long bht = (long long)bh * T + t;
                if ((b_flags[bht] & 3) != 0) {
                    u0 = 0.0f; u1 = 0.0f; v0 = 0.0f; v1 = 0.0f;
#if HEAD_DIM == 128
                    u2 = 0.0f; u3 = 0.0f; v2 = 0.0f; v3 = 0.0f;
#endif
                    om = 0.0f; o_st = t;
                }
                const float weff = w_eff_buf[bht];
                const long long kv_base = (((long long)b * T + t) * H + h) * HEAD_DIM;
                u0 += weff * bf16_bits_to_f32(k_in[kv_base + lane]);
                u1 += weff * bf16_bits_to_f32(k_in[kv_base + 32 + lane]);
                v0 += weff * bf16_bits_to_f32(v_in[kv_base + lane]);
                v1 += weff * bf16_bits_to_f32(v_in[kv_base + 32 + lane]);
#if HEAD_DIM == 128
                u2 += weff * bf16_bits_to_f32(k_in[kv_base + 64 + lane]);
                u3 += weff * bf16_bits_to_f32(k_in[kv_base + 96 + lane]);
                v2 += weff * bf16_bits_to_f32(v_in[kv_base + 64 + lane]);
                v3 += weff * bf16_bits_to_f32(v_in[kv_base + 96 + lane]);
#endif
                om += weff;

                unsigned int hit_m = __ballot_sync(0xffffffffu, lane_has_open && (qp_lane == t));
                while (hit_m != 0u) {
                    const int r = __ffs((int)hit_m) - 1;
                    hit_m &= (hit_m - 1u);
                    apply_open_bwd_row(r, t, u0, u1, u2, u3, v0, v1, v2, v3, om, o_st);
                }
            }
        } else {
            unsigned int m_rem = open_mask;
            while (m_rem != 0u) {
                const int r = __ffs((int)m_rem) - 1;
                m_rem &= (m_rem - 1u);
                const int qp_r = sh_q_pos[qw_base + r];
                float u0, u1, u2, u3, v0, v1, v2, v3, om, oQ;
                int o_st, o_ln;
                reconstruct_open_tail_warp(
                    k_in, v_in, Tail_ckpt, b_flags, w_eff_buf,
                    b, h, bh, T, H, n_ckpt, qp_r, 1,
                    u0, u1, u2, u3, v0, v1, v2, v3, om, oQ, o_st, o_ln
                );
                apply_open_bwd_row(r, qp_r, u0, u1, u2, u3, v0, v1, v2, v3, om, o_st);
            }
        }
    }

    if (direct_store) {
        const unsigned int no_open_mask = __ballot_sync(0xffffffffu, (lane < 16) && sh_q_valid[qw_base + lane] && !sh_q_has_open[qw_base + lane]);
        unsigned int m_z = no_open_mask;
        while (m_z != 0u) {
            const int r = __ffs((int)m_z) - 1;
            m_z &= (m_z - 1u);
            const int qp_r = sh_q_pos[qw_base + r];
            if (lane == 0) {
                inv_om_by_t[(long long)bh * T + qp_r] = 0.0f;
                G_c_by_t[(long long)bh * T + qp_r] = 0.0f;
            }
        }
    }

    // 写出 dQ 并归约 d_scale_ss -> d_gamma_out[h]
    if (iq_base + rowA < T_q) {
        const long long qbA = (((long long)b * T_q + (iq_base + rowA)) * H + h) * HEAD_DIM;
        const int c0 = 2 * t4;
        dq_out[qbA + 0 + c0] = f32_to_bf16_bits(dq0); dq_out[qbA + 0 + c0 + 1] = f32_to_bf16_bits(dq1);
        dq_out[qbA + 8 + c0] = f32_to_bf16_bits(dq4); dq_out[qbA + 8 + c0 + 1] = f32_to_bf16_bits(dq5);
        dq_out[qbA + 16 + c0] = f32_to_bf16_bits(dq8); dq_out[qbA + 16 + c0 + 1] = f32_to_bf16_bits(dq9);
        dq_out[qbA + 24 + c0] = f32_to_bf16_bits(dq12); dq_out[qbA + 24 + c0 + 1] = f32_to_bf16_bits(dq13);
        dq_out[qbA + 32 + c0] = f32_to_bf16_bits(dq16); dq_out[qbA + 32 + c0 + 1] = f32_to_bf16_bits(dq17);
        dq_out[qbA + 40 + c0] = f32_to_bf16_bits(dq20); dq_out[qbA + 40 + c0 + 1] = f32_to_bf16_bits(dq21);
        dq_out[qbA + 48 + c0] = f32_to_bf16_bits(dq24); dq_out[qbA + 48 + c0 + 1] = f32_to_bf16_bits(dq25);
        dq_out[qbA + 56 + c0] = f32_to_bf16_bits(dq28); dq_out[qbA + 56 + c0 + 1] = f32_to_bf16_bits(dq29);
#if HEAD_DIM == 128
        dq_out[qbA + 64 + c0] = f32_to_bf16_bits(dq32); dq_out[qbA + 64 + c0 + 1] = f32_to_bf16_bits(dq33);
        dq_out[qbA + 72 + c0] = f32_to_bf16_bits(dq36); dq_out[qbA + 72 + c0 + 1] = f32_to_bf16_bits(dq37);
        dq_out[qbA + 80 + c0] = f32_to_bf16_bits(dq40); dq_out[qbA + 80 + c0 + 1] = f32_to_bf16_bits(dq41);
        dq_out[qbA + 88 + c0] = f32_to_bf16_bits(dq44); dq_out[qbA + 88 + c0 + 1] = f32_to_bf16_bits(dq45);
        dq_out[qbA + 96 + c0] = f32_to_bf16_bits(dq48); dq_out[qbA + 96 + c0 + 1] = f32_to_bf16_bits(dq49);
        dq_out[qbA + 104 + c0] = f32_to_bf16_bits(dq52); dq_out[qbA + 104 + c0 + 1] = f32_to_bf16_bits(dq53);
        dq_out[qbA + 112 + c0] = f32_to_bf16_bits(dq56); dq_out[qbA + 112 + c0 + 1] = f32_to_bf16_bits(dq57);
        dq_out[qbA + 120 + c0] = f32_to_bf16_bits(dq60); dq_out[qbA + 120 + c0 + 1] = f32_to_bf16_bits(dq61);
#endif
    }
    if (iq_base + rowB < T_q) {
        const long long qbB = (((long long)b * T_q + (iq_base + rowB)) * H + h) * HEAD_DIM;
        const int c0 = 2 * t4;
        dq_out[qbB + 0 + c0] = f32_to_bf16_bits(dq2); dq_out[qbB + 0 + c0 + 1] = f32_to_bf16_bits(dq3);
        dq_out[qbB + 8 + c0] = f32_to_bf16_bits(dq6); dq_out[qbB + 8 + c0 + 1] = f32_to_bf16_bits(dq7);
        dq_out[qbB + 16 + c0] = f32_to_bf16_bits(dq10); dq_out[qbB + 16 + c0 + 1] = f32_to_bf16_bits(dq11);
        dq_out[qbB + 24 + c0] = f32_to_bf16_bits(dq14); dq_out[qbB + 24 + c0 + 1] = f32_to_bf16_bits(dq15);
        dq_out[qbB + 32 + c0] = f32_to_bf16_bits(dq18); dq_out[qbB + 32 + c0 + 1] = f32_to_bf16_bits(dq19);
        dq_out[qbB + 40 + c0] = f32_to_bf16_bits(dq22); dq_out[qbB + 40 + c0 + 1] = f32_to_bf16_bits(dq23);
        dq_out[qbB + 48 + c0] = f32_to_bf16_bits(dq26); dq_out[qbB + 48 + c0 + 1] = f32_to_bf16_bits(dq27);
        dq_out[qbB + 56 + c0] = f32_to_bf16_bits(dq30); dq_out[qbB + 56 + c0 + 1] = f32_to_bf16_bits(dq31);
#if HEAD_DIM == 128
        dq_out[qbB + 64 + c0] = f32_to_bf16_bits(dq34); dq_out[qbB + 64 + c0 + 1] = f32_to_bf16_bits(dq35);
        dq_out[qbB + 72 + c0] = f32_to_bf16_bits(dq38); dq_out[qbB + 72 + c0 + 1] = f32_to_bf16_bits(dq39);
        dq_out[qbB + 80 + c0] = f32_to_bf16_bits(dq42); dq_out[qbB + 80 + c0 + 1] = f32_to_bf16_bits(dq43);
        dq_out[qbB + 88 + c0] = f32_to_bf16_bits(dq46); dq_out[qbB + 88 + c0 + 1] = f32_to_bf16_bits(dq47);
        dq_out[qbB + 96 + c0] = f32_to_bf16_bits(dq50); dq_out[qbB + 96 + c0 + 1] = f32_to_bf16_bits(dq51);
        dq_out[qbB + 104 + c0] = f32_to_bf16_bits(dq54); dq_out[qbB + 104 + c0 + 1] = f32_to_bf16_bits(dq55);
        dq_out[qbB + 112 + c0] = f32_to_bf16_bits(dq58); dq_out[qbB + 112 + c0 + 1] = f32_to_bf16_bits(dq59);
        dq_out[qbB + 120 + c0] = f32_to_bf16_bits(dq62); dq_out[qbB + 120 + c0 + 1] = f32_to_bf16_bits(dq63);
#endif
    }

    dssA += __shfl_xor_sync(0xffffffffu, dssA, 1);
    dssA += __shfl_xor_sync(0xffffffffu, dssA, 2);
    dssB += __shfl_xor_sync(0xffffffffu, dssB, 1);
    dssB += __shfl_xor_sync(0xffffffffu, dssB, 2);
    if (t4 == 0) {
        if (valA) atomicAdd(&sh_dgamma_cta, dssA * logf((float)max(1, sh_q_nvis[rowA])) * inv_sqrt_d);
        if (valB) atomicAdd(&sh_dgamma_cta, dssB * logf((float)max(1, sh_q_nvis[rowB])) * inv_sqrt_d);
    }
    __syncthreads();
    if (tid == 0) {
        if (sh_dsink_cta != 0.0f) atomicAdd(&d_sink_out[h], sh_dsink_cta);
        if (sh_dgamma_cta != 0.0f) atomicAdd(&d_gamma_out[h], sh_dgamma_cta);
    }
}

#endif

// Kernel 3b-fp32: KV-Outer 反向闭槽梯度（FP32/FP16 路径 + Q 块元数据跳块）
#define Q_BWD_TILE 16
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
    const int* __restrict__ bh_flags,
    const float* __restrict__ K_slot,
    const float* __restrict__ V_slot,
    const float* __restrict__ M_slot,
    const float* __restrict__ log_M_slot,
    const int* __restrict__ slot_starts,
    const int* __restrict__ slot_lens,
    const int* __restrict__ slot_ends,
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
    __shared__ int sh_min_send;
    __shared__ int sh_min_sdoc;
    __shared__ int sh_max_sdoc;
    __shared__ int sh_blk_has_sfrm;
    __shared__ int sh_any_q_active;

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int bh = blockIdx.y;
    const int b = bh / H;
    const int h = bh - b * H;
    (void)B;

    const int s_off = head_offs[bh];
    const int n_closed = head_offs[bh + 1] - s_off;
    const int s_loc = blockIdx.x * 4 + warp;
    const bool valid_s = (s_loc < n_closed);
    const int gs = valid_s ? (s_off + s_loc) : 0;
    const bool is_simple = (bh_flags[bh] & 1) != 0;

    if (tid == 0) {
        sh_min_send = 0x7fffffff;
        sh_min_sdoc = 0x7fffffff;
        sh_max_sdoc = -0x7fffffff;
        sh_blk_has_sfrm = 0;
    }
    __syncthreads();

    float ks0 = 0.0f, ks1 = 0.0f, ks2 = 0.0f, ks3 = 0.0f;
    float vs0 = 0.0f, vs1 = 0.0f, vs2 = 0.0f, vs3 = 0.0f;
    float m_s = 1.0f, log_ms = 0.0f;
    int st_s = 0, ln_s = 0, end_s = 0, dc_s = -1, fr_s = -1;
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
        log_ms = log_M_slot[gs];
        st_s = slot_starts[gs];
        ln_s = slot_lens[gs];
        end_s = slot_ends[gs];
        dc_s = slot_docs[gs];
        fr_s = slot_frames[gs];
        if (lane == 0) {
            atomicMin(&sh_min_send, end_s);
            atomicMin(&sh_min_sdoc, dc_s);
            atomicMax(&sh_max_sdoc, dc_s);
            if (fr_s >= 0) sh_blk_has_sfrm = 1;
        }
    }
    __syncthreads();
    if (blockIdx.x * 4 >= n_closed) return;

    float dks0 = 0.0f, dks1 = 0.0f, dks2 = 0.0f, dks3 = 0.0f;
    float dvs0 = 0.0f, dvs1 = 0.0f, dvs2 = 0.0f, dvs3 = 0.0f;
    float dms = 0.0f;
    const float inv_ms = 1.0f / m_s;

    for (int iq0 = 0; iq0 < T_q; iq0 += Q_BWD_TILE) {
        const int q_cnt = min(Q_BWD_TILE, T_q - iq0);
        if (tid == 0) sh_any_q_active = 0;
        __syncthreads();

        if (tid < q_cnt) {
            const int iq = iq0 + tid;
            const int qp = has_qidx ? query_indices[(long long)b * T_q + iq] : iq;
            const bool vq = (qp >= 0 && qp < T);
            const int qd = vq ? doc_id[(long long)b * T + qp] : -2;
            const int qf = vq ? frame_id[(long long)b * T + qp] : -1;
            sh_qp[tid] = vq ? qp : -1;
            sh_qdoc[tid] = qd;
            sh_qfrm[tid] = qf;
            if (vq) {
                const bool doc_hit = is_simple ? (qd >= sh_min_sdoc && qd <= sh_max_sdoc) : true;
                const bool pos_hit = (qp > sh_min_send) || (sh_blk_has_sfrm && qf >= 0);
                if (doc_hit && pos_hit) sh_any_q_active = 1;
            }
        }
        __syncthreads();
        if (sh_any_q_active == 0) continue;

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
                if (qp >= 0 && dc_s == qd && ((end_s < qp) || (qf >= 0 && fr_s == qf))) {
                    float dot = sh_Q[ql][lane] * ks0 + sh_Q[ql][32 + lane] * ks1;
                    float da_v = sh_dO[ql][lane] * vs0 + sh_dO[ql][32 + lane] * vs1;
#if HEAD_DIM == 128
                    dot += sh_Q[ql][64 + lane] * ks2 + sh_Q[ql][96 + lane] * ks3;
                    da_v += sh_dO[ql][64 + lane] * vs2 + sh_dO[ql][96 + lane] * vs3;
#endif
                    dot = warp_sum_32(dot);
                    float d_alpha = warp_sum_32(da_v);
                    if (has_dtop && ln_s >= 2) {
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

// Kernel 3b-bf16: 原生 BF16 Tensor Core KV-Outer 反向闭槽梯度（fused dK/dV + 因果跳块 + ex2_fast）
#if HEAD_DIM == 64
#define TC_KV_BS 64
#define TC_KV_BQ 64
#define TC_KV_THREADS 128
#else
#define TC_KV_BS 32
#define TC_KV_BQ 48
#define TC_KV_THREADS 64
#endif

#if HEAD_DIM == 64
extern "C" __global__ __launch_bounds__(128, 3) void slot_attn_bwd_kv_bf16_tc_kernel(
#else
extern "C" __global__ __launch_bounds__(64, 1) void slot_attn_bwd_kv_bf16_tc_kernel(
#endif
    const unsigned short* __restrict__ q_in,
    const unsigned short* __restrict__ d_out_in,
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
    const int* __restrict__ bh_flags,
    const unsigned short* __restrict__ K_slot_bf16,
    const unsigned short* __restrict__ V_slot_bf16,
    const float* __restrict__ M_slot,
    const float* __restrict__ log_M_slot,
    const int* __restrict__ slot_starts,
    const int* __restrict__ slot_lens,
    const int* __restrict__ slot_ends,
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
    int has_dtop
) {
    __shared__ unsigned short sh_K[TC_KV_BS * HEAD_DIM];
    __shared__ unsigned short sh_V[TC_KV_BS * HEAD_DIM];
    __shared__ unsigned short sh_Q[TC_KV_BQ * HEAD_DIM];
    __shared__ unsigned short sh_dO[TC_KV_BQ * HEAD_DIM];

    __shared__ int sh_st_s[TC_KV_BS];
    __shared__ int sh_ln_s[TC_KV_BS];
    __shared__ int sh_end_s[TC_KV_BS];
    __shared__ int sh_dc_s[TC_KV_BS];
    __shared__ int sh_fr_s[TC_KV_BS];
    __shared__ float sh_logM_s[TC_KV_BS];

    __shared__ int sh_qp[TC_KV_BQ];
    __shared__ int sh_qdoc[TC_KV_BQ];
    __shared__ int sh_qfrm[TC_KV_BQ];
    __shared__ float sh_lse[TC_KV_BQ];
    __shared__ float sh_ss[TC_KV_BQ];
    __shared__ float sh_Dq[TC_KV_BQ];
    __shared__ int sh_top_st[TC_KV_BQ][TOP_K];
    __shared__ int sh_top_ln[TC_KV_BQ][TOP_K];
    __shared__ float sh_top_da[TC_KV_BQ][TOP_K];

    __shared__ int sh_min_send;
    __shared__ int sh_min_sdoc;
    __shared__ int sh_max_sdoc;
    __shared__ int sh_blk_has_sfrm;
    __shared__ int sh_any_q_active;

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int gid = lane >> 2;
    const int t4 = lane & 3;
    const int bh = blockIdx.y;
    const int b = bh / H;
    const int h = bh - b * H;
    (void)B;

    const int s_off = head_offs[bh];
    const int n_closed = head_offs[bh + 1] - s_off;
#if HEAD_DIM == 64
    const int n_sb = (n_closed + TC_KV_BS - 1) / TC_KV_BS;
    int q_splits = 1;
    int s_blk = blockIdx.x;
    int q_part = 0;
    if (n_closed > 0 && n_closed <= 256 && T_q > TC_KV_BQ) {
        const int tot_q_tiles = (T_q + TC_KV_BQ - 1) / TC_KV_BQ;
        int cap_splits = gridDim.x / n_sb;
        if (cap_splits > 8) cap_splits = 8;
        if (cap_splits > tot_q_tiles) cap_splits = tot_q_tiles;
        if (cap_splits >= 2) {
            q_splits = cap_splits;
            if (blockIdx.x >= n_sb * q_splits) return;
            s_blk = blockIdx.x / q_splits;
            q_part = blockIdx.x - s_blk * q_splits;
        }
    }
    const int s_blk0 = s_blk * TC_KV_BS;
#else
    const int q_splits = 1;
    const int q_part = 0;
    const int s_blk0 = blockIdx.x * TC_KV_BS;
#endif
    if (s_blk0 >= n_closed) return;

    const int s_cnt = min(TC_KV_BS, n_closed - s_blk0);
    const bool is_simple = (bh_flags[bh] & 1) != 0;

    if (tid == 0) {
        sh_min_send = 0x7fffffff;
        sh_min_sdoc = 0x7fffffff;
        sh_max_sdoc = -0x7fffffff;
        sh_blk_has_sfrm = 0;
    }
    __syncthreads();

    const int vecs_per_row = HEAD_DIM >> 3;
    const bool kv_aligned = ((((unsigned long long)K_slot_bf16) & 15ULL) == 0ULL) && ((((unsigned long long)V_slot_bf16) & 15ULL) == 0ULL);
    for (int idx = tid; idx < TC_KV_BS * vecs_per_row; idx += TC_KV_THREADS) {
        const int r = idx / vecs_per_row;
        const int c = (idx - r * vecs_per_row) * 8;
        unsigned short* dstK = &sh_K[swz_d_off(r, c)];
        unsigned short* dstV = &sh_V[swz_d_off(r, c)];
        if (r < s_cnt) {
            const long long g_off = (long long)(s_off + s_blk0 + r) * HEAD_DIM + c;
            if (kv_aligned) {
                *reinterpret_cast<uint4*>(dstK) = *reinterpret_cast<const uint4*>(K_slot_bf16 + g_off);
                *reinterpret_cast<uint4*>(dstV) = *reinterpret_cast<const uint4*>(V_slot_bf16 + g_off);
            } else {
                #pragma unroll
                for (int j = 0; j < 8; ++j) {
                    dstK[j] = K_slot_bf16[g_off + j];
                    dstV[j] = V_slot_bf16[g_off + j];
                }
            }
        } else {
            *reinterpret_cast<uint4*>(dstK) = make_uint4(0u, 0u, 0u, 0u);
            *reinterpret_cast<uint4*>(dstV) = make_uint4(0u, 0u, 0u, 0u);
        }
    }
    if (tid < s_cnt) {
        const int gs = s_off + s_blk0 + tid;
        const int es = slot_ends[gs];
        const int ds = slot_docs[gs];
        const int fs = slot_frames[gs];
        sh_st_s[tid] = slot_starts[gs];
        sh_ln_s[tid] = slot_lens[gs];
        sh_end_s[tid] = es;
        sh_dc_s[tid] = ds;
        sh_fr_s[tid] = fs;
        sh_logM_s[tid] = log_M_slot[gs];
        atomicMin(&sh_min_send, es);
        atomicMin(&sh_min_sdoc, ds);
        atomicMax(&sh_max_sdoc, ds);
        if (fs >= 0) sh_blk_has_sfrm = 1;
    } else if (tid < TC_KV_BS) {
        sh_st_s[tid] = -1;
        sh_ln_s[tid] = 0;
        sh_end_s[tid] = 0x7fffffff;
        sh_dc_s[tid] = -3;
        sh_fr_s[tid] = -2;
        sh_logM_s[tid] = 0.0f;
    }
    __syncthreads();

    const int sw_base = warp * 16;
    const int srowA = sw_base + gid;
    const int srowB = sw_base + gid + 8;
    const bool valA = (srowA < s_cnt);
    const bool valB = (srowB < s_cnt);
    const int stA = sh_st_s[srowA], lnA = sh_ln_s[srowA], endA = sh_end_s[srowA], dcA = sh_dc_s[srowA], frA = sh_fr_s[srowA];
    const int stB = sh_st_s[srowB], lnB = sh_ln_s[srowB], endB = sh_end_s[srowB], dcB = sh_dc_s[srowB], frB = sh_fr_s[srowB];
    const float logMA = sh_logM_s[srowA], logMB = sh_logM_s[srowB];

    float dmA = 0.0f, dmB = 0.0f;
    float dk0=0,dk1=0,dk2=0,dk3=0, dk4=0,dk5=0,dk6=0,dk7=0;
    float dk8=0,dk9=0,dk10=0,dk11=0, dk12=0,dk13=0,dk14=0,dk15=0;
    float dk16=0,dk17=0,dk18=0,dk19=0, dk20=0,dk21=0,dk22=0,dk23=0;
    float dk24=0,dk25=0,dk26=0,dk27=0, dk28=0,dk29=0,dk30=0,dk31=0;
    float dv0=0,dv1=0,dv2=0,dv3=0, dv4=0,dv5=0,dv6=0,dv7=0;
    float dv8=0,dv9=0,dv10=0,dv11=0, dv12=0,dv13=0,dv14=0,dv15=0;
    float dv16=0,dv17=0,dv18=0,dv19=0, dv20=0,dv21=0,dv22=0,dv23=0;
    float dv24=0,dv25=0,dv26=0,dv27=0, dv28=0,dv29=0,dv30=0,dv31=0;
#if HEAD_DIM == 128
    float dk32=0,dk33=0,dk34=0,dk35=0, dk36=0,dk37=0,dk38=0,dk39=0;
    float dk40=0,dk41=0,dk42=0,dk43=0, dk44=0,dk45=0,dk46=0,dk47=0;
    float dk48=0,dk49=0,dk50=0,dk51=0, dk52=0,dk53=0,dk54=0,dk55=0;
    float dk56=0,dk57=0,dk58=0,dk59=0, dk60=0,dk61=0,dk62=0,dk63=0;
    float dv32=0,dv33=0,dv34=0,dv35=0, dv36=0,dv37=0,dv38=0,dv39=0;
    float dv40=0,dv41=0,dv42=0,dv43=0, dv44=0,dv45=0,dv46=0,dv47=0;
    float dv48=0,dv49=0,dv50=0,dv51=0, dv52=0,dv53=0,dv54=0,dv55=0;
    float dv56=0,dv57=0,dv58=0,dv59=0, dv60=0,dv61=0,dv62=0,dv63=0;
#endif

    const int r_a = lane & 15;
    const int c_a = (lane >> 4) * 8;
    const int r_b = (lane & 7) + ((lane >> 4) * 8);
    const int c_b = ((lane >> 3) & 1) * 8;
    const int r_v = lane & 15;
    const int blk_v = (lane >> 4) * 8;
    const bool q_aligned = ((((unsigned long long)q_in) & 15ULL) == 0ULL) && ((((unsigned long long)d_out_in) & 15ULL) == 0ULL);

    int iq_start = 0;
    if (!has_qidx && is_simple && sh_blk_has_sfrm == 0) {
        iq_start = ((sh_min_send + 1) / TC_KV_BQ) * TC_KV_BQ;
        if (iq_start < 0) iq_start = 0;
    }
    int iq_begin = iq_start;
    int iq_end = T_q;
#if HEAD_DIM == 64
    if (q_splits > 1) {
        const int start_tile = iq_start / TC_KV_BQ;
        const int end_tile = (T_q + TC_KV_BQ - 1) / TC_KV_BQ;
        const int rem_tiles = max(0, end_tile - start_tile);
        const int tiles_per = (rem_tiles + q_splits - 1) / q_splits;
        iq_begin = (start_tile + q_part * tiles_per) * TC_KV_BQ;
        iq_end = min(T_q, iq_begin + tiles_per * TC_KV_BQ);
        if (iq_begin >= iq_end) return;
    }
#endif
    for (int iq0 = iq_begin; iq0 < iq_end; iq0 += TC_KV_BQ) {
        const int q_cnt = min(TC_KV_BQ, T_q - iq0);
        if (tid == 0) sh_any_q_active = 0;
        __syncthreads();

        if (tid < q_cnt) {
            const int iq = iq0 + tid;
            const int qp = has_qidx ? query_indices[(long long)b * T_q + iq] : iq;
            const bool vq = (qp >= 0 && qp < T);
            const int qd = vq ? doc_id[(long long)b * T + qp] : -2;
            const int qf = vq ? frame_id[(long long)b * T + qp] : -1;
            sh_qp[tid] = vq ? qp : -1;
            sh_qdoc[tid] = qd;
            sh_qfrm[tid] = qf;
            if (vq) {
                const bool doc_hit = is_simple ? (qd >= sh_min_sdoc && qd <= sh_max_sdoc) : true;
                const bool pos_hit = (qp > sh_min_send) || (sh_blk_has_sfrm && qf >= 0);
                if (doc_hit && pos_hit) sh_any_q_active = 1;
            }
        } else if (tid < TC_KV_BQ) {
            sh_qp[tid] = -1;
            sh_qdoc[tid] = -2;
            sh_qfrm[tid] = -1;
        }
        __syncthreads();
        if (sh_any_q_active == 0) continue;

        for (int idx = tid; idx < TC_KV_BQ * vecs_per_row; idx += TC_KV_THREADS) {
            const int r = idx / vecs_per_row;
            const int c = (idx - r * vecs_per_row) * 8;
            unsigned short* dstQ = &sh_Q[swz_d_off(r, c)];
            unsigned short* dstDO = &sh_dO[swz_d_off(r, c)];
            if (r < q_cnt && sh_qp[r] >= 0) {
                const long long g_off = (((long long)b * T_q + (iq0 + r)) * H + h) * HEAD_DIM + c;
                if (q_aligned) {
                    *reinterpret_cast<uint4*>(dstQ) = *reinterpret_cast<const uint4*>(q_in + g_off);
                    *reinterpret_cast<uint4*>(dstDO) = *reinterpret_cast<const uint4*>(d_out_in + g_off);
                } else {
                    #pragma unroll
                    for (int j = 0; j < 8; ++j) {
                        dstQ[j] = q_in[g_off + j];
                        dstDO[j] = d_out_in[g_off + j];
                    }
                }
            } else {
                *reinterpret_cast<uint4*>(dstQ) = make_uint4(0u, 0u, 0u, 0u);
                *reinterpret_cast<uint4*>(dstDO) = make_uint4(0u, 0u, 0u, 0u);
            }
        }
        if (tid < q_cnt) {
            const int iq = iq0 + tid;
            const long long bqh = ((long long)b * T_q + iq) * H + h;
            sh_lse[tid] = lse_in[bqh];
            sh_ss[tid] = scale_ss_in[bqh];
            sh_Dq[tid] = D_q_in[bqh];
            for (int r = 0; r < TOP_K; ++r) {
                const int tln = top_slot_lens[bqh * TOP_K + r];
                sh_top_st[tid][r] = top_slot_starts[bqh * TOP_K + r];
                sh_top_ln[tid][r] = tln;
                sh_top_da[tid][r] = (has_dtop && tln >= 2) ? d_top_alpha[bqh * TOP_K + r] : 0.0f;
            }
        } else if (tid < TC_KV_BQ) {
            sh_lse[tid] = 0.0f;
            sh_ss[tid] = 0.0f;
            sh_Dq[tid] = 0.0f;
            for (int r = 0; r < TOP_K; ++r) {
                sh_top_st[tid][r] = -1;
                sh_top_ln[tid][r] = 0;
                sh_top_da[tid][r] = 0.0f;
            }
        }
        __syncthreads();

        // v0.4.0 fix: iterate ALL 16-query subtiles inside the TC_KV_BQ tile (fixes 75% dropped closed-slot grads!)
        for (int qsub = 0; qsub < q_cnt; qsub += 16) {
        // S = K_warp [16, D] @ Q^T [D, 16], dA = V_warp [16, D] @ dO^T [D, 16]
        float s0=0,s1=0,s2=0,s3=0, s4=0,s5=0,s6=0,s7=0;
        float a0=0,a1=0,a2=0,a3=0, a4=0,a5=0,a6=0,a7=0;
        #pragma unroll
        for (int k = 0; k < HEAD_DIM; k += 16) {
            unsigned int ka0, ka1, ka2, ka3, qb0, qb1, qb2, qb3;
            ldmatrix_x4(ka0, ka1, ka2, ka3, smem_u32(&sh_K[swz_d_off(sw_base + r_a, k + c_a)]));
            ldmatrix_x4(qb0, qb1, qb2, qb3, smem_u32(&sh_Q[swz_d_off(qsub + r_b, k + c_b)]));
            mma_m16n8k16_bf16(s0,s1,s2,s3, ka0,ka1,ka2,ka3, qb0,qb1, s0,s1,s2,s3);
            mma_m16n8k16_bf16(s4,s5,s6,s7, ka0,ka1,ka2,ka3, qb2,qb3, s4,s5,s6,s7);

            unsigned int va0, va1, va2, va3, dob0, dob1, dob2, dob3;
            ldmatrix_x4(va0, va1, va2, va3, smem_u32(&sh_V[swz_d_off(sw_base + r_a, k + c_a)]));
            ldmatrix_x4(dob0, dob1, dob2, dob3, smem_u32(&sh_dO[swz_d_off(qsub + r_b, k + c_b)]));
            mma_m16n8k16_bf16(a0,a1,a2,a3, va0,va1,va2,va3, dob0,dob1, a0,a1,a2,a3);
            mma_m16n8k16_bf16(a4,a5,a6,a7, va0,va1,va2,va3, dob2,dob3, a4,a5,a6,a7);
        }

        const int q0 = qsub + 2 * t4, q1 = qsub + 2 * t4 + 1, q2 = qsub + 8 + 2 * t4, q3 = qsub + 8 + 2 * t4 + 1;
        auto eval_kv_elem = [&](bool vs, int st_s, int ln_s, int end_s, int dc_s, int fr_s, float log_ms,
                                int ql, float dot_v, float da_v, float& dm_acc, float& out_alpha) -> float {
            if (!vs || ql >= q_cnt) { out_alpha = 0.0f; return 0.0f; }
            const int qp = sh_qp[ql];
            const int qd = sh_qdoc[ql];
            const int qf = sh_qfrm[ql];
            if (qp < 0 || dc_s != qd || !((end_s < qp) || (qf >= 0 && fr_s == qf))) {
                out_alpha = 0.0f;
                return 0.0f;
            }
            float d_alpha = da_v;
            if (has_dtop && ln_s >= 2) {
                for (int r = 0; r < TOP_K; ++r) {
                    if (sh_top_ln[ql][r] >= 2 && sh_top_st[ql][r] == st_s) {
                        d_alpha += sh_top_da[ql][r];
                    }
                }
            }
            const float ss = sh_ss[ql];
            const float alpha = expf(ss * dot_v + log_ms - sh_lse[ql]);
            const float d_lgt = alpha * (d_alpha - sh_Dq[ql]);
            out_alpha = alpha;
            dm_acc += d_lgt;
            return ss * d_lgt;
        };

        float pA0, pA1, pA2, pA3, pB0, pB1, pB2, pB3;
        const float dsA0 = eval_kv_elem(valA, stA, lnA, endA, dcA, frA, logMA, q0, s0, a0, dmA, pA0);
        const float dsA1 = eval_kv_elem(valA, stA, lnA, endA, dcA, frA, logMA, q1, s1, a1, dmA, pA1);
        const float dsA2 = eval_kv_elem(valA, stA, lnA, endA, dcA, frA, logMA, q2, s4, a4, dmA, pA2);
        const float dsA3 = eval_kv_elem(valA, stA, lnA, endA, dcA, frA, logMA, q3, s5, a5, dmA, pA3);

        const float dsB0 = eval_kv_elem(valB, stB, lnB, endB, dcB, frB, logMB, q0, s2, a2, dmB, pB0);
        const float dsB1 = eval_kv_elem(valB, stB, lnB, endB, dcB, frB, logMB, q1, s3, a3, dmB, pB1);
        const float dsB2 = eval_kv_elem(valB, stB, lnB, endB, dcB, frB, logMB, q2, s6, a6, dmB, pB2);
        const float dsB3 = eval_kv_elem(valB, stB, lnB, endB, dcB, frB, logMB, q3, s7, a7, dmB, pB3);

        const unsigned int pp0 = pack_bf16x2(pA0, pA1);
        const unsigned int pp1 = pack_bf16x2(pB0, pB1);
        const unsigned int pp2 = pack_bf16x2(pA2, pA3);
        const unsigned int pp3 = pack_bf16x2(pB2, pB3);

        const unsigned int dsp0 = pack_bf16x2(dsA0, dsA1);
        const unsigned int dsp1 = pack_bf16x2(dsB0, dsB1);
        const unsigned int dsp2 = pack_bf16x2(dsA2, dsA3);
        const unsigned int dsp3 = pack_bf16x2(dsB2, dsB3);

        {
            unsigned int dob0, dob1, dob2, dob3, qb0, qb1, qb2, qb3;
            ldmatrix_x4_trans(dob0, dob1, dob2, dob3, smem_u32(&sh_dO[swz_d_off(qsub + r_v, 0 + blk_v)]));
            ldmatrix_x4_trans(qb0, qb1, qb2, qb3, smem_u32(&sh_Q[swz_d_off(qsub + r_v, 0 + blk_v)]));
            mma_m16n8k16_bf16(dv0,dv1,dv2,dv3, pp0,pp1,pp2,pp3, dob0,dob1, dv0,dv1,dv2,dv3);
            mma_m16n8k16_bf16(dv4,dv5,dv6,dv7, pp0,pp1,pp2,pp3, dob2,dob3, dv4,dv5,dv6,dv7);
            mma_m16n8k16_bf16(dk0,dk1,dk2,dk3, dsp0,dsp1,dsp2,dsp3, qb0,qb1, dk0,dk1,dk2,dk3);
            mma_m16n8k16_bf16(dk4,dk5,dk6,dk7, dsp0,dsp1,dsp2,dsp3, qb2,qb3, dk4,dk5,dk6,dk7);

            ldmatrix_x4_trans(dob0, dob1, dob2, dob3, smem_u32(&sh_dO[swz_d_off(qsub + r_v, 16 + blk_v)]));
            ldmatrix_x4_trans(qb0, qb1, qb2, qb3, smem_u32(&sh_Q[swz_d_off(qsub + r_v, 16 + blk_v)]));
            mma_m16n8k16_bf16(dv8,dv9,dv10,dv11, pp0,pp1,pp2,pp3, dob0,dob1, dv8,dv9,dv10,dv11);
            mma_m16n8k16_bf16(dv12,dv13,dv14,dv15, pp0,pp1,pp2,pp3, dob2,dob3, dv12,dv13,dv14,dv15);
            mma_m16n8k16_bf16(dk8,dk9,dk10,dk11, dsp0,dsp1,dsp2,dsp3, qb0,qb1, dk8,dk9,dk10,dk11);
            mma_m16n8k16_bf16(dk12,dk13,dk14,dk15, dsp0,dsp1,dsp2,dsp3, qb2,qb3, dk12,dk13,dk14,dk15);

            ldmatrix_x4_trans(dob0, dob1, dob2, dob3, smem_u32(&sh_dO[swz_d_off(qsub + r_v, 32 + blk_v)]));
            ldmatrix_x4_trans(qb0, qb1, qb2, qb3, smem_u32(&sh_Q[swz_d_off(qsub + r_v, 32 + blk_v)]));
            mma_m16n8k16_bf16(dv16,dv17,dv18,dv19, pp0,pp1,pp2,pp3, dob0,dob1, dv16,dv17,dv18,dv19);
            mma_m16n8k16_bf16(dv20,dv21,dv22,dv23, pp0,pp1,pp2,pp3, dob2,dob3, dv20,dv21,dv22,dv23);
            mma_m16n8k16_bf16(dk16,dk17,dk18,dk19, dsp0,dsp1,dsp2,dsp3, qb0,qb1, dk16,dk17,dk18,dk19);
            mma_m16n8k16_bf16(dk20,dk21,dk22,dk23, dsp0,dsp1,dsp2,dsp3, qb2,qb3, dk20,dk21,dk22,dk23);

            ldmatrix_x4_trans(dob0, dob1, dob2, dob3, smem_u32(&sh_dO[swz_d_off(qsub + r_v, 48 + blk_v)]));
            ldmatrix_x4_trans(qb0, qb1, qb2, qb3, smem_u32(&sh_Q[swz_d_off(qsub + r_v, 48 + blk_v)]));
            mma_m16n8k16_bf16(dv24,dv25,dv26,dv27, pp0,pp1,pp2,pp3, dob0,dob1, dv24,dv25,dv26,dv27);
            mma_m16n8k16_bf16(dv28,dv29,dv30,dv31, pp0,pp1,pp2,pp3, dob2,dob3, dv28,dv29,dv30,dv31);
            mma_m16n8k16_bf16(dk24,dk25,dk26,dk27, dsp0,dsp1,dsp2,dsp3, qb0,qb1, dk24,dk25,dk26,dk27);
            mma_m16n8k16_bf16(dk28,dk29,dk30,dk31, dsp0,dsp1,dsp2,dsp3, qb2,qb3, dk28,dk29,dk30,dk31);
#if HEAD_DIM == 128
            ldmatrix_x4_trans(dob0, dob1, dob2, dob3, smem_u32(&sh_dO[swz_d_off(qsub + r_v, 64 + blk_v)]));
            ldmatrix_x4_trans(qb0, qb1, qb2, qb3, smem_u32(&sh_Q[swz_d_off(qsub + r_v, 64 + blk_v)]));
            mma_m16n8k16_bf16(dv32,dv33,dv34,dv35, pp0,pp1,pp2,pp3, dob0,dob1, dv32,dv33,dv34,dv35);
            mma_m16n8k16_bf16(dv36,dv37,dv38,dv39, pp0,pp1,pp2,pp3, dob2,dob3, dv36,dv37,dv38,dv39);
            mma_m16n8k16_bf16(dk32,dk33,dk34,dk35, dsp0,dsp1,dsp2,dsp3, qb0,qb1, dk32,dk33,dk34,dk35);
            mma_m16n8k16_bf16(dk36,dk37,dk38,dk39, dsp0,dsp1,dsp2,dsp3, qb2,qb3, dk36,dk37,dk38,dk39);

            ldmatrix_x4_trans(dob0, dob1, dob2, dob3, smem_u32(&sh_dO[swz_d_off(qsub + r_v, 80 + blk_v)]));
            ldmatrix_x4_trans(qb0, qb1, qb2, qb3, smem_u32(&sh_Q[swz_d_off(qsub + r_v, 80 + blk_v)]));
            mma_m16n8k16_bf16(dv40,dv41,dv42,dv43, pp0,pp1,pp2,pp3, dob0,dob1, dv40,dv41,dv42,dv43);
            mma_m16n8k16_bf16(dv44,dv45,dv46,dv47, pp0,pp1,pp2,pp3, dob2,dob3, dv44,dv45,dv46,dv47);
            mma_m16n8k16_bf16(dk40,dk41,dk42,dk43, dsp0,dsp1,dsp2,dsp3, qb0,qb1, dk40,dk41,dk42,dk43);
            mma_m16n8k16_bf16(dk44,dk45,dk46,dk47, dsp0,dsp1,dsp2,dsp3, qb2,qb3, dk44,dk45,dk46,dk47);

            ldmatrix_x4_trans(dob0, dob1, dob2, dob3, smem_u32(&sh_dO[swz_d_off(qsub + r_v, 96 + blk_v)]));
            ldmatrix_x4_trans(qb0, qb1, qb2, qb3, smem_u32(&sh_Q[swz_d_off(qsub + r_v, 96 + blk_v)]));
            mma_m16n8k16_bf16(dv48,dv49,dv50,dv51, pp0,pp1,pp2,pp3, dob0,dob1, dv48,dv49,dv50,dv51);
            mma_m16n8k16_bf16(dv52,dv53,dv54,dv55, pp0,pp1,pp2,pp3, dob2,dob3, dv52,dv53,dv54,dv55);
            mma_m16n8k16_bf16(dk48,dk49,dk50,dk51, dsp0,dsp1,dsp2,dsp3, qb0,qb1, dk48,dk49,dk50,dk51);
            mma_m16n8k16_bf16(dk52,dk53,dk54,dk55, dsp0,dsp1,dsp2,dsp3, qb2,qb3, dk52,dk53,dk54,dk55);

            ldmatrix_x4_trans(dob0, dob1, dob2, dob3, smem_u32(&sh_dO[swz_d_off(qsub + r_v, 112 + blk_v)]));
            ldmatrix_x4_trans(qb0, qb1, qb2, qb3, smem_u32(&sh_Q[swz_d_off(qsub + r_v, 112 + blk_v)]));
            mma_m16n8k16_bf16(dv56,dv57,dv58,dv59, pp0,pp1,pp2,pp3, dob0,dob1, dv56,dv57,dv58,dv59);
            mma_m16n8k16_bf16(dv60,dv61,dv62,dv63, pp0,pp1,pp2,pp3, dob2,dob3, dv60,dv61,dv62,dv63);
            mma_m16n8k16_bf16(dk56,dk57,dk58,dk59, dsp0,dsp1,dsp2,dsp3, qb0,qb1, dk56,dk57,dk58,dk59);
            mma_m16n8k16_bf16(dk60,dk61,dk62,dk63, dsp0,dsp1,dsp2,dsp3, qb2,qb3, dk60,dk61,dk62,dk63);
#endif
        }
        } // end qsub loop
        __syncthreads();
    }

    dmA += __shfl_xor_sync(0xffffffffu, dmA, 1);
    dmA += __shfl_xor_sync(0xffffffffu, dmA, 2);
    dmB += __shfl_xor_sync(0xffffffffu, dmB, 1);
    dmB += __shfl_xor_sync(0xffffffffu, dmB, 2);

    if (valA) {
        const int gsA = s_off + s_blk0 + srowA;
        const long long sbA = (long long)gsA * HEAD_DIM;
        const int c0 = 2 * t4;
#if HEAD_DIM == 64
        if (q_splits > 1) {
            atomicAdd(&dK_slot[sbA + 0 + c0], dk0); atomicAdd(&dK_slot[sbA + 0 + c0 + 1], dk1);
            atomicAdd(&dK_slot[sbA + 8 + c0], dk4); atomicAdd(&dK_slot[sbA + 8 + c0 + 1], dk5);
            atomicAdd(&dK_slot[sbA + 16 + c0], dk8); atomicAdd(&dK_slot[sbA + 16 + c0 + 1], dk9);
            atomicAdd(&dK_slot[sbA + 24 + c0], dk12); atomicAdd(&dK_slot[sbA + 24 + c0 + 1], dk13);
            atomicAdd(&dK_slot[sbA + 32 + c0], dk16); atomicAdd(&dK_slot[sbA + 32 + c0 + 1], dk17);
            atomicAdd(&dK_slot[sbA + 40 + c0], dk20); atomicAdd(&dK_slot[sbA + 40 + c0 + 1], dk21);
            atomicAdd(&dK_slot[sbA + 48 + c0], dk24); atomicAdd(&dK_slot[sbA + 48 + c0 + 1], dk25);
            atomicAdd(&dK_slot[sbA + 56 + c0], dk28); atomicAdd(&dK_slot[sbA + 56 + c0 + 1], dk29);
            atomicAdd(&dV_slot[sbA + 0 + c0], dv0); atomicAdd(&dV_slot[sbA + 0 + c0 + 1], dv1);
            atomicAdd(&dV_slot[sbA + 8 + c0], dv4); atomicAdd(&dV_slot[sbA + 8 + c0 + 1], dv5);
            atomicAdd(&dV_slot[sbA + 16 + c0], dv8); atomicAdd(&dV_slot[sbA + 16 + c0 + 1], dv9);
            atomicAdd(&dV_slot[sbA + 24 + c0], dv12); atomicAdd(&dV_slot[sbA + 24 + c0 + 1], dv13);
            atomicAdd(&dV_slot[sbA + 32 + c0], dv16); atomicAdd(&dV_slot[sbA + 32 + c0 + 1], dv17);
            atomicAdd(&dV_slot[sbA + 40 + c0], dv20); atomicAdd(&dV_slot[sbA + 40 + c0 + 1], dv21);
            atomicAdd(&dV_slot[sbA + 48 + c0], dv24); atomicAdd(&dV_slot[sbA + 48 + c0 + 1], dv25);
            atomicAdd(&dV_slot[sbA + 56 + c0], dv28); atomicAdd(&dV_slot[sbA + 56 + c0 + 1], dv29);
            if (t4 == 0 && dmA != 0.0f) {
                atomicAdd(&dM_slot[gsA], dmA / fmaxf(M_slot[gsA], 1e-12f));
            }
        } else {
#endif
        dK_slot[sbA + 0 + c0] = dk0; dK_slot[sbA + 0 + c0 + 1] = dk1;
        dK_slot[sbA + 8 + c0] = dk4; dK_slot[sbA + 8 + c0 + 1] = dk5;
        dK_slot[sbA + 16 + c0] = dk8; dK_slot[sbA + 16 + c0 + 1] = dk9;
        dK_slot[sbA + 24 + c0] = dk12; dK_slot[sbA + 24 + c0 + 1] = dk13;
        dK_slot[sbA + 32 + c0] = dk16; dK_slot[sbA + 32 + c0 + 1] = dk17;
        dK_slot[sbA + 40 + c0] = dk20; dK_slot[sbA + 40 + c0 + 1] = dk21;
        dK_slot[sbA + 48 + c0] = dk24; dK_slot[sbA + 48 + c0 + 1] = dk25;
        dK_slot[sbA + 56 + c0] = dk28; dK_slot[sbA + 56 + c0 + 1] = dk29;
        dV_slot[sbA + 0 + c0] = dv0; dV_slot[sbA + 0 + c0 + 1] = dv1;
        dV_slot[sbA + 8 + c0] = dv4; dV_slot[sbA + 8 + c0 + 1] = dv5;
        dV_slot[sbA + 16 + c0] = dv8; dV_slot[sbA + 16 + c0 + 1] = dv9;
        dV_slot[sbA + 24 + c0] = dv12; dV_slot[sbA + 24 + c0 + 1] = dv13;
        dV_slot[sbA + 32 + c0] = dv16; dV_slot[sbA + 32 + c0 + 1] = dv17;
        dV_slot[sbA + 40 + c0] = dv20; dV_slot[sbA + 40 + c0 + 1] = dv21;
        dV_slot[sbA + 48 + c0] = dv24; dV_slot[sbA + 48 + c0 + 1] = dv25;
        dV_slot[sbA + 56 + c0] = dv28; dV_slot[sbA + 56 + c0 + 1] = dv29;
#if HEAD_DIM == 128
        dK_slot[sbA + 64 + c0] = dk32; dK_slot[sbA + 64 + c0 + 1] = dk33;
        dK_slot[sbA + 72 + c0] = dk36; dK_slot[sbA + 72 + c0 + 1] = dk37;
        dK_slot[sbA + 80 + c0] = dk40; dK_slot[sbA + 80 + c0 + 1] = dk41;
        dK_slot[sbA + 88 + c0] = dk44; dK_slot[sbA + 88 + c0 + 1] = dk45;
        dK_slot[sbA + 96 + c0] = dk48; dK_slot[sbA + 96 + c0 + 1] = dk49;
        dK_slot[sbA + 104 + c0] = dk52; dK_slot[sbA + 104 + c0 + 1] = dk53;
        dK_slot[sbA + 112 + c0] = dk56; dK_slot[sbA + 112 + c0 + 1] = dk57;
        dK_slot[sbA + 120 + c0] = dk60; dK_slot[sbA + 120 + c0 + 1] = dk61;
        dV_slot[sbA + 64 + c0] = dv32; dV_slot[sbA + 64 + c0 + 1] = dv33;
        dV_slot[sbA + 72 + c0] = dv36; dV_slot[sbA + 72 + c0 + 1] = dv37;
        dV_slot[sbA + 80 + c0] = dv40; dV_slot[sbA + 80 + c0 + 1] = dv41;
        dV_slot[sbA + 88 + c0] = dv44; dV_slot[sbA + 88 + c0 + 1] = dv45;
        dV_slot[sbA + 96 + c0] = dv48; dV_slot[sbA + 96 + c0 + 1] = dv49;
        dV_slot[sbA + 104 + c0] = dv52; dV_slot[sbA + 104 + c0 + 1] = dv53;
        dV_slot[sbA + 112 + c0] = dv56; dV_slot[sbA + 112 + c0 + 1] = dv57;
        dV_slot[sbA + 120 + c0] = dv60; dV_slot[sbA + 120 + c0 + 1] = dv61;
#endif
        if (t4 == 0) {
            dM_slot[gsA] = dmA / fmaxf(M_slot[gsA], 1e-12f);
        }
#if HEAD_DIM == 64
        }
#endif
    }
    if (valB) {
        const int gsB = s_off + s_blk0 + srowB;
        const long long sbB = (long long)gsB * HEAD_DIM;
        const int c0 = 2 * t4;
#if HEAD_DIM == 64
        if (q_splits > 1) {
            atomicAdd(&dK_slot[sbB + 0 + c0], dk2); atomicAdd(&dK_slot[sbB + 0 + c0 + 1], dk3);
            atomicAdd(&dK_slot[sbB + 8 + c0], dk6); atomicAdd(&dK_slot[sbB + 8 + c0 + 1], dk7);
            atomicAdd(&dK_slot[sbB + 16 + c0], dk10); atomicAdd(&dK_slot[sbB + 16 + c0 + 1], dk11);
            atomicAdd(&dK_slot[sbB + 24 + c0], dk14); atomicAdd(&dK_slot[sbB + 24 + c0 + 1], dk15);
            atomicAdd(&dK_slot[sbB + 32 + c0], dk18); atomicAdd(&dK_slot[sbB + 32 + c0 + 1], dk19);
            atomicAdd(&dK_slot[sbB + 40 + c0], dk22); atomicAdd(&dK_slot[sbB + 40 + c0 + 1], dk23);
            atomicAdd(&dK_slot[sbB + 48 + c0], dk26); atomicAdd(&dK_slot[sbB + 48 + c0 + 1], dk27);
            atomicAdd(&dK_slot[sbB + 56 + c0], dk30); atomicAdd(&dK_slot[sbB + 56 + c0 + 1], dk31);
            atomicAdd(&dV_slot[sbB + 0 + c0], dv2); atomicAdd(&dV_slot[sbB + 0 + c0 + 1], dv3);
            atomicAdd(&dV_slot[sbB + 8 + c0], dv6); atomicAdd(&dV_slot[sbB + 8 + c0 + 1], dv7);
            atomicAdd(&dV_slot[sbB + 16 + c0], dv10); atomicAdd(&dV_slot[sbB + 16 + c0 + 1], dv11);
            atomicAdd(&dV_slot[sbB + 24 + c0], dv14); atomicAdd(&dV_slot[sbB + 24 + c0 + 1], dv15);
            atomicAdd(&dV_slot[sbB + 32 + c0], dv18); atomicAdd(&dV_slot[sbB + 32 + c0 + 1], dv19);
            atomicAdd(&dV_slot[sbB + 40 + c0], dv22); atomicAdd(&dV_slot[sbB + 40 + c0 + 1], dv23);
            atomicAdd(&dV_slot[sbB + 48 + c0], dv26); atomicAdd(&dV_slot[sbB + 48 + c0 + 1], dv27);
            atomicAdd(&dV_slot[sbB + 56 + c0], dv30); atomicAdd(&dV_slot[sbB + 56 + c0 + 1], dv31);
            if (t4 == 0 && dmB != 0.0f) {
                atomicAdd(&dM_slot[gsB], dmB / fmaxf(M_slot[gsB], 1e-12f));
            }
        } else {
#endif
        dK_slot[sbB + 0 + c0] = dk2; dK_slot[sbB + 0 + c0 + 1] = dk3;
        dK_slot[sbB + 8 + c0] = dk6; dK_slot[sbB + 8 + c0 + 1] = dk7;
        dK_slot[sbB + 16 + c0] = dk10; dK_slot[sbB + 16 + c0 + 1] = dk11;
        dK_slot[sbB + 24 + c0] = dk14; dK_slot[sbB + 24 + c0 + 1] = dk15;
        dK_slot[sbB + 32 + c0] = dk18; dK_slot[sbB + 32 + c0 + 1] = dk19;
        dK_slot[sbB + 40 + c0] = dk22; dK_slot[sbB + 40 + c0 + 1] = dk23;
        dK_slot[sbB + 48 + c0] = dk26; dK_slot[sbB + 48 + c0 + 1] = dk27;
        dK_slot[sbB + 56 + c0] = dk30; dK_slot[sbB + 56 + c0 + 1] = dk31;
        dV_slot[sbB + 0 + c0] = dv2; dV_slot[sbB + 0 + c0 + 1] = dv3;
        dV_slot[sbB + 8 + c0] = dv6; dV_slot[sbB + 8 + c0 + 1] = dv7;
        dV_slot[sbB + 16 + c0] = dv10; dV_slot[sbB + 16 + c0 + 1] = dv11;
        dV_slot[sbB + 24 + c0] = dv14; dV_slot[sbB + 24 + c0 + 1] = dv15;
        dV_slot[sbB + 32 + c0] = dv18; dV_slot[sbB + 32 + c0 + 1] = dv19;
        dV_slot[sbB + 40 + c0] = dv22; dV_slot[sbB + 40 + c0 + 1] = dv23;
        dV_slot[sbB + 48 + c0] = dv26; dV_slot[sbB + 48 + c0 + 1] = dv27;
        dV_slot[sbB + 56 + c0] = dv30; dV_slot[sbB + 56 + c0 + 1] = dv31;
#if HEAD_DIM == 128
        dK_slot[sbB + 64 + c0] = dk34; dK_slot[sbB + 64 + c0 + 1] = dk35;
        dK_slot[sbB + 72 + c0] = dk38; dK_slot[sbB + 72 + c0 + 1] = dk39;
        dK_slot[sbB + 80 + c0] = dk42; dK_slot[sbB + 80 + c0 + 1] = dk43;
        dK_slot[sbB + 88 + c0] = dk46; dK_slot[sbB + 88 + c0 + 1] = dk47;
        dK_slot[sbB + 96 + c0] = dk50; dK_slot[sbB + 96 + c0 + 1] = dk51;
        dK_slot[sbB + 104 + c0] = dk54; dK_slot[sbB + 104 + c0 + 1] = dk55;
        dK_slot[sbB + 112 + c0] = dk58; dK_slot[sbB + 112 + c0 + 1] = dk59;
        dK_slot[sbB + 120 + c0] = dk62; dK_slot[sbB + 120 + c0 + 1] = dk63;
        dV_slot[sbB + 64 + c0] = dv34; dV_slot[sbB + 64 + c0 + 1] = dv35;
        dV_slot[sbB + 72 + c0] = dv38; dV_slot[sbB + 72 + c0 + 1] = dv39;
        dV_slot[sbB + 80 + c0] = dv42; dV_slot[sbB + 80 + c0 + 1] = dv43;
        dV_slot[sbB + 88 + c0] = dv46; dV_slot[sbB + 88 + c0 + 1] = dv47;
        dV_slot[sbB + 96 + c0] = dv50; dV_slot[sbB + 96 + c0 + 1] = dv51;
        dV_slot[sbB + 104 + c0] = dv54; dV_slot[sbB + 104 + c0 + 1] = dv55;
        dV_slot[sbB + 112 + c0] = dv58; dV_slot[sbB + 112 + c0 + 1] = dv59;
        dV_slot[sbB + 120 + c0] = dv62; dV_slot[sbB + 120 + c0 + 1] = dv63;
#endif
        if (t4 == 0) {
            dM_slot[gsB] = dmB / fmaxf(M_slot[gsB], 1e-12f);
        }
#if HEAD_DIM == 64
        }
#endif
    }
}

// 仅在 n_closed <= 256 且启用 Split-Q 时清零该 head 活跃槽的 dK/dV/dM（避免清零整个 S_cap!）
extern "C" __global__ __launch_bounds__(128, 4) void slot_zero_active_slots_kernel(
    const int* __restrict__ head_offs,
    float* __restrict__ dK_slot,
    float* __restrict__ dV_slot,
    float* __restrict__ dM_slot,
    int T_q,
    int grid_y_kv
) {
#if HEAD_DIM == 64
    const int bh = blockIdx.x;
    const int s_off = head_offs[bh];
    const int n_closed = head_offs[bh + 1] - s_off;
    if (!(n_closed > 0 && n_closed <= 256 && T_q > TC_KV_BQ)) return;
    const int n_sb = (n_closed + TC_KV_BS - 1) / TC_KV_BS;
    const int tot_q_tiles = (T_q + TC_KV_BQ - 1) / TC_KV_BQ;
    int cap_splits = grid_y_kv / n_sb;
    if (cap_splits > 8) cap_splits = 8;
    if (cap_splits > tot_q_tiles) cap_splits = tot_q_tiles;
    if (cap_splits < 2) return;
    const int n_vec = (n_closed * HEAD_DIM) >> 2;
    float4* dk4 = reinterpret_cast<float4*>(dK_slot + (long long)s_off * HEAD_DIM);
    float4* dv4 = reinterpret_cast<float4*>(dV_slot + (long long)s_off * HEAD_DIM);
    const float4 z4 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    for (int i = threadIdx.x; i < n_vec; i += 128) {
        dk4[i] = z4;
        dv4[i] = z4;
    }
    for (int i = threadIdx.x; i < n_closed; i += 128) {
        dM_slot[s_off + i] = 0.0f;
    }
#else
    (void)head_offs; (void)dK_slot; (void)dV_slot; (void)dM_slot; (void)T_q; (void)grid_y_kv;
#endif
}

// 逆向扫描单步辅助（32-lane warp 合作，零 __syncthreads()）
static __device__ __forceinline__ void scan_bwd_step_warp(
    int t, int b, int T, int H, int bh, int s_off, int dtype_code, int gv_is_bf16, bool write_tok,
    const void* __restrict__ k_in,
    const void* __restrict__ v_in,
    const float* __restrict__ K_slot,
    const float* __restrict__ V_slot,
    const float* __restrict__ M_slot,
    const int* __restrict__ slot_ends,
    const float* __restrict__ dK_slot,
    const float* __restrict__ dV_slot,
    const float* __restrict__ dM_slot,
    const void* __restrict__ G_k_by_t,
    const void* __restrict__ G_v_by_t,
    const float* __restrict__ G_c_by_t,
    const float* __restrict__ inv_om_by_t,
    const unsigned char* __restrict__ b_flags,
    const float* __restrict__ w_eff_buf,
    const float* __restrict__ w_sig_buf,
    const float* __restrict__ p_b_buf,
    void* __restrict__ dk_out,
    void* __restrict__ dv_out,
    float* __restrict__ dw_raw_out,
    float* __restrict__ du_b_out,
    int& sc,
    bool& cur_closed,
    float& suf_Gk0, float& suf_Gk1, float& suf_Gk2, float& suf_Gk3,
    float& suf_Gv0, float& suf_Gv1, float& suf_Gv2, float& suf_Gv3,
    float& suf_Gc,
    float& cdk0, float& cdk1, float& cdk2, float& cdk3,
    float& cdv0, float& cdv1, float& cdv2, float& cdv3,
    float& cU0, float& cU1, float& cU2, float& cU3,
    float& cV0, float& cV1, float& cV2, float& cV3,
    float& cur_m
) {
    const int lane = threadIdx.x & 31;
    const long long bht = (long long)bh * T + t;
    const long long bth = ((long long)b * T + t) * H + (bh - b * H);
    const long long bt_vec = bht * HEAD_DIM;

    if (sc >= s_off && slot_ends[sc] == t) {
        const long long s_base = (long long)sc * HEAD_DIM;
        const float m_c = fmaxf(M_slot[sc], 1e-12f);
        const float inv_mc = 1.0f / m_c;
        const float dk0 = dK_slot[s_base + lane], dk1 = dK_slot[s_base + 32 + lane];
        const float dv0 = dV_slot[s_base + lane], dv1 = dV_slot[s_base + 32 + lane];
        const float k0 = K_slot[s_base + lane], k1 = K_slot[s_base + 32 + lane];
        const float v0 = V_slot[s_base + lane], v1 = V_slot[s_base + 32 + lane];
        suf_Gk0 = dk0 * inv_mc; suf_Gk1 = dk1 * inv_mc;
        suf_Gv0 = dv0 * inv_mc; suf_Gv1 = dv1 * inv_mc;
        cdk0 = dk0; cdk1 = dk1;
        cdv0 = dv0; cdv1 = dv1;
        cU0 = 0.0f; cU1 = 0.0f; cV0 = 0.0f; cV1 = 0.0f;
        float gcdot = dk0 * k0 + dk1 * k1 + dv0 * v0 + dv1 * v1;
#if HEAD_DIM == 128
        const float dk2 = dK_slot[s_base + 64 + lane], dk3 = dK_slot[s_base + 96 + lane];
        const float dv2 = dV_slot[s_base + 64 + lane], dv3 = dV_slot[s_base + 96 + lane];
        const float k2 = K_slot[s_base + 64 + lane], k3 = K_slot[s_base + 96 + lane];
        const float v2 = V_slot[s_base + 64 + lane], v3 = V_slot[s_base + 96 + lane];
        suf_Gk2 = dk2 * inv_mc; suf_Gk3 = dk3 * inv_mc;
        suf_Gv2 = dv2 * inv_mc; suf_Gv3 = dv3 * inv_mc;
        cdk2 = dk2; cdk3 = dk3;
        cdv2 = dv2; cdv3 = dv3;
        cU2 = 0.0f; cU3 = 0.0f; cV2 = 0.0f; cV3 = 0.0f;
        gcdot += dk2 * k2 + dk3 * k3 + dv2 * v2 + dv3 * v3;
#endif
        gcdot = warp_sum_32(gcdot);
        suf_Gc = dM_slot[sc] - gcdot * inv_mc;
        cur_m = 0.0f;
        cur_closed = true;
    }

    const float inv_om_t = inv_om_by_t[bht];
    const float weff = w_eff_buf[bht];
    const long long kv_off = bth * HEAD_DIM;
    float dw_part = 0.0f;
    const bool has_open_g = (inv_om_t != 0.0f);
    const unsigned short* gk_bf = reinterpret_cast<const unsigned short*>(G_k_by_t);
    const unsigned short* gv_bf = reinterpret_cast<const unsigned short*>(G_v_by_t);
    const float* gk_fp = reinterpret_cast<const float*>(G_k_by_t);
    const float* gv_fp = reinterpret_cast<const float*>(G_v_by_t);
    {
        const float dko = has_open_g ? (gv_is_bf16 ? bf16_bits_to_f32(gk_bf[bt_vec + lane]) : gk_fp[bt_vec + lane]) : 0.0f;
        const float dvo = has_open_g ? (gv_is_bf16 ? bf16_bits_to_f32(gv_bf[bt_vec + lane]) : gv_fp[bt_vec + lane]) : 0.0f;
        const float kv_k = load_elem(k_in, kv_off + lane, dtype_code);
        const float kv_v = load_elem(v_in, kv_off + lane, dtype_code);
        suf_Gk0 += dko * inv_om_t; suf_Gv0 += dvo * inv_om_t;
        cdk0 += dko; cdv0 += dvo;
        cU0 += weff * kv_k; cV0 += weff * kv_v;
        dw_part += suf_Gk0 * kv_k + suf_Gv0 * kv_v;
    }
    {
        const float dko = has_open_g ? (gv_is_bf16 ? bf16_bits_to_f32(gk_bf[bt_vec + 32 + lane]) : gk_fp[bt_vec + 32 + lane]) : 0.0f;
        const float dvo = has_open_g ? (gv_is_bf16 ? bf16_bits_to_f32(gv_bf[bt_vec + 32 + lane]) : gv_fp[bt_vec + 32 + lane]) : 0.0f;
        const float kv_k = load_elem(k_in, kv_off + 32 + lane, dtype_code);
        const float kv_v = load_elem(v_in, kv_off + 32 + lane, dtype_code);
        suf_Gk1 += dko * inv_om_t; suf_Gv1 += dvo * inv_om_t;
        cdk1 += dko; cdv1 += dvo;
        cU1 += weff * kv_k; cV1 += weff * kv_v;
        dw_part += suf_Gk1 * kv_k + suf_Gv1 * kv_v;
    }
#if HEAD_DIM == 128
    {
        const float dko = has_open_g ? (gv_is_bf16 ? bf16_bits_to_f32(gk_bf[bt_vec + 64 + lane]) : gk_fp[bt_vec + 64 + lane]) : 0.0f;
        const float dvo = has_open_g ? (gv_is_bf16 ? bf16_bits_to_f32(gv_bf[bt_vec + 64 + lane]) : gv_fp[bt_vec + 64 + lane]) : 0.0f;
        const float kv_k = load_elem(k_in, kv_off + 64 + lane, dtype_code);
        const float kv_v = load_elem(v_in, kv_off + 64 + lane, dtype_code);
        suf_Gk2 += dko * inv_om_t; suf_Gv2 += dvo * inv_om_t;
        cdk2 += dko; cdv2 += dvo;
        cU2 += weff * kv_k; cV2 += weff * kv_v;
        dw_part += suf_Gk2 * kv_k + suf_Gv2 * kv_v;
    }
    {
        const float dko = has_open_g ? (gv_is_bf16 ? bf16_bits_to_f32(gk_bf[bt_vec + 96 + lane]) : gk_fp[bt_vec + 96 + lane]) : 0.0f;
        const float dvo = has_open_g ? (gv_is_bf16 ? bf16_bits_to_f32(gv_bf[bt_vec + 96 + lane]) : gv_fp[bt_vec + 96 + lane]) : 0.0f;
        const float kv_k = load_elem(k_in, kv_off + 96 + lane, dtype_code);
        const float kv_v = load_elem(v_in, kv_off + 96 + lane, dtype_code);
        suf_Gk3 += dko * inv_om_t; suf_Gv3 += dvo * inv_om_t;
        cdk3 += dko; cdv3 += dvo;
        cU3 += weff * kv_k; cV3 += weff * kv_v;
        dw_part += suf_Gk3 * kv_k + suf_Gv3 * kv_v;
    }
#endif
    const float tot_dw = warp_sum_32(dw_part);
    suf_Gc += G_c_by_t[bht];
    cur_m += weff;

    const unsigned char flg = b_flags[bht];
    if (write_tok) {
        store_elem(dk_out, kv_off + lane, weff * suf_Gk0, dtype_code);
        store_elem(dk_out, kv_off + 32 + lane, weff * suf_Gk1, dtype_code);
        store_elem(dv_out, kv_off + lane, weff * suf_Gv0, dtype_code);
        store_elem(dv_out, kv_off + 32 + lane, weff * suf_Gv1, dtype_code);
#if HEAD_DIM == 128
        store_elem(dk_out, kv_off + 64 + lane, weff * suf_Gk2, dtype_code);
        store_elem(dk_out, kv_off + 96 + lane, weff * suf_Gk3, dtype_code);
        store_elem(dv_out, kv_off + 64 + lane, weff * suf_Gv2, dtype_code);
        store_elem(dv_out, kv_off + 96 + lane, weff * suf_Gv3, dtype_code);
#endif
        if (lane == 0) {
            const bool b_orig = ((flg & 8) != 0);
            const float ws = w_sig_buf[bht];
            dw_raw_out[bth] = ws * (1.0f - ws) * (tot_dw + suf_Gc);
        }
    }

    const bool is_seal = ((flg & 1) != 0);
    const bool is_rst = ((flg & 2) != 0);
    const bool is_forced = ((flg & 4) != 0);

    if (is_seal) {
        if (write_tok) {
            const int s_prev = cur_closed ? (sc - 1) : sc;
            if (t > 0 && !is_forced && s_prev >= s_off && (slot_ends[s_prev] == t - 1)) {
                const long long sp_base = (long long)s_prev * HEAD_DIM;
                const float ms = M_slot[s_prev];
                const bool nxt_closed = cur_closed;
                const int s_nxt = sc;
                const float m_nxt = nxt_closed ? M_slot[s_nxt] : cur_m;
                const float inv_mn = 1.0f / fmaxf(m_nxt, 1e-12f);
                const float inv_sum = 1.0f / fmaxf(ms + m_nxt, 1e-12f);

                const float ks0 = K_slot[sp_base + lane], ks1 = K_slot[sp_base + 32 + lane];
                const float vs0 = V_slot[sp_base + lane], vs1 = V_slot[sp_base + 32 + lane];
                const float dks0 = dK_slot[sp_base + lane], dks1 = dK_slot[sp_base + 32 + lane];
                const float dvs0 = dV_slot[sp_base + lane], dvs1 = dV_slot[sp_base + 32 + lane];
                const float kn0 = nxt_closed ? K_slot[(long long)s_nxt * HEAD_DIM + lane] : (cU0 * inv_mn);
                const float kn1 = nxt_closed ? K_slot[(long long)s_nxt * HEAD_DIM + 32 + lane] : (cU1 * inv_mn);
                const float vn0 = nxt_closed ? V_slot[(long long)s_nxt * HEAD_DIM + lane] : (cV0 * inv_mn);
                const float vn1 = nxt_closed ? V_slot[(long long)s_nxt * HEAD_DIM + 32 + lane] : (cV1 * inv_mn);

                float term =
                    ((m_nxt * dks0 - ms * cdk0) * inv_sum) * (ks0 - kn0) +
                    ((m_nxt * dvs0 - ms * cdv0) * inv_sum) * (vs0 - vn0) +
                    ((m_nxt * dks1 - ms * cdk1) * inv_sum) * (ks1 - kn1) +
                    ((m_nxt * dvs1 - ms * cdv1) * inv_sum) * (vs1 - vn1);
#if HEAD_DIM == 128
                const float ks2 = K_slot[sp_base + 64 + lane], ks3 = K_slot[sp_base + 96 + lane];
                const float vs2 = V_slot[sp_base + 64 + lane], vs3 = V_slot[sp_base + 96 + lane];
                const float dks2 = dK_slot[sp_base + 64 + lane], dks3 = dK_slot[sp_base + 96 + lane];
                const float dvs2 = dV_slot[sp_base + 64 + lane], dvs3 = dV_slot[sp_base + 96 + lane];
                const float kn2 = nxt_closed ? K_slot[(long long)s_nxt * HEAD_DIM + 64 + lane] : (cU2 * inv_mn);
                const float kn3 = nxt_closed ? K_slot[(long long)s_nxt * HEAD_DIM + 96 + lane] : (cU3 * inv_mn);
                const float vn2 = nxt_closed ? V_slot[(long long)s_nxt * HEAD_DIM + 64 + lane] : (cV2 * inv_mn);
                const float vn3 = nxt_closed ? V_slot[(long long)s_nxt * HEAD_DIM + 96 + lane] : (cV3 * inv_mn);
                term +=
                    ((m_nxt * dks2 - ms * cdk2) * inv_sum) * (ks2 - kn2) +
                    ((m_nxt * dvs2 - ms * cdv2) * inv_sum) * (vs2 - vn2) +
                    ((m_nxt * dks3 - ms * cdk3) * inv_sum) * (ks3 - kn3) +
                    ((m_nxt * dvs3 - ms * cdv3) * inv_sum) * (vs3 - vn3);
#endif
                const float tot_ste = warp_sum_32(term);
                if (lane == 0) {
                    const float pb = p_b_buf[bht];
                    du_b_out[bth] = pb * (1.0f - pb) * tot_ste;
                }
            } else if (lane == 0) {
                du_b_out[bth] = 0.0f;
            }
        }
        suf_Gk0 = 0.0f; suf_Gk1 = 0.0f; suf_Gv0 = 0.0f; suf_Gv1 = 0.0f;
        cdk0 = 0.0f; cdk1 = 0.0f; cdv0 = 0.0f; cdv1 = 0.0f;
        cU0 = 0.0f; cU1 = 0.0f; cV0 = 0.0f; cV1 = 0.0f;
#if HEAD_DIM == 128
        suf_Gk2 = 0.0f; suf_Gk3 = 0.0f; suf_Gv2 = 0.0f; suf_Gv3 = 0.0f;
        cdk2 = 0.0f; cdk3 = 0.0f; cdv2 = 0.0f; cdv3 = 0.0f;
        cU2 = 0.0f; cU3 = 0.0f; cV2 = 0.0f; cV3 = 0.0f;
#endif
        suf_Gc = 0.0f;
        cur_m = 0.0f;
        if (cur_closed) sc -= 1;
        cur_closed = false;
    } else {
        if (write_tok && lane == 0) {
            du_b_out[bth] = 0.0f;
        }
        if (is_rst) {
            suf_Gk0 = 0.0f; suf_Gk1 = 0.0f; suf_Gv0 = 0.0f; suf_Gv1 = 0.0f;
            cdk0 = 0.0f; cdk1 = 0.0f; cdv0 = 0.0f; cdv1 = 0.0f;
            cU0 = 0.0f; cU1 = 0.0f; cV0 = 0.0f; cV1 = 0.0f;
#if HEAD_DIM == 128
            suf_Gk2 = 0.0f; suf_Gk3 = 0.0f; suf_Gv2 = 0.0f; suf_Gv3 = 0.0f;
            cdk2 = 0.0f; cdk3 = 0.0f; cdv2 = 0.0f; cdv3 = 0.0f;
            cU2 = 0.0f; cU3 = 0.0f; cV2 = 0.0f; cV3 = 0.0f;
#endif
            suf_Gc = 0.0f;
            cur_m = 0.0f;
        }
    }
}

// Kernel 3c-1: 并行逆向写侧扫描 Pass 1（每 warp 1 个 64-token 块，零 __syncthreads()）
extern "C" __global__ __launch_bounds__(128, 4) void slot_scan_bwd_kernel(
    const void* __restrict__ k_in,
    const void* __restrict__ v_in,
    const int* __restrict__ head_offs,
    const float* __restrict__ K_slot,
    const float* __restrict__ V_slot,
    const float* __restrict__ M_slot,
    const int* __restrict__ slot_starts,
    const int* __restrict__ slot_ends,
    const float* __restrict__ dK_slot,
    const float* __restrict__ dV_slot,
    const float* __restrict__ dM_slot,
    const void* __restrict__ G_k_by_t,
    const void* __restrict__ G_v_by_t,
    const float* __restrict__ G_c_by_t,
    const float* __restrict__ inv_om_by_t,
    const unsigned char* __restrict__ b_flags,
    const float* __restrict__ w_eff_buf,
    const float* __restrict__ w_sig_buf,
    const float* __restrict__ p_b_buf,
    void* __restrict__ dk_out,
    void* __restrict__ dv_out,
    float* __restrict__ dw_raw_out,
    float* __restrict__ du_b_out,
    float* __restrict__ chunk_bwd_suf_buf,
    int* __restrict__ chunk_bwd_meta,
    int B,
    int T,
    int H,
    int n_chunks,
    int dtype_code,
    int gv_is_bf16
) {
    const int warp_gid = (blockIdx.x << 2) + (threadIdx.x >> 5);
    if (warp_gid >= B * H * n_chunks) return;

    const int lane = threadIdx.x & 31;
    const int bh = warp_gid / n_chunks;
    const int c = warp_gid - bh * n_chunks;
    const int b = bh / H;
    const int t0 = c * C_SCAN;
    const int len = min(C_SCAN, T - t0);
    const int t_end = t0 + len - 1;

    const int s_off = head_offs[bh];
    const int s_end = head_offs[bh + 1];
    int sc = upper_bound_i32(slot_starts, s_off, s_end, t_end) - 1;
    bool cur_closed = (sc >= s_off && t_end <= slot_ends[sc]);
    const int sc_init = sc;
    const int closed_init = cur_closed ? 1 : 0;

    const bool next_is_rst = (c == n_chunks - 1) || ((b_flags[(long long)bh * T + t0 + len] & 3) != 0);
    const bool valid0 = (lane < len);
    const bool valid1 = ((32 + lane) < len);
    const unsigned int m0 = __ballot_sync(0xffffffffu, valid0 && ((b_flags[(long long)bh * T + t0 + lane] & 3) != 0));
    const unsigned int m1 = __ballot_sync(0xffffffffu, valid1 && ((b_flags[(long long)bh * T + t0 + 32 + lane] & 3) != 0));
    const int last_rst = (m1 != 0u) ? (32 + 31 - __clz(m1)) : ((m0 != 0u) ? (31 - __clz(m0)) : -1);

    float suf_Gk0=0,suf_Gk1=0,suf_Gk2=0,suf_Gk3=0;
    float suf_Gv0=0,suf_Gv1=0,suf_Gv2=0,suf_Gv3=0;
    float cdk0=0,cdk1=0,cdk2=0,cdk3=0;
    float cdv0=0,cdv1=0,cdv2=0,cdv3=0;
    float cU0=0,cU1=0,cU2=0,cU3=0;
    float cV0=0,cV1=0,cV2=0,cV3=0;
    float suf_Gc = 0.0f, cur_m = 0.0f;

    for (int tt = len - 1; tt >= 0; --tt) {
        const bool write_tok = next_is_rst || (tt < last_rst);
        scan_bwd_step_warp(
            t0 + tt, b, T, H, bh, s_off, dtype_code, gv_is_bf16, write_tok,
            k_in, v_in, K_slot, V_slot, M_slot, slot_ends, dK_slot, dV_slot, dM_slot,
            G_k_by_t, G_v_by_t, G_c_by_t, inv_om_by_t,
            b_flags, w_eff_buf, w_sig_buf, p_b_buf,
            dk_out, dv_out, dw_raw_out, du_b_out,
            sc, cur_closed,
            suf_Gk0, suf_Gk1, suf_Gk2, suf_Gk3,
            suf_Gv0, suf_Gv1, suf_Gv2, suf_Gv3,
            suf_Gc,
            cdk0, cdk1, cdk2, cdk3,
            cdv0, cdv1, cdv2, cdv3,
            cU0, cU1, cU2, cU3,
            cV0, cV1, cV2, cV3,
            cur_m
        );
    }

    if (n_chunks > 1) {
        const int bwd_stride = 6 * HEAD_DIM + 4;
        const long long sbase = ((long long)bh * n_chunks + c) * bwd_stride;
        chunk_bwd_suf_buf[sbase + 0 * HEAD_DIM + lane] = suf_Gk0;
        chunk_bwd_suf_buf[sbase + 0 * HEAD_DIM + 32 + lane] = suf_Gk1;
        chunk_bwd_suf_buf[sbase + 1 * HEAD_DIM + lane] = suf_Gv0;
        chunk_bwd_suf_buf[sbase + 1 * HEAD_DIM + 32 + lane] = suf_Gv1;
        chunk_bwd_suf_buf[sbase + 2 * HEAD_DIM + lane] = cdk0;
        chunk_bwd_suf_buf[sbase + 2 * HEAD_DIM + 32 + lane] = cdk1;
        chunk_bwd_suf_buf[sbase + 3 * HEAD_DIM + lane] = cdv0;
        chunk_bwd_suf_buf[sbase + 3 * HEAD_DIM + 32 + lane] = cdv1;
        chunk_bwd_suf_buf[sbase + 4 * HEAD_DIM + lane] = cU0;
        chunk_bwd_suf_buf[sbase + 4 * HEAD_DIM + 32 + lane] = cU1;
        chunk_bwd_suf_buf[sbase + 5 * HEAD_DIM + lane] = cV0;
        chunk_bwd_suf_buf[sbase + 5 * HEAD_DIM + 32 + lane] = cV1;
#if HEAD_DIM == 128
        chunk_bwd_suf_buf[sbase + 0 * HEAD_DIM + 64 + lane] = suf_Gk2;
        chunk_bwd_suf_buf[sbase + 0 * HEAD_DIM + 96 + lane] = suf_Gk3;
        chunk_bwd_suf_buf[sbase + 1 * HEAD_DIM + 64 + lane] = suf_Gv2;
        chunk_bwd_suf_buf[sbase + 1 * HEAD_DIM + 96 + lane] = suf_Gv3;
        chunk_bwd_suf_buf[sbase + 2 * HEAD_DIM + 64 + lane] = cdk2;
        chunk_bwd_suf_buf[sbase + 2 * HEAD_DIM + 96 + lane] = cdk3;
        chunk_bwd_suf_buf[sbase + 3 * HEAD_DIM + 64 + lane] = cdv2;
        chunk_bwd_suf_buf[sbase + 3 * HEAD_DIM + 96 + lane] = cdv3;
        chunk_bwd_suf_buf[sbase + 4 * HEAD_DIM + 64 + lane] = cU2;
        chunk_bwd_suf_buf[sbase + 4 * HEAD_DIM + 96 + lane] = cU3;
        chunk_bwd_suf_buf[sbase + 5 * HEAD_DIM + 64 + lane] = cV2;
        chunk_bwd_suf_buf[sbase + 5 * HEAD_DIM + 96 + lane] = cV3;
#endif
        if (lane == 0) {
            chunk_bwd_suf_buf[sbase + 6 * HEAD_DIM + 0] = suf_Gc;
            chunk_bwd_suf_buf[sbase + 6 * HEAD_DIM + 1] = cur_m;
            const int needs_fix = next_is_rst ? 0 : ((last_rst >= 0) ? 1 : 2);
            const long long mbase = ((long long)bh * n_chunks + c) * 4;
            chunk_bwd_meta[mbase + 0] = last_rst;
            chunk_bwd_meta[mbase + 1] = needs_fix;
            chunk_bwd_meta[mbase + 2] = sc_init;
            chunk_bwd_meta[mbase + 3] = closed_init;
        }
    }
}

// Kernel 3c-2: O(1) 并行逆向块边界后缀合并（每 (bh, chunk) 1 warp 全并行，仅 n_chunks > 1 启动）
extern "C" __global__ __launch_bounds__(128, 4) void slot_scan_bwd_merge_kernel(
    const float* __restrict__ chunk_bwd_suf_buf,
    const int* __restrict__ chunk_bwd_meta,
    float* __restrict__ chunk_bwd_in_buf,
    int B,
    int H,
    int n_chunks
) {
    const int warp_gid = (blockIdx.x << 2) + (threadIdx.x >> 5);
    if (warp_gid >= B * H * n_chunks) return;
    const int bh = warp_gid / n_chunks;
    const int c = warp_gid - bh * n_chunks;
    const int needs_fix = chunk_bwd_meta[((long long)bh * n_chunks + c) * 4 + 1];
    if (needs_fix == 0) return;

    const int lane = threadIdx.x & 31;
    const int bwd_stride = 6 * HEAD_DIM + 4;

    float in_Gk0=0,in_Gk1=0,in_Gk2=0,in_Gk3=0;
    float in_Gv0=0,in_Gv1=0,in_Gv2=0,in_Gv3=0;
    float in_dk0=0,in_dk1=0,in_dk2=0,in_dk3=0;
    float in_dv0=0,in_dv1=0,in_dv2=0,in_dv3=0;
    float in_U0=0,in_U1=0,in_U2=0,in_U3=0;
    float in_V0=0,in_V1=0,in_V2=0,in_V3=0;
    float in_Gc = 0.0f, in_m = 0.0f;

    for (int k = c + 1; k < n_chunks; ++k) {
        const long long kbase = ((long long)bh * n_chunks + k) * bwd_stride;
        const int nf_k = chunk_bwd_meta[((long long)bh * n_chunks + k) * 4 + 1];
        in_Gk0 += chunk_bwd_suf_buf[kbase + 0 * HEAD_DIM + lane];
        in_Gk1 += chunk_bwd_suf_buf[kbase + 0 * HEAD_DIM + 32 + lane];
        in_Gv0 += chunk_bwd_suf_buf[kbase + 1 * HEAD_DIM + lane];
        in_Gv1 += chunk_bwd_suf_buf[kbase + 1 * HEAD_DIM + 32 + lane];
        in_dk0 += chunk_bwd_suf_buf[kbase + 2 * HEAD_DIM + lane];
        in_dk1 += chunk_bwd_suf_buf[kbase + 2 * HEAD_DIM + 32 + lane];
        in_dv0 += chunk_bwd_suf_buf[kbase + 3 * HEAD_DIM + lane];
        in_dv1 += chunk_bwd_suf_buf[kbase + 3 * HEAD_DIM + 32 + lane];
        in_U0 += chunk_bwd_suf_buf[kbase + 4 * HEAD_DIM + lane];
        in_U1 += chunk_bwd_suf_buf[kbase + 4 * HEAD_DIM + 32 + lane];
        in_V0 += chunk_bwd_suf_buf[kbase + 5 * HEAD_DIM + lane];
        in_V1 += chunk_bwd_suf_buf[kbase + 5 * HEAD_DIM + 32 + lane];
#if HEAD_DIM == 128
        in_Gk2 += chunk_bwd_suf_buf[kbase + 0 * HEAD_DIM + 64 + lane];
        in_Gk3 += chunk_bwd_suf_buf[kbase + 0 * HEAD_DIM + 96 + lane];
        in_Gv2 += chunk_bwd_suf_buf[kbase + 1 * HEAD_DIM + 64 + lane];
        in_Gv3 += chunk_bwd_suf_buf[kbase + 1 * HEAD_DIM + 96 + lane];
        in_dk2 += chunk_bwd_suf_buf[kbase + 2 * HEAD_DIM + 64 + lane];
        in_dk3 += chunk_bwd_suf_buf[kbase + 2 * HEAD_DIM + 96 + lane];
        in_dv2 += chunk_bwd_suf_buf[kbase + 3 * HEAD_DIM + 64 + lane];
        in_dv3 += chunk_bwd_suf_buf[kbase + 3 * HEAD_DIM + 96 + lane];
        in_U2 += chunk_bwd_suf_buf[kbase + 4 * HEAD_DIM + 64 + lane];
        in_U3 += chunk_bwd_suf_buf[kbase + 4 * HEAD_DIM + 96 + lane];
        in_V2 += chunk_bwd_suf_buf[kbase + 5 * HEAD_DIM + 64 + lane];
        in_V3 += chunk_bwd_suf_buf[kbase + 5 * HEAD_DIM + 96 + lane];
#endif
        in_Gc += chunk_bwd_suf_buf[kbase + 6 * HEAD_DIM + 0];
        in_m += chunk_bwd_suf_buf[kbase + 6 * HEAD_DIM + 1];
        if (nf_k != 2) break;
    }

    const long long sbase = ((long long)bh * n_chunks + c) * bwd_stride;
    chunk_bwd_in_buf[sbase + 0 * HEAD_DIM + lane] = in_Gk0;
    chunk_bwd_in_buf[sbase + 0 * HEAD_DIM + 32 + lane] = in_Gk1;
    chunk_bwd_in_buf[sbase + 1 * HEAD_DIM + lane] = in_Gv0;
    chunk_bwd_in_buf[sbase + 1 * HEAD_DIM + 32 + lane] = in_Gv1;
    chunk_bwd_in_buf[sbase + 2 * HEAD_DIM + lane] = in_dk0;
    chunk_bwd_in_buf[sbase + 2 * HEAD_DIM + 32 + lane] = in_dk1;
    chunk_bwd_in_buf[sbase + 3 * HEAD_DIM + lane] = in_dv0;
    chunk_bwd_in_buf[sbase + 3 * HEAD_DIM + 32 + lane] = in_dv1;
    chunk_bwd_in_buf[sbase + 4 * HEAD_DIM + lane] = in_U0;
    chunk_bwd_in_buf[sbase + 4 * HEAD_DIM + 32 + lane] = in_U1;
    chunk_bwd_in_buf[sbase + 5 * HEAD_DIM + lane] = in_V0;
    chunk_bwd_in_buf[sbase + 5 * HEAD_DIM + 32 + lane] = in_V1;
#if HEAD_DIM == 128
    chunk_bwd_in_buf[sbase + 0 * HEAD_DIM + 64 + lane] = in_Gk2;
    chunk_bwd_in_buf[sbase + 0 * HEAD_DIM + 96 + lane] = in_Gk3;
    chunk_bwd_in_buf[sbase + 1 * HEAD_DIM + 64 + lane] = in_Gv2;
    chunk_bwd_in_buf[sbase + 1 * HEAD_DIM + 96 + lane] = in_Gv3;
    chunk_bwd_in_buf[sbase + 2 * HEAD_DIM + 64 + lane] = in_dk2;
    chunk_bwd_in_buf[sbase + 2 * HEAD_DIM + 96 + lane] = in_dk3;
    chunk_bwd_in_buf[sbase + 3 * HEAD_DIM + 64 + lane] = in_dv2;
    chunk_bwd_in_buf[sbase + 3 * HEAD_DIM + 96 + lane] = in_dv3;
    chunk_bwd_in_buf[sbase + 4 * HEAD_DIM + 64 + lane] = in_U2;
    chunk_bwd_in_buf[sbase + 4 * HEAD_DIM + 96 + lane] = in_U3;
    chunk_bwd_in_buf[sbase + 5 * HEAD_DIM + 64 + lane] = in_V2;
    chunk_bwd_in_buf[sbase + 5 * HEAD_DIM + 96 + lane] = in_V3;
#endif
    if (lane == 0) {
        chunk_bwd_in_buf[sbase + 6 * HEAD_DIM + 0] = in_Gc;
        chunk_bwd_in_buf[sbase + 6 * HEAD_DIM + 1] = in_m;
    }
}

// Kernel 3c-3: 并行逆向写侧扫描 Pass 2（仅补写跨块末尾 [max(0, last_rst) .. len-1]）
extern "C" __global__ __launch_bounds__(128, 4) void slot_scan_bwd_pass2_kernel(
    const void* __restrict__ k_in,
    const void* __restrict__ v_in,
    const int* __restrict__ head_offs,
    const float* __restrict__ K_slot,
    const float* __restrict__ V_slot,
    const float* __restrict__ M_slot,
    const int* __restrict__ slot_ends,
    const float* __restrict__ dK_slot,
    const float* __restrict__ dV_slot,
    const float* __restrict__ dM_slot,
    const void* __restrict__ G_k_by_t,
    const void* __restrict__ G_v_by_t,
    const float* __restrict__ G_c_by_t,
    const float* __restrict__ inv_om_by_t,
    const unsigned char* __restrict__ b_flags,
    const float* __restrict__ w_eff_buf,
    const float* __restrict__ w_sig_buf,
    const float* __restrict__ p_b_buf,
    const float* __restrict__ chunk_bwd_in_buf,
    const int* __restrict__ chunk_bwd_meta,
    void* __restrict__ dk_out,
    void* __restrict__ dv_out,
    float* __restrict__ dw_raw_out,
    float* __restrict__ du_b_out,
    int B,
    int T,
    int H,
    int n_chunks,
    int dtype_code,
    int gv_is_bf16
) {
    const int warp_gid = (blockIdx.x << 2) + (threadIdx.x >> 5);
    if (warp_gid >= B * H * n_chunks) return;

    const int lane = threadIdx.x & 31;
    const int bh = warp_gid / n_chunks;
    const int c = warp_gid - bh * n_chunks;
    const long long mbase = ((long long)bh * n_chunks + c) * 4;
    const int needs_fix = chunk_bwd_meta[mbase + 1];
    if (needs_fix == 0) return;

    const int b = bh / H;
    const int t0 = c * C_SCAN;
    const int len = min(C_SCAN, T - t0);
    const int s_off = head_offs[bh];
    const int last_rst = chunk_bwd_meta[mbase + 0];
    int sc = chunk_bwd_meta[mbase + 2];
    bool cur_closed = (chunk_bwd_meta[mbase + 3] != 0);

    const int bwd_stride = 6 * HEAD_DIM + 4;
    const long long sbase = ((long long)bh * n_chunks + c) * bwd_stride;
    float suf_Gk0 = chunk_bwd_in_buf[sbase + 0 * HEAD_DIM + lane];
    float suf_Gk1 = chunk_bwd_in_buf[sbase + 0 * HEAD_DIM + 32 + lane];
    float suf_Gv0 = chunk_bwd_in_buf[sbase + 1 * HEAD_DIM + lane];
    float suf_Gv1 = chunk_bwd_in_buf[sbase + 1 * HEAD_DIM + 32 + lane];
    float cdk0 = chunk_bwd_in_buf[sbase + 2 * HEAD_DIM + lane];
    float cdk1 = chunk_bwd_in_buf[sbase + 2 * HEAD_DIM + 32 + lane];
    float cdv0 = chunk_bwd_in_buf[sbase + 3 * HEAD_DIM + lane];
    float cdv1 = chunk_bwd_in_buf[sbase + 3 * HEAD_DIM + 32 + lane];
    float cU0 = chunk_bwd_in_buf[sbase + 4 * HEAD_DIM + lane];
    float cU1 = chunk_bwd_in_buf[sbase + 4 * HEAD_DIM + 32 + lane];
    float cV0 = chunk_bwd_in_buf[sbase + 5 * HEAD_DIM + lane];
    float cV1 = chunk_bwd_in_buf[sbase + 5 * HEAD_DIM + 32 + lane];
    float suf_Gk2=0,suf_Gk3=0,suf_Gv2=0,suf_Gv3=0,cdk2=0,cdk3=0,cdv2=0,cdv3=0,cU2=0,cU3=0,cV2=0,cV3=0;
#if HEAD_DIM == 128
    suf_Gk2 = chunk_bwd_in_buf[sbase + 0 * HEAD_DIM + 64 + lane];
    suf_Gk3 = chunk_bwd_in_buf[sbase + 0 * HEAD_DIM + 96 + lane];
    suf_Gv2 = chunk_bwd_in_buf[sbase + 1 * HEAD_DIM + 64 + lane];
    suf_Gv3 = chunk_bwd_in_buf[sbase + 1 * HEAD_DIM + 96 + lane];
    cdk2 = chunk_bwd_in_buf[sbase + 2 * HEAD_DIM + 64 + lane];
    cdk3 = chunk_bwd_in_buf[sbase + 2 * HEAD_DIM + 96 + lane];
    cdv2 = chunk_bwd_in_buf[sbase + 3 * HEAD_DIM + 64 + lane];
    cdv3 = chunk_bwd_in_buf[sbase + 3 * HEAD_DIM + 96 + lane];
    cU2 = chunk_bwd_in_buf[sbase + 4 * HEAD_DIM + 64 + lane];
    cU3 = chunk_bwd_in_buf[sbase + 4 * HEAD_DIM + 96 + lane];
    cV2 = chunk_bwd_in_buf[sbase + 5 * HEAD_DIM + 64 + lane];
    cV3 = chunk_bwd_in_buf[sbase + 5 * HEAD_DIM + 96 + lane];
#endif
    float suf_Gc = chunk_bwd_in_buf[sbase + 6 * HEAD_DIM + 0];
    float cur_m = chunk_bwd_in_buf[sbase + 6 * HEAD_DIM + 1];

    const int tt_stop = (last_rst >= 0) ? last_rst : 0;
    for (int tt = len - 1; tt >= tt_stop; --tt) {
        scan_bwd_step_warp(
            t0 + tt, b, T, H, bh, s_off, dtype_code, gv_is_bf16, true,
            k_in, v_in, K_slot, V_slot, M_slot, slot_ends, dK_slot, dV_slot, dM_slot,
            G_k_by_t, G_v_by_t, G_c_by_t, inv_om_by_t,
            b_flags, w_eff_buf, w_sig_buf, p_b_buf,
            dk_out, dv_out, dw_raw_out, du_b_out,
            sc, cur_closed,
            suf_Gk0, suf_Gk1, suf_Gk2, suf_Gk3,
            suf_Gv0, suf_Gv1, suf_Gv2, suf_Gv3,
            suf_Gc,
            cdk0, cdk1, cdk2, cdk3,
            cdv0, cdv1, cdv2, cdv3,
            cU0, cU1, cU2, cU3,
            cV0, cV1, cV2, cV3,
            cur_m
        );
    }
}
"""

_RAW_MQA_CUDA_SOURCE = _COMMON_IO_HEADER + r"""
#define RAW_D 64
#define MAX_G 16
#define MAX_RAW_CAP 96
#define U_TILE_TC 32
#define U_TILE_FP 16
#define HT_SIZE 2048

static __device__ __forceinline__ int swz64(int r, int c) {
    return r * 64 + (c ^ ((r & 7) << 3));
}

static __device__ __forceinline__ void load_kv_tile_fp(
    const void* __restrict__ k_raw,
    const void* __restrict__ v_raw,
    const int* __restrict__ sh_union,
    float* sh_k,
    float* sh_v,
    int b,
    int T,
    int u0,
    int u_cnt,
    int dtype_code,
    int tid
) {
    if (dtype_code == 0 && ((((unsigned long long)k_raw | (unsigned long long)v_raw) & 15ULL) == 0ULL)) {
        const float* kf = reinterpret_cast<const float*>(k_raw);
        const float* vf = reinterpret_cast<const float*>(v_raw);
        for (int idx = tid; idx < u_cnt * 16; idx += 128) {
            const int ul = idx >> 4;
            const int c = (idx & 15) << 2;
            const int tok_i = sh_union[u0 + ul];
            const long long off = ((long long)b * T + tok_i) * 64 + c;
            const float4 pk = *reinterpret_cast<const float4*>(kf + off);
            const float4 pv = *reinterpret_cast<const float4*>(vf + off);
            float* dk = sh_k + ul * 64 + c;
            float* dv = sh_v + ul * 64 + c;
            dk[0] = pk.x; dk[1] = pk.y; dk[2] = pk.z; dk[3] = pk.w;
            dv[0] = pv.x; dv[1] = pv.y; dv[2] = pv.z; dv[3] = pv.w;
        }
    } else {
        for (int idx = tid; idx < u_cnt * 64; idx += 128) {
            const int ul = idx >> 6;
            const int d = idx & 63;
            const int tok_i = sh_union[u0 + ul];
            const long long kv_off = ((long long)b * T + tok_i) * 64 + d;
            sh_k[ul * 64 + d] = load_elem(k_raw, kv_off, dtype_code);
            sh_v[ul * 64 + d] = load_elem(v_raw, kv_off, dtype_code);
        }
    }
}

static __device__ __forceinline__ void load_kv_tile_bf16(
    const unsigned short* __restrict__ kb,
    const unsigned short* __restrict__ vb,
    const int* __restrict__ sh_union,
    unsigned short* sh_k_swz,
    unsigned short* sh_v_dst,
    bool swz_v,
    bool aligned,
    int b,
    int T,
    int u0,
    int u_cnt,
    int tid
) {
    for (int idx = tid; idx < U_TILE_TC * 8; idx += 128) {
        const int ul = idx >> 3;
        const int c = (idx & 7) << 3;
        unsigned short* dk = &sh_k_swz[swz64(ul, c)];
        unsigned short* dv = swz_v ? &sh_v_dst[swz64(ul, c)] : &sh_v_dst[ul * 64 + c];
        if (ul < u_cnt) {
            const int tok_i = sh_union[u0 + ul];
            const long long off = ((long long)b * T + tok_i) * 64 + c;
            if (aligned) {
                *reinterpret_cast<uint4*>(dk) = *reinterpret_cast<const uint4*>(kb + off);
                *reinterpret_cast<uint4*>(dv) = *reinterpret_cast<const uint4*>(vb + off);
            } else {
                #pragma unroll
                for (int j = 0; j < 8; ++j) {
                    dk[j] = kb[off + j];
                    dv[j] = vb[off + j];
                }
            }
        } else {
            *reinterpret_cast<uint4*>(dk) = make_uint4(0u, 0u, 0u, 0u);
            *reinterpret_cast<uint4*>(dv) = make_uint4(0u, 0u, 0u, 0u);
        }
    }
}

// 前向核：并行确定性哈希去重 + 原生 BF16 Tensor Core Q@K^T + FP32 V 累加
extern "C" __global__ __launch_bounds__(128, 2) void raw_mqa_fwd_kernel(
    const void* __restrict__ q_raw,
    const void* __restrict__ k_raw,
    const void* __restrict__ v_raw,
    const int* __restrict__ top_slot_starts,
    const int* __restrict__ top_slot_lens,
    const int* __restrict__ query_pos,
    const int* __restrict__ doc_id,
    const int* __restrict__ frame_id,
    const float* __restrict__ theta_raw,
    void* __restrict__ out,
    float* __restrict__ lse_out,
    float* __restrict__ null_prob_out,
    int* __restrict__ raw_counts_out,
    const unsigned char* __restrict__ active_mask,
    int B,
    int T,
    int T_q,
    int H,
    int K,
    int max_raw_tokens,
    int group_size,
    int dtype_code,
    int has_amask
) {
    __shared__ union {
        uint4 _align16;
        struct {
            int ht_keys[HT_SIZE];
            int ht_vals[HT_SIZE];
            int q_idx[MAX_G][MAX_RAW_CAP];
        } sel;
        struct {
            float k[U_TILE_FP * 64];
            float v[U_TILE_FP * 64];
        } kv_fp;
        struct {
            unsigned short Q[MAX_G * 64];
            unsigned short K[U_TILE_TC * 64];
            unsigned short V[U_TILE_TC * 64];
            float S[MAX_G][U_TILE_TC + 1];
        } kv_tc;
    } sh_mem;

    __shared__ int sh_union[MAX_G * MAX_RAW_CAP];
    __shared__ short sh_q_upos[MAX_G][MAX_RAW_CAP];
    __shared__ int sh_q_cnt[MAX_G];
    __shared__ int sh_q_off[MAX_G];
    __shared__ int sh_union_cnt;
    __shared__ int sh_qp[MAX_G];
    __shared__ unsigned int sh_tile_mask[MAX_G];
    __shared__ unsigned int sh_owner_bm[48];
    __shared__ int sh_word_pref[48];

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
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
    const float theta_h = theta_raw[h];

    if (tid < MAX_G) {
        sh_q_cnt[tid] = 0;
        int qp_v = (tid < g_cnt) ? query_pos[(long long)b * T_q + iq_base + tid] : -1;
        if (qp_v >= 0 && qp_v < T && has_amask) {
            const long long bqh_m = ((long long)b * T_q + iq_base + tid) * H + h;
            if (active_mask[bqh_m] == 0) qp_v = -1;
        }
        sh_qp[tid] = qp_v;
    }
    const bool any_act_g = __syncthreads_or((tid < g_cnt) && (sh_qp[tid] >= 0 && sh_qp[tid] < T));
    if (!any_act_g) {
        #pragma unroll
        for (int gi = 0; gi < 4; ++gi) {
            const int g = warp + gi * 4;
            if (g < g_cnt) {
                const long long bqh = ((long long)b * T_q + iq_base + g) * H + h;
                const long long out_off = bqh * 64;
                store_elem(out, out_off + lane, 0.0f, dtype_code);
                store_elem(out, out_off + 32 + lane, 0.0f, dtype_code);
                if (lane == 0) {
                    lse_out[bqh] = 0.0f;
                    null_prob_out[bqh] = 1.0f;
                    raw_counts_out[bqh] = 0;
                }
            }
        }
        return;
    }
    for (int i = tid; i < HT_SIZE; i += 128) {
        sh_mem.sel.ht_keys[i] = -1;
        sh_mem.sel.ht_vals[i] = 0x7fffffff;
    }
    if (tid < 48) {
        sh_owner_bm[tid] = 0u;
    }
    __syncthreads();

    float q0_reg[4], q1_reg[4], o0_reg[4], o1_reg[4], m_reg[4], l_reg[4];
    #pragma unroll
    for (int gi = 0; gi < 4; ++gi) {
        const int g = warp + gi * 4;
        m_reg[gi] = theta_h;
        l_reg[gi] = 1.0f;
        o0_reg[gi] = 0.0f;
        o1_reg[gi] = 0.0f;
        if (g < g_cnt && sh_qp[g] >= 0 && sh_qp[g] < T) {
            const long long q_off = (((long long)b * T_q + iq_base + g) * H + h) * 64;
            q0_reg[gi] = load_elem(q_raw, q_off + lane, dtype_code);
            q1_reg[gi] = load_elem(q_raw, q_off + 32 + lane, dtype_code);
        } else {
            q0_reg[gi] = 0.0f;
            q1_reg[gi] = 0.0f;
        }
    }

    // 1. O(1) 每查询去重（分段 ht_keys[g*128]）
    if (tid < g_cnt) {
        const int g = tid;
        const int qp = sh_qp[g];
        int cnt = 0;
        if (qp >= 0 && qp < T) {
            const int q_doc = doc_id[(long long)b * T + qp];
            const int q_frm = frame_id[(long long)b * T + qp];
            const long long slot_base = (((long long)b * T_q + iq_base + g) * H + h) * K;
            int* q_ht = &sh_mem.sel.ht_keys[g * 128];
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
                    unsigned int hh = ((unsigned int)idx * 2654435761u) & 127u;
                    bool dup = false;
                    while (true) {
                        const int cur = q_ht[hh];
                        if (cur == idx) { dup = true; break; }
                        if (cur == -1) { q_ht[hh] = idx; break; }
                        hh = (hh + 1u) & 127u;
                    }
                    if (!dup) {
                        sh_mem.sel.q_idx[g][cnt] = idx;
                        cnt += 1;
                    }
                }
            }
        }
        sh_q_cnt[g] = cnt;
    }
    __syncthreads();

    // 2. 重置哈希表，并行确定性构建 sh_union & sh_q_upos（与串行顺序位完全一致）
    for (int i = tid; i < HT_SIZE; i += 128) {
        sh_mem.sel.ht_keys[i] = -1;
    }
    if (tid == 0) {
        int tot = 0;
        for (int g = 0; g < g_cnt; ++g) {
            sh_q_off[g] = tot;
            tot += sh_q_cnt[g];
        }
        sh_union_cnt = tot;
    }
    __syncthreads();

    const int flat_tot = sh_union_cnt;
    if (flat_tot > 0) {
        for (int flat = tid; flat < flat_tot; flat += 128) {
            int g = 0;
            while (g + 1 < g_cnt && sh_q_off[g + 1] <= flat) g += 1;
            const int m = flat - sh_q_off[g];
            const int key = sh_mem.sel.q_idx[g][m];
            unsigned int h_idx = ((unsigned int)key * 2654435761u) & (HT_SIZE - 1);
            while (true) {
                const int old = atomicCAS(&sh_mem.sel.ht_keys[h_idx], -1, key);
                if (old == -1 || old == key) {
                    atomicMin(&sh_mem.sel.ht_vals[h_idx], flat);
                    break;
                }
                h_idx = (h_idx + 1u) & (HT_SIZE - 1);
            }
        }
        __syncthreads();

        // 计算精确所有者位图并做 32-word 前缀和
        for (int flat = tid; flat < flat_tot; flat += 128) {
            int g = 0;
            while (g + 1 < g_cnt && sh_q_off[g + 1] <= flat) g += 1;
            const int m = flat - sh_q_off[g];
            const int key = sh_mem.sel.q_idx[g][m];
            unsigned int h_idx = ((unsigned int)key * 2654435761u) & (HT_SIZE - 1);
            while (sh_mem.sel.ht_keys[h_idx] != key) {
                h_idx = (h_idx + 1u) & (HT_SIZE - 1);
            }
            if (sh_mem.sel.ht_vals[h_idx] == flat) {
                atomicOr(&sh_owner_bm[flat >> 5], 1u << (flat & 31));
            }
        }
        __syncthreads();

        if (warp == 0) {
            const int w_cnt = (flat_tot + 31) >> 5;
            const unsigned int bm0 = (lane < w_cnt) ? sh_owner_bm[lane] : 0u;
            int pc0 = __popc(bm0);
            int pref0 = pc0;
            #pragma unroll
            for (int off = 1; off <= 16; off <<= 1) {
                const int op = __shfl_up_sync(0xffffffffu, pref0, off);
                if (lane >= off) pref0 += op;
            }
            sh_word_pref[lane] = pref0 - pc0;
            const int base32 = __shfl_sync(0xffffffffu, pref0, 31);
            const unsigned int bm1 = ((32 + lane) < w_cnt && lane < 16) ? sh_owner_bm[32 + lane] : 0u;
            int pc1 = __popc(bm1);
            int pref1 = pc1;
            #pragma unroll
            for (int off = 1; off <= 8; off <<= 1) {
                const int op = __shfl_up_sync(0xffffffffu, pref1, off);
                if (lane >= off) pref1 += op;
            }
            if (lane < 16) sh_word_pref[32 + lane] = base32 + pref1 - pc1;
            if (lane == 15) sh_union_cnt = base32 + pref1;
        }
        __syncthreads();

        for (int flat = tid; flat < flat_tot; flat += 128) {
            const int w_id = flat >> 5;
            const int b_id = flat & 31;
            const unsigned int bm = sh_owner_bm[w_id];
            if ((bm & (1u << b_id)) != 0u) {
                const unsigned int lt = (b_id == 0) ? 0u : ((1u << b_id) - 1u);
                const int u = sh_word_pref[w_id] + __popc(bm & lt);
                int g = 0;
                while (g + 1 < g_cnt && sh_q_off[g + 1] <= flat) g += 1;
                const int m = flat - sh_q_off[g];
                const int key = sh_mem.sel.q_idx[g][m];
                unsigned int h_idx = ((unsigned int)key * 2654435761u) & (HT_SIZE - 1);
                while (sh_mem.sel.ht_keys[h_idx] != key) {
                    h_idx = (h_idx + 1u) & (HT_SIZE - 1);
                }
                sh_mem.sel.ht_vals[h_idx] = u;
                sh_union[u] = key;
            }
        }
        __syncthreads();

        for (int flat = tid; flat < flat_tot; flat += 128) {
            int g = 0;
            while (g + 1 < g_cnt && sh_q_off[g + 1] <= flat) g += 1;
            const int m = flat - sh_q_off[g];
            const int key = sh_mem.sel.q_idx[g][m];
            unsigned int h_idx = ((unsigned int)key * 2654435761u) & (HT_SIZE - 1);
            while (sh_mem.sel.ht_keys[h_idx] != key) {
                h_idx = (h_idx + 1u) & (HT_SIZE - 1);
            }
            sh_q_upos[g][m] = (short)sh_mem.sel.ht_vals[h_idx];
        }
        __syncthreads();
    }

    const int u_total = sh_union_cnt;
    const int g_id = tid >> 3;
    const int sub = tid & 7;

    if (dtype_code == 1) {
        const unsigned short* qb = reinterpret_cast<const unsigned short*>(q_raw);
        const unsigned short* kb = reinterpret_cast<const unsigned short*>(k_raw);
        const unsigned short* vb = reinterpret_cast<const unsigned short*>(v_raw);
        const bool q_aligned = ((((unsigned long long)q_raw) & 15ULL) == 0ULL);
        const bool kv_aligned = ((((unsigned long long)k_raw | (unsigned long long)v_raw) & 15ULL) == 0ULL);

        for (int idx = tid; idx < MAX_G * 8; idx += 128) {
            const int g = idx >> 3;
            const int c = (idx & 7) << 3;
            unsigned short* dst = &sh_mem.kv_tc.Q[swz64(g, c)];
            if (g < g_cnt && sh_qp[g] >= 0 && sh_qp[g] < T) {
                const long long q_off = (((long long)b * T_q + iq_base + g) * H + h) * 64 + c;
                if (q_aligned) {
                    *reinterpret_cast<uint4*>(dst) = *reinterpret_cast<const uint4*>(qb + q_off);
                } else {
                    #pragma unroll
                    for (int j = 0; j < 8; ++j) dst[j] = qb[q_off + j];
                }
            } else {
                *reinterpret_cast<uint4*>(dst) = make_uint4(0u, 0u, 0u, 0u);
            }
        }
        __syncthreads();

        const int gid = lane >> 2;
        const int t4 = lane & 3;
        const int r_a = lane & 15;
        const int c_a = (lane >> 4) * 8;
        const int r_b = (lane & 7) + ((lane >> 4) * 8);
        const int c_b = ((lane >> 3) & 1) * 8;

        for (int u0 = 0; u0 < u_total; u0 += U_TILE_TC) {
            const int u_cnt = min(U_TILE_TC, u_total - u0);
            load_kv_tile_bf16(kb, vb, sh_union, sh_mem.kv_tc.K, sh_mem.kv_tc.V, false, kv_aligned, b, T, u0, u_cnt, tid);

            unsigned int my_m = 0u;
            if (g_id < g_cnt) {
                const int cnt = sh_q_cnt[g_id];
                for (int m = sub; m < cnt; m += 8) {
                    const int up = (int)sh_q_upos[g_id][m];
                    if (up >= u0 && up < u0 + u_cnt) {
                        my_m |= (1u << (up - u0));
                    }
                }
            }
            my_m |= __shfl_xor_sync(0xffffffffu, my_m, 1);
            my_m |= __shfl_xor_sync(0xffffffffu, my_m, 2);
            my_m |= __shfl_xor_sync(0xffffffffu, my_m, 4);
            if (sub == 0 && g_id < MAX_G) {
                sh_tile_mask[g_id] = my_m;
            }
            __syncthreads();

            if (warp < 2) {
                const int col_base = warp * 16;
                float s0=0,s1=0,s2=0,s3=0, s4=0,s5=0,s6=0,s7=0;
                #pragma unroll
                for (int k = 0; k < 64; k += 16) {
                    unsigned int qa0, qa1, qa2, qa3, kb0, kb1, kb2, kb3;
                    ldmatrix_x4(qa0, qa1, qa2, qa3, smem_u32(&sh_mem.kv_tc.Q[swz64(r_a, k + c_a)]));
                    ldmatrix_x4(kb0, kb1, kb2, kb3, smem_u32(&sh_mem.kv_tc.K[swz64(col_base + r_b, k + c_b)]));
                    mma_m16n8k16_bf16(s0,s1,s2,s3, qa0,qa1,qa2,qa3, kb0,kb1, s0,s1,s2,s3);
                    mma_m16n8k16_bf16(s4,s5,s6,s7, qa0,qa1,qa2,qa3, kb2,kb3, s4,s5,s6,s7);
                }
                const int rowA = gid, rowB = gid + 8;
                const int col0 = col_base + 2 * t4;
                const int col2 = col_base + 8 + 2 * t4;
                sh_mem.kv_tc.S[rowA][col0] = s0; sh_mem.kv_tc.S[rowA][col0 + 1] = s1;
                sh_mem.kv_tc.S[rowB][col0] = s2; sh_mem.kv_tc.S[rowB][col0 + 1] = s3;
                sh_mem.kv_tc.S[rowA][col2] = s4; sh_mem.kv_tc.S[rowA][col2 + 1] = s5;
                sh_mem.kv_tc.S[rowB][col2] = s6; sh_mem.kv_tc.S[rowB][col2 + 1] = s7;
            }
            __syncthreads();

            #pragma unroll
            for (int gi = 0; gi < 4; ++gi) {
                const int g = warp + gi * 4;
                unsigned int msk = (g < g_cnt) ? sh_tile_mask[g] : 0u;
                while (msk != 0u) {
                    const int ul = __ffs((int)msk) - 1;
                    msk &= (msk - 1u);
                    const float dot = sh_mem.kv_tc.S[g][ul];
                    const float lgt = scale * dot;
                    const unsigned short* v_ptr = sh_mem.kv_tc.V + ul * 64;
                    const float v0 = bf16_bits_to_f32(v_ptr[lane]);
                    const float v1 = bf16_bits_to_f32(v_ptr[32 + lane]);
                    if (lgt > m_reg[gi]) {
                        const float sc = expf(m_reg[gi] - lgt);
                        o0_reg[gi] = o0_reg[gi] * sc + v0;
                        o1_reg[gi] = o1_reg[gi] * sc + v1;
                        l_reg[gi] = l_reg[gi] * sc + 1.0f;
                        m_reg[gi] = lgt;
                    } else {
                        const float wt = expf(lgt - m_reg[gi]);
                        o0_reg[gi] += wt * v0;
                        o1_reg[gi] += wt * v1;
                        l_reg[gi] += wt;
                    }
                }
            }
            __syncthreads();
        }
    } else {
        for (int u0 = 0; u0 < u_total; u0 += U_TILE_FP) {
            const int u_cnt = min(U_TILE_FP, u_total - u0);
            load_kv_tile_fp(k_raw, v_raw, sh_union, sh_mem.kv_fp.k, sh_mem.kv_fp.v, b, T, u0, u_cnt, dtype_code, tid);

            unsigned int my_m = 0u;
            if (g_id < g_cnt) {
                const int cnt = sh_q_cnt[g_id];
                for (int m = sub; m < cnt; m += 8) {
                    const int up = (int)sh_q_upos[g_id][m];
                    if (up >= u0 && up < u0 + u_cnt) {
                        my_m |= (1u << (up - u0));
                    }
                }
            }
            my_m |= __shfl_xor_sync(0xffffffffu, my_m, 1);
            my_m |= __shfl_xor_sync(0xffffffffu, my_m, 2);
            my_m |= __shfl_xor_sync(0xffffffffu, my_m, 4);
            if (sub == 0 && g_id < MAX_G) {
                sh_tile_mask[g_id] = my_m;
            }
            __syncthreads();

            #pragma unroll
            for (int gi = 0; gi < 4; ++gi) {
                const int g = warp + gi * 4;
                unsigned int msk = (g < g_cnt) ? sh_tile_mask[g] : 0u;
                while (msk != 0u) {
                    const int ul = __ffs((int)msk) - 1;
                    msk &= (msk - 1u);
                    const float* k_ptr = sh_mem.kv_fp.k + ul * 64;
                    const float* v_ptr = sh_mem.kv_fp.v + ul * 64;
                    const float dot = warp_sum_32(q0_reg[gi] * k_ptr[lane] + q1_reg[gi] * k_ptr[32 + lane]);
                    const float lgt = scale * dot;
                    if (lgt > m_reg[gi]) {
                        const float sc = expf(m_reg[gi] - lgt);
                        o0_reg[gi] = o0_reg[gi] * sc + v_ptr[lane];
                        o1_reg[gi] = o1_reg[gi] * sc + v_ptr[32 + lane];
                        l_reg[gi] = l_reg[gi] * sc + 1.0f;
                        m_reg[gi] = lgt;
                    } else {
                        const float wt = expf(lgt - m_reg[gi]);
                        o0_reg[gi] += wt * v_ptr[lane];
                        o1_reg[gi] += wt * v_ptr[32 + lane];
                        l_reg[gi] += wt;
                    }
                }
            }
            __syncthreads();
        }
    }

    #pragma unroll
    for (int gi = 0; gi < 4; ++gi) {
        const int g = warp + gi * 4;
        if (g < g_cnt) {
            const long long bqh = ((long long)b * T_q + iq_base + g) * H + h;
            const float inv_l = 1.0f / l_reg[gi];
            const float lse = m_reg[gi] + logf(l_reg[gi]);
            const bool valid = (sh_qp[g] >= 0 && sh_qp[g] < T);
            const long long out_off = bqh * 64;
            store_elem(out, out_off + lane, valid ? (o0_reg[gi] * inv_l) : 0.0f, dtype_code);
            store_elem(out, out_off + 32 + lane, valid ? (o1_reg[gi] * inv_l) : 0.0f, dtype_code);
            if (lane == 0) {
                lse_out[bqh] = valid ? lse : 0.0f;
                null_prob_out[bqh] = valid ? expf(theta_h - lse) : 1.0f;
                raw_counts_out[bqh] = sh_q_cnt[g];
            }
        }
    }
}

// 反向核：并行确定性哈希去重 + 双路 BF16 Tensor Core (Q@K^T & dO@V^T) + 无原子 dK/dV 寄存器归约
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
    float* __restrict__ dk_raw_acc,
    float* __restrict__ dv_raw_acc,
    float* __restrict__ d_top_alpha_out,
    float* __restrict__ d_theta_raw_out,
    const unsigned char* __restrict__ active_mask,
    int B,
    int T,
    int T_q,
    int H,
    int K,
    float lambda_route,
    int max_raw_tokens,
    int group_size,
    int dtype_code,
    int has_amask
) {
    __shared__ union {
        uint4 _align16;
        struct {
            int ht_keys[HT_SIZE];
            int ht_vals[HT_SIZE];
            int q_idx[MAX_G][MAX_RAW_CAP];
        } sel;
        struct {
            float k[U_TILE_FP * 64];
            float v[U_TILE_FP * 64];
            float dk[U_TILE_FP][64];
            float dv[U_TILE_FP][64];
        } kv_fp;
        struct {
            unsigned short Q[MAX_G * 64];
            unsigned short dO[MAX_G * 64];
            unsigned short K[U_TILE_TC * 64];
            unsigned short V[U_TILE_TC * 64];
            float S[MAX_G][U_TILE_TC + 1];
            float dA[MAX_G][U_TILE_TC + 1];
        } kv_tc;
    } sh_mem;

    __shared__ int sh_union[MAX_G * MAX_RAW_CAP];
    __shared__ short sh_q_upos[MAX_G][MAX_RAW_CAP];
    __shared__ unsigned char sh_q_slot[MAX_G][MAX_RAW_CAP];
    __shared__ unsigned char sh_tile_slot[MAX_G][U_TILE_TC];
    __shared__ unsigned int sh_tile_mask[MAX_G];
    __shared__ unsigned int sh_col_mask[U_TILE_TC];
    __shared__ unsigned int sh_owner_bm[48];
    __shared__ int sh_word_pref[48];
    __shared__ int sh_q_cnt[MAX_G];
    __shared__ int sh_q_off[MAX_G];
    __shared__ int sh_union_cnt;
    __shared__ int sh_qp[MAX_G];
    __shared__ float sh_lse[MAX_G];
    __shared__ float sh_Dq[MAX_G];
    __shared__ float sh_d_alpha_slot[MAX_G][16];
    __shared__ float sh_d_theta_grp;

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int n_grp = (T_q + group_size - 1) / group_size;
    const int bh_grp = blockIdx.x;
    const int bh_tot = B * H;
    const int bh = bh_grp % bh_tot;
    const int grp = bh_grp / bh_tot;
    const int b = bh / H;
    const int h = bh - b * H;
    const int iq_base = grp * group_size;
    const int g_cnt = min(group_size, T_q - iq_base);

    const float scale = rsqrtf((float)RAW_D);
    const int cap_tok = min(max_raw_tokens, MAX_RAW_CAP);
    const float theta_h = theta_raw[h];

    if (tid < MAX_G) {
        sh_q_cnt[tid] = 0;
        int qp_v = (tid < g_cnt) ? query_pos[(long long)b * T_q + iq_base + tid] : -1;
        if (qp_v >= 0 && qp_v < T && has_amask) {
            const long long bqh_m = ((long long)b * T_q + iq_base + tid) * H + h;
            if (active_mask[bqh_m] == 0) qp_v = -1;
        }
        sh_qp[tid] = qp_v;
    }
    const bool any_act_g = __syncthreads_or((tid < g_cnt) && (sh_qp[tid] >= 0 && sh_qp[tid] < T));
    if (!any_act_g) {
        #pragma unroll
        for (int gi = 0; gi < 4; ++gi) {
            const int g = warp + gi * 4;
            if (g < g_cnt) {
                const long long bqh = ((long long)b * T_q + iq_base + g) * H + h;
                const long long out_off = bqh * 64;
                store_elem(dq_raw_out, out_off + lane, 0.0f, dtype_code);
                store_elem(dq_raw_out, out_off + 32 + lane, 0.0f, dtype_code);
                if (lane < K) d_top_alpha_out[bqh * K + lane] = 0.0f;
            }
        }
        return;
    }
    for (int i = tid; i < HT_SIZE; i += 128) {
        sh_mem.sel.ht_keys[i] = -1;
        sh_mem.sel.ht_vals[i] = 0x7fffffff;
    }
    if (tid == 0) sh_d_theta_grp = 0.0f;
    if (tid < MAX_G) {
        sh_lse[tid] = 0.0f;
        sh_Dq[tid] = 0.0f;
        for (int r = 0; r < 16; ++r) sh_d_alpha_slot[tid][r] = 0.0f;
    }
    if (tid < 48) {
        sh_owner_bm[tid] = 0u;
    }
    __syncthreads();

    float q0_reg[4], q1_reg[4], do0_reg[4], do1_reg[4], dq0_reg[4], dq1_reg[4], Dq_reg[4], lse_reg[4];
    float local_dtheta = 0.0f;
    #pragma unroll
    for (int gi = 0; gi < 4; ++gi) {
        const int g = warp + gi * 4;
        dq0_reg[gi] = 0.0f;
        dq1_reg[gi] = 0.0f;
        if (g < g_cnt && sh_qp[g] >= 0 && sh_qp[g] < T) {
            const long long bqh = ((long long)b * T_q + iq_base + g) * H + h;
            const long long q_off = bqh * 64;
            q0_reg[gi] = load_elem(q_raw, q_off + lane, dtype_code);
            q1_reg[gi] = load_elem(q_raw, q_off + 32 + lane, dtype_code);
            do0_reg[gi] = load_elem(d_out_in, q_off + lane, dtype_code);
            do1_reg[gi] = load_elem(d_out_in, q_off + 32 + lane, dtype_code);
            const float o0 = load_elem(out_in, q_off + lane, dtype_code);
            const float o1 = load_elem(out_in, q_off + 32 + lane, dtype_code);
            Dq_reg[gi] = warp_sum_32(do0_reg[gi] * o0 + do1_reg[gi] * o1);
            lse_reg[gi] = lse_in[bqh];
            if (lane == 0) {
                sh_lse[g] = lse_reg[gi];
                sh_Dq[g] = Dq_reg[gi];
                local_dtheta -= expf(theta_h - lse_reg[gi]) * Dq_reg[gi];
            }
        } else {
            q0_reg[gi] = 0.0f; q1_reg[gi] = 0.0f;
            do0_reg[gi] = 0.0f; do1_reg[gi] = 0.0f;
            Dq_reg[gi] = 0.0f; lse_reg[gi] = 0.0f;
        }
    }
    if (lane == 0 && local_dtheta != 0.0f) {
        atomicAdd(&sh_d_theta_grp, local_dtheta);
    }

    // 1. O(1) 每查询去重
    if (tid < g_cnt) {
        const int g = tid;
        const int qp = sh_qp[g];
        int cnt = 0;
        if (qp >= 0 && qp < T) {
            const int q_doc = doc_id[(long long)b * T + qp];
            const int q_frm = frame_id[(long long)b * T + qp];
            const long long slot_base = (((long long)b * T_q + iq_base + g) * H + h) * K;
            int* q_ht = &sh_mem.sel.ht_keys[g * 128];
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
                    unsigned int hh = ((unsigned int)idx * 2654435761u) & 127u;
                    bool dup = false;
                    while (true) {
                        const int cur = q_ht[hh];
                        if (cur == idx) { dup = true; break; }
                        if (cur == -1) { q_ht[hh] = idx; break; }
                        hh = (hh + 1u) & 127u;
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

    // 2. 重置哈希表，并行确定性构建 sh_union & sh_q_upos
    for (int i = tid; i < HT_SIZE; i += 128) {
        sh_mem.sel.ht_keys[i] = -1;
    }
    if (tid == 0) {
        int tot = 0;
        for (int g = 0; g < g_cnt; ++g) {
            sh_q_off[g] = tot;
            tot += sh_q_cnt[g];
        }
        sh_union_cnt = tot;
    }
    __syncthreads();

    const int flat_tot = sh_union_cnt;
    if (flat_tot > 0) {
        for (int flat = tid; flat < flat_tot; flat += 128) {
            int g = 0;
            while (g + 1 < g_cnt && sh_q_off[g + 1] <= flat) g += 1;
            const int m = flat - sh_q_off[g];
            const int key = sh_mem.sel.q_idx[g][m];
            unsigned int h_idx = ((unsigned int)key * 2654435761u) & (HT_SIZE - 1);
            while (true) {
                const int old = atomicCAS(&sh_mem.sel.ht_keys[h_idx], -1, key);
                if (old == -1 || old == key) {
                    atomicMin(&sh_mem.sel.ht_vals[h_idx], flat);
                    break;
                }
                h_idx = (h_idx + 1u) & (HT_SIZE - 1);
            }
        }
        __syncthreads();

        for (int flat = tid; flat < flat_tot; flat += 128) {
            int g = 0;
            while (g + 1 < g_cnt && sh_q_off[g + 1] <= flat) g += 1;
            const int m = flat - sh_q_off[g];
            const int key = sh_mem.sel.q_idx[g][m];
            unsigned int h_idx = ((unsigned int)key * 2654435761u) & (HT_SIZE - 1);
            while (sh_mem.sel.ht_keys[h_idx] != key) {
                h_idx = (h_idx + 1u) & (HT_SIZE - 1);
            }
            if (sh_mem.sel.ht_vals[h_idx] == flat) {
                atomicOr(&sh_owner_bm[flat >> 5], 1u << (flat & 31));
            }
        }
        __syncthreads();

        if (warp == 0) {
            const int w_cnt = (flat_tot + 31) >> 5;
            const unsigned int bm0 = (lane < w_cnt) ? sh_owner_bm[lane] : 0u;
            int pc0 = __popc(bm0);
            int pref0 = pc0;
            #pragma unroll
            for (int off = 1; off <= 16; off <<= 1) {
                const int op = __shfl_up_sync(0xffffffffu, pref0, off);
                if (lane >= off) pref0 += op;
            }
            sh_word_pref[lane] = pref0 - pc0;
            const int base32 = __shfl_sync(0xffffffffu, pref0, 31);
            const unsigned int bm1 = ((32 + lane) < w_cnt && lane < 16) ? sh_owner_bm[32 + lane] : 0u;
            int pc1 = __popc(bm1);
            int pref1 = pc1;
            #pragma unroll
            for (int off = 1; off <= 8; off <<= 1) {
                const int op = __shfl_up_sync(0xffffffffu, pref1, off);
                if (lane >= off) pref1 += op;
            }
            if (lane < 16) sh_word_pref[32 + lane] = base32 + pref1 - pc1;
            if (lane == 15) sh_union_cnt = base32 + pref1;
        }
        __syncthreads();

        for (int flat = tid; flat < flat_tot; flat += 128) {
            const int w_id = flat >> 5;
            const int b_id = flat & 31;
            const unsigned int bm = sh_owner_bm[w_id];
            if ((bm & (1u << b_id)) != 0u) {
                const unsigned int lt = (b_id == 0) ? 0u : ((1u << b_id) - 1u);
                const int u = sh_word_pref[w_id] + __popc(bm & lt);
                int g = 0;
                while (g + 1 < g_cnt && sh_q_off[g + 1] <= flat) g += 1;
                const int m = flat - sh_q_off[g];
                const int key = sh_mem.sel.q_idx[g][m];
                unsigned int h_idx = ((unsigned int)key * 2654435761u) & (HT_SIZE - 1);
                while (sh_mem.sel.ht_keys[h_idx] != key) {
                    h_idx = (h_idx + 1u) & (HT_SIZE - 1);
                }
                sh_mem.sel.ht_vals[h_idx] = u;
                sh_union[u] = key;
            }
        }
        __syncthreads();

        for (int flat = tid; flat < flat_tot; flat += 128) {
            int g = 0;
            while (g + 1 < g_cnt && sh_q_off[g + 1] <= flat) g += 1;
            const int m = flat - sh_q_off[g];
            const int key = sh_mem.sel.q_idx[g][m];
            unsigned int h_idx = ((unsigned int)key * 2654435761u) & (HT_SIZE - 1);
            while (sh_mem.sel.ht_keys[h_idx] != key) {
                h_idx = (h_idx + 1u) & (HT_SIZE - 1);
            }
            sh_q_upos[g][m] = (short)sh_mem.sel.ht_vals[h_idx];
        }
        __syncthreads();
    }

    const int u_total = sh_union_cnt;
    const int g_id = tid >> 3;
    const int sub = tid & 7;

    if (dtype_code == 1) {
        const unsigned short* qb = reinterpret_cast<const unsigned short*>(q_raw);
        const unsigned short* dob = reinterpret_cast<const unsigned short*>(d_out_in);
        const unsigned short* kb = reinterpret_cast<const unsigned short*>(k_raw);
        const unsigned short* vb = reinterpret_cast<const unsigned short*>(v_raw);
        const bool q_aligned = ((((unsigned long long)q_raw | (unsigned long long)d_out_in) & 15ULL) == 0ULL);
        const bool kv_aligned = ((((unsigned long long)k_raw | (unsigned long long)v_raw) & 15ULL) == 0ULL);

        for (int idx = tid; idx < MAX_G * 8; idx += 128) {
            const int g = idx >> 3;
            const int c = (idx & 7) << 3;
            unsigned short* dstQ = &sh_mem.kv_tc.Q[swz64(g, c)];
            unsigned short* dstDO = &sh_mem.kv_tc.dO[swz64(g, c)];
            if (g < g_cnt && sh_qp[g] >= 0 && sh_qp[g] < T) {
                const long long q_off = (((long long)b * T_q + iq_base + g) * H + h) * 64 + c;
                if (q_aligned) {
                    *reinterpret_cast<uint4*>(dstQ) = *reinterpret_cast<const uint4*>(qb + q_off);
                    *reinterpret_cast<uint4*>(dstDO) = *reinterpret_cast<const uint4*>(dob + q_off);
                } else {
                    #pragma unroll
                    for (int j = 0; j < 8; ++j) {
                        dstQ[j] = qb[q_off + j];
                        dstDO[j] = dob[q_off + j];
                    }
                }
            } else {
                *reinterpret_cast<uint4*>(dstQ) = make_uint4(0u, 0u, 0u, 0u);
                *reinterpret_cast<uint4*>(dstDO) = make_uint4(0u, 0u, 0u, 0u);
            }
        }
        __syncthreads();

        const int gid = lane >> 2;
        const int t4 = lane & 3;
        const int r_a = lane & 15;
        const int c_a = (lane >> 4) * 8;
        const int r_b = (lane & 7) + ((lane >> 4) * 8);
        const int c_b = ((lane >> 3) & 1) * 8;

        for (int u0 = 0; u0 < u_total; u0 += U_TILE_TC) {
            const int u_cnt = min(U_TILE_TC, u_total - u0);
            load_kv_tile_bf16(kb, vb, sh_union, sh_mem.kv_tc.K, sh_mem.kv_tc.V, true, kv_aligned, b, T, u0, u_cnt, tid);

            if (tid < U_TILE_TC) sh_col_mask[tid] = 0u;
            unsigned int my_m = 0u;
            if (g_id < g_cnt) {
                const int cnt = sh_q_cnt[g_id];
                for (int m = sub; m < cnt; m += 8) {
                    const int up = (int)sh_q_upos[g_id][m];
                    if (up >= u0 && up < u0 + u_cnt) {
                        const int ul = up - u0;
                        my_m |= (1u << ul);
                        sh_tile_slot[g_id][ul] = sh_q_slot[g_id][m];
                    }
                }
            }
            my_m |= __shfl_xor_sync(0xffffffffu, my_m, 1);
            my_m |= __shfl_xor_sync(0xffffffffu, my_m, 2);
            my_m |= __shfl_xor_sync(0xffffffffu, my_m, 4);
            if (sub == 0 && g_id < MAX_G) {
                sh_tile_mask[g_id] = my_m;
            }
            __syncthreads();

            // 双路 MMA：Warps 0,1 计算 S = Q@K^T；Warps 2,3 计算 dA = dO@V^T
            {
                const int col_base = (warp & 1) * 16;
                float s0=0,s1=0,s2=0,s3=0, s4=0,s5=0,s6=0,s7=0;
                const unsigned short* matA = (warp < 2) ? sh_mem.kv_tc.Q : sh_mem.kv_tc.dO;
                const unsigned short* matB = (warp < 2) ? sh_mem.kv_tc.K : sh_mem.kv_tc.V;
                #pragma unroll
                for (int k = 0; k < 64; k += 16) {
                    unsigned int qa0, qa1, qa2, qa3, kb0, kb1, kb2, kb3;
                    ldmatrix_x4(qa0, qa1, qa2, qa3, smem_u32(&matA[swz64(r_a, k + c_a)]));
                    ldmatrix_x4(kb0, kb1, kb2, kb3, smem_u32(&matB[swz64(col_base + r_b, k + c_b)]));
                    mma_m16n8k16_bf16(s0,s1,s2,s3, qa0,qa1,qa2,qa3, kb0,kb1, s0,s1,s2,s3);
                    mma_m16n8k16_bf16(s4,s5,s6,s7, qa0,qa1,qa2,qa3, kb2,kb3, s4,s5,s6,s7);
                }
                const int rowA = gid, rowB = gid + 8;
                const int col0 = col_base + 2 * t4;
                const int col2 = col_base + 8 + 2 * t4;
                if (warp < 2) {
                    sh_mem.kv_tc.S[rowA][col0] = s0; sh_mem.kv_tc.S[rowA][col0 + 1] = s1;
                    sh_mem.kv_tc.S[rowB][col0] = s2; sh_mem.kv_tc.S[rowB][col0 + 1] = s3;
                    sh_mem.kv_tc.S[rowA][col2] = s4; sh_mem.kv_tc.S[rowA][col2 + 1] = s5;
                    sh_mem.kv_tc.S[rowB][col2] = s6; sh_mem.kv_tc.S[rowB][col2 + 1] = s7;
                } else {
                    sh_mem.kv_tc.dA[rowA][col0] = s0; sh_mem.kv_tc.dA[rowA][col0 + 1] = s1;
                    sh_mem.kv_tc.dA[rowB][col0] = s2; sh_mem.kv_tc.dA[rowB][col0 + 1] = s3;
                    sh_mem.kv_tc.dA[rowA][col2] = s4; sh_mem.kv_tc.dA[rowA][col2 + 1] = s5;
                    sh_mem.kv_tc.dA[rowB][col2] = s6; sh_mem.kv_tc.dA[rowB][col2 + 1] = s7;
                }
            }
            __syncthreads();

            // Step 2: 并行 Softmax / dS + 无原子归约 sh_d_alpha_slot + 列活跃位图
            {
                const int ul = lane;
                unsigned int cm_warp = 0u;
                #pragma unroll
                for (int iter = 0; iter < 4; ++iter) {
                    const int g = warp + iter * 4;
                    if (g < g_cnt) {
                        const bool active = (ul < u_cnt) && (((sh_tile_mask[g] >> ul) & 1u) != 0u);
                        float P = 0.0f;
                        float d_lgt = 0.0f;
                        int sl = -1;
                        if (active) {
                            const float dot = sh_mem.kv_tc.S[g][ul];
                            const float dv_dot = sh_mem.kv_tc.dA[g][ul];
                            P = expf(scale * dot - sh_lse[g]);
                            d_lgt = P * (dv_dot - sh_Dq[g]);
                            sh_mem.kv_tc.S[g][ul] = P;
                            sh_mem.kv_tc.dA[g][ul] = scale * d_lgt;
                            sl = (int)sh_tile_slot[g][ul];
                            cm_warp |= (1u << g);
                        }
                        for (int r = 0; r < K; ++r) {
                            const float pt = (sl == r) ? (lambda_route * d_lgt) : 0.0f;
                            const float tot = warp_sum_32(pt);
                            if (lane == 0 && tot != 0.0f) {
                                sh_d_alpha_slot[g][r] += tot;
                            }
                        }
                    }
                }
                if (cm_warp != 0u && ul < u_cnt) {
                    atomicOr(&sh_col_mask[ul], cm_warp);
                }
            }
            __syncthreads();

            // Step 3a: dQ 累加 (4 查询/warp)
            #pragma unroll
            for (int gi = 0; gi < 4; ++gi) {
                const int g = warp + gi * 4;
                unsigned int msk = (g < g_cnt) ? sh_tile_mask[g] : 0u;
                while (msk != 0u) {
                    const int ul = __ffs((int)msk) - 1;
                    msk &= (msk - 1u);
                    const float ds = sh_mem.kv_tc.dA[g][ul];
                    dq0_reg[gi] += ds * bf16_bits_to_f32(sh_mem.kv_tc.K[swz64(ul, lane)]);
                    dq1_reg[gi] += ds * bf16_bits_to_f32(sh_mem.kv_tc.K[swz64(ul, 32 + lane)]);
                }
            }

            // Step 3b: dK & dV 寄存器直接归约（零 SMEM 原子操作！）
            for (int ul = warp; ul < u_cnt; ul += 4) {
                unsigned int msk_c = sh_col_mask[ul];
                if (msk_c != 0u) {
                    float dk0 = 0.0f, dk1 = 0.0f, dv0 = 0.0f, dv1 = 0.0f;
                    while (msk_c != 0u) {
                        const int g = __ffs((int)msk_c) - 1;
                        msk_c &= (msk_c - 1u);
                        const float ds = sh_mem.kv_tc.dA[g][ul];
                        const float p = sh_mem.kv_tc.S[g][ul];
                        dk0 += ds * bf16_bits_to_f32(sh_mem.kv_tc.Q[swz64(g, lane)]);
                        dk1 += ds * bf16_bits_to_f32(sh_mem.kv_tc.Q[swz64(g, 32 + lane)]);
                        dv0 += p * bf16_bits_to_f32(sh_mem.kv_tc.dO[swz64(g, lane)]);
                        dv1 += p * bf16_bits_to_f32(sh_mem.kv_tc.dO[swz64(g, 32 + lane)]);
                    }
                    const int tok_i = sh_union[u0 + ul];
                    const long long kv_off = ((long long)b * T + tok_i) * 64;
                    atomicAdd(&dk_raw_acc[kv_off + lane], dk0);
                    atomicAdd(&dk_raw_acc[kv_off + 32 + lane], dk1);
                    atomicAdd(&dv_raw_acc[kv_off + lane], dv0);
                    atomicAdd(&dv_raw_acc[kv_off + 32 + lane], dv1);
                }
            }
            __syncthreads();
        }
    } else {
        for (int u0 = 0; u0 < u_total; u0 += U_TILE_FP) {
            const int u_cnt = min(U_TILE_FP, u_total - u0);
            load_kv_tile_fp(k_raw, v_raw, sh_union, sh_mem.kv_fp.k, sh_mem.kv_fp.v, b, T, u0, u_cnt, dtype_code, tid);
            for (int idx = tid; idx < u_cnt * 64; idx += 128) {
                const int ul = idx >> 6;
                const int d = idx & 63;
                sh_mem.kv_fp.dk[ul][d] = 0.0f;
                sh_mem.kv_fp.dv[ul][d] = 0.0f;
            }

            unsigned int my_m = 0u;
            if (g_id < g_cnt) {
                const int cnt = sh_q_cnt[g_id];
                for (int m = sub; m < cnt; m += 8) {
                    const int up = (int)sh_q_upos[g_id][m];
                    if (up >= u0 && up < u0 + u_cnt) {
                        const int ul = up - u0;
                        my_m |= (1u << ul);
                        sh_tile_slot[g_id][ul] = sh_q_slot[g_id][m];
                    }
                }
            }
            my_m |= __shfl_xor_sync(0xffffffffu, my_m, 1);
            my_m |= __shfl_xor_sync(0xffffffffu, my_m, 2);
            my_m |= __shfl_xor_sync(0xffffffffu, my_m, 4);
            if (sub == 0 && g_id < MAX_G) {
                sh_tile_mask[g_id] = my_m;
            }
            __syncthreads();

            #pragma unroll
            for (int gi = 0; gi < 4; ++gi) {
                const int g = warp + gi * 4;
                unsigned int msk = (g < g_cnt) ? sh_tile_mask[g] : 0u;
                while (msk != 0u) {
                    const int ul = __ffs((int)msk) - 1;
                    msk &= (msk - 1u);
                    const float* k_ptr = sh_mem.kv_fp.k + ul * 64;
                    const float* v_ptr = sh_mem.kv_fp.v + ul * 64;
                    const float k0 = k_ptr[lane], k1 = k_ptr[32 + lane];
                    const float v0 = v_ptr[lane], v1 = v_ptr[32 + lane];
                    const float dot = warp_sum_32(q0_reg[gi] * k0 + q1_reg[gi] * k1);
                    const float dv_dot = warp_sum_32(do0_reg[gi] * v0 + do1_reg[gi] * v1);
                    const float P = expf(scale * dot - lse_reg[gi]);
                    const float d_lgt = P * (dv_dot - Dq_reg[gi]);

                    dq0_reg[gi] += scale * d_lgt * k0;
                    dq1_reg[gi] += scale * d_lgt * k1;
                    atomicAdd(&sh_mem.kv_fp.dk[ul][lane], scale * d_lgt * q0_reg[gi]);
                    atomicAdd(&sh_mem.kv_fp.dk[ul][32 + lane], scale * d_lgt * q1_reg[gi]);
                    atomicAdd(&sh_mem.kv_fp.dv[ul][lane], P * do0_reg[gi]);
                    atomicAdd(&sh_mem.kv_fp.dv[ul][32 + lane], P * do1_reg[gi]);
                    if (lane == 0) {
                        const int sl = (int)sh_tile_slot[g][ul];
                        sh_d_alpha_slot[g][sl] += lambda_route * d_lgt;
                    }
                }
            }
            __syncthreads();

            for (int idx = tid; idx < u_cnt * 64; idx += 128) {
                const int ul = idx >> 6;
                const int d = idx & 63;
                const int tok_i = sh_union[u0 + ul];
                const long long kv_off = ((long long)b * T + tok_i) * 64 + d;
                atomicAdd(&dk_raw_acc[kv_off], sh_mem.kv_fp.dk[ul][d]);
                atomicAdd(&dv_raw_acc[kv_off], sh_mem.kv_fp.dv[ul][d]);
            }
            __syncthreads();
        }
    }

    if (tid == 0 && sh_d_theta_grp != 0.0f) {
        atomicAdd(&d_theta_raw_out[h], sh_d_theta_grp);
    }
    #pragma unroll
    for (int gi = 0; gi < 4; ++gi) {
        const int g = warp + gi * 4;
        if (g < g_cnt) {
            const long long bqh = ((long long)b * T_q + iq_base + g) * H + h;
            const bool valid = (sh_qp[g] >= 0 && sh_qp[g] < T);
            const long long out_off = bqh * 64;
            store_elem(dq_raw_out, out_off + lane, valid ? dq0_reg[gi] : 0.0f, dtype_code);
            store_elem(dq_raw_out, out_off + 32 + lane, valid ? dq1_reg[gi] : 0.0f, dtype_code);
            if (lane < K) {
                const long long top_off = bqh * K + lane;
                const float al = top_slot_alpha[top_off];
                const float da = (valid && al >= 1e-6f) ? (sh_d_alpha_slot[g][lane] / al) : 0.0f;
                d_top_alpha_out[top_off] = da;
            }
        }
    }
}

#define LOG2E_RAW 1.4426950408889634f
#define LN2_RAW 0.6931471805599453f

static __device__ __forceinline__ int swz32(int r, int c) {
    return r * 32 + (c ^ ((r & 3) << 3));
}

static __device__ __forceinline__ float ex2_fast_raw(float x) {
    float y;
    asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
    return y;
}

static __device__ __forceinline__ float warp_max_32_raw(float v) {
    #pragma unroll
    for (int off = 16; off >= 1; off >>= 1) {
        v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, off));
    }
    return v;
}

static __device__ __forceinline__ int find_g_raw(const int* __restrict__ sh_q_off, int g_cnt, int flat) {
    int lo = 0, hi = g_cnt;
    while (lo + 1 < hi) {
        const int mid = (lo + hi) >> 1;
        if (sh_q_off[mid] <= flat) lo = mid;
        else hi = mid;
    }
    return lo;
}

extern "C" __global__ void raw_mqa_stats_finalize_kernel(
    const int* __restrict__ stats_buf,
    float* __restrict__ ratio_out
) {
    if (blockIdx.x == 0 && threadIdx.x == 0) {
        const float exp_q = (float)stats_buf[0];
        const float val_q = fmaxf((float)stats_buf[1], 1.0f);
        ratio_out[0] = exp_q / val_q;
    }
}

// 原生 BF16 Tensor Core Raw MQA 前向核（8-thread/query 区间重叠去重 + 单次清表 + 并行 ex2_fast softmax + 32-bit V 累加 + 融合统计）
extern "C" __global__ __launch_bounds__(128, 3) void raw_mqa_fwd_bf16_tc_kernel(
    const unsigned short* __restrict__ q_raw,
    const unsigned short* __restrict__ k_raw,
    const unsigned short* __restrict__ v_raw,
    const int* __restrict__ top_slot_starts,
    const int* __restrict__ top_slot_lens,
    const int* __restrict__ query_pos,
    const int* __restrict__ doc_id,
    const int* __restrict__ frame_id,
    const float* __restrict__ theta_raw,
    unsigned short* __restrict__ out,
    float* __restrict__ lse_out,
    float* __restrict__ null_prob_out,
    int* __restrict__ raw_counts_out,
    int* __restrict__ stats_buf,
    const unsigned char* __restrict__ active_mask,
    int B,
    int T,
    int T_q,
    int H,
    int K,
    int max_raw_tokens,
    int group_size,
    int has_amask
) {
    __shared__ union {
        uint4 _align16;
        struct {
            int ht_keys[HT_SIZE];
            int ht_vals[HT_SIZE];
            int q_idx[MAX_G][MAX_RAW_CAP];
            int s0[MAX_G][MAX_G];
            int e0[MAX_G][MAX_G];
        } sel;
        struct {
            unsigned short Q[MAX_G * 64];
            unsigned short K[U_TILE_TC * 64];
            unsigned short V[U_TILE_TC * 64];
            unsigned short P_bf16[MAX_G * U_TILE_TC];
            float S[MAX_G][U_TILE_TC + 1];
        } kv_tc;
    } sh_mem;

    __shared__ int sh_union[MAX_G * MAX_RAW_CAP];
    __shared__ short sh_q_upos[MAX_G][MAX_RAW_CAP];
    __shared__ int sh_q_cnt[MAX_G];
    __shared__ int sh_q_off[MAX_G + 1];
    __shared__ int sh_union_cnt;
    __shared__ int sh_qp[MAX_G];
    __shared__ int sh_q_doc[MAX_G];
    __shared__ int sh_q_frm[MAX_G];
    __shared__ unsigned int sh_tile_mask[MAX_G];
    __shared__ unsigned int sh_owner_bm[48];
    __shared__ int sh_word_pref[48];
    __shared__ float sh_m[MAX_G];
    __shared__ float sh_l[MAX_G];
    __shared__ float sh_rescale[MAX_G];

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int n_grp = (T_q + group_size - 1) / group_size;
    const int bh_grp = blockIdx.x;
    const int bh_tot = B * H;
    const int bh = bh_grp % bh_tot;
    const int grp = bh_grp / bh_tot;
    const int b = bh / H;
    const int h = bh - b * H;
    const int iq_base = grp * group_size;
    const int g_cnt = min(group_size, T_q - iq_base);

    const float scale = rsqrtf((float)RAW_D);
    const int cap_tok = min(max_raw_tokens, MAX_RAW_CAP);
    const float theta_h = theta_raw[h];
    const float theta_l2 = theta_h * LOG2E_RAW;

    if (tid < MAX_G) {
        sh_q_cnt[tid] = 0;
        int qp = (tid < g_cnt) ? query_pos[(long long)b * T_q + iq_base + tid] : -1;
        if (qp >= 0 && qp < T && has_amask) {
            const long long bqh_m = ((long long)b * T_q + iq_base + tid) * H + h;
            if (active_mask[bqh_m] == 0) qp = -1;
        }
        sh_qp[tid] = qp;
    }
    const bool any_act_g = __syncthreads_or((tid < g_cnt) && (sh_qp[tid] >= 0 && sh_qp[tid] < T));
    if (!any_act_g) {
        #pragma unroll
        for (int gi = 0; gi < 4; ++gi) {
            const int g = warp + gi * 4;
            if (g < g_cnt) {
                const long long bqh = ((long long)b * T_q + iq_base + g) * H + h;
                const long long out_off = bqh * 64;
                *reinterpret_cast<unsigned int*>(out + out_off + 2 * lane) = 0u;
                if (lane == 0) {
                    lse_out[bqh] = 0.0f;
                    null_prob_out[bqh] = 1.0f;
                    raw_counts_out[bqh] = 0;
                }
            }
        }
        return;
    }
    for (int i = tid; i < HT_SIZE; i += 128) {
        sh_mem.sel.ht_keys[i] = -1;
        sh_mem.sel.ht_vals[i] = 0x7fffffff;
    }
    if (tid < MAX_G) {
        const int qp = sh_qp[tid];
        const bool vq = (qp >= 0 && qp < T);
        sh_q_doc[tid] = vq ? doc_id[(long long)b * T + qp] : -2;
        sh_q_frm[tid] = vq ? frame_id[(long long)b * T + qp] : -1;
        sh_m[tid] = theta_l2;
        sh_l[tid] = 1.0f;
        sh_rescale[tid] = 1.0f;
    }
    if (tid < 48) {
        sh_owner_bm[tid] = 0u;
    }
    __syncthreads();

    // 并行预取 [g_cnt, K] 区间表
    for (int idx = tid; idx < g_cnt * K; idx += 128) {
        const int g = idx / K;
        const int r = idx - g * K;
        if (sh_qp[g] >= 0 && sh_qp[g] < T) {
            const long long slot_base = (((long long)b * T_q + iq_base + g) * H + h) * K;
            const int s0 = top_slot_starts[slot_base + r];
            const int slen = top_slot_lens[slot_base + r];
            sh_mem.sel.s0[g][r] = s0;
            sh_mem.sel.e0[g][r] = (s0 >= 0 && slen > 0) ? (s0 + slen) : -1;
        } else {
            sh_mem.sel.s0[g][r] = -1;
            sh_mem.sel.e0[g][r] = -1;
        }
    }
    __syncthreads();

    // 1. 8-thread/query 区间重叠去重（128/128 线程活跃，零 Step 1 哈希表）
    const int g_id = tid >> 3;
    const int sub = tid & 7;
    const int sub_shift = (lane >> 3) * 8;
    const unsigned int sub_mask = 0xFFu << sub_shift;
    const unsigned int sub_lt = (sub == 0) ? 0u : ((1u << sub) - 1u);
    if (g_id < g_cnt) {
        const int qp = sh_qp[g_id];
        int cnt = 0;
        if (qp >= 0 && qp < T) {
            const int q_doc = sh_q_doc[g_id];
            const int q_frm = sh_q_frm[g_id];
            const long long b_row = (long long)b * T;
            for (int r = 0; r < K && cnt < cap_tok; ++r) {
                const int s0 = sh_mem.sel.s0[g_id][r];
                const int e0 = sh_mem.sel.e0[g_id][r];
                if (e0 <= s0) continue;
                const int slen = e0 - s0;
                for (int off0 = 0; off0 < slen && cnt < cap_tok; off0 += 8) {
                    const int idx = s0 + off0 + sub;
                    bool keep = false;
                    if (off0 + sub < slen && idx >= 0 && idx < T) {
                        if (doc_id[b_row + idx] == q_doc && ((idx < qp) || (q_frm >= 0 && frame_id[b_row + idx] == q_frm))) {
                            bool dup = false;
                            for (int p = 0; p < r; ++p) {
                                if (idx >= sh_mem.sel.s0[g_id][p] && idx < sh_mem.sel.e0[g_id][p]) {
                                    dup = true;
                                    break;
                                }
                            }
                            keep = !dup;
                        }
                    }
                    const unsigned int bm_all = __ballot_sync(sub_mask, keep);
                    const unsigned int lbm = (bm_all >> sub_shift) & 0xFFu;
                    const int rank = __popc(lbm & sub_lt);
                    if (keep && cnt + rank < cap_tok) {
                        sh_mem.sel.q_idx[g_id][cnt + rank] = idx;
                    }
                    cnt = min(cap_tok, cnt + __popc(lbm));
                }
            }
        }
        if (sub == 0) sh_q_cnt[g_id] = cnt;
    }
    __syncthreads();

    if (warp == 0) {
        const bool vq_l = (lane < g_cnt) && (sh_qp[lane] >= 0 && sh_qp[lane] < T);
        const bool eq_l = vq_l && (sh_q_cnt[lane] > 0);
        const int vc = __popc(__ballot_sync(0xffffffffu, vq_l));
        const int ec = __popc(__ballot_sync(0xffffffffu, eq_l));
        if (lane == 0) {
            if (ec != 0) atomicAdd(&stats_buf[0], ec);
            if (vc != 0) atomicAdd(&stats_buf[1], vc);
            int tot = 0;
            for (int g = 0; g < g_cnt; ++g) {
                sh_q_off[g] = tot;
                tot += sh_q_cnt[g];
            }
            sh_q_off[g_cnt] = tot;
            sh_union_cnt = tot;
        }
    }
    __syncthreads();

    const int flat_tot = sh_union_cnt;
    if (flat_tot == 0) {
        // 全空组快速退出
        #pragma unroll
        for (int gi = 0; gi < 4; ++gi) {
            const int g = warp + gi * 4;
            if (g < g_cnt) {
                const long long bqh = ((long long)b * T_q + iq_base + g) * H + h;
                const long long out_off = bqh * 64;
                *reinterpret_cast<unsigned int*>(out + out_off + 2 * lane) = 0u;
                if (lane == 0) {
                    lse_out[bqh] = (sh_qp[g] >= 0 && sh_qp[g] < T) ? theta_h : 0.0f;
                    null_prob_out[bqh] = 1.0f;
                    raw_counts_out[bqh] = 0;
                }
            }
        }
        return;
    }

    // 2. 并行确定性构建 sh_union & sh_q_upos（单次清表 + Pass1 缓存 h_idx 进 sh_q_upos 免除 3 次哈希探测）
    for (int flat = tid; flat < flat_tot; flat += 128) {
        const int g = find_g_raw(sh_q_off, g_cnt, flat);
        const int m = flat - sh_q_off[g];
        const int key = sh_mem.sel.q_idx[g][m];
        unsigned int h_idx = ((unsigned int)key * 2654435761u) & (HT_SIZE - 1);
        while (true) {
            const int old = atomicCAS(&sh_mem.sel.ht_keys[h_idx], -1, key);
            if (old == -1 || old == key) {
                atomicMin(&sh_mem.sel.ht_vals[h_idx], flat);
                sh_q_upos[g][m] = (short)h_idx;
                break;
            }
            h_idx = (h_idx + 1u) & (HT_SIZE - 1);
        }
    }
    __syncthreads();

    for (int flat = tid; flat < flat_tot; flat += 128) {
        const int g = find_g_raw(sh_q_off, g_cnt, flat);
        const int m = flat - sh_q_off[g];
        const int h_idx = (int)sh_q_upos[g][m];
        if (sh_mem.sel.ht_vals[h_idx] == flat) {
            atomicOr(&sh_owner_bm[flat >> 5], 1u << (flat & 31));
        }
    }
    __syncthreads();

    if (warp == 0) {
        const int w_cnt = (flat_tot + 31) >> 5;
        const unsigned int bm0 = (lane < w_cnt) ? sh_owner_bm[lane] : 0u;
        int pc0 = __popc(bm0);
        int pref0 = pc0;
        #pragma unroll
        for (int off = 1; off <= 16; off <<= 1) {
            const int op = __shfl_up_sync(0xffffffffu, pref0, off);
            if (lane >= off) pref0 += op;
        }
        sh_word_pref[lane] = pref0 - pc0;
        const int base32 = __shfl_sync(0xffffffffu, pref0, 31);
        const unsigned int bm1 = ((32 + lane) < w_cnt && lane < 16) ? sh_owner_bm[32 + lane] : 0u;
        int pc1 = __popc(bm1);
        int pref1 = pc1;
        #pragma unroll
        for (int off = 1; off <= 8; off <<= 1) {
            const int op = __shfl_up_sync(0xffffffffu, pref1, off);
            if (lane >= off) pref1 += op;
        }
        if (lane < 16) sh_word_pref[32 + lane] = base32 + pref1 - pc1;
        if (lane == 15) sh_union_cnt = base32 + pref1;
    }
    __syncthreads();

    for (int flat = tid; flat < flat_tot; flat += 128) {
        const int w_id = flat >> 5;
        const int b_id = flat & 31;
        const unsigned int bm = sh_owner_bm[w_id];
        if ((bm & (1u << b_id)) != 0u) {
            const unsigned int lt = (b_id == 0) ? 0u : ((1u << b_id) - 1u);
            const int u = sh_word_pref[w_id] + __popc(bm & lt);
            const int g = find_g_raw(sh_q_off, g_cnt, flat);
            const int m = flat - sh_q_off[g];
            const int h_idx = (int)sh_q_upos[g][m];
            sh_mem.sel.ht_vals[h_idx] = u;
            sh_union[u] = sh_mem.sel.q_idx[g][m];
        }
    }
    __syncthreads();

    for (int flat = tid; flat < flat_tot; flat += 128) {
        const int g = find_g_raw(sh_q_off, g_cnt, flat);
        const int m = flat - sh_q_off[g];
        const int h_idx = (int)sh_q_upos[g][m];
        sh_q_upos[g][m] = (short)sh_mem.sel.ht_vals[h_idx];
    }
    __syncthreads();

    const int u_total = sh_union_cnt;
    const bool q_aligned = ((((unsigned long long)q_raw) & 15ULL) == 0ULL);
    const bool kv_aligned = ((((unsigned long long)k_raw | (unsigned long long)v_raw) & 15ULL) == 0ULL);

    for (int idx = tid; idx < MAX_G * 8; idx += 128) {
        const int g = idx >> 3;
        const int c = (idx & 7) << 3;
        unsigned short* dst = &sh_mem.kv_tc.Q[swz64(g, c)];
        if (g < g_cnt && sh_qp[g] >= 0 && sh_qp[g] < T) {
            const long long q_off = (((long long)b * T_q + iq_base + g) * H + h) * 64 + c;
            if (q_aligned) {
                *reinterpret_cast<uint4*>(dst) = *reinterpret_cast<const uint4*>(q_raw + q_off);
            } else {
                #pragma unroll
                for (int j = 0; j < 8; ++j) dst[j] = q_raw[q_off + j];
            }
        } else {
            *reinterpret_cast<uint4*>(dst) = make_uint4(0u, 0u, 0u, 0u);
        }
    }
    __syncthreads();

    // 持久化 O 累加器：warp w 负责列 [w*16 .. w*16+15]，每线程仅 8 regs！
    float o0=0,o1=0,o2=0,o3=0, o4=0,o5=0,o6=0,o7=0;

    const int gid = lane >> 2;
    const int t4 = lane & 3;
    const int r_a = lane & 15;
    const int c_a = (lane >> 4) * 8;
    const int r_b = (lane & 7) + ((lane >> 4) * 8);
    const int c_b = ((lane >> 3) & 1) * 8;
    const int r_v = lane & 15;
    const int blk_v = (lane >> 4) * 8;
    const float scale_l2 = scale * LOG2E_RAW;

    for (int u0 = 0; u0 < u_total; u0 += U_TILE_TC) {
        const int u_cnt = min(U_TILE_TC, u_total - u0);
        load_kv_tile_bf16(k_raw, v_raw, sh_union, sh_mem.kv_tc.K, sh_mem.kv_tc.V, true, kv_aligned, b, T, u0, u_cnt, tid);

        unsigned int my_m = 0u;
        if (g_id < g_cnt) {
            const int cnt = sh_q_cnt[g_id];
            for (int m = sub; m < cnt; m += 8) {
                const int up = (int)sh_q_upos[g_id][m];
                if (up >= u0 && up < u0 + u_cnt) {
                    my_m |= (1u << (up - u0));
                }
            }
        }
        my_m |= __shfl_xor_sync(0xffffffffu, my_m, 1);
        my_m |= __shfl_xor_sync(0xffffffffu, my_m, 2);
        my_m |= __shfl_xor_sync(0xffffffffu, my_m, 4);
        if (sub == 0 && g_id < MAX_G) sh_tile_mask[g_id] = my_m;
        __syncthreads();

        if (warp < 2) {
            const int col_base = warp * 16;
            float s0=0,s1=0,s2=0,s3=0, s4=0,s5=0,s6=0,s7=0;
            #pragma unroll
            for (int k = 0; k < 64; k += 16) {
                unsigned int qa0, qa1, qa2, qa3, kb0, kb1, kb2, kb3;
                ldmatrix_x4(qa0, qa1, qa2, qa3, smem_u32(&sh_mem.kv_tc.Q[swz64(r_a, k + c_a)]));
                ldmatrix_x4(kb0, kb1, kb2, kb3, smem_u32(&sh_mem.kv_tc.K[swz64(col_base + r_b, k + c_b)]));
                mma_m16n8k16_bf16(s0,s1,s2,s3, qa0,qa1,qa2,qa3, kb0,kb1, s0,s1,s2,s3);
                mma_m16n8k16_bf16(s4,s5,s6,s7, qa0,qa1,qa2,qa3, kb2,kb3, s4,s5,s6,s7);
            }
            const int rowA = gid, rowB = gid + 8;
            const int col0 = col_base + 2 * t4;
            const int col2 = col_base + 8 + 2 * t4;
            sh_mem.kv_tc.S[rowA][col0] = s0; sh_mem.kv_tc.S[rowA][col0 + 1] = s1;
            sh_mem.kv_tc.S[rowB][col0] = s2; sh_mem.kv_tc.S[rowB][col0 + 1] = s3;
            sh_mem.kv_tc.S[rowA][col2] = s4; sh_mem.kv_tc.S[rowA][col2 + 1] = s5;
            sh_mem.kv_tc.S[rowB][col2] = s6; sh_mem.kv_tc.S[rowB][col2 + 1] = s7;
        }
        __syncthreads();

        // 并行 32-lane ex2_fast Softmax -> 打包 P_bf16 (swz32) + 记录每行 rescale
        #pragma unroll
        for (int gi = 0; gi < 4; ++gi) {
            const int g = warp + gi * 4;
            if (g < MAX_G) {
                const unsigned int msk = (g < g_cnt) ? sh_tile_mask[g] : 0u;
                if (msk != 0u) {
                    const bool active = (lane < u_cnt) && (((msk >> lane) & 1u) != 0u);
                    const float lgt = active ? (scale_l2 * sh_mem.kv_tc.S[g][lane]) : -1e38f;
                    const float mx = warp_max_32_raw(lgt);
                    const float m_old = sh_m[g];
                    const float m_new = fmaxf(m_old, mx);
                    const float sc = (m_new > m_old) ? ex2_fast_raw(m_old - m_new) : 1.0f;
                    const float p_lane = active ? ex2_fast_raw(lgt - m_new) : 0.0f;
                    const float p_sum = warp_sum_32(p_lane);
                    sh_mem.kv_tc.P_bf16[swz32(g, lane)] = f32_to_bf16_bits(p_lane);
                    if (lane == 0) {
                        sh_m[g] = m_new;
                        sh_l[g] = sh_l[g] * sc + p_sum;
                        sh_rescale[g] = sc;
                    }
                } else {
                    sh_mem.kv_tc.P_bf16[swz32(g, lane)] = (unsigned short)0;
                    if (lane == 0) sh_rescale[g] = 1.0f;
                }
            }
        }
        __syncthreads();

        // 原生 Tensor Core P@V: [16,32] @ [32,64] (warp w -> cols [w*16 .. w*16+15])
        {
            const float scA = sh_rescale[gid];
            const float scB = sh_rescale[gid + 8];
            if (scA != 1.0f) { o0 *= scA; o1 *= scA; o4 *= scA; o5 *= scA; }
            if (scB != 1.0f) { o2 *= scB; o3 *= scB; o6 *= scB; o7 *= scB; }
            const int n_off = warp * 16;
            #pragma unroll
            for (int k = 0; k < 32; k += 16) {
                unsigned int a0, a1, a2, a3, b0, b1, b2, b3;
                ldmatrix_x4(a0, a1, a2, a3, smem_u32(&sh_mem.kv_tc.P_bf16[swz32(r_a, k + c_a)]));
                ldmatrix_x4_trans(b0, b1, b2, b3, smem_u32(&sh_mem.kv_tc.V[swz64(k + r_v, n_off + blk_v)]));
                mma_m16n8k16_bf16(o0,o1,o2,o3, a0,a1,a2,a3, b0,b1, o0,o1,o2,o3);
                mma_m16n8k16_bf16(o4,o5,o6,o7, a0,a1,a2,a3, b2,b3, o4,o5,o6,o7);
            }
        }
        __syncthreads();
    }

    // 写出 O (packed bf16x2 stores)
    {
        const int n_off = warp * 16;
        const int c0 = n_off + 2 * t4;
        const int rowA = gid, rowB = gid + 8;
        if (rowA < g_cnt) {
            const long long bqhA = ((long long)b * T_q + iq_base + rowA) * H + h;
            const bool vA = (sh_qp[rowA] >= 0 && sh_qp[rowA] < T);
            const float inv_lA = vA ? (1.0f / sh_l[rowA]) : 0.0f;
            unsigned int* out_u = reinterpret_cast<unsigned int*>(out + bqhA * 64 + c0);
            out_u[0] = vA ? pack_bf16x2(o0 * inv_lA, o1 * inv_lA) : 0u;
            out_u[4] = vA ? pack_bf16x2(o4 * inv_lA, o5 * inv_lA) : 0u;
        }
        if (rowB < g_cnt) {
            const long long bqhB = ((long long)b * T_q + iq_base + rowB) * H + h;
            const bool vB = (sh_qp[rowB] >= 0 && sh_qp[rowB] < T);
            const float inv_lB = vB ? (1.0f / sh_l[rowB]) : 0.0f;
            unsigned int* out_u = reinterpret_cast<unsigned int*>(out + bqhB * 64 + c0);
            out_u[0] = vB ? pack_bf16x2(o2 * inv_lB, o3 * inv_lB) : 0u;
            out_u[4] = vB ? pack_bf16x2(o6 * inv_lB, o7 * inv_lB) : 0u;
        }
    }
    if (tid < g_cnt) {
        const long long bqh = ((long long)b * T_q + iq_base + tid) * H + h;
        const bool valid = (sh_qp[tid] >= 0 && sh_qp[tid] < T);
        const float lse = (sh_m[tid] + log2f(sh_l[tid])) * LN2_RAW;
        lse_out[bqh] = valid ? lse : 0.0f;
        null_prob_out[bqh] = valid ? expf(theta_h - lse) : 1.0f;
        raw_counts_out[bqh] = sh_q_cnt[tid];
    }
}

// 原生 BF16 Tensor Core Raw MQA 反向核（全 mma.m16n8k16: Q@K^T, dO@V^T, dQ, dK, dV + 区间重叠去重）
extern "C" __global__ __launch_bounds__(128, 2) void raw_mqa_bwd_bf16_tc_kernel(
    const unsigned short* __restrict__ q_raw,
    const unsigned short* __restrict__ k_raw,
    const unsigned short* __restrict__ v_raw,
    const int* __restrict__ top_slot_starts,
    const int* __restrict__ top_slot_lens,
    const float* __restrict__ top_slot_alpha,
    const int* __restrict__ query_pos,
    const int* __restrict__ doc_id,
    const int* __restrict__ frame_id,
    const float* __restrict__ theta_raw,
    const unsigned short* __restrict__ out_in,
    const float* __restrict__ lse_in,
    const unsigned short* __restrict__ d_out_in,
    unsigned short* __restrict__ dq_raw_out,
    float* __restrict__ dk_raw_acc,
    float* __restrict__ dv_raw_acc,
    float* __restrict__ d_top_alpha_out,
    float* __restrict__ d_theta_raw_out,
    const unsigned char* __restrict__ active_mask,
    int B,
    int T,
    int T_q,
    int H,
    int K,
    float lambda_route,
    int max_raw_tokens,
    int group_size,
    int has_amask
) {
    __shared__ union {
        uint4 _align16;
        struct {
            int ht_keys[HT_SIZE];
            int ht_vals[HT_SIZE];
            int q_idx[MAX_G][MAX_RAW_CAP];
            int s0[MAX_G][MAX_G];
            int e0[MAX_G][MAX_G];
        } sel;
        struct {
            unsigned short Q[MAX_G * 64];
            unsigned short dO[MAX_G * 64];
            unsigned short K[U_TILE_TC * 64];
            unsigned short V[U_TILE_TC * 64];
            unsigned short P_bf16[MAX_G * U_TILE_TC];
            unsigned short dS_bf16[MAX_G * U_TILE_TC];
            float S[MAX_G][U_TILE_TC + 1];
            float dA[MAX_G][U_TILE_TC + 1];
        } kv_tc;
    } sh_mem;

    __shared__ int sh_union[MAX_G * MAX_RAW_CAP];
    __shared__ short sh_q_upos[MAX_G][MAX_RAW_CAP];
    __shared__ unsigned char sh_q_slot[MAX_G][MAX_RAW_CAP];
    __shared__ unsigned char sh_tile_slot[MAX_G][U_TILE_TC];
    __shared__ unsigned int sh_tile_mask[MAX_G];
    __shared__ unsigned int sh_col_mask[U_TILE_TC];
    __shared__ unsigned int sh_owner_bm[48];
    __shared__ int sh_word_pref[48];
    __shared__ int sh_q_cnt[MAX_G];
    __shared__ int sh_q_off[MAX_G + 1];
    __shared__ int sh_union_cnt;
    __shared__ int sh_qp[MAX_G];
    __shared__ int sh_q_doc[MAX_G];
    __shared__ int sh_q_frm[MAX_G];
    __shared__ float sh_lse[MAX_G];
    __shared__ float sh_Dq[MAX_G];
    __shared__ float sh_d_alpha_slot[MAX_G][16];
    __shared__ float sh_d_theta_grp;

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int n_grp = (T_q + group_size - 1) / group_size;
    const int bh_grp = blockIdx.x;
    const int bh_tot = B * H;
    const int bh = bh_grp % bh_tot;
    const int grp = bh_grp / bh_tot;
    const int b = bh / H;
    const int h = bh - b * H;
    const int iq_base = grp * group_size;
    const int g_cnt = min(group_size, T_q - iq_base);

    const float scale = rsqrtf((float)RAW_D);
    const int cap_tok = min(max_raw_tokens, MAX_RAW_CAP);
    const float theta_h = theta_raw[h];

    if (tid < MAX_G) {
        sh_q_cnt[tid] = 0;
        int qp = (tid < g_cnt) ? query_pos[(long long)b * T_q + iq_base + tid] : -1;
        if (qp >= 0 && qp < T && has_amask) {
            const long long bqh_m = ((long long)b * T_q + iq_base + tid) * H + h;
            if (active_mask[bqh_m] == 0) qp = -1;
        }
        sh_qp[tid] = qp;
    }
    const bool any_act_g = __syncthreads_or((tid < g_cnt) && (sh_qp[tid] >= 0 && sh_qp[tid] < T));
    if (!any_act_g) {
        #pragma unroll
        for (int gi = 0; gi < 4; ++gi) {
            const int g = warp + gi * 4;
            if (g < g_cnt) {
                const long long bqh = ((long long)b * T_q + iq_base + g) * H + h;
                *reinterpret_cast<unsigned int*>(dq_raw_out + bqh * 64 + 2 * lane) = 0u;
                if (lane < K) d_top_alpha_out[bqh * K + lane] = 0.0f;
            }
        }
        return;
    }
    for (int i = tid; i < HT_SIZE; i += 128) {
        sh_mem.sel.ht_keys[i] = -1;
        sh_mem.sel.ht_vals[i] = 0x7fffffff;
    }
    if (tid == 0) sh_d_theta_grp = 0.0f;
    if (tid < MAX_G) {
        const int qp = sh_qp[tid];
        const bool vq = (qp >= 0 && qp < T);
        sh_q_doc[tid] = vq ? doc_id[(long long)b * T + qp] : -2;
        sh_q_frm[tid] = vq ? frame_id[(long long)b * T + qp] : -1;
        sh_lse[tid] = 0.0f;
        sh_Dq[tid] = 0.0f;
        for (int r = 0; r < 16; ++r) sh_d_alpha_slot[tid][r] = 0.0f;
    }
    if (tid < 48) sh_owner_bm[tid] = 0u;
    __syncthreads();

    // 向量化计算 D_q 与 sh_d_theta_grp（8 threads/query，warp 级 shuffle 在 if 外避免 group_size=1 死锁）
    const int g_id = tid >> 3;
    const int sub = tid & 7;
    const bool out_al = ((((unsigned long long)d_out_in | (unsigned long long)out_in) & 15ULL) == 0ULL);
    float dpart = 0.0f;
    int qp_dq = -1;
    if (g_id < g_cnt) {
        qp_dq = sh_qp[g_id];
        if (qp_dq >= 0 && qp_dq < T) {
            const long long bqh = ((long long)b * T_q + iq_base + g_id) * H + h;
            const long long off = bqh * 64 + sub * 8;
            if (out_al) {
                const uint4 vd = *reinterpret_cast<const uint4*>(d_out_in + off);
                const uint4 vo = *reinterpret_cast<const uint4*>(out_in + off);
                const unsigned int dd[4] = {vd.x, vd.y, vd.z, vd.w};
                const unsigned int oo[4] = {vo.x, vo.y, vo.z, vo.w};
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    dpart += bf16_bits_to_f32((unsigned short)(dd[j] & 0xFFFFu)) * bf16_bits_to_f32((unsigned short)(oo[j] & 0xFFFFu));
                    dpart += bf16_bits_to_f32((unsigned short)(dd[j] >> 16)) * bf16_bits_to_f32((unsigned short)(oo[j] >> 16));
                }
            } else {
                #pragma unroll
                for (int j = 0; j < 8; ++j) {
                    dpart += bf16_bits_to_f32(d_out_in[off + j]) * bf16_bits_to_f32(out_in[off + j]);
                }
            }
        }
    }
    dpart += __shfl_xor_sync(0xffffffffu, dpart, 1);
    dpart += __shfl_xor_sync(0xffffffffu, dpart, 2);
    dpart += __shfl_xor_sync(0xffffffffu, dpart, 4);
    if (g_id < g_cnt && sub == 0 && qp_dq >= 0 && qp_dq < T) {
        const long long bqh = ((long long)b * T_q + iq_base + g_id) * H + h;
        const float lse_v = lse_in[bqh];
        sh_lse[g_id] = lse_v;
        sh_Dq[g_id] = dpart;
        atomicAdd(&sh_d_theta_grp, -expf(theta_h - lse_v) * dpart);
    }

    for (int idx = tid; idx < g_cnt * K; idx += 128) {
        const int g = idx / K;
        const int r = idx - g * K;
        if (sh_qp[g] >= 0 && sh_qp[g] < T) {
            const long long slot_base = (((long long)b * T_q + iq_base + g) * H + h) * K;
            const int s0 = top_slot_starts[slot_base + r];
            const int slen = top_slot_lens[slot_base + r];
            sh_mem.sel.s0[g][r] = s0;
            sh_mem.sel.e0[g][r] = (s0 >= 0 && slen > 0) ? (s0 + slen) : -1;
        } else {
            sh_mem.sel.s0[g][r] = -1;
            sh_mem.sel.e0[g][r] = -1;
        }
    }
    __syncthreads();

    // 1. 8-thread/query 区间重叠去重
    const int sub_shift = (lane >> 3) * 8;
    const unsigned int sub_mask = 0xFFu << sub_shift;
    const unsigned int sub_lt = (sub == 0) ? 0u : ((1u << sub) - 1u);
    if (g_id < g_cnt) {
        const int qp = sh_qp[g_id];
        int cnt = 0;
        if (qp >= 0 && qp < T) {
            const int q_doc = sh_q_doc[g_id];
            const int q_frm = sh_q_frm[g_id];
            const long long b_row = (long long)b * T;
            for (int r = 0; r < K && cnt < cap_tok; ++r) {
                const int s0 = sh_mem.sel.s0[g_id][r];
                const int e0 = sh_mem.sel.e0[g_id][r];
                if (e0 <= s0) continue;
                const int slen = e0 - s0;
                for (int off0 = 0; off0 < slen && cnt < cap_tok; off0 += 8) {
                    const int idx = s0 + off0 + sub;
                    bool keep = false;
                    if (off0 + sub < slen && idx >= 0 && idx < T) {
                        if (doc_id[b_row + idx] == q_doc && ((idx < qp) || (q_frm >= 0 && frame_id[b_row + idx] == q_frm))) {
                            bool dup = false;
                            for (int p = 0; p < r; ++p) {
                                if (idx >= sh_mem.sel.s0[g_id][p] && idx < sh_mem.sel.e0[g_id][p]) {
                                    dup = true;
                                    break;
                                }
                            }
                            keep = !dup;
                        }
                    }
                    const unsigned int bm_all = __ballot_sync(sub_mask, keep);
                    const unsigned int lbm = (bm_all >> sub_shift) & 0xFFu;
                    const int rank = __popc(lbm & sub_lt);
                    if (keep && cnt + rank < cap_tok) {
                        sh_mem.sel.q_idx[g_id][cnt + rank] = idx;
                        sh_q_slot[g_id][cnt + rank] = (unsigned char)r;
                    }
                    cnt = min(cap_tok, cnt + __popc(lbm));
                }
            }
        }
        if (sub == 0) sh_q_cnt[g_id] = cnt;
    }
    __syncthreads();

    if (tid == 0) {
        if (sh_d_theta_grp != 0.0f) atomicAdd(&d_theta_raw_out[h], sh_d_theta_grp);
        int tot = 0;
        for (int g = 0; g < g_cnt; ++g) {
            sh_q_off[g] = tot;
            tot += sh_q_cnt[g];
        }
        sh_q_off[g_cnt] = tot;
        sh_union_cnt = tot;
    }
    __syncthreads();

    const int flat_tot = sh_union_cnt;
    if (flat_tot == 0) {
        #pragma unroll
        for (int gi = 0; gi < 4; ++gi) {
            const int g = warp + gi * 4;
            if (g < g_cnt) {
                const long long bqh = ((long long)b * T_q + iq_base + g) * H + h;
                *reinterpret_cast<unsigned int*>(dq_raw_out + bqh * 64 + 2 * lane) = 0u;
                if (lane < K) d_top_alpha_out[bqh * K + lane] = 0.0f;
            }
        }
        return;
    }

    // 2. 并行确定性构建 sh_union & sh_q_upos（单次清表 + Pass1 缓存 h_idx 进 sh_q_upos 免除 3 次哈希探测）
    for (int flat = tid; flat < flat_tot; flat += 128) {
        const int g = find_g_raw(sh_q_off, g_cnt, flat);
        const int m = flat - sh_q_off[g];
        const int key = sh_mem.sel.q_idx[g][m];
        unsigned int h_idx = ((unsigned int)key * 2654435761u) & (HT_SIZE - 1);
        while (true) {
            const int old = atomicCAS(&sh_mem.sel.ht_keys[h_idx], -1, key);
            if (old == -1 || old == key) {
                atomicMin(&sh_mem.sel.ht_vals[h_idx], flat);
                sh_q_upos[g][m] = (short)h_idx;
                break;
            }
            h_idx = (h_idx + 1u) & (HT_SIZE - 1);
        }
    }
    __syncthreads();

    for (int flat = tid; flat < flat_tot; flat += 128) {
        const int g = find_g_raw(sh_q_off, g_cnt, flat);
        const int m = flat - sh_q_off[g];
        const int h_idx = (int)sh_q_upos[g][m];
        if (sh_mem.sel.ht_vals[h_idx] == flat) {
            atomicOr(&sh_owner_bm[flat >> 5], 1u << (flat & 31));
        }
    }
    __syncthreads();

    if (warp == 0) {
        const int w_cnt = (flat_tot + 31) >> 5;
        const unsigned int bm0 = (lane < w_cnt) ? sh_owner_bm[lane] : 0u;
        int pc0 = __popc(bm0);
        int pref0 = pc0;
        #pragma unroll
        for (int off = 1; off <= 16; off <<= 1) {
            const int op = __shfl_up_sync(0xffffffffu, pref0, off);
            if (lane >= off) pref0 += op;
        }
        sh_word_pref[lane] = pref0 - pc0;
        const int base32 = __shfl_sync(0xffffffffu, pref0, 31);
        const unsigned int bm1 = ((32 + lane) < w_cnt && lane < 16) ? sh_owner_bm[32 + lane] : 0u;
        int pc1 = __popc(bm1);
        int pref1 = pc1;
        #pragma unroll
        for (int off = 1; off <= 8; off <<= 1) {
            const int op = __shfl_up_sync(0xffffffffu, pref1, off);
            if (lane >= off) pref1 += op;
        }
        if (lane < 16) sh_word_pref[32 + lane] = base32 + pref1 - pc1;
        if (lane == 15) sh_union_cnt = base32 + pref1;
    }
    __syncthreads();

    for (int flat = tid; flat < flat_tot; flat += 128) {
        const int w_id = flat >> 5;
        const int b_id = flat & 31;
        const unsigned int bm = sh_owner_bm[w_id];
        if ((bm & (1u << b_id)) != 0u) {
            const unsigned int lt = (b_id == 0) ? 0u : ((1u << b_id) - 1u);
            const int u = sh_word_pref[w_id] + __popc(bm & lt);
            const int g = find_g_raw(sh_q_off, g_cnt, flat);
            const int m = flat - sh_q_off[g];
            const int h_idx = (int)sh_q_upos[g][m];
            sh_mem.sel.ht_vals[h_idx] = u;
            sh_union[u] = sh_mem.sel.q_idx[g][m];
        }
    }
    __syncthreads();

    for (int flat = tid; flat < flat_tot; flat += 128) {
        const int g = find_g_raw(sh_q_off, g_cnt, flat);
        const int m = flat - sh_q_off[g];
        const int h_idx = (int)sh_q_upos[g][m];
        sh_q_upos[g][m] = (short)sh_mem.sel.ht_vals[h_idx];
    }
    __syncthreads();

    const int u_total = sh_union_cnt;
    const bool q_aligned = ((((unsigned long long)q_raw | (unsigned long long)d_out_in) & 15ULL) == 0ULL);
    const bool kv_aligned = ((((unsigned long long)k_raw | (unsigned long long)v_raw) & 15ULL) == 0ULL);

    for (int idx = tid; idx < MAX_G * 8; idx += 128) {
        const int g = idx >> 3;
        const int c = (idx & 7) << 3;
        unsigned short* dstQ = &sh_mem.kv_tc.Q[swz64(g, c)];
        unsigned short* dstDO = &sh_mem.kv_tc.dO[swz64(g, c)];
        if (g < g_cnt && sh_qp[g] >= 0 && sh_qp[g] < T) {
            const long long q_off = (((long long)b * T_q + iq_base + g) * H + h) * 64 + c;
            if (q_aligned) {
                *reinterpret_cast<uint4*>(dstQ) = *reinterpret_cast<const uint4*>(q_raw + q_off);
                *reinterpret_cast<uint4*>(dstDO) = *reinterpret_cast<const uint4*>(d_out_in + q_off);
            } else {
                #pragma unroll
                for (int j = 0; j < 8; ++j) {
                    dstQ[j] = q_raw[q_off + j];
                    dstDO[j] = d_out_in[q_off + j];
                }
            }
        } else {
            *reinterpret_cast<uint4*>(dstQ) = make_uint4(0u, 0u, 0u, 0u);
            *reinterpret_cast<uint4*>(dstDO) = make_uint4(0u, 0u, 0u, 0u);
        }
    }
    __syncthreads();

    const int gid = lane >> 2;
    const int t4 = lane & 3;
    const int r_a = lane & 15;
    const int c_a = (lane >> 4) * 8;
    const int r_b = (lane & 7) + ((lane >> 4) * 8);
    const int c_b = ((lane >> 3) & 1) * 8;
    const int r_v = lane & 15;
    const int blk_v = (lane >> 4) * 8;

    // 持久化 dQ 累加器：warp w 负责列 [w*16 .. w*16+15]，每线程仅 8 regs！
    float dq0=0,dq1=0,dq2=0,dq3=0, dq4=0,dq5=0,dq6=0,dq7=0;
    // K<=4 时寄存器累计 d_alpha（消除 tile 循环内 warp_sum/atomicAdd!），循环结束后仅归约 1 次!
    float da_acc0[4] = {0,0,0,0};
    float da_acc1[4] = {0,0,0,0};
    float da_acc2[4] = {0,0,0,0};
    float da_acc3[4] = {0,0,0,0};

    for (int u0 = 0; u0 < u_total; u0 += U_TILE_TC) {
        const int u_cnt = min(U_TILE_TC, u_total - u0);
        load_kv_tile_bf16(k_raw, v_raw, sh_union, sh_mem.kv_tc.K, sh_mem.kv_tc.V, true, kv_aligned, b, T, u0, u_cnt, tid);

        if (tid < U_TILE_TC) sh_col_mask[tid] = 0u;
        unsigned int my_m = 0u;
        if (g_id < g_cnt) {
            const int cnt = sh_q_cnt[g_id];
            for (int m = sub; m < cnt; m += 8) {
                const int up = (int)sh_q_upos[g_id][m];
                if (up >= u0 && up < u0 + u_cnt) {
                    const int ul = up - u0;
                    my_m |= (1u << ul);
                    sh_tile_slot[g_id][ul] = sh_q_slot[g_id][m];
                }
            }
        }
        my_m |= __shfl_xor_sync(0xffffffffu, my_m, 1);
        my_m |= __shfl_xor_sync(0xffffffffu, my_m, 2);
        my_m |= __shfl_xor_sync(0xffffffffu, my_m, 4);
        if (sub == 0 && g_id < MAX_G) sh_tile_mask[g_id] = my_m;
        __syncthreads();

        // 双路 MMA：Warps 0,1 计算 S = Q@K^T；Warps 2,3 计算 dA = dO@V^T
        {
            const int col_base = (warp & 1) * 16;
            float s0=0,s1=0,s2=0,s3=0, s4=0,s5=0,s6=0,s7=0;
            const unsigned short* matA = (warp < 2) ? sh_mem.kv_tc.Q : sh_mem.kv_tc.dO;
            const unsigned short* matB = (warp < 2) ? sh_mem.kv_tc.K : sh_mem.kv_tc.V;
            #pragma unroll
            for (int k = 0; k < 64; k += 16) {
                unsigned int qa0, qa1, qa2, qa3, kb0, kb1, kb2, kb3;
                ldmatrix_x4(qa0, qa1, qa2, qa3, smem_u32(&matA[swz64(r_a, k + c_a)]));
                ldmatrix_x4(kb0, kb1, kb2, kb3, smem_u32(&matB[swz64(col_base + r_b, k + c_b)]));
                mma_m16n8k16_bf16(s0,s1,s2,s3, qa0,qa1,qa2,qa3, kb0,kb1, s0,s1,s2,s3);
                mma_m16n8k16_bf16(s4,s5,s6,s7, qa0,qa1,qa2,qa3, kb2,kb3, s4,s5,s6,s7);
            }
            const int rowA = gid, rowB = gid + 8;
            const int col0 = col_base + 2 * t4;
            const int col2 = col_base + 8 + 2 * t4;
            if (warp < 2) {
                sh_mem.kv_tc.S[rowA][col0] = s0; sh_mem.kv_tc.S[rowA][col0 + 1] = s1;
                sh_mem.kv_tc.S[rowB][col0] = s2; sh_mem.kv_tc.S[rowB][col0 + 1] = s3;
                sh_mem.kv_tc.S[rowA][col2] = s4; sh_mem.kv_tc.S[rowA][col2 + 1] = s5;
                sh_mem.kv_tc.S[rowB][col2] = s6; sh_mem.kv_tc.S[rowB][col2 + 1] = s7;
            } else {
                sh_mem.kv_tc.dA[rowA][col0] = s0; sh_mem.kv_tc.dA[rowA][col0 + 1] = s1;
                sh_mem.kv_tc.dA[rowB][col0] = s2; sh_mem.kv_tc.dA[rowB][col0 + 1] = s3;
                sh_mem.kv_tc.dA[rowA][col2] = s4; sh_mem.kv_tc.dA[rowA][col2 + 1] = s5;
                sh_mem.kv_tc.dA[rowB][col2] = s6; sh_mem.kv_tc.dA[rowB][col2 + 1] = s7;
            }
        }
        __syncthreads();

        // 并行 Softmax / dS -> 打包 BF16 (swz32) + K<=4 零开销寄存器累加 d_alpha + 列活跃位图
        {
            const int ul = lane;
            unsigned int cm_warp = 0u;
            #pragma unroll
            for (int iter = 0; iter < 4; ++iter) {
                const int g = warp + iter * 4;
                if (g < MAX_G) {
                    const bool active = (g < g_cnt) && (ul < u_cnt) && (((sh_tile_mask[g] >> ul) & 1u) != 0u);
                    float P = 0.0f;
                    float ds = 0.0f;
                    if (active) {
                        const float dot = sh_mem.kv_tc.S[g][ul];
                        const float dv_dot = sh_mem.kv_tc.dA[g][ul];
                        P = ex2_fast_raw((scale * dot - sh_lse[g]) * LOG2E_RAW);
                        const float d_lgt = P * (dv_dot - sh_Dq[g]);
                        ds = scale * d_lgt;
                        if (lambda_route != 0.0f) {
                            const int sl_l = (int)sh_tile_slot[g][ul];
                            const float da_l = lambda_route * d_lgt;
                            if (K <= 4) {
                                if (iter == 0) {
                                    da_acc0[0] += (sl_l == 0) ? da_l : 0.0f;
                                    da_acc0[1] += (sl_l == 1) ? da_l : 0.0f;
                                    da_acc0[2] += (sl_l == 2) ? da_l : 0.0f;
                                    da_acc0[3] += (sl_l == 3) ? da_l : 0.0f;
                                } else if (iter == 1) {
                                    da_acc1[0] += (sl_l == 0) ? da_l : 0.0f;
                                    da_acc1[1] += (sl_l == 1) ? da_l : 0.0f;
                                    da_acc1[2] += (sl_l == 2) ? da_l : 0.0f;
                                    da_acc1[3] += (sl_l == 3) ? da_l : 0.0f;
                                } else if (iter == 2) {
                                    da_acc2[0] += (sl_l == 0) ? da_l : 0.0f;
                                    da_acc2[1] += (sl_l == 1) ? da_l : 0.0f;
                                    da_acc2[2] += (sl_l == 2) ? da_l : 0.0f;
                                    da_acc2[3] += (sl_l == 3) ? da_l : 0.0f;
                                } else {
                                    da_acc3[0] += (sl_l == 0) ? da_l : 0.0f;
                                    da_acc3[1] += (sl_l == 1) ? da_l : 0.0f;
                                    da_acc3[2] += (sl_l == 2) ? da_l : 0.0f;
                                    da_acc3[3] += (sl_l == 3) ? da_l : 0.0f;
                                }
                            } else {
                                atomicAdd(&sh_d_alpha_slot[g][sl_l], da_l);
                            }
                        }
                        cm_warp |= (1u << g);
                    }
                    sh_mem.kv_tc.P_bf16[swz32(g, ul)] = f32_to_bf16_bits(P);
                    sh_mem.kv_tc.dS_bf16[swz32(g, ul)] = f32_to_bf16_bits(ds);
                }
            }
            if (cm_warp != 0u && ul < u_cnt) {
                atomicOr(&sh_col_mask[ul], cm_warp);
            }
        }
        __syncthreads();

        // dQ += dS @ K ([16,32] @ [32,64], warp w -> cols [w*16 .. w*16+15])
        {
            const int n_off = warp * 16;
            #pragma unroll
            for (int k = 0; k < 32; k += 16) {
                unsigned int a0, a1, a2, a3, b0, b1, b2, b3;
                ldmatrix_x4(a0, a1, a2, a3, smem_u32(&sh_mem.kv_tc.dS_bf16[swz32(r_a, k + c_a)]));
                ldmatrix_x4_trans(b0, b1, b2, b3, smem_u32(&sh_mem.kv_tc.K[swz64(k + r_v, n_off + blk_v)]));
                mma_m16n8k16_bf16(dq0,dq1,dq2,dq3, a0,a1,a2,a3, b0,b1, dq0,dq1,dq2,dq3);
                mma_m16n8k16_bf16(dq4,dq5,dq6,dq7, a0,a1,a2,a3, b2,b3, dq4,dq5,dq6,dq7);
            }
        }

        // dK = dS^T @ Q & dV = P^T @ dO ([32,16] @ [16,64], 4 warps 2x2 分块: 16 rows x 32 cols = 16 acc regs)
        {
            const int m_off = (warp >> 1) * 16;
            const int n_off = (warp & 1) * 32;
            const int rowA = m_off + gid;
            const int rowB = m_off + gid + 8;
            const bool actA = (rowA < u_cnt) && (sh_col_mask[rowA] != 0u);
            const bool actB = (rowB < u_cnt) && (sh_col_mask[rowB] != 0u);
            const int c0 = n_off + 2 * t4;

            #pragma unroll
            for (int pass = 0; pass < 2; ++pass) {
                float acc0=0,acc1=0,acc2=0,acc3=0, acc4=0,acc5=0,acc6=0,acc7=0;
                float acc8=0,acc9=0,acc10=0,acc11=0, acc12=0,acc13=0,acc14=0,acc15=0;
                const unsigned short* matA = (pass == 0) ? sh_mem.kv_tc.dS_bf16 : sh_mem.kv_tc.P_bf16;
                const unsigned short* matB = (pass == 0) ? sh_mem.kv_tc.Q : sh_mem.kv_tc.dO;
                unsigned int a0, a1, a2, a3, b0, b1, b2, b3;
                ldmatrix_x4_trans(a0, a1, a2, a3, smem_u32(&matA[swz32(r_b, m_off + c_b)]));
                ldmatrix_x4_trans(b0, b1, b2, b3, smem_u32(&matB[swz64(r_v, n_off + 0 + blk_v)]));
                mma_m16n8k16_bf16(acc0,acc1,acc2,acc3, a0,a1,a2,a3, b0,b1, acc0,acc1,acc2,acc3);
                mma_m16n8k16_bf16(acc4,acc5,acc6,acc7, a0,a1,a2,a3, b2,b3, acc4,acc5,acc6,acc7);
                ldmatrix_x4_trans(b0, b1, b2, b3, smem_u32(&matB[swz64(r_v, n_off + 16 + blk_v)]));
                mma_m16n8k16_bf16(acc8,acc9,acc10,acc11, a0,a1,a2,a3, b0,b1, acc8,acc9,acc10,acc11);
                mma_m16n8k16_bf16(acc12,acc13,acc14,acc15, a0,a1,a2,a3, b2,b3, acc12,acc13,acc14,acc15);

                float* dst_acc = (pass == 0) ? dk_raw_acc : dv_raw_acc;
                if (actA) {
                    const int tokA = sh_union[u0 + rowA];
                    const long long offA = ((long long)b * T + tokA) * 64 + c0;
                    if (acc0 != 0.0f) atomicAdd(&dst_acc[offA + 0],  acc0);
                    if (acc1 != 0.0f) atomicAdd(&dst_acc[offA + 1],  acc1);
                    if (acc4 != 0.0f) atomicAdd(&dst_acc[offA + 8],  acc4);
                    if (acc5 != 0.0f) atomicAdd(&dst_acc[offA + 9],  acc5);
                    if (acc8 != 0.0f) atomicAdd(&dst_acc[offA + 16], acc8);
                    if (acc9 != 0.0f) atomicAdd(&dst_acc[offA + 17], acc9);
                    if (acc12 != 0.0f) atomicAdd(&dst_acc[offA + 24], acc12);
                    if (acc13 != 0.0f) atomicAdd(&dst_acc[offA + 25], acc13);
                }
                if (actB) {
                    const int tokB = sh_union[u0 + rowB];
                    const long long offB = ((long long)b * T + tokB) * 64 + c0;
                    if (acc2 != 0.0f) atomicAdd(&dst_acc[offB + 0],  acc2);
                    if (acc3 != 0.0f) atomicAdd(&dst_acc[offB + 1],  acc3);
                    if (acc6 != 0.0f) atomicAdd(&dst_acc[offB + 8],  acc6);
                    if (acc7 != 0.0f) atomicAdd(&dst_acc[offB + 9],  acc7);
                    if (acc10 != 0.0f) atomicAdd(&dst_acc[offB + 16], acc10);
                    if (acc11 != 0.0f) atomicAdd(&dst_acc[offB + 17], acc11);
                    if (acc14 != 0.0f) atomicAdd(&dst_acc[offB + 24], acc14);
                    if (acc15 != 0.0f) atomicAdd(&dst_acc[offB + 25], acc15);
                }
            }
        }
        __syncthreads();
    }

    // 循环外一次性 warp 归约 da_acc (K<=4) -> sh_d_alpha_slot
    if (lambda_route != 0.0f && K <= 4) {
        #pragma unroll
        for (int r = 0; r < 4; ++r) {
            if (r < K) {
                float v0 = warp_sum_32(da_acc0[r]);
                float v1 = warp_sum_32(da_acc1[r]);
                float v2 = warp_sum_32(da_acc2[r]);
                float v3 = warp_sum_32(da_acc3[r]);
                if (lane == 0) {
                    if (warp + 0 < g_cnt) sh_d_alpha_slot[warp + 0][r] = v0;
                    if (warp + 4 < g_cnt) sh_d_alpha_slot[warp + 4][r] = v1;
                    if (warp + 8 < g_cnt) sh_d_alpha_slot[warp + 8][r] = v2;
                    if (warp + 12 < g_cnt) sh_d_alpha_slot[warp + 12][r] = v3;
                }
            }
        }
        __syncthreads();
    }

    // 写出 dQ (packed bf16x2 stores)
    {
        const int n_off = warp * 16;
        const int c0 = n_off + 2 * t4;
        const int rowA = gid, rowB = gid + 8;
        if (rowA < g_cnt) {
            const long long bqhA = ((long long)b * T_q + iq_base + rowA) * H + h;
            const bool vA = (sh_qp[rowA] >= 0 && sh_qp[rowA] < T);
            unsigned int* dq_u = reinterpret_cast<unsigned int*>(dq_raw_out + bqhA * 64 + c0);
            dq_u[0] = vA ? pack_bf16x2(dq0, dq1) : 0u;
            dq_u[4] = vA ? pack_bf16x2(dq4, dq5) : 0u;
        }
        if (rowB < g_cnt) {
            const long long bqhB = ((long long)b * T_q + iq_base + rowB) * H + h;
            const bool vB = (sh_qp[rowB] >= 0 && sh_qp[rowB] < T);
            unsigned int* dq_u = reinterpret_cast<unsigned int*>(dq_raw_out + bqhB * 64 + c0);
            dq_u[0] = vB ? pack_bf16x2(dq2, dq3) : 0u;
            dq_u[4] = vB ? pack_bf16x2(dq6, dq7) : 0u;
        }
    }
    if (tid < g_cnt * K) {
        const int g = tid / K;
        const int r = tid - g * K;
        const long long bqh = ((long long)b * T_q + iq_base + g) * H + h;
        const bool valid = (sh_qp[g] >= 0 && sh_qp[g] < T);
        const long long top_off = bqh * K + r;
        const float al = top_slot_alpha[top_off];
        d_top_alpha_out[top_off] = (valid && al >= 1e-6f) ? (sh_d_alpha_slot[g][r] / al) : 0.0f;
    }
    if (g_cnt * K > 128) {
        for (int idx = tid + 128; idx < g_cnt * K; idx += 128) {
            const int g = idx / K;
            const int r = idx - g * K;
            const long long bqh = ((long long)b * T_q + iq_base + g) * H + h;
            const bool valid = (sh_qp[g] >= 0 && sh_qp[g] < T);
            const long long top_off = bqh * K + r;
            const float al = top_slot_alpha[top_off];
            d_top_alpha_out[top_off] = (valid && al >= 1e-6f) ? (sh_d_alpha_slot[g][r] / al) : 0.0f;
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

_SLOT_EXTRA_FUNC_NAMES = [
    "slot_scan_fwd_pass2_kernel",
    "slot_attn_fwd_bf16_tc_kernel",
    "slot_attn_bwd_q_bf16_tc_kernel",
    "slot_attn_bwd_kv_bf16_tc_kernel",
    "slot_zero_active_slots_kernel",
    "slot_scan_bwd_merge_kernel",
    "slot_scan_bwd_pass2_kernel",
]

_RAW_FUNC_NAMES = [
    "raw_mqa_fwd_kernel",
    "raw_mqa_bwd_kernel",
]

_RAW_EXTRA_FUNC_NAMES = [
    "raw_mqa_stats_finalize_kernel",
    "raw_mqa_fwd_bf16_tc_kernel",
    "raw_mqa_bwd_bf16_tc_kernel",
]

_PREP_CUDA_SOURCE = _COMMON_IO_HEADER + r"""
#define PREP_MAX_H 8
#define PREP_MAX_D 512
#define PREP_MAX_DH 128

static __device__ __forceinline__ long long load_id_any(const void* ptr, long long idx, int is_i64) {
    return is_i64
        ? reinterpret_cast<const long long*>(ptr)[idx]
        : (long long)reinterpret_cast<const int*>(ptr)[idx];
}

// Fused forward: boundary/forced_open + RMSNorm(x_kv) + [w_b; w_w] linear + on-the-fly cos_diff + eta_prev + s_raw + u_b + stats
extern "C" __global__ __launch_bounds__(128, 2) void slot_prepare_kv_gate_fwd_kernel(
    const void* __restrict__ x_kv,
    const void* __restrict__ k_in,
    const float* __restrict__ eta_tilde,
    const void* __restrict__ doc_id,
    const void* __restrict__ frame_id,
    const void* __restrict__ modality_id,
    const float* __restrict__ w_b,
    const float* __restrict__ w_eta0,
    const float* __restrict__ w_eta1,
    const float* __restrict__ w_s,
    const float* __restrict__ w_w,
    const float* __restrict__ w_w_bias,
    const float* __restrict__ bias_layer,
    const float* __restrict__ delta_b,
    float* __restrict__ u_b_out,
    float* __restrict__ w_raw_out,
    unsigned char* __restrict__ forced_open_out,
    float* __restrict__ s_raw_out,
    unsigned char* __restrict__ same_seg_out,
    int* __restrict__ stats_acc,
    int B,
    int T,
    int d,
    int H,
    int dh,
    int x_dtype,
    int k_dtype,
    int doc_i64,
    int frm_i64,
    int mod_i64,
    int enable_comp,
    int do_stats
) {
    __shared__ float sh_wb[PREP_MAX_H * PREP_MAX_D];
    __shared__ float sh_ww[PREP_MAX_H * PREP_MAX_D];
    __shared__ float sh_we0[PREP_MAX_H * PREP_MAX_H];
    __shared__ float sh_we1[PREP_MAX_H * PREP_MAX_H];
    __shared__ float sh_ws[PREP_MAX_H];
    __shared__ float sh_wwb[PREP_MAX_H];
    __shared__ float sh_db[PREP_MAX_H];
    __shared__ float sh_bias_l;
    __shared__ int sh_stats[PREP_MAX_H + 3];

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int hd = H * dh;
    const int h_d = H * d;
    const int hh = H * H;

    for (int i = tid; i < h_d; i += 128) {
        sh_wb[i] = w_b[i];
        sh_ww[i] = w_w[i];
    }
    for (int i = tid; i < hh; i += 128) {
        sh_we0[i] = w_eta0[i];
        sh_we1[i] = w_eta1[i];
    }
    if (tid < H) {
        sh_ws[tid] = w_s[tid];
        sh_wwb[tid] = w_w_bias[tid];
        sh_db[tid] = delta_b[tid];
    }
    if (tid == 0) sh_bias_l = bias_layer[0];
    if (tid < H + 3) sh_stats[tid] = 0;
    __syncthreads();

    const int total_bt = B * T;
    const int total_warps = gridDim.x * 4;
    const int warp_gid = blockIdx.x * 4 + warp;
    const float inv_d = 1.0f / (float)d;
    const float inv_sqrt_d = rsqrtf((float)d);
    const float bias_l = sh_bias_l;
    const int n_chunks_d = (d + 31) >> 5;

    for (int bt = warp_gid; bt < total_bt; bt += total_warps) {
        const int b = bt / T;
        const int t = bt - b * T;
        const long long b_row = (long long)b * T;

        bool sseg = false;
        if (t > 0) {
            const long long cur_i = b_row + t;
            const long long prv_i = cur_i - 1;
            sseg = (load_id_any(doc_id, cur_i, doc_i64) == load_id_any(doc_id, prv_i, doc_i64))
                && (load_id_any(frame_id, cur_i, frm_i64) == load_id_any(frame_id, prv_i, frm_i64))
                && (load_id_any(modality_id, cur_i, mod_i64) == load_id_any(modality_id, prv_i, mod_i64));
        }
        const unsigned char fo_val = (!enable_comp || !sseg) ? (unsigned char)1 : (unsigned char)0;
        if (lane == 0) {
            same_seg_out[bt] = sseg ? (unsigned char)1 : (unsigned char)0;
        }
        if (lane < H) {
            forced_open_out[(long long)bt * H + lane] = fo_val;
        }

        // Load x_kv once into registers and RMSNorm in FP32
        float xv[16];
        float sum_sq = 0.0f;
        const long long x_off = (long long)bt * d;
        #pragma unroll
        for (int c = 0; c < 16; ++c) {
            const int idx = (c << 5) + lane;
            if (c < n_chunks_d && idx < d) {
                const float val = load_elem(x_kv, x_off + idx, x_dtype);
                xv[c] = val;
                sum_sq += val * val;
            } else {
                xv[c] = 0.0f;
            }
        }
        sum_sq = warp_sum_32(sum_sq);
        const float inv_rms = rsqrtf(sum_sq * inv_d + 1e-6f);
        #pragma unroll
        for (int c = 0; c < 16; ++c) {
            xv[c] *= inv_rms;
        }

        // Preload eta[t] and eta[t-1] (only H <= 8 floats)
        const float eta_c = (lane < H) ? eta_tilde[(long long)bt * H + lane] : 0.0f;
        const float eta_p = (sseg && lane < H) ? eta_tilde[(long long)(bt - 1) * H + lane] : 0.0f;

        const long long k_cur_base = (long long)bt * hd;
        const long long k_prv_base = (long long)(bt - 1) * hd;

        for (int h = 0; h < H; ++h) {
            const int h_off = h * d;
            float dot_b = 0.0f;
            float dot_w = 0.0f;
            #pragma unroll
            for (int c = 0; c < 16; ++c) {
                const int idx = (c << 5) + lane;
                if (c < n_chunks_d && idx < d) {
                    const float xn = xv[c];
                    dot_b += xn * sh_wb[h_off + idx];
                    dot_w += xn * sh_ww[h_off + idx];
                }
            }
            dot_b = warp_sum_32(dot_b);
            dot_w = warp_sum_32(dot_w);

            float e_dot = 0.0f;
            if (lane < H) {
                const int wh = h * H + lane;
                e_dot = eta_c * sh_we0[wh] + (sseg ? (eta_p * sh_we1[wh]) : 0.0f);
            }
            e_dot = warp_sum_32(e_dot);

            float cos_diff = 0.0f;
            if (sseg) {
                float nk = 0.0f, np = 0.0f, kp = 0.0f;
                const long long kc = k_cur_base + h * dh;
                const long long kp_b = k_prv_base + h * dh;
                for (int i = lane; i < dh; i += 32) {
                    const float a = load_elem(k_in, kc + i, k_dtype);
                    const float pv = load_elem(k_in, kp_b + i, k_dtype);
                    nk += a * a;
                    np += pv * pv;
                    kp += a * pv;
                }
                nk = warp_sum_32(nk);
                np = warp_sum_32(np);
                kp = warp_sum_32(kp);
                const float inv_nc = 1.0f / fmaxf(sqrtf(nk), 1e-6f);
                const float inv_np = 1.0f / fmaxf(sqrtf(np), 1e-6f);
                cos_diff = 1.0f - kp * inv_nc * inv_np;
            }

            if (lane == 0) {
                const float s_r = dot_b * inv_sqrt_d + e_dot + sh_ws[h] * cos_diff + sh_db[h];
                const float th = tanhf(s_r * (1.0f / 6.0f));
                const float u_v = 6.0f * th + bias_l;
                const float w_v = dot_w + sh_wwb[h];
                const long long out_i = (long long)bt * H + h;
                s_raw_out[out_i] = s_r;
                u_b_out[out_i] = u_v;
                w_raw_out[out_i] = w_v;

                if (do_stats) {
                    if (sseg && enable_comp) {
                        if (h == 0) atomicAdd(&sh_stats[H], 1);
                        if (u_v >= 0.0f) atomicAdd(&sh_stats[h], 1);
                    }
                    if (fabsf(s_r) > 12.0f) atomicAdd(&sh_stats[H + 1], 1);
                    const float p_b = 1.0f / (1.0f + expf(-u_v));
                    if (p_b >= 0.4f && p_b <= 0.6f) atomicAdd(&sh_stats[H + 2], 1);
                }
            }
        }
    }

    if (do_stats) {
        __syncthreads();
        if (tid < H + 3) {
            const int v = sh_stats[tid];
            if (v != 0) atomicAdd(&stats_acc[tid], v);
        }
    }
}

extern "C" __global__ void slot_prepare_stats_finalize_kernel(
    const int* __restrict__ stats_acc,
    float* __restrict__ step_nonforced_cnt,
    float* __restrict__ step_nonforced_hard,
    float* __restrict__ last_tanh_sat_frac,
    float* __restrict__ last_ambig_frac,
    int H,
    long long total_bth,
    int upd_step,
    int upd_last
) {
    if (blockIdx.x != 0) return;
    const int lane = threadIdx.x;
    if (upd_step) {
        if (lane == 0 && step_nonforced_cnt != nullptr) {
            step_nonforced_cnt[0] += (float)stats_acc[H];
        }
        if (lane < H && step_nonforced_hard != nullptr) {
            step_nonforced_hard[lane] += (float)stats_acc[lane];
        }
    }
    if (upd_last && lane == 0 && total_bth > 0) {
        const float inv_tot = 1.0f / (float)total_bth;
        if (last_tanh_sat_frac != nullptr) {
            last_tanh_sat_frac[0] = (float)stats_acc[H + 1] * inv_tot;
        }
        if (last_ambig_frac != nullptr) {
            last_ambig_frac[0] = (float)stats_acc[H + 2] * inv_tot;
        }
    }
}

// Fused backward for x_kv, w_b, w_w, w_w_bias, w_eta0, w_eta1, eta_tilde, bias_layer, delta_b
// Zero-SMEM-atomic design: 128 threads cooperate on 1 token at a time (4 elems/thread),
// keeping d_w_b/d_w_w accumulators purely in registers -> 4 blocks/SM on sm_89 & sm_120!
extern "C" __global__ __launch_bounds__(128, 4) void slot_prepare_kv_gate_bwd_x_kernel(
    const void* __restrict__ x_kv,
    const float* __restrict__ eta_tilde,
    const float* __restrict__ w_b,
    const float* __restrict__ w_eta0,
    const float* __restrict__ w_eta1,
    const float* __restrict__ w_w,
    const float* __restrict__ s_raw_in,
    const unsigned char* __restrict__ same_seg_in,
    const float* __restrict__ grad_u_b,
    const float* __restrict__ grad_w_raw,
    void* __restrict__ d_x_kv,
    float* __restrict__ d_eta_tilde,
    float* __restrict__ d_w_b,
    float* __restrict__ d_w_eta0,
    float* __restrict__ d_w_eta1,
    float* __restrict__ d_w_w,
    float* __restrict__ d_w_w_bias,
    float* __restrict__ d_bias_layer,
    float* __restrict__ d_delta_b,
    int B,
    int T,
    int d,
    int H,
    int x_dtype,
    int has_gu,
    int has_gw,
    int req_mask
) {
    // req_mask: bit0=dx, bit1=deta, bit2=dwb, bit3=dwe0, bit4=dwe1, bit5=dww, bit6=dwwb, bit7=dbias, bit8=ddelta, bit9=detach_gate_in
    __shared__ float sh_dsr[PREP_MAX_H];
    __shared__ float sh_gw[PREP_MAX_H];
    __shared__ float sh_dwe0[PREP_MAX_H * PREP_MAX_H];
    __shared__ float sh_dwe1[PREP_MAX_H * PREP_MAX_H];
    __shared__ float sh_dwwb[PREP_MAX_H];
    __shared__ float sh_dbl[PREP_MAX_H];
    __shared__ float sh_ddb[PREP_MAX_H];
    __shared__ float sh_we0[PREP_MAX_H * PREP_MAX_H];
    __shared__ float sh_we1[PREP_MAX_H * PREP_MAX_H];
    __shared__ float sh_wred[4];

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int hh = H * H;
    const bool need_dx = (req_mask & 1) != 0;
    const bool need_deta = (req_mask & 2) != 0;
    const bool need_dwb = (req_mask & 4) != 0;
    const bool need_dwe0 = (req_mask & 8) != 0;
    const bool need_dwe1 = (req_mask & 16) != 0;
    const bool need_dww = (req_mask & 32) != 0;
    const bool need_dwwb = (req_mask & 64) != 0;
    const bool need_dbias = (req_mask & 128) != 0;
    const bool need_ddelta = (req_mask & 256) != 0;
    const bool detach_gate_in = (req_mask & 512) != 0;

    for (int i = tid; i < hh; i += 128) {
        sh_dwe0[i] = 0.0f;
        sh_dwe1[i] = 0.0f;
        sh_we0[i] = w_eta0[i];
        sh_we1[i] = w_eta1[i];
    }
    if (tid < H) {
        sh_dwwb[tid] = 0.0f;
        sh_dbl[tid] = 0.0f;
        sh_ddb[tid] = 0.0f;
    }
    __syncthreads();

    float dwb_r[4][PREP_MAX_H];
    float dww_r[4][PREP_MAX_H];
    #pragma unroll
    for (int c = 0; c < 4; ++c) {
        #pragma unroll
        for (int h = 0; h < PREP_MAX_H; ++h) {
            dwb_r[c][h] = 0.0f;
            dww_r[c][h] = 0.0f;
        }
    }

    const int total_bt = B * T;
    const float inv_d = 1.0f / (float)d;
    const float inv_sqrt_d = rsqrtf((float)d);
    const bool do_x_work = (need_dx || need_dwb || need_dww);

    for (int bt = blockIdx.x; bt < total_bt; bt += gridDim.x) {
        const int b = bt / T;
        const int t = bt - b * T;
        const bool sseg = (same_seg_in[bt] != 0);
        const bool nxt_sseg = (t + 1 < T) && (same_seg_in[bt + 1] != 0);
        const long long h_base = (long long)bt * H;

        // Per-head scalar grads + eta grads on tid < H
        if (tid < H) {
            float dsr_v = 0.0f;
            float gw_v = 0.0f;
            if (has_gu) {
                const float gu_v = grad_u_b[h_base + tid];
                const float th = tanhf(s_raw_in[h_base + tid] * (1.0f / 6.0f));
                dsr_v = gu_v * (1.0f - th * th);
                if (need_dbias) sh_dbl[tid] += gu_v;
                if (need_ddelta) sh_ddb[tid] += dsr_v;
            }
            if (has_gw) {
                gw_v = grad_w_raw[h_base + tid];
                if (need_dwwb) sh_dwwb[tid] += gw_v;
            }
            sh_dsr[tid] = dsr_v;
            sh_gw[tid] = gw_v;
        }

        float xv[4];
        float sum_sq = 0.0f;
        const long long x_off = (long long)bt * d;
        if (do_x_work) {
            #pragma unroll
            for (int c = 0; c < 4; ++c) {
                const int idx = (c << 7) + tid;
                if (idx < d) {
                    const float val = load_elem(x_kv, x_off + idx, x_dtype);
                    xv[c] = val;
                    sum_sq += val * val;
                } else {
                    xv[c] = 0.0f;
                }
            }
            sum_sq = warp_sum_32(sum_sq);
            if (lane == 0) sh_wred[warp] = sum_sq;
        }
        __syncthreads();

        if (tid < H) {
            if ((need_dwe0 || need_dwe1) && has_gu) {
                const float eta_c = eta_tilde[h_base + tid];
                const float eta_p = sseg ? eta_tilde[h_base - H + tid] : 0.0f;
                for (int h = 0; h < H; ++h) {
                    const float dsr_h = sh_dsr[h];
                    if (need_dwe0) sh_dwe0[h * H + tid] += dsr_h * eta_c;
                    if (need_dwe1 && sseg) sh_dwe1[h * H + tid] += dsr_h * eta_p;
                }
            }
            if (need_deta) {
                float de = 0.0f;
                if (has_gu) {
                    for (int h = 0; h < H; ++h) {
                        de += sh_dsr[h] * sh_we0[h * H + tid];
                        if (nxt_sseg) {
                            const float th_n = tanhf(s_raw_in[h_base + H + h] * (1.0f / 6.0f));
                            const float dsr_nh = grad_u_b[h_base + H + h] * (1.0f - th_n * th_n);
                            de += dsr_nh * sh_we1[h * H + tid];
                        }
                    }
                }
                d_eta_tilde[h_base + tid] = de;
            }
        }

        if (do_x_work) {
            const float tot_sq = sh_wred[0] + sh_wred[1] + sh_wred[2] + sh_wred[3];
            const float inv_rms = rsqrtf(tot_sq * inv_d + 1e-6f);
            float dxn[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            #pragma unroll
            for (int c = 0; c < 4; ++c) xv[c] *= inv_rms;

            #pragma unroll
            for (int h = 0; h < PREP_MAX_H; ++h) {
                if (h < H) {
                    const float dsr_h = sh_dsr[h];
                    const float gw_h = sh_gw[h];
                    const int h_off = h * d;
                    #pragma unroll
                    for (int c = 0; c < 4; ++c) {
                        const int idx = (c << 7) + tid;
                        if (idx < d) {
                            const float xn = xv[c];
                            if (need_dwb && has_gu) dwb_r[c][h] += (dsr_h * inv_sqrt_d) * xn;
                            if (need_dww && has_gw) dww_r[c][h] += gw_h * xn;
                            if (need_dx) {
                                float acc = 0.0f;
                                if (has_gu && !detach_gate_in) acc += (dsr_h * inv_sqrt_d) * __ldg(&w_b[h_off + idx]);
                                if (has_gw) acc += gw_h * __ldg(&w_w[h_off + idx]);
                                dxn[c] += acc;
                            }
                        }
                    }
                }
            }

            if (need_dx) {
                float dot_xy = dxn[0] * xv[0] + dxn[1] * xv[1] + dxn[2] * xv[2] + dxn[3] * xv[3];
                dot_xy = warp_sum_32(dot_xy);
                if (lane == 0) sh_wred[warp] = dot_xy;
                __syncthreads();
                const float tot_dot = (sh_wred[0] + sh_wred[1] + sh_wred[2] + sh_wred[3]) * inv_d;
                #pragma unroll
                for (int c = 0; c < 4; ++c) {
                    const int idx = (c << 7) + tid;
                    if (idx < d) {
                        store_elem(d_x_kv, x_off + idx, inv_rms * (dxn[c] - xv[c] * tot_dot), x_dtype);
                    }
                }
            }
        }
        __syncthreads();
    }

    if (need_dwb) {
        #pragma unroll
        for (int h = 0; h < PREP_MAX_H; ++h) {
            if (h < H) {
                const int h_off = h * d;
                #pragma unroll
                for (int c = 0; c < 4; ++c) {
                    const int idx = (c << 7) + tid;
                    if (idx < d && dwb_r[c][h] != 0.0f) atomicAdd(&d_w_b[h_off + idx], dwb_r[c][h]);
                }
            }
        }
    }
    if (need_dww) {
        #pragma unroll
        for (int h = 0; h < PREP_MAX_H; ++h) {
            if (h < H) {
                const int h_off = h * d;
                #pragma unroll
                for (int c = 0; c < 4; ++c) {
                    const int idx = (c << 7) + tid;
                    if (idx < d && dww_r[c][h] != 0.0f) atomicAdd(&d_w_w[h_off + idx], dww_r[c][h]);
                }
            }
        }
    }
    if (need_dwe0) {
        for (int i = tid; i < hh; i += 128) {
            const float v = sh_dwe0[i];
            if (v != 0.0f) atomicAdd(&d_w_eta0[i], v);
        }
    }
    if (need_dwe1) {
        for (int i = tid; i < hh; i += 128) {
            const float v = sh_dwe1[i];
            if (v != 0.0f) atomicAdd(&d_w_eta1[i], v);
        }
    }
    if (need_dwwb && tid < H) {
        const float v = sh_dwwb[tid];
        if (v != 0.0f) atomicAdd(&d_w_w_bias[tid], v);
    }
    if (need_ddelta && tid < H) {
        const float v = sh_ddb[tid];
        if (v != 0.0f) atomicAdd(&d_delta_b[tid], v);
    }
    if (need_dbias && tid == 0) {
        float s = 0.0f;
        for (int h = 0; h < H; ++h) s += sh_dbl[h];
        if (s != 0.0f) atomicAdd(&d_bias_layer[0], s);
    }
}

// Fused backward for k and w_s (on-the-fly normalization derivative, zero k_unit/k_prev alloc!)
extern "C" __global__ __launch_bounds__(128, 4) void slot_prepare_kv_gate_bwd_k_kernel(
    const void* __restrict__ k_in,
    const float* __restrict__ w_s,
    const float* __restrict__ s_raw_in,
    const unsigned char* __restrict__ same_seg_in,
    const float* __restrict__ grad_u_b,
    void* __restrict__ d_k_out,
    float* __restrict__ d_w_s,
    int B,
    int T,
    int H,
    int dh,
    int k_dtype,
    int need_dk,
    int need_dws
) {
    __shared__ float sh_dws[PREP_MAX_H];
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    if (tid < H) sh_dws[tid] = 0.0f;
    __syncthreads();

    const int hd = H * dh;
    const int total_bt = B * T;
    const int total_warps = gridDim.x * 4;
    const int warp_gid = blockIdx.x * 4 + warp;
    const int n_chunks_dh = (dh + 31) >> 5;

    for (int bt = warp_gid; bt < total_bt; bt += total_warps) {
        const int b = bt / T;
        const int t = bt - b * T;
        const bool sseg = (same_seg_in[bt] != 0);
        const bool nxt_sseg = (t + 1 < T) && (same_seg_in[bt + 1] != 0);
        const long long h_base = (long long)bt * H;
        const long long k_cur_base = (long long)bt * hd;
        const long long k_prv_base = (long long)(bt - 1) * hd;
        const long long k_nxt_base = (long long)(bt + 1) * hd;

        for (int h = 0; h < H; ++h) {
            const float ws_h = w_s[h];
            float dsr_c = 0.0f, dsr_n = 0.0f;
            if (sseg) {
                const float th = tanhf(s_raw_in[h_base + h] * (1.0f / 6.0f));
                dsr_c = grad_u_b[h_base + h] * (1.0f - th * th);
            }
            if (nxt_sseg) {
                const float th_n = tanhf(s_raw_in[h_base + H + h] * (1.0f / 6.0f));
                dsr_n = grad_u_b[h_base + H + h] * (1.0f - th_n * th_n);
            }

            const long long kh_c = k_cur_base + h * dh;
            float kc[4], uc[4], du[4];
            float nk = 0.0f;
            #pragma unroll
            for (int c = 0; c < 4; ++c) {
                const int idx = (c << 5) + lane;
                du[c] = 0.0f;
                if (c < n_chunks_dh && idx < dh) {
                    const float v = load_elem(k_in, kh_c + idx, k_dtype);
                    kc[c] = v;
                    nk += v * v;
                } else {
                    kc[c] = 0.0f;
                }
            }
            nk = sqrtf(warp_sum_32(nk));
            const float norm_safe = fmaxf(nk, 1e-6f);
            const float inv_n = 1.0f / norm_safe;
            #pragma unroll
            for (int c = 0; c < 4; ++c) uc[c] = kc[c] * inv_n;

            if (sseg) {
                const long long kh_p = k_prv_base + h * dh;
                float kp[4];
                float np = 0.0f;
                #pragma unroll
                for (int c = 0; c < 4; ++c) {
                    const int idx = (c << 5) + lane;
                    if (c < n_chunks_dh && idx < dh) {
                        const float v = load_elem(k_in, kh_p + idx, k_dtype);
                        kp[c] = v;
                        np += v * v;
                    } else {
                        kp[c] = 0.0f;
                    }
                }
                const float inv_np = 1.0f / fmaxf(sqrtf(warp_sum_32(np)), 1e-6f);
                float dot_cp = 0.0f;
                const float dcos_c = dsr_c * ws_h;
                #pragma unroll
                for (int c = 0; c < 4; ++c) {
                    const float up = kp[c] * inv_np;
                    dot_cp += uc[c] * up;
                    du[c] -= dcos_c * up;
                }
                dot_cp = warp_sum_32(dot_cp);
                if (need_dws && lane == 0) {
                    atomicAdd(&sh_dws[h], dsr_c * (1.0f - dot_cp));
                }
            }
            if (nxt_sseg && need_dk) {
                const long long kh_n = k_nxt_base + h * dh;
                float kn[4];
                float nn = 0.0f;
                #pragma unroll
                for (int c = 0; c < 4; ++c) {
                    const int idx = (c << 5) + lane;
                    if (c < n_chunks_dh && idx < dh) {
                        const float v = load_elem(k_in, kh_n + idx, k_dtype);
                        kn[c] = v;
                        nn += v * v;
                    } else {
                        kn[c] = 0.0f;
                    }
                }
                const float inv_nn = 1.0f / fmaxf(sqrtf(warp_sum_32(nn)), 1e-6f);
                const float dcos_n = dsr_n * ws_h;
                #pragma unroll
                for (int c = 0; c < 4; ++c) {
                    du[c] -= dcos_n * (kn[c] * inv_nn);
                }
            }
            if (need_dk) {
                const bool small_n = (nk <= 1e-6f);
                float proj = 0.0f;
                if (!small_n) {
                    #pragma unroll
                    for (int c = 0; c < 4; ++c) proj += du[c] * uc[c];
                    proj = warp_sum_32(proj);
                }
                #pragma unroll
                for (int c = 0; c < 4; ++c) {
                    const int idx = (c << 5) + lane;
                    if (c < n_chunks_dh && idx < dh) {
                        const float dk_v = small_n ? (du[c] * inv_n) : ((du[c] - uc[c] * proj) * inv_n);
                        store_elem(d_k_out, kh_c + idx, dk_v, k_dtype);
                    }
                }
            }
        }
    }

    if (need_dws) {
        __syncthreads();
        if (tid < H) {
            const float v = sh_dws[tid];
            if (v != 0.0f) atomicAdd(&d_w_s[tid], v);
        }
    }
}
"""

_PREP_FUNC_NAMES = [
    "slot_prepare_kv_gate_fwd_kernel",
    "slot_prepare_stats_finalize_kernel",
    "slot_prepare_kv_gate_bwd_x_kernel",
    "slot_prepare_kv_gate_bwd_k_kernel",
]

_PREP_KERNEL_CACHE: dict[tuple[int, int], dict[str, Any]] = {}


def _get_prep_kernels(sm_major: int, sm_minor: int) -> dict[str, Any]:
    key = (sm_major, sm_minor)
    cached = _PREP_KERNEL_CACHE.get(key)
    if cached is not None:
        return cached

    flags = ["--use_fast_math"]
    raw_bin, bin_kind, cache_hit = _compile_with_cache(_PREP_CUDA_SOURCE, sm_major, sm_minor, flags, tag="slot_prep")
    _ensure_thread_ctx()

    cu = _CU_LIB
    mod = ctypes.c_void_p()
    bin_buf = (ctypes.c_ubyte * len(raw_bin)).from_buffer_copy(raw_bin)
    rc = cu.cuModuleLoadData(ctypes.byref(mod), ctypes.cast(bin_buf, ctypes.c_void_p))
    if rc != 0:
        raise RuntimeError(f"cuModuleLoadData (slot_prep/{bin_kind}) 失败：{rc}")

    funcs: dict[str, ctypes.c_void_p] = {}
    meta: dict[str, dict[str, int]] = {}
    for name in _PREP_FUNC_NAMES:
        fn = ctypes.c_void_p()
        rc = cu.cuModuleGetFunction(ctypes.byref(fn), mod, name.encode("utf-8"))
        if rc != 0:
            cu.cuModuleUnload(mod)
            raise RuntimeError(f"cuModuleGetFunction (slot_prep/{name}) 失败：{rc}")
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
    _PREP_KERNEL_CACHE[key] = entry
    return entry


def _get_slot_kernels(head_dim: int, sm_major: int, sm_minor: int, top_k: int = 4) -> dict[str, Any]:
    if head_dim not in (64, 128):
        raise ValueError(f"slot_mha NVRTC 仅支持 head_dim in (64, 128)，得到 {head_dim}")
    key = (head_dim, sm_major, sm_minor) if top_k == 4 else (head_dim * 1000 + top_k, sm_major, sm_minor)
    cached = _SLOT_KERNEL_CACHE.get(key)
    if cached is not None:
        return cached

    flags = [f"-DHEAD_DIM={head_dim}", f"-DTOP_K={top_k}", "--use_fast_math"]
    raw_bin, bin_kind, cache_hit = _compile_with_cache(_SLOT_CUDA_SOURCE, sm_major, sm_minor, flags, tag="slot_mha_v4")
    _ensure_thread_ctx()

    cu = _CU_LIB
    mod = ctypes.c_void_p()
    bin_buf = (ctypes.c_ubyte * len(raw_bin)).from_buffer_copy(raw_bin)
    rc = cu.cuModuleLoadData(ctypes.byref(mod), ctypes.cast(bin_buf, ctypes.c_void_p))
    if rc != 0:
        raise RuntimeError(f"cuModuleLoadData (slot_mha/{bin_kind}) 失败：{rc}")

    funcs: dict[str, ctypes.c_void_p] = {}
    meta: dict[str, dict[str, int]] = {}
    extra_meta: dict[str, dict[str, int]] = {}
    for name in _SLOT_FUNC_NAMES + _SLOT_EXTRA_FUNC_NAMES:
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

        m_entry = {
            "local_spill_bytes": _attr(CU_FUNC_ATTRIBUTE_LOCAL_SIZE_BYTES),
            "regs": _attr(CU_FUNC_ATTRIBUTE_NUM_REGS),
            "shared_bytes": _attr(CU_FUNC_ATTRIBUTE_SHARED_SIZE_BYTES),
        }
        if name in _SLOT_FUNC_NAMES:
            meta[name] = m_entry
        else:
            extra_meta[name] = m_entry

    sm_count = int(torch.cuda.get_device_properties(torch.cuda.current_device()).multi_processor_count)
    entry = {
        "module": mod,
        "funcs": funcs,
        "meta": meta,
        "extra_meta": extra_meta,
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
    raw_bin, bin_kind, cache_hit = _compile_with_cache(_RAW_MQA_CUDA_SOURCE, sm_major, sm_minor, flags, tag="raw_mqa_v4")
    _ensure_thread_ctx()

    cu = _CU_LIB
    mod = ctypes.c_void_p()
    bin_buf = (ctypes.c_ubyte * len(raw_bin)).from_buffer_copy(raw_bin)
    rc = cu.cuModuleLoadData(ctypes.byref(mod), ctypes.cast(bin_buf, ctypes.c_void_p))
    if rc != 0:
        raise RuntimeError(f"cuModuleLoadData (raw_mqa/{bin_kind}) 失败：{rc}")

    funcs: dict[str, ctypes.c_void_p] = {}
    meta: dict[str, dict[str, int]] = {}
    extra_meta: dict[str, dict[str, int]] = {}
    for name in _RAW_FUNC_NAMES + _RAW_EXTRA_FUNC_NAMES:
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

        m_entry = {
            "local_spill_bytes": _attr(CU_FUNC_ATTRIBUTE_LOCAL_SIZE_BYTES),
            "regs": _attr(CU_FUNC_ATTRIBUTE_NUM_REGS),
            "shared_bytes": _attr(CU_FUNC_ATTRIBUTE_SHARED_SIZE_BYTES),
        }
        if name in _RAW_FUNC_NAMES:
            meta[name] = m_entry
        else:
            extra_meta[name] = m_entry

    entry = {
        "module": mod,
        "funcs": funcs,
        "meta": meta,
        "extra_meta": extra_meta,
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
    extra_kernels: dict[str, dict[str, int]] = {}
    logs: list[str] = []
    bin_kind = "cubin"
    max_spill = 0
    max_regs = 0

    for dh in (64, 128):
        flags = [f"-DHEAD_DIM={dh}", "-DTOP_K=4", "--use_fast_math"]
        raw, kind, _hit, log_text = _compile_source_offline(
            _SLOT_CUDA_SOURCE, maj, min_, flags, tag="slot_mha_v4", prefer_cubin=True, use_cache=True,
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
        for kname in _SLOT_EXTRA_FUNC_NAMES:
            if kname in elf:
                m = elf[kname]
                extra_kernels[f"dh{dh}_{kname}"] = m
                max_spill = max(max_spill, int(m.get("local_spill_bytes", 0)))
                max_regs = max(max_regs, int(m.get("regs", 0)))

    raw_mqa, kind_mqa, _hit_mqa, log_mqa = _compile_source_offline(
        _RAW_MQA_CUDA_SOURCE, maj, min_, ["--use_fast_math"], tag="raw_mqa_v4", prefer_cubin=True, use_cache=True,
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
    for kname in _RAW_EXTRA_FUNC_NAMES:
        if kname in elf_mqa:
            m = elf_mqa[kname]
            extra_kernels[kname] = m
            max_spill = max(max_spill, int(m.get("local_spill_bytes", 0)))
            max_regs = max(max_regs, int(m.get("regs", 0)))

    raw_prep, kind_prep, _hit_prep, log_prep = _compile_source_offline(
        _PREP_CUDA_SOURCE, maj, min_, ["--use_fast_math"], tag="slot_prep", prefer_cubin=True, use_cache=True,
    )
    if kind_prep != "cubin":
        bin_kind = kind_prep
    if log_prep:
        logs.append(f"[slot_prep] {log_prep}")
    elf_prep = _parse_cubin_elf_metrics(raw_prep) if kind_prep == "cubin" else {}
    for kname in _PREP_FUNC_NAMES:
        if kname in elf_prep:
            m = elf_prep[kname]
            extra_kernels[kname] = m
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
        "extra_kernels": extra_kernels,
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
        for _kname, m in info.get("extra_meta", {}).items():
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
                weff = w_sig[b, t, h]  # v0.4.0 decoupled pure w_eff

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
                doc_st = qp
                while doc_st > 0 and d_row[doc_st - 1] == qd: doc_st -= 1
                n_vis = max(1, qp - doc_st + 1)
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

                # Top-K 选槽（保持对 alpha_vis 的梯度连接，统一 softplus(eb0 + eb1 * disp)）
                scored = []
                for idx_c, (cst, cln, cdp) in enumerate(cand_meta):
                    if cln >= 2:
                        mult_val = float(torch.nn.functional.softplus(eb0[h] + eb1[h] * cdp).detach().item())
                        sc_val = float(alpha_vis[idx_c].detach().item()) * mult_val / float(max(1, cln))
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
        n_chunks = max(1, (T + 63) // 64)
        is_bf16 = (dtype_code == 1)
        if is_bf16:
            q_tile_bf16 = 64
            n_q_blks = max(1, (T_q + q_tile_bf16 - 1) // q_tile_bf16)
        else:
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
        slot_ends = torch.empty((S_cap,), dtype=torch.int32, device=device)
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
        if is_bf16:
            K_slot_bf16 = torch.empty((S_cap, dh), dtype=torch.bfloat16, device=device)
            V_slot_bf16 = torch.empty((S_cap, dh), dtype=torch.bfloat16, device=device)
            k_bf16_ptr = int(K_slot_bf16.data_ptr())
            v_bf16_ptr = int(V_slot_bf16.data_ptr())
        else:
            K_slot_bf16 = torch.empty(0, dtype=torch.bfloat16, device=device)
            V_slot_bf16 = torch.empty(0, dtype=torch.bfloat16, device=device)
            k_bf16_ptr = 0
            v_bf16_ptr = 0
        M_slot = torch.empty((S_cap,), dtype=torch.float32, device=device)
        log_M_slot = torch.empty((S_cap,), dtype=torch.float32, device=device)
        slot_docs = torch.empty((S_cap,), dtype=torch.int32, device=device)
        slot_frames = torch.empty((S_cap,), dtype=torch.int32, device=device)
        bh_flags = torch.empty((BH,), dtype=torch.int32, device=device)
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

            chunk_meta = torch.empty((BH, n_chunks, 12), dtype=torch.int32, device=device)
            chunk_age_in = torch.empty((BH, n_chunks), dtype=torch.int32, device=device)
            chunk_slots_before = torch.empty((BH, n_chunks), dtype=torch.int32, device=device)
            raw_n_closed = torch.empty((BH,), dtype=torch.int32, device=device)
            head_hard_cnt = torch.empty((BH,), dtype=torch.float32, device=device)
            head_nonf_cnt = torch.empty((BH,), dtype=torch.float32, device=device)
            sorted_bh_list = torch.empty((BH,), dtype=torch.int32, device=device)
            worklist_cursor = torch.empty((1,), dtype=torch.int32, device=device)
            bh_has_ovf_neg = torch.empty((BH,), dtype=torch.int32, device=device)

            grid_chunks = (BH * n_chunks + 3) // 4

            # 1a. slot_count_heads_kernel (并行分块)
            u64[0].value = ub_f.data_ptr()
            u64[1].value = fo_u8.data_ptr()
            u64[2].value = ro_u8.data_ptr()
            u64[3].value = doc_i.data_ptr()
            u64[4].value = frm_i.data_ptr()
            u64[5].value = chunk_meta.data_ptr()
            i32[0].value = B
            i32[1].value = T
            i32[2].value = H
            i32[3].value = int(m_max)
            i32[4].value = n_chunks
            for i in range(6):
                pa[i] = sc.u64_addr[i]
            for j in range(5):
                pa[6 + j] = sc.i32_addr[j]
            _launch_raw(funcs["slot_count_heads_kernel"], grid_chunks, 1, 1, 128, 1, 1, stream_ptr, pa)

            # 1b. slot_plan_arena_kernel
            u64[0].value = chunk_meta.data_ptr()
            u64[1].value = chunk_age_in.data_ptr()
            u64[2].value = chunk_slots_before.data_ptr()
            u64[3].value = bh_flags.data_ptr()
            u64[4].value = raw_n_closed.data_ptr()
            u64[5].value = head_hard_cnt.data_ptr()
            u64[6].value = head_nonf_cnt.data_ptr()
            u64[7].value = head_offs.data_ptr()
            u64[8].value = cap_bh.data_ptr()
            u64[9].value = overflow_count.data_ptr()
            u64[10].value = hard_rate_layer.data_ptr()
            u64[11].value = hard_rate_per_head.data_ptr()
            u64[12].value = slot_starts.data_ptr()
            u64[13].value = slot_lens.data_ptr()
            u64[14].value = slot_ends.data_ptr()
            u64[15].value = slot_disp.data_ptr()
            u64[16].value = log_M_slot.data_ptr()
            u64[17].value = sorted_bh_list.data_ptr()
            u64[18].value = worklist_cursor.data_ptr()
            u64[19].value = bh_has_ovf_neg.data_ptr()
            i32[0].value = B
            i32[1].value = H
            i32[2].value = S_cap
            i32[3].value = int(m_max)
            i32[4].value = n_chunks
            for i in range(20):
                pa[i] = sc.u64_addr[i]
            for j in range(5):
                pa[20 + j] = sc.i32_addr[j]
            _launch_raw(funcs["slot_plan_arena_kernel"], 1, 1, 1, 128, 1, 1, stream_ptr, pa)

            # 1c. slot_scan_compact_fwd_kernel (Pass 1)
            if n_chunks > 1:
                chunk_pref_buf = torch.empty((BH, n_chunks, 2 * dh + 8), dtype=torch.float32, device=device)
                chunk_out_buf = torch.empty((BH, n_chunks, 2 * dh + 8), dtype=torch.float32, device=device)
                pref_ptr = int(chunk_pref_buf.data_ptr())
                cout_ptr = int(chunk_out_buf.data_ptr())
            else:
                chunk_pref_buf = torch.empty(0, dtype=torch.float32, device=device)
                chunk_out_buf = torch.empty(0, dtype=torch.float32, device=device)
                pref_ptr = 0
                cout_ptr = 0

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
            u64[10].value = chunk_age_in.data_ptr()
            u64[11].value = chunk_slots_before.data_ptr()
            u64[12].value = K_slot.data_ptr()
            u64[13].value = V_slot.data_ptr()
            u64[14].value = k_bf16_ptr
            u64[15].value = v_bf16_ptr
            u64[16].value = M_slot.data_ptr()
            u64[17].value = log_M_slot.data_ptr()
            u64[18].value = slot_starts.data_ptr()
            u64[19].value = slot_lens.data_ptr()
            u64[20].value = slot_ends.data_ptr()
            u64[21].value = slot_disp.data_ptr()
            u64[22].value = slot_docs.data_ptr()
            u64[23].value = slot_frames.data_ptr()
            u64[24].value = Tail_ckpt.data_ptr()
            u64[25].value = pref_ptr
            u64[26].value = cout_ptr
            u64[27].value = b_flags.data_ptr()
            u64[28].value = w_eff_buf.data_ptr()
            u64[29].value = w_sig_buf.data_ptr()
            u64[30].value = p_b_buf.data_ptr()
            i32[0].value = B
            i32[1].value = T
            i32[2].value = H
            i32[3].value = int(m_max)
            i32[4].value = n_ckpt
            i32[5].value = n_chunks
            i32[6].value = dtype_code
            for i in range(31):
                pa[i] = sc.u64_addr[i]
            for j in range(7):
                pa[31 + j] = sc.i32_addr[j]
            _launch_raw(funcs["slot_scan_compact_fwd_kernel"], grid_chunks, 1, 1, 128, 1, 1, stream_ptr, pa)

            # 1d. slot_scan_fwd_pass2_kernel (仅 n_chunks > 1 启动)
            if n_chunks > 1:
                u64[0].value = k_c.data_ptr()
                u64[1].value = v_c.data_ptr()
                u64[2].value = doc_i.data_ptr()
                u64[3].value = frm_i.data_ptr()
                u64[4].value = cap_bh.data_ptr()
                u64[5].value = chunk_age_in.data_ptr()
                u64[6].value = chunk_slots_before.data_ptr()
                u64[7].value = b_flags.data_ptr()
                u64[8].value = w_eff_buf.data_ptr()
                u64[9].value = w_sig_buf.data_ptr()
                u64[10].value = pref_ptr
                u64[11].value = cout_ptr
                u64[12].value = K_slot.data_ptr()
                u64[13].value = V_slot.data_ptr()
                u64[14].value = k_bf16_ptr
                u64[15].value = v_bf16_ptr
                u64[16].value = M_slot.data_ptr()
                u64[17].value = log_M_slot.data_ptr()
                u64[18].value = slot_starts.data_ptr()
                u64[19].value = slot_lens.data_ptr()
                u64[20].value = slot_ends.data_ptr()
                u64[21].value = slot_disp.data_ptr()
                u64[22].value = slot_docs.data_ptr()
                u64[23].value = slot_frames.data_ptr()
                u64[24].value = Tail_ckpt.data_ptr()
                u64[25].value = bh_has_ovf_neg.data_ptr()
                i32[0].value = B
                i32[1].value = T
                i32[2].value = H
                i32[3].value = int(m_max)
                i32[4].value = n_ckpt
                i32[5].value = n_chunks
                i32[6].value = dtype_code
                for i in range(26):
                    pa[i] = sc.u64_addr[i]
                for j in range(7):
                    pa[26 + j] = sc.i32_addr[j]
                _launch_raw(funcs["slot_scan_fwd_pass2_kernel"], grid_chunks, 1, 1, 128, 1, 1, stream_ptr, pa)

            # 2. slot_attn_fwd (BF16 走原生 mma.m16n8k16 TC，FP32/FP16 走精确路径)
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
            u64[11].value = bh_flags.data_ptr()
            u64[12].value = k_bf16_ptr if is_bf16 else K_slot.data_ptr()
            u64[13].value = v_bf16_ptr if is_bf16 else V_slot.data_ptr()
            u64[14].value = log_M_slot.data_ptr()
            u64[15].value = slot_starts.data_ptr()
            u64[16].value = slot_lens.data_ptr()
            u64[17].value = slot_ends.data_ptr()
            u64[18].value = slot_disp.data_ptr()
            u64[19].value = slot_docs.data_ptr()
            u64[20].value = slot_frames.data_ptr()
            u64[21].value = Tail_ckpt.data_ptr()
            u64[22].value = b_flags.data_ptr()
            u64[23].value = w_eff_buf.data_ptr()
            u64[24].value = sorted_bh_list.data_ptr()
            u64[25].value = worklist_cursor.data_ptr()
            u64[26].value = out.data_ptr()
            u64[27].value = lse_out.data_ptr()
            u64[28].value = scale_ss_out.data_ptr()
            u64[29].value = n_vis_out.data_ptr()
            u64[30].value = open_start_out.data_ptr()
            u64[31].value = open_len_out.data_ptr()
            u64[32].value = open_m_out.data_ptr()
            u64[33].value = top_slot_starts.data_ptr()
            u64[34].value = top_slot_lens.data_ptr()
            u64[35].value = top_slot_alpha.data_ptr()
            u64[36].value = top_slot_disp.data_ptr()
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
            for i in range(37):
                pa[i] = sc.u64_addr[i]
            n_fwd_ints = 9 if is_bf16 else 10
            for j in range(n_fwd_ints):
                pa[37 + j] = sc.i32_addr[j]
            fwd_kname = "slot_attn_fwd_bf16_tc_kernel" if is_bf16 else "slot_attn_fwd_kernel"
            fwd_threads = 128
            _launch_raw(funcs[fwd_kname], grid_p, 1, 1, fwd_threads, 1, 1, stream_ptr, pa)
        else:
            out.zero_()
            slot_starts.fill_(-1)
            slot_lens.zero_()
            slot_ends.fill_(-1)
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
            head_offs, bh_flags, K_slot, V_slot, K_slot_bf16, V_slot_bf16, M_slot, log_M_slot,
            slot_starts, slot_lens, slot_ends, slot_docs, slot_frames,
            Tail_ckpt, b_flags, w_eff_buf, w_sig_buf, p_b_buf,
            lse_out, scale_ss_out, n_vis_out, open_start_out, top_slot_starts, top_slot_lens, top_slot_alpha,
        )
        ctx.meta = (
            B, T, T_q, H, dh, S_cap, n_ckpt, n_chunks, n_q_blks, has_qidx, dtype_code, io_dtype, top_k,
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
            head_offs, bh_flags, K_slot, V_slot, K_slot_bf16, V_slot_bf16, M_slot, log_M_slot,
            slot_starts, slot_lens, slot_ends, slot_docs, slot_frames,
            Tail_ckpt, b_flags, w_eff_buf, w_sig_buf, p_b_buf,
            lse_in, scale_ss_in, n_vis_in, open_start_in, top_slot_starts, top_slot_lens, top_slot_alpha,
        ) = ctx.saved_tensors
        (
            B, T, T_q, H, dh, S_cap, n_ckpt, n_chunks, n_q_blks, has_qidx, dtype_code, io_dtype, top_k,
            dt_k, dt_v, dt_u, dt_w, dt_ss, dt_sg,
        ) = ctx.meta
        device = q_c.device
        is_bf16 = (dtype_code == 1)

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
        direct_store = 1 if (has_qidx == 0 and T_q == T) else 0
        gv_is_bf16 = 1 if (direct_store and is_bf16) else 0
        gv_dtype = torch.bfloat16 if gv_is_bf16 else torch.float32
        if direct_store:
            G_k_by_t = torch.empty((BH, T, dh), dtype=gv_dtype, device=device)
            G_v_by_t = torch.empty((BH, T, dh), dtype=gv_dtype, device=device)
            G_c_by_t = torch.empty((BH, T), dtype=torch.float32, device=device)
            inv_om_by_t = torch.empty((BH, T), dtype=torch.float32, device=device)
        else:
            G_k_by_t = torch.zeros((BH, T, dh), dtype=torch.float32, device=device)
            G_v_by_t = torch.zeros((BH, T, dh), dtype=torch.float32, device=device)
            G_c_by_t = torch.zeros((BH, T), dtype=torch.float32, device=device)
            inv_om_by_t = torch.zeros((BH, T), dtype=torch.float32, device=device)

        maj, min_ = _device_cap(device)
        kern = _get_slot_kernels(dh, maj, min_, top_k=top_k)
        funcs = kern["funcs"]
        stream_ptr = int(torch.cuda.current_stream(device).cuda_stream)
        qidx_ptr = int(qidx_i.data_ptr()) if has_qidx else 0
        sc = _get_scratch()
        u64, i32, pa = sc.u64, sc.i32, sc.ptrs_arr

        # 3a. slot_attn_bwd_q (BF16 走 Tensor Core，FP32/FP16 走精确路径)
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
        u64[18].value = bh_flags.data_ptr()
        u64[19].value = int(K_slot_bf16.data_ptr()) if is_bf16 else K_slot.data_ptr()
        u64[20].value = int(V_slot_bf16.data_ptr()) if is_bf16 else V_slot.data_ptr()
        u64[21].value = log_M_slot.data_ptr()
        u64[22].value = slot_starts.data_ptr()
        u64[23].value = slot_lens.data_ptr()
        u64[24].value = slot_ends.data_ptr()
        u64[25].value = slot_docs.data_ptr()
        u64[26].value = slot_frames.data_ptr()
        u64[27].value = Tail_ckpt.data_ptr()
        u64[28].value = b_flags.data_ptr()
        u64[29].value = w_eff_buf.data_ptr()
        u64[30].value = dq_out.data_ptr()
        u64[31].value = D_q_buf.data_ptr()
        u64[32].value = d_sink_out.data_ptr()
        u64[33].value = d_gamma_out.data_ptr()
        u64[34].value = G_k_by_t.data_ptr()
        u64[35].value = G_v_by_t.data_ptr()
        u64[36].value = G_c_by_t.data_ptr()
        u64[37].value = inv_om_by_t.data_ptr()
        i32[0].value = B
        i32[1].value = T
        i32[2].value = T_q
        i32[3].value = H
        i32[4].value = n_ckpt
        i32[5].value = has_qidx
        i32[6].value = has_dtop
        if is_bf16:
            i32[7].value = direct_store
            i32[8].value = gv_is_bf16
            n_bwdq_ints = 9
        else:
            i32[7].value = dtype_code
            i32[8].value = direct_store
            n_bwdq_ints = 9
        for i in range(38):
            pa[i] = sc.u64_addr[i]
        for j in range(n_bwdq_ints):
            pa[38 + j] = sc.i32_addr[j]
        bwdq_kname = "slot_attn_bwd_q_bf16_tc_kernel" if is_bf16 else "slot_attn_bwd_q_kernel"
        bwdq_threads = 128
        _launch_raw(funcs[bwdq_kname], n_q_blks, BH, 1, bwdq_threads, 1, 1, stream_ptr, pa)

        # 3b. slot_attn_bwd_kv
        max_slot_warps = max(1, min(T, S_cap))
        if is_bf16:
            bs_kv = 64 if dh == 64 else 32
            threads_kv = 128 if dh == 64 else 64
            n_slot_blks = (max_slot_warps + bs_kv - 1) // bs_kv
        else:
            threads_kv = 128
            n_slot_blks = (max_slot_warps + 3) // 4

        # 3b-0. 仅对 n_closed <= 256 且启用 Split-Q 的 head 清零活跃槽 dK/dV/dM（零 sync，不碰其余 S_cap）
        if is_bf16 and dh == 64 and T_q > 64 and n_slot_blks >= 2:
            u64[0].value = head_offs.data_ptr()
            u64[1].value = dK_slot.data_ptr()
            u64[2].value = dV_slot.data_ptr()
            u64[3].value = dM_slot.data_ptr()
            i32[0].value = T_q
            i32[1].value = n_slot_blks
            pa[0] = sc.u64_addr[0]
            pa[1] = sc.u64_addr[1]
            pa[2] = sc.u64_addr[2]
            pa[3] = sc.u64_addr[3]
            pa[4] = sc.i32_addr[0]
            pa[5] = sc.i32_addr[1]
            _launch_raw(funcs["slot_zero_active_slots_kernel"], BH, 1, 1, 128, 1, 1, stream_ptr, pa)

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
        u64[12].value = bh_flags.data_ptr()
        u64[13].value = int(K_slot_bf16.data_ptr()) if is_bf16 else K_slot.data_ptr()
        u64[14].value = int(V_slot_bf16.data_ptr()) if is_bf16 else V_slot.data_ptr()
        u64[15].value = M_slot.data_ptr()
        u64[16].value = log_M_slot.data_ptr()
        u64[17].value = slot_starts.data_ptr()
        u64[18].value = slot_lens.data_ptr()
        u64[19].value = slot_ends.data_ptr()
        u64[20].value = slot_docs.data_ptr()
        u64[21].value = slot_frames.data_ptr()
        u64[22].value = dK_slot.data_ptr()
        u64[23].value = dV_slot.data_ptr()
        u64[24].value = dM_slot.data_ptr()
        i32[0].value = B
        i32[1].value = T
        i32[2].value = T_q
        i32[3].value = H
        i32[4].value = has_qidx
        i32[5].value = has_dtop
        i32[6].value = dtype_code
        for i in range(25):
            pa[i] = sc.u64_addr[i]
        n_bwdkv_ints = 6 if is_bf16 else 7
        for j in range(n_bwdkv_ints):
            pa[25 + j] = sc.i32_addr[j]
        bwdkv_kname = "slot_attn_bwd_kv_bf16_tc_kernel" if is_bf16 else "slot_attn_bwd_kv_kernel"
        _launch_raw(funcs[bwdkv_kname], n_slot_blks, BH, 1, threads_kv, 1, 1, stream_ptr, pa)

        # 3c. 并行逆向写侧扫描 Pass 1 (+ Merge & Pass 2 when n_chunks > 1)
        grid_chunks = (BH * n_chunks + 3) // 4
        if n_chunks > 1:
            chunk_bwd_suf_buf = torch.empty((BH, n_chunks, 6 * dh + 4), dtype=torch.float32, device=device)
            chunk_bwd_meta = torch.empty((BH, n_chunks, 4), dtype=torch.int32, device=device)
            suf_ptr = int(chunk_bwd_suf_buf.data_ptr())
            meta_ptr = int(chunk_bwd_meta.data_ptr())
        else:
            chunk_bwd_suf_buf = torch.empty(0, dtype=torch.float32, device=device)
            chunk_bwd_meta = torch.empty(0, dtype=torch.int32, device=device)
            suf_ptr = 0
            meta_ptr = 0

        u64[0].value = k_c.data_ptr()
        u64[1].value = v_c.data_ptr()
        u64[2].value = head_offs.data_ptr()
        u64[3].value = K_slot.data_ptr()
        u64[4].value = V_slot.data_ptr()
        u64[5].value = M_slot.data_ptr()
        u64[6].value = slot_starts.data_ptr()
        u64[7].value = slot_ends.data_ptr()
        u64[8].value = dK_slot.data_ptr()
        u64[9].value = dV_slot.data_ptr()
        u64[10].value = dM_slot.data_ptr()
        u64[11].value = G_k_by_t.data_ptr()
        u64[12].value = G_v_by_t.data_ptr()
        u64[13].value = G_c_by_t.data_ptr()
        u64[14].value = inv_om_by_t.data_ptr()
        u64[15].value = b_flags.data_ptr()
        u64[16].value = w_eff_buf.data_ptr()
        u64[17].value = w_sig_buf.data_ptr()
        u64[18].value = p_b_buf.data_ptr()
        u64[19].value = dk_out.data_ptr()
        u64[20].value = dv_out.data_ptr()
        u64[21].value = dw_raw_out.data_ptr()
        u64[22].value = du_b_out.data_ptr()
        u64[23].value = suf_ptr
        u64[24].value = meta_ptr
        i32[0].value = B
        i32[1].value = T
        i32[2].value = H
        i32[3].value = n_chunks
        i32[4].value = dtype_code
        i32[5].value = gv_is_bf16
        for i in range(25):
            pa[i] = sc.u64_addr[i]
        for j in range(6):
            pa[25 + j] = sc.i32_addr[j]
        _launch_raw(funcs["slot_scan_bwd_kernel"], grid_chunks, 1, 1, 128, 1, 1, stream_ptr, pa)

        if n_chunks > 1:
            chunk_bwd_in_buf = torch.empty((BH, n_chunks, 6 * dh + 4), dtype=torch.float32, device=device)
            u64[0].value = suf_ptr
            u64[1].value = meta_ptr
            u64[2].value = chunk_bwd_in_buf.data_ptr()
            i32[0].value = B
            i32[1].value = H
            i32[2].value = n_chunks
            for i in range(3):
                pa[i] = sc.u64_addr[i]
            for j in range(3):
                pa[3 + j] = sc.i32_addr[j]
            _launch_raw(funcs["slot_scan_bwd_merge_kernel"], grid_chunks, 1, 1, 128, 1, 1, stream_ptr, pa)

            u64[0].value = k_c.data_ptr()
            u64[1].value = v_c.data_ptr()
            u64[2].value = head_offs.data_ptr()
            u64[3].value = K_slot.data_ptr()
            u64[4].value = V_slot.data_ptr()
            u64[5].value = M_slot.data_ptr()
            u64[6].value = slot_ends.data_ptr()
            u64[7].value = dK_slot.data_ptr()
            u64[8].value = dV_slot.data_ptr()
            u64[9].value = dM_slot.data_ptr()
            u64[10].value = G_k_by_t.data_ptr()
            u64[11].value = G_v_by_t.data_ptr()
            u64[12].value = G_c_by_t.data_ptr()
            u64[13].value = inv_om_by_t.data_ptr()
            u64[14].value = b_flags.data_ptr()
            u64[15].value = w_eff_buf.data_ptr()
            u64[16].value = w_sig_buf.data_ptr()
            u64[17].value = p_b_buf.data_ptr()
            u64[18].value = chunk_bwd_in_buf.data_ptr()
            u64[19].value = meta_ptr
            u64[20].value = dk_out.data_ptr()
            u64[21].value = dv_out.data_ptr()
            u64[22].value = dw_raw_out.data_ptr()
            u64[23].value = du_b_out.data_ptr()
            i32[0].value = B
            i32[1].value = T
            i32[2].value = H
            i32[3].value = n_chunks
            i32[4].value = dtype_code
            i32[5].value = gv_is_bf16
            for i in range(24):
                pa[i] = sc.u64_addr[i]
            for j in range(6):
                pa[24 + j] = sc.i32_addr[j]
            _launch_raw(funcs["slot_scan_bwd_pass2_kernel"], grid_chunks, 1, 1, 128, 1, 1, stream_ptr, pa)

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


class _SlotCompressKVNVRTC(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        k: torch.Tensor,
        v: torch.Tensor,
        u_b: torch.Tensor,
        w_raw: torch.Tensor,
        forced_open: torch.Tensor,
        rand_open: torch.Tensor,
        doc_id: torch.Tensor,
        frame_id: torch.Tensor,
        m_max: int,
        s_cap_ratio: float,
        bwd_accum: dict[str, Any],
    ):
        B, T, H, dh = k.shape
        device = k.device
        io_dtype = k.dtype
        dtype_code = _dtype_to_code(io_dtype)
        BH = B * H
        S_cap = max(max(1, BH), math.ceil(s_cap_ratio * 0.25 * max(1, B) * max(1, H) * max(1, T)))
        n_ckpt = max(1, (T + 63) // 64)
        n_chunks = max(1, (T + 63) // 64)
        is_bf16 = (dtype_code == 1)

        k_c = k if k.is_contiguous() else k.contiguous()
        v_c = v if (v.dtype == io_dtype and v.is_contiguous()) else v.to(dtype=io_dtype).contiguous()
        ub_f = u_b if (u_b.dtype == torch.float32 and u_b.is_contiguous()) else u_b.to(dtype=torch.float32).contiguous()
        wr_f = w_raw if (w_raw.dtype == torch.float32 and w_raw.is_contiguous()) else w_raw.to(dtype=torch.float32).contiguous()
        fo_u8 = forced_open.contiguous() if forced_open.dtype in (torch.bool, torch.uint8) else forced_open.to(torch.uint8).contiguous()
        ro_u8 = rand_open.contiguous() if rand_open.dtype in (torch.bool, torch.uint8) else rand_open.to(torch.uint8).contiguous()
        doc_i = doc_id if (doc_id.dtype == torch.int32 and doc_id.is_contiguous()) else doc_id.to(dtype=torch.int32).contiguous()
        frm_i = frame_id if (frame_id.dtype == torch.int32 and frame_id.is_contiguous()) else frame_id.to(dtype=torch.int32).contiguous()

        open_tok = torch.zeros((1,), dtype=torch.float32, device=device)
        slot_starts = torch.empty((S_cap,), dtype=torch.int32, device=device)
        slot_lens = torch.empty((S_cap,), dtype=torch.int32, device=device)
        slot_ends = torch.empty((S_cap,), dtype=torch.int32, device=device)
        slot_disp = torch.empty((S_cap,), dtype=torch.float32, device=device)
        head_offs = torch.empty((BH + 1,), dtype=torch.int32, device=device)
        hard_rate_layer = torch.empty((), dtype=torch.float32, device=device)
        hard_rate_per_head = torch.empty((H,), dtype=torch.float32, device=device)
        overflow_count = torch.empty((), dtype=torch.int32, device=device)

        K_slot = torch.empty((S_cap, dh), dtype=torch.float32, device=device)
        V_slot = torch.empty((S_cap, dh), dtype=torch.float32, device=device)
        if is_bf16:
            K_slot_bf16 = torch.empty((S_cap, dh), dtype=torch.bfloat16, device=device)
            V_slot_bf16 = torch.empty((S_cap, dh), dtype=torch.bfloat16, device=device)
            k_bf16_ptr = int(K_slot_bf16.data_ptr())
            v_bf16_ptr = int(V_slot_bf16.data_ptr())
        else:
            K_slot_bf16 = torch.empty(0, dtype=torch.bfloat16, device=device)
            V_slot_bf16 = torch.empty(0, dtype=torch.bfloat16, device=device)
            k_bf16_ptr = 0
            v_bf16_ptr = 0
        M_slot = torch.empty((S_cap,), dtype=torch.float32, device=device)
        log_M_slot = torch.empty((S_cap,), dtype=torch.float32, device=device)
        slot_docs = torch.empty((S_cap,), dtype=torch.int32, device=device)
        slot_frames = torch.empty((S_cap,), dtype=torch.int32, device=device)
        bh_flags = torch.empty((BH,), dtype=torch.int32, device=device)
        cap_bh = torch.empty((BH,), dtype=torch.int32, device=device)
        Tail_ckpt = torch.empty((BH, n_ckpt, 2 * dh + 4), dtype=torch.float32, device=device)
        b_flags = torch.empty((BH, T), dtype=torch.uint8, device=device)
        w_eff_buf = torch.empty((BH, T), dtype=torch.float32, device=device)
        w_sig_buf = torch.empty((BH, T), dtype=torch.float32, device=device)
        p_b_buf = torch.empty((BH, T), dtype=torch.float32, device=device)
        sorted_bh_list = torch.empty((BH,), dtype=torch.int32, device=device)

        if B > 0 and T > 0 and H > 0:
            maj, min_ = _device_cap(device)
            kern = _get_slot_kernels(dh, maj, min_, top_k=4)
            funcs = kern["funcs"]
            stream_ptr = int(torch.cuda.current_stream(device).cuda_stream)
            sc = _get_scratch()
            u64, i32, pa = sc.u64, sc.i32, sc.ptrs_arr

            chunk_meta = torch.empty((BH, n_chunks, 12), dtype=torch.int32, device=device)
            chunk_age_in = torch.empty((BH, n_chunks), dtype=torch.int32, device=device)
            chunk_slots_before = torch.empty((BH, n_chunks), dtype=torch.int32, device=device)
            raw_n_closed = torch.empty((BH,), dtype=torch.int32, device=device)
            head_hard_cnt = torch.empty((BH,), dtype=torch.float32, device=device)
            head_nonf_cnt = torch.empty((BH,), dtype=torch.float32, device=device)
            tmp_worklist_cursor = torch.empty((1,), dtype=torch.int32, device=device)
            bh_has_ovf_neg = torch.empty((BH,), dtype=torch.int32, device=device)

            grid_chunks = (BH * n_chunks + 3) // 4

            # 1a. slot_count_heads_kernel
            u64[0].value = ub_f.data_ptr()
            u64[1].value = fo_u8.data_ptr()
            u64[2].value = ro_u8.data_ptr()
            u64[3].value = doc_i.data_ptr()
            u64[4].value = frm_i.data_ptr()
            u64[5].value = chunk_meta.data_ptr()
            i32[0].value = B
            i32[1].value = T
            i32[2].value = H
            i32[3].value = int(m_max)
            i32[4].value = n_chunks
            for i in range(6):
                pa[i] = sc.u64_addr[i]
            for j in range(5):
                pa[6 + j] = sc.i32_addr[j]
            _launch_raw(funcs["slot_count_heads_kernel"], grid_chunks, 1, 1, 128, 1, 1, stream_ptr, pa)

            # 1b. slot_plan_arena_kernel
            u64[0].value = chunk_meta.data_ptr()
            u64[1].value = chunk_age_in.data_ptr()
            u64[2].value = chunk_slots_before.data_ptr()
            u64[3].value = bh_flags.data_ptr()
            u64[4].value = raw_n_closed.data_ptr()
            u64[5].value = head_hard_cnt.data_ptr()
            u64[6].value = head_nonf_cnt.data_ptr()
            u64[7].value = head_offs.data_ptr()
            u64[8].value = cap_bh.data_ptr()
            u64[9].value = overflow_count.data_ptr()
            u64[10].value = hard_rate_layer.data_ptr()
            u64[11].value = hard_rate_per_head.data_ptr()
            u64[12].value = slot_starts.data_ptr()
            u64[13].value = slot_lens.data_ptr()
            u64[14].value = slot_ends.data_ptr()
            u64[15].value = slot_disp.data_ptr()
            u64[16].value = log_M_slot.data_ptr()
            u64[17].value = sorted_bh_list.data_ptr()
            u64[18].value = tmp_worklist_cursor.data_ptr()
            u64[19].value = bh_has_ovf_neg.data_ptr()
            i32[0].value = B
            i32[1].value = H
            i32[2].value = S_cap
            i32[3].value = int(m_max)
            i32[4].value = n_chunks
            for i in range(20):
                pa[i] = sc.u64_addr[i]
            for j in range(5):
                pa[20 + j] = sc.i32_addr[j]
            _launch_raw(funcs["slot_plan_arena_kernel"], 1, 1, 1, 128, 1, 1, stream_ptr, pa)

            # 1c. slot_scan_compact_fwd_kernel (Pass 1)
            if n_chunks > 1:
                chunk_pref_buf = torch.empty((BH, n_chunks, 2 * dh + 8), dtype=torch.float32, device=device)
                chunk_out_buf = torch.empty((BH, n_chunks, 2 * dh + 8), dtype=torch.float32, device=device)
                pref_ptr = int(chunk_pref_buf.data_ptr())
                cout_ptr = int(chunk_out_buf.data_ptr())
            else:
                chunk_pref_buf = torch.empty(0, dtype=torch.float32, device=device)
                chunk_out_buf = torch.empty(0, dtype=torch.float32, device=device)
                pref_ptr = 0
                cout_ptr = 0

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
            u64[10].value = chunk_age_in.data_ptr()
            u64[11].value = chunk_slots_before.data_ptr()
            u64[12].value = K_slot.data_ptr()
            u64[13].value = V_slot.data_ptr()
            u64[14].value = k_bf16_ptr
            u64[15].value = v_bf16_ptr
            u64[16].value = M_slot.data_ptr()
            u64[17].value = log_M_slot.data_ptr()
            u64[18].value = slot_starts.data_ptr()
            u64[19].value = slot_lens.data_ptr()
            u64[20].value = slot_ends.data_ptr()
            u64[21].value = slot_disp.data_ptr()
            u64[22].value = slot_docs.data_ptr()
            u64[23].value = slot_frames.data_ptr()
            u64[24].value = Tail_ckpt.data_ptr()
            u64[25].value = pref_ptr
            u64[26].value = cout_ptr
            u64[27].value = b_flags.data_ptr()
            u64[28].value = w_eff_buf.data_ptr()
            u64[29].value = w_sig_buf.data_ptr()
            u64[30].value = p_b_buf.data_ptr()
            i32[0].value = B
            i32[1].value = T
            i32[2].value = H
            i32[3].value = int(m_max)
            i32[4].value = n_ckpt
            i32[5].value = n_chunks
            i32[6].value = dtype_code
            for i in range(31):
                pa[i] = sc.u64_addr[i]
            for j in range(7):
                pa[31 + j] = sc.i32_addr[j]
            _launch_raw(funcs["slot_scan_compact_fwd_kernel"], grid_chunks, 1, 1, 128, 1, 1, stream_ptr, pa)

            # 1d. slot_scan_fwd_pass2_kernel
            if n_chunks > 1:
                u64[0].value = k_c.data_ptr()
                u64[1].value = v_c.data_ptr()
                u64[2].value = doc_i.data_ptr()
                u64[3].value = frm_i.data_ptr()
                u64[4].value = cap_bh.data_ptr()
                u64[5].value = chunk_age_in.data_ptr()
                u64[6].value = chunk_slots_before.data_ptr()
                u64[7].value = b_flags.data_ptr()
                u64[8].value = w_eff_buf.data_ptr()
                u64[9].value = w_sig_buf.data_ptr()
                u64[10].value = pref_ptr
                u64[11].value = cout_ptr
                u64[12].value = K_slot.data_ptr()
                u64[13].value = V_slot.data_ptr()
                u64[14].value = k_bf16_ptr
                u64[15].value = v_bf16_ptr
                u64[16].value = M_slot.data_ptr()
                u64[17].value = log_M_slot.data_ptr()
                u64[18].value = slot_starts.data_ptr()
                u64[19].value = slot_lens.data_ptr()
                u64[20].value = slot_ends.data_ptr()
                u64[21].value = slot_disp.data_ptr()
                u64[22].value = slot_docs.data_ptr()
                u64[23].value = slot_frames.data_ptr()
                u64[24].value = Tail_ckpt.data_ptr()
                u64[25].value = bh_has_ovf_neg.data_ptr()
                i32[0].value = B
                i32[1].value = T
                i32[2].value = H
                i32[3].value = int(m_max)
                i32[4].value = n_ckpt
                i32[5].value = n_chunks
                i32[6].value = dtype_code
                for i in range(26):
                    pa[i] = sc.u64_addr[i]
                for j in range(7):
                    pa[26 + j] = sc.i32_addr[j]
                _launch_raw(funcs["slot_scan_fwd_pass2_kernel"], grid_chunks, 1, 1, 128, 1, 1, stream_ptr, pa)
        else:
            slot_starts.fill_(-1)
            slot_lens.zero_()
            slot_ends.fill_(-1)
            slot_disp.zero_()
            head_offs.zero_()
            hard_rate_layer.zero_()
            hard_rate_per_head.zero_()
            overflow_count.zero_()

        ctx.mark_non_differentiable(
            K_slot, V_slot, K_slot_bf16, V_slot_bf16, M_slot, log_M_slot,
            slot_starts, slot_lens, slot_ends, slot_disp, slot_docs, slot_frames,
            head_offs, bh_flags, cap_bh, Tail_ckpt, b_flags, w_eff_buf, w_sig_buf, p_b_buf,
            sorted_bh_list, hard_rate_layer, hard_rate_per_head, overflow_count,
        )
        ctx.save_for_backward(
            k_c, v_c, head_offs, K_slot, V_slot, M_slot,
            slot_starts, slot_ends, b_flags, w_eff_buf, w_sig_buf, p_b_buf,
        )
        ctx.bwd_accum = bwd_accum
        ctx.meta = (
            B, T, H, dh, S_cap, n_ckpt, n_chunks, dtype_code, io_dtype,
            v.dtype, u_b.dtype, w_raw.dtype,
        )
        return (
            open_tok, K_slot, V_slot, K_slot_bf16, V_slot_bf16, M_slot, log_M_slot,
            slot_starts, slot_lens, slot_ends, slot_disp, slot_docs, slot_frames,
            head_offs, bh_flags, cap_bh, Tail_ckpt, b_flags, w_eff_buf, w_sig_buf, p_b_buf,
            sorted_bh_list, hard_rate_layer, hard_rate_per_head, overflow_count,
        )

    @staticmethod
    def backward(ctx, _g_open, *_rest):
        (
            k_c, v_c, head_offs, K_slot, V_slot, M_slot,
            slot_starts, slot_ends, b_flags, w_eff_buf, w_sig_buf, p_b_buf,
        ) = ctx.saved_tensors
        B, T, H, dh, S_cap, _n_ckpt, n_chunks, dtype_code, io_dtype, dt_v, dt_u, dt_w = ctx.meta
        device = k_c.device
        accum = ctx.bwd_accum
        dK_slot = accum["dK"]
        dV_slot = accum["dV"]
        dM_slot = accum["dM"]
        G_k_by_t = accum["G_k"]
        G_v_by_t = accum["G_v"]
        G_c_by_t = accum["G_c"]
        inv_om_by_t = accum["inv_om"]
        gv_is_bf16 = int(accum["gv_is_bf16"])
        accum["dK"] = None
        accum["dV"] = None
        accum["dM"] = None
        accum["G_k"] = None
        accum["G_v"] = None
        accum["G_c"] = None
        accum["inv_om"] = None
        accum["gv_is_bf16"] = 0

        if B == 0 or T == 0 or H == 0 or dK_slot is None:
            return (
                torch.zeros_like(k_c) if ctx.needs_input_grad[0] else None,
                torch.zeros((B, T, H, dh), dtype=dt_v, device=device) if ctx.needs_input_grad[1] else None,
                torch.zeros((B, T, H), dtype=dt_u, device=device) if ctx.needs_input_grad[2] else None,
                torch.zeros((B, T, H), dtype=dt_w, device=device) if ctx.needs_input_grad[3] else None,
                None, None, None, None, None, None, None,
            )

        BH = B * H
        dk_out = torch.empty((B, T, H, dh), dtype=io_dtype, device=device)
        dv_out = torch.empty((B, T, H, dh), dtype=io_dtype, device=device)
        dw_raw_out = torch.empty((B, T, H), dtype=torch.float32, device=device)
        du_b_out = torch.empty((B, T, H), dtype=torch.float32, device=device)

        maj, min_ = _device_cap(device)
        kern = _get_slot_kernels(dh, maj, min_, top_k=4)
        funcs = kern["funcs"]
        stream_ptr = int(torch.cuda.current_stream(device).cuda_stream)
        sc = _get_scratch()
        u64, i32, pa = sc.u64, sc.i32, sc.ptrs_arr

        grid_chunks = (BH * n_chunks + 3) // 4
        if n_chunks > 1:
            chunk_bwd_suf_buf = torch.empty((BH, n_chunks, 6 * dh + 4), dtype=torch.float32, device=device)
            chunk_bwd_meta = torch.empty((BH, n_chunks, 4), dtype=torch.int32, device=device)
            suf_ptr = int(chunk_bwd_suf_buf.data_ptr())
            meta_ptr = int(chunk_bwd_meta.data_ptr())
        else:
            chunk_bwd_suf_buf = torch.empty(0, dtype=torch.float32, device=device)
            chunk_bwd_meta = torch.empty(0, dtype=torch.int32, device=device)
            suf_ptr = 0
            meta_ptr = 0

        u64[0].value = k_c.data_ptr()
        u64[1].value = v_c.data_ptr()
        u64[2].value = head_offs.data_ptr()
        u64[3].value = K_slot.data_ptr()
        u64[4].value = V_slot.data_ptr()
        u64[5].value = M_slot.data_ptr()
        u64[6].value = slot_starts.data_ptr()
        u64[7].value = slot_ends.data_ptr()
        u64[8].value = dK_slot.data_ptr()
        u64[9].value = dV_slot.data_ptr()
        u64[10].value = dM_slot.data_ptr()
        u64[11].value = G_k_by_t.data_ptr()
        u64[12].value = G_v_by_t.data_ptr()
        u64[13].value = G_c_by_t.data_ptr()
        u64[14].value = inv_om_by_t.data_ptr()
        u64[15].value = b_flags.data_ptr()
        u64[16].value = w_eff_buf.data_ptr()
        u64[17].value = w_sig_buf.data_ptr()
        u64[18].value = p_b_buf.data_ptr()
        u64[19].value = dk_out.data_ptr()
        u64[20].value = dv_out.data_ptr()
        u64[21].value = dw_raw_out.data_ptr()
        u64[22].value = du_b_out.data_ptr()
        u64[23].value = suf_ptr
        u64[24].value = meta_ptr
        i32[0].value = B
        i32[1].value = T
        i32[2].value = H
        i32[3].value = n_chunks
        i32[4].value = dtype_code
        i32[5].value = gv_is_bf16
        for i in range(25):
            pa[i] = sc.u64_addr[i]
        for j in range(6):
            pa[25 + j] = sc.i32_addr[j]
        _launch_raw(funcs["slot_scan_bwd_kernel"], grid_chunks, 1, 1, 128, 1, 1, stream_ptr, pa)

        if n_chunks > 1:
            chunk_bwd_in_buf = torch.empty((BH, n_chunks, 6 * dh + 4), dtype=torch.float32, device=device)
            u64[0].value = suf_ptr
            u64[1].value = meta_ptr
            u64[2].value = chunk_bwd_in_buf.data_ptr()
            i32[0].value = B
            i32[1].value = H
            i32[2].value = n_chunks
            for i in range(3):
                pa[i] = sc.u64_addr[i]
            for j in range(3):
                pa[3 + j] = sc.i32_addr[j]
            _launch_raw(funcs["slot_scan_bwd_merge_kernel"], grid_chunks, 1, 1, 128, 1, 1, stream_ptr, pa)

            u64[0].value = k_c.data_ptr()
            u64[1].value = v_c.data_ptr()
            u64[2].value = head_offs.data_ptr()
            u64[3].value = K_slot.data_ptr()
            u64[4].value = V_slot.data_ptr()
            u64[5].value = M_slot.data_ptr()
            u64[6].value = slot_ends.data_ptr()
            u64[7].value = dK_slot.data_ptr()
            u64[8].value = dV_slot.data_ptr()
            u64[9].value = dM_slot.data_ptr()
            u64[10].value = G_k_by_t.data_ptr()
            u64[11].value = G_v_by_t.data_ptr()
            u64[12].value = G_c_by_t.data_ptr()
            u64[13].value = inv_om_by_t.data_ptr()
            u64[14].value = b_flags.data_ptr()
            u64[15].value = w_eff_buf.data_ptr()
            u64[16].value = w_sig_buf.data_ptr()
            u64[17].value = p_b_buf.data_ptr()
            u64[18].value = chunk_bwd_in_buf.data_ptr()
            u64[19].value = meta_ptr
            u64[20].value = dk_out.data_ptr()
            u64[21].value = dv_out.data_ptr()
            u64[22].value = dw_raw_out.data_ptr()
            u64[23].value = du_b_out.data_ptr()
            i32[0].value = B
            i32[1].value = T
            i32[2].value = H
            i32[3].value = n_chunks
            i32[4].value = dtype_code
            i32[5].value = gv_is_bf16
            for i in range(24):
                pa[i] = sc.u64_addr[i]
            for j in range(6):
                pa[24 + j] = sc.i32_addr[j]
            _launch_raw(funcs["slot_scan_bwd_pass2_kernel"], grid_chunks, 1, 1, 128, 1, 1, stream_ptr, pa)

        return (
            dk_out if ctx.needs_input_grad[0] else None,
            (dv_out if dt_v == io_dtype else dv_out.to(dtype=dt_v)) if ctx.needs_input_grad[1] else None,
            (du_b_out if dt_u == torch.float32 else du_b_out.to(dtype=dt_u)) if ctx.needs_input_grad[2] else None,
            (dw_raw_out if dt_w == torch.float32 else dw_raw_out.to(dtype=dt_w)) if ctx.needs_input_grad[3] else None,
            None, None, None, None, None, None, None,
        )


def slot_compress_kv(
    k: torch.Tensor,
    v: torch.Tensor,
    u_b: torch.Tensor,
    w_raw: torch.Tensor,
    forced_open: torch.Tensor,
    rand_open: torch.Tensor,
    doc_id: torch.Tensor,
    frame_id: torch.Tensor,
    *,
    m_max: int = 64,
    s_cap_ratio: float = 3.0,
) -> dict[str, Any]:
    """仅执行 Stage-1 压槽扫描并缓存单一 S_cap 槽表，供多轮 slot_attend_cached 零重复复用。"""
    B, T, H, dh = k.shape
    io_dtype = k.dtype
    dtype_code = _dtype_to_code(io_dtype)
    S_cap = max(max(1, B * H), math.ceil(float(s_cap_ratio) * 0.25 * max(1, B) * max(1, H) * max(1, T)))
    n_ckpt = max(1, (T + 63) // 64)
    k_c = k if k.is_contiguous() else k.contiguous()
    v_c = v if (v.dtype == io_dtype and v.is_contiguous()) else v.to(dtype=io_dtype).contiguous()
    doc_i = doc_id if (doc_id.dtype == torch.int32 and doc_id.is_contiguous()) else doc_id.to(dtype=torch.int32).contiguous()
    frm_i = frame_id if (frame_id.dtype == torch.int32 and frame_id.is_contiguous()) else frame_id.to(dtype=torch.int32).contiguous()
    bwd_accum: dict[str, Any] = {
        "dK": None, "dV": None, "dM": None,
        "G_k": None, "G_v": None, "G_c": None, "inv_om": None, "gv_is_bf16": 0,
    }
    (
        open_tok, K_slot, V_slot, K_slot_bf16, V_slot_bf16, M_slot, log_M_slot,
        slot_starts, slot_lens, slot_ends, slot_disp, slot_docs, slot_frames,
        head_offs, bh_flags, cap_bh, Tail_ckpt, b_flags, w_eff_buf, w_sig_buf, p_b_buf,
        sorted_bh_list, hard_rate_layer, hard_rate_per_head, overflow_count,
    ) = _SlotCompressKVNVRTC.apply(
        k_c, v_c, u_b, w_raw, forced_open, rand_open, doc_i, frm_i,
        int(m_max), float(s_cap_ratio), bwd_accum,
    )
    return {
        "open_tok": open_tok,
        "k_c": k_c.detach(),
        "v_c": v_c.detach(),
        "doc_i": doc_i.detach(),
        "frm_i": frm_i.detach(),
        "K_slot": K_slot,
        "V_slot": V_slot,
        "K_slot_bf16": K_slot_bf16,
        "V_slot_bf16": V_slot_bf16,
        "M_slot": M_slot,
        "log_M_slot": log_M_slot,
        "slot_starts": slot_starts,
        "slot_lens": slot_lens,
        "slot_ends": slot_ends,
        "slot_disp": slot_disp,
        "slot_docs": slot_docs,
        "slot_frames": slot_frames,
        "head_offs": head_offs,
        "bh_flags": bh_flags,
        "cap_bh": cap_bh,
        "Tail_ckpt": Tail_ckpt,
        "b_flags": b_flags,
        "w_eff_buf": w_eff_buf,
        "w_sig_buf": w_sig_buf,
        "p_b_buf": p_b_buf,
        "sorted_bh_list": sorted_bh_list,
        "hard_rate_layer": hard_rate_layer,
        "hard_rate_per_head": hard_rate_per_head,
        "overflow_count": overflow_count,
        "bwd_accum": bwd_accum,
        "meta": (B, T, H, dh, S_cap, n_ckpt, dtype_code, io_dtype),
    }


class _SlotAttendCachedNVRTC(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        q: torch.Tensor,
        open_tok: torch.Tensor,
        k_c: torch.Tensor,
        v_c: torch.Tensor,
        doc_i: torch.Tensor,
        frm_i: torch.Tensor,
        sink_sigma: torch.Tensor,
        ssmax_gamma: torch.Tensor,
        query_indices: torch.Tensor | None,
        expand_beta0: torch.Tensor | None,
        expand_beta1: torch.Tensor | None,
        head_offs: torch.Tensor,
        bh_flags: torch.Tensor,
        K_slot_bf16: torch.Tensor,
        V_slot_bf16: torch.Tensor,
        K_slot: torch.Tensor,
        V_slot: torch.Tensor,
        M_slot: torch.Tensor,
        log_M_slot: torch.Tensor,
        slot_starts: torch.Tensor,
        slot_lens: torch.Tensor,
        slot_ends: torch.Tensor,
        slot_disp: torch.Tensor,
        slot_docs: torch.Tensor,
        slot_frames: torch.Tensor,
        Tail_ckpt: torch.Tensor,
        b_flags: torch.Tensor,
        w_eff_buf: torch.Tensor,
        sorted_bh_list: torch.Tensor,
        meta: tuple[Any, ...],
        top_k: int,
        bwd_accum: dict[str, Any],
    ):
        B, T, H, dh, S_cap, n_ckpt, dtype_code, io_dtype = meta
        T_q = q.shape[1]
        device = q.device
        BH = B * H
        is_bf16 = (dtype_code == 1)
        if is_bf16:
            n_q_blks = max(1, (T_q + 63) // 64)
        else:
            n_q_blks = max(1, (T_q + 3) // 4)

        q_c = q if (q.dtype == io_dtype and q.is_contiguous()) else q.to(dtype=io_dtype).contiguous()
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
        top_slot_starts = torch.empty((B, T_q, H, top_k), dtype=torch.int32, device=device)
        top_slot_lens = torch.empty((B, T_q, H, top_k), dtype=torch.int32, device=device)
        top_slot_alpha = torch.empty((B, T_q, H, top_k), dtype=torch.float32, device=device)
        top_slot_disp = torch.empty((B, T_q, H, top_k), dtype=torch.float32, device=device)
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

            worklist_cursor = torch.zeros((1,), dtype=torch.int32, device=device)
            k_slot_ptr = int(K_slot_bf16.data_ptr()) if is_bf16 else int(K_slot.data_ptr())
            v_slot_ptr = int(V_slot_bf16.data_ptr()) if is_bf16 else int(V_slot.data_ptr())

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
            u64[11].value = bh_flags.data_ptr()
            u64[12].value = k_slot_ptr
            u64[13].value = v_slot_ptr
            u64[14].value = log_M_slot.data_ptr()
            u64[15].value = slot_starts.data_ptr()
            u64[16].value = slot_lens.data_ptr()
            u64[17].value = slot_ends.data_ptr()
            u64[18].value = slot_disp.data_ptr()
            u64[19].value = slot_docs.data_ptr()
            u64[20].value = slot_frames.data_ptr()
            u64[21].value = Tail_ckpt.data_ptr()
            u64[22].value = b_flags.data_ptr()
            u64[23].value = w_eff_buf.data_ptr()
            u64[24].value = sorted_bh_list.data_ptr()
            u64[25].value = worklist_cursor.data_ptr()
            u64[26].value = out.data_ptr()
            u64[27].value = lse_out.data_ptr()
            u64[28].value = scale_ss_out.data_ptr()
            u64[29].value = n_vis_out.data_ptr()
            u64[30].value = open_start_out.data_ptr()
            u64[31].value = open_len_out.data_ptr()
            u64[32].value = open_m_out.data_ptr()
            u64[33].value = top_slot_starts.data_ptr()
            u64[34].value = top_slot_lens.data_ptr()
            u64[35].value = top_slot_alpha.data_ptr()
            u64[36].value = top_slot_disp.data_ptr()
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
            for i in range(37):
                pa[i] = sc.u64_addr[i]
            n_fwd_ints = 9 if is_bf16 else 10
            for j in range(n_fwd_ints):
                pa[37 + j] = sc.i32_addr[j]
            fwd_kname = "slot_attn_fwd_bf16_tc_kernel" if is_bf16 else "slot_attn_fwd_kernel"
            _launch_raw(funcs[fwd_kname], grid_p, 1, 1, 128, 1, 1, stream_ptr, pa)
        else:
            out.zero_()
            top_slot_starts.zero_()
            top_slot_lens.zero_()
            top_slot_alpha.zero_()
            top_slot_disp.zero_()

        ctx.mark_non_differentiable(top_slot_starts, top_slot_lens, top_slot_disp)
        ctx.save_for_backward(
            q_c, k_c, v_c, out, ss_f, doc_i, frm_i, qidx_i,
            head_offs, bh_flags, K_slot, V_slot, K_slot_bf16, V_slot_bf16, M_slot, log_M_slot,
            slot_starts, slot_lens, slot_ends, slot_docs, slot_frames,
            Tail_ckpt, b_flags, w_eff_buf,
            lse_out, scale_ss_out, n_vis_out, open_start_out, top_slot_starts, top_slot_lens, top_slot_alpha,
        )
        ctx.bwd_accum = bwd_accum
        ctx.meta = (
            B, T, T_q, H, dh, S_cap, n_ckpt, n_q_blks, has_qidx, dtype_code, io_dtype, top_k,
            q.dtype, sink_sigma.dtype, ssmax_gamma.dtype,
        )
        return out, top_slot_starts, top_slot_lens, top_slot_alpha, top_slot_disp

    @staticmethod
    def backward(ctx, grad_out, _g1, _g2, grad_top_alpha, _g4):
        (
            q_c, k_c, v_c, out, ss_f, doc_i, frm_i, qidx_i,
            head_offs, bh_flags, K_slot, V_slot, K_slot_bf16, V_slot_bf16, M_slot, log_M_slot,
            slot_starts, slot_lens, slot_ends, slot_docs, slot_frames,
            Tail_ckpt, b_flags, w_eff_buf,
            lse_in, scale_ss_in, n_vis_in, open_start_in, top_slot_starts, top_slot_lens, top_slot_alpha,
        ) = ctx.saved_tensors
        (
            B, T, T_q, H, dh, S_cap, n_ckpt, n_q_blks, has_qidx, dtype_code, io_dtype, top_k,
            dt_q, dt_ss, dt_sg,
        ) = ctx.meta
        device = q_c.device
        is_bf16 = (dtype_code == 1)
        accum = ctx.bwd_accum

        none_tail = (None,) * 24
        if B == 0 or T == 0 or T_q == 0 or H == 0:
            return (
                torch.zeros((B, T_q, H, dh), dtype=dt_q, device=device) if ctx.needs_input_grad[0] else None,
                torch.zeros((1,), dtype=torch.float32, device=device) if ctx.needs_input_grad[1] else None,
                None, None, None, None,
                torch.zeros((H,), dtype=dt_ss, device=device) if ctx.needs_input_grad[6] else None,
                torch.zeros((H,), dtype=dt_sg, device=device) if ctx.needs_input_grad[7] else None,
                *none_tail,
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
        d_sink_out = torch.zeros((H,), dtype=torch.float32, device=device)
        d_gamma_out = torch.zeros((H,), dtype=torch.float32, device=device)

        D_q_buf = torch.empty((B, T_q, H), dtype=torch.float32, device=device)
        # 严格清零防止多轮累加时未活跃槽尾区出现垃圾/NaN
        dK_r = torch.zeros((S_cap, dh), dtype=torch.float32, device=device)
        dV_r = torch.zeros((S_cap, dh), dtype=torch.float32, device=device)
        dM_r = torch.zeros((S_cap,), dtype=torch.float32, device=device)
        direct_store = 1 if (has_qidx == 0 and T_q == T) else 0
        gv_is_bf16 = 1 if (direct_store and is_bf16) else 0
        gv_dtype = torch.bfloat16 if gv_is_bf16 else torch.float32
        if direct_store:
            G_k_r = torch.empty((BH, T, dh), dtype=gv_dtype, device=device)
            G_v_r = torch.empty((BH, T, dh), dtype=gv_dtype, device=device)
            G_c_r = torch.empty((BH, T), dtype=torch.float32, device=device)
            inv_om_r = torch.empty((BH, T), dtype=torch.float32, device=device)
        else:
            G_k_r = torch.zeros((BH, T, dh), dtype=torch.float32, device=device)
            G_v_r = torch.zeros((BH, T, dh), dtype=torch.float32, device=device)
            G_c_r = torch.zeros((BH, T), dtype=torch.float32, device=device)
            inv_om_r = torch.zeros((BH, T), dtype=torch.float32, device=device)

        maj, min_ = _device_cap(device)
        kern = _get_slot_kernels(dh, maj, min_, top_k=top_k)
        funcs = kern["funcs"]
        stream_ptr = int(torch.cuda.current_stream(device).cuda_stream)
        qidx_ptr = int(qidx_i.data_ptr()) if has_qidx else 0
        sc = _get_scratch()
        u64, i32, pa = sc.u64, sc.i32, sc.ptrs_arr

        # 3a. slot_attn_bwd_q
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
        u64[18].value = bh_flags.data_ptr()
        u64[19].value = int(K_slot_bf16.data_ptr()) if is_bf16 else K_slot.data_ptr()
        u64[20].value = int(V_slot_bf16.data_ptr()) if is_bf16 else V_slot.data_ptr()
        u64[21].value = log_M_slot.data_ptr()
        u64[22].value = slot_starts.data_ptr()
        u64[23].value = slot_lens.data_ptr()
        u64[24].value = slot_ends.data_ptr()
        u64[25].value = slot_docs.data_ptr()
        u64[26].value = slot_frames.data_ptr()
        u64[27].value = Tail_ckpt.data_ptr()
        u64[28].value = b_flags.data_ptr()
        u64[29].value = w_eff_buf.data_ptr()
        u64[30].value = dq_out.data_ptr()
        u64[31].value = D_q_buf.data_ptr()
        u64[32].value = d_sink_out.data_ptr()
        u64[33].value = d_gamma_out.data_ptr()
        u64[34].value = G_k_r.data_ptr()
        u64[35].value = G_v_r.data_ptr()
        u64[36].value = G_c_r.data_ptr()
        u64[37].value = inv_om_r.data_ptr()
        i32[0].value = B
        i32[1].value = T
        i32[2].value = T_q
        i32[3].value = H
        i32[4].value = n_ckpt
        i32[5].value = has_qidx
        i32[6].value = has_dtop
        if is_bf16:
            i32[7].value = direct_store
            i32[8].value = gv_is_bf16
        else:
            i32[7].value = dtype_code
            i32[8].value = direct_store
        for i in range(38):
            pa[i] = sc.u64_addr[i]
        for j in range(9):
            pa[38 + j] = sc.i32_addr[j]
        bwdq_kname = "slot_attn_bwd_q_bf16_tc_kernel" if is_bf16 else "slot_attn_bwd_q_kernel"
        _launch_raw(funcs[bwdq_kname], n_q_blks, BH, 1, 128, 1, 1, stream_ptr, pa)

        # 3b. slot_attn_bwd_kv
        max_slot_warps = max(1, min(T, S_cap))
        if is_bf16:
            bs_kv = 64 if dh == 64 else 32
            threads_kv = 128 if dh == 64 else 64
            n_slot_blks = (max_slot_warps + bs_kv - 1) // bs_kv
        else:
            threads_kv = 128
            n_slot_blks = (max_slot_warps + 3) // 4

        if is_bf16 and dh == 64 and T_q > 64 and n_slot_blks >= 2:
            u64[0].value = head_offs.data_ptr()
            u64[1].value = dK_r.data_ptr()
            u64[2].value = dV_r.data_ptr()
            u64[3].value = dM_r.data_ptr()
            i32[0].value = T_q
            i32[1].value = n_slot_blks
            pa[0] = sc.u64_addr[0]
            pa[1] = sc.u64_addr[1]
            pa[2] = sc.u64_addr[2]
            pa[3] = sc.u64_addr[3]
            pa[4] = sc.i32_addr[0]
            pa[5] = sc.i32_addr[1]
            _launch_raw(funcs["slot_zero_active_slots_kernel"], BH, 1, 1, 128, 1, 1, stream_ptr, pa)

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
        u64[12].value = bh_flags.data_ptr()
        u64[13].value = int(K_slot_bf16.data_ptr()) if is_bf16 else K_slot.data_ptr()
        u64[14].value = int(V_slot_bf16.data_ptr()) if is_bf16 else V_slot.data_ptr()
        u64[15].value = M_slot.data_ptr()
        u64[16].value = log_M_slot.data_ptr()
        u64[17].value = slot_starts.data_ptr()
        u64[18].value = slot_lens.data_ptr()
        u64[19].value = slot_ends.data_ptr()
        u64[20].value = slot_docs.data_ptr()
        u64[21].value = slot_frames.data_ptr()
        u64[22].value = dK_r.data_ptr()
        u64[23].value = dV_r.data_ptr()
        u64[24].value = dM_r.data_ptr()
        i32[0].value = B
        i32[1].value = T
        i32[2].value = T_q
        i32[3].value = H
        i32[4].value = has_qidx
        i32[5].value = has_dtop
        i32[6].value = dtype_code
        for i in range(25):
            pa[i] = sc.u64_addr[i]
        n_bwdkv_ints = 6 if is_bf16 else 7
        for j in range(n_bwdkv_ints):
            pa[25 + j] = sc.i32_addr[j]
        bwdkv_kname = "slot_attn_bwd_kv_bf16_tc_kernel" if is_bf16 else "slot_attn_bwd_kv_kernel"
        _launch_raw(funcs[bwdkv_kname], n_slot_blks, BH, 1, threads_kv, 1, 1, stream_ptr, pa)

        if accum["dK"] is None:
            accum["dK"] = dK_r
            accum["dV"] = dV_r
            accum["dM"] = dM_r
            accum["G_k"] = G_k_r
            accum["G_v"] = G_v_r
            accum["G_c"] = G_c_r
            accum["inv_om"] = inv_om_r
            accum["gv_is_bf16"] = gv_is_bf16
        else:
            accum["dK"].add_(dK_r)
            accum["dV"].add_(dV_r)
            accum["dM"].add_(dM_r)
            if accum["gv_is_bf16"]:
                accum["G_k"] = accum["G_k"].float()
                accum["G_v"] = accum["G_v"].float()
                accum["gv_is_bf16"] = 0
            accum["G_k"].add_(G_k_r.float() if gv_is_bf16 else G_k_r)
            accum["G_v"].add_(G_v_r.float() if gv_is_bf16 else G_v_r)
            accum["G_c"].add_(G_c_r)
            torch.maximum(accum["inv_om"], inv_om_r, out=accum["inv_om"])

        return (
            (dq_out if dt_q == io_dtype else dq_out.to(dtype=dt_q)) if ctx.needs_input_grad[0] else None,
            torch.zeros((1,), dtype=torch.float32, device=device) if ctx.needs_input_grad[1] else None,
            None, None, None, None,
            (d_sink_out if dt_ss == torch.float32 else d_sink_out.to(dtype=dt_ss)) if ctx.needs_input_grad[6] else None,
            (d_gamma_out if dt_sg == torch.float32 else d_gamma_out.to(dtype=dt_sg)) if ctx.needs_input_grad[7] else None,
            *none_tail,
        )


def slot_attend_cached(
    q: torch.Tensor,
    compressed_kv: dict[str, Any],
    doc_id: torch.Tensor,
    frame_id: torch.Tensor,
    sink_sigma: torch.Tensor,
    ssmax_gamma: torch.Tensor,
    *,
    query_indices: torch.Tensor | None = None,
    expand_beta0: torch.Tensor | None = None,
    expand_beta1: torch.Tensor | None = None,
    top_k: int = 4,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """直接读取 slot_compress_kv 缓存好的单一槽表，并将梯度原地累加回其 bwd_accum。"""
    del doc_id, frame_id  # 已绑定于 compressed_kv 缓存中
    out, t_st, t_ln, t_al, t_dp = _SlotAttendCachedNVRTC.apply(
        q,
        compressed_kv["open_tok"],
        compressed_kv["k_c"],
        compressed_kv["v_c"],
        compressed_kv["doc_i"],
        compressed_kv["frm_i"],
        sink_sigma,
        ssmax_gamma,
        query_indices,
        expand_beta0,
        expand_beta1,
        compressed_kv["head_offs"],
        compressed_kv["bh_flags"],
        compressed_kv["K_slot_bf16"],
        compressed_kv["V_slot_bf16"],
        compressed_kv["K_slot"],
        compressed_kv["V_slot"],
        compressed_kv["M_slot"],
        compressed_kv["log_M_slot"],
        compressed_kv["slot_starts"],
        compressed_kv["slot_lens"],
        compressed_kv["slot_ends"],
        compressed_kv["slot_disp"],
        compressed_kv["slot_docs"],
        compressed_kv["slot_frames"],
        compressed_kv["Tail_ckpt"],
        compressed_kv["b_flags"],
        compressed_kv["w_eff_buf"],
        compressed_kv["sorted_bh_list"],
        compressed_kv["meta"],
        int(top_k),
        compressed_kv["bwd_accum"],
    )
    aux = {
        "slot_starts": compressed_kv["slot_starts"],
        "slot_lens": compressed_kv["slot_lens"],
        "slot_disp": compressed_kv["slot_disp"],
        "slot_head_offs": compressed_kv["head_offs"],
        "top_slot_starts": t_st,
        "top_slot_lens": t_ln,
        "top_slot_alpha": t_al,
        "top_slot_disp": t_dp,
        "hard_rate_layer": compressed_kv["hard_rate_layer"],
        "hard_rate_per_head": compressed_kv["hard_rate_per_head"],
        "overflow_count": compressed_kv["overflow_count"],
    }
    return out, aux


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
    """每头弹性压槽全 MHA：CUDA 且 dh in (64, 128) 自动走两段式 NVRTC，否则回退 eager。"""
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
        and (1 <= int(top_k) <= 8)
        and q.dtype in (torch.float32, torch.bfloat16, torch.float16)
    ):
        comp = slot_compress_kv(
            k, v, u_b, w_raw, forced_open, rand_open, doc_id, frame_id,
            m_max=int(m_max), s_cap_ratio=float(s_cap_ratio),
        )
        return slot_attend_cached(
            q, comp, doc_id, frame_id, sink_sigma, ssmax_gamma,
            query_indices=query_indices,
            expand_beta0=expand_beta0,
            expand_beta1=expand_beta1,
            top_k=int(top_k),
        )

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
    active_mask: torch.Tensor | None = None,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """共享 MQA 原文微注意纯 PyTorch 参考实现（每查询严格因果隔离 + 空槽 + 中心化路由 STE + 可选 active_mask）。"""
    del group_size  # 数学结果严格与 group_size 无关
    B, T_q, H, D = q_raw.shape
    T = k_raw.shape[1]
    K = top_slot_starts.shape[3]
    device = q_raw.device
    out_dtype = q_raw.dtype
    if active_mask is not None and active_mask.shape != (B, T_q, H):
        raise ValueError(f"active_mask 形状必须为 {(B, T_q, H)}，得到 {tuple(active_mask.shape)}")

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
    amask_cpu = active_mask.to(torch.bool).detach().cpu().tolist() if active_mask is not None else None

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
                if qp < 0 or qp >= T or (amask_cpu is not None and not amask_cpu[b][iq][h]):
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
        active_mask: torch.Tensor | None,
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

        has_amask = 1 if active_mask is not None else 0
        if has_amask:
            amask_u8 = (
                active_mask
                if (active_mask.dtype in (torch.bool, torch.uint8) and active_mask.is_contiguous())
                else active_mask.to(dtype=torch.uint8).contiguous()
            )
            amask_ptr = int(amask_u8.data_ptr())
        else:
            amask_u8 = torch.empty(0, dtype=torch.uint8, device=device)
            amask_ptr = 0

        out = torch.empty((B, T_q, H, D), dtype=io_dtype, device=device)
        lse_out = torch.empty((B, T_q, H), dtype=torch.float32, device=device)
        null_prob = torch.empty((B, T_q, H), dtype=torch.float32, device=device)
        raw_counts = torch.empty((B, T_q, H), dtype=torch.int32, device=device)

        G = max(1, min(16, int(group_size)))
        cap_tok = max(1, min(96, int(max_raw_tokens)))

        if B > 0 and T > 0 and T_q > 0 and H > 0:
            maj, min_ = _device_cap(device)
            kern = _get_raw_kernels(maj, min_)
            funcs = kern["funcs"]
            stream_ptr = int(torch.cuda.current_stream(device).cuda_stream)
            n_grp = (T_q + G - 1) // G
            is_bf16 = (dtype_code == 1)

            sc = _get_scratch()
            u64, i32, pa = sc.u64, sc.i32, sc.ptrs_arr
            if is_bf16:
                stats_buf = torch.zeros((2,), dtype=torch.int32, device=device)
                raw_expand_ratio = torch.empty((), dtype=torch.float32, device=device)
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
                u64[13].value = stats_buf.data_ptr()
                u64[14].value = amask_ptr
                i32[0].value = B
                i32[1].value = T
                i32[2].value = T_q
                i32[3].value = H
                i32[4].value = K
                i32[5].value = cap_tok
                i32[6].value = G
                i32[7].value = has_amask
                for i in range(15):
                    pa[i] = sc.u64_addr[i]
                for j in range(8):
                    pa[15 + j] = sc.i32_addr[j]
                _launch_raw(funcs["raw_mqa_fwd_bf16_tc_kernel"], B * H * n_grp, 1, 1, 128, 1, 1, stream_ptr, pa)

                u64[0].value = stats_buf.data_ptr()
                u64[1].value = raw_expand_ratio.data_ptr()
                pa[0] = sc.u64_addr[0]
                pa[1] = sc.u64_addr[1]
                _launch_raw(funcs["raw_mqa_stats_finalize_kernel"], 1, 1, 1, 32, 1, 1, stream_ptr, pa)
            else:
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
                u64[13].value = amask_ptr
                i32[0].value = B
                i32[1].value = T
                i32[2].value = T_q
                i32[3].value = H
                i32[4].value = K
                i32[5].value = cap_tok
                i32[6].value = G
                i32[7].value = dtype_code
                i32[8].value = has_amask
                for i in range(14):
                    pa[i] = sc.u64_addr[i]
                for j in range(9):
                    pa[14 + j] = sc.i32_addr[j]
                _launch_raw(funcs["raw_mqa_fwd_kernel"], B * H * n_grp, 1, 1, 128, 1, 1, stream_ptr, pa)

                valid_mask = ((qp_i >= 0) & (qp_i < T)).unsqueeze(-1).expand(B, T_q, H)
                if has_amask:
                    valid_mask = valid_mask & (amask_u8 != 0)
                valid_q_f = valid_mask.float()
                exp_q_f = ((raw_counts > 0) & valid_mask).float()
                raw_expand_ratio = exp_q_f.sum() / valid_q_f.sum().clamp_min(1.0)
        else:
            out.zero_()
            null_prob.fill_(1.0)
            raw_counts.zero_()
            raw_expand_ratio = torch.zeros((), dtype=torch.float32, device=device)

        ctx.mark_non_differentiable(raw_expand_ratio, raw_counts, null_prob)
        ctx.save_for_backward(q_c, k_c, v_c, ts_i, tl_i, ta_f, qp_i, doc_i, frm_i, th_f, out, lse_out, amask_u8)
        ctx.meta = (
            B, T, T_q, H, D, K, float(lambda_route), cap_tok, G, dtype_code, io_dtype, has_amask,
            k_raw.dtype, v_raw.dtype, top_slot_alpha.dtype, theta_raw.dtype,
        )
        return out, raw_expand_ratio, raw_counts, null_prob

    @staticmethod
    def backward(ctx, grad_out, _g1, _g2, _g3):
        q_c, k_c, v_c, ts_i, tl_i, ta_f, qp_i, doc_i, frm_i, th_f, out, lse_in, amask_u8 = ctx.saved_tensors
        (
            B, T, T_q, H, D, K, lam, cap_tok, G, dtype_code, io_dtype, has_amask,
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
                None, None, None, None,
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
        amask_ptr = int(amask_u8.data_ptr()) if has_amask else 0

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
        u64[18].value = amask_ptr
        i32[0].value = B
        i32[1].value = T
        i32[2].value = T_q
        i32[3].value = H
        i32[4].value = K
        f32[0].value = lam
        i32[5].value = cap_tok
        i32[6].value = G
        i32[7].value = dtype_code
        i32[8].value = has_amask

        for i in range(19):
            pa[i] = sc.u64_addr[i]
        pa[19] = sc.i32_addr[0]
        pa[20] = sc.i32_addr[1]
        pa[21] = sc.i32_addr[2]
        pa[22] = sc.i32_addr[3]
        pa[23] = sc.i32_addr[4]
        pa[24] = sc.f32_addr[0]
        pa[25] = sc.i32_addr[5]
        is_bf16 = (dtype_code == 1)
        pa[26] = sc.i32_addr[6]
        if is_bf16:
            pa[27] = sc.i32_addr[8]
            _launch_raw(funcs["raw_mqa_bwd_bf16_tc_kernel"], B * H * n_grp, 1, 1, 128, 1, 1, stream_ptr, pa)
        else:
            pa[27] = sc.i32_addr[7]
            pa[28] = sc.i32_addr[8]
            _launch_raw(funcs["raw_mqa_bwd_kernel"], B * H * n_grp, 1, 1, 128, 1, 1, stream_ptr, pa)

        return (
            dq_out if ctx.needs_input_grad[0] else None,
            (dk_acc if dt_k == torch.float32 else dk_acc.to(dtype=dt_k)) if ctx.needs_input_grad[1] else None,
            (dv_acc if dt_v == torch.float32 else dv_acc.to(dtype=dt_v)) if ctx.needs_input_grad[2] else None,
            None, None,
            (d_top_alpha if dt_ta == torch.float32 else d_top_alpha.to(dtype=dt_ta)) if ctx.needs_input_grad[5] else None,
            None, None, None,
            (d_theta if dt_th == torch.float32 else d_theta.to(dtype=dt_th)) if ctx.needs_input_grad[9] else None,
            None, None, None, None,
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
    active_mask: torch.Tensor | None = None,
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
    if active_mask is not None and active_mask.shape != (B, T_q, H):
        raise ValueError(f"active_mask 形状必须为 {(B, T_q, H)}，得到 {tuple(active_mask.shape)}")

    if (
        q_raw.is_cuda
        and D == 64
        and K <= 16
        and 1 <= max_raw_tokens <= 96
        and 1 <= group_size <= 16
        and q_raw.dtype in (torch.float32, torch.bfloat16, torch.float16)
    ):
        out, ratio, counts, null_p = _RawMQAMicroAttnNVRTC.apply(
            q_raw, k_raw, v_raw, top_slot_starts, top_slot_lens, top_slot_alpha,
            query_pos, doc_id, frame_id, theta_raw,
            float(lambda_route), int(max_raw_tokens), int(group_size), active_mask,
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
        active_mask=active_mask,
    )


# ---------------------------------------------------------------------------
# Fused NVRTC Slot KV Gate Prep: fused_slot_prepare_kv_gate_nvrtc
# ---------------------------------------------------------------------------

def _slot_prepare_kv_gate_eager(
    x_kv: torch.Tensor,
    k: torch.Tensor,
    eta_tilde: torch.Tensor,
    doc_id: torch.Tensor,
    frame_id: torch.Tensor,
    modality_id: torch.Tensor,
    w_b_weight: torch.Tensor,
    w_eta0_weight: torch.Tensor,
    w_eta1_weight: torch.Tensor,
    w_s: torch.Tensor,
    w_w_weight: torch.Tensor,
    w_w_bias: torch.Tensor,
    bias_layer: torch.Tensor,
    delta_b: torch.Tensor,
    *,
    enable_slot_compression: bool = True,
    record_stats: bool = True,
    step_nonforced_cnt: torch.Tensor | None = None,
    step_nonforced_hard: torch.Tensor | None = None,
    last_tanh_sat_frac: torch.Tensor | None = None,
    last_ambig_frac: torch.Tensor | None = None,
    detach_s_raw_inputs: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    B, T, d = x_kv.shape
    H = k.shape[2]
    device = x_kv.device

    if B == 0 or T == 0 or H == 0:
        u_b = torch.empty((B, T, H), dtype=torch.float32, device=device)
        w_raw = torch.empty((B, T, H), dtype=torch.float32, device=device)
        forced_open = torch.empty((B, T, H), dtype=torch.bool, device=device)
        return u_b, w_raw, forced_open

    same_doc = torch.cat(
        [torch.zeros((B, 1), dtype=torch.bool, device=device), (doc_id[:, 1:] == doc_id[:, :-1])],
        dim=1,
    )
    same_frame = torch.cat(
        [torch.zeros((B, 1), dtype=torch.bool, device=device), (frame_id[:, 1:] == frame_id[:, :-1])],
        dim=1,
    )
    same_mod = torch.cat(
        [torch.zeros((B, 1), dtype=torch.bool, device=device), (modality_id[:, 1:] == modality_id[:, :-1])],
        dim=1,
    )
    boundary = (~same_doc) | (~same_frame) | (~same_mod)
    if not enable_slot_compression:
        forced_open = torch.ones((B, T, H), dtype=torch.bool, device=device)
    else:
        forced_open = boundary.unsqueeze(-1).expand(B, T, H)

    x_norm = torch.nn.functional.rms_norm(x_kv.float(), (d,), eps=1e-6)
    x_gate = x_norm.detach() if detach_s_raw_inputs else x_norm
    k_gate = k.detach().float() if detach_s_raw_inputs else k.float()
    eta_f = eta_tilde.detach().float() if detach_s_raw_inputs else eta_tilde.float()
    same_seg = (same_doc & same_frame & same_mod).unsqueeze(-1)
    eta_prev = torch.where(
        same_seg,
        torch.cat([torch.zeros((B, 1, H), dtype=torch.float32, device=device), eta_f[:, :-1]], dim=1),
        torch.zeros_like(eta_f),
    )
    k_unit = torch.nn.functional.normalize(k_gate, dim=-1, eps=1e-6)
    k_prev = torch.cat([torch.zeros((B, 1, H, k.shape[3]), dtype=torch.float32, device=device), k_unit[:, :-1]], dim=1)
    cos_diff = torch.where(same_seg, 1.0 - (k_unit * k_prev).sum(dim=-1), torch.zeros_like(eta_f))

    inv_sqrt_d = 1.0 / math.sqrt(float(d))
    w_b_out = torch.nn.functional.linear(x_gate, w_b_weight.float()) * inv_sqrt_d
    w_eta0_out = torch.nn.functional.linear(eta_f, w_eta0_weight.float())
    w_eta1_out = torch.nn.functional.linear(eta_prev, w_eta1_weight.float())
    s_raw = w_b_out + w_eta0_out + w_eta1_out + w_s.float().view(1, 1, H) * cos_diff + delta_b.float().view(1, 1, H)

    C = 6.0
    u_b = C * torch.tanh(s_raw / C) + bias_layer.float()
    w_raw = torch.nn.functional.linear(x_norm, w_w_weight.float(), w_w_bias.float())

    if record_stats:
        upd_step_eager = torch.is_grad_enabled() and enable_slot_compression
        with torch.no_grad():
            if upd_step_eager:
                nonforced = ~forced_open
                if step_nonforced_cnt is not None:
                    step_nonforced_cnt.add_(nonforced[:, :, 0].sum().float().to(dtype=step_nonforced_cnt.dtype))
                if step_nonforced_hard is not None:
                    step_nonforced_hard.add_(((u_b.detach() >= 0.0) & nonforced).sum(dim=(0, 1)).float().to(dtype=step_nonforced_hard.dtype))
            if last_tanh_sat_frac is not None:
                last_tanh_sat_frac.copy_(((s_raw.detach().abs() / C) > 2.0).float().mean().to(dtype=last_tanh_sat_frac.dtype))
            if last_ambig_frac is not None:
                p_b = torch.sigmoid(u_b.detach())
                last_ambig_frac.copy_(((p_b >= 0.4) & (p_b <= 0.6)).float().mean().to(dtype=last_ambig_frac.dtype))

    return u_b, w_raw, forced_open


class _FusedSlotPrepareKVGateNVRTC(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        x_kv: torch.Tensor,
        k: torch.Tensor,
        eta_tilde: torch.Tensor,
        doc_id: torch.Tensor,
        frame_id: torch.Tensor,
        modality_id: torch.Tensor,
        w_b_weight: torch.Tensor,
        w_eta0_weight: torch.Tensor,
        w_eta1_weight: torch.Tensor,
        w_s: torch.Tensor,
        w_w_weight: torch.Tensor,
        w_w_bias: torch.Tensor,
        bias_layer: torch.Tensor,
        delta_b: torch.Tensor,
        enable_slot_compression: bool,
        record_stats: bool,
        grad_enabled: bool,
        step_nonforced_cnt: torch.Tensor | None,
        step_nonforced_hard: torch.Tensor | None,
        last_tanh_sat_frac: torch.Tensor | None,
        last_ambig_frac: torch.Tensor | None,
        detach_s_raw_inputs: bool = False,
    ):
        B, T, d = x_kv.shape
        H, dh = k.shape[2], k.shape[3]
        device = x_kv.device

        x_c = x_kv if x_kv.is_contiguous() else x_kv.contiguous()
        k_c = k if k.is_contiguous() else k.contiguous()
        eta_f = eta_tilde if (eta_tilde.dtype == torch.float32 and eta_tilde.is_contiguous()) else eta_tilde.to(dtype=torch.float32).contiguous()
        doc_c = doc_id if (doc_id.dtype in (torch.int32, torch.int64) and doc_id.is_contiguous()) else doc_id.to(dtype=torch.int64).contiguous()
        frm_c = frame_id if (frame_id.dtype in (torch.int32, torch.int64) and frame_id.is_contiguous()) else frame_id.to(dtype=torch.int64).contiguous()
        mod_c = modality_id if (modality_id.dtype in (torch.int32, torch.int64) and modality_id.is_contiguous()) else modality_id.to(dtype=torch.int64).contiguous()
        wb_f = w_b_weight if (w_b_weight.dtype == torch.float32 and w_b_weight.is_contiguous()) else w_b_weight.to(dtype=torch.float32).contiguous()
        we0_f = w_eta0_weight if (w_eta0_weight.dtype == torch.float32 and w_eta0_weight.is_contiguous()) else w_eta0_weight.to(dtype=torch.float32).contiguous()
        we1_f = w_eta1_weight if (w_eta1_weight.dtype == torch.float32 and w_eta1_weight.is_contiguous()) else w_eta1_weight.to(dtype=torch.float32).contiguous()
        ws_f = w_s if (w_s.dtype == torch.float32 and w_s.is_contiguous()) else w_s.to(dtype=torch.float32).contiguous()
        ww_f = w_w_weight if (w_w_weight.dtype == torch.float32 and w_w_weight.is_contiguous()) else w_w_weight.to(dtype=torch.float32).contiguous()
        wwb_f = w_w_bias if (w_w_bias.dtype == torch.float32 and w_w_bias.is_contiguous()) else w_w_bias.to(dtype=torch.float32).contiguous()
        bl_f = bias_layer if (bias_layer.dtype == torch.float32 and bias_layer.is_contiguous()) else bias_layer.to(dtype=torch.float32).contiguous()
        db_f = delta_b if (delta_b.dtype == torch.float32 and delta_b.is_contiguous()) else delta_b.to(dtype=torch.float32).contiguous()

        u_b = torch.empty((B, T, H), dtype=torch.float32, device=device)
        w_raw = torch.empty((B, T, H), dtype=torch.float32, device=device)
        forced_open = torch.empty((B, T, H), dtype=torch.bool, device=device)
        s_raw = torch.empty((B, T, H), dtype=torch.float32, device=device)
        same_seg = torch.empty((B, T), dtype=torch.uint8, device=device)

        x_code = _dtype_to_code(x_c.dtype)
        k_code = _dtype_to_code(k_c.dtype)
        maj, min_ = _device_cap(device)
        kern = _get_prep_kernels(maj, min_)
        funcs = kern["funcs"]
        stream_ptr = int(torch.cuda.current_stream(device).cuda_stream)
        sc = _get_scratch()
        u64, i32, pa = sc.u64, sc.i32, sc.ptrs_arr

        upd_step = bool(
            record_stats
            and grad_enabled
            and enable_slot_compression
            and (step_nonforced_cnt is not None or step_nonforced_hard is not None)
        )
        upd_last = bool(record_stats and (last_tanh_sat_frac is not None or last_ambig_frac is not None))
        do_stats = 1 if (upd_step or upd_last) else 0
        if do_stats:
            stats_acc = torch.zeros((H + 3,), dtype=torch.int32, device=device)
            stats_ptr = int(stats_acc.data_ptr())
        else:
            stats_acc = torch.empty(0, dtype=torch.int32, device=device)
            stats_ptr = 0

        grid = max(1, min((B * T + 3) // 4, max(32, kern["sm_count"] * 4)))
        u64[0].value = x_c.data_ptr()
        u64[1].value = k_c.data_ptr()
        u64[2].value = eta_f.data_ptr()
        u64[3].value = doc_c.data_ptr()
        u64[4].value = frm_c.data_ptr()
        u64[5].value = mod_c.data_ptr()
        u64[6].value = wb_f.data_ptr()
        u64[7].value = we0_f.data_ptr()
        u64[8].value = we1_f.data_ptr()
        u64[9].value = ws_f.data_ptr()
        u64[10].value = ww_f.data_ptr()
        u64[11].value = wwb_f.data_ptr()
        u64[12].value = bl_f.data_ptr()
        u64[13].value = db_f.data_ptr()
        u64[14].value = u_b.data_ptr()
        u64[15].value = w_raw.data_ptr()
        u64[16].value = forced_open.data_ptr()
        u64[17].value = s_raw.data_ptr()
        u64[18].value = same_seg.data_ptr()
        u64[19].value = stats_ptr
        i32[0].value = B
        i32[1].value = T
        i32[2].value = d
        i32[3].value = H
        i32[4].value = dh
        i32[5].value = x_code
        i32[6].value = k_code
        i32[7].value = 1 if doc_c.dtype == torch.int64 else 0
        i32[8].value = 1 if frm_c.dtype == torch.int64 else 0
        i32[9].value = 1 if mod_c.dtype == torch.int64 else 0
        i32[10].value = 1 if enable_slot_compression else 0
        i32[11].value = do_stats
        for i in range(20):
            pa[i] = sc.u64_addr[i]
        for j in range(12):
            pa[20 + j] = sc.i32_addr[j]
        _launch_raw(funcs["slot_prepare_kv_gate_fwd_kernel"], grid, 1, 1, 128, 1, 1, stream_ptr, pa)

        if do_stats:
            with torch.no_grad():
                u64[0].value = stats_ptr
                u64[1].value = int(step_nonforced_cnt.data_ptr()) if (upd_step and step_nonforced_cnt is not None and step_nonforced_cnt.dtype == torch.float32) else 0
                u64[2].value = int(step_nonforced_hard.data_ptr()) if (upd_step and step_nonforced_hard is not None and step_nonforced_hard.dtype == torch.float32) else 0
                u64[3].value = int(last_tanh_sat_frac.data_ptr()) if (upd_last and last_tanh_sat_frac is not None and last_tanh_sat_frac.dtype == torch.float32) else 0
                u64[4].value = int(last_ambig_frac.data_ptr()) if (upd_last and last_ambig_frac is not None and last_ambig_frac.dtype == torch.float32) else 0
                i32[0].value = H
                u64[5].value = int(B * T * H)
                i32[1].value = 1 if upd_step else 0
                i32[2].value = 1 if upd_last else 0
                pa[0] = sc.u64_addr[0]
                pa[1] = sc.u64_addr[1]
                pa[2] = sc.u64_addr[2]
                pa[3] = sc.u64_addr[3]
                pa[4] = sc.u64_addr[4]
                pa[5] = sc.i32_addr[0]
                pa[6] = sc.u64_addr[5]
                pa[7] = sc.i32_addr[1]
                pa[8] = sc.i32_addr[2]
                _launch_raw(funcs["slot_prepare_stats_finalize_kernel"], 1, 1, 1, 32, 1, 1, stream_ptr, pa)
                # Graceful dtype fallback if caller supplied non-FP32 stat buffers
                if upd_step and step_nonforced_cnt is not None and step_nonforced_cnt.dtype != torch.float32:
                    step_nonforced_cnt.add_(stats_acc[H].to(dtype=step_nonforced_cnt.dtype))
                if upd_step and step_nonforced_hard is not None and step_nonforced_hard.dtype != torch.float32:
                    step_nonforced_hard.add_(stats_acc[:H].to(dtype=step_nonforced_hard.dtype))
                if upd_last and last_tanh_sat_frac is not None and last_tanh_sat_frac.dtype != torch.float32:
                    last_tanh_sat_frac.copy_((stats_acc[H + 1].float() / float(B * T * H)).to(dtype=last_tanh_sat_frac.dtype))
                if upd_last and last_ambig_frac is not None and last_ambig_frac.dtype != torch.float32:
                    last_ambig_frac.copy_((stats_acc[H + 2].float() / float(B * T * H)).to(dtype=last_ambig_frac.dtype))

        ctx.set_materialize_grads(False)
        ctx.mark_non_differentiable(forced_open)
        ctx.save_for_backward(x_c, k_c, eta_f, wb_f, we0_f, we1_f, ws_f, ww_f, s_raw, same_seg)
        ctx.meta = (
            B, T, d, H, dh, x_code, k_code,
            x_kv.dtype, k.dtype, eta_tilde.dtype,
            w_b_weight.dtype, w_eta0_weight.dtype, w_eta1_weight.dtype,
            w_s.dtype, w_w_weight.dtype, w_w_bias.dtype, bias_layer.dtype, delta_b.dtype,
            bool(detach_s_raw_inputs),
        )
        return u_b, w_raw, forced_open

    @staticmethod
    def backward(ctx, grad_u_b, grad_w_raw, _grad_fo):
        x_c, k_c, eta_f, wb_f, we0_f, we1_f, ws_f, ww_f, s_raw, same_seg = ctx.saved_tensors
        (
            B, T, d, H, dh, x_code, k_code,
            dt_x, dt_k, dt_eta, dt_wb, dt_we0, dt_we1, dt_ws, dt_ww, dt_wwb, dt_bl, dt_db,
            detach_s_raw_inputs,
        ) = ctx.meta
        device = x_c.device

        needs = ctx.needs_input_grad
        req_dx, req_dk, req_deta = needs[0], needs[1], needs[2]
        req_dwb, req_dwe0, req_dwe1 = needs[6], needs[7], needs[8]
        req_dws, req_dww, req_dwwb = needs[9], needs[10], needs[11]
        req_dbl, req_ddb = needs[12], needs[13]

        has_gu = 1 if grad_u_b is not None else 0
        has_gw = 1 if grad_w_raw is not None else 0
        gu_f = (grad_u_b if (grad_u_b.dtype == torch.float32 and grad_u_b.is_contiguous()) else grad_u_b.to(dtype=torch.float32).contiguous()) if has_gu else torch.empty(0, dtype=torch.float32, device=device)
        gw_f = (grad_w_raw if (grad_w_raw.dtype == torch.float32 and grad_w_raw.is_contiguous()) else grad_w_raw.to(dtype=torch.float32).contiguous()) if has_gw else torch.empty(0, dtype=torch.float32, device=device)

        eff_req_dx = req_dx and (has_gw or (has_gu and not detach_s_raw_inputs))
        eff_req_deta = req_deta and (not detach_s_raw_inputs)
        eff_req_dk = req_dk and (not detach_s_raw_inputs)

        maj, min_ = _device_cap(device)
        kern = _get_prep_kernels(maj, min_)
        funcs = kern["funcs"]
        stream_ptr = int(torch.cuda.current_stream(device).cuda_stream)
        sc = _get_scratch()
        u64, i32, pa = sc.u64, sc.i32, sc.ptrs_arr

        d_x = torch.empty_like(x_c) if eff_req_dx else None
        d_eta = torch.empty((B, T, H), dtype=torch.float32, device=device) if (eff_req_deta and has_gu) else None
        d_wb = torch.zeros((H, d), dtype=torch.float32, device=device) if (req_dwb and has_gu) else None
        d_we0 = torch.zeros((H, H), dtype=torch.float32, device=device) if (req_dwe0 and has_gu) else None
        d_we1 = torch.zeros((H, H), dtype=torch.float32, device=device) if (req_dwe1 and has_gu) else None
        d_ww = torch.zeros((H, d), dtype=torch.float32, device=device) if (req_dww and has_gw) else None
        d_wwb = torch.zeros((H,), dtype=torch.float32, device=device) if (req_dwwb and has_gw) else None
        d_bl = torch.zeros((), dtype=torch.float32, device=device) if (req_dbl and has_gu) else None
        d_db = torch.zeros((H,), dtype=torch.float32, device=device) if (req_ddb and has_gu) else None

        req_mask = (
            (1 if d_x is not None else 0)
            | (2 if d_eta is not None else 0)
            | (4 if d_wb is not None else 0)
            | (8 if d_we0 is not None else 0)
            | (16 if d_we1 is not None else 0)
            | (32 if d_ww is not None else 0)
            | (64 if d_wwb is not None else 0)
            | (128 if d_bl is not None else 0)
            | (256 if d_db is not None else 0)
            | (512 if detach_s_raw_inputs else 0)
        )

        if (req_mask & 511) != 0:
            grid_x = max(1, min(B * T, max(32, kern["sm_count"] * 4)))
            u64[0].value = x_c.data_ptr()
            u64[1].value = eta_f.data_ptr()
            u64[2].value = wb_f.data_ptr()
            u64[3].value = we0_f.data_ptr()
            u64[4].value = we1_f.data_ptr()
            u64[5].value = ww_f.data_ptr()
            u64[6].value = s_raw.data_ptr()
            u64[7].value = same_seg.data_ptr()
            u64[8].value = int(gu_f.data_ptr()) if has_gu else 0
            u64[9].value = int(gw_f.data_ptr()) if has_gw else 0
            u64[10].value = int(d_x.data_ptr()) if d_x is not None else 0
            u64[11].value = int(d_eta.data_ptr()) if d_eta is not None else 0
            u64[12].value = int(d_wb.data_ptr()) if d_wb is not None else 0
            u64[13].value = int(d_we0.data_ptr()) if d_we0 is not None else 0
            u64[14].value = int(d_we1.data_ptr()) if d_we1 is not None else 0
            u64[15].value = int(d_ww.data_ptr()) if d_ww is not None else 0
            u64[16].value = int(d_wwb.data_ptr()) if d_wwb is not None else 0
            u64[17].value = int(d_bl.data_ptr()) if d_bl is not None else 0
            u64[18].value = int(d_db.data_ptr()) if d_db is not None else 0
            i32[0].value = B
            i32[1].value = T
            i32[2].value = d
            i32[3].value = H
            i32[4].value = x_code
            i32[5].value = has_gu
            i32[6].value = has_gw
            i32[7].value = req_mask
            for i in range(19):
                pa[i] = sc.u64_addr[i]
            for j in range(8):
                pa[19 + j] = sc.i32_addr[j]
            _launch_raw(funcs["slot_prepare_kv_gate_bwd_x_kernel"], grid_x, 1, 1, 128, 1, 1, stream_ptr, pa)
        elif d_x is not None:
            d_x.zero_()
            if d_eta is not None:
                d_eta.zero_()
        elif d_eta is not None:
            d_eta.zero_()

        d_k = torch.empty_like(k_c) if (eff_req_dk and has_gu) else None
        d_ws = torch.zeros((H,), dtype=torch.float32, device=device) if (req_dws and has_gu) else None
        if d_k is not None or d_ws is not None:
            grid_k = max(1, min((B * T + 3) // 4, max(32, kern["sm_count"] * 8)))
            u64[0].value = k_c.data_ptr()
            u64[1].value = ws_f.data_ptr()
            u64[2].value = s_raw.data_ptr()
            u64[3].value = same_seg.data_ptr()
            u64[4].value = int(gu_f.data_ptr())
            u64[5].value = int(d_k.data_ptr()) if d_k is not None else 0
            u64[6].value = int(d_ws.data_ptr()) if d_ws is not None else 0
            i32[0].value = B
            i32[1].value = T
            i32[2].value = H
            i32[3].value = dh
            i32[4].value = k_code
            i32[5].value = 1 if eff_req_dk else 0
            i32[6].value = 1 if req_dws else 0
            for i in range(7):
                pa[i] = sc.u64_addr[i]
            for j in range(7):
                pa[7 + j] = sc.i32_addr[j]
            _launch_raw(funcs["slot_prepare_kv_gate_bwd_k_kernel"], grid_k, 1, 1, 128, 1, 1, stream_ptr, pa)
        elif d_k is not None:
            d_k.zero_()

        return (
            (d_x if dt_x == x_c.dtype else d_x.to(dtype=dt_x)) if d_x is not None else None,
            (d_k if dt_k == k_c.dtype else d_k.to(dtype=dt_k)) if d_k is not None else None,
            (d_eta if dt_eta == torch.float32 else d_eta.to(dtype=dt_eta)) if d_eta is not None else None,
            None, None, None,
            (d_wb if dt_wb == torch.float32 else d_wb.to(dtype=dt_wb)) if d_wb is not None else None,
            (d_we0 if dt_we0 == torch.float32 else d_we0.to(dtype=dt_we0)) if d_we0 is not None else None,
            (d_we1 if dt_we1 == torch.float32 else d_we1.to(dtype=dt_we1)) if d_we1 is not None else None,
            (d_ws if dt_ws == torch.float32 else d_ws.to(dtype=dt_ws)) if d_ws is not None else None,
            (d_ww if dt_ww == torch.float32 else d_ww.to(dtype=dt_ww)) if d_ww is not None else None,
            (d_wwb if dt_wwb == torch.float32 else d_wwb.to(dtype=dt_wwb)) if d_wwb is not None else None,
            (d_bl if dt_bl == torch.float32 else d_bl.to(dtype=dt_bl)) if d_bl is not None else None,
            (d_db if dt_db == torch.float32 else d_db.to(dtype=dt_db)) if d_db is not None else None,
            None, None, None, None, None, None, None, None,
        )


def fused_slot_prepare_kv_gate_nvrtc(
    x_kv: torch.Tensor,          # [B, T, d] BF16/FP32
    k: torch.Tensor,             # [B, T, H, dh] BF16/FP32 (already k_normed)
    eta_tilde: torch.Tensor,     # [B, T, H] FP32
    doc_id: torch.Tensor,        # [B, T] int32/int64
    frame_id: torch.Tensor | None,  # [B, T] int32/int64 or None (pure causal -> -1)
    modality_id: torch.Tensor,   # [B, T] int32/int64
    w_b_weight: torch.Tensor,    # [H, d] FP32
    w_eta0_weight: torch.Tensor, # [H, H] FP32
    w_eta1_weight: torch.Tensor, # [H, H] FP32
    w_s: torch.Tensor,           # [H] FP32
    w_w_weight: torch.Tensor,    # [H, d] FP32
    w_w_bias: torch.Tensor,      # [H] FP32
    bias_layer: torch.Tensor,    # [] FP32
    delta_b: torch.Tensor,       # [H] FP32
    *,
    enable_slot_compression: bool = True,
    record_stats: bool = True,
    step_nonforced_cnt: torch.Tensor | None = None,
    step_nonforced_hard: torch.Tensor | None = None,
    last_tanh_sat_frac: torch.Tensor | None = None,
    last_ambig_frac: torch.Tensor | None = None,
    detach_s_raw_inputs: bool = False,
    force_eager: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """融合 SlotElasticAttention.prepare_kv_cache 的边界检测、RMSNorm、线性、cos_diff、门控与统计更新。"""
    B, T, d = x_kv.shape
    H, dh = k.shape[2], k.shape[3]
    if frame_id is None:
        frame_id = torch.full_like(doc_id, -1)
    if (
        not force_eager
        and x_kv.is_cuda
        and B > 0
        and T > 0
        and 1 <= H <= 8
        and 1 <= d <= 512
        and 1 <= dh <= 128
        and x_kv.dtype in (torch.float32, torch.bfloat16, torch.float16)
        and k.dtype in (torch.float32, torch.bfloat16, torch.float16)
        and slot_mha_available()
    ):
        return _FusedSlotPrepareKVGateNVRTC.apply(
            x_kv, k, eta_tilde, doc_id, frame_id, modality_id,
            w_b_weight, w_eta0_weight, w_eta1_weight, w_s, w_w_weight, w_w_bias,
            bias_layer, delta_b,
            bool(enable_slot_compression), bool(record_stats), bool(torch.is_grad_enabled()),
            step_nonforced_cnt, step_nonforced_hard, last_tanh_sat_frac, last_ambig_frac,
            bool(detach_s_raw_inputs),
        )
    return _slot_prepare_kv_gate_eager(
        x_kv, k, eta_tilde, doc_id, frame_id, modality_id,
        w_b_weight, w_eta0_weight, w_eta1_weight, w_s, w_w_weight, w_w_bias,
        bias_layer, delta_b,
        enable_slot_compression=enable_slot_compression,
        record_stats=record_stats,
        step_nonforced_cnt=step_nonforced_cnt,
        step_nonforced_hard=step_nonforced_hard,
        last_tanh_sat_frac=last_tanh_sat_frac,
        last_ambig_frac=last_ambig_frac,
        detach_s_raw_inputs=detach_s_raw_inputs,
    )




# ---------------------------------------------------------------------------
# v0.4.0 L2 零参数固定 16 槽章页打包 + [k_min, k_max] 包围盒 + 单 Softmax 热/两跳核
# ---------------------------------------------------------------------------

_L2_CUDA_SOURCE = _COMMON_IO_HEADER + r"""
#ifndef HEAD_DIM
#define HEAD_DIM 64
#endif

#ifndef TOP_K
#define TOP_K 4
#endif

#define MAX_TOP_K2 64

static __device__ __forceinline__ void l2_reconstruct_open_tail_warp(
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
    int need_Q,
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
        if ((b_flags[bht] & 3) != 0) {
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
        out_m += weff;
        if (need_Q) {
            const float kn2 = warp_sum_32(k2_sum);
            out_Q += weff * kn2;
        }
        out_len += 1;
    }
}

static __device__ __forceinline__ int l2_compute_nvis_causal(
    const int* __restrict__ doc_id,
    int b,
    int T,
    int q_pos,
    int q_doc
) {
    int lo_d = 0, hi_d = q_pos;
    const long long base = (long long)b * T;
    while (lo_d < hi_d) {
        const int mid = (lo_d + hi_d) >> 1;
        if (doc_id[base + mid] == q_doc) hi_d = mid;
        else lo_d = mid + 1;
    }
    return max(1, q_pos - lo_d + 1);
}

static __device__ __forceinline__ void l2_topk_insert_sorted(
    signed char* t_sgn,
    float* t_key,
    float* t_lgt,
    int* t_st,
    int* t_ln,
    float* t_dp,
    signed char cand_sgn,
    float cand_key,
    float cand_lgt,
    int cand_st,
    int cand_ln,
    float cand_dp
) {
    int pos = TOP_K;
    #pragma unroll
    for (int r = TOP_K - 1; r >= 0; --r) {
        const signed char rs = t_sgn[r];
        const float rk = t_key[r];
        const int rst = t_st[r];
        bool better = false;
        if (cand_sgn != rs) {
            better = (cand_sgn > rs);
        } else if (cand_sgn > 0) {
            better = (cand_key > rk) || (cand_key == rk && cand_st < rst);
        } else if (cand_sgn < 0) {
            better = (cand_key < rk) || (cand_key == rk && cand_st < rst);
        } else {
            better = (cand_st < rst);
        }
        if (better) pos = r;
    }
    if (pos < TOP_K) {
        #pragma unroll
        for (int r = TOP_K - 1; r > 0; --r) {
            if (r > pos) {
                t_sgn[r] = t_sgn[r - 1];
                t_key[r] = t_key[r - 1];
                t_lgt[r] = t_lgt[r - 1];
                t_st[r] = t_st[r - 1];
                t_ln[r] = t_ln[r - 1];
                t_dp[r] = t_dp[r - 1];
            }
        }
        t_sgn[pos] = cand_sgn;
        t_key[pos] = cand_key;
        t_lgt[pos] = cand_lgt;
        t_st[pos] = cand_st;
        t_ln[pos] = cand_ln;
        t_dp[pos] = cand_dp;
    }
}

// Kernel L2-1: 按文档边界与固定 page_size 或自适应 PageGate 统计每个 (b, h) 的章页数
extern "C" __global__ __launch_bounds__(128) void l2_plan_pages_kernel(
    const int* __restrict__ slot_docs,
    const int* __restrict__ head_offs,
    const float* __restrict__ page_open_prob,
    const unsigned char* __restrict__ page_forced_open,
    const unsigned char* __restrict__ page_rand_open,
    int* __restrict__ page_counts,
    int BH,
    int max_slots,
    int adaptive,
    int has_forced,
    int has_rand
) {
    const int bh = blockIdx.x * 128 + threadIdx.x;
    if (bh >= BH) return;
    const int s0 = head_offs[bh];
    const int s1 = head_offs[bh + 1];
    int n_pages = 0;
    int cnt = 0;
    int cur_doc = -0x7fffffff;
    for (int s = s0; s < s1; ++s) {
        const int sd = slot_docs[s];
        bool open_new = (cnt == 0) || (cnt >= max_slots) || (sd != cur_doc);
        if (!open_new && adaptive) {
            const bool f_in = has_forced && (page_forced_open[s] != 0);
            const bool r_in = has_rand && (page_rand_open[s] != 0);
            const bool p_hi = (page_open_prob[s] >= 0.5f);
            if (f_in || r_in || p_hi) open_new = true;
        }
        if (open_new) {
            n_pages += 1;
            cnt = 1;
            cur_doc = sd;
        } else {
            cnt += 1;
        }
    }
    page_counts[bh] = n_pages;
}

// Kernel L2-2: 写入每页元数据 (page_slot_start, page_slot_cnt, page_docs, page_bh, page_close_pos, page_hard_open, page_ste_eligible)
extern "C" __global__ __launch_bounds__(128) void l2_fill_page_meta_kernel(
    const int* __restrict__ slot_docs,
    const int* __restrict__ slot_ends,
    const int* __restrict__ head_offs,
    const int* __restrict__ page_head_offs,
    const float* __restrict__ page_open_prob,
    const unsigned char* __restrict__ page_forced_open,
    const unsigned char* __restrict__ page_rand_open,
    int* __restrict__ page_slot_start,
    int* __restrict__ page_slot_cnt,
    int* __restrict__ page_docs,
    int* __restrict__ page_bh,
    int* __restrict__ page_close_pos,
    unsigned char* __restrict__ page_hard_open,
    unsigned char* __restrict__ page_ste_eligible,
    int BH,
    int max_slots,
    int adaptive,
    int has_slot_ends,
    int has_forced,
    int has_rand
) {
    const int bh = blockIdx.x * 128 + threadIdx.x;
    if (bh >= BH) return;
    const int s0 = head_offs[bh];
    const int s1 = head_offs[bh + 1];
    int p = page_head_offs[bh];
    int s = s0;
    int prev_cnt = 0;
    int prev_doc = -0x7fffffff;
    while (s < s1) {
        const int sd = slot_docs[s];
        const int st = s;
        const bool is_first = (s == s0);
        const bool doc_chg = (!is_first) && (sd != prev_doc);
        const bool cap_hit = (!is_first) && (prev_cnt >= max_slots);
        const bool f_in = adaptive && has_forced && (page_forced_open[s] != 0);
        const bool eff_forced = is_first || doc_chg || cap_hit || f_in;

        page_hard_open[s] = (unsigned char)1;
        if (adaptive) {
            page_ste_eligible[p] = eff_forced ? (unsigned char)0 : (unsigned char)1;
        }

        int cnt = 1;
        s += 1;
        while (s < s1 && cnt < max_slots && slot_docs[s] == sd) {
            if (adaptive) {
                const bool nf = has_forced && (page_forced_open[s] != 0);
                const bool nr = has_rand && (page_rand_open[s] != 0);
                const bool np = (page_open_prob[s] >= 0.5f);
                if (nf || nr || np) break;
            }
            cnt += 1;
            s += 1;
        }
        page_slot_start[p] = st;
        page_slot_cnt[p] = cnt;
        page_docs[p] = sd;
        page_bh[p] = bh;

        if (has_slot_ends) {
            const int s_end = st + cnt - 1;
            int cpos = 0x7fffffff;
            if (cnt == max_slots) {
                cpos = slot_ends[s_end];
            } else if (s_end + 1 < s1 && slot_docs[s_end + 1] != sd) {
                cpos = slot_ends[s_end];
            } else if (adaptive && s_end + 1 < s1 && slot_docs[s_end + 1] == sd) {
                cpos = slot_ends[s_end + 1];
            }
            page_close_pos[p] = cpos;
        }

        prev_cnt = cnt;
        prev_doc = sd;
        p += 1;
    }
}

// Kernel L2-3: 精确质量守恒均值 + [k_min, k_max] 包围盒归约（1 block / page, HEAD_DIM threads）
extern "C" __global__ __launch_bounds__(HEAD_DIM) void l2_pack_reduce_kernel(
    const float* __restrict__ slot_k,
    const float* __restrict__ slot_v,
    const float* __restrict__ slot_m,
    const int* __restrict__ page_slot_start,
    const int* __restrict__ page_slot_cnt,
    float* __restrict__ page_k_mean,
    float* __restrict__ page_v_mean,
    float* __restrict__ page_m,
    float* __restrict__ page_log_m,
    float* __restrict__ page_k_min,
    float* __restrict__ page_k_max,
    int P_tot
) {
    const int p = blockIdx.x;
    const int d = threadIdx.x;
    if (p >= P_tot || d >= HEAD_DIM) return;
    const int st = page_slot_start[p];
    const int cnt = page_slot_cnt[p];

    float m_sum = 0.0f;
    float k_sum = 0.0f;
    float v_sum = 0.0f;
    float k_lo = 3.402823466e+38f;
    float k_hi = -3.402823466e+38f;

    for (int i = 0; i < cnt; ++i) {
        const int s = st + i;
        const float ms = slot_m[s];
        const long long off = (long long)s * HEAD_DIM + d;
        const float ks = slot_k[off];
        const float vs = slot_v[off];
        m_sum += ms;
        k_sum += ms * ks;
        v_sum += ms * vs;
        if (ks < k_lo) k_lo = ks;
        if (ks > k_hi) k_hi = ks;
    }

    const float inv_m = 1.0f / fmaxf(m_sum, 1e-12f);
    const long long poff = (long long)p * HEAD_DIM + d;
    page_k_mean[poff] = k_sum * inv_m;
    page_v_mean[poff] = v_sum * inv_m;
    page_k_min[poff] = k_lo;
    page_k_max[poff] = k_hi;
    if (d == 0) {
        page_m[p] = m_sum;
        page_log_m[p] = logf(fmaxf(m_sum, 1e-12f));
    }
}

// Kernel L2-4a: l2_pack_pages_v4 链式反向核（1 block / page, HEAD_DIM threads，含 g_log_m / g_k_min / g_k_max）
extern "C" __global__ __launch_bounds__(HEAD_DIM) void l2_pack_bwd_kernel(
    const float* __restrict__ slot_k,
    const float* __restrict__ slot_v,
    const float* __restrict__ slot_m,
    const float* __restrict__ page_k_mean,
    const float* __restrict__ page_v_mean,
    const float* __restrict__ page_m,
    const float* __restrict__ page_k_min,
    const float* __restrict__ page_k_max,
    const int* __restrict__ page_slot_start,
    const int* __restrict__ page_slot_cnt,
    const float* __restrict__ d_page_k,
    const float* __restrict__ d_page_v,
    const float* __restrict__ d_page_m,
    const float* __restrict__ d_page_log_m,
    const float* __restrict__ d_page_k_min,
    const float* __restrict__ d_page_k_max,
    float* __restrict__ d_slot_k,
    float* __restrict__ d_slot_v,
    float* __restrict__ d_slot_m,
    int P_tot,
    int has_dk,
    int has_dv,
    int has_dm,
    int has_dlogm,
    int has_dkmin,
    int has_dkmax
) {
    __shared__ float sh_red[HEAD_DIM / 32];
    const int p = blockIdx.x;
    const int d = threadIdx.x;
    if (p >= P_tot || d >= HEAD_DIM) return;
    const int st = page_slot_start[p];
    const int cnt = page_slot_cnt[p];
    const long long poff = (long long)p * HEAD_DIM + d;
    const float Mp = page_m[p];
    const float inv_Mp = 1.0f / fmaxf(Mp, 1e-12f);
    const float pk = page_k_mean[poff];
    const float pv = page_v_mean[poff];
    const float dkp = has_dk ? d_page_k[poff] : 0.0f;
    const float dvp = has_dv ? d_page_v[poff] : 0.0f;
    const float dmp_raw = has_dm ? d_page_m[p] : 0.0f;
    const float dlogmp = (has_dlogm && Mp > 1e-12f) ? (d_page_log_m[p] * inv_Mp) : 0.0f;
    const float dmp = dmp_raw + dlogmp;

    const float klo = has_dkmin ? page_k_min[poff] : 0.0f;
    const float khi = has_dkmax ? page_k_max[poff] : 0.0f;
    int cnt_lo = 0, cnt_hi = 0;
    if (has_dkmin || has_dkmax) {
        for (int i = 0; i < cnt; ++i) {
            const float ks = slot_k[(long long)(st + i) * HEAD_DIM + d];
            if (has_dkmin && ks == klo) cnt_lo += 1;
            if (has_dkmax && ks == khi) cnt_hi += 1;
        }
    }
    const float dklo_share = (has_dkmin && cnt_lo > 0) ? (d_page_k_min[poff] / (float)cnt_lo) : 0.0f;
    const float dkhi_share = (has_dkmax && cnt_hi > 0) ? (d_page_k_max[poff] / (float)cnt_hi) : 0.0f;

    for (int i = 0; i < cnt; ++i) {
        const int s = st + i;
        const long long soff = (long long)s * HEAD_DIM + d;
        const float ms = slot_m[s];
        const float ks = slot_k[soff];
        const float vs = slot_v[soff];
        const float ws = ms * inv_Mp;
        float g_ks = ws * dkp;
        if (has_dkmin && ks == klo) g_ks += dklo_share;
        if (has_dkmax && ks == khi) g_ks += dkhi_share;
        d_slot_k[soff] = g_ks;
        d_slot_v[soff] = ws * dvp;
        float dot = dkp * (ks - pk) + dvp * (vs - pv);
        dot = warp_sum_32(dot);
        if ((d & 31) == 0) sh_red[d >> 5] = dot;
        __syncthreads();
#if HEAD_DIM == 64
        const float tot = sh_red[0] + sh_red[1];
#else
        const float tot = sh_red[0] + sh_red[1] + sh_red[2] + sh_red[3];
#endif
        __syncthreads();
        if (d == 0) {
            d_slot_m[s] = dmp + tot * inv_Mp;
        }
    }
}

// Kernel L2-4b: L1 同构无偏 Merge-STE 反向核（1 block / page, HEAD_DIM threads，零原子写冲突）
extern "C" __global__ __launch_bounds__(HEAD_DIM) void l2_pack_bwd_ste_kernel(
    const float* __restrict__ page_k_mean,
    const float* __restrict__ page_v_mean,
    const float* __restrict__ page_m,
    const float* __restrict__ page_k_min,
    const float* __restrict__ page_k_max,
    const int* __restrict__ page_slot_start,
    const unsigned char* __restrict__ page_ste_eligible,
    const float* __restrict__ d_page_k,
    const float* __restrict__ d_page_v,
    const float* __restrict__ d_page_k_min,
    const float* __restrict__ d_page_k_max,
    float* __restrict__ d_page_open_prob,
    int P_tot,
    int has_dk,
    int has_dv,
    int has_dkmin,
    int has_dkmax
) {
    __shared__ float sh_red[HEAD_DIM / 32];
    const int p = blockIdx.x;
    const int d = threadIdx.x;
    if (p <= 0 || p >= P_tot || d >= HEAD_DIM) return;
    if (page_ste_eligible[p] == 0) return;

    const int p1 = p - 1;
    const int p2 = p;
    const float m1 = page_m[p1];
    const float m2 = page_m[p2];
    const float inv_m12 = 1.0f / fmaxf(m1 + m2, 1e-12f);

    const long long o1 = (long long)p1 * HEAD_DIM + d;
    const long long o2 = (long long)p2 * HEAD_DIM + d;

    float term = 0.0f;
    if (has_dk) {
        const float k1 = page_k_mean[o1];
        const float k2 = page_k_mean[o2];
        const float gk1 = d_page_k[o1];
        const float gk2 = d_page_k[o2];
        term += ((m2 * gk1 - m1 * gk2) * inv_m12) * (k1 - k2);
    }
    if (has_dv) {
        const float v1 = page_v_mean[o1];
        const float v2 = page_v_mean[o2];
        const float gv1 = d_page_v[o1];
        const float gv2 = d_page_v[o2];
        term += ((m2 * gv1 - m1 * gv2) * inv_m12) * (v1 - v2);
    }
    if (has_dkmin) {
        const float lo1 = page_k_min[o1];
        const float lo2 = page_k_min[o2];
        const float lo12 = fminf(lo1, lo2);
        term += d_page_k_min[o1] * (lo1 - lo12) + d_page_k_min[o2] * (lo2 - lo12);
    }
    if (has_dkmax) {
        const float hi1 = page_k_max[o1];
        const float hi2 = page_k_max[o2];
        const float hi12 = fmaxf(hi1, hi2);
        term += d_page_k_max[o1] * (hi1 - hi12) + d_page_k_max[o2] * (hi2 - hi12);
    }

    term = warp_sum_32(term);
    if ((d & 31) == 0) sh_red[d >> 5] = term;
    __syncthreads();
#if HEAD_DIM == 64
    const float tot = sh_red[0] + sh_red[1];
#else
    const float tot = sh_red[0] + sh_red[1] + sh_red[2] + sh_red[3];
#endif
    if (d == 0) {
        const int s_start = page_slot_start[p2];
        d_page_open_prob[s_start] = tot;
    }
}

// Kernel L2-5a: 热路前向（仅闭合 L2 粗页 + 当前未闭合 L2 页的 L1 细槽 + 开放尾槽 + Sink + 精确归一化熵 + bbox top-K2）
extern "C" __global__ __launch_bounds__(128) void l2_hot_fwd_kernel(
    const void* __restrict__ q_in,
    const void* __restrict__ k_in,
    const void* __restrict__ v_in,
    const int* __restrict__ query_indices,
    const int* __restrict__ doc_id,
    const float* __restrict__ sink_sigma,
    const float* __restrict__ ssmax_gamma,
    const int* __restrict__ bh_flags,
    const float* __restrict__ K_slot,
    const float* __restrict__ V_slot,
    const float* __restrict__ log_M_slot,
    const int* __restrict__ slot_ends,
    const float* __restrict__ Tail_ckpt,
    const unsigned char* __restrict__ b_flags,
    const float* __restrict__ w_eff_buf,
    const float* __restrict__ page_k_mean,
    const float* __restrict__ page_v_mean,
    const float* __restrict__ page_log_m,
    const float* __restrict__ page_k_min,
    const float* __restrict__ page_k_max,
    const int* __restrict__ page_docs,
    const int* __restrict__ page_slot_start,
    const int* __restrict__ page_slot_cnt,
    const int* __restrict__ page_head_offs,
    const int* __restrict__ page_close_pos,
    void* __restrict__ out,
    float* __restrict__ norm_entropy_out,
    int* __restrict__ top_page_idx_out,
    float* __restrict__ lse_out,
    float* __restrict__ scale_ss_out,
    int* __restrict__ n_vis_out,
    int B,
    int T,
    int T_q,
    int H,
    int n_ckpt,
    int page_size,
    int top_k2,
    int has_qidx,
    int dtype_code,
    int has_close_pos
) {
    __shared__ float sh_top_sc[4][MAX_TOP_K2];
    __shared__ int sh_top_id[4][MAX_TOP_K2];

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int iq = blockIdx.x * 4 + warp;
    const int bh = blockIdx.y;
    if (iq >= T_q) return;

    const int b = bh / H;
    const int h = bh - b * H;
    const long long bqh = ((long long)b * T_q + iq) * H + h;
    const float inv_sqrt_d = rsqrtf((float)HEAD_DIM);
    const bool is_simple = (bh_flags[bh] & 1) != 0;
    const int k2_eff = min(top_k2, MAX_TOP_K2);

    for (int r = lane; r < k2_eff; r += 32) {
        sh_top_sc[warp][r] = -3.402823466e+38f;
        sh_top_id[warp][r] = -1;
    }
    __syncwarp();

    int q_pos = has_qidx ? query_indices[(long long)b * T_q + iq] : iq;
    const bool valid_q = (q_pos >= 0 && q_pos < T);
    if (!valid_q) {
        const long long out_base = bqh * HEAD_DIM;
        store_elem(out, out_base + lane, 0.0f, dtype_code);
        store_elem(out, out_base + 32 + lane, 0.0f, dtype_code);
#if HEAD_DIM == 128
        store_elem(out, out_base + 64 + lane, 0.0f, dtype_code);
        store_elem(out, out_base + 96 + lane, 0.0f, dtype_code);
#endif
        if (lane == 0) {
            norm_entropy_out[bqh] = 0.0f;
            lse_out[bqh] = 0.0f;
            scale_ss_out[bqh] = 0.0f;
            n_vis_out[bqh] = 0;
        }
        for (int r = lane; r < top_k2; r += 32) {
            top_page_idx_out[bqh * top_k2 + r] = -1;
        }
        return;
    }

    const int q_doc = doc_id[(long long)b * T + q_pos];
    const int n_vis = l2_compute_nvis_causal(doc_id, b, T, q_pos, q_doc);
    const float scale_ss = (1.0f + ssmax_gamma[h] * logf((float)n_vis)) * inv_sqrt_d;

    const long long q_base = bqh * HEAD_DIM;
    const float q0 = load_elem(q_in, q_base + lane, dtype_code);
    const float q1 = load_elem(q_in, q_base + 32 + lane, dtype_code);
#if HEAD_DIM == 128
    const float q2 = load_elem(q_in, q_base + 64 + lane, dtype_code);
    const float q3 = load_elem(q_in, q_base + 96 + lane, dtype_code);
#else
    const float q2 = 0.0f, q3 = 0.0f;
#endif

    float m_max = sink_sigma[h];
    float l_sum = 1.0f;
    float sum_e_dz = 0.0f;
    float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;
    int n_hot = 1;

    auto online_upd = [&](float lgt, float v0, float v1, float v2, float v3) {
        if (lgt > m_max) {
            const float dm = m_max - lgt;
            const float sc = expf(dm);
            sum_e_dz = sc * (sum_e_dz + l_sum * dm);
            o0 *= sc; o1 *= sc;
#if HEAD_DIM == 128
            o2 *= sc; o3 *= sc;
#endif
            l_sum = l_sum * sc + 1.0f;
            m_max = lgt;
            o0 += v0; o1 += v1;
#if HEAD_DIM == 128
            o2 += v2; o3 += v3;
#endif
        } else {
            const float dz = lgt - m_max;
            const float wt = expf(dz);
            sum_e_dz += wt * dz;
            l_sum += wt;
            o0 += wt * v0; o1 += wt * v1;
#if HEAD_DIM == 128
            o2 += wt * v2; o3 += wt * v3;
#endif
        }
        n_hot += 1;
    };

    const int p_off = page_head_offs[bh];
    const int p_end = page_head_offs[bh + 1];
    for (int p = p_off; p < p_end; ++p) {
        const int p_doc = page_docs[p];
        if (p_doc != q_doc) {
            if (is_simple && p_doc > q_doc) break;
            continue;
        }
        const int p_st = page_slot_start[p];
        const int p_cnt = page_slot_cnt[p];
        if (p_cnt <= 0) continue;
        const int first_end = slot_ends[p_st];
        if (first_end >= q_pos) {
            if (is_simple) break;
            continue;
        }
        const int close_pos = has_close_pos
            ? page_close_pos[p]
            : ((p_cnt == page_size) ? slot_ends[p_st + p_cnt - 1] : 0x7fffffff);
        if (close_pos < q_pos) {
            const long long poff = (long long)p * HEAD_DIM;
            const float pk0 = page_k_mean[poff + lane];
            const float pk1 = page_k_mean[poff + 32 + lane];
            const float pv0 = page_v_mean[poff + lane];
            const float pv1 = page_v_mean[poff + 32 + lane];
            const float lo0 = page_k_min[poff + lane];
            const float lo1 = page_k_min[poff + 32 + lane];
            const float hi0 = page_k_max[poff + lane];
            const float hi1 = page_k_max[poff + 32 + lane];
            float dot = q0 * pk0 + q1 * pk1;
            float bbox = fmaxf(q0 * lo0, q0 * hi0) + fmaxf(q1 * lo1, q1 * hi1);
#if HEAD_DIM == 128
            const float pk2 = page_k_mean[poff + 64 + lane];
            const float pk3 = page_k_mean[poff + 96 + lane];
            const float pv2 = page_v_mean[poff + 64 + lane];
            const float pv3 = page_v_mean[poff + 96 + lane];
            const float lo2 = page_k_min[poff + 64 + lane];
            const float lo3 = page_k_min[poff + 96 + lane];
            const float hi2 = page_k_max[poff + 64 + lane];
            const float hi3 = page_k_max[poff + 96 + lane];
            dot += q2 * pk2 + q3 * pk3;
            bbox += fmaxf(q2 * lo2, q2 * hi2) + fmaxf(q3 * lo3, q3 * hi3);
#else
            const float pv2 = 0.0f, pv3 = 0.0f;
#endif
            dot = warp_sum_32(dot);
            bbox = warp_sum_32(bbox);
            const float lgt = scale_ss * dot + page_log_m[p];
            online_upd(lgt, pv0, pv1, pv2, pv3);

            if (lane == 0 && k2_eff > 0) {
                const float worst_sc = sh_top_sc[warp][k2_eff - 1];
                const int worst_id = sh_top_id[warp][k2_eff - 1];
                if (worst_id < 0 || bbox > worst_sc || (bbox == worst_sc && p < worst_id)) {
                    int pos = k2_eff - 1;
                    while (pos > 0) {
                        const float psc = sh_top_sc[warp][pos - 1];
                        const int pid = sh_top_id[warp][pos - 1];
                        if (pid >= 0 && (psc > bbox || (psc == bbox && pid < p))) break;
                        sh_top_sc[warp][pos] = psc;
                        sh_top_id[warp][pos] = pid;
                        pos -= 1;
                    }
                    sh_top_sc[warp][pos] = bbox;
                    sh_top_id[warp][pos] = p;
                }
            }
        } else {
            for (int i = 0; i < p_cnt; ++i) {
                const int s = p_st + i;
                if (slot_ends[s] >= q_pos) break;
                const long long soff = (long long)s * HEAD_DIM;
                const float sk0 = K_slot[soff + lane];
                const float sk1 = K_slot[soff + 32 + lane];
                const float sv0 = V_slot[soff + lane];
                const float sv1 = V_slot[soff + 32 + lane];
                float dot = q0 * sk0 + q1 * sk1;
#if HEAD_DIM == 128
                const float sk2 = K_slot[soff + 64 + lane];
                const float sk3 = K_slot[soff + 96 + lane];
                const float sv2 = V_slot[soff + 64 + lane];
                const float sv3 = V_slot[soff + 96 + lane];
                dot += q2 * sk2 + q3 * sk3;
#else
                const float sv2 = 0.0f, sv3 = 0.0f;
#endif
                dot = warp_sum_32(dot);
                const float lgt = scale_ss * dot + log_M_slot[s];
                online_upd(lgt, sv0, sv1, sv2, sv3);
            }
        }
    }

    // 开放尾槽（纯因果必包含）
    {
        float u0, u1, u2, u3, v0, v1, v2, v3, om, oQ;
        int o_start, o_len;
        l2_reconstruct_open_tail_warp(
            k_in, v_in, Tail_ckpt, b_flags, w_eff_buf,
            b, h, bh, T, H, n_ckpt, q_pos, dtype_code, 0,
            u0, u1, u2, u3, v0, v1, v2, v3, om, oQ, o_start, o_len
        );
        const float inv_om = 1.0f / fmaxf(om, 1e-6f);
        const float ok0 = u0 * inv_om, ok1 = u1 * inv_om;
        const float ov0 = v0 * inv_om, ov1 = v1 * inv_om;
        float dot = q0 * ok0 + q1 * ok1;
#if HEAD_DIM == 128
        const float ok2 = u2 * inv_om, ok3 = u3 * inv_om;
        const float ov2 = v2 * inv_om, ov3 = v3 * inv_om;
        dot += q2 * ok2 + q3 * ok3;
#else
        const float ov2 = 0.0f, ov3 = 0.0f;
#endif
        dot = warp_sum_32(dot);
        const float lgt_o = scale_ss * dot + logf(fmaxf(om, 1e-12f));
        online_upd(lgt_o, ov0, ov1, ov2, ov3);
    }
    __syncwarp();

    const float inv_l = 1.0f / l_sum;
    const long long out_base = bqh * HEAD_DIM;
    store_elem(out, out_base + lane, o0 * inv_l, dtype_code);
    store_elem(out, out_base + 32 + lane, o1 * inv_l, dtype_code);
#if HEAD_DIM == 128
    store_elem(out, out_base + 64 + lane, o2 * inv_l, dtype_code);
    store_elem(out, out_base + 96 + lane, o3 * inv_l, dtype_code);
#endif
    if (lane == 0) {
        lse_out[bqh] = m_max + logf(l_sum);
        scale_ss_out[bqh] = scale_ss;
        n_vis_out[bqh] = n_vis;
        const float H_raw = logf(l_sum) - sum_e_dz * inv_l;
        const float H_norm = fminf(1.0f, fmaxf(0.0f, H_raw / logf((float)max(2, n_hot))));
        norm_entropy_out[bqh] = H_norm;
    }
    for (int r = lane; r < top_k2; r += 32) {
        top_page_idx_out[bqh * top_k2 + r] = (r < k2_eff) ? sh_top_id[warp][r] : -1;
    }
}

// Kernel L2-5b: 热路反向 Query + 开放尾槽 + sink + ssmax
extern "C" __global__ __launch_bounds__(128, 4) void l2_hot_bwd_q_kernel(
    const void* __restrict__ q_in,
    const void* __restrict__ k_in,
    const void* __restrict__ v_in,
    const void* __restrict__ out_in,
    const void* __restrict__ d_out_in,
    const int* __restrict__ query_indices,
    const int* __restrict__ doc_id,
    const float* __restrict__ sink_sigma,
    const float* __restrict__ lse_in,
    const float* __restrict__ scale_ss_in,
    const int* __restrict__ n_vis_in,
    const int* __restrict__ bh_flags,
    const float* __restrict__ K_slot,
    const float* __restrict__ V_slot,
    const float* __restrict__ log_M_slot,
    const int* __restrict__ slot_ends,
    const float* __restrict__ Tail_ckpt,
    const unsigned char* __restrict__ b_flags,
    const float* __restrict__ w_eff_buf,
    const float* __restrict__ page_k_mean,
    const float* __restrict__ page_v_mean,
    const float* __restrict__ page_log_m,
    const int* __restrict__ page_docs,
    const int* __restrict__ page_slot_start,
    const int* __restrict__ page_slot_cnt,
    const int* __restrict__ page_head_offs,
    const int* __restrict__ page_close_pos,
    void* __restrict__ dq_out,
    float* __restrict__ D_q_out,
    float* __restrict__ d_sink_out,
    float* __restrict__ d_gamma_out,
    float* __restrict__ G_k_by_t,
    float* __restrict__ G_v_by_t,
    float* __restrict__ G_c_by_t,
    float* __restrict__ inv_om_by_t,
    int B,
    int T,
    int T_q,
    int H,
    int n_ckpt,
    int page_size,
    int has_qidx,
    int dtype_code,
    int direct_store,
    int has_close_pos
) {
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int iq = blockIdx.x * 4 + warp;
    const int bh = blockIdx.y;
    if (iq >= T_q) return;

    const int b = bh / H;
    const int h = bh - b * H;
    const long long bqh = ((long long)b * T_q + iq) * H + h;
    const float inv_sqrt_d = rsqrtf((float)HEAD_DIM);
    const bool is_simple = (bh_flags[bh] & 1) != 0;

    int q_pos = has_qidx ? query_indices[(long long)b * T_q + iq] : iq;
    if (q_pos < 0 || q_pos >= T) {
        const long long qb = bqh * HEAD_DIM;
        store_elem(dq_out, qb + lane, 0.0f, dtype_code);
        store_elem(dq_out, qb + 32 + lane, 0.0f, dtype_code);
#if HEAD_DIM == 128
        store_elem(dq_out, qb + 64 + lane, 0.0f, dtype_code);
        store_elem(dq_out, qb + 96 + lane, 0.0f, dtype_code);
#endif
        if (lane == 0) D_q_out[bqh] = 0.0f;
        return;
    }

    const long long qb = bqh * HEAD_DIM;
    const float q0 = load_elem(q_in, qb + lane, dtype_code);
    const float q1 = load_elem(q_in, qb + 32 + lane, dtype_code);
    const float do0 = load_elem(d_out_in, qb + lane, dtype_code);
    const float do1 = load_elem(d_out_in, qb + 32 + lane, dtype_code);
    float d_part = do0 * load_elem(out_in, qb + lane, dtype_code)
                 + do1 * load_elem(out_in, qb + 32 + lane, dtype_code);
#if HEAD_DIM == 128
    const float q2 = load_elem(q_in, qb + 64 + lane, dtype_code);
    const float q3 = load_elem(q_in, qb + 96 + lane, dtype_code);
    const float do2 = load_elem(d_out_in, qb + 64 + lane, dtype_code);
    const float do3 = load_elem(d_out_in, qb + 96 + lane, dtype_code);
    d_part += do2 * load_elem(out_in, qb + 64 + lane, dtype_code)
            + do3 * load_elem(out_in, qb + 96 + lane, dtype_code);
#else
    const float q2 = 0.0f, q3 = 0.0f, do2 = 0.0f, do3 = 0.0f;
#endif
    const float D_q = warp_sum_32(d_part);
    const float lse = lse_in[bqh];
    const float ss = scale_ss_in[bqh];
    const int n_vis = n_vis_in[bqh];
    const int q_doc = doc_id[(long long)b * T + q_pos];

    if (lane == 0) {
        D_q_out[bqh] = D_q;
        atomicAdd(&d_sink_out[h], -expf(sink_sigma[h] - lse) * D_q);
    }

    float dq0 = 0.0f, dq1 = 0.0f, dq2 = 0.0f, dq3 = 0.0f;
    float d_ss = 0.0f;

    // 1. 开放尾槽反向
    {
        float u0, u1, u2, u3, v0, v1, v2, v3, om, oQ;
        int o_start, o_len;
        l2_reconstruct_open_tail_warp(
            k_in, v_in, Tail_ckpt, b_flags, w_eff_buf,
            b, h, bh, T, H, n_ckpt, q_pos, dtype_code, 0,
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
        const float da = warp_sum_32(da_v);
        const float alpha = expf(ss * dot + logf(fmaxf(om, 1e-12f)) - lse);
        const float d_lgt = alpha * (da - D_q);
        const float d_m_o = d_lgt * inv_om;
        const float ss_dlgt = ss * d_lgt;
        d_ss += d_lgt * dot;

        dq0 += ss_dlgt * ok0;
        dq1 += ss_dlgt * ok1;
        const float dk_o0 = ss_dlgt * q0, dk_o1 = ss_dlgt * q1;
        const float dv_o0 = alpha * do0, dv_o1 = alpha * do1;
        float gc_dot = dk_o0 * ok0 + dk_o1 * ok1 + dv_o0 * ov0 + dv_o1 * ov1;
        const long long bt_vec = ((long long)bh * T + q_pos) * HEAD_DIM;
        if (direct_store) {
            G_k_by_t[bt_vec + lane] = dk_o0;
            G_k_by_t[bt_vec + 32 + lane] = dk_o1;
            G_v_by_t[bt_vec + lane] = dv_o0;
            G_v_by_t[bt_vec + 32 + lane] = dv_o1;
        } else {
            atomicAdd(&G_k_by_t[bt_vec + lane], dk_o0);
            atomicAdd(&G_k_by_t[bt_vec + 32 + lane], dk_o1);
            atomicAdd(&G_v_by_t[bt_vec + lane], dv_o0);
            atomicAdd(&G_v_by_t[bt_vec + 32 + lane], dv_o1);
        }
#if HEAD_DIM == 128
        dq2 += ss_dlgt * ok2;
        dq3 += ss_dlgt * ok3;
        const float dk_o2 = ss_dlgt * q2, dk_o3 = ss_dlgt * q3;
        const float dv_o2 = alpha * do2, dv_o3 = alpha * do3;
        gc_dot += dk_o2 * ok2 + dk_o3 * ok3 + dv_o2 * ov2 + dv_o3 * ov3;
        if (direct_store) {
            G_k_by_t[bt_vec + 64 + lane] = dk_o2;
            G_k_by_t[bt_vec + 96 + lane] = dk_o3;
            G_v_by_t[bt_vec + 64 + lane] = dv_o2;
            G_v_by_t[bt_vec + 96 + lane] = dv_o3;
        } else {
            atomicAdd(&G_k_by_t[bt_vec + 64 + lane], dk_o2);
            atomicAdd(&G_k_by_t[bt_vec + 96 + lane], dk_o3);
            atomicAdd(&G_v_by_t[bt_vec + 64 + lane], dv_o2);
            atomicAdd(&G_v_by_t[bt_vec + 96 + lane], dv_o3);
        }
#endif
        gc_dot = warp_sum_32(gc_dot);
        if (lane == 0) {
            inv_om_by_t[(long long)bh * T + q_pos] = inv_om;
            if (direct_store) G_c_by_t[(long long)bh * T + q_pos] = d_m_o - gc_dot * inv_om;
            else atomicAdd(&G_c_by_t[(long long)bh * T + q_pos], d_m_o - gc_dot * inv_om);
        }
    }

    // 2. 闭合 L2 页与未闭合 L1 细槽对 dq / d_ss 反向
    const int p_off = page_head_offs[bh];
    const int p_end = page_head_offs[bh + 1];
    for (int p = p_off; p < p_end; ++p) {
        const int p_doc = page_docs[p];
        if (p_doc != q_doc) {
            if (is_simple && p_doc > q_doc) break;
            continue;
        }
        const int p_st = page_slot_start[p];
        const int p_cnt = page_slot_cnt[p];
        if (p_cnt <= 0) continue;
        if (slot_ends[p_st] >= q_pos) {
            if (is_simple) break;
            continue;
        }
        const int close_pos = has_close_pos
            ? page_close_pos[p]
            : ((p_cnt == page_size) ? slot_ends[p_st + p_cnt - 1] : 0x7fffffff);
        if (close_pos < q_pos) {
            const long long poff = (long long)p * HEAD_DIM;
            const float pk0 = page_k_mean[poff + lane];
            const float pk1 = page_k_mean[poff + 32 + lane];
            const float pv0 = page_v_mean[poff + lane];
            const float pv1 = page_v_mean[poff + 32 + lane];
            float dot = q0 * pk0 + q1 * pk1;
            float da = do0 * pv0 + do1 * pv1;
#if HEAD_DIM == 128
            const float pk2 = page_k_mean[poff + 64 + lane];
            const float pk3 = page_k_mean[poff + 96 + lane];
            const float pv2 = page_v_mean[poff + 64 + lane];
            const float pv3 = page_v_mean[poff + 96 + lane];
            dot += q2 * pk2 + q3 * pk3;
            da += do2 * pv2 + do3 * pv3;
#endif
            dot = warp_sum_32(dot);
            da = warp_sum_32(da);
            const float alpha = expf(ss * dot + page_log_m[p] - lse);
            const float d_lgt = alpha * (da - D_q);
            const float ss_dlgt = ss * d_lgt;
            d_ss += d_lgt * dot;
            dq0 += ss_dlgt * pk0;
            dq1 += ss_dlgt * pk1;
#if HEAD_DIM == 128
            dq2 += ss_dlgt * pk2;
            dq3 += ss_dlgt * pk3;
#endif
        } else {
            for (int i = 0; i < p_cnt; ++i) {
                const int s = p_st + i;
                if (slot_ends[s] >= q_pos) break;
                const long long soff = (long long)s * HEAD_DIM;
                const float sk0 = K_slot[soff + lane];
                const float sk1 = K_slot[soff + 32 + lane];
                const float sv0 = V_slot[soff + lane];
                const float sv1 = V_slot[soff + 32 + lane];
                float dot = q0 * sk0 + q1 * sk1;
                float da = do0 * sv0 + do1 * sv1;
#if HEAD_DIM == 128
                const float sk2 = K_slot[soff + 64 + lane];
                const float sk3 = K_slot[soff + 96 + lane];
                const float sv2 = V_slot[soff + 64 + lane];
                const float sv3 = V_slot[soff + 96 + lane];
                dot += q2 * sk2 + q3 * sk3;
                da += do2 * sv2 + do3 * sv3;
#endif
                dot = warp_sum_32(dot);
                da = warp_sum_32(da);
                const float alpha = expf(ss * dot + log_M_slot[s] - lse);
                const float d_lgt = alpha * (da - D_q);
                const float ss_dlgt = ss * d_lgt;
                d_ss += d_lgt * dot;
                dq0 += ss_dlgt * sk0;
                dq1 += ss_dlgt * sk1;
#if HEAD_DIM == 128
                dq2 += ss_dlgt * sk2;
                dq3 += ss_dlgt * sk3;
#endif
            }
        }
    }

    store_elem(dq_out, qb + lane, dq0, dtype_code);
    store_elem(dq_out, qb + 32 + lane, dq1, dtype_code);
#if HEAD_DIM == 128
    store_elem(dq_out, qb + 64 + lane, dq2, dtype_code);
    store_elem(dq_out, qb + 96 + lane, dq3, dtype_code);
#endif
    if (lane == 0) {
        atomicAdd(&d_gamma_out[h], d_ss * logf((float)max(1, n_vis)) * inv_sqrt_d);
    }
}

// Kernel L2-5c: 热路反向 KV（1 warp / page，零原子冲突，精确链式分摊粗页梯度 + 未闭合 L1 子槽梯度）
extern "C" __global__ __launch_bounds__(128, 2) void l2_hot_bwd_kv_kernel(
    const void* __restrict__ q_in,
    const void* __restrict__ d_out_in,
    const int* __restrict__ query_indices,
    const int* __restrict__ doc_id,
    const float* __restrict__ lse_in,
    const float* __restrict__ scale_ss_in,
    const float* __restrict__ D_q_in,
    const int* __restrict__ bh_flags,
    const float* __restrict__ K_slot,
    const float* __restrict__ V_slot,
    const float* __restrict__ M_slot,
    const float* __restrict__ log_M_slot,
    const int* __restrict__ slot_ends,
    const float* __restrict__ page_k_mean,
    const float* __restrict__ page_v_mean,
    const float* __restrict__ page_m,
    const float* __restrict__ page_log_m,
    const int* __restrict__ page_docs,
    const int* __restrict__ page_slot_start,
    const int* __restrict__ page_slot_cnt,
    const int* __restrict__ page_bh,
    const int* __restrict__ page_close_pos,
    float* __restrict__ dK_slot,
    float* __restrict__ dV_slot,
    float* __restrict__ dM_slot,
    float* __restrict__ d_page_k,
    float* __restrict__ d_page_v,
    float* __restrict__ d_page_m,
    int B,
    int T,
    int T_q,
    int H,
    int P_tot,
    int page_size,
    int has_qidx,
    int dtype_code,
    int has_close_pos,
    int need_page_grad
) {
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int p = blockIdx.x * 4 + warp;
    if (p >= P_tot) return;
    (void)B;

    const int bh = page_bh[p];
    const int b = bh / H;
    const int h = bh - b * H;
    const int p_st = page_slot_start[p];
    const int p_cnt = page_slot_cnt[p];
    if (p_cnt <= 0) return;
    const int p_doc = page_docs[p];
    const int close_pos = has_close_pos
        ? page_close_pos[p]
        : ((p_cnt == page_size) ? slot_ends[p_st + p_cnt - 1] : 0x7fffffff);
    const bool can_close = (close_pos < 0x7fffffff);
    const bool is_simple = (bh_flags[bh] & 1) != 0;

    // Step A: 闭合粗页反向 + 精确链式分摊到全部 p_cnt 子槽（并可选写出 d_page_k/v/m 供 Merge-STE）
    if (can_close) {
        const long long poff = (long long)p * HEAD_DIM;
        const float pk0 = page_k_mean[poff + lane];
        const float pk1 = page_k_mean[poff + 32 + lane];
        const float pv0 = page_v_mean[poff + lane];
        const float pv1 = page_v_mean[poff + 32 + lane];
#if HEAD_DIM == 128
        const float pk2 = page_k_mean[poff + 64 + lane];
        const float pk3 = page_k_mean[poff + 96 + lane];
        const float pv2 = page_v_mean[poff + 64 + lane];
        const float pv3 = page_v_mean[poff + 96 + lane];
#endif
        const float logM_p = page_log_m[p];
        const float M_p = page_m[p];
        const float inv_Mp = 1.0f / fmaxf(M_p, 1e-12f);

        float dkp0 = 0.0f, dkp1 = 0.0f, dvp0 = 0.0f, dvp1 = 0.0f;
#if HEAD_DIM == 128
        float dkp2 = 0.0f, dkp3 = 0.0f, dvp2 = 0.0f, dvp3 = 0.0f;
#endif
        float dmp = 0.0f;

        const int iq_lo = (!has_qidx && is_simple) ? min(T_q, close_pos + 1) : 0;
        for (int iq = iq_lo; iq < T_q; ++iq) {
            const int qp = has_qidx ? query_indices[(long long)b * T_q + iq] : iq;
            if (qp <= close_pos || qp >= T) continue;
            const int qd = doc_id[(long long)b * T + qp];
            if (qd != p_doc) {
                if (!has_qidx && is_simple && qd > p_doc) break;
                continue;
            }
            const long long bqh = ((long long)b * T_q + iq) * H + h;
            const long long qb = bqh * HEAD_DIM;
            const float q0 = load_elem(q_in, qb + lane, dtype_code);
            const float q1 = load_elem(q_in, qb + 32 + lane, dtype_code);
            const float do0 = load_elem(d_out_in, qb + lane, dtype_code);
            const float do1 = load_elem(d_out_in, qb + 32 + lane, dtype_code);
            float dot = q0 * pk0 + q1 * pk1;
            float da = do0 * pv0 + do1 * pv1;
#if HEAD_DIM == 128
            const float q2 = load_elem(q_in, qb + 64 + lane, dtype_code);
            const float q3 = load_elem(q_in, qb + 96 + lane, dtype_code);
            const float do2 = load_elem(d_out_in, qb + 64 + lane, dtype_code);
            const float do3 = load_elem(d_out_in, qb + 96 + lane, dtype_code);
            dot += q2 * pk2 + q3 * pk3;
            da += do2 * pv2 + do3 * pv3;
#endif
            dot = warp_sum_32(dot);
            da = warp_sum_32(da);
            const float ss = scale_ss_in[bqh];
            const float alpha = expf(ss * dot + logM_p - lse_in[bqh]);
            const float d_lgt = alpha * (da - D_q_in[bqh]);
            const float ss_dlgt = ss * d_lgt;
            dkp0 += ss_dlgt * q0; dkp1 += ss_dlgt * q1;
            dvp0 += alpha * do0; dvp1 += alpha * do1;
#if HEAD_DIM == 128
            dkp2 += ss_dlgt * q2; dkp3 += ss_dlgt * q3;
            dvp2 += alpha * do2; dvp3 += alpha * do3;
#endif
            dmp += d_lgt;
        }

        const float dM_p = dmp * inv_Mp;
        if (need_page_grad) {
            d_page_k[poff + lane] = dkp0;
            d_page_k[poff + 32 + lane] = dkp1;
            d_page_v[poff + lane] = dvp0;
            d_page_v[poff + 32 + lane] = dvp1;
#if HEAD_DIM == 128
            d_page_k[poff + 64 + lane] = dkp2;
            d_page_k[poff + 96 + lane] = dkp3;
            d_page_v[poff + 64 + lane] = dvp2;
            d_page_v[poff + 96 + lane] = dvp3;
#endif
            if (lane == 0) d_page_m[p] = dM_p;
        }
        for (int i = 0; i < p_cnt; ++i) {
            const int s = p_st + i;
            const long long soff = (long long)s * HEAD_DIM;
            const float ms = M_slot[s];
            const float ws = ms * inv_Mp;
            const float ks0 = K_slot[soff + lane];
            const float ks1 = K_slot[soff + 32 + lane];
            const float vs0 = V_slot[soff + lane];
            const float vs1 = V_slot[soff + 32 + lane];
            float corr = dkp0 * (ks0 - pk0) + dkp1 * (ks1 - pk1) + dvp0 * (vs0 - pv0) + dvp1 * (vs1 - pv1);
            dK_slot[soff + lane] = ws * dkp0;
            dK_slot[soff + 32 + lane] = ws * dkp1;
            dV_slot[soff + lane] = ws * dvp0;
            dV_slot[soff + 32 + lane] = ws * dvp1;
#if HEAD_DIM == 128
            const float ks2 = K_slot[soff + 64 + lane];
            const float ks3 = K_slot[soff + 96 + lane];
            const float vs2 = V_slot[soff + 64 + lane];
            const float vs3 = V_slot[soff + 96 + lane];
            corr += dkp2 * (ks2 - pk2) + dkp3 * (ks3 - pk3) + dvp2 * (vs2 - pv2) + dvp3 * (vs3 - pv3);
            dK_slot[soff + 64 + lane] = ws * dkp2;
            dK_slot[soff + 96 + lane] = ws * dkp3;
            dV_slot[soff + 64 + lane] = ws * dvp2;
            dV_slot[soff + 96 + lane] = ws * dvp3;
#endif
            corr = warp_sum_32(corr);
            if (lane == 0) dM_slot[s] = dM_p + corr * inv_Mp;
        }
    } else {
        for (int i = 0; i < p_cnt; ++i) {
            const int s = p_st + i;
            const long long soff = (long long)s * HEAD_DIM;
            dK_slot[soff + lane] = 0.0f;
            dK_slot[soff + 32 + lane] = 0.0f;
            dV_slot[soff + lane] = 0.0f;
            dV_slot[soff + 32 + lane] = 0.0f;
#if HEAD_DIM == 128
            dK_slot[soff + 64 + lane] = 0.0f;
            dK_slot[soff + 96 + lane] = 0.0f;
            dV_slot[soff + 64 + lane] = 0.0f;
            dV_slot[soff + 96 + lane] = 0.0f;
#endif
            if (lane == 0) dM_slot[s] = 0.0f;
        }
    }

    // Step B: 未闭合阶段 L1 细槽反向累加
    #pragma unroll 1
    for (int i = 0; i < p_cnt; ++i) {
        const int s = p_st + i;
        const int end_s = slot_ends[s];
        const long long soff = (long long)s * HEAD_DIM;
        const float ks0 = K_slot[soff + lane];
        const float ks1 = K_slot[soff + 32 + lane];
        const float vs0 = V_slot[soff + lane];
        const float vs1 = V_slot[soff + 32 + lane];
#if HEAD_DIM == 128
        const float ks2 = K_slot[soff + 64 + lane];
        const float ks3 = K_slot[soff + 96 + lane];
        const float vs2 = V_slot[soff + 64 + lane];
        const float vs3 = V_slot[soff + 96 + lane];
#endif
        const float logM_s = log_M_slot[s];
        float dks0 = 0.0f, dks1 = 0.0f, dvs0 = 0.0f, dvs1 = 0.0f;
#if HEAD_DIM == 128
        float dks2 = 0.0f, dks3 = 0.0f, dvs2 = 0.0f, dvs3 = 0.0f;
#endif
        float dms = 0.0f;

        const int iq_lo = (!has_qidx && is_simple) ? min(T_q, end_s + 1) : 0;
        const int iq_hi = (!has_qidx && is_simple && can_close) ? min(T_q, close_pos + 1) : T_q;
        for (int iq = iq_lo; iq < iq_hi; ++iq) {
            const int qp = has_qidx ? query_indices[(long long)b * T_q + iq] : iq;
            if (qp <= end_s || qp >= T) continue;
            if (can_close && qp > close_pos) continue;
            const int qd = doc_id[(long long)b * T + qp];
            if (qd != p_doc) {
                if (!has_qidx && is_simple && qd > p_doc) break;
                continue;
            }
            const long long bqh = ((long long)b * T_q + iq) * H + h;
            const long long qb = bqh * HEAD_DIM;
            const float q0 = load_elem(q_in, qb + lane, dtype_code);
            const float q1 = load_elem(q_in, qb + 32 + lane, dtype_code);
            const float do0 = load_elem(d_out_in, qb + lane, dtype_code);
            const float do1 = load_elem(d_out_in, qb + 32 + lane, dtype_code);
            float dot = q0 * ks0 + q1 * ks1;
            float da = do0 * vs0 + do1 * vs1;
#if HEAD_DIM == 128
            const float q2 = load_elem(q_in, qb + 64 + lane, dtype_code);
            const float q3 = load_elem(q_in, qb + 96 + lane, dtype_code);
            const float do2 = load_elem(d_out_in, qb + 64 + lane, dtype_code);
            const float do3 = load_elem(d_out_in, qb + 96 + lane, dtype_code);
            dot += q2 * ks2 + q3 * ks3;
            da += do2 * vs2 + do3 * vs3;
#endif
            dot = warp_sum_32(dot);
            da = warp_sum_32(da);
            const float ss = scale_ss_in[bqh];
            const float alpha = expf(ss * dot + logM_s - lse_in[bqh]);
            const float d_lgt = alpha * (da - D_q_in[bqh]);
            const float ss_dlgt = ss * d_lgt;
            dks0 += ss_dlgt * q0; dks1 += ss_dlgt * q1;
            dvs0 += alpha * do0; dvs1 += alpha * do1;
#if HEAD_DIM == 128
            dks2 += ss_dlgt * q2; dks3 += ss_dlgt * q3;
            dvs2 += alpha * do2; dvs3 += alpha * do3;
#endif
            dms += d_lgt;
        }
        dK_slot[soff + lane] += dks0;
        dK_slot[soff + 32 + lane] += dks1;
        dV_slot[soff + lane] += dvs0;
        dV_slot[soff + 32 + lane] += dvs1;
#if HEAD_DIM == 128
        dK_slot[soff + 64 + lane] += dks2;
        dK_slot[soff + 96 + lane] += dks3;
        dV_slot[soff + 64 + lane] += dvs2;
        dV_slot[soff + 96 + lane] += dvs3;
#endif
        if (lane == 0) dM_slot[s] += dms / fmaxf(M_slot[s], 1e-12f);
    }
}

static __device__ __forceinline__ bool l2_page_in_sel(
    const int* sel_arr,
    int k2,
    int p
) {
    for (int r = 0; r < k2; ++r) {
        if (sel_arr[r] == p) return true;
    }
    return false;
}

static __device__ __forceinline__ void l2_online_softmax_upd(
    float lgt,
    float v0, float v1, float v2, float v3,
    float& m_max, float& l_sum,
    float& o0, float& o1, float& o2, float& o3
) {
    if (lgt > m_max) {
        const float sc = expf(m_max - lgt);
        o0 *= sc; o1 *= sc;
#if HEAD_DIM == 128
        o2 *= sc; o3 *= sc;
#endif
        l_sum = l_sum * sc + 1.0f;
        m_max = lgt;
        o0 += v0; o1 += v1;
#if HEAD_DIM == 128
        o2 += v2; o3 += v3;
#endif
    } else {
        const float wt = expf(lgt - m_max);
        l_sum += wt;
        o0 += wt * v0; o1 += wt * v1;
#if HEAD_DIM == 128
        o2 += wt * v2; o3 += wt * v3;
#endif
    }
}

// Kernel L2-6a: 两跳精确单 Softmax 展开前向（将 top_page_idx 粗页无缝替换为 L1 子槽 + alpha/len top-K）
extern "C" __global__ __launch_bounds__(128, 2) void l2_twohop_fwd_kernel(
    const void* __restrict__ q_in,
    const void* __restrict__ k_in,
    const void* __restrict__ v_in,
    const int* __restrict__ top_page_idx,
    const int* __restrict__ query_indices,
    const int* __restrict__ doc_id,
    const float* __restrict__ sink_sigma,
    const float* __restrict__ ssmax_gamma,
    const float* __restrict__ expand_b0,
    const float* __restrict__ expand_b1,
    const int* __restrict__ bh_flags,
    const float* __restrict__ K_slot,
    const float* __restrict__ V_slot,
    const float* __restrict__ log_M_slot,
    const int* __restrict__ slot_starts,
    const int* __restrict__ slot_lens,
    const int* __restrict__ slot_ends,
    const float* __restrict__ slot_disp,
    const float* __restrict__ Tail_ckpt,
    const unsigned char* __restrict__ b_flags,
    const float* __restrict__ w_eff_buf,
    const float* __restrict__ page_k_mean,
    const float* __restrict__ page_v_mean,
    const float* __restrict__ page_log_m,
    const int* __restrict__ page_docs,
    const int* __restrict__ page_slot_start,
    const int* __restrict__ page_slot_cnt,
    const int* __restrict__ page_head_offs,
    const int* __restrict__ page_close_pos,
    void* __restrict__ out,
    float* __restrict__ lse_out,
    float* __restrict__ scale_ss_out,
    int* __restrict__ n_vis_out,
    int* __restrict__ top_slot_starts,
    int* __restrict__ top_slot_lens,
    float* __restrict__ top_slot_alpha,
    float* __restrict__ top_slot_disp,
    const unsigned char* __restrict__ active_mask,
    int B,
    int T,
    int T_q,
    int H,
    int n_ckpt,
    int page_size,
    int top_k2,
    int has_qidx,
    int has_eb0,
    int has_eb1,
    int dtype_code,
    int has_amask,
    int has_close_pos
) {
    __shared__ int sh_sel_p[4][MAX_TOP_K2];
    __shared__ signed char sh_top_sgn[4][TOP_K];
    __shared__ float sh_top_key[4][TOP_K];
    __shared__ float sh_top_lgt[4][TOP_K];
    __shared__ int sh_top_st[4][TOP_K];
    __shared__ int sh_top_ln[4][TOP_K];
    __shared__ float sh_top_dp[4][TOP_K];

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int iq = blockIdx.x * 4 + warp;
    const int bh = blockIdx.y;
    if (iq >= T_q) return;

    const int b = bh / H;
    const int h = bh - b * H;
    const long long bqh = ((long long)b * T_q + iq) * H + h;
    const float inv_sqrt_d = rsqrtf((float)HEAD_DIM);
    const bool is_simple = (bh_flags[bh] & 1) != 0;

    const bool is_active = (!has_amask) || (active_mask[bqh] != 0);
    int q_pos = is_active ? (has_qidx ? query_indices[(long long)b * T_q + iq] : iq) : -1;
    if (!is_active || q_pos < 0 || q_pos >= T) {
        const long long ob = bqh * HEAD_DIM;
        store_elem(out, ob + lane, 0.0f, dtype_code);
        store_elem(out, ob + 32 + lane, 0.0f, dtype_code);
#if HEAD_DIM == 128
        store_elem(out, ob + 64 + lane, 0.0f, dtype_code);
        store_elem(out, ob + 96 + lane, 0.0f, dtype_code);
#endif
        if (lane == 0) {
            lse_out[bqh] = 0.0f;
            scale_ss_out[bqh] = 0.0f;
            n_vis_out[bqh] = 0;
        }
        if (lane < TOP_K) {
            const long long toff = bqh * TOP_K + lane;
            top_slot_starts[toff] = 0;
            top_slot_lens[toff] = 0;
            top_slot_alpha[toff] = 0.0f;
            top_slot_disp[toff] = 0.0f;
        }
        return;
    }

    if (lane < TOP_K) {
        sh_top_sgn[warp][lane] = (signed char)-2;
        sh_top_key[warp][lane] = -1e30f;
        sh_top_lgt[warp][lane] = -1e30f;
        sh_top_st[warp][lane] = 0;
        sh_top_ln[warp][lane] = 0;
        sh_top_dp[warp][lane] = 0.0f;
    }
    const bool use_smem_sel = (top_k2 <= MAX_TOP_K2);
    const int* sel_row_glb = top_page_idx + bqh * top_k2;
    if (use_smem_sel) {
        for (int r = lane; r < top_k2; r += 32) {
            sh_sel_p[warp][r] = sel_row_glb[r];
        }
    }
    __syncwarp();

    const int q_doc = doc_id[(long long)b * T + q_pos];
    const int n_vis = l2_compute_nvis_causal(doc_id, b, T, q_pos, q_doc);
    const float scale_ss = (1.0f + ssmax_gamma[h] * logf((float)n_vis)) * inv_sqrt_d;
    const float eb0 = has_eb0 ? expand_b0[h] : 1.0f;
    const float eb1 = has_eb1 ? expand_b1[h] : 1.0f;

    const long long qb = bqh * HEAD_DIM;
    const float q0 = load_elem(q_in, qb + lane, dtype_code);
    const float q1 = load_elem(q_in, qb + 32 + lane, dtype_code);
#if HEAD_DIM == 128
    const float q2 = load_elem(q_in, qb + 64 + lane, dtype_code);
    const float q3 = load_elem(q_in, qb + 96 + lane, dtype_code);
#else
    const float q2 = 0.0f, q3 = 0.0f;
#endif

    float m_max = sink_sigma[h];
    float l_sum = 1.0f;
    float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;

    const int p_off = page_head_offs[bh];
    const int p_end = page_head_offs[bh + 1];
    for (int p = p_off; p < p_end; ++p) {
        const int p_doc = page_docs[p];
        if (p_doc != q_doc) {
            if (is_simple && p_doc > q_doc) break;
            continue;
        }
        const int p_st = page_slot_start[p];
        const int p_cnt = page_slot_cnt[p];
        if (p_cnt <= 0) continue;
        if (slot_ends[p_st] >= q_pos) {
            if (is_simple) break;
            continue;
        }
        const int close_pos = has_close_pos
            ? page_close_pos[p]
            : ((p_cnt == page_size) ? slot_ends[p_st + p_cnt - 1] : 0x7fffffff);
        const bool is_closed_p = (close_pos < q_pos);
        const bool p_sel = is_closed_p && (use_smem_sel ? l2_page_in_sel(sh_sel_p[warp], top_k2, p) : l2_page_in_sel(sel_row_glb, top_k2, p));
        if (is_closed_p && !p_sel) {
            const long long poff = (long long)p * HEAD_DIM;
            const float pk0 = page_k_mean[poff + lane];
            const float pk1 = page_k_mean[poff + 32 + lane];
            const float pv0 = page_v_mean[poff + lane];
            const float pv1 = page_v_mean[poff + 32 + lane];
            float dot = q0 * pk0 + q1 * pk1;
#if HEAD_DIM == 128
            const float pk2 = page_k_mean[poff + 64 + lane];
            const float pk3 = page_k_mean[poff + 96 + lane];
            const float pv2 = page_v_mean[poff + 64 + lane];
            const float pv3 = page_v_mean[poff + 96 + lane];
            dot += q2 * pk2 + q3 * pk3;
#else
            const float pv2 = 0.0f, pv3 = 0.0f;
#endif
            dot = warp_sum_32(dot);
            l2_online_softmax_upd(scale_ss * dot + page_log_m[p], pv0, pv1, pv2, pv3, m_max, l_sum, o0, o1, o2, o3);
        } else {
            for (int i = 0; i < p_cnt; ++i) {
                const int s = p_st + i;
                if (!is_closed_p && slot_ends[s] >= q_pos) break;
                const long long soff = (long long)s * HEAD_DIM;
                const float sk0 = K_slot[soff + lane];
                const float sk1 = K_slot[soff + 32 + lane];
                const float sv0 = V_slot[soff + lane];
                const float sv1 = V_slot[soff + 32 + lane];
                float dot = q0 * sk0 + q1 * sk1;
#if HEAD_DIM == 128
                const float sk2 = K_slot[soff + 64 + lane];
                const float sk3 = K_slot[soff + 96 + lane];
                const float sv2 = V_slot[soff + 64 + lane];
                const float sv3 = V_slot[soff + 96 + lane];
                dot += q2 * sk2 + q3 * sk3;
#else
                const float sv2 = 0.0f, sv3 = 0.0f;
#endif
                dot = warp_sum_32(dot);
                const float lgt = scale_ss * dot + log_M_slot[s];
                l2_online_softmax_upd(lgt, sv0, sv1, sv2, sv3, m_max, l_sum, o0, o1, o2, o3);
                if (lane == 0) {
                    const int sln = slot_lens[s];
                    if (sln >= 2) {
                        const float sdp = slot_disp[s];
                        const float mult = softplus_f32(eb0 + eb1 * sdp);
                        const signed char msgn = (mult > 0.0f) ? (signed char)1 : (signed char)0;
                        const float log_m = (msgn != 0) ? (logf(mult) - logf((float)sln)) : -logf((float)sln);
                        l2_topk_insert_sorted(
                            sh_top_sgn[warp], sh_top_key[warp], sh_top_lgt[warp],
                            sh_top_st[warp], sh_top_ln[warp], sh_top_dp[warp],
                            msgn, lgt + log_m, lgt, slot_starts[s], sln, sdp
                        );
                    }
                }
            }
        }
    }

    // 开放尾槽
    {
        float u0, u1, u2, u3, v0, v1, v2, v3, om, oQ;
        int o_start, o_len;
        l2_reconstruct_open_tail_warp(
            k_in, v_in, Tail_ckpt, b_flags, w_eff_buf,
            b, h, bh, T, H, n_ckpt, q_pos, dtype_code, 1,
            u0, u1, u2, u3, v0, v1, v2, v3, om, oQ, o_start, o_len
        );
        const float inv_om = 1.0f / fmaxf(om, 1e-6f);
        const float ok0 = u0 * inv_om, ok1 = u1 * inv_om;
        const float ov0 = v0 * inv_om, ov1 = v1 * inv_om;
        float kn2 = ok0 * ok0 + ok1 * ok1;
        float dot = q0 * ok0 + q1 * ok1;
#if HEAD_DIM == 128
        const float ok2 = u2 * inv_om, ok3 = u3 * inv_om;
        const float ov2 = v2 * inv_om, ov3 = v3 * inv_om;
        kn2 += ok2 * ok2 + ok3 * ok3;
        dot += q2 * ok2 + q3 * ok3;
#else
        const float ov2 = 0.0f, ov3 = 0.0f;
#endif
        kn2 = warp_sum_32(kn2);
        dot = warp_sum_32(dot);
        const float open_disp = sqrtf(fmaxf(0.0f, oQ * inv_om - kn2));
        const float lgt_o = scale_ss * dot + logf(fmaxf(om, 1e-12f));
        l2_online_softmax_upd(lgt_o, ov0, ov1, ov2, ov3, m_max, l_sum, o0, o1, o2, o3);
        if (lane == 0 && o_len >= 2) {
            const float mult_o = softplus_f32(eb0 + eb1 * open_disp);
            const signed char sgn_o = (mult_o > 0.0f) ? (signed char)1 : (signed char)0;
            const float key_o = lgt_o + ((sgn_o != 0) ? logf(mult_o) : 0.0f) - logf((float)o_len);
            l2_topk_insert_sorted(
                sh_top_sgn[warp], sh_top_key[warp], sh_top_lgt[warp],
                sh_top_st[warp], sh_top_ln[warp], sh_top_dp[warp],
                sgn_o, key_o, lgt_o, o_start, o_len, open_disp
            );
        }
    }
    __syncwarp();

    const float lse = m_max + logf(l_sum);
    const float inv_l = 1.0f / l_sum;
    const long long ob = bqh * HEAD_DIM;
    store_elem(out, ob + lane, o0 * inv_l, dtype_code);
    store_elem(out, ob + 32 + lane, o1 * inv_l, dtype_code);
#if HEAD_DIM == 128
    store_elem(out, ob + 64 + lane, o2 * inv_l, dtype_code);
    store_elem(out, ob + 96 + lane, o3 * inv_l, dtype_code);
#endif
    if (lane == 0) {
        lse_out[bqh] = lse;
        scale_ss_out[bqh] = scale_ss;
        n_vis_out[bqh] = n_vis;
    }
    if (lane < TOP_K) {
        const long long toff = bqh * TOP_K + lane;
        const int tln = sh_top_ln[warp][lane];
        top_slot_starts[toff] = sh_top_st[warp][lane];
        top_slot_lens[toff] = tln;
        top_slot_alpha[toff] = (tln >= 2) ? expf(sh_top_lgt[warp][lane] - lse) : 0.0f;
        top_slot_disp[toff] = sh_top_dp[warp][lane];
    }
}

// Kernel L2-6b: 两跳反向 Query + 开放尾槽 + sink + ssmax + d_top_alpha
extern "C" __global__ __launch_bounds__(128) void l2_twohop_bwd_q_kernel(
    const void* __restrict__ q_in,
    const void* __restrict__ k_in,
    const void* __restrict__ v_in,
    const void* __restrict__ out_in,
    const void* __restrict__ d_out_in,
    const int* __restrict__ top_page_idx,
    const int* __restrict__ query_indices,
    const int* __restrict__ doc_id,
    const float* __restrict__ sink_sigma,
    const float* __restrict__ lse_in,
    const float* __restrict__ scale_ss_in,
    const int* __restrict__ n_vis_in,
    const int* __restrict__ top_slot_starts,
    const int* __restrict__ top_slot_lens,
    const float* __restrict__ top_slot_alpha,
    const float* __restrict__ d_top_alpha,
    const int* __restrict__ bh_flags,
    const float* __restrict__ K_slot,
    const float* __restrict__ V_slot,
    const float* __restrict__ log_M_slot,
    const int* __restrict__ slot_starts,
    const int* __restrict__ slot_lens,
    const int* __restrict__ slot_ends,
    const float* __restrict__ Tail_ckpt,
    const unsigned char* __restrict__ b_flags,
    const float* __restrict__ w_eff_buf,
    const float* __restrict__ page_k_mean,
    const float* __restrict__ page_v_mean,
    const float* __restrict__ page_log_m,
    const int* __restrict__ page_docs,
    const int* __restrict__ page_slot_start,
    const int* __restrict__ page_slot_cnt,
    const int* __restrict__ page_head_offs,
    const int* __restrict__ page_close_pos,
    void* __restrict__ dq_out,
    float* __restrict__ D_q_out,
    float* __restrict__ d_sink_out,
    float* __restrict__ d_gamma_out,
    float* __restrict__ G_k_by_t,
    float* __restrict__ G_v_by_t,
    float* __restrict__ G_c_by_t,
    float* __restrict__ inv_om_by_t,
    const unsigned char* __restrict__ active_mask,
    int B,
    int T,
    int T_q,
    int H,
    int n_ckpt,
    int page_size,
    int top_k2,
    int has_qidx,
    int has_dtop,
    int dtype_code,
    int direct_store,
    int has_amask,
    int has_close_pos
) {
    __shared__ int sh_sel_p[4][MAX_TOP_K2];
    __shared__ int sh_top_st[4][TOP_K];
    __shared__ int sh_top_ln[4][TOP_K];
    __shared__ float sh_top_da[4][TOP_K];

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int iq = blockIdx.x * 4 + warp;
    const int bh = blockIdx.y;
    if (iq >= T_q) return;

    const int b = bh / H;
    const int h = bh - b * H;
    const long long bqh = ((long long)b * T_q + iq) * H + h;
    const float inv_sqrt_d = rsqrtf((float)HEAD_DIM);
    const bool is_simple = (bh_flags[bh] & 1) != 0;

    const bool is_active = (!has_amask) || (active_mask[bqh] != 0);
    int q_pos = is_active ? (has_qidx ? query_indices[(long long)b * T_q + iq] : iq) : -1;
    if (!is_active || q_pos < 0 || q_pos >= T) {
        const long long qb = bqh * HEAD_DIM;
        store_elem(dq_out, qb + lane, 0.0f, dtype_code);
        store_elem(dq_out, qb + 32 + lane, 0.0f, dtype_code);
#if HEAD_DIM == 128
        store_elem(dq_out, qb + 64 + lane, 0.0f, dtype_code);
        store_elem(dq_out, qb + 96 + lane, 0.0f, dtype_code);
#endif
        if (lane == 0) D_q_out[bqh] = 0.0f;
        if (direct_store) {
            const long long bt_vec = ((long long)bh * T + iq) * HEAD_DIM;
            G_k_by_t[bt_vec + lane] = 0.0f;
            G_k_by_t[bt_vec + 32 + lane] = 0.0f;
            G_v_by_t[bt_vec + lane] = 0.0f;
            G_v_by_t[bt_vec + 32 + lane] = 0.0f;
#if HEAD_DIM == 128
            G_k_by_t[bt_vec + 64 + lane] = 0.0f;
            G_k_by_t[bt_vec + 96 + lane] = 0.0f;
            G_v_by_t[bt_vec + 64 + lane] = 0.0f;
            G_v_by_t[bt_vec + 96 + lane] = 0.0f;
#endif
            if (lane == 0) {
                G_c_by_t[(long long)bh * T + iq] = 0.0f;
                inv_om_by_t[(long long)bh * T + iq] = 0.0f;
            }
        }
        return;
    }

    const bool use_smem_sel = (top_k2 <= MAX_TOP_K2);
    const int* sel_row_glb = top_page_idx + bqh * top_k2;
    if (use_smem_sel) {
        for (int r = lane; r < top_k2; r += 32) sh_sel_p[warp][r] = sel_row_glb[r];
    }
    float td = 0.0f;
    if (lane < TOP_K) {
        const long long toff = bqh * TOP_K + lane;
        sh_top_st[warp][lane] = top_slot_starts[toff];
        sh_top_ln[warp][lane] = top_slot_lens[toff];
        const float da = (has_dtop && sh_top_ln[warp][lane] >= 2) ? d_top_alpha[toff] : 0.0f;
        sh_top_da[warp][lane] = da;
        td = top_slot_alpha[toff] * da;
    }
    __syncwarp();
    const int* sel_ptr = use_smem_sel ? sh_sel_p[warp] : sel_row_glb;

    const long long qb = bqh * HEAD_DIM;
    const float q0 = load_elem(q_in, qb + lane, dtype_code);
    const float q1 = load_elem(q_in, qb + 32 + lane, dtype_code);
    const float do0 = load_elem(d_out_in, qb + lane, dtype_code);
    const float do1 = load_elem(d_out_in, qb + 32 + lane, dtype_code);
    float d_part = do0 * load_elem(out_in, qb + lane, dtype_code)
                 + do1 * load_elem(out_in, qb + 32 + lane, dtype_code);
#if HEAD_DIM == 128
    const float q2 = load_elem(q_in, qb + 64 + lane, dtype_code);
    const float q3 = load_elem(q_in, qb + 96 + lane, dtype_code);
    const float do2 = load_elem(d_out_in, qb + 64 + lane, dtype_code);
    const float do3 = load_elem(d_out_in, qb + 96 + lane, dtype_code);
    d_part += do2 * load_elem(out_in, qb + 64 + lane, dtype_code)
            + do3 * load_elem(out_in, qb + 96 + lane, dtype_code);
#else
    const float q2 = 0.0f, q3 = 0.0f, do2 = 0.0f, do3 = 0.0f;
#endif
    const float D_q = warp_sum_32(d_part) + warp_sum_32(td);
    const float lse = lse_in[bqh];
    const float ss = scale_ss_in[bqh];
    const int n_vis = n_vis_in[bqh];
    const int q_doc = doc_id[(long long)b * T + q_pos];

    if (lane == 0) {
        D_q_out[bqh] = D_q;
        atomicAdd(&d_sink_out[h], -expf(sink_sigma[h] - lse) * D_q);
    }

    float dq0 = 0.0f, dq1 = 0.0f, dq2 = 0.0f, dq3 = 0.0f;
    float d_ss = 0.0f;

    // 1. 开放尾槽反向
    {
        float u0, u1, u2, u3, v0, v1, v2, v3, om, oQ;
        int o_start, o_len;
        l2_reconstruct_open_tail_warp(
            k_in, v_in, Tail_ckpt, b_flags, w_eff_buf,
            b, h, bh, T, H, n_ckpt, q_pos, dtype_code, 0,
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
        float da = warp_sum_32(da_v);
        if (has_dtop) {
            for (int r = 0; r < TOP_K; ++r) {
                if (sh_top_ln[warp][r] >= 2 && sh_top_st[warp][r] == o_start) da += sh_top_da[warp][r];
            }
        }
        const float alpha = expf(ss * dot + logf(fmaxf(om, 1e-12f)) - lse);
        const float d_lgt = alpha * (da - D_q);
        const float d_m_o = d_lgt * inv_om;
        const float ss_dlgt = ss * d_lgt;
        d_ss += d_lgt * dot;

        dq0 += ss_dlgt * ok0;
        dq1 += ss_dlgt * ok1;
        const float dk_o0 = ss_dlgt * q0, dk_o1 = ss_dlgt * q1;
        const float dv_o0 = alpha * do0, dv_o1 = alpha * do1;
        float gc_dot = dk_o0 * ok0 + dk_o1 * ok1 + dv_o0 * ov0 + dv_o1 * ov1;
        const long long bt_vec = ((long long)bh * T + q_pos) * HEAD_DIM;
        if (direct_store) {
            G_k_by_t[bt_vec + lane] = dk_o0;
            G_k_by_t[bt_vec + 32 + lane] = dk_o1;
            G_v_by_t[bt_vec + lane] = dv_o0;
            G_v_by_t[bt_vec + 32 + lane] = dv_o1;
        } else {
            atomicAdd(&G_k_by_t[bt_vec + lane], dk_o0);
            atomicAdd(&G_k_by_t[bt_vec + 32 + lane], dk_o1);
            atomicAdd(&G_v_by_t[bt_vec + lane], dv_o0);
            atomicAdd(&G_v_by_t[bt_vec + 32 + lane], dv_o1);
        }
#if HEAD_DIM == 128
        dq2 += ss_dlgt * ok2;
        dq3 += ss_dlgt * ok3;
        const float dk_o2 = ss_dlgt * q2, dk_o3 = ss_dlgt * q3;
        const float dv_o2 = alpha * do2, dv_o3 = alpha * do3;
        gc_dot += dk_o2 * ok2 + dk_o3 * ok3 + dv_o2 * ov2 + dv_o3 * ov3;
        if (direct_store) {
            G_k_by_t[bt_vec + 64 + lane] = dk_o2;
            G_k_by_t[bt_vec + 96 + lane] = dk_o3;
            G_v_by_t[bt_vec + 64 + lane] = dv_o2;
            G_v_by_t[bt_vec + 96 + lane] = dv_o3;
        } else {
            atomicAdd(&G_k_by_t[bt_vec + 64 + lane], dk_o2);
            atomicAdd(&G_k_by_t[bt_vec + 96 + lane], dk_o3);
            atomicAdd(&G_v_by_t[bt_vec + 64 + lane], dv_o2);
            atomicAdd(&G_v_by_t[bt_vec + 96 + lane], dv_o3);
        }
#endif
        gc_dot = warp_sum_32(gc_dot);
        if (lane == 0) {
            inv_om_by_t[(long long)bh * T + q_pos] = inv_om;
            if (direct_store) G_c_by_t[(long long)bh * T + q_pos] = d_m_o - gc_dot * inv_om;
            else atomicAdd(&G_c_by_t[(long long)bh * T + q_pos], d_m_o - gc_dot * inv_om);
        }
    }

    // 2. 粗页 + 展开/未闭合细槽对 dq / d_ss 反向
    const int p_off = page_head_offs[bh];
    const int p_end = page_head_offs[bh + 1];
    for (int p = p_off; p < p_end; ++p) {
        const int p_doc = page_docs[p];
        if (p_doc != q_doc) {
            if (is_simple && p_doc > q_doc) break;
            continue;
        }
        const int p_st = page_slot_start[p];
        const int p_cnt = page_slot_cnt[p];
        if (p_cnt <= 0) continue;
        if (slot_ends[p_st] >= q_pos) {
            if (is_simple) break;
            continue;
        }
        const int close_pos = has_close_pos
            ? page_close_pos[p]
            : ((p_cnt == page_size) ? slot_ends[p_st + p_cnt - 1] : 0x7fffffff);
        const bool is_closed_p = (close_pos < q_pos);
        if (is_closed_p && !l2_page_in_sel(sel_ptr, top_k2, p)) {
            const long long poff = (long long)p * HEAD_DIM;
            const float pk0 = page_k_mean[poff + lane];
            const float pk1 = page_k_mean[poff + 32 + lane];
            const float pv0 = page_v_mean[poff + lane];
            const float pv1 = page_v_mean[poff + 32 + lane];
            float dot = q0 * pk0 + q1 * pk1;
            float da = do0 * pv0 + do1 * pv1;
#if HEAD_DIM == 128
            const float pk2 = page_k_mean[poff + 64 + lane];
            const float pk3 = page_k_mean[poff + 96 + lane];
            const float pv2 = page_v_mean[poff + 64 + lane];
            const float pv3 = page_v_mean[poff + 96 + lane];
            dot += q2 * pk2 + q3 * pk3;
            da += do2 * pv2 + do3 * pv3;
#endif
            dot = warp_sum_32(dot);
            da = warp_sum_32(da);
            const float alpha = expf(ss * dot + page_log_m[p] - lse);
            const float d_lgt = alpha * (da - D_q);
            const float ss_dlgt = ss * d_lgt;
            d_ss += d_lgt * dot;
            dq0 += ss_dlgt * pk0;
            dq1 += ss_dlgt * pk1;
#if HEAD_DIM == 128
            dq2 += ss_dlgt * pk2;
            dq3 += ss_dlgt * pk3;
#endif
        } else {
            for (int i = 0; i < p_cnt; ++i) {
                const int s = p_st + i;
                if (!is_closed_p && slot_ends[s] >= q_pos) break;
                const long long soff = (long long)s * HEAD_DIM;
                const float sk0 = K_slot[soff + lane];
                const float sk1 = K_slot[soff + 32 + lane];
                const float sv0 = V_slot[soff + lane];
                const float sv1 = V_slot[soff + 32 + lane];
                float dot = q0 * sk0 + q1 * sk1;
                float da_v = do0 * sv0 + do1 * sv1;
#if HEAD_DIM == 128
                const float sk2 = K_slot[soff + 64 + lane];
                const float sk3 = K_slot[soff + 96 + lane];
                const float sv2 = V_slot[soff + 64 + lane];
                const float sv3 = V_slot[soff + 96 + lane];
                dot += q2 * sk2 + q3 * sk3;
                da_v += do2 * sv2 + do3 * sv3;
#endif
                dot = warp_sum_32(dot);
                float da = warp_sum_32(da_v);
                if (has_dtop && slot_lens[s] >= 2) {
                    const int st_s = slot_starts[s];
                    for (int r = 0; r < TOP_K; ++r) {
                        if (sh_top_ln[warp][r] >= 2 && sh_top_st[warp][r] == st_s) da += sh_top_da[warp][r];
                    }
                }
                const float alpha = expf(ss * dot + log_M_slot[s] - lse);
                const float d_lgt = alpha * (da - D_q);
                const float ss_dlgt = ss * d_lgt;
                d_ss += d_lgt * dot;
                dq0 += ss_dlgt * sk0;
                dq1 += ss_dlgt * sk1;
#if HEAD_DIM == 128
                dq2 += ss_dlgt * sk2;
                dq3 += ss_dlgt * sk3;
#endif
            }
        }
    }

    store_elem(dq_out, qb + lane, dq0, dtype_code);
    store_elem(dq_out, qb + 32 + lane, dq1, dtype_code);
#if HEAD_DIM == 128
    store_elem(dq_out, qb + 64 + lane, dq2, dtype_code);
    store_elem(dq_out, qb + 96 + lane, dq3, dtype_code);
#endif
    if (lane == 0) {
        atomicAdd(&d_gamma_out[h], d_ss * logf((float)max(1, n_vis)) * inv_sqrt_d);
    }
}

// Kernel L2-6c: 两跳反向 KV（1 CTA / page，SMEM 分块缓存 Q & dO，128 线程活跃查询压缩，零原子冲突 + 0 spill）
#if HEAD_DIM == 128
#define L2_KV_QTILE 16
#else
#define L2_KV_QTILE 32
#endif
extern "C" __global__ __launch_bounds__(128, 2) void l2_twohop_bwd_kv_kernel(
    const void* __restrict__ q_in,
    const void* __restrict__ d_out_in,
    const int* __restrict__ top_page_idx,
    const int* __restrict__ query_indices,
    const int* __restrict__ doc_id,
    const float* __restrict__ lse_in,
    const float* __restrict__ scale_ss_in,
    const float* __restrict__ D_q_in,
    const int* __restrict__ top_slot_starts,
    const int* __restrict__ top_slot_lens,
    const float* __restrict__ d_top_alpha,
    const int* __restrict__ bh_flags,
    const float* __restrict__ K_slot,
    const float* __restrict__ V_slot,
    const float* __restrict__ M_slot,
    const float* __restrict__ log_M_slot,
    const int* __restrict__ slot_starts,
    const int* __restrict__ slot_lens,
    const int* __restrict__ slot_ends,
    const float* __restrict__ page_k_mean,
    const float* __restrict__ page_v_mean,
    const float* __restrict__ page_m,
    const float* __restrict__ page_log_m,
    const int* __restrict__ page_docs,
    const int* __restrict__ page_slot_start,
    const int* __restrict__ page_slot_cnt,
    const int* __restrict__ page_bh,
    const int* __restrict__ page_close_pos,
    float* __restrict__ dK_slot,
    float* __restrict__ dV_slot,
    float* __restrict__ dM_slot,
    float* __restrict__ d_page_k,
    float* __restrict__ d_page_v,
    float* __restrict__ d_page_m,
    const unsigned char* __restrict__ active_mask,
    int B,
    int T,
    int T_q,
    int H,
    int P_tot,
    int page_size,
    int top_k2,
    int has_qidx,
    int has_dtop,
    int dtype_code,
    int has_amask,
    int has_close_pos,
    int need_page_grad
) {
    __shared__ float sh_Q[L2_KV_QTILE][HEAD_DIM];
    __shared__ float sh_dO[L2_KV_QTILE][HEAD_DIM];
    __shared__ float sh_pk[HEAD_DIM];
    __shared__ float sh_pv[HEAD_DIM];
    __shared__ int sh_qp[L2_KV_QTILE];
    __shared__ float sh_lse[L2_KV_QTILE];
    __shared__ float sh_ss[L2_KV_QTILE];
    __shared__ float sh_Dq[L2_KV_QTILE];
    __shared__ int sh_top_st[L2_KV_QTILE][TOP_K];
    __shared__ int sh_top_ln[L2_KV_QTILE][TOP_K];
    __shared__ float sh_top_da[L2_KV_QTILE][TOP_K];
    __shared__ int sh_exp_iq[128 + L2_KV_QTILE];
    __shared__ int sh_crs_iq[128];
    __shared__ int sh_n_exp;
    __shared__ int sh_n_crs;
    __shared__ int sh_stop_scan;

    const int p = blockIdx.x;
    if (p >= P_tot) return;
    (void)B;

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    const int bh = page_bh[p];
    const int b = bh / H;
    const int h = bh - b * H;
    const int p_st = page_slot_start[p];
    const int p_cnt = page_slot_cnt[p];
    if (p_cnt <= 0) return;

    const int p_doc = page_docs[p];
    const int first_end = slot_ends[p_st];
    const int close_pos = has_close_pos
        ? page_close_pos[p]
        : ((p_cnt == page_size) ? slot_ends[p_st + p_cnt - 1] : 0x7fffffff);
    const bool can_close = (close_pos < 0x7fffffff);
    const bool is_simple = (bh_flags[bh] & 1) != 0;
    const float logM_p = can_close ? page_log_m[p] : 0.0f;

    if (tid == 0) {
        sh_n_exp = 0;
        sh_n_crs = 0;
        sh_stop_scan = 0;
    }
    if (can_close && tid < HEAD_DIM) {
        const long long poff = (long long)p * HEAD_DIM;
        sh_pk[tid] = page_k_mean[poff + tid];
        sh_pv[tid] = page_v_mean[poff + tid];
    }
    __syncthreads();

    float dkp0 = 0.0f, dkp1 = 0.0f, dvp0 = 0.0f, dvp1 = 0.0f;
#if HEAD_DIM == 128
    float dkp2 = 0.0f, dkp3 = 0.0f, dvp2 = 0.0f, dvp3 = 0.0f;
#endif
    float dmp = 0.0f;
    bool any_crs = false;

    int iq_base = (!has_qidx && is_simple) ? min(T_q, first_end + 1) : 0;
    bool scan_done = (iq_base >= T_q);

    while (true) {
        if (!scan_done) {
            if (tid == 0) {
                sh_n_crs = 0;
                if (!has_qidx && is_simple) {
                    const int iq_last = min(T_q - 1, iq_base + 127);
                    if (iq_last >= T || doc_id[(long long)b * T + iq_last] > p_doc) {
                        sh_stop_scan = 1;
                    }
                }
            }
            __syncthreads();

            // 128 线程并行筛选活跃查询并分流 Step A (coarse) 与 Step B (expand/unclosed)
            const int iq = iq_base + tid;
            int cls = 0;
            if (iq < T_q) {
                const long long bqh = ((long long)b * T_q + iq) * H + h;
                if (!has_amask || active_mask[bqh] != 0) {
                    const int qp = has_qidx ? query_indices[(long long)b * T_q + iq] : iq;
                    if (qp > first_end && qp < T) {
                        const int qd = doc_id[(long long)b * T + qp];
                        if (qd == p_doc) {
                            if (can_close && qp > close_pos) {
                                cls = l2_page_in_sel(top_page_idx + bqh * top_k2, top_k2, p) ? 2 : 1;
                            } else {
                                cls = 2;
                            }
                        }
                    }
                }
            }

            const unsigned int lt_m = (lane == 0) ? 0u : ((1u << lane) - 1u);
            const unsigned int m_crs = __ballot_sync(0xffffffffu, cls == 1);
            if (m_crs != 0u) {
                int base_c = 0;
                if (lane == 0) base_c = atomicAdd(&sh_n_crs, __popc(m_crs));
                base_c = __shfl_sync(0xffffffffu, base_c, 0);
                if (cls == 1) {
                    sh_crs_iq[base_c + __popc(m_crs & lt_m)] = iq;
                }
            }
            const unsigned int m_exp = __ballot_sync(0xffffffffu, cls == 2);
            if (m_exp != 0u) {
                int base_e = 0;
                if (lane == 0) base_e = atomicAdd(&sh_n_exp, __popc(m_exp));
                base_e = __shfl_sync(0xffffffffu, base_e, 0);
                if (cls == 2) {
                    sh_exp_iq[base_e + __popc(m_exp & lt_m)] = iq;
                }
            }
            __syncthreads();

            // Step A (Coarse): 4 warps 并行直算未展开粗页梯度（每个粗查询仅读 DRAM 1 次）
            const int n_crs = sh_n_crs;
            const bool stop_now = (sh_stop_scan != 0);
            if (can_close && n_crs > 0) {
                any_crs = true;
                const float pk0 = sh_pk[lane];
                const float pk1 = sh_pk[32 + lane];
                const float pv0 = sh_pv[lane];
                const float pv1 = sh_pv[32 + lane];
#if HEAD_DIM == 128
                const float pk2 = sh_pk[64 + lane];
                const float pk3 = sh_pk[96 + lane];
                const float pv2 = sh_pv[64 + lane];
                const float pv3 = sh_pv[96 + lane];
#endif
                for (int c_idx = warp; c_idx < n_crs; c_idx += 4) {
                    const int iq_c = sh_crs_iq[c_idx];
                    const long long bqh = ((long long)b * T_q + iq_c) * H + h;
                    const long long qb = bqh * HEAD_DIM;
                    const float q0 = load_elem(q_in, qb + lane, dtype_code);
                    const float q1 = load_elem(q_in, qb + 32 + lane, dtype_code);
                    const float do0 = load_elem(d_out_in, qb + lane, dtype_code);
                    const float do1 = load_elem(d_out_in, qb + 32 + lane, dtype_code);
                    float dot = q0 * pk0 + q1 * pk1;
                    float da = do0 * pv0 + do1 * pv1;
#if HEAD_DIM == 128
                    const float q2 = load_elem(q_in, qb + 64 + lane, dtype_code);
                    const float q3 = load_elem(q_in, qb + 96 + lane, dtype_code);
                    const float do2 = load_elem(d_out_in, qb + 64 + lane, dtype_code);
                    const float do3 = load_elem(d_out_in, qb + 96 + lane, dtype_code);
                    dot += q2 * pk2 + q3 * pk3;
                    da += do2 * pv2 + do3 * pv3;
#endif
                    dot = warp_sum_32(dot);
                    da = warp_sum_32(da);
                    const float ss = scale_ss_in[bqh];
                    const float alpha = expf(ss * dot + logM_p - lse_in[bqh]);
                    const float d_lgt = alpha * (da - D_q_in[bqh]);
                    const float ss_dlgt = ss * d_lgt;
                    dkp0 += ss_dlgt * q0; dkp1 += ss_dlgt * q1;
                    dvp0 += alpha * do0; dvp1 += alpha * do1;
#if HEAD_DIM == 128
                    dkp2 += ss_dlgt * q2; dkp3 += ss_dlgt * q3;
                    dvp2 += alpha * do2; dvp3 += alpha * do3;
#endif
                    dmp += d_lgt;
                }
                __syncthreads();
            }

            iq_base += 128;
            if (iq_base >= T_q || stop_now) {
                scan_done = true;
            }
        }

        // Step B (Expand/Unclosed): 从 sh_exp_iq 每次取出 L2_KV_QTILE 个查询进 SMEM（Q & dO 仅加载 1 次，复用全部 p_cnt 槽！）
        const int total_e = sh_n_exp;
        int off_e = 0;
        while ((total_e - off_e >= L2_KV_QTILE) || (scan_done && (total_e - off_e > 0))) {
            const int cnt_e = min(L2_KV_QTILE, total_e - off_e);
            for (int idx = tid; idx < cnt_e * HEAD_DIM; idx += 128) {
                const int t = idx / HEAD_DIM;
                const int d = idx - t * HEAD_DIM;
                const int iq_e = sh_exp_iq[off_e + t];
                const long long bqh = ((long long)b * T_q + iq_e) * H + h;
                const long long qb = bqh * HEAD_DIM + d;
                sh_Q[t][d] = load_elem(q_in, qb, dtype_code);
                sh_dO[t][d] = load_elem(d_out_in, qb, dtype_code);
            }
            if (tid < cnt_e) {
                const int iq_e = sh_exp_iq[off_e + tid];
                const long long bqh = ((long long)b * T_q + iq_e) * H + h;
                sh_qp[tid] = has_qidx ? query_indices[(long long)b * T_q + iq_e] : iq_e;
                sh_lse[tid] = lse_in[bqh];
                sh_ss[tid] = scale_ss_in[bqh];
                sh_Dq[tid] = D_q_in[bqh];
                if (has_dtop) {
                    const long long tbase = bqh * TOP_K;
                    #pragma unroll
                    for (int r = 0; r < TOP_K; ++r) {
                        const int tln = top_slot_lens[tbase + r];
                        sh_top_st[tid][r] = top_slot_starts[tbase + r];
                        sh_top_ln[tid][r] = tln;
                        sh_top_da[tid][r] = (tln >= 2) ? d_top_alpha[tbase + r] : 0.0f;
                    }
                }
            }
            __syncthreads();

            for (int i = warp; i < p_cnt; i += 4) {
                const int s = p_st + i;
                const int st_s = slot_starts[s];
                const int ln_s = slot_lens[s];
                const int end_s = slot_ends[s];
                const long long soff = (long long)s * HEAD_DIM;
                const float ks0 = K_slot[soff + lane];
                const float ks1 = K_slot[soff + 32 + lane];
                const float vs0 = V_slot[soff + lane];
                const float vs1 = V_slot[soff + 32 + lane];
#if HEAD_DIM == 128
                const float ks2 = K_slot[soff + 64 + lane];
                const float ks3 = K_slot[soff + 96 + lane];
                const float vs2 = V_slot[soff + 64 + lane];
                const float vs3 = V_slot[soff + 96 + lane];
#endif
                const float logM_s = log_M_slot[s];
                float dks0 = 0.0f, dks1 = 0.0f, dvs0 = 0.0f, dvs1 = 0.0f;
#if HEAD_DIM == 128
                float dks2 = 0.0f, dks3 = 0.0f, dvs2 = 0.0f, dvs3 = 0.0f;
#endif
                float dms = 0.0f;

                for (int t = 0; t < cnt_e; ++t) {
                    if (sh_qp[t] <= end_s) continue;
                    const float q0 = sh_Q[t][lane];
                    const float q1 = sh_Q[t][32 + lane];
                    const float do0 = sh_dO[t][lane];
                    const float do1 = sh_dO[t][32 + lane];
                    float dot = q0 * ks0 + q1 * ks1;
                    float da_v = do0 * vs0 + do1 * vs1;
#if HEAD_DIM == 128
                    const float q2 = sh_Q[t][64 + lane];
                    const float q3 = sh_Q[t][96 + lane];
                    const float do2 = sh_dO[t][64 + lane];
                    const float do3 = sh_dO[t][96 + lane];
                    dot += q2 * ks2 + q3 * ks3;
                    da_v += do2 * vs2 + do3 * vs3;
#endif
                    dot = warp_sum_32(dot);
                    float da = warp_sum_32(da_v);
                    if (has_dtop && ln_s >= 2) {
                        #pragma unroll
                        for (int r = 0; r < TOP_K; ++r) {
                            if (sh_top_ln[t][r] >= 2 && sh_top_st[t][r] == st_s) {
                                da += sh_top_da[t][r];
                            }
                        }
                    }
                    const float ss = sh_ss[t];
                    const float alpha = expf(ss * dot + logM_s - sh_lse[t]);
                    const float d_lgt = alpha * (da - sh_Dq[t]);
                    const float ss_dlgt = ss * d_lgt;
                    dks0 += ss_dlgt * q0; dks1 += ss_dlgt * q1;
                    dvs0 += alpha * do0; dvs1 += alpha * do1;
#if HEAD_DIM == 128
                    dks2 += ss_dlgt * q2; dks3 += ss_dlgt * q3;
                    dvs2 += alpha * do2; dvs3 += alpha * do3;
#endif
                    dms += d_lgt;
                }
                dK_slot[soff + lane] += dks0;
                dK_slot[soff + 32 + lane] += dks1;
                dV_slot[soff + lane] += dvs0;
                dV_slot[soff + 32 + lane] += dvs1;
#if HEAD_DIM == 128
                dK_slot[soff + 64 + lane] += dks2;
                dK_slot[soff + 96 + lane] += dks3;
                dV_slot[soff + 64 + lane] += dvs2;
                dV_slot[soff + 96 + lane] += dvs3;
#endif
                if (lane == 0) dM_slot[s] += dms / fmaxf(M_slot[s], 1e-12f);
            }
            __syncthreads();
            off_e += cnt_e;
        }

        if (scan_done) break;

        if (off_e > 0) {
            const int rem_e = total_e - off_e;
            if (tid < rem_e) {
                sh_exp_iq[tid] = sh_exp_iq[off_e + tid];
            }
            if (tid == 0) sh_n_exp = rem_e;
            __syncthreads();
        }
    }

    // 归约 4-warp Step A 粗页梯度并链式分摊回全部 p_cnt 子槽（复用 sh_Q / sh_dO / sh_lse）
    if (can_close && any_crs) {
        sh_Q[warp][lane] = dkp0;
        sh_Q[warp][32 + lane] = dkp1;
        sh_dO[warp][lane] = dvp0;
        sh_dO[warp][32 + lane] = dvp1;
#if HEAD_DIM == 128
        sh_Q[warp][64 + lane] = dkp2;
        sh_Q[warp][96 + lane] = dkp3;
        sh_dO[warp][64 + lane] = dvp2;
        sh_dO[warp][96 + lane] = dvp3;
#endif
        if (lane == 0) sh_lse[warp] = dmp;
        __syncthreads();

        const float tot_dkp0 = sh_Q[0][lane] + sh_Q[1][lane] + sh_Q[2][lane] + sh_Q[3][lane];
        const float tot_dkp1 = sh_Q[0][32 + lane] + sh_Q[1][32 + lane] + sh_Q[2][32 + lane] + sh_Q[3][32 + lane];
        const float tot_dvp0 = sh_dO[0][lane] + sh_dO[1][lane] + sh_dO[2][lane] + sh_dO[3][lane];
        const float tot_dvp1 = sh_dO[0][32 + lane] + sh_dO[1][32 + lane] + sh_dO[2][32 + lane] + sh_dO[3][32 + lane];
        const float pk0 = sh_pk[lane];
        const float pk1 = sh_pk[32 + lane];
        const float pv0 = sh_pv[lane];
        const float pv1 = sh_pv[32 + lane];
#if HEAD_DIM == 128
        const float tot_dkp2 = sh_Q[0][64 + lane] + sh_Q[1][64 + lane] + sh_Q[2][64 + lane] + sh_Q[3][64 + lane];
        const float tot_dkp3 = sh_Q[0][96 + lane] + sh_Q[1][96 + lane] + sh_Q[2][96 + lane] + sh_Q[3][96 + lane];
        const float tot_dvp2 = sh_dO[0][64 + lane] + sh_dO[1][64 + lane] + sh_dO[2][64 + lane] + sh_dO[3][64 + lane];
        const float tot_dvp3 = sh_dO[0][96 + lane] + sh_dO[1][96 + lane] + sh_dO[2][96 + lane] + sh_dO[3][96 + lane];
        const float pk2 = sh_pk[64 + lane];
        const float pk3 = sh_pk[96 + lane];
        const float pv2 = sh_pv[64 + lane];
        const float pv3 = sh_pv[96 + lane];
#endif
        const float tot_dmp = sh_lse[0] + sh_lse[1] + sh_lse[2] + sh_lse[3];
        const float M_p = page_m[p];
        const float inv_Mp = 1.0f / fmaxf(M_p, 1e-12f);
        const float dM_p = tot_dmp * inv_Mp;

        if (need_page_grad && warp == 0) {
            const long long poff = (long long)p * HEAD_DIM;
            d_page_k[poff + lane] = tot_dkp0;
            d_page_k[poff + 32 + lane] = tot_dkp1;
            d_page_v[poff + lane] = tot_dvp0;
            d_page_v[poff + 32 + lane] = tot_dvp1;
#if HEAD_DIM == 128
            d_page_k[poff + 64 + lane] = tot_dkp2;
            d_page_k[poff + 96 + lane] = tot_dkp3;
            d_page_v[poff + 64 + lane] = tot_dvp2;
            d_page_v[poff + 96 + lane] = tot_dvp3;
#endif
            if (lane == 0) d_page_m[p] = dM_p;
        }

        for (int i = warp; i < p_cnt; i += 4) {
            const int s = p_st + i;
            const long long soff = (long long)s * HEAD_DIM;
            const float ms = M_slot[s];
            const float ws = ms * inv_Mp;
            const float ks0 = K_slot[soff + lane];
            const float ks1 = K_slot[soff + 32 + lane];
            const float vs0 = V_slot[soff + lane];
            const float vs1 = V_slot[soff + 32 + lane];
            float corr = tot_dkp0 * (ks0 - pk0) + tot_dkp1 * (ks1 - pk1) + tot_dvp0 * (vs0 - pv0) + tot_dvp1 * (vs1 - pv1);
            dK_slot[soff + lane] += ws * tot_dkp0;
            dK_slot[soff + 32 + lane] += ws * tot_dkp1;
            dV_slot[soff + lane] += ws * tot_dvp0;
            dV_slot[soff + 32 + lane] += ws * tot_dvp1;
#if HEAD_DIM == 128
            const float ks2 = K_slot[soff + 64 + lane];
            const float ks3 = K_slot[soff + 96 + lane];
            const float vs2 = V_slot[soff + 64 + lane];
            const float vs3 = V_slot[soff + 96 + lane];
            corr += tot_dkp2 * (ks2 - pk2) + tot_dkp3 * (ks3 - pk3) + tot_dvp2 * (vs2 - pv2) + tot_dvp3 * (vs3 - pv3);
            dK_slot[soff + 64 + lane] += ws * tot_dkp2;
            dK_slot[soff + 96 + lane] += ws * tot_dkp3;
            dV_slot[soff + 64 + lane] += ws * tot_dvp2;
            dV_slot[soff + 96 + lane] += ws * tot_dvp3;
#endif
            corr = warp_sum_32(corr);
            if (lane == 0) dM_slot[s] += dM_p + corr * inv_Mp;
        }
    }
}
"""

_L2_KERNEL_NAMES = (
    "l2_plan_pages_kernel",
    "l2_fill_page_meta_kernel",
    "l2_pack_reduce_kernel",
    "l2_pack_bwd_kernel",
    "l2_pack_bwd_ste_kernel",
    "l2_hot_fwd_kernel",
    "l2_hot_bwd_q_kernel",
    "l2_hot_bwd_kv_kernel",
    "l2_twohop_fwd_kernel",
    "l2_twohop_bwd_q_kernel",
    "l2_twohop_bwd_kv_kernel",
)


def _get_l2_kernels(head_dim: int, sm_major: int, sm_minor: int, top_k: int = 4) -> dict[str, Any]:
    if head_dim not in (64, 128):
        raise ValueError(f"slot_l2_v4 NVRTC 仅支持 head_dim in (64, 128)，得到 {head_dim}")
    if not (1 <= int(top_k) <= 8):
        raise ValueError(f"slot_l2_v4 NVRTC 仅支持 1 <= top_k <= 8，得到 {top_k}")
    top_k = int(top_k)
    key = (head_dim, top_k, sm_major, sm_minor)
    cached = _L2_KERNEL_CACHE.get(key)
    if cached is not None:
        return cached

    flags = [f"-DHEAD_DIM={head_dim}", f"-DTOP_K={top_k}", "--use_fast_math"]
    raw_bin, bin_kind, cache_hit = _compile_with_cache(_L2_CUDA_SOURCE, sm_major, sm_minor, flags, tag="slot_l2_v4")
    _ensure_thread_ctx()

    cu = _CU_LIB
    mod = ctypes.c_void_p()
    bin_buf = (ctypes.c_ubyte * len(raw_bin)).from_buffer_copy(raw_bin)
    rc = cu.cuModuleLoadData(ctypes.byref(mod), ctypes.cast(bin_buf, ctypes.c_void_p))
    if rc != 0:
        raise RuntimeError(f"cuModuleLoadData (slot_l2_v4/{bin_kind}) 失败：{rc}")

    funcs: dict[str, ctypes.c_void_p] = {}
    meta: dict[str, dict[str, int]] = {}
    for name in _L2_KERNEL_NAMES:
        fn = ctypes.c_void_p()
        rc = cu.cuModuleGetFunction(ctypes.byref(fn), mod, name.encode("utf-8"))
        if rc != 0:
            cu.cuModuleUnload(mod)
            raise RuntimeError(f"cuModuleGetFunction (slot_l2_v4/{name}) 失败：{rc}")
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
        "sm": f"sm_{sm_major}{sm_minor}",
    }
    _L2_KERNEL_CACHE[key] = entry
    return entry


def _accum_slot_bwd(
    accum: dict[str, Any],
    dK_r: torch.Tensor,
    dV_r: torch.Tensor,
    dM_r: torch.Tensor,
    G_k_r: torch.Tensor,
    G_v_r: torch.Tensor,
    G_c_r: torch.Tensor,
    inv_om_r: torch.Tensor,
    gv_is_bf16: int = 0,
) -> None:
    if accum["dK"] is None:
        accum["dK"] = dK_r
        accum["dV"] = dV_r
        accum["dM"] = dM_r
        accum["G_k"] = G_k_r
        accum["G_v"] = G_v_r
        accum["G_c"] = G_c_r
        accum["inv_om"] = inv_om_r
        accum["gv_is_bf16"] = gv_is_bf16
    else:
        accum["dK"].add_(dK_r)
        accum["dV"].add_(dV_r)
        accum["dM"].add_(dM_r)
        if accum["gv_is_bf16"]:
            accum["G_k"] = accum["G_k"].float()
            accum["G_v"] = accum["G_v"].float()
            accum["gv_is_bf16"] = 0
        accum["G_k"].add_(G_k_r.float() if gv_is_bf16 else G_k_r)
        accum["G_v"].add_(G_v_r.float() if gv_is_bf16 else G_v_r)
        accum["G_c"].add_(G_c_r)
        torch.maximum(accum["inv_om"], inv_om_r, out=accum["inv_om"])


# ---------------------------------------------------------------------------
# L2 Packing: NVRTC + Eager
# ---------------------------------------------------------------------------

def l2_pack_pages_v4_eager(
    slot_k: torch.Tensor,
    slot_v: torch.Tensor,
    slot_m: torch.Tensor,
    slot_docs: torch.Tensor,
    head_offs: torch.Tensor,
    page_size: int = 16,
    *,
    slot_ends: torch.Tensor | None = None,
    page_open_prob: torch.Tensor | None = None,
    page_forced_open: torch.Tensor | None = None,
    page_rand_open: torch.Tensor | None = None,
    page_max_slots: int = 64,
) -> dict[str, Any]:
    """L2 章页打包纯 PyTorch 参考实现（支持固定 page_size 与方案 A 自适应 PageGate + page_close_pos + L1 同构无偏 Merge-STE）。"""
    page_size = int(page_size)
    page_max_slots = int(page_max_slots)
    if page_size < 1:
        raise ValueError(f"page_size 必须 >= 1，得到 {page_size}")
    if page_max_slots < 1:
        raise ValueError(f"page_max_slots 必须 >= 1，得到 {page_max_slots}")
    device = slot_k.device
    S_tot = int(slot_k.shape[0])
    dh = int(slot_k.shape[-1])
    BH = int(head_offs.numel()) - 1
    adaptive = page_open_prob is not None
    max_slots = page_max_slots if adaptive else page_size

    if adaptive and (page_open_prob.ndim != 1 or int(page_open_prob.shape[0]) != S_tot):
        raise ValueError(f"page_open_prob 形状必须为 ({S_tot},)，得到 {tuple(page_open_prob.shape)}")
    if page_forced_open is not None and (page_forced_open.ndim != 1 or int(page_forced_open.shape[0]) != S_tot):
        raise ValueError(f"page_forced_open 形状必须为 ({S_tot},)，得到 {tuple(page_forced_open.shape)}")
    if page_rand_open is not None and (page_rand_open.ndim != 1 or int(page_rand_open.shape[0]) != S_tot):
        raise ValueError(f"page_rand_open 形状必须为 ({S_tot},)，得到 {tuple(page_rand_open.shape)}")

    has_close_pos = (slot_ends is not None) or adaptive
    if slot_ends is not None:
        ends_cpu = slot_ends.detach().cpu().tolist()
    elif adaptive:
        ends_cpu = list(range(S_tot))
    else:
        ends_cpu = None

    offs_cpu = head_offs.detach().cpu().tolist()
    docs_cpu = slot_docs.detach().cpu().tolist()
    prob_cpu = page_open_prob.detach().float().cpu().tolist() if adaptive else None
    forced_cpu = page_forced_open.detach().to(torch.bool).cpu().tolist() if (adaptive and page_forced_open is not None) else None
    rand_cpu = page_rand_open.detach().to(torch.bool).cpu().tolist() if (adaptive and page_rand_open is not None) else None

    k_f = slot_k.float()
    v_f = slot_v.float()
    m_f = slot_m.float()

    p_starts: list[int] = []
    p_cnts: list[int] = []
    p_docs: list[int] = []
    p_bhs: list[int] = []
    p_close: list[int] = []
    p_ste_elig: list[bool] = []
    p_head_offs = [0]
    hard_open_list = [False] * S_tot

    for bh in range(BH):
        s0 = int(offs_cpu[bh])
        s1 = int(offs_cpu[bh + 1])
        s = s0
        prev_cnt = 0
        prev_doc = -0x7FFFFFFF
        while s < s1:
            sd = int(docs_cpu[s])
            st = s
            is_first = (s == s0)
            doc_chg = (not is_first) and (sd != prev_doc)
            cap_hit = (not is_first) and (prev_cnt >= max_slots)
            f_in = bool(forced_cpu[s]) if forced_cpu is not None else False
            eff_forced = is_first or doc_chg or cap_hit or f_in
            hard_open_list[s] = True
            p_ste_elig.append((not eff_forced) if adaptive else False)

            cnt = 1
            s += 1
            while s < s1 and cnt < max_slots and int(docs_cpu[s]) == sd:
                if adaptive:
                    nf = bool(forced_cpu[s]) if forced_cpu is not None else False
                    nr = bool(rand_cpu[s]) if rand_cpu is not None else False
                    np_ = float(prob_cpu[s]) >= 0.5
                    if nf or nr or np_:
                        break
                cnt += 1
                s += 1

            p_starts.append(st)
            p_cnts.append(cnt)
            p_docs.append(sd)
            p_bhs.append(bh)

            if ends_cpu is not None:
                s_end = st + cnt - 1
                cpos = 2147483647
                if cnt == max_slots:
                    cpos = int(ends_cpu[s_end])
                elif s_end + 1 < s1 and int(docs_cpu[s_end + 1]) != sd:
                    cpos = int(ends_cpu[s_end])
                elif adaptive and s_end + 1 < s1 and int(docs_cpu[s_end + 1]) == sd:
                    cpos = int(ends_cpu[s_end + 1])
                p_close.append(cpos)

            prev_cnt = cnt
            prev_doc = sd
        p_head_offs.append(len(p_starts))

    page_hard_open = torch.tensor(hard_open_list, dtype=torch.bool, device=device)
    P_tot = len(p_starts)
    if P_tot == 0:
        z_k = torch.empty((0, dh), dtype=torch.float32, device=device)
        if adaptive and page_open_prob.requires_grad:
            z_k = z_k + 0.0 * page_open_prob.float().sum()
        res: dict[str, Any] = {
            "page_k_mean": z_k,
            "page_v_mean": torch.empty((0, dh), dtype=torch.float32, device=device),
            "page_m": torch.empty((0,), dtype=torch.float32, device=device),
            "page_log_m": torch.empty((0,), dtype=torch.float32, device=device),
            "page_k_min": torch.empty((0, dh), dtype=torch.float32, device=device),
            "page_k_max": torch.empty((0, dh), dtype=torch.float32, device=device),
            "page_docs": torch.empty((0,), dtype=torch.int32, device=device),
            "page_slot_start": torch.empty((0,), dtype=torch.int32, device=device),
            "page_slot_cnt": torch.empty((0,), dtype=torch.int32, device=device),
            "page_head_offs": torch.tensor(p_head_offs, dtype=torch.int32, device=device),
            "page_bh": torch.empty((0,), dtype=torch.int32, device=device),
            "page_size": page_size,
            "page_max_slots": max_slots,
            "adaptive_pages": adaptive,
            "page_hard_open": page_hard_open,
        }
        if has_close_pos:
            res["page_close_pos"] = torch.empty((0,), dtype=torch.int32, device=device)
        return res

    km_list, vm_list, m_list, klo_list, khi_list = [], [], [], [], []
    for st, cnt in zip(p_starts, p_cnts):
        ks = k_f[st:st + cnt]
        vs = v_f[st:st + cnt]
        ms = m_f[st:st + cnt]
        mp = ms.sum()
        inv_mp = 1.0 / mp.clamp_min(1e-12)
        km_list.append((ms.unsqueeze(-1) * ks).sum(dim=0) * inv_mp)
        vm_list.append((ms.unsqueeze(-1) * vs).sum(dim=0) * inv_mp)
        m_list.append(mp)
        klo_list.append(ks.amin(dim=0))
        khi_list.append(ks.amax(dim=0))

    # L1 同构无偏 Merge-STE（零前向扰动，仅非强制且未触顶 page_max_slots 的硬开页边界注梯）
    if adaptive and page_open_prob.requires_grad:
        prob_f = page_open_prob.float()
        any_ste = False
        for p in range(1, P_tot):
            if not p_ste_elig[p]:
                continue
            any_ste = True
            p1, p2 = p - 1, p
            s_st = p_starts[p2]
            m1 = m_list[p1].detach()
            m2 = m_list[p2].detach()
            inv_m12 = 1.0 / (m1 + m2).clamp_min(1e-12)
            dk_dir = (km_list[p1].detach() - km_list[p2].detach()) * inv_m12
            dv_dir = (vm_list[p1].detach() - vm_list[p2].detach()) * inv_m12
            lo1 = klo_list[p1].detach()
            lo2 = klo_list[p2].detach()
            lo12 = torch.minimum(lo1, lo2)
            hi1 = khi_list[p1].detach()
            hi2 = khi_list[p2].detach()
            hi12 = torch.maximum(hi1, hi2)
            delta_p = prob_f[s_st] - prob_f[s_st].detach()
            km_list[p1] = km_list[p1] + delta_p * (m2 * dk_dir)
            km_list[p2] = km_list[p2] - delta_p * (m1 * dk_dir)
            vm_list[p1] = vm_list[p1] + delta_p * (m2 * dv_dir)
            vm_list[p2] = vm_list[p2] - delta_p * (m1 * dv_dir)
            klo_list[p1] = klo_list[p1] + delta_p * (lo1 - lo12)
            klo_list[p2] = klo_list[p2] + delta_p * (lo2 - lo12)
            khi_list[p1] = khi_list[p1] + delta_p * (hi1 - hi12)
            khi_list[p2] = khi_list[p2] + delta_p * (hi2 - hi12)
        if not any_ste:
            km_list[0] = km_list[0] + 0.0 * prob_f.sum()

    page_m = torch.stack(m_list, dim=0)
    res = {
        "page_k_mean": torch.stack(km_list, dim=0),
        "page_v_mean": torch.stack(vm_list, dim=0),
        "page_m": page_m,
        "page_log_m": torch.log(page_m.clamp_min(1e-12)),
        "page_k_min": torch.stack(klo_list, dim=0),
        "page_k_max": torch.stack(khi_list, dim=0),
        "page_docs": torch.tensor(p_docs, dtype=torch.int32, device=device),
        "page_slot_start": torch.tensor(p_starts, dtype=torch.int32, device=device),
        "page_slot_cnt": torch.tensor(p_cnts, dtype=torch.int32, device=device),
        "page_head_offs": torch.tensor(p_head_offs, dtype=torch.int32, device=device),
        "page_bh": torch.tensor(p_bhs, dtype=torch.int32, device=device),
        "page_size": page_size,
        "page_max_slots": max_slots,
        "adaptive_pages": adaptive,
        "page_hard_open": page_hard_open,
    }
    if has_close_pos:
        res["page_close_pos"] = torch.tensor(p_close, dtype=torch.int32, device=device)
    return res


class _L2PackPagesV4NVRTC(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        slot_k: torch.Tensor,
        slot_v: torch.Tensor,
        slot_m: torch.Tensor,
        slot_docs: torch.Tensor,
        head_offs: torch.Tensor,
        slot_ends: torch.Tensor | None,
        page_open_prob: torch.Tensor | None,
        page_forced_open: torch.Tensor | None,
        page_rand_open: torch.Tensor | None,
        page_size: int,
        page_max_slots: int,
    ):
        device = slot_k.device
        S_tot = int(slot_k.shape[0])
        dh = int(slot_k.shape[-1])
        BH = int(head_offs.numel()) - 1
        adaptive = 1 if (page_open_prob is not None) else 0
        max_slots = int(page_max_slots) if adaptive else int(page_size)

        sk_f = slot_k if (slot_k.dtype == torch.float32 and slot_k.is_contiguous()) else slot_k.float().contiguous()
        sv_f = slot_v if (slot_v.dtype == torch.float32 and slot_v.is_contiguous()) else slot_v.float().contiguous()
        sm_f = slot_m if (slot_m.dtype == torch.float32 and slot_m.is_contiguous()) else slot_m.float().contiguous()
        sd_i = slot_docs if (slot_docs.dtype == torch.int32 and slot_docs.is_contiguous()) else slot_docs.to(dtype=torch.int32).contiguous()
        ho_i = head_offs if (head_offs.dtype == torch.int32 and head_offs.is_contiguous()) else head_offs.to(dtype=torch.int32).contiguous()

        has_slot_ends = 1 if (slot_ends is not None) else 0
        if has_slot_ends:
            se_i = slot_ends if (slot_ends.dtype == torch.int32 and slot_ends.is_contiguous()) else slot_ends.to(dtype=torch.int32).contiguous()
            se_ptr = int(se_i.data_ptr())
        else:
            se_i = torch.empty(0, dtype=torch.int32, device=device)
            se_ptr = 0

        if adaptive:
            prob_f = page_open_prob if (page_open_prob.dtype == torch.float32 and page_open_prob.is_contiguous()) else page_open_prob.float().contiguous()
            prob_ptr = int(prob_f.data_ptr())
            prob_dt = page_open_prob.dtype
            has_forced = 1 if (page_forced_open is not None) else 0
            if has_forced:
                fo_u8 = (
                    page_forced_open
                    if (page_forced_open.dtype in (torch.bool, torch.uint8) and page_forced_open.is_contiguous())
                    else page_forced_open.to(dtype=torch.uint8).contiguous()
                )
                fo_ptr = int(fo_u8.data_ptr())
            else:
                fo_u8 = torch.empty(0, dtype=torch.uint8, device=device)
                fo_ptr = 0
            has_rand = 1 if (page_rand_open is not None) else 0
            if has_rand:
                ro_u8 = (
                    page_rand_open
                    if (page_rand_open.dtype in (torch.bool, torch.uint8) and page_rand_open.is_contiguous())
                    else page_rand_open.to(dtype=torch.uint8).contiguous()
                )
                ro_ptr = int(ro_u8.data_ptr())
            else:
                ro_u8 = torch.empty(0, dtype=torch.uint8, device=device)
                ro_ptr = 0
        else:
            prob_f = torch.empty(0, dtype=torch.float32, device=device)
            prob_ptr = 0
            prob_dt = torch.float32
            has_forced = 0
            fo_u8 = torch.empty(0, dtype=torch.uint8, device=device)
            fo_ptr = 0
            has_rand = 0
            ro_u8 = torch.empty(0, dtype=torch.uint8, device=device)
            ro_ptr = 0

        maj, min_ = _device_cap(device)
        kern = _get_l2_kernels(dh, maj, min_, top_k=4)
        funcs = kern["funcs"]
        stream_ptr = int(torch.cuda.current_stream(device).cuda_stream)
        sc = _get_scratch()
        u64, i32, pa = sc.u64, sc.i32, sc.ptrs_arr

        if BH <= 0:
            P_tot = 0
            page_head_offs = torch.zeros((1,), dtype=torch.int32, device=device)
        else:
            page_counts = torch.empty((BH,), dtype=torch.int32, device=device)
            u64[0].value = sd_i.data_ptr()
            u64[1].value = ho_i.data_ptr()
            u64[2].value = prob_ptr
            u64[3].value = fo_ptr
            u64[4].value = ro_ptr
            u64[5].value = page_counts.data_ptr()
            i32[0].value = BH
            i32[1].value = max_slots
            i32[2].value = adaptive
            i32[3].value = has_forced
            i32[4].value = has_rand
            for idx in range(6):
                pa[idx] = sc.u64_addr[idx]
            for j in range(5):
                pa[6 + j] = sc.i32_addr[j]
            _launch_raw(funcs["l2_plan_pages_kernel"], (BH + 127) // 128, 1, 1, 128, 1, 1, stream_ptr, pa)

            page_head_offs = torch.empty((BH + 1,), dtype=torch.int32, device=device)
            page_head_offs[0] = 0
            torch.cumsum(page_counts, dim=0, dtype=torch.int32, out=page_head_offs[1:])
            P_tot = int(page_head_offs[-1].item())

        page_k_mean = torch.empty((P_tot, dh), dtype=torch.float32, device=device)
        page_v_mean = torch.empty((P_tot, dh), dtype=torch.float32, device=device)
        page_m = torch.empty((P_tot,), dtype=torch.float32, device=device)
        page_log_m = torch.empty((P_tot,), dtype=torch.float32, device=device)
        page_k_min = torch.empty((P_tot, dh), dtype=torch.float32, device=device)
        page_k_max = torch.empty((P_tot, dh), dtype=torch.float32, device=device)
        page_docs = torch.empty((P_tot,), dtype=torch.int32, device=device)
        page_slot_start = torch.empty((P_tot,), dtype=torch.int32, device=device)
        page_slot_cnt = torch.empty((P_tot,), dtype=torch.int32, device=device)
        page_bh = torch.empty((P_tot,), dtype=torch.int32, device=device)
        page_close_pos = torch.empty((P_tot if has_slot_ends else 0,), dtype=torch.int32, device=device)
        page_hard_open = torch.zeros((S_tot,), dtype=torch.bool, device=device)
        page_ste_eligible = torch.empty((P_tot if adaptive else 0,), dtype=torch.uint8, device=device)

        if P_tot > 0:
            u64[0].value = sd_i.data_ptr()
            u64[1].value = se_ptr
            u64[2].value = ho_i.data_ptr()
            u64[3].value = page_head_offs.data_ptr()
            u64[4].value = prob_ptr
            u64[5].value = fo_ptr
            u64[6].value = ro_ptr
            u64[7].value = page_slot_start.data_ptr()
            u64[8].value = page_slot_cnt.data_ptr()
            u64[9].value = page_docs.data_ptr()
            u64[10].value = page_bh.data_ptr()
            u64[11].value = int(page_close_pos.data_ptr()) if has_slot_ends else 0
            u64[12].value = page_hard_open.data_ptr()
            u64[13].value = int(page_ste_eligible.data_ptr()) if adaptive else 0
            i32[0].value = BH
            i32[1].value = max_slots
            i32[2].value = adaptive
            i32[3].value = has_slot_ends
            i32[4].value = has_forced
            i32[5].value = has_rand
            for idx in range(14):
                pa[idx] = sc.u64_addr[idx]
            for j in range(6):
                pa[14 + j] = sc.i32_addr[j]
            _launch_raw(funcs["l2_fill_page_meta_kernel"], (BH + 127) // 128, 1, 1, 128, 1, 1, stream_ptr, pa)

            u64[0].value = sk_f.data_ptr()
            u64[1].value = sv_f.data_ptr()
            u64[2].value = sm_f.data_ptr()
            u64[3].value = page_slot_start.data_ptr()
            u64[4].value = page_slot_cnt.data_ptr()
            u64[5].value = page_k_mean.data_ptr()
            u64[6].value = page_v_mean.data_ptr()
            u64[7].value = page_m.data_ptr()
            u64[8].value = page_log_m.data_ptr()
            u64[9].value = page_k_min.data_ptr()
            u64[10].value = page_k_max.data_ptr()
            i32[0].value = P_tot
            for idx in range(11):
                pa[idx] = sc.u64_addr[idx]
            pa[11] = sc.i32_addr[0]
            _launch_raw(funcs["l2_pack_reduce_kernel"], P_tot, 1, 1, dh, 1, 1, stream_ptr, pa)

        ctx.mark_non_differentiable(
            page_docs, page_slot_start, page_slot_cnt, page_head_offs, page_bh,
            page_close_pos, page_hard_open,
        )
        ctx.save_for_backward(
            sk_f, sv_f, sm_f, page_k_mean, page_v_mean, page_m, page_k_min, page_k_max,
            page_slot_start, page_slot_cnt, page_ste_eligible,
        )
        ctx.meta = (P_tot, S_tot, dh, adaptive, slot_k.dtype, slot_v.dtype, slot_m.dtype, prob_dt)
        return (
            page_k_mean, page_v_mean, page_m, page_log_m, page_k_min, page_k_max,
            page_docs, page_slot_start, page_slot_cnt, page_head_offs, page_bh,
            page_close_pos, page_hard_open,
        )

    @staticmethod
    def backward(ctx, d_pk, d_pv, d_pm, d_plogm, d_pkmin, d_pkmax, *_rest):
        (
            sk_f, sv_f, sm_f, pkm, pvm, pm, pkmin, pkmax,
            pst, pcnt, ste_elig,
        ) = ctx.saved_tensors
        P_tot, S_tot, dh, adaptive, dt_k, dt_v, dt_m, prob_dt = ctx.meta
        device = sk_f.device

        need_slot_grad = bool(ctx.needs_input_grad[0] or ctx.needs_input_grad[1] or ctx.needs_input_grad[2])
        need_prob_grad = bool(adaptive and ctx.needs_input_grad[6])

        d_sk = torch.zeros_like(sk_f) if need_slot_grad else None
        d_sv = torch.zeros_like(sv_f) if need_slot_grad else None
        d_sm = torch.zeros_like(sm_f) if need_slot_grad else None
        d_prob = torch.zeros((S_tot,), dtype=torch.float32, device=device) if need_prob_grad else None

        has_dk = 1 if (d_pk is not None) else 0
        has_dv = 1 if (d_pv is not None) else 0
        has_dm = 1 if (d_pm is not None) else 0
        has_dlogm = 1 if (d_plogm is not None) else 0
        has_dkmin = 1 if (d_pkmin is not None) else 0
        has_dkmax = 1 if (d_pkmax is not None) else 0
        any_grad = bool(has_dk or has_dv or has_dm or has_dlogm or has_dkmin or has_dkmax)

        if P_tot > 0 and any_grad and (need_slot_grad or need_prob_grad):
            dk_f = d_pk.float().contiguous() if has_dk else torch.empty(0, dtype=torch.float32, device=device)
            dv_f = d_pv.float().contiguous() if has_dv else torch.empty(0, dtype=torch.float32, device=device)
            dm_f = d_pm.float().contiguous() if has_dm else torch.empty(0, dtype=torch.float32, device=device)
            dlogm_f = d_plogm.float().contiguous() if has_dlogm else torch.empty(0, dtype=torch.float32, device=device)
            dkmin_f = d_pkmin.float().contiguous() if has_dkmin else torch.empty(0, dtype=torch.float32, device=device)
            dkmax_f = d_pkmax.float().contiguous() if has_dkmax else torch.empty(0, dtype=torch.float32, device=device)

            maj, min_ = _device_cap(device)
            kern = _get_l2_kernels(dh, maj, min_, top_k=4)
            funcs = kern["funcs"]
            stream_ptr = int(torch.cuda.current_stream(device).cuda_stream)
            sc = _get_scratch()
            u64, i32, pa = sc.u64, sc.i32, sc.ptrs_arr

            if need_slot_grad:
                u64[0].value = sk_f.data_ptr()
                u64[1].value = sv_f.data_ptr()
                u64[2].value = sm_f.data_ptr()
                u64[3].value = pkm.data_ptr()
                u64[4].value = pvm.data_ptr()
                u64[5].value = pm.data_ptr()
                u64[6].value = pkmin.data_ptr()
                u64[7].value = pkmax.data_ptr()
                u64[8].value = pst.data_ptr()
                u64[9].value = pcnt.data_ptr()
                u64[10].value = int(dk_f.data_ptr()) if has_dk else 0
                u64[11].value = int(dv_f.data_ptr()) if has_dv else 0
                u64[12].value = int(dm_f.data_ptr()) if has_dm else 0
                u64[13].value = int(dlogm_f.data_ptr()) if has_dlogm else 0
                u64[14].value = int(dkmin_f.data_ptr()) if has_dkmin else 0
                u64[15].value = int(dkmax_f.data_ptr()) if has_dkmax else 0
                u64[16].value = d_sk.data_ptr()
                u64[17].value = d_sv.data_ptr()
                u64[18].value = d_sm.data_ptr()
                i32[0].value = P_tot
                i32[1].value = has_dk
                i32[2].value = has_dv
                i32[3].value = has_dm
                i32[4].value = has_dlogm
                i32[5].value = has_dkmin
                i32[6].value = has_dkmax
                for idx in range(19):
                    pa[idx] = sc.u64_addr[idx]
                for j in range(7):
                    pa[19 + j] = sc.i32_addr[j]
                _launch_raw(funcs["l2_pack_bwd_kernel"], P_tot, 1, 1, dh, 1, 1, stream_ptr, pa)

            if need_prob_grad and P_tot > 1 and (has_dk or has_dv or has_dkmin or has_dkmax):
                u64[0].value = pkm.data_ptr()
                u64[1].value = pvm.data_ptr()
                u64[2].value = pm.data_ptr()
                u64[3].value = pkmin.data_ptr()
                u64[4].value = pkmax.data_ptr()
                u64[5].value = pst.data_ptr()
                u64[6].value = ste_elig.data_ptr()
                u64[7].value = int(dk_f.data_ptr()) if has_dk else 0
                u64[8].value = int(dv_f.data_ptr()) if has_dv else 0
                u64[9].value = int(dkmin_f.data_ptr()) if has_dkmin else 0
                u64[10].value = int(dkmax_f.data_ptr()) if has_dkmax else 0
                u64[11].value = d_prob.data_ptr()
                i32[0].value = P_tot
                i32[1].value = has_dk
                i32[2].value = has_dv
                i32[3].value = has_dkmin
                i32[4].value = has_dkmax
                for idx in range(12):
                    pa[idx] = sc.u64_addr[idx]
                for j in range(5):
                    pa[12 + j] = sc.i32_addr[j]
                _launch_raw(funcs["l2_pack_bwd_ste_kernel"], P_tot, 1, 1, dh, 1, 1, stream_ptr, pa)

        return (
            (d_sk if dt_k == torch.float32 else d_sk.to(dtype=dt_k)) if (ctx.needs_input_grad[0] and d_sk is not None) else None,
            (d_sv if dt_v == torch.float32 else d_sv.to(dtype=dt_v)) if (ctx.needs_input_grad[1] and d_sv is not None) else None,
            (d_sm if dt_m == torch.float32 else d_sm.to(dtype=dt_m)) if (ctx.needs_input_grad[2] and d_sm is not None) else None,
            None,
            None,
            None,
            (d_prob if prob_dt == torch.float32 else d_prob.to(dtype=prob_dt)) if (need_prob_grad and d_prob is not None) else None,
            None,
            None,
            None,
            None,
        )


def l2_pack_pages_v4(
    slot_k: torch.Tensor,
    slot_v: torch.Tensor,
    slot_m: torch.Tensor,
    slot_docs: torch.Tensor,
    head_offs: torch.Tensor,
    page_size: int = 16,
    *,
    slot_ends: torch.Tensor | None = None,
    page_open_prob: torch.Tensor | None = None,
    page_forced_open: torch.Tensor | None = None,
    page_rand_open: torch.Tensor | None = None,
    page_max_slots: int = 64,
) -> dict[str, Any]:
    """L2 章页打包统一入口（支持固定 page_size 与方案 A 自适应 PageGate + page_close_pos + 无偏 Merge-STE，自动回退 eager）。"""
    page_size = int(page_size)
    page_max_slots = int(page_max_slots)
    if page_size < 1:
        raise ValueError(f"page_size 必须 >= 1，得到 {page_size}")
    if page_max_slots < 1:
        raise ValueError(f"page_max_slots 必须 >= 1，得到 {page_max_slots}")
    S_tot = int(slot_k.shape[0])
    dh = int(slot_k.shape[-1])
    adaptive = page_open_prob is not None
    if adaptive and (page_open_prob.ndim != 1 or int(page_open_prob.shape[0]) != S_tot):
        raise ValueError(f"page_open_prob 形状必须为 ({S_tot},)，得到 {tuple(page_open_prob.shape)}")
    if page_forced_open is not None and (page_forced_open.ndim != 1 or int(page_forced_open.shape[0]) != S_tot):
        raise ValueError(f"page_forced_open 形状必须为 ({S_tot},)，得到 {tuple(page_forced_open.shape)}")
    if page_rand_open is not None and (page_rand_open.ndim != 1 or int(page_rand_open.shape[0]) != S_tot):
        raise ValueError(f"page_rand_open 形状必须为 ({S_tot},)，得到 {tuple(page_rand_open.shape)}")

    if slot_k.is_cuda and dh in (64, 128) and slot_mha_v4_available():
        slot_ends_in = slot_ends
        if adaptive and slot_ends_in is None:
            slot_ends_in = torch.arange(S_tot, dtype=torch.int32, device=slot_k.device)
        (
            page_k_mean, page_v_mean, page_m, page_log_m, page_k_min, page_k_max,
            page_docs, page_slot_start, page_slot_cnt, page_head_offs, page_bh,
            page_close_pos, page_hard_open,
        ) = _L2PackPagesV4NVRTC.apply(
            slot_k, slot_v, slot_m, slot_docs, head_offs,
            slot_ends_in, page_open_prob, page_forced_open, page_rand_open,
            page_size, page_max_slots,
        )
        res: dict[str, Any] = {
            "page_k_mean": page_k_mean,
            "page_v_mean": page_v_mean,
            "page_m": page_m,
            "page_log_m": page_log_m,
            "page_k_min": page_k_min,
            "page_k_max": page_k_max,
            "page_docs": page_docs,
            "page_slot_start": page_slot_start,
            "page_slot_cnt": page_slot_cnt,
            "page_head_offs": page_head_offs,
            "page_bh": page_bh,
            "page_size": page_size,
            "page_max_slots": page_max_slots if adaptive else page_size,
            "adaptive_pages": adaptive,
            "page_hard_open": page_hard_open,
        }
        if slot_ends_in is not None:
            res["page_close_pos"] = page_close_pos
        return res
    return l2_pack_pages_v4_eager(
        slot_k, slot_v, slot_m, slot_docs, head_offs,
        page_size=page_size,
        slot_ends=slot_ends,
        page_open_prob=page_open_prob,
        page_forced_open=page_forced_open,
        page_rand_open=page_rand_open,
        page_max_slots=page_max_slots,
    )


def _ensure_l2_page_bh(l2_pages: dict[str, Any]) -> torch.Tensor:
    pbh = l2_pages.get("page_bh")
    if pbh is not None and isinstance(pbh, torch.Tensor):
        return pbh if (pbh.dtype == torch.int32 and pbh.is_contiguous()) else pbh.to(dtype=torch.int32).contiguous()
    pho = l2_pages["page_head_offs"]
    BH = int(pho.numel()) - 1
    P_tot = int(l2_pages["page_m"].shape[0])
    if P_tot == 0:
        return torch.empty((0,), dtype=torch.int32, device=pho.device)
    counts = (pho[1:] - pho[:-1]).to(dtype=torch.int64)
    return torch.repeat_interleave(torch.arange(BH, dtype=torch.int32, device=pho.device), counts).contiguous()


# ---------------------------------------------------------------------------
# Eager Slot Compress (for CPU fallback & full end-to-end L2 eager grad parity)
# ---------------------------------------------------------------------------

def slot_compress_kv_v4_eager(
    k: torch.Tensor,
    v: torch.Tensor,
    u_b: torch.Tensor,
    w_raw: torch.Tensor,
    forced_open: torch.Tensor,
    rand_open: torch.Tensor,
    doc_id: torch.Tensor,
    frame_id: torch.Tensor | None = None,
    *,
    m_max: int = 1_000_000,
    s_cap_ratio: float = 3.0,
) -> dict[str, Any]:
    """纯 PyTorch 可微压槽参考实现（精确对齐 NVRTC 的 s_cap_ratio 溢出并入尾槽与非强开 b=1 有限差分合并 STE）。"""
    B, T, H, dh = k.shape
    device = k.device
    if frame_id is None:
        frame_id = torch.full((B, T), -1, dtype=torch.int32, device=device)
    doc_i = doc_id.to(dtype=torch.int32)
    frm_i = frame_id.to(dtype=torch.int32)
    k_f = k.float()
    v_f = v.float()
    ub_f = u_b.float()
    p_b = torch.sigmoid(ub_f)
    w_sig = torch.sigmoid(w_raw.float())

    fo_cpu = forced_open.detach().cpu().tolist()
    ro_cpu = rand_open.detach().cpu().tolist()
    doc_cpu = doc_i.detach().cpu().tolist()
    frm_cpu = frm_i.detach().cpu().tolist()
    pb_cpu = p_b.detach().cpu().tolist()

    BH = B * H
    S_cap = max(max(1, BH), math.ceil(float(s_cap_ratio) * 0.25 * max(1, B) * max(1, H) * max(1, T)))
    per_bh_cap = max(1, S_cap // max(1, BH))

    # Pass 1: 统计每头闭槽需求、硬开槽率与 Arena 容量上限（严格对齐 slot_count_heads_kernel + slot_plan_arena_kernel）
    raw_n_closed = [0] * BH
    hard_per_head_num = [0] * H
    hard_per_head_den = [0] * H
    total_hard = 0
    total_nonf = 0
    for b in range(B):
        d_row = doc_cpu[b]
        f_row = frm_cpu[b]
        for h in range(H):
            bh = b * H + h
            cur_age = 0
            n_cl = 0
            for t in range(T):
                doc_chg = (t > 0) and (d_row[t] != d_row[t - 1])
                frm_chg = (t > 0) and (f_row[t] != f_row[t - 1])
                age_frc = (t > 0) and (cur_age >= int(m_max))
                eff_f = (t == 0) or doc_chg or frm_chg or age_frc or bool(fo_cpu[b][t][h])
                hard_bit = pb_cpu[b][t][h] >= 0.5
                if not eff_f:
                    total_nonf += 1
                    hard_per_head_den[h] += 1
                    if hard_bit:
                        total_hard += 1
                        hard_per_head_num[h] += 1
                b_orig = eff_f or hard_bit or bool(ro_cpu[b][t][h])
                if t > 0 and b_orig:
                    n_cl += 1
                    cur_age = 1
                else:
                    cur_age += 1
            raw_n_closed[bh] = n_cl

    cap_bh = [min(c, per_bh_cap) for c in raw_n_closed]
    overflow_val = sum(max(0, c - per_bh_cap) for c in raw_n_closed)
    head_offs = [0]
    for c in cap_bh:
        head_offs.append(head_offs[-1] + c)

    # Pass 2: 构建闭槽表与开放尾槽，并记录全部封存边界用于精确注入合并 STE
    K_list: list[torch.Tensor] = []
    V_list: list[torch.Tensor] = []
    M_list: list[torch.Tensor] = []
    st_list: list[int] = []
    ln_list: list[int] = []
    end_list: list[int] = []
    dp_list: list[torch.Tensor] = []
    dc_list: list[int] = []
    fr_list: list[int] = []
    open_tails: list[list[dict[str, Any]]] = []

    for b in range(B):
        d_row = doc_cpu[b]
        f_row = frm_cpu[b]
        for h in range(H):
            bh = b * H + h
            my_cap = cap_bh[bh]
            s_off = head_offs[bh]
            bh_tails: list[dict[str, Any]] = []
            seal_starts: list[tuple[int, bool]] = []

            cur_u = torch.zeros((dh,), dtype=torch.float32, device=device)
            cur_v = torch.zeros((dh,), dtype=torch.float32, device=device)
            cur_m = torch.zeros((), dtype=torch.float32, device=device)
            cur_Q = torch.zeros((), dtype=torch.float32, device=device)
            cur_start = 0
            cur_len = 0
            emitted = 0

            for t in range(T):
                doc_chg = (t > 0) and (d_row[t] != d_row[t - 1])
                frm_chg = (t > 0) and (f_row[t] != f_row[t - 1])
                age_frc = (t > 0) and (cur_len >= int(m_max))
                eff_f = (t == 0) or doc_chg or frm_chg or age_frc or bool(fo_cpu[b][t][h])
                b_orig = eff_f or (pb_cpu[b][t][h] >= 0.5) or bool(ro_cpu[b][t][h])

                if t > 0 and b_orig:
                    if emitted < my_cap:
                        inv_m = 1.0 / cur_m.clamp_min(1e-6)
                        sk = cur_u * inv_m
                        sv = cur_v * inv_m
                        with torch.no_grad():
                            disp = torch.sqrt((cur_Q * inv_m - (sk * sk).sum()).clamp_min(0.0))
                        K_list.append(sk)
                        V_list.append(sv)
                        M_list.append(cur_m)
                        st_list.append(cur_start)
                        ln_list.append(cur_len)
                        end_list.append(t - 1)
                        dp_list.append(disp)
                        dc_list.append(d_row[cur_start])
                        fr_list.append(f_row[cur_start])
                        seal_starts.append((t, eff_f))
                        emitted += 1
                        cur_u = torch.zeros((dh,), dtype=torch.float32, device=device)
                        cur_v = torch.zeros((dh,), dtype=torch.float32, device=device)
                        cur_m = torch.zeros((), dtype=torch.float32, device=device)
                        cur_Q = torch.zeros((), dtype=torch.float32, device=device)
                        cur_start = t
                        cur_len = 0
                    elif doc_chg or frm_chg:
                        cur_u = torch.zeros((dh,), dtype=torch.float32, device=device)
                        cur_v = torch.zeros((dh,), dtype=torch.float32, device=device)
                        cur_m = torch.zeros((), dtype=torch.float32, device=device)
                        cur_Q = torch.zeros((), dtype=torch.float32, device=device)
                        cur_start = t
                        cur_len = 0

                if cur_len == 0:
                    cur_start = t
                weff = w_sig[b, t, h]
                kt = k_f[b, t, h]
                vt = v_f[b, t, h]
                cur_u = cur_u + weff * kt
                cur_v = cur_v + weff * vt
                cur_m = cur_m + weff
                with torch.no_grad():
                    cur_Q = cur_Q + weff.detach() * (kt.detach() * kt.detach()).sum()
                cur_len += 1

                inv_om = 1.0 / cur_m.clamp_min(1e-6)
                ok = cur_u * inv_om
                ov = cur_v * inv_om
                with torch.no_grad():
                    odisp = torch.sqrt((cur_Q * inv_om - (ok * ok).sum()).clamp_min(0.0))
                bh_tails.append({
                    "k": ok, "v": ov, "m": cur_m,
                    "start": cur_start, "len": cur_len, "disp": odisp,
                })

            # Pass 3: 为全部非强开封存边界注入零前向扰动的精确有限差分合并 STE（自动贯通任意下游读者至 u_b.grad）
            s_end = head_offs[bh + 1]
            if u_b.requires_grad and seal_starts:
                for idx_b, (t_star, is_forced) in enumerate(seal_starts):
                    if is_forced:
                        continue
                    s_prev = s_off + idx_b
                    if s_prev >= s_end:
                        continue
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

                    ms = M_list[s_prev].detach()
                    ks = K_list[s_prev].detach()
                    vs = V_list[s_prev].detach()
                    if is_next_closed:
                        mn = M_list[s_next].detach()
                        kn = K_list[s_next].detach()
                        vn = V_list[s_next].detach()
                    else:
                        mn = bh_tails[t_end_next]["m"].detach()
                        kn = bh_tails[t_end_next]["k"].detach()
                        vn = bh_tails[t_end_next]["v"].detach()

                    inv_sum = 1.0 / (ms + mn).clamp_min(1e-12)
                    dk_dir = (ks - kn) * inv_sum
                    dv_dir = (vs - vn) * inv_sum
                    delta_p = p_b[b, t_star, h] - p_b[b, t_star, h].detach()
                    K_list[s_prev] = K_list[s_prev] + delta_p * (mn * dk_dir)
                    V_list[s_prev] = V_list[s_prev] + delta_p * (mn * dv_dir)
                    if is_next_closed:
                        K_list[s_next] = K_list[s_next] - delta_p * (ms * dk_dir)
                        V_list[s_next] = V_list[s_next] - delta_p * (ms * dv_dir)
                    for qq in range(t_star, t_end_next + 1):
                        bh_tails[qq]["k"] = bh_tails[qq]["k"] - delta_p * (ms * dk_dir)
                        bh_tails[qq]["v"] = bh_tails[qq]["v"] - delta_p * (ms * dv_dir)

            open_tails.append(bh_tails)

    n_tot = len(K_list)
    if n_tot > 0:
        K_slot = torch.stack(K_list, dim=0)
        V_slot = torch.stack(V_list, dim=0)
        M_slot = torch.stack(M_list, dim=0)
        log_M_slot = torch.log(M_slot.clamp_min(1e-12))
        slot_starts = torch.tensor(st_list, dtype=torch.int32, device=device)
        slot_lens = torch.tensor(ln_list, dtype=torch.int32, device=device)
        slot_ends = torch.tensor(end_list, dtype=torch.int32, device=device)
        slot_disp = torch.stack(dp_list, dim=0).float()
        slot_docs = torch.tensor(dc_list, dtype=torch.int32, device=device)
        slot_frames = torch.tensor(fr_list, dtype=torch.int32, device=device)
    else:
        K_slot = torch.empty((0, dh), dtype=torch.float32, device=device)
        V_slot = torch.empty((0, dh), dtype=torch.float32, device=device)
        M_slot = torch.empty((0,), dtype=torch.float32, device=device)
        log_M_slot = torch.empty((0,), dtype=torch.float32, device=device)
        slot_starts = torch.empty((0,), dtype=torch.int32, device=device)
        slot_lens = torch.empty((0,), dtype=torch.int32, device=device)
        slot_ends = torch.empty((0,), dtype=torch.int32, device=device)
        slot_disp = torch.empty((0,), dtype=torch.float32, device=device)
        slot_docs = torch.empty((0,), dtype=torch.int32, device=device)
        slot_frames = torch.empty((0,), dtype=torch.int32, device=device)

    hard_rate_layer = torch.tensor(float(total_hard) / max(1.0, float(total_nonf)), dtype=torch.float32, device=device)
    hard_rate_per_head = torch.tensor(
        [float(hard_per_head_num[h]) / max(1.0, float(hard_per_head_den[h])) for h in range(H)],
        dtype=torch.float32, device=device,
    )
    return {
        "_is_eager": True,
        "open_tails_eager": open_tails,
        "k_c": k,
        "v_c": v,
        "doc_i": doc_i,
        "frm_i": frm_i,
        "K_slot": K_slot,
        "V_slot": V_slot,
        "M_slot": M_slot,
        "log_M_slot": log_M_slot,
        "slot_starts": slot_starts,
        "slot_lens": slot_lens,
        "slot_ends": slot_ends,
        "slot_disp": slot_disp,
        "slot_docs": slot_docs,
        "slot_frames": slot_frames,
        "head_offs": torch.tensor(head_offs, dtype=torch.int32, device=device),
        "hard_rate_layer": hard_rate_layer,
        "hard_rate_per_head": hard_rate_per_head,
        "overflow_count": torch.tensor(overflow_val, dtype=torch.int32, device=device),
        "meta": (B, T, H, dh, n_tot, max(1, (T + 63) // 64), _dtype_to_code(k.dtype), k.dtype),
    }


def _reconstruct_open_tail_eager(
    compressed: dict[str, Any],
    b: int,
    h: int,
    bh: int,
    qp: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, int, int, torch.Tensor]:
    """从 eager 或 NVRTC compressed 字典中重建 (b, h, qp) 的精确开放尾槽 (ok, ov, om, o_start, o_len, o_disp)。"""
    if compressed.get("_is_eager", False):
        ot = compressed["open_tails_eager"][bh][qp]
        return ot["k"], ot["v"], ot["m"], int(ot["start"]), int(ot["len"]), ot["disp"]
    b_flags = compressed["b_flags"]
    w_eff = compressed["w_eff_buf"]
    k_c = compressed["k_c"]
    v_c = compressed["v_c"]
    # Find start of open slot containing qp
    st = qp
    while st > 0 and (int(b_flags[bh, st].item()) & 3) == 0:
        st -= 1
    ws = w_eff[bh, st:qp + 1].float()
    ks = k_c[b, st:qp + 1, h, :].float()
    vs = v_c[b, st:qp + 1, h, :].float()
    om = ws.sum()
    inv_om = 1.0 / om.clamp_min(1e-6)
    ok = (ws.unsqueeze(-1) * ks).sum(dim=0) * inv_om
    ov = (ws.unsqueeze(-1) * vs).sum(dim=0) * inv_om
    oQ = (ws * (ks * ks).sum(dim=-1)).sum()
    odisp = torch.sqrt((oQ * inv_om - (ok * ok).sum()).clamp_min(0.0)).detach()
    return ok, ov, om, st, qp - st + 1, odisp


# ---------------------------------------------------------------------------
# L2 Hot Read: Eager + NVRTC
# ---------------------------------------------------------------------------

def l2_hot_read_v4_eager(
    q: torch.Tensor,
    compressed: dict[str, Any],
    l2_pages: dict[str, Any],
    doc_id: torch.Tensor,
    sink_sigma: torch.Tensor,
    ssmax_gamma: torch.Tensor,
    query_indices: torch.Tensor | None = None,
    top_k2: int = 16,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """L2 热路前向参考实现：仅读闭合 L2 粗页 + 未闭合 L2 页的 L1 细槽 + 开放尾槽 + Sink，输出精确归一化熵与 bbox top-K2。"""
    B, T_q, H, dh = q.shape
    T = int(doc_id.shape[1])
    device = q.device
    out_dtype = q.dtype
    top_k2 = int(top_k2)
    page_size = int(l2_pages.get("page_size", 16))

    if B == 0 or T == 0 or T_q == 0 or H == 0:
        return (
            torch.zeros((B, T_q, H, dh), dtype=out_dtype, device=device),
            torch.zeros((B, T_q, H), dtype=torch.float32, device=device),
            torch.full((B, T_q, H, top_k2), -1, dtype=torch.int32, device=device),
        )

    q_f = q.float()
    sink_f = sink_sigma.float()
    gamma_f = ssmax_gamma.float()
    inv_sqrt_d = 1.0 / math.sqrt(float(dh))

    K_slot = compressed["K_slot"].float()
    V_slot = compressed["V_slot"].float()
    M_slot = compressed["M_slot"].float()
    slot_ends_cpu = compressed["slot_ends"].detach().cpu().tolist()

    pk_mean = l2_pages["page_k_mean"].float()
    pv_mean = l2_pages["page_v_mean"].float()
    pm = l2_pages["page_m"].float()
    pk_min = l2_pages["page_k_min"].float()
    pk_max = l2_pages["page_k_max"].float()
    p_docs_cpu = l2_pages["page_docs"].detach().cpu().tolist()
    p_st_cpu = l2_pages["page_slot_start"].detach().cpu().tolist()
    p_cnt_cpu = l2_pages["page_slot_cnt"].detach().cpu().tolist()
    p_offs_cpu = l2_pages["page_head_offs"].detach().cpu().tolist()
    p_close_t = l2_pages.get("page_close_pos")
    p_close_cpu = p_close_t.detach().cpu().tolist() if (p_close_t is not None and isinstance(p_close_t, torch.Tensor)) else None

    doc_cpu = doc_id.detach().cpu().tolist()
    qidx_cpu = query_indices.detach().cpu().tolist() if query_indices is not None else None

    norm_ent = torch.zeros((B, T_q, H), dtype=torch.float32, device=device)
    top_pidx = torch.full((B, T_q, H, top_k2), -1, dtype=torch.int32, device=device)

    out_b = []
    for b in range(B):
        d_row = doc_cpu[b]
        out_q = []
        for iq in range(T_q):
            qp = int(qidx_cpu[b][iq]) if qidx_cpu is not None else iq
            out_h = []
            for h in range(H):
                if qp < 0 or qp >= T:
                    out_h.append(torch.zeros((dh,), dtype=torch.float32, device=device))
                    continue
                bh = b * H + h
                qd = d_row[qp]
                doc_st = qp
                while doc_st > 0 and d_row[doc_st - 1] == qd:
                    doc_st -= 1
                n_vis = max(1, qp - doc_st + 1)
                scale_ss = (1.0 + gamma_f[h] * math.log(float(n_vis))) * inv_sqrt_d
                qv = q_f[b, iq, h]

                logits_list = [sink_f[h].view(1)]
                vals_list = [torch.zeros((1, dh), dtype=torch.float32, device=device)]
                bbox_cands: list[tuple[float, int]] = []

                p0, p1 = int(p_offs_cpu[bh]), int(p_offs_cpu[bh + 1])
                for p in range(p0, p1):
                    if int(p_docs_cpu[p]) != qd:
                        continue
                    pst = int(p_st_cpu[p])
                    pcnt = int(p_cnt_cpu[p])
                    if pcnt <= 0 or int(slot_ends_cpu[pst]) >= qp:
                        continue
                    if p_close_cpu is not None:
                        is_closed_p = int(p_close_cpu[p]) < qp
                    else:
                        last_end = int(slot_ends_cpu[pst + pcnt - 1])
                        is_closed_p = (pcnt == page_size and last_end < qp)
                    if is_closed_p:
                        lgt = scale_ss * torch.dot(qv, pk_mean[p]) + torch.log(pm[p].clamp_min(1e-12))
                        logits_list.append(lgt.view(1))
                        vals_list.append(pv_mean[p].unsqueeze(0))
                        b_sc = float(torch.maximum(qv * pk_min[p], qv * pk_max[p]).sum().detach().item())
                        bbox_cands.append((b_sc, p))
                    else:
                        for i in range(pcnt):
                            s = pst + i
                            if int(slot_ends_cpu[s]) >= qp:
                                break
                            lgt = scale_ss * torch.dot(qv, K_slot[s]) + torch.log(M_slot[s].clamp_min(1e-12))
                            logits_list.append(lgt.view(1))
                            vals_list.append(V_slot[s].unsqueeze(0))

                ok, ov, om, _ost, _olen, _odp = _reconstruct_open_tail_eager(compressed, b, h, bh, qp)
                lgt_o = scale_ss * torch.dot(qv, ok) + torch.log(om.clamp_min(1e-12))
                logits_list.append(lgt_o.view(1))
                vals_list.append(ov.unsqueeze(0))

                all_lgts = torch.cat(logits_list, dim=0)
                all_vals = torch.cat(vals_list, dim=0)
                probs = torch.softmax(all_lgts, dim=0)
                out_h.append(torch.matmul(probs, all_vals))

                with torch.no_grad():
                    n_hot = all_lgts.numel()
                    log_p = torch.log_softmax(all_lgts.detach(), dim=0)
                    H_raw = -(probs.detach() * log_p).sum()
                    H_norm = (H_raw / math.log(float(max(2, n_hot)))).clamp(0.0, 1.0)
                    norm_ent[b, iq, h] = H_norm

                bbox_cands.sort(key=lambda x: (-x[0], x[1]))
                for r in range(min(top_k2, len(bbox_cands))):
                    top_pidx[b, iq, h, r] = bbox_cands[r][1]
            out_q.append(torch.stack(out_h, dim=0))
        out_b.append(torch.stack(out_q, dim=0))

    return torch.stack(out_b, dim=0).to(dtype=out_dtype), norm_ent.detach(), top_pidx


class _L2HotReadV4NVRTC(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        q: torch.Tensor,
        open_tok: torch.Tensor,
        sink_sigma: torch.Tensor,
        ssmax_gamma: torch.Tensor,
        k_c: torch.Tensor,
        v_c: torch.Tensor,
        doc_i: torch.Tensor,
        query_indices: torch.Tensor | None,
        bh_flags: torch.Tensor,
        K_slot: torch.Tensor,
        V_slot: torch.Tensor,
        M_slot: torch.Tensor,
        log_M_slot: torch.Tensor,
        slot_ends: torch.Tensor,
        Tail_ckpt: torch.Tensor,
        b_flags: torch.Tensor,
        w_eff_buf: torch.Tensor,
        page_k_mean: torch.Tensor,
        page_v_mean: torch.Tensor,
        page_m: torch.Tensor,
        page_log_m: torch.Tensor,
        page_k_min: torch.Tensor,
        page_k_max: torch.Tensor,
        page_docs: torch.Tensor,
        page_slot_start: torch.Tensor,
        page_slot_cnt: torch.Tensor,
        page_head_offs: torch.Tensor,
        page_bh: torch.Tensor,
        page_close_pos: torch.Tensor | None,
        meta: tuple[Any, ...],
        page_size: int,
        top_k2: int,
        bwd_accum: dict[str, Any],
    ):
        B, T, H, dh, S_cap, n_ckpt, dtype_code, io_dtype = meta
        T_q = int(q.shape[1])
        device = q.device
        BH = B * H
        P_tot = int(page_m.shape[0])

        q_c = q if (q.dtype == io_dtype and q.is_contiguous()) else q.to(dtype=io_dtype).contiguous()
        ss_f = sink_sigma if (sink_sigma.dtype == torch.float32 and sink_sigma.is_contiguous()) else sink_sigma.to(dtype=torch.float32).contiguous()
        sg_f = ssmax_gamma if (ssmax_gamma.dtype == torch.float32 and ssmax_gamma.is_contiguous()) else ssmax_gamma.to(dtype=torch.float32).contiguous()

        has_qidx = 1 if query_indices is not None else 0
        if has_qidx:
            qidx_i = query_indices if (query_indices.dtype == torch.int32 and query_indices.is_contiguous()) else query_indices.to(dtype=torch.int32).contiguous()
            qidx_ptr = int(qidx_i.data_ptr())
        else:
            qidx_i = torch.empty(0, dtype=torch.int32, device=device)
            qidx_ptr = 0

        has_close_pos = 1 if (page_close_pos is not None and P_tot > 0) else 0
        if has_close_pos:
            cpos_i = page_close_pos if (page_close_pos.dtype == torch.int32 and page_close_pos.is_contiguous()) else page_close_pos.to(dtype=torch.int32).contiguous()
            cpos_ptr = int(cpos_i.data_ptr())
        else:
            cpos_i = torch.empty(0, dtype=torch.int32, device=device)
            cpos_ptr = 0

        out = torch.empty((B, T_q, H, dh), dtype=io_dtype, device=device)
        norm_ent = torch.empty((B, T_q, H), dtype=torch.float32, device=device)
        top_pidx = torch.empty((B, T_q, H, top_k2), dtype=torch.int32, device=device)
        lse_out = torch.empty((B, T_q, H), dtype=torch.float32, device=device)
        scale_ss_out = torch.empty((B, T_q, H), dtype=torch.float32, device=device)
        n_vis_out = torch.empty((B, T_q, H), dtype=torch.int32, device=device)

        if B > 0 and T > 0 and T_q > 0 and H > 0:
            maj, min_ = _device_cap(device)
            kern = _get_l2_kernels(dh, maj, min_, top_k=4)
            funcs = kern["funcs"]
            stream_ptr = int(torch.cuda.current_stream(device).cuda_stream)
            sc = _get_scratch()
            u64, i32, pa = sc.u64, sc.i32, sc.ptrs_arr

            n_q_blks = (T_q + 3) // 4
            u64[0].value = q_c.data_ptr()
            u64[1].value = k_c.data_ptr()
            u64[2].value = v_c.data_ptr()
            u64[3].value = qidx_ptr
            u64[4].value = doc_i.data_ptr()
            u64[5].value = ss_f.data_ptr()
            u64[6].value = sg_f.data_ptr()
            u64[7].value = bh_flags.data_ptr()
            u64[8].value = K_slot.data_ptr()
            u64[9].value = V_slot.data_ptr()
            u64[10].value = log_M_slot.data_ptr()
            u64[11].value = slot_ends.data_ptr()
            u64[12].value = Tail_ckpt.data_ptr()
            u64[13].value = b_flags.data_ptr()
            u64[14].value = w_eff_buf.data_ptr()
            u64[15].value = int(page_k_mean.data_ptr()) if P_tot > 0 else 0
            u64[16].value = int(page_v_mean.data_ptr()) if P_tot > 0 else 0
            u64[17].value = int(page_log_m.data_ptr()) if P_tot > 0 else 0
            u64[18].value = int(page_k_min.data_ptr()) if P_tot > 0 else 0
            u64[19].value = int(page_k_max.data_ptr()) if P_tot > 0 else 0
            u64[20].value = int(page_docs.data_ptr()) if P_tot > 0 else 0
            u64[21].value = int(page_slot_start.data_ptr()) if P_tot > 0 else 0
            u64[22].value = int(page_slot_cnt.data_ptr()) if P_tot > 0 else 0
            u64[23].value = page_head_offs.data_ptr()
            u64[24].value = cpos_ptr
            u64[25].value = out.data_ptr()
            u64[26].value = norm_ent.data_ptr()
            u64[27].value = top_pidx.data_ptr()
            u64[28].value = lse_out.data_ptr()
            u64[29].value = scale_ss_out.data_ptr()
            u64[30].value = n_vis_out.data_ptr()
            i32[0].value = B
            i32[1].value = T
            i32[2].value = T_q
            i32[3].value = H
            i32[4].value = n_ckpt
            i32[5].value = page_size
            i32[6].value = top_k2
            i32[7].value = has_qidx
            i32[8].value = dtype_code
            i32[9].value = has_close_pos
            for i in range(31):
                pa[i] = sc.u64_addr[i]
            for j in range(10):
                pa[31 + j] = sc.i32_addr[j]
            _launch_raw(funcs["l2_hot_fwd_kernel"], n_q_blks, BH, 1, 128, 1, 1, stream_ptr, pa)
        else:
            out.zero_()
            norm_ent.zero_()
            top_pidx.fill_(-1)

        ctx.mark_non_differentiable(norm_ent, top_pidx)
        ctx.save_for_backward(
            q_c, k_c, v_c, out, ss_f, doc_i, qidx_i, bh_flags,
            K_slot, V_slot, M_slot, log_M_slot, slot_ends, Tail_ckpt, b_flags, w_eff_buf,
            page_k_mean, page_v_mean, page_m, page_log_m, page_docs, page_slot_start, page_slot_cnt, page_head_offs, page_bh, cpos_i,
            lse_out, scale_ss_out, n_vis_out,
        )
        ctx.bwd_accum = bwd_accum
        ctx.meta = (B, T, T_q, H, dh, S_cap, n_ckpt, P_tot, page_size, has_qidx, has_close_pos, dtype_code, io_dtype, q.dtype, sink_sigma.dtype, ssmax_gamma.dtype)
        return out, norm_ent, top_pidx

    @staticmethod
    def backward(ctx, grad_out, _g_ent, _g_top):
        (
            q_c, k_c, v_c, out, ss_f, doc_i, qidx_i, bh_flags,
            K_slot, V_slot, M_slot, log_M_slot, slot_ends, Tail_ckpt, b_flags, w_eff_buf,
            pkm, pvm, pm, plogm, pdocs, pst, pcnt, phoffs, pbh, cpos_i,
            lse_in, scale_ss_in, n_vis_in,
        ) = ctx.saved_tensors
        B, T, T_q, H, dh, S_cap, n_ckpt, P_tot, page_size, has_qidx, has_close_pos, dtype_code, io_dtype, dt_q, dt_ss, dt_sg = ctx.meta
        device = q_c.device
        need_page_grad = bool(
            ctx.needs_input_grad[17] or ctx.needs_input_grad[18] or ctx.needs_input_grad[19] or ctx.needs_input_grad[20]
        )

        if B == 0 or T == 0 or T_q == 0 or H == 0:
            z_pkm = torch.zeros_like(pkm) if ctx.needs_input_grad[17] else None
            z_pvm = torch.zeros_like(pvm) if ctx.needs_input_grad[18] else None
            z_pm = torch.zeros_like(pm) if ctx.needs_input_grad[19] else None
            z_plogm = torch.zeros_like(plogm) if (not ctx.needs_input_grad[19] and ctx.needs_input_grad[20]) else None
            return (
                torch.zeros((B, T_q, H, dh), dtype=dt_q, device=device) if ctx.needs_input_grad[0] else None,
                torch.zeros((1,), dtype=torch.float32, device=device) if ctx.needs_input_grad[1] else None,
                torch.zeros((H,), dtype=dt_ss, device=device) if ctx.needs_input_grad[2] else None,
                torch.zeros((H,), dtype=dt_sg, device=device) if ctx.needs_input_grad[3] else None,
                *(None,) * 13,
                z_pkm, z_pvm, z_pm, z_plogm,
                *(None,) * 12,
            )

        do_c = (
            torch.zeros((B, T_q, H, dh), dtype=io_dtype, device=device)
            if grad_out is None
            else (grad_out if (grad_out.dtype == io_dtype and grad_out.is_contiguous()) else grad_out.to(dtype=io_dtype).contiguous())
        )
        BH = B * H
        dq_out = torch.empty((B, T_q, H, dh), dtype=io_dtype, device=device)
        D_q_buf = torch.empty((B, T_q, H), dtype=torch.float32, device=device)
        d_sink_out = torch.zeros((H,), dtype=torch.float32, device=device)
        d_gamma_out = torch.zeros((H,), dtype=torch.float32, device=device)
        dK_r = torch.zeros((S_cap, dh), dtype=torch.float32, device=device)
        dV_r = torch.zeros((S_cap, dh), dtype=torch.float32, device=device)
        dM_r = torch.zeros((S_cap,), dtype=torch.float32, device=device)
        d_pkm = torch.zeros((P_tot, dh), dtype=torch.float32, device=device) if need_page_grad else None
        d_pvm = torch.zeros((P_tot, dh), dtype=torch.float32, device=device) if need_page_grad else None
        d_pm = torch.zeros((P_tot,), dtype=torch.float32, device=device) if need_page_grad else None

        direct_store = 1 if (has_qidx == 0 and T_q == T) else 0
        if direct_store:
            G_k_r = torch.empty((BH, T, dh), dtype=torch.float32, device=device)
            G_v_r = torch.empty((BH, T, dh), dtype=torch.float32, device=device)
            G_c_r = torch.empty((BH, T), dtype=torch.float32, device=device)
            inv_om_r = torch.empty((BH, T), dtype=torch.float32, device=device)
        else:
            G_k_r = torch.zeros((BH, T, dh), dtype=torch.float32, device=device)
            G_v_r = torch.zeros((BH, T, dh), dtype=torch.float32, device=device)
            G_c_r = torch.zeros((BH, T), dtype=torch.float32, device=device)
            inv_om_r = torch.zeros((BH, T), dtype=torch.float32, device=device)

        maj, min_ = _device_cap(device)
        kern = _get_l2_kernels(dh, maj, min_, top_k=4)
        funcs = kern["funcs"]
        stream_ptr = int(torch.cuda.current_stream(device).cuda_stream)
        qidx_ptr = int(qidx_i.data_ptr()) if has_qidx else 0
        cpos_ptr = int(cpos_i.data_ptr()) if has_close_pos else 0
        sc = _get_scratch()
        u64, i32, pa = sc.u64, sc.i32, sc.ptrs_arr

        n_q_blks = (T_q + 3) // 4
        u64[0].value = q_c.data_ptr()
        u64[1].value = k_c.data_ptr()
        u64[2].value = v_c.data_ptr()
        u64[3].value = out.data_ptr()
        u64[4].value = do_c.data_ptr()
        u64[5].value = qidx_ptr
        u64[6].value = doc_i.data_ptr()
        u64[7].value = ss_f.data_ptr()
        u64[8].value = lse_in.data_ptr()
        u64[9].value = scale_ss_in.data_ptr()
        u64[10].value = n_vis_in.data_ptr()
        u64[11].value = bh_flags.data_ptr()
        u64[12].value = K_slot.data_ptr()
        u64[13].value = V_slot.data_ptr()
        u64[14].value = log_M_slot.data_ptr()
        u64[15].value = slot_ends.data_ptr()
        u64[16].value = Tail_ckpt.data_ptr()
        u64[17].value = b_flags.data_ptr()
        u64[18].value = w_eff_buf.data_ptr()
        u64[19].value = int(pkm.data_ptr()) if P_tot > 0 else 0
        u64[20].value = int(pvm.data_ptr()) if P_tot > 0 else 0
        u64[21].value = int(plogm.data_ptr()) if P_tot > 0 else 0
        u64[22].value = int(pdocs.data_ptr()) if P_tot > 0 else 0
        u64[23].value = int(pst.data_ptr()) if P_tot > 0 else 0
        u64[24].value = int(pcnt.data_ptr()) if P_tot > 0 else 0
        u64[25].value = phoffs.data_ptr()
        u64[26].value = cpos_ptr
        u64[27].value = dq_out.data_ptr()
        u64[28].value = D_q_buf.data_ptr()
        u64[29].value = d_sink_out.data_ptr()
        u64[30].value = d_gamma_out.data_ptr()
        u64[31].value = G_k_r.data_ptr()
        u64[32].value = G_v_r.data_ptr()
        u64[33].value = G_c_r.data_ptr()
        u64[34].value = inv_om_r.data_ptr()
        i32[0].value = B
        i32[1].value = T
        i32[2].value = T_q
        i32[3].value = H
        i32[4].value = n_ckpt
        i32[5].value = page_size
        i32[6].value = has_qidx
        i32[7].value = dtype_code
        i32[8].value = direct_store
        i32[9].value = has_close_pos
        for i in range(35):
            pa[i] = sc.u64_addr[i]
        for j in range(10):
            pa[35 + j] = sc.i32_addr[j]
        _launch_raw(funcs["l2_hot_bwd_q_kernel"], n_q_blks, BH, 1, 128, 1, 1, stream_ptr, pa)

        if P_tot > 0:
            u64[0].value = q_c.data_ptr()
            u64[1].value = do_c.data_ptr()
            u64[2].value = qidx_ptr
            u64[3].value = doc_i.data_ptr()
            u64[4].value = lse_in.data_ptr()
            u64[5].value = scale_ss_in.data_ptr()
            u64[6].value = D_q_buf.data_ptr()
            u64[7].value = bh_flags.data_ptr()
            u64[8].value = K_slot.data_ptr()
            u64[9].value = V_slot.data_ptr()
            u64[10].value = M_slot.data_ptr()
            u64[11].value = log_M_slot.data_ptr()
            u64[12].value = slot_ends.data_ptr()
            u64[13].value = pkm.data_ptr()
            u64[14].value = pvm.data_ptr()
            u64[15].value = pm.data_ptr()
            u64[16].value = plogm.data_ptr()
            u64[17].value = pdocs.data_ptr()
            u64[18].value = pst.data_ptr()
            u64[19].value = pcnt.data_ptr()
            u64[20].value = pbh.data_ptr()
            u64[21].value = cpos_ptr
            u64[22].value = dK_r.data_ptr()
            u64[23].value = dV_r.data_ptr()
            u64[24].value = dM_r.data_ptr()
            u64[25].value = int(d_pkm.data_ptr()) if need_page_grad else 0
            u64[26].value = int(d_pvm.data_ptr()) if need_page_grad else 0
            u64[27].value = int(d_pm.data_ptr()) if need_page_grad else 0
            i32[0].value = B
            i32[1].value = T
            i32[2].value = T_q
            i32[3].value = H
            i32[4].value = P_tot
            i32[5].value = page_size
            i32[6].value = has_qidx
            i32[7].value = dtype_code
            i32[8].value = has_close_pos
            i32[9].value = 1 if need_page_grad else 0
            for i in range(28):
                pa[i] = sc.u64_addr[i]
            for j in range(10):
                pa[28 + j] = sc.i32_addr[j]
            _launch_raw(funcs["l2_hot_bwd_kv_kernel"], (P_tot + 3) // 4, 1, 1, 128, 1, 1, stream_ptr, pa)

        _accum_slot_bwd(ctx.bwd_accum, dK_r, dV_r, dM_r, G_k_r, G_v_r, G_c_r, inv_om_r, gv_is_bf16=0)
        g_pkm_out = d_pkm if (need_page_grad and ctx.needs_input_grad[17]) else None
        g_pvm_out = d_pvm if (need_page_grad and ctx.needs_input_grad[18]) else None
        g_pm_out = d_pm if (need_page_grad and ctx.needs_input_grad[19]) else None
        g_plogm_out = (d_pm * pm) if (need_page_grad and (not ctx.needs_input_grad[19]) and ctx.needs_input_grad[20]) else None
        return (
            (dq_out if dt_q == io_dtype else dq_out.to(dtype=dt_q)) if ctx.needs_input_grad[0] else None,
            torch.zeros((1,), dtype=torch.float32, device=device) if ctx.needs_input_grad[1] else None,
            (d_sink_out if dt_ss == torch.float32 else d_sink_out.to(dtype=dt_ss)) if ctx.needs_input_grad[2] else None,
            (d_gamma_out if dt_sg == torch.float32 else d_gamma_out.to(dtype=dt_sg)) if ctx.needs_input_grad[3] else None,
            *(None,) * 13,
            g_pkm_out, g_pvm_out, g_pm_out, g_plogm_out,
            *(None,) * 12,
        )


def l2_hot_read_v4(
    q: torch.Tensor,
    compressed: dict[str, Any],
    l2_pages: dict[str, Any],
    doc_id: torch.Tensor,
    sink_sigma: torch.Tensor,
    ssmax_gamma: torch.Tensor,
    query_indices: torch.Tensor | None = None,
    top_k2: int = 16,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """L2 热路读取统一入口（仅读闭合 L2 粗页 + 未闭合 L2 页的 L1 细槽 + 开放尾槽 + Sink）。"""
    B, T_q, H, dh = q.shape
    top_k2 = int(top_k2)
    page_size = int(l2_pages.get("page_size", 16))
    if (
        q.is_cuda
        and (not compressed.get("_is_eager", False))
        and dh in (64, 128)
        and 1 <= top_k2 <= 64
        and q.dtype in (torch.float32, torch.bfloat16, torch.float16)
        and slot_mha_v4_available()
    ):
        pbh = _ensure_l2_page_bh(l2_pages)
        plogm = l2_pages.get("page_log_m")
        if plogm is None:
            plogm = torch.log(l2_pages["page_m"].float().clamp_min(1e-12))
        page_close_pos = l2_pages.get("page_close_pos")
        return _L2HotReadV4NVRTC.apply(
            q,
            compressed["open_tok"],
            sink_sigma,
            ssmax_gamma,
            compressed["k_c"],
            compressed["v_c"],
            compressed["doc_i"],
            query_indices,
            compressed["bh_flags"],
            compressed["K_slot"],
            compressed["V_slot"],
            compressed["M_slot"],
            compressed["log_M_slot"],
            compressed["slot_ends"],
            compressed["Tail_ckpt"],
            compressed["b_flags"],
            compressed["w_eff_buf"],
            l2_pages["page_k_mean"].float().contiguous(),
            l2_pages["page_v_mean"].float().contiguous(),
            l2_pages["page_m"].float().contiguous(),
            plogm.float().contiguous(),
            l2_pages["page_k_min"].float().contiguous(),
            l2_pages["page_k_max"].float().contiguous(),
            l2_pages["page_docs"].to(dtype=torch.int32).contiguous(),
            l2_pages["page_slot_start"].to(dtype=torch.int32).contiguous(),
            l2_pages["page_slot_cnt"].to(dtype=torch.int32).contiguous(),
            l2_pages["page_head_offs"].to(dtype=torch.int32).contiguous(),
            pbh,
            page_close_pos,
            compressed["meta"],
            page_size,
            top_k2,
            compressed["bwd_accum"],
        )
    return l2_hot_read_v4_eager(
        q, compressed, l2_pages, doc_id, sink_sigma, ssmax_gamma,
        query_indices=query_indices, top_k2=top_k2,
    )


# ---------------------------------------------------------------------------
# L2 Two-Hop Expand Attention: Eager + NVRTC
# ---------------------------------------------------------------------------

def l2_twohop_expand_attn_v4_eager(
    q: torch.Tensor,
    compressed: dict[str, Any],
    l2_pages: dict[str, Any],
    top_page_idx: torch.Tensor,
    doc_id: torch.Tensor,
    sink_sigma: torch.Tensor,
    ssmax_gamma: torch.Tensor,
    query_indices: torch.Tensor | None = None,
    expand_beta0: torch.Tensor | None = None,
    expand_beta1: torch.Tensor | None = None,
    top_k: int = 4,
    active_mask: torch.Tensor | None = None,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """L2 单 Softmax 两跳展开精确参考实现（将 top_page_idx 粗页替换为 L1 子槽，零重复计权 + softplus ExpandScore + 可选 active_mask）。"""
    B, T_q, H, dh = q.shape
    T = int(doc_id.shape[1])
    device = q.device
    out_dtype = q.dtype
    top_k = int(top_k)
    page_size = int(l2_pages.get("page_size", 16))
    if active_mask is not None and active_mask.shape != (B, T_q, H):
        raise ValueError(f"active_mask 形状必须为 {(B, T_q, H)}，得到 {tuple(active_mask.shape)}")

    if B == 0 or T == 0 or T_q == 0 or H == 0:
        out_empty = torch.zeros((B, T_q, H, dh), dtype=out_dtype, device=device)
        return out_empty, {
            "slot_starts": compressed["slot_starts"],
            "slot_lens": compressed["slot_lens"],
            "slot_disp": compressed["slot_disp"],
            "slot_head_offs": compressed["head_offs"],
            "top_slot_starts": torch.zeros((B, T_q, H, top_k), dtype=torch.int32, device=device),
            "top_slot_lens": torch.zeros((B, T_q, H, top_k), dtype=torch.int32, device=device),
            "top_slot_alpha": torch.zeros((B, T_q, H, top_k), dtype=torch.float32, device=device),
            "top_slot_disp": torch.zeros((B, T_q, H, top_k), dtype=torch.float32, device=device),
            "hard_rate_layer": compressed["hard_rate_layer"],
            "hard_rate_per_head": compressed["hard_rate_per_head"],
            "overflow_count": compressed["overflow_count"],
        }

    q_f = q.float()
    sink_f = sink_sigma.float()
    gamma_f = ssmax_gamma.float()
    eb0 = expand_beta0.float() if expand_beta0 is not None else torch.ones((H,), dtype=torch.float32, device=device)
    eb1 = expand_beta1.float() if expand_beta1 is not None else torch.ones((H,), dtype=torch.float32, device=device)
    inv_sqrt_d = 1.0 / math.sqrt(float(dh))

    K_slot = compressed["K_slot"].float()
    V_slot = compressed["V_slot"].float()
    M_slot = compressed["M_slot"].float()
    slot_starts_cpu = compressed["slot_starts"].detach().cpu().tolist()
    slot_lens_cpu = compressed["slot_lens"].detach().cpu().tolist()
    slot_ends_cpu = compressed["slot_ends"].detach().cpu().tolist()
    slot_disp_cpu = compressed["slot_disp"].detach().cpu().tolist()

    pk_mean = l2_pages["page_k_mean"].float()
    pv_mean = l2_pages["page_v_mean"].float()
    pm = l2_pages["page_m"].float()
    p_docs_cpu = l2_pages["page_docs"].detach().cpu().tolist()
    p_st_cpu = l2_pages["page_slot_start"].detach().cpu().tolist()
    p_cnt_cpu = l2_pages["page_slot_cnt"].detach().cpu().tolist()
    p_offs_cpu = l2_pages["page_head_offs"].detach().cpu().tolist()
    p_close_t = l2_pages.get("page_close_pos")
    p_close_cpu = p_close_t.detach().cpu().tolist() if (p_close_t is not None and isinstance(p_close_t, torch.Tensor)) else None

    doc_cpu = doc_id.detach().cpu().tolist()
    qidx_cpu = query_indices.detach().cpu().tolist() if query_indices is not None else None
    tpi_cpu = top_page_idx.detach().cpu().tolist()
    amask_cpu = active_mask.to(torch.bool).detach().cpu().tolist() if active_mask is not None else None

    top_starts = torch.zeros((B, T_q, H, top_k), dtype=torch.int32, device=device)
    top_lens = torch.zeros((B, T_q, H, top_k), dtype=torch.int32, device=device)
    top_disp = torch.zeros((B, T_q, H, top_k), dtype=torch.float32, device=device)
    top_alpha_rows_b = []

    out_b = []
    for b in range(B):
        d_row = doc_cpu[b]
        out_q = []
        ta_q = []
        for iq in range(T_q):
            qp = int(qidx_cpu[b][iq]) if qidx_cpu is not None else iq
            out_h = []
            ta_h = []
            for h in range(H):
                if qp < 0 or qp >= T or (amask_cpu is not None and not amask_cpu[b][iq][h]):
                    out_h.append(torch.zeros((dh,), dtype=torch.float32, device=device))
                    ta_h.append(torch.zeros((top_k,), dtype=torch.float32, device=device))
                    continue
                bh = b * H + h
                qd = d_row[qp]
                doc_st = qp
                while doc_st > 0 and d_row[doc_st - 1] == qd:
                    doc_st -= 1
                n_vis = max(1, qp - doc_st + 1)
                scale_ss = (1.0 + gamma_f[h] * math.log(float(n_vis))) * inv_sqrt_d
                qv = q_f[b, iq, h]

                sel_set = {int(x) for x in tpi_cpu[b][iq][h] if int(x) >= 0}

                logits_list = [sink_f[h].view(1)]
                vals_list = [torch.zeros((1, dh), dtype=torch.float32, device=device)]
                # Record eligible L1 items (entry_idx, start, len, disp)
                l1_meta: list[tuple[int, int, int, float]] = []

                p0, p1 = int(p_offs_cpu[bh]), int(p_offs_cpu[bh + 1])
                for p in range(p0, p1):
                    if int(p_docs_cpu[p]) != qd:
                        continue
                    pst = int(p_st_cpu[p])
                    pcnt = int(p_cnt_cpu[p])
                    if pcnt <= 0 or int(slot_ends_cpu[pst]) >= qp:
                        continue
                    if p_close_cpu is not None:
                        is_closed_p = int(p_close_cpu[p]) < qp
                    else:
                        last_end = int(slot_ends_cpu[pst + pcnt - 1])
                        is_closed_p = (pcnt == page_size and last_end < qp)
                    if is_closed_p and (p not in sel_set):
                        lgt = scale_ss * torch.dot(qv, pk_mean[p]) + torch.log(pm[p].clamp_min(1e-12))
                        logits_list.append(lgt.view(1))
                        vals_list.append(pv_mean[p].unsqueeze(0))
                    else:
                        for i in range(pcnt):
                            s = pst + i
                            if (not is_closed_p) and int(slot_ends_cpu[s]) >= qp:
                                break
                            eidx = len(logits_list)
                            lgt = scale_ss * torch.dot(qv, K_slot[s]) + torch.log(M_slot[s].clamp_min(1e-12))
                            logits_list.append(lgt.view(1))
                            vals_list.append(V_slot[s].unsqueeze(0))
                            if int(slot_lens_cpu[s]) >= 2:
                                l1_meta.append((eidx, int(slot_starts_cpu[s]), int(slot_lens_cpu[s]), float(slot_disp_cpu[s])))

                ok, ov, om, ost, olen, odp = _reconstruct_open_tail_eager(compressed, b, h, bh, qp)
                eidx_o = len(logits_list)
                lgt_o = scale_ss * torch.dot(qv, ok) + torch.log(om.clamp_min(1e-12))
                logits_list.append(lgt_o.view(1))
                vals_list.append(ov.unsqueeze(0))
                if olen >= 2:
                    l1_meta.append((eidx_o, int(ost), int(olen), float(odp.item())))

                all_lgts = torch.cat(logits_list, dim=0)
                all_vals = torch.cat(vals_list, dim=0)
                probs = torch.softmax(all_lgts, dim=0)
                out_h.append(torch.matmul(probs, all_vals))

                # Rank eligible L1 slots by alpha * softplus(eb0 + eb1 * disp) / len (exact match to ExpandScore!)
                cands = []
                if l1_meta:
                    dp_t = torch.tensor([x[3] for x in l1_meta], dtype=torch.float32, device=device)
                    mult_t = torch.nn.functional.softplus(eb0[h].detach() + eb1[h].detach() * dp_t).cpu().tolist()
                    for (eidx, st_v, ln_v, dp_v), mv in zip(l1_meta, mult_t):
                        sc = float(probs[eidx].detach().item()) * float(mv) / float(max(1, ln_v))
                        cands.append((sc, st_v, ln_v, dp_v, eidx))
                cands.sort(key=lambda x: (-x[0], x[1]))
                ta_slots = []
                for r in range(top_k):
                    if r < len(cands):
                        _sc, st_v, ln_v, dp_v, eidx = cands[r]
                        top_starts[b, iq, h, r] = st_v
                        top_lens[b, iq, h, r] = ln_v
                        top_disp[b, iq, h, r] = dp_v
                        ta_slots.append(probs[eidx])
                    else:
                        ta_slots.append(torch.zeros((), dtype=torch.float32, device=device))
                ta_h.append(torch.stack(ta_slots, dim=0))
            out_q.append(torch.stack(out_h, dim=0))
            ta_q.append(torch.stack(ta_h, dim=0))
        out_b.append(torch.stack(out_q, dim=0))
        top_alpha_rows_b.append(torch.stack(ta_q, dim=0))

    out_f = torch.stack(out_b, dim=0).to(dtype=out_dtype)
    top_alpha = torch.stack(top_alpha_rows_b, dim=0)
    aux = {
        "slot_starts": compressed["slot_starts"],
        "slot_lens": compressed["slot_lens"],
        "slot_disp": compressed["slot_disp"],
        "slot_head_offs": compressed["head_offs"],
        "top_slot_starts": top_starts,
        "top_slot_lens": top_lens,
        "top_slot_alpha": top_alpha,
        "top_slot_disp": top_disp,
        "hard_rate_layer": compressed["hard_rate_layer"],
        "hard_rate_per_head": compressed["hard_rate_per_head"],
        "overflow_count": compressed["overflow_count"],
    }
    return out_f, aux


class _L2TwoHopExpandAttnV4NVRTC(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        q: torch.Tensor,
        open_tok: torch.Tensor,
        sink_sigma: torch.Tensor,
        ssmax_gamma: torch.Tensor,
        k_c: torch.Tensor,
        v_c: torch.Tensor,
        doc_i: torch.Tensor,
        top_page_idx: torch.Tensor,
        query_indices: torch.Tensor | None,
        expand_beta0: torch.Tensor | None,
        expand_beta1: torch.Tensor | None,
        bh_flags: torch.Tensor,
        K_slot: torch.Tensor,
        V_slot: torch.Tensor,
        M_slot: torch.Tensor,
        log_M_slot: torch.Tensor,
        slot_starts: torch.Tensor,
        slot_lens: torch.Tensor,
        slot_ends: torch.Tensor,
        slot_disp: torch.Tensor,
        Tail_ckpt: torch.Tensor,
        b_flags: torch.Tensor,
        w_eff_buf: torch.Tensor,
        page_k_mean: torch.Tensor,
        page_v_mean: torch.Tensor,
        page_m: torch.Tensor,
        page_log_m: torch.Tensor,
        page_docs: torch.Tensor,
        page_slot_start: torch.Tensor,
        page_slot_cnt: torch.Tensor,
        page_head_offs: torch.Tensor,
        page_bh: torch.Tensor,
        page_close_pos: torch.Tensor | None,
        meta: tuple[Any, ...],
        page_size: int,
        top_k: int,
        bwd_accum: dict[str, Any],
        active_mask: torch.Tensor | None,
    ):
        B, T, H, dh, S_cap, n_ckpt, dtype_code, io_dtype = meta
        T_q = int(q.shape[1])
        device = q.device
        BH = B * H
        P_tot = int(page_m.shape[0])
        top_k2 = int(top_page_idx.shape[-1])

        q_c = q if (q.dtype == io_dtype and q.is_contiguous()) else q.to(dtype=io_dtype).contiguous()
        ss_f = sink_sigma if (sink_sigma.dtype == torch.float32 and sink_sigma.is_contiguous()) else sink_sigma.to(dtype=torch.float32).contiguous()
        sg_f = ssmax_gamma if (ssmax_gamma.dtype == torch.float32 and ssmax_gamma.is_contiguous()) else ssmax_gamma.to(dtype=torch.float32).contiguous()
        tpi_i = top_page_idx if (top_page_idx.dtype == torch.int32 and top_page_idx.is_contiguous()) else top_page_idx.to(dtype=torch.int32).contiguous()

        has_qidx = 1 if query_indices is not None else 0
        if has_qidx:
            qidx_i = query_indices if (query_indices.dtype == torch.int32 and query_indices.is_contiguous()) else query_indices.to(dtype=torch.int32).contiguous()
            qidx_ptr = int(qidx_i.data_ptr())
        else:
            qidx_i = torch.empty(0, dtype=torch.int32, device=device)
            qidx_ptr = 0

        has_eb0 = 1 if expand_beta0 is not None else 0
        eb0_f = expand_beta0.float().contiguous() if has_eb0 else torch.empty(0, dtype=torch.float32, device=device)
        eb0_ptr = int(eb0_f.data_ptr()) if has_eb0 else 0

        has_eb1 = 1 if expand_beta1 is not None else 0
        eb1_f = expand_beta1.float().contiguous() if has_eb1 else torch.empty(0, dtype=torch.float32, device=device)
        eb1_ptr = int(eb1_f.data_ptr()) if has_eb1 else 0

        has_amask = 1 if active_mask is not None else 0
        if has_amask:
            amask_u8 = (
                active_mask
                if (active_mask.dtype in (torch.bool, torch.uint8) and active_mask.is_contiguous())
                else active_mask.to(dtype=torch.uint8).contiguous()
            )
            amask_ptr = int(amask_u8.data_ptr())
        else:
            amask_u8 = torch.empty(0, dtype=torch.uint8, device=device)
            amask_ptr = 0

        has_close_pos = 1 if (page_close_pos is not None and P_tot > 0) else 0
        if has_close_pos:
            cpos_i = page_close_pos if (page_close_pos.dtype == torch.int32 and page_close_pos.is_contiguous()) else page_close_pos.to(dtype=torch.int32).contiguous()
            cpos_ptr = int(cpos_i.data_ptr())
        else:
            cpos_i = torch.empty(0, dtype=torch.int32, device=device)
            cpos_ptr = 0

        out = torch.empty((B, T_q, H, dh), dtype=io_dtype, device=device)
        lse_out = torch.empty((B, T_q, H), dtype=torch.float32, device=device)
        scale_ss_out = torch.empty((B, T_q, H), dtype=torch.float32, device=device)
        n_vis_out = torch.empty((B, T_q, H), dtype=torch.int32, device=device)
        top_st = torch.empty((B, T_q, H, top_k), dtype=torch.int32, device=device)
        top_ln = torch.empty((B, T_q, H, top_k), dtype=torch.int32, device=device)
        top_al = torch.empty((B, T_q, H, top_k), dtype=torch.float32, device=device)
        top_dp = torch.empty((B, T_q, H, top_k), dtype=torch.float32, device=device)

        if B > 0 and T > 0 and T_q > 0 and H > 0:
            maj, min_ = _device_cap(device)
            kern = _get_l2_kernels(dh, maj, min_, top_k=top_k)
            funcs = kern["funcs"]
            stream_ptr = int(torch.cuda.current_stream(device).cuda_stream)
            sc = _get_scratch()
            u64, i32, pa = sc.u64, sc.i32, sc.ptrs_arr

            n_q_blks = (T_q + 3) // 4
            u64[0].value = q_c.data_ptr()
            u64[1].value = k_c.data_ptr()
            u64[2].value = v_c.data_ptr()
            u64[3].value = tpi_i.data_ptr()
            u64[4].value = qidx_ptr
            u64[5].value = doc_i.data_ptr()
            u64[6].value = ss_f.data_ptr()
            u64[7].value = sg_f.data_ptr()
            u64[8].value = eb0_ptr
            u64[9].value = eb1_ptr
            u64[10].value = bh_flags.data_ptr()
            u64[11].value = K_slot.data_ptr()
            u64[12].value = V_slot.data_ptr()
            u64[13].value = log_M_slot.data_ptr()
            u64[14].value = slot_starts.data_ptr()
            u64[15].value = slot_lens.data_ptr()
            u64[16].value = slot_ends.data_ptr()
            u64[17].value = slot_disp.data_ptr()
            u64[18].value = Tail_ckpt.data_ptr()
            u64[19].value = b_flags.data_ptr()
            u64[20].value = w_eff_buf.data_ptr()
            u64[21].value = int(page_k_mean.data_ptr()) if P_tot > 0 else 0
            u64[22].value = int(page_v_mean.data_ptr()) if P_tot > 0 else 0
            u64[23].value = int(page_log_m.data_ptr()) if P_tot > 0 else 0
            u64[24].value = int(page_docs.data_ptr()) if P_tot > 0 else 0
            u64[25].value = int(page_slot_start.data_ptr()) if P_tot > 0 else 0
            u64[26].value = int(page_slot_cnt.data_ptr()) if P_tot > 0 else 0
            u64[27].value = page_head_offs.data_ptr()
            u64[28].value = cpos_ptr
            u64[29].value = out.data_ptr()
            u64[30].value = lse_out.data_ptr()
            u64[31].value = scale_ss_out.data_ptr()
            u64[32].value = n_vis_out.data_ptr()
            u64[33].value = top_st.data_ptr()
            u64[34].value = top_ln.data_ptr()
            u64[35].value = top_al.data_ptr()
            u64[36].value = top_dp.data_ptr()
            u64[37].value = amask_ptr
            i32[0].value = B
            i32[1].value = T
            i32[2].value = T_q
            i32[3].value = H
            i32[4].value = n_ckpt
            i32[5].value = page_size
            i32[6].value = top_k2
            i32[7].value = has_qidx
            i32[8].value = has_eb0
            i32[9].value = has_eb1
            i32[10].value = dtype_code
            i32[11].value = has_amask
            i32[12].value = has_close_pos
            for i in range(38):
                pa[i] = sc.u64_addr[i]
            for j in range(13):
                pa[38 + j] = sc.i32_addr[j]
            _launch_raw(funcs["l2_twohop_fwd_kernel"], n_q_blks, BH, 1, 128, 1, 1, stream_ptr, pa)
        else:
            out.zero_()
            top_st.zero_()
            top_ln.zero_()
            top_al.zero_()
            top_dp.zero_()

        ctx.mark_non_differentiable(top_st, top_ln, top_dp)
        ctx.save_for_backward(
            q_c, k_c, v_c, out, ss_f, doc_i, tpi_i, qidx_i, bh_flags,
            K_slot, V_slot, M_slot, log_M_slot, slot_starts, slot_lens, slot_ends,
            Tail_ckpt, b_flags, w_eff_buf,
            page_k_mean, page_v_mean, page_m, page_log_m, page_docs, page_slot_start, page_slot_cnt, page_head_offs, page_bh, cpos_i,
            lse_out, scale_ss_out, n_vis_out, top_st, top_ln, top_al, amask_u8,
        )
        ctx.bwd_accum = bwd_accum
        ctx.meta = (
            B, T, T_q, H, dh, S_cap, n_ckpt, P_tot, page_size, top_k, top_k2,
            has_qidx, has_amask, has_close_pos, dtype_code, io_dtype, q.dtype, sink_sigma.dtype, ssmax_gamma.dtype,
        )
        return out, top_st, top_ln, top_al, top_dp

    @staticmethod
    def backward(ctx, grad_out, _g1, _g2, grad_top_alpha, _g4):
        (
            q_c, k_c, v_c, out, ss_f, doc_i, tpi_i, qidx_i, bh_flags,
            K_slot, V_slot, M_slot, log_M_slot, slot_starts, slot_lens, slot_ends,
            Tail_ckpt, b_flags, w_eff_buf,
            pkm, pvm, pm, plogm, pdocs, pst, pcnt, phoffs, pbh, cpos_i,
            lse_in, scale_ss_in, n_vis_in, top_st, top_ln, top_al, amask_u8,
        ) = ctx.saved_tensors
        (
            B, T, T_q, H, dh, S_cap, n_ckpt, P_tot, page_size, top_k, top_k2,
            has_qidx, has_amask, has_close_pos, dtype_code, io_dtype, dt_q, dt_ss, dt_sg,
        ) = ctx.meta
        device = q_c.device
        need_page_grad = bool(
            ctx.needs_input_grad[23] or ctx.needs_input_grad[24] or ctx.needs_input_grad[25] or ctx.needs_input_grad[26]
        )

        if B == 0 or T == 0 or T_q == 0 or H == 0:
            z_pkm = torch.zeros_like(pkm) if ctx.needs_input_grad[23] else None
            z_pvm = torch.zeros_like(pvm) if ctx.needs_input_grad[24] else None
            z_pm = torch.zeros_like(pm) if ctx.needs_input_grad[25] else None
            z_plogm = torch.zeros_like(plogm) if (not ctx.needs_input_grad[25] and ctx.needs_input_grad[26]) else None
            return (
                torch.zeros((B, T_q, H, dh), dtype=dt_q, device=device) if ctx.needs_input_grad[0] else None,
                torch.zeros((1,), dtype=torch.float32, device=device) if ctx.needs_input_grad[1] else None,
                torch.zeros((H,), dtype=dt_ss, device=device) if ctx.needs_input_grad[2] else None,
                torch.zeros((H,), dtype=dt_sg, device=device) if ctx.needs_input_grad[3] else None,
                *(None,) * 19,
                z_pkm, z_pvm, z_pm, z_plogm,
                *(None,) * 11,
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
        D_q_buf = torch.empty((B, T_q, H), dtype=torch.float32, device=device)
        d_sink_out = torch.zeros((H,), dtype=torch.float32, device=device)
        d_gamma_out = torch.zeros((H,), dtype=torch.float32, device=device)
        dK_r = torch.zeros((S_cap, dh), dtype=torch.float32, device=device)
        dV_r = torch.zeros((S_cap, dh), dtype=torch.float32, device=device)
        dM_r = torch.zeros((S_cap,), dtype=torch.float32, device=device)
        d_pkm = torch.zeros((P_tot, dh), dtype=torch.float32, device=device) if need_page_grad else None
        d_pvm = torch.zeros((P_tot, dh), dtype=torch.float32, device=device) if need_page_grad else None
        d_pm = torch.zeros((P_tot,), dtype=torch.float32, device=device) if need_page_grad else None

        direct_store = 1 if (has_qidx == 0 and T_q == T) else 0
        if direct_store:
            G_k_r = torch.empty((BH, T, dh), dtype=torch.float32, device=device)
            G_v_r = torch.empty((BH, T, dh), dtype=torch.float32, device=device)
            G_c_r = torch.empty((BH, T), dtype=torch.float32, device=device)
            inv_om_r = torch.empty((BH, T), dtype=torch.float32, device=device)
        else:
            G_k_r = torch.zeros((BH, T, dh), dtype=torch.float32, device=device)
            G_v_r = torch.zeros((BH, T, dh), dtype=torch.float32, device=device)
            G_c_r = torch.zeros((BH, T), dtype=torch.float32, device=device)
            inv_om_r = torch.zeros((BH, T), dtype=torch.float32, device=device)

        maj, min_ = _device_cap(device)
        kern = _get_l2_kernels(dh, maj, min_, top_k=top_k)
        funcs = kern["funcs"]
        stream_ptr = int(torch.cuda.current_stream(device).cuda_stream)
        qidx_ptr = int(qidx_i.data_ptr()) if has_qidx else 0
        amask_ptr = int(amask_u8.data_ptr()) if has_amask else 0
        cpos_ptr = int(cpos_i.data_ptr()) if has_close_pos else 0
        sc = _get_scratch()
        u64, i32, pa = sc.u64, sc.i32, sc.ptrs_arr

        n_q_blks = (T_q + 3) // 4
        u64[0].value = q_c.data_ptr()
        u64[1].value = k_c.data_ptr()
        u64[2].value = v_c.data_ptr()
        u64[3].value = out.data_ptr()
        u64[4].value = do_c.data_ptr()
        u64[5].value = tpi_i.data_ptr()
        u64[6].value = qidx_ptr
        u64[7].value = doc_i.data_ptr()
        u64[8].value = ss_f.data_ptr()
        u64[9].value = lse_in.data_ptr()
        u64[10].value = scale_ss_in.data_ptr()
        u64[11].value = n_vis_in.data_ptr()
        u64[12].value = top_st.data_ptr()
        u64[13].value = top_ln.data_ptr()
        u64[14].value = top_al.data_ptr()
        u64[15].value = dtop_ptr
        u64[16].value = bh_flags.data_ptr()
        u64[17].value = K_slot.data_ptr()
        u64[18].value = V_slot.data_ptr()
        u64[19].value = log_M_slot.data_ptr()
        u64[20].value = slot_starts.data_ptr()
        u64[21].value = slot_lens.data_ptr()
        u64[22].value = slot_ends.data_ptr()
        u64[23].value = Tail_ckpt.data_ptr()
        u64[24].value = b_flags.data_ptr()
        u64[25].value = w_eff_buf.data_ptr()
        u64[26].value = int(pkm.data_ptr()) if P_tot > 0 else 0
        u64[27].value = int(pvm.data_ptr()) if P_tot > 0 else 0
        u64[28].value = int(plogm.data_ptr()) if P_tot > 0 else 0
        u64[29].value = int(pdocs.data_ptr()) if P_tot > 0 else 0
        u64[30].value = int(pst.data_ptr()) if P_tot > 0 else 0
        u64[31].value = int(pcnt.data_ptr()) if P_tot > 0 else 0
        u64[32].value = phoffs.data_ptr()
        u64[33].value = cpos_ptr
        u64[34].value = dq_out.data_ptr()
        u64[35].value = D_q_buf.data_ptr()
        u64[36].value = d_sink_out.data_ptr()
        u64[37].value = d_gamma_out.data_ptr()
        u64[38].value = G_k_r.data_ptr()
        u64[39].value = G_v_r.data_ptr()
        u64[40].value = G_c_r.data_ptr()
        u64[41].value = inv_om_r.data_ptr()
        u64[42].value = amask_ptr
        i32[0].value = B
        i32[1].value = T
        i32[2].value = T_q
        i32[3].value = H
        i32[4].value = n_ckpt
        i32[5].value = page_size
        i32[6].value = top_k2
        i32[7].value = has_qidx
        i32[8].value = has_dtop
        i32[9].value = dtype_code
        i32[10].value = direct_store
        i32[11].value = has_amask
        i32[12].value = has_close_pos
        for i in range(43):
            pa[i] = sc.u64_addr[i]
        for j in range(13):
            pa[43 + j] = sc.i32_addr[j]
        _launch_raw(funcs["l2_twohop_bwd_q_kernel"], n_q_blks, BH, 1, 128, 1, 1, stream_ptr, pa)

        if P_tot > 0:
            u64[0].value = q_c.data_ptr()
            u64[1].value = do_c.data_ptr()
            u64[2].value = tpi_i.data_ptr()
            u64[3].value = qidx_ptr
            u64[4].value = doc_i.data_ptr()
            u64[5].value = lse_in.data_ptr()
            u64[6].value = scale_ss_in.data_ptr()
            u64[7].value = D_q_buf.data_ptr()
            u64[8].value = top_st.data_ptr()
            u64[9].value = top_ln.data_ptr()
            u64[10].value = dtop_ptr
            u64[11].value = bh_flags.data_ptr()
            u64[12].value = K_slot.data_ptr()
            u64[13].value = V_slot.data_ptr()
            u64[14].value = M_slot.data_ptr()
            u64[15].value = log_M_slot.data_ptr()
            u64[16].value = slot_starts.data_ptr()
            u64[17].value = slot_lens.data_ptr()
            u64[18].value = slot_ends.data_ptr()
            u64[19].value = pkm.data_ptr()
            u64[20].value = pvm.data_ptr()
            u64[21].value = pm.data_ptr()
            u64[22].value = plogm.data_ptr()
            u64[23].value = pdocs.data_ptr()
            u64[24].value = pst.data_ptr()
            u64[25].value = pcnt.data_ptr()
            u64[26].value = pbh.data_ptr()
            u64[27].value = cpos_ptr
            u64[28].value = dK_r.data_ptr()
            u64[29].value = dV_r.data_ptr()
            u64[30].value = dM_r.data_ptr()
            u64[31].value = int(d_pkm.data_ptr()) if need_page_grad else 0
            u64[32].value = int(d_pvm.data_ptr()) if need_page_grad else 0
            u64[33].value = int(d_pm.data_ptr()) if need_page_grad else 0
            u64[34].value = amask_ptr
            i32[0].value = B
            i32[1].value = T
            i32[2].value = T_q
            i32[3].value = H
            i32[4].value = P_tot
            i32[5].value = page_size
            i32[6].value = top_k2
            i32[7].value = has_qidx
            i32[8].value = has_dtop
            i32[9].value = dtype_code
            i32[10].value = has_amask
            i32[11].value = has_close_pos
            i32[12].value = 1 if need_page_grad else 0
            for i in range(35):
                pa[i] = sc.u64_addr[i]
            for j in range(13):
                pa[35 + j] = sc.i32_addr[j]
            _launch_raw(funcs["l2_twohop_bwd_kv_kernel"], P_tot, 1, 1, 128, 1, 1, stream_ptr, pa)

        _accum_slot_bwd(ctx.bwd_accum, dK_r, dV_r, dM_r, G_k_r, G_v_r, G_c_r, inv_om_r, gv_is_bf16=0)
        g_pkm_out = d_pkm if (need_page_grad and ctx.needs_input_grad[23]) else None
        g_pvm_out = d_pvm if (need_page_grad and ctx.needs_input_grad[24]) else None
        g_pm_out = d_pm if (need_page_grad and ctx.needs_input_grad[25]) else None
        g_plogm_out = (d_pm * pm) if (need_page_grad and (not ctx.needs_input_grad[25]) and ctx.needs_input_grad[26]) else None
        return (
            (dq_out if dt_q == io_dtype else dq_out.to(dtype=dt_q)) if ctx.needs_input_grad[0] else None,
            torch.zeros((1,), dtype=torch.float32, device=device) if ctx.needs_input_grad[1] else None,
            (d_sink_out if dt_ss == torch.float32 else d_sink_out.to(dtype=dt_ss)) if ctx.needs_input_grad[2] else None,
            (d_gamma_out if dt_sg == torch.float32 else d_gamma_out.to(dtype=dt_sg)) if ctx.needs_input_grad[3] else None,
            *(None,) * 19,
            g_pkm_out, g_pvm_out, g_pm_out, g_plogm_out,
            *(None,) * 11,
        )


def l2_twohop_expand_attn_v4(
    q: torch.Tensor,
    compressed: dict[str, Any],
    l2_pages: dict[str, Any],
    top_page_idx: torch.Tensor,
    doc_id: torch.Tensor,
    sink_sigma: torch.Tensor,
    ssmax_gamma: torch.Tensor,
    query_indices: torch.Tensor | None = None,
    expand_beta0: torch.Tensor | None = None,
    expand_beta1: torch.Tensor | None = None,
    top_k: int = 4,
    active_mask: torch.Tensor | None = None,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """L2 单 Softmax 两跳展开读取统一入口（精确替换 top_page_idx 粗页为 L1 子槽，零重复计权 + 可选 active_mask）。"""
    B, T_q, H, dh = q.shape
    top_k = int(top_k)
    page_size = int(l2_pages.get("page_size", 16))
    if active_mask is not None and active_mask.shape != (B, T_q, H):
        raise ValueError(f"active_mask 形状必须为 {(B, T_q, H)}，得到 {tuple(active_mask.shape)}")
    if (
        q.is_cuda
        and (not compressed.get("_is_eager", False))
        and dh in (64, 128)
        and (1 <= top_k <= 8)
        and q.dtype in (torch.float32, torch.bfloat16, torch.float16)
        and slot_mha_v4_available()
    ):
        pbh = _ensure_l2_page_bh(l2_pages)
        plogm = l2_pages.get("page_log_m")
        if plogm is None:
            plogm = torch.log(l2_pages["page_m"].float().clamp_min(1e-12))
        page_close_pos = l2_pages.get("page_close_pos")
        out, t_st, t_ln, t_al, t_dp = _L2TwoHopExpandAttnV4NVRTC.apply(
            q,
            compressed["open_tok"],
            sink_sigma,
            ssmax_gamma,
            compressed["k_c"],
            compressed["v_c"],
            compressed["doc_i"],
            top_page_idx,
            query_indices,
            expand_beta0,
            expand_beta1,
            compressed["bh_flags"],
            compressed["K_slot"],
            compressed["V_slot"],
            compressed["M_slot"],
            compressed["log_M_slot"],
            compressed["slot_starts"],
            compressed["slot_lens"],
            compressed["slot_ends"],
            compressed["slot_disp"],
            compressed["Tail_ckpt"],
            compressed["b_flags"],
            compressed["w_eff_buf"],
            l2_pages["page_k_mean"].float().contiguous(),
            l2_pages["page_v_mean"].float().contiguous(),
            l2_pages["page_m"].float().contiguous(),
            plogm.float().contiguous(),
            l2_pages["page_docs"].to(dtype=torch.int32).contiguous(),
            l2_pages["page_slot_start"].to(dtype=torch.int32).contiguous(),
            l2_pages["page_slot_cnt"].to(dtype=torch.int32).contiguous(),
            l2_pages["page_head_offs"].to(dtype=torch.int32).contiguous(),
            pbh,
            page_close_pos,
            compressed["meta"],
            page_size,
            top_k,
            compressed["bwd_accum"],
            active_mask,
        )
        aux = {
            "slot_starts": compressed["slot_starts"],
            "slot_lens": compressed["slot_lens"],
            "slot_disp": compressed["slot_disp"],
            "slot_head_offs": compressed["head_offs"],
            "top_slot_starts": t_st,
            "top_slot_lens": t_ln,
            "top_slot_alpha": t_al,
            "top_slot_disp": t_dp,
            "hard_rate_layer": compressed["hard_rate_layer"],
            "hard_rate_per_head": compressed["hard_rate_per_head"],
            "overflow_count": compressed["overflow_count"],
        }
        return out, aux

    return l2_twohop_expand_attn_v4_eager(
        q, compressed, l2_pages, top_page_idx, doc_id, sink_sigma, ssmax_gamma,
        query_indices=query_indices, expand_beta0=expand_beta0, expand_beta1=expand_beta1,
        top_k=top_k, active_mask=active_mask,
    )


# ---------------------------------------------------------------------------
# v0.4.0 统一纯因果导出封装（frame_id=None 缺省 -1，m_max=1_000_000，MAX_RAW_CAP=96）
# ---------------------------------------------------------------------------

def slot_mha_v4_available() -> bool:
    """检查当前环境是否支持 Loop-Omni v0.4.0 NVRTC SlotMHA / L2 CUDA 核执行。"""
    return slot_mha_available()


def get_slot_mha_v4_kernel_info(head_dim: int | None = None, arch: Any = None) -> dict[str, Any]:
    """返回 v0.4.0 SlotMHA + RawMQA + L2 NVRTC 内核状态、寄存器占用、SMEM 与零溢出报告。"""
    base = get_slot_mha_kernel_info(head_dim=head_dim, arch=arch)
    if not base.get("available", False):
        return base
    maj, min_ = _parse_arch(arch) if arch is not None else torch.cuda.get_device_capability()
    dims = (64, 128) if head_dim is None else (int(head_dim),)
    max_spill = int(base.get("local_spill_bytes", 0))
    max_regs = int(base.get("max_regs", 0))
    bin_kind = base.get("bin_kind", "cubin")
    l2_kernels: dict[str, dict[str, int]] = {}
    for dh in dims:
        for tk in (4, 8):
            lk = _get_l2_kernels(dh, maj, min_, top_k=tk)
            if lk["bin_kind"] != "cubin":
                bin_kind = lk["bin_kind"]
            for kname, m in lk["meta"].items():
                l2_kernels[f"dh{dh}_k{tk}_{kname}"] = m
                max_spill = max(max_spill, int(m["local_spill_bytes"]))
                max_regs = max(max_regs, int(m["regs"]))
    base["bin_kind"] = bin_kind
    base["local_spill_bytes"] = max_spill
    base["max_regs"] = max_regs
    base["l2_kernels"] = l2_kernels
    return base


def compile_slot_mha_v4_offline(arch: Any = None) -> dict[str, Any]:
    """纯 CPU 离线编译 v0.4.0 全部 SlotMHA / RawMQA / L2 NVRTC 内核。"""
    base = compile_slot_mha_offline(arch=arch)
    maj, min_ = _parse_arch(arch)
    max_spill = int(base.get("local_spill_bytes", 0))
    max_regs = int(base.get("max_regs", 0))
    l2_kernels: dict[str, dict[str, int]] = {}
    for dh in (64, 128):
        for tk in (4, 8):
            raw, kind, _hit, _log = _compile_source_offline(
                _L2_CUDA_SOURCE, maj, min_, [f"-DHEAD_DIM={dh}", f"-DTOP_K={tk}", "--use_fast_math"],
                tag="slot_l2_v4", prefer_cubin=True, use_cache=True,
            )
            elf = _parse_cubin_elf_metrics(raw) if kind == "cubin" else {}
            for kname in _L2_KERNEL_NAMES:
                if kname in elf:
                    l2_kernels[f"dh{dh}_k{tk}_{kname}"] = elf[kname]
                    max_spill = max(max_spill, int(elf[kname].get("local_spill_bytes", 0)))
                    max_regs = max(max_regs, int(elf[kname].get("regs", 0)))
    base["local_spill_bytes"] = max_spill
    base["max_regs"] = max_regs
    base["l2_kernels"] = l2_kernels
    return base


def _default_frame_id(doc_id: torch.Tensor, frame_id: torch.Tensor | None) -> torch.Tensor:
    if frame_id is not None:
        return frame_id
    return torch.full_like(doc_id, -1, dtype=torch.int32)


def slot_compress_kv_v4(
    k: torch.Tensor,
    v: torch.Tensor,
    u_b: torch.Tensor,
    w_raw: torch.Tensor,
    forced_open: torch.Tensor,
    rand_open: torch.Tensor,
    doc_id: torch.Tensor,
    frame_id: torch.Tensor | None = None,
    *,
    m_max: int = 1_000_000,
    s_cap_ratio: float = 3.0,
) -> dict[str, Any]:
    """v0.4.0 阶段-1 纯因果压槽（纯 w_eff、M_1=inf 缺省 m_max=1_000_000、frame_id=None 缺省 -1）。"""
    frm = _default_frame_id(doc_id, frame_id)
    if k.is_cuda and k.shape[-1] in (64, 128) and k.dtype in (torch.float32, torch.bfloat16, torch.float16) and slot_mha_v4_available():
        return slot_compress_kv(
            k, v, u_b, w_raw, forced_open, rand_open, doc_id, frm,
            m_max=int(m_max), s_cap_ratio=float(s_cap_ratio),
        )
    return slot_compress_kv_v4_eager(
        k, v, u_b, w_raw, forced_open, rand_open, doc_id, frm,
        m_max=int(m_max), s_cap_ratio=float(s_cap_ratio),
    )


def slot_attend_cached_v4(
    q: torch.Tensor,
    compressed_kv: dict[str, Any],
    doc_id: torch.Tensor,
    sink_sigma: torch.Tensor,
    ssmax_gamma: torch.Tensor,
    *,
    frame_id: torch.Tensor | None = None,
    query_indices: torch.Tensor | None = None,
    expand_beta0: torch.Tensor | None = None,
    expand_beta1: torch.Tensor | None = None,
    top_k: int = 4,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """v0.4.0 复用单一缓存槽表读取（纯因果计数 SSMax(N_vis)、alpha/len ExpandScore）。"""
    frm = _default_frame_id(doc_id, frame_id)
    if compressed_kv.get("_is_eager", False) or (not q.is_cuda) or q.shape[-1] not in (64, 128) or not (1 <= int(top_k) <= 8):
        # Eager fallback via L2 two-hop with all pages expanded == exact L1 slot attend!
        empty_pages = l2_pack_pages_v4_eager(
            compressed_kv["K_slot"], compressed_kv["V_slot"], compressed_kv["M_slot"],
            compressed_kv["slot_docs"], compressed_kv["head_offs"], page_size=1_000_000,
        )
        tpi = torch.full((q.shape[0], q.shape[1], q.shape[2], 1), -1, dtype=torch.int32, device=q.device)
        return l2_twohop_expand_attn_v4_eager(
            q, compressed_kv, empty_pages, tpi, doc_id, sink_sigma, ssmax_gamma,
            query_indices=query_indices, expand_beta0=expand_beta0, expand_beta1=expand_beta1, top_k=int(top_k),
        )
    return slot_attend_cached(
        q, compressed_kv, doc_id, frm, sink_sigma, ssmax_gamma,
        query_indices=query_indices, expand_beta0=expand_beta0, expand_beta1=expand_beta1, top_k=int(top_k),
    )


def slot_compress_and_attn_v4_eager(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    u_b: torch.Tensor,
    w_raw: torch.Tensor,
    forced_open: torch.Tensor,
    rand_open: torch.Tensor,
    doc_id: torch.Tensor,
    sink_sigma: torch.Tensor,
    ssmax_gamma: torch.Tensor,
    *,
    frame_id: torch.Tensor | None = None,
    query_indices: torch.Tensor | None = None,
    m_max: int = 1_000_000,
    s_cap_ratio: float = 3.0,
    expand_beta0: torch.Tensor | None = None,
    expand_beta1: torch.Tensor | None = None,
    top_k: int = 4,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """v0.4.0 弹性压槽全 MHA 纯 PyTorch 参考实现（纯因果、纯 w_eff、M_1=inf、纯计数 SSMax、alpha/len）。"""
    frm = _default_frame_id(doc_id, frame_id)
    return slot_compress_and_attn_eager(
        q, k, v, u_b, w_raw, forced_open, rand_open, doc_id, frm,
        sink_sigma, ssmax_gamma,
        query_indices=query_indices, m_max=int(m_max), s_cap_ratio=float(s_cap_ratio),
        expand_beta0=expand_beta0, expand_beta1=expand_beta1, top_k=int(top_k),
    )


def slot_compress_and_attn_v4(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    u_b: torch.Tensor,
    w_raw: torch.Tensor,
    forced_open: torch.Tensor,
    rand_open: torch.Tensor,
    doc_id: torch.Tensor,
    sink_sigma: torch.Tensor,
    ssmax_gamma: torch.Tensor,
    *,
    frame_id: torch.Tensor | None = None,
    query_indices: torch.Tensor | None = None,
    m_max: int = 1_000_000,
    s_cap_ratio: float = 3.0,
    expand_beta0: torch.Tensor | None = None,
    expand_beta1: torch.Tensor | None = None,
    top_k: int = 4,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """v0.4.0 弹性压槽全 MHA 统一入口（纯因果、纯 w_eff、M_1=inf、纯计数 SSMax、alpha/len）。"""
    frm = _default_frame_id(doc_id, frame_id)
    return slot_compress_and_attn(
        q, k, v, u_b, w_raw, forced_open, rand_open, doc_id, frm,
        sink_sigma, ssmax_gamma,
        query_indices=query_indices, m_max=int(m_max), s_cap_ratio=float(s_cap_ratio),
        expand_beta0=expand_beta0, expand_beta1=expand_beta1, top_k=int(top_k),
    )


def raw_mqa_micro_attn_v4_eager(
    q_raw: torch.Tensor,
    k_raw: torch.Tensor,
    v_raw: torch.Tensor,
    top_slot_starts: torch.Tensor,
    top_slot_lens: torch.Tensor,
    top_slot_alpha: torch.Tensor,
    query_pos: torch.Tensor,
    doc_id: torch.Tensor,
    theta_raw: torch.Tensor,
    *,
    frame_id: torch.Tensor | None = None,
    lambda_route: float = 0.1,
    max_raw_tokens: int = 96,
    group_size: int = 16,
    active_mask: torch.Tensor | None = None,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """v0.4.0 共享 MQA 原文微注意纯 PyTorch 参考实现（纯因果、MAX_RAW_CAP=96、可选 active_mask）。"""
    frm = _default_frame_id(doc_id, frame_id)
    return raw_mqa_micro_attn_eager(
        q_raw, k_raw, v_raw, top_slot_starts, top_slot_lens, top_slot_alpha,
        query_pos, doc_id, frm, theta_raw,
        lambda_route=float(lambda_route), max_raw_tokens=int(max_raw_tokens), group_size=int(group_size),
        active_mask=active_mask,
    )


def raw_mqa_micro_attn_v4(
    q_raw: torch.Tensor,
    k_raw: torch.Tensor,
    v_raw: torch.Tensor,
    top_slot_starts: torch.Tensor,
    top_slot_lens: torch.Tensor,
    top_slot_alpha: torch.Tensor,
    query_pos: torch.Tensor,
    doc_id: torch.Tensor,
    theta_raw: torch.Tensor,
    *,
    frame_id: torch.Tensor | None = None,
    lambda_route: float = 0.1,
    max_raw_tokens: int = 96,
    group_size: int = 16,
    active_mask: torch.Tensor | None = None,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """v0.4.0 共享 MQA 原文微注意统一入口（纯因果、MAX_RAW_CAP=96、全 group_size<=16 位图安全、可选 active_mask）。"""
    frm = _default_frame_id(doc_id, frame_id)
    return raw_mqa_micro_attn(
        q_raw, k_raw, v_raw, top_slot_starts, top_slot_lens, top_slot_alpha,
        query_pos, doc_id, frm, theta_raw,
        lambda_route=float(lambda_route), max_raw_tokens=int(max_raw_tokens), group_size=int(group_size),
        active_mask=active_mask,
    )


__all__ = [
    "slot_mha_v4_available",
    "get_slot_mha_v4_kernel_info",
    "compile_slot_mha_v4_offline",
    "slot_compress_kv_v4",
    "slot_compress_kv_v4_eager",
    "slot_attend_cached_v4",
    "slot_compress_and_attn_v4",
    "slot_compress_and_attn_v4_eager",
    "raw_mqa_micro_attn_v4",
    "raw_mqa_micro_attn_v4_eager",
    "fused_slot_prepare_kv_gate_nvrtc",
    "l2_pack_pages_v4",
    "l2_pack_pages_v4_eager",
    "l2_hot_read_v4",
    "l2_hot_read_v4_eager",
    "l2_twohop_expand_attn_v4",
    "l2_twohop_expand_attn_v4_eager",
]


