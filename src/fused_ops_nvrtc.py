# -*- coding: utf-8 -*-
"""Single-module-object alias shim -> ``src.loop_omni.kernels.fused_ops``.

Binary buffer ctypes contracts enforced centrally in ``src.loop_omni.kernels.runtime``:
- nvrtcGetCUBIN.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
- nvrtcGetPTX.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
- cuModuleLoadData.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_void_p]
"""
import importlib
import sys

sys.modules[__name__] = importlib.import_module("src.loop_omni.kernels.fused_ops")
