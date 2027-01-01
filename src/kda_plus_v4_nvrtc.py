# -*- coding: utf-8 -*-
"""Single-module-object alias shim -> ``src.loop_omni.kernels.kda_plus``."""
import importlib
import sys

sys.modules[__name__] = importlib.import_module("src.loop_omni.kernels.kda_plus")
