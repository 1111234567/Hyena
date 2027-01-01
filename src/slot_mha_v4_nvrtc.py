# -*- coding: utf-8 -*-
"""Single-module-object alias shim -> ``src.loop_omni.kernels.slot_mha``."""
import importlib
import sys

sys.modules[__name__] = importlib.import_module("src.loop_omni.kernels.slot_mha")
