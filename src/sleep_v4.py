# -*- coding: utf-8 -*-
"""Backward-compatible single-module alias for `src.loop_omni.nn.sleep`.

Uses single-module-object aliasing (`sys.modules[__name__] = ...`) so
`monkeypatch.setattr(sleep_mod, "forward_waking_hidden_v4", ...)` and all
internal/external references share the exact same `ModuleType` object.
"""
from __future__ import annotations

import importlib
import sys

sys.modules[__name__] = importlib.import_module("src.loop_omni.nn.sleep")
