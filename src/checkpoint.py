# -*- coding: utf-8 -*-
"""向后兼容单模块对象别名：重导出 ``src.loop_omni.engine.checkpoint``。"""
from __future__ import annotations

import importlib
import sys

sys.modules[__name__] = importlib.import_module("src.loop_omni.engine.checkpoint")
