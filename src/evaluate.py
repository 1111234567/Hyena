# -*- coding: utf-8 -*-
"""零漂移单对象别名兼容层：转发至 ``src.loop_omni.probes.val_bpb``。

保持 ``from src.evaluate import EVAL_BATCH_ROWS, evaluate_bpb, sample_and_save, SAMPLE_*``
及全部 ``monkeypatch.setattr`` 100% 同对象兼容。
"""
import importlib
import sys

sys.modules[__name__] = importlib.import_module("src.loop_omni.probes.val_bpb")
