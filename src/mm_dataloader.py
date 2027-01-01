"""Zero-drift compatibility shim aliasing ``src.loop_omni.data.mm_stream``."""
from __future__ import annotations

import importlib
import sys

sys.modules[__name__] = importlib.import_module("src.loop_omni.data.mm_stream")
