"""实验记录：run 目录、指标流、日志输出。

一次实验 = 一份配置 + 一个 run 目录。目录结构：

    runs/<name>-<时间戳>/
        config.json     生效配置快照
        env.json        环境信息
        metrics.jsonl   逐步指标（每行一个 JSON）
        stdout.log      日志文本
        checkpoints/    检查点目录（checkpoint 模块使用）
        samples/        采样输出目录（evaluate 模块使用）
"""
from __future__ import annotations

import json
import sys
import time
from datetime import datetime
from pathlib import Path

import torch


class RunLogger:
    """一次实验的落盘记录器。"""

    def __init__(self, run_dir: Path):
        self.run_dir = run_dir
        (run_dir / "checkpoints").mkdir(parents=True, exist_ok=True)
        (run_dir / "samples").mkdir(parents=True, exist_ok=True)
        self._log_fh = (run_dir / "stdout.log").open("a", encoding="utf-8")
        self._t0 = time.time()
        self._metrics_fh = (run_dir / "metrics.jsonl").open("a", encoding="utf-8")

    @classmethod
    def create(cls, root: str | Path, name: str) -> "RunLogger":
        """在 root 下创建 runs/<name>-<时间戳> 目录并返回记录器。"""
        root = Path(root)
        stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
        run_dir = root / f"{name}-{stamp}"
        seq = 2
        while run_dir.exists():
            run_dir = root / f"{name}-{stamp}-{seq}"
            seq += 1
        run_dir.mkdir(parents=True)
        return cls(run_dir)

    def log_line(self, msg: str) -> None:
        """打印一行并写入日志文件。"""
        line = f"[{datetime.now():%H:%M:%S}] {msg}"
        print(line, flush=True)
        self._log_fh.write(line + "\n")
        self._log_fh.flush()

    def write_config_snapshot(self, cfg_dict: dict) -> None:
        path = self.run_dir / "config.json"
        path.write_text(json.dumps(cfg_dict, ensure_ascii=False, indent=2), encoding="utf-8")

    def write_env_info(self, device: torch.device, compute_dtype: torch.dtype) -> None:
        info = {
            "python": sys.version,
            "torch": torch.__version__,
            "cuda_available": torch.cuda.is_available(),
            "cuda_version": torch.version.cuda,
            "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
            "device": str(device),
            "compute_dtype": str(compute_dtype),
        }
        path = self.run_dir / "env.json"
        path.write_text(json.dumps(info, ensure_ascii=False, indent=2), encoding="utf-8")

    def log_metrics(self, record: dict) -> None:
        """追加一条指标记录（JSON Lines）。"""
        self._metrics_fh.write(json.dumps({**record, "t": round(time.time() - self._t0, 3)}, ensure_ascii=False) + "\n")
        self._metrics_fh.flush()

    def close(self) -> None:
        self._log_fh.close()
        self._metrics_fh.close()
