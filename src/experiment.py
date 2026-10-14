"""训练记录：run 目录、指标流、日志输出。

一次训练 = 一份意图配置 + 一个 run 目录。目录结构：

    runs/<name>-<时间戳>/
        intent.json     启动意图原文（控制台启动时写入；终端启动时由训练进程复制）
        config.json     生效配置快照（推导后）
        env.json        环境信息
        job.json        进程信息（pid / argv / started_at / source）
        stop.flag       停止请求标记（控制面写入，训练在步边界响应）
        metrics.jsonl   逐步指标（每行一个 JSON）
        stdout.log      日志文本
        launch.log      进程级输出（控制台重定向；导入期输出与崩溃信息）
        checkpoints/    检查点目录（checkpoint 模块使用）
        samples/        采样输出目录（evaluate 模块使用）
"""
from __future__ import annotations

import json
import os
import sys
import time
from datetime import datetime
from pathlib import Path

STOP_FLAG_NAME = "stop.flag"


def plan_run_dir(root: str | Path, name: str) -> Path:
    """生成新的 run 目录路径（不创建）：<name>-<时间戳>，已存在时追加序号。"""
    root = Path(root)
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    run_dir = root / f"{name}-{stamp}"
    seq = 2
    while run_dir.exists():
        run_dir = root / f"{name}-{stamp}-{seq}"
        seq += 1
    return run_dir


def write_job_record(dir_path: str | Path, *, type: str,
                     params: dict | None = None) -> None:
    """写作业自述记录（job.json）——三类作业共用（进程自写，单一写者）。

    字段：type / pid / argv / started_at / source（+ 可选 params 快照）。
    source 读环境变量 MT_SOURCE（控制台经 spawn_detached 注入 console；缺席 →
    external——手工 / 脚本启动）。
    """
    info: dict = {
        "type": type,
        "pid": os.getpid(),
        "argv": list(sys.argv),
        "started_at": time.time(),
        "source": os.environ.get("MT_SOURCE", "external"),
    }
    if params is not None:
        info["params"] = params
    path = Path(dir_path) / "job.json"
    path.write_text(json.dumps(info, ensure_ascii=False, indent=2) + "\n",
                    encoding="utf-8")


class RunLogger:
    """一次训练的落盘记录器。"""

    def __init__(self, run_dir: str | Path):
        self.run_dir = Path(run_dir)
        (self.run_dir / "checkpoints").mkdir(parents=True, exist_ok=True)
        (self.run_dir / "samples").mkdir(parents=True, exist_ok=True)
        self._log_fh = (self.run_dir / "stdout.log").open("a", encoding="utf-8")
        self._t0 = time.time()
        self._metrics_fh = (self.run_dir / "metrics.jsonl").open("a", encoding="utf-8")

    @classmethod
    def create(cls, root: str | Path, name: str) -> "RunLogger":
        """在 root 下创建新的 runs/<name>-<时间戳> 目录并返回记录器。"""
        run_dir = plan_run_dir(root, name)
        run_dir.mkdir(parents=True)
        return cls(run_dir)

    # ---- 控制协议（控制面与训练进程经 run 目录通信） ----

    @property
    def stop_flag_path(self) -> Path:
        return self.run_dir / STOP_FLAG_NAME

    def stop_requested(self) -> bool:
        """控制面是否请求停止（stop.flag 存在即视为请求）。"""
        return self.stop_flag_path.exists()

    def clear_stale_stop_flag(self, since: float) -> None:
        """清理陈旧的停止标记：仅删除早于 since（本进程启动时刻）的标记。

        训练进程启动后（导入与装配期间）用户发起的停止请求晚于 since，必须保留并生效。
        """
        if not self.stop_flag_path.exists():
            return
        if self.stop_flag_path.stat().st_mtime >= since:
            return
        self.stop_flag_path.unlink(missing_ok=True)

    # ---- 启动元信息 ----

    def write_intent(self, intent: dict) -> None:
        """写入启动意图原文；已存在时不覆盖（控制台启动时写入的是同一份）。"""
        path = self.run_dir / "intent.json"
        if not path.exists():
            path.write_text(json.dumps(intent, ensure_ascii=False, indent=2) + "\n",
                            encoding="utf-8")

    def write_job_info(self) -> None:
        """写入当前训练进程信息（供控制台做存活探测与强制终止）。"""
        write_job_record(self.run_dir, type="train")

    # ---- 记录 ----

    def log_line(self, msg: str) -> None:
        """打印一行并写入日志文件。"""
        line = f"[{datetime.now():%H:%M:%S}] {msg}"
        print(line, flush=True)
        self._log_fh.write(line + "\n")
        self._log_fh.flush()

    def write_config_snapshot(self, cfg_dict: dict) -> None:
        path = self.run_dir / "config.json"
        path.write_text(json.dumps(cfg_dict, ensure_ascii=False, indent=2), encoding="utf-8")

    def write_env_info(self, device, compute_dtype) -> None:
        # torch 延迟导入：本模块需可被控制台（不装 torch 的上下文）轻量导入
        import torch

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
        self._metrics_fh.write(
            json.dumps({**record, "t": round(time.time() - self._t0, 3)}, ensure_ascii=False) + "\n")
        self._metrics_fh.flush()

    def close(self) -> None:
        self._log_fh.close()
        self._metrics_fh.close()
