"""训练监控面板：本地只读 WebUI（标准库 http.server，零依赖）。

用法：
    python -m src.dashboard [--runs-dir runs] [--port 8901]

接口：
    GET /                                → webui/index.html
    GET /<静态文件>                       → webui/ 下的静态文件
    GET /api/runs                        → run 列表 + 摘要
    GET /api/run/<name>/metrics          → metrics.jsonl 解析数组
    GET /api/run/<name>/config           → 配置快照
    GET /api/run/<name>/env              → 环境信息
    GET /api/run/<name>/samples          → 采样文件列表
    GET /api/run/<name>/samples/<file>   → 采样文本
"""
from __future__ import annotations

import argparse
import json
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import unquote

PROJECT_ROOT = Path(__file__).resolve().parents[1]
WEBUI_DIR = PROJECT_ROOT / "webui"

CONTENT_TYPES = {
    ".html": "text/html; charset=utf-8",
    ".css": "text/css; charset=utf-8",
    ".js": "text/javascript; charset=utf-8",
    ".json": "application/json; charset=utf-8",
    ".svg": "image/svg+xml",
    ".png": "image/png",
    ".ico": "image/x-icon",
}


# ---------------------------------------------------------------------------
# 数据读取（纯函数，独立于 HTTP 层，便于测试）
# ---------------------------------------------------------------------------

def resolve_run_dir(runs_dir: Path, name: str) -> Path | None:
    """把 run 名解析为 runs_dir 内的目录；非法名或越界返回 None。"""
    if not name or name in (".", ".."):
        return None
    if any(c in name for c in ("/", "\\")):
        return None
    candidate = (runs_dir / name).resolve()
    try:
        candidate.relative_to(runs_dir.resolve())
    except ValueError:
        return None
    return candidate if candidate.is_dir() else None


def _read_json(path: Path):
    if not path.is_file():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError):
        return None


def read_metrics(run_dir: Path) -> list[dict]:
    """解析 metrics.jsonl；容忍坏行（训练进行中可能读到半行）。"""
    path = run_dir / "metrics.jsonl"
    if not path.is_file():
        return []
    out: list[dict] = []
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            obj = json.loads(line)
        except json.JSONDecodeError:
            continue
        if isinstance(obj, dict):
            out.append(obj)
    return out


def summarize_run(run_dir: Path) -> dict:
    """摘要：最后一步 / 最后评估 / 累计耗时 / 是否进行中。"""
    metrics = read_metrics(run_dir)
    steps = [m for m in metrics if m.get("event") == "step"]
    evals = [m for m in metrics if m.get("event") == "eval"]
    samples = [m for m in metrics if m.get("event") == "sample"]
    last_step = steps[-1] if steps else {}
    last_eval = evals[-1] if evals else {}
    metrics_path = run_dir / "metrics.jsonl"
    mtime = metrics_path.stat().st_mtime if metrics_path.is_file() else run_dir.stat().st_mtime
    return {
        "name": run_dir.name,
        "mtime": mtime,
        "steps": last_step.get("step"),
        "loss": last_step.get("loss"),
        "bpb": last_eval.get("val_bpb"),
        "train_time_s": round(sum(float(s.get("dt_s") or 0.0) for s in steps), 1),
        "n_steps": len(steps),
        "n_samples": len(samples),
        "live": (time.time() - mtime) < 30.0,
    }


def list_runs(runs_dir: Path) -> list[dict]:
    if not runs_dir.is_dir():
        return []
    runs = [summarize_run(p) for p in runs_dir.iterdir() if p.is_dir()]
    runs.sort(key=lambda r: r["mtime"], reverse=True)
    return runs


def list_samples(run_dir: Path) -> list[str]:
    d = run_dir / "samples"
    if not d.is_dir():
        return []
    return sorted(p.name for p in d.glob("*.txt"))


def read_sample_text(run_dir: Path, fname: str) -> str | None:
    if not fname or any(c in fname for c in ("/", "\\")):
        return None
    samples_dir = (run_dir / "samples").resolve()
    path = (samples_dir / fname).resolve()
    try:
        path.relative_to(samples_dir)
    except ValueError:
        return None
    if not path.is_file():
        return None
    return path.read_text(encoding="utf-8", errors="replace")


# ---------------------------------------------------------------------------
# HTTP 层
# ---------------------------------------------------------------------------

class DashboardHandler(BaseHTTPRequestHandler):
    runs_dir: Path        # 由 serve() 注入
    server_version = "ModelTrainingDashboard/0.3"

    # ---- 工具 ----

    def _send_bytes(self, body: bytes, status: int = 200,
                    content_type: str = "application/octet-stream") -> None:
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def _send_json(self, obj, status: int = 200) -> None:
        body = json.dumps(obj, ensure_ascii=False).encode("utf-8")
        self._send_bytes(body, status, "application/json; charset=utf-8")

    def _send_text(self, text: str, status: int = 200) -> None:
        self._send_bytes(text.encode("utf-8"), status, "text/plain; charset=utf-8")

    def _send_file(self, path: Path) -> None:
        if not path.is_file():
            return self._send_json({"error": "not found"}, 404)
        ctype = CONTENT_TYPES.get(path.suffix.lower(), "application/octet-stream")
        self._send_bytes(path.read_bytes(), 200, ctype)

    # ---- 路由 ----

    def do_GET(self) -> None:  # noqa: N802（BaseHTTPRequestHandler 约定命名）
        path = unquote(self.path.split("?", 1)[0])
        try:
            if path == "/":
                self._send_file(WEBUI_DIR / "index.html")
            elif path.startswith("/api/"):
                self._route_api(path)
            else:
                self._serve_static(path)
        except Exception as exc:  # 服务端兜底：不让异常打断连接
            self._send_json({"error": str(exc)}, 500)

    def _serve_static(self, path: str) -> None:
        rel = path.lstrip("/")
        target = (WEBUI_DIR / rel).resolve()
        try:
            target.relative_to(WEBUI_DIR.resolve())
        except ValueError:
            return self._send_json({"error": "forbidden"}, 403)
        self._send_file(target)

    def _route_api(self, path: str) -> None:
        parts = [p for p in path.split("/") if p]        # ["api", ...]
        if parts == ["api", "runs"]:
            return self._send_json(list_runs(self.runs_dir))
        if len(parts) >= 3 and parts[1] == "run":
            run_dir = resolve_run_dir(self.runs_dir, parts[2])
            if run_dir is None:
                return self._send_json({"error": "no such run"}, 404)
            sub = parts[3] if len(parts) > 3 else ""
            if sub == "metrics":
                return self._send_json(read_metrics(run_dir))
            if sub == "config":
                return self._send_json(_read_json(run_dir / "config.json") or {})
            if sub == "env":
                return self._send_json(_read_json(run_dir / "env.json") or {})
            if sub == "samples":
                if len(parts) >= 5:
                    text = read_sample_text(run_dir, parts[4])
                    if text is None:
                        return self._send_json({"error": "no such sample"}, 404)
                    return self._send_text(text)
                return self._send_json(list_samples(run_dir))
        self._send_json({"error": "not found"}, 404)

    # ---- 日志（精简） ----

    def log_message(self, fmt: str, *args) -> None:
        print(f"[{self.log_date_time_string()}] {fmt % args}")


# ---------------------------------------------------------------------------
# 启动
# ---------------------------------------------------------------------------

def serve(runs_dir: Path, port: int = 8901) -> None:
    DashboardHandler.runs_dir = runs_dir
    httpd = ThreadingHTTPServer(("127.0.0.1", port), DashboardHandler)
    httpd.daemon_threads = True
    print(f"dashboard: http://127.0.0.1:{port}  (runs: {runs_dir})")
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        print("\ndashboard: 停止")
    finally:
        httpd.server_close()


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description="训练监控面板")
    parser.add_argument("--runs-dir", default=str(PROJECT_ROOT / "runs"))
    parser.add_argument("--port", type=int, default=8901)
    args = parser.parse_args(argv)
    serve(Path(args.runs_dir), args.port)


if __name__ == "__main__":
    main()
