"""dashboard 模块测试：状态分类、数据读取、路径安全、HTTP 冒烟（读取 + 控制）。"""
from __future__ import annotations

import io
import json
import os
import threading
import time
import urllib.error
import urllib.request
from http.server import ThreadingHTTPServer
from pathlib import Path

import numpy as np
import pytest

import src.jobs as jobs_mod
from src.monitor import MonitorSampler
from src.dashboard import (DashboardHandler, classify_status, list_configs,
                           list_runs, list_samples, metrics_stats,
                           queue_run_status,
                           read_gpu_status, read_jsonl_range, read_log_tail,
                           read_metrics, read_sample_text, resolve_config_path,
                           resolve_run_dir, summarize_run)


# ---------------------------------------------------------------------------
# 测试数据制造
# ---------------------------------------------------------------------------

def _make_run(root: Path, name: str, steps: int = 5, exit_reason: str | None = None,
              age_s: float | None = None) -> Path:
    """造一个 run 目录：step/eval/坏行；可选 exit 终态事件与老化 mtime。"""
    d = root / name
    (d / "samples").mkdir(parents=True)
    lines = []
    for i in range(steps):
        lines.append(json.dumps({"event": "step", "step": i + 1,
                                 "loss": 5.0 - i * 0.1, "lr": 0.003,
                                 "tok_per_sec": 100.0, "dt_s": 1.0}))
    lines.append(json.dumps({"event": "eval", "step": steps, "val_bpb": 2.5}))
    if exit_reason:
        lines.append(json.dumps({"event": "exit", "reason": exit_reason}))
    lines.append("坏行{{{ not json")
    (d / "metrics.jsonl").write_text("\n".join(lines) + "\n", encoding="utf-8")
    (d / "config.json").write_text(json.dumps({"name": name}), encoding="utf-8")
    (d / "env.json").write_text(json.dumps({"device": "cpu"}), encoding="utf-8")
    (d / "samples" / "step_000005.txt").write_text("hello", encoding="utf-8")
    (d / "job.json").write_text(
        json.dumps({"pid": 99999999, "started_at": time.time()}), encoding="utf-8")
    if age_s is not None:
        stamp = time.time() - age_s
        for f in ("metrics.jsonl", "job.json"):
            os.utime(d / f, (stamp, stamp))
    return d


def _status(d: Path) -> str:
    return classify_status(d, metrics_stats(d))


def _valid_intent(name="t"):
    return {
        "name": name,
        "model": {"depth": 2, "sequence_len": 32, "aspect_ratio": 64,
                  "head_dim": 64, "n_kv_heads": None},
        "data": {"kind": "byte", "corpus": "assets/toy-corpus.txt", "val_fraction": 0.1},
        "train": {"total_tokens": 512, "batch_tokens": 128, "micro_batch_size": 2,
                  "lr": 0.003, "warmup_steps": 1, "warmdown_ratio": 0.5,
                  "final_lr_frac": 0.5, "grad_clip": 1.0, "weight_decay": 0.0,
                  "log_every": 1, "seed": 0, "compute": "bf16"},
        "eval": {"eval_every": 2, "eval_batches": 1, "sample_every": -1,
                 "sample_prompts": ["hi"]},
        "checkpoint": {"save_every": -1},
    }


# ---------------------------------------------------------------------------
# 纯函数
# ---------------------------------------------------------------------------

class _BlockWaiter:
    """永久阻塞的假等待器（测试用；不产生循环活动）。"""

    def wait(self):
        threading.Event().wait()


def _wait_for(cond, timeout=5.0):
    deadline = time.time() + timeout
    while time.time() < deadline:
        if cond():
            return True
        time.sleep(0.02)
    return False


def test_read_metrics_tolerates_bad_lines(tmp_path):
    d = _make_run(tmp_path, "a-run")
    metrics = read_metrics(d)
    assert len(metrics) == 6          # 5 step + 1 eval，坏行被跳过
    assert metrics[0]["event"] == "step"
    assert metrics[-1]["event"] == "eval"


def test_read_jsonl_range(tmp_path):
    """增量读取原语：空文件 / 完整行 / 半行不消费 / 补全 / 坏行 / 越界。"""
    p = tmp_path / "m.jsonl"
    p.write_bytes(b"")
    assert read_jsonl_range(p, 0) == ([], 0)

    p.write_bytes(b'{"a": 1}\n')
    ev, off = read_jsonl_range(p, 0)
    assert ev == [{"a": 1}] and off == 9

    assert read_jsonl_range(p, off) == ([], off)      # 无新增

    p.write_bytes(b'{"a": 1}\n{"b":')             # 半行：不消费
    ev, off2 = read_jsonl_range(p, off)
    assert ev == [] and off2 == off

    p.write_bytes(b'{"a": 1}\n{"b": 2}\n')       # 补全：一次读入
    ev, off3 = read_jsonl_range(p, off)
    assert ev == [{"b": 2}] and off3 == 18

    p.write_bytes(b'{"a": 1}\nBAD\n{"c": 3}\n')  # 坏行跳过
    ev, _ = read_jsonl_range(p, 0)
    assert ev == [{"a": 1}, {"c": 3}]

    assert read_jsonl_range(p, 10 ** 9) == ([], 10 ** 9)   # 起点越过 EOF


def test_metrics_stats_incremental(tmp_path):
    """增量累计 vs 全量重算逐字段一致；追加只解析新增段。"""
    d = tmp_path / "run"
    d.mkdir()
    path = d / "metrics.jsonl"
    rows = [
        {"event": "step", "step": 1, "loss": 5.0, "dt_s": 1.0},
        {"event": "step", "step": 2, "loss": 4.0, "dt_s": 1.0},
        {"event": "eval", "step": 2, "val_bpb": 2.0},
    ]
    path.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
    s1 = metrics_stats(d)
    assert s1["n_steps"] == 2 and s1["n_samples"] == 0
    assert s1["last_step"]["step"] == 2
    assert s1["last_eval"]["val_bpb"] == 2.0
    off1 = s1["offset"]

    with open(path, "a", encoding="utf-8") as fh:
        fh.write(json.dumps({"event": "sample", "step": 2, "file": "x"}) + "\n")
        fh.write(json.dumps({"event": "step", "step": 3, "loss": 3.5,
                             "dt_s": 2.0}) + "\n")
    s2 = metrics_stats(d)
    assert s2["offset"] > off1                    # 只读新增
    assert s2["n_steps"] == 3 and s2["n_samples"] == 1
    assert s2["train_time_s"] == 4.0
    assert s2["last_step"]["step"] == 3

    # 对拍全量
    full = read_metrics(d)
    steps = [m for m in full if m.get("event") == "step"]
    assert s2["n_steps"] == len(steps)
    assert s2["train_time_s"] == sum(m.get("dt_s", 0) for m in steps)


def test_metrics_stats_half_line(tmp_path):
    """边写边读：半行不消费；写完补全后一次读入；不丢不重。"""
    d = tmp_path / "run"
    d.mkdir()
    path = d / "metrics.jsonl"
    path.write_bytes(b'{"event": "step", "step": 1}\n{"event": "ste')
    s1 = metrics_stats(d)
    assert s1["n_steps"] == 1
    off1 = s1["offset"]

    with open(path, "ab") as fh:
        fh.write(b'p", "step": 2}\n')
    s2 = metrics_stats(d)
    assert s2["n_steps"] == 2
    assert s2["last_step"]["step"] == 2
    assert s2["offset"] > off1


def test_metrics_stats_reset_on_rewrite(tmp_path):
    """重写（截断 / 首部变化）→ 全量重算；正常追加不重算。"""
    d = tmp_path / "run"
    d.mkdir()
    path = d / "metrics.jsonl"
    path.write_text('{"event": "step", "step": 1}\n{"event": "step", "step": 2}\n',
                    encoding="utf-8")
    s1 = metrics_stats(d)
    assert s1["n_steps"] == 2

    # 截断重写（更短）：回退判据
    path.write_text('{"event": "step", "step": 9}\n', encoding="utf-8")
    s2 = metrics_stats(d)
    assert s2["n_steps"] == 1 and s2["last_step"]["step"] == 9

    # 变长重写（首部变化）：首字节判据
    path.write_text('{"event": "eval", "step": 9, "val_bpb": 1.0}\n'
                    '{"event": "step", "step": 10}\n{"event": "step", "step": 11}\n',
                    encoding="utf-8")
    s3 = metrics_stats(d)
    assert s3["n_steps"] == 2 and s3["last_step"]["step"] == 11
    assert s3["last_eval"]["val_bpb"] == 1.0


def test_classify_status(tmp_path):
    assert _status(_make_run(tmp_path, "done-r", exit_reason="done")) == "done"
    assert _status(_make_run(tmp_path, "stop-r", exit_reason="stopped")) == "stopped"
    assert _status(_make_run(tmp_path, "err-r", exit_reason="error")) == "error"
    assert _status(_make_run(tmp_path, "run-r")) == "running"           # 新鲜心跳
    assert _status(_make_run(tmp_path, "old-r", age_s=3600)) == "ended"
    empty = tmp_path / "empty-r"
    empty.mkdir()
    assert _status(empty) == "empty"


def test_classify_startup_window(tmp_path):
    """启动空窗：metrics / job 未写出（仅 intent）——按统一活动时间判 running。"""
    d = tmp_path / "startup-r"
    d.mkdir()
    (d / "intent.json").write_text("{}", encoding="utf-8")
    assert _status(d) == "running"        # 目录 mtime 新鲜（刚创建）
    stamp = time.time() - 3600
    os.utime(d, (stamp, stamp))
    assert _status(d) == "ended"          # 空壳旧目录


def test_classify_generations(tmp_path):
    """代际扫描：exit 终结；resume / extend 开新代（进行中）；非代际事件跳过。"""
    d = tmp_path / "gen-r"
    d.mkdir()
    (d / "intent.json").write_text("{}", encoding="utf-8")

    def write(lines):
        (d / "metrics.jsonl").write_text(
            "\n".join(json.dumps(x) for x in lines) + "\n", encoding="utf-8")

    # [exit, resume] → 新代开始且未终结 → running（活动时间新鲜）
    write([{"event": "exit", "reason": "done"},
           {"event": "resume", "step": 4, "checkpoint": "step_000004.pt"}])
    assert _status(d) == "running"

    # [exit, sample]（手动采样写在 exit 后）→ 仍为终态 done
    write([{"event": "exit", "reason": "done"},
           {"event": "sample", "step": 4, "file": "x.txt", "manual": True}])
    assert _status(d) == "done"

    # [exit, resume, step, exit(stopped)] → 新代已终结
    write([{"event": "exit", "reason": "done"},
           {"event": "resume", "step": 4},
           {"event": "step", "step": 5, "loss": 1.0, "dt_s": 1.0},
           {"event": "exit", "reason": "stopped"}])
    assert _status(d) == "stopped"

    # [exit, extend] → 新代开始（未终结）→ running
    write([{"event": "exit", "reason": "done"},
           {"event": "extend", "step": 4, "diffs": ["train.total_tokens"]}])
    assert _status(d) == "running"

    # [exit, resume] 但文件陈旧（新代无活动证据）→ ended
    write([{"event": "exit", "reason": "done"},
           {"event": "resume", "step": 4}])
    stamp = time.time() - 3600
    os.utime(d / "metrics.jsonl", (stamp, stamp))
    assert _status(d) == "ended"


def test_queue_run_status(tmp_path, monkeypatch):
    """队列状态判定：pid 存活 → running；否则终态事件 / 活动时间兜底（不扫进程表）。"""
    import src.jobs as jobs_mod

    runs = tmp_path
    d = _make_run(runs, "q-run")
    # ① pid 存活 → running
    monkeypatch.setattr(jobs_mod, "run_process_alive", lambda run_dir: True)
    assert queue_run_status(runs, "q-run") == "running"
    # ② 不活 + 无终态 + 新鲜 → running（文件兜底）
    monkeypatch.setattr(jobs_mod, "run_process_alive", lambda run_dir: False)
    assert queue_run_status(runs, "q-run") == "running"
    # ③ 陈旧 → ended
    stamp = time.time() - 3600
    for f in ("metrics.jsonl", "job.json"):
        os.utime(d / f, (stamp, stamp))
    assert queue_run_status(runs, "q-run") == "ended"
    # ④ 有终态事件 → done
    _make_run(runs, "q2-run", exit_reason="done")
    assert queue_run_status(runs, "q2-run") == "done"
    # ⑤ 未知 run → None
    assert queue_run_status(runs, "nope") is None


def test_summarize_run(tmp_path):
    d = _make_run(tmp_path, "a-run", steps=5, exit_reason="done")
    s = summarize_run(d)
    assert s["name"] == "a-run"
    assert s["status"] == "done"
    assert s["steps"] == 5
    assert s["loss"] == pytest.approx(4.6)
    assert s["bpb"] == 2.5
    assert s["train_time_s"] == pytest.approx(5.0)


def test_list_runs_sorted_by_mtime(tmp_path):
    _make_run(tmp_path, "old-run", age_s=3600)
    _make_run(tmp_path, "new-run", age_s=10)
    runs = list_runs(tmp_path)
    assert [r["name"] for r in runs] == ["new-run", "old-run"]


def test_resolve_run_dir_security(tmp_path):
    _make_run(tmp_path, "a-run")
    assert resolve_run_dir(tmp_path, "a-run") is not None
    assert resolve_run_dir(tmp_path, "..") is None
    assert resolve_run_dir(tmp_path, "a/../b") is None
    assert resolve_run_dir(tmp_path, "a\\b") is None
    assert resolve_run_dir(tmp_path, "not-exist") is None


def test_samples_and_log(tmp_path):
    d = _make_run(tmp_path, "a-run")
    assert list_samples(d) == ["step_000005.txt"]
    assert read_sample_text(d, "step_000005.txt") == "hello"
    assert read_sample_text(d, "../config.json") is None

    (d / "stdout.log").write_text("\n".join(f"L{i}" for i in range(500)), encoding="utf-8")
    (d / "launch.log").write_text("launch line", encoding="utf-8")
    tail = read_log_tail(d)
    assert len(tail["stdout"].splitlines()) == 400     # LOG_TAIL_LINES
    assert tail["stdout"].splitlines()[-1] == "L499"
    assert tail["launch"] == "launch line"


def test_configs_helpers(tmp_path):
    configs = tmp_path / "configs"
    configs.mkdir()
    (configs / "a.json").write_text(json.dumps(_valid_intent("a")), encoding="utf-8")
    assert [c["name"] for c in list_configs(configs)] == ["a"]
    assert resolve_config_path(configs, "a") == configs / "a.json"
    assert resolve_config_path(configs, "a/b") is None
    assert resolve_config_path(configs, "..") is None
    assert resolve_config_path(configs, "a:b") is None


def test_list_configs_filters_non_training_json(tmp_path):
    """list_configs 仅列出顶层为 dict 且含 'model'/'train' 键的合法训练配置，安全跳过清单与坏 JSON。"""
    configs = tmp_path / "configs"
    configs.mkdir()
    (configs / "valid.json").write_text(json.dumps(_valid_intent("valid")), encoding="utf-8")
    (configs / "minimal.json").write_text(json.dumps({"model": {}, "train": {}}), encoding="utf-8")
    # 模拟 ModelScope 桶下载清单（缺 model/train）
    (configs / "loop_omni_20b_buckets.json").write_text(
        json.dumps({"schema_version": 1, "buckets": {}, "presets": {}}), encoding="utf-8")
    # 仅含单键 / 非 dict 顶层 / model 非 dict / 损坏 JSON / 空对象
    (configs / "only_model.json").write_text(json.dumps({"model": {}}), encoding="utf-8")
    (configs / "only_train.json").write_text(json.dumps({"train": {}}), encoding="utf-8")
    (configs / "non_dict_fields.json").write_text(
        json.dumps({"model": "gpt", "train": True}), encoding="utf-8")
    (configs / "array_top.json").write_text(json.dumps([1, 2, 3]), encoding="utf-8")
    (configs / "empty_obj.json").write_text("{}", encoding="utf-8")
    (configs / "broken.json").write_text("{not valid json", encoding="utf-8")

    assert [c["name"] for c in list_configs(configs)] == ["minimal", "valid"]


def test_gpu_status_shape():
    s = read_gpu_status()
    assert isinstance(s, dict)
    assert "available" in s and "gpus" in s


# ---------------------------------------------------------------------------
# HTTP（读取 + 控制）
# ---------------------------------------------------------------------------

@pytest.fixture()
def server(tmp_path):
    runs_dir = tmp_path / "runs"
    runs_dir.mkdir()
    configs_dir = tmp_path / "configs"
    configs_dir.mkdir()
    _make_run(runs_dir, "a-run", exit_reason="done")
    (configs_dir / "smoke.json").write_text(json.dumps(_valid_intent("smoke")),
                                             encoding="utf-8")

    data_dir = tmp_path / "data"
    derived = data_dir / "derived" / "prod-a"
    derived.mkdir(parents=True)
    np.save(derived / "p1.npy", np.zeros(7, dtype=np.uint16))
    tokenizer_dir = tmp_path / "tokenizer"
    tiny = tokenizer_dir / "tiny"
    tiny.mkdir(parents=True)
    (tiny / "tokenizer.json").write_text(
        json.dumps({"vocab_size": 3, "bos_id": 2, "merges": [[0, 1]]}),
        encoding="utf-8")
    console_dir = tmp_path / "console"

    DashboardHandler.runs_dir = runs_dir
    DashboardHandler.configs_dir = configs_dir
    DashboardHandler.data_dir = data_dir
    DashboardHandler.tokenizer_dir = tokenizer_dir
    DashboardHandler.console_dir = console_dir
    DashboardHandler.monitor = MonitorSampler(project_root=tmp_path)
    httpd = ThreadingHTTPServer(("127.0.0.1", 0), DashboardHandler)
    httpd.daemon_threads = True
    port = httpd.server_address[1]
    t = threading.Thread(target=httpd.serve_forever, daemon=True)
    t.start()
    yield {"base": f"http://127.0.0.1:{port}", "runs_dir": runs_dir,
           "configs_dir": configs_dir, "data_dir": data_dir,
           "tokenizer_dir": tokenizer_dir, "console_dir": console_dir}
    httpd.shutdown()
    httpd.server_close()
    t.join(timeout=5)


class _BufferedResponse:
    """缓冲 HTTP 响应：读取完字节流后立即关闭底层连接，避免测试期 socket 泄漏。"""

    def __init__(self, status: int, headers, data: bytes):
        self.status = status
        self.headers = headers
        self._data = data

    def read(self) -> bytes:
        return self._data

    def close(self) -> None:
        pass


class _BufferedHTTPError(urllib.error.HTTPError):
    """缓冲 HTTPError：保留状态码与响应体，同时立即注销底层 fp 析构追踪。"""

    def __init__(self, url, code, msg, hdrs, raw: bytes):
        super().__init__(url, code, msg, hdrs, io.BytesIO(b""))
        super().close()
        self._raw = raw

    def read(self, amt=None):
        return self._raw if amt is None else self._raw[:amt]

    def close(self) -> None:
        pass


def _request(method, url, body=None):
    data = None
    headers = {}
    if body is not None:
        data = json.dumps(body).encode("utf-8")
        headers["Content-Type"] = "application/json"
    req = urllib.request.Request(url, data=data, method=method, headers=headers)
    try:
        with urllib.request.urlopen(req, timeout=5) as resp:
            return _BufferedResponse(resp.status, resp.headers, resp.read())
    except urllib.error.HTTPError as exc:
        raw = exc.read()
        exc.close()
        raise _BufferedHTTPError(exc.url, exc.code, exc.msg, exc.headers, raw) from None


def test_http_read_endpoints(server):
    base = server["base"]
    runs = json.loads(_request("GET", base + "/api/runs").read())
    assert runs[0]["name"] == "a-run"
    assert runs[0]["status"] == "done"

    payload = json.loads(_request("GET", base + "/api/run/a-run/metrics").read())
    assert len(payload["events"]) == 7        # 5 step + eval + exit
    assert isinstance(payload["offset"], int) and payload["offset"] > 0
    assert payload["mtime"]

    text = _request("GET", base + "/api/run/a-run/samples/step_000005.txt").read().decode("utf-8")
    assert text == "hello"

    log = json.loads(_request("GET", base + "/api/run/a-run/log").read())
    assert "stdout" in log and "launch" in log

    intent = json.loads(_request("GET", base + "/api/run/a-run/intent").read())
    assert intent == {}                 # 未写 intent.json → 空对象

    gpu = json.loads(_request("GET", base + "/api/gpu").read())
    assert "available" in gpu

    page = _request("GET", base + "/").read().decode("utf-8")
    assert "<!DOCTYPE html>" in page

    with pytest.raises(urllib.error.HTTPError) as err:
        _request("GET", base + "/api/run/not-exist/metrics")
    assert err.value.code == 404


def test_http_metrics_incremental(server):
    """metrics 接口：全量包裹 → ?since 增量 → 截断重写 reset（带全量）。"""
    base = server["base"]
    d = _make_run(server["runs_dir"], "inc-run", steps=3, exit_reason="done")

    p1 = json.loads(_request("GET", base + "/api/run/inc-run/metrics").read())
    assert len(p1["events"]) == 5            # 3 step + eval + exit
    off, mt = p1["offset"], p1["mtime"]

    with open(d / "metrics.jsonl", "a", encoding="utf-8") as fh:
        fh.write(json.dumps({"event": "sample", "step": 3, "file": "x"}) + "\n")
    p2 = json.loads(_request(
        "GET", base + f"/api/run/inc-run/metrics?since={off}&mtime={mt}").read())
    assert not p2.get("reset")
    assert len(p2["events"]) == 1
    assert p2["events"][0]["event"] == "sample"
    assert p2["offset"] > off

    p3 = json.loads(_request(
        "GET", base + f"/api/run/inc-run/metrics?since={p2['offset']}&mtime={p2['mtime']}").read())
    assert p3["events"] == []                # 无变化

    (d / "metrics.jsonl").write_text('{"event": "step", "step": 1}\n',
                                      encoding="utf-8")
    p4 = json.loads(_request(
        "GET", base + f"/api/run/inc-run/metrics?since={p2['offset']}&mtime={p2['mtime']}").read())
    assert p4.get("reset") is True           # 截断重写 → reset + 全量送达
    assert len(p4["events"]) == 1


def test_http_gzip_encoding(server):
    """带 Accept-Encoding: gzip 的大 JSON 响应 → Content-Encoding: gzip + 解压可读；
    未声明 gzip 的客户端保持原样。"""
    import gzip as gzip_mod
    base = server["base"]
    _make_run(server["runs_dir"], "gz-run", steps=60, exit_reason="done")   # >1KB

    req = urllib.request.Request(base + "/api/run/gz-run/metrics",
                                 headers={"Accept-Encoding": "gzip"})
    with urllib.request.urlopen(req, timeout=10) as r:
        assert r.headers.get("Content-Encoding") == "gzip"
        payload = json.loads(gzip_mod.decompress(r.read()))
        assert len(payload["events"]) == 62       # 60 step + eval + exit

    with urllib.request.urlopen(base + "/api/run/gz-run/metrics", timeout=10) as r2:
        assert r2.headers.get("Content-Encoding") is None
        payload2 = json.loads(r2.read())
        assert len(payload2["events"]) == 62


def test_http_configs(server):
    base = server["base"]
    configs = json.loads(_request("GET", base + "/api/configs").read())
    assert [c["name"] for c in configs] == ["smoke"]

    obj = json.loads(_request("GET", base + "/api/configs/smoke").read())
    assert obj["name"] == "smoke"

    res = json.loads(_request("POST", base + "/api/configs/derive", _valid_intent()).read())
    assert res["ok"] is True
    assert res["derived"]["model"]["n_embd"] == 128       # depth 2 × aspect 64

    with pytest.raises(urllib.error.HTTPError) as err:
        _request("POST", base + "/api/configs/derive", {"name": "x"})
    assert err.value.code == 400

    new_intent = _valid_intent("new-one")
    res = json.loads(_request("PUT", base + "/api/configs/new-one", new_intent).read())
    assert res["ok"] is True
    saved = json.loads((server["configs_dir"] / "new-one.json").read_text(encoding="utf-8"))
    assert saved["name"] == "new-one"

    with pytest.raises(urllib.error.HTTPError) as err:
        _request("PUT", base + "/api/configs/bad:name", new_intent)
    assert err.value.code == 400


def test_http_jobs_submit_idle(server):
    """提交（空闲）：入队 + 立即启动——条目 running、run 已产生。"""
    base = server["base"]
    from src.queue import TrainingQueue
    q = TrainingQueue(server["console_dir"] / "queue.json")
    q.configure(active_getter=lambda: [],
                launcher=lambda item: server["runs_dir"] / "q-run",
                status_getter=lambda name: "running",
                waiter_factory=lambda pid, started_at: _BlockWaiter())
    DashboardHandler.queue = q
    try:
        res = json.loads(_request("POST", base + "/api/jobs",
                                  {"intent": _valid_intent("t"), "device": "cpu",
                                   "max_steps": 3}).read())
        assert res["item"]["status"] == "running"
        assert res["item"]["run"] == "q-run"

        res = json.loads(_request("POST", base + "/api/jobs", {"config": "smoke"}).read())
        assert res["item"]["name"] == "smoke"

        with pytest.raises(urllib.error.HTTPError) as err:
            _request("POST", base + "/api/jobs", {"config": "nope"})
        assert err.value.code == 404

        with pytest.raises(urllib.error.HTTPError) as err:
            _request("POST", base + "/api/jobs",
                     {"intent": _valid_intent("x"), "device": "tpu"})
        assert err.value.code == 400
    finally:
        DashboardHandler.queue = None


def test_http_jobs_submit_busy(server):
    """提交（忙）：只排队——条目 queued；忙时「立即启动」被拒绝。"""
    base = server["base"]
    from src.queue import TrainingQueue
    q = TrainingQueue(server["console_dir"] / "queue2.json")
    q.configure(active_getter=lambda: [{"name": "ext", "pid": 1, "started_at": 0}],
                launcher=lambda item: server["runs_dir"] / "q-run",
                status_getter=lambda name: "running",
                waiter_factory=lambda pid, started_at: _BlockWaiter())
    DashboardHandler.queue = q
    try:
        res = json.loads(_request("POST", base + "/api/jobs",
                                  {"intent": _valid_intent("t")}).read())
        assert res["item"]["status"] == "queued"
        assert res["item"].get("run") is None

        # 旧「立即启动」端点已删除（拖拽排序取代）——路径不存在
        with pytest.raises(urllib.error.HTTPError) as err:
            _request("POST", base + f"/api/queue/{res['item']['id']}/start")
        assert err.value.code == 404
    finally:
        DashboardHandler.queue = None


def test_http_jobs_bad_intent(server):
    # 真 start_training：derive 阶段失败（校验在最前，不会启动进程）
    base = server["base"]
    with pytest.raises(urllib.error.HTTPError) as err:
        _request("POST", base + "/api/jobs", {"intent": {"name": "x"}})
    assert err.value.code == 400


def test_http_stop_and_force(server):
    base = server["base"]
    _make_run(server["runs_dir"], "live-run")             # 新鲜 → running

    res = json.loads(_request("POST", base + "/api/run/live-run/stop").read())
    assert res["ok"] is True and res["mode"] == "graceful"
    assert (server["runs_dir"] / "live-run" / "stop.flag").is_file()

    with pytest.raises(urllib.error.HTTPError) as err:
        _request("POST", base + "/api/run/live-run/stop", {"force": True})
    assert err.value.code == 409                        # pid 不存在 → 拒绝

    with pytest.raises(urllib.error.HTTPError) as err:
        _request("POST", base + "/api/run/not-exist/stop")
    assert err.value.code == 404


def test_http_rerun_requires_intent(server):
    base = server["base"]
    with pytest.raises(urllib.error.HTTPError) as err:
        _request("POST", base + "/api/run/a-run/rerun")
    assert err.value.code == 400                        # 无 intent.json


def test_http_rerun_submit(server):
    """重跑走统一提交路径：空闲 → 立即启动；忙 → 排队。"""
    base = server["base"]
    d = _make_run(server["runs_dir"], "old-run", exit_reason="done")
    (d / "intent.json").write_text(json.dumps(_valid_intent("old-run")),
                                    encoding="utf-8")
    from src.queue import TrainingQueue

    q = TrainingQueue(server["console_dir"] / "queue3.json")
    q.configure(active_getter=lambda: [],
                launcher=lambda item: server["runs_dir"] / "q-run",
                status_getter=lambda name: "running",
                waiter_factory=lambda pid, started_at: _BlockWaiter())
    DashboardHandler.queue = q
    try:
        res = json.loads(_request("POST", base + "/api/run/old-run/rerun").read())
        assert res["item"]["status"] == "running"
        assert res["item"]["kind"] == "train"
        assert res["item"]["intent"]["name"] == "old-run"
    finally:
        DashboardHandler.queue = None

    q2 = TrainingQueue(server["console_dir"] / "queue4.json")
    q2.configure(active_getter=lambda: [{"name": "ext", "pid": 1, "started_at": 0}],
                 launcher=lambda item: server["runs_dir"] / "q-run",
                 status_getter=lambda name: "running",
                 waiter_factory=lambda pid, started_at: _BlockWaiter())
    DashboardHandler.queue = q2
    try:
        res = json.loads(_request("POST", base + "/api/run/old-run/rerun").read())
        assert res["item"]["status"] == "queued"
    finally:
        DashboardHandler.queue = None


def test_http_resume_candidates(server):
    """可续训列表：有检查点且未跑满才出现。"""
    base = server["base"]
    d = _make_run(server["runs_dir"], "ck-run", exit_reason="stopped")
    ck = d / "checkpoints"
    ck.mkdir()
    (ck / "step_000002.pt").write_bytes(b"a" * 100)
    intent = _valid_intent("ck-run")
    (d / "intent.json").write_text(json.dumps(intent), encoding="utf-8")

    res = json.loads(_request("GET", base + "/api/resume-candidates").read())
    item = next((i for i in res["items"] if i["name"] == "ck-run"), None)
    assert item is not None
    assert item["last_step"] == 2 and item["total_steps"] == 4

    # 跑满的不出现
    (ck / "step_000004.pt").write_bytes(b"b" * 100)
    res2 = json.loads(_request("GET", base + "/api/resume-candidates").read())
    assert "ck-run" not in [i["name"] for i in res2["items"]]


def test_http_delete(server):
    base = server["base"]
    _make_run(server["runs_dir"], "live-run")
    with pytest.raises(urllib.error.HTTPError) as err:
        _request("DELETE", base + "/api/run/live-run")
    assert err.value.code == 409                        # 运行中拒绝

    res = json.loads(_request("DELETE", base + "/api/run/a-run").read())
    assert res["ok"] is True
    assert not (server["runs_dir"] / "a-run").exists()

    with pytest.raises(urllib.error.HTTPError) as err:
        _request("DELETE", base + "/api/run/a-run")
    assert err.value.code == 404


# ---------------------------------------------------------------------------
# 数据域（期 A）
# ---------------------------------------------------------------------------

def test_http_data_domain(server):
    base = server["base"]
    overview = json.loads(_request("GET", base + "/api/overview").read())
    for key in ("jobs", "sources", "derived", "tokenizers", "disk", "stages", "runs"):
        assert key in overview

    derived = json.loads(_request("GET", base + "/api/derived").read())
    assert [d["name"] for d in derived] == ["prod-a"]
    assert derived[0]["tokens"] == 7

    toks = json.loads(_request("GET", base + "/api/tokenizers").read())
    assert toks[0]["name"] == "tiny"
    assert toks[0]["fingerprint"].startswith("bpe-3-")

    detail = json.loads(_request("GET", base + "/api/derived/prod-a").read())
    assert detail["files"][0]["tokens"] == 7

    jobs = json.loads(_request("GET", base + "/api/jobs").read())
    assert isinstance(jobs, list)

    act = json.loads(_request("GET", base + "/api/activity").read())
    assert "jobs" in act

    with pytest.raises(urllib.error.HTTPError) as err:
        _request("GET", base + "/api/derived/not-exist")
    assert err.value.code == 404


def test_http_sources_crud(server, tmp_path):
    base = server["base"]
    src = tmp_path / "corpus"
    src.mkdir()
    (src / "a.jsonl").write_text("{}\n", encoding="utf-8")

    res = json.loads(_request("POST", base + "/api/sources",
                              {"name": "demo", "path": str(src)}).read())
    assert res["ok"] is True
    sources = json.loads(_request("GET", base + "/api/sources").read())
    assert sources[0]["name"] == "demo" and sources[0]["n_files"] == 1

    with pytest.raises(urllib.error.HTTPError) as err:
        _request("POST", base + "/api/sources", {"name": "demo", "path": str(tmp_path)})
    assert err.value.code == 400

    res = json.loads(_request("DELETE", base + "/api/sources/demo").read())
    assert res["ok"] is True
    with pytest.raises(urllib.error.HTTPError) as err:
        _request("DELETE", base + "/api/sources/demo")
    assert err.value.code == 404


def test_http_files(server, monkeypatch):
    base = server["base"]
    _make_run(server["runs_dir"], "f-run")

    res = json.loads(_request("GET", base + "/api/files?domain=runs&name=f-run").read())
    names = [e["name"] for e in res["entries"]]
    assert "metrics.jsonl" in names
    assert res["path"]

    with pytest.raises(urllib.error.HTTPError) as err:
        _request("GET", base + "/api/files?domain=evil&name=x")
    assert err.value.code == 400
    with pytest.raises(urllib.error.HTTPError) as err:
        _request("GET", base + "/api/files?domain=runs&name=nope")
    assert err.value.code == 404

    # 删除文件（runs 域）
    (server["runs_dir"] / "f-run" / "tmp.txt").write_text("x", encoding="utf-8")
    res2 = json.loads(_request("POST", base + "/api/files/delete",
                               {"domain": "runs", "name": "f-run",
                                "path": "tmp.txt"}).read())
    assert res2["ok"]
    assert not (server["runs_dir"] / "f-run" / "tmp.txt").exists()

    # 目录删除拒绝
    with pytest.raises(urllib.error.HTTPError) as err:
        _request("POST", base + "/api/files/delete",
                 {"domain": "runs", "name": "f-run", "path": "samples"})
    assert err.value.code == 400

    # 打开：monkeypatch 防真实 explorer
    opened = []
    import src.files as files_mod
    monkeypatch.setattr(files_mod, "open_in_explorer", lambda p: opened.append(p))
    res3 = json.loads(_request("POST", base + "/api/files/open",
                               {"domain": "runs", "name": "f-run"}).read())
    assert res3["ok"] and str(opened[-1]).endswith("f-run")


def test_http_delete_tokenizer(server):
    base = server["base"]
    tok_dir = server["tokenizer_dir"] / "temp-tok"
    tok_dir.mkdir()
    (tok_dir / "tokenizer.json").write_text("{}", encoding="utf-8")

    res = json.loads(_request("DELETE", base + "/api/tokenizers/temp-tok").read())
    assert res["ok"]
    assert not tok_dir.exists()

    with pytest.raises(urllib.error.HTTPError) as err:
        _request("DELETE", base + "/api/tokenizers/nope")
    assert err.value.code == 404


def test_http_queue(server):
    base = server["base"]
    from src.queue import TrainingQueue
    q = TrainingQueue(server["console_dir"] / "queue.json")
    q.configure(active_getter=lambda: [],
                launcher=lambda item: server["runs_dir"] / "q-run",
                status_getter=lambda name: "running",
                waiter_factory=lambda pid, started_at: _BlockWaiter())
    DashboardHandler.queue = q
    try:
        # 提交（空闲）→ 立即启动；条目进入队列视图
        res = json.loads(_request("POST", base + "/api/jobs",
                                  {"intent": _valid_intent("q1")}).read())
        assert res["item"]["status"] == "running"
        item_id = res["item"]["id"]

        lst = json.loads(_request("GET", base + "/api/queue").read())
        assert len(lst["items"]) == 1 and lst["busy"] is False

        # 手动添加两个等待条目 + 重排 API
        extra = q.add(kind="train", name="q2", intent=_valid_intent("q2"))
        q3 = q.add(kind="train", name="q3", intent=_valid_intent("q3"))
        rr = json.loads(_request("POST", base + "/api/queue/reorder",
                                 {"ids": [q3["id"], extra["id"]]}).read())
        assert rr["ok"] is True
        queued = [i["name"] for i in q.load() if i["status"] == "queued"]
        assert queued == ["q3", "q2"]

        # 空 ids → 400；集合不匹配 → 409
        with pytest.raises(urllib.error.HTTPError) as err:
            _request("POST", base + "/api/queue/reorder", {"ids": []})
        assert err.value.code == 400
        with pytest.raises(urllib.error.HTTPError) as err:
            _request("POST", base + "/api/queue/reorder", {"ids": ["ghost"]})
        assert err.value.code == 409

        # 有 running 条目 → 泵不启动新队头
        pump = json.loads(_request("POST", base + "/api/queue/pump").read())
        assert pump["launched"] is None

        rm = json.loads(_request("POST", base + f"/api/queue/{item_id}/remove").read())
        assert rm["ok"]
        with pytest.raises(urllib.error.HTTPError) as err:
            _request("POST", base + "/api/queue/nope/remove")
        assert err.value.code == 404
    finally:
        DashboardHandler.queue = None


def test_http_derived_verify(server):
    base = server["base"]
    res = json.loads(_request("POST", base + "/api/derived/prod-a/verify").read())
    assert res["files"] == 1
    assert res["tokens"] == 7          # fixture: np.zeros(7, dtype=uint16)
    assert res["issues"] == []
    assert res["decode_preview"]       # 无 job.json 时为说明文本

    with pytest.raises(urllib.error.HTTPError) as err:
        _request("POST", base + "/api/derived/nope/verify")
    assert err.value.code == 404


def test_http_monitor(server):
    base = server["base"]
    res = json.loads(_request("GET", base + "/api/monitor").read())
    assert "cpu" in res
    assert isinstance(res["memory"], dict)
    assert isinstance(res["tasks"], list)
    assert "domains" in res["disk"]
    assert "drives" in res["disk"]


def test_http_compare(server):
    base = server["base"]
    runs_dir = server["runs_dir"]
    _make_run(runs_dir, "b-run", exit_reason="done")
    (runs_dir / "a-run" / "stdout.log").write_text(
        "[00:00:00] 配置 x | 设备 cpu\n[00:00:00] 模型参数 1,234,567（推导基准 1）\n",
        encoding="utf-8")

    res = json.loads(_request("GET", base + "/api/compare?runs=a-run,b-run").read())
    assert [r["name"] for r in res["runs"]] == ["a-run", "b-run"]
    assert res["runs"][0]["summary"]["params"] == 1234567
    assert [s["name"] for s in res["series"]["loss"]] == ["a-run", "b-run"]
    assert res["series"]["loss"][0]["points"]
    assert isinstance(res["diff"], list)

    with pytest.raises(urllib.error.HTTPError) as err:
        _request("GET", base + "/api/compare?runs=a-run,nope")
    assert err.value.code == 404
    with pytest.raises(urllib.error.HTTPError) as err:
        _request("GET", base + "/api/compare")
    assert err.value.code == 400


def test_http_checkpoints_resume_sample(server, monkeypatch):
    base = server["base"]
    d = _make_run(server["runs_dir"], "ck-run", exit_reason="stopped")
    ck = d / "checkpoints"
    ck.mkdir()
    (ck / "step_000002.pt").write_bytes(b"a" * 100)
    (ck / "step_000004.pt").write_bytes(b"b" * 100)

    ckpts = json.loads(_request("GET", base + "/api/run/ck-run/checkpoints").read())
    assert [c["name"] for c in ckpts] == ["step_000002.pt", "step_000004.pt"]
    assert ckpts[-1]["step"] == 4

    calls = []
    monkeypatch.setattr(jobs_mod, "start_resume",
                        lambda run_dir, **kw: calls.append(("resume", Path(run_dir))))
    monkeypatch.setattr(jobs_mod, "start_sample",
                        lambda run_dir, **kw: calls.append(
                            ("sample", Path(run_dir), kw.get("eval"))))

    from src.queue import TrainingQueue
    q = TrainingQueue(server["console_dir"] / "queue.json")
    q.configure(active_getter=lambda: [],
                launcher=lambda item: jobs_mod.start_resume(
                    server["runs_dir"] / item["run"]) or server["runs_dir"] / item["run"],
                status_getter=lambda name: "running",
                waiter_factory=lambda pid, started_at: _BlockWaiter())
    DashboardHandler.queue = q
    try:
        # 续训提交 → 队列启动（launcher 调 start_resume）
        res = json.loads(_request("POST", base + "/api/run/ck-run/resume").read())
        assert res["item"]["status"] == "running"
        assert res["item"]["kind"] == "resume"
        assert calls[-1][0] == "resume"

        # 重复提交 → 该 run 的续训任务已在队列中 → 409
        with pytest.raises(urllib.error.HTTPError) as err:
            _request("POST", base + "/api/run/ck-run/resume")
        assert err.value.code == 409

        # 清队列（模拟消化）后继续验证其余检查点端点
        for it in q.load():
            q.remove(it["id"])

        res2 = json.loads(_request("POST", base + "/api/run/ck-run/sample",
                                   {"eval": True}).read())
        assert res2["eval"] is True and calls[-1][0] == "sample"

        # 删除检查点 + 非法文件名拒绝
        res3 = json.loads(_request(
            "DELETE", base + "/api/run/ck-run/checkpoints/step_000002.pt").read())
        assert res3["ok"]
        assert not (ck / "step_000002.pt").exists()
        with pytest.raises(urllib.error.HTTPError) as err:
            _request("DELETE", base + "/api/run/ck-run/checkpoints/evil.exe")
        assert err.value.code == 400

        # 已跑满（intent num_steps=4，最新检查点 step=4）→ 409
        intent = _valid_intent("ck-run")
        (d / "intent.json").write_text(json.dumps(intent), encoding="utf-8")
        with pytest.raises(urllib.error.HTTPError) as err:
            _request("POST", base + "/api/run/ck-run/resume")
        assert err.value.code == 409

        # 计划延长（intent total 512 → 1024，num_steps 4 → 8）→ 放行
        intent["train"]["total_tokens"] = 1024
        (d / "intent.json").write_text(json.dumps(intent), encoding="utf-8")
        res4 = json.loads(_request("POST", base + "/api/run/ck-run/resume").read())
        assert res4["item"]["status"] == "running"
    finally:
        DashboardHandler.queue = None


def test_http_resume_while_running_conflict(server, monkeypatch):
    """运行中的 run 拒绝续训（存活判定经 job.json pid——测试 mock 为存活）。"""
    base = server["base"]
    _make_run(server["runs_dir"], "live", exit_reason="stopped")
    (server["runs_dir"] / "live" / "checkpoints").mkdir()
    (server["runs_dir"] / "live" / "checkpoints" / "step_000001.pt").write_bytes(b"x")

    monkeypatch.setattr(jobs_mod, "run_process_alive", lambda run_dir: True)
    with pytest.raises(urllib.error.HTTPError) as err:
        _request("POST", base + "/api/run/live/resume")
    assert err.value.code == 409


def test_http_encode_start_and_stop(server, monkeypatch, tmp_path):
    base = server["base"]
    calls = []

    def fake_start(**kw):
        calls.append(kw)
        return Path(kw["out_dir"])

    monkeypatch.setattr(jobs_mod, "start_encode", fake_start)

    src = tmp_path / "corpus"
    src.mkdir()
    (src / "a.jsonl").write_text("{}\n", encoding="utf-8")
    _request("POST", base + "/api/sources", {"name": "demo", "path": str(src)})

    res = json.loads(_request("POST", base + "/api/encode",
                              {"source": "demo", "tokenizer": "tiny"}).read())
    assert res["out"].startswith("demo-")
    assert calls[-1]["limit"] is None

    # 全参数透传（pin / segment_chars / overwrite）
    res2 = json.loads(_request("POST", base + "/api/encode",
                               {"source": "demo", "tokenizer": "tiny", "pin": True,
                                "segment_chars": 2000000, "overwrite": True}).read())
    assert res2["out"].startswith("demo-")
    assert calls[-1]["pin"] is True
    assert calls[-1]["segment_chars"] == 2000000
    assert calls[-1]["overwrite"] is True

    # segment_chars 低于下限 → 400
    with pytest.raises(urllib.error.HTTPError) as err:
        _request("POST", base + "/api/encode",
                 {"source": "demo", "tokenizer": "tiny", "segment_chars": 100})
    assert err.value.code == 400

    with pytest.raises(urllib.error.HTTPError) as err:
        _request("POST", base + "/api/encode", {"source": "nope", "tokenizer": "tiny"})
    assert err.value.code == 404
    with pytest.raises(urllib.error.HTTPError) as err:
        _request("POST", base + "/api/encode", {"source": "demo", "tokenizer": "nope"})
    assert err.value.code == 404

    # stop：job.json 指向不存在的进程 → 409
    d = server["data_dir"] / "derived" / "prod-a"
    (d / "job.json").write_text(json.dumps({"pid": 99999999, "started_at": time.time()}),
                                 encoding="utf-8")
    with pytest.raises(urllib.error.HTTPError) as err:
        _request("POST", base + "/api/derived/prod-a/stop")
    assert err.value.code == 409


def test_http_derived_delete(server):
    base = server["base"]
    res = json.loads(_request("DELETE", base + "/api/derived/prod-a").read())
    assert res["ok"] is True
    assert not (server["data_dir"] / "derived" / "prod-a").exists()
    with pytest.raises(urllib.error.HTTPError) as err:
        _request("DELETE", base + "/api/derived/prod-a")
    assert err.value.code == 404


def test_http_derived_delete_running_rejected(server):
    """运行中的产物（pid 存活）拒绝删除。"""
    base = server["base"]
    d = server["data_dir"] / "derived" / "prod-a"
    (d / "job.json").write_text(json.dumps(
        {"pid": os.getpid(), "started_at": time.time()}), encoding="utf-8")
    with pytest.raises(urllib.error.HTTPError) as err:
        _request("DELETE", base + "/api/derived/prod-a")
    assert err.value.code == 409


def test_http_generate_ok(server, monkeypatch):
    """试跑端点：子进程成功 → 返回解析后的生成结果；命令含全部参数。"""
    import subprocess

    calls = {}

    def fake_run(cmd, **kw):
        calls["cmd"] = cmd
        payload = {"prompt": "你好", "output": "你好世界", "output_tokens": 4,
                   "elapsed_s": 0.5, "checkpoint": "step_000005.pt", "step": 5}
        return subprocess.CompletedProcess(
            args=cmd, returncode=0,
            stdout="junk line\n" + json.dumps(payload, ensure_ascii=False) + "\n",
            stderr="")

    monkeypatch.setattr(subprocess, "run", fake_run)
    res = json.loads(_request("POST", server["base"] + "/api/run/a-run/generate",
                              {"prompt": "你好", "max_new_tokens": 4}).read())
    assert res["ok"] is True and res["output"] == "你好世界"
    assert res["step"] == 5
    cmd = calls["cmd"]
    assert "src.generate" in cmd and "--prompt" in cmd and "你好" in cmd


def test_http_generate_stream(server, monkeypatch):
    """流式端点：把子进程的 NDJSON 事件行原样转发。"""
    import io
    import subprocess

    class FakeProc:
        def __init__(self, lines):
            self.stdout = io.StringIO("".join(ln + "\n" for ln in lines))
            self.stderr = io.StringIO("")

        def wait(self, timeout=None):
            return 0

    lines = [
        '{"event":"start","checkpoint":"step_000005.pt","step":5}',
        '{"event":"token","text":"你"}',
        '{"event":"done","output_tokens":1,"elapsed_s":0.1,'
        '"checkpoint":"step_000005.pt","step":5,"output":"你好"}',
    ]
    captured = {}

    def fake_popen(cmd, **kw):
        captured["cmd"] = cmd
        return FakeProc(lines)

    monkeypatch.setattr(subprocess, "Popen", fake_popen)
    resp = _request("POST", server["base"] + "/api/run/a-run/generate_stream",
                    {"prompt": "hi", "max_new_tokens": 1})
    body = resp.read().decode("utf-8")
    events = [json.loads(ln) for ln in body.strip().splitlines() if ln.strip()]
    assert [e["event"] for e in events] == ["start", "token", "done"]
    assert events[-1]["output"] == "你好"
    assert "--stream" in captured["cmd"]


def test_http_generate_stream_process_failure(server, monkeypatch):
    """子进程中途失败（rc != 0）：以 error 事件收尾。"""
    import io
    import subprocess

    class FakeProcFail:
        def __init__(self):
            self.stdout = io.StringIO('{"event":"start","checkpoint":"c","step":1}\n')
            self.stderr = io.StringIO("boom\n")

        def wait(self, timeout=None):
            return 1

    monkeypatch.setattr(subprocess, "Popen", lambda cmd, **kw: FakeProcFail())
    resp = _request("POST", server["base"] + "/api/run/a-run/generate_stream",
                    {"prompt": "hi"})
    body = resp.read().decode("utf-8")
    events = [json.loads(ln) for ln in body.strip().splitlines() if ln.strip()]
    assert events[0]["event"] == "start"
    assert events[-1]["event"] == "error"
    assert "boom" in events[-1]["message"]


def test_http_generate_validation(server, monkeypatch):
    """试跑端点：参数非法 / run 不存在 / 子进程失败 的拒绝路径。"""
    import subprocess

    base = server["base"]
    with pytest.raises(urllib.error.HTTPError) as err:
        _request("POST", base + "/api/run/a-run/generate", {"prompt": ""})
    assert err.value.code == 400
    with pytest.raises(urllib.error.HTTPError) as err:
        _request("POST", base + "/api/run/a-run/generate",
                 {"prompt": "hi", "max_new_tokens": 0})
    assert err.value.code == 400
    with pytest.raises(urllib.error.HTTPError) as err:
        _request("POST", base + "/api/run/a-run/generate",
                 {"prompt": "hi", "top_k": 0})
    assert err.value.code == 400
    with pytest.raises(urllib.error.HTTPError) as err:
        _request("POST", base + "/api/run/not-exist/generate", {"prompt": "hi"})
    assert err.value.code == 404

    def fake_fail(cmd, **kw):
        return subprocess.CompletedProcess(args=cmd, returncode=1,
                                           stdout="", stderr="boom")

    monkeypatch.setattr(subprocess, "run", fake_fail)
    with pytest.raises(urllib.error.HTTPError) as err:
        _request("POST", base + "/api/run/a-run/generate", {"prompt": "hi"})
    assert err.value.code == 500


def _read_sse_frame(stream, max_lines=500):
    """从 SSE 流读一条完整帧：返回 (event, data)。"""
    event = None
    data = None
    for _ in range(max_lines):
        line = stream.readline()
        if not line:
            raise AssertionError("SSE 流已关闭")
        text = line.decode("utf-8").rstrip("\r\n")
        if text.startswith("event: "):
            event = text[7:]
        elif text.startswith("data: "):
            data = json.loads(text[6:])
        elif text == "" and event is not None:
            return event, data
    raise AssertionError("未读到完整 SSE 帧")


def test_http_stream_sse(server):
    """推送流：连接收到快照消息（编号）；域变化后收到 update 消息。"""
    import src.dashboard as dash
    from src.stream import StreamHub

    box = {"v": 0}
    hub = StreamHub(assemblers=[(0.05, lambda: {"demo": {"v": box["v"]}})],
                    tick=0.05, heartbeat=5.0,
                    read_jsonl_range=dash.read_jsonl_range,
                    read_head=dash._read_head,
                    read_log_tail=dash.read_log_tail,
                    read_json=dash._read_json,
                    resolve_run=lambda name: None,
                    assemble_low=lambda run_dir: {},
                    running_runs=lambda: {},
                    read_sample_text=lambda run_dir, fname: None)
    hub.start()
    hub.wake()
    time.sleep(0.25)                     # 等组装器跑到一轮（快照里带 demo 域）
    dash.DashboardHandler.hub = hub
    try:
        stream = urllib.request.urlopen(
            server["base"] + "/api/stream?client=test-1&last=0", timeout=5)
        try:
            event, data = _read_sse_frame(stream)
            assert event == "snapshot"
            assert data["id"] == 1
            assert data["domains"]["demo"] == {"v": 0}
            box["v"] = 1
            deadline = time.time() + 5
            while time.time() < deadline:
                event, data = _read_sse_frame(stream)
                if event == "update" and data.get("data", {}).get("v") == 1:
                    assert data["domain"] == "demo"
                    assert data["id"] == 2
                    break
            else:
                raise AssertionError("未收到 v=1 的 update 帧")
        finally:
            stream.close()
    finally:
        hub.stop()
        dash.DashboardHandler.hub = None


def test_http_stream_sse_gzip(server):
    """SSE + gzip：统一编码管线覆盖帧流（帧级实时；解压后帧可解析）。"""
    import zlib
    import src.dashboard as dash
    from src.stream import StreamHub

    hub = StreamHub(assemblers=[],
                    tick=0.05, heartbeat=0.2,
                    read_jsonl_range=dash.read_jsonl_range,
                    read_head=dash._read_head,
                    read_log_tail=dash.read_log_tail,
                    read_json=dash._read_json,
                    resolve_run=lambda name: None,
                    assemble_low=lambda run_dir: {},
                    running_runs=lambda: {},
                    read_sample_text=lambda run_dir, fname: None)
    hub.start()
    dash.DashboardHandler.hub = hub
    try:
        req = urllib.request.Request(
            server["base"] + "/api/stream?client=gz-1&last=0",
            headers={"Accept-Encoding": "gzip"})
        stream = urllib.request.urlopen(req, timeout=5)
        try:
            assert stream.headers.get("Content-Encoding") == "gzip"
            dec = zlib.decompressobj(16 + 15)
            buf = b""
            got = None
            deadline = time.time() + 5
            while time.time() < deadline and got is None:
                chunk = stream.read1(4096)
                if not chunk:
                    break
                buf += dec.decompress(chunk)
                while b"\n\n" in buf:
                    block, _, buf = buf.partition(b"\n\n")
                    ev = None
                    data = None
                    for line in block.decode("utf-8").split("\n"):
                        if line.startswith("event: "):
                            ev = line[7:]
                        elif line.startswith("data: "):
                            data = json.loads(line[6:])
                    if ev == "snapshot":
                        got = data
                        break
            assert got is not None, "gzip 流中未收到 snapshot 帧"
            assert got["id"] == 1
        finally:
            stream.close()
    finally:
        hub.stop()
        dash.DashboardHandler.hub = None


def test_http_stream_unavailable(server):
    """未装配推送中枢时：显式 503（不静默）。"""
    DashboardHandler.hub = None
    with pytest.raises(urllib.error.HTTPError) as err:
        _request("GET", server["base"] + "/api/stream")
    assert err.value.code == 503


def test_serve_wiring(tmp_path, monkeypatch):
    """serve() 装配路径完整跑通（httpd / 队列以假对象替换——不起网络、不碰真队列）。"""
    import src.dashboard as dash

    class FakeHTTPD:
        daemon_threads = False

        def __init__(self, addr, handler):
            self.server_address = addr

        def serve_forever(self):
            pass                     # 立即返回：只走装配与收尾路径

        def server_close(self):
            pass

    class FakeQueue:
        def __init__(self, path):
            self.path = path

        def configure(self, **kw):
            pass

        def start(self):
            pass

        def stop(self):
            pass

        def load(self):
            return []

        def pump_once(self):
            return None

    monkeypatch.setattr(dash, "ThreadingHTTPServer", FakeHTTPD)
    monkeypatch.setattr(dash, "TrainingQueue", FakeQueue)
    monkeypatch.setattr(dash, "_port_in_use", lambda port: False)

    runs = tmp_path / "runs"
    runs.mkdir()
    configs = tmp_path / "configs"
    configs.mkdir()
    DashboardHandler.data_dir = tmp_path / "data"
    DashboardHandler.tokenizer_dir = tmp_path / "tokenizer"
    DashboardHandler.console_dir = tmp_path / "console"
    try:
        dash.serve(runs, configs, port=45999)
        assert dash.DashboardHandler.hub is not None
    finally:
        hub = dash.DashboardHandler.hub
        if hub is not None:
            hub.stop()
        dash.DashboardHandler.hub = None


def test_http_tokenizer_inspect(server):
    """词表试切 API：正常试切、空文本、边界校验与 404。"""
    from src.bpe import BPETokenizer

    base = server["base"]
    tok = BPETokenizer.train(["你好世界 hello world 12345 " * 20], vocab_size=290)
    tok.save(server["tokenizer_dir"] / "mini-bpe")

    res = json.loads(_request(
        "POST", base + "/api/tokenizers/mini-bpe/inspect",
        {"text": "你好世界 12345", "dropout": 0.0},
    ).read())
    assert res["name"] == "mini-bpe"
    assert res["vocab_size"] == tok.vocab_size
    assert res["is_superbpe"] is False
    assert res["superbpe_transition"] == 0
    assert res["n_special"] == 1
    assert res["roundtrip_ok"] is True
    assert res["bytes"] == len("你好世界 12345".encode("utf-8"))
    assert res["n_tokens"] == len(res["tokens"])
    assert res["bytes_per_token"] > 0
    assert all({"id", "text", "hex", "n_bytes", "kind"} <= set(t) for t in res["tokens"])

    # 空文本允许
    empty = json.loads(_request(
        "POST", base + "/api/tokenizers/mini-bpe/inspect", {"text": ""},
    ).read())
    assert empty["n_tokens"] == 0 and empty["roundtrip_ok"] is True

    # 超长文本 / dropout 越界 → 400
    with pytest.raises(urllib.error.HTTPError) as err:
        _request("POST", base + "/api/tokenizers/mini-bpe/inspect", {"text": "a" * 9000})
    assert err.value.code == 400
    with pytest.raises(urllib.error.HTTPError) as err:
        _request("POST", base + "/api/tokenizers/mini-bpe/inspect",
                 {"text": "hi", "dropout": 0.8})
    assert err.value.code == 400
    with pytest.raises(urllib.error.HTTPError) as err:
        _request("POST", base + "/api/tokenizers/nope/inspect", {"text": "hi"})
    assert err.value.code == 404


def test_http_source_preview(server, tmp_path):
    """数据源分桶统计 + 原文抽样预览端点。"""
    base = server["base"]
    src = tmp_path / "omni_src"
    (src / "zh_a").mkdir(parents=True)
    (src / "en_b").mkdir(parents=True)
    (src / "zh_a" / "d1.jsonl").write_text(
        json.dumps({"text": "中文预览正文" * 80}, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    (src / "en_b" / "d2.jsonl").write_text(
        json.dumps({"text": "English preview document body"}) + "\n",
        encoding="utf-8",
    )
    _request("POST", base + "/api/sources", {"name": "omni", "path": str(src)})

    sources = json.loads(_request("GET", base + "/api/sources").read())
    item = next(s for s in sources if s["name"] == "omni")
    assert item["formats"]["jsonl"] == 2
    assert len(item["buckets"]) == 2

    pv = json.loads(_request("GET", base + "/api/sources/omni/preview?limit=2").read())
    assert pv["name"] == "omni"
    assert len(pv["buckets"]) == 2
    assert len(pv["samples"]) == 2
    assert all(len(s["text"]) <= 360 for s in pv["samples"])

    pv_b = json.loads(_request("GET", base + "/api/sources/omni/preview?limit=3&bucket=en_b").read())
    assert len(pv_b["samples"]) == 1
    assert pv_b["samples"][0]["bucket"] == "en_b"
    assert "English preview" in pv_b["samples"][0]["text"]

    with pytest.raises(urllib.error.HTTPError) as err:
        _request("GET", base + "/api/sources/omni/preview?limit=abc")
    assert err.value.code == 400
    with pytest.raises(urllib.error.HTTPError) as err:
        _request("GET", base + "/api/sources/omni/preview?bucket=no-such")
    assert err.value.code == 404
    with pytest.raises(urllib.error.HTTPError) as err:
        _request("GET", base + "/api/sources/nope/preview")
    assert err.value.code == 404


def test_http_tok_train_superbpe_and_alias(server, monkeypatch, tmp_path):
    """POST /api/tok_train 与 /api/jobs/tok_train 均支持多路径 + SuperBPE 参数透传。"""
    base = server["base"]
    calls = []

    def fake_start(**kw):
        calls.append(kw)
        return Path(kw["out_dir"])

    monkeypatch.setattr(jobs_mod, "start_tok_train", fake_start)

    c1 = tmp_path / "c1"
    c2 = tmp_path / "c2"
    c1.mkdir()
    c2.mkdir()

    # 单路径旧格式（/api/tok_train）
    res1 = json.loads(_request("POST", base + "/api/tok_train", {
        "name": "classic-32k", "corpus": str(c1), "vocab_size": 32768,
    }).read())
    assert res1["name"] == "classic-32k"
    assert calls[-1]["corpus"] == c1
    assert calls[-1]["superbpe_transition"] == 0
    assert calls[-1]["num_special"] == 1

    # 多路径 + SuperBPE 新格式（/api/jobs/tok_train）
    res2 = json.loads(_request("POST", base + "/api/jobs/tok_train", {
        "name": "superbpe-64k",
        "corpus": [str(c1), str(c2)],
        "vocab_size": 65536,
        "max_chars": 80_000_000,
        "superbpe_transition": 57344,
        "num_special": 256,
    }).read())
    assert res2["name"] == "superbpe-64k"
    assert calls[-1]["corpus"] == [c1, c2]
    assert calls[-1]["vocab_size"] == 65536
    assert calls[-1]["superbpe_transition"] == 57344
    assert calls[-1]["num_special"] == 256

    # 空列表 → 400
    with pytest.raises(urllib.error.HTTPError) as err:
        _request("POST", base + "/api/jobs/tok_train",
                 {"name": "bad", "corpus": []})
    assert err.value.code == 400


def test_http_tokenizers_live_running(server):
    """GET /api/tokenizers 与 /api/overview 返回训练中的实时词表条目。"""
    base = server["base"]
    live = server["tokenizer_dir"] / "superbpe-live"
    live.mkdir()
    (live / "progress.json").write_text(json.dumps({
        "status": "stage2",
        "stage": "stage2",
        "stage_label": "阶段 2 · 跨词 SuperBPE",
        "merges_done": 58000,
        "total_merges": 65024,
        "stage1_merges": 57088,
        "stage2_merges": 7936,
        "vocab_size": 65536,
    }, ensure_ascii=False), encoding="utf-8")

    toks = {t["name"]: t for t in json.loads(_request("GET", base + "/api/tokenizers").read())}
    assert toks["superbpe-live"]["status"] == "running"
    assert toks["superbpe-live"]["progress"]["merges_done"] == 58000
    assert toks["tiny"]["status"] == "ready"

    ov = json.loads(_request("GET", base + "/api/overview").read())
    bpe_stage = next(s for s in ov["stages"] if s["key"] == "bpe")
    assert bpe_stage["status"] == "running"


# ---------------------------------------------------------------------------
# 回归单测：GPU 浮点温度与路径兜底 / 试跑子进程清理与路径白名单 / Metrics LRU 缓存
# ---------------------------------------------------------------------------

def test_gpu_status_float_values_and_path_fallback(tmp_path, monkeypatch):
    """Windows nvidia-smi 返回浮点温度（如 39.41）与 PATH 缺失时路径探测兜底。"""
    import shutil as shutil_mod
    import subprocess
    import src.dashboard as dash

    monkeypatch.setitem(dash._GPU_CACHE, "t", 0.0)
    monkeypatch.setitem(dash._GPU_CACHE, "data", None)

    fake_exe = tmp_path / "nvidia-smi.exe"
    fake_exe.write_bytes(b"")
    missing_exe = tmp_path / "missing-nvidia-smi.exe"
    monkeypatch.setattr(shutil_mod, "which", lambda name: None)
    monkeypatch.setattr(dash, "_NVIDIA_SMI_FALLBACKS", (missing_exe, fake_exe))

    seen_cmd = []

    def fake_run(cmd, **kw):
        seen_cmd.append(cmd)
        return subprocess.CompletedProcess(
            args=cmd, returncode=0,
            stdout="NVIDIA GeForce RTX 4060 Ti, 40.4, 2901.6, 8188.0, 39.41\n",
            stderr="",
        )

    monkeypatch.setattr(subprocess, "run", fake_run)
    status = read_gpu_status()
    assert status["available"] is True
    assert len(status["gpus"]) == 1
    assert status["gpus"][0] == {
        "name": "NVIDIA GeForce RTX 4060 Ti",
        "util": 40,
        "mem_used": 2902,
        "mem_total": 8188,
        "temp": 39,
    }
    assert seen_cmd[0][0] == str(fake_exe)

    # 非有限数值（NaN）安全回退 available=False
    dash._GPU_CACHE["t"] = 0.0
    dash._GPU_CACHE["data"] = None
    monkeypatch.setattr(
        subprocess, "run",
        lambda cmd, **kw: subprocess.CompletedProcess(
            args=cmd, returncode=0, stdout="GPU, 10, 100, 1000, nan\n", stderr=""),
    )
    bad = read_gpu_status()
    assert bad == {"available": False, "gpus": []}
    dash._GPU_CACHE["t"] = 0.0
    dash._GPU_CACHE["data"] = None


def test_generate_checkpoint_normalization_and_traversal_block(server, monkeypatch):
    """试跑 checkpoint：裸文件名自动补全 checkpoints/，严格拦截穿越 / 绝对路径 / 盘符。"""
    import subprocess
    from src.dashboard import resolve_generate_checkpoint

    run_dir = server["runs_dir"] / "a-run"
    assert resolve_generate_checkpoint(None, run_dir) is None
    assert resolve_generate_checkpoint("", run_dir) is None
    assert resolve_generate_checkpoint("   ", run_dir) is None
    assert resolve_generate_checkpoint("step_003200.pt", run_dir) == "checkpoints/step_003200.pt"
    assert resolve_generate_checkpoint("checkpoints/step_003200.pt", run_dir) == "checkpoints/step_003200.pt"
    assert resolve_generate_checkpoint(r"checkpoints\step_003200.pt", run_dir) == "checkpoints/step_003200.pt"

    bad_inputs = [
        "../other/step_000001.pt",
        "checkpoints/../intent.json",
        "checkpoints/../../evil.pt",
        "/etc/passwd",
        "/checkpoints/step_000001.pt",
        r"\Windows\System32\cmd.exe",
        r"C:\runs\a-run\checkpoints\step_000001.pt",
        "C:step_000001.pt",
        "D:/step_000001.pt",
        "other/step_000001.pt",
        "checkpoints/sub/step_000001.pt",
        "checkpoints/evil.exe",
        "intent.json",
        "step_000001.pt\x00.txt",
        123,
    ]
    for bad in bad_inputs:
        with pytest.raises(ValueError):
            resolve_generate_checkpoint(bad, run_dir)

    # HTTP 层：裸文件名自动补全；非法路径 400 且不启动子进程
    cmds = []

    def fake_run(cmd, **kw):
        cmds.append(cmd)
        payload = {"prompt": "hi", "output": "hi!", "output_tokens": 1,
                   "elapsed_s": 0.1, "checkpoint": "step_003200.pt", "step": 3200}
        return subprocess.CompletedProcess(
            args=cmd, returncode=0,
            stdout=json.dumps(payload, ensure_ascii=False) + "\n", stderr="")

    monkeypatch.setattr(subprocess, "run", fake_run)
    res = json.loads(_request(
        "POST", server["base"] + "/api/run/a-run/generate",
        {"prompt": "hi", "checkpoint": "step_003200.pt"},
    ).read())
    assert res["ok"] is True
    ck_idx = cmds[-1].index("--checkpoint")
    assert cmds[-1][ck_idx + 1] == "checkpoints/step_003200.pt"

    spawned_before = len(cmds)
    for evil in ("../other/step_1.pt", r"C:\evil.pt", "/abs/step_1.pt", "checkpoints/../x.pt"):
        with pytest.raises(urllib.error.HTTPError) as err:
            _request("POST", server["base"] + "/api/run/a-run/generate",
                     {"prompt": "hi", "checkpoint": evil})
        assert err.value.code == 400
        with pytest.raises(urllib.error.HTTPError) as err2:
            _request("POST", server["base"] + "/api/run/a-run/generate_stream",
                     {"prompt": "hi", "checkpoint": evil})
        assert err2.value.code == 400
    assert len(cmds) == spawned_before


def test_http_generate_stream_disconnect_terminates_and_kills_proc(server, monkeypatch):
    """客户端断连时，finally 必须在释放 busy 之前安全 terminate/kill 并 wait 回收子进程。"""
    import subprocess
    import src.dashboard as dash

    orig_gzip_stream = dash.GzipStream

    def _run_disconnect_case(*, stubborn: bool, exc_cls):
        events_log = []
        done_ev = threading.Event()

        class FakeStreamProc:
            def __init__(self):
                self._alive = True
                self.stderr = io.StringIO("")
                self.stdout = self._gen()

            def _gen(self):
                yield '{"event":"start","checkpoint":"step_1.pt","step":1}\n'
                for i in range(1000):
                    yield f'{{"event":"token","text":"{"x" * 2048}-{i}"}}\n'

            def poll(self):
                return None if self._alive else -15

            def terminate(self):
                events_log.append(("terminate", dash._GENERATE_STATE["busy"]))
                if not stubborn:
                    self._alive = False

            def kill(self):
                events_log.append(("kill", dash._GENERATE_STATE["busy"]))
                self._alive = False

            def wait(self, timeout=None):
                events_log.append(("wait", dash._GENERATE_STATE["busy"]))
                if stubborn and self._alive:
                    raise subprocess.TimeoutExpired(cmd="fake", timeout=timeout or 1.0)
                self._alive = False
                done_ev.set()
                return -9 if stubborn else -15

        proc_holder = []

        def fake_popen(cmd, **kw):
            p = FakeStreamProc()
            proc_holder.append(p)
            return p

        # 强制在写第二帧抛断连异常（确定性无竞态覆盖 BrokenPipeError / ConnectionResetError）
        class DisconnectWriter(orig_gzip_stream):
            def __init__(self, wfile, enabled):
                super().__init__(wfile, enabled)
                self._writes = 0

            def write(self, data: bytes) -> None:
                self._writes += 1
                if self._writes >= 2:
                    raise exc_cls("client disconnected")
                super().write(data)

        monkeypatch.setattr(subprocess, "Popen", fake_popen)
        monkeypatch.setattr(dash, "GzipStream", DisconnectWriter)

        resp = _request("POST", server["base"] + "/api/run/a-run/generate_stream",
                        {"prompt": "hi", "checkpoint": "step_000001.pt"})
        body = resp.read().decode("utf-8")
        assert '"event":"start"' in body
        assert done_ev.wait(timeout=5.0)
        assert _wait_for(lambda: not dash._GENERATE_STATE["busy"], timeout=3.0)
        assert proc_holder and proc_holder[0].poll() is not None
        names = [e[0] for e in events_log]
        assert names[0] == "terminate"
        if stubborn:
            assert "kill" in names
            assert names[-1] == "wait"
        else:
            assert "kill" not in names
            assert names == ["terminate", "wait"]
        # 关键约束：terminate / kill / wait 全部发生在释放 busy 之前
        assert all(busy is True for _, busy in events_log)

    _run_disconnect_case(stubborn=False, exc_cls=BrokenPipeError)
    _run_disconnect_case(stubborn=True, exc_cls=ConnectionResetError)


def test_metrics_lru_cache_hit_invalidation_and_eviction(tmp_path, monkeypatch):
    """metrics LRU 缓存：命中跳过解析、mtime_ns / size 变更精确失效、超容量按 LRU 淘汰。"""
    import src.dashboard as dash

    dash._METRICS_EVENTS_CACHE.clear()
    dash._METRICS_PAYLOAD_CACHE.clear()

    d = _make_run(tmp_path, "cache-run", steps=3, exit_reason="done")
    mpath = d / "metrics.jsonl"

    parse_calls = {"text": 0, "payload": 0}
    orig_parse = dash._parse_jsonl_text
    orig_build = dash._build_valid_jsonl_array_bytes

    def counting_parse(text):
        parse_calls["text"] += 1
        return orig_parse(text)

    def counting_build(raw):
        parse_calls["payload"] += 1
        return orig_build(raw)

    monkeypatch.setattr(dash, "_parse_jsonl_text", counting_parse)
    monkeypatch.setattr(dash, "_build_valid_jsonl_array_bytes", counting_build)

    # 1) read_metrics：冷读解析一次，热读命中缓存（0 解析）
    m1 = read_metrics(d)
    assert len(m1) == 5 and parse_calls["text"] == 1
    m2 = read_metrics(d)
    assert m2 == m1 and parse_calls["text"] == 1
    # 返回副本防调用方污染缓存
    m2.append({"event": "tampered"})
    assert len(read_metrics(d)) == 5 and parse_calls["text"] == 1

    # 2) read_metrics_http_payload：冷读解析一次，热读（含 gzip）命中缓存
    body1, gz1 = dash.read_metrics_http_payload(mpath, accept_gzip=False)
    assert gz1 is False and parse_calls["payload"] == 1
    assert len(json.loads(body1)["events"]) == 5
    body2, gz2 = dash.read_metrics_http_payload(mpath, accept_gzip=True)
    assert gz2 is True and parse_calls["payload"] == 1
    body3, gz3 = dash.read_metrics_http_payload(mpath, accept_gzip=True)
    assert gz3 is True and body3 == body2 and parse_calls["payload"] == 1

    # 3) 仅变更 mtime_ns（文件大小不变）→ 两个缓存均精确失效
    st = mpath.stat()
    os.utime(mpath, ns=(st.st_atime_ns, st.st_mtime_ns + 5_000_000))
    read_metrics(d)
    assert parse_calls["text"] == 2
    body4, _ = dash.read_metrics_http_payload(mpath, accept_gzip=False)
    assert parse_calls["payload"] == 2
    assert json.loads(body4)["mtime"] != json.loads(body1)["mtime"]

    # 4) 追加新事件（size 变更）→ 立即失效并读到最新数据（零脏数据）
    with open(mpath, "a", encoding="utf-8") as fh:
        fh.write(json.dumps({"event": "step", "step": 4, "loss": 3.0}) + "\n")
    m3 = read_metrics(d)
    assert len(m3) == 6 and parse_calls["text"] == 3
    body5, _ = dash.read_metrics_http_payload(mpath, accept_gzip=False)
    assert len(json.loads(body5)["events"]) == 6 and parse_calls["payload"] == 3

    # 5) LRU 淘汰：超过容量（6）后淘汰最久未使用项
    cap = dash._METRICS_CACHE_MAX
    for i in range(cap + 2):
        ri = _make_run(tmp_path, f"evict-{i}", steps=1, exit_reason="done")
        read_metrics(ri)
        dash.read_metrics_http_payload(ri / "metrics.jsonl")
    assert len(dash._METRICS_EVENTS_CACHE) == cap
    assert len(dash._METRICS_PAYLOAD_CACHE) == cap
    # cache-run 已被淘汰，再读应重新解析
    prev_text = parse_calls["text"]
    prev_payload = parse_calls["payload"]
    read_metrics(d)
    dash.read_metrics_http_payload(mpath)
    assert parse_calls["text"] == prev_text + 1
    assert parse_calls["payload"] == prev_payload + 1


def test_http_metrics_lru_cache_hit_and_mtime_invalidation(server, monkeypatch):
    """HTTP /api/run/<name>/metrics 命中 LRU 缓存且在文件 mtime_ns 变更后自动失效。"""
    import gzip as gzip_mod
    import src.dashboard as dash

    dash._METRICS_PAYLOAD_CACHE.clear()
    base = server["base"]
    d = _make_run(server["runs_dir"], "http-lru-run", steps=4, exit_reason="done")
    mpath = d / "metrics.jsonl"

    builds = {"n": 0}
    orig_build = dash._build_valid_jsonl_array_bytes

    def counting_build(raw):
        builds["n"] += 1
        return orig_build(raw)

    monkeypatch.setattr(dash, "_build_valid_jsonl_array_bytes", counting_build)

    # 首次冷读（gzip）
    req = urllib.request.Request(base + "/api/run/http-lru-run/metrics",
                                 headers={"Accept-Encoding": "gzip"})
    with urllib.request.urlopen(req, timeout=5) as r1:
        assert r1.headers.get("Content-Encoding") == "gzip"
        p1 = json.loads(gzip_mod.decompress(r1.read()))
    assert len(p1["events"]) == 6 and builds["n"] == 1

    # 二次热读（gzip + plain 均命中缓存，不再解析文件）
    with urllib.request.urlopen(req, timeout=5) as r2:
        p2 = json.loads(gzip_mod.decompress(r2.read()))
    assert p2 == p1 and builds["n"] == 1

    p3 = json.loads(_request("GET", base + "/api/run/http-lru-run/metrics").read())
    assert p3 == p1 and builds["n"] == 1

    # 修改 mtime_ns → 精确失效并重建
    st = mpath.stat()
    os.utime(mpath, ns=(st.st_atime_ns, st.st_mtime_ns + 10_000_000))
    p4 = json.loads(_request("GET", base + "/api/run/http-lru-run/metrics").read())
    assert builds["n"] == 2
    assert p4["mtime"] != p1["mtime"]
