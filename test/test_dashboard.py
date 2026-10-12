"""dashboard 模块测试：状态分类、数据读取、路径安全、HTTP 冒烟（读取 + 控制）。"""
from __future__ import annotations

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
                           list_runs, list_samples, read_gpu_status, read_log_tail,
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


@pytest.fixture(autouse=True)
def _no_process_scan(monkeypatch):
    """隔离进程扫描：测试不依赖本机真实进程表（activity 快照取空）。"""
    import src.activity as activity_mod
    monkeypatch.setattr(activity_mod, "snapshot",
                        lambda **kw: {"jobs": [], "degraded": False,
                                      "scanned_at": 0.0,
                                      "by_run": {}, "by_encode": {}})


def _status(d: Path) -> str:
    return classify_status(d, read_metrics(d))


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

def test_read_metrics_tolerates_bad_lines(tmp_path):
    d = _make_run(tmp_path, "a-run")
    metrics = read_metrics(d)
    assert len(metrics) == 6          # 5 step + 1 eval，坏行被跳过
    assert metrics[0]["event"] == "step"
    assert metrics[-1]["event"] == "eval"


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
    (configs / "a.json").write_text("{}", encoding="utf-8")
    assert [c["name"] for c in list_configs(configs)] == ["a"]
    assert resolve_config_path(configs, "a") == configs / "a.json"
    assert resolve_config_path(configs, "a/b") is None
    assert resolve_config_path(configs, "..") is None
    assert resolve_config_path(configs, "a:b") is None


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


def _request(method, url, body=None):
    data = None
    headers = {}
    if body is not None:
        data = json.dumps(body).encode("utf-8")
        headers["Content-Type"] = "application/json"
    req = urllib.request.Request(url, data=data, method=method, headers=headers)
    return urllib.request.urlopen(req, timeout=5)


def test_http_read_endpoints(server):
    base = server["base"]
    runs = json.loads(_request("GET", base + "/api/runs").read())
    assert runs[0]["name"] == "a-run"
    assert runs[0]["status"] == "done"

    metrics = json.loads(_request("GET", base + "/api/run/a-run/metrics").read())
    assert len(metrics) == 7            # 5 step + eval + exit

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
    q.configure(busy_checker=lambda: False,
                launcher=lambda i, d, m: server["runs_dir"] / "q-run",
                status_getter=lambda name: None)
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
    q.configure(busy_checker=lambda: True,
                launcher=lambda i, d, m: server["runs_dir"] / "q-run",
                status_getter=lambda name: None)
    DashboardHandler.queue = q
    try:
        res = json.loads(_request("POST", base + "/api/jobs",
                                  {"intent": _valid_intent("t")}).read())
        assert res["item"]["status"] == "queued"
        assert res["item"].get("run") is None

        with pytest.raises(urllib.error.HTTPError) as err:
            _request("POST", base + f"/api/queue/{res['item']['id']}/start")
        assert err.value.code == 409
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
    assert "jobs" in act and "degraded" in act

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
    q.configure(busy_checker=lambda: False,
                launcher=lambda i, d, m: server["runs_dir"] / "q-run",
                status_getter=lambda name: None)
    DashboardHandler.queue = q
    try:
        # 提交（空闲）→ 立即启动；条目进入队列视图
        res = json.loads(_request("POST", base + "/api/jobs",
                                  {"intent": _valid_intent("q1")}).read())
        assert res["item"]["status"] == "running"
        item_id = res["item"]["id"]

        lst = json.loads(_request("GET", base + "/api/queue").read())
        assert len(lst["items"]) == 1 and lst["busy"] is False

        # 「立即启动」管理动作（手动放一条 queued 条目后经 HTTP 启动）
        item = q.add(_valid_intent("q2"))
        st = json.loads(_request("POST", base + f"/api/queue/{item['id']}/start").read())
        assert st["item"]["status"] == "running"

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

    res = json.loads(_request("POST", base + "/api/run/ck-run/resume").read())
    assert res["ok"] and calls[-1][0] == "resume"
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
    assert res4["ok"] and calls[-1][0] == "resume"


def test_http_resume_while_running_conflict(server, monkeypatch):
    """运行中的 run 拒绝续训。"""
    base = server["base"]
    _make_run(server["runs_dir"], "live", exit_reason="stopped")
    (server["runs_dir"] / "live" / "checkpoints").mkdir()
    (server["runs_dir"] / "live" / "checkpoints" / "step_000001.pt").write_bytes(b"x")

    import src.activity as activity_mod
    monkeypatch.setattr(activity_mod, "snapshot",
                        lambda **kw: {"jobs": [], "degraded": False, "scanned_at": 0.0,
                                      "by_run": {"live": {"name": "live"}},
                                      "by_encode": {}})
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
