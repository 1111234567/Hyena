// run 视图：列表渲染 + 详情（曲线 / 采样 / 日志 / 配置）+ 操作（停止 / 强杀 / 重跑 / 删除）。
import { getJSON, postJSON, delJSON } from "./api.js";
import { $, fmtDur, timeAgo, toast } from "./ui.js";
import { LineChart } from "./chart.js";

const STATUS_TEXT = {
  running: "运行中",
  done: "已完成",
  stopped: "已停止",
  error: "出错",
  interrupted: "中断",
  empty: "空目录",
};

const charts = {
  loss: new LineChart($("chart-loss"), { color: "#4cc2ff" }),
  bpb: new LineChart($("chart-bpb"), { color: "#3ddc97" }),
  lr: new LineChart($("chart-lr"), { color: "#ffb454" }),
  tps: new LineChart($("chart-tps"), { color: "#c792ea" }),
};

let opts = { onChanged: () => {} };
let current = null;
let samplesFile = null;
let logTab = "stdout";
let logs = { stdout: "", launch: "" };
const pendingStop = new Set();     // 已发送停止请求、等待生效的 run 名

export function initRunsView(options) {
  opts = { ...opts, ...options };

  $("samples-select").addEventListener("change", (e) => loadSample(e.target.value));
  $("log-tab-stdout").addEventListener("click", () => switchLogTab("stdout"));
  $("log-tab-launch").addEventListener("click", () => switchLogTab("launch"));

  $("btn-stop").addEventListener("click", async () => {
    if (!current) return;
    const ok = await stopRun(current);
    if (ok) { pendingStop.add(current); refreshDetail(); }
  });
  $("btn-kill").addEventListener("click", () => { if (current) killRun(current); });
  $("btn-rerun").addEventListener("click", () => { if (current) rerunRun(current); });
  $("btn-delete").addEventListener("click", () => { if (current) deleteRun(current); });

  window.addEventListener("resize", () => {
    for (const c of Object.values(charts)) c.render();
  });
}

// ---------------------------------------------------------------------------
// 列表
// ---------------------------------------------------------------------------

export function renderList(runs, currentName) {
  const list = $("runs-list");
  list.innerHTML = "";
  for (const r of runs) {
    const li = document.createElement("li");
    if (r.name === currentName) li.classList.add("active");

    const title = document.createElement("div");
    title.className = "run-title";
    const dot = document.createElement("span");
    dot.className = `dot ${r.status}`;
    const nm = document.createElement("span");
    nm.textContent = r.name;
    title.append(dot, nm);

    const sub = document.createElement("div");
    sub.className = "run-sub";
    const parts = [];
    if (r.steps != null) parts.push(`${r.steps} 步`);
    if (r.loss != null) parts.push(`loss ${Number(r.loss).toFixed(3)}`);
    if (r.bpb != null) parts.push(`bpb ${Number(r.bpb).toFixed(3)}`);
    if (r.status !== "done") parts.push(STATUS_TEXT[r.status] || r.status);
    parts.push(timeAgo(r.mtime));
    sub.textContent = parts.join(" · ");

    li.append(title, sub);
    li.onclick = () => { location.hash = `#/run/${encodeURIComponent(r.name)}`; };
    list.appendChild(li);
  }
}

// ---------------------------------------------------------------------------
// 详情
// ---------------------------------------------------------------------------

export function showEmpty() {
  current = null;
  $("detail").hidden = true;
  $("empty").hidden = false;
}

export async function openRun(name) {
  current = name;
  samplesFile = null;                           // 切 run 重置采样选择
  $("empty").hidden = true;
  $("detail").hidden = false;
  try {
    const [data, runs] = await Promise.all([fetchDetail(name), getJSON("/api/runs")]);
    if (current !== name) return;                 // 期间切走了
    renderList(runs, name);
    renderDetail(name, runs.find((r) => r.name === name), data);
  } catch (e) {
    toast(`加载 ${name} 失败：${e.message}`, "error");
  }
}

export async function refreshDetail() {
  if (!current) return;
  const name = current;
  try {
    const [data, runs] = await Promise.all([fetchDetail(name), getJSON("/api/runs")]);
    if (current !== name) return;
    renderDetail(name, runs.find((r) => r.name === name), data);
  } catch { /* 忽略瞬时错误 */ }
}

async function fetchDetail(name) {
  const enc = encodeURIComponent(name);
  const [metrics, config, env, samples, log, intent] = await Promise.all([
    getJSON(`/api/run/${enc}/metrics`),
    getJSON(`/api/run/${enc}/config`),
    getJSON(`/api/run/${enc}/env`),
    getJSON(`/api/run/${enc}/samples`),
    getJSON(`/api/run/${enc}/log`),
    getJSON(`/api/run/${enc}/intent`),
  ]);
  return { metrics, config, env, samples, log, intent };
}

function renderDetail(name, summary, data) {
  const status = summary ? summary.status : "interrupted";
  const running = status === "running";

  $("run-name").textContent = name;

  const steps = data.metrics.filter((m) => m.event === "step");
  const evals = data.metrics.filter((m) => m.event === "eval");
  const last = steps.length ? steps[steps.length - 1] : {};

  const meta = [];
  if (last.step != null) meta.push(`step ${last.step}`);
  if (last.loss != null) meta.push(`loss ${Number(last.loss).toFixed(4)}`);
  if (evals.length) meta.push(`bpb ${Number(evals[evals.length - 1].val_bpb).toFixed(4)}`);
  if (summary && summary.train_time_s != null) meta.push(`训练耗时 ${fmtDur(summary.train_time_s)}`);
  meta.push(timeAgo(summary ? summary.mtime : Date.now() / 1000));
  $("run-meta").textContent = meta.join(" · ");

  const badge = $("run-status");
  badge.textContent = STATUS_TEXT[status] || status;
  badge.className = `badge ${status}`;

  const btnStop = $("btn-stop");
  if (running) {
    const waiting = pendingStop.has(name);
    btnStop.hidden = false;
    btnStop.disabled = waiting;
    btnStop.textContent = waiting ? "等待停止…" : "停止";
    $("btn-kill").hidden = false;
  } else {
    pendingStop.delete(name);
    btnStop.hidden = true;
    $("btn-kill").hidden = true;
  }
  $("btn-rerun").hidden = running || !(data.intent && Object.keys(data.intent).length);
  $("btn-delete").hidden = running;

  // 曲线
  charts.loss.setData(steps.map((m) => ({ x: m.step, y: m.loss })));
  charts.bpb.setData(evals.map((m) => ({ x: m.step, y: m.val_bpb })));
  charts.lr.setData(steps.map((m) => ({ x: m.step, y: m.lr })));
  charts.tps.setData(steps.map((m) => ({ x: m.step, y: m.tok_per_sec })));
  for (const c of Object.values(charts)) c.render();

  // 采样
  const sel = $("samples-select");
  sel.innerHTML = "";
  for (const f of data.samples) {
    const o = document.createElement("option");
    o.value = f;
    o.textContent = f;
    sel.appendChild(o);
  }
  if (data.samples.length) {
    const pick = data.samples.includes(samplesFile) ? samplesFile : data.samples[data.samples.length - 1];
    sel.value = pick;
    if (pick !== samplesFile) loadSample(pick);
  } else {
    samplesFile = null;
    $("sample-text").textContent = "（无采样输出）";
  }

  // 日志
  logs = data.log;
  renderLog();

  // 配置 / 环境
  $("config-json").textContent = data.config && Object.keys(data.config).length
    ? JSON.stringify(data.config, null, 2) : "（无）";
  $("env-json").textContent = data.env && Object.keys(data.env).length
    ? JSON.stringify(data.env, null, 2) : "（无）";
}

// ---------------------------------------------------------------------------
// 采样 / 日志
// ---------------------------------------------------------------------------

async function loadSample(fname) {
  samplesFile = fname;
  try {
    const r = await fetch(`/api/run/${encodeURIComponent(current)}/samples/${encodeURIComponent(fname)}`);
    $("sample-text").textContent = await r.text();
  } catch { /* 忽略瞬时错误 */ }
}

function switchLogTab(tab) {
  logTab = tab;
  $("log-tab-stdout").classList.toggle("active", tab === "stdout");
  $("log-tab-launch").classList.toggle("active", tab === "launch");
  renderLog();
}

function renderLog() {
  const el = $("log-text");
  el.textContent = logs[logTab] || "（无日志）";
  el.scrollTop = el.scrollHeight;
}

// ---------------------------------------------------------------------------
// 操作
// ---------------------------------------------------------------------------

export async function stopRun(name) {
  try {
    await postJSON(`/api/run/${encodeURIComponent(name)}/stop`);
    toast(`已发送停止请求：${name}`);
    opts.onChanged();
    return true;
  } catch (e) {
    toast(`停止失败：${e.message}`, "error");
    return false;
  }
}

export async function killRun(name) {
  if (!confirm(`强制终止 ${name} 的训练进程？\n\n仅在优雅停止无效时使用；未保存的进度将丢失。`)) return false;
  try {
    await postJSON(`/api/run/${encodeURIComponent(name)}/stop`, { force: true });
    toast(`已强制终止：${name}`);
    opts.onChanged();
    return true;
  } catch (e) {
    toast(`强制终止失败：${e.message}`, "error");
    return false;
  }
}

export async function rerunRun(name) {
  try {
    const res = await postJSON(`/api/run/${encodeURIComponent(name)}/rerun`);
    toast(`已重跑，新 run：${res.run}`);
    opts.onChanged();
    location.hash = `#/run/${encodeURIComponent(res.run)}`;
    return true;
  } catch (e) {
    toast(`重跑失败：${e.message}`, "error");
    return false;
  }
}

export async function deleteRun(name) {
  if (!confirm(`确认删除 ${name}？\n\n该 run 目录（含采样与检查点）将被永久删除。`)) return false;
  try {
    await delJSON(`/api/run/${encodeURIComponent(name)}`);
    toast(`已删除：${name}`);
    if (current === name) {
      current = null;
      location.hash = "#/";
    }
    opts.onChanged();
    return true;
  } catch (e) {
    toast(`删除失败：${e.message}`, "error");
    return false;
  }
}
