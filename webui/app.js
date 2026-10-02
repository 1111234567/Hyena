// 监控面板应用：runs 列表 / 详情曲线 / 采样查看 / 自动刷新。
import { LineChart } from "./chart.js";

const $ = (id) => document.getElementById(id);

const charts = {
  loss: new LineChart($("chart-loss"), { color: "#4cc2ff" }),
  bpb: new LineChart($("chart-bpb"), { color: "#3ddc97" }),
  lr: new LineChart($("chart-lr"), { color: "#ffb454" }),
  tps: new LineChart($("chart-tps"), { color: "#c792ea" }),
};

const state = { runs: [], current: null, samplesFile: null };

async function getJSON(url) {
  const r = await fetch(url);
  if (!r.ok) throw new Error(`${url} -> ${r.status}`);
  return r.json();
}

function fmtDur(s) {
  s = Math.round(s);
  if (s < 90) return `${s}s`;
  const m = Math.floor(s / 60);
  const r = s % 60;
  return `${m}m${String(r).padStart(2, "0")}s`;
}

function timeAgo(ts) {
  const d = Date.now() / 1000 - ts;
  if (d < 60) return `${Math.max(0, Math.round(d))}s 前`;
  if (d < 3600) return `${Math.round(d / 60)}m 前`;
  if (d < 86400) return `${Math.round(d / 3600)}h 前`;
  return `${Math.round(d / 86400)}d 前`;
}

async function refreshRuns() {
  let runs = [];
  try { runs = await getJSON("/api/runs"); } catch { /* 服务未就绪时静默 */ }
  state.runs = runs;
  $("runs-count").textContent = runs.length ? `${runs.length} 个 run` : "";

  const list = $("runs-list");
  list.innerHTML = "";
  for (const r of runs) {
    const li = document.createElement("li");
    if (r.name === state.current) li.classList.add("active");

    const title = document.createElement("div");
    title.className = "run-title";
    const dot = document.createElement("span");
    dot.className = "dot" + (r.live ? " live" : "");
    const nm = document.createElement("span");
    nm.textContent = r.name;
    title.append(dot, nm);

    const sub = document.createElement("div");
    sub.className = "run-sub";
    const parts = [];
    if (r.steps != null) parts.push(`${r.steps} 步`);
    if (r.loss != null) parts.push(`loss ${Number(r.loss).toFixed(3)}`);
    if (r.bpb != null) parts.push(`bpb ${Number(r.bpb).toFixed(3)}`);
    parts.push(timeAgo(r.mtime));
    sub.textContent = parts.join(" · ");

    li.append(title, sub);
    li.onclick = () => selectRun(r.name);
    list.appendChild(li);
  }
}

async function selectRun(name) {
  state.current = name;
  state.samplesFile = null;
  $("empty").hidden = true;
  $("detail").hidden = false;
  await loadDetail();
  await refreshRuns();
}

async function loadDetail() {
  const name = state.current;
  if (!name) return;
  const enc = encodeURIComponent(name);

  let metrics = [], config = null, env = null, samples = [];
  try {
    [metrics, config, env, samples] = await Promise.all([
      getJSON(`/api/run/${enc}/metrics`),
      getJSON(`/api/run/${enc}/config`),
      getJSON(`/api/run/${enc}/env`),
      getJSON(`/api/run/${enc}/samples`),
    ]);
  } catch {
    return;
  }

  const steps = metrics.filter((m) => m.event === "step");
  const evals = metrics.filter((m) => m.event === "eval");
  const last = steps.length ? steps[steps.length - 1] : {};

  $("run-name").textContent = name;
  const meta = [];
  if (last.step != null) meta.push(`step ${last.step}`);
  if (last.loss != null) meta.push(`loss ${Number(last.loss).toFixed(4)}`);
  if (evals.length) meta.push(`bpb ${Number(evals[evals.length - 1].val_bpb).toFixed(4)}`);
  const summary = state.runs.find((r) => r.name === name);
  if (summary && summary.train_time_s != null) meta.push(`训练耗时 ${fmtDur(summary.train_time_s)}`);
  $("run-meta").textContent = meta.join(" · ");
  $("run-live").hidden = !(summary && summary.live);

  charts.loss.setData(steps.map((m) => ({ x: m.step, y: m.loss })));
  charts.bpb.setData(evals.map((m) => ({ x: m.step, y: m.val_bpb })));
  charts.lr.setData(steps.map((m) => ({ x: m.step, y: m.lr })));
  charts.tps.setData(steps.map((m) => ({ x: m.step, y: m.tok_per_sec })));
  for (const c of Object.values(charts)) c.render();

  $("config-json").textContent = config && Object.keys(config).length ? JSON.stringify(config, null, 2) : "（无）";
  $("env-json").textContent = env && Object.keys(env).length ? JSON.stringify(env, null, 2) : "（无）";

  const sel = $("samples-select");
  const prev = state.samplesFile;
  sel.innerHTML = "";
  for (const f of samples) {
    const o = document.createElement("option");
    o.value = f;
    o.textContent = f;
    sel.appendChild(o);
  }
  if (samples.length) {
    const pick = samples.includes(prev) ? prev : samples[samples.length - 1];
    sel.value = pick;
    if (pick !== state.samplesFile) loadSample(pick);
  } else {
    $("sample-text").textContent = "（无采样输出）";
  }
}

async function loadSample(fname) {
  state.samplesFile = fname;
  try {
    const r = await fetch(`/api/run/${encodeURIComponent(state.current)}/samples/${encodeURIComponent(fname)}`);
    $("sample-text").textContent = await r.text();
  } catch { /* 忽略瞬时错误 */ }
}

$("samples-select").addEventListener("change", (e) => loadSample(e.target.value));

window.addEventListener("resize", () => {
  for (const c of Object.values(charts)) c.render();
});

let ticking = false;
const liveState = {};

async function tick() {
  if (ticking) return;
  ticking = true;
  try {
    await refreshRuns();
    const cur = state.runs.find((r) => r.name === state.current);
    if (!cur) return;
    $("run-live").hidden = !cur.live;
    const wasLive = liveState[state.current] === true;
    if (cur.live || wasLive) await loadDetail();
    liveState[state.current] = cur.live;
  } finally {
    ticking = false;
  }
}

await refreshRuns();
setInterval(tick, 5000);
