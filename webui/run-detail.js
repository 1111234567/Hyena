// 训练详情：曲线 / 采样 / 日志 / 配置 + 操作（停止 / 强杀 / 重跑 / 删除）。
import { getJSON, postJSON, postStream, delJSON } from "./api.js";
import { openLaunch } from "./launch-drawer.js";
import { $, fmtDur, timeAgo, toast, openDrawer } from "./ui.js";
import { LineChart } from "./chart.js";

const STATUS_TEXT = {
  running: "运行中", done: "已完成", stopped: "已停止",
  error: "出错", ended: "已结束", empty: "空",
};

const charts = {
  loss: new LineChart($("chart-loss"), { color: "#4cc2ff" }),
  bpb: new LineChart($("chart-bpb"), { color: "#3ddc97" }),
  lr: new LineChart($("chart-lr"), { color: "#ffb454" }),
  tps: new LineChart($("chart-tps"), { color: "#c792ea" }),
};

let opts = { onChanged: () => {}, onClose: () => {} };
let current = null;
let samplesFile = null;
let logTab = "stdout";
let logs = { stdout: "", launch: "" };
const pendingStop = new Set();     // 已发送停止请求、等待生效的 run 名
let lastFilesPath = null;          // 最近一次详情加载的 run 目录路径（复制路径用）

// 详情刷新状态：metrics 增量同步（offset/mtime）+ 分层刷新（静态一次 / 动态每 tick / 低频 30s）
const detailState = {
  run: null,
  metrics: [], steps: [], evals: [],
  mOffset: null, mMtime: null,
  mReady: false,                 // 首拉完成标记（首拉期间跳过刷新，防重复全量请求）
  static: {}, low: {}, dynamic: {},
  lastLow: 0,
};

export function initRunDetail(options) {
  opts = { ...opts, ...options };

  $("btn-back").addEventListener("click", () => {
    if (location.hash && location.hash !== "#/") location.hash = "#/";
    else opts.onClose();
  });
  $("samples-select").addEventListener("change", (e) => loadSample(e.target.value));
  $("log-tab-stdout").addEventListener("click", () => switchLogTab("stdout"));
  $("log-tab-launch").addEventListener("click", () => switchLogTab("launch"));

  $("btn-stop").addEventListener("click", async () => {
    if (!current) return;
    const ok = await stopRun(current);
    if (ok) {
      pendingStop.add(current);
      refreshRunDetail(current, null);
    }
  });
  $("btn-kill").addEventListener("click", () => { if (current) killRun(current); });
  $("btn-delete").addEventListener("click", () => { if (current) deleteRun(current); });
  $("btn-clone").addEventListener("click", () => cloneRun(current));
  $("btn-sample-latest").addEventListener("click", () => triggerSample(current, false));
  $("btn-eval-latest").addEventListener("click", () => triggerSample(current, true));
  $("btn-generate").addEventListener("click", () => { if (current) openGenerate(current); });
  $("btn-open-run-dir").addEventListener("click", () => openRunDir(current));
  $("btn-copy-run-path").addEventListener("click", () => copyRunPath(current));

  window.addEventListener("resize", () => {
    for (const c of Object.values(charts)) c.render();
  });
}

export async function openRunDetail(name, runs) {
  if (current === name && !detailState.mReady) return;   // 同一 run 首拉进行中：不重开
  current = name;
  samplesFile = null;                           // 切 run 重置采样选择
  detailState.run = name;
  detailState.mReady = false;
  $("run-meta").textContent = "正在加载历史数据…（首次较慢；之后每 5 秒增量更新）";
  detailState.metrics = [];
  detailState.steps = [];
  detailState.evals = [];
  detailState.mOffset = null;
  detailState.mMtime = null;
  detailState.static = {};
  detailState.low = {};
  detailState.dynamic = {};
  detailState.lastLow = 0;
  try {
    const [m, st, low, dyn] = await Promise.all([
      fetchMetricsAll(name), fetchStatic(name), fetchLowFreq(name),
      fetchDynamic(name),
    ]);
    if (current !== name) return;               // 期间切走了
    ingestMetrics(m);
    detailState.static = st;
    detailState.low = low;
    detailState.dynamic = dyn;
    detailState.mReady = true;
    detailState.lastLow = Date.now();
    const summary = (runs || []).find((r) => r.name === name);
    renderDetail(name, summary, mergedData());
  } catch (e) {
    detailState.mReady = true;                  // 失败解锁：交给刷新循环重试
    toast(`加载 ${name} 失败：${e.message}`, "error");
  }
}

export async function refreshRunDetail(name, runs) {
  if (current !== name) return;
  if (!detailState.mReady) return;              // 首拉未完成：跳过本轮（防重复全量请求）
  try {
    const [m, dyn] = await Promise.all([
      fetchMetricsDelta(name), fetchDynamic(name),
    ]);
    if (current !== name) return;
    ingestMetrics(m);
    detailState.dynamic = dyn;
    if (Date.now() - detailState.lastLow > 30000) {     // 低频组（检查点/文件/采样）30s
      const low = await fetchLowFreq(name);
      if (current !== name) return;
      detailState.low = low;
      detailState.lastLow = Date.now();
    }
    const summary = (runs || []).find((r) => r.name === name);
    renderDetail(name, summary || lastSummary, mergedData());
  } catch { /* 忽略瞬时错误 */ }
}

function mergedData() {
  return { ...detailState.static, ...detailState.low, ...detailState.dynamic };
}

let lastSummary = null;

export function clearDetail() {
  current = null;
  lastSummary = null;
}

async function fetchStatic(name) {
  const enc = encodeURIComponent(name);
  const [config, env, intent] = await Promise.all([
    getJSON(`/api/run/${enc}/config`),
    getJSON(`/api/run/${enc}/env`),
    getJSON(`/api/run/${enc}/intent`),
  ]);
  return { config, env, intent };
}

async function fetchDynamic(name) {
  const enc = encodeURIComponent(name);
  return { log: await getJSON(`/api/run/${enc}/log`) };
}

async function fetchLowFreq(name) {
  const enc = encodeURIComponent(name);
  const [samples, checkpoints, files, manualLog] = await Promise.all([
    getJSON(`/api/run/${enc}/samples`),
    getJSON(`/api/run/${enc}/checkpoints`).catch(() => []),
    getJSON(`/api/files?domain=runs&name=${enc}`).catch(() => null),
    fetch(`/api/run/${enc}/manual-log`).then((r) => r.text()).catch(() => ""),
  ]);
  return { samples, checkpoints, files, manualLog };
}

async function fetchMetricsAll(name) {
  return await getJSON(`/api/run/${encodeURIComponent(name)}/metrics`);
}

async function fetchMetricsDelta(name) {
  if (detailState.mOffset == null || detailState.mMtime == null) {
    return await fetchMetricsAll(name);          // 尚无基线：退化为全量
  }
  const q = `?since=${encodeURIComponent(String(detailState.mOffset))}`
    + `&mtime=${encodeURIComponent(String(detailState.mMtime))}`;
  return await getJSON(`/api/run/${encodeURIComponent(name)}/metrics${q}`);
}

function ingestMetrics(payload) {
  const events = (payload && payload.events) || [];
  if (payload && payload.reset) {                // 服务端检测到重写：清空重建
    detailState.metrics = [];
    detailState.steps = [];
    detailState.evals = [];
  }
  for (const e of events) {
    detailState.metrics.push(e);
    if (e.event === "step") detailState.steps.push(e);
    else if (e.event === "eval") detailState.evals.push(e);
  }
  if (payload) {
    detailState.mOffset = payload.offset;
    detailState.mMtime = payload.mtime;
  }
}

function renderDetail(name, summary, data) {
  if (summary) lastSummary = summary;
  summary = summary || lastSummary || {};
  const status = summary.status || "ended";
  const running = status === "running";

  $("run-name").textContent = name;

  const steps = detailState.steps;              // 增量累计（全量点，不降采样）
  const evals = detailState.evals;
  const last = steps.length ? steps[steps.length - 1] : {};

  const meta = [];
  if (last.step != null) meta.push(`step ${last.step}`);
  if (last.loss != null) meta.push(`loss ${Number(last.loss).toFixed(4)}`);
  if (evals.length) meta.push(`bpb ${Number(evals[evals.length - 1].val_bpb).toFixed(4)}`);
  if (summary.train_time_s != null) meta.push(`训练耗时 ${fmtDur(summary.train_time_s)}`);
  meta.push(timeAgo(summary.mtime || Date.now() / 1000));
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
  $("btn-clone").hidden = !(data.intent && Object.keys(data.intent).length);
  $("btn-delete").hidden = running;

  // 数据来源（配置中的语料与词表）
  const src = $("run-source");
  const d = data.config && data.config.data;
  if (d && (d.corpus || d.tokenizer_dir)) {
    const parts = [];
    if (d.corpus) parts.push(`数据 ${d.corpus}`);
    if (d.tokenizer_dir) parts.push(`词表 ${d.tokenizer_dir}`);
    if (d.kind) parts.push(`分词 ${d.kind}`);
    src.textContent = parts.join(" · ");
    src.hidden = false;
  } else {
    src.hidden = true;
  }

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
  if (data.log) logs = data.log;
  renderLog();

  // 配置 / 环境
  $("config-json").textContent = data.config && Object.keys(data.config).length
    ? JSON.stringify(data.config, null, 2) : "（无）";
  $("env-json").textContent = data.env && Object.keys(data.env).length
    ? JSON.stringify(data.env, null, 2) : "（无）";

  // 检查点 / 文件 / 手动日志
  renderCheckpoints(name, data.checkpoints || [], running, data.config);
  renderFiles(data.files);
  $("manual-log").textContent = data.manualLog || "（暂无手动采样日志）";
}

// ---------------------------------------------------------------------------
// 采样 / 日志
// ---------------------------------------------------------------------------

async function loadSample(fname) {
  samplesFile = fname;
  try {
    const r = await fetch(`/api/run/${encodeURIComponent(current)}/samples/${encodeURIComponent(fname)}`);
    if (!r.ok) return;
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

export async function deleteRun(name) {
  if (!confirm(`确认删除 ${name}？\n\n该 run 目录（含采样与检查点）将被永久删除。`)) return false;
  try {
    await delJSON(`/api/run/${encodeURIComponent(name)}`);
    toast(`已删除：${name}`);
    if (location.hash.startsWith("#/run/")) location.hash = "#/";
    opts.onChanged();
    return true;
  } catch (e) {
    toast(`删除失败：${e.message}`, "error");
    return false;
  }
}

// ---------------------------------------------------------------------------
// 检查点 / 文件 / 手动采样
// ---------------------------------------------------------------------------

function fmtSize(n) {
  if (n == null) return "—";
  if (n >= 1024 ** 2) return (n / 1024 ** 2).toFixed(1) + " MB";
  if (n >= 1024) return (n / 1024).toFixed(1) + " KB";
  return n + " B";
}

function renderCheckpoints(name, ckpts, running, config) {
  const box = $("ckpt-list");
  box.innerHTML = "";
  const last = ckpts.length ? ckpts[ckpts.length - 1] : null;

  if (!ckpts.length) {
    const div = document.createElement("div");
    div.className = "muted";
    div.textContent = "（无检查点）";
    box.appendChild(div);
  } else {
    for (const c of ckpts) {
      const row = document.createElement("div");
      row.className = "row";
      const info = document.createElement("span");
      info.className = "grow mono";
      info.textContent = `${c.name} · step ${c.step != null ? c.step : "?"}`
        + ` · ${fmtSize(c.size)} · ${timeAgo(c.mtime)}`;
      row.appendChild(info);
      const del = document.createElement("button");
      del.className = "btn small danger";
      del.textContent = "删除";
      del.disabled = running;
      del.onclick = () => deleteCheckpoint(name, c);
      row.appendChild(del);
      box.appendChild(row);
    }
  }

  $("btn-sample-latest").hidden = !last;
  $("btn-eval-latest").hidden = !last;
  $("btn-generate").hidden = !last;
}

function openGenerate(name) {
  openDrawer(`试跑 · ${name}`, (body) => {
    body.innerHTML = `
      <div class="f-grid">
        <div class="row muted" id="g-note" style="font-size:12px"></div>
        <div class="row">
          <label class="gen-label">提示词
            <textarea id="g-prompt" rows="3"
              placeholder="输入一段文本，模型会接着往下写（例如：人工智能的未来）"></textarea>
          </label>
        </div>
        <div class="row">
          <label>生成长度 <input id="g-max" type="number" min="1" max="2000" value="120" style="width:90px"></label>
          <label>温度 <input id="g-temp" type="number" min="0" max="5" step="0.1" value="0.8" style="width:80px"></label>
          <label>top-k <input id="g-topk" type="number" min="1" value="50" style="width:80px"></label>
        </div>
        <div class="row">
          <button id="g-submit" class="btn primary">生成</button>
          <span id="g-status" class="muted" style="font-size:12px"></span>
        </div>
        <div class="row">
          <pre id="g-out" class="mono" style="white-space:pre-wrap;width:100%;min-height:80px;margin:0"></pre>
        </div>
      </div>`;
    getJSON("/api/activity").then((act) => {
      const j = (act && act.by_run && act.by_run[name]) || null;
      if (j) $("g-note").textContent = "该训练正在进行 —— 生成与训练共享 GPU，可能较慢。";
    }).catch(() => { /* 提示失败不影响使用 */ });
    $("g-submit").addEventListener("click", async () => {
      const prompt = $("g-prompt").value.trim();
      if (!prompt) { toast("请输入提示词", "error"); return; }
      const btn = $("g-submit");
      const out = $("g-out");
      btn.disabled = true;
      $("g-status").textContent = "生成中…（首次需加载模型，小模型约 1~5 秒）";
      out.textContent = "";
      let text = "";
      try {
        await postStream(`/api/run/${encodeURIComponent(name)}/generate_stream`, {
          prompt,
          max_new_tokens: Number($("g-max").value || 120),
          temperature: Number($("g-temp").value || 0.8),
          top_k: Number($("g-topk").value || 50),
        }, (ev) => {
          if (ev.event === "start") {
            $("g-status").textContent =
              `已加载 ${ev.checkpoint}（step ${ev.step}）—— 生成中…`;
          } else if (ev.event === "token") {
            text += ev.text;
            out.textContent = text;
            out.scrollTop = out.scrollHeight;   // 跟随最新内容
          } else if (ev.event === "done") {
            if (typeof ev.output === "string") out.textContent = ev.output;  // 最终校正
            $("g-status").textContent =
              `${ev.output_tokens} token · ${ev.elapsed_s} 秒 · ${ev.checkpoint}（step ${ev.step}）`;
          } else if (ev.event === "error") {
            throw new Error(ev.message || "生成失败");
          }
        });
      } catch (e) {
        $("g-status").textContent = "";
        toast(`生成失败：${e.message}`, "error");
      } finally {
        btn.disabled = false;
      }
    });
  });
}

function renderFiles(files) {
  const box = $("run-files");
  box.innerHTML = "";
  lastFilesPath = files && files.path ? files.path : null;
  if (!files || !files.entries || !files.entries.length) {
    const div = document.createElement("div");
    div.className = "muted";
    div.textContent = "（无文件）";
    box.appendChild(div);
    return;
  }
  for (const e of files.entries) {
    const row = document.createElement("div");
    row.className = "row";
    const nm = document.createElement("span");
    nm.className = "grow mono";
    nm.textContent = e.is_dir ? `${e.name}/` : e.name;
    row.appendChild(nm);
    const sz = document.createElement("span");
    sz.className = "muted";
    sz.textContent = e.is_dir ? "目录" : fmtSize(e.size);
    row.appendChild(sz);
    box.appendChild(row);
  }
}

async function deleteCheckpoint(runName, ckpt) {
  if (!confirm(`删除检查点 ${ckpt.name}？\n\n大小 ${fmtSize(ckpt.size)}；此操作不可恢复。`)) return;
  try {
    await delJSON(`/api/run/${encodeURIComponent(runName)}/checkpoints/`
      + encodeURIComponent(ckpt.name));
    toast(`已删除：${ckpt.name}`);
    refreshRunDetail(runName, null);
  } catch (e) {
    toast(`删除失败：${e.message}`, "error");
  }
}

async function triggerSample(name, evalFlag) {
  if (!name) return;
  try {
    await postJSON(`/api/run/${encodeURIComponent(name)}/sample`, { eval: evalFlag });
    toast(evalFlag ? "已启动评估（结果稍后出现在采样列表）"
                   : "已启动采样（结果稍后出现在采样列表）");
  } catch (e) {
    toast(`启动失败：${e.message}`, "error");
  }
}

async function openRunDir(name) {
  if (!name) return;
  try {
    await postJSON("/api/files/open", { domain: "runs", name });
  } catch (e) {
    toast(`打开失败：${e.message}`, "error");
  }
}

async function copyRunPath(name) {
  const path = lastFilesPath || name;
  try {
    await navigator.clipboard.writeText(path);
    toast("已复制路径");
  } catch {
    toast(`路径：${path}`);
  }
}

async function cloneRun(name) {
  if (!name) return;
  try {
    const intent = await getJSON(`/api/run/${encodeURIComponent(name)}/intent`);
    if (!intent || !Object.keys(intent).length) {
      toast("该 run 缺少 intent.json，无法克隆", "error");
      return;
    }
    openLaunch({ prefill: intent, sourceRun: name });
  } catch (e) {
    toast(`克隆失败：${e.message}`, "error");
  }
}
