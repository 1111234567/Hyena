// 训练详情：曲线 / 采样 / 日志 / 配置 + 操作（停止 / 强杀 / 重跑 / 删除）。
// 数据源：空间详情缓存（首拉一次 + 推送帧增量；切回零请求；重连补差）。
import { getJSON, postJSON, postStream, delJSON } from "./api.js";
import { openLaunch } from "./launch-drawer.js";
import { $, fmtDur, timeAgo, toast, openDrawer } from "./ui.js";
import { LineChart } from "./chart.js";
import * as space from "./space.js";

const STATUS_TEXT = {
  running: "运行中", done: "已完成", stopped: "已停止",
  error: "出错", ended: "已结束", empty: "空",
};

const LOG_WINDOW = 400;            // 日志行缓冲窗口（与服务端尾部窗口一致）

const charts = {
  loss: new LineChart($("chart-loss"), { color: "#4cc2ff" }),
  bpb: new LineChart($("chart-bpb"), { color: "#3ddc97" }),
  lr: new LineChart($("chart-lr"), { color: "#ffb454" }),
  tps: new LineChart($("chart-tps"), { color: "#c792ea" }),
};

let opts = { onClose: () => {} };
let current = null;
let samplesFile = null;
let logTab = "stdout";
let loading = null;                // 首拉中的 run 名（防重复首拉）
const pendingStop = new Set();     // 已发送停止请求、等待生效的 run 名
let lastFilesPath = null;          // 最近一次详情加载的 run 目录路径（复制路径用）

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
  if (current === name) {
    const c = space.getDetail(name);
    if (c && c.ready) return;                  // 已在看且有数据：不重复打开
    if (loading === name) return;              // 首拉进行中：不重开
  }
  current = name;
  samplesFile = null;                          // 切 run 重置采样选择
  const cached = space.getDetail(name);
  if (cached && cached.ready) {                // 缓存命中：零请求直接渲染
    renderDetail(name, (runs || []).find((r) => r.name === name), cached);
    return;
  }
  const d = cached || space.ensureDetail(name);
  loading = name;
  $("run-meta").textContent = "正在加载历史数据…（首次较慢；之后实时推送更新）";
  try {
    const [m, st, low, dyn] = await Promise.all([
      fetchMetricsAll(name), fetchStatic(name), fetchLowFreq(name),
      fetchDynamic(name),
    ]);
    if (current !== name) return;               // 期间切走了
    ingestMetricsInto(d, m, { reset: true });   // 全量：清空重建（含竞速期间已收的帧）
    d.static = st;
    d.low = low;
    applyLogsInto(d, dyn.log || {});
    d.ready = true;
    const summary = (runs || []).find((r) => r.name === name);
    renderDetail(name, summary, d);
  } catch (e) {
    $("run-meta").textContent = `加载失败：${e.message}（切走再进入可重试）`;
    toast(`加载 ${name} 失败：${e.message}`, "error");
  } finally {
    if (loading === name) loading = null;
  }
}

/** 重连补差：对打开的 run 拉一次增量（metrics / 低频件 / 日志尾部替换）。 */
export async function resyncDetail(name) {
  const d = space.getDetail(name);
  if (!d) return;
  try {
    const [m, low, dyn] = await Promise.all([
      fetchMetricsDeltaFor(d, name), fetchLowFreq(name), fetchDynamic(name),
    ]);
    ingestMetricsInto(d, m);
    d.low = low;
    applyLogsInto(d, dyn.log || {});
    if (current === name && d.ready) {
      renderDetail(name, lastSummary, d);
    }
  } catch { /* 忽略瞬时错误：下次重连再补 */ }
}

/** runs 域更新时重渲当前详情（摘要/状态由 runs 列表供数）。 */
export function rerenderDetail(runs) {
  if (!current) return;
  const d = space.getDetail(current);
  if (!d || !d.ready) return;
  renderDetail(current, (runs || []).find((r) => r.name === current), d);
}

/** 推送帧应用（run-metrics / run-log / run-files）：更新空间缓存并重渲（如在看）。 */
export function applyDetailFrame(event, data) {
  if (!data || !data.run) return;
  const d = space.getDetail(data.run);
  if (!d) return;                               // 无缓存（未打开过）：丢弃——首拉补齐
  if (event === "run-metrics") {
    ingestMetricsInto(d, data);
  } else if (event === "run-log") {
    for (const key of ["stdout", "launch"]) {
      if (Array.isArray(data[key]) && data[key].length) {
        d.logs[key].push(...data[key]);
        if (d.logs[key].length > LOG_WINDOW) {
          d.logs[key] = d.logs[key].slice(-LOG_WINDOW);
        }
      }
    }
  } else if (event === "run-files") {
    d.low = { checkpoints: data.checkpoints, samples: data.samples,
              files: data.files, manualLog: data.manualLog };
  }
  if (current === data.run && d.ready) {
    renderDetail(data.run, lastSummary, d);
  }
}

/** 预填充（连接建立预推送 run-detail）：为运行中训练建立详情缓存——打开即零加载。 */
export function prefillDetail(run, payload) {
  if (!run || !payload) return;
  const d = space.ensureDetail(run);
  if (d.ready) return;                         // 已首拉过（罕见于时序）：不覆盖
  const m = payload.metrics || {};
  ingestMetricsInto(d, { events: m.events || [], offset: m.offset ?? null,
                         mtime: m.mtime ?? null }, { reset: true });
  d.static = payload.static || {};
  d.low = payload.low || {};
  d.sample = payload.latestSample || null;     // 最新样本文本（打开详情零请求）
  applyLogsInto(d, payload.logs || {});
  d.ready = true;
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

async function fetchMetricsDeltaFor(d, name) {
  if (d.offset == null || d.mtime == null) {
    return await fetchMetricsAll(name);          // 尚无基线：退化为全量
  }
  const q = `?since=${encodeURIComponent(String(d.offset))}`
    + `&mtime=${encodeURIComponent(String(d.mtime))}`;
  return await getJSON(`/api/run/${encodeURIComponent(name)}/metrics${q}`);
}

/** 把 metrics 载荷并入详情缓存（offset 去重；reset / 强重置时清空重建）。 */
function ingestMetricsInto(d, payload, opts = {}) {
  if (!payload) return;
  const events = payload.events || [];
  if (opts.reset || payload.reset) {            // 重写 / 全量首拉：清空重建
    d.metrics = [];
    d.steps = [];
    d.evals = [];
  } else if (typeof payload.offset === "number" && typeof d.offset === "number"
             && payload.offset <= d.offset) {
    return;                                     // 已含（重复帧 / 首拉重叠）：跳过
  }
  for (const e of events) {
    d.metrics.push(e);
    if (e.event === "step") d.steps.push(e);
    else if (e.event === "eval") d.evals.push(e);
  }
  d.offset = payload.offset;
  d.mtime = payload.mtime;
}

/** 日志尾部文本 → 行缓冲（首拉 / 重连补差的全量替换）。 */
function applyLogsInto(d, log) {
  for (const key of ["stdout", "launch"]) {
    d.logs[key] = String(log[key] || "").split("\n");
  }
}

function renderDetail(name, summary, d) {
  if (summary) lastSummary = summary;
  summary = summary || lastSummary || {};
  const status = summary.status || "ended";
  const running = status === "running";

  $("run-name").textContent = name;

  const steps = d.steps;                        // 增量累计（全量点，不降采样）
  const evals = d.evals;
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
  $("btn-clone").hidden = !(d.static.intent && Object.keys(d.static.intent).length);
  $("btn-delete").hidden = running;

  // 数据来源（配置中的语料与词表）
  const src = $("run-source");
  const dc = d.static.config && d.static.config.data;
  if (dc && (dc.corpus || dc.tokenizer_dir)) {
    const parts = [];
    if (dc.corpus) parts.push(`数据 ${dc.corpus}`);
    if (dc.tokenizer_dir) parts.push(`词表 ${dc.tokenizer_dir}`);
    if (dc.kind) parts.push(`分词 ${dc.kind}`);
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
  const samples = d.low.samples || [];
  const sel = $("samples-select");
  sel.innerHTML = "";
  for (const f of samples) {
    const o = document.createElement("option");
    o.value = f;
    o.textContent = f;
    sel.appendChild(o);
  }
  if (samples.length) {
    const pick = samples.includes(samplesFile) ? samplesFile : samples[samples.length - 1];
    sel.value = pick;
    if (pick !== samplesFile) loadSample(pick);
  } else {
    samplesFile = null;
    $("sample-text").textContent = "（无采样输出）";
  }

  // 日志
  renderLog(d);

  // 配置 / 环境
  $("config-json").textContent = d.static.config && Object.keys(d.static.config).length
    ? JSON.stringify(d.static.config, null, 2) : "（无）";
  $("env-json").textContent = d.static.env && Object.keys(d.static.env).length
    ? JSON.stringify(d.static.env, null, 2) : "（无）";

  // 检查点 / 文件 / 手动日志
  renderCheckpoints(name, d.low.checkpoints || [], running, d.static.config);
  renderFiles(d.low.files);
  $("manual-log").textContent = d.low.manualLog || "（暂无手动采样日志）";
}

// ---------------------------------------------------------------------------
// 采样 / 日志
// ---------------------------------------------------------------------------

async function loadSample(fname) {
  samplesFile = fname;
  const cached = space.getDetail(current);
  if (cached && cached.sample && cached.sample.name === fname) {
    $("sample-text").textContent = cached.sample.text || "（无内容）";
    return;                                    // 预推送命中：零请求
  }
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
  renderLog(space.getDetail(current));
}

function renderLog(d) {
  const lines = d && d.logs ? d.logs[logTab] : null;
  const el = $("log-text");
  el.textContent = lines && lines.length ? lines.join("\n") : "（无日志）";
  el.scrollTop = el.scrollHeight;
}

// ---------------------------------------------------------------------------
// 操作
// ---------------------------------------------------------------------------

export async function stopRun(name) {
  try {
    await postJSON(`/api/run/${encodeURIComponent(name)}/stop`);
    toast(`已发送停止请求：${name}`);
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
    space.dropDetail(name);
    if (location.hash.startsWith("#/run/")) location.hash = "#/";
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
