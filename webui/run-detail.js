// 训练详情：首屏 KPI / 曲线（平滑与去尖峰）/ 采样 / 智能贴底日志 / 检查点与续训 / 试跑抽屉。
// 数据源：空间详情缓存（运行中 = 推送持续流入；冷 run = REST 首拉；切回零请求）。
import { getJSON, postJSON, postStream, delJSON } from "./api.js";
import { openLaunch } from "./launch-drawer.js";
import {
  $, fmtDur, timeAgo, fmtBytes, fmtCount, fmtEta,
  toast, openDrawer, getDrawerToken, confirmDialog,
} from "./ui.js";
import { LineChart } from "./chart.js";
import * as space from "./space.js";

const STATUS_TEXT = {
  running: "运行中", done: "已完成", stopped: "已停止",
  error: "出错", ended: "已结束", empty: "空",
};

const LOG_WINDOW = 400; // 日志行缓冲窗口（与服务端尾部窗口一致）

const GEN_PRESETS = [
  { label: "中文续写", prompt: "人工智能的未来" },
  { label: "故事开头", prompt: "在一个遥远的星系中，一艘孤独的探测船" },
  { label: "代码补全", prompt: "def fibonacci(n):\n    " },
  { label: "常识问答", prompt: "太阳系中体积最大的行星是" },
];

const GEN_EMPTY_HINT = "输入提示词并点击「生成」（或按 Ctrl+Enter），模型输出将实时流式显示在这里…";

const fmtLossY = (v, isHover) => {
  if (!Number.isFinite(v)) return "—";
  if (Math.abs(v) >= 1000) return isHover ? v.toFixed(2) : v.toFixed(0);
  return isHover ? v.toFixed(4) : v.toFixed(3);
};

const fmtLrY = (v) => {
  if (!Number.isFinite(v)) return "—";
  if (v === 0) return "0";
  return Math.abs(v) < 0.01 ? v.toExponential(2) : v.toFixed(4);
};

const fmtTpsY = (v, isHover) => {
  if (!Number.isFinite(v)) return "—";
  if (isHover) return Math.round(v).toLocaleString("en-US");
  if (Math.abs(v) >= 1e4) return `${(v / 1e3).toFixed(1)}k`;
  return String(Math.round(v));
};

const charts = {
  loss: new LineChart($("chart-loss"), {
    color: "#4cc2ff", nonNegative: true, smoothAlpha: 0.9, clipOutliers: true, formatY: fmtLossY,
  }),
  bpb: new LineChart($("chart-bpb"), {
    color: "#3ddc97", nonNegative: true, smoothAlpha: 0, clipOutliers: true, formatY: fmtLossY,
  }),
  lr: new LineChart($("chart-lr"), {
    color: "#ffb454", nonNegative: true, smoothAlpha: 0, clipOutliers: false, formatY: fmtLrY,
  }),
  tps: new LineChart($("chart-tps"), {
    color: "#c792ea", nonNegative: true, smoothAlpha: 0.9, clipOutliers: true, formatY: fmtTpsY,
  }),
};

let opts = { onClose: () => {} };
let current = null;
let lastSummary = null;
let lastStatus = null;
let loading = null;                // 首拉中的 run 名（防重复首拉）
let awaitingRunsSnapshot = null;   // 直链刷新且尚未收首帧 runs 快照时的等待目标
let snapshotFallbackTimer = null;

const pendingStop = new Set();     // 已发送停止请求、等待生效的 run 名
let lastFilesPath = null;          // 最近一次详情加载的 run 目录路径（复制路径用）

// 图表控制状态
let chartSmooth = 0.9;
let chartClip = true;

// 采样状态与缓存
let samplesFile = null;
let userPickedSample = false;
let sampleReqId = 0;
const sampleCache = new Map();     // `${run}\0${fname}` -> text

// 日志滚动状态
let logTab = "stdout";
let logAutoFollow = true;

// 分段增量签名（防止重复写 DOM 破坏选区/滚动/下拉态）
let lastMetricsSig = "";
let lastSampleListSig = "";
let lastRenderedSampleKey = "";
let lastLogSig = "";
let lastConfigSig = "";
let lastEnvSig = "";
let lastManualLogText = null;

// keyed 原位 DOM 缓存
const ckptRows = new Map();        // ckpt.name -> { row, nameEl, metaEl, delBtn, ckpt, runName }
const fileRows = new Map();        // file.name -> { row, nameEl, sizeEl }

function hasRunsDomain() {
  return typeof space.hasDomain === "function"
    ? space.hasDomain("runs")
    : Array.isArray(space.getDomain("runs"));
}

function findSummary(name, runsHint) {
  if (!name) return null;
  const list = Array.isArray(runsHint) && runsHint.length
    ? runsHint
    : space.getDomain("runs");
  if (Array.isArray(list)) {
    const found = list.find((r) => r.name === name);
    if (found) {
      if (current === name) lastSummary = found;
      return found;
    }
  }
  return lastSummary && lastSummary.name === name ? lastSummary : null;
}

function isRunning(summary) {
  return Boolean(summary && summary.status === "running");
}

function getTargetSteps(summary, d) {
  const fromProg = summary && summary.progress && summary.progress.total;
  if (typeof fromProg === "number" && Number.isFinite(fromProg) && fromProg > 0) return fromProg;
  const fromCfg = d && d.static && d.static.config && d.static.config.train
    && d.static.config.train.num_steps;
  if (typeof fromCfg === "number" && Number.isFinite(fromCfg) && fromCfg > 0) return fromCfg;
  return null;
}

function getLastCkptStep(ckpts) {
  if (!Array.isArray(ckpts)) return null;
  for (let i = ckpts.length - 1; i >= 0; i--) {
    const st = ckpts[i] && ckpts[i].step;
    if (typeof st === "number" && Number.isFinite(st)) return st;
  }
  return null;
}

function isResumeQueued(name) {
  const q = space.getDomain("queue");
  const items = (q && q.items) || [];
  return items.some((it) => it.kind === "resume" && it.run === name
    && (it.status === "queued" || it.status === "running"));
}

// ---------------------------------------------------------------------------
// 初始化与事件绑定
// ---------------------------------------------------------------------------

export function initRunDetail(options) {
  opts = { ...opts, ...options };

  const backBtn = $("btn-back");
  if (backBtn) {
    backBtn.addEventListener("click", () => {
      if (location.hash && location.hash !== "#/train" && location.hash !== "#/") {
        location.hash = "#/train";
      } else {
        opts.onClose();
      }
    });
  }

  const samplesSel = $("samples-select");
  if (samplesSel) {
    samplesSel.addEventListener("change", (e) => {
      const fname = e.target.value;
      const d = current ? space.getDetail(current) : null;
      const list = (d && d.low && d.low.samples) || [];
      userPickedSample = list.length > 0 && fname !== list[list.length - 1];
      loadSample(fname);
    });
  }

  const tabStdout = $("log-tab-stdout");
  const tabLaunch = $("log-tab-launch");
  if (tabStdout) tabStdout.addEventListener("click", () => switchLogTab("stdout"));
  if (tabLaunch) tabLaunch.addEventListener("click", () => switchLogTab("launch"));

  const logEl = $("log-text");
  const followBtn = $("btn-log-follow");
  if (logEl) {
    logEl.addEventListener("scroll", () => {
      const gap = logEl.scrollHeight - logEl.scrollTop - logEl.clientHeight;
      logAutoFollow = gap < 32;
      if (followBtn) {
        followBtn.hidden = logAutoFollow || logEl.scrollHeight <= logEl.clientHeight + 8;
      }
    }, { passive: true });
  }
  if (followBtn && logEl) {
    followBtn.addEventListener("click", () => {
      logAutoFollow = true;
      logEl.scrollTop = logEl.scrollHeight;
      followBtn.hidden = true;
    });
  }

  // 图表工具栏：平滑系数 & 去尖峰纵轴
  const smoothTabs = $("chart-smooth");
  if (smoothTabs) {
    const activeTab = smoothTabs.querySelector("button.active[data-smooth]");
    if (activeTab) {
      const v = Number(activeTab.dataset.smooth);
      if (Number.isFinite(v)) chartSmooth = v;
    }
    smoothTabs.addEventListener("click", (e) => {
      const btn = e.target.closest("button[data-smooth]");
      if (!btn) return;
      const v = Number(btn.dataset.smooth);
      if (!Number.isFinite(v)) return;
      chartSmooth = v;
      for (const b of smoothTabs.querySelectorAll("button")) {
        b.classList.toggle("active", b === btn);
      }
      if (current) {
        const d = space.getDetail(current);
        if (d) patchCharts(d, true);
      }
    });
  }

  const clipChk = $("chart-clip");
  if (clipChk) {
    chartClip = Boolean(clipChk.checked);
    clipChk.addEventListener("change", () => {
      chartClip = Boolean(clipChk.checked);
      if (current) {
        const d = space.getDetail(current);
        if (d) patchCharts(d, true);
      }
    });
  }

  const btnStop = $("btn-stop");
  if (btnStop) {
    btnStop.addEventListener("click", async () => {
      const target = current;
      if (!target || pendingStop.has(target)) return;
      const confirmed = await confirmDialog({
        title: "停止训练",
        message: `确认优雅停止「${target}」？`,
        detail: "训练将在当前步边界安全停止并写入终态。",
        confirmText: "停止训练",
        danger: true,
      });
      if (!confirmed) return;
      pendingStop.add(target);
      if (current === target) {
        btnStop.disabled = true;
        btnStop.textContent = "等待停止…";
      }
      const ok = await stopRun(target);
      if (!ok) {
        pendingStop.delete(target);
        if (current === target) {
          const d = space.getDetail(target) || space.ensureDetail(target);
          patchHeader(target, findSummary(target), d);
        }
      }
    });
  }

  const btnKill = $("btn-kill");
  if (btnKill) btnKill.addEventListener("click", () => { if (current) killRun(current); });

  const btnDelete = $("btn-delete");
  if (btnDelete) btnDelete.addEventListener("click", () => { if (current) deleteRun(current); });

  const btnClone = $("btn-clone");
  if (btnClone) btnClone.addEventListener("click", () => { if (current) cloneRun(current); });

  const btnResume = $("btn-resume");
  if (btnResume) btnResume.addEventListener("click", () => { if (current) resumeRun(current); });

  const btnSample = $("btn-sample-latest");
  if (btnSample) btnSample.addEventListener("click", () => { if (current) triggerSample(current, false); });

  const btnEval = $("btn-eval-latest");
  if (btnEval) btnEval.addEventListener("click", () => { if (current) triggerSample(current, true); });

  const onGen = () => { if (current) openGenerate(current); };
  const btnGenTop = $("btn-generate");
  const btnGenCkpt = $("btn-generate-ckpt");
  if (btnGenTop) btnGenTop.addEventListener("click", onGen);
  if (btnGenCkpt) btnGenCkpt.addEventListener("click", onGen);

  const btnOpenDir = $("btn-open-run-dir");
  if (btnOpenDir) btnOpenDir.addEventListener("click", () => { if (current) openRunDir(current); });

  const btnCopyPath = $("btn-copy-run-path");
  if (btnCopyPath) btnCopyPath.addEventListener("click", () => { if (current) copyRunPath(current); });

  window.addEventListener("resize", () => {
    if (!current) return;
    for (const c of Object.values(charts)) c.render();
  });
}

// ---------------------------------------------------------------------------
// 生命周期：打开 / runs 更新 / SSE 推送帧 / 清理
// ---------------------------------------------------------------------------

function clearSnapshotFallback() {
  if (snapshotFallbackTimer) {
    clearTimeout(snapshotFallbackTimer);
    snapshotFallbackTimer = null;
  }
}

function resetSectionState() {
  lastSummary = null;
  lastStatus = null;
  lastFilesPath = null;
  samplesFile = null;
  userPickedSample = false;
  sampleReqId += 1;
  logAutoFollow = true;
  lastMetricsSig = "";
  lastSampleListSig = "";
  lastRenderedSampleKey = "";
  lastLogSig = "";
  lastConfigSig = "";
  lastEnvSig = "";
  lastManualLogText = null;
  ckptRows.clear();
  fileRows.clear();
}

function resetDetailDOM(name, summary, statusMsg = "正在加载历史数据…") {
  const nameEl = $("run-name");
  if (nameEl) nameEl.textContent = name || "";

  const metaEl = $("run-meta");
  if (metaEl) metaEl.textContent = statusMsg;

  const badge = $("run-status");
  if (badge) {
    if (summary && summary.status) {
      badge.textContent = STATUS_TEXT[summary.status] || summary.status;
      badge.className = `badge ${summary.status}`;
    } else {
      badge.textContent = "加载中";
      badge.className = "badge";
    }
  }

  for (const id of ["btn-stop", "btn-kill", "btn-clone", "btn-delete", "btn-resume"]) {
    const b = $(id);
    if (b) b.hidden = true;
  }
  for (const id of ["btn-generate", "btn-generate-ckpt", "btn-sample-latest", "btn-eval-latest"]) {
    const b = $(id);
    if (b) {
      b.disabled = true;
      b.title = "加载中…";
    }
  }

  const src = $("run-source");
  if (src) { src.hidden = true; src.textContent = ""; }

  for (const id of ["kpi-step", "kpi-loss", "kpi-bpb", "kpi-tps", "kpi-time"]) {
    const el = $(id);
    if (el) el.textContent = "—";
  }

  for (const id of ["chart-val-loss", "chart-val-bpb", "chart-val-lr", "chart-val-tps"]) {
    const el = $(id);
    if (el) el.textContent = "—";
  }

  for (const c of Object.values(charts)) {
    c.setOptions({ emptyText: statusMsg });
    c.setData([]);
    c.render();
  }

  const sel = $("samples-select");
  if (sel) {
    sel.innerHTML = "";
    sel.hidden = true;
  }
  const sampleText = $("sample-text");
  if (sampleText) sampleText.textContent = statusMsg;

  const logEl = $("log-text");
  if (logEl) logEl.textContent = statusMsg;
  const followBtn = $("btn-log-follow");
  if (followBtn) followBtn.hidden = true;

  const ckptBox = $("ckpt-list");
  if (ckptBox) ckptBox.innerHTML = '<div class="empty-hint">正在加载…</div>';

  const filesBox = $("run-files");
  if (filesBox) filesBox.innerHTML = '<div class="empty-hint">正在加载…</div>';

  const manualLog = $("manual-log");
  if (manualLog) manualLog.textContent = "";

  const cfgSum = $("config-summary");
  if (cfgSum) cfgSum.textContent = "";
  const cfgPre = $("config-json");
  if (cfgPre) cfgPre.textContent = "正在加载…";

  const envSum = $("env-summary");
  if (envSum) envSum.textContent = "";
  const envPre = $("env-json");
  if (envPre) envPre.textContent = "正在加载…";
}

export async function openRunDetail(name, runs) {
  if (!name) return;
  const isSame = current === name;
  const cached = space.getDetail(name);
  const summary = findSummary(name, runs);

  if (isSame) {
    if (awaitingRunsSnapshot === name && (hasRunsDomain() || (Array.isArray(runs) && runs.length))) {
      awaitingRunsSnapshot = null;
      clearSnapshotFallback();
      await resolveOpenMode(name, summary, cached);
      return;
    }
    if (cached && cached.ready) {
      renderAllSections(name, summary, cached);
      return;
    }
    if (loading === name) return;
    if (isRunning(summary)) {
      renderAllSections(name, summary, cached || space.ensureDetail(name));
      return;
    }
  }

  // 切入新 run：立即清理状态与旧 DOM，杜绝跨 run 串台残留
  clearSnapshotFallback();
  awaitingRunsSnapshot = null;
  resetSectionState();
  current = name;

  const waitingSnap = !hasRunsDomain() && (!Array.isArray(runs) || !runs.length);
  const initialMsg = waitingSnap
    ? "正在连接推送并判定运行状态…"
    : (isRunning(summary) ? "正在接收实时推送数据…" : "正在加载历史数据（大训练可能需要数秒）…");
  resetDetailDOM(name, summary, initialMsg);

  if (cached && cached.ready) {
    renderAllSections(name, summary, cached);
    return;
  }

  if (waitingSnap) {
    // 直链刷新：等待首个 runs snapshot 再判定冷/热路径（防止把运行中 run 误判为冷 run）
    awaitingRunsSnapshot = name;
    snapshotFallbackTimer = setTimeout(() => {
      snapshotFallbackTimer = null;
      if (current === name && awaitingRunsSnapshot === name) {
        awaitingRunsSnapshot = null;
        void resolveOpenMode(name, findSummary(name), space.getDetail(name));
      }
    }, 2500);
    return;
  }

  await resolveOpenMode(name, summary, cached);
}

async function resolveOpenMode(name, summary, cached) {
  if (current !== name) return;
  if (cached && cached.ready) {
    renderAllSections(name, summary, cached);
    return;
  }
  if (isRunning(summary)) {
    const d = cached || space.ensureDetail(name);
    for (const c of Object.values(charts)) c.setOptions({ emptyText: "等待指标推送…" });
    renderAllSections(name, summary, d);
    return;
  }
  await loadColdDetail(name, summary);
}

async function loadColdDetail(name, summary) {
  if (loading === name) return;
  const d = space.ensureDetail(name);
  loading = name;
  const metaEl = $("run-meta");
  if (metaEl) metaEl.textContent = "正在加载历史数据…";
  try {
    const [m, st, low, dyn] = await Promise.all([
      fetchMetricsAll(name),
      fetchStatic(name),
      fetchLowFreq(name),
      fetchDynamic(name),
    ]);
    if (current !== name) return;
    ingestMetricsInto(d, m, { reset: true });
    d.static = st;
    d.low = low;
    applyLogsInto(d, dyn.log || {});
    d.ready = true;
    for (const c of Object.values(charts)) c.setOptions({ emptyText: "暂无数据" });
    renderAllSections(name, findSummary(name) || summary, d);
  } catch (e) {
    if (current !== name) return;
    if (metaEl) metaEl.textContent = `加载失败：${e.message}（切走再进入可重试）`;
    for (const c of Object.values(charts)) {
      c.setOptions({ emptyText: "加载失败" });
      c.setData([]);
      c.render();
    }
    toast(`加载 ${name} 失败：${e.message}`, "error");
  } finally {
    if (loading === name) loading = null;
  }
}

/** runs 域更新时增量刷新当前详情头部/KPI/状态（不再受 !d.ready 阻塞！）。 */
export function rerenderDetail(runs) {
  if (!current) return;
  const target = current;
  const summary = findSummary(target, runs);

  if (awaitingRunsSnapshot === target && (hasRunsDomain() || (Array.isArray(runs) && runs.length))) {
    awaitingRunsSnapshot = null;
    clearSnapshotFallback();
    void resolveOpenMode(target, summary, space.getDetail(target));
    return;
  }

  const d = space.getDetail(target);
  if (!d) {
    if (summary) {
      const fresh = space.ensureDetail(target);
      patchHeader(target, summary, fresh);
      patchKpis(summary, fresh);
    }
    return;
  }

  const wasRunning = lastStatus === "running";
  patchHeader(target, summary, d);
  patchKpis(summary, d);
  patchCheckpoints(target, d.low.checkpoints || [], isRunning(summary), d.static.config);

  // 运行中刚刚结束/停止：补拉一次低频产物（确保最终检查点与样本立即可见）
  if (wasRunning && !isRunning(summary)) {
    void refreshLowAfterStop(target);
  }
}

async function refreshLowAfterStop(name) {
  try {
    const low = await fetchLowFreq(name);
    const d = space.getDetail(name);
    if (!d) return;
    d.low = low;
    if (current !== name) return;
    const summary = findSummary(name);
    patchCheckpoints(name, d.low.checkpoints || [], isRunning(summary), d.static.config);
    patchFiles(d.low.files);
    patchSamples(name, d);
    patchManualLog(d);
    patchHeader(name, summary, d);
  } catch { /* 静默容忍 */ }
}

/** 推送帧应用（run-static / run-files / run-metrics / run-log / run-sample）：
 *  合并进空间缓存；若正在查看则仅增量更新受影响分区，零破坏性重建。 */
export function applyDetailFrame(event, data) {
  if (!data || !data.run) return;
  const d = space.ensureDetail(data.run);

  if (event === "run-metrics") {
    ingestMetricsInto(d, data);
  } else if (event === "run-log") {
    for (const key of ["stdout", "launch"]) {
      const seg = data[key];
      if (!seg || !Array.isArray(seg.lines)) continue;
      const endPos = typeof seg.end === "number" ? seg.end : null;
      if (endPos !== null && d.logOffsets[key] !== null && endPos <= d.logOffsets[key]) {
        continue; // 已含：丢弃
      }
      if (d.logOffsets[key] === null) {
        // 首次收到 SSE 日志段：以服务端权威尾部替换，杜绝与 REST 尾部双倍拼接
        d.logs[key] = seg.lines.slice(-LOG_WINDOW);
      } else {
        const arr = d.logs[key];
        for (let i = 0; i < seg.lines.length; i++) arr.push(seg.lines[i]);
        if (arr.length > LOG_WINDOW) d.logs[key] = arr.slice(-LOG_WINDOW);
      }
      if (endPos !== null) d.logOffsets[key] = endPos;
    }
  } else if (event === "run-files") {
    d.low = {
      checkpoints: data.checkpoints,
      samples: data.samples,
      files: data.files,
      manualLog: data.manualLog,
    };
  } else if (event === "run-static") {
    d.static = { config: data.config, env: data.env, intent: data.intent };
  } else if (event === "run-sample") {
    if (data.name && typeof data.text === "string") {
      d.sample = { name: data.name, text: data.text };
      sampleCache.set(`${data.run}\0${data.name}`, data.text);
    }
  } else {
    return;
  }

  if (current !== data.run) return;

  if (awaitingRunsSnapshot === data.run) {
    awaitingRunsSnapshot = null;
    clearSnapshotFallback();
  }

  const summary = findSummary(data.run);
  if (event === "run-metrics") {
    for (const c of Object.values(charts)) c.setOptions({ emptyText: "暂无数据" });
    patchHeader(data.run, summary, d);
    patchKpis(summary, d);
    patchCharts(d);
  } else if (event === "run-log") {
    patchLog(d);
  } else if (event === "run-files") {
    patchCheckpoints(data.run, d.low.checkpoints || [], isRunning(summary), d.static.config);
    patchFiles(d.low.files);
    patchSamples(data.run, d);
    patchManualLog(d);
    patchHeader(data.run, summary, d);
  } else if (event === "run-static") {
    patchStatic(d);
    patchHeader(data.run, summary, d);
    patchKpis(summary, d);
    patchCheckpoints(data.run, d.low.checkpoints || [], isRunning(summary), d.static.config);
  } else if (event === "run-sample") {
    patchSamples(data.run, d);
  }
}

export function clearDetail() {
  clearSnapshotFallback();
  awaitingRunsSnapshot = null;
  current = null;
  resetSectionState();
}

// ---------------------------------------------------------------------------
// REST 拉取与数据合并
// ---------------------------------------------------------------------------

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

function ingestMetricsInto(d, payload, optsIn = {}) {
  if (!payload) return;
  const events = payload.events || [];
  if (optsIn.reset || payload.reset) {
    d.metrics = [];
    d.steps = [];
    d.evals = [];
    d.offset = null;
  }
  const endPos = typeof payload.end === "number" ? payload.end
    : (typeof payload.offset === "number" ? payload.offset : null);
  if (endPos !== null && typeof d.offset === "number" && endPos <= d.offset) {
    return;
  }
  for (let i = 0; i < events.length; i++) {
    const e = events[i];
    d.metrics.push(e);
    if (e.event === "step") d.steps.push(e);
    else if (e.event === "eval") d.evals.push(e);
  }
  if (endPos !== null) d.offset = endPos;
  if (payload.mtime != null) d.mtime = payload.mtime;
}

function applyLogsInto(d, log) {
  for (const key of ["stdout", "launch"]) {
    const raw = String(log[key] || "");
    d.logs[key] = raw ? raw.split("\n") : [];
    // 若后续转为 SSE 推送，logOffsets 为 null 会让首帧 SSE 尾部整体替换而非重复拼接
    d.logOffsets[key] = null;
  }
}

// ---------------------------------------------------------------------------
// 独立分段增量渲染（patchHeader / patchKpis / patchCharts / patchSamples /
//                  patchLog / patchCheckpoints / patchFiles / patchStatic）
// ---------------------------------------------------------------------------

function renderAllSections(name, summary, d) {
  patchHeader(name, summary, d);
  patchKpis(summary, d);
  patchCharts(d, true);
  patchSamples(name, d);
  patchLog(d, true);
  patchCheckpoints(name, d.low.checkpoints || [], isRunning(summary), d.static.config);
  patchFiles(d.low.files);
  patchManualLog(d);
  patchStatic(d);
}

function patchHeader(name, summary, d) {
  if (summary) lastSummary = summary;
  const s = summary || lastSummary || {};
  const status = s.status || "ended";
  const running = status === "running";
  lastStatus = status;

  const nameEl = $("run-name");
  if (nameEl && nameEl.textContent !== name) nameEl.textContent = name;

  const steps = d.steps || [];
  const evals = d.evals || [];
  const lastStep = steps.length ? steps[steps.length - 1] : {};
  const lastEval = evals.length ? evals[evals.length - 1] : {};

  const metaParts = [];
  const stepVal = lastStep.step != null ? lastStep.step : s.steps;
  const lossVal = lastStep.loss != null ? lastStep.loss : s.loss;
  const bpbVal = lastEval.val_bpb != null ? lastEval.val_bpb : s.bpb;
  if (stepVal != null) metaParts.push(`step ${Number(stepVal).toLocaleString("en-US")}`);
  if (lossVal != null && Number.isFinite(Number(lossVal))) metaParts.push(`loss ${Number(lossVal).toFixed(4)}`);
  if (bpbVal != null && Number.isFinite(Number(bpbVal))) metaParts.push(`bpb ${Number(bpbVal).toFixed(4)}`);
  if (s.train_time_s != null) metaParts.push(`训练耗时 ${fmtDur(s.train_time_s)}`);
  const ago = timeAgo(s.mtime);
  if (ago !== "—") metaParts.push(`更新于 ${ago}`);

  const metaEl = $("run-meta");
  if (metaEl) {
    if (!d.ready && !steps.length && !(d.static && d.static.config && Object.keys(d.static.config).length)) {
      metaEl.textContent = running ? "正在接收实时推送数据…" : (metaParts.length ? metaParts.join(" · ") : "正在加载…");
    } else {
      metaEl.textContent = metaParts.length ? metaParts.join(" · ") : "—";
    }
  }

  const badge = $("run-status");
  if (badge) {
    const txt = STATUS_TEXT[status] || status;
    const cls = `badge ${status}`;
    if (badge.textContent !== txt) badge.textContent = txt;
    if (badge.className !== cls) badge.className = cls;
  }

  const btnStop = $("btn-stop");
  const btnKill = $("btn-kill");
  if (running) {
    const waiting = pendingStop.has(name);
    if (btnStop) {
      btnStop.hidden = false;
      btnStop.disabled = waiting;
      btnStop.textContent = waiting ? "等待停止…" : "停止";
    }
    if (btnKill) btnKill.hidden = false;
  } else {
    pendingStop.delete(name);
    if (btnStop) btnStop.hidden = true;
    if (btnKill) btnKill.hidden = true;
  }

  const btnClone = $("btn-clone");
  if (btnClone) {
    btnClone.hidden = !(d.static && d.static.intent && Object.keys(d.static.intent).length);
  }
  const btnDelete = $("btn-delete");
  if (btnDelete) btnDelete.hidden = running;

  // 续训按钮：非运行中、有检查点、且末检查点步数 < 目标步数
  const btnResume = $("btn-resume");
  if (btnResume) {
    const ckpts = (d.low && d.low.checkpoints) || [];
    const targetSteps = getTargetSteps(s, d);
    const lastCkptStep = getLastCkptStep(ckpts);
    const canResume = !running && ckpts.length > 0
      && typeof targetSteps === "number" && targetSteps > 0
      && (lastCkptStep == null || lastCkptStep < targetSteps);
    btnResume.hidden = !canResume;
    if (canResume) {
      const queued = isResumeQueued(name);
      btnResume.disabled = queued;
      btnResume.textContent = queued ? "续训排队中" : "续训";
      btnResume.title = queued
        ? "该训练的续训任务已在队列中"
        : `从最新检查点（step ${lastCkptStep ?? "?"}/${targetSteps}）继续训练`;
    }
  }

  // 数据来源精简行
  const src = $("run-source");
  if (src) {
    const dc = d.static && d.static.config && d.static.config.data;
    if (dc && (dc.corpus || dc.tokenizer_dir)) {
      const parts = [];
      if (dc.corpus) parts.push(`数据 ${dc.corpus}`);
      if (dc.tokenizer_dir) parts.push(`词表 ${dc.tokenizer_dir}`);
      if (dc.kind) parts.push(`分词 ${dc.kind}`);
      const text = parts.join(" · ");
      if (src.textContent !== text) src.textContent = text;
      src.hidden = false;
    } else {
      src.hidden = true;
    }
  }
}

function patchKpis(summary, d) {
  const s = summary || lastSummary || {};
  const steps = d.steps || [];
  const evals = d.evals || [];
  const lastStep = steps.length ? steps[steps.length - 1] : {};
  const lastEval = evals.length ? evals[evals.length - 1] : {};

  const stepVal = lastStep.step != null ? lastStep.step : s.steps;
  const targetSteps = getTargetSteps(s, d);
  let stepStr = "—";
  if (stepVal != null && Number.isFinite(Number(stepVal))) {
    const curStr = Number(stepVal).toLocaleString("en-US");
    if (targetSteps != null && targetSteps > 0) {
      const pct = Math.min(100, Math.round((Number(stepVal) / targetSteps) * 100));
      stepStr = `${curStr} / ${targetSteps.toLocaleString("en-US")} (${pct}%)`;
    } else {
      stepStr = curStr;
    }
  }
  setText("kpi-step", stepStr);
  const stepEl = $("kpi-step");
  if (stepEl) stepEl.title = stepStr !== "—" ? stepStr : "";

  const lossVal = lastStep.loss != null ? lastStep.loss : s.loss;
  setText("kpi-loss", lossVal != null && Number.isFinite(Number(lossVal))
    ? Number(lossVal).toFixed(4) : "—");

  const bpbVal = lastEval.val_bpb != null ? lastEval.val_bpb : s.bpb;
  setText("kpi-bpb", bpbVal != null && Number.isFinite(Number(bpbVal))
    ? Number(bpbVal).toFixed(4) : "—");

  const tpsVal = lastStep.tok_per_sec != null ? lastStep.tok_per_sec : s.tok_per_sec;
  setText("kpi-tps", tpsVal != null && Number.isFinite(Number(tpsVal))
    ? `${fmtCount(Math.round(Number(tpsVal)))} tok/s` : "—");

  const durStr = s.train_time_s != null ? fmtDur(s.train_time_s) : "—";
  let timeStr = durStr;
  let timeTitle = durStr !== "—" ? `已耗时 ${durStr}` : "";
  if (isRunning(s)) {
    const shortEta = fmtEtaShort(s.eta_seconds);
    const fullEta = fmtEta(s.eta_seconds);
    if (shortEta) timeStr = durStr === "—" ? shortEta : `${durStr} · ${shortEta}`;
    if (fullEta) timeTitle = durStr === "—" ? fullEta : `已耗时 ${durStr} · ${fullEta}`;
  }
  setText("kpi-time", timeStr);
  const timeEl = $("kpi-time");
  if (timeEl) timeEl.title = timeTitle;
}

function fmtEtaShort(s) {
  if (s == null || !Number.isFinite(s) || s < 0) return null;
  if (s < 60) return "即将完成";
  const totalMin = Math.round(s / 60);
  if (totalMin < 60) return `约 ${totalMin}m`;
  const t = new Date(Date.now() + s * 1000);
  const hh = String(t.getHours()).padStart(2, "0");
  const mm = String(t.getMinutes()).padStart(2, "0");
  return `预计 ${hh}:${mm}`;
}

function patchCharts(d, force = false) {
  const steps = d.steps || [];
  const evals = d.evals || [];
  const lastStep = steps.length ? steps[steps.length - 1] : null;
  const lastEval = evals.length ? evals[evals.length - 1] : null;
  const sig = `${steps.length}|${lastStep ? lastStep.step : ""}|${evals.length}|${lastEval ? lastEval.step : ""}|${chartSmooth}|${chartClip}`;
  if (!force && sig === lastMetricsSig) return;
  lastMetricsSig = sig;

  const lossPts = [];
  const lrPts = [];
  const tpsPts = [];
  for (let i = 0; i < steps.length; i++) {
    const m = steps[i];
    if (m.step == null) continue;
    if (m.loss != null) lossPts.push({ x: m.step, y: m.loss });
    if (m.lr != null) lrPts.push({ x: m.step, y: m.lr });
    if (m.tok_per_sec != null) tpsPts.push({ x: m.step, y: m.tok_per_sec });
  }
  const bpbPts = [];
  for (let i = 0; i < evals.length; i++) {
    const m = evals[i];
    if (m.step != null && m.val_bpb != null) bpbPts.push({ x: m.step, y: m.val_bpb });
  }

  charts.loss.setOptions({ smoothAlpha: chartSmooth, clipOutliers: chartClip, nonNegative: true });
  charts.bpb.setOptions({
    smoothAlpha: bpbPts.length >= 20 ? Math.min(chartSmooth, 0.9) : 0,
    clipOutliers: chartClip,
    nonNegative: true,
  });
  charts.lr.setOptions({ smoothAlpha: 0, clipOutliers: false, nonNegative: true });
  charts.tps.setOptions({ smoothAlpha: chartSmooth, clipOutliers: chartClip, nonNegative: true });

  charts.loss.setData(lossPts);
  charts.bpb.setData(bpbPts);
  charts.lr.setData(lrPts);
  charts.tps.setData(tpsPts);
  for (const c of Object.values(charts)) c.render();

  setText("chart-val-loss", lossPts.length ? Number(lossPts[lossPts.length - 1].y).toFixed(4) : "—");
  setText("chart-val-bpb", bpbPts.length ? Number(bpbPts[bpbPts.length - 1].y).toFixed(4) : "—");
  setText("chart-val-lr", lrPts.length ? fmtLrY(lrPts[lrPts.length - 1].y) : "—");
  setText("chart-val-tps", tpsPts.length
    ? `${fmtCount(Math.round(tpsPts[tpsPts.length - 1].y))} tok/s` : "—");
}

function patchSamples(name, d) {
  const sel = $("samples-select");
  const textEl = $("sample-text");
  if (!sel || !textEl) return;

  const samples = (d.low && d.low.samples) || [];
  if (!samples.length) {
    sel.hidden = true;
    if (sel.options.length) sel.innerHTML = "";
    lastSampleListSig = "";
    samplesFile = null;
    lastRenderedSampleKey = "";
    const emptyText = loading === name ? "正在加载…" : "（暂无采样输出）";
    if (textEl.textContent !== emptyText) textEl.textContent = emptyText;
    return;
  }

  sel.hidden = false;
  const sig = samples.join("\n");
  if (sig !== lastSampleListSig) {
    lastSampleListSig = sig;
    // 仅在文件列表变化时同步 <option>，避免展开下拉时被打断
    const existing = [];
    for (let i = 0; i < sel.options.length; i++) existing.push(sel.options[i].value);
    const isAppend = existing.length < samples.length
      && existing.every((v, idx) => samples[idx] === v);
    if (isAppend) {
      for (let i = existing.length; i < samples.length; i++) {
        const o = document.createElement("option");
        o.value = samples[i];
        o.textContent = samples[i];
        sel.appendChild(o);
      }
    } else {
      sel.innerHTML = "";
      for (let i = 0; i < samples.length; i++) {
        const o = document.createElement("option");
        o.value = samples[i];
        o.textContent = samples[i];
        sel.appendChild(o);
      }
    }
  }

  const latest = samples[samples.length - 1];
  const pick = (userPickedSample && samplesFile && samples.includes(samplesFile))
    ? samplesFile
    : latest;
  if (sel.value !== pick) sel.value = pick;

  if (pick !== samplesFile) {
    void loadSample(pick);
  } else if (d.sample && d.sample.name === pick && typeof d.sample.text === "string") {
    const key = `${name}\0${pick}\0${d.sample.text.length}`;
    if (key !== lastRenderedSampleKey) {
      lastRenderedSampleKey = key;
      textEl.textContent = d.sample.text || "（无内容）";
    }
  }
}

async function loadSample(fname) {
  const targetRun = current;
  if (!targetRun || !fname) return;
  samplesFile = fname;
  const reqId = ++sampleReqId;
  const textEl = $("sample-text");
  if (!textEl) return;

  const d = space.getDetail(targetRun);
  if (d && d.sample && d.sample.name === fname && typeof d.sample.text === "string") {
    lastRenderedSampleKey = `${targetRun}\0${fname}\0${d.sample.text.length}`;
    textEl.textContent = d.sample.text || "（无内容）";
    return;
  }

  const cacheKey = `${targetRun}\0${fname}`;
  if (sampleCache.has(cacheKey)) {
    const txt = sampleCache.get(cacheKey);
    lastRenderedSampleKey = `${cacheKey}\0${txt.length}`;
    textEl.textContent = txt || "（无内容）";
    return;
  }

  textEl.textContent = "正在加载采样内容…";
  try {
    const r = await fetch(
      `/api/run/${encodeURIComponent(targetRun)}/samples/${encodeURIComponent(fname)}`
    );
    if (!r.ok) return;
    const text = await r.text();
    sampleCache.set(cacheKey, text);
    if (reqId !== sampleReqId || current !== targetRun || samplesFile !== fname) return;
    lastRenderedSampleKey = `${cacheKey}\0${text.length}`;
    textEl.textContent = text || "（无内容）";
  } catch { /* 忽略瞬时错误 */ }
}

function switchLogTab(tab) {
  if (logTab === tab) return;
  logTab = tab;
  logAutoFollow = true;
  const btnStdout = $("log-tab-stdout");
  const btnLaunch = $("log-tab-launch");
  if (btnStdout) btnStdout.classList.toggle("active", tab === "stdout");
  if (btnLaunch) btnLaunch.classList.toggle("active", tab === "launch");
  const followBtn = $("btn-log-follow");
  if (followBtn) followBtn.hidden = true;
  patchLog(current ? space.getDetail(current) : null, true);
}

function patchLog(d, force = false) {
  const el = $("log-text");
  if (!el) return;
  const followBtn = $("btn-log-follow");
  const lines = d && d.logs ? d.logs[logTab] : null;
  const len = lines ? lines.length : 0;
  const tail = len ? lines[len - 1] : "";
  const head = len ? lines[0] : "";
  const offset = d && d.logOffsets ? d.logOffsets[logTab] : "";
  const sig = `${logTab}|${len}|${offset}|${head.slice(0, 48)}|${tail.slice(-64)}`;
  if (!force && sig === lastLogSig) return;

  // 写入前实时检查是否接近底部（< 32px）；用户上翻查历史时绝不拽回底部
  const wasFirst = lastLogSig === "";
  const nearBottom = wasFirst || logAutoFollow
    || (el.scrollHeight - el.scrollTop - el.clientHeight) < 32;
  const prevTop = el.scrollTop;

  lastLogSig = sig;
  el.textContent = len ? lines.join("\n") : "（无日志）";

  if (nearBottom) {
    el.scrollTop = el.scrollHeight;
    logAutoFollow = true;
    if (followBtn) followBtn.hidden = true;
  } else {
    el.scrollTop = prevTop;
    if (followBtn) followBtn.hidden = false;
  }
}

function patchCheckpoints(name, ckpts, running, config) {
  const box = $("ckpt-list");
  if (!box) return;
  const list = Array.isArray(ckpts) ? ckpts : [];
  const last = list.length ? list[list.length - 1] : null;

  if (!list.length) {
    ckptRows.clear();
    if (!box.firstElementChild || !box.firstElementChild.classList.contains("empty-hint")
        || box.childElementCount !== 1) {
      box.innerHTML = '<div class="empty-hint">（无检查点）</div>';
    }
  } else {
    // 清理占位节点
    const hint = box.querySelector(":scope > .empty-hint");
    if (hint) hint.remove();

    const alive = new Set();
    for (let i = 0; i < list.length; i++) {
      const c = list[i];
      alive.add(c.name);
      let entry = ckptRows.get(c.name);
      if (!entry) {
        const row = document.createElement("div");
        row.className = "row-item";
        row.dataset.key = c.name;

        const info = document.createElement("div");
        info.className = "grow mono";
        const nameEl = document.createElement("span");
        const metaEl = document.createElement("span");
        metaEl.className = "sub tabular";
        metaEl.style.marginLeft = "8px";
        metaEl.style.whiteSpace = "nowrap";
        info.append(nameEl, metaEl);

        const delBtn = document.createElement("button");
        delBtn.type = "button";
        delBtn.className = "btn small danger";
        delBtn.textContent = "删除";
        entry = { row, nameEl, metaEl, delBtn, ckpt: c, runName: name };
        delBtn.addEventListener("click", () => deleteCheckpoint(entry.runName, entry.ckpt));

        row.append(info, delBtn);
        ckptRows.set(c.name, entry);
      }
      entry.ckpt = c;
      entry.runName = name;
      if (entry.nameEl.textContent !== c.name) entry.nameEl.textContent = c.name;
      const metaText = `step ${c.step != null ? Number(c.step).toLocaleString("en-US") : "?"}`
        + ` · ${fmtBytes(c.size)} · ${timeAgo(c.mtime)}`;
      if (entry.metaEl.textContent !== metaText) entry.metaEl.textContent = metaText;
      entry.delBtn.disabled = running;
      entry.delBtn.title = running ? "训练运行中不可删除检查点" : `删除检查点 ${c.name}`;

      // 按目标顺序原地复用，不销毁已有节点
      const expected = box.children[i];
      if (expected !== entry.row) {
        box.insertBefore(entry.row, expected || null);
      }
    }
    for (const [key, entry] of ckptRows) {
      if (!alive.has(key)) {
        entry.row.remove();
        ckptRows.delete(key);
      }
    }
  }

  const saveEvery = config && config.checkpoint && config.checkpoint.save_every;
  const tip = last
    ? ""
    : (running && saveEvery
      ? `等待首个检查点（每 ${saveEvery} 步保存）`
      : "暂无检查点（需至少保存一个检查点后可用）");
  for (const id of ["btn-generate", "btn-generate-ckpt", "btn-sample-latest", "btn-eval-latest"]) {
    const btn = $(id);
    if (!btn) continue;
    btn.hidden = false;
    btn.disabled = !last;
    btn.title = tip;
  }
}

function patchFiles(files) {
  const box = $("run-files");
  if (!box) return;
  lastFilesPath = files && files.path ? files.path : null;
  const entries = (files && files.entries) || [];

  if (!entries.length) {
    fileRows.clear();
    if (!box.firstElementChild || !box.firstElementChild.classList.contains("empty-hint")
        || box.childElementCount !== 1) {
      box.innerHTML = '<div class="empty-hint">（无文件）</div>';
    }
    return;
  }

  const hint = box.querySelector(":scope > .empty-hint");
  if (hint) hint.remove();

  const alive = new Set();
  for (let i = 0; i < entries.length; i++) {
    const e = entries[i];
    const key = (e.is_dir ? "d:" : "f:") + e.name;
    alive.add(key);
    let entry = fileRows.get(key);
    if (!entry) {
      const row = document.createElement("div");
      row.className = "row-item";
      row.dataset.key = key;
      const nameEl = document.createElement("span");
      nameEl.className = "grow mono";
      const sizeEl = document.createElement("span");
      sizeEl.className = "sub tabular";
      sizeEl.style.whiteSpace = "nowrap";
      row.append(nameEl, sizeEl);
      entry = { row, nameEl, sizeEl };
      fileRows.set(key, entry);
    }
    const label = e.is_dir ? `${e.name}/` : e.name;
    const sz = e.is_dir ? "目录" : fmtBytes(e.size);
    if (entry.nameEl.textContent !== label) entry.nameEl.textContent = label;
    if (entry.sizeEl.textContent !== sz) entry.sizeEl.textContent = sz;

    const expected = box.children[i];
    if (expected !== entry.row) {
      box.insertBefore(entry.row, expected || null);
    }
  }
  for (const [key, entry] of fileRows) {
    if (!alive.has(key)) {
      entry.row.remove();
      fileRows.delete(key);
    }
  }
}

function patchManualLog(d) {
  const el = $("manual-log");
  if (!el) return;
  const text = (d.low && d.low.manualLog) || "（暂无手动采样日志）";
  if (text === lastManualLogText) return;
  lastManualLogText = text;
  el.textContent = text;
}

function patchStatic(d) {
  const cfg = d.static && d.static.config;
  const cfgText = cfg && Object.keys(cfg).length ? JSON.stringify(cfg, null, 2) : "（无）";
  if (cfgText !== lastConfigSig) {
    lastConfigSig = cfgText;
    const pre = $("config-json");
    if (pre) pre.textContent = cfgText;
    const sum = $("config-summary");
    if (sum) sum.textContent = summarizeConfig(cfg);
  }

  const env = d.static && d.static.env;
  const envText = env && Object.keys(env).length ? JSON.stringify(env, null, 2) : "（无）";
  if (envText !== lastEnvSig) {
    lastEnvSig = envText;
    const pre = $("env-json");
    if (pre) pre.textContent = envText;
    const sum = $("env-summary");
    if (sum) sum.textContent = summarizeEnv(env);
  }
}

function summarizeConfig(cfg) {
  if (!cfg || !Object.keys(cfg).length) return "";
  const m = cfg.model || {};
  const t = cfg.train || {};
  const o = cfg.optim || {};
  const parts = [];
  if (m.arch) parts.push(m.arch);
  if (m.depth != null) parts.push(`d${m.depth}`);
  const seq = m.sequence_len ?? m.seq_len ?? t.seq_len;
  if (seq != null) parts.push(`seq ${seq}`);
  if (t.batch_tokens != null) parts.push(`batch ${fmtCount(t.batch_tokens)}`);
  const lr = o.lr ?? t.lr ?? o.matrix_lr;
  if (lr != null) parts.push(`lr ${lr}`);
  if (t.num_steps != null) parts.push(`${fmtCount(t.num_steps)} 步`);
  return parts.length ? parts.join(" · ") : "";
}

function summarizeEnv(env) {
  if (!env || !Object.keys(env).length) return "";
  const parts = [];
  const gpu = env.gpu || env.device_name || (env.cuda && env.cuda.device_name);
  if (gpu) parts.push(String(gpu));
  const torchVer = env.torch || env.torch_version;
  if (torchVer) parts.push(`PyTorch ${torchVer}`);
  const pyVer = env.python || env.python_version;
  if (pyVer) parts.push(`Python ${String(pyVer).split(" ")[0]}`);
  return parts.length ? parts.join(" · ") : "";
}

function setText(id, text) {
  const el = $(id);
  if (el && el.textContent !== text) el.textContent = text;
}

// ---------------------------------------------------------------------------
// 操作（全部改用 confirmDialog，零原生 confirm）
// ---------------------------------------------------------------------------

async function stopRun(name) {
  try {
    await postJSON(`/api/run/${encodeURIComponent(name)}/stop`);
    toast(`已发送停止请求：${name}`);
    return true;
  } catch (e) {
    toast(`停止失败：${e.message}`, "error");
    return false;
  }
}

async function killRun(name) {
  const ok = await confirmDialog({
    title: "强制终止训练",
    message: `确认强制终止「${name}」的训练进程？`,
    detail: "仅在优雅停止无效时使用；尚未落盘的训练进度将会丢失。",
    confirmText: "强制终止",
    danger: true,
  });
  if (!ok) return false;
  try {
    await postJSON(`/api/run/${encodeURIComponent(name)}/stop`, { force: true });
    toast(`已强制终止：${name}`);
    return true;
  } catch (e) {
    toast(`强制终止失败：${e.message}`, "error");
    return false;
  }
}

async function deleteRun(name) {
  const ok = await confirmDialog({
    title: "永久删除训练",
    message: `确认删除「${name}」？`,
    detail: "该 run 目录（包含所有检查点、采样与日志）将被永久删除，不可恢复。",
    confirmText: "确认删除",
    danger: true,
  });
  if (!ok) return false;
  try {
    await delJSON(`/api/run/${encodeURIComponent(name)}`);
    toast(`已删除：${name}`);
    space.dropDetail(name);
    if (location.hash.startsWith("#/run/")) location.hash = "#/train";
    return true;
  } catch (e) {
    toast(`删除失败：${e.message}`, "error");
    return false;
  }
}

async function resumeRun(name) {
  const d = space.getDetail(name);
  const summary = findSummary(name);
  const ckpts = (d && d.low && d.low.checkpoints) || [];
  const lastStep = getLastCkptStep(ckpts);
  const targetSteps = getTargetSteps(summary, d);
  const ok = await confirmDialog({
    title: "续训确认",
    message: `从最新检查点继续训练「${name}」？`,
    detail: `当前进度：step ${lastStep != null ? lastStep.toLocaleString("en-US") : "?"}`
      + (targetSteps != null ? ` / ${targetSteps.toLocaleString("en-US")}` : "")
      + "。空闲时立即启动，忙时加入训练队列。",
    confirmText: "提交续训",
  });
  if (!ok) return;
  try {
    await postJSON(`/api/run/${encodeURIComponent(name)}/resume`);
    toast(`已提交续训任务：${name}`);
    if (current === name && d) patchHeader(name, findSummary(name), d);
  } catch (e) {
    toast(`续训失败：${e.message}`, "error");
  }
}

async function deleteCheckpoint(runName, ckpt) {
  const ok = await confirmDialog({
    title: "删除检查点",
    message: `确认删除检查点 ${ckpt.name}？`,
    detail: `文件大小 ${fmtBytes(ckpt.size)}；删除后无法恢复。`,
    confirmText: "确认删除",
    danger: true,
  });
  if (!ok) return;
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

// ---------------------------------------------------------------------------
// 试跑抽屉（检查点选择 / 快捷提示词 / Ctrl+Enter / 中断流 / 复制与清空）
// ---------------------------------------------------------------------------

function populateCkptSelect(sel, ckpts) {
  sel.innerHTML = "";
  const list = Array.isArray(ckpts) ? [...ckpts].reverse() : [];
  if (!list.length) {
    const opt = document.createElement("option");
    opt.value = "";
    opt.textContent = "最新检查点（自动）";
    sel.appendChild(opt);
    return;
  }
  for (let i = 0; i < list.length; i++) {
    const c = list[i];
    const opt = document.createElement("option");
    // 对齐 src/generate.py:77-80：相对 run_dir 传 checkpoints/<name>
    opt.value = `checkpoints/${c.name}`;
    const stepStr = c.step != null ? `step ${Number(c.step).toLocaleString("en-US")}` : "step ?";
    const tag = i === 0 ? "（最新）" : "";
    opt.textContent = `${c.name}${tag} · ${stepStr} · ${fmtBytes(c.size)}`;
    sel.appendChild(opt);
  }
}

function openGenerate(name) {
  let abortCtrl = null;

  openDrawer(`试跑 · ${name}`, (body, token) => {
    const myToken = token || getDrawerToken();
    const act = space.getDomain("activity");
    const isActiveRun = Boolean(act && act.by_run && act.by_run[name]);
    const cachedDetail = space.getDetail(name);
    const cachedCkpts = (cachedDetail && cachedDetail.low && cachedDetail.low.checkpoints) || [];

    body.innerHTML = `
      <div class="f-grid">
        <div class="alert-warn" id="g-note"${isActiveRun ? "" : " hidden"}>该训练正在进行 —— 试跑生成与训练共享 GPU，响应可能略慢。</div>
        <div class="form-rows">
          <label class="span2">检查点
            <select id="g-ckpt"></select>
          </label>
          <label class="span2 gen-label">提示词（Ctrl+Enter 快速生成）
            <div class="gen-presets" id="g-presets"></div>
            <textarea id="g-prompt" rows="3"
              placeholder="输入一段文本，模型会接着往下写（例如：人工智能的未来）"></textarea>
          </label>
          <label>生成长度 (max_new_tokens)
            <input id="g-max" type="number" min="1" max="2000" value="120">
          </label>
          <label>温度 (temperature)
            <input id="g-temp" type="number" min="0" max="5" step="0.1" value="0.8">
          </label>
          <label>采样截断 (top_k)
            <input id="g-topk" type="number" min="1" value="50">
          </label>
        </div>
        <div class="row">
          <button type="button" id="g-submit" class="btn primary">生成</button>
          <button type="button" id="g-stop" class="btn danger" hidden>停止生成</button>
          <button type="button" id="g-copy" class="btn small">复制结果</button>
          <button type="button" id="g-clear" class="btn small">清空</button>
          <span id="g-status" class="sub grow"></span>
        </div>
        <pre id="g-out" class="mono gen-out code-block empty"></pre>
      </div>`;

    const ckptSel = $("g-ckpt");
    const presetsBox = $("g-presets");
    const promptEl = $("g-prompt");
    const submitBtn = $("g-submit");
    const stopBtn = $("g-stop");
    const copyBtn = $("g-copy");
    const clearBtn = $("g-clear");
    const statusEl = $("g-status");
    const outEl = $("g-out");

    let hasOutput = false;
    let outputText = "";

    const showEmptyOut = () => {
      hasOutput = false;
      outputText = "";
      outEl.textContent = GEN_EMPTY_HINT;
      outEl.classList.add("empty");
    };
    showEmptyOut();

    populateCkptSelect(ckptSel, cachedCkpts);
    if (!cachedCkpts.length) {
      getJSON(`/api/run/${encodeURIComponent(name)}/checkpoints`).then((list) => {
        if (getDrawerToken() !== myToken) return;
        populateCkptSelect(ckptSel, list);
      }).catch(() => { /* 保留默认最新检查点项 */ });
    }

    for (const p of GEN_PRESETS) {
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = "btn small";
      btn.textContent = p.label;
      btn.addEventListener("click", () => {
        promptEl.value = p.prompt;
        promptEl.focus();
      });
      presetsBox.appendChild(btn);
    }

    const setBusy = (busy) => {
      submitBtn.disabled = busy;
      stopBtn.hidden = !busy;
      ckptSel.disabled = busy;
    };

    const runGenerate = async () => {
      if (submitBtn.disabled) return;
      const prompt = promptEl.value.trim();
      if (!prompt) {
        toast("请输入提示词", "error");
        promptEl.focus();
        return;
      }
      const ctrl = new AbortController();
      abortCtrl = ctrl;
      setBusy(true);
      statusEl.textContent = "生成中…（首次加载检查点约需 1~5 秒）";
      hasOutput = false;
      outputText = "";
      outEl.classList.remove("empty");
      outEl.textContent = "";

      const rawMax = Number($("g-max").value);
      const rawTemp = $("g-temp").value.trim();
      const parsedTemp = rawTemp === "" ? 0.8 : Number(rawTemp);
      const rawTopk = Number($("g-topk").value);
      const payload = {
        prompt,
        max_new_tokens: Math.max(1, Math.min(2000, Math.round(Number.isFinite(rawMax) && rawMax > 0 ? rawMax : 120))),
        temperature: Math.max(0, Math.min(5, Number.isFinite(parsedTemp) ? parsedTemp : 0.8)),
        top_k: Math.max(1, Math.round(Number.isFinite(rawTopk) && rawTopk >= 1 ? rawTopk : 50)),
      };
      if (ckptSel.value) payload.checkpoint = ckptSel.value;

      try {
        await postStream(`/api/run/${encodeURIComponent(name)}/generate_stream`, payload, (ev) => {
          if (getDrawerToken() !== myToken) return;
          if (ev.event === "start") {
            statusEl.textContent = `已加载 ${ev.checkpoint}（step ${ev.step}）—— 生成中…`;
          } else if (ev.event === "token") {
            hasOutput = true;
            outputText += ev.text;
            outEl.textContent = outputText;
            outEl.scrollTop = outEl.scrollHeight;
          } else if (ev.event === "done") {
            if (typeof ev.output === "string") {
              hasOutput = true;
              outputText = ev.output;
              outEl.textContent = outputText;
            }
            statusEl.textContent =
              `${ev.output_tokens} token · ${ev.elapsed_s}s · ${ev.checkpoint}（step ${ev.step}）`;
          } else if (ev.event === "error") {
            throw new Error(ev.message || "生成失败");
          }
        }, { signal: ctrl.signal });
      } catch (e) {
        if (getDrawerToken() !== myToken) return;
        if (e && e.name === "AbortError") {
          statusEl.textContent = hasOutput ? "已停止生成（保留已输出内容）" : "已停止生成";
          if (!hasOutput) showEmptyOut();
        } else {
          statusEl.textContent = "";
          if (!hasOutput) showEmptyOut();
          toast(`生成失败：${e.message}`, "error");
        }
      } finally {
        if (abortCtrl === ctrl) abortCtrl = null;
        if (getDrawerToken() === myToken) setBusy(false);
      }
    };

    submitBtn.addEventListener("click", () => { void runGenerate(); });
    stopBtn.addEventListener("click", () => {
      if (abortCtrl) abortCtrl.abort();
    });
    promptEl.addEventListener("keydown", (e) => {
      if ((e.ctrlKey || e.metaKey) && e.key === "Enter") {
        e.preventDefault();
        void runGenerate();
      }
    });
    copyBtn.addEventListener("click", async () => {
      if (!hasOutput || !outputText) {
        toast("暂无可复制的生成结果");
        return;
      }
      try {
        await navigator.clipboard.writeText(outputText);
        toast("已复制生成结果");
      } catch {
        toast("复制失败，请手动选中文本复制", "error");
      }
    });
    clearBtn.addEventListener("click", () => {
      if (abortCtrl) abortCtrl.abort();
      statusEl.textContent = "";
      showEmptyOut();
    });

    try { promptEl.focus({ preventScroll: true }); } catch { /* ignore */ }
  }, {
    size: "default",
    onClose: () => {
      if (abortCtrl) {
        abortCtrl.abort();
        abortCtrl = null;
      }
    },
  });
}
