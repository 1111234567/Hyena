// 控制台入口：装配、推送连接、缓存空间、工作流程导航（数据 → 词表 → 预训练 → 后训练）。
import { $, initDrawer } from "./ui.js";
import { initStream } from "./stream.js";
import * as space from "./space.js";
import { initActivityBar, renderActivity } from "./activity-bar.js";
import { initDataPanel, renderDataView, renderVocabView, onVocabViewShown } from "./data-panel.js";
import { initRunsPanel, renderRunsPanel } from "./runs-panel.js";
import { initRunDetail, openRunDetail, applyDetailFrame,
         rerenderDetail, clearDetail } from "./run-detail.js";
import { initLaunchDrawer, openLaunch, openEncodeDrawer, openDataManage,
         openDerivedDetail, openTokenizerDetail, openSourceDetail,
         openTokTrainDrawer } from "./launch-drawer.js";
import { initCompareView, openCompare } from "./compare-view.js";
import { initMonitor, renderMonitor } from "./monitor.js";
import { initNotify, processSnapshot } from "./notify.js";
import { initQueuePanel, renderQueuePanel } from "./queue-panel.js";

const state = {
  view: "view-train",
  mode: "list",       // view-train 内部：list | detail | compare
  current: null,
};

const VIEWS = ["view-data", "view-vocab", "view-train", "view-post"];

// ---------------------------------------------------------------------------
// 视图切换（左侧工作流程导航；view-train 内部再分三模式）
// ---------------------------------------------------------------------------

/** 离开详情视图时：冷 run（非运行中）清理其缓存（运行中保留——数据持续流入）。 */
function closeDetailIfCold() {
  if (state.mode !== "detail" || !state.current) return;
  const runs = space.getDomain("runs") || [];
  const r = runs.find((x) => x.name === state.current);
  const cold = !r || r.status !== "running";
  if (cold) space.dropDetail(state.current);
}

function showView(view) {
  if (view !== "view-train") closeDetailIfCold();
  state.view = view;
  for (const v of VIEWS) $(v).hidden = v !== view;
  for (const b of document.querySelectorAll("#side-nav .nav-item[data-view]")) {
    b.classList.toggle("active", b.dataset.view === view);
  }
  if (view === "view-vocab") onVocabViewShown();
}

function showList() {
  closeDetailIfCold();
  state.mode = "list";
  state.current = null;
  $("mode-list").hidden = false;
  $("mode-detail").hidden = true;
  $("mode-compare").hidden = true;
  clearDetail();
  renderRunsList();
}

function showDetail(name) {
  if (state.current !== name) closeDetailIfCold();
  state.mode = "detail";
  state.current = name;
  $("mode-list").hidden = true;
  $("mode-detail").hidden = false;
  $("mode-compare").hidden = true;
  renderRunsList();
  openRunDetail(name, space.getDomain("runs") || []);
}

function showCompare(names) {
  if (names.length < 2) return showList();
  closeDetailIfCold();
  state.mode = "compare";
  state.current = null;
  $("mode-list").hidden = true;
  $("mode-detail").hidden = true;
  $("mode-compare").hidden = false;
  clearDetail();
  renderRunsList();
  openCompare(names);
}

function routeFromHash() {
  const h = location.hash;
  const m = h.match(/^#\/run\/(.+)$/);
  if (m) {
    showView("view-train");
    showDetail(decodeURIComponent(m[1]));
    return;
  }
  const c = h.match(/^#\/compare\/(.+)$/);
  if (c) {
    showView("view-train");
    showCompare(c[1].split(",").map(decodeURIComponent).filter(Boolean));
    return;
  }
  if (h === "#/data") { showView("view-data"); return; }
  if (h === "#/vocab") { showView("view-vocab"); return; }
  if (h === "#/post") { showView("view-post"); return; }
  showView("view-train");
  showList();
}

function initSideNav() {
  const nav = $("side-nav");
  nav.addEventListener("click", (e) => {
    const item = e.target.closest(".nav-item[data-view]");
    if (!item) return;
    const target = "#/" + item.dataset.view.replace("view-", "");
    if (location.hash === target) routeFromHash();
    else location.hash = target;
  });
}

// ---------------------------------------------------------------------------
// 顶栏
// ---------------------------------------------------------------------------

function renderDisk(disk) {
  const el = $("topbar-disk");
  if (!el) return;
  if (!disk || !disk.length) { el.textContent = ""; return; }
  el.innerHTML = "";
  disk.forEach((d, i) => {
    if (i > 0) el.append(" · ");
    const span = document.createElement("span");
    const freeGb = d.free / 1024 ** 3;
    span.textContent = `${d.drive} 可用 `
      + (freeGb >= 1024 ? `${(freeGb / 1024).toFixed(2)} TB` : `${freeGb.toFixed(0)} GB`);
    if (freeGb < 50) span.style.color = "var(--red)";
    el.appendChild(span);
  });
}

function updateGpu(gpu) {
  const el = $("topbar-gpu");
  if (!el) return;
  if (!gpu || !gpu.available || !gpu.gpus.length) {
    el.textContent = "";
    return;
  }
  const g = gpu.gpus[0];
  el.textContent = `GPU ${g.util}% · ${(g.mem_used / 1024).toFixed(1)}/${(g.mem_total / 1024).toFixed(0)}G · ${g.temp}°C`;
}

function renderConn(status) {
  const el = $("topbar-conn");
  if (!el) return;
  if (status === "connected") {
    el.textContent = "● 已连接";
    el.className = "conn-ok";
  } else if (status === "connecting") {
    el.textContent = "○ 连接中…";
    el.className = "conn-wait";
  } else {
    el.textContent = "○ 重连中…";
    el.className = "conn-wait";
  }
}

function renderNavSubs() {
  const jobs = (space.getDomain("activity") || { jobs: [] }).jobs || [];
  const ov = space.getDomain("overview") || {};
  const sources = ov.sources || [];
  const derived = ov.derived || [];
  const tokenizers = ov.tokenizers || [];
  const tokRunning = jobs.some((j) => j.type === "tok_train")
    || tokenizers.some((t) => t.status === "running");
  const readyTokCount = tokenizers.filter((t) => t.status !== "running").length;
  const runs = space.getDomain("runs") || [];
  $("nav-data-sub").textContent =
    `${sources.length} 个数据集 · ${derived.length} 个编码产物`;
  $("nav-vocab-sub").textContent = tokRunning
    ? `${readyTokCount} 个词表 · 训练中`
    : `${readyTokCount} 个词表`;
  const running = runs.filter((r) => r.status === "running").length;
  $("nav-train-sub").textContent =
    `${running} 个进行中 · ${runs.length} 条记录`;
}

// ---------------------------------------------------------------------------
// 渲染调度（订阅空间：数据到达即重渲对应视图；不再轮询）
// ---------------------------------------------------------------------------

function renderRunsList() {
  renderRunsPanel(space.getDomain("runs") || [],
                  state.mode === "detail" ? state.current : null);
}

function renderActivityBar() {
  renderActivity(space.getDomain("activity") || { jobs: [] },
                 space.getDomain("runs") || [],
                 space.getDomain("monitor") || null);
}

function notifySnapshot() {
  const ov = space.getDomain("overview") || {};
  processSnapshot(space.getDomain("activity") || { jobs: [] },
                  space.getDomain("runs") || [],
                  ov.derived || []);
}

function renderVocab() {
  const ov = space.getDomain("overview") || {};
  const jobs = (space.getDomain("activity") || { jobs: [] }).jobs || [];
  renderVocabView(ov.tokenizers || [], jobs);
}

const RENDERERS = {
  activity: () => {
    renderActivityBar();
    renderVocab();
    renderNavSubs();
    notifySnapshot();
  },
  runs: () => {
    renderActivityBar();
    renderRunsList();
    renderNavSubs();
    notifySnapshot();
    if (state.mode === "detail" && state.current) {
      rerenderDetail(space.getDomain("runs") || []);
    }
  },
  overview: () => {
    const ov = space.getDomain("overview") || {};
    renderDataView(ov.derived || [], ov.sources || []);
    renderVocab();
    renderDisk(ov.disk);
    renderNavSubs();
    notifySnapshot();
  },
  queue: () => {
    renderQueuePanel(space.getDomain("queue") || { items: [], busy: false });
  },
  monitor: () => {
    renderActivityBar();
    renderMonitor(space.getDomain("monitor"));
  },
  gpu: () => {
    updateGpu(space.getDomain("gpu"));
  },
};

// ---------------------------------------------------------------------------
// 推送帧处理
// ---------------------------------------------------------------------------

function handleFrame(event, data) {
  if (event === "snapshot") {
    space.applyDomains((data && data.domains) || {});
    return;
  }
  if (event === "update") {
    space.setDomain(data.domain, data.data);
    return;
  }
  if (event === "rebuild") {
    space.resetAll();                  // 全量重建：清详情缓存（域由随后快照替换）
    return;
  }
  if (event === "run-metrics" || event === "run-log" || event === "run-files"
      || event === "run-static" || event === "run-sample") {
    applyDetailFrame(event, data);
  }
}

function handleStatus(status) {
  renderConn(status);
}

// ---------------------------------------------------------------------------
// 装配
// ---------------------------------------------------------------------------

initDrawer();
initSideNav();

for (const [name, fn] of Object.entries(RENDERERS)) {
  space.onDomain(name, fn);
}

initActivityBar({
  onOpenRun: (name) => { location.hash = `#/run/${encodeURIComponent(name)}`; },
  onOpenDerived: (name) => openDerivedDetail(name),
  onOpenVocab: () => {
    if (location.hash === "#/vocab") showView("view-vocab");
    else location.hash = "#/vocab";
  },
});

initRunsPanel({
  onOpen: (name) => { location.hash = `#/run/${encodeURIComponent(name)}`; },
  onCompare: (names) => {
    location.hash = `#/compare/${names.map(encodeURIComponent).join(",")}`;
  },
});

initCompareView({
  onClose: () => showList(),
});

initRunDetail({
  onClose: () => showList(),
});

initDataPanel({
  onOpenDerived: (name) => openDerivedDetail(name),
  onOpenSource: (name) => openSourceDetail(name),
  onOpenTokenizer: (name) => openTokenizerDetail(name),
});

initLaunchDrawer({
  onStarted: (name) => { location.hash = `#/run/${encodeURIComponent(name)}`; },
});

$("btn-new-run").addEventListener("click", () => openLaunch());
$("btn-encode").addEventListener("click", () => openEncodeDrawer());
$("btn-data-manage").addEventListener("click", () => openDataManage());
$("btn-tok-train").addEventListener("click", () => openTokTrainDrawer());

window.addEventListener("hashchange", routeFromHash);

initMonitor();
initNotify();
initQueuePanel({ onAddTask: () => openLaunch() });

initStream({
  onFrame: handleFrame,
  onStatus: handleStatus,
});

routeFromHash();                 // 先出壳：框架先显示（数据未到也能切换视图）
if (window.__mtBoot) window.__mtBoot.ok = true;   // 加载成功标记（供加载监测）
try { sessionStorage.removeItem("mt-boot-retried"); } catch { /* 存储不可用：忽略 */ }
