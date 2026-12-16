// 控制台入口：装配、推送连接、缓存空间、工作流程导航（数据 → 词表 → 预训练 → 后训练）。
import { $, initDrawer } from "./ui.js";
import { initStream } from "./stream.js";
import * as space from "./space.js";
import { initActivityBar, renderActivity } from "./activity-bar.js";
import {
  initDataPanel, renderDataView, renderVocabView,
  onVocabViewShown, focusLabTokenizer,
} from "./data-panel.js";
import { initRunsPanel, renderRunsPanel } from "./runs-panel.js";
import {
  initRunDetail, openRunDetail, applyDetailFrame,
  rerenderDetail, clearDetail,
} from "./run-detail.js";
import {
  initLaunchDrawer, openLaunch, openEncodeDrawer, openDataManage,
  openDerivedDetail, openTokenizerDetail, openSourceDetail,
  openTokTrainDrawer,
} from "./launch-drawer.js";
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
const dirtyViews = new Set();          // "view-data" | "view-vocab" | "train-list" | "queue"

let runsListRendered = false;
let queueRendered = false;
let queueUserPref = null;              // null（自动）| "open"（手动展开）| "closed"（手动关闭）
let waitingDetailForRuns = null;       // 首次 runs snapshot 未到达前等待判冷/热路径的 run 名
let pendingRebuildReload = false;      // rebuild 后待新 snapshot 抵达时重拉冷 run 详情
let pendingFocusTok = null;            // 从活跃条跳去 #/vocab 后需聚焦的词表名

// ---------------------------------------------------------------------------
// 视图与滚动管理（惰性脏渲染门控 + 切页复位滚动条）
// ---------------------------------------------------------------------------

function resetMainScroll() {
  const main = $("main-panel");
  if (main) main.scrollTop = 0;
}

/** 离开详情视图时：冷 run（非运行中）清理其缓存（运行中保留——数据持续流入）。 */
function closeDetailIfCold() {
  if (state.mode !== "detail" || !state.current) return;
  const runs = space.getDomain("runs") || [];
  const r = runs.find((x) => x.name === state.current);
  const cold = !r || r.status !== "running";
  if (cold) space.dropDetail(state.current);
}

function showView(view) {
  if (view !== "view-train") {
    if (state.mode === "detail") {
      closeDetailIfCold();
      clearDetail();                   // 暂停隐藏详情页渲染，避免向 clientWidth=0 画布重绘
      waitingDetailForRuns = null;
    }
    state.mode = "list";
    state.current = null;
  }

  state.view = view;
  for (const v of VIEWS) {
    const el = $(v);
    if (el) el.hidden = v !== view;
  }
  for (const b of document.querySelectorAll("#side-nav .nav-item[data-view]")) {
    b.classList.toggle("active", b.dataset.view === view);
  }

  resetMainScroll();

  if (view === "view-data" && dirtyViews.has("view-data")) {
    dirtyViews.delete("view-data");
    renderData();
  } else if (view === "view-vocab") {
    if (dirtyViews.has("view-vocab")) {
      dirtyViews.delete("view-vocab");
      renderVocab();
    }
    onVocabViewShown();
  }
}

function showList() {
  const prevMode = state.mode;
  closeDetailIfCold();
  waitingDetailForRuns = null;
  state.mode = "list";
  state.current = null;
  const listEl = $("mode-list");
  const detailEl = $("mode-detail");
  const cmpEl = $("mode-compare");
  if (listEl) listEl.hidden = false;
  if (detailEl) detailEl.hidden = true;
  if (cmpEl) cmpEl.hidden = true;
  clearDetail();
  resetMainScroll();
  if (dirtyViews.has("train-list") || prevMode !== "list" || !runsListRendered) {
    dirtyViews.delete("train-list");
    renderRunsList();
  }
}

function showDetail(name) {
  if (state.current !== name) closeDetailIfCold();
  state.mode = "detail";
  state.current = name;
  const listEl = $("mode-list");
  const detailEl = $("mode-detail");
  const cmpEl = $("mode-compare");
  if (listEl) listEl.hidden = true;
  if (detailEl) detailEl.hidden = false;
  if (cmpEl) cmpEl.hidden = true;
  dirtyViews.add("train-list");        // 隐藏列表不重渲，返回时再刷
  resetMainScroll();

  if (!space.hasDomain("runs")) {
    // 首次 runs snapshot 尚未到达：先交由 openRunDetail 清屏占位并等待快照，待首帧抵达后再精确重判冷/热路径
    waitingDetailForRuns = name;
    openRunDetail(name, []);
    return;
  }
  waitingDetailForRuns = null;
  openRunDetail(name, space.getDomain("runs") || []);
}

function showCompare(names) {
  if (names.length < 2) {
    history.replaceState(null, "", "#/train");
    showList();
    return;
  }
  closeDetailIfCold();
  waitingDetailForRuns = null;
  state.mode = "compare";
  state.current = null;
  const listEl = $("mode-list");
  const detailEl = $("mode-detail");
  const cmpEl = $("mode-compare");
  if (listEl) listEl.hidden = true;
  if (detailEl) detailEl.hidden = true;
  if (cmpEl) cmpEl.hidden = false;
  clearDetail();
  dirtyViews.add("train-list");
  resetMainScroll();
  openCompare(names);
}

function routeFromHash() {
  const h = location.hash;
  if (!h || h === "#" || h === "#/") {
    pendingFocusTok = null;
    history.replaceState(null, "", "#/train");
    showView("view-train");
    showList();
    return;
  }
  const m = h.match(/^#\/run\/(.+)$/);
  if (m) {
    pendingFocusTok = null;
    showView("view-train");
    showDetail(decodeURIComponent(m[1]));
    return;
  }
  const c = h.match(/^#\/compare\/(.+)$/);
  if (c) {
    pendingFocusTok = null;
    const names = c[1].split(",").map(decodeURIComponent).filter(Boolean);
    showView("view-train");
    showCompare(names);
    return;
  }
  if (h === "#/data") {
    pendingFocusTok = null;
    showView("view-data");
    return;
  }
  if (h === "#/vocab") {
    showView("view-vocab");
    if (pendingFocusTok) {
      const tok = pendingFocusTok;
      pendingFocusTok = null;
      focusLabTokenizer(tok);
    }
    return;
  }
  if (h === "#/post") {
    pendingFocusTok = null;
    showView("view-post");
    return;
  }
  if (h === "#/train") {
    pendingFocusTok = null;
    showView("view-train");
    showList();
    return;
  }
  // 未知哈希回退至默认路由 #/train
  pendingFocusTok = null;
  history.replaceState(null, "", "#/train");
  showView("view-train");
  showList();
}

function initSideNav() {
  const nav = $("side-nav");
  if (!nav) return;
  nav.addEventListener("click", (e) => {
    const item = e.target.closest(".nav-item[data-view]");
    if (!item || item.disabled) return;
    const target = "#/" + item.dataset.view.replace("view-", "");
    if (location.hash === target) routeFromHash();
    else location.hash = target;
  });
}

// ---------------------------------------------------------------------------
// 队列栏展开/收起联动（空队列自动收起；有运行/排队任务到达时自动展开）
// ---------------------------------------------------------------------------

function isQueueOpen() {
  const wb = $("workbench");
  return Boolean(wb && !wb.classList.contains("queue-collapsed"));
}

function setQueueOpen(open) {
  const wb = $("workbench");
  const toggleBtn = $("btn-queue-toggle");
  if (wb) wb.classList.toggle("queue-collapsed", !open);
  if (toggleBtn) {
    toggleBtn.classList.toggle("active", Boolean(open));
    toggleBtn.setAttribute("aria-expanded", String(Boolean(open)));
  }
  if (open && (dirtyViews.has("queue") || !queueRendered)) {
    dirtyViews.delete("queue");
    queueRendered = true;
    renderQueuePanel(space.getDomain("queue") || { items: [], busy: false });
  }
}

function syncQueueVisibility(data) {
  const items = (data && Array.isArray(data.items)) ? data.items : [];
  const activeCount = items.filter((it) => it && (it.status === "running" || it.status === "queued")).length;

  const badge = $("queue-count");
  if (badge) {
    badge.hidden = activeCount === 0;
    badge.textContent = activeCount > 99 ? "99+" : String(activeCount);
  }
  const toggleBtn = $("btn-queue-toggle");
  if (toggleBtn) {
    toggleBtn.title = items.length
      ? `展开/收起任务队列（${activeCount} 活跃 / ${items.length} 条记录）`
      : "展开/收起任务队列";
  }

  if (activeCount > 0) {
    if (queueUserPref !== "closed") setQueueOpen(true);
  } else if (items.length === 0) {
    if (queueUserPref === "closed") queueUserPref = null;
    if (queueUserPref !== "open") setQueueOpen(false);
  } else if (queueUserPref === null) {
    setQueueOpen(false);
  }
}

function initQueueControls() {
  const toggleBtn = $("btn-queue-toggle");
  const closeBtn = $("btn-queue-close");
  if (toggleBtn) {
    toggleBtn.setAttribute("aria-expanded", String(isQueueOpen()));
    toggleBtn.classList.toggle("active", isQueueOpen());
    toggleBtn.addEventListener("click", () => {
      if (isQueueOpen()) {
        queueUserPref = "closed";
        setQueueOpen(false);
      } else {
        queueUserPref = "open";
        setQueueOpen(true);
      }
    });
  }
  if (closeBtn) {
    closeBtn.addEventListener("click", () => {
      queueUserPref = "closed";
      setQueueOpen(false);
    });
  }
}

// ---------------------------------------------------------------------------
// 顶栏与侧栏副标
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
  if (!gpu || !gpu.available || !Array.isArray(gpu.gpus) || !gpu.gpus.length) {
    el.textContent = "";
    el.hidden = true;
    return;
  }
  const g = gpu.gpus[0];
  const extra = gpu.gpus.length > 1 ? ` (+${gpu.gpus.length - 1})` : "";
  el.textContent = `GPU ${g.util}% · ${(g.mem_used / 1024).toFixed(1)}/${(g.mem_total / 1024).toFixed(0)}G · ${g.temp}°C${extra}`;
  el.title = g.name || "GPU 状态";
  el.hidden = false;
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
  const dataSub = $("nav-data-sub");
  const vocabSub = $("nav-vocab-sub");
  const trainSub = $("nav-train-sub");
  if (dataSub) dataSub.textContent = `${sources.length} 个数据集 · ${derived.length} 个编码产物`;
  if (vocabSub) {
    vocabSub.textContent = tokRunning
      ? `${readyTokCount} 个词表 · 训练中`
      : `${readyTokCount} 个词表`;
  }
  const running = runs.filter((r) => r.status === "running").length;
  if (trainSub) trainSub.textContent = `${running} 个进行中 · ${runs.length} 条记录`;
}

// ---------------------------------------------------------------------------
// 渲染调度（订阅空间 + 可见视图惰性门控：后台隐藏页只标脏，切入时再渲染）
// ---------------------------------------------------------------------------

function renderRunsList() {
  runsListRendered = true;
  renderRunsPanel(space.getDomain("runs") || [],
                  state.mode === "detail" ? state.current : null);
}

function renderRunsListIfVisible() {
  if (state.view === "view-train" && state.mode === "list") {
    dirtyViews.delete("train-list");
    renderRunsList();
  } else {
    dirtyViews.add("train-list");
  }
}

function renderData() {
  const ov = space.getDomain("overview") || {};
  renderDataView(ov.derived || [], ov.sources || []);
}

function renderDataIfVisible() {
  if (state.view === "view-data") {
    dirtyViews.delete("view-data");
    renderData();
  } else {
    dirtyViews.add("view-data");
  }
}

function renderVocab() {
  const ov = space.getDomain("overview") || {};
  const jobs = (space.getDomain("activity") || { jobs: [] }).jobs || [];
  renderVocabView(ov.tokenizers || [], jobs);
}

function renderVocabIfVisible() {
  if (state.view === "view-vocab") {
    dirtyViews.delete("view-vocab");
    renderVocab();
  } else {
    dirtyViews.add("view-vocab");
  }
}

function renderQueueIfVisible() {
  if (isQueueOpen()) {
    dirtyViews.delete("queue");
    queueRendered = true;
    renderQueuePanel(space.getDomain("queue") || { items: [], busy: false });
  } else {
    dirtyViews.add("queue");
  }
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
                  ov.derived || [],
                  ov.tokenizers || []);
}

const RENDERERS = {
  activity: () => {
    renderActivityBar();
    renderVocabIfVisible();
    renderNavSubs();
    notifySnapshot();
  },
  runs: () => {
    renderActivityBar();
    renderRunsListIfVisible();
    renderNavSubs();
    notifySnapshot();
    if (state.view === "view-train" && state.mode === "detail" && state.current) {
      const runs = space.getDomain("runs") || [];
      if (waitingDetailForRuns === state.current) {
        waitingDetailForRuns = null;
        openRunDetail(state.current, runs);
      } else {
        rerenderDetail(runs);
      }
    }
  },
  overview: () => {
    const ov = space.getDomain("overview") || {};
    renderDataIfVisible();
    renderVocabIfVisible();
    renderDisk(ov.disk);
    renderNavSubs();
    notifySnapshot();
  },
  queue: () => {
    const q = space.getDomain("queue") || { items: [], busy: false };
    syncQueueVisibility(q);
    renderQueueIfVisible();
  },
  monitor: () => {
    renderActivityBar();
    renderMonitor(space.getDomain("monitor"));
  },
  gpu: () => {
    updateGpu(space.getDomain("gpu"));
    renderMonitor(space.getDomain("monitor"));
  },
};

// ---------------------------------------------------------------------------
// 推送帧处理
// ---------------------------------------------------------------------------

function handleFrame(event, data) {
  if (event === "snapshot") {
    space.applyDomains((data && data.domains) || {});
    if (pendingRebuildReload) {
      pendingRebuildReload = false;
      if (state.view === "view-train" && state.mode === "detail" && state.current) {
        const runs = space.getDomain("runs") || [];
        const r = runs.find((x) => x.name === state.current);
        const cold = !r || r.status !== "running";
        const cached = space.getDetail(state.current);
        if (cold && (!cached || !cached.ready)) {
          clearDetail();
          openRunDetail(state.current, runs);
        }
      }
    }
    return;
  }
  if (event === "update") {
    space.setDomain(data.domain, data.data);
    return;
  }
  if (event === "rebuild") {
    space.resetAll();                  // 全量重建：清详情缓存（域由随后快照替换）
    pendingRebuildReload = true;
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
initQueueControls();
updateGpu(null);                       // 初始隐藏 #topbar-gpu，待可用数据抵达后再展示

for (const [name, fn] of Object.entries(RENDERERS)) {
  space.onDomain(name, fn);
}

initActivityBar({
  onOpenRun: (name) => { location.hash = `#/run/${encodeURIComponent(name)}`; },
  onOpenDerived: (name) => openDerivedDetail(name),
  onOpenVocab: (name) => {
    if (location.hash === "#/vocab") {
      showView("view-vocab");
      if (name) focusLabTokenizer(name);
    } else {
      pendingFocusTok = name || null;
      location.hash = "#/vocab";
    }
  },
});

initRunsPanel({
  onOpen: (name) => { location.hash = `#/run/${encodeURIComponent(name)}`; },
  onCompare: (names) => {
    location.hash = `#/compare/${names.map(encodeURIComponent).join(",")}`;
  },
});

initCompareView({
  onOpen: (name) => { location.hash = `#/run/${encodeURIComponent(name)}`; },
  onClose: () => {
    if (location.hash !== "#/train") location.hash = "#/train";
    else showList();
  },
});

initRunDetail({
  onClose: () => {
    if (location.hash !== "#/train") location.hash = "#/train";
    else showList();
  },
});

initDataPanel({
  onOpenDerived: (name) => openDerivedDetail(name),
  onOpenSource: (name) => openSourceDetail(name),
  onOpenTokenizer: (name) => openTokenizerDetail(name),
});

initLaunchDrawer({
  onStarted: (name) => { location.hash = `#/run/${encodeURIComponent(name)}`; },
});

const bindClick = (id, fn) => {
  const el = $(id);
  if (el) el.addEventListener("click", fn);
};
bindClick("btn-new-run", () => openLaunch());
bindClick("btn-encode", () => openEncodeDrawer());
bindClick("btn-data-manage", () => openDataManage());
bindClick("btn-tok-train", () => openTokTrainDrawer());

window.addEventListener("hashchange", routeFromHash);

initMonitor();
initNotify();
initQueuePanel({
  onAddTask: () => openLaunch(),
  onOpenRun: (name) => { location.hash = `#/run/${encodeURIComponent(name)}`; },
});

initStream({
  onFrame: handleFrame,
  onStatus: handleStatus,
});

routeFromHash();                 // 先出壳：框架先显示（数据未到也能切换视图）
if (window.__mtBoot) window.__mtBoot.ok = true;   // 加载成功标记（供加载监测）
try { sessionStorage.removeItem("mt-boot-retried"); } catch { /* 存储不可用：忽略 */ }
