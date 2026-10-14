// 控制台入口：装配、轮询、工作流程导航（数据 → 词表 → 预训练 → 后训练）。
import { getJSON } from "./api.js";
import { $, initDrawer } from "./ui.js";
import { initActivityBar, renderActivity } from "./activity-bar.js";
import { initDataPanel, renderDataView, renderVocabView } from "./data-panel.js";
import { initRunsPanel, renderRunsPanel } from "./runs-panel.js";
import { initRunDetail, openRunDetail, refreshRunDetail, clearDetail } from "./run-detail.js";
import { initLaunchDrawer, openLaunch, openEncodeDrawer, openDataManage,
         openDerivedDetail, openTokenizerDetail, openSourceDetail,
         openTokTrainDrawer } from "./launch-drawer.js";
import { initCompareView, openCompare } from "./compare-view.js";
import { initMonitor, pollMonitor, getLatestMonitor } from "./monitor.js";
import { initNotify, processSnapshot } from "./notify.js";
import { initQueuePanel, renderQueuePanel } from "./queue-panel.js";

const state = {
  activity: null,
  runs: [],
  derived: [],
  tokenizers: [],
  sources: [],
  view: "view-train",
  mode: "list",       // view-train 内部：list | detail | compare
  current: null,
};

const VIEWS = ["view-data", "view-vocab", "view-train", "view-post"];

// ---------------------------------------------------------------------------
// 视图切换（左侧工作流程导航；view-train 内部再分三模式）
// ---------------------------------------------------------------------------

function showView(view) {
  state.view = view;
  for (const v of VIEWS) $(v).hidden = v !== view;
  for (const b of document.querySelectorAll("#side-nav .nav-item[data-view]")) {
    b.classList.toggle("active", b.dataset.view === view);
  }
}

function showList() {
  state.mode = "list";
  state.current = null;
  $("mode-list").hidden = false;
  $("mode-detail").hidden = true;
  $("mode-compare").hidden = true;
  clearDetail();
  renderRunsPanel(state.runs, null);
}

function showDetail(name) {
  state.mode = "detail";
  state.current = name;
  $("mode-list").hidden = true;
  $("mode-detail").hidden = false;
  $("mode-compare").hidden = true;
  renderRunsPanel(state.runs, name);
  openRunDetail(name, state.runs);
}

function showCompare(names) {
  if (names.length < 2) return showList();
  state.mode = "compare";
  state.current = null;
  $("mode-list").hidden = true;
  $("mode-detail").hidden = true;
  $("mode-compare").hidden = false;
  clearDetail();
  renderRunsPanel(state.runs, null);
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
  if (!gpu || !gpu.available || !gpu.gpus.length) {
    el.textContent = "";
    return;
  }
  const g = gpu.gpus[0];
  el.textContent = `GPU ${g.util}% · ${(g.mem_used / 1024).toFixed(1)}/${(g.mem_total / 1024).toFixed(0)}G · ${g.temp}°C`;
}

function renderNavSubs() {
  const jobs = (state.activity && state.activity.jobs) || [];
  const tokRunning = jobs.some((j) => j.type === "tok_train");
  $("nav-data-sub").textContent =
    `${state.sources.length} 个数据集 · ${state.derived.length} 个编码产物`;
  $("nav-vocab-sub").textContent = tokRunning
    ? `${state.tokenizers.length} 个词表 · 训练中`
    : `${state.tokenizers.length} 个词表`;
  const running = state.runs.filter((r) => r.status === "running").length;
  $("nav-train-sub").textContent =
    `${running} 个进行中 · ${state.runs.length} 条记录`;
}

// ---------------------------------------------------------------------------
// 轮询
// ---------------------------------------------------------------------------

let ticking = false;

async function tick() {
  if (ticking) return;
  ticking = true;
  try {
    const [activity, runs, overview, queue] = await Promise.all([
      getJSON("/api/activity"),
      getJSON("/api/runs"),
      getJSON("/api/overview"),
      getJSON("/api/queue").catch(() => null),
    ]);
    state.activity = activity;
    state.runs = runs;
    state.derived = overview.derived || [];
    state.tokenizers = overview.tokenizers || [];
    state.sources = overview.sources || [];

    renderActivity(activity, runs, getLatestMonitor());
    processSnapshot(activity, runs, state.derived);
    renderQueuePanel(queue);
    renderNavSubs();
    renderDataView(state.derived, state.sources);
    renderVocabView(state.tokenizers);
    renderDisk(overview.disk);

    if (state.mode === "detail" && state.current) {
      renderRunsPanel(runs, state.current);
      refreshRunDetail(state.current, runs);
    } else if (state.mode === "list") {
      renderRunsPanel(runs, null);
    }

    try { updateGpu(await getJSON("/api/gpu")); } catch { /* GPU 查询失败忽略 */ }
  } catch { /* 服务未就绪：静默 */ }
  finally {
    ticking = false;
  }
}

// ---------------------------------------------------------------------------
// 装配
// ---------------------------------------------------------------------------

initDrawer();
initSideNav();

initActivityBar({
  onOpenRun: (name) => { location.hash = `#/run/${encodeURIComponent(name)}`; },
  onOpenDerived: (name) => openDerivedDetail(name),
  onChanged: () => tick(),
});

initRunsPanel({
  onOpen: (name) => { location.hash = `#/run/${encodeURIComponent(name)}`; },
  onCompare: (names) => {
    location.hash = `#/compare/${names.map(encodeURIComponent).join(",")}`;
  },
  onChanged: () => tick(),
});

initCompareView({
  onClose: () => showList(),
});

initRunDetail({
  onChanged: () => tick(),
  onClose: () => showList(),
});

initDataPanel({
  onOpenDerived: (name) => openDerivedDetail(name),
  onOpenSource: (name) => openSourceDetail(name),
  onOpenTokenizer: (name) => openTokenizerDetail(name),
});

initLaunchDrawer({
  onStarted: (name) => { location.hash = `#/run/${encodeURIComponent(name)}`; },
  onChanged: () => tick(),
});

$("btn-new-run").addEventListener("click", () => openLaunch());
$("btn-encode").addEventListener("click", () => openEncodeDrawer());
$("btn-data-manage").addEventListener("click", () => openDataManage());
$("btn-tok-train").addEventListener("click", () => openTokTrainDrawer());

window.addEventListener("hashchange", routeFromHash);

initMonitor();
initNotify();
initQueuePanel({ onAddTask: () => openLaunch() });

routeFromHash();                 // 先出壳：框架先显示（数据未到也能切换视图）
if (window.__mtBoot) window.__mtBoot.ok = true;   // 加载成功标记（供加载监测）
try { sessionStorage.removeItem("mt-boot-retried"); } catch { /* 存储不可用：忽略 */ }
tick();                          // 数据异步填充（不阻塞首屏）
setInterval(tick, 5000);
setInterval(pollMonitor, 2000);
pollMonitor();
