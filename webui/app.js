// 控制台入口：装配、轮询、主区模式（列表 / 详情）。
import { getJSON } from "./api.js";
import { $, initDrawer } from "./ui.js";
import { initActivityBar, renderActivity } from "./activity-bar.js";
import { initDataPanel, renderDataPanel } from "./data-panel.js";
import { initRunsPanel, renderRunsPanel } from "./runs-panel.js";
import { initRunDetail, openRunDetail, refreshRunDetail, clearDetail } from "./run-detail.js";
import { initLaunchDrawer, openLaunch, openEncodeDrawer, openDataManage,
         openDerivedDetail, openTokenizerDetail, openSourceDetail } from "./launch-drawer.js";
import { initCompareView, openCompare } from "./compare-view.js";
import { initMonitor, pollMonitor, getLatestMonitor } from "./monitor.js";
import { initNotify, processSnapshot } from "./notify.js";
import { initQueueView, renderQueueBar } from "./queue-view.js";

const state = {
  activity: null,
  runs: [],
  derived: [],
  tokenizers: [],
  mode: "list",
  current: null,
};

// ---------------------------------------------------------------------------
// 视图切换（主区两模式；无页面导航）
// ---------------------------------------------------------------------------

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
  const m = location.hash.match(/^#\/run\/(.+)$/);
  if (m) {
    showDetail(decodeURIComponent(m[1]));
    return;
  }
  const c = location.hash.match(/^#\/compare\/(.+)$/);
  if (c) {
    const names = c[1].split(",").map(decodeURIComponent).filter(Boolean);
    showCompare(names);
    return;
  }
  showList();
}

// ---------------------------------------------------------------------------
// 顶栏
// ---------------------------------------------------------------------------

const STAGE_SHORT = { bpe: "词表", pretrain: "预训练", post: "后训练" };

function renderStages(stages) {
  const box = $("stages");
  box.innerHTML = "";
  (stages || []).forEach((s, i) => {
    if (i > 0) {
      const a = document.createElement("span");
      a.className = "stage-arrow";
      a.textContent = "→";
      box.appendChild(a);
    }
    const el = document.createElement("span");
    el.className = "stage";
    el.title = `${s.label}：${s.summary || ""}`;
    const dot = document.createElement("i");
    dot.className = `st-dot ${s.status}`;
    const label = document.createElement("span");
    label.textContent = STAGE_SHORT[s.key] || s.label;
    el.append(dot, label);
    box.appendChild(el);
  });
}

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
    renderQueueBar(queue);
    renderDataPanel(state.derived, state.tokenizers, state.sources);
    renderStages(overview.stages);
    renderDisk(overview.disk);
    $("degraded-note").hidden = !(activity && activity.degraded);

    if (state.mode === "detail" && state.current) {
      renderRunsPanel(runs, state.current);
      refreshRunDetail(state.current, runs);
    } else {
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
});

initLaunchDrawer({
  onStarted: (name) => { location.hash = `#/run/${encodeURIComponent(name)}`; },
  onChanged: () => tick(),
});

$("btn-new-run").addEventListener("click", () => openLaunch());
$("btn-encode").addEventListener("click", () => openEncodeDrawer());
$("btn-data-manage").addEventListener("click", () => openDataManage());
$("tok-summary").addEventListener("click", () => openTokenizerDetail());

window.addEventListener("hashchange", routeFromHash);

initMonitor();
initNotify();
initQueueView({ onChanged: () => tick() });

await tick();
routeFromHash();
setInterval(tick, 5000);
setInterval(pollMonitor, 2000);
pollMonitor();
