// 控制台入口：路由（#/run/<name> / #/new）+ 顶栏（GPU / 当前训练）+ 轮询。
import { getJSON } from "./api.js";
import { $ } from "./ui.js";
import { initRunsView, renderList, openRun, refreshDetail, showEmpty,
         stopRun, killRun } from "./runs-view.js";
import { initNewView, enterNewView } from "./new-view.js";

const state = { runs: [], current: null, view: "runs" };
const liveState = {};        // run 名 → 上轮是否运行中（用于停止瞬间补拉最后一次详情）

// ---------------------------------------------------------------------------
// 路由
// ---------------------------------------------------------------------------

function route() {
  const hash = location.hash || "#/";
  if (hash.startsWith("#/new")) {
    state.view = "new";
    state.current = null;
    $("view-new").hidden = false;
    $("view-runs").hidden = true;
    renderList(state.runs, null);
    enterNewView();
    return;
  }
  state.view = "runs";
  $("view-new").hidden = true;
  $("view-runs").hidden = false;
  const m = hash.match(/^#\/run\/(.+)$/);
  if (m) {
    const name = decodeURIComponent(m[1]);
    state.current = name;
    renderList(state.runs, name);
    openRun(name);
  } else {
    state.current = null;
    showEmpty();
    renderList(state.runs, null);
  }
}

// ---------------------------------------------------------------------------
// 顶栏
// ---------------------------------------------------------------------------

function updateTopbar(runs) {
  const active = runs.find((r) => r.status === "running");
  const box = $("topbar-active");
  if (!active) {
    box.hidden = true;
    return;
  }
  box.hidden = false;
  const a = $("active-name");
  a.textContent = active.name;
  a.href = `#/run/${encodeURIComponent(active.name)}`;
  const parts = [];
  if (active.steps != null) parts.push(`step ${active.steps}`);
  if (active.loss != null) parts.push(`loss ${Number(active.loss).toFixed(2)}`);
  if (active.bpb != null) parts.push(`bpb ${Number(active.bpb).toFixed(3)}`);
  $("active-meta").textContent = parts.join(" · ");

  const stopBtn = $("btn-stop-active");
  const killBtn = $("btn-kill-active");
  if (stopBtn.dataset.run !== active.name) {       // 换了一个 run：重置按钮态
    stopBtn.dataset.run = active.name;
    stopBtn.disabled = false;
    stopBtn.textContent = "停止";
  }
  stopBtn.onclick = async () => {
    stopBtn.disabled = true;
    stopBtn.textContent = "等待停止…";
    const ok = await stopRun(active.name);
    if (!ok) { stopBtn.disabled = false; stopBtn.textContent = "停止"; }
  };
  killBtn.onclick = () => killRun(active.name);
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
    const runs = await getJSON("/api/runs");
    state.runs = runs;
    renderList(runs, state.view === "runs" ? state.current : null);
    updateTopbar(runs);

    if (state.view === "runs" && state.current) {
      const cur = runs.find((r) => r.name === state.current);
      const was = liveState[state.current] === true;
      if (cur && (cur.status === "running" || was)) {
        await refreshDetail();
      }
      liveState[state.current] = !!(cur && cur.status === "running");
    }

    try {
      updateGpu(await getJSON("/api/gpu"));
    } catch { /* GPU 查询失败忽略 */ }
  } catch { /* 服务未就绪：静默 */ }
  finally {
    ticking = false;
  }
}

// ---------------------------------------------------------------------------
// 装配
// ---------------------------------------------------------------------------

initRunsView({ onChanged: () => { tick(); } });
initNewView({
  onStarted: (name) => { location.hash = `#/run/${encodeURIComponent(name)}`; },
});

window.addEventListener("hashchange", route);

await tick();
route();
setInterval(tick, 5000);
