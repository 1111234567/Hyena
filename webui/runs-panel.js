// 训练列表：状态过滤 + 行渲染 + 打开详情。
import { $, timeAgo, fmtCount, fmtEta, fmtDur } from "./ui.js";

const STATUS_TEXT = {
  running: "运行中", done: "已完成", stopped: "已停止",
  error: "出错", ended: "已结束", empty: "空",
};

let opts = { onOpen: () => {}, onCompare: () => {} };
let filter = "all";
let lastRuns = [];
let lastName = null;
const checked = new Set();

export function initRunsPanel(options) {
  opts = { ...opts, ...options };
  const box = $("run-filter");
  box.addEventListener("click", (e) => {
    const btn = e.target.closest("button[data-filter]");
    if (!btn) return;
    filter = btn.dataset.filter;
    for (const b of box.querySelectorAll("button")) {
      b.classList.toggle("active", b === btn);
    }
    renderRunsPanel(lastRuns, lastName);
  });
  const cmp = $("btn-compare");
  if (cmp) {
    cmp.addEventListener("click", () => {
      const names = lastRuns.filter((r) => checked.has(r.name)).map((r) => r.name);
      if (names.length >= 2) opts.onCompare(names);
    });
  }
}

export function renderRunsPanel(runs, currentName) {
  lastRuns = runs;
  lastName = currentName;
  updateCompareBtn();
  const list = $("runs-list");
  list.innerHTML = "";
  const shown = runs.filter(applyFilter);
  if (!shown.length) {
    const li = document.createElement("li");
    li.className = "muted";
    li.style.cursor = "default";
    li.textContent = "（无匹配的训练）";
    list.appendChild(li);
    return;
  }
  for (const r of shown) {
    list.appendChild(buildRow(r, r.name === currentName));
  }
}

function applyFilter(r) {
  if (filter === "running") return r.status === "running";
  if (filter === "finished") return r.status !== "running";
  return true;
}

function buildRow(r, active) {
  const li = document.createElement("li");
  if (active) li.classList.add("active");
  if (r.status === "running") li.classList.add("run-running");

  const title = document.createElement("div");
  title.className = "run-title";
  const cb = document.createElement("input");
  cb.type = "checkbox";
  cb.className = "run-check";
  cb.title = "勾选以对比（≥2 个）";
  cb.checked = checked.has(r.name);
  cb.addEventListener("click", (e) => e.stopPropagation());
  cb.addEventListener("change", () => {
    if (cb.checked) checked.add(r.name);
    else checked.delete(r.name);
    updateCompareBtn();
  });
  const dot = document.createElement("span");
  dot.className = `dot ${r.status}`;
  const nm = document.createElement("span");
  nm.textContent = r.name;
  title.append(cb, dot, nm);

  const sub = document.createElement("div");
  sub.className = "run-sub";
  sub.textContent = runSubText(r);

  li.append(title, sub);

  if (r.status === "running" && r.progress && r.progress.fraction != null) {
    const bar = document.createElement("div");
    bar.className = "run-progress";
    const i = document.createElement("i");
    i.style.width = `${Math.round(r.progress.fraction * 100)}%`;
    bar.appendChild(i);
    li.appendChild(bar);
  }

  li.onclick = () => opts.onOpen(r.name);
  return li;
}

function runSubText(r) {
  const parts = [];
  if (r.status === "running") {
    if (r.progress && r.progress.fraction != null) {
      parts.push(`step ${r.progress.done}/${r.progress.total}`
                 + `（${Math.round(r.progress.fraction * 100)}%）`);
    } else if (r.steps != null) {
      parts.push(`step ${r.steps}`);
    }
    if (r.loss != null) parts.push(`loss ${Number(r.loss).toFixed(3)}`);
    if (r.tok_per_sec != null) {
      parts.push(`${fmtCount(Math.round(r.tok_per_sec))} tok/s`);
    }
    const eta = fmtEta(r.eta_seconds);
    if (eta) parts.push(eta);
    if (r.external) parts.push("外部启动");
  } else {
    if (r.bpb != null) parts.push(`bpb ${Number(r.bpb).toFixed(4)}`);
    if (r.steps != null) parts.push(`${r.steps} 步`);
    if (r.train_time_s != null) parts.push(`耗时 ${fmtDur(r.train_time_s)}`);
    parts.push(STATUS_TEXT[r.status] || r.status);
  }
  parts.push(timeAgo(r.mtime));
  return parts.join(" · ");
}

function updateCompareBtn() {
  const btn = $("btn-compare");
  if (btn) btn.hidden = checked.size < 2;
}
