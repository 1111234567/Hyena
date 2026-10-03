// 训练记录：正式列表 + 测试折叠（类型徽章 / 状态过滤 / 批量清理）。
import { delJSON } from "./api.js";
import { $, timeAgo, fmtCount, fmtEta, fmtDur, toast } from "./ui.js";

const STATUS_TEXT = {
  running: "运行中", done: "已完成", stopped: "已停止",
  error: "出错", ended: "已结束", empty: "空",
};

// 测试记录判定：冒烟 / 性能测试 / 验证类前缀（默认折叠，不占主列表）。
const TEST_RE = /^(smoke|bench|verify|toy)[-_]/i;
const isTest = (r) => TEST_RE.test(r.name);

let opts = { onOpen: () => {}, onCompare: () => {}, onChanged: () => {} };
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
  const clear = $("btn-clear-tests");
  if (clear) clear.addEventListener("click", () => clearTests());
}

export function renderRunsPanel(runs, currentName) {
  lastRuns = runs;
  lastName = currentName;
  updateCompareBtn();

  const shown = runs.filter(applyFilter);
  const main = shown.filter((r) => !isTest(r));
  const tests = shown.filter(isTest);

  const list = $("runs-list");
  list.innerHTML = "";
  if (!main.length) {
    const li = document.createElement("li");
    li.className = "muted";
    li.style.cursor = "default";
    li.textContent = "（无匹配的训练）";
    list.appendChild(li);
  }
  for (const r of main) {
    list.appendChild(buildRow(r, r.name === currentName, false));
  }

  const fold = $("test-fold");
  const testsList = $("tests-list");
  testsList.innerHTML = "";
  fold.hidden = !tests.length;
  if (tests.length) {
    $("test-fold-summary").textContent =
      `测试记录（${tests.length} 条）—— 快速验证流程用的短训练，默认折叠`;
    for (const r of tests) {
      testsList.appendChild(buildRow(r, r.name === currentName, true));
    }
  }
}

function applyFilter(r) {
  if (filter === "running") return r.status === "running";
  if (filter === "finished") return r.status !== "running";
  return true;
}

function buildRow(r, active, test) {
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
  const badge = document.createElement("span");
  badge.className = "badge";
  badge.textContent = test ? "测试" : "预训练";
  title.append(cb, dot, nm, badge);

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

async function clearTests() {
  const tests = lastRuns.filter(isTest);
  const running = tests.filter((r) => r.status === "running");
  const targets = tests.filter((r) => r.status !== "running");
  if (!targets.length) {
    toast("没有可清除的测试记录（运行中的已保留）");
    return;
  }
  const note = running.length ? `\n\n运行中的 ${running.length} 条已保留。` : "";
  if (!confirm(`确认删除全部 ${targets.length} 条测试记录？${note}\n\n此操作不可恢复。`)) return;
  let ok = 0;
  let fail = 0;
  for (const r of targets) {
    try {
      await delJSON(`/api/run/${encodeURIComponent(r.name)}`);
      ok += 1;
    } catch {
      fail += 1;
    }
  }
  toast(`已删除 ${ok} 条测试记录${fail ? `；${fail} 条失败` : ""}`);
  opts.onChanged();
}
