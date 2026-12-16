// 训练记录：正式列表 + 测试折叠（keyed 原位增量更新，杜绝 SSE 吞点击与闪烁）。
import { delJSON } from "./api.js";
import { $, timeAgo, fmtCount, fmtEta, fmtDur, toast, confirmDialog } from "./ui.js";

const STATUS_TEXT = {
  running: "运行中", done: "已完成", stopped: "已停止",
  error: "出错", ended: "已结束", empty: "空",
};

// 测试记录判定：冒烟 / 性能测试 / 验证类前缀（非运行中时折叠，不占主列表）。
const TEST_RE = /^(smoke|bench|verify|toy)[-_]/i;
const isTest = (r) => TEST_RE.test(r.name);

let opts = { onOpen: () => {}, onCompare: () => {} };
let filter = "all";
let lastRuns = [];
let lastName = null;
const checked = new Set();

const mainRows = new Map();   // run.name -> RowHandle
const testRows = new Map();   // run.name -> RowHandle

export function initRunsPanel(options) {
  opts = { ...opts, ...options };
  const box = $("run-filter");
  if (box) {
    box.addEventListener("click", (e) => {
      const btn = e.target.closest("button[data-filter]");
      if (!btn) return;
      filter = btn.dataset.filter;
      for (const b of box.querySelectorAll("button")) {
        b.classList.toggle("active", b === btn);
      }
      renderRunsPanel(lastRuns, lastName);
    });
  }
  const cmp = $("btn-compare");
  if (cmp) {
    cmp.addEventListener("click", () => {
      const names = lastRuns.filter((r) => checked.has(r.name)).map((r) => r.name);
      if (names.length >= 2) opts.onCompare(names);
    });
  }
  const clear = $("btn-clear-tests");
  if (clear) clear.addEventListener("click", () => { void clearTests(); });
  updateCompareBtn();
}

export function renderRunsPanel(runs, currentName) {
  const listData = Array.isArray(runs) ? runs : [];
  lastRuns = listData;
  lastName = currentName;

  // 剔除已删除 run 的勾选残留
  const existing = new Set();
  for (let i = 0; i < listData.length; i++) existing.add(listData[i].name);
  for (const name of [...checked]) {
    if (!existing.has(name)) checked.delete(name);
  }
  updateCompareBtn();

  const shown = listData.filter(applyFilter);
  // 运行中的测试记录绝不折叠进 #test-fold，始终在主列表可见
  const tests = shown.filter((r) => isTest(r) && r.status !== "running");
  const main = shown.filter((r) => !isTest(r) || r.status === "running");

  const list = $("runs-list");
  if (list) patchRunList(list, mainRows, main, currentName, true);

  const fold = $("test-fold");
  const testsList = $("tests-list");
  if (fold) fold.hidden = !tests.length;
  if (testsList) {
    if (tests.length) {
      const sum = $("test-fold-summary");
      const sumText = `测试记录（${tests.length} 条）—— 快速验证流程用的短训练，默认折叠`;
      if (sum && sum.textContent !== sumText) sum.textContent = sumText;
      patchRunList(testsList, testRows, tests, currentName, false);
    } else {
      for (const [, h] of testRows) h.li.remove();
      testRows.clear();
    }
  }
}

function applyFilter(r) {
  if (filter === "running") return r.status === "running";
  if (filter === "finished") return r.status !== "running";
  return true;
}

function patchRunList(listEl, rowMap, items, currentName, showEmptyHint) {
  if (!items.length) {
    for (const [, h] of rowMap) h.li.remove();
    rowMap.clear();
    if (showEmptyHint) {
      let empty = listEl.querySelector(':scope > li[data-empty="1"]');
      if (!empty) {
        empty = document.createElement("li");
        empty.dataset.empty = "1";
        empty.className = "empty-hint";
        empty.style.cursor = "default";
        empty.textContent = "（无匹配的训练）";
        listEl.appendChild(empty);
      }
    }
    return;
  }

  const empty = listEl.querySelector(':scope > li[data-empty="1"]');
  if (empty) empty.remove();

  const alive = new Set();
  for (let i = 0; i < items.length; i++) {
    const r = items[i];
    alive.add(r.name);
    let h = rowMap.get(r.name);
    if (!h) {
      h = createRowHandle(r);
      rowMap.set(r.name, h);
    }
    updateRowHandle(h, r, r.name === currentName);
    const expected = listEl.children[i];
    if (expected !== h.li) {
      listEl.insertBefore(h.li, expected || null);
    }
  }

  for (const [name, h] of rowMap) {
    if (!alive.has(name)) {
      h.li.remove();
      rowMap.delete(name);
    }
  }
}

function createRowHandle(r) {
  const li = document.createElement("li");
  li.dataset.run = r.name;

  const title = document.createElement("div");
  title.className = "run-title";

  const cb = document.createElement("input");
  cb.type = "checkbox";
  cb.className = "run-check";
  cb.title = "勾选以对比（≥2 个）";
  cb.setAttribute("aria-label", `勾选对比 ${r.name}`);

  const dot = document.createElement("span");
  const nm = document.createElement("span");
  const badge = document.createElement("span");
  badge.className = "badge";
  title.append(cb, dot, nm, badge);

  const sub = document.createElement("div");
  sub.className = "run-sub tabular";

  const bar = document.createElement("div");
  bar.className = "run-progress";
  bar.hidden = true;
  const barFill = document.createElement("i");
  bar.appendChild(barFill);

  li.append(title, sub, bar);

  const handle = { li, cb, dot, nm, badge, sub, bar, barFill, runName: r.name };

  cb.addEventListener("click", (e) => e.stopPropagation());
  cb.addEventListener("change", () => {
    if (cb.checked) checked.add(handle.runName);
    else checked.delete(handle.runName);
    updateCompareBtn();
  });
  li.addEventListener("click", () => opts.onOpen(handle.runName));

  return handle;
}

function updateRowHandle(h, r, active) {
  h.runName = r.name;
  h.li.classList.toggle("active", active);
  h.li.classList.toggle("run-running", r.status === "running");

  const isChk = checked.has(r.name);
  if (h.cb.checked !== isChk) h.cb.checked = isChk;

  const dotCls = `dot ${r.status || "empty"}`;
  if (h.dot.className !== dotCls) h.dot.className = dotCls;
  if (h.nm.textContent !== r.name) h.nm.textContent = r.name;

  const badgeText = isTest(r) ? "测试" : "预训练";
  if (h.badge.textContent !== badgeText) h.badge.textContent = badgeText;

  const subText = runSubText(r);
  if (h.sub.textContent !== subText) h.sub.textContent = subText;

  const hasProg = r.status === "running" && r.progress && r.progress.fraction != null;
  if (hasProg) {
    const pct = `${Math.max(0, Math.min(100, Math.round(r.progress.fraction * 100)))}%`;
    if (h.bar.hidden) h.bar.hidden = false;
    if (h.barFill.style.width !== pct) h.barFill.style.width = pct;
  } else if (!h.bar.hidden) {
    h.bar.hidden = true;
  }
}

function runSubText(r) {
  const parts = [];
  if (r.status === "running") {
    if (r.progress && r.progress.fraction != null) {
      parts.push(`step ${Number(r.progress.done).toLocaleString("en-US")}/`
                 + `${Number(r.progress.total).toLocaleString("en-US")}`
                 + `（${Math.round(r.progress.fraction * 100)}%）`);
    } else if (r.steps != null) {
      parts.push(`step ${Number(r.steps).toLocaleString("en-US")}`);
    }
    if (r.loss != null && Number.isFinite(Number(r.loss))) {
      parts.push(`loss ${Number(r.loss).toFixed(4)}`);
    }
    if (r.tok_per_sec != null && Number.isFinite(Number(r.tok_per_sec))) {
      parts.push(`${fmtCount(Math.round(r.tok_per_sec))} tok/s`);
    }
    const eta = fmtEta(r.eta_seconds);
    if (eta) parts.push(eta);
    if (r.external) parts.push("外部启动");
  } else {
    if (r.bpb != null && Number.isFinite(Number(r.bpb))) {
      parts.push(`bpb ${Number(r.bpb).toFixed(4)}`);
    }
    if (r.steps != null && Number.isFinite(Number(r.steps))) {
      parts.push(`${Number(r.steps).toLocaleString("en-US")} 步`);
    }
    if (r.train_time_s != null) parts.push(`耗时 ${fmtDur(r.train_time_s)}`);
    parts.push(STATUS_TEXT[r.status] || r.status);
  }
  const ago = timeAgo(r.mtime);
  if (ago !== "—") parts.push(ago);
  return parts.join(" · ");
}

function updateCompareBtn() {
  const btn = $("btn-compare");
  if (!btn) return;
  const n = checked.size;
  btn.hidden = false;
  btn.disabled = n < 2;
  const label = n >= 2 ? `对比 (${n}) →` : (n === 1 ? "对比 (1/2) →" : "对比 →");
  if (btn.textContent !== label) btn.textContent = label;
  btn.title = n >= 2 ? `对比已勾选的 ${n} 条训练` : "勾选 2 条以上即可对比";
}

async function clearTests() {
  const tests = lastRuns.filter(isTest);
  const running = tests.filter((r) => r.status === "running");
  const targets = tests.filter((r) => r.status !== "running");
  if (!targets.length) {
    toast("没有可清除的测试记录（运行中的已保留）");
    return;
  }
  const note = running.length ? `运行中的 ${running.length} 条测试记录已自动保留。` : "";
  const confirmed = await confirmDialog({
    title: "清空全部测试记录",
    message: `确认删除全部 ${targets.length} 条已结束的测试记录？`,
    detail: `${note}${note ? " " : ""}删除后将移除对应目录与检查点，不可恢复。`,
    confirmText: "全部删除",
    danger: true,
  });
  if (!confirmed) return;

  let ok = 0;
  let fail = 0;
  for (const r of targets) {
    try {
      await delJSON(`/api/run/${encodeURIComponent(r.name)}`);
      checked.delete(r.name);
      ok += 1;
    } catch {
      fail += 1;
    }
  }
  updateCompareBtn();
  toast(`已删除 ${ok} 条测试记录${fail ? `；${fail} 条失败` : ""}`);
}
