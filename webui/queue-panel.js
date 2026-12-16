// 队列栏（右侧面板）：keyed 原位更新 + 显式移除按钮 + 点击跳详情 + 仅等待中卡片可拖拽排序/拖删。
import { getJSON, postJSON } from "./api.js";
import { $, timeAgo, toast, confirmDialog } from "./ui.js";

const STATUS_TEXT = {
  queued: "等待中", running: "运行中", done: "已完成",
  failed: "失败", stopped: "已停止",
};
const DRAG_THRESH = 5; // 起拖阈值（像素；低于视为点击）

let onAddTask = () => {};
let onOpenRun = null;

let pointerLocked = false; // pointerdown 起即锁定列表，防止 DRAG_THRESH 前 SSE 重排卸载元素
let dragging = false;
let dragState = null;
let insertLine = null;
let pendingData = null;    // 锁定期间暂存最新队列数据，解锁后立即应用
let suppressClickUntil = 0;

const cardMap = new Map(); // item.id -> CardHandle

export function initQueuePanel(options) {
  if (options && typeof options.onAddTask === "function") onAddTask = options.onAddTask;
  if (options && typeof options.onOpenRun === "function") onOpenRun = options.onOpenRun;
  const btn = $("btn-queue-add");
  if (btn) btn.addEventListener("click", () => onAddTask());
}

export function renderQueuePanel(data) {
  const list = $("qp-list");
  if (!list) return;
  if (pointerLocked || dragging) {
    pendingData = data;
    return;
  }
  pendingData = null;

  const items = (data && data.items) || [];
  if (!items.length) {
    for (const [, h] of cardMap) h.card.remove();
    cardMap.clear();
    let empty = list.querySelector(':scope > .qp-empty');
    if (!empty) {
      empty = document.createElement("div");
      empty.className = "qp-empty";
      empty.textContent = "队列为空";
      list.appendChild(empty);
    }
    return;
  }

  const empty = list.querySelector(':scope > .qp-empty');
  if (empty) empty.remove();

  // 排列：运行中置顶 → 等待中（保持调度顺序）→ 已结束
  const rank = (it) => (it.status === "running" ? 0 : (it.status === "queued" ? 1 : 2));
  const sorted = items
    .map((it, idx) => ({ it, idx }))
    .sort((a, b) => (rank(a.it) - rank(b.it)) || (a.idx - b.idx))
    .map((x) => x.it);

  const alive = new Set();
  for (let i = 0; i < sorted.length; i++) {
    const it = sorted[i];
    const id = String(it.id);
    alive.add(id);
    let h = cardMap.get(id);
    if (!h) {
      h = createCardHandle(it);
      cardMap.set(id, h);
    }
    patchCardHandle(h, it);
    const expected = list.children[i];
    if (expected !== h.card) {
      list.insertBefore(h.card, expected || null);
    }
  }

  for (const [id, h] of cardMap) {
    if (!alive.has(id)) {
      h.card.remove();
      cardMap.delete(id);
    }
  }
}

function createCardHandle(it) {
  const card = document.createElement("div");
  card.dataset.id = String(it.id);

  const head = document.createElement("div");
  head.className = "qp-name";

  const nm = document.createElement("span");
  const kind = document.createElement("span");

  const removeBtn = document.createElement("button");
  removeBtn.type = "button";
  removeBtn.className = "qp-remove";
  removeBtn.textContent = "×";
  removeBtn.title = "从队列移除";
  removeBtn.setAttribute("aria-label", "从队列移除");

  head.append(nm, kind, removeBtn);

  const sub = document.createElement("div");
  sub.className = "qp-sub";

  card.append(head, sub);

  const handle = { card, nm, kind, removeBtn, sub, item: it };

  removeBtn.addEventListener("pointerdown", (e) => e.stopPropagation());
  removeBtn.addEventListener("click", (e) => {
    e.stopPropagation();
    void removeQueueItem(handle.item);
  });

  card.addEventListener("click", (e) => {
    if (Date.now() < suppressClickUntil) return;
    if (e.target.closest(".qp-remove")) return;
    const cur = handle.item;
    if (cur && cur.run && cur.status !== "queued") {
      if (typeof onOpenRun === "function") onOpenRun(cur.run);
      else location.hash = `#/run/${encodeURIComponent(cur.run)}`;
    }
  });

  attachDrag(card);
  return handle;
}

function patchCardHandle(h, it) {
  h.item = it;
  const cls = it.status === "running"
    ? "running"
    : (it.status === "queued" ? "queued" : "finished");
  const targetClass = `qp-card ${cls}`;
  if (h.card.className !== targetClass && !h.card.classList.contains("dragging")) {
    h.card.className = targetClass;
  }
  h.card.dataset.id = String(it.id);
  h.card.dataset.status = it.status || "";
  h.card.dataset.name = it.name || "";

  if (it.run && it.status !== "queued") {
    h.card.title = `点击查看训练详情：${it.run}`;
  } else if (it.status === "queued") {
    h.card.title = "拖拽可调整顺序，或点击 × 移除";
  } else {
    h.card.title = "";
  }

  const nameText = it.name || "unnamed";
  if (h.nm.textContent !== nameText) h.nm.textContent = nameText;

  const kindCls = it.kind === "resume" ? "qp-kind resume" : "qp-kind";
  const kindText = it.kind === "resume" ? "续训" : "新训练";
  if (h.kind.className !== kindCls) h.kind.className = kindCls;
  if (h.kind.textContent !== kindText) h.kind.textContent = kindText;

  // 运行中卡片不显示移除按钮；等待中与已结束卡片均保留显式 × 移除按钮
  const hideRemove = it.status === "running";
  if (h.removeBtn.hidden !== hideRemove) h.removeBtn.hidden = hideRemove;
  h.removeBtn.title = it.status === "queued" ? "取消排队并移除" : "移除该记录";

  const parts = [STATUS_TEXT[it.status] || it.status];
  if (it.status === "running" && it.run) parts.push(it.run);
  if (it.max_steps) parts.push(`前 ${Number(it.max_steps).toLocaleString("en-US")} 步`);
  if (it.status === "failed" && it.error) parts.push(it.error);
  const ago = timeAgo(it.created_at);
  if (ago !== "—") parts.push(ago);
  const subText = parts.join(" · ");
  if (h.sub.textContent !== subText) h.sub.textContent = subText;
}

async function removeQueueItem(it) {
  if (!it || it.status === "running") return;
  const id = String(it.id);
  const name = it.name || "任务";

  if (it.status === "queued") {
    const ok = await confirmDialog({
      title: "移除排队任务",
      message: `确认将「${name}」移出训练队列？`,
      detail: "移除后该任务将不会自动启动。",
      confirmText: "移除任务",
      danger: true,
    });
    if (!ok) return;
  }

  try {
    await postJSON(`/api/queue/${encodeURIComponent(id)}/remove`);
    toast(`已移除：${name}`);
  } catch (err) {
    toast(`移除失败：${err.message}`, "error");
  }
  void forceRefresh();
}

// ---------------------------------------------------------------------------
// 拖拽：仅等待中（queued）卡片可拖拽排序 / 拖入底部红区删除；已结束卡片禁用拖拽
// ---------------------------------------------------------------------------

function attachDrag(card) {
  card.addEventListener("pointerdown", (e) => {
    if (e.button !== 0) return;
    if (e.target.closest(".qp-remove")) return;
    // 仅 queued 卡片允许拖拽；running 与 finished 卡片禁用拖拽
    if (card.dataset.status !== "queued") return;

    pointerLocked = true; // 立即锁定，防止 DRAG_THRESH 前 SSE 重建卸载节点
    dragState = {
      card,
      startX: e.clientX,
      startY: e.clientY,
      active: false,
      overZone: false,
      insertIndex: null,
      offsetX: 0,
      offsetY: 0,
      placeholder: null,
    };
    try { card.setPointerCapture(e.pointerId); } catch { /* 容忍无活动指针 */ }
  });
  card.addEventListener("pointermove", onDragMove);
  card.addEventListener("pointerup", onDragEnd);
  card.addEventListener("pointercancel", onDragCancel);
}

function onDragMove(e) {
  const st = dragState;
  if (!st || st.card !== e.currentTarget) return;
  if (!st.active) {
    if (Math.hypot(e.clientX - st.startX, e.clientY - st.startY) < DRAG_THRESH) return;
    beginDrag(st, e);
  }
  st.card.style.left = `${e.clientX - st.offsetX}px`;
  st.card.style.top = `${e.clientY - st.offsetY}px`;
  updateTargets(st, e);
}

function beginDrag(st, e) {
  st.active = true;
  dragging = true;
  const rect = st.card.getBoundingClientRect();
  st.offsetX = e.clientX - rect.left;
  st.offsetY = e.clientY - rect.top;
  st.card.style.width = `${rect.width}px`;
  st.card.style.left = `${rect.left}px`;
  st.card.style.top = `${rect.top}px`;
  st.card.classList.add("dragging");

  const ph = document.createElement("div");
  ph.className = "qp-placeholder";
  ph.style.height = `${rect.height}px`;
  st.placeholder = ph;
  st.card.after(ph);

  const zone = $("qp-dropzone");
  if (zone) zone.classList.add("visible");
}

function updateTargets(st, e) {
  const zone = $("qp-dropzone");
  if (zone) {
    const zr = zone.getBoundingClientRect();
    st.overZone = e.clientY >= zr.top && e.clientY <= zr.bottom
      && e.clientX >= zr.left && e.clientX <= zr.right;
    zone.classList.toggle("active", st.overZone);
  } else {
    st.overZone = false;
  }

  if (st.overZone || st.card.dataset.status !== "queued") {
    st.insertIndex = null;
    showInsertLine(null, null);
    return;
  }

  const list = $("qp-list");
  if (!list) return;
  const cards = [...list.querySelectorAll(".qp-card.queued")].filter((c) => c !== st.card);
  let idx = cards.length;
  for (let i = 0; i < cards.length; i++) {
    const r = cards[i].getBoundingClientRect();
    if (e.clientY < r.top + r.height / 2) {
      idx = i;
      break;
    }
  }
  st.insertIndex = idx;
  showInsertLine(idx, cards);
}

function showInsertLine(idx, cards) {
  if (idx === null) {
    if (insertLine) {
      insertLine.remove();
      insertLine = null;
    }
    return;
  }
  if (!insertLine) {
    insertLine = document.createElement("div");
    insertLine.className = "qp-insert-line";
  }
  const list = $("qp-list");
  if (!list) return;
  if (!cards.length) list.appendChild(insertLine);
  else if (idx >= cards.length) cards[cards.length - 1].after(insertLine);
  else cards[idx].before(insertLine);
}

function releaseLocksAndFlush() {
  pointerLocked = false;
  dragging = false;
  if (pendingData) {
    const queued = pendingData;
    pendingData = null;
    renderQueuePanel(queued);
  }
}

async function onDragEnd(e) {
  const st = dragState;
  if (!st || st.card !== e.currentTarget) return;
  dragState = null;

  if (!st.active) {
    releaseLocksAndFlush();
    return;
  }

  suppressClickUntil = Date.now() + 250;
  const card = st.card;
  const id = card.dataset.id;
  const name = card.dataset.name || "条目";
  const overZone = st.overZone;
  const insertIndex = st.insertIndex;
  cleanupDragVisual(st);
  pointerLocked = false;
  dragging = false;
  pendingData = null;

  if (overZone) {
    try {
      await postJSON(`/api/queue/${encodeURIComponent(id)}/remove`);
      toast(`已移除：${name}`);
    } catch (err) {
      toast(`移除失败：${err.message}`, "error");
    }
    void forceRefresh();
    return;
  }

  if (card.dataset.status === "queued" && insertIndex !== null) {
    const list = $("qp-list");
    const others = list
      ? [...list.querySelectorAll(".qp-card.queued")]
          .filter((c) => c !== card)
          .map((c) => c.dataset.id)
      : [];
    const ids = [...others];
    ids.splice(insertIndex, 0, id);
    try {
      await postJSON("/api/queue/reorder", { ids });
    } catch (err) {
      toast(`排序失败：${err.message}`, "error");
    }
    void forceRefresh();
    return;
  }

  void forceRefresh();
}

function onDragCancel(e) {
  const st = dragState;
  if (!st || st.card !== e.currentTarget) return;
  dragState = null;
  if (st.active) cleanupDragVisual(st);
  releaseLocksAndFlush();
}

function cleanupDragVisual(st) {
  st.card.classList.remove("dragging");
  st.card.style.left = "";
  st.card.style.top = "";
  st.card.style.width = "";
  if (st.placeholder) st.placeholder.remove();
  if (insertLine) {
    insertLine.remove();
    insertLine = null;
  }
  const zone = $("qp-dropzone");
  if (zone) zone.classList.remove("active", "visible");
}

async function forceRefresh() {
  try {
    renderQueuePanel(await getJSON("/api/queue"));
  } catch { /* 服务未就绪：忽略 */ }
}
