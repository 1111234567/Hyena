// 队列栏（右侧面板）：任务卡片 + 拖拽排序 + 拖拽删除（红色渐变区）。
import { getJSON, postJSON } from "./api.js";
import { $, timeAgo, toast } from "./ui.js";

const STATUS_TEXT = { queued: "等待中", running: "运行中", done: "已完成",
                      failed: "失败", stopped: "已停止" };
const DRAG_THRESH = 5;          // 起拖阈值（像素；低于视为点击）

let onAddTask = () => {};
let dragging = false;           // 拖拽中暂停刷新（防 DOM 重建打断手势）
let dragState = null;
let insertLine = null;

export function initQueuePanel(options) {
  onAddTask = (options && options.onAddTask) || onAddTask;
  const btn = $("btn-queue-add");
  if (btn) btn.addEventListener("click", () => onAddTask());
}

export function renderQueuePanel(data) {
  const list = $("qp-list");
  if (!list || dragging) return;          // 拖拽中不重建 DOM
  list.innerHTML = "";
  const items = (data && data.items) || [];
  if (!items.length) {
    const empty = document.createElement("div");
    empty.className = "qp-empty";
    empty.textContent = "队列为空";
    list.appendChild(empty);
    return;
  }
  // 排列：运行中置顶 → 等待中（保持调度顺序）→ 已结束（灰显）
  const rank = (it) => it.status === "running" ? 0
    : (it.status === "queued" ? 1 : 2);
  const sorted = [...items].sort((a, b) => rank(a) - rank(b));
  for (const it of sorted) list.appendChild(makeCard(it));
}

function makeCard(it) {
  const card = document.createElement("div");
  const cls = it.status === "running" ? "running"
    : it.status === "queued" ? "queued" : "finished";
  card.className = `qp-card ${cls}`;
  card.dataset.id = it.id;
  card.dataset.status = it.status;
  card.dataset.name = it.name || "";

  const name = document.createElement("div");
  name.className = "qp-name";
  const nm = document.createElement("span");
  nm.textContent = it.name || "unnamed";
  name.appendChild(nm);
  const kind = document.createElement("span");
  if (it.kind === "resume") {
    kind.className = "qp-kind resume";
    kind.textContent = "续训";
  } else {
    kind.className = "qp-kind";
    kind.textContent = "新训练";
  }
  name.appendChild(kind);
  card.appendChild(name);

  const sub = document.createElement("div");
  sub.className = "qp-sub";
  const parts = [STATUS_TEXT[it.status] || it.status];
  if (it.status === "running" && it.run) parts.push(it.run);
  if (it.max_steps) parts.push(`前 ${it.max_steps} 步`);
  if (it.status === "failed" && it.error) parts.push(it.error);
  parts.push(timeAgo(it.created_at));
  sub.textContent = parts.join(" · ");
  card.appendChild(sub);

  if (it.status !== "running") attachDrag(card);
  return card;
}

// ---------------------------------------------------------------------------
// 拖拽：列表内排序（仅等待中卡片）；拖入栏底红色渐变区 = 删除
// ---------------------------------------------------------------------------

function attachDrag(card) {
  card.addEventListener("pointerdown", (e) => {
    if (e.button !== 0) return;
    dragState = { card, startX: e.clientX, startY: e.clientY,
                  active: false, overZone: false, insertIndex: null };
    try { card.setPointerCapture(e.pointerId); } catch { /* 无活动指针时容忍 */ }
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
  st.card.classList.add("dragging");
  const ph = document.createElement("div");
  ph.className = "qp-placeholder";
  ph.style.height = `${rect.height}px`;
  st.placeholder = ph;
  st.card.after(ph);
  $("qp-dropzone").classList.add("visible");
}

function updateTargets(st, e) {
  const zone = $("qp-dropzone");
  const zr = zone.getBoundingClientRect();
  st.overZone = e.clientY >= zr.top && e.clientY <= zr.bottom
             && e.clientX >= zr.left && e.clientX <= zr.right;
  zone.classList.toggle("active", st.overZone);
  if (st.overZone || st.card.dataset.status !== "queued") {
    st.insertIndex = null;
    showInsertLine(null, null);
    return;
  }
  const cards = [...$("qp-list").querySelectorAll(".qp-card.queued")]
    .filter((c) => c !== st.card);
  let idx = cards.length;
  for (let i = 0; i < cards.length; i++) {
    const r = cards[i].getBoundingClientRect();
    if (e.clientY < r.top + r.height / 2) { idx = i; break; }
  }
  st.insertIndex = idx;
  showInsertLine(idx, cards);
}

function showInsertLine(idx, cards) {
  if (idx === null) {
    if (insertLine) { insertLine.remove(); insertLine = null; }
    return;
  }
  if (!insertLine) {
    insertLine = document.createElement("div");
    insertLine.className = "qp-insert-line";
  }
  if (cards.length === 0) { $("qp-list").appendChild(insertLine); }
  else if (idx >= cards.length) { cards[cards.length - 1].after(insertLine); }
  else { cards[idx].before(insertLine); }
}

async function onDragEnd(e) {
  const st = dragState;
  if (!st || st.card !== e.currentTarget) return;
  dragState = null;
  if (!st.active) return;                 // 未达阈值 = 点击，无操作
  const card = st.card;
  const id = card.dataset.id;
  const name = card.dataset.name || "条目";
  const overZone = st.overZone;
  const insertIndex = st.insertIndex;
  cleanupDragVisual(st);
  dragging = false;

  if (overZone) {
    try {
      await postJSON(`/api/queue/${encodeURIComponent(id)}/remove`);
      toast(`已删除：${name}`);
    } catch (err) {
      toast(`删除失败：${err.message}`, "error");
    }
    forceRefresh();
    return;
  }
  if (card.dataset.status === "queued" && insertIndex !== null) {
    const others = [...$("qp-list").querySelectorAll(".qp-card.queued")]
      .filter((c) => c !== card).map((c) => c.dataset.id);
    const ids = [...others];
    ids.splice(insertIndex, 0, id);
    try {
      await postJSON("/api/queue/reorder", { ids });
    } catch (err) {
      toast(`排序失败：${err.message}`, "error");
    }
    forceRefresh();
    return;
  }
  forceRefresh();                         // 已结束卡片在列表内拖动 → 复位
}

function onDragCancel(e) {
  const st = dragState;
  if (!st || st.card !== e.currentTarget) return;
  dragState = null;
  if (!st.active) return;
  cleanupDragVisual(st);
  dragging = false;
  forceRefresh();
}

function cleanupDragVisual(st) {
  st.card.classList.remove("dragging");
  st.card.style.left = "";
  st.card.style.top = "";
  st.card.style.width = "";
  if (st.placeholder) st.placeholder.remove();
  if (insertLine) { insertLine.remove(); insertLine = null; }
  $("qp-dropzone").classList.remove("active", "visible");
}

async function forceRefresh() {
  try {
    renderQueuePanel(await getJSON("/api/queue"));
  } catch { /* 服务未就绪：忽略 */ }
}
