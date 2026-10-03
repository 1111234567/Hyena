// 队列：活跃条下的队列摘要 + 管理抽屉（列表 / 立即启动 / 移除）。
import { getJSON, postJSON } from "./api.js";
import { $, openDrawer, timeAgo, toast } from "./ui.js";

const STATUS_TEXT = { queued: "等待", running: "运行中", done: "已完成",
                      failed: "失败", stopped: "已停止" };
let onChanged = () => {};

export function initQueueView(options) {
  onChanged = (options && options.onChanged) || onChanged;
  const bar = $("queue-bar");
  if (bar) bar.addEventListener("click", openQueueDrawer);
}

export function renderQueueBar(data) {
  const el = $("queue-bar");
  if (!el) return;
  const items = (data && data.items) || [];
  const waiting = items.filter((i) => i.status === "queued").length;
  const running = items.filter((i) => i.status === "running").length;
  if (!waiting && !running) {
    el.hidden = true;
    return;
  }
  el.hidden = false;
  const parts = [];
  if (running) parts.push("队列中运行：1");
  if (waiting) parts.push(`等待：${waiting} 个`);
  el.textContent = `队列 · ${parts.join(" · ")} · 点击管理`;
}

export function openQueueDrawer() {
  openDrawer("训练队列", (body) => {
    renderQueueDrawer(body);
  });
}

async function renderQueueDrawer(body) {
  body.innerHTML = '<div class="muted">加载中…</div>';
  let data;
  try {
    data = await getJSON("/api/queue");
  } catch (e) {
    body.innerHTML = "";
    const err = document.createElement("div");
    err.className = "muted";
    err.textContent = `加载失败：${e.message}`;
    body.appendChild(err);
    return;
  }
  body.innerHTML = "";
  const grid = document.createElement("div");
  grid.className = "f-grid";
  body.appendChild(grid);

  const hint = document.createElement("div");
  hint.className = "sub";
  hint.textContent = "空闲时自动启动队头（每 30 秒检查一次；控制台关闭时队列暂停）";
  grid.appendChild(hint);

  if (!data.items.length) {
    const empty = document.createElement("div");
    empty.className = "muted";
    empty.textContent = "（队列为空）";
    grid.appendChild(empty);
    return;
  }

  const order = { running: 0, queued: 1, failed: 2, stopped: 2, done: 2 };
  const items = [...data.items]
    .sort((a, b) => (order[a.status] ?? 3) - (order[b.status] ?? 3));
  const list = document.createElement("div");
  list.className = "rows";
  for (const it of items) {
    const row = document.createElement("div");
    row.className = "row-item";
    const badge = document.createElement("span");
    badge.className = "badge";
    badge.textContent = STATUS_TEXT[it.status] || it.status;
    const wrap = document.createElement("span");
    wrap.className = "grow";
    const b = document.createElement("b");
    b.textContent = it.name;
    const sub = document.createElement("div");
    sub.className = "sub";
    const parts = [`排入 ${timeAgo(it.created_at)}`];
    if (it.run) parts.push(`run ${it.run}`);
    if (it.error) parts.push(it.error);
    sub.textContent = parts.join(" · ");
    wrap.append(b, sub);

    if (it.status === "queued") {
      const startBtn = document.createElement("button");
      startBtn.className = "btn small";
      startBtn.textContent = "立即启动";
      startBtn.disabled = !!data.busy;
      startBtn.onclick = async () => {
        try {
          await postJSON(`/api/queue/${encodeURIComponent(it.id)}/start`);
          toast(`已启动：${it.name}`);
          onChanged();
          renderQueueDrawer(body);
        } catch (e) {
          toast(`启动失败：${e.message}`, "error");
        }
      };
      row.appendChild(startBtn);
    }
    const rm = document.createElement("button");
    rm.className = "btn danger small";
    rm.textContent = "移除";
    rm.onclick = async () => {
      if (it.status === "running"
          && !confirm(`该条目正在运行（${it.run}）；仅从队列列表移除（不停止训练）？`)) return;
      try {
        await postJSON(`/api/queue/${encodeURIComponent(it.id)}/remove`);
        toast(`已移除：${it.name}`);
        onChanged();
        renderQueueDrawer(body);
      } catch (e) {
        toast(`移除失败：${e.message}`, "error");
      }
    };
    row.append(wrap, badge, rm);
    list.appendChild(row);
  }
  grid.appendChild(list);
}
