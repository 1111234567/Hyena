// 通知：作业状态转移检测（训练完成/出错、编码结束）+ 通知中心（铃铛）+ 可选系统通知。
// 检测在前端（对比前后快照）；历史存 localStorage（上限 50 条，刷新不丢）。
import { $, closeDrawer, openDrawer, timeAgo, toast } from "./ui.js";

const LS_ITEMS = "mt-notify-items";
const LS_SYS = "mt-notify-sys";
const MAX_ITEMS = 50;

let items = [];
let prevRunStatus = null;        // Map<name, status>（首次调用为 null = 只建基线）
let prevEncodeJobs = null;       // Map<name, job>
const manualStops = new Set();   // "encode:name"（用户主动停止 → 不通知）
let sysEnabled = false;

export function initNotify() {
  items = loadItems();
  sysEnabled = localStorage.getItem(LS_SYS) === "1";
  $("btn-notify").addEventListener("click", openNotifyDrawer);
  renderBadge();
}

/** 用户主动停止作业时登记（编码强杀无终态记录，靠此避免误报「结束」）。 */
export function markStopped(type, name) {
  manualStops.add(`${type}:${name}`);
}

/** 每轮 tick 调用：对比前后快照，产生通知（首次调用只建基线）。 */
export function processSnapshot(activity, runs, derived) {
  const nowRuns = new Map((runs || []).map((r) => [r.name, r]));
  const nowEncode = new Map(((activity && activity.jobs) || [])
    .filter((j) => j.type === "encode").map((j) => [j.name, j]));

  if (prevRunStatus === null) {
    prevRunStatus = new Map([...nowRuns].map(([k, v]) => [k, v.status]));
    prevEncodeJobs = nowEncode;
    return;
  }

  // 训练：running → done / error
  for (const [name, prev] of prevRunStatus) {
    if (prev !== "running") continue;
    const now = nowRuns.get(name);
    const st = now ? now.status : null;
    if (st === "done") {
      const bpb = now && now.bpb != null ? ` · bpb ${Number(now.bpb).toFixed(4)}` : "";
      pushNotify("训练完成", `${name}${bpb}`, "ok");
    } else if (st === "error") {
      pushNotify("训练出错", name, "error");
    }
  }
  prevRunStatus = new Map([...nowRuns].map(([k, v]) => [k, v.status]));

  // 编码：作业消失 → 查产物状态
  for (const [name] of prevEncodeJobs) {
    if (nowEncode.has(name)) continue;
    const key = `encode:${name}`;
    if (manualStops.has(key)) {
      manualStops.delete(key);
      continue;
    }
    const d = (derived || []).find((x) => x.name === name);
    if (d && d.status === "complete") {
      pushNotify("编码完成", `${name} · ${d.count} 分片`, "ok");
    } else if (d) {
      pushNotify("编码结束", `${name} · ${d.count}/${d.total || "?"} 分片`, "info");
    } else {
      pushNotify("编码结束", name, "info");
    }
  }
  prevEncodeJobs = nowEncode;
}

function pushNotify(title, body, kind) {
  items.unshift({ ts: Date.now() / 1000, title, body, kind, read: false });
  items = items.slice(0, MAX_ITEMS);
  saveItems();
  renderBadge();
  toast(`${title}：${body}`, kind === "error" ? "error" : "info");
  if (sysEnabled && "Notification" in window && Notification.permission === "granted") {
    try {
      new Notification(title, { body });
    } catch { /* 系统通知失败不影响页内 */ }
  }
}

function loadItems() {
  try {
    const raw = JSON.parse(localStorage.getItem(LS_ITEMS) || "[]");
    return Array.isArray(raw) ? raw : [];
  } catch {
    return [];
  }
}

function saveItems() {
  try {
    localStorage.setItem(LS_ITEMS, JSON.stringify(items));
  } catch { /* 存储不可用：忽略 */ }
}

function renderBadge() {
  const n = items.filter((i) => !i.read).length;
  const el = $("notify-count");
  if (!el) return;
  el.hidden = n === 0;
  el.textContent = n > 99 ? "99+" : String(n);
}

function openNotifyDrawer() {
  openDrawer("通知", (body) => {
    body.innerHTML = "";
    const grid = document.createElement("div");
    grid.className = "f-grid";
    body.appendChild(grid);

    // 系统通知开关 + 清空
    const row = document.createElement("div");
    row.className = "row";
    const label = document.createElement("label");
    label.className = "chk";
    const cb = document.createElement("input");
    cb.type = "checkbox";
    cb.checked = sysEnabled;
    cb.addEventListener("change", async () => {
      if (cb.checked) {
        if (!("Notification" in window)) {
          toast("当前浏览器不支持系统通知", "error");
          cb.checked = false;
          return;
        }
        const perm = await Notification.requestPermission();
        if (perm !== "granted") {
          toast("未获得通知权限", "error");
          cb.checked = false;
          return;
        }
      }
      sysEnabled = cb.checked;
      localStorage.setItem(LS_SYS, cb.checked ? "1" : "0");
      toast(cb.checked ? "系统通知已开启" : "系统通知已关闭");
    });
    label.append(cb, document.createTextNode(" 系统通知（窗口不在前台时弹出）"));
    row.appendChild(label);
    const clear = document.createElement("button");
    clear.className = "btn small";
    clear.textContent = "清空";
    clear.onclick = () => {
      items = [];
      saveItems();
      renderBadge();
      closeDrawer();
      toast("通知已清空");
    };
    row.appendChild(clear);
    grid.appendChild(row);

    // 列表
    if (!items.length) {
      const empty = document.createElement("div");
      empty.className = "muted";
      empty.textContent = "（暂无通知）";
      grid.appendChild(empty);
    } else {
      const list = document.createElement("div");
      list.className = "notify-list";
      for (const it of items) {
        const rowEl = document.createElement("div");
        rowEl.className = `notify-item ${it.kind || "info"}`;
        const t = document.createElement("div");
        t.className = "notify-title";
        t.textContent = it.title;
        const b = document.createElement("div");
        b.className = "notify-body";
        b.textContent = it.body;
        const ts = document.createElement("div");
        ts.className = "notify-time";
        ts.textContent = timeAgo(it.ts);
        rowEl.append(t, b, ts);
        list.appendChild(rowEl);
      }
      grid.appendChild(list);
    }

    // 打开即已读
    items = items.map((i) => ({ ...i, read: true }));
    saveItems();
    renderBadge();
  });
}
