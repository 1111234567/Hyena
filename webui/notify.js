// 通知：作业状态转移检测（训练完成/出错、编码结束、词表训练完成/失败）+ 通知中心（铃铛）+ 可选系统通知。
// 检测在前端（对比前后快照）；历史存 localStorage（上限 50 条，刷新不丢）。
import { $, closeDrawer, getDrawerToken, openDrawer, timeAgo, toast } from "./ui.js";

const LS_ITEMS = "mt-notify-items";
const LS_SYS = "mt-notify-sys";
const MAX_ITEMS = 50;
const MANUAL_STOP_TTL_MS = 60000;
const TOK_FINISH_WAIT_MS = 8000;
const TOK_FINISH_MAX_MS = 15000;

let items = [];
let prevRunStatus = null;         // Map<name, status>（首次调用为 null = 只建基线）
let prevEncodeJobs = null;        // Map<name, job>
let prevTokJobs = null;           // Map<name, job>
const manualStops = new Map();    // "type:name" -> timestamp（用户主动停止 → 不通知，防泄漏）
const pendingTokFinish = new Map(); // name -> { prevTokenizers, at }（等 overview 5s 同步终态）
let sysEnabled = false;
let notifyDrawerToken = 0;

export function initNotify() {
  items = loadItems();
  try {
    sysEnabled = localStorage.getItem(LS_SYS) === "1";
  } catch {
    sysEnabled = false;
  }
  const btn = $("btn-notify");
  if (btn) btn.addEventListener("click", toggleNotifyDrawer);
  renderBadge();
}

/** 用户主动停止作业时登记（编码 / 词表强杀无终态记录，靠此避免误报「结束 / 失败」）。 */
export function markStopped(type, name) {
  if (!type || !name) return;
  manualStops.set(`${type}:${name}`, Date.now());
  if (type === "tok_train") pendingTokFinish.delete(name);
}

function consumeManualStop(type, name) {
  const key = `${type}:${name}`;
  if (!manualStops.has(key)) return false;
  manualStops.delete(key);
  return true;
}

function pruneManualStops(now) {
  for (const [key, ts] of manualStops) {
    if (now - ts > MANUAL_STOP_TTL_MS) manualStops.delete(key);
  }
}

function inspectTokOutcome(name, tokenizers) {
  const list = Array.isArray(tokenizers) ? tokenizers : [];
  const tok = list.find((t) => t && t.name === name);
  if (!tok) return { state: "missing" };
  if (tok.error) return { state: "error", detail: `${name} · ${tok.error}` };
  if (tok.status === "running") return { state: "pending" };
  const parts = [name];
  if (tok.vocab_size) parts.push(`${tok.vocab_size} 词`);
  if (tok.is_superbpe) parts.push("SuperBPE");
  return { state: "ok", detail: parts.join(" · ") };
}

/** 每轮快照/域更新调用：对比前后快照，产生通知（首次调用只建基线）。 */
export function processSnapshot(activity, runs, derived, tokenizers = []) {
  const now = Date.now();
  pruneManualStops(now);

  const jobs = (activity && Array.isArray(activity.jobs)) ? activity.jobs : [];
  const nowRuns = new Map((runs || []).map((r) => [r.name, r]));
  const nowEncode = new Map(jobs.filter((j) => j && j.type === "encode" && j.name)
    .map((j) => [j.name, j]));
  const nowTok = new Map(jobs.filter((j) => j && j.type === "tok_train" && j.name)
    .map((j) => [j.name, j]));

  if (prevRunStatus === null) {
    prevRunStatus = new Map([...nowRuns].map(([k, v]) => [k, v.status]));
    prevEncodeJobs = nowEncode;
    prevTokJobs = nowTok;
    return;
  }

  // 1) 训练：running → done / error
  for (const [name, prev] of prevRunStatus) {
    if (prev !== "running") continue;
    const cur = nowRuns.get(name);
    const st = cur ? cur.status : null;
    if (st === "done") {
      const bpb = cur && cur.bpb != null ? ` · bpb ${Number(cur.bpb).toFixed(4)}` : "";
      pushNotify("训练完成", `${name}${bpb}`, "ok");
    } else if (st === "error") {
      pushNotify("训练出错", name, "error");
    }
  }
  prevRunStatus = new Map([...nowRuns].map(([k, v]) => [k, v.status]));

  // 2) 编码：作业消失 → 查产物状态
  for (const [name] of prevEncodeJobs) {
    if (nowEncode.has(name)) continue;
    if (consumeManualStop("encode", name)) continue;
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

  // 3) 词表训练：作业消失 → 结合 overview.tokenizers 判完成/失败（兼容 overview 5s 节拍延迟）
  for (const [name] of prevTokJobs) {
    if (nowTok.has(name)) continue;
    if (consumeManualStop("tok_train", name)) continue;
    const outcome = inspectTokOutcome(name, tokenizers);
    if (outcome.state === "ok") {
      pushNotify("词表训练完成", outcome.detail, "ok");
    } else if (outcome.state === "error") {
      pushNotify("词表训练失败", outcome.detail, "error");
    } else {
      pendingTokFinish.set(name, { prevTokenizers: tokenizers, at: now });
    }
  }
  prevTokJobs = nowTok;

  // 结算等待 overview 刷新的词表终态
  for (const [name, info] of [...pendingTokFinish]) {
    if (nowTok.has(name)) {
      pendingTokFinish.delete(name);
      continue;
    }
    if (consumeManualStop("tok_train", name)) {
      pendingTokFinish.delete(name);
      continue;
    }
    const outcome = inspectTokOutcome(name, tokenizers);
    if (outcome.state === "ok") {
      pendingTokFinish.delete(name);
      pushNotify("词表训练完成", outcome.detail, "ok");
    } else if (outcome.state === "error") {
      pendingTokFinish.delete(name);
      pushNotify("词表训练失败", outcome.detail, "error");
    } else if (outcome.state === "missing"
        && (tokenizers !== info.prevTokenizers || now - info.at > TOK_FINISH_WAIT_MS)) {
      pendingTokFinish.delete(name);
      pushNotify("词表训练失败", `${name}（未生成有效词表）`, "error");
    } else if (now - info.at > TOK_FINISH_MAX_MS) {
      pendingTokFinish.delete(name);
      pushNotify("词表训练结束", name, "info");
    }
  }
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

function toggleNotifyDrawer() {
  if (notifyDrawerToken && notifyDrawerToken === getDrawerToken()) {
    void closeDrawer(true);
    return;
  }
  notifyDrawerToken = openDrawer("通知", (body) => {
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
      try { localStorage.setItem(LS_SYS, cb.checked ? "1" : "0"); } catch { /* ignore */ }
      toast(cb.checked ? "系统通知已开启" : "系统通知已关闭");
    });
    const span = document.createElement("span");
    span.textContent = "系统通知（窗口不在前台时弹出）";
    label.append(cb, span);
    row.appendChild(label);

    const grow = document.createElement("span");
    grow.className = "grow";
    row.appendChild(grow);

    const clear = document.createElement("button");
    clear.type = "button";
    clear.className = "btn small";
    clear.textContent = "清空";
    clear.disabled = !items.length;
    clear.addEventListener("click", () => {
      items = [];
      saveItems();
      renderBadge();
      void closeDrawer(true);
      toast("通知已清空");
    });
    row.appendChild(clear);
    grid.appendChild(row);

    // 列表
    if (!items.length) {
      const empty = document.createElement("div");
      empty.className = "empty-hint muted";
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
        t.textContent = it.title || "";
        const b = document.createElement("div");
        b.className = "notify-body";
        b.textContent = it.body || "";
        const ts = document.createElement("div");
        ts.className = "notify-time tabular";
        ts.textContent = timeAgo(it.ts);
        rowEl.append(t, b, ts);
        list.appendChild(rowEl);
      }
      grid.appendChild(list);
    }

    // 打开即已读
    if (items.some((i) => !i.read)) {
      items = items.map((i) => ({ ...i, read: true }));
      saveItems();
      renderBadge();
    }
  }, {
    size: "compact",
    onClose: () => { notifyDrawerToken = 0; },
  });
}
