// 界面小工具：toast / 格式化 / 抽屉（代际令牌 + 防丢草稿）/ 暗色确认弹窗 / DOM 助手。

export function $(id) {
  return document.getElementById(id);
}

export function fmtDur(s) {
  if (s == null || s === "" || typeof s === "boolean") return "—";
  const n = Number(s);
  if (!Number.isFinite(n)) return "—";
  const total = Math.max(0, Math.round(n));
  if (total < 60) return `${total}s`;
  if (total < 3600) {
    const m = Math.floor(total / 60);
    const r = total % 60;
    return `${m}m${String(r).padStart(2, "0")}s`;
  }
  if (total < 86400) {
    const h = Math.floor(total / 3600);
    const m = Math.floor((total % 3600) / 60);
    return `${h}h${String(m).padStart(2, "0")}m`;
  }
  const d = Math.floor(total / 86400);
  const h = Math.floor((total % 86400) / 3600);
  return `${d}d ${h}h`;
}

export function timeAgo(ts) {
  if (ts == null || ts === "" || typeof ts === "boolean") return "—";
  const n = Number(ts);
  if (!Number.isFinite(n) || n <= 0) return "—";
  const d = Date.now() / 1000 - n;
  if (!Number.isFinite(d)) return "—";
  if (d < 60) return `${Math.max(0, Math.round(d))}s 前`;
  if (d < 3600) return `${Math.round(d / 60)}m 前`;
  if (d < 86400) return `${Math.round(d / 3600)}h 前`;
  return `${Math.round(d / 86400)}d 前`;
}

export function fmtBytes(n) {
  if (n == null || n === "" || typeof n === "boolean") return "—";
  const v = Number(n);
  if (!Number.isFinite(v)) return "—";
  const TB = 1024 ** 4, GB = 1024 ** 3, MB = 1024 ** 2, KB = 1024;
  if (v >= TB) return (v / TB).toFixed(2) + " TB";
  if (v >= GB) return (v / GB).toFixed(2) + " GB";
  if (v >= MB) return (v / MB).toFixed(1) + " MB";
  if (v >= KB) return (v / KB).toFixed(1) + " KB";
  return Math.round(v) + " B";
}

export function fmtCount(n) {
  if (n == null || n === "" || typeof n === "boolean") return "—";
  const v = Number(n);
  if (!Number.isFinite(v)) return "—";
  if (v >= 1e8) return (v / 1e8).toFixed(2) + " 亿";
  if (v >= 1e4) return (v / 1e4).toFixed(1) + " 万";
  return String(v);
}

// 预计完成时间：短则「约 N 分钟」，长则「预计 HH:MM（约 H 小时 M 分）」。
export function fmtEta(s) {
  if (s == null || !Number.isFinite(s)) return null;
  if (s < 60) return "即将完成";
  const totalMin = Math.round(s / 60);
  if (totalMin < 60) return `约 ${totalMin} 分钟`;
  const t = new Date(Date.now() + s * 1000);
  const hh = String(t.getHours()).padStart(2, "0");
  const mm = String(t.getMinutes()).padStart(2, "0");
  const h = Math.floor(totalMin / 60);
  const m = totalMin % 60;
  return `预计 ${hh}:${mm}（约 ${h} 小时${m > 0 ? ` ${m} 分` : ""}）`;
}

// 每秒速率 → 每小时显示值（字符串）；无效时返回 null。
export function fmtRateHour(perSecond) {
  if (perSecond == null || !Number.isFinite(perSecond) || perSecond <= 0) return null;
  const perHour = perSecond * 3600;
  if (perHour >= 100) return String(Math.round(perHour));
  if (perHour >= 10) return perHour.toFixed(1);
  return perHour.toFixed(2);
}

let toastTimer = null;

export function toast(msg, kind = "info") {
  const el = document.getElementById("toast");
  if (!el) return;
  el.textContent = msg;
  el.classList.toggle("error", kind === "error");
  el.hidden = false;
  clearTimeout(toastTimer);
  toastTimer = setTimeout(() => { el.hidden = true; }, 4000);
}

// ---------------------------------------------------------------------------
// 抽屉与确认弹窗共享的全局键盘（ESC 优先关弹窗，其次关抽屉）
// ---------------------------------------------------------------------------

let keydownInstalled = false;
let modalState = null;

function ensureGlobalKeydown() {
  if (keydownInstalled) return;
  keydownInstalled = true;
  window.addEventListener("keydown", (e) => {
    if (e.key !== "Escape") return;
    if (e.isComposing || e.keyCode === 229) return;
    if (e.defaultPrevented) return;
    if (modalState) {
      e.preventDefault();
      modalState.settle(false);
      return;
    }
    if (!drawerOpen) return;
    const t = e.target;
    if (t && t.tagName === "SELECT") return;
    e.preventDefault();
    void closeDrawer(false);
  });
}

// ---------------------------------------------------------------------------
// 暗色确认弹窗（非阻塞，替换全站原生 confirm()；Promise 防重入）
// ---------------------------------------------------------------------------

export function confirmDialog({
  title = "确认操作",
  message = "",
  detail = "",
  confirmText = "确认",
  cancelText = "取消",
  danger = false,
} = {}) {
  if (modalState) return Promise.resolve(false);

  const mask = document.getElementById("modal-mask");
  const dialog = document.getElementById("modal-dialog");
  if (!mask || !dialog) {
    const text = [title, message, detail].filter(Boolean).join("\n\n");
    return Promise.resolve(window.confirm(text));
  }

  ensureGlobalKeydown();

  return new Promise((resolve) => {
    const prevFocus = document.activeElement instanceof HTMLElement
      ? document.activeElement
      : null;

    dialog.innerHTML = "";

    const head = document.createElement("div");
    head.className = "modal-head";
    const h3 = document.createElement("h3");
    h3.id = "modal-title";
    h3.className = "modal-title";
    h3.textContent = title || "确认操作";
    head.appendChild(h3);

    const body = document.createElement("div");
    body.className = "modal-body";
    if (message) {
      const msgEl = document.createElement("div");
      msgEl.className = "modal-msg";
      msgEl.textContent = message;
      body.appendChild(msgEl);
    }
    if (detail) {
      const detEl = document.createElement("div");
      detEl.className = "modal-detail sub";
      detEl.textContent = detail;
      body.appendChild(detEl);
    }

    const actions = document.createElement("div");
    actions.className = "modal-actions";
    const cancelBtn = document.createElement("button");
    cancelBtn.type = "button";
    cancelBtn.className = "btn";
    cancelBtn.textContent = cancelText || "取消";
    const confirmBtn = document.createElement("button");
    confirmBtn.type = "button";
    confirmBtn.className = danger ? "btn danger" : "btn primary";
    confirmBtn.textContent = confirmText || "确认";
    actions.append(cancelBtn, confirmBtn);

    dialog.append(head, body, actions);

    let settled = false;
    const onMaskClick = () => settle(false);

    function settle(result) {
      if (settled) return;
      settled = true;
      modalState = null;
      mask.removeEventListener("click", onMaskClick);
      dialog.hidden = true;
      mask.hidden = true;
      dialog.innerHTML = "";
      if (prevFocus && prevFocus.isConnected && typeof prevFocus.focus === "function") {
        try { prevFocus.focus({ preventScroll: true }); } catch { /* ignore */ }
      }
      resolve(Boolean(result));
    }

    cancelBtn.addEventListener("click", () => settle(false));
    confirmBtn.addEventListener("click", () => settle(true));
    mask.addEventListener("click", onMaskClick);

    modalState = { settle };
    mask.hidden = false;
    dialog.hidden = false;
    const focusTarget = danger ? cancelBtn : confirmBtn;
    try { focusTarget.focus({ preventScroll: true }); } catch { /* ignore */ }
  });
}

// ---------------------------------------------------------------------------
// 抽屉（右侧滑出；代际令牌防异步串写 + 关闭前草稿保护 + 焦点/滚动复位）
// ---------------------------------------------------------------------------

let drawerInited = false;
let drawerToken = 0;
let drawerOpen = false;
let drawerDirty = false;
let drawerClosing = false;
let drawerOpts = {};
let prevFocusEl = null;

export function initDrawer() {
  if (drawerInited) return;
  drawerInited = true;
  const closeBtn = document.getElementById("drawer-close");
  const mask = document.getElementById("drawer-mask");
  if (closeBtn) closeBtn.addEventListener("click", () => { void closeDrawer(false); });
  if (mask) mask.addEventListener("click", () => { void closeDrawer(false); });
  ensureGlobalKeydown();
}

export function getDrawerToken() {
  return drawerOpen ? drawerToken : 0;
}

export function setDrawerDirty(token, dirty) {
  if (!drawerOpen || token !== drawerToken) return;
  drawerDirty = Boolean(dirty);
}

export function openDrawer(title, buildBody, options = {}) {
  const drawer = document.getElementById("drawer");
  const mask = document.getElementById("drawer-mask");
  const titleEl = document.getElementById("drawer-title");
  const body = document.getElementById("drawer-body");
  if (!drawer || !mask || !body) return 0;

  ensureGlobalKeydown();

  if (drawerOpen) {
    const prevOnClose = drawerOpts && drawerOpts.onClose;
    drawerOpts = {};
    drawerDirty = false;
    drawerClosing = false;
    if (typeof prevOnClose === "function") {
      try { prevOnClose(); } catch (e) { console.error("[ui] drawer onClose error:", e); }
    }
  } else {
    prevFocusEl = document.activeElement instanceof HTMLElement
      ? document.activeElement
      : null;
  }

  drawerToken += 1;
  const token = drawerToken;
  drawerOpen = true;
  drawerDirty = false;
  drawerClosing = false;
  drawerOpts = (options && typeof options === "object") ? options : {};

  drawer.classList.remove("compact", "wide");
  if (drawerOpts.size === "compact") drawer.classList.add("compact");
  else if (drawerOpts.size === "wide") drawer.classList.add("wide");

  if (titleEl) titleEl.textContent = title == null ? "" : String(title);
  body.innerHTML = "";
  body.scrollTop = 0;

  drawer.hidden = false;
  mask.hidden = false;

  if (typeof buildBody === "function") {
    buildBody(body, token);
  }

  if (drawerOpen && drawerToken === token) {
    const active = document.activeElement;
    if (!active || !drawer.contains(active)) {
      if (!drawer.hasAttribute("tabindex")) drawer.setAttribute("tabindex", "-1");
      try { drawer.focus({ preventScroll: true }); } catch { /* ignore */ }
    }
  }
  return token;
}

function finishCloseDrawer() {
  drawerOpen = false;
  drawerDirty = false;
  drawerClosing = false;
  const onClose = drawerOpts && drawerOpts.onClose;
  drawerOpts = {};

  const drawer = document.getElementById("drawer");
  const mask = document.getElementById("drawer-mask");
  const body = document.getElementById("drawer-body");
  if (drawer) {
    drawer.hidden = true;
    drawer.classList.remove("compact", "wide");
  }
  if (mask) mask.hidden = true;
  if (body) {
    body.innerHTML = "";
    body.scrollTop = 0;
  }

  if (typeof onClose === "function") {
    try { onClose(); } catch (e) { console.error("[ui] drawer onClose error:", e); }
  }

  const target = prevFocusEl;
  prevFocusEl = null;
  if (target && target.isConnected && typeof target.focus === "function") {
    try { target.focus({ preventScroll: true }); } catch { /* ignore */ }
  }
}

export async function closeDrawer(force = false) {
  const isForce = force === true;
  if (!drawerOpen) return true;
  if (drawerClosing && !isForce) return false;

  const myToken = drawerToken;
  if (!isForce) {
    const before = drawerOpts && typeof drawerOpts.onBeforeClose === "function"
      ? drawerOpts.onBeforeClose
      : null;
    if (before || drawerDirty) {
      drawerClosing = true;
      try {
        if (before) {
          const ok = await before();
          if (!drawerOpen || drawerToken !== myToken) return false;
          if (ok === false) return false;
        } else if (drawerDirty) {
          const ok = await confirmDialog({
            title: "放弃未保存修改？",
            message: "当前表单包含未保存的更改，关闭抽屉将丢失这些内容。",
            confirmText: "放弃并关闭",
            cancelText: "继续编辑",
            danger: true,
          });
          if (!drawerOpen || drawerToken !== myToken) return false;
          if (!ok) return false;
        }
      } finally {
        if (drawerToken === myToken) drawerClosing = false;
      }
    }
  }

  if (!drawerOpen || drawerToken !== myToken) return false;
  finishCloseDrawer();
  return true;
}
