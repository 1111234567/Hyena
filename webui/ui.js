// 界面小工具：toast / 格式化 / 抽屉 / DOM 助手。

export function $(id) {
  return document.getElementById(id);
}

export function fmtDur(s) {
  s = Math.round(s);
  if (s < 90) return `${s}s`;
  const m = Math.floor(s / 60);
  const r = s % 60;
  return `${m}m${String(r).padStart(2, "0")}s`;
}

export function timeAgo(ts) {
  const d = Date.now() / 1000 - ts;
  if (d < 60) return `${Math.max(0, Math.round(d))}s 前`;
  if (d < 3600) return `${Math.round(d / 60)}m 前`;
  if (d < 86400) return `${Math.round(d / 3600)}h 前`;
  return `${Math.round(d / 86400)}d 前`;
}

export function fmtBytes(n) {
  if (n == null) return "—";
  const TB = 1024 ** 4, GB = 1024 ** 3, MB = 1024 ** 2, KB = 1024;
  if (n >= TB) return (n / TB).toFixed(2) + " TB";
  if (n >= GB) return (n / GB).toFixed(2) + " GB";
  if (n >= MB) return (n / MB).toFixed(1) + " MB";
  if (n >= KB) return (n / KB).toFixed(1) + " KB";
  return n + " B";
}

export function fmtCount(n) {
  if (n == null) return "—";
  if (n >= 1e8) return (n / 1e8).toFixed(2) + " 亿";
  if (n >= 1e4) return (n / 1e4).toFixed(1) + " 万";
  return String(n);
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
  el.textContent = msg;
  el.classList.toggle("error", kind === "error");
  el.hidden = false;
  clearTimeout(toastTimer);
  toastTimer = setTimeout(() => { el.hidden = true; }, 4000);
}

// ---------------------------------------------------------------------------
// 抽屉（右侧滑出；不嵌套——再次 open 会重建内容）
// ---------------------------------------------------------------------------

let escInstalled = false;

export function initDrawer() {
  document.getElementById("drawer-close").addEventListener("click", closeDrawer);
  document.getElementById("drawer-mask").addEventListener("click", closeDrawer);
  if (!escInstalled) {
    window.addEventListener("keydown", (e) => {
      if (e.key === "Escape") closeDrawer();
    });
    escInstalled = true;
  }
}

export function openDrawer(title, buildBody) {
  document.getElementById("drawer-title").textContent = title;
  const body = document.getElementById("drawer-body");
  body.innerHTML = "";
  buildBody(body);
  document.getElementById("drawer").hidden = false;
  document.getElementById("drawer-mask").hidden = false;
}

export function closeDrawer() {
  document.getElementById("drawer").hidden = true;
  document.getElementById("drawer-mask").hidden = true;
}
