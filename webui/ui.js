// 界面小工具：toast / 格式化 / DOM 助手。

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

let toastTimer = null;

export function toast(msg, kind = "info") {
  const el = document.getElementById("toast");
  el.textContent = msg;
  el.classList.toggle("error", kind === "error");
  el.hidden = false;
  clearTimeout(toastTimer);
  toastTimer = setTimeout(() => { el.hidden = true; }, 4000);
}
