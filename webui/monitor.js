// 资源监视：顶栏紧凑显示（CPU / 内存）+ 详细抽屉（每核热条 / 每任务 IO / 磁盘域）。
import { getJSON } from "./api.js";
import { $, fmtBytes, openDrawer } from "./ui.js";

let latest = null;

export function getLatestMonitor() {
  return latest;
}

export function initMonitor() {
  $("topbar-res").addEventListener("click", openMonitorDrawer);
}

export async function pollMonitor() {
  try {
    latest = await getJSON("/api/monitor");
  } catch {
    return;
  }
  renderTopbar(latest);
  updateDrawer(latest);
}

function renderTopbar(data) {
  const el = $("topbar-res");
  if (!el) return;
  const cpu = data.cpu;
  const cpuText = cpu && cpu.total != null
    ? `CPU ${Math.round(cpu.total * 100)}%`
    : "CPU —";
  const mem = data.memory;
  const memText = mem
    ? `内存 ${(mem.used / 1024 ** 3).toFixed(1)}/${(mem.total / 1024 ** 3).toFixed(0)}G`
    : "";
  el.textContent = [cpuText, memText].filter(Boolean).join(" · ");
}

function openMonitorDrawer() {
  openDrawer("资源监视", (body) => {
    const panel = document.createElement("div");
    panel.id = "monitor-panel";
    panel.innerHTML = latest ? buildDrawerHTML(latest) : '<div class="muted">采样中…</div>';
    body.appendChild(panel);
  });
}

function updateDrawer(data) {
  const panel = document.getElementById("monitor-panel");
  if (panel) panel.innerHTML = buildDrawerHTML(data);
}

function buildDrawerHTML(d) {
  const parts = [];

  if (d.memory) {
    const pct = Math.round(d.memory.percent * 100);
    parts.push(`<div class="mon-section"><h4>内存</h4>
      <div class="mem-bar"><i style="width:${pct}%"></i></div>
      <div class="muted">${fmtBytes(d.memory.used)} / ${fmtBytes(d.memory.total)}（${pct}%）</div></div>`);
  }

  if (d.cpu && d.cpu.per_core && d.cpu.per_core.length) {
    let cells = "";
    for (const v of d.cpu.per_core) {
      const hue = 210 - Math.round(v * 210);   // 蓝(0%) → 红(100%)
      cells += `<span class="core-cell" style="background:hsl(${hue}, 75%, ${38 + v * 18}%)" title="${Math.round(v * 100)}%"></span>`;
    }
    const totalText = d.cpu.total != null ? `${Math.round(d.cpu.total * 100)}%` : "采样中";
    parts.push(`<div class="mon-section"><h4>CPU（${d.cpu.cores} 逻辑核 · 总 ${totalText}）</h4>
      <div class="core-grid">${cells}</div></div>`);
  }

  if (d.tasks && d.tasks.length) {
    let rows = "";
    for (const t of d.tasks) {
      const r = t.read_mb_s != null ? t.read_mb_s.toFixed(1) : "—";
      const w = t.write_mb_s != null ? t.write_mb_s.toFixed(1) : "—";
      rows += `<tr><td>${esc(t.name || "—")}</td><td>${t.pids}</td><td>${r}</td><td>${w}</td></tr>`;
    }
    parts.push(`<div class="mon-section"><h4>作业 IO（MB/s）</h4>
      <table class="compare-table"><thead><tr><th>作业</th><th>进程</th><th>读</th><th>写</th></tr></thead><tbody>${rows}</tbody></table></div>`);
  } else {
    parts.push('<div class="mon-section"><h4>作业 IO</h4><div class="muted">当前无活跃作业</div></div>');
  }

  if (d.disk) {
    const domains = d.disk.domains || {};
    const labels = { derived: "编码产物", runs: "训练输出", tokenizers: "词表", data_sources: "数据集" };
    let rows = "";
    for (const [key, label] of Object.entries(labels)) {
      if (domains[key] != null) rows += `<tr><td>${label}</td><td>${fmtBytes(domains[key])}</td></tr>`;
    }
    let drives = "";
    for (const dr of d.disk.drives || []) {
      drives += `<div class="muted">${dr.drive} 可用 ${fmtBytes(dr.free)} / 共 ${fmtBytes(dr.total)}</div>`;
    }
    parts.push(`<div class="mon-section"><h4>磁盘</h4>
      <table class="compare-table"><tbody>${rows}</tbody></table>${drives}</div>`);
  }

  return parts.join("");
}

function esc(s) {
  return String(s).replace(/[&<>"]/g,
    (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[c]));
}
