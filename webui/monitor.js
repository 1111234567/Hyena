// 资源监视：顶栏紧凑显示（CPU / 内存）+ 轻量抽屉（GPU/显存 / 内存 / 每核热条 / 作业 IO / 磁盘域）。
// 数据由推送帧驱动（app.js 调 renderMonitor）；抽屉打开时原地 patch，关闭后零 DOM 写入。
import { $, closeDrawer, fmtBytes, getDrawerToken, openDrawer } from "./ui.js";
import * as space from "./space.js";

const DOMAIN_LABELS = [
  ["derived", "编码产物"],
  ["runs", "训练输出"],
  ["tokenizers", "词表"],
  ["data_sources", "数据集"],
];

let latest = null;
let lastTopbarText = "";
let myDrawerToken = 0;
let refs = null;

export function initMonitor() {
  const btn = $("topbar-res");
  if (btn) btn.addEventListener("click", toggleMonitorDrawer);
}

export function renderMonitor(data) {
  if (data) {
    latest = data;
    renderTopbar(data);
  }
  updateDrawer();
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
  const text = [cpuText, memText].filter(Boolean).join(" · ");
  if (text !== lastTopbarText) {
    lastTopbarText = text;
    el.textContent = text;
  }
}

function setResActive(active) {
  const btn = $("topbar-res");
  if (!btn) return;
  btn.classList.toggle("active", Boolean(active));
  btn.setAttribute("aria-expanded", String(Boolean(active)));
}

function toggleMonitorDrawer() {
  if (myDrawerToken && myDrawerToken === getDrawerToken()) {
    void closeDrawer(true);
    return;
  }
  myDrawerToken = openDrawer("资源监视", (body) => {
    refs = buildDrawerScaffold(body);
    patchDrawer(refs, latest, space.getDomain("gpu"));
  }, {
    size: "compact",
    onClose: () => {
      myDrawerToken = 0;
      refs = null;
      setResActive(false);
    },
  });
  setResActive(Boolean(myDrawerToken));
}

function updateDrawer() {
  if (!myDrawerToken || myDrawerToken !== getDrawerToken() || !refs) return;
  if (!refs.root || !refs.root.isConnected) {
    refs = null;
    myDrawerToken = 0;
    return;
  }
  patchDrawer(refs, latest, space.getDomain("gpu"));
}

// ---------------------------------------------------------------------------
// 抽屉骨架搭建（打开时建一次，后续 2s 推送原地 patch 文本/宽度/色彩）
// ---------------------------------------------------------------------------

function makeSection(title) {
  const sec = document.createElement("div");
  sec.className = "mon-section";
  const h4 = document.createElement("h4");
  h4.textContent = title;
  sec.appendChild(h4);
  return { sec, h4 };
}

function buildDrawerScaffold(body) {
  const root = document.createElement("div");
  root.id = "monitor-panel";

  // 1) GPU / 显存
  const gpuSec = makeSection("GPU / 显存");
  const gpuEmpty = document.createElement("div");
  gpuEmpty.className = "muted";
  const gpuList = document.createElement("div");
  gpuList.className = "mon-gpu-list";
  gpuSec.sec.append(gpuEmpty, gpuList);
  root.appendChild(gpuSec.sec);

  // 2) 内存
  const memSec = makeSection("内存");
  const memBar = document.createElement("div");
  memBar.className = "mem-bar";
  const memFill = document.createElement("i");
  memBar.appendChild(memFill);
  const memText = document.createElement("div");
  memText.className = "muted tabular";
  memSec.sec.append(memBar, memText);
  root.appendChild(memSec.sec);

  // 3) CPU 每核热条
  const cpuSec = makeSection("CPU");
  const coreGrid = document.createElement("div");
  coreGrid.className = "core-grid";
  const cpuEmpty = document.createElement("div");
  cpuEmpty.className = "muted";
  cpuEmpty.textContent = "采样中…";
  cpuSec.sec.append(coreGrid, cpuEmpty);
  root.appendChild(cpuSec.sec);

  // 4) 作业 IO
  const ioSec = makeSection("作业 IO（MB/s）");
  const ioEmpty = document.createElement("div");
  ioEmpty.className = "muted";
  ioEmpty.textContent = "当前无活跃作业";
  const ioTable = document.createElement("table");
  ioTable.className = "compare-table";
  ioTable.innerHTML = "<thead><tr><th>作业</th><th>进程</th><th>读</th><th>写</th></tr></thead>";
  const ioTbody = document.createElement("tbody");
  ioTable.appendChild(ioTbody);
  ioTable.hidden = true;
  ioSec.sec.append(ioEmpty, ioTable);
  root.appendChild(ioSec.sec);

  // 5) 磁盘
  const diskSec = makeSection("磁盘");
  const diskTable = document.createElement("table");
  diskTable.className = "compare-table";
  const diskTbody = document.createElement("tbody");
  diskTable.appendChild(diskTbody);
  const diskDrives = document.createElement("div");
  diskDrives.className = "mon-drives";
  diskSec.sec.append(diskTable, diskDrives);
  root.appendChild(diskSec.sec);

  body.appendChild(root);

  return {
    root,
    gpuEmpty,
    gpuList,
    gpuCards: new Map(),      // index -> { el, name, stat, utilFill, memFill, detail }
    memBar,
    memFill,
    memText,
    cpuTitle: cpuSec.h4,
    coreGrid,
    cpuEmpty,
    coreCells: [],
    ioEmpty,
    ioTable,
    ioTbody,
    ioRows: new Map(),        // key -> { tr, tdName, tdPids, tdR, tdW }
    diskSec: diskSec.sec,
    diskTable,
    diskTbody,
    diskDomRows: new Map(),   // domainKey -> { tr, tdVal }
    diskDrives,
    diskDriveRows: new Map(), // drive -> div
  };
}

function setText(el, text) {
  if (el.textContent !== text) el.textContent = text;
}

function patchDrawer(r, d, gpu) {
  patchGpu(r, gpu);
  patchMemory(r, d);
  patchCpu(r, d);
  patchTasksIo(r, d);
  patchDisk(r, d);
}

// ---------------------------------------------------------------------------
// 1) GPU / 显存卡片（原地 patch）
// ---------------------------------------------------------------------------

function createGpuCard() {
  const el = document.createElement("div");
  el.className = "mon-gpu-card";
  el.style.marginBottom = "10px";

  const head = document.createElement("div");
  head.className = "row";
  head.style.justifyContent = "space-between";
  head.style.alignItems = "baseline";
  head.style.marginBottom = "6px";

  const name = document.createElement("strong");
  name.style.fontSize = "13px";
  const stat = document.createElement("span");
  stat.className = "muted tabular mono";
  stat.style.fontSize = "12px";
  head.append(name, stat);

  const utilBar = document.createElement("div");
  utilBar.className = "mem-bar";
  const utilFill = document.createElement("i");
  utilBar.appendChild(utilFill);

  const memBar = document.createElement("div");
  memBar.className = "mem-bar";
  const memFill = document.createElement("i");
  memBar.appendChild(memFill);

  const detail = document.createElement("div");
  detail.className = "muted tabular";
  detail.style.fontSize = "12px";

  el.append(head, utilBar, memBar, detail);
  return { el, name, stat, utilFill, memFill, detail };
}

function patchGpu(r, gpu) {
  const hasGpuDomain = space.hasDomain("gpu") || gpu != null;
  if (!hasGpuDomain) {
    r.gpuEmpty.hidden = false;
    setText(r.gpuEmpty, "采样中…");
    r.gpuList.hidden = true;
    return;
  }
  const gpus = (gpu && gpu.available && Array.isArray(gpu.gpus)) ? gpu.gpus : [];
  if (!gpus.length) {
    r.gpuEmpty.hidden = false;
    setText(r.gpuEmpty, "当前后端未探测到 GPU 指标（需检查 nvidia-smi/重启控制台）");
    r.gpuList.hidden = true;
    return;
  }

  r.gpuEmpty.hidden = true;
  r.gpuList.hidden = false;

  for (let i = 0; i < gpus.length; i++) {
    const g = gpus[i] || {};
    let card = r.gpuCards.get(i);
    if (!card) {
      card = createGpuCard();
      r.gpuCards.set(i, card);
      r.gpuList.appendChild(card.el);
    }
    const util = Number.isFinite(Number(g.util)) ? Math.max(0, Math.min(100, Math.round(Number(g.util)))) : 0;
    const memUsed = Number(g.mem_used) || 0;
    const memTotal = Number(g.mem_total) || 0;
    const memPct = memTotal > 0 ? Math.max(0, Math.min(100, Math.round((memUsed / memTotal) * 100))) : 0;
    const temp = g.temp != null && Number.isFinite(Number(g.temp)) ? `${Math.round(Number(g.temp))}°C` : "—";

    setText(card.name, g.name || `GPU ${i}`);
    setText(card.stat, `利用率 ${util}% · ${temp}`);

    const utilW = `${util}%`;
    if (card.utilFill.style.width !== utilW) card.utilFill.style.width = utilW;
    const utilBg = util >= 90 ? "#a87a38" : "#3878a4";
    if (card.utilFill.style.background !== utilBg) card.utilFill.style.background = utilBg;

    const memW = `${memPct}%`;
    if (card.memFill.style.width !== memW) card.memFill.style.width = memW;
    const memBg = memPct >= 90 ? "#b54c4c" : "#566ba8";
    if (card.memFill.style.background !== memBg) card.memFill.style.background = memBg;

    const usedGb = (memUsed / 1024).toFixed(1);
    const totalGb = (memTotal / 1024).toFixed(1);
    setText(card.detail, `显存 ${usedGb} / ${totalGb} GB（${memPct}%）`);
  }

  for (const [idx, card] of [...r.gpuCards]) {
    if (idx >= gpus.length) {
      card.el.remove();
      r.gpuCards.delete(idx);
    }
  }
}

// ---------------------------------------------------------------------------
// 2) 内存 / 3) CPU（克制语义色） / 4) 作业 IO / 5) 磁盘
// ---------------------------------------------------------------------------

function patchMemory(r, d) {
  if (!d || !d.memory) {
    r.memBar.hidden = true;
    setText(r.memText, "采样中…");
    return;
  }
  r.memBar.hidden = false;
  const pct = Math.max(0, Math.min(100, Math.round((Number(d.memory.percent) || 0) * 100)));
  const w = `${pct}%`;
  if (r.memFill.style.width !== w) r.memFill.style.width = w;
  setText(r.memText, `${fmtBytes(d.memory.used)} / ${fmtBytes(d.memory.total)}（${pct}%）`);
}

// 克制语义色阶：深灰蓝（空闲）→ 沉稳钢蓝（中负载）→ 克制琥珀（高载）→ 克制珊瑚红（满载）
function coreHeatColor(v) {
  const x = Math.max(0, Math.min(1, Number(v) || 0));
  if (x < 0.08) return "#1f2633";
  if (x < 0.30) return "#28445c";
  if (x < 0.60) return "#356f96";
  if (x < 0.85) return "#a87a38";
  return "#b54c4c";
}

function patchCpu(r, d) {
  const cpu = d && d.cpu;
  const perCore = cpu && Array.isArray(cpu.per_core) ? cpu.per_core : [];
  if (!perCore.length) {
    setText(r.cpuTitle, "CPU");
    r.coreGrid.hidden = true;
    r.cpuEmpty.hidden = false;
    return;
  }
  r.coreGrid.hidden = false;
  r.cpuEmpty.hidden = true;
  const totalText = cpu.total != null ? `${Math.round(cpu.total * 100)}%` : "采样中";
  setText(r.cpuTitle, `CPU（${cpu.cores} 逻辑核 · 总 ${totalText}）`);

  if (r.coreCells.length !== perCore.length) {
    r.coreGrid.innerHTML = "";
    r.coreCells = [];
    for (let i = 0; i < perCore.length; i++) {
      const cell = document.createElement("span");
      cell.className = "core-cell";
      r.coreGrid.appendChild(cell);
      r.coreCells.push(cell);
    }
  }
  for (let i = 0; i < perCore.length; i++) {
    const v = perCore[i];
    const cell = r.coreCells[i];
    const bg = coreHeatColor(v);
    if (cell.dataset.bg !== bg) {
      cell.dataset.bg = bg;
      cell.style.background = bg;
    }
    const tip = `核心 ${i}：${Math.round((Number(v) || 0) * 100)}%`;
    if (cell.title !== tip) cell.title = tip;
  }
}

function patchTasksIo(r, d) {
  const tasks = d && Array.isArray(d.tasks) ? d.tasks : [];
  if (!tasks.length) {
    r.ioEmpty.hidden = false;
    r.ioTable.hidden = true;
    for (const row of r.ioRows.values()) row.tr.remove();
    r.ioRows.clear();
    return;
  }
  r.ioEmpty.hidden = true;
  r.ioTable.hidden = false;

  const activeKeys = new Set();
  for (let i = 0; i < tasks.length; i++) {
    const t = tasks[i];
    let key = `${t.type || ""}:${t.name || ""}`;
    if (activeKeys.has(key)) key = `${key}:${i}`;
    activeKeys.add(key);
    let row = r.ioRows.get(key);
    if (!row) {
      const tr = document.createElement("tr");
      const tdName = document.createElement("td");
      const tdPids = document.createElement("td");
      const tdR = document.createElement("td");
      const tdW = document.createElement("td");
      tr.append(tdName, tdPids, tdR, tdW);
      row = { tr, tdName, tdPids, tdR, tdW };
      r.ioRows.set(key, row);
      r.ioTbody.appendChild(tr);
    }
    setText(row.tdName, t.name || "—");
    setText(row.tdPids, String(t.pids ?? "—"));
    setText(row.tdR, t.read_mb_s != null ? Number(t.read_mb_s).toFixed(1) : "—");
    setText(row.tdW, t.write_mb_s != null ? Number(t.write_mb_s).toFixed(1) : "—");
  }

  for (const [key, row] of [...r.ioRows]) {
    if (!activeKeys.has(key)) {
      row.tr.remove();
      r.ioRows.delete(key);
    }
  }
}

function patchDisk(r, d) {
  const disk = d && d.disk;
  if (!disk) {
    r.diskSec.hidden = true;
    return;
  }
  r.diskSec.hidden = false;

  const domains = disk.domains || {};
  let hasDom = false;
  for (const [key, label] of DOMAIN_LABELS) {
    const val = domains[key];
    let row = r.diskDomRows.get(key);
    if (val == null) {
      if (row) {
        row.tr.remove();
        r.diskDomRows.delete(key);
      }
      continue;
    }
    hasDom = true;
    if (!row) {
      const tr = document.createElement("tr");
      const tdLbl = document.createElement("td");
      tdLbl.textContent = label;
      const tdVal = document.createElement("td");
      tr.append(tdLbl, tdVal);
      row = { tr, tdVal };
      r.diskDomRows.set(key, row);
      r.diskTbody.appendChild(tr);
    }
    setText(row.tdVal, fmtBytes(val));
  }
  r.diskTable.hidden = !hasDom;

  const drives = Array.isArray(disk.drives) ? disk.drives : [];
  const activeDrives = new Set();
  for (const dr of drives) {
    const key = String(dr.drive || "");
    activeDrives.add(key);
    let el = r.diskDriveRows.get(key);
    if (!el) {
      el = document.createElement("div");
      el.className = "muted tabular";
      el.style.marginTop = "4px";
      r.diskDriveRows.set(key, el);
      r.diskDrives.appendChild(el);
    }
    setText(el, `${dr.drive} 可用 ${fmtBytes(dr.free)} / 共 ${fmtBytes(dr.total)}`);
  }
  for (const [key, el] of [...r.diskDriveRows]) {
    if (!activeDrives.has(key)) {
      el.remove();
      r.diskDriveRows.delete(key);
    }
  }
}
