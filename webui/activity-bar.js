// 活跃条：正在运行的作业（训练 / 编码 / 词表）+ 空闲摘要。
import { postJSON } from "./api.js";
import { $, fmtCount, fmtEta, fmtRateHour, toast } from "./ui.js";
import { markStopped } from "./notify.js";

const TYPE_TEXT = { train: "训练", encode: "编码", tok_train: "词表" };

let opts = { onOpenRun: () => {}, onOpenDerived: () => {}, onChanged: () => {} };

export function initActivityBar(options) {
  opts = { ...opts, ...options };
}

export function renderActivity(activity, runs, monitor) {
  const box = $("activity-jobs");
  const idle = $("activity-idle");
  const jobs = (activity && activity.jobs) || [];
  const monitorTasks = (monitor && monitor.tasks) || [];
  box.innerHTML = "";
  if (!jobs.length) {
    idle.hidden = false;
    idle.textContent = "当前空闲" + recentText(runs);
    renderSummary(jobs, monitorTasks);
    return;
  }
  idle.hidden = true;
  for (const j of jobs) {
    box.appendChild(buildRow(j, monitorTasks));
  }
  renderSummary(jobs, monitorTasks);
}

function recentText(runs) {
  if (!runs || !runs.length) return "";
  const last = runs.find((r) => r.status !== "running");
  return last ? ` · 最近完成：${last.name}` : "";
}

function fmt3(v) {
  return Number(v).toFixed(3);
}

function buildRow(j, monitorTasks) {
  const row = document.createElement("div");
  row.className = "activity-row";

  const type = document.createElement("span");
  type.className = "a-type";
  type.textContent = TYPE_TEXT[j.type] || j.type;
  row.appendChild(type);

  const live = document.createElement("span");
  live.className = "a-live";
  row.appendChild(live);

  const name = document.createElement("span");
  name.className = "a-name";
  name.textContent = j.name || "（未命名）";
  row.appendChild(name);

  const p = j.progress;
  if (p && p.fraction != null) {
    const bar = document.createElement("span");
    bar.className = "a-bar";
    const i = document.createElement("i");
    i.style.width = `${Math.round(p.fraction * 100)}%`;
    if (p.fraction >= 1) i.className = "done";
    bar.appendChild(i);
    row.appendChild(bar);
    const num = document.createElement("span");
    num.className = "a-num";
    num.textContent = `${p.done}/${p.total}`;
    row.appendChild(num);
  } else if (p && p.done != null) {
    const num = document.createElement("span");
    num.className = "a-meta";
    num.textContent = `${p.done} 步`;
    row.appendChild(num);
  }

  const meta = document.createElement("span");
  meta.className = "a-meta";
  const parts = [];
  if (p && p.fraction != null) parts.push(`${Math.round(p.fraction * 100)}%`);
  if (j.type === "train" && j.metrics) {
    if (j.metrics.loss != null) parts.push(`loss ${fmt3(j.metrics.loss)}`);
    if (j.metrics.bpb != null) parts.push(`bpb ${fmt3(j.metrics.bpb)}`);
    if (j.metrics.tok_per_sec != null) parts.push(`${fmtCount(Math.round(j.metrics.tok_per_sec))} tok/s`);
  }
  if (j.type === "encode" && j.rate != null) {
    const r = fmtRateHour(j.rate);
    if (r) parts.push(`${r} 片/时`);
  }
  if (j.type === "encode" && monitorTasks.length) {
    const io = monitorTasks.find((t) => t.type === "encode" && t.name === j.name);
    if (io && (io.read_mb_s != null || io.write_mb_s != null)) {
      const mb = (io.read_mb_s || 0) + (io.write_mb_s || 0);
      parts.push(`${mb.toFixed(1)} MB/s`);
    }
  }
  if (j.workers) parts.push(`${j.workers} 并行`);
  const eta = fmtEta(j.eta_seconds);
  if (eta) parts.push(eta);
  if (j.external) parts.push("外部启动");
  meta.textContent = parts.join(" · ");
  row.appendChild(meta);

  const grow = document.createElement("span");
  grow.className = "a-grow";
  row.appendChild(grow);

  if (j.type === "train") {
    const btn = document.createElement("button");
    btn.className = "btn small";
    btn.textContent = "曲线";
    btn.onclick = () => opts.onOpenRun(j.name);
    row.appendChild(btn);
  } else if (j.type === "encode") {
    const btn = document.createElement("button");
    btn.className = "btn small";
    btn.textContent = "详情";
    btn.onclick = () => opts.onOpenDerived(j.name);
    row.appendChild(btn);
  }

  const stop = document.createElement("button");
  stop.className = "btn small danger";
  stop.textContent = "停止";
  stop.onclick = () => stopJob(j);
  row.appendChild(stop);

  return row;
}

async function stopJob(j) {
  const kind = TYPE_TEXT[j.type] || j.type;
  if (j.type === "train") {
    if (!confirm(`停止${kind}「${j.name}」？\n\n训练将在步边界优雅停止并写入终态。`)) return;
  } else if (!confirm(`停止${kind}作业「${j.name}」？\n\n将终止进程（编码产物可续算）。`)) return;
  try {
    if (j.type === "train") {
      await postJSON(`/api/run/${encodeURIComponent(j.name)}/stop`);
    } else {
      await postJSON("/api/activity/stop", { type: j.type, name: j.name });
      markStopped(j.type, j.name);
    }
    toast(`已发送停止请求：${j.name}`);
    opts.onChanged();
  } catch (e) {
    toast(`停止失败：${e.message}`, "error");
  }
}

function renderSummary(jobs, monitorTasks) {
  const el = $("activity-summary");
  if (!el) return;
  const parts = [];
  const enc = jobs.filter((j) => j.type === "encode");
  if (enc.length) {
    let sum = 0;
    let has = false;
    for (const j of enc) {
      const io = monitorTasks.find((t) => t.type === "encode" && t.name === j.name);
      if (io && io.read_mb_s != null) {
        sum += io.read_mb_s + (io.write_mb_s || 0);
        has = true;
      }
    }
    if (has) parts.push(`编码合计 ${sum.toFixed(1)} MB/s`);
  }
  const trains = jobs.filter((j) => j.type === "train");
  if (trains.length) {
    let sum = 0;
    let has = false;
    for (const j of trains) {
      if (j.metrics && j.metrics.tok_per_sec != null) {
        sum += j.metrics.tok_per_sec;
        has = true;
      }
    }
    if (has) parts.push(`训练合计 ${fmtCount(Math.round(sum))} tok/s`);
  }
  if (parts.length) {
    el.hidden = false;
    el.textContent = parts.join(" · ");
  } else {
    el.hidden = true;
  }
}
