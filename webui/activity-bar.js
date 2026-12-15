// 活跃条：正在运行的作业（训练 / 编码 / 词表）+ 空闲摘要。
import { postJSON } from "./api.js";
import { $, fmtCount, fmtEta, fmtRateHour, toast } from "./ui.js";
import { markStopped } from "./notify.js";

const TYPE_TEXT = { train: "训练", encode: "编码", tok_train: "词表" };

let opts = { onOpenRun: () => {}, onOpenDerived: () => {}, onOpenVocab: () => {} };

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

function fmtMergesRate(r) {
  if (r == null || !Number.isFinite(r) || r <= 0) return null;
  if (r >= 100) return `${Math.round(r)} merges/s`;
  if (r >= 10) return `${r.toFixed(1)} merges/s`;
  return `${r.toFixed(2)} merges/s`;
}

function stageTone(p) {
  const s = String((p && (p.stage || p.status)) || "").toLowerCase();
  if (s === "stage2" || s === "2") return "stage2";
  if (s === "stage1" || s === "1") return "stage1";
  if (s === "reading") return "reading";
  if (s === "saving" || s === "done") return "saving";
  return "";
}

function buildRow(j, monitorTasks) {
  const row = document.createElement("div");
  row.className = "activity-row";

  const type = document.createElement("span");
  type.className = `a-type${j.type === "tok_train" ? " a-type-tok" : ""}`;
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
  const isTok = j.type === "tok_train";
  const tone = isTok ? stageTone(p) : "";

  if (isTok && p && p.stage_label) {
    const st = document.createElement("span");
    st.className = `a-stage${tone ? ` ${tone}` : ""}`;
    st.textContent = p.stage_label;
    row.appendChild(st);
  }

  let shownReadingBar = false;
  if (isTok && tone === "reading" && (!p || !p.done) && j.metrics
      && j.metrics.chars_read != null && j.metrics.target_chars > 0) {
    const frac = Math.min(1, Math.max(0, j.metrics.chars_read / j.metrics.target_chars));
    const bar = document.createElement("span");
    bar.className = "a-bar";
    const i = document.createElement("i");
    i.style.width = `${(frac * 100).toFixed(1)}%`;
    bar.appendChild(i);
    row.appendChild(bar);
    const num = document.createElement("span");
    num.className = "a-num";
    num.textContent = `${fmtCount(j.metrics.chars_read)}/${fmtCount(j.metrics.target_chars)}`;
    row.appendChild(num);
    shownReadingBar = true;
  } else if (p && p.fraction != null) {
    const bar = document.createElement("span");
    bar.className = "a-bar";
    const i = document.createElement("i");
    i.style.width = `${Math.max(0, Math.min(100, p.fraction * 100)).toFixed(1)}%`;
    if (p.fraction >= 1) i.className = "done";
    else if (tone === "stage2") i.className = "stage2";
    bar.appendChild(i);
    row.appendChild(bar);
    const num = document.createElement("span");
    num.className = "a-num";
    num.textContent = isTok
      ? `${Number(p.done).toLocaleString()}/${Number(p.total).toLocaleString()}`
      : `${p.done}/${p.total}`;
    row.appendChild(num);
  } else if (isTok && j.metrics && j.metrics.chars_read != null && j.metrics.target_chars > 0) {
    const frac = Math.min(1, Math.max(0, j.metrics.chars_read / j.metrics.target_chars));
    const bar = document.createElement("span");
    bar.className = "a-bar";
    const i = document.createElement("i");
    i.style.width = `${(frac * 100).toFixed(1)}%`;
    bar.appendChild(i);
    row.appendChild(bar);
    const num = document.createElement("span");
    num.className = "a-num";
    num.textContent = `${fmtCount(j.metrics.chars_read)}/${fmtCount(j.metrics.target_chars)}`;
    row.appendChild(num);
    shownReadingBar = true;
  } else if (p && p.done != null) {
    const num = document.createElement("span");
    num.className = "a-meta";
    num.textContent = isTok ? `${Number(p.done).toLocaleString()} merges` : `${p.done} 步`;
    row.appendChild(num);
  }

  const meta = document.createElement("span");
  meta.className = "a-meta";
  const parts = [];
  if (shownReadingBar && j.metrics && j.metrics.target_chars > 0) {
    parts.push(`${Math.min(100, Math.round((j.metrics.chars_read / j.metrics.target_chars) * 100))}%`);
  } else if (p && p.fraction != null) {
    parts.push(isTok ? `${(p.fraction * 100).toFixed(1)}%` : `${Math.round(p.fraction * 100)}%`);
  }
  if (j.type === "train" && j.metrics) {
    if (j.metrics.loss != null) parts.push(`loss ${fmt3(j.metrics.loss)}`);
    if (j.metrics.bpb != null) parts.push(`bpb ${fmt3(j.metrics.bpb)}`);
    if (j.metrics.tok_per_sec != null) parts.push(`${fmtCount(Math.round(j.metrics.tok_per_sec))} tok/s`);
  }
  if (isTok) {
    const mr = fmtMergesRate(j.rate);
    if (mr) parts.push(mr);
    if (j.metrics && j.metrics.chars_read != null && !shownReadingBar) {
      const target = j.metrics.target_chars ? `/${fmtCount(j.metrics.target_chars)}` : "";
      parts.push(`已读 ${fmtCount(j.metrics.chars_read)}${target} 字`);
    }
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
  } else if (isTok) {
    const btn = document.createElement("button");
    btn.className = "btn small";
    btn.textContent = "查看词表";
    btn.onclick = () => opts.onOpenVocab(j.name);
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
  } else if (j.type === "tok_train") {
    if (!confirm(`停止词表训练「${j.name}」？\n\n将终止进程（词表训练不支持续算）。`)) return;
  } else if (!confirm(`停止${kind}作业「${j.name}」？\n\n将终止进程（编码产物可续算）。`)) return;
  try {
    if (j.type === "train") {
      await postJSON(`/api/run/${encodeURIComponent(j.name)}/stop`);
    } else {
      await postJSON("/api/activity/stop", { type: j.type, name: j.name });
      markStopped(j.type, j.name);
    }
    toast(`已发送停止请求：${j.name}`);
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
