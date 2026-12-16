// 活跃条：正在运行的作业（训练 / 编码 / 词表）+ 空闲摘要（keyed 原位更新，杜绝吞点击）。
import { postJSON } from "./api.js";
import { $, fmtCount, fmtEta, fmtRateHour, toast, confirmDialog } from "./ui.js";
import { markStopped } from "./notify.js";

const TYPE_TEXT = { train: "训练", encode: "编码", tok_train: "词表" };

let opts = { onOpenRun: () => {}, onOpenDerived: () => {}, onOpenVocab: () => {} };
const jobRows = new Map(); // `${type}:${name}` -> RowHandle

export function initActivityBar(options) {
  opts = { ...opts, ...options };
}

export function renderActivity(activity, runs, monitor) {
  const box = $("activity-jobs");
  const idle = $("activity-idle");
  if (!box || !idle) return;

  const jobs = (activity && activity.jobs) || [];
  const monitorTasks = (monitor && monitor.tasks) || [];

  if (!jobs.length) {
    for (const [, h] of jobRows) h.row.remove();
    jobRows.clear();
    idle.hidden = false;
    const idleText = "当前空闲" + recentText(runs);
    if (idle.textContent !== idleText) idle.textContent = idleText;
    renderSummary(jobs, monitorTasks);
    return;
  }

  idle.hidden = true;
  const alive = new Set();
  for (let i = 0; i < jobs.length; i++) {
    const j = jobs[i];
    const key = jobKey(j);
    alive.add(key);
    let h = jobRows.get(key);
    if (!h) {
      h = createJobRow(j);
      jobRows.set(key, h);
    }
    patchJobRow(h, j, monitorTasks);
    const expected = box.children[i];
    if (expected !== h.row) {
      box.insertBefore(h.row, expected || null);
    }
  }

  for (const [key, h] of jobRows) {
    if (!alive.has(key)) {
      h.row.remove();
      jobRows.delete(key);
    }
  }

  renderSummary(jobs, monitorTasks);
}

function jobKey(j) {
  return `${j.type || "job"}:${j.name || ""}`;
}

function recentText(runs) {
  if (!runs || !runs.length) return "";
  const last = runs.find((r) => r.status !== "running");
  return last ? ` · 最近完成：${last.name}` : "";
}

function fmt4(v) {
  return Number(v).toFixed(4);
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

function createJobRow(j) {
  const row = document.createElement("div");
  row.className = "activity-row";
  row.dataset.key = jobKey(j);

  const typeEl = document.createElement("span");
  const liveEl = document.createElement("span");
  liveEl.className = "a-live";

  const nameEl = document.createElement("span");
  nameEl.className = "a-name";

  const stageEl = document.createElement("span");
  stageEl.hidden = true;

  const barEl = document.createElement("span");
  barEl.className = "a-bar";
  barEl.hidden = true;
  const barFillEl = document.createElement("i");
  barEl.appendChild(barFillEl);

  const numEl = document.createElement("span");
  numEl.className = "a-num tabular";
  numEl.hidden = true;

  const metaEl = document.createElement("span");
  metaEl.className = "a-meta tabular";

  const growEl = document.createElement("span");
  growEl.className = "a-grow";

  const actionBtn = document.createElement("button");
  actionBtn.type = "button";
  actionBtn.className = "btn small";
  actionBtn.hidden = true;

  const stopBtn = document.createElement("button");
  stopBtn.type = "button";
  stopBtn.className = "btn small danger";
  stopBtn.textContent = "停止";

  row.append(typeEl, liveEl, nameEl, stageEl, barEl, numEl, metaEl, growEl, actionBtn, stopBtn);

  const h = {
    row, typeEl, liveEl, nameEl, stageEl, barEl, barFillEl,
    numEl, metaEl, actionBtn, stopBtn, job: j,
  };

  actionBtn.addEventListener("click", () => {
    const cur = h.job;
    if (cur.type === "train") opts.onOpenRun(cur.name);
    else if (cur.type === "encode") opts.onOpenDerived(cur.name);
    else if (cur.type === "tok_train") opts.onOpenVocab(cur.name);
  });
  stopBtn.addEventListener("click", () => { void stopJob(h.job); });

  return h;
}

function patchJobRow(h, j, monitorTasks) {
  h.job = j;
  const isTok = j.type === "tok_train";
  const p = j.progress;
  const tone = isTok ? stageTone(p) : "";

  const typeCls = `a-type${isTok ? " a-type-tok" : ""}`;
  if (h.typeEl.className !== typeCls) h.typeEl.className = typeCls;
  const typeTxt = TYPE_TEXT[j.type] || j.type;
  if (h.typeEl.textContent !== typeTxt) h.typeEl.textContent = typeTxt;

  const nm = j.name || "（未命名）";
  if (h.nameEl.textContent !== nm) h.nameEl.textContent = nm;

  if (isTok && p && p.stage_label) {
    const stCls = `a-stage${tone ? ` ${tone}` : ""}`;
    if (h.stageEl.className !== stCls) h.stageEl.className = stCls;
    if (h.stageEl.textContent !== p.stage_label) h.stageEl.textContent = p.stage_label;
    if (h.stageEl.hidden) h.stageEl.hidden = false;
  } else if (!h.stageEl.hidden) {
    h.stageEl.hidden = true;
  }

  let shownReadingBar = false;
  if (isTok && tone === "reading" && (!p || !p.done) && j.metrics
      && j.metrics.chars_read != null && j.metrics.target_chars > 0) {
    const frac = Math.min(1, Math.max(0, j.metrics.chars_read / j.metrics.target_chars));
    const width = `${(frac * 100).toFixed(1)}%`;
    if (h.barEl.hidden) h.barEl.hidden = false;
    if (h.barFillEl.style.width !== width) h.barFillEl.style.width = width;
    if (h.barFillEl.className !== "") h.barFillEl.className = "";
    const numTxt = `${fmtCount(j.metrics.chars_read)}/${fmtCount(j.metrics.target_chars)}`;
    if (h.numEl.hidden) h.numEl.hidden = false;
    if (h.numEl.className !== "a-num tabular") h.numEl.className = "a-num tabular";
    if (h.numEl.textContent !== numTxt) h.numEl.textContent = numTxt;
    shownReadingBar = true;
  } else if (p && p.fraction != null) {
    const width = `${Math.max(0, Math.min(100, p.fraction * 100)).toFixed(1)}%`;
    const fillCls = p.fraction >= 1 ? "done" : (tone === "stage2" ? "stage2" : "");
    if (h.barEl.hidden) h.barEl.hidden = false;
    if (h.barFillEl.style.width !== width) h.barFillEl.style.width = width;
    if (h.barFillEl.className !== fillCls) h.barFillEl.className = fillCls;
    const numTxt = isTok
      ? `${Number(p.done).toLocaleString("en-US")}/${Number(p.total).toLocaleString("en-US")}`
      : `${Number(p.done).toLocaleString("en-US")}/${Number(p.total).toLocaleString("en-US")}`;
    if (h.numEl.hidden) h.numEl.hidden = false;
    if (h.numEl.className !== "a-num tabular") h.numEl.className = "a-num tabular";
    if (h.numEl.textContent !== numTxt) h.numEl.textContent = numTxt;
  } else if (isTok && j.metrics && j.metrics.chars_read != null && j.metrics.target_chars > 0) {
    const frac = Math.min(1, Math.max(0, j.metrics.chars_read / j.metrics.target_chars));
    const width = `${(frac * 100).toFixed(1)}%`;
    if (h.barEl.hidden) h.barEl.hidden = false;
    if (h.barFillEl.style.width !== width) h.barFillEl.style.width = width;
    if (h.barFillEl.className !== "") h.barFillEl.className = "";
    const numTxt = `${fmtCount(j.metrics.chars_read)}/${fmtCount(j.metrics.target_chars)}`;
    if (h.numEl.hidden) h.numEl.hidden = false;
    if (h.numEl.className !== "a-num tabular") h.numEl.className = "a-num tabular";
    if (h.numEl.textContent !== numTxt) h.numEl.textContent = numTxt;
    shownReadingBar = true;
  } else if (p && p.done != null) {
    if (!h.barEl.hidden) h.barEl.hidden = true;
    const numTxt = isTok
      ? `${Number(p.done).toLocaleString("en-US")} merges`
      : `${Number(p.done).toLocaleString("en-US")} 步`;
    if (h.numEl.hidden) h.numEl.hidden = false;
    if (h.numEl.className !== "a-meta tabular") h.numEl.className = "a-meta tabular";
    if (h.numEl.textContent !== numTxt) h.numEl.textContent = numTxt;
  } else {
    if (!h.barEl.hidden) h.barEl.hidden = true;
    if (!h.numEl.hidden) h.numEl.hidden = true;
  }

  const parts = [];
  if (shownReadingBar && j.metrics && j.metrics.target_chars > 0) {
    parts.push(`${Math.min(100, Math.round((j.metrics.chars_read / j.metrics.target_chars) * 100))}%`);
  } else if (p && p.fraction != null) {
    parts.push(isTok ? `${(p.fraction * 100).toFixed(1)}%` : `${Math.round(p.fraction * 100)}%`);
  }
  if (j.type === "train" && j.metrics) {
    if (j.metrics.loss != null && Number.isFinite(Number(j.metrics.loss))) {
      parts.push(`loss ${fmt4(j.metrics.loss)}`);
    }
    if (j.metrics.bpb != null && Number.isFinite(Number(j.metrics.bpb))) {
      parts.push(`bpb ${fmt4(j.metrics.bpb)}`);
    }
    if (j.metrics.tok_per_sec != null && Number.isFinite(Number(j.metrics.tok_per_sec))) {
      parts.push(`${fmtCount(Math.round(j.metrics.tok_per_sec))} tok/s`);
    }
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

  const metaText = parts.join(" · ");
  if (h.metaEl.textContent !== metaText) h.metaEl.textContent = metaText;

  let actionLabel = "";
  if (j.type === "train") actionLabel = "曲线";
  else if (j.type === "encode") actionLabel = "详情";
  else if (isTok) actionLabel = "查看词表";

  if (actionLabel) {
    if (h.actionBtn.hidden) h.actionBtn.hidden = false;
    if (h.actionBtn.textContent !== actionLabel) h.actionBtn.textContent = actionLabel;
  } else if (!h.actionBtn.hidden) {
    h.actionBtn.hidden = true;
  }
}

async function stopJob(j) {
  const kind = TYPE_TEXT[j.type] || j.type;
  let dialogOpts;
  if (j.type === "train") {
    dialogOpts = {
      title: "停止训练",
      message: `停止${kind}「${j.name}」？`,
      detail: "训练将在步边界优雅停止并写入终态。",
      confirmText: "停止训练",
      danger: true,
    };
  } else if (j.type === "tok_train") {
    dialogOpts = {
      title: "停止词表训练",
      message: `停止词表训练「${j.name}」？`,
      detail: "将终止训练进程（词表训练不支持续算）。",
      confirmText: "终止进程",
      danger: true,
    };
  } else {
    dialogOpts = {
      title: `停止${kind}作业`,
      message: `停止${kind}作业「${j.name}」？`,
      detail: "将终止编码进程（已编码分片保留，后续可续算）。",
      confirmText: "停止作业",
      danger: true,
    };
  }

  const confirmed = await confirmDialog(dialogOpts);
  if (!confirmed) return;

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

  // 仅有 1 个作业（如单训练）时隐藏冗余汇总行；多任务或混跑时再展示合计
  if (!jobs || jobs.length <= 1) {
    el.hidden = true;
    return;
  }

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
    const text = parts.join(" · ");
    if (el.textContent !== text) el.textContent = text;
  } else {
    el.hidden = true;
  }
}
