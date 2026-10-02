// 总览视图：流水线状态条 + 活跃作业 + 数据资产 + 磁盘 + 最近实验。
import { getJSON } from "./api.js";
import { $, timeAgo, fmtBytes, fmtCount } from "./ui.js";

const STAGE_TEXT = { ready: "就绪", running: "进行中", started: "已启动",
                     empty: "未开始", planned: "规划中" };
const STAGE_GLYPH = { ready: "✓", running: "●", started: "●", empty: "○", planned: "○" };
const JOB_TEXT = { train: "训练", encode: "编码", tok_train: "词表训练" };
const RUN_STATUS_TEXT = { running: "运行中", done: "已完成", stopped: "已停止",
                          error: "出错", interrupted: "中断", empty: "空" };

export async function refreshOverview() {
  let data;
  try {
    data = await getJSON("/api/overview");
  } catch {
    return;      // 瞬时错误：保留上屏内容
  }
  renderStages(data.stages || []);
  renderJobs(data);
  renderAssets(data);
  renderDisk(data.disk || []);
  renderRuns(data.runs || [], data.n_runs || 0);
}

function renderStages(stages) {
  const el = $("stage-strip");
  el.innerHTML = "";
  stages.forEach((s, i) => {
    if (i > 0) {
      const arrow = document.createElement("span");
      arrow.className = "stage-arrow";
      arrow.textContent = "→";
      el.appendChild(arrow);
    }
    const chip = document.createElement("div");
    chip.className = "stage-chip";
    const name = document.createElement("span");
    name.textContent = s.label;
    const st = document.createElement("span");
    st.className = `st ${s.status}`;
    st.textContent = `${STAGE_GLYPH[s.status] || ""} ${STAGE_TEXT[s.status] || s.status}`;
    const sum = document.createElement("span");
    sum.className = "muted";
    sum.textContent = s.summary || "";
    chip.append(name, st, sum);
    el.appendChild(chip);
  });
}

function renderJobs(data) {
  const el = $("ov-jobs");
  el.innerHTML = "";
  const jobs = data.jobs || [];
  if (!jobs.length) {
    el.innerHTML = '<div class="empty-hint">当前空闲</div>';
    return;
  }
  for (const j of jobs) {
    const row = document.createElement("div");
    row.className = "row-item";
    const tag = document.createElement("span");
    tag.className = "badge running";
    tag.textContent = JOB_TEXT[j.type] || j.type;
    const nm = document.createElement("span");
    nm.className = "grow mono";
    nm.textContent = j.name;
    const prog = document.createElement("span");
    prog.className = "sub";
    prog.textContent = jobProgress(j, data);
    const ago = document.createElement("span");
    ago.className = "sub";
    ago.textContent = j.started_at ? timeAgo(j.started_at) : "";
    row.append(tag, nm, prog, ago);
    el.appendChild(row);
  }
}

function jobProgress(j, data) {
  if (j.type === "encode") {
    const d = (data.derived || []).find((x) => x.name === j.name);
    const total = (j.params && j.params.total) || (d && d.total);
    const done = d ? d.count : 0;
    return total ? `${done}/${total} 分片` : `${done} 分片`;
  }
  if (j.type === "train") {
    const r = (data.runs || []).find((x) => x.name === j.name);
    if (r && r.steps != null) return `step ${r.steps}`;
  }
  return "";
}

function renderAssets(data) {
  const el = $("ov-assets");
  el.innerHTML = "";
  const sources = data.sources || [];
  const derived = data.derived || [];
  const toks = data.tokenizers || [];
  const nFiles = sources.reduce((a, s) => a + (s.n_files || 0), 0);
  const srcBytes = sources.reduce((a, s) => a + (s.total_bytes || 0), 0);
  const derBytes = derived.reduce((a, d) => a + (d.bytes || 0), 0);
  const tokens = derived.reduce((a, d) => a + (d.tokens || 0), 0);
  addRow(el, "原始数据", `${sources.length} 个源 · ${fmtCount(nFiles)} 分片 · ${fmtBytes(srcBytes)}`);
  addRow(el, "编码产物", `${derived.length} 个 · ${fmtCount(tokens)} token · ${fmtBytes(derBytes)}`);
  addRow(el, "词表", `${toks.length} 个`);
}

function addRow(el, k, v) {
  const row = document.createElement("div");
  row.className = "row-item";
  const a = document.createElement("span");
  a.className = "sub";
  a.textContent = k;
  const b = document.createElement("span");
  b.className = "grow";
  b.textContent = v;
  row.append(a, b);
  el.appendChild(row);
}

function renderDisk(disks) {
  const el = $("ov-disk");
  el.innerHTML = "";
  if (!disks.length) {
    el.innerHTML = '<div class="empty-hint">—</div>';
    return;
  }
  for (const d of disks) {
    const row = document.createElement("div");
    row.className = "row-item";
    const name = document.createElement("span");
    name.className = "mono";
    name.textContent = d.drive;
    const bar = document.createElement("div");
    bar.className = "disk-bar";
    const fill = document.createElement("i");
    const ratio = d.total ? (d.used / d.total) : 0;
    fill.style.width = `${Math.round(ratio * 100)}%`;
    if (d.free < 50 * 1024 ** 3) fill.classList.add("low");
    bar.appendChild(fill);
    const txt = document.createElement("span");
    txt.className = "sub";
    txt.textContent = `可用 ${fmtBytes(d.free)} / ${fmtBytes(d.total)}`;
    row.append(name, bar, txt);
    el.appendChild(row);
  }
}

function renderRuns(runs, nRuns) {
  const el = $("ov-runs");
  el.innerHTML = "";
  if (!runs.length) {
    el.innerHTML = '<div class="empty-hint">（尚无实验）</div>';
    return;
  }
  for (const r of runs) {
    const row = document.createElement("div");
    row.className = "row-item";
    const dot = document.createElement("span");
    dot.className = `dot ${r.status}`;
    const nm = document.createElement("a");
    nm.className = "grow mono";
    nm.textContent = r.name;
    nm.href = `#/run/${encodeURIComponent(r.name)}`;
    nm.style.color = "var(--accent)";
    const parts = [];
    if (r.steps != null) parts.push(`step ${r.steps}`);
    if (r.loss != null) parts.push(`loss ${Number(r.loss).toFixed(3)}`);
    if (r.bpb != null) parts.push(`bpb ${Number(r.bpb).toFixed(3)}`);
    parts.push(RUN_STATUS_TEXT[r.status] || r.status);
    parts.push(timeAgo(r.mtime));
    const meta = document.createElement("span");
    meta.className = "sub";
    meta.textContent = parts.join(" · ");
    row.append(dot, nm, meta);
    el.appendChild(row);
  }
  if (nRuns > runs.length) {
    const more = document.createElement("div");
    more.className = "empty-hint";
    more.textContent = `共 ${nRuns} 个实验（显示最近 ${runs.length} 个）`;
    el.appendChild(more);
  }
}
