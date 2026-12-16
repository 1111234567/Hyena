// 对比视图：多 run 叠加曲线（支持按步数 / 按进度 % 对齐）+ 指标表 + 配置差异。
import { getJSON } from "./api.js";
import { $, fmtCount, fmtDur, toast } from "./ui.js";
import { LineChart } from "./chart.js";

const COLORS = ["#4cc2ff", "#3ddc97", "#ffb454", "#c792ea", "#ff6e8a",
                "#7dd3fc", "#a3e635", "#f472b6"];
const METRIC_TITLE = { loss: "训练 loss", bpb: "验证 bpb" };

const fmtMetricY = (v, isHover) => {
  if (!Number.isFinite(v)) return "—";
  if (Math.abs(v) >= 1000) return isHover ? v.toFixed(2) : v.toFixed(0);
  return isHover ? v.toFixed(4) : v.toFixed(3);
};

const chart = new LineChart($("compare-chart"), {
  nonNegative: true,
  clipOutliers: true,
  smoothAlpha: 0.9,
  formatY: fmtMetricY,
});

const state = { metric: "loss", xMode: "step", data: null, names: [] };

let opts = { onClose: () => {}, onOpen: null };
let compareReqId = 0;

export function initCompareView(options) {
  opts = { ...opts, ...options };

  const metricTabs = $("compare-metric");
  if (metricTabs) {
    metricTabs.addEventListener("click", (e) => {
      const btn = e.target.closest("button[data-metric]");
      if (!btn) return;
      state.metric = btn.dataset.metric;
      for (const b of metricTabs.querySelectorAll("button")) {
        b.classList.toggle("active", b === btn);
      }
      renderChart();
    });
  }

  const xaxisTabs = $("compare-xaxis");
  if (xaxisTabs) {
    const active = xaxisTabs.querySelector("button.active[data-xmode]");
    if (active) state.xMode = active.dataset.xmode || "step";
    xaxisTabs.addEventListener("click", (e) => {
      const btn = e.target.closest("button[data-xmode]");
      if (!btn) return;
      state.xMode = btn.dataset.xmode || "step";
      for (const b of xaxisTabs.querySelectorAll("button")) {
        b.classList.toggle("active", b === btn);
      }
      renderChart();
    });
  }

  const backBtn = $("compare-back");
  if (backBtn) {
    backBtn.addEventListener("click", () => {
      if (location.hash && location.hash !== "#/train" && location.hash !== "#/") {
        location.hash = "#/train";
      } else {
        opts.onClose();
      }
    });
  }

  const tableBox = $("compare-table");
  if (tableBox) {
    tableBox.addEventListener("click", (e) => {
      const link = e.target.closest("[data-open-run]");
      if (!link) return;
      e.preventDefault();
      const name = link.dataset.openRun;
      if (!name) return;
      if (typeof opts.onOpen === "function") opts.onOpen(name);
      else location.hash = `#/run/${encodeURIComponent(name)}`;
    });
  }

  window.addEventListener("resize", () => {
    if (state.data) chart.render();
  });
}

export async function openCompare(names) {
  const req = ++compareReqId;
  const list = Array.isArray(names) ? names.filter(Boolean) : [];
  state.names = list;
  state.data = null;

  const titleEl = $("compare-title");
  if (titleEl) titleEl.textContent = `对比 · ${list.join(" / ")}`;

  const chartTitle = $("compare-chart-title");
  if (chartTitle) {
    chartTitle.textContent = `${METRIC_TITLE[state.metric] || state.metric}（正在加载…）`;
  }

  // 立即清空旧画布与旧表，显示加载态，彻底消除残留误导
  chart.setOptions({ emptyText: "正在加载对比曲线…" });
  chart.setSeries([]);
  chart.render();

  const tableBox = $("compare-table");
  const diffBox = $("compare-diff");
  const loadingHtml = '<div class="empty-hint">正在加载对比数据（包含大训练时可能需要数秒）…</div>';
  if (tableBox) tableBox.innerHTML = loadingHtml;
  if (diffBox) diffBox.innerHTML = loadingHtml;

  let data;
  try {
    const q = list.map(encodeURIComponent).join(",");
    data = await getJSON(`/api/compare?runs=${q}`);
  } catch (e) {
    if (req !== compareReqId) return;
    const errHtml = `<div class="empty-hint">加载失败：${esc(e.message)}</div>`;
    if (tableBox) tableBox.innerHTML = errHtml;
    if (diffBox) diffBox.innerHTML = errHtml;
    chart.setOptions({ emptyText: "加载失败" });
    chart.setSeries([]);
    chart.render();
    toast(`加载对比数据失败：${e.message}`, "error");
    return;
  }

  if (req !== compareReqId) return;
  state.data = data;
  chart.setOptions({ emptyText: "暂无数据" });
  renderChart();
  renderTable();
  renderDiff();
}

function renderChart() {
  if (!state.data) return;
  const xPct = state.xMode === "pct";
  const baseTitle = METRIC_TITLE[state.metric] || state.metric;
  const chartTitle = $("compare-chart-title");
  if (chartTitle) {
    chartTitle.textContent = `${baseTitle}${xPct ? "（按训练进度 %）" : "（按步数）"}`;
  }

  // 每条 run 的总步数上限（用于按进度 % 时对齐 loss 与 bpb 的横轴刻度）
  const maxStepByRun = new Map();
  const runs = state.data.runs || [];
  for (let i = 0; i < runs.length; i++) {
    const r = runs[i];
    const st = r && r.summary ? r.summary.steps : null;
    if (typeof st === "number" && Number.isFinite(st) && st > 0) {
      maxStepByRun.set(r.name, st);
    }
  }

  const rawSeries = (state.data.series && state.data.series[state.metric]) || [];
  const series = [];
  for (let i = 0; i < rawSeries.length; i++) {
    const s = rawSeries[i];
    const srcPts = s.points || [];
    const pts = new Array(srcPts.length);
    for (let j = 0; j < srcPts.length; j++) {
      const pair = srcPts[j];
      pts[j] = { x: pair[0], y: pair[1] };
    }
    series.push({
      name: s.name,
      color: COLORS[i % COLORS.length],
      maxX: maxStepByRun.get(s.name) || 0,
      points: pts,
    });
  }

  const smooth = state.metric === "loss" ? 0.9 : 0;
  chart.setOptions({
    xPctMode: xPct,
    smoothAlpha: smooth,
    clipOutliers: true,
    nonNegative: true,
    formatY: fmtMetricY,
  });
  chart.setSeries(series);
  chart.render();
}

function renderTable() {
  const box = $("compare-table");
  if (!box || !state.data) return;
  const runs = state.data.runs || [];
  if (!runs.length) {
    box.innerHTML = '<div class="empty-hint">暂无可对比的训练记录</div>';
    return;
  }
  const cols = ["run", "终值 bpb", "终值 loss", "步数", "时长", "平均吞吐",
                "参数量", "数据源", "词表"];
  const wrap = !box.classList.contains("table-wrap");
  let html = (wrap ? '<div class="table-wrap">' : "") + '<table class="compare-table"><thead><tr>';
  for (const c of cols) html += `<th>${esc(c)}</th>`;
  html += "</tr></thead><tbody>";
  for (let i = 0; i < runs.length; i++) {
    const r = runs[i];
    const s = r.summary || {};
    const color = COLORS[i % COLORS.length];
    const stepsStr = s.steps != null && Number.isFinite(Number(s.steps))
      ? Number(s.steps).toLocaleString("en-US") : "—";
    const tpsStr = s.avg_tok_per_sec != null && Number.isFinite(Number(s.avg_tok_per_sec))
      ? `${fmtCount(Math.round(s.avg_tok_per_sec))} tok/s` : "—";
    const corpusFull = s.corpus || "";
    const tokFull = s.tokenizer || "";
    const corpusShort = shortAssetName(corpusFull);
    const tokShort = shortAssetName(tokFull);
    html += "<tr>";
    html += `<td><a href="#/run/${encodeURIComponent(r.name)}" data-open-run="${esc(r.name)}" `
      + `class="compare-run-link" style="color:inherit;text-decoration:none">`
      + `<span class="compare-swatch" style="display:inline-block;width:8px;height:8px;border-radius:50%;margin-right:6px;vertical-align:middle;background:${color}"></span>`
      + `${esc(r.name)}</a></td>`;
    html += `<td class="tabular">${fix(s.final_bpb, 4)}</td>`;
    html += `<td class="tabular">${fix(s.final_loss, 4)}</td>`;
    html += `<td class="tabular">${stepsStr}</td>`;
    html += `<td class="tabular">${s.train_time_s != null ? esc(fmtDur(s.train_time_s)) : "—"}</td>`;
    html += `<td class="tabular">${esc(tpsStr)}</td>`;
    html += `<td class="tabular">${s.params != null ? esc(fmtCount(s.params)) : "—"}</td>`;
    html += `<td${corpusFull && corpusShort !== corpusFull ? ` title="${esc(corpusFull)}"` : ""}>${esc(corpusShort)}</td>`;
    html += `<td${tokFull && tokShort !== tokFull ? ` title="${esc(tokFull)}"` : ""}>${esc(tokShort)}</td>`;
    html += "</tr>";
  }
  html += "</tbody></table>" + (wrap ? "</div>" : "");
  box.innerHTML = html;
}

function renderDiff() {
  const box = $("compare-diff");
  if (!box || !state.data) return;
  const diff = state.data.diff || [];
  if (!diff.length) {
    box.innerHTML = '<div class="empty-hint">无差异字段（配置完全一致）</div>';
    return;
  }
  const runs = state.data.runs || [];
  const wrap = !box.classList.contains("table-wrap");
  let html = (wrap ? '<div class="table-wrap">' : "") + '<table class="compare-table diff"><thead><tr><th>字段</th>';
  for (let i = 0; i < runs.length; i++) {
    const color = COLORS[i % COLORS.length];
    html += `<th><span class="compare-swatch" style="display:inline-block;width:8px;height:8px;border-radius:50%;margin-right:6px;vertical-align:middle;background:${color}"></span>${esc(runs[i].name)}</th>`;
  }
  html += "</tr></thead><tbody>";
  for (const d of diff) {
    html += `<tr><td>${esc(d.key)}</td>`;
    for (const v of d.values) html += `<td class="tabular">${esc(formatValue(v))}</td>`;
    html += "</tr>";
  }
  html += "</tbody></table>" + (wrap ? "</div>" : "");
  box.innerHTML = html;
}

function shortAssetName(raw) {
  if (!raw) return "—";
  const cleaned = String(raw).trim().replace(/[\\/]+$/, "");
  if (!cleaned) return "—";
  const parts = cleaned.split(/[\\/]/).filter(Boolean);
  return parts.length ? parts[parts.length - 1] : cleaned;
}

function fix(v, digits) {
  return v == null || !Number.isFinite(Number(v)) ? "—" : Number(v).toFixed(digits);
}

function formatValue(v) {
  if (v == null) return "—";
  if (typeof v === "object") return JSON.stringify(v);
  return String(v);
}

function esc(s) {
  return String(s).replace(/[&<>"]/g,
    (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[c]));
}
