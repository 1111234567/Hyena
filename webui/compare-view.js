// 对比视图：多 run 叠加曲线 + 指标表 + 配置差异。
import { getJSON } from "./api.js";
import { $, fmtCount, fmtDur, toast } from "./ui.js";
import { LineChart } from "./chart.js";

const COLORS = ["#4cc2ff", "#3ddc97", "#ffb454", "#c792ea", "#ff6e8a",
                "#7dd3fc", "#a3e635", "#f472b6"];
const METRIC_TITLE = { loss: "训练 loss", bpb: "验证 bpb" };

const chart = new LineChart($("compare-chart"));
const state = { metric: "loss", data: null };

let opts = { onClose: () => {} };

export function initCompareView(options) {
  opts = { ...opts, ...options };
  $("compare-metric").addEventListener("click", (e) => {
    const btn = e.target.closest("button[data-metric]");
    if (!btn) return;
    state.metric = btn.dataset.metric;
    for (const b of $("compare-metric").querySelectorAll("button")) {
      b.classList.toggle("active", b === btn);
    }
    renderChart();
  });
  $("compare-back").addEventListener("click", () => {
    if (location.hash && location.hash !== "#/") location.hash = "#/";
    else opts.onClose();
  });
  window.addEventListener("resize", () => { if (state.data) chart.render(); });
}

export async function openCompare(names) {
  try {
    const q = names.map(encodeURIComponent).join(",");
    state.data = await getJSON(`/api/compare?runs=${q}`);
  } catch (e) {
    toast(`加载对比数据失败：${e.message}`, "error");
    return;
  }
  $("compare-title").textContent = `对比 · ${names.join(" / ")}`;
  renderChart();
  renderTable();
  renderDiff();
}

function renderChart() {
  if (!state.data) return;
  $("compare-chart-title").textContent = METRIC_TITLE[state.metric] || state.metric;
  const series = (state.data.series[state.metric] || []).map((s, i) => ({
    name: s.name,
    color: COLORS[i % COLORS.length],
    points: (s.points || []).map(([x, y]) => ({ x, y })),
  }));
  chart.setSeries(series);
  chart.render();
}

function renderTable() {
  const runs = state.data.runs || [];
  const cols = ["run", "终值 bpb", "终值 loss", "步数", "时长", "平均吞吐",
                "参数量", "数据源", "词表"];
  let html = '<table class="compare-table"><thead><tr>';
  for (const c of cols) html += `<th>${esc(c)}</th>`;
  html += "</tr></thead><tbody>";
  for (const r of runs) {
    const s = r.summary || {};
    html += "<tr>";
    html += `<td>${esc(r.name)}</td>`;
    html += `<td>${fix(s.final_bpb, 4)}</td>`;
    html += `<td>${fix(s.final_loss, 4)}</td>`;
    html += `<td>${s.steps != null ? s.steps : "—"}</td>`;
    html += `<td>${s.train_time_s != null ? fmtDur(s.train_time_s) : "—"}</td>`;
    html += `<td>${s.avg_tok_per_sec != null
      ? fmtCount(Math.round(s.avg_tok_per_sec)) + " tok/s" : "—"}</td>`;
    html += `<td>${s.params != null ? fmtCount(s.params) : "—"}</td>`;
    html += `<td>${esc(s.corpus || "—")}</td>`;
    html += `<td>${esc(s.tokenizer || "—")}</td>`;
    html += "</tr>";
  }
  html += "</tbody></table>";
  $("compare-table").innerHTML = html;
}

function renderDiff() {
  const box = $("compare-diff");
  const diff = state.data.diff || [];
  if (!diff.length) {
    box.innerHTML = '<div class="muted">无差异字段（配置完全一致）</div>';
    return;
  }
  const names = state.data.runs.map((r) => r.name);
  let html = '<table class="compare-table diff"><thead><tr><th>字段</th>';
  for (const n of names) html += `<th>${esc(n)}</th>`;
  html += "</tr></thead><tbody>";
  for (const d of diff) {
    html += `<tr><td>${esc(d.key)}</td>`;
    for (const v of d.values) html += `<td>${esc(formatValue(v))}</td>`;
    html += "</tr>";
  }
  html += "</tbody></table>";
  box.innerHTML = html;
}

function fix(v, digits) {
  return v == null ? "—" : Number(v).toFixed(digits);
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
