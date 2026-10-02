// 数据卡：词表摘要 + 编码产物列表（含进行中进度）。
import { $, fmtBytes, fmtCount, timeAgo, fmtEta } from "./ui.js";

const DERIVED_TEXT = { running: "进行中", complete: "完整", partial: "部分", empty: "空" };

let opts = { onOpenDerived: () => {} };

export function initDataPanel(options) {
  opts = { ...opts, ...options };
}

export function renderDataPanel(derived, tokenizers) {
  renderKpi(derived, tokenizers);
  renderDerived(derived);
}

function renderKpi(derived, toks) {
  const el = $("tok-summary");
  el.innerHTML = "";
  const nTokens = (derived || []).reduce((s, d) => s + (Number(d.tokens) || 0), 0);
  const nDone = (derived || []).reduce((s, d) => s + (Number(d.count) || 0), 0);
  const nTotal = (derived || []).reduce((s, d) => s + (Number(d.total) || 0), 0);
  const kpi = document.createElement("div");
  kpi.className = "kpi-row";
  kpi.appendChild(buildKpi(fmtCount(nTokens), "token"));
  kpi.appendChild(buildKpi(nTotal ? `${nDone}/${nTotal}` : String(nDone), "分片"));
  const t0 = toks && toks.length ? toks[0] : null;
  kpi.appendChild(buildKpi(t0 && t0.vocab_size
    ? `${Math.round(t0.vocab_size / 1024)}k` : "—", "词表"));
  el.appendChild(kpi);
  if (t0) {
    const line = document.createElement("div");
    line.className = "tok-line";
    line.textContent = `${t0.name} · vocab ${t0.vocab_size} · ${t0.n_merges} merges`;
    el.appendChild(line);
  }
}

function buildKpi(num, label) {
  const box = document.createElement("div");
  box.className = "kpi";
  const n = document.createElement("span");
  n.className = "kpi-num";
  n.textContent = num;
  const l = document.createElement("span");
  l.className = "kpi-label";
  l.textContent = label;
  box.append(n, l);
  return box;
}

function renderDerived(ds) {
  const el = $("derived-list");
  el.innerHTML = "";
  if (!ds || !ds.length) {
    el.innerHTML = '<div class="empty-hint">（暂无编码产物）</div>';
    return;
  }
  for (const d of ds) {
    el.appendChild(buildDerivedRow(d));
  }
}

function buildDerivedRow(d) {
  const row = document.createElement("div");
  row.className = "row-item";

  const badge = document.createElement("span");
  badge.className = `badge ${d.status}`;
  badge.textContent = DERIVED_TEXT[d.status] || d.status;

  const wrap = document.createElement("span");
  wrap.className = "grow";
  const b = document.createElement("b");
  b.textContent = d.name;
  const sub = document.createElement("div");
  sub.className = "sub";
  const parts = [];
  parts.push(d.total ? `${d.count}/${d.total} 分片` : `${d.count} 分片`);
  parts.push(`${fmtCount(d.tokens)} token`, fmtBytes(d.bytes), timeAgo(d.mtime));
  sub.textContent = parts.join(" · ");
  wrap.append(b, sub);

  if (d.status === "running" && d.total) {
    const bar = document.createElement("div");
    bar.className = "row-progress";
    const i = document.createElement("i");
    i.style.width = `${Math.round((d.count / d.total) * 100)}%`;
    bar.appendChild(i);
    wrap.appendChild(bar);
    const eta = fmtEta(d.eta_seconds);
    if (eta) {
      const e = document.createElement("div");
      e.className = "sub";
      e.textContent = eta;
      wrap.appendChild(e);
    }
  }

  const btn = document.createElement("button");
  btn.className = "btn small";
  btn.textContent = "详情";
  btn.onclick = () => opts.onOpenDerived(d.name);
  row.append(wrap, badge, btn);
  return row;
}
