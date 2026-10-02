// 数据卡：词表摘要 + 编码产物列表（含进行中进度）。
import { $, fmtBytes, fmtCount, timeAgo, fmtEta } from "./ui.js";

const DERIVED_TEXT = { running: "进行中", complete: "完整", partial: "部分", empty: "空" };

let opts = { onOpenDerived: () => {} };

export function initDataPanel(options) {
  opts = { ...opts, ...options };
}

export function renderDataPanel(derived, tokenizers) {
  renderTokenizers(tokenizers);
  renderDerived(derived);
}

function renderTokenizers(toks) {
  const el = $("tok-summary");
  el.innerHTML = "";
  if (!toks || !toks.length) {
    el.innerHTML = '<span class="sub">（暂无词表）</span>';
    return;
  }
  const t = toks[0];
  const b = document.createElement("b");
  b.textContent = `词表 ${t.name}`;
  const sub = document.createElement("div");
  sub.className = "sub";
  sub.textContent = t.error
    ? t.error
    : `vocab ${t.vocab_size} · ${t.n_merges} merges · ${t.fingerprint || ""}`;
  el.append(b, sub);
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
