// 数据准备视图 + 词表视图：资产卡片（数据集 / 编码产物 / 词表）与操作。
import { postJSON } from "./api.js";
import { $, fmtBytes, fmtCount, timeAgo, fmtEta, toast } from "./ui.js";

const DERIVED_TEXT = { running: "进行中", complete: "完整", partial: "部分",
                       ready: "就绪", empty: "空" };

let opts = { onOpenDerived: () => {}, onOpenSource: () => {}, onOpenTokenizer: () => {} };

export function initDataPanel(options) {
  opts = { ...opts, ...options };
}

// ---------------------------------------------------------------------------
// 数据准备视图
// ---------------------------------------------------------------------------

export function renderDataView(derived, sources) {
  renderSources(sources || []);
  renderDerived(derived || []);
}

function renderSources(sources) {
  const box = $("sources-cards");
  box.innerHTML = "";
  if (!sources.length) {
    const hint = document.createElement("div");
    hint.className = "asset-card";
    hint.innerHTML = '<div class="ac-meta">（暂无登记的数据集——点下方「登记新数据」）</div>';
    box.appendChild(hint);
    return;
  }
  for (const s of sources) {
    const card = document.createElement("div");
    card.className = "asset-card";

    const name = document.createElement("div");
    name.className = "ac-name";
    const b = document.createElement("b");
    b.textContent = s.name;
    name.appendChild(b);
    if (s.exists === false) {
      const badge = document.createElement("span");
      badge.className = "badge";
      badge.style.color = "var(--red)";
      badge.textContent = "路径不存在";
      name.appendChild(badge);
    }

    const meta = document.createElement("div");
    meta.className = "ac-meta";
    meta.textContent = s.exists === false
      ? s.path
      : `${s.n_files} 个文件 · ${fmtBytes(s.total_bytes)}\n${s.path}`;
    meta.style.whiteSpace = "pre-line";

    const acts = document.createElement("div");
    acts.className = "ac-acts";
    const detail = document.createElement("button");
    detail.className = "btn small";
    detail.textContent = "详情";
    detail.onclick = () => opts.onOpenSource(s.name);
    acts.appendChild(detail);

    card.append(name, meta, acts);
    box.appendChild(card);
  }
}

function renderDerived(ds) {
  const box = $("derived-cards");
  box.innerHTML = "";
  if (!ds.length) {
    const hint = document.createElement("div");
    hint.className = "asset-card";
    hint.innerHTML = '<div class="ac-meta">（暂无编码产物——点下方「开始编码」）</div>';
    box.appendChild(hint);
    return;
  }
  for (const d of ds) {
    box.appendChild(buildDerivedCard(d));
  }
}

function buildDerivedCard(d) {
  const card = document.createElement("div");
  card.className = "asset-card";

  const name = document.createElement("div");
  name.className = "ac-name";
  const b = document.createElement("b");
  b.textContent = d.name;
  const badge = document.createElement("span");
  badge.className = `badge ${d.status}`;
  badge.textContent = DERIVED_TEXT[d.status] || d.status;
  name.append(b, badge);

  const meta = document.createElement("div");
  meta.className = "ac-meta";
  const parts = [d.total ? `${d.count}/${d.total} 分片` : `${d.count} 分片`,
                 `${fmtCount(d.tokens)} token`, fmtBytes(d.bytes), timeAgo(d.mtime)];
  meta.textContent = parts.join(" · ");

  const acts = document.createElement("div");
  acts.className = "ac-acts";
  const verify = document.createElement("button");
  verify.className = "btn small";
  verify.textContent = "校验";
  verify.onclick = () => verifyDerived(d.name, verify);
  const detail = document.createElement("button");
  detail.className = "btn small";
  detail.textContent = "详情";
  detail.onclick = () => opts.onOpenDerived(d.name);
  acts.append(verify, detail);

  card.append(name, meta);
  if (d.status === "running" && d.total) {
    const bar = document.createElement("div");
    bar.className = "row-progress";
    const i = document.createElement("i");
    i.style.width = `${Math.round((d.count / d.total) * 100)}%`;
    bar.appendChild(i);
    card.appendChild(bar);
    const eta = fmtEta(d.eta_seconds);
    if (eta) {
      const e = document.createElement("div");
      e.className = "ac-meta";
      e.textContent = eta;
      card.appendChild(e);
    }
  }
  card.appendChild(acts);
  return card;
}

async function verifyDerived(name, btn) {
  btn.disabled = true;
  const old = btn.textContent;
  btn.textContent = "校验中…";
  try {
    const res = await postJSON(`/api/derived/${encodeURIComponent(name)}/verify`);
    const issues = (res.issues || []).length;
    const head = `${res.ok_files}/${res.files} 分片可读 · ${fmtCount(res.tokens)} token`;
    toast(issues ? `${head}；问题 ${issues} 项（见详情）` : `${head} · 完整`);
  } catch (e) {
    toast(`校验失败：${e.message}`, "error");
  } finally {
    btn.disabled = false;
    btn.textContent = old;
  }
}

// ---------------------------------------------------------------------------
// 词表视图
// ---------------------------------------------------------------------------

export function renderVocabView(tokenizers) {
  const box = $("vocab-cards");
  if (!box) return;
  box.innerHTML = "";
  const toks = tokenizers || [];
  if (!toks.length) {
    const hint = document.createElement("div");
    hint.className = "asset-card";
    hint.innerHTML = '<div class="ac-meta">（暂无词表——点下方「训练新词表」）</div>';
    box.appendChild(hint);
    return;
  }
  toks.forEach((t, i) => {
    const card = document.createElement("div");
    card.className = "asset-card";

    const name = document.createElement("div");
    name.className = "ac-name";
    const b = document.createElement("b");
    b.textContent = t.name;
    name.appendChild(b);
    if (i === 0) {
      const badge = document.createElement("span");
      badge.className = "badge g";
      badge.textContent = "最新";
      name.appendChild(badge);
    }

    const meta = document.createElement("div");
    meta.className = "ac-meta";
    const parts = [];
    if (t.vocab_size) parts.push(`${(t.vocab_size / 10000).toFixed(2)} 万词`);
    if (t.n_merges) parts.push(`${t.n_merges} merges`);
    if (t.bytes) parts.push(fmtBytes(t.bytes));
    if (t.fingerprint) parts.push(t.fingerprint);
    if (t.mtime) parts.push(timeAgo(t.mtime));
    meta.textContent = parts.join(" · ");

    const acts = document.createElement("div");
    acts.className = "ac-acts";
    const detail = document.createElement("button");
    detail.className = "btn small";
    detail.textContent = "详情";
    detail.onclick = () => opts.onOpenTokenizer(t.name);
    acts.appendChild(detail);

    card.append(name, meta, acts);
    box.appendChild(card);
  });
}
