// 数据准备视图 + 词表视图（资产卡片按 key 原地更新 / 分词实验室实时试切）。
import { getJSON, postJSON } from "./api.js";
import { $, fmtBytes, fmtCount, timeAgo, fmtEta, toast, confirmDialog } from "./ui.js";
import { markStopped } from "./notify.js";

const DERIVED_TEXT = {
  running: "进行中", complete: "完整", partial: "部分",
  ready: "就绪", empty: "空",
};

const FORMAT_ORDER = ["parquet", "jsonl.gz", "jsonl", "txt"];

const LAB_PRESETS = {
  zh: "黄昏时分，山谷里的风渐渐凉了下来。远处的松林在夕阳余晖中泛起一层淡淡的金边，溪水绕过青石发出清脆的声响。老工匠收拾好案头的刨花和刻刀，仔细检查刚拼好的榫卯结构，确认严丝合缝后，才点起屋檐下的灯笼，准备趁着夜色整理明天要用的图纸。",
  code: "In modern language models, SuperBPE merges frequent multi-word phrases across whitespace:\n\ndef scaled_dot_product(q, k, v):\n    scores = (q @ k.transpose(-2, -1)) / (q.size(-1) ** 0.5)\n    return scores.softmax(dim=-1) @ v\n",
  math: "算术与单数字隔离检验： 12345 + 67890 = 80235；2026 * 3.1415926 / 1024 = 6.2156603",
  mix: "Loop-Omni-∞ 采用 64k SuperBPE 词表（transition=57344, 256 控制槽），在保持单数字隔离与 100% 无损 UTF-8 往返的同时，显著提升中文长文、英文与 Transformer 代码的字节压缩率。",
};

const KIND_META = {
  byte: { label: "原始字节", short: "Byte" },
  stage1: { label: "Stage1 词内合并", short: "Stage1" },
  stage2: { label: "Stage2 跨词 SuperBPE", short: "Stage2 跨词" },
  special: { label: "Special 控制词槽", short: "控制槽" },
};

let opts = { onOpenDerived: () => {}, onOpenSource: () => {}, onOpenTokenizer: () => {} };

// 校验中的编码产物名集合（跨 SSE 重渲持久化，防按钮禁用态被冲刷或重复提交）
const verifyingSet = new Set();
// 停止中的词表训练名集合
const stoppingTokSet = new Set();

const lab = {
  inited: false,
  readyTokenizers: [],
  tokSig: null,
  dropout: 0,
  reqId: 0,
  timer: null,
  hasRun: false,
  userTouched: false,
  pinnedDetail: { a: "", b: "" },
};

export function initDataPanel(options) {
  opts = { ...opts, ...options };
  initVocabLab();
}

export function onVocabViewShown() {
  if (!lab.inited || lab.hasRun || lab.userTouched) return;
  if (!lab.readyTokenizers.length) return;
  const input = $("lab-input");
  if (input && !input.value.trim()) {
    input.value = LAB_PRESETS.mix;
    markPresetBtn("mix");
  }
  void runLabInspect();
}

// ---------------------------------------------------------------------------
// 通用 DOM 按 key 原地协调工具（消除 SSE 秒级 innerHTML = "" 暴力销毁）
// ---------------------------------------------------------------------------

function reconcileCards(box, items, getKey, patchItem, emptyText) {
  if (!items.length) {
    const first = box.firstElementChild;
    if (box.children.length === 1 && first && first.dataset.empty === "1") {
      const m = first.querySelector(".ac-meta");
      if (m && m.textContent !== emptyText) m.textContent = emptyText;
      return;
    }
    box.innerHTML = "";
    const hint = document.createElement("div");
    hint.className = "asset-card";
    hint.dataset.empty = "1";
    const meta = document.createElement("div");
    meta.className = "ac-meta";
    meta.textContent = emptyText;
    hint.appendChild(meta);
    box.appendChild(hint);
    return;
  }

  for (const child of [...box.children]) {
    if (child.dataset.empty === "1") child.remove();
  }

  const existing = new Map();
  for (const child of box.children) {
    if (child.dataset.key) existing.set(child.dataset.key, child);
  }

  const keepKeys = new Set();
  for (let i = 0; i < items.length; i++) {
    const item = items[i];
    const key = getKey(item);
    keepKeys.add(key);
    const prev = existing.get(key) || null;
    const node = patchItem(item, prev, i);
    node.dataset.key = key;
    if (prev && prev !== node) {
      box.replaceChild(node, prev);
      existing.set(key, node);
    }
    const atPos = box.children[i];
    if (atPos !== node) {
      box.insertBefore(node, atPos || null);
    }
  }

  for (const [key, el] of existing) {
    if (!keepKeys.has(key)) el.remove();
  }
}

/** 将多个短度量段渲染为不可内部折断的片段（防止 74d 前 / 1548.1 MB 被劈断）。 */
function patchMetaSegments(el, parts) {
  const sig = parts.join("\0");
  if (el.dataset.sig === sig) return;
  el.dataset.sig = sig;
  el.textContent = "";
  parts.forEach((p, idx) => {
    if (idx > 0) el.appendChild(document.createTextNode(" · "));
    const seg = document.createElement("span");
    seg.className = "tabular";
    seg.style.whiteSpace = "nowrap";
    seg.textContent = p;
    el.appendChild(seg);
  });
}

function setTextIfChanged(el, text) {
  if (el && el.textContent !== text) el.textContent = text;
}

function setClassIfChanged(el, cls) {
  if (el && el.className !== cls) el.className = cls;
}

// ---------------------------------------------------------------------------
// 数据准备视图
// ---------------------------------------------------------------------------

export function renderDataView(derived, sources) {
  renderSources(sources || []);
  renderDerived(derived || []);
}

function sourceSig(s) {
  const fmts = s.formats && typeof s.formats === "object"
    ? Object.entries(s.formats).filter(([, c]) => Number(c) > 0).sort().map(([k, v]) => `${k}:${v}`).join(",")
    : "";
  const bLen = Array.isArray(s.buckets) ? s.buckets.length : 0;
  return `${s.name}|${s.path}|${s.exists !== false ? 1 : 0}|${s.n_files ?? ""}|${s.total_bytes ?? ""}|${fmts}|${bLen}`;
}

function renderSources(sources) {
  const box = $("sources-cards");
  if (!box) return;
  reconcileCards(
    box,
    sources,
    (s) => s.name,
    (s, prev) => {
      const sig = sourceSig(s);
      if (prev && prev.dataset.sig === sig) return prev;
      const card = prev || createSourceCard();
      patchSourceCard(card, s, sig);
      return card;
    },
    "（暂无登记的数据集——点下方「登记新数据」）",
  );
}

function createSourceCard() {
  const card = document.createElement("div");
  card.className = "asset-card source-card";

  const name = document.createElement("div");
  name.className = "ac-name";
  name.style.flexWrap = "nowrap";
  name.style.alignItems = "flex-start";
  const b = document.createElement("b");
  b.style.flex = "1";
  b.style.minWidth = "0";
  b.style.overflowWrap = "anywhere";
  const errBadge = document.createElement("span");
  errBadge.className = "badge error";
  errBadge.textContent = "路径不存在";
  errBadge.style.flex = "none";
  errBadge.hidden = true;
  name.append(b, errBadge);

  const tags = document.createElement("div");
  tags.className = "chip-row";
  tags.hidden = true;

  const stats = document.createElement("div");
  stats.className = "ac-meta";

  const pathEl = document.createElement("div");
  pathEl.className = "ac-meta mono";

  const acts = document.createElement("div");
  acts.className = "ac-acts";
  const detail = document.createElement("button");
  detail.type = "button";
  detail.className = "btn small";
  detail.textContent = "详情";
  detail.onclick = () => opts.onOpenSource(card.dataset.key);
  acts.appendChild(detail);

  card.append(name, tags, stats, pathEl, acts);
  card._refs = { b, errBadge, tags, stats, pathEl, detail };
  return card;
}

function patchSourceCard(card, s, sig) {
  card.dataset.sig = sig;
  const { b, errBadge, tags, stats, pathEl } = card._refs;
  setTextIfChanged(b, s.name);
  const missing = s.exists === false;
  errBadge.hidden = !missing;

  const chipItems = buildSourceChipData(s);
  if (chipItems.length) {
    tags.hidden = false;
    tags.textContent = "";
    for (const item of chipItems) {
      tags.appendChild(makeChip(item.text, item.cls));
    }
  } else {
    tags.hidden = true;
    tags.textContent = "";
  }

  if (missing) {
    stats.hidden = true;
    stats.textContent = "";
    setTextIfChanged(pathEl, s.path || "");
  } else {
    stats.hidden = false;
    patchMetaSegments(stats, [`${fmtCount(s.n_files)} 个文件`, fmtBytes(s.total_bytes)]);
    setTextIfChanged(pathEl, s.path || "");
  }
}

function buildSourceChipData(s) {
  if (s.exists === false) return [];
  const fmts = s.formats && typeof s.formats === "object" ? s.formats : {};
  const buckets = Array.isArray(s.buckets) ? s.buckets : [];
  const entries = Object.entries(fmts)
    .filter(([, cnt]) => Number(cnt) > 0)
    .sort((a, b) => {
      const ia = FORMAT_ORDER.indexOf(a[0]);
      const ib = FORMAT_ORDER.indexOf(b[0]);
      return (ia < 0 ? 99 : ia) - (ib < 0 ? 99 : ib);
    });
  const out = [];
  for (const [ext, cnt] of entries) {
    const cls = ext === "parquet" ? "chip-cyan"
      : ext === "jsonl.gz" ? "chip-purple"
      : ext === "jsonl" ? "chip-ok" : "";
    out.push({ text: `.${ext} ${Number(cnt).toLocaleString()}`, cls });
  }
  if (buckets.length) {
    out.push({ text: `${buckets.length} 个子桶`, cls: "chip-bucket" });
  }
  return out;
}

function renderDerived(ds) {
  const box = $("derived-cards");
  if (!box) return;
  reconcileCards(
    box,
    ds,
    (d) => d.name,
    (d, prev) => {
      const card = prev || createDerivedCard();
      patchDerivedCard(card, d);
      return card;
    },
    "（暂无编码产物——点下方「开始编码」）",
  );
}

function createDerivedCard() {
  const card = document.createElement("div");
  card.className = "asset-card";

  const name = document.createElement("div");
  name.className = "ac-name";
  name.style.flexWrap = "nowrap";
  name.style.alignItems = "flex-start";
  const b = document.createElement("b");
  b.style.flex = "1";
  b.style.minWidth = "0";
  b.style.overflowWrap = "anywhere";
  const badge = document.createElement("span");
  badge.className = "badge";
  badge.style.flex = "none";
  name.append(b, badge);

  const meta = document.createElement("div");
  meta.className = "ac-meta";

  const bar = document.createElement("div");
  bar.className = "row-progress";
  bar.hidden = true;
  const fill = document.createElement("i");
  bar.appendChild(fill);

  const etaEl = document.createElement("div");
  etaEl.className = "ac-meta tabular";
  etaEl.hidden = true;

  const acts = document.createElement("div");
  acts.className = "ac-acts";
  const verify = document.createElement("button");
  verify.type = "button";
  verify.className = "btn small";
  verify.textContent = "校验";
  verify.onclick = () => verifyDerived(card.dataset.key);
  const detail = document.createElement("button");
  detail.type = "button";
  detail.className = "btn small";
  detail.textContent = "详情";
  detail.onclick = () => opts.onOpenDerived(card.dataset.key);
  acts.append(verify, detail);

  card.append(name, meta, bar, etaEl, acts);
  card._refs = { b, badge, meta, bar, fill, etaEl, verify, detail };
  return card;
}

function patchDerivedCard(card, d) {
  const { b, badge, meta, bar, fill, etaEl, verify } = card._refs;
  setTextIfChanged(b, d.name);
  setClassIfChanged(badge, `badge ${d.status || ""}`.trim());
  setTextIfChanged(badge, DERIVED_TEXT[d.status] || d.status || "");

  const parts = [
    d.total ? `${d.count}/${d.total} 分片` : `${d.count ?? 0} 分片`,
    `${fmtCount(d.tokens)} token`,
    fmtBytes(d.bytes),
  ];
  const ago = d.mtime != null ? timeAgo(d.mtime) : "—";
  if (ago && ago !== "—") parts.push(ago);
  patchMetaSegments(meta, parts);

  const showProg = d.status === "running" && d.total > 0;
  bar.hidden = !showProg;
  if (showProg) {
    const pct = `${Math.max(0, Math.min(100, Math.round((d.count / d.total) * 100)))}%`;
    if (fill.style.width !== pct) fill.style.width = pct;
    const eta = fmtEta(d.eta_seconds);
    etaEl.hidden = !eta;
    if (eta) setTextIfChanged(etaEl, eta);
  } else {
    etaEl.hidden = true;
  }

  const busy = verifyingSet.has(d.name);
  verify.disabled = busy;
  setTextIfChanged(verify, busy ? "校验中…" : "校验");
}

function syncDerivedVerifyBtn(name) {
  const box = $("derived-cards");
  if (!box) return;
  for (const card of box.children) {
    if (card.dataset.key === name && card._refs && card._refs.verify) {
      const busy = verifyingSet.has(name);
      card._refs.verify.disabled = busy;
      setTextIfChanged(card._refs.verify, busy ? "校验中…" : "校验");
      break;
    }
  }
}

async function verifyDerived(name) {
  if (!name || verifyingSet.has(name)) return;
  verifyingSet.add(name);
  syncDerivedVerifyBtn(name);
  try {
    const res = await postJSON(`/api/derived/${encodeURIComponent(name)}/verify`);
    const issues = (res.issues || []).length;
    const head = `${res.ok_files}/${res.files} 分片可读 · ${fmtCount(res.tokens)} token`;
    toast(issues ? `${head}；问题 ${issues} 项（见详情）` : `${head} · 完整`);
  } catch (e) {
    toast(`校验失败：${e.message}`, "error");
  } finally {
    verifyingSet.delete(name);
    syncDerivedVerifyBtn(name);
  }
}

// ---------------------------------------------------------------------------
// 词表视图
// ---------------------------------------------------------------------------

function fmtVocabK(v) {
  if (!v) return "";
  if (v % 1024 === 0 && v >= 1024) return `${v / 1024}k`;
  if (v >= 1000) return `${(v / 1000).toFixed(1)}k`;
  return String(v);
}

function fmtRate(r) {
  if (r == null || !Number.isFinite(r) || r <= 0) return null;
  if (r >= 100) return `${Math.round(r)} merges/s`;
  if (r >= 10) return `${r.toFixed(1)} merges/s`;
  return `${r.toFixed(2)} merges/s`;
}

function stageTone(prog) {
  const s = String((prog && (prog.stage || prog.status)) || "").toLowerCase();
  if (s === "stage2" || s === "2") return "stage2";
  if (s === "stage1" || s === "1") return "stage1";
  if (s === "reading") return "reading";
  if (s === "saving" || s === "done") return "saving";
  return "";
}

export function renderVocabView(tokenizers, activityJobs = []) {
  const box = $("vocab-cards");
  if (!box) return;

  const activeMap = new Map();
  for (const j of activityJobs || []) {
    if (j && j.type === "tok_train" && j.name) activeMap.set(j.name, j);
  }

  const merged = [];
  const seen = new Set();
  for (const t of tokenizers || []) {
    seen.add(t.name);
    const act = activeMap.get(t.name) || null;
    const isRunning = t.status === "running" || act !== null;
    merged.push({ tok: t, act, isRunning });
  }
  for (const [name, act] of activeMap) {
    if (!seen.has(name)) {
      merged.push({ tok: { name, status: "running" }, act, isRunning: true });
    }
  }
  merged.sort((a, b) => {
    if (a.isRunning !== b.isRunning) return Number(b.isRunning) - Number(a.isRunning);
    return (Number(b.tok.mtime) || 0) - (Number(a.tok.mtime) || 0);
  });

  let firstReadyName = null;
  for (const item of merged) {
    if (!item.isRunning && !item.tok.error) {
      firstReadyName = item.tok.name;
      break;
    }
  }

  reconcileCards(
    box,
    merged,
    (item) => item.tok.name,
    (item, prev) => {
      const mode = item.isRunning ? "running" : "ready";
      if (item.isRunning) {
        const card = (prev && prev.dataset.mode === mode) ? prev : createRunningVocabCard();
        card.dataset.mode = mode;
        patchRunningVocabCard(card, item.tok, item.act);
        return card;
      }
      const card = (prev && prev.dataset.mode === mode) ? prev : createReadyVocabCard();
      card.dataset.mode = mode;
      patchReadyVocabCard(card, item.tok, item.tok.name === firstReadyName);
      return card;
    },
    "（暂无词表——点下方「训练新词表」）",
  );

  const readyToks = merged
    .filter((m) => !m.isRunning && !m.tok.error)
    .map((m) => m.tok);
  syncLabTokenizers(readyToks);
}

function createRunningVocabCard() {
  const card = document.createElement("div");
  card.className = "asset-card vocab-card vocab-running";

  const name = document.createElement("div");
  name.className = "ac-name";
  const dot = document.createElement("span");
  dot.className = "dot running";
  const b = document.createElement("b");
  const stBadge = document.createElement("span");
  stBadge.className = "badge running";
  stBadge.textContent = "训练中";
  const stageBadge = document.createElement("span");
  stageBadge.className = "a-stage";
  name.append(dot, b, stBadge, stageBadge);

  const bar = document.createElement("div");
  bar.className = "row-progress glow";
  const fill = document.createElement("i");
  bar.appendChild(fill);

  const meta = document.createElement("div");
  meta.className = "ac-meta";

  const acts = document.createElement("div");
  acts.className = "ac-acts";

  const logBtn = document.createElement("button");
  logBtn.type = "button";
  logBtn.className = "btn small";
  logBtn.textContent = "日志";
  logBtn.onclick = () => openTokenizerLog(card.dataset.key);

  const detailBtn = document.createElement("button");
  detailBtn.type = "button";
  detailBtn.className = "btn small";
  detailBtn.textContent = "详情";
  detailBtn.onclick = () => opts.onOpenTokenizer(card.dataset.key);

  const stopBtn = document.createElement("button");
  stopBtn.type = "button";
  stopBtn.className = "btn small danger";
  stopBtn.textContent = "停止";
  stopBtn.onclick = () => stopRunningTokenizer(card.dataset.key);

  acts.append(logBtn, detailBtn, stopBtn);
  card.append(name, bar, meta, acts);
  card._refs = { b, stageBadge, fill, meta, stopBtn };
  return card;
}

function patchRunningVocabCard(card, t, act) {
  const { b, stageBadge, fill, meta, stopBtn } = card._refs;
  const rawProg = (t.progress && typeof t.progress === "object") ? t.progress : {};
  const actProg = (act && act.progress && typeof act.progress === "object") ? act.progress : {};
  const actMet = (act && act.metrics && typeof act.metrics === "object") ? act.metrics : {};

  const stageLabel = rawProg.stage_label || actProg.stage_label || "训练准备中";
  const tone = stageTone(rawProg.stage || rawProg.status ? rawProg : actProg);
  const done = rawProg.merges_done ?? actProg.done ?? null;
  const total = rawProg.total_merges ?? actProg.total ?? null;
  const charsRead = rawProg.chars_read ?? actMet.chars_read ?? null;
  const targetChars = rawProg.target_chars ?? actMet.target_chars ?? null;
  const rate = rawProg.merges_per_sec ?? (act ? act.rate : null);
  const etaS = rawProg.eta_s ?? (act ? act.eta_seconds : null);

  let frac = null;
  let readingBar = false;
  if (tone === "reading" && (!done || done <= 0) && charsRead != null && targetChars > 0) {
    frac = Math.min(1, Math.max(0, charsRead / targetChars));
    readingBar = true;
  } else {
    frac = actProg.fraction ?? null;
    if (frac == null && done != null && total > 0) frac = Math.min(1, Math.max(0, done / total));
    if (frac == null && charsRead != null && targetChars > 0) {
      frac = Math.min(1, Math.max(0, charsRead / targetChars));
      readingBar = true;
    }
  }

  setTextIfChanged(b, t.name);
  stageBadge.hidden = !stageLabel;
  if (stageLabel) {
    setClassIfChanged(stageBadge, `a-stage${tone ? ` ${tone}` : ""}`);
    setTextIfChanged(stageBadge, stageLabel);
  }

  const widthStr = frac != null ? `${Math.max(2, Math.min(100, frac * 100)).toFixed(1)}%` : "18%";
  if (fill.style.width !== widthStr) fill.style.width = widthStr;
  const fillCls = tone === "stage2" ? "stage2"
    : (frac != null && frac >= 1) ? "done"
    : frac == null ? "indeterminate" : "";
  setClassIfChanged(fill, fillCls);

  const parts = [];
  if (!readingBar && done != null && total > 0) {
    parts.push(`${Number(done).toLocaleString()} / ${Number(total).toLocaleString()} merges (${((done / total) * 100).toFixed(1)}%)`);
  } else if (readingBar) {
    parts.push(`读取语料 ${fmtCount(charsRead)} / ${fmtCount(targetChars)} 字 (${Math.round(frac * 100)}%)`);
  }
  const rateText = fmtRate(rate);
  if (rateText) parts.push(rateText);
  if (!readingBar && charsRead != null) {
    parts.push(`已读 ${fmtCount(charsRead)}${targetChars ? `/${fmtCount(targetChars)}` : ""} 字`);
  }
  const eta = fmtEta(etaS);
  if (eta) parts.push(eta);
  if (parts.length) {
    patchMetaSegments(meta, parts);
  } else {
    delete meta.dataset.sig;
    setTextIfChanged(meta, "正在初始化词表训练进程…");
  }

  const stopping = stoppingTokSet.has(t.name);
  stopBtn.disabled = stopping;
  setTextIfChanged(stopBtn, stopping ? "停止中…" : "停止");
}

function syncStopTokBtn(name) {
  const box = $("vocab-cards");
  if (!box) return;
  for (const card of box.children) {
    if (card.dataset.key === name && card.dataset.mode === "running" && card._refs) {
      const stopping = stoppingTokSet.has(name);
      card._refs.stopBtn.disabled = stopping;
      setTextIfChanged(card._refs.stopBtn, stopping ? "停止中…" : "停止");
      break;
    }
  }
}

async function stopRunningTokenizer(name) {
  if (!name || stoppingTokSet.has(name)) return;
  const ok = await confirmDialog({
    title: "停止词表训练",
    message: `确认停止词表训练「${name}」？`,
    detail: "将终止训练进程（词表训练不支持续算）。",
    confirmText: "停止训练",
    danger: true,
  });
  if (!ok) return;
  stoppingTokSet.add(name);
  syncStopTokBtn(name);
  try {
    await postJSON("/api/activity/stop", { type: "tok_train", name });
    markStopped("tok_train", name);
    toast(`已发送停止请求：${name}`);
  } catch (e) {
    toast(`停止失败：${e.message}`, "error");
  } finally {
    stoppingTokSet.delete(name);
    syncStopTokBtn(name);
  }
}

async function openTokenizerLog(name) {
  try {
    let targetPath = "";
    try {
      const listing = await getJSON(
        `/api/files?domain=tokenizers&name=${encodeURIComponent(name)}`,
      );
      if (listing && Array.isArray(listing.entries)
          && listing.entries.some((e) => !e.is_dir && e.name === "launch.log")) {
        targetPath = "launch.log";
      }
    } catch { /* 回退打开目录 */ }
    await postJSON("/api/files/open", { domain: "tokenizers", name, path: targetPath });
    toast(targetPath ? `已打开日志：${name}/${targetPath}` : `已打开词表目录：${name}`);
  } catch (e) {
    toast(`打开失败：${e.message}`, "error");
  }
}

function createReadyVocabCard() {
  const card = document.createElement("div");
  card.className = "asset-card vocab-card";

  const name = document.createElement("div");
  name.className = "ac-name";
  const b = document.createElement("b");
  const kindBadge = document.createElement("span");
  kindBadge.className = "badge";
  const latestBadge = document.createElement("span");
  latestBadge.className = "badge complete";
  latestBadge.textContent = "最新";
  latestBadge.hidden = true;
  name.append(b, kindBadge, latestBadge);

  const chips = document.createElement("div");
  chips.className = "chip-row vocab-badges";
  chips.hidden = true;

  const meta = document.createElement("div");
  meta.className = "ac-meta";

  const acts = document.createElement("div");
  acts.className = "ac-acts";
  const testBtn = document.createElement("button");
  testBtn.type = "button";
  testBtn.className = "btn small primary";
  testBtn.textContent = "试切";
  testBtn.onclick = () => focusLabTokenizer(card.dataset.key);
  const detailBtn = document.createElement("button");
  detailBtn.type = "button";
  detailBtn.className = "btn small";
  detailBtn.textContent = "详情";
  detailBtn.onclick = () => opts.onOpenTokenizer(card.dataset.key);
  acts.append(testBtn, detailBtn);

  card.append(name, chips, meta, acts);
  card._refs = { b, kindBadge, latestBadge, chips, meta, testBtn, detailBtn };
  return card;
}

function patchReadyVocabCard(card, t, isLatest) {
  const { b, kindBadge, latestBadge, chips, meta, testBtn } = card._refs;
  setClassIfChanged(card, `asset-card vocab-card${t.is_superbpe ? " superbpe" : ""}`);
  setTextIfChanged(b, t.name);

  if (t.error) {
    setClassIfChanged(kindBadge, "badge error");
    setTextIfChanged(kindBadge, "异常");
    latestBadge.hidden = true;
    chips.hidden = true;
    chips.textContent = "";
    setClassIfChanged(meta, "ac-meta lab-err");
    delete meta.dataset.sig;
    setTextIfChanged(meta, t.error);
    testBtn.hidden = true;
    return;
  }

  setClassIfChanged(kindBadge, t.is_superbpe ? "badge superbpe" : "badge");
  setTextIfChanged(kindBadge, t.is_superbpe ? "SuperBPE" : "经典 BPE");
  latestBadge.hidden = !isLatest;
  testBtn.hidden = false;

  const chipItems = [];
  if (t.vocab_size) chipItems.push({ text: fmtVocabK(t.vocab_size), cls: "chip-cyan" });
  if (t.single_digit_isolated) chipItems.push({ text: "单数字隔离", cls: "chip-ok" });
  if (t.n_special != null && t.n_special > 1) {
    chipItems.push({ text: `${t.n_special} 控制槽`, cls: "chip-purple" });
  } else if (t.n_special === 1) {
    chipItems.push({ text: "1 控制槽", cls: "" });
  }
  if (t.is_superbpe && t.n_stage1_merges != null && t.n_stage2_merges != null) {
    chipItems.push({
      text: `S1 ${Number(t.n_stage1_merges).toLocaleString()} / S2 ${Number(t.n_stage2_merges).toLocaleString()}`,
      cls: "chip-stage2",
    });
  }
  const chipSig = chipItems.map((c) => `${c.cls}:${c.text}`).join("|");
  if (chips.dataset.sig !== chipSig) {
    chips.dataset.sig = chipSig;
    chips.textContent = "";
    for (const c of chipItems) chips.appendChild(makeChip(c.text, c.cls));
  }
  chips.hidden = chipItems.length === 0;

  setClassIfChanged(meta, "ac-meta");
  const parts = [];
  if (t.vocab_size) parts.push(`${(t.vocab_size / 10000).toFixed(2)} 万词`);
  if (t.n_merges != null) parts.push(`${Number(t.n_merges).toLocaleString()} merges`);
  if (t.bytes) parts.push(fmtBytes(t.bytes));
  if (t.fingerprint) parts.push(t.fingerprint);
  if (t.mtime) parts.push(timeAgo(t.mtime));
  patchMetaSegments(meta, parts);
}

function makeChip(text, cls) {
  const el = document.createElement("span");
  el.className = cls ? `chip ${cls}` : "chip";
  el.textContent = text;
  return el;
}

// ---------------------------------------------------------------------------
// 分词实验室（实时试切 + 双词表对比）
// ---------------------------------------------------------------------------

function initVocabLab() {
  if (lab.inited) return;
  const root = $("vocab-lab");
  if (!root) return;
  lab.inited = true;

  const selA = $("lab-tok-a");
  const selB = $("lab-tok-b");
  const cmpChk = $("lab-compare-on");
  const wrapB = $("lab-tok-b-wrap");
  const dropGroup = $("lab-dropout-group");
  const runBtn = $("lab-run-btn");
  const input = $("lab-input");

  selA.addEventListener("change", () => {
    lab.userTouched = true;
    void runLabInspect();
  });

  selB.addEventListener("change", () => {
    lab.userTouched = true;
    if (cmpChk.checked) void runLabInspect();
  });

  cmpChk.addEventListener("change", () => {
    lab.userTouched = true;
    const on = cmpChk.checked;
    wrapB.hidden = !on;
    $("lab-pane-b").hidden = !on;
    $("lab-head-a").hidden = !on;
    $("lab-results").classList.toggle("dual", on);
    if (on && selB.value === selA.value) {
      const other = lab.readyTokenizers.find((t) => t.name !== selA.value);
      if (other) selB.value = other.name;
    }
    void runLabInspect();
  });

  dropGroup.addEventListener("click", (e) => {
    const btn = e.target.closest(".tab[data-dropout]");
    if (!btn) return;
    lab.userTouched = true;
    lab.dropout = Number(btn.dataset.dropout) || 0;
    for (const b of dropGroup.querySelectorAll(".tab")) {
      b.classList.toggle("active", b === btn);
    }
    void runLabInspect();
  });

  runBtn.addEventListener("click", () => {
    lab.userTouched = true;
    if (!input.value.trim()) {
      input.value = LAB_PRESETS.mix;
      markPresetBtn("mix");
    }
    void runLabInspect();
  });

  root.addEventListener("click", (e) => {
    const presetBtn = e.target.closest(".lab-preset[data-preset]");
    if (!presetBtn) return;
    const key = presetBtn.dataset.preset;
    if (!LAB_PRESETS[key]) return;
    lab.userTouched = true;
    input.value = LAB_PRESETS[key];
    markPresetBtn(key);
    void runLabInspect();
  });

  input.addEventListener("input", () => {
    lab.userTouched = true;
    markPresetBtn(null);
    clearTimeout(lab.timer);
    lab.timer = setTimeout(() => { void runLabInspect(); }, 220);
  });

  installTokenHover("a", "lab-tokens-a", "lab-hover-a");
  installTokenHover("b", "lab-tokens-b", "lab-hover-b");
}

function markPresetBtn(key) {
  const root = $("vocab-lab");
  if (!root) return;
  for (const b of root.querySelectorAll(".lab-preset")) {
    b.classList.toggle("active", key !== null && b.dataset.preset === key);
  }
}

function installTokenHover(slot, tokensId, hoverId) {
  const box = $(tokensId);
  const out = $(hoverId);
  if (!box || !out) return;
  box.addEventListener("mouseover", (e) => {
    const pill = e.target.closest(".tok-pill");
    if (!pill) return;
    out.textContent = pill.dataset.detail || "";
  });
  box.addEventListener("click", (e) => {
    const pill = e.target.closest(".tok-pill");
    if (!pill) return;
    lab.pinnedDetail[slot] = pill.dataset.detail || "";
    out.textContent = lab.pinnedDetail[slot];
  });
  box.addEventListener("mouseleave", () => {
    if (lab.pinnedDetail[slot]) {
      out.textContent = lab.pinnedDetail[slot];
    }
  });
}

function syncLabTokenizers(readyToks) {
  const list = readyToks || [];
  lab.readyTokenizers = list;
  const selA = $("lab-tok-a");
  const selB = $("lab-tok-b");
  const cmpChk = $("lab-compare-on");
  if (!selA || !selB) return;

  // 词表列表与关键元数据签名未变时立即返回，彻底根除 SSE 每秒重建吞下拉菜单的问题
  const sig = list.map((t) => `${t.name}\0${t.is_superbpe ? 1 : 0}\0${t.vocab_size || 0}`).join("\n");
  if (sig === lab.tokSig) {
    const vocabView = $("view-vocab");
    if (vocabView && !vocabView.hidden && !lab.hasRun && !lab.userTouched && list.length) {
      onVocabViewShown();
    }
    return;
  }
  lab.tokSig = sig;

  const prevA = selA.value;
  const prevB = selB.value;
  const names = list.map((t) => t.name);

  const rebuild = (sel) => {
    sel.innerHTML = "";
    if (!list.length) {
      const o = document.createElement("option");
      o.value = "";
      o.textContent = "（暂无就绪词表）";
      sel.appendChild(o);
      return;
    }
    for (const t of list) {
      const o = document.createElement("option");
      o.value = t.name;
      const tag = t.is_superbpe ? "SuperBPE" : "BPE";
      const sz = t.vocab_size ? ` ${fmtVocabK(t.vocab_size)}` : "";
      o.textContent = `${t.name} (${tag}${sz})`;
      sel.appendChild(o);
    }
  };
  rebuild(selA);
  rebuild(selB);

  if (prevA && names.includes(prevA)) {
    selA.value = prevA;
  } else if (names.length) {
    const preferred = list.find((t) => t.name === "superbpe-64k")
      || list.find((t) => t.is_superbpe)
      || list[0];
    selA.value = preferred.name;
  }

  if (prevB && names.includes(prevB)) {
    selB.value = prevB;
  } else if (names.length) {
    const alt = list.find((t) => t.name === "bpe-32k" && t.name !== selA.value)
      || list.find((t) => t.name !== selA.value)
      || list[0];
    selB.value = alt.name;
  }

  if (cmpChk) {
    cmpChk.disabled = names.length < 2;
    if (names.length < 2 && cmpChk.checked) {
      cmpChk.checked = false;
      $("lab-tok-b-wrap").hidden = true;
      $("lab-pane-b").hidden = true;
      $("lab-head-a").hidden = true;
      $("lab-results").classList.remove("dual");
    }
  }

  const vocabView = $("view-vocab");
  if (vocabView && !vocabView.hidden && !lab.hasRun && !lab.userTouched && names.length) {
    onVocabViewShown();
  }
}

export function focusLabTokenizer(name) {
  if (!name) return;
  const selA = $("lab-tok-a");
  const selB = $("lab-tok-b");
  const cmpChk = $("lab-compare-on");
  const input = $("lab-input");
  const section = $("vocab-lab");
  if (!selA || !input || !section) return;

  const hasReady = [...selA.options].some((o) => o.value === name);
  if (!hasReady) {
    // 若该词表正处于训练中（尚未就绪），平滑定位到对应卡片而非空滚实验室
    const cardsBox = $("vocab-cards");
    if (cardsBox) {
      for (const card of cardsBox.children) {
        if (card.dataset.key === name) {
          card.scrollIntoView({ behavior: "smooth", block: "center" });
          return;
        }
      }
    }
    return;
  }

  lab.userTouched = true;
  selA.value = name;
  if (cmpChk && cmpChk.checked && selB && selB.value === name) {
    const other = lab.readyTokenizers.find((t) => t.name !== name);
    if (other) selB.value = other.name;
  }
  if (!input.value.trim()) {
    input.value = LAB_PRESETS.mix;
    markPresetBtn("mix");
  }
  section.scrollIntoView({ behavior: "smooth", block: "start" });
  void runLabInspect();
}

async function runLabInspect() {
  const selA = $("lab-tok-a");
  const selB = $("lab-tok-b");
  const cmpChk = $("lab-compare-on");
  const input = $("lab-input");
  const banner = $("lab-compare-banner");
  if (!selA || !input) return;

  const tokA = selA.value;
  const compareOn = Boolean(cmpChk && cmpChk.checked && selB && selB.value);
  const tokB = compareOn ? selB.value : null;
  const text = input.value;

  if (!tokA) {
    renderPaneMessage("a", "当前没有已就绪的词表，请等待训练完成或新建词表。");
    if (banner) banner.hidden = true;
    return;
  }
  if (!text) {
    renderPaneMessage("a", "输入任意文本或点击上方样例开始实时试切。");
    if (compareOn) renderPaneMessage("b", "输入文本后将同步展示对比词表切分结果。");
    if (banner) banner.hidden = true;
    return;
  }

  const req = ++lab.reqId;
  lab.hasRun = true;
  const payload = { text, dropout: lab.dropout };
  const runBtn = $("lab-run-btn");
  if (runBtn) runBtn.disabled = true;

  try {
    const tasks = [
      postJSON(`/api/tokenizers/${encodeURIComponent(tokA)}/inspect`, payload),
    ];
    if (tokB) {
      tasks.push(postJSON(`/api/tokenizers/${encodeURIComponent(tokB)}/inspect`, payload));
    }
    const [resA, resB] = await Promise.all(tasks);
    if (req !== lab.reqId) return;

    renderLabPane("a", resA, compareOn);
    if (compareOn && resB) {
      renderLabPane("b", resB, true);
      if (banner) renderCompareBanner(banner, resA, resB);
    } else if (banner) {
      banner.hidden = true;
    }
  } catch (e) {
    if (req !== lab.reqId) return;
    renderPaneMessage("a", `试切失败：${e.message}`, true);
    if (compareOn) renderPaneMessage("b", `试切失败：${e.message}`, true);
    if (banner) banner.hidden = true;
  } finally {
    if (req === lab.reqId && runBtn) runBtn.disabled = false;
  }
}

function renderPaneMessage(slot, msg, isErr = false) {
  const kpis = $(`lab-kpis-${slot}`);
  const legend = $(`lab-legend-${slot}`);
  const tokens = $(`lab-tokens-${slot}`);
  if (kpis) kpis.innerHTML = "";
  if (legend) legend.innerHTML = "";
  if (tokens) {
    tokens.innerHTML = "";
    const d = document.createElement("div");
    d.className = isErr ? "lab-err" : "muted";
    d.textContent = msg;
    tokens.appendChild(d);
  }
}

function renderLabPane(slot, res, showHead) {
  const head = $(`lab-head-${slot}`);
  const kpis = $(`lab-kpis-${slot}`);
  const legend = $(`lab-legend-${slot}`);
  const tokensBox = $(`lab-tokens-${slot}`);
  const hover = $(`lab-hover-${slot}`);
  if (!kpis || !legend || !tokensBox) return;

  lab.pinnedDetail[slot] = "";
  const toks = Array.isArray(res.tokens) ? res.tokens : [];
  const counts = { byte: 0, stage1: 0, stage2: 0, special: 0 };
  for (const t of toks) {
    if (counts[t.kind] != null) counts[t.kind] += 1;
  }

  if (head) {
    head.hidden = !showHead;
    head.innerHTML = "";
    if (showHead) {
      const nm = document.createElement("b");
      nm.textContent = res.name || "";
      const tag = document.createElement("span");
      tag.className = res.is_superbpe ? "badge superbpe" : "badge";
      tag.textContent = res.is_superbpe
        ? `SuperBPE · ${fmtVocabK(res.vocab_size)}`
        : `经典 BPE · ${fmtVocabK(res.vocab_size)}`;
      head.append(nm, tag);
    }
  }

  kpis.innerHTML = "";
  const bpt = res.bytes_per_token != null ? Number(res.bytes_per_token).toFixed(2) : "—";
  const stage2Sub = counts.stage2 > 0 ? `含 ${counts.stage2} 跨词` : (res.is_superbpe ? "SuperBPE" : "经典 BPE");
  const kpiItems = [
    { label: "Token 数", value: Number(res.n_tokens ?? toks.length).toLocaleString(), sub: stage2Sub, cls: "accent" },
    { label: "UTF-8 字节", value: Number(res.bytes ?? 0).toLocaleString(), sub: "原始字节", cls: "" },
    { label: "压缩率 (B/tok)", value: bpt, sub: "越高越省上下文", cls: "purple" },
    {
      label: "无损往返",
      value: res.roundtrip_ok ? "✓ 无损" : "✗ 异常",
      sub: lab.dropout > 0 ? `Dropout ${(lab.dropout * 100).toFixed(0)}%` : "确定性",
      cls: res.roundtrip_ok ? "ok" : "err",
    },
  ];
  for (const item of kpiItems) {
    const box = document.createElement("div");
    box.className = `lab-kpi ${item.cls}`.trim();
    const l = document.createElement("div");
    l.className = "lab-kpi-label";
    l.textContent = item.label;
    const v = document.createElement("div");
    v.className = "lab-kpi-val mono tabular";
    v.textContent = item.value;
    const s = document.createElement("div");
    s.className = "lab-kpi-sub";
    s.textContent = item.sub;
    box.append(l, v, s);
    kpis.appendChild(box);
  }

  legend.innerHTML = "";
  for (const kind of ["byte", "stage1", "stage2", "special"]) {
    const item = document.createElement("span");
    item.className = `lab-leg-item tok-${kind}`;
    const dot = document.createElement("i");
    dot.className = "lab-leg-dot";
    item.append(dot, document.createTextNode(`${KIND_META[kind].short} ${counts[kind]}`));
    legend.appendChild(item);
  }

  tokensBox.innerHTML = "";
  const frag = document.createDocumentFragment();
  for (let idx = 0; idx < toks.length; idx++) {
    const t = toks[idx];
    const kind = KIND_META[t.kind] ? t.kind : "stage1";
    const pill = document.createElement("span");
    pill.className = `tok-pill tok-${kind}`;
    appendTokenDisplay(pill, t);
    const kindName = KIND_META[kind].label;
    const hexPart = t.hex ? ` · hex ${t.hex}` : "";
    const detail = `#${idx + 1} · ID ${t.id} · ${kindName} · ${t.n_bytes} B${hexPart}`;
    pill.title = `${detail}\n文本: ${JSON.stringify(t.text ?? "")}`;
    pill.dataset.detail = detail;
    frag.appendChild(pill);
  }
  tokensBox.appendChild(frag);
  if (hover) {
    hover.textContent = `共 ${toks.length} 个 Token · 悬停或点击任意胶囊查看 ID、类别、字节与 hex`;
  }
}

function appendTokenDisplay(pill, tok) {
  const txt = typeof tok.text === "string" ? tok.text : "";
  if (!txt || (tok.kind === "byte" && /^\ufffd+$/.test(txt))) {
    const hexSpan = document.createElement("span");
    hexSpan.className = "tok-hex";
    hexSpan.textContent = `0x${tok.hex || "??"}`;
    pill.appendChild(hexSpan);
    return;
  }
  let buf = "";
  const flush = () => {
    if (buf) {
      pill.appendChild(document.createTextNode(buf));
      buf = "";
    }
  };
  for (const ch of txt) {
    if (ch === " ") {
      flush();
      const ws = document.createElement("span");
      ws.className = "tok-ws";
      ws.textContent = "·";
      pill.appendChild(ws);
    } else if (ch === "\n") {
      flush();
      const ws = document.createElement("span");
      ws.className = "tok-ws";
      ws.textContent = "↵";
      pill.appendChild(ws);
    } else if (ch === "\r") {
      flush();
      const ws = document.createElement("span");
      ws.className = "tok-ws";
      ws.textContent = "␍";
      pill.appendChild(ws);
    } else if (ch === "\t") {
      flush();
      const ws = document.createElement("span");
      ws.className = "tok-ws";
      ws.textContent = "⇥";
      pill.appendChild(ws);
    } else {
      buf += ch;
    }
  }
  flush();
}

function renderCompareBanner(banner, resA, resB) {
  const nA = Number(resA.n_tokens ?? 0);
  const nB = Number(resB.n_tokens ?? 0);
  const bptA = resA.bytes_per_token != null ? Number(resA.bytes_per_token).toFixed(2) : "—";
  const bptB = resB.bytes_per_token != null ? Number(resB.bytes_per_token).toFixed(2) : "—";
  banner.innerHTML = "";
  banner.hidden = false;

  const badge = document.createElement("span");
  badge.className = "badge superbpe";
  badge.textContent = "双词表对比";

  const text = document.createElement("span");
  text.className = "tabular";
  if (nA === nB) {
    text.textContent = `${resA.name} 与 ${resB.name} 切分 token 数相同（均 ${nA} token · ${bptA} B/tok）`;
  } else {
    const winner = nA < nB ? resA : resB;
    const loser = nA < nB ? resB : resA;
    const saved = Math.abs(nB - nA);
    const pct = loser.n_tokens > 0 ? ((saved / loser.n_tokens) * 100).toFixed(1) : "0.0";
    text.textContent = `${winner.name} 仅用 ${winner.n_tokens} token，比 ${loser.name}（${loser.n_tokens} token）节省 ${saved} token（-${pct}%），压缩率 ${bptA} vs ${bptB} B/tok`;
  }
  banner.append(badge, text);
}
