// 数据准备视图 + 词表视图（资产卡片 / 分词实验室实时试切）。
import { getJSON, postJSON } from "./api.js";
import { $, fmtBytes, fmtCount, timeAgo, fmtEta, toast } from "./ui.js";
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

const lab = {
  inited: false,
  readyTokenizers: [],
  dropout: 0,
  reqId: 0,
  timer: null,
  hasRun: false,
  userTouched: false,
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
// 数据准备视图
// ---------------------------------------------------------------------------

export function renderDataView(derived, sources) {
  renderSources(sources || []);
  renderDerived(derived || []);
}

function renderSources(sources) {
  const box = $("sources-cards");
  if (!box) return;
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
    card.className = "asset-card source-card";

    const name = document.createElement("div");
    name.className = "ac-name";
    const b = document.createElement("b");
    b.textContent = s.name;
    name.appendChild(b);
    if (s.exists === false) {
      const badge = document.createElement("span");
      badge.className = "badge error";
      badge.textContent = "路径不存在";
      name.appendChild(badge);
    }

    const tags = buildSourceTags(s);

    const meta = document.createElement("div");
    meta.className = "ac-meta";
    meta.textContent = s.exists === false
      ? s.path
      : `${fmtCount(s.n_files)} 个文件 · ${fmtBytes(s.total_bytes)}\n${s.path}`;
    meta.style.whiteSpace = "pre-line";

    const acts = document.createElement("div");
    acts.className = "ac-acts";
    const detail = document.createElement("button");
    detail.className = "btn small";
    detail.textContent = "详情";
    detail.onclick = () => opts.onOpenSource(s.name);
    acts.appendChild(detail);

    card.append(name);
    if (tags) card.appendChild(tags);
    card.append(meta, acts);
    box.appendChild(card);
  }
}

function buildSourceTags(s) {
  if (s.exists === false) return null;
  const fmts = s.formats && typeof s.formats === "object" ? s.formats : {};
  const buckets = Array.isArray(s.buckets) ? s.buckets : [];
  const entries = Object.entries(fmts)
    .filter(([, cnt]) => Number(cnt) > 0)
    .sort((a, b) => {
      const ia = FORMAT_ORDER.indexOf(a[0]);
      const ib = FORMAT_ORDER.indexOf(b[0]);
      return (ia < 0 ? 99 : ia) - (ib < 0 ? 99 : ib);
    });
  if (!entries.length && !buckets.length) return null;

  const wrap = document.createElement("div");
  wrap.className = "chip-row";
  for (const [ext, cnt] of entries) {
    const chip = document.createElement("span");
    const cls = ext === "parquet" ? "chip-cyan"
      : ext === "jsonl.gz" ? "chip-purple"
      : ext === "jsonl" ? "chip-ok" : "";
    chip.className = `chip ${cls}`.trim();
    chip.textContent = `.${ext} ${Number(cnt).toLocaleString()}`;
    wrap.appendChild(chip);
  }
  if (buckets.length) {
    const chip = document.createElement("span");
    chip.className = "chip chip-bucket";
    chip.textContent = `${buckets.length} 个子桶`;
    wrap.appendChild(chip);
  }
  return wrap;
}

function renderDerived(ds) {
  const box = $("derived-cards");
  if (!box) return;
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
  const parts = [
    d.total ? `${d.count}/${d.total} 分片` : `${d.count} 分片`,
    `${fmtCount(d.tokens)} token`, fmtBytes(d.bytes), timeAgo(d.mtime),
  ];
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

  box.innerHTML = "";
  if (!merged.length) {
    const hint = document.createElement("div");
    hint.className = "asset-card";
    hint.innerHTML = '<div class="ac-meta">（暂无词表——点下方「训练新词表」）</div>';
    box.appendChild(hint);
  } else {
    let firstReadyMarked = false;
    for (const item of merged) {
      if (item.isRunning) {
        box.appendChild(buildRunningVocabCard(item.tok, item.act));
      } else {
        const isLatest = !firstReadyMarked && !item.tok.error;
        if (isLatest) firstReadyMarked = true;
        box.appendChild(buildReadyVocabCard(item.tok, isLatest));
      }
    }
  }

  const readyToks = merged
    .filter((m) => !m.isRunning && !m.tok.error)
    .map((m) => m.tok);
  syncLabTokenizers(readyToks);
}

function buildRunningVocabCard(t, act) {
  const card = document.createElement("div");
  card.className = "asset-card vocab-card vocab-running";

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

  const name = document.createElement("div");
  name.className = "ac-name";
  const dot = document.createElement("span");
  dot.className = "dot running";
  const b = document.createElement("b");
  b.textContent = t.name;
  const stBadge = document.createElement("span");
  stBadge.className = "badge running";
  stBadge.textContent = "训练中";
  name.append(dot, b, stBadge);
  if (stageLabel) {
    const sb = document.createElement("span");
    sb.className = `a-stage${tone ? ` ${tone}` : ""}`;
    sb.textContent = stageLabel;
    name.appendChild(sb);
  }
  card.appendChild(name);

  const bar = document.createElement("div");
  bar.className = "row-progress glow";
  const fill = document.createElement("i");
  fill.style.width = frac != null ? `${Math.max(2, Math.min(100, frac * 100)).toFixed(1)}%` : "18%";
  if (tone === "stage2") fill.className = "stage2";
  else if (frac != null && frac >= 1) fill.className = "done";
  else if (frac == null) fill.className = "indeterminate";
  bar.appendChild(fill);
  card.appendChild(bar);

  const meta = document.createElement("div");
  meta.className = "ac-meta";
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
  meta.textContent = parts.length ? parts.join(" · ") : "正在初始化词表训练进程…";
  card.appendChild(meta);

  const acts = document.createElement("div");
  acts.className = "ac-acts";

  const logBtn = document.createElement("button");
  logBtn.className = "btn small";
  logBtn.textContent = "日志";
  logBtn.onclick = () => openTokenizerLog(t.name);

  const detailBtn = document.createElement("button");
  detailBtn.className = "btn small";
  detailBtn.textContent = "详情";
  detailBtn.onclick = () => opts.onOpenTokenizer(t.name);

  const stopBtn = document.createElement("button");
  stopBtn.className = "btn small danger";
  stopBtn.textContent = "停止";
  stopBtn.onclick = async () => {
    if (!confirm(`停止词表训练「${t.name}」？\n\n将终止进程（词表训练不支持续算）。`)) return;
    try {
      await postJSON("/api/activity/stop", { type: "tok_train", name: t.name });
      markStopped("tok_train", t.name);
      toast(`已发送停止请求：${t.name}`);
    } catch (e) {
      toast(`停止失败：${e.message}`, "error");
    }
  };

  acts.append(logBtn, detailBtn, stopBtn);
  card.appendChild(acts);
  return card;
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

function buildReadyVocabCard(t, isLatest) {
  const card = document.createElement("div");
  card.className = `asset-card vocab-card${t.is_superbpe ? " superbpe" : ""}`;

  const name = document.createElement("div");
  name.className = "ac-name";
  const b = document.createElement("b");
  b.textContent = t.name;
  name.appendChild(b);
  if (t.error) {
    const errBadge = document.createElement("span");
    errBadge.className = "badge error";
    errBadge.textContent = "异常";
    name.appendChild(errBadge);
  } else {
    const kindBadge = document.createElement("span");
    kindBadge.className = t.is_superbpe ? "badge superbpe" : "badge";
    kindBadge.textContent = t.is_superbpe ? "SuperBPE" : "经典 BPE";
    name.appendChild(kindBadge);
    if (isLatest) {
      const latest = document.createElement("span");
      latest.className = "badge complete";
      latest.textContent = "最新";
      name.appendChild(latest);
    }
  }
  card.appendChild(name);

  if (!t.error) {
    const chips = document.createElement("div");
    chips.className = "chip-row vocab-badges";
    if (t.vocab_size) {
      chips.appendChild(makeChip(fmtVocabK(t.vocab_size), "chip-cyan"));
    }
    if (t.single_digit_isolated) {
      chips.appendChild(makeChip("单数字隔离", "chip-ok"));
    }
    if (t.n_special != null && t.n_special > 1) {
      chips.appendChild(makeChip(`${t.n_special} 控制槽`, "chip-purple"));
    } else if (t.n_special === 1) {
      chips.appendChild(makeChip("1 控制槽", ""));
    }
    if (t.is_superbpe && t.n_stage1_merges != null && t.n_stage2_merges != null) {
      chips.appendChild(makeChip(
        `S1 ${Number(t.n_stage1_merges).toLocaleString()} / S2 ${Number(t.n_stage2_merges).toLocaleString()}`,
        "chip-stage2",
      ));
    }
    if (chips.childElementCount) card.appendChild(chips);
  }

  const meta = document.createElement("div");
  meta.className = "ac-meta";
  if (t.error) {
    meta.textContent = t.error;
    meta.style.color = "var(--red)";
  } else {
    const parts = [];
    if (t.vocab_size) parts.push(`${(t.vocab_size / 10000).toFixed(2)} 万词`);
    if (t.n_merges != null) parts.push(`${Number(t.n_merges).toLocaleString()} merges`);
    if (t.bytes) parts.push(fmtBytes(t.bytes));
    if (t.fingerprint) parts.push(t.fingerprint);
    if (t.mtime) parts.push(timeAgo(t.mtime));
    meta.textContent = parts.join(" · ");
  }
  card.appendChild(meta);

  const acts = document.createElement("div");
  acts.className = "ac-acts";
  if (!t.error) {
    const testBtn = document.createElement("button");
    testBtn.className = "btn small primary";
    testBtn.textContent = "试切";
    testBtn.onclick = () => focusLabTokenizer(t.name);
    acts.appendChild(testBtn);
  }
  const detail = document.createElement("button");
  detail.className = "btn small";
  detail.textContent = "详情";
  detail.onclick = () => opts.onOpenTokenizer(t.name);
  acts.appendChild(detail);

  card.appendChild(acts);
  return card;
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

  installTokenHover("lab-tokens-a", "lab-hover-a");
  installTokenHover("lab-tokens-b", "lab-hover-b");
}

function markPresetBtn(key) {
  const root = $("vocab-lab");
  if (!root) return;
  for (const b of root.querySelectorAll(".lab-preset")) {
    b.classList.toggle("active", key !== null && b.dataset.preset === key);
  }
}

function installTokenHover(tokensId, hoverId) {
  const box = $(tokensId);
  const out = $(hoverId);
  if (!box || !out) return;
  box.addEventListener("mouseover", (e) => {
    const pill = e.target.closest(".tok-pill");
    if (!pill) return;
    out.textContent = pill.dataset.detail || "";
  });
}

function syncLabTokenizers(readyToks) {
  lab.readyTokenizers = readyToks || [];
  const selA = $("lab-tok-a");
  const selB = $("lab-tok-b");
  const cmpChk = $("lab-compare-on");
  if (!selA || !selB) return;

  const prevA = selA.value;
  const prevB = selB.value;
  const names = lab.readyTokenizers.map((t) => t.name);

  const rebuild = (sel) => {
    sel.innerHTML = "";
    if (!lab.readyTokenizers.length) {
      const o = document.createElement("option");
      o.value = "";
      o.textContent = "（暂无就绪词表）";
      sel.appendChild(o);
      return;
    }
    for (const t of lab.readyTokenizers) {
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
    const preferred = lab.readyTokenizers.find((t) => t.name === "superbpe-64k")
      || lab.readyTokenizers.find((t) => t.is_superbpe)
      || lab.readyTokenizers[0];
    selA.value = preferred.name;
  }

  if (prevB && names.includes(prevB)) {
    selB.value = prevB;
  } else if (names.length) {
    const alt = lab.readyTokenizers.find((t) => t.name === "bpe-32k" && t.name !== selA.value)
      || lab.readyTokenizers.find((t) => t.name !== selA.value)
      || lab.readyTokenizers[0];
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
  const selA = $("lab-tok-a");
  const input = $("lab-input");
  const section = $("vocab-lab");
  if (!selA || !input || !section) return;
  lab.userTouched = true;
  if ([...selA.options].some((o) => o.value === name)) {
    selA.value = name;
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
    banner.hidden = true;
    return;
  }
  if (!text) {
    renderPaneMessage("a", "输入任意文本或点击上方样例开始实时试切。");
    if (compareOn) renderPaneMessage("b", "输入文本后将同步展示对比词表切分结果。");
    banner.hidden = true;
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
      renderCompareBanner(banner, resA, resB);
    } else {
      banner.hidden = true;
    }
  } catch (e) {
    if (req !== lab.reqId) return;
    renderPaneMessage("a", `试切失败：${e.message}`, true);
    if (compareOn) renderPaneMessage("b", `试切失败：${e.message}`, true);
    banner.hidden = true;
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
    { label: "UTF-8 字节", value: Number(res.bytes ?? 0).toLocaleString(), sub: "原始输入字节", cls: "" },
    { label: "压缩率 (B/tok)", value: bpt, sub: "越大越省上下文", cls: "purple" },
    {
      label: "无损往返",
      value: res.roundtrip_ok ? "✓ 无损" : "✗ 异常",
      sub: lab.dropout > 0 ? `Dropout ${(lab.dropout * 100).toFixed(0)}%` : "确定性编码",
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
    v.className = "lab-kpi-val mono";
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
    hover.textContent = `共 ${toks.length} 个 Token · 悬停任意胶囊查看 ID、类别、UTF-8 字节数与 hex`;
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
