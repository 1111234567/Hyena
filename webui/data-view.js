// 数据视图：数据源 / 编码产物 / 词表 + 发起编码与登记表单。
import { getJSON, postJSON, delJSON } from "./api.js";
import { $, timeAgo, toast, fmtBytes, fmtCount } from "./ui.js";

const DERIVED_TEXT = { running: "运行中", complete: "完整", partial: "部分",
                       ready: "已编码", stopped: "已停止", empty: "空" };

let opts = { onChanged: () => {} };
let sources = [];
let derived = [];
let tokenizers = [];

export function initDataView(options) {
  opts = { ...opts, ...options };

  $("btn-add-source").addEventListener("click", () => toggleForm("src-form", true));
  $("src-cancel").addEventListener("click", () => toggleForm("src-form", false));
  $("src-submit").addEventListener("click", submitSource);

  $("btn-encode").addEventListener("click", () => {
    fillEncodeForm();
    toggleForm("encode-form", true);
  });
  $("enc-cancel").addEventListener("click", () => toggleForm("encode-form", false));
  $("enc-submit").addEventListener("click", submitEncode);
}

function toggleForm(id, show) {
  $(id).hidden = !show;
}

export async function refreshData() {
  let s, d, t;
  try {
    [s, d, t] = await Promise.all([
      getJSON("/api/sources"), getJSON("/api/derived"), getJSON("/api/tokenizers"),
    ]);
  } catch {
    return;      // 瞬时错误：保留上屏内容
  }
  sources = s; derived = d; tokenizers = t;
  renderSources();
  renderDerived();
  renderTokenizers();
}

// ---------------------------------------------------------------------------
// 数据源
// ---------------------------------------------------------------------------

function renderSources() {
  const el = $("src-list");
  el.innerHTML = "";
  if (!sources.length) {
    el.innerHTML = '<div class="empty-hint">（未登记数据源）</div>';
    return;
  }
  for (const s of sources) {
    const row = document.createElement("div");
    row.className = "row-item";
    const wrap = document.createElement("span");
    wrap.className = "grow";
    const strong = document.createElement("b");
    strong.textContent = s.name;
    const p = document.createElement("div");
    p.className = "sub mono";
    p.textContent = s.path;
    wrap.append(strong, p);
    const meta = document.createElement("span");
    meta.className = "sub";
    if (s.exists) {
      meta.textContent = `${fmtCount(s.n_files)} 个分片 · ${fmtBytes(s.total_bytes)}`;
    } else {
      meta.textContent = "路径不存在";
      meta.style.color = "var(--red)";
    }
    const del = document.createElement("button");
    del.className = "btn small";
    del.textContent = "移除登记";
    del.onclick = () => removeSource(s.name);
    row.append(wrap, meta, del);
    el.appendChild(row);
  }
}

async function submitSource() {
  const name = $("src-name").value.trim();
  const path = $("src-path").value.trim();
  if (!name || !path) {
    toast("请填写名称与路径", "error");
    return;
  }
  try {
    await postJSON("/api/sources", { name, path });
    toast(`已登记数据源：${name}`);
    $("src-name").value = "";
    $("src-path").value = "";
    toggleForm("src-form", false);
    refreshData();
  } catch (e) {
    toast(`登记失败：${e.message}`, "error");
  }
}

async function removeSource(name) {
  if (!confirm(`移除数据源登记 ${name}？\n\n只删除登记项，不会动磁盘上的文件。`)) return;
  try {
    await delJSON(`/api/sources/${encodeURIComponent(name)}`);
    toast(`已移除登记：${name}`);
    refreshData();
  } catch (e) {
    toast(`移除失败：${e.message}`, "error");
  }
}

// ---------------------------------------------------------------------------
// 编码产物
// ---------------------------------------------------------------------------

function renderDerived() {
  const el = $("derived-list");
  el.innerHTML = "";
  if (!derived.length) {
    el.innerHTML = '<div class="empty-hint">（暂无编码产物）</div>';
    return;
  }
  for (const d of derived) {
    const row = document.createElement("div");
    row.className = "row-item";
    const badge = document.createElement("span");
    badge.className = `badge ${d.status}`;
    badge.textContent = DERIVED_TEXT[d.status] || d.status;

    const wrap = document.createElement("span");
    wrap.className = "grow";
    const strong = document.createElement("b");
    strong.textContent = d.name;
    const p = document.createElement("div");
    p.className = "sub";
    const cnt = d.total ? `${d.count}/${d.total} 分片` : `${fmtCount(d.count)} 分片`;
    p.textContent = `${fmtCount(d.tokens)} token · ${cnt} · ${fmtBytes(d.bytes)} · ${timeAgo(d.mtime)}`;
    wrap.append(strong, p);
    row.append(badge, wrap);

    if (d.status === "running") {
      const stop = document.createElement("button");
      stop.className = "btn small danger";
      stop.textContent = "停止";
      stop.onclick = () => stopEncode(d.name);
      row.appendChild(stop);
    } else if (d.count > 0 && (d.status === "partial" || d.status === "ready")) {
      const cont = document.createElement("button");
      cont.className = "btn small";
      cont.textContent = "续编";
      cont.onclick = () => continueEncode(d);
      row.appendChild(cont);
    }

    const detailBtn = document.createElement("button");
    detailBtn.className = "btn small";
    detailBtn.textContent = "详情";
    detailBtn.onclick = () => toggleDetail(d.name, detailBtn);
    row.appendChild(detailBtn);

    const del = document.createElement("button");
    del.className = "btn small danger";
    del.textContent = "删除";
    del.onclick = () => deleteDerived(d.name);
    row.appendChild(del);
    el.appendChild(row);

    const box = document.createElement("div");
    box.className = "detail-box";
    box.id = `dd-${d.name}`;
    box.hidden = true;
    el.appendChild(box);
  }
}

async function toggleDetail(name, btn) {
  const box = $(`dd-${name}`);
  if (!box.hidden) {
    box.hidden = true;
    btn.textContent = "详情";
    return;
  }
  btn.textContent = "加载中…";
  try {
    const detail = await getJSON(`/api/derived/${encodeURIComponent(name)}`);
    renderDetail(box, detail);
    box.hidden = false;
    btn.textContent = "收起";
  } catch (e) {
    btn.textContent = "详情";
    toast(`加载详情失败：${e.message}`, "error");
  }
}

function renderDetail(box, detail) {
  box.innerHTML = "";
  const table = document.createElement("table");
  const thead = document.createElement("tr");
  for (const h of ["文件", "token", "大小", "时间"]) {
    const th = document.createElement("th");
    th.textContent = h;
    thead.appendChild(th);
  }
  table.appendChild(thead);
  for (const f of detail.files) {
    const tr = document.createElement("tr");
    const vals = [f.name, (f.tokens != null ? f.tokens.toLocaleString() : "—"),
                  fmtBytes(f.bytes), timeAgo(f.mtime)];
    for (const v of vals) {
      const td = document.createElement("td");
      td.textContent = v;
      tr.appendChild(td);
    }
    table.appendChild(tr);
  }
  box.appendChild(table);
  if (detail.references && detail.references.length) {
    const ref = document.createElement("div");
    ref.className = "sub";
    ref.style.marginTop = "6px";
    ref.textContent = `潜在引用此产物的实验：${detail.references.join("、")}`;
    box.appendChild(ref);
  }
}

async function stopEncode(name) {
  if (!confirm(`停止编码作业 ${name}？\n\n已完成的文件会保留，续编时自动跳过。`)) return;
  try {
    await postJSON(`/api/derived/${encodeURIComponent(name)}/stop`);
    toast(`已停止：${name}`);
    refreshData();
    opts.onChanged();
  } catch (e) {
    toast(`停止失败：${e.message}`, "error");
  }
}

function continueEncode(d) {
  const job = d.job;
  if (!job || !job.params) {
    toast("缺少作业信息，请手动发起编码", "error");
    return;
  }
  const src = sources.find((s) => s.path === job.params.source);
  const tok = tokenizers.find((t) => t.path === job.params.tokenizer);
  if (!src || !tok) {
    toast("源或词表未登记，请手动发起编码", "error");
    return;
  }
  if (!confirm(`续编 ${d.name}？\n\n已完成分片将自动跳过。`)) return;
  postEncode({
    source: src.name, tokenizer: tok.name, out: d.name,
    limit: job.params.limit != null ? job.params.limit : undefined,
    workers: job.params.workers || 8,
  });
}

async function deleteDerived(name) {
  if (!confirm(`确认删除产物 ${name}？\n\n该目录将永久删除；可重新编码生成，但需要时间。`)) return;
  try {
    await delJSON(`/api/derived/${encodeURIComponent(name)}`);
    toast(`已删除：${name}`);
    refreshData();
  } catch (e) {
    toast(`删除失败：${e.message}`, "error");
  }
}

// ---------------------------------------------------------------------------
// 发起编码
// ---------------------------------------------------------------------------

function fillEncodeForm() {
  const sSel = $("enc-source");
  const tSel = $("enc-tokenizer");
  sSel.innerHTML = "";
  tSel.innerHTML = "";
  for (const s of sources) {
    const o = document.createElement("option");
    o.value = s.name;
    o.textContent = s.name;
    sSel.appendChild(o);
  }
  for (const t of tokenizers) {
    const o = document.createElement("option");
    o.value = t.name;
    o.textContent = t.name;
    tSel.appendChild(o);
  }
  $("enc-limit").value = "";
  $("enc-workers").value = "8";
  $("enc-out").value = "";
}

async function submitEncode() {
  const body = {
    source: $("enc-source").value,
    tokenizer: $("enc-tokenizer").value,
  };
  const limit = $("enc-limit").value.trim();
  if (limit) body.limit = Number(limit);
  const workers = $("enc-workers").value.trim();
  if (workers) body.workers = Number(workers);
  const out = $("enc-out").value.trim();
  if (out) body.out = out;
  if (!body.source || !body.tokenizer) {
    toast("请选择数据源与词表（若为空请先登记/准备）", "error");
    return;
  }
  await postEncode(body);
}

async function postEncode(body) {
  try {
    const res = await postJSON("/api/encode", body);
    toast(`已启动编码作业：${res.out}`);
    toggleForm("encode-form", false);
    refreshData();
    opts.onChanged();
  } catch (e) {
    toast(`启动失败：${e.message}`, "error");
  }
}

// ---------------------------------------------------------------------------
// 词表
// ---------------------------------------------------------------------------

function renderTokenizers() {
  const el = $("tok-list");
  el.innerHTML = "";
  if (!tokenizers.length) {
    el.innerHTML = '<div class="empty-hint">（暂无词表）</div>';
    return;
  }
  for (const t of tokenizers) {
    const row = document.createElement("div");
    row.className = "row-item";
    const wrap = document.createElement("span");
    wrap.className = "grow";
    const strong = document.createElement("b");
    strong.textContent = t.name;
    const p = document.createElement("div");
    p.className = "sub";
    if (t.error) {
      p.textContent = t.error;
      p.style.color = "var(--red)";
    } else {
      p.textContent = `vocab ${t.vocab_size} · ${t.n_merges} merges · 指纹 ${t.fingerprint}`;
    }
    wrap.append(strong, p);
    const meta = document.createElement("span");
    meta.className = "sub";
    meta.textContent = `${fmtBytes(t.bytes)} · ${timeAgo(t.mtime)}`;
    row.append(wrap, meta);
    el.appendChild(row);
  }
}
