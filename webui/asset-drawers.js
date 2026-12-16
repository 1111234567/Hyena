// 资产管理与详情抽屉：数据源管理 / 编码产物详情 / 词表详情 / 数据集详情。
import { getJSON, postJSON, delJSON } from "./api.js";
import {
  openDrawer, closeDrawer, getDrawerToken, setDrawerDirty,
  confirmDialog, toast, fmtBytes, fmtCount, timeAgo, fmtEta, fmtDur,
} from "./ui.js";
import { markStopped } from "./notify.js";

const BUCKET_COLORS = [
  "#4cc2ff", "#c792ea", "#3ddc97", "#ffb454",
  "#60a5fa", "#f472b6", "#34d399", "#fbbf24",
];

// ---------------------------------------------------------------------------
// 数据源管理（顶部直接内联展开简洁登记表单，无需二次点击）
// ---------------------------------------------------------------------------

export function openDataManage() {
  openDrawer("数据源管理", (body) => {
    const token = getDrawerToken();
    const isAlive = () => token === getDrawerToken();

    body.innerHTML = `
      <div class="f-grid">
        <h4 class="form-section">登记新数据源</h4>
        <div class="form-rows">
          <label>
            <span>名称</span>
            <input id="m-name" type="text" placeholder="例如：loop_omni_corpus" autocomplete="off">
          </label>
          <label class="span2">
            <span>语料目录路径</span>
            <input id="m-path" type="text" placeholder="含 .parquet / .jsonl.gz / .jsonl / .txt 语料分片的目录">
          </label>
        </div>
        <div id="m-form-error" class="form-error" hidden></div>
        <div class="row">
          <button type="button" id="m-submit" class="btn primary">登记数据源</button>
          <button type="button" id="m-clear" class="btn">清空</button>
        </div>

        <h4 class="form-section">已登记数据源</h4>
        <div id="m-list" class="rows">
          <div class="drawer-loading">加载已登记数据源中…</div>
        </div>
      </div>`;

    void initManageBody(body, { token, isAlive });
  }, { size: "default" });
}

async function initManageBody(body, { token, isAlive }) {
  const nameEl = body.querySelector("#m-name");
  const pathEl = body.querySelector("#m-path");
  const errEl = body.querySelector("#m-form-error");
  const submitBtn = body.querySelector("#m-submit");
  const clearBtn = body.querySelector("#m-clear");

  let submitting = false;

  const syncDirty = () => {
    if (!isAlive()) return;
    const dirty = Boolean(nameEl.value.trim() || pathEl.value.trim());
    setDrawerDirty(token, dirty);
  };

  const clearError = () => {
    errEl.hidden = true;
    errEl.textContent = "";
    nameEl.classList.remove("field-invalid");
    pathEl.classList.remove("field-invalid");
  };

  const showError = (msg, fieldEl) => {
    errEl.textContent = msg;
    errEl.hidden = false;
    if (fieldEl) {
      fieldEl.classList.add("field-invalid");
      if (fieldEl.focus) fieldEl.focus({ preventScroll: true });
    }
  };

  nameEl.addEventListener("input", () => { clearError(); syncDirty(); });
  pathEl.addEventListener("input", () => { clearError(); syncDirty(); });

  clearBtn.addEventListener("click", () => {
    nameEl.value = "";
    pathEl.value = "";
    clearError();
    syncDirty();
  });

  submitBtn.addEventListener("click", async () => {
    if (submitting) return;
    clearError();
    const name = nameEl.value.trim();
    const path = pathEl.value.trim();
    if (!name) return showError("请填写数据源名称", nameEl);
    if (!path) return showError("请填写语料目录路径", pathEl);

    submitting = true;
    submitBtn.disabled = true;
    submitBtn.textContent = "登记中…";
    try {
      await postJSON("/api/sources", { name, path });
      if (!isAlive()) return;
      toast(`已登记数据源：${name}`);
      nameEl.value = "";
      pathEl.value = "";
      syncDirty();
      await renderManageList(body, { isAlive });
    } catch (e) {
      if (!isAlive()) return;
      showError(`登记失败：${e.message}`);
      toast(`登记失败：${e.message}`, "error");
    } finally {
      submitting = false;
      if (isAlive()) {
        submitBtn.disabled = false;
        submitBtn.textContent = "登记数据源";
      }
    }
  });

  await renderManageList(body, { isAlive });
}

async function renderManageList(body, { isAlive }) {
  const el = body.querySelector("#m-list");
  if (!el) return;
  let sources;
  try {
    sources = await getJSON("/api/sources");
  } catch (e) {
    if (!isAlive()) return;
    el.innerHTML = "";
    const err = document.createElement("div");
    err.className = "form-error";
    err.textContent = `加载失败：${e.message}`;
    el.appendChild(err);
    return;
  }
  if (!isAlive()) return;

  el.innerHTML = "";
  if (!Array.isArray(sources) || !sources.length) {
    el.innerHTML = '<div class="empty-hint">（暂未登记数据源）</div>';
    return;
  }

  for (const s of sources) {
    const row = document.createElement("div");
    row.className = "row-item";

    const wrap = document.createElement("span");
    wrap.className = "grow";
    const b = document.createElement("b");
    b.textContent = s.name;
    const p = document.createElement("div");
    p.className = "sub mono";
    p.textContent = s.path;
    wrap.append(b, p);

    const meta = document.createElement("span");
    if (s.exists) {
      meta.className = "sub tabular";
      const bCnt = Array.isArray(s.buckets) && s.buckets.length ? ` · ${s.buckets.length} 桶` : "";
      meta.textContent = `${fmtCount(s.n_files)} 个文件 · ${fmtBytes(s.total_bytes)}${bCnt}`;
    } else {
      meta.className = "badge error";
      meta.textContent = "路径不存在";
    }

    const del = document.createElement("button");
    del.type = "button";
    del.className = "btn small danger";
    del.textContent = "移除登记";
    del.onclick = async () => {
      const ok = await confirmDialog({
        title: "移除数据源登记",
        message: `确认移除数据源登记「${s.name}」？`,
        detail: "只删除控制台登记项，不会动磁盘上的任何文件。",
        confirmText: "移除登记",
        danger: true,
      });
      if (!ok || !isAlive()) return;
      del.disabled = true;
      del.textContent = "移除中…";
      try {
        await delJSON(`/api/sources/${encodeURIComponent(s.name)}`);
        if (!isAlive()) return;
        toast(`已移除登记：${s.name}`);
        await renderManageList(body, { isAlive });
      } catch (e) {
        if (!isAlive()) return;
        toast(`移除失败：${e.message}`, "error");
        del.disabled = false;
        del.textContent = "移除登记";
      }
    };

    row.append(wrap, meta, del);
    el.appendChild(row);
  }
}

// ---------------------------------------------------------------------------
// 编码产物详情（引用警告置顶首屏 + 补齐 markStopped + 吸底操作栏）
// ---------------------------------------------------------------------------

export function openDerivedDetail(name) {
  openDrawer(`编码产物 · ${name}`, (body) => {
    const token = getDrawerToken();
    const isAlive = () => token === getDrawerToken();
    body.innerHTML = '<div class="drawer-loading">正在加载编码产物详情…</div>';
    void loadDerivedDetail(body, name, { isAlive });
  }, { size: "default" });
}

async function loadDerivedDetail(body, name, { isAlive }) {
  let detail;
  let info;
  try {
    const [d1, list] = await Promise.all([
      getJSON(`/api/derived/${encodeURIComponent(name)}`),
      getJSON("/api/derived"),
    ]);
    if (!isAlive()) return;
    detail = d1;
    info = (Array.isArray(list) ? list.find((d) => d.name === name) : null) || {};
  } catch (e) {
    if (!isAlive()) return;
    body.innerHTML = "";
    const err = document.createElement("div");
    err.className = "form-error";
    err.textContent = `加载失败：${e.message}`;
    body.appendChild(err);
    return;
  }

  body.innerHTML = "";
  const grid = document.createElement("div");
  grid.className = "f-grid";
  body.appendChild(grid);

  // 1. 摘要信息
  const sum = document.createElement("div");
  sum.className = "sub tabular";
  const parts = [
    info.total ? `${info.count}/${info.total} 分片` : `${info.count || 0} 分片`,
    `${fmtCount(info.tokens)} token`,
    fmtBytes(info.bytes),
    timeAgo(info.mtime),
  ];
  sum.textContent = parts.join(" · ");
  grid.appendChild(sum);

  // 2. 潜在引用警告卡置顶（位于分片表与红色删除按钮上方，首屏直达警示！）
  const refs = Array.isArray(detail.references) ? detail.references : [];
  if (refs.length) {
    const warnCard = document.createElement("div");
    warnCard.className = "warn-box";
    const title = document.createElement("div");
    const strong = document.createElement("b");
    strong.textContent = `⚠ 潜在引用此产物的训练（${refs.length} 项）— 删除前请确认`;
    title.appendChild(strong);
    const desc = document.createElement("div");
    desc.className = "sub";
    desc.textContent = "以下训练配置或记录引用了本编码产物，若删除将导致对应续训或重跑失败：";
    const chipWrap = document.createElement("div");
    chipWrap.className = "chip-row";
    for (const rName of refs) {
      const c = document.createElement("span");
      c.className = "chip mono";
      c.textContent = rName;
      chipWrap.appendChild(c);
    }
    warnCard.append(title, desc, chipWrap);
    grid.appendChild(warnCard);
  }

  // 3. 校验结果占位锚点（置于分片表上方，校验后首屏可见）
  const verifySlot = document.createElement("div");
  verifySlot.id = "derived-verify-slot";
  verifySlot.hidden = true;
  grid.appendChild(verifySlot);

  // 4. 分片清单（统一由外层抽屉滚动，消除嵌套双竖向滚动条）
  const shardHead = document.createElement("h4");
  shardHead.className = "form-section";
  const files = Array.isArray(detail.files) ? detail.files : [];
  shardHead.textContent = `分片清单（${files.length} 个文件）`;
  grid.appendChild(shardHead);

  const box = document.createElement("div");
  box.className = "detail-box tok-detail-card table-wrap";
  if (!files.length) {
    const empty = document.createElement("div");
    empty.className = "empty-hint";
    empty.textContent = "（目录中暂无分片文件）";
    box.appendChild(empty);
  } else {
    const table = document.createElement("table");
    const thead = document.createElement("tr");
    for (const h of ["文件", "token", "大小", "时间"]) {
      const th = document.createElement("th");
      th.textContent = h;
      thead.appendChild(th);
    }
    table.appendChild(thead);
    for (const f of files) {
      const tr = document.createElement("tr");
      const vals = [
        f.name,
        f.tokens != null ? f.tokens.toLocaleString() : "—",
        fmtBytes(f.bytes),
        timeAgo(f.mtime),
      ];
      for (const v of vals) {
        const td = document.createElement("td");
        td.className = "tabular";
        td.textContent = v;
        tr.appendChild(td);
      }
      table.appendChild(tr);
    }
    box.appendChild(table);
  }
  grid.appendChild(box);

  // 5. 吸底操作栏
  const footer = document.createElement("div");
  footer.className = "drawer-footer";

  const openBtn = document.createElement("button");
  openBtn.type = "button";
  openBtn.className = "btn small";
  openBtn.textContent = "打开文件夹";
  openBtn.onclick = async () => {
    try {
      await postJSON("/api/files/open", { domain: "derived", name });
    } catch (e) {
      toast(`打开失败：${e.message}`, "error");
    }
  };
  footer.appendChild(openBtn);

  const verifyBtn = document.createElement("button");
  verifyBtn.type = "button";
  verifyBtn.className = "btn small";
  verifyBtn.textContent = "校验";
  verifyBtn.onclick = async () => {
    if (verifyBtn.disabled) return;
    verifyBtn.disabled = true;
    verifyBtn.textContent = "校验中…";
    try {
      const res = await postJSON(`/api/derived/${encodeURIComponent(name)}/verify`);
      if (!isAlive()) return;
      renderVerifyResult(verifySlot, res);
    } catch (e) {
      if (!isAlive()) return;
      toast(`校验失败：${e.message}`, "error");
    } finally {
      if (isAlive()) {
        verifyBtn.disabled = false;
        verifyBtn.textContent = "校验";
      }
    }
  };
  footer.appendChild(verifyBtn);

  const spacer = document.createElement("span");
  spacer.className = "grow";
  footer.appendChild(spacer);

  if (info.status === "running") {
    const stop = document.createElement("button");
    stop.type = "button";
    stop.className = "btn danger small";
    stop.textContent = "停止编码";
    stop.onclick = async () => {
      const ok = await confirmDialog({
        title: "停止编码作业",
        message: `确认停止编码作业「${name}」？`,
        detail: "已完成的分片会保留，后续续编时自动跳过。",
        confirmText: "停止编码",
        danger: true,
      });
      if (!ok || !isAlive()) return;
      stop.disabled = true;
      stop.textContent = "停止中…";
      try {
        await postJSON("/api/activity/stop", { type: "encode", name });
        markStopped("encode", name);
        if (!isAlive()) return;
        toast(`已停止：${name}`);
        closeDrawer(true);
      } catch (e) {
        if (!isAlive()) return;
        toast(`停止失败：${e.message}`, "error");
        stop.disabled = false;
        stop.textContent = "停止编码";
      }
    };
    footer.appendChild(stop);
  }

  const del = document.createElement("button");
  del.type = "button";
  del.className = "btn danger small";
  del.textContent = "删除产物";
  del.onclick = async () => {
    const refDetail = refs.length
      ? `警告：${refs.length} 项训练记录可能引用此产物（${refs.join("、")}）。删除后该目录将永久移除，需重新编码才能恢复。`
      : "该目录将永久删除；可重新编码生成，但需要时间。";
    const ok = await confirmDialog({
      title: "删除编码产物",
      message: `确认永久删除产物「${name}」？`,
      detail: refDetail,
      confirmText: "永久删除",
      danger: true,
    });
    if (!ok || !isAlive()) return;
    del.disabled = true;
    del.textContent = "删除中…";
    try {
      await delJSON(`/api/derived/${encodeURIComponent(name)}`);
      if (!isAlive()) return;
      toast(`已删除：${name}`);
      closeDrawer(true);
    } catch (e) {
      if (!isAlive()) return;
      toast(`删除失败：${e.message}`, "error");
      del.disabled = false;
      del.textContent = "删除产物";
    }
  };
  footer.appendChild(del);

  grid.appendChild(footer);
}

function renderVerifyResult(slot, res) {
  slot.hidden = false;
  slot.className = "detail-box verify-block";
  slot.innerHTML = "";

  const issues = Array.isArray(res.issues) ? res.issues : [];
  const line = document.createElement("div");
  line.className = "sub tabular";
  line.textContent = `校验：${res.ok_files}/${res.files} 文件可读 · `
    + `${Number(res.tokens).toLocaleString()} token · ${fmtBytes(res.bytes)}`
    + (issues.length ? ` · ${issues.length} 个问题` : " · 无问题");
  slot.appendChild(line);

  if (issues.length) {
    const iss = document.createElement("div");
    iss.className = "lab-err";
    iss.textContent = issues.join("；");
    slot.appendChild(iss);
  }
  if (res.decode_preview) {
    const pre = document.createElement("pre");
    pre.className = "code-block mono";
    pre.textContent = `decode 抽样预览：\n${res.decode_preview}`;
    slot.appendChild(pre);
  }
}

// ---------------------------------------------------------------------------
// 词表详情
// ---------------------------------------------------------------------------

export function openTokenizerDetail(name) {
  openDrawer(name ? `词表 · ${name}` : "词表", (body) => {
    const token = getDrawerToken();
    const isAlive = () => token === getDrawerToken();
    body.innerHTML = '<div class="drawer-loading">正在加载词表信息…</div>';
    void loadTokenizerDetail(body, name, { isAlive });
  }, { size: "default" });
}

async function loadTokenizerDetail(body, name, { isAlive }) {
  let toks;
  try {
    toks = await getJSON("/api/tokenizers");
  } catch (e) {
    if (!isAlive()) return;
    body.innerHTML = "";
    const err = document.createElement("div");
    err.className = "form-error";
    err.textContent = `加载失败：${e.message}`;
    body.appendChild(err);
    return;
  }
  if (!isAlive()) return;

  body.innerHTML = "";
  if (!Array.isArray(toks) || !toks.length) {
    body.innerHTML = '<div class="empty-hint">（暂无词表）</div>';
    return;
  }

  const grid = document.createElement("div");
  grid.className = "f-grid";
  body.appendChild(grid);

  const ordered = name
    ? [...toks].sort((a, b) => Number(b.name === name) - Number(a.name === name))
    : toks;
  const focus = name ? ordered.find((x) => x.name === name) : null;
  if (focus) {
    grid.appendChild(buildTokFocusCard(focus, { isAlive }));
  }

  const rest = focus ? ordered.filter((x) => x.name !== focus.name) : ordered;
  if (rest.length) {
    if (focus) {
      const h = document.createElement("h4");
      h.className = "form-section";
      h.textContent = "其他词表";
      grid.appendChild(h);
    }
    const rows = document.createElement("div");
    rows.className = "rows";
    for (const t of rest) {
      rows.appendChild(buildTokRow(t));
    }
    grid.appendChild(rows);
  }
}

function buildTokFocusCard(t, { isAlive }) {
  const box = document.createElement("div");
  box.className = "detail-box tok-detail-card";

  const head = document.createElement("div");
  head.className = "row";
  const title = document.createElement("b");
  title.textContent = t.name;
  head.appendChild(title);
  if (t.status === "running") {
    const st = document.createElement("span");
    st.className = "badge running";
    st.textContent = "训练中";
    head.appendChild(st);
  } else if (t.is_superbpe) {
    const sp = document.createElement("span");
    sp.className = "badge superbpe";
    sp.textContent = `SuperBPE v${t.version || 2}`;
    head.appendChild(sp);
  } else if (!t.error) {
    const bp = document.createElement("span");
    bp.className = "badge";
    bp.textContent = `经典 BPE v${t.version || 1}`;
    head.appendChild(bp);
  }
  box.appendChild(head);

  if (t.status === "running") {
    const p = t.progress || {};
    const table = document.createElement("table");
    const pairs = [
      ["当前阶段", p.stage_label || p.status || "运行中"],
      ["合并进度", p.total_merges ? `${Number(p.merges_done || 0).toLocaleString()} / ${Number(p.total_merges).toLocaleString()}` : "—"],
      ["合并速率", p.merges_per_sec ? `${Number(p.merges_per_sec).toFixed(1)} merges/s` : "—"],
      ["已读字符", p.chars_read != null ? `${fmtCount(p.chars_read)}${p.target_chars ? ` / ${fmtCount(p.target_chars)}` : ""}` : "—"],
      ["已用时间", p.elapsed_s != null ? fmtDur(p.elapsed_s) : "—"],
      ["预计剩余", fmtEta(p.eta_s) || "—"],
    ];
    for (const [k, v] of pairs) {
      const tr = document.createElement("tr");
      const th = document.createElement("th");
      th.textContent = k;
      const td = document.createElement("td");
      td.className = "tabular";
      td.textContent = v;
      tr.append(th, td);
      table.appendChild(tr);
    }
    box.appendChild(table);
  } else if (t.error) {
    const err = document.createElement("div");
    err.className = "lab-err";
    err.textContent = t.error;
    box.appendChild(err);
  } else {
    const table = document.createElement("table");
    const pairs = [
      ["词表规模", t.vocab_size != null ? Number(t.vocab_size).toLocaleString() : "—"],
      ["合并总数", t.n_merges != null ? Number(t.n_merges).toLocaleString() : "—"],
    ];
    if (t.is_superbpe) {
      pairs.push(["跨词切换点 t", Number(t.superbpe_transition).toLocaleString()]);
      pairs.push(["Stage1 / Stage2", `${Number(t.n_stage1_merges ?? 0).toLocaleString()} / ${Number(t.n_stage2_merges ?? 0).toLocaleString()}`]);
    }
    pairs.push(
      ["控制词槽", t.n_special != null ? `${t.n_special} 个（BOS #${t.bos_id ?? "—"}）` : "—"],
      ["单数字隔离", t.single_digit_isolated ? "已启用" : "未启用"],
      ["词表指纹", t.fingerprint || "—"],
      ["体积 / 时间", `${fmtBytes(t.bytes)} · ${timeAgo(t.mtime)}`],
    );
    for (const [k, v] of pairs) {
      const tr = document.createElement("tr");
      const th = document.createElement("th");
      th.textContent = k;
      const td = document.createElement("td");
      td.className = "tabular";
      td.textContent = v;
      tr.append(th, td);
      table.appendChild(tr);
    }
    box.appendChild(table);

    if (Array.isArray(t.special_preview) && t.special_preview.length) {
      const spTitle = document.createElement("h4");
      spTitle.className = "form-section";
      spTitle.textContent = `控制词槽预览（前 ${t.special_preview.length} 个 / 共 ${t.n_special || t.special_preview.length} 个）`;
      const spWrap = document.createElement("div");
      spWrap.className = "chip-row";
      for (const tok of t.special_preview) {
        const c = document.createElement("span");
        c.className = "chip chip-purple mono";
        c.textContent = tok;
        spWrap.appendChild(c);
      }
      box.append(spTitle, spWrap);
    }
  }

  const acts = document.createElement("div");
  acts.className = "row";
  const openBtn = document.createElement("button");
  openBtn.type = "button";
  openBtn.className = "btn small";
  openBtn.textContent = "打开文件夹";
  openBtn.onclick = async () => {
    try {
      await postJSON("/api/files/open", { domain: "tokenizers", name: t.name });
    } catch (e) {
      toast(`打开失败：${e.message}`, "error");
    }
  };
  acts.appendChild(openBtn);

  if (t.status === "running") {
    const stopBtn = document.createElement("button");
    stopBtn.type = "button";
    stopBtn.className = "btn danger small";
    stopBtn.textContent = "停止训练";
    stopBtn.onclick = async () => {
      const ok = await confirmDialog({
        title: "停止词表训练",
        message: `确认停止词表训练「${t.name}」？`,
        detail: "将终止训练进程（词表训练不支持续算）。",
        confirmText: "停止训练",
        danger: true,
      });
      if (!ok || !isAlive()) return;
      stopBtn.disabled = true;
      stopBtn.textContent = "停止中…";
      try {
        await postJSON("/api/activity/stop", { type: "tok_train", name: t.name });
        markStopped("tok_train", t.name);
        if (!isAlive()) return;
        toast(`已发送停止请求：${t.name}`);
        closeDrawer(true);
      } catch (e) {
        if (!isAlive()) return;
        toast(`停止失败：${e.message}`, "error");
        stopBtn.disabled = false;
        stopBtn.textContent = "停止训练";
      }
    };
    acts.appendChild(stopBtn);
  } else {
    const delBtn = document.createElement("button");
    delBtn.type = "button";
    delBtn.className = "btn danger small";
    delBtn.textContent = "删除词表";
    delBtn.onclick = async () => {
      const ok = await confirmDialog({
        title: "删除词表",
        message: `确认永久删除词表「${t.name}」？`,
        detail: "引用它的编码产物或训练将无法重编或采样；此操作不可恢复。",
        confirmText: "永久删除",
        danger: true,
      });
      if (!ok || !isAlive()) return;
      delBtn.disabled = true;
      delBtn.textContent = "删除中…";
      try {
        await delJSON(`/api/tokenizers/${encodeURIComponent(t.name)}`);
        if (!isAlive()) return;
        toast(`已删除词表：${t.name}`);
        openTokenizerDetail();
      } catch (e) {
        if (!isAlive()) return;
        toast(`删除失败：${e.message}`, "error");
        delBtn.disabled = false;
        delBtn.textContent = "删除词表";
      }
    };
    acts.appendChild(delBtn);
  }
  box.appendChild(acts);
  return box;
}

function buildTokRow(t) {
  const row = document.createElement("div");
  row.className = "row-item";
  const wrap = document.createElement("span");
  wrap.className = "grow";
  const b = document.createElement("b");
  b.textContent = t.name;
  const p = document.createElement("div");
  p.className = "sub";
  if (t.status === "running") {
    const prog = t.progress || {};
    p.textContent = `训练中 · ${prog.stage_label || prog.status || "运行中"}`;
  } else if (t.error) {
    p.textContent = t.error;
  } else {
    const tag = t.is_superbpe ? "SuperBPE · " : "";
    p.textContent = `${tag}vocab ${t.vocab_size} · ${t.n_merges} merges · 指纹 ${t.fingerprint}`;
  }
  wrap.append(b, p);
  const meta = document.createElement("span");
  meta.className = "sub tabular";
  meta.textContent = t.bytes ? `${fmtBytes(t.bytes)} · ${timeAgo(t.mtime)}` : "—";
  const openBtn = document.createElement("button");
  openBtn.type = "button";
  openBtn.className = "btn small";
  openBtn.textContent = "详情";
  openBtn.onclick = () => openTokenizerDetail(t.name);
  row.append(wrap, meta, openBtn);
  return row;
}

// ---------------------------------------------------------------------------
// 数据集详情（统一单层滚动无双滚动条 + confirmDialog + Token 防串）
// ---------------------------------------------------------------------------

export function openSourceDetail(name) {
  openDrawer(`数据集 · ${name}`, (body) => {
    const token = getDrawerToken();
    const isAlive = () => token === getDrawerToken();
    const navState = { seq: 0 };
    void loadSourceDetail(body, name, "", null, { isAlive, navState });
  }, { size: "wide" });
}

async function loadSourceDetail(body, name, rel, cachedSource, ctx) {
  const { isAlive, navState } = ctx;
  const mySeq = ++navState.seq;
  body.innerHTML = '<div class="drawer-loading">正在加载数据集目录…</div>';

  let data;
  let sourceInfo = cachedSource;
  try {
    const reqs = [
      getJSON(`/api/files?domain=sources&name=${encodeURIComponent(name)}&path=${encodeURIComponent(rel || "")}`),
    ];
    if (!sourceInfo) reqs.push(getJSON("/api/sources").catch(() => []));
    const [fileRes, sourcesRes] = await Promise.all(reqs);
    if (!isAlive() || mySeq !== navState.seq) return;
    data = fileRes;
    if (!sourceInfo && Array.isArray(sourcesRes)) {
      sourceInfo = sourcesRes.find((s) => s.name === name) || null;
    }
  } catch (e) {
    if (!isAlive() || mySeq !== navState.seq) return;
    body.innerHTML = "";
    const err = document.createElement("div");
    err.className = "form-error";
    err.textContent = `加载失败：${e.message}`;
    body.appendChild(err);
    return;
  }

  body.innerHTML = "";
  const grid = document.createElement("div");
  grid.className = "f-grid";
  body.appendChild(grid);

  const buckets = (sourceInfo && Array.isArray(sourceInfo.buckets)) ? sourceInfo.buckets : [];
  if (sourceInfo && !rel) {
    const fmts = sourceInfo.formats && typeof sourceInfo.formats === "object" ? sourceInfo.formats : {};
    const fmtEntries = Object.entries(fmts).filter(([, c]) => Number(c) > 0);
    if (fmtEntries.length || buckets.length) {
      const chipRow = document.createElement("div");
      chipRow.className = "chip-row";
      for (const [ext, cnt] of fmtEntries) {
        const c = document.createElement("span");
        const cls = ext === "parquet" ? "chip-cyan"
          : ext === "jsonl.gz" ? "chip-purple"
          : ext === "jsonl" ? "chip-ok" : "";
        c.className = `chip ${cls}`.trim();
        c.textContent = `.${ext} ${Number(cnt).toLocaleString()}`;
        chipRow.appendChild(c);
      }
      if (buckets.length) {
        const c = document.createElement("span");
        c.className = "chip chip-bucket";
        c.textContent = `${buckets.length} 个子桶 · ${fmtBytes(sourceInfo.total_bytes)}`;
        chipRow.appendChild(c);
      }
      grid.appendChild(chipRow);
    }
  }

  let previewTrigger = null;

  if (buckets.length && !rel) {
    grid.appendChild(buildBucketDistribution(buckets, {
      onPreviewBucket: (bName) => { if (previewTrigger) previewTrigger(bName); },
      onOpenBucketDir: (bName) => { void loadSourceDetail(body, name, bName, sourceInfo, ctx); },
    }));
  }

  const currentBucket = rel ? rel.split("/")[0] : "";
  const previewUI = buildSourcePreviewPanel(name, buckets, currentBucket, { isAlive });
  previewTrigger = previewUI.trigger;
  grid.appendChild(previewUI.el);

  // 路径与目录导航
  const nav = document.createElement("div");
  nav.className = "row";
  const up = document.createElement("button");
  up.type = "button";
  up.className = "btn small";
  up.textContent = "← 上级";
  up.disabled = !rel;
  up.onclick = () => { void loadSourceDetail(body, name, relParent(rel), sourceInfo, ctx); };
  const pathEl = document.createElement("span");
  pathEl.className = "muted mono grow";
  pathEl.textContent = rel ? `${name}/${rel}` : `${name}/`;
  const statEl = document.createElement("span");
  statEl.className = "sub tabular";
  statEl.textContent = `${data.file_count} 文件 · ${fmtBytes(data.total_size)}`;
  nav.append(up, pathEl, statEl);
  grid.appendChild(nav);

  // 文件清单表：采用 tok-detail-card (max-height:none) + table-wrap 水平溢出，
  // 垂直滚动完全交给外层 #drawer-body，彻底根除双层嵌套滚动条！
  const box = document.createElement("div");
  box.className = "detail-box tok-detail-card table-wrap";
  const entries = Array.isArray(data.entries) ? data.entries : [];
  if (!entries.length) {
    const empty = document.createElement("div");
    empty.className = "empty-hint";
    empty.textContent = "（此目录为空）";
    box.appendChild(empty);
  } else {
    const table = document.createElement("table");
    const thead = document.createElement("tr");
    for (const h of ["名称", "大小", "时间", ""]) {
      const th = document.createElement("th");
      th.textContent = h;
      thead.appendChild(th);
    }
    table.appendChild(thead);

    const INITIAL_LIMIT = 150;
    const renderEntryRow = (e) => {
      const tr = document.createElement("tr");
      const tdName = document.createElement("td");
      if (e.is_dir) {
        const link = document.createElement("button");
        link.type = "button";
        link.className = "btn small";
        link.textContent = `${e.name}/`;
        link.onclick = () => {
          void loadSourceDetail(body, name, rel ? `${rel}/${e.name}` : e.name, sourceInfo, ctx);
        };
        tdName.appendChild(link);
      } else {
        const span = document.createElement("span");
        span.className = "mono";
        span.textContent = e.name;
        tdName.appendChild(span);
      }
      tr.appendChild(tdName);

      const tdSize = document.createElement("td");
      tdSize.className = "tabular";
      tdSize.textContent = e.is_dir ? "目录" : fmtBytes(e.size);
      tr.appendChild(tdSize);

      const tdTime = document.createElement("td");
      tdTime.className = "tabular";
      tdTime.textContent = timeAgo(e.mtime);
      tr.appendChild(tdTime);

      const tdOps = document.createElement("td");
      if (!e.is_dir) {
        const delBtn = document.createElement("button");
        delBtn.type = "button";
        delBtn.className = "btn danger small";
        delBtn.textContent = "删除";
        delBtn.onclick = async () => {
          const fileRel = rel ? `${rel}/${e.name}` : e.name;
          const ok = await confirmDialog({
            title: "删除数据文件",
            message: `确认永久删除文件「${e.name}」？`,
            detail: `路径：${fileRel} · 大小：${fmtBytes(e.size)}；此操作不可恢复。`,
            confirmText: "永久删除",
            danger: true,
          });
          if (!ok || !isAlive()) return;
          delBtn.disabled = true;
          delBtn.textContent = "删除中…";
          try {
            await postJSON("/api/files/delete", { domain: "sources", name, path: fileRel });
            if (!isAlive()) return;
            toast(`已删除：${e.name}`);
            void loadSourceDetail(body, name, rel, sourceInfo, ctx);
          } catch (err2) {
            if (!isAlive()) return;
            toast(`删除失败：${err2.message}`, "error");
            delBtn.disabled = false;
            delBtn.textContent = "删除";
          }
        };
        tdOps.appendChild(delBtn);
      }
      tr.appendChild(tdOps);
      return tr;
    };

    const initialSlice = entries.slice(0, INITIAL_LIMIT);
    for (const e of initialSlice) table.appendChild(renderEntryRow(e));
    box.appendChild(table);

    if (entries.length > INITIAL_LIMIT) {
      const moreRow = document.createElement("div");
      moreRow.className = "row";
      const moreBtn = document.createElement("button");
      moreBtn.type = "button";
      moreBtn.className = "btn small";
      moreBtn.textContent = `展开其余 ${entries.length - INITIAL_LIMIT} 项`;
      moreBtn.onclick = () => {
        const frag = document.createDocumentFragment();
        for (const e of entries.slice(INITIAL_LIMIT)) frag.appendChild(renderEntryRow(e));
        table.appendChild(frag);
        moreRow.remove();
      };
      moreRow.appendChild(moreBtn);
      box.appendChild(moreRow);
    }
  }
  grid.appendChild(box);

  // 吸底操作栏
  const footer = document.createElement("div");
  footer.className = "drawer-footer";
  const openBtn = document.createElement("button");
  openBtn.type = "button";
  openBtn.className = "btn small";
  openBtn.textContent = "打开文件夹";
  openBtn.onclick = async () => {
    try {
      await postJSON("/api/files/open", { domain: "sources", name, path: rel || "" });
    } catch (e) {
      toast(`打开失败：${e.message}`, "error");
    }
  };
  footer.appendChild(openBtn);
  grid.appendChild(footer);
}

function buildBucketDistribution(buckets, handlers) {
  const wrap = document.createElement("div");
  wrap.className = "detail-box bucket-dist-box";

  const totalBytes = buckets.reduce((acc, b) => acc + (Number(b.bytes) || 0), 0);
  const head = document.createElement("div");
  head.className = "bucket-dist-head";
  const title = document.createElement("span");
  title.textContent = `语料分桶体积分布（共 ${buckets.length} 个子桶）`;
  const sumSpan = document.createElement("span");
  sumSpan.className = "mono muted tabular";
  sumSpan.textContent = fmtBytes(totalBytes);
  head.append(title, sumSpan);
  wrap.appendChild(head);

  const bar = document.createElement("div");
  bar.className = "bucket-bar";
  const topSegs = buckets.slice(0, BUCKET_COLORS.length);
  const restBytes = buckets.slice(BUCKET_COLORS.length)
    .reduce((acc, b) => acc + (Number(b.bytes) || 0), 0);

  topSegs.forEach((b, idx) => {
    const pct = totalBytes > 0 ? (b.bytes / totalBytes) * 100 : 0;
    if (pct <= 0) return;
    const seg = document.createElement("span");
    seg.className = "bucket-seg";
    seg.style.width = `${Math.max(pct, 0.8)}%`;
    seg.style.background = BUCKET_COLORS[idx % BUCKET_COLORS.length];
    seg.title = `${b.name} · ${fmtBytes(b.bytes)} (${pct.toFixed(1)}%) · ${b.n_files} 文件（点击抽样）`;
    seg.onclick = () => handlers.onPreviewBucket(b.name);
    bar.appendChild(seg);
  });
  if (restBytes > 0 && totalBytes > 0) {
    const pct = (restBytes / totalBytes) * 100;
    const seg = document.createElement("span");
    seg.className = "bucket-seg";
    seg.style.width = `${Math.max(pct, 0.8)}%`;
    seg.style.background = "#4b5563";
    seg.title = `其余 ${buckets.length - topSegs.length} 个子桶 · ${fmtBytes(restBytes)} (${pct.toFixed(1)}%)`;
    bar.appendChild(seg);
  }
  wrap.appendChild(bar);

  const list = document.createElement("div");
  list.className = "bucket-list";
  let expanded = false;
  const renderRows = () => {
    list.innerHTML = "";
    const slice = expanded ? buckets : buckets.slice(0, 8);
    slice.forEach((b, idx) => {
      const pct = totalBytes > 0 ? (b.bytes / totalBytes) * 100 : 0;
      const row = document.createElement("div");
      row.className = "bucket-row";
      const dot = document.createElement("span");
      dot.className = "bucket-dot";
      dot.style.background = idx < BUCKET_COLORS.length ? BUCKET_COLORS[idx] : "#6b7280";
      const nm = document.createElement("span");
      nm.className = "bucket-name mono";
      nm.textContent = b.name;
      nm.title = `点击进入 ${b.name}/ 目录`;
      nm.onclick = () => handlers.onOpenBucketDir(b.name);
      const stat = document.createElement("span");
      stat.className = "bucket-stat mono muted tabular";
      stat.textContent = `${b.n_files} 文件 · ${fmtBytes(b.bytes)} (${pct.toFixed(1)}%)`;
      const prevBtn = document.createElement("button");
      prevBtn.type = "button";
      prevBtn.className = "btn small";
      prevBtn.textContent = "抽样";
      prevBtn.onclick = () => handlers.onPreviewBucket(b.name);
      row.append(dot, nm, stat, prevBtn);
      list.appendChild(row);
    });
    if (buckets.length > 8) {
      const toggle = document.createElement("button");
      toggle.type = "button";
      toggle.className = "btn small bucket-more";
      toggle.textContent = expanded ? "收起子桶列表" : `展开全部 ${buckets.length} 个子桶`;
      toggle.onclick = () => { expanded = !expanded; renderRows(); };
      list.appendChild(toggle);
    }
  };
  renderRows();
  wrap.appendChild(list);
  return wrap;
}

function buildSourcePreviewPanel(sourceName, buckets, initialBucket, { isAlive }) {
  const wrap = document.createElement("div");
  wrap.className = "detail-box preview-panel";

  const bar = document.createElement("div");
  bar.className = "row";
  const label = document.createElement("b");
  label.textContent = "原文抽样预览";
  bar.appendChild(label);

  const sel = document.createElement("select");
  sel.id = "src-preview-bucket";
  const allOpt = document.createElement("option");
  allOpt.value = "";
  allOpt.textContent = "全部子桶";
  sel.appendChild(allOpt);
  for (const b of buckets) {
    const o = document.createElement("option");
    o.value = b.name;
    o.textContent = b.name;
    sel.appendChild(o);
  }
  if (initialBucket && buckets.some((b) => b.name === initialBucket)) {
    sel.value = initialBucket;
  }
  if (buckets.length) bar.appendChild(sel);

  const btn = document.createElement("button");
  btn.type = "button";
  btn.id = "src-preview-btn";
  btn.className = "btn small primary";
  btn.textContent = "原文抽样预览";
  bar.appendChild(btn);
  wrap.appendChild(bar);

  const out = document.createElement("div");
  out.id = "src-preview-list";
  out.className = "preview-list";
  out.innerHTML = '<div class="sub">点击「原文抽样预览」即时抽查真实语料正文与文风。</div>';
  wrap.appendChild(out);

  let previewReqId = 0;

  const runPreview = async (overrideBucket) => {
    if (overrideBucket !== undefined) {
      if (overrideBucket && ![...sel.options].some((o) => o.value === overrideBucket)) {
        const o = document.createElement("option");
        o.value = overrideBucket;
        o.textContent = overrideBucket;
        sel.appendChild(o);
      }
      sel.value = overrideBucket || "";
    }
    const req = ++previewReqId;
    const chosen = sel.value;
    btn.disabled = true;
    btn.textContent = "抽样中…";
    out.innerHTML = '<div class="drawer-loading">正在读取语料原文…</div>';
    try {
      let url = `/api/sources/${encodeURIComponent(sourceName)}/preview?limit=3`;
      if (chosen) url += `&bucket=${encodeURIComponent(chosen)}`;
      const res = await getJSON(url);
      if (!isAlive() || req !== previewReqId) return;
      const samples = Array.isArray(res.samples) ? res.samples : [];
      out.innerHTML = "";
      if (!samples.length) {
        out.innerHTML = '<div class="empty-hint">（未抽到可读文本样本）</div>';
      } else {
        for (const sm of samples) {
          const card = document.createElement("div");
          card.className = "preview-card";
          const head = document.createElement("div");
          head.className = "preview-card-head";
          if (sm.bucket) {
            const bChip = document.createElement("span");
            bChip.className = "chip chip-bucket mono";
            bChip.textContent = sm.bucket;
            head.appendChild(bChip);
          }
          const fn = document.createElement("span");
          fn.className = "mono muted preview-file";
          fn.textContent = sm.file || "";
          head.appendChild(fn);
          const bodyEl = document.createElement("div");
          bodyEl.className = "preview-text";
          bodyEl.textContent = sm.text || "";
          card.append(head, bodyEl);
          out.appendChild(card);
        }
      }
      btn.textContent = "重新抽样";
    } catch (e) {
      if (!isAlive() || req !== previewReqId) return;
      out.innerHTML = "";
      const err = document.createElement("div");
      err.className = "lab-err";
      err.textContent = `抽样失败：${e.message}`;
      out.appendChild(err);
      btn.textContent = "原文抽样预览";
    } finally {
      if (isAlive() && req === previewReqId) btn.disabled = false;
    }
  };

  btn.addEventListener("click", () => { void runPreview(); });
  sel.addEventListener("change", () => { void runPreview(); });
  return {
    el: wrap,
    trigger: (bName) => {
      wrap.scrollIntoView({ behavior: "smooth", block: "nearest" });
      void runPreview(bName);
    },
  };
}

function relParent(rel) {
  const parts = (rel || "").split("/").filter(Boolean);
  parts.pop();
  return parts.join("/");
}
