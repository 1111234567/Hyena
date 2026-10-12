// 抽屉：发起训练 / 发起编码 / 数据源管理 / 产物详情 / 词表详情。
import { getJSON, postJSON, putJSON, delJSON } from "./api.js";
import { openDrawer, closeDrawer, toast, fmtBytes, fmtCount, timeAgo } from "./ui.js";

const BLANK_TEMPLATE = {
  name: "my-exp",
  model: { depth: 4, sequence_len: 512, aspect_ratio: 64, head_dim: 128, n_kv_heads: null },
  data: { kind: "byte", corpus: "assets/toy-corpus.txt", val_fraction: 0.05 },
  train: {
    total_tokens: 8388608, batch_tokens: 8192, micro_batch_size: 8, lr: 0.003,
    warmup_steps: 20, warmdown_ratio: 0.5, final_lr_frac: 0.05, grad_clip: 1.0,
    weight_decay: 0.1, log_every: 20, seed: 0, compute: "bf16",
  },
  eval: {
    eval_every: 100, eval_batches: 5, sample_every: 200,
    sample_prompts: ["The sun ", "Once upon a time", "小猫"],
  },
  checkpoint: { save_every: -1 },
};

// 全表单字段规格：path（intent 点路径）/ 控件类型 / 分节 / 宽度。
const FIELD_SPECS = [
  { path: "name", label: "名称", type: "text", section: "基本信息", span: 2 },
  { path: "model.depth", label: "depth（深度）", type: "int", min: 1, section: "模型" },
  { path: "model.sequence_len", label: "sequence_len（序列长）", type: "int", min: 2, section: "模型" },
  { path: "model.aspect_ratio", label: "aspect_ratio", type: "int", min: 1, section: "模型" },
  { path: "model.head_dim", label: "head_dim", type: "int", min: 8, section: "模型" },
  { path: "model.n_kv_heads", label: "n_kv_heads（空=同头数）", type: "int-or-null", min: 1, section: "模型" },
  { path: "data.kind", label: "分词种类", type: "select", options: ["byte", "bpe"], section: "数据" },
  { path: "data.corpus", label: "语料路径", type: "text", section: "数据", span: 2 },
  { path: "data.val_fraction", label: "val_fraction", type: "float", min: 0, max: 1, section: "数据" },
  { path: "data.tokenizer_dir", label: "词表目录（kind=bpe 用；空=null）", type: "text-or-null", section: "数据", span: 2 },
  { path: "train.total_tokens", label: "total_tokens", type: "int", min: 1, section: "训练" },
  { path: "train.batch_tokens", label: "batch_tokens", type: "int", min: 1, section: "训练" },
  { path: "train.micro_batch_size", label: "micro_batch_size", type: "int", min: 1, section: "训练" },
  { path: "train.lr", label: "lr", type: "float", min: 0, section: "训练" },
  { path: "train.warmup_steps", label: "warmup_steps", type: "int", min: 0, section: "训练" },
  { path: "train.warmdown_ratio", label: "warmdown_ratio", type: "float", min: 0, max: 1, section: "训练" },
  { path: "train.final_lr_frac", label: "final_lr_frac", type: "float", min: 0, max: 1, section: "训练" },
  { path: "train.grad_clip", label: "grad_clip", type: "float", min: 0, section: "训练" },
  { path: "train.weight_decay", label: "weight_decay", type: "float", min: 0, section: "训练" },
  { path: "train.log_every", label: "log_every", type: "int", min: 1, section: "训练" },
  { path: "train.seed", label: "seed", type: "int", min: 0, section: "训练" },
  { path: "train.compute", label: "compute（计算精度）", type: "select", options: ["bf16", "fp8"], section: "训练" },
  { path: "eval.eval_every", label: "eval_every", type: "int", min: 1, section: "评估" },
  { path: "eval.eval_batches", label: "eval_batches", type: "int", min: 1, section: "评估" },
  { path: "eval.sample_every", label: "sample_every（-1=不采样）", type: "int", min: -1, section: "评估" },
  { path: "eval.sample_prompts", label: "sample_prompts（一行一个）", type: "lines", section: "评估", span: 2 },
  { path: "checkpoint.save_every", label: "save_every（-1=仅结束保存）", type: "int", min: -1, section: "检查点" },
];

let onStarted = () => {};
let onChanged = () => {};

let launchBusy = false;

export function initLaunchDrawer(options) {
  onStarted = options.onStarted || onStarted;
  onChanged = options.onChanged || onChanged;
}

// ---------------------------------------------------------------------------
// 发起训练
// ---------------------------------------------------------------------------

export function openLaunch(opts = {}) {
  openDrawer("添加任务", (body) => {
    body.innerHTML = `
      <div class="tabs" id="task-tabs">
        <button class="tab active" data-tab="new">新建训练</button>
        <button class="tab" data-tab="resume">续训</button>
      </div>
      <div id="task-tab-new">
        <div class="f-grid">
          <div class="row">
            <label>载入：<select id="d-template"><option value="">（空白模板）</option></select></label>
            <label>设备
              <select id="d-device">
                <option value="auto">auto</option>
                <option value="cuda">cuda</option>
                <option value="cpu">cpu</option>
              </select>
            </label>
            <label>冒烟步数 <input id="d-max-steps" type="number" min="1" placeholder="完整训练" style="width:110px"></label>
          </div>
          <div id="d-form"></div>
          <div class="row">
            <button id="d-derive" class="btn">校验预览</button>
            <button id="d-save" class="btn">保存到配置库</button>
            <button id="d-save-start" class="btn primary">保存并加入队列</button>
            <button id="d-start" class="btn">加入队列</button>
          </div>
          <pre id="d-preview" class="muted">（尚未校验）</pre>
          <details><summary>intent JSON（自动生成）</summary><pre id="d-json" class="mono"></pre></details>
        </div>
      </div>
      <div id="task-tab-resume" hidden></div>`;
    const tabs = body.querySelector("#task-tabs");
    tabs.addEventListener("click", (e) => {
      const t = e.target.closest(".tab");
      if (!t) return;
      for (const b of tabs.querySelectorAll(".tab")) b.classList.toggle("active", b === t);
      const isNew = t.dataset.tab === "new";
      body.querySelector("#task-tab-new").hidden = !isNew;
      const rb = body.querySelector("#task-tab-resume");
      rb.hidden = isNew;
      if (!isNew && !rb.dataset.loaded) {
        rb.dataset.loaded = "1";
        renderResumeTab(rb);
      }
    });
    initLaunchBody(body, opts);
  });
}

async function initLaunchBody(body, opts) {
  buildForm(body);
  fillForm(body, BLANK_TEMPLATE);
  if (opts && opts.prefill) {
    fillForm(body, opts.prefill);
    const nameEl = body.querySelector("#d-f-name");
    if (nameEl && opts.prefill.name) nameEl.value = `${opts.prefill.name}-copy`;
    toast(`已载入配置${opts.sourceRun ? `（来自 ${opts.sourceRun}）` : ""}；名称已加 -copy 后缀，请确认`);
  }

  const sel = body.querySelector("#d-template");
  try {
    const configs = await getJSON("/api/configs");
    const ogConfigs = document.createElement("optgroup");
    ogConfigs.label = "配置库";
    for (const c of configs) {
      const o = document.createElement("option");
      o.value = c.name;
      o.textContent = c.name;
      ogConfigs.appendChild(o);
    }
    sel.appendChild(ogConfigs);
    const runs = await getJSON("/api/runs");
    const ogRuns = document.createElement("optgroup");
    ogRuns.label = "从 run 载入（重跑 / 克隆）";
    for (const r of runs) {
      const o = document.createElement("option");
      o.value = `run:${r.name}`;
      o.textContent = r.name;
      ogRuns.appendChild(o);
    }
    sel.appendChild(ogRuns);
  } catch { /* 服务未就绪时仍可编辑 */ }

  sel.addEventListener("change", async (e) => {
    const v = e.target.value;
    if (!v) {
      fillForm(body, BLANK_TEMPLATE);
      updateJsonPreview(body);
      return;
    }
    try {
      const data = v.startsWith("run:")
        ? await getJSON(`/api/run/${encodeURIComponent(v.slice(4))}/intent`)
        : await getJSON(`/api/configs/${encodeURIComponent(v)}`);
      fillForm(body, data);
      updateJsonPreview(body);
    } catch (err) {
      toast(`载入失败：${err.message}`, "error");
    }
  });

  const refresh = () => updateJsonPreview(body);
  body.querySelector("#d-form").addEventListener("input", refresh);
  refresh();

  const preview = body.querySelector("#d-preview");
  body.querySelector("#d-derive").addEventListener("click", async () => {
    let intent;
    try { intent = readForm(body); } catch (err) { return showErr(preview, err.message); }
    preview.textContent = "校验中…";
    preview.classList.remove("err");
    clearFieldErrors(body);
    try {
      const res = await postJSON("/api/configs/derive", intent);
      preview.textContent = JSON.stringify(res.derived, null, 2);
    } catch (err) {
      showErr(preview, err.message);
      highlightFieldError(body, err.message);
    }
  });

  body.querySelector("#d-save").addEventListener("click", () => saveConfig(body));
  body.querySelector("#d-save-start").addEventListener("click", () => submit(body, true));
  body.querySelector("#d-start").addEventListener("click", () => submit(body, false));
}

function showErr(preview, msg) {
  preview.textContent = msg;
  preview.classList.add("err");
}

function readForm(body) {
  const intent = {};
  for (const spec of FIELD_SPECS) {
    const el = body.querySelector(`#${fieldId(spec)}`);
    const raw = el ? el.value.trim() : "";
    let v;
    if (spec.type === "int" || spec.type === "int-or-null") {
      if (raw === "") {
        if (spec.type === "int-or-null") v = null;
        else throw new Error(`${spec.label} 不能为空`);
      } else {
        v = Number(raw);
        if (!Number.isInteger(v)) throw new Error(`${spec.label} 必须是整数`);
      }
    } else if (spec.type === "float") {
      if (raw === "") throw new Error(`${spec.label} 不能为空`);
      v = Number(raw);
      if (!Number.isFinite(v)) throw new Error(`${spec.label} 必须是数字`);
    } else if (spec.type === "text-or-null") {
      v = raw === "" ? null : raw;
    } else if (spec.type === "lines") {
      v = el.value.split("\n").map((s) => s.trim()).filter(Boolean);
      if (!v.length) throw new Error(`${spec.label} 不能为空（至少一行）`);
    } else {
      if (raw === "") throw new Error(`${spec.label} 不能为空`);
      v = raw;
    }
    setPath(intent, spec.path, v);
  }
  return intent;
}

function startOptions(body) {
  const device = body.querySelector("#d-device").value;
  const raw = body.querySelector("#d-max-steps").value.trim();
  const maxSteps = raw === "" ? null : Number(raw);
  if (maxSteps !== null && (!Number.isInteger(maxSteps) || maxSteps < 1)) {
    throw new Error("冒烟步数必须是 >= 1 的整数");
  }
  return { device, max_steps: maxSteps };
}

async function saveConfig(body) {
  if (launchBusy) return;
  let intent;
  try {
    intent = readForm(body);
  } catch (e) { return toast(e.message, "error"); }
  if (!intent.name || typeof intent.name !== "string") {
    return toast("意图必须包含 name 字段", "error");
  }
  launchBusy = true;
  try {
    await putJSON(`/api/configs/${encodeURIComponent(intent.name)}`, intent);
    toast(`已保存：configs/${intent.name}.json`);
  } catch (e) {
    toast(e.message, "error");
  } finally {
    launchBusy = false;
  }
}

// 唯一的发起入口：提交训练（空闲立即启动；忙则排队）
async function submit(body, save) {
  if (launchBusy) return;
  let intent, options;
  try {
    intent = readForm(body);
    options = startOptions(body);
  } catch (e) { return toast(e.message, "error"); }
  if (save && (!intent.name || typeof intent.name !== "string")) {
    return toast("意图必须包含 name 字段", "error");
  }
  launchBusy = true;
  try {
    if (save) {
      await putJSON(`/api/configs/${encodeURIComponent(intent.name)}`, intent);
      toast(`已保存：configs/${intent.name}.json`);
    }
    const res = await postJSON("/api/jobs", {
      intent, device: options.device, max_steps: options.max_steps,
    });
    const item = res.item || {};
    if (item.status === "running") {
      toast(`已发起：${item.run}`);
      closeDrawer();
      onStarted(item.run);
    } else if (item.status === "failed") {
      toast(`提交失败：${item.error || "未知错误"}`, "error");
      onChanged();
    } else {
      toast("已加入队列：当前有训练在运行，空闲时自动开始");
      closeDrawer();
      onChanged();
    }
  } catch (e) {
    toast(e.message, "error");
  } finally {
    launchBusy = false;
  }
}

// ---------------------------------------------------------------------------
// 续训（统一入口的第二个来源）
// ---------------------------------------------------------------------------

async function renderResumeTab(box) {
  box.innerHTML = '<div class="muted" style="padding:8px 0">加载中…</div>';
  let data;
  try {
    data = await getJSON("/api/resume-candidates");
  } catch (e) {
    box.innerHTML = "";
    const err = document.createElement("div");
    err.className = "muted";
    err.textContent = `加载失败：${e.message}`;
    box.appendChild(err);
    return;
  }
  box.innerHTML = "";
  const grid = document.createElement("div");
  grid.className = "f-grid";
  box.appendChild(grid);
  const hint = document.createElement("div");
  hint.className = "sub";
  hint.textContent = "选择要接着训练的 run（从最新检查点继续，运行至计划总步数）。";
  grid.appendChild(hint);
  if (!data.items.length) {
    const empty = document.createElement("div");
    empty.className = "muted";
    empty.textContent = "（没有可续训的 run——需要已有检查点且未跑满）";
    grid.appendChild(empty);
    return;
  }
  const list = document.createElement("div");
  list.className = "rows";
  for (const it of data.items) {
    const row = document.createElement("div");
    row.className = "row-item";
    const wrap = document.createElement("span");
    wrap.className = "grow";
    const b = document.createElement("b");
    b.textContent = it.name;
    const sub = document.createElement("div");
    sub.className = "sub";
    const parts = [`${it.last_step ?? "—"}/${it.total_steps ?? "—"} 步`,
                   `检查点 ${it.checkpoints} 个`, timeAgo(it.mtime)];
    sub.textContent = parts.join(" · ");
    wrap.append(b, sub);
    const btn = document.createElement("button");
    btn.className = "btn small primary";
    btn.textContent = "加入队列";
    btn.onclick = async () => {
      btn.disabled = true;
      try {
        const res = await postJSON(`/api/run/${encodeURIComponent(it.name)}/resume`);
        const item = res.item || {};
        if (item.status === "running") {
          toast(`已续训：${it.name}`);
          closeDrawer();
          onStarted(it.name);
        } else if (item.status === "queued") {
          toast("已加入队列：当前有训练在运行，空闲时自动开始");
          closeDrawer();
          onChanged();
        } else {
          toast(`提交失败：${item.error || "未知错误"}`, "error");
          btn.disabled = false;
        }
      } catch (e) {
        toast(`续训失败：${e.message}`, "error");
        btn.disabled = false;
      }
    };
    row.append(wrap, btn);
    list.appendChild(row);
  }
  grid.appendChild(list);
}

// ---------------------------------------------------------------------------
// 发起编码
// ---------------------------------------------------------------------------

export function openTokTrainDrawer() {
  openDrawer("训练新词表", (body) => {
    body.innerHTML = `
      <div class="f-grid">
        <div class="row">
          <label>词表名 <input id="t-name" type="text" value="bpe-32k-v2" style="width:220px"></label>
          <label>词表大小 <input id="t-vocab" type="number" min="1024" value="32768" style="width:110px"></label>
        </div>
        <div class="row">
          <label style="flex:1">语料（目录或文件）<input id="t-corpus" type="text" placeholder="例如：F:\\数据集\\... 或 data/derived/...（jsonl 目录或文本文件）" style="width:100%"></label>
        </div>
        <div class="row">
          <label>最多使用字符数 <input id="t-maxchars" type="number" min="1" placeholder="默认 5000 万" style="width:160px"></label>
        </div>
        <div class="row muted" style="font-size:12px;line-height:1.7">
          词表训练为单次长跑（分钟级），不支持续算；训练期间该词表尚未可用。
        </div>
        <div class="row">
          <button id="t-submit" class="btn primary">启动</button>
        </div>
      </div>`;
    body.querySelector("#t-submit").addEventListener("click", async () => {
      const payload = {
        name: body.querySelector("#t-name").value.trim(),
        corpus: body.querySelector("#t-corpus").value.trim(),
        vocab_size: Number(body.querySelector("#t-vocab").value.trim() || "32768"),
      };
      const mc = body.querySelector("#t-maxchars").value.trim();
      if (mc) payload.max_chars = Number(mc);
      try {
        const res = await postJSON("/api/tok_train", payload);
        toast(`已启动词表训练：${res.name}`);
        closeDrawer();
        onChanged();
      } catch (e) {
        toast(`启动失败：${e.message}`, "error");
      }
    });
  });
}

export function openEncodeDrawer() {
  openDrawer("发起编码", (body) => {
    body.innerHTML = `
      <div class="f-grid">
        <div class="row">
          <label>数据源 <select id="e-source"></select></label>
          <label>词表 <select id="e-tokenizer"></select></label>
        </div>
        <div class="row">
          <label>范围 <input id="e-limit" type="number" min="1" placeholder="全部分片" style="width:120px"></label>
          <label>并行 <input id="e-workers" type="number" min="1" value="8" style="width:70px"></label>
          <label>段长 <input id="e-seg" type="number" min="100000" placeholder="默认 2500 万" style="width:130px"></label>
        </div>
        <div class="row">
          <label class="chk"><input id="e-pin" type="checkbox"> 逐核绑定（--pin，建议并行数 = 逻辑核数 20）</label>
        </div>
        <div class="row">
          <label class="chk"><input id="e-overwrite" type="checkbox"> 覆盖已有分片（--overwrite，已存在分片将重算）</label>
        </div>
        <div class="row">
          <label>输出名 <input id="e-out" type="text" placeholder="默认：源名-词表指纹" style="width:320px"></label>
        </div>
        <div class="row">
          <button id="e-submit" class="btn primary">启动</button>
        </div>
      </div>`;
    fillEncodeBody(body);
  });
}

async function fillEncodeBody(body) {
  const sSel = body.querySelector("#e-source");
  const tSel = body.querySelector("#e-tokenizer");
  try {
    const [sources, toks] = await Promise.all([
      getJSON("/api/sources"), getJSON("/api/tokenizers"),
    ]);
    for (const s of sources) {
      const o = document.createElement("option");
      o.value = s.name;
      o.textContent = s.name;
      sSel.appendChild(o);
    }
    for (const t of toks) {
      const o = document.createElement("option");
      o.value = t.name;
      o.textContent = t.name;
      tSel.appendChild(o);
    }
  } catch { /* 空列表时提交会报错提示 */ }

  body.querySelector("#e-submit").addEventListener("click", async () => {
    const payload = {
      source: sSel.value,
      tokenizer: tSel.value,
    };
    const limit = body.querySelector("#e-limit").value.trim();
    if (limit) payload.limit = Number(limit);
    const workers = body.querySelector("#e-workers").value.trim();
    if (workers) payload.workers = Number(workers);
    if (body.querySelector("#e-pin").checked) payload.pin = true;
    const seg = body.querySelector("#e-seg").value.trim();
    if (seg) payload.segment_chars = Number(seg);
    if (body.querySelector("#e-overwrite").checked) payload.overwrite = true;
    const out = body.querySelector("#e-out").value.trim();
    if (out) payload.out = out;
    if (!payload.source || !payload.tokenizer) {
      return toast("请选择数据源与词表（若为空请先登记/准备）", "error");
    }
    try {
      const res = await postJSON("/api/encode", payload);
      toast(`已启动编码作业：${res.out}`);
      closeDrawer();
      onChanged();
    } catch (e) {
      toast(`启动失败：${e.message}`, "error");
    }
  });
}

// ---------------------------------------------------------------------------
// 数据源管理
// ---------------------------------------------------------------------------

export function openDataManage() {
  openDrawer("数据源管理", (body) => {
    body.innerHTML = `
      <div class="f-grid">
        <div class="row"><button id="m-add" class="btn small">＋ 登记数据源</button></div>
        <div id="m-form" class="row" hidden>
          <label>名称 <input id="m-name" type="text" style="width:140px"></label>
          <label>路径 <input id="m-path" type="text" style="width:330px" placeholder="含 jsonl 分片的目录"></label>
          <button id="m-submit" class="btn small primary">登记</button>
          <button id="m-cancel" class="btn small">取消</button>
        </div>
        <div id="m-list" class="rows"></div>
      </div>`;
    initManageBody(body);
  });
}

async function initManageBody(body) {
  const form = body.querySelector("#m-form");
  body.querySelector("#m-add").addEventListener("click", () => { form.hidden = false; });
  body.querySelector("#m-cancel").addEventListener("click", () => { form.hidden = true; });
  body.querySelector("#m-submit").addEventListener("click", async () => {
    const name = body.querySelector("#m-name").value.trim();
    const path = body.querySelector("#m-path").value.trim();
    if (!name || !path) return toast("请填写名称与路径", "error");
    try {
      await postJSON("/api/sources", { name, path });
      toast(`已登记数据源：${name}`);
      body.querySelector("#m-name").value = "";
      body.querySelector("#m-path").value = "";
      form.hidden = true;
      renderManageList(body);
      onChanged();
    } catch (e) {
      toast(`登记失败：${e.message}`, "error");
    }
  });
  renderManageList(body);
}

async function renderManageList(body) {
  const el = body.querySelector("#m-list");
  el.innerHTML = "";
  let sources;
  try {
    sources = await getJSON("/api/sources");
  } catch {
    el.innerHTML = '<div class="empty-hint">加载失败</div>';
    return;
  }
  if (!sources.length) {
    el.innerHTML = '<div class="empty-hint">（未登记数据源）</div>';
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
    del.onclick = async () => {
      if (!confirm(`移除数据源登记 ${s.name}？\n\n只删除登记项，不会动磁盘上的文件。`)) return;
      try {
        await delJSON(`/api/sources/${encodeURIComponent(s.name)}`);
        toast(`已移除登记：${s.name}`);
        renderManageList(body);
        onChanged();
      } catch (e) {
        toast(`移除失败：${e.message}`, "error");
      }
    };
    row.append(wrap, meta, del);
    el.appendChild(row);
  }
}

// ---------------------------------------------------------------------------
// 产物详情
// ---------------------------------------------------------------------------

export function openDerivedDetail(name) {
  openDrawer(`编码产物 · ${name}`, (body) => {
    body.innerHTML = '<div class="muted">加载中…</div>';
    loadDerivedDetail(body, name);
  });
}

async function loadDerivedDetail(body, name) {
  let detail, info;
  try {
    const [d1, list] = await Promise.all([
      getJSON(`/api/derived/${encodeURIComponent(name)}`),
      getJSON("/api/derived"),
    ]);
    detail = d1;
    info = list.find((d) => d.name === name) || {};
  } catch (e) {
    body.innerHTML = "";
    const err = document.createElement("div");
    err.className = "muted";
    err.textContent = `加载失败：${e.message}`;
    body.appendChild(err);
    return;
  }

  body.innerHTML = "";
  const grid = document.createElement("div");
  grid.className = "f-grid";
  body.appendChild(grid);

  // 摘要
  const sum = document.createElement("div");
  sum.className = "sub";
  const parts = [];
  parts.push(info.total ? `${info.count}/${info.total} 分片` : `${info.count || 0} 分片`);
  parts.push(`${fmtCount(info.tokens)} token`, fmtBytes(info.bytes), timeAgo(info.mtime));
  sum.textContent = parts.join(" · ");
  grid.appendChild(sum);

  // 分片表
  const box = document.createElement("div");
  box.className = "detail-box";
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
    const vals = [f.name,
                  (f.tokens != null ? f.tokens.toLocaleString() : "—"),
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
    ref.textContent = `潜在引用此产物的训练：${detail.references.join("、")}`;
    box.appendChild(ref);
  }
  grid.appendChild(box);

  // 操作
  const actions = document.createElement("div");
  actions.className = "row";
  grid.appendChild(actions);

  if (info.status === "running") {
    const stop = document.createElement("button");
    stop.className = "btn danger small";
    stop.textContent = "停止";
    stop.onclick = async () => {
      if (!confirm(`停止编码作业 ${name}？\n\n已完成的分片会保留，续编时自动跳过。`)) return;
      try {
        await postJSON("/api/activity/stop", { type: "encode", name });
        toast(`已停止：${name}`);
        closeDrawer();
        onChanged();
      } catch (e) {
        toast(`停止失败：${e.message}`, "error");
      }
    };
    actions.appendChild(stop);
  }

  const openBtn = document.createElement("button");
  openBtn.className = "btn small";
  openBtn.textContent = "打开文件夹";
  openBtn.onclick = async () => {
    try {
      await postJSON("/api/files/open", { domain: "derived", name });
    } catch (e) {
      toast(`打开失败：${e.message}`, "error");
    }
  };
  actions.appendChild(openBtn);

  const verifyBtn = document.createElement("button");
  verifyBtn.className = "btn small";
  verifyBtn.textContent = "校验";
  verifyBtn.onclick = async () => {
    verifyBtn.disabled = true;
    verifyBtn.textContent = "校验中…";
    try {
      const res = await postJSON(`/api/derived/${encodeURIComponent(name)}/verify`);
      renderVerifyResult(grid, box, res);
    } catch (e) {
      toast(`校验失败：${e.message}`, "error");
    } finally {
      verifyBtn.disabled = false;
      verifyBtn.textContent = "校验";
    }
  };
  actions.appendChild(verifyBtn);

  const del = document.createElement("button");
  del.className = "btn danger small";
  del.textContent = "删除";
  del.onclick = async () => {
    if (!confirm(`确认删除产物 ${name}？\n\n该目录将永久删除；可重新编码生成，但需要时间。`)) return;
    try {
      await delJSON(`/api/derived/${encodeURIComponent(name)}`);
      toast(`已删除：${name}`);
      closeDrawer();
      onChanged();
    } catch (e) {
      toast(`删除失败：${e.message}`, "error");
    }
  };
  actions.appendChild(del);
}

// ---------------------------------------------------------------------------
// 词表详情
// ---------------------------------------------------------------------------

export function openTokenizerDetail(name) {
  openDrawer("词表", (body) => {
    body.innerHTML = '<div class="muted">加载中…</div>';
    getJSON("/api/tokenizers").then((toks) => {
      body.innerHTML = "";
      if (!toks.length) {
        body.innerHTML = '<div class="empty-hint">（暂无词表）</div>';
        return;
      }
      const rows = document.createElement("div");
      rows.className = "rows";
      const ordered = name
        ? [...toks].sort((a, b) => (b.name === name) - (a.name === name))
        : toks;
      for (const t of ordered) {
        const row = document.createElement("div");
        row.className = "row-item";
        const wrap = document.createElement("span");
        wrap.className = "grow";
        const b = document.createElement("b");
        b.textContent = t.name;
        const p = document.createElement("div");
        p.className = "sub";
        p.textContent = t.error
          ? t.error
          : `vocab ${t.vocab_size} · ${t.n_merges} merges · 指纹 ${t.fingerprint}`;
        wrap.append(b, p);
        const meta = document.createElement("span");
        meta.className = "sub";
        meta.textContent = `${fmtBytes(t.bytes)} · ${timeAgo(t.mtime)}`;
        const openBtn = document.createElement("button");
        openBtn.className = "btn small";
        openBtn.textContent = "打开";
        openBtn.onclick = async () => {
          try {
            await postJSON("/api/files/open", { domain: "tokenizers", name: t.name });
          } catch (e) {
            toast(`打开失败：${e.message}`, "error");
          }
        };
        const delBtn = document.createElement("button");
        delBtn.className = "btn danger small";
        delBtn.textContent = "删除";
        delBtn.onclick = async () => {
          if (!confirm(`确认删除词表 ${t.name}？\n\n引用它的产物 / 训练将无法重编或采样；此操作不可恢复。`)) return;
          try {
            await delJSON(`/api/tokenizers/${encodeURIComponent(t.name)}`);
            toast(`已删除词表：${t.name}`);
            openTokenizerDetail();
          } catch (e) {
            toast(`删除失败：${e.message}`, "error");
          }
        };
        row.append(wrap, meta, openBtn, delBtn);
        rows.appendChild(row);
      }
      body.appendChild(rows);
    }).catch(() => {
      body.innerHTML = '<div class="empty-hint">加载失败</div>';
    });
  });
}

// ---------------------------------------------------------------------------
// 数据集详情（文件清单 / 目录导航 / 打开 / 删除文件）
// ---------------------------------------------------------------------------

export function openSourceDetail(name) {
  openDrawer(`数据集 · ${name}`, (body) => {
    loadSourceDetail(body, name, "");
  });
}

async function loadSourceDetail(body, name, rel) {
  body.innerHTML = '<div class="muted">加载中…</div>';
  let data;
  try {
    data = await getJSON(`/api/files?domain=sources&name=${encodeURIComponent(name)}`
      + `&path=${encodeURIComponent(rel || "")}`);
  } catch (e) {
    body.innerHTML = "";
    const err = document.createElement("div");
    err.className = "muted";
    err.textContent = `加载失败：${e.message}`;
    body.appendChild(err);
    return;
  }

  body.innerHTML = "";
  const grid = document.createElement("div");
  grid.className = "f-grid";
  body.appendChild(grid);

  // 路径与导航
  const nav = document.createElement("div");
  nav.className = "row";
  const up = document.createElement("button");
  up.className = "btn small";
  up.textContent = "← 上级";
  up.disabled = !rel;
  up.onclick = () => loadSourceDetail(body, name, relParent(rel));
  const pathEl = document.createElement("span");
  pathEl.className = "muted mono";
  pathEl.style.wordBreak = "break-all";
  pathEl.textContent = rel ? `${name}/${rel}` : `${name}/`;
  nav.append(up, pathEl);
  grid.appendChild(nav);

  // 条目表
  const box = document.createElement("div");
  box.className = "detail-box";
  const table = document.createElement("table");
  const thead = document.createElement("tr");
  for (const h of ["名称", "大小", "时间", ""]) {
    const th = document.createElement("th");
    th.textContent = h;
    thead.appendChild(th);
  }
  table.appendChild(thead);
  for (const e of data.entries) {
    const tr = document.createElement("tr");
    const tdName = document.createElement("td");
    const link = document.createElement("span");
    link.className = "mono";
    link.textContent = e.is_dir ? `${e.name}/` : e.name;
    if (e.is_dir) {
      link.style.cursor = "pointer";
      link.onclick = () => loadSourceDetail(body, name,
        rel ? `${rel}/${e.name}` : e.name);
    }
    tdName.appendChild(link);
    tr.appendChild(tdName);
    const tdSize = document.createElement("td");
    tdSize.textContent = e.is_dir ? "目录" : fmtBytes(e.size);
    tr.appendChild(tdSize);
    const tdTime = document.createElement("td");
    tdTime.textContent = timeAgo(e.mtime);
    tr.appendChild(tdTime);
    const tdOps = document.createElement("td");
    if (!e.is_dir) {
      const delBtn = document.createElement("button");
      delBtn.className = "btn danger small";
      delBtn.textContent = "删除";
      delBtn.onclick = async () => {
        const fileRel = rel ? `${rel}/${e.name}` : e.name;
        if (!confirm(`确认删除文件？\n\n${e.name}\n大小 ${fmtBytes(e.size)}；此操作不可恢复。`)) return;
        try {
          await postJSON("/api/files/delete",
            { domain: "sources", name, path: fileRel });
          toast(`已删除：${e.name}`);
          loadSourceDetail(body, name, rel);
        } catch (err2) {
          toast(`删除失败：${err2.message}`, "error");
        }
      };
      tdOps.appendChild(delBtn);
    }
    tr.appendChild(tdOps);
    table.appendChild(tr);
  }
  box.appendChild(table);
  const foot = document.createElement("div");
  foot.className = "sub";
  foot.style.marginTop = "6px";
  foot.textContent = `${data.file_count} 文件 · ${fmtBytes(data.total_size)}`;
  box.appendChild(foot);
  grid.appendChild(box);

  // 操作
  const actions = document.createElement("div");
  actions.className = "row";
  const openBtn = document.createElement("button");
  openBtn.className = "btn small";
  openBtn.textContent = "打开文件夹";
  openBtn.onclick = async () => {
    try {
      await postJSON("/api/files/open",
        { domain: "sources", name, path: rel || "" });
    } catch (e) {
      toast(`打开失败：${e.message}`, "error");
    }
  };
  actions.appendChild(openBtn);
  grid.appendChild(actions);
}

function relParent(rel) {
  const parts = (rel || "").split("/").filter(Boolean);
  parts.pop();
  return parts.join("/");
}

function renderVerifyResult(grid, box, res) {
  let block = grid.querySelector(".verify-block");
  if (!block) {
    block = document.createElement("div");
    block.className = "detail-box verify-block";
    grid.insertBefore(block, box.nextSibling);
  }
  block.innerHTML = "";
  const line = document.createElement("div");
  line.className = "sub";
  line.textContent = `校验：${res.ok_files}/${res.files} 文件可读 · `
    + `${Number(res.tokens).toLocaleString()} token · ${fmtBytes(res.bytes)}`
    + (res.issues && res.issues.length ? ` · ${res.issues.length} 个问题` : " · 无问题");
  block.appendChild(line);
  if (res.issues && res.issues.length) {
    const iss = document.createElement("div");
    iss.className = "sub";
    iss.style.color = "var(--red)";
    iss.textContent = res.issues.join("；");
    block.appendChild(iss);
  }
  if (res.decode_preview) {
    const pre = document.createElement("pre");
    pre.className = "mono";
    pre.textContent = `decode 抽样预览：\n${res.decode_preview}`;
    block.appendChild(pre);
  }
}

// ---------------------------------------------------------------------------
// 表单构建 / 填充 / 定位（全表单化）
// ---------------------------------------------------------------------------

function fieldId(spec) {
  return "d-f-" + spec.path.replaceAll(".", "-");
}

function buildForm(body) {
  const form = body.querySelector("#d-form");
  form.innerHTML = "";
  let section = null;
  let rowsEl = null;
  for (const spec of FIELD_SPECS) {
    if (spec.section !== section) {
      section = spec.section;
      const h = document.createElement("h4");
      h.className = "form-section";
      h.textContent = section;
      form.appendChild(h);
      rowsEl = document.createElement("div");
      rowsEl.className = "form-rows";
      form.appendChild(rowsEl);
    }
    const label = document.createElement("label");
    if (spec.span === 2) label.className = "span2";
    label.append(document.createTextNode(spec.label + " "));
    let el;
    if (spec.type === "select") {
      el = document.createElement("select");
      for (const o of spec.options) {
        const op = document.createElement("option");
        op.value = o;
        op.textContent = o;
        el.appendChild(op);
      }
    } else if (spec.type === "lines") {
      el = document.createElement("textarea");
      el.className = "prompts";
      el.spellcheck = false;
    } else if (spec.type === "int" || spec.type === "float" || spec.type === "int-or-null") {
      el = document.createElement("input");
      el.type = "number";
      if (spec.type === "float") el.step = "any";
      if (spec.min != null) el.min = spec.min;
      if (spec.max != null) el.max = spec.max;
    } else {
      el = document.createElement("input");
      el.type = "text";
    }
    el.id = fieldId(spec);
    label.appendChild(el);
    rowsEl.appendChild(label);
  }
}

function fillForm(body, intent) {
  for (const spec of FIELD_SPECS) {
    const el = body.querySelector(`#${fieldId(spec)}`);
    if (!el) continue;
    const v = getPath(intent, spec.path);
    if (v === undefined || v === null) el.value = "";
    else if (spec.type === "lines") el.value = (Array.isArray(v) ? v : [v]).join("\n");
    else el.value = String(v);
  }
}

function setPath(obj, path, value) {
  const parts = path.split(".");
  let cur = obj;
  for (let i = 0; i < parts.length - 1; i++) {
    if (typeof cur[parts[i]] !== "object" || cur[parts[i]] === null) cur[parts[i]] = {};
    cur = cur[parts[i]];
  }
  cur[parts[parts.length - 1]] = value;
}

function getPath(obj, path) {
  let cur = obj;
  for (const p of path.split(".")) {
    if (cur == null || typeof cur !== "object") return undefined;
    cur = cur[p];
  }
  return cur;
}

function updateJsonPreview(body) {
  const pre = body.querySelector("#d-json");
  if (!pre) return;
  try {
    pre.textContent = JSON.stringify(readForm(body), null, 2);
    pre.classList.remove("err");
  } catch (e) {
    pre.textContent = `（表单未就绪：${e.message}）`;
    pre.classList.add("err");
  }
}

function clearFieldErrors(body) {
  for (const el of body.querySelectorAll(".field-err")) el.classList.remove("field-err");
}

function highlightFieldError(body, msg) {
  clearFieldErrors(body);
  const found = [];
  for (const spec of FIELD_SPECS) {
    const seg = spec.path.split(".")[0];
    const leaf = spec.path.split(".").pop();
    const hit = msg.includes(spec.path)
      || (msg.startsWith(`${seg}:`) && msg.includes(leaf));
    if (hit) found.push(spec);
  }
  if (!found.length) return;
  for (const spec of found) {
    const el = body.querySelector(`#${fieldId(spec)}`);
    if (el) el.classList.add("field-err");
  }
  const first = body.querySelector(`#${fieldId(found[0])}`);
  if (first && first.scrollIntoView) first.scrollIntoView({ block: "center" });
}
