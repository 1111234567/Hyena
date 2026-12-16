// 训练新词表抽屉（64k SuperBPE / 32k BPE 预设、手改自动消高亮、重名内联警告、多数据源/子桶勾选）。
import { getJSON, postJSON } from "./api.js";
import {
  openDrawer, closeDrawer, getDrawerToken, setDrawerDirty,
  toast, fmtBytes, fmtCount,
} from "./ui.js";
import * as space from "./space.js";

const TOK_PRESETS = {
  superbpe64k: {
    name: "superbpe-64k",
    vocab_size: 65536,
    superbpe_transition: 57344,
    num_special: 256,
    max_chars: 80000000,
  },
  bpe32k: {
    name: "bpe-32k-v2",
    vocab_size: 32768,
    superbpe_transition: 0,
    num_special: 1,
    max_chars: 50000000,
  },
};

const INVALID_NAME_RE = /[\\/:*?"<>|]/;

function joinPath(base, child) {
  if (!base) return child;
  const sep = base.includes("\\") ? "\\" : "/";
  return base.replace(/[\\/]+$/, "") + sep + child;
}

function isNonTextBucket(name) {
  const low = String(name || "").toLowerCase();
  return low.startsWith("audio_") || low.startsWith("video_") || low.startsWith("vision_");
}

function suggestUniqueName(baseName, existingSet) {
  const stem = baseName.replace(/-v\d+$/i, "");
  for (let i = 2; i < 100; i++) {
    const cand = `${stem}-v${i}`;
    if (!existingSet.has(cand)) return cand;
  }
  return `${stem}-${Date.now().toString(36).slice(-4)}`;
}

export function openTokTrainDrawer() {
  openDrawer("训练新词表", (body) => {
    const token = getDrawerToken();
    const isAlive = () => token === getDrawerToken();

    body.innerHTML = `
      <div class="f-grid">
        <div class="tok-preset-bar">
          <button type="button" id="t-preset-superbpe" class="btn small primary tok-preset-btn active">
            64k SuperBPE（Loop-Omni-∞ 推荐：V=65536 / t=57344 / 256 控槽）
          </button>
          <button type="button" id="t-preset-bpe32k" class="btn small tok-preset-btn">
            32k 经典 BPE（V=32768 / t=0 / 1 控槽）
          </button>
        </div>

        <h4 class="form-section">词表参数</h4>
        <div class="form-rows">
          <label class="span2">
            <span>词表名（目录名，不支持覆盖已有词表）</span>
            <input id="t-name" type="text" value="superbpe-64k" autocomplete="off">
          </label>
          <label>
            <span>词表大小 (512 ~ 65536)</span>
            <input id="t-vocab" type="number" min="512" max="65536" value="65536">
          </label>
          <label>
            <span>跨词切换点 t（0 = 经典 BPE）</span>
            <input id="t-transition" type="number" min="0" max="65535" value="57344">
          </label>
          <label>
            <span>控制词槽 (1 ~ 1024)</span>
            <input id="t-special" type="number" min="1" max="1024" value="256">
          </label>
          <label>
            <span>字符上限（最高 2 亿）</span>
            <input id="t-maxchars" type="number" min="1" max="200000000" value="80000000" placeholder="留空则不限">
          </label>
        </div>

        <div class="row tok-quick-chars">
          <span class="sub">快捷字符上限：</span>
          <button type="button" class="btn small" data-mc="50000000">50M</button>
          <button type="button" class="btn small" data-mc="80000000">80M</button>
          <button type="button" class="btn small" data-mc="100000000">100M</button>
          <button type="button" class="btn small" data-mc="200000000">200M</button>
        </div>

        <div id="t-name-warn" class="warn-box" hidden></div>
        <div id="t-formula" class="tok-formula mono tabular"></div>
        <div id="t-form-error" class="form-error" hidden></div>

        <h4 class="form-section">训练语料</h4>
        <div class="tok-src-section">
          <div class="tok-src-head">
            <span>选择已登记数据源或子桶（可多选）</span>
            <span id="t-corpus-count" class="chip">已选 0 项</span>
          </div>
          <div id="t-source-list" class="tok-src-list">
            <div class="drawer-loading">加载已登记数据源中…</div>
          </div>
        </div>

        <label class="gen-label">
          <span>额外 / 手动语料路径（可选，每行一个目录或文件；支持 .parquet / .jsonl.gz / .jsonl / .txt）</span>
          <textarea id="t-corpus" rows="2" spellcheck="false"
            placeholder="例如：F:\\数据集\\loop_omni_corpus\\raw\\zh_finepdfs（留空则仅使用上方勾选）"></textarea>
        </label>

        <div class="sub">
          词表训练为单次长跑，不支持续算；训练期间可在顶部活跃条与词表卡片实时查看阶段、合并速率与 ETA。
        </div>

        <div class="drawer-footer">
          <button type="button" id="t-cancel" class="btn">取消</button>
          <span class="grow"></span>
          <button type="button" id="t-submit" class="btn primary">启动词表训练</button>
        </div>
      </div>`;

    void initTokTrainBody(body, { token, isAlive });
  }, { size: "default" });
}

async function initTokTrainBody(body, { token, isAlive }) {
  const nameEl = body.querySelector("#t-name");
  const vocabEl = body.querySelector("#t-vocab");
  const transEl = body.querySelector("#t-transition");
  const specEl = body.querySelector("#t-special");
  const mcEl = body.querySelector("#t-maxchars");
  const corpusEl = body.querySelector("#t-corpus");
  const formulaEl = body.querySelector("#t-formula");
  const nameWarnEl = body.querySelector("#t-name-warn");
  const formErrEl = body.querySelector("#t-form-error");
  const srcListEl = body.querySelector("#t-source-list");
  const countEl = body.querySelector("#t-corpus-count");
  const btnSuper = body.querySelector("#t-preset-superbpe");
  const btnClassic = body.querySelector("#t-preset-bpe32k");
  const submitBtn = body.querySelector("#t-submit");
  const cancelBtn = body.querySelector("#t-cancel");

  let submitting = false;
  const existingNames = new Set(
    (space.getDomain("overview")?.tokenizers || []).map((t) => t.name).filter(Boolean),
  );

  const markDirty = (dirty = true) => {
    if (isAlive()) setDrawerDirty(token, dirty);
  };

  const clearError = () => {
    formErrEl.hidden = true;
    formErrEl.textContent = "";
    for (const el of body.querySelectorAll(".field-invalid")) {
      if (el !== nameEl) el.classList.remove("field-invalid");
    }
  };

  const showError = (msg, fieldEl) => {
    formErrEl.textContent = msg;
    formErrEl.hidden = false;
    if (fieldEl) {
      fieldEl.classList.add("field-invalid");
      if (fieldEl.scrollIntoView) fieldEl.scrollIntoView({ behavior: "smooth", block: "center" });
      if (fieldEl.focus) fieldEl.focus({ preventScroll: true });
    }
  };

  const checkNameConflict = () => {
    const nm = nameEl.value.trim();
    nameWarnEl.textContent = "";
    if (!nm) {
      nameWarnEl.hidden = true;
      nameEl.classList.remove("field-invalid");
      return false;
    }
    if (nm === "." || nm === ".." || INVALID_NAME_RE.test(nm)) {
      nameEl.classList.add("field-invalid");
      nameWarnEl.className = "form-error";
      nameWarnEl.textContent = "词表名包含非法路径字符（不能为 . / .. 或含 \\ / : * ? \" < > |）";
      nameWarnEl.hidden = false;
      return true;
    }
    if (existingNames.has(nm)) {
      nameEl.classList.add("field-invalid");
      nameWarnEl.className = "warn-box";
      const suggested = suggestUniqueName(nm, existingNames);
      const text = document.createElement("span");
      text.textContent = `词表「${nm}」已存在——词表训练不支持覆盖或续算，请改用新名称。 `;
      const useBtn = document.createElement("button");
      useBtn.type = "button";
      useBtn.className = "btn small";
      useBtn.textContent = `改用 ${suggested}`;
      useBtn.onclick = () => {
        nameEl.value = suggested;
        markDirty(true);
        checkNameConflict();
      };
      nameWarnEl.append(text, useBtn);
      nameWarnEl.hidden = false;
      return true;
    }
    nameEl.classList.remove("field-invalid");
    nameWarnEl.hidden = true;
    return false;
  };

  const syncPresetHighlight = () => {
    const v = Number(vocabEl.value.trim());
    const t = Number(transEl.value.trim());
    const s = Number(specEl.value.trim());
    const mc = Number(mcEl.value.trim());
    const matchKey = (p) =>
      v === p.vocab_size && t === p.superbpe_transition && s === p.num_special && mc === p.max_chars;

    const isSuper = matchKey(TOK_PRESETS.superbpe64k);
    const isClassic = matchKey(TOK_PRESETS.bpe32k);
    btnSuper.classList.toggle("active", isSuper);
    btnSuper.classList.toggle("primary", isSuper);
    btnClassic.classList.toggle("active", isClassic);
    btnClassic.classList.toggle("primary", isClassic);
  };

  const applyPreset = (key) => {
    const p = TOK_PRESETS[key];
    if (!p) return;
    nameEl.value = p.name;
    vocabEl.value = String(p.vocab_size);
    transEl.value = String(p.superbpe_transition);
    specEl.value = String(p.num_special);
    mcEl.value = String(p.max_chars);
    syncPresetHighlight();
    updateFormula();
    checkNameConflict();
    clearError();
    markDirty(true);
  };

  const updateFormula = () => {
    const v = Number(vocabEl.value || 0);
    const t = Number(transEl.value || 0);
    const s = Number(specEl.value || 1);
    const bos = v - s;
    formulaEl.classList.remove("err");
    if (!Number.isInteger(v) || v < 512 || v > 65536) {
      formulaEl.textContent = "词表大小需为 512 ~ 65536 的整数";
      formulaEl.classList.add("err");
      return;
    }
    if (!Number.isInteger(s) || s < 1 || s >= v - 256) {
      formulaEl.textContent = "控制词槽数量不合法";
      formulaEl.classList.add("err");
      return;
    }
    if (t > 0) {
      if (t <= 256 || t >= bos) {
        formulaEl.textContent = `跨词切换点 t 需满足 256 < t < ${bos}（或填 0 表示经典 BPE）`;
        formulaEl.classList.add("err");
        return;
      }
      const s1 = t - 256;
      const s2 = bos - t;
      formulaEl.textContent = `SuperBPE v2：256 字节 + Stage1 ${s1.toLocaleString()} + Stage2 ${s2.toLocaleString()} + ${s} 控制槽 = ${v.toLocaleString()}（BOS #${bos}）`;
    } else {
      const m = bos - 256;
      formulaEl.textContent = `经典 BPE：256 字节 + ${m.toLocaleString()} 次合并 + ${s} 控制槽 = ${v.toLocaleString()}（BOS #${bos}）`;
    }
  };

  const collectPaths = () => {
    const out = [];
    const seen = new Set();
    const push = (p) => {
      const trimmed = String(p || "").trim();
      if (!trimmed || seen.has(trimmed)) return;
      seen.add(trimmed);
      out.push(trimmed);
    };
    for (const cb of srcListEl.querySelectorAll("input[type='checkbox']:checked")) {
      push(cb.dataset.path);
    }
    for (const ln of corpusEl.value.split("\n")) {
      push(ln);
    }
    return out;
  };

  const updateCount = () => {
    const n = collectPaths().length;
    countEl.textContent = `已选 ${n} 项`;
    countEl.className = n > 0 ? "chip chip-cyan" : "chip";
  };

  btnSuper.addEventListener("click", () => applyPreset("superbpe64k"));
  btnClassic.addEventListener("click", () => applyPreset("bpe32k"));
  cancelBtn.addEventListener("click", () => closeDrawer());

  for (const b of body.querySelectorAll(".tok-quick-chars button[data-mc]")) {
    b.addEventListener("click", () => {
      mcEl.value = b.dataset.mc;
      syncPresetHighlight();
      clearError();
      markDirty(true);
    });
  }

  nameEl.addEventListener("input", () => {
    checkNameConflict();
    clearError();
    markDirty(true);
  });

  for (const el of [vocabEl, transEl, specEl, mcEl]) {
    el.addEventListener("input", () => {
      syncPresetHighlight();
      updateFormula();
      clearError();
      markDirty(true);
    });
  }

  corpusEl.addEventListener("input", () => {
    updateCount();
    clearError();
    markDirty(true);
  });

  syncPresetHighlight();
  updateFormula();
  checkNameConflict();

  // 并行刷新最新词表列表（检测重名）与数据源列表
  const cachedSources = space.getDomain("overview")?.sources;
  const [toksRes, sourcesRes] = await Promise.all([
    getJSON("/api/tokenizers").catch(() => null),
    Array.isArray(cachedSources)
      ? Promise.resolve(cachedSources)
      : getJSON("/api/sources").catch(() => null),
  ]);
  if (!isAlive()) return;

  if (Array.isArray(toksRes)) {
    existingNames.clear();
    for (const t of toksRes) {
      if (t && t.name) existingNames.add(t.name);
    }
    checkNameConflict();
  }

  renderSourceCheckboxes(srcListEl, sourcesRes, () => {
    updateCount();
    clearError();
    markDirty(true);
  });
  updateCount();

  submitBtn.addEventListener("click", async () => {
    if (submitting) return;
    clearError();
    const name = nameEl.value.trim();
    const paths = collectPaths();
    const vocab = Number(vocabEl.value.trim() || "32768");
    const transition = Number(transEl.value.trim() || "0");
    const numSpecial = Number(specEl.value.trim() || "1");
    const mcRaw = mcEl.value.trim();
    const maxChars = mcRaw ? Number(mcRaw) : null;

    if (!name) return showError("请填写词表名", nameEl);
    if (checkNameConflict()) {
      nameEl.scrollIntoView({ behavior: "smooth", block: "center" });
      return toast(`词表名「${name}」不可用，请更换新名称`, "error");
    }
    if (!paths.length) return showError("请至少勾选一个数据源 / 子桶，或在下方填写语料路径", corpusEl);
    if (!Number.isInteger(vocab) || vocab < 512 || vocab > 65536) {
      return showError("词表大小必须是 512 ~ 65536 的整数", vocabEl);
    }
    if (!Number.isInteger(transition) || transition < 0) {
      return showError("跨词切换点必须是非负整数", transEl);
    }
    if (transition > 0 && (transition <= 256 || transition >= vocab - numSpecial)) {
      return showError(`跨词切换点 t 需满足 256 < t < ${vocab - numSpecial}`, transEl);
    }
    if (!Number.isInteger(numSpecial) || numSpecial < 1 || numSpecial >= vocab - 256) {
      return showError("控制词槽数不合法", specEl);
    }
    if (maxChars !== null && (!Number.isInteger(maxChars) || maxChars < 1 || maxChars > 200000000)) {
      return showError("最多使用字符数需为 1 ~ 200,000,000 的整数", mcEl);
    }

    const payload = {
      name,
      corpus: paths.length === 1 ? paths[0] : paths,
      vocab_size: vocab,
      superbpe_transition: transition,
      num_special: numSpecial,
    };
    if (maxChars !== null) payload.max_chars = maxChars;

    submitting = true;
    submitBtn.disabled = true;
    submitBtn.textContent = "启动中…";
    try {
      const res = await postJSON("/api/tok_train", payload);
      if (!isAlive()) return;
      toast(`已启动词表训练：${res.name}`);
      closeDrawer(true);
    } catch (e) {
      if (!isAlive()) return;
      showError(`启动失败：${e.message}`);
      toast(`启动失败：${e.message}`, "error");
    } finally {
      submitting = false;
      if (isAlive()) {
        submitBtn.disabled = false;
        submitBtn.textContent = "启动词表训练";
      }
    }
  });
}

function renderSourceCheckboxes(srcListEl, sources, onSelectionChange) {
  srcListEl.innerHTML = "";
  if (sources === null) {
    srcListEl.innerHTML = '<div class="sub">数据源列表加载失败，请在下方手动输入语料路径。</div>';
    return;
  }
  const valid = (sources || []).filter((s) => s.exists !== false);
  if (!valid.length) {
    srcListEl.innerHTML = '<div class="sub">（暂无可用数据源，可在下方手动填入路径）</div>';
    return;
  }

  for (const s of valid) {
    const item = document.createElement("div");
    item.className = "tok-src-item";

    const headRow = document.createElement("label");
    headRow.className = "tok-src-row";
    const parentCb = document.createElement("input");
    parentCb.type = "checkbox";
    parentCb.className = "tok-src-parent";
    parentCb.dataset.path = s.path;
    const nameSpan = document.createElement("b");
    nameSpan.textContent = s.name;
    const infoSpan = document.createElement("span");
    infoSpan.className = "sub tabular";
    const bCount = Array.isArray(s.buckets) && s.buckets.length ? ` · ${s.buckets.length} 桶` : "";
    infoSpan.textContent = `${fmtCount(s.n_files)} 文件 · ${fmtBytes(s.total_bytes)}${bCount}`;
    headRow.append(parentCb, nameSpan, infoSpan);
    item.appendChild(headRow);

    const buckets = Array.isArray(s.buckets) ? s.buckets : [];
    if (buckets.length) {
      const det = document.createElement("details");
      det.className = "tok-bucket-fold";
      const sum = document.createElement("summary");
      sum.textContent = `按子桶精细勾选（${buckets.length} 个子桶）`;
      det.appendChild(sum);

      const quickRow = document.createElement("div");
      quickRow.className = "tok-bucket-actions";
      const selTextBtn = document.createElement("button");
      selTextBtn.type = "button";
      selTextBtn.className = "btn small";
      selTextBtn.textContent = "全选文本桶（跳过音视频）";
      const clearBtn = document.createElement("button");
      clearBtn.type = "button";
      clearBtn.className = "btn small";
      clearBtn.textContent = "清空子桶";
      quickRow.append(selTextBtn, clearBtn);
      det.appendChild(quickRow);

      const bGrid = document.createElement("div");
      bGrid.className = "tok-bucket-grid";
      const childCbs = [];
      for (const b of buckets) {
        const bl = document.createElement("label");
        bl.className = "tok-bucket-item";
        const cb = document.createElement("input");
        cb.type = "checkbox";
        cb.dataset.path = joinPath(s.path, b.name);
        cb.dataset.bucketName = b.name;
        cb.addEventListener("change", () => {
          if (cb.checked) parentCb.checked = false;
          onSelectionChange();
        });
        childCbs.push(cb);
        const bn = document.createElement("span");
        bn.className = "mono";
        bn.textContent = b.name;
        const bs = document.createElement("span");
        bs.className = "sub tabular";
        bs.textContent = fmtBytes(b.bytes);
        bl.append(cb, bn, bs);
        bGrid.appendChild(bl);
      }

      parentCb.addEventListener("change", () => {
        if (parentCb.checked) {
          for (const c of childCbs) c.checked = false;
        }
        onSelectionChange();
      });
      selTextBtn.addEventListener("click", () => {
        parentCb.checked = false;
        for (const c of childCbs) {
          c.checked = !isNonTextBucket(c.dataset.bucketName);
        }
        onSelectionChange();
      });
      clearBtn.addEventListener("click", () => {
        for (const c of childCbs) c.checked = false;
        onSelectionChange();
      });

      det.appendChild(bGrid);
      item.appendChild(det);
    } else {
      parentCb.addEventListener("change", onSelectionChange);
    }

    srcListEl.appendChild(item);
  }
}
