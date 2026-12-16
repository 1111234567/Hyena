// 发起编码抽屉（默认优先最新就绪词表、动态逻辑核数提示、2 列 Grid、防串与防丢草稿）。
import { getJSON, postJSON } from "./api.js";
import {
  openDrawer, closeDrawer, getDrawerToken, setDrawerDirty, toast,
} from "./ui.js";
import * as space from "./space.js";

function fmtVocabK(v) {
  if (!v) return "";
  if (v % 1024 === 0 && v >= 1024) return `${v / 1024}k`;
  if (v >= 1000) return `${(v / 1000).toFixed(1)}k`;
  return String(v);
}

export function openEncodeDrawer() {
  const cpuCores = space.getDomain("monitor")?.cpu?.cores;
  const hasCores = Number.isInteger(cpuCores) && cpuCores > 0;
  const pinHint = hasCores
    ? `逐核绑定（--pin，建议并行数 = 逻辑核数 ${cpuCores}）`
    : "逐核绑定（--pin，建议并行数 = 本机逻辑核数）";
  const defaultWorkers = hasCores ? Math.min(8, cpuCores) : 8;

  openDrawer("发起编码", (body) => {
    const token = getDrawerToken();
    const isAlive = () => token === getDrawerToken();

    body.innerHTML = `
      <div class="f-grid">
        <h4 class="form-section">输入资产</h4>
        <div class="form-rows">
          <label>
            <span>数据源</span>
            <select id="e-source"></select>
          </label>
          <label>
            <span>词表（优先最新就绪）</span>
            <select id="e-tokenizer"></select>
          </label>
        </div>

        <h4 class="form-section">并行与分片设置</h4>
        <div class="form-rows">
          <label>
            <span>范围上限（分片数）</span>
            <input id="e-limit" type="number" min="1" placeholder="留空 = 全部分片">
          </label>
          <label>
            <span>并行工作进程数</span>
            <input id="e-workers" type="number" min="1" value="${defaultWorkers}">
          </label>
          <label>
            <span>单段字符长</span>
            <input id="e-seg" type="number" min="100000" placeholder="默认 2500 万">
          </label>
          <label>
            <span>输出产物名</span>
            <input id="e-out" type="text" placeholder="留空 = 源名-词表指纹">
          </label>
        </div>

        <h4 class="form-section">高级选项</h4>
        <div class="form-rows">
          <label class="chk span2"><input id="e-pin" type="checkbox"><span>${pinHint}</span></label>
          <label class="chk span2"><input id="e-overwrite" type="checkbox"><span>覆盖已有分片（--overwrite，已存在分片将重算）</span></label>
        </div>

        <div id="e-form-error" class="form-error" hidden></div>

        <div class="drawer-footer">
          <button type="button" id="e-cancel" class="btn">取消</button>
          <span class="grow"></span>
          <button type="button" id="e-submit" class="btn primary">启动编码</button>
        </div>
      </div>`;

    void fillEncodeBody(body, { token, isAlive });
  }, { size: "default" });
}

async function fillEncodeBody(body, { token, isAlive }) {
  const sSel = body.querySelector("#e-source");
  const tSel = body.querySelector("#e-tokenizer");
  const limitEl = body.querySelector("#e-limit");
  const workersEl = body.querySelector("#e-workers");
  const segEl = body.querySelector("#e-seg");
  const outEl = body.querySelector("#e-out");
  const pinEl = body.querySelector("#e-pin");
  const overwriteEl = body.querySelector("#e-overwrite");
  const errEl = body.querySelector("#e-form-error");
  const submitBtn = body.querySelector("#e-submit");
  const cancelBtn = body.querySelector("#e-cancel");

  let submitting = false;

  const markDirty = () => {
    if (isAlive()) setDrawerDirty(token, true);
  };
  const clearError = () => {
    errEl.hidden = true;
    errEl.textContent = "";
    for (const el of body.querySelectorAll(".field-invalid")) {
      el.classList.remove("field-invalid");
    }
  };
  const showError = (msg, fieldEl) => {
    errEl.textContent = msg;
    errEl.hidden = false;
    if (fieldEl) {
      fieldEl.classList.add("field-invalid");
      if (fieldEl.focus) fieldEl.focus({ preventScroll: true });
    }
  };

  const populateSelects = (sources, toks) => {
    const prevS = sSel.value;
    const prevT = tSel.value;

    sSel.innerHTML = "";
    const validSources = (sources || []).filter((s) => s && s.name);
    if (!validSources.length) {
      const o = document.createElement("option");
      o.value = "";
      o.textContent = "（暂无已登记数据源）";
      sSel.appendChild(o);
    } else {
      for (const s of validSources) {
        const o = document.createElement("option");
        o.value = s.name;
        o.textContent = s.exists === false ? `${s.name}（路径不存在）` : s.name;
        sSel.appendChild(o);
      }
      if (prevS && validSources.some((s) => s.name === prevS)) sSel.value = prevS;
    }

    // 就绪词表按 mtime 倒序排列（最新就绪优先，如 superbpe-64k；同时间 SuperBPE 优先）
    const readyToks = (toks || [])
      .filter((t) => t && t.name && t.status !== "running" && !t.error)
      .sort((a, b) => {
        const dm = (Number(b.mtime) || 0) - (Number(a.mtime) || 0);
        if (dm !== 0) return dm;
        return Number(Boolean(b.is_superbpe)) - Number(Boolean(a.is_superbpe));
      });

    tSel.innerHTML = "";
    if (!readyToks.length) {
      const o = document.createElement("option");
      o.value = "";
      o.textContent = "（暂无已就绪词表）";
      tSel.appendChild(o);
    } else {
      for (const t of readyToks) {
        const o = document.createElement("option");
        o.value = t.name;
        const tag = t.is_superbpe ? "SuperBPE" : "BPE";
        const sz = t.vocab_size ? ` ${fmtVocabK(t.vocab_size)}` : "";
        o.textContent = `${t.name} (${tag}${sz})`;
        tSel.appendChild(o);
      }
      if (prevT && readyToks.some((t) => t.name === prevT)) {
        tSel.value = prevT;
      } else {
        tSel.value = readyToks[0].name;
      }
    }
  };

  // 先用 space 缓存瞬时渲染，再向后端核对最新列表
  const ov = space.getDomain("overview");
  if (ov) populateSelects(ov.sources || [], ov.tokenizers || []);

  try {
    const [sources, toks] = await Promise.all([
      getJSON("/api/sources"), getJSON("/api/tokenizers"),
    ]);
    if (!isAlive()) return;
    populateSelects(sources, toks);
  } catch { /* 保留缓存或空列表，提交时提示 */ }

  for (const el of [sSel, tSel, limitEl, workersEl, segEl, outEl, pinEl, overwriteEl]) {
    el.addEventListener("input", () => { clearError(); markDirty(); });
    el.addEventListener("change", () => { clearError(); markDirty(); });
  }

  cancelBtn.addEventListener("click", () => closeDrawer());

  submitBtn.addEventListener("click", async () => {
    if (submitting) return;
    clearError();

    const payload = {
      source: sSel.value,
      tokenizer: tSel.value,
    };
    if (!payload.source) return showError("请选择数据源（若为空请先登记新数据）", sSel);
    if (!payload.tokenizer) return showError("请选择已就绪词表", tSel);

    const limitRaw = limitEl.value.trim();
    if (limitRaw !== "") {
      const limit = Number(limitRaw);
      if (!Number.isInteger(limit) || limit < 1) {
        return showError("范围上限必须是 >= 1 的整数", limitEl);
      }
      payload.limit = limit;
    }

    const workersRaw = workersEl.value.trim();
    if (workersRaw !== "") {
      const workers = Number(workersRaw);
      if (!Number.isInteger(workers) || workers < 1) {
        return showError("并行工作进程数必须是 >= 1 的整数", workersEl);
      }
      payload.workers = workers;
    }

    const segRaw = segEl.value.trim();
    if (segRaw !== "") {
      const seg = Number(segRaw);
      if (!Number.isInteger(seg) || seg < 100000) {
        return showError("单段字符长必须是 >= 100,000 的整数", segEl);
      }
      payload.segment_chars = seg;
    }

    if (pinEl.checked) payload.pin = true;
    if (overwriteEl.checked) payload.overwrite = true;
    const out = outEl.value.trim();
    if (out) payload.out = out;

    submitting = true;
    submitBtn.disabled = true;
    submitBtn.textContent = "启动中…";
    try {
      const res = await postJSON("/api/encode", payload);
      if (!isAlive()) return;
      toast(`已启动编码作业：${res.out}`);
      closeDrawer(true);
    } catch (e) {
      if (!isAlive()) return;
      showError(`启动失败：${e.message}`);
      toast(`启动失败：${e.message}`, "error");
    } finally {
      submitting = false;
      if (isAlive()) {
        submitBtn.disabled = false;
        submitBtn.textContent = "启动编码";
      }
    }
  });
}
