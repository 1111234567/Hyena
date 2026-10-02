// 新建训练视图：模板载入 / 编辑 / 校验预览 / 保存 / 启动。
import { getJSON, postJSON, putJSON } from "./api.js";
import { $, toast } from "./ui.js";

const BLANK_TEMPLATE = {
  name: "my-exp",
  model: { depth: 4, sequence_len: 512, aspect_ratio: 64, head_dim: 128, n_kv_heads: null },
  data: { kind: "byte", corpus: "assets/toy-corpus.txt", val_fraction: 0.05 },
  train: {
    total_tokens: 8388608, batch_tokens: 8192, micro_batch_size: 8, lr: 0.003,
    warmup_steps: 20, warmdown_ratio: 0.5, final_lr_frac: 0.05, grad_clip: 1.0,
    weight_decay: 0.1, log_every: 20, seed: 0,
  },
  eval: {
    eval_every: 100, eval_batches: 5, sample_every: 200,
    sample_prompts: ["The sun ", "Once upon a time", "小猫"],
  },
  checkpoint: { save_every: -1 },
};

let opts = { onStarted: () => {} };
let busy = false;

export function initNewView(options) {
  opts = { ...opts, ...options };
  $("new-intent").value = JSON.stringify(BLANK_TEMPLATE, null, 2);
  $("new-template").addEventListener("change", (e) => loadTemplate(e.target.value));
  $("btn-derive").addEventListener("click", derivePreview);
  $("btn-save").addEventListener("click", () => saveConfig(false));
  $("btn-save-start").addEventListener("click", () => saveConfig(true));
  $("btn-start-direct").addEventListener("click", startDirect);
}

export async function enterNewView() {
  try {
    const configs = await getJSON("/api/configs");
    const sel = $("new-template");
    const prev = sel.value;
    sel.innerHTML = "";
    const blank = document.createElement("option");
    blank.value = "";
    blank.textContent = "（空白模板）";
    sel.appendChild(blank);
    for (const c of configs) {
      const o = document.createElement("option");
      o.value = c.name;
      o.textContent = c.name;
      sel.appendChild(o);
    }
    if (prev && configs.some((c) => c.name === prev)) sel.value = prev;
  } catch { /* 服务未就绪时仍可编辑 */ }
}

// ---------------------------------------------------------------------------
// 输入读取
// ---------------------------------------------------------------------------

async function loadTemplate(name) {
  const ta = $("new-intent");
  if (!name) {
    ta.value = JSON.stringify(BLANK_TEMPLATE, null, 2);
    return;
  }
  try {
    ta.value = JSON.stringify(await getJSON(`/api/configs/${encodeURIComponent(name)}`), null, 2);
  } catch (e) {
    toast(`载入失败：${e.message}`, "error");
  }
}

function readIntent() {
  let obj;
  try {
    obj = JSON.parse($("new-intent").value);
  } catch (e) {
    throw new Error(`JSON 解析失败：${e.message}`);
  }
  if (typeof obj !== "object" || obj === null || Array.isArray(obj)) {
    throw new Error("意图必须是 JSON 对象");
  }
  return obj;
}

function startOptions() {
  const device = $("new-device").value;
  const raw = $("new-max-steps").value.trim();
  const maxSteps = raw === "" ? null : Number(raw);
  if (maxSteps !== null && (!Number.isInteger(maxSteps) || maxSteps < 1)) {
    throw new Error("冒烟步数必须是 >= 1 的整数");
  }
  return { device, max_steps: maxSteps };
}

function showDeriveError(msg) {
  const out = $("derive-output");
  out.textContent = msg;
  out.classList.add("err");
}

// ---------------------------------------------------------------------------
// 动作
// ---------------------------------------------------------------------------

async function derivePreview() {
  let intent;
  try { intent = readIntent(); } catch (e) { return showDeriveError(e.message); }
  const out = $("derive-output");
  out.textContent = "校验中…";
  out.classList.remove("err");
  try {
    const res = await postJSON("/api/configs/derive", intent);
    out.textContent = JSON.stringify(res.derived, null, 2);
  } catch (e) {
    showDeriveError(e.message);
  }
}

async function saveConfig(start) {
  if (busy) return;
  let intent, options;
  try {
    intent = readIntent();
    if (start) options = startOptions();
  } catch (e) { return toast(e.message, "error"); }
  if (!intent.name || typeof intent.name !== "string") {
    return toast("意图必须包含 name 字段", "error");
  }
  busy = true;
  try {
    await putJSON(`/api/configs/${encodeURIComponent(intent.name)}`, intent);
    toast(`已保存：configs/${intent.name}.json`);
    if (start) {
      const res = await postJSON("/api/jobs", {
        config: intent.name, device: options.device, max_steps: options.max_steps,
      });
      toast(`已启动：${res.run}`);
      opts.onStarted(res.run);
    }
  } catch (e) {
    toast(e.message, "error");
  } finally {
    busy = false;
  }
}

async function startDirect() {
  if (busy) return;
  let intent, options;
  try {
    intent = readIntent();
    options = startOptions();
  } catch (e) { return toast(e.message, "error"); }
  busy = true;
  try {
    const res = await postJSON("/api/jobs", {
      intent, device: options.device, max_steps: options.max_steps,
    });
    toast(`已启动：${res.run}`);
    opts.onStarted(res.run);
  } catch (e) {
    toast(e.message, "error");
  } finally {
    busy = false;
  }
}
