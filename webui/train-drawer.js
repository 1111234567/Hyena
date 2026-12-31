// 训练发起与续训抽屉（2 列 Grid 表单 / Loop-Omni 结构化参数 / 智能联动 / 防串防丢草稿）。
import { getJSON, postJSON, putJSON } from "./api.js";
import {
  openDrawer, closeDrawer, getDrawerToken, setDrawerDirty, toast, timeAgo,
} from "./ui.js";
import * as space from "./space.js";

const BLANK_TEMPLATE = {
  name: "my-exp",
  model: {
    arch: "gpt", depth: 4, sequence_len: 512, aspect_ratio: 64, head_dim: 128, n_kv_heads: null,
  },
  data: { kind: "byte", corpus: "assets/toy-corpus.txt", val_fraction: 0.05 },
  train: {
    total_tokens: 8388608, batch_tokens: 8192, micro_batch_size: 8, lr: 0.003,
    warmup_steps: 20, warmdown_ratio: 0.5, final_lr_frac: 0.05, grad_clip: 1.0,
    weight_decay: 0.1, log_every: 20, seed: 0, compute: "bf16", optimizer: "adamw",
  },
  eval: {
    eval_every: 100, eval_batches: 5, sample_every: 200,
    sample_prompts: ["The sun ", "Once upon a time", "小猫"],
  },
  checkpoint: { save_every: -1 },
};

// 与 src/config.py DEFAULT_LOOP_OMNI_PARAMS 严格对齐（32 项白名单）
const DEFAULT_LOOP_OMNI = {
  prelude_layers: 4,
  core_layers: 4,
  coda_layers: 4,
  loop_steps: 4,
  loop_train_min: 0,
  loop_train_max: 0,
  loop_train_decay: 0.0,
  mla_every: 4,
  mla_dc: 128,
  mla_rope_dim: 32,
  moe_shared: 1,
  moe_shared_dim: 256,
  moe_routed_pc: 6,
  moe_routed_core: 24,
  moe_routed_dim: 256,
  moe_topk: 2,
  tie_embeddings: true,
  grad_checkpoint: false,
  muon_clip_tau: 0.0,
  router_bias_lr: 0.002,
  core_lr_scale: 0.5,
  infi_beta: 0.9,
  loop_train_peak: 0,
  anchor_orth_decay: 0.0,
  infi_unit_d1: false,
  moe_core_shared_dim: 0,
  moe_core_routed_dim: 0,
  moe_core_unnorm_gate: false,
  pkm_grid: 0,
  pkm_val_dim: 384,
  pkm_topk: 8,
  pkm_bias_lr: 0.005,
};

const LOOP_OMNI_ALLOWED_KEYS = new Set(Object.keys(DEFAULT_LOOP_OMNI));

// 与 src/config.py DEFAULT_LOOP_OMNI_V4_PARAMS 严格对齐（83 项白名单）
const DEFAULT_LOOP_OMNI_V4 = {
  prelude_layers: 3,
  core_layers: 4,
  coda_layers: 1,
  loop_steps: 4,
  anchor_orth_decay: 0.0,
  kda_rank: 128,
  d_raw: 128,
  m_max: 1000000,
  raw_local_window: 32,
  raw_top_slots: 4,
  max_raw_tokens: 96,
  raw_group_size: 10,
  raw_lambda_route: 0.1,
  l2_page_size: 16,
  l2_top_pages: 16,
  enable_adaptive_l2_pages: true,
  l2_page_min_slots: 4,
  l2_page_max_slots: 32,
  page_target_rate: 0.0625,
  page_warmup_rate: 0.15,
  page_warmup_steps: 1000,
  page_rand_open_prob: 0.005,
  page_dual_lr: 0.03,
  page_kp: 1.0,
  page_gate_bias_init: -0.15,
  moe_shared: 1,
  moe_shared_dim: 512,
  moe_routed_pc: 8,
  moe_routed_dim: 384,
  moe_pc_topk: 2,
  moe_core_shared_dim: 1536,
  moe_routed_core: 64,
  moe_core_routed_dim: 256,
  moe_core_topk: 4,
  moe_core_unnorm_gate: true,
  pkm_grid: 192,
  pkm_key_dim: 64,
  pkm_val_dim: 512,
  pkm_topk: 8,
  pkm_bias_lr: 0.005,
  vision_rope_base: 100.0,
  sleep_layers: 2,
  sleep_mlp_mult: 2,
  sleep_rope_base: 10000.0,
  sleep_beta: 0.2,
  sleep_max_steps: 16,
  sleep_alpha_max: 20.0,
  sleep_anchor_weight: 0.7,
  sleep_ce_chunk: 512,
  sleep_jvp_eps: 0.001,
  tie_embeddings: true,
  grad_checkpoint: false,
  ckpt_mode: "none",
  router_bias_lr: 0.002,
  core_lr_scale: 0.5,
  enable_slot_compression: true,
  enable_core_skip: true,
  enable_raw_expand: true,
  enable_l2_fetch_gate: true,
  enable_multimodal: true,
  enable_sleep: false,
  loop_max_steps: 8,
  loop_target_depth: 2.5,
  loop_warmup_depth: 4.0,
  loop_warmup_steps: 1000,
  loop_explore_prob: 0.05,
  loop_dual_lr: 0.03,
  loop_kp: 1.0,
  slot_target_rate: 0.125,
  slot_warmup_rate: 0.35,
  slot_warmup_steps: 1000,
  slot_rand_open_prob: 0.02,
  slot_dual_lr: 0.03,
  slot_kp: 1.0,
  slot_s_cap_ratio: 4.0,
  bw_target_rate: 0.15,
  bw_warmup_rate: 0.35,
  bw_warmup_steps: 1000,
  bw_explore_prob: 0.05,
  bw_dual_lr: 0.03,
  bw_kp: 1.0,
  raw_drop_prob: 0.15,
  fp8_core_moe_and_head: false,
};

const LOOP_OMNI_V4_ALLOWED_KEYS = new Set(Object.keys(DEFAULT_LOOP_OMNI_V4));
const LOOP_V4_VALID_CKPT_MODES = new Set(["none", "kda", "all", "deep3", "kda+deep3"]);
const ALLOWED_TRAIN_EXTRA_KEYS = [
  "lr_schedule",
  "wsd_decay_steps",
  "wsd_decay_ratio",
  "wsd_stable_ratio",
  "pareto_beta_prob",
  "pareto_beta_min",
  "pareto_beta_max",
  "ddp_bf16_compress",
  "init_vocab_stat_prior",
  "init_copy_prior",
  "multi_lane_batch",
  "kda_carry",
  "long_books_dir",
  "long_seq_len",
  "long_book_ratio",
  "long_ckpt_mode",
];

const LOOP_V4_CORE_NUM_FIELDS = [
  { key: "prelude_layers", label: "前置层数 (prelude_layers)", type: "int", min: 2 },
  { key: "core_layers", label: "循环核心层 (core_layers)", type: "int", min: 2 },
  { key: "coda_layers", label: "后置层数 (coda_layers)", type: "int", min: 1 },
  { key: "loop_steps", label: "基准循环步数 (loop_steps)", type: "int", min: 1 },
  { key: "loop_max_steps", label: "最大自适应深度 (loop_max_steps)", type: "int", min: 1 },
  { key: "loop_target_depth", label: "目标均深 (loop_target_depth)", type: "float", min: 0.01, step: 0.1 },
  { key: "slot_target_rate", label: "目标槽开率 (slot_target_rate)", type: "float", min: 0.001, max: 1, step: 0.005 },
  { key: "page_target_rate", label: "目标热页率 (page_target_rate)", type: "float", min: 0.001, max: 1, step: 0.005 },
  { key: "bw_target_rate", label: "目标回查带宽率 (bw_target_rate)", type: "float", min: 0.001, max: 1, step: 0.01 },
  { key: "l2_page_size", label: "L2 页大小 (l2_page_size)", type: "int", min: 1 },
  { key: "l2_page_min_slots", label: "L2 最小章页槽数 (l2_page_min_slots)", type: "int", min: 1 },
  { key: "l2_page_max_slots", label: "L2 最大章页槽数 (l2_page_max_slots)", type: "int", min: 1 },
  { key: "l2_top_pages", label: "L2 展开页数 (l2_top_pages)", type: "int", min: 1 },
  { key: "max_raw_tokens", label: "L0 原文上限 (max_raw_tokens)", type: "int", min: 1 },
  { key: "core_lr_scale", label: "Core 学习率倍率 (core_lr_scale)", type: "float", min: 0.0001, max: 2, step: 0.1 },
];

const LOOP_V4_CORE_BOOL_FIELDS = [
  { key: "tie_embeddings", label: "共享词嵌入 (tie_embeddings)" },
  { key: "grad_checkpoint", label: "激活重计算 (grad_checkpoint)" },
  { key: "enable_slot_compression", label: "L1 弹性压槽 (enable_slot_compression)" },
  { key: "enable_adaptive_l2_pages", label: "L2 自适应章页 (enable_adaptive_l2_pages)" },
  { key: "enable_core_skip", label: "逐词自适应循环 (enable_core_skip)" },
  { key: "enable_raw_expand", label: "L0 原文回查 (enable_raw_expand)" },
  { key: "enable_l2_fetch_gate", label: "L2 带宽门控 (enable_l2_fetch_gate)" },
  { key: "enable_multimodal", label: "原生多模态前端 (enable_multimodal)" },
  { key: "enable_sleep", label: "蝶形睡眠双翼 (enable_sleep)" },
];

const LOOP_CORE_NUM_FIELDS = [
  { key: "prelude_layers", label: "前置层数 (prelude_layers)", type: "int", min: 1 },
  { key: "core_layers", label: "循环核心层 (core_layers)", type: "int", min: 1 },
  { key: "coda_layers", label: "后置层数 (coda_layers)", type: "int", min: 1 },
  { key: "loop_steps", label: "循环步数 (loop_steps)", type: "int", min: 1 },
  { key: "loop_train_min", label: "随机深度下界 (loop_train_min，0=关)", type: "int", min: 0 },
  { key: "loop_train_max", label: "随机深度上界 (loop_train_max，0=关)", type: "int", min: 0 },
  { key: "loop_train_peak", label: "对称峰值 (loop_train_peak，0=峰值1)", type: "int", min: 0 },
  { key: "loop_train_decay", label: "几何衰减率 λ (loop_train_decay，0=均匀)", type: "float", min: 0, max: 0.99, step: 0.02 },
  { key: "anchor_orth_decay", label: "正交锚点阻尼 (anchor_orth_decay，0=0.5缩)", type: "float", min: 0, max: 0.99, step: 0.05 },
  { key: "infi_beta", label: "InfiLoop 衰减 β (infi_beta)", type: "float", min: 0.0001, max: 1, step: 0.05 },
  { key: "mla_every", label: "MLA 间隔 (mla_every)", type: "int", min: 1 },
  { key: "mla_dc", label: "MLA 压缩维 (mla_dc，16 倍数)", type: "int", min: 16, step: 16 },
  { key: "moe_topk", label: "MoE Top-K (moe_topk)", type: "int", min: 1 },
  { key: "moe_routed_pc", label: "P/C 路由专家数 (moe_routed_pc)", type: "int", min: 1 },
  { key: "moe_routed_core", label: "Core 路由专家数 (moe_routed_core)", type: "int", min: 1 },
  { key: "pkm_grid", label: "DynPKM 网格边长 (pkm_grid，0=关)", type: "int", min: 0 },
  { key: "pkm_bias_lr", label: "DynPKM 偏置步长 (pkm_bias_lr)", type: "float", min: 0, max: 0.1, step: 0.001 },
  { key: "core_lr_scale", label: "Core 学习率倍率 (core_lr_scale)", type: "float", min: 0.0001, max: 2, step: 0.1 },
];

const LOOP_CORE_BOOL_FIELDS = [
  { key: "tie_embeddings", label: "共享词嵌入 (tie_embeddings)" },
  { key: "grad_checkpoint", label: "激活重计算 (grad_checkpoint)" },
  { key: "infi_unit_d1", label: "InfiLoop 去分母墙 (infi_unit_d1)" },
  { key: "moe_core_unnorm_gate", label: "Core 无归一软门控 (moe_core_unnorm_gate)" },
];

const FIELD_SPECS = [
  { path: "name", label: "实验名称 (name)", type: "text", section: "基本信息", span: 2 },
  {
    path: "model.arch", label: "模型架构 (arch)", type: "select",
    options: [
      { value: "gpt", label: "gpt（标准 Transformer）" },
      { value: "loop_omni", label: "loop_omni（Loop-Omni-∞）" },
      { value: "loop_omni_v3", label: "loop_omni_v3（Loop-Omni v0.3.0）" },
      { value: "loop_omni_v4", label: "loop_omni_v4（Loop-Omni v0.4.0）" },
    ],
    default: "gpt", section: "模型结构",
  },
  { path: "model.depth", label: "总层数 (depth)", type: "int", min: 1, section: "模型结构" },
  { path: "model.sequence_len", label: "序列长度 (sequence_len)", type: "int", min: 2, section: "模型结构" },
  { path: "model.aspect_ratio", label: "宽度比 (aspect_ratio)", type: "int", min: 1, section: "模型结构" },
  { path: "model.head_dim", label: "头维度 (head_dim)", type: "int", min: 8, section: "模型结构" },
  { path: "model.n_kv_heads", label: "KV 头数 (空=同头数)", type: "int-or-null", min: 1, section: "模型结构" },
  {
    path: "data.kind", label: "分词方式 (data.kind)", type: "select",
    options: [
      { value: "byte", label: "byte（字节级）" },
      { value: "bpe", label: "bpe（BPE / SuperBPE）" },
      { value: "mm_v3", label: "mm_v3（多模态混训分片）" },
    ],
    default: "byte", section: "数据配置",
  },
  { path: "data.val_fraction", label: "验证集比例 (val_fraction)", type: "float", min: 0, max: 1, exclusiveMin: true, exclusiveMax: true, section: "数据配置" },
  { path: "data.corpus", label: "语料 / 产物路径 (data.corpus)", type: "text", section: "数据配置", span: 2 },
  { path: "data.tokenizer_dir", label: "词表目录 (data.tokenizer_dir)", type: "text-or-null", section: "数据配置", span: 2 },
  { path: "train.total_tokens", label: "总训练词元 (total_tokens)", type: "int", min: 1, section: "训练超参" },
  { path: "train.batch_tokens", label: "全局批词元 (batch_tokens)", type: "int", min: 1, section: "训练超参" },
  { path: "train.micro_batch_size", label: "微批样本行 (micro_batch_size)", type: "int", min: 1, section: "训练超参" },
  { path: "train.lr", label: "学习率 (lr)", type: "float", min: 0, exclusiveMin: true, section: "训练超参" },
  { path: "train.warmup_steps", label: "预热步数 (warmup_steps)", type: "int", min: 0, section: "训练超参" },
  { path: "train.warmdown_ratio", label: "衰减比例 (warmdown_ratio)", type: "float", min: 0, max: 1, exclusiveMin: true, section: "训练超参" },
  { path: "train.final_lr_frac", label: "末学习率比例 (final_lr_frac)", type: "float", min: 0, max: 1, exclusiveMin: true, section: "训练超参" },
  { path: "train.grad_clip", label: "梯度裁剪 (grad_clip)", type: "float", min: 0, exclusiveMin: true, section: "训练超参" },
  { path: "train.weight_decay", label: "权重衰减 (weight_decay)", type: "float", min: 0, section: "训练超参" },
  { path: "train.log_every", label: "日志间隔步 (log_every)", type: "int", min: 1, section: "训练超参" },
  { path: "train.seed", label: "随机种子 (seed)", type: "int", min: 0, section: "训练超参" },
  {
    path: "train.compute", label: "计算精度 (compute)", type: "select",
    options: [
      { value: "bf16", label: "bf16" },
      { value: "fp8", label: "fp8（实验性）" },
    ],
    default: "bf16", section: "训练超参",
  },
  {
    path: "train.optimizer", label: "优化器 (optimizer)", type: "select",
    options: [
      { value: "adamw", label: "adamw" },
      { value: "normuon", label: "normuon" },
    ],
    default: "adamw", section: "训练超参",
  },
  { path: "eval.eval_every", label: "验证间隔步 (eval_every)", type: "int", min: 1, section: "评估与检查点" },
  { path: "eval.eval_batches", label: "验证批数 (eval_batches)", type: "int", min: 1, section: "评估与检查点" },
  { path: "eval.sample_every", label: "采样间隔步 (-1=不采样)", type: "int", min: -1, section: "评估与检查点" },
  { path: "checkpoint.save_every", label: "保存间隔步 (-1=仅末步)", type: "int", min: -1, section: "评估与检查点" },
  { path: "eval.sample_prompts", label: "采样提示词（一行一条）", type: "lines", section: "评估与检查点", span: 2 },
];

let onStarted = () => {};

export function initLaunchDrawer(options) {
  if (options && typeof options.onStarted === "function") {
    onStarted = options.onStarted;
  }
}

export function openLaunch(opts = {}) {
  const isQueueBusy = Boolean(opts.queueBusy ?? space.getDomain("queue")?.busy);
  const title = (opts && typeof opts.title === "string" && opts.title.trim())
    ? opts.title.trim()
    : "新建训练";
  const primaryLabel = isQueueBusy ? "保存并加入队列" : "保存并立即启动";
  const directLabel = isQueueBusy ? "加入队列" : "立即启动";

  openDrawer(title, (body) => {
    const token = getDrawerToken();
    const isAlive = () => token === getDrawerToken();

    body.innerHTML = `
      <div class="tabs" id="task-tabs">
        <button type="button" class="tab active" data-tab="new">新建训练</button>
        <button type="button" class="tab" data-tab="resume">续训</button>
      </div>

      <div id="task-tab-new" class="f-grid">
        <h4 class="form-section">模板与运行选项</h4>
        <div class="form-rows">
          <label class="span2">
            <span>载入配置库或历史 run</span>
            <select id="d-template"><option value="">（空白模板）</option></select>
          </label>
          <label>
            <span>运行设备</span>
            <select id="d-device">
              <option value="auto">auto（自动）</option>
              <option value="cuda">cuda</option>
              <option value="cpu">cpu</option>
            </select>
          </label>
          <label>
            <span>冒烟步数（留空=完整训练）</span>
            <input id="d-max-steps" type="number" min="1" placeholder="留空表示完整训练">
          </label>
        </div>

        <div id="d-form-error" class="form-error" hidden></div>
        <div id="d-form"></div>

        <h4 class="form-section">推导与预览</h4>
        <pre id="d-preview" class="code-block muted">（点击下方「校验预览」查看推导后的完整配置）</pre>
        <details id="d-json-details">
          <summary>intent JSON（实时生成）</summary>
          <pre id="d-json" class="code-block mono"></pre>
        </details>

        <div class="drawer-footer">
          <button type="button" id="d-derive" class="btn">校验预览</button>
          <button type="button" id="d-save" class="btn">保存到配置库</button>
          <span class="grow"></span>
          <button type="button" id="d-start" class="btn">${directLabel}</button>
          <button type="button" id="d-save-start" class="btn primary">${primaryLabel}</button>
        </div>
      </div>

      <div id="task-tab-resume" hidden></div>
    `;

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
        void renderResumeTab(rb, { token, isAlive, isQueueBusy });
      }
    });

    void initLaunchBody(body, {
      opts, token, isAlive, isQueueBusy, primaryLabel, directLabel,
    });
  }, { size: "wide" });
}

// ---------------------------------------------------------------------------
// 新建训练主体状态与交互
// ---------------------------------------------------------------------------

async function initLaunchBody(body, ctx) {
  const { opts, token, isAlive, primaryLabel, directLabel } = ctx;

  const state = {
    busy: false,
    loopOmni: null,         // 当前编辑中的 loop_omni 对象（arch=gpt 时仍保留在内存以便切回）
    loopJsonError: null,    // loop_omni 高级 JSON 编辑器的语法/类型错误
    loopOmniV3: null,       // 当前编辑中的 loop_omni_v3 对象
    loopV3JsonError: null,  // loop_omni_v3 JSON 错误
    loopOmniV4: null,       // 当前编辑中的 loop_omni_v4 对象
    loopV4JsonError: null,  // loop_omni_v4 JSON 错误
    trainExtras: {},        // 保留 WSD / Pareto β / DDP 压缩等扩展训练字段，防止克隆丢失
    prevTemplateVal: "",
    syncingLoop: false,
  };

  const markDirty = (dirty) => {
    if (isAlive()) setDrawerDirty(token, Boolean(dirty));
  };

  buildForm(body, state);
  fillForm(body, state, BLANK_TEMPLATE);

  if (opts && opts.prefill && typeof opts.prefill === "object" && Object.keys(opts.prefill).length) {
    fillForm(body, state, opts.prefill);
    const nameEl = body.querySelector("#d-f-name");
    if (nameEl && opts.prefill.name) nameEl.value = `${opts.prefill.name}-copy`;
    toast(`已载入配置${opts.sourceRun ? `（来自 ${opts.sourceRun}）` : ""}；名称已加 -copy 后缀，请确认`);
  }

  // 立即用 space 缓存填充语料/词表快捷选择器，并后台补拉最新列表
  populateAssetPickers(body, {
    derived: space.getDomain("overview")?.derived || [],
    tokenizers: space.getDomain("overview")?.tokenizers || [],
  });
  void loadTemplatesAndAssets(body, { isAlive });

  const sel = body.querySelector("#d-template");
  sel.addEventListener("change", async (e) => {
    const v = e.target.value;
    clearFormError(body);
    if (!v) {
      fillForm(body, state, BLANK_TEMPLATE);
      state.prevTemplateVal = "";
      updateHintsAndJson(body, state);
      markDirty(false);
      return;
    }
    try {
      const data = v.startsWith("run:")
        ? await getJSON(`/api/run/${encodeURIComponent(v.slice(4))}/intent`)
        : await getJSON(`/api/configs/${encodeURIComponent(v)}`);
      if (!isAlive()) return;
      if (!data || typeof data !== "object" || Object.keys(data).length === 0 || !data.model || !data.data || !data.train) {
        toast("该历史 run 未包含有效 intent.json，已保留当前表单内容", "error");
        sel.value = state.prevTemplateVal;
        return;
      }
      fillForm(body, state, data);
      if (v.startsWith("run:") && data.name) {
        const nameEl = body.querySelector("#d-f-name");
        if (nameEl) nameEl.value = `${data.name}-copy`;
      }
      state.prevTemplateVal = v;
      updateHintsAndJson(body, state);
      markDirty(true);
    } catch (err) {
      if (!isAlive()) return;
      toast(`载入失败：${err.message}`, "error");
      sel.value = state.prevTemplateVal;
    }
  });

  // 架构切换（gpt <-> loop_omni <-> loop_omni_v3 <-> loop_omni_v4）
  const archEl = body.querySelector("#d-f-model-arch");
  archEl.addEventListener("change", () => {
    const arch = archEl.value;
    if (arch === "loop_omni") {
      if (!state.loopOmni) {
        state.loopOmni = { ...DEFAULT_LOOP_OMNI };
      }
      populateLoopOmniUI(body, state);
      syncDepthFromLoopOmni(body, state.loopOmni);
    } else if (arch === "loop_omni_v4") {
      if (!state.loopOmniV4) {
        state.loopOmniV4 = { ...DEFAULT_LOOP_OMNI_V4 };
      }
      populateLoopOmniV4UI(body, state);
      syncDepthFromLoopOmni(body, state.loopOmniV4);
    } else if (arch === "loop_omni_v3") {
      if (!state.loopOmniV3) {
        state.loopOmniV3 = { prelude_layers: 2, core_layers: 4, coda_layers: 2, loop_steps: 4 };
      }
      populateLoopOmniV3UI(body, state);
      syncDepthFromLoopOmni(body, state.loopOmniV3);
    }
    syncArchVisibility(body, state);
    clearFormError(body);
    updateHintsAndJson(body, state);
    markDirty(true);
  });

  // 分词方式切换（byte <-> bpe <-> mm_v3）
  const kindEl = body.querySelector("#d-f-data-kind");
  kindEl.addEventListener("change", () => {
    if (kindEl.value === "bpe" || kindEl.value === "mm_v3") {
      const tokInput = body.querySelector("#d-f-data-tokenizer_dir");
      const tokPick = body.querySelector("#d-tok-pick");
      if (tokInput && !tokInput.value.trim() && tokPick && tokPick.options.length > 1) {
        tokInput.value = tokPick.options[1].value;
        tokPick.value = tokInput.value;
      }
    }
    syncDataKindVisibility(body);
    clearFormError(body);
    updateHintsAndJson(body, state);
    markDirty(true);
  });

  // 语料 & 词表快捷选择器联动
  const corpusPick = body.querySelector("#d-corpus-pick");
  const corpusInput = body.querySelector("#d-f-data-corpus");
  if (corpusPick && corpusInput) {
    corpusPick.addEventListener("change", () => {
      if (!corpusPick.value) return;
      corpusInput.value = corpusPick.value;
      if (corpusPick.value.startsWith("data/derived/") && kindEl.value === "byte") {
        kindEl.value = corpusPick.value.endsWith("-mm") ? "mm_v3" : "bpe";
        syncDataKindVisibility(body);
        const tokInput = body.querySelector("#d-f-data-tokenizer_dir");
        const tokPick = body.querySelector("#d-tok-pick");
        if (tokInput && !tokInput.value.trim() && tokPick && tokPick.options.length > 1) {
          tokInput.value = tokPick.options[1].value;
          tokPick.value = tokInput.value;
        }
      }
      clearFormError(body);
      updateHintsAndJson(body, state);
      markDirty(true);
    });
    corpusInput.addEventListener("input", () => {
      syncPickerToValue(corpusPick, corpusInput.value.trim());
    });
  }

  const tokPick = body.querySelector("#d-tok-pick");
  const tokInput = body.querySelector("#d-f-data-tokenizer_dir");
  if (tokPick && tokInput) {
    tokPick.addEventListener("change", () => {
      if (!tokPick.value) return;
      tokInput.value = tokPick.value;
      clearFormError(body);
      updateHintsAndJson(body, state);
      markDirty(true);
    });
    tokInput.addEventListener("input", () => {
      syncPickerToValue(tokPick, tokInput.value.trim());
    });
  }

  // Loop-Omni / v3 / v4 结构化控件 <-> 高级 JSON 双向同步
  const onLoopChanged = () => {
    clearFormError(body);
    updateHintsAndJson(body, state);
    markDirty(true);
  };
  wireLoopOmniEvents(body, state, onLoopChanged);
  wireLoopOmniV4Events(body, state, onLoopChanged);
  wireLoopOmniV3Events(body, state, onLoopChanged);

  // 通用表单编辑监听
  const formRoot = body.querySelector("#d-form");
  const onEdit = () => {
    clearFieldErrors(body);
    updateHintsAndJson(body, state);
    markDirty(true);
  };
  formRoot.addEventListener("input", onEdit);
  formRoot.addEventListener("change", onEdit);
  body.querySelector("#d-device").addEventListener("change", () => markDirty(true));
  body.querySelector("#d-max-steps").addEventListener("input", () => markDirty(true));

  updateHintsAndJson(body, state);

  // 动作按钮控制（含提交中锁定，防双击连发）
  const deriveBtn = body.querySelector("#d-derive");
  const saveBtn = body.querySelector("#d-save");
  const startBtn = body.querySelector("#d-start");
  const saveStartBtn = body.querySelector("#d-save-start");
  const allActionBtns = [deriveBtn, saveBtn, startBtn, saveStartBtn];
  const defaultBtnTexts = new Map([
    [deriveBtn, "校验预览"],
    [saveBtn, "保存到配置库"],
    [startBtn, directLabel],
    [saveStartBtn, primaryLabel],
  ]);

  const setBusy = (busy, activeBtn, busyText) => {
    state.busy = busy;
    for (const b of allActionBtns) {
      b.disabled = busy;
      if (!busy) b.textContent = defaultBtnTexts.get(b) || b.textContent;
    }
    if (busy && activeBtn && busyText) activeBtn.textContent = busyText;
  };

  const preview = body.querySelector("#d-preview");
  deriveBtn.addEventListener("click", async () => {
    if (state.busy) return;
    clearFormError(body);
    let intent;
    try {
      intent = readForm(body, state);
    } catch (err) {
      showFormError(body, err.message, err.fieldEl);
      showPreviewErr(preview, err.message);
      return;
    }
    setBusy(true, deriveBtn, "校验中…");
    preview.textContent = "校验中…";
    preview.classList.remove("err");
    try {
      const res = await postJSON("/api/configs/derive", intent);
      if (!isAlive()) return;
      preview.textContent = JSON.stringify(res.derived, null, 2);
      preview.classList.remove("muted", "err");
      toast("校验通过，推导配置已更新");
    } catch (err) {
      if (!isAlive()) return;
      showFormError(body, err.message);
      showPreviewErr(preview, err.message);
      highlightFieldError(body, err.message);
    } finally {
      if (isAlive()) setBusy(false);
    }
  });

  saveBtn.addEventListener("click", async () => {
    if (state.busy) return;
    clearFormError(body);
    let intent;
    try {
      intent = readForm(body, state);
    } catch (err) {
      showFormError(body, err.message, err.fieldEl);
      toast(err.message, "error");
      return;
    }
    if (!intent.name || typeof intent.name !== "string") {
      const msg = "实验名称 (name) 不能为空";
      showFormError(body, msg, body.querySelector("#d-f-name"));
      toast(msg, "error");
      return;
    }
    setBusy(true, saveBtn, "保存中…");
    try {
      await putJSON(`/api/configs/${encodeURIComponent(intent.name)}`, intent);
      if (!isAlive()) return;
      markDirty(false);
      toast(`已保存：configs/${intent.name}.json`);
    } catch (err) {
      if (!isAlive()) return;
      showFormError(body, err.message);
      highlightFieldError(body, err.message);
      toast(err.message, "error");
    } finally {
      if (isAlive()) setBusy(false);
    }
  });

  const handleSubmit = async (save, triggerBtn) => {
    if (state.busy) return;
    clearFormError(body);
    let intent;
    let options;
    try {
      intent = readForm(body, state);
      options = startOptions(body);
    } catch (err) {
      showFormError(body, err.message, err.fieldEl);
      toast(err.message, "error");
      return;
    }
    if (save && (!intent.name || typeof intent.name !== "string")) {
      const msg = "实验名称 (name) 不能为空";
      showFormError(body, msg, body.querySelector("#d-f-name"));
      toast(msg, "error");
      return;
    }
    setBusy(true, triggerBtn, save ? "保存并提交中…" : "提交中…");
    try {
      if (save) {
        await putJSON(`/api/configs/${encodeURIComponent(intent.name)}`, intent);
        if (!isAlive()) return;
        toast(`已保存：configs/${intent.name}.json`);
      }
      const res = await postJSON("/api/jobs", {
        intent, device: options.device, max_steps: options.max_steps,
      });
      if (!isAlive()) return;
      const item = res.item || {};
      if (item.status === "running") {
        toast(`已启动训练：${item.run}`);
        closeDrawer(true);
        onStarted(item.run);
      } else if (item.status === "failed") {
        const msg = `提交失败：${item.error || "未知错误"}`;
        showFormError(body, msg);
        toast(msg, "error");
      } else {
        toast("已加入队列：当前有训练在运行，空闲时自动开始");
        closeDrawer(true);
      }
    } catch (err) {
      if (!isAlive()) return;
      showFormError(body, err.message);
      highlightFieldError(body, err.message);
      toast(err.message, "error");
    } finally {
      if (isAlive()) setBusy(false);
    }
  };

  saveStartBtn.addEventListener("click", () => { void handleSubmit(true, saveStartBtn); });
  startBtn.addEventListener("click", () => { void handleSubmit(false, startBtn); });
}

async function loadTemplatesAndAssets(body, { isAlive }) {
  const sel = body.querySelector("#d-template");
  const ov = space.getDomain("overview");
  const cachedRuns = space.getDomain("runs");
  const reqs = [
    getJSON("/api/configs").catch(() => []),
    Array.isArray(cachedRuns) && cachedRuns.length
      ? Promise.resolve(cachedRuns)
      : getJSON("/api/runs").catch(() => []),
    ov && Array.isArray(ov.derived) ? Promise.resolve(ov.derived) : getJSON("/api/derived").catch(() => []),
    ov && Array.isArray(ov.tokenizers) ? Promise.resolve(ov.tokenizers) : getJSON("/api/tokenizers").catch(() => []),
  ];
  const [configs, runs, derived, tokenizers] = await Promise.all(reqs);
  if (!isAlive()) return;

  if (sel) {
    if (Array.isArray(configs) && configs.length) {
      const ogConfigs = document.createElement("optgroup");
      ogConfigs.label = "配置库";
      for (const c of configs) {
        const o = document.createElement("option");
        o.value = c.name;
        o.textContent = c.name;
        ogConfigs.appendChild(o);
      }
      sel.appendChild(ogConfigs);
    }
    if (Array.isArray(runs) && runs.length) {
      const ogRuns = document.createElement("optgroup");
      ogRuns.label = "从历史 run 载入（克隆）";
      for (const r of runs) {
        const o = document.createElement("option");
        o.value = `run:${r.name}`;
        o.textContent = r.name;
        ogRuns.appendChild(o);
      }
      sel.appendChild(ogRuns);
    }
  }
  populateAssetPickers(body, { derived, tokenizers });
}

function populateAssetPickers(body, { derived = [], tokenizers = [] }) {
  const corpusPick = body.querySelector("#d-corpus-pick");
  const corpusInput = body.querySelector("#d-f-data-corpus");
  if (corpusPick) {
    corpusPick.innerHTML = "";
    const blank = document.createElement("option");
    blank.value = "";
    blank.textContent = "快速填入已有编码产物 / 内置语料…";
    corpusPick.appendChild(blank);

    const readyDerived = [...derived]
      .filter((d) => d && d.name && d.status !== "empty")
      .sort((a, b) => (Number(b.mtime) || 0) - (Number(a.mtime) || 0));
    if (readyDerived.length) {
      const og = document.createElement("optgroup");
      og.label = "已编码训练产物 (data/derived/)";
      for (const d of readyDerived) {
        const o = document.createElement("option");
        o.value = `data/derived/${d.name}`;
        o.textContent = `${d.name}${d.status === "running" ? "（编码中）" : ""}`;
        og.appendChild(o);
      }
      corpusPick.appendChild(og);
    }
    const toy = document.createElement("option");
    toy.value = "assets/toy-corpus.txt";
    toy.textContent = "assets/toy-corpus.txt（字节级示例语料）";
    corpusPick.appendChild(toy);

    if (corpusInput) syncPickerToValue(corpusPick, corpusInput.value.trim());
  }

  const tokPick = body.querySelector("#d-tok-pick");
  const tokInput = body.querySelector("#d-f-data-tokenizer_dir");
  if (tokPick) {
    tokPick.innerHTML = "";
    const blank = document.createElement("option");
    blank.value = "";
    blank.textContent = "快速填入已就绪词表…";
    tokPick.appendChild(blank);

    const readyToks = [...tokenizers]
      .filter((t) => t && t.name && t.status !== "running" && !t.error)
      .sort((a, b) => {
        const dm = (Number(b.mtime) || 0) - (Number(a.mtime) || 0);
        if (dm !== 0) return dm;
        return Number(Boolean(b.is_superbpe)) - Number(Boolean(a.is_superbpe));
      });
    for (const t of readyToks) {
      const o = document.createElement("option");
      o.value = `assets/tokenizer/${t.name}`;
      const tag = t.is_superbpe ? "SuperBPE" : "BPE";
      o.textContent = `${t.name} (${tag})`;
      tokPick.appendChild(o);
    }
    if (tokInput) syncPickerToValue(tokPick, tokInput.value.trim());
  }
}

function syncPickerToValue(sel, val) {
  if (!sel) return;
  const hit = [...sel.options].some((o) => o.value === val && val !== "");
  sel.value = hit ? val : "";
}

// ---------------------------------------------------------------------------
// 表单构建（2 列 Grid + Loop-Omni 专属区块 + 资产快捷选择器）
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
      // 在离开「模型结构」前插入 Loop-Omni / v3 / v4 专属区块
      if (section === "模型结构") {
        form.appendChild(buildLoopOmniSection());
        form.appendChild(buildLoopOmniV4Section());
        form.appendChild(buildLoopOmniV3Section());
      }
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
    if (spec.path === "data.tokenizer_dir") label.id = "d-tok-dir-wrap";

    const cap = document.createElement("span");
    cap.textContent = spec.label;
    label.appendChild(cap);

    // 语料与词表字段上方附带轻量资产快捷选择器
    if (spec.path === "data.corpus") {
      const pick = document.createElement("select");
      pick.id = "d-corpus-pick";
      label.appendChild(pick);
    } else if (spec.path === "data.tokenizer_dir") {
      const pick = document.createElement("select");
      pick.id = "d-tok-pick";
      label.appendChild(pick);
    }

    let el;
    if (spec.type === "select") {
      el = document.createElement("select");
      for (const opt of spec.options) {
        const op = document.createElement("option");
        if (typeof opt === "string") {
          op.value = opt;
          op.textContent = opt;
        } else {
          op.value = opt.value;
          op.textContent = opt.label;
        }
        el.appendChild(op);
      }
    } else if (spec.type === "lines") {
      el = document.createElement("textarea");
      el.className = "prompts";
      el.rows = 3;
      el.spellcheck = false;
    } else if (spec.type === "int" || spec.type === "float" || spec.type === "int-or-null") {
      el = document.createElement("input");
      el.type = "number";
      if (spec.type === "float") el.step = "any";
      if (spec.min != null) el.min = String(spec.min);
      if (spec.max != null) el.max = String(spec.max);
      if (spec.type === "int-or-null") el.placeholder = "留空 = 同头数";
    } else {
      el = document.createElement("input");
      el.type = "text";
      if (spec.path === "data.corpus") el.placeholder = "例如：data/derived/... 或 assets/toy-corpus.txt";
      if (spec.path === "data.tokenizer_dir") el.placeholder = "例如：assets/tokenizer/superbpe-64k";
    }
    el.id = fieldId(spec);
    label.appendChild(el);
    rowsEl.appendChild(label);

    // 在「模型结构」末项追加实时推导宽度提示
    if (spec.path === "model.n_kv_heads") {
      const hint = document.createElement("div");
      hint.id = "d-model-hint";
      hint.className = "sub tabular span2";
      rowsEl.appendChild(hint);
    }
    // 在「训练超参」末项追加实时步数推导提示
    if (spec.path === "train.optimizer") {
      const hint = document.createElement("div");
      hint.id = "d-train-hint";
      hint.className = "sub tabular span2";
      rowsEl.appendChild(hint);
    }
  }
}

function buildLoopOmniSection() {
  const wrap = document.createElement("div");
  wrap.id = "d-loop-omni-section";
  wrap.hidden = true;

  const h = document.createElement("h4");
  h.className = "form-section";
  h.textContent = "Loop-Omni-∞ 架构参数";
  wrap.appendChild(h);

  const rows = document.createElement("div");
  rows.className = "form-rows";
  for (const f of LOOP_CORE_NUM_FIELDS) {
    const label = document.createElement("label");
    const cap = document.createElement("span");
    cap.textContent = f.label;
    const inp = document.createElement("input");
    inp.type = "number";
    inp.id = `d-lo-${f.key}`;
    inp.dataset.loKey = f.key;
    inp.dataset.loType = f.type;
    if (f.step != null) inp.step = String(f.step);
    else if (f.type === "float") inp.step = "any";
    if (f.min != null) inp.min = String(f.min);
    if (f.max != null) inp.max = String(f.max);
    label.append(cap, inp);
    rows.appendChild(label);
  }

  const syncHint = document.createElement("div");
  syncHint.id = "d-loop-sync-hint";
  syncHint.className = "sub tabular span2";
  rows.appendChild(syncHint);

  for (const bf of LOOP_CORE_BOOL_FIELDS) {
    const lbl = document.createElement("label");
    lbl.className = "chk";
    const cb = document.createElement("input");
    cb.type = "checkbox";
    cb.id = `d-lo-${bf.key}`;
    cb.dataset.loKey = bf.key;
    cb.dataset.loType = "bool";
    const txt = document.createElement("span");
    txt.textContent = bf.label;
    lbl.append(cb, txt);
    rows.appendChild(lbl);
  }
  wrap.appendChild(rows);

  const adv = document.createElement("details");
  adv.id = "d-loop-adv";
  const sum = document.createElement("summary");
  sum.textContent = "Loop-Omni 高级参数 JSON（完整 22 项微调）";
  adv.appendChild(sum);

  const tools = document.createElement("div");
  tools.className = "row";
  const fmtBtn = document.createElement("button");
  fmtBtn.type = "button";
  fmtBtn.id = "d-loop-fmt";
  fmtBtn.className = "btn small";
  fmtBtn.textContent = "格式化 JSON";
  const resetBtn = document.createElement("button");
  resetBtn.type = "button";
  resetBtn.id = "d-loop-reset";
  resetBtn.className = "btn small";
  resetBtn.textContent = "恢复默认值";
  const tip = document.createElement("span");
  tip.className = "sub";
  tip.textContent = "与上方结构化字段双向同步";
  tools.append(fmtBtn, resetBtn, tip);
  adv.appendChild(tools);

  const ta = document.createElement("textarea");
  ta.id = "d-loop-json";
  ta.className = "mono";
  ta.rows = 10;
  ta.spellcheck = false;
  adv.appendChild(ta);

  const errEl = document.createElement("div");
  errEl.id = "d-loop-json-err";
  errEl.className = "form-error";
  errEl.hidden = true;
  adv.appendChild(errEl);

  wrap.appendChild(adv);
  return wrap;
}

function buildLoopOmniV4Section() {
  const wrap = document.createElement("div");
  wrap.id = "d-loop-omni-v4-section";
  wrap.hidden = true;

  const h = document.createElement("h4");
  h.className = "form-section";
  h.textContent = "Loop-Omni v0.4.0 架构参数";
  wrap.appendChild(h);

  const rows = document.createElement("div");
  rows.className = "form-rows";
  for (const f of LOOP_V4_CORE_NUM_FIELDS) {
    const label = document.createElement("label");
    const cap = document.createElement("span");
    cap.textContent = f.label;
    const inp = document.createElement("input");
    inp.type = "number";
    inp.id = `d-lov4-${f.key}`;
    inp.dataset.lov4Key = f.key;
    inp.dataset.lov4Type = f.type;
    if (f.step != null) inp.step = String(f.step);
    else if (f.type === "float") inp.step = "any";
    if (f.min != null) inp.min = String(f.min);
    if (f.max != null) inp.max = String(f.max);
    label.append(cap, inp);
    rows.appendChild(label);
  }

  // 选择性激活重算模式 ckpt_mode
  const ckptLbl = document.createElement("label");
  const ckptCap = document.createElement("span");
  ckptCap.textContent = "选择性重算模式 (ckpt_mode)";
  const ckptSel = document.createElement("select");
  ckptSel.id = "d-lov4-ckpt_mode";
  ckptSel.dataset.lov4Key = "ckpt_mode";
  ckptSel.dataset.lov4Type = "str";
  for (const mode of ["none", "kda", "deep3", "kda+deep3", "all"]) {
    const op = document.createElement("option");
    op.value = mode;
    op.textContent = mode;
    ckptSel.appendChild(op);
  }
  ckptLbl.append(ckptCap, ckptSel);
  rows.appendChild(ckptLbl);

  const syncHint = document.createElement("div");
  syncHint.id = "d-loop-v4-sync-hint";
  syncHint.className = "sub tabular span2";
  rows.appendChild(syncHint);

  for (const bf of LOOP_V4_CORE_BOOL_FIELDS) {
    const lbl = document.createElement("label");
    lbl.className = "chk";
    const cb = document.createElement("input");
    cb.type = "checkbox";
    cb.id = `d-lov4-${bf.key}`;
    cb.dataset.lov4Key = bf.key;
    cb.dataset.lov4Type = "bool";
    const txt = document.createElement("span");
    txt.textContent = bf.label;
    lbl.append(cb, txt);
    rows.appendChild(lbl);
  }
  wrap.appendChild(rows);

  const adv = document.createElement("details");
  adv.id = "d-loop-v4-adv";
  const sum = document.createElement("summary");
  sum.textContent = "Loop-Omni v0.4.0 完整参数 JSON（83 项白名单）";
  adv.appendChild(sum);

  const tools = document.createElement("div");
  tools.className = "row";
  const fmtBtn = document.createElement("button");
  fmtBtn.type = "button";
  fmtBtn.id = "d-loop-v4-fmt";
  fmtBtn.className = "btn small";
  fmtBtn.textContent = "格式化 JSON";
  const resetBtn = document.createElement("button");
  resetBtn.type = "button";
  resetBtn.id = "d-loop-v4-reset";
  resetBtn.className = "btn small";
  resetBtn.textContent = "恢复默认值";
  const tip = document.createElement("span");
  tip.className = "sub";
  tip.textContent = "与上方核心字段双向同步";
  tools.append(fmtBtn, resetBtn, tip);
  adv.appendChild(tools);

  const ta = document.createElement("textarea");
  ta.id = "d-loop-v4-json";
  ta.className = "mono";
  ta.rows = 12;
  ta.spellcheck = false;
  adv.appendChild(ta);

  const errEl = document.createElement("div");
  errEl.id = "d-loop-v4-json-err";
  errEl.className = "form-error";
  errEl.hidden = true;
  adv.appendChild(errEl);

  wrap.appendChild(adv);
  return wrap;
}

function buildLoopOmniV3Section() {
  const wrap = document.createElement("div");
  wrap.id = "d-loop-omni-v3-section";
  wrap.hidden = true;

  const h = document.createElement("h4");
  h.className = "form-section";
  h.textContent = "Loop-Omni v0.3.0 参数 JSON";
  wrap.appendChild(h);

  const ta = document.createElement("textarea");
  ta.id = "d-loop-v3-json";
  ta.className = "mono";
  ta.rows = 10;
  ta.spellcheck = false;
  wrap.appendChild(ta);

  const errEl = document.createElement("div");
  errEl.id = "d-loop-v3-json-err";
  errEl.className = "form-error";
  errEl.hidden = true;
  wrap.appendChild(errEl);

  return wrap;
}

function wireLoopOmniEvents(body, state, onChanged) {
  const sec = body.querySelector("#d-loop-omni-section");
  const jsonTa = body.querySelector("#d-loop-json");
  const jsonErr = body.querySelector("#d-loop-json-err");
  const fmtBtn = body.querySelector("#d-loop-fmt");
  const resetBtn = body.querySelector("#d-loop-reset");
  if (!sec || !jsonTa) return;

  // 结构化数字/布尔控件 -> 更新 state.loopOmni + 同步 depth + 同步高级 JSON
  const handleStructuredChange = (e) => {
    const el = e.target;
    if (!el || !el.dataset || !el.dataset.loKey) return;
    if (state.syncingLoop) return;
    const typ = el.dataset.loType;
    if (e.type === "input" && typ === "bool") return;
    if (e.type === "change" && typ !== "bool") return;
    if (!state.loopOmni) state.loopOmni = { ...DEFAULT_LOOP_OMNI };

    const key = el.dataset.loKey;
    if (typ === "bool") {
      state.loopOmni[key] = Boolean(el.checked);
    } else {
      const raw = el.value.trim();
      if (raw === "") return;
      const num = Number(raw);
      if (!Number.isFinite(num)) return;
      if (typ === "int" && !Number.isInteger(num)) return;
      state.loopOmni[key] = num;
    }

    if (key === "prelude_layers" || key === "core_layers" || key === "coda_layers") {
      syncDepthFromLoopOmni(body, state.loopOmni);
    }
    state.loopJsonError = null;
    jsonTa.classList.remove("field-invalid");
    jsonErr.hidden = true;
    state.syncingLoop = true;
    jsonTa.value = JSON.stringify(state.loopOmni, null, 2);
    state.syncingLoop = false;
    onChanged();
  };
  sec.addEventListener("input", handleStructuredChange);
  sec.addEventListener("change", handleStructuredChange);

  // 高级 JSON 框 -> 实时语法校验 + 回写结构化控件
  jsonTa.addEventListener("input", () => {
    if (state.syncingLoop) return;
    const raw = jsonTa.value.trim();
    if (!raw) {
      state.loopOmni = { ...DEFAULT_LOOP_OMNI };
      state.loopJsonError = null;
      jsonTa.classList.remove("field-invalid");
      jsonErr.hidden = true;
      onChanged();
      return;
    }
    try {
      const parsed = JSON.parse(raw);
      if (!parsed || typeof parsed !== "object" || Array.isArray(parsed)) {
        throw new Error("loop_omni 必须是 JSON 对象");
      }
      const extra = Object.keys(parsed).filter((k) => !LOOP_OMNI_ALLOWED_KEYS.has(k));
      if (extra.length) {
        throw new Error(`包含未知字段：${extra.join(", ")}`);
      }
      state.loopOmni = { ...DEFAULT_LOOP_OMNI, ...parsed };
      state.loopJsonError = null;
      jsonTa.classList.remove("field-invalid");
      jsonErr.hidden = true;
      populateLoopOmniUI(body, state, { skipTextarea: true });
      syncDepthFromLoopOmni(body, state.loopOmni);
      onChanged();
    } catch (err) {
      state.loopJsonError = `loop_omni JSON 无效：${err.message}`;
      jsonTa.classList.add("field-invalid");
      jsonErr.textContent = state.loopJsonError;
      jsonErr.hidden = false;
      onChanged();
    }
  });

  fmtBtn.addEventListener("click", () => {
    try {
      const raw = jsonTa.value.trim();
      const parsed = raw ? JSON.parse(raw) : (state.loopOmni || DEFAULT_LOOP_OMNI);
      if (!parsed || typeof parsed !== "object" || Array.isArray(parsed)) {
        throw new Error("必须是 JSON 对象");
      }
      jsonTa.value = JSON.stringify(parsed, null, 2);
      state.loopJsonError = null;
      jsonTa.classList.remove("field-invalid");
      jsonErr.hidden = true;
    } catch (err) {
      jsonErr.textContent = `无法格式化：${err.message}`;
      jsonErr.hidden = false;
      jsonTa.classList.add("field-invalid");
    }
  });

  resetBtn.addEventListener("click", () => {
    state.loopOmni = { ...DEFAULT_LOOP_OMNI };
    state.loopJsonError = null;
    jsonTa.classList.remove("field-invalid");
    jsonErr.hidden = true;
    populateLoopOmniUI(body, state);
    syncDepthFromLoopOmni(body, state.loopOmni);
    onChanged();
  });
}

function wireLoopOmniV4Events(body, state, onChanged) {
  const sec = body.querySelector("#d-loop-omni-v4-section");
  const jsonTa = body.querySelector("#d-loop-v4-json");
  const jsonErr = body.querySelector("#d-loop-v4-json-err");
  const fmtBtn = body.querySelector("#d-loop-v4-fmt");
  const resetBtn = body.querySelector("#d-loop-v4-reset");
  if (!sec || !jsonTa) return;

  const handleStructuredChange = (e) => {
    const el = e.target;
    if (!el || !el.dataset || !el.dataset.lov4Key) return;
    if (state.syncingLoop) return;
    const typ = el.dataset.lov4Type;
    if (e.type === "input" && (typ === "bool" || typ === "str")) return;
    if (e.type === "change" && typ !== "bool" && typ !== "str") return;
    if (!state.loopOmniV4) state.loopOmniV4 = { ...DEFAULT_LOOP_OMNI_V4 };

    const key = el.dataset.lov4Key;
    if (typ === "bool") {
      state.loopOmniV4[key] = Boolean(el.checked);
    } else if (typ === "str") {
      state.loopOmniV4[key] = String(el.value);
    } else {
      const raw = el.value.trim();
      if (raw === "") return;
      const num = Number(raw);
      if (!Number.isFinite(num)) return;
      if (typ === "int" && !Number.isInteger(num)) return;
      state.loopOmniV4[key] = num;
    }

    if (key === "prelude_layers" || key === "core_layers" || key === "coda_layers") {
      syncDepthFromLoopOmni(body, state.loopOmniV4);
    }
    state.loopV4JsonError = null;
    jsonTa.classList.remove("field-invalid");
    jsonErr.hidden = true;
    state.syncingLoop = true;
    jsonTa.value = JSON.stringify(state.loopOmniV4, null, 2);
    state.syncingLoop = false;
    onChanged();
  };
  sec.addEventListener("input", handleStructuredChange);
  sec.addEventListener("change", handleStructuredChange);

  jsonTa.addEventListener("input", () => {
    if (state.syncingLoop) return;
    const raw = jsonTa.value.trim();
    if (!raw) {
      state.loopOmniV4 = { ...DEFAULT_LOOP_OMNI_V4 };
      state.loopV4JsonError = null;
      jsonTa.classList.remove("field-invalid");
      jsonErr.hidden = true;
      onChanged();
      return;
    }
    try {
      const parsed = JSON.parse(raw);
      if (!parsed || typeof parsed !== "object" || Array.isArray(parsed)) {
        throw new Error("loop_omni_v4 必须是 JSON 对象");
      }
      const extra = Object.keys(parsed).filter((k) => !LOOP_OMNI_V4_ALLOWED_KEYS.has(k));
      if (extra.length) {
        throw new Error(`包含未知字段：${extra.join(", ")}`);
      }
      state.loopOmniV4 = { ...DEFAULT_LOOP_OMNI_V4, ...parsed };
      state.loopV4JsonError = null;
      jsonTa.classList.remove("field-invalid");
      jsonErr.hidden = true;
      populateLoopOmniV4UI(body, state, { skipTextarea: true });
      syncDepthFromLoopOmni(body, state.loopOmniV4);
      onChanged();
    } catch (err) {
      state.loopV4JsonError = `loop_omni_v4 JSON 无效：${err.message}`;
      jsonTa.classList.add("field-invalid");
      jsonErr.textContent = state.loopV4JsonError;
      jsonErr.hidden = false;
      onChanged();
    }
  });

  fmtBtn.addEventListener("click", () => {
    try {
      const raw = jsonTa.value.trim();
      const parsed = raw ? JSON.parse(raw) : (state.loopOmniV4 || DEFAULT_LOOP_OMNI_V4);
      if (!parsed || typeof parsed !== "object" || Array.isArray(parsed)) {
        throw new Error("必须是 JSON 对象");
      }
      jsonTa.value = JSON.stringify(parsed, null, 2);
      state.loopV4JsonError = null;
      jsonTa.classList.remove("field-invalid");
      jsonErr.hidden = true;
    } catch (err) {
      jsonErr.textContent = `无法格式化：${err.message}`;
      jsonErr.hidden = false;
      jsonTa.classList.add("field-invalid");
    }
  });

  resetBtn.addEventListener("click", () => {
    state.loopOmniV4 = { ...DEFAULT_LOOP_OMNI_V4 };
    state.loopV4JsonError = null;
    jsonTa.classList.remove("field-invalid");
    jsonErr.hidden = true;
    populateLoopOmniV4UI(body, state);
    syncDepthFromLoopOmni(body, state.loopOmniV4);
    onChanged();
  });
}

function wireLoopOmniV3Events(body, state, onChanged) {
  const jsonTa = body.querySelector("#d-loop-v3-json");
  const jsonErr = body.querySelector("#d-loop-v3-json-err");
  if (!jsonTa) return;
  jsonTa.addEventListener("input", () => {
    if (state.syncingLoop) return;
    const raw = jsonTa.value.trim();
    if (!raw) {
      state.loopOmniV3 = {};
      state.loopV3JsonError = null;
      jsonTa.classList.remove("field-invalid");
      if (jsonErr) jsonErr.hidden = true;
      onChanged();
      return;
    }
    try {
      const parsed = JSON.parse(raw);
      if (!parsed || typeof parsed !== "object" || Array.isArray(parsed)) {
        throw new Error("loop_omni_v3 必须是 JSON 对象");
      }
      state.loopOmniV3 = { ...parsed };
      state.loopV3JsonError = null;
      jsonTa.classList.remove("field-invalid");
      if (jsonErr) jsonErr.hidden = true;
      syncDepthFromLoopOmni(body, state.loopOmniV3);
      onChanged();
    } catch (err) {
      state.loopV3JsonError = `loop_omni_v3 JSON 无效：${err.message}`;
      jsonTa.classList.add("field-invalid");
      if (jsonErr) {
        jsonErr.textContent = state.loopV3JsonError;
        jsonErr.hidden = false;
      }
      onChanged();
    }
  });
}

function populateLoopOmniV4UI(body, state, { skipTextarea = false } = {}) {
  const obj = state.loopOmniV4 || DEFAULT_LOOP_OMNI_V4;
  state.syncingLoop = true;
  try {
    for (const f of LOOP_V4_CORE_NUM_FIELDS) {
      const el = body.querySelector(`#d-lov4-${f.key}`);
      if (el && obj[f.key] !== undefined) el.value = String(obj[f.key]);
    }
    const ckptEl = body.querySelector("#d-lov4-ckpt_mode");
    if (ckptEl && obj.ckpt_mode !== undefined) ckptEl.value = String(obj.ckpt_mode);
    for (const bf of LOOP_V4_CORE_BOOL_FIELDS) {
      const el = body.querySelector(`#d-lov4-${bf.key}`);
      if (el) el.checked = Boolean(obj[bf.key]);
    }
    if (!skipTextarea) {
      const ta = body.querySelector("#d-loop-v4-json");
      if (ta) ta.value = JSON.stringify(obj, null, 2);
    }
  } finally {
    state.syncingLoop = false;
  }
}

function populateLoopOmniV3UI(body, state) {
  const obj = state.loopOmniV3 || {};
  state.syncingLoop = true;
  try {
    const ta = body.querySelector("#d-loop-v3-json");
    if (ta) ta.value = JSON.stringify(obj, null, 2);
  } finally {
    state.syncingLoop = false;
  }
}

function populateLoopOmniUI(body, state, { skipTextarea = false } = {}) {
  const obj = state.loopOmni || DEFAULT_LOOP_OMNI;
  state.syncingLoop = true;
  try {
    for (const f of LOOP_CORE_NUM_FIELDS) {
      const el = body.querySelector(`#d-lo-${f.key}`);
      if (el && obj[f.key] !== undefined) el.value = String(obj[f.key]);
    }
    for (const bf of LOOP_CORE_BOOL_FIELDS) {
      const el = body.querySelector(`#d-lo-${bf.key}`);
      if (el) el.checked = Boolean(obj[bf.key]);
    }
    if (!skipTextarea) {
      const ta = body.querySelector("#d-loop-json");
      if (ta) ta.value = JSON.stringify(obj, null, 2);
    }
  } finally {
    state.syncingLoop = false;
  }
}

function syncDepthFromLoopOmni(body, lo) {
  if (!lo) return;
  const p = Number(lo.prelude_layers);
  const c = Number(lo.core_layers);
  const d = Number(lo.coda_layers);
  if (Number.isInteger(p) && Number.isInteger(c) && Number.isInteger(d) && p >= 1 && c >= 1 && d >= 1) {
    const depthEl = body.querySelector("#d-f-model-depth");
    if (depthEl) depthEl.value = String(p + c + d);
  }
}

function syncArchVisibility(body, state) {
  const archEl = body.querySelector("#d-f-model-arch");
  const sec = body.querySelector("#d-loop-omni-section");
  const secV4 = body.querySelector("#d-loop-omni-v4-section");
  const secV3 = body.querySelector("#d-loop-omni-v3-section");
  const jsonErr = body.querySelector("#d-loop-json-err");
  const jsonTa = body.querySelector("#d-loop-json");
  const v4Err = body.querySelector("#d-loop-v4-json-err");
  const v4Ta = body.querySelector("#d-loop-v4-json");
  const v3Err = body.querySelector("#d-loop-v3-json-err");
  const v3Ta = body.querySelector("#d-loop-v3-json");
  if (!archEl) return;
  const arch = archEl.value;
  if (sec) sec.hidden = arch !== "loop_omni";
  if (secV4) secV4.hidden = arch !== "loop_omni_v4";
  if (secV3) secV3.hidden = arch !== "loop_omni_v3";
  if (arch !== "loop_omni") {
    state.loopJsonError = null;
    if (jsonErr) jsonErr.hidden = true;
    if (jsonTa) jsonTa.classList.remove("field-invalid");
  }
  if (arch !== "loop_omni_v4") {
    state.loopV4JsonError = null;
    if (v4Err) v4Err.hidden = true;
    if (v4Ta) v4Ta.classList.remove("field-invalid");
  }
  if (arch !== "loop_omni_v3") {
    state.loopV3JsonError = null;
    if (v3Err) v3Err.hidden = true;
    if (v3Ta) v3Ta.classList.remove("field-invalid");
  }
}

function syncDataKindVisibility(body) {
  const kindEl = body.querySelector("#d-f-data-kind");
  const wrap = body.querySelector("#d-tok-dir-wrap");
  if (!kindEl || !wrap) return;
  wrap.hidden = kindEl.value === "byte";
}

function fillForm(body, state, intent) {
  for (const spec of FIELD_SPECS) {
    const el = body.querySelector(`#${fieldId(spec)}`);
    if (!el) continue;
    let v = getPath(intent, spec.path);
    if (v === undefined && spec.default !== undefined) v = spec.default;
    if (v === undefined || v === null) el.value = "";
    else if (spec.type === "lines") el.value = (Array.isArray(v) ? v : [v]).join("\n");
    else el.value = String(v);
  }

  // 保留 train 中 WSD / Pareto β / DDP 压缩等可选字段，克隆 v0.3/v0.4 run 时不丢失
  const trainExtras = {};
  const rawTrain = intent && typeof intent.train === "object" && intent.train !== null ? intent.train : {};
  for (const k of ALLOWED_TRAIN_EXTRA_KEYS) {
    if (rawTrain[k] !== undefined) trainExtras[k] = rawTrain[k];
  }
  state.trainExtras = trainExtras;

  const arch = getPath(intent, "model.arch") || "gpt";
  const lo = getPath(intent, "model.loop_omni");
  const loV3 = getPath(intent, "model.loop_omni_v3");
  const loV4 = getPath(intent, "model.loop_omni_v4");
  if (arch === "loop_omni") {
    const picked = {};
    if (lo && typeof lo === "object") {
      for (const k of Object.keys(lo)) {
        if (LOOP_OMNI_ALLOWED_KEYS.has(k)) picked[k] = lo[k];
      }
    }
    state.loopOmni = { ...DEFAULT_LOOP_OMNI, ...picked };
    state.loopOmniV3 = null;
    state.loopOmniV4 = null;
    state.loopJsonError = null;
    state.loopV3JsonError = null;
    state.loopV4JsonError = null;
    populateLoopOmniUI(body, state);
  } else if (arch === "loop_omni_v4") {
    const picked = {};
    if (loV4 && typeof loV4 === "object") {
      for (const k of Object.keys(loV4)) {
        if (LOOP_OMNI_V4_ALLOWED_KEYS.has(k)) picked[k] = loV4[k];
      }
    }
    state.loopOmni = null;
    state.loopOmniV3 = null;
    state.loopOmniV4 = { ...DEFAULT_LOOP_OMNI_V4, ...picked };
    state.loopJsonError = null;
    state.loopV3JsonError = null;
    state.loopV4JsonError = null;
    populateLoopOmniV4UI(body, state);
  } else if (arch === "loop_omni_v3") {
    state.loopOmni = null;
    state.loopOmniV4 = null;
    state.loopOmniV3 = (loV3 && typeof loV3 === "object") ? { ...loV3 } : {};
    state.loopJsonError = null;
    state.loopV3JsonError = null;
    state.loopV4JsonError = null;
    populateLoopOmniV3UI(body, state);
  } else {
    state.loopOmni = null;
    state.loopOmniV3 = null;
    state.loopOmniV4 = null;
    state.loopJsonError = null;
    state.loopV3JsonError = null;
    state.loopV4JsonError = null;
  }

  syncArchVisibility(body, state);
  syncDataKindVisibility(body);
  syncPickerToValue(body.querySelector("#d-corpus-pick"), (body.querySelector("#d-f-data-corpus")?.value || "").trim());
  syncPickerToValue(body.querySelector("#d-tok-pick"), (body.querySelector("#d-f-data-tokenizer_dir")?.value || "").trim());
  clearFormError(body);
}

// ---------------------------------------------------------------------------
// 表单读取、内联校验与推导摘要
// ---------------------------------------------------------------------------

function makeFieldErr(message, fieldEl) {
  const err = new Error(message);
  err.fieldEl = fieldEl || null;
  return err;
}

function readForm(body, state) {
  const intent = {};
  const arch = body.querySelector("#d-f-model-arch")?.value || "gpt";
  const dataKind = body.querySelector("#d-f-data-kind")?.value || "byte";

  for (const spec of FIELD_SPECS) {
    // data.kind === "byte" 时自动清空/剔除 tokenizer_dir（避免被 src/config.py 拒收）
    if (spec.path === "data.tokenizer_dir" && dataKind === "byte") {
      continue;
    }
    const el = body.querySelector(`#${fieldId(spec)}`);
    const raw = el ? el.value.trim() : "";
    let v;

    if (spec.type === "int" || spec.type === "int-or-null") {
      if (raw === "") {
        if (spec.type === "int-or-null") {
          v = null;
        } else {
          throw makeFieldErr(`${spec.label} 不能为空`, el);
        }
      } else {
        v = Number(raw);
        if (!Number.isInteger(v)) throw makeFieldErr(`${spec.label} 必须是整数`, el);
        if (spec.min != null && v < spec.min) throw makeFieldErr(`${spec.label} 必须 >= ${spec.min}`, el);
        if (spec.max != null && v > spec.max) throw makeFieldErr(`${spec.label} 必须 <= ${spec.max}`, el);
      }
    } else if (spec.type === "float") {
      if (raw === "") throw makeFieldErr(`${spec.label} 不能为空`, el);
      v = Number(raw);
      if (!Number.isFinite(v)) throw makeFieldErr(`${spec.label} 必须是数字`, el);
      const allowZeroWarmdown = (
        spec.path === "train.warmdown_ratio"
        && state.trainExtras
        && state.trainExtras.lr_schedule
        && state.trainExtras.lr_schedule !== "linear"
      );
      const exclMin = Boolean(spec.exclusiveMin) && !allowZeroWarmdown;
      if (spec.min != null && (exclMin ? v <= spec.min : v < spec.min)) {
        throw makeFieldErr(`${spec.label} 必须 ${exclMin ? ">" : ">="} ${spec.min}`, el);
      }
      if (spec.max != null && (spec.exclusiveMax ? v >= spec.max : v > spec.max)) {
        throw makeFieldErr(`${spec.label} 必须 ${spec.exclusiveMax ? "<" : "<="} ${spec.max}`, el);
      }
    } else if (spec.type === "text-or-null") {
      v = raw === "" ? null : raw;
      if (spec.path === "data.tokenizer_dir" && (dataKind === "bpe" || dataKind === "mm_v3") && !v) {
        throw makeFieldErr(`分词方式为 ${dataKind} 时必须填写或选择词表目录 (tokenizer_dir)`, el);
      }
    } else if (spec.type === "lines") {
      v = el.value.split("\n").map((s) => s.trim()).filter(Boolean);
      if (!v.length) throw makeFieldErr(`${spec.label} 不能为空（至少一行）`, el);
    } else {
      if (raw === "") throw makeFieldErr(`${spec.label} 不能为空`, el);
      v = raw;
    }
    setPath(intent, spec.path, v);
  }

  // arch === "loop_omni" 时携带校验后的 loop_omni；arch === "gpt" 时绝不携带
  if (arch === "loop_omni") {
    if (state.loopJsonError) {
      throw makeFieldErr(state.loopJsonError, body.querySelector("#d-loop-json"));
    }
    const lo = { ...DEFAULT_LOOP_OMNI, ...(state.loopOmni || {}) };
    for (const f of LOOP_CORE_NUM_FIELDS) {
      const el = body.querySelector(`#d-lo-${f.key}`);
      const raw = el ? el.value.trim() : "";
      const v = Number(raw);
      if (raw === "" || !Number.isFinite(v)) {
        throw makeFieldErr(`${f.label} 不能为空`, el);
      }
      if (f.type === "int" && !Number.isInteger(v)) {
        throw makeFieldErr(`${f.label} 必须是整数`, el);
      }
      if (f.min != null && v < f.min) {
        throw makeFieldErr(`${f.label} 必须 >= ${f.min}`, el);
      }
      if (f.max != null && v > f.max) {
        throw makeFieldErr(`${f.label} 必须 <= ${f.max}`, el);
      }
      if (f.step === 16 && v % 16 !== 0) {
        throw makeFieldErr(`${f.label} 必须是 16 的倍数`, el);
      }
      lo[f.key] = v;
    }
    for (const bf of LOOP_CORE_BOOL_FIELDS) {
      const el = body.querySelector(`#d-lo-${bf.key}`);
      if (el) lo[bf.key] = Boolean(el.checked);
    }
    const sumLayers = lo.prelude_layers + lo.core_layers + lo.coda_layers;
    if (sumLayers !== intent.model.depth) {
      throw makeFieldErr(
        `prelude_layers (${lo.prelude_layers}) + core_layers (${lo.core_layers}) + coda_layers (${lo.coda_layers}) = ${sumLayers}，必须等于 model.depth (${intent.model.depth})`,
        body.querySelector("#d-f-model-depth"),
      );
    }
    if (lo.moe_routed_pc < lo.moe_topk) {
      throw makeFieldErr("moe_routed_pc 不能小于 moe_topk", body.querySelector("#d-lo-moe_routed_pc"));
    }
    if (lo.moe_routed_core < lo.moe_topk) {
      throw makeFieldErr("moe_routed_core 不能小于 moe_topk", body.querySelector("#d-lo-moe_routed_core"));
    }
    if (lo.loop_train_min > 0 || lo.loop_train_max > 0) {
      if (lo.loop_train_min < 1 || lo.loop_train_min > lo.loop_steps) {
        throw makeFieldErr(
          `启用随机深度时须满足 1 <= loop_train_min (${lo.loop_train_min}) <= loop_steps (${lo.loop_steps})`,
          body.querySelector("#d-lo-loop_train_min"),
        );
      }
      if (lo.loop_train_max < lo.loop_steps) {
        throw makeFieldErr(
          `启用随机深度时须满足 loop_train_max (${lo.loop_train_max}) >= loop_steps (${lo.loop_steps})`,
          body.querySelector("#d-lo-loop_train_max"),
        );
      }
    }
    if (lo.loop_train_decay >= 1) {
      throw makeFieldErr(
        `几何衰减率 loop_train_decay (${lo.loop_train_decay}) 必须在 [0, 1) 范围内`,
        body.querySelector("#d-lo-loop_train_decay"),
      );
    }
    if (lo.loop_train_decay > 0) {
      if (lo.loop_train_min < 1 || lo.loop_train_min > lo.loop_steps || lo.loop_train_max < lo.loop_steps || lo.loop_train_max <= lo.loop_train_min) {
        throw makeFieldErr(
          `启用几何衰减分布 (λ=${lo.loop_train_decay}) 时须满足 1 <= loop_train_min <= loop_steps <= loop_train_max 且 max > min`,
          body.querySelector("#d-lo-loop_train_decay"),
        );
      }
    }
    const jsonTa = body.querySelector("#d-loop-json");
    if (!Number.isInteger(lo.mla_rope_dim) || lo.mla_rope_dim < 0 || lo.mla_rope_dim % 16 !== 0) {
      throw makeFieldErr("mla_rope_dim 必须是 >= 0 的 16 倍数", jsonTa);
    }
    if (!Number.isInteger(lo.moe_shared) || lo.moe_shared < 0) {
      throw makeFieldErr("moe_shared 必须是 >= 0 的整数", jsonTa);
    }
    if (!Number.isInteger(lo.moe_shared_dim) || lo.moe_shared_dim < 16 || lo.moe_shared_dim % 16 !== 0) {
      throw makeFieldErr("moe_shared_dim 必须是 >= 16 的 16 倍数", jsonTa);
    }
    if (!Number.isInteger(lo.moe_routed_dim) || lo.moe_routed_dim < 16 || lo.moe_routed_dim % 16 !== 0) {
      throw makeFieldErr("moe_routed_dim 必须是 >= 16 的 16 倍数", jsonTa);
    }
    if (typeof lo.muon_clip_tau !== "number" || !Number.isFinite(lo.muon_clip_tau) || lo.muon_clip_tau < 0) {
      throw makeFieldErr("muon_clip_tau 必须 >= 0", jsonTa);
    }
    if (typeof lo.router_bias_lr !== "number" || !Number.isFinite(lo.router_bias_lr) || lo.router_bias_lr < 0) {
      throw makeFieldErr("router_bias_lr 必须 >= 0", jsonTa);
    }
    if (typeof lo.core_lr_scale !== "number" || !Number.isFinite(lo.core_lr_scale) || lo.core_lr_scale <= 0 || lo.core_lr_scale > 2) {
      throw makeFieldErr("core_lr_scale 必须在 (0, 2] 范围内", body.querySelector("#d-lo-core_lr_scale"));
    }
    if (typeof lo.infi_beta !== "number" || !Number.isFinite(lo.infi_beta) || lo.infi_beta <= 0 || lo.infi_beta > 1) {
      throw makeFieldErr("infi_beta 必须在 (0, 1] 范围内", body.querySelector("#d-lo-infi_beta"));
    }
    if (!Number.isInteger(lo.loop_train_peak) || lo.loop_train_peak < 0) {
      throw makeFieldErr("loop_train_peak 必须是 >= 0 的整数", body.querySelector("#d-lo-loop_train_peak"));
    }
    if (lo.loop_train_peak > 0 && (lo.loop_train_decay <= 0 || lo.loop_train_peak < lo.loop_train_min || lo.loop_train_peak > lo.loop_train_max)) {
      throw makeFieldErr("启用对称峰值 (loop_train_peak > 0) 须启用 λ>0 且满足 min <= peak <= max", body.querySelector("#d-lo-loop_train_peak"));
    }
    if (typeof lo.anchor_orth_decay !== "number" || !Number.isFinite(lo.anchor_orth_decay) || lo.anchor_orth_decay < 0 || lo.anchor_orth_decay >= 1) {
      throw makeFieldErr("anchor_orth_decay 必须在 [0, 1) 范围内", body.querySelector("#d-lo-anchor_orth_decay"));
    }
    if (!Number.isInteger(lo.moe_core_shared_dim) || (lo.moe_core_shared_dim !== 0 && (lo.moe_core_shared_dim < 16 || lo.moe_core_shared_dim % 16 !== 0))) {
      throw makeFieldErr("moe_core_shared_dim 必须为 0 或 >= 16 的 16 倍数", jsonTa);
    }
    if (!Number.isInteger(lo.moe_core_routed_dim) || (lo.moe_core_routed_dim !== 0 && (lo.moe_core_routed_dim < 16 || lo.moe_core_routed_dim % 16 !== 0))) {
      throw makeFieldErr("moe_core_routed_dim 必须为 0 或 >= 16 的 16 倍数", jsonTa);
    }
    if (!Number.isInteger(lo.pkm_grid) || lo.pkm_grid < 0 || (lo.pkm_grid > 0 && lo.pkm_grid < 8)) {
      throw makeFieldErr("pkm_grid 必须为 0 或 >= 8 的整数", body.querySelector("#d-lo-pkm_grid"));
    }
    if (!Number.isInteger(lo.pkm_val_dim) || lo.pkm_val_dim < 16 || lo.pkm_val_dim % 16 !== 0) {
      throw makeFieldErr("pkm_val_dim 必须是 >= 16 的 16 倍数", jsonTa);
    }
    if (!Number.isInteger(lo.pkm_topk) || lo.pkm_topk < 2 || lo.pkm_topk % 2 !== 0 || (lo.pkm_grid > 0 && lo.pkm_topk > 2 * lo.pkm_grid * lo.pkm_grid)) {
      throw makeFieldErr("pkm_topk 必须是 >= 2 的偶数且 <= 2*pkm_grid^2", jsonTa);
    }
    if (typeof lo.pkm_bias_lr !== "number" || !Number.isFinite(lo.pkm_bias_lr) || lo.pkm_bias_lr < 0) {
      throw makeFieldErr("pkm_bias_lr 必须 >= 0", body.querySelector("#d-lo-pkm_bias_lr"));
    }
    intent.model.loop_omni = lo;
  } else if (arch === "loop_omni_v4") {
    if (state.loopV4JsonError) {
      throw makeFieldErr(state.loopV4JsonError, body.querySelector("#d-loop-v4-json"));
    }
    const lo4 = { ...DEFAULT_LOOP_OMNI_V4, ...(state.loopOmniV4 || {}) };
    for (const f of LOOP_V4_CORE_NUM_FIELDS) {
      const el = body.querySelector(`#d-lov4-${f.key}`);
      const raw = el ? el.value.trim() : "";
      const v = Number(raw);
      if (raw === "" || !Number.isFinite(v)) {
        throw makeFieldErr(`${f.label} 不能为空`, el);
      }
      if (f.type === "int" && !Number.isInteger(v)) {
        throw makeFieldErr(`${f.label} 必须是整数`, el);
      }
      if (f.min != null && v < f.min) {
        throw makeFieldErr(`${f.label} 必须 >= ${f.min}`, el);
      }
      if (f.max != null && v > f.max) {
        throw makeFieldErr(`${f.label} 必须 <= ${f.max}`, el);
      }
      lo4[f.key] = v;
    }
    const ckptEl = body.querySelector("#d-lov4-ckpt_mode");
    if (ckptEl) lo4.ckpt_mode = String(ckptEl.value);
    for (const bf of LOOP_V4_CORE_BOOL_FIELDS) {
      const el = body.querySelector(`#d-lov4-${bf.key}`);
      if (el) lo4[bf.key] = Boolean(el.checked);
    }
    const sumLayers = lo4.prelude_layers + lo4.core_layers + lo4.coda_layers;
    if (sumLayers !== intent.model.depth) {
      throw makeFieldErr(
        `prelude_layers (${lo4.prelude_layers}) + core_layers (${lo4.core_layers}) + coda_layers (${lo4.coda_layers}) = ${sumLayers}，必须等于 model.depth (${intent.model.depth})`,
        body.querySelector("#d-f-model-depth"),
      );
    }
    if (!LOOP_V4_VALID_CKPT_MODES.has(lo4.ckpt_mode)) {
      throw makeFieldErr(
        `ckpt_mode 仅支持 none / kda / deep3 / kda+deep3 / all，得到 ${lo4.ckpt_mode}`,
        ckptEl || body.querySelector("#d-loop-v4-json"),
      );
    }
    if (lo4.anchor_orth_decay !== 0) {
      throw makeFieldErr("loop_omni_v4 要求 anchor_orth_decay 锁定为 0.0", body.querySelector("#d-loop-v4-json"));
    }
    if (lo4.d_raw !== 2 * intent.model.head_dim) {
      throw makeFieldErr(
        `loop_omni_v4 要求 d_raw (${lo4.d_raw}) 等于 2 * head_dim (${2 * intent.model.head_dim})`,
        body.querySelector("#d-loop-v4-json"),
      );
    }
    if (lo4.l2_page_min_slots > lo4.l2_page_max_slots) {
      throw makeFieldErr(
        `l2_page_min_slots (${lo4.l2_page_min_slots}) 不能大于 l2_page_max_slots (${lo4.l2_page_max_slots})`,
        body.querySelector("#d-lov4-l2_page_min_slots"),
      );
    }
    if (lo4.loop_target_depth <= 0 || lo4.loop_target_depth > lo4.loop_max_steps) {
      throw makeFieldErr(
        `loop_target_depth (${lo4.loop_target_depth}) 必须在 (0, loop_max_steps=${lo4.loop_max_steps}] 范围内`,
        body.querySelector("#d-lov4-loop_target_depth"),
      );
    }
    intent.model.loop_omni_v4 = lo4;
  } else if (arch === "loop_omni_v3") {
    if (state.loopV3JsonError) {
      throw makeFieldErr(state.loopV3JsonError, body.querySelector("#d-loop-v3-json"));
    }
    intent.model.loop_omni_v3 = { ...(state.loopOmniV3 || {}) };
  }

  if (state.trainExtras && typeof state.trainExtras === "object") {
    for (const k of ALLOWED_TRAIN_EXTRA_KEYS) {
      if (state.trainExtras[k] !== undefined && intent.train[k] === undefined) {
        intent.train[k] = state.trainExtras[k];
      }
    }
  }

  return intent;
}

function startOptions(body) {
  const device = body.querySelector("#d-device").value;
  const maxEl = body.querySelector("#d-max-steps");
  const raw = maxEl.value.trim();
  const maxSteps = raw === "" ? null : Number(raw);
  if (maxSteps !== null && (!Number.isInteger(maxSteps) || maxSteps < 1)) {
    throw makeFieldErr("冒烟步数必须是 >= 1 的整数", maxEl);
  }
  return { device, max_steps: maxSteps };
}

function updateHintsAndJson(body, state) {
  // 模型维度推导摘要
  const mHint = body.querySelector("#d-model-hint");
  if (mHint) {
    const depth = Number(body.querySelector("#d-f-model-depth")?.value);
    const ratio = Number(body.querySelector("#d-f-model-aspect_ratio")?.value);
    const hd = Number(body.querySelector("#d-f-model-head_dim")?.value);
    const arch = body.querySelector("#d-f-model-arch")?.value || "gpt";
    if (Number.isInteger(depth) && depth >= 1 && Number.isInteger(ratio) && ratio >= 1 && Number.isInteger(hd) && hd >= 8) {
      const base = depth * ratio;
      const nEmbd = Math.ceil(base / hd) * hd;
      const nHead = Math.floor(nEmbd / hd);
      const isLoopFamily = arch === "loop_omni" || arch === "loop_omni_v3" || arch === "loop_omni_v4";
      const warn = isLoopFamily && (nEmbd % 16 !== 0 || hd % 16 !== 0)
        ? `（⚠ ${arch} 要求 n_embd 与 head_dim 均为 16 的倍数）`
        : "";
      mHint.textContent = `推导宽度：n_embd = ${nEmbd} · n_head = ${nHead}${warn}`;
    } else {
      mHint.textContent = "";
    }
  }

  // Loop-Omni 层数同步摘要
  const loHint = body.querySelector("#d-loop-sync-hint");
  if (loHint && state.loopOmni) {
    const p = Number(body.querySelector("#d-lo-prelude_layers")?.value);
    const c = Number(body.querySelector("#d-lo-core_layers")?.value);
    const d = Number(body.querySelector("#d-lo-coda_layers")?.value);
    const steps = Number(body.querySelector("#d-lo-loop_steps")?.value);
    const loMin = Number(body.querySelector("#d-lo-loop_train_min")?.value);
    const loMax = Number(body.querySelector("#d-lo-loop_train_max")?.value);
    const loPeak = Number(body.querySelector("#d-lo-loop_train_peak")?.value);
    const loDecay = Number(body.querySelector("#d-lo-loop_train_decay")?.value);
    const depth = Number(body.querySelector("#d-f-model-depth")?.value);
    if (Number.isInteger(p) && Number.isInteger(c) && Number.isInteger(d) && Number.isInteger(steps)) {
      const sum = p + c + d;
      const eff = p + c * steps + d;
      const match = sum === depth ? `已同步 model.depth=${depth}` : `⚠ 与 model.depth=${depth} 不一致`;
      let randNote = "";
      if (Number.isFinite(loDecay) && loDecay > 0) {
        const validBounds = loDecay < 1 && Number.isInteger(loMin) && Number.isInteger(loMax) && loMin >= 1 && loMin <= steps && steps <= loMax && loMax > loMin;
        if (Number.isInteger(loPeak) && loPeak > 0) {
          randNote = (validBounds && loMin <= loPeak && loPeak <= loMax)
            ? ` · 对称峰值=${loPeak} [${loMin}, ${loMax}], λ=${loDecay}`
            : " · ⚠ 对称峰值须满足 min <= peak <= max 且 0<λ<1";
        } else {
          randNote = validBounds
            ? ` · 几何递减 [${loMin}, ${loMax}], λ=${loDecay}`
            : " · ⚠ 启用 λ>0 须满足 0<λ<1 且 1 <= loop_train_min <= loop_steps <= loop_train_max 且 max > min";
        }
      } else if (Number.isInteger(loMin) && Number.isInteger(loMax) && (loMin > 0 || loMax > 0)) {
        randNote = (loMin >= 1 && loMin <= steps && steps <= loMax)
          ? ` · 训练随机 R∈[${loMin}, ${loMax}]`
          : " · ⚠ 须满足 1 <= loop_train_min <= loop_steps <= loop_train_max";
      }
      loHint.textContent = `拓扑 P(${p}) + C(${c}) + D(${d}) = ${sum}（${match}）· 等效展开 ${eff} 层${randNote}`;
    } else {
      loHint.textContent = "";
    }
  }

  // Loop-Omni v0.4.0 层数同步摘要
  const lo4Hint = body.querySelector("#d-loop-v4-sync-hint");
  if (lo4Hint && state.loopOmniV4) {
    const p = Number(body.querySelector("#d-lov4-prelude_layers")?.value);
    const c = Number(body.querySelector("#d-lov4-core_layers")?.value);
    const d = Number(body.querySelector("#d-lov4-coda_layers")?.value);
    const maxR = Number(body.querySelector("#d-lov4-loop_max_steps")?.value);
    const tgtD = Number(body.querySelector("#d-lov4-loop_target_depth")?.value);
    const depth = Number(body.querySelector("#d-f-model-depth")?.value);
    if (Number.isInteger(p) && Number.isInteger(c) && Number.isInteger(d)) {
      const sum = p + c + d;
      const match = sum === depth ? `已同步 model.depth=${depth}` : `⚠ 与 model.depth=${depth} 不一致`;
      lo4Hint.textContent = `v0.4.0 拓扑 P(${p}) + C(${c}) + D(${d}) = ${sum}（${match}）· 自适应深度 R∈[0, ${maxR}]（target=${tgtD}）`;
    } else {
      lo4Hint.textContent = "";
    }
  }

  // 训练步数推导摘要
  const tHint = body.querySelector("#d-train-hint");
  if (tHint) {
    const total = Number(body.querySelector("#d-f-train-total_tokens")?.value);
    const batch = Number(body.querySelector("#d-f-train-batch_tokens")?.value);
    const seq = Number(body.querySelector("#d-f-model-sequence_len")?.value);
    const mbs = Number(body.querySelector("#d-f-train-micro_batch_size")?.value);
    if (total > 0 && batch > 0 && seq > 0 && mbs > 0) {
      const msgs = [];
      if (total % batch === 0) msgs.push(`总步数 ${(total / batch).toLocaleString()} 步`);
      else msgs.push("⚠ total_tokens 需为 batch_tokens 整数倍");
      if (batch % seq !== 0) {
        msgs.push("⚠ batch_tokens 需为 sequence_len 整数倍");
      } else {
        const rpb = batch / seq;
        if (rpb % mbs === 0) msgs.push(`梯度累积 ${rpb / mbs} 步（每批 ${rpb} 行）`);
        else msgs.push(`⚠ batch_tokens/sequence_len (${rpb}) 需为 micro_batch_size 整数倍`);
      }
      tHint.textContent = msgs.join(" · ");
    } else {
      tHint.textContent = "";
    }
  }

  // intent JSON 预览
  const pre = body.querySelector("#d-json");
  if (!pre) return;
  try {
    pre.textContent = JSON.stringify(readForm(body, state), null, 2);
    pre.classList.remove("err");
  } catch (e) {
    pre.textContent = `（表单未就绪：${e.message}）`;
    pre.classList.add("err");
  }
}

function showPreviewErr(preview, msg) {
  preview.textContent = msg;
  preview.classList.remove("muted");
  preview.classList.add("err");
}

function showFormError(body, msg, fieldEl) {
  const errBox = body.querySelector("#d-form-error");
  if (errBox) {
    errBox.textContent = msg;
    errBox.hidden = false;
  }
  clearFieldErrors(body);
  if (fieldEl) {
    fieldEl.classList.add("field-invalid");
    if (fieldEl.scrollIntoView) fieldEl.scrollIntoView({ behavior: "smooth", block: "center" });
    if (fieldEl.focus) fieldEl.focus({ preventScroll: true });
  } else if (errBox && errBox.scrollIntoView) {
    errBox.scrollIntoView({ behavior: "smooth", block: "nearest" });
  }
}

function clearFormError(body) {
  const errBox = body.querySelector("#d-form-error");
  if (errBox) {
    errBox.textContent = "";
    errBox.hidden = true;
  }
  clearFieldErrors(body);
}

function clearFieldErrors(body) {
  for (const el of body.querySelectorAll(".field-invalid")) {
    el.classList.remove("field-invalid");
  }
}

function highlightFieldError(body, msg) {
  clearFieldErrors(body);
  const found = [];
  for (const spec of FIELD_SPECS) {
    const seg = spec.path.split(".")[0];
    const leaf = spec.path.split(".").pop();
    const hit = msg.includes(spec.path) || (msg.startsWith(`${seg}:`) && msg.includes(leaf));
    if (hit) {
      const el = body.querySelector(`#${fieldId(spec)}`);
      if (el) found.push(el);
    }
  }
  if (msg.includes("loop_omni_v4")) {
    for (const f of LOOP_V4_CORE_NUM_FIELDS) {
      if (msg.includes(f.key)) {
        const el = body.querySelector(`#d-lov4-${f.key}`);
        if (el) found.push(el);
      }
    }
    if (!found.length) {
      const ta = body.querySelector("#d-loop-v4-json");
      if (ta) found.push(ta);
    }
  } else if (msg.includes("loop_omni_v3")) {
    const ta = body.querySelector("#d-loop-v3-json");
    if (ta) found.push(ta);
  } else if (msg.includes("loop_omni")) {
    for (const f of LOOP_CORE_NUM_FIELDS) {
      if (msg.includes(f.key)) {
        const el = body.querySelector(`#d-lo-${f.key}`);
        if (el) found.push(el);
      }
    }
    if (!found.length) {
      const ta = body.querySelector("#d-loop-json");
      if (ta) found.push(ta);
    }
  }
  if (!found.length) return;
  for (const el of found) el.classList.add("field-invalid");
  if (found[0].scrollIntoView) found[0].scrollIntoView({ behavior: "smooth", block: "center" });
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

// ---------------------------------------------------------------------------
// 续训 Tab
// ---------------------------------------------------------------------------

async function renderResumeTab(box, { isAlive, isQueueBusy }) {
  box.innerHTML = '<div class="drawer-loading">正在加载可续训列表…</div>';
  let data;
  try {
    data = await getJSON("/api/resume-candidates");
  } catch (e) {
    if (!isAlive()) return;
    box.innerHTML = "";
    const err = document.createElement("div");
    err.className = "form-error";
    err.textContent = `加载失败：${e.message}`;
    box.appendChild(err);
    return;
  }
  if (!isAlive()) return;

  box.innerHTML = "";
  const grid = document.createElement("div");
  grid.className = "f-grid";
  box.appendChild(grid);

  const hint = document.createElement("div");
  hint.className = "sub";
  hint.textContent = "选择要接着训练的 run（从最新检查点继续，运行至计划总步数）。";
  grid.appendChild(hint);

  const items = Array.isArray(data && data.items) ? data.items : [];
  if (!items.length) {
    const empty = document.createElement("div");
    empty.className = "empty-hint";
    empty.textContent = "（没有可续训的 run——需要已有检查点且未跑满）";
    grid.appendChild(empty);
    return;
  }

  const actionText = isQueueBusy ? "加入队列" : "立即续训";
  const list = document.createElement("div");
  list.className = "rows";
  for (const it of items) {
    const row = document.createElement("div");
    row.className = "row-item";
    const wrap = document.createElement("span");
    wrap.className = "grow";
    const b = document.createElement("b");
    b.textContent = it.name;
    const sub = document.createElement("div");
    sub.className = "sub tabular";
    const parts = [
      `${it.last_step ?? "—"}/${it.total_steps ?? "—"} 步`,
      `检查点 ${it.checkpoints} 个`,
    ];
    if (it.mtime != null) parts.push(timeAgo(it.mtime));
    sub.textContent = parts.join(" · ");
    wrap.append(b, sub);

    const btn = document.createElement("button");
    btn.type = "button";
    btn.className = "btn small primary";
    btn.textContent = actionText;
    btn.onclick = async () => {
      if (btn.disabled) return;
      btn.disabled = true;
      btn.textContent = "提交中…";
      try {
        const res = await postJSON(`/api/run/${encodeURIComponent(it.name)}/resume`);
        if (!isAlive()) return;
        const item = res.item || {};
        if (item.status === "running") {
          toast(`已续训：${it.name}`);
          closeDrawer(true);
          onStarted(it.name);
        } else if (item.status === "queued") {
          toast("已加入队列：当前有训练在运行，空闲时自动开始");
          closeDrawer(true);
        } else {
          toast(`提交失败：${item.error || "未知错误"}`, "error");
          btn.disabled = false;
          btn.textContent = actionText;
        }
      } catch (e) {
        if (!isAlive()) return;
        toast(`续训失败：${e.message}`, "error");
        btn.disabled = false;
        btn.textContent = actionText;
      }
    };
    row.append(wrap, btn);
    list.appendChild(row);
  }
  grid.appendChild(list);
}
