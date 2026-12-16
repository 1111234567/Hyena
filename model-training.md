# model-training — 主文档

> **本文件规定** ｜ 用途：描述本项目此刻的设计与现状
> 写：现状 + 设计 ｜ 不写：历史变更（→ `CHANGELOG.md`）
> 维护：随实现推进更新 ｜ 真源：设计与现状的唯一真源

---

## 定位

从零自写的 LLM 模型训练平台（PyTorch）。参考别人的开源实现，主体自写。

## 参考资料

| 项目 | 位置 | 说明 |
|------|------|------|
| nanochat | 本地 `E:\nanochat` | Karpathy 的极简 LLM 训练实现；架构主体在 `nanochat/gpt.py`（CausalSelfAttention / MLP / Block / GPT） |
| modded-nanogpt | `github.com/KellerJordan/modded-nanogpt` | 社区 speedrun 竞技场；数十项已验证的架构/算法改进清单 |
| torchtitan | `github.com/pytorch/torchtitan` | Meta 官方预训练平台；多卡并行 / NVFP4 低精度训练 / loss 对比工具 |
| flash-linear-attention | `github.com/fla-org/flash-linear-attention` | 线性注意力等新兴架构的高效实现 |

## 设计

### 总体架构

项目分两层：**模型层**（被设计调试的模型架构）与**基座层**（其余一切）。

模型层由 `src/model.py`（基线 GPT）与 `src/loop_omni.py`（Loop-Omni-∞ 模型族）承载，装的是被反复迭代的架构本身——结构定义、前向（loss 计算）、采样。基座层承载其余全部——配置、数据、训练、评估、检查点、运行记录、控制台——并保证一条纪律：**新增一个模型架构，只需新增/修改模型侧并在配置与装配工厂接入，基座其余主干流程不变**。

分界判断原则：某个组件会不会随模型架构的调整而改变？会，归模型侧；不会，归基座侧。基座对模型的使用完全通过下文的「模型契约」，不依赖任何其他假设。

### 一次训练的装配流程

```
python -m src.train --config configs/<配置名>.json
  1. config      载入意图配置 → 推导完整配置 → 校验（不合法立即报错）
  2. common      设备探测 / 计算精度 / 随机种子
  3. experiment  建 run 目录；写入配置快照 + 环境信息 + 意图原文 + 进程信息
  4. dataset     语料读取 → 分词 → 离线分片（带缓存）
  5. dataloader  顺序窗口流 → 批次流（携带位置状态）
  6. model       build_model(config)   （唯一来自模型侧的调用）
  7. optim       参数分组 → 优化器与学习率调度
  8. train 循环  步进 / 周期评估 / 检查点 / 采样 / 指标记录 / 停止检查
  9. 收尾        最终检查点 + 摘要 + 终态事件（exit）
```

### 模块清单

| 模块 | 职责 | 关键接口 |
|---|---|---|
| `src/config.py` | 配置三层（意图 → 推导 → 快照）与纯 Python 22 项 `DEFAULT_LOOP_OMNI_PARAMS` 严格白名单校验（零 `torch` 依赖） | `load_config(path)` / `derive()` |
| `src/common.py` | 设备探测、计算精度开关、随机种子、计时 | `COMPUTE_DTYPE` / `seed_all()` |
| `src/experiment.py` | run 目录、指标记录（jsonl）、日志、控制协议（stop.flag） | `RunLogger.create()` |
| `src/tokenizer.py` | 分词器加载工厂（byte / bpe 两种实现） | `load_tokenizer(kind, dir)` |
| `src/bpe.py` | 自实现 byte-level BPE & 两阶段 SuperBPE（训练 / 编码含 Dropout / 存储 / 独立单数字切分） | `BPETokenizer.train()` / `.load()` |
| `src/_bpe_native.py` / `.cpp` | MSVC C++17 BPE 合并与 Stage-2 展开原生加速（可选，失败自动回退纯 Python） | `train_stage()` / `train_stage2_from_chunks()` |
| `src/corpus_io.py` | 统一语料发现与流式读取（`.jsonl` / `.jsonl.gz` / `.parquet` + MNBVC） | `iter_corpus_files()` / `iter_texts_from_file()` |
| `src/tok_encode.py` | BPE 批量编码入口（`.jsonl` / `.jsonl.gz` / `.parquet` → npy，多进程并行） | `python -m src.tok_encode` |
| `src/tok_train.py` | BPE / SuperBPE 词表训练入口（多域语料均衡抽样 + 实时 `progress.json`） | `python -m src.tok_train` |
| `scripts/prepare_50m_mix.py` | 50M 四域均衡 SuperBPE-64k 语料打包（Schema 预检 / 去污 / 自然切块 / 256 槽蓄水池交错 / 五道 `mix_manifest.json` 门禁） | `build_mix()` / `split_long_doc_natural()` |
| `scripts/calibrate_voi.py` | 独立后训 VoI 校准工具（冻结完训 Loop-Omni v2 主干，建议 `--lr 1e-3` 拟合 514 参 `VoIHead` 并原子落盘 `<ckpt>.voi.pt`，零拖累预训） | `VoIHead` / `calibrate_voi_from_model()` |
| `src/dataset.py` | 语料 → 分词 → uint16 分片（离线管线） | `prepare_corpus()` |
| `src/dataloader.py` | 文档流顺序切窗（`TokenStream` 零丢弃精确恢复）+ 双缓冲 pinned CPU→GPU 异步预取（`AsyncCudaPrefetcher`） | `TokenStream.next_batch()` / `AsyncCudaPrefetcher` |
| `src/model.py` | 基线 GPT（模型层样板，含分块交叉熵与生成基座） | `build_model(config)` |
| `src/loop_omni.py` | Loop-Omni v2（Arm 7b 极简纯核，1,304 行）：三明治 `(P,C,D)` / 3:1 `KDA:MLA` / C3 文档块对角掩码 / 收缩锚点 `0.5*(h+e)` / `InfiLoop` 双保险 / 单相 `IsoExp MoE`（软地板差分路由 + `tot>=4*N_r` 护栏）/ 纯净 MLA（`muon_clip_tau=0` 热路径短路）/ Core 非嵌套重计算 + 重算期 `record_stats` 屏蔽 | `build_loop_omni_model()` / `diagnostic_stats()` |
| `src/kda_nvrtc.py` | 零外依 NVRTC CUDA C++ KDA 前/反向递归核（`float2` 载入 / 可配 `CKPT_STEP` 8 或 16 / 0B spill / CPU 回退） | `kda_recurrence()` / `get_kda_kernel_info()` |
| `src/moe_nvrtc.py` | 零外依 NVRTC MoE 核（零同步 `scatter_add_+cumsum` 计数偏移 / PTX `mma.sync` Grouped BF16 GEMM / 融合 SwiGLU） | `expert_counts_and_offsets()` / `grouped_swiglu_nvrtc()` |
| `src/fused_ops_nvrtc.py` | 零外依 NVRTC 核心融合算子（分块在线 Softmax CE / k=4 因果深度卷积+SiLU / AnchorRMSNorm） | `fused_cross_entropy_linear()` / `fused_anchor_rmsnorm()` |
| `src/fp8.py` | 线性层 FP8 动态缩放矩阵乘（实验路径） | `fp8_linear(x, weight)` |
| `src/optim.py` | 参数分组（AdamW 与 5 组白/黑名单 `NorMuon`）、批量 `bmm` Polar Express + `_foreach` CWD + CUDA 全组 `_fused_adamw_`（含 `adamw_ctrl wd=0.01`） | `build_optimizer()` / `MUON_ALLOWED_LEAVES` |
| `src/checkpoint.py` | 检查点：原子保存 / 加载（含数据位置、RNG 与 `_EXEC_EQUIV_FIELDS` 等价微批放行、`_LOOP_OMNI_ADDED_DEFAULTS` 兼容） | `save_checkpoint()` / `assert_matches()` |
| `src/evaluate.py` | 验证集 bpb 计算（支持可选 `loop_steps` 多深度透传）、采样输出 | `evaluate_bpb()` |
| `src/train.py` | 训练循环与 CLI 入口（WDDM 多 `R` 共享池 `CUDAGraph`、v2 健康探针与熔断、等效层数归一化 WDDM / `[WDDM-EXT-CONTENTION]` 判定、`step_record['loop_steps']`、`--micro-batch-size`/`--grad-checkpoint`/`--no-cuda-graph`） | `python -m src.train` |
| `src/sample.py` | 从检查点采样 / 评估（薄入口） | `python -m src.sample` |
| `src/generate.py` | 从检查点续写生成（简易推理入口；stdout 单行 JSON / `--stream` 事件流） | `python -m src.generate` |
| `src/activity.py` | 作业活性：进程快照 + 命令行解析 + 三源合并（进度 / 速率 / 预计完成） | `snapshot()` |
| `src/compare.py` | 对比数据组装（序列 / 摘要〔`train_time_s` 对齐 `dt_s` 累加〕/ 配置差异；纯函数） | `build_comparison()` |
| `src/monitor.py` | 资源监视采样（CPU / 内存 / 进程 IO / 磁盘；Win32 ctypes） | `MonitorSampler.sample()` |
| `src/files.py` | 文件资源管理：四资产域白名单（列目录 / 打开 / 删除） | `list_dir()` / `delete_file()` |
| `src/queue.py` | 训练队列（排队 / 重排 / 泵 / 持久化） | `TrainingQueue` |
| `src/dashboard.py` | 控制台后端（零 `torch` 懒加载、`_FileLRUCache` + gzip 缓存、GPU 浮点兼容、流式生成断连清理） | `python -m src.dashboard` |
| `src/stream.py` | 控制台推送流：per-客户端消息序列（编号 / 缺口重发 / 过期 `rebuild` 标记）+ 流式 gzip 封装 | `StreamHub` / `ClientSession` |
| `src/console_data.py` | 控制台数据域：数据源登记 / 编码产物 / 词表 / 磁盘 / 阶段推导 | `scan_derived()` / `stages_overview()` |
| `src/jobs.py` | 作业控制：游离启动 / 停止 / 强杀（进程树）；训练 + 编码 + 词表 | `start_training()` / `start_encode()` |

### 模型契约

基座与模型之间的全部界面只有四条约定：

```python
# 模型模块（src/model.py 与 src/loop_omni.py）只需满足四条：
① build_model(config) -> nn.Module          # 构造期完成参数初始化
② forward(idx, targets=None) -> (logits, loss)
   # idx 为 [B, T] int64；targets 存在时 loss 为 fp32 标量（均值），否则为 None
③ generate(idx, max_new_tokens, temperature=1.0, top_k=None) -> [B, T+new]
   # 流式版本 generate_iter(...)：同一条采样过程逐 token yield（int）——供实时展示
④ 对外始终表现为 fp32 参数（供优化器直接使用）；
   计算精度转换在模型内部完成（全局开关 COMPUTE_DTYPE，默认 bf16）
```

基座对模型的承诺：批次张量已就位（dtype 与 device 正确）；优化器、学习率调度、梯度累积、裁剪、检查点、评估全部由基座处理，模型不感知。

参数分组不需要模型实现：基座按模块类型与名称自动分桶（`nn.Embedding` 参数或名称含 `embed` / `lm_head` / `wte` / `wpe` 归嵌入组；其余二维权重归矩阵组；其余归标量组）。特殊结构出现时在 `src/optim.py` 增加约定，仍不碰模型。

### 关键机制

**配置三层与零兜底。** 意图层只写训练要动的量（depth、序列长度、token 预算、数据源、输出名）；推导层从意图算出完整配置（例如由 depth 换算宽度与头数；22 项 `DEFAULT_LOOP_OMNI_PARAMS` 存放于纯 Python `src/config.py`，全量校验 22 项类型/有限性与边界〔含 `loop_train_min/max/decay`、`muon_clip_tau >= 0`、`router_bias_lr >= 0`、`0 < core_lr_scale <= 2`、`0 < infi_beta <= 1`〕，另 4 项内部常量 `adamw_lr_scale`/`adamw_eps`/`bias_clamp`/`rope_base` 固化在 `LoopOmniConfig` 默认中，确保配置与控制台校验全程不引入 `torch`）；快照层把生效配置原样写入 run 目录。校验失败立即报错并指出字段路径，绝不静默兜底。JSON 的 1 与 1.0 跨语言往返不可区分：float 字段接受 int 并统一为 float。

**精度。** 权重统一以 fp32 存储，前向内部转换到 bf16 计算（不用 autocast，让「什么在什么精度下运行」完全可见）；损失与 KDA 递归状态 / MoE 路由 / InfiLoop 标量态在 fp32 下计算。线性层的矩阵乘可选 FP8 实验路径（`train.compute`：bf16 | fp8）——tensorwise 动态缩放、e4m3/e5m2 搭配、torch._scaled_mm；权重与优化器状态仍为 fp32（检查点 / 续训不受影响）；需要 CUDA 算力 ≥ 8.9 且线性层维度为 16 的倍数（装配期校验）。损失计算按位置分块（输出分数不物化全量，Loop-Omni 默认走 NVRTC 在线 Softmax CE 核）——训练显存占用不受批大小主导。

**Loop-Omni v2（Arm 7b 极简纯核）架构与全栈 NVRTC 内核。** `src/loop_omni.py`（`1,304` 行，50M 参数 `51,478,244` / `state_dict` `301` 键）在 11 组受控 GPU 消融基础上收口为极简双稳态循环纯核：三明治拓扑 `(P, C, D)` + `prelude_norm` + `3:1 KDA:MLA` + C3 文档块对角掩码 + **收缩锚点 `h_in = 0.5 * (h + e_anchor)`**（同步收缩平行与正交工作区，将 `||h_⊥||/||e||` 锁定在有界不动点 `~0.53`）+ **`InfiLoop` 双保险**（硬锁 $D_0 \equiv 0 \Rightarrow \gamma_1 \equiv 1$ + `2.0·tanh(raw/2.0)`）+ **单相 `IsoExp MoE`**（`sigmoid+bias`、Prelude/Core/Coda 统一 1D `expert_bias[N_r]`、零参软地板 `_soft_floor_delta_h` 路由特征、`tot >= 4*N_r` 无分支偏置更新护栏）+ **纯净 MLA + `Post-SDPA Gate`**（无 post-$W_Q$/post-$W_{UK}$ Norm，`muon_clip_tau=0` 热路径短路零 `O(T²)` 物化）+ Core 单层非嵌套梯度重计算（含重算期 `record_stats` 屏蔽确保 1:1 计次）。彻底移除实证有害或零收益机制（`STARS`、`AdaLN+6D u_r`、`3-Phase MoE`、`MLA-Read-Gate`、`4:1 GDLA`、在线 `VoI`、以及休眠 `PlanSlots` / `MTP` / `bptt_steps`）；VoI 决策头解耦为独立后训工具 [`scripts/calibrate_voi.py`](scripts/calibrate_voi.py)（冻结完训主干，建议 `--lr 1e-3` 约 `74s` 拟合 514 参 `VoIHead` 并原子落盘 `<ckpt>.voi.pt`，零拖累预训），`PlanSlots`/`MTP`/`4:1 GDLA` 归后续 `0.4B+` 阶段验证。支持训练期均匀随机或峰值=1 几何递减分布采样（[`configs/loop-omni-50m-extrap.json`](configs/loop-omni-50m-extrap.json) 定稿 `R ∈ [1, 8]`、`loop_train_decay=0.75`、`E[R]=3.11`，步前 CPU RNG 采样保证续训位级等价，100% 步命中 `CUDAGraph`）。CUDA BF16 热点全部走零第三方依赖 NVRTC `.cubin` 核函数（全核 `0B` local spill、兼容 `CUDAGraph`、CPU 自动回退）：`src/kda_nvrtc.py`、`src/moe_nvrtc.py` 与 `src/fused_ops_nvrtc.py`；配合 `src/optim.py` 5 组白名单 `NorMuon`。

**数据管线与异步预取。** 离线分词一次、训练多次复用：分片以 uint16 `.npy` 落盘，目录名包含分词器指纹，避免不同分词器的数据混用。`scripts/prepare_50m_mix.py` 执行 Schema 预检、机械去污、自然边界切块与 256 槽蓄水池文档级缺口交错写入，并生成五道门禁审计 `mix_manifest.json`（`src/train.py` 装载时校验 `gate_passed`）。已编码产物目录经「文档索引」（每文件 BOS 位置表）装载——首次扫描建立、之后缓存复用（分片变动时自动重建）；验证集从语料尾部按文档边界回数划出（切点落在文档起点，不截断文档）。装载与消费为「文档流顺序切窗」（`TokenStream`）：一组分片视为一条文档流（跨文件自然拼接），从流上按序切窗（行 = sequence_len + 1 个连续 token），每个 token 恰好被消费一次（零丢弃，仅区间末端不足一行的残段例外）。位置状态 = 流位置 + epoch + 语料前缀指纹（已消费区涉及的分片），恢复逐位一致（无重放、无遗漏）；语料前缀变化时恢复显式报错，语料追加不受影响。训练侧通过 `AsyncCudaPrefetcher`（双缓冲 pinned CPU→GPU 异步预取）重叠 H2D 传输，同时严格锁死 `TokenStream` 游标仅对应已消费批。

**优化与调度。** 三组（AdamW）或五组（`NorMuon`：`muon_pc` / `muon_core` / `adamw_embed` / `adamw_ctrl` / `adamw_nodcy`，带 `MUON_ALLOWED_LEAVES` 装配期硬断言，统一 `adamw_lr_scale`，CUDA 上全部三个 AdamW 组含 `adamw_ctrl (wd=0.01)` 均直走 `torch._fused_adamw_`）各自独立学习率，由基座自动分桶。学习率调度为线性预热 → 峰值 → 退火衰减到 `final_lr_frac`（支持 WSD 退火与 `core_lr_scale`）。

**训练循环与 WDDM 护栏。** 微批次前向 → 反向传播 → 梯度累积 → 裁剪 → 优化步（+ 无同步 `post_step`）→ 调度 → 指标（`step_record` 补记真实 `loop_steps`）与 v2 三层结构健康探针记录（精简至 14 键诊断口径，覆盖 `h_orth_ratio`、`core_rel_diff`、`infi_gamma_r`、`grad_high_frac_50` 50 步滑窗高梯度占比、`moe_core_active_ratio/max_load/bias_abs_max/loop_jaccard`〔`warmup_steps` 内豁免 `max_load>4.0x` warn、`jaccard` 阈值放宽至 `0.85`〕、`mla_max_logit_peak` 及多深度外推 `loop_depth_delta_bpb` / `loop_extrap_delta_bpb` / `loop_extrap16_delta_bpb`）→ 步边界检查停止请求。CUDA 上默认启用 WDDM 安全多 `R` 共享池 `torch.cuda.CUDAGraph`（`_CudaGraphMicroStep` 按 `loop_steps` 键值缓存 `R <= 8` 热门图并复用同一 `MemPool`，`R ∈ [1, 8]` 100% 命中捕获图，仅首次捕获前紧缩 `p.grad`；低频深尾 `R > 8` 复用同池 eager 兜底而不另建图、不破坏旧图指针；`thread_local` 捕获、同流共享给优化器、评估/探针/采样前 `pause()` 释放并在下步即时重捕）；支持 `--micro-batch-size`、`--grad-checkpoint/--no-grad-checkpoint` 与 `--no-cuda-graph` 开关，独立进程下对 8GB WDDM 锁定 `0.75` 显存上限，并通过 `_assess_wddm_step` 按等效层数 `P + C*R + D` 归一化判定自身换页与 `[WDDM-EXT-CONTENTION]` 外部软件抢占事件。

**检查点与续训。** 检查点自包含（模型 / 优化器 / 数据流位置 / 随机状态 / 配置快照 + 分词器指纹），原子写为 `checkpoints/step_XXXXXX.pt`；周期保存由 `checkpoint.save_every` 控制，收尾（正常完成 / 停止 / 异常）恒保存一次。续训以 run 目录的 `intent.json` 重推导配置、与检查点校验后恢复全部状态并从已完成步数继续；校验分层——「计划字段」（`total_tokens` / `num_steps`）允许演化（延长训练），「监控字段」（评估/采样参数）直接忽略，「执行等价字段」`_EXEC_EQUIV_FIELDS`（`train.micro_batch_size` / `train.grad_accum_steps` / `model.loop_omni.grad_checkpoint`）在 `batch_tokens`、`rows_per_batch` 与 `sequence_len` 三者不变时直接放行，允许续训跨档切换显存参数，另设 `_LOOP_OMNI_ADDED_DEFAULTS` 在内存中为 22 项白名单补全缺失的 `loop_train_min/max = 0`、`loop_train_decay = 0.0`（v1 首轮 34 键/328 权重键检查点已完训归档并由看板只读兼容，v2 以 301 键洁净架构从头起训），其余任何差异仍立即报错。**训练计划演化（延长）**：修改 intent 的 total_tokens 后 resume 即开启「接管段」——数据续点按「已训 token 数」恒等式（每步推进 = 行数 × 行长；旧代位置记录自动识别并弃用），学习率按段坐标调度并以「检查点末步倍率」为起点连续接入（无跳变），run 记录 `extend` 事件。

**评估。** 主指标为 bpb（bits per byte），按预测 token 的 UTF-8 字节数精确加权计算，固定评估集，跨分词器与跨配置可比。评估集大小 = `eval.eval_batches × EVAL_BATCH_ROWS`（每批 8 行，常量）——**与训练 `micro_batch_size` 无关**，改 micro 不改变评估口径。评估按行前向（行间独立），批行数只决定取数粒度；`evaluate_bpb(..., loop_steps=...)` 支持可选指定任意推理循环深度 `R` 以便统一测绘多深度外推曲线。采样使用固定提示集合，产出存入 run 目录供检查；采样默认带解码约束（重复惩罚 1.15 + 禁重复 3-gram）——小模型的重复倾向在解码层抑制（理由与扫值见 CHANGELOG v0.19.2）。

**训练记录。** 一次训练 = 一份配置文件 + 一个 run 目录。目录内含：意图原文（intent.json）、生效配置快照、环境信息、进程信息（job.json）、逐步指标（jsonl）、标准输出日志、检查点、样本。

**训练控制面协议。** 控制台与训练进程不共享生命周期，通过 run 目录内的文件通信。启动时控制台预分配 run 目录并写入 intent.json，训练进程以游离方式运行（脱离控制台，控制台重启不影响训练）；job.json 由训练进程自身写入（pid / 启动时间 / 命令行 / 来源标记），供存活探测与强制终止；停止请求写入 stop.flag，训练循环在步边界响应并收尾（只清理早于进程启动时刻的陈旧标记，不丢用户请求）；训练退出时写终态事件（metrics.jsonl 的 exit 记录，reason 取 done / stopped / error）。状态完全从 run 目录推导（心跳 + 终态事件），终端直接启动的训练同样受控。

**作业体系（训练 + 编码）。** 编码作业沿用同一协议：控制台启动游离进程，job.json 由编码进程自身写入（含参数快照〔数据源 / 词表 / 范围 / 目标分片数〕）；停止为强杀进程树（编码可续算：重跑自动跳过已完成分片）；进度以产物目录 .npy 计数为准（不解析日志文本）；作业发现覆盖 runs / data/derived / assets/tokenizer 三处，控制台重启后从文件重建。进程存活判定用退出码（STILL_ACTIVE）而非 OpenProcess 成功与否（僵尸句柄会假阳）。训练的「忙碌 / 状态」判定经 runs/*/job.json 的 pid 存活检查（毫秒级，不扫进程表）；队列启动的任务另持有进程句柄，退出瞬间触发衔接。

### 控制台

控制台（`src/dashboard.py` + `webui/`）定位为训练工作流的**全面控制面**：数据、产物、训练、资源四类对象的生命周期动作都可在界面完成，动作的结果在界面可见（2026-10-03 由「观察台 + 对比台」升级）。

**设计原则。** ① 状态以机器事实为准：作业自述记录（`job.json`，进程自写）与毫秒级存活探测是第一来源，文件活动（产物增长 / metrics 增长）与终态事件是进度与「刚结束」判定的证据——无论作业由谁发起（控制台 / 命令行 / 脚本），只要在本机运行即可见、可管理（无进程表扫描）；② 导航即流程：左侧导航就是模型生产的四个步骤（数据准备 → 词表 → 预训练 → 后训练）——每一步是一个工作区，用户不需要猜任何区块的含义；③ 操作覆盖全工作流：发起、停止、续训、管理均为界面内动作，且支持预填与直链。

**布局、前端模块化与交互。** 左侧「工作流程」导航（四个步骤：数据准备 / 词表 / 预训练 / 后训练；每步显示当前状态与对象计数，点击切换），右侧为当前步骤的工作区——每个工作区由「大标题 + 一句话说明 + 资产卡片 + 操作按钮」构成；后训练为占位（尚未开放）。顶部为全局区（跨步骤）：品牌标识、磁盘 / 资源 / GPU（兼容浮点 GPU 温度解析）、通知铃铛与「正在运行」条（全部运行中作业：进度 / 速率 / 预计完成 / 查看 / 停止；空闲时显示最近完成摘要）。预训练工作区内再分三种子模式：训练记录（默认；正式记录 + 测试记录折叠）→ 训练详情 → 对比。右侧为训练队列栏（300px）：任务卡片按「运行中置顶 → 等待中（调度顺序）→ 已结束（灰显）」排列——拖拽等待卡片改变顺序（拖到队头即下个启动），按住拖动时栏底浮现红色渐变删除区、拖入即删除；顶部「＋ 添加任务」为统一入口（新建训练 / 续训）。窄屏（<1100px）自动隐藏。右侧抽屉（`webui/launch-drawer.js` 统一再导出）按职责拆分为四个独立子模块：`train-drawer.js`（训练发起/续训，含 22 项 `loop_omni` 结构化参数与高级 JSON 双向同步表单，暴露 `loop_train_min/max/decay`、`muon_clip_tau` 等并在克隆历史 run 时自动滤除旧 v1 键）、`tok-train-drawer.js`（词表训练）、`encode-drawer.js`（编码发起）、`asset-drawers.js`（数据源/编码产物/词表/数据集管理，均带代际令牌与关闭前防丢草稿保护）。全站所有需要确认的操作统一使用非阻塞暗色确认弹窗（`confirmDialog`），取代原生 `confirm()`；详情页「试跑 / 采样最新 / 评估最新」按钮在无检查点时保持可见禁用并悬停提示原因；Canvas 图表组件（`webui/chart.js`）采用纯循环统计与降采样（消除大步数栈溢出并锁定非负纵轴），内建 EMA 平滑（0 / 0.9 / 0.98）与 P2–P98 去尖峰纵轴开关；流式试跑支持中断及客户端断连时自动终止回收子进程。

**数据流与缓存机制。** 推送为数据主通道：客户端经 `GET /api/stream?client=&last=`（Server-Sent Events 下行长流）接收推送——**每个客户端一条独立序列**（独立编号与发送进度；不广播）。**架构为单一写者 + 消息传递（零锁）**：观察线程（唯一生产者）独占全部「数据 → 消息」状态——域组装、run 增量读取、每客户端编号器 / 已发历史 / 发送队列 / 数据位置；每连接一个发送循环（只消费自己的队列、只写自己的 socket）；handler 只投递连接事件。连接建立：先给主页面数据（域快照消息），再推运行中训练（`run-static` / `run-files` / `run-metrics` / `run-log` / `run-sample`——**全量 = 前缀为零的增量**：初次交付即普通分段消息，不做巨型帧）；其后每有更新增量推送；冷的训练不动。客户端只维护一个数字 `last`（已收最大 id）：跳号即 `POST /api/stream/resync` 请求重发缺口；重连带 `client`/`last` 续推（重发依据 = 服务端每客户端已发窗口；窗口外 / 会话过期 / 重启 → 先发 `rebuild` 标记 + 初始批次重建）。**统一编码管线**：所有响应（REST / SSE / NDJSON / 静态）经同一出口按 `Accept-Encoding` 协商 gzip（不按大小 / 类型区分）；流式响应帧级实时压缩（`Z_SYNC_FLUSH`）。后端进程彻底零 `torch` 懒加载（Windows 提交内存保持轻量化），大 run `metrics.jsonl` 解析与 HTTP gzip 载荷经线程安全 `_FileLRUCache(maxsize=6)` 按 `(path, size, mtime_ns)` 精确缓存并走单次 C 侧 `json.loads` 快路径。前端持有全量缓存空间（六域 + 运行中 run 详情），各面板与列表采用 **keyed 原位 DOM 更新 + 视图脏标记惰性渲染门控**（仅对当前可见视图按 key 局部更新，不整表重建、不吞点击与滚动条）；冷 run 打开时 REST 拉取、关闭清理。观察层不做收集：作业发现为「读三域 job.json 记录 + 毫秒级存活探测」（无进程表扫描）；首屏先出壳、数据异步填充；加载失败有内联监测（自动重试一次 + 明确提示）。资源采样为连接驱动（无客户端连接时不采样）。

**状态引擎。** 作业信息从三个来源合并：作业自述记录（job.json——进程自写，含 pid / 启动时间 / 参数快照）、存活探测（pid + 创建时间校验，ctypes 毫秒级）、文件活动（产物增长 / metrics 增长 / 修改时间——进度与「刚结束」判定的证据）。状态判定顺序：① 存活 → 运行中；② 无存活但有终态事件 → 已完成 / 已停止 / 出错；③ 无存活无终态但产物达目标 → 已完成（补判）；④ 其余 → 已结束（未记录终态）。进度口径：训练为当前步数 / 目标步数（目标优先取 `--max-steps`，否则按配置推导）；编码为完成分片 / 目标分片；速率窗口为最近 5 分钟；无法推导目标时只显示步数与速率。

**控制矩阵（目标形态）**——对象 × 动作的覆盖表：

| 对象 / 动作 | 发起 | 监控 | 干预 | 派生 | 删除 |
|---|---|---|---|---|---|
| 训练 run | ✅ + 从检查点续训（resume）+ 克隆配置 | ✅ + 对比 | ✅ 停 / 强杀 + 手动采样 / 评估 | ✅ checkpoint 管理 | ✅ |
| 编码产物 | ✅ + 全参数（workers / pin / 段长 / limit / overwrite） | ✅ + 速度 | ✅ 续编 / 停 | ✅ 校验（对账 / 抽样 decode） | ✅ |
| `文件资源管理` | — | 数据集分片清单 / 分桶占比 / 抽样只读预览 / 导航 | 在资源管理器中打开 | 产物校验（对账 + 抽样 decode）；词表实验室试切 | 单文件删除（强确认 + 运行中拒绝） |
| `数据源` | 登记 | ✅ + 分片/格式/分桶 + 原文只读抽样 | — | — | 注销 / 删文件 |
| `词表` | 词表训练发起（支持 SuperBPE 预设与多桶勾选） | ✅（含训练实时进度 + 分词实验室对比） | 停 / 强杀 | — | ✅ |
| 资源 | — | ✅ 实时（CPU / GPU / 内存 / 磁盘） | — | — | — |

**文件资源管理。** 管理范围是四个资产域（数据集 / 编码产物 / 训练输出 / 词表；白名单制，路径经 resolve 校验），不是全盘文件浏览器。「在资源管理器中打开」是第一操作；删除仅限单文件（强确认 + 运行中拒绝）。

**通知与队列。** 通知中心检测作业状态转移（训练完成 / 出错、编码结束；用户主动停止不通知），页内 toast + 铃铛历史 + 可选系统通知（Notification API，默认关）。训练队列为全事件驱动（无周期性轮询）：启动任务时捕获进程句柄，退出瞬间标终态并衔接下一任务；控制台重启后的继承条目按活跃进程表重开句柄挂等待；外部训练（命令行 / 脚本启动）由队列发现「有等待任务而系统忙」时对活跃进程挂等待，结束即衔接。繁忙与状态判定不扫进程表——经 runs/*/job.json 的 pid 存活检查（毫秒级）与终态事件。任务两种形态——「新训练」（含重跑：从已有 run 的 intent 提交）与「续训」（继续已有 run；run 目录由此含多代，状态分类按代际标记扫描）。

**对比。** 多 run 序列按步数值直接绘制（不重采样）；指标表含终值 bpb / loss、步数、时长、平均吞吐、参数量、数据源与词表；配置差异为字段级（仅列出不同字段）。

**视觉基调。** 暗室仪表盘——背景光斑、玻璃质感卡片、数据排版三件套（标签 / 数值 / 单位）、渐变进度与图表发光；装饰服务于状态表达、信息密度优先；零 UI 框架与零依赖（纯 CSS / vanilla JS）。

**边界（明确不做）。** 多用户与权限（本机单人工具）；数据库（JSON 登记与文件扫描足够）；通用文件浏览器（只做四资产域对象化视图）；节点式画布（2026-10-03 已评估否定）；移动端适配；数据下载器（数据获取由独立脚本负责）；语料在线编辑（仅提供只读抽样预览）。

### 测试

全库共 **30 个测试文件**（`.venv\Scripts\python.exe -m pytest -q` 实测 **`607 passed`**，`123.72s`，0 失败 / 0 跳过）：

| 文件 | 覆盖点 |
|---|---|
| `test/test_config.py` | 推导换算、非法配置必须报错、int/float 边界、22 项 `loop_omni` 白名单全量边界校验、WebUI 键集对齐与控制台零 `torch` 导入隔离 |
| `test/test_tokenizer.py` | 编解码往返、特殊 token、字节表 |
| `test/test_dataloader.py` | 窗口流性质（跨文件拼接、区间回绕、零丢弃恒等式、精确恢复、前缀指纹）+ `AsyncCudaPrefetcher` 游标一致与关闭回收 |
| `test/test_model.py` | 前向形状、loss 有限、参数量、采样形状 |
| `test/test_loop_omni.py` | Loop-Omni v2（Arm 7b 极简纯核）三明治架构、C3/C4 契约、收缩锚点 `0.5*(h+e)` 有界性、`InfiLoop`、单相 `IsoExp MoE`（软地板 `delta_h` 路由 + `tot>=4*N_r` 护栏）、`muon_clip_tau=0` 零追踪短路、Core 分段重计算与重算屏蔽 1:1 等价、`scripts/calibrate_voi.py` API/CLI 与 50M BF16 显存绿区 |
| `test/test_kda_nvrtc.py` | NVRTC CUDA C++ KDA 递归核（CPU 回退、前/反向数值等价、可配 `CKPT_STEP`、0B spill 与确定性） |
| `test/test_moe_nvrtc.py` | NVRTC MoE 核（零同步计数偏移、TensorCore `mma.sync` Grouped BF16 GEMM、空专家与奇数边界、融合 SwiGLU、0B spill 与 `CUDAGraph`） |
| `test/test_fused_ops_nvrtc.py` | NVRTC 核心融合算子（分块在线 Softmax CE、k=4 因果卷积+SiLU、AnchorRMSNorm、0B spill 与 `CUDAGraph`） |
| `test/test_prepare_50m_mix.py` | 50M 四域均衡打包（Arrow Schema 预检、机械退化过滤、自然边界切块、256 槽蓄水池交错、`mix_manifest.json` 五道门禁） |
| `test/test_train_smoke.py` | 单批过拟合、端到端微跑、终态事件、停止协议、`--micro-batch-size`/`--no-cuda-graph` 覆写、`step_record['loop_steps']`、v2 健康探针与 WDDM 归一化/外部抢占判定、`R∈[1,8]` 全命中共享池 `CUDAGraph` 与 `R>8` 同池兜底 |
| `test/test_checkpoint.py` | 检查点原子保存/加载（含 RNG）、一致性校验、监控/计划/执行等价（`_EXEC_EQUIV_FIELDS`）分级及 22 项 `_LOOP_OMNI_ADDED_DEFAULTS` 旧快照兼容 |
| `test/test_train_resume.py` | 中断续训位级等价（黄金验收）、停止保存、计划延长接管段、`--micro-batch-size`/`--grad-checkpoint` 续训切档 |
| `test/test_sample.py` | 离线采样入口端到端、manual 命名、`--eval` 写入 metrics |
| `test/test_experiment.py` | run 目录规划、控制协议（stop.flag）、启动元信息 |
| `test/test_jobs.py` | 启动参数校验、run 目录与意图落盘、停止协议、强杀（含进程树清除）、进程存活（含僵尸态）、作业聚合扫描 |
| `test/test_activity.py` | 命令行解析、进程分组、进度取证、快照合并 |
| `test/test_dashboard.py` | 状态分类、`_FileLRUCache` 与 gzip 载荷缓存、GPU 浮点温度解析、流式生成断连子进程回收、路径安全、HTTP/SSE 冒烟 |
| `test/test_stream.py` | per-客户端序列（编号 / 分段 / 增量 / 缺口重发 / 窗口外与过期会话 `rebuild` / 连接替换 / resync / 心跳 / 会话清理）与流式 gzip |
| `test/test_console_data.py` | 数据源登记、产物扫描与状态、词表指纹一致性、磁盘、路径安全、阶段推导 |
| `test/test_compare.py` | 对比组装（序列 / 摘要〔`train_time_s` 对齐 `dt_s` 累加〕/ 配置差异——纯函数） |
| `test/test_monitor.py` | 资源采样（CPU / IO 差分、磁盘域与缓存、并发安全） |
| `test/test_files.py` | 文件域白名单（解析 / 越界 / 删除保护） |
| `test/test_queue.py` | 训练队列（入队 / 重排 / 泵判定 / 事件衔接 / 终态记录 / 持久化） |
| `test/test_evaluate.py` | bpb 与手算对照、可选 `loop_steps` 多深度透传 |
| `test/test_dataset.py` | 编码产物装载（指纹校验 / 索引缓存 / val 切点） |
| `test/test_fp8.py` | FP8 量化边界 / 矩阵乘数值与梯度对拍 / 端到端（GPU，算力 ≥ 8.9） |
| `test/test_generate.py` | 生成入口（JSON 输出 / 缺检查点 / 参数校验） |
| `test/test_optim.py` | 参数自动分桶（AdamW 与 5 组 `NorMuon` 白名单断言）、批量 `bmm` Polar Express + `_foreach` CWD + CUDA 全组 `_fused_adamw_`（含 `wd>0`）对拍 |
| `test/test_bpe.py` | BPE / SuperBPE 训练、编解码往返（fuzz）、单数字切分、uint16 边界、BPE-Dropout、原生/Python 双路径逐位一致 |
| `test/test_tok_encode.py` | 批量编码（`.jsonl`/`.jsonl.gz`/`.parquet`/MNBVC、BOS 拼接、防覆盖命名、跳过逻辑） |

## 现状

- **实施进度**：期 1/2 基座、两版分词器（`bpe-32k` 与 `superbpe-64k`，`65,536` 词表 / `t=57,344` / 256 控制槽 / 5% BPE-Dropout / 16 桶 100M 去官话语料 35.42s 完训）与 `d4-100m` / `d12-200m` / `d12-10b` 基线训练均已完成；`scripts/prepare_50m_mix.py` 已产出 `268.4M` tokens 四域均衡分片 `data/derived/loop-omni-50m-mix-bpe-65536-6f668b5f/`；**`Loop-Omni-∞ 50M` 首轮 v1 正式训练（`runs/loop-omni-50m-20261215-161533`）已零崩溃零红线完成 6,400/6,400 步（209,715,200 tokens，总耗时 9.09h）并归档，`val_bpb` 由 `2.3972` 降至 `1.3334`，`R=1→4` 净降 `-0.2092 bpb`（`1.5426 → 1.3334`），外推 `R=5/6/8` 稳定零发散（事后取证订正其轻微过冲根因为正交工作区 $\lVert h_\perp\rVert$ 膨胀 `6.33→20.05` + `InfiLoop` 撞顶 + `film_net` 过拟合 `R=4`，而非已被 `post_attn_norm` 抵消的 `mla_read_gate`）**；**`Loop-Omni v2`（Arm 7b 极简纯核，`51,478,244` 参 / 301 键 / 22 项配置）已完成 50M Round-2 v2 正式全训、全量 256 行 `R=1..24` 多深度复测与 VoI 后训校准归档（`runs/loop-omni-50m-extrap-20261216-225721`）**：峰值=1 几何递减 `R ∈ [1, 8]`（`decay=0.75`，实测均值 `E[R]=3.139`）100% 命中 `CUDAGraph`，零崩溃零红线零熔断跑满 **6,400/6,400 步（209,715,200 tokens，总耗时 `3.24h` / `194.6 min`）**，Core MoE 24/24 全活（终盘 `max_load=1.33x`、`bmax=0.146`、`mla_pk=27.1`，3600–6400 步 6 次 `infi_gamma 偏紧` warn）；`val_bpb`（256 行，`R=4`）从 `2.3940 (400) → 1.5642 (2000) → 1.4547 (5200) → 1.3489 (6400)`（20% WSD 冷却净降 `-0.1058 bpb`，相对首轮固定 `R=4` 仅差 `+0.0155` 且每步少用 22% Core 算力）；终盘 `step_006400.pt` 256 行多深度实测 `R=1: 1.3554`（领先首轮 `-0.1872`）→ `R=2: 1.3495` → `R=4: 1.3489` → **`R=8: 1.3494`（`+0.0005 vs R=4`，较首轮 `+0.0371` 外推稳态提升 74 倍）** → `R=16: 1.3534 (+0.0045)` → **`R=24 (96L Core): 1.3616 (+0.0127，仍优于首轮 R=8 的 1.3705)`**。**诚实科学定位**：`91%` 深度增益在 `R=1→2`（`-0.0059/-0.0065`），从 `R=3` 起 `InfiLoop` 步长拧紧至 `gamma_R ≈ 0.044–0.066` 怠速稳态（根因为 `R=1..2` 占训练步 `48.4%` 偏浅 + `0.5*(h+e)` 每轮折半抹除前轮增量），外推极稳但尚未涌现 `R=2→8` 持续深算降损，为后续温和锚点/采样重心调优及非对称主逻辑+副知识库 MoE 实验确立清晰基线。**VoI 独立后训校准**（`step_006400.pt.voi.pt`，`4,969 B` / 514 参，`weights_only=True` 通过）采用 `--lr 1e-3` 600 步 `74.03s` 收敛（默认 `1e-2` 过冲），内置验证 `voi_loss=0.7036 / acc=0.5167 / corr=+0.0269`，未见后半段 `65,536 tok/R` 评估 `P(halt>0)` 由 `R=2: 14.96%` 单调翻倍至 `R=8: 30.30%`（`mean(σ) 0.4736→0.4847`、`R=2 gain_corr=+0.0435`），同时定位到 token 级裸 `I(ΔL <= 0)` 低信噪比贝叶斯上限，后续需改用带正代价 `I(ΔL <= c)` 或窗口级期望增益。
- **性能与内存状态**：全栈零外依 NVRTC 内核（`kda_nvrtc` / `moe_nvrtc` / `fused_ops_nvrtc` 全核 `0B` spill）、批量 `torch.bmm` NorMuon + CUDA 全组 `_fused_adamw_`、`AsyncCudaPrefetcher` 与 WDDM 多 `R` 共享池 `CUDAGraph` 已全面落地；Loop-Omni v2 50M `micro_batch_size=8 + grad_checkpoint=true` 在 6,400 步 `R ∈ [1, 8]`（`decay=0.75`, 实测 `E[R]=3.139`）全训中显存全程锁死 **`1.756–2.168 GiB`**（中位 **`1.857 GiB`**），实测总耗时 **`3.24h`（`194.6 min`）**，平均吞吐 **`17,961 tok/s`**（中位 `20,101`、峰值 `40,217 tok/s`，`R=4` 单深度 `~19.6k tok/s`），**0 次慢步（`>10s`）、0 次外部桌面抢显存**；`src.dashboard` 彻底去 `torch` 化使 Windows 提交内存降至 `642.4 MB`（`WorkingSet 43.2 MB`）。
- **验证**：全库回归实测 **`607 passed`**（30 个 `test/test_*.py`，`123.72s`，0 失败 / 0 跳过；`node --check webui/*.js` 19 个 JS 文件 0 语法错误；22 键跨 Python/JS/JSON 100% 对齐且看板零 `torch`；历史 34 键归档 run 看板与对比 API 实测 `200` 零报错；全 NVRTC 核 `0B` spill；50M Round-2 v2 6,400 步正式全训、全量 256 行 `R=1..24` 多深度复测与 `step_006400.pt.voi.pt` 安全加载及未见后半段评估全部实测通过）。
- **控制台（推送架构）**：`python -m src.dashboard`（127.0.0.1:8901，零依赖）——左侧四步「工作流程」导航 + 顶部全局区（磁盘 / 资源 / GPU 浮点温度兼容 + 通知 + 「正在运行」条）+ 右侧队列栏；per-客户端独立消息序列 SSE（带过期会话 `rebuild`）+ `_FileLRUCache(maxsize=6)` + 统一 gzip 管线；WebUI 已拆分 4 抽屉模块，支持 keyed 原位更新与脏标记门控、Chart EMA/去尖峰与非阻塞暗色确认弹窗。
- **批量编码**：`python -m src.tok_encode`——`.jsonl` / `.jsonl.gz` / `.parquet` / MNBVC → uint16 npy（多进程文件级并行；每文档 [BOS] + tokens 拼接；已存在时跳过）。输出采用「占位 header + 段级追加写 + 回填」，编码缓存按段清理（`--segment-chars`，默认 2500 万字符）——内存与文件大小解耦。可从控制台发起 / 停止 / 续编（作业记录与参数快照存产物目录 job.json）。`--pin` 将 worker 逐个绑定专属逻辑核（Windows；避免被系统集中调度到 E 核，建议 `--workers` = 逻辑核数）。
- **环境**：Python 3.14.5 venv（`.venv`）；torch 2.14.1+cu130（官方 CUDA 频道）；numpy / pyarrow / pytest。
- **命令**：见 `README.md`。
