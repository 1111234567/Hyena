# Loop-Omni 核心设计文档：宗旨原则、两层契约、完整数学方程体系与永久防火墙

> **本页为全仓唯一纯净架构与数学设计主文档，专注核心宗旨、平台两层解耦契约、架构演进脉络、`Loop-Omni v0.4.0`（封板 `3+4+1` 单金字塔）100% 对照源码核验的完整数学方程体系、20 条永久否决架构防火墙与文档公式散文红线；严禁在本页堆砌具体实验跑分明细表。**
> - **封板静态规格卡与 1M–10M 存储账**：[loop_omni_v0.4.0_spec.md](loop_omni_v0.4.0_spec.md)
> - **全仓权威术语、数学符号与配置键字典**：[terms-and-symbols.md](terms-and-symbols.md)
> - **历代实验时间线与独立实验报告**：[experiments.md](experiments.md) · [benchmark-standard-v1.md](benchmark-standard-v1.md) · [reference.md](reference.md)
> - **冻结只读实验证据包（`-text` 字节锁 + SHA-256）**：[evidence/README.md](evidence/README.md)（[legacy-gpt-and-50m](evidence/legacy-gpt-and-50m/README.md) · [v030-200m-20b](evidence/v030-200m-20b/README.md) · [v040-efficiency-wave1-wave2](evidence/v040-efficiency-wave1-wave2/README.md) · [v040-ablation-500m](evidence/v040-ablation-500m/README.md) · [corpus-manifests-v040](evidence/corpus-manifests-v040/README.md)）
> - **下一代架构蓝图与后级联 RL 规划**：[roadmap-v0.5.0-and-rl.md](roadmap-v0.5.0-and-rl.md)
> - **项目首页与完整版本日记**：[../README.md](../README.md) · [../CHANGELOG.md](../CHANGELOG.md) · [docs/README.md](README.md)

---

<a id="核心宗旨与设计第一性原理"></a>

## 一、核心宗旨、设计第一性原理与五层文档/代码红线

### 1.1 研究宗旨与大一统架构主线

本项目自零构建 PyTorch 原生大模型训练平台与 **Loop-Omni** 循环多模态基础架构，核心探索聚焦于**五个正交支柱**：

> **原生统一多模态流 → 纯残差自适应深度循环 → 零参数几何三级无滑窗情景记忆 → 离线全网隐态睡眠巩固 → 零外依硬件对齐内核**
>
> 即：**一个参数高度紧凑的通用骨干网络（`v0.4.0` 封板参考档总唯一参数 `211,830,213` = 清醒路径 `200,013,751` + 睡眠蝶形双翼 `11,816,462`，含 `196,543,488` 参 / `136` 张 `>=2D` 睡眠可塑矩阵），能否在同一套因果算子下原生吞吐文本、视觉与音频流，按词元难度无损动态分配计算深度（$R \in [0, 8]$），以零学习参数的一阶几何与信息论原语取代滑窗与脆弱记忆门控实现 $4\text{k} \to 64\text{k} \to 10\text{M}$ 上下文伸缩，并在离线睡眠阶段以清醒期 `0 FLOPs` 开销将跨章经历安全沉淀至全网持久权重？**

### 1.2 六条设计第一性原理与工程死规矩

一切架构取舍、算子设计与优化器规则严格服从以下六条第一性原理，不以堆叠手工启发式补丁换取局部指标：

1. **减法优先：凡能由几何不变性与信息论闭式解决的边界，绝不引入学习型离散门控与 PI 双积分**  
   学习型稀疏记忆门控叠加全局线性预算乘子与单侧 Merge-STE 必然在数学上诱发超立方体顶点塌缩（静态多头死锁）及 AdamW/PI 级联极限环。`v0.4.0` 将冷存分槽、热存分页与冷→热带宽拉取三条记忆轴全部收敛为零学习参数、零记忆 STE、零 PI 的一阶步进方差几何凝聚与精确 `VOI`，全网仅保留唯一学习型标量门控 `LoopGate` 并实施原对偶彻底解耦。
2. **残差流形守恒：前向停机必须纯二元 `{0, 1}`，主干锁定纯 Pre-Norm 残差（`anchor_orth_decay = 0.0`）**  
   停机概率只能决定离散开关（是否执行该圈 Core），严禁把概率当成连续残差步长乘数（如历史废弃的 `c_r = 2p - 1`）或叠加冗余内层缩放（`InfiLoop`），否则训练与推理调节硬件预算旋钮时必然扭曲隐态流形。
3. **严格因果与批前向/流式解码逐位等价**  
   从全长 `4k/32k/64k` 并行训练、跨微批 `kda_carry_state` 不断梯续传，到 `T = 1` 增量解码状态包 `LoopOmniV4State`，所有卷积缓冲、文档重置边界、L1/L2 闭合时间点与 `L0` 历史展开掩码必须严格遵守因果闭环，杜绝跨文档泄漏与未来信息渗入。
4. **清醒与睡眠严格时空解耦：清醒期 `0 FLOPs` 睡眠开销，睡眠期禁碰标量与门控**  
   睡眠蝶形双翼（`11,816,462` 参）在清醒期完全不参与计算；睡醒后将 6 功能组 `>=2D` 矩阵增量 $\delta$ 原位合并回清醒基座 $\phi_0$（基座永不衰减），清醒推理零额外显存与延迟。全部 1D 标量/温度/Norm/偏置、1D 深度卷积核与唯一预算控制器 `LoopGate` 严禁进入睡眠改写集合。
5. **零第三方外依 NVRTC 硬件对齐与零同步热路径**  
   全仓现役 5 个自定义 CUDA 内核模块统一经 `ctypes` 调用 `nvrtc` + `nvcuda` 离线/在线编译 `.cubin`，硬门禁锁死 `sm_89` 与 `sm_120` 双代架构全核 **`local_spill_bytes == 0`**；维度严格 64/16 对齐；控制器状态归约与步进方差更新全程零 `.item()` 同步并合并进步末单次融合 DDP `all_reduce`。
6. **诚实容量边界与零顶层 `torch` 导入隔离**  
   小模型深循环收益耗尽属正常物理边界，严禁人为塞入强迫深循环补丁；对已封板模型中暴露的纯粹结构机理（如 `v0.4.0` 封板后定位的逐词 NTP 浅层瓶颈与 Core 内 `KDA+` 写记忆/思考耦合）正面归档并直接指导下一代 `v0.5.0` 设计。同时，配置推导、静态规格注册、控制台服务端与文档自动化门禁保持严格的**零顶层 `torch` 导入**，保证毫秒级无 GPU 依赖启动。

### 1.3 五层文档职责分流与代码/证据边界红线

全仓文档沿用与 `F:\agi` 同源的五层职责分流架构，每层各司其职、严禁串层堆砌：

| 层级 | 权威路径 | 职责边界（严禁串层） |
| :--- | :--- | :--- |
| **L1 · 首页总览** | [../README.md](../README.md) | 项目愿景、核心架构速览、各阶段精简实证卡片、当前开放瓶颈、五层目录表与一键运行/校验命令。 |
| **L2 · 纯净设计与规格卡** | **`docs/design.md`（本页）**<br>[loop_omni_v0.4.0_spec.md](loop_omni_v0.4.0_spec.md) | **本页**：核心宗旨、第一性原理、两层平台契约、演进脉络、`v0.4.0` 全模块源码核验数学方程与逐变量散文、20 条永久防火墙及公式规范（**严禁堆实验跑分表**）。<br>**规格卡**：`v0.4.0` 封板静态配置总表、精确 `211,830,213` 参数分账与 1M–10M 存储账导读。 |
| **L3 · 术语与符号字典** | [terms-and-symbols.md](terms-and-symbols.md) | 全仓唯一权威字典：统一定义全部缩写、数学符号、代码模块变量、配置键名、探针键名与统计口径。 |
| **L4 · 总索引、标准与前瞻** | [README.md](README.md) · [experiments.md](experiments.md)<br>[benchmark-standard-v1.md](benchmark-standard-v1.md) · [reference.md](reference.md)<br>[roadmap-v0.5.0-and-rl.md](roadmap-v0.5.0-and-rl.md) | 全仓文档总导航、历代实验时间线与一句话地图、冻结评测口径与反夸大标准、外部论文核验边界、`v0.5.0` 架构蓝图与 `1B–3B+` 后级联 RL 备忘。 |
| **L5a · 独立实验档案** | `docs/experiments/<NN-stage>/<exp>.md` | 5 阶段 12 篇独立正式实验长文（动机、增量数学方程+散文、参数账本、核级验收、全臂对照表、诚实负结果解剖与精确复现命令）。 |
| **L5b · 冻结只读证据包** | [evidence/README.md](evidence/README.md) | 仅存只读冻结 `.json`（与可选单文件 `.html`）+ 含精确字节数与 64 位 SHA-256 的 Manifest `README.md`，受根目录 `.gitattributes` `-text` 字节锁与 `scripts/check_docs.py` G6 保护。 |

> [!IMPORTANT]
> **运行态产物与入库冻结证据的硬边界**：本机训练目录 `runs/` 与派生二进制语料 `data/derived/` 受 `.gitignore` 忽略，仅用于本机运行与归档源留存；**所有现行非归档文档严禁使用 Markdown 相对链接指向 `runs/` 或 `data/derived/` 下的运行产物**（须用反引号标注本机路径，凡需长期引证的汇总 JSON 必须晋升至 `docs/evidence/<pack>/` 并纳入 SHA-256 校验）。

---

<a id="两层模型解耦契约与公共库架构"></a>

## 二、平台两层模型解耦契约与 `src/loop_omni/` 正交公共库架构

### 2.1 两层解耦原则与四条模型核心契约

自平台创立伊始（传承自历史档案 [../archived/model-training.md](../archived/model-training.md)），整个工程严格划分为**模型层**（被持续演进的神经网络架构）与**基座层**（配置推导、分布式训练、优化器、数据流、检查点、评测探针与控制台）。分界准则唯一明确：**会随模型架构迭代而变化的逻辑归模型层；不随架构变化的基础设施归基座层**。新增一代架构（如未来的 `loop_omni_v5`）只需声明注册一份不可变 `ModelSpec` 与 `OptimPolicy`，基座主干训练、续训、探针与分布式引擎无需侵入式改写。

模型层向基座层暴露四条精简契约：

1. **声明式注册与工厂装配**：每代架构通过 [`ModelSpec`](../src/loop_omni/spec.py) 注册进 [`MODEL_REGISTRY`](../src/loop_omni/models/__init__.py)，由统一入口 `build_model(model_cfg)` 完成构造与参数初始化，且通过 `OptimPolicy` 声明 6 组优化器白/黑名单规则，彻底消除基座代码中硬编码的 `is_v3 / is_v4` 分支。
2. **统一前向与损失契约**：`forward(idx, targets=None, ...)` 接收 `[B, T]` 整型词元序列（可选附加多模态载荷、预算倍率 $\beta$ 与跨批状态 `kda_carry_state`），有 `targets` 时返回 `(logits, loss)` 其中 `loss` 为 FP32 标量均值（支持 `ce_chunk_size` 分块或 Vocab-Tiled L2 融合交叉熵，永不物化全量 `[B, T, V]` FP32 logit），无 `targets` 时返回 `(logits, None)`；启用 `return_kda_carry=True` 时同步返回零同步 detached 续传状态包。
3. **批生成与流式增量解码契约**：统一支持 `generate(...)`、`generate_iter(...)`（流式逐 token 产出供控制台实时展示），以及与批前向严格等价的 `prefill(...)` / `step_decode(...)`（由 `LoopOmniV4State` 封装全部递归与金字塔状态）。
4. **外 FP32 主权、内显式计算精度契约**：全部可训练参数对外恒为 FP32 主权重（直接供优化器与检查点消费），前向计算内部显式管理 `COMPUTE_DTYPE`（默认 `bf16`，可选选择性 `fp8` 仅覆写 Core MoE 与 `lm_head`）与 `persistent=False` BF16 权重影子缓存，**绝不依赖黑箱全局 `autocast`**，让每个张量在何种精度下计算完全显式可见。

### 2.2 三层配置系统与 `src/loop_omni/` 八大子包正交映射

配置系统由纯 Python 零 `torch` 模块 [`../src/config.py`](../src/config.py) 承载，严格执行**意图层（JSON 最小变量）→ 推导层（`derive()` 展开宽度、头数、批结构、步数与 83 键 `DEFAULT_LOOP_OMNI_V4_PARAMS` 严格白名单校验）→ 快照层（原样写入 run 目录 `config.json`）**三层分离，任何类型/范围/键名非法立即抛出 `ConfigError` 绝不静默兜底。现役 `v0.4.0` 训练与冒烟配置位于 `configs/`（如 [`../configs/loop-omni-200m-v0.4.0-20b.json`](../configs/loop-omni-200m-v0.4.0-20b.json)）。

重构完成的 [`../src/loop_omni/__init__.py`](../src/loop_omni/__init__.py) 采用 PEP 562 惰性导出，将全仓可复用算法、内核、数据、探针与训练引擎正交拆分为八个子包（保留根级 `src/*.py` 薄兼容壳以保既有 CLI 与历史测试 100% 零漂移，旧代归档架构则完全隔离于 `src/legacy/`）：

| 子包 / 模块 | 核心职责 | 现役源码入口（已核验） |
| :--- | :--- | :--- |
| **`spec`** | 零 `torch` 不可变静态契约（`OptimPolicy`、`ModelSpec`、`ProbeSpec`、`ArmSpec`、`TrainHooks`）、能力兼容校验、签名反射透传与原子无 NaN JSON 落盘 | [spec.py](../src/loop_omni/spec.py) |
| **`kernels`** | 零第三方依赖 NVRTC `.cubin` 运行时与 5 大现役融合核模块池，统一提供 `probe_all_kernels` / `compile_all_offline` / `assert_zero_spill` 零溢出门禁 | [\_\_init\_\_.py](../src/loop_omni/kernels/__init__.py) · [runtime.py](../src/loop_omni/kernels/runtime.py) · [fused_ops.py](../src/loop_omni/kernels/fused_ops.py) · [kda_plus.py](../src/loop_omni/kernels/kda_plus.py) · [slot_mha.py](../src/loop_omni/kernels/slot_mha.py) · [moe.py](../src/loop_omni/kernels/moe.py) · [pkm.py](../src/loop_omni/kernels/pkm.py) |
| **`nn`** | 跨代可复用神经网络构件：归一化与 BF16 影子、`KDA+ v4`、三级全几何 `SlotMHA`、拆分 `LoopGate`、单相 `IsoExpMoE`、双层 `DynPKM`、原生视听前端、Phase 3A 睡眠引擎、冷启动先验、解码采样与 `v0.5.0` 动态 $K/M$ 对称打包/解包与子 Birkhoff `mHC` 原语 | [norm.py](../src/loop_omni/nn/norm.py) · [kda.py](../src/loop_omni/nn/kda.py) · [slot_pyramid.py](../src/loop_omni/nn/slot_pyramid.py) · [loop_gate.py](../src/loop_omni/nn/loop_gate.py) · [moe.py](../src/loop_omni/nn/moe.py) · [pkm.py](../src/loop_omni/nn/pkm.py) · [multimodal.py](../src/loop_omni/nn/multimodal.py) · [sleep.py](../src/loop_omni/nn/sleep.py) · [init_priors.py](../src/loop_omni/nn/init_priors.py) · [sampling.py](../src/loop_omni/nn/sampling.py) · [packer.py](../src/loop_omni/nn/packer.py) |
| **`optim`** | 真 5 步 Polar Express `NorMuon` + 行方差归一 + CWD + 融合 C-AdamW、声明式 6 组 `OptimPolicy` 分桶与白/黑名单硬断言、零 `torch` WSD/余弦/线性学习率调度 | [normuon.py](../src/loop_omni/optim/normuon.py) · [param_groups.py](../src/loop_omni/optim/param_groups.py) · [schedule.py](../src/loop_omni/optim/schedule.py) |
| **`data`** | 零丢弃多路去相关文本流 `TokenStream`、原生三模态 `v1/v2` 分片只读 mmap 加载器与异步预取器、整本长书跨章/长短混训流与 `LongShortTokenScheduler`、统一 `DataBundle` 装配 | [text_stream.py](../src/loop_omni/data/text_stream.py) · [mm_stream.py](../src/loop_omni/data/mm_stream.py) · [long_books.py](../src/loop_omni/data/long_books.py) · [bundle.py](../src/loop_omni/data/bundle.py) |
| **`probes`** | 惰性注册 `PROBE_REGISTRY` 统一评测探针库：全/体/长尾 `val_bpb`、未见 `4k–64k` 长书评估、`L2 GaussMax` 路由诊断、4D Pareto 与多模态统计、结构健康探针、复制/大海捞针与 `B=1` 流式吞吐基准 | [\_\_init\_\_.py](../src/loop_omni/probes/__init__.py) · [val_bpb.py](../src/loop_omni/probes/val_bpb.py) · [longbook.py](../src/loop_omni/probes/longbook.py) · [memory_l2.py](../src/loop_omni/probes/memory_l2.py) · [pareto_and_mm.py](../src/loop_omni/probes/pareto_and_mm.py) · [health.py](../src/loop_omni/probes/health.py) · [copy_niah.py](../src/loop_omni/probes/copy_niah.py) · [b1_bench.py](../src/loop_omni/probes/b1_bench.py) |
| **`engine`** | 训练主循环、分布式 `DDP` 与梯度压缩、分层兼容原子检查点（含 `_EXEC_EQUIV_FIELDS` 执行等价放行）、多 `R` 共享池 `CUDAGraph`、多臂消融编排与 5 项强制开训前预检 | [trainer.py](../src/loop_omni/engine/trainer.py) · [dist.py](../src/loop_omni/engine/dist.py) · [checkpoint.py](../src/loop_omni/engine/checkpoint.py) · [cuda_graph.py](../src/loop_omni/engine/cuda_graph.py) · [ablation.py](../src/loop_omni/engine/ablation.py) · [preflight.py](../src/loop_omni/engine/preflight.py) |
| **`models`** | `MODEL_REGISTRY` 与薄装配主模型：基线 GPT、`Loop-Omni v0.4.0` 封板主模型与 `Loop-Omni v0.5.0` 动态 $K/M$ 无态宽流原型（零 `src.legacy` 依赖） | [\_\_init\_\_.py](../src/loop_omni/models/__init__.py) · [gpt.py](../src/loop_omni/models/gpt.py) · [loop_omni_v4.py](../src/loop_omni/models/loop_omni_v4.py) · [loop_omni_v5.py](../src/loop_omni/models/loop_omni_v5.py) |

### 2.3 一次训练的声明式装配与控制闭环

```mermaid
flowchart LR
    CFG["1. src/config.py\n意图 -> 推导 -> 83键白名单校验"] --> DATA["2. loop_omni/data\nTokenStream / MMSharded / LongBooks\n(多路去相关 + 语料门禁校验)"]
    CFG --> MODEL["3. loop_omni/models\nMODEL_REGISTRY.build_model\n(LoopOmniV4Model + A0 先验)"]
    MODEL --> PRE["4. loop_omni/engine/preflight.py\n账本/0B spill/零泄漏/单步/B=1 对拍"]
    MODEL --> OPT["5. loop_omni/optim\nOptimPolicy 6组硬断言\nNorMuon (Polar Express 5) + WSD"]
    DATA & OPT & PRE --> LOOP["6. loop_omni/engine/trainer.py\n微批(4k短+32k/64k长书) -> kda_carry\n-> 融合 all_reduce + post_step -> 探针/原子检查点"]
```

检查点机制由 [`../src/loop_omni/engine/checkpoint.py`](../src/loop_omni/engine/checkpoint.py) 统一维护：原子写入模型、优化器、全部数据流游标（含多泳道与 `LongBookLaneStream` 状态）、RNG 状态与配置快照。续训校验按字段语义严格分层——监控字段直接忽略，计划字段（`total_tokens` / `num_steps`）允许平滑延长接管并按步数恒等式衔接学习率，执行等价字段（`micro_batch_size`、`grad_accum_steps`、`grad_checkpoint`、`ckpt_mode`）在全局 `batch_tokens` 与 `sequence_len` 不变时放行跨档切显存配置，其余任何结构不匹配一律报错阻断。

---

<a id="架构演进脉络"></a>

## 三、`v0.1.0 → v0.4.0` 架构演进脉络（机理因果链）

各阶段完整量化跑分表、统计对比与原始证据已全部按五层规范分流至 `docs/experiments/` 与 `docs/evidence/`；本节仅串联驱动每一代架构决策的因果结构演进：

1. **基座校准期（`GPT d4 / d12`）**：验证平台自研 BPE/SuperBPE、RoPE + QK-Norm + 无参 `RMSNorm` + `ReLU^2` MLP 基座、UTF-8 字节加权 `bpb` 评测与零丢弃 `TokenStream` 契约，并建立 FP8 动态缩放边界与小模型解码重复约束（实证见 [d4-100m-bf16-vs-fp8.md](experiments/01-baseline-gpt/d4-100m-bf16-vs-fp8.md)、[d12-10b-pretrain.md](experiments/01-baseline-gpt/d12-10b-pretrain.md) 与 [legacy-gpt-and-50m](evidence/legacy-gpt-and-50m/README.md)）。
2. **`Loop-Omni v0.1.0 → v0.2.0`（50M 循环动力学确立与外推稳态）**：`v0.1.0` 首次构建三明治 `(Prelude, Core, Coda)` + `3:1 KDA:MLA` 架构与固定循环深度，却暴露出超步数外推时的隐态正交膨胀；随后 `v0.2.0` 通过 11 臂受控减法消融剥离冗余分支，确立对称几何深度分布与受控递归稳态，验证深步数外推不发散，并独立标定了后训 `VoI` 停机头的贝叶斯收益上限（实证见 [v0.1.0-50m-and-v0.2.0-ablation11.md](experiments/02-loop-omni-50m/v0.1.0-50m-and-v0.2.0-ablation11.md) 与 [v0.2.0-50m-extrap-and-voi.md](experiments/02-loop-omni-50m/v0.2.0-50m-extrap-and-voi.md)）。
3. **`Loop-Omni v0.2.1`（静态百科记忆、非对称主副逻辑与 NVRTC v2）**：引入跨 Prelude/Core 共享的双层动态 Product-Key 记忆库 `DynPKM`（因果 EMA 去中心 + 两级无辅损平滑 `tanh` 均衡路由）、Core 宽共享/窄路由非对称 `IsoExpMoE` 与四模块零外依 NVRTC v2 融合算子，确立“主干通用推理 + 宽共享主逻辑 + 窄专家副逻辑 + 离散静态事实表”四元分工（实证见 [v0.2.1-50m-dynpkm-1.5b.md](experiments/02-loop-omni-50m/v0.2.1-50m-dynpkm-1.5b.md)）。
4. **`Loop-Omni v0.3.0`（200M 全原生三模态 20B 完训与四大病灶暴露）**：接入原生视觉 4 层 `ConvStem` 与音频 `12.5 Hz` 1D Conv 前端、升级 `KDA+` 与两级 `SlotMHA`（弹性压槽 + 共享 MQA 原文表）、启用 `LoopGate` 逐词自适应停机，完成 20B 全原生多模态训练，验证了循环真降损与跨模态算力分工；但同步暴露四条必须架构级根治的深层病灶：① `c_r = 2p - 1` 把停机概率耦合进残差步长且叠有冗余 `InfiLoop`，导致推理调偏置推飞隐态；② 主干 `L1` `4096` 滑窗充当人工拐杖削弱长程压槽压力；③ 缺少跨日离线睡眠巩固闭环；④ 旧 `KDA+` 的 `β_w / (β_e + 1e-6)` 重写令探索位写梯度归零且 `k=4 DWConv` 发生前向泄污（实证见 [v0.3.0-200m-20b-multimodal.md](experiments/03-loop-omni-v0.3.0/v0.3.0-200m-20b-multimodal.md) 与 [v030-200m-20b](evidence/v030-200m-20b/README.md)）。
5. **`Loop-Omni v0.4.0`（四阶段减法收敛至封板 `3+4+1` 单金字塔）**：
   - **Phase 0（残差、梯形 STE 与核暗病根治）**：锁定 `anchor_orth_decay = 0.0` 纯 Pre-Norm 残差；以对称梯形探针 STE 与 Horvitz-Thompson 逆概率修正解析消除朴素 STE 的 `f'(1) ≈ 0` 盲区与探索位零梯度假死；根治 BF16 `slot_attn_bwd_kv` `qsub` 丢梯、`MAX_RAW_CAP = 96` 守卫与 `KDA+` 直接 `rhs`（实证见 [v0.4.0-phase0-ste-residual-and-kernels.md](experiments/04-loop-omni-v0.4.0/v0.4.0-phase0-ste-residual-and-kernels.md)）。
   - **Wave 1/2（算子正版化与冷启动/优化器加速）**：回归正版 Kimi Linear `KDA+`（去中间 `SiLU` 无上限衰减 + 连续词零 `dn_extra` 扣血 + 耦合 `β ∈ (0, 1)` + `c_t = 0` 幽灵词状态不变性）、5 步 Polar Express `NorMuon`、零泄漏冷启动先验 `A0_stat` / `A0_copy`（配 `[0, 0, 0.99, 0.05]` 安全 lag-1 核）与 `multi_lane` 去相关流（实证见 [v0.4.0-wave1-wave2-efficiency-and-kda.md](experiments/04-loop-omni-v0.4.0/v0.4.0-wave1-wave2-efficiency-and-kda.md) 与 [v040-efficiency-wave1-wave2](evidence/v040-efficiency-wave1-wave2/README.md)）。
   - **Phase 3A（蝶形双翼 6 功能组全网睡眠教师）**：确立拓扑无关 6 功能组 `>=2D` 矩阵分区、零初始化残差隐态教师、`C = 512` 分块解析 Softmax、`uint16` 锚定 KL、路由加权稀疏命中质量衰减与冻结掩码隐态 Clairaut-JVP 元反向（实证见 [v0.4.0-phase3a-sleep-teacher-jvp.md](experiments/04-loop-omni-v0.4.0/v0.4.0-phase3a-sleep-teacher-jvp.md)）。
   - **Tier-1 长上下文与 500M 九臂演进封板**：引入无长度锁的 `kda_carry_state` + 整本 `32k/64k` 长书 BPTT 混训，经前六臂四路深度审计彻底清剿 `1/8 & 3/8` 静态死头塌缩、AdamW/Log-PI 双积分极限环、球面集中悖论与 64D AABB 尺寸劫持，最终通过后三臂收敛为 **`3+4+1` 单金字塔 + L1/L2 步进方差在线几何凝聚 + 单标量 `page_disp` `GaussMax` + 精确 `VOI` + 拆分 `r=0 / r>=1` 且 `tanh` 外有界 `w_depth / b_r0` 的一阶牛顿/包络 KKT `LoopGate`** 正式封板（实证见 [v0.4.0-500m-tier1-plan-a-evolution.md](experiments/04-loop-omni-v0.4.0/v0.4.0-500m-tier1-plan-a-evolution.md)、[v0.4.0-500m-geo-single-pyramid-seal.md](experiments/04-loop-omni-v0.4.0/v0.4.0-500m-geo-single-pyramid-seal.md) 与 [v040-ablation-500m](evidence/v040-ablation-500m/README.md)）。
6. **封板揭示的纯物理双根因（指向 `v0.5.0`）**：当 `v0.4.0` 彻底清零控制器与记忆工程侧耦合病灶后，封板终版暴露出两条纯粹架构物理事实：① 逐词 NTP 令表面浅词也须预测高熵后继词，且 `R = 0` 路径仅余 `3L Prelude + 1L Coda = 4` 层偏浅；② Core 内置 `L4–L6` 三层跨时态 `KDA+`，迫使无 CE 损失的视觉/音频块也必须主动进核写入循环隐态供下游文本读取，将“跨时态写记忆”与“逐词自适应思考”结构性捆绑。下一代 `v0.5.0` 动态 $K/M$ 的 `Prelude 4L` + `Packer` + 无跨时态宽流 `Core` + `Micro-Coda` 蓝图与已落盘实码预检见 [roadmap-v0.5.0-and-rl.md](roadmap-v0.5.0-and-rl.md)、[v0.5.0-design-and-post-core-oracle.md](experiments/05-loop-omni-v0.5.0/v0.5.0-design-and-post-core-oracle.md)、[packer.py](../src/loop_omni/nn/packer.py) 与 [loop_omni_v5.py](../src/loop_omni/models/loop_omni_v5.py)。

---

<a id="v040-完整数学方程体系"></a>

## 四、`Loop-Omni v0.4.0`（封板 `3+4+1` 单金字塔）完整数学方程体系

> 本章全部方程、维度、初始化常数与更新系数均 100% 对照现役源码 [`loop_omni_v4.py`](../src/loop_omni/models/loop_omni_v4.py)、[`norm.py`](../src/loop_omni/nn/norm.py)、[`multimodal.py`](../src/loop_omni/nn/multimodal.py)、[`kda.py`](../src/loop_omni/nn/kda.py)、[`slot_pyramid.py`](../src/loop_omni/nn/slot_pyramid.py)、[`loop_gate.py`](../src/loop_omni/nn/loop_gate.py)、[`moe.py`](../src/loop_omni/nn/moe.py)、[`pkm.py`](../src/loop_omni/nn/pkm.py)、[`sleep.py`](../src/loop_omni/nn/sleep.py)、[`normuon.py`](../src/loop_omni/optim/normuon.py) 与 [`init_priors.py`](../src/loop_omni/nn/init_priors.py) 逐行核验。

### 4.1 宏观 `3+4+1` 单金字塔拓扑、封板参数账本与纯 Pre-Norm 残差干线

`v0.4.0` 将骨干排布收口为 **`3L Prelude` + `4L Core`（逐词自适应循环 $R_t \in [0, 8]$）+ `1L Coda`**，全网共配置 **`7` 层正版 `KDA+`**（`L0–L2`, `L4–L6`, `L7`）与 **`1` 套唯一三级全几何 `SlotMHA`**（`L3`，即 `core[0]`），全局共享 `DynPKM` 双点前置挂载于 `L1` 后与 `L3` 后。Coda 仅留 1 层纯读出 `KDA+ + PC MoE`（零情景金字塔查询），使单金字塔较双金字塔直接再将 L2 热显存与 L1 冷存内存砍半。

```mermaid
flowchart LR
    subgraph W_IN["清醒输入 (3L Prelude, 零滑窗)"]
        IMG["图像 / 事件视频帧"] --> VSTEM["VisionFrontendV4\nConvStem + CoordMLP2D + 2D Axial RoPE (base=100)"]
        AUD["12.5Hz Log-Mel 音频"] --> ASTEM["AudioConvStem (2L 因果 1D Conv)"]
        TXT["SuperBPE-64k 词元"] --> TNORM["AnchorRMSNorm"]
        VSTEM & ASTEM & TNORM --> PRE["Prelude: L0 KDA+ -> L1 KDA+ -> DynPKM #1 -> L2 KDA+ -> prelude_norm -> e_t & L0表"]
    end

    subgraph S_IN["睡眠输入 (清醒 0 FLOPs)"]
        S_RAW["统一流 e_t (文本重算 / 多模态缓存)"] --> S_PRE["Sleep Prelude (2L 双向 1D-RoPE, 零残差恒等起步)"]
    end

    subgraph CORE["共享 Core (4L x R_t, R∈[0,8], 拆分 r=0/r>=1 LoopGate)"]
        C_BODY["L3 唯一三级 SlotMHA (步进方差 L1/L2 + GaussMax + VOI + L0)\n-> DynPKM #2 -> L4-L6 (3L KDA+ + 64x256 Core MoE)"]
    end

    subgraph W_OUT["清醒输出 (1L 纯读出 Coda)"]
        CODA["Coda: L7 KDA+ (skip_mm 极简 q_zero_mask) + PC MoE -> norm_f -> 绑定 lm_head"]
    end

    subgraph S_OUT["睡眠输出 (清醒 0 FLOPs)"]
        S_CODA["Sleep Coda (2L 双向 1D-RoPE) -> norm_sleep -> 5 教师头"] --> S_UPD["C=512 分块解析 Softmax + uint16 锚定 KL\n-> 更新 6 组 >=2D 矩阵增量 delta -> 清空金字塔与 KDA 态"]
    end

    PRE --> CORE --> CODA
    PRE -.-> S_RAW
    S_PRE --> CORE --> S_CODA
    S_UPD -.->|"Clairaut-JVP 隐态元学习演化 196,543,488 参"| C_BODY
```

200M 参考档（$V = 65{,}536$ 绑定词表、`d = 512`、$H = 8$、$d_h = 64$、`kda_rank = 128`、$d_{\text{raw}} = 128$）的封板静态参数账本如下（严格按唯一张量去重核算，可通过 `python -B scripts/check_docs.py --verify-model-params` 在 `meta` 设备实码对拍）：

| 模块分区 | 精确结构构成 | 唯一参数量 | 占比 |
| :--- | :--- | ---: | ---: |
| **绑定词表 `wte / lm_head`** | `[65536, 512]`（`tie_embeddings = True`） | `33,554,432` | `15.84%` |
| **视觉前端（仅图像触发）** | `VisionConvStem (1,070,048)` + `CoordMLP2D (33,600)` + `Vision2DRoPEAttnBlock (1,312,776)` | `2,416,424` | `1.14%` |
| **音频前端（仅音频触发）** | `AudioConvStem`（2 层因果 `1D Conv` + 投影） | `980,224` | `0.46%` |
| **正版 `KDA+ v4`（7 层）** | `L0–L2` + `L4–L6` + `L7`（每层 `1,322,024`，耦合 `β` + `a_log`） | `9,254,168` | `4.37%` |
| **唯一三级 `SlotMHA`（`L3`）+ 全局 `L0`** | `L3` (`1,611,824`，0 学习型记忆门参) + `w_raw_mqa` & `k_raw_norm` (`65,600`) | `1,677,424` | `0.79%` |
| **Prelude / Coda MoE（4 层）** | `3L Prelude + 1L Coda`：`1×512` 共享 + `8×384 Top-2`（每层 `5,509,120`） | `22,036,480` | `10.40%` |
| **Core MoE（4 层）** | `1×1536` 宽共享 + `64×256 Top-4` 非归一化门控（每层 `27,590,656`） | `110,362,624` | `52.10%` |
| **全局共享 `DynPKM`** | `2 × 192² = 36,864` 槽，`val_dim = 512`，`topk = 8`（挂于 `L1` 与 `L3` 后） | `19,711,490` | `9.31%` |
| **块 Norm 与唯一学习型 `LoopGate`** | 8 层×4 块 Norm + 顶层 6 Norm + `w_loop (1,024)` + `w_loop_meta[3]` + `raw_alpha_loop` + `raw_w_beta_loop` | `20,485` | `0.01%` |
| **清醒路径小计** | **含 `6` 组睡眠可塑 `>=2D` 矩阵 `196,543,488` 参（`136` 张矩阵）** | **`200,013,751`** | **`94.42%`** |
| **睡眠蝶形双翼（清醒 `0 FLOPs`）** | `Sleep Prelude 2L (5,773,312)` + `Sleep Coda 2L (5,773,312)` + `norm_sleep (512)` + 5 控制头 (`269,326`) | **`11,816,462`** | **`5.58%`** |
| **★ 封板总唯一参数** | **非嵌入 `178,275,781` + 词表 `33,554,432`（`389` 个 `state_dict` 键）** | **`211,830,213`** | **`100.00%`** |

全网所有块内归一化均采用锚定中心 RMSNorm（[`AnchorRMSNorm`](../src/loop_omni/nn/norm.py)），主干全部 8 层混合块统一按标准 Pre-Norm + 残差后归一化推进（[`LoopOmniV4Block`](../src/loop_omni/models/loop_omni_v4.py)）：

$$
\operatorname{AnchorRMSNorm}(\mathbf{x};\, \mathbf{w}, s_0) = \frac{\mathbf{x}}{\sqrt{\frac{1}{d}\sum_{i=1}^{d} x_i^2 + \varepsilon}} \odot (s_0 + \mathbf{w}), \qquad \beta_{\text{dl}} = \frac{1}{\sqrt{8\,N_{\text{eff}}}}, \qquad N_{\text{eff}} = L_{\text{pre}} + R_{\text{nom}}\,L_{\text{core}} + L_{\text{coda}}
$$

$$
\mathbf{h}' = \mathbf{h} + \operatorname{AnchorRMSNorm}\!\Bigl(\operatorname{Mixer}\bigl(\operatorname{AnchorRMSNorm}(\mathbf{h};\, \mathbf{w}_{\text{pre},a}, 1)\bigr);\, \mathbf{w}_{\text{post},a}, \beta_{\text{dl}}\Bigr)
$$

$$
\mathbf{h}_{\text{out}} = \mathbf{h}' + \operatorname{AnchorRMSNorm}\!\Bigl(\operatorname{MoE}\bigl(\operatorname{AnchorRMSNorm}(\mathbf{h}';\, \mathbf{w}_{\text{pre},m}, 1),\, \Delta\mathbf{h}\bigr);\, \mathbf{w}_{\text{post},m}, \beta_{\text{dl}}\Bigr)
$$

逐项说明上述三式中的每一个变量与运算：第一式中，$\mathbf{x} \in \mathbb{R}^{d}$ 为任意词元隐向量，$\varepsilon = 10^{-6}$ 为防除零平滑底噪，分母计算向量均方根（RMS）将其尺度规整至单位能量；可学习偏移向量 $\mathbf{w} \in \mathbb{R}^{d}$ 严格零初始化并叠加固定锚点增益 $s_0 \in \mathbb{R}_{\ge 0}$（通过逐元素哈达玛积 $\odot$ 缩放），这样即使外部存在权重衰减或初始化扰动，$\mathbf{w} = \mathbf{0}$ 始终精确对应目标基准尺度 $s_0$ 而非退化归零，同时让 `Sleep Prelude` 只需将 $s_0 = 0$ 即可在第 0 步实现精确残差恒等映射。$N_{\text{eff}}$ 为名义展开有效层数（在 `3+4+1` 与 $R_{\text{nom}} = 4$ 下 $N_{\text{eff}} = 20$），残差分支出口锚点 $\beta_{\text{dl}} = (8 N_{\text{eff}})^{-1/2}$ 随深度按反平方根缩尺，使多圈深层残差叠加的方差严格保持 $O(1)$ 有界。第二、三式构成标准双子层 Pre-Norm 混合块：输入先经 $s_0 = 1$ 的前置 `AnchorRMSNorm` 分别进入序列混合器 $\operatorname{Mixer}$（`KDA+ v4` 或 `L3` 的 `SlotMHA`）与专家前馈网络 $\operatorname{MoE}$（Core 内附加跨圈特征增量 $\Delta\mathbf{h}$ 供路由感知迭代阶段），再经 $s_0 = \beta_{\text{dl}}$ 的后置 `AnchorRMSNorm` 与主干直连残差相加（GPU 上与残差加法融合成单核 `fused_residual_anchor_rmsnorm`）。全主干通过 `LoopOmniV4Config.__post_init__` 永久锁死 `anchor_orth_decay = 0.0`，Core 输入恒为上一圈纯残差隐态 $\mathbf{h}^{(r)}$，彻底消除旧版锚点拉回制造的收缩不动点阻力。

块内前馈网络采用单相 `IsoExpMoE`（[`V3IsoExpMoE`](../src/loop_omni/nn/moe.py)），全局静态知识库采用共享双层 `DynPKM`（[`V3DynPKM`](../src/loop_omni/nn/pkm.py)）：

$$
\mathbf{r}_{\text{in}} = \begin{cases} [\mathbf{x};\, \Delta\mathbf{h}] \in \mathbb{R}^{2d}, & \text{Core} \\ \mathbf{x} \in \mathbb{R}^{d}, & \text{Prelude/Coda} \end{cases}, \qquad \mathbf{s}_{\text{raw}} = \sigma(W_{\text{router}}\,\mathbf{r}_{\text{in}}), \qquad \mathcal{I}_k = \operatorname{TopK}_k(\mathbf{s}_{\text{raw}} + \mathbf{b}_{\text{exp}})
$$

$$
\mathbf{y}_{\text{moe}} = \operatorname{SwiGLU}_{\text{shared}}(\mathbf{x}) + \sum_{e \in \mathcal{I}_k} g_e\,\operatorname{SwiGLU}_e(\mathbf{x}), \qquad \mathbf{b}_{\text{exp}} \leftarrow \operatorname{clip}\!\Bigl(\bigl(\mathbf{b}_{\text{exp}} + \eta_b \operatorname{sign}(\bar{c} - \mathbf{c})\bigr) - \overline{(\cdot)},\; -2,\; 2\Bigr)
$$

$$
\mathbf{r}_{\text{pkm}} = \bigl[\operatorname{RMSNorm}(\mathbf{x});\, \Delta\mathbf{h}\bigr], \qquad g_{\text{pkm}} = \sigma(\mathbf{w}_{\text{rg}}^\top \mathbf{r}_{\text{pkm}} + b_{\text{rg}}), \qquad \hat{\mathbf{q}}_{h,a} = \frac{\mathbf{q}_{h,a} - \mathbf{\mu}_{q,h,a}^{\text{stage}}}{\|\mathbf{q}_{h,a} - \mathbf{\mu}_{q,h,a}^{\text{stage}}\|_2 + 10^{-6}}
$$

$$
u_{h,i,j} = \sigma\!\bigl(e^{\operatorname{clamp}(\ell, 0, \ln 12)}\,\hat{\mathbf{q}}_{h,1}^\top \hat{\mathbf{k}}_{h,1,i}\bigr)\cdot\sigma\!\bigl(e^{\operatorname{clamp}(\ell, 0, \ln 12)}\,\hat{\mathbf{q}}_{h,2}^\top \hat{\mathbf{k}}_{h,2,j}\bigr), \qquad \mathbf{h}_{\text{pkm}} = \mathbf{x} + g_{\text{pkm}}\,\operatorname{AnchorRMSNorm}\!\left(W_{\text{out}}\Bigl(\operatorname{SiLU}(W_{\text{vg}}\mathbf{x}_{\text{norm}}) \odot \sum_{s \in \mathcal{S}_8} \tilde{a}_s \mathbf{v}_s\Bigr);\, \mathbf{w}_{\text{pkm}}, \beta_{\text{dl}}\right)
$$

逐项说明上述四式中的每一个变量与运算：前两式刻画 `IsoExpMoE`，Core 路由输入拼接当拍隐态 $\mathbf{x}$ 与上圈增量 $\Delta\mathbf{h}$ 使不同循环圈能够按迭代进度自主分工路由不同副逻辑专家；原始亲和分 $\mathbf{s}_{\text{raw}} \in (0, 1)^{E}$ 经 `sigmoid` 计算（避免 Softmax 零和竞争抑制多专家协同），选专家时加上零辅损负载均衡偏置 $\mathbf{b}_{\text{exp}}$ 取 `Top-k` 集合 $\mathcal{I}_k$，但实际加权门控 $g_e$ 仅取自无偏置的原始 $s_{\text{raw},e}$（Core 启用 `unnorm_gate = True` 直接用原始 sigmoid 值，使低置信词元可自然降低专家贡献、免除强行拉满权重；Prelude/Coda 则归一化为 $s_{\text{raw},e} / (\sum_{e' \in \mathcal{I}_k} s_{\text{raw},e'} + 10^{-6})$）；步末仅当总命中数足够（$\sum c_e \ge 4E$）时按步长 $\eta_b = 0.002$ 沿均值负载偏差符号 $\operatorname{sign}(\bar{c} - \mathbf{c})$ 零均值化更新并裁剪于 $[-2, 2]$。后两式刻画全局共享 `DynPKM`（$H_p = 2$ 头、$K_g = 192$ 网格构成 $36{,}864$ 槽、`val_dim = 512`、`topk = 8`）：输入先拼接 $\operatorname{RMSNorm}(\mathbf{x})$ 与 $\Delta\mathbf{h}$（Prelude 处 $\Delta\mathbf{h} = \mathbf{0}$ 省略分配），投影查询向量按挂载阶段（`prelude` 与 `core` 各自维护独立因果 EMA 均值 $\mathbf{\mu}_{q}^{\text{stage}}$，步末以 `0.1` 速率更新）去中心并 L2 单位化以破除高维查询锥塌缩；两级子键 $\hat{\mathbf{k}}_{h,1}, \hat{\mathbf{k}}_{h,2}$ 在 `bias1 / bias2`（裁剪 $\pm 1.5$）与槽级 `slot_bias`（裁剪 $\pm 0.8$）引导下用无辅损平滑 `tanh` 均衡选出 `topk = 8` 槽，但实际权重 $\tilde{a}_s = u_s / (\sum_{s' \in \mathcal{S}_8} u_{s'} + 10^{-6})$ 仅由有界温度 $e^{\operatorname{clamp}(\ell, 0, \ln 12)}$（初值 $\ell = \ln 4$）的无偏置双 sigmoid 乘积 $u_{h,i,j}$ 计算；加权取出的值向量经 $\operatorname{SiLU}(W_{\text{vg}}\mathbf{x}_{\text{norm}})$ 门控调制并回投至 $d$ 维后，**`AnchorRMSNorm` 严格置于标量读门 $g_{\text{pkm}} \in (0, 1)$ 之内**，防止归一化把低读门重新放大抵消门控开关语义。

---

### 4.2 原生多模态前端：`VisionFrontendV4`（单帧双向 `2D Axial RoPE`）与 `AudioConvStem`

拆除主干 `L1` 滑窗后，图像二维几何建模完全收口于视觉前端 [`VisionFrontendV4`](../src/loop_omni/nn/multimodal.py)，文本与音频词元零经过，保证主干 `L3` 唯一 `SlotMHA` 维持纯粹 NoPE 与纯粹因果：

$$
\mathbf{c}(y, x;\, H_p, W_p) = \left[\frac{y}{\max(H_p - 1,\, 1)},\; \frac{x}{\max(W_p - 1,\, 1)},\; \ln\!\left(\frac{\max(H_p, 1)}{16}\right),\; \ln\!\left(\frac{\max(W_p, 1)}{16}\right)\right]^\top \in \mathbb{R}^{4}
$$

$$
\tilde{\mathbf{x}}_{y,x} = \mathbf{x}^{\text{stem}}_{y,x} + W_{c2}\,\operatorname{SiLU}\!\bigl(W_{c1}\,\mathbf{c}(y, x;\, H_p, W_p) + \mathbf{b}_{c1}\bigr) + \mathbf{b}_{c2}
$$

$$
\operatorname{RoPE}_{2\text{D}}(\mathbf{q};\, y, x) = \Bigl[\, R(y \cdot \mathbf{\omega})\,\mathbf{q}_{0 : d_h/2} \;;\; R(x \cdot \mathbf{\omega})\,\mathbf{q}_{d_h/2 : d_h} \,\Bigr], \qquad \omega_k = 100^{-\frac{2k}{d_h/2}},\quad k \in \left\{0,\dots,\frac{d_h}{4}-1\right\}
$$

逐项说明上述三式中的每一个变量与运算：任意输入图像在右/底边最小补齐至 `16` 像素倍数后经 4 层 `3×3/s2` 卷积（通道 `3 → 48 → 96 → 192 → 384`，每层配 `ChannelAnchorRMSNorm + SiLU`）及 `1×1` 投影（`384 → d`）得到 $H_p \times W_p$ 网格局部特征 $\mathbf{x}^{\text{stem}}_{y,x} \in \mathbb{R}^d$。第一式为每个图块 $(y, x)$ 构造四维尺度与方位坐标 $\mathbf{c}$：前两维采用 $\max(H_p - 1, 1)$ 与 $\max(W_p - 1, 1)$ 归一化至 $[0, 1]$，严格杜绝 $H_p = 1$ 单行 OCR 窄条图的除零 `NaN`；后两维取 $\ln(H_p / 16)$ 与 $\ln(W_p / 16)$，以标准 $16 \times 16$ 网格（$256 \times 256$ 分辨率）为零点编码绝对长宽比与缩放尺度。第二式通过 `4 → 64 → d` 轻量双层坐标 MLP（$W_{c1}, W_{c2}$ 配 SiLU）把全局二维位置信息写入内容特征 $\tilde{\mathbf{x}}_{y,x}$，避免后续在纯 NoPE 压槽中丢失空间位置。第三式在单层无 SwiGLU 的 Pre-Norm 单帧双向注意力块（严格掩码 `frame_group_id_i == frame_group_id_j`，带可学 `sink_sigma` 初值 `-2.0` 与 Post-SDPA sigmoid 输出门）内执行轴向分半 2D RoPE：每个注意头 $d_h = 64$ 维均分为前 $32$ 维（16 对复平面）按竖向坐标 $y$ 旋转、后 $32$ 维（16 对复平面）按横向坐标 $x$ 旋转，旋转后内积严格只依赖二维相对位移 $(\Delta y, \Delta x)$ 且原生支持任意长宽比；基数刻意采用视觉网格适配的 **`base = 100.0`**（而非文本常用的 `10000.0`），确保全部 16 组频段在 $16\text{–}64$ 网格跨度内充分活跃而不浪费后半频段。音频流则经 [`AudioConvStem`](../src/loop_omni/nn/multimodal.py) 的 2 层因果 1D 卷积（`80-bin 10ms Log-Mel → k=3/s=2 → k=5/s=4 → 12.5 Hz / 80ms`）编码；文本、视觉、音频在汇入 `L0 Prelude` 前分别通过三套独立 `AnchorRMSNorm`（`text_norm / vis_norm / aud_norm`）对齐输入能量，且复用 `SuperBPE-64k` 既有 `256` 个控制槽（`65280..65535`）。

---

### 4.3 全主干 `7` 层正版 `KDA+ v4`（Kimi Linear 无上限衰减 · 耦合 Delta-Rule · WY 分块）

在 `3+4+1` 拓扑中，全网 7 层 `KDA+ v4`（`L0–L2, L4–L6, L7`，源码 [`KDAPlusAttentionV4`](../src/loop_omni/nn/kda.py) 与 [`fused_kda_gate_prep_v4`](../src/loop_omni/kernels/fused_ops.py)）严格对齐正版 Kimi Linear KDA 数学形式，同时修补了旧代探索位写梯度截断与卷积前向泄污暗病。先给出输入隔离卷积、L2 归一化及正版门控准备方程：

$$
\tilde{\mathbf{u}}_t = \mathbf{u}_t \cdot \mathbb{I}[m_t^{\text{fwd}} > 0.5], \qquad \bigl(\mathbf{q}_t^{\text{conv}},\, \mathbf{k}_t^{\text{conv}},\, \mathbf{v}_t\bigr) = \operatorname{SiLU}\!\Bigl(\operatorname{DWConv}_{k=4}^{\text{causal}}\bigl(\tilde{\mathbf{u}};\; \text{reset}\bigr)\Bigr), \qquad \hat{\mathbf{q}}_{t,h} = \frac{\mathbf{q}_{t,h}^{\text{conv}}}{\|\mathbf{q}_{t,h}^{\text{conv}}\|_2 + \varepsilon},\quad \hat{\mathbf{k}}_{t,h} = \frac{\mathbf{k}_{t,h}^{\text{conv}}}{\|\mathbf{k}_{t,h}^{\text{conv}}\|_2 + \varepsilon}
$$

$$
\log\alpha_{t,h,i}^{\text{data}} = -\exp\!\bigl(\operatorname{clamp}(a_{\log,h},\, -6,\, 6)\bigr)\cdot \operatorname{softplus}\!\Bigl(\bigl(W_{a2}(W_{a1}\mathbf{x}_t)\bigr)_{h,i} + a_{\text{bias},h,i}\Bigr)
$$

$$
\Delta n_{\text{extra},t} = \max\!\bigl(\Delta n_{\text{skip},t} - 1,\; 0\bigr), \qquad \log\alpha_{t,h,i}^{\text{unit}} = \log\alpha_{t,h,i}^{\text{data}} - \operatorname{softplus}(w_{\text{dt},h})\,\exp\!\bigl(\operatorname{clamp}(s_{\text{dt},h},\, -4,\, 4)\bigr)\,\Delta t_{\text{phys},t}^{+} - \operatorname{softplus}(w_{n,h})\,\Delta n_{\text{extra},t}
$$

$$
\log\alpha_{t,h,i} = \mathbb{I}[c_t \ge 0]\cdot c_t \cdot \log\alpha_{t,h,i}^{\text{unit}}, \qquad \beta_{t,h} = c_t \cdot \sigma\!\bigl((W_\beta \mathbf{x}_t + \mathbf{b}_\beta)_h\bigr) \in [0, 1)
$$

逐项说明上述四式中的每一个变量与运算：第一式中，$\mathbf{u}_t = [W_q\mathbf{x}_t;\, W_k\mathbf{x}_t;\, W_v\mathbf{x}_t] \in \mathbb{R}^{3d}$ 是零拷贝合并大 GEMM 产出的原始投影向量；在 Core 的 `L4–L6` 中，先以二值掩码 $\mathbb{I}[m_t^{\text{fwd}} > 0.5]$ 将 `explore_0 / probe_skip` 幽灵探针词清零后再送入 `k=4` 因果深度卷积 $\operatorname{DWConv}_{k=4}^{\text{causal}}$（文档重置位 `reset` 自动截断跨文档历史抽头，卷积核初始化为恒等 `[0, 0, 0, 1]`），防止幽灵词经卷积抽头污染后续真实词的状态（同时在 `L7` Coda 对 `R=0` 跳核多模态词附加 `q_zero_mask` 清零查询而不阻断状态更新）；卷积后过 `SiLU` 并沿头维 $d_h$ 做 FP32 L2 单位球归一化得到 $\hat{\mathbf{q}}_{t,h}, \hat{\mathbf{k}}_{t,h} \in \mathbb{S}^{d_h - 1}$，锁定后续 Delta-Rule 特征值有界。第二式为正版 Kimi Linear KDA 数据依赖细粒度对数衰减：低秩投影 $W_{a2}(W_{a1}\mathbf{x}_t)$（秩 `kda_rank = 128`）**刻意去除中间 `SiLU`** 并用 $-\exp(a_{\log,h})\operatorname{softplus}(\cdot)$ 替代旧版 `logsigmoid`，彻底拔除了 `103` 词初始半衰期硬顶与长跨度梯度消失；初始化时 $a_{\log,h}$ 在 $[0, \ln 16]$ 均匀分布（跨头覆盖 $1\times\text{–}16\times$ 时间尺度，限幅 $[-6, 6]$ 防数值溢出），通道偏置 $a_{\text{bias},h,i} = \operatorname{softplus}^{-1}(\operatorname{LogSpace}(0.001, 0.1))$，使第 0 步半衰期平滑覆盖 `0.43–693` 词且无跨度上限。第三式整合两类物理间隔衰减：多模态异步时间步 $\Delta t_{\text{phys},t}^{+} = \max(\Delta t_{\text{phys},t}, 0)$ 由 $\operatorname{softplus}(w_{\text{dt},h})\exp(\operatorname{clamp}(s_{\text{dt},h}, -4, 4))$ 调制（初值 $w_{\text{dt}} = -3.0, s_{\text{dt}} = 0$）；跳核步数间隔 $\Delta n_{\text{skip},t}$ 严格减去 `1` 后下截于 `0` 得 $\Delta n_{\text{extra},t}$，保证常规连续词（$\Delta n_{\text{skip}} = 1$）对 $w_n$（初值 `-3.0`）产生严格 `0.0` 额外衰减与 `0.0` 梯度，仅在 Core 真实跳步时按跨步数补扣衰减。第四式用门控乘子 $c_t$（来自 Core 圈内 `m_r`，正常词 `1`、幽灵探针前向 `0` 带 STE 梯度）统一门控 $\log\alpha_{t,h,i}$ 与耦合学习率 $\beta_{t,h}$：当幽灵探针 $c_t = 0$ 时 $\log\alpha = 0$ 且 $\beta = 0$，保证矩阵态严格不变（$\mathbf{S}_t \equiv \mathbf{S}_{t-1}$）同时在 $c_t = 0^+$ 保留精确右导数 STE；耦合单一 $\beta_{t,h} \in [0, 1)$（`b_beta` 零初始化即初值 `0.5`）取代旧版解耦 `β_e / β_w`，从代数上严格守住 Delta-Rule 不动点 $(1 - \beta)\hat{\mathbf{v}} + \beta\mathbf{v} = \mathbf{v}$。

随后在 FP32 精度下执行带文档重置的块并行 WY Delta-Rule 状态递推（块宽 `chunk_size = 64`，源码 [`kda_plus_chunk_wy_v4_eager`](../src/loop_omni/kernels/kda_plus.py) 与 NVRTC 核逐位等价）及头级归一化输出门控：

$$
\mathbf{S}_{t,h}^{\text{dec}} = (1 - \text{reset}_t)\,\operatorname{diag}\!\bigl(\exp(\log\mathbf{\alpha}_{t,h})\bigr)\,\mathbf{S}_{t-1,h}, \qquad \hat{\mathbf{v}}_{t,h} = (\mathbf{S}_{t,h}^{\text{dec}})^\top \hat{\mathbf{k}}_{t,h}, \qquad \mathbf{S}_{t,h} = \mathbf{S}_{t,h}^{\text{dec}} + \beta_{t,h}\,\hat{\mathbf{k}}_{t,h}(\mathbf{v}_{t,h} - \hat{\mathbf{v}}_{t,h})^\top
$$

$$
\mathbf{y}_{t,h} = \mathbf{S}_{t,h}^\top \hat{\mathbf{q}}_{t,h}, \qquad \tilde{\eta}_{t,h} = \operatorname{clip}\!\left(\frac{\|\mathbf{v}_{t,h} - \hat{\mathbf{v}}_{t,h}\|_2}{\|\mathbf{v}_{t,h}\|_2 + \|\hat{\mathbf{v}}_{t,h}\|_2 + 10^{-6}},\; 0,\; 1\right)
$$

$$
\mathbf{o}_t = W_o\,\operatorname{concat}_{h=0}^{H-1}\!\Bigl(\operatorname{HeadAnchorRMSNorm}_h(\mathbf{y}_{t,h}) \odot \sigma\!\bigl((W_{g2}\operatorname{SiLU}(W_{g1}\mathbf{x}_t))_h\bigr)\Bigr)
$$

逐项说明上述三式中的每一个变量与运算：第一式中，$\mathbf{S}_{t,h} \in \mathbb{R}^{d_h \times d_h}$ 为第 $h$ 个注意头的 FP32 键值关联记忆矩阵，每拍先按文档边界重置标志 $\text{reset}_t \in \{0, 1\}$ 清零旧文档态，再以逐通道对角衰减 $\exp(\log\mathbf{\alpha}_{t,h}) \in (0, 1]^{d_h}$ 遗忘旧关联得 $\mathbf{S}_{t,h}^{\text{dec}}$；随后用单位键 $\hat{\mathbf{k}}_{t,h}$ 读出当前旧预测值 $\hat{\mathbf{v}}_{t,h} \in \mathbb{R}^{d_h}$，按 Delta-Rule 将误差向量 $\mathbf{v}_{t,h} - \hat{\mathbf{v}}_{t,h}$ 以步长 $\beta_{t,h}$ 秩一写回（训练与批前向在长度为 64 的分块内将递推等价改写为 FP32 下三角 WY 线性系统求逆，且右端直接计算 $\mathbf{rhs} = \beta_w \mathbf{v} - \beta_e \mathbf{v}_{\text{init}}$ 彻底根除旧版 `β_w/(β_e + 1e-6)` 导致的探索位零写梯度 Bug；$T = 1$ 无梯度流式解码则走零拷贝原生单步递推）。第二式以单位查询 $\hat{\mathbf{q}}_{t,h}$ 读出通道输出 $\mathbf{y}_{t,h} \in \mathbb{R}^{d_h}$，同时无额外参数副产有界相对预测惊奇度 $\tilde{\eta}_{t,h} \in [0, 1]$（经 `.detach()` 隔离梯度，供诊断与跨层遥测使用）。第三式对每个注意头独立施加 `HeadAnchorRMSNorm`（$s_0 = 1$），并乘以低秩输出门 $\sigma(W_{g2}\operatorname{SiLU}(W_{g1}\mathbf{x}_t))$（维度 `d → 128 → d`，与 `HeadAnchorRMSNorm` 在 GPU 上融合为 `fused_head_anchor_rmsnorm` 单核），最后经输出投影 $W_o \in \mathbb{R}^{d \times d}$ 汇聚回主干。

---

### 4.4 `L3` 唯一单金字塔全几何三级 `SlotMHA`（步进方差凝聚 · `GaussMax` · 精确 `VOI` · 纯计数 `SSMax`）

全网仅在 Core 首层 `L3`（`core[0]`）部署唯一一套无滑窗三级情景记忆金字塔 [`SlotPyramidAttentionV4`](../src/loop_omni/nn/slot_pyramid.py)（输入侧一次压缩 `e_anchor`，同一序列的多圈 Core 迭代反复复用该套预压缩池，仅更新查询侧 $Q$）。全三层保持**纯 NoPE、100% 纯因果、0 学习型记忆门控参、0 记忆 STE、0 PI**。

#### 4.4.1 L1 / L2 独立局域相邻步进方差因果 EMA（8 头自平衡标尺）

为彻底消灭全局中心方差 `k_mean_ema` 混入长程话题漂移而饿死慢变头的问题，[`SlotPyramidAttentionV4`](../src/loop_omni/nn/slot_pyramid.py) 为 L1 词键与 L2 闭合槽键分别维护独立的每头局域相邻步进方差持久化缓冲（均初始化为 $2 d_h$，精确匹配独立 L2 归一/RMS 归一随机键的相邻欧氏平方期望 $\mathbb{E}[\|\mathbf{k}_t - \mathbf{k}_{t-1}\|_2^2] = 2 d_h$），在步末 `post_step()` 单次融合 `all_reduce` 后以固定速率 `0.05` 更新：

$$
v_{k,h}^{\text{ema}} \leftarrow 0.95\,v_{k,h}^{\text{ema}} + 0.05\,\max\!\left(10^{-4},\; \frac{\sum_{(b,t) \in \mathcal{P}_k} \|\mathbf{k}_{b,t,h} - \mathbf{k}_{b,t-1,h}\|_2^2}{|\mathcal{P}_k|}\right), \qquad \sigma_{k,h} = \sqrt{\max\!\bigl(v_{k,h}^{\text{ema}},\, 10^{-4}\bigr)}
$$

$$
v_{\text{slot},h}^{\text{ema}} \leftarrow 0.95\,v_{\text{slot},h}^{\text{ema}} + 0.05\,\max\!\left(10^{-4},\; \frac{\sum_{s \in \mathcal{P}_{\text{slot},h}} \|\bar{\mathbf{k}}_{s,h}^{(1)} - \bar{\mathbf{k}}_{s-1,h}^{(1)}\|_2^2}{|\mathcal{P}_{\text{slot},h}|}\right), \qquad \sigma_{\text{slot},h} = \sqrt{\max\!\bigl(v_{\text{slot},h}^{\text{ema}},\, 10^{-4}\bigr)}
$$

逐项说明上述两式中的每一个变量与运算：第一式中，$\mathbf{k}_{b,t,h} \in \mathbb{R}^{d_h}$ 为经 `k_norm`（`HeadAnchorRMSNorm`）归一化后的词元键向量，统计集合 $\mathcal{P}_k$ 严格限定为同文档且同模态的相邻词对（`doc_id[b,t] == doc_id[b,t-1]` 且 `modality_id[b,t] == modality_id[b,t-1]`），剔除文档/模态跳变对局部步长尺度的污染；步进方差下截于 $10^{-4}$ 后开方得到每头 L1 局部变化标尺 $\sigma_{k,h} \in \mathbb{R}_{>0}$。第二式中，$\bar{\mathbf{k}}_{s,h}^{(1)} \in \mathbb{R}^{d_h}$ 为闭合后的 L1 细槽质心键，统计集合 $\mathcal{P}_{\text{slot},h}$ 严格限定为同一 `(b, h)` 池内同文档的相邻闭合槽对（纯 GPU 经 `searchsorted` 与 `scatter_add_` 零 `.item()` 统计，兼容 CUDA Graph 捕获态边界），开方得每头 L2 槽间变化标尺 $\sigma_{\text{slot},h}$。由于两级变化点检验各自除以对应头的局域步进标准差，快变头与慢变头天然在同一无量纲坐标系下竞争开槽/开页，全网单一阈值 $\tau_{\text{cold}}$ 与 $\tau_{\text{hot}}$ 初值均可干净归于 `1.0` 且自动保持 8/8 头全活均衡。

#### 4.4.2 L1 冷存：零参数在线几何凝聚封槽与平滑无 STE 词质量权重

$$
w_{\text{eff},t,h} = \sigma\!\Bigl(\bigl(W_w\operatorname{RMSNorm}(\mathbf{x}_t) + \mathbf{b}_w\bigr)_h\Bigr) \in (0, 1), \qquad \bar{\mathbf{k}}_{\text{open}} = \frac{\sum_{j \in \text{open}} w_{\text{eff},j,h}\,\mathbf{k}_{j,h}}{\max\bigl(\sum_{j \in \text{open}} w_{\text{eff},j,h},\, 10^{-12}\bigr)}
$$

$$
b_{t,h}^{\text{open}} = \text{forced}_t \lor \left(\frac{\|\mathbf{k}_{t,h} - \bar{\mathbf{k}}_{\text{open}}\|_2}{\sigma_{k,h}} > \tau_{\text{cold,eff}}\right), \qquad \tau_{\text{cold,eff}} = \begin{cases} \tau_{\text{cold}}\,\exp\!\bigl(\operatorname{clip}(-0.5\,\delta_{\text{slot}}, -20, 20)\bigr), & \text{显式传 }\delta_{\text{slot}} \\ \tau_{\text{cold}}\,\beta_{\text{cold}}^{0.5}, & \text{默认预算模式} \end{cases}
$$

逐项说明上述两式中的每一个变量与运算：第一式仅保留唯一平滑无 STE 的词元重要性标量 $w_{\text{eff},t,h} \in (0, 1)$（`w_w` 将 `RMSNorm(x_t)` 线性映射到 $H$ 维并过 sigmoid，**彻底去除旧版 `0.05` 地板且与开槽动作 `b_open` 彻底解耦**），使合并槽内的废话/填充词可自然压权至 `~0.001`、调高冷存预算时零权重漂移；开放槽当前加权质心 $\bar{\mathbf{k}}_{\text{open}}$ 以已并入词的 $w_{\text{eff}}$ 为质量实时维护。第二式由单 warp 零溢出核 [`slot_cohesion_seal_v4`](../src/loop_omni/kernels/slot_mha.py) 严因果执行：当遇到文档/模态强制边界 $\text{forced}_t$（或 $t = 0$），或者新词键 $\mathbf{k}_{t,h}$ 偏离当前开放槽质心 $\bar{\mathbf{k}}_{\text{open}}$ 的归一化欧氏距离严格超过有效半径 $\tau_{\text{cold,eff}}$ 时（实现上等价比较平方距离 $\|\mathbf{k}_{t,h} - \bar{\mathbf{k}}_{\text{open}}\|_2^2 > (\tau_{\text{cold,eff}}\,\sigma_{k,h})^2$），立即封存旧槽并开启新槽，否则将新词并入当前槽。语义连续的重复/刷水段不再受人工 `M_1` 上限强行切碎，话题或关键实体拐点则即时独立封槽；推理期调节冷存价格 $\beta_{\text{cold}} > 0$（放大 $\beta_{\text{cold}}$ 扩大凝聚半径、减少冷槽数）或显式偏置 $\delta_{\text{slot}}$ 无需任何额外训练即可严格单调生效。闭合后的每个 L1 槽精确保存质量守恒元组 $(m_s^{(1)}, \bar{\mathbf{k}}_s^{(1)}, \bar{\mathbf{v}}_s^{(1)}, \sigma_s)$（其中 $\sigma_s$ 为槽内键散布标准差）。

#### 4.4.3 L2 热存：零参数在线几何凝聚章页、质量守恒散布 $\sigma_p$ 与 `GaussMax` 极值选页

$$
\text{seal\_page}_{s,h} = \text{doc\_change}_s \lor (c_{\text{cur}} \ge c_{\max}) \lor \left(c_{\text{cur}} \ge c_{\min} \land \frac{\|\bar{\mathbf{k}}_{s,h}^{(1)} - \bar{\mathbf{k}}_{\text{page}}\|_2}{\sigma_{\text{slot},h}} > \tau_{\text{hot,eff}}\right), \qquad \tau_{\text{hot,eff}} = \tau_{\text{hot}}\,\beta_{\text{hot}}^{0.5}
$$

$$
M_p^{(2)} = \sum_{s \in p} m_s^{(1)}, \quad \bar{\mathbf{k}}_p^{(2)} = \frac{1}{M_p^{(2)}}\sum_{s \in p} m_s^{(1)}\bar{\mathbf{k}}_s^{(1)}, \quad \bar{\mathbf{v}}_p^{(2)} = \frac{1}{M_p^{(2)}}\sum_{s \in p} m_s^{(1)}\bar{\mathbf{v}}_s^{(1)}, \quad \sigma_p = \sqrt{\max\!\left(0,\; \frac{\sum_{s \in p} m_s^{(1)}\|\bar{\mathbf{k}}_s^{(1)}\|_2^2}{M_p^{(2)}} - \|\bar{\mathbf{k}}_p^{(2)}\|_2^2\right)}
$$

$$
\operatorname{score}_{\text{GM}}(\mathbf{q}, p) = \mathbf{q}^\top \bar{\mathbf{k}}_p^{(2)} + \frac{\|\mathbf{q}\|_2}{\sqrt{d_h}}\,\sigma_p\,\sqrt{2\ln c_p}
$$

逐项说明上述三式中的每一个变量与运算：第一式定义 L2 在线几何凝聚切页机（[`l2_pack_pages_v4`](../src/loop_omni/kernels/slot_mha.py) 中的单 warp 核 `l2_cohesion_seal_kernel`）：对每头闭合 L1 槽流维护当前未闭合页的槽计数 $c_{\text{cur}}$ 与加权键均值 $\bar{\mathbf{k}}_{\text{page}}$，当遇到跨文档边界、页内槽数触及硬上限 $c_{\max} = 32$（锁死单页冷展开的 $O(1)$ 最坏尾延迟），或在满足最小槽数 $c_{\min} = 4$（防止 1–3 槽碎片页膨胀热表）后新闭合槽距当前页质心的归一化距离超出 $\tau_{\text{hot,eff}}$（若显式传入 `page_bias_offset` $\delta_{\text{page}}$ 则按 $\tau_{\text{hot}}\exp(-0.5\,\delta_{\text{page}})$ 覆写；关闭自适应开关时退化为定长 `l2_page_size = 16` 打包）即闭合当前页并记录其严格因果闭合词位 `page_close_pos[p]`，保证仅当 `page_close_pos[p] < q_tok` 时查询 $q_{\text{tok}}$ 才可看到该页。第二式在单遍归约中以 100% 严格质量守恒算出每页总质量 $M_p^{(2)}$、质心键 $\bar{\mathbf{k}}_p^{(2)}$、质心值 $\bar{\mathbf{v}}_p^{(2)}$ 与**全页唯一 1 个标量**键散布标准差 $\sigma_p \ge 0$（`page_disp`），彻底砍掉每页占用 $2 d_h$ 空间的 64D AABB 包围盒 `[k_min, k_max]`，使单页热显存与 `l2_hot_fwd_kernel` 的 HBM 读流量直接近减半。第三式给出基于高维各向同性高斯极值统计的 `GaussMax` 选页评分：若页内 $c_p$ 个槽键围绕质心 $\bar{\mathbf{k}}_p^{(2)}$ 以总散布 $\sigma_p$ 分布，其在任意查询方向 $\mathbf{q} \in \mathbb{R}^{d_h}$ 上的单轴投影标准差为 $\frac{\|\mathbf{q}\|_2}{\sqrt{d_h}}\sigma_p$，于是 $c_p$ 个样本最大投影的极值期望增量精确为 $\frac{\|\mathbf{q}\|_2}{\sqrt{d_h}}\sigma_p\sqrt{2\ln c_p}$——该项随 $d_h$ 反向缩尺，彻底根治了 64D AABB 随 $O(d_h\sqrt{\ln c_p})$ 虚胖引发的异质页长尺寸劫持。

#### 4.4.4 纯计数 `SSMax`、零参数精确 `VOI` 冷→热带宽门、单 Softmax 两跳合并与 `L0` 微注意

$$
s_{t,h}^{\text{ss}} = \frac{1 + \gamma_h^{\text{ss}}\ln\!\bigl(\max(1,\, N_{\text{vis}}(t))\bigr)}{\sqrt{d_h}}, \qquad N_{\text{vis}}(t) = t - \text{doc\_start}(t) + 1
$$

$$
\operatorname{lgt}_{\text{needle}}(p) = \ln\!\left(\frac{M_p^{(2)}}{c_p}\right) + s_{t,h}^{\text{ss}}\,\operatorname{score}_{\text{GM}}(\mathbf{q}_{t,h}, p), \qquad \operatorname{lgt}_{\text{needle}}(s) = \ln\!\left(\frac{m_s^{(1)}}{\text{len}_s}\right) + s_{t,h}^{\text{ss}}\!\left(\mathbf{q}_{t,h}^\top \bar{\mathbf{k}}_s^{(1)} + \frac{\|\mathbf{q}_{t,h}\|_2}{\sqrt{d_h}}\,\sigma_s\sqrt{2\ln \text{len}_s}\right)
$$

$$
\operatorname{VOI}_{t,h} = \operatorname{logsumexp}\!\Bigl(\bigl\{\operatorname{lgt}_{\text{needle}}(p)\bigr\}_{p \in \operatorname{Top}K_2} \cup \bigl\{\max_{s \in \mathcal{U}_{\ge 2}} \operatorname{lgt}_{\text{needle}}(s)\bigr\}\Bigr) - \operatorname{lse}_{\text{hot},t,h}, \qquad \text{want\_fetch}_{t,h} = \bigl(\operatorname{VOI}_{t,h} > \tau_{\text{bw,eff}}\bigr) \land \text{valid}_t
$$

$$
\tau_{\text{bw,eff}} = \begin{cases} \tau_{\text{bw}} - \delta_{\text{bw}}, & \text{显式传 }\delta_{\text{bw}} \\ \tau_{\text{bw}} + \ln\beta_{\text{bw}}, & \text{默认预算模式} \end{cases}, \qquad \operatorname{ExpandScore}(s) = \frac{\alpha_{t,h,s}\cdot \operatorname{softplus}\!\bigl(\beta_{0,h} + \beta_{1,h}\,\sigma_s\bigr)}{\max(\text{len}_s,\, 1)}
$$

逐项说明上述四式中的每一个变量与运算：第一式定义与记忆预算彻底解耦的纯因果 `SSMax` 温度缩放 $s_{t,h}^{\text{ss}}$：仅依赖当前文档内实际已见原始词数 $N_{\text{vis}}(t)$ 与每头可学对数斜率 $\gamma_h^{\text{ss}}$（零初始化），无论推理或睡眠期怎样调节冷槽/热页密度，注意力熵标度恒零漂移。第二、三式由热路核 [`l2_hot_read_v4`](../src/loop_omni/kernels/slot_mha.py) 在读取常驻热池（闭合 L2 粗页 + 未闭合尾页 L1 细槽 + 开放尾槽 + `sink_sigma`）得到粗输出 $\mathbf{o}_{\text{hot}}$ 与归一化分母对数 $\operatorname{lse}_{\text{hot},t,h}$ 的同时零额外扫描副产出精确信息价值 `VOI`：对选出的 `Top-K_2` 闭合 L2 页（4k 训练设 $K_2 = 4$，1M–10M 推理零参数扩至 $16$），以单槽平均质量 $\ln(M_p^{(2)}/c_p)$ 叠加 `GaussMax` 极值分数估算该页内部最锐单槽可能产生的最高 logit $\operatorname{lgt}_{\text{needle}}(p)$；同时对未闭合尾页内所有多词 L1 细槽集合 $\mathcal{U}_{\ge 2}$（$\text{slot\_ends}[s] < t \land \text{len}_s \ge 2$）用完全同构的公式估算槽内藏针极值 $\operatorname{lgt}_{\text{needle}}(s)$ 并取最大值，避免文档较短尚未封页时漏检冷针；二者经 `logsumexp` 汇聚并减去当前热分布总配分函数 $\operatorname{lse}_{\text{hot},t,h}$ 即得冷池相对热显存的对数信息增量 $\operatorname{VOI}_{t,h}$（无任何候选时赋值 `-20.0`）。第四式以纯确定性门槛 $\operatorname{VOI}_{t,h} > \tau_{\text{bw,eff}}$ 判定是否触发冷存两跳展开（零学习参、零 STE、零探索浪涌）：仅对 `want_fetch == True` 的 `(q, h)` 发起 `l2_twohop_expand_attn_v4`（在**同一个 Softmax** 中把 `Top-K_2` 页粗槽精确替换为其全部 L1 子槽，100% 保持概率质量守恒）及历史 `L0` 微注意，未触发头直接沿用 $\mathbf{o}_{\text{hot}}$ 与 `L0` 局部 `32` 词输出；全批为 `False` 时在训练与推理期同步 100% 跳过冷核。`L0` 原文微注意共享全局投影 $W_{\text{raw\_mqa}} \in \mathbb{R}^{d_{\text{raw}} \times d}$（$d_{\text{raw}} = 2 d_h = 128$，切分 `k_raw, v_raw [N, 64]`）并由每层 `q_raw_proj [H, d_h, d_h]` 映射查询，在单次因果微注意中严格合并两个互斥集合：① 紧邻查询的最近 `W_local = 32` 个同文档原词（无条件直读、路由偏置 `0`）；② 两跳展开按单位词密度 $\operatorname{ExpandScore}(s)$（$\alpha_{t,h,s}$ 为单 Softmax 注意权，$\beta_{0,h}, \beta_{1,h}$ 初值均为 `1.0`）选出的 `top-K_1 = 4` 个历史 L1 细槽原文（严限 `pos < t - 32`，历史上限 `64` 词，合共 `MAX_RAW_CAP = 96`，`group_size = 10` 合并访存零未来泄漏，训练期叠加 `15% Raw-Drop` 强迫粗槽自力更生），经 `raw_norm` 与门控 `σ(g_raw)` 叠加回主干注意力输出。

---

### 4.5 全网唯一学习型门控：拆分 `r=0 / r>=1` 球面 EMA `LoopGate`、梯形 STE 与原对偶四维预算

`LoopGate` 是全网唯一保留的学习型标量控制门（源码 [`nn/loop_gate.py`](../src/loop_omni/nn/loop_gate.py) 与 [`LoopOmniV4Model._run_core`](../src/loop_omni/models/loop_omni_v4.py)）。为同时保留 $R \in [0, 8]$ 跨模态省算自由度、根除开局 `R=0/R=8` U 型双峰，并切断深度偏置与控制阈值耦合，门控按首圈（$r = 0$，尚未经过 Core、$\Delta\mathbf{h} \equiv \mathbf{0}$）与续算圈（$r \ge 1$，含真实残差变化）实行严格双轨统计与有界外置偏置。

#### 4.5.1 拆分 `r = 0` 与 `r >= 1` 因果球面 EMA 标准化与 `tanh` 外有界 `w_depth / b_r0`

先将全部控制标量参数化为严格有界或严格正函数：

$$
\alpha_{\text{loop}} = \operatorname{softplus}(\text{raw\_alpha\_loop}) > 0, \qquad w_{\text{depth}} = -1.2\,\sigma(w_{\text{meta},0}) \in (-1.2,\; 0)
$$

$$
b_{r0} = 2\tanh\!\left(\frac{w_{\text{meta},2}}{2}\right) \in (-2,\; +2), \qquad w_{\beta,\text{loop}} = \operatorname{softplus}(\text{raw\_w\_beta\_loop}) > 0
$$

逐项说明上述控制标量参数化中的每一个变量与运算：四个自由标量均经光滑单调映射严格约束在物理安全区间并归入 `adamw_nodcy`（`wd = 0`）防止权重衰减拉偏零点。可学内容增益 $\alpha_{\text{loop}} > 0$ 通过 `softplus` 映射自 `raw_alpha_loop`（初值 `0.35`），以平滑小初值起步避免第 1 步随机投影被过度放大制造 `R=0/R=8` U 型双峰，随后在训练中自适应舒张；线性深度衰减斜率 $w_{\text{depth}} \in (-1.2, 0)$ 通过 $-1.2\,\sigma(w_{\text{meta},0})$ 映射（$w_{\text{meta},0}$ 初值 `0.0` 对应每圈 `-0.60`），严格非正从代数上保证睡眠期放开循环至 $R \to 16$ 时必然有限停机，而 `-1.2` 有界下限则防止深度斜率跑飞彻底淹没内容信号；首圈独立截距 $b_{r0} \in (-2, +2)$ 通过 $2\tanh(w_{\text{meta},2} / 2)$ 映射（$w_{\text{meta},2}$ 初值 `0.65` 对应 `+0.628`），将首次入核门槛与后续深圈线性深度斜率彻底解耦；预算价格灵敏度 $w_{\beta,\text{loop}} > 0$ 通过 `softplus` 映射自 `raw_w_beta_loop`（初值 `1.0`），确保硬件算力价格响应严格单调递增。

接着将线性投影向量 $\mathbf{w}_{\text{loop}} \in \mathbb{R}^{2d}$ 对半拆为 $\mathbf{w}_h = \mathbf{w}_{\text{loop}, :d}$ 与 $\mathbf{w}_{\Delta h} = \mathbf{w}_{\text{loop}, d:}$ 并 L2 单位化为 $\hat{\mathbf{w}}_h, \hat{\mathbf{w}}_{\Delta h} \in \mathbb{S}^{d-1}$，所有主干隐态输入一律经停梯度 $\operatorname{sg}(\cdot)$ 隔离主干表征。在 $r = 0$（首次入核判别，完全不读取恒零的 $\Delta\mathbf{h}$、相对变化率与 $w_{\text{depth}}$）分支中：

$$
\mathbf{h}_c = \operatorname{skip\_norm}\bigl(\operatorname{sg}(\mathbf{h}_t^{(0)})\bigr) - \mathbf{\mu}_h^{\text{ema}}, \qquad z_{\text{raw}}^{(0)} = \sqrt{d}\left\langle \frac{\mathbf{h}_c}{\|\mathbf{h}_c\|_2 + 10^{-6}},\; \hat{\mathbf{w}}_h \right\rangle, \qquad z_{\text{std}}^{(0)} = \frac{z_{\text{raw}}^{(0)} - \mu_{z_0}^{\text{ema}}}{\sqrt{\max(v_{z_0}^{\text{ema}},\, 10^{-4})}}
$$

$$
s_{t,0}^{\text{raw}} = \alpha_{\text{loop}}\,z_{\text{std}}^{(0)}, \qquad u_{t,0} = 4\tanh\!\left(\frac{s_{t,0}^{\text{raw}}}{4}\right) + b_{r0} + b_{\text{ctrl,loop}} + \Delta_{\beta,\text{loop}}, \qquad p_{t,0} = \sigma(u_{t,0})
$$

逐项说明上述 $r = 0$ 首圈分支中的每一个变量与运算：首圈尚未进入 Core，状态增量 $\Delta\mathbf{h}_t^{(0)} \equiv \mathbf{0}$，若与 $r \ge 1$ 混入同一标准化缓冲会严重拉偏均值与方差并导致视觉/简单文本在开局即被误踢入 `R = 0`。因此本分支仅对 `skip_norm(sg(h_t^(0)))` 减去持久化因果均值 $\mathbf{\mu}_h^{\text{ema}} \in \mathbb{R}^d$ 得去中心向量 $\mathbf{h}_c$，L2 单位化后与单位权向量 $\hat{\mathbf{w}}_h$ 求内积并乘以 $\sqrt{d}$ 抵消 $d$ 维球面集中效应（防止随宽度 $d$ 按 $1/\sqrt{d}$ 坍缩），再经首圈专属因果统计 $(\mu_{z_0}^{\text{ema}}, v_{z_0}^{\text{ema}})$（下限护栏 $10^{-4}$）标准化为严格零均值、单位标准差的 $z_{\text{std}}^{(0)}$；乘以增益 $\alpha_{\text{loop}}$ 并经 $4\tanh(\cdot/4)$ 有界压缩于 $(-4, 4)$ 后，在 **`tanh` 之外** 叠加首圈独立截距 $b_{r0}$、全局牛顿控制阈值 $b_{\text{ctrl,loop}}$（初值 `+1.6`，移出 AdamW）及算力价格偏移 $\Delta_{\beta,\text{loop}} = -w_{\beta,\text{loop}}\ln\beta_{\text{compute}}$（推理期若显式传 `loop_bias_offset` 则直接以其替代），最后过 sigmoid 给出首次入核概率 $p_{t,0} \in (0, 1)$。

在 $r \ge 1$（深思续算判别，融合上一圈真实残差增量 $\Delta\mathbf{h}_t^{(r)}$ 与相对变化幅值）分支中：

$$
\Delta\mathbf{h}_c = \operatorname{soft\_floor\_norm}\bigl(\operatorname{sg}(\Delta\mathbf{h}_t^{(r)});\, 0.05^2\bigr) - \mathbf{\mu}_{\Delta h}^{\text{ema}}, \qquad \text{rel}_c = \ln\!\left(1 + \frac{\operatorname{rms}(\operatorname{sg}(\Delta\mathbf{h}_t^{(r)}))}{\operatorname{rms}(\operatorname{sg}(\mathbf{h}_t^{(r)})) + 10^{-6}}\right) - \mu_{\text{rel}}^{\text{ema}}
$$

$$
z_{\text{raw}}^{(r)} = \sqrt{d}\,\langle \hat{\mathbf{h}}_c,\, \hat{\mathbf{w}}_h \rangle + \sqrt{d}\,\langle \widehat{\Delta\mathbf{h}}_c,\, \hat{\mathbf{w}}_{\Delta h} \rangle + w_{\text{meta},1}\,\text{rel}_c, \qquad z_{\text{std}}^{(r)} = \frac{z_{\text{raw}}^{(r)} - \mu_{z_r}^{\text{ema}}}{\sqrt{\max(v_{z_r}^{\text{ema}},\, 10^{-4})}}
$$

$$
s_{t,r}^{\text{raw}} = \alpha_{\text{loop}}\,z_{\text{std}}^{(r)}, \qquad u_{t,r} = 4\tanh\!\left(\frac{s_{t,r}^{\text{raw}}}{4}\right) + w_{\text{depth}}\,(r - 1) + b_{\text{ctrl,loop}} + \Delta_{\beta,\text{loop}}, \qquad p_{t,r} = \sigma(u_{t,r})
$$

逐项说明上述 $r \ge 1$ 续算分支中的每一个变量与运算：软地板归一化定义为 $\operatorname{soft\_floor\_norm}(\mathbf{x};\, f) = \mathbf{x} / \sqrt{\frac{1}{d}\sum_i x_i^2 + f}$，取加性平方地板 $f = 0.05^2$ 处理 $\operatorname{sg}(\Delta\mathbf{h}_t^{(r)})$，确保当隐态已趋于不动点（$\Delta\mathbf{h} \to \mathbf{0}$）时微弱残差不会被普通 RMSNorm 强行放大为纯噪声方向；相对变化幅值 $\operatorname{rms}(\Delta\mathbf{h}) / (\operatorname{rms}(\mathbf{h}) + 10^{-6})$ 经 $\ln(1 + \cdot)$ 压缩重尾并减去因果均值 $\mu_{\text{rel}}^{\text{ema}}$ 得 $\text{rel}_c$，再由标量权 $w_{\text{meta},1}$（初值 `+0.3`）加权并入双球面投影和得 $z_{\text{raw}}^{(r)}$。随后使用与首圈完全隔离的 $r \ge 1$ 专属持久化因果 EMA $(\mu_{z_r}^{\text{ema}}, v_{z_r}^{\text{ema}})$（全 7 个持久化因果 EMA 缓冲仅在名义微批步末按固定速率 `0.05` 更新）标准化为严格零均值、单位标准差的 $z_{\text{std}}^{(r)}$，使模型在任意宽度 $d \in [256, 4096]$ 与任意训练阶段均保持内容信号居中。线性深度项 $w_{\text{depth}}(r - 1)$（$r = 1$ 处归零以与 $b_{r0}$ 无缝衔接）、$b_{\text{ctrl,loop}}$ 与 $\Delta_{\beta,\text{loop}}$ 全部置于 $4\tanh(s_{t,r}^{\text{raw}}/4)$ 之外，彻底杜绝深度漂移挤占 `tanh` 线性动态范围或倒逼 $b_{\text{ctrl,loop}}$ 飙升绑死首圈，并令控制阈值灵敏度严格满足 $\partial u_{t,r}/\partial b_{\text{ctrl,loop}} \equiv 1$。

#### 4.5.2 对称梯形探针 STE（$\varepsilon = 0.05$）、Horvitz-Thompson 生存权与纯二元残差步进

记单步残差对交叉熵的标量函数为 $f(m) = \mathcal{L}_{\text{CE}}(\mathbf{h} + m\Delta\mathbf{h})$。若采用单侧朴素 STE（仅在 $m = 1$ 处采导数 $f'(1)$），一旦 Core 学会接近最优步长 $m^* \approx 1$ 则 $f'(1) \approx 0$（当 $m^* < 1$ 时甚至反号 $f'(1) > 0$），门控完全看不见省去该步造成的真实损失增量 $f(0) - f(1)$，任意正影子价都会单向打死循环深度；同时旧版探索位恒取 $m_{\text{fwd}} = 0$ 使 Core 权重在 `want = 0` 下永无梯度翻盘。[`_symmetric_trapezoidal_ste`](../src/loop_omni/nn/loop_gate.py) 对二值意愿 $\text{want} = (p_{t,r} \ge 0.5) \land \text{alive\_valid}_{t,r}$ 的双侧分支施加严格对称的两端探针（训练期 $\varepsilon = 0.05$，推理期退化为纯二元 $m_{t,r} = \mathbb{I}[\text{want}]$）：

$$
(m_{t,r}^{\text{fwd}},\; \text{next\_keep}_{t,r},\; s_{\text{STE}}) = \begin{cases}
\bigl(1,\; 1,\; \frac{0.5}{1-\varepsilon}\bigr), & \text{want}=1,\; \text{概率 } 1-\varepsilon \text{（keep\_normal）} \\
\bigl(0,\; 0,\; \frac{0.5}{\varepsilon}\bigr), & \text{want}=1,\; \text{概率 } \varepsilon \text{（probe\_skip，仍进核）} \\
\bigl(0,\; 0,\; 0\bigr), & \text{want}=0,\; \text{概率 } 1-2\varepsilon \text{（彻底跳过）} \\
\bigl(0,\; 0,\; \frac{0.5}{\varepsilon}\bigr), & \text{want}=0,\; \text{概率 } \varepsilon \text{（explore\_0，单步试跑）} \\
\bigl(1,\; 0,\; \frac{0.5}{\varepsilon}\bigr), & \text{want}=0,\; \text{概率 } \varepsilon \text{（explore\_1，单步真给 Core 梯度）}
\end{cases}
$$

$$
m_{t,r} = \Bigl(\operatorname{sg}(m_{t,r}^{\text{fwd}}) + s_{\text{STE}}\bigl(p_{t,r} - \operatorname{sg}(p_{t,r})\bigr)\Bigr)\cdot \mathbb{I}[\text{alive\_valid}_{t,r}], \qquad \mathbb{E}\!\left[\frac{\partial \mathcal{L}_{\text{CE}}}{\partial p_{t,r}}\right] = \frac{1}{2}\bigl(f'(0) + f'(1)\bigr) = f(1) - f(0) + O\!\left(\|\Delta\mathbf{h}\|^3\right)
$$

$$
w_{\text{HT}}(r) = (1 - \varepsilon)^{-r}, \qquad \Delta\mathbf{h}_t^{\text{step},r} = m_{t,r}\,\bigl(\mathbf{z}_t^{(r)} - \mathbf{h}_t^{(r)}\bigr), \qquad \mathbf{h}_t^{(r+1)} = \mathbf{h}_t^{(r)} + \Delta\mathbf{h}_t^{\text{step},r}
$$

逐项说明上述三式中的每一个变量与运算：第一式对 `want = 1` 与 `want = 0` 两类分支精确配置采样概率与 STE 逆概率缩放因子 $s_{\text{STE}}$——在 `want = 1` 分支中，$1 - \varepsilon = 95\%$ 正常激活并在 $m = 1$ 处以权重 $\frac{0.5}{1-\varepsilon}$ 采得 $f'(1)$，$\varepsilon = 5\%$ 走 `probe_skip`（仍送入 Core 算残差但前向置 $m^{\text{fwd}} = 0$ 且停传至下圈），以权重 $\frac{0.5}{\varepsilon}$ 采得 $f'(0)$；在 `want = 0` 分支中，$1 - 2\varepsilon = 90\%$ 完全跳过 Core 省算力，$\varepsilon = 5\%$ 走 `explore_0` 采 $f'(0)$，另 $\varepsilon = 5\%$ 走 `explore_1`（前向置 $m^{\text{fwd}} = 1$ 令 Core 获得真实反传梯度以永久保持苏醒，但 `next_keep = 0` 不向深圈泄漏）采 $f'(1)$。第二式验证无论 `want = 1` 还是 `want = 0`，期望梯度 $\mathbb{E}[\partial\mathcal{L}_{\text{CE}}/\partial p_{t,r}]$ 均严格等于梯形求积 $\frac{1}{2}(f'(0) + f'(1))$，对任意二次曲率（无论 $m^* = 1.0, 0.85$ 或 $0.30$）解析精确等于真实离散边际收益 $f(1) - f(0)$，截断误差低至三阶 $O(\|\Delta\mathbf{h}\|^3)$。第三式解决 `probe_skip` 带来的副效应：因为每圈有概率 $\varepsilon$ 提前中止存活，原本应活到第 $r$ 圈的词元在训练期仅以 $(1 - \varepsilon)^r$ 概率到达，故预算损失与灵敏度统计统一乘以 **Horvitz-Thompson 逆概率权重** $w_{\text{HT}}(r) = (1 - \varepsilon)^{-r}$（推理期 $\varepsilon = 0 \implies w_{\text{HT}} \equiv 1$），保证全深度策略期望与误差无偏；而残差更新步中 $\mathbf{z}_t^{(r)} = \operatorname{Core}_4(\mathbf{h}_t^{(r)})$ 按 **`L3 (SlotMHA + MoE) → DynPKM #2 → L4–L6 (3L KDA+ + Core MoE)`** 执行，前向 $m^{\text{fwd}} \in \{0, 1\}$ 严格二元，确保自适应循环与固定深度共享完全一致的隐态流形。

#### 4.5.3 原对偶彻底解耦的四维硬件预算控制器（零 PI · 零极限环 · 解耦 `lr_mult`）

四条物理硬件约束（算力深度、冷存容量、热存容量、冷→热带宽）彻底废除 4 套双积分 PI 与跨轴耦合 `loop_bw_coupling`，统一收敛为“1 条原对偶解耦 `LoopGate` + 3 条一阶几何/VOI 阈值”（源码 [`update_split_loop_gate_controller`](../src/loop_omni/nn/loop_gate.py) 与 [`update_geo_memory_controllers`](../src/loop_omni/nn/loop_gate.py)，**全部控制器步长完全不乘 WSD `lr_mult`**）：

$$
g_C = \frac{1}{BT \cdot T_{\text{comp}}}\sum_{b,t,r} p_{b,t,r}(1 - p_{b,t,r})\,\mathbb{I}[\text{alive\_valid}_{b,t,r}]\,w_{\text{HT}}(r), \qquad b_{\text{ctrl,loop}} \leftarrow \operatorname{clip}\!\left(b_{\text{ctrl,loop}} - \operatorname{clip}\!\left(\frac{0.06\,e_{\text{comp}}}{\max(g_C,\, 0.15)},\; -0.15,\; 0.15\right),\; -6.0,\; 6.0\right)
$$

$$
\bar{g}_{\text{CE}} \leftarrow 0.85\,\bar{g}_{\text{CE}} + 0.15\,g_{\text{CE}}, \qquad \bar{g}_C \leftarrow 0.85\,\bar{g}_C + 0.15\,g_{C,w}, \qquad \lambda_{\text{loop}} = \operatorname{clip}\!\left(\frac{\bar{g}_{\text{CE}}}{\bar{g}_C + 10^{-4}},\; 0.0,\; 2.0\right), \qquad \mathcal{L}_{\text{budget}} = \beta_{\text{compute}}\,\lambda_{\text{loop}}\,\frac{C_{\text{comp}}}{T_{\text{comp}}}
$$

$$
\tau_{\text{cold}} \leftarrow \operatorname{clip}\!\bigl(\tau_{\text{cold}}\,\exp(0.05\,e_{\text{cold}}),\; 0.05,\; 4.0\bigr), \qquad \tau_{\text{hot}} \leftarrow \operatorname{clip}\!\bigl(\tau_{\text{hot}}\,\exp(0.05\,e_{\text{hot}}),\; 0.05,\; 4.0\bigr), \qquad \tau_{\text{bw}} \leftarrow \operatorname{clip}\!\bigl(\tau_{\text{bw}} + 0.15\,e_{\text{bw}},\; -10.0,\; 10.0\bigr)
$$

逐项说明上述三式中的每一个变量与运算：第一式履行原问题可行性职责（严锁工作点 $C_{\text{comp}} = T_{\text{comp}}$，目标深度由 `4.0` 经 1,000 步线性降至 `2.5`）：利用前向解析逻辑斯蒂灵敏度 $g_C = \partial (C_{\text{comp}}/T_{\text{comp}})/\partial b_{\text{ctrl,loop}}$（下界护栏 `0.15` 防极端饱和除零）对相对误差 $e_{\text{comp}} = (\bar{C}_{\text{comp}} - T_{\text{comp}})/\max(T_{\text{comp}}, 10^{-4})$ 执行阻尼牛顿步（单步限幅 `±0.15`，总限幅 `±6.0`），将闭环离散特征根严格锁定在 $1 - 0.06 = 0.94$（一阶纯指数无超调收敛，时间常数约 `16` 步）；因 $b_{\text{ctrl,loop}}$ 已移出 AdamW 并置于 `tanh` 之外，彻底终结了 AdamW 符号积分与 PI 级联产生的 180° 相位滞后极限环。第二式履行对偶平稳性职责（教 `w_loop / w_loop_meta` 区分难易词并校准 `w_beta_loop`）：在名义微批上分出纯 CE 支路 $u_{r,\text{ce}} = u_r + 0.0$ 挂载轻量 backward hook 累加纯交叉熵标量导数 $g_{\text{CE}} = -\sum \partial\mathcal{L}_{\text{CE}}/\partial u_{r,\text{ce}}$（预算损失仅走独立的 $p_{r,\text{bud}} = \sigma(u_r)$，故读数 100% 零污染且不进入 `grad_norm/grad_clip`），同步累加带微批权重 $b_{\text{scale}}$ 的灵敏度 $g_{C,w} = b_{\text{scale}}\,g_C$；步末按 **包络定理 Ratio-of-EMAs**（平滑率 `0.15`，初值 $\bar{g}_{\text{CE}} = 0, \bar{g}_C = 0.5, \lambda_{\text{loop}} = 0.002$）直接闭式求得 KKT 影子价 $\lambda_{\text{loop}} \in [0, 2]$，天然与 CE 量纲 1:1 匹配、免去一切 `dual_lr / kp` 调参，使整网训练预算损失极简收敛为唯一单一项 $\mathcal{L}_{\text{budget}}$（其中 $C_{\text{comp}} = \frac{1}{BT}\sum p_{r,\text{bud}}\,\mathbb{I}[\text{alive\_valid}]\,w_{\text{HT}}(r)$）。第三式给出三记忆轴的一阶无振荡几何稳控（相对误差 $e_k = \operatorname{clip}((\bar{C}_k - T_k)/\max(T_k, 10^{-4}), -1, 2)$）：L1 冷存半径 $\tau_{\text{cold}}$（初值 `1.0`，目标 $T_{\text{cold}}: 0.35 \to 0.125$）与 L2 热存半径 $\tau_{\text{hot}}$（初值 `1.0`，目标 $T_{\text{hot}} = T_{\text{cold}}\cdot T_{\text{page\_rate}} \to 1/128$）为正实尺度量，故在对数空间做乘法更新 $\exp(0.05\,e_k)$；冷→热信息增量门槛 $\tau_{\text{bw}}$（初值 `-1.5`，单金字塔目标 $T_{\text{bw}} = \frac{T_{\text{comp}} + n_{\text{coda\_slot}}}{\max(1, n_{\text{slot}})}\,T_{\text{fetch}}\,(K_2 G_2 + w_{L0}\cdot \text{raw\_hist\_cap}) = 25.5$ 槽当量/词/头）本身位于对数 logit 空间，故直接做加法更新 $+0.15\,e_{\text{bw}}$。训练期 20% 帕累托采样因此仅随机扰动 $\beta_{\text{compute}} \in [0.2, 2.0]$ 以训练 `w_beta_loop`，三条零训练几何轴全程保持 $\beta_{\text{cold}} = \beta_{\text{hot}} = \beta_{\text{bw}} = 1.0$ 零扰动。

---

### 4.6 Phase 3A：蝶形双翼 6 功能组全网睡眠教师与零 OOM 隐态 Clairaut-JVP

为打破“冻结主干仅改单层专家自由度不足”与“全网统一 NTP 破坏 1D 标量/严重遗忘”的两难，Phase 3A（源码 [`nn/sleep.py`](../src/loop_omni/nn/sleep.py)）建立对称蝶形双翼睡眠教师与零 OOM 隐态元学习引擎，清醒期严格零 FLOPs 开销。

#### 4.6.1 6 功能组矩阵分区禁区、蝶形双翼与 5 睡眠教师控制头

清醒主干的全部可塑参数经 [`classify_sleep_param_6grp`](../src/loop_omni/nn/sleep.py) 划入 6 个拓扑无关功能组（`routed_moe`, `dyn_pkm`, `mixers`, `shared_ffn`, `routers`, `embed`；在 200M `3+4+1` 口径下精确覆盖 **`196,543,488`** 参 / `136` 张 `>=2D` 矩阵），每张矩阵增量统一表为 $W = \phi_0 + \delta_W$（启动 $\delta_W \equiv 0$，预训基座 $\phi_0$ 永不衰减）。**三类参数被硬规则永久隔离于 $\delta$ 之外**：① 全部 1D 标量、温度、Norm 与偏置（`p.ndim < 2`，根除 `ssmax_gamma` 等高敏感标量引爆注意力）；② 全部 1D 深度卷积核（`p.ndim == 3 and p.shape[1] == 1`，即 `q_conv/k_conv/v_conv`）；③ 唯一学习型预算门控 `LoopGate`、多模态前端与睡眠双翼自身。

睡眠前向流将白天锚点序列 `e_t` 依次送入 `Sleep Prelude`（2 层双向 1D-RoPE `SleepTransformerBlock`，残差出口 `init_scale = 0.0` 确保第 0 步恒等映射）→ 共享 `Core`（`doc_id = 0`, `record_stats = False`, 统一折价 $\beta_{\text{sleep}} = 0.2$ 依托 `LoopGate` 自然停机至多 $R_{\text{sleep}} = 16$ 圈）→ `Sleep Coda`（2 层双向 1D-RoPE 块）→ `norm_sleep`，得双向全局消歧终态 $\mathbf{h}_t^{\text{sleep}} \in \mathbb{R}^d$，并由 5 个 FP32 轻量控制头产出逐词写作门控、组级塑性/衰减率与隐态残差教师（[`evaluate_sleep_head`](../src/loop_omni/nn/sleep.py)）：

$$
\eta_t^{\text{obs}} = \operatorname{ReLU}\!\bigl(\mathbf{w}_{\text{obs}}^\top \mathbf{h}_t^{\text{sleep}} + b_{\text{obs}}\bigr) \ge 0, \qquad \eta_t^{\text{dis}} = \operatorname{softplus}_{\beta=2}\!\bigl(\mathbf{w}_{\text{dis}}^\top \mathbf{h}_t^{\text{sleep}} + b_{\text{dis}}\bigr) > 0
$$

$$
\alpha_m = \alpha_{\max}\,\sigma\!\Bigl(\bigl(W_{\text{plast}}\,\bar{\mathbf{h}}^{\text{sleep}} + \mathbf{b}_{\text{plast}}\bigr)_m\Bigr), \qquad \gamma_m = \sigma\!\Bigl(\bigl(W_{\text{decay}}\,\bar{\mathbf{h}}^{\text{sleep}} + \mathbf{b}_{\text{decay}}\bigr)_m\Bigr), \qquad \mathbf{h}_t^{\text{teach}} = \operatorname{sg}(\mathbf{h}_t^{\text{wake}}) + W_{\text{teach}}\,\mathbf{h}_t^{\text{sleep}}
$$

逐项说明上述两式中的每一个变量与运算：第一式中，$\eta_t^{\text{obs}}$ 经硬 `ReLU`（偏置初值 `+0.5`）输出逐词观测记忆权重，允许对长流中的废话或已熟知词元**精确归零**从而杜绝稀释；$\eta_t^{\text{dis}}$ 经陡峭平滑正函数 $\operatorname{softplus}_{\beta=2}(z) = \frac{1}{2}\ln(1 + e^{2z})$（偏置初值 `-0.3`）输出逐词蒸馏权重，严格为正以彻底根治冷启第 0 步的 dead-ReLU 假死。第二式中，$\bar{\mathbf{h}}^{\text{sleep}} = \frac{1}{BT}\sum_{b,t} \mathbf{h}_{b,t}^{\text{sleep}}$ 为整段双向池化摘要，映射出 6 个功能组各自的塑性学习率 $\alpha_m \in (0, \alpha_{\max})$（默认上限 $\alpha_{\max} = 20.0$，偏置初值 `-0.8`）与遗忘衰减率 $\gamma_m \in (0, 1)$（偏置初值 `-2.5`，低衰减起步）；残差教师隐态 $\mathbf{h}_t^{\text{teach}}$ 以停梯度清醒隐态 $\operatorname{sg}(\mathbf{h}_t^{\text{wake}})$ 为基准叠加严格零初始化投影 $W_{\text{teach}} \in \mathbb{R}^{d \times d}$（优化器隔离至 `adamw_ctrl`，严禁进 NorMuon 防首步正交跳变），与清醒学生共用完全一致的温度 $T = 1.0$，从数学上保证第 0 步 $W_{\text{teach}} = \mathbf{0} \implies q_t \equiv p_t$ 且 $\mathrm{KL}(q_t \| p_t) \equiv 0.0$，零冷启模糊损伤。

#### 4.6.2 `C = 512` 分块解析巩固损失、路由加权稀疏命中质量与 `1/d_in` μP 增量更新

$$
w_t^{\text{obs}} = \frac{\eta_t^{\text{obs}}}{1 + \sum_{j=1}^{T}\eta_j^{\text{obs}}}, \qquad w_t^{\text{dis}} = \frac{\eta_t^{\text{dis}}}{1 + \sum_{j=1}^{T}\eta_j^{\text{dis}}}, \qquad \eta_t^{\text{tot}} = \eta_t^{\text{obs}} + \eta_t^{\text{dis}}, \qquad s_{\text{chunk}} = \frac{\sum_{j=1}^{T}\eta_j^{\text{tot}}}{1 + \sum_{j=1}^{T}\eta_j^{\text{tot}}}
$$

$$
\mathcal{L}_{\text{con}}(\theta) = \sum_{t=1}^{T} w_t^{\text{obs}}\,\mathrm{CE}\bigl(\mathbf{z}_t(\theta),\, y_t\bigr) + \sum_{t=1}^{T} w_t^{\text{dis}}\,H\bigl(\mathbf{q}_t,\, \mathbf{p}_t(\theta)\bigr) + \lambda_{\text{anc}}\,s_{\text{chunk}}\,\mathrm{KL}_{\text{anc}}(\theta)
$$

$$
\frac{\partial \mathcal{L}_{\text{con}}}{\partial \mathbf{z}_c} = \bigl(w_c^{\text{obs}} + w_c^{\text{dis}}\bigr)\,\mathbf{p}_c - w_c^{\text{dis}}\,\mathbf{q}_c - w_c^{\text{obs}}\,\mathbf{e}_{y_c}, \qquad s_u = \frac{M_u}{1 + M_u}, \qquad \delta_W \leftarrow \bigl(1 - \gamma_{m(W)}\,s_u\bigr)\,\delta_W - \alpha_{m(W)}\,\frac{1}{d_{\text{in}}(W)}\,\nabla_W \mathcal{L}_{\text{con}}(\phi_0 + \delta)
$$

逐项说明上述三式中的每一个变量与运算：第一式用分母 $1 + \sum_j \eta_j$ 构造有界软归一权重 $w_t^{\text{obs}}, w_t^{\text{dis}}$ 与整块写入强度 $s_{\text{chunk}} \in [0, 1)$——当整段内容无信息价值（$\sum \eta \to 0$）时，全部权重与锚定缩放 $s_{\text{chunk}}$ 平滑趋零而不发生除零爆炸，实现“无新知则零改权”。第二式将内层巩固目标组合为三项：真实标签加权观测交叉熵、双向教师概率分布 $\mathbf{q}_t = \operatorname{softmax}(\mathbf{h}_t^{\text{teach}} W_{\text{lm}}^\top)$ 引导的交叉熵蒸馏 $H(\mathbf{q}_t, \mathbf{p}_t)$，以及锚定旧知识池的防遗忘 KL 散度（权重 $\lambda_{\text{anc}} = 0.7$，锚定池仅存 `uint16` 词 ID 按需重算基座隐态）。第三式展示零 `[B, T, V]` 爆显存的核心机制与稀疏更新律：全程经 [`forward_waking_hidden_v4`](../src/loop_omni/nn/sleep.py) 在 `norm_f` 处截获隐态 $\mathbf{h} \in \mathbb{R}^{B \times T \times d}$，以块宽 $C = 512$ 逐块解析求得 logit 梯度 $\partial\mathcal{L}_{\text{con}}/\partial \mathbf{z}_c$（$\mathbf{e}_{y_c}$ 为有效标签独热向量）、$\nabla_{\mathbf{h}_c} = (\partial\mathcal{L}_{\text{con}}/\partial\mathbf{z}_c) W_{\text{lm}}$ 与 $\nabla_{W_{\text{lm}}}$，显存关于序列长度 $T$ 严格 $O(1)$；梯度全程通过 `torch.autograd.grad` 求取，绝不污染清醒主干 `.grad`。更新增量 $\delta_W$ 时，对稀疏单元按路由加权命中质量 $M_u$ 计算专属有效写入比例 $s_u = M_u / (1 + M_u)$（MoE 专家取 $M_e = \sum_{t \in \mathcal{I}_e} g_{t,e}\,\eta_t^{\text{tot}}$、`DynPKM` 槽取 $M_s = \sum_t \tilde{a}_{t,s}\,\eta_t^{\text{tot}}$、词表行取 $M_v = \sum_{x_t = v} \eta_t^{\text{tot}}$，稠密矩阵则取 $s_{\text{chunk}}$），**未命中单元严格 $M_u = 0 \implies s_u = 0$ 零衰减**，保护绝大部分未涉足知识不受冲刷；步长乘以精确 μP 缩放 $1 / d_{\text{in}}(W)$（矩阵末维倒数），使同一睡眠超参自 50M 至 8.3B 尺度不变。

#### 4.6.3 冻结离散掩码隐态 Clairaut-Swap JVP 元反向

设外层检验段 2（叠加可选旧文防遗忘损失）对清醒可塑矩阵产生梯度 $\mathbf{u} = \nabla_\theta \mathcal{L}_2(\phi_0 + \delta_{\text{new}})$。为避开展开完整二阶计算图导致的显存爆炸，[`sleep_meta_backward`](../src/loop_omni/nn/sleep.py) 利用混合偏导可交换性（Clairaut 定理：$\nabla_\psi \langle \mathbf{u}, \nabla_\theta \mathcal{L}_{\text{con}}(\theta; \psi) \rangle = \nabla_\psi D_{\mathbf{v}} \mathcal{L}_{\text{con}}(\theta; \psi)$），仅需 2 遍原位 FP32 `no_grad` 隐态前向即可精确反传二阶元梯度至睡眠双翼与 5 控制头：

$$
\mathbf{v}_W = \alpha_{m(W)}\,\frac{1}{d_{\text{in}}(W)}\,\mathbf{u}_W, \qquad h_{\text{step}} = \frac{\varepsilon_{\text{jvp}}}{\|\mathbf{v}\|_2}, \qquad d\mathbf{h} = \frac{\mathbf{h}(\theta + h_{\text{step}}\mathbf{v}) - \mathbf{h}(\theta - h_{\text{step}}\mathbf{v})}{2 h_{\text{step}}}, \qquad c_{\text{anc}} = \frac{\mathrm{KL}_{\text{anc}}^+ - \mathrm{KL}_{\text{anc}}^-}{2 h_{\text{step}}}
$$

$$
d\mathbf{z}_c = d\mathbf{h}_c\,W_{\text{lm}}^\top + \mathbf{h}_{\text{mid},c}\,V_{\text{lm}}^\top, \qquad c_t^{\text{obs}} = \langle d\mathbf{z}_t,\, \mathbf{p}_t \rangle - (d\mathbf{z}_t)_{y_t}, \qquad c_t^{\text{dis}} = \langle d\mathbf{z}_t,\, \mathbf{p}_t - \mathbf{q}_t \rangle
$$

$$
\mathbf{g}_{\mathbf{h}_t^{\text{teach}}} = \Bigl(w_t^{\text{dis}}\,\mathbf{q}_t \odot \bigl(d\mathbf{z}_t - \langle d\mathbf{z}_t,\, \mathbf{q}_t \rangle\bigr)\Bigr) W_{\text{lm}}, \qquad J_{\text{total}} = J_{\text{direct}} - \lambda_{\text{anc}}\,s_{\text{chunk}}\,c_{\text{anc}} - \sum_{t=1}^{T}\bigl(w_t^{\text{obs}}\,c_t^{\text{obs}} + w_t^{\text{dis}}\,c_t^{\text{dis}}\bigr) + \sum_{t=1}^{T}\bigl\langle \mathbf{h}_t^{\text{teach}},\, \mathbf{g}_{\mathbf{h}_t^{\text{teach}}}\bigr\rangle
$$

逐项说明上述三式中的每一个变量与运算：第一式中，$\mathbf{v}_W$ 是由外层梯度 $\mathbf{u}_W$ 按组塑性与 μP 尺度合成的方向导数矢量，中央差分步长 $h_{\text{step}} = \varepsilon_{\text{jvp}} / \|\mathbf{v}\|_2$（默认 $\varepsilon_{\text{jvp}} = 10^{-3}$）保持全局欧氏扰动模长恒定；原位扰动 $\theta = \phi_0 + \delta_{\text{prev}} \pm h_{\text{step}}\mathbf{v}$ 前向计算时，**强制冻结内层前向录下的全部 6 类离散路由/门控掩码**（MoE `top-k`、`DynPKM top-k`、L1 封槽、L2 封页、L2 `top_pages/VOI` 与 `LoopGate STE`），彻底消除真实 NVRTC 内核上跨越离散边界造成的差分跳变，仅消耗 $O(BTd)$ 隐态内存即得到精确隐态方向导数 $d\mathbf{h}$、中点隐态 $\mathbf{h}_{\text{mid}} = \frac{1}{2}(\mathbf{h}_+ + \mathbf{h}_-)$ 与锚定 KL 标量方向导数 $c_{\text{anc}}$。第二式按 $C = 512$ 分块应用精确乘积法则恢复 logit 方向导数 $d\mathbf{z}_c$（完整计入绑定输出矩阵 $W_{\text{lm}}$ 自身的扰动分量 $V_{\text{lm}} = \mathbf{v}_{W_{\text{lm}}}$），进而给出观测交叉熵与蒸馏交叉熵沿 $\mathbf{v}$ 的逐词方向导数 $c_t^{\text{obs}}, c_t^{\text{dis}}$。第三式汇总构建代理标量目标 $J_{\text{total}}$：一阶直接项 $J_{\text{direct}}$ 精确求导 $\alpha_m, \gamma_m$ 与路由加权稀疏衰减 $s_u(\eta)$，锚定项 $-\lambda_{\text{anc}} s_{\text{chunk}} c_{\text{anc}}$ 与逐词 JVP 项对 $\eta^{\text{obs}}, \eta^{\text{dis}}$ 提供精确二阶元信号，末项 $\langle \mathbf{h}_t^{\text{teach}}, \mathbf{g}_{\mathbf{h}_t^{\text{teach}}} \rangle$（利用 Softmax 雅可比对教师隐态求导）驱动残差教师头 $W_{\text{teach}}$ 学会定向修正错误表征；最终一次 `torch.autograd.grad(J_total, sleep_params)` 把精确元梯度累加进睡眠双翼与 5 个控制头，并可选同步将睡眠期 `Core` 产出的 `sleep_budget_loss` 反传至 `LoopGate`。

---

### 4.7 优化器 `NorMuon`（真 5 步 Polar Express + 行方差归一 + CWD）与冷启动先验（`A0_stat` / `A0_copy`）

#### 4.7.1 真 5 步 Polar Express 正交化、行方差再归一与 Cautious Weight Decay

骨干全部白名单 2D/3D 矩阵权重（`muon_pc` 与 `muon_core`，经 [`OptimPolicy`](../src/loop_omni/optim/param_groups.py) 强制白/黑名单双重隔离，严禁任何控制器、标量、Norm、卷积核或零初始化睡眠教师头混入）由 [`NorMuon`](../src/loop_omni/optim/normuon.py) 优化，其余四组（`adamw_embed`, `adamw_ctrl`, `adamw_nodcy`, `adamw_mem_table`）走融合 `torch._fused_adamw_`：

$$
\mathbf{M}_t = \mu\,\mathbf{M}_{t-1} + (1 - \mu)\,\mathbf{G}_t, \qquad \tilde{\mathbf{M}}_t = (1 - \mu)\,\mathbf{G}_t + \mu\,\mathbf{M}_t, \qquad \mathbf{X}_0 = \frac{\operatorname{orient}(\tilde{\mathbf{M}}_t)}{1.02\,\|\tilde{\mathbf{M}}_t\|_F + 10^{-7}}
$$

$$
\mathbf{A}_k = \mathbf{X}_k \mathbf{X}_k^\top, \qquad \mathbf{X}_{k+1} = a_k\,\mathbf{X}_k + \bigl(b_k\,\mathbf{A}_k + c_k\,\mathbf{A}_k^2\bigr)\,\mathbf{X}_k \qquad (k = 0, 1, 2, 3, 4)
$$

$$
v_{t,i} = \beta_2\,v_{t-1,i} + (1 - \beta_2)\,\frac{1}{n}\sum_{j=1}^{n} O_{ij}^2, \qquad \tilde{O}_{ij} = \frac{O_{ij}}{\sqrt{v_{t,i} + 10^{-10}}}, \qquad \mathbf{U}_t = \sqrt{\max\!\left(1,\, \frac{m}{n}\right)}\,\frac{\|\mathbf{O}\|_F}{\max(\|\tilde{\mathbf{O}}\|_F,\, 10^{-8})}\,\tilde{\mathbf{O}}
$$

$$
\mathbf{W}_{t+1} = \mathbf{W}_t - \eta\,\lambda_{\text{wd}}\,\mathbb{I}[\mathbf{U}_t \odot \mathbf{W}_t > 0] \odot \mathbf{W}_t - \eta\,\mathbf{U}_t
$$

逐项说明上述四式中的每一个变量与运算：第一式对 FP32 梯度 $\mathbf{G}_t \in \mathbb{R}^{m \times n}$（支持合并梯度裁剪系数 `grad_scale` 原地折入）执行 Nesterov 风格两步插值动量（默认 $\mu = 0.95$），$\operatorname{orient}(\cdot)$ 在 $m > n$ 时自动转置使小边在行维以便把转置等价形状（如 `256×384` 与 `384×256`）合并至同一批量桶；初值除以 $1.02\,\|\tilde{\mathbf{M}}_t\|_F + 10^{-7}$ 将全部奇异值稳稳压入单位圆内，避免 BF16 舍入触发多项式发散。第二式执行 Amsel et al. 真 5 步 minimax 五阶 Polar Express 迭代（使用 `baddbmm` 合并乘加，前 4 步系数按 $1.01, 1.01^3, 1.01^5$ 施加 BF16 谱安全余量，第 5 步无余量精确收口），逆转置还原后得近似极因子正交矩阵 $\mathbf{O} \in \mathbb{R}^{m \times n}$。第三式引入 NorMuon 行方差自适应再归一：用 $\beta_2 = 0.95$ 追踪正交化更新矩阵每行的均方能量 $v_{t,i}$，以 $1/\sqrt{v_{t,i} + 10^{-10}}$ 均衡各神经元输出行步长，同时通过比率 $\|\mathbf{O}\|_F / \max(\|\tilde{\mathbf{O}}\|_F, 10^{-8})$ 精确保持更新矩阵总 Frobenius 范数不变，并乘以长宽比补偿因子 $\sqrt{\max(1, m/n)}$ 对齐非方阵谱步长。第四式执行 Cautious Weight Decay（CWD）：指示掩码 $\mathbb{I}[\mathbf{U}_t \odot \mathbf{W}_t > 0]$ 仅在更新方向 $\mathbf{U}_t$ 与当前权重 $\mathbf{W}_t$ 同号时才施加衰减 $\eta\lambda_{\text{wd}} W_{ij}$，防止衰减与有效下降梯度迎头对撞；CUDA 上第一式与第三/四式分别融合成无落盘 NVRTC 单核 `normuon_mom_pack_nvrtc` 与 `normuon_rowvar_renorm_cwd_nvrtc`。

#### 4.7.2 零泄漏冷启动结构先验：`A0_stat`（词频 + Shifted-PPMI SVD）与 `A0_copy`（安全 lag-1 归纳头）

为在不引入任何外部 LLM、零验证泄漏、零额外参数/FLOPs 的前提下缩短冷启动探索期，[`nn/init_priors.py`](../src/loop_omni/nn/init_priors.py) 提供两项严格受控的冷启动初始化先验：

$$
\operatorname{PPMI}(w, c) = \max\!\left(0,\; \ln\!\frac{\hat{p}(w, c) + 10^{-12}}{\hat{p}(w)\,\hat{p}(c) + 10^{-12}} - \ln 2\right), \qquad \mathbf{S}_{\text{stat}} = \Bigl[\operatorname{zscore}(\ln \hat{p}),\; \operatorname{zscore}\!\bigl(\mathbf{U}_r \mathbf{\Sigma}_r^{1/2}\bigr)\Bigr] \in \mathbb{R}^{V_{\text{act}} \times (1 + r)}
$$

$$
\tilde{\mathbf{W}}_{\text{u}, :1+r} = \sqrt{\rho_{\text{stat}}}\,\mathbf{S}_{\text{stat}} + \sqrt{1 - \rho_{\text{stat}}}\,\mathbf{W}_{0,\text{u}, :1+r}, \qquad \mathbf{W}_{\text{new}} = 0.02\,\frac{\tilde{\mathbf{W}}_{\text{u}}\,\mathbf{Q}^\top}{\operatorname{std}\!\bigl(\tilde{\mathbf{W}}_{\text{u}}\,\mathbf{Q}^\top\bigr)}
$$

$$
\mathbf{k}_{\text{lag1}} = \begin{bmatrix} 0 & 0 & 0.99 & 0.05 \end{bmatrix}^\top, \qquad W_{q/k/v}[s_0, :] = c_q\,P_0, \qquad W_o[:, s_0] = c_o\,P_0^\top, \qquad c_q = 0.02\sqrt{d}, \quad c_o = \frac{0.02\sqrt{d}}{\sqrt{2 N_{\text{eff}}}}
$$

逐项说明上述三式中的每一个变量与运算：前两式为 `A0_stat` 词表几何初始化：严格仅从训练分区（`.npy` 严止于 `val_start`、`mm_v3` 严守 `split="train"`）采样至多 `16M` 词元，并在窗口偏移 $\{-2, -1, +1, +2\}$ 内对前 `k_ctx = 1024` 高频上下文统计共现矩阵，经 $-\ln 2$ 移位截断得 Shifted-PPMI 矩阵并做低秩 SVD（$\mathbf{U}_r \mathbf{\Sigma}_r^{1/2}$，$r \le \min(127, d/2 - 1)$），与标准化对数词频拼接为统计特征 $\mathbf{S}_{\text{stat}}$；随后经随机 QR 正交基 $\mathbf{Q} \in O(d)$（DDP 下仅 `rank 0` 生成并 `broadcast` 消除 SVD 翻号分歧）把原始标准高斯词表旋转至正交坐标 $\mathbf{W}_{0,\text{u}}$，仅在前 $1 + r \le d/2$ 维按能量比 $\rho_{\text{stat}} = 0.5$ 混合统计几何与随机噪声、后半维度完整保留满秩噪声，转回原空间并精确重标至 `std = 0.02`；全过程严格跳过并原样保护 `SuperBPE-64k` 尾部 `256` 个控制/多模态槽（`>= 65280`）。第三式为 `A0_copy` 旋转不变双通道归纳/复制头先验：取正交基 $\mathbf{Q}$ 中互不干扰的三个 $d_h$ 维子空间 $(P_0, P_1, Q_1)$——通道 1 在 `L2:h0` 与 `L7:h0`（`KDA+`）写入 $W_{q/k/v}[s_0] = c_q P_0, W_o[:, s_0] = c_o P_0^\top$、设定 $a_{\log,0} = 0, a_{\text{bias}}[s_0] = -6.9$（半衰期 $\approx 693$ 词）、$w_{n,0} = -6.0$ 与 $b_{\beta,0} = +2.0$（$\beta \approx 0.88$），令 `k_conv` 执行一步延迟；通道 2（当 $H \ge 3$）在 `L0:h1`（快遗忘 $a_{\log,1} = \ln 16, a_{\text{bias}}[s_1] = 0$，将前词特征通过 `v_conv` 一步延迟写入正交子空间 $Q_1$）与 `L3:h1`（`SlotMHA`，以 $P_1$ 匹配 $Q_1$ 读回 $P_1$）之间构成任意距离跨层归纳链。最为关键的数值修复在于延迟卷积核 $\mathbf{k}_{\text{lag1}} = [0, 0, 0.99, 0.05]^\top$：保留 `0.05` 当前词地板取代纯 `[0, 0, 1, 0]`，彻底杜绝文档首词 $t = 0$ 时卷积输出零范数触发 post-conv L2-norm `1/ε` 梯度尖峰。

---

### 4.8 流式状态 `LoopOmniV4State`、Tier-1 不断梯长上下文与 NVRTC 零溢出内核契约

1. **完备流式状态包 [`LoopOmniV4State`](../src/loop_omni/models/loop_omni_v4.py)**：泛化维护 $n_{\text{kda}} = L_{\text{pre}} + L_{\text{coda}} + (L_{\text{core}} - 1)\,R_{\max}$ 份 `KDA+` 矩阵态与 3-tap `DWConv` 尾缓冲（`3+4+1, R_max = 8` 共 `28` 份，200M 计 `3.75 MiB`）、每圈 `last_active_{pos, t_phys, doc_id}[R_max]` 指针（防止文档边界在浅圈停机导致深圈混入旧文档脏态），以及 **`1` 套唯一单金字塔 [`SlotPyramidState`](../src/loop_omni/nn/slot_pyramid.py)**（严格复用相同步进方差 $\sigma_{k,h} / \sigma_{\text{slot},h}$、`GaussMax` 与精确 `VOI` 规则，保证 `prefill + T = 1 step_decode` 与整段批前向含 `R = 0 / skip_mm` 100% 数值等价）。
2. **Tier-1 超长上下文不断梯混训**：主模型前向已彻底拆除 `T > sequence_len` 硬长度锁，全骨干纯 NoPE 天然外推至任意长度；数据侧通过多路去相关流 `TokenStream(multi_lane=True)` / `MMShardedDataset(multi_lane_text=True)`（[`data/text_stream.py`](../src/loop_omni/data/text_stream.py), [`data/mm_stream.py`](../src/loop_omni/data/mm_stream.py)）同步返回 `lane_continued [B]`，经零 `.item()` 同步掩码 [`_mask_kda_carry_pair`](../src/loop_omni/nn/kda.py) 在全部 7 层 `KDA+` 跨微批无损续传 `(S, dwconv_state)`（作为显式张量入参透传进重算闭包，严格兼容全部 5 档 `ckpt_mode`）；训练调度器 [`LongShortTokenScheduler`](../src/loop_omni/data/long_books.py) 在常规 `4k` 微批（`ckpt_mode = "deep3"`）中按 `long_book_ratio` 混插整本 `32k/64k` 长书精确 BPTT 微批（临时切 `long_ckpt_mode = "all"` 并于 `finally` 还原），严格守恒每步总词数。
3. **零外依 NVRTC 内核流水线红线**：5 个现役核模块（[`src/loop_omni/kernels/`](../src/loop_omni/kernels/__init__.py)）统一通过 `grid.x / grid.y` 互换解除 CUDA `gridDim.y <= 65,535` 造成的 `256k` 序列长度核上限（实测跑通 `T = 300,000`）；Core 圈内按 `256` 对齐压实 `T_run` 并配合 `VOI` 按头 `active_mask` 在训练与推理统一跳过冷核；对 `kda_v4_qkv_dwconv_l2norm_bwd_kernel` 与 `l2_hot_bwd_q_kernel` 施加精确 `__launch_bounds__` 后实现 `sm_89`（RTX 4060 Ti）与 `sm_120`（RTX 5090）双代全核 **`0 B` local spill**。

---

<a id="永久否决架构防火墙"></a>

## 五、20 条永久否决架构防火墙

以下 20 条禁令中，第 1–11 条承袭自 `v0.3.0` 数学证伪与两轮盲审（详见 [../archived/docs/loop_omni_v0.3.0_spec.md](../archived/docs/loop_omni_v0.3.0_spec.md)），第 12–20 条淬炼自 `v0.4.0` 20B 诊断、Phase 0、Wave 1/2、Phase 3A 与 500M 九臂四路深度审计。**后续任何改版严禁复活以下任一反模式**：

1. **禁连续软开槽 + `L_rate` 平方辅损**：存在精确“全员 $b_t \equiv \rho$ 零压缩作弊不动点”，推理期硬阈值一刀切直接塌成 `1` 个槽。
2. **禁错推 `z_t = (1 - b_t) z_{t-1} + b_t c_t` 或将开放尾槽权重写 `0`**：前者抛弃后续新词，后者破坏质量守恒律 $\sum g = \sum w$ 制造超级 Sink。
3. **禁在 `b = 0` 处加绝对值伪梯度 $|\langle \nabla z,\, z_{\text{suf}} - z_{\text{pre}} \rangle|$**：一阶分裂增益恒为零，套绝对值使绝大多数位置单向推高门控 logit 导致饱和死锁。
4. **禁探索词使用负系数 `2p - 1`（$p < 0.5$）或仅在 Core 出口乘门控**：前者前向翻转残差、反向将 Core 往错误方向训练；后者令无 NTP 损失的多模态块失去上下文梯度而被集体饿死。
5. **禁 `a = 0` 跳过全网所有 KV/状态写入或在浅层滑窗强开压槽**：前者让被跳过多模态块在下游数学上不可达并致指针越界；后者破坏层内依赖与帧内双向语义。
6. **禁 `G = 16` 组内并集选词共享 Softmax 掩码或逐层重算 512 维 `W_raw`**：前者导致位置 $q$ 偷看 $q+1\dots q+15$ 未来信息、流式解码必塌；后者引入 $8\times$ QKVO 冗余重投影。
7. **禁在 $d_h = 64$ 上硬拆 4 轴做 `Welford-4D` 阻尼 RoPE、单层 `16×16` 线性视觉投影或无双路无 EMA 的 `Latent JEPA`**：分别导致纯文本丢失 62.5% 频段与尺度失效、小模型 OCR 欠拟合、以及必然的方向塌缩与断路。
8. **禁未 `.detach()` / 无上界 $\tilde{\eta}_t$、手工剪枝四件套、$\tau / \varphi(r)$ 惩罚、同 Softmax 内挖洞替换粗槽或 UVA Zero-Copy 读 CPU**：全数永久移出基座。
9. **禁按头统计分子却在头循环内对单标量分母累加 $H$ 次（`8×` 分母 Bug）或使用无缩放纯加性阈值偏置**：导致全开槽锁死或偏置触底失控。
10. **禁在 `with torch.no_grad():` 块内判定 `if torch.is_grad_enabled():`**：恒为 `False`，曾导致控制器在整轮训练中 0 次更新彻底失效（必须进入 `no_grad` 前预先捕获 `in_train_grad`）。
11. **禁跨循环圈重复建槽或漏包整轮重算导致激活泄漏**：`L3` 必须在 Core 循环前单次预压缩 `e_anchor` 并跨圈复用，深圈按 `ckpt_mode` 整轮重算。
12. **禁复活 `c_r = 2p - 1` 步长耦合、`InfiLoop` 冗余缩放或锚点拉回（`anchor_orth_decay > 0`）**：停机开关前向必须严格二元 `{0, 1}`，主干永久锁定 `anchor_orth_decay = 0.0` 纯 Pre-Norm 残差。
13. **禁给小模型施加人为强迫深循环补丁**：200M 级别深圈收益递减属正常容量边界，不得以人工补贴扭曲真实深度分布。
14. **禁在主干保留独立滑动窗口层**：近/中/远上下文统一由 `KDA+` + `L0` 固定 32 近距原词 + `L1/L2` 单金字塔承接。
15. **禁在 `L1/L2` 压缩槽键上施加高频 2D RoPE，或给视觉 `2D Axial RoPE` 套用文本 `base = 10000`**：前者在槽内均值归约时产生相位抵消，后者废掉视觉网格后半频段。
16. **禁在睡眠期关闭门控强迫全员无脑硬跑固定超大 `R`**：睡眠深思必须依托 `LoopGate` 配合低价 $\beta_{\text{sleep}} = 0.2$ 逐词自然停机至 `T_alive == 0`（仅配宽松工程防死循环上限 $R_{\text{sleep}} = 16$），防止无门控把简单词推离流形。
17. **禁把 `SSMax` 绑在随开槽率漂移的 `n_slots / M_vis` 上，或将 `w_eff` 绑死开槽动作 `b`**：前者导致调预算时注意力温度跳变，后者导致填充词开槽瞬间权重暴涨。
18. **禁复活 `L1` 人工单槽长度上限 `M_1`、纯读出 Coda 第二套 `SlotMHA`、学习型 `SlotGate / PageGate / FetchGate` 记忆 STE、全局中心方差 `k_mean_ema` 或 64D AABB `[k_min, k_max]` 包围盒；禁在 `KDA+` 用 `β_w / (β_e + 1e-6)` 截断探索写梯度或未掩码污染 `DWConv`**：三级情景记忆严格守恒 `L3` 单金字塔、独立 L1/L2 局域步进方差几何凝聚（$c_p \in [4, 32]$）、单标量 `page_disp` `GaussMax` 与零探索精确 `VOI`，`KDA+` 直算 `rhs = β_w v - β_e v_init` 且在 `DWConv` 前掩码隔离幽灵词。
19. **禁在睡眠增量 $\delta$ 中混入 1D 标量/温度/Norm、1D 深度卷积或 `LoopGate` 控制器；禁物化 `[B, T, V]` FP32 logit、使用 5 步 `Ortho(ΔW)` 或外挂手工持续学习规则**：睡眠 $\delta$ 严格限定在 6 组 `>=2D` 清醒矩阵（`196,543,488` 参 / `136` 张矩阵），统一 $T = 1.0$ 零初始化 $W_{\text{teach}}$、`ReLU` $\eta_{\text{obs}}$ + 无死区 `softplus(beta=2.0)` $\eta_{\text{dis}}$、`C = 512` 分块解析 Softmax、`uint16` 锚定 KL 与冻结掩码隐态 Clairaut-JVP。
20. **禁回退单侧朴素 STE、无标准化 `3.0·<x̂, ŵ>` 球面投影、混用 `r = 0` 与 `r >= 1` EMA 或共享无解耦截距、将深度项塞回 `4·tanh(·/4)` 内部或使用无界深度斜率、硬编码 `1.5×` 缩放、将 `b_ctrl_loop` 放进 AdamW 或 `tanh` 内部、复活任何 PI 双积分控制器 / `loop_bw_coupling` / `bw_page_surr` 或写死 $w_{\beta,\text{loop}} = 1.0$**：唯一学习型门控 `LoopGate` 必须保留 $R \in [0, 8]$、严格拆分 `r = 0 / r >= 1` 球面 EMA、外置有界 `w_depth` 与 `b_r0`、采用可学 $\alpha_{\text{loop}}$ + 对称梯形探针 STE + HT 生存权 + 移出 AdamW 且解耦 `lr_mult` 的一阶牛顿阈值 `b_ctrl_loop` + 包络 KKT 影子价 $\lambda_{\text{loop}}$ + 单调自校准 `w_beta_loop`，且训练期帕累托采样仅扰动 $\beta_{\text{compute}}$。

---

<a id="公式散文与文档门禁规范"></a>

## 六、文档公式散文、KaTeX 与自动化门禁红线（G1–G7）

> [!IMPORTANT]
> 本仓库已通过 [`../scripts/check_docs.py`](../scripts/check_docs.py) 与根目录 `.gitattributes` 将全部文档与证据规范固化为 **7 道自动化硬门禁（G1–G7）**，任何架构更新、实验建档或代码重构均须在同一次提交内满足以下红线并一键跑绿：
> ```powershell
> F:\model-training\.venv\Scripts\python.exe -B scripts/check_docs.py --verbose --strict-prose --verify-model-params
> ```

1. **公式后逐变量、逐运算连贯散文铁律（G4 `--strict-prose`）**：  
   在 `docs/design.md`、`docs/benchmark-standard-v1.md` 及全部 `docs/experiments/**/*.md` 中，**每一组核心 `$$` 公式块之后必须紧跟一段连贯、严密的技术文章式散文**（脚本硬门禁要求首个非空块不得为标题、分割线、表格或代码块，且不少于 `60` 个非空白字符；人工审校标准要求逐一讲透该公式块中的**每一个变量**之物理含义、维度/值域，以及**每一个运算**之投影、缩放、激活、裁剪、归一化、门控拆分、衰减、复位、偏置、符号分配与采样分布为何如此设计）。**严禁**以“删掉会怎样”的拼凑对照表或“见上式”式敷衍替代公式解释散文（纯静态参数表、符号维数表与防火墙清单可照常保留）。
2. **KaTeX 标准宏与定界符平衡铁律（G4）**：  
   全仓非代码块正文仅允许标准 KaTeX 宏（如 `\mathbf`、`\operatorname`、`\mathbb`、`\mathcal`、`\mathrm`），**严禁**使用 `\bm`、`\DeclareMathOperator`、`\mathbbm`、`\boldsymbol`；块级 `$$` 与行内 `$` 必须严格成对平衡且不得出现空块级公式，行内公式不得跨段，正文货币美元符号必须写作 `\$` 转义。
3. **五层职责隔离、三类本地链接与 `.gitignore` 防断链铁律（G1 / G2 / G3）**：  
   `docs/design.md` 严禁堆砌具体实验跑分明细表；全仓 Markdown 必须无控制字符、无 `\ufffd` 替代字符；行内/引用/HTML 三类本地链接与 GitHub slug / HTML `id` 锚点 100% 闭合；现行非归档文档严禁把 `.gitignore` 下的 `runs/`、`data/derived/` 等运行时产物写成 Markdown 链接（一律用反引号标注或强链至 `docs/evidence/`）。
4. **源码 100% 链接覆盖、冻结证据字节锁与封板账本一致性铁律（G5 / G6 / G7）**：  
   `src/`（含 `src/loop_omni/` 与 `src/legacy/`）与 `scripts/` 下全部非测试 `.py` 文件及现役 `configs/*.json` 在现行文档中须维持 **100% 有效相对链接覆盖**；`docs/evidence/` 仅允许 `.json` / `.html` / `.md` 白名单扩展名、零 `NaN/Infinity`、受 `.gitattributes` `-text` 字节锁保护并实时逐字节核验全部 64 位 SHA-256 与精确字节数；`v0.4.0` 封板参数账本（总唯一 `211,830,213` / 清醒 `200,013,751` / 睡眠双翼 `11,816,462` / 6 组睡眠可塑 `196,543,488`）须全仓严格一致且零旧账本数残留，并支持 `--verify-model-params` 在 `meta` 设备实码对拍。
