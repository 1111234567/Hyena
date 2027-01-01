# 全仓权威术语、缩写、数学符号、配置键与探针指标字典

> **文档定位**：本页为 `F:\model-training` 全仓唯一的 **L3 权威术语与符号总字典**（对标 `F:\agi\docs\graph-parameter-terms.md`），统一定义设计主文档 [design.md](design.md)、封板规格卡 [loop_omni_v0.4.0_spec.md](loop_omni_v0.4.0_spec.md)、统一评测标准 [benchmark-standard-v1.md](benchmark-standard-v1.md)、外部参考核验 [reference.md](reference.md)、演进蓝图 [roadmap-v0.5.0-and-rl.md](roadmap-v0.5.0-and-rl.md)、各阶段实验报告与公共库 [`src/loop_omni/`](../src/loop_omni/__init__.py) 中出现的**全部缩写、数学符号、配置键、公共库包与契约类、探针指标键、实验臂代号以及 `v0.5.0` 动态 $K/M$ 新术语**。
> - **唯一纯净设计主文档**：[design.md](design.md) · **统一评测标准**：[benchmark-standard-v1.md](benchmark-standard-v1.md) · **文献核验边界**：[reference.md](reference.md) · **`v0.5.0` 与 RL 蓝图**：[roadmap-v0.5.0-and-rl.md](roadmap-v0.5.0-and-rl.md)
> - **冻结研究证据总索引**：[evidence/README.md](evidence/README.md) · **配置与静态契约源码**：[`src/config.py`](../src/config.py) · [`src/loop_omni/spec.py`](../src/loop_omni/spec.py)

---

## 参数与状态计数基本约定

为杜绝跨版本对比时的口径混淆（例如把带睡眠翼的总参直接对比无睡眠翼的清醒模型，或把固定标量缓冲计入可训练参数），全仓严格区分以下六类账本对象：

| 账本类别 | 精确定义与计量规则 | `Loop-Omni v0.4.0` 封板参考档（`200M`）与 `v0.5.0` 50M 标尺 |
| :--- | :--- | :--- |
| **总唯一参数** | 对 `model.parameters()` 按张量对象 `id(p)` 去重后的全部可训练浮点数总数（`tie_embeddings = True` 时绑定词表 `wte / lm_head` 仅计一次）。 | `v0.4.0` 封板精确为 **`211,830,213`**（`389` 个 `state_dict` 键）；非嵌入 `178,275,781` + 绑定词表 `33,554,432`。 |
| **清醒路径参数** | 总唯一参数减去睡眠蝶形双翼（`Sleep Prelude` + `Sleep Coda` + `norm_sleep` + `5` 教师控制头）后的清醒推理常驻参数量；无睡眠翼对照臂必须按此口径严格对齐。 | `v0.4.0` 封板为 **`200,013,751`**（`94.42%`）；50M 证伪基线 `Arm 0` 清醒可训参为 **`46,735,119`**（含冻结睡眠翼总参 `49,694,237`）。 |
| **睡眠蝶形双翼参数** | 仅在 Phase 3A 离线睡眠阶段激活的双向 1D-RoPE 双翼与 5 个 FP32 教师控制头；清醒推理与预训练常规步中严格消耗 **`0 FLOPs`、0 额外延迟**。 | `v0.4.0` 封板为 **`11,816,462`**（`5.58%`：`Sleep Prelude 5,773,312` + `Sleep Coda 5,773,312` + `norm_sleep 512` + 5 教师头 `269,326`）。 |
| **6 组睡眠可塑矩阵** | 由 [`classify_sleep_param_6grp`](../src/loop_omni/nn/sleep.py) 圈定的清醒骨干 `>=2D` 矩阵集合（`routed_moe`, `dyn_pkm`, `mixers`, `shared_ffn`, `routers`, `embed`），永久排除 1D 标量/Norm/偏置、1D 深度卷积核与 `LoopGate`。 | `v0.4.0` 封板精确覆盖 **`136`** 张矩阵 / **`196,543,488`** 参；睡醒后经 `merge_sleep_delta_` 原位并回基座 $\phi_0$。 |
| **单词活跃非嵌入参** | 单个词元在给定循环深度 $R_t$、模态与 MoE `Top-k` 下实际参与计算的等效非嵌入参数量（随 $R_t$ 线性变化，在 `v0.5.0` 下还受动态块跨度 $K_b$ 与槽宽 $M_b$ 摊薄）。 | `v0.4.0` 封板：`R = 0` 文本 `~14.66M`、`R = 1` `~36.60M`、`R = 4` FLOPs 等效 `~102.40M`。 |
| **持久化非梯度缓冲** | `register_buffer(..., persistent=True)` 登记的非梯度运行态标量/统计量（如 `b_ctrl_loop`、`tau_cold/hot/bw`、`lambda_loop`、`k_var_ema`、`slot_var_ema`、`LoopGate` 7 项因果 EMA、`b_exp`、`q_mean_*`），随检查点保存与 DDP 归约，**不计入可训练参数量**。 | 另有 `persistent=False` 缓存（如 `BF16Shadow` 合并权重影子与 RoPE 逆频率），绝不写入检查点文件。 |

---

## 一、宏观拓扑、模型尺度与维度记号

| 符号 / 变量 | 全称 / 类型 | 精确定义、取值范围与典型值 |
| :--- | :--- | :--- |
| $B$ / `micro_batch_size` | 微批行数（Batch Size） | 单次前向传播并行处理的序列条数（`v0.4.0` 200M `4k` 常规微批与 `50M` 本地证伪常用 `B = 4` 或 `8`；评测固定 `EVAL_BATCH_ROWS = 8`）。 |
| $T$ / `sequence_len` | 序列长度（Sequence Length） | 单条输入序列的词元数；`v0.4.0` 已拆除 `T > sequence_len` 硬长度锁，支持 `4k` 短窗、`32k/64k` 整本长书 BPTT 与 `1M–10M` 推理外推。 |
| $V$ / `vocab_size` | 词表规模（Vocabulary Size） | 现役 `SuperBPE-64k` 精确为 `65,536`（末尾 `256` 槽 `65280..65535` 预留为原生控制与多模态界标）；早期 `d4/d12` 基线为 `bpe-32k`（`32,768`）。 |
| $d$ / `n_embd` | 模型隐态宽度（Embedding Dim） | 残差流维度，须为 `64`（及 `head_dim`）的整数倍：`50M` 代理 `d = 256`、`200M v0.4.0` `d = 512`、`500M–1B` `d = 768–1024`、`8.3B-A1.3B` `d = 2048`。 |
| $H$ / `n_head` | 注意力头数 | $H = d / d_h$；`50M` `H = 4`、`200M v0.4.0` `H = 8`（全独立 MHA-8，零 GQA/MLA 强绑）、`8.3B` `H = 16`。 |
| $d_h$ / `head_dim` | 单头维度 | 统一锁定 `64`（`50M / 200M`）或 `128`（`8.3B`），与 NVRTC 核模板参数 `HEAD_DIM ∈ {64, 128}` 严格对齐。 |
| `kda_rank` | `KDA+` 低秩门控瓶颈维 | `KDA+` 数据依赖衰减与输出门的共享低秩投影维度：`50M` 为 `64`，`200M v0.4.0` 为 `128`。 |
| $d_{\text{raw}}$ / `d_raw` | `L0` 共享 MQA 原文缓存总维 | 切分为 `k_raw, v_raw` 各 $d_{\text{raw}} / 2 = 64$ 维；`50M / 200M` 统一 `d_raw = 128`（全局 1 份投影 `w_raw_mqa`）。 |
| $L_{\text{pre}}, L_{\text{core}}, L_{\text{coda}}$ | 三明治段层数 | `v0.4.0` 封板单金字塔为 `(3, 4, 1)`（共 8 唯一层）；`v0.5.0` 为 `4L Prelude + 1L Packer + 4L Core + 2L Micro-Coda`（Arm 1 为 `4+4+1`）。 |
| $R, R_t, R_{\max}, R_{\text{nom}}$ | 自适应循环深度及其上限/标称值 | 单词（或 `v0.5.0` 单块）执行 Core 的圈数，$R_t \in \{0, 1, \dots, R_{\max}\}$；清醒默认 $R_{\max} = 8, R_{\text{nom}} = 4$，睡眠自然停机上限 $R_{\text{sleep}} = 16$。 |
| $N_{\text{eff}}$ | 名义展开有效层数 | $N_{\text{eff}} = L_{\text{pre}} + R_{\text{nom}} L_{\text{core}} + L_{\text{coda}}$（`v0.4.0` 为 `3 + 4×4 + 1 = 20`），用于计算 DeepNorm/残差后置锚点 $\beta_{\text{dl}} = (8 N_{\text{eff}})^{-1/2}$。 |
| $E, k$ / `moe_routed_*`, `moe_*_topk` | MoE 路由专家数与每词激活数 | `v0.4.0` 200M：Prelude/Coda `1×512` 共享 + `8×384 Top-2`；Core `1×1536` 宽共享 + `64×256 Top-4`（不归一化门控）。`v0.5.0` 50M 等参微调 `E = 28`（Arm 1）或 `E = 26, CAP = 6`（Arm 2a/2b）。 |
| $H_p, W_p$ | 视觉网格高/宽（Patch Grid） | 输入图像右/底边最小补齐至 `16` 像素倍数后经 4 层 `3×3/s2` `VisionConvStem` 输出的二维网格尺寸；坐标 MLP 以 $\max(H_p - 1, 1)$ 归一化杜绝 $H_p = 1$ 单行 OCR 除零 `NaN`。 |
| $W_{\text{local}}, K_1, K_2, \text{MAX\_RAW\_CAP}$ | `SlotMHA` 三级读写常数 | `v0.4.0`：`W_local = 32` 近距原词 + `top-K_1 = 4` 历史槽（历史上限 `64` 词，`MAX_RAW_CAP = 96`，`group_size = 10`）；`4k` 训期 `K_2 = 4`、`1M–10M` 推理 `K_2 = 16`。`v0.5.0` 扩容至 `W_local = 64, max_raw_tokens = 128`。 |
| $c_p, c_{\min}, c_{\max}$ | L2 章页包含的 L1 细槽数及上下界 | `v0.4.0` 封板锁死 $c_p \in [4, 32]$（`l2_page_min_slots = 4` 防碎片页、`l2_page_max_slots = 32` 锁死 $O(1)$ 冷拉尾延迟）；关闭自适应时退化定长 `l2_page_size = 16`。 |
| $C$ / `sleep_ce_chunk` | Phase 3A 睡眠分块 Softmax 宽 | 默认 `C = 512`，逐块解析求 Softmax 反向与 KL，使睡眠显存关于序列长度 $T$ 严格保持 $O(1)$。 |
| $K_b, K_{\max}, \bar{K}$ | **`v0.5.0` 动态块跨度（词元数）** | 第 $b$ 个确认块包含的原词数量，$K_b \in [1, K_{\max}]$（$K_{\max} = 8$，文本稳态目标均值 $\bar{K} = 4.0$，纯 V/A 段硬锁 $K_b \equiv 8$）。 |
| $M_b, M_{\max}, \bar{M}$ | **`v0.5.0` 动态概念流宽度（槽数）** | 第 $b$ 个块经 `WidthGate` 激活的无空洞前缀概念槽数，$M_b \in [1, M_{\max}]$（$M_{\max} = 8$，文本目标均值 $\bar{M} = 4.0$，纯 V/A 块理论自发塌向 $M_b \to 1$）。 |
| $\text{CAP}$ / `moe_block_cap` | **`v0.5.0` 块共享 MoE 专家并集上限** | 块内全部 $M_b$ 条激活概念向量先求块级 `Top-CAP`（默认 `CAP = 6`）共享专家池，再在池内各自取 `Top-4`，压灭大块/宽流导致的专家并集读流爆炸。 |
| $S_{\text{sk}}$ | **`v0.5.0` Sinkhorn-Knopp 迭代步数** | 构造 `SubBirkhoffMHC` 双随机矩阵的行列交替归一迭代次数（动态 $M$ 定版 $S_{\text{sk}} = 12$，最大奇异值 $\sigma_{\max} \le 1.0010$）。 |
| $N_{\text{blk}}, N_{\text{act}}, S_{\text{tot}}$ | **`v0.5.0` 块计数与 1D 扁平压实槽总数** | 全微批闭合块总数 $N_{\text{blk}}$、当圈 Core 活跃块数 $N_{\text{act}}$、当圈全部活跃槽之和 $S_{\text{tot}} = \sum_{i=1}^{N_{\text{act}}} M_i$（所有重算子跑在 `[S_tot, d]` 零填充视图上）。 |

---

## 二、英文缩写与核心架构/算法术语全表

| 缩写 / 术语 | 全称 / 中文名 | 在本项目中的精确定义与版本边界 |
| :--- | :--- | :--- |
| `Loop-Omni` | 循环多模态通用基础架构 | 本项目自研主线架构，历经 `v0.1.0` / `v0.2.0` / `v0.2.1`（50M 探针）→ `v0.3.0`（200M 20B 原生三模态）→ `v0.4.0`（`3+4+1` 单金字塔封板）→ `v0.5.0`（动态 $K/M$ 解耦演进）。 |
| `Prelude / Core / Coda` | 三明治骨干三段结构 | `Prelude` 负责感官汇流、浅层抽象与写入长程记忆锚点 $e_t$；`Core` 为逐词/逐块自适应循环权重共享深思段；`Coda` 负责读出与词表预测。 |
| `TokenPacker` / `Micro-Coda` | **`v0.5.0` 对称打包器与微解包器** | `TokenPacker 1L` 将变长块 $[s_b, e_b]$ 打包为 $M_b$ 条概念槽 $H_b^{(0)}$；`Micro-Coda 2L` 为零跨块 KV 的稠密自回归解包器，仅依赖 $H_b^{\text{final}}$ 与块内前文无泄题预测后续词元。 |
| `KDA+` | Key-Value Delta Attention Plus（正版 Kimi Linear `v4`） | 本项目基于 Kimi Linear (`arXiv:2510.26692`) 校准的线性注意力算子：因果 `k=4 DWConv` + L2-norm `q, k` + 无中间 `SiLU` 无上限对数衰减 + 耦合 $\beta \in (0, 1)$ + 物理时间 $\Delta t_{\text{phys}}$ 与跳步 $\Delta n_{\text{extra}}$ 衰减 + FP32 分块 WY 求逆。 |
| `WY` | Chunkwise WY Representation | 将长度 `chunk_size = 64` 内的逐拍秩一 Delta-Rule 状态递推等价改写为 FP32 下三角矩阵求逆的块并行算法，直算 `rhs = β_w v - β_e v_init` 保留探索位完整梯度。 |
| `SlotMHA` | 三级全几何无滑窗情景记忆注意力 | 挂于 `v0.4.0` `L3`（全网唯一单金字塔）：由 `L0`（共享原文池：32 近距 + 64 历史）、`L1`（零参步进方差在线凝聚冷槽）与 `L2`（零参步进方差在线凝聚热页 + `GaussMax` + 精确 `VOI`）三级组成，纯 NoPE 纯因果。 |
| `GaussMax` | 高斯极值选页打分 | 仅凭页均值键 $\bar{\mathbf{k}}_p^{(2)}$ 与单标量页内散布 $\sigma_p$（`page_disp`）估算页内最锐单槽的极值内积，彻底替代 64D AABB 包围盒，根治异质页长尺寸劫持并使热显存与读流近减半。 |
| `AABB` | Axis-Aligned Bounding Box（**已永久废弃**） | 早期每页存 `[k_min, k_max]`（`2 d_h` 维）的松弛上界选页法；因 $O(d_h \sqrt{\ln c_p})$ 维数灾难诱发专挑 32 槽肥页的尺寸劫持，已列入 [design.md §五](design.md#永久否决架构防火墙) 第 18 条永久禁用。 |
| `VOI` | Value of Information（信息价值） | 在 `v0.4.0` 中指零参数冷→热跨层带宽门：比较潜在未展开针信号极值与当前热显存总配分函数 $\operatorname{lse}_{\text{hot}}$ 之差，仅当 $\operatorname{VOI} > \tau_{\text{bw,eff}}$ 才拉取冷 `L1/L0`；注：历史 `v0.2.0` 的 `VoIHead`（[`calibrate_voi.py`](../archived/scripts/calibrate_voi.py)）指后训停机头，二者语境需区分。 |
| `SSMax` | Scalable Softmax 温度缩放 | 按当前文档可见原词数 $N_{\text{vis}}(t)$ 计算对数缩放 $s_{t,h}^{\text{ss}}$，抗超长上下文注意力熵稀释且与冷/热槽页预算完全解耦。 |
| `LoopGate` | 全网唯一学习型标量停机门控 | 决定词元（`v0.4.0`）或块（`v0.5.0`）是否进入/继续 Core 循环；严格拆分 `r = 0` 与 `r >= 1` 球面 EMA、外置有界 $w_{\text{depth}}$ 与 $b_{r0}$、对称梯形探针 STE + HT 权 + 一阶牛顿 $b_{\text{ctrl,loop}}$ + 包络 KKT $\lambda_{\text{loop}}$。 |
| `WidthGate` | **`v0.5.0` 动态槽宽门控** | `LoopGate` 的同构孪生模块（`518` 参）：以严格负槽斜率生成无空洞 Matryoshka Prefix-$M$ 激活宽度 $M_b \in [1, 8]$，配边界 $\pm 1$ 梯形探针 STE（净增 0 FLOPs）与独立 $(\lambda_M, b_{\text{ctrl},M}, \beta_M)$。 |
| `BoundaryScanner` | **`v0.5.0` Route B2 微型因果分块扫描器** | 仅 `37.5K` 参（8.3B W4 仅 `0.15 MB`），消费 `x_embed.detach()`，经因果 `DWConv(k=4)` + 三尺度 Blelloch 并行 EMA + 脱钩凸 MSE 条件熵拟合驱动 FP64 归一化前缀分桶，实现训推 100% 逐位等价的动态 $K$ 切块。 |
| `Inclusive-Close` vs `Exclusive-Open` | **`v0.5.0` 因果闭合 vs 泄题回溯闭合** | `Inclusive-Close` 在看到 $x_{\le t}$ 触发 $c_t = 1$ 时闭合含 $t$ 本身的块 $[s_b, t]$（严格零未来泄题）；`Exclusive-Open` 看到 $x_{t}$ 突变后回溯闭合 $e_b = t - 1$（必向预测 $x_t$ 泄题且流式不可执行，永久枪毙）。 |
| `SubBirkhoffMHC` (`mHC`) | **`v0.5.0` 块对角子 Birkhoff 流形残差** | 对共享 $A_\ell \in \mathbb{R}^{8 \times 8}$ 预计算 `[8, 8, 8]` 块对角双随机矩阵表 $P^{(m)} \in \mathcal{B}_m \oplus I_{8-m}$，确保变宽 $M_b$ 下深循环谱范数 $\sigma_{\max} \le 1.001$ 且非激活槽零串扰泄漏。 |
| `STE` / 梯形探针 STE | Straight-Through Estimator / Symmetric Trapezoidal Probe STE | `v0.4.0` Phase 0 提出的双侧端点探针 STE（$\varepsilon = 0.05$）：对 `want = 1/0` 均以对称逆概率权重采样 $f'(0)$ 与 $f'(1)$，期望梯度精确等于真实离散差 $f(1) - f(0) + O(\|\Delta h\|^3)$，彻底消除朴素 STE 的 $f'(1) \approx 0$ 盲区与探索位零梯度假死。 |
| `HT` | Horvitz-Thompson 逆概率生存权 | $w_{\text{HT}}(r) = (1 - \varepsilon)^{-r}$，精确校正训练期每圈 `probe_skip` 提前中止带来的深圈到达率衰减，保证全深度预算期望与策略统计严格无偏。 |
| `KKT` / Ratio-of-EMAs | 包络定理影子价闭式估算 | 替代双积分 PI 控制器的对偶更新原语：通过名义微批独立支路 hook 读取纯 CE 导数 $g_{\text{CE}}$ 并与加权灵敏度 $g_{C,w}$ 做双 EMA 之比 $\lambda = \bar{g}_{\text{CE}} / (\bar{g}_C + 10^{-4})$，免去 `dual_lr / kp` 调参且天然与 CE 1:1 量纲对齐。 |
| `IsoExpMoE` | 非对称单相专家混合前馈网络 | 宽共享主逻辑 + 细粒度窄路由副专家（Core 启用 `unnorm_gate = True` 非归一化 sigmoid 门控），以零辅损零均值偏置更新 $\mathbf{b}_{\text{exp}}$ 维持 100% 专家活跃。 |
| `DynPKM` | Dynamic Product-Key Memory | 全局共享双层离散静态事实表（`2 × 192² = 36,864` 槽）：按阶段维护因果 EMA 查询去中心化、两级平滑 `tanh` 均衡偏置，并将 `AnchorRMSNorm` 严格置于标量读门 $g_{\text{pkm}}$ 之内防尺度不变性抵消。 |
| `AnchorRMSNorm` | 锚定中心 RMS 归一化 | 乘数形式为 $(s_0 + \mathbf{w})$（$\mathbf{w}$ 零初始化、锚点增益 $s_0$ 固定），保证权重衰减不把尺度拉零且支持 $s_0 = 0$ 实现零残差恒等起步；另有逐头 `HeadAnchorRMSNorm` 与视觉通道 `ChannelAnchorRMSNorm`。 |
| `2D Axial RoPE` | 单帧二维轴向旋转位置编码 | 仅部署于 `VisionFrontendV4` 单帧双向注意力（视觉专用基频 `base = 100.0`），每头前/后半维分别按竖向 $y$ 与横向 $x$ 旋转，不碰文本/音频。 |
| `NoPE` | No Positional Encoding | 主干 `L3 SlotMHA` 与 `v0.5.0` Core 块内互看均不施加绝对/旋转位置编码，消除槽内均值归约相位抵消并天然支持无界长度外推。 |
| `NorMuon` / `Polar Express` / `CWD` | 行方差归一正交化优化器与谨慎权重衰减 | 对白名单 2D/3D 矩阵执行 Amsel et al. 真 5 步 minimax 五阶 Polar Express 正交化 + 行方差自适应再归一（保 Frobenius 范数）+ 同号才衰减的 Cautious Weight Decay，辅以 4 组融合 `C-AdamW`。 |
| `CompleteP` / `μP` | 跨宽/跨深不变参数化缩放 | 通过 $1 / d_{\text{in}}$ 步长（睡眠更新）与按宽度/深度倍率同步缩放 `adamw_lr` / `adamw_eps`，保持跨 `50M → 200M → 8.3B` 动力学尺度不变。 |
| `WSD` | Warmup-Stable-Decay 学习率调度 | 线性预热 → 稳定平台 → 退火衰减调度；全仓全部一阶硬件控制器步长严格**解耦于 `lr_mult`**，防止退火末期跟踪失灵。 |
| `A0_stat` / `A0_copy` | 零泄漏冷启动结构先验 | `A0_stat` 用纯训练集词频 + Shifted-PPMI SVD 初始化前半词表正交子空间；`A0_copy` 用安全 lag-1 核 `[0, 0, 0.99, 0.05]` 初始化旋转不变归纳/复制头（`v0.5.0` 四臂公平对照统一开 `A0_stat`、关 `A0_copy`）。 |
| `Phase 3A` / `Phase 3B` | 离线睡眠巩固两阶段 | `Phase 3A` 为已落地的 6 组全网睡眠教师 + 冻结掩码隐态 Clairaut-JVP 元学习引擎；`Phase 3B` 为后置 `1B–3B+` 阶段的主动 REM 造梦与离线反思巩固。 |
| `Clairaut-JVP` | 隐态交换二阶元反向 | 利用混合偏导可交换性 $\nabla_\psi \langle u, \nabla_\theta \mathcal{L}_{\text{con}} \rangle = \nabla_\psi D_v \mathcal{L}_{\text{con}}$，在冻结全部 6 类离散路由/门控掩码下用 2 遍 FP32 `no_grad` 原位隐态差分精确反传二阶元梯度，免二阶图 OOM。 |
| `SuperBPE-64k` | 两阶段跨词超词元分词器 | 自研 byte-level BPE + Stage-2 跨空白超词合并（单数字强制独立切分），指纹固化于 [`assets/tokenizer/superbpe-64k/tokenizer.json`](../assets/tokenizer/superbpe-64k/tokenizer.json)。 |
| `kda_carry_state` / `Multi-Lane` | Tier-1 超长上下文不断梯续传与多路去相关流 | `Multi-Lane` 让微批 $B$ 行在语料上均匀错开消除 `99.9%` 同文档相关；`kda_carry_state` 经零同步设备掩码跨微批续传全部 7 层 `KDA+` 态，兼容全部 5 档 `ckpt_mode`。 |
| `NVRTC` / `CUBIN` / `0 B spill` | 零外依 CUDA 运行时编译与零栈溢出门禁 | 通过标准库 `ctypes` 驱动 `nvrtc` + `nvcuda` 编译原生 SASS `.cubin`（零 `triton`/`cupy` 依赖），硬门禁锁死 `sm_89` / `sm_120` 全核 `local_spill_bytes == 0`。 |
| `WDDM` | Windows Display Driver Model | 本机 RTX 4060 Ti 8GB 在 Windows 下的显存管理模型（净可用独占显存 `~6.91 GiB`），须守绿区 `<= 5.0 GiB`、禁用 Linux 专属 `expandable_segments:True` 并以 `set_per_process_memory_fraction(0.75)` 防静默换页。 |
| `RLVR` / `SAPO` / `Dr.GRPO` / `CISPO` / `R3-Full` | 后级联可验证强化学习族（`1B–3B+` 前瞻） | 基于纯客观可验证奖励的强化学习路线：含平滑非对称门控 `SAPO`、去标准差偏置 `Dr.GRPO`、保分叉词梯度 `CISPO`、全四轴轨迹回放 `R3-Full`、事前滤死题 `GRESO/POPO` 与正交回滚 `O-Backtrack`（详见 [roadmap-v0.5.0-and-rl.md](roadmap-v0.5.0-and-rl.md)）。 |
| `Post-Core Oracle` | 写回记忆上限诊断探针 | 2-Pass 上限对照实验：比较仅由 `Prelude` 写入金字塔 vs 以 `Core` 终态写回金字塔在 `2-hop NIAH` 与长书 64k 上的理论差值，用以指导是否需要双写或后置回写。 |

---

## 三、数学符号全表（按子系统分组）

### 3.1 残差主干、归一化、`IsoExpMoE` 与 `DynPKM`

| 符号 | 维度 / 值域 | 精确定义与源码出处 |
| :--- | :--- | :--- |
| $\mathbf{x}, \mathbf{h}^{(r)}, \mathbf{z}^{(r)}$ | $\mathbb{R}^{d}$ | 第 $r$ 圈 Core 输入残差隐态与 Core 4 层输出候选态；`v0.4.0` 锁定 `anchor_orth_decay = 0.0` 纯 Pre-Norm 残差（[`loop_omni_v4.py`](../src/loop_omni/models/loop_omni_v4.py)）。 |
| $\mathbf{e}_t$ / `e_anchor` | $\mathbb{R}^{d}$ | `Prelude` 出口经 `prelude_norm` 规范化后的不可变语义锚点，负责写入 `L0` 原文池、`L3` 单金字塔与睡眠输入缓存。 |
| $\Delta\mathbf{h}_t^{(r)}$ | $\mathbb{R}^{d}$ | 第 $r$ 圈相对于上一圈的残差增量（`r = 0` 时恒为 $\mathbf{0}$），经零参软地板归一化 $\operatorname{soft\_floor\_norm}(\cdot; 0.05^2)$ 后供 `LoopGate`、Core MoE 与 `DynPKM #2` 感知迭代进度。 |
| $s_0, \mathbf{w}, \beta_{\text{dl}}$ | 标量 / $\mathbb{R}^{d}$ | `AnchorRMSNorm` 固定锚点增益 $s_0$、零初始化偏移 $\mathbf{w}$ 与残差出口缩尺 $\beta_{\text{dl}} = (8 N_{\text{eff}})^{-1/2}$（[`norm.py`](../src/loop_omni/nn/norm.py)）。 |
| $\mathbf{s}_{\text{raw}}, \mathbf{b}_{\text{exp}}, \mathcal{I}_k, g_e$ | $(0,1)^E$ / $[-2,2]^E$ | `IsoExpMoE` 原始 sigmoid 亲和分、零辅损负载均衡偏置（步长 $\eta_b = 0.002$，触发门槛 $\sum c_e \ge 4E$）、`Top-k` 活跃专家集合与无偏置加权门控（[`moe.py`](../src/loop_omni/nn/moe.py)）。 |
| $\mathbf{\mu}_{q,h,a}^{\text{stage}}, \ell, u_{h,i,j}, \tilde{a}_s, g_{\text{pkm}}$ | $\mathbb{R}^{64}$ / 标量 / $(0,1)$ | `DynPKM` 按阶段（`prelude/core`）维护的因果 EMA 查询均值、有界对数温度 $\ell \in [0, \ln 12]$（初值 $\ln 4$）、双子键 sigmoid 乘积得分、归一化槽权与外置标量读门（[`pkm.py`](../src/loop_omni/nn/pkm.py)）。 |

### 3.2 多模态前端与正版 `KDA+ v4`

| 符号 | 维度 / 值域 | 精确定义与源码出处 |
| :--- | :--- | :--- |
| $\mathbf{c}(y, x; H_p, W_p)$ | $\mathbb{R}^{4}$ | `VisionFrontendV4` 归一化四维方位与尺度坐标 $[y/\max(H_p-1,1),\, x/\max(W_p-1,1),\, \ln(H_p/16),\, \ln(W_p/16)]$（[`multimodal.py`](../src/loop_omni/nn/multimodal.py)）。 |
| $\omega_k$ | $\mathbb{R}_{>0}$ | `2D Axial RoPE` 视觉专用角频率 $\omega_k = 100^{-2k/(d_h/2)}$（$k = 0,\dots,d_h/4 - 1$），保证全部 16 频段在 $16\text{–}64$ 网格上充分活跃。 |
| $\hat{\mathbf{q}}_{t,h}, \hat{\mathbf{k}}_{t,h}, \mathbf{v}_{t,h}$ | $\mathbb{S}^{d_h - 1}$ / $\mathbb{R}^{d_h}$ | 经掩码隔离 `k=4` 因果深度卷积与 `SiLU` 后再做 FP32 L2 单位球归一化的查询/键与原始值向量（[`kda.py`](../src/loop_omni/nn/kda.py)）。 |
| $\log\alpha_{t,h,i}, a_{\log,h}, a_{\text{bias},h,i}$ | $\mathbb{R}_{\le 0}$ / $[-6,6]$ / $\mathbb{R}$ | 正版 Kimi Linear 细粒度对数衰减、跨头时间尺度对数基数（初值均匀分布于 $[0, \ln 16]$）与逐通道偏置 $\operatorname{softplus}^{-1}(\operatorname{LogSpace}(0.001, 0.1))$。 |
| $\Delta t_{\text{phys},t}, \Delta n_{\text{skip},t}, \Delta n_{\text{extra},t}$ | $\mathbb{R}_{\ge 0}$ / $\mathbb{Z}_{\ge 0}$ | 多模态异步物理时间间隔、Core 跨活跃词步数间隔与超额跳步数 $\Delta n_{\text{extra}} = \max(\Delta n_{\text{skip}} - 1, 0)$（连续词严格零额外扣血）。 |
| $c_t, \beta_{t,h}$ | $\{0, 1\}_{\text{STE}}$ / $[0, 1)$ | 幽灵探针隔离门控乘子与耦合 Delta-Rule 学习率 $\beta_{t,h} = c_t\,\sigma((W_\beta x_t + b_\beta)_h)$；$c_t = 0$ 时 $\log\alpha = 0, \beta = 0$ 保矩阵态严格不变。 |
| $\mathbf{S}_{t,h}, \hat{\mathbf{v}}_{t,h}, \tilde{\eta}_{t,h}$ | $\mathbb{R}^{d_h \times d_h}$ / $\mathbb{R}^{d_h}$ / $[0, 1]$ | FP32 键值关联记忆矩阵、当前键读出的旧预测值与脱钩有界相对预测惊奇度。 |

### 3.3 单金字塔全几何三级 `SlotMHA`

| 符号 | 维度 / 值域 | 精确定义与源码出处 |
| :--- | :--- | :--- |
| $v_{k,h}^{\text{ema}}, \sigma_{k,h}$ | $\mathbb{R}_{>0}$ | L1 同文档同模态相邻词步进平方均距 EMA（初值 $2 d_h$，更新率 `0.05`）与对应步进标准差 $\sigma_{k,h} = \sqrt{\max(v_{k,h}^{\text{ema}}, 10^{-4})}$（[`slot_pyramid.py`](../src/loop_omni/nn/slot_pyramid.py)）。 |
| $v_{\text{slot},h}^{\text{ema}}, \sigma_{\text{slot},h}$ | $\mathbb{R}_{>0}$ | L2 同头同文档相邻闭合 L1 细槽步进平方均距 EMA（初值 $2 d_h$）与对应步进标准差 $\sigma_{\text{slot},h}$。 |
| $w_{\text{eff},t,h}, \bar{\mathbf{k}}_{\text{open}}$ | $(0, 1)$ / $\mathbb{R}^{d_h}$ | 无 STE 词元重要性标量权重 $\sigma((W_w \operatorname{RMSNorm}(x_t) + b_w)_h)$（去 `0.05` 地板）与开放槽加权质心键。 |
| $M_p^{(2)}, \bar{\mathbf{k}}_p^{(2)}, \bar{\mathbf{v}}_p^{(2)}, \sigma_p$ | $\mathbb{R}_{>0}$ / $\mathbb{R}^{d_h}$ / $\mathbb{R}_{\ge 0}$ | L2 闭合章页的总质量、质心键、质心值与单标量键散布标准差 `page_disp`。 |
| $\operatorname{score}_{\text{GM}}(\mathbf{q}, p)$ | $\mathbb{R}$ | `GaussMax` 极值选页打分 $\mathbf{q}^\top \bar{\mathbf{k}}_p^{(2)} + (\|\mathbf{q}\|_2 / \sqrt{d_h})\,\sigma_p \sqrt{2\ln\max(1, c_p)}$（[`slot_mha.py`](../src/loop_omni/kernels/slot_mha.py)）。 |
| $s_{t,h}^{\text{ss}}, \gamma_h^{\text{ss}}, N_{\text{vis}}(t)$ | $\mathbb{R}$ / $\mathbb{Z}_{\ge 1}$ | 纯计数 `SSMax` 温度缩放因子、每头可学对数斜率（零初始化）与当前文档内因果可见原词数 $t - \text{doc\_start}(t) + 1$。 |
| $\operatorname{lgt}_{\text{needle}}, \operatorname{lse}_{\text{hot}}, \operatorname{VOI}_{t,h}$ | $\mathbb{R}$ | 闭合 L2 页与未闭合多词 L1 槽的潜在单针极值 logit、热路总配分对数与冷→热精确对数信息增益 `VOI`。 |
| $\tau_{\text{cold}}, \tau_{\text{hot}}, \tau_{\text{bw}}$ | $[0.05,4]$ / $[-10,10]$ | 三条零训练一阶几何/VOI 全局阈值缓冲（初值 `1.0 / 1.0 / -1.5`），分别响应 $\beta_{\text{cold}}^{0.5}$、$\beta_{\text{hot}}^{0.5}$ 与 $+\ln\beta_{\text{bw}}$。 |
| $\operatorname{ExpandScore}(s)$ | $\mathbb{R}_{\ge 0}$ | L0 历史原文展开排序分 $\alpha_{t,h,s}\operatorname{softplus}(\beta_{0,h} + \beta_{1,h}\sigma_s) / \max(\text{len}_s, 1)$。 |

### 3.4 唯一学习型 `LoopGate` 与原对偶四维硬件预算

| 符号 | 维度 / 值域 | 精确定义与源码出处 |
| :--- | :--- | :--- |
| $\alpha_{\text{loop}}, w_{\text{depth}}, b_{r0}, w_{\beta,\text{loop}}$ | $\mathbb{R}_{>0}$ / $(-1.2,0)$ / $(-2,2)$ / $\mathbb{R}_{>0}$ | `LoopGate` 四个有界/正标量控制参数（均归 `adamw_nodcy`）：可学内容增益（初值 `0.35`）、`tanh` 外非正线性深度斜率（初值 `-0.60`）、`tanh` 外首圈独立截距（初值 `+0.628`）与算力价格灵敏度（初值 `1.0`）（[`loop_gate.py`](../src/loop_omni/nn/loop_gate.py)）。 |
| $z_{\text{std}}^{(0)}, z_{\text{std}}^{(r)}, u_{t,r}, p_{t,r}$ | $\mathbb{R}$ / $(0, 1)$ | 拆分 `r = 0` 与 `r >= 1` 独立因果 EMA 标准化后的球面投影打分、加偏置后的控制 logit 与续算概率 $p_{t,r} = \sigma(u_{t,r})$。 |
| $m_{t,r}^{\text{fwd}}, s_{\text{STE}}, \varepsilon, w_{\text{HT}}(r)$ | $\{0,1\}$ / $\mathbb{R}_{\ge 0}$ | 对称梯形探针 STE（$\varepsilon = 0.05$）的二元前向开关、逆概率梯度缩放因子与 Horvitz-Thompson 逆概率生存权 $(1 - \varepsilon)^{-r}$。 |
| $b_{\text{ctrl,loop}}, g_C, g_{\text{CE}}, \lambda_{\text{loop}}$ | $[-6,6]$ / $\mathbb{R}_{\ge 0}$ / $[0,2]$ | 移出 AdamW 的一阶灵敏度归一化牛顿控制阈值（初值 `+1.6`）、前向解析灵敏度、纯 CE 支路 hook 标量梯度与包络定理 Ratio-of-EMAs 闭式 KKT 影子价。 |
| $T_{\text{comp}}, T_{\text{cold}}, T_{\text{hot}}, T_{\text{bw}}$ | $\mathbb{R}_{>0}$ | 四维稳态预算目标：`2.5` 圈/词、`0.125` 冷槽/词、`1/128` 热页/词/头、`25.5` 单金字塔冷拉槽当量/词/头。 |
| $\beta_{\text{compute}}, \beta_{\text{cold}}, \beta_{\text{hot}}, \beta_{\text{bw}}$ | $\mathbb{R}_{>0}$ | 推理四维正交硬件价格倍率（默认值均为 `1.0`；数值越大越省对应资源）；训练期 20% 帕累托采样仅扰动 $\beta_{\text{compute}} \in [0.2, 2.0]$。 |

### 3.5 Phase 3A 睡眠教师、Clairaut-JVP、`NorMuon` 与冷启动先验

| 符号 | 维度 / 值域 | 精确定义与源码出处 |
| :--- | :--- | :--- |
| $\phi_0, \delta_W$ | 同矩阵 $W$ 形状 | 预训练冻结基座权重（永不衰减）与 6 功能组睡眠增量（零初始化，清醒推理由 `merge_sleep_delta_` 原位合并）（[`sleep.py`](../src/loop_omni/nn/sleep.py)）。 |
| $\mathbf{h}_t^{\text{sleep}}, \mathbf{h}_t^{\text{teach}}$ | $\mathbb{R}^{d}$ | 双向蝶形双翼终态与零初始化残差教师隐态 $\operatorname{sg}(\mathbf{h}_t^{\text{wake}}) + W_{\text{teach}}\mathbf{h}_t^{\text{sleep}}$（与学生共用温度 $T = 1.0$，step-0 精确零 KL）。 |
| $\eta_t^{\text{obs}}, \eta_t^{\text{dis}}, w_t^{\text{obs}}, w_t^{\text{dis}}, s_{\text{chunk}}$ | $\mathbb{R}_{\ge 0}$ / $\mathbb{R}_{>0}$ / $[0, 1)$ | 硬 `ReLU` 观测写门、无死区 `softplus(β=2)` 蒸馏写门、有界软归一权重与整块写入强度。 |
| $\alpha_m, \gamma_m, M_u, s_u, \lambda_{\text{anc}}$ | $(0, \alpha_{\max})$ / $(0,1)$ / $\mathbb{R}_{\ge 0}$ | 6 功能组学习率（上限 `20.0`）与遗忘衰减率、稀疏单元路由加权命中质量（未命中严格 $M_u = 0 \implies s_u = 0$ 零衰减）及锚定 KL 系数（`0.7`）。 |
| $\mathbf{v}_W, h_{\text{step}}, \varepsilon_{\text{jvp}}, d\mathbf{h}, d\mathbf{z}_c, c_{\text{anc}}, J_{\text{total}}$ | 同参数 / $\mathbb{R}^{B \times T \times d}$ / 标量 | Clairaut-JVP 方向导数矢量、固定模长中央差分步长（$\varepsilon_{\text{jvp}} = 10^{-3}$）、冻结 6 类掩码的隐态与 logit 方向导数、锚定方向导数与代理标量目标。 |
| $\mathbf{M}_t, \mathbf{X}_k, \mathbf{O}, v_{t,i}, \mathbf{U}_t$ | $\mathbb{R}^{m \times n}$ / $\mathbb{R}^m$ | `NorMuon` Nesterov 动量、真 5 步 Polar Express 迭代矩阵、近似极因子正交阵、行均方能量追踪与保范数再归一更新步（[`normuon.py`](../src/loop_omni/optim/normuon.py)）。 |
| $\operatorname{PPMI}, \mathbf{S}_{\text{stat}}, \rho_{\text{stat}}, \mathbf{k}_{\text{lag1}}$ | $\mathbb{R}_{\ge 0}$ / $\mathbb{R}^4$ | `A0_stat` 移位正点互信息与特征混合比（`0.5`）、`A0_copy` 安全 lag-1 延迟卷积核 $[0, 0, 0.99, 0.05]^\top$（[`init_priors.py`](../src/loop_omni/nn/init_priors.py)）。 |

### 3.6 `v0.5.0` 动态 $K$ / 动态 $M$ 与宽流核心新数学符号

| 符号 | 维度 / 值域 | 精确定义与规划出处（详见 [roadmap-v0.5.0-and-rl.md](roadmap-v0.5.0-and-rl.md)） |
| :--- | :--- | :--- |
| $c_t, \mathcal{I}_b = [s_b, e_b], L_b^{\text{out}}$ | $\{0,1\}$ / 整数区间 | 严格因果 `Inclusive-Close` 闭合指示（恒有 $c_0 \equiv 1$ 消灭 `Block -1`）、第 $b$ 确认块范围与该块驱动 `Micro-Coda` 预测的输出长度 $L_b^{\text{out}} = K_{b+1} \in [1, 8]$。 |
| $\mathbf{z}_t, \delta_t^{\text{vel}}, \hat{H}_t, \bar{H}_{\text{ema}}, g_t$ | $\mathbb{R}^{64}$ / $\mathbb{R}_{\ge 0}$ | `BoundaryScanner` 因果隐特征、步进速度、脱钩凸 MSE 拟合条件熵预测、条件熵 EMA 基准与双源非负信息增量 $g_t = \frac{1}{2}\delta_t^{\text{vel}} + \frac{1}{2}\hat{H}_t / \bar{H}_{\text{ema}}$。 |
| $r_t, S_t, q_t, \tau_K, \beta_K$ | $[1/K_{\max}, 1]$ / FP64 / $\mathbb{Z}_{\ge 0}$ | 红队加固 FP64 归一化前缀分桶的无量纲增量 $r_t = \operatorname{clamp}(g_t / \tau_K, 1/K_{\max}, 1)$、段内前缀和、整数桶号 $q_t = \lfloor S_t + 10^{-9} \rfloor$、动态 $K$ 全局阈值与第 5 维推理旋钮。 |
| $\mathcal{L}_{\text{ent}}$ | $\mathbb{R}_{\ge 0}$ | `BoundaryScanner` 脱钩凸 MSE 条件熵辅助损失 $\frac{1}{|V_{\text{txt}}|} \sum_{t \in V_{\text{txt}}} (\hat{H}_t - \operatorname{sg}(\ell_t^{\text{Coda}}))^2$（绝不回传扰动 `wte` 或主干）。 |
| $u_{b,m}^{\text{width}}, w_{\text{slot\_slope}}, \alpha_M, \varepsilon_M, \lambda_M, b_{\text{ctrl},M}, \beta_M$ | $\mathbb{R}$ / $(-1.2,0)$ / $\mathbb{R}_{>0}$ | `WidthGate` 槽级 logit、严格负槽斜率、内容增益、边界 $\pm 1$ 梯形探针率（`0.05`，净增 0 FLOPs）、包络 KKT 影子价、牛顿阈值与第 6 维推理旋钮。 |
| $A_\ell, P^{(m)}, \sigma_{\max}$ | $\mathbb{R}^{8 \times 8}$ / $\mathcal{B}_m \oplus I_{8-m}$ | `SubBirkhoffMHC` 共享对数混合阵、预计算块对角子双随机矩阵与谱范数上界（实测 $\le 1.0010$，非激活区泄漏严格 `0.0`）。 |
| $H_b^{(0)}, H_b^{\text{final}}, q_{\text{blk}}, I_{\text{blk}}$ | $\mathbb{R}^{8 \times d}$ / $\mathbb{R}^d$ / $\mathbb{Z}^{\text{CAP}}$ | `Packer` 输出块初态、Core 出口终态（$R_b = 0$ 时严格 $H_b^{\text{final}} \equiv H_b^{(0)}$）、`L4` 池化单汇聚金字塔查询与块共享 `CAP=6` 专家池索引。 |

---

## 四、配置键名权威字典（[`src/config.py`](../src/config.py)）

配置系统实行**意图层（JSON）→ 推导层（`derive()`）→ 快照层（`config.json`）**三层分离，且保持严格的**零顶层 `torch` 导入**；当 `arch` 命中 `MODEL_REGISTRY` 动态注册的新架构（如未来的 `loop_omni_v5`）时，自动按 `ModelSpec.default_params` 与 `derive_config_fn` 推导，无需侵入修改 [`src/config.py`](../src/config.py)。

### 4.1 顶层配置段与续训校验分层

| 配置段 | 核心字段 | 续训一致性分层（[`checkpoint.py`](../src/loop_omni/engine/checkpoint.py)） |
| :--- | :--- | :--- |
| **`model`** | `depth`, `sequence_len`, `aspect_ratio`, `head_dim`, `n_kv_heads`, `vocab_size`（装配期注入）, `n_embd`, `n_head`, `n_head_kv`, `arch` (`gpt` / `loop_omni` / `loop_omni_v3` / `loop_omni_v4` / 动态注册) + 对应架构子字典 | 严格结构锁定（仅 `grad_checkpoint` 与 `ckpt_mode` 列入 `_EXEC_EQUIV_FIELDS` 允许等价切档）。 |
| **`data`** | `kind` (`byte` / `bpe` / `mm_v3`), `corpus`, `val_fraction`, `tokenizer_dir` | 严格锁定（数据流续点与词表指纹必须吻合）。 |
| **`train`** | `total_tokens`, `batch_tokens`, `micro_batch_size`, `lr`, `warmup_steps`, `warmdown_ratio`, `final_lr_frac`, `grad_clip`, `weight_decay`, `log_every`, `seed`, `compute` (`bf16`/`fp8`), `num_steps`, `rows_per_batch`, `grad_accum_steps`, `optimizer` (`adamw`/`normuon`), `lr_schedule` (`linear`/`cosine`/`wsd`), `wsd_decay_steps/ratio`, `wsd_stable_ratio`, `pareto_beta_prob/min/max`, `ddp_bf16_compress`, `init_vocab_stat_prior`, `init_copy_prior`, `multi_lane_batch`, `kda_carry`, `long_books_dir`, `long_seq_len`, `long_book_ratio`, `long_ckpt_mode` | **计划字段**（`total_tokens` / `num_steps`）允许平滑延长接管；**执行等价字段**（`micro_batch_size` / `grad_accum_steps`）在全局 `batch_tokens` 与 `sequence_len` 不变时放行跨显存档位续训；其余严格锁定。 |
| **`eval`** | `eval_every`, `eval_batches`, `sample_every`, `sample_prompts` | **监控字段**：续训可直接修改，不触发冲突报错。 |
| **`checkpoint`** | `save_every`（`-1` 表示仅结束时保存） | **监控字段**：续训可直接修改。 |

### 4.2 `DEFAULT_LOOP_OMNI_V4_PARAMS` 全部 `83` 键白名单完整字典

以下全部 `83` 个配置键逐一核验自 [`src/config.py`](../src/config.py)（凡在 `v0.4.0` 全几何封板后保留兼容旧快照/历史臂的键均已显式注明 `[历史兼容]`）：

| 功能分组（键数） | 配置键名 | 默认值 | 精确含义与范围说明 |
| :--- | :--- | :---: | :--- |
| **骨干拓扑与残差（5）** | `prelude_layers` / `core_layers` / `coda_layers` | `3` / `4` / `1` | 封板 `3+4+1` 单金字塔三明治各段层数（`L0–L2` Prelude、`L3–L6` Core、`L7` Coda）。 |
| | `loop_steps` | `4` | 标称循环深度 $R_{\text{nom}}$（决定 $N_{\text{eff}}$ 与定深评测默认圈数）。 |
| | `anchor_orth_decay` | `0.0` | 封板通过 `LoopOmniV4Config.__post_init__` 永久锁死 `0.0`（纯 Pre-Norm 残差）。 |
| **`KDA+` 与 `L0` 原文（7）** | `kda_rank` / `d_raw` | `128` / `128` | `KDA+` 低秩瓶颈维与全局共享 MQA 原文投影总维（`64k + 64v`）。 |
| | `m_max` | `1_000_000` | L1 单槽历史硬上限（封板逻辑上已取消人工短上限 `M_1`，设百万级等效无界）。 |
| | `raw_local_window` / `raw_top_slots` / `max_raw_tokens` / `raw_group_size` | `32` / `4` / `96` / `10` | `L0` 固定近距原词窗、历史展开 top-槽数、每查询总原文硬上限（`32 + 64 = 96`）与访存合并组宽（`10×96 ≤ 1024`）。 |
| | `raw_lambda_route` | `0.1` | 历史展开原文微注意的对数路由偏置系数（近距 `32` 词恒为 `0`）。 |
| **`L2` 热存与章页（12）** | `l2_page_size` / `l2_top_pages` | `16` / `16` | 关闭自适应时的定长页槽数；推理期两跳展开热页数（`4k` 训练配置常设 `4`，`1M–10M` 推理零参扩至 `16`）。 |
| | `enable_adaptive_l2_pages` | `True` | 开启 L2 零参步进方差在线几何凝聚切页（`False` 时退化定长 `16` 槽仍用 `GaussMax`）。 |
| | `l2_page_min_slots` / `l2_page_max_slots` | `4` / `32` | 凝聚章页的最小防碎片槽数 $c_{\min}$ 与最大尾延迟硬上限 $c_{\max}$。 |
| | `page_target_rate` / `page_warmup_rate` / `page_warmup_steps` | `0.0625` / `0.15` / `1000` | 热存开页率稳态目标（`1/16`，配合 `1/8` 冷槽达 `1/128`）、热身初值与线性退火步数。 |
| | `page_rand_open_prob` / `page_dual_lr` / `page_kp` / `page_gate_bias_init` | `0.005` / `0.03` / `1.0` / `-0.15` | `[历史兼容]` Plan A 旧版 `PageGate` / PI 遗留键，全几何封板下由一阶 $\tau_{\text{hot}}$ 替代但保留白名单防旧快照断链。 |
| **非对称 MoE（9）** | `moe_shared` / `moe_shared_dim` / `moe_routed_pc` / `moe_routed_dim` / `moe_pc_topk` | `1` / `512` / `8` / `384` / `2` | Prelude/Coda 均衡 MoE 规格（归一化 sigmoid 门控）。 |
| | `moe_core_shared_dim` / `moe_routed_core` / `moe_core_routed_dim` / `moe_core_topk` / `moe_core_unnorm_gate` | `1536` / `64` / `256` / `4` / `True` | Core 细粒度非对称 MoE 规格（宽共享主逻辑 + 64 窄副专家非归一化门控）。 |
| **静态事实表 `DynPKM`（5）** | `pkm_grid` / `pkm_key_dim` / `pkm_val_dim` / `pkm_topk` / `pkm_bias_lr` | `192` / `64` / `512` / `8` / `0.005` | `2 × 192² = 36,864` 槽产品键记忆网格、键维、值维、总命中槽数与平滑 `tanh` 均衡步长。 |
| **视觉与睡眠双翼（10）** | `vision_rope_base` | `100.0` | `VisionFrontendV4` 单帧双向 `2D Axial RoPE` 视觉专用基频。 |
| | `sleep_layers` / `sleep_mlp_mult` / `sleep_rope_base` | `2` / `2` / `10000.0` | `Sleep Prelude / Sleep Coda` 对称双向 1D-RoPE 层数、MLP 宽度倍率与基频。 |
| | `sleep_beta` / `sleep_max_steps` / `sleep_alpha_max` | `0.2` / `16` / `20.0` | 睡眠折价算力倍率、自然停机防死循环硬上限与 6 组塑性学习率上限。 |
| | `sleep_anchor_weight` / `sleep_ce_chunk` / `sleep_jvp_eps` | `0.7` / `512` / `1e-3` | 锚定 KL 防遗忘权重 $\lambda_{\text{anc}}$、分块解析 Softmax 块宽 $C$ 与 Clairaut-JVP 中央差分步长。 |
| **通用开关与重算（12）** | `tie_embeddings` / `grad_checkpoint` / `ckpt_mode` | `True` / `False` / `"none"` | 词表绑定开关、梯度重算总开关与 5 档选择性重算模式（`none / kda / deep3 / kda+deep3 / all`）。 |
| | `router_bias_lr` / `core_lr_scale` / `raw_drop_prob` / `fp8_core_moe_and_head` | `0.002` / `0.5` / `0.15` / `False` | MoE 路由偏置步长、Core 学习率倍率、训练期 `L0` Raw-Drop 概率与选择性 FP8 开关。 |
| | `enable_slot_compression` / `enable_core_skip` / `enable_raw_expand` / `enable_l2_fetch_gate` / `enable_multimodal` / `enable_sleep` | `True`×5 / `False` | 六大子系统独立功能开关（主预训默认 `enable_sleep = False` 以零算力旁路双翼，Phase 3A 元训时置 `True`）。 |
| **`LoopGate` 控制（7）** | `loop_max_steps` / `loop_target_depth` / `loop_warmup_depth` / `loop_warmup_steps` | `8` / `2.5` / `4.0` / `1000` | 清醒循环硬上限、稳态平均深度目标、热身初值与线性退火步数。 |
| | `loop_explore_prob` / `loop_dual_lr` / `loop_kp` | `0.05` / `0.03` / `1.0` | 对称梯形探针 STE 探索率 $\varepsilon$；后两项为 `[历史兼容]` PI 遗留键（封板由一阶牛顿 + 包络 KKT 接管）。 |
| **`L1` 冷存控制（7）** | `slot_target_rate` / `slot_warmup_rate` / `slot_warmup_steps` / `slot_s_cap_ratio` | `0.125` / `0.35` / `1000` / `4.0` | 冷存开槽率目标（`1/8`）、热身初值/步数与槽池容量预留倍率。 |
| | `slot_rand_open_prob` / `slot_dual_lr` / `slot_kp` | `0.02` / `0.03` / `1.0` | `[历史兼容]` 旧版 `SlotGate` 遗留键（封板由一阶 $\tau_{\text{cold}}$ 接管）。 |
| **冷→热带宽控制（6）** | `bw_target_rate` / `bw_warmup_rate` / `bw_warmup_steps` | `0.15` / `0.35` / `1000` | 精确 `VOI` 冷回查率目标（单金字塔 $T_{\text{bw}} = 25.5$）、热身初值与步数。 |
| | `bw_explore_prob` / `bw_dual_lr` / `bw_kp` | `0.05` / `0.03` / `1.0` | `[历史兼容]` 旧版 `FetchGate` 遗留键（封板由一阶 $\tau_{\text{bw}}$ 接管）。 |

*(注：前代归档架构 `DEFAULT_LOOP_OMNI_PARAMS` 含 `32` 键、`DEFAULT_LOOP_OMNI_V3_PARAMS` 含 `58` 键；规划中的 `v0.5.0` 将经 `MODEL_REGISTRY` 动态注册 `LoopOmniV5Config` 子键：`variant ∈ {"stateless_core", "sym_packer_wide_core"}`、`dynamic_k`、`dynamic_m`、`k_max = 8`、`m_max = 8`、`k_target = 4.0`、`m_target = 4.0`、`moe_block_cap = 6`、`boundary_route ∈ {"b2", "a"}`，零侵入改动 `src/config.py`。)*

---

## 五、公共库 `src/loop_omni/` 八大子包、契约类与优化器分组

重构完成并通过全仓 959 项零漂移验收的 [`src/loop_omni/`](../src/loop_omni/__init__.py) 采用 PEP 562 惰性导出（顶层严格零 `torch` 导入、零 `src.legacy` 依赖），由八个正交子包组成：

| 子包 | 权威入口与关键符号 | 核心职责与设计边界 |
| :--- | :--- | :--- |
| **`spec`** | [`spec.py`](../src/loop_omni/spec.py)：`OptimPolicy`, `ModelSpec`, `ProbeSpec`, `ArmSpec`, `TrainHooks`, `validate_compatibility`, `call_with_supported_kwargs`, `json_sanitize`, `atomic_write_json` | 全仓零 `torch` 不可变静态契约与原子无 NaN JSON 落盘工具，消除硬编码架构分支。 |
| **`kernels`** | [`kernels/__init__.py`](../src/loop_omni/kernels/__init__.py)：`KERNEL_REGISTRY`, `probe_all_kernels`, `compile_all_offline`, `assert_zero_spill`；5 核模块 [`fused_ops.py`](../src/loop_omni/kernels/fused_ops.py), [`kda_plus.py`](../src/loop_omni/kernels/kda_plus.py), [`slot_mha.py`](../src/loop_omni/kernels/slot_mha.py), [`moe.py`](../src/loop_omni/kernels/moe.py), [`pkm.py`](../src/loop_omni/kernels/pkm.py) + [`runtime.py`](../src/loop_omni/kernels/runtime.py) | 零第三方外依 NVRTC `.cubin` 核池与统一零溢出门禁（`sm_89` 实测 5 模块 `260` 变体全 `0 B` spill）。 |
| **`nn`** | [`norm.py`](../src/loop_omni/nn/norm.py), [`kda.py`](../src/loop_omni/nn/kda.py), [`slot_pyramid.py`](../src/loop_omni/nn/slot_pyramid.py), [`loop_gate.py`](../src/loop_omni/nn/loop_gate.py), [`moe.py`](../src/loop_omni/nn/moe.py), [`pkm.py`](../src/loop_omni/nn/pkm.py), [`multimodal.py`](../src/loop_omni/nn/multimodal.py), [`sleep.py`](../src/loop_omni/nn/sleep.py), [`init_priors.py`](../src/loop_omni/nn/init_priors.py), [`sampling.py`](../src/loop_omni/nn/sampling.py), [`packer.py`](../src/loop_omni/nn/packer.py) | 跨代可复用神经网络原语；`packer.py` 预置零 `torch` `BlockPlan` / `TokenPackerProtocol` / `MicroCodaProtocol` 供 `v0.5.0` 承接实现。 |
| **`optim`** | [`normuon.py`](../src/loop_omni/optim/normuon.py), [`param_groups.py`](../src/loop_omni/optim/param_groups.py), [`schedule.py`](../src/loop_omni/optim/schedule.py) | 真 5 步 Polar Express `NorMuon`、声明式 6 组 `OptimPolicy`（`muon_pc`, `muon_core`, `adamw_embed`, `adamw_ctrl`, `adamw_nodcy`, `adamw_mem_table`）硬白名单断言与零 `torch` WSD/余弦/线性调度。 |
| **`data`** | [`text_stream.py`](../src/loop_omni/data/text_stream.py), [`mm_stream.py`](../src/loop_omni/data/mm_stream.py), [`long_books.py`](../src/loop_omni/data/long_books.py), [`bundle.py`](../src/loop_omni/data/bundle.py) | 零丢弃多路文本流 `TokenStream`、原生三模态 `MMShardedDataset`、整本长书 `LongBookLaneStream` / `LongShortTokenScheduler` 与统一 `DataBundle`。 |
| **`probes`** | [`probes/__init__.py`](../src/loop_omni/probes/__init__.py)（`PROBE_REGISTRY` 15 项 + `run_probe_suite`）及 7 个专项探针模块（见 [benchmark-standard-v1.md](benchmark-standard-v1.md)） | 全仓统一评测协议与健康熔断判定内核，跨 `v0.4.0` 与 `v0.5.0` 零样板复用。 |
| **`engine`** | [`trainer.py`](../src/loop_omni/engine/trainer.py), [`dist.py`](../src/loop_omni/engine/dist.py), [`checkpoint.py`](../src/loop_omni/engine/checkpoint.py), [`cuda_graph.py`](../src/loop_omni/engine/cuda_graph.py), [`ablation.py`](../src/loop_omni/engine/ablation.py), [`preflight.py`](../src/loop_omni/engine/preflight.py) | 通用训练循环、DDP 通信压缩、分层原子检查点、多 `R` 共享池 CUDA Graph、多臂消融外壳与 Stage-0 预检。 |
| **`models`** | [`models/__init__.py`](../src/loop_omni/models/__init__.py)（`MODEL_REGISTRY`）、[`gpt.py`](../src/loop_omni/models/gpt.py)、[`loop_omni_v4.py`](../src/loop_omni/models/loop_omni_v4.py) | 声明式模型注册表与薄装配主模型（旧代 `v0.2.x` / `v0.3.0` 完全隔离于 [`src/legacy/`](../src/legacy/loop_omni_v3.py)）。 |

**6 组优化器硬边界速查（[`param_groups.py`](../src/loop_omni/optim/param_groups.py)）**：
- `muon_pc`（`1.0× η_muon, wd=0.1`）与 `muon_core`（`core_lr_scale× η_muon, wd=0.1`）：严格仅允许命中 `MUON_ALLOWED_LEAVES` 白名单的 2D/3D 骨干权重，严禁任何控制器、标量、Norm、卷积或零初始化睡眠教师头混入；
- `adamw_embed`（`adamw_lr_scale, wd=0.0`）：词表与输出头（`v0.5.0` 另收 `Q_seed / P_in / P_span / P_out`）；
- `adamw_mem_table`（`5× adamw_lr_scale, wd=0.0`）：`dyn_pkm.values.weight` 稀疏静态事实表，以 5 倍步长补偿稀疏曝光稀释；
- `adamw_ctrl`（`adamw_lr_scale, wd=0.01`）：2D 路由/控制/睡眠教师头（`w_loop`, `w_w`, `w_beta`, `router`, `dyn_pkm` 投影与子键、`coord_mlp`, `sleep_w_*`）；
- `adamw_nodcy`（`adamw_lr_scale, wd=0.0`）：全部 Norm、Bias、1D 深度卷积核与 0D/1D 标量控制参数（`w_loop_meta[3]`, `raw_alpha_loop`, `raw_w_beta_loop`, `sink_sigma`, `ssmax_gamma`, `theta_raw`, `beta0`, `beta1`；`v0.5.0` 另收 `WidthGate / mHC / q_pool / b_mem`）。

---

## 六、全仓探针指标键与历史实验臂代号总表

### 6.1 模型前向遥测键（`LoopOmniV4Model.last_probes` 与 DDP 归约口径）

源码核验自 [`loop_omni_v4.py`](../src/loop_omni/models/loop_omni_v4.py#L2626-L2694) 与 [`health.py`](../src/loop_omni/probes/health.py)：

| 遥测分组 | 精确指标键名 | DDP 归约规则与物理含义 |
| :--- | :--- | :--- |
| **循环深度与分模态活跃** | `depth_mean` / `loop_depth_mean`、`loop_depth_mean_{text,vis,aud}`、`loop_depth_hist`、`core_active_rate`、`core_active_rate_{text,vis,aud}`、`loop_rel_diff` | 分模态键通过 `_last_{core_active,loop_depth}_{num,den}` 执行**全局精确 token 加权 `SUM(num)/SUM(den)`**，缺失模态哨兵 `-1.0` 严禁混入均值。 |
| **三级情景记忆统计** | `slot_rate`、`slot_hard_rate_l2`、`slot_min_head_rate`、`slot_max_head_rate`、`slot_len_1_frac`、`slot_len_ge2_frac`、`page_rate`、`hot_pages_per_tok`、`avg_page_slots`、`fetch_rate`、`bw_slots_per_tok`、`raw_expand_ratio`、`g_raw_mean` | `slot_min_head_rate` 走 `MIN`、`slot_max_head_rate` 走 `MAX`，用于实时捕捉单头塌缩；其余走 `MEAN`。 |
| **预算目标与控制器态** | `target_{comp,cold,hot,bw}`、`tau_{cold,hot,bw}`、`b_ctrl_loop`（别名 `b_loop`）、`alpha_loop`、`loop_w_depth`、`loop_b_r0`、`lambda_loop`（别名 `lambda_loop_kkt`）、`w_beta_loop` | 全部须严格有限（非有限即触发 `HealthVerdict = critical` 熔断）。 |
| **`KDA+` 与多模态健康** | `kda_beta_e_max`、`kda_beta_e_gt1_frac`、`kda_state_norm_max`、`loop_attn_qk_std`、`vis_stem_rms`、`aud_stem_rms`、`slot_overflow_count`、`mm_skip_count`、`mm_active_count` | `*_max` 走 `MAX`（`kda_state_norm_max > 1e4` 触发 `critical`），`*_count` 走 `SUM`。 |
| **门控饱和红线** | `loop_gate_tanh_saturation_frac`、`loop_gate_ambiguous_frac`（及兼容旧零键 `{slot,page,fetch}_gate_tanh_saturation_frac`） | 热身后 `> 0.70` 报 `warn`、`> 0.90` 报 `redline`（`v0.4.0` 封板实测全程 `≡ 0.0000`）。 |
| **`v0.5.0` 新增动态键** | `mean_k_{text,vis,aud}`、`std_k_text`、`mean_m_{text,vis,aud}`、`std_m_text`、`va_to_text_boundary_active_rate`、`boundary_scanner_loss`、`scanner_ent_r2`、`width_gate_lambda`、`b_ctrl_width`、`width_gate_tanh_saturation_frac` | 已前置接入 [`pareto_and_mm.py`](../src/loop_omni/probes/pareto_and_mm.py) 与 [`health.py`](../src/loop_omni/probes/health.py)，供 `v0.5.0` 4 臂证伪直接消费。 |

### 6.2 `PROBE_REGISTRY`（15 项）核心输出指标键速查

| 注册探针名 | 所在模块 | 核心输出键名（详细公式见 [benchmark-standard-v1.md](benchmark-standard-v1.md)） |
| :--- | :--- | :--- |
| `val_bpb` / `rare_val_bpb` / `mm_bpb` | [`val_bpb.py`](../src/loop_omni/probes/val_bpb.py) | `val_bpb_full`, `val_bpb_body`, `delta_body_minus_full`, `body_start_idx`, `rare_val_bpb`, `rare_criterion`, `val_bpb_mm` |
| `long_books` / `longbook_carry` | [`longbook.py`](../src/loop_omni/probes/longbook.py) | `4096/16384/32768/65536` 下 `bpb` 与 6 桶 `buckets_bpb`（`0k..1k` 至 `32k..64k`）；`longbook_reset_bpb`, `longbook_carry_bpb`, `longbook_carry_gain` |
| `l2_diagnostics` / `kda_profile` | [`memory_l2.py`](../src/loop_omni/probes/memory_l2.py) | `scorer` (`gaussmax`/`aabb`), `active_heads`, `recall_at_4`, `recall_at_8`, `tightness_gap`, `avg_page_slots` (`aps`), `pages_per_head_mean`; `global_hl_{min,p10,p25,p50,p75,p90,max}`, `beta0_mean`, `long_mem_frac` |
| `pareto_4d` / `mm_r0` | [`pareto_and_mm.py`](../src/loop_omni/probes/pareto_and_mm.py) | 4 轴 `monotonic_non_increasing` 与 `{0.5, 1.0, 2.0}` 档位明细；`r0_frac_{text,vis,aud}`, `core_active_rate_*`, `loop_depth_mean_*`, `va_to_text_boundary_active_rate`, `mean_k_*`, `std_k_text`, `mean_m_*`, `std_m_text` |
| `copy` / `niah_2hop` / `niah_1hop` | [`copy_niah.py`](../src/loop_omni/probes/copy_niah.py) | `copy_{real32,gap24,gap120}_{nll,acc}`, `phase_balanced`; `niah_2hop_{nll,top1_acc,top5_acc}`, `niah_2hop_nll_gain_r1_to_r4`, `all_anchors_gt_local_window` |
| `health` | [`health.py`](../src/loop_omni/probes/health.py) | `status` (`ok`/`warn`/`redline`/`critical`), `warnings`, `redlines`, `criticals` |
| `b1_bench` / `idle_speed` | [`b1_bench.py`](../src/loop_omni/probes/b1_bench.py) | `ttft_ms`, `prefill_tok_per_sec`, `decode_tok_per_sec`, `peak_vram_res_gib`, `est_active_weight_mb_per_tok{,_bf16,_w4}`, `effective_bandwidth_gb_per_sec`; `mean/median/p10/p90_ms_per_step`, `t_eq_200m_ratio_vs_b0_mean` |

### 6.3 历代核心实验臂代号索引

| 阶段 | 实验臂代号 | 一句话定位与冻结证据/实验报告入口 |
| :--- | :--- | :--- |
| **Stage 01 基线 GPT** | `d4-100m`, `d4-100m-fp8`, `d12-200m`, `d12-10b` | 平台基准与 FP8 边界标定；`d12-10b` 为 135M 百亿词完训基线（[d4-100m](experiments/01-baseline-gpt/d4-100m-bf16-vs-fp8.md) · [d12-10b](experiments/01-baseline-gpt/d12-10b-pretrain.md) · [证据](evidence/legacy-gpt-and-50m/README.md)）。 |
| **Stage 02 50M 探针** | `v0.1.0`, `Arm 0..7c`, `v0.2.0 (Arm 7b)`, `v0.2.1 @ 0.21B/1.5B`, `zero_DynPKM` | 循环外推稳态、11 臂受控减法、VoI 上限标定与 `DynPKM` 因果证真（[v0.1/v0.2](experiments/02-loop-omni-50m/v0.1.0-50m-and-v0.2.0-ablation11.md) · [外推/VoI](experiments/02-loop-omni-50m/v0.2.0-50m-extrap-and-voi.md) · [v0.2.1](experiments/02-loop-omni-50m/v0.2.1-50m-dynpkm-1.5b.md)）。 |
| **Stage 03 `v0.3.0`** | `loop-omni-200m-v0.3.0-20b` | 198.98M 原生三模态 20B 完训与四大病灶定位（[实验报告](experiments/03-loop-omni-v0.3.0/v0.3.0-200m-20b-multimodal.md) · [证据](evidence/v030-200m-20b/README.md)）。 |
| **Stage 04a `v0.4.0` Phase 0 & Wave 1/2** | `C0/C1/C2`, `V4_pure_beta/anc025`, `B0`, `A0_copy`, `A0_stat`, `A0_decay_only`, `A1_polar_only`, `A1a_opt`, `A2_pareto`, `A3_latent`, `A4_tbtt`, `A4_multilane_reset`, `COMBO_w2`, `S0_random_sleep`, `S1_handwritten_surprise` | Phase 0 纯残差与梯形 STE 根治、Wave 1/2 11 臂效率与先验消融、正版 KDA+ 3 臂复验及睡眠先验对照（[Phase 0](experiments/04-loop-omni-v0.4.0/v0.4.0-phase0-ste-residual-and-kernels.md) · [Wave 1/2](experiments/04-loop-omni-v0.4.0/v0.4.0-wave1-wave2-efficiency-and-kda.md) · [Phase 3A](experiments/04-loop-omni-v0.4.0/v0.4.0-phase3a-sleep-teacher-jvp.md) · [证据](evidence/v040-efficiency-wave1-wave2/README.md)）。 |
| **Stage 04b `v0.4.0` 500M 九臂封板** | `ctrl_4k`, `tier1_32k_fixed_l2`, `tier1_32k_plan_a`, `tier1_64k_plan_a`, `tier1_32k_plan_a_v2`, `tier1_32k_plan_a_v3`, `tier1_32k_geo_v4`, `tier1_32k_p341`, **`tier1_32k_p341_v2`（封板终版）** | RTX 5090 500M 九臂演进、四路审计与全几何单金字塔封板（[前 6 臂](experiments/04-loop-omni-v0.4.0/v0.4.0-500m-tier1-plan-a-evolution.md) · [后 3 臂封板](experiments/04-loop-omni-v0.4.0/v0.4.0-500m-geo-single-pyramid-seal.md) · [证据](evidence/v040-ablation-500m/README.md)）。 |
| **Stage 05 `v0.5.0` 四臂证伪（规划）** | `arm0_v040` (`Base-v0.4.0`), `arm1_stateless` (`StatelessCore-4P`), `arm2a_fixed44` (`Fixed K=4, M=4`), `arm2b_dyn_km` (`Dyn-KM Route B2`) | 50M 清醒等参（`46.74M ±0.20%`）解耦写记忆与思考及动态 $K/M$ 证伪矩阵（详见 [roadmap-v0.5.0-and-rl.md](roadmap-v0.5.0-and-rl.md)）。 |
