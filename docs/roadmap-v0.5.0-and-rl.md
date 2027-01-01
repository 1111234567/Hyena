# `Loop-Omni v0.5.0` 定稿演进蓝图（动态 $K/M$ · 无态宽流核）与 `Phase 3B` / `1B–3B+` 后级联 RL 策略备忘

> **文档定位**：本页记录 `F:\model-training` 下一代核心架构 **`Loop-Omni v0.5.0`** 的演进蓝图、首轮 RTX 5090 四臂 50M 证伪裁决（[`v050-ablation-50m/README.md`](evidence/v050-ablation-50m/README.md)）与由此收敛的 **`v0.5.0-r2` 去输入切块净设计**，并收口归档 **`Phase 3B`（主动 REM 造梦与离线反思）** 及 **`1B–3B+` 后级联 RLVR / 多门控联合策略**前瞻备忘。
> - **首轮 50M 实测裁决快览（`2027-01-01`, commit `78c7230`, `408机` 1×RTX 5090 `¥1.82`）**：**`arm1_stateless`（去 Core 全部 `KDA+` 状态，`4L Prelude + 4L 无态 Core + 1L Coda`）硬 GO 全面反杀 `v0.4.0`**（`val_bpb_body 2.0049 vs 2.0680 = -0.0631 bpb`、长书 `2.47×`、2-hop 深度增益 `+32.5%`、训练快 `21.6%`、显存省 `20.7%`）；而下方 §2–§4 记载的**首版输入端强制切块方案**（`arm2a_fixed44 = 2.2633`、`arm2b_dyn_km = 2.2689`）已**触发硬 KILL**（`b1` 虽快 `2.14×/2.09×`，但输入强切 `K=4` 致 75% 词绕过 Prelude+Core 暴跌 `+0.26 bpb`），且实锤 `u_0` 耦合 `b_ctrl_loop` 锁死 `R=0`。据此下一轮确立 **`v0.5.0-r2`（见 §5.4）**：彻底砍掉输入切块与多词共用，保留 `arm1` 无态底座 + 单词 `1→M` 展开进宽工作记忆 Core + 出口不压缩直喂无态镜像 `Micro-Coda` 解多词 + 解耦 `u_0` 的 `R=0`（暂不叠单词多 KV 槽）。
> - **与已封板 `v0.4.0` 的严格隔离边界**：封板主线 [`design.md`](design.md) / [`loop_omni_v0.4.0_spec.md`](loop_omni_v0.4.0_spec.md) / [`models/loop_omni_v4.py`](../src/loop_omni/models/loop_omni_v4.py) 与全部 5 个 0-spill NVRTC 核源码（[`kernels/__init__.py`](../src/loop_omni/kernels/__init__.py)）**严格保持 0 行改动**；`v0.5.0` 独立落盘于 [`nn/packer.py`](../src/loop_omni/nn/packer.py)、[`models/loop_omni_v5.py`](../src/loop_omni/models/loop_omni_v5.py)、[`scripts/ablate_v050_50m.py`](../scripts/ablate_v050_50m.py)、[`test/test_v050_proto.py`](../test/test_v050_proto.py) 与实验报告 [`v0.5.0-design-and-post-core-oracle.md`](experiments/05-loop-omni-v0.5.0/v0.5.0-design-and-post-core-oracle.md)。
> - **前序实证与权威配套**：[`v0.4.0-500m-geo-single-pyramid-seal.md`](experiments/04-loop-omni-v0.4.0/v0.4.0-500m-geo-single-pyramid-seal.md) · [`v040-ablation-500m/README.md`](evidence/v040-ablation-500m/README.md) · [`v050-ablation-50m/README.md`](evidence/v050-ablation-50m/README.md) · [`terms-and-symbols.md`](terms-and-symbols.md) · [`benchmark-standard-v1.md`](benchmark-standard-v1.md) · [`reference.md`](reference.md)

---

## 一、演进动因：`v0.4.0` 封板实锤的双物理根因与架构解耦定稿

### 1.1 来自 `tier1_32k_p341_v2` 封板终版的干净实证

`Loop-Omni v0.4.0` 封板终版 `tier1_32k_p341_v2`（[`v040-ablation-500m/README.md`](evidence/v040-ablation-500m/README.md)）已彻底清零控制器与记忆工程侧的全部历史病灶：全 `1,913` 步 `loop_gate_tanh_saturation_frac ≡ 0.0000`、`L2 GaussMax` 达 `8/8` 头全活均衡与全系列最低 `tightness_gap = 4.253`、未见 `64k` 达全几何最佳 `1.1841`（近距 `0k..1k = 1.3026` 全 9 臂第一）、4D Pareto `4/4` 严格单调。

恰恰因为控制侧已绝对洁净，模型在步 `320..1040` 期间曾将视觉深度稳守在 `V ≈ 1.00–1.08` 圈，随后却在后半程**主动将已完全解耦的独立首圈截距 `b_r0` 推高至 `+1.63`**，令本身并无交叉熵监督（`target = -100`）的视觉与音频词元主动停留在 **`V = 1.99 / A = 2.11`** 圈（文本 `T = 2.64`），拒绝落回 `R = 0`。这从物理机理上钉死了两条无法在 `v0.4.0` 拓扑内根治的架构耦合根因：

1. **逐词 NTP 叠加浅旁路刚性矛盾**：逐词 Next-Token Prediction 迫使表面低信息虚词也必须直接预测高熵后继实词，而 `v0.4.0` 的 `R = 0` 路径仅剩 `3L Prelude + 1L Coda = 4` 层偏浅，令文本词难以安心停在 `R = 0`。
2. **Core 内 `L4–L6` 三层 `KDA+` 把“写跨时态记忆”与“逐词自适应思考”结构性捆绑**：因为 Core 内部自带三层跨时态 `KDA+`，无 CE 损失的视觉/音频块与简单前文即便不需要任何深层推理，也必须主动进入 Core 写入 `KDA+` 递推状态供下游文本词读取——于是反向梯度强迫 `LoopGate` 把无损失模态拉进深圈，并同步拖垮端侧 `batch = 1` 权重带宽。

### 1.2 `Loop-Omni v0.5.0` 一句话架构解耦定稿

为同时根治上述双物理根因，并将端侧 `batch = 1` 带宽效率与思考容量自由度推升至全新量级，`v0.5.0` 确立**零旁路对称单主干 + 动态 $K$（变长块跨度）+ 动态 $M$（自适应概念流宽度）**的完整解耦范式：

> **`Prelude 4L` 独占全部跨时态记忆写入（4L `KDA+` + `DynPKM #1` + 写入全网唯一 `SlotPyramid`）→ 微型因果 `BoundaryScanner`（动态 $K_b \in [1, 8]$，FP64 归一化前缀分桶）+ `WidthGate`（动态 $M_b \in [1, 8]$，无空洞前缀）+ 对称 `TokenPacker 1L` → 无跨时态宽流 `Core 4L`（`R = 0` 严格恒等穿透；`L4` 池化单口只读唯一金字塔 + 变宽 `CAP = 6` 块共享 MoE + `DynPKM #2`；`L5–L7` 无位置块内互看 + 块对角子 Birkhoff `SubBirkhoffMHC`）→ 对称 `Micro-Coda 2L`（`16×16` 双层零泄题掩码，零跨块 KV，精确自回归还原全序列）。**

```mermaid
flowchart LR
    IN["x [B,T], doc_id, mod_id"] --> SCAN["Branch 1: BoundaryScanner (37.5K)\nDWConv(k=4) + 3-Scale Blelloch EMA\n-> FP64 Normalized Prefix Bucket -> c_t (c_0=1)"]
    IN --> PRE["Branch 2: MultimodalFrontend + 4L Prelude\n(4L KDA+ + PC MoE + DynPKM #1) -> e_anchor"]
    PRE --> PYR["SlotPyramid.prepare_kv_cache(e_anchor)\n(Unique Pyramid: StepVar L1/L2 + GaussMax + VOI)"]
    SCAN & PRE --> WG["WidthGate (518p): Matryoshka Prefix M_b in 1..8"]
    WG & PRE --> PACK["TokenPacker 1L (Cross-MHA + doc mask + SwiGLU)\n-> H_0 [N_blk, 8, d]"]
    PACK --> LG["SplitLoopGate (R in 0..8, active-slot Frob norm)"]
    LG -->|"R = 0 (Identity Pass-Through)"| CODA["Micro-Coda 2L (16x16 Zero-Leak Mask, 0 Cross-Block KV)\n-> norm_f + tied lm_head -> Exact AR CE + Decoupled L_ent"]
    LG -->|"R >= 1 (1D Flattened Compaction S_tot)"| CORE["Stateless Wide Core 4L\nL4: Pooled Query @ e_b Read Pyramid + CAP=6 MoE + DynPKM #2\nL5-L7: Block MHA + SubBirkhoffMHC + CAP=6 MoE"]
    PYR -.->|"Read-Only @ query_pos = e_b"| CORE
    CORE --> CODA
```

---

## 二、动态 $K$（变长块跨度 $K_b \in [1, 8]$）：零未来泄题定理、`BoundaryScanner` 与 FP64 归一化前缀分桶

### 2.1 红队反证：为何必须彻底枪毙 `Exclusive-Open` 与后段依赖型分块

在动态分块设计中存在两类致命因果陷阱，必须从第一性原理彻底堵死：

1. **`Exclusive-Open` 回溯闭合必泄未来词且流式不可执行**：现役 `slot_cohesion_seal_v4` 在位置 $t$ 检测到 $\|k_t - \bar{k}_{\text{open}}\|_2 > \tau \sigma_k$ 时置 `b_open(t) = 1`，这等价于**回溯闭合前块于 $e_b = t - 1$**。若将其直接用作块切分，则当模型预测 $x_{e_b+1} = x_t$ 时，`Micro-Coda` 恰好位于新块首槽 $j = 0$ 并触发了一次新鲜 `Core` 计算——**这一边界事件本身直接向模型泄露了未见目标词 $x_t$ 具有大语义跳变**，扰动 $x_t$ 会改变预测 $x_t$ 的 logits（非零未来泄题），且 `batch = 1` 流式解码在尚未生成 $x_t$ 时根本无法判定是否闭合 $e_b = t - 1$。
2. **并行训练解耦必要条件（反串行定理）**：任何依赖 `Core` 或 `Micro-Coda` 输出（例如 `Micro-Coda` 词表熵 $H(P_{\text{Coda}})$）来决定块边界的方案，都会在训练期引入 $O(T / \bar{K})$ 步块间串行依赖（$T = 32\text{k}$ 退化为 8,000 步串行循环），彻底摧毁并行训练效率。因此闭合信号 $c_t$ **必须仅由进入 Core 之前的严格因果前段计算**。

### 2.2 严格因果 `Inclusive-Close` 零泄题定理与 Route B2 `BoundaryScanner`

定义严格因果闭合指示 $c_t = \mathcal{C}(x_{\le t}, \text{doc}_{\le t}, \text{mod}_{\le t}) \in \{0, 1\}$：当 $c_t = 1$ 时，**立刻闭合包含 $t$ 本身的确认块** $\mathcal{I}_b = [s_b, e_b] = [e_{b-1} + 1, t]$（$e_b = t$），立即执行 `Packer → Core`（金字塔查询位置硬锁 `query_pos = e_b`），产出块工作区 $H_b^{\text{final}}$ 交由 `Micro-Coda` 自回归预测后续词元 $y_{e_b} = x_{e_b + 1}, \dots, y_{e_{b+1} - 1} = x_{e_{b+1}}$。固定任意截断位 $t_{\text{cut}} \in [1, T - 1]$ 并任意扰动未来词 $x_{\ge t_{\text{cut}}}$：对任意 $t < t_{\text{cut}}$，全部 $c_0, \dots, c_t$ 仅依赖 $x_{\le t}$ 逐位不变，故 $t$ 所属确认块 $b$（满足 $e_b \le t < e_{b+1}$）与块内相对偏移 $j = t - e_b$ 与 $x_{t+1}$ 及 $c_{t+1}$ 完全独立，且 $H_b^{\text{final}}$ 仅依赖 $x_{\le e_b} \subseteq x_{\le t}$，因此预测 $x_{1 \dots t_{\text{cut}}}$ 的 logits 差恒等于 **`0.0`**。在语义时机上，`Inclusive-Close` 也更为优越：当高熵触发词 $x_t$（如 `=`、`:`、`\n`、新实体或 `<eoi>`）到达时，立即把 $x_t$ 打包进块并唤醒 `Core` 查金字塔，恰好在最需要深度思考的 $x_{t+1}$ 预测之前刷新工作区。

★ 首选主案 **Route B2（共享微型因果 `BoundaryScanner`，50M 仅 `37.5K` 参 / 8.3B W4 仅 `0.15 MB`）** 在进入 `Prelude` 与 `Packer` 之前并行运行，由脱钩词嵌入经因果深度卷积与三尺度精确关联扫描生成双源非负信息增量 $g_t$：

$$
\tilde{\mathbf{x}}_t = \operatorname{RMSNorm}\!\bigl(\operatorname{sg}(\mathbf{x}_{\text{embed}, t})\bigr), \qquad \mathbf{u}_t = W_{b1}\,\tilde{\mathbf{x}}_t \in \mathbb{R}^{64}, \qquad \mathbf{m}_{t}^{(s)} = (1 - \text{reset}_t)\,\gamma_s\,\mathbf{m}_{t-1}^{(s)} + (1 - \gamma_s)\,\mathbf{u}_t \quad (\gamma_s \in \{0.5, 0.85, 0.96\})
$$

$$
\mathbf{z}_t = W_{b2}\bigl[\operatorname{DWConv}_{k=4}^{\text{causal}}(\mathbf{u};\, \text{reset})_t \;;\; \mathbf{u}_t \;;\; \mathbf{m}_{t}^{(1)} \;;\; \mathbf{m}_{t}^{(2)} \;;\; \mathbf{m}_{t}^{(3)}\bigr] \in \mathbb{R}^{64}
$$

$$
\delta_t^{\text{vel}} = \frac{\|\mathbf{z}_t - \mathbf{z}_{t-1}\|_2}{\sqrt{\max(\sigma_{z}^{2,\text{ema}},\, 10^{-4})}}, \qquad \hat{H}_t = \operatorname{softplus}(\mathbf{w}_{\text{ent}}^\top \mathbf{z}_t + b_{\text{ent}}), \qquad g_t = \frac{1}{2}\,\delta_t^{\text{vel}} + \frac{1}{2}\,\frac{\hat{H}_t}{\bar{H}_{\text{ema}}}, \qquad \mathcal{L}_{\text{ent}} = \frac{1}{|\mathcal{V}_{\text{txt}}|}\sum_{t \in \mathcal{V}_{\text{txt}}} \bigl(\hat{H}_t - \operatorname{sg}(\ell_t^{\text{Coda}})\bigr)^2
$$

逐项说明上述三式中的每一个变量与运算：第一式中，$\mathbf{x}_{\text{embed}, t} \in \mathbb{R}^d$ 先经停梯度 $\operatorname{sg}(\cdot)$ 彻底阻断辅助熵损失回传污染共享词表 `wte` 与主干，再经 `RMSNorm` 与降维投影 $W_{b1} \in \mathbb{R}^{64 \times d}$ 得到紧凑特征 $\mathbf{u}_t$；三条不同时间尺度的因果指数移动平均 $\mathbf{m}_t^{(s)}$（衰减因子 $\gamma_s \in \{0.5, 0.85, 0.96\}$ 分别覆盖约 `2 / 7 / 25` 词窗长，文档重置位 $\text{reset}_t$ 处严格清零）在训练期通过 12 行向量化 Blelloch 关联扫描（Associative Scan）以 $O(\log T)$ 深度并行计算，数学上与 `batch = 1` 流式逐步递推 **100.000% 逐位等价**。第二式将同样严格遵守 `reset_mask` 的 4 抽头因果深度卷积输出、当前特征 $\mathbf{u}_t$ 与三尺度 EMA 特征拼接为 `320` 维向量，经 $W_{b2} \in \mathbb{R}^{64 \times 320}$ 映射为当前边界扫描状态 $\mathbf{z}_t \in \mathbb{R}^{64}$。第三式合成双源非负信息增量 $g_t \ge 0$：前项 $\delta_t^{\text{vel}}$ 将同段相邻特征步进速度除以持久化步进方差 EMA 标尺 $\sigma_z$，保证第 0 步随机初始化即具备无退化语义突变检测能力；后项 $\hat{H}_t > 0$ 由凸二次损失 $\mathcal{L}_{\text{ent}}$ 独立拟合 `Micro-Coda` 的真实脱钩词交叉熵 $\operatorname{sg}(\ell_t^{\text{Coda}})$（仅在有效文本集合 $\mathcal{V}_{\text{txt}}$ 上计算，归入独立 `adamw_decay` 学习率 `3e-3`），其贝叶斯最优极限精确等于条件香农熵 $\hat{H}_t^* = \mathbb{E}[-\ln P(x_{t+1} \mid x_{\le t}) \mid \mathbf{z}_t] = H(x_{t+1} \mid x_{\le t})$，以不足 `40K` 参数免去了 `BLT` 独立 `100M` 辅助熵模型，再除以熵均值缓冲 $\bar{H}_{\text{ema}}$ 与 $\delta_t^{\text{vel}}$ 按 `0.5 / 0.5` 等权合成无量纲信息增量 $g_t$。

### 2.3 FP64 归一化前缀分桶积分器（红队加固版：零 STE、零循环、消灭 `Block -1`）

为在零离散边界 STE、零序列循环、零新增 CUDA 核的前提下实现 $O(1)$ GPU 并行分块，同时彻底杜绝 `1M–10M` 超长上下文下的 FP64 尾数 ULP 精度漂移，采用**先除 $\tau_K$ 归一化至无量纲增量 $r_t \in [1/K_{\max}, 1.0]$ 再做段内 FP64 前缀分桶**的红队加固构造：

$$
\text{boundary}_t = (t = 0) \;\lor\; (\text{doc}_t \neq \text{doc}_{t-1}) \;\lor\; (\text{mod}_t \neq \text{mod}_{t-1}), \qquad r_t = \begin{cases} 0, & \text{boundary}_t \\ 1 / K_{\max}, & \neg\text{boundary}_t \land (\text{mod}_t \neq 0) \\ \operatorname{clamp}\!\bigl(g_t / \tau_K,\; 1 / K_{\max},\; 1.0\bigr), & \neg\text{boundary}_t \land (\text{mod}_t = 0) \end{cases}
$$

$$
S_t = \operatorname{cumsum}_{\text{FP64}}(r)_t - \operatorname{cumsum}_{\text{FP64}}(r)_{\text{last\_bnd}(t)}, \qquad q_t = \left\lfloor S_t + 10^{-9} \right\rfloor, \qquad c_t = \text{boundary}_t \;\lor\; (q_t > q_{t-1})
$$

$$
\ln\tau_K \leftarrow \operatorname{clamp}\!\Bigl(\ln\tau_K + \eta_K\bigl(r_{\text{close,txt}} - 1/\bar{K}_{\text{target}}\bigr),\; \ln 0.5,\; \ln(2 K_{\max})\Bigr), \qquad \tau_{K,\text{eff}} = \tau_K \cdot \beta_K
$$

逐项说明上述三式中的每一个变量与运算：第一式中，$\text{boundary}_t$ 识别序列起点、跨文档边界与跨模态切换位（含 `V/A → Text` 边界）；无量纲单位步长 $r_t$ 在边界位归零，在纯视觉/音频内部（$\text{mod}_t \neq 0$）精确锁死为 $1 / K_{\max} = 1/8$，在纯文本段将信息增量除以当前全局阈值 $\tau_K$ 后裁剪在 $[1/K_{\max}, 1.0]$ 区间内。第二式在 FP64 精度下计算段内累积信息量 $S_t$（利用 `last_bnd(t)` 扣除本段起点之前的前缀和，确保跨段/长流互不干扰），加微小浮点防抖偏置 $10^{-9}$ 后向下取整得整数桶编号 $q_t$，每当桶编号发生严格递增 $q_t > q_{t-1}$ 或遇到硬边界即触发闭合 $c_t = 1$。该构造同时在代数上锁死四项硬性质：① 因任意非边界位 $r_t \ge 1/K_{\max}$，任何连续 $K_{\max} = 8$ 个词必然跨越整数桶，绝对保证 $1 \le K_b \le 8$；② 纯 V/A 段内 $r_t \equiv 1/8$，故精确满块 $K_b \equiv 8$；③ 因为 $t = 0$ 强制 $\text{boundary}_0 = \text{True} \implies c_0 \equiv 1, e_0 = 0$，全序列 $\{0, \dots, T-1\}$ 被 $\bigsqcup_{b=0}^{N_{\text{blk}}-1} [e_b, e_{b+1}-1]$ **100% 精确无重叠覆盖**，直接消灭旧原型中复杂的 `Block -1`（`bos_concept / P_pre`）；④ 流式解码仅需维护一个 FP64 标量 `S_run` 与整型 `q_prev`，实测并行与流式 `c_t` **100.000% 逐位等价**。第三式在 `post_step()` 以一阶对数步更新 $\tau_K$ 将文本平均闭合率 $r_{\text{close,txt}}$ 稳控在 $1 / \bar{K}_{\text{target}} = 0.25$（$\bar{K}_{\text{target}} = 4.0$），推理期无需任何重训即可通过第 5 维硬件价格旋钮 $\beta_K$ 实时调节块粒度。

### 2.4 三条分块路由的诚实权衡对比（保留 Route A 20 行切换口）

| 评估维度 | **★ Route B2 (`BoundaryScanner`, 定稿首选)** | **Route A (Prelude 4L 边界 + Micro-Coda Stop-Commit, 备选开关)** | **Route B1 (逐词步进 Prelude 4L, 淘汰)** |
| :--- | :--- | :--- | :--- |
| **零未来泄题 / 边界 STE** | 严格 `0.0` / `0` 边界 STE | 严格 `0.0` / `0` 边界 STE（需加 1 个 BCE 止步头） | 严格 `0.0` / `0` 边界 STE |
| **训推边界一致性** | **100.000% 逐位等价**（训推共用同一模块） | ~92–95% 近似（2L 蒸馏 4L，需 10% 训练边界抖动免疫） | 100.000% 逐位等价 |
| **边界感受野深度** | 中高（4 抽头卷积 + 三尺度 ~50 词 EMA；深语义由 Prelude 出口 `WidthGate/LoopGate` 兜底） | 高（直接用 Prelude 末层 $e_t$ 跑同一分桶器） | 最高（精确 4L Prelude） |
| **`batch=1` Prelude 批摊薄** | **完全批摊薄 + 0 冗余试跑步**（`Scanner` 8.3B W4 仅 `0.15 MB`） | 批摊薄，但 $K_b < 8$ 时边界需多跑 1 步 Micro-Coda 判停 | **丧失批摊薄**（每词重读 `254 MB` Prelude，掉速 `-23%`） |
| **8.3B W4 `1M / 10M` 提速** | **`2.77×–3.37×` / `3.36×–4.23×`**（全场最快） | `2.72×–3.31×` / `3.32×–4.18×` | `2.11×–2.39×` / `2.77×–3.28×` |

*(注：若 50M 证伪中 Route B2 因浅层边界导致 `BoundaryScanner` 条件熵预测 $R^2 < 0.20$ 且掉点超阈值，可通过 20 行配置开关 `boundary_route = "a"` 即时切测 Route A 复判，绝不推翻公共框架。)*

---

## 三、动态 $M$（自适应概念流宽度 $M_b \in [1, 8]$）：`WidthGate`、块对角子 Birkhoff `mHC` 与 `CAP = 6` 块共享 MoE

### 3.1 `WidthGate`：有序 Matryoshka Prefix-$M$ 与零额外算力边界 $\pm 1$ 梯形探针 STE

动态 $K$ 解决的是“横轴时间粒度”，动态 $M$ 解决的是“纵轴单块思维带宽”。**`WidthGate`**（[`LoopGate`](../src/loop_omni/nn/loop_gate.py) 的同构孪生模块，仅 `518` 参）位于 `Packer` 入口，读取块内锚点均值 $\bar{\mathbf{e}}_b = \frac{1}{K_b}\sum_{t=s_b}^{e_b} \mathbf{e}_t$（脱钩球面归一化 + 因果 EMA 标准化，完全同构 `LoopGate r = 0`）与四维显式信息密度元数据 $\mathbf{z}_{\text{meta}, b} = \bigl[\ln(K_b / \bar{K}),\; \ln(1 + \bar{g}_b),\; \ln(1 + g_{e_b}),\; n_{\text{L1}, b} / K_b\bigr]^\top$（含块内 L1 几何开槽密度），以严格非正槽斜率生成单调无空洞前缀激活宽度 $M_b \in \{1, \dots, 8\}$：

$$
w_{\text{slot\_slope}} = -1.2\,\sigma(w_{M, 0}) \in (-1.2, 0), \qquad u_{b, m}^{\text{width}} = 4\tanh\!\left(\frac{\alpha_M\,z_{\text{std}, b}}{4}\right) + w_{\text{slot\_slope}}\cdot (m - 1) + b_{\text{ctrl}, M} - w_{\beta, M}\ln\beta_M \qquad (m \in \{1, \dots, M_{\max} - 1\})
$$

$$
M_b = 1 + \sum_{m=1}^{M_{\max}-1} \mathbb{I}\!\Bigl[\sigma\!\bigl(u_{b, m}^{\text{width}}\bigr) \ge 0.5\Bigr] \in \{1, \dots, 8\}, \qquad \mathcal{L}_{\text{budget}, M} = \beta_M\,\lambda_M\,\frac{1}{T_M}\sum_{m=1}^{M_{\max}-1} \sigma\!\bigl(u_{b, m}^{\text{width}}\bigr)
$$

逐项说明上述两式中的每一个变量与运算：第一式中，槽位 `0` 恒为激活基座槽以保每块至少携带 1 条概念向量，其余 7 条增量槽 $m \in \{1, \dots, 7\}$ 共享经 $4\tanh(\alpha_M z_{\text{std}, b} / 4)$ 压缩后的内容信息密度打分（将 $\bar{\mathbf{e}}_b$ 球面投影与四维元数据加权合并后标准化至零均值单位方差）；由于 $w_{\text{slot\_slope}}$ 经 Sigmoid 锁死于 $(-1.2, 0)$，槽级控制 logit 严格满足 $u_{b, 1}^{\text{width}} > u_{b, 2}^{\text{width}} > \dots > u_{b, 7}^{\text{width}}$，从代数上杜绝了任何“槽 2 关、槽 5 开”的空洞激活，确保激活集合永远是连续有序 Matryoshka 前缀 $\{0, \dots, M_b - 1\}$。第二式在训练期仅对当前前沿边界槽 $m \in \{M_b - 1, M_b\}$ 施加对称 $\varepsilon_M = 0.05$ 边界 $\pm 1$ 梯形探针 STE（5% 降 1 槽测去槽边际损、5% 增 1 槽测增槽边际收益），期望净增槽数严格为 $0.05(-1) + 0.05(+1) = \mathbf{0.000}$（零额外算力开销），并完全复用 `LoopGate` 同构的移出 AdamW 一阶牛顿阈值 $b_{\text{ctrl}, M}$（将文本均值控向 $\bar{M}_{\text{txt}} \to 4.0$）、包络定理 Ratio-of-EMAs 闭式 KKT 影子价 $\lambda_M$ 与第 6 维硬件价格旋钮 $\beta_M$。

`BoundaryScanner` 与 `WidthGate` 联手自然统一了**“单词裂变多槽”**与**“多词压入单槽”**两极形态：高熵逻辑拐点单词（如 `=`、桥接实体、转折标点）触发 $K_b = 1 \to M_b \in [6, 8]$ 获得最高 8 槽思维草稿宽流；低熵套话或纯视听段触发 $K_b \in [6, 8] \to M_b \in [1, 2]$，单维度即达成 **$64\times$ 连续动态工作区容量比**。同时，本轮**保持长期情景金字塔仍由 `Prelude` `e_anchor` 写入**（绝不用 $M_b = 1$ 的压缩块替代纯 V/A 块的金字塔写入，以免在下游文本提问前损失 $8\times$ 图像空间分辨率或破坏 `L0` 逐字复制）。

### 3.2 变长 `SubBirkhoffMHC`（块对角子 Birkhoff 投影）与双视图 1D 扁平 `CAP = 6` 块共享 MoE

宽流概念轨道在深循环（$R \to 8 / 16$）下必须保证混合残差严格双随机（谱范数 $\sigma_{\max} \le 1$）且绝不把已置零的非激活槽 $\{M_b, \dots, 7\}$ 的信号串扰进激活槽 $\{0, \dots, M_b - 1\}$。为此，为 Core `L5–L7` 的每个注意力与 MoE 子层维护一张共享 FP32 对数矩阵 $A_\ell \in \mathbb{R}^{8 \times 8}$（初值 $3.0 I_8 - 0.5(\mathbf{1}\mathbf{1}^\top - I_8)$），每子层仅做 **1 次** 预计算生成 `[8, 8, 8]` 块对角子 Birkhoff 查找表 $P^{(m)}$（耗时 `< 2 μs`），并在块共享 MoE 中将所有重算子压实为零填充 1D 视图 `H_flat [S_tot, d]`：

$$
P^{(m)} = \operatorname{Sinkhorn}_{12}\!\left(\begin{pmatrix} \exp\bigl(A_\ell[:m, :m]\bigr) & \mathbf{0} \\ \mathbf{0} & I_{8-m} \end{pmatrix}\right) = \begin{pmatrix} P_{\text{act}}^{(m)} & \mathbf{0} \\ \mathbf{0} & I_{8-m} \end{pmatrix} \in \mathcal{B}_m \oplus I_{8-m}, \qquad H_{\text{out}} = P^{(M_b)} H_{\text{in}} + \operatorname{AnchorRMSNorm}\!\Bigl(F_\ell\bigl(\operatorname{AnchorRMSNorm}(H_{\text{in}}; 1)\bigr);\; \beta_{\text{dl}}\Bigr)
$$

$$
\mathbf{S}_{\text{raw}} = \sigma\!\bigl(W_{\text{router}}[H_{\text{flat}};\, \Delta H_{\text{flat}}]\bigr) \in (0, 1)^{S_{\text{tot}} \times E}, \qquad \mathbf{S}_{\text{sel}} = \mathbf{S}_{\text{raw}} + \mathbf{b}_{\text{exp}}, \qquad I_{\text{blk}} = \operatorname{TopK}_{\text{CAP}}\!\left(\max_{0 \le m < M_b} \mathbf{S}_{\text{sel}}[b, m, :]\right) \in \mathbb{Z}^{N_{\text{act}} \times \text{CAP}}
$$

逐项说明上述两式中的每一个变量与运算：第一式中，对每个可能宽度 $m \in \{1, \dots, 8\}$ 仅在左上角 $m \times m$ 子块内执行 $S_{\text{sk}} = 12$ 步 Sinkhorn-Knopp 行列交替归一化，右下角严格保持 $(8 - m) \times (8 - m)$ 单位阵且非对角块恒为零矩阵；本机 Python 数值验证表明，全 $m \in [1, 8]$ 非激活泄漏 `off_leak ≡ 0.0`、$m = 1$ 精确恒等 `1.000000`、初始化下 $\sigma_{\max} = 1.000000$、即使施加 `+0.8N` 强非对称扰动 $\max_m \sigma_{\max} \le 1.0010$，彻底根绝深循环发散与跨槽串扰。第二式刻画**双视图 + 变宽 `CAP = 6` 块共享 MoE**：极廉价的块内 `[8×8]` MHA、`bmm(P_blk, H_pad)` 与 `L4` 池化走定宽视图 `H_pad [N_act, 8, d]`；全部重算子（`Packer` `wo/SwiGLU`、`Core` 全部 `QKV/O`、`DynPKM #2` 与 4 层 `Core MoE`）全部压实为零无效槽浪费的 `H_flat [S_tot, d]`（$S_{\text{tot}} = \sum_{i=1}^{N_{\text{act}}} M_i$）。路由先在 `[S_tot, d]` 上计算亲和分 $\mathbf{S}_{\text{sel}}$，散入 `[N_act, 8, E]`（无效槽填 $-\infty$）后沿激活槽取最大值选出每块封顶 $\text{CAP} = 6$ 的共享专家池 $I_{\text{blk}}$，再由每条激活概念槽在所属块 6 专家池内各自选取 `Top-4`（`unnorm_gate = True`）并**零改动直调现役 0-spill `fused_moe_dispatch_swiglu_nvrtc`**——从而当 $M_b = 1$ 时自动只激活 4 专家，当 $M_b \in [4, 8]$ 时块内专家并集严格封顶 6 专家，彻底压灭 8.3B 宽流解码的专家并集读流爆炸。

---

## 四、对称 `TokenPacker 1L`、无态宽流 `Core 4L`、`Micro-Coda 2L` 与纯 V/A 三轴塌缩

### 4.1 打包、单口只读金字塔、`SplitLoopGate` 恒等穿透与双层零泄题解包方程

完整端到端前向由三个严格因果、零跨块状态的对称算子串联：

$$
\tilde{E}_b = \operatorname{AnchorRMSNorm}(E_b + P_{\text{in}}[:K_b]), \qquad H_b^{(0)}[:M_b] = \operatorname{Packer}_{1\text{L}}\!\bigl(Q_{\text{seed}}[:M_b],\; \tilde{E}_b;\; \mathbb{I}[\text{doc}_k = \text{doc}_{e_b}]\bigr)
$$

$$
\mathbf{q}_{\text{blk}, b} = \sum_{m=0}^{M_b-1} \operatorname{softmax}_{m < M_b}(w_{\text{qpool}})_m\, H_{b, m}^{(r)}, \qquad \Delta H_{b, m}^{\text{mem}} = \sigma\!\bigl(W_{\text{mgate}} H_{b, m}^{(r)} + \mathbf{b}_{\text{mem}, m}\bigr) \odot \mathbf{o}_{\text{mem}}(\mathbf{q}_{\text{blk}, b};\, \text{query\_pos} = e_b)
$$

$$
\text{rel\_dh}_b^{(r)} = \frac{\bigl\|\Delta H_{b, :M_b}^{(r)}\bigr\|_F}{\bigl\|H_{b, :M_b}^{(r)}\bigr\|_F + 10^{-6}}, \qquad H_b^{\text{final}} = \begin{cases} H_b^{(0)}, & R_b = 0 \text{（严格恒等穿透，零独立旁路）} \\ H_b^{(R_b)}, & R_b \ge 1 \end{cases}
$$

$$
Z_b^{(0)} = \Bigl[\, H_b^{\text{final}} \in \mathbb{R}^{8 \times d} \;\Big\|\; X_{b+1} + P_{\text{out}}[:L_b^{\text{out}}] \in \mathbb{R}^{L_b^{\text{out}} \times d} \,\Bigr], \qquad M_{\text{coda}}(q, k) = \begin{cases} \mathbb{I}[k < M_b], & 0 \le q < 8 \text{（概念行严禁看 AR 列）} \\ \mathbb{I}[k < M_b \land \text{doc}_{p_j} = \text{doc}_{e_b}] \lor \mathbb{I}[8 \le k \le q \land \text{doc}_{p_j} = \text{doc}_{p_i}], & q = 8 + j \end{cases}
$$

逐项说明上述四式中的每一个变量与运算：第一式为 1 层无 MoE 稠密打包器 `TokenPacker 1L`：输入块锚点片段 $E_b = e_{\text{anchor}}[s_b : e_b + 1]$ 叠加相对块尾位置编码 $P_{\text{in}}$（长度 `<= 8`），以可学概念种子 $Q_{\text{seed}}[:M_b]$ 执行跨文档屏蔽（$\text{doc}_k = \text{doc}_{e_b}$）交叉注意 + Post-SDPA Gate + 1D 压实 `SwiGLU`，输出概念初态 $H_b^{(0)}$（非激活槽 $m \ge M_b$ 严格置零）。第二式为无态宽流 Core 首层 `L4` 的**池化单口只读金字塔接口**：仅对激活槽 $m < M_b$ 做 masked softmax 权重池化得到单汇聚查询向量 $\mathbf{q}_{\text{blk}, b} \in \mathbb{R}^d$，硬锁因果查询位 `query_pos = e_b` 读出全局唯一 `SlotPyramid`（相比 `v0.4.0` 直接削减约 `4×` 查询量，且 `L0` 调整为 `W_local = 48, max_raw_tokens = 96`（严守 `MAX_RAW_CAP = 96` 留在 0-spill NVRTC 核内同时加宽近距窗 50%）），再经槽专属内容门控将读出向量 $\mathbf{o}_{\text{mem}}$ 按需分配回 $M_b$ 条轨道；随后 `L5–L7`（3 层）仅做无位置编码的块内 `[M_b × M_b]` 互看 MHA + `SubBirkhoffMHC` + 变宽 `CAP = 6` `Core MoE`，彻底清零 Core 内全部 `24` 份 `KDA+` 跨时态状态。第三式为块级 `SplitLoopGate` 的防抵消红队加固与恒等穿透契约：相对变化幅值 $\text{rel\_dh}_b^{(r)}$ 对全部激活槽 $m < M_b$ 计算**整体 Frobenius 范数比**而非先均值再取范数（防止多条概念槽反向更新在求均值时相互抵消导致假停机）；当 `want_0 = False`（$R_b = 0$）时严格执行 $H_b^{\text{final}} \equiv H_b^{(0)}$ 原样透传至 `Micro-Coda`。第四式为 2 层稠密无 MoE、零跨块 KV 的镜像解包器 `Micro-Coda 2L`：输入拼接 $H_b^{\text{final}}$ 与块尾起自回归输入 $X_{b+1} = [\mathbf{x}_{\text{embed}, e_b}, \dots, \mathbf{x}_{\text{embed}, e_{b+1}-1}]$（$L_b^{\text{out}} = K_{b+1} \in [1, 8]$），双层零泄题掩码 $M_{\text{coda}}$ **死锁概念行 $q \in [0, 7]$ 只能互看激活概念列 $k < M_b$ 而严禁看 AR 列 $k \ge 8$**（既杜绝第 2 层经概念槽反泄未来词，又使 `batch = 1` 推理时两层概念 KV 每块仅算 1 次并缓存复用全部 $1 \dots K_{\max}$ 步！），末层 `SwiGLU` 仅在真实 `[B*T, d]` AR 位置运行，1:1 归位 `[B, T, d]` 后接 `norm_f` 与绑定 `lm_head` 计算 100% 精确自回归交叉熵。

### 4.2 纯视觉/音频块三轴同时自发塌缩证明与 `V/A → Text` 边界瞬醒

在 `v0.5.0` 彻底剥离 Core 与 Micro-Coda 的全部跨块状态后，纯视觉/音频块在**无需任何手工特判规则**的情况下，于数学上必然同时塌向最优节能点 $(K_b \equiv 8,\, M_b \to 1,\, R_b \to 0)$：
1. **横轴 $K_b \equiv 8$**：纯 V/A 段内 `boundary_t = False` 且 `mod_t != 0`，FP64 归一化分桶器锁定 $r_t \equiv 1 / K_{\max} = 1/8$，确定性满块打包 $K_b \equiv 8$；
2. **纵轴 $R_b \to 0$ 与宽轴 $M_b \to 1$**：纯 V/A 块下方全部自回归目标均为 `target = -100`，且因 Core 与 Micro-Coda 均无任何跨块递归态或跨块 KV，反向梯度恒有 $\partial \mathcal{L}_{\text{CE}} / \partial H_b^{\text{final}} \equiv \mathbf{0}$；于是 `LoopGate` 与 `WidthGate` 在纯 V/A 块上仅受正 KKT 预算惩罚梯度 $\frac{\lambda}{T} p(1 - p) > 0$ 单向推动，自发塌向 $R_b \to 0$（恒等穿透零进 Core）与 $M_b \to 1$（单槽极简打包）；
3. **`V/A → Text` 边界瞬间唤醒**：当 `<eoi>` 或首个文本词抵达时，`mod_t != mod_{t-1}` 触发严格因果 `boundary_t = True` $\implies c_t = 1$ 立刻封块并唤醒 `WidthGate / LoopGate`，`L4` 于 `query_pos = t` 单次读出 `Prelude 4L` 已无损写入金字塔的全部 V/A 细粒度特征。

### 4.3 5 核零改契约、同步账与 RTX 4060 Ti 8.3B W4 `batch = 1` 物理带宽实账

- **100% 零改动复用现有全部 5 个 0-spill NVRTC 核**：[`kernels/kda_plus.py`](../src/loop_omni/kernels/kda_plus.py) 跑 `Prelude 4L`、`[B, T, d]`；[`kernels/slot_mha.py`](../src/loop_omni/kernels/slot_mha.py) 原生接受 `query_indices [B, Q_max]`（无效位 `-1`）；[`kernels/moe.py`](../src/loop_omni/kernels/moe.py) 直吃 `[S_tot, d]` + `CAP = 6` 约束 `Top-4`；[`kernels/pkm.py`](../src/loop_omni/kernels/pkm.py) 直吃 `[1, S_tot, d]`；[`kernels/fused_ops.py`](../src/loop_omni/kernels/fused_ops.py) 吃全部 Norm 与 Vocab-Tiled CE。
- **训练与流式同步实账**：训练 Eager 每微批仅约 `~4` 次微秒级压实 `nonzero()`（合计 `< 0.05 ms / 1,080 ms = 0.004%`），换取 MoE / `DynPKM` 零填充浪费；`batch = 1` 流式推理（`B = 1, N_act = 1`）按 4 个静态槽宽桶 $M \in \{1, 2, 4, 8\}$ 捕获静态 CUDA Graph（图显存 `< 4 MB`），实现**全程 0 `.nonzero()`、0 DtoH 同步**。
- **RTX 4060 Ti 8GB（`240 GB/s` 实效带宽）8.3B W4 `batch = 1` 物理带宽外推账**（严格计入 `lm_head`、热页表与块共享 MoE 并集读取）：

| 8.3B W4 `batch = 1` 物理场景 | 架构方案 | 均词读流 (`MB/tok`) | 块耗时 (`ms`) | 有效吞吐 `tok/s`（相对 `v0.4.0`） |
| :--- | :--- | :---: | :---: | :---: |
| **`1M` 上下文**（`LM FP8 = 134.2 MB`） | `v0.4.0 Base` (`K=1, M=1, R=4.0, U=4`) | `1,566.2` | `6.53` | `153.2` (`1.00×`) |
| | `v0.5.0 Fixed` (`K=4, M=6, CAP=6, R=4.0`) | `641.0` | `10.68` | `374.4` (`2.44×`) |
| | `v0.5.0 Dyn-KM Route A` (`Stop-Commit`) | `473–575` | `9.58–9.85` | `417–508` (`2.72×–3.31×`) |
| | **★ `v0.5.0 Dyn-KM Route B2`**（$\bar{K}=4..5, \bar{M}=3.5..4, \bar{R}=3.2..3.5$） | **`464.6–564.7`** | **`9.41–9.68`** | **`425.0–516.6` (`2.77×–3.37×`)** |
| **`10M` 上下文**（`LM FP8`） | `v0.4.0 Base` vs **★ `Dyn-KM Route B2`** | `2,808` → **`663–836`** | `11.7` → `13.9` | `85.5` → **`287–362` (`3.36×–4.23×`)** |
| **`1M` 上下文**（`LM W4 = 67.1 MB`） | `v0.4.0 Base` vs **★ `Dyn-KM Route B2`**（$\bar{K}=5$） | `1,499` → **`397.5`** | `6.25` → `8.28` | `160.1` → **`603.8` (`3.77×`)** |
| **纯 V/A 视听流掠过** | `v0.4 (R=2.0)` vs `Fixed(K=4, R=0)` vs **★ `Dyn-KM(K=8, M=1, R=0)`** | `843.1` → `85.5` → **`42.8`** | — | **`19.7×` 带宽提速** |

---

## 五、四臂 50M 证伪实验矩阵、硬 GO/KILL 判据与 Post-Core Oracle 策略

### 5.1 严格清醒等参 4 臂矩阵（`46.74M ± 0.20%`，RTX 4060 Ti `~1.65 h` 一次定音）

为把“去 Core 跨时态 `KDA+`”、“对称打包宽流范式”与“动态 $K + M$ 纯净增量”三因素彻底解耦，采用 4 臂完整矩阵（共用同一 `SymPackerWideCoreV5Model` 类，`Arm 2a` 仅置 `dynamic_k = False, dynamic_m = False`）。统一对齐 **`Arm 0` 清醒可训参 `46,735,119`**（严禁对齐含 `2.96M` 冻结睡眠翼的总参 `49.69M`），统一开启架构中立的 `A0_stat`、关闭绑拓扑的 `A0_copy`，训练流取真实多模态 `data/derived/loop-omni-v0.4.0-books-mm`（`vis_ratio = 0.15, aud_ratio = 0.10`, `multi_lane_text = True`），`1,200` 步（`19.66M tok/臂`, `B = 4, T = 1024, grad_accum = 4`, `NorMuon lr = 0.008`, `WSD warmup = 200 / decay = 240`, `ckpt_mode = "deep3"`）：

| 实验臂代号 | 结构配置 | 清醒可训总参（相对 Arm 0） | 非嵌入清醒参 | 预计均步耗时 | 1,200 步含全探针 | 峰值显存 (`res`) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **`arm0_v040`** | 封板 `v0.4.0`（`3+4+1` 单金字塔，`E = 32`） | **`46,735,119`** (`+0.000%`) | `29,957,903` | `~1.18 s/step` | `~26 min` | `2.5–3.5 GiB` |
| **`arm1_stateless`** | `4L Prelude` + 无跨时态 Core (`3L SwiGLU(384)`, `E = 28`) + `1L Coda` | **`46,753,511`** (`+0.039%`) | `29,976,295` | `~0.95 s/step` | `~21 min` | `2.3–3.1 GiB` |
| **`arm2a_fixed44`** | `SymPackerWideCore` 严格等算力固定块（`K = 4, M = 4, E = 26, CAP = 6`） | **`46,787,917`** (`+0.113%`) | `30,010,701` | `~1.03 s/step` | `~22 min` | `2.7–3.4 GiB` |
| **`arm2b_dyn_km`** | **★ `Dyn-KM Route B2`**（$K_b \in [1,8]\,\bar{K}=4,\; M_b \in [1,8]\,\bar{M}=4,\; E=26, \text{CAP}=6$） | **`46,828,796`** (`+0.200%`) | `30,051,580` | **`~1.08 s/step`** | **`~24 min`** | **`2.8–3.6 GiB`** |
| **4 臂总计** | 含 11 项 GPU 单测 + `batch = 1` 实测 | **对齐 `±0.20%`** | **对齐 `±0.31%`** | — | **`~1.65 h (< 2h)`** | **`<= 3.6 GiB`** |

*(优化器归组契约：`V5_OPTIM_POLICY` 令 `BoundaryScanner` 2D 权重走独立脱钩 `adamw_decay (lr = 3e-3)`，`WidthGate / SubBirkhoffMHC / q_pool / b_mem` 归 `adamw_nodcy (wd = 0)`，`Q_seed / P_in / P_span / P_out` 归 `adamw_embed (wd = 0)`，骨干 2D/3D 矩阵维持 `muon_pc / muon_core` 硬白名单断言。)*

### 5.2 开跑前 11 项必过硬核单测与硬 GO / KILL 判据

开跑前须 100% 通过 `test/test_v050_proto.py` 全部 **11 项单测**：① 四臂清醒等参 `±0.3%`；② 任意截断位 $t_{\text{cut}}$ 扰动 $x_{:, t_{\text{cut}}:}$ 对 $t < t_{\text{cut}}$ logits 差 **`== 0.0`**（严格零未来泄题）；③ 并行 FP64 分桶与 `batch = 1` 流式 `BoundaryScanner` 边界 **100% 逐位一致**；④ 全 $m \in [1, 8]$ `SubBirkhoffMHC` $\sigma_{\max} \le 1.002$ 且非激活泄漏 `== 0.0`；⑤ 纯 V/A 段 $K_b \equiv 8$ 且 $\partial \mathcal{L}_{\text{CE}} / \partial H_b^{\text{final}} \equiv \mathbf{0}$；⑥ 三/四臂 `val_bpb` 有效掩码逐位恒等；⑦ Arm 1 1D 扁平压实与未压实数值等价；⑧ `R = 0` 恒等穿透、`CAP = 6` 专家并集 $\le 6$ 且梯度有限；⑨ 三变体 `batch = 1` 流式解码等价（含非整除长度 prompt）；⑩ `run_preflight` 与 `OptimPolicy` 100% 覆盖；⑪ 已有 `v0.4.0` 黄金零漂移单测 8/8 零破坏。

四臂在 `step ∈ {0, 400, 800, 1200}` 统一执行 [`benchmark-standard-v1.md`](benchmark-standard-v1.md) 全套探针（`val_bpb_body / full / rare`、`mm_r0`、`copy_real32/gap24/gap120`、`2-hop NIAH (A→B→C)`、`longbook_carry`、`b1_bench`），生死判据如下：

| 靶向实验臂 | **硬 GO 门槛（须全部满足）** | **硬 KILL / 自动分诊线（触发任一即执行分诊）** |
| :--- | :--- | :--- |
| **`arm1_stateless`** vs `arm0_v040` | ① `Δval_bpb_body <= +0.015`；② `copy / 2-hop NIAH` 不劣于 Arm 0 超 `15%` 且 `longbook_carry_gain >= Arm 0`；③ 训练墙钟快 **`>= 12%`**；④ 多模态 `loop_depth_mean_{vis,aud}` 较 Arm 0 降 **`>= 0.50`** 圈且低于文本。 | ① `Δval_bpb_body > +0.030`；② `copy_gap120 / 2-hop NIAH / longbook_carry` 跌 `> 25%` → 说明 Core 不能彻底 0 `KDA+`，至少留 1 层；③ 视听深度仍锁 `~2.0` → 检查残余 `1L Coda KDA+` 拉扯（由 Arm 2a/2b 裁决）。 |
| **`arm2a_fixed44`** vs `arm1` & `arm0` | ① `Δval_bpb_body <= +0.015 vs Arm 1`（且 `<= +0.020 vs Arm 0`）；② `2-hop NIAH` 无显著退化且 `R = 1 → 4` 具正收益；③ 纯 V/A 自发 `r0_frac_{vis,aud} >= 0.60` 且 `V/A→Text` 边界活跃；④ `batch = 1` `tok/s >= 1.6× Arm 0` 且 Core `MB/tok` 降 `>= 2.0×`。 | ① 若 `Arm 2a` 与 `Arm 2b` 双双劣于 `Arm 1` 超 `+0.030 bpb` → 立即止损退回 `Arm 1 + 轻量 Coda`；② 若 `2-hop NIAH` 显著落后 `Arm 1` → 将 `L4` 单汇聚查询口扩为 2 口再测；③ 若 `batch = 1` 提速 `< 1.3×` → 取消宽流块主干。 |
| **★ `arm2b_dyn_km`** vs `arm2a_fixed44` & `arm0` | ① `val_bpb_body <= Arm 2a - 0.005`（或持平 `<= +0.005` 且 **`rare_val_bpb` / `2-hop NIAH` 显著反超 `>= 0.015`**）且 `<= Arm 0 + 0.015`；② `BoundaryScanner` 验证集条件熵预测 $R^2 \ge 0.35$，且文本分布非退化（`std_k_text >= 1.2`, `std_m_text >= 1.0`）；③ 纯 V/A 达 **`mean_k_va = 8.0`, `mean_m_va <= 1.5`, `r0_frac_va >= 0.70`** 且 `V/A→Text` 边界高活；④ `batch = 1` `tok/s >= 1.8× Arm 0` 且步时 `<= 1.15 s/step`。 | ① 若 `Arm 2b` 劣于 `Arm 2a` 超 `+0.015 bpb` 且 `R^2 < 0.20` → 用 20 行开关切测 **Route A** 单臂 `+25 min` 复判；② 若 `M_b` 塌为单值且 `WidthGate` 无收益 → 固定 $M = 4$ 仅留动态 $K$；③ 若双双不敌 `Arm 1` 超 `+0.030` → 止损退回 `Arm 1`。 |

### 5.3 Post-Core 写回 Oracle 探针策略（零阻塞、零浪费）

关于“仅由 `Prelude` 写入金字塔 vs 由 `Core` 终态写回金字塔”的理论上限差值，经实盘核查本机 `runs/v040_ablation_500m/tier1_32k_p341_v2/` 下仅有日志与冻结汇总 JSON，而 200M 权重 `step_001907.pt` 留存在 AutoDL 西北 B AutoFS。因此采取**两步零阻塞策略**：
1. **第一步（本机 ¥0 先跑）**：不等待云端开机，直接在本机 RTX 4060 Ti 跑完 4 臂 50M 证伪实验（`~1.65 h`）；完训后利用本地现成 `final.pt` 零成本顺手跑 2-Pass Post-Core 写回 Oracle 探针；
2. **第二步（按需云端终裁）**：仅当 50M 实测证实 `Prelude`-only 写金字塔在 `2-hop NIAH` 或长距复制上确实暴露不可忽视的上限缺口时，才花约 `¥0.8` 租单卡西北 B RTX 5090 对 `step_001907.pt` 补跑 15 分钟 64k Post-Core Oracle 终裁，避免无谓云端冷启开销。

### 5.4 首轮 50M 云端实测终裁与 `v0.5.0-r2` 去输入切块净设计收敛（`2027-01-01`）

首轮四臂 50M 证伪实验已在 AutoDL `408机`（`1×RTX 5090 32GB`, commit `78c7230`, `31m 22s`, `¥1.82`）完整跑通并冻结归档（[`evidence/v050-ablation-50m/README.md`](evidence/v050-ablation-50m/README.md)，完整数据表与根因解剖见 [`v0.5.0-design-and-post-core-oracle.md`](experiments/05-loop-omni-v0.5.0/v0.5.0-design-and-post-core-oracle.md) §7）：

1. **`arm1_stateless` 硬 GO 胜出**：去 Core 全部 `KDA+` 状态（`4L Prelude + 4L 无态 Core + 1L Coda`）以 `val_bpb_body = 2.0049` 全面反杀 `arm0_v040`（`2.0680`，**`-0.0631 bpb`**）、`rare_val_bpb = 1.4926`、`copy_real32 = 34.38%`、唯一攻破 `copy_gap24`（`2.08%`）、`niah_2hop R1→R4` 增益 `+0.3048`（`+32.5%`）、`longbook_carry_gain` 达 `2.47×`，且训练提速 `21.6%`、显存降 `20.7%`；因此 `Prelude 4L` 独占写金字塔已无需急迫触发云端 64k Post-Core Oracle。
2. **`arm2a_fixed44` / `arm2b_dyn_km` 触发硬 KILL 并锁定根因**：虽 `b1_bench` 实测提速 `2.14× / 2.09×`（`57.28 / 55.87` vs `26.77 tok/s`），但 `val_bpb_body` 跌至 `2.2633 / 2.2689`（`+0.258 / +0.264 bpb` vs `arm1`）、`niah_2hop` 深度增益归零（`-0.035 / +0.002`）。核心根因锁定为**输入端强制按 `K=4` 切块多词共用**且 `MicroCoda2L` 吃 0 层 `x_embed`，令 75% 的 token 在预测时绕过了 `Prelude 4L`、`SlotPyramid` 与 `Core`；叠加 Route B2 0 层熵预测仅 $R^2 = 0.219$ 与 `WidthGate` 塌缩（`lambda_m = 0.0`）。
3. **四臂全员 `r0_frac = 0.0` 根因实锤**：即便 `arm2b` 纯 V/A 块严格 `0` Core 态且 $\partial \mathcal{L}_{\text{CE}} / \partial H_b^{\text{final}} \equiv \mathbf{0}$，仍停在 `R = 2.04 / 2.11`，实锤 `SplitLoopGate` 将高正全局偏置 `b_ctrl_loop (+1.10)` 直接耦合加进 `u_0` 锁死了 `r = 0` 门槛（叠加 `arm1` 残余 `1L Coda KDA+` 跨词梯度）。
4. **下一轮 `v0.5.0-r2` 净设计共识（暂不叠单词多 KV 槽）**：
   - **彻底取消输入端切块与多词共用**（移除 `BoundaryScanner`、`WidthGate` 与输入 `K→M` 强压块），全部词元逐词完整过 `4L Prelude`；
   - **单词 `1 → M` 展开 + 无态宽激活流 Core 纯做扩展工作记忆**：利用 `batch = 1` 空转 Tensor Core 算力在 `M × d` 工作记忆矩阵上执行 `[M×M]` 槽间无掩码注意力 + `mHC` + 只读唯一 `SlotPyramid` + 共享 `CAP` 专家 `CoreMoE`，**槽位绝不绑定输出词位**，出口**不压缩**直出 `H_final[t] ∈ R^{M × d}`；
   - **`R = 0` 经同一镜像展开器恒等穿透 + 解耦 `u_0`（移除 `+b_ctrl_loop`）**；
   - **无态镜像 `Micro-Coda` 直接读取不压缩 `H_final[t]` 解码 `1..K` 词**：训练期 100% 位置训 `j = 0` 完整主任务 + 随机抽样位置训 `j = 1..K-1` 因果多词解包（`O(B·T)` 显存），推理期靠多词输出 + 并行校验取代有损输入切块。

### 5.5 二轮 `v0.5.0-r2` 顺序跳步与 11 臂全轴帕累托终验（`2027-01-02`）

按 §5.4 净设计落地 `B = 64, W = 256` 单流顺序滚动与 29 个 `0 B` spill 流式新核（[`loop_omni_v5_seq.py`](../src/loop_omni/models/loop_omni_v5_seq.py) / [`kda_ragged.py`](../src/loop_omni/kernels/kda_ragged.py) / [`stream_pyramid.py`](../src/loop_omni/nn/stream_pyramid.py)），在 AutoDL 西北 E/D 两台 `1×RTX 5090` 上先后完成 Round-2 正交三臂（`E01机`, `28m 32s`, `¥1.81`）与等带宽帕累托四臂补点（`D32机`, `44m`, `¥2.59`），全部 7 份原字节零 `NaN` 证据已冻结至 [`evidence/v050-seq-pareto-50m/README.md`](evidence/v050-seq-pareto-50m/README.md)，完整三轴账本与 11 臂分析见 [`v0.5.0-r2-seq-jump-and-pareto-50m.md`](experiments/05-loop-omni-v0.5.0/v0.5.0-r2-seq-jump-and-pareto-50m.md)：

1. **`seq0_stateless_k1` 正式确立为 `v0.5.0` 新黄金底座**：`val_bpb_body = 1.9980` 首次跌破 `2.00`（胜 `arm1_stateless 2.0049` `-0.0069 bpb`、胜 `v0.4.0 2.0680` `-0.0700 bpb`），`rare = 1.4904` 全 11 臂第一，`niah_2hop R1→R4 = +0.3057`；解耦 `u_0` 后真 `R = 0` 首次激活（纯视听 `100%` 跳过 Core，文本 `9.33%` 自主跳核），`b=1` 提速至 `46.85 tok/s`（`arm1` 的 `1.91×`），`ckpt=none` 显存仅 `7.00 GiB`。
2. **`seq0` 族垄断全部 11 臂单 token 算力轴与 HBM 搬运轴**：压深后的 `seq0_ultra_d075`（`dep=0.80, r0_txt=20.45%, 17.5 MF, HBM=8.74M`）打出 `2.0366 bpb`、`79.34 tok/s` 与全 11 臂第一 `longbook_carry (+0.009422)`；同 `11.6M` HBM 搬运下 `seq0_fast_d13`（`2.0336`）正面压杀 `seq2_wide_m4_jump4`（`2.2065`, `-0.1729 bpb`）。
3. **证伪当前 `MicroCoda2L` 接法并锁死两条底线**：`seq1_wide_m4_k1` 拿 `3.76×` 算力反输 `+0.0463 bpb` 且 `2-hop = -0.0165`（`MicroCoda2L` 残差接 `e_txt` 绕过 Core）；`seq2_bigcore_isobw` 把 Core MoE 翻倍至 `59.37M` 精确对齐 `seq0` 的 `18.3M` HBM 带宽后 `body_bpb = 2.2079` 较原版 `2.2065` **零收益**，证明只要跳步内词元仍吃 0 层 `x_embed` 绕过 `4L Prelude KDA+`，无论 Core 做多大都无法突破 `2.20` loss 地板。未来所有架构消融一律按**单 token 算力（FLOPs）+ 单 token HBM 搬运量（Iso-BW）+ 帕累托前沿**双轴核验，不再仅比总参。

---

## 六、`Phase 3B` 与 `1B–3B+` 后级联 RLVR / 多门控联合策略备忘

> [!NOTE]
> **诚实边界声明**：本章全部内容均为 `1B–3B+` 规模阶段的架构前瞻与接口预埋备忘，**截至 `v0.4.0` 封板尚未在真机上执行过一轮 RLVR 或 Phase 3B 训练**。严禁在 50M / 200M 容量受限模型上提前强上 Outcome-RL 或主动 REM 造梦；所有机制须待 `v0.5.0` 通过 50M 证伪并在 `1B–3B+` 预训跨过复杂任务 `Pass@K > 0` 能力墙后再逐项单因子验收。

### 6.1 尺度跃迁路线与能力准入门槛

1. **Stage A（`50M` 本地证伪）**：完成 `v0.5.0` 4 臂证伪与 Post-Core Oracle 判定，锁死动态 $K/M$ 正式版主干；
2. **Stage B（`200M → 500M` 长书与 Phase 3A 满血验真）**：在锁定 `v0.5.0` 骨干上完成多卡长书预训，并首次在满预训基座上跑通长周期跨章 Phase 3A 睡眠元训练（检验清态 `val_x2_gain_nats` 与 20+ 晚稳态漂移）；
3. **Stage C（`1B–3B+` 跨过容量墙）**：在客观可验证基准（代码单测、数学符号演算、多模态视觉/音频定位与 1M 长文证据核验）确认基座具备非零探索覆盖率（`Pass@K > 0` 且推理熵高于地板 $H \ge 0.35\text{ nats}$）后，依次解锁 `Phase 3B` 与后级联 `Omni-RLVR`。

### 6.2 `Phase 3B`：主动 REM 造梦与离线反思巩固

`Phase 3B` 建立在已签收的 Phase 3A 6 功能组全网睡眠引擎（[`nn/sleep.py`](../src/loop_omni/nn/sleep.py)）之上，面向 `1B–3B+` 阶段打通“日间经历 → 夜间自发反思 → 客观自验 → 权重沉淀”闭环：
- **严守 Phase 3A 实测教训**：绝不复活已被 `sleep_prior_result.json` 以 `21.2×` 证伪的手工惊奇度打分先验（`S1_handwritten_surprise`），睡眠采样与巩固强度仍由端到端可微的 `Sleep Prelude / Sleep Coda` 双向教师与 `η_obs / η_dis` 自动学习；
- **主动 REM 造梦与反事实检验**：在离线睡眠期以高算力折价（$\beta_{\text{sleep}} = 0.2$）配合 `LoopGate` 自然深思，对日间高难未决问题或跨章冲突片段生成多条候选推理轨迹，经外部客观验证器（代码执行/符号验算/文档证据比对）筛选出已验真轨迹送入 Phase 3A 巩固引擎更新 6 组 `>=2D` 矩阵增量 $\delta$，并坚持“清醒期 0 FLOPs、睡醒清零金字塔与 `KDA+` 检验纯持久增益”的铁律。

### 6.3 `1B–3B+` 后级联 RLVR（`Nemotron Cascade` 风格）与多门控联合策略

为防止强化学习初期同时扰动主干语言能力与动态门控引发策略崩塌，后训练采用**分阶段级联（Cascade）解耦课程**：

1. **`PT-0 / PT-1`（轻量格式与工具 SFT）**：仅用最小规模指令/多模态工具调用与长文证据格式样本对齐输出协议，严防过拟合导致探索熵塌缩（硬守熵地板 $H \ge 0.35\text{ nats}$）。
2. **`PT-2`（冻结校准与睡眠对接）**：在冻结主干下校准事前预算头与 `Phase 3A/3B` 睡眠巩固工作点。
3. **`PT-3a`（冻门控纯能力 RLVR — `RLTT-SAPO + Dr.GRPO + CISPO + R3-Full`）**：先冻结全部动态资源门控（`LoopGate / WidthGate / BoundaryScanner` 阈值），在纯客观可验证任务上使用 `GRESO / POPO` 过滤零方差死题并以 `R3-Full` 回放全四轴轨迹（退出深度、MoE 专家、记忆展开与保留掩码）提升纯正确率。
4. **`PT-3b`（多门控联合策略梯度与 `O-Backtrack`）**：待正确率达稳态后解冻资源门控（`v0.4.0` 四维算力/冷存/热存/带宽预算叠加 `v0.5.0` 动态 $(K_b, M_b, R_b)$），引入**仅在正解组内生效的相对信息密度塑形奖励**，驱动模型在不牺牲一丝正确率的前提下自主压低无效思考深度 $R_b$、扩大平淡段跨度 $K_b$、收窄低熵槽宽 $M_b$ 并减少冷回查；同时可选解锁 `O-Backtrack` 正交回滚（对高熵分叉词在零 KV 回滚税下换轨）。

对每道题目采样的组轨迹 $\{o_i\}_{i=1}^G$（客观二元验证结果 $v_i \in \{0, 1\}$，归一化全资源代价 $C_i = w_R \bar{R}_i + w_M \bar{M}_i + w_K \bar{K}_i^{-1} + w_{\text{bw}} \bar{f}_{\text{bw}, i}$），定义仅正解相对密度奖励 $r_i$、`Dr.GRPO` 无标准差偏置优势 $\hat{A}_i$ 与 `RLTT-SAPO` 平滑非对称策略目标 $\mathcal{J}_{\text{RLVR}}(\theta)$：

$$
r_i = v_i \cdot \left(1 + \kappa_{\text{eff}}\,\operatorname{clip}\!\left(\frac{\bar{C}_{\text{pos}} - C_i}{\max(\bar{C}_{\text{pos}},\, 10^{-4})},\; -0.5,\; 0.5\right)\right), \qquad \hat{A}_i = r_i - \frac{1}{G}\sum_{j=1}^{G} r_j
$$

$$
\rho_{i, t}(\theta) = \frac{\pi_\theta(a_{i, t} \mid s_{i, t})}{\pi_{\theta_{\text{old}}}(a_{i, t} \mid s_{i, t})}, \qquad g_{\text{SAPO}}(\rho;\, \tau) = \frac{4}{\tau}\,\sigma\!\bigl(\tau(\rho - 1)\bigr)\,\Bigl(1 - \sigma\!\bigl(\tau(\rho - 1)\bigr)\Bigr), \qquad \tau_i = \begin{cases} \tau_{\text{pos}} = 1.0, & \hat{A}_i > 0 \\ \tau_{\text{neg}} = 1.05, & \hat{A}_i \le 0 \end{cases}
$$

$$
\mathcal{J}_{\text{RLVR}}(\theta) = \mathbb{E}\!\left[\frac{1}{G}\sum_{i=1}^{G}\frac{1}{L_{\text{ref}}}\sum_{t=1}^{|o_i|} \operatorname{sg}\!\bigl(g_{\text{SAPO}}(\rho_{i, t};\, \tau_i)\bigr)\,\rho_{i, t}(\theta)\,\hat{A}_i\right] - \beta_{\text{KL}}\,\mathrm{KL}\!\bigl(\pi_\theta \,\|\, \pi_{\text{ref}}\bigr)
$$

逐项说明上述三式中的每一个变量与运算：第一式中，客观验证标量 $v_i \in \{0, 1\}$ 严格作用于整个奖励乘积外侧，确保**任何错误轨迹（$v_i = 0$）恒得 $r_i \equiv 0$，绝不对错题叠加长度或算力惩罚**（从根源上杜绝“为了少花深度/长度而主动胡答早退”的奖励作弊）；仅当同一题组内存在多条正确轨迹时，以正解子集均值代价 $\bar{C}_{\text{pos}}$ 为基准计算相对资源节省率并裁剪于 $[-0.5, 0.5]$、乘以温和效率权 $\kappa_{\text{eff}} > 0$（保证即使最耗资源的正解也严格满足 $r_i \ge 1 - 0.5\kappa_{\text{eff}} > 0$ 恒严胜错解）；优势 $\hat{A}_i$ 遵循 `Dr.GRPO` 仅减去组均值而不除以组标准差 $\sigma$，消除低方差易题梯度畸形放大与长度偏置。第二式刻画 `RLTT-SAPO` 的平滑非对称信任域权重：重要性采样比 $\rho_{i, t}(\theta)$ 涵盖词元输出概率与 `PT-3b` 解冻后的门控决策联合对数概率，权重函数 $g_{\text{SAPO}}(\rho; \tau) \in (0, 1]$ 在 $\rho = 1$ 处取峰值 `1` 并随偏离平滑衰减（区别于硬裁剪 `clip` 直接截死高熵分叉词梯度，兼得 `CISPO` 保留关键决策词梯度的优势），同时设 $\tau_{\text{neg}} = 1.05 > \tau_{\text{pos}} = 1.0$ 对负优势轨迹施加略紧的平滑衰减以抑制策略崩塌。第三式以固定长度标尺 $L_{\text{ref}}$ 归一化整组样本目标（防止超长废话靠按自身长度平均逃避惩罚）并经停梯度权重 $\operatorname{sg}(g_{\text{SAPO}})$ 构造无偏平滑代理梯度，最后辅以温和的参考策略锚定 $\beta_{\text{KL}}\,\mathrm{KL}(\pi_\theta \| \pi_{\text{ref}})$ 守住通用语言与多模态表征流形。
