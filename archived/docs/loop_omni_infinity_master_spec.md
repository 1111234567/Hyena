> **[只读历史归档]** 本文件完整保留历史正文零修改；现行五层文档总导航请见 [`docs/README.md`](../../docs/README.md) · 纯净设计主文档 [`docs/design.md`](../../docs/design.md) · 实验总地图 [`docs/experiments.md`](../../docs/experiments.md)。

# Loop-Omni-∞ 8.3B-A1.3B（50B 原生真实世界版）统一工程规格书

> **[已归档]** 本文档沉淀 `Loop-Omni v0.1.0–v0.2.1` 50M 实证演进与早期 `8.3B-A1.3B` MLA 规划档案，已归档留存；现行主线规格书请见 [`../../docs/loop_omni_v0.4.0_spec.md`](../../docs/loop_omni_v0.4.0_spec.md)。

> **文档地位（唯一真源）**：本文档将下一代全模态循环架构的完整推演、前沿调研、硬件实测、50M 实训排雷与全栈系统精算收口为**仓库内单一权威规划规格书**，已解决前序 9 份阶段草稿及实训审计中的全部口径演进与冲突（历史专项附卷目录见文末第八节）。
> **当前状态**：**50M 代理三代演进（v0.1.0 → Round-2 v0.2.0 → `Loop-Omni v0.2.1` 架构定版）、4 模块零外依 NVRTC v2 + 选择性重算全栈加速，以及 50M v0.2.1 双阶段完训（`0.21B` 6,400 步 + `1.5B` 46,000 步）与 `DynPKM` 关断因果消融均已 100% 实证归档，50M 探针使命圆满完成，下一阶段转向放大主干宽度（`300M–1B`, `d=768–1024`）**（历史演进详见 §6.3：首轮 v0.1.0 `loop-omni-50m-20261215-161533` 6,400 步与 Round-2 v0.2.0 `loop-omni-50m-extrap-20261216-225721` 6,400 步 + `step_006400.pt.voi.pt` 校准已完整留档；针对 v0.2.0 暴露的 `R≥3` `InfiLoop` 拧紧怠速与深轮接力衰减，**`Loop-Omni v0.2.1`** 定版 **32 键白名单**〔`47,886,822` 参数 / `31,109,606` 非词表 / `316` 键〕，引入全局共享双层 **`DynPKM`**〔2 头 `128×128=16,384` 槽, `val_dim=384, topk=8, cand_m=4`, 因果 EMA 查询去中心 + 两级平滑 `tanh` 偏置 + `AnchorRMSNorm` 内置于门控 `g` + 第 6 优化器组 `adamw_mem_table`〕、Core 非对称主副逻辑 MoE〔`512` 共享 + `12×128` 不归一化门控〕、阻尼正交锚点 `anchor_orth_decay=0.55`、`infi_unit_d1=True`（`D_1=1, s=tanh`）、`infi_beta=0.88` 与 `peak=4` 对称几何深度采样〔`[1,8], decay=0.72, E[R]=4.24`〕；配套落位 4 模块零外依 **NVRTC v2（共 81 核、全 0B spill）+ `--ckpt-mode` 选择性重算**，RTX 4060 Ti 冠军档 `micro=8 kda+deep3` 实测 38,686 步真实墙钟 **`1.334 s/步`（`24,567 tok/s`，端到端提速 `1.69×`，`vram_res <= 2.750 GiB`）**、`eval` 从 `16.44s → 1.92s`；50M v0.2.1 **`0.21B`**（`runs/loop-omni-50m-v21-20261217-045010`〔原目录名〕, `3h37m`）达 `val_bpb(R=4)=1.3529`（`R1→4=+0.0120`、`R=24: 1.3591` 优于 v0.2.0）；**`1.5B`**（`runs/loop-omni-50m-v21-1.5b-20261217-095801`〔原目录名〕, `46,000` 步 / `1.507B` tok / `18.71h` / 0 告警，基于五道门禁全过的 1.60B 均衡语料 `2.991 GB`）在旧 50M 验证集同口径暴降至 **`1.2071`（`R=5: 1.2069`，净降 `-0.1458 bpb`，`R1→4=+0.0302` 翻 2.5 倍、`R=24: 1.2326` 严胜 `R=1`）**，在 1.5B 验证集达 **`1.2278`**，`zero_DynPKM` 关断消融使 `R=1/4/8` 恶化 **`+0.0155 / +0.0163 / +0.0169 bpb`** 实锤因果贡献，同时也诚实定位 31M 非词表/`d=256` 容量墙与单槽 `107.5×` 轻度热点；现网基线与现状见 [`../model-training.md`](../model-training.md)）。
>
> [!NOTE]
> 本文档沉淀 `Loop-Omni v0.1.0–v0.2.1` 实证演进与早期 `8.3B` MLA 规划参考；面向 **199M 原生全模态**（引入 `R_t = 0` 真连续跳核、`L1` 滑窗 3D 交错 MRoPE 帧内双向、`L5 / L7` 纯 NoPE 全 `MHA-8` 每头弹性压槽、全层共享 MQA 原文缓存与 Core `64×256 top-4` MoE）的下一代定稿设计已独立成卷，见 [`loop_omni_v0.3.0_spec.md`](loop_omni_v0.3.0_spec.md)。

---

## 一、顶层定版摘要与三大设计哲学

### 1.1 三大核心第一性原理
1. **原生真实世界涌现路线**：**预训练 0 外部教师蒸馏、0 LLM 洗稿改写、0 硬丢简单词**。数据清洗仅做**机械去污**（去重、去纯元数据空分片、去 SEO/广告/导航模板/低熵重复垃圾与乱码），保留真实语言、真实代码库与真实音视频的长尾熵；**100% 全词算完整 NTP 预测损**，靠无界深度把算力动态让给难词/高惊奇处；后训练优先依赖**客观可验证环境（代码单测/数学验算/视音定位/1M 证据核验）的 Omni-RLVR**，避免教师单峰塌缩与“做题家”脆性。
2. **按熵分流、压缩即智能**：**可压缩冗余**（长段废话、视频静帧背景、声学波形、冗余 CoT、凑数尾专家）强制走窄瓶颈去噪提精，消除 Softmax 分母稀释与 Superposition 特征串扰；**不可压缩高熵锚点**（UUID、数值、代码符号、密排 OCR、原话）严禁有损压糊，直通仅存 4 层无损 `MLA` 或 `<vzoom>/<azoom>` 按需回查。
3. **克制反缝合怪 + 静态图硬件友好**：所有新机制锁死 **100% 静态张量形状 + 零 `.item()` 同步 + 零破坏 `MLA` $W_{UK}/W_{UV}$ 吸收 + 零步索引 $\phi(r)$ + 满秩 $h_r\in\mathbb{R}^{2048}$ 保护**，且关键新增项均绑定 **`0.4B-Total` 代理止损门禁**。

### 1.2 总规格速查卡

| 维度 | 暂定锁版规格 |
| :--- | :--- |
| **模型代号与参数** | **`Loop-Omni-∞ 8.3B-A1.3B`** — 总唯一参 **`8.361B`**（`8,361,141,150`，不含可选计划槽为 `8.358B`），单 Core 步活跃 **`~1.30B`**（标称 $R=4$ 展开 40 层，推理无界 $r\in[1,\infty)$） |
| **骨干拓扑** | `(4, 8, 4)` + **`1L Dense SwiGLU KDA-MTP (D=1)`**；**`3:1 KDA : MLA`**（12 层 KDA + 4 层唯一解耦 MLA：`L3/L11` Partial-TMRoPE、`L7/L15` NoPE），$d=2048, H=16, d_h=128, d_c=512, d_r=64$ |
| **MoE 专家配置** | **`Iso-Exposure 24/96`**（Prelude/Coda `1 共享(1536)+24 路由(1280)`；Core `1 共享(1536)+96 路由(1280)`）；`sigmoid(logits)` 加**单相零均值偏置**（`tot>=4*N_r` 护栏 + 零参软地板 `delta_h` 路由；*50M v0.2.0 实证已否决 3-Phase 硬切换；50M v0.2.1 进一步实证 Core 非对称主副逻辑 MoE：`512` 宽共享 + `12×128` 不归一化门控*）；预训固定 `Top-4`（50B 下每专家精确等曝光 `8.33B` tok），后训 **`DTop-p k ∈ [0, 8]`** |
| **词表与全模态** | **`64k SuperBPE (V=65,536, t=57,344, uint16)`**（修单数字 `r"\|\d"` + 5% BPE-Dropout + 末 256 控制槽）；原生 `63M` Omni-In（`VisionOmniStem` + `Mimi RVQ-1` 语义流 + `18M Stem-EMA SIGReg JEPA`）+ 独立 `150M` 全双工 Talker（*`0.4B+` 阶段接入*） |
| **上下文与注意力** | **原生 `1M`（端侧叠 `DMS` 推 `4M`）**；纯净 MLA + `Post-SDPA Gate`（无 post-$W_Q$/post-$W_{UK}$ Norm）；读侧 **`Loop-Zoom NSA-MLA`（`B1=64, B2=512`）+ 因子化 `4:1 GDLA`** 归 **`0.4B+ @ 8k–32k` 阶段门禁**，后训末段可选 1.5k 步页对齐 **`DMS`**（*50M v0.2.0 实证永久删除被 `post_attn_norm` 抵消的 `MLA-Read-Gate`*） |
| **无界深度与动态规划** | 时间齐次双稳态纯核：**阻尼正交锚点 `anchor_orth_decay=0.55` + `InfiLoop`（`infi_unit_d1=True`, `D_1=1, s=tanh, beta=0.88`）+ 全局共享双层 `DynPKM` 动态记忆库**（*50M v0.2.1 实证定版，已治愈 v0.2.0 `0.5*(h+e)` + 峰值=1 导致的 `R≥3` 怠速并实锤 `DynPKM` 因果净降损；原 `AdaLN+6D u_r` 与 `STARS` 永久否决*）；**`VoI`（`SV-Halt`/`E_ψ`）改为完训后独立冻结主干校准**（[`scripts/calibrate_voi.py`](../scripts/calibrate_voi.py)）；**`Prelude-Anchored` 计划槽 $P_c$、`1L KDA-MTP`、Prefill 事前预算头与 `O-Backtrack`** 全部后置或归 `0.4B+` 阶段门禁，不再堆入 50M 主干 |
| **主力训练硬件与 50B 账单** | **`AutoDL 4× H800 SXM`**（`320G`，**`2.0 天 / ¥1,711–¥2,058`** 50B 预训）或 **`4× 6000D` / `8× 5090`**（`5.6 天 / ~¥3,000–¥3,650`）+ 免费 **`Colab AI Ultra 2,000 CU/月`** 补刀后训/消融 |
| **本机 8GB `4060 Ti` 日用表现** | WDDM 净可用 `6.91 GiB`：`Marlin-W4 + KV4` 满血 **`1M` 仅占 `6.08 GiB`（余 `+0.82 GiB`）@ `262–285 tok/s`**；叠后训 `DMS` 可一键切换 **1M 全无损 `KV8`（`5.95 GiB`）** 或 **`4M` 超长上下文（`~290 tok/s`）** |

---

## 二、整体架构总览、精确参数账本与全家族同构缩放

```mermaid
flowchart LR
    subgraph OmniIn["原生 63M Omni-In 前端 (0 外部权重)"]
        TXT["64k SuperBPE (uint16)\n末256控制槽 + 6-Track"]
        VIS["VisionOmniStem (41M)\n0-.item() GOP-95% + TimeChat + OmniZip\n(OCR 细节靠 <vzoom> 原片回查)"]
        AUD["AudioOmniStem (22M, 12.5Hz)\n仅吃 Mimi RVQ-1 语义 + 韵律摘要\n(RVQ 2-8 下放 Talker / <azoom>)"]
        JEPA["18M Stem-EMA SIGReg JEPA\n(训练潜预测 / 推理物理惊奇 e_world)"]
    end

    subgraph PRE["Prelude (4层: L0-L2 KDA + L3 MLA-TMRoPE, 24E MoE)"]
        P_BLK["Prelude 4L + 强制 prelude_norm → 锚点 e"]
        PLAN["Prelude-Anchored 持久计划槽 P_c\n(C_p=64, M_p=8, d_p=256, 四步 C3 隔离 + Blelloch + SlotSelfAttn)"]
        BUD["Prefill 事前元认知预算头 (<1M)\n输出自动努力度 τ_auto + 4D 资源先验"]
    end

    subgraph CORE["时间齐次无界 Core (8层: 6 KDA + L7 NoPE / L11 TMRoPE MLA, 96E MoE)"]
        INJ["收缩锚点重注入 0.5*(h+e) + 零参软地板 Δh 路由\n(0.4B+ 可选零初计划槽注入; 已删 AdaLN/6D u_r)"]
        KDA["6L KDA (FP32 态 6 MiB 驻留 L2, 多尺度 1D a_bias)\nDecode 影子步只读 / 停机原子提交"]
        MLA["2L 纯净 MLA + Post-SDPA Gate (无 post-W_Q/W_UK Norm)\n(0.4B+@8k+ 门禁: Loop-Zoom NSA-MLA + 4:1 GDLA)"]
        MOE["8L IsoExp 96E MoE (sigmoid+单相零均值偏置, tot>=4*N_r 护栏)\n预训 Top-4 / 后训 DTop-p (+ 后训 96B 不应期迹)"]
        INF["InfiLoop 双保险 (D_0=0, 2·tanh) + 后训独立校准 VoI/SV-Halt/E_ψ"]
        BT["O-Backtrack 正交回滚 (后训阶段解锁)\n高熵 10-15% 词触发 M=2 / 4→2 潜分支"]
    end

    subgraph CODA["Coda (4层: L12-L14 KDA + L15 MLA-NoPE, 24E MoE) + 原生加速"]
        CD["Coda 4L (硬保 ≥Gear 1 护逐字) + Anchor-RMSNorm + Chunked FLCE"]
        MTP["1L Dense SwiGLU KDA-MTP (D=1, 44M 预算)\nFP8 草稿头 + KDA 快照无损回放 + BOS 边界掩码"]
        TLK["150M 独立全双工 Talker (承接 RVQ 2-8 声学与 80ms 语音)"]
    end

    TXT & VIS & AUD --> P_BLK
    VIS & AUD -.-> JEPA
    P_BLK --> PLAN & BUD & INJ
    JEPA -.->|"e_world"| PLAN
    PLAN -.->|"零初残差注入 (0.4B+ 门禁 / Internal RL)"| INJ
    BUD -.->|"τ_auto"| INJ
    INJ --> KDA --> MLA --> MOE --> INF --> BT
    BT -.->|"r=2..∞ 继续/回滚换轨"| INJ
    INF -->|"停机 h_best"| CD --> MTP
    INF -.->|"h_loop1 / h_core_final"| TLK
    CD -.->|"h_coda_mid"| TLK
```

### 2.1 精确唯一参数总账（`8.3B-A1.3B` 逐项核验）

| 组件模块 | 参数量 | 占比 | 备注与优化器归属（详见 §5.2.1） |
| :--- | :---: | :---: | :--- |
| **基础骨架 `MoE-Loop-8.3B`** (`(4,8,4)` 3:1 + `IsoExp 24/96` + `63M` Omni-In + `44M` 1L Dense SwiGLU MTP) | `8,344,500,000` | `99.801%` | 主干白名单 2D/3D 权重走 `NorMuon`；Embed / 路由控制 / Norm·Bias·Conv 走 `C-AdamW` |
| **+ `Loop-Omni-∞` 无界核与后训决策头**（`InfiLoop` + 独立后训 `SV-Halt` / `~2M` $\hat{E}_\psi$；*50M v0.2.0 已删 `film_net` 与 3-Phase*） | `~+2.1M` *(初版含 `film_net` `+4.46M`)* | `~+0.025%` | 预训期仅保留 `InfiLoop`（`adamw_ctrl`）；`VoI`/`SV-Halt`/`E_ψ` 归 `PT-2a` 独立后训 |
| **+ 因子化 `4:1 GDLA` 潜空间去噪**（`0.4B+@8k+` 门禁项，4 层 MLA 各增 4 个因子化共享噪声头 `w_q2_nope + w_uk2` + `w_q2_rope` + $\lambda_h$） | `+6,422,528` | `+0.077%` | 精确核算 $4d(n_{\text{noise}}d_h)+4d_c(n_{\text{noise}}d_h)+2d(n_{\text{noise}}d_r)+4dH$；**`0 B` KV 增量**，保 $W_{UK}/W_{UV}$ 吸收 |
| **+ `Loop-Zoom NSA-MLA` + 休眠 `DMS`**（`0.4B+` 门禁项 / 后训 `DMS`） | `+2,269,000` | `+0.027%` | 控头归 `adamw_ctrl`；1M 金字塔元数据仅 `+40.5 MiB` |
| **+ `Prelude-Anchored` 持久计划槽 $P_c$**（`0.4B+` 门禁项：`C_p=64, M_p=8, d_p=256`，瓶颈分解 `2d → d_p → M_p·d_p`） | `+2,960,000` | `+0.035%` | 归 `adamw_ctrl`；不再编入 50M 主干，需过 `0.4B-Total @ 2B tok (32k)` 门禁 |
| **+ Prefill 事前元认知预算头**（`PT-2a` 独立后训；*原 `6D u_r` 与 `MLA-Read-Gate` 已实证否决删除*） | `~+0.53M` | `~+0.006%` | 后训独立冻结主干校准，零污染预训练主循环 |
| **★ 远期 8.3B 全功能上限总唯一参数** | **`~8.359B`** *(初版 `8.361B`)* | **`100.000%`** | **`~8.36B` 总参 / `~1.30B` 单步活跃（实际按 `0.4B+` 门禁逐项裁留）** |

### 2.2 全家族四档精确同构缩放对照表（`50M / 0.4B-Total / MoE-2B-A0.4B / 8.3B-A1.3B`）

*(统一采用 `64k SuperBPE (V=65,536)`、`prelude_norm`、全矩阵/专家维度严格 16 对齐且 $d_h \in \{64, 128\}$ 满足 `F.grouped_mm` 对齐与 NVRTC KDA 零溢出硬门禁；`50M` 列已更新为实证定版的 **Loop-Omni v0.2.1〔`DynPKM` + 非对称 Core MoE + 阻尼正交锚点〕** 并保留 v0.1.0/v0.2.0 历史对照，`PlanSlots` / `MTP` / `4:1 GDLA` / `VoI` 统一后置或归 `0.4B+` 阶段门禁)*

| 维度 | `50M` 本地代理 v0.2.1 (`4060 Ti 8GB`) | `0.4B-Total` 轻门禁 (`1×5090`, `~¥112/10B`) | `MoE-2B-A0.4B` 半宽同构 (`8×5090`, `~¥180–360/10B`) | `8.3B-A1.3B` 旗舰 (`4×H800 SXM`) |
| :--- | :---: | :---: | :---: | :---: |
| **骨干拓扑 / $N_{\text{eff}}(R=4)$** | `(4,4,4)` / `24` | `(4,8,4)` / `40` | `(4,8,4)` / `40` *(与 8.3B 同深)* | `(4,8,4)` / `40` |
| **MLA 层与 RoPE/NoPE** | `L3(R), L7(R), L11(N)` | `L3(R), L7(N), L11(R), L15(N)` | `L3(R), L7(N), L11(R), L15(N)` | `L3(R), L7(N), L11(R), L15(N)` |
| **$d / H / d_h / d_c / d_r$** | `256 / 4 / 64 / 128 / 32` | `512 / 8 / 64 / 192 / 32` | `1024 / 16 / 64 / 256 / 32` *(精确 1/2× 宽)* | `2048 / 16 / 128 / 512 / 64` |
| **4:1 GDLA / `AdaLN`** | **均移除** *(GDLA 归 `0.4B+@8k+` 复测)* | `GDLA n_noise=2` *(独立门禁)* / 无 AdaLN | `GDLA n_noise=4` *(依 0.4B 门禁)* / 无 AdaLN | `GDLA n_noise=4` *(依 0.4B 门禁)* / 无 AdaLN |
| **IsoExp MoE (共享 / PC / Core / Top-k)** | **PC `1×256 / 8×256`；Core 非对称 `1×512 / 12×128`（不归一化门控）`k=2`** *(v0.2.0 归档 `1×256 / 6×256 / 24×256`)* | `1×384` / `12×416` / `48×416` / `k=4` *(可选沿用 Core 非对称)* | `1×768` / `24×640` / `96×640` / `k=4` | `1×1536` / `24×1280` / `96×1280` / `k=4` |
| **`DynPKM` 动态记忆库** | **2 头 `128×128=16,384` 槽, `val_dim=384, topk=8, cand_m=4`**（`6.65M` 参 / 值表 `6.29M`） | 建议延续并微调 `slot_bias` 防单槽热点 | 按 `0.4B+` 放大实测决定槽宽 | 按放大实测决定槽宽 |
| **`tie_embeddings` & 嵌入账** | **`True`** (`wte=16.78M`, 省 `16.78M`) | `False` (`wte+lm=67.11M`) | `False` (`wte+lm=134.22M`) | `False` (`wte+lm=268.44M`) |
| **计划槽 $P_c$ / `MTP` / `VoI`** | **已移出 50M 主干**（VoI 走后训 `calibrate_voi.py` 514 参） | **正式门禁靶标** (`P_c: 64,8,128`, `+542k`) | (`64,8,192`, `+1.48M`, 依 0.4B 门禁) | (`64,8,256`, `+2.96M` 瓶颈, 依 0.4B 门禁) |
| **总唯一参 / 非嵌入参** | **`47.89M` (`47,886,822`, 316 键) / `31.11M` (`31,109,606`)** *(v0.2.0 归档 `51.48M / 34.70M`；v0.1.0 `51.67M`)* | **`405.4M` / `371.9M`** *(含可选门禁项)* | **`2.145B` / `2.078B`** | **`8.361B` / `8.227B`** *(含 Omni 63M+MTP 44M)* |
| **单 Core 步活跃参 *(含头/不含 `wte`)*** | v0.2.0 归档 `27.93M / 11.15M` *(v0.2.1 稀疏 PKM 仅激活 8/16,384 槽)* | `139.6M` / `106.0M` | **`383.4M`** / `316.3M` | **`~1.30B`** / `~1.16B` |
| **$R=4$ 等效算力参 *(不含 `wte`)*** | v0.2.0 归档 `22.74M` | `214.8M` | `691.0M` | `~2.55B` |
| **Peri-LN $\beta_{\text{DL}}$ / `router_bias_lr` / `pkm_bias_lr`** | `0.0722` / **`0.002`** / **`0.005`** | `0.0559` / **`0.001`** | `0.0559` / **`0.001`** | `0.0559` / **`0.001`** *(S3 末 10% 归 `0`)* |

- **四档分工与硬约束说明**：
  1. **`50M` 强制 `tie_embeddings=True` 且已圆满完成探针使命**：因 `V=65,536` 若不绑定权重，双嵌入将占 `33.55M`（超半数总参）；绑定后 v0.2.1 嵌入占 `16.78M`、保留 `31.11M`（`31,109,606`）非词表容量。经 0.21B 与 1.5B 双阶段完训实测（§6.3），`50M` 已完整完成无界外推稳态、`DynPKM` 因果实证与 NVRTC 全栈加速排雷，同时也清晰触及 `31M` 非词表 / `d=256` 容量墙——下一步应将主干宽度正式放大至 **`300M–1B`（`d=768–1024`）**，不再在 `50M` 档继续堆叠超额 token。
  2. **功能解耦与阶段化门禁边界**：`PreludePlanSlots`、`1L KDA-MTP`、`4:1 GDLA`、`Loop-Zoom` 与 `DMS` 不再堆入 50M 主干，全部归 `0.4B-Total` 及以上长上下文阶段逐项门禁验证（`P_c` 门禁在 `0.4B-Total @ 2B tok (32k)` 要求 `ΔBPB <= -0.004`，`4:1 GDLA` 归 `0.4B+ @ 8k–32k` 长上下文检索复测）；`VoI` 决策头彻底解耦出预训练主循环，改为冻结主干独立后训校准（[`scripts/calibrate_voi.py`](../scripts/calibrate_voi.py)）。
  3. **`0.4B-Total` vs `MoE-2B-A0.4B` 职责互补**：`0.4B-Total`（`d=512`）及 `300M–1B`（`d=768–1024`）承接下一阶段宽度放大与单变量门禁（`P_c / GDLA / RVQ-1 / ReLU²` 及 `DynPKM slot_bias` 调优）；`MoE-2B-A0.4B`（`d=1024`, 精确半宽同深）承担 `CompleteP (m_W=4)` 坐标校验与多卡缩放核验，各档各司其职、无双重口径。

---

## 三、五大核心模块精确数学与工程规格

### 3.1 `3:1 KDA : MLA`、`IsoExp 24/96 MoE` 与 `Anchor-Centered RMSNorm`

1. **MLA 规范（零 post-$W_Q$/post-$W_{UK}$ Norm + 因子化 `4:1 GDLA` + 严格 RoPE/NoPE 交替）**：
   - **Norm 极简红线（与 `MuonClip` 及 C4 100% 自洽）**：彻底**移除 post-$W_Q$ Norm（`q_nope_norm` / `q2_norm`）**（杜绝 RMSNorm 尺度不变性抵消 `MuonClip` 对 $W_{QC}$ 的缩放及展平跨头劫持），严守 C4 禁任何 post-$W_{UK}$ Norm（已移除 `k_nope_norm`）；仅保留块入口 `PreAttnNorm(x)` + `kv_norm(c_kv)` + `kr_norm(k_rope)`。*(消融备忘：若未来单独消融保留 `q_nope_norm`，必须改为 per-head 维度 `d_h` 且 `MuonClip` 须将全量 $\gamma$ 仅施加于 $W_{UK}$ 与 $W_{Q,\text{rope}}$。)*
   - **因子化吸收态与统一缩放**：Decode 期 100% 走吸收态 $q_{\text{abs},h}^{(1)} = q_{\text{nope},h}^{(1)} W_{UK,h}^{(1)\top} \in \mathbb{R}^{d_c}$；`4:1 GDLA` 共享噪声头 $Q_2$ 采用严格同构因子化 `w_q2_nope + w_uk2`（对齐 `6,422,528` 参数账，推理期可静态融合 $W_{Q2,\text{eff}}^{(g)} = W_{Q2,\text{nope}}^{(g)} W_{UK,g}^{(2)\top}$；严禁用直投 `w_q2_abs` 导致 8.3B 白胀 `+11.5M` 参且点积方差过热 `2.67×–4.0×`）：

$$q_{\text{abs},g}^{(2)} = q_{\text{nope},g}^{(2)} W_{UK,g}^{(2)\top} = \big(x W_{Q2,\text{nope}}^{(g)}\big) W_{UK,g}^{(2)\top} \in \mathbb{R}^{d_c},\qquad g = 0, \dots, H/4 - 1$$

   - 由此 $Q_1$ 与 $Q_2$ 逻辑头维均为 $d_h + d_r$，**严格共用注意力缩放**：

$$\text{scale} = \frac{1}{\sqrt{d_h + d_r}}\qquad \Big(\text{NoPE 层 } d_r = 0 \implies \frac{1}{\sqrt{d_h}};\quad \text{严禁使用 PyTorch 默认 } \frac{1}{\sqrt{d_c + d_r}}\Big)$$

   - **RoPE / NoPE 交替硬规则**：`(4,8,4)` 架构（`0.4B-Total / MoE-2B-A0.4B / 8.3B-A1.3B`）按全局 MLA 序偶走 RoPE、奇走 NoPE，精确锁死 **`L3(Partial-TMRoPE) / L7(NoPE) / L11(Partial-TMRoPE) / L15(NoPE)`**（严禁仅 Coda 末层设 NoPE 导致 `L7` 退化）；`(4,4,4)` `50M` 仅 3 层 MLA 例外保持 `L3(RoPE) / L7(RoPE) / L11(NoPE)`。
   - **50M v0.2.0 实证修订（`4:1 GDLA` 与 `MuonClip`）**：11 组 GPU 消融（Arm 7b vs 7a，见 §6.3）证实 50M@1k 短上下文下移除 `4:1 GDLA` 反而全深度更优、吞吐 `+6.3%` 且 MLA logit 峰降 37%（`11.64 → 7.30`），故 `4:1 GDLA` 已移出 50M 主干，保留上述因子化规格作 **`0.4B+ @ 8k–32k` 长上下文检索门禁项**；`MuonClip` 保留为扩展保险丝，且当 `muon_clip_tau <= 0`（50M 默认 `0.0`）热路径彻底短路，零 $O(T^2)$ 物化。

2. **KDA 通道衰减、`L2-norm` 与因果 `dwconv` 规范**：
   - **`a_bias` 多尺度 1D 初始化**：严禁全通道统一常值初始化（如 `2.0` 半衰期仅 `5.5 tok`），强制采用跨通道对数间距初始化 `linspace(1.0, 5.0, d_h)`（半衰期覆 `2.2–103 tok`；`8.3B` 长文可放宽至 `+6.0` 覆 `~280 tok`），并以 **1D `(H * d_h,)`** 存储、强制归入 `adamw_nodcy`（杜绝 2D 偏置在 `H=16` 时漏入 `NorMuon`）。
   - **FP32 `L2-norm` 稳定红线**：KDA 的 $q, k$ 强制施加 **FP32 `L2-norm (eps=1e-6)`**，数学保证状态转移算子 $(I - \beta k k^\top)$ 谱范数 $\le 1$ 永不发散。
   - **`dwconv (k=4)` 隔离与内核边界**：遇 `reset_mask` 严格屏蔽跨文档卷积抽头，实现上禁用 `unfold(2,4,1)` 物化 4× 中间张量，改用移位累加或 `§6.1` Tier-B ① 寄存器内掩码；`src/kda_nvrtc.py` 的 `S_ckpt` 路径定位为 `50M / 0.4B` 本地高速核，`8.3B (D=128, T=4096)` 必切 `§6.1` Tier-B ① 分块 WY 核（`chunk=64` 将状态检查点显存压降 8×）。

3. **`Anchor-Centered RMSNorm` 与强制 `prelude_norm`**：
   - 全网采用 `scale = init_scale + w`（`w` 零初，归 `adamw_nodcy`）：常规前置 Norm 锚 `1.0`，Peri-LN 后置 Norm 锚 DeepLoop 缩放 $\beta_{\text{DL}} = 1/\sqrt{8 N_{\text{eff}}}$，防止 Weight Decay 将残差增益拉爆 25×。
   - **强制 `prelude_norm`**：Prelude 出口必须经 `prelude_norm = AnchorRMSNorm(d, init_scale=1.0)` 输出锚点 $e$（杜绝因 `wte` `std=0.02` 导致入 Core 信号 RMS 仅 `~0.205`、与 DeepLoop $\beta_{\text{DL}}$ 推导假设失配 5×）。

4. **`IsoExp MoE` 路由（DeepSeek-V3 `sigmoid(logits)` 加偏置 + 零均值钳位 + 单相护栏〔50M v0.2.0 实证定版〕）**：
   - **50M v0.2.0 实证修订（取代 `3-Phase` 硬切换与 `AnchorRMSNorm(delta_h)`）**：实证审计（§6.3）表明原 `rho < 0.15` 3-Phase 偏置被 `InfiLoop` 机械饿死 Phase 1（`0.00%`）且小样本 `sign()` 放大稀疏 Phase 2 噪声 3–13×；4 组消融一致证实统一为**单相 1D `expert_bias[N_r]`** 可将 MoE 最大负载从 `4.88x → 3.08x`、路由熵从 `0.813 → 0.907`。Core 路由拼接改用**零参软地板相对差分**（收敛期平滑归零，消除 `AnchorRMSNorm(eps=1e-6)` 放大极小噪声）并加设无分支 `tot >= 4 * N_r` 偏置更新护栏：

$$\widehat{\Delta h} = \frac{\Delta h}{\sqrt{\operatorname{RMS}(\Delta h)^2 + 0.05^2}},\qquad s_{i,t} = \sigma(\text{logit}_{i,t}) \in (0, 1),\qquad \tilde{s}_{i,t} = s_{i,t} + b_i$$

$$\mathcal{T}_t = \operatorname{TopK}\!\big(\{\tilde{s}_{j,t}\}_{j=1}^{N_r},\, K\big),\qquad g_{i,t} = \frac{s_{i,t}\cdot\mathbb{I}[i\in\mathcal{T}_t]}{\sum_{j\in\mathcal{T}_t} s_{j,t} + \varepsilon}$$

   - **无分支零同步、零均值防漂移、带样本门槛的钳位偏置更新**（多卡先 `all_reduce(SUM)` 计数，绝不调 `.item()`）：

$$b \leftarrow b + \mathbb{I}\!\Big[\sum_j c_j \ge 4 N_r\Big]\cdot \eta_b \cdot \operatorname{sign}\!\big(\bar{c} - c\big),\qquad b \leftarrow \operatorname{clamp}\!\Big(b - \frac{1}{N_r}\sum_{j=1}^{N_r} b_j,\; -B_{\max},\; +B_{\max}\Big),\quad B_{\max} = 2.0$$

   - 去均值保持 `TopK` 严格不变且杜绝全体偏置顶天花板；`router_bias_lr`（$\eta_b$）档位锁死：**`50M` 用 `0.002`**，**`0.4B-Total / MoE-2B-A0.4B / 8.3B-A1.3B` 用 `0.001`**，且 **S3 退火末 10% 归 `0.0`** 冻结路由稳态收口。*(注：原 `3-Phase` 与 `96B` 不应期迹已从预训主干否决/后置至 RLVR `O-Backtrack` 阶段；`0.4B-Total` 保留等参 `1.5×` 宽 `ReLU²` vs `SwiGLU` 可选 A/B。)*
   - **50M v0.2.1 实证升级（Core 非对称主副逻辑 MoE）**：将“通用跨轮主逻辑”与“条件特化副专家”显式解耦——Prelude/Coda 保持均衡配置（`moe_shared=1, moe_shared_dim=256, moe_routed_pc=8, moe_routed_dim=256, moe_topk=2`，标准归一化门控）；**Core 侧改为非对称主副结构**：`moe_core_shared_dim=512`（加倍共享主逻辑宽度以承载循环核心演算）、`moe_routed_core=12`、`moe_core_routed_dim=128`（12 个紧凑细粒度副专家）、`moe_topk=2`、`moe_core_unnorm_gate=True`（路由门控直接采用未归一化原始概率 $g_{i,t} = s_{i,t}\cdot\mathbb{I}[i\in\mathcal{T}_t]$，允许副专家按需以稀疏残差增幅叠加到主逻辑，而非强迫凑满 100% 权重）；同时释放的 Core 路由参数预算转移给下方 `DynPKM` 动态记忆库。

### 3.2 `Loop-Omni-∞` 无界时间齐次自治核与 `DynPKM` 动态记忆库（50M v0.2.0 → v0.2.1 实证定版）

> [!IMPORTANT]
> **50M v0.2.0 → v0.2.1 实证架构演进结论（见 §6.3）**：
> 1. **v0.2.0 收缩锚点与深轮怠速定位**：v0.2.0 以 `0.5*(h+e)` 取代无阻尼正交投影 $P_e^\perp(h)+e$，将 `R=8` 外推稳态提升 74×、`R=24` 有界零发散；但 `0.5` 折半抹除叠加峰值=1 浅采样（`R=1..2` 占 `48.4%`）与 $D_1 = e_1$ 的首轮压制，使模型从 `R=3` 起把 `InfiLoop` 拧紧至 `gamma_R ≈ 0.044–0.066` 怠速稳态（`91%` 增益集中在 `R=1→2`）。
> 2. **v0.2.1 稳定递归四项改进（彻底激活 `R=1→8` 持续深算并保 `R=24` 稳态）**：① 改为**阻尼正交锚点 `anchor_orth_decay=0.55`**（完整保留锚点 $e$ 平行分量，仅对正交工作区施加 `0.55×` Banach 阻尼）；② `InfiLoop` 启用 **`infi_unit_d1=True`（$D_1 \equiv 1, s_r=\tanh(\tilde{s}_r)$）+ `infi_beta=0.88`**，解除首轮分母锁死；③ 深度采样升级为**以 `peak=4` 为中心的对称几何分布（`[1,8], decay=0.72, E[R]=4.24`）**；④ 新增全局共享双层 **`DynPKM` 动态记忆库**（Prelude + 每圈 Core），在 1.5B 完训中使 `R1→4` 净增益翻 2.5 倍至 **`+0.0302 bpb`**、`R=24` 仍严胜 `R=1`，`gamma_r(R=8)` 保持健康递减 `[1.0, 0.7523, 0.3977, 0.1987, 0.1246, 0.0993, 0.0893, 0.0852]` 全程 0 告警。
> 3. **永久否决项保持不变**：`InfiLoop` 实证不可替代（Arm 4 去除即发散）；`6D u_r + AdaLN (film_net)`、`STARS` 轨迹差分谱正则、`MLA-Read-Gate` 与 `3-Phase MoE` 永久删除。

给定 Prelude 经 `prelude_norm` 输出的不可变语义锚点 $e = \operatorname{AnchorRMSNorm}_{1.0}(\operatorname{Prelude}(x_t))$（初始化 $h_0=e, D_0 \equiv 0, \Delta h_0=0$），每步 $r=1,2,\dots$ 执行严格相同的极简自治算子（零步索引 $\phi(r)$、零外部条件 MLP）：

1. **有界锚点重注入（v0.2.1 阻尼正交锚点 `anchor_orth_decay=0.55` / v0.2.0 收缩锚点 `0.5*(h+e)`）与零参软地板差分路由**：

$$\tilde{h}_{r-1} = \begin{cases} e + \alpha_\perp\!\left(h_{r-1} - \dfrac{\langle h_{r-1}, e\rangle}{\|e\|_2^2 + \varepsilon} e\right), & \alpha_\perp = \texttt{anchor\_orth\_decay} = 0.55\quad (\text{v0.2.1 定版}) \\[8pt] \dfrac{1}{2}\big(h_{r-1} + e\big), & \alpha_\perp = 0\quad (\text{v0.2.0 归档}) \end{cases},\qquad \widehat{\Delta h}_{r-1} = \frac{\Delta h_{r-1}}{\sqrt{\operatorname{RMS}(\Delta h_{r-1})^2 + 0.05^2}}$$

   随后 $x^{(0)} = \tilde{h}_{r-1}$ 经 Core 内 $L_{\text{core}}$ 层标准 Peri-LN 块（无任何 AdaLN 调制、无 `MLA-Read-Gate`）输出 $z_r$，其中 MoE 路由消费 $[u_{\text{mlp}}^{(l)};\,\widehat{\Delta h}_{r-1}]$；当启用 `DynPKM` 时，Core 出口追加一次状态感知动态记忆读写（输入 $z_r$ 与软地板步内增量 $\widehat{z_r - \tilde{h}_{r-1}}$）。

2. **`InfiLoop` 双保险防懒惰旁路死锁（全 FP32；v0.2.1 `infi_unit_d1=True, beta=0.88`）**：
   - **打分与平滑软上限**：零偏置打分器 $\tilde{s}_r = w_{\text{infi}}^\top \operatorname{AnchorRMSNorm}(z_r)$（`bias=False`、Step-0 零初、归 `adamw_ctrl`）：
     - **v0.2.1 定版（`infi_unit_d1=True, infi_beta=0.88`）**：$s_r = \tanh(\tilde{s}_r) \in (-1, 1)$，$e_r = \exp(s_r) \in (0.3679, 2.7183)$；第 1 轮硬锁 **$D_1 \equiv 1,\ \gamma_1 \equiv 1,\ h_1 = z_1$**（防止 $e_1$ 顶天花板压扁后续 $r \ge 2$ 步长），$r \ge 2$ 执行 $D_r = 0.88\, D_{r-1} + e_r,\ \gamma_r = e_r / D_r$；
     - **v0.2.0 历史归档（`infi_unit_d1=False, infi_beta=0.90`）**：$s_r = 2\tanh(\tilde{s}_r/2) \in (-2, 2)$，$e_r = \exp(s_r) \in (0.1353, 7.3891)$，硬锁 $D_0 \equiv 0 \implies D_1 = e_1,\ \gamma_1 \equiv 1$，$r \ge 2$ 执行 $D_r = 0.90\, D_{r-1} + e_r,\ \gamma_r = e_r / D_r$；
   - 状态更新均统一为 $h_r = h_{r-1} + \gamma_r(z_r - h_{r-1}),\ \Delta h_r = h_r - h_{r-1}$；全 FP32 下 $D_r$ 永不上下溢且处处满足梯度不灭定理 $\frac{\partial\gamma_r}{\partial\tilde{s}_r} > 0$。
   - **$\gamma_r$ 均态参考（$s_j \equiv 0$）**：v0.2.1（$D_1=1, \beta=0.88$）下 $\gamma_{1..4,8,\infty}^{\text{init}} = 1.000,\ 0.5319,\ 0.3767,\ 0.3005,\ 0.1886,\ 0.1200$；v0.2.0（$S_{\max}=2.0, \beta=0.90$）下 $\gamma_{1..4,8,\infty}^{\text{init}} = 1.000,\ 0.5263,\ 0.3690,\ 0.2908,\ 0.1756,\ 0.1000$（边界区间 $r=2\text{–}\infty$ 为 `[0.0199..0.0020, 0.9838..0.8585]`）。
   - **对称几何深度采样（v0.2.1 训练期）**：`loop_train_min=1, loop_train_max=8, loop_train_peak=4, loop_train_decay=0.72`，按 $P(R=r) \propto 0.72^{|r-4|}$ 采样（理论均值 **`E[R] = 4.24`**，`R=1..8` 概率 `[8.3%, 11.5%, 16.0%, 22.3%, 16.0%, 11.5%, 8.3%, 6.0%]`），100% 命中 8 张共享池 `CUDAGraph`。

3. **`DynPKM` 全局共享双层动态 Product-Key 记忆库（50M v0.2.1 实证定版，总参 `6,652,674` / 值表 `6,291,456`）**：
   - **调用拓扑**：一套共享参数挂载于 **Prelude 第 2 块出口**（`stage="prelude"`, $dz = 0$，快速静态知识检索）与 **每圈 Core 末层出口**（`stage="core"`, $dz = \widehat{z_r - \tilde{h}_{r-1}}$，多轮演化状态条件检索），随递归深度反复按需读写事实与模式记忆。
   - **Product-Key 规格与查询去锥**：$H_{\text{pkm}}=2$ 头、`128 × 128 = 16,384` 槽（`k1, k2: [2, 128, key_dim=64]`、`values: Embedding(16384, val_dim=384)`、`topk=8` 即每头 4 槽、`cand_m=4` 每头子键各取 Top-4 组成 16 候选对再取 Top-4）；`q_proj(2d → 2·2·64)` 消费 `[rms_norm(h), dz]`，为防止查询向量各向异性锥化塌缩，分别维护持久化因果均值 **`q_mean_pre` / `q_mean_core`**（前向只读冻结均值去中心 + FP32 L2-norm，步末在 `post_step()` 以 `lerp(batch_mean, 0.1)` 零同步更新）。
   - **两级无辅助损失平滑 `tanh` 偏置均衡**：子键打分 $a_{1,2} = \sigma(\exp(\operatorname{clamp}(\texttt{log\_scale}, \le \ln 12)) \cdot \langle q, k\rangle)$（`log_scale` 初值 $\ln 4$），配两级零 `.item()` 去均值偏置——粗级子键 **`bias1 / bias2` 钳位 `±1.5`**（步长 `pkm_bias_lr=0.005`，`tot >= 4K` 护栏），细级槽偏置 **`slot_bias` 钳位 `±0.8`**（步长 `0.5 × pkm_bias_lr`，`tot >= 4M` 护栏），更新公式均用平滑 $\tanh\!\big((\bar{c}-c)/(\alpha\bar{c}+1)\big)$ 避免 `sign()` 震荡；检索值经 SwiGLU 门控混合 $\operatorname{SiLU}(W_{vg} h_{\text{norm}})\odot\sum_{j=1}^8 w_j V[\text{idx}_j]$ 后由 `v_out` 映回 $d$ 维。
   - **`AnchorRMSNorm` 内置于门控 $g$ 之内（核心防抵消铁律）**：标量门 $g = \sigma(W_{rg}[\operatorname{rms\_norm}(h), dz] + b_{rg}) \in (0,1)$ 严格包在 `out_norm = AnchorRMSNorm(d, init_scale=beta_dl)` 之外：

$$h_{\text{out}} = h + g \cdot \operatorname{AnchorRMSNorm}_{\beta_{\text{DL}}}\!\big(W_{\text{out}}\cdot \text{mem\_act}\big)$$

     彻底杜绝外置 RMSNorm 尺度不变性把标量门控 $g$ 数学抵消（复盘 v0.2.0 `MLA-Read-Gate` 教训）；稀疏值表 `dyn_pkm.values.weight` 独立划入第 6 优化器组 **`adamw_mem_table`（`5× adamw_lr = 5e-3, wd=0.0`）** 补偿稀疏命中梯度曝光稀释。

4. **KDA 影子步、MLA 原地槽与协议 ② 衔接（长程推理/云端阶段）**：
   - 思考中（$r < r_t^\star$）KDA 只读不可变 $S_{t-1}^\star$（`6.00 MiB` FP32 锁死 4060 Ti L2），停机（$r = r_t^\star$）原子 rank-1 提交；MLA 原地覆写当前槽位 `t_cur`，每 token 永远只占 **1 槽**；训练态逐轮序列 KDA/MLA 与推理态只读终态 $S_{t-1}^\star$ 之间的分布间隙由 **`§5.3`「协议 ② 两遍终态对齐」** 闭合。

### 3.3 自适应压缩与去噪注意力（`0.4B+` 长上下文门禁项：`Loop-Zoom NSA-MLA` + `4:1 GDLA` + 后训页对齐 `DMS`）
*(注：本节各项均为 `0.4B+ @ 8k–1M` 阶段验证或后训选项，不再堆入 50M 短上下文主干；其中原 `MLA-Read-Gate` 已被 50M v0.2.0 审计证伪并永久废弃。)*
1. **两级潜金字塔（`B1=64`, `B2=512`）+ 2 语义槽 / 2 高通锚点槽**：把 $c_{kv}\in\mathbb{R}^{512}$ 分 4 个 128 维子空间——2 槽平滑压叙事，2 槽对块内残差 $\Delta c_i = c_{kv,i} - \bar{c}_{\text{blk}}$ 做**高通尖峰池化**防止数字/实体被均值淹没；Step-0 零初始化退化为均值池化。
2. **Pre-RoPE 3D TMRoPE 质心池化**：对 `L3/L11` 维护 `17 KiB` 环缓暂存旋转前 $\hat{k}_{r,i}$，块闭合时池化未旋转键与 3D 质心 $\bar{\mathbf{p}}_m$ 再施一次 `UnifiedTMRoPE3D`（保高频通道 100% 范数，杜绝直接平均旋转键导致 98.4% 抵消）。
3. **因子化 `4:1 GDLA` 潜空间减法去噪 + 单 $W_{UV}$ 三路 `softmax` 融合（`0.4B+@8k+` 门禁）**：
   - 4 层 MLA 各增 4 个因子化共享噪声头 $Q_2$（`w_q2_nope + w_uk2`，统一缩放 $\text{scale}=1/\sqrt{d_h + d_r}$）；**`w_lambda` 温和冷启 `-2.0`**（$W_\lambda = 0$ 或 $\mathcal{N}(0, 0.02)$，$b_{\lambda,h} = -2.0 \implies \sigma(\lambda_h)|_{\text{Step-0}} \approx 11.92\%$，保留 88% 主信号且保证 $Q_2/W_\lambda$ 获非零梯度；整层归 `adamw_ctrl`）。
   - 三路分支（`cmp` 历史 L2 加 `Zero-Floor` 清长尾噪底、`slc` 选中 L1 原块、`win` 最近 512 因果窗）先在 512 维潜空间完成减法去噪与 `softmax` 凸组合门控 $g_h^b = \operatorname{softmax}_b(W_{\text{br},h}x + b_{\text{br}})$（冷启 C12 非对称偏置 `(+1.0, +0.5, -0.5)` $\to (0.556, 0.337, 0.124)$ 保方差），**仅调一次 $W_{UV}$** 再接外部乘法 `Post-SDPA Gate`：

$$o_{c,h}^b = \operatorname{SDPA}\!\big(q_{\text{abs},h}^{(1)}, C_{kv}^b\big) - \sigma(\lambda_h(x))\cdot\operatorname{SDPA}\!\big(q_{\text{abs},\lfloor h/4\rfloor}^{(2)}, C_{kv}^b\big),\qquad o_h = \sigma(g_h(x))\odot\Big(\sum_{b\in\{\text{cmp,slc,win}\}} g_h^b o_{c,h}^b\Big)W_{UV,h}$$

   - **~~Core 专属 `MLA-Read-Gate`~~（已实证证伪并永久删除）**：经对首轮 `step_006400.pt` 数学分析与 CPU 零重训干预（见 §6.3），正标量 `read_gate` 线性穿透无偏置 `wo` 后直接被 `post_attn_norm`（`AnchorRMSNorm`）的尺度不变性抵消，常态零作用、异常期反而钻 `eps=1e-6` 空子，已永久从全系列架构中移除。
4. **`Mean+Max` 专头防淹没路由 + 4 档静态变焦桶**：跨头打分 $s_m = 0.5\cdot\text{Mean}_h(p_{h,m}) + 0.5\cdot\max_h(p_{h,m})$，漏斗 Top-16 L2 → 128 L1 → `Twilight` 对齐 **4 静态硬件桶 `K_slc ∈ {0, 16, 32, 48}`**（外加步级休眠 `Gear -1` 跳读保写）；Coda `L15` 硬保底 $\ge$ Gear 1；`4k` 预训走 `cuDNN 9` 稠密单路（`opt4k`），`16k+` 切三路。
5. **后训可选页对齐写驱逐（`PT-2c` 1,500 步 `DMS`）**：**严禁在 50B 预训练开启！** 仅在后训用 2.5h 蒸馏出层共享 16-对齐分桶（`len_m ∈ {0,16,32,64}`）延迟驱逐（`W_delay=512–2,048`），硬保护 `<zoom_obs>/<frame_s>/高熵锚点`，跨层差分保真（`L3/L7` 高压、`L11/L15` 护槽）。

### 3.4 三块原生动态规划拼图
1. **`Prelude-Anchored` 块级并行持久计划槽 $P_c$（`C_p=64, M_p=8, d_p=256`，瓶颈分解 `2d → d_p → M_p·d_p`，全归 `adamw_ctrl`）**：
   - 锚定并行 Prelude 输出 $E_c$ 与邻态跃迁 $\delta^{\text{pre}}$ + 物理惊奇 $e^{\text{world}}$，走 Blelloch $O(\log N_c)$ 线性并行扫描（留存偏置 `[+0.5, +4.5]` 覆 `100 ~ 6,000+` tok）→ 严格右移 1 块 → 读侧 `SlotSelfAttn` 非线性子目标仲裁 → 零初残差/AdaLN 条件注入 Core（0 未来泄漏、保满秩 $h_r$、兼作后训 `Internal RL` 子目标接口）。
   - **四步纯张量零 `.item()` 严格零泄漏 C3 文档隔离算法**（将 `e_prelude`、`reset_mask` 补齐并按块长 $C$ 切分为 $[B, N_c, C, d]$ 与 $r_{c,i}\in\{0,1\}$）：
     1. **出块文档后缀掩码（防 $E_c$ 混入旧文档）**：$m^{\text{exit}}_{c,i} = \mathbb{I}\!\big[\sum_{j=i+1}^{C-1} r_{c,j} = 0\big]$，$E_c = \frac{\sum_i m^{\text{exit}}_{c,i} e_{c,i}}{\max(1, \sum_i m^{\text{exit}}_{c,i})}$；
     2. **块级重置与无泄漏差分**：$\text{has\_reset}_c = \bigvee_{i=0}^{C-1} r_{c,i}$，$k_c = (1 - \text{has\_reset}_c)\cdot\mathbb{I}[c>0]$，$\delta_c^{\text{pre}} = k_c\cdot (E_c - E_{c-1})$（首块与重置块完全平移等价）；
     3. **重置感知仿射扫描（Blelloch 结合律精确保持）**：$A_c = (1-\text{has\_reset}_c)\alpha_c,\; B_c = (1-\alpha_c)U_c,\; P_c = A_c P_{c-1} + B_c$；读侧严格右移 1 块得 $P_0^{\text{read}}=0,\; P_c^{\text{read}}=P_{c-1}$；
     4. **块内读掩码与 $\beta_{\text{DL}}$ 锚点尺度保护**（防跨边界块后半段偷读；读侧所有投影强制 `bias=False`）：$m^{\text{read}}_{c,i} = \mathbb{I}\!\big[\sum_{j=0}^{i} r_{c,j} = 0\big]\cdot\mathbb{I}[c>0]$，

$$\mathbf{p}_{\text{tok}}[c,i] = m^{\text{read}}_{c,i}\cdot\operatorname{AnchorRMSNorm}_{1.0}\!\big(\operatorname{pool\_proj}(P_c^{\text{arb}})\big),\qquad \Delta_{\text{plan}}[c,i] = m^{\text{read}}_{c,i}\cdot\tanh(\lambda_{\text{plan}})\cdot\operatorname{AnchorRMSNorm}_{\beta_{\text{DL}}}\!\big(W_{\text{out}}\mathbf{p}_{\text{tok}}[c,i]\big)$$

   - **独立阶段边界（已移出 50M 主干）**：`PreludePlanSlots` 不再编入 50M 主干代码与配置，正式去留门禁定在 **`0.4B-Total @ 2B tok (32k)`**（`ΔBPB <= -0.004` 保留，否则永久剥离）。
2. **后置双闭环元认知控制（`PT-2a` 独立校准，零拖累预训）**：50M v0.2.0 审计证实预训早中期在线训练 `VoI` 纯学噪音且拖慢 `+30.5%`，故将 `VoI` 彻底解耦为完训后冻结主干的独立校准工具 [`scripts/calibrate_voi.py`](../scripts/calibrate_voi.py)（`VoIHead(d_model)` 在 50M 仅 514 参，实战采用 `--lr 1e-3` 耗时 `74.03s` 即可收敛并原子落盘 `<ckpt>.voi.pt`，避开默认 `1e-2` 在无归一 `||h_prev|| ≈ 13.5–14.9` 下的过冲）；50M 实测验证了单调停机方向（`P(halt>0)` `14.96% → 30.30%`），同时也揭示裸 token 级 $\mathbb{I}[\Delta L_t \le 0]$ 的低信噪比贝叶斯上限（详见 §6.3），因此 `0.4B+ / 8.3B` `PT-2a` 同步冻结校准 `SV-Halt` / `~2M` $\hat{E}_\psi$ / Prefill 事前预算头时应升级为**带正计算代价边际 $\mathbb{I}[\Delta L_t \le c]$（$c>0$）或窗口/序列级期望增益**，协同驱动 **4D 弹性算力面（潜深 $r$ × MoE 宽 $k\in[0,8]$ × 注意力变焦 Gear × CoT 长度 $L$）**。
3. **`O-Backtrack` 正交回滚 & 稀疏高熵潜搜索**：后训 `Latent-PRM` 校准 $\hat{E}_\psi$ 后解锁；连续 2 步能量反升或震荡 $\kappa_r<-0.5$ 时，Gram-Schmidt 正交入库坏方向、回滚 `InfiLoop` 至最优快照并把失败专家叠入 **`96 B` 不应期迹**确定性换轨（**0 字节 KV/KDA 回滚税**）；仅对 `10%–15%` 高熵分叉词触发 `M=2`（端侧日用）/ `M=4→2`（端侧深思 & 云端 `B=512` RLVR）潜分支 + 出口 Top-2 `1L KDA-MTP` 弱决胜（$\lambda_{\text{mtp}}\le 0.1$）。

### 3.5 原生 `63M` 全模态前端与 `1L KDA-MTP (D=1)`
- **视觉**：`41M VisionOmniStem`（0-`.item()` GPU 融合 `GOP-95%` + `TimeChat-Online` 块级差分 + `OmniZip` 听音剪画 + `VisionZip` 语义槽），密排 OCR/小字由零增参 `<vzoom>` 无损放大原片回查。
- **音频**：`22M AudioOmniStem`（`12.5 Hz / 80 ms`），**主干仅吃 `Mimi RVQ-1` 纯语义码本 + 韵律摘要**，`RVQ 2–8` 声学波形下放独立 `150M` 全双工 Talker（细微声学靠 `<azoom>` 按需全码本回查）。
- **世界模型与投机（`0.4B+ / 8.3B` 阶段接入，已移出 50M 主干）**：`18M Stem-EMA SIGReg JEPA`（`+0.35%` FLOPs，训练防 Stem 欠拟合 / 推理做 $e^{\text{world}}$ 物理惊奇触发器）；**`1L KDA-MTP (D=1, 预算 44M，8.3B d_ff=2560 实算 45.1M)` 强制采用 `1L KDA + Dense SwiGLU`**（**严禁套用 MoE 块**，否则 8.3B 暴涨 5× 至 `227.7M`），配 FP8 草稿头 + KDA 快照回放无损校验 + 遇 `targets[:, t] == BOS` 时严格清零跨文档 `out_h` 边界（或掩去该步 MTP 损）。

---

## 四、Pretrain Step-0 十六条硬接口契约与 `0.4B-Total` 止损门禁

### 4.1 Step-0 十六条契约总表（一次预埋，后训/1M/RLVR 零重构）

| 编号 | 契约名称 | Step-0 落地硬要求 |
| :---: | :--- | :--- |
| **C1** | **统一打包演进契约** | `50M` 纯文本代理采用单轨 `TokenStream (uint16 [BOS]+doc → reset_mask)`；`0.4B / 8.3B` 正式版平滑升维至 `6-Track (0..5)`（`segment_id[t] != segment_id[t-1]` 统一生成 `segment_reset` 与 `cu_seqlens`） |
| **C2** | **3D TMRoPE 与基频演进** | 实数 3D 坐标编码；RoPE 基频：`50M (T=1024)` 锁 `base=10,000`，`0.4B / 8.3B S1 (4k)` 锁 `base=500,000`（`S2/S3 16k→1M` 配合 ABF/YaRN 升频）；`(4,8,4)` 严格 `L3/L11 RoPE, L7/L15 NoPE` |
| **C3** | **变长段四通路全隔离** | 遇 `reset_mask / segment_reset` 必须四通路同步清零隔离：① KDA 态 $S_t$；② KDA 因果 `dwconv (k=4)`；③ `PreludePlanSlots` $P_c$ 四步清槽；④ **MLA 文档块对角因果掩码**（`doc_id = cumsum(reset_mask)`，`50M` 稠密 SDPA 传块对角 mask / `0.4B·8.3B` FA3 传 `cu_seqlens`）+ MTP 文档边界掩码 |
| **C4** | **MLA 极简 Norm 与因子化 $Q_2$** | 严禁 post-$W_{UK}$ Norm（已移除 `k_nope_norm`）且同步移除 post-$W_Q$ Norm（`q_nope_norm / q2_norm`），仅留 `PreAttnNorm(x)` + `kv_norm(c_kv)` + `kr_norm(k_rope)`；$Q_2$ 因子化 `w_q2_nope + w_uk2` 且共享 `scale = 1/sqrt(d_h + d_r)` |
| **C5–C6** | **原生控制词槽 / `UnifiedHaltingRouter`** | `64k SuperBPE` 末 256 槽预留 `<think>/<vzoom>/<azoom>/<zoom_obs>` 等；单步 Decode 与 Prefill 共用一套停机与缩放逻辑 |
| **C7–C8** | **三点隐态抽头 / `1L Dense KDA-MTP` 快照回放** | 暴露 `h_loop1 / h_core_final / h_coda_mid` 供 150M Talker 与 80ms 打断；MTP 强制采用 Dense SwiGLU（禁 MoE 块），支持 KDA 状态克隆回放与 `BOS` 边界掩码 |
| **C9–C10** | **同源 `shared_blockwise` FP8 / 训推零漂移门禁** | 训练与 RLVR 两端严守同源 MXFP8/Blockwise 核，单测锁死 `check_rollout_train_logp_parity()` 满足 `\|Δlogp\| < 0.03` |
| **C11–C12** | **`PyramidCacheLayout` / 非对称与 `w_lambda` 冷启** | KV 结构预留 L1/L2 句柄与 `17 KiB` Pre-RoPE 环缓；三路 `softmax` 门控偏置硬锁 `(b_win=+1.0, b_slc=+0.5, b_cmp=-0.5)` + `L_route / L_gate-floor`；`4:1 GDLA` `w_lambda` 偏置硬锁 `-2.0`（$\sigma(-2.0) \approx 11.92\%$） |
| **C13–C14** | **静态 4 桶 `R3-Full` 回放 / 休眠写侧 `DMS`** | 锁死 `K_slc∈{0,16,32,48}` 静态桶；Rollout 导出 `exit_depth (1B) + u_in_t* + expert_id + zoom_gear (2b) + keep_mask (1b)`；`dms_mode="off"` 休眠 |
| **C15** | **~~6D $\mathbf{u}_r$ + `MLA-Read-Gate`~~ → 有界锚点 + 软地板差分路由 + `DynPKM`（v0.2.0/v0.2.1 实证修订）** | 原 `6D u_r`/`film_net` 与 `MLA-Read-Gate` 已由 50M v0.2.0 实证证伪并永久删除；v0.2.1 主干定版阻尼正交锚点 `anchor_orth_decay=0.55` + 单元 $D_1$ `InfiLoop (beta=0.88)` + 单相软地板 $\widehat{\Delta h}$ + Core 非对称 MoE + 全局 `DynPKM`（`out_norm` 内置于门控 `g`）；`O-Backtrack` / `router_bias_ext` 后置至 RLVR 阶段 |
| **C16** | **计划槽 $P_c$、`MTP`、`GDLA` 与 `VoI` 阶段解耦契约** | `PreludePlanSlots`、`1L KDA-MTP`、`4:1 GDLA` 不再堆入 50M 主干，改归 `0.4B-Total` 及以上阶段门禁验证；`VoI` 与 Prefill 事前预算头改走完训后冻结主干独立校准（[`scripts/calibrate_voi.py`](../scripts/calibrate_voi.py)） |

### 4.2 `0.4B-Total / MoE-2B-A0.4B` 门禁验收与早停止损线（先验证、再烧 50B 正式预算）
在正式开训 `8.3B (50B)` 前，先用本地 `4060 Ti`（`50M/150M` 跑 `CompleteP` 坐标校验 + 35h `RegMix`）与 `AutoDL RTX 5090`（单卡 `0.4B-Total / 10B ~¥112` 做极速消融、8 卡 `MoE-2B-A0.4B / 10B ~¥180–360` 做半宽 `CompleteP` 核验）完成全部关键单变量门禁：
1. **无界循环外推**：$r \in \{4, 8, 16, 32\}$ 保持潜深度增益 $\varphi \ge 0.46$、无发散、MoE 跨轮 Jaccard `< 40%`；
2. **`Loop-Zoom + 4:1 GDLA`**：`32k–128k` NIAH $\ge 95\%$ 且多跳 `RULER` 反超纯 `MoBA` $\ge +2\%$；
3. **持久计划槽 $P_c$**：`0.4B-Total @ 2B tok (32k)` 上长文 / 代码 / Gold-BPB 净降 $\ge 0.004$（不达标直接关闭剥离）；
4. **音频 `RVQ-1` 分流 & 等参 `ReLU²`**：`Audio-QA` BPB 持平或反降；`ReLU²` 若在等 FLOPs 下 6 域 BPB 降 $\ge 0.005$ 则替换 `SwiGLU`，否则守 `SwiGLU`。

---

## 五、50B 原生真实世界训练方法与 Omni-RLVR 蓝图

### 5.1 数据哲学（50B 机械去污原生包，拒绝 AI 洗稿与预训蒸馏）
- **配比由本地 `4060 Ti (0 CU, 35h / ¥3.3 电费)` 实测定案**：用 `50M` 缩放全模态代理跑 `36 组 × 200M` (`RegMix`) + `150M` 代理跑 Top-3 × `1B` (`AutoScale`)，锁定 `en / zh / code / math / vision / audio` 6 域最优配比。
- **反过拟合与原生红线**：50B 总预算采用 **`~35B–40B` 唯一真实语料（$U_D / N_{\text{moe}} \ge 4.2$ 极度安全，轻度 1.2–1.5× 重复顶级真实数/码/书籍）**；**0% LLM 重写改写、0% 外部教师 Logit 蒸馏**，保留真实论坛/Issue/Commit/口语/原生音视频分布；统一预处理为 **`MDS` 流式分片（~249 GB，图片 1fps 384p JPEG，语音预编 Mimi `uint16`）**。

#### 5.1.1 机械去污、阶段化自然切块、文档级实时缺口交错与 `mix_manifest.json` 五道门禁
针对实盘暴露的三大数据管线病灶（桶级顺序块写致单批单域与验证窗 0% 丢域、数百万 token 巨篇未切块独占数十步、缺失离线验证窗门禁），全系列数据打包严格执行以下五项工程规约：

1. **文件级 Schema 预检（Schema Pre-Filter）**：启动切分前仅读 Parquet Arrow Schema，剔除无正文列的纯元数据分片（如索引表），将跳过清单写入 `mix_manifest.json` 的 `skipped_metadata_files`，禁止空文件占位导致子桶配额提前枯竭。
2. **纯机械退化文本过滤**（严守 §1.1：0 AI 洗稿、0 丢正常简单句）：
   - 最小长度：过滤 `< min_doc_chars`（散文 `64` 字符，代码/数学 `32` 字符）；
   - 损坏与重复垃圾拦截：剔除 `\ufffd` / 非打印控制符占比 `> 5%`、连续相同非空行 $\ge 20$ 次、64 字符滑动块去重率 `< 0.25` 的机器日志/空白表、或 minified 单行代码（平均行长 `> 4,000` 字符且无换行）。
3. **阶段化超长文档自然边界切块（`split_long_doc_natural`）**：
   - **分阶段上限**：
     - **`50M` 本地代理（`T=1024, batch=32k`）**：硬锁 **`max_doc_chars = 12,000` / `max_chunk_tokens = 4,096`**（单段至多占一个 `32k` 训练批的 `12.5%`、占 `131k` 验证窗的 `3.1%`）；
     - **`S1`（`0.4B-Total / MoE-2B-A0.4B / 8.3B`, `T=4k`）**：硬锁 **`max_doc_chars = 16,000` / `max_chunk_tokens = 8,192`**；
     - **`S2 / S3`（`16k → 128k → 1M`）**：长文池放开至阶段上下文上限（整仓代码/整书不截断），其中 $\ge 35\%$ S1 短文回放池沿用 `16,000` 字符切块包。
   - **逆向断口优先级（在 `[0.65 * max_doc_chars, max_doc_chars]` 搜索窗内逆向查找）**：`① "\n\n"`（段落/章节） → `② 代码顶层声明 ("\ndef ", "\nclass ", "\nfunction ", "\nfn ", "\nstruct ") 或 "\n"` → `③ 句末标点 ("。！？.!?")` → `④ 仅当全无断口时硬切并走退化复检`。尾段 `< 128` 字符并回前段（允许前段宽容 `+256` 字符）。
   - **防单书刷屏双保险**：每个子桶维护容量 **`256` 段**的本地蓄水池（shuffle buffer）将同一长文档切出的多段打散投放；`50M` 小代理额外设 **`max_chunks_per_doc = 8`**（防止单本百万字 PDF 独占整桶配额；`50B` 正式大包不限段数，靠跨分片蓄水池打散）。
4. **文档级实时缺口加权随机交错写入算法（彻底废除桶级大块顺序写）**：
   - 单分片采用确定性种子 `PCG64(seed + shard_id)`（零跨分片文档重叠）、基准平滑常数 $L_{\text{bar}} = 1024$。每写入 1 篇切块，实时计算活跃域缺口 $\Delta_d = p_d (T_{\text{cur}} + L_{\text{bar}}) - T_{\text{dom}}[d]$，仅从正缺口域按 $\Delta_d$ 比例加权随机抽域（超额域自动暂停等待补齐）；再在选定域内按同构子桶缺口 $\Delta_b = p_{b|d} (T_{\text{dom}}[d] + L_{\text{bar}}) - T_{\text{bkt}}[b]$ 抽子桶；最后从该子桶 256 槽蓄水池随机弹出 1 篇自然切块，严格写入 `[BOS] + ids[:max_chunk_tokens]`（`uint16`）并记录文档元数据 `(shard_id, offset, n_add, dom, bkt)`。
   - **耗尽纪律与数学上界**：单子桶耗尽时配额仅在**同域**活跃子桶重归一；若**整域耗尽**立即报错停工（禁止静默借用他域改变配比）。该算法严格保证任意连续窗 $W$ 内各域误差满足 $|\text{actual}_d(W) - p_d W| \le \text{max\_chunk\_tokens}$，确保任意 `32k` 训练批与 `131k/262k` 验证窗全活跃域均匀分布。
   - **`TokenStream` → `6-Track (C1)` 平滑演进**：`50M` 代理期以 `uint16 .npy` + `TokenStream` 承载，`reset_mask = (x == bos_id)` 驱动 C3 四通路全隔离 + MTP 边界掩码；`0.4B / 8.3B` 正式期升级为 `MDS` 6 轨包（`0: token_ids, 1: modality_id, 2: segment_id, 3: pos_3d, 4: loss_mask, 5: aux_ref`），由 `segment_id[t] != segment_id[t-1]` 生成 `segment_reset` 与 `cu_seqlens`，同一实时缺口交错算法原生复用于 6 域。
5. **`mix_manifest.json` 五道强制校验门禁（离线编码收尾自动跑，失败即非零退出）**：
   - 收尾按 `dataset.compute_val_cut` 同源算法定位 `val_start`，写入 `audit` 与 `gate_passed`；`src/train.py` 装载含 `mix_manifest.json` 目录时若 `gate_passed != True` 直接拒跑：
     1. **全局域占比门禁**：各域绝对偏差 **`≤ ±1.5%`**；
     2. **验证切分区间门禁 (`val_split`, 尾部 `val_fraction=0.02`)**：各域绝对偏差 **`≤ ±2.5%`**；
     3. **精确评估窗门禁 (`eval_window = [val_start, val_start + eval_batches × EVAL_BATCH_ROWS × seq_len)`)**：各域绝对偏差 **`≤ ±4.0%`** 且**任一域严禁低于 `0.5 × target_ratio`**（彻底杜绝 0% 丢域；推荐 `50M` 将 `eval_batches` 设为 `32` 即 `262k` tok 进一步降方差）；
     4. **全域 `32k` 训练窗均匀度与单篇上限门禁 (`window_32k_audit`)**：**`≥ 95%`** 的 `32k` 窗包含全部活跃域；任意 `32k` 窗单域最高占比 **`≤ target_ratio + 0.25`**；`max_single_doc_tokens ≤ max_chunk_tokens`；
     5. **去污清账**：完整记录 `skipped_metadata_files`、`filtered_low_entropy_docs` 与 `doc_len_percentiles (p50/p95/p99/max)`。

### 5.2 优化器、稳定化与 3 阶段解耦调度
- **优化器主栈**：`Polar Express (5步)` + **`NorMuon`**（主干白名单 2D/3D 权重）+ **`Cautious Weight Decay (CWD)`** + `C-AdamW`（Embed / 控制路由黑名单 / Norm·Bias·Conv）+ `CompleteP (α=1)`（同步缩放 AdamW `eps`）+ WSD `CPU-EMA / 末 5–8 ckpt Souping`。
- **两大必装稳定保险丝**：
  1. **MLA `MuonClip (QK-Clip, τ=100)`（同步覆盖 $Q_1$ 与 $Q_2$）**：训练期分块无梯度同步追踪 $Q_1$ 峰值 $S_{\max,h}^{(1)}\in\mathbb{R}^H$ 与 `4:1 GDLA` 共享噪声头峰值 $S_{\max,g}^{(2)}\in\mathbb{R}^{H/4}$（多卡 `all_reduce(MAX)`，零 `.item()` GPU 原地更新），更新后对超阈值的头同步裁剪：
     - $Q_1$ 头 $h$：$\gamma_h^{(1)} = \min(1, \tau / S_{\max,h}^{(1)}) \implies W_{Q1,\text{nope}}^{(h)} \leftarrow (\gamma_h^{(1)})^{0.5} W_{Q1,\text{nope}}^{(h)},\; W_{UK}^{(1,h)} \leftarrow (\gamma_h^{(1)})^{0.5} W_{UK}^{(1,h)},\; W_{Q1,\text{rope}}^{(h)} \leftarrow \gamma_h^{(1)} W_{Q1,\text{rope}}^{(h)}$；
     - $Q_2$ 噪声头 $g$：$\gamma_g^{(2)} = \min(1, \tau / S_{\max,g}^{(2)}) \implies W_{Q2,\text{nope}}^{(g)} \leftarrow (\gamma_g^{(2)})^{0.5} W_{Q2,\text{nope}}^{(g)},\; W_{UK}^{(2,g)} \leftarrow (\gamma_g^{(2)})^{0.5} W_{UK}^{(2,g)},\; W_{Q2,\text{rope}}^{(g)} \leftarrow \gamma_g^{(2)} W_{Q2,\text{rope}}^{(g)}$；
     - **铁律不变：绝不缩放共享 `w_dkv`（含 $W_{DKV} / W_{KR}$）、`kv_norm`、`kr_norm`！**
  2. **`MXFP8 (1×32 UE8M0)` 必须用 `RCEIL`（向上取整 2 的幂）**；精度孤岛：`MoE Router / 偏置 / KDA 递推态 S_t / KDA q,k L2-norm / MLA Softmax / AdaLN 条件编码 / InfiLoop 标量态` 强制 **FP32**，`Embed / 主与 MTP 头 / 首尾层 / Peri-LN / SV-Halt` 保 **BF16**；开 `8-bit Opt + BF16g` 时强制随机舍入 **`BF16-SR`**。
- **批大小渐进热身 + 3 阶段解耦（50B）**：守住单卡微批 `B_tok=16k`，调累积步数走 **`128k (2B) → 256k (8B) → 512k (40B)`**（仅 `+0.8%` 耗时换高早期步数效率）；三阶段解耦：**S1 (`0–70%`, `4k`, Stable LR)** → **S2 Mid-Training (`70–85%`, Stable/0.5× LR, `16k→128k` + 整仓代码/长文, ≥35% S1 回放)** → **S3 Annealing (`85–100%`, `1-sqrt` 严格退火归零 `η_min=0` + `WSD-S` 留 Stable 断点, `32k+1M` 混合，末 10% 冻结 `router_bias_lr=0`)**。

#### 5.2.1 优化器六组白/黑名单契约与全家族 CompleteP ($\alpha=1$) 超参缩放表
**彻底废除 `min(p.shape[-2:]) < 16` 等脆弱维度阈值**（该阈值在 `50M` 将 `film_net / plan_slots` 漏入 `NorMuon` 引爆 AdaLN 系数，在 `8.3B (H=16)` 更会将 `w_beta / w_lambda / 2D a_bias` 全部漏入 `NorMuon`），改按**模块类型与路径归属 + 装配期白名单硬断言**强制划分 5 组（启用 `DynPKM` 时自动挂载第 6 组 `adamw_mem_table`，关闭时回落 5 组零破坏）：

| 参数组 | 优化器 | LR 倍率（相对 $\eta_{\text{muon}}$） | Weight Decay | 精确归属规则（模块类型 / 路径） |
| :--- | :--- | :---: | :---: | :--- |
| **`muon_pc`** | `NorMuon + CWD` | `1.0` | `0.1` | 仅限 `prelude.*`、`coda.*`、`mtp_block.*`、`mtp_proj`（及未来 `Omni-In` 骨干 Linear）中 `ndim ∈ {2,3}` 且命中主干白名单的权重 |
| **`muon_core`** | `NorMuon + CWD` | `core_lr_scale` | `0.1` | 同上主干白名单，但路径属 `core.*` |
| **`adamw_embed`** | `Fused AdamW` | `adamw_lr_scale` *(大档可独立设 `embed_scale`)* | `0.0` | `isinstance(m, nn.Embedding)` 或名称含 `wte / wpe / lm_head / embed`（`tie_embeddings=True` 自动去重；`dyn_pkm.values.weight` 优先拦截归第 6 组） |
| **`adamw_ctrl`** | `Fused AdamW` *(CUDA 直走 `_fused_adamw_`)* | `adamw_lr_scale` | `0.01` | **2D 控制/门控/路由黑名单**（严禁入 `NorMuon`）：50M v0.2.1 为 `router`、`infi_scorer`、`w_beta`、`dyn_pkm` 投影与子键（28 张量 / `411,392` 参；v0.2.0 无 PKM 为 22 张量 / `70,912` 参）；`0.4B+` 阶段扩展项（`plan_slots`、`w_lambda` 等）同归此组 |
| **`adamw_nodcy`** | `Fused AdamW` | `adamw_lr_scale` | `0.0` | **Norm / Bias / Conv / 0D-1D 黑名单**：所有 `AnchorRMSNorm / RMSNorm / LayerNorm`；所有 `*.bias` 及末段含 `bias`（显式捕获 1D `a_bias`、`alpha_bias`）；所有 `Conv` / `q_conv/k_conv/v_conv`；所有 `ndim < 2` 标量/向量参数（含 `dyn_pkm.log_scale` / `out_norm.weight` / `read_gate.bias`） |
| **`adamw_mem_table`** *(第 6 组，启用 `DynPKM` 时挂载)* | `Fused AdamW` | **`5 × adamw_lr_scale`** *(50M 下 `5.0e-3`)* | **`0.0`** | 精确匹配 `dyn_pkm.values.weight`（`16,384 × 384 = 6,291,456` 参），以 `5× adamw_lr` 无衰减补偿稀疏槽曝光稀释 |

- **`NorMuon` 强制白名单硬断言**（在 `build_optimizer` 末尾执行，凡落入 `muon_pc / muon_core` 的参数末段叶子名不在以下集合直接 `raise ValueError` 阻断启动）：
  - 50M v0.2.0 / v0.2.1 现行 `MUON_ALLOWED_LEAVES = {"wq.weight", "wk.weight", "wv.weight", "wo.weight", "w_a1.weight", "w_a2.weight", "wg1.weight", "wg2.weight", "w_dkv.weight", "w_q_nope.weight", "w_uk.weight", "w_uv.weight", "w_q_rope.weight", "w_gate.weight", "w_s_gate.weight", "w_s_up.weight", "w_s_down.weight", "moe.w_gate", "moe.w_up", "moe.w_down"}`
  - 50M v0.2.1 启动清账精确核验（`total = 298 张量 / 47,886,822 参数`，加 18 个持久化缓冲共 `316` `state_dict` 键）：`muon_pc = 109t / 16,752,640p (lr=8e-3, wd=0.1)`、`muon_core = 55t / 7,610,368p (lr=4e-3, wd=0.1)`、`adamw_embed = 1t / 16,777,216p (lr=1e-3, wd=0)`、`adamw_ctrl = 28t / 411,392p (lr=1e-3, wd=0.01)`、`adamw_nodcy = 104t / 43,750p (lr=1e-3, wd=0)`、`adamw_mem_table = 1t / 6,291,456p (lr=5e-3, wd=0)`。未来 `0.4B+` 阶段若接入 `4:1 GDLA` / `MTP` / `Omni-In` 主干 Linear 权重，须显式注册白名单叶名，严禁绕过断言。

- **全家族四档 CompleteP ($\alpha=1$) + WSD 实操超参缩放表**：以 `50M`（$d_0=256, N_{\text{eff},0}=24$）为基准，宽度倍率 $m_W=d/256$、深度倍率 $m_L=N_{\text{eff}}/24$；`NorMuon` 谱范数自动满足宽度不变性，`C-AdamW` 控制组遵循 CompleteP $\eta \propto m_W^{-1}$ 且 `adamw_eps` 严格按 $(m_W \cdot m_L)^{-1}$ 同步缩放：

| 超参维度 | `50M` 本地代理 v0.2.1 (`4060 Ti 8GB`) | `0.4B-Total` 轻门禁 (`1×5090`) | `MoE-2B-A0.4B` 半宽同构 (`8×5090 / 1×H800`) | `8.3B-A1.3B` 主力 (`4×H800 SXM` / `8×5090`) |
| :--- | :---: | :---: | :---: | :---: |
| **骨干 / $d$ / $N_{\text{eff}}$ ($m_W, m_L$)** | `(4,4,4)` $d=256, N_{\text{eff}}=24$ (`1×, 1×`) | `(4,8,4)` $d=512, N_{\text{eff}}=40$ (`2×, 1.67×`) | `(4,8,4)` $d=1024, N_{\text{eff}}=40$ (`4×, 1.67×`) | `(4,8,4)` $d=2048, N_{\text{eff}}=40$ (`8×, 1.67×`) |
| **总参 / 非词表 / 预算** | `47.89M` (`47,886,822`, 316 键) / `31.11M` / `0.21B` & **`1.507B`** *(v0.2.0 `51.48M`)* | `405.4M` / `371.9M` / `2B–10B` tok | `2.145B` / `2.078B` / `10B` tok | `8.361B` / `8.227B` / `50B` tok |
| **序列长 $T$ & 全局批 $B_{\text{tok}}$** | `T=1024`, `B=32k` | `T=4096` *(门禁含 `32k`)*, `B=128k–256k` | `T=4096`, `B=256k` | `S1: T=4096`, **`128k(2B)→256k(8B)→512k(40B)`**；`S2/S3: 16k→1M` |
| **单卡微批 & 梯度累积** | **`micro=8` (`8k`), `accum=4` (`ckpt=kda+deep3`)** | `micro=4` (`16k`), `accum=8–16` | `micro=4` (`16k`), `accum=16/N_gpu` | 锁单卡 `B_tok=16k` (`4×4k` / `1×16k`)；`4×H800`: **`accum=2→4→8`**；`8×5090`: **`1→2→4`** |
| **$\eta_{\text{muon}}$ (`muon_pc`)** | `0.008` | `0.008` | `0.008 – 0.010` | `0.010 – 0.012`（`128k→512k` 温和跟批） |
| **`core_lr_scale`** | `0.50` ($1/\sqrt{R}$, $R=4$) | `0.50`（$R>4$ 取 $\min(0.5, 1/\sqrt{R_{\text{eff}}})$） | `0.50` | `0.50`（Hybrid 90/10 仍守 `0.50`） |
| **`adamw_lr_scale` / `mem_table`** | `0.125` (`1.0e-3`) / **`5×` (`5.0e-3`, wd=0)** | `0.06 – 0.075` (`4.8e-4 – 6.0e-4`) | `0.035 – 0.04` (`3.0e-4 – 4.0e-4`) | `0.02 – 0.025` (`2.0e-4 – 3.0e-4`) |
| **`adamw_eps` (CompleteP 同步)** | **`1e-8`** | **`3e-9`** | **`2e-9`** | **`1e-9`** |
| **WSD 调度 + 退火 + 融合** | `0.21B: Warmup 300 / 1.5B: Warmup 500` → `Stable` → `20% 退火` (`η_min=0.01`) | `Warmup 500` → `Stable 70%` → `Mid 15% (0.5×)` → `1-sqrt 15%→0` | 同左 + `CPU-EMA(0.999)` | `S1 0–70% Stable` → `S2 70–85% 0.5×` → `S3 85–100% 1-sqrt→0` + `WSD-S` 断点 + 末 `5–8 ckpt Souping` |
| **梯度裁剪 & 偏置步长** | `grad_clip=1.0`, **`router_bias_lr=0.002`**, **`pkm_bias_lr=0.005`**（`bias1/2 ±1.5`, `slot_bias ±0.8`） | `grad_clip=1.0`, **`bias_lr=0.001`** | `grad_clip=1.0`, **`bias_lr=0.001`** | `grad_clip=1.0`, **`bias_lr=0.001`**（**S3 末 10% 归 `0`** 冻结路由） |

### 5.3 五轴防崩盘解锁课程与纯客观 Omni-RLVR
1. **S1 (`4k`)**：仅开 `MoE (固定 k=4)` + `Loop (R=1→2→4→Hybrid 90/10，10% 重尾随机 TBPTT 70% k=2 / 30% k=4，90% 主体死守 Full BPTT)` + `Omni Stem (前 5% 高 LR 暖身)`；锁死 `Loop-Zoom` 稠密单路、`DTop-p` 关、`SV-Halt` 冻、`DMS` 关。
2. **S2/S3 (`16k→1M`)**：`T≥16k` 先锁 `Gear 2` 稳住 `Loop-Zoom` 路由自蒸馏，末 15% 解锁 4 档变焦 + **协议 ② 两遍终态对齐**。
3. **PT-0 / PT-1（轻量格式与工具 SFT）**：仅做最小化指令/对话/`<vzoom>/<azoom>` 工具与 1M 稀疏证据激活（防过训熵塌缩，守熵地板 $H \ge 0.35\text{ nats}$），解锁 **`DTop-p k∈[0,8]`** + `D-LoopOPD` 自蒸馏。*(注：若未来想额外刷榜单，可在此处低成本可选外挂 `200M Strict-1:1 Top-16 OPD`，默认原生路线关闭。)*
4. **PT-2（冻结校准与可选写压缩）**：`PT-2a` 冻结主干校准 `SV-Halt` + $\hat{E}_\psi$ + $\tau$ + 事前预算头 → `PT-2c` 可选 1.5k 步页对齐 `DMS`。
5. **PT-3（客观环境 Omni-RLVR）**：
   - 算法核心：**`RLTT-SAPO`**（Qwen 平滑软门控 $\tau_{\text{pos}}=1.0 < \tau_{\text{neg}}=1.05$ + `Dr.GRPO` 去 $\sigma$ 偏置 + `CISPO` 保分叉词梯度）+ **`R3-Full (Depth × Expert × Zoom × keep_mask)`** + **`GRESO + POPO`**（事前滤死题 + 优先级回放池）+ `CDB` 3 队列并发 Rollout（`B=256/512`，深步直读终态快照反传末 $k$ 步提速 `~2×`）；
   - **奖励与密度塑形**：纯客观验证（代码单测/数学符号验/视觉 `<box>` GIoU/音频 tIoU+WER+静音乱序反事实/1M 证据块 ID），采用 **“仅正解组内相对信息密度奖励”** + `CODI` 潜思自蒸馏（绝不对错题扣长度分！）；`PT-3a` 先冻停机门冲纯能力，`PT-3b` 最后解锁 4D 联合策略梯度与 `O-Backtrack`。

### 5.4 训练期结构健康探针与异常熔断机制

#### 5.4.1 三层低开销探测架构（Loop-Omni v0.2.0 / v0.2.1 现行版）
1. **Tier-1（步级零同步 GPU 累计 → 每 `log_every` 步读出，额外开销 `< 0.1%`）**：
   - `grad_norm`（v0.2.1 折叠裁剪由 `_compute_grad_norm` 算出并经双槽异步读回零气泡写回）、**`step_record['loop_steps']`**（补记每步真实随机深度 $R$）、**`grad_high_frac_50`**（50 步滑窗内 `grad_norm > 15` 占比，修复随机深度下浅步插花掩盖深步连炸的盲区）、`mla_max_logit_peak`（`muon_clip_tau > 0` 时追踪）与 `muon_clip_triggers`、`moe_counts` 窗口快照、`vram_alloc_gib / vram_res_gib`（纯分配器查询零同步）、滑动 50 步 `loss_std` 与 $\lvert\Delta\text{loss}\rvert > 0.5$ 占比。
2. **Tier-2（评估期结构探针 → 首次固定在 `step = warmup_steps`，之后每 `eval_every` 步在固定验证批上 `no_grad` 执行）**：
   - 写入 `metrics.jsonl` 事件 `{"event": "health", "step": ..., ...}` 与 `stdout.log` 精简单行 `[health]`（精确对接 `LoopOmniModel.diagnostic_stats` 14 键，启用 `DynPKM` 时自动扩展为 **20 键**，附加 `pkm_slot_active_ratio / pkm_slot_max_load / pkm_bias_abs_max / pkm_gate_prelude / pkm_gate_core_mean / pkm_adj_query_cos`）；
   - 同步观测多深度曲线：`loop_depth_delta_bpb`（`bpb(1) - bpb(R)`）、`loop_extrap_delta_bpb`（`bpb(R) - bpb(2R)`）与 **`loop_extrap16_delta_bpb`**（`bpb(R) - bpb(4R)`），以及正交工作区稳态指标 **`h_orth_ratio`**（$\|h_\perp\| / \|e\|$）。
3. **Tier-3（自动熔断早停器 — 已在 Round-2 v0.1.0 第 400 步实战救命止损）**：
   - **`CRITICAL`（单次触发立即熔断）**：写 `health_abort` 事件 → 原子落盘 `step_XXXXXX_abort.pt` 供事后解剖 → 非零退出码、`exit` 记 `reason="health_abort"`；
   - **`REDLINE`（`step >= warmup_steps` 后连续 2 次探针越线即熔断）**：防单批随机抖动误杀，确保最迟在 400–800 步内自动止损。

#### 5.4.2 探针字段、正常健康区间与红线熔断阈值总表（v0.2.0 / v0.2.1 现行口径）
*(注：随 v0.2.0 精简重构，已删除过时假告警 `film_scale_*` / `film_shift_*` / `stars_*` / `gdla_lambda_mean` / `mla_read_gate` / `plan_lambda_abs` / `voi_*`；v0.2.1 新增 6 项 `DynPKM` 观测探针。)*

| 探针指标（JSON 字段名） | 定义与采样位置 | 正常健康区间 | 黄线告警 | 红线熔断线（自动停跑） |
| :--- | :--- | :---: | :---: | :--- |
| **`infi_gamma_r`** (`[g1..gR]`) | `InfiLoop` 各轮平均 $\gamma_r$（v0.2.1 `D_1=1, β=0.88`；v0.2.0 `D_0≡0, β=0.90`） | `g1≡1.0`；v0.2.1 1.5B `R=8` 实测 `[1.0, 0.75, 0.40, 0.20, 0.12, 0.10, 0.09, 0.085]` | 任一 `g_{r≥2} < 0.08` 或 $\lvert s_r\rvert$ 均值 `> 1.7` | **`CRITICAL`: `g1 < 0.999`**；**`REDLINE`: `mean(g_{2..R}) < 0.05` 或任一 `g_{r≥2} < 0.03`** |
| **`core_rel_diff`** | $\lVert h_{\text{core\_final}} - h_{\text{loop1}}\rVert_2 / (\lVert h_{\text{loop1}}\rVert_2 + 10^{-6})$ | **`0.10 – 1.20`**（v0.2.1 1.5B 终盘 `0.4207`）；且 `rel_diff(e→h1) ≥ 0.10` | `< 0.06` 或 `> 2.0` | **`CRITICAL`: `< 0.015` 或 `> 3.0`**；**`REDLINE`: `< 0.03`**（Core 循环死锁！） |
| **`h_orth_ratio`** | 终态正交工作区相对范数 $\lVert h_\perp\rVert_2 / \lVert e\rVert_2$ | **`0.15 – 2.00`**（v0.2.0 `0.76–1.07`；v0.2.1 `0.91` [0.21B] / `1.78` [1.5B]） | `> 2.5` | 仅告警，用于早期捕捉外推状态膨胀 |
| **`loop_depth_delta_bpb`** / **`loop_extrap_delta_bpb`** / **`loop_extrap16_delta_bpb`** | `bpb(1)-bpb(R)` / `bpb(R)-bpb(2R)` / `bpb(R)-bpb(4R)` | 深度净降损 `> +0.005`（v0.2.1 1.5B 实测 `+0.0302`）；外推零显著回弹 | `loop_depth_delta_bpb <= 0.0`（30% 进度后） | 仅告警/供门禁否决，不强制早停 |
| **`moe_core_active_ratio`** | Core/PC 各层单相活跃专家占比（`cnt > 0` 于 `≥4096` tok 窗） | **`85% – 100%`**（v0.2.1 1.5B `100%`, `max_load=1.05x`, 熵 `0.9999`） | 任一层 `< 80%` 或 `max_load > 4.0×`（**`warmup_steps` 内豁免 `>4.0×` warn**） | **`REDLINE`: 任一 Core 层 `< 70%`**（或任一 PC 层 `< 80%`）；`max_load > 10×`（warmup 期仍保留） |
| **`moe_bias_abs_max`** | Prelude/Coda 与 Core 各层 $\max \lvert b_i\rvert$ | `< 0.50`（单相 `sigmoid+bias`，钳位 `[-2, 2]`） | `> 1.20` | **`REDLINE`: `>= 0.95 * B_max`（`1.90`）且同步 `active_ratio < 80%`** |
| **`moe_core_loop_jaccard`** | 相邻循环 $r \leftrightarrow r+1$ 同 token Top-k 专家 Jaccard | **`0.40 – 0.70`**（v0.2.1 1.5B `0.6221`） | **`> 0.85`**（超过 30% 进度） | 告警提示排查软地板 `delta_h` 路由僵化 |
| **`pkm_slot_active_ratio`** / **`pkm_gate_*`** / **`pkm_adj_query_cos`** *(v0.2.1)* | `DynPKM` 16,384 槽活跃率、最大负载、偏置峰、`g_pre/g_core` 与相邻轮查询余弦 | 活跃率 `≥ 95%`（1.5B 32K 窗 `99.19%`）、`g_core > g_pre`（1.5B `0.31–0.40 vs 0.074`）、`qcos < 0.98`（1.5B `0.706`） | 仅观测记录（若 `slot_bias` 长期顶 `0.8` 且出现单槽热点，放大版调宽钳位） | 观测指标，不触发自动停跑 |
| **`mla_max_logit_peak`** / **`muon_clip_rate`** | 全 MLA 层最大 pre-softmax logit & 触发率（`tau=0` 时仅探针期记录） | `max_logit ∈ [1, 75]`；`clip_rate < 5%` | `max_logit > 90` 或 `clip_rate > 10%` | **`CRITICAL`: `max_logit > 200`**；**`REDLINE`: 100 步窗内 `clip_rate > 20%`** |
| **`grad_norm`** / **`grad_high_frac_50`** / **`loss_std_50`** | 预裁剪 L2 梯度范数 / 50 步滑窗 `grad_norm>15` 占比 / 50 步损标准差 | `grad ∈ [0.2, 3.0]`；`frac_50 == 0`；`loss_std < 0.35` | `grad > 5.0`；`loss_std > 0.50`（`>0.80` 疑混排异常） | **`CRITICAL`: `NaN/Inf` 或 `grad_high_frac_50 >= 0.25`**；**`REDLINE`: `grad_high_frac_50 >= 0.10`** |

---

## 六、内核工程梯队、全硬件 50B 预算账本、仓库前置修复与本地 WDDM 运维

### 6.1 内核优化两级梯队（坚决砍掉 Tier-C 全网 Mega-Kernel）
- **★★ Tier-A（3–5 天，吃走 ~75% 红利）**：`8-bit Opt + BF16-SR` + Zero-GEMM `SAC-FP8`（砍掉 22% 过度 AC 税）；`torchao MXFP8 (RCEIL)`（`sm_120`）或 `DeepGEMM + FA3`（`H800/H100`）；`Dao-AILab/SonicMoE`（`-45%` MoE 激活显存）；`cuDNN 9.8+` 矩形 `192/128` SDPA；`Liger FLCE (chunk=4096)` + `Flash-Muon (SYRK)`；端侧 **`Marlin-W4 + 零训练 KV4(g=64, k_r BF16) + 3 张静态 CUDA Graph + FlashMoBA`**；云端 RLVR 拉满 **`B=256/512 + FlashInfer + cache.fork(G=8)`**。
- **★ 精选 Tier-B（1–2 周，仅写 5 把开源买不到的专属尖刀）**：① `TileLang/Triton` 融合 `Canon-B + KDA WY (chunk=64) + 影子步 + dwconv 寄存器内 C3 掩码`（`8.3B` 显存相对 `S_ckpt` 降 8×）；② 1 个 Triton 逐元素超级核（`Peri-LN + 有界零初 AdaLN + 正交注入 + InfiLoop + SV-Halt + FP8 尾声`）；③ 0-`.item()` 单遍 GPU `GOP-95%` 核；④ 端侧 `L2-Persisting (6 MiB)` KDA 影子步核 + NVRTC 融合 `MoE-Decode GEMV`；⑤ 云端轻量持久 `CDB` & 零拷贝 `u_in_t*` 捕获。
- **✖ 坚决跳过 Tier-C**：手写全网 Persistent Mega-Kernel / `sm_120a` PTX（花 2 个月仅多挤 `+3%–6%`）。

### 6.2 全硬件 50B 执行总账（实时报价锚定 2026-12-13）

| 硬件平台与并行策略 *(Tier-B 优化后)* | 50B 预训耗时 | **50B 预训账单** | 定位与避坑要点 |
| :--- | :---: | :---: | :--- |
| **★★ `AutoDL 4× H800 SXM` (320G, NVLink)** | **`2.0 天`** | **`¥1,711–¥2,058`** *(包日约底价)* | **最省钱且最快主力！** 开机 `nvidia-smi` 必验 `700W`（若 350W PCIe 版约 `×1.36`）；挑数据盘可扩容 `≥500 GB` 机子 |
| **★ `AutoDL 8× RTX 5090` (256G, PCIe ZeRO-2)** | `5.6 天` | **`¥2,959–¥3,453`** | 单卡 `¥3.14/h` 库存极足（`0.4B-Total 10B` 单卡 `~¥112`、`MoE-2B-A0.4B 10B` `~¥180–360` 消融首选）；**严禁开 TP/ZeRO-3 防 PCIe 崩** |
| **★ `AutoDL 4× RTX 6000D` (336G, PCIe ZeRO-2)** | `5.6 天` | **`¥3,179–¥3,707`** | `84G` 专业卡 FP32 全速，性价比反杀 `PRO 6000 (¥8.80/h)` |
| **★ `Colab AI Ultra` 免费额度 (`2,000 CU/月`)** | 弹性补刀 | **`¥0` 边际现金** *(用完即止)* | 优先抢 **`H100 SXM5 (18 CU/h)`**；`G4` 实测耗速 `>8.3 CU/h`（曾达 `12.35`）时 H100 反省 50%；**切忌买 Colab PAYG** |
| **★ 本地 `RTX 4060 Ti 8GB` (`6.91 GiB` WDDM)** | 常驻 `0 CU` | 仅电费 `¥0.156/h` | `50M/150M` `CompleteP`/`RegMix` + 单测 + 最终日用 **`1M KV4 (6.08G @ 262–285 t/s)`** / **`1M KV8 (5.95G)`** / **`4M KV4 (~290 t/s)`** |
| **✖ 明确淘汰 / 禁碰** | — | — | AutoDL **`H20-NVLink`**（同价慢 6.6× 巨坑）、`A800/A100/V100/MTT`、Colab `L4/v5e-1`、单芯 `v6e-1`（8.3B 物理 OOM）、自购二手 `MI210`（1 张卡钱够租 `4× H800` 训 5–10 轮！） |

### 6.3 仓库代码演进、50M Round-1 / v0.2.0 与 v0.2.1（0.21B / 1.5B）完训归档

#### 第 1 批已知旧代码 Bug（✅ 已全部修复并通过 271 项回归测试）
1. ~~[`src/optim.py`](../../src/optim.py#L23-L38)~~：**已修复** — 改为按 `nn.Embedding` 实例 + `embed/lm_head/wte/wpe` 匹配，词嵌入彻底归入无衰减嵌入组；
2. ~~[`src/bpe.py`](../../src/bpe.py#L29-L38)~~：**已修复** — 正则改为独立单数字 `r"|\d"`（旧词表加载自动沿用各自保存的 `pattern` 零破坏），并顺手修正 `vocab_size <= 65536` 的 uint16 边界；
3. ~~[`src/checkpoint.py`](../../src/checkpoint.py#L110)~~：**已修复** — 统一 `map_location="cpu"` 载入并在 `load_state_dict` 后立即释放临时字典，消除 GPU 双份峰值 OOM。

#### 第 2 批代码修复清单（✅ 已全量合入并经 `loop-omni-50m-20261215-161533` 6,400 步实训验真）
1. **[`src/optim.py`](../../src/optim.py)**（✅ 已合入并验真）：彻底废除 `min(p.shape[-2:]) < 16` 阈值，落位 `§5.2.1` 五组参数归属规则与 `MUON_ALLOWED_LEAVES` 硬断言（含 `"w_q2_nope.weight", "w_uk2.weight"`）、CompleteP `adamw_eps` 同步缩放及启动 5 组精确清账日志；
2. **[`src/loop_omni.py`](../../src/legacy/loop_omni.py)**（✅ 已合入并验真）：
   - 落位 `§3.2` 有界零初 AdaLN（末层零初 `c_film=0.5·tanh`，块内归一化支路注入）、`InfiLoop` 双保险（硬锁 $D_0 \equiv 0$、`2.0·tanh(raw/2.0)`、`bias=False`）、以及 Prelude 出口强制 `prelude_norm`；
   - 落位 `§3.1 / §3.3` MLA 移除 post-$W_Q$ Norm + 因子化 `w_q2_nope / w_uk2` + `scale = 1/sqrt(d_h + d_r)` + `w_lambda` 偏置 `-2.0` + `MuonClip` 同步覆盖 $Q_1/Q_2$（绝不动共享 `w_dkv`）+ `(4,8,4)` `L3/L11 RoPE, L7/L15 NoPE` + Core 专属 `MLA-Read-Gate`；
   - 落位 `§3.1` KDA 多尺度 1D `a_bias` + FP32 `L2-norm` + `dwconv` 无 `unfold` C3 掩码；`IsoExp MoE` 严格 `sigmoid(logits)` 加偏置 + 零均值 `[-2.0, +2.0]` 钳位 + 真物理 3-Phase + `50M` `router_bias_lr=0.002` / `0.4B·8.3B` `0.001`；
   - 落位 `§3.4 / §3.5` `PreludePlanSlots` 四步零泄漏 C3 隔离 + 瓶颈分解（`use_plan_slots` 开关）；`1L KDA-MTP` 改为 Dense SwiGLU + `BOS` 边界掩码；MLA 文档块对角因果掩码；
   - 落位 `§6.4` 消除 `post_step()`（`apply_muon_clip` / `update_bias`）隐藏的 23 次每步 `.item()` 同步，并暴露 `§5.4` 结构健康探针统计；
3. **[`scripts/prepare_50m_mix.py`](../../scripts/prepare_50m_mix.py)**（✅ 已合入并验真）：落位 `§5.1.1` 文件级 Schema 预检、机械去污、`split_long_doc_natural` 自然切块、256 槽蓄水池 + 文档级实时缺口加权交错、`mix_manifest.json` 五道强制校验门禁（已产出 `268.4M` tokens 四域均衡分片）；
4. **[`src/train.py`](../../src/train.py)**（✅ 已合入并验真）：落位 `§5.1.1` `gate_passed` 启动拦截、`§5.4` 三层健康探针与自动熔断落盘（`step_XXXXXX_abort.pt`）、`§6.4` 本地 WDDM 显存防线（`set_per_process_memory_fraction(0.75)` **仅限独立 `src.train` 进程初始化启用**；`do_eval / do_sample / save_step` 返回前自动 `empty_cache()`）及启动期 `get_kda_kernel_info` 自检写入 `env.json`。

#### 第 3 批已落地全栈内核与运行时加速（✅ 已合入并通过全库单测与真卡续训验收）
1. **[`src/fused_ops_nvrtc.py`](../../src/fused_ops_nvrtc.py)**（✅ 已落地）：零第三方依赖 NVRTC CUDA C++ 核心融合算子（分块 cuBLAS + 在线 Softmax CE `fused_cross_entropy_linear`、k=4 因果深度卷积+SiLU `fused_causal_dwconv_k4_silu`、可带 AdaLN 调制的 `fused_anchor_rmsnorm`，全核 `0B` local spill）；
2. **[`src/moe_nvrtc.py`](../../src/moe_nvrtc.py)**（✅ 已落地）：零同步 `expert_counts_and_offsets`（`scatter_add_ + cumsum` 彻底消除 `torch.bincount` DtoH 同步）、PTX 内联 TensorCore `mma.sync.aligned.m16n8k16` Grouped BF16 GEMM（`[E, out, in]` 原生布局直读 FP32 主权重，正确处理 `M_e=0` 空专家与奇数边界）与融合 SwiGLU（全核 `0B` spill）；
3. **[`src/kda_nvrtc.py`](../../src/legacy/kda_nvrtc.py)**（v2 升级 ✅ 已落地）：`float2` 合并载入 SMEM、`__launch_bounds__(32)` 与可配 `CKPT_STEP=8/16`（`D=64, CKPT_STEP=8` 在 `sm_89` 仅 22,784 B SMEM 实现 `4 blks/SM` 单波跑满，全核 `0B` spill）；
4. **[`src/optim.py`](../../src/optim.py)**（✅ 已落地）：同形 2D/3D 权重打包为 `[N, m, n]` 走批量 `torch.bmm` 5 步 Polar Express + `_foreach` CWD，`adamw_embed/nodcy` 零衰减组在 CUDA 走 `_fused_adamw_`；
5. **[`src/dataloader.py`](../../src/dataloader.py) & [`src/checkpoint.py`](../../src/checkpoint.py)**（✅ 已落地）：`AsyncCudaPrefetcher`（双缓冲 pinned CPU→GPU 异步预取且 `TokenStream` 游标严格对齐已消费批）与 `_EXEC_EQUIV_FIELDS`（`batch_tokens`/`rows_per_batch`/`sequence_len` 不变时放行续训切换微批与 `grad_checkpoint`）；
6. **[`src/train.py`](../../src/train.py) & [`src/loop_omni.py`](../../src/legacy/loop_omni.py)**（✅ 已落地）：WDDM 安全微步 `torch.cuda.CUDAGraph`（`_CudaGraphMicroStep` 侧流预热、紧缩 `p.grad` 消碎片、`thread_local` 捕获、同流共享 `MemPool` 给优化器、评估/探针/采样前释放并在下步即时重捕）、MLA `CUDNN_ATTENTION`（`k.size(-2) > 1`）与单次文档因果掩码复用，新增 `--micro-batch-size` / `--grad-checkpoint` / `--no-grad-checkpoint` / `--no-cuda-graph`（并把 `DEFAULT_LOOP_OMNI_PARAMS` 抽离至纯 Python [`src/config.py`](../../src/config.py) 供控制台零 `torch` 复用）。

#### 50M Round-1 (`loop-omni-50m-20261215-161533`) 实测验真记录
- **训练概览**：配置 [`configs/loop-omni-50m.json`](../configs/loop-omni-50m.json)（`51,673,470` 参数，BF16，SuperBPE-64k），在本地 `RTX 4060 Ti 8GB` 完成 **6,400/6,400 步（209,715,200 tokens）** 零崩溃零红线完训，总计算耗时 **9.09 小时**：前半场（加速前 `1–3484` 步）耗时 `6.98h`（中位 `5,022` / 均值 `4,775 tok/s`，`vram_res_max=4.48 GiB`）；后半场（WebUI 续训接入新内核 `3485–6400` 步，`micro=2`）仅 `2.11h`（中位 `13,076` / 均值 `12,973` / 峰值 `16,158 tok/s`，`vram_res_max=2.90 GiB`）。
- **验证集收敛**：`val_bpb`（32×8=256 行 / 262,144 tokens）从 step 400 的 `2.3972` 单调降至 step 6400 的 **`1.3334`**（step 5200 进入 20% WSD 退火，`1.4408 → 1.3334` 净降 **`-0.1074 bpb`**）。
- **Step 6400 结构健康**：`core_rel_diff=0.628`、`infi_gamma_r=[1.0, 0.406851, 0.589631, 0.667248]`、`moe_core_active_ratio=1.00`（24/24 全活）、`moe_core_max_load=1.1149x`、`moe_bias_abs_max=0.3078`、`moe_core_loop_jaccard=0.5379`、`mla_max_logit_peak=37.56`（`muon_clip_rate=0.0`）、`gdla_lambda_mean=0.4735`、`film_scale_abs_mean=0.1523 / max=0.4971`（`film_sat_frac=0.02%`）。
- **终盘 `step_006400.pt` 测试期循环深度扩展与外推定位（256 行验证集）**：

| 推理循环深度 $R$ | `val_bpb` | 相对 $R=1$ 净收益 | 相对 $R=4$ 差值 | 观测行为与诊断 |
| :---: | :---: | :---: | :---: | :--- |
| **$R=1$** | `1.5426` | 基准 | `+0.2092` | 仅 1 轮 Core 前向 |
| **$R=2$** | `1.4390` | `-0.1036` | `+0.1056` | 循环净增益显著 |
| **$R=3$** | `1.3598` | `-0.1828` | `+0.0264` | 深度增益持续收敛 |
| **$R=4$（训练深度）** | **`1.3334`** | **`-0.2092`** | `0.0000` | 全程最优，验证训练期深度利用充分 |
| **$R=5$（未见深度）** | `1.3390` | `-0.2036` | `+0.0056` | 稳定零发散，出现轻微过冲 |
| **$R=6$（未见深度）** | `1.3492` | `-0.1934` | `+0.0158` | 稳定零发散，轻微过冲延续 |
| **$R=8$（未见深度）** | `1.3705` | `-0.1721` | `+0.0371` | 稳定零发散，过冲渐显 |

  - **外推轻微回弹根因订正（诚实更正前版误判）**：前版文档曾误将首轮 `R=5..8` 轻微过冲归因于 `mla_read_gate` 漂移；后续对 `step_006400.pt` 的 CPU 零重训干预实证直接证伪了该假说——`mla_read_gate` 作为正标量经无偏置 `wo` 后直接被 `post_attn_norm`（`AnchorRMSNorm`, `eps=1e-6`）尺度不变性数学抵消（强锁 `rg=1.0` 与 `rg=0.04` 相差 25× 仅改变 CE `0.0001`，`rg=1.0` 的 `4.8520 / 4.9913` 甚至略优于原训练态 `4.8538 / 4.9940`）。**实测证实的真实三元根因**：① 原正交投影 $P_e^\perp(h)+e$ 对正交工作区零阻尼，导致 $\|h_\perp\|$ 跨 `r=1..8` 单调膨胀 **`6.33 → 7.87 → 10.15 → 13.41 (R=4) → 15.66 → 17.43 → 18.86 → 20.05 (R=8)`**（而 $\|e\|=12.23$ 锁死，Coda 仅适配 `R=4` 的 $\|h_\perp\|/\|e\|\approx 1.10$ 分布）；② `InfiLoop` 为对抗 $1/r$ 衰减在训练深度内推高 `raw_s`，到未见 `r=5..8` 撞上 `2·tanh` 上限（`p95=+4.07`）骤降回 `0.25`；③ `film_net` 经 `u_r[3]=gamma_prev` 隐式偷渡步索引过拟合到 `R=4`（零化 `film_net` 反令 `R=1` 降损 `5.4115 → 5.3778`）。

#### 50M `Loop-Omni v0.2.0`（Arm 7b 极简纯核）深度审查、11 组 GPU 消融、精简重构与 QA 验收
- **触发背景（Round-2 v0.1.0 第 400 步健康熔断复盘）**：首版 Round-2 实验（`runs/loop-omni-50m-extrap-20261216-121904`，废档已清理）在同时开启 `STARS` + 在线 `VoI` + `R∈[1,16]` 后，于第 400 步被 Tier-3 探针自动熔断止损（`core_rd=0.031`、`film_scale` 饱和 `86%–99.5%`、MoE 冻结 `10.36x`）。三路深度审查锁定：① `STARS` 在随机初始化 Step-0 即结构性发散（`1.129 → 1.585`），因离散 Top-k MoE 跳变叠加 `InfiLoop` 分母 $1/r$ 产生 $O(r)$ 奇点与 $O(1/\Delta h^2)$ 梯度爆炸，单边 `detach` 直接压死 Core；② `3-Phase MoE` 被 `InfiLoop` 饿死 Phase 1（`0.00%`）且小样本 `sign()` 放大稀疏噪声 3–13×；③ 在线 `VoI` 早中期纯学噪音（`voi_acc=0.471–0.501`、`corr=-0.100~-0.033`）且拖慢 `+30.5%`；④ `MuonClip` 跨 6,800 步 0 触发却每微步白跑 $O(T^2)$ 物化。
- **11 组受控 GPU 消融矩阵（`RTX 4060 Ti 8GB`，同 `seed=0` 初值 `max_abs_diff=0` / 同 50M 语料 / 同随机深度 `R∈[1,16]`, `decay=0.78` / `B=16, T=256, gc=True, 300 步 = 1.23M tok/组`，固定 `32,768` tok 测 `R=1..24`）**：

| Arm 消融变体 | 相对参量 | `tok/s` | `R=4` | `R=16` | `R=24(OOD)` | `4→16` / `16→24` | `h⊥/e (1/4/16/24)` | MoE `maxLoad` / 熵 |
| :--- | ---: | ---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Arm 0 Baseline (v0.1.0 去 STARS/VoI)** | `+0` | `10,257` | `2.8006` | `2.8067` | `2.8147` | `-0.0061 / -0.0080` | `.30/.45/.79/1.01` | `4.88x` / `.813` |
| **Arm 1 `-AdaLN (+6D u_r)`** | `-99,712` | **`11,561`** | `2.8024` | `2.8083` | `2.8166` | `-0.0059 / -0.0083` | `.30/.43/.74/0.95` | `4.79x` / `.823` |
| **Arm 2 `-3PhaseMoE`（单相）** | `+0` | `10,564` | `2.8037` | `2.8069` | `2.8131` | `-0.0032 / -0.0063` | `.29/.43/.74/0.96` | **`3.23x`** / **`.930`** |
| **Arm 3 `-ReadGate`** | `-263` | `10,749` | `2.8091` | `2.8171` | `2.8268` | `-0.0080 / -0.0096` | `.28/.42/.74/0.95` | `5.64x` / `.789` |
| **Arm 4 `-InfiLoop`（惨烈反证）** | `-512` | `10,747` | `2.8272` | **`2.9055`** | **`2.9515`** | **`-0.0784 / -0.0460`** | **`.40/1.43/4.75/6.80`** | `4.94x` / `.708` |
| **Arm 5 `-GDLA` (ortho 基)** | `-93,196` | `10,741` | `2.8069` | `2.8124` | `2.8197` | `-0.0054 / -0.0073` | `.28/.44/.74/0.94` | `4.72x` / `.784` |
| **Arm 6a 收缩锚点 `0.5*(h+e)`** | `+0` | `8,827`* | `2.7985` | `2.7987` | `2.7985` | **`-0.0002 / +0.0002`** | **`.29/.43/.53/0.55`** | `4.86x` / `.820` |
| **Arm 6b `Anchor=NONE`** | `+0` | `9,907` | `2.8045` | `2.8084` | `2.8110` | `-0.0039 / -0.0026` | `.29/.58/1.05/1.28` | `5.20x` / `.809` |
| **Arm 7a 极简+`0.5*(h+e)`+GDLA** | `-99,975` | `10,719` | `2.8043` | `2.8045` | `2.8046` | `-0.0003 / -0.0001` | `.29/.44/.54/0.56` | `3.23x` / `.900` |
| **★ Arm 7b 极简+`0.5*(h+e)`-GDLA** | **`-193,171`** | **`11,395`** | **`2.7964`** | **`2.7969`** | **`2.7970`** | **`-0.0005 / -0.0001`** | **`.29/.42/.52/0.53`** | **`3.08x` / `.907`** |
| **Arm 7c 极简+`ortho`+GDLA** | `-99,975` | `10,553` | `2.8047` | `2.8124` | `2.8220` | `-0.0077 / -0.0097` | `.29/.42/.73/0.94` | `3.82x` / `.910` |

  *(注：Arm 6a 期间受短暂桌面波动拖慢；同 `0.5*(h+e)` 在 Arm 7a/7b 实测 `10,719 / 11,395 tok/s`。**Arm 7b 七冠胜出**：`R=24 OOD` 领先 Arm 0 **`-0.0177 bpb`**，`16→24` 漂移仅 **`-0.0001`**，`h⊥/e` 精确锁死不动点 **`0.53`**，MoE 负载 `4.88x → 3.08x`，吞吐 **`+11.1%`**，MLA logit 峰由 `11.64 → 7.30 (-37%)`。)*

- **Loop-Omni v0.2.0 精简重构落盘总账（已全量合入）**：
  1. **架构与优化器瘦身（[`src/loop_omni.py`](../../src/legacy/loop_omni.py), [`src/optim.py`](../../src/optim.py)）**：`src/loop_omni.py` 从 **`2,288 → 1,304 行 (-43.0%)`**，50M 参数 **`51,478,244`**（非嵌入 `34,701,028`，`state_dict` **301 键**，`adamw_ctrl` 仅 22 张量 / `70,912` 参）；落位收缩锚点 `0.5*(h+e)` + `InfiLoop` + 单相 `IsoExpMoE`（零参软地板 `_soft_floor_delta_h` + `tot >= 4*N_r` 护栏）+ 纯净 MLA（`muon_clip_tau=0` 热路径短路零 $O(T^2)$ 物化），彻底移除 `STARS` / `AdaLN+6D u_r` / `3-Phase` / `MLA-Read-Gate` / `4:1 GDLA` / 在线 `VoI` / 休眠 `PlanSlots` & `MTP` & `bptt_steps`；`optim.py` 删死前缀、统一 `adamw_lr_scale` 并让 CUDA `adamw_ctrl (wd=0.01)` 直走 `torch._fused_adamw_`；
  2. **独立后训 VoI 校准（[`scripts/calibrate_voi.py`](../scripts/calibrate_voi.py) 新建 280 行）**：主干冻结后 ~2 分钟拟合 514 参 `VoIHead`（`energy_head` 257 + `halt_head` 257）并原子落盘 `<ckpt>.voi.pt`，零拖累预训练；
  3. **22 项配置/前端与探针大清理（[`src/config.py`](../../src/config.py), [`src/train.py`](../../src/train.py), [`src/evaluate.py`](../../src/evaluate.py), [`webui/train-drawer.js`](../../webui/train-drawer.js)）**：白名单与前端由 **`38 项 → 22 项`**（克隆历史 run 自动滤除旧 v0.1.0 键）；[`configs/loop-omni-50m-extrap.json`](../configs/loop-omni-50m-extrap.json) 定稿**峰值=1 几何递减 `R ∈ [1, 8]`（`decay=0.75, E[R]=3.11`）** 100% 命中共享池 `CUDAGraph`；`evaluate_bpb` 支持可选 `loop_steps` 多深度透传；`train.py` 补记 `step_record['loop_steps']`，新增等效层数归一化 WDDM 与 `[WDDM-EXT-CONTENTION]` 外部抢占检测，全面清理过时假告警并新增 `h_orth_ratio`、`loop_extrap16_delta_bpb`、`grad_high_frac_50`；
  4. **独立 QA 验收与 12 步训前 GPU 冒烟实测（`RTX 4060 Ti 8GB`, `B=8, T=1024, accum=4`）**：全库 **`607 passed (123.72s)`**、19 个 `webui/*.js` 0 语法错、历史 34 键归档 run 看板与对比 API 实测 `200` 零报错；12 步训前冒烟全核 **`0B spill`**（`sm_89 cubin, ckpt_step=8, bwd_smem=22784B, 4blks/SM`），稳态显存 **`2.021 GiB`**（峰 **`2.168 GiB`**，`alloc=0.671–0.676 GiB`），`R=1..8` 全部 8 张共享池 `CUDAGraph` 100% 捕获零回退（复放 `R=1: 36,506 → R=4: 19,644 → R=8: 12,147 tok/s`），step 12 `[health] status=ok`（`h_orth_ratio=0.2465`, `moe_window_tokens=1,638,400` 精确 1:1），`R=1..24` 推理外推显存平稳 `1.150 GiB`、`h_orth_ratio` 单调有界收敛（`0.1729 → 0.3157`），`calibrate_voi.py` 实机通过（514 参 `weights_only=True`）。

#### 50M Round-2 v0.2.0（`loop-omni-50m-extrap-20261216-225721`）6,400 步正式完训、全量 `R=1..24` 多深度与 VoI 校准实测归档
- **完训总览与稳态健康**：配置 [`configs/loop-omni-50m-extrap.json`](../configs/loop-omni-50m-extrap.json)（`51,478,244` 参数，BF16，SuperBPE-64k，峰值=1 几何递减 `R ∈ [1, 8], decay=0.75`，实测均值 `E[R]=3.139`：`R=1: 1752, R=2: 1345, R=3: 988, R=4: 767, R=5: 532, R=6: 421, R=7: 332, R=8: 263`），在本地 `RTX 4060 Ti 8GB` 零崩溃、零红线、零熔断跑满 **6,400/6,400 步（209,715,200 tokens）**（仅 3600–6400 步触发 6 次 `infi_gamma 偏紧` warn）：
  - **效率与显存**：总计算耗时 **`3.24 小时`（`194.6 分钟`）**，平均吞吐 **`17,961 tok/s`**（中位 `20,101`、峰值 `40,217 tok/s`），**0 次慢步（`>10s` 为空）、0 次外部桌面抢显存**；显存全程锁死 **`1.756–2.168 GiB`**（中位 **`1.857 GiB`**）；
  - **优化与路由健康**：`grad_norm` 中位 `0.729` / `p95=1.052` / `max=5.812`（`>5` 仅 1 步、`>15` 0 步）；Core MoE 24/24 全活（`1.00`），终盘 `max_load=1.33x`、`bmax=0.146`、`mla_pk=27.1`；归档目录共 23 文件 / `3.580 GiB`（8 份断点 + `step_006400.pt.voi.pt`）；
  - **验证集 `val_bpb` 曲线（32×8=256 行，`R=4`）**：`step 400: 2.3940`（优于首轮 `2.3972`）→ `step 2000: 1.5642` → `step 5200: 1.4547`（进入 20% WSD 冷却）→ **`step 6400: 1.3489`**（冷却净降 **`-0.1058 bpb`**，相对首轮固定 `R=4` `1.3334` 差 `+0.0155` 且每步少用 22% Core 算力）。
- **终盘 `step_006400.pt` 全量 256 行多深度测试（`R=1..24`，含首轮 v0.1.0 对照）**：

| 推理循环深度 $R$ | v0.2.0 `val_bpb` | 相对 `R=1` 差值 | 相对 `R=4` 差值 | 首轮 v0.1.0 `val_bpb` | `h_orth` | `core_rd` | `gamma_R` | 观测定位 |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **$R=1$** | **`1.3554`** | 基准 | `+0.0065` | `1.5426` | `0.7632` | — | `1.0000` | 领先首轮 **`-0.1872 bpb`** |
| **$R=2$** | **`1.3495`** | `-0.0059` | `+0.0006` | `1.4390` | `0.8453` | `0.1363` | `0.3218` | 贡献 **`91%`** 全部深度增益 |
| **$R=3$** | `1.3491` | `-0.0064` | `+0.0002` | `1.3598` | `0.8596` | `0.1544` | `0.0655` | `InfiLoop` 开始拧紧进入怠速态 |
| **$R=4$** | **`1.3489`** | **`-0.0065`** | `0.0000` | **`1.3334`** | `0.8703` | `0.1666` | `0.0458` | 深度谷底；差首轮 `+0.0155`（省 22% Core 算力） |
| **$R=5$** | `1.3489` | `-0.0065` | `0.0000` | `1.3390` | — | — | `0.0472` | 零退化平稳平台 |
| **$R=6$** | `1.3490` | `-0.0064` | `+0.0001` | `1.3492` | — | — | `0.0441` | 几乎零漂移，追平首轮 |
| **$R=8$** | **`1.3494`** | `-0.0060` | **`+0.0005`** | `1.3705` | `0.9115` | — | `0.0437` | 较首轮 `+0.0371` 外推稳态提升 **74 倍** |
| **$R=12$** | `1.3509` | `-0.0045` | `+0.0020` | — | `0.9507` | — | `0.0460` | 1.5× 外推稳态保持 |
| **$R=16$ (2×)** | **`1.3534`** | `-0.0020` | **`+0.0045`** | — | `0.9905` | — | `0.0502` | 2× 外推零发散 |
| **$R=24$ (3× / 96L)** | **`1.3616`** | `+0.0062` | **`+0.0127`** | — | `1.0730` | — | `0.0625` | 96 层 Core 展开仍优于首轮 `R=8` (`1.3705`) |

- **诚实科学定位（Round-2 v0.2.0 结论与下阶段实验基线）**：
  - `91%` 的深度增益发生在 `R=1→2`（`-0.0059 / -0.0065`），从 `R=3` 起模型主动将 `InfiLoop` 步长拧紧至 `gamma_R ≈ 0.044–0.066` 怠速稳态。
  - **双元根因**：① `R=1..2` 合计占总训练步 `48.4%`（`3,097 / 6,400`）过于偏浅，模型倾向把几乎全部语言建模能力压进前 1–2 轮；② 收缩锚点 `0.5*(h+e)` 每轮将前轮增量折半抹除，虽赋予 74× 的超强外推稳态，却也抬高了深轮次跨步接力的信息衰减成本。
  - **基线意义**：本轮已攻克无界深度外推稳定性（`R=1..24` 有界零发散），但尚未涌现 `R=2→8` 持续深算降损——由此为后续**温和锚点权重 / 采样重心调优**以及**非对称“主逻辑 + 副知识库 MoE”**实验确立了清晰可复现的基线。
- **独立 VoI 后训校准实测（`step_006400.pt.voi.pt`）**：
  - **收敛与安全校验**：[`scripts/calibrate_voi.py`](../scripts/calibrate_voi.py) 冻结主干拟合 514 参 `VoIHead`（`energy_head` + `halt_head`）。首跑默认 `--lr 1e-2`（`--steps 200 --batch-size 2`, `22.24s`）因主干无归一隐态 `||h_prev|| ≈ 13.5–14.9` 叠加常数大步长过冲未收敛（`voi_loss=1.1951`, `BCE≈0.698 > ln2`, `voi_halt_acc=0.5105`, `voi_gain_corr=-0.0029`）；正式落盘配置 `--steps 600 --max-r 8 --batch-size 4 --lr 1e-3 --eval-batches 32` 耗时 **`74.03s`** 平稳收敛（`0.7481 → 0.6972`），内置 32 批验证 **`voi_loss=0.7036` / `voi_halt_acc=0.5167` / `voi_gain_corr=+0.0269` / `voi_mean_delta=+0.00260`**；产物 `step_006400.pt.voi.pt`（`4,969 B`）经 `torch.load(..., weights_only=True)` 校验全部 4 张量有限合法。
  - **固定未见验证后半段分轮次实测（`rows 2600..5000`, `16×4=64 rows`, `65,536 tokens / R`）**：

| $R$ | `mean_delta` (nats) | `std(ΔL)` | `P(ΔL>0)` | `voi_halt_acc` | `voi_gain_corr` | `mean(σ(halt))` | `P(halt>0)` | `mean(pred_gain)` | `BCE` | `SmoothL1` | `AUROC` |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **$R=2$** | **`+0.014890`** | `0.1618` | **`0.5442`** | **`0.5373`** | **`+0.0435`** | **`0.4736`** | `14.96%` | `-0.00991` | `0.6901` | `0.0501` | `0.5128` |
| **$R=3$** | `+0.001300` | `0.0409` | `0.5123` | `0.5162` | `+0.0182` | `0.4775` | `20.60%` | `-0.01206` | `0.6923` | `0.0047` | `0.5214` |
| **$R=4$** | `+0.000347` | `0.0327` | `0.5110` | `0.5163` | `+0.0023` | `0.4792` | `22.69%` | `-0.01317` | `0.6919` | `0.0033` | `0.5257` |
| **$R=6$** | `-0.000108` | `0.0301` | `0.5076` | `0.5184` | `-0.0021` | `0.4820` | `26.38%` | `-0.01517` | `0.6919` | `0.0031` | `0.5285` |
| **$R=8$** | `-0.000474` | `0.0293` | `0.5095` | `0.5226` | `-0.0032` | **`0.4847`** | **`30.30%`** | `-0.01714` | `0.6911` | `0.0031` | `0.5330` |
| **ALL** | `+0.003191` | `0.0786` | `0.5169` | **`0.5222`** | **`+0.0327`** | `0.4794` | `22.99%` | `-0.01349` | **`0.6915`** | `0.0129` | `0.5262` |

  - **诚实上限结论**：① 方向正确且全 5 档优于随机基线（`BCE < ln2 = 0.6931`、`AUROC = 0.513..0.533`、`P(halt>0)` 由 `R=2: 14.96%` 单调翻倍至 `R=8: 30.30%`、`mean(σ)` `0.4736 → 0.4847`、`R=2 gain_corr = +0.0435`）；② 未形成 `R=2 续算 / R≥3 立即停机` 的强二分切换并非欠训（独立线性探针证实隐空间 `h_1` vs `h_{≥2}` 高度线性可分，`||h||: 13.52 → 14.40..14.88`，`is_R2` 二分类准确率达 `65.8%..99.0%`），而是**token 级裸 `I(ΔL <= 0)` 低信噪比的数学贝叶斯上限**（即便在收益最高的 `R=2`，仍有 `45.6%` token 满足 `ΔL <= 0`、`SNR ≈ 0.09`；`R=3..8` 则高达 `48.8%–49.2%`，故 BCE 贝叶斯最优输出被锁在 `0.456 → 0.492`，独立 Ridge+L-BFGS 闭式上限同样仅 `halt_acc=0.508 / gain_corr=+0.040 / p_halt=0.477→0.492`）；③ 后续实战校准固定 `--lr 1e-3`（或加 `RMSNorm`/lr 衰减），并将停机目标升级为**带正计算代价边际 `I(ΔL <= c)`（`c > 0`）或窗口/序列级期望增益**。

#### 第 4 批：Loop-Omni v0.2.1 架构定版、4 模块零外依 NVRTC v2 与选择性重算全栈加速（✅ 已合入并经 1.5B 真机长训验真）
1. **Loop-Omni v0.2.1 架构与配置定版（32 键白名单，`47,886,822` 参数 / `31,109,606` 非词表 / `316` 键）**：
   - [`src/config.py`](../../src/config.py) & [`webui/train-drawer.js`](../../webui/train-drawer.js)：`DEFAULT_LOOP_OMNI_PARAMS` 严格扩展为 **32 键白名单**（新增 `loop_train_peak`、`anchor_orth_decay`、`infi_unit_d1`、`moe_core_shared_dim`、`moe_core_routed_dim`、`moe_core_unnorm_gate`、`pkm_grid`、`pkm_val_dim`、`pkm_topk`、`pkm_bias_lr`），定版配置 [`configs/loop-omni-50m-v0.2.1.json`](../configs/loop-omni-50m-v0.2.1.json)（0.21B）与 [`configs/loop-omni-50m-v0.2.1-1.5b.json`](../configs/loop-omni-50m-v0.2.1-1.5b.json)（1.5B）；
   - [`src/loop_omni.py`](../../src/legacy/loop_omni.py)（`1,802` 行）& [`src/optim.py`](../../src/optim.py)（`965` 行）：完整落地 §3.1/§3.2/§5.2.1 规定的 **`DynPKM`**（Prelude 第 2 块后 + 每圈 Core 末，2 头 `128×128=16,384` 槽、`val_dim=384, topk=8, cand_m=4`、因果 EMA 查询去中心 `q_mean_pre/q_mean_core`、`bias1/2 ±1.5` & `slot_bias ±0.8` 两级平滑 `tanh` 偏置、`[rms_norm(h), dz]` 门控、`AnchorRMSNorm` 内置于 `g`、第 6 优化器组 `adamw_mem_table` [`5× adamw_lr = 5e-3, wd=0`]）、**Core 非对称主副逻辑 MoE**（`moe_core_shared_dim=512`、`moe_routed_core=12`、`moe_core_routed_dim=128`、`moe_core_unnorm_gate=True`、`moe_topk=2`；PC 侧 `moe_routed_pc=8, dim=256`），以及**稳定递归改进**（`anchor_orth_decay=0.55`、`infi_unit_d1=True` [`D_1=1, s=tanh`]、`infi_beta=0.88`、`peak=4` 对称几何采样 `[1,8], decay=0.72, E[R]=4.24`）。
2. **4 模块零外依 NVRTC v2（共 81 核，全 0B local spill，100% 数学等价 & `--resume` 零布局破坏）**：
   - **[`src/moe_nvrtc.py`](../../src/moe_nvrtc.py)（29 核 0B spill）**：零原子稳定计数排序/重排/反重排融合 `y_shared`（`__match_any_sync` 计数排序 + `uint4` 向量化，彻底消除 64-bit `argsort` 与 6.3M 次/调用 BF16 原子加）；TensorCore Grouped BF16 GEMM v2 采用 **16B-XOR 混淆 SMEM + 2-stage `cp.async` + `ldmatrix.x4`** 彻底消除 8/16-way bank 冲突；确定性 **Split-K `dw`**；SMEM 常驻 FP32 融合路由（Top-2）与 **6× 稀疏反向**；Shared FFN 打包单 GEMM 与 `persistent=False` BF16 权重影子（步末 `post_step()` 刷新，权重文件布局零变化）；
   - **[`src/pkm_nvrtc.py`](../../src/pkm_nvrtc.py)（新建，14 核 0B spill）**：5 大原语全链路融合（`pkm_prep_input_nvrtc`、`pkm_center_l2norm_nvrtc`、`pkm_route_2level_nvrtc`、`pkm_gather_swiglu_nvrtc`〔L2 常驻 24 MiB 拆分 B1/B2 反向防 32 MiB L2 抖动〕、`pkm_outnorm_gate_res_nvrtc`），消灭 **48 MiB 中间张量**与 **220 核发射风暴**；
   - **[`src/kda_nvrtc.py`](../../src/legacy/kda_nvrtc.py)（8 核 0B spill）**：L2 常驻 `atomicAdd` 反向（同时保留确定性归约模式）、SMEM 从 **`22,784 B → 19,200 B`**（`18.75 KiB @ D=64, CKPT_STEP=8`）推动 `sm_89` 占用率跃升至 **`5 blks/SM`**、新增前后融合核 `kda_prep_qkvab_nvrtc` / `kda_out_gate_nvrtc` 与 bool `reset_mask` 零拷贝直传；
   - **[`src/fused_ops_nvrtc.py`](../../src/fused_ops_nvrtc.py)（30 核 0B spill）+ [`src/optim.py`](../../src/optim.py) + [`src/train.py`](../../src/train.py) + [`src/evaluate.py`](../../src/evaluate.py)**：64k 词表 **Vocab-Tiled L2 CE**（`ce_vocab_lse_kernel` + `ce_vocab_bwd_inplace_kernel`，消灭 **`10.7 GB/步`** HBM 搬运）、Core 胶水 3 核（`fused_anchor_orth_decay_nvrtc`、`fused_soft_floor_norm_nvrtc`、`fused_infiloop_post_core_nvrtc`）、RMSNorm v2 0-sync 反向、NorMuon 融合 2 核（`normuon_mom_pack_nvrtc` + `normuon_rowvar_renorm_cwd_nvrtc`）配 `baddbmm` + 规范形状 `(min(m,n), max(m,n))` 合并转置桶 + 融合 CWD + 折叠 `grad_clip`（`grad_scale` 直传优化器）；`src/train.py` 新增 **`--ckpt-mode {all,kda,deep3,kda+deep3,none}`** 选择性激活重算（支持 `--resume` 无缝切换）与双槽异步 CUDA Event 读回计时；`src/evaluate.py` 走融合 CE 将单次 256 行评估从 **`16.44s → 1.92s`**（提速 **`8.56×`**）。
3. **RTX 4060 Ti 8GB 全栈加速实测阶梯（同 50M v0.2.1 1.5B 模型与 `B=32,768` tok/步）**：

| 运行档位 | 稳态步耗 | 相对原基线提速 | 真实墙钟 / 吞吐 | `vram_res` 峰值 | 备注 |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **原基线（加速前 `micro=4, ckpt=all`）** | `1,893.6 ms/步` | `1.00×` | `2,152 ms/步` / `15,229 tok/s` | `1.445 GiB` | 1.5B 前 7,314 步实测基线 |
| **NVRTC v2 + `micro=4, ckpt=all`** | `1,452.9 ms/步` | `1.30×` | — | `1.248 GiB` | 纯算子提速，显存反降 `-13.6%` |
| **NVRTC v2 + `micro=8, ckpt=all`** | `1,350.4 ms/步` | `1.40×` | — | `1.486 GiB` | 减半微步开销，仍处超安全绿区 |
| **★ 冠军档 NVRTC v2 + `micro=8, ckpt=kda+deep3`** | **`1,287.5 ms/步`** | **`1.47×` *(稳态)*** | **`1.334 s/步` / `24,567 tok/s`（端到端 `1.69×`）** | **`<= 2.750 GiB`** | 1.5B 后 **38,686 步**长训实测，0 告警 0 换页 |

#### 50M v0.2.1 双阶段完训实测归档（0.21B 基准验证 + 1.5B 满血训练）
- **1.60B 四域均衡语料与五道门禁实证（`data/derived/loop-omni-1.5b-mix-bpe-65536-6f668b5f/mix_manifest.json`，已于 2026-12-30 选项 A 磁盘清理移除派生分片）**：
  - 总规模 **`1,600,034,021` tokens**（`1,438,423` 篇切块、`32` 分片、占盘 **`2.991 GB`**，编码耗时 `726.6s`），**`gate_passed = True` 五道门禁全过**：① 全局域占比 `zh 40.00% / en 30.00% / code 18.00% / math 12.00%`（最大偏差 `0.0008%`）；② 验证切分 `val_split`（`32.00M` tok，最大偏差 `0.0052%`）；③ 256 行评估窗 `eval_window`（`262,144` tok，`zh 40.07% / en 30.33% / code 18.12% / math 11.49%`，最大偏差 `0.51%`，最低目标比 `95.73%`）；④ `window_32k_audit`（`48,829` 窗中 `99.91%` 全域齐备，`max_single_doc_tokens = 4,096`）；⑤ 机械去污自动跳过 `16` 个纯元数据空分片并过滤 `13,531` 篇退化文本。
- **阶段 1：0.21B 完训（`runs/loop-omni-50m-v21-20261217-045010`〔原目录名〕，[`configs/loop-omni-50m-v0.2.1.json`](../configs/loop-omni-50m-v0.2.1.json)）**：
  - 跑满 **`6,400` 步（`209,715,200` tok / `epoch 0`，实测 `E[R]=4.247`）**，总耗时 **`3h37m`**（显存 `1.178–1.445 GiB`，17 次探针 0 告警）；验证集 `val_bpb(R=4)` 由 `step 400: 2.3976` → `step 2000: 1.5684` → `step 5200: 1.4603` → **`step 6400: 1.3529`**；
  - 50M 256 行严测 **`R=1: 1.3649 / R=4: 1.3529 / R=5: 1.3529 / R=8: 1.3534 / R=16: 1.3559 / R=24: 1.3591`**（`R1→4 = +0.0120` 接近 v0.2.0 `+0.0065` 的两倍；`R=24` 优于 v0.2.0 `1.3616`）；`DynPKM` **`100%`** 槽活跃、`g_pre = 0.0389` / `g_core = 0.1035..0.0586`，终盘探针 `infi_gamma_r=[1.0, 0.6686, 0.2910, 0.2035]`、`core_rel_diff=0.2863`、`moe_core_active=1.00 / max_load=1.06x`，彻底治愈 v0.2.0 的 `InfiLoop` 拧紧告警。
- **阶段 2：1.5B 完训（`runs/loop-omni-50m-v21-1.5b-20261217-095801`〔原目录名〕，[`configs/loop-omni-50m-v0.2.1-1.5b.json`](../configs/loop-omni-50m-v0.2.1-1.5b.json)）**：
  - 跑满 **`46,000` 步（`1,507,328,000` tok / `epoch 0`，实测 `E[R]=4.235`）**，总 GPU 耗时 **`18.71h`**（前 7,314 步原基线 + 后 **38,686 步** `--resume` 无缝切入 NVRTC v2 + `micro=8 kda+deep3` 实测墙钟 **`1.334 s/步 / 24,567 tok/s / 1.69×`**，`vram_res <= 2.750 GiB`；**46 次周期探针〔含 step 500 预热探针共 47 次〕全程 0 告警 / 0 红线 / 0 熔断**）；
  - **1.5B 验证集收敛**：`step 1000: 1.7871` → `step 2000: 1.5872` → `step 36000: 1.3717`（进入 20% 退火）→ **`step 46000: 1.2278`**（退火段 36k→46k 暴降 **`-0.1439 bpb`**）。
- **50M v0.2.0 vs v0.2.1（0.21B / 1.5B）终盘全量 256 行多深度严测对照表**：

| 推理循环深度 $R$ | v0.2.0 @ 0.21B *(旧 50M 验证集)* | v0.2.1 @ 0.21B *(旧 50M 验证集)* | **v0.2.1 @ 1.5B *(旧 50M 验证集，同口径)*** | **v0.2.1 @ 1.5B *(1.5B 验证集)*** | 关键对比结论 |
| :---: | :---: | :---: | :---: | :---: | :--- |
| **$R=1$** | `1.3554` | `1.3649` | **`1.2373`** | **`1.2578`** | 旧集同口径较 0.21B 降 `-0.1276` |
| **$R=2$** | `1.3495` | — | **`1.2116`** | — | `R1→2 = -0.0257` |
| **$R=3$** | `1.3491` | — | **`1.2077`** | — | `R2→3` 仍有 `-0.0039` 实质增益 |
| **$R=4$（标称）** | `1.3489` | `1.3529` | **`1.2071`** | **`1.2278`** | **旧集同口径暴降 `-0.1458 bpb`；`R1→4 = +0.0302` 翻 2.5 倍** |
| **$R=5$** | `1.3489` | `1.3529` | **`1.2069`** | **`1.2277`** | 双集全局最低谷底 |
| **$R=6$** | `1.3490` | — | **`1.2070`** | — | 平稳无回弹 |
| **$R=8$（2×）** | `1.3494` | `1.3534` | **`1.2074`** | **`1.2281`** | 相对 `R=4` 漂移仅 **`+0.0003`** |
| **$R=12$** | `1.3509` | — | **`1.2096`** | — | 1.5× 外推稳态保持 |
| **$R=16$（4×）** | `1.3534` | `1.3559` | **`1.2142`** | **`1.2346`** | 远优于 `R=1`（`-0.0231 / -0.0232`） |
| **$R=24$（6× / 96L）** | `1.3616` | `1.3591` | **`1.2326`** | **`1.2519`** | **96 层 Core 展开双集均仍严胜 `R=1`** |

- **`DynPKM` 因果实锤、诚实容量边界与下一阶段放大结论**：
  1. **`DynPKM` 深度激活与因果关断消融**：1.5B 终盘 `g_pre = 0.0744`，Core 各轮门控单调抬升并高开稳态 **`g_core[r=1..8] = [0.3152, 0.3113, 0.3646, 0.3803, 0.3857, 0.3895, 0.3925, 0.3954]`**（显著高于 0.21B 的 `0.1035..0.0586`），同步伴随健康的 `InfiLoop` 深轮步长 **`gamma_r(R=8) = [1.0, 0.7523, 0.3977, 0.1987, 0.1246, 0.0993, 0.0893, 0.0852]`**；纯净 32K 窗内 **`16,251 / 16,384 (99.19%)`** 槽活跃（`p50 = 0.65×`、`p99 = 5.65×`、`max_load = 107.52×`）；在 256 行验证集上执行 **`zero_DynPKM` 关断消融**（强制清零 `DynPKM` 残差输出），`R=1 / R=4 / R=8` 的 `val_bpb` 分别恶化 **`+0.0155 / +0.0163 / +0.0169 bpb`**，实锤 `DynPKM` 随深度递增地贡献了真实、不可替代的语言建模收益。
  2. **诚实边界定位**：① 常规温度下英文已能连贯成段、中文流畅度较 0.21B 明显改善，但在低温度下 **`31.11M` 非词表参数与 `d=256` 窄残差流的容量墙**非常明确（仍易复读，世界事实储备与代码逻辑深度受限）；② `DynPKM` 虽 99.19% 槽活跃且 `p50=0.65× / p99=5.65×`，但极少数高频单槽存在 `107.52×` 轻度热点（`slot_bias` 已顶至 `±0.8` 钳位上限），需在放大版本中适当放宽或微调 `slot_bias` 钳位与步长。
  3. **结项与放大决策**：**50M 探针已完成全部历史使命**（无界外推稳态、深算增益翻 2.5 倍、`DynPKM` 因果证真与 NVRTC 全栈加速全部 100% 闭环验证），后续不再在 `d=256` 小模型上继续加 token，下一步主线转向放大主干宽度（**`300M–1B`, `d=768–1024`**）。

### 6.4 本地 `RTX 4060 Ti 8GB` WDDM 显存安全区、无同步 `grouped_mm` 与 NVRTC `.cubin` 运维细则

#### 6.4.1 WDDM 显存安全区与隐性换页防线
- **实测根因**：本机 `RTX 4060 Ti 8GB` 在 Windows WDDM 下净可用独占显存 `6.91 GiB`。当 `eval + ckpt + sample` 将 PyTorch Caching Allocator 的 `reserved` 推高至 `~6.05 GiB` 且未回收时，WDDM 会静默换页至主机共享内存（PCIe 带宽仅显存 1/20），导致吞吐从 `6,273 tok/s` 无报错腰斩至 `3,540 tok/s`。
- **三级显存红线与强制工程护栏**：
  - **绿区（常态目标）**：`memory_reserved() <= 5.0 GiB`（为 WDDM 桌面与临时峰值留足 `~1.9 GiB` 硬缓冲）；
  - **黄区告警**：`5.0 – 5.5 GiB` → `metrics.jsonl` 标 `vram_warn=True`，并在 `do_eval / do_sample / save_step` 返回前自动触发 `torch.cuda.empty_cache()` 回收临时峰值碎片；
  - **换页红线与外部抢占区分（`_assess_wddm_step`）**：`reserved > 5.5 GiB` 或按等效层数 `P + C*R + D` 归一化速率骤降 `> 30%` 且 `reserved > 5.2 GiB` → 输出 `[WDDM-PAGING-RISK]`；若本进程 `reserved <= 5.0 GiB` 但单步耗时突发 `dt_s > max(30.0, 10.0 * med_dt)` → 记录 `ext_gpu_contention=True` 与 `[WDDM-EXT-CONTENTION]`（准确区分外部桌面/其他进程抢显存停顿与自身换页）。
- **Windows WDDM 专属环境硬约束**：
  - **仅限独立 `src.train` 进程初始化阶段启用 `torch.cuda.set_per_process_memory_fraction(0.75)`**（硬封顶 `6.0 GiB`，宁可暴露真实 OOM 绝不静默换页慢跑；严禁在通用模型模块导入期全局调用，避免干扰 `pytest` 共享进程）；
  - 分配器配置采用 **`PYTORCH_CUDA_ALLOC_CONF=max_split_size_mb:128,garbage_collection_threshold:0.8`**（**严禁**照搬 Linux 的 `expandable_segments:True`，Windows WDDM 不支持）；
  - `evaluate_bpb` 优先走 `fused_cross_entropy_linear` 词表分块融合评估（单次 256 行评估从 `16.44s → 1.92s`，绝不物化整批 `[B, T, 65536]` logits；无融合头时回退单行前向）；检查点加载/保存严守 `map_location="cpu"` 与逐张量 `.cpu()`。

#### 6.4.2 50M 微批与选择性重算 (`--ckpt-mode`) 显存甜点决策矩阵（NVRTC v2 + WDDM `CUDAGraph` 实测）
- **50M v0.2.1 精确显存账**：静态基座约 **`~1.00 GiB`**（`47.89M` FP32 权重 `192 MB` + 梯度 `192 MB` + `NorMuon/Fused AdamW` 状态 + CUDA 上下文/workspace）；配合 4 模块 NVRTC v2、`--ckpt-mode` 选择性激活重算与共享 `MemPool` `CUDAGraph`（且仅当 `reserved > 3.5 GiB` 时才在评估期暂停图池，杜绝反复重捕），`micro=8 + --ckpt-mode kda+deep3` 在 1.5B 后 38,686 步长训中 **`vram_res <= 2.750 GiB`**、真实墙钟 **`1.334 s/步`（`24,567 tok/s`，端到端提速 `1.69×`）**，0 告警 0 换页。

| 本地实验场景 | 推荐配置 | 全程 `max_reserved` | 稳态吞吐实测/预期 | 重算模式 (`--ckpt-mode`) 取舍 |
| :--- | :--- | :---: | :---: | :--- |
| **★ `50M` v0.2.1 冠军档（[`configs/loop-omni-50m-v0.2.1-1.5b.json`](../configs/loop-omni-50m-v0.2.1-1.5b.json)）** | **`micro=8, accum=4, ckpt=kda+deep3, CG, R∈[1,8] peak=4 decay=0.72`** | **`<= 2.750 GiB`** *(100% 命中图，0 告警)* | **稳态 `1,287.5 ms` / 38,686 步墙钟 `1.334 s/步`（`24,567 tok/s`, `1.69×`）** | **`kda+deep3`（首选冠军档：仅重算 KDA 与深圈 `r≥3`）** |
| **`50M` v0.2.1 超低显存档** | `micro=8 / micro=4, ckpt=all, CG` | **`1.486 GiB` / `1.248 GiB`** | 稳态 `1,350.4 ms` (`1.40×`) / `1,452.9 ms` (`1.30×`) | **`all`**（多任务桌面并跑时极限省显存） |
| **`50M` v0.2.0 几何外推历史归档（[`configs/loop-omni-50m-extrap.json`](../configs/loop-omni-50m-extrap.json)）** | `micro=8, accum=4, ckpt=8, CG, R∈[1,8] decay=0.75` | `1.756–2.168 GiB`（中位 `1.857 GiB`） | 均 `17,961` / 中位 `20,101` / 峰 `40,217 tok/s`（6,400 步 `3.24h`） | `all`（v0.2.0 归档基线） |
| **`50M` v0.2.0 固定 `R=4` 历史归档（[`configs/loop-omni-50m.json`](../configs/loop-omni-50m.json)）** | `micro=8, accum=4, ckpt=8, CG, R=4` | `~2.02 GiB` | `~19,644 tok/s`（`R=1..8: 36.5k→12.1k`） | `all` |
| **`50M` 极限无重算档（空桌面独享显存）** | `micro=4, accum=8, ckpt=none, CG` | `~4.54 GiB` *(稳守 ≤5.0G)* | `~20k+ tok/s` | `none`（`--micro-batch-size 4 --no-grad-checkpoint`） |
| **`50M` 长上下文 / 超深循环（`T=2048–4096` 或 `R>8`）** | `micro=1–2, accum=16–32` | `~2.6–4.2 GiB` | 稳态无换页 | **`all` / `kda+deep3`**（必开） |
| **`150M` `AutoScale` 代理（`d=512, T=1024`）** | `micro=1–2, accum=16–32` | `~4.1 / 4.9 GiB` | 稳态无换页 | **`all` / `kda+deep3`** |
| **`50M` 错配（`micro>=4, no AC, 无 CG/NVRTC`）** | **严禁** | `> 6.5 GiB` | 必触发 WDDM 换页/OOM | — |

#### 6.4.3 4 模块零外依 NVRTC v2 内核栈与 KDA `.cubin` 运维细则
1. **全栈 4 模块 81 核零溢出架构（100% 数学等价、零 `.item()` 同步、`CUDAGraph` 与 `--resume` 全兼容）**：
   - **[`src/moe_nvrtc.py`](../../src/moe_nvrtc.py)（29 核 0B spill）**：`__match_any_sync` 零原子计数排序/重排/反重排融合 `y_shared`、16B-XOR 混淆 SMEM + 2-stage `cp.async` + `ldmatrix.x4` 消 8/16-way bank 冲突、确定性 Split-K `dw`、SMEM 常驻 FP32 融合路由（Top-2）与 6× 稀疏反向、Shared FFN 打包单 GEMM 与 `persistent=False` BF16 影子权重；
   - **[`src/pkm_nvrtc.py`](../../src/pkm_nvrtc.py)（14 核 0B spill）**：`DynPKM` 5 大原语全链路融合（输入拼接+门控、去中心 L2-norm、两级 Warp Top-4 路由+稀疏反向、L2 常驻 24 MiB 拆分 B1/B2 Gather-SwiGLU、融合 `AnchorRMSNorm`+门控残差），彻底消灭 48 MiB 中间张量与 220 核发射风暴；
   - **[`src/fused_ops_nvrtc.py`](../../src/fused_ops_nvrtc.py)（30 核 0B spill）**：64k 词表 Vocab-Tiled L2 CE（消 10.7 GB/步显存搬运）、Core 胶水 3 核（阻尼正交锚点、零参软地板、InfiLoop 后壳）、`k=4` 因果 `dwconv+SiLU`、RMSNorm v2 0-sync 反向、以及 NorMuon 融合 2 核（Momentum+Pack 与 RowVar+Renorm+CWD）；
   - **消除 `post_step()` 隐藏同步与热路径短路**：`MLAAttention` 在 `muon_clip_tau <= 0`（50M 默认 `0.0`）时跳过 `_track_max_logit` / `apply_muon_clip()`；`IsoExpMoE.update_bias`（`tot >= 4*N_r`）与 `DynPKM.update_bias`（因果 `q_mean` EMA + 两级平滑 `tanh` 偏置）与 `refresh_moe_bf16_shadows` 全程零 `.item()` 同步。
2. **NVRTC KDA 原生 `.cubin` 缓存与零溢出硬门禁（[`src/kda_nvrtc.py`](../../src/legacy/kda_nvrtc.py)，8 核 0B spill）**：
   - **启动强制自检并写入 `env.json`**：调用 `get_kda_kernel_info(head_dim)`，硬验收：
     - `bin_kind == "cubin"`（确认原生 SASS：`4060 Ti` 为 `sm_89`，`H800` 为 `sm_90`，`5090/6000D` 为 `sm_120`，杜绝静默降级 `.ptx` JIT）；
     - **`fwd_local_spill_bytes == 0` 且 `bwd_local_spill_bytes == 0`**（全栈 4 模块 81 核均强制零局部内存溢出）；
     - `bwd_shared_bytes <= 49,152`（48 KiB 静态 SMEM 上限；v2 升级启用 L2 常驻 `atomicAdd` 反向、前后融合核 `kda_prep_qkvab_nvrtc` / `kda_out_gate_nvrtc` 与 bool `reset_mask` 零拷贝直传，将 `D=64, CKPT_STEP=8` 的反向 SMEM 从 **`22,784 B` 压降至 `19,200 B`（`18.75 KiB`）**，在 `sm_89` 达 **`5 blks/SM`**；确定性回退路径与 `CKPT_STEP=16` / `D=128` 仍保持 0B 溢出）；
   - **缓存与全库回归运维**：建议持久化配置 `NVRTC_CACHE_DIR`（避免 Windows `%TEMP%` 清理触发冷编）；SHA-256 键绑定 `nvrtc_version + torch.version.cuda + sm + flags + source` + `*.{pid}.tmp` 原子替换；`NVRTC_DISABLE_CACHE=1` 仅限核单测调试禁用；双路径（NVRTC vs Eager FP32）前/反向最大误差回归红线 `< 1e-4`。在 v0.2.0 归档基线（30 个 `test/test_*.py`、`607 passed`）基础上，v0.2.1 新增 3 套核与速度回归套件（[`test/test_moe_nvrtc_v2.py`](../../test/test_moe_nvrtc_v2.py)、[`test/test_pkm_kda_nvrtc.py`](../../test/test_pkm_kda_nvrtc.py)、[`test/test_train_optim_speed.py`](../../test/test_train_optim_speed.py)，全库共 33 个 `test/test_*.py`），完整覆盖 4 模块 NVRTC v2、选择性重算 `--ckpt-mode`、折叠裁剪与 `--resume` 等价性。

---

## 七、坚决否决清单（反缝合怪永久防火墙）

- **架构类**：双套大网 `HRM` / 整稿 `TRM` / PrefixLM `HRM-Text`；拆散 8 层 Core 做宏算子路由或 `2×4L` 切换（`JSR>1` 爆炸 + `4× H800` 反慢 `+22%`）；逐 token 跳层 / 非因果 `MoD`；闭环 Core 串行慢规划器（`+1,673%`）；在主残差流 $h_r$ 插硬 VQ 或极窄低秩瓶（破坏叠加 BFS）；对未归一化残差主干直接做无界 FiLM 乘加；**`AdaLN (film_net) + 6D u_r`（`gamma_prev` 偷渡步索引 + 死维度 + 拖慢 `12.7%`，50M v0.2.0 实证删除）**；**无阻尼正交投影 $P_e^\perp(h)+e$（放任 $\|h_\perp\|$ 膨胀，已被有界收缩锚点 `0.5*(h+e)` [v0.2.0] / 阻尼正交锚点 `anchor_orth_decay=0.55` [v0.2.1] 全面取代）**；`InfiLoop` 裸初始化 $D_0=1$ 或硬 `clamp` 打分（注：v0.2.1 `infi_unit_d1=True` 仍锁死第 1 轮 $\gamma_1 \equiv 1, h_1 = z_1$ 后再置 $D_1=1$，绝非旁路第 1 轮）；**`STARS` 轨迹差分谱正则（Step-0 已发散 + Top-k 非 Lipschitz 奇点 + 单边 `detach` 压死 Core，50M 实证致 400 步熔断已永久删除）**；**`MLA-Read-Gate` 正标量门接 `post_attn_norm`（尺度不变性数学抵消，已永久删除；`DynPKM` 严格将 `AnchorRMSNorm` 内置于标量门 `g` 之内杜绝复犯）**；按头驱逐 `DMC/DuoAttention/Ada-KV`（MLA 共享 $c_{kv}$ 省 0 字节）；把 `Titans/Infini/MTLA` 叠在 MLA 上；`H-Net/BLT` 字节分块；步索引 $\phi(r)$；任何 post-$W_{UK}$ Norm 或 post-$W_Q$ Norm（破坏 `MuonClip` 缩放）；向无界 raw `logits` 加 MoE 偏置、偷窥总步数 $R$ 或 **`rho<0.15` 硬阈值 3-Phase MoE（被 `InfiLoop` 饿死 Phase 1 并放大稀疏噪声，已统一为单相 + `tot>=4*N_r` 护栏）**；在 50M 短上下文主干中强塞休眠 `PlanSlots` / `MTP` / `4:1 GDLA`；`1L KDA-MTP` 复用 MoE 块；`MTP >= 2`。
- **训练与系统类**：预训期 `RPT`（`55×–546×` 算力）；**预训热路径在线跑 `VoI`（早中期纯学噪音且拖慢 `+30.5%`，已改为冻结主干独立后训 `scripts/calibrate_voi.py`）**；**`muon_clip_tau=0` 仍执行 $O(T^2)$ $QK^\top$ 追踪**；预训期不可逆写驱逐；主体步截断 `TBPTT` 或 `k=1` JFB；裸 `GRPO/DAPO` 跑 MoE-Loop；无条件线性 CoT 长度惩罚；预训期 `NVFP4/1.58-bit`；全网手写 Tier-C Mega-Kernel；端侧 8GB 跑 `M=8` 潜分支；优化器脆弱维度阈值分组（如 `min(shape) < 16`）；桶级大块顺序写数据或不切块超长文档直接入训；Windows WDDM 下开启 `expandable_segments:True`、未按等效层数归一化随机深度速率检测、或跳过显存红线放任静默换页。

---

## 八、历史演进与专项调研归档记录（口径均以本文为准）

以下 9 份阶段推演文档留存于原始设计会话归档中，本仓库仅维护本文档作为唯一单一版本真源：

| 归档文档名 | 核心内容定位 | 与本总规格书的关系 |
| :--- | :--- | :--- |
| `loop_omni_dynamic_planning_8b_50b.md` | 动态规划三拼图、`JSR>1` 证明、MoE $M_e$ 悬崖与 50B 多卡精算 | **最新专项细则**（全部结论已合入本总纲） |
| `loop_omni_train_opt_and_ib_intel.md` | 压缩即智能（`4:1 GDLA`/`RVQ-1`/正解密度）与 2025–2026 训练革新 | **最新专项细则**（已按原生真实路线裁决去蒸馏） |
| `loop_omni_adaptive_compressed_attention.md` | `Loop-Zoom NSA-MLA` 完整数学、Pre-RoPE 质心池化与 1M–4M 端侧账 | **最新专项细则**（全部结论已合入本总纲） |
| `loop_omni_extreme_kernels_all_hw.md` | 本机 `4060 Ti` 真卡硅基实测、`sm_120` 核效剖析与全 8 硬件极值 | **内核与实测基准**（AutoDL 实时报价已在本总纲补齐） |
| `loop_omni_infinity_unbounded_depth.md` | `Loop-Omni-∞` 无界深度、`InfiLoop`/`STARS`/`SV-Halt`/`CDB`/`DASV` 详推 | **无界深度专项细则**（3D 已升维至 4D + 动态规划） |
| `loop_omni_v4_frontier_playbook.md` | `IsoExp MoE-8.3B` 推导、开源数据集地址、4 层平滑评测与 24h 守护泵 | **数据/评测/运维参考**（词表与蒸馏决策已由本总纲更新） |
| `loop_omni_1m_v3_and_posttrain.md` | v2→v3 红队 3 大 Bug 详证、1L `KDA-MTP` 与 8 步后训练细则 | **历史基线**（RL 已由 `SAPO + R3-Full` 升级） |
| `loop_omni_1m_v2_design.md` / `loop_7b_design.md` | v1 7B 纯文本与 v2 3:1 全模态初始设计 | **历史演进归档**（已由本总纲全面取代） |
