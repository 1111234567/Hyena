# Loop-Omni-∞ 8.3B-A1.3B（50B 原生真实世界版）统一工程规格书

> **文档地位（唯一真源）**：本文档将下一代全模态循环架构的完整推演、前沿调研、硬件实测、50M 实训排雷与全栈系统精算收口为**仓库内单一权威规划规格书**，已解决前序 9 份阶段草稿及实训审计中的全部口径演进与冲突（历史专项附卷目录见文末第八节）。
> **当前状态**：**50M 全栈落地与 Round-1 实训验真完成，Round-2 几何外推 + 无阈值 VoI + 全深度完整反向配置已就绪待跑（8.3B 目标规格锁版）**（第 6.3 节第 2 批代码修复与第 3 批全栈 NVRTC / 批量 NorMuon / WDDM CUDAGraph 加速已全量合入并通过 `loop-omni-50m-20261215-161533` 6,400 步全流程实训验真；Round-2 峰值=1 几何递减 + 无阈值 VoI 元认知 + 全深度 `R∈[1,16]` 完整精确反向配置 [`configs/loop-omni-50m-extrap.json`](../configs/loop-omni-50m-extrap.json) 已通过 `R=16` 极限压测与 8 步真机冒烟验真待全训；`0.4B-Total / MoE-2B-A0.4B` 云端消融门禁与多模态前端待后续阶段推进；现网已落地基线与现状见 [`../model-training.md`](../model-training.md)）。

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
| **MoE 专家配置** | **`Iso-Exposure 24/96`**（Prelude/Coda `1 共享(1536)+24 路由(1280)`；Core `1 共享(1536)+96 路由(1280)`）；`sigmoid(logits)` 加偏置 + 真物理 3-Phase；预训固定 `Top-4`（50B 下每专家精确等曝光 `8.33B` tok），后训 **`DTop-p k ∈ [0, 8]`** |
| **词表与全模态** | **`64k SuperBPE (V=65,536, t=57,344, uint16)`**（修单数字 `r"\|\d"` + 5% BPE-Dropout + 末 256 控制槽）；原生 `63M` Omni-In（`VisionOmniStem` + `Mimi RVQ-1` 语义流 + `18M Stem-EMA SIGReg JEPA`）+ 独立 `150M` 全双工 Talker |
| **上下文与注意力** | **原生 `1M`（端侧叠 `DMS` 推 `4M`）**；读侧 **`Loop-Zoom NSA-MLA`（`B1=64, B2=512`）+ 因子化 `4:1 GDLA` 潜空间去噪 + `Post-SDPA Gate` + Core 专属 `MLA-Read-Gate`**；无 post-$W_Q$/post-$W_{UK}$ Norm；后训末段可选 1.5k 步页对齐 **`DMS`** |
| **无界深度与动态规划** | 时间齐次 `InfiLoop`（$D_0 \equiv 0$ + `2.0·tanh(raw/2.0)` 双保险）+ 正交重注入 + **有界零初 AdaLN（块内归一化支路）** + 晚步 `STARS`（作用于 $J_{\text{core},r}$）+ **`Prelude-Anchored` 块级并行计划槽 $P_c$（`use_plan_slots` 独立开关）** + **Prefill 事前元认知预算头** + `SV-Halt` / `~2M` $\hat{E}_\psi$ + **`O-Backtrack` 正交回滚 & 高熵 `M=2/4→2` 潜搜索** |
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
        INJ["正交锚点重注入 + 6D u_r + 零初计划槽注入\n+ 有界零初 AdaLN (0.5·tanh, 块内归一化支路)"]
        KDA["6L KDA (FP32 态 6 MiB 驻留 L2, 多尺度 1D a_bias)\nDecode 影子步只读 / 停机原子提交"]
        MLA["2L Loop-Zoom NSA-MLA + 因子化 4:1 GDLA\n无 post-W_Q/W_UK Norm + Core 专属 MLA-Read-Gate + 4 档变焦"]
        MOE["8L IsoExp 96E MoE (sigmoid+零均值偏置, 预训 Top-4 / 后训 DTop-p)\n真物理 3-Phase 偏置 + 96B 不应期迹"]
        INF["InfiLoop 双保险 (D_0=0, 2·tanh) + STARS(J_core) + SV-Halt / ~2M E_ψ"]
        BT["O-Backtrack 正交回滚 (Step-0 仅埋 +512 参)\n高熵 10-15% 词触发 M=2 / 4→2 潜分支"]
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
    PLAN -.->|"零初残差 / AdaLN 条件 (Internal RL)"| INJ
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
| **+ `Loop-Omni-∞` 无界核**（有界零初 AdaLN `film_net` + `InfiLoop` + `SV-Halt` + `~2M` $\hat{E}_\psi$ + 3-Phase 路由） | `+4,457,000` | `+0.053%` | 全部控制头强锁 `adamw_ctrl`，静态显存 `< +0.04 GiB` |
| **+ 因子化 `4:1 GDLA` 潜空间去噪**（4 层 MLA 各增 4 个因子化共享噪声头 `w_q2_nope + w_uk2` + `w_q2_rope` + $\lambda_h$） | `+6,422,528` | `+0.077%` | 精确核算 $4d(n_{\text{noise}}d_h)+4d_c(n_{\text{noise}}d_h)+2d(n_{\text{noise}}d_r)+4dH$；**`0 B` KV 增量**，保 $W_{UK}/W_{UV}$ 吸收 |
| **+ `Loop-Zoom NSA-MLA` + 休眠 `DMS`**（L1/L2 金字塔 + 三路门 + 变焦控 + `8.2k` DMS） | `+2,269,000` | `+0.027%` | 控头归 `adamw_ctrl`；1M 金字塔元数据仅 `+40.5 MiB` |
| **+ `Prelude-Anchored` 持久计划槽 $P_c$**（`C_p=64, M_p=8, d_p=256`，瓶颈分解 `2d → d_p → M_p·d_p`） | `+2,960,000` | `+0.035%` | 归 `adamw_ctrl`；`use_plan_slots` 独立开关，需过 `0.4B-Total @ 2B tok (32k)` 门禁（原未瓶颈粗估 `+2.63M`） |
| **+ Prefill 事前元认知预算头** + **`O-Backtrack` (6D $\mathbf{u}_r$) & Core 专属 `MLA-Read-Gate`** | `+532,622` | `+0.006%` | `O-Backtrack` 仅 `+512` 参、`MLA-Read-Gate` `+4,110` 参（2 层 Core MLA 各 `2048+6+1`） |
| **★ 暂定锁版总唯一参数** | **`8,361,141,150`** | **`100.000%`** | **`8.361B` 总参 / `~1.30B` 单步活跃（总增量仅 `+0.199%`！）** |

### 2.2 全家族四档精确同构缩放对照表（`50M / 0.4B-Total / MoE-2B-A0.4B / 8.3B-A1.3B`）

*(统一采用 `64k SuperBPE (V=65,536)`、因子化 `4:1 GDLA`、`prelude_norm`、瓶颈 `PreludePlanSlots` 精确核算；全矩阵/专家维度严格 16 对齐且 $d_h \in \{64, 128\}$ 满足 `F.grouped_mm` 对齐与 NVRTC KDA 零溢出硬门禁)*

| 维度 | `50M` 本地代理 (`4060 Ti 8GB`) | `0.4B-Total` 轻门禁 (`1×5090`, `~¥112/10B`) | `MoE-2B-A0.4B` 半宽同构 (`8×5090`, `~¥180–360/10B`) | `8.3B-A1.3B` 旗舰 (`4×H800 SXM`) |
| :--- | :---: | :---: | :---: | :---: |
| **骨干拓扑 / $N_{\text{eff}}(R=4)$** | `(4,4,4)` / `24` | `(4,8,4)` / `40` | `(4,8,4)` / `40` *(与 8.3B 同深)* | `(4,8,4)` / `40` |
| **MLA 层与 RoPE/NoPE** | `L3(R), L7(R), L11(N)` | `L3(R), L7(N), L11(R), L15(N)` | `L3(R), L7(N), L11(R), L15(N)` | `L3(R), L7(N), L11(R), L15(N)` |
| **$d / H / d_h / d_c / d_r$** | `256 / 4 / 64 / 128 / 32` | `512 / 8 / 64 / 192 / 32` | `1024 / 16 / 64 / 256 / 32` *(精确 1/2× 宽)* | `2048 / 16 / 128 / 512 / 64` |
| **4:1 GDLA ($n_{\text{noise}}$) & `d_film`** | `1` / `128` | `2` / `128` | `4` / `192` | `4` / `256` |
| **IsoExp MoE (共享 / PC / Core / Top-k)** | `1×256` / `6×256` / `24×256` / `k=2` | `1×384` / `12×416` / `48×416` / `k=4` | `1×768` / `24×640` / `96×640` / `k=4` | `1×1536` / `24×1280` / `96×1280` / `k=4` |
| **`tie_embeddings` & 嵌入账** | **`True`** (`wte=16.78M`, 省 `16.78M`) | `False` (`wte+lm=67.11M`) | `False` (`wte+lm=134.22M`) | `False` (`wte+lm=268.44M`) |
| **计划槽 $P_c$ (`C_p, M_p, d_p`)** | 独立开关（默认 **OFF**；开 `32,4,64` 仅 `+103k`） | **正式门禁靶标** (`64,8,128`, `+542k`) | (`64,8,192`, `+1.48M`) | (`64,8,256`, `+2.96M` 瓶颈) |
| **总唯一参 / 非嵌入参** | **`51.67M` / `34.90M`** *(plan=ON: `51.78M`)* | **`405.4M` / `371.9M`** | **`2.145B` / `2.078B`** | **`8.361B` / `8.227B`** *(含 Omni 63M+MTP 44M)* |
| **单 Core 步活跃参 *(含头/不含 `wte`)*** | `28.08M` / `11.30M` | `139.6M` / `106.0M` | **`383.4M`** / `316.3M` | **`~1.30B`** / `~1.16B` |
| **$R=4$ 等效算力参 *(不含 `wte`)*** | `22.94M` | `214.8M` | `691.0M` | `~2.55B` |
| **Peri-LN $\beta_{\text{DL}}$ / `router_bias_lr`** | `0.0722` / **`0.002`** | `0.0559` / **`0.001`** | `0.0559` / **`0.001`** | `0.0559` / **`0.001`** *(S3 末 10% 归 `0`)* |

- **四档分工与硬约束说明**：
  1. **`50M` 强制 `tie_embeddings=True`**：因 `V=65,536` 若不绑定权重，双嵌入将占 `33.55M`（超半数总参）；绑定后嵌入仅 `16.78M`，保留 `34.90M` 充沛非嵌入容量供本地 `RegMix` 与机制排雷。
  2. **`use_plan_slots` 独立消融开关**：正式去留门禁锚定在 **`0.4B-Total @ 2B tok (32k)`**（`ΔBPB <= -0.004` 保留，否则剥离）；`50M` 代理默认关闭作为纯净无界循环基线，亦可开启验证机制与 C3 零泄漏单测（仅增 `+103k` 参）。
  3. **`0.4B-Total` vs `MoE-2B-A0.4B` 职责互补**：`0.4B-Total`（`d=512`）承担单卡 `5090` 极速低成本单变量门禁（`P_c / GDLA / RVQ-1 / ReLU²`）；`MoE-2B-A0.4B`（`d=1024`, 精确半宽同深）承担 `CompleteP (m_W=4)` 坐标校验与多卡缩放核验，两档各司其职、无双重口径。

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

2. **KDA 通道衰减、`L2-norm` 与因果 `dwconv` 规范**：
   - **`a_bias` 多尺度 1D 初始化**：严禁全通道统一常值初始化（如 `2.0` 半衰期仅 `5.5 tok`），强制采用跨通道对数间距初始化 `linspace(1.0, 5.0, d_h)`（半衰期覆 `2.2–103 tok`；`8.3B` 长文可放宽至 `+6.0` 覆 `~280 tok`），并以 **1D `(H * d_h,)`** 存储、强制归入 `adamw_nodcy`（杜绝 2D 偏置在 `H=16` 时漏入 `NorMuon`）。
   - **FP32 `L2-norm` 稳定红线**：KDA 的 $q, k$ 强制施加 **FP32 `L2-norm (eps=1e-6)`**，数学保证状态转移算子 $(I - \beta k k^\top)$ 谱范数 $\le 1$ 永不发散。
   - **`dwconv (k=4)` 隔离与内核边界**：遇 `reset_mask` 严格屏蔽跨文档卷积抽头，实现上禁用 `unfold(2,4,1)` 物化 4× 中间张量，改用移位累加或 `§6.1` Tier-B ① 寄存器内掩码；`src/kda_nvrtc.py` 的 `S_ckpt` 路径定位为 `50M / 0.4B` 本地高速核，`8.3B (D=128, T=4096)` 必切 `§6.1` Tier-B ① 分块 WY 核（`chunk=64` 将状态检查点显存压降 8×）。

3. **`Anchor-Centered RMSNorm` 与强制 `prelude_norm`**：
   - 全网采用 `scale = init_scale + w`（`w` 零初，归 `adamw_nodcy`）：常规前置 Norm 锚 `1.0`，Peri-LN 后置 Norm 锚 DeepLoop 缩放 $\beta_{\text{DL}} = 1/\sqrt{8 N_{\text{eff}}}$，防止 Weight Decay 将残差增益拉爆 25×。
   - **强制 `prelude_norm`**：Prelude 出口必须经 `prelude_norm = AnchorRMSNorm(d, init_scale=1.0)` 输出锚点 $e$（杜绝因 `wte` `std=0.02` 导致入 Core 信号 RMS 仅 `~0.205`、与 DeepLoop $\beta_{\text{DL}}$ 推导假设失配 5×）。

4. **`IsoExp MoE` 路由（DeepSeek-V3 `sigmoid(logits)` 加偏置 + 零均值钳位 + 真物理 3-Phase）**：
   - 路由输入拼入 $\operatorname{RMSNorm}(\Delta h^{(r)})$，**全路由计算锁死 FP32 精度孤岛**；**严禁向无界 raw `logits` 加偏置**，必须先经 `sigmoid` 压缩至 `(0, 1)` 再加偏置与外置不应期惩罚：

$$s_{i,t} = \sigma(\text{logit}_{i,t}) \in (0, 1),\qquad \tilde{s}_{i,t} = s_{i,t} + b_i^{(p)} + b_{i,t}^{\text{ext}}$$

$$\mathcal{T}_t = \operatorname{TopK}\!\big(\{\tilde{s}_{j,t}\}_{j=1}^{N_r},\, K\big),\qquad g_{i,t} = \frac{s_{i,t}\cdot\mathbb{I}[i\in\mathcal{T}_t]}{\sum_{j\in\mathcal{T}_t} s_{j,t} + \varepsilon}$$

   - 因 $s_{i,t}\in(0,1)$ 跨度严格 `< 1.0`，只要偏置差 $\Delta b \ge 1.0$ 必然唤醒任意 0 命中专家，且 `O-Backtrack` 外置不应期惩罚 $b^{\text{ext}}\in[-1.5,-0.5]$ 落在统一 `[0,1]` 量纲。
   - **无分支零同步、零均值防漂移、钳位偏置更新**（多卡先 `all_reduce(SUM)` 计数，绝不调 `.item()`）：

$$b^{(p)} \leftarrow b^{(p)} + \mathbb{I}\!\Big[\sum_j c_j^{(p)} > 0\Big]\cdot \eta_b \cdot \operatorname{sign}\!\big(\bar{c}^{(p)} - c^{(p)}\big)$$

$$b^{(p)} \leftarrow \operatorname{clamp}\!\Big(b^{(p)} - \frac{1}{N_r}\sum_{j=1}^{N_r} b_j^{(p)},\; -B_{\max},\; +B_{\max}\Big),\qquad B_{\max} = 2.0$$

   - 去均值保持 `TopK` 严格不变且杜绝全体偏置顶天花板；`router_bias_lr`（$\eta_b$）档位锁死：**`50M` 用 `0.002`**（短训 500 步可跨 `1.0` 全满程），**`0.4B-Total / MoE-2B-A0.4B / 8.3B-A1.3B` 用 `0.001`**，且 **S3 退火末 10% 归 `0.0`** 冻结路由稳态收口。
   - **时间齐次真物理 3-Phase 偏置**（**严禁偷窥总步数 $R$ 做 `r == R - 1` 分相！**）：纯局部状态、零 `.item()` per-token 物理相：

$$p_{t,r} = \begin{cases} 0\ (\text{初态}), & b_{\text{init}} = 1\ (r=1) \\ 2\ (\text{收敛}), & b_{\text{init}} = 0 \land \rho_{r-1} < \rho_{\text{conv}}\ (\rho_{\text{conv}}=0.15) \\ 1\ (\text{演进}), & \text{otherwise} \end{cases}$$

   - 路由查表 `b_tok = expert_bias[p_tok]`、计数用纯张量 `bincount(p_tok * N_r + flat_idx, minlength=3*N_r).view(3, N_r)`，配合每 token **`96 B` 短时不应期迹 $m_t^{(r)}$**（监控相邻轮专家 Jaccard `< 40%`），100% 静态张量形状且训推无界外推严格等价。*(注：`0.4B-Total` 可选 A/B：等参 `1.5×` 宽 `ReLU²` vs `SwiGLU`。)*

### 3.2 `Loop-Omni-∞` 无界时间齐次自治核（有界零初 AdaLN + `InfiLoop` 双保险 + `STARS` 修正）

给定 Prelude 经 `prelude_norm` 输出的不可变语义锚点 $e = \operatorname{AnchorRMSNorm}_{1.0}(\operatorname{Prelude}(x_t))$（初始化 $h_0=e, D_0 \equiv 0, \Delta h_0=0$），每步 $r=1,2,\dots$ 执行严格相同的自治算子（零步索引 $\phi(r)$）：

1. **正交锚点重注入与 6D 步级状态向量**：

$$\tilde{h}_{r-1} = \left(h_{r-1} - \frac{\langle h_{r-1}, e\rangle}{\|e\|_2^2 + \varepsilon}e\right) + e,\qquad \mathbf{u}_r = \Big[b_{\text{init}},\; \operatorname{clamp}\!\big(\log(\rho_{r-1} + 10^{-4}),\, -6.0,\, +2.0\big),\; \kappa_{r-1},\; \gamma_{r-1},\; \tau,\; b_{\text{bt}}\Big] \in \mathbb{R}^6$$

   对 $\log(\rho_{r-1} + 10^{-4})$ 显式钳位至 `[-6.0, +2.0]`，防止收敛期极小 $\rho_{r-1}$ 主导条件 MLP 输入。

2. **有界零初 AdaLN（彻底取代无界残差 FiLM；`film_net` 强锁 `adamw_ctrl`，严禁入 `NorMuon`）**：
   - 步级条件编码（FP32，每 Core 步 $r$ 算一次）与末层严格零初始化（$W_{\text{film},2}=0, b_{\text{film},2}=0$）有界调制生成：

$$\mathbf{z}_{\text{in}, r} = \big[\mathbf{u}_r;\; \operatorname{AnchorRMSNorm}(\Delta h_{r-1});\; \operatorname{AnchorRMSNorm}(\mathbf{p}_r)\big] \in \mathbb{R}^{6 + d + d_p}$$

$$(\hat{\alpha}_r, \hat{\beta}_r) = \operatorname{chunk}_2\!\big(W_{\text{film},2}\operatorname{SiLU}(W_{\text{film},1}\mathbf{z}_{\text{in},r} + b_{\text{film},1}) + b_{\text{film},2}\big) \in \mathbb{R}^d \times \mathbb{R}^d$$

$$\alpha_r = c_{\text{film}}\tanh(\hat{\alpha}_r),\qquad \beta_r = c_{\text{film}}\tanh(\hat{\beta}_r),\qquad c_{\text{film}} = 0.5$$

   - 数学硬界保证 $1 + \alpha_r \in (0.5, 1.5)$（严格正值，永不翻号或坍塌）、$\beta_r \in (-0.5, +0.5)$、Step-0 精确恒等（$\alpha_r=\beta_r=0$）。
   - **唯一合法注入位置（铁律：严禁直接乘加到未归一化残差主干 $h_{\text{in}}$！）**：从 $x^{(0)} = \tilde{h}_{r-1}^{\text{plan}} = \tilde{h}_{r-1} + \Delta_{\text{plan}}$ 起，仅作用于 Core 内每个块 $l=1,\dots,L_{\text{core}}$ 的**归一化子层输入支路**：

$$u_{\text{attn}}^{(l)} = \operatorname{PreAttnNorm}^{(l)}(x^{(l-1)}) \odot (1 + \alpha_r) + \beta_r,\qquad x^{(l-\frac{1}{2})} = x^{(l-1)} + \operatorname{PostAttnNorm}^{(l)}\!\big(\operatorname{Attn}^{(l)}(u_{\text{attn}}^{(l)})\big)$$

$$u_{\text{mlp}}^{(l)} = \operatorname{PreMLPNorm}^{(l)}(x^{(l-\frac{1}{2})}) \odot (1 + \alpha_r) + \beta_r,\qquad x^{(l)} = x^{(l-\frac{1}{2})} + \operatorname{PostMLPNorm}^{(l)}\!\big(\operatorname{MoE}^{(l)}(u_{\text{mlp}}^{(l)};\,\dots)\big),\qquad z_r = x^{(L_{\text{core}})}$$

   - 性质：$\|u\|_{\text{RMS}} \le 1.5 \cdot 1.0 + 0.5 = 2.0$；残差主干 $x^{(0)} \to z_r$ 仅叠加 Peri-LN $\beta_{\text{DL}}$ 增量，完整保护正交锚点 $e$ 方向与模长。

3. **`InfiLoop` 双保险防懒惰旁路死锁（全 FP32）**：
   - **保险 1（硬锁 $D_0 \equiv 0$）**：严禁初始化 `D_0 = 1`；由 $D_0 = 0 \implies D_1 = e_1 > 0 \implies \gamma_1 \equiv 1.0, h_1 = z_1$，第 1 轮无条件必通（代码实现 $r=1$ 直接置 `gamma_1 = 1, D_1 = e_1`，消除 `+1e-6` 泄漏且保留 $s_1$ 经 $D_1$ 传给 $r \ge 2$ 的梯度）。由此对任意 $r \ge 2$ 满足平移不变性 $\gamma_r = \big(1 + \sum_{j=1}^{r-1}\beta^{r-j} e^{s_j - s_r}\big)^{-1}$，全局压低打分在数学上无法旁路循环。
   - **保险 2（Gemma-2 风格平滑软上限 + 零偏置打分器）**：

$$\tilde{s}_r = w_{\text{infi}}^\top \operatorname{AnchorRMSNorm}(z_r)\qquad \big(\text{强制 }\texttt{bias=False},\; w_{\text{infi}}|_{\text{Step-0}}=0,\; \text{归 }\texttt{adamw\_ctrl}\big)$$

$$s_r = S_{\max}\tanh\!\left(\frac{\tilde{s}_r}{S_{\max}}\right),\qquad S_{\max} = 2.0,\qquad e_r = \exp(s_r) \in (0.1353,\, 7.3891)$$

$$D_r = \beta D_{r-1} + e_r\ (\beta=0.9),\qquad \gamma_r = \frac{e_r}{D_r},\qquad h_r = h_{r-1} + \gamma_r(z_r - h_{r-1})$$

   - 相比硬 `clamp(-10,10)` 与 `S_max*tanh(raw)`，原点斜率保持 $1.0$、抗饱和线性区宽 $2\times$、全 FP32 下 $D_r \in [0.135, 73.89]$ 永不上下溢，且满足梯度不灭定理：$\frac{\partial \gamma_r}{\partial \tilde{s}_r} = \gamma_r(1-\gamma_r)\operatorname{sech}^2(\tilde{s}_r / S_{\max}) > 0\;\forall\,\tilde{s}_r \in \mathbb{R}$。
   - **$\gamma_r$ 精确上下界与稳态参考表（$S_{\max}=2.0,\ \beta=0.9$）**：

| 轮次 $r$ | $\gamma_r^{\min}$ *(全前步 $+2$, 本步 $-2$)* | $\gamma_r^{\text{init}}$ *(均态 $s_j \equiv c$)* | $\gamma_r^{\max}$ *(全前步 $-2$, 本步 $+2$)* |
| :---: | :---: | :---: | :---: |
| **$r=1$** | **`1.00000`** | **`1.00000`** | **`1.00000`** |
| **$r=2$** | `0.01994` | `0.52632` | `0.98378` |
| **$r=3$** | `0.01060` | `0.36900` | `0.96963` |
| **$r=4$** | `0.00745` | `0.29078` | `0.95724` |
| **$r=8 / 16 / \infty$** | `0.00389 / 0.00256 / 0.00203` | `0.17558 / 0.12274 / 0.10000` | `0.92081 / 0.88425 / 0.85849` |

4. **晚步 `STARS` 谱正则修正**：
   - 正交重注入算子 $P_e^\perp(h)+e$ 雅可比严格非扩张（$\|P_e^\perp\|_2 = 1$）；由于步进雅可比 $J_{\text{step},r} = \frac{\partial h_r}{\partial h_{r-1}} \approx (1-\gamma_r)I + \gamma_r J_{\text{core},r}$ 在稳态 $\gamma_\infty=0.10$ 时会对健康 $J_{\text{core}}$ 造成假性超限，晚步 `STARS` **必须施加在 Core 算子雅可比 $J_{\text{core},r} = \frac{\partial z_r}{\partial h_{r-1}}$ 上**：

$$\mathcal{L}_{\text{STARS}} = \max\!\big(0,\; \hat{\sigma}_{\max}(J_{\text{core},r}) - 0.92\big)^2$$

   - 由 Weyl 不等式自动保证对任意 $\gamma_r\in(0,1]$ 有 $\sigma_{\max}(J_{\text{step},r}) \le 1 - 0.08\,\gamma_r < 1$（Krasnoselskii-Mann 严格压缩收敛），前步近等距演进、解出后锁定稳定吸引子。

5. **KDA 影子步、MLA 原地槽与协议 ② 衔接**：
   - 思考中（$r < r_t^\star$）KDA 只读不可变 $S_{t-1}^\star$（`6.00 MiB` FP32 锁死 4060 Ti L2），停机（$r = r_t^\star$）原子 rank-1 提交；MLA 原地覆写当前槽位 `t_cur`，每 token 永远只占 **1 槽**；训练态逐轮序列 KDA/MLA 与推理态只读终态 $S_{t-1}^\star$ 之间的分布间隙由 **`§5.3`「协议 ② 两遍终态对齐」** 闭合。

### 3.3 自适应压缩与去噪注意力（`Loop-Zoom NSA-MLA` + 因子化 `4:1 GDLA` + 后训页对齐 `DMS`）
1. **两级潜金字塔（`B1=64`, `B2=512`）+ 2 语义槽 / 2 高通锚点槽**：把 $c_{kv}\in\mathbb{R}^{512}$ 分 4 个 128 维子空间——2 槽平滑压叙事，2 槽对块内残差 $\Delta c_i = c_{kv,i} - \bar{c}_{\text{blk}}$ 做**高通尖峰池化**防止数字/实体被均值淹没；Step-0 零初始化退化为均值池化。
2. **Pre-RoPE 3D TMRoPE 质心池化**：对 `L3/L11` 维护 `17 KiB` 环缓暂存旋转前 $\hat{k}_{r,i}$，块闭合时池化未旋转键与 3D 质心 $\bar{\mathbf{p}}_m$ 再施一次 `UnifiedTMRoPE3D`（保高频通道 100% 范数，杜绝直接平均旋转键导致 98.4% 抵消）。
3. **因子化 `4:1 GDLA` 潜空间减法去噪 + 单 $W_{UV}$ 三路 `softmax` 融合 + Core 专属 `MLA-Read-Gate`**：
   - 4 层 MLA 各增 4 个因子化共享噪声头 $Q_2$（`w_q2_nope + w_uk2`，统一缩放 $\text{scale}=1/\sqrt{d_h + d_r}$）；**`w_lambda` 温和冷启 `-2.0`**（$W_\lambda = 0$ 或 $\mathcal{N}(0, 0.02)$，$b_{\lambda,h} = -2.0 \implies \sigma(\lambda_h)|_{\text{Step-0}} \approx 11.92\%$，保留 88% 主信号且保证 $Q_2/W_\lambda$ 获非零梯度；整层归 `adamw_ctrl`）。
   - 三路分支（`cmp` 历史 L2 加 `Zero-Floor` 清长尾噪底、`slc` 选中 L1 原块、`win` 最近 512 因果窗）先在 512 维潜空间完成减法去噪与 `softmax` 凸组合门控 $g_h^b = \operatorname{softmax}_b(W_{\text{br},h}x + b_{\text{br}})$（冷启 C12 非对称偏置 `(+1.0, +0.5, -0.5)` $\to (0.556, 0.337, 0.124)$ 保方差），**仅调一次 $W_{UV}$** 再接外部乘法 `Post-SDPA Gate`：

$$o_{c,h}^b = \operatorname{SDPA}\!\big(q_{\text{abs},h}^{(1)}, C_{kv}^b\big) - \sigma(\lambda_h(x))\cdot\operatorname{SDPA}\!\big(q_{\text{abs},\lfloor h/4\rfloor}^{(2)}, C_{kv}^b\big),\qquad o_h = \sigma(g_h(x))\odot\Big(\sum_{b\in\{\text{cmp,slc,win}\}} g_h^b o_{c,h}^b\Big)W_{UV,h}$$

   - **Core 专属 `MLA-Read-Gate (+4,110 参)`**：仅挂在 **Core MLA 层**（`L7 / L11`，`50M` 为 `L7`），为 token+$\mathbf{u}_r$ 条件标量门 $g_{\text{read}}^{(l)} = \sigma\!\big(w_{\text{read}}^{(l)\top}[\operatorname{RMSNorm}(x);\mathbf{u}_r] + b_{\text{read}}^{(l)}\big)$（$w_{\text{read}}=0, b_{\text{read}}=+2.0 \to 0.881$，权重归 `adamw_ctrl`、偏置归 `adamw_nodcy`）；Prelude `L3` 与 Coda `L15` **不挂**，硬保 Coda `L15` $\ge$ Gear 1 逐字保真。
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

   - **独立消融开关边界**：`use_plan_slots` 作为独立开关；正式去留门禁定在 **`0.4B-Total @ 2B tok (32k)`**（`ΔBPB <= -0.004` 保留，否则永久剥离）；`50M` 代理默认关闭做纯净基线，亦可开启验证机制与 C3 零泄漏（仅 `+103k` 参）。
2. **双闭环元认知控制**：Prefill 末块挂 `<1M` 事前预算头输出 $\hat{\tau}_{\text{auto}}$ 与 4D 资源先验，与事中 `SV-Halt`（多步前瞻 VoC 标签）+ `~2M` 能量头 $\hat{E}_\psi$ 协同驱动 **4D 弹性算力面（潜深 $r$ × MoE 宽 $k\in[0,8]$ × 注意力变焦 Gear × CoT 长度 $L$）**。
3. **`O-Backtrack` 正交回滚 & 稀疏高熵潜搜索**：后训 `Latent-PRM` 校准 $\hat{E}_\psi$ 后解锁；连续 2 步能量反升或震荡 $\kappa_r<-0.5$ 时，Gram-Schmidt 正交入库坏方向、回滚 `InfiLoop` 至最优快照并把失败专家叠入 **`96 B` 不应期迹**确定性换轨（**0 字节 KV/KDA 回滚税**）；仅对 `10%–15%` 高熵分叉词触发 `M=2`（端侧日用）/ `M=4→2`（端侧深思 & 云端 `B=512` RLVR）潜分支 + 出口 Top-2 `1L KDA-MTP` 弱决胜（$\lambda_{\text{mtp}}\le 0.1$）。

### 3.5 原生 `63M` 全模态前端与 `1L KDA-MTP (D=1)`
- **视觉**：`41M VisionOmniStem`（0-`.item()` GPU 融合 `GOP-95%` + `TimeChat-Online` 块级差分 + `OmniZip` 听音剪画 + `VisionZip` 语义槽），密排 OCR/小字由零增参 `<vzoom>` 无损放大原片回查。
- **音频**：`22M AudioOmniStem`（`12.5 Hz / 80 ms`），**主干仅吃 `Mimi RVQ-1` 纯语义码本 + 韵律摘要**，`RVQ 2–8` 声学波形下放独立 `150M` 全双工 Talker（细微声学靠 `<azoom>` 按需全码本回查）。
- **世界模型与投机**：`18M Stem-EMA SIGReg JEPA`（`+0.35%` FLOPs，训练防 Stem 欠拟合 / 推理做 $e^{\text{world}}$ 物理惊奇触发器）；**`1L KDA-MTP (D=1, 预算 44M，8.3B d_ff=2560 实算 45.1M)` 强制采用 `1L KDA + Dense SwiGLU`**（**严禁套用 MoE 块**，否则 8.3B 暴涨 5× 至 `227.7M`），配 FP8 草稿头 + KDA 快照回放无损校验 + 遇 `targets[:, t] == BOS` 时严格清零跨文档 `out_h` 边界（或掩去该步 MTP 损）。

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
| **C15** | **6D $\mathbf{u}_r$ 回溯钩 + Core 专属 `MLA-Read-Gate`** | Step-0 预埋 `+512` 参 $b_{\text{bt}}$（$\log(\rho+10^{-4})$ 钳位 `[-6, +2]`）、暴露 `router_bias_ext` 与 `e_world`；`MLA-Read-Gate (+4,110 参)` 仅挂 Core MLA 层（`L7/L11`），初始 $w=0, b=+2.0$（$\sigma(+2.0)\approx 0.881$） |
| **C16** | **计划槽 $P_c$ 与事前预算头独立开关** | `use_plan_slots` 独立消融开关（默认正式门禁定在 `0.4B-Total @ 2B tok (32k)`；`50M` 默认关闭，可选开启验机制仅 `+103k` 参）；预留 Prefill 事前预算头接口 |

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

#### 5.2.1 优化器五组白/黑名单契约与全家族 CompleteP ($\alpha=1$) 超参缩放表
**彻底废除 `min(p.shape[-2:]) < 16` 等脆弱维度阈值**（该阈值在 `50M` 将 `film_net / plan_slots` 漏入 `NorMuon` 引爆 AdaLN 系数，在 `8.3B (H=16)` 更会将 `w_beta / w_lambda / 2D a_bias` 全部漏入 `NorMuon`），改按**模块类型与路径归属 + 装配期白名单硬断言**强制划分 5 组：

| 参数组 | 优化器 | LR 倍率（相对 $\eta_{\text{muon}}$） | Weight Decay | 精确归属规则（模块类型 / 路径） |
| :--- | :--- | :---: | :---: | :--- |
| **`muon_pc`** | `NorMuon + CWD` | `1.0` | `0.1` | 仅限 `prelude.*`、`coda.*`、`mtp_block.*`、`mtp_proj`（及未来 `Omni-In` 骨干 Linear）中 `ndim ∈ {2,3}` 且命中主干白名单的权重 |
| **`muon_core`** | `NorMuon + CWD` | `core_lr_scale` | `0.1` | 同上主干白名单，但路径属 `core.*` |
| **`adamw_embed`** | `C-AdamW` | `adamw_embed_scale` | `0.0` | `isinstance(m, nn.Embedding)` 或名称含 `wte / wpe / lm_head / embed`（`tie_embeddings=True` 自动去重） |
| **`adamw_ctrl`** | `C-AdamW + 轻 CWD` | `adamw_lr_scale` *(Core 子项可再×`core_lr_scale`)* | `0.01` | **2D 控制/门控/路由/计划黑名单**（严禁入 `NorMuon`）：`router`、`film_net`（整模块权重）、`plan_slots`（整 `PreludePlanSlots` 权重）、`infi_scorer`、`halt_head`、`energy_head`、`budget_head`、`w_beta`、`w_lambda`、`mla_read_gate` 线性权重、以及未来 `zoom_* / dms_* / pyramid_*` 控头 |
| **`adamw_nodcy`** | `C-AdamW` | `adamw_lr_scale` | `0.0` | **Norm / Bias / Conv / 0D-1D 黑名单**：所有 `AnchorRMSNorm / RMSNorm / LayerNorm`；所有 `*.bias` 及末段含 `bias`（显式捕获 1D/2D `a_bias`、`alpha_bias`、`mla_read_gate.bias`）；所有 `Conv` / `q_conv/k_conv/v_conv`；所有 `ndim < 2` 标量/向量参数（如 `lambda_plan`） |

- **`NorMuon` 强制白名单硬断言**（在 `build_optimizer` 末尾执行，凡落入 `muon_pc / muon_core` 的参数末段叶子名不在以下集合直接 `raise ValueError` 阻断启动）：
  - `MUON_ALLOWED_LEAVES = {"wq.weight", "wk.weight", "wv.weight", "wo.weight", "w_a1.weight", "w_a2.weight", "wg1.weight", "wg2.weight", "w_dkv.weight", "w_q_nope.weight", "w_uk.weight", "w_uv.weight", "w_q2_nope.weight", "w_uk2.weight", "w_q_rope.weight", "w_q2_rope.weight", "w_gate.weight", "w_s_gate.weight", "w_s_up.weight", "w_s_down.weight", "moe.w_gate", "moe.w_up", "moe.w_down", "mtp_proj.weight"}`
  - 未来新增 Dense SwiGLU / `Omni-In` 主干 Linear 权重须显式注册白名单叶名，严禁绕过断言；启动日志必须打印 5 组精确张量数与参数量清账（总和与 `§2.2` 唯一总参严格一致，杜绝任一控制参数漏入 `NorMuon`）。

- **全家族四档 CompleteP ($\alpha=1$) + WSD 实操超参缩放表**：以 `50M`（$d_0=256, N_{\text{eff},0}=24$）为基准，宽度倍率 $m_W=d/256$、深度倍率 $m_L=N_{\text{eff}}/24$；`NorMuon` 谱范数自动满足宽度不变性，`C-AdamW` 控制组遵循 CompleteP $\eta \propto m_W^{-1}$ 且 `adamw_eps` 严格按 $(m_W \cdot m_L)^{-1}$ 同步缩放：

| 超参维度 | `50M` 本地代理 (`4060 Ti 8GB`) | `0.4B-Total` 轻门禁 (`1×5090`) | `MoE-2B-A0.4B` 半宽同构 (`8×5090 / 1×H800`) | `8.3B-A1.3B` 主力 (`4×H800 SXM` / `8×5090`) |
| :--- | :---: | :---: | :---: | :---: |
| **骨干 / $d$ / $N_{\text{eff}}$ ($m_W, m_L$)** | `(4,4,4)` $d=256, N_{\text{eff}}=24$ (`1×, 1×`) | `(4,8,4)` $d=512, N_{\text{eff}}=40$ (`2×, 1.67×`) | `(4,8,4)` $d=1024, N_{\text{eff}}=40$ (`4×, 1.67×`) | `(4,8,4)` $d=2048, N_{\text{eff}}=40$ (`8×, 1.67×`) |
| **总参 / 单步活跃参 / 预算** | `51.67M` *(plan=ON: `51.78M`)* / `28.08M` / `200M–1B` tok | `405.4M` / `139.6M` / `2B–10B` tok | `2.145B` / `383.4M` / `10B` tok | `8.361B` / `~1.30B` / `50B` tok |
| **序列长 $T$ & 全局批 $B_{\text{tok}}$** | `T=1024`, `B=32k` | `T=4096` *(门禁含 `32k`)*, `B=128k–256k` | `T=4096`, `B=256k` | `S1: T=4096`, **`128k(2B)→256k(8B)→512k(40B)`**；`S2/S3: 16k→1M` |
| **单卡微批 & 梯度累积** | `micro=2` (`2k`), **`accum=16`** | `micro=4` (`16k`), `accum=8–16` | `micro=4` (`16k`), `accum=16/N_gpu` | 锁单卡 `B_tok=16k` (`4×4k` / `1×16k`)；`4×H800`: **`accum=2→4→8`**；`8×5090`: **`1→2→4`** |
| **$\eta_{\text{muon}}$ (`muon_pc`)** | `0.006 – 0.008` | `0.008` | `0.008 – 0.010` | `0.010 – 0.012`（`128k→512k` 温和跟批） |
| **`core_lr_scale`** | `0.50` ($1/\sqrt{R}$, $R=4$) | `0.50`（$R>4$ 取 $\min(0.5, 1/\sqrt{R_{\text{eff}}})$） | `0.50` | `0.50`（Hybrid 90/10 仍守 `0.50`） |
| **`adamw_lr_scale` (`ctrl/nodcy`)** | `0.10 – 0.125` (`0.8e-3 – 1.0e-3`) | `0.06 – 0.075` (`4.8e-4 – 6.0e-4`) | `0.035 – 0.04` (`3.0e-4 – 4.0e-4`) | `0.02 – 0.025` (`2.0e-4 – 3.0e-4`) |
| **`adamw_embed_scale`** | `0.125` (`1.0e-3`, **`tied`**) | `0.08 – 0.10` (`6.4e-4 – 8.0e-4`, untied) | `0.06 – 0.08` (`6.0e-4`, untied) | `0.03 – 0.04` (`3.0e-4 – 4.0e-4`, untied) |
| **`adamw_eps` (CompleteP 同步)** | **`1e-8`** | **`3e-9`** | **`2e-9`** | **`1e-9`** |
| **WSD 调度 + 退火 + 融合** | `Warmup 300` → `Stable 75%` → `1-sqrt 20%` (`η_min=0.01` 或 `0`) | `Warmup 500` → `Stable 70%` → `Mid 15% (0.5×)` → `1-sqrt 15%→0` | 同左 + `CPU-EMA(0.999)` | `S1 0–70% Stable` → `S2 70–85% 0.5×` → `S3 85–100% 1-sqrt→0` + `WSD-S` 断点 + 末 `5–8 ckpt Souping` |
| **梯度裁剪 & `router_bias_lr`** | `grad_clip=1.0`, **`bias_lr=0.002`**（sigmoid 偏置钳位 `[-2, 2]`） | `grad_clip=1.0`, **`bias_lr=0.001`** | `grad_clip=1.0`, **`bias_lr=0.001`** | `grad_clip=1.0`, **`bias_lr=0.001`**（**S3 末 10% 归 `0`** 冻结路由） |

### 5.3 五轴防崩盘解锁课程与纯客观 Omni-RLVR
1. **S1 (`4k`)**：仅开 `MoE (固定 k=4)` + `Loop (R=1→2→4→Hybrid 90/10，10% 重尾随机 TBPTT 70% k=2 / 30% k=4，90% 主体死守 Full BPTT)` + `Omni Stem (前 5% 高 LR 暖身)`；锁死 `Loop-Zoom` 稠密单路、`DTop-p` 关、`SV-Halt` 冻、`DMS` 关。
2. **S2/S3 (`16k→1M`)**：`T≥16k` 先锁 `Gear 2` 稳住 `Loop-Zoom` 路由自蒸馏，末 15% 解锁 4 档变焦 + **协议 ② 两遍终态对齐**。
3. **PT-0 / PT-1（轻量格式与工具 SFT）**：仅做最小化指令/对话/`<vzoom>/<azoom>` 工具与 1M 稀疏证据激活（防过训熵塌缩，守熵地板 $H \ge 0.35\text{ nats}$），解锁 **`DTop-p k∈[0,8]`** + `D-LoopOPD` 自蒸馏。*(注：若未来想额外刷榜单，可在此处低成本可选外挂 `200M Strict-1:1 Top-16 OPD`，默认原生路线关闭。)*
4. **PT-2（冻结校准与可选写压缩）**：`PT-2a` 冻结主干校准 `SV-Halt` + $\hat{E}_\psi$ + $\tau$ + 事前预算头 → `PT-2c` 可选 1.5k 步页对齐 `DMS`。
5. **PT-3（客观环境 Omni-RLVR）**：
   - 算法核心：**`RLTT-SAPO`**（Qwen 平滑软门控 $\tau_{\text{pos}}=1.0 < \tau_{\text{neg}}=1.05$ + `Dr.GRPO` 去 $\sigma$ 偏置 + `CISPO` 保分叉词梯度）+ **`R3-Full (Depth × Expert × Zoom × keep_mask)`** + **`GRESO + POPO`**（事前滤死题 + 优先级回放池）+ `CDB` 3 队列并发 Rollout（`B=256/512`，深步直读终态快照反传末 $k$ 步提速 `~2×`）；
   - **奖励与密度塑形**：纯客观验证（代码单测/数学符号验/视觉 `<box>` GIoU/音频 tIoU+WER+静音乱序反事实/1M 证据块 ID），采用 **“仅正解组内相对信息密度奖励”** + `CODI` 潜思自蒸馏（绝不对错题扣长度分！）；`PT-3a` 先冻停机门冲纯能力，`PT-3b` 最后解锁 4D 联合策略梯度与 `O-Backtrack`。

### 5.4 训练期结构健康探针与异常熔断机制

#### 5.4.1 三层低开销探测架构（彻底杜绝上千步后人工拆包才发现结构死锁）
1. **Tier-1（步级零同步 GPU 累计 → 每 `log_every` 步读出，额外开销 `< 0.1%`）**：
   - `grad_norm`（直接记录 `clip_grad_norm_` 返回值，零额外算力）、`mla_max_logit_peak`（GPU 标量 max 缓冲，覆盖 $Q_1$ 与 $Q_2$）、`muon_clip_triggers`（GPU 计数缓冲）、`moe_counts` 窗口快照、`vram_alloc_gib / vram_res_gib`（纯分配器查询零同步）、滑动 50 步 `loss_std` 与 $\lvert\Delta\text{loss}\rvert > 0.5$ 占比。
2. **Tier-2（评估期结构探针 → 首次固定在 `step = warmup_steps`，之后每 `eval_every` 步在 1–2 个固定验证批上 `no_grad` 执行）**：
   - 写入 `metrics.jsonl` 事件 `{"event": "health", "step": ..., ...}` 与 `stdout.log` 摘要行 `[health]`；
   - 含轻量对比项：在 2 条验证样本上加测 `bpb(R=1)` vs `bpb(R=4)`，核验循环深度净收益 $\Delta\text{bpb} = \text{bpb}_{R=1} - \text{bpb}_{R=4}$。
3. **Tier-3（自动熔断早停器）**：
   - **`CRITICAL`（单次触发立即熔断）**：写 `health_abort` 事件 → 原子落盘 `step_XXXXXX_abort.pt` 供事后解剖 → 非零退出码、`exit` 记 `reason="health_abort"`；
   - **`REDLINE`（`step >= warmup_steps` 后连续 2 次探针越线即熔断）**：防单批随机抖动误杀，确保最迟在 400–800 步内自动止损。

#### 5.4.2 探针字段、正常健康区间与红线熔断阈值总表

| 探针指标（JSON 字段名） | 定义与采样位置 | 正常健康区间 | 黄线告警 | 红线熔断线（自动停跑） |
| :--- | :--- | :---: | :---: | :--- |
| **`film_scale_abs_mean` / `_max`** | 有界零初 AdaLN 生效 $\lvert\alpha_r\rvert$ 均值/峰值 | 均值 `0.01–0.25`；峰值 `< 0.45` | 均值 `> 0.32` 或峰值 `> 0.47` | **`CRITICAL`: `max > 1.0`**；有界 `0.5·tanh` 下 **`REDLINE`: `mean > 0.40` 或 $\text{sat\_frac}(\lvert\text{raw}\rvert > 3) > 30\%$** |
| **`film_shift_abs_mean` / `_max`** | 有界零初 AdaLN 生效 $\lvert\beta_r\rvert$ 均值/峰值 | 均值 `0.01–0.25`；峰值 `< 0.45` | 均值 `> 0.32` | **`CRITICAL`: `max > 2.0`**；有界下 **`REDLINE`: `mean > 0.40`** |
| **`infi_gamma_r`** (`[g1..gR]`) | `InfiLoop` 各轮平均 $\gamma_r$（$D_0 \equiv 0, \beta=0.9$） | `g1≡1.0`；`g2: 0.25–0.70`；`g3: 0.18–0.55`；`g4: 0.12–0.45` | 任一 `g_{r≥2} < 0.08` 或 $\lvert s_r\rvert$ 均值 `> 1.7` | **`CRITICAL`: `g1 < 0.999`**；**`REDLINE`: `mean(g_{2..R}) < 0.05` 或任一 `g_{r≥2} < 0.03`** |
| **`core_rel_diff`** | $\lVert h_{\text{core\_final}} - h_{\text{loop1}}\rVert_2 / (\lVert h_{\text{loop1}}\rVert_2 + 10^{-6})$ | **`0.10 – 1.20`**（稳态 `0.15–0.60`）；且 `rel_diff(e→h1) ≥ 0.10` | `< 0.06` 或 `> 2.0` | **`CRITICAL`: `< 0.015` 或 `> 3.0`**；**`REDLINE`: `< 0.03`**（Core 循环死锁！） |
| **`loop_depth_delta_bpb`** | `bpb(R=1) - bpb(R=4)`（25% 进度后核验） | `> +0.005`（深度净降损） | `<= 0.0`（超过 30% 进度仍无增益） | 仅告警/供门禁否决，不强制早停 |
| **`moe_core_active_ratio`** | Core 各层/各 Phase 活跃专家占比（`cnt > 0` 于 `≥32k` tok 窗） | **`85% – 100%`**（有效负载熵 $H/\log N_r \ge 0.85$） | 任一层 `< 80%` 或 `max_load > 4.0×` | **`REDLINE`: 任一 Core 层 `< 70%`**（或任一 PC 层 `< 80%`）；`max_load > 10×` |
| **`moe_bias_abs_max`** | Prelude/Coda 与 Core 各层 $\max \lvert b_i^{(p)}\rvert$ | `< 0.50`（`sigmoid+bias`，钳位 `[-2, 2]`） | `> 1.20` | **`REDLINE`: `>= 0.95 * B_max`（`1.90`）且同步 `active_ratio < 80%`** |
| **`moe_core_loop_jaccard`** | 相邻循环 $r \leftrightarrow r+1$ 同 token Top-k 专家 Jaccard | **`< 40%`**（收敛后） | `> 55%`（超过 30% 进度） | 告警提示排查 `delta_h_norm` 路由退化 |
| **`mla_max_logit_peak`** / **`muon_clip_rate`** | 全 MLA 层（含 $Q_1$ 与共享噪声头 $Q_2$）最大 pre-softmax logit & 触发率 | `max_logit ∈ [15, 75]`；`clip_rate < 5%` | `max_logit > 90` 或 `clip_rate > 10%` | **`CRITICAL`: `max_logit > 200`**；**`REDLINE`: 100 步窗内 `clip_rate > 20%`** |
| **`gdla_lambda_mean`** / **`plan_lambda_abs`** | $\text{mean}(\sigma(w_\lambda))$（冷启 `-2.0 → 0.119`） / $\lvert\tanh(\lambda_{\text{plan}})\rvert$ | $\lambda \in [0.05, 0.55]$；`plan` 平滑抬升 | $\lambda > 0.75$（噪声支路过强） | **`REDLINE`: $\lambda > 0.88$** |
| **`grad_norm`** / **`loss_std_50`** | 预裁剪 L2 梯度范数 / 50 步训练损标准差 | `grad ∈ [0.2, 3.0]`；`loss_std < 0.35`（$\lvert\Delta\text{loss}\rvert>0.5$ 率 `< 2%`） | `grad > 5.0`；`loss_std > 0.50` | **`CRITICAL`: `NaN/Inf`**；**`REDLINE`: `grad > 15` 连续 5 窗**；`loss_std > 0.80` 判数据混排故障 |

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

### 6.3 仓库代码修复、全栈内核加速落地与 50M Round-1 实训验真

#### 第 1 批已知旧代码 Bug（✅ 已全部修复并通过 271 项回归测试）
1. ~~[`src/optim.py`](../src/optim.py#L23-L38)~~：**已修复** — 改为按 `nn.Embedding` 实例 + `embed/lm_head/wte/wpe` 匹配，词嵌入彻底归入无衰减嵌入组；
2. ~~[`src/bpe.py`](../src/bpe.py#L29-L38)~~：**已修复** — 正则改为独立单数字 `r"|\d"`（旧词表加载自动沿用各自保存的 `pattern` 零破坏），并顺手修正 `vocab_size <= 65536` 的 uint16 边界；
3. ~~[`src/checkpoint.py`](../src/checkpoint.py#L110)~~：**已修复** — 统一 `map_location="cpu"` 载入并在 `load_state_dict` 后立即释放临时字典，消除 GPU 双份峰值 OOM。

#### 第 2 批代码修复清单（✅ 已全量合入并经 `loop-omni-50m-20261215-161533` 6,400 步实训验真）
1. **[`src/optim.py`](../src/optim.py)**（✅ 已合入并验真）：彻底废除 `min(p.shape[-2:]) < 16` 阈值，落位 `§5.2.1` 五组参数归属规则与 `MUON_ALLOWED_LEAVES` 硬断言（含 `"w_q2_nope.weight", "w_uk2.weight"`）、CompleteP `adamw_eps` 同步缩放及启动 5 组精确清账日志；
2. **[`src/loop_omni.py`](../src/loop_omni.py)**（✅ 已合入并验真）：
   - 落位 `§3.2` 有界零初 AdaLN（末层零初 `c_film=0.5·tanh`，块内归一化支路注入）、`InfiLoop` 双保险（硬锁 $D_0 \equiv 0$、`2.0·tanh(raw/2.0)`、`bias=False`）、以及 Prelude 出口强制 `prelude_norm`；
   - 落位 `§3.1 / §3.3` MLA 移除 post-$W_Q$ Norm + 因子化 `w_q2_nope / w_uk2` + `scale = 1/sqrt(d_h + d_r)` + `w_lambda` 偏置 `-2.0` + `MuonClip` 同步覆盖 $Q_1/Q_2$（绝不动共享 `w_dkv`）+ `(4,8,4)` `L3/L11 RoPE, L7/L15 NoPE` + Core 专属 `MLA-Read-Gate`；
   - 落位 `§3.1` KDA 多尺度 1D `a_bias` + FP32 `L2-norm` + `dwconv` 无 `unfold` C3 掩码；`IsoExp MoE` 严格 `sigmoid(logits)` 加偏置 + 零均值 `[-2.0, +2.0]` 钳位 + 真物理 3-Phase + `50M` `router_bias_lr=0.002` / `0.4B·8.3B` `0.001`；
   - 落位 `§3.4 / §3.5` `PreludePlanSlots` 四步零泄漏 C3 隔离 + 瓶颈分解（`use_plan_slots` 开关）；`1L KDA-MTP` 改为 Dense SwiGLU + `BOS` 边界掩码；MLA 文档块对角因果掩码；
   - 落位 `§6.4` 消除 `post_step()`（`apply_muon_clip` / `update_bias`）隐藏的 23 次每步 `.item()` 同步，并暴露 `§5.4` 结构健康探针统计；
3. **[`scripts/prepare_50m_mix.py`](../scripts/prepare_50m_mix.py)**（✅ 已合入并验真）：落位 `§5.1.1` 文件级 Schema 预检、机械去污、`split_long_doc_natural` 自然切块、256 槽蓄水池 + 文档级实时缺口加权交错、`mix_manifest.json` 五道强制校验门禁（已产出 `268.4M` tokens 四域均衡分片）；
4. **[`src/train.py`](../src/train.py)**（✅ 已合入并验真）：落位 `§5.1.1` `gate_passed` 启动拦截、`§5.4` 三层健康探针与自动熔断落盘（`step_XXXXXX_abort.pt`）、`§6.4` 本地 WDDM 显存防线（`set_per_process_memory_fraction(0.75)` **仅限独立 `src.train` 进程初始化启用**；`do_eval / do_sample / save_step` 返回前自动 `empty_cache()`）及启动期 `get_kda_kernel_info` 自检写入 `env.json`。

#### 第 3 批已落地全栈内核与运行时加速（✅ 已合入并通过全库单测与真卡续训验收）
1. **[`src/fused_ops_nvrtc.py`](../src/fused_ops_nvrtc.py)**（✅ 已落地）：零第三方依赖 NVRTC CUDA C++ 核心融合算子（分块 cuBLAS + 在线 Softmax CE `fused_cross_entropy_linear`、k=4 因果深度卷积+SiLU `fused_causal_dwconv_k4_silu`、可带 AdaLN 调制的 `fused_anchor_rmsnorm`，全核 `0B` local spill）；
2. **[`src/moe_nvrtc.py`](../src/moe_nvrtc.py)**（✅ 已落地）：零同步 `expert_counts_and_offsets`（`scatter_add_ + cumsum` 彻底消除 `torch.bincount` DtoH 同步）、PTX 内联 TensorCore `mma.sync.aligned.m16n8k16` Grouped BF16 GEMM（`[E, out, in]` 原生布局直读 FP32 主权重，正确处理 `M_e=0` 空专家与奇数边界）与融合 SwiGLU（全核 `0B` spill）；
3. **[`src/kda_nvrtc.py`](../src/kda_nvrtc.py)**（v2 升级 ✅ 已落地）：`float2` 合并载入 SMEM、`__launch_bounds__(32)` 与可配 `CKPT_STEP=8/16`（`D=64, CKPT_STEP=8` 在 `sm_89` 仅 22,784 B SMEM 实现 `4 blks/SM` 单波跑满，全核 `0B` spill）；
4. **[`src/optim.py`](../src/optim.py)**（✅ 已落地）：同形 2D/3D 权重打包为 `[N, m, n]` 走批量 `torch.bmm` 5 步 Polar Express + `_foreach` CWD，`adamw_embed/nodcy` 零衰减组在 CUDA 走 `_fused_adamw_`；
5. **[`src/dataloader.py`](../src/dataloader.py) & [`src/checkpoint.py`](../src/checkpoint.py)**（✅ 已落地）：`AsyncCudaPrefetcher`（双缓冲 pinned CPU→GPU 异步预取且 `TokenStream` 游标严格对齐已消费批）与 `_EXEC_EQUIV_FIELDS`（`batch_tokens`/`rows_per_batch`/`sequence_len` 不变时放行续训切换微批与 `grad_checkpoint`）；
6. **[`src/train.py`](../src/train.py) & [`src/loop_omni.py`](../src/loop_omni.py)**（✅ 已落地）：WDDM 安全微步 `torch.cuda.CUDAGraph`（`_CudaGraphMicroStep` 侧流预热、紧缩 `p.grad` 消碎片、`thread_local` 捕获、同流共享 `MemPool` 给优化器、评估/探针/采样前释放并在下步即时重捕）、MLA `CUDNN_ATTENTION`（`k.size(-2) > 1`）与单次文档因果掩码复用，新增 `--micro-batch-size` / `--grad-checkpoint` / `--no-grad-checkpoint` / `--no-cuda-graph`（并把 `DEFAULT_LOOP_OMNI_PARAMS` 抽离至纯 Python [`src/config.py`](../src/config.py) 供控制台零 `torch` 复用）。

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

  - **外推轻微回弹根因定位**：Round-1 全程固定训练深度 `R=4` 且 `stars_weight=0`，导致 Core `MLA-Read-Gate` 在第 1–3 轮仅保持约 `~0.05`、到第 4 轮才抬升至 `0.19`，而在未见过的 `R=5..8` 轮继续漂移至 `0.36 → 0.49` 引发轻微过冲（为后续随机循环深度与晚步 `STARS` 谱正则门禁提供了精确基线）。

#### 50M Round-2 (`configs/loop-omni-50m-extrap.json`) 几何外推 + 无阈值 VoI + 全深度完整反向就绪与真机冒烟验真（待跑正式 6,400 步全训）
- **定稿设计（无平均轮数锁死 · 纯边缘收益 VoI · 全深度完整反向）**：[`configs/loop-omni-50m-extrap.json`](../configs/loop-omni-50m-extrap.json) 完整沿用 Round-1 模型规模、四域均衡分片、`209,715,200 tokens` 预算、`seed=0` 与 `micro_batch_size=8 + grad_checkpoint=true`，启用三项协同机制：① **峰值=1 无记忆几何递减陪练分布**（`loop_train_min=1, loop_train_max=16, loop_train_decay=0.78, E[R]=4.24`，`R=9..16` 深尾占 `12.1%`，严格时间齐次）；② **全深度 `R ∈ [1, 16]` 100% 完整精确反向 + 晚步 `STARS=0.01`**（实测停用深尾 `bptt_steps=8` 截断可避免 `Prelude` 梯度坍缩 79×、`Core` 跌 3.6×，改以非嵌套 Core 前/后壳分段重计算 + 重算期 `record_stats` 屏蔽消双倍计数 + 深尾 `R > 8` 复用共享 `MemPool` 控制显存，`bptt_steps` 仅保留作超深可选安全阀默认关闭；`STARS` 作用于 `r >= 2`、`threshold=0.92`）；③ **无阈值 VoI 元认知决策头监督**（`voi_weight=0.1`，[`src/loop_omni.py`](../src/loop_omni.py) `compute_voi_loss` 以 `no_grad` 主干产出 `h_{R-1}` 与 $\Delta L_t = L_{R-1,t} - L_{R,t}$，仅对 `energy_head` / `halt_head` 反向，预测连续收益与 $P(\Delta L_t \le 0)$）。
- **多 `R` 共享池 `CUDAGraph` 与全链配套**：[`src/train.py`](../src/train.py) `_CudaGraphMicroStep` 对热门深度 `R <= 8` 共享同一 `MemPool` 按需捕获/复放（仅首次捕获锁死预紧缩 `p.grad`），低频深尾 `R > 8` 在 `capture_stream` 上复用同一 `self.pool` 跑完整反向 eager（避免默认池双份激活显存而不另建图、不破坏旧图指针）；Tier-2 健康探针同步记录 `loop_extrap_delta_bpb`、`stars_ratio_mean/max` 与 `voi_halt_acc`/`voi_gain_corr`；[`src/config.py`](../src/config.py) 扩展至 38 项纯 Python 白名单、[`src/checkpoint.py`](../src/checkpoint.py) 内存补齐缺失默认兼容旧快照（实测 `step_006400.pt` 对 [`configs/loop-omni-50m.json`](../configs/loop-omni-50m.json) `assert_matches == []`）、[`webui/train-drawer.js`](../webui/train-drawer.js) 同步 38 项结构化与 JSON 表单。
- **极限压测与 8 步真机 GPU 冒烟实测（`RTX 4060 Ti 8GB`，`B=8, T=1024, accum=4`，验后已清临时目录）**：全捕获 `R=1..8` 后叠跑 `R=16 accum=4` 完整反向耗时 `6.663s`、峰值仅 `pk_alloc=1.930 / pk_res=2.566 GiB`（回切 `R=4` 复放 `16,749 → 16,674 tok/s` 零掉速）；8 步冒烟（`--max-steps 8`）全核 `sm=sm_89 bin=cubin ckpt_step=8 fwd_spill=0B bwd_spill=0B red_spill=0B`（`bwd_smem=22784B, 4blks/SM`）；同池成功捕获并复放 `loop_steps=1/3/4/5` 且第 7 步深尾 `R>8` 同池完整反向后无回退；全流程峰值 `vram_res_gib=2.590 GiB`（`vram_alloc_gib=0.688 GiB`）；8 步 `loss 11.1376 → 11.1266`、热身后（step 3–8）吞吐 **`8,148–34,026 tok/s`**（步均值 `18,857 tok/s`，含构图开销总计 `15,320 tok/s`）；step 8 `[eval] val_bpb=3.9788`、`[health] status=ok`、`stars_r=1.184/1.758`、`extrap_dbpb=+0.0002`、`voi_acc=0.496`、`voi_corr=+0.013`、`moe_window_tokens=1,146,880`（精确 1:1 计次，待跑正式 6,400 步全训）。

### 6.4 本地 `RTX 4060 Ti 8GB` WDDM 显存安全区、无同步 `grouped_mm` 与 NVRTC `.cubin` 运维细则

#### 6.4.1 WDDM 显存安全区与隐性换页防线
- **实测根因**：本机 `RTX 4060 Ti 8GB` 在 Windows WDDM 下净可用独占显存 `6.91 GiB`。当 `eval + ckpt + sample` 将 PyTorch Caching Allocator 的 `reserved` 推高至 `~6.05 GiB` 且未回收时，WDDM 会静默换页至主机共享内存（PCIe 带宽仅显存 1/20），导致吞吐从 `6,273 tok/s` 无报错腰斩至 `3,540 tok/s`。
- **三级显存红线与强制工程护栏**：
  - **绿区（常态目标）**：`memory_reserved() <= 5.0 GiB`（为 WDDM 桌面与临时峰值留足 `~1.9 GiB` 硬缓冲）；
  - **黄区告警**：`5.0 – 5.5 GiB` → `metrics.jsonl` 标 `vram_warn=True`，并在 `do_eval / do_sample / save_step` 返回前自动触发 `torch.cuda.empty_cache()` 回收临时峰值碎片；
  - **换页红线**：`reserved > 5.5 GiB`（或吞吐相对前 100 步中位数骤降 `> 30%` 且 `reserved > 5.2 GiB`）→ 输出 `[WDDM-PAGING-RISK]` 并强制清理缓存/提示降档。
- **Windows WDDM 专属环境硬约束**：
  - **仅限独立 `src.train` 进程初始化阶段启用 `torch.cuda.set_per_process_memory_fraction(0.75)`**（硬封顶 `6.0 GiB`，宁可暴露真实 OOM 绝不静默换页慢跑；严禁在通用模型模块导入期全局调用，避免干扰 `pytest` 共享进程）；
  - 分配器配置采用 **`PYTORCH_CUDA_ALLOC_CONF=max_split_size_mb:128,garbage_collection_threshold:0.8`**（**严禁**照搬 Linux 的 `expandable_segments:True`，Windows WDDM 不支持）；
  - `evaluate_bpb` 坚持单行前向（绝不物化整批 `[B, T, 65536]` logits）；检查点加载/保存严守 `map_location="cpu"` 与逐张量 `.cpu()`。

#### 6.4.2 50M 微批与 `grad_checkpoint` 显存甜点决策矩阵（NVRTC + WDDM `CUDAGraph` 实测）
- **50M 精确显存账**：静态基座约 **`~1.05 GiB`**（FP32 权重 `208 MB` + 梯度 `208 MB` + `NorMuon/C-AdamW` 状态 `278 MB` [省去骨干二阶矩 `~139 MB`] + CUDA 上下文/workspace `~350 MB`）；结合 NVRTC 融合算子与共享 `MemPool` `CUDAGraph` 后，`micro=8 + grad_checkpoint=true` 仅占 **`2.30 GiB`**（`peak_alloc 1.61 GiB`），彻底免疫日常桌面显存波动。

| 本地实验场景 | 推荐配置 | 全程 `max_reserved` | 稳态吞吐预期 | `grad_checkpoint` 取舍 |
| :--- | :--- | :---: | :---: | :--- |
| **`50M` 默认抗换页甜点（[`configs/loop-omni-50m.json`](../configs/loop-omni-50m.json)）** | **`micro=8, accum=4, ckpt=8, CG`** | **`~2.30 GiB`** *(免疫桌面波动)* | **`16,500–18,500 tok/s`** | **`True`（默认甜点：零换页风险 + 3.1× 提速）** |
| **`50M` 极限吞吐档（空桌面独享显存）** | `micro=4, accum=8, ckpt=8, CG` | `~4.54 GiB` *(稳守 ≤5.0G)* | `~20,287 tok/s` | `False`（`--micro-batch-size 4 --no-grad-checkpoint`） |
| **`50M` 原配置直续训兼容档** | `micro=2, accum=16, ckpt=16, CG` | `~2.90 GiB` | `~15,200–17,100 tok/s` | `False`（零改旧配置一键享 ~3× 提速） |
| **`50M` 长上下文 / 深循环（`T=2048–4096` 或 `R=8`）** | `micro=1–2, accum=16–32` | `~2.6–4.2 GiB` | 稳态无换页 | **`True`**（必开，优先仅重算 `Core`） |
| **`150M` `AutoScale` 代理（`d=512, T=1024`）** | `micro=1–2, accum=16–32` | `~4.1 / 4.9 GiB` | 稳态无换页 | **`True`（必开，优先仅重算 `Core`）** |
| **`50M` 错配（`micro>=4, no AC, 无 CG/NVRTC`）** | **严禁** | `> 6.5 GiB` | 必触发 WDDM 换页/OOM | — |

#### 6.4.3 零同步 NVRTC TensorCore MoE 核、核心融合算子与 KDA `.cubin` 运维细则
1. **全链路零 `.item()` 同步与零同步 NVRTC TensorCore MoE（[`src/moe_nvrtc.py`](../src/moe_nvrtc.py) & [`src/fused_ops_nvrtc.py`](../src/fused_ops_nvrtc.py)）**：
   - **MoE CUDA BF16 改走零同步 NVRTC TensorCore `mma.sync` 核（[`src/moe_nvrtc.py`](../src/moe_nvrtc.py)）**：`expert_counts_and_offsets` 使用 `scatter_add_ + cumsum` 彻底取代 `torch.bincount`（消除每层 DtoH 同步）；前/反向采用 PTX 内联 `mma.sync.aligned.m16n8k16` Grouped BF16 GEMM（直接消费原生 `[E, out, in]` FP32 主权重，无需重排转置，兼容 `M_e=0` 空专家与任意非 16 对齐行块）配合融合 SwiGLU 核（`fused_swiglu` / `grouped_swiglu_nvrtc`）；
   - **Core 核心算子全量 NVRTC 融合（[`src/fused_ops_nvrtc.py`](../src/fused_ops_nvrtc.py)）**：`fused_cross_entropy_linear`（分块 GEMM + 原地在线 Softmax CE）、`fused_causal_dwconv_k4_silu`（C3 掩码寄存器滑窗）与 `fused_anchor_rmsnorm`（支持可选 AdaLN 融合），50M 全微步前/反向实现 `DtoH = 0`；
   - **消除 `post_step()` 隐藏的 23 次每步同步**：`MLAAttention.apply_muon_clip` 废除 `if not bool(over.any().item()):`，改无分支 GPU 原地缩放 + GPU 计数累加器（仅在 `log_every` 读出）；`IsoExpMoE.update_bias` 废除 `if float(tot.item()) > 0.0:`，改纯张量 `active = (tot > 0).to(cnt.dtype)` 无分支偏置更新。
2. **NVRTC KDA 原生 `.cubin` 缓存与零溢出硬门禁（[`src/kda_nvrtc.py`](../src/kda_nvrtc.py)）**：
   - **启动强制自检并写入 `env.json`**：调用 `get_kda_kernel_info(head_dim)`，硬验收：
     - `bin_kind == "cubin"`（确认原生 SASS：`4060 Ti` 为 `sm_89`，`H800` 为 `sm_90`，`5090/6000D` 为 `sm_120`，杜绝静默降级 `.ptx` JIT）；
     - **`fwd_local_spill_bytes == 0` 且 `bwd_local_spill_bytes == 0`**（全栈 `kda_nvrtc` / `moe_nvrtc` / `fused_ops_nvrtc` 均强制零局部内存溢出）；
     - `bwd_shared_bytes <= 49,152`（48 KiB 静态 SMEM 上限，v2 核支持 `float2` 合并载入与可配分块 `CKPT_STEP=8/16`：`D=64, CKPT_STEP=8` 在 `sm_89` 仅 22,784 B SMEM 实现 `4 blks/SM` 单波跑满；`CKPT_STEP=16` 为 45,568 B / `2 blks/SM`；`D=128, CKPT_STEP=8` 为 45,312 B / `2 blks/SM`，全系列零溢出）；
   - **缓存与全库回归运维**：建议持久化配置 `NVRTC_CACHE_DIR`（避免 Windows `%TEMP%` 清理触发冷编）；SHA-256 键绑定 `nvrtc_version + torch.version.cuda + sm + flags + source` + `*.{pid}.tmp` 原子替换；`NVRTC_DISABLE_CACHE=1` 仅限核单测调试禁用；双路径（NVRTC vs Eager FP32）前/反向最大误差回归红线 `< 1e-4`。当前全库回归实测 **`607 passed`**（30 个 `test/test_*.py`，`142.18s`，0 失败 / 0 跳过，覆盖上述全部 NVRTC 核、WDDM 多 `R` 共享池 `CUDAGraph`、Loop-Omni 架构与无阈值 VoI 决策、数据门禁与控制台后端）。

---

## 七、坚决否决清单（反缝合怪永久防火墙）

- **架构类**：双套大网 `HRM` / 整稿 `TRM` / PrefixLM `HRM-Text`；拆散 8 层 Core 做宏算子路由或 `2×4L` 切换（`JSR>1` 爆炸 + `4× H800` 反慢 `+22%`）；逐 token 跳层 / 非因果 `MoD`；闭环 Core 串行慢规划器（`+1,673%`）；在主残差流 $h_r$ 插硬 VQ 或极窄低秩瓶（破坏叠加 BFS）；对未归一化残差主干直接做无界 FiLM 乘加；`InfiLoop` 初始化 $D_0=1$ 或硬 `clamp` 打分；对 `STARS` 施加步进雅可比 $J_{\text{step}}$ 而非 $J_{\text{core}}$；按头驱逐 `DMC/DuoAttention/Ada-KV`（MLA 共享 $c_{kv}$ 省 0 字节）；把 `Titans/Infini/MTLA` 叠在 MLA 上；`H-Net/BLT` 字节分块；步索引 $\phi(r)$；任何 post-$W_{UK}$ Norm 或 post-$W_Q$ Norm（破坏 `MuonClip` 缩放）；向无界 raw `logits` 加 MoE 偏置或偷窥总步数 $R$ 做 3-Phase；`1L KDA-MTP` 复用 MoE 块；`MTP >= 2`。
- **训练与系统类**：预训期 `RPT`（`55×–546×` 算力）；预训期不可逆写驱逐；主体步截断 `TBPTT` 或 `k=1` JFB；裸 `GRPO/DAPO` 跑 MoE-Loop；无条件线性 CoT 长度惩罚；预训期 `NVFP4/1.58-bit`；全网手写 Tier-C Mega-Kernel；端侧 8GB 跑 `M=8` 潜分支；优化器脆弱维度阈值分组（如 `min(shape) < 16`）；桶级大块顺序写数据或不切块超长文档直接入训；Windows WDDM 下开启 `expandable_segments:True` 或跳过显存红线放任静默换页。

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
