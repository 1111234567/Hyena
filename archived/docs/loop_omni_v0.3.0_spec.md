> **[只读历史归档]** 本文件完整保留历史正文零修改；现行五层文档总导航请见 [`docs/README.md`](../../docs/README.md) · 纯净设计主文档 [`docs/design.md`](../../docs/design.md) · 实验总地图 [`docs/experiments.md`](../../docs/experiments.md)。

# Loop-Omni v0.3.0（199M 全原生全模态 · 全链路自适应基座）正式设计规格书

> **[已归档]** 本文档为已完成 20B 预训收官（`step 40,690`, `val_bpb = 0.8921`）的前代 `v0.3.0` 架构历史归档，不再随主线演进；现行主线规格书请见 [`../../docs/loop_omni_v0.4.0_spec.md`](../../docs/loop_omni_v0.4.0_spec.md)。

> **文档状态**：**原生逐词自适应原始-对偶双统一预算定版（零补丁/零精度损失重构完成，待验证后 Step 0 重训）** —— 本文档锁死下一代 **Loop-Omni `v0.3.0`**（`198.98M` 全原生全模态基座 + `LoopGate(h^(r), Δh^(r))` 原生逐词自适应深度 `R_t ∈ {0, 1, ..., 8}` + 原始-对偶拉格朗日双统一影子价 `lambda_loop / lambda_slot` + `L1` 滑窗 3D 交错 MRoPE 帧内双向 + `L5 / L7` 纯 NoPE 每头弹性压槽全 MHA-8 + `L5` 单次压缩槽表 + `r>=2` 整轮重算 + 全层共享 MQA 原文缓存与每查询因果展开）的完整数学方程、参数账本、NVRTC 内核流水线与分期验证规范。  
> **与现网基线的关系**：现网已完成代码落地与 1.5B 验证的基线仍是 **`Loop-Omni v0.2.1`**（见 [`../src/loop_omni.py`](../../src/legacy/loop_omni.py) 与 [`../model-training.md`](../model-training.md)）；历史 `50M (v0.1.0–v0.2.1)` 实测与 `8.3B-A1.3B` 早期 MLA 规划档案保留于 [`loop_omni_infinity_master_spec.md`](loop_omni_infinity_master_spec.md)。

---

## 一、顶层定位、全链路自适应哲学与 `v0.2.1 → v0.3.0` 演进

### 1.1 一句话核心定位
`Loop-Omni v0.3.0` 不再依靠任何静态固定块大小（如 `4/64/128/512` 固定分块）、跨头强行共享的 GQA/MLA 降维妥协，或手工多模态剪枝规则（`GOP-95% / TimeChat / OmniZip / VisionZip`），而是把**全链路四级计算全部做成“由信息密度原生自适应驱动”**，从预训练第 0 步原生长进权重里并直通 `1M` 上下文：

1. **输入层极轻原生多模态前端 + 离线鲁棒事件预处理**：视觉采用 4 层 `3×3` `ConvStem`（原生动态 `16×16` 网格，按需对齐 16 的倍数且不强制 224 缩放模糊），音频采用 `12.5 Hz`（`80ms`）1D 卷积流；高帧率视频去冗余降级为**离线数据预处理**的鲁棒抗抖帧差门，模型主体专注序列建模本身；
2. **`2L Prelude → LoopGate(h^(r), Δh^(r))` 原生逐词自适应深度（`R_t ∈ {0, 1, ..., 8}`）**：经 `L0 (KDA+)` + `L1 (4096 滑窗 3D 交错 MRoPE + 帧内全双向)` 提取规范化锚点 $e_t$ 并写入**全层共享 MQA 原文缓存 `k_raw, v_raw`**；随后每圈由统一因果门 `LoopGate` 按 `(h^(r), Δh^(r))` 以 STE 真连续方式逐词决定是否继续晋级——`R_t = 0` 仅**不出 query、不过 Core/Coda 的 FFN/MoE、不跑循环**，但**全序列所有 token 照样把 K/V 写进 `L5(r=0)` 与 `L7` 压槽池并更新 `L6 KDA+` 状态**，既省去冗余算力，又保证多模态块在 Core/Coda 内 100% 物理可达、可被回查；
3. **Core 内 `75% KDA+` × `25% 纯 NoPE 全 MHA-8 每头弹性压槽` × `每查询因果 MQA 原文展开`**：保留 8 个（8.3B 下 16 个）完整独立 KV 头，按各头注意力惊喜度与语义边界以 `1:1 ~ 64:1` 弹性建槽（`L5 + L7` 16 头跨层共享 1 个乘性对偶影子价 `lambda_slot`，配合 `SSMax` 抗长程稀释）；命中高离散度粗槽时，由每个查询独立选出自己的 `top-k_raw` 因果原文词做微注意残差展开（`G=16` 并集仅作访存合并，绝不跨查询泄题）；
4. **Core 细粒度非对称 MoE × `DynPKM` × 零 $\phi(r)$ `InfiLoop`**：`1×1536` 宽共享主逻辑承接跨模态通用推理，`64×256 top-4` 细粒度窄副专家自然分化出视觉/听觉/代码/数理子电路（高组合自由度，每专家保持 `1/16` 曝光度），`DynPKM` 外置静态事实，循环深思专攻高熵难点。

> **纵横对称原始-对偶拉格朗日双统一预算（零主干污染 + 互补松弛防饿死）**：
> - **纵轴思考预算（`lambda_loop`）**：`LoopGate(h^(r), Δh^(r))` 逐词自适应深度 $R_t \in \{0, 1, \dots, 8\}$，全模型/全模态共用 **1 个乘性影子价 `lambda_loop`**（FP32，初值 `0.04`，限幅 `[1e-5, 2.0]`，前 `1000` 步由 `4.0` 线性退火至 `2.5` 遍）+ 可学习偏置 `b_loop`（置于 `6·tanh(s_raw/6)` 内，初值 `0.45`）+ 尺度不变防饿死补贴 `mu_loop_mod[3] >= 0`（最低 `0.15` 遍，平时为 `0`）；
> - **横轴开槽预算（`lambda_slot`）**：`L5 + L7` 共 `16` 个头跨层共用 **1 个乘性影子价 `lambda_slot`**（FP32，初值 `0.001`，限幅 `[1e-6, 2.0]`，前 `1000` 步由 `0.35` 线性退火至 `0.125`）+ 每头可学习偏置 `b_slot[H]`（置于 `6·tanh(s_raw/6)` 内，初值 `-0.25`）+ 尺度不变单头防饿死补贴 `mu_slot_head[H] >= 0`（最低 `0.02`，平时为 `0`）。
> - **零主干梯度污染与显存无损瘦身**：两套门控输入全部经 `stopgrad` 阻断回主干，预算项以 `ce_loss + b_scale * (budget_loss - budget_loss.detach())` 挂载（前向数值与主干反向梯度 100% 纯净）；`L5` 仅在 `r=0` 调用 `slot_compress_kv` 压缩 1 份单一槽表并由 `r>=0` 通过 `slot_attend_cached` 共享读取，`r>=2`（`deep3` / `kda+deep3`）及 `r>=1`（`all`）整轮 Core 包裹单层 `grad_ckpt(..., use_reentrant=False)` 零精度损失消除中间激活泄漏。

### 1.2 从 `v0.2.1` 到 `v0.3.0` 的关键跨越与速查卡

| 维度 | 现网 `v0.2.1` (50M 探针已完训) | **`v0.3.0` (199M 全原生全模态 · 本规格定稿)** | 跨尺度对齐 (`8.3B-A1.3B` 参考缩放) |
| :--- | :--- | :--- | :--- |
| **模型定位与模态** | 50M 纯文本探针（`47.89M / 31.11M` 非词表） | **199M 原生图文音视频全模态理解 + 文本输出**（`198.98M / 165.42M` 非词表） | 同构放大直通 `8.3B-A1.3B` |
| **骨干拓扑 / $d$** | `(4, 4, 4)` 12 层, `d=256` | **`(2L 极薄 Prelude, 4L 重 Core × R_t, 2L 极薄 Coda)`** 8 唯一层（`R_t ∈ {0..8}`，标称 `2.5` 遍 / `R=4` 等效 20 层）, `d=512` | `(2, 8, 2)` 或 `(4, 8, 4)`, `d=2048` |
| **计算自适应（`R_t`）** | 全 token 强进 Core（`R ∈ [1, 8]`） | **`LoopGate(h^(r), Δh^(r))` 原生逐词自适应深度 `R_t ∈ {0..8}`** + 对偶影子价 `lambda_loop`（`4.0 → 2.5`）+ `b_loop` + `mu_loop_mod[3]` 托底 `0.15`（`R_t=0` 不出 query、不过 FFN/MoE/循环，仍写 `L5/L7` KV 与 `L6` 状态） | 同构逐词自适应 `R_t ∈ {0..8}` + 统一 `lambda_loop` & `mu_loop_mod[3]` |
| **序列混合器（3:1）** | 9 `KDA` (`β∈(0,1)`) + 3 `MLA` (`c_kv`, `1:1` KV) | **5 `KDA+` (`β∈(0,2)` WY 等价复用) + `L1` 4096 滑窗 + `L5/L7` 全 `MHA-8` 弹性压槽（跨层统一 `lambda_slot: 0.35 → 0.125`, `ρ=1/8`）** | 12 `KDA+` + 滑窗 `L_pre` + `MHA-16` (`ρ=1/16`) |
| **精确原文兜底** | 无（全靠 MLA `1:1` 存 KV） | **全层共享 MQA 原文缓存 `k_raw, v_raw [N, 64]`（`d_raw=128`）+ 每查询因果 `top-k_raw` 微注意** | 紧凑共享 MQA 原文缓存 `d_raw=256` |
| **位置编码** | 1D Partial-RoPE (`L3/L7`) + NoPE (`L11`) | **`L1` 4096 滑窗 3D 交错 MRoPE `(t,h,w)` + 帧内全双向；`L5 / L7` 全 NoPE + 默认 `SSMax`** | 前段滑窗 3D 交错 MRoPE + 深段/Coda 全 NoPE |
| **MoE 与记忆库** | PC `1×256+8×256`; Core `1×512+12×128`; `DynPKM 2×128²` | **PC `1×512+8×384 (k=2)`; Core `1×1536+64×256 (k=4)`; `DynPKM 2×192² (36,864槽, v=512)`** | Core `1×1536+96×1280` 细粒度等比缩放 |
| **多模态前端** | —（纯文本） | **100% 从零极轻前端（`2.05M`：`1.07M` 4 层 `ConvStem` + `0.98M` `12.5Hz` 音频 + 独立 Norm）** | 同型极轻原生前端 |
| **1M KV 显存（BF16）** | `50M` 短窗 `1k` | **`L1` `8 MiB` + `L5/L7` 压槽 `512 MiB` + MQA 原文缓存 `256 MiB` ≈ `776 MiB`（`+ ~20 MiB` 元数据）** | **`MHA-16 @ 1/16` `2.00 GiB` + 缓存 `512 MiB`** |

```mermaid
flowchart LR
    subgraph IN["原生极轻全模态输入 (2.05M Stems + 离线视频预处理)"]
        VID["视频流 (离线鲁棒帧差事件流)"] --> VSTEM["Vision 4层 ConvStem (1.07M) + Norm"]
        IMG["静态图动态分辨率 (pad-to-16)"] --> VSTEM
        AUD["12.5Hz (80ms) 音频流"] --> ASTEM["Audio 1D Conv Stem (0.98M) + Norm"]
        TXT["SuperBPE-64k 词表 (含256控制槽)"] --> TNORM["Text AnchorRMSNorm"]
    end

    subgraph PRE["2L 极薄 Prelude (L0:KDA+, L1:MHA-8 4096滑窗 3D-MRoPE 帧内双向) + DynPKM-Pre"]
        P_OUT["prelude_norm -> 语义锚点 e_t"]
        RAW["全层共享 MQA 原文缓存 k_raw, v_raw [N, 64] (1M 仅 256 MiB)"]
    end

    subgraph GATE["LoopGate(h^(r), dh^(r)) 逐词 0..8 收缩循环 (对偶 lambda_loop: 4.0->2.5 + b_loop + mu_loop_mod[3] 托底 + 5% 单步零污染探索)"]
        SKIP_MM["R_t=0 纯多模态跳过块 (skip_mm): 不出Query/不过FFN/不循环, 写 L5(r=0)/L7 KV + 更 L6 KDA+"]
        SKIP_TXT["R_t=0 低信息文本词: 写 L5(r=0) KV, 跑完整 2L Coda"]
        ACT["real_keep (p_r>=0.5) 压实晋级 r+1; explore 仅探1步且 c_fwd=0 (STE dc/dp=2, 不晋级/不脏状态)"]
    end

    subgraph CORE["4L 重 Core x R_t (L2-L4:KDA+ [WY复用], L5:MHA-8 NoPE 单次压缩弹性压槽; 跨层统一 lambda_slot)"]
        MHA["L5 仅 r=0 调用 slot_compress_kv 压 1 份槽表, r>=0 用 slot_attend_cached 读槽 + 每查询独立因果 top-k_raw MQA 微注意"]
        MOE["Core 细粒度非对称 MoE (1536共享 + 64x256 top-4) + DynPKM-Core + InfiLoop"]
    end

    subgraph CODA["2L 极薄 Coda (L6:KDA+, L7:MHA-8 NoPE 弹性压槽; 与 L5 共享 lambda_slot)"]
        OUT["仅输出文本跑完 L6/L7 FFN -> AnchorRMSNorm + tied lm_head NTP 输出"]
    end

    VSTEM & ASTEM & TNORM --> PRE
    P_OUT --> RAW & GATE
    SKIP_MM --> MHA & CODA
    SKIP_TXT --> MHA & CODA
    ACT --> MHA --> MOE -->|"Telescoping 步进后回评 LoopGate"| ACT
    RAW -.->|"每查询各自因果选槽, 并集仅合并访存"| MHA
    ACT -->|"累加 h_post_core += c_r(h_cand - h_cur)"| CODA
```

---

## 二、200M 精确骨骼拓扑、参数总账与等 KV 预算优势证明

### 2.1 `Loop-Omni v0.3.0` 逐模块精确参数账本（全 64/16 对齐）

全局规格：`V = 65,536`（复用 [`../assets/tokenizer/superbpe-64k/tokenizer.json`](../../assets/tokenizer/superbpe-64k/tokenizer.json) 并保持 `tie_embeddings=True`）、`d = 512`、`H = 8` 全独立头、`d_h = 64`、`rank = 128`（KDA 门/衰减低秩）、全层共享 MQA 原文缓存 `d_raw = 128`（`64k + 64v`）、`M_max = 64`。经脚本精确核算，**推理唯一总参数 `198,976,886`（`198.98M`）、非词表容量 `165,422,454`（`165.42M`，为 `v0.2.1` 50M `31.11M` 的 `5.32×`）**：

| 模块分区 | 层索引与详细结构 | 单层参数量 | 总参数量 | 占唯一总参比例 |
| :--- | :--- | ---: | ---: | ---: |
| **词表嵌入（绑定）** | `wte [65536, 512]`（与 `lm_head` 共享） | — | `33,554,432` | `16.86%` |
| **原生视听前端（活跃）** | `Vision 4层 3×3 ConvStem (1,070,048)` + `Audio 12.5Hz 1D Conv (980,224)` | — | `2,050,272` | `1.03%` |
| **`KDA+` 序列混合器（5 层）** | `L0 (Prelude)` + `L2, L3, L4 (Core)` + `L6 (Coda)`；`L2-norm`, `β_e∈(0,2)`, `β_w∈(0,1)`, 头 `RMSNorm`, `Δt_phys` + 跳步 `Δn_skip` 衰减 (`+8/层`) | `1,327,144` | `6,635,720` | `3.33%` |
| **全 `MHA-8` 层 + MQA 原文投影** | `L1 (4096滑窗 3D-MRoPE, 无压槽)` `1,312,776`；`L5 / L7 (NoPE 弹性压槽 + b_slot[8] + 64×64 Q_raw 适配器 + g_raw + raw_norm)` 各 `1,617,088`；全局 `W_raw_mqa (512→128 + k_raw_norm)` `65,600` | `1,312,776` *(L1)*<br>`1,617,088` *(L5/L7)*<br>`65,600` *(全局缓存投影)* | `4,612,552` | `2.32%` |
| **Prelude/Coda 均衡 MoE（4 层）** | `1×512 共享 + 8×384 路由`（`Top-2`，归一化门控，路由输入 `512` 维） | `5,510,144` | `22,040,576` | `11.08%` |
| **Core 细粒度非对称 MoE（4 层）** | `1×1536 宽共享主逻辑 + 64×256 细粒度副专家`（`Top-4`，不归一化门控，路由输入 `[h; Δh]` `1024` 维→`64` 专家） | `27,591,680` | `110,366,720` | `55.47%` |
| **全局共享双层 `DynPKM`** | 挂载 `Prelude` 出口 + 每圈 `Core` 出口；`2 头 × 192×192 = 36,864 槽, val_dim=512, topk=8`（值表 `18,874,368` + 键/门/投 `837,122`） | — | `19,711,490` | `9.91%` |
| **控制核与跨模态归一化** | 3 模态独立 `AnchorRMSNorm` + `prelude_norm` + `skip_norm` + `LoopGate` 门 `w_loop: BF16Linear(2d→1, bias=False)`（`1,024` 参）+ `w_loop_meta[2]`（`2` 参，FP32）+ `b_loop`（`1` 参，FP32）+ `InfiLoop` 打分 + `final_norm`（无梯度持久缓冲 `lambda_loop` / `lambda_slot` / `mu_loop_mod[3]` / `mu_slot_head[H]` / `_last_loop_err` / `_last_slot_err` 不计参数） | — | **`5,124`** | `<0.01%` |
| **★ 模型总唯一参数（推理常驻）** | **非嵌入 `165,422,454` (`165.42M`) + 绑定嵌入 `33,554,432` (`33.55M`)** | — | **`198,976,886`** | **`100.00%`** |

> **为什么 Core MoE 采用 `64×256 top-4` 细粒度路由？**：相比同激活宽度、半数专家的双倍宽方案，路由专家总参数完全同为 `25,165,824 / 层`、单 token 激活 FFN FLOPs 完全相同、每个专家被选中比例同为 `k/E = 1/16`（每 `1B` 训练 token 约 `6.25e7` 次访问，毫无过稀疏风险），仅增加极微量的路由投影开销，却换来 **`4×` 细粒度知识组合自由度**（DeepSeekMoE 验证有效），更利于视觉/听觉/代码/数理子电路自然正交分工。
>
> **控制参数与无梯度缓冲备注**：`b_loop`（`()` FP32，初值 `0.45`）与 `L5/L7` `b_slot[H]`（`(8,)` FP32，初值 `-0.25`）为可学习门控偏置（合计 `+17` 参，0D/1D 自动归入 `adamw_nodcy`, `wd=0.0`）；`w_loop.weight` 与 `w_b.weight` 经 `1/sqrt(d_in)` 扇入缩放并以 `std=0.5` 初始化，归入 `adamw_ctrl`（`wd=0.01`），严禁进入 `NorMuon`；`lambda_loop`（`()` FP32，初值 `0.04`）、`lambda_slot`（`()` FP32，初值 `0.001`）、`mu_loop_mod[3]`、`mu_slot_head[H]`、`_last_loop_err` 与 `_last_slot_err` 均作为无梯度持久缓冲随权重保存与 DDP 同步，不计入可训练参数账本；1D 标量参数 `w_loop_meta[2]`（初值 `[-0.35, 1.0]`，FP32）归入 `adamw_nodcy`（`weight_decay=0.0`）。

#### 不同自适应深度与模态下的单 token 真实活跃非嵌入算力账（vs 唯一非嵌入 `165.42M`）
- **`R_t = 0` 纯输入视觉/音频跳过块**（跑 `2L Prelude` + 入口 `DynPKM` + 写 MQA 原文缓存 + 写 `L5(r=0)` 与 `L7` K/V 槽 + 更新 `L6 KDA+` 状态；**不出 query、不过 Core/Coda FFN/MoE、不跑循环**）：骨干活跃 **`9.86M`**（加上对应 `1.07M` Vision 或 `0.98M` Audio stem 后约 **`10.9M`**，不到非嵌入总参的 **7%**，既极致省算力又保住 Core/Coda 100% 物理可达）；
- **`R_t = 0` 低信息文本虚词**（`2L Prelude` + 写 `L5(r=0)` K/V + 完整 `2L Coda` 出 NTP 预测，跳过 Core）：仅活跃 **`14.90M`**；
- **`R_t = 1` 活跃精算词**：唯一活跃非嵌入 **`36.81M`**（`w_loop` `+512` 参折合 `+0.0005M`，四舍五入不变）；
- **`R_t = 4` 深思活跃词**（等效展开 20 层；`L5` K/V 仅在 `r=0` 写 1 份，`r=1..3` 省去 K/V 投影；退火稳态全模型平均深度目标为 `2.5` 遍）：FLOPs 等效活跃 **`102.54M`**（加上共享 `wte/lm_head` 算力总计在 `136M` 级）。

### 2.2 全 `MHA` 异构压槽 vs `GQA` 与 `MLA` 的真实显存与信息论对比

必须诚实区分**“压槽省字节”**与**“全 MHA 每头独立压缩的信息论红利”**：如果给 `MLA (d_c=192, d_r=32)` 套上相同的 `ρ=1/8` 压槽，其 `1M` KV 只需 `168 MiB`；因此省下绝对显存的主因是压槽率本身，而**在相同总 KV 字节预算下**，全 `MHA` 真正打赢 `GQA` 与 `MLA` 的原因在于**彻底消除跨头强绑误差**：

| 规模档位 | 架构对比 | `1M` 上下文 KV + 原文缓存 (BF16) | 4060 Ti 理论读取下限* | 信息论容量分配本质 |
| :--- | :--- | :---: | :---: | :--- |
| **200M (`d=512, H=8, d_h=64`)** | `MLA (d_c=192, d_r=32)` 未压槽 (`ρ=1`) | `1,344 MiB` | `5.04 ms/tok` | 8 头强绑进 192 维共享潜向量，同进同出（套 `1/8` 压槽则 `168 MiB`，但 8 头仍无法异构开槽） |
| **200M（本方案，3 Attn 层）** | **`L1 滑窗 (8 MiB)` + `L5/L7 MHA-8 @ 1/8 (512 MiB)` + `MQA 缓存 (256 MiB)`** | **`776 MiB`（`+ ~20 MiB` 槽元数据）** | **`2.91 ms/tok`** | **8 头完全独立**：检索头抢 `35%` 槽、冗余头压至 `2%`，无任何跨头绑死干扰，自带原生原文兜底 |
| **8.3B-A1.3B (`d=2048, H=16, d_h=128`)** | `MLA (d_c=512, d_r=64)` (`ρ=1`) | `4.50 GiB` | `16.8 ms/tok` | 16 头挤进同一条 `512d` 向量；任一单头想开新槽，其余 15 头全部被迫买单 |
| **8.3B-A1.3B（等 KV 对照）** | `GQA-8 @ ρ_target = 1/8` | `2.00 GiB` | `7.45 ms/tok` | 每 2 个不同功能的 Q 头硬写死共用 1 份 KV（静态先验有损压缩） |
| **8.3B-A1.3B（本路线等比放大）** | **`L_pre 滑窗 (32 MiB)` + `3× MHA-16 @ 1/16 (1.50 GiB)` + `MQA 缓存 (512 MiB)`** | **`~2.03 GiB`（与 GQA-8 同级）** | **`7.58 ms/tok`** | **0 绑定全独立头取代固定 GQA 降维**：同总字节预算下各头按熵自由配额 + 共享 `MQA` 缓存精准还原原文 |

> **注（\*理论下限说明 & 诚实权衡）**：上表“理论读取下限”仅按 `288 GB/s` 满带宽读 KV/缓存估算，未计入模型权重读取（200M BF16 `0.40 GB` 约 `+1.4 ms`）、真实带宽利用率折扣及约 `+4%` 槽元数据开销。全 `MHA` 相比 `GQA` 唯一牺牲的是**云端高并发（`Batch >= 16`）Serving 时单 KV 块喂多 Q 头的 TensorCore 算术强度**；在**训练、Prefill 与小批/单用户 Decode** 下全 `MHA` 以极低参数增量（200M 全宽相比 GQA-4 仅多 `0.79M`）换取全头零损失表征自由度。

---

## 三、六大核心模块精确数学规格（红队排雷定版）

### 3.1 超轻原生全模态前端与离线鲁棒事件预处理

1. **三模态极轻输入与独立入口 `AnchorRMSNorm`**：
   - **视觉（`ConvStem`，`1,070,048` 参 ≈ `1.07M`）**：采用 4 层 `3×3/s2` `Conv2d`（`3→48→96→192→384`，`padding=1, bias=False`，每级后接轻量化通道 `RMSNorm + SiLU`）接 `1×1 Conv2d (384→512)` + `RMSNorm(512)`，总步长 `16`。既保留原生任意分辨率与全零训练属性，又比单层 `16×16` 线性映射仅多 `0.41M` 参数却补足急需的局部 2D 边缘/笔画归纳偏置（200M 从零吃下 OCR 与细粒度识别）。
     - **分辨率护栏**：设置 `max_pixels` 上限（单图/单帧不超过训窗承载上限，防止一张 `4K` 图像 `32,400` token 直接撑爆 `4k–16k` 训练窗口）；对不能被 `16` 整除的边长（如 `1080 / 16 = 67.5`），在右侧/底部按最小倍数填充到 `16` 对齐（`1080 → 1088`，`68` 行），不缩模糊原像素。
   - **音频（`980,224` 参 ≈ `0.98M`）**：80-bin Log-Mel（`10ms` 步长）经 2 层因果 `1D Strided Conv`（`80→256, k=3, s=2` + `256→512, k=5, s=4`，接 `RMSNorm` 与 `512→512` 线性投影）下采样至 **`12.5 Hz`（`80ms / token`）** 连续特征流。
   - **独立 `AnchorRMSNorm` 对齐红线**：离散词嵌入 `wte(idx)`（初始化 std `~0.02`）、视觉 Stem 输出、音频 Stem 输出在进入 `L0` **之前必须各自经过独立的 `AnchorRMSNorm(d, init_scale=1.0)`**，杜绝跨模态激活模长差数倍引起的梯度抢占与 NaN 崩溃。
2. **高帧率视频去冗余（降级为离线数据预处理，抗抖抗漂移）**：
   - 不再将原始像素差作为模型内在线结构；对长视频采用**离线预处理**转化为带精确物理时间戳 `t_phys` 的原清晰度稀疏事件 patch 流（统一口径：基础采样 `2 FPS`，动态动作上限 `8 FPS`）：
     1. 仅在检测分支将亮度通道做 `2×2` 轻平滑，并按每 `16×16` patch 内划分 **`4×4` 子块的平均绝对差取 `max`**（避免 `3×3` 小物体/光标变化被 768 维均值稀释）；**送入模型 `ConvStem` 的仍是 100% 未经模糊的原始像素块**；
     2. 计算前先减去整帧全局亮度均值与对比度漂移（防止光线渐变整帧同步越阈形成 token 洪峰）；
     3. 触发采用**滞回双阈值（$\tau_{\text{on}} > \tau_{\text{off}}$）**防压缩噪点抖动闪烁；
     4. 若单帧触发块比例 `> 50%`（相机大位移/切镜）直接整帧标为关键帧；每 `4s` 强制插入全量关键帧，且每位置设置最大沉默年龄上限保证训练截断窗口内总能拿到完整背景参照。
3. **复用 `SuperBPE-64k` 原生控制槽（严禁改词表字符串）**：
   - 直接沿用现有 [`../assets/tokenizer/superbpe-64k/tokenizer.json`](../../assets/tokenizer/superbpe-64k/tokenizer.json) 末尾 256 个原生控制槽：`65280 <|bos|>`, `65281 <|eos|>`, `65282 <|pad|>`, `65291 <frame_s>`, `65292 <frame_e>`, `65293 <audio_s>`, `65294 <audio_e>`, `65295 <im_start>`, `65296 <im_end>`（`65283–65290` 为 `<think>/<vzoom>/<azoom>/<zoom_obs>`）。
   - **词表指纹铁律**：严禁修改 `tokenizer.json` 内已有控制词字符串，`<vid_s>/<vid_e>` 在数据加载与模型代码里作为 `<|ctrl_023|>` (`65303`) / `<|ctrl_024|>` (`65304`) 的逻辑别名映射使用。
4. **视觉梯度补足策略**：
   - 砍掉容易发生方向塌缩且双路不闭合的训练期掩码预测头，Phase 3 起步优先靠**密集 OCR、文档版面解析、图表与稠密图文描述的文本 NTP 损失**配合视听模态进核下限向 `ConvStem` 与 `Prelude` 提供真实梯度；若后续消融验证视觉语义仍不足，再可选挂载**训练期冻结教师特征蒸馏**（如 `SigLIP2-B` patch 特征对齐，推理阶段丢弃保持 0 参数）。

### 3.2 原生逐词自适应深度 `LoopGate(h^(r), Δh^(r))` 与统一思考预算

1. **逐词收缩门控方程（`r = 0, 1, ..., R_max - 1`，`R_max = 8`）**：
   - 经 `2L Prelude` + `DynPKM-Pre` 输出规范化锚点 $e_t = \operatorname{prelude\_norm}(\text{Prelude}(x_t))$；全序列同时经共享投影写入 **`MQA 原文缓存 k_raw[t], v_raw[t]`**（§3.5）。
   - 初始令 $h_t^{(0)} = e_t,\; \Delta h_t^{(0)} = \mathbf{0},\; h_t^{\text{post\_core}} = e_t,\; D_t^{(0)} = \mathbf{0}$，活跃池初始化为全序列。在每一圈 $r$，对仍在活跃池 `alive` 内的有效 token 先对输入执行 **`stopgrad`（彻底隔离主干）**，再拼接规范化隐态与软底归一化增量，经 `w_loop: BF16Linear(2d → 1, bias=False)`（`std=0.5` 初始化，配 $1/\sqrt{2d}$ 扇入缩放）并叠加可学深度/相对增量元特征 `w_loop_meta[2]`（FP32，初值 `[-0.35, 1.0]`）与可学习偏置 `b_loop`（FP32，初值 `0.45`）打分：

$$s_{t,r}^{\text{raw}} = \frac{1}{\sqrt{2d}}\, w_{\text{loop}}^\top \big[\operatorname{skip\_norm}(\operatorname{sg}(h_t^{(r)}));\; \operatorname{soft\_floor\_norm}(\operatorname{sg}(\Delta h_t^{(r)}))\big] + w_{\text{meta},0}\,\log\!\big(1 + \operatorname{sg}(D_t^{(r)})\big) + w_{\text{meta},1}\,\log\!\big(1 + \operatorname{sg}(\text{rel\_dh}_t^{(r)})\big) + b_{\text{loop}}$$

$$\operatorname{soft\_floor\_norm}(x) = \frac{x}{\sqrt{\operatorname{mean}(x^2) + 0.05^2}}, \qquad \text{rel\_dh}_t^{(r)} = \begin{cases} \dfrac{\operatorname{RMS}(\Delta h_t^{(r)})}{\operatorname{RMS}(h_t^{(r)}) + 10^{-6}}, & D_t^{(r)} > 0 \\ 0, & D_t^{(r)} = 0 \end{cases}$$

$$u_{t,r} = C \tanh\!\left(\frac{s_{t,r}^{\text{raw}}}{C}\right) + \text{loop\_bias\_offset}, \qquad p_{t,r} = \sigma(u_{t,r})$$

   - 门控所有输入均经 `sg`（`detach()`）阻断梯度以防主干被预算惩罚污染或扭曲隐状态作弊；`r=0`（`D=0`）时两项元特征严格为 `0`，采用 `log1p` 保持尺度平稳、跨深度可外推，`w_loop / skip_norm / w_loop_meta / b_loop` 本身正常接收 `CE + budget` 联合梯度。
   - 其中 $C = 6.0$（饱和阈值 $|s^{\text{raw}}/6| > 2.0$ 即 $|s^{\text{raw}}| > 12.0$），`loop_bias_offset` 为推理期实时旋钮（默认 `0.0`，不修改参数）。

2. **真晋级与单步零污染探索（STE `dc/dp = 2`）**：
   - 真晋级判定仅看 $p_{t,r} \ge 0.5$；训练期（`self.training` 且 `loop_explore_prob = 0.05 > 0`）对未通过的有效位以 `5%` 概率抽样入探索集：

$$\text{real\_keep}_{t,r} = (p_{t,r} \ge 0.5) \land \text{alive\_valid}_{t,r}, \qquad \text{explore}_{t,r} = (\text{rand}_{t,r} < 0.05) \land (\neg\,\text{real\_keep}_{t,r}) \land \text{alive\_valid}_{t,r}$$

$$\text{run\_mask}_{t,r} = \text{real\_keep}_{t,r} \lor \text{explore}_{t,r}$$

   - 为彻底消灭探索位负权重取反与 `KDA+` 状态脏写，探索位前向系数严格为 `0` 且**绝不晋级 `r + 1`**，仅用 STE 回传正向门梯度 $\frac{\partial c}{\partial p} \equiv 2$：

$$c_{t,r}^{\text{fwd}} = \begin{cases} 2\,p_{t,r} - 1, & \text{real\_keep}_{t,r} = 1 \\ 0, & \text{otherwise} \end{cases}, \qquad c_{t,r} = \Big(\operatorname{sg}(c_{t,r}^{\text{fwd}}) + 2\big(p_{t,r} - \operatorname{sg}(p_{t,r})\big)\Big) \cdot \mathbb{I}[\text{alive\_valid}_{t,r}]$$

   - 压实执行集 `run_mask` 进入单圈 Core 时，非运行位 / padding 位强制置 `c_run = 0`（并设 `reset_run |= (~run_mask)` 与 `query_indices_run = -1`），确保不论是否触发物理压实均零污染。
   - **仅 `real_keep` 晋级下一圈**：每个 token 的实际思考深度为 $R_t = \sum_{r=0}^{R_{\max}-1} \mathbb{I}[\text{real\_keep}_{t,r}] \in \{0, 1, \dots, 8\}$，`explore` 位仅在当圈探 1 步，绝不计入 `token_depth`、绝不进入 `r + 1`。

3. **Telescoping 步进更新与 Core 内真连续耦合**：
   - 经单圈 Core（`L2–L4 KDA+ → L5 → Core MoE → DynPKM-Core → InfiLoop(is_first=(r==0))`，保留 `anchor_orth_decay=0.55` 与 `infi_unit_d1=True, beta=0.88`）产出候选状态 $h_t^{\text{cand}}$ 后，统一做 Telescoping 增量叠加：

$$\Delta h_t^{\text{step},r} = c_{t,r}\,(h_t^{\text{cand}} - h_t^{(r)}), \qquad h_t^{(r+1)} = h_t^{(r)} + \Delta h_t^{\text{step},r}, \qquad h_t^{\text{post\_core}} \leftarrow h_t^{\text{post\_core}} + \Delta h_t^{\text{step},r}$$

   - 下一圈门控差分输入直接取 $\Delta h_t^{(r+1)} = \Delta h_t^{\text{step},r}$（非 `r=0` 或非连续压实布局下经 `scatter_add` 回写全序列 `h_post_core`）。
   - **Core 内真连续耦合**：`L2–L4 KDA+` 内部内容驱动的擦/写/遗忘系数均乘以 $c_{t,r}$（$\beta^e \leftarrow c\,\beta^e,\; \beta^w \leftarrow c\,\beta^w,\; \log\alpha^{\text{data}} \leftarrow c\,\log\alpha^{\text{data}}$），使探索位与未运行位（$c^{\text{fwd}}=0$）在 `KDA+` 内精确退化为纯时间/跳步衰减恒等传输，**绝不脏写 `KDA+` 状态**。

4. **`L5` 单次压缩槽表、整轮重算、动态 `kv_scale` 与 `skip_mm` 100% 物理可达**：
   - **`L5` 仅在 `r = 0` 调用 `slot_compress_kv` 压缩 1 份单一 `S_cap` 槽表**（`record_stats=True`，支持 `slot_bias_offset`），全序列写槽输入与打槽惊喜度统一取：

$$x_t^{\text{kv},L5} = e_t + c_{t,0}\,(h_t^{(r=0,\text{pre-L5})} - e_t), \qquad \tilde{\eta}_t^{L5} = c_{t,0}\,\tilde{\eta}_t(L4, r=0)$$

     （未运行位与 `explore` 位自然化简为 $e_t$ 与 $0$）；后续 `r >= 0` 全部通过 `slot_attend_cached` 共享读取同一槽表并在反向时将 `dK/dV/dM/G_k/G_v/G_c/inv_om` 累加回 `bwd_accum`，仅执行 1 次 Stage-1 反向。
   - **整轮 Core 激活重算**：在 `ckpt_mode in ("deep3", "kda+deep3")` 下对 `r >= 2`、在 `"all"` 下对 `r >= 1`（自适应与固定 `R` 路径均覆盖），将整轮 Core（含 `L2–L5`、`Core MoE`、`DynPKM-Core` 与 `InfiLoop`）包裹进单层 `grad_ckpt(..., use_reentrant=False)`（显式传入 `l5_open_tok` 维系依赖并关闭内层嵌套 ckpt），消除多轮残留中间激活张量，零精度损失大幅降低峰值显存。
   - **锚定 KV 反向动态缩放（`u_b` 不打折）**：循环结束后向 `_ScaleGradFn` 单元素列表引用 `kv_scale_ref[0]` 动态回填，且**仅作用于 `k / v / w_raw`**（不缩放 `u_b`，保证 `L5` 与 `L7` 在统一 `lambda_slot` 下公平竞争）：

$$\text{kv\_scale} = \frac{\text{r0\_tokens}}{\max(\text{r0\_tokens},\, \text{total\_run\_tokens})}$$

   - **`skip_mm` 语义与零前向污染**：记 `entered_real_0 = real_keep_{t,0}`，定义 **`skip_mm = (mod != 0) & (~entered_real_0)`**。因为 `explore` 位 `entered_real_0 == False`，仍严格留在 `skip_mm` 内（无探索 vs 有探索前向 `loss` 严格一致）。所有 `skip_mm` 多模态块照样用 $e_t$ 把 K/V 写进 `L5(r=0)` 与 `L7` 压槽池、照样更新 `L6 KDA+` 矩阵状态（仅跳过 Query 与 Core/Coda FFN/MoE/循环，相对 `R=4` 省约 **90%** 算力并保住 **100% 物理可达**）；`R_t = 0` 的文本词走完整 `2L Coda` 出 NTP 输出。

5. **原始-对偶统一思考预算 `lambda_loop` 与互补松弛补贴 `mu_loop_mod[3]`（`post_step()`）**：
   - **零污染挂载方式**：训练态下把预期深度与开槽惩罚以直通零前向值形式挂在最终损失上：

$$\mathcal{L}_{\text{budget}} = \frac{1}{BT}\sum_{r,t}\big(\lambda_{\text{loop}} - \mu^{\text{mod}}_{\text{mod}_t}\big)\,p_{t,r} + \frac{\sum_{l\in\{L5,L7\}}\sum_{t,h\in\text{nf}}\big(\lambda_{\text{slot}} - \mu^{\text{head}}_{l,h}\big)\,p^b_{l,t,h}}{\max(1, |\text{nf}|)}$$

$$\mathcal{L} = \mathcal{L}_{\text{CE}} + \text{grad\_scale} \cdot \big(\mathcal{L}_{\text{budget}} - \operatorname{sg}(\mathcal{L}_{\text{budget}})\big)$$

   - **梯度开关作用域铁律（修 Bug 2）**：`forward()` 必须在进入任何 `with torch.no_grad():` 之前预先捕获 `grad_enabled = torch.is_grad_enabled()`，仅当 `self.training and grad_enabled` 时累加步内深度和 `_step_loop_depth_sum[3]` 与计数 `_step_loop_tok_cnt[3]`（仅计 `real_keep`）。
   - `post_step(reduce_fn=None, lr_mult=1.0)` 经 DDP 归约后计算全局平均深度 $\bar{R}_{\text{global}}$，按 `loop_warmup_steps = 1000` 由 `4.0` 线性退火至 `2.5` 遍，以乘性 PI 控制器更新影子价 `lambda_loop`（`loop_dual_lr = 0.08`，按优化器 `lr_mult` 同步缩放，无数据时保持不变）：

$$R_{\text{target}}(t) = 4.0 + \operatorname{clip}\!\left(\frac{t}{1000},\, 0,\, 1\right)(2.5 - 4.0), \qquad e_l = \frac{\bar{R}_{\text{global}} - R_{\text{target}}(t)}{\max(R_{\text{target}}(t), 10^{-4})}$$

$$u_l = \operatorname{clip}\!\big(e_l + 0.3\,(e_l - e_l^{\text{prev}}),\; -2,\; 2\big), \qquad \lambda_{\text{loop}} \leftarrow \operatorname{clip}\!\Big(\lambda_{\text{loop}} \cdot \exp\big(\eta_l \cdot \text{lr\_mult} \cdot u_l\big),\; 10^{-5},\; 2.0\Big)$$

   - **尺度不变模态防饿死补贴 `mu_loop_mod[3] >= 0`**：预设最低深度 `loop_min_mod_depth = 0.15` 遍，补贴步长随当前影子价 $\lambda_{\text{loop}}$ 线性缩放：

$$\mu^{\text{mod}}_m \leftarrow \operatorname{clip}\!\left(\mu^{\text{mod}}_m + 4\,\eta_l \cdot \text{lr\_mult} \cdot \max(\lambda_{\text{loop}}, 10^{-3}) \cdot \operatorname{clip}\!\left(\frac{R_{\min} - \bar{R}_m}{\max(R_{\min}, 10^{-4})},\; -1.0,\; 1.0\right),\; 0.0,\; 2.0\right)$$

     模态低于 `0.15` 时短暂抬升补贴救活，一旦高于 `0.15` 立即回落至 **`0.0`**（平时为 `0`）。
   - **DDP、`dw_accum` 与推理旋钮**：`steps_run == 0 / 1` 时通过 `_dummy_tie` 挂接未执行子模块防 DDP 失步；循环结束时将所有非空 `core_*_accums` 字典的 `"remaining"` 统一设为实际 `steps_run`（确保首次反向正确 flush）。推理期通过 `forward(..., loop_bias_offset=0.0, slot_bias_offset=0.0)`（已透传 `generate / generate_batch / generate_iter`）免重训实时调节思考深度与开槽松紧；当 `enable_core_skip=False`（如 `p1a`）时，退回兼容模式（固定/微批随机 `R` 无门控循环）。

### 3.3 75% 层 `KDA+`（非膨胀反射态 + WY 直接复用 + 双时间半群衰减）

在 `v0.2.1` KDA 上做三项关键升级：
- **L2 归一化键/查询 + 共用键双标量擦写 + 物理时间与跳步联合衰减**：
  $$\log \alpha_{t,h} = c_{t,r} \cdot \log \sigma\!\big(W_{a2}\operatorname{SiLU}(W_{a1}x_t) + a_{\text{bias}}\big) - \operatorname{softplus}(w_{\Delta t, h})\,\Delta t_{\text{phys}} - \operatorname{softplus}(w_{n, h})\,\Delta n_{\text{skip}}$$
  *(在 Prelude `L0` 与 Coda `L6` 恒取 $c_{t,r} \equiv 1,\; \Delta n_{\text{skip}} \equiv 1$；纯文本 token 的 `t_phys` 继承前一个多模态 token 时间戳，纯文本文档为 `0`，连续跳过或纯文本期间严格靠 $\Delta n_{\text{skip}}$ 提供位置衰减，绝不丢失间隔信息。)*
  $$\hat{q}_t = \operatorname{L2Norm}(q_t),\quad \hat{k}_t = \operatorname{L2Norm}(k_t),\quad \beta_t^e = 2\,c_{t,r}\,\sigma(W_{\beta e} x_t) \in [0, 2)^H,\quad \beta_t^w = c_{t,r}\,\sigma(W_{\beta w} x_t) \in [0, 1)^H$$
  $$S_{\text{dec}} = (1-\text{reset}_t)\operatorname{diag}(\alpha_t) S_{t-1},\qquad \hat{v}_t = S_{\text{dec}}^\top \hat{k}_t,\qquad \delta_t = v_t - \hat{v}_t$$
  $$S_t = S_{\text{dec}} - \beta_t^e \hat{k}_t \hat{v}_t^\top + \beta_t^w \hat{k}_t v_t^\top,\qquad y_t = W_o\!\left(\operatorname{AnchorRMSNorm}_{\text{head}}(S_t^\top \hat{q}_t) \odot \sigma(g_t)\right)$$
- **两项核心工程性质**：
  1. **$\beta_t^e \neq \beta_t^w$ 直接复用标准 Chunkwise Parallel WY（无需新写异构核）**：令等效写入值向量 $v'_t = \frac{\beta_t^w}{\beta_t^e + 10^{-6}}\,v_t$，则矩阵递推立即化简为 $S_t = (I - \beta_t^e \hat{k}_t \hat{k}_t^\top) S_{\text{dec}} + \beta_t^e \hat{k}_t {v'}_t^\top$，与标准 Single-$\beta$ KDA 块并行格式完全等价；仅当 $\beta_t^e > 1$ 时分块三角求逆 $(I + \operatorname{tril}(\beta KK^\top))^{-1}$ **全程使用 FP32** 保住数值条件数；
  2. **有界归一化相对惊喜度与明确来源**：将同层对下层注意力传出的 `stopgrad` 压缩惊喜度严格归一至 $[0, 1]$，并锁定跨层来源仅用于两个压槽注意力层（**`L5 ← c_{t,0} · η̃(L4, r=0)`，`L7 ← η̃(L6)`**）：

$$\tilde{\eta}_{t,h} = \operatorname{stopgrad}\!\left(\frac{\|\delta_{t,h}\|_2}{\|v_{t,h}\|_2 + \|\hat{v}_{t,h}\|_2 + 10^{-6}}\right) \in [0, 1]^H$$

### 3.4 `L5 / L7` 纯 NoPE 全 `MHA-8` 每头弹性压槽 + 2% 随机破局 STE

> **作用域锁定**：本节弹性压槽仅用于 **`L5 (Core)`** 与 **`L7 (Coda)`** 两个纯 NoPE 注意力层（`L1` 不压槽，见 §3.6）；两层的写槽扫描均运行在**全长 `1..N` 序列**上，读取侧仅活跃集 `𝒜`（`L5`）与需输出计算位（`L7`）发射 Query，两层**默认开启 `SSMax`**（对数槽数缩放温度）抗 1M 长度稀释。

1. **键归一化与有界打分门**：
   - 生成 $k_{t,h} = \operatorname{k\_norm}(W_{K,h} x_t),\; v_{t,h} = W_{V,h} x_t$（此处输入 $x_t$ 对 `L5` 为 $x_t^{\text{kv},L5}$、对 `L7` 为对应 `L6` 输出）。
   - 结合 `stopgrad` 隔离后的相对特征、前一`KDA+` 惊喜度（同源文档/同帧滞后 `1` 步）、相邻余弦异质度与每头可学习偏置 `b_slot[H]`（置于 `6·tanh(s_raw/6)` 内，配 $1/\sqrt{d}$ 扇入缩放），以 $C=6.0$ 有界限幅：

$$s_{t,h}^{\text{raw}} = \frac{1}{\sqrt{d}}\, w_{b,h}^\top \operatorname{sg}\!\big(\operatorname{RMSNorm}(x_t)\big) + w_{\eta,0,h}^\top \operatorname{sg}(\tilde{\eta}_t) + w_{\eta,1,h}^\top \operatorname{sg}(\tilde{\eta}_{t-1}) + w_{s,h}\,\operatorname{sg}\!\big(1 - \cos(k_{t,h}, k_{t-1,h})\big) + b_{\text{slot},h}$$
$$u_{t,h} = C \tanh\!\left(\frac{s_{t,h}^{\text{raw}}}{C}\right) + \text{slot\_bias\_offset},\qquad p^b_{t,h} = \sigma(u_{t,h}),\qquad w_{t,h} = \sigma(w_{w,h}^\top \operatorname{RMSNorm}(x_t) + b_{w,h})$$

   *(NVRTC 核参数 `bias_layer` 接收临时推理旋钮 `slot_bias_offset`，参数 `delta_b` 接收每头可学习偏置 `b_slot[H]`；`detach_s_raw_inputs=True` 时 `d_x` 跳过 `w_b` 贡献且 `d_k / d_eta` 为 `None`，保证零主干污染。)*

2. **前向硬二值开槽 + `2%` 随机强开破局 + 位置计数 `age`**：
   - 定义 **`age_{t,h}` 严格为当前槽内包含的输入序列位置个数（即使 `w_eff ≈ 0` 的跳过词也加 `1`）**，从结构上封死 `len_s` 越界与 `uint16` 溢出并确保阶段 1 `±64` 开放尾槽窗口严格成立；
   - 遇 `reset_t`（文档边界）、`frame_boundary`（图像帧起止）、`age >= M_max = 64` 时**物理强制开槽（`forced_open=1`）**；训练期另以 **`2%` 概率随机抽取非强制位置设为探索开槽 `rand_open=1`**，让原本长期合并的段首内部吃到真实带符号合并梯度：

$$b_{t,h} = \mathbb{I}\!\left[p^b_{t,h} \ge 0.5 \;\lor\; \text{forced\_open}_{t,h} \;\lor\; \text{rand\_open}_{t,h}\right] \in \{0, 1\},\qquad w^{\text{eff}}_{t,h} = b_{t,h} + (1 - b_{t,h})\, w_{t,h} \in [0, 1]$$

3. **精确质量守恒分段均值扫描**：

$$m_{t,h} = (1 - b_{t,h})\, m_{t-1,h} + w^{\text{eff}}_{t,h},\qquad U_{t,h} = (1 - b_{t,h})\, U_{t-1,h} + w^{\text{eff}}_{t,h}\, k_{t,h},\qquad V_{t,h} = (1 - b_{t,h})\, V_{t-1,h} + w^{\text{eff}}_{t,h}\, v_{t,h}$$
$$\bar{k}_{t,h} = \frac{U_{t,h}}{m_{t,h}},\qquad \bar{v}_{t,h} = \frac{V_{t,h}}{m_{t,h}},\qquad Q_{t,h} = (1 - b_{t,h})\, Q_{t-1,h} + w^{\text{eff}}_{t,h}\, \|k_{t,h}\|_2^2$$

   标量二阶矩 $Q_{t,h}$ 用于计算槽内键离散度 $\sigma^{\text{disp}}_{s,h} = \sqrt{\max(0, Q_{s,h}/m_{s,h} - \|\bar{k}_{s,h}\|_2^2)}$ 驱动原文展开（§3.5）；每个封存槽追加 6 字节元信息 `[int32 start_s, uint16 len_s]`，其中 `start_s` 统一记在本层全长输入索引里（如对接外部变步长压缩流可配 `int32 pos_map[]` 回映），`len_s <= M_max = 64` 永不溢出。

4. **读侧质量守恒 + 常数 Sink + 默认 `SSMax` + `Post-SDPA Gate`**：
   - 查询 $t$ 读取所有**已封存因果/同帧合法槽**（`end_s < t || same_frame(s, t)`）加**当前开放尾槽**（自身质量为 $m_{t,h}$ 绝不写 `0`，严格守恒 $\sum g = \sum w^{\text{eff}}$），乘以基于当前因果可见总槽数 $n_{\text{slots}}(t,h)$ 的对数温度 `SSMax` 因子与每头空槽 $\sigma_h$：

$$\text{scale}^{\text{ss}}_{t,h} = \frac{1 + \gamma^{\text{ss}}_h \log\!\big(\max(1,\, n_{\text{slots}}(t,h))\big)}{\sqrt{d_h}}, \qquad Z_{t,h} = e^{\sigma_h} + m_{t,h}\, e^{\text{scale}^{\text{ss}}_{t,h} q_{t,h}^\top \bar{k}_{t,h}} + \sum_{s \in \mathcal{S}_{\text{closed}}(t,h)} m_{s,h}\, e^{\text{scale}^{\text{ss}}_{t,h} q_{t,h}^\top \bar{k}_{s,h}}$$

5. **严格无偏 STE 反向（删伪梯度 + 双补漏）**：
   - **$w_{t,h}$ 梯度（补全双路径）**：在核内同时累加**已封存槽读取路径**与**当前槽内后续查询读取开放尾槽前缀均值路径**的共享梯度 $\nabla z_{s,h}, \nabla m_{s,h}$：
     $$\frac{\partial\mathcal{L}}{\partial w_{t,h}} = (1-b_{t,h})\!\left(\frac{\langle \nabla z_{s,h},\, x^{\text{kv}}_{t,h} - z_{s,h}\rangle}{m_{s,h}} + \nabla m_{s,h}\right)$$
   - **硬开槽门 $u_{t,h}$ 梯度（仅在 `forced_open == 0` 时传回，强制开槽位严格屏蔽 STE）**：
     $$\frac{\partial\mathcal{L}}{\partial u^b_{j+1,h}}\Big|_{b=1,\,\text{forced}=0} = p(1-p)\left\langle \frac{m_{s+1}\nabla z_s - m_s\nabla z_{s+1}}{m_s+m_{s+1}},\, z_s - z_{s+1}\right\rangle$$
     彻底**删除旧稿中 `b=0` 处加绝对值的伪梯度公式**（数学上把槽拆段的一阶损失差恒为 `0`，加 `|\cdot|` 会单向把 87.5% 位置推向多开槽直至 `tanh` 饱和失效）；改由上述 **`2%` 随机强开槽**让原本合并位置变成 `b=1` 直接回吃这条精确带符号合并梯度（若后续做消融需要显式分裂梯度，可启用含 key 差 × value 差交叉项的二阶主阶分裂公式作为备选对比）。
6. **跨层统一乘性影子价 `lambda_slot` + Bug 1 单头分母修复 + 尺度不变防饿死补贴**：
   - **跨层统一影子价**：`L5 + L7` 共 `16` 个独立头跨层共用 **1 个全局标量缓冲 `lambda_slot`**（FP32，初值 `0.001`，限幅 **`[1e-6, 2.0]`**）；`L5` 的 `u_b` 不再乘 `kv_grad_scale`，两层在统一 `lambda_slot` 下公平竞争；
   - **Bug 1 修复后的单头分母口径**：在 `slot_prepare_kv_gate_fwd_kernel`（`if (h == 0)`）、`_slot_prepare_kv_gate_eager` 与 `SlotElasticAttention.prepare_kv_cache` eager 回退（`nonforced[:, :, 0]`）三条路径上，非强制分母 `nonforced_cnt` **严格按每个 token 计 1 次**（剔除 `forced_open` 边界，分子 `nonforced_hard[h]` 仍逐头累加），保证单头开槽率 $\hat{\rho}_{l,h} = \text{hard}_{l,h} / \text{cnt}_l \in [0, 1]$ 与跨层全局开槽率 $\bar{\rho}_{\text{global}} = \frac{\sum_l \sum_h \text{hard}_{l,h}}{H \sum_l \text{cnt}_l} \in [0, 1]$ 彻底消除 `8×` 偏差；
   - **退火目标与单头容量护栏**：前 `slot_warmup_steps = 1000` 步内由 `slot_warmup_rate = 0.35` 线性退火至 `slot_target_rate = 0.125`，配合 `slot_s_cap_ratio = 4.0` 将均分到各 `(b, h)` 的训练静态槽池单头硬上限提至 **`per_bh_cap = 1.0 · T`**（`S_cap = max(B·H, ceil(4.0 · 0.25 · B · H · T))`），保证即便专职头保持 1:1 槽位也绝对零溢出截断（不影响 1M 推理分页 KV 显存占用）：

$$\rho_{\text{target}}(t) = 0.35 + \operatorname{clip}\!\left(\frac{t}{1000},\, 0,\, 1\right)(0.125 - 0.35), \qquad e_s = \frac{\bar{\rho}_{\text{global}} - \rho_{\text{target}}(t)}{\max(\rho_{\text{target}}(t), 10^{-4})}$$

$$u_s = \operatorname{clip}\!\big(e_s + 0.3\,(e_s - e_s^{\text{prev}}),\; -2,\; 2\big), \qquad \lambda_{\text{slot}} \leftarrow \operatorname{clip}\!\Big(\lambda_{\text{slot}} \cdot \exp\big(\eta_s \cdot \text{lr\_mult} \cdot u_s\big),\; 10^{-6},\; 2.0\Big)$$

   - **单头防饿死补贴与推理旋钮**：每层每头保留 `mu_slot_head[H] >= 0`（初值 `0.0`，限幅 `[0.0, 2.0]`，最低率 $\rho_{\min} = 0.02$，使用 `4·slot_dual_lr·lr_mult·max(lambda_slot, 1e-4)·clip(h_err, -1, 1)` 响应，高于阈值回落为 `0`）；推理期可通过 `SlotElasticAttention.forward(..., slot_bias_offset=0.0)` 免重训调节压槽松紧，绝不污染 `b_slot` / `lambda_slot`。

### 3.5 全层共享 `MQA` 原文缓存与每查询因果展开

1. **全层共享紧凑 MQA 原文缓存（零 gather 重投影）**：
   - 经 `Prelude` 产出锚点 $e_t$ 后，全局唯一一次投影 $W_{\text{raw\_mqa}} \in \mathbb{R}^{512 \times 128}$ 生成共享键值 `k_raw[N, 64] = k_raw_norm(e W_kr)`, `v_raw[N, 64] = e W_vr`（1M BF16 全序列仅占 **`256 MiB`**，FP8 仅 `128 MiB`）。
   - `L5` 与 `L7` 不再各自维护 `W_raw` 或在每次 gather 后以 `16.8 MFLOP/tok/层` 重算 8 头 KV，而是直接加载命中词的 `k_raw, v_raw [64]`，用每头自带的轻量适配查询 `q^{\text{raw}}_{t,h} = W^{\text{raw}}_{Q,h}\, q_{t,h} \in \mathbb{R}^{64}` 计算微注意，既全头独立选词，又将原文访存/计算降到极低。
2. **每查询独立因果选词 + Union 仅用于合并访存（彻底消灭 `G=16` 未来泄题）**：
   - `len_s = 1` 的单 token 槽本身 1:1 无损，**直接免展开**；对 $L_s \ge 2$ 粗槽按 `ExpandScore` 打分：

$$\text{ExpandScore}_{t,s,h} = \alpha^{\text{coarse}}_{t,s,h}\cdot\big(\beta_{0,h} + \beta_{1,h} \sigma^{\text{disp}}_{s,h}\big)\cdot\mathbb{I}[L_s \ge 2]$$

   - **严格因果与单 query 隔离铁律**：每个查询 $q$ 在其各自合法的粗槽内**独立选出自己的 `top-k_raw`（`≤ 4` 个槽 / 最多 `64` 个原词）**，并在微注意 Softmax 内**仅对自己选中的、且满足因果/同帧约束（`idx < q || frame_id[idx] == frame_id[q]`）的词开放权重**（严禁把同组 `q+1..q+15` 选出的词暴露给 `q`）；
   - Stage 3 内核里的 `G = 16` 组内并集（`≤ 256` 词）**严格只用于 SMEM 合并显存加载与去重累加**，实现“硬件合并访存、`G=16` 与 `G=1` 数学结果逐位等价”！
3. **独立残差融合与稳训闭环**：保留 **`AnchorRMSNorm` 内置于门控 `g_raw`**、零初始化偏置（`0.5` 起步）、**`15% Raw-Drop`**、可学常数空槽 $\theta^{\text{raw}}_h$ 以及中心化路由 STE $\lambda_r(\log\alpha^{\text{coarse}} - \operatorname{sg}(\log\alpha^{\text{coarse}}))$。

### 3.6 `L1` 滑窗 3D 交错 MRoPE 帧内双向，与 `L5 / L7` 纯 NoPE

摒弃在 `d_h = 64` 有限频段上强拆多轴或依赖槽内坐标方差冻结的复杂方案，采用经过前沿长文模型验证的极简正交位置编码组合：

1. **`L1 (Prelude)`：4096 滑窗 + 单帧内全双向 + 3D 交错 MRoPE `(t, h, w)`**：
   - `L1` **关闭压槽与原文展开**（彻底消除 `Prelude` 结束前查不了 `h_prelude` 的层内循环依赖，也避免了全网唯一图像交互层在无兜底下有损丢细节）；采用固定 `W = 4096` 滑动窗口（`1M` 下 KV 仅占 **`8 MiB`**）+ 帧内全双向因果掩码：
     $$\text{visible}(t, j) = \big((t - W < j \le t) \;\lor\; (\text{frame\_id}[j] == \text{frame\_id}[t])\big) \;\land\; (\text{doc\_id}[j] == \text{doc\_id}[t])$$
   - `L1` 采用 32 频段**交错分配（Interleaved MRoPE）** 的 `(t, h, w)` 三维旋转编码：
     - **纯文本**：令 $h = w = t$，直接退化为原生 1D RoPE 并**100% 吃满全部 32/32 个复频段**；
     - **多模态（图像/视频/音频）**：时间轴按 **`80 ms` 物理步长**统一离散量化并加序列段偏移 $t = \lfloor t_{\text{phys}} / 80\text{ms} \rceil + \text{offset}$（精准对齐 `12.5 Hz` 音频与视频帧，同帧所有图像 patch 共享同一 $t$ 与各自网格 $(h, w)$），彻底消除 `t_phys` 与 `t_tok` 割裂。
2. **`L5 (Core)` 与 `L7 (Coda)`：全部纯 NoPE + 每头弹性压槽 + 默认 `SSMax` + 共享 MQA 原文展开**：
   - KDA+ 本身已内生提供因果递推与局部/跨度衰减位置感（参照 Kimi Linear `KDA+MLA 3:1` 与 Jamba 的注意力无 RoPE 先例），`L5` 与 `L7` 彻底去掉 RoPE 后，长至 1 小时/1M 上下文的远距检索再无超出预训练旋转周期而外推崩坏的风险，同时完全省去 `L5/L7` 内任何位置统计量维护与封槽旋转冻结开销。

---

## 四、零三方依赖 NVRTC 内核流水线、1M 账本与现网排雷

### 4.1 `[B, H]` 二维锯齿变长槽的三段式 NVRTC 内核流水线（100% 兼容 `CUDAGraph`）

严格遵循现网 [`../src/kda_nvrtc.py`](../../src/legacy/kda_nvrtc.py) / [`../src/moe_nvrtc.py`](../../src/moe_nvrtc.py) 红线（纯 `ctypes` 调 `nvrtc` + `nvcuda`、`#include` 零头文件 PTX `mma.m16n8k16` + 16B-XOR SMEM、`local_spill_bytes == 0` 门禁、零 `.item()` 同步）：

1. **Stage 0 静态 Arena 与无溢出护栏**（仅服务 `L5 / L7`）：预分配全局扁平闭槽池 `K_slot, V_slot [S_cap, d_h]`（`S_cap = max(B·H, ceil(s_cap_ratio · 0.25 · B · H · T))`，按 `(b, h)` 均分得 `per_bh_cap = max(1, S_cap // (B·H))`；默认 `s_cap_ratio = 4.0` 对应单头硬上限 **`1.0 · T`**，彻底消除暖启期专职头 1:1 开槽与强制边界开槽溢出；**不影响 1M 推理分页 KV 显存**）、`M_slot[S_cap]`、`Span_slot[S_cap] (int32 start, uint16 len)`。若极少数步超过 `per_bh_cap`，前缀扫描核就地按末端比例合并入尾槽，绝对保住 `CUDAGraph` 静态显存地址与零越界；可选配 `int32 pos_map[N]`。
2. **Stage 1 `slot_scan_compact_fwd / bwd`**：
   - 利用极简 5 元组仿射结合律 `(1-b, w_eff·k, w_eff·v, w_eff, w_eff·‖k‖²)` 在寄存器与 Warp `__shfl_up_sync` 上以 `M_max = 64` 块内分段扫描压实闭槽；
   - **关键省显存技巧（依托位置计数 `age <= 64` 严格成立）**：训练期绝不物化 `[B, H, T, d_h]` 开放尾槽状态！Stage 2 Attention 核读取第 `q_tile`（`B_M=64`）时，仅把 `[q0 - 64, q0 + 64)` 窗口的原始 `(k, v, b, w_eff)` 载入 SMEM 就地算出当前块内准确开放尾槽并入在线 Softmax（反向核内同步累加开放尾槽前缀读取对 `w` 的梯度；`forced_open` 位置屏蔽 `u` 的 STE）。
3. **Stage 2 `worklist_gen` + `paged_slot_flash_fwd / bwd`**：
   - GPU 侧单 CTA（`< 5 µs`, 0 D2H）遍历 `(bh, q_tile)` 生成按 `S_causal` 降序（LPT）的 `Worklist`；固定 `grid = (SM_COUNT * occ, 1, 1)` 持久网格动态原子领任务（内含默认 `SSMax` 对数槽数温度缩放与基于 `frame_id` 的同帧可见性判断）；
   - 反向采用 **KV-Outer**（每个 CTA 守 1 个 `B_N=64` 槽块在寄存器累加 `dK_slot, dV_slot, dM_slot`，对 KV 零原子写，并用 `Span_slot` 跳过无关 Q 块）。
4. **Stage 3 `raw_gather_micro_attn_fwd / bwd`（每查询独立掩码 + 合并访存）**：
   - 以 `G = 16` 连续查询为访存批：内核将 16 个查询各自独立选出的 `top-k_raw` 词（`<= 64 词/query`）取并集加载进 16B-XOR SMEM（上限 `M_raw_cap = 256` 词），读取共享 `k_raw, v_raw [N, 64]`；
   - **严格因果隔离**：计算 `q^{\text{raw}} · k_raw` 与 Softmax 时，每个查询读取自己的 bitmask（`select_mask[g]` 且 `idx < q || same_frame`），绝不触碰同行其他查询选入的未来词；
   - **反向去重归约**：在 SMEM 内按组内加载槽位做 warp/CTA 归约后写出轻量梯度，最终一次回传全局 `W_raw_mqa` 与 `e_t`，彻底消灭对 `h_prelude` 的原子写热点冲突。

### 4.2 端侧 `RTX 4060 Ti 8GB` 与云端 `1M` 硬件实算账

- **200M 本地 `RTX 4060 Ti 8GB`（净 `6.91 GiB`）全常驻零 CPU 搬运**：
  - 全模型权重（`198.98M` BF16 `0.40 GB`）+ `L1` 滑窗 KV（**`8 MiB`**）+ `L5 / L7` `MHA-8 @ ρ=1/8` 1M 弹性槽（**`512 MiB`** + 元数据约 `20 MiB`）+ 全层共享 MQA 原文缓存（`d_raw=128` BF16 **`256 MiB`**，FP8 `128 MiB`）+ 5 层 `KDA+` FP32 状态（单圈总计 **`0.625 MiB`**；若 Core 各圈状态分开留存则 `R=4` 为 **`1.75 MiB`**、`R_max=8` 为 **`3.25 MiB`**）——**连 1M 原生 BF16 全套缓存加起来全部常驻显存仅占 `~1.2 GiB`**，无需 CPU 卸载即可直接跑端侧 1M 验证与长程调试！
- **未来 `8.3B-A1.3B @ 1M`（端侧部署与云端训估算）**：
  - **优先纯显存紧凑共享方案**：`L_pre` 滑窗（`32 MiB`）+ 3 层 `MHA-16 @ 1/16`（`1.50 GiB`）+ 紧凑共享 MQA 原文缓存（`d_raw=256`, BF16 `512 MiB` / FP8 **`256 MiB`**），连原文表一并全驻留 VRAM（总 KV/缓存 `~1.8–2.0 GiB`），彻底省去等待本层粗注意算完后的跨 PCIe 延迟；
  - **极端显存场景 CPU Pinned 卸载边界**：若需将全宽 `h_prelude (d=2048)`（BF16 `4.00 GiB`）放 CPU Pinned RAM 并以 `cuMemcpyBatchAsync` 异步拉取（实测 4060 Ti PCIe 4.0 x8 下 `256–512` 词约 `86–181 µs`），因必须等**本层**粗注意力算完才知准确选中区间，不能依赖前置 3 层 KDA+ 事后掩盖，仅能按**上一 token 的选中槽区做投机预取**（硬禁忌：仍严禁 UVA Zero-Copy `cudaHostAllocMapped`）。
  - **云端 `1M` 训练 FLOPs 参考账（8.3B 4 层 MHA-16）**：全因果不压槽时仅注意力部分需 `~18.0 PFLOPs`，经 `@1/16` 压槽后注意力部分降至 **`~1.13 PFLOPs`**（加上稠密骨干与 MoE 约 `2.7 PFLOPs × 循环倍数`）；对照同口径现网吸收态 MLA 仅注意力计算即需 **`~76.6 PFLOPs`**。

### 4.3 动手落地 `v0.3.0` 前必须拆除的 3 颗现网 128k–1M 地雷
1. [`../src/loop_omni.py`](../../src/legacy/loop_omni.py) `_build_doc_causal_mask`：现网物化 `[B, 1, T, T]` bool 掩码（128k 即占 16 GiB），必须删除并统一改传 `int32 doc_id[B, T]` + `int32 frame_id[B, T]` 进 NVRTC 核内判断；
2. [`../src/kda_nvrtc.py`](../../src/legacy/kda_nvrtc.py) `kda_prep_qkvab_nvrtc` 与 `S_ckpt`：`kda_prep` 硬锁 `dh == 64` 会在放大 `dh=128` 时静默退回 PyTorch eager FP32；且 `S_ckpt` 在 `128k+` 会爆显存，8.3B 扩展前必须升级为 **Chunkwise Parallel WY**（200M `dh=64` 本身仍可高速直吃现有 `.cubin` 并平滑迁 WY）；
3. [`../src/train.py`](../../src/train.py) Windows WDDM 2s TDR：`4k–16k` 200M 调试与冒烟可在本地 4060 Ti 跑稳，`32k–1M` 长程预训强制在 Linux 上云执行。

---

## 五、200M 原生多模态训练配比、分期代码路线与 9 项验收探针

### 5.1 200M 多模态防偏科配比建议
严禁用纯“单图 + 一句短图注”喂 200M（会把语言与代码逻辑洗傻）：
- **55%–60% 文本 / 代码 / 数学底盘**（延续已有高质量四域均衡配比逻辑，保持推理与格式结构骨架）；
- **25%–30% 视觉 + 图文交错**：重点配**多图交错网页/教材、密集 OCR/文档版面/图表、以及离线鲁棒事件预处理后的短视频**，直接喂给原生 `ConvStem` 练出“背景 `R=0` 保留写槽供查 + 文字/高密区域进 Core 深思 + MQA 原文表看小字”的天然分工；
- **10%–15% 音频 + 音画同步流**：ASR 转写、语音对话、环境声事件与视频音轨对齐（用统一 `80ms` 刻度交错时间轴对齐视频帧与 `12.5 Hz` 音频流）。

### 5.2 四阶段单因子工程落地与验收路线（代码实现严格按序推进）
1. **Phase 1a（纯文本 KDA+ 与 `L5/L7` NoPE 弹性压槽，不开 `LoopGate` 跳核）**：在纯文本上先落地 `KDA+`（`β∈(0,2)` + 头 Norm + WY 等价复用 + `Δn_skip` 衰减 + 有界 $\tilde{\eta}$）+ `L1` 滑窗 + `L5/L7` 纯 NoPE 每头弹性槽（`2%` 随机强开槽 + 删伪梯度 + 双路径 `dw` + 屏蔽强制位 STE + 默认 `SSMax` + Bug 1 修复 + 跨层统一 `lambda_slot: 0.35 → 0.125`, `b_slot[H]`, `s_cap_ratio=4.0`），确认 0 头饿死、0 溢出且稳赢纯文本基线（此阶段 `enable_core_skip=False` 仍保留随机整批 `R` 采样兼容路径）；
2. **Phase 1b（单因子接入 `LoopGate(h^(r), Δh^(r))` 原生逐词自适应深度）**：启用 `enable_core_skip=True`（**此后训练循环传 `mb_r=None`，不再使用随机整批 `R` 采样**），接入对偶影子价 `lambda_loop`（`4.0 → 2.5`）、`b_loop`、`mu_loop_mod[3]`（`0.15` 托底）、单步零污染探索（`c_fwd=0` 不晋级）、Telescoping 更新、动态 `kv_scale`（`u_b` 不打折）、`L5` 单次压缩、`r>=2` 整轮重算与 `skip_mm` 保留写 KV/更 `L6` 语义，验证自适应深度分布健康、算力节省与 PPL 无损并存；
3. **Phase 2（共享 MQA 原文缓存与每查询因果展开闭环）**：接入全局 `k_raw, v_raw [N, 64]`、`ExpandScore` 每查询独立 `top-k_raw` 掩码展开、`G=16/1` 无泄漏验证 + 中心化路由 STE + 15% Raw-Drop，在合成多针/长文 NIAH 验证“粗槽定位 → 指针展开还原”；
4. **Phase 3（200M 原生全模态联训）**：接入 `4层 ConvStem (1.07M) + Audio 12.5Hz Stem (0.98M) + 独立 AnchorRMSNorm`、`L1` 滑窗 `3D 交错 MRoPE + frame_id` 双向掩码、统一 `lambda_loop + mu_loop_mod[3]` 防饿死补贴（`0.15` 遍）与离线鲁棒视频事件流，用密集 OCR/描述 NTP 联训（冻结教师蒸馏留作后续单因子消融开关）。

### 5.3 九项生死监控探针（`metrics.jsonl` 必录指标）
1. **硬开槽率、统一影子价与溢出护栏**：`slot_hard_rate[layer]`、`slot_min_head_rate / slot_max_head_rate`、`lambda_slot`（稳态应位于 `(1e-6, 2.0)` 且不钉死）、`b_slot_mean`、`mu_slot_head_max`、`slot_overflow_count`（应恒为 `0`，`> 0` 触发 warn）；确认防饿死有效且各头自动拉出 2%–40% 真实分化；
2. **开槽门饱和度监控（红线）**：`slot_gate_tanh_saturation_frac`（统计 $|s^{\text{raw}}/6| > 2$ 占比，防止门打满失去分辨力）与 `p_b ∈ [0.4, 0.6]` 模糊占比；
3. **原生逐词自适应深度与 `LoopGate` 监控（红线）**：`loop_depth_mean`、`loop_depth_mean_text / loop_depth_mean_vis / loop_depth_mean_aud`（DDP 按 `_last_loop_depth_num / _last_loop_depth_den` 精确加权归约，非 warmup 期校验视听不低于 `0.5 × loop_min_mod_depth`；兼容键 `core_active_rate_{text,vis,aud}` 继续记录 `R_t >= 1` 进核率）、`loop_depth_hist`（长度 9：`0..7, >=8` token 占比，总和为 `1.0`）、`loop_gate_tanh_saturation_frac`（统计 $|s^{\text{raw}}/6| > 2$ 占比，非 warmup 期 `> 0.70` warn、`> 0.90` 红线）、`loop_gate_ambiguous_frac`（`p_r ∈ [0.4, 0.6]` 占比）、`lambda_loop`、`b_loop` 与 `mu_loop_mod_max`（平时为 `0.0`，防饿死补贴介入时短暂 `> 0`）；`enable_core_skip=True` 下不再使用随机整批 `R` 采样；
4. **原文表因果零泄漏检验（红线）**：定期抽检将展开批大小从 `G=16` 切换为 `G=1`，断言**前向 loss 与输出 logits 在浮点误差内严格一致**；
5. **原文表回查健康度**：`raw_expand_ratio`（动态跳过比例）、`g_raw_mean`（稳定在 `> 0.1` 防失活且不顶死 `1.0` 偷懒）、`Raw-Drop` 关断后的独立粗槽 PPL 差；
6. **`β > 1` KDA+ 稳定性**：WY 块内 FP32 三角求逆条件数最大值与 `S_norm` 上界；
7. **Loop 稳定性**：各圈 `r` 的 `loop_gamma_mean`、注意力熵、`q·k` 分布与 `loop_rel_diff` 稳定（防 `r=0` 锚定 KV 过拟合漂移）；
8. **针词双口径召回（必测硬门槛）**：大海捞针专门切分 **“针词独立成槽 (`L_s=1`)” vs “针词被合并进粗槽 (`L_s>=2`) 经原文表展开恢复”** 两项指标；
9. **视觉端到端可达性探针**：对比启用/屏蔽 `skip_mm`（`R_t=0`）多模态写入 `L5/L7` KV 与 `L6` 状态的纯看图小字 OCR / 细粒度问答准确率差。

---

## 六、`v0.3.0` 永久否决防火墙（经数学推导或盲审证伪的坑）

以下方向经两轮盲审（`Neon XHigh + Opus High`）、深挖调研及代码对账已彻底证伪或证错，后续实现严禁复活：

1. **连续软开槽 + `L_rate` 平方辅损**：存在精确“全员 $b_t \equiv \rho$ 零压缩作弊不动点”，推理一刀切直接塌成 `1` 个槽；
2. **`z_t = (1-b_t)z_{t-1} + b_t c_t` 错推 & 开放尾槽权重写 `0`**：前者扔掉后续新词，后者破坏质量守恒律 $\sum g = \sum w$ 制造超级 Sink；
3. **`b=0` 处加绝对值 $|\langle\nabla z, z_{\text{suf}}-z_{\text{pre}}\rangle|$ 伪梯度**：一阶分裂增益恒为 `0`，套绝对值会让 87.5% 位置单向推高 `u` 把 `tanh` 推至饱和使开槽门彻底失效（改用 `2%` 随机强开槽回吃 `b=1` 真梯度）；
4. **探索 token 上使用 `2p - 1` (`p < 0.5`) 负系数 & 仅在 Core 出口乘 `c_t`**：前者前向把残差取反、反向把 Core 往反方向训；后者导致边界对下游其实仍是硬跳变，且无 NTP 损失的多模态块拿不到上下文梯度会被门控偏置（原 `bias_core`）集体饿死；
5. **`a=0` 跳过全网所有 KV/状态写入 & `L1` 强开压槽**：前者让被跳过多模态块在 Core/Coda 数学上不可达、回查指针溢出现 `uint16`；后者制造层内依赖死锁且无兜底破坏帧内双向；
6. **`G=16` 组内并集选词共享 Softmax 掩码 & 512 维逐层重算 `W_raw`**：前者导致位置 `q` 偷看 `q+1..q+15` 未来信息、`G=1` 解码必塌；后者招致 `8×` QKVO 重投影算力且无法用前面 KDA+ 掩盖跨 PCIe 读取；
7. **在 `d_h=64`（32 频段）上硬拆 4 轴做 `Welford-4D` 高斯阻尼 RoPE & 单层 16×16 线性视觉映射 & 无双路无 EMA 的 `Latent JEPA`**：分别导致纯文本丢 62.5% 频段 / 80ms 与 1h 尺度两头失效 / 跨行假质心、200M OCR 欠拟合、以及必然发生的方向塌缩与 `MOE -.-> PRE` 断路；
8. **未 `.detach()` / 无上界 $\tilde{\eta}_t$、手工剪枝四件套、`τ / φ(r)` 惩罚、同 Softmax 内挖洞替粗槽、UVA Zero-Copy 读 CPU**：全数永久移出本基座；
9. **地雷 A（已踩）：按头统计分子却在头循环内对单标量分母累加 `H` 次（`8×` 分母 Bug）+ 纯阈值平移偏置失控（`743机` 543 步）**：早先单标量 `nonforced_cnt` 累加 `H=8` 倍且限幅重合 `C=4.0` 导致 100% 全开槽；后续纯加性阈值 `bias_loop / bias_slot` 限幅 `±3.5` 又在无 `1/sqrt(d_in)` 缩放的 `w_loop / w_b` 强 CE 梯度下双双触底 `-3.5`、`99.7%` token 锁死 `R=8`（现已按 `h == 0` 修复单头分母，并升级为 `1/sqrt(d_in)` 缩放 + `C=6.0` + `b_loop / b_slot` 内置 `tanh` + 乘性原始-对偶影子价 `lambda_loop / lambda_slot` + `stopgrad` 零主干污染）；
10. **地雷 B（已踩）：在 `with torch.no_grad():` 块内写 `if torch.is_grad_enabled():`（恒为 `False`）**：导致训练期深度/跳核控制器的步内统计条件恒假，在 **18,000 步内产生 0 次更新**、控制器完全失灵（现已强制在进入任何 `with torch.no_grad():` 前预先捕获 `grad_enabled = torch.is_grad_enabled()`）；
11. **地雷 C（已踩）：`L5` 跨轮重复建槽 + 未包整轮 `grad_ckpt` 引发 `9.47 GiB` 激活泄漏（`743机` GPU 1 OOM）**：`B=8, T=4096, R=8` 下残留 `296` 份 `(B, 4096, 512)` BF16 激活导致显存顶到 `30.13/31.36 GiB` 崩机（现已通过 `slot_compress_kv` / `slot_attend_cached` 单次压缩复用与整轮 Core `grad_ckpt(..., use_reentrant=False)` 零精度损失根治）。
