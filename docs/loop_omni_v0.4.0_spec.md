# Loop-Omni v0.4.0（纯残差自适应循环 · 无滑窗三级记忆 · 稀疏自更新睡眠）架构设计规格书

> **文档状态**：**`v0.4.0` 正式封板（Phase 0 实证定稿 + Tier-1 超长上下文入库 + RTX 5090 500M 九臂消融终版 `tier1_32k_p341_v2` [`8137e36`, 西北 B `A70机` `2×5090 DDP` `1.84 h` / `6,633 s` 全场最快、约 `¥11.6`, 峰值 `17.998 GiB`, `DONE_RC=0`] 验收归档 + 向 `v0.5.0` 演进的双根因物理洞察定稿；架构收口：`3+4+1` 单金字塔 `7 KDA+ : 1 SlotMHA` 令情景记忆显存/内存再砍半、1L 纯读出 Coda 零查询、主干锁定 `anchor_orth_decay = 0.0` 纯残差、正版 Kimi Linear `KDA+`、`A0_stat`/`A0_copy` 与真 5 步 Polar Express、`sm_89`/`sm_120` 全核 `0B` spill；全三级记忆门控零学习型参数、零记忆 STE、零 PI：L1 同段相邻词步进方差 `k_var_ema` 在线几何凝聚 `||k_t - k̄_open||_2 / σ_{k,h} > τ_cold`〔初值 `1.0`〕、L2 同头相邻闭合槽步进方差 `slot_var_ema` 在线几何凝聚 `c ∈ [4, 32]` + 单标量 `page_disp (σ_p)` `GaussMax` 选页〔初值 `1.0`〕、Cold→Hot 精确 `VOI = logsumexp(lgt_needle) - lse_hot > τ_bw`〔单金字塔 `T_bw = 25.5`〕；全网仅保留 1 个学习型标量门控 `LoopGate`〔保留 `R ∈ [0, 8]`，严格拆分 `r=0` 仅 `h` 与 `r>=1` `[h, dh, rel_dh]` 独立 EMA 球面标准化 + 可学正标量 `α_loop = softplus(raw_alpha_loop)` 初值 `0.35` + `tanh` 外有界非正线性深度斜率 `w_depth = -1.2·σ(w_meta[0])` 与独立有界 `r=0` 截距 `b_r0 = 2·tanh(w_meta[2]/2)` + `b_ctrl_loop=+1.6` + 包络 KKT 影子价 `λ_loop` + `w_beta_loop`〕；精确总唯一参 `211,830,213` = 清醒 `200,013,751` + 睡眠双翼 `11,816,462`）**。  
> **演进脉络**：承接已完成 20B 预训（`step 40,690`, `val_bpb = 0.8921`, `225be10`）与本地 RTX 4060 Ti 诊断的 [`../archived/docs/loop_omni_v0.3.0_spec.md`](../archived/docs/loop_omni_v0.3.0_spec.md)（已归档源码 [`../src/legacy/loop_omni_v3.py`](../src/legacy/loop_omni_v3.py)）；历史 `50M` 与 `8.3B` 档案保留于 [`../archived/docs/loop_omni_infinity_master_spec.md`](../archived/docs/loop_omni_infinity_master_spec.md)。现行 `v0.4.0` 与旧代架构已彻底解耦：共用原语收敛至 [`../src/layers_common.py`](../src/layers_common.py)，现役 5 个 NVRTC 核共用统一运行时 [`../src/_nvrtc_runtime.py`](../src/_nvrtc_runtime.py)，语料预处理公共原语抽入 [`../src/corpus_prep.py`](../src/corpus_prep.py)，主训练配置 [`../configs/loop-omni-200m-v0.4.0-20b.json`](../configs/loop-omni-200m-v0.4.0-20b.json) 指向本机 27 桶长书多模态语料 `data/derived/loop-omni-v0.4.0-books-mm`。

---

## 一、核心哲学：一条法则统领全网，用减法干掉冗余与补丁

### 1.1 `v0.3.0` 20B 实战结论（留什么、砍什么）
`v0.3.0`（`198.98M` 总参 / `~36M` 单遍激活，`5× RTX 5090` 训 `18.33 h` ≈ `￥286`）实测结果：
- **已验证（保留）**：① 纯文本 `val_bpb = 0.8921`（领先旧基线 `d12-10b` `0.0922 bpb`），0 红线、0 泄密；② 循环真降损（`R=1→4` 砸 `-0.290 bpb`，门控自发学出收敛权重 `w_loop_meta = [-0.792, +1.389]`）；③ 双统一影子价真会看难度分工（刷水文本 `SlotMHA` 关掉 `99%` 槽、95.5% 视觉块 `R=0` 跳核且保住 `vis_reach = 1.584`）；④ `SlotMHA` 推理旋钮丝滑（非重复单文档 6 位大海捞针 `552/1k/2k` 全中，`3,440 tok` 拧 `slot_bias = +2.0` 救回全中）。
- **已暴露（`v0.4.0` 彻底根除）**：
  1. **`c_r = 2p - 1` 步长劫持 + `InfiLoop` 冗余**：`LoopGate` 把停机概率当成残差步长乘数，训练期压成 `0.08–0.30`，推理期一拧 `loop_bias_offset` 即推飞隐态（`+0.5` 炸至 `1.349`）；内层 `InfiLoop` 又叠了第二道多余缩放；
  2. **`L1` `4096` 滑窗拐杖**：覆盖整条训练序列，削弱 `SlotMHA` 长程压力并引入人工大窗超参；
  3. **缺少跨日内生进化闭环**：扁平单级槽扛不住单日千万 token；外挂冻主干查表只能当玩具，外挂 15 条手工持续学习规则盲拧权重又会“紧了训不动、松了飞起来”；
  4. **现网代码暗病与碎片**：旧版 `src/legacy/kda_plus_nvrtc.py` 的 `v' = bw/(be+1e-6)*v` 导致 `explore` 位写梯度归零且 `k=4 DWConv` 前向泄污；任意 `T_run` 引发 `30 次/步` 同步与 `29.8 GiB` 碎片；无流式缓存致 4060 Ti 仅 `8.1 tok/s`。

### 1.2 `v0.4.0` 大一统原则与变更速查
**`3+4+1` 单金字塔（`7 KDA+ : 1 SlotMHA`，`L3` 唯一情景金字塔 + 1L 纯读出 Coda 零查询，10M 情景显存/内存再砍半）+ 记忆三级边界全归第一性原理几何与信息论（0 学习型记忆门控参、0 记忆 STE、0 PI）：L1 冷存按同段相邻词步进方差 `k_var_ema`（`σ_{k,h}`）归一化几何半径凝聚封槽、L2 热存按同头相邻闭合槽步进方差 `slot_var_ema`（`σ_{slot,h}`）归一化几何半径凝聚成页并以单标量 `page_disp` (`σ_p`) 做 `GaussMax` 极值路由、冷→热带宽按精确 `VOI` 信息价值按需拉取——三轴各自只用 1 个全网一阶标量阈值 `τ_{cold,hot,bw}` 稳控工作点并在推理期零训练直接响应 `(β_cold, β_hot, β_bw)`；全网仅保留唯一学习型标量门控 `LoopGate`（保留 `R ∈ [0, 8]`，严格拆分 `r=0` 仅 `h` 与 `r>=1` `[h, dh, rel_dh]` 独立 EMA 球面标准化 + 可学正标量 `α_loop = softplus(raw_alpha_loop)` 初值 `0.35` + `tanh` 外有界非正线性深度斜率 `w_depth` 与独立有界 `b_r0` + `tanh` 外一阶牛顿阈值 `b_ctrl_loop=+1.6` + 包络 KKT 影子价 `λ_loop` + `w_beta_loop`）——零独立滑窗层、零多余步长、零记忆 STE、零 PI 双积分振荡、零 64D AABB 尺寸劫持、零深度偏置挤占 `tanh` 与误锁 `R=0`、零外挂手工持续学习规则。**

| 维度 | `v0.3.0`（20B 已归档） | **`v0.4.0`（`3+4+1` 单金字塔 + 拆分 `r=0/r>=1` `LoopGate` + 相邻步进方差终极收敛定稿）** |
| :--- | :--- | :--- |
| **骨干序列算子与查表排布** | `5 KDA+` + `L1 滑窗` + `L5/L7 SlotMHA`；`DynPKM` 在 `L1末/L5末` | **`3+4+1` 单金字塔：`7 KDA+` (`L0–L2, L4–L6, L7`) + `1 套唯一三级 SlotMHA` (`L3`, `core[0]`) + `DynPKM` 前置 (`L1后 / L3后`)**（Coda `1L` 纯 `KDA+` 读出零查询，**零独立滑窗层**，情景记忆显存/内存再砍半） |
| **循环停机与传播（全网唯一学习型门控）** | `c_r = 2p - 1` + `InfiLoop` + 锚点阻尼 | **保留 `R ∈ [0, 8]` 的纯二元 `{0, 1}` 因果 EMA 球面 `LoopGate`（严格拆分 `r=0` 仅用 `h` 与 `r>=1` 用 `[h, dh, rel_dh]` 独立标准化统计 + 可学习正标量 `α_loop = softplus(raw_alpha_loop)` 初值 `0.35` + `tanh` 外有界非正线性深度斜率 `w_depth = -1.2·σ(w_meta[0])` 与独立有界 `b_r0 = 2·tanh(w_meta[2]/2)`，`w_meta=[0.0, 0.3, 0.65]` + `b_ctrl_loop=+1.6`）+ 对称梯形探针 STE + 标准 Pre-Norm 纯残差（锁定 `anchor_orth_decay = 0.0`）+ `tanh` 外一阶牛顿阈值 `b_ctrl_loop` + 包络 KKT 影子价 `λ_loop` + `w_beta_loop`**（彻底根除开局 U 型双峰与深度偏置推高 `b_ctrl_loop` 锁死 `R=0/R>=4` 的耦合病灶） |
| **近/中/远情景记忆（单金字塔零参步进方差统一）** | `L1 4096` 滑窗 + 单级学习型 `L1` 槽 + `L0` 原文 | **`L0`（固定 32 近距原词 + 64 历史展开）↔ `L1` 零参在线几何凝聚冷槽（`||k_t - k̄_open||_2 / σ_{k,h} > τ_cold`，`σ_{k,h}` 为同段相邻词步进方差 `k_var_ema`，`τ_cold` 初值 `1.0`，快慢 8 头自动均衡全活；保留平滑 `w_eff = σ(w_w(x_norm))`）↔ `L2` 零参在线几何凝聚热页（`||k_s - k̄_page||_2 / σ_{slot,h} > τ_hot`，`σ_{slot,h}` 为同头相邻闭合槽步进方差 `slot_var_ema`，`τ_hot` 初值 `1.0`，`c ∈ [4, 32]`，`l2_page_min_slots = 4`；每页仅存 1 标量 `page_disp (σ_p)` 配合 `GaussMax` 选页，彻底根治 64D AABB 尺寸劫持；关闭自适应时退化定长 `16` 槽同样用 `page_disp + GaussMax`）** |
| **冷→热带宽回查** | 无冷回查门控，每词硬拉 `L0` | **零参精确 `VOI` 信息价值拉取门（`lgt_needle(p) = log(M_p/c_p) + s_h·score_GM(q, p)` 加未闭合多词 `L1` 细槽同构项，`VOI = logsumexp(lgt_needle) - lse_hot > τ_bw`）**（零学习参、零 STE、零探索浪涌，单金字塔 `T_bw = T_comp · T_fetch · slots_per_fetch_ref = 25.5`，训练与推理统一按 `want_fetch` 跳过冷核） |
| **`SSMax` 与 `w_eff`** | `log(n_slots)` + `w_eff = b + (1-b)w` | **纯因果 token 计数 `log(N_vis)` + 独立纯 `w_eff = σ(w_w(x_norm))`**（去 `0.05` 地板，调高冷槽预算零温度/权重漂移） |
| **视觉 2D 几何** | 主干 `L1` 滑窗内 3D 交错 MRoPE 帧内双向 | **`VisionConvStem` 末尾单帧双向 `2D Axial RoPE` 注意力（`base=100`，去冗余 SwiGLU）**，不碰文本/音频，`L3` 唯一 `SlotMHA` 守纯 NoPE 纯因果 |
| **四维正交硬件预算调控与参数账本** | 仅双预算（无冷回查门控） | **3 条零训练步进方差/VOI 几何轴（`τ_cold·β_cold^0.5`、`τ_hot·β_hot^0.5`、`τ_bw + log(β_bw)`，训练期 3 个标量一阶稳控，Pareto 仅扰动 `β_compute`）+ 1 条训练 `LoopGate` 轴（`α_loop` + `w_depth/b_r0` + `w_beta_loop` 帕累托前沿）**；`3+4+1` 单金字塔（`7 KDA+ : 1 SlotMHA`）再净减 `289,798` 参，总参 **`211,830,213`**（清醒 `200,013,751` / 睡眠 `11,816,462`） |
| **睡眠进化（蝶形双翼全网教师）** | 无 | **对称双翼 `Sleep Prelude (2L 双向 1D-RoPE)` → 共享 `Core`（四项 `β_sleep=0.2` 折价自然停机与无损几何细化）→ `Sleep Coda (2L 双向 1D-RoPE)` → 5 头产出 `(h_teach, η_obs, η_distill, α_m[6], γ_m[6])`，经 `C=512` 分块解析 Softmax + `uint16` 锚定 KL + 路由加权稀疏命中质量与 `1/fan_in` μP 更新 6 组 `>=2D` 清醒矩阵增量 `δ`（`196,543,488` 参 / 136 张矩阵，清醒 `0` 算力）** |
| **流式状态、长上下文与提速** | 无增量解码缓存；任意 `T_run` 碎片；硬长度锁 | **完备 `LoopOmniV4State`**（`4+3·R_max = 28` 份 `KDA+` 态 + `DWConv` 尾缓冲 + 每圈 `last_active` 指针 + **`1` 套单金字塔**步进方差 L1/L2 几何凝聚与 `GaussMax + VOI` 增量池，与 NVRTC 批前向 100% 严因果等价含 `R=0/skip_mm`）+ **Tier-1 超长上下文不断梯混训**（多路去相关流 + 原生零同步 `kda_carry_state` 兼容 5 档 `ckpt_mode` + 短微批/整本 `32k/64k` 长书 BPTT 混训 + `grid.x/y` 互换解除 `256k` 核上限）+ **`T_run` 256 对齐压实 + `VOI` 零探索跳过冷核 + `ckpt_mode = "deep3"`** |

```mermaid
flowchart LR
    subgraph W_IN["清醒输入 (多模态原始流, 3L Prelude 零滑窗)"]
        IMG["静态图 / 离线事件视频帧"] --> VSTEM["ConvStem + 2D坐标 + 单帧 2D-RoPE (base=100)"]
        AUD["12.5Hz 音频"] --> ASTEM["Audio 1D Conv"]
        TXT["SuperBPE-64k"] --> TNORM["Text Norm"]
        VSTEM & ASTEM & TNORM --> W_PRE["Waking Prelude (L0 KDA+ -> L1 KDA+ -> DynPKM #1 -> L2 KDA+) -> e_t & L0表"]
    end

    subgraph S_IN["睡眠输入 (清醒 0 算力, 免存原像素)"]
        S_RAW["白天统一流 e_t (文本uint16重算 / 多模态FP8缓存)"] --> S_PRE["Sleep Prelude (2L 双向 1D-RoPE, 残差恒等起步)"]
    end

    subgraph CORE["共享核心 Core (4L x R_t, R∈[0,8] 拆 r=0/r>=1 LoopGate + α_loop, 单金字塔)"]
        C_MIX["L3: 唯一三级 SlotMHA (步进方差 L1/L2 + GaussMax + 32近距, VOI按需拉冷) -> DynPKM #2 -> L4-L6: 3L KDA+"]
        C_FFN["Core 64x256 MoE (6组 >=2D 清醒矩阵原生承载全网睡眠增量 phi_0 + delta)"]
    end

    subgraph W_OUT["清醒输出 (1L 纯读出 Coda, 零情景查询)"]
        W_CODA["Waking Coda (L7: KDA+ [含极简 skip_mm q_zero_mask] + PC MoE) -> norm_f -> 文本输出"]
    end

    subgraph S_OUT["睡眠输出 (清醒 0 算力, 双向消歧与隐态教师)"]
        S_CODA["Sleep Coda (2L 双向 1D-RoPE) -> norm_sleep -> (h_teach, eta_obs, eta_dis, alpha_m[6], gamma_m[6])"]
        S_UPD["C=512分块Softmax + uint16锚定KL + 路由加权命中质量 -> 更新6组 >=2D 矩阵增量 delta -> 清热金字塔"]
    end

    W_PRE --> CORE --> W_CODA
    W_PRE -.->|"缓存 e_t (FP8)"| S_RAW
    S_PRE --> CORE --> S_CODA --> S_UPD
    S_UPD -.->|"零 OOM 隐态 Clairaut-JVP 元学习演化全网 6 组 >=2D 矩阵"| C_FFN
```

---

## 二、200M 参考账本：精确参数与 1M–10M 清醒存储账

### 2.1 200M 参考档精确参数总账（`3+4+1` 单金字塔按现网代码口径核算至个位）
沿用 64/16 对齐维度：`V = 65,536`（复用 [`../assets/tokenizer/superbpe-64k/tokenizer.json`](../assets/tokenizer/superbpe-64k/tokenizer.json)，`tie_embeddings = True`）、`d = 512`、`H = 8`、`d_h = 64`、`kda_rank = 128`、`d_raw = 128`。在全几何记忆金字塔已净删 `17,780` 脆弱记忆门控参的基础上，`3+4+1` 将冗余 `L6` Coda `SlotMHA`（`1,611,824`）替换为 `Prelude L2 KDA+`（`1,322,024`）并新增 2 个标量（可学 `raw_alpha_loop` 与 `w_loop_meta[2]` 独立 `r=0` 截距），再净减 **`289,798`** 参。**总唯一参数 `211,830,213`（`211.83M`），非嵌入 `178,275,781`（`178.28M`）**；其中清醒路径占 **`200,013,751`（`200.01M`）**，睡眠双翼 **`11,816,462`（`11.82M`）**，6 组睡眠可塑矩阵 **`196,543,488`（`196.54M` / `136` 张 `>=2D` 矩阵）**，清醒期 **0 FLOPs、0 延迟**：

| 模块分区 | 详细构成 | 总参数量 | 占比 |
| :--- | :--- | ---: | ---: |
| **绑定词表 `wte/lm_head`** | `[65536, 512]` | `33,554,432` | `15.84%` |
| **视觉前端（仅图触发）** | `ConvStem (1,070,048)` + `2D坐标 MLP (33,600)` + `1L 单帧双向 2D-RoPE 注意力 (1,312,776)`（已砍冗余 SwiGLU） | `2,416,424` | `1.14%` |
| **音频前端（仅音触发）** | `12.5 Hz` 2 层因果 `1D Conv` | `980,224` | `0.46%` |
| **`KDA+`（7 层）** | `L0, L1, L2` (Prelude) + `L4, L5, L6` (Core) + `L7` (Coda 纯读出)（每层 `1,322,024`；正版 Kimi Linear 耦合 `β` + `a_log`） | `9,254,168` | `4.37%` |
| **唯一全几何三级 `SlotMHA`（1 层）+ 共享 `L0`** | `L3` (`core[0]`：`1,611,824`，含主干 MHA+Gate `1,311,752` + 保留平滑 `w_w 4,104` + `ssmax_gamma 8` + L0 微注意适配器 `295,960`；**0 学习型记忆门控参**) + 全局 `W_raw_mqa (65,600)` | `1,677,424` | `0.79%` |
| **Prelude/Coda MoE（4 层）** | `3L` Prelude + `1L` Coda：`1×512 共享 + 8×384 Top-2`（每层 `5,509,120`） | `22,036,480` | `10.40%` |
| **Core MoE（4 层）** | `1×1536 宽共享 + 64×256 Top-4`（每层 `27,590,656`） | `110,362,624` | `52.10%` |
| **静态事实表 `DynPKM`** | `2×192² = 36,864 槽, val=512, topk=8`（全局共享 1 份，前置挂载于 **`L1` 后与 `L3` 后**） | `19,711,490` | `9.31%` |
| **睡眠蝶形双翼（清醒 0 FLOPs）** | `Sleep Prelude`（`2L` 双向 1D-RoPE 块 `5,773,312`）+ `Sleep Coda`（`2L` 双向 1D-RoPE 块 `5,773,312` + `norm_sleep 512` + 5 睡眠教师控制头 `W_teach 262,144 + w_obs 513 + w_distill 513 + w_plast 3,078 + w_decay 3,078 = 269,326` = `6,043,150`） | `11,816,462` | `5.58%` |
| **块 Norm、唯一学习型 `LoopGate`、`α_loop` 与 `w_β,loop`** | `8×4` 块 Norm（`16,384`）+ 顶层 6 Norm（`3,072`）+ `w_loop (1,024)` + `w_loop_meta[3]` + `raw_alpha_loop (1)` + `raw_w_beta_loop (1)`（`b_ctrl_loop / τ_{cold,hot,bw} / λ_loop` 为一阶持久化缓冲） | `20,485` | `0.01%` |
| **★ 唯一总参数** | **非嵌入 `178,275,781` (`178.28M`) + 词表 `33,554,432`（清醒侧 `200,013,751` / `200.01M`，睡眠侧 `11,816,462` / `11.82M`）** | **`211,830,213`** | **`100.00%`** |

*(单 token 清醒活跃非嵌入算力：`R=0` 文本 `~14.66M`、`R=1` `~36.60M`、`R=4` FLOPs 等效 `~102.40M`，且单金字塔免去 Coda 二次全长检索并将情景显存/内存再砍半。`NorMuon` 6 组精确分账：`enable_sleep=False` (`200,013,751`) 为 `muon_pc=63t/28,901,376`、`muon_core=55t/115,638,272`、`adamw_embed=1t/33,554,432`、`adamw_ctrl=25t/1,181,952`（含 `w_loop / w_w / w_beta / router / dyn_pkm / coord_mlp`）、`adamw_nodcy=147t/1,863,351`（含 `w_loop_meta[3] / raw_alpha_loop / raw_w_beta_loop / sink_sigma / ssmax_gamma / theta_raw / beta0 / beta1` 及 Norm/Bias/Conv）、`adamw_mem_table=1t/18,874,368`；`enable_sleep=True` (`211,830,213`) 另增睡眠侧至 `muon_pc=95t/40,435,712`、`adamw_ctrl=30t/1,451,264`、`adamw_nodcy=176t/1,876,165`。未来跨越小模型容量墙按同构放大至 `500M–1B (d=768–1024)` 或 `8.3B-A1.3B (d=2048)`。)*

### 2.2 1M / 5M / 10M 清醒工作记忆与运行态硬件账
设 `L1` 步进方差几何凝聚稳态压缩比 $\rho_1 = 1/8$、`L2` 步进方差几何凝聚稳态目标开页率 $\rho_2 = 1/16 = 0.0625$（$c_p \in [4, 32]$，综合 `1/128`；推理期零训练直接通过 $\tau_{\text{hot}}\cdot\beta_{\text{hot}}^{0.5}$ 动态调节常驻页密度）。在单标量 `page_disp` ($\sigma_p$, `4 B`，每页仅 BF16 **`276 B`** / FP8 **`148 B`**) 令单套热显存近减半的基础上，`3+4+1` 移除冗余 `L6` 查询改为**全网仅保留 `L3` 唯一 `1` 套情景记忆金字塔**，使 **`L2` 热显存与 `L1` 冷存内存再直接砍半**（累计较旧双金字塔 AABB 热显存暴降 **`73.9%`**！）；`KDA+` 按 `4 + 3·R_max`（`28` 份）计 `3.50 MiB`（加 `0.25 MiB` `DWConv` 尾缓冲 = `3.75 MiB`）；6 功能组全网睡眠增量 `δ` 在睡醒后经 `merge_sleep_delta_` 直接原位合并进清醒权重并刷新 BF16 影子（清醒期 `0 MiB` 额外推理显存，离线落盘快照约 `~375 MiB` BF16 / `~188 MiB` FP8）：

| 规模与清醒长度 | `KDA+` & `DWConv` 态 (VRAM，睡眠 `δ` 已合并零开销) | **`L2` 单金字塔常驻 VRAM (均值 `1/128`, 单标量 `σ_p`, BF16/FP8)** | **`L1` 单金字塔细槽池 (RAM, BF16/FP8)** | `L0` 共享原文池 (RAM, BF16/FP8) |
| :--- | :---: | :---: | :---: | :---: |
| **200M · `1M` tok** | `3.75 MiB` | **`16.5 / 8.8 MiB`** *(双金字塔 `32.9 / 17.6`)* | **`0.25 / 0.13 GiB`** *(双金字塔 `0.50 / 0.26`)* | `0.24 / 0.12 GiB` |
| **200M · `5M` tok** | `3.75 MiB` | **`82.3 / 44.1 MiB`** *(双金字塔 `164.5 / 88.2`)* | **`1.25 / 0.65 GiB`** *(双金字塔 `2.50 / 1.30`)* | `1.19 / 0.60 GiB` |
| **200M · `10M` tok** | `3.75 MiB` | **`164.5 / 88.2 MiB`** *(双金字塔 `329.0 / 176.4`)* | **`2.50 / 1.30 GiB`** *(双金字塔 `4.99 / 2.61`)* | `2.38 / 1.19 GiB` |
| **8.3B · `10M` tok** *(2 Core Slot×16头, `1/256`)* | `~40 MiB` | **`0.62 GiB / 329 MiB`** *(原 3 Slot `0.93 GiB / 494 MiB`)* | `4.99 GiB` *(FP8)* | `2.38 GiB` *(FP8)* |

*(诚实带宽说明：在 RTX 4060 Ti 8GB 上，短/中程全显存常驻时 `T=1` 增量解码可达 **`80–150+ tok/s`**；在 `10M` 极限长度下，配合 §3.4.5 零参精确 `VOI` 拉取门让 `80%–90%` 普通词纯走热显存、**零 PCIe 冷拉取**，再叠加单标量 `page_disp` 将常驻热页 HBM 读流量近减半，显著压低端到端显存与总线带宽下界。)*

---

## 三、核心模块精确数学规格

### 3.1 多模态前端：视觉单帧双向 `2D Axial RoPE`（横向/竖向分半旋转）
删除主干 `L1` 滑窗后（且 `95.5%` 视觉 token 会 `R=0` 跳核），将图像 2D 空间理解收口在视觉前端，**文本与音频 0 经过**：
1. **局部特征与归一化坐标**：4 层 `3×3/s2` `ConvStem` + `1×1 Conv (384→512)`（任意分辨率右/底最小补齐至 `16` 倍数，配 `max_pixels` 上限；离散事件视频流显式传入每帧元数据 `(H_p, W_p)`）产出网格特征；叠加轻量 2D 归一化坐标 `MLP([y/max(H_p-1, 1), x/max(W_p-1, 1), log(H_p/16), log(W_p/16)])`（防 `H_p=1` 除零 `NaN` 且以 16 网格中心化），将全局方位感融进特征内容，避开后续 NoPE 压槽相位抵消。
2. **单帧双向 `2D Axial RoPE` 注意力层（无冗余 SwiGLU）**：1 层 Pre-Norm 双向 MHA（`H=8, d_h=64`，掩码严格限 `frame_id_i == frame_id_j`，出前端即进 `L0 MoE`）。每头 `32` 对复平面平分——前 `16` 对按**竖向 $y$** 旋转，后 `16` 对按**横向 $x$** 旋转，采用视觉适配基数 **`base = 100.0`**（使全部 16 组频段在 `16–64` 网格上充分活跃，避免 `base=10000` 废掉后半频段）：
   $$\operatorname{RoPE}_{2\text{D}}(q;\, y, x) = \big[\, R(y \cdot \omega)\, q_{0 : d_h/2} \;;\; R(x \cdot \omega)\, q_{d_h/2 : d_h} \,\big], \qquad \omega_k = 100^{-2k/(d_h/2)}$$
   点积只依赖精确二维相对位移 $(\Delta y, \Delta x)$，原生支持任意长宽比与动态分辨率。
3. **音频/视频/词表**：音频沿用 `12.5 Hz (80ms)` 1D Conv；视频沿用离线抗抖帧差事件流（`2–8 FPS`，每 `4s` 关键帧，并可按需把帧内相对时间戳融入视频元数据）；三模态进 `L0` 前各自过独立 `AnchorRMSNorm`；严格复用 `SuperBPE-64k` 既有 256 个控制槽。

### 3.2 纯二元残差自适应循环 `LoopGate`（保留 `R ∈ [0, 8]` · 拆分 `r=0/r>=1` 统计 · 可学 `α_loop` · 一阶牛顿 `b_ctrl_loop` + 包络 KKT）
彻底砍掉 `c_r = 2p - 1`、`InfiLoop`、PI 对偶积分器与 `loop_bw_coupling`，Phase 0 实证锁定 **`anchor_orth_decay = 0.0` 纯 Pre-Norm 残差（$h_{\text{in}} = h^{(r)}$）**，并在 `tier1_32k_geo_v4` (`d66e5e4`) 实证复盘后完成针对 `r=0` 分布失配的精微升级——**保留 `R ∈ [0, 8]`（使模型训熟后能把视觉背景/简单词自然放回 `R=0` 省算力），同时彻底根除开局 `R=0 / R=8` U 型双峰与前 700 步 `31%–54%` 文本/`99%` 视觉误跳核**：
1. **严格拆分 `r = 0` 与 `r >= 1` 标准化统计 + 可学习小初值 `α_loop`（`r = 0..R_max-1`, `R_max = 8`，输入全经 `stopgrad` 隔离主干，批前向与 `step_decode` 逐字等价）**：
   - `tier1_32k_geo_v4` 暴露：当 `r = 0`（尚未进 Core，$\Delta h \equiv 0, \text{rel\_dh} \equiv 0$）与 `r >= 1` 混用同一组 `loop_x_mean_ema / loop_z_{mean,var}_ema` 且硬编码 `1.5×` 缩放时，未训练的随机投影在步 1 即被放大出极端 `±` 值，造成前 700 步 `31%–54%` 文本与 `99%` 视觉被误踢进 `R=0` 并造出 `R=0 / R=8` U 型双峰。
   - **根治设计（`w_loop_meta[3]` + `raw_alpha_loop`，0 新增矩阵参）**：沿用 `w_loop = BF16Linear(2d, 1, bias=False)`（`1,024` 参）拆前后半段 $w_h = w_{\text{loop}, :d}$、$w_{\Delta h} = w_{\text{loop}, d:}$；可学习正标量 $\alpha_{\text{loop}} = \operatorname{softplus}(\text{raw\_alpha\_loop})$（初值 **`0.35`**，归入 `adamw_nodcy`）；在 `tier1_32k_p341`（`b2ba910`）实测发现把 `w_loop_meta[0]·log(1+r)` 塞在 `4·tanh(·/4)` 内部会导致 `w_loop_meta[0]` 负向漂移、倒逼 `b_ctrl_loop` 飙至 `+2.76`（进而顺带锁死共享 `b_ctrl_loop` 的 `r=0` 令视觉/音频被顶上 `R=2.00` 抢走文本预算，且 `R=0` 与 `R>=4` 双双锁 `0%`）后，将 `w_loop_meta` 扩为 3 标量 **`[raw_w_depth, w_rel_dh, raw_b_r0]`**（初值 **`[0.0, 0.3, 0.65]`**，配 **`b_ctrl_loop = +1.6`**、`raw_w_beta_loop → 1.0`）：
     - **有界非正线性深度斜率（置于 `tanh` 之外）**：$w_{\text{depth}} = -1.2\,\sigma(w_{\text{meta},0}) \in (-1.2, 0)$（初值 **`-0.60`/步**），确保 `4·tanh(α·z_std/4)` 永远居中于零点、永不被深度项挤入饱和区，且严格非正保证睡眠外推 `R → 16` 必然停机、有界 `-1.2` 防止深度斜率跑飞淹没内容信号；
     - **有界独立 `r=0` 首次入核截距（置于 `tanh` 之外）**：$b_{r0} = 2\tanh(w_{\text{meta},2} / 2) \in (-2, +2)$（初值 **`+0.628`**），与 `r >= 1` 的线性深度斜率彻底解耦，步 1 期望深度 `~4.1`（`R=0 ≈ 0%, R=8 ≈ 0%`），稳态 `b_ctrl_loop` 恒守 `~+0.55` 零漂移，同时保持 `R=0`（视觉/简单词跳核）与 `R=4..8`（难题词深思）双向畅通。
   - **严格分流持久化因果 EMA 缓冲**（随 checkpoint 完整保存/恢复，仅名义微批按 `rate = 0.05` 更新，替换旧混合 `loop_x_mean_ema / loop_z_{mean,var}_ema`）：`loop_h_mean_ema [d]`（全 `r >= 0`）、`loop_dh_mean_ema [d]`（仅 `r >= 1`）、`loop_rel_mean_ema ()`（仅 `r >= 1`）、`loop_z0_{mean,var}_ema ()`（仅 `r == 0`）、`loop_zr_{mean,var}_ema ()`（仅 `r >= 1`）：
   - **`r = 0`（首次入核判别，不碰 `dh / rel_dh` 与 `w_depth`）**：
     $$h_c = \operatorname{skip\_norm}(\operatorname{sg}(h_t^{(0)})) - \mu_h^{\text{ema}}, \qquad z_{\text{raw}}^{(0)} = \sqrt{d}\left\langle \frac{h_c}{\|h_c\|_2 + 10^{-6}},\; \frac{w_h}{\|w_h\|_2 + 10^{-6}} \right\rangle$$
     $$z_{\text{std}}^{(0)} = \frac{z_{\text{raw}}^{(0)} - \mu_{z_0}^{\text{ema}}}{\sqrt{\max(v_{z_0}^{\text{ema}},\, 10^{-4})}}, \qquad s_{t,0}^{\text{raw}} = \alpha_{\text{loop}}\,z_{\text{std}}^{(0)}$$
     $$u_{t,0} = 4\tanh\!\left(\frac{s_{t,0}^{\text{raw}}}{4}\right) + b_{r0} + b_{\text{ctrl,loop}} - w_{\beta,\text{loop}}\,\log\beta_{\text{compute}}, \qquad p_{t,0} = \sigma(u_{t,0})$$
   - **`r >= 1`（深思续算判别，融合真实增量 $\Delta h$ 与相对变化 `rel_dh`，深度项置 `tanh` 之外）**：
     $$h_c = \operatorname{skip\_norm}(\operatorname{sg}(h_t^{(r)})) - \mu_h^{\text{ema}}, \quad \Delta h_c = \operatorname{soft\_floor\_norm}(\operatorname{sg}(\Delta h_t^{(r)})) - \mu_{\Delta h}^{\text{ema}}, \quad \text{rel}_c = \log(1 + \operatorname{sg}(\text{rel\_dh}_t^{(r)})) - \mu_{\text{rel}}^{\text{ema}}$$
     $$z_{\text{raw}}^{(r)} = \sqrt{d}\left\langle \hat{h}_c,\, \hat{w}_h \right\rangle + \sqrt{d}\left\langle \widehat{\Delta h}_c,\, \hat{w}_{\Delta h} \right\rangle + w_{\text{meta},1}\,\text{rel}_c, \qquad z_{\text{std}}^{(r)} = \frac{z_{\text{raw}}^{(r)} - \mu_{z_r}^{\text{ema}}}{\sqrt{\max(v_{z_r}^{\text{ema}},\, 10^{-4})}}$$
     $$s_{t,r}^{\text{raw}} = \alpha_{\text{loop}}\,z_{\text{std}}^{(r)}, \qquad u_{t,r} = 4\tanh\!\left(\frac{s_{t,r}^{\text{raw}}}{4}\right) + w_{\text{depth}}\,(r - 1) + b_{\text{ctrl,loop}} - w_{\beta,\text{loop}}\,\log\beta_{\text{compute}}, \qquad p_{t,r} = \sigma(u_{t,r})$$
   - 无论模型宽度 `d = 256..4096`、处于随机初态还是对齐终态，`r = 0` 与 `r >= 1` 的 $z_{\text{std}}$ 均各自精确保持 **`mean = 0, std = 1`**，`4·tanh(α·z_std/4)` 始终以零为中心在线性区工作（零深度饱和、零 U 型双峰）；
   - **`b_ctrl_loop`、`w_depth·(r-1)`、`b_r0` 与 `lb_tensor` 均置于 `tanh` 之外，且 `b_ctrl_loop` 移出 AdamW**：$\partial u_{t,r}/\partial b_{\text{ctrl,loop}} \equiv 1$，彻底终结 AdamW 符号积分与 PI 级联产生的双积分极限环以及深度偏置推高 `b_ctrl_loop` 造成的跨模态/跨圈锁死；$w_{\beta,\text{loop}} = \operatorname{softplus}(\text{raw\_w\_beta\_loop}) > 0$ 为全网唯一可微 `w_β` 标量；推理期若显式传入 `loop_bias_offset` 则直接替代 $-w_{\beta,\text{loop}}\log\beta_{\text{compute}}$。
2. **朴素 STE 死因与对称梯形探针 STE（$\varepsilon = 0.05$）+ Horvitz-Thompson 修正**：
   - **为何朴素 STE 必塌至 `depth → 0`**：记单步残差损失为 $f(m) = \mathcal{L}_{\text{CE}}(h + m\Delta h)$。① **`f'(1) ≈ 0` 盲区**：当 `Core` 学到接近最优残差步长 $m^* \approx 1$ 时 $f'(1) \approx 0$（$m^* = 0.85$ 时甚至 $f'(1) > 0$ 反号！），朴素 STE 在 `want = 1` 仅在 $m = 1$ 处采导数 $f'(1)$，完全看不见省掉该步的真实损失增量 $f(0) - f(1)$，导致任意正影子价 $\lambda_{\text{loop}} > 0$ 都会单向把门控打死；② **`explore` 零 `Core` 梯度假死**：旧版 `want = 0` 探索位恒取 $m_{\text{fwd}} = 0$，使 $\partial \mathcal{L}_{\text{CE}}/\partial z = m_{\text{fwd}}\cdot \partial \mathcal{L}_{\text{CE}}/\partial h_{\text{next}} \equiv 0$，一旦深度跌落 `Core` 权重即永久失去训练信号、再无力翻盘。
   - **对称梯形探针 STE（Symmetric Trapezoidal Probe STE）**：令 `want` $= (p_{t,r} \ge 0.5) \land \text{alive\_valid}_{t,r}$，训练期对两个决策分支施加对称两端探针（推理期退化为纯二元 $m_{t,r} = \mathbb{I}[\text{want}]$）：
     - **`want = 1` 分支**：$1-\varepsilon = 95\%$ 走正常激活 `keep_normal`（前向 $m_{\text{fwd}} = 1$、续传至下圈 `next_keep = 1`，STE 缩放 $s_{\text{STE}} = \frac{0.5}{1-\varepsilon}$）；$\varepsilon = 5\%$ 走探针跳过 `probe_skip`（仍进核计算残差以产出端点导数，但前向 $m_{\text{fwd}} = 0$ 且本步停传 `next_keep = 0`，STE 缩放 $s_{\text{STE}} = \frac{0.5}{\varepsilon}$）；
     - **`want = 0` 分支**：$1-2\varepsilon = 90\%$ 彻底跳过不进 `Core`（$s_{\text{STE}} = 0$）；$\varepsilon = 5\%$ 走 `explore_0`（单步试跑、前向 $m_{\text{fwd}} = 0$，缩放 $s_{\text{STE}} = \frac{0.5}{\varepsilon}$）；$\varepsilon = 5\%$ 走 `explore_1`（单步试跑、前向 $m_{\text{fwd}} = 1$ 但不续传 `next_keep = 0`，缩放 $s_{\text{STE}} = \frac{0.5}{\varepsilon}$，**让 `Core` 权重即便在 `want = 0` 下也永久获得真实反传梯度**）。
   - **精确离散边际增益定理与 Horvitz-Thompson 校正**：
     $$m_{t,r} = \Big(\operatorname{sg}(m_{t,r}^{\text{fwd}}) + s_{\text{STE}}\,\big(p_{t,r} - \operatorname{sg}(p_{t,r})\big)\Big)\cdot \mathbb{I}[\text{alive\_valid}_{t,r}]$$
     $$\mathbb{E}\!\left[\frac{\partial \mathcal{L}_{\text{CE}}}{\partial p_{t,r}}\right] = \frac{1}{2}\big(f'(0) + f'(1)\big) = f(1) - f(0) + O\!\left(\|\Delta h\|^3\right)$$
     无论 `want = 1` 还是 `want = 0`，梯形求积对任意二次曲率（含 $m^* = 1.0 / 0.85 / 0.30$）均解析精确等于真实离散边际收益 $f(1) - f(0)$。同时因 `probe_skip` 每圈按概率 $\varepsilon$ 提前中止存活，训练期第 $r$ 圈的预算损失项与策略深度统计统一乘以 **Horvitz-Thompson 逆概率权重 $w_{\text{HT}}(r) = (1 - \varepsilon)^{-r}$**，确保深度均值与误差严格无偏。
3. **标准 Pre-Norm 纯残差步进与 `3+4+1` 单金字塔“先查后想”主干排布**：令 $z_t^{(r)} = \text{Core}_4(h_t^{(r)})$，严格按 **`L3 (唯一 SlotMHA + MoE) → DynPKM #2 (带 L3 检索增量 Δz = z - h_in 查静态百科) → L4–L6 (3L KDA+ + Core MoE；6 功能组全网 `>=2D` 清醒矩阵原生承载睡眠增量 δ)`** 顺序执行（前置 `3L` Prelude 按 **`L0 (KDA+ + MoE) → L1 (KDA+ + MoE) → DynPKM #1 → L2 (KDA+ + MoE) → e_t`** 充分抽象后再写 `e_t`；`1L` 纯读出 Coda 按 **`L7 (KDA+ + PC MoE) → norm_f → lm_head`** 收口输出，零 `SlotMHA` 查询，每层标准残差）：
   $$\Delta h_t^{\text{step},r} = m_{t,r}\,\big(z_t^{(r)} - h_t^{(r)}\big), \qquad h_t^{(r+1)} = h_t^{(r)} + \Delta h_t^{\text{step},r}, \qquad h_t^{\text{post\_core}} \leftarrow h_t^{\text{post\_core}} + \Delta h_t^{\text{step},r}$$
   - `keep_normal` 前向恒有 $m^{\text{fwd}} \equiv 1$（即 $h^{(r+1)} = z^{(r)}$），推理调节 $\beta_{\text{compute}}$ 或 `loop_bias_offset` 只改临界位 `0↔1`、绝不扭曲已激活步幅度，且与固定 `R` 共享同一流形；
   - 主干已由 Phase 0 5090 千步 `live-Core` 消融**实证锁定 `anchor_orth_decay = 0.0` 纯残差**（Core 输入直接为 $h_{\text{in}} = h^{(r)}$，彻底删去 `v0.3.0` 回退 `0.5*(h + e)` 的隐式锚点拉回）；梯度与 §3.6 闭式包络 KKT 影子价 $\hat{\lambda}_{\text{loop}}^*$ 直接竞争（**彻底砍掉 4 套 PI、`loop_bw_coupling` 越轴劫持与 `mu_loop_mod[3]` 人为保底补贴**）；小模型 4 步收益耗尽属正常边界，不人为强迫深循环。

### 3.3 全主干 `7` 层正版 `KDA+`（`L0–L2, L4–L6, L7` — 严格对齐 Kimi Linear KDA 原论文 arXiv:2510.26692）
在 `3+4+1` 单金字塔拓扑下，全网共配置 **`7` 层 `KDA+`**（`Prelude 3L: L0, L1, L2`、`Core 3L: L4, L5, L6`、`Coda 1L: L7`）与 **`1` 套唯一三级 `SlotMHA`**（`Core 首层 L3`）：`Prelude` 以 3 层 `KDA+`（`L1` 后插 `DynPKM #1` 经 `L2` 消化）构建高语义密度锚点 `e_t`；`Core` 每圈先 `L3 SlotMHA + DynPKM #2` 再过 3 层 `KDA+` 深推；`Coda` 仅留 1 层纯读出 `L7 KDA+ + PC MoE`（对 `R=0` 跳核多模态词 `skip_mm = (modality_id != 0) & (~entered_real_0)` 仅在 `L7 KDA+` 传极简 `q_zero_mask` 更新状态、跳过 Coda MoE，纯文本或全活时零开销）。在保留 `k=4` 因果 `DWConv + SiLU`、post-conv FP32 L2-norm `q, k`、FP32 三角 WY 求逆、Sigmoid 输出门与有界惊喜度 $\tilde{\eta}_{t,h} \in [0, 1]$ 基础上，完整修复 4 处偏离正版 KDA 论文的根因 Bug 及 2 处 `v0.4.0` 探索位 Bug：
1. **正版无跨度上限衰减门控（Mamba2/KDA 参数化）**：砍掉旧版 `logsigmoid(w_a2(silu(w_a1 x)) + a_bias)` 的 `103` 词初始半衰期硬顶与反向梯度消失（`2k` 词跨度梯度萎缩至 `3.35e-4`），回归正版 Kimi Linear KDA 衰减公式（`w_a2(w_a1 x)` 无中间 `SiLU`）：
   $$\log\alpha_{t,h,i}^{\text{base}} = -\exp\!\big(\operatorname{clamp}(a_{\log,h},\, -6,\, 6)\big)\cdot \operatorname{softplus}\!\big((W_{a2} W_{a1} x_t)_{h,i} + a_{\text{bias},h,i}\big)$$
   其中 $a_{\log,h} \in [0, \ln 16]$（线性分布覆盖 $1\times$–$16\times$ 时间尺度），$a_{\text{bias},h,i} = \operatorname{softplus}^{-1}(\operatorname{LogSpace}(0.001, 0.1))$，第 0 步半衰期平滑覆盖 **`0.43–693` 词**且无跨度上限、`a_log` 具备尺度不变梯度（`a_log` 与 `a_bias` 归入 `adamw_nodcy (wd=0)`）；
2. **连续词零额外扣血（修 `dn_skip=1` 锁死 `14.3` 词半衰期 Bug）**：将跳核额外衰减改为严格按多跳步数计费 $\Delta n_{\text{extra}} = \max(\Delta n_{\text{skip}} - 1,\, 0)$，常规连续文本（$\Delta n_{\text{skip}} = 1$）对 $w_n$ 严格产生 **`0.0`** 衰减与 `0.0` 梯度，仅 Core 真实跳核时才按跳步数额外衰减；
3. **耦合正版 Delta-Rule `β ∈ (0, 1)`（修解耦 `β_e=1.0, β_w=0.5` 破不动点 Bug）**：砍掉解耦的 `w_beta_e / w_beta_w`，回归单一耦合 $\beta_{t,h} = c_t\,\sigma((W_\beta x_t + b_\beta)_h) \in [0, 1)$（`b_beta = 0` 初值 `0.5`），严格保持 Delta-Rule 恒等不动点 $(1-\beta)\hat{v} + \beta v = v$，同时每层再省 `4,096` 参；
4. **`c_t=0` 幽灵探针词完全状态不变性**：令 $\log\alpha_{t,h,i} = \mathbb{I}[c_t \ge 0]\cdot c_t\cdot(\log\alpha^{\text{base}}_{t,h,i} - \operatorname{softplus}(w_t)\Delta t_{\text{phys}} - \operatorname{softplus}(w_n)\Delta n_{\text{extra}})$（同步在 Core 中通过 `cummax` 按前一个真活跃词 `m_fwd > 0.5` 计算 `prev_real_idx`、`dt_phys`、`dn_skip` 与 `reset_mask`），使 `explore_0 / probe_skip` 幽灵词既不衰减 $S$、不触发伪文档重置、不劈裂真实词间距，又保留 `c_t=0+` 处精确右导数 STE 梯度；
5. **保留 `explore` 双项写梯度与 `DWConv` 防泄污**：WY 块右端直算 **`rhs = β_w · v - β_e · v_init`** 保留 `explore` 位完整 STE 梯度；Core `L4–L6` 在进 `k=4` 因果深度卷积前将 `explore` 位输入乘 `m_fwd` 置零隔离。

### 3.4 单金字塔零滑窗三级 `SlotMHA`（`L3` 唯一层：0 学习型记忆门控参 · L1/L2 局域相邻步进方差 · `GaussMax` · 精确 `VOI` · 纯计数 `SSMax`）
`tier1_32k_geo_v4` (`d66e5e4`) 实证：`L6`（原 Coda `SlotMHA`）在共享全局方差下被饿死至 `0.016`（热页 `0.0003`）近乎空转，模型仍跑出 `-0.1553` 反超 `fixed_l2` 的 `64k` 长文本净降——直接证明循环架构下 **Coda 纯读出无需第二套情景金字塔**。现将全网收敛为 **`L3`（Core 首层 `core[0]`）唯一 `1` 套三级 `SlotMHA`**：单圈 `r=0` 进 Core 即把情景记忆交给 `DynPKM #2` 与 `L4–L6` 整整 3 层深推，深圈 `r>=1` 复用同一套纯净 `e_t` 预压缩池多次检索，情景记忆显存/内存再砍半且全三层保持**纯 NoPE、100% 纯因果、0 学习型记忆门控参、0 记忆 STE、0 PI**：

0. **L1 与 L2 各自独立的局域相邻步进方差因果 EMA（$\sigma_{k,h}$ 与 $\sigma_{\text{slot},h}$，0 可训练参、0 核改动）**：
   - 旧版全局中心方差把长程话题漂移混入局部步长尺度，容易导致慢变头/层被误判饿死。现 `SlotPyramidAttentionV4` 删去不再需要的 `k_mean_ema`，改维护 2 个相互独立的持久化步进方差缓冲（名义步按 `rate = 0.05` 经 `post_step()` 单次融合 `all_reduce` 更新）：
     - **L1 同段相邻词步进方差 `k_var_ema [H]`**（初值 `2·d_h`，匹配各向同性随机键 $\mathbb{E}[\|k_t - k_{t-1}\|_2^2] = 2 d_h$）：在 `prepare_kv_cache` 累计同文档同模态相邻词步进平方和 `_step_k_step_sq_sum [H]` / `_step_k_step_cnt ()`，给出 $\sigma_{k,h} = \sqrt{\max(\text{k\_var\_ema}_h,\, 10^{-4})}$，供 L1 在线几何凝聚封槽使用；
     - **L2 同头相邻闭合槽步进方差 `slot_var_ema [H]`**（初值 `2·d_h`）：在 `prepare_kv_cache` 拿到闭合 L1 槽 `slot_k [S, d_h]` 后纯 GPU 零 `.item()` 累计同头同文档相邻闭合槽步进平方和 `_step_slot_step_sq_sum [H]` / `_step_slot_step_cnt [H]`（兼容 CUDA Graph `valid_eff` 边界），给出 $\sigma_{\text{slot},h} = \sqrt{\max(\text{slot\_var\_ema}_h,\, 10^{-4})}$，传入 `l2_pack_pages_v4` 与流式 `ingest_tokens / ingest_step` 供 L2 凝聚切页使用；
   - 两级均按各自每头的局域相邻步进尺度将变化点检测无量纲化，**快头与慢头天生自动均衡全活**，全网 `τ_cold` 与 `τ_hot` 初值同步统归干净无量纲 **`1.0`**！

1. **`L0` 共享原文层（固定 `32` 近距原词 + 独立 `64` 历史展开，零独立滑窗层）**：
   - `Prelude` 出口经全局 $W_{\text{raw\_mqa}}$ 写入共享 `k_raw, v_raw [N, 64]`；
   - `L0` 微注意包含两个严格互斥的因果集合：① **紧邻当前查询的最近 `W_local = 32` 个原词**（严格守因果且 `doc_id[j] == doc_id[t]`，无条件直读、路由偏置恒 `0`）；② 两跳检索命中的 **`top-K_1` 历史 `L1` 细槽原文**（仅取 `pos < t - 32`，`ExpandScore` 按单位词注意力密度 `alpha / len` 排序，每查询上限 `64` 词，`G=10` 合并访存，零未来泄题）+ `15% Raw-Drop`。

2. **`L1` 零参数步进方差在线几何凝聚细槽（冷存 `1/8` · 8 头全活 · 保留平滑 `w_eff` · 砍 `M_1` 硬上限）**：
   - 彻底删除 `w_b, w_eta0, w_eta1, w_s, b_slot` 与 Merge-STE 闭态 `50×` 衰减陷阱；仅保留平滑无 STE 的词元重要性权重 **`w_eff = σ(w_w(x_norm))`**（让混合槽内水词自动压至 `~0.001`、调高预算零权重漂移）。
   - 由 `slot_cohesion_seal_v4`（1 warp / `(b, h)`，`< 24` regs / `0B` spill，与流式 `ingest_step` 逐位等价）按严因果在线欧氏半径凝聚封槽：对每个 `(b, h)` 维护当前开放槽加权键均值 $\bar{k}_{\text{open}} = k_{\text{sum}} / m_{\text{sum}}$，当 `forced = (t == 0) || doc_change || mod_change` 或
     $$\frac{\|k_t - \bar{k}_{\text{open}}\|_2}{\sigma_{k,h}} > \tau_{\text{cold,eff}}, \qquad \tau_{\text{cold,eff}} = \tau_{\text{cold}} \cdot \beta_{\text{cold}}^{0.5}$$
     （若显式传 `slot_bias_offset` 则 $\tau_{\text{cold,eff}} = \tau_{\text{cold}}\exp(-0.5\cdot\text{slot\_bias\_offset})$）即开新槽，否则并入当前槽。语义连续的刷水/重复段自然合并为单槽（无人工 `M_1` 强切），话题/实体拐点立刻开新槽，且 **8 个快慢头自然均衡全活、推理调节 $\beta_{\text{cold}}$ 零训练严格单调生效**！

3. **`L2` 零参数步进方差在线几何凝聚章页 + 单标量 `page_disp` (`σ_p`) `GaussMax` 选页（热存 `1/128` · 热显存再砍半 · 彻底根治 64D AABB 尺寸劫持）**：
   - 彻底删除 `w_page_k, w_page_m, w_page_cos, b_page`、`page_k_min / page_k_max` 与 `l2_pack_bwd_ste_kernel`（0 参数、0 STE、0 Routing KL、0 预算梯度淹没）。
   - **在线几何凝聚切页（`l2_cohesion_seal_kernel`，1 warp / `bh`，`< 24` regs / `0B` spill）**：当 `enable_adaptive_l2_pages = True` 时，对每头闭合 `L1` 槽流扫描维护当前未闭合页加权键均值 $\bar{k}_{\text{page}}$ 与槽数 $c \in [c_{\min}, c_{\max}] = [4, 32]$（`l2_page_min_slots = 4` 防 1–3 槽碎片页、`l2_page_max_slots = 32` 锁死 $O(1)$ 冷拉尾延迟）；满足文档切换、$c \ge c_{\max}$，或 $c \ge c_{\min}$ 且
     $$\frac{\|k_s - \bar{k}_{\text{page}}\|_2}{\sigma_{\text{slot},h}} > \tau_{\text{hot,eff}}, \qquad \tau_{\text{hot,eff}} = \tau_{\text{hot}} \cdot \beta_{\text{hot}}^{0.5}$$
     （若显式传 `page_bias_offset` 则 $\tau_{\text{hot,eff}} = \tau_{\text{hot}}\exp(-0.5\cdot\text{page\_bias\_offset})$）即切开新页；关闭自适应时退化为固定 `l2_page_size = 16` 打包。仍严格守恒因果闭合位 `page_close_pos[p]`（保证并行 prefill 与流式 `step_decode` 逐位等价、零未来泄题）。
   - **100% 严格质量守恒 + 单标量页内键散布 `page_disp` ($\sigma_p$) + `GaussMax` 极值选页**：在 `l2_pack_reduce_kernel` 既有单遍归约中同步产出每页**仅 1 个标量** `page_disp` ($\sigma_p$)：
     $$M_p^{(2)} = \sum_{s \in p} m_s^{(1)}, \quad \bar{k}_p^{(2)} = \frac{1}{M_p^{(2)}}\sum_{s \in p} m_s^{(1)}\bar{k}_s^{(1)}, \quad \bar{v}_p^{(2)} = \frac{1}{M_p^{(2)}}\sum_{s \in p} m_s^{(1)}\bar{v}_s^{(1)}, \quad \sigma_p = \sqrt{\max\!\left(0,\; \frac{\sum_{s \in p} m_s^{(1)}\|\bar{k}_s^{(1)}\|_2^2}{M_p^{(2)}} - \|\bar{k}_p^{(2)}\|_2^2\right)}$$
     $$\operatorname{score}_{\text{GM}}(q, p) = q^\top \bar{k}_p^{(2)} + \frac{\|q\|_2}{\sqrt{d_h}}\,\sigma_p \sqrt{2 \ln c_p}$$
     **物理与硬件双重跃升**：① 消除 64D AABB $O(d_h)$ 维数灾难与异质页长尺寸劫持（仿真中 8 头平衡 + 凝聚切页 + `GaussMax` 的 `recall@4` 从旧 AABB 的 `0.0713` 跃升至 **`0.984`** 逼近上帝 Oracle）；② 每页删除 `2×d_h` 的 `[k_min, k_max]` 仅存 1 标量 `σ_p`，**热 L2 显存与 `l2_hot_fwd_kernel` HBM 读流量直接近减半**！

4. **单 Softmax 精确合并两跳 + 纯 token 计数 `SSMax`（全模态 100% 精确、零温度漂移）**：
   - `l2_hot_read_v4` 按 $\operatorname{score}_{\text{GM}}(q, p)$ 选出 `top-K_2` 历史已闭合 `L2` 页（$\text{page\_close\_pos}[p] < q_{\text{tok}}$；`4k` 预训练设 `l2_top_pages = 4`，`1M–10M` 推理零参数调升至 `16`）；当需要展开冷存时，在**同一个 Softmax** 内将这 `top-K_2` 页的粗槽项直接替换为其精确 `L1` 子槽（再拼上全部未闭合尾页的已闭合 `L1` 细槽与开放尾槽），并按单位词密度 `ExpandScore`（含 `alpha / len`）选出 `top-K_1 = 4..8` 进入 `L0` 微注意；
   - **纯计数 `SSMax`**：$\text{scale}^{\text{ss}}_{t,h} = \frac{1 + \gamma_h^{\text{ss}}\log(\max(1, N_{\text{vis}}(t)))}{\sqrt{d_h}}$，其中 $N_{\text{vis}}(t) = t - \text{doc\_start} + 1$，与开槽率/开页率/预算完全解耦。

5. **零参数精确信息价值拉取门 `VOI`（冷→热跨层带宽，0 学习参、0 STE、0 探索浪涌）**：
   - 彻底删除 `w_fetch, w_ent, b_fetch` 与探索 STE，改由 `l2_hot_fwd_kernel`（及流式 `attend_step`）顺手直接算出**精确信息价值 `VOI`**（`l2_hot_read_v4` 返回 3 元组 `(o_hot, voi_score, top_page_idx)`）：
     - 对选中的每张 `top-K_2` 闭合 L2 页 $p$，估算其内部最锐单槽的极值 logit：
       $$\operatorname{lgt}_{\text{needle}}(p) = \log\!\left(\frac{M_p^{(2)}}{c_p}\right) + \text{scale}_{t,h}^{\text{ss}}\cdot\operatorname{score}_{\text{GM}}(q, p)$$
     - 对全部未闭合的多词 L1 细槽 $s$（$\text{slot\_ends}[s] < q_{\text{tok}} \land \text{len}_s \ge 2$），用同构公式计算 $\operatorname{lgt}_{\text{needle}}(s) = \log(M_s / \text{len}_s) + \text{scale}_{t,h}^{\text{ss}}\cdot\big(q^\top \bar{k}_s + \frac{\|q\|_2}{\sqrt{d_h}}\,\sigma_s\sqrt{2\ln \text{len}_s}\big)$ 并维护最大值；
     - 汇总得冷池潜在针信号相对热显存总分布的对数信息增量：
       $$\operatorname{VOI}_{t,h} = \operatorname{logsumexp}\!\big(\{\operatorname{lgt}_{\text{needle}}(p)\}_{p\in\text{Top}K_2} \cup \{\max_s \operatorname{lgt}_{\text{needle}}(s)\}\big) - \operatorname{lse}_{\text{hot},t,h}$$
       $$\text{want\_fetch}_{t,h} = \big(\operatorname{VOI}_{t,h} > \tau_{\text{bw,eff}}\big) \land \text{valid}_{t}, \qquad \tau_{\text{bw,eff}} = \tau_{\text{bw}} + \log\beta_{\text{bw}}$$
       （若显式传 `bw_bias_offset` 则 $\tau_{\text{bw,eff}} = \tau_{\text{bw}} - \text{bw\_bias\_offset}$；无候选时 `voi_score = -20.0`）。
   - **训练与推理统一真跳过冷核**：因零 STE 零探索浪涌，前向直接用 `torch.where(want_fetch, o_full, o_hot)` 与 `torch.where(want_fetch, o_raw_full, o_local32)` 合并，仅对 `want_fetch == True` 的 `(q, h)` 触发冷 `L1/L0` 核（全 `False` 时 100% 跳过冷核，训练期同步加速！），彻底消灭旧 `FetchGate` `3/8` 死头塌缩与 `79%` 饱和。

### 3.5 Phase 3A：蝶形双翼 6 功能组全网睡眠教师与零 OOM 隐态 Clairaut-JVP（实现：`src/sleep_v4.py`）

单靠冻结主干仅改 `L5` 单层专家，在严格零漏题反事实考卷上自由度不足（实测 `0.0%`）；而朴素全网 NTP 统一学习率会在 1D 温度标量（如 `ssmax_gamma`）或混合层上剧烈震荡遗忘。因此 `v0.4.0` 正式采用**经本机 4 项零漏题 GPU 实测过关的 Phase 3A 6 功能组全网睡眠教师方案**（Phase 3B 主动 REM 造梦与 Outcome-RL 延至 200M+ 20B 预训跨过 `Pass@K > 0` 门槛后再独立验证启用）：

1. **拓扑无关 6 功能组矩阵分区与三类严格禁区（`classify_sleep_param_6grp`）**：
   - 将清醒主干可塑权重划为 6 个与层数无关的功能组：`routed_moe`、`dyn_pkm`、`mixers`、`shared_ffn`、`routers`、`embed`（`50M → 200M → 8.3B` 零改动扩展；200M `3+4+1` 现行口径共 **`136` 张 `>=2D` 矩阵 / `196,543,488` 参〔`196.54M`〕**：`routed_moe 24/119,537,664`、`dyn_pkm 7/19,710,976`、`mixers 72/10,878,976`、`shared_ffn 24/12,582,912`、`routers 8/278,528`、`embed 1/33,554,432`），增量统一表示为 $W = \phi_0 + \delta$（启动时 $\delta \equiv 0$，预训练基座 $\phi_0$ 永不衰减）；
   - **严禁进入 $\delta$ 的三类参数**：① **全部 1D 标量/温度/Norm/偏置**（`p.ndim < 2`，根除 `ssmax_gamma` 等 72× 梯度幅值引爆注意力）；② **全部 1D 深度卷积核**（`p.ndim == 3 and p.shape[1] == 1`，如 `q_conv/k_conv/v_conv`）；③ **唯一学习型 STE 预算控制器 `LoopGate`**（`w_loop / w_loop_meta[3] / raw_alpha_loop / raw_w_beta_loop`，`4` 张量 / `1,029` 参）与睡眠双翼及多模态前端；
   - **清醒期零开销**：睡眠双翼（`11.82M`）清醒期 **0 FLOPs**；睡醒后经 `merge_sleep_delta_` 原位合并进清醒权重并刷新 BF16 影子（或经 `apply_sleep_delta` 上下文无拷贝可逆挂载），全天 100% 走原生 NVRTC 融合核。

2. **第一幕：双向蝶形双翼产出隐态残差教师与 6 组塑性控制量**：
   - 沿用统一睡眠流 `Sleep Prelude (2L 双向 1D-RoPE，零残差恒等起步) → 共享 Core (doc_id=0, record_stats=False, β_sleep=0.2 自然停机) → Sleep Coda (2L 双向 1D-RoPE) → norm_sleep`，得双向终态 $h_t^{\text{sleep}} \in \mathbb{R}^d$；
   - 由 5 个轻量 FP32 控制头（总计仅 `269,326` 参，`sleep_w_teach` **严格零初始化**，优化器归入 `adamw_ctrl/adamw_nodcy` 防 NorMuon 首步跳变）产出逐词门控、组级塑性/衰减与隐态残差教师：
     $$\eta_t^{\text{obs}} = \operatorname{ReLU}(w_{\text{obs}}^\top h_t^{\text{sleep}} + b_{\text{obs}}) \ge 0,\qquad \eta_t^{\text{dis}} = \operatorname{softplus}_2(w_{\text{dis}}^\top h_t^{\text{sleep}} + b_{\text{dis}}) > 0$$
     $$\alpha_m = \alpha_{\max}\,\sigma\!\big((W_{\text{plast}}\,\bar{h}^{\text{sleep}} + b_{\text{plast}})_m\big),\qquad \gamma_m = \sigma\!\big((W_{\text{decay}}\,\bar{h}^{\text{sleep}} + b_{\text{decay}})_m\big),\qquad h_t^{\text{teach}} = \operatorname{sg}(h_t^{\text{wake}}) + W_{\text{teach}}\,h_t^{\text{sleep}}$$
   - **冷启与防死区双重保障**：① 教师分布 $q_t = \operatorname{softmax}(h_t^{\text{teach}} W_{\text{lm}}^\top)$ 与清醒学生 $p_t = \operatorname{softmax}(h_t^{\text{wake}} W_{\text{lm}}^\top)$ 采用**完全一致的温度 $T = 1.0$**，故第 0 步 $W_{\text{teach}} = 0 \implies q_t \equiv p_t,\; \mathrm{KL}(q_t \| p_t) \equiv 0.0$（零模糊损伤）；② $\eta_t^{\text{obs}}$ 用硬 ReLU 对废话词精确归零（防长序列废话稀释），$\eta_t^{\text{dis}}$ 用 `softplus(beta=2.0)` 彻底根治第 0 步 dead-ReLU 假死。

3. **第二幕：零 `[B,T,V]` 爆显存巩固（`C=512` 分块解析 Softmax + `uint16` 锚定 KL + 路由加权稀疏命中质量）**：
   - 令 $w_t^{\text{obs}} = \frac{\eta_t^{\text{obs}}}{1 + \sum_j \eta_j^{\text{obs}}}$、$w_t^{\text{dis}} = \frac{\eta_t^{\text{dis}}}{1 + \sum_j \eta_j^{\text{dis}}}$、$\eta_t^{\text{tot}} = \eta_t^{\text{obs}} + \eta_t^{\text{dis}}$、$s_{\text{chunk}} = \frac{\sum_j \eta_j^{\text{tot}}}{1 + \sum_j \eta_j^{\text{tot}}}$，内层巩固损失：
     $$\mathcal{L}_{\text{con}}(\theta) = \sum_{t=1}^{T} w_t^{\text{obs}}\,\mathrm{CE}(z_t(\theta), y_t) + \sum_{t=1}^{T} w_t^{\text{dis}}\,H(q_t,\, p_t(\theta)) + \lambda_{\text{anc}}\,s_{\text{chunk}}\,\mathrm{KL}_{\text{anc}}(\theta)$$
   - **恒定 `O(1)` 显存计算**：全程通过 `forward_waking_hidden_v4` 截获 $h_{\text{final}} \in \mathbb{R}^{B\times T\times d}$ **永不分配 `[B, T, 65536]` 全词表 logit 张量**；以 `C = 512` 分块解析计算 $\partial \mathcal{L}_{\text{con}}/\partial z_c = (w^{\text{obs}}+w^{\text{dis}})p_c - w^{\text{dis}} q_c - w^{\text{obs}} e_y$ 与 $\nabla_{W_{\text{lm}}}$，锚定池仅存 `uint16/long` 词 ID 按需重算 $h_{\text{base}}^{\text{anc}}$（`211.83M` [`211,830,213`] / `V=65,536` 在 8GB 4060 Ti 上峰值仅 `5.18 GiB`，`T=4096` 分块显存恒定 `384 MiB`）；
   - **路由加权稀疏命中质量与 `1/fan_in` μP 更新**：对 MoE 路由专家算 $M_e = \sum_{t \in \mathcal{I}_e} g_{t,e}\,\eta_t^{\text{tot}}$、DynPKM 槽算 $M_s = \sum_t w_{t,s}\,\eta_t^{\text{tot}}$、输入词表行算 $M_v = \sum_{x_t=v} \eta_t^{\text{tot}}$，对应单元有效写入质量 $s_u = \frac{M_u}{1+M_u}$（稠密矩阵取 $s_{\text{chunk}}$）；结合精确 μP 缩放 $c_{\text{fan}}(W) = 1 / d_{\text{in}}$（$m(W) \in \{0..5\}$）：
     $$\delta_W \leftarrow \big(1 - \gamma_{m(W)}\,s_u\big)\,\delta_W - \alpha_{m(W)}\,\frac{1}{d_{\text{in}}(W)}\,\nabla_W \mathcal{L}_{\text{con}}(\phi_0 + \delta)$$
     未命中专家/槽/词表行严格 $s_u = 0$ 零衰减，且全程用 `torch.autograd.grad` 绝不清空清醒主干 `.grad`（100% 兼容梯度累积与 DDP）。

4. **第三幕：零 OOM 冻结掩码隐态 Clairaut-Swap JVP 元反向与实测签收**：
   - 外层段 2（+ 可选旧数据防遗忘）产出清醒参数梯度 $u = \nabla_\theta \mathcal{L}_2(\phi_0 + \delta_{\text{new}})$，令方向 $v_W = \alpha_{m(W)} d_{\text{in}}^{-1} u_W$；
   - **冻结全部离散掩码**（MoE top-k、DynPKM top-k、几何 L1/L2 封槽封页掩码、L2 `top_pages`、VOI `want_fetch` 与 `LoopGate` STE）在原位 $\phi_0 + \delta_{\text{prev}} \pm h v$ 跑 2 遍 FP32 `no_grad` 隐态探针得 $dh = \frac{h_+ - h_-}{2h} \in \mathbb{R}^{B\times T\times d}$（`T=4096` 仅 `16 MiB`）与锚定标量导数 $c_{\text{anc}} = \frac{\mathrm{KL}_+ - \mathrm{KL}_-}{2h}$；
   - 由精确乘积法则 $dz_c = dh_c W_{\text{lm}}^\top + h_{\text{mid},c} V_{\text{lm}}^\top$ 分块合成 Clairaut 交换标量目标（叠加精确锚定项 $-\lambda_{\text{anc}} s_{\text{chunk}} c_{\text{anc}}$），一次性把二阶元梯度写入睡眠双翼与 5 个控制头，并同步反传 `sleep_budget_loss` 至 `LoopGate`；
   - **本机 RTX 4060 Ti 4 项零漏题实测签收**：① **真 NVRTC 隐态 JVP 验梯**：7/7 睡眠参数组符号全对，核心头相对有限差分误差 `0.89%–4.70%`；② **212M / 65k 显存压测**：`T=1024` 仅 `1.67s / 5.18 GiB`、step-0 `KL = 0.00e+00`；③ **严格单次出现零漏题反事实考卷（Bench 3A）**：准确度 **`40.6%`**（`p_right = 2.1× p_wrong`，晚间纠错权重为上午错题 `3.0×`，旧题保持 `93.8%`），而 `No-Sleep / 旧 L5-Only / Naive NTP / Anchored Naive` 全部为 **`0.0%`**；④ **真实 65k BPE 长文档 + 固定 8 篇旧文 20 晚（Bench 4）**：文档专属净记忆增益 **`+0.5019 nats`**、单晚旧文漂移 **`-0.2310`**、20 晚 `rel_norm` 稳控于 **`1.03%`**。

### 3.6 四维正交硬件预算：3 轴零训练一阶几何阈值 + 1 轴原对偶解耦 `LoopGate`（0 PI · 0 极限环）
彻底放弃容易与 AdamW 级联振荡的 4 套双积分 PI 控制器与脆弱记忆 STE，将四条硬件物理瓶颈严格归为两类最简原语——**3 条零参数一阶步进方差/VOI 几何阈值** + **1 条原对偶解耦 `LoopGate`**（`3+4+1` 单金字塔总参 **`211,830,213`**，零 `loop_bw_coupling`、零 `bw_page_surr`、零负乘子）：

| 物理硬件轴 | 控制原语与稳态目标 $T_k(\text{step})$ | `post_step()` 一阶无振荡更新（**完全解耦于 `lr_mult`**） | 推理四维正交旋钮（`β` 越大越省资源） |
| :--- | :--- | :--- | :--- |
| **算力（FLOPs / 延迟）** | **唯一学习型 `LoopGate`**（保留 `R∈[0,8]`，拆分 `r=0/r>=1` EMA 球面标准化 + 可学 `α_loop` 初值 `0.35` + `tanh` 外有界 `w_depth` / `b_r0` + 对称梯形 STE）；$T_{\text{comp}}: 4.0 \to \mathbf{2.5}$ 圈/词 | 灵敏度归一化牛顿阈值 `b_ctrl_loop`（初值 **`+1.6`**）+ 包络定理 Ratio-of-EMAs KKT 影子价 `λ_loop`（详见下方 §3.6.1） | $u_{t,0} = 4\tanh(s/4) + b_{r0} + b_{\text{ctrl,loop}} - w_{\beta,\text{loop}}\log\beta_{\text{compute}}$；$u_{t,r\ge 1} = 4\tanh(s/4) + w_{\text{depth}}(r-1) + b_{\text{ctrl,loop}} - w_{\beta,\text{loop}}\log\beta_{\text{compute}}$ |
| **冷存容量（RAM `L1` 细槽池）** | **零参步进方差在线几何凝聚** $\|k_t - \bar{k}_{\text{open}}\|_2 / \sigma_{k,h} > \tau_{\text{cold}}$；$T_{\text{cold}}: 0.35 \to \mathbf{0.125}$ (`1/8`) | $\tau_{\text{cold}} \leftarrow \operatorname{clip}\!\big(\tau_{\text{cold}}\exp(0.05\,e_{\text{cold}}),\, 0.05,\, 4.0\big)$（初值 **`1.0`**） | **零训练直接缩放** $\tau_{\text{cold,eff}} = \tau_{\text{cold}}\cdot\beta_{\text{cold}}^{0.5}$（`slot_bias_offset` 时乘 $\exp(-0.5\cdot\text{off})$） |
| **热存容量（VRAM `L2` 章页表）** | **零参步进方差在线几何凝聚 + `GaussMax`** $\|k_s - \bar{k}_{\text{page}}\|_2 / \sigma_{\text{slot},h} > \tau_{\text{hot}}$（$c_p \in [4, 32]$）；$T_{\text{hot}} = T_{\text{cold}}\cdot T_{\text{page\_rate}} = \mathbf{1/128}$ 页/词/头 | $\tau_{\text{hot}} \leftarrow \operatorname{clip}\!\big(\tau_{\text{hot}}\exp(0.05\,e_{\text{hot}}),\, 0.05,\, 4.0\big)$（初值 **`1.0`**，关闭自适应时冻结） | **零训练直接缩放** $\tau_{\text{hot,eff}} = \tau_{\text{hot}}\cdot\beta_{\text{hot}}^{0.5}$（`page_bias_offset` 时乘 $\exp(-0.5\cdot\text{off})$） |
| **跨层带宽（冷→热 PCIe 搬运当量）** | **零参精确 `VOI`** $\operatorname{logsumexp}(\operatorname{lgt}_{\text{needle}}) - \operatorname{lse}_{\text{hot}} > \tau_{\text{bw}}$；单金字塔 $T_{\text{bw}} = T_{\text{comp}}\cdot T_{\text{fetch}}\cdot (K_2 G_2 + 32 w_{L0}) = \mathbf{25.5}$ 槽当量/词/头（通用式 $\frac{T_{\text{comp}}+n_{\text{coda\_slot}}}{\max(1, n_{\text{slot}})} T_{\text{fetch}}\cdot\text{slots\_ref}$） | $\tau_{\text{bw}} \leftarrow \operatorname{clip}\!\big(\tau_{\text{bw}} + 0.15\,e_{\text{bw}},\, -10.0,\, 10.0\big)$（初值 `-1.5`） | **零训练直接平移** $\tau_{\text{bw,eff}} = \tau_{\text{bw}} + \log\beta_{\text{bw}}$（`bw_bias_offset` 时减 `off`） |

其中三轴相对误差统一定义为 $e_k = \operatorname{clip}\!\big(\frac{\bar{C}_k - T_k}{\max(T_k, 10^{-4})},\, -1,\, 2\big)$，全部步内统计连同 `k_var_ema / slot_var_ema`、拆分 `LoopGate` 统计、MoE 与 DynPKM 在 `post_step()` 的**单次融合 DDP `all_reduce`** 内完成归约；**全部一阶阈值更新均不乘 WSD `lr_mult`**，彻底根除退火末期跟踪失灵。

1. **`LoopGate` 原对偶彻底解耦（一阶灵敏度归一化牛顿阈值 `b_ctrl_loop` + 包络定理 Ratio-of-EMAs KKT 影子价 $\hat{\lambda}_{\text{loop}}^*$）**：
   - **职责 1（原问题可行性，严锁工作点 $C_{\text{comp}} = T_{\text{comp}}$）**：`b_ctrl_loop` 移出 AdamW（持久化标量缓冲，初值 **`+1.6`**，配 `w_loop_meta = [0.0, 0.3, 0.65]` → `w_depth=-0.60, b_r0=+0.628` 与 `α_loop = 0.35` 使步 1 期望深度 `~4.1` 且 `R=0 ≈ 0% / R=8 ≈ 0%`）且位于 `4·tanh(·/4)` 之外；在 `post_step()` 中利用前向解析灵敏度 $g_C = \frac{1}{BT\cdot T_{\text{comp}}}\sum_{b,t,r} p_{b,t,r}(1 - p_{b,t,r})\,\text{alive\_valid}\cdot w_{\text{HT}}(r)$ 执行一阶阻尼牛顿步（解耦于 `lr_mult`）：
     $$b_{\text{ctrl,loop}} \leftarrow \operatorname{clip}\!\left(b_{\text{ctrl,loop}} - \operatorname{clip}\!\left(\frac{0.06\cdot e_{\text{comp}}}{\max(g_C,\, 0.15)},\; -0.15,\; 0.15\right),\; -6.0,\; 6.0\right)$$
     闭环特征根严格锁死 $1 - 0.06 = 0.94$（$\zeta = \infty$ 严格一阶指数稳定、时间常数 `~16` 步、零超调、零双积分极限环）。
   - **职责 2（对偶平稳性，教 `w_loop / w_loop_meta` 分难易词 + 校准 `w_beta_loop`）**：在名义微批（`in_train_grad and record_stats`）分出纯 CE 支路 `u_r_ce = u_r + 0.0` 挂 1 行轻量 backward hook 累加纯 CE 标量梯度 $g_{\text{CE}} = -\sum \frac{\partial \mathcal{L}_{\text{CE}}}{\partial u_{r,\text{ce}}}$（`loop_budget_acc` 仅走独立的 `p_r_bud = sigmoid(u_r)`，故 hook 读数 100% 零污染且不进入 `grad_norm/grad_clip`），并累加加权灵敏度 $g_{C,w} = b_{\text{scale}}\cdot g_C$；在 `post_step()` 中以 **Ratio-of-EMAs** 闭合计算包络定理 KKT 影子价（无 PI 积分器、无 `dual_lr / kp` 调参、跨 200M→50B 天然与 CE 量纲 `1:1` 对齐）：
     $$\bar{g}_{\text{CE}} \leftarrow 0.85\,\bar{g}_{\text{CE}} + 0.15\,g_{\text{CE}}, \qquad \bar{g}_{C} \leftarrow 0.85\,\bar{g}_{C} + 0.15\,g_{C,w}, \qquad \lambda_{\text{loop}} = \operatorname{clip}\!\left(\frac{\bar{g}_{\text{CE}}}{\bar{g}_{C} + 10^{-4}},\; 0.0,\; 2.0\right)$$
     训练预算损失极简收敛为单一项 $\mathcal{L}_{\text{budget}} = \beta_{\text{compute}}\cdot \lambda_{\text{loop}}\cdot \frac{C_{\text{compute}}}{T_{\text{comp}}}$。
2. **精简帕累托前沿训练（`src/train.py`）**：
   - 因 `β_cold / β_hot / β_bw` 现为零训练一阶几何/VOI 阈值（推理期直接通过 $\tau_{\text{cold}}\beta_{\text{cold}}^{0.5}$、$\tau_{\text{hot}}\beta_{\text{hot}}^{0.5}$、$\tau_{\text{bw}} + \log\beta_{\text{bw}}$ 单调生效），**训练期 20% 帕累托采样仅随机采样 `beta_compute ∈ [0.2, 2.0]`**（用以校准全网唯一 `w_beta_loop`），`beta_cold = beta_hot = beta_bw = 1.0` 全程保持名义值，彻底消除训练期对记忆结构的无谓扰动与爆页尖峰！

### 3.7 完备流式状态包 `LoopOmniV4State`（泛化 `3+4+1` 单金字塔与 `R=0/skip_mm` 严等价）
统一封装流式状态 `LoopOmniV4State`，确保预填充与 `T=1` 增量解码（含 `R=0` 与 `skip_mm`）数值严格等价：
- `kda_states[n_kda_slots]` + `dwconv_buf[n_kda_slots, 3, 3d]`：泛化槽数 $n_{\text{kda}} = L_{\text{pre}} + L_{\text{coda}} + (L_{\text{core}} - 1)\cdot R_{\max}$（`3+4+1, R_max=8` 下共 `4 + 3·8 = 28` 份：`L0–L2` Prelude、`L7` Coda 各 `1` 份 + Core `L4–L6` 每圈 `r = 0..R_max-1` 各 `1` 份，200M 计 `3.50 MiB` FP32 矩阵态 + `0.25 MiB` `DWConv` 尾缓冲 = `3.75 MiB`）；
- `last_active_{pos, t_phys, doc_id}[R_max]`：按圈记录上次真活跃词的全局位置、时间戳与文档 ID，确保跨步停机时的精确 $\Delta n_{\text{skip}}$ 与跨文档强制重置（彻底杜绝文档切换在浅圈停机导致深圈混入旧文档脏态）；
- `pyramid[len(_slot_modules)]`（单金字塔下仅 **`1` 份**，即 `L3`）：增量 `L0/L1/L2` 池、`L1` 开放尾槽（用 `open_k_sum / open_m` 与 `k_var_ema` 步进标准差 $\sigma_{k,h}$ 判定 $\|k_t - \bar{k}_{\text{open}}\|_2 > \tau_{\text{cold,eff}}\sigma_{k,h}$）、`L2` 在线几何凝聚状态机（用 `slot_var_ema` 步进标准差 $\sigma_{\text{slot},h}$ 判定 $\|k_s - \bar{k}_{\text{page}}\|_2 > \tau_{\text{hot,eff}}\sigma_{\text{slot},h}$，`cnt >= c_min` 启用、`cnt == c_max` 必封页；每页仅存 `page_disp`，读侧执行 `GaussMax` 选页 + 精确 `VOI` 含未闭合多词槽同构项，与 NVRTC 批前向 100% 逐位等价）；及音频 `Conv1d` 尾缓冲；
- 全网 6 组睡眠增量 `sleep_delta` 与流式状态解耦，睡醒后经 `merge_sleep_delta_` 原位合并进权重并刷新 BF16 影子（或推理期通过 `apply_sleep_delta` / `--sleep-delta` 上下文可逆挂载），清醒期零额外推理开销。

### 3.8 Tier-1 长上下文不断梯混训与原生 `KDA+` Carry 架构
为打破固定 `4k` 短窗截断（使 `L2` 章页与 `KDA+` 长衰减门控在预训练期即直面 `32k/64k` 真实长程依赖），`v0.4.0` 在数据流、模型前向与训练调度三层原生落地 Tier-1 长上下文不断梯混训：
1. **解除前向硬长度锁**：删除 `LoopOmniV4Model.forward()` 中 `T > cfg.sequence_len` 的历史硬抛错——骨干全线纯 NoPE + `KDA+`，无绝对位置表，`t_phys / doc_id / frame_id` 与 `_effective_m_max(T)` 天然支持任意 `T >= 1`（`32k / 64k / 131k+` 零越界）。
2. **多路去相关流（`train.multi_lane_batch = true`）**：
   - `TokenStream(multi_lane=True)`（`src/dataloader.py`）与 `MMShardedDataset(multi_lane_text=True)`（`src/mm_dataloader.py`）为微批 `B` 条泳道在语料分片上维护均匀错开的独立文档游标，彻底消除单游标切片导致的同微批相邻行 `99.9%` 同文档相关性（Wave 2 消融 50M 单独贡献 `-0.0688 bpb` 且 0 FLOPs 成本）；
   - 每批同步返回设备/主机衔接掩码 `lane_continued [B]`（`bool`，标记该泳道本批首 token 是否无缝续接上批同文档且未换书/回绕），`state()` / `load_state()` 完整保存恢复全部泳道游标并支持 1–8 卡重分片与旧单游标 state 向后兼容。
3. **原生零同步 `kda_carry_state`（`train.kda_carry = true`，全 `ckpt_mode` 严格安全）**：
   - `LoopOmniV4Model.forward()` 新增可选入参 `kda_carry_state`、`kda_carry_mask`（`[B]` 设备张量，`True/1` 沿用对应行上批状态、`False/0` 按行清零，**全程零 `.item()` 主机同步**）与 `return_kda_carry: bool = False`（默认仍返 `(logits, loss)`，`True` 返 `(logits, loss, carry)`）；启用时按拓扑通用遍历采集全部 7 层 `KDA+`（`prelude.0/1/2`、`core.1/2/3` 按圈 `loops`、`coda.0`）末端 detached `(S, dwconv_state)` 写入 `self.last_kda_carry`，`sleep_delta` 递归转发同步透传；
   - 进入 `torch.utils.checkpoint.checkpoint` 包裹的 `_run_kda` / `_core_step_fn` 时，将已按 `kda_carry_mask` 掩码归零的 `(init_S, init_dwconv)` 作为**显式位置张量参数**传入重算闭包，且 `KDAPlusAttentionV4.forward` 在 `reset_mask` 为真时仍严格重置文档首 token 状态——实证 5 档 `ckpt_mode ∈ {none, kda, deep3, kda+deep3, all}` 在常规及压实变长 Core 下前反向完全等价、彻底杜绝 `CheckpointError`。
4. **短微批 + `32k / 64k` 整本长书精确 BPTT 混训（`LongBookLaneStream` + `_LongShortTokenScheduler`）**：
   - `src/sleep_books.py` 新增 `LongBookLaneStream`（兼容 `manifest.json + books_index.bin + tokens.bin` 及 `index.json + *.bin`，如合规长书库 `data/derived/loop-omni-v0.4.0-sleep-books` 或 Harvard IDI `Institutional Books 1.0` / Common Corpus 抽样），按 `(rank, world_size)` 整本分片并输出连续整本 `(x, y, doc_id, lane_continued)`（短书或书尾自动续接下一本并严格递增 `doc_id`，零跨书 target 泄漏），状态完整纳入 checkpoint；
   - `src/train.py` 通过 `_LongShortTokenScheduler` 严格守恒每步总 token 数与加权梯度/loss，按 `long_book_ratio`（200M-20B 默认 `0.25`，`long_seq_len = 32768`）在常规 `4k` 短微批流中混插整本长书精确 BPTT 微批（短流与长书流各自独立维护 `kda_carry_state`）；执行长书微批时自动按 `long_ckpt_mode = "all"` 临时切换全激活重算并在 `finally` 中恢复短微批 `deep3`，兼顾日常吞吐与单卡 `32k/64k` 显存安全。

---

## 四、零外依 NVRTC 内核流水线与热路径提速

严格守 `ctypes` 调 `nvrtc` + `nvcuda`（5 个现役 NVRTC 模块公共运行时统一收敛于 `src/_nvrtc_runtime.py`）、`local_spill_bytes == 0`、`c_void_p` 加载 `.cubin` 与严格 eager 对拍红线，并在 `v0.4.0` 落地以下 **7 项现网实装核升级与热路径优化**：
1. **`T_run` 256 对齐压实 + `VOI` 每头 `active_mask` L2/L0 冷拉取跳过**：Core 每圈按 `256` 向上对齐有效活跃槽宽（`T_run`）以大幅削减变长张量分配器碎片，配合 `VOI` 按头 `active_mask`（`want_fetch`）在训练与推理冷路径统一跳过未触发头的 `L2→L1` 两跳展开与 `L0` 历史原文拉取（注：每圈活跃计数读回同步与纯 GPU 侧 NVRTC 前缀和压实核列为后续优化项，现网不宣称零主机同步）；
2. **分层选择性激活重算 `ckpt_mode = "deep3"` + 长书微批临时切 `long_ckpt_mode = "all"`（32GB RTX 5090 20B 预训默认）**：常规 `4k` 微批保持前两圈 `r = 0, 1` 全速无重算、仅深圈 `r >= 2` 启用重算（`β_compute = 0.2` 深思批次峰值稳控 `~16 GiB`）；混入 `32k/64k` 长书 BPTT 微批时临时切 `all` 重算并于 `finally` 还原；
3. **DDP 通信瘦身与零通信确定性帕累托采样**：启用 `bf16_compress_hook` 压缩梯度通信，将 `post_step()` 中 `LoopGate`（拆分 `r=0/r>=1` 因果 EMA + 包络 KKT 统计）、单套 `SlotMHA`（`k_var_ema / slot_var_ema` + 冷/热/带宽统计）与 MoE/DynPKM 缓冲归约合并为 **1 次融合 `all_reduce`**；训练期帕累托采样采用基于 `(seed, step, mb_idx)` 的确定性全卡一致 RNG（仅采样 `β_compute`，`β_cold = β_hot = β_bw = 1.0` 保持名义值，零通信开销，长训于前 `min(500, max(1, warmup_steps // 2))` 步冷启后启用）；
4. **Coda `L7` 极简 `skip_mm` 跳过**：移除 Coda `SlotMHA` 压实/散射复杂度，仅对 `R=0` 跳核多模态词在 `L7 KDA+` 传 `q_zero_mask` 并跳过 `L7 MoE`；
5. **全几何三级 `SlotMHA` 核流水线（`slot_cohesion_seal_v4` + `l2_cohesion_seal_kernel` + 单标量 `page_disp` `GaussMax` + 精确 `VOI` + SMEM-tiled `l2_twohop_bwd_kv`）**：彻底删除学习型 `SlotGate/PageGate/FetchGate`、`page_k_min/page_k_max` 与 `l2_pack_bwd_ste_kernel`；新增极轻量的 `slot_cohesion_seal_kernel`（1 warp / `(b, h)`，`< 24` regs）与 `l2_cohesion_seal_kernel`（1 warp / `bh`，`< 24` regs）完成 L1/L2 严因果在线几何凝聚封槽/封页；`l2_pack_reduce_kernel` 在单遍归约内顺手计算每页单标量 `page_disp (σ_p)`，简化 `l2_pack_bwd_kernel` 仅对 `(k_mean, v_mean, m, log_m)` 精确反传；`l2_hot_fwd_kernel` 删去 `k_min/k_max` 加载（**热读取 HBM 流量直接近减半**），以 `GaussMax` 选页并同步产出精确 `voi_score`；训练与推理统一按 `want_fetch = (voi_score > tau_bw_eff) & valid_q` 跳过未触发冷核（零探索浪涌）；`4k` 预训练设 `l2_top_pages = 4`，`1M–10M` 推理零参数调升至 `16`；`δ` 睡眠更新全为标准大矩阵 BF16 GEMM，零异构小核；
6. **`grid.x / grid.y` 互换彻底解除 `256k` 序列长度核上限**：CUDA 硬件 `gridDim.y <= 65,535`，此前将 `n_q_blks`（块宽 4，对应 `65,535 × 4 ≈ 262k`）放在 `grid.y` 会锁死超长上下文上限。现已将 `src/slot_mha_v4_nvrtc.py` 中全部 4 个 `L2` 核（`l2_hot_fwd_kernel`、`l2_hot_bwd_q_kernel`、`l2_twohop_fwd_kernel`、`l2_twohop_bwd_q_kernel`）及 4 个 `L1` 反向核（`slot_attn_bwd_q_kernel`、`slot_attn_bwd_q_bf16_tc_kernel`、`slot_attn_bwd_kv_kernel`、`slot_attn_bwd_kv_bf16_tc_kernel`）完成 `grid.x / grid.y` 互换：`n_q_blks / n_slot_blks` 放 `grid.x / blockIdx.x`（上限 $2^{31}-1$），`BH` 放 `grid.y / blockIdx.y`，全量 `dh=64/128 × top_k=4/8` `.cubin` 维持 **`local_spill_bytes == 0`** 且已实测跑通 `T = 300,000` (`n_q_blks = 75,000 > 65,535`) 全链路前向+反向；
7. **`sm_120`（RTX 5090）全核 `0B` spill 收口与冷启动/优化器加速（`9dffa8b`、`c24e194`、`438c228`）**：
   - **`sm_120` `0B` spill**：在 `src/kda_plus_v4_nvrtc.py`（`kda_v4_qkv_dwconv_l2norm_bwd_kernel` 加 `__launch_bounds__(KDA_DH, 4)` 消 8B spill，`c24e194`）与 `src/slot_mha_v4_nvrtc.py`（`l2_hot_bwd_q_kernel` 加 `__launch_bounds__(128, 4)` 消 16B spill，`438c228`）精确压紧寄存器压力，达成 `sm_89`（4060 Ti）与 `sm_120`（5090）双代架构全核 **`0B` local spill**；
   - **冷启动先验与真 5 步 Polar Express（`9dffa8b`）**：新增 `src/init_priors.py`（`init_vocab_stat_prior` `A0_stat` 词频统计先验 + `init_copy_prior` `A0_copy` 抄写先验含 lag-1 `k_conv` 修正），同步将 `src/optim.py` `NorMuon` 升级为真 5 步 Polar Express 正交化系数表；
8. **Phase 0 实证核级暗病根治（FP32 + BF16 严格 eager 对拍全通）**：
   - **BF16 `slot_attn_bwd_kv_bf16_tc_kernel` `qsub` 循环 Bug 修复**：旧版 BF16 Tensor Core 反向核将 `TC_KV_BQ`（`dh=64` 为 `64` 行、`dh=128` 为 `48` 行）查询载入共享内存 `sh_Q / sh_dO` 后，仅执行了首块 `q = 0..15` 单次 `16`-行 MMA，静默丢弃了其余 **`75%`（`dh=64`）/ `66.7%`（`dh=128`）** 闭合槽 `dK/dV` 梯度；补齐 `for (int qsub = 0; qsub < q_cnt; qsub += 16)` 子块遍历后，闭合槽 BF16 反向对拍误差**收窄 `200×–925×`**（同步回填 `src/legacy/slot_mha_nvrtc.py`，前向 `0` 改动、100% 兼容 `v0.3.0` 权重）；
   - **`raw_mqa_micro_attn` `MAX_RAW_CAP = 96` 调度守卫修复**：匹配无滑窗 `L0` 固定 `32` 近距 + `64` 历史展开上限，将内核宏 `MAX_RAW_CAP` 扩至 `96`（`group_size = 10`，`10×96 = 960 ≤ 1024` 位图安全），并同步修复 Python 侧 `cap_tok = min(96, ...)` 与 `1 <= max_raw_tokens <= 96` 调度守卫，杜绝 `> 64` 静默截断或回退 eager；
   - **`KDA+ v4` 直接右端 `rhs = β_w·v - β_e·v_init`**：FP32/BF16 对拍通过，探索位 `|dβ_w|` 由 `v0.3.0` 的 `0.00000000` 恢复为完整真实梯度。

---

## 五、分期单因子验证路线与生死监控探针

### 5.1 五阶段验证路线与 Phase 0 实证签收
1. **Phase 0（已完结实证定稿 — 单测不变量 + 5090 千步诊断 + 本地 4060 Ti 400 步根治全通）**：
   - **单测与核级不变量全通**：`KDA+ DWConv` 探索位前向泄污由 `331.56` 降至 **`0.0`**；`SlotMHA v4` 的 `M_1 = ∞` 等价误差 `8.11e-6`、`slot_bias ∈ [-2, +4]` 切换漂移由 `v0.3.0` 的 `0.1404` 压至 **`1.10e-5`**（`12,796×`）、`L2` 包围盒最小上界余量 `+0.830`、`FetchGate 0↔1` 质量守恒误差 `1.8e-7`；单帧 `2D Axial RoPE (base=100)` 平移不变误差 `9.5e-7` 且 `H_p=1` 有限无 `NaN`；蝶形睡眠双翼端到端反传至 `Waking Prelude` 与 `φ_0` 全非零有限且清醒统计 `0` 污染。
   - **5090 千步 `live-Core` 消融（16.38M tok/臂）+ 本地 4060 Ti 400 步根治验收（6.55M tok/臂）实测总表**：

| 验证阶段与实验臂 | 关键配置 | `β=1.0` `val_bpb` (`d`) | 睡眠 `β=0.2` / 联合 `bpb` (`d`) | 稳态深度/开槽与核心实证结论 |
| :--- | :--- | :---: | :---: | :--- |
| **Test 0 二次解析证明** *(N=200k, ε=0.05)* | $m^* \in \{1.0, 0.85, 0.30\}$ | 真实 `-1.00 / -0.70 / +0.40` | 朴素 STE `@m=1`: `0.00 / +0.30 / +1.40` | **对称梯形 STE 测得 `-1.012 / -0.701 / +0.405`**（误差 `≤ 0.012`，彻底消除 `f'(1)≈0` 盲区与反号） |
| **5090 千步 · `naive STE` 诊断（4 臂）** | `anchor∈{0,0.25} × β∈{F,T}` | `1.916–1.953` (`0.001–0.007`) | `1.946–2.103` (`0.25–1.39`) | 朴素 STE + 无阻尼对偶致 4 臂 `λ_loop` 全砸至 `1e-5`、基线深度全部坍缩归零，定位出根因 |
| **5090 千步 `live-Core` · `V4_pure_no_beta`** | `anchor=0.0`, 无 `β` 抽样 | `2.0703` (`0.80`) | `2.1012` / `2.0507` (`7.09`) | 纯残差无 `β` 帕累托训练时，睡眠 `β=0.2` 退化 `+0.031 bpb` |
| **5090 千步 `live-Core` · `V4_pure_beta`** | **`anchor=0.0`**, `20% β` 抽样 | **`2.0582`** (`2.25`) | `2.0719` / `2.0054` (`7.96`) | **基线最优**（优于 `anc025` `-0.0246 bpb`），**锁定 `anchor_orth_decay = 0.0`**；同步暴露写死 `w_β=1.0` 致 `r=7` 活跃 `98.3%` |
| **5090 千步 `live-Core` · `V4_anc025_beta`** | `anchor=0.25`, `20% β` 抽样 | `2.0828` (`0.19`) | `2.0575` / `1.9885` (`6.41`) | 锚点拉回把隐态锁死为收缩不动点（$\cos_e \approx 0.79$），基线 `val_bpb` 明显逊于纯残差 |
| **4060 Ti 400 步 · `C0_old_naive_unsigned`** | 旧朴素 STE + 无阻尼 `λ_0=0.04` + 固定 `w_β=1` | `2.3395` (`0.48`) | `2.3557` / `2.3522` (`4.12`) | 后半程深度塌至 `0.48±0.14`（`λ_loop_base` 触底 `1e-5`），几乎退化为无核模型且睡眠反升 `+0.013` |
| **4060 Ti 400 步 · `C1_fixed_depth0_ref`** | 强制 `R=0` 纯 4 层参照 | `2.3400` (`0.00`) | `2.3400` / `2.3414` (`0.00`) | 无 Core 循环上限基准（`val_bpb = 2.3400`） |
| **4060 Ti 400 步 · `C2_v040_cured`（★定稿）** | **`anchor=0.0` + 梯形 STE + 临界阻尼 PI + `w_β`** | **`2.3280`** (`2.66`) | **`2.3332` / `2.3287`** (`7.38`) | **5/5 门禁全通**：后半程 `d=2.78±0.38`、`slot=0.111±0.016`、`λ_base=0.0268` 健康零振荡；领先 `C1` **`-0.0120 bpb`**、`β=0.7→0.5` 再降至 **`2.3252`**；学出 `w_β=(0.916, 0.962)`，睡眠联合稳守不炸 |

2. **Phase 1（已完结 RTX 5090 500M 九臂消融实测：`ctrl_4k` / `fixed_l2` / `plan_a_v1..v3` / `geo_v4` / `p341` / `p341_v2` 终版封板验收）**：
   - 在 RTX 5090 上通过 `scripts/run_v040_cloud_ablation.py`（已升级原生 `1–8` 卡 `torchrun` DDP）完成 **9 臂 × `499.91M` tok（`step 1907`, `batch_tokens=262,144`）** 严格对照（档案保留于 `runs/v040_ablation_500m/`）：

| 实验臂（`step 1907` / `500M tok`） | 训练配置 | 墙钟耗时 / 峰值显存 | 验证 `val_bpb` (`4k`) | 未见 `64k` 长书 `bpb` (`32k..64k` 桶) | `L2` 诊断 (`avg_page_slots` / `recall@4` / `tightness_gap`) | 核心实证结论 |
| :--- | :--- | :---: | :---: | :---: | :---: | :--- |
| **`ctrl_4k`** | 纯 `4k` + `kda_carry` + 固定 `L2` (`16` 槽) | `4.03 h` (`14,515 s`) / `18.10 GiB` | **`1.2293`** | `1.3307` (`1.3221`) | `16.00` / `0.1690` / `74.05` | 纯短窗对照组，64k 外推显著劣于长书混训；审计亦实锤 `SlotGate 1/8` 塌缩 |
| **`tier1_32k_fixed_l2`** | `25% 32k` 长书 BPTT + 固定 `L2` (`16` 槽) | `4.19 h` (`15,093 s`, `+4.0%`) / `17.99 GiB` | `1.2609` | **`1.1778`** (**`1.1673`**) | `16.00` / `0.1816` / `75.44` | **Tier-1 实锤完胜**：仅 `+4%` 耗时使 64k 暴降 `-0.1529 bpb`（`0k..1k → 32k..64k` 净降 `-0.1474`）；审计揭露其底层中招 `1/8` 单头塌缩 |
| **`tier1_32k_plan_a`** *(v1, `G_2_max=64`)* | `25% 32k` 长书 + 方案 A `PageGate` (`G_2_max=64`) | `7.05 h` (`25,386 s`, `1.68×`) / `18.06 GiB` | `1.2593` | `1.1888` (`1.1791`) | `63.88` / `0.1357` / `91.23` | 暴露 `PageGate` 噪底混入控率与 `IndexBackward0` 原子争用致全程 `1.68×` 变慢 |
| **`tier1_64k_plan_a`** *(v1, `G_2_max=64`)* | `25% 64k` 长书 + 方案 A `PageGate` (`G_2_max=64`) | `7.26 h` (`26,147 s`, `1.73×`) / `24.58 GiB` | `1.2631` | `1.1914` (`1.1804`) | `63.87` / `0.1450` / `100.21` | `64k` 相比 `32k` 仅 `+3%` 耗时，偶发 `beta_hot=0.2` 爆页尖峰 |
| **`tier1_32k_plan_a_v2`** *(`80b5c45`)* | `25% 32k` 长书 + `F.linear` 去原子 + `G_2_max=32` / `β_hot≥0.5` | `5.00 h` (`17,996 s`) / `17.99 GiB` | `1.2649` | `1.1824` (`1.1717`) | `31.98` (`L2=0.0/L6=0.156`) / `0.1113` / `84.24` | 耗时较 v1 直降 `-29.1%`；暴露无界内积饱和、`P/S` 错账致 `L2=0` 与加性 PI 负乘子 |
| **`tier1_32k_plan_a_v3`** *(`10bb2ce`)* | `25% 32k` 长书 + `3.0·<x̂,ŵ>` + `C_k/T_k` + `Log-PI` (`kp=1.0`) | `4.00 h` (`14,401 s`) / `18.74 GiB` | `1.2768` | `1.1907` (`1.1779`) | `12.12` (`pages/h=91.47`) / `0.0713` / `45.75` | 速度超越 `fixed_l2`，四路审计挖出 4 条根本结构病灶，促成全几何大统一重构 |
| **`tier1_32k_geo_v4`** *(`d66e5e4`, 500机)* | `25% 32k` 长书 + **全几何三级金字塔 (`GaussMax` + 精确 `VOI`) + 一阶牛顿/包络 KKT `LoopGate`** | `4.48 h` (`16,125 s`) / **`17.84 GiB`** (`alloc 15.15G`) | `1.2772` | `1.1970` (`1.1852`, 净降 **`-0.1553`** 反超 `fixed_l2 -0.1474`) | `16.36` (`8/8`头全活) / `0.1930` (`rec@8=0.3036`) / `4.42` | 全 `1,907` 步零饱和、零振荡、零 WSD 放飞、4 轴 Pareto 全单调、L2 GaussMax 8/8 头全活且 64k 长文本净降反超 `fixed_l2`；暴露 `r=0/r>=1` 混洗与 `L6` 饿死 2 条根因 |
| **`tier1_32k_p341`** *(`b2ba910`, 404机 `2×5090 DDP`)* | `25% 32k` 长书 + **`3+4+1` 单金字塔 + 步进方差 L1/L2 + 拆分 `r=0/r>=1` `LoopGate` + `α_loop`** | `1.86 h` (`6,681 s`, `2.41×` 提速, 峰 `95.7k tok/s`) / `20.02 GiB` (`alloc 16.42G`) | `1.2759` *(step 400 曾 `1.6685` 赢 `fixed_l2 1.6920`)* | `1.1874` (`0k..1k=1.3083`, `32k..64k=1.1746`) | `16.17` (`8/8`头均衡 `0.116/0.248`) / **`0.2716`** (**`rec@8=0.4386`**) / `4.92` | **`L2 GaussMax` 召回全 9 臂第一（`+40.7% vs geo_v4`, `+49.5% vs fixed_l2`, `3.81× v3`）**、4D Pareto `4/4` 全单调、`sat ≡ 0.0`、三模态 `active_rate=1.0`；并定位出最后一处门控偏置耦合病灶，交由 `p341_v2` 收口 |
| **`tier1_32k_p341_v2`（★`v0.4.0` 封板终版）** *(`8137e36`, 西北 B `A70机` `2×5090 DDP`)* | `25% 32k` 长书 + **`3+4+1` 单金字塔 + 步进方差 L1/L2 + `tanh` 外有界 `w_depth` & 独立有界 `b_r0` `LoopGate`** | **`1.84 h`** (`6,633 s`, **全 9 臂最快**, `¥3.14/卡时` ≈ `¥11.6`, 峰 `102.1k tok/s`) / **`17.998 GiB`** (`alloc 16.423G`, 降 `2.02G` 追平 `fixed_l2`) | **`1.2749`** *(step 400 `1.6595` 赢 `fixed_l2 1.6920` `-0.0325`，严胜 `p341/v3/geo_v4`)* | **`1.1841`** *(全几何/自适应 L2 最佳；**`0k..1k=1.3026` 刷新全 9 臂第一**，赢 `fixed_l2 -0.0121`；`32k..64k=1.1710`)* | **`16.67` (`8/8`头均衡 `0.1273/0.2500`) / `0.2626` (`rec@8=0.4205`) / `4.253`（全 9 臂最低）** | **`v0.4.0` 正式封板** (`DONE_RC=0`, `step_001907.pt` 留存西北 B AutoFS)：全 `1,913` 步 `sat ≡ 0.0000`、`b_ctrl_loop=+1.41`（较 `p341 +2.76` 大降）、`loop_w_depth=-1.00`、`loop_b_r0=+1.63`、`α_loop=1.072`、4D Pareto `4/4` 严格单调；揭示步 `320..1040` `V=1.00` → 后半程主动推高 `b_r0`（`V=1.99/A=2.11`）的双根因物理机理，直接催生 `v0.5.0` |

   - **`tier1_32k_p341_v2`（`8137e36`, 西北 B `A70机` `2×RTX 5090 DDP` `1.84 h`）终版封板验收与向 `v0.5.0` 演进的双根因物理洞察**：
     - **实盘验收与封板成绩（`runs/v040_ablation_500m/tier1_32k_p341_v2/`，`DONE_RC=0`）**：原生 `2×RTX 5090 DDP` 完成 `step 1907`（`499.91M tok`，`step_001907.pt` 留存西北 B AutoFS），墙钟耗时 **`1.84 h`（`6,633 s`，全 9 臂最快**，较单卡 `geo_v4` 提速 `2.43×`，稳态吞吐 `83k–91.5k tok/s` / 峰值 `102.1k tok/s`，按 `¥3.14/卡时` 折合总算力约 **`¥11.6`**）；峰值显存 **`17.998 GiB`**（`alloc 16.423 GiB`，较 `p341` `20.02 GiB` 直降 **`2.02 GiB`**，追平 `fixed_l2` `17.99 GiB`）。
     - **全面指标刷新与控制零病灶**：验证集 **`val_bpb = 1.2749`**（`step 400 = 1.6595` 赢 `fixed_l2 1.6920` `-0.0325`，终局严胜 `p341 1.2759 / v3 1.2768 / geo_v4 1.2772`）；未见 **`64k = 1.1841`**（全几何/自适应 L2 历史最佳，较 `p341` 降 **`-0.0033`**、较 `geo_v4` 降 **`-0.0129`**），其中近距 **`0k..1k = 1.3026` 刷新全 9 臂历史第一**（赢 `fixed_l2 1.3147` **`-0.0121`**），远距 **`32k..64k = 1.1710`**；`L2 GaussMax 8k` 诊断 `8/8` 头全活均衡（`slot_min/max = 0.1273 / 0.2500`）、`avg_page_slots = 16.67`、`recall@4 = 0.2626`、`recall@8 = 0.4205`、**`tightness_gap = 4.253` 刷新全 9 臂最低**；全 `1,913` 步（`1,907` 训练步 + `6` 健康探针）**`sat ≡ 0.0000`**、`b_ctrl_loop` 稳在 **`+1.41`**（较 `p341 +2.76` 大降 `-1.35`）、`loop_w_depth = -1.00`、`loop_b_r0 = +1.63`、`alpha_loop = 1.072`、`lambda_loop = 0.1015`、4D Pareto **`4/4` 严格单调**。
     - **正式封板定位与深层物理机理（直指 `v0.5.0` 的两条结构性根因）**：至此 **`Loop-Omni v0.4.0` 正式封板**——全几何三级金字塔、单标量 `GaussMax`、精确 `VOI`、拆分 `LoopGate` 与 `tanh` 外有界 `w_depth / b_r0` 已经把控制器与记忆工程侧的耦合病灶彻底清零。恰恰因为控制侧完全干净，`p341_v2` 的演化轨迹暴露出更深一层的纯粹物理事实：**步 `320..1040` 期间视觉曾稳守 `1.00` 圈（`V ≈ 1.00–1.08`），随后后半程模型主动将已完全解耦的 `b_r0` 推高至 `+1.63`，令本身并无 CE loss 的视觉/音频 token 主动停留在 `V = 1.99 / A = 2.11` 圈（文本 `T = 2.64`），拒绝落回 `R = 0`**。这一干净实证同时实锤了两条必须通过下一代架构升级才能根治的物理根因：
       1. **逐词 NTP 与 `R=0` 仅 4 层的刚性矛盾**：逐词 Next-Token Prediction 令表面无意义的虚词也必须扛起预测下一高熵实词的责任，叠加 `R=0` 路径仅剩 `3L Prelude + 1L Coda = 4` 层过浅，使文本词极难停在 `R=0`；
       2. **Core 内 `L4–L6` 三层 `KDA+` 令“写记忆”与“思考”结构性耦合**：因为 Core 内部带有 `L4–L6` 三层跨时态 `KDA+`，无 CE loss 的视觉/音频与浅词即便不需要深度思考，也必须主动进核写入 `KDA+` 隐态供下游文本词读取（因此反向梯度主动把 `b_r0` 推至 `+1.63` 把视觉/音频留在了 `1.99 / 2.11` 圈）。
       - 这两条一锤定音的物理洞察直接催生 **`Loop-Omni v0.5.0`** 演进蓝图：**`Prelude 4L` 独立写记忆 + 对称 `Packer / Micro-Coda` + 无跨时态宽流 Core**（彻底解耦“跨时态写记忆”与“逐词自适应思考”）。

   - **`tier1_32k_p341`（`b2ba910`, `2×RTX 5090 DDP` `1.86 h`）实测归档与最后一条门控耦合病灶根治**：
     - **单金字塔 + 步进方差全几何记忆全面夺冠**：`tier1_32k_p341` 以 `1.86 h` 跑完 `500M tok`（较单卡 `geo_v4` 提速 `2.41×`）；`L2 GaussMax` 达成 `8/8` 头极均衡（`slot_min/max = 0.116 / 0.248`），**`recall@4 = 0.2716` / `recall@8 = 0.4386`** 断层领先全部 8 臂；未见 `64k` 降至 **`1.1874`**（`-0.0096 vs geo_v4`），其中近距 `0k..1k = 1.3083` 全 8 臂第一；全 `1,907` 步零饱和、零振荡、`α_loop` 平滑自适应 `0.350 → 1.087`、4D Pareto `4/4` 全单调。
     - **深层根因 ③（已收口）— `w_loop_meta[0]·log(1+r)` 置于 `4·tanh(·/4)` 内部倒逼 `b_ctrl_loop` 飙升锁死 `R=0/R>=4`**：`step 400` 时 `p341` 曾以 `1.6685` 领先 `fixed_l2`（`1.6920`，`-0.0235`）；但后半程 `w_loop_meta[0]` 负漂并叠加在 `4·tanh(·/4)` 内部，压窄内容信号动态范围、倒逼共享 `b_ctrl_loop` 抬升至 **`+2.76`**，顺带把共享该偏置的 `r=0` 顶死（视觉/音频在 `b=2.00 / 2.48` 突跳至 `R=2.00` 抢走文本预算，`R=0` 与 `R>=4` 双双锁 `0%`）。→ **本轮根治**：将深度项移出 `4·tanh(·/4)` 改为有界非正线性斜率 `w_depth = -1.2·σ(w_loop_meta[0])`（乘 `r - 1`），并给 `r=0` 独立拆出有界截距 `b_r0 = 2·tanh(w_loop_meta[2]/2)`（`w_loop_meta=[0.0, 0.3, 0.65]`, `b_ctrl_loop=+1.6`），仿真 1,907 步证实 `b_ctrl_loop` 恒稳 `~+0.55` 零漂移且 `R=0` 与 `R=4..5` 双向全活、逼近 KKT Oracle `99.7%`。

   - **`tier1_32k_geo_v4`（`d66e5e4`）实测归档与精准定位的 2 条深层根因及本轮终极收敛**：
     - **全几何架构大胜验收**：相比 `v3`，`tier1_32k_geo_v4` 彻底根除四大历史病灶——全 `1,907` 步 `loop_gate_tanh_saturation_frac ≡ 0.0`、零 PI 极限环振荡、零 WSD 退火末期深度放飞，四维 Pareto（`beta_compute / beta_cold / beta_hot / beta_bw`）全单调；L2 `GaussMax` 检索达成 **`8/8` 头全活**（`slot_min/max = 0.2608 / 0.3974`）、`avg_page_slots = 16.36`、`recall@4 = 0.1930`（`+171% vs v3`）、`recall@8 = 0.3036`、`tightness_gap = 4.42`（暴降 `10×`）；未见 `64k` 长书 `0k..1k → 32k..64k` 净降 **`-0.1553 bpb`**（`1.3405 → 1.1852`），**首次正面反超 `tier1_32k_fixed_l2`（`-0.1474`）**！
     - **深层根因 ① — `r=0` 零 `dh/rel_dh` 与 `r>=1` 混用同一 EMA + 硬编码 `1.5×` 造成前 700 步 `R=0/R=8` U 型双峰**：`r=0` 尚未经过 `Core`（$\Delta h \equiv 0, \text{rel\_dh} \equiv 0$），与 `r>=1` 混入同一 `loop_x_mean_ema / loop_z_{mean,var}_ema` 并乘硬编码 `1.5×`，在开局前 `700` 步将 **`31%–54%` 文本**与 **`99%` 视觉**误踢进 `R=0` 并造出 `R=0 / R=8` U 型双峰，损失早步有效训练深度（解释 `val_bpb = 1.2772` 与 `0k..1k = 1.3405` 偏高主因）。→ **本轮根治**：**保留 `R ∈ [0, 8]`**，严格拆分 `r=0`（仅用 `h`、`loop_z0_{mean,var}_ema`）与 `r>=1`（`h + dh + rel_dh`、`loop_dh_mean_ema / loop_rel_mean_ema / loop_zr_{mean,var}_ema`），以可学小初值 **`α_loop = softplus(raw_alpha_loop)`（初值 `0.35`）** 取代硬编码 `1.5×`，配 **`w_meta = [-1.2, 0.3]`** 与 **`b_ctrl_loop = +1.8`**，步 1 即平稳居中（`depth ≈ 3.9, R=0 ≈ 0.1%, R=8 ≈ 0.2%`），训熟后仍能自然放回无用词到 `R=0` 省算力。
     - **深层根因 ② — `L6` 共享全局方差 `sigma_k` 饿死至 `0.016`（热页 `0.0003`）却反超 `64k` 净降**：Core 出口后的 `L6` 表征分布平缓，与 `L2` 共享全局中心方差 `sigma_k` 和全局阈值导致 `L6` 开槽率跌至 `0.016`（热页 `0.0003`）几乎停摆，但整网 `64k` 长程净降反而反超 `fixed_l2`——这直接实证**循环架构下 Coda 纯读出无需第二套情景金字塔查询**！→ **本轮根治**：将骨干重构为 **`3+4+1` 单金字塔（`7 KDA+ : 1 SlotMHA`：`L0–L2` Prelude、`L3` 唯一 `SlotMHA` + `L4–L6` Core、`L7` 1L 纯读出 Coda）**，情景显存与内存直接再砍半（`10M L2 VRAM 164.5 / 88.2 MiB`、`L1 RAM 2.50 / 1.30 GiB`）；并将 L1/L2 标尺升级为同段/同头局域**相邻步进方差 `k_var_ema / slot_var_ema`**（`τ_cold / τ_hot` 初值 `1.0`），让快慢 8 头自动均衡变化点检测。

   - *(历史归档：`tier1_32k_plan_a_v3` [`10bb2ce`] 四路深度审计已解决的 4 条旧病灶)*：
     1. **病灶 1 — `1/8` & `3/8` 静态多头 Bang-Bang 塌缩（全 6 臂通病！）**：对全局线性预算施加单标量乘子 + 逐头无界偏置 `b_h` + `A0_copy h1` 对称性破缺 + `SlotGate/PageGate` 单侧 Merge-STE 对未开态未做 IPS 加权导致的 `50× / 200×` 闭态衰减陷阱，使线性规划必然落在超立方体顶点 `{0, 1}^{16}`——实测 `ctrl_4k`、`fixed_l2` 与 `v3` 全线在 `SlotGate` 精准塌死至 **`1/8 = 0.12500`**（1 头 `1.0` 无损吞下全部 `8,191` 槽、7 头 `0.0` 彻底死掉，冻死 `beta_cold` Pareto），`v3` `L6 FetchGate` 连续 326 步纹丝不动锁死 **`3/8 = 0.37500`**（3 头永开、5 头永关）。→ **根治**：砍掉全部 3 套学习型记忆门控参数与记忆 STE，改用每头本征键散布 $\sigma_{k,h}$ 归一化的 L1/L2 零参几何凝聚与精确 `VOI`，8 个头天生在各自流形尺度独立存活，永久消灭静态死头塌缩！
     2. **病灶 2 — AdamW + Log-PI 级联双积分极限环、`loop_bw_coupling` 越轴劫持与 WSD 末期深度放飞**：AdamW 的 $m/\sqrt{v}$ 将 `b_loop` 变成恒速符号积分器（实测平台期 `|db_loop/dt| ≡ lr_adamw = 0.001`），级联 `Log-PI` 形成 180° 相位滞后极限环，引发四轴 `λ` 横跨 **5 个数量级**（`1e-5 ↔ 0.9998`）的大周期过山车；叠加 `loop_bw_coupling` 在 step `661..841` 对 `LoopGate` 形成高达 **`318.6×`** 的跨轴劫持，将平台期 `depth` 碾压至 `0.72`（致 `0k..1k` 近距亏损 `+0.0280 bpb`，解释 `v3` 落后 `fixed_l2` `+0.0159 val_bpb` 的主因）；步末 WSD `lr_mult → 0.01` 乘在 `dual_lr` 上又使深度失控放飞至 `5.25`（eval `5.54`）。→ **根治**：彻底删除 4 套 PI 与 `loop_bw_coupling`；三记忆轴改用 3 个不乘 `lr_mult` 的一阶几何阈值 `τ_{cold,hot,bw}`；唯一学习型 `LoopGate` 实行原对偶解耦（`tanh` 外一阶灵敏度归一化牛顿阈值 `b_ctrl_loop` 移出 AdamW 且不乘 `lr_mult` + 名义微批 hook 包络定理 Ratio-of-EMAs KKT 影子价 `λ_loop`）。
     3. **病灶 3 — 球面集中悖论（`3.0 / √d` 宽度坍缩与伪零饱和死锁）**：$\operatorname{std}(3.0\langle \hat{x}, \hat{w}\rangle) = 3.0/\sqrt{d}$ 随宽度按 $1/\sqrt{d}$ 坍缩（`d=512` 仅 `0.133`、`2d=1024` 仅 `0.094`、`d=4096` 归零至 `0.047`），引爆 `v3` 开局黑屏（`slot_rate=0.000` 持续 240 步、`fetch_rate=0.000` 持续 180 步、`depth` 冲顶 `7.70`），且当无界 `|b_h| > 3` 时虽报虚假 `sat = 0.000` 实则门控永不过零死锁。→ **根治**：唯一学习型 `LoopGate` 升级为因果 EMA 去中心方差标准化球面投影（`d=256..4096` 恒守 `mean=0, std=1`），`b_ctrl_loop` 与 `lb_tensor` 置 `4·tanh(·/4)` 之外。
     4. **病灶 4 — 64D AABB 异质页长尺寸劫持与预算梯度淹没语义 STE**：`v3` `avg_page_slots = 12.12` 且 `tightness_gap` 降 `-39%`（`75.44 → 45.75`），`recall@4` 却暴跌至 `0.0713`——主因 64D AABB 上界松弛量按 $O(d_h\sqrt{\ln c_p})$ 膨胀（32 槽肥页享 `+70..100` 虚胖红利，小页为 `0`），一旦页长在 `[1..32]` 浮动，AABB `top_k2` 即退化为“专挑 32 槽肥页的尺寸检测器”（仿真中小页 `c ≤ 8` 召回为 `0.0000`）；同时 `PageGate` 的预算与带宽梯度压过稀疏 Merge-STE 达 **`1,266× – 609,500×`**，彻底淹没语义切页信号。→ **根治**：彻底删除 `[k_min, k_max]` 与学习型 `PageGate`，改用单标量 `page_disp` (`σ_p`) **`GaussMax`** 选页 + `c ∈ [4, 32]` 零参在线几何凝聚切页（热显存与 HBM 读流量近减半，仿真 8 头平衡下 `recall@4` 跃升至 `0.984`）。
3. **Phase 2（单帧 `2D Axial RoPE (base=100)` 视觉前端 + 音频流 + 完备 `LoopOmniV4State` 长书 TBTT）**：验证任意长宽比图像与 `H_p=1` 单行 OCR 零 `NaN`、流式 `T=1` 与整段预填充数值逐位对拍通过。
4. **Phase 3（Phase 3A 蝶形睡眠双翼 `2L+2L` 与 6 功能组全网睡眠增量 `δ` 端到端元训练）**：Phase 3A 引擎（`src/sleep_v4.py`）与整本跨章长书包（`data/derived/loop-omni-v0.4.0-sleep-books`）已落地并完成 4 项零漏题 GPU 实测签收；待 200M 20B 预训完成后，在 `2–4` 段跨块因果长流上跑 `Sleep Prelude (2L) → Core (高预算自然停机) → Sleep Coda (2L) → 6 功能组全网 δ`，严格**同步清空金字塔与 `kda_states`**，验收跨段 `post_sleep_bpb_gain` 显著为正、旧段零遗忘且 `η_obs/η_dis` 呈现真实语义分化。
5. **Phase 4（云端多卡正式预训 — 200M 20B 验收或直上 `500M–1B` 跨越容量墙）**：叠齐全部热路径提速并验收短/中程本地百 `tok/s` 增量解码。

### 5.2 核心生死监控探针（`metrics.jsonl` 必录）
沿用 `v0.3.0` 基础 8 项探针，新增/升级 **`v0.4.0` 专属 3 项硬红线**：
1. **四维硬件旋钮、一阶几何阈值与多头防塌缩监控**：评估期自动抽检 `β_compute ∈ {2.0, 1.0, 0.5, 0.2}` 与 3 条零训练几何轴 `β_cold / β_hot / β_bw ∈ {0.5, 1.0, 2.0}` 及固定 `R`，断言四轴单调无炸 loss；日志与 `metrics.jsonl` 持续记录 `depth_mean`、`slot_rate`（及 `slot_min_head_rate / slot_max_head_rate` 断言单金字塔 8 头全活）、`page_rate`、`avg_page_slots`、`hot_pages_per_tok`、`fetch_rate`、`bw_slots_per_tok`、`tau_cold / tau_hot / tau_bw`、`b_ctrl_loop`、`alpha_loop`、`loop_w_depth`、`loop_b_r0`、`lambda_loop (lambda_loop_kkt)`、`w_beta_loop`；
2. **`L2` `GaussMax` 两跳路由召回**：`_eval_l2_diagnostics` 切换至 `GaussMax` 评分（兼容旧 ckpt AABB 回退），记录 `active_heads`、`slot_min_head_rate / slot_max_head_rate`、`recall@4`、`recall@8`、`tightness_gap`（`(|gm_sc - true_sc|).mean()`）及单 Softmax 质量守恒误差（`< 1e-5`）；
3. **6 功能组全网睡眠增量 `δ` 健康度**：`sleep_eta_mean / std`（防 `η→0` 死区）、6 功能组活跃更新占比、`‖δ‖_F / ‖φ_0‖_F` 有界监控，以及**拔金字塔+清 `KDA+` 后的反事实纠错/跨段 `bpb` 净增益与旧段保真差**。

---

## 六、`v0.4.0` 永久否决防火墙

完整继承 [`../archived/docs/loop_omni_v0.3.0_spec.md`](../archived/docs/loop_omni_v0.3.0_spec.md) 第六章全部 11 条血泪红线，并基于 20B 实测、两轮红队审计与 Phase 0 实证新增 **9 条永久禁令**：

12. **禁复活 `c_r = 2p - 1` 步长耦合、`InfiLoop` 冗余缩放或锚点拉回（`anchor_orth_decay > 0`）**：停机开关前向必须纯二元 `{0, 1}`，主干锁定 `anchor_orth_decay = 0.0` 纯 Pre-Norm 残差；
13. **禁给小模型加人为强迫深循环补丁**：200M `R=3→4` 边际收益耗尽属正常容量边界；
14. **禁在主干保留独立滑动窗口层**：由 `KDA+` + `L0` 固定 32 近距原词 + `L1/L2` 金字塔统一承接；
15. **禁在 `L1/L2` 压缩槽 Key 上施加高频 2D RoPE，或视觉 2D-RoPE 套用文本 `base=10000`**：前者导致均值相位抵消，后者废掉近半频段；
16. **禁在睡眠期关门控强迫全员无脑硬跑固定超大 `R`**：放开睡眠循环次数必须依托 `LoopGate` 逐词自然停机至 `T_alive == 0`（简单词早停、极少数难题词自由深思，仅配宽松工程防死循环熔断，并在睡眠元训练中端到端覆盖深圈），严禁无门控把所有词硬推离流形；
17. **禁把 `SSMax` 绑在随开槽率漂移的 `n_slots` / `M_vis` 上，或把 `w_eff` 绑死 `b`**：前者致睡眠高预算温度跳变，后者致水词开槽瞬间权重暴涨 20 倍；
18. **禁在 `L1` 保留人工单槽切分上限 `M_1`（`age >= m_max`）、在 `L3` `SlotMHA` 保留 `frame_id` 帧内双向分支或在纯读出 Coda 复活第二套 `SlotMHA`，禁复活学习型 `SlotGate / PageGate / FetchGate` 记忆 STE 门控、全局中心方差 `k_mean_ema` 或 64D AABB `[k_min, k_max]` 包围盒，禁在 `KDA+` 用 `bw/(be+1e-6)` 截断 `explore` 写梯度或未掩码污染 `DWConv`**：`L1/L2` 严格采用各自独立的同段/同头局域相邻步进方差（$\sigma_{k,h}$ / $\sigma_{\text{slot},h}$）归一化零参在线几何凝聚封槽/封页（$c_p \in [4, 32]$）、单标量 `page_disp` ($\sigma_p$) `GaussMax` 选页与精确 `VOI` 零探索拉取门（关闭自适应时退化固定 16 槽亦用 `page_disp + GaussMax`），`KDA+` 直算 `rhs = bw·v - be·v_init` 并掩码 `DWConv`；
19. **禁在睡眠更新中混入 1D 标量/温度或 `LoopGate` 门控、禁物化全词表 `[B,T,V]` FP32 logit 或使用 5 步 `Ortho(ΔW)` 与外挂手工规则**：睡眠 `delta` 严格限于 6 组 `>=2D` 清醒权重矩阵（`p.ndim >= 2`，`196,543,488` 参 / `136` 张矩阵，剔除 `ssmax_gamma` 等 1D 标量、1D 深度卷积与唯一学习型门控 `LoopGate`〔含 `raw_alpha_loop`〕），统一 `T=1.0` 零初始化 `W_teach`、`ReLU η_obs` + 无死区 `softplus(beta=2.0) η_distill`、`C=512` 分块解析 Softmax、`uint16` 锚定 KL 与冻结掩码隐态 Clairaut-JVP 元学习；
20. **禁回退单侧朴素 STE、无标准化 `3.0·<x̂, ŵ>` 球面投影、将 `r=0` 与 `r>=1` 混入同一 EMA 或共享无解耦截距、将深度项塞回 `4·tanh(·/4)` 内部或使用无界深度斜率、硬编码 `1.5×` 缩放、将 `b_ctrl_loop` 放进 AdamW 或 `tanh` 内部、复活任何 PI 双积分控制器 / `loop_bw_coupling` / `bw_page_surr` 或写死 `w_β,loop = 1.0`**：全网唯一学习型标量门控 `LoopGate` 必须保留 `R ∈ [0, 8]` 并严格拆分 `r=0`（仅 `h` + `loop_z0` EMA + `tanh` 外独立有界截距 `b_r0 ∈ (-2, +2)`）与 `r>=1`（`[h, dh, rel_dh]` + `loop_zr` EMA + `tanh` 外有界非正线性深度斜率 `w_depth ∈ (-1.2, 0)`），采用可学正标量 `α_loop = softplus(raw_alpha_loop)`（初值 `0.35`，归入 `adamw_nodcy`）、对称梯形探针 STE + Horvitz-Thompson 修正、`tanh` 外移出 AdamW 且解耦于 `lr_mult` 的一阶灵敏度归一化牛顿阈值 `b_ctrl_loop`（初值 `+1.6`）、名义微批 hook 包络定理 Ratio-of-EMAs KKT 影子价 `λ_loop` 以及单调自校准 `w_β,loop`；训练期帕累托采样仅扰动 `β_compute`，保持零训练几何轴 `β_cold = β_hot = β_bw = 1.0`。
