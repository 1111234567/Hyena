# Loop-Omni v0.4.0（纯残差自适应循环 · 无滑窗三级记忆 · 稀疏自更新睡眠）架构设计规格书

> **文档状态**：**Phase 0 实证定稿 + 方案 A 自适应 `L2` 章页与 Tier-1 超长上下文入库 + 4×5090 500M 消融 / `tier1_32k_plan_a_v2` (`80b5c45`) 复赛归档与三大深层病灶根治升级（主干锁定 `anchor_orth_decay = 0.0` 纯残差，正版 Kimi Linear `KDA+`、`A0_stat`/`A0_copy` 冷启动先验与真 5 步 Polar Express，`sm_120` 全核 `0B` spill，全四门控单位球面余弦投影 `3.0·<x_hat, w_hat>`，四维统一物理硬件总量预算 `C_k / T_k`〔含热存 `P/(2BTH)` 与真实搬运冷槽当量 `C_bw` 三方联动 + `pb = -w_β_hot·log(β_hot/β_bw)`〕，纯对数空间乘性 PI 控制器〔5 步 EMA、`kp = 1.0`、严守 KKT `λ > 0`〕，精确零新增参数 `212,137,791`）**。  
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
**算多少（`LoopGate`）、冷存多细（`SlotGate`）、热页多密（`PageGate`）、拉多深（`FetchGate`）、改哪块权重（逐词 `KDA+` 与睡眠稀疏增量 `δ`），全部由模型看懂语义后在四维正交硬件报价 `(λ_compute, λ_cold, λ_hot, λ_bw)` 下自己输出控制量，从预训练端到端长进权重——零独立滑窗层、零多余步长、零嵌套二级 STE、零 Routing KL、零外挂手工持续学习规则、Core 内零新增冗余 FFN 层。**

| 维度 | `v0.3.0`（20B 已归档） | **`v0.4.0`（Phase 0 实证定稿 · 方案 A + Tier-1 入库）** |
| :--- | :--- | :--- |
| **骨干序列算子与查表排布** | `5 KDA+` + `L1 滑窗` + `L5/L7 SlotMHA`；`DynPKM` 在 `L1末/L5末` | **`6 KDA+` (`L0, L1, L3–L5, L7`) + `2 三级 SlotMHA` (`L2, L6`) + `DynPKM` 前置 (`L0后 / L2后`)**（全线严格 `3:1`、先查后想、**零独立滑窗层**） |
| **循环停机与传播** | `c_r = 2p - 1` + `InfiLoop` + 锚点阻尼 | **纯二元 `{0, 1}` 单位球面余弦投影 `LoopGate`（`α=3.0`）+ 对称梯形探针 STE + 标准 Pre-Norm 纯残差**（锁定 `anchor_orth_decay = 0.0`，砍 `c_r` 与 `InfiLoop`，改用 `log1p(r)`，并接入 `L2` 每圈带宽联动梯度） |
| **近/中/远情景记忆** | `L1 4096` 滑窗 + 单级 `L1` 槽 + `L0` 原文 | **`L0`（固定 32 近距原词 + 64 历史展开）↔ `L1` 自适应细槽 (`1/8`) ↔ `L2` 方案 A 自适应章页 `PageGate`（物理总量目标 `T_hot = T_cold · T_page_rate = 1/128` 页/词/头/层、安全上限 `G_2_max = 32`、随机强开 `0.005`、余弦投影 `3.0·<k_hat, w_hat>` + `F.linear` 零原子提速、带宽热页保守拆合势 + `pb = -w_β_hot·log(β_hot/β_bw)`、严格因果闭合位 `page_close_pos`、L1 同构无偏 Merge-STE、精确质量守恒 + `[k_min, k_max]` 包围盒，每层仅 `536` 参、零嵌套 STE、零 Routing KL；关闭时零开销退化为定长 `16` 槽）** |
| **`SSMax` 与 `w_eff`** | `log(n_slots)` + `w_eff = b + (1-b)w` | **纯因果 token 计数 `log(N_vis)` + 独立纯 `w_eff = σ(...)`**（去 `0.05` 地板，睡眠调高开槽率零温度/权重漂移） |
| **视觉 2D 几何** | 主干 `L1` 滑窗内 3D 交错 MRoPE 帧内双向 | **`VisionConvStem` 末尾单帧双向 `2D Axial RoPE` 注意力（`base=100`，去冗余 SwiGLU）**，不碰文本/音频，`L2/L6` 守纯 NoPE 纯因果 |
| **硬件四维统一物理总量预算与冷回查** | 仅双预算（无冷回查门控，每词硬拉 `L0`） | **四维统一物理硬件总量预算 `C_k / T_k`（算力 `C_compute`、冷存 `C_cold`、热存 `C_hot = P/(2BTH)`、跨层带宽真实搬运冷槽当量 `C_bw` 三方联动 `FetchGate`/`PageGate`/`LoopGate`，`β_cold` 保留 `β_storage` 兼容别名）+ 纯对数空间乘性 PI 控制器（5 步短 EMA、`kp = 1.0`、严守 KKT `λ > 0` 无负补贴）+ 全四门控单位球面余弦投影（`α = 3.0`）+ `+4` 标量自校准 `w_β` 帕累托前沿训练**（零新增参数，精确 `212,137,791`） |
| **睡眠进化（蝶形双翼全网教师）** | 无 | **对称双翼 `Sleep Prelude (2L 双向 1D-RoPE)` → 共享 `Core`（四项 `β_sleep=0.2` 自校准折价自然停机）→ `Sleep Coda (2L 双向 1D-RoPE)` → 5 头产出 `(h_teach, η_obs, η_distill, α_m[6], γ_m[6])`，经 `C=512` 分块解析 Softmax + `uint16` 锚定 KL + 路由加权稀疏命中质量与 `1/fan_in` μP 更新 6 组 `>=2D` 清醒矩阵增量 `δ`（严剔 1D 标量/温度与含 `PageGate` 在内的全部 STE 门控，清醒 `0` 算力）** |
| **流式状态、长上下文与提速** | 无增量解码缓存；任意 `T_run` 碎片；硬长度锁 | **完备 `LoopOmniV4State`**（`3+3·R_max` 份 `KDA+` 态 + `DWConv` 尾缓冲 + 每圈 `last_active` 指针 + 含 `PageGate` 状态机的增量金字塔，与并行 `page_close_pos` 100% 严因果等价）+ **Tier-1 超长上下文不断梯混训**（多路去相关流 + 原生零同步 `kda_carry_state` 兼容 5 档 `ckpt_mode` + 短微批/整本 `32k/64k` 长书 BPTT 混训 + `grid.x/y` 互换解除 `256k` 核上限）+ **`T_run` 256 对齐压实 + `FetchGate` 每头冷拉取跳过 + `ckpt_mode = "deep3"`** |

```mermaid
flowchart LR
    subgraph W_IN["清醒输入 (多模态原始流, 主干零滑窗)"]
        IMG["静态图 / 离线事件视频帧"] --> VSTEM["ConvStem + 2D坐标 + 单帧 2D-RoPE (base=100)"]
        AUD["12.5Hz 音频"] --> ASTEM["Audio 1D Conv"]
        TXT["SuperBPE-64k"] --> TNORM["Text Norm"]
        VSTEM & ASTEM & TNORM --> W_PRE["Waking Prelude (L0 KDA+ -> DynPKM -> L1 KDA+) -> e_t & L0表"]
    end

    subgraph S_IN["睡眠输入 (清醒 0 算力, 免存原像素)"]
        S_RAW["白天统一流 e_t (文本uint16重算 / 多模态FP8缓存)"] --> S_PRE["Sleep Prelude (2L 双向 1D-RoPE, 残差恒等起步)"]
    end

    subgraph CORE["共享核心 Core (4L x R_t, 纯二元 {0,1} 残差 LoopGate, 先查后想)"]
        C_MIX["L2: 三级 SlotMHA (热L2+32近距优先, FetchGate按需拉冷L1/L0) -> DynPKM -> L3-L5: 3L KDA+"]
        C_FFN["Core 64x256 MoE (6组 >=2D 清醒矩阵原生承载全网睡眠增量 phi_0 + delta)"]
    end

    subgraph W_OUT["清醒输出 (2L 纯因果)"]
        W_CODA["Waking Coda (L6: 三级 SlotMHA -> L7: KDA+ 收口润色) -> norm_f -> 文本输出"]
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

### 2.1 200M 参考档精确参数总账（按现网代码口径核算至个位）
沿用 64/16 对齐维度：`V = 65,536`（复用 [`../assets/tokenizer/superbpe-64k/tokenizer.json`](../assets/tokenizer/superbpe-64k/tokenizer.json)，`tie_embeddings = True`）、`d = 512`、`H = 8`、`d_h = 64`、`kda_rank = 128`、`d_raw = 128`。**总唯一参数 `212,137,791`（`212.14M`），非嵌入 `178,583,359`（`178.58M`）**；其中清醒路径占 **`200,321,329`（`200.32M`）**（较固定 `L2` 版净增 `+1,073` 参：2 层 `SlotMHA` `PageGate` 共 `+1,072` 参 + 顶层 `raw_w_beta_page` `+1` 参），睡眠双翼（`11,816,462` / `11.82M`）清醒期 **0 FLOPs、0 延迟**：

| 模块分区 | 详细构成 | 总参数量 | 占比 |
| :--- | :--- | ---: | ---: |
| **绑定词表 `wte/lm_head`** | `[65536, 512]` | `33,554,432` | `15.82%` |
| **视觉前端（仅图触发）** | `ConvStem (1,070,048)` + `2D坐标 MLP (33,600)` + `1L 单帧双向 2D-RoPE 注意力 (1,312,776)`（已砍冗余 SwiGLU） | `2,416,424` | `1.14%` |
| **音频前端（仅音触发）** | `12.5 Hz` 2 层因果 `1D Conv` | `980,224` | `0.46%` |
| **`KDA+`（6 层）** | `L0, L1, L3, L4, L5, L7`（每层 `1,322,024`；正版 Kimi Linear 耦合 `β` + `a_log`，取代原 `L1` 滑窗并承接 `L7` 末尾收口） | `7,932,144` | `3.74%` |
| **三级 `SlotMHA`（2 层）+ 共享 `L0`** | `L2, L6`（每层 `1,616,064 + FetchGate 4,112 + PageGate 536 = 1,620,712`，其中 **`PageGate` 每头 `d_h + 3 = 67`、2 层合计仅 `1,072` 参**）+ 全局 `W_raw_mqa (65,600)` | `3,307,024` | `1.56%` |
| **Prelude/Coda MoE（4 层）** | `1×512 共享 + 8×384 Top-2`（每层 `5,509,120`） | `22,036,480` | `10.39%` |
| **Core MoE（4 层）** | `1×1536 宽共享 + 64×256 Top-4`（每层 `27,590,656`） | `110,362,624` | `52.02%` |
| **静态事实表 `DynPKM`** | `2×192² = 36,864 槽, val=512, topk=8`（全局共享 1 份，前置挂载于 **`L0` 后与 `L2` 后**） | `19,711,490` | `9.29%` |
| **睡眠蝶形双翼（清醒 0 FLOPs）** | `Sleep Prelude`（`2L` 双向 1D-RoPE 块 `5,773,312`）+ `Sleep Coda`（`2L` 双向 1D-RoPE 块 `5,773,312` + `norm_sleep 512` + 5 睡眠教师控制头 `W_teach 262,144 + w_obs 513 + w_distill 513 + w_plast 3,078 + w_decay 3,078 = 269,326` = `6,043,150`） | `11,816,462` | `5.57%` |
| **块 Norm、纯二元 `LoopGate` 与 `w_β`** | `8×4` 块 Norm（`16,384`）+ 顶层 6 Norm（`3,072`）+ `w_loop (1,024)` + `w_loop_meta[2]` + `b_loop (1)` + 四轴单调自校准 `β` 标量 `raw_w_beta_{loop,slot,page,bw} (4)`（**已删 `InfiLoop`**） | `20,487` | `0.01%` |
| **★ 唯一总参数** | **非嵌入 `178,583,359` (`178.58M`) + 词表 `33,554,432`（清醒侧 `200,321,329` / `200.32M`，睡眠侧 `11,816,462` / `11.82M`）** | **`212,137,791`** | **`100.00%`** |

*(单 token 清醒活跃非嵌入算力：`R=0` 多模态跳过 `9.89M`；`R=0` 文本 `14.95M`；`R=1` `36.89M`；`R=4` FLOPs 等效 `102.69M` —— **与 `v0.3.0` 几乎零额外清醒推理开销**。`NorMuon` 6 组精确分账：`enable_sleep=False` (`200,321,329`) 为 `muon_pc=29,196,288`、`muon_core=115,638,272`、`adamw_embed=33,554,432`、`adamw_ctrl=1,199,616`（含 2D `w_page_k`）、`adamw_nodcy=1,858,353`（含 `raw_w_beta_page / b_page / w_page_m / w_page_cos`）、`adamw_mem_table=18,874,368`；`enable_sleep=True` (`212,137,791`) 另增睡眠侧至 `muon_pc=40,730,624`、`adamw_ctrl=1,468,928`、`adamw_nodcy=1,871,167`。未来跨越小模型容量墙按同构放大至 `500M–1B (d=768–1024)` 或 `8.3B-A1.3B (d=2048)`。)*

### 2.2 1M / 5M / 10M 清醒工作记忆与运行态硬件账
设 `L1` 压缩比 $\rho_1 = 1/8$、`L2` 自适应 `PageGate` 稳态目标开页率 $\rho_2 = 1/16 = 0.0625$（平均每 `16` 个闭合 `L1` 槽成 1 页、安全硬上限 $G_{2,\max} = 32$，综合 `1/128`；且推理期可通过独立热显存报价 $\beta_{\text{hot}}$ 动态调节常驻页密度），每页 `L2` 存 `(k_mean, v_mean, k_min, k_max)` 加 `16 B` 元数据（BF16 `528 B` / FP8 `272 B`）；`KDA+` 按 `3 + 3·R_max`（`27` 份）计 `3.38 MiB`（加 `0.24 MiB` `DWConv` 尾缓冲）；6 功能组全网睡眠增量 `δ` 在睡醒后经 `merge_sleep_delta_` 直接原位合并进清醒权重并刷新 BF16 影子（清醒期 `0 MiB` 额外推理显存，离线落盘快照约 `~375 MiB` BF16 / `~188 MiB` FP8）：

| 规模与清醒长度 | `KDA+` & `DWConv` 态 (VRAM，睡眠 `δ` 已合并零开销) | **`L2` 章页常驻 VRAM (均值 `1/128`, BF16/FP8)** | `L1` 细槽池 (RAM, BF16/FP8) | `L0` 共享原文池 (RAM, BF16/FP8) |
| :--- | :---: | :---: | :---: | :---: |
| **200M · `1M` tok** | `3.62 MiB` | **`62.9 / 32.4 MiB`** | `0.50 / 0.26 GiB` | `0.24 / 0.12 GiB` |
| **200M · `5M` tok** | `3.62 MiB` | **`314.7 / 162.1 MiB`** | `2.50 / 1.30 GiB` | `1.19 / 0.60 GiB` |
| **200M · `10M` tok** | `3.62 MiB` | **`629.4 / 324.2 MiB`** | `4.99 / 2.61 GiB` | `2.38 / 1.19 GiB` |
| **8.3B · `10M` tok** *(3 Slot×16头, `1/256`)* | `~38 MiB` | **`1.82 GiB / 944 MiB`** | `7.49 GiB` *(FP8)* | `2.38 GiB` *(FP8)* |

*(诚实带宽说明：在 RTX 4060 Ti 8GB 上，短/中程全显存常驻时 `T=1` 增量解码可达 **`80–150+ tok/s`**；在 `10M` 极限长度下，配合 §3.4.5 `FetchGate (λ_bw)` 让 `80%–90%` 普通词纯走热显存、**零 PCIe 冷拉取**，可将冷 `L1/L0` 跨 PCIe 流量压减 `5×–10×`，仅常驻显存扫 `L2` 构成主带宽下界。)*

---

## 三、核心模块精确数学规格

### 3.1 多模态前端：视觉单帧双向 `2D Axial RoPE`（横向/竖向分半旋转）
删除主干 `L1` 滑窗后（且 `95.5%` 视觉 token 会 `R=0` 跳核），将图像 2D 空间理解收口在视觉前端，**文本与音频 0 经过**：
1. **局部特征与归一化坐标**：4 层 `3×3/s2` `ConvStem` + `1×1 Conv (384→512)`（任意分辨率右/底最小补齐至 `16` 倍数，配 `max_pixels` 上限；离散事件视频流显式传入每帧元数据 `(H_p, W_p)`）产出网格特征；叠加轻量 2D 归一化坐标 `MLP([y/max(H_p-1, 1), x/max(W_p-1, 1), log(H_p/16), log(W_p/16)])`（防 `H_p=1` 除零 `NaN` 且以 16 网格中心化），将全局方位感融进特征内容，避开后续 NoPE 压槽相位抵消。
2. **单帧双向 `2D Axial RoPE` 注意力层（无冗余 SwiGLU）**：1 层 Pre-Norm 双向 MHA（`H=8, d_h=64`，掩码严格限 `frame_id_i == frame_id_j`，出前端即进 `L0 MoE`）。每头 `32` 对复平面平分——前 `16` 对按**竖向 $y$** 旋转，后 `16` 对按**横向 $x$** 旋转，采用视觉适配基数 **`base = 100.0`**（使全部 16 组频段在 `16–64` 网格上充分活跃，避免 `base=10000` 废掉后半频段）：
   $$\operatorname{RoPE}_{2\text{D}}(q;\, y, x) = \big[\, R(y \cdot \omega)\, q_{0 : d_h/2} \;;\; R(x \cdot \omega)\, q_{d_h/2 : d_h} \,\big], \qquad \omega_k = 100^{-2k/(d_h/2)}$$
   点积只依赖精确二维相对位移 $(\Delta y, \Delta x)$，原生支持任意长宽比与动态分辨率。
3. **音频/视频/词表**：音频沿用 `12.5 Hz (80ms)` 1D Conv；视频沿用离线抗抖帧差事件流（`2–8 FPS`，每 `4s` 关键帧，并可按需把帧内相对时间戳融入视频元数据）；三模态进 `L0` 前各自过独立 `AnchorRMSNorm`；严格复用 `SuperBPE-64k` 既有 256 个控制槽。

### 3.2 纯二元残差自适应循环 `LoopGate`（对称梯形探针 STE · 锁定纯残差）
彻底砍掉 `c_r = 2p - 1` 与 `InfiLoop (gamma_r, infi_scorer, D_state)`，Phase 0 实证锁定 **`anchor_orth_decay = 0.0` 纯 Pre-Norm 残差（$h_{\text{in}} = h^{(r)}$）**，并用**对称梯形探针 STE（Symmetric Trapezoidal Probe STE）**根治朴素 STE 导致的深度坍缩：
1. **门控打分（`r = 0..R_max-1`, `R_max = 8`，输入全经 `stopgrad` 隔离主干，采用全四门控统一单位球面余弦投影 `_cosine_linear(x, W; α=3.0) = 3.0 · <x_hat, W_hat>`）**：
   $$s_{t,r}^{\text{raw}} = \operatorname{CosLinear}\!\Big(\big[\operatorname{skip\_norm}(\operatorname{sg}(h_t^{(r)}));\; \operatorname{soft\_floor\_norm}(\operatorname{sg}(\Delta h_t^{(r)}))\big],\, w_{\text{loop}};\, 3.0\Big) + w_{\text{meta},0}\,\log(1 + r) + w_{\text{meta},1}\,\log\!\big(1 + \operatorname{sg}(\text{rel\_dh}_t^{(r)})\big) + b_{\text{loop}}$$
   $$u_{t,r} = 6 \tanh\!\left(\frac{s_{t,r}^{\text{raw}}}{6}\right) - w_{\beta,\text{loop}}\,\log\beta_{\text{compute}}, \qquad w_{\beta,\text{loop}} = \operatorname{softplus}(\text{raw\_w\_beta\_loop}) > 0, \qquad p_{t,r} = \sigma(u_{t,r})$$
   其中 $\operatorname{CosLinear}(x, W; \alpha) = \alpha\cdot\operatorname{Linear}\!\big(\frac{x}{\|x\|_2 + 10^{-6}},\, \frac{W}{\|W\|_2 + 10^{-6}}\big)$（$\alpha = 3.0$，批前向与流式 `step_decode` 严格同式，线性打分天然有界于 $[-3, +3]$、彻底消除权重范数膨胀导致的 `6·tanh` 饱和死区，零新增参数）；$r=0$ 时 $\text{rel\_dh}_t^{(0)} = 0$，$r \ge 1$ 时 $\text{rel\_dh}_t^{(r)} = \frac{\operatorname{RMS}(\Delta h_t^{(r)})}{\operatorname{RMS}(h_t^{(r)}) + 10^{-6}}$；推理期若显式传入 `loop_bias_offset` 则直接替代 $-w_{\beta,\text{loop}}\log\beta_{\text{compute}}$。
2. **朴素 STE 死因与对称梯形探针 STE（$\varepsilon = 0.05$）+ Horvitz-Thompson 修正**：
   - **为何朴素 STE 必塌至 `depth → 0`**：记单步残差损失为 $f(m) = \mathcal{L}_{\text{CE}}(h + m\Delta h)$。① **`f'(1) ≈ 0` 盲区**：当 `Core` 学到接近最优残差步长 $m^* \approx 1$ 时 $f'(1) \approx 0$（$m^* = 0.85$ 时甚至 $f'(1) > 0$ 反号！），朴素 STE 在 `want = 1` 仅在 $m = 1$ 处采导数 $f'(1)$，完全看不见省掉该步的真实损失增量 $f(0) - f(1)$，导致任意正影子价 $\lambda_{\text{loop}} > 0$ 都会单向把门控打死；② **`explore` 零 `Core` 梯度假死**：旧版 `want = 0` 探索位恒取 $m_{\text{fwd}} = 0$，使 $\partial \mathcal{L}_{\text{CE}}/\partial z = m_{\text{fwd}}\cdot \partial \mathcal{L}_{\text{CE}}/\partial h_{\text{next}} \equiv 0$，一旦深度跌落 `Core` 权重即永久失去训练信号、再无力翻盘。
   - **对称梯形探针 STE（Symmetric Trapezoidal Probe STE）**：令 `want` $= (p_{t,r} \ge 0.5) \land \text{alive\_valid}_{t,r}$，训练期对两个决策分支施加对称两端探针（推理期退化为纯二元 $m_{t,r} = \mathbb{I}[\text{want}]$）：
     - **`want = 1` 分支**：$1-\varepsilon = 95\%$ 走正常激活 `keep_normal`（前向 $m_{\text{fwd}} = 1$、续传至下圈 `next_keep = 1`，STE 缩放 $s_{\text{STE}} = \frac{0.5}{1-\varepsilon}$）；$\varepsilon = 5\%$ 走探针跳过 `probe_skip`（仍进核计算残差以产出端点导数，但前向 $m_{\text{fwd}} = 0$ 且本步停传 `next_keep = 0`，STE 缩放 $s_{\text{STE}} = \frac{0.5}{\varepsilon}$）；
     - **`want = 0` 分支**：$1-2\varepsilon = 90\%$ 彻底跳过不进 `Core`（$s_{\text{STE}} = 0$）；$\varepsilon = 5\%$ 走 `explore_0`（单步试跑、前向 $m_{\text{fwd}} = 0$，缩放 $s_{\text{STE}} = \frac{0.5}{\varepsilon}$）；$\varepsilon = 5\%$ 走 `explore_1`（单步试跑、前向 $m_{\text{fwd}} = 1$ 但不续传 `next_keep = 0`，缩放 $s_{\text{STE}} = \frac{0.5}{\varepsilon}$，**让 `Core` 权重即便在 `want = 0` 下也永久获得真实反传梯度**）。
   - **精确离散边际增益定理与 Horvitz-Thompson 校正**：
     $$m_{t,r} = \Big(\operatorname{sg}(m_{t,r}^{\text{fwd}}) + s_{\text{STE}}\,\big(p_{t,r} - \operatorname{sg}(p_{t,r})\big)\Big)\cdot \mathbb{I}[\text{alive\_valid}_{t,r}]$$
     $$\mathbb{E}\!\left[\frac{\partial \mathcal{L}_{\text{CE}}}{\partial p_{t,r}}\right] = \frac{1}{2}\big(f'(0) + f'(1)\big) = f(1) - f(0) + O\!\left(\|\Delta h\|^3\right)$$
     无论 `want = 1` 还是 `want = 0`，梯形求积对任意二次曲率（含 $m^* = 1.0 / 0.85 / 0.30$）均解析精确等于真实离散边际收益 $f(1) - f(0)$。同时因 `probe_skip` 每圈按概率 $\varepsilon$ 提前中止存活，训练期第 $r$ 圈的预算损失项与策略深度统计统一乘以 **Horvitz-Thompson 逆概率权重 $w_{\text{HT}}(r) = (1 - \varepsilon)^{-r}$**，确保深度均值与对偶误差严格无偏。
3. **标准 Pre-Norm 纯残差步进与“先查后想”主干排布**：令 $z_t^{(r)} = \text{Core}_4(h_t^{(r)})$，严格按 **`L2 (SlotMHA + MoE) → DynPKM #2 (带 L2 检索增量 Δz = z - h_in 查静态百科) → L3–L5 (3L KDA+ + Core MoE；6 功能组全网 `>=2D` 清醒矩阵原生承载睡眠增量 δ)`** 顺序执行（前置 Prelude 同步按 **`L0 (KDA+ + MoE) → DynPKM #1 → L1 (KDA+ + MoE) → e_t`** 消化静态百科再写 `e_t`；Coda 按 **`L6 (SlotMHA + MoE) → L7 (KDA+ + MoE) → norm_f → lm_head`** 查后收口，每层标准残差）：
   $$\Delta h_t^{\text{step},r} = m_{t,r}\,\big(z_t^{(r)} - h_t^{(r)}\big), \qquad h_t^{(r+1)} = h_t^{(r)} + \Delta h_t^{\text{step},r}, \qquad h_t^{\text{post\_core}} \leftarrow h_t^{\text{post\_core}} + \Delta h_t^{\text{step},r}$$
   - `keep_normal` 前向恒有 $m^{\text{fwd}} \equiv 1$（即 $h^{(r+1)} = z^{(r)}$），推理调节 $\beta_{\text{compute}}$ 或 `loop_bias_offset` 只改临界位 `0↔1`、绝不扭曲已激活步幅度，且与固定 `R` 共享同一流形；
   - 主干已由 Phase 0 5090 千步 `live-Core` 消融**实证锁定 `anchor_orth_decay = 0.0` 纯残差**（Core 输入直接为 $h_{\text{in}} = h^{(r)}$，彻底删去 `v0.3.0` 回退 `0.5*(h + e)` 的隐式锚点拉回，并规避 `anchor = 0.25` 强收缩不动点导致的能力损失）；梯度与 §3.6 纯对数空间乘性 PI 严格正影子价 $\lambda_{\text{loop,eff}} > 0$（基价初值 `0.001`、`kp = 1.0`，目标 `1000` 步由 `4.0 → 2.5`，**并叠加每圈 `L2` 真实跨层带宽联动梯度**；**彻底砍掉 `mu_loop_mod[3]` 人为保底补贴**）直接竞争；小模型 4 步收益耗尽属正常边界，不人为强迫深循环。

### 3.3 全主干 `6` 层正版 `KDA+`（`L0, L1, L3–L5, L7` — 严格对齐 Kimi Linear KDA 原论文 arXiv:2510.26692）
`Prelude L1` 由滑窗替换为 `KDA+`，配合 `SlotMHA` 前移至 `L2 / L6`，全网形成严格对称的 `3:1` 布局（Core 内循环 `L3–L5 → L2` 与 Core 出到 Coda `L3–L5 → L6` 均严隔 3 层 `KDA+`，`L7` 负责输出前序列润色与抄写游标整合；`skip_mm` 跳核词在 `L7 KDA+` 仅走 `q_zero_mask` 更新状态、免跑 `L7` Query 与 MoE）。在保留 `k=4` 因果 `DWConv + SiLU`、post-conv FP32 L2-norm `q, k`、FP32 三角 WY 求逆、Sigmoid 输出门与有界惊喜度 $\tilde{\eta}_{t,h} \in [0, 1]$ 基础上，完整修复 4 处偏离正版 KDA 论文的根因 Bug 及 2 处 `v0.4.0` 探索位 Bug：
1. **正版无跨度上限衰减门控（Mamba2/KDA 参数化）**：砍掉旧版 `logsigmoid(w_a2(silu(w_a1 x)) + a_bias)` 的 `103` 词初始半衰期硬顶与反向梯度消失（`2k` 词跨度梯度萎缩至 `3.35e-4`），回归正版 Kimi Linear KDA 衰减公式（`w_a2(w_a1 x)` 无中间 `SiLU`）：
   $$\log\alpha_{t,h,i}^{\text{base}} = -\exp\!\big(\operatorname{clamp}(a_{\log,h},\, -6,\, 6)\big)\cdot \operatorname{softplus}\!\big((W_{a2} W_{a1} x_t)_{h,i} + a_{\text{bias},h,i}\big)$$
   其中 $a_{\log,h} \in [0, \ln 16]$（线性分布覆盖 $1\times$–$16\times$ 时间尺度），$a_{\text{bias},h,i} = \operatorname{softplus}^{-1}(\operatorname{LogSpace}(0.001, 0.1))$，第 0 步半衰期平滑覆盖 **`0.43–693` 词**且无跨度上限、`a_log` 具备尺度不变梯度（`a_log` 与 `a_bias` 归入 `adamw_nodcy (wd=0)`）；
2. **连续词零额外扣血（修 `dn_skip=1` 锁死 `14.3` 词半衰期 Bug）**：将跳核额外衰减改为严格按多跳步数计费 $\Delta n_{\text{extra}} = \max(\Delta n_{\text{skip}} - 1,\, 0)$，常规连续文本（$\Delta n_{\text{skip}} = 1$）对 $w_n$ 严格产生 **`0.0`** 衰减与 `0.0` 梯度，仅 Core 真实跳核时才按跳步数额外衰减；
3. **耦合正版 Delta-Rule `β ∈ (0, 1)`（修解耦 `β_e=1.0, β_w=0.5` 破不动点 Bug）**：砍掉解耦的 `w_beta_e / w_beta_w`，回归单一耦合 $\beta_{t,h} = c_t\,\sigma((W_\beta x_t + b_\beta)_h) \in [0, 1)$（`b_beta = 0` 初值 `0.5`），严格保持 Delta-Rule 恒等不动点 $(1-\beta)\hat{v} + \beta v = v$，同时每层再省 `4,096` 参；
4. **`c_t=0` 幽灵探针词完全状态不变性**：令 $\log\alpha_{t,h,i} = \mathbb{I}[c_t \ge 0]\cdot c_t\cdot(\log\alpha^{\text{base}}_{t,h,i} - \operatorname{softplus}(w_t)\Delta t_{\text{phys}} - \operatorname{softplus}(w_n)\Delta n_{\text{extra}})$（同步在 Core 中通过 `cummax` 按前一个真活跃词 `m_fwd > 0.5` 计算 `prev_real_idx`、`dt_phys`、`dn_skip` 与 `reset_mask`），使 `explore_0 / probe_skip` 幽灵词既不衰减 $S$、不触发伪文档重置、不劈裂真实词间距，又保留 `c_t=0+` 处精确右导数 STE 梯度；
5. **保留 `explore` 双项写梯度与 `DWConv` 防泄污**：WY 块右端直算 **`rhs = β_w · v - β_e · v_init`** 保留 `explore` 位完整 STE 梯度；Core `L3–L5` 在进 `k=4` 因果深度卷积前将 `explore` 位输入乘 `m_fwd` 置零隔离。

### 3.4 无滑窗三级 `SlotMHA` 金字塔（`L2 / L6`：纯因果 · 统一 `e_t` 压槽 · 去 `M_1` · 方案 A 自适应 `L2` `PageGate` + 纯计数 `SSMax`）
两层 `SlotMHA` 前移至 **`L2`（Core 首层）与 `L6`（Coda 首层）**：① **`L2` 进 Core 第一步先检索**，单圈 `r=0` 即可把情景记忆交给 `DynPKM #2` 和 `L3–L5` 整整 3 层深推，且压槽前全序列 100% 处于同一套纯净 `e_t` 空间并带有完整 `eta_l1`（彻底消灭旧版 `L5` 把跳核多模态 `e_anchor` 与深层 `z` 混拼 `scatter_add` 的特征错配）；② **`L6` 紧贴 Core 出口直吃 `h_post_core`**（`eta` 取活跃位 `eta_l5` / 跳核位 `eta_l1`，零绕路体操），留 `L7 (KDA+ + MoE)` 润色输出。全三层保持**纯 NoPE 且 100% 纯因果**（**彻底删掉 `v0.3.0` 的 `frame_id` 帧内双向分支**——单帧 2D 双向交互已全收口在视觉前端 `2D Axial RoPE`，整个清醒主干 `L0–L7` 全线纯因果），彻底取消独立滑窗层，并落地以下核心规格（砍掉 `age % m_max` 与嵌套二级 STE、零 Routing KL，根治温度/边界 Bug）：

1. **`L0` 共享原文层（固定 `32` 近距原词 + 独立 `64` 历史展开，零独立滑窗层）**：
   - `Prelude` 出口经全局 $W_{\text{raw\_mqa}}$ 写入共享 `k_raw, v_raw [N, 64]`；
   - `L0` 微注意直接包含两个互不抢配额且严格互斥的因果集合：① **紧邻当前查询的最近 `W_local = 32` 个原词**（严格守因果且 `doc_id[j] == doc_id[t]`，零打包跨文档泄题；无条件直读不走 `top-K_1` 筛选，**路由偏置恒为 `0`**；复用已有 `k_raw, v_raw`，零额外 KV 显存、零独立滑窗层，彻底消灭变长槽“2 词塌缩”与吃光历史配额 Bug）；② 两跳检索命中的 **`top-K_1` 历史 `L1` 细槽原文**（仅取 `pos < t - 32` 与近距窗严格互斥防重复计权；**砍掉 `len <= 64` 硬截断**，`ExpandScore` 直接按单位词注意力密度 `alpha / len` 排序使高密针槽天然优先于长水槽，保留中心化路由 STE，每查询严格因果上限 `64` 词，`G=16` 并集仅合并访存，零未来泄题）+ `15% Raw-Drop`。
2. **`L1` 自适应细槽层（冷存句子/短语级，`1/8`，单位球面余弦投影 + 砍 `M_1` 硬上限 + 砍 `mu_slot_head` + 纯 `w_eff`）**：
   - 沿用 `v0.3.0` 实证跑通的每头独立门控压槽原语（`u_b` 线性项统一升级为单位球面余弦投影 $\operatorname{CosLinear}(\operatorname{RMSNorm}(\operatorname{sg}(x_t)),\, w_b;\, 3.0)$〔批前向与 `ingest_step` 流式同式，保留 `6·tanh(s/6)` 安全护栏〕+ `2%` 随机强开 + 无偏合并 STE + **全头统一严格正单标量 `lambda_slot_eff > 0` 对齐冷存总量目标 `T_cold: 0.35 → 0.125`，彻底砍掉 `mu_slot_head` 人为保底补贴**）；
   - **彻底取消人工单槽长度硬上限 `M_1`（无 `age >= m_max` 定时强制切槽）**：按质量守恒把刷水/静音/静止画面硬切与合并单槽在 Softmax 上数学严格等价；交由 `u_b` + `doc_id` 边界自由切分（`2%` 随机强开与 `6·tanh(s/6)` 负责防死梯度），刷水长段可无损压入单槽并直接砍掉 `slot_mha_nvrtc.py` 中 `age % m_max` 跨块取模与溢出回退逻辑；
   - **解耦并纯化 `w_eff`**：取消 `w_eff = b + (1-b)w` 与硬编码 `0.05` 地板，直接用纯 **`w_eff = σ(w_w^T RMSNorm(x) + b_w)`**（仅在归一化分母守标准防除零 `m + 1e-6`），既消灭睡眠调高 `slot_bias` 时水词权重暴涨 20 倍的畸变，又让混合槽内的废话词能压至 `~0.001` 不污染均值。
3. **方案 A：自适应 `L2` 章页门控（`PageGate` · 零嵌套 STE · 严格因果闭合位 · L1 同构无偏 Merge-STE · 零 Routing KL）**：
   - 相比固定 `16` 槽硬打包在话题切换处劈裂语义或混拼异题导致 `[k_min, k_max]` 包围盒虚胖，方案 A 为每头引入轻量独立章页门控 **`PageGate`**（每层仅 `H(d_h + 3)` 参，`200M` 单层 `536` 参、全网 2 层仅 `1,072` 参；关闭 `enable_adaptive_l2_pages = False` 时 100% 退化为固定 `l2_page_size = 16` 打包），实现热显存章页与冷存 `L1` 细槽的正交解耦，且**严守零嵌套 STE 与零 Routing KL**：
   - **零嵌套 STE 特征与头独立单位球面余弦打分（输入严格 `stopgrad(K_slot, M_slot)` 隔离 `SlotGate`）**：对每条有效闭合 `L1` 槽 $s$，记 $\text{same\_prev}_s = (s > \text{head\_start}_h) \land (\text{doc}[s] = \text{doc}[s-1])$，强制开页掩码 $b_s^{\text{forced}} = \neg\text{same\_prev}_s$：
     $$\hat{k}_s = \frac{\operatorname{sg}(\bar{k}_s^{(1)})}{\|\operatorname{sg}(\bar{k}_s^{(1)})\|_2 + 10^{-6}}, \qquad \ell_s = \log\!\big(1 + \max(\operatorname{sg}(m_s^{(1)}),\, 0)\big), \qquad \Delta_{\cos,s} = \mathbb{I}[\text{same\_prev}_s]\cdot \big(1 - \hat{k}_s^\top \hat{k}_{s-1}\big)$$
     $$s_{s,h}^{\text{page}} = \operatorname{CosLinear}\!\big(\hat{k}_s,\, w_{\text{page},k};\, 3.0\big)_h + w_{\text{page},m,h}\,\ell_s + w_{\text{page},\cos,h}\,\Delta_{\cos,s} + b_{\text{page},h}$$
     $$u_{s,h}^{\text{page}} = 6\tanh\!\left(\frac{s_{s,h}^{\text{page}}}{6}\right) - w_{\beta,\text{hot}}\,\big(\log\beta_{\text{hot}} - \log\beta_{\text{bw}}\big), \qquad w_{\beta,\text{hot}} = \operatorname{softplus}(\text{raw\_w\_beta\_page}) > 0, \qquad p_{s,h}^{\text{page}} = \sigma(u_{s,h}^{\text{page}})$$
     其中 $w_{\text{page},k} \in \mathbb{R}^{H\times d_h}$ 经逐头单位归一化后以单次 cuBLAS GEMM + `.gather(1, h_of_s.unsqueeze(1))` 完成计算（完整保留 `108×` 零原子争用加速结构，流式 `_make_page_gate_fn` 预归一化 `wk_u` 保证 100% 数值等价，优化器归入 `adamw_ctrl`），$w_{\text{page},m}, w_{\text{page},\cos} \in \mathbb{R}^H$ 零初始化、$b_{\text{page},h}$ 初值为 `page_gate_bias_init = -0.15`（归入 `adamw_nodcy (wd=0)`）；Pareto 推理偏置直接感知热存/带宽相对价格比 $\log(\beta_{\text{hot}} / \beta_{\text{bw}})$（热显存贵则合页、PCIe 带宽贵则拆细热页，显式传入 `page_bias_offset` 时仍直接覆盖）。
   - **硬切页规则、安全上限 $G_{2,\max} = 32$ 与物理热存总量控率**：训练期对非强制槽叠加 $\varepsilon_{\text{page}} = 0.005$（原 `0.02` 过高）随机强开探针 $b_s^{\text{rand}}$；满足 $b_s^{\text{forced}} \lor b_s^{\text{rand}} \lor (p_{s,h}^{\text{page}} \ge 0.5)$ 或当前页已累积满安全上限 **`l2_page_max_slots`**（$G_{2,\max} = 32$，自原 `64` 收紧以消除 bbox 偏爱超大页与长尾 straggler）个 `L1` 槽时，即在槽 $s$ 硬切新章页（`page_hard_open[s] = 1`）。**关键物理口径升级**：彻底修正旧版按每层 `P/S` 比率计费导致 `L6` 虚高惩罚压死 `L2`（`page_rate_l2 = 0.0`）的错账——热存轴改按全局物理总量 $C_{\text{hot}} = \frac{\sum_{L2,L6}\sum_s p_s^{\text{page}}\text{nf}_s}{2 B T H}$ 对齐 $T_{\text{hot}} = T_{\text{cold}} \cdot T_{\text{page\_rate}}$（稳态 $0.125 \times 0.0625 = 0.0078125 = 1/128$ 页/词/头/层，既有 `page_target_rate = 0.0625` / `page_warmup_rate = 0.15` 配置键名零破坏），步内统计仅计纯策略 $\mathbb{I}[u_{s,h}^{\text{page}} \ge 0] \land \text{same\_prev}_s$ 并除以物理 token-头数 $B T H$（剥离 `page_rand_open` 与 `G_2_max` 噪底），同时与 §3.6 带宽轴的连续保守拆合势 $g_{\text{int}}/g_{\text{bnd}}$ 形成热存 vs 带宽双力平衡（高频热肥页自动拆分、冷页自然合并）。
   - **100% 严格质量守恒 + `[k_min, k_max]` 严上界包围盒**：对页 $p$ 所含槽区间 $[s_{\text{start}}..s_{\text{end}}]$（槽数 $c_p \le G_{2,\max}$）：
     $$M_p^{(2)} = \sum_{s \in p} m_s^{(1)}, \qquad \bar{k}_p^{(2)} = \frac{1}{M_p^{(2)}}\sum_{s \in p} m_s^{(1)}\bar{k}_s^{(1)}, \qquad \bar{v}_p^{(2)} = \frac{1}{M_p^{(2)}}\sum_{s \in p} m_s^{(1)}\bar{v}_s^{(1)}$$
     $$k_{\min,p} = \min_{s \in p}\bar{k}_s^{(1)}, \qquad k_{\max,p} = \max_{s \in p}\bar{k}_s^{(1)}, \qquad \operatorname{Score}_{\text{bbox}}(q, p) = \sum_{i=1}^{d_h}\max(q_i k_{\min,p,i},\; q_i k_{\max,p,i}) \ge \max_{s \in p}(q^\top \bar{k}_s^{(1)})$$
     第一跳路由得分始终为数学严格上界、绝不漏同页反号双针；语义自适应切页进一步将相关槽聚入同页，直接收紧包围盒。
   - **严格因果闭合位 `page_close_pos[p]`（保证并行 prefill ↔ 逐 token streaming 100% 数值等价、零未来泄漏）**：
     $$\text{page\_close\_pos}[p] = \begin{cases} \text{slot\_ends}[s_{\text{end}}], & c_p = G_{2,\max} \;\lor\; \big(s_{\text{end}} + 1 < \text{bh\_end} \land \text{doc}[s_{\text{end}}+1] \ne \text{doc}[p]\big) \\ \text{slot\_ends}[s_{\text{end}}+1], & s_{\text{end}} + 1 < \text{bh\_end} \land \text{doc}[s_{\text{end}}+1] = \text{doc}[p]\;\text{（被下一同文档闭合槽切开）} \\ 2^{31} - 1, & \text{该头最后一个未满页（未闭合）} \end{cases}$$
     关键因果直觉：流式解码下若页 $p$ 未满 $G_{2,\max}$ 且未遇文档边界，必须等下一个 `L1` 槽 $s_{\text{end}}+1$ 闭合后才能对其运行 `PageGate` 确认切页，故页 $p$ 直到 $\text{slot\_ends}[s_{\text{end}}+1]$ 才算因果闭合。由此任意查询 $q_{\text{tok}}$ 仅把满足 $\text{page\_close\_pos}[p] < q_{\text{tok}}$ 的页作为已闭合 `L2` 粗页，所有 $\text{page\_close\_pos}[p] \ge q_{\text{tok}}$ 的未闭合页（自适应模式下至多 2 页、上限 $2 G_{2,\max}$ 槽）内已闭合 `L1` 细槽统一在 `L1` 分辨率直读，并行 prefill 与逐 token `step_decode` 严格逐位等价（实测 FP32 最大偏差 `4.77e-7`）。
   - **L1 同构无偏 Merge-STE 反向传播（前向 0 偏置，零 Routing KL）**：前向 100% 采用硬切页结果；反向从下游 `l2_hot_read_v4` / `l2_twohop_expand_attn_v4` 接收 6 路页梯度 $(g_{\bar{k}}, g_{\bar{v}}, g_M, g_{\log M}, g_{k_{\min}}, g_{k_{\max}})$ 并完整链式反传至 $(\bar{k}_s^{(1)}, \bar{v}_s^{(1)}, m_s^{(1)})$；同时在每个非强制且前页未触顶 $G_{2,\max}$ 的相邻同文档页边界 $s_{\text{start}}(p_2)$（$p_1 = p - 1,\, p_2 = p$），由 `l2_pack_bwd_ste_kernel` 计算与 `L1 SlotGate` 严格同构的一阶切/并灵敏度（含 `[k_min, k_max]` 包围盒收紧效应，令 $k_{\min,12} = \min(k_{\min,p_1}, k_{\min,p_2})$、$k_{\max,12} = \max(k_{\max,p_1}, k_{\max,p_2})$）：
     $$\frac{\partial \mathcal{L}}{\partial p_{s_{\text{start}}(p_2)}^{\text{page}}} = \left(\frac{M_{p_2} g_{\bar{k},p_1} - M_{p_1} g_{\bar{k},p_2}}{M_{p_1} + M_{p_2}}\right)^{\!\top}\!\!(\bar{k}_{p_1} - \bar{k}_{p_2}) + \left(\frac{M_{p_2} g_{\bar{v},p_1} - M_{p_1} g_{\bar{v},p_2}}{M_{p_1} + M_{p_2}}\right)^{\!\top}\!\!(\bar{v}_{p_1} - \bar{v}_{p_2}) + \sum_{\bullet \in \{\min,\max\}}\Big(g_{k_\bullet,p_1}^\top (k_{\bullet,p_1} - k_{\bullet,12}) + g_{k_\bullet,p_2}^\top (k_{\bullet,p_2} - k_{\bullet,12})\Big)$$
     同质相邻页梯度精确归零，语义异质页自然获得正向切页推力，全程零 Routing KL 辅助项。
4. **单 Softmax 精确合并两跳 + 纯 token 计数 `SSMax`（全模态 100% 精确、零温度漂移）**：
   - 选出 `top-K_2` 历史已闭合 `L2` 页（$\text{page\_close\_pos}[p] < q_{\text{tok}}$；`4k` 预训练设 `l2_top_pages = 4` 以激活真实 `L2` 稀疏路由并提速 4×，`1M–10M` 长程推理零参数调升至 `16`）后，在**同一个 Softmax** 内将这 `top-K_2` 页的粗槽项直接替换为其变长展开的精确 `L1` 子槽（每页 $c_p \le G_{2,\max} = 32$，再拼上全部未闭合尾页的已闭合 `L1` 细槽与开放尾槽）——因 $M_p^{(2)} = \sum m_s^{(1)}$ 严格守恒且两跳与热路共用同一 `page_close_pos[p] < q_tok` 判据，零漏算、零重复计权、零额外融合门；同时从展开的 `L1` 细槽按单位词密度 `ExpandScore`（含 `alpha / len`）选出 `top-K_1 = 4..8` 进入 `L0` 微注意；
   - **纯计数 `SSMax`**：因 `L2/L6` 全程纯因果，对数项直接取当前文档内因果可见总 token 计数 $N_{\text{vis}}(t) = t - \text{doc\_start} + 1$（1 次整数减法），对文本、音频、图像全模态严格精确，且与开槽率、开页率、睡眠高预算、`1:1` 无损模式**100% 无关**：
     $$\text{scale}^{\text{ss}}_{t,h} = \frac{1 + \gamma_h^{\text{ss}}\,\log\!\big(\max(1,\, N_{\text{vis}}(t))\big)}{\sqrt{d_h}}$$
5. **热显存优先的懒拉冷存门控 `FetchGate`（跨层带宽 `λ_bw`，每层仅 `4,112` 参）**：
   - 与 §3.2 `LoopGate` **完全统一于同一套对称梯形探针 STE（$\varepsilon = 0.05$）原语**，按头决定当前查询是否值得花跨层带宽从冷内存展开历史 `L1/L0`：
     - **先算热显存快路 `o_hot`（0 PCIe）**：仅读常驻热显存的已闭合 `L2` 粗页（$\text{page\_close\_pos}[p] < q_{\text{tok}}$）+ 未闭合尾页（至多 2 页）的已闭合 `L1` 细槽 + 开放尾槽，以及热显存内 `L0` 本地 `32` 近距原词（$o_{t,h}^{\text{local32}}$），同时随手得到热显存 `L2` 注意力分布的长度无关归一化熵 $\tilde{H}_{t,h}^{(L2)} = \frac{H_{t,h}^{(L2)}}{\log(\max(2,\, N_{\text{hot}}))} \in [0, 1]$；
     - **门控打分（输入严格 `stopgrad` 隔离主干，单位球面余弦投影 `α=3.0`，批前向与 `attend_step` 流式同式）**：
       $$s_{t,h}^{\text{fetch}} = \operatorname{CosLinear}\!\big(\operatorname{RMSNorm}(\operatorname{sg}(x_{q,t})),\, w_{\text{fetch}};\, 3.0\big)_h + w_{\text{ent},h}\,\operatorname{sg}(\tilde{H}_{t,h}^{(L2)}) + b_{\text{fetch},h}$$
       $$u_{t,h}^{\text{fetch}} = 6\tanh\!\left(\frac{s_{t,h}^{\text{fetch}}}{6}\right) - w_{\beta,\text{bw}}\,\log\beta_{\text{bw}}, \qquad w_{\beta,\text{bw}} = \operatorname{softplus}(\text{raw\_w\_beta\_bw}) > 0, \qquad p_{t,h}^{\text{fetch}} = \sigma(u_{t,h}^{\text{fetch}})$$
       （推理期显式传入 `bw_bias_offset` 时直接替代 $-w_{\beta,\text{bw}}\log\beta_{\text{bw}}$。）
     - **对称梯形探针切换（`0 ↔ 1` 零分布跳变 + 冷路径永不失梯）**：训练期记 `want` $= (p_{t,h}^{\text{fetch}} \ge 0.5)$——`want = 1` 走 `95%` 正常拉冷（$m_{\text{fwd}} = 1, s_{\text{STE}} = \frac{0.5}{1-\varepsilon}$）+ `5%` `probe_skip`（$m_{\text{fwd}} = 0, s_{\text{STE}} = \frac{0.5}{\varepsilon}$）；`want = 0` 走 `90%` 跳过 + `5%` `explore_0`（$m_{\text{fwd}} = 0$）+ `5%` `explore_1`（$m_{\text{fwd}} = 1$，确保冷 `L1/L0` 检索路径即使低拉取率也永久收到真实梯度），两者均取 $s_{\text{STE}} = \frac{0.5}{\varepsilon}$；令 $m_{t,h}^{\text{fetch}} = \operatorname{sg}(m_{t,h}^{\text{fetch,fwd}}) + s_{\text{STE}}\,\big(p_{t,h}^{\text{fetch}} - \operatorname{sg}(p_{t,h}^{\text{fetch}})\big)$，仅对参与探针或 `want = 1` 位触发冷内存 `L2→L1` 与 `L1→L0` 展开得到 $o_{t,h}^{\text{full}}$ 与 $o_{t,h}^{\text{raw\_full}}$：
       $$o_{t,h}^{\text{coarse}} = o_{t,h}^{\text{hot}} + m_{t,h}^{\text{fetch}}\,\big(o_{t,h}^{\text{full}} - o_{t,h}^{\text{hot}}\big), \qquad o_{t,h}^{\text{raw}} = o_{t,h}^{\text{local32}} + m_{t,h}^{\text{fetch}}\,\big(o_{t,h}^{\text{raw\_full}} - o_{t,h}^{\text{local32}}\big)$$
     - 推理期 `80%–90%` 普通词 `m_fetch^fwd = 0` 直接跳过冷拉取（**0 PCIe 往返**）；因 $M_p^{(2)} = \sum m_s^{(1)}$ 严格质量守恒，`o_hot` 与 `o_full` 同温度、同流形，切换零震荡。

### 3.5 Phase 3A：蝶形双翼 6 功能组全网睡眠教师与零 OOM 隐态 Clairaut-JVP（实现：`src/sleep_v4.py`）

单靠冻结主干仅改 `L5` 单层专家，在严格零漏题反事实考卷上自由度不足（实测 `0.0%`）；而朴素全网 NTP 统一学习率会在 1D 温度标量（如 `ssmax_gamma`）或混合层上剧烈震荡遗忘。因此 `v0.4.0` 正式采用**经本机 4 项零漏题 GPU 实测过关的 Phase 3A 6 功能组全网睡眠教师方案**（Phase 3B 主动 REM 造梦与 Outcome-RL 延至 200M+ 20B 预训跨过 `Pass@K > 0` 门槛后再独立验证启用）：

1. **拓扑无关 6 功能组矩阵分区与三类严格禁区（`classify_sleep_param_6grp`）**：
   - 将清醒主干可塑权重划为 6 个与层数无关的功能组：`routed_moe`、`dyn_pkm`、`mixers`、`shared_ffn`、`routers`、`embed`（`50M → 200M → 8.3B` 零改动扩展；200M 现行口径共 **`135` 张 `>=2D` 矩阵 / `196,838,400` 参〔`196.84M`〕**：`dyn_pkm 7 / embed 1 / mixers 71 / routed_moe 24 / routers 8 / shared_ffn 24`，随 `b5d413f` 耦合 `w_beta` 由早期 `141` 张收口至 `135` 张），增量统一表示为 $W = \phi_0 + \delta$（启动时 $\delta \equiv 0$，预训练基座 $\phi_0$ 永不衰减）；
   - **严禁进入 $\delta$ 的三类参数**：① **全部 1D 标量/温度/Norm/偏置**（`p.ndim < 2`，根除 `ssmax_gamma` 等 72× 梯度幅值引爆注意力）；② **全部 1D 深度卷积核**（`p.ndim == 3 and p.shape[1] == 1`，如 `q_conv/k_conv/v_conv`）；③ **全部 STE 硬件预算控制器**（`LoopGate / SlotGate / PageGate / FetchGate / raw_w_beta_*`，含 2D `w_page_k`）及睡眠双翼与多模态前端；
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
   - **恒定 `O(1)` 显存计算**：全程通过 `forward_waking_hidden_v4` 截获 $h_{\text{final}} \in \mathbb{R}^{B\times T\times d}$ **永不分配 `[B, T, 65536]` 全词表 logit 张量**；以 `C = 512` 分块解析计算 $\partial \mathcal{L}_{\text{con}}/\partial z_c = (w^{\text{obs}}+w^{\text{dis}})p_c - w^{\text{dis}} q_c - w^{\text{obs}} e_y$ 与 $\nabla_{W_{\text{lm}}}$，锚定池仅存 `uint16/long` 词 ID 按需重算 $h_{\text{base}}^{\text{anc}}$（`212.14M` [`212,137,791`] / `V=65,536` 在 8GB 4060 Ti 上峰值仅 `5.18 GiB`，`T=4096` 分块显存恒定 `384 MiB`）；
   - **路由加权稀疏命中质量与 `1/fan_in` μP 更新**：对 MoE 路由专家算 $M_e = \sum_{t \in \mathcal{I}_e} g_{t,e}\,\eta_t^{\text{tot}}$、DynPKM 槽算 $M_s = \sum_t w_{t,s}\,\eta_t^{\text{tot}}$、输入词表行算 $M_v = \sum_{x_t=v} \eta_t^{\text{tot}}$，对应单元有效写入质量 $s_u = \frac{M_u}{1+M_u}$（稠密矩阵取 $s_{\text{chunk}}$）；结合精确 μP 缩放 $c_{\text{fan}}(W) = 1 / d_{\text{in}}$（$m(W) \in \{0..5\}$）：
     $$\delta_W \leftarrow \big(1 - \gamma_{m(W)}\,s_u\big)\,\delta_W - \alpha_{m(W)}\,\frac{1}{d_{\text{in}}(W)}\,\nabla_W \mathcal{L}_{\text{con}}(\phi_0 + \delta)$$
     未命中专家/槽/词表行严格 $s_u = 0$ 零衰减，且全程用 `torch.autograd.grad` 绝不清空清醒主干 `.grad`（100% 兼容梯度累积与 DDP）。

4. **第三幕：零 OOM 冻结掩码隐态 Clairaut-Swap JVP 元反向与实测签收**：
   - 外层段 2（+ 可选旧数据防遗忘）产出清醒参数梯度 $u = \nabla_\theta \mathcal{L}_2(\phi_0 + \delta_{\text{new}})$，令方向 $v_W = \alpha_{m(W)} d_{\text{in}}^{-1} u_W$；
   - **冻结全部离散掩码**（MoE top-k、DynPKM top-k、SlotGate `b_flags`、PageGate `page_hard_open`、L2 `top_pages`、STE）在原位 $\phi_0 + \delta_{\text{prev}} \pm h v$ 跑 2 遍 FP32 `no_grad` 隐态探针得 $dh = \frac{h_+ - h_-}{2h} \in \mathbb{R}^{B\times T\times d}$（`T=4096` 仅 `16 MiB`）与锚定标量导数 $c_{\text{anc}} = \frac{\mathrm{KL}_+ - \mathrm{KL}_-}{2h}$；
   - 由精确乘积法则 $dz_c = dh_c W_{\text{lm}}^\top + h_{\text{mid},c} V_{\text{lm}}^\top$ 分块合成 Clairaut 交换标量目标（叠加精确锚定项 $-\lambda_{\text{anc}} s_{\text{chunk}} c_{\text{anc}}$），一次性把二阶元梯度写入睡眠双翼与 5 个控制头，并同步反传 `sleep_budget_loss` 至 STE 预算控制器；
   - **本机 RTX 4060 Ti 4 项零漏题实测签收**：① **真 NVRTC 隐态 JVP 验梯**：7/7 睡眠参数组符号全对，核心头相对有限差分误差 `0.89%–4.70%`；② **212.14M (`212,137,791`) / 65k 显存压测**：`T=1024` 仅 `1.67s / 5.18 GiB`、step-0 `KL = 0.00e+00`；③ **严格单次出现零漏题反事实考卷（Bench 3A）**：准确度 **`40.6%`**（`p_right = 2.1× p_wrong`，晚间纠错权重为上午错题 `3.0×`，旧题保持 `93.8%`），而 `No-Sleep / 旧 L5-Only / Naive NTP / Anchored Naive` 全部为 **`0.0%`**；④ **真实 65k BPE 长文档 + 固定 8 篇旧文 20 晚（Bench 4）**：文档专属净记忆增益 **`+0.5019 nats`**、单晚旧文漂移 **`-0.2310`**、20 晚 `rel_norm` 稳控于 **`1.03%`**。

### 3.6 四维统一物理硬件总量预算、单位球面余弦门控、纯对数空间乘性 PI 与 `+4` 标量帕累托前沿训练
把模型全部可微控制门控严格对齐到真实硬件的四条**正交物理总量瓶颈**（全部除以总 token 数并按当前步目标 $T_k(\text{step})$ 归一化为无量纲比值 $C_k / T_k$；`LoopGate` 与 `FetchGate` 统一对称梯形探针 STE，`SlotGate` 与 `PageGate` 统一无偏 Merge-STE；**全四门控统一单位球面余弦投影 `_cosine_linear(x, W; scale=3.0)`**，零新增参数，总参精确保持 `212,137,791`）：

| 物理硬件轴 | 报价 / 严格正影子价 (`λ > 0`) | 物理总量 $C_k$ 与目标 $T_k(\text{step})$（200M 稳态） | 梯度受控门控与物理闭环 |
| :--- | :--- | :--- | :--- |
| **算力（FLOPs / 延迟）** | `β_compute` / `λ_compute` (`lambda_loop_eff`) | $C_{\text{compute}} = \frac{1}{BT}\sum_{b,t,r}\text{alive\_valid}\cdot w_{\text{HT}}(r)\cdot p_{b,t,r}$；$T_{\text{comp}}: 4.0 \to \mathbf{2.5}$ 圈/词 | **`LoopGate`**（叠加每圈 `L2` 真实跨层带宽联动梯度）；MoE 保持固定 `top-4` 守住批量 GEMM 吞吐。 |
| **冷存容量（RAM `L1` 细槽池）** | `β_cold`（别名 `β_storage`）/ `λ_cold` (`lambda_slot_eff`) | $C_{\text{cold}} = \frac{\sum_{L2,L6} p_b\cdot \text{nf}}{\sum_{L2,L6} \text{nf}}$（L2+L6 非强制 `L1` 冷槽 / 词 / 头 / 层）；$T_{\text{cold}}: 0.35 \to \mathbf{0.125}$ (`1/8`) | **`SlotGate`**；独立控制冷内存 `L1` 细槽粒度，不虚增热页账单。 |
| **热存容量（VRAM `L2` 章页表）** | `β_hot` / `λ_hot` (`lambda_page_eff`) | $C_{\text{hot}} = \frac{\sum_{L2,L6}\sum_s p_s^{\text{page}}\cdot\text{nf}_s^{\text{page}}}{2 B T H}$；$T_{\text{hot}} = T_{\text{cold}}\cdot T_{\text{page\_rate}}$（稳态 $0.125\times 0.0625 = \mathbf{0.0078125 = 1/128}$ 页/词/头/层） | **`PageGate`**；彻底修正旧 `P/S` 错账，解耦 `L2`/`L6` 冷存压缩率差异，既有 `page_target_rate` 配置键零破坏；关闭 `enable_adaptive_l2_pages` 时自动钉死 `β_hot = 1.0` 且不更新 `λ_hot`。 |
| **跨层带宽（冷→热 PCIe 真实搬运冷槽当量）** | `β_bw` / `λ_bw` (`lambda_bw_eff`) | $C_{\text{bw}} = \frac{1}{2BTH}\sum_{L2\text{全圈}+L6}\text{valid}_q\cdot w_{\text{HT}}\cdot f_q\cdot\big(\sum_{p\in\text{Top}K_2} c_p + w_{L0} N_{\text{raw\_hist}}\big)$；$T_{\text{bw}} = \frac{T_{\text{comp}}+1}{2}\,T_{\text{fetch\_rate}}\,(K_2 G_2 + w_{L0}\cdot 32)$（$w_{L0} = \frac{d_{\text{raw}}}{2 H d_h} = 0.125$，200M 稳态 $= \mathbf{17.85}$） | **三方联合梯度流向 `FetchGate`、`PageGate`（连续保守拆合势 $g_{\text{int}}/g_{\text{bnd}}$）与 `LoopGate`（每圈 `L2` 带宽联动）**；彻底封堵 32 槽肥页逃逸搬运成本的漏洞。 |

1. **跨层带宽 `C_bw / T_bw` 的三方联合梯度与 `PageGate` 连续保守拆合势**：
   - 令 $w_{L0} = \frac{d_{\text{raw}}}{2 H d_h}$（`enable_raw_expand=True` 且 200M 下 $= 0.125$，关闭时 $= 0$），$N_{\text{raw,cap}} = \max(0, \min(32, \text{max\_raw\_tokens} - W_{\text{local}})) = 32$，每个查询单次冷拉的真实搬运冷槽当量 $\text{bw\_slots}_{q,h} = \sum_{p \in \text{Top}K_2(q,h)} c_p + w_{L0}\cdot \operatorname{clamp}(q_{\text{pos}} - W_{\text{local}},\, 0,\, N_{\text{raw,cap}})$：
     - **`FetchGate` ($p_{q,h}^{\text{fetch}}$)**：L2 每圈（带 Horvitz-Thompson 权重 $w_{\text{HT}}(r)$）与 L6 单趟直接按 $\frac{\text{bw\_slots}_{q,h}}{T_{\text{bw}}}$ 加权反传，统一除以 $2 B T H$（不再除以有效查询数）；
     - **`PageGate` ($p_s^{\text{page}}$，连续保守拆合势、零前向偏移)**：仅在首次前向（`grad_ckpt` 重算时不双计）累加 L2（全圈 $w_{\text{HT}}(r)$ 加权）与 L6 每张闭合 `L2` 页的热命中质量 $H_p = \sum_{q,h}\mathbb{I}[p\in\text{Top}K_2(q,h)]\,\text{valid}_q\,w_{\text{HT}}\,\operatorname{sg}(f_{q,h})$。对每个非强制同文档有效槽 $s$ 所属页 $p$（起始槽 $\text{st}_p$、槽数 $c_p$，槽 $s$ 左侧槽数 $L = s - \text{st}_p$、右侧槽数 $R = c_p - L$），定义页内切分与边界合并两态严格连续的带宽势：
       $$g_{\text{int}}(s) = H_p\cdot\frac{2 L R}{c_p} \quad (s > \text{st}_p), \qquad g_{\text{bnd}}(s) = H_{p-1}\cdot c_p + H_p\cdot c_{p-1} \quad (s = \text{st}_p)$$
       向总预算损失叠加零前向偏移代理项 $-\frac{\lambda_{\text{use}}^{\text{bw}}}{2 B T H\cdot T_{\text{bw}}}\sum_s \operatorname{sg}(g_{\text{bw}}(s))\cdot\big(p_s^{\text{page}} - \operatorname{sg}(p_s^{\text{page}})\big)$：被高频命中的热肥页（尤其 L2 多圈复查的热页）收到强正向开页推力（拆分减小 $c_p$），冷页则由 $C_{\text{hot}} / T_{\text{hot}}$ 自然合并；
     - **`LoopGate` ($p_{b,t,r}$)**：在每圈 $r$ 捕获本圈 `L2` 每 token 真实带宽当量 $\text{bw\_run\_tok}_{b,t} = \frac{1}{2H}\sum_h \operatorname{sg}(p_{b,t,h}^{\text{fetch}})\,\text{valid}_{b,t}\,\text{bw\_slots}_{b,t,h}$（压实模式下非活跃槽以本圈有效均值填充以消阶跃偏置），叠加联动项 $\frac{1}{BT}\sum_{b,t,r}\lambda_{\text{use}}^{\text{bw}}\cdot\frac{\operatorname{sg}(\text{bw\_alive}_{b,t,r})}{T_{\text{bw}}}\cdot p_{b,t,r}\cdot\text{alive\_valid}_{b,t,r}\cdot w_{\text{HT}}(r)$。
   - **四维统一预算总损失**：
     $$\mathcal{L}_{\text{budget}} = \lambda_{\text{use}}^{\text{comp}}\,\frac{C_{\text{compute}}}{T_{\text{comp}}} + \lambda_{\text{use}}^{\text{cold}}\,\frac{C_{\text{cold}}}{T_{\text{cold}}} + \lambda_{\text{use}}^{\text{hot}}\,\frac{C_{\text{hot}}}{T_{\text{hot}}} + \lambda_{\text{use}}^{\text{bw}}\,\frac{C_{\text{bw}}}{T_{\text{bw}}}\Big|_{\text{Fetch + Page(保守势) + Loop(L2联动)}}$$
2. **纯对数空间乘性 PI 控制器（5 步短 EMA · 尺度不变临界阻尼 · 严守 KKT $\lambda > 0$）**：
   - 旧版加性 PI（$\lambda_{\text{eff}} = \lambda_{\text{base}} + K_P e_{\text{ema}}$）将固定绝对量纲比例项叠加在横跨 5 个数量级的乘性积分基价上，在 `tier1_32k_plan_a_v2` 实测中多次把 $\lambda_{\text{eff}}$ 拉至负值（违背 KKT $\lambda \ge 0$、制造鼓励浪费资源的负价格补贴）且在大/小 $\lambda$ 下阻尼严重失衡。现升级为**全四轴统一纯对数空间乘性 PI**（5 步短 EMA `0.8/0.2`，基价初值 `0.001`，`dual_lr = 0.03`，无量纲对数比例系数统一默认 **`loop_kp = slot_kp = page_kp = bw_kp = 1.0`**）：
     $$e_{\text{ema}}^{(k)} = 0.8\,e_{\text{ema}}^{(k-1)} + 0.2\,\operatorname{clip}\!\left(\frac{\bar{C}^{(k)} - T_k^{(k)}}{\max(T_k^{(k)},\, 10^{-4})},\, -1,\, 2\right)$$
     $$\lambda_{\text{base}}^{(k)} = \operatorname{clip}\!\left(\lambda_{\text{base}}^{(k-1)}\,\exp\!\big(\eta_{\text{dual}}\,\text{lr\_mult}\cdot e_{\text{ema}}^{(k)}\big),\, 10^{-5},\, 2.0\right)$$
     $$\lambda_{\text{eff}}^{(k)} = \operatorname{clip}\!\left(\lambda_{\text{base}}^{(k)}\,\exp\!\big(\operatorname{clip}(K_P\,e_{\text{ema}}^{(k)},\, -2.0,\, 2.0)\big),\, 10^{-5},\, 4.0\right), \qquad \lambda_{\text{use},k}(\beta_k) = \beta_k\cdot\lambda_{\text{eff},k} > 0$$
   - 四轴全程严格 $\lambda_{\text{eff},k} \ge 10^{-5} > 0$（严守 KKT 互补松弛、零负补贴、零 `clamp_min/clamp_max` 分段补丁），无论 $\lambda_{\text{base}}$ 处于 `1e-4` 还是 `0.2` 均保持相同相对阻尼倍率；模型同步提供 `reset_dual_step_counters()` 清零四轴全部步内缓冲（含 `_step_page_tok_cnt`、`_step_bw_slots_sum`、`_step_bw_tok_cnt`），并在 `post_step()` 单次融合 DDP `all_reduce` 中同步归约。
3. **单调自校准报价灵敏度 $w_\beta = \operatorname{softplus}(\text{raw\_w\_beta}) > 0$（全网仅 `+4` 标量）与帕累托前沿训练**：
   - Phase 0 5090 千步实证暴露：固定写死 `-log(β)` 在睡眠 $\beta = 0.2$ 时强灌 `+1.609` logit 偏置，会把 **`98%+` 的简单词一起硬推至 `r = 7`**。为此四轴各引入 `1` 个单调正标量（`raw_w_beta_loop`、`raw_w_beta_slot`、`raw_w_beta_page`、`raw_w_beta_bw`，初始化为 $\log(e - 1)$ 使 $w_\beta = 1.0$，统一置入 `adamw_nodcy (wd = 0.0)`；`enable_adaptive_l2_pages = False` 或显式传 `*_bias_offset` 时在训练态附带 `0.0 * raw_w_beta_*` 哑连接确保 DDP `find_unused_parameters=False` 零报错）：
     $$u_\bullet = 6\tanh\!\left(\frac{s_\bullet}{6}\right) - w_{\beta,\bullet}\,\log\beta_\bullet \quad (\bullet\in\{\text{loop},\text{slot},\text{bw}\}), \qquad u_{\text{page}} = 6\tanh\!\left(\frac{s_{\text{page}}}{6}\right) - w_{\beta,\text{hot}}\,\big(\log\beta_{\text{hot}} - \log\beta_{\text{bw}}\big)$$
   - **`80%` 清醒批次**：取基准报价 $\beta_\bullet = 1.0$（对数偏移恒为 `0.0`）、`record_stats = True`，平稳更新四轴 $\lambda_{\text{base}}$ 与 $e_{\text{ema}}$；
   - **`20%` 清醒批次 + 全部睡眠批次**：四轴各自独立对数均匀抽样 $\beta_{\text{compute}}, \beta_{\text{cold}}, \beta_{\text{bw}} \in [0.2,\, 2.0]$，**热页轴单独收紧保护下界 $\beta_{\text{hot}} \in [0.5,\, 2.0]$**（防止 $\beta_{\text{hot}} = 0.2$ 将 `page_rate` 拉爆至 `0.5–1.0` 引发 `64k` 单步尖峰；关闭自适应 `L2` 页时钉死 $\beta_{\text{hot}} = 1.0$；睡眠期统一取 $\beta_\bullet = 0.2$），`record_stats = False` 不扰动基准对偶态，同时保持帕累托偏置可微，端到端自动校准四轴真实价格弹性。
   - **收益**：仅 `+4` 个标量即让同一套权重从预训练学出平滑单调的四维硬件帕累托前沿——部署至端侧、`4060 Ti 8GB`（热 VRAM / PCIe 紧、主机 RAM 宽）、`5090 / B200`（算力与热显存充裕）或夜间睡眠时，只需填入该硬件的四项相对报价 $(\beta_{\text{compute}}, \beta_{\text{cold}}, \beta_{\text{hot}}, \beta_{\text{bw}})$，模型原生输出最优资源分配，杜绝简单词被过推至满深、杜绝门控饱和死区且拧旋钮零外推漂移。

### 3.7 完备流式状态包 `LoopOmniV4State`（修齐 `T=1` 等价缺失项）
统一封装流式状态 `LoopOmniV4State`，确保预填充与 `T=1` 增量解码数值严格等价：
- `kda_states[3 + 3·R_max]` + `dwconv_buf[3 + 3·R_max, 3, 3d]`：`L0, L1, L7` 各 `1` 份 + Core `L3–L5` 每圈 `r = 0..R_max-1` 各自独立 `1` 份 FP32 矩阵态（200M `27` 份 = `3.38 MiB`）与 `k=4 DWConv` 尾缓冲（`0.24 MiB`）；
- `last_active_{pos, t_phys, doc_id}[R_max]`：按圈记录上次真活跃词的全局位置、时间戳与文档 ID，确保跨步停机时的精确 $\Delta n_{\text{skip}}$ 与跨文档强制重置（彻底杜绝文档切换在浅圈停机导致深圈混入旧文档脏态）；
- `pyramid[2]`：`L2/L6` 增量 `L0/L1/L2` 池、`L1` 开放尾槽、`eta_prev / k_prev` 及与并行 `page_close_pos[p]` 逐式对齐的流式 `PageGate` 状态机（维护每头待定 `L2` 页缓冲与 `prev_K_slot / prev_doc_id`：每当一个 `L1` 槽闭合时运行同式 `PageGate`，触发新开页则立即闭合前一待定页并封入热 `L2` 页表、开启新待定页；否则并入当前待定页并在达到 `l2_page_max_slots = 32` 时立即封页，与并行 prefill 严格等价）；及音频 `Conv1d` 尾缓冲；
- 全网 6 组睡眠增量 `sleep_delta` 与流式状态解耦，睡醒后经 `merge_sleep_delta_` 原位合并进权重并刷新 BF16 影子（或推理期通过 `apply_sleep_delta` / `--sleep-delta` 上下文可逆挂载），清醒期零额外推理开销。

### 3.8 Tier-1 长上下文不断梯混训与原生 `KDA+` Carry 架构
为打破固定 `4k` 短窗截断（使 `L2` 章页与 `KDA+` 长衰减门控在预训练期即直面 `32k/64k` 真实长程依赖），`v0.4.0` 在数据流、模型前向与训练调度三层原生落地 Tier-1 长上下文不断梯混训：
1. **解除前向硬长度锁**：删除 `LoopOmniV4Model.forward()` 中 `T > cfg.sequence_len` 的历史硬抛错——骨干全线纯 NoPE + `KDA+`，无绝对位置表，`t_phys / doc_id / frame_id` 与 `_effective_m_max(T)` 天然支持任意 `T >= 1`（`32k / 64k / 131k+` 零越界）。
2. **多路去相关流（`train.multi_lane_batch = true`）**：
   - `TokenStream(multi_lane=True)`（`src/dataloader.py`）与 `MMShardedDataset(multi_lane_text=True)`（`src/mm_dataloader.py`）为微批 `B` 条泳道在语料分片上维护均匀错开的独立文档游标，彻底消除单游标切片导致的同微批相邻行 `99.9%` 同文档相关性（Wave 2 消融 50M 单独贡献 `-0.0688 bpb` 且 0 FLOPs 成本）；
   - 每批同步返回设备/主机衔接掩码 `lane_continued [B]`（`bool`，标记该泳道本批首 token 是否无缝续接上批同文档且未换书/回绕），`state()` / `load_state()` 完整保存恢复全部泳道游标并支持 1–8 卡重分片与旧单游标 state 向后兼容。
3. **原生零同步 `kda_carry_state`（`train.kda_carry = true`，全 `ckpt_mode` 严格安全）**：
   - `LoopOmniV4Model.forward()` 新增可选入参 `kda_carry_state`、`kda_carry_mask`（`[B]` 设备张量，`True/1` 沿用对应行上批状态、`False/0` 按行清零，**全程零 `.item()` 主机同步**）与 `return_kda_carry: bool = False`（默认仍返 `(logits, loss)`，`True` 返 `(logits, loss, carry)`）；启用时自动采集全部 6 层 `KDA+`（`prelude.0/1`、`core.1/2/3` 按圈 `loops`、`coda.1`）末端 detached `(S, dwconv_state)` 写入 `self.last_kda_carry`，`sleep_delta` 递归转发同步透传；
   - 进入 `torch.utils.checkpoint.checkpoint` 包裹的 `_run_kda` / `_core_step_fn` 时，将已按 `kda_carry_mask` 掩码归零的 `(init_S, init_dwconv)` 作为**显式位置张量参数**传入重算闭包，且 `KDAPlusAttentionV4.forward` 在 `reset_mask` 为真时仍严格重置文档首 token 状态——实证 5 档 `ckpt_mode ∈ {none, kda, deep3, kda+deep3, all}` 在常规及压实变长 Core 下前反向完全等价、彻底杜绝 `CheckpointError`。
4. **短微批 + `32k / 64k` 整本长书精确 BPTT 混训（`LongBookLaneStream` + `_LongShortTokenScheduler`）**：
   - `src/sleep_books.py` 新增 `LongBookLaneStream`（兼容 `manifest.json + books_index.bin + tokens.bin` 及 `index.json + *.bin`，如合规长书库 `data/derived/loop-omni-v0.4.0-sleep-books` 或 Harvard IDI `Institutional Books 1.0` / Common Corpus 抽样），按 `(rank, world_size)` 整本分片并输出连续整本 `(x, y, doc_id, lane_continued)`（短书或书尾自动续接下一本并严格递增 `doc_id`，零跨书 target 泄漏），状态完整纳入 checkpoint；
   - `src/train.py` 通过 `_LongShortTokenScheduler` 严格守恒每步总 token 数与加权梯度/loss，按 `long_book_ratio`（200M-20B 默认 `0.25`，`long_seq_len = 32768`）在常规 `4k` 短微批流中混插整本长书精确 BPTT 微批（短流与长书流各自独立维护 `kda_carry_state`）；执行长书微批时自动按 `long_ckpt_mode = "all"` 临时切换全激活重算并在 `finally` 中恢复短微批 `deep3`，兼顾日常吞吐与单卡 `32k/64k` 显存安全。

---

## 四、零外依 NVRTC 内核流水线与热路径提速

严格守 `ctypes` 调 `nvrtc` + `nvcuda`（5 个现役 NVRTC 模块公共运行时统一收敛于 `src/_nvrtc_runtime.py`）、`local_spill_bytes == 0`、`c_void_p` 加载 `.cubin` 与严格 eager 对拍红线，并在 `v0.4.0` 落地以下 **7 项现网实装核升级与热路径优化**：
1. **`T_run` 256 对齐压实 + `FetchGate` 每头 `active_mask` L2/L0 冷拉取跳过**：Core 每圈按 `256` 向上对齐有效活跃槽宽（`T_run`）以大幅削减变长张量分配器碎片，配合 `FetchGate` 按头 `active_mask` 在冷路径直接跳过未触发头的 `L2→L1` 两跳展开与 `L0` 历史原文拉取（注：每圈活跃计数读回同步与纯 GPU 侧 NVRTC 前缀和压实核列为后续优化项，现网不宣称零主机同步）；
2. **分层选择性激活重算 `ckpt_mode = "deep3"` + 长书微批临时切 `long_ckpt_mode = "all"`（32GB RTX 5090 20B 预训默认）**：常规 `4k` 微批保持前两圈 `r = 0, 1` 全速无重算、仅深圈 `r >= 2` 启用重算（`β_compute = 0.2` 深思批次峰值稳控 `~16 GiB`）；混入 `32k/64k` 长书 BPTT 微批时临时切 `all` 重算并于 `finally` 还原；
3. **DDP 通信瘦身与零通信确定性四维帕累托采样**：启用 `bf16_compress_hook` 压缩梯度通信，将 `post_step()` 中四轴对偶（`Loop/Slot/Page/Fetch`）与 MoE/DynPKM 缓冲归约合并为 **1 次融合 `all_reduce`**；四维帕累托报价 `(β_compute, β_cold, β_hot, β_bw)` 采样采用基于 `(seed, step, mb_idx)` 的确定性全卡一致 RNG（零通信开销，长训于前 `min(500, max(1, warmup_steps // 2))` 步冷启门控后启用；步边界停机检查的 `broadcast_int` 仍按需保留）；
4. **Coda `L6/L7` 真压实跳过 `skip_mm`**；
5. **方案 A 自适应三级 `SlotMHA` 核流水线（`F.linear` 零原子 `PageGate` + `l2_pack_bwd_ste_kernel` + SMEM-tiled `l2_twohop_bwd_kv` + 分级 `l2_top_pages`）**：因彻底砍掉 `M_1`（`age % m_max` 跨块扫描与溢出回退）与 `frame_id` 帧内双向分支，`L1` 保持纯教科书式单遍分段前缀和；`prepare_kv_cache` 中 `PageGate` 投影改用 **零 `atomicAdd` 争用的 `F.linear` + `.gather(1, h_of_s.unsqueeze(1))`** 且非 CUDA Graph 捕获态仅对有效前缀 `[0:S_used]` 计算再 `F.pad` 回 `S_arena`（CUDA Graph 捕获态自动走 0-sync 全 `S_arena` 分支），根除旧花式索引 `w_page_*[h_of_s]` 反向 `IndexBackward0` 对 8-cacheline 全局原子的串行碰撞，单算子提速 **`31×–108×`**（4060 Ti 实测 `B=1, T=32768`: `149.40ms → 1.38ms`）；`L2` 新增自适应章页打包与 `l2_pack_bwd_ste_kernel`（34 寄存器 / 0 spill）支持 6 路输出完整反传与 L1 同构无偏 Merge-STE；`l2_hot_read_v4` 与 SMEM 分块 `l2_twohop_expand_attn_v4 / l2_twohop_bwd_kv` 全线接入 `page_close_pos[p] < q_tok` 严因果判据，支持双未闭合尾页全槽扫描与变长页展开（`c_p <= 32`）；`4k` 预训练设 `l2_top_pages = 4`（激活真实 `L2` 稀疏路由并提速 4×），`1M–10M` 长程推理零参数调升至 `l2_top_pages = 16`；`δ` 睡眠更新全为标准大矩阵 BF16 GEMM，零异构小核；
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

2. **Phase 1（已完结 4×RTX 5090 500M 四臂消融 + `tier1_32k_plan_a_v2` 复赛实测与三大深层病灶根治升级）**：
   - 在 4×RTX 5090 上通过 `scripts/run_v040_cloud_ablation.py` 完成 **4 臂 + 复赛臂 × `499.91M` tok（`step 1907`, `batch_tokens=262,144`, `212,137,791` 参）** 严格对照（档案保留于 `runs/v040_ablation_500m/`）：

| 实验臂（`step 1907` / `500M tok`） | 训练配置 | 墙钟耗时 / 峰值显存 | 验证 `val_bpb` (`4k`) | 未见 `64k` 长书 `bpb` (`32k..64k` 桶) | `L2` 诊断 (`avg_page_slots` / `recall@4` / `tightness_gap`) | 核心实证结论 |
| :--- | :--- | :---: | :---: | :---: | :---: | :--- |
| **`ctrl_4k`** | 纯 `4k` + `kda_carry` + 固定 `L2` (`16` 槽) | `4.03 h` (`14,515 s`) / `18.10 GiB` | **`1.2293`** | `1.3307` (`1.3221`) | `16.00` / `0.1690` / `74.05` | 纯短窗对照组，64k 外推显著劣于长书混训 |
| **`tier1_32k_fixed_l2`** | `25% 32k` 长书 BPTT + 固定 `L2` (`16` 槽) | **`4.19 h`** (`15,093 s`, `+4.0%`) / `17.99 GiB` | `1.2609` | **`1.1778`** (**`1.1673`**) | **`16.00` / `0.1816` / `75.44`** | **Tier-1 实锤完胜**：仅 `+4%` 耗时使 64k 未见长书暴降 **`-0.1529 bpb`**（`32k..64k` 降 `-0.1548`），四轴 Pareto 全单调 |
| **`tier1_32k_plan_a`** *(初版)* | `25% 32k` 长书 + 方案 A `PageGate` (`G_2_max=64`) | `7.05 h` (`25,386 s`, `1.68×`) / `18.06 GiB` | `1.2593` | `1.1888` (`1.1791`) | `63.88` (长书 `47.7`) / `0.1357` / `91.23` | 暴露 `PageGate` 双控率噪底 Bug（`avg_page_slots` 塌缩至 `47–64`）与 `IndexBackward0` 原子争用致全程 `1.68×` 变慢 |
| **`tier1_64k_plan_a`** *(初版)* | `25% 64k` 长书 + 方案 A `PageGate` (`G_2_max=64`) | `7.26 h` (`26,147 s`, `1.73×`) / `24.58 GiB` | `1.2631` | `1.1914` (`1.1804`) | `63.87` (长书 `48.4`) / `0.1450` / `100.21` | `64k` 相比 `32k` 仅 `+3%` 耗时（验证瓶颈在 `S_arena` 原子碰撞），另偶发 Pareto `beta_hot=0.2` 爆页 58s 尖峰 |
| **`tier1_32k_plan_a_v2`** *(`80b5c45` 复赛)* | `25% 32k` 长书 + `F.linear` 去原子 + `G_2_max=32` / `β_hot≥0.5` | **`5.00 h`** (`17,996 s`, 稳态 `8.28 s`/步) / `17.99 GiB` | `1.2649` | `1.1824` (`1.1717`) | `31.98` (终盘 `L2 page_rate=0.0` / `L6=0.1563`) / `0.1113` / `84.24` | 耗时较初版直降 **`-29.1%`**、64k 降 `-0.0064`、峰值显存持平 `fixed_l2`；但精确定位出下述 **3 大深层病灶**，驱动本轮架构级根治 |

   - **`tier1_32k_plan_a_v2`（`80b5c45`）精确定位的 3 大深层病灶与本轮根治方案**：
     1. **病灶 1 — 无界内积引发门控权重范数膨胀与 `6·tanh` 饱和死区**：`tier1_32k_plan_a_v2` 终盘（step 1907）`fetch_gate_tanh_saturation_frac` 升至 `26.5%`（峰值 `31.3%`，`fixed_l2` 高达 `79.4%`），`loop_gate_tanh_saturation_frac` 达 `20.0%`，`slot_gate_tanh_saturation_frac` 达 `4.0%–8.6%`（初版 `80.7%`）。→ **根治**：全四门控批前向与流式路径统一升级为单位球面余弦投影 `_cosine_linear(x, W; scale=3.0) = 3.0 · <x_hat, W_hat>`（零新增参数，线性项天然锁死 `[-3, +3]`、尺度不变、永不进入饱和死区，保留 `6·tanh(s/6)` 为外置偏置极端护栏）。
     2. **病灶 2 — 热存按比率 `P/S` 错账致 `L2` 塌缩归零 + 带宽按触发率 `mean(f_q)` 错账令 32 槽肥页逃逸搬运成本**：step 1907 实测 `slot_hard_rate_l2 = 0.1855` vs `slot_hard_rate_l6 = 0.0576`（`L6` 压缩比是 `L2` 的 `3.2×`），旧 `P/S` 口径让低槽数 `L6`（`page_rate_l6 = 0.1563`）拉高全局 `lambda_page = 0.0324`，反向将多圈高频复查的 `L2` 压死至 `page_rate_l2 = 0.0`（8k 诊断 `avg_page_slots = 31.98 / 32` 触顶、`recall@4 = 0.1113 < 0.1816`）；同时旧带宽只罚 `mean(f_q)` 而不计真实搬运槽数 `Σ_{p∈TopK2} c_p`，`PageGate` 把热页拼成 32 槽肥页使 `Top-4` 冷搬运翻倍却 0 带宽罚金。→ **根治**：四维全部改按全局物理总量归一化 `C_k / T_k`——热存改为 `C_hot = P_nonforced / (2BTH)` 对齐 `T_hot = T_cold · T_page_rate = 1/128`；带宽改为真实搬运冷槽当量 `C_bw / T_bw`（200M 稳态 `17.85`）并建立 `FetchGate` + `PageGate`（连续保守拆合势 $g_{\text{int}} = H_p\cdot 2LR/c_p,\, g_{\text{bnd}} = H_{p-1}c_p + H_p c_{p-1}$）+ `LoopGate`（每圈 `L2` 带宽联动）三方联合梯度，Pareto 推理同步升级为 `pb = -w_β_hot · log(β_hot / β_bw)`。
     3. **病灶 3 — 加性线性 PI 在小 `λ` 尺度失衡并违背 KKT $\lambda \ge 0$**：`tier1_32k_plan_a_v2` 全程 `lambda_slot_eff` 26 次跌破 `0`（低至 `-0.00206`）、`lambda_page_eff` 6 次跌破 `0`（`-0.00146`）、`lambda_bw_eff` 4 次跌破 `0`（`-0.00366`），产生违背 KKT 互补松弛条件的负价格补贴且跨数量级阻尼失衡。→ **根治**：全面改用纯对数空间乘性 PI（5 步短 EMA `0.8/0.2`、`λ_base ∈ [1e-5, 2.0]`、`λ_eff = clamp(λ_base · exp(clamp(kp · e_ema, -2, 2)), 1e-5, 4.0)`、严格 `> 0` 无负补贴、四轴无量纲对数比例系数默认 `kp = 1.0`）。
3. **Phase 2（单帧 `2D Axial RoPE (base=100)` 视觉前端 + 音频流 + 完备 `LoopOmniV4State` 长书 TBTT）**：验证任意长宽比图像与 `H_p=1` 单行 OCR 零 `NaN`、流式 `T=1` 与整段预填充数值逐位对拍通过。
4. **Phase 3（Phase 3A 蝶形睡眠双翼 `2L+2L` 与 6 功能组全网睡眠增量 `δ` 端到端元训练）**：Phase 3A 引擎（`src/sleep_v4.py`）与整本跨章长书包（`data/derived/loop-omni-v0.4.0-sleep-books`）已落地并完成 4 项零漏题 GPU 实测签收；待 200M 20B 预训完成后，在 `2–4` 段跨块因果长流上跑 `Sleep Prelude (2L) → Core (高预算自然停机) → Sleep Coda (2L) → 6 功能组全网 δ`，严格**同步清空金字塔与 `kda_states`**，验收跨段 `post_sleep_bpb_gain` 显著为正、旧段零遗忘且 `η_obs/η_dis` 呈现真实语义分化。
5. **Phase 4（云端多卡正式预训 — 200M 20B 验收或直上 `500M–1B` 跨越容量墙）**：叠齐全部热路径提速并验收短/中程本地百 `tok/s` 增量解码。

### 5.2 核心生死监控探针（`metrics.jsonl` 必录）
沿用 `v0.3.0` 基础 8 项探针，新增/升级 **`v0.4.0` 专属 3 项硬红线**：
1. **四维硬件旋钮与物理总量/对数 PI 稳定性**：评估期自动抽检 `β_compute ∈ {2.0, 1.0, 0.5, 0.2}`、`β_cold`（别名 `β_storage`）`∈ {2.0, 1.0, 0.2}`、`β_hot ∈ {2.0, 1.0, 0.5}`、`β_bw ∈ {2.0, 1.0, 0.2}` 及固定 `R`，断言零炸 loss、零温度漂移，并持续监控四轴 `λ_base / λ_eff > 0`、`w_β`、`page_rate`、`avg_page_slots`、`fetch_rate` 以及新增物理总量/目标探针 `hot_pages_per_tok{,_l2,_l6}`、`bw_slots_per_tok{,_l2,_l6}` 与 `target_{comp,cold,hot,bw}`；
2. **`L2` 两跳路由召回**：`l2_oracle_recall@16`（稳态目标 `>= 0.90`）与单 Softmax 质量守恒误差（`< 1e-5`）；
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
18. **禁在 `L1` 保留人工单槽切分上限 `M_1`（`age >= m_max`）或在 `L2/L6` `SlotMHA` 保留 `frame_id` 帧内双向分支，禁在 `L2` 章页使用嵌套二级 STE 穿透反传至 `SlotGate`、冗余 Routing KL 或单向量均值路由，禁在 `KDA+` 用 `bw/(be+1e-6)` 截断 `explore` 写梯度或未掩码污染 `DWConv`**：`L1` 自由语义切分、`L2/L6` 100% 纯因果、`L2` 章页严格采用 `stopgrad(K_slot, M_slot)` 梯度隔离的 `PageGate` + 严格因果 `page_close_pos` + L1 同构无偏 Merge-STE + `[k_min, k_max]` 包围盒保质量守恒（关闭时退化固定 16 槽），`KDA+` 直算 `rhs = bw·v - be·v_init` 并掩码 `DWConv`；
19. **禁在睡眠更新中混入 1D 标量/温度或 STE 门控、禁物化全词表 `[B,T,V]` FP32 logit 或使用 5 步 `Ortho(ΔW)` 与外挂手工规则**：睡眠 `delta` 严格限于 6 组 `>=2D` 清醒权重矩阵（`p.ndim >= 2`，剔除 `ssmax_gamma` 等 1D 标量、1D 深度卷积与含 `PageGate` 在内的全部 STE 门控），统一 `T=1.0` 零初始化 `W_teach`、`ReLU η_obs` + 无死区 `softplus(beta=2.0) η_distill`、`C=512` 分块解析 Softmax、`uint16` 锚定 KL 与冻结掩码隐态 Clairaut-JVP 元学习；
20. **禁回退单侧朴素 STE、无界内积门控、旧 `P/S` / `mean(f_q)` 错账、加性负乘子 PI 或写死 `w_β = 1.0`**：`LoopGate` 与 `FetchGate` 必须统一采用对称梯形探针 STE（含 `probe_skip` 与 `explore_1`）及 Horvitz-Thompson 修正；全四门控必须统一采用单位球面余弦投影 `_cosine_linear(x, W; scale=3.0)`（保留 `6·tanh(s/6)` 极端护栏）；四轴物理预算必须统一按全局物理总量归一化 `C_k / T_k`（热存 `C_hot = P/(2BTH)`、带宽真实搬运冷槽当量 `C_bw` 三方联动 `FetchGate`/`PageGate` 连续保守拆合势/`LoopGate`）；对偶控制器必须采用纯对数空间乘性 PI（5 步短 EMA `0.8/0.2`、默认 `kp = 1.0`、严守 KKT $\lambda_{\text{eff}} \ge 10^{-5} > 0$ 无负补贴），四轴帕累托偏移必须经正标量 `w_β = softplus(raw_w_β)` 单调自校准（`PageGate` 偏置 `-w_β_hot · log(β_hot / β_bw)`）。
