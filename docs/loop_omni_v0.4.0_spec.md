# Loop-Omni v0.4.0（封板静态规格卡 · 精确参数总账 · 10M 工作记忆账）

> **文档角色（保留原路径静态封板规格卡）**：`Loop-Omni v0.4.0` 已于 `2027-01-01` 经 RTX 5090 500M 九臂消融终版 **`tier1_32k_p341_v2`**（`8137e36`，`2×RTX 5090 DDP` `1.84 h / 17.998 GiB`，`val_bpb = 1.2749`，未见 `64k = 1.1841`，`0k..1k = 1.3026` 全 9 臂第一，`L2 GaussMax` `8/8` 头均衡且 `tightness_gap = 4.253` 全场最低，`sat ≡ 0.0000`，4D Pareto `4/4` 单调）**正式封板归档**。按五层文档体系规范，本页保留原路径以兼容全仓历史链接与自动化账本单测（[`test/test_loop_omni_v4.py`](../test/test_loop_omni_v4.py)），聚焦 **`v0.4.0` 封板静态规格总卡、精确 `211,830,213` 参数总账、10M 清醒工作记忆账与全仓分流导航**：
> - **完整纯净数学公式（`56` 块逐变量散文）、平台两层契约与 20 条永久防火墙**：移入唯一设计主文档 [**`docs/design.md`**](design.md)；
> - **全量术语、符号、83 键配置白名单与探针口径**：见 [**`docs/terms-and-symbols.md`**](terms-and-symbols.md) 与 [**`docs/benchmark-standard-v1.md`**](benchmark-standard-v1.md)；
> - **各阶段实测报告与冻结 JSON 证据**：移入 `docs/experiments/04-loop-omni-v0.4.0/`（5 篇独立实验长文）与 [`docs/evidence/v040-ablation-500m/README.md`](evidence/v040-ablation-500m/README.md)（9 份原字节 `summary.json`）；
> - **现役重构公共库源码与主训练配置**：[`src/loop_omni/models/loop_omni_v4.py`](../src/loop_omni/models/loop_omni_v4.py)（原兼容入口 [`src/loop_omni_v4.py`](../src/loop_omni_v4.py)）、[`src/loop_omni/nn/sleep.py`](../src/loop_omni/nn/sleep.py)、[`src/loop_omni/kernels/kda_plus.py`](../src/loop_omni/kernels/kda_plus.py)、[`src/loop_omni/kernels/slot_mha.py`](../src/loop_omni/kernels/slot_mha.py) 与 [`configs/loop-omni-200m-v0.4.0-20b.json`](../configs/loop-omni-200m-v0.4.0-20b.json)；
> - **下一代演进（`v0.5.0` 动态 $K/M$ 无态宽流核）**：见 [**`docs/roadmap-v0.5.0-and-rl.md`**](roadmap-v0.5.0-and-rl.md) 与 [**`docs/experiments/05-loop-omni-v0.5.0/v0.5.0-design-and-post-core-oracle.md`**](experiments/05-loop-omni-v0.5.0/v0.5.0-design-and-post-core-oracle.md)。

---

## 一、封板静态规格总卡（`3+4+1` 单金字塔终版定稿）

`Loop-Omni v0.4.0` 封板终版以 **`3+4+1` 单金字塔骨干**（`7` 层正版 Kimi Linear `KDA+` + `1` 套位于 `L3` 的唯一三级全几何 `SlotMHA`，零独立滑窗层）、**零参数相邻步进方差几何记忆**（L1/L2 几何凝聚 + 单标量 `page_disp` `GaussMax` 选页 + 精确 `VOI` 零探索冷拉取）、**全网唯一学习型标量门控 `LoopGate`**（保留 `R ∈ [0, 8]`，严格拆分 `r = 0` 与 `r >= 1` 球面 EMA、可学 `α_loop`、`tanh` 外有界 `w_depth / b_r0`、对称梯形 STE + 一阶牛顿 + 包络 KKT）以及 **Phase 3A 蝶形双翼 6 功能组全网睡眠引擎** 收口。

| 规格维度 | `v0.4.0` 正式封板配置（`tier1_32k_p341_v2`） |
| :--- | :--- |
| **精确参数总账** | 总唯一参 **`211,830,213`**（`211.83M`）= 非嵌入 **`178,275,781`** + 绑定词表 **`33,554,432`**；按运行阶段拆分为清醒路径 **`200,013,751`** + 睡眠双翼 **`11,816,462`**（清醒期 0 FLOPs）；6 组睡眠可塑矩阵 **`196,543,488`**（`136` 张 `>=2D` 清醒矩阵） |
| **词表与宏维度** | `SuperBPE-64k`（`V = 65,536`, `tie_embeddings = True`, [`tokenizer.json`](../assets/tokenizer/superbpe-64k/tokenizer.json)），$d = 512, H = 8, d_h = 64, \text{kda\_rank} = 128, d_{\text{raw}} = 128$ |
| **骨干拓扑与查表** | `Prelude 3L`（`L0, L1 KDA+` → `DynPKM #1` → `L2 KDA+`）+ `Core 4L × R_t`（`L3` 唯一三级 `SlotMHA` → `DynPKM #2` → `L4–L6 KDA+`）+ `Coda 1L`（`L7 KDA+` 纯读出零查询，含极简 `skip_mm` `q_zero_mask`）；锁定 `anchor_orth_decay = 0.0` 纯 Pre-Norm 残差 |
| **MoE 与静态记忆** | Prelude/Coda MoE（`4` 层：`1×512` 共享 + `8×384 Top-2`）；Core MoE（`4` 层：`1×1536` 宽共享 + `64×256 Top-4`）；全局共享 1 份 `DynPKM`（`2×192² = 36,864` 槽, `val = 512`, `topk = 8`）前置挂载于 `L1` 后与 `L3` 后 |
| **三级全几何记忆（0 记忆门控参）** | `L0`（固定 `32` 近距原词 + `64` 历史展开，`MAX_RAW_CAP = 96`）↔ `L1` 同段步进方差 `k_var_ema` 在线凝聚（`τ_cold` 初值 `1.0`，保留平滑 `w_eff`）↔ `L2` 同头步进方差 `slot_var_ema` 在线凝聚（$c_p \in [4, 32]$，`τ_hot` 初值 `1.0`，单标量 `page_disp` `GaussMax` 选页）↔ 精确 `VOI` 零探索按需拉冷（单金字塔 $T_{\text{bw}} = 25.5$） |
| **唯一学习型门控 `LoopGate`** | 保留 $R \in [0, 8]$；拆分 `r = 0`（仅 `h` + `loop_z0` EMA + `tanh` 外 $b_{r0} \in (-2, +2)$）与 `r >= 1`（`[h, dh, rel_dh]` + `loop_zr` EMA + `tanh` 外 $w_{\text{depth}} \in (-1.2, 0)$），配 $\alpha_{\text{loop}} = \operatorname{softplus}(\text{raw\_alpha\_loop})$、对称梯形探针 STE（$\varepsilon = 0.05$）+ HT 权重、移出 AdamW 的一阶牛顿 `b_ctrl_loop` 与包络 KKT 影子价 $\lambda_{\text{loop}}$ + $w_{\beta,\text{loop}}$ |
| **多模态前端与睡眠双翼** | 视觉 `4L ConvStem + 2D 坐标 MLP + 单帧双向 2D Axial RoPE (base=100)`；音频 `12.5 Hz` 因果 `1D Conv`；睡眠对称双翼 `2L + 2L` 双向 `1D-RoPE` + 5 轻量教师头 + `C = 512` 分块解析 Softmax + `uint16` 锚定 KL + 冻结掩码隐态 Clairaut-JVP |
| **核与训练基建** | 5 个零外依 NVRTC 模块（`sm_89` / `sm_120` 全 `260` 核变体 `0 B` spill，`grid.x/y` 互换跑通 `T = 300,000`）；Tier-1 `32k/64k` 整本长书不断梯混训 + 零同步 `kda_carry_state` + 真 5 步 Polar Express `NorMuon` + `A0_stat / A0_copy` 冷启先验 + `1–8` 卡原生 DDP |

```mermaid
flowchart LR
    IN["Multimodal Input\n(Text / Vision 2D-RoPE / Audio 12.5Hz)"] --> PRE["Waking Prelude 3L\n(L0-L1 KDA+ -> DynPKM #1 -> L2 KDA+) -> e_t & L0"]
    PRE --> CORE["Shared Core 4L x R_t (R in 0..8)\nL3 Single SlotMHA (StepVar L1/L2 + GaussMax + VOI)\n-> DynPKM #2 -> L4-L6 KDA+ + 64x256 MoE"]
    CORE --> CODA["Waking Coda 1L\n(L7 KDA+ Pure Readout + PC MoE) -> norm_f -> lm_head"]
    PRE -.->|"e_t (Wake 0 FLOPs)"| SPRE["Sleep Prelude 2L\n(Bi-1D-RoPE)"]
    SPRE --> CORE
    CORE -.-> SCODA["Sleep Coda 2L -> 5 Teacher Heads\n-> C=512 Softmax + Clairaut-JVP -> 6-Group delta (196.54M)"]
```

---

## 二、200M 参考账本：精确参数与 1M–10M 清醒存储账

### 2.1 200M 参考档精确参数总账（`3+4+1` 单金字塔按现网代码口径核算至个位）

沿用 64/16 对齐维度：$V = 65,536$（复用 [`../assets/tokenizer/superbpe-64k/tokenizer.json`](../assets/tokenizer/superbpe-64k/tokenizer.json)，`tie_embeddings = True`）、$d = 512$、$H = 8$、$d_h = 64$、`kda_rank = 128`、`d_raw = 128`。**总唯一参数 `211,830,213`（`211.83M`），非嵌入 `178,275,781`（`178.28M`）**；其中清醒路径占 **`200,013,751`（`200.01M`）**，睡眠双翼 **`11,816,462`（`11.82M`）**，6 组睡眠可塑矩阵 **`196,543,488`（`196.54M` / `136` 张 `>=2D` 矩阵）**，清醒期 **0 FLOPs、0 延迟**（与 [`LoopOmniV4Model.param_ledger()`](../src/loop_omni/models/loop_omni_v4.py) 及 `scripts/check_docs.py --verify-model-params` 实码逐位一致）：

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

- **单 token 清醒活跃非嵌入算力**：`R = 0` 文本 `~14.66M`、`R = 1` `~36.60M`、`R = 4` FLOPs 等效 `~102.40M`，且单金字塔免去 Coda 二次全长检索并将情景显存/内存再砍半。
- **`NorMuon` 6 组精确分账**（[`src/loop_omni/optim/param_groups.py`](../src/loop_omni/optim/param_groups.py)）：
  - `enable_sleep = False`（清醒 `200,013,751`）：`muon_pc = 63t / 28,901,376`、`muon_core = 55t / 115,638,272`、`adamw_embed = 1t / 33,554,432`、`adamw_ctrl = 25t / 1,181,952`、`adamw_nodcy = 147t / 1,863,351`、`adamw_mem_table = 1t / 18,874,368`；
  - `enable_sleep = True`（全网 `211,830,213`）：睡眠双翼并入 `muon_pc = 95t / 40,435,712`、`adamw_ctrl = 30t / 1,451,264`、`adamw_nodcy = 176t / 1,876,165`（其余三组不变）。
- **Phase 3A 6 功能组睡眠可塑清醒矩阵分账（`136` 张 `>=2D` 矩阵 / `196,543,488` 参）**：`routed_moe` `24` 张 / `119,537,664`、`dyn_pkm` `7` 张 / `19,710,976`、`mixers` `72` 张 / `10,878,976`、`shared_ffn` `24` 张 / `12,582,912`、`routers` `8` 张 / `278,528`、`embed` `1` 张 / `33,554,432`；严格剔除全部 1D 标量/Norm/偏置、1D 深度卷积核、`LoopGate` 4 张量（`1,029` 参）、多模态前端与睡眠双翼自身。

### 2.2 1M / 5M / 10M 清醒工作记忆与运行态硬件账

设 `L1` 步进方差几何凝聚稳态压缩比 $\rho_1 = 1/8$、`L2` 步进方差几何凝聚稳态目标开页率 $\rho_2 = 1/16 = 0.0625$（$c_p \in [4, 32]$，综合 `1/128`；推理期零训练直接经 $\tau_{\text{hot}}\cdot\beta_{\text{hot}}^{0.5}$ 动态调节常驻页密度）。单标量 `page_disp`（$\sigma_p$, `4 B`，每页仅 BF16 `276 B` / FP8 `148 B`）叠加 `3+4+1` 仅留 `L3` 唯一 `1` 套情景金字塔，使 **`L2` 热显存与 `L1` 冷存内存较旧双金字塔 AABB 累计暴降 `73.9%`**；`KDA+` 按 $4 + 3\cdot R_{\max} = 28$ 份计 `3.50 MiB`（加 `0.25 MiB` `DWConv` 尾缓冲 = `3.75 MiB`）；6 组睡眠增量 $\delta$ 睡醒后经 `merge_sleep_delta_` 原位合并并刷新 BF16 影子（清醒期 `0 MiB` 额外显存，离线快照约 `~375 MiB` BF16 / `~188 MiB` FP8）：

| 规模与清醒长度 | `KDA+` & `DWConv` 态（VRAM，睡眠 $\delta$ 已合并零开销） | **`L2` 单金字塔常驻 VRAM（`1/128`, 单标量 $\sigma_p$, BF16/FP8）** | **`L1` 单金字塔细槽池（RAM, BF16/FP8）** | `L0` 共享原文池（RAM, BF16/FP8） |
| :--- | :---: | :---: | :---: | :---: |
| **200M · `1M` tok** | `3.75 MiB` | **`16.5 / 8.8 MiB`** *(双金字塔 `32.9 / 17.6`)* | **`0.25 / 0.13 GiB`** *(双金字塔 `0.50 / 0.26`)* | `0.24 / 0.12 GiB` |
| **200M · `5M` tok** | `3.75 MiB` | **`82.3 / 44.1 MiB`** *(双金字塔 `164.5 / 88.2`)* | **`1.25 / 0.65 GiB`** *(双金字塔 `2.50 / 1.30`)* | `1.19 / 0.60 GiB` |
| **200M · `10M` tok** | `3.75 MiB` | **`164.5 / 88.2 MiB`** *(双金字塔 `329.0 / 176.4`)* | **`2.50 / 1.30 GiB`** *(双金字塔 `4.99 / 2.61`)* | `2.38 / 1.19 GiB` |
| **8.3B · `10M` tok** *(2 Core Slot×16 头, `1/256`)* | `~40 MiB` | **`0.62 GiB / 329 MiB`** *(原 3 Slot `0.93 GiB / 494 MiB`)* | `4.99 GiB` *(FP8)* | `2.38 GiB` *(FP8)* |

*(端侧带宽边界说明：RTX 4060 Ti 8GB 短/中程全显存常驻下 `T = 1` 解码可达 `80–150+ tok/s`；`10M` 极限长度下由零参精确 `VOI` 使 `80%–90%` 普通词纯走热显存、零 PCIe 冷拉取，配合单标量 `page_disp` 压低 HBM 读流量下界。)*

---

## 三、封板三大核心控制方程速览（完整 56 式推导见 [`docs/design.md`](design.md)）

为便于规格卡独立速查并保持数学无歧义，本节仅摘要 `v0.4.0` 封板最具辨识度的三组核心方程；全模块 19 组共 56 个公式块的逐行源码核验与 20 条防火墙统一维护于 [**`docs/design.md`**](design.md#四loop-omni-v040封板-341-单金字塔完整数学方程体系)。

### 3.1 拆分 `r = 0 / r >= 1` 的唯一学习型 `LoopGate`（`tanh` 外有界 `w_depth / b_r0`）

$$
u_{t,0} = 4\tanh\!\left(\frac{\alpha_{\text{loop}}\,z_{\text{std}}^{(0)}}{4}\right) + b_{r0} + b_{\text{ctrl,loop}} - w_{\beta,\text{loop}}\,\log\beta_{\text{compute}}, \qquad b_{r0} = 2\tanh\!\left(\frac{w_{\text{meta},2}}{2}\right) \in (-2, +2)
$$

$$
u_{t,r} = 4\tanh\!\left(\frac{\alpha_{\text{loop}}\,z_{\text{std}}^{(r)}}{4}\right) + w_{\text{depth}}\,(r - 1) + b_{\text{ctrl,loop}} - w_{\beta,\text{loop}}\,\log\beta_{\text{compute}}, \qquad w_{\text{depth}} = -1.2\,\sigma(w_{\text{meta},0}) \in (-1.2, 0)
$$

逐项说明上述两式中的全部变量与操作：`u_{t,0}` 与 `u_{t,r}`（$r \ge 1$）分别表示词元 $t$ 在首次入核判别与深圈续算判别时的门控对数几率，经 Sigmoid 映射为停机/继续概率 $p_{t,r} = \sigma(u_{t,r})$。括号内的 $z_{\text{std}}^{(0)}$ 与 $z_{\text{std}}^{(r)}$ 分别由 `r = 0` 独立因果 EMA 统计（仅依赖 `stopgrad` 后的当前隐态 $h_t^{(0)}$）与 `r >= 1` 独立因果 EMA 统计（融合 $h_t^{(r)}$、步进增量 $\Delta h_t^{(r)}$ 与相对变化 $\log(1 + \text{rel\_dh}_t^{(r)})$）去中心方差标准化得到，确保跨模型宽度 $d \in [256, 4096]$ 恒定均值 `0`、标准差 `1`；正标量 $\alpha_{\text{loop}} = \operatorname{softplus}(\text{raw\_alpha\_loop})$（初值 `0.35`）温和调节内容信号幅值，外包 $4\tanh(\cdot/4)$ 防止内容极端值击穿门控。关键封板修复在于将独立有界首圈截距 $b_{r0}$、严格非正有界线性深度斜率 $w_{\text{depth}}(r - 1)$、移出 AdamW 并由一阶阻尼牛顿步维护的控制偏置 $b_{\text{ctrl,loop}}$ 以及帕累托报价项 $-w_{\beta,\text{loop}}\log\beta_{\text{compute}}$ 全部置于 `tanh` 之外，从而保持内容投影永居零点线性区、保证睡眠外推 $r \to 16$ 必然收敛停机，并彻底切断深度偏置漂移对 `r = 0` 首次入核截距的连带锁死。

### 3.2 单金字塔步进方差几何凝聚、单标量 `page_disp` `GaussMax` 与精确 `VOI`

$$
\frac{\|k_t - \bar{k}_{\text{open}}\|_2}{\sigma_{k,h}} > \tau_{\text{cold}}\,\beta_{\text{cold}}^{0.5}, \qquad \frac{\|k_s - \bar{k}_{\text{page}}\|_2}{\sigma_{\text{slot},h}} > \tau_{\text{hot}}\,\beta_{\text{hot}}^{0.5} \quad (c_p \in [4, 32])
$$

$$
\operatorname{score}_{\text{GM}}(q, p) = q^\top \bar{k}_p^{(2)} + \frac{\|q\|_2}{\sqrt{d_h}}\,\sigma_p\sqrt{2\ln c_p}, \qquad \operatorname{VOI}_{t,h} = \operatorname{logsumexp}\!\big(\{\operatorname{lgt}_{\text{needle}}(p)\}_{p\in\text{Top}K_2} \cup \{\max_s \operatorname{lgt}_{\text{needle}}(s)\}\big) - \operatorname{lse}_{\text{hot},t,h}
$$

逐项说明上述两式中的全部变量与操作：在 `L3` 唯一情景金字塔内，`L1` 冷存封槽与 `L2` 热页切分均剔除全部学习型门控参数与记忆 STE，转而以每头各自的同段相邻词步进标准差 $\sigma_{k,h}$（来自 `k_var_ema`）与同头相邻闭合槽步进标准差 $\sigma_{\text{slot},h}$（来自 `slot_var_ema`）对欧氏偏离距离 $\|k_t - \bar{k}_{\text{open}}\|_2$ 和 $\|k_s - \bar{k}_{\text{page}}\|_2$ 进行无量纲归一化，当偏离超过经推理预算缩放后的全局一阶阈值 $\tau_{\text{cold}}\beta_{\text{cold}}^{0.5}$ 或 $\tau_{\text{hot}}\beta_{\text{hot}}^{0.5}$ 时立即闭合新槽或新页（页槽数严格夹在 $c_p \in [4, 32]$），使快慢 8 个注意力头天然均衡全活。热页检索 $\operatorname{score}_{\text{GM}}(q, p)$ 使用质心点积 $q^\top \bar{k}_p^{(2)}$ 加上基于页内单标量键散布 $\sigma_p$（`page_disp`）的高斯极大值上界项 $\frac{\|q\|_2}{\sqrt{d_h}}\sigma_p\sqrt{2\ln c_p}$，以每页仅 `4 B` 的开销根除 64D AABB 的 $O(d_h)$ 肥页尺寸劫持。最后，信息价值 $\operatorname{VOI}_{t,h}$ 在热核内顺手比较 `Top-K_2` 闭合页及未闭合多词 `L1` 细槽潜在单针极值对数和与热显存总对数归一化项 $\operatorname{lse}_{\text{hot},t,h}$ 之差，仅当 $\operatorname{VOI}_{t,h} > \tau_{\text{bw}} + \log\beta_{\text{bw}}$ 时才触发冷 `L1/L0` 拉取核，在训练与推理两侧统一实现零探索浪涌的按需跳过。

### 3.3 Phase 3A 6 功能组 `1/fan_in` μP 全网睡眠增量更新

$$
\delta_W \leftarrow \big(1 - \gamma_{m(W)}\,s_u\big)\,\delta_W - \alpha_{m(W)}\,\frac{1}{d_{\text{in}}(W)}\,\nabla_W \mathcal{L}_{\text{con}}(\phi_0 + \delta)
$$

逐项说明上式中的全部变量与操作：$\phi_0$ 为永不衰减的预训练清醒基座权重，$\delta_W$ 为挂载在全网 6 个拓扑无关功能组（$m(W) \in \{0,\dots,5\}$：`routed_moe`、`dyn_pkm`、`mixers`、`shared_ffn`、`routers`、`embed`，合计 `136` 张 `>=2D` 矩阵、`196,543,488` 参）上的可逆睡眠增量，严禁混入 1D 标量/Norm/偏置、1D 深度卷积核与 `LoopGate`。其中组级塑性率 $\alpha_{m(W)}$ 与衰减率 $\gamma_{m(W)}$ 由双向蝶形双翼（`Sleep Prelude 2L → Core → Sleep Coda 2L`）产出；$s_u = M_u / (1 + M_u) \in [0, 1)$ 为路由加权稀疏命中质量，确保未命中的 MoE 专家、DynPKM 槽与词表行严格满足 $s_u = 0$ 零遗忘衰减；$1/d_{\text{in}}(W)$ 提供精确 μP 扇入尺度不变缩放，而巩固梯度 $\nabla_W \mathcal{L}_{\text{con}}$ 经 `C = 512` 分块解析 Softmax 与 `uint16` 锚定 KL 在不物化 `[B, T, V]` 大张量的条件下计算，并由冻结掩码 2 遍 FP32 隐态 Clairaut-JVP 向睡眠双翼反传二阶元梯度。

---

## 四、原规格书内容全仓分流导航表（零信息丢失）

为彻底消除“单文件巨文同时混装设计公式、跑分明细与多轮审计”的维护漂移，原 `loop_omni_v0.4.0_spec.md` 的各块详细内容已全部无损升级并分流至以下权威文档与冻结证据：

| 原规格内容板块 | 现行权威承接文档 | 对应源码与冻结证据 |
| :--- | :--- | :--- |
| **设计哲学、两层契约、全部 `56` 块数学公式与 20 条永久防火墙** | [**`docs/design.md`**](design.md) | [`src/loop_omni/README.md`](../src/loop_omni/README.md) · [`src/loop_omni/models/loop_omni_v4.py`](../src/loop_omni/models/loop_omni_v4.py) |
| **全仓术语、符号、83 键配置白名单、探针指标与统一评测标准** | [**`docs/terms-and-symbols.md`**](terms-and-symbols.md) · [**`docs/benchmark-standard-v1.md`**](benchmark-standard-v1.md) | [`src/config.py`](../src/config.py) · [`src/loop_omni/probes/health.py`](../src/loop_omni/probes/health.py) |
| **Phase 0 核级三暗病、梯形 STE 证明、5090 千步与 4060 Ti 400 步消融** | [**`v0.4.0-phase0-ste-residual-and-kernels.md`**](experiments/04-loop-omni-v0.4.0/v0.4.0-phase0-ste-residual-and-kernels.md) | [`src/loop_omni/kernels/kda_plus.py`](../src/loop_omni/kernels/kda_plus.py) · [`src/loop_omni/kernels/slot_mha.py`](../src/loop_omni/kernels/slot_mha.py) · [`test/test_loop_omni_v4.py`](../test/test_loop_omni_v4.py) |
| **Wave 1/2 50M `11+3` 臂效率与先验消融、空闲测速、正版 `KDA+` 4 处修复** | [**`v0.4.0-wave1-wave2-efficiency-and-kda.md`**](experiments/04-loop-omni-v0.4.0/v0.4.0-wave1-wave2-efficiency-and-kda.md) | [`src/loop_omni/nn/init_priors.py`](../src/loop_omni/nn/init_priors.py) · [`docs/evidence/v040-efficiency-wave1-wave2/README.md`](evidence/v040-efficiency-wave1-wave2/README.md) |
| **Phase 3A 6 功能组睡眠教师、Clairaut-JVP、4 项零漏题实测与 `S0/S1` 证伪** | [**`v0.4.0-phase3a-sleep-teacher-jvp.md`**](experiments/04-loop-omni-v0.4.0/v0.4.0-phase3a-sleep-teacher-jvp.md) | [`src/loop_omni/nn/sleep.py`](../src/loop_omni/nn/sleep.py) · [`docs/evidence/corpus-manifests-v040/README.md`](evidence/corpus-manifests-v040/README.md) |
| **RTX 5090 `500M` 前 6 臂演进与 `plan_a_v3` 四路深度审计** | [**`v0.4.0-500m-tier1-plan-a-evolution.md`**](experiments/04-loop-omni-v0.4.0/v0.4.0-500m-tier1-plan-a-evolution.md) | [`scripts/run_v040_cloud_ablation.py`](../scripts/run_v040_cloud_ablation.py) · [`docs/evidence/v040-ablation-500m/README.md`](evidence/v040-ablation-500m/README.md) |
| **RTX 5090 `500M` 后 3 臂终验（`geo_v4 / p341 / p341_v2` 封板）与 `v0.5.0` 双根因** | [**`v0.4.0-500m-geo-single-pyramid-seal.md`**](experiments/04-loop-omni-v0.4.0/v0.4.0-500m-geo-single-pyramid-seal.md) | [`docs/evidence/v040-ablation-500m/tier1_32k_p341_v2_summary.json`](evidence/v040-ablation-500m/tier1_32k_p341_v2_summary.json) |
| **`v0.5.0` 动态 $K+M$ 无态宽流核定稿、Post-Core Oracle 与 `1B–3B+` RL 规划** | [**`docs/roadmap-v0.5.0-and-rl.md`**](roadmap-v0.5.0-and-rl.md) · [**`v0.5.0-design-and-post-core-oracle.md`**](experiments/05-loop-omni-v0.5.0/v0.5.0-design-and-post-core-oracle.md) | [`src/loop_omni/models/loop_omni_v5.py`](../src/loop_omni/models/loop_omni_v5.py) · [`scripts/ablate_v050_50m.py`](../scripts/ablate_v050_50m.py) |
| **前代历史只读归档（`v0.1.0–v0.3.0` 与早期主文档）** | [`archived/docs/loop_omni_v0.3.0_spec.md`](../archived/docs/loop_omni_v0.3.0_spec.md) · [`archived/docs/loop_omni_infinity_master_spec.md`](../archived/docs/loop_omni_infinity_master_spec.md) | [`src/legacy/README.md`](../src/legacy/README.md) · [`docs/evidence/v030-200m-20b/README.md`](evidence/v030-200m-20b/README.md) |
