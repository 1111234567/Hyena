# Loop-Omni v0.4.0（纯残差自适应循环 · 无滑窗三级记忆 · 稀疏自更新睡眠）架构设计规格书

> **文档状态**：**Phase 0 实证定稿（主干锁定 `anchor_orth_decay = 0.0` 纯残差，确立对称梯形探针 STE、临界阻尼 PI-on-Output 与单调自校准 `w_β`，进入正式 `src/` 落盘）**。  
> **演进脉络**：承接已完成 20B 预训（`step 40,690`, `val_bpb = 0.8921`, `225be10`）与本地 RTX 4060 Ti 诊断的 [`loop_omni_v0.3.0_spec.md`](loop_omni_v0.3.0_spec.md)（源码 [`../src/loop_omni_v3.py`](../src/loop_omni_v3.py)）；历史 `50M` 与 `8.3B` 档案保留于 [`loop_omni_infinity_master_spec.md`](loop_omni_infinity_master_spec.md)。

---

## 一、核心哲学：一条法则统领全网，用减法干掉冗余与补丁

### 1.1 `v0.3.0` 20B 实战结论（留什么、砍什么）
`v0.3.0`（`198.98M` 总参 / `~36M` 单遍激活，`5× RTX 5090` 训 `18.33 h` ≈ `￥286`）实测结果：
- **已验证（保留）**：① 纯文本 `val_bpb = 0.8921`（领先旧基线 `d12-10b` `0.0922 bpb`），0 红线、0 泄密；② 循环真降损（`R=1→4` 砸 `-0.290 bpb`，门控自发学出收敛权重 `w_loop_meta = [-0.792, +1.389]`）；③ 双统一影子价真会看难度分工（刷水文本 `SlotMHA` 关掉 `99%` 槽、95.5% 视觉块 `R=0` 跳核且保住 `vis_reach = 1.584`）；④ `SlotMHA` 推理旋钮丝滑（非重复单文档 6 位大海捞针 `552/1k/2k` 全中，`3,440 tok` 拧 `slot_bias = +2.0` 救回全中）。
- **已暴露（`v0.4.0` 彻底根除）**：
  1. **`c_r = 2p - 1` 步长劫持 + `InfiLoop` 冗余**：`LoopGate` 把停机概率当成残差步长乘数，训练期压成 `0.08–0.30`，推理期一拧 `loop_bias_offset` 即推飞隐态（`+0.5` 炸至 `1.349`）；内层 `InfiLoop` 又叠了第二道多余缩放；
  2. **`L1` `4096` 滑窗拐杖**：覆盖整条训练序列，削弱 `SlotMHA` 长程压力并引入人工大窗超参；
  3. **缺少跨日内生进化闭环**：扁平单级槽扛不住单日千万 token；外挂冻主干查表只能当玩具，外挂 15 条手工持续学习规则盲拧权重又会“紧了训不动、松了飞起来”；
  4. **现网代码暗病与碎片**：`kda_plus_nvrtc.py` 的 `v' = bw/(be+1e-6)*v` 导致 `explore` 位写梯度归零且 `k=4 DWConv` 前向泄污；任意 `T_run` 引发 `30 次/步` 同步与 `29.8 GiB` 碎片；无流式缓存致 4060 Ti 仅 `8.1 tok/s`。

### 1.2 `v0.4.0` 大一统原则与变更速查
**算多少（`LoopGate`）、存多细（`SlotGate`）、拉多深（`FetchGate`）、改哪块权重（逐词 `KDA+` 与睡眠稀疏增量 `δ`），全部由模型看懂语义后在三维硬件报价 `(λ_compute, λ_storage, λ_bw)` 下自己输出控制量，从预训练端到端长进权重——零独立滑窗层、零多余步长、零外挂手工持续学习规则、Core 内零新增冗余 FFN 层。**

| 维度 | `v0.3.0`（20B 已归档） | **`v0.4.0`（Phase 0 实证定稿）** |
| :--- | :--- | :--- |
| **骨干序列算子与查表排布** | `5 KDA+` + `L1 滑窗` + `L5/L7 SlotMHA`；`DynPKM` 在 `L1末/L5末` | **`6 KDA+` (`L0, L1, L3–L5, L7`) + `2 三级 SlotMHA` (`L2, L6`) + `DynPKM` 前置 (`L0后 / L2后`)**（全线严格 `3:1`、先查后想、**零独立滑窗层**） |
| **循环停机与传播** | `c_r = 2p - 1` + `InfiLoop` + 锚点阻尼 | **纯二元 `{0, 1}` `LoopGate` + 对称梯形探针 STE + 标准 Pre-Norm 纯残差**（锁定 `anchor_orth_decay = 0.0`，砍 `c_r` 与 `InfiLoop`，改用 `log1p(r)`） |
| **近/中/远情景记忆** | `L1 4096` 滑窗 + 单级 `L1` 槽 + `L0` 原文 | **`L0`（固定 32 近距原词 + 64 历史展开）↔ `L1` 自适应细槽 (`1/8`) ↔ `L2` 零参数定长 16 槽章页 (`1/128`, 精确质量守恒 + `[k_min, k_max]` 包围盒)** |
| **`SSMax` 与 `w_eff`** | `log(n_slots)` + `w_eff = b + (1-b)w` | **纯因果 token 计数 `log(N_vis)` + 独立纯 `w_eff = σ(...)`**（去 `0.05` 地板，睡眠调高开槽率零温度/权重漂移） |
| **视觉 2D 几何** | 主干 `L1` 滑窗内 3D 交错 MRoPE 帧内双向 | **`VisionConvStem` 末尾单帧双向 `2D Axial RoPE` 注意力（`base=100`，去冗余 SwiGLU）**，不碰文本/音频，`L2/L6` 守纯 NoPE 纯因果 |
| **硬件三维报价与冷回查** | 仅双预算（无冷回查门控，每词硬拉 `L0`） | **三正交物理报价 `(λ_compute, λ_storage, λ_bw)`（临界阻尼 PI-on-Output）+ 懒拉冷存 `FetchGate`（对称梯形探针 STE, 仅 `+8k` 参）+ `+3` 标量自校准 `w_β` 帕累托前沿训练**（普通词纯走热显存 `0` PCIe，统一适配任意硬件与睡眠） |
| **睡眠进化（蝶形双翼）** | 无 | **对称双翼 `Sleep Prelude (2L 双向 1D-RoPE)` → 共享 `Core`（三项 `β_sleep=0.2` 自校准折价自然停机）→ `Sleep Coda (2L 双向 1D-RoPE)` → 产出 `(k, v, η)` 以零超参自归一纯梯度更新 `L5` `64×256` 专家增量 `δ_e`（清醒 `0` 算力）** |
| **流式状态与提速** | 无增量解码缓存；任意 `T_run` 碎片 | **完备 `LoopOmniV4State`**（`3+3·R_max` 份 `KDA+` 态 + `DWConv` 尾缓冲 + 每圈 `last_active` 指针 + 增量金字塔 + `δ_e`）+ **`T_run` 256 对齐压实 + `FetchGate` 每头冷拉取跳过 + `ckpt_mode = "deep3"`** |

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
        C_FFN["Core 64x256 MoE (L5 末层路由专家承载稀疏塑料增量 phi_0 + delta_e)"]
    end

    subgraph W_OUT["清醒输出 (2L 纯因果)"]
        W_CODA["Waking Coda (L6: 三级 SlotMHA -> L7: KDA+ 收口润色) -> norm_f -> 文本输出"]
    end

    subgraph S_OUT["睡眠输出 (清醒 0 算力, 双向消歧与反查)"]
        S_CODA["Sleep Coda (2L 双向 1D-RoPE) -> norm_sleep -> (k_t, v_t, eta_t)"]
        S_UPD["L5 Router 稀疏路由 -> 零超参自归一纯梯度更新 delta_e -> 清热金字塔"]
    end

    W_PRE --> CORE --> W_CODA
    W_PRE -.->|"缓存 e_t (FP8)"| S_RAW
    S_PRE --> CORE --> S_CODA --> S_UPD
    S_UPD -.->|"直接演化 L5 64x256 非线性专家增量 delta_e"| C_FFN
```

---

## 二、200M 参考账本：精确参数与 1M–10M 清醒存储账

### 2.1 200M 参考档精确参数总账（按现网代码口径核算至个位）
沿用 64/16 对齐维度：`V = 65,536`（复用 [`../assets/tokenizer/superbpe-64k/tokenizer.json`](../assets/tokenizer/superbpe-64k/tokenizer.json)，`tie_embeddings = True`）、`d = 512`、`H = 8`、`d_h = 64`、`kda_rank = 128`、`d_raw = 128`。**总唯一参数 `212,416,770`（`212.42M`），非嵌入 `178,862,338`（`178.86M`）**；其中清醒路径占 **`200,344,832`（`200.34M`）**，睡眠双翼（`12,071,938` / `12.07M`）清醒期 **0 FLOPs、0 延迟**：

| 模块分区 | 详细构成 | 总参数量 | 占比 |
| :--- | :--- | ---: | ---: |
| **绑定词表 `wte/lm_head`** | `[65536, 512]` | `33,554,432` | `15.80%` |
| **视觉前端（仅图触发）** | `ConvStem (1,070,048)` + `2D坐标 MLP (33,600)` + `1L 单帧双向 2D-RoPE 注意力 (1,312,776)`（已砍冗余 SwiGLU） | `2,416,424` | `1.14%` |
| **音频前端（仅音触发）** | `12.5 Hz` 2 层因果 `1D Conv` | `980,224` | `0.46%` |
| **`KDA+`（6 层）** | `L0, L1, L3, L4, L5, L7`（每层 `1,326,120`；取代原 `L1` 滑窗并承接 `L7` 末尾收口） | `7,956,720` | `3.75%` |
| **三级 `SlotMHA`（2 层）+ 共享 `L0`** | `L2, L6`（每层 `1,616,064 + FetchGate 4,112 = 1,620,176`，**`L2` 章页零额外可学参数**）+ 全局 `W_raw_mqa (65,600)` | `3,305,952` | `1.56%` |
| **Prelude/Coda MoE（4 层）** | `1×512 共享 + 8×384 Top-2`（每层 `5,509,120`） | `22,036,480` | `10.37%` |
| **Core MoE（4 层）** | `1×1536 宽共享 + 64×256 Top-4`（每层 `27,590,656`；`L5` 末层路由专家原生承载稀疏睡眠增量 `δ_e`） | `110,362,624` | `51.96%` |
| **静态事实表 `DynPKM`** | `2×192² = 36,864 槽, val=512, topk=8`（全局共享 1 份，前置挂载于 **`L0` 后与 `L2` 后**） | `19,711,490` | `9.28%` |
| **睡眠蝶形双翼（清醒 0 FLOPs）** | `Sleep Prelude`（`2L` 双向 1D-RoPE 块 `5,773,312`）+ `Sleep Coda`（`2L` 双向 1D-RoPE 块 `5,773,312` + `norm_sleep 512` + `W_k, W_v, w_η, b_η, γ_logit 524,802` = `6,298,626`） | `12,071,938` | `5.68%` |
| **块 Norm、纯二元 `LoopGate` 与 `w_β`** | `8×4` 块 Norm（`16,384`）+ 顶层 6 Norm（`3,072`）+ `w_loop (1,024)` + `w_loop_meta[2]` + `b_loop (1)` + 三轴单调自校准 `β` 标量 `raw_w_beta_{loop,slot,bw} (3)`（**已删 `InfiLoop`**） | `20,486` | `0.01%` |
| **★ 唯一总参数** | **非嵌入 `178,862,338` (`178.86M`) + 词表 `33,554,432`（清醒侧 `200,344,832` / `200.34M`，睡眠侧 `12,071,938` / `12.07M`）** | **`212,416,770`** | **`100.00%`** |

*(单 token 清醒活跃非嵌入算力：`R=0` 多模态跳过 `9.89M`；`R=0` 文本 `14.95M`；`R=1` `36.89M`；`R=4` FLOPs 等效 `102.69M` —— **与 `v0.3.0` 几乎零额外清醒推理开销**。未来跨越小模型容量墙按同构放大至 `500M–1B (d=768–1024)` 或 `8.3B-A1.3B (d=2048)`。)*

### 2.2 1M / 5M / 10M 清醒工作记忆与运行态硬件账
设 `L1` 压缩比 $\rho_1 = 1/8$、`L2` 固定每 `G_2 = 16` 个闭合 `L1` 槽打成 1 页（综合 `1/128`），每页 `L2` 存 `(k_mean, v_mean, k_min, k_max)` 加 `16 B` 元数据（BF16 `528 B` / FP8 `272 B`）；`KDA+` 按 `3 + 3·R_max`（`27` 份）计 `3.38 MiB`（加 `0.24 MiB` `DWConv` 尾缓冲）；`L5` `64×256` 稀疏睡眠增量 `δ_e` 全 64 专家状态合计 BF16 `48.0 MiB`（FP8 `24.0 MiB`）：

| 规模与清醒长度 | `KDA+` & `DWConv` + `δ_e` 态 (VRAM) | **`L2` 章页常驻 VRAM (`1/128`, BF16/FP8)** | `L1` 细槽池 (RAM, BF16/FP8) | `L0` 共享原文池 (RAM, BF16/FP8) |
| :--- | :---: | :---: | :---: | :---: |
| **200M · `1M` tok** | `3.62 + 48.0 MiB` | **`62.9 / 32.4 MiB`** | `0.50 / 0.26 GiB` | `0.24 / 0.12 GiB` |
| **200M · `5M` tok** | `3.62 + 48.0 MiB` | **`314.7 / 162.1 MiB`** | `2.50 / 1.30 GiB` | `1.19 / 0.60 GiB` |
| **200M · `10M` tok** | `3.62 + 48.0 MiB` | **`629.4 / 324.2 MiB`** | `4.99 / 2.61 GiB` | `2.38 / 1.19 GiB` |
| **8.3B · `10M` tok** *(3 Slot×16头, `1/256`)* | `~38 + 384 MiB` | **`1.82 GiB / 944 MiB`** | `7.49 GiB` *(FP8)* | `2.38 GiB` *(FP8)* |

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
1. **门控打分（`r = 0..R_max-1`, `R_max = 8`，输入全经 `stopgrad` 隔离主干）**：
   $$s_{t,r}^{\text{raw}} = \frac{1}{\sqrt{2d}}\, w_{\text{loop}}^\top \big[\operatorname{skip\_norm}(\operatorname{sg}(h_t^{(r)}));\; \operatorname{soft\_floor\_norm}(\operatorname{sg}(\Delta h_t^{(r)}))\big] + w_{\text{meta},0}\,\log(1 + r) + w_{\text{meta},1}\,\log\!\big(1 + \operatorname{sg}(\text{rel\_dh}_t^{(r)})\big) + b_{\text{loop}}$$
   $$u_{t,r} = 6 \tanh\!\left(\frac{s_{t,r}^{\text{raw}}}{6}\right) - w_{\beta,\text{loop}}\,\log\beta_{\text{compute}}, \qquad w_{\beta,\text{loop}} = \operatorname{softplus}(\text{raw\_w\_beta\_loop}) > 0, \qquad p_{t,r} = \sigma(u_{t,r})$$
   其中 $r=0$ 时 $\text{rel\_dh}_t^{(0)} = 0$，$r \ge 1$ 时 $\text{rel\_dh}_t^{(r)} = \frac{\operatorname{RMS}(\Delta h_t^{(r)})}{\operatorname{RMS}(h_t^{(r)}) + 10^{-6}}$；推理期若显式传入 `loop_bias_offset` 则直接替代 $-w_{\beta,\text{loop}}\log\beta_{\text{compute}}$。
2. **朴素 STE 死因与对称梯形探针 STE（$\varepsilon = 0.05$）+ Horvitz-Thompson 修正**：
   - **为何朴素 STE 必塌至 `depth → 0`**：记单步残差损失为 $f(m) = \mathcal{L}_{\text{CE}}(h + m\Delta h)$。① **`f'(1) ≈ 0` 盲区**：当 `Core` 学到接近最优残差步长 $m^* \approx 1$ 时 $f'(1) \approx 0$（$m^* = 0.85$ 时甚至 $f'(1) > 0$ 反号！），朴素 STE 在 `want = 1` 仅在 $m = 1$ 处采导数 $f'(1)$，完全看不见省掉该步的真实损失增量 $f(0) - f(1)$，导致任意正影子价 $\lambda_{\text{loop}} > 0$ 都会单向把门控打死；② **`explore` 零 `Core` 梯度假死**：旧版 `want = 0` 探索位恒取 $m_{\text{fwd}} = 0$，使 $\partial \mathcal{L}_{\text{CE}}/\partial z = m_{\text{fwd}}\cdot \partial \mathcal{L}_{\text{CE}}/\partial h_{\text{next}} \equiv 0$，一旦深度跌落 `Core` 权重即永久失去训练信号、再无力翻盘。
   - **对称梯形探针 STE（Symmetric Trapezoidal Probe STE）**：令 `want` $= (p_{t,r} \ge 0.5) \land \text{alive\_valid}_{t,r}$，训练期对两个决策分支施加对称两端探针（推理期退化为纯二元 $m_{t,r} = \mathbb{I}[\text{want}]$）：
     - **`want = 1` 分支**：$1-\varepsilon = 95\%$ 走正常激活 `keep_normal`（前向 $m_{\text{fwd}} = 1$、续传至下圈 `next_keep = 1`，STE 缩放 $s_{\text{STE}} = \frac{0.5}{1-\varepsilon}$）；$\varepsilon = 5\%$ 走探针跳过 `probe_skip`（仍进核计算残差以产出端点导数，但前向 $m_{\text{fwd}} = 0$ 且本步停传 `next_keep = 0`，STE 缩放 $s_{\text{STE}} = \frac{0.5}{\varepsilon}$）；
     - **`want = 0` 分支**：$1-2\varepsilon = 90\%$ 彻底跳过不进 `Core`（$s_{\text{STE}} = 0$）；$\varepsilon = 5\%$ 走 `explore_0`（单步试跑、前向 $m_{\text{fwd}} = 0$，缩放 $s_{\text{STE}} = \frac{0.5}{\varepsilon}$）；$\varepsilon = 5\%$ 走 `explore_1`（单步试跑、前向 $m_{\text{fwd}} = 1$ 但不续传 `next_keep = 0`，缩放 $s_{\text{STE}} = \frac{0.5}{\varepsilon}$，**让 `Core` 权重即便在 `want = 0` 下也永久获得真实反传梯度**）。
   - **精确离散边际增益定理与 Horvitz-Thompson 校正**：
     $$m_{t,r} = \Big(\operatorname{sg}(m_{t,r}^{\text{fwd}}) + s_{\text{STE}}\,\big(p_{t,r} - \operatorname{sg}(p_{t,r})\big)\Big)\cdot \mathbb{I}[\text{alive\_valid}_{t,r}]$$
     $$\mathbb{E}\!\left[\frac{\partial \mathcal{L}_{\text{CE}}}{\partial p_{t,r}}\right] = \frac{1}{2}\big(f'(0) + f'(1)\big) = f(1) - f(0) + O\!\left(\|\Delta h\|^3\right)$$
     无论 `want = 1` 还是 `want = 0`，梯形求积对任意二次曲率（含 $m^* = 1.0 / 0.85 / 0.30$）均解析精确等于真实离散边际收益 $f(1) - f(0)$。同时因 `probe_skip` 每圈按概率 $\varepsilon$ 提前中止存活，训练期第 $r$ 圈的预算损失项与策略深度统计统一乘以 **Horvitz-Thompson 逆概率权重 $w_{\text{HT}}(r) = (1 - \varepsilon)^{-r}$**，确保深度均值与对偶误差严格无偏。
3. **标准 Pre-Norm 纯残差步进与“先查后想”主干排布**：令 $z_t^{(r)} = \text{Core}_4(h_t^{(r)})$，严格按 **`L2 (SlotMHA + MoE) → DynPKM #2 (带 L2 检索增量 Δz = z - h_in 查静态百科) → L3–L5 (3L KDA+ + Core MoE，L5 挂载睡眠增量 δ_e)`** 顺序执行（前置 Prelude 同步按 **`L0 (KDA+ + MoE) → DynPKM #1 → L1 (KDA+ + MoE) → e_t`** 消化静态百科再写 `e_t`；Coda 按 **`L6 (SlotMHA + MoE) → L7 (KDA+ + MoE) → norm_f → lm_head`** 查后收口，每层标准残差）：
   $$\Delta h_t^{\text{step},r} = m_{t,r}\,\big(z_t^{(r)} - h_t^{(r)}\big), \qquad h_t^{(r+1)} = h_t^{(r)} + \Delta h_t^{\text{step},r}, \qquad h_t^{\text{post\_core}} \leftarrow h_t^{\text{post\_core}} + \Delta h_t^{\text{step},r}$$
   - `keep_normal` 前向恒有 $m^{\text{fwd}} \equiv 1$（即 $h^{(r+1)} = z^{(r)}$），推理调节 $\beta_{\text{compute}}$ 或 `loop_bias_offset` 只改临界位 `0↔1`、绝不扭曲已激活步幅度，且与固定 `R` 共享同一流形；
   - 主干已由 Phase 0 5090 千步 `live-Core` 消融**实证锁定 `anchor_orth_decay = 0.0` 纯残差**（Core 输入直接为 $h_{\text{in}} = h^{(r)}$，彻底删去 `v0.3.0` 回退 `0.5*(h + e)` 的隐式锚点拉回，并规避 `anchor = 0.25` 强收缩不动点导致的能力损失）；梯度与 §3.6 临界阻尼 PI-on-Output 单标量影子价 $\lambda_{\text{loop,eff}}$（基价初值 `0.001`，目标 `1000` 步由 `4.0 → 2.5`；**彻底砍掉 `mu_loop_mod[3]` 人为保底补贴**）直接竞争；小模型 4 步收益耗尽属正常边界，不人为强迫深循环。

### 3.3 全主干 `6` 层 `KDA+`（`L0, L1, L3–L5, L7` — 顺手修两处现网代码 Bug）
`Prelude L1` 由滑窗替换为 `KDA+`，配合 `SlotMHA` 前移至 `L2 / L6`，全网形成严格对称的 `3:1` 布局（Core 内循环 `L3–L5 → L2` 与 Core 出到 Coda `L3–L5 → L6` 均严隔 3 层 `KDA+`，`L7` 负责输出前序列润色与抄写游标整合；`skip_mm` 跳核词在 `L7 KDA+` 仅走 `q_zero_mask` 更新状态、免跑 `L7` Query 与 MoE）。在沿用 `v0.3.0` 升级版 `KDA+`（L2-norm `q, k`、$\beta^e \in [0, 2),\; \beta^w \in [0, 1)$、FP32 三角求逆、$\Delta t_{\text{phys}}/\Delta n_{\text{skip}}$ 衰减、有界惊喜度 $\tilde{\eta}_{t,h} \in [0, 1]$）基础上，根治两处经代码核查实锤的 Bug：
1. **修 `explore` 写梯度归零 Bug**：WY 块右端改为直接构造 **`rhs = β_w · v - β_e · v_init`**（替代旧版先除 `be + 1e-6` 算 `v'` 再乘 `be`），使探索位（`m_fwd = 0`）在反向同时完整获得擦除与写入双项 STE 梯度，代码还更短；
2. **修 `k=4 DWConv` 探索位前向泄污 Bug**：Core `L3–L5` 在进 `k=4` 因果深度卷积前，将 `explore` 位的卷积输入乘 `m_fwd` 置零隔离（防止 `explore` 污染紧随其后 3 个真实活跃词的 `q, k, v`）。

### 3.4 无滑窗三级 `SlotMHA` 金字塔（`L2 / L6`：纯因果 · 统一 `e_t` 压槽 · 去 `M_1` · 零参数 `L2` 页 + 纯计数 `SSMax`）
两层 `SlotMHA` 前移至 **`L2`（Core 首层）与 `L6`（Coda 首层）**：① **`L2` 进 Core 第一步先检索**，单圈 `r=0` 即可把情景记忆交给 `DynPKM #2` 和 `L3–L5` 整整 3 层深推，且压槽前全序列 100% 处于同一套纯净 `e_t` 空间并带有完整 `eta_l1`（彻底消灭旧版 `L5` 把跳核多模态 `e_anchor` 与深层 `z` 混拼 `scatter_add` 的特征错配）；② **`L6` 紧贴 Core 出口直吃 `h_post_core`**（`eta` 取活跃位 `eta_l5` / 跳核位 `eta_l1`，零绕路体操），留 `L7 (KDA+ + MoE)` 润色输出。全三层保持**纯 NoPE 且 100% 纯因果**（**彻底删掉 `v0.3.0` 的 `frame_id` 帧内双向分支**——单帧 2D 双向交互已全收口在视觉前端 `2D Axial RoPE`，整个清醒主干 `L0–L7` 全线纯因果），彻底取消独立滑窗层，并落地四项根治简化（砍掉 `age % m_max` 与嵌套二级 STE 核，根治温度/边界 Bug）：

1. **`L0` 共享原文层（固定 `32` 近距原词 + 独立 `64` 历史展开，零独立滑窗层）**：
   - `Prelude` 出口经全局 $W_{\text{raw\_mqa}}$ 写入共享 `k_raw, v_raw [N, 64]`；
   - `L0` 微注意直接包含两个互不抢配额且严格互斥的因果集合：① **紧邻当前查询的最近 `W_local = 32` 个原词**（严格守因果且 `doc_id[j] == doc_id[t]`，零打包跨文档泄题；无条件直读不走 `top-K_1` 筛选，**路由偏置恒为 `0`**；复用已有 `k_raw, v_raw`，零额外 KV 显存、零独立滑窗层，彻底消灭变长槽“2 词塌缩”与吃光历史配额 Bug）；② 两跳检索命中的 **`top-K_1` 历史 `L1` 细槽原文**（仅取 `pos < t - 32` 与近距窗严格互斥防重复计权；**砍掉 `len <= 64` 硬截断**，`ExpandScore` 直接按单位词注意力密度 `alpha / len` 排序使高密针槽天然优先于长水槽，保留中心化路由 STE，每查询严格因果上限 `64` 词，`G=16` 并集仅合并访存，零未来泄题）+ `15% Raw-Drop`。
2. **`L1` 自适应细槽层（句子/短语级，`1/8`，砍 `M_1` 硬上限 + 砍 `mu_slot_head` + 纯 `w_eff`）**：
   - 沿用 `v0.3.0` 实证跑通的每头独立门控压槽原语（`u_b` + `2%` 随机强开 + 无偏合并 STE + **全头统一单标量 `lambda_slot: 0.35 → 0.125`，彻底砍掉 `mu_slot_head` 人为保底补贴**）；
   - **彻底取消人工单槽长度硬上限 `M_1`（无 `age >= m_max` 定时强制切槽）**：按质量守恒把刷水/静音/静止画面硬切与合并单槽在 Softmax 上数学严格等价；交由 `u_b` + `doc_id` 边界自由切分（`2%` 随机强开与 `6·tanh(s/6)` 负责防死梯度），刷水长段可无损压入单槽并直接砍掉 `slot_mha_nvrtc.py` 中 `age % m_max` 跨块取模与溢出回退逻辑；
   - **解耦并纯化 `w_eff`**：取消 `w_eff = b + (1-b)w` 与硬编码 `0.05` 地板，直接用纯 **`w_eff = σ(w_w^T RMSNorm(x) + b_w)`**（仅在归一化分母守标准防除零 `m + 1e-6`），既消灭睡眠调高 `slot_bias` 时水词权重暴涨 20 倍的畸变，又让混合槽内的废话词能压至 `~0.001` 不污染均值。
3. **`L2` 超槽章页层（零参数固定 16 槽打包 + 严格质量守恒 + `[k_min, k_max]` 包围盒）**：
   - 彻底砍掉冗余的第二套可学习门控、`lambda_slot_2`、路由对齐 KL 与嵌套二级 STE 核！`L1` 已按信息密度完成无人工上限的自适应语义切分（刷水词 `99%` 压缩、密文 `1/8`），**`L2` 直接将每头每连续 `G_2 = 16` 个闭合 `L1` 槽（遇文档边界截断）打包为 1 页**：水词自动一页装 `~1,600+` 词、密文一页装 `~80–128` 词，**零额外参数即天然继承 100% 语义自适应**！
   - **100% 严格质量守恒**：$M_p^{(2)} = \sum_{s \in p} m_s^{(1)}$，$\bar{k}_p^{(2)} = \frac{1}{M_p^{(2)}}\sum m_s^{(1)}\bar{k}_s^{(1)}$，$\bar{v}_p^{(2)} = \frac{1}{M_p^{(2)}}\sum m_s^{(1)}\bar{v}_s^{(1)}$；
   - **零参数严格上界路由（`[k_min, k_max]` 包围盒）**：每页同步记录逐维极值 $k_{\min,p} = \min_{s\in p}\bar{k}_s^{(1)}$、$k_{\max,p} = \max_{s\in p}\bar{k}_s^{(1)}$，第一跳路由得分 $\text{Score}_{\text{bbox}}(q, p) = \sum_{i=1}^{d_h}\max(q_i k_{\min,p,i},\; q_i k_{\max,p,i}) \ge \max_{s\in p}(q^\top \bar{k}_s^{(1)})$ 为数学严格上界，绝不漏同页反号双针（在 1,000 个真实相关段落页模拟中将 Recall@16 从均值 `1%–7.5%` 提至 `78.5%–92.0%`；Phase 1 在真实 `L1` 键分布上同步对照 `2-centroid` 选优）。
4. **单 Softmax 精确合并两跳 + 纯 token 计数 `SSMax`（全模态 100% 精确、零温度漂移）**：
   - 选出 `top-K_2` 历史 `L2` 页（`4k` 预训练设 `l2_top_pages = 4` 以激活真实 `L2` 稀疏路由并提速 4×，`1M–10M` 长程推理零参数调升至 `16`）后，在**同一个 Softmax** 内将这 `top-K_2` 页的粗槽项直接替换为其精确展开的 `≤ 16·K_2` 个 `L1` 子槽（再拼上当前未闭合 `L2` 页的 `L1` 细槽与开放尾槽）——因 $M_p^{(2)} = \sum m_s^{(1)}$ 严格守恒，零重复计权、零额外融合门；同时从展开的 `L1` 细槽按单位词密度 `ExpandScore`（含 `alpha / len`）选出 `top-K_1 = 4..8` 进入 `L0` 微注意；
   - **纯计数 `SSMax`**：因 `L2/L6` 全程纯因果，对数项直接取当前文档内因果可见总 token 计数 $N_{\text{vis}}(t) = t - \text{doc\_start} + 1$（1 次整数减法），对文本、音频、图像全模态严格精确，且与开槽率、睡眠高预算、`1:1` 无损模式**100% 无关**：
     $$\text{scale}^{\text{ss}}_{t,h} = \frac{1 + \gamma_h^{\text{ss}}\,\log\!\big(\max(1,\, N_{\text{vis}}(t))\big)}{\sqrt{d_h}}$$
5. **热显存优先的懒拉冷存门控 `FetchGate`（跨层带宽 `λ_bw`，每层仅 `4,112` 参）**：
   - 与 §3.2 `LoopGate` **完全统一于同一套对称梯形探针 STE（$\varepsilon = 0.05$）原语**，按头决定当前查询是否值得花跨层带宽从冷内存展开历史 `L1/L0`：
     - **先算热显存快路 `o_hot`（0 PCIe）**：仅读常驻热显存的闭合 `L2` 粗页 + 当前未闭合 `L2` 页的 `L1` 细槽 + 开放尾槽，以及热显存内 `L0` 本地 `32` 近距原词（$o_{t,h}^{\text{local32}}$），同时随手得到热显存 `L2` 注意力分布的长度无关归一化熵 $\tilde{H}_{t,h}^{(L2)} = \frac{H_{t,h}^{(L2)}}{\log(\max(2,\, N_{\text{hot}}))} \in [0, 1]$；
     - **门控打分（输入严格 `stopgrad` 隔离主干）**：
       $$s_{t,h}^{\text{fetch}} = \frac{1}{\sqrt{d}}\, w_{\text{fetch},h}^\top \operatorname{RMSNorm}(\operatorname{sg}(x_{q,t})) + w_{\text{ent},h}\,\operatorname{sg}(\tilde{H}_{t,h}^{(L2)}) + b_{\text{fetch},h}$$
       $$u_{t,h}^{\text{fetch}} = 6\tanh\!\left(\frac{s_{t,h}^{\text{fetch}}}{6}\right) - w_{\beta,\text{bw}}\,\log\beta_{\text{bw}}, \qquad w_{\beta,\text{bw}} = \operatorname{softplus}(\text{raw\_w\_beta\_bw}) > 0, \qquad p_{t,h}^{\text{fetch}} = \sigma(u_{t,h}^{\text{fetch}})$$
       （推理期显式传入 `bw_bias_offset` 时直接替代 $-w_{\beta,\text{bw}}\log\beta_{\text{bw}}$。）
     - **对称梯形探针切换（`0 ↔ 1` 零分布跳变 + 冷路径永不失梯）**：训练期记 `want` $= (p_{t,h}^{\text{fetch}} \ge 0.5)$——`want = 1` 走 `95%` 正常拉冷（$m_{\text{fwd}} = 1, s_{\text{STE}} = \frac{0.5}{1-\varepsilon}$）+ `5%` `probe_skip`（$m_{\text{fwd}} = 0, s_{\text{STE}} = \frac{0.5}{\varepsilon}$）；`want = 0` 走 `90%` 跳过 + `5%` `explore_0`（$m_{\text{fwd}} = 0$）+ `5%` `explore_1`（$m_{\text{fwd}} = 1$，确保冷 `L1/L0` 检索路径即使低拉取率也永久收到真实梯度），两者均取 $s_{\text{STE}} = \frac{0.5}{\varepsilon}$；令 $m_{t,h}^{\text{fetch}} = \operatorname{sg}(m_{t,h}^{\text{fetch,fwd}}) + s_{\text{STE}}\,\big(p_{t,h}^{\text{fetch}} - \operatorname{sg}(p_{t,h}^{\text{fetch}})\big)$，仅对参与探针或 `want = 1` 位触发冷内存 `L2→L1` 与 `L1→L0` 展开得到 $o_{t,h}^{\text{full}}$ 与 $o_{t,h}^{\text{raw\_full}}$：
       $$o_{t,h}^{\text{coarse}} = o_{t,h}^{\text{hot}} + m_{t,h}^{\text{fetch}}\,\big(o_{t,h}^{\text{full}} - o_{t,h}^{\text{hot}}\big), \qquad o_{t,h}^{\text{raw}} = o_{t,h}^{\text{local32}} + m_{t,h}^{\text{fetch}}\,\big(o_{t,h}^{\text{raw\_full}} - o_{t,h}^{\text{local32}}\big)$$
     - 推理期 `80%–90%` 普通词 `m_fetch^fwd = 0` 直接跳过冷拉取（**0 PCIe 往返**）；因 $M_p^{(2)} = \sum m_s^{(1)}$ 严格质量守恒，`o_hot` 与 `o_full` 同温度、同流形，切换零震荡。

### 3.5 原生高预算蝶形双翼稀疏自更新睡眠（无额外 Core FFN、无 `Ortho`、无手工上限）

彻底删除独立稠密 `M_φ` 块、删除 5 步 `Ortho` 噪音放大与向 0 衰减的 `α·W`、删除多余的 `η_max / τ / ‖ΔW‖_F` 手工超参补丁，也拒绝外挂 15 条手工持续学习规则——**围绕共享 `Core` 对称装配 `Sleep Prelude (2L 双向 1D-RoPE)` 与 `Sleep Coda (2L 双向 1D-RoPE)` 双翼，直接将睡眠可塑残差增量 `δ_e` 挂载到 `Core` 末层（`L5`）现有的 `64×256` 稀疏路由专家上**（$W_{\bullet,e} = \phi_{0,\bullet,e} + \delta_{\bullet,e}$，启动时 $\delta_e \equiv 0$）：

1. **清醒态读写与影子权重隔离（零睡眠开销、天然稀疏非线性电路）**：
   - 清醒期间 `Sleep Prelude` 与 `Sleep Coda` **彻底不运行（0 FLOPs、0 延迟、0 未来泄密）**；
   - `L5` MoE 每位专家仍是标准 SwiGLU（$E_{\phi_{0,e} + \delta_e}(x)$），清醒每圈循环直接运行经 `δ_e` 演化后的 `64` 个稀疏非线性电路；每个词仅激活 `4/64 (6.25%)` 专家，天然规避稠密串扰，且 `φ_{0,e}` 预训练基座**永不参与遗忘衰减**；
   - **静态影子隔离**：Phase 3 启用 `δ_e` 跨段元训练时，`L5` 路由专家必须**绕过步末静态 BF16 影子缓冲、直读可微的 `φ_{0,e} + δ_e`**（严防 `段 2` 截断反向计算图）；部署态睡醒后再将 `φ_{0,e} + δ_e` 合并刷入 BF16 影子，实现全天零额外推理开销。

2. **睡眠输入与第一幕（`Sleep Prelude 2L → Core 折价自然停机 → Sleep Coda 2L`）**：
   - **单一分布、免存原像素的统一睡眠输入**：训练期直接复用 `段 1` 走完 `Waking Prelude` 已在显存中的 `e_t [C, 512]`（文本、2D-RoPE 图像、12.5Hz 音频已统一为同构 `512d` 语义流，零重算）；部署期单日千万 token 按 `L2` 聚簇成 `4k–16k` 高价值块，纯文本从极轻 `uint16`（10M 仅 `20 MB`）重算 `e_t`，多模态直接读 FP8 量化缓存 `e_t`（`512 B/tok`，`1M` 多模态 token 仅 `~500 MB` 内存）——彻底免存原始 RGB/波形且**无 `L0_to_sleep_proj` 脱节模块，训练与部署 100% 同分布**。
   - **左翼 `Sleep Prelude`（`2L` 双向 1D-RoPE Transformer，`H=8, SwiGLU 1×1024`，`4k` 块 `< 1 ms`）**：从 `e_t` 做标准 Pre-Norm 残差（输出缩放零初始化起步，确保第 0 步进 `Core` 与清醒 `e_t` 100% 同分布）。睡眠发生在整段经历结束之后无未来泄密，**双向注意 + 1D RoPE** 在进 `Core` 之前就标清上午/晚间先后时间序、打通前后纠错，让最强的 **`110M Core` 真正“睁开双眼”狠狠深思**（同时完全不污染主干 `SlotMHA` 的纯 NoPE）。
   - **跨段 `doc_id`、睡眠 `k_raw/v_raw` 与对偶控制器隔离**：
     - 跨段聚簇（如上午+晚间拼接）进 `Core` 时**统一置单 `doc_id = 0`**（防止 `L2 SlotMHA` 与 `L3–L5 KDA+` 在文档边界硬截断跨段纠错；时间序已由 `Sleep Prelude` 1D-RoPE 标明）；
     - 睡眠期 `L2 SlotMHA` 直接对双向增强后的 `e_t^{sleep}`（配 `eta_l1`）单次压槽，其 `L0` 微注意所需 `k_raw, v_raw` 直接由 `W_raw_mqa(e_t^{sleep})` 当场计算（1 次 `512→128` 线性投影，与双向睡眠流对齐）；
     - 睡眠前向全程强制 **`record_stats = False`**（涵盖 `LoopGate / SlotMHA / MoE / DynPKM`，严防高预算睡眠与单主题聚集污染清醒态 `lambda_loop / lambda_slot / expert_bias / q_mean_core`）；
     - **折价影子价自然停机**：撤销 `R <= 8` 紧上限（仅留防随机初始化死循环/OOM 的宽松工程熔断），训练期睡眠直接接入 §3.6 三维硬件报价的统一睡眠折价（`β_sleep = 0.2`，即三项预算统一按 `0.2·max(λ_eff, 0)` 计价并同步注入自校准偏置 `-w_{β,•}·log(0.2)`）——简单词照样在 `r = 0..3` 自然早停至 **`T_alive == 0`**，极少数 `1%–5%` 最硬核瓶颈词享有 `~5×` 思考、存储与冷回查预算自由深思（依托 §3.4 纯计数 `SSMax` 与纯 `w_eff` 零温度漂移）；离线整段前向无须维护固定 `R_max` 份 `T=1` 增量 `KDA+` 态。
   - **右翼 `Sleep Coda`（接在 `Core` 出口 `h_post_core`，与 `Waking Coda` 对称的 `2L` 双向 1D-RoPE Transformer）**：绕开面向词表塌缩的 `Waking Coda`，直接在纯粹的概念态 `h_post_core` 上做 2 层双向消歧与反查，经末尾 `norm_sleep` 输出自带单位 RMS 的睡眠终态 $h_t^{\text{sleep}}$（**无需额外堆叠 Norm**）。双向视野天然根治因果盲区与反转诅咒——上午过时错词看见晚间纠错自动把 $\eta \to 0$ 掐死，而**提问位置**直接向前拉取后文已验证答案，在原提问空间 `k` 上写入答案修正量 `v`！

3. **睡眠期第二幕：从 `Sleep Coda` 产出 `(k, v, η)`，零手工上限自归一纯梯度更新 `δ_e`**：
   - 从 $h_t^{\text{sleep}} = \operatorname{norm\_sleep}(\text{SleepCoda}_{2\text{L}}(h_{\text{post\_core}}))$ 产出键、值与无硬封顶步长，其中**键直接复用现成 `L5.pre_mlp_norm`（`0` 新增参数，严对齐清醒态 `L5` MoE 输入流形并从根源封死 SwiGLU 四次方爆炸）**：
     $$k_t = \operatorname{L5.pre\_mlp\_norm}(W_k h_t^{\text{sleep}}) \in \mathbb{R}^d,\qquad v_t = W_v h_t^{\text{sleep}} \in \mathbb{R}^d,\qquad \eta_t = \operatorname{softplus}(w_\eta^\top h_t^{\text{sleep}} + b_\eta) \ge 0$$
   - 将 $[k_t;\; \mathbf{0}] \in \mathbb{R}^{2d}$ 送入现有 `L5` MoE 路由器（严格匹配 Core MoE `2d` 路由输入与 `r=0` 零差分口径）选出 `top-4` 专家与权重 $g_{t,e}$；记实时全量权重 $W_{\bullet,e} = \phi_{0,\bullet,e} + \delta_{\bullet,e}$（$\bullet \in \{d, g, u\}$），算当前脑中预测 $\hat{v}_t = \sum_{e \in \text{top4}} g_{t,e}\,E_{W_e}(k_t)$；
   - 对每组被命中的专家 $e$（词集 $\mathcal{I}_e$，对应隐态 $G_e = K_e W_{g,e}^\top,\; U_e = K_e W_{u,e}^\top,\; A_e = \operatorname{SiLU}(G_e),\; H_e = A_e \odot U_e$），先算**专家内自归一写入权与维度均方残差**（一个权重同时管写入与遗忘，彻底消除 `η_max / τ / ‖ΔW‖_F` 与废话稀释）：
     $$w_{t,e} = \frac{g_{t,e}\,\eta_t}{1 + \sum_{j \in \mathcal{I}_e} g_{j,e}\,\eta_j},\qquad E_{t,e} = \frac{w_{t,e}}{d}\,(\hat{v}_t - v_t)$$
   - 闭合式 SwiGLU 梯度（普通 BF16 GEMM）与**一行零超参纯梯度更新**：
     $$\Delta W_{d,e} = E_{:,e}^\top H_e,\qquad \Delta H_e = E_{:,e} W_{d,e},\qquad \Delta W_{u,e} = (\Delta H_e \odot A_e)^\top K_e,\qquad \Delta W_{g,e} = \big(\Delta H_e \odot U_e \odot \operatorname{SiLU}'(G_e)\big)^\top K_e$$
     $$\delta_{\bullet, e} \leftarrow \Big(1 - \sigma(\gamma_{\text{logit}})\sum_{t \in \mathcal{I}_e} w_{t,e}\Big)\,\delta_{\bullet, e} - \Delta W_{\bullet, e},\qquad \bullet \in \{d, g, u\}$$
   - **五条经 20B 真权重压测验证的极简稳态性质**：① **零废话稀释**：`5` 个新知识词（$\eta=1$）混在 `995` 个废话词（$\eta=0$）中，$w_{t,e}$ 与遗忘项严格零受影响；② **未命中逐位不动**：$\sum w_{t,e} = 0 \implies \delta_e$ 丝毫不衰减、零扰动；③ **无 $\eta^2$ 死区、无噪音放大**：小 $\eta$ 呈线性 $O(\eta)$，已学旧知 $\hat{v}_t \approx v_t \implies E_{t,e} \to 0$；④ **天然有界且跨规模尺度不变**：无论块长或 $\eta_t$ 多大，$\sum_{t \in \mathcal{I}_e} w_{t,e} \in [0, 1)$ 数学严格有界，实测 `50M → 200M (20B真权重) → 1B → 8.3B` 单步 MSE 降幅全部稳在 `18%–20%`、连睡 `100` 晚增量范数稳居基座 `2%–6%`；⑤ **基座永不衰减**：只衰减增量 $\delta_e$，预训练 $\phi_{0,e}$ 完好无损。

4. **端到端外层元学习、DDP 隔离与 `δ_e` 生命周期**：
   - **零截断真端到端外层元学习（不 `detach(e_t)`、显存照省 ~45%）**：在长书 / 跨文件代码 / 带反馈多轮流（`段 1 → 段 2`）上做外层训练：`段 1` 清醒前向结束后**当场 `Loss_1.backward()`**，立刻释放占 `~85%` 显存的 `段 1` `Core + Waking Coda` 激活；随后仅凭原始输入 `x_1`，以 `grad_checkpoint(WakingPrelude)(x_1)` 重算最前薄 `2` 层 `Waking Prelude`（`< 0.5 ms`）送入 `Sleep Prelude (2L) → Core (折价预算自然停机, record_stats=False, doc_id=0) → Sleep Coda (2L)` 产出 `(k, v, η)` 更新 `δ_e` → **同时清空 `段 1` 的工作金字塔与 `kda_states`（严防 `KDA+` 偷带上下文抢信号！）** → 用可微的 `φ_0 + δ_e` 严格因果预测 `段 2` + 随机抽样早期旧段并反传 `Loss_2`；峰值显存省近一半的同时，外层梯度 **100% 穿透更新式贯通睡眠双翼、控制头、`φ_0` 直至 `Waking Prelude` 与视听前端**（`段 2` 严格在 `段 1` 之后，双向睡眠零未来泄漏）；
   - **冷启与 DDP/优化器分组**：Phase 0–2 未启用睡眠时冻结睡眠双翼（`requires_grad = False`）防 DDP 报未使用参数；Phase 3 开启后 `b_η` 负偏置温和起步（如 `-2.0`）、`γ_logit` 初始 `-3.0`（$\gamma \approx 0.047$），单层 `L5` 稀疏活跃切片更新（`B = 1..2` 长流拼接）；优化器上双翼 2D 权重进 `NorMuon`、`w_η` 进控制头组、`b_η / γ_logit` 设 `wd = 0.0`；验收必须设**“同书跨段 vs 跨书乱序/反事实纠错”双对照**，杜绝模型仅靠写入常量体裁偏置刷假分；
   - **`δ_e` 生命周期与睡醒清理**：Phase 3 训练期跨独立书籍自动重置 `δ_e = 0`；部署期 `δ_e` 作为独立 `48 MiB`（BF16）/ `24 MiB`（FP8）终身记忆文件单独落盘与快照回滚（与基座权重解耦）。睡醒清空当日热 `L0/L1/L2` 金字塔（留极薄热尾页衔接当前任务）；当日闭合 `L2` 章页（`10M` 词 FP8 仅 `324 MiB`，一年约 `118 GB`）无需任何外挂筛选规则，按需直接整包原样冷落盘至 NVMe 备查或直接丢弃。

### 3.6 三维硬件报价、临界阻尼对偶控制与 `+3` 标量自校准帕累托前沿训练
把模型全部可微控制门控严格对齐到真实硬件的三条**正交物理瓶颈**（不拆死锁假维度、算力/带宽双门控统一采用对称梯形探针 STE 原语）：

| 物理硬件轴 | 单标量影子价 | 绑定门控 | 为什么不拆更多维度 |
| :--- | :--- | :--- | :--- |
| **算力（FLOPs / 延迟）** | `λ_compute` (`lambda_loop`) | **`LoopGate`**（`Core` 深度 `R_t`，基线目标 `2.5`） | `0..8×` 算力弹性已全覆盖；MoE 保持固定 `top-4` 守住批量 GEMM 吞吐。 |
| **存储（热 `L2` + 冷 `L1`）** | `λ_storage` (`lambda_slot`) | **`SlotGate`**（`L1` 开槽率，基线目标 `1/8`） | `L2` 为固定 `16` 槽零参打包，热显存 `L2` 与冷内存 `L1` 严锁 `1:16`，合为单一综合存储价 $\frac{1}{16}c_{\text{热}}+c_{\text{冷}}$ 无冗余；NVMe 冷归档 `10M` 仅 `324 MiB` 按睡眠周期整包落盘。 |
| **跨层带宽（冷→热 PCIe）** | `λ_bw` (`lambda_bw`) | **`FetchGate`**（冷回查率，基线目标 `0.15`） | 按需决定是否跨 PCIe 拉冷 `L1/L0`，普通词 `0` PCIe，直接解开千万上下文消费级显卡带宽死结。 |

1. **临界阻尼 PI-on-Output 对偶控制器（根治 AdamW + 纯积分双积分极限环）**：
   - AdamW 动量本身是一个积分器，叠加纯积分对偶更新（`λ ← λ·exp(η·e)`）会形成 180° 相移双积分振荡，且偏大初值（如 `0.04`）会在早期 `Core` 尚弱时把深度一击压死。三轴统一采用 **慢速乘性积分基价 $\lambda_{\text{base}}$（统一初值 `0.001`）+ 10 步 EMA 比例阻尼 $K_P \cdot e_{\text{ema}}$**：
     $$e_{\text{ema}}^{(k)} = 0.9\,e_{\text{ema}}^{(k-1)} + 0.1\,\operatorname{clip}\!\left(\frac{\bar{d}^{(k)} - d_{\text{target}}^{(k)}}{\max(d_{\text{target}}^{(k)},\, 10^{-4})},\, -1,\, 2\right)$$
     $$\lambda_{\text{base}}^{(k)} = \operatorname{clip}\!\left(\lambda_{\text{base}}^{(k-1)}\,\exp\!\big(0.03\,\text{lr\_mult}\cdot e_{\text{ema}}^{(k)}\big),\, 10^{-5},\, 2.0\right), \qquad \lambda_{\text{eff}}^{(k)} = \operatorname{clip}\!\left(\lambda_{\text{base}}^{(k)} + K_P\,e_{\text{ema}}^{(k)},\, \lambda_{\min},\, 2.0\right)$$
     其中算力轴取 $K_P = 0.02,\, \lambda_{\min} = -0.05$，存储与带宽轴取 $K_P = 0.01,\, \lambda_{\min} = -0.03$；当 $\lambda_{\text{eff}} < 0$ 时仅作临时软扶正阻尼、不随 $\beta$ 放大：
     $$\lambda_{\text{use}}(\beta) = \beta\,\max(\lambda_{\text{eff}},\, 0) + \min(\lambda_{\text{eff}},\, 0)$$
     $$\mathcal{L}_{\text{budget}} = \lambda_{\text{use}}^{\text{compute}}(\beta_{\text{compute}})\,\bar{p}_{\text{loop}}^{\text{HT}} + \lambda_{\text{use}}^{\text{storage}}(\beta_{\text{storage}})\,\bar{p}_{\text{slot}} + \lambda_{\text{use}}^{\text{bw}}(\beta_{\text{bw}})\,\bar{p}_{\text{fetch}}$$
2. **单调自校准报价灵敏度 $w_\beta = \operatorname{softplus}(\text{raw\_w\_beta}) > 0$（全网仅 `+3` 标量）与帕累托前沿训练**：
   - Phase 0 5090 千步实证暴露：固定写死 `-log(β)` 在睡眠 $\beta = 0.2$ 时强灌 `+1.609` logit 偏置，会把 **`98%+` 的简单词一起硬推至 `r = 7`**。为此三轴各引入 `1` 个单调正标量（`raw_w_beta_loop`、`raw_w_beta_slot`、`raw_w_beta_bw`，初始化为 $\log(e - 1)$ 使 $w_\beta = 1.0$，置入 `wd = 0.0` 优化器组）：
     $$u_\bullet = 6\tanh\!\left(\frac{s_\bullet}{6}\right) - w_{\beta,\bullet}\,\log\beta_\bullet, \qquad w_{\beta,\bullet} = \operatorname{softplus}(\text{raw\_w\_beta}_\bullet) > 0$$
   - **`80%` 清醒批次**：取基准报价 $\beta_\bullet = 1.0$（对数偏移恒为 `0.0`）、`record_stats = True`，平稳更新三轴 $\lambda_{\text{base}}$ 与 $e_{\text{ema}}$；
   - **`20%` 清醒批次 + 全部睡眠批次**：三轴各自独立对数均匀抽样 $\beta_\bullet \in [0.2,\, 2.0]$（睡眠期固定 $\beta_\bullet = 0.2$），`record_stats = False` 不扰动基准对偶态，同时保持 `-w_{β,•}·log(β_•)` 可微，端到端自动校准三轴真实价格弹性。
   - **收益**：仅 `+3` 个标量即让同一套权重从预训练学出平滑单调的硬件帕累托前沿——部署至端侧、`4060 Ti 8GB`（PCIe/显存紧）、`5090 / B200`（充裕）或夜间睡眠时，只需填入该硬件的三项相对报价 $\beta_\bullet$，模型原生输出最优资源分配，杜绝简单词被过推至满深且拧旋钮零外推漂移。

### 3.7 完备流式状态包 `LoopOmniV4State`（修齐 `T=1` 等价缺失项）
统一封装流式状态 `LoopOmniV4State`，确保预填充与 `T=1` 增量解码数值严格等价：
- `kda_states[3 + 3·R_max]` + `dwconv_buf[3 + 3·R_max, 3, 3d]`：`L0, L1, L7` 各 `1` 份 + Core `L3–L5` 每圈 `r = 0..R_max-1` 各自独立 `1` 份 FP32 矩阵态（200M `27` 份 = `3.38 MiB`）与 `k=4 DWConv` 尾缓冲（`0.24 MiB`）；
- `last_active_{pos, t_phys, doc_id}[R_max]`：按圈记录上次真活跃词的全局位置、时间戳与文档 ID，确保跨步停机时的精确 $\Delta n_{\text{skip}}$ 与跨文档强制重置（彻底杜绝文档切换在浅圈停机导致深圈混入旧文档脏态）；
- `pyramid[2]`：`L2/L6` 增量 `L0/L1/L2` 池、`L1` 开放尾槽与 `eta_prev / k_prev`（及音频 `Conv1d` 尾缓冲）；
- `delta_e`：`L5` `64×256` 稀疏睡眠增量态（200M 全 64 专家 BF16 `48.0 MiB` / FP8 `24.0 MiB`，与基座权重解耦、可独立落盘回滚）。

长书语料弹药备选已核验合规的 Harvard IDI `Institutional Books 1.0`（`242B` tok）或 Common Corpus 抽样 `10%–15%` 混训。

---

## 四、零外依 NVRTC 内核流水线与热路径提速

严格守 `ctypes` 调 `nvrtc` + `nvcuda`、`local_spill_bytes == 0`、`c_void_p` 加载 `.cubin` 与严格 eager 对拍红线，并在 `v0.4.0` 落地以下 **5 项现网实装热路径优化**：
1. **`T_run` 256 对齐压实 + `FetchGate` 每头 `active_mask` L2/L0 冷拉取跳过**：Core 每圈按 `256` 向上对齐有效活跃槽宽（`T_run`）以大幅削减变长张量分配器碎片，配合 `FetchGate` 按头 `active_mask` 在冷路径直接跳过未触发头的 `L2→L1` 两跳展开与 `L0` 历史原文拉取（注：每圈活跃计数读回同步与纯 GPU 侧 NVRTC 前缀和压实核列为后续优化项，现网不宣称零主机同步）；
2. **分层选择性激活重算 `ckpt_mode = "deep3"`（32GB RTX 5090 20B 预训默认）**：保持前两圈 `r = 0, 1` 全速无重算，仅对深圈 `r >= 2` 启用激活重算，在 `20%` 帕累托采样命中 `β_compute = 0.2` 深思批次时仍将 5090 32GB 峰值显存稳控于 `~16 GiB` 以内；
3. **DDP 通信瘦身与零通信确定性帕累托采样**：启用 `bf16_compress_hook` 压缩梯度通信，将 `post_step()` 中三轴对偶与 MoE/DynPKM 缓冲归约合并为 **1 次融合 `all_reduce`**；帕累托报价 `β` 采样改为基于 `(seed, step, mb_idx)` 的确定性全卡一致 RNG（零通信开销，长训于前 `min(500, max(1, warmup_steps // 2))` 步冷启门控后启用；步边界停机检查的 `broadcast_int` 仍按需保留）；
4. **Coda `L6/L7` 真压实跳过 `skip_mm`**；
5. **极简三级 `SlotMHA` 核流水线（SMEM-tiled `l2_twohop_bwd_kv` + 训练/推理分级 `l2_top_pages`）**：因彻底砍掉 `M_1`（`age % m_max` 跨块扫描与溢出回退）、砍掉 `frame_id` 帧内双向分支、且 `L2` 为零参数定长 16 槽打包 + `[k_min, k_max]`，`L1` 退化为纯教科书式单遍分段前缀和，仅需加 `L2` 16 槽归约核与 SMEM 分块（SMEM-tiled）的 `l2_twohop_bwd_kv` 两跳合并读/反传核；`4k` 预训练设 `l2_top_pages = 4`（激活真实 `L2` 稀疏路由并使两跳提速 4×），`1M–10M` 长程推理零参数调升至 `l2_top_pages = 16`；`δ_e` 自归一纯梯度更新全为标准大矩阵 BF16 GEMM，零异构小核。
6. **Phase 0 实证核级暗病根治（FP32 + BF16 严格 eager 对拍全通）**：
   - **BF16 `slot_attn_bwd_kv_bf16_tc_kernel` `qsub` 循环 Bug 修复**：旧版 BF16 Tensor Core 反向核将 `TC_KV_BQ`（`dh=64` 为 `64` 行、`dh=128` 为 `48` 行）查询载入共享内存 `sh_Q / sh_dO` 后，仅执行了首块 `q = 0..15` 单次 `16`-行 MMA，静默丢弃了其余 **`75%`（`dh=64`）/ `66.7%`（`dh=128`）** 闭合槽 `dK/dV` 梯度；补齐 `for (int qsub = 0; qsub < q_cnt; qsub += 16)` 子块遍历后，闭合槽 BF16 反向对拍误差**收窄 `200×–925×`**（同步回填 `src/slot_mha_nvrtc.py`，前向 `0` 改动、100% 兼容 `v0.3.0` 权重）；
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

2. **Phase 1（单因子接入零参数 `L2` 16 槽打包、单 Softmax 两跳合并与 `FetchGate (λ_bw)` + 三维 `β` 帕累托前沿）**：在 `16k–64k` 多针长文档上实测真实 `L1` 键分布下的 **`[k_min, k_max]` vs `2-centroid`** 路由，验收 `l2_oracle_recall@16 >= 0.90`、零重复计权、且 `FetchGate` 在 `~15%` 冷拉取率下大海捞针不掉点、`bw_bias_offset` 平滑可调。
3. **Phase 2（单帧 `2D Axial RoPE (base=100)` 视觉前端 + 音频流 + 完备 `LoopOmniV4State` 长书 TBTT）**：验证任意长宽比图像与 `H_p=1` 单行 OCR 零 `NaN`、流式 `T=1` 与整段预填充数值逐位对拍通过。
4. **Phase 3（单因子接入蝶形睡眠双翼 `2L+2L` 与 `L5` 稀疏增量 `δ_e` 端到端元训练）**：在 `2–4` 段跨块因果长流上，跑 `Sleep Prelude (2L) → Core (高预算自然停机) → Sleep Coda (2L) → δ_e`，严格**同步清空金字塔与 `kda_states`**，对照“同书跨段 vs 跨书乱序/反事实纠错”，验收 `post_sleep_bpb_gain` 显著为正、旧段零遗忘、且 `η_t` 呈现真实语义分化而非躺平为 `0`。
5. **Phase 4（云端多卡正式预训 — 200M 验收或直上 `500M–1B` 跨越容量墙）**：叠齐全部热路径提速并验收短/中程本地百 `tok/s` 增量解码。

### 5.2 核心生死监控探针（`metrics.jsonl` 必录）
沿用 `v0.3.0` 基础 8 项探针，新增/升级 **`v0.4.0` 专属 3 项硬红线**：
1. **三硬件旋钮与对偶阻尼稳定性**：评估期自动抽检 `β_compute ∈ {2.0, 1.0, 0.5, 0.2}`、`β_storage ∈ {2.0, 1.0, 0.2}`、`β_bw ∈ {2.0, 1.0, 0.2}` 及固定 `R`，断言零炸 loss、零温度漂移，并监控三轴 `λ_base / λ_eff`、`w_β` 演进、`fetch_rate` 与冷拉取节省比；
2. **`L2` 两跳路由召回**：`l2_oracle_recall@16`（稳态目标 `>= 0.90`）与单 Softmax 质量守恒误差（`< 1e-5`）；
3. **稀疏睡眠块 `δ_e` 健康度**：`sleep_eta_mean / std`（防 `η→0` 死区）、活跃更新专家占比、`‖δ_e‖_F / ‖φ_{0,e}‖_F` 有界监控，以及**拔金字塔+清 `KDA+` 后的反事实纠错/跨段 `bpb` 净增益与旧段保真差**。

---

## 六、`v0.4.0` 永久否决防火墙

完整继承 [`loop_omni_v0.3.0_spec.md`](loop_omni_v0.3.0_spec.md) 第六章全部 11 条血泪红线，并基于 20B 实测、两轮红队审计与 Phase 0 实证新增 **9 条永久禁令**：

12. **禁复活 `c_r = 2p - 1` 步长耦合、`InfiLoop` 冗余缩放或锚点拉回（`anchor_orth_decay > 0`）**：停机开关前向必须纯二元 `{0, 1}`，主干锁定 `anchor_orth_decay = 0.0` 纯 Pre-Norm 残差；
13. **禁给小模型加人为强迫深循环补丁**：200M `R=3→4` 边际收益耗尽属正常容量边界；
14. **禁在主干保留独立滑动窗口层**：由 `KDA+` + `L0` 固定 32 近距原词 + `L1/L2` 金字塔统一承接；
15. **禁在 `L1/L2` 压缩槽 Key 上施加高频 2D RoPE，或视觉 2D-RoPE 套用文本 `base=10000`**：前者导致均值相位抵消，后者废掉近半频段；
16. **禁在睡眠期关门控强迫全员无脑硬跑固定超大 `R`**：放开睡眠循环次数必须依托 `LoopGate` 逐词自然停机至 `T_alive == 0`（简单词早停、极少数难题词自由深思，仅配宽松工程防死循环熔断，并在睡眠元训练中端到端覆盖深圈），严禁无门控把所有词硬推离流形；
17. **禁把 `SSMax` 绑在随开槽率漂移的 `n_slots` / `M_vis` 上，或把 `w_eff` 绑死 `b`**：前者致睡眠高预算温度跳变，后者致水词开槽瞬间权重暴涨 20 倍；
18. **禁在 `L1` 保留人工单槽切分上限 `M_1`（`age >= m_max`）或在 `L2/L6` `SlotMHA` 保留 `frame_id` 帧内双向分支，禁在 `L2` 章页堆叠第二套可学习门控/二级 STE 核或单向量路由，禁在 `KDA+` 用 `bw/(be+1e-6)` 截断 `explore` 写梯度或未掩码污染 `DWConv`**：`L1` 自由语义切分、`L2/L6` 100% 纯因果、`L2` 章页固定 16 槽打包保质量守恒，`KDA+` 直算 `rhs = bw·v - be·v_init` 并掩码 `DWConv`；
19. **禁在睡眠更新中使用 5 步 `Ortho(ΔW)` 放大零误差噪音、向 `0` 衰减清零基座 `φ_0`、或堆叠 `η_max / τ / ‖ΔW‖_F` 与外挂手工多层持续学习阈值规则**：睡眠采用 `φ_0 + δ_e` 稀疏残差增量、复用 `L5.pre_mlp_norm` 对齐键空间与零手工上限的自归一均方纯梯度更新，经外层端到端元学习原生习得；
20. **禁回退单侧朴素 STE、无阻尼纯积分对偶环或写死 `w_β = 1.0`**：`LoopGate` 与 `FetchGate` 必须统一采用对称梯形探针 STE（含 `probe_skip` 与 `explore_1`）及 Horvitz-Thompson 修正，三轴影子价必须采用慢速乘性基价（初值 `0.001`）+ 10 步 EMA 比例阻尼的 PI-on-Output，三轴帕累托偏移必须经正标量 `w_β = softplus(raw_w_β)` 单调自校准。
