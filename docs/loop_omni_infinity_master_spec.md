# Loop-Omni-∞ 8.3B-A1.3B（50B 原生真实世界版）统一工程规格书

> **文档地位（唯一真源）**：本文档将下一代全模态循环架构的完整推演、前沿调研、硬件实测与系统精算收口为**仓库内单一权威规划规格书**，已解决前序 9 份阶段草稿中的全部口径演进与冲突（历史专项附卷目录见文末第八节）。
> **当前状态**：**暂定目标方案**（尚未修改现网基座代码，关键新增机制尚待 `50M / 0.4B` 代理门禁实测验证；现网已落地基线与现状见 [`../model-training.md`](../model-training.md)）。

---

## 一、顶层定版摘要与三大设计哲学

### 1.1 三大核心第一性原理
1. **原生真实世界涌现路线**：**预训练 0 外部教师蒸馏、0 LLM 洗稿改写、0 硬丢简单词**。数据清洗仅做**机械去污**（去重、去 SEO/广告/导航模板/乱码），保留真实语言、真实代码库与真实音视频的长尾熵；**100% 全词算完整 NTP 预测损**，靠无界深度把算力动态让给难词/高惊奇处；后训练优先依赖**客观可验证环境（代码单测/数学验算/视音定位/1M 证据核验）的 Omni-RLVR**，避免教师单峰塌缩与“做题家”脆性。
2. **按熵分流、压缩即智能**：**可压缩冗余**（长段废话、视频静帧背景、声学波形、冗余 CoT、凑数尾专家）强制走窄瓶颈去噪提精，消除 Softmax 分母稀释与 Superposition 特征串扰；**不可压缩高熵锚点**（UUID、数值、代码符号、密排 OCR、原话）严禁有损压糊，直通仅存 4 层无损 `MLA` 或 `<vzoom>/<azoom>` 按需回查。
3. **克制反缝合怪 + 静态图硬件友好**：所有新机制锁死 **100% 静态张量形状 + 零 `.item()` 同步 + 零破坏 `MLA` $W_{UK}/W_{UV}$ 吸收 + 零步索引 $\phi(r)$ + 满秩 $h_r\in\mathbb{R}^{2048}$ 保护**，且关键新增项均绑定 **`0.4B` 代理止损门禁**。

### 1.2 总规格速查卡

| 维度 | 暂定锁版规格 |
| :--- | :--- |
| **模型代号与参数** | **`Loop-Omni-∞ 8.3B-A1.3B`** — 总唯一参 **`8.361B`**（`8,360,814,150`），单 Core 步活跃 **`~1.30B`**（标称 $R=4$ 展开 40 层，推理无界 $r\in[1,\infty)$） |
| **骨干拓扑** | `(4, 8, 4)` + `1L KDA-MTP (D=1)`；**`3:1 KDA : MLA`**（12 层 KDA + 4 层唯一解耦 MLA：`L3/L11` Partial-TMRoPE、`L7/L15` NoPE），$d=2048, H=16, d_h=128, d_c=512, d_r=64$ |
| **MoE 专家配置** | **`Iso-Exposure 24/96`**（Prelude/Coda `1 共享(1536)+24 路由(1280)`；Core `1 共享(1536)+96 路由(1280)`）；预训固定 `Top-4`（50B 下每专家精确等曝光 `8.33B` tok），后训 **`DTop-p k ∈ [0, 8]`** |
| **词表与全模态** | **`64k SuperBPE (V=65,536, t=57,344, uint16)`**（修单数字 `r"\|\d"` + 5% BPE-Dropout + 末 256 控制槽）；原生 `63M` Omni-In（`VisionOmniStem` + `Mimi RVQ-1` 语义流 + `18M Stem-EMA SIGReg JEPA`）+ 独立 `150M` 全双工 Talker |
| **上下文与注意力** | **原生 `1M`（端侧叠 `DMS` 推 `4M`）**；读侧 **`Loop-Zoom NSA-MLA`（`B1=64, B2=512`）+ `4:1 GDLA` 潜空间去噪 + `Post-SDPA Gate`**；后训末段可选 1.5k 步页对齐 **`DMS`** |
| **无界深度与动态规划** | 时间齐次 `InfiLoop` + 正交重注入 + 晚步 `STARS` + **`Prelude-Anchored` 块级并行计划槽 $P_c$** + **Prefill 事前元认知预算头** + `SV-Halt` / `~2M` $\hat{E}_\psi$ + **`O-Backtrack` 正交回滚 & 高熵 `M=2/4→2` 潜搜索** |
| **主力训练硬件与 50B 账单** | **`AutoDL 4× H800 SXM`**（`320G`，**`2.0 天 / ¥1,711–¥2,058`** 50B 预训）或 **`4× 6000D` / `8× 5090`**（`5.6 天 / ~¥3,000–¥3,650`）+ 免费 **`Colab AI Ultra 2,000 CU/月`** 补刀后训/消融 |
| **本机 8GB `4060 Ti` 日用表现** | WDDM 净可用 `6.91 GiB`：`Marlin-W4 + KV4` 满血 **`1M` 仅占 `6.08 GiB`（余 `+0.82 GiB`）@ `262–285 tok/s`**；叠后训 `DMS` 可一键切换 **1M 全无损 `KV8`（`5.95 GiB`）** 或 **`4M` 超长上下文（`~290 tok/s`）** |

---

## 二、整体架构总览与精确参数账本

```mermaid
flowchart LR
    subgraph OmniIn["原生 63M Omni-In 前端 (0 外部权重)"]
        TXT["64k SuperBPE (uint16)\n末256控制槽 + 6-Track"]
        VIS["VisionOmniStem (41M)\n0-.item() GOP-95% + TimeChat + OmniZip\n(OCR 细节靠 <vzoom> 原片回查)"]
        AUD["AudioOmniStem (22M, 12.5Hz)\n仅吃 Mimi RVQ-1 语义 + 韵律摘要\n(RVQ 2-8 下放 Talker / <azoom>)"]
        JEPA["18M Stem-EMA SIGReg JEPA\n(训练潜预测 / 推理物理惊奇 e_world)"]
    end

    subgraph PRE["Prelude (4层: L0-L2 KDA + L3 MLA-TMRoPE, 24E MoE)"]
        P_BLK["Prelude 4L + Anchor-RMSNorm → 锚点 e"]
        PLAN["Prelude-Anchored 持久计划槽 P_c\n(C_p=64, M_p=8, d_p=256, Blelloch扫描 + SlotSelfAttn)"]
        BUD["Prefill 事前元认知预算头 (<1M)\n输出自动努力度 τ_auto + 4D 资源先验"]
    end

    subgraph CORE["时间齐次无界 Core (8层: 6 KDA + L7 NoPE / L11 TMRoPE MLA, 96E MoE)"]
        INJ["正交锚点重注入 + 6D u_r + 零初计划槽注入 + FiLM"]
        KDA["6L KDA (FP32 态 6 MiB 驻留 L2)\nDecode 影子步只读 / 停机原子提交"]
        MLA["2L Loop-Zoom NSA-MLA + 4:1 GDLA\nPre-RoPE 质心池化 + 单 W_UV 三路融合 + 4 档静态变焦"]
        MOE["8L IsoExp 96E MoE (预训 Top-4 / 后训 DTop-p k∈[0,8])\n3-Phase 偏置 + 96B 不应期迹"]
        INF["InfiLoop 内容衰减残差 + STARS + SV-Halt / ~2M E_ψ"]
        BT["O-Backtrack 正交回滚 (Step-0 仅埋 +512 参)\n高熵 10-15% 词触发 M=2 / 4→2 潜分支"]
    end

    subgraph CODA["Coda (4层: L12-L14 KDA + L15 MLA-NoPE, 24E MoE) + 原生加速"]
        CD["Coda 4L (硬保 ≥Gear 1 护逐字) + Anchor-RMSNorm + Chunked FLCE"]
        MTP["1L 共享 KDA-MTP (D=1, 44M)\nFP8 草稿头 + KDA 快照无损回放 + 出口 Top-2 决胜"]
        TLK["150M 独立全双工 Talker (承接 RVQ 2-8 声学与 80ms 语音)"]
    end

    TXT & VIS & AUD --> P_BLK
    VIS & AUD -.-> JEPA
    P_BLK --> PLAN & BUD & INJ
    JEPA -.->|"e_world"| PLAN
    PLAN -.->|"零初残差/FiLM (Internal RL)"| INJ
    BUD -.->|"τ_auto"| INJ
    INJ --> KDA --> MLA --> MOE --> INF --> BT
    BT -.->|"r=2..∞ 继续/回滚换轨"| INJ
    INF -->|"停机 h_best"| CD --> MTP
    INF -.->|"h_loop1 / h_core_final"| TLK
    CD -.->|"h_coda_mid"| TLK
```

### 精确唯一参数总账（Python 逐项核验）

| 组件模块 | 参数量 | 占比 | 备注与优化器归属 |
| :--- | :---: | :---: | :--- |
| **基础骨架 `MoE-Loop-8.3B`** (`(4,8,4)` 3:1 + `IsoExp 24/96` + `63M` Omni-In + `44M` 1L MTP) | `8,344,500,000` | `99.804%` | 2D 矩阵走 `NorMuon`，Embed/Norm/Bias/Router 走 `C-AdamW` |
| **+ `Loop-Omni-∞` 无界核** (`FiLM` + `InfiLoop` + `SV-Halt` + `~2M` $\hat{E}_\psi$ + 3-Phase 路由) | `+4,457,000` | `+0.053%` | 静态显存 `< +0.04 GiB` |
| **+ `4:1 GDLA` 潜空间去噪**（4 层 MLA 各增 4 个共享噪声头 $Q_2$ + $\lambda_h$） | `+6,422,528` | `+0.077%` | **`0 B` KV 增量**，保 $W_{UK}/W_{UV}$ 吸收 |
| **+ `Loop-Zoom NSA-MLA` + 休眠 `DMS`**（L1/L2 金字塔 + 三路门 + 变焦控 + `8.2k` DMS） | `+2,269,000` | `+0.027%` | 1M 金字塔元数据仅 `+40.5 MiB` |
| **+ `Prelude-Anchored` 持久计划槽 $P_c$**（`C_p=64, M_p=8, d_p=256` 精简主配） | `+2,633,000` | `+0.032%` | 需过 `0.4B` 门禁（`d_p=512` 可选 `+6.05M`） |
| **+ Prefill 事前元认知预算头** + **`O-Backtrack` (6D $\mathbf{u}_r$) & `MLA-Read-Gate`** | `+532,622` | `+0.006%` | `O-Backtrack` 仅 `+512` 参、`MLA-Read-Gate` `+4,110` 参 |
| **★ 暂定锁版总唯一参数** | **`8,360,814,150`** | **`100.000%`** | **`8.361B` 总参 / `~1.30B` 单步活跃（总增量仅 `+0.196%`！）** |

---

## 三、五大核心模块精确数学与工程规格

### 3.1 `3:1 KDA : MLA`、`IsoExp 24/96 MoE` 与 `Anchor-Centered RMSNorm`
- **MLA 硬红线**：严禁任何 post-$W_{UK}$ 归一化（已移除 `k_nope_norm`），仅保留 `kv_norm(c_kv)`、`q_nope_norm`、`kr_norm` 与 `MuonClip`；Decode 期 100% 走吸收态 $q_{\text{abs},h} = q_{\text{nope},h} W_{UK,h}^\top \in \mathbb{R}^{512}$。
- **`Anchor-Centered RMSNorm`**：全网采用 `scale = init_scale + w`（`w` 零初），常规 Norm 锚 `1.0`，Peri-LN 后置 Norm 锚 DeepLoop 缩放 $\beta_{\text{DL}} = 1/\sqrt{8 N_{\text{eff}}}$，防 WD 把残差增益拉爆 25×。
- **MoE 路由防跨轮塌缩**：路由输入拼入 $\operatorname{RMSNorm}(\Delta h^{(r)})$ + **3-Phase 物理阶段无辅损偏置**（初态/演进/收敛）+ 每 token **`96 B` 短时不应期迹 $m_t^{(r)}$**（监控相邻轮专家 Jaccard `< 40%`）。*（`0.4B` 可选 A/B：等参 `1.5×` 宽 `ReLU²` [共享 `2304`/路由 `1920`] vs `SwiGLU`。）*

### 3.2 `Loop-Omni-∞` 无界时间齐次自治核（无步索引 $\phi(r)$）
给定 Prelude 不可变语义锚点 $e = \operatorname{Prelude}(x_t)$（$h_0=e, N_0=0, D_0=0, \Delta h_0=0$），每步 $r=1,2,\dots$ 执行严格相同的自治算子：

$$\tilde{h}_{r-1} = \left(h_{r-1} - \frac{\langle h_{r-1}, e\rangle}{\|e\|_2^2 + \varepsilon}e\right) + e,\qquad \mathbf{u}_r = \big[b_{\text{init}},\; \log(\rho_{r-1}+\varepsilon),\; \kappa_{r-1},\; \gamma_{r-1},\; \tau,\; b_{\text{bt}}\big] \in \mathbb{R}^6$$

$$z_r = \operatorname{Core}_\theta\!\big(\tilde{h}_{r-1}^{\text{plan}};\; \operatorname{FiLM}(\mathbf{u}_r, \operatorname{RMSNorm}(\Delta h_{r-1}), \mathbf{p}_r)\big),\qquad h_r = h_{r-1} + \gamma_r(z_r - h_{r-1}),\quad \gamma_r = \frac{e_r}{\beta D_{r-1}+e_r}$$

- **晚步 `STARS` 谱正则**：仅对近收敛态施 $\max(0, \hat{\sigma}_{\max}(J_r)-0.92)^2$，前步允许近等距演进（$\rho(J)\approx 1$）、解出后锁定稳定吸引子。
- **KDA 影子步与 MLA 原地槽**：思考中（$r < r_t^\star$）KDA 只读不可变 $S_{t-1}^\star$（`6.00 MiB` FP32 锁死 4060 Ti L2），停机（$r = r_t^\star$）原子 rank-1 提交；MLA 原地覆写当前槽位 `t_cur`，每 token 永远只占 **1 槽**。

### 3.3 自适应压缩与去噪注意力（`Loop-Zoom NSA-MLA` + `4:1 GDLA` + 后训页对齐 `DMS`）
1. **两级潜金字塔（`B1=64`, `B2=512`）+ 2 语义槽 / 2 高通锚点槽**：把 $c_{kv}\in\mathbb{R}^{512}$ 分 4 个 128 维子空间——2 槽平滑压叙事，2 槽对块内残差 $\Delta c_i = c_{kv,i} - \bar{c}_{\text{blk}}$ 做**高通尖峰池化**防止数字/实体被均值淹没；Step-0 零初始化退化为均值池化。
2. **Pre-RoPE 3D TMRoPE 质心池化**：对 `L3/L11` 维护 `17 KiB` 环缓暂存旋转前 $\hat{k}_{r,i}$，块闭合时池化未旋转键与 3D 质心 $\bar{\mathbf{p}}_m$ 再施一次 `UnifiedTMRoPE3D`（保高频通道 100% 范数，杜绝直接平均旋转键导致 98.4% 抵消）。
3. **`4:1 GDLA` 潜空间减法去噪 + 单 $W_{UV}$ 三路融合**：4 层 MLA 共享 4 个噪声头 $Q_2$，三路分支（`cmp` 历史 L2 加 `Zero-Floor` 清长尾噪底、`slc` 选中 L1 原块、`win` 最近 512 因果窗）先在 512 维潜空间完成减法去噪与门控融合，**仅调一次 $W_{UV}$** 再接外部乘法 `Post-SDPA Gate`：

$$o_{c,h}^b = \operatorname{SDPA}\!\big(q_{\text{abs},h}^{(1)}, C_{kv}^b\big) - \sigma(\lambda_h(x))\cdot\operatorname{SDPA}\!\big(q_{\text{abs},\lfloor h/4\rfloor}^{(2)}, C_{kv}^b\big),\qquad o_h = \sigma(g_h(x))\odot\Big(\sum_{b\in\{\text{cmp,slc,win}\}} g_h^b o_{c,h}^b\Big)W_{UV,h}$$

4. **`Mean+Max` 专头防淹没路由 + 4 档静态变焦桶**：跨头打分 $s_m = 0.5\cdot\text{Mean}_h(p_{h,m}) + 0.5\cdot\max_h(p_{h,m})$，漏斗 Top-16 L2 → 128 L1 → `Twilight` 对齐 **4 静态硬件桶 `K_slc ∈ {0, 16, 32, 48}`**（外加步级休眠 `Gear -1` 跳读保写）；Coda `L15` 硬保底 $\ge$ Gear 1；`4k` 预训走 `cuDNN 9` 稠密单路（`opt4k`），`16k+` 切三路。
5. **后训可选页对齐写驱逐（`PT-2c` 1,500 步 `DMS`）**：**严禁在 50B 预训练开启！** 仅在后训用 2.5h 蒸馏出层共享 16-对齐分桶（`len_m ∈ {0,16,32,64}`）延迟驱逐（`W_delay=512–2,048`），硬保护 `<zoom_obs>/<frame_s>/高熵锚点`，跨层差分保真（`L3/L7` 高压、`L11/L15` 护槽）。

### 3.4 三块原生动态规划拼图
1. **`Prelude-Anchored` 块级并行持久计划槽 $P_c$（`C_p=64, M_p=8, d_p=256`）**：锚定并行 Prelude 输出 $E_c$ 与邻态跃迁 $\delta^{\text{pre}}$ + 物理惊奇 $e^{\text{world}}$，走 Blelloch $O(\log N_c)$ 线性并行扫描（留存偏置 `[+0.5, +4.5]` 覆 `100 ~ 6,000+` tok）→ 严格右移 1 块 → 读侧 `SlotSelfAttn` 非线性子目标仲裁 → 零初残差/FiLM 注入 Core（0 未来泄漏、保满秩 $h_r$、兼作后训 `Internal RL` 子目标接口）。
2. **双闭环元认知控制**：Prefill 末块挂 `<1M` 事前预算头输出 $\hat{\tau}_{\text{auto}}$ 与 4D 资源先验，与事中 `SV-Halt`（多步前瞻 VoC 标签）+ `~2M` 能量头 $\hat{E}_\psi$ 协同驱动 **4D 弹性算力面（潜深 $r$ × MoE 宽 $k\in[0,8]$ × 注意力变焦 Gear × CoT 长度 $L$）**。
3. **`O-Backtrack` 正交回滚 & 稀疏高熵潜搜索**：后训 `Latent-PRM` 校准 $\hat{E}_\psi$ 后解锁；连续 2 步能量反升或震荡 $\kappa_r<-0.5$ 时，Gram-Schmidt 正交入库坏方向、回滚 `InfiLoop` 至最优快照并把失败专家叠入 **`96 B` 不应期迹**确定性换轨（**0 字节 KV/KDA 回滚税**）；仅对 `10%–15%` 高熵分叉词触发 `M=2`（端侧日用）/ `M=4→2`（端侧深思 & 云端 `B=512` RLVR）潜分支 + 出口 Top-2 `1L KDA-MTP` 弱决胜（$\lambda_{\text{mtp}}\le 0.1$）。

### 3.5 原生 `63M` 全模态前端与 `1L KDA-MTP (D=1)`
- **视觉**：`41M VisionOmniStem`（0-`.item()` GPU 融合 `GOP-95%` + `TimeChat-Online` 块级差分 + `OmniZip` 听音剪画 + `VisionZip` 语义槽），密排 OCR/小字由零增参 `<vzoom>` 无损放大原片回查。
- **音频**：`22M AudioOmniStem`（`12.5 Hz / 80 ms`），**主干仅吃 `Mimi RVQ-1` 纯语义码本 + 韵律摘要**，`RVQ 2–8` 声学波形下放独立 `150M` 全双工 Talker（细微声学靠 `<azoom>` 按需全码本回查）。
- **世界模型与投机**：`18M Stem-EMA SIGReg JEPA`（`+0.35%` FLOPs，训练防 Stem 欠拟合 / 推理做 $e^{\text{world}}$ 物理惊奇触发器）；`1L KDA-MTP (D=1, 44M)` 配 FP8 草稿头 + KDA 快照回放无损校验。

---

## 四、Pretrain Step-0 十六条硬接口契约与 0.4B 止损门禁

### 4.1 Step-0 十六条契约总表（一次预埋，后训/1M/RLVR 零重构）

| 编号 | 契约名称 | Step-0 落地硬要求 |
| :---: | :--- | :--- |
| **C1–C4** | **统一打包 / 3D TMRoPE / 变长段重置 / 无 `k_nope_norm`** | 6-Track (`0..5`) 打包 + 实数 3D 坐标 + `segment_reset` 清 KDA 态 + MLA 严禁 post-$W_{UK}$ Norm |
| **C5–C6** | **原生控制词槽 / `UnifiedHaltingRouter`** | `64k SuperBPE` 末 256 槽预留 `<think>/<vzoom>/<azoom>/<zoom_obs>` 等；单步 Decode 与 Prefill 共用一套停机与缩放逻辑 |
| **C7–C8** | **三点隐态抽头 / `1L KDA-MTP` 快照回放** | 暴露 `h_loop1 / h_core_final / h_coda_mid` 供 150M Talker 与 80ms 打断；MTP 强制支持 KDA 状态克隆与精确回放 |
| **C9–C10** | **同源 `shared_blockwise` FP8 / 训推零漂移门禁** | 训练与 RLVR 两端严守同源 MXFP8/Blockwise 核，单测锁死 `check_rollout_train_logp_parity()` 满足 `\|Δlogp\| < 0.03` |
| **C11–C12** | **`PyramidCacheLayout` / 非对称门控冷启** | KV 结构预留 L1/L2 句柄与 `17 KiB` Pre-RoPE 环缓；门控偏置硬锁 `(b_win=+1.0, b_slc=+0.5, b_cmp=-0.5)` + `L_route` / `L_gate-floor` |
| **C13–C14** | **静态 4 桶 `R3-Full` 回放 / 休眠写侧 `DMS`** | 锁死 `K_slc∈{0,16,32,48}` 静态桶；Rollout 导出 `exit_depth (1B) + u_in_t* + expert_id + zoom_gear (2b) + keep_mask (1b)`；`dms_mode="off"` 休眠 |
| **C15–C16** | **6D $\mathbf{u}_r$ 回溯钩 + 休眠 `MLA-Read-Gate` / 计划槽接口** | Step-0 预埋 `+512` 参 $b_{\text{bt}}$、暴露 `router_bias_ext` 与 `e_world`；`MLA-Read-Gate (+4.1k)` 初始 $\sigma(+2.0)$；计划槽 $P_c$ 与事前预算头预留开关 |

### 4.2 `0.4B / MoE-2B` 门禁验收与早停止损线（先验证、再烧 50B 正式预算）
在正式开训 `8.3B (50B)` 前，先用本地 `4060 Ti`（`50M/150M` 跑 `CompleteP` 坐标校验 + 35h `RegMix`）与 `AutoDL RTX 5090`（`~¥140` 跑 `0.4B / 10B`）完成全部关键单变量门禁：
1. **无界循环外推**：$r \in \{4, 8, 16, 32\}$ 保持潜深度增益 $\varphi \ge 0.46$、无发散、MoE 跨轮 Jaccard `< 40%`；
2. **`Loop-Zoom + 4:1 GDLA`**：`32k–128k` NIAH $\ge 95\%$ 且多跳 `RULER` 反超纯 `MoBA` $\ge +2\%$；
3. **持久计划槽 $P_c$**：`0.4B @ 2B tok` 上 `32k` 长文 / 代码 / Gold-BPB 净降 $\ge 0.004$（不达标直接关闭剥离）；
4. **音频 `RVQ-1` 分流 & 等参 `ReLU²`**：`Audio-QA` BPB 持平或反降；`ReLU²` 若在等 FLOPs 下 6 域 BPB 降 $\ge 0.005$ 则替换 `SwiGLU`，否则守 `SwiGLU`。

---

## 五、50B 原生真实世界训练方法与 Omni-RLVR 蓝图

### 5.1 数据哲学（50B 机械去污原生包，拒绝 AI 洗稿与预训蒸馏）
- **配比由本地 `4060 Ti (0 CU, 35h / ¥3.3 电费)` 实测定案**：用 `50M` 缩放全模态代理跑 `36 组 × 200M` (`RegMix`) + `150M` 代理跑 Top-3 × `1B` (`AutoScale`)，锁定 `en / zh / code / math / vision / audio` 6 域最优配比。
- **反过拟合与原生红线**：50B 总预算采用 **`~35B–40B` 唯一真实语料（$U_D / N_{\text{moe}} \ge 4.2$ 极度安全，轻度 1.2–1.5× 重复顶级真实数/码/书籍）**；**0% LLM 重写改写、0% 外部教师 Logit 蒸馏**，保留真实论坛/Issue/Commit/口语/原生音视频分布；统一预处理为 **`MDS` 流式分片（~249 GB，图片 1fps 384p JPEG，语音预编 Mimi `uint16`）**。

### 5.2 优化器、稳定化与 3 阶段解耦调度
- **优化器主栈**：`Polar Express (5步)` + **`NorMuon`**（2D 矩阵）+ **`Cautious Weight Decay (CWD)`** + `C-AdamW`（Embed/Norm/Bias/Router）+ `CompleteP (α=1)`（同步缩放 AdamW `eps`）+ WSD `CPU-EMA / 末 5–8 ckpt Souping`。
- **两大必装稳定保险丝**：
  1. **MLA `MuonClip (QK-Clip, τ=100)`**：更新后按头缩放 $W_{QC}^{(h)}, W_{KC}^{(h)}$（$\gamma_h^{0.5}$）与 $W_{QR}^{(h)}$（$\gamma_h$），**铁律：严禁缩放全头共享的 $W_{KR}$！**
  2. **`MXFP8 (1×32 UE8M0)` 必须用 `RCEIL`（向上取整 2 的幂）**；精度孤岛：`MoE Router / 偏置 / KDA 递推态 S_t / MLA Softmax` 强制 **FP32**，`Embed / 主与 MTP 头 / 首尾层 / Peri-LN / SV-Halt` 保 **BF16**；开 `8-bit Opt + BF16g` 时强制随机舍入 **`BF16-SR`**。
- **批大小渐进热身 + 3 阶段解耦（50B）**：守住单卡微批 `B_tok=16k`，调累积步数走 **`128k (2B) → 256k (8B) → 512k (40B)`**（仅 `+0.8%` 耗时换高早期步数效率）；三阶段解耦：**S1 (`0–70%`, `4k`, Stable LR)** → **S2 Mid-Training (`70–85%`, Stable/0.5× LR, `16k→128k` + 整仓代码/长文, ≥35% S1 回放)** → **S3 Annealing (`85–100%`, `1-sqrt` 严格退火归零 `η_min=0` + `WSD-S` 留 Stable 断点, `32k+1M` 混合)**。

### 5.3 五轴防崩盘解锁课程与纯客观 Omni-RLVR
1. **S1 (`4k`)**：仅开 `MoE (固定 k=4)` + `Loop (R=1→2→4→Hybrid 90/10，10% 重尾随机 TBPTT 70% k=2 / 30% k=4，90% 主体死守 Full BPTT)` + `Omni Stem (前 5% 高 LR 暖身)`；锁死 `Loop-Zoom` 稠密单路、`DTop-p` 关、`SV-Halt` 冻、`DMS` 关。
2. **S2/S3 (`16k→1M`)**：`T≥16k` 先锁 `Gear 2` 稳住 `Loop-Zoom` 路由自蒸馏，末 15% 解锁 4 档变焦 + **协议 ② 两遍终态对齐**。
3. **PT-0 / PT-1（轻量格式与工具 SFT）**：仅做最小化指令/对话/`<vzoom>/<azoom>` 工具与 1M 稀疏证据激活（防过训熵塌缩，守熵地板 $H \ge 0.35\text{ nats}$），解锁 **`DTop-p k∈[0,8]`** + `D-LoopOPD` 自蒸馏。*(注：若未来想额外刷榜单，可在此处低成本可选外挂 `200M Strict-1:1 Top-16 OPD`，默认原生路线关闭。)*
4. **PT-2（冻结校准与可选写压缩）**：`PT-2a` 冻结主干校准 `SV-Halt` + $\hat{E}_\psi$ + $\tau$ + 事前预算头 → `PT-2c` 可选 1.5k 步页对齐 `DMS`。
5. **PT-3（客观环境 Omni-RLVR）**：
   - 算法核心：**`RLTT-SAPO`**（Qwen 平滑软门控 $\tau_{\text{pos}}=1.0 < \tau_{\text{neg}}=1.05$ + `Dr.GRPO` 去 $\sigma$ 偏置 + `CISPO` 保分叉词梯度）+ **`R3-Full (Depth × Expert × Zoom × keep_mask)`** + **`GRESO + POPO`**（事前滤死题 + 优先级回放池）+ `CDB` 3 队列并发 Rollout（`B=256/512`，深步直读终态快照反传末 $k$ 步提速 `~2×`）；
   - **奖励与密度塑形**：纯客观验证（代码单测/数学符号验/视觉 `<box>` GIoU/音频 tIoU+WER+静音乱序反事实/1M 证据块 ID），采用 **“仅正解组内相对信息密度奖励”** + `CODI` 潜思自蒸馏（绝不对错题扣长度分！）；`PT-3a` 先冻停机门冲纯能力，`PT-3b` 最后解锁 4D 联合策略梯度与 `O-Backtrack`。

---

## 六、内核工程梯队、全硬件 50B 预算账本与仓库前置修复

### 6.1 内核优化两级梯队（坚决砍掉 Tier-C 全网 Mega-Kernel）
- **★★ Tier-A（3–5 天，吃走 ~75% 红利）**：`8-bit Opt + BF16-SR` + Zero-GEMM `SAC-FP8`（砍掉 22% 过度 AC 税）；`torchao MXFP8 (RCEIL)`（`sm_120`）或 `DeepGEMM + FA3`（`H800/H100`）；`Dao-AILab/SonicMoE`（`-45%` MoE 激活显存）；`cuDNN 9.8+` 矩形 `192/128` SDPA；`Liger FLCE (chunk=4096)` + `Flash-Muon (SYRK)`；端侧 **`Marlin-W4 + 零训练 KV4(g=64, k_r BF16) + 3 张静态 CUDA Graph + FlashMoBA`**；云端 RLVR 拉满 **`B=256/512 + FlashInfer + cache.fork(G=8)`**。
- **★ 精选 Tier-B（1–2 周，仅写 5 把开源买不到的专属尖刀）**：① `TileLang/Triton` 融合 `Canon-B + KDA WY + 影子步`；② 1 个 Triton 逐元素超级核（`Peri-LN + AdaLN + 正交注入 + InfiLoop + SV-Halt + FP8 尾声`）；③ 0-`.item()` 单遍 GPU `GOP-95%` 核；④ 端侧 `L2-Persisting (6 MiB)` KDA 影子步核 + NVRTC 融合 `MoE-Decode GEMV`；⑤ 云端轻量持久 `CDB` & 零拷贝 `u_in_t*` 捕获。
- **✖ 坚决跳过 Tier-C**：手写全网 Persistent Mega-Kernel / `sm_120a` PTX（花 2 个月仅多挤 `+3%–6%`）。

### 6.2 全硬件 50B 执行总账（实时报价锚定 2026-12-13）

| 硬件平台与并行策略 *(Tier-B 优化后)* | 50B 预训耗时 | **50B 预训账单** | 定位与避坑要点 |
| :--- | :---: | :---: | :--- |
| **★★ `AutoDL 4× H800 SXM` (320G, NVLink)** | **`2.0 天`** | **`¥1,711–¥2,058`** *(包日约底价)* | **最省钱且最快主力！** 开机 `nvidia-smi` 必验 `700W`（若 350W PCIe 版约 `×1.36`）；挑数据盘可扩容 `≥500 GB` 机子 |
| **★ `AutoDL 8× RTX 5090` (256G, PCIe ZeRO-2)** | `5.6 天` | **`¥2,959–¥3,453`** | 单卡 `¥3.14/h` 库存极足（`0.4B 10B` 仅 `¥138` 消融首选）；**严禁开 TP/ZeRO-3 防 PCIe 崩** |
| **★ `AutoDL 4× RTX 6000D` (336G, PCIe ZeRO-2)** | `5.6 天` | **`¥3,179–¥3,707`** | `84G` 专业卡 FP32 全速，性价比反杀 `PRO 6000 (¥8.80/h)` |
| **★ `Colab AI Ultra` 免费额度 (`2,000 CU/月`)** | 弹性补刀 | **`¥0` 边际现金** *(用完即止)* | 优先抢 **`H100 SXM5 (18 CU/h)`**；`G4` 实测耗速 `>8.3 CU/h`（曾达 `12.35`）时 H100 反省 50%；**切忌买 Colab PAYG** |
| **★ 本地 `RTX 4060 Ti 8GB` (`6.91 GiB` WDDM)** | 常驻 `0 CU` | 仅电费 `¥0.156/h` | `50M/150M` `CompleteP`/`RegMix` + 单测 + 最终日用 **`1M KV4 (6.08G @ 262–285 t/s)`** / **`1M KV8 (5.95G)`** / **`4M KV4 (~290 t/s)`** |
| **✖ 明确淘汰 / 禁碰** | — | — | AutoDL **`H20-NVLink`**（同价慢 6.6× 巨坑）、`A800/A100/V100/MTT`、Colab `L4/v5e-1`、单芯 `v6e-1`（8.3B 物理 OOM）、自购二手 `MI210`（1 张卡钱够租 `4× H800` 训 5–10 轮！） |

### 6.3 仓库开工前必修的 3 个已知旧代码 Bug（✅ 已全部修复并通过 271 项回归测试）
1. ~~[`src/optim.py`](../src/optim.py#L23-L38)~~：**已修复** — 改为按 `nn.Embedding` 实例 + `embed/lm_head/wte/wpe` 匹配，词嵌入彻底归入无衰减嵌入组；
2. ~~[`src/bpe.py`](../src/bpe.py#L29-L38)~~：**已修复** — 正则改为独立单数字 `r"|\d"`（旧词表加载自动沿用各自保存的 `pattern` 零破坏），并顺手修正 `vocab_size <= 65536` 的 uint16 边界；
3. ~~[`src/checkpoint.py`](../src/checkpoint.py#L110)~~：**已修复** — 统一 `map_location="cpu"` 载入并在 `load_state_dict` 后立即释放临时字典，消除 GPU 双份峰值 OOM。

---

## 七、坚决否决清单（反缝合怪永久防火墙）

- **架构类**：双套大网 `HRM` / 整稿 `TRM` / PrefixLM `HRM-Text`；拆散 8 层 Core 做宏算子路由或 `2×4L` 切换（`JSR>1` 爆炸 + `4× H800` 反慢 `+22%`）；逐 token 跳层 / 非因果 `MoD`；闭环 Core 串行慢规划器（`+1,673%`）；在主残差流 $h_r$ 插硬 VQ 或极窄低秩瓶（破坏叠加 BFS）；按头驱逐 `DMC/DuoAttention/Ada-KV`（MLA 共享 $c_{kv}$ 省 0 字节）；把 `Titans/Infini/MTLA` 叠在 MLA 上；`H-Net/BLT` 字节分块；步索引 $\phi(r)$；任何 post-$W_{UK}$ Norm；`MTP >= 2`。
- **训练与系统类**：预训期 `RPT`（`55×–546×` 算力）；预训期不可逆写驱逐；主体步截断 `TBPTT` 或 `k=1` JFB；裸 `GRPO/DAPO` 跑 MoE-Loop；无条件线性 CoT 长度惩罚；预训期 `NVFP4/1.58-bit`；全网手写 Tier-C Mega-Kernel；端侧 8GB 跑 `M=8` 潜分支。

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
