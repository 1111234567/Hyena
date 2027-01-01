# 外部论文与开源工程参考核验边界（`reference`）

> **文档定位**：本页为 `F:\model-training` 全仓 **L4 外部论文与开源工程参考核验清单**（对标 `F:\agi\docs\reference.md`）。本页严格区分**“源码与本机实测已核验”**、**“数学方程已核验但做了结构性改写”**以及**“前瞻规划吸收但尚未在本仓真机运行”**三类来源边界，吸收归档主文档 [`../archived/model-training.md`](../archived/model-training.md) 的开源工程清单，并补齐贯穿 `v0.1.0 → v0.4.0 → v0.5.0 / RLVR` 全部核心外部文献的核验结论与**未直接照搬原因**。
> - **唯一纯净设计主文档**：[design.md](design.md) · **权威术语与符号字典**：[terms-and-symbols.md](terms-and-symbols.md) · **统一评测标准**：[benchmark-standard-v1.md](benchmark-standard-v1.md) · **`v0.5.0` 与 RL 蓝图**：[roadmap-v0.5.0-and-rl.md](roadmap-v0.5.0-and-rl.md)
> - **冻结研究证据总索引**：[evidence/README.md](evidence/README.md) · **历史主文档归档**：[`../archived/model-training.md`](../archived/model-training.md)

---

## 按问题快速定位

| 想查的外部工作或设计来源 | 本页核验入口 | 仓内落地与实证去向 |
| :--- | :--- | :--- |
| 线性注意力 `KDA+` 与 Delta-Rule 为什么必须去中间 `SiLU` 并耦合 $\beta$ | [一、线性注意力与 Delta-Rule](#一线性注意力与-delta-rulekimi-linear-kda--wy) | [`nn/kda.py`](../src/loop_omni/nn/kda.py) · [Wave 1/2 复验](experiments/04-loop-omni-v0.4.0/v0.4.0-wave1-wave2-efficiency-and-kda.md) |
| `NorMuon`、真 5 步 Polar Express、CWD 与 CompleteP 怎么用、哪些没抄 | [二、优化器正交化与缩放定律](#二优化器正交化与缩放定律polar-express--muon--cwd) | [`optim/normuon.py`](../src/loop_omni/optim/normuon.py) · [`optim/param_groups.py`](../src/loop_omni/optim/param_groups.py) |
| 两阶段 `SuperBPE` 为何自写而不直接搬第三方词表 | [三、分词器与字节归一化评测](#三分词器与字节归一化评测superbpe) | [`src/bpe.py`](../src/bpe.py) · [benchmark-standard-v1.md](benchmark-standard-v1.md) |
| `DynPKM` 与无辅损非对称 MoE 相比经典 PKM / DeepSeekMoE 改了什么 | [四、离散产品键记忆与细粒度 MoE](#四离散产品键记忆与细粒度-moedynpkm--pkm--deepseekmoe) | [`nn/pkm.py`](../src/loop_omni/nn/pkm.py) · [`nn/moe.py`](../src/loop_omni/nn/moe.py) · [v0.2.1 1.5B](experiments/02-loop-omni-50m/v0.2.1-50m-dynpkm-1.5b.md) |
| YOCO / CLA / LastKV / LCKV / NSA / SSMax 如何启发单金字塔与无态 Core | [五、跨层记忆共享与长上下文注意力](#五跨层记忆共享与长上下文注意力lastkv--lckv--yoco--cla--ssmax) | [`nn/slot_pyramid.py`](../src/loop_omni/nn/slot_pyramid.py) · [v0.4.0 封板](experiments/04-loop-omni-v0.4.0/v0.4.0-500m-geo-single-pyramid-seal.md) |
| `v0.5.0` 为何选块对角子 Birkhoff `mHC` 而否决 `Loop-AttnRes` | [六、多流残差与流形约束超连接](#六多流残差与流形约束超连接mhc) | [roadmap-v0.5.0-and-rl.md](roadmap-v0.5.0-and-rl.md) |
| `H-Net / BLT` 动态分块与 Looped Transformers 的因果排雷边界 | [七、动态分块与自适应循环深度](#七动态分块与自适应循环深度h-net--blt--dynamic-chunking) | [roadmap-v0.5.0-and-rl.md](roadmap-v0.5.0-and-rl.md) · [Phase 0 报告](experiments/04-loop-omni-v0.4.0/v0.4.0-phase0-ste-residual-and-kernels.md) |
| Phase 3A 离线睡眠与 `Titans / TTT` 测试时训练的根本区别 | [八、测试时学习与离线睡眠巩固](#八测试时学习与离线睡眠巩固titans--ttt--clairaut-jvp) | [`nn/sleep.py`](../src/loop_omni/nn/sleep.py) · [Phase 3A 报告](experiments/04-loop-omni-v0.4.0/v0.4.0-phase3a-sleep-teacher-jvp.md) |
| Nemotron Cascade / RLVR / SAPO / Dr.GRPO 哪些仅是前瞻未实测 | [九、后级联可验证强化学习](#九后级联可验证强化学习nemotron-cascade--rlvr--sapo) | [roadmap-v0.5.0-and-rl.md](roadmap-v0.5.0-and-rl.md) |
| `nanochat / modded-nanogpt / torchtitan / fla` 开源基座参考边界 | [十、开源工程参考核验表](#十开源工程参考核验表) | [`../archived/model-training.md`](../archived/model-training.md) |

---

## 来源层次与核验纪律

本项目严格区分四类外部参考状态，**严禁将外部论文在特定模型/特定数据集上的结论跨边界冒充本仓实证**：

1. **已源码核验并经本机/云端实测验证**：在本仓库独立实现、通过单元数值对拍，并在 [`docs/evidence/`](evidence/README.md) 留有冻结 JSON 实证结果的机制（如正版 `KDA+` 修复、真 5 步 Polar Express `NorMuon`、`SuperBPE-64k`、`DynPKM`、`SSMax`、`2D Axial RoPE`）。
2. **受思想启发但经红队证伪后结构性重构**：吸收其核心问题意识，但在本仓数学分析或受控消融中发现直接照搬存在泄漏、塌缩、串行瓶颈或显存/带宽劣势，因此改为原创变体的机制（如从 `YOCO/CLA` 演化为单金字塔 + 无态宽流 Core、从 `BLT/H-Net` 改写为 `BoundaryScanner + Inclusive-Close` FP64 归一化前缀分桶、从 `Titans/TTT` 分流为离线 Phase 3A 蝶形双翼 + 证伪手工惊奇度先验）。
3. **已完成数学/Python 仿真核验、待 50M 四臂真机实测**：已完成解析证明与数值稳定性实算，但尚未在完整预训练上跑完消融签收的 `v0.5.0` 设计项（如块对角子 Birkhoff `SubBirkhoffMHC`、`BoundaryScanner` 脱钩凸 MSE 条件熵、`WidthGate`）。
4. **仅限远期前瞻备忘（仓内 0 次真机运行）**：明确设高规模门槛的远期后训练路线（如 `Nemotron Cascade` 式后级联 RLVR、`RLTT-SAPO / Dr.GRPO / CISPO`、`O-Backtrack`），仅登记接口与设计边界，**不作为当前已验证能力宣称**。

---

## 一、线性注意力与 Delta-Rule（Kimi Linear `KDA+` / WY）

| 参考文献 | 核验状态 | 本仓已核验并采纳项 | 未直接照搬项与原因 |
| :--- | :---: | :--- | :--- |
| **Kimi Linear (`KDA`, `arXiv:2510.26692`)** 与 Gated DeltaNet / Chunkwise WY 分块递推 | **实测已验** | ① 正版数据依赖细粒度对数衰减 $-\exp(a_{\log,h})\operatorname{softplus}((W_{a2}W_{a1}\mathbf{x}_t)_{h,i} + a_{\text{bias},h,i})$（**无中间 `SiLU`**，彻底打破旧版 `logsigmoid` 的 `103` 词半衰期硬顶）；② 耦合单一写入率 $\beta \in (0, 1)$ 守恒 Delta-Rule 不动点 $(1-\beta)\hat{v} + \beta v = v$；③ 块宽 `64` 的 FP32 下三角 WY 并行求逆 + `k=4` 因果 `DWConv` + post-conv L2-norm + 低秩输出门。 | ① 未直接照搬 `flash-linear-attention` (`fla`) 的 Triton 实现，因本仓硬要求 Windows + Linux 零 `triton` 外依与 `sm_89 / sm_120` 全核 `0 B` spill，故全自写 NVRTC `.cubin` 内核 [`kernels/kda_plus.py`](../src/loop_omni/kernels/kda_plus.py)；② 针对本仓自适应循环与多模态需求，原创扩展了 $\Delta t_{\text{phys}}$ 物理时间衰减、$\Delta n_{\text{extra}} = \max(\Delta n_{\text{skip}}-1, 0)$ 连续词零扣血、$c_t = 0$ 幽灵探针态不变性与直算 `rhs = β_w v - β_e v_init`（实证见 [`kda_fixed_summary.json`](evidence/v040-efficiency-wave1-wave2/kda_fixed_summary.json)，`COMBO_w2` 从 `1.7583` 续降至 `1.7489`）。 |

---

## 二、优化器正交化与缩放定律（Polar Express / Muon / CWD）

| 参考文献 | 核验状态 | 本仓已核验并采纳项 | 未直接照搬项与原因 |
| :--- | :---: | :--- | :--- |
| **Muon** (Keller Jordan et al.)、**Polar Express** (Amsel et al.)、**NorMuon**、**Cautious Weight Decay (CWD)**、**MuonClip (QK-Clip)** 与 **CompleteP / μP** | **实测已验** | ① [`optim/normuon.py`](../src/loop_omni/optim/normuon.py) 实装 Amsel et al. 真 5 步 minimax 五阶 Polar Express 系数表（前 4 步带 `1.01` 谱安全余量，第 5 步精确收口，`baddbmm` 合并乘加与转置等价合桶）；② NorMuon 行方差自适应再归一（保 Frobenius 范数）+ 同号才衰减 CWD + NVRTC 融合动量/CWD 双核；③ `idle_speed_bench` 实证 `A1_polar_only` 比旧版更快（`1.0168×`）；④ Phase 3A 睡眠增量采用精确 `1 / fan_in` μP 步长。 | ① 彻底否决常见开源脚本按 `min(shape) < 16` 划分 Muon/AdamW 的脆弱规则（会把小模型 `film_net / w_beta / sleep_w_teach` 漏进 Muon 引爆首步正交跳变），改由 [`optim/param_groups.py`](../src/loop_omni/optim/param_groups.py) 实施 **6 组声明式 `OptimPolicy` 路径白/黑名单硬断言**；② 实测证伪盲目叠加激进优化器改动的 `A1a_opt`（[`wave1_summary.json`](evidence/v040-efficiency-wave1-wave2/wave1_summary.json) 退化至 `1.9797` vs 基线 `1.8803`）；③ `MuonClip` 仅对旧代 MLA 留接口且 `tau=0` 热路径短路零 $O(T^2)$ 物化，`v0.4.0` 全主干去 MLA 后改靠 `QK-Norm + AnchorRMSNorm` 守稳。 |

---

## 三、分词器与字节归一化评测（SuperBPE）

| 参考文献 | 核验状态 | 本仓已核验并采纳项 | 未直接照搬项与原因 |
| :--- | :---: | :--- | :--- |
| **SuperBPE**（两阶段跨空白超词元合并）与 GPT-2 / tiktoken Byte-level BPE | **实测已验** | ① [`src/bpe.py`](../src/bpe.py) 与 MSVC C++17 加速 [`src/_bpe_native.cpp`](../src/_bpe_native.cpp) 自零实现两阶段 SuperBPE：Stage-1 词内常规合并 + Stage-2 放开空白边界合并常见短语，训练出 `SuperBPE-64k`（`65,536` 槽，末 `256` 槽预留多模态与控制原语）；② 强制单数字独立切分保障算术与代码对齐；③ 采用严格 UTF-8 字节归一化 `val_bpb` 保证跨词表公平可比。 | ① 未直接搬用外部商用/开源固定词表（如 Qwen/Llama tokenizer），以掌控中英代码数学均衡配比、防词表指纹漂移及原生 256 控制槽映射；② 严格遵守词表指纹不可变铁律，不在已冻结 `tokenizer.json` 内篡改控制符字符串（新控制槽按逻辑别名映射既有 `<|ctrl_*|>` 槽）。 |

---

## 四、离散产品键记忆与细粒度 MoE（`DynPKM` / PKM / DeepSeekMoE）

| 参考文献 | 核验状态 | 本仓已核验并采纳项 | 未直接照搬项与原因 |
| :--- | :---: | :--- | :--- |
| **Product Key Memory (PKM)** (Lample et al., 2019)、**PEER** (He, 2024) 与 **DeepSeekMoE / Auxiliary-Loss-Free Load Balancing** (DeepSeek-AI) | **实测已验** | ① 吸收 PKM 两级笛卡尔积网格检索与稀疏值表扩容思路，建成全网共享双点挂载 `DynPKM`（`2 × 192² = 36,864` 槽，[`nn/pkm.py`](../src/loop_omni/nn/pkm.py) + 14 核 0-spill [`kernels/pkm.py`](../src/loop_omni/kernels/pkm.py)），在 50M 1.5B `zero_DynPKM` 因果关断消融中实锤贡献 `-0.0155 / -0.0163 / -0.0169 bpb`；② 吸收 DeepSeekMoE 的宽共享专家 + 细粒度窄路由专家（`1×1536 + 64×256 Top-4`）与无辅助损失偏置负载均衡思想（[`nn/moe.py`](../src/loop_omni/nn/moe.py)）。 | ① **未照搬经典 PKM 静态查询与 Softmax 路由**：新增按挂载阶段（`prelude / core`）隔离的因果 EMA 查询去中心化破除高维锥塌缩、两级平滑 `tanh` 无辅损均衡偏置、独立 `5× lr` `adamw_mem_table` 优化器组，并将 `AnchorRMSNorm` 严置于标量读门 $g_{\text{pkm}}$ 之内防尺度不变性抵消；② **未照搬 PEER 百万单神经元极限细碎化**：受限于 GPU HBM 合并访存与 4060 Ti L2 容量，锁定 `val_dim = 512, topk = 8`；③ Core MoE 启用 `unnorm_gate = True` 非归一化 sigmoid 门控，并实证否决了脆弱的 `3-Phase MoE`。 |

---

## 五、跨层记忆共享与长上下文注意力（LastKV / LCKV / YOCO / CLA / SSMax）

| 参考文献 | 核验状态 | 本仓已核验并采纳项 | 未直接照搬项与原因 |
| :--- | :---: | :--- | :--- |
| **YOCO** (Sun et al., 2024)、**CLA (Cross-Layer Attention)** (Brandon et al., 2024)、**LCKV / LastKV** (Wu & Tu / 跨层末层键值复用) | **启发重构** | 深刻吸收 YOCO / CLA“前段一次性编码构造全局 KV 记忆、后段多层只读复用”的显存-带宽分离思想：① `v0.4.0` 封板删去冗余 Coda `L6 SlotMHA`，收口为 **`3+4+1` 单金字塔**（`Prelude` 单次写出 `e_anchor`，`Core` 全部 $R$ 圈重复只读复用唯一 `L3` 金字塔，使 10M 情景显存再砍半）；② `v0.5.0` 更进一步把全部跨时态记忆写入收口至 `Prelude 4L`，将 `Core 4L` 彻底解放为无跨时态只读宽流引擎。 | ① **坚决否决 Chunk-LastKV 串行写回**：用深层 Core 末态回写前序块供下块读取，会在训练期引入 $O(T/\bar{K})$ 块间串行依赖（$T = 32\text{k}$ 退化为 8,000 步串行），彻底摧毁并行训练效率；② **否决盲目替换所有层 KV**：`v0.5.0` 保留专门的 **Post-Core Oracle 探针策略**先低成本量化“仅 Prelude 写入 vs Core 后写回”上限差，避免在缺乏证据时牺牲并行性。 |
| **NSA / MoBA**、**SSMax** (Nakanishi, 2025)、**NoPE** 与 **2D Axial RoPE / MRoPE** | **实测已验** | ① `SSMax` 抗超长上下文注意力熵稀释；② 主干 `SlotMHA` 全程 NoPE 避开压缩槽均值相位抵消；③ 视觉前端单帧双向 `2D Axial RoPE` 适配任意长宽比。 | ① 未照搬固定块 `MoBA / NSA` 压缩，改用零参局域步进方差在线几何凝聚 + 单标量 `page_disp` `GaussMax` + 精确 `VOI`（避免学习型记忆门控 `1/8` 死头塌缩与 64D AABB 肥页劫持）；② `SSMax` 严锁纯因果原词计数 $\ln N_{\text{vis}}(t)$ 而非易随预算漂移的槽计数；③ 视觉 `2D Axial RoPE` 将文本 `base = 10000` 改写为视觉专用 **`base = 100.0`** 救活全部 16 组频段，且剥离主干滑窗层。 |

---

## 六、多流残差与流形约束超连接（`mHC`）

| 参考文献 | 核验状态 | 本仓已核验并采纳项 | 未直接照搬项与原因 |
| :--- | :---: | :--- | :--- |
| **`mHC` (Manifold-Constrained Hyper-Connections)**（基于 Sinkhorn-Knopp 将残差流混合阵投影至 Birkhoff 双随机多面体 $\mathcal{B}_M$）、原始 **Hyper-Connections (HC)** 与 **AttnRes / Loop-AttnRes** | **数学仿真已验 / 待 50M 实测** | 在 `v0.5.0` 宽流 `Core`（$M_b \in [1, 8]$ 条概念流残差轨道）中采用流形约束双随机混合残差思想，进一步推广为支持动态宽度的**块对角子 Birkhoff 投影 `SubBirkhoffMHC`**（共享 $A_\ell \in \mathbb{R}^{8 \times 8}$，每子层 1 次预计算 `[8, 8, 8]` 12 步 Sinkhorn-Knopp 表 $P^{(m)} \in \mathcal{B}_m \oplus I_{8-m}$；Python 实算全 $m \in [1, 8]$ 非激活泄漏 `0.0`、$m = 1$ 精确恒等 `1.0`、强扰动 $\sigma_{\max} \le 1.0010$，详见 [roadmap-v0.5.0-and-rl.md §3.2](roadmap-v0.5.0-and-rl.md)）。 | ① **否决无约束 Hyper-Connections (HC)**：无谱范数约束的宽流混合矩阵在深循环 $R \to 8 / 16$ 下连乘极易触发指数爆炸或梯度消失；② **否决 `Loop-AttnRes`**：跨深度轴注意力残差会产生随循环圈数线性增长的深度 KV 缓存，破坏循环核 $O(M)$ 常量状态优势；③ **未照搬固定宽 $M$ 的原始 `mHC`**：针对 `v0.5.0` 动态 $M_b$ 原创块对角子 Birkhoff 查找表，避免按块反复跑 Sinkhorn 循环并物理隔离非激活零槽。 |

---

## 七、动态分块与自适应循环深度（`H-Net` / `BLT` / Dynamic Chunking）

| 参考文献 | 核验状态 | 本仓已核验并采纳项 | 未直接照搬项与原因 |
| :--- | :---: | :--- | :--- |
| **`BLT` (Byte Latent Transformer)** (Meta, 2024)、**`H-Net`** (Dynamic Chunking for Hierarchical Models, 2025) 与边界感知层次语言建模 | **启发重构 / 待 50M 实测** | 吸收“按局域信息熵与表征跳变动态分配压缩块跨度 $K_b$，把算力从低熵冗余段转移至高熵难点词”的变长块思想，形成 `v0.5.0` 对称 `TokenPacker 1L → Stateless Wide Core 4L → Micro-Coda 2L` 架构（[roadmap-v0.5.0-and-rl.md §2](roadmap-v0.5.0-and-rl.md)）。 | ① **坚决否决 `BLT` 独立 `100M` 级辅助字节熵模型**：成本过高且难端到端协同，改用仅 `37.5K` 参（8.3B W4 `0.15 MB`）共享微型因果 `BoundaryScanner`，以脱钩凸 MSE 拟合 `Micro-Coda` 词损失直逼贝叶斯条件熵 $H(x_{t+1} \mid x_{\le t})$；② **坚决枪毙回溯型 `Exclusive-Open` 切块**：红队定理证明看到 $x_{e_b+1}$ 突变再闭合 $e_b$ 必然向预测 $x_{e_b+1}$ 泄露未来边界信息且流式不可执行，改用严格因果 **`Inclusive-Close` + FP64 归一化前缀分桶积分器**（零离散边界 STE、零序列循环、训推 100% 逐位等价）；③ **保留 `SuperBPE-64k` 而非退回纯字节流**：避免纯字节将上下文长度暴涨 `4×`，把动态 $K$ 直接构建在超词元之上叠加红利。 |
| **Universal Transformers / ACT** (Graves, 2016) 与 **Looped Transformers / Depth-Recurrent LMs** | **实测已验并大幅重构** | 吸收权重共享深度循环（`Core`）与推理期自适应分配思考深度的范式（已在 `v0.1–v0.4.0` 全线验证 `R = 1 → 4` 真实降损与 `R = 1..24` 稳态外推）。 | ① **否决 ACT 连续加权求和停机与 `c_r = 2p - 1` 步长耦合**：实证该耦合在推理调预算时推飞隐态流形，全面改为前向严格二元 `{0, 1}` 纯 Pre-Norm 残差；② **否决单侧朴素 STE**：实证其因 $f'(1) \approx 0$ 盲区必把深度打塌归零，原创 **对称梯形探针 STE（$\varepsilon = 0.05$）+ Horvitz-Thompson 生存权**；③ **否决步索引 $\phi(r)$ 注入与双积分 PI**：保持时间齐次性并改用 `tanh` 外有界线性 $w_{\text{depth}}$ + 一阶牛顿 + 包络 KKT。 |

---

## 八、测试时学习与离线睡眠巩固（`Titans` / `TTT` / Clairaut-JVP）

| 参考文献 | 核验状态 | 本仓已核验并采纳项 | 未直接照搬项与原因 |
| :--- | :---: | :--- | :--- |
| **`Titans`** (Behrouz et al., 2024)、**Test-Time Training (`TTT`)** (Sun et al., 2024)、**Fast Weights**、**MAML** 与微积分 **Clairaut 混合偏导交换定理** | **实测已验并关键证伪** | ① 吸收“将长程情景记忆与持久神经权重更新分担给不同时间尺度机制”的核心洞察；② 以在线快记忆（`KDA+` 矩阵态 + 三级全几何 `SlotMHA`）服务清醒日间上下文，以 **Phase 3A 离线睡眠教师**（[`nn/sleep.py`](../src/loop_omni/nn/sleep.py)）通过 6 功能组 `>=2D` 矩阵增量 $\delta$ 与冻结掩码隐态 **Clairaut-Swap JVP** 元反向完成跨章持久巩固（RTX 4060 Ti 4 项零漏题实测签收，详见 [Phase 3A 报告](experiments/04-loop-omni-v0.4.0/v0.4.0-phase3a-sleep-teacher-jvp.md)）。 | ① **未照搬 `Titans / TTT` 清醒期逐词在线梯度改权**：在线反传改权会拖垮端侧 `batch = 1` 解码延迟并容易震荡 1D 温度/Norm 标量，本仓将持久改权严格隔离在离线睡眠期（清醒期 `0 FLOPs` 开销），并永久禁止触碰 1D 标量/卷积与 `LoopGate`；② **受控实测直接证伪 `Titans` 式手工惊奇度先验**：冻结证据 [`sleep_prior_result.json`](evidence/v040-efficiency-wave1-wave2/sleep_prior_result.json) 显示，无手工启发式的 `S0_random_sleep`（净分 `+0.01886 nats`）以 **`21.2×`** 碾压手工惊奇度先验 `S1_handwritten_surprise`（`+0.00089 nats`），彻底放弃任何手工写死惊奇门控规则；③ 未采用展开二阶图 MAML（OOM 爆炸），改用 2 遍原位 FP32 冻结掩码隐态 Clairaut-JVP 实现 $O(BTd)$ 恒定显存元反向。 |

---

## 九、后级联可验证强化学习（`Nemotron Cascade` / `RLVR` / `SAPO`）

| 参考文献 | 核验状态 | 本仓拟吸收的设计机制 | 诚实未验证边界与未直接照搬原因 |
| :--- | :---: | :--- | :--- |
| **`Nemotron` / Cascade 多阶段后训练**、**DeepSeek-R1 (`RLVR / GRPO`)**、**`Dr.GRPO`**、**`CISPO`**、**`SAPO`**（Qwen 平滑非对称策略门控） | **仅前瞻设计（仓内 0 次真机运行）** | ① 纯客观可验证环境奖励（代码单测、数学符号验证、视音定位、1M 证据核验），拒绝教师蒸馏刷榜；② 分阶段级联解耦课程（`PT-0/1` 轻量格式与工具 SFT 守熵地板 $\ge 0.35\text{ nats}$ → `PT-3a` 冻门控先冲纯正确率 → `PT-3b` 解锁多门控联合策略梯度）；③ 吸收 `SAPO` 非对称软门控（$\tau_{\text{pos}} = 1.0 < \tau_{\text{neg}} = 1.05$）、`Dr.GRPO` 去除组标准差 $\sigma$ 长度偏置、`CISPO` 保护高熵分叉词梯度以及“仅正解组内相对信息密度奖励”（绝不对错题扣长度分）。 | ① **诚实声明**：截至 `v0.4.0` 封板，仓库全部已完训模型（`50M–200M`）均未跨过复杂推理 `Pass@K > 0` 能力墙，**本仓尚未运行任何一轮 RLVR 训练**，严禁把本节任何算法写成已验证结果；② **否决在预训练期塞入 RPT / 裸 GRPO 跑 MoE-Loop**：预训练期 RL 算力税高达 `55×–546×`，且裸 GRPO 叠加离散循环与 MoE 易发生轨迹偏移与长度作弊，故全部后置至 `1B–3B+` 并配合 `R3-Full` 轨迹回放与 [roadmap-v0.5.0-and-rl.md §六](roadmap-v0.5.0-and-rl.md) 单因子门禁验证。 |

---

## 十、开源工程参考核验表

下表完整承接 [`../archived/model-training.md`](../archived/model-training.md) 登记的四大开源基座参考，并按当前 `src/loop_omni/` 公共库重构后的实况标明每项的核验与自研边界（本机曾查阅的本地副本路径不作为仓库可移植入口）：

| 开源项目 | 官方仓库位置 | 本仓已核验并借鉴的工程思想 | 本仓自研重写与未直接照搬原因 |
| :--- | :--- | :--- | :--- |
| **`nanochat`** (Andrej Karpathy) | `github.com/karpathy/nanochat` | 极简清晰的单仓基线结构、`GPT`（无参 RMSNorm / QK-Norm / RoPE / $\text{ReLU}^2$ MLP）、`bpb` 字节归一化评估口径与独立 `EVAL_BATCH_ROWS` 解耦思路（落地于 [`models/gpt.py`](../src/loop_omni/models/gpt.py) 与 [`probes/val_bpb.py`](../src/loop_omni/probes/val_bpb.py)）。 | 主干循环、多模态、三级金字塔、睡眠引擎、自定义 BPE/SuperBPE 与完整看板控制台均为本仓从零自写；未使用 `torch.compile` 依赖的外部模板，改用显式精控 `COMPUTE_DTYPE` 与零外依 NVRTC。 |
| **`modded-nanogpt`** (Keller Jordan et al.) | `github.com/KellerJordan/modded-nanogpt` | Muon / Polar Express 正交化系数、Cautious Weight Decay、WSD 调度与分桶批量矩阵加速灵感（落地于 [`optim/normuon.py`](../src/loop_omni/optim/normuon.py) 与 [`optim/schedule.py`](../src/loop_omni/optim/schedule.py)）。 | 未照搬面向单任务极限 speedrun 的硬编码架构/静态序列长度假设（如固定 FineWeb 长度、硬写参数切片索引），改用严格 `OptimPolicy` 白/黑名单与跨代通用 `MODEL_REGISTRY` / `TrainHooks`。 |
| **`torchtitan`** (Meta PyTorch) | `github.com/pytorch/torchtitan` | 声明式三层配置、分层检查点续训校验、分布式 DDP 梯度通信压缩与低精度 FP8 动态缩放对照验证方法（[`src/fp8.py`](../src/fp8.py)、[`engine/dist.py`](../src/loop_omni/engine/dist.py)、[`engine/checkpoint.py`](../src/loop_omni/engine/checkpoint.py)）。 | 未引入重型多维分布式并行框架依赖（当前聚焦单机 RTX 4060 Ti 与 1–8 卡 RTX 5090 DDP 高迭代敏捷研发）；实测 `d4-100m-fp8`（慢 `30.9%`）与 `v0.3.0` FP8（慢 `3.66×`）均在小中规模呈负收益，故默认锁定纯 BF16 显式计算。 |
| **`flash-linear-attention` (`fla`)** | `github.com/fla-org/flash-linear-attention` | 核验线性注意力 / DeltaNet / KDA 分块 WY 递推与因果卷积的算法参考形态与边界条件。 | **零运行时导入 `fla` / `triton`**：Windows 原生 Triton 生态与 `sm_120` 早期兼容性风险高且难以逐核锁死 `0 B` local spill，故全部 5 个现役 CUDA 内核模块（`260` 变体）均以纯标准库 `ctypes` + NVRTC `.cubin` 自研实装于 [`src/loop_omni/kernels/`](../src/loop_omni/kernels/__init__.py)。 |

---

## 十一、如何使用本参考边界

1. 任何新增论文机制进入 `src/loop_omni/` 前，须在本页登记其原始出处、本仓精确修改点与对应的单因子消融设计；
2. 不得在实验报告或设计文档中以“参考了某 SOTA 论文”代替本仓受控对照与冻结 JSON 证据（例如引用 `Titans` 绝不代表惊奇度先验在本仓成立——恰恰相反，本仓实测已证伪手工惊奇度先验）；
3. 尚未在本仓实测的远期方向（如 §九 RLVR 与 §六/§七 `v0.5.0` 未实训项）在获冻结证据支撑前，须始终标注为“前瞻设计 / 待实测证伪”。
