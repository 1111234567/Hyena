# model-training

从零自写的全原生多模态 LLM 训练平台（PyTorch + 零外依 NVRTC CUDA C++ 内核 + 纯 Python 零 `torch` 控制台）——参考开源实现，主体自写。Loop-Omni 模型版本标签统一采用 `0.x.x`（当前主线 **`v0.4.0` 已正式封板**，演进面向 `v0.5.0`；训练平台版本由 `pyproject.toml` 独立维护）。

## 状态与实证总表

已完成 `d12-10b` 基线 GPT、`50M v0.1.0–v0.2.1` 探针、`200M v0.3.0` 全原生多模态 **20B 完训收官**，并已完成 **`Loop-Omni v0.4.0`** 全栈架构（正版 Kimi Linear `KDA+` + `A0_stat`/`A0_copy` 冷启动先验 + 真 5 步 Polar Express + **`3+4+1` 单金字塔全几何三级记忆〔`7 KDA+ : 1 SlotMHA`，L1/L2 零参局域相邻步进方差在线几何凝聚 + 单标量 `page_disp` `GaussMax` 选页 + 精确 `VOI` 冷回查，10M 情景显存/内存再砍半〕与全网唯一学习型标量 `LoopGate`〔保留 `R ∈ [0, 8]`，严格拆分 `r=0/r>=1` EMA 球面标准化 + 可学 `α_loop` 初值 `0.35` + `tanh` 外有界非正线性深度斜率 `w_depth` 与独立有界 `b_r0` + 一阶牛顿 `b_ctrl_loop=+1.6` + 包络 KKT 影子价〕** + Tier-1 `32k/64k` 整本长书不断梯混训 + `sm_89`/`sm_120` 全核 `0B` spill + 原生 `1–8` 卡 `torchrun` DDP 消融引擎 + **Phase 3A 6 功能组全网睡眠教师与零 OOM 隐态 Clairaut-JVP 引擎** + 27 桶长书多模态 & 整本跨章睡眠语料管线）及 **RTX 5090 500M 九臂消融终版验收（`tier1_32k_p341_v2`，`8137e36`，西北 B `A70机` `2×5090 DDP` `1.84 h` / `¥11.6`）**，**`v0.4.0` 正式封板**并实锤面向 `v0.5.0` 的双根因物理洞察：

| 阶段 / 模型 | 参数量（清醒 / 总参） | 训练预算 / 步数 | 耗时 / 硬件 | 验证集 `val_bpb` | 核心实证结论 |
|---|---|---|---|---|---|
| `d12-10b` (基线 GPT) | 135M | 10.0B / 305,176 步 | 158.70h / 1×4060 Ti | `0.9843` (32k BPE 新闻) | 基座长训验收完结 |
| `Loop-Omni 50M v0.1.0–v0.2.0` | 51.5M (34.7M 非词表) | 0.21B / 6,400 步 | 3.24h / 1×4060 Ti | `1.3334` / `1.3489` | Arm 7b 极简纯核外推稳 74×；定位正交膨胀与浅层怠速 |
| `Loop-Omni 50M v0.2.1 @ 1.5B` | 47.89M (31.11M 非词表) | 1.507B / 46,000 步 | 18.71h / 1×4060 Ti | `1.2071` (旧50M) / `1.2278` (1.5B) | `R1→4 = +0.0302`；`DynPKM` 消融实锤 `+0.0169 bpb`；50M 收官 |
| **`Loop-Omni 200M v0.3.0 @ 20B`** | **198.98M (~36M 激活)** | **20.0B / 40,690 步** | **18.33h / 5×RTX 5090** | **`0.8921` (全模态)** | **纯 BF16 + 原生三模态完训；`R1→4` 降 `-0.29 bpb`；定位耦合步长与滑窗拐杖** |
| **`Loop-Omni 200M v0.4.0`（正式封板）** | **`211,830,213` (`211.83M` = 清醒 `200.01M` + 睡眠双翼 `11.82M`)** | **RTX 5090 500M 九臂消融（终版 `p341_v2` `8137e36` 2×5090 DDP 封板验收）+ Phase 0/3A 实证就绪** | **2×RTX 5090 `1.84h` (`6,633s`, 约 `¥11.6`, `17.998 GiB`) / 1–8 卡 DDP** | **`ctrl_4k`: `1.2293` (64k `1.3307`)<br>`tier1_32k_fixed_l2`: `1.2609` (64k `1.1778`)<br>`tier1_32k_geo_v4`: `1.2772` (64k `1.1970`)<br>`tier1_32k_p341`: `1.2759` (64k `1.1874`)<br>`tier1_32k_p341_v2`: `1.2749` (64k `1.1841`, `0k..1k=1.3026` 全9臂第一)** | **`tier1_32k_p341_v2` (`8137e36`, 西北 B `A70机` `2×5090 DDP` `1.84h` 全场最快、`17.998 GiB` 较 `p341` 降 `2.02G` 追平 `fixed_l2`、`DONE_RC=0`) 正式封板**：`val_bpb=1.2749`（step 400 `1.6595` 赢 `fixed_l2 -0.0325`）、未见 64k **`1.1841`**（全几何/自适应 L2 最佳，`0k..1k=1.3026` 刷新全 9 臂第一、`32k..64k=1.1710`）、`L2 GaussMax` `8/8` 头均衡（`0.1273/0.2500`, `aps=16.67`, `rec@4=0.2626/rec@8=0.4205`, **`tightness_gap=4.253` 全 9 臂最低**）、全 `1,913` 步 `sat≡0.0000`、`b_ctrl_loop=+1.41`、`w_depth=-1.00`、`b_r0=+1.63`、`α_loop=1.072`、4D Pareto `4/4` 严格单调；实锤步 `320..1040` `V=1.00` → 后半程主动推高 `b_r0`（`V=1.99/A=2.11`）揭示的双根因（逐词 NTP + `R=0` 4L 过浅；Core `L4–L6 KDA+` 令写记忆与思考耦合）直指 `v0.5.0`；Phase 3A 反事实 `40.6%` vs 基线 `0.0%` |

### `Loop-Omni v0.4.0` 核心架构与近期进展（[`docs/loop_omni_v0.4.0_spec.md`](docs/loop_omni_v0.4.0_spec.md)）

- **纯残差自适应循环 + 正版 KDA+ + `3+4+1` 单金字塔全几何记忆（[`src/loop_omni_v4.py`](src/loop_omni_v4.py)、[`src/init_priors.py`](src/init_priors.py)、[`src/optim.py`](src/optim.py)）**：
  - 精确总唯一参数 **`211,830,213`**（`211.83M`：非嵌入 `178.28M` + 绑定词表 `33.55M`；其中清醒路径 `200,013,751` / `200.01M`，睡眠双翼 `11,816,462` / `11.82M`，清醒期零睡眠 FLOPs）。
  - **`3+4+1` 单金字塔先查后想骨干**：`7 KDA+`（`L0–L2` Prelude、`L4–L6` Core、`L7` 1L 纯读出 Coda）+ `1` 套唯一三级 `SlotMHA`（`L3`, `core[0]`）+ `DynPKM` 前置（`L1后 / L3后`），零独立滑窗、`anchor_orth_decay=0.0` 纯残差、对称梯形探针 STE；单金字塔使 `10M` 情景工作记忆再砍半（`L2 VRAM 164.5 / 88.2 MiB`、`L1 RAM 2.50 / 1.30 GiB`），单金字塔带宽目标 `T_bw = T_comp · T_fetch · slots_per_fetch_ref = 25.5`；
  - **正版 Kimi Linear `KDA+`（`b5d413f`）**：无跨度上限 Mamba2/KDA 衰减门控、连续词零额外扣血 `dn_extra`、耦合 `β ∈ (0,1)` 保恒等不动点及 `c_t=0` 幽灵探针词完全状态不变性；
  - **冷启动先验与优化器（`9dffa8b`）**：内置 `A0_stat` 词频先验与 `A0_copy` 抄写先验（`L2/L7:h0` KDA+ 归纳头、`L0:h1 → L3:h1` SlotMHA 归纳链）及 `NorMuon` 真 5 步 Polar Express 正交化；
  - **步进方差单金字塔几何记忆与拆分 `r=0/r>=1` 学习型 `LoopGate`（本轮基于 `tier1_32k_geo_v4` 实证重构）**：
    - **0 学习型记忆门控参、0 记忆 STE、0 PI**：① **L1 冷存**：同段相邻词步进方差 `k_var_ema`（`σ_{k,h}`）归一化在线几何凝聚封槽（`||k_t - k̄_open||_2 / σ_{k,h} > τ_cold`，`τ_cold` 初值 `1.0`，保留平滑 `w_eff = σ(w_w(x_norm))`，快慢 8 头自动均衡全活）；② **L2 热存 + `GaussMax`**：同头相邻闭合槽步进方差 `slot_var_ema`（`σ_{slot,h}`）归一化在线几何凝聚切页（`||k_s - k̄_page||_2 / σ_{slot,h} > τ_hot`，`τ_hot` 初值 `1.0`，`c ∈ [4, 32]`，`l2_page_min_slots=4`，单标量 `page_disp (σ_p)` 配合 `GaussMax` 选页）；③ **冷→热带宽 `VOI`**：精确信息价值 `VOI = logsumexp(lgt_needle) - lse_hot > τ_bw`（零探索浪涌，按需跳过冷核）。三轴各以 1 个不乘 `lr_mult` 的全网标量一阶稳控，推理期零训练直接单调响应 `(β_cold, β_hot, β_bw)`！
    - **全网唯一学习型标量门控 `LoopGate`（保留 `R ∈ [0, 8]`）**：严格拆分 `r=0`（仅 `h` + `loop_z0` EMA + `tanh` 外独立有界截距 `b_r0 ∈ (-2, +2)`）与 `r>=1`（`[h, dh, rel_dh]` + `loop_dh/rel/zr` EMA + `tanh` 外有界非正线性深度斜率 `w_depth ∈ (-1.2, 0)`）因果球面标准化 + 可学正标量 `α_loop = softplus(raw_alpha_loop)`（初值 `0.35`，归入 `adamw_nodcy`）+ `w_meta=[0.0, 0.3, 0.65]` + `tanh` 外一阶牛顿阈值 `b_ctrl_loop`（初值 `+1.6`，移出 AdamW 且不乘 `lr_mult`）+ 包络 KKT 影子价 `λ_loop` + `w_beta_loop`，彻底根除开局 U 型双峰与深度偏置漂移锁死 `R=0/R>=4` 的耦合病灶。
- **Tier-1 `32k/64k` 整本长书不断梯混训与 RTX 5090 500M 九臂消融封板总结（[`scripts/run_v040_cloud_ablation.py`](scripts/run_v040_cloud_ablation.py)）**：
  - 多路去相关流（`multi_lane_batch`）+ 原生零同步 `kda_carry_state`（兼容 5 档 `ckpt_mode`）+ 整本长书精确 BPTT 混训（`LongBookLaneStream` + `_LongShortTokenScheduler`，长书微批临时切 `long_ckpt_mode="all"`）+ `grid.x/y` 互换解除 `256k` 核上限 + 原生 `1–8` 卡 `torchrun` DDP。
  - **RTX 5090 500M 九臂消融实测（`step 1907`, `runs/v040_ablation_500m/`）**：`ctrl_4k`（4.03h, `val_bpb=1.2293`, 64k `1.3307`）vs `tier1_32k_fixed_l2`（4.19h, `val_bpb=1.2609`, 64k `1.1778`）vs `tier1_32k_geo_v4`（4.48h, `val_bpb=1.2772`, 64k `1.1970`, `rec@4=0.1930`）vs `tier1_32k_p341`（`b2ba910`, 2×5090 DDP `1.86h`, `val_bpb=1.2759`, 64k `1.1874`, `rec@4=0.2716 / rec@8=0.4386` 全 9 臂召回第一）vs **`tier1_32k_p341_v2`（★`v0.4.0` 封板终版：`8137e36`, 西北 B `A70机` `2×5090 DDP` `1.84h` / `6,633s` 全场最快、约 `¥11.6`, 峰值显存 `17.998 GiB`〔`alloc 16.423G`, 较 `p341` 降 `2.02G` 追平 `fixed_l2`〕, `DONE_RC=0`, `step_001907.pt` 留存西北 B AutoFS）**：`val_bpb=1.2749`（`step 400=1.6595` 赢 `fixed_l2 1.6920` `-0.0325`，终局优于 `p341 / v3 / geo_v4`）、未见 64k **`1.1841`**（全几何/自适应 L2 历史最佳，较 `p341 -0.0033`、较 `geo_v4 -0.0129`；**`0k..1k=1.3026` 刷新全 9 臂第一**，赢 `fixed_l2 -0.0121`；`32k..64k=1.1710`）、`L2 GaussMax` `8/8` 头全活均衡（`0.1273/0.2500`, `aps=16.67`, `rec@4=0.2626 / rec@8=0.4205`, **`tightness_gap=4.253` 全 9 臂最低**）、全 `1,913` 步 `sat ≡ 0.0000`、`b_ctrl_loop=+1.41`（较 `p341 +2.76` 大降）、`loop_w_depth=-1.00`、`loop_b_r0=+1.63`、`α_loop=1.072`、4D Pareto `4/4` 严格单调。
  - **`v0.4.0` 正式封板与向 `v0.5.0` 演进的物理洞察**：`p341_v2` 步 `320..1040` 视觉曾稳守 `1.00` 圈，后半程模型主动将 `b_r0` 推至 `+1.63`、令无 CE loss 的视觉/音频停在 `V=1.99 / A=2.11` 圈，实锤两条架构级根因：① 逐词 NTP 令无意义虚词扛起下一高熵词责任且 `R=0` 仅剩 4 层过浅；② Core 内 `L4–L6` 三层 `KDA+` 迫使视觉/音频与浅词必须进核写入 `KDA+` 态供下游读取（“写记忆”与“思考”耦合），直接催生 **`v0.5.0`**（`Prelude 4L` 独立写记忆 + 对称 `Packer/Micro-Coda` + 无跨时态宽流 Core）。
- **Phase 3A 6 功能组全网睡眠教师与零 OOM 隐态 Clairaut-JVP（[`src/sleep_v4.py`](src/sleep_v4.py)）**：
  - 全网 **`136` 张 `>=2D` 清醒矩阵（`196,543,488` / `196.54M` 参**：`routed_moe 24 / dyn_pkm 7 / mixers 72 / shared_ffn 24 / routers 8 / embed 1`）分 6 功能组按 `1/fan_in` μP 尺度不变更新（严剔 1D 标量/Norm/Conv 与 `LoopGate`〔含 `raw_alpha_loop`〕）；零初始化隐态残差教师头统一温度 `T=1.0`（step-0 `KL=0.00`）、分块 `C=512` 解析 Softmax + `uint16` 按需重算锚定池（211.83M / `V=65,536` `T=1024` 峰值仅 `5.18 GiB`）；零漏题反事实单次出现准确率达 **`40.6%`**（No-Sleep / 旧 L5-Only / Naive NTP 均为 `0.0%`），真实 65k BPE 长文档单晚净记忆增益 `+0.5019 nats`。支持 [`src/generate.py`](src/generate.py) `--sleep-delta` 可逆挂载与四维预算旋钮。
- **零外依 NVRTC 内核（`sm_89` + `sm_120` 全核 `0B` spill）与 1–8 卡 DDP 底座**：
  - [`src/kda_plus_v4_nvrtc.py`](src/kda_plus_v4_nvrtc.py) 与 [`src/slot_mha_v4_nvrtc.py`](src/slot_mha_v4_nvrtc.py) 通过 `c24e194`/`438c228` `__launch_bounds__` 优化达成 RTX 4060 Ti (`sm_89`) 与 RTX 5090 (`sm_120`) 双架构全核 **`0B` local spill**；支持 `1–8` 卡自由切换续训与三模态游标重分片（[`src/ddp_utils.py`](src/ddp_utils.py)、[`src/mm_dataloader.py`](src/mm_dataloader.py)）及 `--ckpt-mode deep3` / `kda` 等选择性激活重算。
- **全原生多模态 27 桶长书与 Phase 3A 跨章睡眠语料管线**：
  - [`src/corpus_prep.py`](src/corpus_prep.py)：抽离公共 Arrow Schema 预检、机械去污、自然边界切块、256 槽蓄水池与五道门禁审计库，彻底消除语料脚本互引；
  - [`scripts/prepare_v030_50b_corpus.py`](scripts/prepare_v030_50b_corpus.py)：`v2` 独立三模态紧凑分片、`--mix-profile v030`（20 桶）与 **`--mix-profile v040-books`**（27 桶：`58%` 文本含 `books` 占文本池 `18%` / `27%` 视觉 / `15%` 音频，支持 `--resume-text` 与五道门禁；现役 [`configs/loop-omni-200m-v0.4.0-20b.json`](configs/loop-omni-200m-v0.4.0-20b.json) 默认直指本机 `data/derived/loop-omni-v0.4.0-books-mm`）。
  - [`scripts/prepare_v040_sleep_books.py`](scripts/prepare_v040_sleep_books.py) + [`src/sleep_books.py`](src/sleep_books.py)：整本无截断 `uint16` 长书包（严格整书 `95/5` 切分零泄漏，支持 Tier-1 `LongBookLaneStream` 与 Phase 3A `SleepBookPairSampler`）；[`src/corpus_io.py`](src/corpus_io.py) 启用 `use_threads=False` + 8 MB 自适应 Parquet 批防 OOM。

## 平台架构与控制台速览

- **两层解耦设计**：**模型层**（现役 `src/loop_omni_v4.py` + 共用原语 `src/layers_common.py`、基线 GPT `src/model.py`，旧代 `v0.1–v0.3` 归档于 `src/legacy/`，`v0.4.0` 与睡眠引擎零导入 `src.legacy`）与**基座层**（配置三层推导零兜底、离线分词/多模态流、统一 NVRTC 运行时 `src/_nvrtc_runtime.py`、优化器/WSD 调度、检查点分域校验与续训延长、bpb 固定口径评估、控制台）通过统一模型契约解耦；训练权重统一 FP32 存储、前向内部转 BF16/FP8 计算，显式可见。
- **训练装配流程**：`config (意图→推导→快照)` → `common (设备/精度/种子)` → `experiment (run 目录 + job.json + stop.flag 控制面)` → `dataset / dataloader / mm_dataloader` → `model (build_model)` → `optim (AdamW / 6 组 NorMuon)` → `train (步进 / 探针 / 评估 / 检查点 / 采样)` → `exit 终态事件`。
- **训练控制台（[`src/dashboard.py`](src/dashboard.py) + `webui/`）**：
  - **纯 Python 零 `torch` 懒加载后端**：`_FileLRUCache(maxsize=6)` 精确缓存大 `metrics.jsonl` 与 gzip 响应；`list_configs` 仅暴露合法训练配置 JSON（顶层 dict 且含 `model`/`train`）；
  - **单写者零锁 per-客户端 SSE 推送（[`src/stream.py`](src/stream.py)）**：统一 gzip 编码管线（REST/SSE/NDJSON/静态全走帧级压缩）、断连按 `(client, last)` 缺口重发或 `rebuild` 重建；作业状态全靠三域 `job.json` + 毫秒级存活探测（无进程表扫描），命令行与控制台启动的作业同样受控；
  - **四步流程工作台（`webui/` 零依赖静态前端）**：左侧「数据准备 / 词表 / 预训练 / 后训练」四步导航 + 顶部全局磁盘/CPU/RAM/GPU 实时监视（[`src/monitor.py`](src/monitor.py)）与活跃条 + 右侧事件驱动可拖拽训练队列栏（[`src/queue.py`](src/queue.py)）+ 四大独立抽屉（训练/词表/编码/四资产域文件管理）+ 多 run 曲线/配置对比（[`src/compare.py`](src/compare.py)）+ 流式试跑推理。

## 仓库结构

| 位置 | 用途 |
|------|------|
| `src/` | 核心源码：现役模型与共用原语（`loop_omni_v4.py` / `layers_common.py` / `model.py`）、Phase 3A 睡眠与初始化（`sleep_v4.py` / `sleep_books.py` / `init_priors.py`）、零外依 NVRTC 内核与统一运行时（`_nvrtc_runtime.py` / `kda_plus_v4_nvrtc.py` / `slot_mha_v4_nvrtc.py` / `pkm_nvrtc.py` / `moe_nvrtc.py` / `fused_ops_nvrtc.py`）、旧代兼容归档（`src/legacy/`：`loop_omni.py` / `loop_omni_v3.py` / `kda_nvrtc.py` / `kda_plus_nvrtc.py` / `slot_mha_nvrtc.py`）、数据与 DDP（`corpus_prep.py` / `mm_dataloader.py` / `dataloader.py` / `dataset.py` / `corpus_io.py` / `ddp_utils.py`）、训练/优化/评估/生成（`train.py` / `optim.py` / `checkpoint.py` / `evaluate.py` / `sample.py` / `generate.py`）、词表（`bpe.py` / `_bpe_native.py` / `tok_train.py` / `tok_encode.py`）及控制台（`dashboard.py` / `stream.py` / `console_data.py` / `jobs.py` / `queue.py` / `activity.py` / `monitor.py` / `compare.py` / `files.py`） |
| `test/` | 全库 **41 套**回归测试（含 `v0.4.0` 四大核心套件 `test_loop_omni_v4.py` / `test_l2_adaptive_v4.py` / `test_tier1_longctx.py` / `test_v040_books_corpus.py`、NVRTC 内核、Phase 3A 睡眠 JVP、1–8 卡 DDP、多模态数据管线与控制台全链路测试） |
| `scripts/` | **6 个**现役脚本：4×5090 消融主入口（`run_v040_cloud_ablation.py`）、20/27 桶多模态打包（`prepare_v030_50b_corpus.py`）、Phase 3A 整本长书打包（`prepare_v040_sleep_books.py`）、50M 四域文本编码 CLI（`prepare_50m_mix.py`，薄封装 [`src/corpus_prep.py`](src/corpus_prep.py)）与 AutoDL 运维脚本（`autodl_prep_data.sh` / `autodl_launch_8x5090.sh`） |
| `configs/` | 仅保留 **4 份现役训练配置**（[`loop-omni-200m-v0.4.0-20b.json`](configs/loop-omni-200m-v0.4.0-20b.json)〔指向 `data/derived/loop-omni-v0.4.0-books-mm`〕 / [`loop-omni-200m-v0.4.0-smoke.json`](configs/loop-omni-200m-v0.4.0-smoke.json) / [`loop-omni-50m-v0.4.0-local.json`](configs/loop-omni-50m-v0.4.0-local.json) / [`smoke-d4.json`](configs/smoke-d4.json)，全过 `load_config()` 与 `list_configs()`） |
| `assets/` | 静态资产：玩具语料、32k BPE 与 64k SuperBPE 词表、以及迁出 `configs/` 的 ModelScope 20 桶下载清单 [`assets/loop_omni_20b_buckets.json`](assets/loop_omni_20b_buckets.json) |
| `docs/` | 现行架构规格书：[Loop-Omni v0.4.0 Spec](docs/loop_omni_v0.4.0_spec.md) |
| `archived/` | 历史归档：前代规格书（[`archived/docs/loop_omni_v0.3.0_spec.md`](archived/docs/loop_omni_v0.3.0_spec.md)、[`archived/docs/loop_omni_infinity_master_spec.md`](archived/docs/loop_omni_infinity_master_spec.md)）、早期单文件主文档（[`archived/model-training.md`](archived/model-training.md)）、旧代训练配置（`archived/configs/`：4 份旧 GPT + 10 份 `v0.1/v0.2/v0.3` Loop-Omni 配置）、旧代后训脚本（[`archived/scripts/calibrate_voi.py`](archived/scripts/calibrate_voi.py)）与控制台改造记录 |
| `webui/` | 训练控制台前端（21 个文件：19 JS + `index.html` + `style.css`，零依赖，兼容 `v0.2.1–v0.4.0` 表单） |
| `runs/` / `console/` / `data/` | 训练产物、控制台运行态与离线派生语料（不进版本控制） |
| `start.ps1` / `CHANGELOG.md` | 控制台单实例启动脚本与完整版本历程（[`CHANGELOG.md`](CHANGELOG.md)） |

## 常用命令

```powershell
# 环境：Python 3.14 venv（.venv）；torch 从官方 CUDA 频道安装
.venv\Scripts\python -m pip install torch --index-url https://download.pytorch.org/whl/cu130
.venv\Scripts\python -m pip install numpy pyarrow pytest

# 测试（全库 41 套；默认跳过 GPU-guarded 速度对账测试；设置 RUN_GPU_TESTS=1 跑全量含 GPU 回归）
.venv\Scripts\python -m pytest
$env:RUN_GPU_TESTS = "1"; .venv\Scripts\python -m pytest -q

# 训练（可选运行态开关：--micro-batch-size <N> / --ckpt-mode {all,kda,deep3,kda+deep3,none} / --grad-checkpoint / --no-cuda-graph）
.venv\Scripts\python -m src.train --config configs/smoke-d4.json
# Loop-Omni v0.4.0（211.83M = 清醒 200.01M + 睡眠双翼 11.82M，3+4+1 单金字塔 + 正版 KDA+ + 步进方差几何记忆 + 拆分 r=0/r>=1 LoopGate + Tier-1 长书混训）
.venv\Scripts\python -m src.train --config configs/loop-omni-200m-v0.4.0-smoke.json
.venv\Scripts\python -m src.train --config configs/loop-omni-200m-v0.4.0-20b.json --ckpt-mode deep3

# 4×RTX 5090 500M Tier-1 / Plan A 消融与评测主入口
.venv\Scripts\python scripts/run_v040_cloud_ablation.py --help

# 打包 v0.4.0 全原生多模态 27 桶长书强化语料（v2 紧凑分片 + 五道门禁 + --resume-text 断点复用）
.venv\Scripts\python scripts/prepare_v030_50b_corpus.py --mix-profile v040-books --format-version 2 --text-tokens 12000000000 --vis-tokens 144000000 --aud-tokens 150000000 --shards 128 --workers 8 --overwrite

# 打包 Phase 3A 整本无截断跨章睡眠与 Tier-1 长书语料（零书级泄漏，供 src/sleep_books.py 采样）
.venv\Scripts\python scripts/prepare_v040_sleep_books.py --total-tokens 2000000000 --min-book-tokens 8192 --max-book-tokens 524288 --workers 12 --overwrite

# 续训 / 延长（意图从 run 目录 intent.json 读取；支持 1–8 卡自由切换与执行等价参数切档）
.venv\Scripts\python -m src.train --run-dir runs\<name> --resume [--micro-batch-size 8] [--ckpt-mode deep3] [--no-cuda-graph]

# 离线采样 / 评估与续写生成（支持 --sleep-delta 挂载 Phase 3A 增量与四维预算旋钮 --beta-compute / --beta-cold / --beta-hot / --beta-bw）
.venv\Scripts\python -m src.sample --run-dir runs\<name> [--checkpoint <文件>] [--prompts "..."] [--eval]
.venv\Scripts\python -m src.generate --run-dir runs\<name> --prompt "..." [--sleep-delta <delta.pt>] [--max-new-tokens 120] [--stream]

# 训练 64k SuperBPE 词表与批量编码
.venv\Scripts\python -m src.tok_train --corpus <语料路径或目录> --vocab-size 65536 --superbpe-transition 57344 --num-special 256 --max-chars 100000000 --out assets/tokenizer/superbpe-64k
.venv\Scripts\python -m src.tok_encode --input <语料路径或目录> --workers 20 --pin

# 启动训练控制台（本地打开 http://127.0.0.1:8901；或运行 .\start.ps1 单实例启动）
.venv\Scripts\python -m src.dashboard
```
