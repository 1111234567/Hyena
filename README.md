# model-training

从零自写的全原生多模态 LLM 训练平台（PyTorch + 零外依 NVRTC CUDA C++ 内核 + 纯 Python 零 `torch` 控制台）——参考开源实现，主体自写。Loop-Omni 模型版本标签统一采用 `0.x.x`（当前主线 **`v0.4.0`**；训练平台版本由 `pyproject.toml` 独立维护）。

## 状态与实证总表

已完成 `d12-10b` 基线 GPT、`50M v0.1.0–v0.2.1` 探针、`200M v0.3.0` 全原生多模态 **20B 完训收官**，并已合入 **`Loop-Omni v0.4.0`** 全栈架构（正版 Kimi Linear `KDA+` + `A0_stat`/`A0_copy` 冷启动先验 + 真 5 步 Polar Express + 方案 A 自适应 `L2` `PageGate` 与四维正交硬件预算 + Tier-1 `32k/64k` 整本长书不断梯混训 + `sm_120` 全核 `0B` spill + **Phase 3A 6 功能组全网睡眠教师与零 OOM 隐态 Clairaut-JVP 引擎** + 27 桶长书多模态 & 整本跨章睡眠语料管线），并已完成 **4×RTX 5090 500M 四臂消融实测** 与深度排雷收敛定版：

| 阶段 / 模型 | 参数量（清醒 / 总参） | 训练预算 / 步数 | 耗时 / 硬件 | 验证集 `val_bpb` | 核心实证结论 |
|---|---|---|---|---|---|
| `d12-10b` (基线 GPT) | 135M | 10.0B / 305,176 步 | 158.70h / 1×4060 Ti | `0.9843` (32k BPE 新闻) | 基座长训验收完结 |
| `Loop-Omni 50M v0.1.0–v0.2.0` | 51.5M (34.7M 非词表) | 0.21B / 6,400 步 | 3.24h / 1×4060 Ti | `1.3334` / `1.3489` | Arm 7b 极简纯核外推稳 74×；定位正交膨胀与浅层怠速 |
| `Loop-Omni 50M v0.2.1 @ 1.5B` | 47.89M (31.11M 非词表) | 1.507B / 46,000 步 | 18.71h / 1×4060 Ti | `1.2071` (旧50M) / `1.2278` (1.5B) | `R1→4 = +0.0302`；`DynPKM` 消融实锤 `+0.0169 bpb`；50M 收官 |
| **`Loop-Omni 200M v0.3.0 @ 20B`** | **198.98M (~36M 激活)** | **20.0B / 40,690 步** | **18.33h / 5×RTX 5090** | **`0.8921` (全模态)** | **纯 BF16 + 原生三模态完训；`R1→4` 降 `-0.29 bpb`；定位耦合步长与滑窗拐杖** |
| **`Loop-Omni 200M v0.4.0` (现行)** | **`212,137,791` (`212.14M` = 清醒 `200.32M` + 睡眠双翼 `11.82M`)** | **4×5090 500M 四臂消融 + `plan_a_v2` 复赛 + Phase 0/3A 实证就绪（待 20B/50B 预训）** | **4×RTX 5090 4.03–5.00h / 1–8 卡 DDP 自由续训** | **`ctrl_4k`: `1.2293` (64k长书 `1.3307`)<br>`tier1_32k_fixed_l2`: `1.2609` (64k长书 `1.1778`)<br>`tier1_32k_plan_a_v2`: `1.2649` (64k长书 `1.1824`)** | **Tier-1 `32k` 混训仅 `+4%` 耗时使 64k 长书暴降 `-0.1529 bpb`；`plan_a_v2` (`80b5c45`) 耗时由 `7.05h → 5.00h` (`8.28s`/步) 并定位出 3 大深层病灶；本轮已根治升级为全四门控单位球面余弦投影 (`α=3.0`) + 四维统一物理总量预算 (`C_k/T_k`, 带宽三方联动) + 纯对数乘性 PI (`kp=1.0`, KKT `λ>0`, 零增参)；Phase 3A 反事实 `40.6%` vs 基线 `0.0%`** |

### `Loop-Omni v0.4.0` 核心架构与近期进展（[`docs/loop_omni_v0.4.0_spec.md`](docs/loop_omni_v0.4.0_spec.md)）

- **纯残差自适应循环 + 正版 KDA+ + 方案 A 四维正交预算（[`src/loop_omni_v4.py`](src/loop_omni_v4.py)、[`src/init_priors.py`](src/init_priors.py)、[`src/optim.py`](src/optim.py)）**：
  - 精确总唯一参数 **`212,137,791`**（`212.14M`：非嵌入 `178.58M` + 绑定词表 `33.55M`；其中清醒路径 `200,321,329` / `200.32M`，睡眠双翼 `11,816,462` / `11.82M`，清醒期零睡眠 FLOPs）。
  - `L2/L6` 先查后想对称骨干（`6 KDA+ : 2 三级 SlotMHA`，零独立滑窗）、`anchor_orth_decay=0.0` 纯残差、对称梯形探针 STE、临界阻尼 PI-on-Output 与单调自校准 `+4` 标量 `w_β`；
  - **正版 Kimi Linear `KDA+`（`b5d413f`）**：无跨度上限 Mamba2/KDA 衰减门控、连续词零额外扣血 `dn_extra`、耦合 `β ∈ (0,1)` 保恒等不动点及 `c_t=0` 幽灵探针词完全状态不变性；
  - **冷启动先验与优化器（`9dffa8b`）**：内置 `A0_stat` 词频先验与 `A0_copy` 抄写先验（含 lag-1 `k_conv` 修正）及 `NorMuon` 真 5 步 Polar Express 正交化；
  - **方案 A 自适应 `L2` `PageGate`、全四门控单位球面余弦投影与四维统一物理硬件总量预算（`d77a508` → `80b5c45` → 本轮三大根治升级）**：`PageGate`（每层仅 `536` 参、L1 同构无偏 Merge-STE、严格因果 `page_close_pos`、零嵌套 STE / 零 Routing KL、`F.linear + gather` 零原子提速 `31×–108×`、`l2_page_max_slots=32` / `page_rand_open_prob=0.005` / `β_hot ≥ 0.5`）。基于 `tier1_32k_plan_a_v2` 复赛诊断，本轮完成三大架构级根治（**零新增参数，精确保持 `212,137,791`**）：① **全四门控单位球面余弦投影**（`_cosine_linear(x, W; scale=3.0)` 覆盖 `Loop/Slot/Page/Fetch` 批前向与流式路径，根除权重膨胀与 `tanh` 饱和死区）；② **四维统一物理硬件总量预算 `C_k / T_k`**（热存修正为物理页量 `C_hot = P_nonforced / (2BTH)` 对齐 `T_hot = 1/128`；跨层带宽修正为真实搬运冷槽当量 `C_bw / T_bw`〔200M 稳态 `17.85`〕，建立 `FetchGate` + `PageGate` 连续保守拆合势 + `LoopGate` 每圈 `L2` 带宽联动三方梯度；Pareto 偏置 `pb = -w_β_hot · log(β_hot / β_bw)`）；③ **纯对数空间乘性 PI 控制器**（5 步短 EMA `0.8/0.2`、无量纲默认 `loop/slot/page/bw_kp = 1.0`、严守 KKT `λ_eff > 0` 无负补贴）。
- **Tier-1 `32k/64k` 整本长书不断梯混训与 4×5090 500M 消融/复赛总结（[`scripts/run_v040_cloud_ablation.py`](scripts/run_v040_cloud_ablation.py)）**：
  - 多路去相关流（`multi_lane_batch`）+ 原生零同步 `kda_carry_state`（兼容 5 档 `ckpt_mode`）+ 整本长书精确 BPTT 混训（`LongBookLaneStream` + `_LongShortTokenScheduler`，长书微批临时切 `long_ckpt_mode="all"`）+ `grid.x/y` 互换解除 `256k` 核上限。
  - **4×RTX 5090 500M 四臂消融 + 复赛（`step 1907`, `runs/v040_ablation_500m/`）**：`ctrl_4k`（4.03h, `val_bpb=1.2293`, 64k 长书 `1.3307`）vs `tier1_32k_fixed_l2`（4.19h 仅 `+4%`, `val_bpb=1.2609`, 64k 长书 **`1.1778`** 净降 **`-0.1529 bpb`**）；复赛 **`tier1_32k_plan_a_v2`**（`80b5c45`）将耗时从初版 `7.05h` 压至 **`5.00h`（稳态 `8.28s`/步，`17.99 GiB` 持平 `fixed_l2`）**、`val_bpb=1.2649`、64k 长书 **`1.1824`**（`32k..64k` 桶 `1.1717`），并由此精确定位出无界内积 `tanh` 饱和、`P/S` 与 `mean(f_q)` 错账致 `L2 page_rate=0.0` 及加性 PI 负乘子 3 大深层病灶，均已于本轮彻底根治。
- **Phase 3A 6 功能组全网睡眠教师与零 OOM 隐态 Clairaut-JVP（[`src/sleep_v4.py`](src/sleep_v4.py)）**：
  - 全网 135 张 `>=2D` 清醒矩阵（`196,838,400` / `196.84M` 参：`dyn_pkm 7 / embed 1 / mixers 71 / routed_moe 24 / routers 8 / shared_ffn 24`）分 6 功能组按 `1/fan_in` μP 尺度不变更新（严剔 1D 标量/Norm/Conv 与 STE 预算控制器）；零初始化隐态残差教师头统一温度 `T=1.0`（step-0 `KL=0.00`）、分块 `C=512` 解析 Softmax + `uint16` 按需重算锚定池（212.14M / `V=65,536` `T=1024` 峰值仅 `5.18 GiB`）；零漏题反事实单次出现准确率达 **`40.6%`**（No-Sleep / 旧 L5-Only / Naive NTP 均为 `0.0%`），真实 65k BPE 长文档单晚净记忆增益 `+0.5019 nats`。支持 [`src/generate.py`](src/generate.py) `--sleep-delta` 可逆挂载与四维预算旋钮。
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
# Loop-Omni v0.4.0（212.14M = 清醒 200.32M + 睡眠双翼 11.82M，正版 KDA+ + 方案 A PageGate + Tier-1 长书混训）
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
