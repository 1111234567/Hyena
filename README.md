# model-training

从零自写的全原生多模态 LLM 训练平台（PyTorch + 零外依 NVRTC CUDA C++ 内核）——参考开源实现，主体自写。Loop-Omni 模型版本标签统一采用 `0.x.x`（当前主线 **`v0.4.0`**）。

## 状态

已完成 `d12-10b` 基线 GPT、`50M v0.1.0–v0.2.1` 探针、`200M v0.3.0` 全原生多模态 **20B 完训收官**，并已合入 **`Loop-Omni v0.4.0`** 全栈架构（纯残差自适应循环 + 无滑窗三级记忆 + SMEM-tiled L2 NVRTC 内核 + **Phase 3A 6 功能组全网睡眠教师与零 OOM 隐态 Clairaut-JVP 引擎** + 27 桶长书多模态 & 整本跨章睡眠语料管线）：

| 阶段 / 模型 | 参数量（激活/非词表） | 训练预算 / 步数 | 耗时 / 硬件 | 验证集 `val_bpb` | 核心实证结论 |
|---|---|---|---|---|---|
| `d12-10b` (基线 GPT) | 135M | 10.0B / 305,176 步 | 158.70h / 1×4060 Ti | `0.9843` (32k BPE 新闻) | 基座长训验收完结 |
| `Loop-Omni 50M v0.1.0–v0.2.0` | 51.5M (34.7M) | 0.21B / 6,400 步 | 3.24h / 1×4060 Ti | `1.3334` / `1.3489` | Arm 7b 极简纯核外推稳 74×；定位正交膨胀与浅层怠速 |
| `Loop-Omni 50M v0.2.1 @ 1.5B` | 47.89M (31.11M) | 1.507B / 46,000 步 | 18.71h / 1×4060 Ti | `1.2071` (旧50M) / `1.2278` (1.5B) | `R1→4 = +0.0302`；`DynPKM` 消融实锤 `+0.0169 bpb`；50M 收官 |
| **`Loop-Omni 200M v0.3.0 @ 20B`** | **198.98M (~36M 激活)** | **20.0B / 40,690 步** | **18.33h / 5×RTX 5090** | **`0.8921` (全模态)** | **纯 BF16 + 原生三模态完训；`R1→4` 降 `-0.29 bpb`；定位耦合步长与滑窗拐杖** |
| **`Loop-Omni 200M v0.4.0` (现行)** | **212.16M (清醒 200.34M + 睡眠双翼 11.82M)** | **Phase 0/3A 实证就绪（待 20B/50B 预训）** | **1–8 卡 DDP 自由续训** | **Phase 0 5/5 门禁全绿** | **纯残差 + 梯形 STE + 阻尼 PI + 三级无滑窗记忆 + Phase 3A 全网睡眠（反事实 40.6% vs 基线 0.0%）** |

- **`Loop-Omni v0.4.0` 主干与 Phase 3A 全网睡眠（[`docs/loop_omni_v0.4.0_spec.md`](docs/loop_omni_v0.4.0_spec.md)）**：
  - **纯残差自适应循环 + 无滑窗三级记忆（[`src/loop_omni_v4.py`](src/loop_omni_v4.py)）**：`212,161,294` 总唯一参数（清醒 `200,344,832` + 睡眠双翼 `11,816,462`，清醒期零睡眠 FLOPs）。采用 `L2/L6` 先查后想对称骨干（`3 KDA+ : 1 SlotMHA`，零独立滑窗）、`anchor_orth_decay=0.0` 纯残差、对称梯形探针 STE、临界阻尼 PI 对偶 `λ_eff`、单调可学习三维报价弹性 `w_β`（`20%` 帕累托 `β ∈ [0.2, 2.0]` 采样）、零参数 `L2` 16 槽章页两跳路由 + `FetchGate` 与单帧 `2D Axial RoPE (base=100)` 视觉前端。
  - **Phase 3A 6 功能组全网睡眠教师与零 OOM 隐态 Clairaut-JVP（[`src/sleep_v4.py`](src/sleep_v4.py)）**：全网 141 张 `>=2D` 矩阵分 6 功能组按 `1/fan_in` μP 尺度不变更新（严剔 1D 标量/Norm/Conv 与 STE 预算控制器）；零初始化隐态残差教师头统一温度 `T=1.0`（step-0 `KL=0.00`）、分块 `C=512` 解析 Softmax + `uint16` 按需重算锚定池（212M / `V=65,536` `T=1024` 峰值仅 `5.18 GiB`）；零漏题反事实单次出现准确率达 **`40.6%`**（No-Sleep / 旧 L5-Only / Naive NTP 均为 `0.0%`），真实 65k BPE 长文档单晚净记忆增益 `+0.5019 nats`。支持 [`src/generate.py`](src/generate.py) `--sleep-delta` 可逆挂载。
  - **零外依 NVRTC 内核与 1–8 卡 DDP 底座**：新增 [`src/kda_plus_v4_nvrtc.py`](src/kda_plus_v4_nvrtc.py) 与 [`src/slot_mha_v4_nvrtc.py`](src/slot_mha_v4_nvrtc.py)（逐头 `active_mask` + SMEM-tiled `l2_twohop_bwd_kv` 核 `0B` spill，L2 提速 `3.24×`；同步回填修复 `src/slot_mha_nvrtc.py` BF16 反向 `qsub` 漏 75% 梯度 Bug）；支持 `1–8` 卡自由切换续训与三模态游标重分片（[`src/ddp_utils.py`](src/ddp_utils.py)、[`src/mm_dataloader.py`](src/mm_dataloader.py)）及 `--ckpt-mode deep3` 默认低显存策略。
- **全原生多模态 27 桶长书与 Phase 3A 跨章睡眠语料管线**：
  - [`scripts/prepare_v030_50b_corpus.py`](scripts/prepare_v030_50b_corpus.py)：支持 `v2` 独立三模态紧凑分片（文本 `uint16` / 视觉 JPEG+zlib / 音频 `uint8` Log-Mel）、`--mix-profile v030`（经典 20 桶）与 **`--mix-profile v040-books`**（27 桶：维持 `58%` 文本 / `27%` 视觉 / `15%` 音频，其中新增 `books` 域占文本池 `18%` / 全局 `10.44%`，涵盖 Harvard 精洗整本长书与 `common-pile` 现代开放教材/论文，支持 `--resume-text` 无损续编与五道强制门禁）。
  - [`scripts/prepare_v040_sleep_books.py`](scripts/prepare_v040_sleep_books.py) + [`src/sleep_books.py`](src/sleep_books.py)：构建整本无截断 `uint16` 长书包（严格整书级 `95/5` 切分零泄漏，支持 DDP 严格分书 `SleepBookPairSampler` 直接采样 `(x1, y1, x2, y2, x_anchor, x_old, y_old)` 供 Phase 3A 全网睡眠训练）；[`src/corpus_io.py`](src/corpus_io.py) 升级 `use_threads=False` + 8 MB 自适应 Parquet 批与 Arrow 内存池回收（大行组峰值内存直降 10×）。
- **`Loop-Omni v0.3.0`（`199M`）20B 完训与 50M `v0.1.0–v0.2.1` 历史归档**：详见 [`CHANGELOG.md`](CHANGELOG.md) 与 [`model-training.md`](model-training.md)。
- **控制台与 WebUI**：纯 Python 零 `torch` 懒加载后端（[`src/dashboard.py`](src/dashboard.py)）+ 零依赖静态前端（`webui/`），已同步兼容 `v0.3.0` / `v0.4.0` 训练抽屉与历史 run 只读看板。

## 结构

| 位置 | 用途 |
|------|------|
| `src/` | 核心源码（模型 `model.py`/`loop_omni.py`/`loop_omni_v3.py`/`loop_omni_v4.py`、Phase 3A 睡眠 `sleep_v4.py`/`sleep_books.py`、零外依 NVRTC 内核 `pkm_nvrtc.py`/`moe_nvrtc.py`/`kda*_nvrtc.py`/`slot_mha*_nvrtc.py`/`fused_ops_nvrtc.py`、多模态加载与 DDP `mm_dataloader.py`/`ddp_utils.py`、训练/优化/评估/控制台） |
| `test/` | 全库 39 套回归测试（覆盖 `v0.1.0–v0.4.0`、NVRTC 内核、Phase 3A 睡眠 JVP、1–8 卡 DDP、27 桶长书多模态与跨章睡眠语料） |
| `scripts/` | 诊断探针、四域均衡打包（`prepare_50m_mix.py`）、全原生多模态 20/27 桶打包（`prepare_v030_50b_corpus.py`）、Phase 3A 整本跨章睡眠打包（`prepare_v040_sleep_books.py`）与 VoI 校准 |
| `configs/` | 训练配置 JSON（含 `loop-omni-200m-v0.4.0-20b.json`、`loop-omni-200m-v0.4.0-smoke.json`、`loop-omni-50m-v0.4.0-local.json`、`loop-omni-200m-v0.3.0-50b.json`、`loop-omni-50m-v0.2.1*.json`、`d12-10b.json` 等） |
| `assets/` | 静态资产（玩具语料、32k BPE 与 64k SuperBPE 词表等） |
| `runs/` | 训练输出（运行数据，不进版本控制） |
| `console/` | 控制台运行时状态（数据源登记 / 队列，不进版本控制） |
| `webui/` | 训练控制台前端（静态，零依赖，兼容 `v0.2.1–v0.4.0` 表单） |
| `start.ps1` | 控制台单实例启动脚本（端口占用探测与确认重启） |
| `docs/` | 架构规格书：[Loop-Omni v0.4.0 Spec](docs/loop_omni_v0.4.0_spec.md)（现行主线）、[Loop-Omni v0.3.0 Spec](docs/loop_omni_v0.3.0_spec.md)（20B 完训基线）、[Loop-Omni-∞ 8.3B-A1.3B 总纲](docs/loop_omni_infinity_master_spec.md) |
| `model-training.md` | 主文档（设计 + 现状 + 模块/配置/实验进展清单） |
| `CHANGELOG.md` | 版本历程 |

## 命令

```powershell
# 环境：Python 3.14 venv（.venv）；torch 从官方 CUDA 频道安装
.venv\Scripts\python -m pip install torch --index-url https://download.pytorch.org/whl/cu130
.venv\Scripts\python -m pip install numpy pyarrow pytest

# 测试（默认跳过 GPU-guarded 速度对账测试；设置 RUN_GPU_TESTS=1 跑全量含 GPU 回归）
.venv\Scripts\python -m pytest
$env:RUN_GPU_TESTS = "1"; .venv\Scripts\python -m pytest -q

# 训练（冒烟配置或 Loop-Omni-∞ 50M 本地代理；产物写到 runs/）
#   可选训练运行态开关（可覆盖配置并同步至 intent.json；均支持 --resume 切换）：
#   --micro-batch-size <N>                    调整单卡微批（自动重算 grad_accum_steps）
#   --ckpt-mode {all,kda,deep3,kda+deep3,none} Loop-Omni 选择性激活重算档位（冠军档：kda+deep3）
#   --grad-checkpoint / --no-grad-checkpoint  强制开/关 Loop-Omni 全量激活重算
#   --no-cuda-graph                           禁用微步 CUDAGraph 捕获，回退 eager 执行
.venv\Scripts\python -m src.train --config configs/smoke-d4.json
# Loop-Omni v0.4.0（212.16M 纯残差自适应循环 + 无滑窗三级记忆 + Phase 3A 全网睡眠）
.venv\Scripts\python -m src.train --config configs/loop-omni-200m-v0.4.0-smoke.json
.venv\Scripts\python -m src.train --config configs/loop-omni-200m-v0.4.0-20b.json --ckpt-mode deep3

# 打包 v0.4.0 全原生多模态 27 桶长书强化语料（v2 紧凑分片 + 五道门禁 + --resume-text 断点复用）
.venv\Scripts\python scripts/prepare_v030_50b_corpus.py --mix-profile v040-books --format-version 2 --text-tokens 12000000000 --vis-tokens 144000000 --aud-tokens 150000000 --shards 128 --workers 8 --overwrite

# 打包 Phase 3A 整本无截断跨章睡眠长书语料（零书级泄漏，供 src/sleep_books.py 采样）
.venv\Scripts\python scripts/prepare_v040_sleep_books.py --total-tokens 2000000000 --min-book-tokens 8192 --max-book-tokens 524288 --workers 12 --overwrite

# 历史 Loop-Omni v0.2.1 50M 0.21B / 1.5B 配置
.venv\Scripts\python -m src.train --config configs/loop-omni-50m-v0.2.1.json --micro-batch-size 8 --ckpt-mode kda+deep3
.venv\Scripts\python -m src.train --config configs/loop-omni-50m-v0.2.1-1.5b.json --micro-batch-size 8 --ckpt-mode kda+deep3

# 独立后训 VoI 校准（冻结完训主干，约 74s 拟合 514 参 VoIHead 并原子写出 <ckpt>.voi.pt；建议 --lr 1e-3 避开默认 1e-2 过冲）
.venv\Scripts\python scripts/calibrate_voi.py --checkpoint runs\<name>\checkpoints\step_006400.pt --steps 600 --max-r 8 --batch-size 4 --lr 1e-3 --eval-batches 32

# 生成四域均衡 SuperBPE-64k 编码分片（自然切块 + 256 槽文档级交错 + 五道门禁审计）
#   50M 探针包（~268M tokens，16 分片）
.venv\Scripts\python scripts/prepare_50m_mix.py --workers 8 --overwrite
#   1.5B 长训包（1.60B tokens，32 分片，2.991 GB）
.venv\Scripts\python scripts/prepare_50m_mix.py --total-tokens 1600000000 --shards 32 --out data/derived/loop-omni-1.5b-mix-bpe-65536-6f668b5f --workers 8 --overwrite

# 续训 / 延长（从 run 目录最新检查点继续；意图从 run 目录的 intent.json 读取——
# 修改 total_tokens 后续训即为计划延长：同一 run 追加接管段继续训练；
# 当 batch_tokens / rows_per_batch / sequence_len 不变时，支持直接切换 --micro-batch-size、--ckpt-mode 与 --grad-checkpoint）
.venv\Scripts\python -m src.train --run-dir runs\<name> --resume --micro-batch-size 8 --ckpt-mode kda+deep3
.venv\Scripts\python -m src.train --run-dir runs\<name> --resume [--micro-batch-size 8] [--ckpt-mode all|kda|deep3|kda+deep3|none] [--no-cuda-graph]

# 从检查点采样 / 评估（离线检视；缺省用最新检查点与配置内提示词）
.venv\Scripts\python -m src.sample --run-dir runs\<name> [--checkpoint <文件>] [--prompts "..."] [--eval]

# 从检查点续写生成（支持 --sleep-delta 挂载 Phase 3A 睡眠增量；默认 repetition_penalty=1.15 / no_repeat_ngram_size=3）
.venv\Scripts\python -m src.generate --run-dir runs\<name> --prompt "..." [--sleep-delta <delta.pt>] [--max-new-tokens 120] [--stream]

# 训练 BPE 词表（例：64k 两阶段 SuperBPE + 256 控制槽；或去掉额外参数按 32k 经典 v1 训练）
.venv\Scripts\python -m src.tok_train --corpus <语料路径或目录> --vocab-size 65536 --superbpe-transition 57344 --num-special 256 --max-chars 100000000 --out assets/tokenizer/superbpe-64k

# 批量编码（.jsonl / .jsonl.gz / .parquet → uint16 token ids；多进程并行；默认输出 data/derived/<语料名>-<指纹>/）
.venv\Scripts\python -m src.tok_encode --input <语料路径或目录> --workers 20 --pin   # --pin：逐核绑定（全核，避免被调度到 E 核）

# 控制台（本地打开 http://127.0.0.1:8901；或运行 .\start.ps1 单实例启动）
#   流程导航工作台：左侧四步导航（数据准备 / 词表 / 预训练 / 后训练）+ 顶部全局状态与活跃条 + 右侧训练队列
#   抽屉：发起训练 / 发起编码 / 词表训练 / 数据源管理 / 产物与词表详情 / 试跑推理
.venv\Scripts\python -m src.dashboard
```
