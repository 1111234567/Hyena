# model-training

从零自写的 LLM 模型训练平台（PyTorch）——参考开源实现，主体自写。

## 状态

基座期 1/2 已落地：配置系统、数据管线、基线 GPT、训练循环、评估（bpb）、检查点与续训、采样/生成入口、测试与控制台；`d4-100m` / `d12-200m` / `d12-10b`（10B tokens，305,176 步，val bpb 0.9843）基线正式训练已完结（终版产物见 `runs/`）。

- **分词与语料管线**：自实现 byte-level BPE / 两阶段 SuperBPE 分词器与两版正式词表（`assets/tokenizer/bpe-32k/` 与 `assets/tokenizer/superbpe-64k/`：65,536 词表 / `t=57,344` 跨词合并 / 单数字隔离 / 256 原生控制槽 / 5% BPE-Dropout / 100M 去官话多域语料训练）、支持 `.jsonl` / `.jsonl.gz` / `.parquet` + MNBVC 的多进程编码工具（`src/tok_encode.py`、`--pin`），以及 `scripts/prepare_50m_mix.py`（自然切块 + 256 槽蓄水池文档级交错 + 五道 `mix_manifest.json` 门禁产出 `268.4M` tokens 四域均衡编码分片 `data/derived/loop-omni-50m-mix-bpe-65536-6f668b5f/`）。
- **`Loop-Omni-∞ 50M` 首轮正式完训（[configs/loop-omni-50m.json](configs/loop-omni-50m.json)，`loop-omni-50m-20261215-161533`）**：51,673,470 参数、BF16、`SuperBPE-64k`，在本地 `RTX 4060 Ti 8GB` 完成 **6,400/6,400 步（209,715,200 tokens）** 零崩溃零红线完训，总计算耗时 **9.09 小时**：前半场（加速前 1–3484 步）耗时 6.98 小时（中位 5,022 / 均值 4,775 tok/s，vram_res_max=4.48G）；后半场（WebUI 续训接入新内核 3485–6400 步，micro=2）仅 **2.11 小时**（中位 13,076 / 均值 12,973 / 峰值 16,158 tok/s，vram_res_max=2.90G）。最新配置甜点已定格为 **`micro_batch_size=8 + grad_checkpoint=true`（仅占 ~2.30 GiB 显存）**。验证集 `val_bpb`（32×8=256 行 / 262,144 tokens）从 step 400 的 `2.3972` 单调降至 step 6400 的 **`1.3334`**（step 5200 进入 20% WSD 退火，`1.4408 → 1.3334` 净降 `-0.1074 bpb`）。终盘 `step_006400.pt` 测试期循环深度扩展（256 行验证集）：`R=1: 1.5426` → `R=2: 1.4390` → `R=3: 1.3598` → **`R=4: 1.3334`**（`R=1→4` 净降 **`-0.2092 bpb`**），外推 `R=5/6/8`（`1.3390 / 1.3492 / 1.3705`）稳定零发散。
- **`Loop-Omni-∞ 50M` Round-2 无界外推 + 智能决策实验配置已就绪并完成真机冒烟验真（[configs/loop-omni-50m-extrap.json](configs/loop-omni-50m-extrap.json)）**：严格保持与首轮相同的架构、四域均衡分片与 `209.7M` tokens 预算，启用**峰值=1 无记忆几何递减陪练分布 `R ∈ [1, 16]`**（`loop_train_decay=0.78`, `E[R]=4.24`, 深尾 `R=9..16` 占 `12.1%`）+ **无阈值 VoI 元认知决策头**（`voi_weight=0.1` 唤醒 `energy_head`/`halt_head` 学习边际收益 $\Delta L_t = L_{R-1,t} - L_{R,t}$ 与 $P(\Delta L_t \le 0)$，梯度 `.detach()` 隔离主干且零平均轮数锁死）+ 晚步 `STARS=0.01`（`r >= 2`、`threshold=0.92`）+ **全深度 `R ∈ [1, 16]` 100% 完整精确反向**（非嵌套 Core 前/后壳分段梯度重计算 + 重算期 `record_stats` 统计屏蔽消除双倍 MoE 计次 + 深尾 `R > 8` eager 复用共享 `CUDAGraph MemPool`，保留 `bptt_steps` 作可选安全阀默认关闭）；配套 `R<=8` 共享池 `CUDAGraph` / `R>8` 同池 eager 共存、旧检查点向后兼容补全（实测 `step_006400.pt` 对 `loop-omni-50m.json` `assert_matches == []`）、`loop_extrap_delta_bpb` + `voi_acc`/`voi_corr` 探针与 38 项 `loop_omni` 参数/WebUI 表单。`RTX 4060 Ti 8GB`（`B=8, T=1024, accum=4`）压测在 `R=1..8` 全捕获后叠跑 `R=16` 完整反向峰值仅 `pk_alloc=1.930 / pk_res=2.566 GiB`（回切 `R=4` 稳态复放 `16,749 → 16,674 tok/s` 零掉速）；8 步真机冒烟（`--max-steps 8`）全核 `cubin` `0B` spill（`bwd_smem=22784B, 4blks/SM`），同池捕获/复放 `loop_steps=1/3/4/5` 且第 7 步命中深尾 `R>8` 同池完整反向后无回退，全流程峰值 `vram_res_gib=2.590 GiB`（`alloc=0.688 GiB`），热身后（step 3–8）`8,148–34,026 tok/s`（步均值 `18,857 tok/s`），step 8 `[eval] val_bpb=3.9788`、`[health] status=ok`（`stars_r=1.184/1.758`、`extrap_dbpb=+0.0002`、`voi_acc=0.496`、`voi_corr=+0.013`、`moe_window_tokens=1,146,880` 精确 1:1 计次），待正式 6,400 步全训。
- **全栈 NVRTC / NorMuon / CUDAGraph 深度加速**：零外依 NVRTC 内核覆盖核心融合算子（[src/fused_ops_nvrtc.py](src/fused_ops_nvrtc.py)：分块在线 Softmax CE、k=4 因果卷积+SiLU、AnchorRMSNorm/AdaLN）、零同步 TensorCore `mma.sync` MoE（[src/moe_nvrtc.py](src/moe_nvrtc.py)：`scatter_add_+cumsum` 替代 `bincount` + Grouped BF16 GEMM + 融合 SwiGLU）与 KDA v2 递归核（[src/kda_nvrtc.py](src/kda_nvrtc.py)：`float2` + 可配 `CKPT_STEP=8/16`，全核 `0B` local spill）；配合批量 `torch.bmm` NorMuon 与 `_foreach`/`_fused_adamw_`（[src/optim.py](src/optim.py)）、双缓冲异步预取 `AsyncCudaPrefetcher`（[src/dataloader.py](src/dataloader.py)）、微批/重算等价续训放行（[src/checkpoint.py](src/checkpoint.py)）及 WDDM 共享 `MemPool` 微步 `CUDAGraph`（[src/train.py](src/train.py)）。
- **控制台与 WebUI 深度优化**：`DEFAULT_LOOP_OMNI_PARAMS` 抽离至纯 Python [src/config.py](src/config.py)，`src.dashboard` 彻底零 `torch` 懒加载（Windows 提交内存 `1,522.7 MB → 642.4 MB`、`WorkingSet 269.1 → 43.2 MB`）；后端新增 `_FileLRUCache(maxsize=6)` + gzip 缓存、Windows 浮点 GPU 温度兼容、流式生成断连子进程回收、`compare.py` 时长口径统一与 `stream.py` 过期会话 `rebuild` 标记。WebUI 完成纯前端深度重构：试跑/采样/评估按钮缺省可见禁用并带原因提示，抽屉拆分为 4 个独立模块（[webui/asset-drawers.js](webui/asset-drawers.js) / [webui/encode-drawer.js](webui/encode-drawer.js) / [webui/tok-train-drawer.js](webui/tok-train-drawer.js) / [webui/train-drawer.js](webui/train-drawer.js)），SSE 改为 keyed 就地更新与脏标记门控，图表修复大步数栈溢出与负刻度并增加 EMA / 去尖峰控制，原生 `confirm()` 统一为暗色确认弹窗。
- **测试**：全库回归实测 **`608 passed`**（`.venv\Scripts\python.exe -m pytest -q`，`141.11s`，覆盖 30 个 `test/test_*.py`，0 失败 / 0 跳过）。

## 结构

| 位置 | 用途 |
|------|------|
| `src/` | 源码 |
| `test/` | 测试 |
| `scripts/` | 诊断探针、50M 均衡打包与编码验证脚本 |
| `configs/` | 训练配置（JSON） |
| `assets/` | 静态资产（玩具语料、词表等） |
| `runs/` | 训练输出（运行数据，不进版本控制） |
| `console/` | 控制台运行时状态（数据源登记 / 队列，不进版本控制） |
| `webui/` | 训练控制台前端（静态，零依赖） |
| `start.ps1` | 控制台单实例启动脚本（端口占用探测与确认重启） |
| `docs/` | 下一代架构规划规格书（总纲：[Loop-Omni-∞ 8.3B-A1.3B](docs/loop_omni_infinity_master_spec.md)） |
| `model-training.md` | 主文档（设计 + 现状） |
| `CHANGELOG.md` | 版本历程 |

## 命令

```powershell
# 环境：Python 3.14 venv（.venv）；torch 从官方 CUDA 频道安装
.venv\Scripts\python -m pip install torch --index-url https://download.pytorch.org/whl/cu130
.venv\Scripts\python -m pip install numpy pyarrow pytest

# 测试
.venv\Scripts\python -m pytest

# 训练（冒烟配置或 Loop-Omni-∞ 50M 本地代理；产物写到 runs/）
#   可选训练运行态开关（可覆盖配置并同步至 intent.json）：
#   --micro-batch-size <N>             调整单卡微批（自动重算 grad_accum_steps）
#   --grad-checkpoint / --no-grad-checkpoint  强制开/关 Loop-Omni Core 激活重算
#   --no-cuda-graph                    禁用微步 CUDAGraph 捕获，回退 eager 执行
.venv\Scripts\python -m src.train --config configs/smoke-d4.json
.venv\Scripts\python -m src.train --config configs/loop-omni-50m.json
# Round-2 外推实验配置（峰值=1 几何递减 R ∈ [1, 16] decay=0.78 + STARS=0.01 + VoI=0.1 + bptt_steps=8，38 项 loop_omni 参数）
.venv\Scripts\python -m src.train --config configs/loop-omni-50m-extrap.json
.venv\Scripts\python -m src.train --config configs/loop-omni-50m.json --micro-batch-size 4 --no-grad-checkpoint

# 生成 50M 四域均衡 SuperBPE-64k 编码分片（~268M tokens，自然切块 + 文档级交错 + 五道门禁审计）
.venv\Scripts\python scripts/prepare_50m_mix.py --workers 8 --overwrite

# 续训 / 延长（从 run 目录最新检查点继续；意图从 run 目录的 intent.json 读取——
# 修改 total_tokens 后续训即为计划延长：同一 run 追加接管段继续训练；
# 当 batch_tokens / rows_per_batch / sequence_len 不变时，支持直接切换 --micro-batch-size 与 --grad-checkpoint / --no-grad-checkpoint）
.venv\Scripts\python -m src.train --run-dir runs\<name> --resume [--micro-batch-size 8] [--grad-checkpoint | --no-grad-checkpoint] [--no-cuda-graph]

# 从检查点采样 / 评估（离线检视；缺省用最新检查点与配置内提示词）
.venv\Scripts\python -m src.sample --run-dir runs\<name> [--checkpoint <文件>] [--prompts "..."] [--eval]

# 从检查点续写生成（简易推理试跑；默认 repetition_penalty=1.15 / no_repeat_ngram_size=3）
.venv\Scripts\python -m src.generate --run-dir runs\<name> --prompt "..." [--max-new-tokens 120] [--stream]

# 训练 BPE 词表（例：64k 两阶段 SuperBPE + 256 控制槽；或去掉额外参数按 32k 经典 v1 训练）
.venv\Scripts\python -m src.tok_train --corpus <语料路径或目录> --vocab-size 65536 --superbpe-transition 57344 --num-special 256 --max-chars 100000000 --out assets/tokenizer/superbpe-64k

# 批量编码（.jsonl / .jsonl.gz / .parquet → uint16 token ids；多进程并行；默认输出 data/derived/<语料名>-<指纹>/）
.venv\Scripts\python -m src.tok_encode --input <语料路径或目录> --workers 20 --pin   # --pin：逐核绑定（全核，避免被调度到 E 核）

# 控制台（本地打开 http://127.0.0.1:8901；或运行 .\start.ps1 单实例启动）
#   流程导航工作台：左侧四步导航（数据准备 / 词表 / 预训练 / 后训练）+ 顶部全局状态与活跃条 + 右侧训练队列
#   抽屉：发起训练 / 发起编码 / 词表训练 / 数据源管理 / 产物与词表详情 / 试跑推理
.venv\Scripts\python -m src.dashboard
```
