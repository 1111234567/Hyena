# model-training

从零自写的 LLM 模型训练平台（PyTorch）——参考开源实现，主体自写。

## 状态

基座期 1/2 已落地：配置系统、数据管线、基线 GPT、训练循环、评估（bpb）、检查点与续训、采样/生成入口、测试与控制台；`d4-100m` / `d12-200m` / `d12-10b`（10B tokens，305,176 步，val bpb 0.9843）基线正式训练已完结（终版产物见 `runs/`）。

- **分词与语料管线**：自实现 byte-level BPE / 两阶段 SuperBPE 分词器与两版正式词表（`assets/tokenizer/bpe-32k/` 与 `assets/tokenizer/superbpe-64k/`：65,536 词表 / `t=57,344` 跨词合并 / 单数字隔离 / 256 原生控制槽 / 5% BPE-Dropout / 100M 去官话多域语料训练）、支持 `.jsonl` / `.jsonl.gz` / `.parquet` + MNBVC 的多进程编码工具（`src/tok_encode.py`、`--pin`），以及 `scripts/prepare_50m_mix.py`（自然切块 + 256 槽蓄水池文档级交错 + 五道 `mix_manifest.json` 门禁产出 `268.4M` tokens 四域均衡编码分片 `data/derived/loop-omni-50m-mix-bpe-65536-6f668b5f/`）。
- **`Loop-Omni-∞ 50M` 首轮 v1 正式完训归档（`runs/loop-omni-50m-20261215-161533`）**：51,673,470 参数（v1 架构，34 键配置 / 328 权重键）、BF16、`SuperBPE-64k`，在本地 `RTX 4060 Ti 8GB` 完成 **6,400/6,400 步（209,715,200 tokens）** 零崩溃零红线完训，总计算耗时 **9.09 小时**：前半场（加速前 1–3484 步）耗时 6.98 小时（中位 5,022 / 均值 4,775 tok/s，vram_res_max=4.48G）；后半场（WebUI 续训接入新内核 3485–6400 步，micro=2）仅 **2.11 小时**（中位 13,076 / 均值 12,973 / 峰值 16,158 tok/s，vram_res_max=2.90G）。验证集 `val_bpb`（32×8=256 行 / 262,144 tokens）从 step 400 的 `2.3972` 单调降至 step 6400 的 **`1.3334`**（step 5200 进入 20% WSD 退火，`1.4408 → 1.3334` 净降 `-0.1074 bpb`）。终盘 `step_006400.pt` 测试期循环深度扩展（256 行验证集）：`R=1: 1.5426` → `R=2: 1.4390` → `R=3: 1.3598` → **`R=4: 1.3334`**（`R=1→4` 净降 **`-0.2092 bpb`**），外推 `R=5/6/8`（`1.3390 / 1.3492 / 1.3705`）稳定零发散。**事后取证订正**：经对 `step_006400.pt` 的 CPU 干预实证，此前将首轮 `R=5..8` 轻微过冲归因于 `mla_read_gate` 漂移属于误判——`mla_read_gate` 作为正标量已被后续 `post_attn_norm` 数学抵消（强锁 `rg=1.0` vs `0.04` 仅差 `0.0001`）；真实根因为原正交投影下正交工作区范数 $\lVert h_\perp\rVert$ 跨轮单调膨胀（`6.33 → 20.05`）、`InfiLoop` 在未见深度撞上 `2·tanh` 上限，叠加 `film_net` 经 `gamma_prev` 隐式过拟合 `R=4`。
- **`Loop-Omni v2`（Arm 7b 极简纯核）深度审查、11 组 GPU 消融、50M Round-2 正式完训与 VoI 校准归档（[configs/loop-omni-50m-extrap.json](configs/loop-omni-50m-extrap.json)）**：
  - **11 组受控 GPU 消融证据**：在 `RTX 4060 Ti 8GB` 同初值/同语料/同随机深度序列下系统消融 11 组架构变体，**Arm 7b 极简纯核**全面胜出：`val_bpb` 达 **`R=4: 2.7964` / `R=16: 2.7969` / `R=24(OOD): 2.7970`**，较 Arm 0 基线（`2.8006 / 2.8067 / 2.8147`）在 `R=24` 外推领先 **`-0.0177 bpb`**，`16→24` 漂移仅 **`-0.0001`**（基线 `-0.0080`），正交工作区比值 `h⊥/e` 精确锁定有界不动点 **`0.53`**，MoE 最大负载 **`4.88x → 3.08x`**，吞吐 **`+11.1%`**（反证 `InfiLoop` 不可替代、收缩锚点 `0.5*(h+e)` 碾压正交投影）。
  - **架构瘦身与独立后训 VoI**：[src/loop_omni.py](src/loop_omni.py) 由 **`2,288 → 1,304 行 (-43.0%)`**，50M 参数 **`51,478,244`**（非嵌入 `34,701,028`，`state_dict` **301 键**），保留三明治 `(4,4,4)` + `3:1 KDA:MLA` + **收缩锚点 `0.5*(h+e)`** + **`InfiLoop`** + **单相 `IsoExpMoE`**（零参软地板差分路由 + `tot >= 4*N_r` 护栏）+ **纯净 MLA**（`muon_clip_tau=0` 热路径短路零 `O(T²)` 物化），彻底砍掉 `STARS`、`AdaLN+6D u_r`、`3-Phase`、`MLA-Read-Gate`、`4:1 GDLA`、在线 `VoI` 以及休眠 `PlanSlots` / `MTP` / `bptt_steps`（`PlanSlots`/`MTP`/`GDLA`/`VoI` 后置或归 `0.4B+` 阶段验证）。配置与前端精简为 **22 项**，健康探针新增 `h_orth_ratio`、`loop_extrap16_delta_bpb`、`grad_high_frac_50`、`[WDDM-EXT-CONTENTION]` 与 `step_record['loop_steps']`，`evaluate_bpb` 支持可选 `loop_steps` 多深度评估，新增独立后训工具 [scripts/calibrate_voi.py](scripts/calibrate_voi.py) 冻结主干拟合 514 参 `VoIHead`（零拖累预训）。
  - **50M Round-2 v2 正式完训与全量 256 行多深度实测（`runs/loop-omni-50m-extrap-20261216-225721`）**：峰值=1 几何递减 `R ∈ [1, 8]`（`decay=0.75`，实测均值 `E[R]=3.139`）100% 命中共享池 `CUDAGraph`，在本地 `RTX 4060 Ti 8GB` 零崩溃、零红线、零熔断完成 **6,400/6,400 步（209,715,200 tokens）**（3600–6400 步 6 次 `infi_gamma 偏紧` warn），总计算耗时 **`3.24 小时`（`194.6 分钟`）**，平均吞吐 **`17,961 tok/s`**（中位 `20,101`、峰值 `40,217 tok/s`），**0 次慢步（`>10s`）、0 次外部桌面抢显存**；显存全程锁死 **`1.756–2.168 GiB`**（中位 `1.857 GiB`）；`grad_norm` 中位 `0.729 / p95=1.052 / max=5.812`（`>15` 0 步）；Core MoE 24/24 全活（终盘 `max_load=1.33x`、`bmax=0.146`、`mla_pk=27.1`）。验证集 `val_bpb`（256 行，`R=4`）由 `step 400: 2.3940`（优于首轮 `2.3972`）→ `step 2000: 1.5642` → `step 5200: 1.4547` → `step 6400: 1.3489`（20% WSD 冷却净降 `-0.1058 bpb`，相对首轮固定 `R=4` `1.3334` 差 `+0.0155` 且每步少用 22% Core 算力）。终盘 `step_006400.pt` 多深度实测（256 行）：`R=1: 1.3554`（领先首轮 `-0.1872 bpb`）→ `R=2: 1.3495` → `R=3: 1.3491` → **`R=4: 1.3489`** → `R=5: 1.3489` → `R=6: 1.3490` → **`R=8: 1.3494`（`+0.0005 vs R=4`，较首轮 `+0.0371` 外推稳态提升 74 倍）** → `R=12: 1.3509` → **`R=16 (2×): 1.3534`（`+0.0045`）** → **`R=24 (3× / 96L Core): 1.3616`（`+0.0127`，仍优于首轮 `R=8` 的 `1.3705`）**。**诚实科学定位**：`91%` 深度增益集中在 `R=1→2`（`-0.0059/-0.0065`），从 `R=3` 起 `InfiLoop` 拧紧至 `gamma_R ≈ 0.044–0.066` 怠速稳态，根因为 `R=1..2` 占训练步 `48.4%` 过于偏浅叠加 `0.5*(h+e)` 每轮折半抹除前轮增量，导致外推极稳但尚未涌现 `R=2→8` 持续深算降损，为后续温和锚点/采样重心调优与非对称主逻辑+副知识库 MoE 实验确立清晰基线。
  - **独立 VoI 后训校准实测（`step_006400.pt.voi.pt`）**：采用收敛配置 `--steps 600 --max-r 8 --batch-size 4 --lr 1e-3 --eval-batches 32` 耗时 **`74.03s`** 落盘 `4,969 B`（514 参，`weights_only=True` 通过；默认 `--lr 1e-2` 因主干无归一隐态 `||h_prev|| ≈ 13.5–14.9` 过冲未收敛），内置验证 `voi_loss=0.7036 / voi_halt_acc=0.5167 / voi_gain_corr=+0.0269`；未见后半段 `65,536 tok/R` 评估显示 `P(halt>0)` 由 `R=2: 14.96%` 单调翻倍至 `R=8: 30.30%`（`mean(σ): 0.4736 → 0.4847`、`R=2 gain_corr=+0.0435`），同时定位到 token 级裸 `I(ΔL <= 0)` 低信噪比贝叶斯上限，后续需改用带正计算代价 `I(ΔL <= c)` 或窗口级期望增益。
- **全栈 NVRTC / NorMuon / CUDAGraph 深度加速**：零外依 NVRTC 内核覆盖核心融合算子（[src/fused_ops_nvrtc.py](src/fused_ops_nvrtc.py)：分块在线 Softmax CE、k=4 因果卷积+SiLU、AnchorRMSNorm）、零同步 TensorCore `mma.sync` MoE（[src/moe_nvrtc.py](src/moe_nvrtc.py)：`scatter_add_+cumsum` 替代 `bincount` + Grouped BF16 GEMM + 融合 SwiGLU）与 KDA v2 递归核（[src/kda_nvrtc.py](src/kda_nvrtc.py)：`float2` + 可配 `CKPT_STEP=8/16`，全核 `0B` local spill）；配合批量 `torch.bmm` NorMuon 与 CUDA 全组 `_fused_adamw_`（含 `adamw_ctrl wd=0.01`，[src/optim.py](src/optim.py)）、双缓冲异步预取 `AsyncCudaPrefetcher`（[src/dataloader.py](src/dataloader.py)）、微批/重算等价续训放行（[src/checkpoint.py](src/checkpoint.py)）及 WDDM 共享 `MemPool` 微步 `CUDAGraph`（[src/train.py](src/train.py)）。
- **控制台与 WebUI 深度优化**：22 项 `DEFAULT_LOOP_OMNI_PARAMS` 抽离至纯 Python [src/config.py](src/config.py)，`src.dashboard` 彻底零 `torch` 懒加载（Windows 提交内存 `1,522.7 MB → 642.4 MB`、`WorkingSet 269.1 → 43.2 MB`），对历史 34 键归档 run 看板与对比接口保持 `200` 只读零报错兼容；后端新增 `_FileLRUCache(maxsize=6)` + gzip 缓存、Windows 浮点 GPU 温度兼容、流式生成断连子进程回收、`compare.py` 时长口径统一与 `stream.py` 过期会话 `rebuild` 标记。WebUI 完成纯前端深度重构：试跑/采样/评估按钮缺省可见禁用并带原因提示，抽屉拆分为 4 个独立模块（[webui/asset-drawers.js](webui/asset-drawers.js) / [webui/encode-drawer.js](webui/encode-drawer.js) / [webui/tok-train-drawer.js](webui/tok-train-drawer.js) / [webui/train-drawer.js](webui/train-drawer.js)），克隆历史 run 时自动滤除旧 v1 键，SSE 改为 keyed 就地更新与脏标记门控，图表修复大步数栈溢出与负刻度并增加 EMA / 去尖峰控制，原生 `confirm()` 统一为暗色确认弹窗。
- **测试**：全库回归实测 **`607 passed`**（`.venv\Scripts\python.exe -m pytest -q`，`123.72s`，覆盖 30 个 `test/test_*.py`，0 失败 / 0 跳过；19 个 `webui/*.js` 0 语法错误）。

## 结构

| 位置 | 用途 |
|------|------|
| `src/` | 源码 |
| `test/` | 测试 |
| `scripts/` | 诊断探针、50M 均衡打包、独立 VoI 后训校准（`calibrate_voi.py`）与编码验证脚本 |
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
# Loop-Omni v2 外推实验配置（Arm 7b 极简纯核：峰值=1 几何递减 R ∈ [1, 8] decay=0.75, E[R]=3.11, 100% CUDAGraph, 22 项 loop_omni 参数）
.venv\Scripts\python -m src.train --config configs/loop-omni-50m-extrap.json
.venv\Scripts\python -m src.train --config configs/loop-omni-50m.json --micro-batch-size 4 --no-grad-checkpoint

# 独立后训 VoI 校准（冻结完训 Loop-Omni v2 主干，约 74s 拟合 514 参 VoIHead 并原子写出 <ckpt>.voi.pt；建议 --lr 1e-3 避开默认 1e-2 过冲）
.venv\Scripts\python scripts/calibrate_voi.py --checkpoint runs\<name>\checkpoints\step_006400.pt --steps 600 --max-r 8 --batch-size 4 --lr 1e-3 --eval-batches 32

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
