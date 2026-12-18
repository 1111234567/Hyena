# model-training

从零自写的 LLM 模型训练平台（PyTorch）——参考开源实现，主体自写。Loop-Omni 模型版本标签统一采用 `0.x.x`（当前 `v0.2.1`，对应原 v2.1）。

## 状态

基座期 1/2 已落地：配置系统、数据管线、基线 GPT、Loop-Omni 模型族、训练循环、评估（bpb）、检查点与续训、采样/生成入口、测试与控制台。已完成多阶段正式预训练里程碑（终版产物见 `runs/`）：

| 阶段 / 模型 | 参数量（非词表） | 训练预算 / 步数 | 耗时 / 吞吐 | 验证集 `val_bpb` (`R=4`) | 循环深度 `R1→4` / 外推 `R=24` | 关键结论 |
|---|---|---|---|---|---|---|
| `d12-10b` (基线 GPT) | 135M | 10.0B / 305,176 步 | 158.70h / 17,503 tok/s | `0.9843` (32k BPE 新闻) | — | 基座长训验收完结 |
| `Loop-Omni 50M v0.1.0` | 51.67M (34.90M) | 0.21B / 6,400 步 | 9.09h / 12,973 tok/s(后半) | `1.3334` (旧 50M 混合) | `+0.2092` / `R=8: 1.3705` | 固定 `R=4`；事后定位正交膨胀过冲 |
| `Loop-Omni 50M v0.2.0` | 51.48M (34.70M) | 0.21B / 6,400 步 | 3.24h / 17,961 tok/s | `1.3489` (旧 50M 混合) | `+0.0065` / `1.3616` | Arm 7b 极简纯核；外推稳 74× 但 `R≥3` 怠速 |
| `Loop-Omni 50M v0.2.1 @ 0.21B` | 47.89M (31.11M) | 0.21B / 6,400 步 | 3.62h / 16,775 tok/s | `1.3529` (旧 50M 混合) | `+0.0120` / `1.3591` | DynPKM + 非对称 MoE；100% 槽活、`R=24` 胜 v0.2.0 |
| **`Loop-Omni 50M v0.2.1 @ 1.5B`** | **47.89M (31.11M)** | **1.507B / 46,000 步** | **18.71h / 24,567 tok/s(1.69×)** | **旧50M `1.2071` (`R=5: 1.2069`)<br>1.5B `1.2278`** | **`+0.0302` (2.5×) / `1.2326`** | **同口径 `-0.1458 bpb`；DynPKM 消融 `+0.0155/+0.0163/+0.0169`；50M 探针收官** |

- **分词与语料管线**：自实现 byte-level BPE / 两阶段 SuperBPE 分词器与两版正式词表（`assets/tokenizer/bpe-32k/` 与 `assets/tokenizer/superbpe-64k/`：65,536 词表 / `t=57,344` 跨词合并 / 单数字隔离 / 256 原生控制槽 / 5% BPE-Dropout / 100M 去官话多域语料训练）、支持 `.jsonl` / `.jsonl.gz` / `.parquet` + MNBVC 的多进程编码工具（`src/tok_encode.py`、`--pin`），以及 [`scripts/prepare_50m_mix.py`](scripts/prepare_50m_mix.py)（自然切块 + 256 槽蓄水池文档级交错 + 五道 `mix_manifest.json` 门禁），已产出 `268.4M` tokens（`data/derived/loop-omni-50m-mix-bpe-65536-6f668b5f/`）与 **`1.60B` tokens**（`data/derived/loop-omni-1.5b-mix-bpe-65536-6f668b5f/`，`1,600,034,021` tokens / 32 分片 / `2.991 GB`，五道门禁全过）两套四域均衡（40% 中 / 30% 英 / 18% 代码 / 12% 数学）编码语料包。
- **`Loop-Omni v0.2.1`（`DynPKM` + Core 非对称 MoE）与 50M 0.21B / 1.5B 双阶段完训归档（[`configs/loop-omni-50m-v0.2.1.json`](configs/loop-omni-50m-v0.2.1.json)、[`configs/loop-omni-50m-v0.2.1-1.5b.json`](configs/loop-omni-50m-v0.2.1-1.5b.json)）**：
  - **架构定版（[`src/loop_omni.py`](src/loop_omni.py) `1,838` 行，`47,886,822` 参数 / `31,109,606` 非词表 / `316` 权重键 / 32 键白名单）**：引入 `DynPKM` 双层动态离散记忆（Prelude + 每圈 Core，2 头 `128×128=16,384` 槽、`val_dim=384, topk=8`、因果 EMA 查询去中心化 `q_mean_pre/core`、两级 `tanh` 无辅损偏置路由、`[rms_norm(h), dh]` 门控 + 第 6 优化器组 `adamw_mem_table` `5× adamw_lr = 5e-3, wd=0`）、Core 非对称主副逻辑 MoE（`512` 宽共享主逻辑 + `12×128` 窄路由副逻辑 + 不归一化门控 `moe_core_unnorm_gate=True`）、正交锚点阻尼 `anchor_orth_decay=0.55`、`infi_unit_d1=True`（`infi_beta=0.88`）与对称深度采样 `peak=4 [1, 8]`（`decay=0.72, E[R]=4.24`）。
  - **0.21B 阶段（`runs/loop-omni-50m-v21-20261217-045010`〔原目录名〕）**：`6,400` 步（`3.62h`，`vram_res 1.178–1.445 GiB`，0 告警），旧 50M 256 行验证集 `val_bpb` 终盘 **`1.3529`**（`R=1: 1.3649 / R=4: 1.3529 / R=8: 1.3534 / R=16: 1.3559 / R=24: 1.3591`，`R1→4 = +0.0120`，`R=24` 优于 v0.2.0 `1.3616`），`DynPKM` 100% 槽活跃。
  - **1.5B 阶段（`runs/loop-omni-50m-v21-1.5b-20261217-095801`〔原目录名〕）**：`46,000` 步（`1,507,328,000` tokens / `epoch 0`，总 GPU 耗时 **`18.71h`**，加速续训段 38,686 步真实墙钟 **`24,567 tok/s` / `1.69×`**，`vram_res <= 2.750 GiB`，46 次探针 0 告警）：旧 50M 验证集严测 **`R=4: 1.2071`（`R=5: 1.2069`）**，同口径暴降 **`-0.1458 bpb`**（`R=1: 1.2373 / R=8: 1.2074 / R=16: 1.2142 / R=24: 1.2326`，`R1→4 = +0.0302` 翻 2.5 倍且 `R=24` 仍严胜 `R=1`）；1.5B 验证集终盘 **`1.2278`**（`R=5: 1.2277`，退火段 36k→46k 净降 `-0.1439 bpb`）；`zero_DynPKM` 关断消融使 `R=1/4/8` 恶化 **`+0.0155 / +0.0163 / +0.0169 bpb`**，实锤 `DynPKM` 因果增益（纯净 32K 窗 `99.19%` 槽活跃，`g_core` 随循环单调升至 `0.3954`）。**诚实容量结论**：常规温度英文已成段、中文显著改善，但低温度下 31M 非词表/`d=256` 容量墙明显且极少数单槽 `107.5×` 轻度热点待放大版微调 `slot_bias`；50M 探针圆满完成使命，下一步放大主干宽度（`300M–1B`, `d=768–1024`）。
- **`Loop-Omni v0.1.0 / v0.2.0` 历史完训归档**：首轮 v0.1.0（`runs/loop-omni-50m-20261215-161533`，`51,673,470` 参，6,400 步 `9.09h`，固定 `R=4` `val_bpb=1.3334`）与 11 组 GPU 消融产出的 v0.2.0 Arm 7b 极简纯核（`runs/loop-omni-50m-extrap-20261216-225721`，`51,478,244` 参，6,400 步 `3.24h`，`R=4: 1.3489 / R=8: 1.3494 / R=24: 1.3616` + 独立后训 VoI `step_006400.pt.voi.pt`）均已完整归档并由看板只读兼容（详载 [`CHANGELOG.md`](CHANGELOG.md)）。
- **4 模块零外依 NVRTC v2 / 6 组 NorMuon / 选择性重算与 CUDAGraph 全栈加速**：全栈 4 个零外依 NVRTC `.cubin` 模块（全核 `0B` local spill、100% 数学等价、`CUDAGraph` 与 `--resume` 兼容）覆盖 [`src/pkm_nvrtc.py`](src/pkm_nvrtc.py)（新建，14 核 5 原语全融合）、[`src/moe_nvrtc.py`](src/moe_nvrtc.py)（v2，29 核：零原子稳定计数排序/重排/反重排融合 `y_shared`、16B-XOR+`cp.async`+`ldmatrix.x4` 消 bank 冲突、Split-K `dw`、SMEM 融合路由/6× 稀疏反向、Shared FFN 打包单 GEMM 与 `persistent=False` BF16 影子）、[`src/kda_nvrtc.py`](src/kda_nvrtc.py)（v2，8 核：L2 `atomicAdd` 反向、`19,200 B` SMEM 达 `sm_89` `5 blks/SM`、前后融合与 bool `reset_mask` 零拷贝）及 [`src/fused_ops_nvrtc.py`](src/fused_ops_nvrtc.py)（v2，30 核〔BF16/FP32 14 模块 60 实例化〕：64k Vocab-Tiled L2 CE 消 `10.7 GB/步` DRAM、Core 胶水 3 核、RMSNorm v2 0-sync 反向与 NorMuon 融合核）；配合 [`src/optim.py`](src/optim.py)（6 组白/黑名单 `NorMuon`、`baddbmm` Polar Express + 合并转置桶 + 折叠 `grad_scale` 梯度裁剪 + `_foreach_zero_`）、[`src/dataloader.py`](src/dataloader.py)（4 缓冲异步预取 + `_prefix_hash` 缓存）、[`src/train.py`](src/train.py)（WDDM 多 `R` 共享池 `CUDAGraph`、选择性激活重算 **`--ckpt-mode {all,kda,deep3,kda+deep3,none}`** 与异步双槽 CUDA Event 计时）及 [`src/evaluate.py`](src/evaluate.py)（整批融合 CE 评估提速 **`8.5×`**，`16.44s → 1.92s`）。RTX 4060 Ti 8GB 冠军档 `micro=8 + --ckpt-mode kda+deep3` 达稳态 `1,287.5 ms/步`（真实墙钟 **`24,567 tok/s`**，较基线 `15,229 tok/s` 提速 **`1.69×`**，`vram_res <= 2.750 GiB`）。
- **控制台与 WebUI 深度优化**：**32 项** `DEFAULT_LOOP_OMNI_PARAMS` 位于纯 Python [`src/config.py`](src/config.py)，`src.dashboard` 彻底零 `torch` 懒加载（Windows 提交内存 `1,522.7 MB → 642.4 MB`、`WorkingSet 269.1 → 43.2 MB`），对历史 34 键 / 22 键归档 run 看板与对比接口保持 `200` 只读零报错兼容；后端支持 `_FileLRUCache(maxsize=6)` + gzip 缓存、Windows 浮点 GPU 温度兼容、流式生成断连子进程回收与 `stream.py` 过期会话 `rebuild` 标记；WebUI 拆分 4 个独立抽屉模块（[`webui/asset-drawers.js`](webui/asset-drawers.js) / [`webui/encode-drawer.js`](webui/encode-drawer.js) / [`webui/tok-train-drawer.js`](webui/tok-train-drawer.js) / [`webui/train-drawer.js`](webui/train-drawer.js) 同步 32 键表单与克隆滤旧），SSE keyed 原位更新、Chart EMA/去尖峰与暗色确认弹窗。
- **测试**：全库共 **33 个 `test/test_*.py`**（新增 [`test/test_moe_nvrtc_v2.py`](test/test_moe_nvrtc_v2.py)、[`test/test_pkm_kda_nvrtc.py`](test/test_pkm_kda_nvrtc.py)、[`test/test_train_optim_speed.py`](test/test_train_optim_speed.py)）；设 `RUN_GPU_TESTS=1` 全量含 GPU 回归实测 **`685 passed`**（`117.11s`，0 失败 / 0 跳过；默认未设环境变量时 **`676 passed, 9 skipped`**，`114.17s`；19 个 `webui/*.js` 0 语法错误）。

## 结构

| 位置 | 用途 |
|------|------|
| `src/` | 核心源码（模型 `model.py`/`loop_omni.py`，4 模块零外依 NVRTC v2 `pkm_nvrtc.py`/`moe_nvrtc.py`/`kda_nvrtc.py`/`fused_ops_nvrtc.py`，训练/优化/评估/控制台后端） |
| `test/` | 全库 33 套测试（含新增 `test_moe_nvrtc_v2.py`、`test_pkm_kda_nvrtc.py`、`test_train_optim_speed.py`） |
| `scripts/` | 诊断探针、四域均衡打包（`prepare_50m_mix.py`，支持 268M / 1.60B）、独立 VoI 后训校准（`calibrate_voi.py`）与编码验证脚本 |
| `configs/` | 训练配置 JSON（含 `loop-omni-50m-v0.2.1.json`、`loop-omni-50m-v0.2.1-1.5b.json`、`loop-omni-50m-extrap.json`、`loop-omni-50m.json`、`d12-10b.json`、`smoke-d4.json` 等） |
| `assets/` | 静态资产（玩具语料、32k BPE 与 64k SuperBPE 词表等） |
| `runs/` | 训练输出（运行数据，不进版本控制） |
| `console/` | 控制台运行时状态（数据源登记 / 队列，不进版本控制） |
| `webui/` | 训练控制台前端（静态，零依赖，32 键 Loop-Omni 表单同步） |
| `start.ps1` | 控制台单实例启动脚本（端口占用探测与确认重启） |
| `docs/` | 下一代架构规划规格书（`v0.1.0–v0.2.1` 演进与 `8.3B` MLA 总纲：[Loop-Omni-∞ 8.3B-A1.3B](docs/loop_omni_infinity_master_spec.md)；下一代 `v0.3.0` 200M 全原生全模态设计定稿：[Loop-Omni v0.3.0 Spec](docs/loop_omni_v0.3.0_spec.md)） |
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
# Loop-Omni v0.2.1 50M 0.21B / 1.5B 正式配置（32 键白名单，DynPKM + 非对称 MoE，推荐冠军档 micro=8 + kda+deep3）
.venv\Scripts\python -m src.train --config configs/loop-omni-50m-v0.2.1.json --micro-batch-size 8 --ckpt-mode kda+deep3
.venv\Scripts\python -m src.train --config configs/loop-omni-50m-v0.2.1-1.5b.json --micro-batch-size 8 --ckpt-mode kda+deep3
# 历史 v0.2.0 外推实验配置（Arm 7b 极简纯核，R ∈ [1, 8] decay=0.75）
.venv\Scripts\python -m src.train --config configs/loop-omni-50m-extrap.json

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
