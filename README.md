# model-training

从零自写的 LLM 模型训练平台（PyTorch）——参考开源实现，主体自写。

## 状态

基座期 1/2 已落地：配置系统、数据管线、基线 GPT、训练循环、评估（bpb）、检查点与续训、采样入口、测试与控制台；`d4-100m` / `d12-200m` / `d12-10b`（10B tokens，305,176 步，val bpb 0.9843）正式训练均已跑通完成（终版产物见 `runs/`）。另已完成自实现 byte-level BPE / 两阶段 SuperBPE 分词器与两版正式词表（`assets/tokenizer/bpe-32k/` 与 `assets/tokenizer/superbpe-64k/`：65,536 词表 / `t=57,344` 跨词合并 / 单数字隔离 / 256 原生控制槽 / BPE-Dropout / 100M 去官话多域语料训练）、支持 `.jsonl` / `.jsonl.gz` / `.parquet` + MNBVC 的批量编码工具（`src/tok_encode.py`，多进程 `--pin`），以及 **`Loop-Omni-∞ 50M` 本地代理全栈加固版**（[configs/loop-omni-50m.json](configs/loop-omni-50m.json)：`(4,4,4)` 三明治 + 3:1 `KDA:MLA` + 因子化 `4:1 GDLA` 与 C3 文档块对角掩码 + 有界零初 AdaLN + `InfiLoop` 双保险 + 可选持久计划槽 `P_c` + `IsoExp 6/24 MoE` 真物理 3-Phase + 5 组白名单 `NorMuon` 与无同步 `MLA MuonClip` + 三层结构健康探针与自动熔断 + 零溢出 `NVRTC CUDA C++ KDA` 核函数 [src/kda_nvrtc.py](src/kda_nvrtc.py)，并经切块交错五门禁产出 `268.4M` tokens 四域均衡编码分片 `data/derived/loop-omni-50m-mix-bpe-65536-6f668b5f/`）。控制台为流程导航工作台（暗室仪表盘方案）：左侧四步导航、顶部全局状态与「正在运行」活跃条、数据源分桶占比与原文抽样预览、分词实验室（实时试切 + 双词表对比）及预训练记录 / 详情 / 对比视图；发起与低频管理走抽屉（已兼容 `loop_omni` 与 `normuon`）。测试全绿（325 项）。

## 结构

| 位置 | 用途 |
|------|------|
| `src/` | 源码 |
| `test/` | 测试 |
| `scripts/` | 诊断探针与编码验证脚本 |
| `configs/` | 训练配置（JSON） |
| `assets/` | 静态资产（玩具语料、词表等） |
| `runs/` | 训练输出（运行数据，不进版本控制） |
| `console/` | 控制台运行时状态（数据源登记 / 队列，不进版本控制） |
| `webui/` | 训练控制台前端（静态，零依赖） |
| `start.ps1` | 控制台单实例启动脚本（端口占用探测与确认重启） |
| `docs/` | 下一代架构规划规格书（暂定总纲：[Loop-Omni-∞ 8.3B-A1.3B](docs/loop_omni_infinity_master_spec.md)） |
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
.venv\Scripts\python -m src.train --config configs/smoke-d4.json
.venv\Scripts\python -m src.train --config configs/loop-omni-50m.json

# 生成 50M 四域均衡 SuperBPE-64k 编码分片（~268M tokens，自然切块 + 文档级交错 + 五道门禁审计）
.venv\Scripts\python scripts/prepare_50m_mix.py --workers 8 --overwrite

# 续训 / 延长（从 run 目录最新检查点继续；意图从 run 目录的 intent.json 读取——
# 修改 total_tokens 后续训即为计划延长：同一 run 追加接管段继续训练）
.venv\Scripts\python -m src.train --run-dir runs\<name> --resume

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
