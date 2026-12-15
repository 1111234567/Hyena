# model-training

从零自写的 LLM 模型训练平台（PyTorch）——参考开源实现，主体自写。

## 状态

基座期 1/2 已落地：配置系统、数据管线、基线 GPT、训练循环、评估（bpb）、检查点与续训、采样入口、测试与控制台；测试全绿（288 项），d4-100m / d12-200m / d12-10b（10B tokens，305,176 步，val bpb 0.9843）正式训练均已跑通完成（终版产物见 `runs/`）。另已完成自实现 byte-level BPE / 两阶段 SuperBPE 分词器与两版正式词表（`assets/tokenizer/bpe-32k/` 与 `assets/tokenizer/superbpe-64k/`：65,536 词表 / `t=57,344` 跨词合并 / 单数字隔离 / 256 原生控制槽 / BPE-Dropout / 100M 去官话多域语料训练），以及支持 `.jsonl` / `.jsonl.gz` / `.parquet` + MNBVC 的批量编码工具（`src/tok_encode.py`，多进程，支持全核 `--pin`；可从控制台发起 / 停止 / 续编）。控制台为流程导航工作台（暗室仪表盘方案）：左侧四步导航（数据准备 / 词表 / 预训练 / 后训练）、顶部全局状态（磁盘 / 资源 / GPU / 通知铃铛）与「正在运行」活跃条（含词表训练分阶段进度）、主区支持数据源分桶占比与原文抽样预览、分词实验室（实时试切 + 双词表对比）及预训练记录 / 详情 / 对比视图（勾选 ≥2 个），右侧为训练队列栏；发起与低频管理走抽屉（含 64k SuperBPE 一键预设与多桶勾选）。数据供给为服务端推送（per-客户端消息序列 + 统一 gzip 管线——切页零请求、打开详情零请求、断线按缺口续推）。数据装载为文档流顺序切窗（零丢弃、位置精确恢复）；训练支持计划延长——修改 intent 的 total_tokens 后续训即为「追加接管段」（同一 run 继续训练）。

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

# 训练（冒烟配置；产物写到 runs/）
.venv\Scripts\python -m src.train --config configs/smoke-d4.json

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
