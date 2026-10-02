# model-training

从零自写的 LLM 模型训练平台（PyTorch）——参考开源实现，主体自写。

## 状态

基座期 1/2 已落地：配置系统、数据管线、基线 GPT、训练循环、评估（bpb）、测试与控制台；测试全绿（99 项），冒烟训练通过（产物见 `runs/`）。另已完成自实现 byte-level BPE 分词器与首个正式词表（`assets/tokenizer/bpe-32k/`，基于 SkyPile-150B 语料），以及批量编码工具（`src/tok_encode.py`，多进程；可从控制台发起 / 停止 / 续编）。控制台已升级为项目驾驶舱：总览（流水线状态 / 活跃作业 / 数据资产 / 磁盘）、数据（数据源登记 / 编码产物管理 / 词表）、训练（run 详情与控制）。

## 结构

| 位置 | 用途 |
|------|------|
| `src/` | 源码 |
| `test/` | 测试 |
| `configs/` | 训练配置（JSON） |
| `assets/` | 静态资产（玩具语料、词表等） |
| `runs/` | 训练输出（运行数据，不进版本控制） |
| `webui/` | 训练控制台前端（静态，零依赖） |
| `model-training.md` | 主文档（设计 + 现状） |
| `CHANGELOG.md` | 版本历程 |

## 命令

```powershell
# 环境：Python 3.14 venv（.venv）；torch 从官方 CUDA 频道安装
.venv\Scripts\python -m pip install torch --index-url https://download.pytorch.org/whl/cu130
.venv\Scripts\python -m pip install numpy pytest

# 测试
.venv\Scripts\python -m pytest

# 训练（冒烟配置；产物写到 runs/）
.venv\Scripts\python -m src.train --config configs/smoke-d4.json

# 训练 BPE 词表（例：SkyPile 分片、10M 字符；产物写到 assets/tokenizer/）
.venv\Scripts\python -m src.tok_train --corpus <语料路径或目录> --vocab-size 32768 --max-chars 10000000 --out assets/tokenizer/bpe-32k

# 批量编码（jsonl → uint16 token ids；多进程并行；默认输出 data/derived/<语料名>-<指纹>/）
.venv\Scripts\python -m src.tok_encode --input <语料路径或目录> --workers 8

# 控制台（本地打开 http://127.0.0.1:8901）
#   总览：流水线状态 / 活跃作业 / 数据资产 / 磁盘 / 最近训练
#   数据：数据源登记 / 编码产物（发起 / 停止 / 续编 / 删除）/ 词表
#   训练：run 详情（曲线 / 采样 / 日志）/ 新建 / 停止 / 强杀 / 重跑 / 删除 / 配置库
.venv\Scripts\python -m src.dashboard
```
