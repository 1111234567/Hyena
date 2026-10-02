# model-training

从零自写的 LLM 训练项目（PyTorch）——参考开源实现，主体自写。

## 状态

基座期 1/2 已落地：配置系统、数据管线（byte 级）、基线 GPT、训练循环、评估（bpb）、测试与本地监控面板（`webui/`）；测试全绿（48 项），冒烟训练通过（产物见 `runs/`）。另已完成自实现 byte-level BPE 分词器与首个正式词表（`assets/tokenizer/bpe-32k/`，基于 SkyPile-150B 语料）。

## 结构

| 位置 | 用途 |
|------|------|
| `src/` | 源码 |
| `test/` | 测试 |
| `configs/` | 实验配置（JSON） |
| `assets/` | 静态资产（玩具语料等） |
| `runs/` | 训练输出（运行数据，不进版本控制） |
| `webui/` | 监控面板前端（静态） |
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

# 监控面板（本地打开 http://127.0.0.1:8901）
.venv\Scripts\python -m src.dashboard
```
