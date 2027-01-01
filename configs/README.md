# `configs/` 现役训练配置与历史归档指针

> **目录定位**：本目录仅保留当前现役的 **`4` 份训练意图配置 JSON**，全部严格遵循 [`../src/config.py`](../src/config.py) 的“意图（intent）→ 推导（derive）→ 快照（config.json）”三段式契约，且必须包含顶层 `model` 与 `train` 字典键（由 [`../scripts/check_docs.py`](../scripts/check_docs.py) 门禁 `G5` 自动核验）。
> **历史归档**：已封存的 GPT 基线、50M `v0.1–v0.2.1` 及 200M `v0.3.0` 全部 `14` 份配置位于 `../archived/configs/`（下文第二节逐份索引）。
> **关联入口**：[`../src/config.py`](../src/config.py) · [`../docs/loop_omni_v0.4.0_spec.md`](../docs/loop_omni_v0.4.0_spec.md) · [`../docs/design.md`](../docs/design.md) · [`../data/README.md`](../data/README.md)

---

## 一、现役训练配置清单（`4` 份 `.json`）

| 配置文件 | 架构与核心维度 | 预算与推导步数 | 优化器与调度 | 数据形态与默认语料路径 | 典型用途 |
| :--- | :--- | :--- | :--- | :--- | :--- |
| [`loop-omni-200m-v0.4.0-20b.json`](loop-omni-200m-v0.4.0-20b.json) | `loop_omni_v4`（`3+4+1` 单金字塔，`d=512`，`H=8`，`d_h=64`，`T=4096` + `32k` 长书 25% 混训；含 `A0_stat`/`A0_copy`/`multi_lane`/`kda_carry` 与自适应 L2 章页） | `19,999,948,800 tok`（`40,690` 步，`batch_tokens=491,520`，`micro=8`） | `normuon` + `wsd`（`lr=0.008`，`bf16`，DDP BF16 梯度压缩） | `mm_v3`（`data/derived/loop-omni-v0.4.0-books-mm` + `data/derived/loop-omni-v0.4.0-sleep-books`） | `v0.4.0` 200M 级（封板总唯一参 `211,830,213`）云端 20B 正式预训练主配置，亦为 [`../scripts/run_v040_cloud_ablation.py`](../scripts/run_v040_cloud_ablation.py) 的基础模板 |
| [`loop-omni-200m-v0.4.0-smoke.json`](loop-omni-200m-v0.4.0-smoke.json) | `loop_omni_v4`（同 `200M` 结构：`d=512`，`H=8`，`d_h=64`，窗口缩至 `T=1024`，`enable_multimodal=true`） | `2,097,152 tok`（`256` 步，`batch_tokens=8,192`，`micro=1`） | `normuon` + `wsd`（`lr=0.008`，`bf16`） | `mm_v3`（`data/derived/loop-omni-v0.3.0-smoke-mm`） | 200M `v0.4.0` 全原生多模态端到端快速冒烟、核函数 0B spill 与断点续训联调 |
| [`loop-omni-50m-v0.4.0-local.json`](loop-omni-50m-v0.4.0-local.json) | `loop_omni_v4`（50M 本地代理：`d=256`，`H=4`，`d_h=64`，`T=1024`，`kda_rank=64`，`E_core=32`，`pkm_grid=128`，纯文本） | `209,715,200 tok`（`12,800` 步，`batch_tokens=16,384`，`micro=4`） | `normuon` + `wsd`（`lr=0.008`，`bf16`） | `bpe`（`data/derived/loop-omni-50m-mix-bpe-65536-6f668b5f`） | 单卡 RTX 4060 Ti 16 GB 本地 50M 代理快速消融与验证，亦为 [`../scripts/ablate_v050_50m.py`](../scripts/ablate_v050_50m.py) 的默认基线模板 |
| [`smoke-d4.json`](smoke-d4.json) | `gpt`（极简 4 层基线：`d=256`，`H=2`，`d_h=128`，`T=512`） | `8,388,608 tok`（`1,024` 步，`batch_tokens=8,192`，`micro=8`） | `adamw` + `linear`（`lr=0.003`，`bf16`） | `byte`（`assets/toy-corpus.txt`，零外部语料依赖） | 零语料准备的训练底座、控制台与 CI 极速冒烟配置（不存检查点 `save_every=-1`） |

> **运行路径提示**：上表中的 `data/derived/...` 为本机派生语料约定路径（受 `.gitignore` 忽略），首次在新机跑通前请参照 [`../data/README.md`](../data/README.md) 与 [`../scripts/README.md`](../scripts/README.md) 构建或软链对应分片目录。

---

## 二、历史归档配置索引（`../archived/configs/`，共 `14` 份只读 JSON）

所有历史实验对应配置均原样保留在 `archived/configs/`，供追溯与复现：

| 阶段 | 归档配置文件 | 架构与规模 | 对应实验报告 |
| :--- | :--- | :--- | :--- |
| **01 基线 GPT**（4） | [`d4-100m.json`](../archived/configs/d4-100m.json) · [`d4-100m-fp8.json`](../archived/configs/d4-100m-fp8.json) · [`d12-200m.json`](../archived/configs/d12-200m.json) · [`d12-10b.json`](../archived/configs/d12-10b.json) | `gpt`：`d4`（`100M tok` BF16 vs FP8）、`d12`（`200M` / `10B tok` `305,176` 步） | [`d4-100m-bf16-vs-fp8.md`](../docs/experiments/01-baseline-gpt/d4-100m-bf16-vs-fp8.md) · [`d12-10b-pretrain.md`](../docs/experiments/01-baseline-gpt/d12-10b-pretrain.md) |
| **02 50M `v0.1–v0.2.1`**（4） | [`loop-omni-50m.json`](../archived/configs/loop-omni-50m.json) · [`loop-omni-50m-extrap.json`](../archived/configs/loop-omni-50m-extrap.json) · [`loop-omni-50m-v0.2.1.json`](../archived/configs/loop-omni-50m-v0.2.1.json) · [`loop-omni-50m-v0.2.1-1.5b.json`](../archived/configs/loop-omni-50m-v0.2.1-1.5b.json) | `loop_omni`：`d=240`，`T=1024`，`0.21B`（`6,400` 步）至 `1.5B tok`（`46,000` 步） | [`v0.1.0-50m-and-v0.2.0-ablation11.md`](../docs/experiments/02-loop-omni-50m/v0.1.0-50m-and-v0.2.0-ablation11.md) · [`v0.2.0-50m-extrap-and-voi.md`](../docs/experiments/02-loop-omni-50m/v0.2.0-50m-extrap-and-voi.md) · [`v0.2.1-50m-dynpkm-1.5b.md`](../docs/experiments/02-loop-omni-50m/v0.2.1-50m-dynpkm-1.5b.md) |
| **03 200M `v0.3.0`**（6） | [`loop-omni-200m-v0.3.0-smoke.json`](../archived/configs/loop-omni-200m-v0.3.0-smoke.json) · [`loop-omni-200m-v0.3.0-p1a.json`](../archived/configs/loop-omni-200m-v0.3.0-p1a.json) · [`loop-omni-200m-v0.3.0-p1b.json`](../archived/configs/loop-omni-200m-v0.3.0-p1b.json) · [`loop-omni-200m-v0.3.0-p2.json`](../archived/configs/loop-omni-200m-v0.3.0-p2.json) · [`loop-omni-200m-v0.3.0-50b.json`](../archived/configs/loop-omni-200m-v0.3.0-50b.json) · [`loop-omni-200m-v0.3.0-50b-fp8.json`](../archived/configs/loop-omni-200m-v0.3.0-50b-fp8.json) | `loop_omni_v3`：`d=512`，`T=1024/4096`，`P1a/P1b/P2`（`1.5B`）与 `50B`（BF16/FP8；实训收官 `20B`） | [`v0.3.0-200m-20b-multimodal.md`](../docs/experiments/03-loop-omni-v0.3.0/v0.3.0-200m-20b-multimodal.md) · [`archived/docs/loop_omni_v0.3.0_spec.md`](../archived/docs/loop_omni_v0.3.0_spec.md) |

---

## 三、配置静态推导自检命令

```powershell
# 零 torch 校验全部 4 份现役 JSON 能否无错通过 derive()
.\.venv\Scripts\python.exe -B -c "import json; from pathlib import Path; from src.config import derive; [print(p.name, '-> steps=', derive(json.loads(p.read_text('utf-8'))).train.num_steps) for p in sorted(Path('configs').glob('*.json'))]"
```
