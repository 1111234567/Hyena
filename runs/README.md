# `runs/` 本机实验运行目录与冻结证据晋升边界

> **目录定位**：本目录是本机训练、消融与采样的运行态输出根，存放每个实验 run 的配置快照、逐行指标流、检查点权重、采样文本与运行日志。
> **Git 跟踪红线**：根目录 [`.gitignore`](../.gitignore) 通过 `runs/*` 与 `!runs/README.md` **仅放行跟踪本说明文件**，严禁向 Git 提交任何 `.pt` / `.pth` / `.ckpt` / `.safetensors` 权重、`stdout.log` 或多 MB 逐行 `metrics.jsonl`！
> **冻结证据唯一入口**：经审核定稿并需跨机器长期可追溯的实验汇总 JSON 统一晋升至受 `.gitattributes` `-text` 字节锁与 SHA-256 保护的 [`../docs/evidence/README.md`](../docs/evidence/README.md)。

---

## 一、单个 Run 目录标准结构（本机运行态）

由 [`../src/experiment.py`](../src/experiment.py)、[`../src/loop_omni/engine/trainer.py`](../src/loop_omni/engine/trainer.py) 与 [`../src/loop_omni/engine/ablation.py`](../src/loop_omni/engine/ablation.py) 统一生成的本机目录（以下路径均受 `.gitignore` 忽略，统一用反引号标注）：

```text
runs/<run-name>/
├── intent.json            # 原始启动意图配置（用于控制台重跑 / 克隆）
├── config.json            # 经 src/config.py derive() 推导后的冻结完整配置快照
├── env.json               # 硬件、PyTorch/CUDA 版本与 NVRTC 核 0B spill 探测快照
├── job.json               # 作业自述与进程元数据（控制台三源活性补充来源）
├── metrics.jsonl          # 逐记录步追加指标流（loss / val_bpb / lr / 吞吐 / 探针遥测）
├── stdout.log / launch.log# 实时标准输出与启动日志（供控制台 SSE 增量推送）
├── samples/               # 周期或手动触发的文本采样输出
├── checkpoints/           # 原子保存的 step_*.pt / plateau_step_*.pt / latest（严禁入 Git）
└── summary.json           # 消融外壳（engine/ablation.py）产出的单臂汇总指标（可晋升候选）
```

---

## 二、`runs/` 与 `docs/evidence/` 的严格晋升边界

| 维度 | 本机运行目录 `runs/`（本目录） | 冻结研究证据 [`../docs/evidence/`](../docs/evidence/README.md) |
| :--- | :--- | :--- |
| **Git 跟踪状态** | 仅跟踪本 `runs/README.md`，其余全部被 `.gitignore` 忽略 | 全部纳入 Git，且 `.json` / `.html` 受 [`.gitattributes`](../.gitattributes) `-text` 字节锁保护 |
| **允许文件类型** | 任意运行产物（`.pt` 权重、大 `metrics.jsonl`、`stdout.log`、采样与中间快照） | 严格白名单：仅允许 `.json`（零 `NaN`/`Infinity`）、单文件离线 `.html` 与 Manifest `README.md` |
| **文档引用规范** | 现行非归档文档**严禁**使用 Markdown 链接指向 `runs/` 内部文件（统一用反引号标注，受 `check_docs.py` `G3` 门禁拦截） | 所有正式实验报告（`docs/experiments/`）与总览强链指向对应冻结 JSON 及 Manifest |
| **完整性验证** | 本地按需检查（如历史 20B 完训的 `SHA256SUMS.txt`） | 每次执行 [`../scripts/check_docs.py`](../scripts/check_docs.py)（`G6`）实时比对全部精确字节数与 64 位 SHA-256 |

---

## 三、已晋升的重点历史实验映射表

本机 `runs/` 下的核心历史实证已提取或原字节直迁至冻结证据库（原始大权重与完整 `metrics.jsonl` 继续留存本机供续训/复检）：

| 本机 `runs/` 目录（`.gitignore` 忽略） | 对应冻结证据包（Git 字节锁） | 对应正式实验报告 |
| :--- | :--- | :--- |
| `runs/v040_ablation_500m/`（RTX 5090 500M 九臂终验） | [`../docs/evidence/v040-ablation-500m/README.md`](../docs/evidence/v040-ablation-500m/README.md)（9 份原字节 `summary.json`） | [`v0.4.0-500m-tier1-plan-a-evolution.md`](../docs/experiments/04-loop-omni-v0.4.0/v0.4.0-500m-tier1-plan-a-evolution.md) · [`v0.4.0-500m-geo-single-pyramid-seal.md`](../docs/experiments/04-loop-omni-v0.4.0/v0.4.0-500m-geo-single-pyramid-seal.md) |
| `runs/ablate_v040_efficiency/` 与 `runs/ablate_v040_kda_fixed/` | [`../docs/evidence/v040-efficiency-wave1-wave2/README.md`](../docs/evidence/v040-efficiency-wave1-wave2/README.md)（6 份原字节 JSON） | [`v0.4.0-wave1-wave2-efficiency-and-kda.md`](../docs/experiments/04-loop-omni-v0.4.0/v0.4.0-wave1-wave2-efficiency-and-kda.md) · [`v0.4.0-phase3a-sleep-teacher-jvp.md`](../docs/experiments/04-loop-omni-v0.4.0/v0.4.0-phase3a-sleep-teacher-jvp.md) |
| `runs/loop-omni-200m-v0.3.0-20b/` | [`../docs/evidence/v030-200m-20b/README.md`](../docs/evidence/v030-200m-20b/README.md)（配置 + 41 点曲线与 33 文件哈希摘要） | [`v0.3.0-200m-20b-multimodal.md`](../docs/experiments/03-loop-omni-v0.3.0/v0.3.0-200m-20b-multimodal.md) |
| `runs/d4-100m*`、`d12-200m*`、`d12-10b*` 与 `loop-omni-50m-*`（8 组） | [`../docs/evidence/legacy-gpt-and-50m/README.md`](../docs/evidence/legacy-gpt-and-50m/README.md)（统一冻结摘要 JSON） | [`d4-100m-bf16-vs-fp8.md`](../docs/experiments/01-baseline-gpt/d4-100m-bf16-vs-fp8.md) · [`d12-10b-pretrain.md`](../docs/experiments/01-baseline-gpt/d12-10b-pretrain.md) · [`v0.2.1-50m-dynpkm-1.5b.md`](../docs/experiments/02-loop-omni-50m/v0.2.1-50m-dynpkm-1.5b.md) |

---

## 四、新实验晋升标准流程

1. 仅从 `runs/<exp>/` 中选取不含大张量与 `NaN`/`Infinity` 的终态汇总 JSON（或用确定性脚本从 `metrics.jsonl` 提取轻量里程碑摘要），以 `shutil.copy2` 或原子 UTF-8 JSON 写入 `docs/evidence/<new-pack>/`。
2. 在 `docs/evidence/<new-pack>/README.md` 登记每份归档 JSON 的精确字节数与 64 位 SHA-256，并将新包链接登记进 [`../docs/evidence/README.md`](../docs/evidence/README.md) 及 [`../scripts/check_docs.py`](../scripts/check_docs.py) 的 `REQUIRED` 列表。
3. 运行 `.\.venv\Scripts\python.exe -B scripts/check_docs.py --verbose docs/evidence` 确认 `G6` 0 错全绿后再提交。
