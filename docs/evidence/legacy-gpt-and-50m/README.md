# 历史基线 GPT 与 50M `Loop-Omni v0.1–v0.2.1` 冻结证据包（`legacy-gpt-and-50m`）

> **证据定位**：本目录将本地 `runs/` 中受 `.gitignore` 忽略的 **`8` 组历史正式完训目录**（4 组基线 GPT + 4 组 50M Loop-Omni 探针，其原始 `metrics.jsonl` 合计超过 `70 MB`）编程提取为单份严格可溯源的冻结摘要 JSON [`legacy_gpt_and_50m_summary.json`](legacy_gpt_and_50m_summary.json)（`30,532` 字节，零 `NaN`/`Infinity`）。所有数字均直接计算自各目录真实 `config.json`、`env.json` 与 `metrics.jsonl`，并记录每份源 `metrics.jsonl` 的字节数与 SHA-256，绝无估算或编造；受根目录 [`.gitattributes`](../../../.gitattributes) `-text` 字节锁保护。
> **关联文档与历史配置**：
> - 全量版本历程与额外离线探针记录（如 `d12-10b` 跨分片复核 / 复制探针、50M `R=1..24` 外推 / VoI 校准 / `DynPKM` 消融）：[`../../../CHANGELOG.md`](../../../CHANGELOG.md)
> - 历史规格与归档源码：[`../../../archived/docs/loop_omni_infinity_master_spec.md`](../../../archived/docs/loop_omni_infinity_master_spec.md) · [`../../../src/model.py`](../../../src/model.py) · [`../../../src/legacy/loop_omni.py`](../../../src/legacy/loop_omni.py)
> - 对应独立实验长文：[`d4-100m-bf16-vs-fp8.md`](../../experiments/01-baseline-gpt/d4-100m-bf16-vs-fp8.md) · [`d12-10b-pretrain.md`](../../experiments/01-baseline-gpt/d12-10b-pretrain.md) · [`v0.1.0-50m-and-v0.2.0-ablation11.md`](../../experiments/02-loop-omni-50m/v0.1.0-50m-and-v0.2.0-ablation11.md) · [`v0.2.0-50m-extrap-and-voi.md`](../../experiments/02-loop-omni-50m/v0.2.0-50m-extrap-and-voi.md) · [`v0.2.1-50m-dynpkm-1.5b.md`](../../experiments/02-loop-omni-50m/v0.2.1-50m-dynpkm-1.5b.md)
> - 证据总索引：[`../README.md`](../README.md)

---

## 一、归档清单与字节锁校验（`1` 份冻结摘要 JSON）

| 归档文件 | 精确字节数 | SHA-256 | 原始来源与内容说明 |
| :--- | ---: | :--- | :--- |
| [`legacy_gpt_and_50m_summary.json`](legacy_gpt_and_50m_summary.json) | `30,532` | `c75c320ce60346fca1dcccd2af21e3c7a9fffc8dda619f2e4feb78ffa5bf1f19` | 编程提取自本机 `runs/{d4-100m*,d12-200m*,d12-10b*,loop-omni-50m-*}/{config.json,env.json,metrics.jsonl}` 共 8 组真实完训实测（含步数、续训次数、有效/含重做耗时、吞吐、显存、`loop_steps` 分布、评测里程碑与源 `metrics.jsonl` SHA-256） |

---

## 二、8 组历史正式完训实测快照表（直读自 [`legacy_gpt_and_50m_summary.json`](legacy_gpt_and_50m_summary.json)）

| 阶段 | Run ID（本机 `runs/` 源目录） | 架构与计算精度 | 唯一步数 / 续训 | 有效 GPU 耗时（含重做） | 中位吞吐 (`tok/s`) | 终态 `val_bpb` | 最低 `val_bpb`（步数） |
| :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| `01-baseline-gpt` | `d4-100m-20261004-002605` | GPT `d4` (`n_embd=256`, BF16) | `3,052` / `0` | `0.58 h` (`2,070.2 s`) | `57,197.9` | `1.6236` | `1.6236` (`@3052`) |
| `01-baseline-gpt` | `d4-100m-fp8-20261004-010705` | GPT `d4` (`n_embd=256`, FP8) | `3,052` / `0` | `0.82 h` (`2,954.6 s`) | `39,515.3` | `1.6514` | `1.6514` (`@3052`) |
| `01-baseline-gpt` | `d12-200m-20261008-071607` | GPT `d12` (`n_embd=768`, BF16) | `6,104` / `0` | `2.98 h` (`10,724.9 s`) | `18,815.2` | `1.1927` | `1.1927` (`@6104`) |
| `01-baseline-gpt` | `d12-10b-20261013-013650` | GPT `d12` (`n_embd=768`, `10B tok`) | `305,176` / `18` | `158.70 h` (`162.78 h`) | `18,974.2` | **`0.9843`** | `0.9839` (`@305000`) |
| `02-loop-omni-50m` | `loop-omni-50m-20261215-161533` | `v0.1.0` `50M` (`0.21B`, 固定 `R=4`) | `6,400` / `1` | `9.09 h` (`32,713.1 s`) | `6,022.1` | `1.3334` | `1.3334` (`@6400`) |
| `02-loop-omni-50m` | `loop-omni-50m-extrap-20261216-225721` | `v0.2.0` Arm 7b (`0.21B`, `E[R]=3.139`) | `6,400` / `0` | `3.24 h` (`11,674.0 s`) | `20,100.8` | `1.3489` | `1.3489` (`@6400`) |
| `02-loop-omni-50m` | `loop-omni-50m-v21-20261217-045010` | `v0.2.1` DynPKM (`0.21B`, `E[R]=4.24`) | `6,400` / `0` | `3.47 h` (`12,487.8 s`) | `18,377.2` | `1.3529` | `1.3529` (`@6400`) |
| `02-loop-omni-50m` | `loop-omni-50m-v21-1.5b-20261217-095801` | `v0.2.1` DynPKM (`1.5B`, NVRTC v2) | `46,000` / `2` | `18.47 h` (`66,505.8 s`) | `23,777.2` | **`1.2278`** | `1.2278` (`@46000`) |

---

## 三、本地字节完整性校验命令

```powershell
# 核验本目录冻结摘要 JSON 的 SHA-256 哈希
Get-FileHash docs/evidence/legacy-gpt-and-50m/legacy_gpt_and_50m_summary.json -Algorithm SHA256
```
