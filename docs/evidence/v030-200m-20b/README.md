# `Loop-Omni v0.3.0` 200M 原生三模态 20B 完训冻结证据包（`v030-200m-20b`）

> **证据定位**：本目录归档 `Loop-Omni v0.3.0`（`198.98M` 参 / `~36M` 激活）在 `5×RTX 5090` BF16 DDP 下完成 **`20.0B tok`（`40,690` 步，`18.33 h`）正式预训练**的冻结证据：原字节直迁 `config.json`、`intent.json`、`env.json` 3 份运行元信息，并由本机 `runs/loop-omni-200m-v0.3.0-20b/metrics.jsonl`（`13.82 MB`）与 `SHA256SUMS.txt`（`33` 份产物）编程提取精简冻结摘要 [`v030_20b_summary.json`](v030_20b_summary.json)（零 `NaN`/`Infinity`）。全部 JSON 均受根目录 [`.gitattributes`](../../../.gitattributes) `-text` 字节锁保护。
> **关联文档与源码**：
> - `v0.3.0` 历史设计规格书（只读归档）：[`../../../archived/docs/loop_omni_v0.3.0_spec.md`](../../../archived/docs/loop_omni_v0.3.0_spec.md) · 已归档源码：[`../../../src/legacy/loop_omni_v3.py`](../../../src/legacy/loop_omni_v3.py) · [`../../../src/legacy/kda_plus_nvrtc.py`](../../../src/legacy/kda_plus_nvrtc.py) · [`../../../src/legacy/slot_mha_nvrtc.py`](../../../src/legacy/slot_mha_nvrtc.py)
> - 版本历程：[`../../../CHANGELOG.md`](../../../CHANGELOG.md)
> - 对应独立实验长文：[`v0.3.0-200m-20b-multimodal.md`](../../experiments/03-loop-omni-v0.3.0/v0.3.0-200m-20b-multimodal.md)
> - 证据总索引：[`../README.md`](../README.md)

---

## 一、归档清单与字节锁校验（`4` 份冻结 JSON）

| 归档文件 | 精确字节数 | SHA-256 | 原始来源与内容说明 |
| :--- | ---: | :--- | :--- |
| [`config.json`](config.json) | `3,123` | `3e2947ac8b6ab5b2ee505a542b03d81ee3253bcb6a45f5d42dd5075609fa336b` | `runs/loop-omni-200m-v0.3.0-20b/config.json`（原字节直迁；与原目录 `SHA256SUMS.txt` 完全一致） |
| [`intent.json`](intent.json) | `2,884` | `3eed20161e6deb06814c48d5b15240815db5d1ea83fc8287f601bbf337c2a242` | `runs/loop-omni-200m-v0.3.0-20b/intent.json`（原字节直迁；与原目录 `SHA256SUMS.txt` 完全一致） |
| [`env.json`](env.json) | `6,076` | `ffaa3dea943b337d6ebc40858df438eba1856508939a5f5653c3e44110556122` | `runs/loop-omni-200m-v0.3.0-20b/env.json`（原字节直迁；`sm_120` 全核 `0B` spill 编译与环境指纹） |
| [`v030_20b_summary.json`](v030_20b_summary.json) | `24,602` | `738fb9b0c6be96f24fed409a3b5e168e8cc78cc99ee1c9b42de18d0d04a31860` | 编程提取自 `runs/loop-omni-200m-v0.3.0-20b/{metrics.jsonl,SHA256SUMS.txt,config.json,env.json,job.json}`（含 41 点 `eval_curve`、14 个步数里程碑、终态探针与全部 33 文件校验清单） |

---

## 二、20B 完训核心实测快照（直读自 [`v030_20b_summary.json`](v030_20b_summary.json)）

| 指标 | 实测数值 | 来源说明 |
| :--- | :--- | :--- |
| **总步数 / 总 token** | `40,690` 步 / `19,999,948,800` tok（`batch_tokens = 491,520`） | `config.json` + `metrics.jsonl`（`exit.reason = "done"`） |
| **训练时长（墙钟 / 步累加）** | `65,982.28 s`（`18.33 h`）/ `sum(dt_s) = 65,690.67 s`（`18.25 h`） | `metrics.jsonl` 末条 `exit.t` 与 40,690 步累加 |
| **全局吞吐 (`tok/s`)** | 均值 `305,171.6` / 中位 `307,616.2` / `p10..p90 = 290,656..317,880` / 峰 `347,075.1` | 40,690 条 `step` 事件统计 |
| **显存 (`GiB`)** | `vram_res` 中位/峰 `29.799`；`vram_alloc` 中位 `3.593` / 峰 `3.597` | 实证暴露旧版 `T_run` 任意长度引发的 `29.8 GiB` 碎片 |
| **最终 & 最低 `val_bpb`** | **`0.892144`**（`step 40,690`，由 `step 1,000` 的 `1.5263` 单调收敛） | 41 点 `eval_curve` |
| **多模态可达性与零泄密** | `vis_reachability_loss_diff = 1.583965`、`raw_drop_eval_loss_diff = 0.022771`、`raw_leak_check_passed = true`（`41/41` 全通过） | `step 40,690` `eval` 事件 |
| **终态循环与跳核统计** | `core_active_rate`: 全网 `0.7482`（文本 `0.9999` / 音频 `0.7027` / 视觉 `0.0445`）；`loop_depth_mean`: `2.436`（文本 `3.464` / 音频 `1.264` / 视觉 `0.069`） | `step 40,690` `health` 探针（41 次探针 `39 ok / 2 warn`，0 红线） |
| **高原断点与产物校验数** | `plateau_step_036621.pt`（`step 36,621`）；`SHA256SUMS.txt` 完整登记 **`33`** 份云端归档件 | `v030_20b_summary.json::sha256sums` |

---

## 三、本地字节完整性校验命令

```powershell
# 核验本目录全部 4 份冻结 JSON 的 SHA-256 哈希
Get-FileHash docs/evidence/v030-200m-20b/*.json -Algorithm SHA256
```
