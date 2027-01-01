# 派生语料配比与五道门禁清单冻结证据包（`corpus-manifests-v040`）

> **证据定位**：本目录原字节直迁归档本机 `data/derived/` 下现役全部 **`4` 份真实语料构建清单 JSON**（合计 `26,633` 字节），永久固化 50M 四域混合语料、`v0.3.0` 冒烟多模态语料、`v0.4.0` 27 桶长书多模态主语料（`12.13B tok` / `62.67 GB`）以及 `v0.4.0` Phase 3A 跨章整书睡眠包（`2.00B tok` / `23,646` 本整书 `95/5` 零泄漏）的精确配比、长度分位与五道自动化门禁验收结果（全部 `gate_passed = true`）。全部文件以 `shutil.copy2` 保持逐字节一致，并受 [`.gitattributes`](../../../.gitattributes) `-text` 字节锁保护。
> **关联脚本与配置**：
> - 公共语料原语与构建脚本：[`../../../src/corpus_prep.py`](../../../src/corpus_prep.py) · [`../../../src/corpus_io.py`](../../../src/corpus_io.py) · [`../../../scripts/prepare_50m_mix.py`](../../../scripts/prepare_50m_mix.py) · [`../../../scripts/prepare_v030_50b_corpus.py`](../../../scripts/prepare_v030_50b_corpus.py) · [`../../../scripts/prepare_v040_sleep_books.py`](../../../scripts/prepare_v040_sleep_books.py)
> - 现役主训练配置：[`../../../configs/loop-omni-200m-v0.4.0-20b.json`](../../../configs/loop-omni-200m-v0.4.0-20b.json)
> - 语料目录说明：[`../../../data/README.md`](../../../data/README.md) · 关联实验长文：[`v0.4.0-phase3a-sleep-teacher-jvp.md`](../../experiments/04-loop-omni-v0.4.0/v0.4.0-phase3a-sleep-teacher-jvp.md) · [`v0.4.0-500m-tier1-plan-a-evolution.md`](../../experiments/04-loop-omni-v0.4.0/v0.4.0-500m-tier1-plan-a-evolution.md)
> - 证据总索引：[`../README.md`](../README.md)

---

## 一、归档清单与字节锁校验（`4` 份原字节 JSON）

| 归档文件 | 精确字节数 | SHA-256 | 原始来源与内容说明 |
| :--- | ---: | :--- | :--- |
| [`50m_mix_manifest.json`](50m_mix_manifest.json) | `6,849` | `226cdbb6282dcdc40699b705b9b292a9fa181683c8578092855bda7b5e3650e7` | `data/derived/loop-omni-50m-mix-bpe-65536-6f668b5f/mix_manifest.json`（原字节直迁；50M 四域均衡文本语料 `268.45M tok` / `16` 分片） |
| [`v030_smoke_mm_manifest.json`](v030_smoke_mm_manifest.json) | `7,576` | `18c4e67d8cb4a3ca23ec2c75248fe10dd9c79a162412d436c5c88dc10361bab1` | `data/derived/loop-omni-v0.3.0-smoke-mm/mix_manifest.json`（原字节直迁；多模态冒烟语料 `3.00M tok` / `4` 分片） |
| [`v040_books_mm_manifest.json`](v040_books_mm_manifest.json) | `10,658` | `ebe8f4b11f63848c65d911e7e2edd16fb27363bda9fc59e8485fccc0ef4b043b` | `data/derived/loop-omni-v0.4.0-books-mm/mix_manifest.json`（原字节直迁；`v0.4.0` 27 桶长书多模态 `12.13B tok` / `128` 分片） |
| [`v040_sleep_books_manifest.json`](v040_sleep_books_manifest.json) | `1,550` | `876e8ede6d4e2aa0a6cfdf6bca99fb82cd26366c701662e245773b6c791e7cc7` | `data/derived/loop-omni-v0.4.0-sleep-books/manifest.json`（原字节直迁；`v0.4.0` 整本无截断睡眠长书包 `2.00B tok` / `23,646` 本） |

---

## 二、四套语料核心规格与门禁快照（直读自上述冻结 JSON）

| 语料清单元件 | 格式与词表指纹 | 总 token 数 | 文档 / 整书数 | 分片与体积 | 关键结构与门禁结果 |
| :--- | :--- | ---: | ---: | :--- | :--- |
| [`50m_mix_manifest.json`](50m_mix_manifest.json) | `bpe-65536-6f668b5f` (`V=65,536`) | `268,448,565` | `242,095` 篇 | `16` 分片（`166.6 s` 构建） | 去污过滤 `2,518` 篇低熵文本，`gate_passed = true` |
| [`v030_smoke_mm_manifest.json`](v030_smoke_mm_manifest.json) | `loop-omni-v0.3.0-mm-bin` (`bpe-65536-6f668b5f`) | `3,001,858` | `6,689` 篇 | `4` 分片（`110.4 s` 构建） | 含 `654,030` 视觉块与 `363,911` 音频 mel，`gate_passed = true` |
| [`v040_books_mm_manifest.json`](v040_books_mm_manifest.json) | `loop-omni-v0.3.0-mm-bin` `v2` (`bpe-65536-6f668b5f`) | `12,128,120,269` (`train 11.89B / val 242.6M`) | `10,309,806` 篇 | `128` 分片 / `62.67 GB`（`1,885.5 s`） | 文本 `zh 34.63% / en 19.79% / books 17.81% / code 15.83% / math 10.88%` + `84.74M` 视觉块 + `26.10M` 音频 mel，`gate_passed = true` |
| [`v040_sleep_books_manifest.json`](v040_sleep_books_manifest.json) | `loop-omni-v0.4.0-sleep-books-v1` (`bpe-65536-6f668b5f`) | `2,000,226,996` (`train 1.90B / val 100.1M`) | `23,646` 本（`train 22,359 / val 1,287`） | `3.7262 GiB`（`447.0 s` 构建） | `p50 = 31,312` / `p90 = 253,426` / `max = 524,288` tok；`zero_train_val_book_leak = true`、`binary_size_exact = true`、`gate_passed = true` |

---

## 三、本地字节完整性校验命令

```powershell
# 核验本目录全部 4 份语料清单 JSON 的 SHA-256 哈希
Get-FileHash docs/evidence/corpus-manifests-v040/*.json -Algorithm SHA256
```
