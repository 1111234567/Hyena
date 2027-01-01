# `data/` 本机派生语料目录约定

> **目录定位**：本目录是本机运行时派生语料缓存根（主要承载 `data/derived/` 下的编码 `.npy` 分片、多模态二进制分片与整本长书二进制包）。
> **Git 跟踪红线**：根目录 [`.gitignore`](../.gitignore) 通过 `data/*` 与 `!data/README.md` **仅放行跟踪本说明文件**，严禁将任何原始语料、`.npy`/`.bin` 二进制分片或临时缓存提交进 Git！所有经五道门禁验证并冻结的语料配比清单已原字节晋升至冻结证据包 [`../docs/evidence/corpus-manifests-v040/README.md`](../docs/evidence/corpus-manifests-v040/README.md)。
> **关联构建脚本与配置**：[`../scripts/README.md`](../scripts/README.md) · [`../configs/README.md`](../configs/README.md) · [`../src/corpus_prep.py`](../src/corpus_prep.py)

---

## 一、约定目录布局（本机运行态，统一用反引号标注）

所有现役配置（[`../configs/README.md`](../configs/README.md)）与预处理脚本默认按以下相对路径读写本机派生语料（全部位于 `.gitignore` 忽略区内，换机或上云时通过预处理脚本重建或软链至大容量数据盘，如 AutoDL `/root/autodl-tmp/derived`）：

| 本地约定路径（`.gitignore` 忽略） | 语料格式与用途 | 规模快照 | 对应构建脚本 | 冻结门禁证据 |
| :--- | :--- | :--- | :--- | :--- |
| `data/derived/loop-omni-v0.4.0-books-mm/` | `loop-omni-v0.3.0-mm-bin` `v2`（27 桶长书 + 三模态预训练主语料，供 `loop-omni-200m-v0.4.0-20b.json` 与 `ablate_v050_50m.py`） | `12.13B tok` / `128` 分片 / `62.67 GB` | [`../scripts/prepare_v030_50b_corpus.py`](../scripts/prepare_v030_50b_corpus.py) | [`v040_books_mm_manifest.json`](../docs/evidence/corpus-manifests-v040/v040_books_mm_manifest.json) |
| `data/derived/loop-omni-v0.4.0-sleep-books/` | `loop-omni-v0.4.0-sleep-books-v1`（整本无截断长书包，书级 `95/5` 零泄漏切分，供 Tier-1 32k/64k 长书混训与 Phase 3A 全网睡眠） | `2.00B tok` / `23,646` 本 / `3.73 GiB` | [`../scripts/prepare_v040_sleep_books.py`](../scripts/prepare_v040_sleep_books.py) | [`v040_sleep_books_manifest.json`](../docs/evidence/corpus-manifests-v040/v040_sleep_books_manifest.json) |
| `data/derived/loop-omni-50m-mix-bpe-65536-6f668b5f/` | `SuperBPE-64k` 四域均衡文本 `.npy` 分片（供 `loop-omni-50m-v0.4.0-local.json` 与 50M 消融） | `268.45M tok` / `16` 分片 | [`../scripts/prepare_50m_mix.py`](../scripts/prepare_50m_mix.py) | [`50m_mix_manifest.json`](../docs/evidence/corpus-manifests-v040/50m_mix_manifest.json) |
| `data/derived/loop-omni-v0.3.0-smoke-mm/` | `loop-omni-v0.3.0-mm-bin` 多模态微型冒烟包（供 `loop-omni-200m-v0.4.0-smoke.json`） | `3.00M tok` / `4` 分片 | [`../scripts/prepare_v030_50b_corpus.py`](../scripts/prepare_v030_50b_corpus.py) | [`v030_smoke_mm_manifest.json`](../docs/evidence/corpus-manifests-v040/v030_smoke_mm_manifest.json) |
| `data/derived/tiny_corpus-byte-v1/` | 极简字节级测试缓存（调试/冒烟可随时删除重建） | 微型本地缓存 | [`../src/dataset.py`](../src/dataset.py) | 仅本地调试，无需晋升 |

---

## 二、门禁与晋升规则

1. **开训前强制门禁**：凡含 `mix_manifest.json` 或 `manifest.json` 的派生语料包，开训与消融脚本（如 [`../scripts/autodl_launch_8x5090.sh`](../scripts/autodl_launch_8x5090.sh) 与 [`../src/loop_omni/data/bundle.py`](../src/loop_omni/data/bundle.py)）均强制校验 `gate_passed == true`。
2. **清单晋升至证据包**：新语料包验收通过后，仅将轻量纯文本清单 JSON（数 KiB）按原字节拷贝至 [`../docs/evidence/corpus-manifests-v040/README.md`](../docs/evidence/corpus-manifests-v040/README.md)（或新代证据包）并登记精确字节数与 64 位 SHA-256；大体积分片始终留在本机 `data/derived/` 或云端数据盘。
3. **现行文档禁链规则**：任何非归档文档禁止用 Markdown 链接指向 `data/derived/` 内部路径（统一用反引号表述路径，或改为链接 `../docs/evidence/corpus-manifests-v040/` 下的冻结清单），由 [`../scripts/check_docs.py`](../scripts/check_docs.py) 门禁 `G3` 自动执行。
