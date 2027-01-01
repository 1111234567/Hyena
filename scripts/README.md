# `scripts/` 工程门禁、语料构建、消融与云端运维脚本

> **目录定位**：本目录集中存放全仓独立的命令行工具与自动化运维脚本，共计 **`8` 个 `.py` 脚本**与 **`2` 个 `.sh` AutoDL 云端脚本**（全部 `.sh` 文件由根目录 [`.gitattributes`](../.gitattributes) 强制锁定 `eol=lf`，杜绝 Windows 检出注入 `CRLF`）。
> **设计原则**：实验与消融脚本保持“声明式薄壳”，所有训练循环、DDP 编排、探针评测与原子落盘逻辑统一复用 [`../src/loop_omni/README.md`](../src/loop_omni/README.md)，避免脚本间复制粘贴漂移；文档门禁脚本纯标准库零 `torch` 启动。
> **关联入口**：[`../src/README.md`](../src/README.md) · [`../configs/README.md`](../configs/README.md) · [`../docs/evidence/README.md`](../docs/evidence/README.md) · [`../data/README.md`](../data/README.md)

---

## 一、Python 脚本清单（`8` 个 `.py` 文件）

| 脚本 | 类别 | 核心职责与复用依赖 |
| :--- | :--- | :--- |
| [`check_docs.py`](check_docs.py) | 文档与证据门禁 | 全仓 AGI 级自动化门禁（`G1–G7`）：必达入口注册表、UTF-8 编码、三类链接/锚点与禁链 `.gitignore` 路径、公式 `$$`/`$` 与 KaTeX 禁宏及 `--strict-prose` 公式后散文门禁、非测试 `.py` 与现役 `configs/*.json` 100% 覆盖率、`docs/evidence/` `-text`/零 `NaN`/SHA-256 逐字节核验，以及 `v0.4.0` 封板参数账本跨文档一致性（可选 `--verify-model-params` 真模型对拍）。纯标准库，默认零 `torch` |
| [`run_v040_cloud_ablation.py`](run_v040_cloud_ablation.py) | `v0.4.0` 云端消融薄壳 | 声明 `Loop-Omni v0.4.0` 全 9 臂（`ctrl_4k` 至封板终版 `tier1_32k_p341_v2`）`ArmSpec`，薄壳委托 [`../src/loop_omni/engine/ablation.py`](../src/loop_omni/engine/ablation.py) 与 [`../src/loop_omni/probes/val_bpb.py`](../src/loop_omni/probes/val_bpb.py) 等探针套件执行单卡或 `1–8×RTX 5090` `torchrun` DDP 消融，产出严格 schema 的 `summary.json`（冻结证据见 [`../docs/evidence/v040-ablation-500m/README.md`](../docs/evidence/v040-ablation-500m/README.md)） |
| [`ablate_v050_50m.py`](ablate_v050_50m.py) | `v0.5.0` 50M 证伪薄壳 | `Loop-Omni v0.5.0` 4 臂动态 `K` + 动态 `M` 证伪 CLI（`arm0_v040` / `arm1_stateless` / `arm2a_fixed44` / `arm2b_dyn_km`，清醒参数全臂对齐 `±0.20%`），复用 `engine.ablation`、`engine.preflight`、`data.bundle` 与全套 7 探针，支持 `--arms` / `--steps` / `--out-dir` / `--resume` / `--dry-run` |
| [`ablate_v050_seq_50m.py`](ablate_v050_seq_50m.py) | `v0.5.0-r2` 50M 时序跳跃证伪 | `Loop-Omni v0.5.0-r2` 3 臂 50M `B=64, W=256` 时序流式多 token 跳跃证伪 CLI（`seq0_stateless_k1` / `seq1_wide_m4_k1` / `seq2_wide_m4_jump4`，清醒参数对齐 `46.75M ±0.3%`），复用 `models.loop_omni_v5_seq`、`engine.ablation`、`engine.preflight`、`data.bundle` 与 7 项统一探针，支持 `--arms` / `--steps` / `--out-dir` / `--resume` / `--dry-run` |
| [`ablate_v050_seq_pareto_50m.py`](ablate_v050_seq_pareto_50m.py) | `v0.5.0-r2` 帕累托等带宽补点 | 零改模型复用 `ablate_v050_seq_50m.run_seq_arm` 执行 `seq0` vs `seq2` 等带宽帕累托四臂校准（`seq0_ultra_d075` / `seq0_fast_d13` / `seq2_k15_46m` / `seq2_bigcore_isobw`），支撑第 7 套冻结证据包 [`../docs/evidence/v050-seq-pareto-50m/README.md`](../docs/evidence/v050-seq-pareto-50m/README.md) |
| [`prepare_50m_mix.py`](prepare_50m_mix.py) | 文本语料构建 | 构建 50M 本地代理四域均衡 SuperBPE-64k 编码语料包（`268.45M tok` / `16` 分片，输出 `mix_manifest.json` 五道门禁审计），复用 [`../src/corpus_prep.py`](../src/corpus_prep.py) 与 [`../src/corpus_io.py`](../src/corpus_io.py) |
| [`prepare_v030_50b_corpus.py`](prepare_v030_50b_corpus.py) | 多模态语料构建 | `v0.3.0` / `v0.4.0` 全原生三模态（文本 + 图像 patch + 音频 mel）离线预处理与紧凑二进制 `v2` 分片管线（支撑 `v0.4.0` 27 桶 `12.13B tok` 主语料与五道自动化门禁 `gate_passed: true`） |
| [`prepare_v040_sleep_books.py`](prepare_v040_sleep_books.py) | 睡眠长书包构建 | 为 `v0.4.0` Phase 3A 全网睡眠与 Tier-1 长程 TBTT 构建整本无截断长书二进制包（`2.00B tok` / `23,646` 本整书，`95/5` 书级零泄漏切分与二进制字节精确审计） |

---

## 二、AutoDL Linux 云端运维脚本（`2` 个 `.sh` 文件，强制 LF）

| 脚本 | 适用场景与核心机制 |
| :--- | :--- |
| [`autodl_prep_data.sh`](autodl_prep_data.sh) | AutoDL **无卡模式** + 500 GB 数据盘一键数据拉取与离线分片校验：读取 `assets/loop_omni_20b_buckets.json`，内置纯 Python 标准库 ModelScope 多线程断点续传下载器（零 SDK 依赖，跨域重定向自动剥离鉴权头），支持 `--preset p1-text\|50b-compact\|full`、`--skip-download`、`--download-only` 与 `--dry-run`，拉取后自动调用预处理脚本并强制验收 `gate_passed: true` |
| [`autodl_launch_8x5090.sh`](autodl_launch_8x5090.sh) | AutoDL **`1–8×RTX 5090` (`sm_120`, PCIe 无 NVLink)** 一键开训 / WSD 扩窗续训脚本：自动探测 GPU 数量、锁死 `NCCL_IB_DISABLE=1` 等 PCIe 最佳实践、防 30 GB 系统盘爆盘检查、强制校验 `mix_manifest.json` 门禁、任意卡数自动对齐 `batch_tokens`、启动 `torchrun` 前单进程预编译 `.cubin` 缓存，随后拉起 `torchrun -m src.train` |

---

## 三、常用校验与运行命令

```powershell
# 1. 全仓文档、公式散文、100% 源码覆盖率与冻结证据哈希一键核验
.\.venv\Scripts\python.exe -B scripts/check_docs.py --verbose --strict-prose

# 2. 按需启用真模型参数账本对拍（G7 meta 设备实码核验 211,830,213）
.\.venv\Scripts\python.exe -B scripts/check_docs.py --verbose --verify-model-params

# 3. 列出 v0.4.0 云端消融全部 9 臂并做零写入预演
.\.venv\Scripts\python.exe -B scripts/run_v040_cloud_ablation.py --list-arms
.\.venv\Scripts\python.exe -B scripts/run_v040_cloud_ablation.py --arms ctrl_4k,tier1_32k_p341_v2 --dry-run

# 4. v0.5.0 4 臂 50M 证伪：Stage-0 参数账本预检（--dry-run）
.\.venv\Scripts\python.exe -B scripts/ablate_v050_50m.py --dry-run

# 5. v0.5.0-r2 3 臂 50M 时序跳跃证伪与 4 臂帕累托补点预检
.\.venv\Scripts\python.exe -B scripts/ablate_v050_seq_50m.py --dry-run
.\.venv\Scripts\python.exe -B scripts/ablate_v050_seq_pareto_50m.py --list-arms
```

```bash
# AutoDL 无卡模式数据准备预演（Linux）
bash scripts/autodl_prep_data.sh --preset 50b-compact --dry-run

# AutoDL 多卡开训预演（Linux）
bash scripts/autodl_launch_8x5090.sh --config configs/loop-omni-200m-v0.4.0-20b.json --dry-run
```
