# 冻结研究证据与原始 JSON 档案索引

本页索引 `F:\model-training` 仓库内正式纳入 Git 版本控制的全部 **`7` 套冻结研究证据包**（共 `35` 份严格 JSON 文件，合计 `509,352 B`，约 `497.4 KiB`）。全部冻结 `.json`（及后续可选单文件离线 `.html` 看板）均受根目录 [`.gitattributes`](../../.gitattributes) 中的 `-text` 字节锁保护，杜绝跨平台 `CRLF`/`LF` 换行改写破坏 SHA-256 校验；每个证据包子目录的 `README.md` 均逐件登记精确字节数与 64 位 SHA-256，并由 [`scripts/check_docs.py`](../../scripts/check_docs.py)（门禁 `G6`）实时全量核验。

> **文档分流与五层衔接说明**：本目录只保存冻结汇总 JSON 与紧凑 Manifest 清单，不承载长篇数学公式推导与源码审计长文；纯净设计主文档见 [`../design.md`](../design.md)，`v0.4.0` 封板静态规格卡见 [`../loop_omni_v0.4.0_spec.md`](../loop_omni_v0.4.0_spec.md)，全仓文档总导航见 [`../README.md`](../README.md)，实验时间线地图见 [`../experiments.md`](../experiments.md)，全量版本日记见 [`../../CHANGELOG.md`](../../CHANGELOG.md)，本机 `.gitignore` 语料与运行目录约定见 [`../../data/README.md`](../../data/README.md) 与 [`../../runs/README.md`](../../runs/README.md)。

---

## 一、现行冻结证据包总览（共 `7` 套 / `35` 份冻结 JSON）

| 证据包目录 | 涵盖阶段与实测规模 | 归档方式与文件数 | 对应实验文档与入口 |
| :--- | :--- | :--- | :--- |
| **`v050-seq-pareto-50m/`**<br>`v0.5.0-r2` 顺序跳步与 11 臂帕累托终验 | `Loop-Omni v0.5.0-r2`（`B=64, W=256`, commit `aa530a7`）西北 E/D 双机 `1×RTX 5090` 完训 `7` 臂（Round-2 `3` 臂 `28m 32s / ¥1.81` + 等带宽帕累托补点 `4` 臂 `44m / ¥2.59`）：**`seq0_stateless_k1` 刷新全 50M 最佳 `val_bpb_body = 1.9980`**、真 `R=0` 首次激活（文 `9.3%` / 视听 `100%`）、`b=1` 提速 `1.91×`、`7.00 GiB`；`seq0` 族（`d075 / d13 / k1`）垄断全 11 臂算力轴与 HBM 访存带宽轴；`seq1` 实锤残差绕过 Core、`seq2_bigcore_isobw` 翻倍 Core MoE 零增益（`2.2079 vs 2.2065`）锁死跳步裸词地板 | 原字节直迁 **`7`** 份 `summary.json`（`108,575 B`） | **清单**：[`v050-seq-pareto-50m/README.md`](v050-seq-pareto-50m/README.md)<br>**演进蓝图**：[`../roadmap-v0.5.0-and-rl.md`](../roadmap-v0.5.0-and-rl.md)<br>**实验长文**：[`v0.5.0-r2-seq-jump-and-pareto-50m.md`](../experiments/05-loop-omni-v0.5.0/v0.5.0-r2-seq-jump-and-pareto-50m.md) |
| **`v050-ablation-50m/`**<br>RTX 5090 `50M` 四臂证伪终验 | `Loop-Omni v0.5.0` 首轮四臂 `50M` 级 `1,200` 步（`19.66M tok/臂`，清醒等参 `46.74M ± 0.20%`）RTX 5090 受控证伪（`408机`，`31m 22s`，`¥1.82`）：**`arm1_stateless`（`2.0049 bpb`）硬 GO 全面反杀 `arm0_v040`（`2.0680`, `-0.0631 bpb`、长书 `2.47×`、2-hop `+32.5%`、训练快 `21.6%`）**；`arm2a_fixed44`（`2.2633`）与 `arm2b_dyn_km`（`2.2689`）虽 `b1` 达 `2.14×/2.09×`，因输入端强制切块多词共用触发硬 KILL，并实锤 `u_0` 耦合 `b_ctrl_loop` 锁死 `R=0` | 原字节直迁 **`4`** 份 `summary.json`（`57,483 B`） | **清单**：[`v050-ablation-50m/README.md`](v050-ablation-50m/README.md)<br>**演进蓝图**：[`../roadmap-v0.5.0-and-rl.md`](../roadmap-v0.5.0-and-rl.md)<br>**实验长文**：[`v0.5.0-design-and-post-core-oracle.md`](../experiments/05-loop-omni-v0.5.0/v0.5.0-design-and-post-core-oracle.md) |
| **`v040-ablation-500m/`**<br>RTX 5090 `500M` 九臂终验 | `Loop-Omni v0.4.0` `200M` 级全九臂 `500M tok`（`1,907` 步）RTX 5090 单卡/双卡 DDP 消融终验：从 `ctrl_4k`、`fixed_l2`、`plan_a`（`32k/64k/v2/v3`）到 `geo_v4`、`p341` 与 **`tier1_32k_p341_v2`（封板终版，`211,830,213` 参，`1.84 h`，`val_bpb=1.2749`，未见 `64k=1.1841`，`0k..1k=1.3026` 全场第一，`tightness_gap=4.253` 最低，4D Pareto `4/4`）** | 原字节直迁 **`9`** 份 `summary.json`（`109,855 B`） | **清单**：[`v040-ablation-500m/README.md`](v040-ablation-500m/README.md)<br>**封板规格卡**：[`../loop_omni_v0.4.0_spec.md`](../loop_omni_v0.4.0_spec.md)<br>**实验长文**：[`v0.4.0-500m-tier1-plan-a-evolution.md`](../experiments/04-loop-omni-v0.4.0/v0.4.0-500m-tier1-plan-a-evolution.md) · [`v0.4.0-500m-geo-single-pyramid-seal.md`](../experiments/04-loop-omni-v0.4.0/v0.4.0-500m-geo-single-pyramid-seal.md) |
| **`v040-efficiency-wave1-wave2/`**<br>`v0.4.0` Wave 1/2 效率与睡眠先验消融 | 50M `1,500` 步严格对照 **`11` 臂**（`B0=1.8803` → `COMBO_w2=1.7583`）+ 正版 KDA+ 修复复验 **`3` 臂**（`B0=1.8814` → `COMBO_w2=1.7489`）+ 4060 Ti 空闲测速基准（`idle_speed_bench`）+ 睡眠先验对照（`S0_random_sleep` 胜 `S1_handwritten_surprise`）+ 两版 `COMBO_w2` 睡眠核验 | 原字节直迁 **`6`** 份 JSON（`139,589 B`） | **清单**：[`v040-efficiency-wave1-wave2/README.md`](v040-efficiency-wave1-wave2/README.md)<br>**实验长文**：[`v0.4.0-wave1-wave2-efficiency-and-kda.md`](../experiments/04-loop-omni-v0.4.0/v0.4.0-wave1-wave2-efficiency-and-kda.md) · [`v0.4.0-phase3a-sleep-teacher-jvp.md`](../experiments/04-loop-omni-v0.4.0/v0.4.0-phase3a-sleep-teacher-jvp.md) |
| **`v030-200m-20b/`**<br>`v0.3.0` 200M 原生三模态 20B 完训 | `5×RTX 5090` BF16 DDP 完成 `40,690` 步 / `20.0B tok`（`18.33 h`，全模态 `val_bpb=0.8921`，`vis_reach=1.584`，`raw_leak_check` 全程通过），含完整 `41` 点评测曲线、里程碑探针及 `SHA256SUMS.txt` 全 `33` 文件哈希清单 | 原字节直迁 `3` 份配置 + 编程提取 `1` 份摘要 JSON（共 **`4`** 份，`36,685 B`） | **清单**：[`v030-200m-20b/README.md`](v030-200m-20b/README.md)<br>**历史规格**：[`../../archived/docs/loop_omni_v0.3.0_spec.md`](../../archived/docs/loop_omni_v0.3.0_spec.md)<br>**实验长文**：[`v0.3.0-200m-20b-multimodal.md`](../experiments/03-loop-omni-v0.3.0/v0.3.0-200m-20b-multimodal.md) |
| **`legacy-gpt-and-50m/`**<br>基线 GPT 与 50M `v0.1–v0.2.1` 全史 | 本地真实 `runs/` 下 `4` 组基线 GPT（`d4-100m`、`d4-100m-fp8`、`d12-200m`、`d12-10b` `305,176` 步 `val_bpb=0.9843`）与 `4` 组 50M 探针（`v0.1.0` `1.3334`、`v0.2.0` `1.3489`、`v0.2.1 0.21B` `1.3529`、`v0.2.1 1.5B` `1.2278`）全量实测曲线与耗时摘要 | 编程提取 **`1`** 份冻结摘要 JSON（`30,532 B`） | **清单**：[`legacy-gpt-and-50m/README.md`](legacy-gpt-and-50m/README.md)<br>**历史文档**：[`../../archived/docs/loop_omni_infinity_master_spec.md`](../../archived/docs/loop_omni_infinity_master_spec.md)<br>**实验长文**：[`d4-100m-bf16-vs-fp8.md`](../experiments/01-baseline-gpt/d4-100m-bf16-vs-fp8.md) · [`d12-10b-pretrain.md`](../experiments/01-baseline-gpt/d12-10b-pretrain.md) · [`v0.1.0-50m-and-v0.2.0-ablation11.md`](../experiments/02-loop-omni-50m/v0.1.0-50m-and-v0.2.0-ablation11.md) · [`v0.2.0-50m-extrap-and-voi.md`](../experiments/02-loop-omni-50m/v0.2.0-50m-extrap-and-voi.md) · [`v0.2.1-50m-dynpkm-1.5b.md`](../experiments/02-loop-omni-50m/v0.2.1-50m-dynpkm-1.5b.md) |
| **`corpus-manifests-v040/`**<br>语料构建与五道门禁清单 | `50m-mix`（`268.4M`）、`v0.3.0-smoke-mm`（`3.00M`）、`v0.4.0-books-mm`（`12.13B` 27 桶长书多模态，`62.67 GB`）与 `v0.4.0-sleep-books`（`2.00B` `23,646` 本整书 `95/5` 零泄漏睡眠书包）四份实产门禁清单 | 原字节直迁 **`4`** 份 manifest JSON（`26,633 B`） | **清单**：[`corpus-manifests-v040/README.md`](corpus-manifests-v040/README.md)<br>**语料目录说明**：[`../../data/README.md`](../../data/README.md)<br>**构建脚本**：[`../../scripts/prepare_50m_mix.py`](../../scripts/prepare_50m_mix.py) · [`../../scripts/prepare_v030_50b_corpus.py`](../../scripts/prepare_v030_50b_corpus.py) · [`../../scripts/prepare_v040_sleep_books.py`](../../scripts/prepare_v040_sleep_books.py) |

---

## 二、存储红线与校验约定

1. **严格白名单扩展名**：`docs/evidence/` 下仅允许存放 `.json`、`.html`（可选单文件离线看板）与 `.md`（Manifest 清单），**严禁拷入** `.pt` / `.pth` / `.ckpt` / `.bin` / `.safetensors` 权重、原始 `stdout.log` 或多 MB 逐行 `metrics.jsonl`。上述大体积运行产物统一保留在本机 `.gitignore` 忽略目录 `runs/` 与 `data/derived/` 中（目录约定见 [`../../runs/README.md`](../../runs/README.md) 与 [`../../data/README.md`](../../data/README.md)）。
2. **字节锁不可变**：本目录下全部 `.json` 与 `.html` 受 [`.gitattributes`](../../.gitattributes) 的 `-text` 规则锁定（`git check-attr -a` 显示 `text: unset`）。冻结归档后只读留存；任何原始文件重新抽取均须同步更新所在包 `README.md` 的精确字节数与 SHA-256。
3. **严格 JSON 合规**：全部冻结 JSON 须零 `NaN` / `Infinity` / `-Infinity`（通过 `json.loads(..., parse_constant=reject)` 校验），禁止任何手工润色或凭记忆估算填数。

---

## 三、一键自动化核验命令

```powershell
# 核验 .gitattributes 字节锁（确认输出 text: unset）
git check-attr -a docs/evidence/v040-ablation-500m/tier1_32k_p341_v2_summary.json

# 实时全量核验 docs/evidence/ 下全部 35 份 JSON 的零 NaN 合规性、精确字节数、64 位 SHA-256 与相对链接
.\.venv\Scripts\python.exe -B scripts/check_docs.py --verbose --skip-required --skip-coverage docs/evidence
```
