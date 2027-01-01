# 项目文档总导航（五层文档体系）

本页为 `F:\model-training` 全仓文档体系的唯一总导航（L4 入口），按 **L1 首页 → L2 纯净设计/封板规格/前瞻蓝图 → L3 权威术语字典 → L4 总索引/评测标准/文献核验 → L5a 5 阶段 13 篇实验报告 & L5b 7 套冻结证据包 → 9 份代码与运行态目录 README → 只读历史归档** 完整索引全仓资产，并由 [`scripts/check_docs.py`](../scripts/check_docs.py) 强制执行 G1–G7 七道自动化硬门禁。

---

## 一、五层核心文档总表

| 文档层级与定位 | 精确入口与职责说明 |
| :--- | :--- |
| **L1 · 首页总览与版本历程** | [**项目首页与当前开放问题 `README.md`**](../README.md) · [**完整倒序版本演进日记 `CHANGELOG.md`**](../CHANGELOG.md) · [字节锁配置 `.gitattributes`](../.gitattributes) |
| **L2 · 唯一纯净设计主文档与静态规格卡** | [**核心纯净设计主文档 `design.md`**](design.md)（宗旨原则、两层模型契约、演进因果链、`v0.4.0` 全模块 `56` 块数学公式与逐变量散文、20 条永久防火墙、公式散文与 G1–G7 红线；**严禁堆跑分表**）<br>[**`Loop-Omni v0.4.0` 封板静态规格卡 `loop_omni_v0.4.0_spec.md`**](loop_omni_v0.4.0_spec.md)（保留原路径兼容外链与单测：封板规格总卡、精确 `211,830,213` 参数总账、10M 清醒工作记忆账与全仓分流导航）<br>[**`Loop-Omni v0.5.0` 定稿蓝图与 `Phase 3B / 1B–3B+` 后级联 RL 备忘 `roadmap-v0.5.0-and-rl.md`**](roadmap-v0.5.0-and-rl.md) |
| **L3 · 全仓权威术语与符号字典** | [**全仓缩写、数学符号、配置键与探针指标字典 `terms-and-symbols.md`**](terms-and-symbols.md)（6 类计数红线、`v0.4.0`/`v0.5.0` 符号与维度、`src/config.py` `83/83` 白名单键、`src/loop_omni/` 8 子包契约、`PROBE_REGISTRY` `15` 项输出键） |
| **L4 · 总索引、评测协议与文献核验** | [**全研究时间线与 13 篇实验总地图 `experiments.md`**](experiments.md) · [**全仓统一评测协议与反夸大审计标准 `benchmark-standard-v1.md`**](benchmark-standard-v1.md) · [**外部论文与开源工程参考核验边界 `reference.md`**](reference.md) |
| **L5a · 独立正式实验文档（`5` 阶段共 `13` 篇，全过 `--strict-prose` 逐变量散文门禁）** | **Stage 01 · 基线 GPT 校准（`2` 篇）**：[`d4-100m-bf16-vs-fp8.md`](experiments/01-baseline-gpt/d4-100m-bf16-vs-fp8.md)（BF16 vs FP8 负结果与 `d12-200m` 锚定） · [`d12-10b-pretrain.md`](experiments/01-baseline-gpt/d12-10b-pretrain.md)（`135.27M` 百亿 token 完训、跨分片复核与复制探针审计）<br>**Stage 02 · `Loop-Omni 50M` 探针（`3` 篇）**：[`v0.1.0-50m-and-v0.2.0-ablation11.md`](experiments/02-loop-omni-50m/v0.1.0-50m-and-v0.2.0-ablation11.md)（`v0.1.0` 完训、Round-2 熔断与 11 臂消融） · [`v0.2.0-50m-extrap-and-voi.md`](experiments/02-loop-omni-50m/v0.2.0-50m-extrap-and-voi.md)（Arm 7b `R=1..24` `74×` 外推与 VoI 贝叶斯上限） · [`v0.2.1-50m-dynpkm-1.5b.md`](experiments/02-loop-omni-50m/v0.2.1-50m-dynpkm-1.5b.md)（`DynPKM`、非对称 MoE、81 核 NVRTC v2 与 `0.21B/1.5B` 完训）<br>**Stage 03 · `Loop-Omni v0.3.0` 全原生多模态（`1` 篇）**：[`v0.3.0-200m-20b-multimodal.md`](experiments/03-loop-omni-v0.3.0/v0.3.0-200m-20b-multimodal.md)（`198.98M` `5×5090` 20B 完训 `val_bpb=0.8921` 与四条暴露病灶）<br>**Stage 04 · `Loop-Omni v0.4.0` 封板全史（`5` 篇）**：[`v0.4.0-phase0-ste-residual-and-kernels.md`](experiments/04-loop-omni-v0.4.0/v0.4.0-phase0-ste-residual-and-kernels.md)（核级三暗病、对称梯形 STE 解析证明与纯残差消融） · [`v0.4.0-wave1-wave2-efficiency-and-kda.md`](experiments/04-loop-omni-v0.4.0/v0.4.0-wave1-wave2-efficiency-and-kda.md)（50M `11+3` 臂效率/先验消融、空闲测速与正版 `KDA+` 4 处 Bug 修复） · [`v0.4.0-phase3a-sleep-teacher-jvp.md`](experiments/04-loop-omni-v0.4.0/v0.4.0-phase3a-sleep-teacher-jvp.md)（6 功能组全网睡眠教师、零 OOM Clairaut-JVP、`40.6%` 反事实与 `S0/S1` 证伪） · [`v0.4.0-500m-tier1-plan-a-evolution.md`](experiments/04-loop-omni-v0.4.0/v0.4.0-500m-tier1-plan-a-evolution.md)（RTX 5090 500M 前 6 臂演进与 Plan A v3 四路深度审计） · [**`v0.4.0-500m-geo-single-pyramid-seal.md`**](experiments/04-loop-omni-v0.4.0/v0.4.0-500m-geo-single-pyramid-seal.md)（后 3 臂终验、`tier1_32k_p341_v2` 封板总榜与直指 `v0.5.0` 的双物理根因）<br>**Stage 05 · `Loop-Omni v0.5.0` 与 `v0.5.0-r2` 11 臂全轴证伪（`2` 篇）**：[`v0.5.0-design-and-post-core-oracle.md`](experiments/05-loop-omni-v0.5.0/v0.5.0-design-and-post-core-oracle.md)（首轮 RTX 5090 四臂证伪：`arm1_stateless` 硬 GO、`arm2a/2b` 硬 KILL） · [**`v0.5.0-r2-seq-jump-and-pareto-50m.md`**](experiments/05-loop-omni-v0.5.0/v0.5.0-r2-seq-jump-and-pareto-50m.md)（二轮 `B=64, W=256` 顺序跳步 + 4 臂等带宽补点终验：`seq0_stateless_k1` 破 `2.00` 至 `1.9980` 且 `R=0` 首次真活、`seq0` 族垄断算力与 HBM 前沿、`seq2_bigcore_isobw` 翻倍 Core 零收益锁死裸词地板） |
| **L5b · 冻结只读证据档案（`7` 套 / `35` 份 `-text` 字节锁 JSON）** | [**证据档案总索引 `evidence/README.md`**](evidence/README.md) · [**`v050-seq-pareto-50m`**](evidence/v050-seq-pareto-50m/README.md)（7 份 `v0.5.0-r2` 顺序跳步与帕累托补点 `summary.json`） · [**`v050-ablation-50m`**](evidence/v050-ablation-50m/README.md)（4 份首轮四臂 `summary.json`） · [**`v040-ablation-500m`**](evidence/v040-ablation-500m/README.md)（9 份 500M 原始 `summary.json`） · [**`v040-efficiency-wave1-wave2`**](evidence/v040-efficiency-wave1-wave2/README.md)（6 份 Wave 1/2 效率、测速与睡眠先验 JSON） · [**`v030-200m-20b`**](evidence/v030-200m-20b/README.md)（20B 配置与 41 点曲线摘要） · [**`legacy-gpt-and-50m`**](evidence/legacy-gpt-and-50m/README.md)（8 组历史完训摘要） · [**`corpus-manifests-v040`**](evidence/corpus-manifests-v040/README.md)（4 份语料五道门禁清单） |

---

## 二、全仓代码、配置、测试、前端与运行态目录入口（`9` 份目录 `README.md`）

| 目录入口 | 覆盖范围与架构角色 |
| :--- | :--- |
| [**`src/loop_omni/README.md`**](../src/loop_omni/README.md) | 唯一现役核心算法与训练引擎公共库（`8` 大子包 `41` 实现模块：`spec` + `kernels/nn/optim/data/probes/engine/models`），零 `src.legacy`、PEP 562 零 `torch`、`260/260` 核 `0 B` spill |
| [**`src/README.md`**](../src/README.md) | `src/` 顶层全部 `42` 个 `.py` + `_bpe_native.cpp` 索引：稳定底座（`config` / `experiment` / `corpus_*`）、自研分词器、零 `torch` 控制台后端与向后兼容 shim |
| [**`src/legacy/README.md`**](../src/legacy/README.md) | 只读历史代际归档模块（`5` 份：`v0.1–v0.3` 模型与旧核函数）及现役替代映射 |
| [**`scripts/README.md`**](../scripts/README.md) | 全量现役脚本（`8` 份 `.py` 含 [`check_docs.py`](../scripts/check_docs.py)、[`run_v040_cloud_ablation.py`](../scripts/run_v040_cloud_ablation.py)、[`ablate_v050_50m.py`](../scripts/ablate_v050_50m.py)、[`ablate_v050_seq_50m.py`](../scripts/ablate_v050_seq_50m.py)、[`ablate_v050_seq_pareto_50m.py`](../scripts/ablate_v050_seq_pareto_50m.py)、语料构建脚本，及 `2` 份 LF 锁定 AutoDL `.sh`） |
| [**`configs/README.md`**](../configs/README.md) | 现役 `4` 份训练配置 JSON（100% 过 `derive()` 与控制台校验）及 `14` 份归档历史配置指针 |
| [**`test/README.md`**](../test/README.md) | 全仓 `45` 套回归测试套件 + 黄金零漂移指纹 [`golden_v040_fingerprint.json`](../test/golden_v040_fingerprint.json) 与 CPU/GPU 运行命令 |
| [**`webui/README.md`**](../webui/README.md) | 零依赖 `21` 文件训练控制台前端架构、单写者零锁 SSE 推送与六域缓存空间说明 |
| [**`data/README.md`**](../data/README.md) | 本机 `.gitignore` 派生语料目录约定（仅放行跟踪本 `README.md`）与冻结语料清单映射 |
| [**`runs/README.md`**](../runs/README.md) | 本机 `.gitignore` 运行目录约定（仅放行跟踪本 `README.md`）与晋升 `docs/evidence/` 红线 |

---

## 三、只读历史归档（`archived/` — 零修改历史正文）

`archived/` 原样只读留存早期单文件主文档、前代架构规格书与控制台历史施工单，仅在各文件顶栏附加指向现行五层文档的导航指针：

- **前代规格与早期主文档**：[`archived/model-training.md`](../archived/model-training.md)（早期 `v0.2.1` 单文件主文档） · [`archived/docs/loop_omni_v0.3.0_spec.md`](../archived/docs/loop_omni_v0.3.0_spec.md)（`v0.3.0` 199M 设计规格书） · [`archived/docs/loop_omni_infinity_master_spec.md`](../archived/docs/loop_omni_infinity_master_spec.md)（50M 实证与早期 `8.3B-A1.3B` 规划）
- **控制台历史设计稿与已完成施工单**：[`archived/console-design.md`](../archived/console-design.md) · [`archived/task-checklist-2026-10-03-console-v2.md`](../archived/task-checklist-2026-10-03-console-v2.md) · [`archived/task-checklist-2026-10-14-console-perf.md`](../archived/task-checklist-2026-10-14-console-perf.md) · [`archived/task-checklist-2026-10-15-stream-push.md`](../archived/task-checklist-2026-10-15-stream-push.md)
- **历史配置与旧脚本**：`14` 份归档 JSON 配置见 [`configs/README.md`](../configs/README.md)，独立后训脚本见 [`archived/scripts/calibrate_voi.py`](../archived/scripts/calibrate_voi.py)。

---

## 四、一键全仓门禁自检

```powershell
# 全 7 道自动化门禁 G1-G7（0 跳过、严格公式后散文、源码覆盖率、35 份证据 SHA-256 与真模型账本对拍）
.\.venv\Scripts\python.exe -B scripts/check_docs.py --verbose --strict-prose --verify-model-params
```
