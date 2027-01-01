# model-training · `Loop-Omni` 全原生多模态自适应循环架构研究与训练平台

我们想搞清楚一个核心问题：**一个从零自写、零外挂大模型蒸馏、零静态滑窗拐杖的原生多模态序列模型，能不能用统一的第一性原理原语同时解开“按需动态深度思考”、“千万 token 级分级情景记忆”与“离线跨日自巩固睡眠”，并在端侧与云端多卡上实现可验证的帕累托最优？**

> **找全部核心设计哲学、两层模型契约、完整数学公式与 20 条永久防火墙，直接看唯一纯净设计主文档：[docs/design.md](docs/design.md)。**  
> **找全仓五层文档、12 篇分阶段实验报告与 5 套冻结 JSON 证据，直接看总导航：[docs/README.md](docs/README.md) · [实验时间线总地图](docs/experiments.md) · [冻结证据档案库](docs/evidence/README.md)。**  
> *模型版本统一采用 `0.x.x`（现役主线 **`Loop-Omni v0.4.0` 已正式封板**，下一代 **`Loop-Omni v0.5.0`** 动态 $K$ + 动态 $M$ 已完成公共库落地与 `19/19` GPU 预检待实训；训练平台版本由 [`pyproject.toml`](pyproject.toml) 独立维护）。*

---

## 我们在追什么，现在走到哪一步

项目历经 **5 个完整研究阶段**（全部 `12` 篇独立正式实验文档含源码核验数学公式、逐变量逐操作技术散文与正负结论均已归入 [`docs/experiments/`](docs/experiments.md)，配套 **`5` 套 `24` 份 `-text` 字节锁冻结 JSON 证据包**存于 [`docs/evidence/`](docs/evidence/README.md)，全仓缩写/符号/配置与探针口径定义于 [`docs/terms-and-symbols.md`](docs/terms-and-symbols.md)）：

| 阶段与模型代际 | 参数与预算口径 | 核心实测进展与诚实边界 | 正式文档与冻结证据入口 |
| :--- | :--- | :--- | :--- |
| **唯一纯净设计 & 规格卡** | `v0.4.0` 封板总参 **`211,830,213`**（清醒 **`200,013,751`** + 睡眠双翼 **`11,816,462`**；6 组睡眠可塑 **`196,543,488`** / `136` 张矩阵） | 五层文档红线、平台两层模型契约、`v0.4.0` 全部 `56` 块数学公式与逐变量散文、20 条永久防火墙（严禁在设计主文档堆跑分表）；原路径规格书瘦身为封板静态规格卡与精确总账 | [**`docs/design.md`**](docs/design.md) · [**`v0.4.0` 封板规格卡**](docs/loop_omni_v0.4.0_spec.md) · [**术语符号字典**](docs/terms-and-symbols.md) · [**评测标准 v1**](docs/benchmark-standard-v1.md) · [文献核验](docs/reference.md) |
| **Stage 05 · 前沿：`Loop-Omni v0.5.0`（动态 $K$ + 动态 $M$ + 无态宽流核）** | 50M 四臂清醒等参 **`46,735,119`**（`±0.20%`：`46.74M–46.83M`），基于 [`src/loop_omni/`](src/loop_omni/README.md) 公共库（零改动 `v0.4.0` 与全 5 核） | **已落地全栈源码与本机预检全绿，待 4 臂 50M 实训**：`Prelude 4L` 独占写记忆 + Route B2 `BoundaryScanner`（`37,505` 参 + 向量化 FP64→FP32 Blelloch 扫描 + 红队加固前缀分桶消灭 `Block -1`）+ `WidthGate`（`518` 参无空洞前缀 + 0 净增 FLOPs 边界 $\pm 1$ STE）+ `SubBirkhoffMHC` + 对称 `TokenPacker1L / MicroCoda2L`（`16×16` 双层零泄题）+ 变宽 `CAP=6` 无态宽流核；本机 RTX 4060 Ti **`test_v050_proto.py` `19/19 passed`（`14.47 s`）**、零提前 `torch` 注册、`ablate_v050_50m.py --dry-run` `EXIT=0` | [**`v0.5.0` 演进与 RL 蓝图**](docs/roadmap-v0.5.0-and-rl.md) · [**`v0.5.0` 实验协议与预检**](docs/experiments/05-loop-omni-v0.5.0/v0.5.0-design-and-post-core-oracle.md) · [`ablate_v050_50m.py`](scripts/ablate_v050_50m.py) · [`loop_omni_v5.py`](src/loop_omni/models/loop_omni_v5.py) · [`packer.py`](src/loop_omni/nn/packer.py) |
| **Stage 04 · 正式封板：`Loop-Omni v0.4.0`（`3+4+1` 单金字塔 + 全几何三级记忆 + Phase 3A 睡眠）** | **`211,830,213`** 总参（清醒 **`200,013,751`** / 睡眠 **`11,816,462`** / 睡眠可塑 **`196,543,488`**）；RTX 5090 `500M` 九臂 + 50M Wave 1/2 `11+3` 臂 + Phase 0/3A | **① 500M 封板终版 `tier1_32k_p341_v2`**（`2×5090 DDP` `1.84 h / ¥11.6` 全场最快、`17.998 GiB`）：`val_bpb=1.2749`、未见 **`64k=1.1841`**（全几何最佳，**`0k..1k=1.3026` 刷新全 9 臂第一**）、`L2 GaussMax` `8/8` 头均衡且 **`tightness_gap=4.253` 全场最低**、全 `1,913` 步 `sat≡0.0000`、4D Pareto `4/4` 严格单调；<br>**② Phase 0 / Wave 1–2 / Phase 3A**：根治 `qsub` / `MAX_RAW_CAP=96` / `KDA+ DWConv` 三暗病，实证梯形 STE 与纯残差 `anchor_orth_decay=0.0`；正版 `KDA+` + `A0_copy` + `A0_stat` + 5 步 Polar Express + `multi_lane` 令 50M `COMBO_w2` 由 `1.8814` 降至 **`1.7489`**；Phase 3A 6 组睡眠零漏题反事实准确度 **`40.6%`**（各基线 `0.0%`），`S0` 以 **`21.2×`** 证伪手工惊奇度 `S1` | [**Phase 0 根治与梯形 STE**](docs/experiments/04-loop-omni-v0.4.0/v0.4.0-phase0-ste-residual-and-kernels.md) · [**Wave 1/2 效率与正版 `KDA+`**](docs/experiments/04-loop-omni-v0.4.0/v0.4.0-wave1-wave2-efficiency-and-kda.md) · [**Phase 3A 睡眠与 Clairaut-JVP**](docs/experiments/04-loop-omni-v0.4.0/v0.4.0-phase3a-sleep-teacher-jvp.md) · [**500M 前 6 臂与四路审计**](docs/experiments/04-loop-omni-v0.4.0/v0.4.0-500m-tier1-plan-a-evolution.md) · [**500M 后 3 臂封板终验**](docs/experiments/04-loop-omni-v0.4.0/v0.4.0-500m-geo-single-pyramid-seal.md) · [**`v040-ablation-500m` 证据**](docs/evidence/v040-ablation-500m/README.md) · [**`v040-efficiency` 证据**](docs/evidence/v040-efficiency-wave1-wave2/README.md) · [**语料清单证据**](docs/evidence/corpus-manifests-v040/README.md) |
| **Stage 03 · `Loop-Omni v0.3.0 @ 20B`（全原生三模态基座）** | `198.98M` 参（`~36M` 激活），`20.0B tok / 40,690` 步，`5×RTX 5090` `18.33 h` | 纯 BF16 全原生图文音收官 **`val_bpb=0.8921`**（`R1→4` 降 `-0.290 bpb`、`vis_reach=1.584`、`41/41` 零泄密），同时诚实暴露 FP8 慢 `3.66×` 与直指 `v0.4.0` 的四大病灶（`c_r=2p-1` 步长劫持、`L1 4096` 滑窗拐杖、缺跨日睡眠闭环、旧核写梯度归零与 `29.8 GiB` 碎片） | [**`v0.3.0` 20B 完训与病灶解剖**](docs/experiments/03-loop-omni-v0.3.0/v0.3.0-200m-20b-multimodal.md) · [**`v030-200m-20b` 证据**](docs/evidence/v030-200m-20b/README.md) |
| **Stage 02 · `Loop-Omni 50M` 探针（`v0.1.0–v0.2.1`）** | `51.5M → 47.89M`（`31.11M` 非词表），`0.21B → 1.507B`（`46,000` 步），`1×4060 Ti` | 完成首轮完训（`1.3334`）、Round-2 熔断审计与 11 臂 GPU 消融、`v0.2.0` Arm 7b（`1.3489`，`R=1..24` 外推稳 `74×` + VoI 贝叶斯上限证伪）及 `v0.2.1 DynPKM` `1.5B`（同口径 **`1.2071`** / 1.5B 集 `1.2278`，`zero_DynPKM` 因果恶化 **`+0.0169 bpb`**，81 核 NVRTC v2 实测提速 **`1.69×`**），并诚实界定 `31M / d=256` 容量墙 | [**`v0.1.0` 与 11 臂消融**](docs/experiments/02-loop-omni-50m/v0.1.0-50m-and-v0.2.0-ablation11.md) · [**`v0.2.0` 外推与 VoI**](docs/experiments/02-loop-omni-50m/v0.2.0-50m-extrap-and-voi.md) · [**`v0.2.1` `DynPKM` `1.5B`**](docs/experiments/02-loop-omni-50m/v0.2.1-50m-dynpkm-1.5b.md) · [**`legacy-gpt-and-50m` 证据**](docs/evidence/legacy-gpt-and-50m/README.md) |
| **Stage 01 · 基线 GPT 平台校准（`d4 / d12-10b`）** | `d4` `19.92M` / `d12` `135.27M`（`10.0B` / `305,176` 步），`1×4060 Ti` `158.70 h` | 诚实实锤 `d4` 小宽矩阵 Tensorwise FP8 双输于 BF16（吞吐 `-30.9%`、`+0.0278 bpb`）；完成 `d12-10b` 百亿 token 长训验收（`val_bpb=0.9843`），经跨分片复核与复制探针固化无偏评估口径与解码约束 | [**`d4` BF16 vs FP8 校准**](docs/experiments/01-baseline-gpt/d4-100m-bf16-vs-fp8.md) · [**`d12-10b` 百亿完训审计**](docs/experiments/01-baseline-gpt/d12-10b-pretrain.md) · [**`legacy-gpt-and-50m` 证据**](docs/evidence/legacy-gpt-and-50m/README.md) |

---

## 当前开放科学问题（直指 `v0.5.0` 动态 $K + M$ 证伪）

1. **`v0.4.0` 封板暴露的双物理根因与 `v0.5.0` 四臂 50M 证伪**：在控制侧与记忆侧工程病灶彻底清零后（`sat ≡ 0.0000`、`8/8` 头均衡、4D Pareto `4/4` 单调），封板终版 `tier1_32k_p341_v2` 依然在后半程主动将解耦后的首圈截距 $b_{r0}$ 推高至 `+1.63`，令无 CE 监督的视觉/音频词元锁死在 `V = 1.99 / A = 2.11` 圈（`R = 0` 占比 `0%`）。由此实锤两条架构级物理根因：① 逐词 NTP 叠加偏浅的 `R = 0` 4 层旁路；② Core 内部 `L4–L6` 三层跨时态 `KDA+` 迫使视觉/音频与浅词必须进核写状态（“写记忆”与“思考”结构性耦合）。下一步将直接运行 [`scripts/ablate_v050_50m.py`](scripts/ablate_v050_50m.py) 四臂等参 1,200 步证伪实验（`arm0_v040` / `arm1_stateless` / `arm2a_fixed44` / `arm2b_dyn_km`）及零阻塞两步 Post-Core 写回 Oracle 校验，给出精确 GO/KILL 判据（详述见 [`docs/experiments/05-loop-omni-v0.5.0/v0.5.0-design-and-post-core-oracle.md`](docs/experiments/05-loop-omni-v0.5.0/v0.5.0-design-and-post-core-oracle.md)）。
2. **端侧 `batch = 1` 权重带宽与变宽概念流实测收益**：`v0.5.0` 旨在以变长块 $K_b \in [1, 8]$ 摊薄逐词权重读流、以自适应概念槽 $M_b \in [1, 8]$ 与变宽 `CAP = 6` 块共享 `CoreMoE` 承载高密度思考；需在 50M 证伪及后续 200M/500M 尺度下通过 [`src/loop_omni/probes/b1_bench.py`](src/loop_omni/probes/b1_bench.py) 量化真实 `MB/tok` 与 `tok/s` 净收益。
3. **`Phase 3B` 与 `1B–3B+` 后级联 RLVR / Outcome-RL**：`v0.4.0` Phase 3A 已在零漏题反事实与长文档上验证了 6 组全网离线睡眠巩固；更深层的主动 REM 造梦与多门控联合 Outcome-RL 严格后置至跨过 `Pass@K > 0` 门槛的更大尺度模型再开展真机验证（前瞻规划见 [`docs/roadmap-v0.5.0-and-rl.md`](docs/roadmap-v0.5.0-and-rl.md)）。

---

## 五层文档体系与 `src/loop_omni/` 公共库目录

| 层级 / 目录 | 职责与核心内容 | 入口 |
| :--- | :--- | :--- |
| **L1–L4 · 顶层文档体系** | 纯净设计主文档、封板规格卡、全仓术语与符号字典、实验总地图、统一评测标准 v1、外部文献核验、`v0.5.0`/RL 蓝图与只追加版本日记 | [**`docs/README.md`**](docs/README.md) · [`docs/design.md`](docs/design.md) · [`docs/loop_omni_v0.4.0_spec.md`](docs/loop_omni_v0.4.0_spec.md) · [`docs/experiments.md`](docs/experiments.md) · [`docs/terms-and-symbols.md`](docs/terms-and-symbols.md) · [`docs/benchmark-standard-v1.md`](docs/benchmark-standard-v1.md) · [`docs/reference.md`](docs/reference.md) · [`docs/roadmap-v0.5.0-and-rl.md`](docs/roadmap-v0.5.0-and-rl.md) · [`CHANGELOG.md`](CHANGELOG.md) |
| **L5a · 独立实验文档** | 5 阶段 `12` 篇正式实验报告（每篇均经源码核验公式 + 逐变量连贯散文 + 账本 + 正负结论 + 复现命令） | [**`docs/experiments.md`**](docs/experiments.md) · [`01-baseline-gpt`](docs/experiments/01-baseline-gpt/d12-10b-pretrain.md) · [`02-loop-omni-50m`](docs/experiments/02-loop-omni-50m/v0.2.1-50m-dynpkm-1.5b.md) · [`03-loop-omni-v0.3.0`](docs/experiments/03-loop-omni-v0.3.0/v0.3.0-200m-20b-multimodal.md) · [`04-loop-omni-v0.4.0`](docs/experiments/04-loop-omni-v0.4.0/v0.4.0-500m-geo-single-pyramid-seal.md) · [`05-loop-omni-v0.5.0`](docs/experiments/05-loop-omni-v0.5.0/v0.5.0-design-and-post-core-oracle.md) |
| **L5b · 冻结只读证据库** | `5` 套 `24` 份严格零 `NaN` JSON（`343,294 B`），受 [`.gitattributes`](.gitattributes) `-text` 字节锁与 `check_docs.py` G6 SHA-256 逐字节保护 | [**`docs/evidence/README.md`**](docs/evidence/README.md) · [`v040-ablation-500m`](docs/evidence/v040-ablation-500m/README.md) · [`v040-efficiency-wave1-wave2`](docs/evidence/v040-efficiency-wave1-wave2/README.md) · [`v030-200m-20b`](docs/evidence/v030-200m-20b/README.md) · [`legacy-gpt-and-50m`](docs/evidence/legacy-gpt-and-50m/README.md) · [`corpus-manifests-v040`](docs/evidence/corpus-manifests-v040/README.md) |
| **`src/loop_omni/` 公共库** | 重构后的唯一现役核心公共库（**8 大子包 `41` 实现模块**：`spec` + `kernels/nn/optim/data/probes/engine/models`），严守零 `src.legacy` 导入、PEP 562 零 `torch` 惰性边界与 **5 核模块 `260/260` 核变体 `0 B` spill** | [**`src/loop_omni/README.md`**](src/loop_omni/README.md) · [`src/README.md`](src/README.md) · [`src/legacy/README.md`](src/legacy/README.md) |
| **脚本、配置与测试套件** | `6` 个现役 Python 脚本 + `2` 个 LF 锁定 AutoDL 脚本、`4` 份现役训练配置（+ `14` 份归档配置指针）、**`45` 套回归测试** + 黄金零漂移指纹 [`test/golden_v040_fingerprint.json`](test/golden_v040_fingerprint.json) | [`scripts/README.md`](scripts/README.md) · [`configs/README.md`](configs/README.md) · [`test/README.md`](test/README.md) |
| **控制台、运行态与归档** | 纯 Python 零 `torch` 后端 + 单写者零锁 SSE + 21 文件无依赖静态前端（[`start.ps1`](start.ps1)）；本机 `.gitignore` 语料/运行目录说明；只读历史档案 `archived/` | [`webui/README.md`](webui/README.md) · [`data/README.md`](data/README.md) · [`runs/README.md`](runs/README.md) · [`archived/model-training.md`](archived/model-training.md) |

---

## 一键校验、测试与运行命令

环境为 Python 3.14 虚拟环境（`.venv`），全部命令默认在仓库根目录（Windows PowerShell 5.1）执行：

```powershell
# 1. 全仓 AGI 级文档、公式散文、94/94 源码覆盖率、24 份证据 SHA-256 与 v0.4.0 参数账本七道硬门禁（0 跳过）
.\.venv\Scripts\python.exe -B scripts/check_docs.py --verbose --strict-prose --verify-model-params

# 2. 单元测试与全量 CPU + GPU 回归（45 套；设置 RUN_GPU_TESTS=1 跑全量含 GPU 零漂移与 v0.5.0 预检）
.\.venv\Scripts\pytest.exe -p no:cacheprovider test -q
$env:RUN_GPU_TESTS = "1"; .\.venv\Scripts\pytest.exe -p no:cacheprovider test/test_refactor_zero_drift.py test/test_v050_proto.py -v
$env:RUN_GPU_TESTS = "1"; .\.venv\Scripts\pytest.exe -p no:cacheprovider test -q

# 3. Loop-Omni v0.5.0 四臂 50M 证伪（预检 --dry-run / 启动本机 1,200 步实训）
.\.venv\Scripts\python.exe -B scripts/ablate_v050_50m.py --dry-run
.\.venv\Scripts\python.exe -B scripts/ablate_v050_50m.py --arms arm0_v040,arm1_stateless,arm2a_fixed44,arm2b_dyn_km --steps 1200

# 4. Loop-Omni v0.4.0 训练、500M 消融清单、推理生成与零 torch 控制台
.\.venv\Scripts\python.exe -B -m src.train --config configs/loop-omni-200m-v0.4.0-smoke.json
.\.venv\Scripts\python.exe -B scripts/run_v040_cloud_ablation.py --list-arms
.\.venv\Scripts\python.exe -B -m src.generate --run-dir runs\<name> --prompt "..." [--sleep-delta <delta.pt>] [--stream]
.\.venv\Scripts\python.exe -B -m src.dashboard
```
