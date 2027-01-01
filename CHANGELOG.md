# CHANGELOG

> 版本历程（倒序、只追加）。

## 2027-01-02 · `Loop-Omni v0.5.0-r2` 顺序串行跳步 7 臂实测归档、`v050-seq-pareto-50m` 第 7 套冻结证据包与 11 臂全轴帕累托定音

- **两批共 7 臂 RTX 5090 50M 云端实测完训与原字节冻结归档（commit `aa530a7`, `B = 64, W = 256`, `1,200` 步 / `19.66M tok/臂`, 总计 `72m 32s` / `¥4.40`）**：
  - Round-2 正交三臂（AutoDL 西北 E `E01机`, `28m 32s`, `¥1.81`）与帕累托等带宽四臂补点（AutoDL 西北 D `D32机`, `44m`, `¥2.59`）全员 `DONE_RC=0` 完训并原字节冻结至第 7 套证据包 [`docs/evidence/v050-seq-pareto-50m/README.md`](docs/evidence/v050-seq-pareto-50m/README.md)（`7` 份严格零 `NaN` JSON，`108,575 B`；全仓累计 `7` 套 `35` 份 `509,352 B`），补齐独立可复现脚本 [`scripts/ablate_v050_seq_pareto_50m.py`](scripts/ablate_v050_seq_pareto_50m.py) 与第 13 篇独立实验长文 [`docs/experiments/05-loop-omni-v0.5.0/v0.5.0-r2-seq-jump-and-pareto-50m.md`](docs/experiments/05-loop-omni-v0.5.0/v0.5.0-r2-seq-jump-and-pareto-50m.md)。
  - **`seq0_stateless_k1` 刷新全 50M 历史最佳并确立为 `v0.5.0` 新黄金底座**：`val_bpb_body = 1.9980`（首次破 `2.00`，胜 `arm1_stateless 2.0049` `-0.0069 bpb`、胜 `v0.4.0 2.0680` `-0.0700 bpb`），`rare_val_bpb = 1.4904` 全场第一，`niah_2hop R1→R4 = +0.3057`；解耦 `u_0` 后真 `R = 0` 首次激活（纯视听 `100%` 跳过 Core，文本 `9.33%` 自主跳核），`b=1` 提速至 `46.85 tok/s`（`arm1` 的 `1.91×`），`ckpt=none` 显存仅 `7.00 GiB`。
  - **11 臂全轴帕累托定音**：`seq0` 族（`seq0_ultra_d075` `17.5 MF / 8.74M HBM / 2.0366 / 79.34 tok/s / carry +0.009422`、`seq0_fast_d13` `23.1 MF / 11.55M / 2.0336`、`seq0_stateless_k1` `36.8 MF / 18.39M / 1.9980`）彻底垄断单 token 算力轴与 8B–30B 访存带宽 HBM 轴；同 `11.6M` HBM 下 `seq0_fast_d13` 压杀 `seq2_wide_m4_jump4 (2.2065)` **`-0.1729 bpb`**。
  - **彻底证伪当前宽流 `seq1` 与裸词跳步 `seq2`**：`seq1_wide_m4_k1` 拿 `3.76×` 算力与 `1.29×` 带宽反输 `+0.0463 bpb` 且 `2-hop = -0.0165`（实锤 `MicroCoda2L` 残差直连 `e_txt` 绕过 Core）；`seq2_bigcore_isobw` 将 Core MoE 翻倍至 `59.37M` 精确拉齐 `seq0` 的 `18.27M` HBM 带宽后 `body_bpb = 2.2079` 较原版 `2.2065` **零增益**，铁证跳步内 `64%` 词元吃 0 层 `x_embed` 绕过 `4L Prelude KDA+` 已将地板焊死在 `2.20`。
- **五层文档与门禁全量同步**：同步更新 [`docs/roadmap-v0.5.0-and-rl.md`](docs/roadmap-v0.5.0-and-rl.md) §5.5、[`docs/evidence/README.md`](docs/evidence/README.md)、[`docs/experiments.md`](docs/experiments.md)、[`docs/README.md`](docs/README.md)、[`README.md`](README.md)、[`scripts/README.md`](scripts/README.md) 与 [`scripts/check_docs.py`](scripts/check_docs.py) `REQUIRED`（扩至 `51` 项）。

## 2027-01-01 · `Loop-Omni v0.5.0` 首轮 RTX 5090 四臂 50M 证伪归档、`v050-ablation-50m` 冻结证据包与 `v0.5.0-r2` 去输入切块收敛

- **RTX 5090 四臂 50M 云端证伪完训与原字节冻结归档（AutoDL 北京 B1 `408机`, commit `78c7230`, `31m 22s`, `¥1.82`）**：
  - 上云前修复 `loop_omni_v5.py` `ckpt_mode="deep3"` 闭包晚绑定（[`test/test_v050_proto.py`](test/test_v050_proto.py) 扩至 `22/22 passed`）、`max_raw_tokens` 对齐 `MAX_RAW_CAP=96`（`W_local=48`）防静默 PyTorch 回退，以及 `cu128 sm_120` 预检冷回退核 `pkm_prep_bwd_generic_kernel` 白名单（`259/259` 热核严格 `0 B` spill，零改动 CUDA 源码）。
  - 四臂等参（`46.74M ± 0.20%`、`1,200` 步 / `19.66M tok/臂`、同掩码 `104,447 / 104,029`）全部 `DONE_RC=0` 完训并原字节冻结归档至第 6 套证据包 [`docs/evidence/v050-ablation-50m/README.md`](docs/evidence/v050-ablation-50m/README.md)（`4` 份严格零 `NaN` JSON，`57,483 B`，全仓累计 `6` 套 `28` 份 `400,777 B`）：
    - **`arm1_stateless` 硬 GO 全面反杀 `arm0_v040`**：`val_bpb_body = 2.0049 vs 2.0680`（**`-0.0631 bpb`**）、`rare_val_bpb = 1.4926 vs 1.5329`、`copy_real32 = 34.38% vs 29.69%`、全场唯一破零 `copy_gap24`（`2.08%`）、`niah_2hop R1→R4` 增益 `+0.3048 vs +0.2300`（`+32.5%`）、`longbook_carry_gain` 达 **`2.47×`**（`+0.007504 vs +0.003040`）、训练提速 **`21.6%`**（`297.3s / 82.1k` vs `379.4s / 67.6k tok/s`）、显存省 **`20.7%`**（`9.35 vs 11.79 GiB`）；
    - **`arm2a_fixed44`（`2.2633`）与 `arm2b_dyn_km`（`2.2689`）触发硬 KILL**：虽 `b1_bench` 实测确达 `2.14× / 2.09×`（`57.28 / 55.87` vs `26.77 tok/s`，活跃权重 `-40.6%`），但因**输入端强制 `K=4` 切块多词共用**且 `MicroCoda2L` 吃 0 层 `x_embed` 令 75% 词绕过 Prelude+SlotPyramid+Core，致使 `val_bpb_body` 恶化 `+0.258 / +0.264 bpb`、2-hop 深度增益归零（`-0.035 / +0.002`）、训练慢 `72.9%–88.8%`；
    - **实锤 `R=0` 全员拒走门控真凶**：即便 `arm2b` 纯 V/A 块严格 `0` Core 态、`0` CE 梯度仍停在 `R=2.04/2.11`（`r0_frac=0.0`），定位为 `SplitLoopGate` 将高正 `b_ctrl_loop (+1.10)` 直接耦合加进 `u_0` 锁死了 `r=0` 门槛。
- **文档全量同步与 `v0.5.0-r2` 净设计定稿**：补写 [`docs/experiments/05-loop-omni-v0.5.0/v0.5.0-design-and-post-core-oracle.md`](docs/experiments/05-loop-omni-v0.5.0/v0.5.0-design-and-post-core-oracle.md) §7 与 [`docs/roadmap-v0.5.0-and-rl.md`](docs/roadmap-v0.5.0-and-rl.md) §5.4，确立 `v0.5.0-r2` 收敛路线（彻底取消输入切块与多词共用，以 `arm1` 为底座做单词 `1→M` 宽工作记忆 Core + 不压缩 `M×d` 直喂无态镜像 `Micro-Coda` 解多词 + 解耦 `u_0` 的 `R=0`，暂不叠单词多 KV 槽），同步更新 [`docs/evidence/README.md`](docs/evidence/README.md)、[`docs/experiments.md`](docs/experiments.md)、[`docs/README.md`](docs/README.md)、[`README.md`](README.md) 与 [`scripts/check_docs.py`](scripts/check_docs.py) `REQUIRED`。

## 2027-01-01 · `src/loop_omni/` 公共库零漂移重构、AGI 级五层文档与冻结证据体系、`Loop-Omni v0.5.0` 动态 $K/M$ 落地与 19/19 GPU 预检

- **① `src/loop_omni/` 公共库零漂移重构（Stage 0–4 独立 Verifier `6/6` 硬门禁终审通过）**：
  - 将分散于 `src/` 的核心算法、核函数、优化器、数据流、评测探针与训练引擎系统收敛为 8 大正交子包公共库（[`src/loop_omni/README.md`](src/loop_omni/README.md)：`spec` + `kernels/nn/optim/data/probes/engine/models`，共 `41` 个非 `__init__.py` 实现模块），顶层 [`src/train.py`](src/train.py) 瘦身为动态 `TrainHooks` 注入兼容 shim（`4,368 L → 518 L`，`-88.1%`），[`scripts/run_v040_cloud_ablation.py`](scripts/run_v040_cloud_ablation.py) 收敛为声明式薄壳，新增 8 大统一探针库（`PROBE_REGISTRY` `15` 项）与架构无关 Stage-0 预检模块 [`src/loop_omni/engine/preflight.py`](src/loop_omni/engine/preflight.py)。
  - **严格纯净性与零漂移实测**：AST 与动态导入审计确认 `src/loop_omni/` 全包 **0 条 `src.legacy` 导入**、**0 条循环依赖**（Tarjan SCC 为空），**PEP 562 零 `torch` 惰性边界**在 `13/13` 入口子进程全绿；黄金零漂移指纹（[`test/golden_v040_fingerprint.json`](test/golden_v040_fingerprint.json)，SHA-256 `a1f05553e8d50123d73dcda9e0ce1ef0a2c9a008eb335a378af920cc47583012`）实测 **`8/8` 位精确等价**（`test_refactor_zero_drift.py`，`11.99 s`）；5 大 NVRTC 核模块共 **`260/260` 核函数变体全 `0 B` local spill**（`sm_89` `.cubin`）；全仓 `44` 套回归实测 **`959/959 passed`**（`0 failed, 0 skipped`，`620.34 s`）。
- **② 对标 `F:\agi` 五层 AGI 级文档体系、5 套 24 份冻结 JSON 证据与 7 道自动硬门禁**：
  - 根目录新建 [`.gitattributes`](.gitattributes) 锁定 `docs/evidence/**/*.{json,html} -text` 与 `scripts/*.sh text eol=lf`，微调 `.gitignore` 放行 `!data/README.md` 与 `!runs/README.md`。
  - 落地完整 L1–L5 文档分流：升级瘦身 [`README.md`](README.md)，新建唯一纯净设计主文档 [`docs/design.md`](docs/design.md)（零跑分明细堆砌、`56` 块数学公式全配逐变量连贯散文 + 20 条永久防火墙）、将 [`docs/loop_omni_v0.4.0_spec.md`](docs/loop_omni_v0.4.0_spec.md) 原路径瘦身为封板静态规格卡与 `211,830,213` 精确总账（100% 兼容外链与账本单测），新建 [`docs/README.md`](docs/README.md)、[`docs/experiments.md`](docs/experiments.md)、[`docs/terms-and-symbols.md`](docs/terms-and-symbols.md)（`83/83` 配置白名单键）、[`docs/benchmark-standard-v1.md`](docs/benchmark-standard-v1.md)、[`docs/reference.md`](docs/reference.md) 与 [`docs/roadmap-v0.5.0-and-rl.md`](docs/roadmap-v0.5.0-and-rl.md)；补齐 **5 阶段 `12` 篇独立正式实验文档**（含抢救建档原本仅存于本地 `runs/` 的 `Wave 1/2` `11+3` 臂与 `S0/S1` 睡眠先验对照）及全仓 **`9` 份代码/配置/测试/前端/运行态目录 `README.md`**（`archived/` 全量只读保留正文，仅于顶栏追加现行文档指针）。
  - 冻结晋升 **`5` 套 `24` 份严格零 `NaN` JSON 证据包**（`343,294 B`，[`docs/evidence/README.md`](docs/evidence/README.md)），新建纯标准库零 `torch` 自动化门禁 [`scripts/check_docs.py`](scripts/check_docs.py) 锁定 **G1–G7 七道硬门禁**（`46` 项 `REQUIRED` 注册表、UTF-8 编码、三类链接/锚点与禁链 `.gitignore`、`$$`/`$` 与 KaTeX 禁宏及 `--strict-prose`、`94/94` 非测试 `.py` 100% 链接覆盖率 + `4/4` 现役配置覆盖、`-text` 与 `24/24` SHA-256 逐字节对拍、`v0.4.0` 封板参数账本跨文档与 `--verify-model-params` 真码对拍）。
- **③ 基于 `src/loop_omni/` 公共库落地 `Loop-Omni v0.5.0` 动态 $K/M$ 无态宽流核架构与 19/19 GPU 预检**：
  - 零触碰已封板 `v0.4.0` 与全部 5 个 0-spill NVRTC 核，在公共库新增 [`src/loop_omni/nn/packer.py`](src/loop_omni/nn/packer.py)（12 行向量化 FP64→FP32 `blelloch_affine_scan`、Route B2 `BoundaryScanner` `37,505` 参、红队加固 FP64 归一化前缀分桶消灭 `Block -1`、`WidthGate` `518` 参无空洞 Matryoshka 前缀与边界 $\pm 1$ 0 净增 FLOPs 梯形探针 STE、`SubBirkhoffMHC` 12 步 `[8,8,8]` 块对角双随机、`TokenPacker1L` 与双层 `16×16` 零泄题 `MicroCoda2L`）与 [`src/loop_omni/models/loop_omni_v5.py`](src/loop_omni/models/loop_omni_v5.py)（`StatelessCoreV5Model` & `SymPackerWideCoreV5Model`，含 `R=0` 恒等穿透与变宽 `CAP=6` 块共享 `CoreMoE`），零改动接入 `MODEL_REGISTRY` 与 `V5_OPTIM_POLICY`。
  - 新增 4 臂 50M 证伪薄壳 [`scripts/ablate_v050_50m.py`](scripts/ablate_v050_50m.py)（4 臂清醒等参 `46,735,119 / 46,753,511 / 46,784,847 / 46,827,258`，对齐 `±0.20%`）与第 `45` 套测试 [`test/test_v050_proto.py`](test/test_v050_proto.py)，RTX 4060 Ti 实测 **`19/19 passed`（`14.47 s`）**、`test_refactor_zero_drift.py` 维持 **`8/8 bit-exact`**、零提前 `torch` 注册且 `--dry-run` `EXIT=0`；详尽数学推导、4 臂证伪协议与零阻塞两步 Post-Core Oracle 策略见 [`docs/experiments/05-loop-omni-v0.5.0/v0.5.0-design-and-post-core-oracle.md`](docs/experiments/05-loop-omni-v0.5.0/v0.5.0-design-and-post-core-oracle.md)（待启动本机 4 臂实训）。

## 2027-01-01 · `Loop-Omni v0.4.0` 正式封板：`tier1_32k_p341_v2`（`8137e36`，2×RTX 5090 DDP）500M 终版实测归档与向 `v0.5.0` 演进的物理洞察

- **`tier1_32k_p341_v2`（`8137e36`, 西北 B `A70机` `2×RTX 5090 DDP`）500M 终版封板实测归档（`runs/v040_ablation_500m/tier1_32k_p341_v2/`，`DONE_RC=0`）**：
  - **速度、成本与显存全线收口**：原生 `2×RTX 5090 DDP` 完成 `step 1907`（`499.91M tok`，`step_001907.pt` 留存西北 B AutoFS），总墙钟耗时 **`1.84 h`（`6,633 s`）刷新全 9 臂最快**（较单卡 `geo_v4` `4.48 h` 提速 `2.43×`，稳态吞吐 `83k–91.5k tok/s` / 峰值 `102.1k tok/s`；按 `¥3.14/卡时` 折合总算力约 **`¥11.6`**）；峰值显存 **`17.998 GiB`**（`alloc 16.423 GiB`，较 `p341` `20.02 GiB` 直降 **`2.02 GiB`**，追平 `fixed_l2` `17.99 GiB`）。
  - **核心实盘指标与零病灶控制**：验证集 **`val_bpb = 1.2749`**（`step 400 = 1.6595` 赢 `fixed_l2 1.6920` **`-0.0325`**，终局严胜 `p341 1.2759 / v3 1.2768 / geo_v4 1.2772`）；未见 **`64k = 1.1841`**（全几何/自适应 L2 历史最佳，较 `p341` 降 **`-0.0033`**、较 `geo_v4` 降 **`-0.0129`**），其中 **`0k..1k = 1.3026` 刷新全 9 臂历史第一**（赢 `fixed_l2 1.3147` **`-0.0121`**），`32k..64k = 1.1710`；`L2 GaussMax 8k` 诊断 `8/8` 头全活均衡（`slot_min/max = 0.1273 / 0.2500`）、`avg_page_slots = 16.67`、`recall@4 = 0.2626`、`recall@8 = 0.4205`、**`tightness_gap = 4.253` 全 9 臂最低**；全 `1,913` 步（`1,907` 训练步 + `6` 健康探针）**`sat ≡ 0.0000`**、`b_ctrl_loop` 稳守 **`+1.41`**（较 `p341 +2.76` 大降 `-1.35`）、`loop_w_depth = -1.00`、`loop_b_r0 = +1.63`、`alpha_loop = 1.072`、`lambda_loop = 0.1015`、4D Pareto **`4/4` 严格单调**。
- **`Loop-Omni v0.4.0` 正式封板定位与催生 `v0.5.0` 的深层物理机理**：
  - **`v0.4.0` 正式封板**：单金字塔步进方差几何记忆、`GaussMax` 选页、精确 `VOI` 与 `tanh` 外解耦 `LoopGate` 均已实证零饱和、零振荡、四轴严格单调，架构与 `211,830,213` 参账本（清醒 `200,013,751` + 睡眠双翼 `11,816,462`）正式封板归档（同步更新 [`docs/loop_omni_v0.4.0_spec.md`](docs/loop_omni_v0.4.0_spec.md) 与 [`README.md`](README.md)，零改动代码与 §2.1 账本）。
  - **向 `v0.5.0` 演进的两条结构性根因**：在控制耦合彻底清零后，`p341_v2` 清晰揭示了纯粹的物理机理——步 `320..1040` 期间视觉曾稳守 `1.00` 圈（`V ≈ 1.00–1.08`），而后半程模型主动将解耦后的 `b_r0` 推至 **`+1.63`**，令并无 CE loss 的视觉/音频 token 停在 **`V = 1.99 / A = 2.11`** 圈（文本 `T = 2.64`），实锤两条架构级根因：① **逐词 NTP** 令表面无意义的虚词扛起预测下一高熵实词的责任且 `R=0` 仅剩 `4` 层过浅；② **Core 内 `L4–L6` 三层 `KDA+`** 迫使视觉/音频与浅词必须进核写入 `KDA+` 态供下游读取（“写记忆”与“思考”耦合）。这直接催生 **`v0.5.0`**（`Prelude 4L` 独立写记忆 + 对称 `Packer / Micro-Coda` + 无跨时态宽流 Core）。

## 2027-01-01 · `tier1_32k_p341`（2×RTX 5090 DDP）500M 实测归档与 `LoopGate` 深度项脱出 `tanh` + 独立有界 `b_r0` 收口

- **`tier1_32k_p341`（`b2ba910`, 北京 B1 `404机` `2×RTX 5090 DDP`）500M 实测归档（`runs/v040_ablation_500m/tier1_32k_p341/`）**：
  - 原生多卡 `torchrun` DDP 完成 `step 1907`（`499.91M tok`），墙钟耗时 **`1.86 h`（`6,681 s`，较单卡 `geo_v4` `4.48 h` 提速 `2.41×`，稳态吞吐 `80k–95.7k tok/s`）**、峰值显存 `20.02 GiB`（`alloc 16.42 GiB`）。
  - **`3+4+1` 单金字塔 + 步进方差 `L2 GaussMax` 夺全 8 臂断层第一**：`8/8` 头全活极均衡（`slot_min/max = 0.116 / 0.248`），`avg_page_slots = 16.17`，**`recall@4 = 0.2716`**（`+40.7% vs geo_v4 0.1930`、`+49.5% vs fixed_l2 0.1816`、`3.81× v3`）、**`recall@8 = 0.4386`**（`+44.5% vs geo_v4`）、`tightness_gap = 4.92`；未见 `64k` 降至 **`1.1874`**（`-0.0096 vs geo_v4`，`0k..1k = 1.3083` 全 8 臂第一，`32k..64k = 1.1746`）；全 `1,907` 步 `sat ≡ 0.0`、零振荡、三模态 `active_rate = 1.0`、`α_loop` 自适应 `0.350 → 1.087`、4D Pareto `4/4` 全单调。
  - **定位最后一条门控耦合病灶**：`step 400` 时 `p341` 曾以 `1.6685` 赢 `fixed_l2`（`1.6920`, `-0.0235`），后半程因 `w_loop_meta[0]·log(1+r)` 置于 `4·tanh(·/4)` 内部且负向漂移，倒逼 `b_ctrl_loop` 抬升至 **`+2.76`**，把共享 `b_ctrl_loop` 的 `r=0` 顶死（视觉/音频在 `b=2.00/2.48` 突跳上 `R=2.00` 抢走文本预算，`R=0` 与 `R>=4` 双双锁 `0%`），致终局 `val_bpb = 1.2759`。
- **`LoopGate` 精确外科修复（[`src/loop_omni_v4.py`](src/loop_omni_v4.py)、[`src/train.py`](src/train.py)，`+1` 标量、零矩阵/零内核改动）**：
  - 将 `w_loop_meta` 从 `[2]` 扩为 **`[3]`**（`[raw_w_depth=0.0, w_rel_dh=0.3, raw_b_r0=0.65]`，`b_ctrl_loop` 初值 `+1.6`）：
    - **`r >= 1` 深度项移出 `4·tanh(·/4)`**：改为有界非正线性斜率 `w_depth = -1.2·σ(w_loop_meta[0]) ∈ (-1.2, 0)`（初值 `-0.60`/步），按 `w_depth·(r - 1)` 置于 `tanh` 之外，使 `4·tanh(α·z_std/4)` 永居零点线性区、保证睡眠外推 `R→16` 必然停机且永不跑飞；
    - **`r = 0` 独立有界截距**：`b_r0 = 2·tanh(w_loop_meta[2]/2) ∈ (-2, +2)`（初值 `+0.628`）置于 `tanh` 之外，彻底解耦 `r=0` 与 `r>=1`，`prefill` 与 `step_decode` 逐字对齐并新增 `loop_w_depth / loop_b_r0` 探针。
  - **精确 200M 新参数账本（`+1` 标量）**：总唯一参 **`211,830,213`**（非嵌入 `178,275,781` / 清醒 `200,013,751` / `norms_and_loop = 20,485` / `adamw_nodcy = 1,863,351`〔`enable_sleep=True: 1,876,165`〕；睡眠双翼 `11,816,462` 与 6 组睡眠 `136` 张矩阵 `196,543,488` 零变动）。

## 2026-12-31 · `tier1_32k_geo_v4` 实测归档与方案 A 终极收敛（`3+4+1` 单金字塔 · 保留 `R∈[0,8]` 拆分 `r=0/r>=1` `LoopGate` + `α_loop` · L1/L2 局域相邻步进方差）

- **`tier1_32k_geo_v4`（`d66e5e4`, 500机）500M 实测归档与 2 条深层根因定位（`runs/v040_ablation_500m/tier1_32k_geo_v4/`）**：
  - RTX 5090 单卡完成 `step 1907`（`499.91M tok`），墙钟耗时 **`4.48 h`（`16,125 s`）**、峰值显存 **`17.84 GiB`（`alloc 15.15 GiB`）**；验证集 `val_bpb = 1.2772`，未见 `64k` 长书 **`1.1970`**（`0k..1k = 1.3405`, `32k..64k = 1.1852`，长文本净降 **`-0.1553 bpb`** 首次正面反超 `tier1_32k_fixed_l2` 的 `-0.1474`）；`L2 GaussMax` 8k 诊断 **`8/8` 头全活**（`slot_min/max = 0.2608 / 0.3974`, `aps = 16.36`, **`recall@4 = 0.1930` / `recall@8 = 0.3036` / `tightness_gap = 4.42`**）；全 `1,907` 步零饱和（`sat ≡ 0.0`）、零 PI 振荡、零 WSD 末期深度放飞，四轴 Pareto 全单调。
  - 精准定位出驱动本轮重构的 **2 条深层根因**：① `r=0` 零 `dh/rel_dh` 与 `r>=1` 混用同一 EMA + 硬编码 `1.5×` 缩放，导致开局前 `700` 步 **`31%–54%` 文本**与 **`99%` 视觉**被误踢进 `R=0` 并造出 `R=0 / R=8` U 型双峰；② `L6`（原 Coda `SlotMHA`）在共享全局方差 `sigma_k` 下饿死至 `0.016`（热页 `0.0003`）几乎空转，却依然跑出反超 `fixed_l2` 的 64k 净降，实证循环架构下 Coda 纯读出无需第二套情景金字塔查询。
- **`3+4+1` 单金字塔（`7 KDA+ : 1 SlotMHA`）+ 保留 `R ∈ [0, 8]` 拆分 `r=0/r>=1` `LoopGate` + L1/L2 相邻步进方差（[`src/loop_omni_v4.py`](src/loop_omni_v4.py)、[`src/init_priors.py`](src/init_priors.py)、[`src/sleep_v4.py`](src/sleep_v4.py)）**：
  - **精确 200M 新参数账本（`vocab=65536, l2_top_pages=4`）**：`L6 SlotMHA` 换为 `Prelude L2 KDA+` 并新增 `raw_alpha_loop`（`+1`）再净减 `289,799` 参 → 总唯一参 **`211,830,212`**（`211.83M`：清醒 **`200,013,750`** / 非嵌入 **`178,275,780`** / `kda = 9,254,168` / `slot_and_raw = 1,677,424` / `norms_and_loop = 20,484` / 睡眠双翼 **`11,816,462`**）；`NorMuon` 6 组精准对齐（`enable_sleep=False`: `muon_pc=63t/28,901,376`, `muon_core=55t/115,638,272`, `adamw_embed=1t/33,554,432`, `adamw_ctrl=25t/1,181,952`, `adamw_nodcy=147t/1,863,350`, `adamw_mem_table=1t/18,874,368`；`enable_sleep=True`: `muon_pc=95t/40,435,712`, `adamw_ctrl=30t/1,451,264`, `adamw_nodcy=176t/1,876,164`）；6 组睡眠 `>=2D` 矩阵更新为 **`136` 张 / `196,543,488` 参**（`routed_moe 24/119,537,664`, `dyn_pkm 7/19,710,976`, `mixers 72/10,878,976`, `shared_ffn 24/12,582,912`, `routers 8/278,528`, `embed 1/33,554,432`）。
  - **单金字塔 10M 显存/内存再砍半与流式泛化**：`Prelude 3L` (`L0–L2 KDA+`, `DynPKM #1` 挂 `L1` 后) + `Core 4L` (`L3` 唯一 `SlotMHA` + `DynPKM #2` + `L4–L6 KDA+`) + `Coda 1L` (`L7 KDA+` 纯读出，保留极简 `skip_mm` `q_zero_mask`)；`10M` 情景工作记忆直降一半至 **`L2 VRAM 164.5 / 88.2 MiB`、`L1 RAM 2.50 / 1.30 GiB`**（`KDA+ & DWConv` `28` 份 = `3.75 MiB`）；单金字塔带宽目标 `T_bw = T_comp · T_fetch · slots_per_fetch_ref = 25.5`；`kda_carry_state` 通用化为 `prelude.{0,1,2} / core.{1,2,3} / coda.0`；`A0_copy` 同步更新至 `L2/L7:h0` KDA+ 与 `L0:h1 → L3:h1` SlotMHA。
  - **保留 `R ∈ [0, 8]` 的拆分 `LoopGate` + 可学 `α_loop` & 步进方差 L1/L2**：`LoopGate` 拆离 `r=0`（仅 `h` + `loop_z0_{mean,var}_ema`）与 `r>=1`（`[h, dh, rel_dh]` + `loop_dh/rel/zr` EMA），新增 `α_loop = softplus(raw_alpha_loop)`（初值 `0.35`，步 1 `w_meta=[-1.2, 0.3], b_ctrl_loop=+1.8` → 期望深度 `~3.9`, `R=0≈0.1%`, `R=8≈0.2%` 零 U 型双峰）；L1/L2 删除 `k_mean_ema`，改用同段相邻词步进方差 `k_var_ema` 与同头相邻闭合槽步进方差 `slot_var_ema`（`tau_cold / tau_hot` 初值均归 `1.0`），快慢 8 头自动均衡全活。
- **配置、优化器、训练循环、评测脚本、WebUI 与文档全栈同步**：
  - [`src/config.py`](src/config.py)、3 份活跃 `configs/loop-omni-*-v0.4.0-*.json` 与 [`webui/train-drawer.js`](webui/train-drawer.js) 默认拓扑同步改为 `prelude_layers: 3, core_layers: 4, coda_layers: 1`，放宽校验允许 `coda_layers >= 1`（`prelude >= 2, core >= 2`）；[`src/optim.py`](src/optim.py) `_V4_FORBIDDEN_MUON_SEGMENTS` 新增 `"raw_alpha_loop"`（归入 `adamw_nodcy (wd=0.0)`）。
  - [`src/train.py`](src/train.py) 更新 `_reset_v4_dual_step_counters` fallback 列表匹配全部新拆分 `LoopGate` 与步进方差缓冲，保留 `R∈[0, {loop_max_steps_val}]`，在 `evaluate_v4_health_probe`、`_fill_missing_v4_page_metrics` 与 `_format_v4_probe_summary` 中兼容 `alpha_loop` 与单金字塔探针（无 `*_l6`）；[`scripts/run_v040_cloud_ablation.py`](scripts/run_v040_cloud_ablation.py) 确认 `_eval_l2_diagnostics` 对 `model.core[0].attn` (`L3`) 无损运行并在 `long_books` 增记 `alpha_loop`；同步更新 [`docs/loop_omni_v0.4.0_spec.md`](docs/loop_omni_v0.4.0_spec.md)、[`README.md`](README.md) 与 6 套回归测试。

## 2026-12-31 · `tier1_32k_plan_a_v3` 四路深度审计、全三级内存金字塔几何统一（`GaussMax` + 精确 `VOI`）与唯一学习型标量 `LoopGate` 终极精简重构

- **`tier1_32k_plan_a_v3`（`10bb2ce`）500M 实测归档与四路深度审计定位 4 条根本结构病灶（`runs/v040_ablation_500m/tier1_32k_plan_a_v3/`）**：
  - RTX 5090 单卡完成 `step 1907`（`499.91M tok`），总耗时 **`4.00 h`（`14,401 s`，快过 `tier1_32k_fixed_l2` `4.19 h` 与 `v2` `5.00 h`）**、峰值显存 `18.74 GiB`（`alloc 15.52 GiB`）；验证集 `val_bpb = 1.2768`，未见 `64k` 长书 `1.1907`（`32k..64k` 桶 `1.1779`），L2 8k 诊断 `aps = 12.12`、`tightness_gap = 45.75`（较 `fixed_l2` 降 `-39%`）但 `recall@4` 跌至 `0.0713`（`recall@8 = 0.1309`）。
  - 四路只读深度审计交叉定位出全部 4 条根本病灶：① **`1/8` & `3/8` 静态多头 Bang-Bang 塌缩**（含 `ctrl_4k` 与 `fixed_l2` 在内全 6 臂中招：`SlotGate` 塌死为 1 头 `1.0` + 7 死头 `0.0` 精准 `1/8 = 0.12500`，`v3` `L6 FetchGate` 锁死 `3/8 = 0.37500`，叠合 `A0_copy` 对称性破缺与未加权闭态 Merge-STE `50×/200×` 衰减）；② **AdamW + Log-PI 双积分极限环与 `loop_bw_coupling` 越轴劫持**（`λ` 跨 5 数量级 `1e-5 ↔ 0.9998` 震荡，`loop_bw_coupling` 高达 `318.6×` 将平台期 `depth` 碾至 `0.72` 造成 `0k..1k` 亏损 `+0.0280 bpb`，WSD 退火 `lr_mult → 0.01` 又放飞步末 `depth → 5.25`）；③ **球面集中悖论**（`std(3.0·<x̂,ŵ>) = 3.0/√d` 随宽度坍缩致开局 180–240 步黑屏，且无界偏置 `|b_h|>3` 制造伪零饱和死锁）；④ **64D AABB 异质页长尺寸劫持**（32 槽肥页享 `+70..100` 虚胖红利令 `c ≤ 8` 小页召回归零，且 `PageGate` 预算梯度淹没 Merge-STE 达 `1,266×–609,500×`）。
- **全三级内存金字塔几何统一（0 学习型记忆门控参、0 记忆 STE、0 PI，净删 `17,780` 参）**：
  - **精确 200M 新参数账本**：删除 2 层 `SlotMHA` 的 `SlotGate`（`w_b/w_eta0/w_eta1/w_s/b_slot`, `4,240`/层，保留平滑 `w_w 4,104 + ssmax_gamma 8`）、`PageGate`（`536`/层）、`FetchGate`（`4,112`/层）及顶层 `b_loop + raw_w_beta_{slot,page,bw}`（`4`），合计净删 **`17,780`** 参 → 总唯一参 **`212,120,011`**（`212.12M`：清醒 **`200,303,549`** / 非嵌入 **`178,565,579`** / `slot_and_raw = 3,289,248` / `norms_and_loop = 20,483`；睡眠双翼 **`11,816,462`** 与 6 组睡眠 **`196,838,400`**〔135 张 `>=2D` 矩阵〕不变）。
  - **L1/L2 零参在线几何凝聚 + 单标量 `page_disp` `GaussMax` + 精确 `VOI`（[`src/slot_mha_v4_nvrtc.py`](src/slot_mha_v4_nvrtc.py)、[`src/loop_omni_v4.py`](src/loop_omni_v4.py)）**：新增每头本征键散布因果 EMA `σ_{k,h}`（`k_mean_ema / k_var_ema`）；L1 新增 `slot_cohesion_seal_v4` 按 `||k_t - k̄_open||_2 / σ_{k,h} > τ_cold` 在线凝聚封槽（8 头自然全活）；L2 新增 `l2_cohesion_seal_kernel` 按 `||k_s - k̄_page||_2 / σ_{k,h} > τ_hot`（`c ∈ [4, 32]`，新增配置 `l2_page_min_slots = 4`）切页，删除 `[k_min, k_max]` 与 `l2_pack_bwd_ste_kernel` 改存单标量 `page_disp (σ_p)`（热显存与 HBM 读流量近减半），`l2_hot_read_v4` 切换至 `GaussMax` 选页并同步输出精确 `VOI = logsumexp(lgt_needle) - lse_hot > τ_bw`（含未闭合多词 L1 细槽同构项，零探索浪涌，训练与推理按需跳过冷核）；三轴各自仅用 1 个全网不乘 `lr_mult` 的一阶标量阈值 `τ_{cold,hot,bw}` 稳控，推理期零训练直接按 `τ_cold·β_cold^0.5`、`τ_hot·β_hot^0.5`、`τ_bw + log(β_bw)` 单调生效。
- **全网唯一学习型标量门控 `LoopGate`（原对偶彻底解耦 · 宽不变 · 零 PI）与全栈配置/训练/评测/WebUI/文档同步**：
  - `LoopGate` 升级为因果 EMA 去中心方差标准化球面投影（`d=256..4096` 恒守 `mean=0, std=1`）+ 外置深度项 `w_loop_meta[0]·log(1+r)` + `4·tanh(·/4)` 外一阶灵敏度归一化牛顿阈值 `b_ctrl_loop`（移出 AdamW、不乘 `lr_mult`）+ 名义微批 hook 包络定理 Ratio-of-EMAs KKT 影子价 `lambda_loop` + 唯一 `w_beta_loop`；同步清理 [`src/sleep_v4.py`](src/sleep_v4.py) 旧记忆门控引用。
  - [`src/config.py`](src/config.py)、3 份活跃 `configs/loop-omni-*-v0.4.0-*.json` 与 [`webui/train-drawer.js`](webui/train-drawer.js) 同步新增 `"l2_page_min_slots": 4`（校验 `1 <= l2_page_min_slots <= l2_page_max_slots`，83 项白名单完全对齐并保留向后兼容字段）；[`src/optim.py`](src/optim.py) 加固 `_V4_FORBIDDEN_MUON_SEGMENTS` 并确认全部剩余 v4 参数精确分组。
  - [`src/train.py`](src/train.py)：`_plan_v4_microbatch_pareto` 改为仅随机采样 `beta_compute`（`beta_cold=beta_hot=beta_bw=1.0` 保持名义值）；`_reset_v4_dual_step_counters`、`evaluate_v4_health_probe`、`_fill_missing_v4_page_metrics` 与紧凑单行探针摘要 `_format_v4_probe_summary` 全面适配新探针键（`depth`, `slot(min/max)`, `page(s=aps)`, `hot`, `fetch(bw)`, `tau(c/h/b)`, `b_l`, `lam_l`, `w_beta_l`），旧键缺失零误报回退 `'-'`。
  - [`scripts/run_v040_cloud_ablation.py`](scripts/run_v040_cloud_ablation.py)：`_eval_l2_diagnostics` 升级为 `GaussMax`（读取 `page_k_mean` + `page_disp`，保留旧 ckpt `page_k_min/k_max` 回退，补记 `active_heads`、`slot_min_head_rate`、`slot_max_head_rate` 并自动传入 `model.tau_cold / tau_hot`），保持完整 4 轴 Pareto 扫描（3 条零训练几何轴 + 1 条 `LoopGate` 轴）；同步更新 [`docs/loop_omni_v0.4.0_spec.md`](docs/loop_omni_v0.4.0_spec.md)、[`README.md`](README.md) 与 [`test/test_config.py`](test/test_config.py)、[`test/test_optim.py`](test/test_optim.py)、[`test/test_tier1_longctx.py`](test/test_tier1_longctx.py)、[`test/test_train_smoke.py`](test/test_train_smoke.py)。

## 2026-12-30 · `tier1_32k_plan_a_v2` 复赛归档与三大深层病灶根治（全四门控余弦投影 · 四维统一物理总量预算 · 纯对数乘性 PI）

- **`tier1_32k_plan_a_v2`（`80b5c45`）500M 复赛实测归档（`runs/v040_ablation_500m/tier1_32k_plan_a_v2/`）**：
  - RTX 5090 单卡完成 `step 1907`（`499.91M tok`），总耗时由初版 `7.05 h` 压至 **`5.00 h`（`17,996 s`，稳态步耗 `8.28 s` / 中位 `8.67 s`，提速 `-29.1%`，峰值显存 `17.99 GiB` 持平 `fixed_l2`）**；验证集 `val_bpb = 1.2649`，未见 `64k` 长书 `1.1824`（`32k..64k` 桶 `1.1717`，较初版 `1.1888` 降 `-0.0064`），四轴 Pareto 全单调。
  - 复赛日志精确定位出三大深层病灶：① 无界内积引发门控权重膨胀与 `tanh` 饱和（`fetch` 饱和 `26.5%` / `fixed_l2` 峰 `79.4%`、`loop` `20.0%`）；② 热存按 `P/S` 错账让 `L6` 虚高惩罚将 `L2` 压死至 `page_rate_l2 = 0.0`（8k 诊断 `avg_page_slots = 31.98`、`recall@4 = 0.1113`），且带宽按 `mean(f_q)` 错账令 32 槽肥页逃逸搬运成本；③ 加性线性 PI 在小 `λ` 尺度失衡并多次跌破 `0`（`lambda_slot_eff` 26 次负值），违背 KKT `λ ≥ 0`。
- **三大架构与控制器根治升级（精确零新增参数，总参恒为 `212,137,791` / 清醒 `200,321,329` / 睡眠 `11,816,462`）**：
  - **全四门控单位球面余弦投影**：[`src/loop_omni_v4.py`](src/loop_omni_v4.py) `LoopGate`、`SlotGate`、`PageGate`、`FetchGate` 的批前向与流式路径统一切换至 `_cosine_linear(x, W; scale=3.0) = 3.0·<x_hat, W_hat>`（保留 `6·tanh(s/6)` 极端安全护栏与 `PageGate` `108×` cuBLAS GEMM + `gather` 结构）。
  - **四维统一物理硬件总量预算 `C_k / T_k`**：算力 `C_compute / T_comp`（加每圈 `L2` 带宽联动梯度）、冷存 `C_cold / T_cold`、热存 `C_hot / T_hot`（物理页量 `P_nonforced / (2·B·T·H)` 对齐 `T_hot = T_cold · T_page_rate = 1/128`）、跨层带宽 `C_bw / T_bw`（真实搬运冷槽当量 `w_L0 = 0.125`，200M 稳态 `T_bw = 17.85`，三方联合梯度流向 `FetchGate`、`PageGate` 连续保守拆合势 `g_int / g_bnd` 及 `LoopGate`）；Pareto 热页偏置同步升级为 `pb = -w_beta_page · log(beta_hot / beta_bw)`；新增 `reset_dual_step_counters()` 与 `hot_pages_per_tok*` / `bw_slots_per_tok*` / `target_*` 物理总量探针键。
  - **纯对数空间乘性 PI 控制器与全栈配置/日志/评测/文档同步**：四轴切换为 5 步短 EMA（`0.8/0.2`）与严格正乘性 PI（`lambda_eff ∈ [1e-5, 4.0]`，严守 KKT `λ > 0` 无负补贴）；同步将 [`src/config.py`](src/config.py)、3 份现役 `configs/loop-omni-*-v0.4.0-*.json` 与 [`webui/train-drawer.js`](webui/train-drawer.js) 的 `loop_kp / slot_kp / page_kp / bw_kp` 默认值统一更新为无量纲 `1.0`；[`src/train.py`](src/train.py) 更新 `_reset_v4_dual_step_counters`（优先调 `reset_dual_step_counters()` 且 fallback 补齐新缓冲）与训练/健康日志新增 `hot=` / `bw=` 展示；[`scripts/run_v040_cloud_ablation.py`](scripts/run_v040_cloud_ablation.py) 在 `_eval_pareto_4d_sweep`（及长书评测）补记 `hot_pages_per_tok` 与 `bw_slots_per_tok`；同步更新 [`docs/loop_omni_v0.4.0_spec.md`](docs/loop_omni_v0.4.0_spec.md)、[`README.md`](README.md)、[`test/test_config.py`](test/test_config.py) 与 [`test/test_tier1_longctx.py`](test/test_tier1_longctx.py)。

## 2026-12-30 · 深度架构解耦、NVRTC 公共运行时收敛、语料公共库抽离与选项 A 二级磁盘清理

- **彻底解耦 `v0.4.0` 与旧代架构（[`src/layers_common.py`](src/layers_common.py) + `src/legacy/`）**：
  - 将 `v0.4.0` 与旧代共享基础原语（`AnchorRMSNorm` / `BF16Linear` / 多模态 Stem / `DynPKM` / `V3DynPKM` / `V3IsoExpMoE` / `_ChunkedFP8CrossEntropy` / `_SDPASinkFn` / `CTRL_*` / `Linear` 等）抽离至单一真源 [`src/layers_common.py`](src/layers_common.py)；将 5 个旧代模块（`loop_omni.py` / `loop_omni_v3.py` / `kda_nvrtc.py` / `kda_plus_nvrtc.py` / `slot_mha_nvrtc.py`）归档迁入 `src/legacy/`，确保 `src/loop_omni_v4.py` 与 `src/sleep_v4.py` 对 `src.legacy` 的导入数为 **0**（200M 账本 `212,137,791` 总参 / `200,321,329` 清醒 / `196,838,400` 睡眠矩阵零变动）。
- **现役 NVRTC 公共运行时收敛与死代码清除（[`src/_nvrtc_runtime.py`](src/_nvrtc_runtime.py)）**：
  - 将 5 个现役 `*_nvrtc.py` 的 DLL/SO 加载、原子 `.cubin`/`.ptx` 磁盘缓存、`ctypes.c_void_p` 模块装载、寄存器/溢出查询与核发射样板统一收敛至 [`src/_nvrtc_runtime.py`](src/_nvrtc_runtime.py)，并清除 [`src/slot_mha_v4_nvrtc.py`](src/slot_mha_v4_nvrtc.py) 中全仓零调用的遗留死函数 `fused_slot_prepare_kv_gate_nvrtc`；全部活跃 CUDA C++ 核源码严格保持 SHA-256 逐字节零漂移与全核 `0B` spill。
- **语料预处理公共库抽离与 `configs/` / `scripts/` 清净**：
  - 新建 [`src/corpus_prep.py`](src/corpus_prep.py)，将 Arrow Schema 预检、机械退化去污、自然边界切块、256 槽蓄水池与五道门禁审计统一抽入 `src/`；[`scripts/prepare_v030_50b_corpus.py`](scripts/prepare_v030_50b_corpus.py) 与 [`scripts/prepare_v040_sleep_books.py`](scripts/prepare_v040_sleep_books.py) 改从 `src.corpus_prep` 直接导入，彻底消除脚本互引（[`scripts/prepare_50m_mix.py`](scripts/prepare_50m_mix.py) 保留原名重导出与 50M CLI 入口，零破坏 `autodl_prep_data.sh` 与单测）。
  - 将 10 份 `v0.1/v0.2/v0.3` 旧代配置迁至 `archived/configs/`、[`scripts/calibrate_voi.py`](archived/scripts/calibrate_voi.py) 迁至 [`archived/scripts/calibrate_voi.py`](archived/scripts/calibrate_voi.py)（同步更新 `src.legacy.loop_omni` 与 `PROJECT_ROOT` 路径）；`configs/` 精简为仅 **4 份现役训练配置**（`loop-omni-200m-v0.4.0-20b.json`、`loop-omni-200m-v0.4.0-smoke.json`、`loop-omni-50m-v0.4.0-local.json`、`smoke-d4.json`），其中 [`configs/loop-omni-200m-v0.4.0-20b.json`](configs/loop-omni-200m-v0.4.0-20b.json) 的 `data.corpus` 更新为现役本机 27 桶语料 `data/derived/loop-omni-v0.4.0-books-mm`；同步更新 [`scripts/autodl_launch_8x5090.sh`](scripts/autodl_launch_8x5090.sh)（保持 LF、`CR=0`）与全仓测试及归档文档链接（全仓 Markdown 0 断链）。
- **选项 A 二级磁盘清理（精确释放 `4.6140 GiB` / `4,954,256,414 B`）**：
  - 精准执行用户批准的 4 项二级清理：① 删除旧 1.5B 纯文本派生目录 `data/derived/loop-omni-1.5b-mix-bpe-65536-6f668b5f`（释放 `3,211,607,915 B` / `2.9910 GiB`）；② 仅删除本地 50M 消融 4 份权重 `runs/ablate_v040_{efficiency,kda_fixed}/{B0,COMBO_w2}/final.pt`（释放 `797,241,660 B` / `0.7425 GiB`，完整保留 34 份 JSON/JSONL/LOG 与 `summary.json`）；③ 删除作废云端试跑目录 `runs/loop-omni-200m-v0.3.0-20b-cloud`（释放 `467,418,676 B` / `0.4353 GiB`）；④ 仅删除退火前中间断点 `runs/loop-omni-50m-v21-1.5b-20261217-095801/checkpoints/step_036000.pt`（释放 `477,988,163 B` / `0.4452 GiB`，完整保留终版 `step_046000.pt`）。全部受保护语料（`v0.4.0-books-mm`、`v0.4.0-sleep-books`、`v0.3.0-smoke-mm`、`50m-mix`）与正式完训权重（`v0.3.0-20b`、`v040_ablation_500m`、`d4/d12` 与 50M 终版）100% 完好。

## 2026-12-29 ~ 2026-12-30 · 正版 KDA+、冷启动先验与 5 步 Polar Express、方案 A + Tier-1 长上下文、4×5090 500M 消融实测及全仓排雷提速与清洁

- **正版 Kimi Linear `KDA+` 对齐（`b5d413f`）**：
  - 彻底对齐 KDA 原论文（arXiv:2510.26692）：升级 [`src/loop_omni_v4.py`](src/loop_omni_v4.py) 与 [`src/fused_ops_nvrtc.py`](src/fused_ops_nvrtc.py) 为无跨度上限的 Mamba2/KDA 衰减参数化（`a_log` + `a_bias` 归入 `adamw_nodcy`）、常规连续词零额外扣血（`dn_extra = max(dn_skip - 1, 0)`）、单一耦合 Delta-Rule `β ∈ (0,1)` 保恒等不动点（同步使 200M Phase 3A 6 组可塑睡眠矩阵由 141 张收口为现行 **`135` 张 / `196,838,400` 参〔`196.84M`〕**），以及 `c_t=0` 幽灵探针词完全状态不变性。
- **冷启动先验与真 5 步 Polar Express（`9dffa8b`）**：
  - 新增 [`src/init_priors.py`](src/init_priors.py)，为 `v0.4.0` 接入 `A0_stat` 词频统计先验与 `A0_copy` 抄写先验（含 lag-1 `k_conv` 修正）；同步更新 [`src/optim.py`](src/optim.py) `NorMuon` 为真 5 步 Polar Express 正交化系数，并完成 `config.py` / `checkpoint.py` / `train.py` / `webui/train-drawer.js` 全栈接线。
- **方案 A 自适应 `L2` `PageGate`、四维正交预算与 Tier-1 `32k/64k` 不断梯混训（`d77a508`）**：
  - 在 [`src/loop_omni_v4.py`](src/loop_omni_v4.py) 与 [`src/slot_mha_v4_nvrtc.py`](src/slot_mha_v4_nvrtc.py) 落地方案 A 自适应 `L2` `PageGate`（每层 536 参、L1 同构无偏 Merge-STE、`l2_pack_bwd_ste_kernel`、严格因果闭合位 `page_close_pos`、零嵌套 STE / 零 Routing KL）与四维正交硬件预算 `(β_compute, β_cold, β_hot, β_bw)`（精确总唯一参核定 **`212,137,791`** = 清醒 **`200,321,329`** + 睡眠双翼 **`11,816,462`**）。
  - 落地 Tier-1 超长上下文不断梯混训：多路去相关流（`TokenStream(multi_lane=True)` / `MMShardedDataset(multi_lane_text=True)`）、原生零同步 `kda_carry_state`（全 5 档 `ckpt_mode` 严格等价）、[`src/sleep_books.py`](src/sleep_books.py) `LongBookLaneStream` + [`src/train.py`](src/train.py) `_LongShortTokenScheduler`（短 `4k` 流与 `32k/64k` 整本长书精确 BPTT 混训，长微批临时切 `long_ckpt_mode="all"`）；完成 `slot_mha_v4_nvrtc.py` 8 核 `grid.x/y` 互换解除 `256k` 长度核上限；新增云端消融主入口 [`scripts/run_v040_cloud_ablation.py`](scripts/run_v040_cloud_ablation.py) 与 2 套单测 [`test/test_l2_adaptive_v4.py`](test/test_l2_adaptive_v4.py)、[`test/test_tier1_longctx.py`](test/test_tier1_longctx.py)（全仓扩至 **41 套**测试）。
- **`sm_120`（RTX 5090）全核 `0B` spill 收口（`c24e194`、`438c228`）**：
  - 为 [`src/kda_plus_v4_nvrtc.py`](src/kda_plus_v4_nvrtc.py) `kda_v4_qkv_dwconv_l2norm_bwd_kernel` 添加 `__launch_bounds__(KDA_DH, 4)` 消除 8B spill；为 [`src/slot_mha_v4_nvrtc.py`](src/slot_mha_v4_nvrtc.py) `l2_hot_bwd_q_kernel` 添加 `__launch_bounds__(128, 4)` 消除 16B spill，达成 `sm_89` / `sm_120` 双架构全核 `0B` spill。
- **4×RTX 5090 500M 四臂消融实测（`runs/v040_ablation_500m/`，`step 1907` / `499.91M tok`）**：
  - `ctrl_4k`（`4.03h` / `18.10 GiB`）：`val_bpb=1.2293`，未见 64k 长书 `1.3307`（`32k..64k` 桶 `1.3221`）；
  - `tier1_32k_fixed_l2`（`4.19h` 仅 `+4.0%` / `17.99 GiB`）：`val_bpb=1.2609`，未见 64k 长书 **`1.1778`**（较 `ctrl_4k` 暴降 **`-0.1529 bpb`**，`32k..64k` 桶 **`1.1673`** 降 `-0.1548`，`recall@4=0.1816`）；
  - `tier1_32k_plan_a`（`7.05h` / `18.06 GiB`, `val_bpb=1.2593`, 64k `1.1888`）与 `tier1_64k_plan_a`（`7.26h` / `24.58 GiB`, `val_bpb=1.2631`, 64k `1.1914`）暴露三大问题：① `PageGate` 双控率将 `page_rand_open` + `G_2_max` 硬切噪底混入 PI 反馈导致策略压死、`avg_page_slots` 塌缩至 `47–64`；② `prepare_kv_cache` 反向 `IndexBackward0` 全 `S_arena` 8-cacheline 全局 `atomicAdd` 争用造成全程 `1.68×` 慢速瓶颈；③ `G_2_max=64` bbox 偏爱超大页与 Pareto `beta_hot=0.2` 爆页偶发尖峰。
- **全仓深度审查、P0/P1 排雷、Plan A `31×–108×` 提速与仓内清洁（2026-12-30）**：
  - **Plan A 提速与收敛定版**：[`src/loop_omni_v4.py`](src/loop_omni_v4.py) `prepare_kv_cache` 改用零原子争用 `F.linear + gather`（非 CUDA Graph 捕获态仅算有效前缀 `[0:S_used]`），单算子提速 **`31×–108×`**（4060 Ti 200M 整网由 `1.374×` 追回至 **`1.049×`**）；修复 `PageGate` 纯策略控率（对齐 `SlotGate` 剥离噪底）；全栈同步收紧默认值 **`l2_page_max_slots=32`**、**`page_rand_open_prob=0.005`**，并在 [`src/train.py`](src/train.py) 为 Pareto 采样增加 **`beta_hot >= 0.5`** 爆页保护。
  - **核心 P0/P1 Bug 修复**：修复 `FetchGate` 饱和阈值 `>0.9 → >2.0`、`train.py` DDP `post_step` 与计数探针误用 `reduce_mean_tensor` 改为 `reduce_sum_tensor`、`sleep_v4.py` 屏蔽 `ignore_index=-100` 及 JVP `try...finally` 权重安全回滚、四门控 `beta_*` 合法性校验、`SlotGate` eval 回退统计对齐、`step_decode` `kda_states` 动态扩容、`ckpt_mode="kda"` 对 `loop_omni_v4` 开放、[`src/evaluate.py`](src/evaluate.py) 屏蔽 `-100` 并恢复 `was_training`、[`src/generate.py`](src/generate.py) 补齐四维预算 CLI，以及根治 [`test/test_tier1_longctx.py`](test/test_tier1_longctx.py) 与 [`test/test_ddp_v030_train.py`](test/test_ddp_v030_train.py) 写入仓库 `data/derived/` 的测试污染。
  - **WebUI 配置下拉 Bug 修复、Windows 流式稳定性与仓库清洁**：将非训练清单 `configs/loop_omni_20b_buckets.json` 迁出至 [`assets/loop_omni_20b_buckets.json`](assets/loop_omni_20b_buckets.json)（同步更新 [`scripts/autodl_prep_data.sh`](scripts/autodl_prep_data.sh) 与 [`test/test_ddp_v030_train.py`](test/test_ddp_v030_train.py)），在 [`src/dashboard.py`](src/dashboard.py)`::list_configs` 过滤仅列含 `model`/`train` 字典键的合法训练配置，并将 `_post_generate_stream` 升级为 `HTTP/1.1` `Transfer-Encoding: chunked` 以消除 Windows loopback 短流偶发 `WinError 10054`；修复 [`test/test_jobs.py`](test/test_jobs.py)`::test_is_process_alive` 长跑 `>120s` 误报；清理 12 个零引用废脚本、归档 4 份失效旧 GPT 配置至 `archived/configs/` 与 3 份历史文档至 `archived/`（[`archived/model-training.md`](archived/model-training.md)、[`archived/docs/loop_omni_v0.3.0_spec.md`](archived/docs/loop_omni_v0.3.0_spec.md)、[`archived/docs/loop_omni_infinity_master_spec.md`](archived/docs/loop_omni_infinity_master_spec.md)），同步刷新 [`README.md`](README.md) 与 [`docs/loop_omni_v0.4.0_spec.md`](docs/loop_omni_v0.4.0_spec.md)，并完成一级零风险缓存/残余清理（释放 `10.45 MiB` 磁盘空间，零触碰大体积资产与 `_bpe_native_*.dll`）。

## 2026-12-19 ~ 2026-12-28 · Loop-Omni v0.3.0 20B 完训收官、Loop-Omni v0.4.0 全栈 + Phase 3A 全网睡眠引擎与 27 桶长书语料管线

- **`Loop-Omni v0.3.0`（`198.98M` / 激活 `~36M`）全原生多模态 20B 完训收官（`225be10`）**：
  - 落地原生三模态统一架构（[`src/legacy/loop_omni_v3.py`](src/legacy/loop_omni_v3.py)）、`KDA+` / `SlotMHA` NVRTC BF16 核（[`src/legacy/kda_plus_nvrtc.py`](src/legacy/kda_plus_nvrtc.py)、[`src/legacy/slot_mha_nvrtc.py`](src/legacy/slot_mha_nvrtc.py)，提速 `3.1×`）、`v2` 独立三模态紧凑分片（[`scripts/prepare_v030_50b_corpus.py`](scripts/prepare_v030_50b_corpus.py)、[`src/mm_dataloader.py`](src/mm_dataloader.py)）与 `1–8` 卡自由切换续训/游标重分片（[`src/ddp_utils.py`](src/ddp_utils.py)）。
  - 5×RTX 5090 纯 BF16 DDP 完成 `20.0B`（`step 40,690`）正式预训练（`18.33h`，全模态 `val_bpb=0.8921`，`R=1→4` 净降 `-0.29 bpb`），实证定位 `c_r=2p_r-1` 耦合步长外推问题、`l1_window` 滑窗拐杖及 `slot_mha_nvrtc.py` BF16 反向 `qsub` 漏 75% 梯度 Bug（已同步回填修复）。
- **`Loop-Omni v0.4.0` 主干架构、SMEM-tiled L2 内核与 Phase 0 根治验收（`f1dec83` → `af9fd31`）**：
  - 规格定稿 [`docs/loop_omni_v0.4.0_spec.md`](docs/loop_omni_v0.4.0_spec.md)，实码落地 [`src/loop_omni_v4.py`](src/loop_omni_v4.py)（总唯一参 `212,161,294` = 清醒 `200,344,832` + 睡眠双翼 `11,816,462`）、[`src/kda_plus_v4_nvrtc.py`](src/kda_plus_v4_nvrtc.py) 与 [`src/slot_mha_v4_nvrtc.py`](src/slot_mha_v4_nvrtc.py)：确立 `L2/L6` 先查后想对称骨干（零独立滑窗）、`anchor_orth_decay=0.0` 纯残差、对称梯形探针 STE、临界阻尼 PI 对偶 `λ_eff`、单调可学习三维报价弹性 `w_β` + 20% 帕累托采样、零参数 `L2` 16 槽章页两跳路由 + `FetchGate` 与单帧 `2D Axial RoPE (base=100)`。
  - `slot_mha_v4_nvrtc.py` 补齐逐头 `active_mask` 并将 `l2_twohop_bwd_kv_kernel` 升级为 1 CTA/page + SMEM 分块（`sm_89` `0B` spill，L2 提速 `3.24×`）；齐备 `--ckpt-mode deep3`、DDP 确定性同步 `β`、过滤 `*_abort.pt`、`T_run` 256 对齐屏蔽与 WebUI v0.4.0 表单同步。
- **Phase 3A 6 功能组全网睡眠教师与零 OOM 隐态 Clairaut-JVP 引擎（`5e17ed2`）**：
  - 新增 [`src/sleep_v4.py`](src/sleep_v4.py)，将清醒网 141 张 `>=2D` 矩阵分为 6 个拓扑无关功能组按 `1/fan_in` μP 尺度不变更新（严剔 1D 标量/Norm/Conv 与 STE 预算控制器），采用零初始化隐态残差教师头（`T=1.0`，step-0 `KL=0.00`）、分块 `C=512` 解析 Softmax + `uint16` 按需重算锚定池（212M / `V=65,536` `T=1024` 峰值 `5.18 GiB`）及 2 遍 FP32 冻结掩码隐态 JVP 反传；零漏题单次出现反事实准确率由 `3.1%` 飙升至 **`40.6%`**（No-Sleep / 旧 L5-Only / Naive NTP 均 `0.0%`），真实 65k BPE 长文档单晚净记忆增益 `+0.5019 nats`。
  - 升级 [`src/generate.py`](src/generate.py) 支持 `--sleep-delta` 可逆挂载，修复 [`src/fused_ops_nvrtc.py`](src/fused_ops_nvrtc.py) autograd worker 线程首次加载 `rc=201` 边界与 BF16 `apply_sleep_delta` 反向版本守卫。
- **27 桶长书多模态配比、Phase 3A 跨章睡眠书包与 PyArrow 内存根治（2026-12-28）**：
  - [`scripts/prepare_v030_50b_corpus.py`](scripts/prepare_v030_50b_corpus.py) 新增 `--mix-profile v040-books`（27 桶：维持 `58%` 文本 / `27%` 视觉 / `15%` 音频，单列 7 桶新长书/现代教材为 `books` 域占文本池 `18%` / 全局 `10.44%`，长书放宽至单本 32 段不断头）、`--resume-text` 已完文本分片无损校验复用及异常 fail-fast 并发池取消。
  - 新增 [`scripts/prepare_v040_sleep_books.py`](scripts/prepare_v040_sleep_books.py)、[`src/sleep_books.py`](src/sleep_books.py) 与 [`test/test_v040_books_corpus.py`](test/test_v040_books_corpus.py)，实产 `2.00B` token 整本无截断长书睡眠包（`23,646` 本，`p50=31.3k` / `p90=253.4k` tok，`3.73 GiB`，严格整书 `95/5` 零泄漏）。
  - [`src/corpus_io.py`](src/corpus_io.py) 改用 `use_threads=False` + 8 MB 自适应 `batch_size` + 批后释放 Arrow 内存池，根治大行组 Parquet 并发 OOM（峰值 Arrow 分配直降 `10×`）。

## 2026-12-17 ~ 2026-12-18 · Loop-Omni v0.2.1（DynPKM + 非对称 MoE）、4 模块 NVRTC v2 全栈加速与 50M 0.21B/1.5B 双阶段完训归档

- **模型版本标签规范化与 Hyena 发布**：将 Loop-Omni 模型版本标签统一为 `0.x.x`（当前 `v0.2.1`，独立于训练平台 `pyproject.toml` 版本），完成控制台排队记录清理与隐私路径脱敏、合并 MIT `LICENSE` 并发布至 GitHub `1111234567/Hyena`。
- **Loop-Omni v0.2.1 架构定版、32 键配置与 6 组优化器（[`src/legacy/loop_omni.py`](src/legacy/loop_omni.py) `1,838` 行，`47,886,822` 参数 / `31,109,606` 非词表 / `state_dict` `316` 键）**：
  - **`DynPKM` 双层动态离散记忆（Prelude + 每圈 Core，`6,652,674` 参）**：2 头 `128×128 = 16,384` 槽 Product-Key（`pkm_grid=128`, `pkm_val_dim=384`, `pkm_topk=8`, `cand_m=4`）、因果 EMA 查询去中心化（`q_mean_pre` / `q_mean_core`，于 `post_step()` 更新）、两级无辅助损失平滑 `tanh` 偏置路由（`bias1/2 ±1.5`、`slot_bias ±0.8`、`pkm_bias_lr=0.005`）、`[rms_norm(h), dh]` 门控、`AnchorRMSNorm` 内置于 `g`；[`src/optim.py`](src/optim.py) 新增第 6 优化器组 `adamw_mem_table`（`dyn_pkm.values.weight`，`5× adamw_lr = 5e-3`, `wd=0.0`）。
  - **Core 非对称主副逻辑 MoE**：Core 侧宽共享主逻辑专家 `moe_core_shared_dim=512` + 窄路由副逻辑专家 `moe_routed_core=12 × moe_core_routed_dim=128` + 不归一化门控 `moe_core_unnorm_gate=True`（`moe_topk=2`）；Prelude/Coda 侧 `moe_routed_pc=8, moe_routed_dim=256, moe_shared_dim=256`。
  - **稳定深算递归与对称深度采样**：引入正交锚点阻尼 `anchor_orth_decay=0.55`、`infi_unit_d1=True`（`D_1=1, s=tanh`）、`infi_beta=0.88`，以及以 `peak=4` 为中心的对称几何深度采样（`loop_train_min=1, loop_train_max=8, loop_train_peak=4, loop_train_decay=0.72, E[R]=4.24`）。
  - **32 键白名单与全栈配置同步**：[`src/config.py`](src/config.py) `DEFAULT_LOOP_OMNI_PARAMS` 扩展至 **32 项**严格白名单校验（纯 Python 零 `torch` 依赖），[`src/checkpoint.py`](src/checkpoint.py) `_LOOP_OMNI_ADDED_DEFAULTS` 同步补全兼容默认值，[`webui/train-drawer.js`](webui/train-drawer.js) 完整同步 32 项结构化表单与历史 run 克隆过滤；新增正式配置 [`archived/configs/loop-omni-50m-v0.2.1.json`](archived/configs/loop-omni-50m-v0.2.1.json)（0.21B）与 [`archived/configs/loop-omni-50m-v0.2.1-1.5b.json`](archived/configs/loop-omni-50m-v0.2.1-1.5b.json)（1.5B）。
- **4 模块零外依 NVRTC v2 全栈加速与选择性激活重算（100% 数学等价、`--resume` 兼容、`sm_89` 全核 `0B` local spill）**：
  - **[`src/pkm_nvrtc.py`](src/pkm_nvrtc.py)（新建，14 核）**：5 原语全融合（`pkm_prep_input_nvrtc` / `pkm_center_l2norm_nvrtc` / `pkm_route_2level_nvrtc` / `pkm_gather_swiglu_nvrtc` / `pkm_outnorm_gate_res_nvrtc`），单遍 `uint4` 归一化拼接、全寄存器 Warp Top-4 两级路由与 SMEM 局部直方图、L2 常驻无大张量物化 Gather+SwiGLU 及 B1/B2 拆离反向，消除 48 MiB 中间张量与 220 核风暴。
  - **[`src/moe_nvrtc.py`](src/moe_nvrtc.py)（v2，29 核）**：`__match_any_sync` 零原子稳定计数排序/重排/反重排（直接融合 `y_shared + y_routed`）；`16B-XOR` 混淆 SMEM + 2-stage `cp.async` + `ldmatrix.x4[.trans]` 彻底消除 8/16-way bank 冲突；确定性 Split-K `dw`；SMEM 常驻 FP32 融合路由与 6× 稀疏反向；Shared FFN 打包单 GEMM 与 `persistent=False` 原地 BF16 权重影子。
  - **[`src/legacy/kda_nvrtc.py`](src/legacy/kda_nvrtc.py)（v2，8 核：3 主核 + 5 辅助核）**：反向默认启用 L2 常驻 `atomicAdd`（支持 `deterministic=True` / `KDA_DETERMINISTIC=1` 回退确定性归约），SMEM 由 `22,784 B` 压至精确 **`19,200 B`** 达成 `sm_89` **`5 blks/SM`**；新增 `kda_prep_qkvab_nvrtc` / `kda_out_gate_nvrtc` 前后融合与 bool `reset_mask` 零拷贝直传。
  - **[`src/fused_ops_nvrtc.py`](src/fused_ops_nvrtc.py)（v2，30 核〔BF16/FP32 14 模块 60 实例化〕）**：64k 词表 Vocab-Tiled L2 CE（消除 `10.7 GB/步` DRAM 搬运并支持 `grad_scale` 折入）、Core 胶水 3 核（`fused_anchor_orth_decay_nvrtc` / `fused_soft_floor_norm_nvrtc` / `fused_infiloop_post_core_nvrtc`）、RMSNorm v2 0-sync 向量化反向（`rmsnorm_bwd_d256_kernel` + `D=128/32` 快路径）与 NorMuon 融合核（`normuon_mom_pack_nvrtc` / `normuon_rowvar_renorm_cwd_nvrtc`）。
  - **优化器、训练循环、数据预取与评估全链优化**：[`src/optim.py`](src/optim.py) `newton_schulz_5` 改用 `torch.baddbmm`（8 核→3 核/轮）、合并转置桶（8→5 桶）、接入 NVRTC 融合动量/CWD、`NorMuon.zero_grad` 走 `_foreach_zero_` 并支持 GPU `grad_scale` 折叠梯度裁剪；[`src/train.py`](src/train.py) 与 [`src/checkpoint.py`](src/checkpoint.py) 新增 CLI **`--ckpt-mode {all,kda,deep3,kda+deep3,none}`**（并入 `_EXEC_EQUIV_FIELDS` 支持 `--resume` 随时切档）、异步双槽 CUDA Event 计时与 1 步延迟标量读回消双 sync、条件触发 `cg_runner.pause()`（`>3.5 GiB`）、梯度裁剪折叠与前向 `grad_scale=1/accum` 透传；[`src/dataloader.py`](src/dataloader.py) 升级 `num_buffers=4` 与 `_prefix_hash` 缓存；[`src/evaluate.py`](src/evaluate.py) `evaluate_bpb` 整批融合 CE 快路径使评估耗时由 **`16.44s → 1.92s`（提速 `8.5×`）**，`sample_and_save` 支持 `last_token_only=True`。
  - **RTX 4060 Ti 8GB 实测提速**：原基线稳态 `1,893.6 ms/步`（墙钟 `2,152 ms/步 / 15,229 tok/s`）→ `micro=4 all`: `1,452.9 ms`（`1.30×`, `1.248 GiB`）→ `micro=8 all`: `1,350.4 ms`（`1.40×`, `1.486 GiB`）→ 冠军档 `micro=8 kda+deep3`: 稳态 `1,287.5 ms`（`1.47×`）/ 38,686 步真实墙钟 **`1.334 s/步`（`24,567 tok/s`，端到端提速 `1.69×`）**，`vram_res <= 2.750 GiB`，0 告警。
- **1.60B 四域均衡 SuperBPE-64k 语料构建（`data/derived/loop-omni-1.5b-mix-bpe-65536-6f668b5f`）**：
  - 经 [`scripts/prepare_50m_mix.py`](scripts/prepare_50m_mix.py) 生成 **`1,600,034,021` tokens**（`1,438,423` 篇切块、32 分片、占盘 **`2.991 GB`**，耗时 `726.6s`），四域精确配比 `40.0% zh / 30.0% en / 18.0% code / 12.0% math`（`global max_abs_diff=8e-6`、`val_split=5.2e-5`、`eval_window=0.0051`、`32k全4域 99.91%`、去污过滤 `13,531` 篇、跳过 `16` 个纯元数据分片），五道 `mix_manifest.json` 门禁全部通过（`gate_passed=true`）。
- **50M v0.2.1 双阶段完训实测与 `DynPKM` 因果消融**：
  - **0.21B 阶段（`runs/loop-omni-50m-v21-20261217-045010`〔原目录名〕，[`archived/configs/loop-omni-50m-v0.2.1.json`](archived/configs/loop-omni-50m-v0.2.1.json)）**：完成 **6,400/6,400 步（`209,715,200` tokens）**，总耗时 `3.62h`（`3h37m`），`vram_res 1.178–1.445 GiB`（中位 `1.303 GiB`），17 次探针 0 告警；旧 50M 256 行验证集严测 `val_bpb` 终盘 **`1.3529`**（`R=1: 1.3649 / R=4: 1.3529 / R=5: 1.3529 / R=8: 1.3534 / R=16: 1.3559 / R=24: 1.3591`，`R1→4 = +0.0120`，`R=24` 优于 v0.2.0 的 `1.3616`），`DynPKM` 100% 槽活跃、`g_pre=0.0389 / g_core=0.1035..0.0586`。
  - **1.5B 阶段（`runs/loop-omni-50m-v21-1.5b-20261217-095801`〔原目录名〕，[`archived/configs/loop-omni-50m-v0.2.1-1.5b.json`](archived/configs/loop-omni-50m-v0.2.1-1.5b.json)）**：完成 **46,000/46,000 步（`1,507,328,000` tokens / `epoch 0`，含 2 次 `--resume` 切档）**，总 GPU 耗时 **`18.71h`**（加速续训段 38,686 步真实墙钟 **`24,567 tok/s` / `1.69×`**），`vram_res <= 2.750 GiB`，46 次探针 0 告警：
    - **旧 50M 验证集严测（同口径对比）**：`R=1: 1.2373 / R=2: 1.2116 / R=3: 1.2077 / R=4: 1.2071 / R=5: 1.2069 / R=6: 1.2070 / R=8: 1.2074 / R=12: 1.2096 / R=16: 1.2142 / R=24: 1.2326`——较 0.21B（`1.3529`）同口径暴降 **`-0.1458 bpb`**，**`R=4: 1.2071`（`R=5: 1.2069`）**，深算增益 **`R1→4 = +0.0302`** 较 0.21B（`+0.0120`）翻 **2.5 倍**，3× 外推 `R=24` 仍严胜 `R=1`；
    - **1.5B 验证集严测**：`R=1: 1.2578 / R=4: 1.2278 / R=5: 1.2277 / R=8: 1.2281 / R=16: 1.2346 / R=24: 1.2519`（退火段 `step 36,000: 1.3717 → step 46,000: 1.2278` 净降 `-0.1439 bpb`）；
    - **`DynPKM` 因果消融实锤**：`g_pre=0.0744`、`g_core[r=1..8]=[0.3152, 0.3113, 0.3646, 0.3803, 0.3857, 0.3895, 0.3925, 0.3954]`、`gamma_r(R=8)=[1.0, 0.7523, 0.3977, 0.1987, 0.1246, 0.0993, 0.0893, 0.0852]`；纯净 32K 窗 `16,251/16,384 (99.19%)` 槽活跃（`p50=0.65x, p99=5.65x, max_load=107.52x`）；`zero_DynPKM` 关断消融在 256 行验证集上使 `R=1/4/8` 恶化 **`+0.0155 / +0.0163 / +0.0169 bpb`**；
    - **诚实容量边界与放大结论**：常规温度英文已可成段、中文显著改善，但低温度下 31M 非词表 / `d=256` 容量墙明显（易复读、世界事实与复杂代码逻辑不足），且 `DynPKM` 极少数单槽 `107.5×` 轻度热点待放大版微调 `slot_bias`；50M 架构探针使命圆满完成，下一步应放大主干宽度（`300M–1B`, `d=768–1024`）。
- **测试套件扩充**：新增 [`test/test_moe_nvrtc_v2.py`](test/test_moe_nvrtc_v2.py)、[`test/test_pkm_kda_nvrtc.py`](test/test_pkm_kda_nvrtc.py) 与 [`test/test_train_optim_speed.py`](test/test_train_optim_speed.py)，全库共 **33 个 `test/test_*.py`**；`RUN_GPU_TESTS=1` 全量含 GPU 回归实测 **`685 passed`**（`117.11s`，0 失败 / 0 跳过；默认回归 `676 passed, 9 skipped`，`114.17s`）；19 个 `webui/*.js` 0 语法错误；32 键跨 Python/JS/JSON 100% 对齐。

## 2026-12-17 · Loop-Omni v0.2.0 50M Round-2 正式完训、R=1..24 多深度实测与 VoI 后训校准归档

- **`Loop-Omni v0.2.0` 50M Round-2 正式完训（`runs/loop-omni-50m-extrap-20261216-225721`）**：
  - 采用 [`archived/configs/loop-omni-50m-extrap.json`](archived/configs/loop-omni-50m-extrap.json)（Arm 7b 极简纯核，`51,478,244` 参数，BF16，SuperBPE-64k，峰值=1 几何递减 `R ∈ [1, 8], decay=0.75`，实测均值 `E[R]=3.139`：`R=1: 1752, R=2: 1345, R=3: 988, R=4: 767, R=5: 532, R=6: 421, R=7: 332, R=8: 263`），在本地 `RTX 4060 Ti 8GB` 零崩溃、零红线、零熔断完成 **6,400/6,400 步（209,715,200 tokens）** 全流程训练（3600–6400 步 6 次 `infi_gamma 偏紧` warn）：
    - **效率与稳态**：总计算耗时 **`3.24 小时`（`194.6 分钟`）**，平均吞吐 **`17,961 tok/s`**（中位 `20,101`、峰值 `40,217 tok/s`），**0 次慢步（`>10s` 为空）、0 次外部桌面抢显存**；显存全程锁死 **`1.756–2.168 GiB`**（中位 `1.857 GiB`）；`grad_norm` 中位 `0.729` / `p95=1.052` / `max=5.812`（`>5` 仅 1 步、`>15` 0 步）；Core MoE 24/24 全活，终盘 `max_load=1.33x`、`bmax=0.146`、`mla_pk=27.1`。
    - **归档产物**：run 目录共 23 个文件 / `3.580 GiB`（`step_000800.pt` ~ `step_006400.pt` 8 份完整断点 + `step_006400.pt.voi.pt` + 8 份采样 + 6 份顶层元信息与日志）。
  - **验证集 `val_bpb` 曲线（32×8=256 行，`R=4`）**：`step 400: 2.3940`（优于首轮 `2.3972`）→ `step 2000: 1.5642` → `step 5200: 1.4547`（进入 20% WSD 冷却）→ **`step 6400: 1.3489`**（冷却净降 **`-0.1058 bpb`**，相对首轮固定 `R=4` `1.3334` 差 `+0.0155` 且每步少用 22% Core 算力）。
- **终盘 `step_006400.pt` 全量 256 行多深度实测（`R=1..24`）与诚实科学定位**：
  - `R=1`: **`1.3554`**（领先首轮 `1.5426` 达 **`-0.1872 bpb`**，`h_orth=0.7632`, `gamma=1.0000`）；
  - `R=2`: **`1.3495`**（`-0.0059 vs R=1`，首轮 `1.4390`，`h_orth=0.8453`, `core_rd=0.1363`, `gamma=0.3218`）；
  - `R=3`: `1.3491`（`-0.0064 vs R=1`，首轮 `1.3598`，`h_orth=0.8596`, `core_rd=0.1544`, `gamma=0.0655`）；
  - `R=4`: **`1.3489`**（`-0.0065 vs R=1`，首轮 `1.3334`，`h_orth=0.8703`, `core_rd=0.1666`, `gamma=0.0458`）；
  - `R=5`: `1.3489`（`0.0000 vs R=4`，首轮 `1.3390`，`gamma=0.0472`）；`R=6`: `1.3490`（`+0.0001 vs R=4`，首轮 `1.3492`，`gamma=0.0441`）；
  - `R=8`: **`1.3494`**（**`+0.0005 vs R=4`**，较首轮 `+0.0371` 外推稳态提升 **74 倍**，`h_orth=0.9115`, `gamma=0.0437`）；
  - `R=12`: `1.3509`（`+0.0020 vs R=4`，`h_orth=0.9507`, `gamma=0.0460`）；`R=16`（2×外推）: **`1.3534`**（`+0.0045 vs R=4`，`h_orth=0.9905`, `gamma=0.0502`）；
  - `R=24`（3×外推 / 96 层 Core 展开）: **`1.3616`**（`+0.0127 vs R=4`，仍优于首轮 `R=8` 的 `1.3705`，`h_orth=1.0730`, `gamma=0.0625`）。
  - **诚实科学定位**：`91%` 的深度增益发生在 `R=1→2`（`-0.0059/-0.0065`），从 `R=3` 起模型主动将 `InfiLoop` 步长拧紧至 `gamma_R ≈ 0.044–0.066` 怠速稳态，根因为 `R=1..2` 占总训练步 `48.4%` 过于偏浅 + `0.5*(h+e)` 锚点每轮折半抹除前轮增量；外推虽极稳（74× 改善），但尚未涌现 `R=2→8` 持续深算降损，为后续温和锚点权重/采样重心调优与非对称主逻辑+副知识库 MoE 实验确立清晰基线。
- **独立 VoI 后训校准实测（`step_006400.pt.voi.pt`）**：
  - **超参收敛对比（[`archived/scripts/calibrate_voi.py`](archived/scripts/calibrate_voi.py)）**：首跑默认超参（`--steps 200 --max-r 8 --batch-size 2 --lr 1e-2`，`22.24s`）因主干无归一隐态 `||h_prev|| ≈ 13.5–14.9` 叠加常数 `lr=1e-2` 过冲未收敛（`voi_loss=1.1951`, `BCE≈0.698 > ln2`, `voi_halt_acc=0.5105`, `voi_gain_corr=-0.0029`）；正式落盘收敛配置 `--steps 600 --max-r 8 --batch-size 4 --lr 1e-3 --eval-batches 32` 耗时 **`74.03s`** 平稳收敛（`0.7481 → 0.6972`），内置 32 批验证 **`voi_loss=0.7036`、`voi_halt_acc=0.5167`、`voi_gain_corr=+0.0269`、`voi_mean_delta=+0.00260`**，原子写出 `step_006400.pt.voi.pt`（`4,969 B`，514 参，`weights_only=True` 安全加载通过且全有限）。
  - **未见后半段验证切片实测（`rows 2600..5000`, `65,536 tokens / R`）**：`R=2` 实测 `mean_delta=+0.014890 nats`、`voi_halt_acc=0.5373`、`gain_corr=+0.0435`；`P(halt>0)` 由 `R=2: 14.96%` 单调翻倍至 `R=8: 30.30%`（`R=3: 20.60%` / `R=4: 22.69%` / `R=6: 26.38%`），`mean(σ(halt))` 单调上升 `0.4736 → 0.4847`，`mean(pred_gain)` 单调递减 `-0.00991 → -0.01714`，全部 5 档 `BCE < ln(2)=0.6931`、`AUROC=0.5128..0.5330`（汇总 `ALL: halt_acc=0.5222, gain_corr=+0.0327, BCE=0.6915, AUROC=0.5262`）。
  - **诚实上限诊断**：方向正确且全档优于随机，但未形成 `R=2 续算 / R≥3 立即停机` 的强二分切换——独立线性探针已证伪欠训（`h_1` vs `h_{≥2}` 在隐空间高度线性可分，`is_R2` 二分类准确率 `65.8%..99.0%`），真正瓶颈是 **token 级裸 `I(ΔL <= 0)` 低信噪比贝叶斯上限**（`R=2` 仍有 `45.6%` token 满足 `ΔL <= 0`、`R=3..8` 达 `48.8%–49.2%`，将 BCE 最优解锁死在 `0.456→0.492`），后续需改用带正计算代价 `I(ΔL <= c)`（`c > 0`）或窗口/序列级期望增益。
- **验证口径**：本次仅作文档归档更新（零代码改动），全库回归维持 **`607 passed`**（`123.72s`，30 个 `test/test_*.py`，19 个 `webui/*.js` 0 语法错误）。

## 2026-12-16 · Loop-Omni v0.2.0（Arm 7b 极简纯核）深度审查、11 组 GPU 消融与架构精简重构

- **Round-2 v0.1.0 第 400 步熔断复盘与三路全面审查（诚实订正首轮误判）**：
  - 首版 Round-2 实验（`runs/loop-omni-50m-extrap-20261216-121904`，已清理废档）于第 400 步被 Tier-3 健康探针自动熔断止损（`core_rd=0.031`、`film_scale` 饱和 `86%–99.5%`、MoE 冻结 `10.36x`），省下 4h+ 无效训练并触发架构、训练系统与受控 GPU 消融三路深度审计：
  - **诚实订正首轮 v0.1.0（`runs/loop-omni-50m-20261215-161533`）`R=5..8` 过冲根因**：对终盘 `step_006400.pt` 的 CPU 零重训干预证伪了此前“由 `mla_read_gate` 漂移导致”的判断——`mla_read_gate` 为正标量，经无偏置 `wo` 后直接被 `post_attn_norm`（`AnchorRMSNorm`, `eps=1e-6`）尺度不变性数学抵消（强锁 `rg=1.0` vs `0.04` 仅差 `0.0001`，`rg=1.0` 的 CE `4.8520 / 4.9913` 反而略优于原态 `4.8538 / 4.9940`）；真实根因为原正交投影下正交工作区范数 $\lVert h_\perp\rVert$ 跨 `r=1..8` 单调膨胀（`6.33 → 20.05`，而 $\lVert e\rVert=12.23$ 锁死）、`InfiLoop` 在未见深度撞上 `2·tanh` 上限（`p95=+4.07`）骤降回 `0.25`，叠加 `film_net` 经 `u_r[3]=gamma_prev` 隐式偷渡步索引过拟合 `R=4`。
  - **四重缺陷与系统冗余定位**：`STARS` 在随机初始化 Step-0 即结构性发散（`1.129 → 1.585`），因离散 Top-k MoE 非 Lipschitz 跳变叠加 `InfiLoop` 分母 $1/r$ 制造 $O(r)$ 发散与 $O(1/\Delta h^2)$ 梯度爆炸奇点，单边 `detach` 直接压死 Core；`3-Phase MoE` 被 `InfiLoop` 机械饿死 Phase 1（`0.00%`）且 `sign()` 放大稀疏 Phase 2 噪声 3–13×；在线 `VoI` 预训早期纯学噪音（`voi_acc=0.471–0.501`、`corr=-0.100~-0.033`）却拖慢 `+30.5%`；`MuonClip` 跨 6,800 步 0 触发却在每微步白跑全量 $O(T^2)$ 物化。
- **11 组受控 GPU 消融矩阵实证（`RTX 4060 Ti 8GB`，同初值 `max_abs_diff=0` / 同语料 / 同随机深度 `R∈[1,16]`、`1.23M tok/组`）**：
  - **Arm 7b 极简纯核（收缩锚点 `0.5*(h+e)` + `InfiLoop` + 单相 `IsoExpMoE` + 纯净 `MLA`）全面胜出**：`val_bpb` 达 **`R=4: 2.7964` / `R=16: 2.7969` / `R=24(OOD): 2.7970`**，较 Arm 0 基线（`2.8006 / 2.8067 / 2.8147`）在 `R=24` OOD 领先 **`-0.0177 bpb`**，`4→16` / `16→24` 外推漂移仅 **`-0.0005 / -0.0001`**（基线 `-0.0061 / -0.0080`），正交工作区比值 `h⊥/e` 精确锁定有界不动点 **`0.53`**（`0.29/0.42/0.52/0.53`），MoE 最大负载 **`4.88x → 3.08x`**（熵 `0.813 → 0.907`，100% 活跃），吞吐 **`+11.1%`**（`11,395` vs `10,257 tok/s`）。
  - 关键对照结论：Arm 4（去 `InfiLoop`）直接结构爆炸（`R=16: 2.9055`, `R=24: 2.9515`, `h⊥/e=6.80`），证实 `InfiLoop` 不可替代；Arm 6a/7a/7b vs Arm 0/7c 双重验证收缩锚点 `0.5*(h+e)` 碾压正交投影 `P_e^⊥(h)+e`；Arm 2 证实单相 MoE 完胜 3-Phase（负载 `4.88x→3.23x`）；Arm 1 单砍 `AdaLN+6D u_r` 即提速 `+12.7%`；Arm 7b vs 7a 证实洁净主干去 `4:1 GDLA` 反而全深度反超且提速 `+6.3%`、MLA logit 峰降 37%（`11.64→7.30`）。
- **模型、优化器与独立后训 VoI 精简重构**：
  - [`src/legacy/loop_omni.py`](src/legacy/loop_omni.py) 由 **`2,288 → 1,304 行（-984 行 / -43.0%）`**，50M 参数（`vocab=65536`）由 `51,673,470 → 51,478,244`（`-195,226`，非嵌入 `34,701,028`，`state_dict` `328 → 301` 键，`adamw_ctrl` 仅 22 张量 / `70,912` 参）：落地收缩锚点 `h_in = 0.5 * (h + e_anchor)` + `InfiLoop`（$D_0 \equiv 0$, `2·tanh`）+ 单相 `IsoExpMoE`（统一 1D `expert_bias[N_r]`、零参软地板 `_soft_floor_delta_h` 路由、无分支 `tot >= 4*N_r` 护栏）+ 纯净 MLA（`muon_clip_tau=0` 热路径短路零 $O(T^2)$ 物化），彻底移除 `STARS`、`AdaLN+6D u_r`、`3-Phase`、`MLA-Read-Gate`、`4:1 GDLA`、在线 `VoI` 以及休眠 `PlanSlots` / `MTP` / `bptt_steps` / 死代码 `_causal_dwconv` 与 `use_coda_norm`（`PlanSlots`/`MTP`/`4:1 GDLA`/`VoI` 归后置或 `0.4B+` 阶段验证）。
  - [`src/optim.py`](src/optim.py)：移除零引用死前缀 `_CTRL_PREFIXES` 与废弃叶子名，统一 `adamw_lr_scale`（去除重复 `adamw_embed_scale`），移除 `wd==0.0` 阻塞分支使 CUDA 上 `adamw_ctrl (wd=0.01)` 与 `embed/nodcy` 均直走 `torch._fused_adamw_`。
  - [`archived/scripts/calibrate_voi.py`](archived/scripts/calibrate_voi.py)（新建 280 行）：独立后训无阈值 VoI 校准工具，冻结完训主干（`no_grad`）采样 `R ∈ [2, max_r]`，~2 分钟拟合 514 参 `VoIHead`（`energy_head` 257 + `halt_head` 257）并原子落盘 `<ckpt>.voi.pt`（`weights_only=True`），输出 `voi_halt_acc` / `voi_gain_corr` / `voi_loss` / `voi_mean_delta`，零拖累预训练。
- **配置、训练循环、健康探针、评估与 WebUI 同步精简**：
  - [`src/config.py`](src/config.py)、[`src/checkpoint.py`](src/checkpoint.py) 与 [`webui/train-drawer.js`](webui/train-drawer.js)：白名单由 **`38 项 → 22 项`**（纯 Python 零 `torch` 导入，补齐 22 项全量边界校验，克隆历史 run 自动滤除旧 v0.1.0 键）；[`archived/configs/loop-omni-50m.json`](archived/configs/loop-omni-50m.json) 与 [`archived/configs/loop-omni-50m-extrap.json`](archived/configs/loop-omni-50m-extrap.json) 同步 22 项，后者定稿**峰值=1 几何递减 `R ∈ [1, 8]`（`decay=0.75`, `E[R]=3.11`）** 100% 命中共享池 `CUDAGraph`；[`src/evaluate.py`](src/evaluate.py) 新增可选 `loop_steps` 透传支持任意多深度 `R` 评估。
  - [`src/train.py`](src/train.py)：移除在线 `VoI` 与 `bptt_steps`；`step_record` 补记真实 `loop_steps`；新增 `_assess_wddm_step` 按等效层数 `P + C*R + D` 归一化检测自身换页并增加 `[WDDM-EXT-CONTENTION]`（`ext_gpu_contention=True`）捕获外部 GPU 抢占；健康探针删除全部过时假告警（`film_*`/`stars_*`/`gdla_*`/`mla_read_gate`/`plan_lambda_abs`/`voi_*`），改为 50 步滑窗 `grad_high_frac_50`（`>=0.10` 红线 / `>=0.25` 严重）、放宽 `moe_core_loop_jaccard > 0.85`、接入 `warmup_steps` 豁免 `moe_core_max_load > 4.0x` warn、修复 `do_health_probe` 清零时序与 `mla_history` 跨桶边界 bug，新增 `h_orth_ratio`（`>2.5` warn）与 `loop_extrap16_delta_bpb`（`R→4R`）。
- **独立 QA 验收、真机 GPU 实测与废档清理**：
  - 全库回归实测 **`607 passed`**（30 个 `test/test_*.py`，`123.72s`，0 失败 / 0 跳过）；全部 **19 个 `webui/*.js`** 0 语法错误；22 键跨 Python/JS/JSON 100% 对齐且看板零 `torch`；历史 34 键归档 run（`runs/loop-omni-50m-20261215-161533`）在看板与对比 API 实测返回 `200` 零报错。
  - **12 步真机 GPU 冒烟与外推实测（`RTX 4060 Ti 8GB`, `configs/loop-omni-50m-extrap.json`, `B=8, T=1024, accum=4`）**：KDA NVRTC 全核 `0B spill`（`sm_89 cubin, ckpt_step=8, bwd_smem=22784B, 4blks/SM`）；稳态显存 **`2.021 GiB`**（峰 **`2.168 GiB`**，`alloc=0.671–0.676 GiB`）；`R=1..8` 全部 8 张共享池 `CUDAGraph` 100% 捕获零回退，复放吞吐 `R=1: 36,506 → R=4: 19,644 → R=8: 12,147 tok/s`，按 `decay=0.75 (E[R]=3.11)` 加权约 **`~22.8k tok/s`**（6,400 步全训约 **`~2.5h`**）；step 12 `[health] status=ok`（`h_orth_ratio=0.2465`, `moe_window_tokens=1,638,400` 精确 1:1）；`R=1..24` 推理外推显存平稳 `1.150 GiB`、`h_orth_ratio` 单调有界收敛（`0.1729 → 0.2465 → 0.2770 → 0.3033 → 0.3157`）；`scripts/calibrate_voi.py` 基于 `step_000012.pt` 实机通过并原子落盘 514 参 `step_000012.pt.voi.pt`。
  - 已彻底清理第 400 步熔断废档目录 `runs/loop-omni-50m-extrap-20261216-121904`（保留全部历史正式归档目录完好无损）。

## 2026-12-16 · Loop-Omni v0.1.0 50M 首轮正式完训、全栈 NVRTC/CUDAGraph 加速与控制台深度优化

- **`Loop-Omni-∞ 50M` 首轮正式完训（`runs/loop-omni-50m-20261215-161533`）**：
  - 采用 [`archived/configs/loop-omni-50m.json`](archived/configs/loop-omni-50m.json)（51,673,470 参数，BF16，SuperBPE-64k，`(4,4,4)` 三明治 + 3:1 `KDA:MLA` + 4:1 GDLA + IsoExp 6/24 MoE），完成 **6,400/6,400 步（209,715,200 tokens）** 零崩溃零红线全流程训练，总计算耗时 **9.09 小时**：
    - 前半场（加速前 `1–3484` 步，主动停止保存 `step_003484.pt`）：耗时 **6.98 小时**（中位 `5,022` / 均值 `4,775 tok/s`，`vram_res_max=4.48 GiB`）；
    - 后半场（WebUI 续训接入新内核 `3485–6400` 步，`micro=2`）：仅用 **2.11 小时**（中位 `13,076` / 均值 `12,973` / 峰值 `16,158 tok/s`，`vram_res_max=2.90 GiB`）。
  - 验证集 `val_bpb`（`32×8=256` 行 / `262,144` tokens）从 step 400 的 `2.3972` 单调降至 step 6400 的 **`1.3334`**（step 5200 进入 20% WSD 退火，`1.4408 → 1.3334` 净降 `-0.1074 bpb`）。
  - **终盘结构健康（step 6400）**：`core_rel_diff=0.628`、`infi_gamma_r=[1.0, 0.406851, 0.589631, 0.667248]`、`moe_core_active_ratio=1.00`（24/24 全活）、`moe_core_max_load=1.1149x`、`moe_bias_abs_max=0.3078`、`moe_core_loop_jaccard=0.5379`、`mla_max_logit_peak=37.56`（`muon_clip_rate=0.0`）、`gdla_lambda_mean=0.4735`、`film_scale_abs_mean=0.1523 / max=0.4971`（`film_sat_frac=0.02%`）。
  - **终盘 `step_006400.pt` 测试期循环深度扩展与外推定位**（256 行验证集实测）：`R=1: 1.5426` → `R=2: 1.4390 (-0.1036)` → `R=3: 1.3598 (-0.1828)` → **`R=4: 1.3334 (-0.2092)`**；外推未见过深度 `R=5: 1.3390 (+0.0056 vs R=4)`、`R=6: 1.3492 (+0.0158)`、`R=8: 1.3705 (+0.0371)`（稳定零发散；*注：当期曾误判轻微过冲源于 `mla_read_gate` 漂移，后经 v0.2.0 审计 CPU 取证证伪——`mla_read_gate` 已被 `post_attn_norm` 数学抵消，真实根因为正交工作区 $\lVert h_\perp\rVert$ 膨胀 `6.33→20.05` + `InfiLoop` 撞顶 + `film_net` 过拟合 `R=4`，见上方 v0.2.0 条目*）。
  - **配置甜点定格**：在真卡 `step_003484.pt` 多档实测后，将 [`archived/configs/loop-omni-50m.json`](archived/configs/loop-omni-50m.json) 默认配置更新为 **`micro_batch_size=8 + grad_checkpoint=true`**（`grad_accum_steps=4`、自动 `kda_ckpt_step=8`，峰值显存仅 **`~2.30 GiB`**，兼顾 16.5k–18.5k tok/s 高吞吐与对 WDDM 桌面显存波动的免疫）。
- **全栈 NVRTC / 批量 NorMuon / 异步预取 / WDDM CUDAGraph 深度加速**：
  - **核心融合算子（[`src/fused_ops_nvrtc.py`](src/fused_ops_nvrtc.py) 新）**：零第三方依赖 NVRTC CUDA C++ 实现分块在线 Softmax CE（`fused_cross_entropy_linear`，前向同步完成 `dx`/`dW` 并原位写 `dLogits`）、k=4 因果深度卷积+SiLU（`fused_causal_dwconv_k4_silu`，支持 C3 `reset_mask`）、带可选 AdaLN 调制的 `fused_anchor_rmsnorm`，全核 `local_spill_bytes == 0`。
  - **零同步 MoE 内核（[`src/moe_nvrtc.py`](src/moe_nvrtc.py) 新）**：`expert_counts_and_offsets` 用 `scatter_add_ + cumsum` 彻底消除 `torch.bincount` DtoH 同步；PTX 内联 TensorCore `mma.sync.aligned.m16n8k16` Grouped BF16 GEMM（`[E, out, in]` 原生布局零转置直读 FP32 主权重，正确处理 `M_e=0` 空专家与非 16 对齐边界）+ 融合 SwiGLU（`fused_swiglu` / `grouped_swiglu_nvrtc`），全核 `0B` spill。
  - **KDA v2 核与集成优化（[`src/legacy/kda_nvrtc.py`](src/legacy/kda_nvrtc.py)、[`src/legacy/loop_omni.py`](src/legacy/loop_omni.py)）**：KDA 核引入 `float2` 合并载入 SMEM、`__launch_bounds__(32)` 与可配 `CKPT_STEP=8/16`（`D=64, CKPT_STEP=8` 仅 22,784 B SMEM 实现 `sm_89` `4 blks/SM` 单波跑满，`0B` spill）；`MLAAttention` 合并 Q1+Q2 单次 SDPA、NoPE（`k.size(-2) > 1`）优先走 `CUDNN_ATTENTION`、`_track_max_logit` 改为无 DtoH 同步快路径，每微步复用单次 `_build_doc_causal_mask`。
  - **批量 NorMuon、异步预取与 WDDM CUDAGraph（[`src/optim.py`](src/optim.py)、[`src/dataloader.py`](src/dataloader.py)、[`src/checkpoint.py`](src/checkpoint.py)、[`src/train.py`](src/train.py)）**：`NorMuon` 按 `(device, m, n)` 打包 2D/3D 切片以 `torch.bmm` 批量执行 5 步 Polar Express 并配合 `_foreach` CWD，零权重衰减 `C-AdamW` 组在 CUDA 走 `_fused_adamw_`；`AsyncCudaPrefetcher` 使用双缓冲 pinned CPU→GPU 异步预取且保持 `TokenStream` 游标精确对齐已消费批；`checkpoint.py` 新增 `_EXEC_EQUIV_FIELDS`（`batch_tokens`/`rows_per_batch`/`sequence_len` 不变时允许续训切换微批与重算开关）；`train.py` 新增 `_CudaGraphMicroStep`（2 步侧流预热、紧缩 `p.grad` 消碎片、`thread_local` 捕获、同流共享 `MemPool` 给优化器、评估/探针/采样前 `pause()` 释放并在下步即时重捕）及 CLI `--micro-batch-size`、`--grad-checkpoint` / `--no-grad-checkpoint`、`--no-cuda-graph`。
- **控制台后端 5 项修复、去 `torch` 瘦身与 WebUI 纯前端重构**：
  - **去 `torch` 内存瘦身（[`src/config.py`](src/config.py)、[`src/dashboard.py`](src/dashboard.py)）**：将 `DEFAULT_LOOP_OMNI_PARAMS` 抽离至纯 Python `src/config.py`，`src.dashboard` 彻底零 `torch` 懒加载，Windows 提交内存从 `1,522.7 MB` 降至 `642.4 MB`（`WorkingSet 269.1 → 43.2 MB`）。
  - **5 项后端修复与读盘提速**：`dashboard.py` 新增 `_FileLRUCache(maxsize=6)` 按 `(path, size, mtime_ns)` 精确缓存校验后 JSON 与 level-2 gzip 响应及单次 C 侧 `json.loads` 快路径；`_parse_gpu_int` 与多路径 `nvidia-smi` 探测兼容 Windows 浮点 GPU 温度；`_post_generate_stream` 客户端断连在 `finally` 安全终止并回收子进程，`resolve_generate_checkpoint` 严格白名单校验；[`src/compare.py`](src/compare.py) `train_time_s` 统一为 `dt_s` 累加口径；[`src/stream.py`](src/stream.py) 过期或失步会话重连时先发 `rebuild` 标记再推快照。
  - **WebUI 纯前端重构（`webui/`）**：拆分为 4 个独立抽屉模块（[`webui/asset-drawers.js`](webui/asset-drawers.js)、[`webui/encode-drawer.js`](webui/encode-drawer.js)、[`webui/tok-train-drawer.js`](webui/tok-train-drawer.js)、[`webui/train-drawer.js`](webui/train-drawer.js)）；试跑/采样/评估按钮改为缺省可见禁用并带原因提示；SSE 改为 keyed 就地更新与视图脏标记惰性门控；[`webui/chart.js`](webui/chart.js) 修复大步数 `Math.min/max(...arr)` 栈溢出与负刻度并增加 EMA（0 / 0.9 / 0.98）与 P2–P98 去尖峰控制；全站业务 `confirm()` 统一替换为非阻塞暗色 [`confirmDialog`](webui/ui.js)。
- **验证**：全库回归实测 **`608 passed`**（30 个 `test_*.py`，`141.11s`，0 失败 / 0 跳过）；`node --check webui/*.js` 19 个 JS 文件 0 语法错误；全 NVRTC 核 `0B` local spill。
- **50M Round-2 v0.1.0 外推试水实验与冒烟记录（*历史 v0.1.0 方案，后续于第 400 步因 `STARS` 奇点熔断并已由上方 Loop-Omni v0.2.0 极简纯核全面取代*）**：
  - 历史 v0.1.0 对照尝试：在 v0.1.0 38 项配置基础上试验了 `R ∈ [1, 16]`（`decay=0.78`, `E[R]=4.24`）+ 在线 `voi_weight=0.1` + 晚步 `STARS=0.01` + 全深度完整反向（替换早期截断反向方案，采用非嵌套 Core 分段重计算 + 重算期 `record_stats` 屏蔽 + 深尾复用共享 `MemPool`）；
  - 历史冒烟实测（`RTX 4060 Ti 8GB`, `B=8, T=1024, accum=4`）：8 步冒烟全核 `0B` spill、峰值 `vram_res_gib=2.590 GiB`、步均值 `18,857 tok/s`、`moe_window_tokens=1,146,880` 精确 1:1；后续正式起训至第 400 步因 `STARS` 奇点触发健康熔断，驱动全面审查与 v0.2.0 精简重构（现行配置与实测结果以上方 v0.2.0 条目为准）。

## 2026-12-15 · 64k SuperBPE 词表引擎与 Loop-Omni v0.1.0 50M 全栈加固（4d8345d）

- **前置缺陷修复与多格式语料直读（`e430190`）**：修复 `optim.py` 嵌入参数分组、`bpe.py` 独立单数字切分与 `vocab_size <= 65536` `uint16` 边界、`checkpoint.py` 统一 `map_location="cpu"` 消除加载双份峰值；新增 [`src/corpus_io.py`](src/corpus_io.py)，令 `tok_encode` 与 `tok_train` 支持 `.jsonl` / `.jsonl.gz` / `.parquet` + MNBVC 流式直读。
- **64k 两阶段 SuperBPE 词表引擎与工作台升级（`747e281`）**：[`src/bpe.py`](src/bpe.py) 与 MSVC C++17 原生扩展（[`src/_bpe_native.cpp`](src/_bpe_native.cpp) / [`src/_bpe_native.py`](src/_bpe_native.py)）支持 `version=2` 跨词合并（`superbpe_transition=57344`）、256 原生控制槽（`bos_id=65280`）、5% BPE-Dropout 与单数字隔离；在 16 桶 100M 去官话多域语料上耗时 35.42s 完训产出 `assets/tokenizer/superbpe-64k/`（`fingerprint=bpe-65536-6f668b5f`）；控制台升级流程导航工作台、数据抽样与分桶预览、分词实验室 4 色胶囊试切与双词表对比、多桶词表预设抽屉。
- **Loop-Omni-∞ 总规格书与 50M 代理全栈加固（`a6e440c` / `e6bfaaf` / `4d8345d`）**：定稿 [`archived/docs/loop_omni_infinity_master_spec.md`](archived/docs/loop_omni_infinity_master_spec.md) 并落地 [`src/legacy/loop_omni.py`](src/legacy/loop_omni.py)、[`src/legacy/kda_nvrtc.py`](src/legacy/kda_nvrtc.py)、[`archived/configs/loop-omni-50m.json`](archived/configs/loop-omni-50m.json) 与 [`scripts/prepare_50m_mix.py`](scripts/prepare_50m_mix.py)：`(4,4,4)` 三明治 + 3:1 `KDA:MLA` + 因子化 `4:1 GDLA` + C3 文档块对角掩码 + 有界零初 AdaLN + `InfiLoop` 双保险（$D_0 \equiv 0, 2\tanh$）+ 瓶颈 `PreludePlanSlots` + `IsoExp MoE`（`sigmoid+bias` + 真物理 3-Phase）+ `Dense SwiGLU KDA-MTP` + 5 组白名单 `NorMuon` + 无同步 `MuonClip` + 三层结构健康探针与自动熔断；经 `prepare_50m_mix.py` 自然切块、256 槽蓄水池文档级实时缺口交错与五道 `mix_manifest.json` 门禁产出 `268.4M` tokens 分片（时点测试 `325 passed`）。

## 2026-11-29 · d12-10b 预训练完结验收与项目整理

- **d12-10b 正式训练完成**（`runs/d12-10b-20261013-013650`，`2026-10-13 01:36` → `2026-11-25 00:37`）：12 层 / 1.35 亿参数 / 10,000,007,168 tokens / 305,176 步（`epoch 0` 完整走完，历经 18 次断点续训；有效 GPU 耗时 **158.70 小时**，含重做步实跑 **162.78 小时**，有效平均吞吐 **17,503 tok/s**）；最终 **val bpb 0.9843**（最低 `0.9839` @305,000 步）。
- **终版采样与复制倾向探针（`step_305176.pt`）**：
  - `src.sample --eval` 复测 `val bpb 0.9843` 与终态日志一致，产物写入 `samples/step_305176_manual.txt`。
  - `src.generate` 多提示词试跑对比：无约束基线（`1.0 / 0`）仍会在长续写中陷入连续数字或短语循环（如「`0000000，0000000`」「`华纳兄弟影业、美国华纳兄弟影业`」）；v0.19.2 默认解码约束（`1.15 / 3`）在 4 组提示词下均消除逐字重复（句法流畅，事实性受限于 135M 容量）。
  - `probe_copy_tendency.py`：`mean loss 2.7274`、`mean P(重复上一token) 0.0118`（**1.18%**，较 200M / 242k 的 1.2%~1.35% 微降，仍为语料基线 0.13% 的 ~9 倍）、`P(重复)>0.5 占比 1.12%`、`loss p50/p90/p99 = 1.339 / 7.531 / 12.341`。
- **跨分片无偏 bpb 复核**（`EVAL_BATCH_ROWS = 8`，固定 32 行 = 65,536 tok；`val_wide` 为 20 批 = 327,680 tok）：
  - `step_242000`：`val_official 1.1764` / `val_wide 1.1946` / `zh_head_2020_40 1.1311` / `zh_middle_2020_40 1.1123`
  - `step_278000`：`val_official 1.1236` / `val_wide 1.1495` / `zh_head_2020_40 1.0848` / `zh_middle_2020_40 1.0782`
  - `step_305176`：`val_official 0.9843` / `val_wide 1.0050` / `zh_head_2020_40 0.9556` / `zh_middle_2020_40 1.0484`
  - 结论：`step 278,583` 起数据流从 `2020-40_zh_middle` 切回 `2020-45_zh_head`（验证集亦切自 `2020-45_zh_head_0003`）；`278k → 305k` 间 `zh_middle` 真实下降 `-0.0298`（LR 退火贡献），而 `zh_head` / `val` 下降 `-0.13 ~ -0.14`（其中约 `-0.10 ~ -0.11` 来自末段高质量 `zh_head` 分片退火与域对齐效应）。
- **项目整理与磁盘清理（合计释放 289.15 GB / 269.29 GiB）**：
  - 4 个正式 run（`d12-10b` / `d12-200m` / `d4-100m` / `d4-100m-fp8`）各自仅保留最后 1 个终版 `.pt`，裁剪 175 个中间检查点（释放 **275.77 GB**）。
  - 清理 28 个压测/失败/冒烟 run 目录（释放 **13.29 GB**）与 3 个一次性基准日志（保留 `runs/tok-bpe-32k.log`）；清理后 `runs/` 占 **3.78 GB**。
  - 清理 `data/_verify/` 与 `data/test-corpus-small/`（释放 **85.76 MB**；44 集编码数据 `20.81 GB` 与 `toy-corpus-byte-v1` 完整保留）；移除 6 个 `configs/bench-*.json`；重置 `console/queue.json` 为 `[]`（保留 `console/data-sources.json`）；清理 Python 缓存（1.90 MB）。
- **代码、前端与文档深度整理**：移除 `src/bpe.py`、`test/test_stream.py`、`scripts/probe_penalty_gen.py` 未使用导入，修复 `scripts/` 4 个脚本 `SyntaxWarning` 与 `src/evaluate.py` 失效注释；消除 `test_dashboard.py` 与 `test_jobs.py` 共 48 条 `ResourceWarning`；清理 `webui/style.css` 遗留死样式/变量与 `run-detail.js`/`space.js` 多余导出；移除 `test/.gitkeep` 与零字节日志，补齐 `src/dashboard.py` 7 条接口 docstring、`model-training.md` 模块与测试表（`fp8.py` 及 3 个测试）和 `README.md` 工作台与命令说明；`pytest -W default` 全量 264 项零告警通过。

## v0.19.2 — 2026-11-02 · 解码约束：重复惩罚 + 禁重复 n-gram

- **问题**：135M 模型存在强重复倾向（200M 与 10B 两个规模的 copy 探针都是 mean P(重复) ≈ 1.2~1.35%，是语料基线 0.13% 的 ~9 倍，且不随训练量消退）。实测解码层：基线（T=0.8 / top_k=50）distinct-2 仅 **0.845**（长 prompt 0.751）；**greedy 直接锁进循环**（最长重复片段撞上限 23）。
- **修改**：`GPT.generate_iter` / `generate` 新增 `repetition_penalty`（HF 语义：正 logit 除以它、负 logit 乘以它）与 `no_repeat_ngram_size`（禁止产生重复的该长度 n-gram）；两者默认关闭（1.0 / 0），旧调用行为不变。`sample_and_save` 默认 **1.15 / 3**；`src/generate.py`（控制台试跑）新增 `--repetition-penalty` / `--no-repeat-ngram-size`（默认同）。
- **扫值（3 prompt × 3 seed，80 token）**：penalty 1.0 → distinct-2 0.845；1.15 → 0.959；1.30 → 0.977；**1.15 + ngram3 → 0.975 / 最长重复片段 11 → 2**；1.20 + ngram3 → 0.982 / 2。取 **1.15 + 3**（保守，避免过度压制合理重复）。
- **真机对比**（step_242000，「中国的首都是」/ 80 token）：无约束 →「首都是韩国的韩国男性…喝喝绿茶…」（逐字重复）→ 新默认 → 逐字重复消失。
- **边界**：解码约束只能治「逐字重复」，治不了「同构句式的语义重复」与常识缺失（模型仍会答「首都是海王」）——那是 135M 容量 + 44 集新闻语料的能力上限。
- **测试**：264 全绿（+5：惩罚正负号语义 / 禁 3-gram 选点 / 禁 1-gram / 端到端无重复 token / 参数校验）。

## v0.19.1 — 2026-11-02 · 评估口径与显存参数解耦（EVAL_BATCH_ROWS）

- **问题**：`do_eval` / `sample.py --eval` 把训练的 `micro_batch_size` 当评估装载行数——评估集大小 = `eval_batches × micro × seq_len`。micro 是显存参数，改它就会改变评估口径（d12-10b：micro=2 → 4 批 × 2 行 = **16,384 token**），且该评估集每次取的是验证流开头一段连续文本（难度低于整体约 10%）。实测后果：单次 bpb 标准误≈±0.02，监控曲线出现假的「触底后 +4.2%」。
- **修改**：`src/evaluate.py` 新增 `EVAL_BATCH_ROWS = 8`（评估装载的每批行数，固定值）；`train.py::do_eval` 与 `sample.py --eval` 不再传 `micro`。评估集 = `eval_batches × 8` 行（d12-10b：4×8 = 32 行 = **65,536 token**，原 16,384，噪声从 ±0.02 降到 ±0.01）。
- **检查点校验**：新增「监控字段」白名单（`eval.eval_every` / `eval.eval_batches` / `eval.sample_every` / `eval.sample_prompts`）——它们只影响评估/采样行为，不影响权重、数据流或优化，差异**直接忽略**；「计划字段」（`train.total_tokens` / `train.num_steps`）语义不变（仍返回差异、触发延长接管段）。改评估频率/批数不再阻断续训。
- **实测验证**（d12-10b / step 242000）：旧口径（8 行）1.0981 → 新口径（32 行）**1.1764**；独立用 20 批（82K token）测同一检查点为 1.1816——差 0.005（噪声内）。**结论：历史 val bpb 系统性偏低约 0.08，跨口径不可直接比较**（新口径的阈值要重定）。
- **测试**：259 全绿（+2：`test_assert_matches_monitor_fields_allowed` / `test_eval_rows_independent_of_micro`）。

## v0.19.0 — 2026-10-15 · 流式推送改造（统一 gzip 管线 + per-客户端消息序列）

- **统一编码管线（gzip，不区分）**：所有响应（REST / SSE 帧流 / NDJSON 流 / 静态文件）经同一编码出口，按 `Accept-Encoding` 协商（取消「≥1KB + JSON/text」阈值）；SSE 与 NDJSON 接流式压缩（`GzipStream`——每帧 `compress + Z_SYNC_FLUSH`，帧级实时；连接收尾 flush）。
- **推送改为 per-客户端消息序列（不广播）**：每个客户端一条独立序列——独立编号（消息 `id` 单调递增）、独立发送进度。**架构：单一写者 + 消息传递（零锁）**——观察线程（唯一生产者）独占全部「数据 → 消息」状态（域组装 / run 增量读取 / 每客户端编号器与已发历史 / 重发与重建生成）；每连接一个发送循环（只消费自己的队列、只写自己的 socket——gzip 状态与心跳归它）；handler 只投递连接事件（connect / disconnect / resend）——无共享可变状态、无锁。客户端只维护一个数字 `last`（已收最大 id）：跳号（`id ≠ last+1`）即丢帧 + `POST /api/stream/resync`（带 last）→ 服务端重发缺口；重连（建连带 `client`/`last`）按缺口续推。重发依据 = 每客户端已发窗口（`id → 重放依据`：域/静态件/低频件重发当前值，metrics 按数据段精确重读；每拍推进受限段数，每客户端各自节流）；窗口外 / 服务端重启 → 全量重建（序列续编 + `rebuild` 标记 + 初始批次）。慢客户端：发送队列满即断开（它自行重连按缺口续传）。
- **「全量 = 前缀为零的增量」**：初始批次即普通分段消息（`snapshot` 域快照 → 运行中训练逐个推 `run-static` / `run-files` / `run-metrics`〔分段上限 256KB〕/ `run-log`〔尾部窗口〕/ `run-sample`）——取消 v0.18.0 的预推送巨型帧（run-detail）。
- **前端**：`stream.js`（client id + last 维护 + 跳号上报 + 重连带参）；`run-detail.js`（运行中 = 纯缓存渐进渲染、零请求——数据自连接起持续流入；冷 run = REST 首拉；关闭冷详情清缓存）；`app.js`（`rebuild` 分发 → 清详情缓存重建；离开冷详情清缓存）；`space.js`（`resetAll` / 日志 `logOffsets` 防重）。旧机制全删：广播（`PushConnection` / `_broadcast`）、`RunFeed` 全局观察、`details_provider` 预推送、前端 `prefillDetail` / `resyncDetail`。
- **验收与修正（同批）**：协议测试挖出三处缺陷——① 死锁（锁序交叉互等；修复思路经 Jerry 指正后改为**移除锁本身**：单一写者 + 消息传递）；② 写失败烧号（编号在发送前推进 → 下游收到跳号）；③ 批次中断续推（初始批次逐段保留进度，断开重入从断点继续、不重不漏）。
- **验证**：257 测试全绿（`test_stream.py` 重写：编号 / 初始批次与分段 / 增量 / 新 run 出生 / 域更新 / 重写 reset / 缺口重发 / 窗口外重建 / 连接替换 / 断线停推 / 会话清理 / 断点续推 / 真线程冒烟；`test_dashboard` 流用例更新 + **SSE + gzip 组合**用例）。真实数据实测（运行中 d12-10b，metrics 16.9MB）：初始批次 73 帧 / 15.86MB（gzip 等效 3.95MB——4.0×）/ 0.97s；增量零落后衔接；断线重发 3 帧 / 原编号连续。**已重启生效；本机 + 公网验收全过**——协议级（跳号重发原编号连续；3s 下载 gzip 4.11MB vs 明文 15.95MB）；浏览器（打开零请求；运行中详情零请求 + 增量实时；冷 run 开/关/再开 = 拉取/清理/再拉取；重启重连自动恢复；旧 tab 与新 tab 均正常）；**公网**（主页面 DCL 6.5s、零请求；详情零请求——数据自连接起流入、增量实时；初始批次 16MB→gzip ~4MB 单次传输）。

## v0.18.0 — 2026-10-14 · 实时推送（SSE 下行流 + 前端缓存空间）

- **控制台数据链路重构：5 秒轮询 → 服务端推送（与 Pando 推送形态同构）**。服务端新增 `src/stream.py`：① `GET /api/stream`（SSE 下行长流——事件帧 snapshot / update / run-metrics / run-log / run-files / ping；心跳 15 秒防静默死链；未装配显式 503）；② `StreamHub`——连接注册（每连接发送队列，慢客户端哨兵放弃）+ 观察循环（按节奏组装 → 与上轮对比 → 仅变化域广播；无连接整轮跳过）+ `wake`（POST/PUT/DELETE 处理完成即触发一轮）；③ `RunFeed`——run 详情增量源（metrics / 日志按字节 offset 增量、半行留待下轮；低频件变化推送；重写检测自动重置；观察 runs 目录全部 run，与「谁发起」无关）。REST 组装提取为模块级共享函数（overview / monitor / queue）——端点与推送单一来源。
- **前端缓存空间（数据与显示分离）**：新增 `webui/stream.js`（SSE 连接 / 帧解析 / 1s-5s 退避重连 / 状态通知）+ `webui/space.js`（六域 + run 详情缓存）；`app.js` 装配改为「推送 → 空间 → 渲染」——5 秒 tick 轮询退役、动作后等推送（onChanged 机制清除）、顶栏连接状态指示；`run-detail.js` 详情缓存（打开过即零请求切回）+ 推送帧应用 + 重连补差（REST 增量 + 日志尾部替换），图表保持全量点不降采样。
- **语义变更**：资源采样从「请求驱动」改为「连接驱动」（无客户端连接时不采样）。
- **预推送（同批补）**：连接建立时紧随快照帧推送 `run-detail` 帧（每个运行中训练一帧：metrics 全量 + 日志尾部 + 静态件 + 低频件 + 最新样本文本）——前端预填充详情缓存，运行中训练打开后 0 加载 0 请求；`RunFeed.snapshot_detail` 全量读并将增量基准对齐到读取末尾（与后续增量帧不重不漏）。顺带修复重写检测的小文件误判（首部采样范围改「已消费区前缀」共同长度比较——`metrics_stats` 同源修复）。
- **验证**（本机 + 公网实测）：254 测试全绿（新增 test_stream 15 + SSE HTTP 冒烟 2 + serve 装配路径 1 + 预推送 5）；前端语法检查与 import/export 对账通过。实时性——活跃训练（d12-10b）活跃条 / 列表 / 详情秒级更新（step 持续前进）、外部文件变化（新建 run → 追加行）≤3s 反映到 UI（前端 0 请求）；零请求——切页往返 0 请求、详情打开后 8 秒 0 请求（纯推送）、详情切走切回 0 请求；断线重连——中断数据流 0.4s 内「重连中…」→ 自动重连恢复 → 重连补差（打开的详情拉增量）；公网——SSE 经 Cloudflare Tunnel 建立、帧无缓冲（step 持续前进）。顺带清 v0.17.0 遗留欠账：gzip 生效（导航 4.3KB）；详情「请求数」远优于目标（推送化后打开后 0 请求）。
- **已知边界**：runs / overview 帧为全量对象（活跃时约数十 KB / 1~5 秒——本机与公网体感正常；如需再降可改差分）；公网首屏 DCL ~5s（静态资源逐个经隧道——与推送无关）。

## v0.17.0 — 2026-10-14

- **控制台数据流改造：观察层不再做收集（四热点的根解）**。① **作业事实层换代（进程扫描退役）**：`activity.snapshot` 重写为「三域 job.json 记录 + 毫秒级存活探测 + 尾部进度」——WMI 进程表扫描（实测 2.1~2.9s/次、并发时各请求各扫一份）整体删除；tok_encode / tok_train 改为**进程自写** job.json（`write_job_record`——与训练对齐，单一写者）；`spawn_detached` 注入 `MT_SOURCE=console` 来源标记（外部启动按 external 显示）；degraded 降级状态与 processes_known 参数族清退。② **大数据读取层换代（增量模型 · 规模解耦）**：新增 `read_jsonl_range`（只消费到最后一个换行——半行留待下轮）与 `metrics_stats` 增量统计缓存（offset + 首部字节 + mtime 三重判据；文件增长只解析新增段）——summarize_run / classify_status / queue_run_status 全部改用增量统计（terminal_status_from_stats / last_step_no_from_stats 承接代际语义）；`/api/run/<n>/metrics` 新形态（无参 = 全量包裹 {events, offset, mtime}；?since&mtime = 增量；重写检测返回 reset + 全量）；read_log_tail 改尾部窗口读（256KB）。③ **详情页增量同步（图表不降采样）**：打开一次全量 → 每 5s 只拉新增事件 append → 全量点重绘（图表任何时刻 = 文件全量点集）；静态件打开一次、低频组（检查点/文件/采样）30s——详情稳态请求 9/5s → 2~3/5s、传输 10.7MB/5s → KB 级。④ **首屏解耦与故障闭合**：routeFromHash 先于 tick（骨架立即出壳）；index.html 内联加载监测（资源错误 / 12s 超时 → 提示 + 自动重试一次，sessionStorage 防循环）。
- **验证**：230 测试全绿（+5：read_jsonl_range 边界 / 增量对拍 / 半行 / 重写重置 / HTTP 增量与 reset；−4 旧进程扫描测试）。等效延迟（本机函数级实测）：list_runs 冷建缓存 474ms（一次性）→ 热 12.8ms；summarize_run（大 run 11MB）1.1ms；/api/activity 2.1~6s → 9~40ms。失败注入验证（临时 404 模块 → 提示 + 自动重试链）。
- **公网修复（同日晚补）**：公网实测暴露两个问题——① **重复全量请求风暴**（首拉未完成期间，公网 10.7MB 需 49s，tick 每 5s 重复发起全量——无防重门 → 并发堆积、带宽互挤 → 首拉永不完成；本机 0.5s 秒回故未暴露）：修复 = 首拉完成标记（mReady——首拉期间跳过刷新 / 同 run 首拉中不重开 / 失败解锁交刷新重试）。② **上行无压缩**（10.7MB JSON 原样经隧道 225KB/s → 49s）：修复 = 响应级 gzip（Accept-Encoding 感知；application/json 与 text/* ≥1KB 自动压缩）。验证：公网点击详情——修复前永不渲染；修复后全量落地并渲染（231 测试全绿，+gzip 用例）。
- **已知边界**：详情页首拉仍为全量（跑满 ~50MB 一次性，低频；gzip 后公网 ~10s 级）；compare 全量读保持（低频主动）；运行时全链实测随控制台重启生效。

## v0.16.1 — 2026-10-12

- **队列驱动换代：全事件化（无周期性轮询）**。① **完成事件**：启动任务时经 spawn 注入点捕获进程句柄（Popen）——等待线程在进程退出瞬间标终态并衔接下一任务。② **继承恢复**：控制台重启后，running 条目按活跃进程表（runs/*/job.json 的 pid）重开句柄挂等待（`wait_process_exit`：OpenProcess(SYNCHRONIZE) + WaitForSingleObject——句柄一经打开即锁定内核对象，pid 复用不影响）；进程已结束的直接按终态事件结算。③ **外部训练等待**：队列发现「有等待任务 + 系统忙 + 无自管任务」时对活跃进程挂等待，全部结束即衔接（不再有「队头挂着等下次触发」的缺口）；外部结束→运行的等待跨度为进程实际寿命（实测 6.3s / 进程 6s）。④ **忙碌判定换零件**：activity 全量进程表扫描（PowerShell 0.5~2s）→ job.json pid 存活检查（`active_training_procs`；ctypes 微秒级）——提交 / 重排响应 1~3s → ~20ms（实测 8~24ms）。⑤ **状态判定换零件**：`queue_run_status` = pid 存活 + 终态事件 / 活动时间兜底（不再依赖 activity）；删除保护与续训判定归一同一口径。删除 30 秒循环泵（PUMP_INTERVAL_S / _loop 全删）——等待全部挂在进程句柄上。
- **健壮性小修**：queue.json 载入对「非 dict 元素」过滤（防坏数据令泵崩溃）。
- **验证**：227 测试全绿（事件衔接 / settle 幂等 / 继承恢复 / 外部等待 / 失联结算等全新覆盖）；实机（10B 运行中）——外部等待链脚本级验证（外部进程 6s 结束 → 6.3s 即衔接）；继承恢复实机（重启后 running 条目正确挂句柄等待、不误结算）；提交 24ms / 重排 8ms / 重启后正确识别 10B 存活。
- **已知边界**：worktree / 其它 runs 目录里的训练不在 job.json 扫描范围（原全量扫描可撞见）——控制台提交时可能与这类实验训练并跑（互抢 GPU，不影响数据）。

## v0.16.0 — 2026-10-12

- **队列升级为右侧卡片栏**（拖拽排序 / 拖拽删除）：任务卡片按「运行中置顶 → 等待中（调度顺序）→ 已结束（灰显）」排列；拖拽等待卡片改变顺序（`POST /api/queue/reorder`——等待集合一致性校验，漂移拒绝）；按住拖动时栏底浮现红色渐变删除区（渐显入、拖入高亮），拖入即删除（条目为未启动任务，两段手势即确认）；拖拽排序后自动泵一次（空闲时拖到队头的任务立即启动）；窄屏（<1100px）自动隐藏。旧「队列摘要条 + 管理抽屉 + 立即启动」删除（拖拽取代）。
- **添加任务统一为一个入口**：「＋ 添加任务」抽屉（队列栏与预训练工作区同指）含两个来源——「新建训练」（全表单；「载入」下拉分两组：配置库 / 从 run 载入＝重跑）与「续训」（新端点 `GET /api/resume-candidates`——有检查点且未跑满的 run 列表）。发起 / 重跑 / 续训三个动作收敛为同一条提交路径（`_submit` = 入队 + 立即尝试启动）；run 详情页的「续训 / 重跑」按钮移除（能力归入统一入口）；`queue.start_item` 与 `POST /api/queue/<id>/start` 删除。
- **队列任务模型升级**：条目含类型（train / resume）；resume 任务由装配层分派 `start_resume`；`queue.add` 新签名（kind / name / intent / run）。**classify_status 代际修复**——run 目录可含多代（续训写 `resume` 事件、计划演化写 `extend`）：从尾部扫描第一条 exit / resume / extend——exit 判该代终结、resume / extend 判新代进行（修复「续训中的 run 按旧 exit 误判已完成」）；非代际事件（step / eval / ckpt / sample）跳过。
- **验证**：222 测试全绿（+7：代际分类 5 场景 / 重跑提交 / 可续训列表 / 重排与校验 / resume 任务启动 / 提交空闲忙时适配）；浏览器实测（拖拽排序顺序生效 + 拖入删除区高亮并删除 + 统一入口两来源 + 续训卡片入栏 + run 页按钮移除 + 空状态）；真实训练运行中全程验证（忙时提交正确排队、控制台重启不影响训练）。

## v0.15.1 — 2026-10-12

- **修复队列连环启动竞态**：两次泵调用间隔小于「启动空窗」（run 目录刚建、config / metrics 未写出）时，进行中条目被误标已结束、进程快照未刷新——泵连环秒启动第二个训练。修复：活动时间判定归位到统一定义（`_latest_mtime`——空窗期取目录 mtime，正确判进行中）；泵的结局判定补「失联 → failed」（run 目录不存在时记失败，不永久卡住队列）；启动条件补「队列无进行中条目」。同时修复空窗期删除端点误放行、失联条目永久卡队列两个隐患。
- **发起入口收敛为一个**：训练「提交」成为唯一入口——提交 = 入队 + 立即尝试启动（空闲当场启动；忙则排队、空闲自动衔接）；删除并列的「直接启动 / 加入队列」双入口（`POST /api/queue` 入队端点删除；`POST /api/jobs` 语义改为提交）；发起抽屉按钮组收敛为「校验预览 / 保存到配置库 / 保存并发起 / 发起」。队列「立即启动 / 移除」保留为管理动作。
- **验证**：215 测试全绿（+1：提交空闲 / 提交忙时两项）；实机双泵连发不再连环启动 + 完成后自动衔接；忙时提交正确排队（真实训练运行中实测）；UI 按钮组浏览器实测；「控制台重启不影响训练」活体验证（重启期间训练进程持续出步）。

## v0.15.0 — 2026-10-12

- **数据流模型换代：文档打包 → 多文件顺序窗口流（零丢弃 · 精确位置）**：一组分片视为一条文档流（跨文件自然拼接）、从流上按序切窗（行 = sequence_len + 1 个连续 token）；每个 token 恰好被消费一次（仅区间末端不足一行的残段例外）。位置状态 = 流位置 + epoch + 语料前缀指纹（已消费区涉及的分片）；恢复逐位一致（无重放、无遗漏），语料前缀变化时显式报错、语料追加不受影响。取代并删除 `BestFitPacker`（BOS 对齐打包）及其水位线恢复语义——原机制三项实证缺陷：超长文档滞留（水位线失真——实测消费 42 万篇、水位线仅推进 720）、裁剪丢弃、恢复重放（实测 42 万篇级）。
- **训练计划演化：延长训练（同一 run 追加接管段）**：检查点一致性校验分层——「计划字段」（total_tokens / num_steps）允许演化（差异返回由调用方记录），其余任何差异仍严格拒绝；resume 时数据续点按「已训 token 数」恒等式（每步推进 = 行数 × 行长；旧代位置记录自动识别并弃用），学习率按接管段调度（段坐标 + 起点倍率 = 检查点末步倍率，连续接入）；run 记录 `extend` 事件；控制台续训校验改以 intent.json 推导（计划延长后可续训）。
- **验证**：211 测试全绿（数据流新测试 14 项：跨文件拼接 / 区间回绕 / 零丢弃恒等式 / 精确恢复 / 前缀指纹；延长端到端：旧代分支 + 段调度 lr 断言 + 位置守恒；校验分层；位级等价回归保持）；44 集真实编码产物链小训练实测（val 切点 43:250747712 对账一致；训练 / 评估 / 检查点全链）；d12-200m 检查点延长兼容 dry 验证通过（旧记录识别 / 恒等式续点 200,113,536 试读 / 接管段 0.05 → 0.0975）。

## v0.14.2 — 2026-10-04

- **试跑（推理）支持流式输出**：生成过程逐 token 实时显示（打字机效果）。实现：模型层 `generate_iter`（流式生成接口；`generate` 改为其收集器，同一条采样过程）；`src/generate.py --stream`（NDJSON 事件：start / token / done——token 为增量解码不裂字符，done 含完整文本供最终校正）；`POST /api/run/<name>/generate_stream`（子进程输出逐行转发；HTTP/1.0 连接关闭结束）；前端 `postStream`（fetch 流式读取）。同步端点保留（单次返回完整结果）。
- **验证**：208 测试全绿（+3：流式事件序列 / 端点转发 / 进程失败收尾）；浏览器端到端（80 token 生成——观察器记录 81 次逐字更新、约 30ms/token，含加载 5.2 秒完成）。

## v0.14.1 — 2026-10-04

- **控制台新增「试跑」（简易推理）**：训练记录 → 检查点区「试跑」按钮——任意提示词 + 生成长度/温度/top-k → 展示续写结果（含 token 数 / 耗时 / 检查点步数）；训练运行时共享 GPU（抽屉内提示）。后端：`src/generate.py`（薄入口，stdout 单行 JSON）+ `POST /api/run/<name>/generate`（同步子进程，300 秒超时，并发防呆）。
- **兼容修复（两处，同一根因）**：「后期新增字段」导致旧文档读取失败——`train.compute` 缺失时按 bf16 解释（config 推导级）；检查点一致性校验对旧快照补齐已知新增字段默认值（内存补齐，不掩盖真差异）——历史 run 的试跑 / 采样 / 续训恢复可用。
- **验证**：205 测试全绿（+4：generate 入口 4 项 + 端点 2 项 - 合并计）；浏览器端到端（GPU 真实生成 32 token / 1.35 秒；训练中提示正确显示）；CPU 端到端（generate 输出含全部字段的 JSON）。

## v0.14.0 — 2026-10-04

- **训练内核：分块损失**——输出层「线性 + 交叉熵」按位置分块（输出分数不物化全量；反向逐块重算）；数学等价（损失与全部参数梯度逐项对拍）。训练显存占用约 6.8GB → 3.7GB（8GB 卡上消除系统换页）；评估 bpb 同步改行级前向。
- **训练内核：FP8 实验路径**——`train.compute`（bf16 / fp8）线性层矩阵乘 8 位计算（tensorwise 动态缩放；e4m3 前向 / e5m2 梯度；torch._scaled_mm）；嵌入 / 归一化 / 旋转位置编码 / 注意力分数 / 损失归约保持计算精度；权重与优化器状态保持 fp32（检查点与续训不受影响）；装配期校验硬件（算力 ≥ 8.9）与维度（16 的倍数）。测试 8 项（含数值 / 梯度对拍与端到端）。
- **小基线完整跑通**：d4-100m（4 层 / 1992 万参数 / 1 亿 token）——3052 步 / 34.6 分钟（平均 0.678 秒/步、零换页慢步）、最终 val bpb 1.62；数据管线（多文档 best-fit 打包）全程实战。
- **控制台重构（流程导航形态）**：左侧「工作流程」导航（数据准备 → 词表 → 预训练 → 后训练）+ 阶段视图（标题 + 一句话说明 + 资产卡片 + 操作）；训练记录类型徽章与测试折叠（默认收起 + 一键清空）；词表训练完整入口（`jobs.start_tok_train` + `POST /api/tok_train` + 发起抽屉）；活跃条按进程 pid + 创建时间反查 run 目录（修复「(未命名)」；含 pid 复用防护）；产物状态新增「就绪」（无目标记录时不再误标「部分」）。
- **验证**：201 测试全绿（含 GPU FP8 8 项）；浏览器端到端（四页导航 / 卡片操作 / 测试折叠 / 就绪徽章 / 详情页全链）。

## v0.13.0 — 2026-10-03

- **通知中心**（console-design §13.5 批 3）：状态转移检测（前端对比前后快照）——训练 `running→done/error` 通知（stopped/ended 静默）、编码作业消失按产物状态通知（用户主动停止不误报）；顶栏铃铛 + 未读计数 + 通知抽屉（localStorage 历史上限 50）；系统通知可选开关（Notification API，窗口不在前台时弹出；默认关）。
- **配置编辑器全表单化**（§13.5 批 3）：发起训练从裸 JSON 改为 26 字段分节表单（基本信息 / 模型 / 数据 / 训练 / 评估 / 检查点；类型感知控件与空值语义；自动生成 JSON 预览）；校验错误字段级定位（高亮 + 滚动）；run「克隆」——从 intent.json 预填（name 自动加 -copy 后缀）。
- **训练作业队列**（§13.5 批 3）：`src/queue.py`（queue.json 持久化；泵 = 控制台守护线程 30 秒检查——空闲时自动启动队头、running 条目终态记录；控制台关闭时队列暂停）；API（GET/POST /api/queue + remove/start/pump）；前端——发起抽屉「加入队列」、活跃条队列摘要条、队列管理抽屉（立即启动 / 移除）。
- **验证**：170 测试全绿；浏览器端到端（通知真实链路〔训练完成 toast + 铃铛；用户停止不误报〕；全表单〔校验预览 + depth=0 错误定位实测〕；克隆预填；队列真实链路〔入队 2 个 → 全部自动衔接跑完 done〕）。

## v0.12.0 — 2026-10-03

- **训练闭环**（console-design §13.5 批 2）：检查点管理界面（`GET /api/run/<name>/checkpoints` 列表 + `DELETE .../checkpoints/<file>` 删除〔运行中拒绝〕）；`POST /api/run/<name>/resume` 从最新检查点续训（前置校验：非运行中 / 有检查点 / 未跑满）；`POST /api/run/<name>/sample` 手动采样 / 评估（子进程；日志 → samples/manual.log，`GET .../manual-log` 读取）；run 详情新增检查点区与文件区。
- **文件资源管理**（§13.2）：新增模块 `src/files.py`（四资产域白名单：sources / derived / runs / tokenizers——resolve + relative_to 校验；列目录 / 资源管理器打开 / 单文件删除）；接口 `GET /api/files`、`POST /api/files/open`、`POST /api/files/delete`（运行中拒绝）、`DELETE /api/tokenizers/<name>`；前端——数据卡「数据集」区块与详情抽屉（分片清单 / 目录导航 / 打开 / 删除文件）、产物抽屉（打开文件夹 / 校验）、词表抽屉（打开 / 删除）。
- **产物校验**（§13.2 要点 4）：`POST /api/derived/<name>/verify`——结构完整性（全部 npy 可读 / dtype / 形状）+ token 总量统计（对账）+ 抽样 decode 预览（词表解析：job.json 记录优先，目录名指纹回退）。
- **验证**：160 测试全绿；浏览器端到端（续训真实链路〔截断 run 200→1024 步、metrics 无缺口〕；采样 / 评估；检查点删除；数据集 437 分片清单与导航；44 集校验〔44/44 可读 / 10,339,420,451 token / decode 中文预览〕；资源管理器打开实测）。

## v0.11.0 — 2026-10-03

- **对比视图**（console-design §6 / §13.4）：`GET /api/compare?runs=a,b,c`（序列 loss / bpb + 指标摘要 + 配置差异）——新增模块 `src/compare.py`（纯函数：序列提取 / 摘要 / 嵌套配置展平 diff）；前端训练列表勾选（≥2 出现「对比 →」）+ 对比模式（多序列叠加曲线与图例、指标表、配置差异表）+ hash 深链 `#/compare/`；`chart.js` 扩展多序列模式（保留单序列 API）。
- **编码全参数**（§13.5 批 1）：`jobs.start_encode` / `POST /api/encode` / 编码表单扩展——`--pin`（逐核绑定）、`--segment-chars`（段长）、`--overwrite`（覆盖）+ 现有 limit / workers / out；job.json 参数快照同步。
- **资源监视器**（§13.3）：新增模块 `src/monitor.py`（Win32 ctypes 采样：CPU 每核利用率〔NtQuerySystemInformation〕/ 内存〔GlobalMemoryStatusEx〕/ 每任务 IO 速率〔GetProcessIoCounters × 进程集合差分〕/ 磁盘四域大小与余量）；`GET /api/monitor` 请求驱动惰性采样（无客户端零采样；采样状态加锁——多线程请求竞态修复）；前端 `monitor.js`——顶栏资源区（CPU / 内存，2 秒独立轮询）+ 详细抽屉（每核热条 / 每作业 IO / 磁盘域）；活跃条编码行显示 MB/s + 汇总行（编码合计 MB/s / 训练合计 tok/s；单位不混合）。
- **验证**：148 测试全绿；浏览器端到端（对比双 run 曲线 / 表 / diff、bpb 切换；编码全参数发起（launch.log 与 job.json 全参数核对）；资源区 / 抽屉 / 每核热条；多任务并行（训练+编码）逐行速度与分类合计；停止链路（编码树杀 / 训练优雅停 + 收尾检查点））。

## v0.10.0 — 2026-10-03

- **检查点**（`src/checkpoint.py` 新）：原子保存 / 加载（写 `.tmp` 后 `os.replace`）；负载自包含——模型与优化器状态、已完成步数、数据流位置、四源随机状态（python / numpy / torch CPU / torch CUDA）、生效配置快照、分词器指纹；加载校验 kind / version；`assert_matches` 一致性校验（配置或分词器不一致时列出全部差异字段并拒绝操作）。
- **训练循环接线**（`src/train.py`）：三个保存时机——周期（`checkpoint.save_every > 0`）、收尾（正常完成 / 停止 / 异常均尽力保存，失败不影响退出）、恢复；新增 `--resume`（需 `--run-dir`；与 `--config` 互斥——意图从 run 目录的 intent.json 读取）；恢复后从已完成步数继续，metrics 追加 `resume` 事件；配置不一致立即报错（零兜底）。
- **采样入口**（`src/sample.py` 新，薄入口）：`python -m src.sample --run-dir <目录> [--checkpoint <文件>] [--prompts ...] [--eval]`——从检查点采样写入 `samples/step_XXXXXX_manual.txt`（manual 后缀与自动样本区分，不覆盖）；`--eval` 计算验证集 bpb；metrics 仅追加带 `manual` 标记的事件；只读（不写检查点、不改训练记录）。
- **`evaluate.sample_and_save`** 增加 `suffix` 参数（手动 / 自动样本命名区分；默认行为不变）。
- **验收**：位级等价黄金测试（中断续跑与连续跑第 4~6 步 loss 逐位一致 + 最终检查点模型 / 优化器状态全等）；停止链路保存检查点（步数 = 实际完成）；周期保存到点；bpb 手算对照 3 例（均匀 / 偏置 / 多字节加权）；真实验收（smoke-d4）：85 步中断 → 检查点 → 续训跑完 1024 步（metrics 无缺口、loss 轨迹连续、最终 val bpb 0.0072）→ 手动采样 / 评估正常。测试 111 → 132 全绿。

## v0.9.1 — 2026-10-03

- **编码全核支持（`--pin`）**（`src/tok_encode.py`）：worker 进程逐个绑定专属逻辑核（Windows）——修复系统把 worker 集中调度到 E 核的问题（实测 8 worker 全落 E 核、P 核闲置）；配合 `--workers` = 逻辑核数均匀铺满 P 核超线程与 E 核。实测（i5-14600KF / 20 worker）：20 核全忙、合计吞吐 9 → 21 MB/s（约 2.3×）。

## v0.9.0 — 2026-10-03

- **UI 美学升级（暗室仪表盘）**：按 `console-design.md` §12 实施——背景光斑氛围（青紫两枚、克制级）；品牌渐变；卡片玻璃质感（半透明 + backdrop blur + 顶部高光线）；数据卡 KPI 大字（token / 分片 / 词表）；活跃条重做（类型徽标 + 呼吸灯 + 渐变进度条【流光】 + 大号等宽进度数字）；训练列表运行中状态色竖条与 hover 效果；图表升级（渐变面积填充 + 发光折线 + 精修网格）；抽屉与 toast 入场动画；滚动条与选中色。零依赖不变。
- **taskkill 竞态修复**（`src/jobs.py`）：高负载下 `taskkill /T /F` 对「正在退出的树成员」偶发报错（实测 ~50% 复现率）——改为重试（2 次）+ 主进程死亡复核（报错但主进程已终止视为成功）；单测 8/8 稳定、全量 111 稳定。
- 参考：`IMP_Presentation.html` + huggingpt 四个示例（terminal-tui / trading-terminal / corten-steel / aviation-cockpit）。

## v0.8.0 — 2026-10-03

- **控制台重新设计（期 1：真实 + 单屏）**：按 `console-design.md`（重写版）实施——取消三页导航，单屏工作台：活跃条（常驻）+ 数据卡 + 训练区；详情为主区模式切换，发起与管理走抽屉。
- **状态引擎 v2（机器事实）**（`src/activity.py` 新）：进程快照（PowerShell 查询，10 秒节流）+ 命令行解析 + 三源合并（进程 / 文件活动 / 作业自述）——与「谁发起」无关，命令行启动的作业同样可见；输出进度、速率与预计完成时间。集成：`GET /api/activity` 与 `POST /api/activity/stop` 新增；`/api/runs` 状态词表修正（`interrupted` → `ended`；步数达目标补判 `done`）；`/api/derived` 接入进程发现；外部启动作业可停止（`kill_pid_tree`）。
- **前端重写**（webui/）：`activity-bar.js` / `data-panel.js` / `runs-panel.js` / `run-detail.js` / `launch-drawer.js`（五个抽屉：新建训练 / 发起编码 / 数据源管理 / 产物详情 / 词表详情）；`app.js` 改为装配 + 轮询 + 主区模式；hash 深链 `#/run/<name>`；运行中训练列表显示实时进度条与 ETA；详情页新增「数据来源」行（语料与词表）。
- **实测**：44 集编码活体验收（命令行启动的作业在活跃条与数据卡均显示 17/44 · 速率 · 预计完成时间）；3 个历史 run 由「中断」补判为「已完成」；浏览器端到端（列表 / 详情 / 抽屉 / 过滤 / Esc / 深链）。
- **测试**：99 → 111（新增 `test/test_activity.py` 12 项；词表变更与进程扫描隔离适配）。

## v0.7.1 — 2026-10-03

- **术语正名**：项目定位为「模型训练平台」——全库「实验」字样改为「训练」：文档（主文档 / README / console-design）、webui 文案与路由（`#/experiments` → `#/runs`）、代码 docstring 与错误消息、pyproject description。
- 代码模块名 `src/experiment.py` 保留（非修辞范畴）；无功能变更（纯文案与路由名）；99 项测试全绿。

## v0.7.0 — 2026-10-03

- **控制台升级（期 A）**：从「run 浏览器」升级为「项目驾驶舱」——顶栏导航（总览 / 数据 / 训练）+ 三个新视图。
  - **总览**：流水线状态条（BPE / 预训练 / 后训练，状态从事实推导）+ 活跃作业卡 + 数据资产卡 + 磁盘卡（项目盘 + 数据源盘，低余量标红）+ 最近训练。
  - **数据**：数据源登记（名称 / 路径，只登记不碰文件）；编码产物管理（自动扫描 `data/derived/`：完成度 / token / 磁盘 / 状态〔运行中 / 完整 / 部分 / 已停止 / 已编码 / 空〕；续编 / 详情 / 删除）；词表列表（vocab / merges / 指纹）。
  - **作业体系泛化**（`src/jobs.py`）：编码作业纳入统一协议（游离进程 + job.json + 参数快照 + 强杀 + 聚合扫描）；作业发现覆盖 runs / data/derived / assets/tokenizer 三处。
  - **新增模块** `src/console_data.py`：数据域读取（数据源 / 产物扫描〔目录 mtime 缓存〕/ 词表 / 磁盘 / 阶段推导）+ 数据源登记读写。
  - **新 API**（dashboard.py）：overview / disk / sources / derived / encode / stop / tokenizers / jobs（既有接口全保留）。
- **Windows 进程管理两处修复**：强杀改为 **taskkill /T 进程树**（原单杀会留下 multiprocessing worker 孤儿）；存活判定加 **GetExitCodeProcess（STILL_ACTIVE）**——修复僵尸句柄假阳（进程已终止但句柄未关时 OpenProcess 仍成功 → 作业状态卡在运行中）。
- **测试**：79 → 99 项；浏览器端到端实测（发起编码 / 停止（树杀 4/4 进程清除）/ 续编（跳过已完成 → complete 闭环）/ 删除 / 登记）。

## v0.6.1 — 2026-10-03

- **编码缓存段级化**（`src/bpe.py` / `src/tok_encode.py`）：删除缓存上限「保险丝」（复盘：控不住峰值、只造成重学）；改为「段级清理」——每 `--segment-chars` 字符（默认 2500 万）清一次块缓存，与原「按文件清理」串接。单 worker 内存与文件大小解耦：1.45GB 文件的缓存峰值由约 10GB 降至约 1GB 量级。
- **输出流式化**（`src/tok_encode.py`）：原「全量累积 + np.concatenate + np.save」改为「占位 header + 段级追加写 + 文件完成时回填」（npy 格式与读取方式不变）。输出内存与文件大小解耦。
- **测量探针与验证工具**（`scripts/`）：块结构统计（probe_bpe_stats.py）、缓存策略对照（probe_encode_mem.py）、npy header 回填字节级验证（verify_npy_patch.py）、npy 对拍（compare_npy.py）。
- **实测（1 亿字符样本，SkyPile 分片）**：全缓存基线 188.1s / 命中率 72.5% / 峰值 2.9GB；段级清理 @2500 万：+3.1% 时间 / 974MB；@5000 万：185.0s（与全缓存同水平）/ 1640MB；字节准入对照（8B：+15% / 295MB；16B：+7% / 608MB）——未采用（段级清理代价更低、不改引擎语义）。
- **验证**：79 项测试全绿（+1 段级清理回归）；15.8MB 语料新旧输出逐位一致（3,332,167 token，含短段长强制多次清理场景）；跳过逻辑复验。

## v0.6.0 — 2026-10-03

- **编码提速**（`src/bpe.py`）：块内合并从「逐轮全局扫描（O(L²)）」重写为「堆 + 邻接链表（O(L log L)）」——114 样本对拍逐位一致、测试零回归；冷路径实测约 2.4~4×（随文本与块长分布，长块最高 ~19×）。新增缓存上限保险丝（防无界增长）与 `clear_cache()`（批量编码按文件清理）。
- **批量编码工具**（`src/tok_encode.py`）：jsonl → uint16 npy，多进程文件级并行（每 worker 独立分词器、文件间清缓存、已存在时跳过）；每文档 [BOS] + tokens 拼接；提供 `--workers / --limit-files / --overwrite` 等选项。
- **测试**：74 → 78 项（tok_encode：BOS 拼接语义 / 跳过逻辑 / 输入收集 / 端到端）。
- **实测**：8 分片 × 85MB / 8 worker = 682.9MB → 143.7M token（4.75 字节/token），总吞吐 10.08 MB/s（单 worker 1.28 MB/s，近线性），单 worker 内存峰值 ~0.6GB。

## v0.5.0 — 2026-10-02

- **训练控制台**：监控面板升级为读写控制台（`src/dashboard.py` + `webui/` 重写）——新建训练（意图编辑 + 推导预览 + 启动）、优雅停止、强制终止、重跑、删除、配置库管理、日志查看（stdout / launch）、GPU 状态；run 四态分类（运行中 / 已完成 / 已停止 / 中断）。
- **训练侧控制协议**（`src/train.py` / `src/experiment.py`）：新增 `--run-dir / --device / --max-steps` 参数；停止协议（stop.flag 步边界响应；只清理早于进程启动时刻的陈旧标记，不丢用户请求）；终态事件（metrics.jsonl 的 exit 记录，reason 取 done / stopped / error）；意图原文与进程信息落盘（intent.json / job.json）；torch 延迟导入（控制台无重依赖加载）。
- **作业控制模块**（`src/jobs.py`）：游离进程启动（脱离控制台与父子生命周期，控制台重启不影响训练）；停止 / 强制终止（Windows 下终止前校验进程创建时间，防 pid 复用误杀）；默认解释器优先项目 venv。
- **修复**：① JSON 的 1 与 1.0 跨语言往返不可区分——float 字段接受 int 并统一为 float（config）；② WebUI `hidden` 属性被组件级 display 声明覆盖（全局 `[hidden]` 兜底）；③ 控制台双实例可同时绑定同一端口（Windows SO_REUSEADDR 语义）——启动前端口探测防呆。
- **测试**：48 → 72 项（新增 experiment / jobs 模块测试与 HTTP 控制端点测试；train_smoke 扩展终态事件与停止协议集成测试）。
- 控制台端到端实测通过：新建 / 启动（CPU 与 GPU）/ 停止 / 强制终止 / 重跑 / 删除 / 双实例防呆。

## v0.4.0 — 2026-10-02

- 自实现 byte-level BPE 分词器（`src/bpe.py`：训练 / 编码 / 存储；零第三方依赖）+ 词表训练入口（`src/tok_train.py`）。
- 首个正式词表 `assets/tokenizer/bpe-32k/`：SkyPile-150B 10M 字符训练、32768 词表（32511 merges 全部学满）；held-out 压缩率 4.67 字节/token；训练耗时 685s；指纹 `bpe-32768-3f9f0162`。
- 集成：`config` 支持 `kind="bpe"` + `tokenizer_dir` 字段；`load_tokenizer` 工厂扩展；测试 +14 → 48 项全绿。
- 训练器实现要点：块频次统计 + 增量 pair 索引 + 频次桶 + 计数差分更新；基准（正反序 4 轮，5M 字符 / 300 合并）：计数差分较逐位置更新快 1.9×（466s → 245s），编码输出逐位一致。

## v0.3.1 — 2026-10-02

- 详情页 live 徽章随列表状态同步（run 结束后自动熄灭）；结束瞬间补拉最后一次详情数据。

## v0.3.0 — 2026-10-02

- 监控面板（`src/dashboard.py` + `webui/`）：本地只读 WebUI——run 列表、4 张曲线（loss / bpb / lr / 吞吐）、采样查看、配置 / 环境、live 自动刷新；标准库 http.server + 自绘 canvas（零依赖）。
- metrics 记录改为逐步记录（原按 log_every 稀疏），并加相对时间戳 t；x 轴整数刻度。
- 测试 +6（共 34 项全绿）。

## v0.2.0 — 2026-10-02

- 基座设计定稿（模型 / 基座两层、模型契约、模块清单、五期实施；见 `model-training.md`）。
- 期 1/2 实现落地：config / common / experiment / tokenizer（byte）/ dataset / dataloader / model（基线 GPT）/ optim / evaluate / train。
- 测试 28 项全绿；冒烟训练通过（全量 1024 步：loss 5.55 → 0.005、val bpb → 0.007、约 18 万 tok/s）。
- 环境：Python 3.14.5 venv + torch 2.14.1+cu130（官方 CUDA 频道）。

## v0.1.0 — 2026-10-02

- 项目初始化：目录骨架（`src/` / `test/` / 文档三件套 / `pyproject.toml`）+ git 仓库。
