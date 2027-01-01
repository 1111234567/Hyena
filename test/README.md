# `test/` 全仓回归与零漂移测试套件

> **目录定位**：本目录收录全仓 **`46` 套 `pytest` 自动化测试套件**与 **`1` 份黄金零漂移指纹夹具**（[`golden_v040_fingerprint.json`](golden_v040_fingerprint.json)），全面覆盖公共库零漂移重构、8 大评测探针、统一消融外壳、`v0.5.0` 动态 `K+M` 与 `v0.5.0-r2` 时序流式跳跃原型、NVRTC `0 B` spill 核函数、训练/续训/DDP、分词器/多模态语料管线及本地零 `torch` 控制台。
> **关联入口**：[`../src/README.md`](../src/README.md) · [`../src/loop_omni/README.md`](../src/loop_omni/README.md) · [`../scripts/README.md`](../scripts/README.md) · [`../docs/benchmark-standard-v1.md`](../docs/benchmark-standard-v1.md)

---

## 一、运行环境与常用命令

本仓库采用双层运行开关：未设置 `RUN_GPU_TESTS=1` 时自动跳过耗时或依赖本机 CUDA 硬件的 GPU 重用例（纯 CPU 逻辑、离线 NVRTC `cubin` 编译与控制面测试照常全跑）；设置 `RUN_GPU_TESTS=1` 时执行全量 CPU + GPU 回归（建议始终附加 `-p no:cacheprovider` 避免污染工作区缓存）。

```powershell
# 1. 纯 CPU 快速回归（零 GPU 依赖，适合快速验证控制面/配置/数据/协议改动）
.\.venv\Scripts\pytest.exe -p no:cacheprovider test -q

# 2. 全仓 CPU + GPU 完整回归（46 套，需本机 NVIDIA GPU；RTX 4060 Ti 实测全绿约 10–11 分钟）
$env:RUN_GPU_TESTS="1"; .\.venv\Scripts\pytest.exe -p no:cacheprovider test -q

# 3. 公共库零漂移 + 探针 + 消融外壳 + v0.5.0 / v0.5.0-r2 原型核心 5 套件专项验收
$env:RUN_GPU_TESTS="1"; .\.venv\Scripts\pytest.exe -p no:cacheprovider test/test_refactor_zero_drift.py test/test_probes_suite.py test/test_ablation_shell.py test/test_v050_proto.py test/test_v050_seq.py -v
```

```bash
# Linux / AutoDL 单行执行全量 GPU 回归
RUN_GPU_TESTS=1 pytest -p no:cacheprovider test -q
```

---

## 二、全量测试套件分类清单（`46` 套 `.py` + `1` 份黄金指纹）

### 2.1 公共库零漂移、探针、消融与 `v0.5.0` / `v0.5.0-r2` 原型（`5` 套新增 + 黄金夹具）

| 文件 | 覆盖范围与门禁要点 |
| :--- | :--- |
| [`test_refactor_zero_drift.py`](test_refactor_zero_drift.py) | Stage-0 黄金零漂移指纹门禁（FP32/BF16 GPU 多模态 carry 逐位等价）、`src/loop_omni/` 零 `src.legacy` 导入、PEP 562 零 `torch` 惰性边界与静态契约单测 |
| [`golden_v040_fingerprint.json`](golden_v040_fingerprint.json) | `Loop-Omni v0.4.0` 重构前冻结的逐位确定性输出黄金指纹（只读基准夹具） |
| [`test_probes_suite.py`](test_probes_suite.py) | `src/loop_omni/probes/` 8 大评测探针家族（`val_bpb` / `copy_niah` / `longbook` / `memory_l2` / `pareto_and_mm` / `health` / `b1_bench`）与 `PROBE_REGISTRY` 全量单测 |
| [`test_ablation_shell.py`](test_ablation_shell.py) | 统一消融外壳 `engine/ablation.py` 与 `scripts/run_v040_cloud_ablation.py` 薄壳化、DDP 编排、断点续训与 `summary.json` schema 单测 |
| [`test_v050_proto.py`](test_v050_proto.py) | **`v0.5.0` 动态 `K+M` 11 项硬验收（19 个参数化用例）**：4 臂清醒等参对齐、任意 `t_cut` 严格零未来泄题、并行 vs 流式 `BoundaryScanner` 逐位一致、`SubBirkhoffMHC` `off_leak==0` & 谱范数、纯 V/A `K=8` + `R=0` 恒等穿透、非整除长度流式等价与 `V5_OPTIM_POLICY` 0 Muon 泄漏 |
| [`test_v050_seq.py`](test_v050_seq.py) | **`v0.5.0-r2` 时序流式跳跃 10 项硬门禁（15 个参数化 CPU+GPU 用例）**：3 臂清醒等参对齐与 `V5_SEQ_OPTIM_POLICY` 100% 覆盖、`kda_ragged` NVRTC `0 B` spill 与前反向对拍、`StreamingSlotPyramidV5` 可微梯度与 `detach_window` 显存压实、精确链式法则单次预测覆盖、严格零未来泄题、解耦 `r=0` 恒等穿透与纯 V/A 旁路、`seq2(k_max=1)==seq1`、`Batch=1` 流式跳跃等价、`tau_jump` 2 步 TBTT 冒烟及零 `torch` 导入与 `--dry-run` 验收 |

### 2.2 Loop-Omni 各代模型架构与长上下文集成（`6` 套）

| 测试文件 | 覆盖范围 |
| :--- | :--- |
| [`test_loop_omni_v4.py`](test_loop_omni_v4.py) | `Loop-Omni v0.4.0` 综合验证：参数账本（`211,830,213`）、前反向梯度、梯形 STE、拆分球面 `LoopGate`、4D Pareto、Phase 3A 6 组睡眠教师与 Clairaut-JVP |
| [`test_l2_adaptive_v4.py`](test_l2_adaptive_v4.py) | `v0.4.0` 全几何金字塔核单元：L1/L2 零参在线几何凝聚、单标量 `page_disp`、GaussMax 选页、精确 VOI、两跳展开与 300k 网格压力 |
| [`test_tier1_longctx.py`](test_tier1_longctx.py) | Tier-1 超长上下文训练管线、原生无同步 `kda_carry_state` 续传、多泳道批与 Plan A 自适应 L2 集成验收 |
| [`test_loop_omni_v3.py`](test_loop_omni_v3.py) | 旧代 `v0.3.0`（200M/50B）主模型、配置、优化器分组与数学不变式回归 |
| [`test_ddp_v030_train.py`](test_ddp_v030_train.py) | 多卡 DDP 训练循环、Sync-R 同步、WSD 调度、9 项探针、续训与 AutoDL 脚本自检 |
| [`test_loop_omni.py`](test_loop_omni.py) | 旧代 `v0.2.0` / `v0.2.1`（50M Arm 7b + DynPKM）全栈架构契约与 VoI 离线校准回归 |

### 2.3 NVRTC CUDA 融合核与优化器加速（`8` 套）

| 测试文件 | 覆盖范围 |
| :--- | :--- |
| [`test_fused_ops_nvrtc.py`](test_fused_ops_nvrtc.py) | Wave 1/2 核心 NVRTC 融合算子数值等价、`0 B` spill 与梯度对拍 |
| [`test_kda_nvrtc.py`](test_kda_nvrtc.py) | 旧代 `v0.2` KDA NVRTC 递归核 CPU 回退、数值等价、零溢出与确定性 |
| [`test_moe_nvrtc.py`](test_moe_nvrtc.py) | NVRTC MoE 内核零同步计数/偏移、TensorCore Grouped BF16 GEMM、融合 SwiGLU 与 CUDAGraph 兼容 |
| [`test_moe_nvrtc_v2.py`](test_moe_nvrtc_v2.py) | MoE NVRTC v2 分组矩阵乘、边界规模、精度与 0B spill 专项回归 |
| [`test_pkm_kda_nvrtc.py`](test_pkm_kda_nvrtc.py) | DynPKM 与 KDA 融合核纯 CPU 参考等价、纯 CPU 离线 `sm_89` NVRTC 编译门禁与 GPU 对账 |
| [`test_v030_kernels.py`](test_v030_kernels.py) | 旧代 `v0.3.0` KDA+ 与 SlotMHA NVRTC 核单元及数值对拍 |
| [`test_optim.py`](test_optim.py) | `OptimPolicy` 6 组参数分类、Muon 白名单隔离与 NorMuon / Fused AdamW 数值等价 |
| [`test_train_optim_speed.py`](test_train_optim_speed.py) | Wave 1 训练/优化器/核心融合算子提速路径与 CUDAGraph 捕获验证 |

### 2.4 基线模型、配置、检查点、训练与评测链路（`11` 套）

| 测试文件 | 覆盖范围 |
| :--- | :--- |
| [`test_model.py`](test_model.py) | 基线 GPT 前向形状、分块 loss、GQA、采样与随机种子可复现性 |
| [`test_fp8.py`](test_fp8.py) | FP8 动态量化缩放边界、矩阵乘前反向梯度与端到端训练路径 |
| [`test_config.py`](test_config.py) | `src/config.py` 意图推导换算、多代架构校验与非法配置报错 |
| [`test_checkpoint.py`](test_checkpoint.py) | 检查点往返全等（含全套 RNG）、原子写入、坏文件防护、最新定位与配置一致性校验 |
| [`test_train_smoke.py`](test_train_smoke.py) | 单批过拟合、端到端微跑、终态事件与 `stop.flag` 停止协议集成测试 |
| [`test_train_resume.py`](test_train_resume.py) | 断点续训位级等价（黄金验收）、停止保存、配置校验与错误路径 |
| [`test_evaluate.py`](test_evaluate.py) | `val_bpb` 字节加权评估与手算基准对照（均匀分布 / 偏置分布 / 多字节加权） |
| [`test_sample.py`](test_sample.py) | `src/sample.py` 检查点端到端采样、`manual` 命名与 `--eval` 写 `metrics.jsonl` |
| [`test_generate.py`](test_generate.py) | `src/generate.py` 检查点续写、stdout 单行 JSON、缺检查点报错与参数校验 |
| [`test_experiment.py`](test_experiment.py) | `src/experiment.py` run 目录规划、`stop.flag` 控制协议与启动元信息 |
| [`test_dataloader.py`](test_dataloader.py) | 多分片顺序窗口流（切窗 / 跨文件 / 区间 / 位置恢复 / 前缀指纹） |

### 2.5 分词器与文本/多模态语料管线（`7` 套）

| 测试文件 | 覆盖范围 |
| :--- | :--- |
| [`test_bpe.py`](test_bpe.py) | BPE / SuperBPE v1 兼容、v2 两阶段、256 控制槽、BPE-Dropout、C++17 原生与纯 Python 逐位一致、`tok_train` 进度 |
| [`test_tokenizer.py`](test_tokenizer.py) | `src/tokenizer.py` 工厂编解码往返、特殊 token 与字节长度表 |
| [`test_tok_encode.py`](test_tok_encode.py) | `src/tok_encode.py` 单文件编码（BOS 拼接语义）、跳过逻辑、输入收集与小语料端到端 |
| [`test_dataset.py`](test_dataset.py) | `src/dataset.py` 已编码产物目录装载、词表指纹校验、索引缓存与验证切点 |
| [`test_prepare_50m_mix.py`](test_prepare_50m_mix.py) | `scripts/prepare_50m_mix.py` 四域混配、机械去污与五道门禁单元测试 |
| [`test_mm_data_pipeline.py`](test_mm_data_pipeline.py) | 全原生多模态离线预处理与高速二进制 `MMShardedDataset` / `MMBatchPrefetcher` 单测 |
| [`test_v040_books_corpus.py`](test_v040_books_corpus.py) | `v0.4.0` 27 桶长书多模态预训配比与 Phase 3A 整本跨章睡眠书包端到端测试 |

### 2.6 本地零 `torch` 控制台、SSE 推送、队列与监视器（`9` 套）

| 测试文件 | 覆盖范围 |
| :--- | :--- |
| [`test_dashboard.py`](test_dashboard.py) | 控制台状态分类、数据读取、路径安全与全量 HTTP 读/控端点冒烟 |
| [`test_stream.py`](test_stream.py) | SSE 下行长流 per-客户端编号、初始分段、增量推进、缺口重发（`/api/stream/resync`）与 `rebuild` 重建 |
| [`test_activity.py`](test_activity.py) | `src/activity.py` 命令行解析、metrics 尾部读与三源合并活性快照 |
| [`test_console_data.py`](test_console_data.py) | 数据源登记、编码产物扫描、词表扫描、磁盘统计与阶段推导 |
| [`test_jobs.py`](test_jobs.py) | 作业启动参数校验、run 目录与意图落盘、停止协议与强杀错误路径 |
| [`test_queue.py`](test_queue.py) | 训练队列入队/移除/重排/自动泵衔接、事件触发、继承恢复与外部运行态等待 |
| [`test_monitor.py`](test_monitor.py) | CPU / IO 差分逻辑、四域磁盘缓存与真实 Win32 采样冒烟 |
| [`test_compare.py`](test_compare.py) | 多 run 曲线提取、指标摘要与配置字段级 diff 纯函数测试 |
| [`test_files.py`](test_files.py) | 四资产域白名单解析、列目录与危险删除保护纯函数测试 |
