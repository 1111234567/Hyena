# `src/loop_omni/` 核心算法、核函数与训练引擎公共库

> **目录定位**：`src/loop_omni/` 是 `F:\model-training` 重构后的唯一现役核心公共库，覆盖 **8 大职责边界**（顶层契约 `spec` + 7 个子包 `kernels` / `nn` / `optim` / `data` / `probes` / `engine` / `models`），共计 **`44` 个非 `__init__.py` 实现模块**（连同 8 份包入口共计 `52` 个 `.py` 文件），统一支撑 `GPT` 基线、`Loop-Omni v0.4.0`（封板终版）、`Loop-Omni v0.5.0`（动态 `K` + 动态 `M`）与 `Loop-Omni v0.5.0-r2`（时序流式多步跳跃）。
> **上级与关联入口**：[`../README.md`](../README.md) · [`../legacy/README.md`](../legacy/README.md) · [`../../docs/design.md`](../../docs/design.md) · [`../../docs/loop_omni_v0.4.0_spec.md`](../../docs/loop_omni_v0.4.0_spec.md) · [`../../docs/roadmap-v0.5.0-and-rl.md`](../../docs/roadmap-v0.5.0-and-rl.md) · [`../../test/README.md`](../../test/README.md)

---

## 一、两大硬架构不变量

1. **严格零 `src.legacy` 导入**：全包所有 52 个 `.py` 文件在静态 AST 与动态运行时均严禁导入 `src.legacy.*`；旧代 `v0.2.x` / `v0.3.0` 的模型路由与评测自检统一隔离在顶层兼容 shim（[`../model.py`](../model.py) 与 [`../train.py`](../train.py)），且全包无循环依赖（Tarjan SCC 为空）。
2. **PEP 562 零 `torch` 惰性边界**：顶层包与全部子包 `__init__.py` 均采用 PEP 562 `__getattr__` 惰性导出。导入 `src.loop_omni`、`src.loop_omni.spec`、`src.loop_omni.kernels`、`src.loop_omni.nn`（含协议检查）、`src.loop_omni.optim`（含纯调度函数 `optim.schedule`）、`src.loop_omni.data`、`src.loop_omni.probes`、`src.loop_omni.engine`、`src.loop_omni.models`（含 `MODEL_REGISTRY`、`V4_OPTIM_POLICY`、`V5_OPTIM_POLICY`、`V5_SEQ_OPTIM_POLICY`）均**不会提前导入 `torch`、`triton` 或触发 NVRTC 编译**，保证配置推导、CLI `--help`、注册表查询与文档门禁处于毫秒级纯标准库路径。

---

## 二、8 大子包全量模块索引（`44` 个 `.py` 文件）

### 2.1 `spec` — 不可变静态契约与零 `torch` 原子 I/O（`1` 文件）

| 模块 | 核心导出与职责 |
| :--- | :--- |
| [`spec.py`](spec.py) | 扁平冻结 dataclass 契约（`OptimPolicy`、`ModelSpec`、`ProbeSpec`、`ArmSpec`、`TrainHooks`）、能力兼容校验（`validate_compatibility`）、签名反射安全转发（`call_with_supported_kwargs`）及无 `torch` 原子 JSON 落盘（`json_sanitize`、`atomic_write_text`、`atomic_write_json`） |

### 2.2 `kernels/` — 零外依 NVRTC CUDA C++ 核函数池（`7` 文件）

包入口 `kernels/__init__.py` 提供 `KernelSpec`、`KernelRegistry`、`KERNEL_REGISTRY` 及统一门禁 `probe_all_kernels` / `compile_all_offline` / `assert_zero_spill`；注册表 5 核模块共 **260 个核函数变体**与 `kda_ragged.py` **9/9 核**在 `cubin` 级实测均为 **`0 B` 局部内存溢出（`zero_spill=True`）**。

| 模块 | 核心核函数与职责 |
| :--- | :--- |
| [`kernels/runtime.py`](kernels/runtime.py) | NVRTC + CUDA Driver API 公共运行时、磁盘 `.cubin`/PTX 原子缓存、架构解析与 ELF64 `.cubin` 寄存器/溢出静态剖析 |
| [`kernels/fused_ops.py`](kernels/fused_ops.py) | Wave 1/2 核心融合算子（101 核变体）：分块融合交叉熵、因果 DWConv、AnchorRMSNorm、CoreGlue、NorMuon 正交化、KDA v4 门控预备、MRoPE3D 与 L1 滑窗注意 |
| [`kernels/kda_plus.py`](kernels/kda_plus.py) | `v0.4.0` KDA+ Chunkwise Parallel WY（FP32/BF16 前反向）与掩码因果 QKV DWConv + L2Norm 融合核（18 核变体） |
| [`kernels/kda_ragged.py`](kernels/kda_ragged.py) | **`v0.5.0-r2` 零溢出 NVRTC 可微变长 ragged `KDA+` 递推与重置掩码 `DWConv(k=4)` 融合核**（`9/9` 核在 `sm_89/sm_120` 均为 `0 B` 局部内存溢出，支持 `k_b >= 0` 变长泳道、可微 `init_state`/`init_conv_state` 与 `reset_mask`） |
| [`kernels/slot_mha.py`](kernels/slot_mha.py) | `v0.4.0` 无滑窗三级全几何 SlotMHA、L1 压槽与注意、共享 MQA 原文微注意及 L2 零参数章页两跳核（43 核变体） |
| [`kernels/moe.py`](kernels/moe.py) | MoE v2 零原子计数/偏移派发、TensorCore Grouped BF16 GEMM、融合路由与共享 SwiGLU 核（38 核变体；`v0.5.0` 变宽 `CAP=6` 块共享 CoreMoE 零改动复用） |
| [`kernels/pkm.py`](kernels/pkm.py) | 全局共享 DynPKM 笛卡尔积 Top-K 检索、加权聚集与反向更新全链路融合核（60 核变体） |

### 2.3 `nn/` — 正交可复用神经网络原语（`12` 文件）

| 模块 | 核心导出与职责 |
| :--- | :--- |
| [`nn/norm.py`](nn/norm.py) | 无参数 RMSNorm、`AnchorRMSNorm`、`persistent=False` BF16 影子 GEMM 线性层、FP8 分块交叉熵与 Sink-SDPA 基础原语 |
| [`nn/moe.py`](nn/moe.py) | 单相 IsoExpMoE（`V3IsoExpMoE` / `IsoExpMoE`）及共享专家/路由辅助函数 |
| [`nn/pkm.py`](nn/pkm.py) | 全局共享动态乘积键记忆（`DynPKM` / `V3DynPKM`）与无损零梯度偏置均衡 |
| [`nn/kda.py`](nn/kda.py) | KDA+ v4 序列混合器（`KDAPlusAttentionV4`）、融合输入投影与跨段 `kda_carry_state` / 掩码 DWConv 封装 |
| [`nn/slot_pyramid.py`](nn/slot_pyramid.py) | 三级全几何槽金字塔注意力（`_HeadPyramidBuf`、`SlotPyramidState`、`SlotPyramidAttentionV4`）：L0 局部窗 + L1 压槽 + L2 零参自适应章页两跳与 GaussMax 检索 |
| [`nn/stream_pyramid.py`](nn/stream_pyramid.py) | **`v0.5.0-r2` 流式三级全几何槽金字塔**（`RollingSlotPyramidState` + `StreamingSlotPyramidV5`）：`16/16` NVRTC 核 `0 B` spill（`sm_89/sm_120`），零重复参数复用 `SlotPyramidAttentionV4` / `w_raw_mqa` / `k_raw_norm`，支持可微窗口化 `L0/L1/L2` 与 `detach_window` 恒定显存压实 |
| [`nn/loop_gate.py`](nn/loop_gate.py) | 拆分 `r=0/r>=1` 球面 EMA `LoopGate`、四维无震荡双变量拉格朗日预算控制器与融合 DDP 归约 |
| [`nn/multimodal.py`](nn/multimodal.py) | 原生视觉与音频前端（`VisionConvStem`、`AudioConvStem`、`VisionFrontendV4`）及 3D MRoPE 坐标编码 |
| [`nn/packer.py`](nn/packer.py) | **`v0.5.0` 动态 `K` + 动态 `M` 打包与解包原语**：`BlockPlan` / `TokenPackerProtocol` / `MicroCodaProtocol`、向量化 FP64→FP32 `blelloch_affine_scan`、加固版 `fp64_prefix_bucket_boundaries`、`BoundaryScanner`（Route B2，`37,505` 参 @ `d=256`）、`WidthGate`（`518` 参，无空洞前缀 + 边界 `±1` 对称探针 STE + 包络 KKT）、`SubBirkhoffMHC`（12 步块对角 Sinkhorn）、`TokenPacker1L` 与 `MicroCoda2L`（双层零泄题镜像解包器） |
| [`nn/sleep.py`](nn/sleep.py) | `v0.4.0` Phase 3A 蝶形双翼 `SleepTransformerBlock`、6 功能组全网睡眠教师（`196,543,488` 可塑参 / `136` 张量）与零 OOM 隐态 Clairaut-JVP 元学习引擎 |
| [`nn/init_priors.py`](nn/init_priors.py) | 冷启动手写结构先验（`A0_stat` 词频偏置与 `A0_copy` 局部复制先验：零外部 LLM、零验证泄漏、零额外参数/FLOPs） |
| [`nn/sampling.py`](nn/sampling.py) | 跨代共享的自回归解码与流式采样原语（温度、Top-K、重复惩罚与 n-gram 约束） |

### 2.4 `optim/` — NorMuon 优化器、声明式参数分组与学习率调度（`3` 文件）

| 模块 | 核心导出与职责 |
| :--- | :--- |
| [`optim/normuon.py`](optim/normuon.py) | `NorMuon` 优化器：5 步 Polar Express 矩阵正交化、行方差归一化、解耦权重衰减（CWD）与融合 C-AdamW |
| [`optim/param_groups.py`](optim/param_groups.py) | 由 `OptimPolicy` 驱动的 6 组声明式参数分类器（`muon_pc` / `muon_core` / `adamw_embed` / `adamw_ctrl` / `adamw_nodcy` / `adamw_mem_table`）、硬白名单与 Muon 严格隔离门禁 |
| [`optim/schedule.py`](optim/schedule.py) | 纯 Python 无副作用学习率调度（WSD / Cosine / Linear）与阶段判定 `lr_phase`（零 `torch` 依赖） |

### 2.5 `data/` — 统一数据流与 `DataBundle` 工厂（`4` 文件）

| 模块 | 核心导出与职责 |
| :--- | :--- |
| [`data/text_stream.py`](data/text_stream.py) | 多分片 `.npy` 顺序窗口文档流（`TokenStream`、`StridedTokenStream`、`AsyncCudaPrefetcher`、`take_eval_batches`、断点位置恢复与前缀指纹） |
| [`data/mm_stream.py`](data/mm_stream.py) | `v0.3.0`/`v0.4.0` 全原生多模态高速二进制 DataLoader（`MMShardedDataset`、`MMBatchPrefetcher`、`v2` 紧凑分片与异步 CUDA 预取） |
| [`data/long_books.py`](data/long_books.py) | `v0.4.0` 整本无截断长书只读 mmap 采样器与长短程混合调度器（`LongShortTokenScheduler`，支撑 32k/64k 跨章 TBTT 与睡眠训练） |
| [`data/bundle.py`](data/bundle.py) | 统一数据流装配工厂（`DataBundle`、`build_data_bundle`）、`mix_manifest.json` 门禁检查与批量设备搬运 |

### 2.6 `probes/` — 8 大统一评测探针与推理基准库（`7` 文件）

包入口 `probes/__init__.py` 维护 `PROBE_REGISTRY`（15 项惰性注册探针）与 `run_probe_suite(...)`，经 `validate_compatibility` 与 `call_with_supported_kwargs` 安全编排。

| 模块 | 核心探针与指标 |
| :--- | :--- |
| [`probes/val_bpb.py`](probes/val_bpb.py) | 字节加权 `val_bpb`（Full / Body / `rare_val_bpb`）、多模态 `mm_bpb`（严格忽略 `targets == -100` 视听占位槽）与采样落盘 |
| [`probes/copy_niah.py`](probes/copy_niah.py) | 严格 4 相位均衡 Copy 探针（`real32` / `gap24` / `gap120`）与 3-shot 1-hop / 2-hop NIAH（含 `R=1→4` 深度扫描） |
| [`probes/longbook.py`](probes/longbook.py) | 未见长书单通分桶评测（`4k` / `16k` / `32k` / `64k`）与 `reset_state` vs `kda_carry_state` 跨段续传增益探针 |
| [`probes/memory_l2.py`](probes/memory_l2.py) | L2 章页检索诊断（`recall@4/8`、`tightness_gap`、`active_heads`、`aps`）与各层 KDA+ 遗忘半衰期画像 |
| [`probes/pareto_and_mm.py`](probes/pareto_and_mm.py) | 四维正交 Pareto 预算单调性扫描、多模态 `R=0` 跳核 / 动态 `K·M` 探针与原文/视觉可达性抽检 |
| [`probes/health.py`](probes/health.py) | 统一健康判定（`HealthVerdict`、`HealthAbortError`）、精确 token 加权 DDP 归约与可读遥测摘要格式化 |
| [`probes/b1_bench.py`](probes/b1_bench.py) | `Batch=1` 流式推理基准（TTFT / tok/s / 峰值 VRAM / 活跃权重读 MB/tok）与空载步速基准（`idle_speed_bench`） |

### 2.7 `engine/` — 训练、分布式、检查点、预检与消融引擎（`6` 文件）

| 模块 | 核心导出与职责 |
| :--- | :--- |
| [`engine/dist.py`](engine/dist.py) | 轻量多卡 DDP 初始化、梯度桶与 BF16 压缩、精确归约、Sync-R 广播与多卡分片流状态汇总 |
| [`engine/checkpoint.py`](engine/checkpoint.py) | 原子检查点保存/加载（含模型、优化器、数据位置与全套 RNG 状态）、最新断点定位与配置一致性校验 |
| [`engine/cuda_graph.py`](engine/cuda_graph.py) | Windows WDDM 安全的单 micro-step `torch.cuda.CUDAGraph` 捕获与复放管理器 |
| [`engine/preflight.py`](engine/preflight.py) | 架构无关 Stage-0 工程预检套件（`run_preflight`）：参数账本、全核 `0 B` spill、因果零泄漏、单步前反向有限梯度与 `Batch=1` 流式等价校验 |
| [`engine/trainer.py`](engine/trainer.py) | 通用单机 / DDP 训练循环与 CLI 编排引擎（支持 `TrainHooks` 依赖注入、WSD 平台母盘、Pareto 微批采样、WDDM 健康监控与长书混训） |
| [`engine/ablation.py`](engine/ablation.py) | 统一受控消融外壳（`run_ablation_arm` / `run_ablation_cli`）：单卡与 `torchrun` DDP、断点续训、Rank-0 全探针评测与原子 `summary.json` 落盘 |

### 2.8 `models/` — 声明式 `MODEL_REGISTRY` 与多代主模型装配（`4` 文件）

包入口 `models/__init__.py` 零 `torch` 注册 `gpt`、`loop_omni_v4`、`loop_omni_v5` 与 `loop_omni_v5_seq` 四大 `ModelSpec`、`OptimPolicy` 与默认配置，并支持 `register_model(...)` 动态扩展。

| 模块 | 核心模型与架构定位 |
| :--- | :--- |
| [`models/gpt.py`](models/gpt.py) | 基线 GPT 模型（RoPE、QK-Norm、无参数 RMSNorm、$\text{ReLU}^2$ MLP、GQA 与分块交叉熵） |
| [`models/loop_omni_v4.py`](models/loop_omni_v4.py) | `Loop-Omni v0.4.0` 封板主模型（`3+4+1` 单金字塔、全几何三级 SlotMHA、KDA+ v4、拆分球面 `LoopGate`、6 组全网睡眠教师；`200M` 配置总唯一参 `211,830,213`，清醒 `200,013,751` + 睡眠双翼 `11,816,462`） |
| [`models/loop_omni_v5.py`](models/loop_omni_v5.py) | **`Loop-Omni v0.5.0` 动态 `K` + 动态 `M` 主模型**：`LoopOmniV5Config`、`StatelessCoreV5Model`（Arm 1：`4L Prelude + 4L StatelessCore + 1L Coda`）与 `SymPackerWideCoreV5Model`（Arm 2a Fixed `K=4,M=4` & Arm 2b Dyn-KM Route B2，含 `R=0` 严格恒等穿透、变宽 `CAP=6` 块共享 CoreMoE 与任意长度流式 `prefill+step_decode`） |
| [`models/loop_omni_v5_seq.py`](models/loop_omni_v5_seq.py) | **`Loop-Omni v0.5.0-r2` 时序流式多步跳跃主模型**：`LoopOmniV5SeqConfig`、`LoopOmniV5SeqModel`、`TokenExpander1ToM` 与 `RollingStreamState`，覆盖 3 组正交臂 `seq0_stateless_k1` / `seq1_wide_m4_k1` / `seq2_wide_m4_jump4`（面向 `B=64, W=256` 时序多 token 熵停跳跃训练、零参 `tau_jump` 闭环控制与 `Batch=1` 流式解码） |

---

## 三、关键边界自检命令

```powershell
# 1. 验证 PEP 562 零 torch 惰性边界（子进程退出码 0 即通过）
.\.venv\Scripts\python.exe -B -c "import sys, src.loop_omni, src.loop_omni.spec, src.loop_omni.kernels, src.loop_omni.nn, src.loop_omni.optim, src.loop_omni.data, src.loop_omni.probes, src.loop_omni.engine, src.loop_omni.models; assert 'torch' not in sys.modules; print('ZERO_TORCH_OK', src.loop_omni.models.list_models())"

# 2. 验证公共库零漂移黄金指纹与全套架构回归
$env:RUN_GPU_TESTS="1"; .\.venv\Scripts\pytest.exe -p no:cacheprovider test/test_refactor_zero_drift.py test/test_probes_suite.py test/test_ablation_shell.py test/test_v050_proto.py test/test_v050_seq.py -v
```
