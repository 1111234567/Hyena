# `src/` 源码总览与模块入口

> **目录定位**：本目录是 `F:\model-training` 的核心源码根，分为四层清晰边界：① 平台稳定底座（配置、语料预检、实验记录、推理入口）；② 自研分词器与 C++17 原生加速；③ 零 `torch` 本地训练控制台后端（9 文件）；④ 面向 `src/loop_omni/` 公共库的向后兼容 shim 与旧代隔离路由。
> **子包入口**：
> - 现役核心公共库（8 大子包 / 41 模块，严格零 `src.legacy` 导入、PEP 562 零 `torch` 惰性边界）：[`loop_omni/README.md`](loop_omni/README.md)
> - 旧代只读归档模块（`v0.2.x` / `v0.3.0`，5 模块，仅由本层兼容入口按需惰性路由）：[`legacy/README.md`](legacy/README.md)
> - 关联文档：[`../docs/design.md`](../docs/design.md) · [`../docs/loop_omni_v0.4.0_spec.md`](../docs/loop_omni_v0.4.0_spec.md) · [`../webui/README.md`](../webui/README.md) · [`../test/README.md`](../test/README.md)

---

## 一、目录分层与依赖方向

```text
src/
├── loop_omni/          # [现役公共库] 8 大子包（spec/kernels/nn/optim/data/probes/engine/models），零 src.legacy 依赖
├── legacy/             # [只读归档] v0.2.x / v0.3.0 旧代模型与 NVRTC 核，绝不允许被 src/loop_omni/ 导入
├── <稳定底座 9 文件>    # config / common / corpus_* / dataset / experiment / fp8 / sample / generate
├── <分词器 5+1 文件>    # bpe / _bpe_native(.py+.cpp) / tokenizer / tok_train / tok_encode
├── <控制台后端 9 文件>  # dashboard / stream / activity / console_data / jobs / queue / monitor / compare / files（零 torch）
└── <兼容 shim 19 文件> # 单模块对象别名 / 重导出 / 动态 TrainHooks 注入，保持历史 CLI 与测试 100% 零漂移
```

依赖规则：
1. **控制台与配置零 `torch`**：[`config.py`](config.py) 与全部控制台后端（以 [`dashboard.py`](dashboard.py) 为首的 9 文件）只依赖 Python 标准库，确保启动控制面、校验配置与流式推送零 CUDA 开销。
2. **新库零旧代污染**：[`loop_omni/`](loop_omni/README.md) 严禁导入 [`legacy/`](legacy/README.md)；历史架构（`loop_omni`、`loop_omni_v3`）的模型构造与 v0.3 探针自检分别隔离在 [`model.py`](model.py) 与 [`train.py`](train.py) 两个顶层兼容入口中。

---

## 二、平台稳定底座（`9` 个 `.py` 文件）

| 模块 | 职责与核心能力 |
| :--- | :--- |
| [`config.py`](config.py) | 配置意图 → 推导 → 快照系统（零 `torch`）；统一推导 `gpt` / `loop_omni` / `loop_omni_v3` / `loop_omni_v4` / `loop_omni_v5` 参数、步数与梯度累积 |
| [`common.py`](common.py) | 设备探测（CUDA/CPU）、计算精度（`bf16`/`fp32`）、随机种子设定与高精度计时原语 |
| [`corpus_io.py`](corpus_io.py) | 原始语料统一发现与流式读取（支持 `.jsonl` / `.jsonl.gz` / `.parquet`） |
| [`corpus_prep.py`](corpus_prep.py) | 公共语料预检、纯机械去污、自然边界切块、256 槽蓄水池与五道门禁审计库（供 [`../scripts/prepare_50m_mix.py`](../scripts/prepare_50m_mix.py) 等复用） |
| [`dataset.py`](dataset.py) | 文本语料准备层：承接 `raw` 原始文本在线编码与 `encoded` `.npy` 产物目录装载、词表指纹校验及训练/验证切分 |
| [`experiment.py`](experiment.py) | 运行目录规划、`metrics.jsonl` 追加流、日志落盘与 `stop.flag` 优雅停机协议 |
| [`fp8.py`](fp8.py) | 实验性 FP8 线性层矩阵乘与动态缩放量化原语 |
| [`sample.py`](sample.py) | 检查点采样与可选 `--eval` 验证集评估命令行薄入口 |
| [`generate.py`](generate.py) | 检查点交互推理与 NDJSON 流式生成入口（供控制台试跑抽屉直接消费） |

---

## 三、自研分词器与原生 C++17 加速（`5` 个 `.py` + `1` 个 `.cpp`）

| 文件 | 职责与核心能力 |
| :--- | :--- |
| [`bpe.py`](bpe.py) | 自实现 byte-level BPE 与两阶段 SuperBPE-64k 分词器（训练、推理、256 保留控制槽、BPE-Dropout 与词表指纹） |
| [`_bpe_native.py`](_bpe_native.py) | C++17 BPE 训练加速桥接层（通过 `ctypes` 自动编译/加载原生共享库；环境无编译器时无缝回退纯 Python） |
| [`_bpe_native.cpp`](_bpe_native.cpp) | C++17 BPE 训练核心源码（开放寻址哈希表 + 最大堆维护高频对；平局按最小字典序 `(a, b)` 打破，与纯 Python 100% 逐位等价） |
| [`tokenizer.py`](tokenizer.py) | 分词器统一加载工厂（根据配置加载 `byte` 或目录化 `bpe` / `superbpe-64k` 词表） |
| [`tok_train.py`](tok_train.py) | BPE / SuperBPE 词表训练命令行入口（含字符进度条、`progress.json` 与 `job.json` 协议集成） |
| [`tok_encode.py`](tok_encode.py) | `.jsonl` / `.jsonl.gz` / `.parquet` → `uint16` `.npy` 多进程批量编码入口（支持 `--pin` 绑核、`--segment-chars` 与断点续编） |

---

## 四、零 `torch` 本地训练控制台后端（`9` 个 `.py` 文件）

全部模块仅使用 Python 标准库（及 Windows `ctypes` Win32 API），零第三方依赖、零 `torch` 导入；前端交互架构详见 [`../webui/README.md`](../webui/README.md)。

| 模块 | 职责与核心能力 |
| :--- | :--- |
| [`dashboard.py`](dashboard.py) | 基于标准库 `http.server` 的单机训练控制台主服务，提供静态资源托管、全部 REST 读/控端点与 `/api/stream` SSE 长流入口 |
| [`stream.py`](stream.py) | 单写者零锁 SSE 下行推送引擎（独立观察线程维护 per-客户端单调编号、16,384 条历史重发窗口、`/api/stream/resync` 缺口补传与流式 gzip） |
| [`activity.py`](activity.py) | 机器事实三源合并引擎（进程快照 + 文件活动 + `job.json`），统一识别控制台与命令行发起的训练/编码/词表作业并估算速率与 ETA |
| [`console_data.py`](console_data.py) | 控制台资产数据域：数据源登记与预览、编码产物统计与校验、词表元数据与实时试切、四域磁盘占用与阶段状态推导 |
| [`jobs.py`](jobs.py) | 训练 / 续训 / 编码 / 词表训练 / 手动采样等子进程拉起与基于 `pid + 创建时间` 双校验的 `taskkill /T` 安全进程树终止 |
| [`queue.py`](queue.py) | 事件驱动训练作业队列（`queue.json` 持久化、空闲自动衔接泵、外部运行态继承与等待项重排） |
| [`monitor.py`](monitor.py) | Win32 API（`ctypes`）零依赖资源监视器：采集 CPU 总量与每核热条、内存、每作业实时 IO 速率与四资产域磁盘分布 |
| [`compare.py`](compare.py) | 多 run 对比数据纯函数组装器：提取 loss/bpb 曲线序列、终值指标摘要与字段级配置 diff |
| [`files.py`](files.py) | 四资产域（数据源 / 编码产物 / runs / 词表）白名单路径安全校验（`resolve + relative_to`）、列目录、资源管理器打开与删除保护 |

---

## 五、向后兼容 Shim 与旧代隔离路由（`19` 个 `.py` 文件）

公共库重构后，以下 19 份顶层模块作为单对象别名或受控重导出层保留，确保全仓既有脚本、`python -m src.train` 命令及 45 套历史回归测试零漂移运行：

| 类别 | 兼容模块 | 目标公共库路径 | 兼容机制说明 |
| :--- | :--- | :--- | :--- |
| **NVRTC 核函数别名**（6） | [`_nvrtc_runtime.py`](_nvrtc_runtime.py) | [`loop_omni/kernels/runtime.py`](loop_omni/kernels/runtime.py) | 单模块对象别名（`sys.modules[__name__]` 绑定同一模块对象） |
| | [`fused_ops_nvrtc.py`](fused_ops_nvrtc.py) | [`loop_omni/kernels/fused_ops.py`](loop_omni/kernels/fused_ops.py) | 单模块对象别名 |
| | [`kda_plus_v4_nvrtc.py`](kda_plus_v4_nvrtc.py) | [`loop_omni/kernels/kda_plus.py`](loop_omni/kernels/kda_plus.py) | 单模块对象别名 |
| | [`slot_mha_v4_nvrtc.py`](slot_mha_v4_nvrtc.py) | [`loop_omni/kernels/slot_mha.py`](loop_omni/kernels/slot_mha.py) | 单模块对象别名 |
| | [`moe_nvrtc.py`](moe_nvrtc.py) | [`loop_omni/kernels/moe.py`](loop_omni/kernels/moe.py) | 单模块对象别名 |
| | [`pkm_nvrtc.py`](pkm_nvrtc.py) | [`loop_omni/kernels/pkm.py`](loop_omni/kernels/pkm.py) | 单模块对象别名 |
| **神经网络与模型路由**（5） | [`init_priors.py`](init_priors.py) | [`loop_omni/nn/init_priors.py`](loop_omni/nn/init_priors.py) | 完整公开符号重导出 |
| | [`layers_common.py`](layers_common.py) | [`loop_omni/nn/norm.py`](loop_omni/nn/norm.py) · [`moe.py`](loop_omni/nn/moe.py) · [`pkm.py`](loop_omni/nn/pkm.py) · [`multimodal.py`](loop_omni/nn/multimodal.py) · [`sampling.py`](loop_omni/nn/sampling.py) | 汇总重导出共享神经网络原语 |
| | [`sleep_v4.py`](sleep_v4.py) | [`loop_omni/nn/sleep.py`](loop_omni/nn/sleep.py) | 单模块对象别名（6 组睡眠教师与 Clairaut-JVP） |
| | [`loop_omni_v4.py`](loop_omni_v4.py) | [`loop_omni/models/loop_omni_v4.py`](loop_omni/models/loop_omni_v4.py) 及 v4 `nn/` 原语 | 重导出 `LoopOmniV4Model` 与 v0.4.0 全部组件 |
| | [`model.py`](model.py) | [`loop_omni/models/gpt.py`](loop_omni/models/gpt.py) 与 `MODEL_REGISTRY` | 优先分派注册表（`gpt`/`loop_omni_v4`/`loop_omni_v5`）；旧代 `loop_omni`/`loop_omni_v3` 惰性路由至 [`legacy/`](legacy/README.md) |
| **优化器与数据流**（4） | [`optim.py`](optim.py) | [`loop_omni/optim/normuon.py`](loop_omni/optim/normuon.py) · [`param_groups.py`](loop_omni/optim/param_groups.py) · [`schedule.py`](loop_omni/optim/schedule.py) | 完整重导出 NorMuon、6 组策略分组与 WSD 调度 |
| | [`dataloader.py`](dataloader.py) | [`loop_omni/data/text_stream.py`](loop_omni/data/text_stream.py) | 单模块对象别名 |
| | [`mm_dataloader.py`](mm_dataloader.py) | [`loop_omni/data/mm_stream.py`](loop_omni/data/mm_stream.py) | 单模块对象别名 |
| | [`sleep_books.py`](sleep_books.py) | [`loop_omni/data/long_books.py`](loop_omni/data/long_books.py) | 单模块对象别名 |
| **评测与训练引擎**（4） | [`evaluate.py`](evaluate.py) | [`loop_omni/probes/val_bpb.py`](loop_omni/probes/val_bpb.py) | 单模块对象别名 |
| | [`checkpoint.py`](checkpoint.py) | [`loop_omni/engine/checkpoint.py`](loop_omni/engine/checkpoint.py) | 单模块对象别名 |
| | [`ddp_utils.py`](ddp_utils.py) | [`loop_omni/engine/dist.py`](loop_omni/engine/dist.py) | 单模块对象别名 |
| | [`train.py`](train.py) | [`loop_omni/engine/trainer.py`](loop_omni/engine/trainer.py) | 每次调用动态采集模块全局封装为 `TrainHooks` 注入引擎（保留全仓 18+ 处测试 `monkeypatch`），并隔离旧代 v0.2/v0.3 自检钩子 |

---

## 六、常用模块命令行入口

```powershell
# 启动零 torch 本地训练控制台（默认 http://127.0.0.1:8901）
.\.venv\Scripts\python.exe -B -m src.dashboard --port 8901

# 查看训练 CLI 参数（经 src.train -> src.loop_omni.engine.trainer）
.\.venv\Scripts\python.exe -B -m src.train --help

# 单卡冒烟训练（GPT 基线 d4）
.\.venv\Scripts\python.exe -B -m src.train --config configs/smoke-d4.json --max-steps 20
```
