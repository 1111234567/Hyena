# model-training — 主文档

> **本文件规定** ｜ 用途：描述本项目此刻的设计与现状
> 写：现状 + 设计 ｜ 不写：历史变更（→ `CHANGELOG.md`）
> 维护：随实现推进更新 ｜ 真源：设计与现状的唯一真源

---

## 定位

从零自写的 LLM 模型训练平台（PyTorch）。参考别人的开源实现，主体自写。

## 参考资料

| 项目 | 位置 | 说明 |
|------|------|------|
| nanochat | 本地 `E:\nanochat` | Karpathy 的极简 LLM 训练实现；架构主体在 `nanochat/gpt.py`（CausalSelfAttention / MLP / Block / GPT） |
| modded-nanogpt | `github.com/KellerJordan/modded-nanogpt` | 社区 speedrun 竞技场；数十项已验证的架构/算法改进清单 |
| torchtitan | `github.com/pytorch/torchtitan` | Meta 官方预训练平台；多卡并行 / NVFP4 低精度训练 / loss 对比工具 |
| flash-linear-attention | `github.com/fla-org/flash-linear-attention` | 线性注意力等新兴架构的高效实现 |

## 设计

### 总体架构

项目分两层：**模型层**（被设计调试的模型架构）与**基座层**（其余一切）。

模型层由 `src/model.py` 承载，装的是被反复迭代的架构本身——结构定义、前向（loss 计算）、采样。基座层承载其余全部——配置、数据、训练、评估、检查点、运行记录、控制台——并保证一条纪律：**新增一个模型架构，只动模型文件，基座文件不动**。

分界判断原则：某个组件会不会随模型架构的调整而改变？会，归模型侧；不会，归基座侧。基座对模型的使用完全通过下文的「模型契约」，不依赖任何其他假设。

### 一次训练的装配流程

```
python -m src.train --config configs/<配置名>.json
  1. config      载入意图配置 → 推导完整配置 → 校验（不合法立即报错）
  2. common      设备探测 / 计算精度 / 随机种子
  3. experiment  建 run 目录；写入配置快照 + 环境信息 + 意图原文 + 进程信息
  4. dataset     语料读取 → 分词 → 离线分片（带缓存）
  5. dataloader  打包 → 批次流（携带恢复状态）
  6. model       build_model(config)   （唯一来自模型侧的调用）
  7. optim       参数分组 → 优化器与学习率调度
  8. train 循环  步进 / 周期评估 / 检查点 / 采样 / 指标记录 / 停止检查
  9. 收尾        最终检查点 + 摘要 + 终态事件（exit）
```

### 模块清单

| 模块 | 职责 | 关键接口 |
|---|---|---|
| `src/config.py` | 配置三层：意图 → 推导 → 快照；校验 | `load_config(path)` |
| `src/common.py` | 设备探测、计算精度开关、随机种子、计时 | `COMPUTE_DTYPE` / `seed_all()` |
| `src/experiment.py` | run 目录、指标记录（jsonl）、日志、控制协议（stop.flag） | `RunLogger.create()` |
| `src/tokenizer.py` | 分词器加载工厂（byte / bpe 两种实现） | `load_tokenizer(kind, dir)` |
| `src/bpe.py` | 自实现 byte-level BPE（训练 / 编码 / 存储） | `BPETokenizer.train()` / `.load()` |
| `src/tok_encode.py` | BPE 批量编码入口（jsonl → npy，多进程并行） | `python -m src.tok_encode` |
| `src/tok_train.py` | BPE 词表训练入口（jsonl / 文本语料） | `python -m src.tok_train` |
| `src/dataset.py` | 语料 → 分词 → uint16 分片（离线管线） | `prepare_corpus()` |
| `src/dataloader.py` | 打包（BOS 对齐 best-fit）→ 批次流 | `TokenStream.next_batch()` |
| `src/model.py` | 基线 GPT（模型层样板） | `build_model(config)` |
| `src/optim.py` | 参数分组、优化器与学习率调度装配 | `build_optimizer()` |
| `src/checkpoint.py` | 检查点：原子保存 / 加载（含数据位置与随机状态） | `save_checkpoint()` / `load_checkpoint()` |
| `src/evaluate.py` | 验证集 bpb 计算、采样输出 | `evaluate_bpb()` |
| `src/train.py` | 训练循环与命令行入口（停止协议、终态事件） | `python -m src.train` |
| `src/sample.py` | 从检查点采样 / 评估（薄入口） | `python -m src.sample` |
| `src/activity.py` | 作业活性：进程快照 + 命令行解析 + 三源合并（进度 / 速率 / 预计完成） | `snapshot()` |
| `src/compare.py` | 对比数据组装（序列 / 摘要 / 配置差异；纯函数） | `build_comparison()` |
| `src/monitor.py` | 资源监视采样（CPU / 内存 / 进程 IO / 磁盘；Win32 ctypes） | `MonitorSampler.sample()` |
| `src/files.py` | 文件资源管理：四资产域白名单（列目录 / 打开 / 删除） | `list_dir()` / `delete_file()` |
| `src/queue.py` | 训练队列（排队 / 泵 / 持久化） | `TrainingQueue` |
| `src/dashboard.py` | 控制台后端：单屏工作台（活跃条 / 数据 / 训练 + 控制 + 配置库） | `python -m src.dashboard` |
| `src/console_data.py` | 控制台数据域：数据源登记 / 编码产物 / 词表 / 磁盘 / 阶段推导 | `scan_derived()` / `stages_overview()` |
| `src/jobs.py` | 作业控制：游离启动 / 停止 / 强杀（进程树）；训练 + 编码 | `start_training()` / `start_encode()` |

### 模型契约

基座与模型之间的全部界面只有四条约定：

```python
# 模型模块（src/model.py）只需满足四条：
① build_model(config) -> nn.Module          # 构造期完成参数初始化
② forward(idx, targets=None) -> (logits, loss)
   # idx 为 [B, T] int64；targets 存在时 loss 为 fp32 标量（均值），否则为 None
③ generate(idx, max_new_tokens, temperature=1.0, top_k=None) -> [B, T+new]
④ 对外始终表现为 fp32 参数（供优化器直接使用）；
   计算精度转换在模型内部完成（全局开关 COMPUTE_DTYPE，默认 bf16）
```

基座对模型的承诺：批次张量已就位（dtype 与 device 正确）；优化器、学习率调度、梯度累积、裁剪、检查点、评估全部由基座处理，模型不感知。

参数分组不需要模型实现：基座按形状与名称自动分桶（二维权重归矩阵组；名称含 `embed` 或 `lm_head` 归嵌入组；其余归标量组）。特殊结构出现时在 `src/optim.py` 增加约定，仍不碰模型。

### 关键机制

**配置三层与零兜底。** 意图层只写训练要动的量（depth、序列长度、token 预算、数据源、输出名）；推导层从意图算出完整配置（例如由 depth 换算宽度与头数；学习率、批大小与训练时长的幂律推导待标定后接入）；快照层把生效配置原样写入 run 目录。校验失败立即报错并指出字段路径，绝不静默兜底。JSON 的 1 与 1.0 跨语言往返不可区分：float 字段接受 int 并统一为 float。

**精度。** 权重统一以 fp32 存储，前向内部转换到 bf16 计算（不用 autocast，让「什么在什么精度下运行」完全可见）；损失在 fp32 下计算。fp16 与嵌入表省内存存放留待后续。

**数据管线。** 离线分词一次、训练多次复用：分片以 uint16 `.npy` 落盘，目录名包含分词器指纹，避免不同分词器的数据混用。验证集按文档边界在语料尾部划出。打包采用 BOS 对齐的 best-fit 算法（每行从文档开头起，放不下时截断填充，行利用率 100%）。恢复粒度到样本组，允许整组重放、不重不漏。

**优化与调度。** 三组参数（矩阵 / 嵌入 / 标量）各自独立学习率，由基座自动分桶。一期使用 AdamW；Muon 作为后续项接入。学习率调度为线性预热 → 峰值 → 线性衰减。

**训练循环。** 微批次前向 → 反向传播 → 梯度累积 →（裁剪）→ 优化步 →（按步设定学习率）→ 记录 → 步边界检查停止请求。周期动作按步触发：验证评估、检查点、采样。中断时保存后退出。

**检查点与续训。** 检查点自包含（模型 / 优化器 / 数据流位置 / 随机状态 / 配置快照 + 分词器指纹），原子写为 `checkpoints/step_XXXXXX.pt`；周期保存由 `checkpoint.save_every` 控制，收尾（正常完成 / 停止 / 异常）恒保存一次。续训以 run 目录的 `intent.json` 重推导配置、与检查点校验一致后恢复全部状态并从已完成步数继续；不一致立即报错。

**评估。** 主指标为 bpb（bits per byte），按预测 token 的 UTF-8 字节数精确加权计算，固定评估集，跨分词器与跨配置可比。采样使用固定提示集合，产出存入 run 目录供检查。

**训练记录。** 一次训练 = 一份配置文件 + 一个 run 目录。目录内含：意图原文（intent.json）、生效配置快照、环境信息、进程信息（job.json）、逐步指标（jsonl）、标准输出日志、检查点、样本。

**训练控制面协议。** 控制台与训练进程不共享生命周期，通过 run 目录内的文件通信。启动时控制台预分配 run 目录并写入 intent.json，训练进程以游离方式运行（脱离控制台，控制台重启不影响训练）；job.json 记录进程信息（pid / 启动时间），供存活探测与强制终止；停止请求写入 stop.flag，训练循环在步边界响应并收尾（只清理早于进程启动时刻的陈旧标记，不丢用户请求）；训练退出时写终态事件（metrics.jsonl 的 exit 记录，reason 取 done / stopped / error）。状态完全从 run 目录推导（心跳 + 终态事件），终端直接启动的训练同样受控。

**作业体系（训练 + 编码）。** 编码作业沿用同一协议：控制台启动游离进程并在产物目录写 job.json（含参数快照〔数据源 / 词表 / 范围 / 目标分片数〕）与 launch.log；停止为强杀进程树（编码可续算：重跑自动跳过已完成分片）；进度以产物目录 .npy 计数为准（不解析日志文本）；作业发现覆盖 runs / data/derived / assets/tokenizer 三处，控制台重启后从文件重建。进程存活判定用退出码（STILL_ACTIVE）而非 OpenProcess 成功与否（僵尸句柄会假阳）。

### 测试

| 文件 | 覆盖点 |
|---|---|
| `test/test_config.py` | 推导换算、非法配置必须报错、int/float 边界 |
| `test/test_tokenizer.py` | 编解码往返、特殊 token、字节表 |
| `test/test_dataloader.py` | 打包性质（每行 BOS 开头、零填充、利用率）、恢复状态 |
| `test/test_model.py` | 前向形状、loss 有限、参数量、采样形状 |
| `test/test_train_smoke.py` | 单批过拟合（loss 显著下降）、端到端微跑、终态事件、停止协议 |
| `test/test_experiment.py` | run 目录规划、控制协议（stop.flag）、启动元信息 |
| `test/test_jobs.py` | 启动参数校验、run 目录与意图落盘、停止协议、强杀（含进程树清除）、进程存活（含僵尸态）、作业聚合扫描 |
| `test/test_activity.py` | 命令行解析、进程分组、进度取证、快照合并 |
| `test/test_dashboard.py` | 状态分类、数据读取、路径安全、HTTP 冒烟（读取 + 控制 + 数据域 + activity） |
| `test/test_console_data.py` | 数据源登记、产物扫描与状态、词表指纹一致性、磁盘、路径安全、阶段推导 |
| `test/test_compare.py` | 对比组装（序列 / 摘要 / 配置差异——纯函数） |
| `test/test_monitor.py` | 资源采样（CPU / IO 差分、磁盘域与缓存、并发安全） |
| `test/test_files.py` | 文件域白名单（解析 / 越界 / 删除保护） |
| `test/test_queue.py` | 训练队列（入队 / 泵判定 / 终态记录 / 持久化） |
| `test/test_evaluate.py` | bpb 与手算对照 |
| `test/test_bpe.py` | BPE 训练 / 编解码往返（fuzz）/ 存储 / 字节表 / 分块无损 |
| `test/test_tok_encode.py` | 批量编码（BOS 拼接语义 / 跳过逻辑 / 端到端小语料） |

## 现状

- **实施进度**：期 1（骨架：配置 / common / experiment / 测试）与期 2（通电直路：byte 分词 / 数据管线 / 基线 GPT / 优化器 / 训练循环 / 评估 / 采样）已落地；BPE 分词器与首个正式词表已完成（`assets/tokenizer/bpe-32k/`：SkyPile-150B 10M 字符 / 32768 词表 / 32511 merges / 训练 685s / held-out 压缩率 4.67 字节/token）；训练控制台已上线（监控 → 读写控制）；检查点 / 续训（`--resume`）与采样入口（`src/sample.py`）已落地（含 bpb 对照测试——期 3 完成）。
- **验证**：pytest 全绿（170 项）；冒烟训练通过（全量 1024 步：loss 5.55 → 0.005、val bpb → 0.007、约 18 万 tok/s；产物见 `runs/smoke-d4-*`）；控制台端到端实测通过（新建 / 启动 / 停止 / 强杀 / 重跑 / 删除 / 双实例防呆；控制台 v0.7.0 实测：发起编码 / 停止（进程树清除）/ 续编（跳过已完成）/ 删除 / 数据源登记）；编码提速对拍通过（114 样本逐位一致）与压测通过（8 分片 × 85MB / 8 worker：10.08 MB/s）；段级清理改造对拍通过（15.8MB 语料新旧逐位一致，含短段长多次清理场景）；续训验收通过（位级等价：中断续跑与连续跑 loss 逐位一致 + 检查点全等；真实链路：85 步中断 → 续训跑完 1024 步、metrics 无缺口）；控制台 §13 批 1 验收通过（对比视图 / 编码全参数 / 资源监视器——浏览器端到端 + 多任务并行实测）；§13 批 2 验收通过（训练闭环 / 文件资源管理 / 产物校验——全链浏览器实测）；§13 批 3 验收通过（通知中心 / 全表单编辑器 / 训练队列——全链浏览器实测）。
- **控制台（v0.13.0，单屏工作台）**：`python -m src.dashboard`（127.0.0.1:8901，零依赖）——顶栏（阶段指示 + 磁盘 + 资源区〔CPU / 内存，点击展开资源监视抽屉〕+ GPU）+ 活跃条（全部运行中作业：进度 / 速率 / 预计完成 / 停止；编码行含实时 IO 速率；汇总行分类合计；进程事实层，与发起方式无关）+ 数据卡（词表与产物状态、进行中进度、发起编码、数据源管理）+ 训练区（列表与过滤；详情：4 曲线 / 采样 / 日志 / 配置 / 数据来源）；发起与管理走抽屉（编码全参数）；训练闭环（检查点区：续训 / 采样 / 评估 / 删除；文件区：打开 / 复制路径）；文件资源管理（数据集区块与详情抽屉〔分片清单 / 导航 / 打开 / 删除文件〕；产物校验〔对账 + 抽样 decode〕；词表打开 / 删除）；通知中心（铃铛 / 未读计数 / 系统通知开关）；配置全表单编辑器（26 字段分节 + 校验错误定位 + 克隆）；训练队列（入队 / 自动衔接 / 管理抽屉）；对比模式（列表勾选 ≥2 → 叠加曲线 / 指标表 / 配置差异，`#/compare/` 深链）；hash 深链 `#/run/<name>`。视觉（v0.9.0 已实施）：暗室仪表盘风格——背景光斑 / 玻璃卡片 / KPI 大字 / 渐变进度 / 图表渐变与发光（见 `console-design.md` §12）。
- **批量编码**：`python -m src.tok_encode`——jsonl → uint16 npy（多进程文件级并行；每文档 [BOS] + tokens 拼接；已存在时跳过）。输出采用「占位 header + 段级追加写 + 回填」，编码缓存按段清理（`--segment-chars`，默认 2500 万字符）——内存与文件大小解耦。可从控制台发起 / 停止 / 续编（作业记录与参数快照存产物目录 job.json）。`--pin` 将 worker 逐个绑定专属逻辑核（Windows；避免被系统集中调度到 E 核，建议 `--workers` = 逻辑核数）。实测（8 分片 × 85MB / 8 worker）：总吞吐 10.08 MB/s；大文件（1.2GB 级）单 worker 约 0.68 MB/s（8 worker 并行同步推进，首分片约 31 分钟）；全核（20 worker / `--pin`）：合计 21 MB/s（2026-10-03）。
- **环境**：Python 3.14.5 venv（`.venv`）；torch 2.14.1+cu130（官方 CUDA 频道）；numpy / pytest。
- **命令**：见 `README.md`。
