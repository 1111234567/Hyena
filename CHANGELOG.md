# CHANGELOG

> 版本历程（倒序、只追加）。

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
