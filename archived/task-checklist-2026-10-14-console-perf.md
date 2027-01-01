> **[只读历史归档]** 本文件完整保留历史正文零修改；现行五层文档总导航请见 [`docs/README.md`](../docs/README.md) · 纯净设计主文档 [`docs/design.md`](../docs/design.md) · 实验总地图 [`docs/experiments.md`](../docs/experiments.md)。

# 控制台数据流改造 —— 施工单（2026-10-14）

> 目标：从根解决控制台「慢 / 打不开」——**观察层不再做收集**；全量数据以「**一次全量 + 增量同步**」供给（**图表不降采样**：完整点集持续生长）。
> 来源：`E:\pando\workspace\model-training-console-investigation.md`（调查证据）
> 原则：① 收集与请求分离（扫描退役，缓存/增量取而代之）；② 不降采样（增量到达 ≠ 截断/抽稀——图表任何时候都是全量点)；③ 换彻底（旧机制不留残余：WMI / degraded / 全量刷新 均退场）。

---

## 0. 背景（为什么这些改点成立）

调查实测的四个热点与对应根解：

| 现状热点 | 实测 | 根解（批次） |
|---|---|---|
| 每请求跑 WMI 进程扫描（并发 3 份） | 2.1~2.9s/次 | 批 1：作业自述 + 毫秒级存活探测（**不扫了**——不换扫描器） |
| 每请求全量解析 metrics（含 32 runs） | 0.19s/10.7MB，**随训练线性增长** | 批 2：统计增量缓存 + 明细增量同步（**规模解耦**） |
| 详情页每 5s 9 请求（含全量 10.7MB） | 30s 63 请求、慢波到 13.5s | 批 2/3：增量同步 + 静态件一次性 + 首屏不等数据 |
| 首屏被 `await tick()` 阻塞 | 白屏 5~13s | 批 3：先渲染骨架，数据异步填充 |
| 偶发「模块加载失败 → 全白屏」（复现 2/7，根因未锁定） | 服务端已排除 | 批 3：内联加载监测 + 自动重试（**闭合故障面**） |

已核实的支撑事实（方案支点）：
- 三类作业均有 job.json 体系：train 由进程自写；encode / tok_train 由控制台代写（→ 批 1 改为自写，统一）。
- `jobs.list_jobs()` / `is_process_alive()` 已存在且毫秒级（`/api/queue` 一直是 10~60ms —— 这就是批 1 的实测预告）。
- `monitor` 按 pid 集合读 IO 计数（不扫进程表）；d12-10b 实际进程组 = launcher + 真身两进程，IO 几乎全在真身——单 pid（job.json）口径与现状等价。
- `external` / `workers` 均为显示层标签（`activity-bar.js:101,104`、`runs-panel.js:145`）——替代来源见批 1.3。

---

## 1. 改动总表

| 文件 | 改动 | 批次 |
|---|---|---|
| `src/tok_encode.py` | 启动时自写 job.json（pid/started_at/argv/params/source） | 1 |
| `src/tok_train.py` | 同上 | 1 |
| `src/jobs.py` | 删「代写 job.json」（单一写者=进程）；`spawn_detached` 注入来源标记（env）；`write_job_info` 侧对齐 source | 1 |
| `src/activity.py` | **重写**：读三域记录 + 存活探测 + 尾部进度（WMI/进程组/命令行扫描全删） | 1 |
| `src/dashboard.py` | 消费点对齐（degraded 退役；pids/workers/external 口径）；metrics 接口新形态（全量包裹 + `?since&mtime` 增量）；`read_log_tail` 改尾部读 | 1/2 |
| `src/console_data.py` | 统计增量缓存 + `read_jsonl_range()`（共享增量读取原语） | 2 |
| `webui/run-detail.js` | 图表增量同步（全量拉一次 → 增量 append → 全量重绘）；静态件拆出 | 2/3 |
| `webui/app.js` | 首屏解耦（先 routeFromHash，tick 异步）；degraded 行删 | 3 |
| `webui/index.html` | 内联加载监测 + 重试提示元素；degraded-note 元素删 | 3 |
| `test/`（pytest） | 批 1/2 各组测试更新与新增（见批节） | 1/2 |
| `CHANGELOG.md` / `model-training.md` / `README.md` | 收尾文档 | 4 |

---

## 2. 分批实施

### 批 0 · 开工前复核（无代码）
- [x] 列「行为契约清单」：`/api/activity`、`/api/runs`、`/api/overview`、`/api/monitor` 的**字段集合**（现状为准）+ 前端消费点（grep）；后续实施不得减字段（除非本单注明退役项）。
- [x] 跑基线：`pytest`（227 全绿基线）+ 相关测试文件清单（activity / jobs / dashboard 现有覆盖）。
- [x] 核实 2 处实现细节：① train 的 `write_job_info()` 实际字段（params 快照内容）；② tok_encode / tok_train 的 argv 与 out 目录推导（自写所需信息是否齐备）。
- [x] 实测场景：以测试矩阵取代手工脚本（可见性 / 存活 / 停止各链组件覆盖；真作业实跑随运行窗口）。

### 批 1 · 作业事实层（WMI 退役）

**1.1 作业自写对齐（tok_encode / tok_train）**
- 在进程启动早期（解析 argv 后立即）写 `<out>/job.json`：`{type, pid, started_at, argv, params:{...}, source}`。
- `params` 快照字段对齐现状（编码：source/limit/workers/pin 等；词表：corpus/vocab_size 等）——以批 0 核实的 jobs 代写内容为蓝本。
- **单一写者**：删 `jobs.start_encode` / `start_tok_train` 的 job.json 代写。
- `source` 标记：`spawn_detached` 统一注入环境变量（如 `MT_SOURCE=console`）；三个作业进程写 job.json 时读取（缺席 → `external`）。
- 原子写对齐现有 `write_job_info` 的写法。

**1.2 activity.py 重写**
- 数据来源：`runs / data/derived / assets/tokenizer` 三域 job.json（复用 `jobs.list_jobs` 或同款逻辑）+ `is_process_alive` 存活 + `_read_metrics_tail` 进度。
- 输出字段对齐契约：`key / type / name / dir / status / pid / root_pid / started_at / external / params / metrics / progress / rate / eta_seconds`。
  - `root_pid` = job.json pid（树杀从它出发；launcher 父进程会随子退出——有现有测试兜底）。
  - `external` = `source != "console"`（缺字段按 external）。
- 删除：WMI 扫描 / 进程组 / `_pick_main` / `_pick_root` / `_descendant_count` / degraded 分支。
- `by_run` / `by_encode` 输出保持（runs / queue / resume-candidates 消费）。

**1.3 消费点对齐（dashboard.py）**
- `_snapshot()` / `_get_activity` / `_get_overview` / `_get_monitor` / `_post_activity_stop` / `_get_resume_candidates` 逐一适配新字段。
- `degraded` 字段退役：overview / activity 响应中删除；前端 `degraded-note` 元素与引用删除。
- `workers` 口径：encode = params.workers（现状即此值）；train = （可选）从 config 读并行度，读不到则省略（现状为 0 不显示，无显示回归）。
- `pids`：改单 pid（job.json）集合（monitor IO 聚合口径与现状等价——已核实）。
- `scanned_at` 若前端无消费则删（grep 确认）。

**1.4 测试 + 实测**
- [x] 现有 activity / jobs 相关测试更新（对照批 0 契约）。
- [x] 新增测试：① 自写 job.json 启动链（tok_encode / tok_train 启动）；② 「手工启动可见」链路（write_job_record + list_jobs + 存活探测组件覆盖，含真 spawn 的 env 注入验证；真作业实跑随运行窗口）；③ 停止后 alive=False、强杀路径仍有效。
- [ ] 实测：`/api/activity` 9~40ms（已验）；runs / overview 函数级等效 12.8ms；手工启动可见性与运行中无干扰——随重启后运行窗口验证。

### 批 2 · 大数据读取层（增量模型 · 含图表前端适配）

**2.1 增量读取原语（console_data.py 或 dashboard.py 数据区）**
- `read_jsonl_range(path, start_byte) -> (events, end_byte)`：从 start_byte 读至 EOF，**只消费到最后一个换行符**（end_byte = 最后完整行边界）；坏行容忍。
- **半行语义**（关键，防丢防重）：半行起点 = 上次的 end_byte；下轮从该点续读即自然补全。
- 统计增量缓存：`{path: {consumed, n_steps, n_samples, train_time_s, last, last_eval}}`；文件增长只解析新增段、累加；`size < consumed` → 重置全量重算；加锁（多线程请求）。
  - `summarize_run` 的 n_steps / train_time_s / n_samples / last_step / last_eval 改用此缓存（**字段与现状不变**）。

**2.2 metrics 接口新形态（dashboard.py）**
- `GET /api/run/<n>/metrics`（无参）→ `{events: [...全量...], offset: <完整行边界>, mtime: <stat.mtime>}`。
- `GET /api/run/<n>/metrics?since=<offset>&mtime=<m>` →
  - `offset` 增长 → `{events: [新增], offset: <新边界>, mtime}`；
  - `size < since` 或（`size == since` 且 mtime 不同）→ `{reset: true, offset, mtime}`；
  - 无变化 → `{events: [], offset, mtime}`。
- 文件缺失/为空 → 空数组 / reset（对齐现状「无 metrics 返回 []」）。
- `_get_compare` **保持** `read_metrics` 全量（低频、用户主动；列为观察项，不在本单）。

**2.3 前端图表增量同步（run-detail.js）**
- 详情态持有：`{steps: [], evals: [], offset, mtime}`。
- 打开：无参全量 → 填充 → render。
- 刷新（每 tick）：带 since → append → **全量点重绘**（不降采样、不抽稀——完整曲线持续生长）。
- reset → 清空重拉全量。
- **图表绘制性能观察项**：跑满（~30 万点×3 图）时若全量重绘卡顿，候选=双层绘制（历史层静态 + 尾部动态），仍不丢点不降采样——本期不做。

**2.4 顺路：`read_log_tail` 改尾部读**
- 现状全文件读 + split；改 seek 尾 256KB → 取尾 400 行（decode errors=replace；头部残行容忍，与现状语义一致）。

**2.5 测试 + 实测**
- [x] `read_jsonl_range` 单元：空文件 / 完整行 / 半行边界 / 追加后补全 / 回退截断 / 多字节边界。
- [x] 统计缓存对拍：**增量累计 vs 全量重算逐字段一致**；构造「边写边读」序列（写半行 → 写完整 → 截断重写）。
- [ ] 实测（待重启后验证）：打开 d12-10b 详情 —— 首拉耗时 + 增量每 5s 传输量 + 图表点数 = 文件行数（不降采样验收）。

### 批 3 · 前端渲染层 + 加载故障闭合

**3.1 首屏解耦（app.js）**
- 末尾顺序改为：`routeFromHash()`（骨架先出）→ `tick()`（不 await，异步填充）→ `setInterval` 系列。
- 「加载中」占位：列表/卡片区默认文案（防「空得像个错误」）。

**3.2 详情分层刷新（run-detail.js）**
- 打开时：静态件（config / env / intent / samples / checkpoints / files / manual-log）一次拉全。
- 每 5s：仅动态件 —— metrics 增量 + log 尾部。
- 每 30s（低频组）：checkpoints / files / samples 刷新（samples-select 选中项保持）。
- 请求预算：打开 9~10 个 → 稳态 2~3 个/5s。

**3.3 加载监测 + 自动重试（index.html 内联 + app.js 尾标记）**
- 内联脚本（不受模块加载失败影响）：监听资源错误（捕获阶段）+ 超时兜底（12s）→ 显示「界面加载中/失败，正在自动重试」→ 自动 `location.reload()` **一次**（sessionStorage 防循环；再次失败 → 明示手动刷新）。
- app.js 正常执行后置 `window.__mtBoot.ok = true` 并清重试标记。
- 如实备注：白屏触发根因未锁定（调查 §三·C）；本项为**故障面闭合**——再复现时不再全灭、可自恢复、有诊断入口。

**3.4 实测**
- [x] 首屏出壳（已验：13/13 模块 200、视图立即可见、hint 隐藏）；数据就绪时间随重启后复核。
- [ ] 详情页 90s 实测（待重启后验证）：请求数（目标 ≤3/5s）、延迟分布（无慢波）。
- [x] 失败注入验证通过（chart.js 临时 404 → 监测提示 + 自动重试一次 → 仍败显式「手动刷新」→ 恢复后自愈）。
- [x] 公网可达（curl 已验）；打开 / 详情随重启后复核。

### 批 4 · 收尾
- [x] 文档：`model-training.md`（控制台数据流节）、`README.md`（如涉及）、`CHANGELOG.md`（条目）。
- [x] 全量 `pytest` + 行尾检查（项目纯 CRLF 约定）。
- [x] 延迟对照表汇总（改前 vs 改后实测）→ 追加至调查文档或 CHANGELOG。
- [x] 施工单勾选完毕 → 归档 `archived/`。

---

## 3. 实施注意（细节雷区）

1. **半行绝不消费**：增量与统计缓存共用「只消费到最后换行」规则；`offset` 语义 = 完整行边界（**不是文件 size**）——否则下次从半行中间读会丢数据。
2. **reset 判据保守**：`size < since` 或（`==` 且 mtime 变）→ reset；宁可多一次全量重拉，不错拼接。
3. **单一写者**：job.json 由作业进程自写（删控制台代写）；启动到写盘的瞬态窗口（<1s）内列表可能未见——接受，不做等待。
4. **外部启动标记**：`spawn_detached` 注入 env 单点；三处 job 写入统一读取。历史旧 job.json 无 source → 按 external 显示（仅标签，不阻塞）。
5. **响应形态切换同批发布**：前端（run-detail）与后端（metrics 新形态）同一提交批次——不留双形态。
6. **`read_log_tail` 尾部读**：行数→字节估算取 256KB 上限；与现状「400 行」语义保持。
7. **不动 `read_metrics` / `_get_compare` / 训练侧任何写入**（范围收敛）。
8. **对运行中的 d12-10b 零干扰**：所有改动只读其文件；实测前确认不影响训练进程。
9. **行尾**：项目纯 CRLF；工具层已自动归一（读 LF / 写跟随）。新建文件走默认。

---

## 4. 验收总表

| 项 | 目标 | 手段 |
|---|---|---|
| activity / runs / overview 延迟 | <100ms（现状 0.6~13s） | 实测 5 连打 |
| 详情增量刷新 | 每 5s 传输 KB 级（现状 10.7MB 全量） | 浏览器网络面板实测 |
| 图表数据完整性 | **点数 = 文件行数（不降采样）** | 对拍 |
| 首屏 | 立即出壳、~1s 数据（现状白屏 5~13s） | 实测 |
| 规模不变式 | 统计/增量成本与文件历史大小解耦 | 造大文件验证 |
| 作业回归 | 发现（含手工三类）/ 状态 / 停止 / 强杀 / 队列 | 测试 + 实测 |
| 加载失败闭合 | 失败不再全灭、可自动恢复 | 注入测试 |

## 5. 观察项 / 明确不做

- **跑满时首拉**（~50MB 一次性）：优化候选 = gzip 响应 / ETag 条件请求 / 列式编码 / 双层绘制——**本期不做**（低频、一次性；先观察）。
- **compare 全量读保持**（低频主动）；**keep-alive / 推送 / psutil**：不做（缓存后连接与轮询成本自然消解——实测验证，仍突出再议）。
- **白屏根因**：未锁定（证据边界：缺 CDP 网络错误细节）；故障闭合后如再复现，用监测页 + 浏览器控制台抓现场。
