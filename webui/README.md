# `webui/` 本地训练控制台前端架构与文件索引

> **目录定位**：本目录是 `F:\model-training` 单机训练控制台的纯原生前端（HTML5 + ES Modules + CSS3 + Canvas 2D），**零构建工具、零 npm 依赖、零框架运行时**，由零 `torch` 标准库后端 [`../src/dashboard.py`](../src/dashboard.py) 直接托管。
> **设计溯源**：本说明吸收早期单屏工作台与全面控制设计原稿 [`../archived/console-design.md`](../archived/console-design.md) 的核心原则，并更新至现行 **工作流程导航（数据 → 词表 → 预训练 → 后训练）+ SSE 单写者推送流 + 全局缓存空间 + Keyed 原位更新** 架构。
> **关联后端与测试**：[`../src/README.md`](../src/README.md)（控制台后端 9 文件）· [`../src/dashboard.py`](../src/dashboard.py) · [`../src/stream.py`](../src/stream.py) · [`../test/test_dashboard.py`](../test/test_dashboard.py) · [`../test/test_stream.py`](../test/test_stream.py)

---

## 一、核心架构：零 `torch` 控制面与 SSE 下行推送

1. **零 `torch` 控制面解耦**：后端 9 文件（`dashboard` / `stream` / `activity` / `console_data` / `jobs` / `queue` / `monitor` / `compare` / `files`）全量使用 Python 标准库与 Win32 `ctypes`，绝不导入 `torch` 或占用显存；训练、编码、词表训练与采样/生成均以隔离独立子进程运行，并以“进程快照 + 文件活动 + `job.json`”三源机器事实推导统一状态（命令行发起的作业同样实时可见、可管、可停）。
2. **读写分离（SSE 下行 + REST 上行）**：
   - 早期原稿采用的 5 秒轮询已全面演进为 [`../src/stream.py`](../src/stream.py) ↔ [`stream.js`](stream.js) 的 **per-客户端有序 SSE 下行长流**（`GET /api/stream?client=<id>&last=<seq>`，附流式 gzip 与 `ping` 心跳）。
   - 服务端仅由唯一观察线程组装与编号（零锁单一写者），以“全量 = 前缀为零的分段增量”推送 `snapshot` / `update` / `rebuild` 与热 run 详情帧（`run-static` / `run-files` / `run-log` / `run-sample` / `run-metrics`）。
   - 客户端维护单调已收最大号 `last`：遇到重复帧直接丢弃；检测到跳号（`id > last + 1`）时经 `POST /api/stream/resync` 请求 16,384 条已发历史窗口内的精确缺口补传；服务端重启或会话超窗时通过 `rebuild` 自动清缓存并重建；所有控制命令与冷 run 首次详情拉取仍走 REST（[`api.js`](api.js)）。
3. **全局缓存空间 + 惰性脏渲染 + Keyed 原位更新**：
   - [`space.js`](space.js) 集中持有六大状态域（`activity` / `runs` / `overview` / `queue` / `gpu` / `monitor`）与 run 详情缓存，数据流入与界面渲染彻底分离，切页与切换热 run 零额外请求。
   - 隐藏视图通过 `dirtyViews` 标记延迟渲染；高频刷新的活跃条、训练列表、数据卡与队列栏采用 **keyed 原位增量 DOM 更新**，杜绝 SSE 推送期间的画面闪烁与按钮点击吞没。
4. **全面控制闭环与视觉体系**：保留“暗室仪表盘”语义色与等宽数字排版（[`style.css`](style.css)），覆盖四资产域（数据源 / 编码产物 / 训练 runs / 词表）白名单文件管理、全表单训练/续训发起与克隆、编码全参数（含 `--pin` 绑核）与产物抽样校验、词表训练与实时试切实验室、多 run 叠加对比（按步数 / 按进度对齐）、NDJSON 流式试跑推理、事件驱动训练队列、CPU 每核热条/作业 IO 资源监视及基于状态转移检测的通知中心。

---

## 二、全部前端文件清单（`21` 个文件）

### 2.1 页面入口与主题样式（`2` 文件）

| 文件 | 职责说明 |
| :--- | :--- |
| [`index.html`](index.html) | 主页面骨架：顶栏（品牌 / 连接态 / 资源监视 / 通知铃铛）、常驻活跃条、左侧工作流程导航（数据 / 词表 / 预训练 / 后训练）、主工作区、右侧训练队列栏、共享滑出抽屉与暗色确认弹窗 |
| [`style.css`](style.css) | 控制台统一样式与暗室仪表盘主题令牌（语义状态色、等宽数值、玻璃态卡片、响应式 2 列 Grid 表单与滚动条定制） |

### 2.2 应用调度、推送流、状态空间与公共组件（`6` 文件）

| 文件 | 职责说明 |
| :--- | :--- |
| [`app.js`](app.js) | 应用入口：装配全部模块、维护工作流程视图与训练区三模式（`list` / `detail` / `compare`）、Hash 路由深链、惰性脏渲染门控与 SSE 帧派发 |
| [`stream.js`](stream.js) | SSE 下行长流客户端：管理 `clientId` 与单调 `last` 编号、跳号去抖上报 `/api/stream/resync`、新会话/`rebuild` 自动恢复与退避重连 |
| [`space.js`](space.js) | 全局缓存空间：保存六大实时域与 per-run 详情缓存（曲线 / 静态配置 / 检查点与文件 / 采样 / 日志偏移），提供域级订阅通知 |
| [`api.js`](api.js) | `fetch` 统一封装（`getJSON` / `postJSON` / `putJSON` / `delJSON`）与后端 `{"error": "..."}` 错误消息解析 |
| [`ui.js`](ui.js) | 公共 UI 原语：DOM 助手、字节/计数/时间格式化、Toast 提示、带代际令牌与防丢草稿保护的滑出抽屉及暗色二次确认弹窗 |
| [`chart.js`](chart.js) | 零依赖 Canvas 2D 折线图组件：支持单序列与多序列叠加对比、大序列降采样、EMA 平滑、P2–P98 去尖峰、按步数/按进度 % 对齐与悬浮读数 |

### 2.3 主工作台视图与常驻面板（`6` 文件）

| 文件 | 职责说明 |
| :--- | :--- |
| [`activity-bar.js`](activity-bar.js) | 常驻活跃条：展示全部运行中作业（训练 / 编码 / 词表）的实时进度、吞吐/IO 速率、预计完成时间、安全停止入口与空闲态最近完成摘要（keyed 原位更新） |
| [`data-panel.js`](data-panel.js) | 数据准备视图（数据源登记与预览、编码产物卡片与状态进度）+ 词表视图（词表资产卡与实时试切分词实验室） |
| [`runs-panel.js`](runs-panel.js) | 训练记录列表：正式 run 与测试/冒烟 run 分区折叠、状态过滤、多选进入对比模式与 keyed 原位增量更新 |
| [`run-detail.js`](run-detail.js) | 训练详情主视图：首屏 KPI、2×2 曲线（平滑与去尖峰）、采样输出、智能贴底 `stdout`/`launch` 日志、检查点管理（续训/手动采样/评估/删除）、文件构成及 NDJSON 流式试跑推理抽屉 |
| [`compare-view.js`](compare-view.js) | 多 run 对比视图：loss/bpb 叠加曲线（支持按步数或按进度 % 对齐）、终值指标汇总表与配置字段级差异高亮 |
| [`queue-panel.js`](queue-panel.js) | 右侧训练队列面板：展示当前运行与等待项、keyed 原位更新、点击跳详情、显式移除与等待中卡片拖拽排序 |

### 2.4 控制与资产详情抽屉（`5` 文件）

| 文件 | 职责说明 |
| :--- | :--- |
| [`launch-drawer.js`](launch-drawer.js) | 全部抽屉的对外统一门面（保持历史导出稳定，内部拆分至下方 4 个专用子模块） |
| [`train-drawer.js`](train-drawer.js) | 训练发起、断点续训与 run 克隆抽屉：2 列 Grid 全表单、Loop-Omni 结构化参数分节、配置模板加载/保存、实时推导预览与防串防丢草稿 |
| [`encode-drawer.js`](encode-drawer.js) | 发起 BPE 批量编码抽屉：默认优先最新就绪词表、动态逻辑核数与 `--pin` 绑核提示、分片限额与覆写选项 |
| [`tok-train-drawer.js`](tok-train-drawer.js) | 训练新词表抽屉：SuperBPE-64k / BPE-32k 预设、手改参数自动取消预设高亮、重名内联警告与多数据源/子桶勾选 |
| [`asset-drawers.js`](asset-drawers.js) | 资产管理与详情抽屉集合：数据源登记/移除、数据集分片清单与原文预览、编码产物分片统计与抽样 decode 校验、词表指纹与历史详情 |

### 2.5 资源监视与通知中心（`2` 文件）

| 文件 | 职责说明 |
| :--- | :--- |
| [`monitor.js`](monitor.js) | 顶栏紧凑 CPU/内存指示与详细监视抽屉（GPU 利用率与显存、系统内存、CPU 每核热条、每作业实时 IO 速率及四资产域磁盘占用分布） |
| [`notify.js`](notify.js) | 作业状态转移检测器（训练完成/出错、编码完成、词表训练终态，排除用户主动停止误报）、顶栏通知铃铛、`localStorage` 历史（上限 50 条）与可选浏览器系统通知 |

---

## 三、启动控制台

```powershell
# 启动控制台服务并在浏览器访问 http://127.0.0.1:8901
.\.venv\Scripts\python.exe -B -m src.dashboard --port 8901
```
