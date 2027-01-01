> **[只读历史归档]** 本文件完整保留历史正文零修改；现行五层文档总导航请见 [`docs/README.md`](../docs/README.md) · 纯净设计主文档 [`docs/design.md`](../docs/design.md) · 实验总地图 [`docs/experiments.md`](../docs/experiments.md)。

# 控制台重设计——期 1 施工单（真实 + 单屏）

> 方案：`console-design.md`（2026-10-03 重新设计）。期 1 目标：状态引擎 v2（机器事实）+ 单屏工作台。
> **状态：全部完成（v0.8.0，2026-10-03）**。提交：a87ef38（后端）/ 8c2d862（前端）/ 279bdab（文档）。

## 后端

- [x] 探针：真实进程表结构（venv python = launcher→真身双层；worker 为 multiprocessing 子进程）
- [x] `src/activity.py`：进程快照（PowerShell 10s 缓存）+ 命令行解析 + 三源合并 + 进度/速率/ETA（活体验证：44 集 17→18/44、8 workers、片/时、ETA ✓；临时作业 external=False 识别 ✓）
- [x] `src/dashboard.py` 集成：`/api/activity` + `/api/activity/stop` 新增；`/api/runs` 状态/进度改造（补判 3 个 done ✓、preview 归 ended ✓）；scan_derived 接入 activity（running ✓）；停止路径 kill_pid_tree
- [x] 后端测试：`test/test_activity.py`（12 项）＋现有测试适配；全量 111 全绿

## 前端（单屏）

- [x] `index.html` + `style.css`：单屏布局（顶栏 / 活跃条 / 数据卡 / 训练区）+ 抽屉容器
- [x] `app.js`：轮询调度 + 主区两模式（列表 / 详情；对比属期 2）+ hash 深链 #/run/<name>
- [x] `activity-bar.js`：活跃条（作业行 + 停止 + 空闲态）——停止路径实弹验证（临时作业进程树全灭）
- [x] `data-panel.js`：数据卡（产物列表 + 进度 + 发起编码入口）；「用它开训」属期 3（训练侧消费产物的管线属批 2）
- [x] `runs-panel.js` + `run-detail.js`：列表（过滤 + 进度条）与详情（曲线/采样/日志/配置/数据来源）
- [x] `launch-drawer.js` + ui.js 抽屉组件：新建训练 / 发起编码 / 数据源管理 / 产物详情 / 词表详情
- [x] 旧视图文件（runs-view / data-view / new-view / overview-view）已停止引用；**物理删除待 Jerry 确认**

## 验收（对照 console-design §9 期 1）

- [x] 活体：44 集编码运行中时，活跃条/数据卡显示 N/M、速率、ETA（与文件计数一致）
- [x] 状态词表：无「空闲」误报；「已编码/中断」消失（补判 done / 已结束）
- [x] 外部作业可停止（进程树）——实弹：临时作业 root+真身全灭，44 集不受影响
- [x] 测试全绿（111）+ 新增入库
- [x] 浏览器端到端（扫一眼 / 列表过滤 / 详情 / 抽屉 / Esc / 深链）

## 收尾

- [x] CHANGELOG v0.8.0 / pyproject / model-training.md / console-design §11 实施记录
- [x] MEMORY.md / decisions 同步（2026-10-03 核实补全：MEMORY 活跃项目表 + Open Loops 已含 v0.9.1 与 44 集收官；decisions 17 条齐全）
- [x] git 提交（a87ef38 / 8c2d862 / 279bdab）

## 遗留

- ~~旧视图文件删除：待确认（runs-view.js / data-view.js / new-view.js / overview-view.js）~~ ✅ 已删除（提交 6aaf389）
- ✅ v0.9.0 UI 美学升级（提交 4e7c53e）+ taskkill 竞态修复（提交 6d1d574）
- 期 2（对比）与期 3（衔接）按 console-design §9 推进
