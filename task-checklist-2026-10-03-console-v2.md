# 控制台重设计——期 1 施工单（真实 + 单屏）

> 方案：`console-design.md`（2026-10-03 重新设计）。期 1 目标：状态引擎 v2（机器事实）+ 单屏工作台。

## 后端

- [x] 探针：真实进程表结构（venv python = launcher→真身双层；worker 为 multiprocessing 子进程）
- [x] `src/activity.py`：进程快照（PowerShell 10s 缓存）+ 命令行解析 + 三源合并 + 进度/速率/ETA（活体验证：44 集 17/44、8 workers、13 片/时、ETA ✓）
- [x] `src/dashboard.py` 集成：`/api/activity` 新增；`/api/runs` 状态/进度改造（补判 3 个 done ✓、preview 归 ended ✓）；scan_derived 接入 activity（running ✓）；停止路径支持进程发现的 pid（kill_pid_tree）
- [x] 后端测试：`test/test_activity.py`（12 项）＋现有测试适配（词表变更 + 进程扫描隔离）；全量 111 全绿（提交 a87ef38）

## 前端（单屏）

- [ ] `index.html` + `style.css`：单屏布局（顶栏 / 活跃条 / 数据卡 / 训练区）+ 抽屉容器
- [ ] `app.js`：轮询调度 + 主区三模式（列表 / 详情 / —【期 2 对比】）
- [ ] `activity-bar.js`：活跃条（作业行 + 停止 + 空闲态）
- [ ] `data-panel.js`：数据卡（产物列表 + 用它开训 + 发起编码入口）
- [ ] `runs-panel.js` + `run-detail.js`：训练列表与详情（从 runs-view.js 拆改）
- [ ] `launch-drawer.js`：发起训练抽屉（从 new-view.js 改）+ ui.js 抽屉组件
- [ ] `overview-view.js` 撤销（职责并入）；`data-view.js` / `new-view.js` 被取代删除

## 验收（对照 console-design §9 期 1）

- [ ] 活体：编码运行中时，活跃条/数据卡显示 N/M、速率、ETA（与文件计数一致）
- [ ] 状态词表：无「空闲」误报；「已编码/中断」消失
- [ ] 外部作业可停止（进程树）
- [ ] 测试全绿 + 新增入库
- [ ] 浏览器端到端（打开/扫一眼/详情/停止）

## 收尾

- [ ] CHANGELOG / model-training.md / console-design.md §13 实施记录
- [ ] MEMORY.md / decisions 同步
- [ ] git 提交
