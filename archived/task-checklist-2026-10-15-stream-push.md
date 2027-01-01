> **[只读历史归档]** 本文件完整保留历史正文零修改；现行五层文档总导航请见 [`docs/README.md`](../docs/README.md) · 纯净设计主文档 [`docs/design.md`](../docs/design.md) · 实验总地图 [`docs/experiments.md`](../docs/experiments.md)。

# task-checklist-2026-10-15 — 流式推送改造（gzip 统一管线 + per-客户端消息序列）

> 状态：实施完成（2026-10-15）——待重启生效 + 公网一轮（发布验证）
> 完成后：设计并入 `model-training.md`「控制台」节；本单归档 `archived/`

---

## 背景（改造动机）

现状推送（v0.18.0）：连接建立时服务端全量读 metrics 并组装「预推送详情帧」——实测单连接 **0.44s 服务端 CPU + 14.6MB 帧（未压缩）**，且**每次连接都做**（打开/刷新/重连/多 tab）；SSE 未走 gzip（仅 REST 且 ≥1KB 才压）；前端「打开时首拉 + 预推送」双份全量、每秒全量重渲。数据随训练增长——「时间性累积」。

---

## §0 设计裁定（已定稿——实现依据，2026-10-15 会话）

### 0.1 统一编码管线（gzip，不区分）

一切响应体——REST / SSE 帧流 / NDJSON 流 / 静态文件——经统一编码出口；**不按大小、不按内容类型、不按通道区分**；流式响应接流式压缩器，**每帧 `compress + flush(Z_SYNC_FLUSH)` 保证帧级实时**（心跳与更新不被压缩缓冲扣住）；按 `Accept-Encoding` 协商（不支持 gzip 的客户端原样返回——协议兜底，非内容区分）。

### 0.2 推送 = 每客户端独立消息序列（不广播）

- 服务端为**每个客户端**排一条独立序列：独立编号（id 单调递增）、独立发送进度——**不再全局广播**。
- 消息 = 编号主体：域更新 / 运行中训练的详情增量（metrics / logs / files / static …）。
- 客户端只维护**一个数字**：`last`（已收最大 id）——不需要「单」。
- 心跳（ping）不编号、不参与序列。

### 0.3 缺口重发

- **客户端发现**：收到消息 `id ≠ last+1`（跳号）→ 发一个请求（带 `last`）→ 服务端重发缺口。
- **服务端发现**：建连或请求携带的 `last` 小于已发到的 id → 重发缺口。
- 重发依据：**每客户端的已发窗口**（id → 重放依据）：域/static/files = 重发当前值（幂等）；metrics/logs = 按数据段重读（精确）；读失效（重写）→ 转重建。
- **窗口外 / 服务端重启 → 全量重建**：序列继续编号，首发「重建标记」消息 → 客户端清缓存后按后续消息重建（低频回退路径）。

### 0.4 数据行为

| 对象 | 行为 |
|---|---|
| 主页面数据（域） | 连接建立**先给**（快照）；之后变化即推（全量小对象） |
| 运行中的训练 | 连接建立时推（新客户端 = **从零起的分段消息批次**）；之后每有更新增量推 |
| 冷的训练 | **不动**（不推）；冷打开 = 请求/回应（现有 REST 路径）；**客户端关闭冷训练时清理其缓存** |

**「全量 = 前缀为零的增量」**：初次交付即普通消息序列（分段），不做巨型帧。

### 0.5 旧机制清理（换代换彻底，不做兼容）

全局广播（`_broadcast`）／统一编号／预推送详情（`details_provider` / `run-detail` 帧）／`RunFeed` 全局观察——**全部移除**；前端 `prefillDetail` / `resyncDetail` / 运行中首拉路径**删除**。数据自带的位置信息（现状）保留——仅用于合并/去重，id 负责消息连续性。

---

## 开工前

- [x] 基线：pytest 全绿；控制台可重启（现状 v0.18.0）。
- [x] 复核本单 §0 与 `src/stream.py` / `src/dashboard.py` 现状差异点（写出口清单见 §1）。

---

## §1 批 1：统一编码管线（gzip）

**目标**：所有响应走同一编码出口；流式响应帧级实时压缩。

### 改动

- [x] `src/dashboard.py::_send_bytes`：移除 `len(body) >= 1024` 阈值与内嵌分支 → 统一「协商即压」；`_send_json` / `_send_text` / `_send_file`（静态）自动继承。
- [x] `src/dashboard.py::_get_stream`（SSE）：接流式压缩器（`zlib.compressobj(6, zlib.DEFLATED, 16 + 15)`；每帧 `compress() + flush(Z_SYNC_FLUSH)`；连接收尾 flush）；响应头 `Content-Encoding: gzip`。
- [x] `src/dashboard.py::_post_generate_stream`（NDJSON）：同上流式压缩（`send_event` 与子进程输出转发两处写出归口）。
- [x] 排查残余直写点（`wfile.write` / 其它 send_*），全部归口到上述三条路径。

### 验收

- [x] 各接口响应头含 `Content-Encoding: gzip`；传输量对拍（metrics 全量 14MB → ~3.5MB 级）。
- [x] SSE 帧实时性：心跳/更新帧到达间隔与压缩前一致（**本机 + 公网各一轮**）。
- [x] `generate_stream` 打字机流式不退化（浏览器实测）。
- [x] 全接口冒烟（含静态资源、404/错误路径、uploads）。

---

## §2 批 2：服务端 per-客户端序列（`src/stream.py` 重构 + dashboard 接线）

**目标**：广播 → 每客户端一条编号消息流；缺口重发落地。

### stream.py

- [x] **移除**：`PushConnection`、`StreamHub._broadcast`、`RunFeed`（全局观察+广播帧）。
- [x] **新增 `ClientSession`**（每客户端一份，跨连接存活）：
  - `client_id` / `next_id`（编号器，从 1 起） / `last_sent`；
  - `progress`：各 run 已发数据位置（metrics/logs 字节位）；
  - `window`：已发消息窗口（`deque`，id → 重放依据；容量参数化）；
  - `pending_resend`（重发指令）/ 绑定连接。
- [x] **连接处理器**（`_get_stream`）：建连参数 `client` / `last` → 对账三态：
  - 有 session 且 last 在窗口可及 → **重发 [last+1, last_sent]** → 续实时；
  - 无 session / last 不可及（窗口外、服务端重启）→ **全量重建**（序列续编 + 重建标记）；
  - 全新客户端（无 last）→ 初始批次。
- [x] **发送循环**（连接线程内）：
  - 初始批次：域快照 → 每运行中 run（static → files → metrics 全量[**分段上限参数化**] → logs 尾部 → 最新样本）→ 转实时；
  - 实时：轮询——域代数变化 → 更新消息；各 run 新数据 → 增量消息（复用 `read_jsonl_range` / `_read_new_lines` 原语）；重写检测随读取（命中原三判据）→ 发 `reset` 消息；
  - 新 run 出生（运行中集合变化）→ 为该 run 推批次；
  - 心跳穿插（不编号）；`pending_resend` → 从窗口重发。
- [x] 消息格式：payload 增加 `id` 字段；事件名沿用（`snapshot` / `update` / `run-metrics` / `run-log` / `run-files` / `reset` / …）。
- [x] 域数据组装保留**共享**（hub 每 tick 算一次 + 代数）；各 session 自行对比代数、自行发更新消息。
- [x] 参数常量区集中：窗口容量 / 批次分段上限 / 会话保留时长（断线后 session 保留期，超时清理）。

### dashboard.py

- [x] `/api/stream`：接受 `client` / `last` 参数。
- [x] 新增 `POST /api/stream/resync`（body `{client, last}`）→ 置 `session.pending_resend`；无 session / 无连接 → 不动作（等重连对账）。
- [x] **删除** `assemble_snapshot_details` 与 `details_provider`（职责并入初始批次）。
- [x] `hub.wake()` 调用点保留（动作后立即跑一轮）。

### 验收

- [x] 单客户端：打开——主页面先到、运行中训练分批到（网络面板逐条消息、带 id、无巨型帧）。
- [x] 断线重连（杀连接 / 断网 30s）：只重发缺口（KB 级）、无全量。
- [x] 人为跳号 → resync 请求 → 缺口补回。
- [x] 多 tab：两条独立序列、互不干扰。
- [x] 服务端重启：重连 → 全量重建（预期）；随后重连正常续传。
- [x] 文件重写（resume 场景模拟）：`reset` 消息 → 客户端重建。
- [x] 窗口外回退：last 很旧 → 全量重建。
- [x] `test_stream.py` 重写、`test_dashboard.py` 相关用例更新（见 §6）。

---

## §3 批 3：前端适配

### 改动

- [x] `webui/stream.js`：
  - `client` id（**内存生成**——刷新即新客户端）；连接参数 `?client=&last=`；
  - 收消息校验：`id == last+1` → 更新；否则 → `POST /api/stream/resync`（带 client/last）；
  - 重连（退避保留）时携带（client, last）；心跳不参与。
- [x] `webui/run-detail.js`：
  - **删除** `prefillDetail` / `resyncDetail`；
  - 运行中 run：打开 = **纯缓存渲染**（数据由推送来；未就绪 → 渐进渲染/「接收中」提示）——不再有首拉；
  - 冷 run：保留现有 REST 首拉路径（fetchStatic / fetchLowFreq / fetchMetricsAll / fetchDynamic）。
- [x] `webui/app.js`：**导航离开详情时**，若该 run 为冷（不在运行中）→ 清其缓存（`space.dropDetail`）。
- [x] `webui/space.js`：detail 缓存保留；接「关闭冷训练 → 清理」。

### 验收（浏览器矩阵）

- [x] 打开控制台不点详情：主页面先到；运行中训练数据随后到；点击详情**零请求**。
- [x] 冷训练：打开 → 拉取；关闭 → 缓存清理；再打开 → 重新拉。
- [x] 运行中结束（冷化）：最后数据到；关闭 → 清理；再打开 → 拉。
- [x] 断线重连（DevTools offline 30s）：恢复后缺口补齐、图表连续。
- [x] 刷新：全量重建（预期行为）。

---

## §4 批 4：收尾

- [x] 测试全绿（重写/新增后——见 §6）。
- [x] 文档：设计并入 `model-training.md`「控制台」节；`CHANGELOG.md` 条目。
- [x] 清理：旧代码路径、探针/临时物；本单归档 `archived/`。
- [ ] 发布验证：重启生效 + **公网一轮**（打开/详情/断线语义）——待重启后执行。

---

## §5 验证矩阵（汇总）

| # | 场景 | 预期 |
|---|---|---|
| 1 | 打开控制台（不进详情） | 主页面先到；运行中训练数据分批到；无 14.6MB 帧 |
| 2 | 打开运行中详情 | 零请求；数据在（或渐进） |
| 3 | 断线 30s 重连 | 缺口重发（KB 级）；无全量 |
| 4 | 刷新 / 新 tab | 全量重建（预期）；多 tab 独立序列 |
| 5 | 服务端重启 | 重连 → 全量重建；随后续传正常 |
| 6 | 文件重写 | `reset` 消息 → 重建 |
| 7 | 窗口外回退 | 全量重建 |
| 8 | 冷打开 / 关闭 / 再打开 | 拉取 → 清理 → 再拉取 |
| 9 | 运行中 → 结束 | 最后一波到；关闭清理 |
| 10 | gzip | 全部响应/帧压缩；SSE 实时性；NDJSON 流式 |

---

## §6 测试影响

| 文件 | 处置 |
|---|---|
| `test/test_stream.py` | **重写**（广播/hub/initial_frames/RunFeed 用例 → 编号序列 / 缺口重发 / 窗口回退 / 多 session） |
| `test/test_dashboard.py` | 更新 `test_http_stream_sse`（snapshot+预推送+update → 编号消息序列）；`generate_stream` 用例保留（可加 gzip 断言） |
| 其余 | 不受影响（改造后跑全量确认） |

---

## §7 实施注意

1. **换代换彻底**：旧路径全删，不留兜底；不兼容旧前端（本地单件、前后端同发）。
2. **全量 = 前缀为零的增量**：初次交付一律分段消息；单帧不做无限大。
3. **编号只给「消息」**：心跳/传输保活不编号、不参与对账。
4. **流式压缩纪律**：每帧 `Z_SYNC_FLUSH`；连接收尾 flush；禁止整体缓冲。
5. **读取原语复用**：`read_jsonl_range` / `_read_new_lines` / 重写三判据——语义不动（「最后完整行」边界）。
6. **同一 client 的新连接替换旧连接**（重连竞态：session 绑定新连接，旧连接退出）。
7. 参数（窗口/段上限/会话保留）实现时给初始值并写入常量区（可调）。
8. **验收含慢路径**：至少一轮公网（本机快 ≠ 全网快）。
9. 批 1 独立可发布（gzip 先行、零行为变更）——便于分批验证。
