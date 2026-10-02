# CHANGELOG

> 版本历程（倒序、只追加）。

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

- **训练控制台**：监控面板升级为读写控制台（`src/dashboard.py` + `webui/` 重写）——新建实验（意图编辑 + 推导预览 + 启动）、优雅停止、强制终止、重跑、删除、配置库管理、日志查看（stdout / launch）、GPU 状态；run 四态分类（运行中 / 已完成 / 已停止 / 中断）。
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
