# CHANGELOG

> 版本历程（倒序、只追加）。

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
