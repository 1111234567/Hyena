# CHANGELOG

> 版本历程（倒序、只追加）。

## v0.2.0 — 2026-10-02

- 基座设计定稿（模型 / 基座两层、模型契约、模块清单、五期实施；见 `model-training.md`）。
- 期 1/2 实现落地：config / common / experiment / tokenizer（byte）/ dataset / dataloader / model（基线 GPT）/ optim / evaluate / train。
- 测试 28 项全绿；冒烟训练通过（全量 1024 步：loss 5.55 → 0.005、val bpb → 0.007、约 18 万 tok/s）。
- 环境：Python 3.14.5 venv + torch 2.14.1+cu130（官方 CUDA 频道）。

## v0.1.0 — 2026-10-02

- 项目初始化：目录骨架（`src/` / `test/` / 文档三件套 / `pyproject.toml`）+ git 仓库。
