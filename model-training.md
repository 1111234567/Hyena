# model-training — 主文档

> **本文件规定** ｜ 用途：描述本项目此刻的设计与现状
> 写：现状 + 设计 ｜ 不写：历史变更（→ `CHANGELOG.md`）
> 维护：随实现推进更新 ｜ 真源：设计与现状的唯一真源

---

## 定位

从零自写的 LLM 训练项目（PyTorch）。参考别人的开源实现，主体自写。

## 参考资料

| 项目 | 位置 | 说明 |
|------|------|------|
| nanochat | 本地 `E:\nanochat` | Karpathy 的极简训练实验平台；架构主体在 `nanochat/gpt.py`（CausalSelfAttention / MLP / Block / GPT） |
| modded-nanogpt | `github.com/KellerJordan/modded-nanogpt` | 社区 speedrun 竞技场；数十项已验证的架构/算法改进清单 |
| torchtitan | `github.com/pytorch/torchtitan` | Meta 官方预训练平台；多卡并行 / NVFP4 低精度训练 / loss 对比工具 |
| flash-linear-attention | `github.com/fla-org/flash-linear-attention` | 线性注意力等新兴架构的高效实现 |

## 设计

（待填——模型架构 / 训练循环 / 数据管线 / 配置系统）

## 现状

（待填）
