# task-checklist — 编码器改造 + 子集编码（2026-10-03）

> 目标：BPE 编码器段级改造（v0.6.1）+ 前 44 分片子集编码（~10%，输出 → data/derived/）
> 路线：测量定参 → 段级 + 输出流式化 → 测试对拍 → 跑子集 → 验收
> 完成即删本文件。

## ① 测量
- [x] 探针 A：块结构统计（块长 / 频次 / 复用距离 / 文档大小）→ scripts/probe_bpe_stats.py
- [x] 探针 B：编码速度 / 内存曲线（4 分支 + 间隔扫描）→ scripts/probe_encode_mem.py
- [x] 汇总 → 定段大小 2500 万（对照数据见 CHANGELOG v0.6.1）

## ② 实施（v0.6.1）✅ 已提交 2b6611a
- [x] bpe.py：缓存上限「保险丝」删除（随 v0.6.1 提交）
- [x] tok_encode.py：段级清理（--segment-chars 默认 2500 万）+ 输出流式化（npy header 占位回填）
- [x] 测试 + 对拍（79 全绿；15.8MB 语料新旧逐位一致）

## ③ 跑子集（已暂停 @25/44）
- [x] 44 文件开跑（8 worker；输出 data/derived/skypile-zh-subset44-bpe-32768-3f9f0162；02:07 起）
- [x] 首查正常：每 worker ~1.05 MB/s、已写 ~122MB / 5min（读 ~300MB）
- [x] 暂停 @25/44（03:53 手动暂停，经控制台停止接口，进程树全灭；产物 25 npy + 8 个中断分片 .tmp）
- [ ] 续跑（控制台数据页「续编」或 tok_encode 重跑——自动跳过已完成分片；.tmp 分片将重编）
- [ ] 完成后对账（token 数 + 抽样 decode）+ 收尾

## ④ 验收
- [ ] token 对账 + 抽样 decode 对拍
- [ ] 文档更新（CHANGELOG / model-training.md / MEMORY）+ 提交
