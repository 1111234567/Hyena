# 批 2 施工单 —— 数据管线 + FP8 基线 + 首个中文基线

> 建立: 2026-10-03 | 来源: 主文档「数据管线」设计 + decisions 2026-10-03(FP8) + diary 10-02/10-03

## A. 数据管线（多文档流式 + val 划分 + best-fit 打包）
- [x] A1 dataset.py: 产物目录装载（文档索引缓存 + 指纹校验 + val 切点）
- [x] A2 dataloader.py: BestFitPacker（BOS 对齐 best-fit）+ 恢复语义（水位线）
- [x] A3 train.py 接线（raw / encoded 两形态分派）+ 日志
- [x] A4 测试（打包性质 / 索引 / val 切点 / 恢复）——189 全绿
- [x] A5 44 集实测（索引 31s / 1688.5 万文档 / val 切点 5169.8 万 token / 打包 3029 行/s）

## B. FP8（设计 → 实施）
- [ ] B1 设计定稿（tensorwise 动态 / e4m3+e5m2 / 接入范围 / 配置字段）
- [ ] B2 src/fp8.py 实施
- [ ] B3 接线（model / common / config / train）
- [ ] B4 test_fp8.py
- [ ] B5 数值验收（bf16 对照）

## C. 首个中文基线
- [ ] C1 配置定稿（规模 / 预算 / T / val_fraction —— 待 Jerry）
- [ ] C2 小冒烟（真实数据 + FP8）
- [ ] C3 正式训练开跑（静机）
- [ ] C4 曲线 / 样本检视

## D. 收尾
- [ ] D1 文档（CHANGELOG / 主文档 / README）
- [ ] D2 控制台兼容（数据来源显示核对）
- [ ] D3 提交 + 记忆更新

## 关键设计点（已定）
- val 划分: 语料尾部按文档边界、val_fraction 比例; 切点落文档起点
- best-fit: 每行从 BOS 起、缓冲内选最大可完整放入文档、放不下时裁剪最短文档精确填满（利用率 100%）
- 恢复语义: 水位线 w = 最小未消费文档序（[0..w) 已消费不重; w 以上允许重放、不漏）
- 文档索引: <derived>/doc_index/ 缓存（meta.json + 每文件 bos.npy）; 指纹校验防混用
