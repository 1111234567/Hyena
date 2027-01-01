# 实验 `d12-10b-pretrain`：`135.27M` 基线 GPT 百亿 token 完整预训练、跨分片无偏复核、复制探针与解码约束审计

> **实验代号**：`d12-10b-pretrain`（阶段 `01-baseline-gpt` 收官长训与平台工程基座终验；对应本机归档运行目录 `` `runs/d12-10b-20261013-013650` ``，训练周期 `2026-10-13 01:36` 至 `2026-11-25 00:37`）
> **架构定位**：在单张消费级 `NVIDIA GeForce RTX 4060 Ti 8GB` 上，将前序校准通过的 `12` 层稠密基线 GPT（`135,266,304` 唯一参数、`n_embd = 768`、`n_head = 6`、`sequence_len = 2048`、`bpe-32k` 词表、纯 BF16 + 分块线性交叉熵）完整跑满 **`10,000,007,168` tokens（`305,176` 唯一优化步，单遍 `epoch = 0`）**，全面检验百小时级跨 18 次断点续训的稳定性，并借助跨分片无偏复核与复制倾向探针，系统性暴露出评估口径耦合、顺序分片域漂移与 135M 稠密模型容量墙三大深层问题。
> **当前状态**：已完整完训并验收归档（`exit_reason = "done"`；有效 GPU 耗时 **`158.7035 h` / `571,332.52 s`**，含中断重做步总耗时 `162.7784 h` / `586,002.37 s`，有效平均吞吐 `17,503 tok/s`，步中位吞吐 `18,974.2 tok/s`；终态官方 `val_bpb = 0.984317`，最低 `0.983877` `@305,000` 步）；关键里程碑与源日志校验和已冻结入 [`legacy_gpt_and_50m_summary.json`](../../evidence/legacy-gpt-and-50m/legacy_gpt_and_50m_summary.json)。**诚实审计结论**：① `v0.19.1` 之前与 `micro = 2` 绑定的 8 行评估存在约 `-0.08 bpb` 的系统性低估（`step_242000` 旧口径 `1.0981` vs 新口径 `EVAL_BATCH_ROWS = 8` 32 行 `1.1764`）；② 末段 `step 278k -> 305k` 官方 `val_bpb` 骤降 `-0.1393` 中，仅 **`-0.0298 bpb`** 为 `zh_middle` 真实退火收益，其余约 **`-0.10 ~ -0.11 bpb`** 来自 `step 278,583` 顺序切回 `2020-45_zh_head` 的域对齐红利；③ 即使训满 10B tokens，135M 模型仍保持 `1.18%` 的单步重复概率（语料基线 `0.13%` 的 **`~9×`**），需在解码层施加 `repetition_penalty = 1.15` + `no_repeat_ngram_size = 3` 才消除逐字死循环。
> **文档写作规范**：严格遵守全仓文档红线——每组 `$$` 块级公式后均紧跟连贯技术文章式散文，逐一解释每个变量与运算；仅使用标准 KaTeX 兼容宏（`\mathbf`、`\operatorname`、`\mathbb`），`$$` 与 `$` 严格平衡，绝不将 `.gitignore` 下的本地运行产物目录写成 Markdown 链接。
> **前序依赖与关联源码**：[**前一篇：`d4-100m` BF16 vs FP8 对照与 `d12-200m` 校准**](d4-100m-bf16-vs-fp8.md) · [**下一阶段：`Loop-Omni v0.1.0` 50M 完训与 11 臂 GPU 消融**](../02-loop-omni-50m/v0.1.0-50m-and-v0.2.0-ablation11.md) · [`design.md`](../../design.md) · [`benchmark-standard-v1.md`](../../benchmark-standard-v1.md) · [`legacy-gpt-and-50m/README.md`](../../evidence/legacy-gpt-and-50m/README.md) · [`gpt.py`](../../../src/loop_omni/models/gpt.py) · [`sampling.py`](../../../src/loop_omni/nn/sampling.py) · [`val_bpb.py`](../../../src/loop_omni/probes/val_bpb.py) · [`dataloader.py`](../../../src/dataloader.py) · [`checkpoint.py`](../../../src/checkpoint.py) · [`sample.py`](../../../src/sample.py) · [`generate.py`](../../../src/generate.py) · [`d12-10b.json`](../../../archived/configs/d12-10b.json) · [`CHANGELOG.md`](../../../CHANGELOG.md)

---

## 1. 研究动机与实证背景

在 [`d4-100m-bf16-vs-fp8.md`](d4-100m-bf16-vs-fp8.md) 锁定纯 BF16 + 位置分块交叉熵工程基线并完成 `d12-200m`（`200M` tok，`val_bpb = 1.1927`）校准后，`d12-10b` 承担三项里程碑目标：

1. **百小时级工程基座压力实战**：单卡消费级主机上跨 43 天自然日、经历多次主动停机、系统升级与 18 次断点续训完成 `10B` tokens（`305,176` 步）完整预训练，实战检验顺序窗口数据流（`v0.15.0` `TokenStream` 零丢弃精确续点）、原子检查点与前缀指纹一致性校验、控制台 SSE 流式推送（`v0.18.0/v0.19.0`）等全套平台基础设施的长期可靠性。
2. **确立稠密自回归中文基座的真实能力天花板**：`d12` 拥有 `110.10M` 非嵌入参数（总参 `135.27M`），`10B` tokens 对应约 `90.8 tok/param`（约为 Chinchilla 理论最优 `20 tok/param` 的 `4.5×` 过训比）。在 44 集 SkyPile 中文新闻语料（`10.34B` tokens）上完整遍历一遍，可直接测出小参数稠密 Transformer 在充分过训后的真实语言建模极限、重复退化规律与事实性上限，为后续转向循环架构（`Loop-Omni`）提供诚实的参照系。
3. **建立反自欺的评测与数据审计纪律**：训练进行至第 `242,000` 步与第 `305,176` 步时，监控曲线先后暴露出“触底后假反弹 `+4.2%`”与“末 2.7 万步突降 `-0.14 bpb`”两处异常信号。对这两处现象的深入追查，直接催生了固定行数评估口径 `EVAL_BATCH_ROWS = 8`（`v0.19.1`）、跨分片无偏 bpb 复核协议以及后续 Stage 02 的文档级实时缺口交错与五道语料门禁。

---

## 2. 完整数学公式体系（100% 源码核验）

`d12-10b` 与 `d12-200m` 共享完全相同的稠密 GPT 前向与分块交叉熵数学定义（详见 [`d4-100m-bf16-vs-fp8.md` §2.1–2.2](d4-100m-bf16-vs-fp8.md)）。本节聚焦 `d12-10b` 长训期间新增定稿并固化于全仓源码的核心数学契约：精确顺序窗口流、解耦评估口径、解码重复约束算子与复制倾向统计量。

### 2.1 多文件顺序窗口流与零丢弃续点恒等式

自 `v0.15.0`（`2026-10-12`）起，[`src/dataloader.py`](../../../src/dataloader.py) 废除 `BestFitPacker` 打包器（实测消费 42 万篇文档时水位线仅推进 `720` 且续训存在 42 万篇级重放），改将有序分片集合 $\mathcal{F} = (F_0, F_1, \dots, F_{M-1})$ 视为一条跨文件拼接的一维 token 流 $\mathbf{S}$。记每行窗口长度 $T = \texttt{sequence\_len} = 2048$，每步样本行数 $R_b = B_{\text{tok}} / T = 16$，则流位置推进与检查点续点恒等式定义为：

$$
\mathbf{x}^{(k)} = \mathbf{S}[p_k : p_k + T], \qquad \mathbf{y}^{(k)} = \mathbf{S}[p_k + 1 : p_k + T + 1], \qquad p_{k+1} = p_k + (T + 1)
$$

$$
p_{\text{resume}}(s) = s \cdot R_b \cdot (T + 1) \pmod{L_{\text{train}}}, \qquad \text{epoch}(s) = \left\lfloor \frac{s \cdot R_b \cdot (T + 1)}{L_{\text{train}}} \right\rfloor
$$

逐项说明上述两式中的每一个变量与运算：第一式中，$\mathbf{S}[a:b]$ 表示在拼接后的全局一维 `uint16` 流上切取半开区间，每条训练样本消耗连续 $T + 1 = 2049$ 个 token，其中前 $T$ 个构成输入 $\mathbf{x}^{(k)}$、右移 1 位的后 $T$ 个构成自回归预测目标 $\mathbf{y}^{(k)}$，游标每次推进精确步长 $T + 1$（跨文件边界自动衔接，仅在训练集总长度 $L_{\text{train}}$ 末端不足 $T + 1$ 个 token 时舍弃零头并回绕至下一 epoch）。此设计从数学上保证每个有效 token 在单遍遍历中恰好被消费一次，彻底消除裁剪丢弃与超长文档滞留。第二式给出断点续训与训练延长接管段的精确流位置恒等式：其中 $s$ 为已完成优化步数，$R_b = B_{\text{tok}} / T$ 为每步总行数（与 `micro_batch_size` 无关），将 $s \cdot R_b \cdot (T + 1)$ 对 $L_{\text{train}}$ 取模即得恢复位置 $p_{\text{resume}}(s)$、整除即得轮次 $\text{epoch}(s)$；配合对已消费前缀分片计算的哈希指纹 `_prefix_hash`，既保证 `18` 次中断续训逐位无重放、无遗漏，又在语料前缀被意外篡改时立即显式报错拦截。

### 2.2 显存解耦评估口径与单步复制倾向探针

针对 `v0.19.1` 发现的评估窗口与 `micro_batch_size` 耦合失真问题，[`src/loop_omni/probes/val_bpb.py`](../../../src/loop_omni/probes/val_bpb.py) 冻结每批评估行数为全局常量 $R_{\text{eval}} = \texttt{EVAL\_BATCH\_ROWS} = 8$，使评估总 token 数仅由 `eval_batches` 决定；同时，离线复制探针通过度量自回归一步预测分布对当前输入 token $x_t$ 的直接拷贝概率质量来量化模型复读倾向：

$$
N_{\text{eval}} = K_{\text{eval}} \cdot R_{\text{eval}} \cdot T, \qquad \operatorname{SE}\!\bigl(\widehat{\operatorname{bpb}}\bigr) \propto \frac{1}{\sqrt{N_{\text{eval}}}}
$$

$$
p_{\text{copy}}(t) = \operatorname{softmax}\!\bigl(\mathbf{\ell}_t\bigr)_{x_t} = \frac{\exp(\ell_{t, x_t})}{\sum_{v=0}^{V-1} \exp(\ell_{t, v})}, \qquad \bar{p}_{\text{copy}} = \frac{1}{|\mathcal{E}|} \sum_{t \in \mathcal{E}} p_{\text{copy}}(t), \qquad f_{>0.5} = \frac{1}{|\mathcal{E}|} \sum_{t \in \mathcal{E}} \mathbb{I}\!\bigl[p_{\text{copy}}(t) > 0.5\bigr]
$$

逐项说明上述两式中的每一个变量与运算：第一式中，$K_{\text{eval}} = \texttt{eval\_batches} = 4$ 为验证批次数，$R_{\text{eval}} = 8$ 为与训练显存参数完全解耦的固定评估批行数，$T = 2048$ 为序列长度，故 `d12-10b` 升级后的标准评估集恒为 $4 \times 8 \times 2048 = 65,536$ tokens（较旧 `micro = 2` 时的 `16,384` tokens 扩大 `4×`，将单次 `val_bpb` 抽样标准误由约 `±0.02` 压缩一半至约 `±0.01`）；更宽的跨分片复核 `val_wide` 则取 $K_{\text{eval}} = 20$（`327,680` tokens）。第二式中，$\mathbf{\ell}_t \in \mathbb{R}^V$ 为模型在位置 $t$ 预测下一个词 $y_t$ 的原始 logits，$x_t \in \{0, \dots, V-1\}$ 为位置 $t$ 刚刚输入的当前 token ID，故 $p_{\text{copy}}(t) \in (0, 1)$ 精确衡量模型“把上一拍刚看到的 token 原封不动再吐一次”的概率质量；在评估集合 $\mathcal{E}$ 上取均值即得平均复制概率 $\bar{p}_{\text{copy}}$，而指示函数均值 $f_{>0.5}$ 统计模型以超过 50% 置信度强行复读上一 token 的位置占比，二者共同与语料自身相邻重复率基线（`0.13%`）对比。

### 2.3 自回归解码约束：保号重复惩罚与精确 $n$-gram 禁重算子

为在不修改预训练权重的前提下抑制小模型的逐字复读循环，`v0.19.2` 在 [`src/loop_omni/nn/sampling.py`](../../../src/loop_omni/nn/sampling.py) 中实现了两级顺序解码约束（默认 `repetition_penalty` $\gamma = 1.15$、`no_repeat_ngram_size` $n = 3$、温度 $\tau = 0.8$、$\text{top-}k = 50$）：

$$
\tilde{\ell}_v = \begin{cases} \ell_v / \gamma, & v \in \mathcal{U}(\mathbf{x}_{1:t}) \text{ 且 } \ell_v > 0 \\ \ell_v \cdot \gamma, & v \in \mathcal{U}(\mathbf{x}_{1:t}) \text{ 且 } \ell_v \le 0 \\ \ell_v, & v \notin \mathcal{U}(\mathbf{x}_{1:t}) \end{cases} \qquad (\gamma \ge 1.0)
$$

$$
\mathcal{B}_n(\mathbf{x}_{1:t}) = \Bigl\{\, x_{i+n-1} \;\Big|\; 1 \le i \le t - n + 1,\;\; \mathbf{x}_{i:i+n-2} = \mathbf{x}_{t-n+2:t} \,\Bigr\}, \qquad \hat{\ell}_v = \begin{cases} -\infty, & v \in \mathcal{B}_n(\mathbf{x}_{1:t}) \\ \tilde{\ell}_v / \max(\tau, 10^{-6}), & \text{否则} \end{cases}
$$

$$
\bar{\ell}_v = \begin{cases} \hat{\ell}_v, & \hat{\ell}_v \ge \hat{\ell}_{(k)} \\ -\infty, & \hat{\ell}_v < \hat{\ell}_{(k)} \end{cases}, \qquad y_{t+1} \sim \operatorname{Categorical}\!\Bigl(\operatorname{softmax}(\bar{\mathbf{\ell}})\Bigr)
$$

逐项说明上述三式中的每一个变量与运算：第一式对应 `_apply_repetition_penalty` 的 HuggingFace 保号语义，其中 $\mathcal{U}(\mathbf{x}_{1:t})$ 为当前上下文窗口 $\mathbf{x}_{1:t}$ 中已出现过的去重 token 集合，$\gamma \ge 1.0$ 为重复惩罚系数；对正 logit 除以 $\gamma$、对非正 logit 乘以 $\gamma$，保证无论 logit 正负，已出现词元的相对对数几率均严格单调压低，消除单纯除法在负 logit 区域反向“奖励”重复词的符号错误。第二式对应 `_ban_repeat_ngrams`（$n \ge 2$）：取当前上下文末尾长度为 $n - 1$ 的后缀 $\mathbf{x}_{t-n+2:t}$，扫描历史序列全部出现该前缀的位置 $i$，将其后继词元 $x_{i+n-1}$ 收入禁选集 $\mathcal{B}_n(\mathbf{x}_{1:t})$ 并把对应 logit 置为 $-\infty$（当 $n = 1$ 时退化为禁止全部已现词元，仅作诊断），从而在采样阶段以硬约束杜绝任何长度为 $n$ 的逐字片段二次重演，随后除以带下界保护的温度 $\max(\tau, 10^{-6})$。第三式中，$\hat{\ell}_{(k)}$ 为截断后第 $k$ 大 logit 值，低于阈值的尾部词元全部屏蔽为 $-\infty$，最后经 FP32 Softmax 归一并由多项分布采样下一 token $y_{t+1}$。

---

## 3. 参数账本与超参配置表

`d12-10b` 采用与 `d12-200m` 完全同构的 `135,266,304` 参数稠密 GPT 架构（`wte = 25,165,824`、`12` 层 `blocks = 84,934,656`、`lm_head = 25,165,824`、非词嵌入缩放参 `110,100,480`，详见 [`d4-100m-bf16-vs-fp8.md` §3.1](d4-100m-bf16-vs-fp8.md)），完整训练配置核验自 [`archived/configs/d12-10b.json`](../../../archived/configs/d12-10b.json) 与 [`legacy_gpt_and_50m_summary.json`](../../evidence/legacy-gpt-and-50m/legacy_gpt_and_50m_summary.json)：

| 配置维度 | 精确配置值 | 备注与工程含义 |
| :--- | :--- | :--- |
| 配置文件 / Run ID | [`d12-10b.json`](../../../archived/configs/d12-10b.json) / `` `d12-10b-20261013-013650` `` | 单遍 `epoch = 0` 完整走完 |
| 骨干规模 (`depth / n_embd / n_head / head_dim`) | `12 / 768 / 6 / 128` (`n_head_kv = 6`) | 唯一参数 `135,266,304`（非 `wte` `110,100,480`） |
| 上下文长度 / 词表 | `sequence_len = 2048` / `bpe-32k` (`V = 32,768`) | `bpe-32768-3f9f0162`，`4.67 B/tok` |
| 语料路径（本地 `.gitignore`） | `` `data/derived/skypile-zh-subset44-bpe-32768-3f9f0162` `` | 44 集 SkyPile 中文新闻，`10.34B` tok，`val_fraction = 0.005` |
| 总训练预算 / 总步数 | `total_tokens = 10,000,007,168` / `num_steps = 305,176` | 过训比 `90.8 tok / non-wte param` |
| 批大小与微批拆分 | `batch_tokens = 32,768` / `micro = 2 × accum = 8` | 每步 16 行 × 2048 tok，BF16 + 分块 CE |
| 优化器与学习率调度 | `AdamW`（3 组），`lr = 0.002 -> 0.0001` (`final_lr_frac = 0.05`) | `warmup = 1,000` 步，`warmdown_ratio = 0.5`（第 `152,588` 步开始线性退火） |
| 正则化与随机种子 | `weight_decay = 0.1`（仅 `matrix` 组），`grad_clip = 1.0`，`seed = 0` | `embed` 与 `scalar` 组 `wd = 0.0` |
| 周期监控与断点策略 | `log_every = 100`，`eval_every = 500` (`4` 批)，`save_every = 2,000` | 全程产出 `623` 次 eval、`164` 份检查点（清理后保留终版 `step_305176.pt`） |

---

## 4. 任务协议与工程口径

1. **百小时跨重启连续性审计**：整个 `10B` 长训在单张 `RTX 4060 Ti 8GB`（`torch 2.14.1+cu130`）上横跨 43 天运行。冻结证据 [`legacy_gpt_and_50m_summary.json`](../../evidence/legacy-gpt-and-50m/legacy_gpt_and_50m_summary.json) 精确记录了全程事件台账：原始 `step` 事件 `311,682` 条、去重唯一步数 `305,176` 步（重做 `6,506` 步，对应因中途中断/重启从最近整 `2,000` 步检查点恢复所重跑的区段）、`18` 次 `resume` 事件、`14` 次 `exit` 事件（12 次用户主动 `stopped`、1 次 `error`、终局 1 次 `done`）。唯一步耗时累计 **`571,332.52 s`（`158.7035 h`）**，含重做步实跑 **`586,002.37 s`（`162.7784 h`）**；按唯一步总耗时计有效平均吞吐 **`17,503 tok/s`**，按单步日志计均值 `18,821.8 tok/s`、中位 `18,974.2 tok/s`、峰值 `24,346.8 tok/s`。
2. **评估口径分界线（`step 242,000` 前后）**：`step 500` 至 `step 241,500` 期间运行于 `v0.19.1` 之前，`do_eval` 按 `4 × micro(2) = 8` 行（`16,384` tokens）评估；自 `2026-11-02`（`step 242,000` 手动复测及之后）切换为固定 `EVAL_BATCH_ROWS = 8`（`4 × 8 = 32` 行 = `65,536` tokens）。下表在呈现完整曲线时严格标注此分界点，避免误将跨口径跳变解读为训练发散。
3. **跨分片无偏复核协议**：为拆解末段 `val_bpb` 骤降的真实成因，对 `step_242000`、`step_278000` 与 `step_305176` 三份检查点在四个固定切面上做零随机离线复核：① `val_official`（`32` 行 = `65,536` tokens，切自 `2020-45_zh_head_0003`）；② `val_wide`（`20` 批 × `8` 行 = `327,680` tokens）；③ `zh_head_2020_40`（高质量头部域独立分片）；④ `zh_middle_2020_40`（中腰部域独立分片）。
4. **终盘清理与证据冻结**：完训验收后（`2026-11-29`），裁剪了 4 个正式 run 共 `175` 个中间检查点（释放 `275.77 GB` 磁盘），仅留存终版 `` `runs/d12-10b-20261013-013650/checkpoints/step_305176.pt` `` 与 `53.96 MB` 原始 `` `metrics.jsonl` ``，并将全部可追溯里程碑与原始文件 SHA-256 冻结至 `docs/evidence/legacy-gpt-and-50m/`。

---

## 5. 核心实测结果、跨分片审计与诚实容量边界

### 5.1 全程 305,176 步 `val_bpb` 演进里程碑

以下全部数值直读自 [`legacy_gpt_and_50m_summary.json`](../../evidence/legacy-gpt-and-50m/legacy_gpt_and_50m_summary.json)：

| 训练步数 `step` | 已训 tokens | 评估口径 | `val_bpb` | 阶段特征与关键事件 |
| :---: | :---: | :--- | :---: | :--- |
| `500` | `16.4M` | 旧 8 行 (`16.4k` tok) | `1.984191` | 预热前半程快速降损 |
| `1,000` | `32.8M` | 旧 8 行 (`16.4k` tok) | `1.652192` | 线性预热结束，进入峰值平台 `lr = 0.002` |
| `5,000` | `163.8M` | 旧 8 行 (`16.4k` tok) | `1.292639` | 高速语法与词频吸收期 |
| `10,000` | `327.7M` | 旧 8 行 (`16.4k` tok) | `1.238009` | 超过 `d12-200m`（`1.1927` 含退火）平台中段 |
| `25,000` | `819.2M` | 旧 8 行 (`16.4k` tok) | `1.184379` | 平台期平缓收敛 |
| `50,000` | `1.64B` | 旧 8 行 (`16.4k` tok) | `1.181418` | 平台期高学习率波动（`zh_middle` 分片域） |
| `100,000` | `3.28B` | 旧 8 行 (`16.4k` tok) | `1.166750` | 平台期后半段缓慢爬坡 |
| `150,000` | `4.92B` | 旧 8 行 (`16.4k` tok) | `1.156301` | 接近线性退火起点（`step 152,588`） |
| `200,000` | `6.55B` | 旧 8 行 (`16.4k` tok) | `1.142166` | 退火初段，仍处旧 8 行偏低口径 |
| `242,000` (`manual`) | `7.93B` | **新 32 行 (`65.5k` tok)** | `1.176423` | **`v0.19.1` 切换 `EVAL_BATCH_ROWS=8`**（同 ckpt 旧 8 行 = `1.0981`，揭示 `-0.08` 系统偏差） |
| `250,000` | `8.19B` | 新 32 行 (`65.5k` tok) | `1.160508` | 新口径下线性退火平稳下行 |
| `278,000` | `9.11B` | 新 32 行 (`65.5k` tok) | `1.123589` | `step 278,583` 起数据流自 `zh_middle` 切回 `zh_head` |
| `290,000` | `9.50B` | 新 32 行 (`65.5k` tok) | `1.015485` | 退火与 `zh_head` 域对齐双重叠加急速下降 |
| `300,000` | `9.83B` | 新 32 行 (`65.5k` tok) | `1.002200` | 逼近 `1.00 bpb` 关口 |
| `305,000` | `9.99B` | 新 32 行 (`65.5k` tok) | **`0.983877`** | 全程最低周期验证点 |
| **`305,176` (`manual`)** | **`10.00B`** | **新 32 行 (`65.5k` tok)** | **`0.984317`** | 终步训练损 `2.682079`、`lr = 0.0001`，`src.sample --eval` 复测完全一致 |

### 5.2 诚实审计一：评估口径偏置与跨分片域漂移拆解（反虚高标杆案例）

如果仅看终态仪表盘数字 `val_bpb = 0.9843`，极易误以为最后 2.7 万步退火凭空创造了 `-0.14 bpb` 的奇迹。以下两项定量审计彻底剥离了表观假象：

1. **评估窗口口径偏置（`step_242000` 同检查点三口径实测）**：旧 8 行口径（`16,384` tokens）测得 `1.0981`，切换至新 32 行标准口径（`65,536` tokens）立刻抬升至 **`1.1764`**，而独立 20 批（`82K` tokens）复测为 `1.1816`（与 32 行仅差 `0.005`，落于噪声范围内）。这证实验证流开头 `16K` 片段难度系统性低于整体约 `10%`，历史 8 行 `val_bpb` 系统性偏低约 **`0.08 bpb`**，跨口径严禁直接比较。
2. **跨分片无偏 bpb 复核（拆解 `278k -> 305k` 真实退火 vs 分片域对齐）**：

| 检查点步数 | `val_official` (`65.5k` tok, `zh_head`) | `val_wide` (`327.7k` tok, `zh_head`) | `zh_head_2020_40`（独立头部域） | `zh_middle_2020_40`（独立腰部域） |
| :---: | :---: | :---: | :---: | :---: |
| `step_242000` | `1.1764` | `1.1946` | `1.1311` | `1.1123` |
| `step_278000` | `1.1236` | `1.1495` | `1.0848` | `1.0782` |
| **`step_305176`** | **`0.9843`** | **`1.0050`** | **`0.9556`** | **`1.0484`** |
| `278k -> 305k` 净变 | `-0.1393` | `-0.1445` | `-0.1292` | **`-0.0298`** |

数据铁证清晰指出因果机制：44 集 SkyPile 分片按目录顺序排列，训练流在 `step 278,583` 恰好从质量相对偏散的 `2020-40_zh_middle` 切回高质量头部新闻分片 `2020-45_zh_head`，而尾部切出的验证集同样来自 `2020-45_zh_head_0003`！因此，在 `278k -> 305k` 期间，不共享末段分片的 `zh_middle_2020_40` 真实降幅仅为 **`-0.0298 bpb`**（代表纯粹的 LR 退火与模型泛化增益），而 `zh_head` 与 `val_official / val_wide` 额外多出的 **`-0.10 ~ -0.11 bpb`** 降幅实为“末段顺序分片退火 + 训练/验证域对齐”的混合效应。这一教训直接奠定了 Stage 02 [`prepare_50m_mix.py`](../../../scripts/prepare_50m_mix.py) 彻底废除分片顺序大块写、改用 256 槽蓄水池文档级实时缺口交错与五道 `mix_manifest.json` 门禁的工程铁律。

### 5.3 诚实审计二：复制倾向探针、解码约束扫值与 `135M` 容量墙

对终版检查点 `step_305176.pt` 执行 `probe_copy_tendency.py` 与多提示词采样扫值（`T = 0.8, top_k = 50`，3 组提示词 × 3 颗种子，每条 `80` tokens），暴露出 135M 稠密模型即便在 `90.8 tok/param` 充分过训下仍无法消除的内生复读倾向与知识容量墙：

| 诊断维度 / 解码组合（`penalty / ngram`） | 实测指标 | 工程诊断与对照结论 |
| :--- | :--- | :--- |
| 复制探针 `step_305176`（终版 `10B`） | `mean loss = 2.7274`，`mean P(重复上一 token) = 1.18%` (`0.0118`)，`P > 0.5` 占比 `1.12%`，`loss p50/p90/p99 = 1.339 / 7.531 / 12.341` | 较 `200M / 242k`（`1.2%–1.35%`）仅微降，仍为真实语料相邻重复率基线（`0.13%`）的 **`~9 倍`**，证实强复制倾向不会随单纯加大数据量自然消退 |
| 贪婪解码（`greedy`, 无约束） | 最长连续重复片段直接撞上限 **`23`** | 立即锁死在局部循环无法脱困 |
| 采样基线（`1.00 / 0`，无约束） | `distinct-2 = 0.845`（长提示词降至 `0.751`），最长重复片段 **`11`** | 终版长续写仍陷入「`0000000，0000000`」「`华纳兄弟影业、美国华纳兄弟影业`」式数字/短语循环 |
| 仅重复惩罚（`1.15 / 0` vs `1.30 / 0`） | `distinct-2`: `0.959` / `0.977` | 显著缓解单字连发，但高惩罚易过度压制合理功能词 |
| **默认双约束（`1.15 / 3`，正式锁版）** | **`distinct-2 = 0.975`**，最长重复片段 **`11 -> 2`**（`1.20 / 3` 为 `0.982 / 2`） | 在 4 组终版提示词下彻底消除逐字重复（如 `step_242000` 无约束「首都是韩国的韩国男性…喝喝绿茶…」恢复流畅句法），兼顾保守不伤正常表达 |

**诚实能力上限边界**：解码约束仅能根治表层的“逐字 / 逐 $n$-gram 重复”，无法突破模型内部表征的容量天花板——在真实提示词「中国的首都是」续写中，模型虽然句法连贯且不再复读，但仍会产生同构句式的语义打转与明显事实幻觉（如回答「首都是海王」）。这从第一性原理上确立了两个结论：① `135M` 稠密参数 + 单一中文新闻域已接近该规模与分布的实用上限；② 仅靠堆叠单向静态层深度与盲目拉长单域训练步数，性价比远不如转向具备参数复用潜深、稀疏专家容量与多域均衡语料的 `Loop-Omni` 架构路线。

---

## 6. 精确复现命令与冻结证据映射

### 6.1 复现与离线复核命令（Windows PowerShell 5.1）

```powershell
# 1. 启动 d12-10b 完整 10B 预训练（支持任意步边界停止后以 --resume 断点续训）
F:\model-training\.venv\Scripts\python.exe -m src.train --config archived/configs/d12-10b.json

# 2. 对终版检查点执行标准 32 行口径（EVAL_BATCH_ROWS=8）评估与带默认约束采样
F:\model-training\.venv\Scripts\python.exe -m src.sample --run-dir runs/d12-10b-20261013-013650 --eval

# 3. 对比无约束基线与默认解码约束（1.15 / 3）续写质量
F:\model-training\.venv\Scripts\python.exe -m src.generate --run-dir runs/d12-10b-20261013-013650 --prompt "中国的首都是" --max-new-tokens 80 --temperature 0.8 --top-k 50 --repetition-penalty 1.0 --no-repeat-ngram-size 0
F:\model-training\.venv\Scripts\python.exe -m src.generate --run-dir runs/d12-10b-20261013-013650 --prompt "中国的首都是" --max-new-tokens 80 --temperature 0.8 --top-k 50 --repetition-penalty 1.15 --no-repeat-ngram-size 3

# 4. 核验评估口径解耦与解码约束回归测试及冻结证据 SHA-256
F:\model-training\.venv\Scripts\python.exe -m pytest test/test_evaluate.py test/test_dataloader.py test/test_train_resume.py
Get-FileHash docs/evidence/legacy-gpt-and-50m/legacy_gpt_and_50m_summary.json -Algorithm SHA256
```

### 6.2 冻结证据与本地运行产物映射

| 归档 / 源产物 | 路径与访问方式 | 精确字节数与 SHA-256 校验 |
| :--- | :--- | :--- |
| 冻结证据汇总 JSON（Git 字节锁） | [`legacy_gpt_and_50m_summary.json`](../../evidence/legacy-gpt-and-50m/legacy_gpt_and_50m_summary.json)（清单见 [`README.md`](../../evidence/legacy-gpt-and-50m/README.md)） | `30,532 B` · `c75c320ce60346fca1dcccd2af21e3c7a9fffc8dda619f2e4feb78ffa5bf1f19` |
| `d12-10b` 源 `metrics.jsonl`（本地 `.gitignore`） | `` `runs/d12-10b-20261013-013650/metrics.jsonl` `` | `53,962,158 B` · `b1c76d8e521cf6b4480157fbf5a913de68141590a111d5e51369218f7e86cd17` |
| `d12-10b` 终版检查点与手工采样（本地 `.gitignore`） | `` `runs/d12-10b-20261013-013650/checkpoints/step_305176.pt` `` · `` `runs/d12-10b-20261013-013650/samples/step_305176_manual.txt` `` | 终版单点归档（其余 163 份中间检查点已于 `2026-11-29` 裁剪） |
