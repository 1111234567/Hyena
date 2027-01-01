# 全仓统一评测协议、探针数学口径与反夸大审计标准（`benchmark-standard-v1`）

> **标准定位**：本文件为 `F:\model-training` 全仓冻结的 **L4 统一评测协议与反夸大审计规范**（对标 `F:\agi\docs\benchmark-standard-v1.md`）。自本规范起，所有模型代际（基线 `GPT`、`Loop-Omni v0.1–v0.4.0` 与 `v0.5.0+`）、架构消融、内核加速与睡眠巩固实验，均须严格按本标准定义的统一数据切分、公式口径、硬件准入门禁与反夸大披露准则执行，并优先直接调用 [`src/loop_omni/probes/`](../src/loop_omni/probes/__init__.py) 全部 8 个实装探针模块以杜绝口径漂移。
> - **唯一纯净设计主文档**：[design.md](design.md) · **权威术语与符号字典**：[terms-and-symbols.md](terms-and-symbols.md) · **文献核验边界**：[reference.md](reference.md) · **`v0.5.0` 蓝图与 GO/KILL 门槛**：[roadmap-v0.5.0-and-rl.md](roadmap-v0.5.0-and-rl.md)
> - **冻结证据归档索引**：[evidence/README.md](evidence/README.md) · **Stage-0 预检与内核门禁**：[`preflight.py`](../src/loop_omni/engine/preflight.py) · [`kernels/__init__.py`](../src/loop_omni/kernels/__init__.py) · [`ablation.py`](../src/loop_omni/engine/ablation.py)

---

## 一、全仓 8 模块统一探针体系与 Stage-0 公平准入门禁

### 1.1 `src/loop_omni/probes/` 全部 8 个真实探针模块与 15 项注册探针

全仓所有评测指标统一收敛在 [`src/loop_omni/probes/`](../src/loop_omni/probes/__init__.py) 之下（顶层严格零 `torch` 提前导入，经 `PROBE_REGISTRY` 与 `run_probe_suite` 按需惰性加载并利用 [`call_with_supported_kwargs`](../src/loop_omni/spec.py) 安全透传参数），消融脚本如 [`scripts/run_v040_cloud_ablation.py`](../scripts/run_v040_cloud_ablation.py) 不得再复制私有评测逻辑：

| 序号 | 探针模块源码（8/8 全覆盖） | 注册探针名（`PROBE_REGISTRY`） | 核心考察维度与主要协议节次 |
| :---: | :--- | :--- | :--- |
| 1 | [`probes/__init__.py`](../src/loop_omni/probes/__init__.py) | `PROBE_REGISTRY` / `run_probe_suite` | 统一惰性注册表、能力兼容校验（`validate_compatibility`）与多探针编排入口 |
| 2 | [`probes/val_bpb.py`](../src/loop_omni/probes/val_bpb.py) | `val_bpb`, `rare_val_bpb`, `mm_bpb` | 字节归一化 `val_bpb`、`val_bpb_full / body` 公平切分、长尾 `rare_val_bpb`、多模态 `val_bpb_mm` 与固定解码约束采样（§二） |
| 3 | [`probes/longbook.py`](../src/loop_omni/probes/longbook.py) | `long_books`, `longbook_carry` | 未见 `4k/16k/32k/64k` 单通 6 桶长书评测与 `reset_state` vs `kda_carry_state` 跨段增益（§三） |
| 4 | [`probes/memory_l2.py`](../src/loop_omni/probes/memory_l2.py) | `l2_diagnostics`, `kda_profile` | `L2 GaussMax / AABB` `recall@4/8`、`tightness_gap`、`active_heads`、`aps` 与 `KDA+` 半衰期分位数画像（§四） |
| 5 | [`probes/pareto_and_mm.py`](../src/loop_omni/probes/pareto_and_mm.py) | `pareto_4d`, `mm_r0` | 四维正交硬件预算单调性扫描、分模态 `R=0` 跳核率、`V/A→Text` 边界活跃率与 `v0.5.0` 动态 $K/M$ 分布（§五） |
| 6 | [`probes/copy_niah.py`](../src/loop_omni/probes/copy_niah.py) | `copy`, `niah_2hop`, `niah_1hop` | 严格 4 相位均衡复制（`copy_real32 / gap24 / gap120`）与防近窗作弊 3-shot `2-hop NIAH (A→B→C)`（§六） |
| 7 | [`probes/health.py`](../src/loop_omni/probes/health.py) | `health` | `HealthVerdict` 四级状态判定、DDP 全局精确 token 加权归约与 Tier-3 `HealthAbortError` 自动熔断（§八） |
| 8 | [`probes/b1_bench.py`](../src/loop_omni/probes/b1_bench.py) | `b1_bench`, `idle_speed` | `batch = 1` 流式 `TTFT / tok/s / VRAM / MB/tok` 物理带宽实测与空载步速基准 `t_eq_200m`（§八） |

### 1.2 开训前 Stage-0 硬件准入门禁、NVRTC `0 B` Spill 与受控公平约束

任何进入正式对比或云端烧卡的实验臂，开跑前必须无条件满足以下四条硬准入门禁：

1. **NVRTC 全核 `0 B` local spill 与原生 `.cubin` 门禁**：经 [`kernels/__init__.py`](../src/loop_omni/kernels/__init__.py) 提供的 `probe_all_kernels(head_dim=64)`（在线 GPU `cuFuncGetAttribute`）或 `compile_all_offline(arch="sm_89"|"sm_120")`（纯 CPU ELF64 解析）与 `assert_zero_spill()` 强制核验全部 5 个现役 NVRTC 模块（`fused_ops`, `kda_plus`, `slot_mha`, `moe`, `pkm`，`sm_89` 共 `260` 核函数变体）均满足 `bin_kind == "cubin"` 且 **`local_spill_bytes == 0`**；严禁带着局部内存溢出或静默降级 PTX/Eager 的内核报告吞吐数据。
2. **Stage-0 六项自动预检（[`engine/preflight.py`](../src/loop_omni/engine/preflight.py)）**：统一执行 `gate_param_ledger`（参数去重总账 + 有限性 + `OptimPolicy` 6 组 100% 覆盖）、`gate_zero_spill`、`gate_causal_zero_leak`（随机扰动 $t \ge t_{\text{cut}}$ 全部未来词断言前缀 logits 零漂移，叠加 `v0.4.0` `raw_mqa_micro_attn_v4` `G` vs `G=1` 对抗检查）、`gate_one_step_fwd_bwd`（1 步前反向全有限且不污染权重）、`gate_streaming_b1_parity`（`batch = 1` `prefill + step_decode` 与全序列前向等价）以及 `ModelSpec.preflight_gates_fn` 架构专属门禁。
3. **等清醒参数、等评估窗与架构中立先验铁律**：
   - 验证集每次评估固定按 `EVAL_BATCH_ROWS = 8` 行装载（总量 `eval_batches × 8 × sequence_len`），**严禁随训练 `micro_batch_size` 变化**，保证历史与跨显存档位 `val_bpb` 严格可比；
   - 有/无睡眠双翼的架构横向对比时，必须**严格对齐清醒可训参数量**（例如 `v0.5.0` 50M 四臂统一对齐 `Arm 0` 清醒可训参 `46,735,119 ± 0.25%`，而非含冻结睡眠翼的 `49,694,237`），杜绝隐性白嫖容量；
   - 跨架构对照时必须只开启架构中立的初始化先验（如作用于共享词表的 `A0_stat`），关闭绑定特定层拓扑的先验（如绑定 `coda[-1]` KDA+ 与 `L3 SlotMHA` 的 `A0_copy`）。
4. **语料五道门禁与零验证泄漏**：所有混合预训练/多模态/长书语料必须带 `mix_manifest.json`（或 `manifest.json`）并通过五道门禁（`gate_passed == true`，详见冻结证据 [`corpus-manifests-v040/README.md`](evidence/corpus-manifests-v040/README.md)）：全局域偏差 $\le \pm 1.5\%$、验证集偏差 $\le \pm 2.5\%$、评估窗偏差 $\le \pm 4.0\%$ 且无任何域低于 $0.5\times$ 目标占比、32k 窗均匀度 $\ge 95\%$ 且 `max_single_doc_tokens <= max_chunk_tokens`、长书包严守书级去重与 `95/5` 零重叠切分。

---

## 二、核心语言建模口径：`val_bpb`、`val_bpb_body/full`、`rare_val_bpb` 与 `val_bpb_mm`

所有跨分词器（`byte`、`bpe-32k`、`SuperBPE-64k`）与跨架构的语言建模主终点统一采用 **UTF-8 字节归一化每字节比特数 `val_bpb`**（源码 [`val_bpb.py`](../src/loop_omni/probes/val_bpb.py)），不再以依赖词表粒度的 token 级困惑度 `PPL` 作为跨配置主判据。设验证集全批次有效目标位置集合为 $\mathcal{V}_{\text{full}} = \{(b, t) \mid 0 \le y_{b,t} < V\}$，单位置交叉熵损失为 $\ell_{b,t} = -\ln p_\theta(y_{b,t} \mid x_{b, \le t})$（单位 nats），词元 $y_{b,t}$ 的精确 UTF-8 字节长度为 $B(y_{b,t}) \in \mathbb{Z}_{\ge 0}$（特殊控制词与占位符按 `0` 字节计），则全集 `val_bpb_full`、剔除前缀冷启的公平正文 `val_bpb_body`、长尾稀有词 `rare_val_bpb` 与多模态验证 `val_bpb_mm` 严格定义为：

$$
\operatorname{BPB}(\mathcal{M}) = \frac{\sum_{(b, t) \in \mathcal{M}} \ell_{b, t}}{\ln 2 \cdot \sum_{(b, t) \in \mathcal{M}} B(y_{b, t})}, \qquad \mathcal{V}_{\text{body}}(t_0) = \bigl\{(b, t) \in \mathcal{V}_{\text{full}} \;\big|\; t \ge t_0\bigr\}
$$

$$
\mathcal{V}_{\text{rare}} = \bigl\{(b, t) \in \mathcal{V}_{\text{body}}(t_0) \;\big|\; \mathbf{1}_{\text{rare}}(y_{b, t}) = 1\bigr\}, \qquad \mathcal{V}_{\text{mm}} = \bigl\{(b, t) \;\big|\; 0 \le y_{b, t} < V \land y_{b, t} \neq -100\bigr\}
$$

逐项说明上述两式中的每一个变量与运算：第一式中，$\mathcal{M}$ 表示任意被评估的目标位置集合，分子在 FP64 累加器中对全部入选位置的逐词交叉熵 $\ell_{b,t}$（当模型具备 `ce_chunk_size` 时直接走零物化融合 CE 快路径，将每批标量均损乘以有效词数 $n_{\text{valid}}$ 等价还原总 nats；否则逐行前向免爆显存）求和，分母将对应目标词元的精确 UTF-8 字节长度 $B(y_{b,t})$ 累加并乘以换底常数 $\ln 2$，将自然对数信息量无损换算为以 `2` 为底的比特/字节比值；因为分子与分母同除以整篇原始文本的总字节数，该指标天然对词表大小与分词合并策略严格不变。`body_start_idx` 参数 $t_0$（默认 $t_0 = 4$）切分出正文集合 $\mathcal{V}_{\text{body}}(t_0)$：在对比 `v0.4.0` 逐词流与 `v0.5.0` 块打包/动态分块范式时，前 `0..3` 个冷启前缀位置可能受首块边界或不同前缀策略影响，因此 [`evaluate_bpb_split`](../src/loop_omni/probes/val_bpb.py) 强制在**完全同一组验证批次与同一有效掩码**上同时输出 `val_bpb_body`（主公平判据）与 `val_bpb_full`，杜绝靠少算或跳过边界高熵词虚赢。第二式中，长尾掩码 $\mathbf{1}_{\text{rare}}(v)$ 由 [`_build_rare_token_mask`](../src/loop_omni/probes/val_bpb.py) 按确定性优先级生成（显式 `rare_mask` > 训练集词频分位数 `token_freqs <= Q_{0.20}` > 显式 `rare_id_min` > 默认 BPE 合并 rank 尾部 `id >= round(0.80 * V)`，若该批次无命中则回退经验频率尾部），专门检验 `v0.5.0` 动态容量是否真正向高熵长尾实体/专业词倾斜；而多模态集合 $\mathcal{V}_{\text{mm}}$ 严格屏蔽所有视觉/音频输入占位槽（`targets == -100`）与越界 ID，仅对有效文本预测位结算字节加权 `val_bpb_mm`。

---

## 三、超长上下文协议：64k 6 桶未见长书与 `longbook_carry` 跨段增益

短窗 `4k` 验证集无法区分“短程语言建模”与“长程情景记忆利用”，因此全仓在 [`longbook.py`](../src/loop_omni/probes/longbook.py) 固化两套互补的未见长书协议（语料严格取自整本去重、书级 `95/5` 零泄漏切分的 `split = "val"` 长书包，详见 [`v040_sleep_books_manifest.json`](evidence/corpus-manifests-v040/v040_sleep_books_manifest.json)）：

1. **单通 `4k / 16k / 32k / 64k` 6 桶分位协议（`evaluate_singlepass_long_books`）**：对抽样得到的未见整本长书（默认 `n_books = 4`, `seed = 20260410`）执行单遍不断窗前向（`doc_id ≡ 0`, 仅 `t = 0` 置 `reset_mask = True`），通过挂载 `norm_f` forward hook 并以 `chunk_size = 512` 逐块投影 `lm_head` 实现单卡零 OOM 评测；逐位损失按标准 6 桶区间 $\mathcal{B}_j \in \{[0, 1\text{k}), [1\text{k}, 4\text{k}), [4\text{k}, 8\text{k}), [8\text{k}, 16\text{k}), [16\text{k}, 32\text{k}), [32\text{k}, 64\text{k})\}$（`CANONICAL_LONG_BUCKETS`）分别结算字节加权 `bpb`，同时采集单通全长门控与记忆均值遥测。
2. **跨段 `kda_carry_state` 续传对照增益（`evaluate_longbook_carry`）**：将每本长度 $\ge n_{\text{seg}} L_{\text{seg}}$（默认 `seg_len = 1024, n_segments = 4`）的未见长书切成 $n_{\text{seg}}$ 个首尾无缝衔接的连续段落，分别跑 **Arm A（每段独立清态 `reset_state`）** 与 **Arm B（段 0 重置、段 $1 \dots n_{\text{seg}}-1$ 透传上段 `kda_carry_state`）**。

记第 $j$ 个长书距离桶内跨全部评测书的逐位损失与字节集为 $\mathcal{B}_j$，记第 $s \in \{0, \dots, n_{\text{seg}}-1\}$ 连续段落的清态/续传总损失与字节数为 $(L_s^{\text{rst}}, B_s^{\text{rst}})$ 与 $(L_s^{\text{cry}}, B_s^{\text{cry}})$，则远距长程净降与跨段续传增益严格定义为：

$$
\operatorname{BPB}_{\text{bucket}}(\mathcal{B}_j) = \frac{\sum_{(k, t) \in \mathcal{B}_j} \ell_{k, t}}{\ln 2 \cdot \sum_{(k, t) \in \mathcal{B}_j} B(y_{k, t})}, \qquad \Delta_{\text{long}} = \operatorname{BPB}_{\text{bucket}}\bigl([32\text{k}, 64\text{k})\bigr) - \operatorname{BPB}_{\text{bucket}}\bigl([0, 1\text{k})\bigr)
$$

$$
\operatorname{BPB}_{\text{rst}} = \frac{\sum_{s=s_0}^{n_{\text{seg}}-1} L_s^{\text{rst}}}{\ln 2 \cdot \sum_{s=s_0}^{n_{\text{seg}}-1} B_s^{\text{rst}}}, \qquad \operatorname{BPB}_{\text{cry}} = \frac{\sum_{s=s_0}^{n_{\text{seg}}-1} L_s^{\text{cry}}}{\ln 2 \cdot \sum_{s=s_0}^{n_{\text{seg}}-1} B_s^{\text{cry}}}, \qquad \operatorname{longbook\_carry\_gain} = \operatorname{BPB}_{\text{rst}} - \operatorname{BPB}_{\text{cry}}
$$

逐项说明上述两式中的每一个变量与运算：第一式中，$\operatorname{BPB}_{\text{bucket}}(\mathcal{B}_j)$ 分别报告从近距首千词 `[0, 1k)` 到超远距 `[32k, 64k)` 六个尺度上的字节加权预测效率；长程净降 $\Delta_{\text{long}}$ 取最远桶与最近桶之差（负值越大表明模型越能有效利用前 32k–64k 长程上下文降低后文不确定性，而近距 `[0, 1k)` 则独立锚定纯短程语言能力，防止以牺牲短程换取虚假差值）。第二式中，起始段索引默认取 $s_0 = 1$（`skip_first_segment = True`），因为第 $0$ 段在 `reset` 与 `carry` 两条臂下均无前文状态、理论差值恒为 `0`，剔除首段后可纯净衡量真实跨段状态续传的贡献；`longbook_carry_gain` 定义为清态 `bpb` 减去续传 `bpb`，正值定量证明模型跨微批保留的 `KDA+` 隐态确实携带了可被后段有效读出的跨章语义而非噪声累积。

---

## 四、记忆检索与遗忘画像：`L2 GaussMax recall@4/8`、`tightness_gap` 与 `KDA+` 半衰期

单靠端到端 `val_bpb` 无法揭露底层记忆路由的结构性病灶（例如 `v0.4.0` 前 6 臂审计中 `fixed_l2` 虽有亮眼 64k `bpb`，底层却暗藏 `1/8` 死头塌缩与 `75.44` 巨大 AABB 松弛）。因此全仓在 [`memory_l2.py`](../src/loop_omni/probes/memory_l2.py) 强制配套两项白盒记忆诊断探针：

1. **`L2` 章页检索诊断（`evaluate_l2_diagnostics`）**：在至多 `max_books = 4` 本、每本 `L = min(8192, len)` 的未见长书上运行 `Prelude` 与 `L3 SlotMHA` 预压缩池，于后半段 $[L/2, L-1]$ 均匀抽取至多 `256` 个查询位 $q_{\text{pos}}$。对每个满足闭合页数 $n_p \ge 2$ 的活跃头 $h$，先计算模型实际选页分数 $s_{\text{pred}}(q, p)$（`GaussMax` 或兼容旧快照的 `AABB`），再暴力穷举每张页 $p$ 内部全部闭合 L1 细槽 $s \in \mathcal{S}_p$ 求真实最大内积 $s_{\text{true}}(q, p) = \max_{s \in \mathcal{S}_p} \mathbf{q}_h^\top \bar{\mathbf{k}}_{s,h}^{(1)}$；同时严格施加因果闭合掩码 $\mathcal{C}_q = \{p \mid \text{page\_close\_pos}[p] < q_{\text{pos}}\}$（仅评估满足 $|\mathcal{C}_q| \ge 2$ 的有效查询集 $\mathcal{Q}_{\text{val}}$）。
2. **`KDA+` 遗忘半衰期画像（`evaluate_kda_profile`）**：自动遍历模型内全部具备 `(a_log, a_bias)` 的 `KDA+` 层，在零输入基线下计算逐头逐通道精确衰减率与遗忘半衰期分位数（`min / p10 / p25 / p50 / p75 / p90 / max`）及写门基线 $\beta_0 = \sigma(b_\beta)$。

两项白盒探针的核心统计量严格定义为：

$$
p^*(q) = \operatorname{argmax}_{p \in \mathcal{C}_q}\, s_{\text{true}}(q, p), \qquad \operatorname{recall@}K = \frac{1}{|\mathcal{Q}_{\text{val}}|}\sum_{q \in \mathcal{Q}_{\text{val}}} \mathbb{I}\!\Bigl[p^*(q) \in \operatorname{TopK}_{K}\!\bigl(s_{\text{pred}}(q, \cdot)\bigr)\Bigr] \qquad (K \in \{4, 8\})
$$

$$
\operatorname{tightness\_gap} = \frac{1}{\sum_q |\mathcal{C}_q|}\sum_{q \in \mathcal{Q}_{\text{val}}}\sum_{p \in \mathcal{C}_q} \begin{cases} \bigl|s_{\text{GM}}(q, p) - s_{\text{true}}(q, p)\bigr|, & \text{GaussMax（双侧绝对近似误差）} \\ \max\!\bigl(0,\; s_{\text{AABB}}(q, p) - s_{\text{true}}(q, p)\bigr), & \text{历史 AABB（非负上界松弛量）} \end{cases}
$$

$$
\lambda_{h,i} = \exp\!\bigl(\operatorname{clamp}(a_{\log,h}, -20, 20)\bigr)\cdot \operatorname{softplus}(a_{\text{bias},h,i}), \qquad t_{1/2, h, i} = \frac{\ln 2}{\max(\lambda_{h,i},\, 10^{-8})}, \qquad f_{\text{long}} = \frac{1}{L_{\text{kda}} H d_h}\sum \mathbb{I}\!\bigl[t_{1/2, h, i} \ge 64\bigr]
$$

逐项说明上述三式中的每一个变量与运算：第一式中，$p^*(q)$ 是仅在严格早于查询位闭合的历史页集合 $\mathcal{C}_q$ 内以暴力穷举确定的“上帝最优页”，指示函数 $\mathbb{I}[\cdot]$ 检查模型快路预测的 `Top-K` 候选页（$K = 4$ 对应 4k 训期 `l2_top_pages`，$K = 8$ 对应扩容余量）是否命中该最优页；跨全部活跃头与测试书取平均即得 `recall_at_4` 与 `recall_at_8`，同步强制报告 `active_heads`（满额 `8.0 / 8` 防死头塌缩）、`slot_min_head_rate / slot_max_head_rate` 与每页均槽数 `avg_page_slots`（别名 `aps`）。第二式明确区分两代选页器的 `tightness_gap` 语义：旧版 64D AABB 是松弛上界，故量测非负虚胖余量 $\max(0, s_{\text{AABB}} - s_{\text{true}})$；新版 `GaussMax` 是高维极值点估计而非硬上界，故严格量测双侧绝对逼近误差 $|s_{\text{GM}} - s_{\text{true}}|$（`v0.4.0` 封板终版将其由旧 AABB 的 `75.44` 压降至全系列最低 **`4.253`**）。第三式中，$\lambda_{h,i}$ 为正版 Kimi Linear `KDA+` 零输入每步遗忘对数率，取 $\ln 2 / \lambda_{h,i}$ 即为记忆幅值衰减至一半所需的精确词元步数 $t_{1/2, h, i}$；长记忆通道占比 $f_{\text{long}}$（阈值默认 `64` 词）与活跃占比（阈值 `1` 词）直接验证衰减门控是否摆脱了旧版 `103` 词半衰期硬顶并跨头自然分化出快/慢多时间尺度。

---

## 五、四维正交 Pareto 扫描、多模态 `R = 0` 跳核与 `v0.5.0` 动态 $K/M$ 协议

本节对应 [`pareto_and_mm.py`](../src/loop_omni/probes/pareto_and_mm.py) 的两套核心评测流程，专门检验硬件预算可控性与跨模态算力真实分工：

1. **四维正交 Pareto 扫描（`evaluate_pareto_4d_sweep`）**：在固定单行验证样本上依次固定其余三轴价格倍率为 `1.0`，单独拨动目标轴 $\beta_a \in \{0.5, 1.0, 2.0\}$（其中热存轴下界受 `PARETO_BETA_HOT_MIN = 0.5` 保护以避开 `0.2` 爆页尖峰），记录对应主资源指标 $M_a(\beta)$（算力轴对应 `depth_mean`、冷存轴对应 `slot_rate`、热存轴对应 `page_rate`、带宽轴对应 `fetch_rate`）与全套副指标。
2. **多模态 `R = 0` 跳核、V/A→Text 边界活跃与动态 $K/M$ 探针（`evaluate_mm_r0_probe`）**：在真实含 `target == -100` 视听占位槽的多模态验证流上，严格按每个批次各模态真实词元数 $n_{b, m}$ 加权聚合三模态（$m \in \{\text{text}, \text{vis}, \text{aud}\}$）的 `R = 0` 跳核率、入核活跃率与循环深度均值，自动识别全部跨模态切换位 $\mathcal{E}_{\text{va}\to\text{txt}} = \{(b, t) \mid t \ge 1 \land \text{mod}_{b,t-1} \in \{1, 2\} \land \text{mod}_{b,t} = 0\}$ 衡量边界唤醒率，并对 `v0.5.0` 模型通过全方差定律（`_MomentAcc`）精确跨批合并动态 $K_b, M_b$ 的均值与标准差。

核心判定与统计公式如下：

$$
\operatorname{Monotonic}_a = \bigwedge_{i=1}^{|\mathcal{B}|-1} \mathbb{I}\!\Bigl[M_a(\beta_i) + 10^{-4} \ge M_a(\beta_{i+1})\Bigr], \qquad \beta_1 < \beta_2 < \dots < \beta_{|\mathcal{B}|}
$$

$$
\operatorname{r0\_frac}_m = \frac{\sum_{b} \sum_{t: \text{mod}_{b,t} = m} \mathbb{I}[R_{b,t} = 0]}{\sum_{b} n_{b, m}}, \qquad \bar{R}_m = \frac{\sum_{b} \sum_{t: \text{mod}_{b,t} = m} R_{b,t}}{\sum_{b} n_{b, m}}, \qquad \rho_{\text{va}\to\text{txt}} = \frac{\sum_{(b,t) \in \mathcal{E}_{\text{va}\to\text{txt}}} \mathbb{I}[R_{b,t} \ge 1]}{|\mathcal{E}_{\text{va}\to\text{txt}}|}
$$

$$
\mu_{\text{tot}} = \frac{\sum_i w_i \mu_i}{\sum_i w_i}, \qquad \sigma_{\text{tot}} = \sqrt{\max\!\left(0,\; \frac{\sum_i w_i (\sigma_i^2 + \mu_i^2)}{\sum_i w_i} - \mu_{\text{tot}}^2\right)}
$$

逐项说明上述三式中的每一个变量与运算：第一式中，四条正交硬件轴均要求随着资源价格 $\beta$ 递增，对应主消耗指标 $M_a(\beta)$ 严格满足单调非增（仅允许 $10^{-4}$ 浮点舍入容差），全 4 轴同时为真记为 `4/4` 严格单调；同时必须检查非目标轴是否出现串扰跳变以及 `loss` 是否维持有限平稳。第二式确保多模态报告完全按 token 数精确加权而非对各批/各卡做粗糙未加权平均：$\operatorname{r0\_frac}_m$ 直接度量该模态真正零进入 Core 的比例，$\bar{R}_m$ 为平均循环圈数，二者配对 $\rho_{\text{va}\to\text{txt}}$ 共同构成了防假跳核的双保险——模型不仅要让纯视听冗余段自发回落 `R = 0` 省算力，还必须在视听转文本的首个边界词瞬间唤醒 Core 从金字塔读取跨模态信息（防止靠彻底关闭多模态通路作弊）。第三式为 `_MomentAcc` 跨批合并动态 $K_b$ / $M_b$ 一阶均值 $\mu_{\text{tot}}$ 与二阶总体标准差 $\sigma_{\text{tot}}$ 的全方差定律闭式公式（权重 $w_i$ 为每批对应模态样本数，兼容逐 token/逐块张量与预汇总 `(mean, std)` 两种上报格式），确保 `v0.5.0` 验收中 `std_k_text >= 1.2` 与 `std_m_text >= 1.0` 的非退化分布门禁精确无偏。

---

## 六、严格 4 相位均衡复制与 3-Shot `2-hop NIAH (A→B→C)` 协议

当架构从 `v0.4.0` 逐词流演进至 `v0.5.0` 块打包/动态分块时，普通复制探针若把目标段固定放在 `pos % 4 == 0` 对齐边界，会对固定 $K = 4$ 块架构产生严重的网格相位红利；同样，若多跳针检索中事实锚点距查询小于 `L0` 局部窗口 $W_{\text{local}}$，模型即可靠近窗直读作弊而完全不经长程记忆与多圈推理。[`copy_niah.py`](../src/loop_omni/probes/copy_niah.py) 以两条构造期硬断言彻底封死上述漏洞：

1. **严格 4 相位均衡复制（`copy_real32` / `copy_gap24` / `copy_gap120`）**：对每项子任务构造 $4 N_{\text{phase}}$ 条序列 `[BOS] + prefix(8 + phase) + span + gap + span`（其中 `phase = idx % 4` 在 $\{0, 1, 2, 3\}$ 精确各占 `25%`），评估第二遍 `span[cue_len:]`（`cue_len = 4`，`copy_real32` 优先截取真实文本 `span_len = 32, gap = 32`；`copy_gap24/120` 为 `span_len = 16, gap = 24/120`）。
2. **3-Shot 上下文 `2-hop NIAH (A→B→C)` 与 `R = 1 → 4` 深度增益扫描**：在默认长度 $T = 1024$ 的序列中将 3 组同格式演示与目标两跳事实 `A* → B*`（`pos_ab ≈ 120`）、`B* → C*`（`pos_bc ≈ 420`）及查询 `A* → ?`（`pos_query ≈ 780`）全部嵌入干草堆，硬断言实体词池与背景干草堆物理零交集且全部三段间距严格大于局部窗口 $W_{\text{local}} = 64$。

核心均衡与防作弊判据及深度增益公式定义如下：

$$
\forall p \in \{0, 1, 2, 3\},\quad \bigl|\{t \in \mathcal{T}_{\text{eval}} \mid t \equiv p \pmod 4\}\bigr| = \frac{|\mathcal{T}_{\text{eval}}|}{4}, \qquad \min\!\bigl(p_{AB},\; p_{BC} - p_{AB},\; p_{Q} - p_{BC}\bigr) > W_{\text{local}}
$$

$$
\Delta_{\text{2hop,NLL}}^{(1\to 4)} = \operatorname{NLL}_{\text{2hop}}(R = 1) - \operatorname{NLL}_{\text{2hop}}(R = 4), \qquad \Delta_{\text{2hop,Top5}}^{(1\to 4)} = \operatorname{Acc@5}_{\text{2hop}}(R = 4) - \operatorname{Acc@5}_{\text{2hop}}(R = 1)
$$

逐项说明上述两式中的每一个变量与运算：第一式左侧为复制探针的 4 相位均衡恒等式——不仅目标段起始位 `start_phase_counts` 在模 4 余数上四等分，全体评估目标位集合 $\mathcal{T}_{\text{eval}}$ 的模 4 分布 `target_phase_counts` 亦精确四等分（由输出布尔键 `phase_balanced` 机器核验），彻底抹平逐词模型与块打包模型之间的相位不公平；右侧为 `2-hop NIAH` 构造期硬断言（不满足直接抛出 `ValueError / AssertionError` 阻断运行），确保模型不可能通过 `L0` 局部窗口偷看 `A*→B*` 或 `B*→C*`，必须先凭一跳检索取回中间桥接实体 `B*`，再凭多圈 Core 循环以 `B*` 为新查询执行第二跳检索命中终态 `C*`。第二式给出 `evaluate_niah_2hop` 在支持 `loop_steps` 模型的 `depth_sweep = (1, 2, 4)` 上计算的深度净收益：$\Delta_{\text{2hop,NLL}}^{(1\to 4)} > 0$ 与 $\Delta_{\text{2hop,Top5}}^{(1\to 4)} > 0$ 直接证明多圈循环正在承担真实的多跳组合推理，而非单跳缓存复读。

---

## 七、Phase 3A 离线睡眠巩固零漏题反事实与跨章评测协议

离线睡眠机制极易陷入“未清空情景记忆导致虚假提分”或“拿全局遗忘换取单题过拟合”的评测陷阱。因此，所有针对 [`nn/sleep.py`](../src/loop_omni/nn/sleep.py) 的睡眠评测（包括冻结证据 [`sleep_prior_result.json`](evidence/v040-efficiency-wave1-wave2/sleep_prior_result.json) 与 [`v0.4.0-phase3a-sleep-teacher-jvp.md`](experiments/04-loop-omni-v0.4.0/v0.4.0-phase3a-sleep-teacher-jvp.md)）强制执行**拔金字塔 + 清 `KDA+` 态的纯持久权重检验协议**：在经历段 1 睡眠巩固并更新 6 组 `>=2D` 权重增量 $\delta$ 之后、评估段 2（或反事实考卷）之前，**必须物理清空全部 `KDA+` 递归态与 `SlotMHA` 三级情景金字塔**，使段 2 与旧域保留测试 100% 依赖合并进权重的持久增量 $\theta = \phi_0 + \delta$。

记巩固前（基座 $\phi_0$）与巩固后（$\phi_0 + \delta$）在未见续篇段 2 上的交叉熵损失为 $\mathcal{L}_{\text{new}}(\phi_0), \mathcal{L}_{\text{new}}(\phi_0 + \delta)$，在独立旧域保留集（不与锚定池重叠）上的损失为 $\mathcal{L}_{\text{old}}(\phi_0), \mathcal{L}_{\text{old}}(\phi_0 + \delta)$，则三项核心净分与权重漂移界定义为：

$$
G_{\text{new}} = \mathcal{L}_{\text{new}}(\phi_0) - \mathcal{L}_{\text{new}}(\phi_0 + \delta), \qquad D_{\text{old}} = \mathcal{L}_{\text{old}}(\phi_0 + \delta) - \mathcal{L}_{\text{old}}(\phi_0), \qquad S_{\text{net}} = G_{\text{new}} - D_{\text{old}}
$$

$$
\operatorname{rel\_norm}(\delta) = \frac{\sqrt{\sum_{W \in \mathcal{G}_6} \|\delta_W\|_F^2}}{\sqrt{\sum_{W \in \mathcal{G}_6} \|\phi_{0, W}\|_F^2}}, \qquad \mathrm{KL}_0 = \frac{1}{BT}\sum_{b,t} \mathrm{KL}\!\bigl(\mathbf{q}_t^{(0)} \,\|\, \mathbf{p}_t^{(0)}\bigr) \equiv 0
$$

逐项说明上述两式中的每一个变量与运算：第一式中，$G_{\text{new}}$（`val_x2_gain_nats`，越大越好）量化睡后清态条件下对新经历跨章续篇或反事实纠错的纯权重记忆增益；$D_{\text{old}}$（`val_old_drift_nats`，越低越好，负值表示旧知识反而略微变好）量化对无关旧域通用语言能力的灾难性遗忘漂移；综合净分 $S_{\text{net}}$（`val_net_score_nats`）以 `1:1` 权重扣除旧域代价，防止靠牺牲通用能力刷高新段记忆（在 [`sleep_prior_result.json`](evidence/v040-efficiency-wave1-wave2/sleep_prior_result.json) 中，该指标直接以 `+0.01886 vs +0.00089 nats` 的 `21.2×` 差距证伪了手工惊奇度先验）。第二式确立两道安全不变量：经过连续 20 晚真实长书睡眠巩固后，6 功能组全局相对范数漂移 $\operatorname{rel\_norm}(\delta)$ 须稳定有界（实测 `1.03%`），杜绝长周期发散；而冷启动第 0 步因 $W_{\text{teach}} \equiv \mathbf{0}$ 且师生同温 $T = 1.0$，初始蒸馏散度 $\mathrm{KL}_0$ 必须精确等于 `0.00e+00`，证明睡眠引擎在零训练步对基座零模糊损伤。此外，针对单次出现零漏题反事实考卷（Bench 3A），题目实体仅在日间纠错流中出现一次且测试题面严禁泄露答案词串，要求模型在清态后给出正确实体且旧题保持率 $\ge 90\%$。

---

## 八、`batch = 1` 流式物理带宽口径、空载步速与结构健康熔断

### 8.1 `batch = 1` 流式推理与 `MB/tok` 物理带宽核算（[`b1_bench.py`](../src/loop_omni/probes/b1_bench.py)）

端侧单用户自回归解码（`batch = 1`）严格受显存带宽墙（Memory-Bandwidth Bound）而非计算 FLOPs 墙支配。为杜绝纸面估算失真，`benchmark_batch1_streaming` 在固定口径（默认 `prefill_len = 512, decode_len = 128`, `warmup_iters = 1, measure_iters = 3`，优先走原生 `prefill + step_decode`）上同步实测真实墙钟吞吐，并按物理权重读取字节数核算每词读流 $\text{MB/tok}$；空载步速探针 `idle_speed_bench`（对齐冻结证据 [`idle_speed_bench.json`](evidence/v040-efficiency-wave1-wave2/idle_speed_bench.json)）则以 `warmup = 5, measure = 30` 步排除桌面抢占噪声，折算相对基线 `B0` 的 200M 等效时间比 `t_eq_200m`：

$$
\text{MB/tok} = \frac{b_{\text{param}}}{2^{20}}\left(N_{\text{emb/lm}} + \sum_{p \in \mathcal{P}_{\text{non-core}}} f_{\text{moe}}(p)\,|p| + \frac{\bar{R}}{\bar{K}}\sum_{p \in \mathcal{P}_{\text{core}}} f_{\text{moe}}(p)\,|p|\right), \qquad \operatorname{BW}_{\text{eff}} = \frac{\operatorname{TPS}_{\text{decode}} \cdot \text{MB/tok}}{1024}
$$

$$
\operatorname{t\_eq\_200m} = 1 + s_{\text{scale}}\!\left(\frac{\bar{t}_{\text{arm}}}{\bar{t}_{B0}} - 1\right) \qquad (s_{\text{scale}} = 1.35)
$$

逐项说明上述两式中的每一个变量与运算：第一式中，$b_{\text{param}}$ 为单参数物理存储字节数（`BF16` 为 `2.0 B`、`W4` 权重量化外推为 `0.5 B`，[`estimate_active_weight_bytes_per_tok`](../src/loop_omni/probes/b1_bench.py) 同步导出实装精度、BF16 与 W4 三档口径，**严格剔除清醒期零读取的睡眠双翼参数**）；非核心段 $\mathcal{P}_{\text{non-core}}$ 与核心段 $\mathcal{P}_{\text{core}}$ 的 3D 路由专家权重按实际激活比例 $f_{\text{moe}}(p) = \min(1, k_{\text{eff}} / E)$ 计读流（在 `v0.5.0` 块共享 `CAP = 6` 下每块并集读取封顶 6 专家，按块跨度 $\bar{K}$ 摊薄至每词），而 Core 循环段按平均圈数与块跨度之比 $\bar{R} / \bar{K}$ 折算真实每词均摊读取量；若模型实现自定义 `estimate_active_weight_bytes_per_tok()`（如 8.3B W4 长上下文额外计入热 L2 页表与 `lm_head` 读取），探针自动优先采用模型精确物理账本。有效带宽 $\operatorname{BW}_{\text{eff}}$（单位 `GB/s`）将实测解码速度 $\operatorname{TPS}_{\text{decode}}$ 乘以每词读流换算为显存总线真实利用率，与显卡物理带宽上限（如 RTX 4060 Ti 实效 `~240 GB/s`）直接对账，任何超出物理带宽上限的宣称均自动判定口径错误。第二式给出空载步速折算因子：因 50M 代理中小核发射与 Python 调度占比较 200M 更高，按标定系数 $s_{\text{scale}} = 1.35$ 将 50M 相对 `B0` 的单步耗时增量外推至 200M 规模的等效耗时比。

### 8.2 结构健康判定（`HealthVerdict`）与 DDP 精确归约（[`health.py`](../src/loop_omni/probes/health.py)）

训练期通过三层低开销健康探针与 [`evaluate_adaptive_health_probe`](../src/loop_omni/probes/health.py) 输出四级结构化裁决 `HealthVerdict(status ∈ {"ok", "warn", "redline", "critical"})`：
- **DDP 严格防哨兵污染**：对 `core_active_rate_{text,vis,aud}`、`loop_depth_mean_{text,vis,aud}` 与 `va_to_text_boundary_active_rate`，多卡下严禁对各卡标量直接求平均（某卡微批恰好无音频时会报哨兵 `-1.0`），必须由 [`extract_probes_ddp`](../src/loop_omni/probes/health.py) 对底层分子/分母张量执行全局 `SUM(num) / SUM(den)` 精确加权归约；
- **Tier-3 自动熔断线**：出现 `loss` / `grad_norm` / 任意核心控制器标量 `NaN/Inf`、`raw_leak_check_passed == False`、`kda_state_norm_max > 1e4`（或旧代 `v0.2.x` `g1 < 0.999` / `core_rel_diff` 越 `[0.015, 3.0]` / `mla_max_logit_peak > 200` / `grad_high_frac_50 >= 0.25`）立即触发 `critical` 并抛出 `HealthAbortError` 原子落盘 `*_abort.pt`；热身后门控饱和率 `> 0.90` 连续触发 `redline` 即自动早停止损。

---

## 九、反夸大审计红线与强制披露清单

参照 `F:\agi\docs\benchmark-standard-v1.md` §4 的反夸大审计精神，全仓任何实验报告、版本日志与架构决策均须遵守以下 **8 条刚性披露红线**：

1. **禁止更换评估口径或隐藏微批耦合**：跨实验比较 `val_bpb` 必须声明同一验证集切片与固定 `EVAL_BATCH_ROWS = 8`；若历史上曾更改切片或评估行数（如 `d12-10b` 旧 8 行口径曾低估 `-0.08 bpb`），必须在正文首部显式折算或分开列账。
2. **禁止只报等数据结果而隐瞒等时间与吞吐代价**：凡改变训练步速的算法/结构实验（如 Wave 1/2 效率消融、Tier-1 长书混训、`v0.5.0` 动态分块），必须同时报告等数据 `val_bpb`、等墙钟（或真实墙钟耗时 + 峰值显存）及空载步速 `idle_speed_bench`。
3. **禁止靠边界冷启或短窗胜出掩盖正文/长程退化**：`v0.4.0` 与 `v0.5.0` 对照必须同时报告 `val_bpb_body`（`t >= 4` 主判据）与 `val_bpb_full`；长上下文架构必须同时报告短窗 `val_bpb`、未见 `64k` 整体 `bpb`、`0k..1k` 近距桶与 `32k..64k` 远距桶（防止靠牺牲近距换取虚假远距差值）。
4. **禁止将容量墙或门控耦合包装成能力突破**：小模型深循环收益耗尽、`R = 0` 拒走、多模态强制入核（如 `v0.4.0 p341_v2` 的 `V=1.99 / A=2.11`）必须正面解剖物理根因，严禁靠人为补贴或改口径掩饰。
5. **禁止只报 `tightness_gap` 或总开槽率而隐瞒死头塌缩**：凡报告 L2/L1 记忆指标，必须同时披露 `active_heads`、`slot_min_head_rate / slot_max_head_rate`、`avg_page_slots`、`recall_at_4 / recall_at_8` 与 `tightness_gap` 全套字段（揭穿类似 `v3` `tightness_gap` 下降 `39%` 却伴随 `recall@4` 暴跌至 `0.0713` 与 `1/8` 死头的伪优化）。
6. **禁止在未清情景态的情况下宣称离线睡眠持久记忆**：任何睡眠巩固评测必须明确核验并披露“已清空 `KDA+` 与 `SlotMHA` 三级金字塔”，并同步给出旧域保留漂移 $D_{\text{old}}$ 与相对权重范数 $\operatorname{rel\_norm}(\delta)$。
7. **禁止将理论带宽下限或局部参数数冒充端到端实测速度**：`batch = 1` 速度报告必须明确区分“实测 `decode_tok_per_sec`”与“8.3B W4 物理读流外推”，且完整计入 `lm_head`、常驻热页表与块共享 MoE 并集读取量。
8. **正面置顶负结果与字节锁证据溯源**：所有证伪实验（如 `d4-100m-fp8` 慢 `30.9%` 且损精度、`v0.3.0` FP8 慢 `3.66×`、`A1a_opt = 1.9797`、`A3_latent = 1.8827`、`S1_handwritten_surprise` 惨败于 `S0_random_sleep`）必须与正结果同级建档；所有用于立论的汇总 JSON 必须零 `NaN` 晋升至 [`docs/evidence/`](evidence/README.md) 受 `.gitattributes` `-text` 与 `scripts/check_docs.py` G6 64 位 SHA-256 逐字节锁死。
