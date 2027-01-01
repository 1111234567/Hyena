# 实验 `d4-100m-bf16-vs-fp8`：基线 GPT 平台校准、BF16 与 Tensorwise FP8 受控对照及 `d12-200m` 显存/规模锚定

> **实验代号**：`d4-100m-bf16-vs-fp8`（阶段 `01-baseline-gpt` 首组正式受控对照与基座校准实验；覆盖三组已完训归档 run：`d4-100m-20261004-002605`〔BF16 基线〕、`d4-100m-fp8-20261004-010705`〔Tensorwise FP8 实验路径〕与 `d12-200m-20261008-071607`〔135.27M 规模锚定〕）
> **架构定位**：在零外部框架依赖的自研 PyTorch 训练平台基座上，采用无参数预归一化 `RMSNorm` + `QK-Norm` + `RoPE` + `ReLU^2` MLP + 位置分块线性交叉熵（`LOSS_CHUNK_POSITIONS = 2048`）的标准自回归 `GPT`（[`gpt.py`](../../../src/loop_omni/models/gpt.py)），通过 `d4`（`19.92M` 参 / `100M` tok）严格同种子 BF16 vs FP8 对比与 `d12`（`135.27M` 参 / `200M` tok）放宽校准，验证端到端训练闭环、8 GB 显存安全区与消费级 Ada 架构（`RTX 4060 Ti`, `sm_89`）上低精度矩阵乘的实际损益边界。
> **当前状态**：三组实验均已于本机 `NVIDIA GeForce RTX 4060 Ti 8GB`（`torch 2.14.1+cu130`）零中断、零续训、零异常完成全部预定步数（`3,052` / `3,052` / `6,104` 步，`exit_reason = "done"`）；原始日志经编程提取并受 `-text` 字节锁冻结于 [`legacy_gpt_and_50m_summary.json`](../../evidence/legacy-gpt-and-50m/legacy_gpt_and_50m_summary.json)（SHA-256 `c75c320ce60346fca1dcccd2af21e3c7a9fffc8dda619f2e4feb78ffa5bf1f19`）。核心结论为**诚实负结果**：在 `d = 256` 小宽矩阵上，Tensorwise 动态 FP8 全面劣于 BF16——中位吞吐反降 **`-30.9%`**（`57,197.9 -> 39,515.3 tok/s`），且全部 7 个评估点系统性恶化，终态 `val_bpb` 退化 **`+0.0278`（`1.6236 -> 1.6514`，`+1.71%`）**；而 `d12-200m` BF16 以 `18,815.2 tok/s` 稳健收口于 `val_bpb = 1.1927`，为后续百亿 token 长训确立了无换页的 BF16 工程底座。
> **文档写作规范**：严格遵守全仓文档红线——每组 `$$` 块级公式之后均紧跟连贯技术文章式散文，逐一解释公式中的全部变量（含义、维度与值域）及每一项运算的设计意图；全篇仅使用标准 KaTeX 兼容宏（`\mathbf`、`\operatorname`、`\mathbb`），`$$` 与 `$` 严格成对闭合，绝不以 Markdown 链接指向 `.gitignore` 下的本地运行产物目录。
> **前序依赖与关联源码**：[**下一篇：`d12-10b` 百亿 token 完训与跨分片/复制探针审计**](d12-10b-pretrain.md) · [`design.md`](../../design.md) · [`benchmark-standard-v1.md`](../../benchmark-standard-v1.md) · [`legacy-gpt-and-50m/README.md`](../../evidence/legacy-gpt-and-50m/README.md) · [`gpt.py`](../../../src/loop_omni/models/gpt.py) · [`fp8.py`](../../../src/fp8.py) · [`norm.py`](../../../src/loop_omni/nn/norm.py) · [`val_bpb.py`](../../../src/loop_omni/probes/val_bpb.py) · [`schedule.py`](../../../src/loop_omni/optim/schedule.py) · [`param_groups.py`](../../../src/loop_omni/optim/param_groups.py) · [`config.py`](../../../src/config.py) · [`d4-100m.json`](../../../archived/configs/d4-100m.json) · [`d4-100m-fp8.json`](../../../archived/configs/d4-100m-fp8.json) · [`d12-200m.json`](../../../archived/configs/d12-200m.json) · [`CHANGELOG.md`](../../../CHANGELOG.md)

---

## 1. 研究动机与实证背景

在进入 `Loop-Omni` 循环混合架构探索之前，训练平台必须先在最简洁、可精确对照的稠密自回归基座上解决三项决定后续全部研发成本的基础工程问题：

1. **8 GB 显存上的大词表输出层显存瓶颈**：本平台采用自实现字节级 `32,768` 词表（`assets/tokenizer/bpe-32k`，由 SkyPile-150B `10M` 字符训练，`32,511` 次合并学满，held-out 压缩率 `4.67` 字节/token，指纹 `bpe-32768-3f9f0162`）。当序列长度 $T = 2048$、微批 $B = 4$ 时，单次前向若物化完整输出 logits 张量 $[B, T, V] = [4, 2048, 32768]$ 的 FP32 副本及其反向梯度，仅输出层即消耗超过 `2.0 GiB` 瞬时峰值，使 `d4/d12` 在 `RTX 4060 Ti 8GB`（Windows WDDM 净可用显存约 `6.91 GiB`）上的总显存被推高至 `~6.8 GiB` 并诱发隐性主机内存换页。为此，平台在 `v0.14.0` 引入逐位数学等价的位置分块线性交叉熵 `_ChunkedLinearCrossEntropy`（`LOSS_CHUNK_POSITIONS = 2048`），将实测显存峰值由 `~6.8 GiB` 压降至 `~3.7 GiB`，需要通过完整 1 亿 token 实战验证其在长步数下零换页、零梯度漂移的工程可靠性。
2. **消费级 `sm_89`（Ada Lovelace）GPU 上 Tensorwise FP8 矩阵乘的真实收益检验**：`RTX 4060 Ti` 具备 `sm_89` 第四代 FP8 Tensor Core（`torch._scaled_mm` 实测可用），理论上可将线性层前向 1 次与反向 2 次 GEMM 从 16 位压至 8 位。然而，8 位量化在带来理论算力倍增的同时，也引入两项现实代价：① 每次矩阵乘前的全局 `amax` 规约、FP8 饱和转换与列优先转置拷贝开销；② 整个张量共享单一缩放因子（tensorwise scaling）对小宽度特征离群值的精度压缩损耗。在决定是否于百亿 token 长训（`d12-10b`）开启 FP8 之前，必须在完全相同的架构、语料、随机种子与超参下执行 `d4-100m`（BF16）与 `d4-100m-fp8`（FP8）的严格双盲对照。
3. **`d12`（`135.27M` 参数）规模放宽前的显存与收敛锚定**：在投入上百小时 GPU 算力运行 `10B` token 预训练之前，先以 `d12-200m`（`200,015,872` tokens / `6,104` 步，`micro_batch_size = 2`、`grad_accum_steps = 8`）进行约 `3` 小时中等规模预演，用于核验 12 层 `n_embd = 768` 模型在 `RTX 4060 Ti 8GB` 上的真实稳态吞吐、分块损失显存安全余量与 `lr = 0.002` 学习率量级，避免长训中途才暴露收敛或爆显存缺陷。

---

## 2. 完整数学公式体系（100% 源码核验）

本节全部方程均逐行核验自 [`src/loop_omni/models/gpt.py`](../../../src/loop_omni/models/gpt.py)、[`src/fp8.py`](../../../src/fp8.py)、[`src/loop_omni/nn/norm.py`](../../../src/loop_omni/nn/norm.py)、[`src/loop_omni/optim/schedule.py`](../../../src/loop_omni/optim/schedule.py) 与 [`src/loop_omni/probes/val_bpb.py`](../../../src/loop_omni/probes/val_bpb.py)。

### 2.1 配置尺度推导与无参数 `RMSNorm` + `QK-Norm` + `RoPE` 因果自注意力

给定配置意图层的深度 $L = \texttt{depth}$、宽深比 $a = \texttt{aspect\_ratio}$ 与单头维度 $d_h = \texttt{head\_dim}$，[`src/config.py`](../../../src/config.py) 的 `derive()` 按以下确定性规则推导隐藏维 $d$ 与注意力头数 $H$，并经无偏置线性映射与位置编码构造因果自注意力块：

$$
d = \left\lceil \frac{L \cdot a}{d_h} \right\rceil \cdot d_h, \qquad H = \frac{d}{d_h}, \qquad \operatorname{RMSNorm}(\mathbf{u}) = \frac{\mathbf{u}}{\sqrt{\frac{1}{m}\sum_{i=1}^{m} u_i^2 + \varepsilon}} \quad (\varepsilon = 10^{-6})
$$

$$
\theta_j = 10000^{-2j/d_h} \quad \left(j = 0, 1, \dots, \frac{d_h}{2} - 1\right), \qquad \mathcal{R}_t(\mathbf{z})_{2j:2j+2} = \begin{bmatrix} \cos(t\theta_j) & -\sin(t\theta_j) \\ \sin(t\theta_j) & \cos(t\theta_j) \end{bmatrix} \begin{bmatrix} z_{2j} \\ z_{2j+1} \end{bmatrix}
$$

$$
\mathbf{Q}_h = \mathcal{R}\!\Bigl(\operatorname{RMSNorm}\bigl(\mathbf{X}_{\text{n}} W_{Q,h}^\top\bigr)\Bigr), \qquad \mathbf{K}_h = \mathcal{R}\!\Bigl(\operatorname{RMSNorm}\bigl(\mathbf{X}_{\text{n}} W_{K,h}^\top\bigr)\Bigr), \qquad \mathbf{V}_h = \mathbf{X}_{\text{n}} W_{V,h}^\top
$$

$$
\operatorname{Attn}(\mathbf{X}) = \operatorname{Concat}_{h=1}^{H}\!\left(\operatorname{softmax}\!\left(\frac{\mathbf{Q}_h \mathbf{K}_h^\top}{\sqrt{d_h}} + \mathbf{M}_{\text{causal}}\right) \mathbf{V}_h\right) W_O^\top
$$

逐项说明上述四式中的每一个变量与运算：第一式中，$L \cdot a$ 给出基准模型宽度，向上取整至 $d_h$ 的整数倍保证任意深度下模型宽度 $d$ 均严格满足多头切分与硬件 16 对齐要求（`d4` 下 $4 \times 64 = 256 \Rightarrow H = 2$，`d12` 下 $12 \times 64 = 768 \Rightarrow H = 6$）；$\operatorname{RMSNorm}(\mathbf{u})$ 对应 [`norm.py`](../../../src/loop_omni/nn/norm.py) 中完全无学习增益参数的 `RMSNorm`（`F.rms_norm(..., eps=1e-6)`），其中 $m$ 为归一化末维长度（残差流取 $d$，注意力头取 $d_h$），省去仿射缩放参数可杜绝 Weight Decay 对归一化尺度的隐式扭曲。第二式定义旋转位置编码（`build_rotary` / `apply_rotary`），其中 $t \in \{0, \dots, T-1\}$ 为序列离散位置索引，$\theta_j$ 为按几何级数分布的角频率（基频 $\text{base} = 10000.0$），旋转算子 $\mathcal{R}_t$ 在 FP32 预计算正余弦并转换至计算精度后，对相邻偶数/奇数通道对 $(z_{2j}, z_{2j+1})$ 施加二维正交旋转，使内积 $\langle \mathcal{R}_t(\mathbf{q}), \mathcal{R}_s(\mathbf{k}) \rangle$ 仅依赖相对位移 $t - s$。第三式中，$\mathbf{X}_{\text{n}} = \operatorname{RMSNorm}(\mathbf{X}) \in \mathbb{R}^{T \times d}$ 为预归一化输入，$W_{Q,h}, W_{K,h}, W_{V,h} \in \mathbb{R}^{d_h \times d}$ 均为无偏置线性投影矩阵；查询与键在施加 RoPE 之前沿末维 $d_h$ 强制执行 `QK-Norm`（$\operatorname{RMSNorm}$），将两者的均方根幅值钳位于单位尺度，从而在大初始学习率（`lr = 0.003 / 0.002`）下从根源防止 pre-softmax 注意力 logits 爆炸与 softmax 熵塌缩。第四式中，上三角掩码 $\mathbf{M}_{\text{causal}} \in \{0, -\infty\}^{T \times T}$ 严格屏蔽未来位置 $s > t$（CUDA 路径固定调用 `SDPBackend.EFFICIENT_ATTENTION` 内存高效内核），多头输出沿通道维拼接后经无偏置投影 $W_O \in \mathbb{R}^{d \times d}$ 映回残差流（若 $H_{kv} < H$ 则由 `repeat_interleave` 扩展 GQA 键值头；本阶段 `n_kv_heads = null`，故 $H_{kv} = H$）。

### 2.2 残差块、`ReLU^2` 前馈网络与深度缩放初始化

每一层 `Block` 均采用 Pre-LN 残差结构与平方修正线性单元（$\operatorname{ReLU}^2$）两层无偏置 MLP，并配合 GPT-2 风格深度缩放初始化与分块线性交叉熵损失：

$$
\mathbf{H}^{(\ell)} = \mathbf{X}^{(\ell)} + \operatorname{Attn}^{(\ell)}\!\bigl(\mathbf{X}^{(\ell)}\bigr), \qquad \mathbf{X}^{(\ell+1)} = \mathbf{H}^{(\ell)} + \Bigl(\max\!\bigl(0,\; \operatorname{RMSNorm}(\mathbf{H}^{(\ell)}) W_{\text{fc}}^{(\ell)\top}\bigr)\Bigr)^{\odot 2} W_{\text{proj}}^{(\ell)\top}
$$

$$
W_{\text{wte}} \sim \mathcal{N}(0, 0.02^2), \qquad W_{\text{lm}} \sim \mathcal{N}(0, 0.001^2), \qquad W_O^{(\ell)}, W_{\text{proj}}^{(\ell)} \sim \mathcal{N}\!\left(0,\; \frac{0.02^2}{2L}\right)
$$

$$
\mathcal{L} = \frac{1}{N} \sum_{c=0}^{\lceil N / C \rceil - 1} \sum_{i = cC}^{\min((c+1)C, N) - 1} \left(-\ell_{i, y_i} + \log \sum_{v=0}^{V-1} \exp(\ell_{i, v})\right), \qquad \ell_i = \operatorname{Linear}\!\bigl(\operatorname{RMSNorm}(\mathbf{x}_i^{(L)}),\; W_{\text{lm}}\bigr)
$$

逐项说明上述三式中的每一个变量与运算：第一式中，$\mathbf{X}^{(\ell)} \in \mathbb{R}^{T \times d}$ 为第 $\ell \in \{0, \dots, L-1\}$ 层输入隐状态，$\mathbf{H}^{(\ell)}$ 为注意力残差更新后的中间态；前馈网络先经 `norm2` 做无参数 RMS 归一化，经升维矩阵 $W_{\text{fc}}^{(\ell)} \in \mathbb{R}^{4d \times d}$ 扩展 `4×` 宽度，随后取 $\max(0, \cdot)$ 并逐元素平方（$\odot 2$）以获得比标准 ReLU 更稀疏且一阶导数连续平滑的激活分布，最后由降维矩阵 $W_{\text{proj}}^{(\ell)} \in \mathbb{R}^{d \times 4d}$ 投影回残差维度。第二式精确对应 `GPT.init_weights()` 的初始化策略：词嵌入 $W_{\text{wte}} \in \mathbb{R}^{V \times d}$ 与其余常规投影权重均服从 $\mathcal{N}(0, 0.02^2)$；不绑定权重的输出分类头 $W_{\text{lm}} \in \mathbb{R}^{V \times d}$ 使用极小标准差 `0.001`，令训练第 0 步预测分布接近均匀分布 $\ln V$（对 `V = 32,768` 约 `10.397` nats），消除初始大 logit 造成的梯度冲击；每层两个残差出口投影 $W_O^{(\ell)}$ 与 $W_{\text{proj}}^{(\ell)}$ 额外乘以 $1/\sqrt{2L}$，抵消 $2L$ 次残差相加引起的激活方差线性增长。第三式为 `_ChunkedLinearCrossEntropy` 的位置分块实现：将展平后的 $N = B \cdot T$ 个隐状态向量按每块 $C = \texttt{LOSS\_CHUNK\_POSITIONS} = 2048$ 个位置切分，每块内部独立计算词表 logits $\ell_i \in \mathbb{R}^V$ 并转 FP32 累加交叉熵和，反向传播时逐块重算局部 logits、即时回传 $\nabla_{\mathbf{x}_c} \mathcal{L} = \mathbf{d\ell}_c W_{\text{lm}}$ 并原地累加 $\nabla_{W_{\text{lm}}} \mathcal{L} \mathrel{+}= \mathbf{d\ell}_c^\top \mathbf{x}_c$，在不改变任何数学梯度（与全量交叉熵逐项等价）的前提下彻底消灭 $[N, V]$ 巨型中间张量。

### 2.3 Tensorwise 动态 FP8 矩阵乘（前向 `E4M3` / 反向 `E5M2`）

当 `train.compute == "fp8"` 时，`enable_matmul_fp8()` 将全部 `Linear` 层与分块输出损失切换至 [`src/fp8.py`](../../../src/fp8.py) 的 `_Float8Matmul`，其动态量化与三路 8 位矩阵乘定义为：

$$
s(\mathbf{U};\, \tau) = \operatorname{fp32}\!\left(\frac{M_\tau}{\max\!\bigl(\operatorname{fp64}(\max_{i,j}|U_{i,j}|),\; 10^{-12}\bigr)}\right), \qquad \mathcal{Q}_\tau(\mathbf{U}) = \operatorname{cast}_\tau\!\Bigl(\operatorname{clamp}\bigl(\mathbf{U}_{\text{fp32}} \cdot s,\; -M_\tau,\; M_\tau\bigr)\Bigr), \qquad \tilde{s} = s^{-1}
$$

$$
\mathbf{Y} = \operatorname{scaled\_mm}\!\Bigl(\mathcal{Q}_{\text{e4m3}}(\mathbf{X}),\; \mathcal{Q}_{\text{e4m3}}(\mathbf{W})^\top;\; \tilde{s}_X,\; \tilde{s}_W,\; \texttt{fast\_accum}=\text{True}\Bigr)
$$

$$
\nabla_{\mathbf{X}}\mathcal{L} = \operatorname{scaled\_mm}\!\Bigl(\mathcal{Q}_{\text{e5m2}}(\mathbf{G}),\; \mathcal{Q}_{\text{e4m3}}(\mathbf{W})_{\text{col}};\; \tilde{s}_G,\; \tilde{s}_W,\; \texttt{fast\_accum}=\text{False}\Bigr)
$$

$$
\nabla_{\mathbf{W}}\mathcal{L} = \operatorname{scaled\_mm}\!\Bigl(\mathcal{Q}_{\text{e5m2}}(\mathbf{G})^\top,\; \mathcal{Q}_{\text{e4m3}}(\mathbf{X})_{\text{col}};\; \tilde{s}_G,\; \tilde{s}_X,\; \texttt{fast\_accum}=\text{False}\Bigr)
$$

逐项剖析上述四式中的每一个变量与运算：第一式定义 tensorwise 动态量化算子 $\mathcal{Q}_\tau$，其中 $\mathbf{U}$ 为待量化二维矩阵，$\tau \in \{\texttt{float8\_e4m3fn},\, \texttt{float8\_e5m2}\}$ 为目标 8 位格式，对应最大可表示幅值 $M_{\text{e4m3}} = 448.0$（高精度、窄动态范围，适合前向激活 $\mathbf{X} \in \mathbb{R}^{N \times C}$ 与 FP32 主权重 $\mathbf{W} \in \mathbb{R}^{V \times C}$）与 $M_{\text{e5m2}} = 57344.0$（宽动态范围，适合跨量级波动的上游梯度 $\mathbf{G} = \nabla_{\mathbf{Y}}\mathcal{L} \in \mathbb{R}^{N \times V}$）；除数保护 $\varepsilon_{\text{fp8}} = 10^{-12}$ 防止全零张量除零，除法先在 FP64 中完成再截回 FP32（与 `nanochat` 同源，避免 eager 与编译路径舍入漂移），而先 `clamp(-M_τ, M_τ)` 再强制类型转换用于回避 PyTorch 默认 cast 回绕而非饱和的行为。第二式执行前向 cuBLAS FP8 张量核矩阵乘 `torch._scaled_mm`，输出还原至输入计算精度（BF16），并开启 `use_fast_accum = True` 追求最高前向吞吐；由于行优先存储的 $\mathcal{Q}_{\text{e4m3}}(\mathbf{W}) \in \mathbb{R}^{V \times C}$ 经 `.t()` 视图天然满足 cuBLAS 对右操作数的列优先布局要求，前向零额外拷贝。第三、四式在反向传播中复用前向保存的 8 位激活与权重副本，仅对上游梯度 $\mathbf{G}$ 动态量化为 `e5m2`，并强制关闭 `use_fast_accum = False` 以提升梯度累加精度，输出分别还原至 $\mathbf{X}$ 精度（BF16）与 $\mathbf{W}$ 主权重精度（FP32）；但需注意右操作数必须经 `_to_col_major(x) = x.t().contiguous().t()` 执行显式内存重排，且所有非矩阵乘路径（词嵌入、RMSNorm、RoPE、SDPA、softmax、损失规约与 FP32 AdamW 状态）均严格保持高精度。

### 2.4 梯形线性学习率调度与字节归一化主指标 `val_bpb`

三组实验统一使用三分组 `AdamW`（矩阵权重 `wd = 0.1`，词嵌入/输出头与标量 `wd = 0.0`，$\beta_1 = 0.9, \beta_2 = 0.95, \varepsilon = 10^{-8}$）、梯形线性学习率调度（`linear_lr_multiplier`）与跨分词器可比的每字节比特数主指标 `val_bpb`（[`val_bpb.py`](../../../src/loop_omni/probes/val_bpb.py)）：

$$
\mu(s) = \begin{cases} \dfrac{s + 1}{S_{\text{wu}}}, & 0 \le s < S_{\text{wu}} \\[8pt] 1, & S_{\text{wu}} \le s < S_{\text{wd}} \\[8pt] 1 - (1 - \alpha_{\min})\cdot \dfrac{s - S_{\text{wd}}}{S_{\text{tot}} - 1 - S_{\text{wd}}}, & S_{\text{wd}} \le s < S_{\text{tot}} - 1 \\[8pt] \alpha_{\min}, & s \ge S_{\text{tot}} - 1 \end{cases}, \qquad S_{\text{wd}} = S_{\text{tot}} - \operatorname{round}(\rho_{\text{wd}}\, S_{\text{tot}})
$$

$$
\operatorname{val\_bpb} = \frac{\sum_{(b, t) \in \mathcal{V}} \mathcal{L}_{\text{CE}}\!\bigl(\hat{p}(y_{b,t} \mid x_{b, \le t})\bigr)}{\ln(2) \cdot \sum_{(b, t) \in \mathcal{V}} \operatorname{bytes}(y_{b, t})}
$$

逐项说明上述两式中的每一个变量与运算：第一式中，$s \in \{0, \dots, S_{\text{tot}} - 1\}$ 为从 0 起计的优化步号，$S_{\text{tot}} = \texttt{num\_steps}$ 为总步数，$S_{\text{wu}} = \texttt{warmup\_steps} = 20$ 为线性预热步数，$\rho_{\text{wd}} = \texttt{warmdown\_ratio} = 0.5$ 为线性退火占比（即后 `50%` 训练步从峰值线性降至底倍率 $\alpha_{\min} = \texttt{final\_lr\_frac} = 0.05$）；每步有效学习率为 $\eta_g(s) = \eta_{g, \text{base}} \cdot \mu(s)$。第二式中，$\mathcal{V}$ 表示评估集上全部有效预测位置集合，$\mathcal{L}_{\text{CE}}$ 为自然对数底（单位 nats）的逐 token 交叉熵损失，分母中 $\operatorname{bytes}(y_{b,t}) \in \mathbb{N}_+$ 为目标 token $y_{b,t}$ 解码后的精确 UTF-8 字节长度，乘以 $\ln(2)$ 将自然对数熵转换为以 2 为底的比特数（bits per byte）；评估前向按行分块并以 FP64 累加分子与分母，既避免整批 `[B, T, V]` 显存峰值，又保证跨不同词表规模（如后续 `32k BPE` vs `64k SuperBPE`）的损失可严格横向比较。

---

## 3. 参数账本与超参配置表

以下精确参数切片均经实际代码 `build_gpt_model` 逐张量核验（`vocab_size = 32,768`，`wte` 与 `lm_head` 不绑定权重，全网无任何 bias 与 Norm 仿射参数）：

### 3.1 `d4`（`19.92M`）与 `d12`（`135.27M`）精确参数账本

| 模块切片 | 张量形状公式 | `d4` (`L=4, d=256, H=2`) 参数量 | `d4` 占比 | `d12` (`L=12, d=768, H=6`) 参数量 | `d12` 占比 | AdamW 分组 (`wd`) |
| :--- | :--- | ---: | ---: | ---: | ---: | :--- |
| 词嵌入 `wte.weight` | `[V, d]` | `8,388,608` | `42.11%` | `25,165,824` | `18.60%` | `embed` (`0.0`) |
| 单层注意力 `wq/wk/wv/wo` | `4 × [d, d]` | `262,144` / 层 | — | `2,359,296` / 层 | — | `matrix` (`0.1`) |
| 单层 `ReLU^2` MLP `fc/proj` | `[4d, d] + [d, 4d]` | `524,288` / 层 | — | `4,718,592` / 层 | — | `matrix` (`0.1`) |
| 全部 $L$ 层 `blocks` 小计 | `12 L d^2` | `3,145,728` | `15.79%` | `84,934,656` | `62.79%` | `matrix` (`0.1`) |
| 全部 `RMSNorm` (`2L+1` 层) | 无参数 | `0` | `0.00%` | `0` | `0.00%` | — |
| 输出分类头 `lm_head.weight` | `[V, d]`（独立不绑定） | `8,388,608` | `42.11%` | `25,165,824` | `18.60%` | `embed` (`0.0`) |
| **总唯一参数 (`num_params`)** | `2 V d + 12 L d^2` | **`19,922,944`** | **`100.00%`** | **`135,266,304`** | **`100.00%`** | 全部 FP32 主权重 |
| **非词嵌入缩放参 (`num_scaling_params`)** | `V d + 12 L d^2` | **`11,534,336`** | `57.89%` | **`110,100,480`** | `81.40%` | 不含 `wte.weight` |

值得注意的是，在 `d4`（$d = 256, L = 4$）上，词嵌入与不绑定输出头合计占全网参数的 **`84.21%`**，真正的 Transformer 主体仅占 `15.79%`（`3.15M` 参数）；而在 `d12`（$d = 768, L = 12$）上，主体权重占比跃升至 `62.79%`（`84.93M` 参数）。

### 3.2 三组实验完整超参配置对照表

| 配置字段 | `d4-100m` ([`d4-100m.json`](../../../archived/configs/d4-100m.json)) | `d4-100m-fp8` ([`d4-100m-fp8.json`](../../../archived/configs/d4-100m-fp8.json)) | `d12-200m` ([`d12-200m.json`](../../../archived/configs/d12-200m.json)) |
| :--- | :---: | :---: | :---: |
| Run ID（本机 `runs/` 源目录） | `` `d4-100m-20261004-002605` `` | `` `d4-100m-fp8-20261004-010705` `` | `` `d12-200m-20261008-071607` `` |
| 骨干拓扑 (`depth / n_embd / n_head / head_dim`) | `4 / 256 / 2 / 128` | `4 / 256 / 2 / 128` | `12 / 768 / 6 / 128` |
| 序列长度 `sequence_len` / 词表 | `2048` / `bpe-32k` (`32,768`) | `2048` / `bpe-32k` (`32,768`) | `2048` / `bpe-32k` (`32,768`) |
| 语料集（本机派生路径） | `` `skypile-zh-subset44-bpe-32768-3f9f0162` `` | 同左 | 同左 |
| 验证切分比例 `val_fraction` | `0.005`（尾部文档边界切分） | `0.005` | `0.005` |
| 矩阵乘计算精度 `train.compute` | **`bf16`** | **`fp8`**（`E4M3` 前向 / `E5M2` 梯度） | **`bf16`** |
| 总训练 token / 总步数 `num_steps` | `100,007,936` / `3,052` | `100,007,936` / `3,052` | `200,015,872` / `6,104` |
| 全局批 `batch_tokens` / `micro` × `accum` | `32,768` / `4 × 4`（16 行） | `32,768` / `4 × 4`（16 行） | `32,768` / `2 × 8`（16 行） |
| 峰值学习率 `lr` / 退火终值 | `0.003` / `0.00015` (`5%`) | `0.003` / `0.00015` (`5%`) | `0.002` / `0.00010` (`5%`) |
| 调度 (`warmup` / `warmdown_ratio` / `grad_clip` / `wd`) | `20` / `0.5` / `1.0` / `0.1` | `20` / `0.5` / `1.0` / `0.1` | `20` / `0.5` / `1.0` / `0.1` |
| 随机种子 `seed` / 评估与存档周期 | `0` / `eval=500 (4b)`, `save=1000` | `0` / `eval=500 (4b)`, `save=1000` | `0` / `eval=500 (4b)`, `save=1000` |

---

## 4. 任务协议与工程口径

1. **硬件与软件环境**：三组实验均在同一物理工作站完成——GPU 为 `NVIDIA GeForce RTX 4060 Ti`（`8 GB` GDDR6，计算能力 `sm_89`），框架为 `PyTorch 2.14.1+cu130`（CUDA `13.0`），操作系统为 Windows 桌面环境（WDDM 驱动模型）。
2. **数据与词表契约**：全部三组实验消费同一套离线编码语料 `` `data/derived/skypile-zh-subset44-bpe-32768-3f9f0162` ``（由 SkyPile-150B 44 个中文分片经 `bpe-32k` 编码产出，共 `10,339,420,451` tokens，约 `20.81 GB` `uint16 .npy`），验证集按 `val_fraction = 0.005` 从语料尾部文档 `[BOS]` 边界精确回数切分，训练严格处于 `epoch = 0` 单遍未重复区间。需如实记录数据装载演进：本阶段三组实验运行于 `2026-10-04` 至 `2026-10-08`（`v0.14.0` 时期），当时采用的是文档打包装载器；此后在 `v0.15.0`（`2026-10-12`）才全面换代为 `TokenStream` 顺序窗口流，因此三组实验之间口径完全一致，但与后续 `d12-10b` 后半段的流式装载存在数据管线代际差异。
3. **评估口径边界（重要透明性声明）**：三组实验运行于 `v0.19.1`（`2026-11-02`）引入固定常数 `EVAL_BATCH_ROWS = 8` 之前，当时的 `do_eval` 直接复用训练的 `micro_batch_size` 作为每批评估行数，即单次评估窗口大小为 `eval_batches × micro_batch_size × sequence_len`：
   - 对 `d4-100m` 与 `d4-100m-fp8`（同为 `micro = 4, eval_batches = 4`），二者评估集逐 token 100% 完全相同（`4 × 4 = 16` 行 = `32,768` tokens），**BF16 与 FP8 之间的对比严格零偏差**；
   - 对 `d12-200m`（`micro = 2, eval_batches = 4`），评估窗口为 `4 × 2 = 8` 行 = `16,384` tokens（取自验证流开头连续段落）。如后续 [`d12-10b-pretrain.md`](d12-10b-pretrain.md) 实证审计所示，旧 8 行口径相比 `v0.19.1` 新 32 行口径（`65,536` tokens）存在约 `-0.08 bpb` 的系统性偏低，因此 `d12-200m` 的 `1.1927` 仅可与同口径早期检查点横向比较，不可与新口径直接混排。
4. **FP8 单元测试前置核验**：在启动 `d4-100m-fp8` 前，已通过 `test/test_fp8.py` 全部 8 项 GPU 单测（涵盖全零张量除数保护、饱和截断、线性层与分块输出损失的数值/梯度对拍以及 16 倍数维度装配校验），确保 `d4-100m-fp8` 的精度退化与减速均源于物理量化误差和内核开销，而非实现 Bug。

---

## 5. 核心实测结果、对照曲线与诚实负结果解剖

### 5.1 三组实验汇总实测主表

全部指标直读自冻结证据文件 [`legacy_gpt_and_50m_summary.json`](../../evidence/legacy-gpt-and-50m/legacy_gpt_and_50m_summary.json)：

| 实验 Run ID | 模型与精度 | 唯一步数 / 续训 | 有效 GPU 耗时 (`sum dt_s`) | 均/中位/峰值吞吐 (`tok/s`) | 终步训练损 `loss` | 首评 `val_bpb` (`@500`) | 终态 `val_bpb`（最低点） |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `` `d4-100m-20261004-002605` `` | GPT `d4` (`19.92M`), **BF16** | `3,052` / `0` | **`2,070.19 s`** (`0.5751 h`) | `52,307.3` / **`57,197.9`** / `77,358.9` | **`5.047914`** | **`2.1861`** | **`1.6236`** (`@3052`) |
| `` `d4-100m-fp8-20261004-010705` `` | GPT `d4` (`19.92M`), **FP8** | `3,052` / `0` | `2,954.59 s` (`0.8207 h`) | `36,628.8` / `39,515.3` / `64,630.7` | `5.135561` | `2.2366` | `1.6514` (`@3052`) |
| `` `d12-200m-20261008-071607` `` | GPT `d12` (`135.27M`), **BF16** | `6,104` / `0` | `10,724.88 s` (`2.9791 h`) | `18,659.6` / `18,815.2` / `19,250.8` | `3.808111` | `2.2510` | **`1.1927`** (`@6104`) |

### 5.2 `d4-100m` BF16 vs FP8 全程 7 点评估轨迹对照

| 训练步数 `step` | 已消费 tokens | `d4-100m` (BF16) `val_bpb` | `d4-100m-fp8` (FP8) `val_bpb` | FP8 相对 BF16 差值 $\Delta\text{bpb}$ | 相对退化率 |
| :---: | :---: | :---: | :---: | :---: | :---: |
| `500` | `16.38M` | `2.186073` | `2.236550` | `+0.050477` | `+2.31%` |
| `1,000` | `32.77M` | `2.017365` | `2.060189` | `+0.042824` | `+2.12%` |
| `1,500` | `49.15M` | `1.861236` | `1.911950` | `+0.050714` | `+2.72%` |
| `2,000` | `65.54M` | `1.727677` | `1.769588` | `+0.041911` | `+2.43%` |
| `2,500` | `81.92M` | `1.672075` | `1.703058` | `+0.030983` | `+1.85%` |
| `3,000` | `98.30M` | `1.625823` | `1.653381` | `+0.027558` | `+1.70%` |
| **`3,052` (终态)** | **`100.01M`** | **`1.623610`** | **`1.651428`** | **`+0.027818`** | **`+1.71%`** |

### 5.3 `d12-200m` BF16 放宽校准全程 13 点收敛轨迹

| 训练步数 `step` | `500` | `1,000` | `1,500` | `2,000` | `2,500` | `3,000` | `3,500` | `4,000` | `4,500` | `5,000` | `5,500` | `6,000` | **`6,104`** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`val_bpb`** | `2.2510` | `1.9871` | `1.7442` | `1.6079` | `1.5423` | `1.4555` | `1.3909` | `1.3172` | `1.2772` | `1.2418` | `1.2153` | `1.1945` | **`1.1927`** |

### 5.4 诚实负结果解剖与工程决策：为何 `d4-100m-fp8` 在速度与精度上双输？

本次受控实验给出一条极其干脆的**双输负结果**：在同一块 `RTX 4060 Ti (sm_89)` 上，`d4-100m-fp8` 相对 `d4-100m`（BF16）不仅没有加速，反而总耗时增加 **`+42.7%`**（`2,070.19 s -> 2,954.59 s`），中位吞吐下降 **`-30.9%`**（`57,197.9 -> 39,515.3 tok/s`），同时终步训练损失偏高 **`+0.0876` nats**（`5.0479 -> 5.1356`）、终态验证集 `val_bpb` 劣于 BF16 达 **`+0.0278`（`+1.71%`）**。其物理根因可分为两方面：

1. **速度负收益根因（小矩阵下量化与内存重排税压倒 8 位 Tensor Core 红利）**：在 `d4` 中，Transformer 主体线性层维度仅为 `[8192, 256] × [256, 256]` 或 `[8192, 256] × [256, 1024]`，计算密度偏低且早已处于内存带宽与核发射开销受限区。如 §2.3 源码所示，`_Float8Matmul` 每次线性层前向必须额外执行 2 次全局 `amax` 规约、2 次 FP32 缩放饱和截断与类型转换，反向再执行 1 次 `e5m2` 动态量化与 3 次显式连续内存转置（`_to_col_major(w_fp8)`、`go_fp8.t().contiguous()`、`_to_col_major(in_fp8)`）；对于宽度仅 `256` 的小矩阵，这些额外读写全局显存与核启动开销完全吞噬了 `torch._scaled_mm` 的 8 位计算增益，导致端到端反而变慢近三分之一。
2. **精度负收益根因（粗粒度 Tensorwise 缩放对小宽度激活与输出头过于粗糙）**：整个 `[N, C]` 激活矩阵、整个 `[V, C]` 输出头与整个 `[N, V]` 上游梯度各自仅共享单一标量缩放因子 $s$。一旦任意单个通道或高频词元出现较大幅值离群点，其余全部通道的 `e4m3`（仅 3 位尾数）与 `e5m2`（仅 2 位尾数）有效分辨率立即被整体压扁；尤其在 `d4` 仅 256 维窄残差流且无平滑 blockwise 分块（如 `1×32` MXFP8）的条件下，量化噪声全程叠加于每一轮梯度更新，造成从 `step 500`（`+0.0505 bpb`）到 `step 3052`（`+0.0278 bpb`）的全程不可逆精度缺口。
3. **直接工程裁决**：① 立即在本地中小模型（`d <= 768`）上**全线锁定纯 BF16 路径**，后续 `d12-200m`、`d12-10b` 及全部 `50M / 200M` 实验均以 BF16 跑完（`d12-200m` 实测 `18,815.2 tok/s` 高度稳定，最大与中位吞吐之比仅 `1.023×`，彻底证实分块线性交叉熵在 8 GB 显存下零 WDDM 换页）；② 将 FP8 保留为实验性参考路径（[`src/fp8.py`](../../../src/fp8.py)），并将未来真正的高效低精度训练收敛至大宽度（`d >= 2048`）与细粒度分块缩放（`MXFP8 / shared_blockwise`）。

---

## 6. 精确复现命令与冻结证据映射

### 6.1 复现命令（Windows PowerShell 5.1）

```powershell
# 1. 复现 d4-100m (BF16 基线)
F:\model-training\.venv\Scripts\python.exe -m src.train --config archived/configs/d4-100m.json

# 2. 复现 d4-100m-fp8 (Tensorwise FP8 对照实验)
F:\model-training\.venv\Scripts\python.exe -m src.train --config archived/configs/d4-100m-fp8.json

# 3. 复现 d12-200m (135.27M BF16 规模校准基线)
F:\model-training\.venv\Scripts\python.exe -m src.train --config archived/configs/d12-200m.json

# 4. 核验 FP8 数值与梯度对拍单测及冻结证据包字节锁哈希
F:\model-training\.venv\Scripts\python.exe -m pytest test/test_fp8.py test/test_model.py
Get-FileHash docs/evidence/legacy-gpt-and-50m/legacy_gpt_and_50m_summary.json -Algorithm SHA256
```

### 6.2 冻结证据与本地运行产物映射

| 归档 / 源产物 | 路径与访问方式 | 精确字节数与 SHA-256 校验 |
| :--- | :--- | :--- |
| 冻结证据汇总 JSON（Git 字节锁） | [`legacy_gpt_and_50m_summary.json`](../../evidence/legacy-gpt-and-50m/legacy_gpt_and_50m_summary.json)（清单见 [`README.md`](../../evidence/legacy-gpt-and-50m/README.md)） | `30,532 B` · `c75c320ce60346fca1dcccd2af21e3c7a9fffc8dda619f2e4feb78ffa5bf1f19` |
| `d4-100m` 源 `metrics.jsonl`（本地 `.gitignore`） | `` `runs/d4-100m-20261004-002605/metrics.jsonl` `` | `516,706 B` · `5bdb4604c88308a47abc0ce89247a248b5cfbf8ad89ddcdea71fcfe3e708c8a0` |
| `d4-100m-fp8` 源 `metrics.jsonl`（本地 `.gitignore`） | `` `runs/d4-100m-fp8-20261004-010705/metrics.jsonl` `` | `517,238 B` · `9371d062e6de2eeb87154d0af27722eded84e7f680d3491676e83e50acbf487d` |
| `d12-200m` 源 `metrics.jsonl`（本地 `.gitignore`） | `` `runs/d12-200m-20261008-071607/metrics.jsonl` `` | `1,039,659 B` · `1b7efc4eab22209a9af23e7da1515ce4b8b56e6664530401a580b1131f02a46a` |
