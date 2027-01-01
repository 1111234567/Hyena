# `Loop-Omni v0.5.0-r2` RTX 5090 `50M` 顺序跳步三臂与帕累托补点四臂冻结证据包（`v050-seq-pareto-50m`）

> **证据定位**：本目录原字节直迁归档 `Loop-Omni v0.5.0-r2`（`B = 64` 持续多流、`W = 256` 滚动 TBTT，commit `aa530a7`, `torch 2.8.0+cu128`）在两台 AutoDL 西北区 `1×RTX 5090 32GB` 上完成的全部 **`7` 臂 `50M` 级 `1,200` 步（`19.66M tok/臂`）受控证伪与等带宽帕累托校准 `summary.json`**（合计 `108,575` 字节）：
> - **Round-2 三臂正交拆解**（西北 E `E01机`, `28m 32s`, `¥1.81`）：`seq0_stateless_k1`、`seq1_wide_m4_k1`、`seq2_wide_m4_jump4`（清醒可训参对齐 `arm1_stateless = 46,753,511` 在 `±0.08%` 内）；
> - **帕累托前沿等带宽补点四臂**（西北 D `D32机`, `44m 00s`, `¥2.59`）：`seq0_ultra_d075`、`seq0_fast_d13`、`seq2_k15_46m`、`seq2_bigcore_isobw`（精确校准 `8.7M / 11.6M / 18.3M` 单 token 非词表 HBM 搬运量，与首轮 `4` 臂共同构成同掩码 `full_tokens = 104,447 / body_tokens = 104,029` 的完整 **`11` 臂帕累托基准**）。
>
> 全部 `7` 份 JSON 均以 `shutil.copy2` 保持与本机 `` `runs/ablate_v050_seq_50m/v050_seq_50m_3arm_aa530a7/*/summary.json` `` 及 `` `runs/ablate_v050_seq_pareto_50m/v050_seq_pareto_4arm_aa530a7/*/summary.json` `` 逐字节一致、通过严格零 `NaN` 校验，并受根目录 [`.gitattributes`](../../../.gitattributes) `-text` 字节锁保护（七臂终盘权重 `` `step_001200.pt` `` 留存于西北 E / D AutoFS，不入 Git）。
>
> **核心实测与帕累托裁决**：
> 1. **`seq0_stateless_k1` 硬 GO 并刷新 50M 全史第一**：`val_bpb_body = 1.9980`（首次破 `2.00`，胜 `arm1_stateless 2.0049` `-0.0069 bpb`、胜 `v0.4.0 2.0680` `-0.0700 bpb`），`rare_val_bpb = 1.4904` 全场第一，`niah_2hop R1→R4 = +0.3057`；解耦 `u_0` 后真 `R = 0` 首次激活（`r0_frac_vis/aud = 100%`, `r0_frac_text = 9.33%`），`b=1` 达 `46.85 tok/s`（`arm1` 的 `1.91×`），`ckpt=none` 峰值显存仅 `7.00 GiB`。
> 2. **`seq0` 族通杀 11 臂算力轴与 HBM 访存带宽轴**：`seq0_ultra_d075`（`dep=0.80, r0_txt=20.45%, HBM=8.74M, 17.5 MF`）打出 `2.0366 bpb`、`79.34 tok/s` 与全 11 臂最高 `longbook_carry = +0.009422`；同 `11.6M` 搬运下 `seq0_fast_d13`（`2.0336`）碾压 `seq2_wide_m4_jump4`（`2.2065`, `-0.1729 bpb`）。
> 3. **彻底证伪当前 `seq1` 与 `seq2` 接法**：`seq1_wide_m4_k1` 拿 `3.76×` 算力与 `1.29×` 带宽反输 `+0.0463 bpb` 且 `2-hop = -0.0165`（`MicroCoda2L` 残差绕过 Core）；`seq2_bigcore_isobw` 把 Core MoE 翻倍至 `59.37M`（精确对齐 `seq0` 的 `18.3M` HBM 带宽）后 `val_bpb_body = 2.2079` 较原版 `2.2065` **零收益**，铁证 `64%` 跳步内词吃 0 层 `x_embed` 绕过 Prelude+Core 已将 loss 地板焊死在 `2.20`。
>
> **关联文档与源码**：
> - 对应独立实验长文：[`v0.5.0-r2-seq-jump-and-pareto-50m.md`](../../experiments/05-loop-omni-v0.5.0/v0.5.0-r2-seq-jump-and-pareto-50m.md)
> - 首轮四臂对照与演进路线：[`../v050-ablation-50m/README.md`](../v050-ablation-50m/README.md) · [`../../roadmap-v0.5.0-and-rl.md`](../../roadmap-v0.5.0-and-rl.md) · [`../../../CHANGELOG.md`](../../../CHANGELOG.md)
> - 消融脚本与核心源码：[`../../../scripts/ablate_v050_seq_50m.py`](../../../scripts/ablate_v050_seq_50m.py) · [`../../../scripts/ablate_v050_seq_pareto_50m.py`](../../../scripts/ablate_v050_seq_pareto_50m.py) · [`../../../src/loop_omni/models/loop_omni_v5_seq.py`](../../../src/loop_omni/models/loop_omni_v5_seq.py) · [`../../../src/loop_omni/kernels/kda_ragged.py`](../../../src/loop_omni/kernels/kda_ragged.py) · [`../../../src/loop_omni/nn/stream_pyramid.py`](../../../src/loop_omni/nn/stream_pyramid.py)
> - 证据总索引：[`../README.md`](../README.md)

---

## 一、归档清单与字节锁校验（`7` 份原字节 JSON，合计 `108,575 B`）

| 归档文件 | 精确字节数 | SHA-256 | 原始来源与实验角色 |
| :--- | ---: | :--- | :--- |
| [`seq0_stateless_k1_summary.json`](seq0_stateless_k1_summary.json) | `15,421` | `d6f1b2596788d5ad8c20dcdb35149182253bbbdc158d90bcaec551e163d5bd4f` | `` `runs/ablate_v050_seq_50m/v050_seq_50m_3arm_aa530a7/seq0_stateless_k1/summary.json` ``（**硬 GO 新冠军**：`4L Prelude + 解耦 r0 4L 无态 Core + 1L 无态 Coda`，`46,716,115` 参，`body=1.9980`） |
| [`seq1_wide_m4_k1_summary.json`](seq1_wide_m4_k1_summary.json) | `15,451` | `227819784227ce5a8ed9684ac6f080fdecf70e42bcba360bbef06a8cdaa47758` | `` `runs/ablate_v050_seq_50m/v050_seq_50m_3arm_aa530a7/seq1_wide_m4_k1/summary.json` ``（**四维支配淘汰**：`TokenExpander(1→4) + 4L 宽 Core (M=4) + MicroCoda2L, K=1`，`46,782,027` 参，`3.76×` 算力反输） |
| [`seq2_wide_m4_jump4_summary.json`](seq2_wide_m4_jump4_summary.json) | `15,574` | `c7ea2cb345a26e7e5187248b20205bee64877adfde9453085b1a35672252f42d` | `` `runs/ablate_v050_seq_50m/v050_seq_50m_3arm_aa530a7/seq2_wide_m4_jump4/summary.json` ``（顺序预测熵跳步 `K_max=4, K_target=2.5`，`46,782,795` 参，`b1=86.66 tok/s`，`body=2.2065`） |
| [`seq0_ultra_d075_summary.json`](seq0_ultra_d075_summary.json) | `15,465` | `e3fb13857b1fb15409f4e5fbdcdfa79b66cbd158ac0d8e59587ddade98dd4ead` | `` `runs/ablate_v050_seq_pareto_50m/v050_seq_pareto_4arm_aa530a7/seq0_ultra_d075/summary.json` ``（帕累托低带宽点：`seq0` 压 `loop_target_depth=0.75`，`HBM=8.74M` 对齐 `arm2a/2b`，`body=2.0366`、`79.34 tok/s`） |
| [`seq0_fast_d13_summary.json`](seq0_fast_d13_summary.json) | `15,454` | `523e31857ecd9579098ae33edb654b2fb1e720e50f9f9a91575c968618b7805c` | `` `runs/ablate_v050_seq_pareto_50m/v050_seq_pareto_4arm_aa530a7/seq0_fast_d13/summary.json` ``（帕累托中带宽点：`seq0` 压 `loop_target_depth=1.30`，`HBM=11.55M` 精准对齐 `seq2`，`body=2.0336`） |
| [`seq2_k15_46m_summary.json`](seq2_k15_46m_summary.json) | `15,561` | `26061fbc3efb247897dd66fc1dfb661d908f7e480b90a56a363ba9ed2cc9d784` | `` `runs/ablate_v050_seq_pareto_50m/v050_seq_pareto_4arm_aa530a7/seq2_k15_46m/summary.json` ``（帕累托退火点：`seq2` 降 `jump_target_k=1.50`，`46,782,795` 参，`HBM=17.49M`，`body=2.1623`） |
| [`seq2_bigcore_isobw_summary.json`](seq2_bigcore_isobw_summary.json) | `15,649` | `f17da2bef8d05c2007017ddb069d6e788481f841af16d36dd63de1269e2b8657` | `` `runs/ablate_v050_seq_pareto_50m/v050_seq_pareto_4arm_aa530a7/seq2_bigcore_isobw/summary.json` ``（等带宽大核证伪点：`seq2` Core MoE 翻倍 `s1536/r256/c8`，`59,365,707` 参，`HBM=18.27M` 对齐 `seq0`，`body=2.2079` 零增益） |

---

## 二、七臂 1,200 步核心实测快照表（全部直读自上述冻结 JSON）

| 实验臂 | 清醒总参 | 训练耗时 (`s`) | 峰值显存 (`GiB`, alloc/res) | `val_bpb` (full / body) | `rare_bpb` | `copy_real32` (`acc`) | `niah_2hop` (`R1→R4`) | `longbook_carry` | `dep_txt / r0_txt / K_val` | `b1` 解码 (`tok/s`, `k_b1`) | 终裁 |
| :--- | ---: | ---: | :---: | :---: | ---: | :---: | :---: | ---: | :---: | :---: | :---: |
| **`seq0_stateless_k1`** | **`46,716,115`** | `348.11` | `7.00 / 8.21` | **`2.0006 / 1.9980`** | **`1.4904`** | **`4.7957` (`31.47%`)** | **`+0.3057`** | `+0.005962` | `2.54 / 9.33% / 1.00` | `46.85` (`1.00`) | **GO (新冠军)** |
| **`seq0_fast_d13`** | `46,716,115` | **`288.43`** | `5.22 / 6.50` | `2.0361 / 2.0336` | `1.5141` | `5.3504` (`24.33%`) | `+0.0224` | `+0.007650` | `1.30 / 10.77% / 1.00` | `67.67` (`1.00`) | **前沿 (11.6M)** |
| **`seq0_ultra_d075`** | `46,716,115` | `317.88` | **`4.63 / 5.91`** | `2.0391 / 2.0366` | `1.5151` | `5.3075` (`24.33%`) | `+0.0000` | **`+0.009422`** | `0.80 / 20.45% / 1.00` | `79.34` (`1.00`) | **前沿 (8.7M)** |
| `seq1_wide_m4_k1` | `46,782,027` | `422.09` | `23.92 / 24.28` | `2.0468 / 2.0443` | `1.5240` | `5.3185` (`25.67%`) | `-0.0165` | `+0.007059` | `2.74 / 18.10% / 1.00` | `36.73` (`1.00`) | **KILL (四维支配)** |
| `seq2_wide_m4_jump4` | `46,782,795` | `758.12` | `26.34 / 26.58` | `2.2085 / 2.2065` | `1.6206` | `6.0884` (`18.08%`) | `+0.1119` | `+0.002488` | `3.07 / 4.79% / 2.74` | `86.66` (`3.76`) | **HBM/FLOP 支配** |
| `seq2_k15_46m` | `46,782,795` | `807.47` | `26.33 / 26.58` | `2.1644 / 2.1623` | `1.6203` | `5.8295` (`18.75%`) | `+0.0124` | `+0.004365` | `3.05 / 6.23% / 1.58` | `32.50` (`1.11`) | **KILL (四维支配)** |
| `seq2_bigcore_isobw` | `59,365,707` | `893.50` | `8.24 / 8.51` | `2.2099 / 2.2079` | `1.6297` | `6.1716` (`17.19%`) | `+0.0803` | `+0.003416` | `2.99 / 6.44% / 2.76` | **`90.08`** (`3.76`) | **HBM/FLOP 支配** |

---

## 三、本地字节完整性校验命令

```powershell
# 核验全部 7 份冻结 JSON 的 SHA-256 哈希
Get-FileHash docs/evidence/v050-seq-pareto-50m/*_summary.json -Algorithm SHA256

# 核验 .gitattributes 字节锁状态（确认输出 text: unset）
git check-attr -a docs/evidence/v050-seq-pareto-50m/seq0_stateless_k1_summary.json
```
