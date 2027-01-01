# `Loop-Omni v0.4.0` Wave 1 / Wave 2 效率与睡眠先验消融冻结证据包（`v040-efficiency-wave1-wave2`）

> **证据定位**：本目录原字节直迁抢救并冻结归档 `Loop-Omni v0.4.0` 50M 效率与先验消融的全部 **`6` 份原始实测 JSON**（合计 `139,589` 字节）：包含 `runs/ablate_v040_efficiency/` 下的 **`11` 臂 `1,500` 步严格对照**、RTX 4060 Ti 空闲测速基准、睡眠先验对照（`S0_random_sleep` vs `S1_handwritten_surprise`）与 `COMBO_w2` 睡眠核验，以及正版 Kimi Linear `KDA+` 修复后 `runs/ablate_v040_kda_fixed/` 下的 **`3` 臂复验**与睡眠核验。全部文件以 `shutil.copy2` 保持逐字节一致，并受 [`.gitattributes`](../../../.gitattributes) `-text` 字节锁保护。
> **关联文档与源码**：
> - 先验初始化与优化器源码：[`../../../src/init_priors.py`](../../../src/init_priors.py) · [`../../../src/optim.py`](../../../src/optim.py) · [`../../../src/sleep_v4.py`](../../../src/sleep_v4.py) · [`../../../src/loop_omni_v4.py`](../../../src/loop_omni_v4.py)
> - 对应独立实验长文：[`v0.4.0-wave1-wave2-efficiency-and-kda.md`](../../experiments/04-loop-omni-v0.4.0/v0.4.0-wave1-wave2-efficiency-and-kda.md) · [`v0.4.0-phase3a-sleep-teacher-jvp.md`](../../experiments/04-loop-omni-v0.4.0/v0.4.0-phase3a-sleep-teacher-jvp.md)
> - 证据总索引：[`../README.md`](../README.md)

---

## 一、归档清单与字节锁校验（`6` 份原字节 JSON）

| 归档文件 | 精确字节数 | SHA-256 | 原始来源与内容说明 |
| :--- | ---: | :--- | :--- |
| [`wave1_summary.json`](wave1_summary.json) | `96,684` | `5369a5946178b4d1086b7fb567ac751cb2d6392ede112c56a841a4b5d0542f52` | `runs/ablate_v040_efficiency/summary.json`（原字节直迁；Wave 1/2 11 臂 `1,500` 步全指标、等数据/等时间评估与曲线） |
| [`idle_speed_bench.json`](idle_speed_bench.json) | `5,805` | `af23afdf4de5dcc4abb2fdad00560694f204c8a4e9443c281f5880b01986adf6` | `runs/ablate_v040_efficiency/idle_speed_bench.json`（原字节直迁；RTX 4060 Ti `ckpt_mode=deep3` 30 步空闲稳态吞吐基准与 200M 等效折算） |
| [`sleep_prior_result.json`](sleep_prior_result.json) | `2,107` | `6bd8915c894ef7a8229c6641b871ef55b88e455f85dcde2c112dafe2ef6a9299` | `runs/ablate_v040_efficiency/sleep_prior_result.json`（原字节直迁；30 步睡眠先验对照 `S0_random_sleep` vs `S1_handwritten_surprise`） |
| [`wave1_combo_sleep_check.json`](wave1_combo_sleep_check.json) | `1,629` | `601f37c1b2b6477c8713e6cce514b2601902f596be979c07128295bfd30382da` | `runs/ablate_v040_efficiency/combo_sleep_check.json`（原字节直迁；Wave 1 `COMBO_w2` 10 步 `S0_vanilla` 睡眠闭环核验） |
| [`kda_fixed_summary.json`](kda_fixed_summary.json) | `32,046` | `4c498351f9e553f07f92f26cf2988a04347eff6c352fa83072092f2fbeb42017` | `runs/ablate_v040_kda_fixed/summary.json`（原字节直迁；正版 KDA+ 修复后 `B0` / `A4_tbtt` / `COMBO_w2` 3 臂 `1,500` 步复验） |
| [`kda_fixed_combo_sleep_check.json`](kda_fixed_combo_sleep_check.json) | `1,318` | `804da284595fac9b7b1cbe9a36d291d98c1d240f2a7825a92845c812f83d7ed1` | `runs/ablate_v040_kda_fixed/combo_sleep_check.json`（原字节直迁；正版 KDA+ 修复版 `COMBO_w2` 10 步 `S0_vanilla` 睡眠闭环核验） |

---

## 二、核心实测快照汇总

### 2.1 Wave 1/2 50M `1,500` 步 11 臂对照（[`wave1_summary.json`](wave1_summary.json)）

| 臂名 | `final_eval.val_bpb`（等数据） | `wall_matched_eval.val_bpb`（等时间） | `train_wall_s` (`s`) | 均吞吐 (`tok/s`) | 峰值显存 (`GiB`) | 末 20 步训练 loss |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `B0`（基线） | `1.8803` | `1.8803` | `1,804.07` | `13,622.5` | `3.412` | `5.3339` |
| `A0_copy` | `1.8005` | `1.8031` | `1,857.69` | `13,229.3` | `3.428` | `5.1541` |
| `A0_stat` | `1.8287` | `1.8495` | `2,000.49` | `12,285.0` | `3.191` | `5.2332` |
| `A0_decay_only` | `1.8781` | `2.0903` | `2,743.46` | `8,958.0` | `3.424` | `5.3331` |
| `A1_polar_only` | `1.8781` | `2.1160` | `2,773.11` | `8,862.3` | `3.430` | `5.3311` |
| `A1a_opt` | `1.9797` | `2.1839` | `2,688.64` | `9,140.7` | `3.545` | `5.6700` |
| `A2_pareto` | `1.8740` | `2.1559` | `2,898.44` | `8,479.1` | `3.416` | `5.3372` |
| `A3_latent` | `1.8827` | `2.1513` | `2,780.20` | `8,839.7` | `3.943` | `5.3409` |
| `A4_tbtt` | `1.8082` | `2.0634` | `2,864.23` | `8,580.3` | `3.459` | `5.1303` |
| `A4_multilane_reset` | `1.8116` | `2.0820` | `2,990.49` | `8,218.1` | `3.469` | `5.1439` |
| **`COMBO_w2`** | **`1.7583`** | **`1.7827`** | **`1,958.03`** | **`12,551.4`** | **`3.189`** | **`4.9048`** |

### 2.2 正版 KDA+ 修复后 3 臂复验（[`kda_fixed_summary.json`](kda_fixed_summary.json)）

| 臂名 | `final_eval.val_bpb`（等数据） | `wall_matched_eval.val_bpb`（等时间） | `train_wall_s` (`s`) | 均吞吐 (`tok/s`) | 峰值显存 (`GiB`) | 末 20 步训练 loss |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `B0`（KDA+ 修复基线） | `1.8814` | `1.8814` | `2,215.98` | `11,090.3` | `3.426` | `5.3674` |
| `A4_tbtt` | `1.8212` | `1.9983` | `3,328.20` | `7,384.2` | `3.441` | `5.1569` |
| **`COMBO_w2`** | **`1.7489`** | **`1.8158`** | **`2,482.24`** | **`9,900.7`** | **`3.488`** | **`4.8867`** |

### 2.3 空闲测速与睡眠先验对照快照

- **空闲测速（[`idle_speed_bench.json`](idle_speed_bench.json)，RTX 4060 Ti `deep3` 30 步）**：`B0` `1,099.48 ms/步`（`14,901.6 tok/s`）、`A1_polar_only` `1,081.35 ms/步`（`1.0168×`）、`A2_pareto` `1,106.54 ms/步`（`0.9936×`）、`A4_tbtt` `1,148.19 ms/步`（`0.9576×`）、`COMBO_w2_actual_ckpt` `1,170.12 ms/步`（`0.9396×`，200M 等效时间比 `1.0867`）。
- **睡眠先验 30 步对照（[`sleep_prior_result.json`](sleep_prior_result.json)）**：无手工启发式的 `S0_random_sleep` 终局 `val_x2_gain_nats = +0.01642`、`val_old_drift_nats = -0.00244`、净分 **`+0.01886 nats`**，大幅碾压手工惊奇度先验 `S1_handwritten_surprise`（终局净分 **`+0.00089 nats`**，证伪手工惊奇度先验）。
- **`COMBO_w2` 睡眠核验（10 步 `S0_vanilla`）**：Wave 1 版（[`wave1_combo_sleep_check.json`](wave1_combo_sleep_check.json)）净分由 `+0.00731 → +0.01545 nats`（`val_old_drift = -0.00325`）；正版 KDA+ 修复版（[`kda_fixed_combo_sleep_check.json`](kda_fixed_combo_sleep_check.json)）净分由 `+0.00693 → +0.01172 nats`（`val_old_drift = -0.00205`），均保持正向记忆增益与负旧域漂移。

---

## 三、本地字节完整性校验命令

```powershell
# 核验本目录全部 6 份冻结 JSON 的 SHA-256 哈希
Get-FileHash docs/evidence/v040-efficiency-wave1-wave2/*.json -Algorithm SHA256
```
