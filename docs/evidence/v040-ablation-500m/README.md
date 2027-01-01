# `Loop-Omni v0.4.0` RTX 5090 `500M` 九臂消融终验冻结证据包（`v040-ablation-500m`）

> **证据定位**：本目录原字节直迁归档 `Loop-Omni v0.4.0`（`200M` 级）在 RTX 5090（单卡及 `2×RTX 5090 DDP`）上完成的全部 **`9` 臂 `500M tok`（`1,907` 步）受控消融 `summary.json`**（合计 `109,855` 字节），覆盖 `ctrl_4k`、`tier1_32k_fixed_l2`、`plan_a` 系列（`32k / 64k / v2 / v3`）、`geo_v4`、`p341` 以及最终封板版本 **`tier1_32k_p341_v2`**（总唯一参 `211,830,213`）。全部 JSON 均以 `shutil.copy2` 保持与本机 `runs/v040_ablation_500m/*/summary.json` 逐字节一致，并受根目录 [`.gitattributes`](../../../.gitattributes) `-text` 字节锁保护。
> **关联文档与源码**：
> - 现行规格与封板总账：[`../../loop_omni_v0.4.0_spec.md`](../../loop_omni_v0.4.0_spec.md) · 版本演进日记：[`../../../CHANGELOG.md`](../../../CHANGELOG.md)
> - 消融评测主脚本与模型源码：[`../../../scripts/run_v040_cloud_ablation.py`](../../../scripts/run_v040_cloud_ablation.py) · [`../../../src/loop_omni_v4.py`](../../../src/loop_omni_v4.py) · [`../../../src/slot_mha_v4_nvrtc.py`](../../../src/slot_mha_v4_nvrtc.py)
> - 对应独立实验长文：[`v0.4.0-500m-tier1-plan-a-evolution.md`](../../experiments/04-loop-omni-v0.4.0/v0.4.0-500m-tier1-plan-a-evolution.md)（前 6 臂与四路审计） · [`v0.4.0-500m-geo-single-pyramid-seal.md`](../../experiments/04-loop-omni-v0.4.0/v0.4.0-500m-geo-single-pyramid-seal.md)（后 3 臂终验与封板总榜）
> - 证据总索引：[`../README.md`](../README.md)

---

## 一、归档清单与字节锁校验（`9` 份原字节 JSON）

| 归档文件 | 精确字节数 | SHA-256 | 原始来源与内容说明 |
| :--- | ---: | :--- | :--- |
| [`ctrl_4k_summary.json`](ctrl_4k_summary.json) | `10,716` | `a2f3004606ae054ac461979741a0d3eb1ba7d7d1e16b08b43b980506d7ff5f29` | `runs/v040_ablation_500m/ctrl_4k/summary.json`（原字节直迁；纯 `4k` 基线对照臂，`212,137,791` 参） |
| [`tier1_32k_fixed_l2_summary.json`](tier1_32k_fixed_l2_summary.json) | `10,800` | `18f1c8bae91d9d48fabfa80a1d113f50abd424fafebe4f0c29a3009fd0073bc3` | `runs/v040_ablation_500m/tier1_32k_fixed_l2/summary.json`（原字节直迁；Tier-1 `32k` 混训 + 定长 `16` 槽 L2 基线） |
| [`tier1_32k_plan_a_summary.json`](tier1_32k_plan_a_summary.json) | `10,789` | `b3ab6826b0bd1561ba60538eb1fdeeb56583b9013c3fd82605eeae8e0da414b2` | `runs/v040_ablation_500m/tier1_32k_plan_a/summary.json`（原字节直迁；Plan A 自适应 L2 初版 `32k`） |
| [`tier1_64k_plan_a_summary.json`](tier1_64k_plan_a_summary.json) | `10,791` | `071bdd6047f4c16666d687eb4351e1953b10968b248c54a64c240f85b493be5c` | `runs/v040_ablation_500m/tier1_64k_plan_a/summary.json`（原字节直迁；Plan A 自适应 L2 初版 `64k`） |
| [`tier1_32k_plan_a_v2_summary.json`](tier1_32k_plan_a_v2_summary.json) | `10,964` | `355d2d839da7fb925d67cfc495d2d39785397fbf1c98b2ad801023c02ad0cd23` | `runs/v040_ablation_500m/tier1_32k_plan_a_v2/summary.json`（原字节直迁；Plan A v2 `F.linear+gather` 提速与 `max_slots=32`） |
| [`tier1_32k_plan_a_v3_summary.json`](tier1_32k_plan_a_v3_summary.json) | `12,246` | `e4a1a29ccd3aaa5c53415cf997d7a0984b38b64ebb6ec902acf2287f51ec6bf7` | `runs/v040_ablation_500m/tier1_32k_plan_a_v3/summary.json`（原字节直迁；Plan A v3 余弦门控 + 物理总量预算 + 对数 PI，四路审计基准） |
| [`tier1_32k_geo_v4_summary.json`](tier1_32k_geo_v4_summary.json) | `14,436` | `67c279134d7f5a7692b5d633f959e7ece16e56b08698c2d8726821c3aa8c1c0b` | `runs/v040_ablation_500m/tier1_32k_geo_v4/summary.json`（原字节直迁；全几何三级金字塔 `GaussMax + VOI`，`212,120,011` 参） |
| [`tier1_32k_p341_summary.json`](tier1_32k_p341_summary.json) | `14,557` | `f105bf7e1af332f853827211e5b195fcb51e8010f9b2d11a71061e2968c96379` | `runs/v040_ablation_500m/tier1_32k_p341/summary.json`（原字节直迁；`3+4+1` 单金字塔 + 步进方差 + `α_loop`，`2×5090 DDP`，`211,830,212` 参） |
| [`tier1_32k_p341_v2_summary.json`](tier1_32k_p341_v2_summary.json) | `14,556` | `cf85859ed1d0844c0a6d885c0b22e74f8cc78aa80615ae6b3ae8674375f7b73e` | `runs/v040_ablation_500m/tier1_32k_p341_v2/summary.json`（原字节直迁；**`v0.4.0` 正式封板终版**，`tanh` 外 `w_depth` + 独立 `b_r0`，`2×5090 DDP`，`211,830,213` 参） |

---

## 二、九臂核心实测快照表（全部直读自上述冻结 JSON）

| 臂代号（演进顺序） | 总参数量 | 卡数 | 墙钟耗时 (`s`) | 峰值显存 (`GiB`) | `val_bpb` | 未见 `64k` `bpb` | `0k..1k` | `32k..64k` | L2 `avg_slots` | `recall@4` | `recall@8` | `tightness_gap` | 4D Pareto 单调 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| `ctrl_4k` | `212,137,791` | `1` | `14,515.0` | `18.098` | `1.2293` | `1.3307` | `1.5123` | `1.3221` | `15.998` | `0.1690` | `0.2627` | `74.051` | `4/4` |
| `tier1_32k_fixed_l2` | `212,137,791` | `1` | `15,092.6` | `17.988` | `1.2609` | `1.1778` | `1.3147` | `1.1673` | `15.998` | `0.1816` | `0.2754` | `75.443` | `4/4` |
| `tier1_32k_plan_a` | `212,137,791` | `1` | `25,386.3` | `18.055` | `1.2593` | `1.1888` | `1.3181` | `1.1791` | `63.882` | `0.1357` | `0.2549` | `91.226` | `4/4` |
| `tier1_64k_plan_a` | `212,137,791` | `1` | `26,146.8` | `24.578` | `1.2631` | `1.1914` | `1.3238` | `1.1804` | `63.866` | `0.1450` | `0.2720` | `100.213` | `4/4` |
| `tier1_32k_plan_a_v2` | `212,137,791` | `1` | `17,996.2` | `17.990` | `1.2649` | `1.1824` | `1.3166` | `1.1717` | `31.979` | `0.1113` | `0.1953` | `84.237` | `4/4` |
| `tier1_32k_plan_a_v3` | `212,137,791` | `1` | `14,401.1` | `18.738` | `1.2768` | `1.1907` | `1.3426` | `1.1779` | `12.122` | `0.0713` | `0.1309` | `45.752` | `4/4` |
| `tier1_32k_geo_v4` | `212,120,011` | `1` | `16,124.9` | `17.844` | `1.2772` | `1.1970` | `1.3405` | `1.1852` | `16.358` | `0.1930` | `0.3036` | `4.420` | `4/4` |
| `tier1_32k_p341` | `211,830,212` | `2` | `6,713.3` | `20.020` | `1.2759` | `1.1874` | `1.3083` | `1.1746` | `17.706` | `0.2716` | `0.4386` | `4.921` | `4/4` |
| **`tier1_32k_p341_v2`（封板）** | **`211,830,213`** | **`2`** | **`6,632.8`** | **`17.998`** | **`1.2749`** | **`1.1841`** | **`1.3026`** | **`1.1710`** | **`16.667`** | **`0.2626`** | **`0.4205`** | **`4.253`** | **`4/4`** |

---

## 三、本地字节完整性校验命令

```powershell
# 核验全部 9 份冻结 JSON 的 SHA-256 哈希
Get-FileHash docs/evidence/v040-ablation-500m/*_summary.json -Algorithm SHA256

# 核验 .gitattributes 字节锁状态（text: unset）
git check-attr -a docs/evidence/v040-ablation-500m/tier1_32k_p341_v2_summary.json
```
