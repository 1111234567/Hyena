# `Loop-Omni v0.5.0` RTX 5090 `50M` 四臂证伪消融冻结证据包（`v050-ablation-50m`）

> **证据定位**：本目录原字节直迁归档 `Loop-Omni v0.5.0` 首轮在 AutoDL 北京 B1 `408机`（`1×RTX 5090 32GB`, commit `78c7230`, `torch 2.8.0+cu128`）上完成的全部 **`4` 臂 `50M` 级 `1,200` 步（`19.66M tok/臂`）受控证伪消融 `summary.json`**（合计 `57,483` 字节，总训练耗时 `31m 22s`，算力总成本 `¥1.82`），覆盖 `arm0_v040`、`arm1_stateless`、`arm2a_fixed44` 与 `arm2b_dyn_km`（四臂清醒可训参对齐 `46.74M ± 0.20%`，验证集 `val_bpb` 掩码 `full_tokens = 104,447 / body_tokens = 104,029` 四臂逐位恒等）。全部 JSON 均以 `shutil.copy2` 保持与本机 `` `runs/ablate_v050_50m/v050_50m_4arm_78c7230/*/summary.json` `` 逐字节一致、通过严格零 `NaN` 校验，并受根目录 [`.gitattributes`](../../../.gitattributes) `-text` 字节锁保护（四臂终盘权重 `` `step_001200.pt` `` 留存于北京 B1 AutoFS，不入 Git）。
> **核心证伪裁决**：**`arm1_stateless`（去 Core 全部跨时态 `KDA+` 状态，升级 `4L Prelude + 4L 无态 Core + 1L Coda`）硬 GO**，以 `val_bpb_body = 2.0049` 全面反杀 `arm0_v040`（`2.0680`, **`-0.0631 bpb`**）、`longbook_carry_gain` 达 `2.47×`、`niah_2hop R1→R4` 增益 `+32.5%`、训练提速 `21.6%` 且省显存 `20.7%`；**`arm2a_fixed44`（`2.2633`）与 `arm2b_dyn_km`（`2.2689`）触发硬 KILL**（`b1_bench` 实测确达 `2.14× / 2.09×`，但因输入端强制 `K=4` 切块多词共用且 `MicroCoda2L` 吃 0 层 `x_embed`，致使 `val_bpb_body` 恶化 `+0.258 / +0.264 bpb`、2-hop 深度增益归零）；同时实锤四臂全员 `r0_frac = 0.0` 的门控耦合真凶（`SplitLoopGate` 将高正 `b_ctrl_loop` 直接耦合加进 `u_0`），由此确立去输入切块的 `v0.5.0-r2` 收敛路线。
> **关联文档与源码**：
> - 对应独立实验长文：[`v0.5.0-design-and-post-core-oracle.md`](../../experiments/05-loop-omni-v0.5.0/v0.5.0-design-and-post-core-oracle.md)（含 §7 全量实测终榜与根因复盘）
> - 演进路线与版本日记：[`../../roadmap-v0.5.0-and-rl.md`](../../roadmap-v0.5.0-and-rl.md) · [`../../../CHANGELOG.md`](../../../CHANGELOG.md)
> - 证伪脚本与核心源码：[`../../../scripts/ablate_v050_50m.py`](../../../scripts/ablate_v050_50m.py) · [`../../../src/loop_omni/models/loop_omni_v5.py`](../../../src/loop_omni/models/loop_omni_v5.py) · [`../../../src/loop_omni/nn/packer.py`](../../../src/loop_omni/nn/packer.py)
> - 证据总索引：[`../README.md`](../README.md)

---

## 一、归档清单与字节锁校验（`4` 份原字节 JSON）

| 归档文件 | 精确字节数 | SHA-256 | 原始来源与内容说明 |
| :--- | ---: | :--- | :--- |
| [`arm0_v040_summary.json`](arm0_v040_summary.json) | `13,866` | `6357d4a596b14bd3ad243e64ea48e9049208e18ba9db5d5187801596efe48982` | `` `runs/ablate_v050_50m/v050_50m_4arm_78c7230/arm0_v040/summary.json` ``（原字节直迁；封板 `v0.4.0` 50M 基线臂，`3+4+1` 单金字塔，清醒 `46,735,119` 参 / 含冻结睡眠 `49,694,237` 参） |
| [`arm1_stateless_summary.json`](arm1_stateless_summary.json) | `14,231` | `45a527e3e2443213933fbc2b02bd01ebf0cbac1dbaeceacc9f57335ba1947582` | `` `runs/ablate_v050_50m/v050_50m_4arm_78c7230/arm1_stateless/summary.json` ``（原字节直迁；**硬 GO 胜出臂**：`4L Prelude + 4L 无跨时态 Core + 1L Coda`，`46,753,511` 参） |
| [`arm2a_fixed44_summary.json`](arm2a_fixed44_summary.json) | `14,676` | `ec0a53575ae794246ef473cff2b05dc5ecb833f5b546b0e94c8a4de4ed368771` | `` `runs/ablate_v050_50m/v050_50m_4arm_78c7230/arm2a_fixed44/summary.json` ``（原字节直迁；触发硬 KILL：输入端强制固定 `K=4, M=4` 打包宽流核 + `MicroCoda2L`，`46,784,847` 参） |
| [`arm2b_dyn_km_summary.json`](arm2b_dyn_km_summary.json) | `14,710` | `64aa56160b755426ad9777fd45d993e8e583fc3be51dd4e4f876b615d3fe0417` | `` `runs/ablate_v050_50m/v050_50m_4arm_78c7230/arm2b_dyn_km/summary.json` ``（原字节直迁；触发硬 KILL：输入端强制 Route B2 动态 $K$ + `WidthGate` 动态 $M$ + `MicroCoda2L`，`46,827,258` 参） |

---

## 二、四臂 1,200 步核心实测快照表（全部直读自上述冻结 JSON）

| 实验臂 | 清醒总参 | 训练耗时 (`s`) | 峰值显存 (`GiB`, alloc/res) | `val_bpb` (full / body) | `rare_bpb` | `copy_real32` (`acc`) | `copy_gap24` (`acc`) | `niah_2hop` (`R1→R4` 增益) | `longbook_carry` 增益 | `b1` 解码 (`tok/s`) | 活跃权重 (`BF16 MB/tok`) | 终裁 |
| :--- | ---: | ---: | :---: | :---: | ---: | :---: | :---: | :---: | ---: | ---: | ---: | :---: |
| `arm0_v040` | `46,735,119` | `379.38` | `11.79 / 11.86` | `2.0706 / 2.0680` | `1.5329` | `4.8729` (`29.69%`) | `11.6351` (`0.00%`) | `11.8711` (`+0.2300`) | `+0.003040` | `26.77` | `78.23` | 基线 |
| **`arm1_stateless`** | **`46,753,511`** | **`297.26`** | **`9.35 / 9.40`** | **`2.0079 / 2.0049`** | **`1.4926`** | **`4.6040` (`34.38%`)** | **`9.8695` (`2.08%`)** | **`11.8155` (`+0.3048`)** | **`+0.007504`** | `24.54` | `78.88` | **GO** |
| `arm2a_fixed44` | `46,784,847` | `513.87` | `11.09 / 11.40` | `2.2652 / 2.2633` | `1.6757` | `5.6020` (`21.20%`) | `11.9684` (`0.00%`) | `12.6113` (`-0.0349`) | `+0.001567` | **`57.28`** | **`46.46`** | **KILL** |
| `arm2b_dyn_km` | `46,827,258` | `561.37` | `13.47 / 13.75` | `2.2708 / 2.2689` | `1.6830` | `5.5933` (`20.31%`) | `12.0459` (`0.00%`) | `12.5595` (`+0.0016`) | `+0.002178` | `55.87` | `46.79` | **KILL** |

---

## 三、本地字节完整性校验命令

```powershell
# 核验全部 4 份冻结 JSON 的 SHA-256 哈希
Get-FileHash docs/evidence/v050-ablation-50m/*_summary.json -Algorithm SHA256

# 核验 .gitattributes 字节锁状态（确认输出 text: unset）
git check-attr -a docs/evidence/v050-ablation-50m/arm1_stateless_summary.json
```
