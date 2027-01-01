# `src/legacy/` 旧代模型与 NVRTC 核只读归档

> **目录定位**：本目录只读封存 `Loop-Omni v0.2.x`（50M 极简纯核 / DynPKM）与 `Loop-Omni v0.3.0`（200M 全原生三模态 20B 收官版）的全部旧代模型实现与定制 NVRTC CUDA 核函数（共计 **`5` 个非 `__init__.py` `.py` 文件**）。
> **冻结隔离边界**：
> 1. **只读归档**：除修复阻断历史回归测试运行的极端兼容性问题外，严禁向本目录追加新特性或重构历史算子；
> 2. **严禁反向污染**：现役公共库 [`../loop_omni/README.md`](../loop_omni/README.md) 严格禁止任何静态或动态 `import src.legacy`；历史架构的运行入口统一由顶层兼容层 [`../model.py`](../model.py)（`_build_legacy_model`）与 [`../train.py`](../train.py)（`_run_v3_eval_checks` / `_legacy_kernel_probe`）按需惰性路由。
> **关联实验文档与历史规格**：
> - `50M v0.1–v0.2.1` 实验报告：[`../../docs/experiments/02-loop-omni-50m/v0.1.0-50m-and-v0.2.0-ablation11.md`](../../docs/experiments/02-loop-omni-50m/v0.1.0-50m-and-v0.2.0-ablation11.md) · [`v0.2.0-50m-extrap-and-voi.md`](../../docs/experiments/02-loop-omni-50m/v0.2.0-50m-extrap-and-voi.md) · [`v0.2.1-50m-dynpkm-1.5b.md`](../../docs/experiments/02-loop-omni-50m/v0.2.1-50m-dynpkm-1.5b.md)
> - `200M v0.3.0 20B` 实验报告与归档规格：[`../../docs/experiments/03-loop-omni-v0.3.0/v0.3.0-200m-20b-multimodal.md`](../../docs/experiments/03-loop-omni-v0.3.0/v0.3.0-200m-20b-multimodal.md) · [`../../archived/docs/loop_omni_v0.3.0_spec.md`](../../archived/docs/loop_omni_v0.3.0_spec.md)
> - 上级入口：[`../README.md`](../README.md)

---

## 一、归档模块清单（`5` 个 `.py` 文件）

| 模块 | 所属代际 | 职责与核心内容 | 现役替代模块 | 对应回归测试 |
| :--- | :--- | :--- | :--- | :--- |
| [`loop_omni.py`](loop_omni.py) | `v0.2.0` / `v0.2.1`（50M） | Loop-Omni Arm 7b 极简纯核与 DynPKM 50M 模型族实现（收缩锚点、单相 IsoExpMoE、KDA 序列混合与 VoI 离线校准接口） | [`../loop_omni/models/loop_omni_v4.py`](../loop_omni/models/loop_omni_v4.py) | [`../../test/test_loop_omni.py`](../../test/test_loop_omni.py) |
| [`loop_omni_v3.py`](loop_omni_v3.py) | `v0.3.0`（200M / 20B） | 全原生三模态（文本 + 视觉 + 音频）199M 基座模型实现，完成 `5×RTX 5090` `20.0B tok` 完训（`val_bpb=0.8921`）并暴露四大结构病灶直接催生 `v0.4.0` | [`../loop_omni/models/loop_omni_v4.py`](../loop_omni/models/loop_omni_v4.py) | [`../../test/test_loop_omni_v3.py`](../../test/test_loop_omni_v3.py) · [`../../test/test_ddp_v030_train.py`](../../test/test_ddp_v030_train.py) |
| [`kda_nvrtc.py`](kda_nvrtc.py) | `v0.2.0` / `v0.2.1` | 零外依 NVRTC CUDA C++ 第一代 KDA（Key-Delta Attention）前/反向递归核函数与检查点步长控制 | [`../loop_omni/kernels/kda_plus.py`](../loop_omni/kernels/kda_plus.py) | [`../../test/test_kda_nvrtc.py`](../../test/test_kda_nvrtc.py) · [`../../test/test_pkm_kda_nvrtc.py`](../../test/test_pkm_kda_nvrtc.py) |
| [`kda_plus_nvrtc.py`](kda_plus_nvrtc.py) | `v0.3.0` | 零外依 NVRTC CUDA C++ `v0.3.0` KDA+（Chunkwise Parallel WY）前/反向核模块 | [`../loop_omni/kernels/kda_plus.py`](../loop_omni/kernels/kda_plus.py) | [`../../test/test_v030_kernels.py`](../../test/test_v030_kernels.py) |
| [`slot_mha_nvrtc.py`](slot_mha_nvrtc.py) | `v0.3.0` | 零外依 NVRTC CUDA C++ `v0.3.0` 弹性压槽全 MHA 与共享 MQA 原文微注意核模块 | [`../loop_omni/kernels/slot_mha.py`](../loop_omni/kernels/slot_mha.py) | [`../../test/test_v030_kernels.py`](../../test/test_v030_kernels.py) |

---

## 二、历史配置与回归验证命令

历史训练配置完整留存于 [`../../configs/README.md`](../../configs/README.md) 索引的 `archived/configs/` 目录；复核旧代核函数与模型行为未因新库重构发生破坏，可运行：

```powershell
# CPU + GPU 核验旧代 v0.2.x / v0.3.0 模型与 NVRTC 核回归
$env:RUN_GPU_TESTS="1"; .\.venv\Scripts\pytest.exe -p no:cacheprovider test/test_loop_omni.py test/test_loop_omni_v3.py test/test_kda_nvrtc.py test/test_v030_kernels.py -v
```
