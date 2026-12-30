#!/usr/bin/env bash
# ==============================================================================
# Loop-Omni v0.3.0 (200M / 50B) AutoDL 8× RTX 5090 (sm_120) 一键开训 / 续训脚本
#
# 硬件锁定与最佳实践：
#   - 目标硬件: AutoDL 8× RTX 5090 (sm_120, 8×32GB=256GB, PCIe 无 NVLink)
#   - 自适应 1–8×5090 / N×5090 自由切换续训（自动探测 nvidia-smi GPU 数，亦可通过 --nproc 覆盖）
#   - 强制单机 PCIe DDP（NCCL_IB_DISABLE=1, gradient_as_bucket_view=True, bucket_cap_mb=64）
#   - 启动 torchrun 前由【单进程】预编译 sm_120 .cubin / PTX 缓存，严防 8 卡并发写崩缓存
#   - 开训前强制校验证据链 mix_manifest.json -> gate_passed: true
#   - 自动防范 AutoDL 30GB 系统盘爆满（优先落盘 /root/autodl-tmp/runs 并输出清理提示）
#
# WSD 扩窗续训示例 (4k -> 16k/32k -> 5B):
#   1) 4k 主训（WSD 平台期自动保存 plateau_step_XXXXXX.pt 与周期 step_XXXXXX.pt）:
#      bash scripts/autodl_launch_8x5090.sh --config archived/configs/loop-omni-200m-v0.3.0-50b.json
#   2) 断点续训（保持原配置继续，或延长 total_tokens 进退火段）:
#      bash scripts/autodl_launch_8x5090.sh --resume --run-dir /root/autodl-tmp/runs/loop-omni-200m-v0.3.0-50b-xxxx
#   3) WSD 平台期扩窗 (4k -> 16k/32k): 修改 run_dir/intent.json 中 sequence_len/total_tokens
#      与 micro_batch_size 后调用 --resume --run-dir ...（确保使用微批适配新窗口）。
# ==============================================================================
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
cd "${REPO_ROOT}"

CONFIG_PATH="archived/configs/loop-omni-200m-v0.3.0-50b.json"
RESUME=0
RUN_DIR=""
if [[ -d "/root/autodl-tmp" ]]; then
  RUNS_DIR="/root/autodl-tmp/runs"
else
  RUNS_DIR="${REPO_ROOT}/runs"
fi
NPROC=""
MAX_STEPS=""
MICRO_BATCH_SIZE=""
BATCH_TOKENS=""
SKIP_PRECOMPILE=0
SKIP_DATA_GATE=0
DRY_RUN=0
EXTRA_ARGS=()

usage() {
  cat <<'EOF'
用法: bash scripts/autodl_launch_8x5090.sh [选项] [-- 透传给 src.train 的额外参数]

选项:
  --config PATH            训练配置 JSON (默认: archived/configs/loop-omni-200m-v0.3.0-50b.json)
  --resume                 从 --run-dir 最新检查点断点续训 (与 --config 互斥)
  --run-dir DIR            显式指定 run 目录 (--resume 时必填)
  --runs-dir DIR           run 根目录 (默认优先 /root/autodl-tmp/runs)
  --nproc N                每机进程/GPU 数 (默认自动探测，8×5090 为 8，4×5090 为 4)
  --max-steps N            截断步数 (试跑/排障用)
  --micro-batch-size N     覆盖单卡 micro_batch_size (支持 --resume 扩窗切换)
  --batch-tokens N         覆盖全局 batch_tokens (默认自动读取配置并在多卡非整除时自动对齐)
  --skip-precompile        跳过单进程 NVRTC .cubin 预编译检查
  --skip-data-gate         跳过 mix_manifest.json 校验 (仅纯文本 raw/toy 测试用)
  --dry-run                仅跑硬件/缓存/门禁自检并打印 torchrun 命令，不启动训练
  -h, --help               显示帮助
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --config) CONFIG_PATH="$2"; shift 2 ;;
    --resume) RESUME=1; shift ;;
    --run-dir) RUN_DIR="$2"; shift 2 ;;
    --runs-dir) RUNS_DIR="$2"; shift 2 ;;
    --nproc) NPROC="$2"; shift 2 ;;
    --max-steps) MAX_STEPS="$2"; shift 2 ;;
    --micro-batch-size) MICRO_BATCH_SIZE="$2"; shift 2 ;;
    --batch-tokens) BATCH_TOKENS="$2"; shift 2 ;;
    --skip-precompile) SKIP_PRECOMPILE=1; shift ;;
    --skip-data-gate) SKIP_DATA_GATE=1; shift ;;
    --dry-run) DRY_RUN=1; shift ;;
    --) shift; EXTRA_ARGS+=("$@"); break ;;
    -h|--help) usage; exit 0 ;;
    *) EXTRA_ARGS+=("$1"); shift ;;
  esac
done

log() { echo "[autodl-5090 $(date '+%H:%M:%S')] $*"; }

if [[ "${RESUME}" == "1" && -z "${RUN_DIR}" ]]; then
  echo "[错误] --resume 必须同时提供 --run-dir" >&2
  exit 2
fi

# 1. 激活环境
if [[ -f "${REPO_ROOT}/.venv/bin/activate" ]]; then
  # shellcheck disable=SC1091
  source "${REPO_ROOT}/.venv/bin/activate"
elif [[ -f "/root/miniconda3/etc/profile.d/conda.sh" ]]; then
  # shellcheck disable=SC1091
  source "/root/miniconda3/etc/profile.d/conda.sh"
  conda activate base || true
fi

if command -v python >/dev/null 2>&1; then
  PYTHON_BIN="python"
elif command -v python3 >/dev/null 2>&1; then
  PYTHON_BIN="python3"
else
  echo "[错误] 未找到 python / python3" >&2
  exit 1
fi
TORCHRUN_BIN="$(command -v torchrun || echo "${PYTHON_BIN} -m torch.distributed.run")"

# 2. GPU 与显存 / NCCL 拓扑探测（自适配 8×5090 或 4×5090）
if [[ -z "${NPROC}" ]]; then
  if command -v nvidia-smi >/dev/null 2>&1; then
    NPROC=$(nvidia-smi --query-gpu=index --format=csv,noheader | wc -l | tr -d ' ')
  else
    NPROC=1
  fi
fi
if [[ -z "${NPROC}" || "${NPROC}" -lt 1 ]]; then
  NPROC=1
fi

log "检测到 GPU 数量: ${NPROC} | Python: $(command -v "${PYTHON_BIN}")"
if command -v nvidia-smi >/dev/null 2>&1; then
  nvidia-smi --query-gpu=index,name,memory.total,memory.free,compute_cap --format=csv,noheader
  log "PCIe / P2P 拓扑矩阵:"
  nvidia-smi topo -m || true
fi

# 3. AutoDL 8× RTX 5090 (PCIe 无 NVLink) 强制环境变量
export NCCL_IB_DISABLE="${NCCL_IB_DISABLE:-1}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}"
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
export TORCH_NCCL_ASYNC_ERROR_HANDLING="${TORCH_NCCL_ASYNC_ERROR_HANDLING:-1}"
export TORCH_NCCL_TIMEOUT_SEC="${TORCH_NCCL_TIMEOUT_SEC:-300}"
export CUDA_DEVICE_ORDER="${CUDA_DEVICE_ORDER:-PCI_BUS_ID}"
# 若在无 NVLink PCIe 拓扑上遇到特定驱动 P2P 卡顿，可手动 export NCCL_P2P_DISABLE=1
log "NCCL_IB_DISABLE=${NCCL_IB_DISABLE} OMP_NUM_THREADS=${OMP_NUM_THREADS} PYTORCH_CUDA_ALLOC_CONF=${PYTORCH_CUDA_ALLOC_CONF} TORCH_NCCL_TIMEOUT_SEC=${TORCH_NCCL_TIMEOUT_SEC}"

# 4. 防满盘检查与目录提示（AutoDL 系统盘 / 通常仅 30GB）
mkdir -p "${RUNS_DIR}"
ROOT_AVAIL_GB=$(df -Pk "${REPO_ROOT}" | awk 'NR==2 {print int($4/1024/1024)}')
RUNS_AVAIL_GB=$(df -Pk "${RUNS_DIR}" | awk 'NR==2 {print int($4/1024/1024)}')
log "系统/代码盘可用: ${ROOT_AVAIL_GB} GiB | 训练输出盘 (${RUNS_DIR}) 可用: ${RUNS_AVAIL_GB} GiB"
if [[ "${RUNS_AVAIL_GB}" -lt 10 && "${DRY_RUN}" == "0" ]]; then
  echo "[错误] ${RUNS_DIR} 可用空间仅 ${RUNS_AVAIL_GB} GiB < 10 GiB，极易训练中途爆盘，请切换至 /root/autodl-tmp/runs 或清理旧 checkpoint！" >&2
  exit 1
elif [[ "${RUNS_AVAIL_GB}" -lt 40 ]]; then
  log "[提示] 输出盘剩余 ${RUNS_AVAIL_GB} GiB 偏紧；建议定期清理旧 step_*.pt（保留最新断点与 plateau_step_*.pt 平台母盘）"
fi

# 5. 确定实际意图配置路径并校验 data/mix_manifest.json gate_passed == true
EFFECTIVE_CFG="${CONFIG_PATH}"
if [[ "${RESUME}" == "1" ]]; then
  EFFECTIVE_CFG="${RUN_DIR}/intent.json"
fi
if [[ ! -f "${EFFECTIVE_CFG}" ]]; then
  echo "[错误] 配置文件不存在: ${EFFECTIVE_CFG}" >&2
  exit 1
fi

if [[ "${SKIP_DATA_GATE}" == "0" ]]; then
  "${PYTHON_BIN}" - "${EFFECTIVE_CFG}" "${REPO_ROOT}" <<'PY'
import json, sys
from pathlib import Path

cfg_path = Path(sys.argv[1])
repo_root = Path(sys.argv[2])
cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
data = cfg.get("data", {})
kind = data.get("kind")
corpus = data.get("corpus")
if not corpus:
    print(f"[错误] {cfg_path} 缺少 data.corpus", file=sys.stderr)
    sys.exit(1)
cpath = Path(corpus)
if not cpath.is_absolute():
    cpath = repo_root / cpath
if not cpath.exists():
    print(f"[错误] 语料路径不存在: {cpath}（请先在无卡模式跑 scripts/autodl_prep_data.sh 并软链至 data/derived/）", file=sys.stderr)
    sys.exit(1)
manifest = cpath / "mix_manifest.json"
if manifest.is_file():
    m = json.loads(manifest.read_text(encoding="utf-8"))
    if m.get("gate_passed") is not True:
        print(f"[错误] 语料门禁未通过: {manifest} 中 gate_passed={m.get('gate_passed')!r}", file=sys.stderr)
        sys.exit(1)
    print(f"[数据门禁通过] {cpath} | kind={kind} | gate_passed=True")
elif kind == "mm_v3":
    print(f"[错误] mm_v3 多模态语料缺少门禁文件 {manifest}", file=sys.stderr)
    sys.exit(1)
else:
    print(f"[数据检查] kind={kind} | corpus={cpath} (无 mix_manifest.json)")
PY
fi

# 5b. 任意 GPU 卡数 (4/5/6/7/8/12) 自动对齐 batch_tokens
ALIGN_INFO="$("${PYTHON_BIN}" - "${EFFECTIVE_CFG}" "${NPROC}" "${MICRO_BATCH_SIZE}" "${BATCH_TOKENS}" <<'PY_ALIGN_BATCH_TOKENS'
import json
import sys
from pathlib import Path

cfg_path = Path(sys.argv[1])
nproc = int(sys.argv[2])
cli_micro = sys.argv[3].strip()
cli_batch_tokens = sys.argv[4].strip()

cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
seq_len = int(cfg["model"]["sequence_len"])
cfg_micro = int(cfg["train"]["micro_batch_size"])
cfg_batch_tokens = int(cfg["train"]["batch_tokens"])

micro = int(cli_micro) if cli_micro else cfg_micro
target = int(cli_batch_tokens) if cli_batch_tokens else cfg_batch_tokens
if nproc < 1 or seq_len < 1 or micro < 1 or target <= 0:
    print(
        f"[错误] 无效批大小参数: nproc={nproc}, sequence_len={seq_len}, "
        f"micro_batch_size={micro}, batch_tokens={target}",
        file=sys.stderr,
    )
    sys.exit(2)

unit = nproc * micro * seq_len
if target % unit == 0:
    accum = target // unit
    aligned = target
    was_aligned = 0
else:
    accum = max(1, round(target / unit))
    aligned = accum * unit
    was_aligned = 1

pass_batch_tokens = 1 if (cli_batch_tokens or was_aligned) else 0
print(f"{seq_len} {micro} {target} {unit} {accum} {aligned} {was_aligned} {pass_batch_tokens}")
PY_ALIGN_BATCH_TOKENS
)"
read -r CFG_SEQ_LEN EFF_MICRO TARGET_BATCH_TOKENS ALIGN_UNIT LOCAL_ACCUM ALIGNED_BATCH_TOKENS WAS_ALIGNED PASS_BATCH_TOKENS <<< "${ALIGN_INFO}"
GLOBAL_ACCUM=$((LOCAL_ACCUM * NPROC))
if [[ "${WAS_ALIGNED}" == "1" ]]; then
  log "[batch-tokens] 自动对齐: NPROC=${NPROC} micro=${EFF_MICRO} seq_len=${CFG_SEQ_LEN} unit=${ALIGN_UNIT} | target=${TARGET_BATCH_TOKENS} -> aligned=${ALIGNED_BATCH_TOKENS} (grad_accum_steps=${GLOBAL_ACCUM}, local_accum=${LOCAL_ACCUM})"
else
  log "[batch-tokens] 对齐检查通过: NPROC=${NPROC} micro=${EFF_MICRO} seq_len=${CFG_SEQ_LEN} unit=${ALIGN_UNIT} | batch_tokens=${ALIGNED_BATCH_TOKENS} (grad_accum_steps=${GLOBAL_ACCUM}, local_accum=${LOCAL_ACCUM})"
fi

# 6. 启动 torchrun 前由【单进程】预编译 .cubin 缓存（防 8 卡并发抢写磁盘缓存）
if [[ "${SKIP_PRECOMPILE}" == "0" && "${DRY_RUN}" == "0" ]]; then
  log "单进程预编译 v0.3.0 NVRTC .cubin / PTX 缓存 (KDA+ / Slot-MHA / Fused-Ops)..."
  "${PYTHON_BIN}" - <<'PY'
import torch

if not torch.cuda.is_available():
    print("[precompile] CUDA 不可用，跳过离线编译")
    raise SystemExit(0)

major, minor = torch.cuda.get_device_capability(0)
print(f"[precompile] 探测 GPU0 算力: sm_{major}{minor} ({torch.cuda.get_device_name(0)})")

try:
    from src.legacy.kda_plus_nvrtc import compile_kda_plus_offline
    rep_kda = compile_kda_plus_offline(arch=f"sm_{major}{minor}") if "arch" in compile_kda_plus_offline.__code__.co_varnames else compile_kda_plus_offline()
    print(f"[precompile] kda_plus_nvrtc: {type(rep_kda).__name__} ok")
except Exception as exc:
    print(f"[precompile][warn] kda_plus_nvrtc 预编译跳过/回退: {exc!r}")

try:
    from src.legacy.slot_mha_nvrtc import compile_slot_mha_offline
    rep_slot = compile_slot_mha_offline(arch=f"sm_{major}{minor}") if "arch" in compile_slot_mha_offline.__code__.co_varnames else compile_slot_mha_offline()
    print(f"[precompile] slot_mha_nvrtc: {type(rep_slot).__name__} ok")
except Exception as exc:
    print(f"[precompile][warn] slot_mha_nvrtc 预编译跳过/回退: {exc!r}")

try:
    from src.fused_ops_nvrtc import compile_all_kernels_offline
    compile_all_kernels_offline(sm_major=major, sm_minor=minor, dtypes=(1, 0))
    print(f"[precompile] fused_ops_nvrtc sm_{major}{minor} ok")
except Exception as exc:
    print(f"[precompile][warn] fused_ops_nvrtc 预编译跳过/回退: {exc!r}")
PY
fi

# 7. 拼装并启动 torchrun DDP
TRAIN_ARGS=()
if [[ "${RESUME}" == "1" ]]; then
  TRAIN_ARGS+=(--resume --run-dir "${RUN_DIR}")
else
  TRAIN_ARGS+=(--config "${CONFIG_PATH}" --runs-dir "${RUNS_DIR}")
  if [[ -n "${RUN_DIR}" ]]; then
    TRAIN_ARGS+=(--run-dir "${RUN_DIR}")
  fi
fi
if [[ -n "${MAX_STEPS}" ]]; then
  TRAIN_ARGS+=(--max-steps "${MAX_STEPS}")
fi
if [[ -n "${MICRO_BATCH_SIZE}" ]]; then
  TRAIN_ARGS+=(--micro-batch-size "${MICRO_BATCH_SIZE}")
fi
if [[ "${PASS_BATCH_TOKENS}" == "1" ]]; then
  TRAIN_ARGS+=(--batch-tokens "${ALIGNED_BATCH_TOKENS}")
  if [[ "${RESUME}" == "1" ]]; then
    TRAIN_ARGS+=(--allow-batch-change)
  fi
fi
if [[ ${#EXTRA_ARGS[@]} -gt 0 ]]; then
  TRAIN_ARGS+=("${EXTRA_ARGS[@]}")
fi

if [[ "${TORCHRUN_BIN}" == *" -m "* ]]; then
  LAUNCH_CMD=(${TORCHRUN_BIN} --standalone --nnodes=1 --nproc_per_node="${NPROC}" -m src.train "${TRAIN_ARGS[@]}")
else
  LAUNCH_CMD=("${TORCHRUN_BIN}" --standalone --nnodes=1 --nproc_per_node="${NPROC}" -m src.train "${TRAIN_ARGS[@]}")
fi

log "启动命令: ${LAUNCH_CMD[*]}"
log "运维提示: 1) 训练中安全停机请执行 touch <run_dir>/stop.flag; 2) 日志在 <run_dir>/stdout.log 与 metrics.jsonl; 3) 勿遗忘清理废弃 runs/ 防止 30G 系统盘/数据盘写满"

if [[ "${DRY_RUN}" == "1" ]]; then
  log "[dry-run] 检查完成，退出"
  exit 0
fi

exec "${LAUNCH_CMD[@]}"
