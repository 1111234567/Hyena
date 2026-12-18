#!/usr/bin/env bash
# ==============================================================================
# Loop-Omni v0.3.0 (200M / 50B) AutoDL 无卡模式 · 一键数据拉取与离线分片校验脚本
#
# 适用场景：
#   AutoDL「无卡模式」实例 + 500GB 数据盘（通常挂载在 /root/autodl-tmp）。
#   严禁在昂贵的 8× RTX 5090 GPU 实例上挂机下载原始语料！请在无卡模式下完成
#   下载、离线预处理、二进制分片与 5 道门禁校验（gate_passed: true）后再换卡开训。
#
# 特性：
#   - 精确读取 configs/loop_omni_20b_buckets.json（本地实测 0 失败的 20 桶清单）
#   - 纯 Python 标准库调 ModelScope repo/tree 与多线程断点续传下载器（零 SDK 依赖）
#   - 内置 --preset p1-text（~15-18 GB 纯文本快跑 P1a/P1b/P2）与
#     --preset 50b-compact（~220-260 GB 原料 -> <175 GB v2 紧凑分片）
#
# 安全约定：
#   本脚本不含任何硬编码私钥、Token 或私人路径；如需私有仓库鉴权请通过环境变量
#   MODELSCOPE_API_TOKEN 注入。
#
# 用法示例：
#   bash scripts/autodl_prep_data.sh --preset 50b-compact
#   bash scripts/autodl_prep_data.sh --preset p1-text
#   bash scripts/autodl_prep_data.sh --preset 50b-compact --skip-download
#   bash scripts/autodl_prep_data.sh --preset 50b-compact --dry-run
#   bash scripts/autodl_prep_data.sh --limit-tokens 3000000 --out data/derived/loop-omni-v0.3.0-smoke-mm --skip-download
# ==============================================================================
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
cd "${REPO_ROOT}"

# 默认目录自动适配 AutoDL 500GB 数据盘 /root/autodl-tmp
if [[ -d "/root/autodl-tmp" ]]; then
  DEFAULT_DATA_BASE="/root/autodl-tmp/loop_omni_v030"
  DEFAULT_DERIVED_BASE="/root/autodl-tmp/derived"
else
  DEFAULT_DATA_BASE="${REPO_ROOT}/data"
  DEFAULT_DERIVED_BASE="${REPO_ROOT}/data/derived"
fi

PRESET="${PRESET:-50b-compact}"             # p1-text | 50b-compact | full
BUCKETS_CONFIG="${LOOP_OMNI_BUCKETS_JSON:-${REPO_ROOT}/configs/loop_omni_20b_buckets.json}"
RAW_DIR="${RAW_DIR:-${DEFAULT_DATA_BASE}/raw}"
OUT_DIR="${OUT_DIR:-}"
OUT_DIR_EXPLICIT=0
if [[ -n "${OUT_DIR}" ]]; then
  OUT_DIR_EXPLICIT=1
fi
SOURCE="${SOURCE:-modelscope}"              # modelscope (默认, 纯标准库直连)
SKIP_DOWNLOAD="${SKIP_DOWNLOAD:-0}"
DOWNLOAD_ONLY="${DOWNLOAD_ONLY:-0}"
AUTO_INSTALL="${AUTO_INSTALL:-1}"
USE_NETWORK_TURBO="${USE_NETWORK_TURBO:-0}"
PIP_INDEX_URL="${PIP_INDEX_URL:-https://pypi.tuna.tsinghua.edu.cn/simple}"
WORKERS="${WORKERS:-$(nproc 2>/dev/null || echo 16)}"
DOWNLOAD_WORKERS="${DOWNLOAD_WORKERS:-8}"
LIMIT_TOKENS="${LIMIT_TOKENS:-}"
MIN_FREE_GB="${MIN_FREE_GB:-}"
MIN_FREE_GB_EXPLICIT=0
if [[ -n "${MIN_FREE_GB}" ]]; then
  MIN_FREE_GB_EXPLICIT=1
fi
DRY_RUN="${DRY_RUN:-0}"

usage() {
  cat <<'EOF'
用法: bash scripts/autodl_prep_data.sh [选项]

选项:
  --preset NAME         预设方案: p1-text (~15-18GB 纯文本) | 50b-compact (默认, ~245GB 原料 -> <175GB v2) | full (~693GB)
  --config PATH         桶清单 JSON 路径 (默认: configs/loop_omni_20b_buckets.json)
  --raw-dir DIR         原始语料根目录 (默认: /root/autodl-tmp/loop_omni_v030/raw 或 ./data/raw)
  --out DIR             输出二进制分片目录 (默认按 --preset 自动设置到 derived/ 下)
  --source SRC          下载源: modelscope (默认, 纯标准库直连 ModelScope API)
  --skip-download       跳过下载，直接对 --raw-dir 执行预处理与 5 道门禁校验
  --download-only       仅拉取原始语料，不执行离线分片
  --workers N           多进程预处理 worker 数 (默认: nproc 自动打满无卡 CPU)
  --download-workers N  多线程并发下载数 (默认: 8)
  --limit-tokens N      限制总编码 token 数 (冒烟/调试切片用)
  --min-free-gb N       数据盘最低可用空间要求 GB (默认按 --preset 自动设定)
  --no-install          不自动安装缺失依赖
  --network-turbo       尝试启用 AutoDL /etc/network_turbo 学术加速代理
  --dry-run             仅打印本地校验与执行计划，不发起网络请求或写盘
  -h, --help            显示帮助
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --preset) PRESET="$2"; shift 2 ;;
    --config) BUCKETS_CONFIG="$2"; shift 2 ;;
    --raw-dir) RAW_DIR="$2"; shift 2 ;;
    --out) OUT_DIR="$2"; OUT_DIR_EXPLICIT=1; shift 2 ;;
    --source) SOURCE="$2"; shift 2 ;;
    --skip-download) SKIP_DOWNLOAD=1; shift ;;
    --download-only) DOWNLOAD_ONLY=1; shift ;;
    --workers) WORKERS="$2"; shift 2 ;;
    --download-workers) DOWNLOAD_WORKERS="$2"; shift 2 ;;
    --limit-tokens) LIMIT_TOKENS="$2"; shift 2 ;;
    --min-free-gb) MIN_FREE_GB="$2"; MIN_FREE_GB_EXPLICIT=1; shift 2 ;;
    --no-install) AUTO_INSTALL=0; shift ;;
    --network-turbo) USE_NETWORK_TURBO=1; shift ;;
    --dry-run) DRY_RUN=1; shift ;;
    -h|--help) usage; exit 0 ;;
    *) echo "[错误] 未知参数: $1" >&2; usage; exit 2 ;;
  esac
done

case "${PRESET}" in
  p1-text|50b-compact|full) ;;
  *) echo "[错误] 不支持的 --preset: ${PRESET}（可选: p1-text | 50b-compact | full）" >&2; usage; exit 2 ;;
esac

if [[ "${SOURCE}" != "modelscope" ]]; then
  echo "[错误] 本脚本已统一为纯标准库 ModelScope 精确清单下载器，暂不支持 --source ${SOURCE}（请使用 modelscope 或自行备盘后传 --skip-download）" >&2
  exit 2
fi

if [[ ! -f "${BUCKETS_CONFIG}" ]]; then
  echo "[错误] 找不到桶清单配置文件: ${BUCKETS_CONFIG}" >&2
  exit 1
fi

log() { echo "[autodl-prep $(date '+%H:%M:%S')] $*"; }

# 1. 激活虚拟环境（优先 .venv，其次 conda，其次系统 python3）
activate_env() {
  if [[ -f "${REPO_ROOT}/.venv/bin/activate" ]]; then
    # shellcheck disable=SC1091
    source "${REPO_ROOT}/.venv/bin/activate"
    log "已激活仓库 .venv: $(which python)"
  elif [[ -n "${CONDA_DEFAULT_ENV:-}" ]]; then
    log "使用当前 Conda 环境: ${CONDA_DEFAULT_ENV} ($(which python))"
  elif [[ -f "/root/miniconda3/etc/profile.d/conda.sh" ]]; then
    # shellcheck disable=SC1091
    source "/root/miniconda3/etc/profile.d/conda.sh"
    conda activate base || true
    log "已激活 Miniconda base: $(which python || which python3)"
  fi

  if command -v python >/dev/null 2>&1; then
    PYTHON_BIN="python"
  elif command -v python3 >/dev/null 2>&1; then
    PYTHON_BIN="python3"
  else
    echo "[错误] 未找到 python / python3，请先激活或创建 Python 环境" >&2
    exit 1
  fi
}

activate_env

# 2. 解析 preset 元信息（纯标准库读 JSON）
PRESET_INFO="$("${PYTHON_BIN}" - "${BUCKETS_CONFIG}" "${PRESET}" <<'PY'
import json
import sys
from pathlib import Path

cfg_path = Path(sys.argv[1])
preset_name = sys.argv[2]
cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
presets = cfg.get("presets") or {}
if preset_name not in presets:
    raise SystemExit(f"Preset {preset_name!r} not found in {cfg_path}")
p = presets[preset_name]
all_buckets = cfg.get("buckets") or {}
overrides = p.get("bucket_overrides") or {}
mode = str(p.get("mode") or "mm_v2")
if mode == "text":
    bucket_names = list(overrides.keys())
else:
    bucket_names = list(all_buckets.keys())
out_name = str(p.get("default_out_name") or "loop-omni-v0.3.0-50b-mm")
min_free_gb = int(p.get("default_min_free_gb") or 200)
target_gb = float(p.get("target_raw_gb") or 0.0)
total_tokens = int(p.get("default_total_tokens") or 0)
shards = int(p.get("default_shards") or 32)
print(f"{mode}|{out_name}|{min_free_gb}|{target_gb}|{total_tokens}|{shards}|{' '.join(bucket_names)}")
PY
)"

IFS='|' read -r PRESET_MODE DEFAULT_OUT_NAME PRESET_MIN_FREE_GB PRESET_TARGET_GB PRESET_TOTAL_TOKENS PRESET_SHARDS BUCKETS_STR <<< "${PRESET_INFO}"
read -r -a BUCKETS <<< "${BUCKETS_STR}"

if [[ "${OUT_DIR_EXPLICIT}" == "0" ]]; then
  OUT_DIR="${DEFAULT_DERIVED_BASE}/${DEFAULT_OUT_NAME}"
fi
if [[ "${MIN_FREE_GB_EXPLICIT}" == "0" ]]; then
  MIN_FREE_GB="${PRESET_MIN_FREE_GB}"
fi

log "预设=${PRESET} (mode=${PRESET_MODE}, buckets=${#BUCKETS[@]}, 预计原料≈${PRESET_TARGET_GB} GB)"
log "清单=${BUCKETS_CONFIG}"
log "RAW_DIR=${RAW_DIR} | OUT_DIR=${OUT_DIR} | WORKERS=${WORKERS} | DL_WORKERS=${DOWNLOAD_WORKERS}"

# 3. 可选启用 AutoDL 学术加速（零硬编码）
if [[ "${USE_NETWORK_TURBO}" == "1" && -f "/etc/network_turbo" ]]; then
  log "启用 AutoDL /etc/network_turbo 学术加速"
  # shellcheck disable=SC1091
  source /etc/network_turbo
fi

# 4. 依赖检查与自动补齐（下载器本身零第三方依赖）
check_and_install_deps() {
  if [[ "${DOWNLOAD_ONLY}" == "1" ]]; then
    log "仅下载模式：使用纯 Python 标准库拉取，无需额外 pip 依赖"
    return 0
  fi

  local to_install=()
  local specs=("numpy:numpy" "pyarrow:pyarrow" "torch:torch")
  if [[ "${PRESET_MODE}" == "mm_v2" ]]; then
    specs+=("PIL:pillow" "av:av")
  fi

  for mod_pkg in "${specs[@]}"; do
    local mod="${mod_pkg%%:*}"
    local pkg="${mod_pkg##*:}"
    if ! "${PYTHON_BIN}" -c "import importlib.util, sys; sys.exit(0 if importlib.util.find_spec('${mod}') else 1)" 2>/dev/null; then
      if [[ "${pkg}" == "torch" ]]; then
        echo "[错误] 缺少 torch，请先在镜像/虚拟环境中安装匹配的 PyTorch 版本" >&2
        if [[ "${DRY_RUN}" == "0" ]]; then
          exit 1
        fi
      else
        to_install+=("${pkg}")
      fi
    fi
  done

  if [[ ${#to_install[@]} -gt 0 ]]; then
    if [[ "${AUTO_INSTALL}" == "1" ]]; then
      log "安装缺失依赖: ${to_install[*]}"
      if [[ "${DRY_RUN}" == "1" ]]; then
        log "[dry-run] ${PYTHON_BIN} -m pip install -U -i ${PIP_INDEX_URL} ${to_install[*]}"
      else
        "${PYTHON_BIN}" -m pip install -U -i "${PIP_INDEX_URL}" "${to_install[@]}"
      fi
    else
      echo "[错误] 缺少依赖 ${to_install[*]}，且指定了 --no-install" >&2
      if [[ "${DRY_RUN}" == "0" ]]; then
        exit 1
      fi
    fi
  fi
  log "依赖自检通过 (mode=${PRESET_MODE})"
}

check_and_install_deps

# 5. 检查数据盘可用空间（避免写爆 30GB 系统盘）
check_disk_space() {
  local target_dir="$1"
  local probe_dir="${target_dir}"
  while [[ ! -d "${probe_dir}" && "${probe_dir}" != "/" ]]; do
    probe_dir="$(dirname "${probe_dir}")"
  done
  local avail_kb
  avail_kb=$(df -Pk "${probe_dir}" | awk 'NR==2 {print $4}')
  local avail_gb=$(( avail_kb / 1024 / 1024 ))
  log "目标磁盘 ${probe_dir} 可用空间: ${avail_gb} GiB (要求 >= ${MIN_FREE_GB} GiB)"
  if [[ -n "${LIMIT_TOKENS}" && "${MIN_FREE_GB_EXPLICIT}" == "0" ]]; then
    return 0
  fi
  if [[ "${avail_gb}" -lt "${MIN_FREE_GB}" && "${DRY_RUN}" == "0" ]]; then
    echo "[错误] 可用空间 ${avail_gb} GiB < ${MIN_FREE_GB} GiB，请挂载 500GB 数据盘 (/root/autodl-tmp) 或调整 --min-free-gb" >&2
    exit 1
  fi
}

check_disk_space "${RAW_DIR}"
check_disk_space "${OUT_DIR}"

# 6. 纯标准库 ModelScope repo/tree 列举与多线程断点续传下载
if [[ "${SKIP_DOWNLOAD}" == "0" ]]; then
  log "准备按清单拉取 ${#BUCKETS[@]} 桶语料至 ${RAW_DIR} (preset=${PRESET}, dl_workers=${DOWNLOAD_WORKERS})"
  if [[ -n "${MODELSCOPE_API_TOKEN:-}" ]]; then
    log "检测到 MODELSCOPE_API_TOKEN 环境变量，将在 ModelScope API 域启用 Bearer 鉴权（跨域重定向自动剥离）"
  fi
  if [[ "${DRY_RUN}" == "1" ]]; then
    "${PYTHON_BIN}" - "${BUCKETS_CONFIG}" "${PRESET}" "${RAW_DIR}" "${DOWNLOAD_WORKERS}" <<'PY'
import json
import sys
from pathlib import Path

cfg = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
preset_name = sys.argv[2]
raw_dir = sys.argv[3]
dl_workers = int(sys.argv[4])
preset = cfg["presets"][preset_name]
ov = preset.get("bucket_overrides") or {}
mode = preset.get("mode", "mm_v2")
bucket_names = list(ov.keys()) if mode == "text" else list(cfg["buckets"].keys())
print(f"[dry-run] 计划使用 {dl_workers} 线程拉取 preset={preset_name} ({len(bucket_names)} 桶, 预计≈{preset.get('target_raw_gb')} GB) -> {raw_dir}")
for name in bucket_names:
    spec = dict(cfg["buckets"][name])
    spec.update(ov.get(name) or {})
    print(
        f"[dry-run]   {name:24s} | repo={spec['repo_id']} | roots={len(spec['roots'])} "
        f"| max_files={spec.get('max_files_per_root')} | max_gb={spec.get('max_bucket_gb')} "
        f"| rec={bool(spec.get('recursive'))} | rr={bool(spec.get('round_robin'))}"
    )
PY
  else
    mkdir -p "${RAW_DIR}"
    "${PYTHON_BIN}" - "${BUCKETS_CONFIG}" "${PRESET}" "${RAW_DIR}" "${DOWNLOAD_WORKERS}" <<'PY'
import concurrent.futures
import json
import os
import random
import sys
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

CONFIG_PATH = Path(sys.argv[1])
PRESET_NAME = sys.argv[2]
RAW_DIR = Path(sys.argv[3]).resolve()
DL_WORKERS = max(1, int(sys.argv[4]))

TOKEN = os.environ.get("MODELSCOPE_API_TOKEN", "").strip()
USER_AGENT = "Mozilla/5.0"
CHUNK_BYTES = 1024 * 1024
MAX_LIST_RETRIES = 4
MAX_DL_RETRIES = 5


class _StripAuthOnCrossHostRedirect(urllib.request.HTTPRedirectHandler):
    """Strip Authorization header when ModelScope redirects to external OSS URLs."""

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        new_req = super().redirect_request(req, fp, code, msg, headers, newurl)
        if new_req is None:
            return None
        old_host = urllib.parse.urlparse(req.full_url).hostname or ""
        new_host = urllib.parse.urlparse(newurl).hostname or ""
        if old_host.lower() != new_host.lower():
            for hkey in list(new_req.headers.keys()):
                if hkey.lower() == "authorization":
                    del new_req.headers[hkey]
            for hkey in list(new_req.unredirected_hdrs.keys()):
                if hkey.lower() == "authorization":
                    del new_req.unredirected_hdrs[hkey]
        return new_req


_OPENER = urllib.request.build_opener(_StripAuthOnCrossHostRedirect())


def _api_headers(extra=None):
    hdrs = {"User-Agent": USER_AGENT}
    if TOKEN:
        hdrs["Authorization"] = f"Bearer {TOKEN}"
    if extra:
        hdrs.update(extra)
    return hdrs


def ms_list_dir(
    api_base,
    revision,
    repo_id,
    root,
    ignored_names,
    *,
    max_files=None,
    recursive=False,
):
    """List blobs from ModelScope dataset repo tree with pagination & retry."""
    ns, name = repo_id.split("/", 1)
    results = []
    dirs_to_scan = [root]

    while dirs_to_scan:
        cur = dirs_to_scan.pop(0)
        page = 1
        while True:
            q = urllib.parse.urlencode({
                "Revision": revision,
                "Root": cur,
                "PageSize": 100,
                "PageNumber": page,
            })
            url = f"{api_base}/{ns}/{name}/repo/tree?{q}"
            data = None
            for attempt in range(MAX_LIST_RETRIES):
                try:
                    req = urllib.request.Request(url, headers=_api_headers())
                    with _OPENER.open(req, timeout=30) as resp:
                        data = json.loads(resp.read().decode("utf-8"))
                    break
                except Exception as exc:
                    if attempt == MAX_LIST_RETRIES - 1:
                        raise RuntimeError(f"Failed listing {repo_id}:{cur} p{page}: {exc}") from exc
                    time.sleep(1.0 * (attempt + 1) + random.uniform(0.0, 0.5))

            files = (data.get("Data") or {}).get("Files") or []
            if not files:
                break
            for f in files:
                ftype = f.get("Type")
                fpath = f.get("Path") or (f"{cur}/{f['Name']}" if cur else f["Name"])
                if ftype == "blob":
                    size = int(f.get("Size") or 0)
                    if size <= 0:
                        continue
                    fname = f.get("Name") or ""
                    if fname in ignored_names:
                        continue
                    results.append({
                        "repo_id": repo_id,
                        "remote_path": fpath,
                        "size": size,
                        "sha256": f.get("Sha256") or "",
                    })
                    if max_files is not None and len(results) >= max_files:
                        return results
                elif ftype == "tree" and recursive:
                    dirs_to_scan.append(fpath)

            total = int((data.get("Data") or {}).get("TotalCount") or len(files))
            if page * 100 >= total:
                break
            page += 1
    return results


def cap_by_gb(items, max_gb):
    if max_gb is None:
        return items
    limit_bytes = int(float(max_gb) * (1024 ** 3))
    out = []
    acc = 0
    for it in items:
        if out and acc + it["size"] > limit_bytes:
            break
        out.append(it)
        acc += it["size"]
    return out


def _safe_target_path(bucket, remote_path):
    rel = Path(bucket) / Path(*remote_path.split("/"))
    target = (RAW_DIR / rel).resolve()
    try:
        target.relative_to(RAW_DIR)
    except ValueError as exc:
        raise RuntimeError(f"Unsafe remote path rejected: {bucket}/{remote_path}") from exc
    return target


def _parse_range_start(content_range):
    if not content_range or not content_range.startswith("bytes "):
        return None
    span = content_range[6:].split("/", 1)[0].strip()
    start_str = span.split("-", 1)[0].strip()
    return int(start_str) if start_str.isdigit() else None


def resolve_manifest(cfg, preset_name):
    api_base = str(cfg.get("api_base") or "https://www.modelscope.cn/api/v1/datasets").rstrip("/")
    revision = str(cfg.get("revision") or "master")
    ignored = set(cfg.get("ignored_filenames") or [".gitattributes", "README.md", "README_ZH.md", "LICENSE"])
    buckets_cfg = cfg["buckets"]
    preset = cfg["presets"][preset_name]
    overrides = preset.get("bucket_overrides") or {}
    mode = str(preset.get("mode") or "mm_v2")
    bucket_names = list(overrides.keys()) if mode == "text" else list(buckets_cfg.keys())

    all_entries = []
    summary = []
    grand_bytes = 0

    for bname in bucket_names:
        spec = dict(buckets_cfg[bname])
        spec.update(overrides.get(bname) or {})
        repo_id = spec["repo_id"]
        roots = list(spec["roots"])
        max_files = spec.get("max_files_per_root")
        max_gb = spec.get("max_bucket_gb")
        recursive = bool(spec.get("recursive", False))
        round_robin = bool(spec.get("round_robin", False))
        prefer_smallest = bool(spec.get("prefer_smallest", False))

        root_lists = []
        for root in roots:
            list_limit = None if prefer_smallest else max_files
            found = ms_list_dir(
                api_base,
                revision,
                repo_id,
                root,
                ignored,
                max_files=list_limit,
                recursive=recursive,
            )
            if prefer_smallest:
                found.sort(key=lambda x: (x["size"], x["remote_path"]))
            if max_files is not None:
                found = found[: int(max_files)]
            if found:
                root_lists.append(found)

        if round_robin and len(root_lists) > 1:
            merged = []
            max_len = max(len(rl) for rl in root_lists)
            for idx in range(max_len):
                for rl in root_lists:
                    if idx < len(rl):
                        merged.append(rl[idx])
        else:
            merged = [it for rl in root_lists for it in rl]

        chosen = cap_by_gb(merged, max_gb)
        if not chosen:
            raise RuntimeError(f"Bucket {bname} ({repo_id}) resolved 0 files!")
        b_bytes = sum(x["size"] for x in chosen)
        grand_bytes += b_bytes
        for x in chosen:
            x["bucket"] = bname
            x["local_rel"] = f"{bname}/{x['remote_path']}"
        all_entries.extend(chosen)
        summary.append({
            "bucket": bname,
            "repo_id": repo_id,
            "files": len(chosen),
            "bytes": b_bytes,
            "gb": round(b_bytes / (1024 ** 3), 2),
        })
        print(
            f"[list] {bname:24s} | files={len(chosen):4d} | {b_bytes / (1024 ** 3):6.2f} GB",
            flush=True,
        )

    manifest = {
        "created_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "preset": preset_name,
        "api_base": api_base,
        "revision": revision,
        "total_files": len(all_entries),
        "total_bytes": grand_bytes,
        "total_gb": round(grand_bytes / (1024 ** 3), 2),
        "summary": summary,
        "files": all_entries,
    }
    manifest_out = RAW_DIR / f".resolved_manifest_{preset_name}.json"
    tmp_mf = manifest_out.with_name(manifest_out.name + ".tmp")
    tmp_mf.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp_mf, manifest_out)
    print(
        f"[list] 清单汇总: {len(all_entries)} files | {grand_bytes / (1024 ** 3):.2f} GB | 已保存 {manifest_out}",
        flush=True,
    )
    return manifest


def _fmt_bytes(n):
    return f"{n / (1024 ** 3):.2f} GB"


def _fmt_eta(seconds):
    if seconds <= 0 or seconds > 86400 * 30:
        return "--:--"
    m, s = divmod(int(seconds), 60)
    h, m = divmod(m, 60)
    if h > 0:
        return f"{h}h{m:02d}m"
    return f"{m:02d}m{s:02d}s"


def main():
    cfg = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
    manifest = resolve_manifest(cfg, PRESET_NAME)
    api_base = manifest["api_base"]
    revision = manifest["revision"]
    entries = manifest["files"]
    total_files = len(entries)
    total_bytes = int(manifest["total_bytes"])

    lock = threading.Lock()
    state = {
        "done_files": 0,
        "skipped_files": 0,
        "skipped_bytes": 0,
        "dl_bytes": 0,
        "last_log_t": time.monotonic(),
    }
    t_start = time.monotonic()

    def _maybe_log_progress(force=False, note=""):
        now = time.monotonic()
        with lock:
            if not force and (now - state["last_log_t"]) < 5.0:
                return
            state["last_log_t"] = now
            elapsed = max(0.001, now - t_start)
            dl_bytes = state["dl_bytes"]
            done_bytes = state["skipped_bytes"] + dl_bytes
            speed_mbs = (dl_bytes / (1024 ** 2)) / elapsed
            remain = max(0, total_bytes - done_bytes)
            eta = remain / max(1.0, dl_bytes / elapsed) if dl_bytes > 0 else 0.0
            msg = (
                f"[dl] {state['done_files']}/{total_files} files "
                f"(skip={state['skipped_files']}) | {_fmt_bytes(done_bytes)}/{_fmt_bytes(total_bytes)} "
                f"| {speed_mbs:.1f} MB/s | ETA {_fmt_eta(eta)}"
            )
            if note:
                msg = f"{msg} | {note}"
            print(msg, flush=True)

    def _download_one(entry):
        repo_id = entry["repo_id"]
        remote_path = entry["remote_path"]
        expected_size = int(entry["size"])
        bucket = entry["bucket"]
        target = _safe_target_path(bucket, remote_path)
        part = target.with_name(target.name + ".part")

        if target.is_file() and target.stat().st_size == expected_size:
            with lock:
                state["done_files"] += 1
                state["skipped_files"] += 1
                state["skipped_bytes"] += expected_size
            return

        target.parent.mkdir(parents=True, exist_ok=True)

        if target.is_file() and target.stat().st_size != expected_size:
            cur_sz = target.stat().st_size
            if cur_sz < expected_size:
                if part.exists():
                    part.unlink()
                os.replace(target, part)
            else:
                target.unlink()

        if part.is_file() and part.stat().st_size == expected_size:
            os.replace(part, target)
            with lock:
                state["done_files"] += 1
                state["skipped_files"] += 1
                state["skipped_bytes"] += expected_size
            return

        ns, name = repo_id.split("/", 1)
        encoded_path = urllib.parse.quote(remote_path, safe="/")
        url = f"{api_base}/{ns}/{name}/repo?Revision={urllib.parse.quote(revision)}&FilePath={encoded_path}"

        last_err = None
        for attempt in range(MAX_DL_RETRIES):
            offset = part.stat().st_size if part.is_file() else 0
            if offset > expected_size:
                part.unlink()
                offset = 0
            elif offset == expected_size:
                os.replace(part, target)
                with lock:
                    state["done_files"] += 1
                _maybe_log_progress(force=True, note=f"完成 {entry['local_rel']}")
                return

            extra = {"Range": f"bytes={offset}-"} if offset > 0 else None
            req = urllib.request.Request(url, headers=_api_headers(extra))
            try:
                with _OPENER.open(req, timeout=60) as resp:
                    status = getattr(resp, "status", 200)
                    if offset > 0 and status == 206:
                        cr_start = _parse_range_start(resp.headers.get("Content-Range"))
                        if cr_start is not None and cr_start != offset:
                            mode = "wb"
                            offset = 0
                        else:
                            mode = "ab"
                    else:
                        mode = "wb"
                        offset = 0

                    with open(part, mode) as fh:
                        while True:
                            chunk = resp.read(CHUNK_BYTES)
                            if not chunk:
                                break
                            fh.write(chunk)
                            with lock:
                                state["dl_bytes"] += len(chunk)
                            _maybe_log_progress(force=False)

                actual = part.stat().st_size if part.is_file() else -1
                if actual != expected_size:
                    raise IOError(f"Size mismatch for {entry['local_rel']}: got {actual}, expected {expected_size}")
                os.replace(part, target)
                with lock:
                    state["done_files"] += 1
                _maybe_log_progress(force=True, note=f"完成 {entry['local_rel']}")
                return
            except urllib.error.HTTPError as exc:
                if exc.code == 416 and part.is_file():
                    if part.stat().st_size == expected_size:
                        os.replace(part, target)
                        with lock:
                            state["done_files"] += 1
                        _maybe_log_progress(force=True, note=f"完成 {entry['local_rel']}")
                        return
                    part.unlink()
                last_err = exc
            except Exception as exc:
                last_err = exc

            wait_s = min(30.0, (2.0 ** attempt) + random.uniform(0.0, 1.0))
            print(
                f"[retry {attempt + 1}/{MAX_DL_RETRIES}] {entry['local_rel']}: {last_err} (sleep {wait_s:.1f}s)",
                file=sys.stderr,
                flush=True,
            )
            time.sleep(wait_s)

        raise RuntimeError(f"Failed downloading {entry['local_rel']} after {MAX_DL_RETRIES} retries: {last_err}")

    failures = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=DL_WORKERS) as pool:
        futs = [pool.submit(_download_one, e) for e in entries]
        for fut in concurrent.futures.as_completed(futs):
            try:
                fut.result()
            except Exception as exc:
                failures.append(str(exc))

    _maybe_log_progress(force=True, note="拉取阶段结束")
    if failures:
        print(f"[错误] 共 {len(failures)} 个文件下载失败（前 10 条）：", file=sys.stderr)
        for msg in failures[:10]:
            print(f"  - {msg}", file=sys.stderr)
        sys.exit(1)
    print(f"[dl] 全部 {total_files} 个文件校验完整就位 ({_fmt_bytes(total_bytes)})。", flush=True)


if __name__ == "__main__":
    main()
PY
  fi
fi

if [[ "${DOWNLOAD_ONLY}" == "1" ]]; then
  log "已完成 --download-only，跳过离线分片。"
  exit 0
fi

# 7. 校验子桶本地存在性并执行离线预处理分片 + 5 道门禁
missing_buckets=()
for b in "${BUCKETS[@]}"; do
  if [[ ! -d "${RAW_DIR}/${b}" ]]; then
    missing_buckets+=("${b}")
  fi
done
if [[ ${#missing_buckets[@]} -gt 0 ]]; then
  echo "[警告] 以下子桶目录尚不存在 (${#missing_buckets[@]}/${#BUCKETS[@]}): ${missing_buckets[*]}" >&2
  if [[ -z "${LIMIT_TOKENS}" && "${DRY_RUN}" == "0" ]]; then
    echo "[错误] preset=${PRESET} 要求全部 ${#BUCKETS[@]} 桶完整就位，中止执行（小样调试请传 --limit-tokens）" >&2
    exit 1
  fi
fi

if [[ "${PRESET_MODE}" == "text" ]]; then
  PREP_SCRIPT="${REPO_ROOT}/scripts/prepare_50m_mix.py"
  if [[ ! -f "${PREP_SCRIPT}" ]]; then
    echo "[错误] 找不到纯文本预处理脚本: ${PREP_SCRIPT}" >&2
    exit 1
  fi
  TARGET_TOKENS="${LIMIT_TOKENS:-${PRESET_TOTAL_TOKENS}}"
  PREP_CMD=(
    "${PYTHON_BIN}" "${PREP_SCRIPT}"
    --raw-root "${RAW_DIR}"
    --out "${OUT_DIR}"
    --workers "${WORKERS}"
    --total-tokens "${TARGET_TOKENS}"
    --shards "${PRESET_SHARDS}"
    --seq-len 4096
    --eval-batches 16
    --val-fraction 0.02
  )
else
  PREP_SCRIPT="${REPO_ROOT}/scripts/prepare_v030_50b_corpus.py"
  if [[ ! -f "${PREP_SCRIPT}" ]]; then
    echo "[错误] 找不到多模态预处理脚本: ${PREP_SCRIPT}" >&2
    exit 1
  fi
  PREP_CMD=(
    "${PYTHON_BIN}" "${PREP_SCRIPT}"
    --format-version 2
  )
  if [[ -n "${LIMIT_TOKENS}" ]]; then
    PREP_CMD+=(--limit-tokens "${LIMIT_TOKENS}")
  else
    PREP_CMD+=(--preset 50b-compact)
  fi
  PREP_CMD+=(
    --raw-root "${RAW_DIR}"
    --out "${OUT_DIR}"
    --workers "${WORKERS}"
  )
fi

log "启动离线分片与 5 道门禁校验: ${PREP_CMD[*]}"
if [[ "${DRY_RUN}" == "1" ]]; then
  if [[ -z "${LIMIT_TOKENS}" ]]; then
    log "[dry-run] 成功后将校验 ${OUT_DIR}/mix_manifest.json gate_passed==true 并确保软链 data/derived/${DEFAULT_OUT_NAME} -> ${OUT_DIR}"
  else
    log "[dry-run] 成功后将校验 ${OUT_DIR}/mix_manifest.json gate_passed==true"
  fi
  exit 0
fi

"${PREP_CMD[@]}"

# 8. 强制校验 mix_manifest.json gate_passed == true
MANIFEST_PATH="${OUT_DIR}/mix_manifest.json"
if [[ ! -f "${MANIFEST_PATH}" ]]; then
  echo "[错误] 预处理完成但未生成 ${MANIFEST_PATH}" >&2
  exit 1
fi

"${PYTHON_BIN}" - "${MANIFEST_PATH}" <<'PY'
import json
import sys
from pathlib import Path

p = Path(sys.argv[1])
data = json.loads(p.read_text(encoding="utf-8"))
if data.get("gate_passed") is not True:
    print(f"[错误] 5 道门禁校验未通过: gate_passed={data.get('gate_passed')!r} ({p})", file=sys.stderr)
    sys.exit(1)
print(f"[门禁通过] {p} | gate_passed=True | total_tokens={data.get('total_tokens', 'n/a')}")
PY

# 9. 自动创建仓库 data/derived 软链指向输出目录（仅非 --limit-tokens 全量产出时创建）
LINK_PATH="${REPO_ROOT}/data/derived/${DEFAULT_OUT_NAME}"
if [[ -z "${LIMIT_TOKENS}" && "${OUT_DIR}" != "${LINK_PATH}" ]]; then
  if [[ -d "${LINK_PATH}" && ! -L "${LINK_PATH}" ]]; then
    log "[提示] ${LINK_PATH} 已是真实目录，跳过创建软链接"
  else
    mkdir -p "${REPO_ROOT}/data/derived"
    ln -sfn "${OUT_DIR}" "${LINK_PATH}"
    log "已创建软链接: data/derived/${DEFAULT_OUT_NAME} -> ${OUT_DIR}"
  fi
fi

if [[ "${PRESET_MODE}" == "text" ]]; then
  log "P1 纯文本数据准备完成！可运行 Phase 1a/1b/2 配置（loop-omni-200m-v0.3.0-p1a/p1b/p2.json）。"
else
  log "全部准备完成！请立即关机保存数据盘并切换至 8× RTX 5090 实例运行: bash scripts/autodl_launch_8x5090.sh"
fi
