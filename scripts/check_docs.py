"""全仓 AGI 级文档、公式散文、源码覆盖率、冻结证据与参数账本自动化门禁（G1–G7）。

用法：
  python -B scripts/check_docs.py [--verbose] [--skip-required] [--skip-coverage]
                                  [--strict-prose] [--verify-model-params] [paths ...]

说明：
- 纯 Python 标准库实现，默认零 torch 导入（仅当显式传入 --verify-model-params 时按需加载模型对拍）。
- 相对路径参数以仓库根目录为基准，可传入单个 .md 文件或目录（如 docs/evidence）。
- 不传 paths 时自动扫描全仓 Markdown（跳过 .git/.venv/.tools/.pytest_cache/__pycache__/console/assets，
  并在 data/ 与 runs/ 截断子目录递归，仅检查 data/README.md 与 runs/README.md）。
"""

import argparse
import hashlib
import inspect
import json
import os
from pathlib import Path
import re
import sys
from urllib.parse import unquote, urlsplit


ROOT = Path(__file__).resolve().parents[1]

# G1：必达入口注册表（51 项，覆盖五层顶层文档、13 篇实验报告、7 套证据包、9 份目录 README 与 10 份核心脚本）
REQUIRED = (
    ".gitattributes",
    "README.md",
    "CHANGELOG.md",
    "docs/README.md",
    "docs/design.md",
    "docs/loop_omni_v0.4.0_spec.md",
    "docs/experiments.md",
    "docs/terms-and-symbols.md",
    "docs/benchmark-standard-v1.md",
    "docs/reference.md",
    "docs/roadmap-v0.5.0-and-rl.md",
    # 5 阶段 13 篇独立正式实验文档
    "docs/experiments/01-baseline-gpt/d4-100m-bf16-vs-fp8.md",
    "docs/experiments/01-baseline-gpt/d12-10b-pretrain.md",
    "docs/experiments/02-loop-omni-50m/v0.1.0-50m-and-v0.2.0-ablation11.md",
    "docs/experiments/02-loop-omni-50m/v0.2.0-50m-extrap-and-voi.md",
    "docs/experiments/02-loop-omni-50m/v0.2.1-50m-dynpkm-1.5b.md",
    "docs/experiments/03-loop-omni-v0.3.0/v0.3.0-200m-20b-multimodal.md",
    "docs/experiments/04-loop-omni-v0.4.0/v0.4.0-phase0-ste-residual-and-kernels.md",
    "docs/experiments/04-loop-omni-v0.4.0/v0.4.0-wave1-wave2-efficiency-and-kda.md",
    "docs/experiments/04-loop-omni-v0.4.0/v0.4.0-phase3a-sleep-teacher-jvp.md",
    "docs/experiments/04-loop-omni-v0.4.0/v0.4.0-500m-tier1-plan-a-evolution.md",
    "docs/experiments/04-loop-omni-v0.4.0/v0.4.0-500m-geo-single-pyramid-seal.md",
    "docs/experiments/05-loop-omni-v0.5.0/v0.5.0-design-and-post-core-oracle.md",
    "docs/experiments/05-loop-omni-v0.5.0/v0.5.0-r2-seq-jump-and-pareto-50m.md",
    # 冻结证据包索引与 7 套证据包 Manifest
    "docs/evidence/README.md",
    "docs/evidence/legacy-gpt-and-50m/README.md",
    "docs/evidence/v030-200m-20b/README.md",
    "docs/evidence/v040-efficiency-wave1-wave2/README.md",
    "docs/evidence/v040-ablation-500m/README.md",
    "docs/evidence/v050-ablation-50m/README.md",
    "docs/evidence/v050-seq-pareto-50m/README.md",
    "docs/evidence/corpus-manifests-v040/README.md",
    # 全部 9 份代码、配置、测试、前端与运行态目录 README
    "src/README.md",
    "src/loop_omni/README.md",
    "src/legacy/README.md",
    "scripts/README.md",
    "configs/README.md",
    "test/README.md",
    "webui/README.md",
    "data/README.md",
    "runs/README.md",
    # 关键门禁、消融、语料构建与 AutoDL 运维脚本
    "scripts/check_docs.py",
    "scripts/run_v040_cloud_ablation.py",
    "scripts/ablate_v050_50m.py",
    "scripts/ablate_v050_seq_50m.py",
    "scripts/ablate_v050_seq_pareto_50m.py",
    "scripts/prepare_50m_mix.py",
    "scripts/prepare_v030_50b_corpus.py",
    "scripts/prepare_v040_sleep_books.py",
    "scripts/autodl_prep_data.sh",
    "scripts/autodl_launch_8x5090.sh",
)

SKIP_DIRS = {
    ".git",
    ".venv",
    ".tools",
    ".pytest_cache",
    "__pycache__",
    "console",
    "assets",
}
TRUNCATE_DIRS = {ROOT / "data", ROOT / "runs"}

# G4：KaTeX 禁宏与公式后散文门禁范围
KATEX_BANNED_MACROS = (
    (re.compile(r"\\bm\b"), r"\bm", r"\mathbf"),
    (re.compile(r"\\DeclareMathOperator\b"), r"\DeclareMathOperator", r"\operatorname"),
    (re.compile(r"\\mathbbm\b"), r"\mathbbm", r"\mathbb"),
    (re.compile(r"\\boldsymbol\b"), r"\boldsymbol", r"\mathbf"),
)
PROSE_GATE_EXACT = {
    "docs/design.md",
    "docs/loop_omni_v0.4.0_spec.md",
    "docs/benchmark-standard-v1.md",
    "docs/roadmap-v0.5.0-and-rl.md",
}
PROSE_GATE_PREFIX = "docs/experiments/"
STRICT_PROSE_MIN_CHARS = 60

# G6：证据包白名单扩展名
EVIDENCE_ALLOWED_EXTS = {".json", ".html", ".md"}
EVIDENCE_DATA_EXTS = {".json", ".html"}

# G7：v0.4.0 封板权威参数账本与旧账本残留黑名单
V040_SEALED_NUMS = (
    ("总唯一参数", "211,830,213", 211_830_213),
    ("清醒路径参数", "200,013,751", 200_013_751),
    ("睡眠双翼参数", "11,816,462", 11_816_462),
    ("6 组睡眠可塑矩阵参数", "196,543,488", 196_543_488),
)
V040_SEALED_SLEEP_TENSORS = 136
V040_STALE_NUMS = (
    "212,137,791",
    "212,161,294",
    "212,120,011",
    "211,830,212",
    "200,321,329",
    "200,303,549",
    "200,013,750",
    "196,838,400",
)
V040_STRICT_LEDGER_DOCS = {
    "README.md",
    "docs/design.md",
    "docs/loop_omni_v0.4.0_spec.md",
}
V040_SEAL_EXP_DOC = (
    "docs/experiments/04-loop-omni-v0.4.0/v0.4.0-500m-geo-single-pyramid-seal.md"
)

SHA256_RE = re.compile(r"(?<![0-9a-fA-F])([0-9a-fA-F]{64})(?![0-9a-fA-F])")
DATA_FILE_RE = re.compile(r"([A-Za-z0-9_.\-/]+\.(?:json|html))\b", re.IGNORECASE)
IGNORED_WEIGHT_EXTS = {".pt", ".pth", ".ckpt", ".bin", ".safetensors"}


def display(path: Path) -> str:
    try:
        return path.resolve().relative_to(ROOT).as_posix()
    except ValueError:
        return str(path)


def is_archived(path: Path) -> bool:
    rel = display(path)
    return rel == "archived" or rel.startswith("archived/")


def without_code(text: str, inline: bool = True) -> str:
    """保留原行号，剥离围栏代码块与（可选）行内反引号代码。"""
    lines = []
    fence = None
    for line in text.splitlines(keepends=True):
        marker = re.match(r"^\s{0,3}(`{3,}|~{3,})", line)
        if marker:
            token = marker.group(1)
            if fence is None:
                fence = token
            elif token[0] == fence[0] and len(token) >= len(fence):
                fence = None
            lines.append("\n" if line.endswith("\n") else "")
        elif fence is not None:
            lines.append("\n" if line.endswith("\n") else "")
        else:
            lines.append(re.sub(r"(`+).*?\1", "", line) if inline else line)
    return "".join(lines)


def links(text: str):
    """产出 (行号, 目标)：行内链接、引用定义与 HTML href/src。"""
    body = without_code(text, inline=True)
    for match in re.finditer(r"!?\[[^\]\n]*\]\(\s*", body):
        start = pos = match.end()
        if pos < len(body) and body[pos] == "<":
            end = body.find(">", pos + 1)
            target = body[pos + 1 : end] if end >= 0 else ""
        else:
            depth = 0
            while pos < len(body):
                ch = body[pos]
                if ch == "\\" and pos + 1 < len(body):
                    pos += 2
                    continue
                if ch == "(":
                    depth += 1
                elif ch == ")":
                    if depth == 0:
                        break
                    depth -= 1
                elif ch.isspace() and depth == 0:
                    break
                pos += 1
            target = body[start:pos]
        target = re.sub(r"\\([\\`()\[\] ])", r"\1", target)
        yield body.count("\n", 0, match.start()) + 1, target
    for match in re.finditer(
        r"^\s{0,3}\[[^\]\n]+\]:\s*(?:<([^>\n]+)>|(\S+))", body, re.M
    ):
        yield body.count("\n", 0, match.start()) + 1, match.group(1) or match.group(2)
    for match in re.finditer(
        r"<[^>]*?\b(?:href|src)=[\"']([^\"']+)[\"'][^>]*>", body
    ):
        yield body.count("\n", 0, match.start()) + 1, match.group(1)


def anchors(text: str) -> set:
    """GitHub 风格 Markdown 标题锚点（含重复标题 -1/-2 后缀）与显式 HTML id/name。"""
    body = without_code(text, inline=False)
    result = set(re.findall(r"\b(?:id|name)=[\"']([^\"']+)[\"']", body))
    seen = {}
    for match in re.finditer(r"^\s{0,3}#{1,6}\s+(.+?)\s*#*\s*$", body, re.M):
        title = re.sub(r"\[([^\]]*)\]\([^)]*\)", r"\1", match.group(1))
        title = re.sub(r"<[^>]+>", "", title).lower()
        slug = re.sub(r"[^\w\- ]", "", title).replace(" ", "-")
        number = seen.get(slug, 0)
        seen[slug] = number + 1
        result.add(slug if number == 0 else "%s-%d" % (slug, number))
    return result


def walk_markdown(root_dir: Path):
    """递归收集目录下的 Markdown 文件，跳过运行缓存并在 data/、runs/ 处截断递归。"""
    paths = []
    for dirpath, dirnames, filenames in os.walk(root_dir):
        cur = Path(dirpath).resolve()
        if cur in TRUNCATE_DIRS:
            dirnames[:] = []
        else:
            dirnames[:] = sorted(d for d in dirnames if d not in SKIP_DIRS)
        for fn in sorted(filenames):
            if fn.lower().endswith(".md"):
                paths.append(cur / fn)
    return sorted(set(paths))


def is_gitignored_runtime_target(dest: Path) -> bool:
    """判断本地目标是否落入 .gitignore 忽略的运行/数据产物路径。"""
    try:
        rel = dest.resolve().relative_to(ROOT).as_posix()
    except ValueError:
        return False
    if (rel == "runs" or rel.startswith("runs/")) and rel != "runs/README.md":
        return True
    if (rel == "data" or rel.startswith("data/")) and rel != "data/README.md":
        return True
    if rel in {"console", "checkpoints", "wandb", "logs"} or rel.startswith(
        ("console/", "checkpoints/", "wandb/", "logs/")
    ):
        return True
    if dest.suffix.lower() in IGNORED_WEIGHT_EXTS:
        return True
    return False


def _strip_bq(line: str) -> str:
    """剥离行首 Markdown 引用标记 >，用于判断结构块类型。"""
    s = line
    while True:
        m = re.match(r"^\s*>\s?(.*)$", s)
        if not m:
            break
        s = m.group(1)
    return s


def check_math_and_prose(path: Path, text: str, strict_prose: bool, failures: list):
    """G4：块级 $$ 与行内 $ 平衡、KaTeX 禁宏及公式后解释散文门禁。"""
    rel = display(path)
    body = without_code(text, inline=True)

    # 1. KaTeX 禁宏检查（已在 body 中剥离围栏与行内反引号代码）
    for lineno, line in enumerate(body.split("\n"), 1):
        for pat, bad, good in KATEX_BANNED_MACROS:
            if pat.search(line):
                failures.append(
                    "%s:%d：禁用 KaTeX 非标准宏 %s（请改用 %s）"
                    % (rel, lineno, bad, good)
                )

    # 2. 逐字符扫描 $$ 与 $ 配对（支持 \$ 转义与 \\ 换行）
    in_block = False
    block_start = 0
    block_buf = []
    display_blocks = []  # list of (start_line, end_line)

    in_inline = False
    inline_start = 0
    lineno = 1
    i = 0
    n = len(body)

    while i < n:
        ch = body[i]
        if ch == "\n":
            lineno += 1
            if in_block:
                block_buf.append(ch)
            # 检测段落空行（行内 $ 不允许跨段）
            if in_inline:
                j = i + 1
                while j < n and body[j] in " \t\r>":
                    j += 1
                if j < n and body[j] == "\n":
                    failures.append(
                        "%s:%d：行内公式 $ 跨段落未闭合或存在未转义货币符号 \\$"
                        % (rel, inline_start)
                    )
                    in_inline = False
            i += 1
            continue

        if ch == "\\" and i + 1 < n:
            nxt = body[i + 1]
            if nxt in ("\\", "$"):
                if in_block:
                    block_buf.append(body[i : i + 2])
                i += 2
                continue

        if ch == "$":
            is_double = i + 1 < n and body[i + 1] == "$"
            if is_double:
                if in_inline:
                    failures.append(
                        "%s:%d：行内公式 $ 未闭合（遇块级公式 $$）"
                        % (rel, inline_start)
                    )
                    in_inline = False
                if not in_block:
                    in_block = True
                    block_start = lineno
                    block_buf = []
                else:
                    content = "".join(block_buf)
                    if not content.strip():
                        failures.append(
                            "%s:%d：禁止空块级公式 $$...$$" % (rel, block_start)
                        )
                    display_blocks.append((block_start, lineno))
                    in_block = False
                    block_buf = []
                i += 2
                continue
            else:
                if in_block:
                    block_buf.append(ch)
                else:
                    if not in_inline:
                        in_inline = True
                        inline_start = lineno
                    else:
                        in_inline = False
                i += 1
                continue

        if in_block:
            block_buf.append(ch)
        i += 1

    if in_block:
        failures.append("%s:%d：块级公式 $$ 未闭合" % (rel, block_start))
    if in_inline:
        failures.append(
            "%s:%d：行内公式 $ 未闭合或存在未转义货币符号 \\$" % (rel, inline_start)
        )

    # 3. 公式后解释散文门禁（design.md / benchmark-standard-v1.md / experiments/**/*.md）
    need_prose = (rel in PROSE_GATE_EXACT) or rel.startswith(PROSE_GATE_PREFIX)
    if not need_prose or not display_blocks:
        return

    raw_lines = text.splitlines()
    # 合并仅由空行分隔的连续 $$ 公式块组
    groups = []
    for start_ln, end_ln in display_blocks:
        if not groups:
            groups.append([start_ln, end_ln])
            continue
        prev_start, prev_end = groups[-1]
        between = raw_lines[prev_end : start_ln - 1]
        if all(_strip_bq(ln).strip() == "" for ln in between):
            groups[-1][1] = end_ln
        else:
            groups.append([start_ln, end_ln])

    for _grp_start, grp_end in groups:
        idx = grp_end  # 0-based index of line immediately after grp_end
        while idx < len(raw_lines) and _strip_bq(raw_lines[idx]).strip() == "":
            idx += 1
        if idx >= len(raw_lines):
            failures.append(
                "%s:%d：公式块组后缺少解释散文（已到文件末尾）" % (rel, grp_end)
            )
            continue
        first = _strip_bq(raw_lines[idx]).strip()
        if re.match(r"^#{1,6}\s", first):
            failures.append(
                "%s:%d：公式块组后不得直接跟标题（第 %d 行）" % (rel, grp_end, idx + 1)
            )
            continue
        if re.match(r"^(?:---+|\*\*\*+|___+)\s*$", first):
            failures.append(
                "%s:%d：公式块组后不得直接跟分割线（第 %d 行）"
                % (rel, grp_end, idx + 1)
            )
            continue
        if first.startswith("|"):
            failures.append(
                "%s:%d：公式块组后不得直接跟表格（第 %d 行）" % (rel, grp_end, idx + 1)
            )
            continue
        if re.match(r"^(?:`{3,}|~{3,})", first):
            failures.append(
                "%s:%d：公式块组后不得直接跟代码块（第 %d 行）"
                % (rel, grp_end, idx + 1)
            )
            continue

        prose_lines = []
        j = idx
        while j < len(raw_lines):
            s = _strip_bq(raw_lines[j]).strip()
            if (
                s == ""
                or re.match(r"^#{1,6}\s", s)
                or re.match(r"^(?:---+|\*\*\*+|___+)\s*$", s)
                or s.startswith("|")
                or re.match(r"^(?:`{3,}|~{3,})", s)
                or s.startswith("$$")
            ):
                break
            prose_lines.append(s)
            j += 1

        non_ws_len = len(re.sub(r"\s+", "", "".join(prose_lines)))
        if non_ws_len == 0:
            failures.append("%s:%d：公式块组后缺少有效解释散文" % (rel, grp_end))
        elif strict_prose and non_ws_len < STRICT_PROSE_MIN_CHARS:
            failures.append(
                "%s:%d：公式块组后解释散文不足 %d 非空白字符（实测 %d 字符，--strict-prose）"
                % (rel, grp_end, STRICT_PROSE_MIN_CHARS, non_ws_len)
            )


def _reject_json_constant(const: str):
    raise ValueError("禁止非标准 JSON 常量：%s" % const)


def _parse_int_bytes(cell: str):
    """从表格单元格或片段中解析精确字节数（支持千位逗号与可选单位 B/bytes/字节）。"""
    s = cell.strip().strip("`").strip()
    m = re.match(r"^([\d,]+)\s*(?:B|bytes?|字节)?$", s, re.IGNORECASE)
    if not m:
        return None
    raw_digits = m.group(1).replace(",", "")
    return int(raw_digits) if raw_digits.isdigit() else None


def parse_evidence_manifest(readme_path: Path, text: str):
    """从证据包 README.md 解析声明的 {rel_filename: (lineno, sha256_lower, declared_bytes)}。"""
    body = without_code(text, inline=False)
    declared = {}
    errors = []
    rel_readme = display(readme_path)

    for lineno, raw_line in enumerate(body.split("\n"), 1):
        hashes = SHA256_RE.findall(raw_line)
        if not hashes:
            continue

        stripped = raw_line.strip()
        if stripped.startswith("|"):
            cells = [c.strip() for c in stripped.strip("|").split("|")]
            fname = None
            sha = None
            size_b = None
            for cell in cells:
                h_match = SHA256_RE.search(cell)
                if h_match and sha is None:
                    sha = h_match.group(1).lower()
                    continue
                if fname is None:
                    link_m = re.search(
                        r"\[[^\]]+\]\(([^)#\s]+?\.(?:json|html))\)",
                        cell,
                        re.IGNORECASE,
                    )
                    if link_m:
                        fname = unquote(link_m.group(1))
                        continue
                    code_m = re.search(
                        r"`([^`\s]+?\.(?:json|html))`", cell, re.IGNORECASE
                    )
                    if code_m:
                        fname = code_m.group(1)
                        continue
                    bare_m = DATA_FILE_RE.search(cell)
                    if bare_m:
                        fname = bare_m.group(1)
                        continue
                if size_b is None:
                    parsed_size = _parse_int_bytes(cell)
                    if parsed_size is not None:
                        size_b = parsed_size
            if fname and sha:
                if fname in declared and (
                    declared[fname][1] != sha or declared[fname][2] != size_b
                ):
                    errors.append(
                        "%s:%d：同一归档文件 %s 声明了冲突的哈希或字节数"
                        % (rel_readme, lineno, fname)
                    )
                declared[fname] = (lineno, sha, size_b)
        else:
            link_m = re.search(
                r"\[[^\]]+\]\(([^)#\s]+?\.(?:json|html))\)", raw_line, re.IGNORECASE
            )
            fname = unquote(link_m.group(1)) if link_m else None
            if fname is None:
                code_m = re.search(
                    r"`([^`\s]+?\.(?:json|html))`", raw_line, re.IGNORECASE
                )
                if code_m:
                    fname = code_m.group(1)
            if fname:
                sha = hashes[0].lower()
                size_m = re.search(
                    r"`?([\d,]+)`?\s*(?:B\b|bytes?\b|字节)", raw_line, re.IGNORECASE
                )
                size_b = (
                    int(size_m.group(1).replace(",", "")) if size_m else None
                )
                declared[fname] = (lineno, sha, size_b)

    return declared, errors


def check_evidence_gate(
    full_scope: bool,
    pack_dirs: list,
    read_fn,
    failures: list,
    verbose: bool = False,
):
    """G6：.gitattributes -text 锁、白名单扩展名、零 NaN JSON 与 SHA-256/字节数实时核验。"""
    ev_root = ROOT / "docs" / "evidence"
    if not ev_root.exists():
        failures.append("G6：缺少冻结证据根目录 docs/evidence/")
        return 0

    # 1. .gitattributes 检查
    ga_path = ROOT / ".gitattributes"
    if not ga_path.is_file():
        failures.append("G6：缺少根目录 .gitattributes 字节锁文件")
    else:
        ga_lines = [
            ln.strip()
            for ln in ga_path.read_text(encoding="utf-8-sig").splitlines()
            if ln.strip() and not ln.strip().startswith("#")
        ]
        has_json_lock = any(
            ln.split()[0] == "docs/evidence/**/*.json" and "-text" in ln.split()[1:]
            for ln in ga_lines
        )
        if not has_json_lock:
            failures.append(
                "G6：.gitattributes 缺少 `docs/evidence/**/*.json -text` 字节锁规则"
            )

    verified_files = 0
    required_set = set(REQUIRED)

    # 2. 顶层 docs/evidence/ 扩展名检查与 README.md 索引检查
    if full_scope:
        for entry in sorted(ev_root.iterdir()):
            if entry.is_file() and entry.suffix.lower() not in EVIDENCE_ALLOWED_EXTS:
                failures.append(
                    "G6：%s 使用了禁止的扩展名（仅允许 .json/.html/.md）"
                    % display(entry)
                )
        ev_readme = ev_root / "README.md"
        ev_readme_links = set()
        if not ev_readme.is_file():
            failures.append("G6：缺少证据总索引 docs/evidence/README.md")
        else:
            ev_text = read_fn(ev_readme)
            if ev_text is not None:
                for _ln, target in links(ev_text):
                    parsed = urlsplit(target)
                    if parsed.scheme or parsed.netloc:
                        continue
                    local = unquote(parsed.path)
                    if local:
                        ev_readme_links.add((ev_readme.parent / local).resolve())

        for pack_dir in pack_dirs:
            pack_readme = (pack_dir / "README.md").resolve()
            pack_rel = display(pack_readme)
            if pack_readme not in ev_readme_links:
                failures.append(
                    "G6：docs/evidence/README.md 未链接到证据包 %s" % pack_rel
                )
            if pack_rel not in required_set:
                failures.append("G6：证据包 %s 未登记在 REQUIRED 中" % pack_rel)

    # 3. 逐证据包检查扩展名、零 NaN JSON 与 SHA-256 + 精确字节数
    for pack_dir in pack_dirs:
        pack_readme = pack_dir / "README.md"
        if not pack_readme.is_file():
            failures.append("G6：证据包缺少 Manifest 清单 %s" % display(pack_readme))
            continue

        readme_text = read_fn(pack_readme)
        declared, parse_errs = (
            parse_evidence_manifest(pack_readme, readme_text)
            if readme_text is not None
            else ({}, [])
        )
        failures.extend(parse_errs)

        disk_data_files = set()
        for dirpath, dirnames, filenames in os.walk(pack_dir):
            dirnames[:] = sorted(d for d in dirnames if d not in SKIP_DIRS)
            for fn in sorted(filenames):
                fpath = Path(dirpath) / fn
                ext = fpath.suffix.lower()
                if ext not in EVIDENCE_ALLOWED_EXTS:
                    failures.append(
                        "G6：%s 使用了禁止的扩展名（仅允许 .json/.html/.md）"
                        % display(fpath)
                    )
                    continue
                if ext == ".json":
                    try:
                        raw = fpath.read_bytes()
                        json.loads(
                            raw.decode("utf-8"), parse_constant=_reject_json_constant
                        )
                    except Exception as exc:
                        failures.append(
                            "G6：%s 严格 JSON（零 NaN/Infinity）校验失败：%s"
                            % (display(fpath), exc)
                        )
                if ext in EVIDENCE_DATA_EXTS:
                    disk_data_files.add(fpath.relative_to(pack_dir).as_posix())

        # 核验 Manifest 中声明的全部 SHA-256 与字节数
        for rel_fn, (lineno, decl_sha, decl_bytes) in sorted(declared.items()):
            target_file = (pack_dir / rel_fn).resolve()
            try:
                norm_rel = target_file.relative_to(pack_dir.resolve()).as_posix()
            except ValueError:
                failures.append(
                    "%s:%d：证据包 Manifest 声明了包外路径 %s"
                    % (display(pack_readme), lineno, rel_fn)
                )
                continue
            if not target_file.is_file():
                failures.append(
                    "%s:%d：Manifest 声明的归档文件不存在：%s"
                    % (display(pack_readme), lineno, rel_fn)
                )
                continue
            raw = target_file.read_bytes()
            actual_size = len(raw)
            actual_sha = hashlib.sha256(raw).hexdigest()
            if decl_bytes is None:
                failures.append(
                    "%s:%d：归档文件 %s 缺少精确字节数声明"
                    % (display(pack_readme), lineno, norm_rel)
                )
            elif decl_bytes != actual_size:
                failures.append(
                    "%s:%d：归档文件 %s 字节数不匹配（声明 %d != 实际 %d）"
                    % (display(pack_readme), lineno, norm_rel, decl_bytes, actual_size)
                )
            if decl_sha != actual_sha:
                failures.append(
                    "%s:%d：归档文件 %s SHA-256 漂移（声明 %s != 实际 %s）"
                    % (display(pack_readme), lineno, norm_rel, decl_sha, actual_sha)
                )
            else:
                verified_files += 1
                if verbose:
                    print(
                        "verified evidence",
                        display(target_file),
                        "%d B" % actual_size,
                        actual_sha[:12],
                    )
            disk_data_files.discard(norm_rel)

        # 核验磁盘上是否存在未登记 SHA-256 的数据文件
        for undeclared in sorted(disk_data_files):
            failures.append(
                "G6：%s 未在 %s 中登记 64 位 SHA-256 与精确字节数"
                % (display(pack_dir / undeclared), display(pack_readme))
            )

    return verified_files


def check_coverage_gate(read_fn, failures: list):
    """G5：非测试 .py 100% 现行文档链接覆盖率 + 现役 configs/*.json 覆盖与键值核验。"""
    # 1. 收集全仓 src/（含 legacy/ 与未来 src/loop_omni/ 子包）与 scripts/ 非测试 .py
    py_files = set()
    for base_name in ("src", "scripts"):
        base_dir = ROOT / base_name
        if not base_dir.is_dir():
            continue
        for dirpath, dirnames, filenames in os.walk(base_dir):
            dirnames[:] = sorted(
                d for d in dirnames if d not in SKIP_DIRS and d not in {"test", "tests"}
            )
            for fn in sorted(filenames):
                if (
                    fn.endswith(".py")
                    and fn != "__init__.py"
                    and not fn.startswith("test_")
                ):
                    py_files.add((Path(dirpath) / fn).resolve())

    # 2. 收集现行非归档文档中的全部本地链接目标
    active_doc_paths = []
    if (ROOT / "README.md").is_file():
        active_doc_paths.append((ROOT / "README.md").resolve())
    if (ROOT / "docs").is_dir():
        active_doc_paths.extend(walk_markdown(ROOT / "docs"))
    if (ROOT / "src").is_dir():
        for dirpath, dirnames, filenames in os.walk(ROOT / "src"):
            dirnames[:] = sorted(d for d in dirnames if d not in SKIP_DIRS)
            if "README.md" in filenames:
                active_doc_paths.append((Path(dirpath) / "README.md").resolve())
    if (ROOT / "scripts" / "README.md").is_file():
        active_doc_paths.append((ROOT / "scripts" / "README.md").resolve())

    linked_targets = set()
    for doc_path in sorted(set(active_doc_paths)):
        text = read_fn(doc_path)
        if text is None:
            continue
        for _ln, target in links(text):
            parsed = urlsplit(target)
            if (
                parsed.scheme
                and not (len(parsed.scheme) == 1 and target[1:2] == ":")
            ) or parsed.netloc:
                continue
            local = unquote(parsed.path)
            if not local:
                continue
            dest = (
                (ROOT / local.lstrip("/")).resolve()
                if local.startswith("/")
                else (doc_path.parent / local).resolve()
            )
            if dest.exists():
                linked_targets.add(dest)

    missing_py = sorted(py_files - linked_targets)
    for mp in missing_py:
        failures.append(
            "G5：非测试源码 %s 未在现行文档（README.md / docs/**/*.md / src/**/README.md / scripts/README.md）中建立有效相对链接"
            % display(mp)
        )

    # 3. 现役 configs/*.json 100% 覆盖与 model/train 键检查
    configs_dir = ROOT / "configs"
    cfg_readme = configs_dir / "README.md"
    cfg_links = set()
    if cfg_readme.is_file():
        cfg_text = read_fn(cfg_readme)
        if cfg_text is not None:
            for _ln, target in links(cfg_text):
                parsed = urlsplit(target)
                if parsed.scheme or parsed.netloc:
                    continue
                local = unquote(parsed.path)
                if local:
                    cfg_links.add((cfg_readme.parent / local).resolve())
    else:
        failures.append("G5：缺少配置入口文档 configs/README.md")

    if configs_dir.is_dir():
        for cf in sorted(configs_dir.glob("*.json")):
            cf_res = cf.resolve()
            try:
                obj = json.loads(
                    cf_res.read_bytes().decode("utf-8"),
                    parse_constant=_reject_json_constant,
                )
            except Exception as exc:
                failures.append("G5：配置 %s JSON 解析失败：%s" % (display(cf_res), exc))
                continue
            if (
                not isinstance(obj, dict)
                or not isinstance(obj.get("model"), dict)
                or not isinstance(obj.get("train"), dict)
            ):
                failures.append(
                    "G5：现役配置 %s 缺少顶层字典键 model 或 train" % display(cf_res)
                )
            if cfg_readme.is_file() and cf_res not in cfg_links:
                failures.append(
                    "G5：现役配置 %s 未在 configs/README.md 中建立相对链接"
                    % display(cf_res)
                )


def check_v040_ledger_gate(targets: list, read_fn, failures: list):
    """G7 静态部分：v0.4.0 封板参数账本跨文档一致性与零旧数残留检查。"""
    historical_arm_markers = ("geo_v4", "plan_a", "fixed_l2", "ctrl_4k", "历史", "旧版")
    for path in targets:
        rel = display(path)
        if rel not in V040_STRICT_LEDGER_DOCS and rel != V040_SEAL_EXP_DOC:
            continue
        text = read_fn(path)
        if text is None:
            continue
        body = without_code(text, inline=False)
        for label, num_str, _val in V040_SEALED_NUMS:
            if num_str not in body:
                failures.append(
                    "G7：%s 缺少 v0.4.0 封板权威参数 %s（%s）" % (rel, label, num_str)
                )
        if rel in V040_STRICT_LEDGER_DOCS:
            for lineno, line in enumerate(body.split("\n"), 1):
                for stale in V040_STALE_NUMS:
                    if stale in line:
                        failures.append(
                            "G7：%s:%d 残留旧版参数账本数 %s（封板总参应为 211,830,213）"
                            % (rel, lineno, stale)
                        )
        elif rel == V040_SEAL_EXP_DOC:
            for lineno, line in enumerate(body.split("\n"), 1):
                if ("封板" in line or "p341_v2" in line) and not any(
                    m in line for m in historical_arm_markers
                ):
                    for stale in V040_STALE_NUMS:
                        if stale in line:
                            failures.append(
                                "G7：%s:%d 在封板/p341_v2 描述行误写旧参数数 %s"
                                % (rel, lineno, stale)
                            )


def verify_model_params(failures: list, verbose: bool = False):
    """G7 可选实码对拍：按需导入 torch 与 LoopOmniV4Model 在 meta 设备上核验封板参数账本。"""
    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))
    cfg_path = ROOT / "configs" / "loop-omni-200m-v0.4.0-20b.json"
    if not cfg_path.is_file():
        failures.append("G7(--verify-model-params)：找不到 configs/loop-omni-200m-v0.4.0-20b.json")
        return

    try:
        import torch  # noqa: PLC0415
        from src.loop_omni_v4 import LoopOmniV4Config, LoopOmniV4Model  # noqa: PLC0415
        from src.sleep_v4 import sleep_trainable_parameters, sleep_waking_group_map  # noqa: PLC0415
    except Exception as exc:
        failures.append("G7(--verify-model-params)：导入模型失败：%s" % exc)
        return

    raw = json.loads(cfg_path.read_text(encoding="utf-8"))
    mc = raw["model"]
    n_embd = mc["depth"] * mc["aspect_ratio"]
    n_head = n_embd // mc["head_dim"]
    allowed = set(inspect.signature(LoopOmniV4Config).parameters.keys())
    v4_kw = {k: v for k, v in mc["loop_omni_v4"].items() if k in allowed}
    v4_kw["enable_sleep"] = True

    with torch.device("meta"):
        model = LoopOmniV4Model(
            LoopOmniV4Config(
                vocab_size=65536,
                n_embd=n_embd,
                n_head=n_head,
                head_dim=mc["head_dim"],
                sequence_len=mc["sequence_len"],
                **v4_kw,
            )
        )

    def unique_numel(params):
        seen = set()
        total = 0
        for p in params:
            pid = id(p)
            if pid not in seen:
                seen.add(pid)
                total += p.numel()
        return total

    total_p = unique_numel(model.parameters())
    sleep_wings_p = unique_numel(sleep_trainable_parameters(model))
    wake_p = total_p - sleep_wings_p
    gmap = sleep_waking_group_map(model)
    named = dict(model.named_parameters())
    sleep_plastic_p = unique_numel(named[name] for name in gmap)
    sleep_tensors = len(gmap)

    actual = {
        "总唯一参数": total_p,
        "清醒路径参数": wake_p,
        "睡眠双翼参数": sleep_wings_p,
        "6 组睡眠可塑矩阵参数": sleep_plastic_p,
    }
    for label, num_str, expected in V040_SEALED_NUMS:
        if actual[label] != expected:
            failures.append(
                "G7(--verify-model-params)：%s 实码不符（实测 %s != 封板 %s）"
                % (label, f"{actual[label]:,}", num_str)
            )
    if sleep_tensors != V040_SEALED_SLEEP_TENSORS:
        failures.append(
            "G7(--verify-model-params)：6 组睡眠矩阵张量数不符（实测 %d != 封板 %d）"
            % (sleep_tensors, V040_SEALED_SLEEP_TENSORS)
        )
    if verbose:
        print(
            "verified model params (meta):",
            f"total={total_p:,}",
            f"wake={wake_p:,}",
            f"sleep_wings={sleep_wings_p:,}",
            f"sleep_plastic={sleep_plastic_p:,}",
            f"tensors={sleep_tensors}",
        )


def resolve_targets(raw_paths: list, failures: list):
    """展开 CLI 路径参数（支持文件与目录），返回 (markdown_targets, explicit_roots)。"""
    if not raw_paths:
        return walk_markdown(ROOT), []

    targets = []
    explicit_roots = []
    for raw in raw_paths:
        p = (ROOT / raw).resolve()
        if not p.exists():
            failures.append("指定路径不存在：%s" % raw)
            continue
        explicit_roots.append(p)
        if p.is_dir():
            targets.extend(walk_markdown(p))
        else:
            targets.append(p)
    return sorted(set(targets)), explicit_roots


def select_evidence_scope(explicit_roots: list):
    """根据 CLI 范围决定 G6 是全量检查 docs/evidence 还是局部检查指定证据包。"""
    ev_root = (ROOT / "docs" / "evidence").resolve()
    if not ev_root.is_dir():
        return (not explicit_roots), []

    all_packs = sorted(
        d.resolve()
        for d in ev_root.iterdir()
        if d.is_dir() and d.name not in SKIP_DIRS
    )
    if not explicit_roots:
        return True, all_packs

    full_ev = False
    selected = set()
    for er in explicit_roots:
        if er == ev_root or ev_root in er.parents or er in ev_root.parents:
            # er == ROOT, ROOT/docs, or ROOT/docs/evidence -> full evidence gate
            if er == ev_root or er in ev_root.parents:
                full_ev = True
                selected.update(all_packs)
            else:
                for pack in all_packs:
                    if er == pack or pack in er.parents:
                        selected.add(pack)
    return full_ev, sorted(selected)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("paths", nargs="*", help="可选指定校验的 .md 文件或目录（相对仓库根目录）")
    parser.add_argument("--verbose", action="store_true", help="输出每份已检文档与证据校验明细")
    parser.add_argument("--skip-required", action="store_true", help="跳过 G1 REQUIRED 必达入口存在性检查")
    parser.add_argument("--skip-coverage", action="store_true", help="跳过 G5 非测试 .py 与 configs/*.json 100%% 覆盖率检查")
    parser.add_argument("--strict-prose", action="store_true", help="在 G4 启用公式后散文 >= 60 非空白字符严格门禁")
    parser.add_argument("--verify-model-params", action="store_true", help="在 G7 按需导入 LoopOmniV4Model 实码核验封板参数账本")
    args = parser.parse_args(argv)

    failures = []
    texts = {}
    anchor_cache = {}
    checked_links = 0

    targets, explicit_roots = resolve_targets(args.paths, failures)

    # G1：REQUIRED 必达入口注册表
    if not args.paths and not args.skip_required:
        failures.extend(
            "G1：必要路径不存在：%s" % rel
            for rel in REQUIRED
            if not (ROOT / rel).exists()
        )

    def read(path: Path):
        res = path.resolve()
        if res not in texts:
            try:
                texts[res] = res.read_text(encoding="utf-8-sig")
            except (OSError, UnicodeError) as error:
                failures.append("G2：%s 不能作为 UTF-8 读取（%s）" % (display(res), error))
                texts[res] = None
        return texts[res]

    def get_anchors(path: Path, content: str):
        res = path.resolve()
        if res not in anchor_cache:
            anchor_cache[res] = anchors(content)
        return anchor_cache[res]

    # G2 + G3 + G4：逐文档校验
    for path in targets:
        text = read(path)
        if text is None:
            continue
        archived_doc = is_archived(path)

        # G2：替代字符与控制字符
        for lineno, line in enumerate(text.split("\n"), 1):
            if "\ufffd" in line or any(
                ord(ch) < 32 and ch not in "\t\r" for ch in line
            ):
                failures.append("G2：%s:%d 存在替代字符或控制字符" % (display(path), lineno))

        # G3：三类本地链接、锚点与 .gitignore 运行路径禁链
        for lineno, target in links(text):
            if not target.strip():
                failures.append("G3：%s:%d 空链接目标" % (display(path), lineno))
                continue
            parsed = urlsplit(target)
            if (
                parsed.scheme
                and not (len(parsed.scheme) == 1 and target[1:2] == ":")
            ) or parsed.netloc:
                continue
            local = unquote(parsed.path)
            if local.startswith("/"):
                dest = (ROOT / local.lstrip("/")).resolve()
            else:
                dest = (path.parent / local).resolve() if local else path.resolve()
            checked_links += 1

            if not archived_doc and is_gitignored_runtime_target(dest):
                failures.append(
                    "G3：%s:%d 现行非归档文档禁止链接 .gitignore 运行路径：%s（请改用反引号或链接至 docs/evidence/）"
                    % (display(path), lineno, target)
                )
                continue

            if not dest.exists():
                failures.append("G3：%s:%d 本地目标不存在：%s" % (display(path), lineno, target))
                continue

            if parsed.fragment and dest.is_file() and dest.suffix.lower() == ".md":
                other = read(dest)
                if other is not None:
                    frag = unquote(parsed.fragment)
                    if frag not in get_anchors(dest, other):
                        failures.append(
                            "G3：%s:%d 标题锚点不存在：%s" % (display(path), lineno, target)
                        )

        # G4：数学公式平衡、KaTeX 禁宏与公式后散文门禁（跳过 archived/）
        if not archived_doc:
            check_math_and_prose(path, text, args.strict_prose, failures)

        if args.verbose:
            print("checked", display(path))

    # G5：非测试 .py 与 configs/*.json 100% 覆盖率门禁
    if not args.paths and not args.skip_coverage:
        check_coverage_gate(read, failures)

    # G6：docs/evidence/ 字节锁、白名单、零 NaN 与 SHA-256 精确核验
    full_ev, pack_dirs = select_evidence_scope(explicit_roots)
    verified_evidence = 0
    if full_ev or pack_dirs:
        verified_evidence = check_evidence_gate(
            full_ev, pack_dirs, read, failures, verbose=args.verbose
        )

    # G7：v0.4.0 封板参数账本跨文档一致性 + 可选实码对拍
    check_v040_ledger_gate(targets, read, failures)
    if args.verify_model_params:
        verify_model_params(failures, verbose=args.verbose)

    for failure in failures:
        print("FAIL", failure)
    print(
        "%s：%d 份文档，%d 个本地链接，%d 份证据校验，%d 个问题"
        % (
            "FAIL" if failures else "PASS",
            len(targets),
            checked_links,
            verified_evidence,
            len(failures),
        )
    )
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
