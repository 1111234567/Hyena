"""文件资源管理：四资产域的白名单访问（列目录 / 打开 / 删除）。

四域：sources（登记的数据源）/ derived（编码产物）/ runs（训练输出）/
tokenizers（词表）。所有路径经 resolve + relative_to 校验，越界拒绝；
删除仅限单个文件（不允许目录树），二次确认与运行中拒绝由调用方负责。
"""
from __future__ import annotations

import subprocess
from pathlib import Path

DOMAIN_LABELS = {
    "sources": "数据集",
    "derived": "编码产物",
    "runs": "训练输出",
    "tokenizers": "词表",
}


def is_valid_domain(domain: str) -> bool:
    return domain in DOMAIN_LABELS


def resolve_in_base(base: Path, rel: str) -> Path | None:
    """把相对路径解析到 base 内；越界或非法返回 None。"""
    rel = (rel or "").replace("\\", "/").strip("/")
    if ".." in rel.split("/"):
        return None
    candidate = (base / rel).resolve() if rel else base.resolve()
    try:
        candidate.relative_to(base.resolve())
    except ValueError:
        return None
    return candidate


def list_dir(base: Path, rel: str = "") -> dict | None:
    """列目录：{path, rel, entries, total_size, file_count}；不存在或非法返回 None。

    entries 按「目录在前、名称字典序」排序；目录的 size 为 None。
    """
    target = resolve_in_base(base, rel)
    if target is None or not target.is_dir():
        return None
    entries = []
    total_size = 0
    file_count = 0
    try:
        for p in sorted(target.iterdir(), key=lambda x: (not x.is_dir(), x.name.lower())):
            try:
                st = p.stat()
            except OSError:
                continue
            is_dir = p.is_dir()
            entries.append({"name": p.name, "is_dir": is_dir,
                            "size": None if is_dir else st.st_size,
                            "mtime": st.st_mtime})
            if not is_dir:
                total_size += st.st_size
                file_count += 1
    except OSError:
        return None
    return {"path": str(target), "rel": rel.replace("\\", "/").strip("/"),
            "entries": entries, "total_size": total_size, "file_count": file_count}


def open_in_explorer(path: Path) -> None:
    """调用本机资源管理器打开目标（不等待；explorer 的退出码无意义）。"""
    subprocess.Popen(["explorer", str(path)])


def delete_file(base: Path, rel: str) -> Path:
    """删除 base 内的单个文件；非法路径或目录抛 ValueError。"""
    target = resolve_in_base(base, rel)
    if target is None or not (rel or "").strip("/"):
        raise ValueError("路径非法（越界或空）")
    if target == base.resolve():
        raise ValueError("不允许删除域根目录")
    if target.is_dir():
        raise ValueError("仅支持删除文件，不支持删除目录")
    if not target.is_file():
        raise ValueError(f"文件不存在：{rel}")
    target.unlink()
    return target
