"""文件域测试：白名单解析、列目录、删除保护（纯函数）。"""
from __future__ import annotations

import pytest

from src.files import (DOMAIN_LABELS, delete_file, is_valid_domain, list_dir,
                       resolve_in_base)


def test_domains():
    assert is_valid_domain("runs")
    assert is_valid_domain("derived")
    assert is_valid_domain("sources")
    assert is_valid_domain("tokenizers")
    assert not is_valid_domain("c")
    assert not is_valid_domain("")
    assert set(DOMAIN_LABELS) == {"sources", "derived", "runs", "tokenizers"}


def test_resolve_in_base(tmp_path):
    (tmp_path / "sub").mkdir()
    (tmp_path / "sub" / "a.txt").write_text("x", encoding="utf-8")

    assert resolve_in_base(tmp_path, "") == tmp_path.resolve()
    target = (tmp_path / "sub" / "a.txt").resolve()
    assert resolve_in_base(tmp_path, "sub/a.txt") == target
    assert resolve_in_base(tmp_path, "sub\\a.txt") == target
    # 越界与非法
    assert resolve_in_base(tmp_path, "../evil") is None
    assert resolve_in_base(tmp_path, "sub/../../evil") is None
    assert resolve_in_base(tmp_path, "..") is None


def test_list_dir(tmp_path):
    (tmp_path / "sub").mkdir()
    (tmp_path / "a.txt").write_bytes(b"x" * 100)
    (tmp_path / "b.txt").write_bytes(b"y" * 50)

    r = list_dir(tmp_path)
    assert r is not None
    names = [e["name"] for e in r["entries"]]
    assert names == ["sub", "a.txt", "b.txt"]       # 目录在前
    assert r["total_size"] == 150 and r["file_count"] == 2
    entry = next(e for e in r["entries"] if e["name"] == "sub")
    assert entry["is_dir"] and entry["size"] is None

    assert list_dir(tmp_path, "nope") is None
    assert list_dir(tmp_path, "../") is None


def test_delete_file(tmp_path):
    f = tmp_path / "a.bin"
    f.write_bytes(b"z" * 10)
    delete_file(tmp_path, "a.bin")
    assert not f.exists()

    with pytest.raises(ValueError):
        delete_file(tmp_path, "")                 # 空路径
    with pytest.raises(ValueError):
        delete_file(tmp_path, "..")               # 越界
    with pytest.raises(ValueError):
        delete_file(tmp_path, "../evil.bin")
    (tmp_path / "sub").mkdir()
    with pytest.raises(ValueError):
        delete_file(tmp_path, "sub")              # 目录
    with pytest.raises(ValueError):
        delete_file(tmp_path, "missing.bin")      # 不存在
