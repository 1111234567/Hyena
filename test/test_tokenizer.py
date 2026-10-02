"""tokenizer 模块测试：编解码往返、特殊 token、字节表。"""
from __future__ import annotations

from src.tokenizer import ByteTokenizer, load_tokenizer


def test_roundtrip():
    t = ByteTokenizer()
    for s in ["hello world", "中文与 English 混合 123", "emoji 🐱 测试"]:
        assert t.decode(t.encode(s)) == s


def test_special_token_skipped_on_decode():
    t = ByteTokenizer()
    assert t.decode([104, 105, t.bos_id, 33]) == "hi!"


def test_token_bytes():
    t = ByteTokenizer()
    tb = t.token_bytes()
    assert len(tb) == t.vocab_size == 257
    assert tb[65] == 1.0
    assert tb[t.bos_id] == 0.0


def test_load_tokenizer():
    t = load_tokenizer("byte")
    assert t.vocab_size == 257
    assert t.fingerprint == "byte-v1"
