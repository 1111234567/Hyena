"""BPE 分词器测试：训练、编解码往返、存储、字节表、分块无损。"""
from __future__ import annotations

import json
import random

import pytest

from src.bpe import BPETokenizer, SPLIT_PATTERN, split_chunks
from src.tokenizer import load_tokenizer

def _random_filler() -> str:
    rng = random.Random(42)
    chars = (
        "的一是不了人我在有他这为之大来以个中上们到说国和地也子时道出而要于就下得可你年生自会那后能对着事其里所去行过家十用发天如然作方成者多日都三小军二无同么经法当起与好看学进种将还分此心前又定见只主没公从"
        "abcdefghijklmnopqrstuvwxyz0123456789"
    )
    raw = "".join(rng.choice(chars) for _ in range(20000))
    return "\n".join(raw[i:i + 100] for i in range(0, len(raw), 100))


CORPUS = (
    "机器学习是人工智能的一个分支。机器学习算法通过数据学习规律。" * 40
    + "hello world, this is a test. hello world again! " * 40
    + "数字 12345 与 emoji 🐱 和换行\n\n都在这里。" * 20
    + _random_filler()
)


@pytest.fixture(scope="module")
def tok():
    return BPETokenizer.train(iter([CORPUS]), vocab_size=512)


def test_vocab_structure(tok):
    assert tok.num_merges == tok.vocab_size - 257
    assert tok.bos_id == tok.vocab_size - 1
    assert tok.vocab_size == 512


def test_roundtrip(tok):
    for s in ["hello world", "中文与 English 混合 123", "emoji 🐱 测试",
              "换行\r\n与\t制表符", "机器学习"]:
        assert tok.decode(tok.encode(s)) == s


def test_roundtrip_corpus(tok):
    assert tok.decode(tok.encode(CORPUS)) == CORPUS


def test_roundtrip_fuzz(tok):
    rng = random.Random(0)
    for _ in range(30):
        chars = []
        for _ in range(60):
            cp = rng.randint(1, 0x10FFFF)
            if 0xD800 <= cp <= 0xDFFF:
                continue
            chars.append(chr(cp))
        s = "".join(chars)
        assert tok.decode(tok.encode(s)) == s


def test_special_token_skipped_on_decode(tok):
    ids = tok.encode("hi") + [tok.bos_id] + tok.encode("!")
    assert tok.decode(ids) == "hi!"


def test_encode_has_no_special(tok):
    assert tok.bos_id not in tok.encode(CORPUS)


def test_token_bytes(tok):
    tb = tok.token_bytes()
    assert len(tb) == tok.vocab_size
    assert tb[tok.bos_id] == 0.0
    # 单字节 token 的字节数为 1；合并 token 的字节数等于其组成字节数
    assert tb[ord("a")] == 1.0
    assert float(tb.sum()) >= 1.0 * 256


def test_split_chunks_lossless():
    import re
    rng = random.Random(1)
    samples = [CORPUS, "", "a", "中", "\n\n\r\n", "  空格  ", "_下划线_", "ｆｕｌｌｗｉｄｔｈＦＵＬＬ"]
    for _ in range(20):
        chars = []
        for _ in range(80):
            cp = rng.randint(1, 0x2FFFF)
            if 0xD800 <= cp <= 0xDFFF:
                continue
            chars.append(chr(cp))
        samples.append("".join(chars))
    pattern = re.compile(SPLIT_PATTERN)
    for s in samples:
        chunks = split_chunks(s)
        assert "".join(chunks) == s
        assert "".join(pattern.findall(s)) == s


def test_save_load_roundtrip(tok, tmp_path):
    tok.save(tmp_path)
    loaded = BPETokenizer.load(tmp_path)
    assert loaded.vocab_size == tok.vocab_size
    assert loaded.bos_id == tok.bos_id
    assert loaded.fingerprint == tok.fingerprint
    assert loaded.encode(CORPUS) == tok.encode(CORPUS)


def test_save_load_file_contents(tok, tmp_path):
    path = tok.save(tmp_path)
    payload = json.loads(path.read_text(encoding="utf-8"))
    assert payload["version"] == 1
    assert payload["vocab_size"] == tok.vocab_size
    assert len(payload["merges"]) == tok.num_merges


def test_compression(tok):
    n_bytes = len(CORPUS.encode("utf-8"))
    n_tokens = len(tok.encode(CORPUS))
    assert n_tokens < n_bytes


def test_load_tokenizer_factory(tok, tmp_path):
    tok.save(tmp_path)
    t = load_tokenizer("bpe", tmp_path)
    assert t.vocab_size == tok.vocab_size
    assert t.encode("机器学习") == tok.encode("机器学习")


def test_load_tokenizer_factory_errors():
    with pytest.raises(ValueError):
        load_tokenizer("bpe", None)
    with pytest.raises(FileNotFoundError):
        load_tokenizer("bpe", "不存在的目录")


def test_train_stops_early_when_corpus_insufficient():
    small = "abababab" * 10
    t = BPETokenizer.train(iter([small]), vocab_size=1024)
    assert t.num_merges < 1024 - 257
    assert t.vocab_size == 256 + t.num_merges + 1
    assert t.decode(t.encode(small)) == small


def test_split_chunks_single_digit_isolated():
    """数字必须逐位独立切分，不吞前导空格、不合并多位数（保算术进位）。"""
    assert split_chunks(" 12345") == [" ", "1", "2", "3", "4", "5"]
    assert split_chunks("a98b") == ["a", "9", "8", "b"]
    assert split_chunks("2026年12月") == ["2", "0", "2", "6", "年", "1", "2", "月"]


def test_train_vocab_size_uint16_limit():
    """uint16 可容纳 0..65535（共 65536 个 token）；超过 65536 才报错。"""
    t = BPETokenizer.train(iter(["ab" * 10]), vocab_size=65536)
    assert t.vocab_size <= 65536
    with pytest.raises(ValueError, match="65536"):
        BPETokenizer.train(iter(["ab" * 10]), vocab_size=65537)
