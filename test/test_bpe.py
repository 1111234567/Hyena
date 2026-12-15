"""BPE / SuperBPE 分词器测试：v1 兼容、v2 两阶段、256 控制槽、BPE-Dropout、原生/Python 逐位一致、tok_train 进度。"""
from __future__ import annotations

import hashlib
import json
import random
from pathlib import Path

import pytest

from src import _bpe_native, tok_train
from src.bpe import (
    BPETokenizer,
    NAMED_SPECIAL_TOKENS,
    SPLIT_PATTERN,
    STAGE2_PATTERN,
    default_special_tokens,
    split_chunks,
    split_stage2_segments,
)
from src.tokenizer import load_tokenizer

PROJECT_ROOT = Path(__file__).resolve().parents[1]
BPE32K_DIR = PROJECT_ROOT / "assets" / "tokenizer" / "bpe-32k"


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

SUPERBPE_CORPUS = (
    "机器学习是人工智能的一个分支。机器学习算法通过数据学习规律，但是必须保证质量。\n" * 40
    + "in the world of machine learning, it is a great idea to use SuperBPE in the model. " * 40
    + "def __init__(self, x=12345, y=67890):\n    return self.x + self.y\n" * 30
    + "算式 12345 + 67890 = 80235 与 2026年12月15日 a98b aaaa aaaaa ababab\r\n\n" * 25
    + _random_filler()
)


@pytest.fixture(scope="module")
def tok():
    return BPETokenizer.train(iter([CORPUS]), vocab_size=512)


@pytest.fixture(scope="module")
def super_tok():
    return BPETokenizer.train(
        iter([SUPERBPE_CORPUS]),
        vocab_size=1024,
        superbpe_transition=640,
        num_special=256,
    )


# ------------------------------------------------------------------
# 既有 v1 经典 BPE 回归测试（全部保持原样语义）

def test_vocab_structure(tok):
    assert tok.num_merges == tok.vocab_size - 257
    assert tok.bos_id == tok.vocab_size - 1
    assert tok.vocab_size == 512
    assert tok.version == 1
    assert tok.is_superbpe is False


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
    s2_pattern = re.compile(STAGE2_PATTERN)
    for s in samples:
        chunks = split_chunks(s)
        assert "".join(chunks) == s
        assert "".join(pattern.findall(s)) == s
        segs = split_stage2_segments(s)
        assert "".join(segs) == s
        assert "".join(s2_pattern.findall(s)) == s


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
    assert split_stage2_segments(" 12345 + 67890") == [
        " ", "1", "2", "3", "4", "5", " + ", "6", "7", "8", "9", "0"
    ]
    assert split_stage2_segments("2026年12月") == ["2", "0", "2", "6", "年", "1", "2", "月"]


def test_train_vocab_size_uint16_limit():
    """uint16 可容纳 0..65535（共 65536 个 token）；超过 65536 才报错。"""
    t = BPETokenizer.train(iter(["ab" * 10]), vocab_size=65536)
    assert t.vocab_size <= 65536
    with pytest.raises(ValueError, match="65536"):
        BPETokenizer.train(iter(["ab" * 10]), vocab_size=65537)


# ------------------------------------------------------------------
# 现网 bpe-32k (v1) 零破坏兼容测试

def test_existing_bpe32k_backward_compat():
    if not (BPE32K_DIR / "tokenizer.json").is_file():
        pytest.skip("bpe-32k 不存在")
    t = BPETokenizer.load(BPE32K_DIR)
    assert t.version == 1
    assert t.is_superbpe is False
    assert t.vocab_size == 32768
    assert t.bos_id == 32767
    assert t.num_special == 1
    assert t.fingerprint == "bpe-32768-3f9f0162"
    blob = json.dumps(t.merges, separators=(",", ":")).encode("utf-8")
    assert t.fingerprint == f"bpe-{t.vocab_size}-{hashlib.md5(blob).hexdigest()[:8]}"
    sample = "机器学习 12345 hello world\n下一行"
    ids = t.encode(sample)
    assert t.decode(ids) == sample
    assert t.decode(t.encode(sample, dropout=0.1, rng=7)) == sample
    tb = t.token_bytes()
    assert len(tb) == 32768
    assert tb[t.bos_id] == 0.0


# ------------------------------------------------------------------
# 256 原生控制词槽与 SuperBPE v2 规格测试

def test_default_special_tokens_256():
    specs = default_special_tokens(256)
    assert len(specs) == 256
    assert len(set(specs)) == 256
    assert specs[:len(NAMED_SPECIAL_TOKENS)] == list(NAMED_SPECIAL_TOKENS)
    assert specs[0] == "<|bos|>"
    assert specs[1] == "<|eos|>"
    assert specs[2] == "<|pad|>"
    for required in (
        "<think>", "</think>", "<vzoom>", "</vzoom>", "<azoom>", "</azoom>",
        "<zoom_obs>", "</zoom_obs>", "<frame_s>", "<frame_e>",
        "<audio_s>", "<audio_e>", "<im_start>", "<im_end>",
        "<plan>", "</plan>", "<tool_call>", "</tool_call>", "<tool_res>", "</tool_res>",
    ):
        assert required in specs
    assert specs[23] == "<|ctrl_023|>"
    assert specs[255] == "<|ctrl_255|>"


def test_superbpe_v2_structure_and_specials(super_tok, tmp_path):
    assert super_tok.version == 2
    assert super_tok.is_superbpe is True
    assert super_tok.vocab_size == 1024
    assert super_tok.num_special == 256
    assert super_tok.superbpe_transition == 640
    assert super_tok.stage1_merges == 640 - 256
    assert super_tok.stage2_merges == (1024 - 256 - 256) - (640 - 256)
    assert super_tok.bos_id == 256 + super_tok.num_merges
    assert super_tok.bos_id == 768
    assert super_tok.special_to_id["<|bos|>"] == super_tok.bos_id
    assert super_tok.special_to_id["<think>"] == super_tok.bos_id + 3
    assert super_tok.special_to_id["<frame_s>"] == super_tok.bos_id + 11
    assert super_tok.special_to_id["<frame_e>"] == super_tok.bos_id + 12
    assert super_tok.special_to_id["<audio_s>"] == super_tok.bos_id + 13
    assert super_tok.special_to_id["<audio_e>"] == super_tok.bos_id + 14

    # Stage-1 与 Stage-2 合并对互不重复
    assert len(set(super_tok.merges)) == len(super_tok.merges)

    # 全部 256 个 special token 的字节数为 0.0
    tb = super_tok.token_bytes()
    assert len(tb) == super_tok.vocab_size
    assert all(tb[super_tok.bos_id + i] == 0.0 for i in range(256))
    assert all(tb[i] >= 1.0 for i in range(super_tok.bos_id))

    # decode 默认跳过所有特殊词；skip_special_tokens=False 原样输出名称
    seq = (
        [super_tok.special_to_id["<|bos|>"]]
        + super_tok.encode("中文")
        + [super_tok.special_to_id["<think>"]]
        + super_tok.encode("推理")
        + [super_tok.special_to_id["</think>"], super_tok.special_to_id["<|eos|>"]]
    )
    assert super_tok.decode(seq) == "中文推理"
    assert super_tok.decode(seq, skip_special_tokens=False) == "<|bos|>中文<think>推理</think><|eos|>"

    # 存盘与加载往返
    path = super_tok.save(tmp_path)
    payload = json.loads(path.read_text(encoding="utf-8"))
    assert payload["version"] == 2
    assert payload["superbpe_transition"] == 640
    assert payload["stage2_pattern"] == STAGE2_PATTERN
    assert len(payload["special_tokens"]) == 256
    assert payload["bos_id"] == super_tok.bos_id

    # fingerprint 口径与 console_data.py 保持一致
    blob = json.dumps(payload["merges"], separators=(",", ":")).encode("utf-8")
    assert super_tok.fingerprint == f"bpe-{super_tok.vocab_size}-{hashlib.md5(blob).hexdigest()[:8]}"

    loaded = load_tokenizer("bpe", tmp_path)
    assert loaded.version == 2
    assert loaded.fingerprint == super_tok.fingerprint
    assert loaded.superbpe_transition == super_tok.superbpe_transition
    assert loaded.special_tokens == super_tok.special_tokens
    assert loaded.encode(SUPERBPE_CORPUS) == super_tok.encode(SUPERBPE_CORPUS)


def test_superbpe_cross_whitespace_and_digit_isolation(super_tok):
    # Stage-2 应确实学到跨空白超级词（token 文本中间含空格）
    s2_texts = [
        super_tok._id_bytes[super_tok.superbpe_transition + i].decode("utf-8", errors="replace")
        for i in range(super_tok.stage2_merges)
    ]
    assert any(" " in s.strip() for s in s2_texts), f"Stage-2 未学到跨词超级词: {s2_texts[:20]}"

    # Stage-2 绝不产生跨越换行的合并，也绝不把数字并入任何多字节 token
    for tid in range(256, super_tok.bos_id):
        raw = super_tok._id_bytes[tid]
        text = raw.decode("utf-8", errors="ignore")
        assert not any(ch.isdigit() for ch in text), f"发现含数字的合并 token id={tid}: {text!r}"
        if "\n" in text or "\r" in text:
            assert set(text) <= {" ", "\t", "\r", "\n"}, f"发现跨换行正文合并 id={tid}: {text!r}"

    # 编码数字算式时，每个数字必为单字节独立 token
    expr = " 12345 + 67890"
    ids = super_tok.encode(expr)
    assert super_tok.decode(ids) == expr
    digit_tokens = [super_tok._id_bytes[i].decode("utf-8") for i in ids if super_tok._id_bytes[i].isdigit()]
    assert digit_tokens == list("1234567890")
    assert all(len(super_tok._id_bytes[i]) == 1 for i in ids if super_tok._id_bytes[i].isdigit())


def test_superbpe_bpe_dropout_lossless_and_stochastic(super_tok):
    sample = "in the world of machine learning, 机器学习是人工智能的一个分支。12345 + 67890\n"
    det = super_tok.encode(sample)
    assert super_tok.decode(det) == sample
    assert super_tok.encode(sample, dropout=0.0) == det

    # 固定种子可复现
    a1 = super_tok.encode(sample, dropout=0.1, rng=random.Random(123))
    a2 = super_tok.encode(sample, dropout=0.1, rng=random.Random(123))
    assert a1 == a2
    assert super_tok.decode(a1) == sample

    # 不同种子产生多样切分且 100% 无损
    variants = set()
    for seed in range(20):
        ids = super_tok.encode(sample, dropout=0.2, rng=seed)
        assert super_tok.decode(ids) == sample
        variants.add(tuple(ids))
    assert len(variants) >= 3

    # 极端 dropout=1.0 退化为纯字节但依然 100% 无损
    raw_ids = super_tok.encode(sample, dropout=1.0, rng=0)
    assert raw_ids == list(sample.encode("utf-8"))
    assert super_tok.decode(raw_ids) == sample

    # dropout 不污染确定性缓存
    assert super_tok.encode(sample) == det

    # 非法 dropout 报错
    with pytest.raises(ValueError):
        super_tok.encode(sample, dropout=-0.01)
    with pytest.raises(ValueError):
        super_tok.encode(sample, dropout=1.01)


def test_native_and_python_bit_exact_parity():
    """原生 C++17 加速内核与纯 Python 兜底路径在 Classic BPE 与 SuperBPE 上均必须逐位一致。"""
    if not _bpe_native.is_available():
        pytest.skip(f"原生编译器不可用: {_bpe_native.last_error()}")

    sample = (
        "机器学习是人工智能的一个分支。机器学习算法通过数据学习规律。\n" * 20
        + "in the world of code, def foo(a, b): return a + b  # 12345\n" * 20
        + "aaaa aaaaa bbbbb abababab ccccc 2026年12月\r\n" * 15
    )

    # Classic v1
    c_nat = BPETokenizer.train(iter([sample]), vocab_size=400, use_native=True)
    c_py = BPETokenizer.train(iter([sample]), vocab_size=400, use_native=False)
    assert c_nat.merges == c_py.merges
    assert c_nat.fingerprint == c_py.fingerprint
    assert c_nat.encode(sample) == c_py.encode(sample)

    # SuperBPE v2
    s_nat = BPETokenizer.train(
        iter([sample]), vocab_size=640, superbpe_transition=420, num_special=32, use_native=True
    )
    s_py = BPETokenizer.train(
        iter([sample]), vocab_size=640, superbpe_transition=420, num_special=32, use_native=False
    )
    assert s_nat.merges == s_py.merges
    assert s_nat.superbpe_transition == s_py.superbpe_transition
    assert s_nat.fingerprint == s_py.fingerprint
    assert s_nat.encode(sample) == s_py.encode(sample)


def test_tok_train_cli_superbpe_and_progress_json(tmp_path):
    """验证 tok_train 支持 SuperBPE 参数、多子桶均衡读取并原子写出完整 progress.json。"""
    corpus_dir = tmp_path / "corpus"
    (corpus_dir / "bucket_a").mkdir(parents=True)
    (corpus_dir / "bucket_b").mkdir(parents=True)
    (corpus_dir / "bucket_a" / "a.jsonl").write_text(
        "\n".join(json.dumps({"text": "机器学习与人工智能 " * 40}) for _ in range(10)) + "\n",
        encoding="utf-8",
    )
    (corpus_dir / "bucket_b" / "b.jsonl").write_text(
        "\n".join(json.dumps({"text": "in the world of python code " * 40}) for _ in range(10)) + "\n",
        encoding="utf-8",
    )
    out_dir = tmp_path / "out_superbpe"
    tok_train.main([
        "--corpus", str(corpus_dir),
        "--vocab-size", "640",
        "--superbpe-transition", "360",
        "--num-special", "32",
        "--max-chars", "20000",
        "--log-every", "50",
        "--out", str(out_dir),
    ])

    prog_path = out_dir / "progress.json"
    assert prog_path.is_file()
    prog = json.loads(prog_path.read_text(encoding="utf-8"))
    for key in (
        "status", "stage", "stage_label", "merges_done", "total_merges",
        "stage1_merges", "stage2_merges", "vocab_size", "chars_read",
        "target_chars", "merges_per_sec", "elapsed_s", "eta_s",
        "compression_bpt", "updated_at",
    ):
        assert key in prog, f"progress.json 缺少字段: {key}"
    assert prog["status"] == "done"
    assert prog["merges_done"] == prog["total_merges"]
    assert prog["chars_read"] > 0
    assert prog["compression_bpt"] is not None and prog["compression_bpt"] > 1.0

    loaded = BPETokenizer.load(out_dir)
    assert loaded.version == 2
    assert loaded.num_special == 32
    assert loaded.decode(loaded.encode("机器学习 in the world 12345")) == "机器学习 in the world 12345"
