"""dataloader 模块测试：多文件顺序窗口流（切窗 / 跨文件 / 区间 / 位置恢复 / 前缀指纹）。"""
from __future__ import annotations

import threading
import time

import numpy as np
import pytest
import torch

from src.dataloader import AsyncCudaPrefetcher, TokenStream, take_eval_batches


def _make_shard(tmp_path, n: int, name: str = "s.npy", offset: int = 0):
    """构造长度 n 的分片，值为 offset + i（便于断言全局拼接次序）。"""
    arr = ((np.arange(n) + offset) % 60000).astype(np.uint16)
    p = tmp_path / name
    np.save(p, arr)
    return p


# ---------------------------------------------------------------------------
# 基本切窗
# ---------------------------------------------------------------------------

def test_batch_shapes(tmp_path):
    p = _make_shard(tmp_path, 1000)
    s = TokenStream(p, sequence_len=16, device=torch.device("cpu"))
    x, y = s.next_batch(4)
    assert x.shape == (4, 16) and y.shape == (4, 16)
    assert x.dtype == torch.int64 and y.dtype == torch.int64


def test_shift_relation(tmp_path):
    p = _make_shard(tmp_path, 1000)
    s = TokenStream(p, sequence_len=16, device=torch.device("cpu"))
    x, y = s.next_batch(1)
    assert x[0, 0].item() == 0
    assert torch.equal(y[0, :-1], x[0, 1:])
    assert y[0, -1].item() == 16


def test_windows_sequential(tmp_path):
    """窗口按流顺序推进（零丢弃恒等式：消费 N 行 → 位置 = 起点 + N × 行长）。"""
    p = _make_shard(tmp_path, 1000)
    s = TokenStream(p, sequence_len=16, device=torch.device("cpu"))
    x, _ = s.next_batch(3)
    assert s.pos == 3 * 17
    assert x[2, 0].item() == 2 * 17


def test_wraparound(tmp_path):
    p = _make_shard(tmp_path, 70)          # 行长 17 → 4 行满 + 余 2
    s = TokenStream(p, sequence_len=16, device=torch.device("cpu"))
    s.next_batch(4)                        # 4 行 → pos=68
    x, _ = s.next_batch(1)                 # 第 5 行放不下 → 回绕
    assert s.epoch == 1
    assert s.pos == 17
    assert x[0, 0].item() == 0             # 回绕后从流头重读


def test_multi_file_concatenation(tmp_path):
    """多分片视为一条流：跨文件窗口内容按全局次序无缝拼接。"""
    a = _make_shard(tmp_path, 100, "a.npy", offset=0)       # 全局 0..99
    b = _make_shard(tmp_path, 100, "b.npy", offset=100)     # 全局 100..199
    s = TokenStream([a, b], sequence_len=16, device=torch.device("cpu"))
    x, _y = s.next_batch(11)
    # 行 5 起点 = 5×17 = 85，跨文件：x[5][15] 为全局位置 100（b 的首 token）
    assert x[5, 15].item() == 100
    assert x[10, 0].item() == 170


# ---------------------------------------------------------------------------
# 区间（训练流止于 val 切点 / 验证流起于 val 切点）
# ---------------------------------------------------------------------------

def test_range_stop_wraps(tmp_path):
    """区间 [start, stop)：到 stop 不足一行 → 回绕到区间起点。"""
    p = _make_shard(tmp_path, 100)
    s = TokenStream(p, sequence_len=16, device=torch.device("cpu"), stop=(0, 50))
    s.next_batch(2)                        # 2 行 → pos=34（第三行 34+17 > 50）
    assert s.pos == 34
    x2, _ = s.next_batch(1)                # 回绕
    assert s.epoch == 1 and s.pos == 17
    assert x2[0, 0].item() == 0


def test_val_range_stream(tmp_path):
    """验证流：起始于区间端点，读到尾部回绕回端点。"""
    a = _make_shard(tmp_path, 100, "a.npy", offset=0)
    b = _make_shard(tmp_path, 200, "b.npy", offset=100)     # 全局 100..299
    s = TokenStream([a, b], sequence_len=16, device=torch.device("cpu"),
                    start=(1, 50))         # 起点 = 全局 150
    x, _ = s.next_batch(1)
    assert x[0, 0].item() == 150
    s.next_batch(7)                        # 共 8 行 → pos = 150 + 136 = 286
    assert s.pos == 286
    x2, _ = s.next_batch(1)                # 286 + 17 > 300 → 回绕到 150
    assert s.epoch == 1 and s.pos == 167
    assert x2[0, 0].item() == 150


def test_short_range_rejected(tmp_path):
    p = _make_shard(tmp_path, 100)
    with pytest.raises(ValueError, match="过短"):
        TokenStream(p, sequence_len=16, device=torch.device("cpu"), stop=(0, 10))


# ---------------------------------------------------------------------------
# 位置状态：精确恢复 / 前缀指纹
# ---------------------------------------------------------------------------

def test_state_roundtrip_precise(tmp_path):
    """状态往返：恢复后续读与连续读逐位一致。"""
    a = _make_shard(tmp_path, 300, "a.npy", offset=0)
    b = _make_shard(tmp_path, 300, "b.npy", offset=5000)
    s = TokenStream([a, b], sequence_len=16, device=torch.device("cpu"))
    s.next_batch(5)
    st = s.state()
    cont, _ = s.next_batch(4)
    s.load_state(st)
    re_, _ = s.next_batch(4)
    assert torch.equal(cont, re_)


def test_state_prefix_hash_guard(tmp_path):
    """语料前缀变化（分片被改写）→ 恢复显式报错。"""
    a = _make_shard(tmp_path, 300, "a.npy")
    b = _make_shard(tmp_path, 300, "b.npy", offset=10)
    s = TokenStream([a, b], sequence_len=16, device=torch.device("cpu"))
    s.next_batch(10)
    st = s.state()
    del s                                   # 释放 mmap 句柄（Windows 上改写才有窗口）
    _make_shard(tmp_path, 350, "a.npy")   # 改写 a（尺寸变化）
    s2 = TokenStream([a, b], sequence_len=16, device=torch.device("cpu"))
    with pytest.raises(ValueError, match="已发生变化"):
        s2.load_state(st)


def test_state_prefix_hash_allows_append(tmp_path):
    """语料追加（新分片排在后面）不影响已有位置的恢复。"""
    a = _make_shard(tmp_path, 300, "a.npy")
    b = _make_shard(tmp_path, 300, "b.npy", offset=10)
    s = TokenStream([a, b], sequence_len=16, device=torch.device("cpu"))
    s.next_batch(10)
    st = s.state()
    c = _make_shard(tmp_path, 300, "c.npy", offset=20)     # 追加
    s2 = TokenStream([a, b, c], sequence_len=16, device=torch.device("cpu"))
    s2.load_state(st)
    assert s2.pos == st["pos"]


def test_old_state_format_rejected(tmp_path):
    """旧代（水位线）位置记录恢复 → 显式报错。"""
    p = _make_shard(tmp_path, 100)
    s = TokenStream(p, sequence_len=16, device=torch.device("cpu"))
    with pytest.raises(ValueError, match="旧代"):
        s.load_state({"cursor": 3, "epoch": 0})


def test_seek_bounds(tmp_path):
    p = _make_shard(tmp_path, 100)
    s = TokenStream(p, sequence_len=16, device=torch.device("cpu"))
    s.seek(50)
    assert s.pos == 50
    x, _ = s.next_batch(1)
    assert x[0, 0].item() == 50
    with pytest.raises(ValueError, match="越界"):
        s.seek(101)


# ---------------------------------------------------------------------------
# 评估批次
# ---------------------------------------------------------------------------

def test_eval_batches(tmp_path):
    p = _make_shard(tmp_path, 1000)
    s = TokenStream(p, sequence_len=16, device=torch.device("cpu"))
    bs = take_eval_batches(s, 2, 3)
    assert len(bs) == 2
    assert bs[0][0].shape == (3, 16)
    bs2 = take_eval_batches(s, 2, 3)       # reset 语义：再取一次完全一致（固定评估集）
    assert torch.equal(bs[0][0], bs2[0][0])


# ---------------------------------------------------------------------------
# AsyncCudaPrefetcher：异步双缓冲预取 / 游标不超前 / 线程回收 / 泛型 reset_mask
# ---------------------------------------------------------------------------

def _prefetch_devices() -> list[str]:
    return ["cpu", "cuda"] if torch.cuda.is_available() else ["cpu"]


@pytest.mark.parametrize("dev_name", _prefetch_devices())
def test_prefetcher_matches_token_stream_and_non_aliasing(tmp_path, dev_name: str):
    """预取批次与 TokenStream 顺序读取逐位一致（含跨文件与回绕），连续保存多批无缓冲别名。"""
    a = _make_shard(tmp_path, 120, "a.npy", offset=0)
    b = _make_shard(tmp_path, 120, "b.npy", offset=1000)
    dev = torch.device(dev_name)
    ref_stream = TokenStream([a, b], sequence_len=16, device=dev)
    pref_stream = TokenStream([a, b], sequence_len=16, device=dev)

    ref_batches = [ref_stream.next_batch(3) for _ in range(8)]
    got_batches = []
    with AsyncCudaPrefetcher(pref_stream, n_rows=3, device=dev, num_buffers=2) as loader:
        for _ in range(8):
            got_batches.append(loader.next_batch())
        assert loader.state() == ref_stream.state()
        assert loader.state_dict() == ref_stream.state_dict()
        assert pref_stream.state() == ref_stream.state()

    for (rx, ry), (gx, gy) in zip(ref_batches, got_batches):
        assert gx.device.type == dev.type and gy.device.type == dev.type
        assert torch.equal(gx.cpu(), rx.cpu())
        assert torch.equal(gy.cpu(), ry.cpu())


@pytest.mark.parametrize("dev_name", _prefetch_devices())
def test_prefetcher_cursor_never_overshoots_on_checkpoint(tmp_path, dev_name: str):
    """后台线程超前预取双缓冲时，游标 state 必须严格停留在「已消费的最后一个 batch」。"""
    p = _make_shard(tmp_path, 2000)
    dev = torch.device(dev_name)
    s = TokenStream(p, sequence_len=16, device=dev)
    init_state = s.state()

    with AsyncCudaPrefetcher(s, n_rows=4, device=dev, num_buffers=2) as loader:
        # 故意等待后台把 2 个缓冲槽全部预取满
        time.sleep(0.05)
        assert loader.state() == init_state
        assert s.state() == init_state
        assert loader.pos == 0 and loader.epoch == 0

        # 消费 2 个批次后再次等待后台超前填满
        loader.next_batch()
        loader.next_batch()
        time.sleep(0.05)
        expected_pos = 2 * 4 * 17
        assert loader.pos == expected_pos
        assert loader.state()["pos"] == expected_pos
        assert s.state()["pos"] == expected_pos
        ckpt_state = loader.state()

        # 续读下一批，记录预期值
        cont_x, cont_y = loader.next_batch()

    # 退出 with 后从 ckpt_state 恢复新流，续读必须逐位一致
    s_resume = TokenStream(p, sequence_len=16, device=dev)
    s_resume.load_state(ckpt_state)
    res_x, res_y = s_resume.next_batch(4)
    assert torch.equal(res_x.cpu(), cont_x.cpu())
    assert torch.equal(res_y.cpu(), cont_y.cpu())


def test_prefetcher_close_recycles_thread_and_releases_mmap(tmp_path):
    """__exit__/close() 幂等回收后台线程无泄露，且在 Windows 上释放底层 mmap 句柄。"""
    p = _make_shard(tmp_path, 500, "s.npy")
    s = TokenStream(p, sequence_len=16, device=torch.device("cpu"))
    before_threads = {t.ident for t in threading.enumerate()}

    loader = AsyncCudaPrefetcher(s, n_rows=2, device="cpu", num_buffers=2)
    assert loader.is_alive()
    loader.next_batch()
    loader.close()
    loader.close()  # 幂等
    assert not loader.is_alive()

    after_threads = {t.ident for t in threading.enumerate()}
    assert after_threads <= before_threads
    with pytest.raises(RuntimeError, match="已关闭"):
        loader.next_batch()

    # 释放原流与预取器后允许改写分片文件（验证无残留 mmap 句柄）
    del loader, s
    _make_shard(tmp_path, 600, "s.npy")


def test_prefetcher_load_state_seek_reset_and_dynamic_rows(tmp_path):
    """运行中调用 load_state / seek / reset / 动态 n_rows 均丢弃旧预取并从新位置精确续读。"""
    p = _make_shard(tmp_path, 1000)
    s = TokenStream(p, sequence_len=16, device=torch.device("cpu"))
    with AsyncCudaPrefetcher(s, n_rows=2, device="cpu", num_buffers=2) as loader:
        x0, _ = loader.next_batch()
        st1 = loader.state()
        x1, _ = loader.next_batch()
        assert x1[0, 0].item() == 2 * 17

        loader.load_state(st1)
        x1_again, _ = loader.next_batch()
        assert torch.equal(x1_again, x1)

        loader.reset()
        x0_again, _ = loader.next_batch()
        assert torch.equal(x0_again, x0)

        loader.seek(100)
        xs, _ = loader.next_batch()
        assert xs[0, 0].item() == 100

        # 动态切换 n_rows
        x4, y4 = loader.next_batch(4)
        assert x4.shape == (4, 16) and y4.shape == (4, 16)
        assert loader.pos == 100 + 17 * 2 + 17 * 4


@pytest.mark.parametrize("dev_name", _prefetch_devices())
def test_prefetcher_generic_loader_with_reset_mask_and_rollback(dev_name: str):
    """泛型 loader 返回 (x, y, reset_mask)：支持 pinned CUDA 预取、精确 state_dict 与 close() 回滚。"""
    class DummyMaskLoader:
        def __init__(self):
            self.cursor = 0

        def next_batch(self, n_rows: int):
            base = self.cursor
            self.cursor += 1
            x = torch.full((n_rows, 8), base, dtype=torch.int64)
            y = x + 1
            reset_mask = torch.zeros((n_rows, 8), dtype=torch.bool)
            reset_mask[:, 0] = True
            return x, y, reset_mask

        def state_dict(self) -> dict:
            return {"cursor": self.cursor}

        def load_state_dict(self, s: dict) -> None:
            self.cursor = int(s["cursor"])

    raw = DummyMaskLoader()
    dev = torch.device(dev_name)
    with AsyncCudaPrefetcher(raw, n_rows=2, device=dev, num_buffers=2) as loader:
        time.sleep(0.05)
        assert loader.state_dict() == {"cursor": 0}
        x0, y0, m0 = next(loader)
        assert x0.device.type == dev.type and m0.device.type == dev.type
        assert m0.dtype == torch.bool and bool(m0[0, 0].item()) is True
        assert int(x0[0, 0].item()) == 0 and int(y0[0, 0].item()) == 1
        assert loader.state_dict() == {"cursor": 1}
        x1, _, _ = loader.next_batch()
        assert int(x1[0, 0].item()) == 1
        assert loader.state_dict() == {"cursor": 2}
    # close() 后底层泛型 loader 游标已回滚到最后消费位置（不被预取污染）
    assert raw.cursor == 2


def test_prefetcher_finite_iterator_and_error_propagation():
    """有限迭代器正常触发 StopIteration；后台异常在已就绪批次消费完后准确抛出。"""
    items = [(torch.tensor([i]), torch.tensor([i + 1])) for i in range(3)]
    with AsyncCudaPrefetcher(iter(items), device="cpu", num_buffers=2) as loader:
        out = [int(x.item()) for x, _ in loader]
    assert out == [0, 1, 2]

    def _failing_gen():
        yield (torch.tensor([10]), torch.tensor([11]))
        raise ValueError("boom-in-producer")

    with AsyncCudaPrefetcher(_failing_gen(), device="cpu", num_buffers=2) as loader:
        x0, _ = loader.next_batch()
        assert int(x0.item()) == 10
        with pytest.raises(ValueError, match="boom-in-producer"):
            loader.next_batch()
