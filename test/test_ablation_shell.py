# -*- coding: utf-8 -*-
"""统一消融外壳 `engine/ablation.py` 与 `scripts/run_v040_cloud_ablation.py` 薄壳化自包含单测。

严格不依赖并发重构中的 `src/train.py` 训练实现，全部训练路径通过轻量自包含模型与注入
`train_fn` 验证：
1. 静态 AST 门禁：零导入 `src.train` 下划线私有符号、零导入 `src.legacy`、薄壳行数达标；
2. PEP 562 惰性导出：`src.loop_omni` / `src.loop_omni.engine` 零提前加载 `torch` 与 `ablation`；
3. `run_ablation_arm`：`final.pt` 与 `step_*.pt` 自动加载、多探针套件调度、原子 `summary.json` +
   `DONE_RC.txt` 落盘、`--resume` 跳过已完成臂 / 续训未完成与扩步臂、`--eval-only`、异常落盘 `1`；
4. 模拟 DDP 峰值显存 `all_reduce(MAX)` + 先解散进程组再 Rank-0 评测顺序与非主进程静默；
5. `run_ablation_cli`：`--arm` / `--arms` / `--list-arms` / `--steps` / `--out-dir` / `--resume` /
   `--probes` / `--dry-run` 及参数校验；
6. `scripts/run_v040_cloud_ablation.py` 全 9 臂注册、全部原 CLI 参数解析与 `--help` 退出码 0、
   以及导出的 `summary.json` 与冻结证据 `docs/evidence/v040-ablation-500m/tier1_32k_p341_v2_summary.json`
   顶层与全部嵌套字段 100% 逐键对齐。
"""
from __future__ import annotations

import ast
import json
import math
from pathlib import Path
import subprocess
import sys
from typing import Any

import numpy as np
import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

from src.config import derive
from src.loop_omni.engine import ablation as abl_mod
from src.loop_omni.engine.ablation import (
    DONE_RC_FILENAME,
    SUMMARY_FILENAME,
    NoopRunLogger,
    is_arm_completed,
    run_ablation_arm,
    run_ablation_cli,
)
from src.loop_omni.engine.checkpoint import save_checkpoint
from src.loop_omni.engine.dist import DistContext
from src.loop_omni.spec import ArmSpec, call_with_supported_kwargs
from src.sleep_books import SLEEP_BOOK_INDEX_DTYPE, SLEEP_BOOKS_FORMAT
from src.tokenizer import load_tokenizer

REPO_ROOT = Path(__file__).resolve().parents[1]
FROZEN_V040_SUMMARY = (
    REPO_ROOT / "docs" / "evidence" / "v040-ablation-500m" / "tier1_32k_p341_v2_summary.json"
)
V040_SCRIPT_PATH = REPO_ROOT / "scripts" / "run_v040_cloud_ablation.py"
ABLATION_MODULE_PATH = REPO_ROOT / "src" / "loop_omni" / "engine" / "ablation.py"


# ---------------------------------------------------------------------------
# 轻量自包含玩具模型（完整支持 val_bpb / long_books / l2_diagnostics / pareto_4d / copy / b1_bench）
# ---------------------------------------------------------------------------

class _ToySlotAttn(nn.Module):
    def __init__(self, d_model: int, n_head: int) -> None:
        super().__init__()
        self.n_head = int(n_head)
        self.head_dim = int(d_model // n_head)
        self.enable_adaptive_l2_pages = True
        self.wq = nn.Linear(d_model, d_model, bias=False)
        self.q_norm = nn.Identity()

    def prepare_kv_cache(
        self,
        x: torch.Tensor,
        *,
        eta_tilde: torch.Tensor | None = None,
        doc_id: torch.Tensor | None = None,
        modality_id: torch.Tensor | None = None,
        enable_slot_compression: bool = True,
        enable_l2_pages: bool = True,
        record_stats: bool = False,
        precompress: bool = True,
        tau_cold: torch.Tensor | None = None,
        tau_hot: torch.Tensor | None = None,
    ) -> dict[str, Any]:
        _ = (
            eta_tilde,
            doc_id,
            modality_id,
            enable_slot_compression,
            enable_l2_pages,
            record_stats,
            precompress,
            tau_cold,
            tau_hot,
        )
        dev = x.device
        L = int(x.size(1))
        H = self.n_head
        dh = self.head_dim
        slots_per_h = max(16, min(32, L // 8))
        head_offs = [h * slots_per_h for h in range(H + 1)]
        s_tot = head_offs[-1]
        gen = torch.Generator(device="cpu").manual_seed(1234)
        slot_k = torch.randn(s_tot, dh, generator=gen).to(dev)

        p_starts: list[int] = []
        p_cnts: list[int] = []
        p_close: list[int] = []
        p_kmean: list[torch.Tensor] = []
        p_disp: list[float] = []
        p_offs: list[int] = [0]
        page_sz = 4
        for h in range(H):
            s0, s1 = head_offs[h], head_offs[h + 1]
            cur = s0
            while cur < s1:
                c = min(page_sz, s1 - cur)
                ks = slot_k[cur : cur + c]
                km = ks.mean(dim=0)
                disp = float(((ks - km).pow(2).sum(dim=-1).mean().clamp_min(1e-6).sqrt()).item())
                p_starts.append(cur)
                p_cnts.append(c)
                frac = float(cur + c - s0) / float(max(s1 - s0, 1))
                p_close.append(min(L - 2, max(1, int(frac * (L // 2)))))
                p_kmean.append(km)
                p_disp.append(disp)
                cur += c
            p_offs.append(len(p_starts))

        return {
            "compressed": {
                "K_slot": slot_k,
                "head_offs": torch.tensor(head_offs, dtype=torch.int32, device=dev),
            },
            "l2_pages": {
                "page_slot_start": torch.tensor(p_starts, dtype=torch.int32, device=dev),
                "page_slot_cnt": torch.tensor(p_cnts, dtype=torch.int32, device=dev),
                "page_head_offs": torch.tensor(p_offs, dtype=torch.int32, device=dev),
                "page_close_pos": torch.tensor(p_close, dtype=torch.int32, device=dev),
                "page_k_mean": torch.stack(p_kmean, dim=0),
                "page_disp": torch.tensor(p_disp, dtype=torch.float32, device=dev),
            },
        }


class _ToyCoreBlock(nn.Module):
    def __init__(self, d_model: int, n_head: int) -> None:
        super().__init__()
        self.pre_attn_norm = nn.Identity()
        self.attn = _ToySlotAttn(d_model, n_head)


class _ToyV4CompatibleLM(nn.Module):
    """自包含极小模型：完整实现 v0.4.0 全部探针接口（零 NVRTC/大权重开销）。"""

    def __init__(self, vocab_size: int = 256, d_model: int = 32, n_head: int = 4) -> None:
        super().__init__()
        self.vocab_size = int(vocab_size)
        self.d_model = int(d_model)
        self.n_head = int(n_head)
        self.cfg = type("_Cfg", (), {"tie_embeddings": True, "vocab_size": self.vocab_size})()
        self.wte = nn.Embedding(self.vocab_size, self.d_model)
        self.proj = nn.Linear(self.d_model, self.d_model, bias=False)
        self.norm_f = nn.LayerNorm(self.d_model)
        self.core = nn.ModuleList([_ToyCoreBlock(self.d_model, self.n_head)])
        self.register_buffer("tau_cold", torch.tensor(1.25))
        self.register_buffer("tau_hot", torch.tensor(1.10))
        self.register_buffer("tau_bw", torch.tensor(-0.07))
        self.register_buffer("b_ctrl_loop", torch.tensor(1.41))
        self.register_buffer("alpha_loop_buf", torch.tensor(1.07))
        self.register_buffer("lambda_loop", torch.tensor(0.10))
        self.last_probes: dict[str, torch.Tensor] = {}
        self.bos_id = 0

    def num_params(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def set_bos_id(self, bos_id: int) -> None:
        self.bos_id = int(bos_id)

    def forward_waking_prelude(self, x: torch.Tensor, **kwargs: Any) -> dict[str, torch.Tensor]:
        _ = kwargs
        b, t = x.shape
        h = self.wte(x)
        return {
            "e_anchor": h,
            "eta_l1": torch.zeros((b, t, self.n_head), device=x.device, dtype=h.dtype),
            "modality_id": torch.zeros((b, t), device=x.device, dtype=torch.int32),
        }

    def forward(
        self,
        idx: torch.Tensor,
        targets: torch.Tensor | None = None,
        *,
        reset_mask: torch.Tensor | None = None,
        doc_id: torch.Tensor | None = None,
        beta_compute: float = 1.0,
        beta_cold: float = 1.0,
        beta_hot: float = 1.0,
        beta_bw: float = 1.0,
        record_stats: bool = True,
        last_token_only: bool = False,
        loop_steps: int | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        _ = (reset_mask, doc_id, loop_steps)
        h = self.norm_f(self.proj(self.wte(idx)))
        if record_stats:
            self.last_probes = {
                "depth_mean": torch.tensor(2.8 / float(beta_compute)),
                "slot_rate": torch.tensor(0.20 / float(beta_cold)),
                "slot_min_head_rate": torch.tensor(0.14 / float(beta_cold)),
                "slot_max_head_rate": torch.tensor(0.26 / float(beta_cold)),
                "page_rate": torch.tensor(0.065 / float(beta_hot)),
                "hot_pages_per_tok": torch.tensor(0.013 / float(beta_cold * beta_hot)),
                "avg_page_slots": torch.tensor(15.0 * float(beta_hot)),
                "fetch_rate": torch.tensor(0.25 / float(beta_bw)),
                "bw_slots_per_tok": torch.tensor(50.0 / float(beta_bw)),
                "tau_cold": self.tau_cold.detach().clone(),
                "tau_hot": self.tau_hot.detach().clone(),
                "tau_bw": self.tau_bw.detach().clone(),
                "b_ctrl_loop": self.b_ctrl_loop.detach().clone(),
                "alpha_loop": self.alpha_loop_buf.detach().clone(),
                "lambda_loop": self.lambda_loop.detach().clone(),
            }
        if last_token_only and targets is None:
            logits = F.linear(h[:, -1:, :].float(), self.wte.weight.float())
            return logits, None
        logits = F.linear(h.float(), self.wte.weight.float())
        loss = None
        if targets is not None:
            loss = F.cross_entropy(
                logits.reshape(-1, logits.size(-1)),
                targets.reshape(-1),
                ignore_index=-100,
            )
        return logits, loss

    def prefill(self, idx: torch.Tensor, **kwargs: Any) -> tuple[torch.Tensor, dict[str, Any]]:
        _ = kwargs
        logits, _ = self.forward(idx, None, record_stats=False, last_token_only=True)
        return logits, {"pos": int(idx.size(1))}

    def step_decode(self, tok: torch.Tensor, state: dict[str, Any], **kwargs: Any) -> tuple[torch.Tensor, dict[str, Any]]:
        _ = kwargs
        logits, _ = self.forward(tok, None, record_stats=False, last_token_only=True)
        return logits, {"pos": int(state.get("pos", 0)) + 1}


# ---------------------------------------------------------------------------
# 合成语料 / 长书 / 配置夹具
# ---------------------------------------------------------------------------

def _make_synthetic_corpus_and_books(
    tmp_path: Path,
    *,
    book_len: int = 4200,
    n_books: int = 4,
) -> tuple[Path, Path]:
    corpus_path = tmp_path / "tiny_corpus.txt"
    text_block = ("The quick brown fox jumps over the lazy dog 0123456789. " * 240) + "\n"
    corpus_path.write_text(text_block * 20, encoding="utf-8")

    lb_dir = tmp_path / "tiny_books"
    lb_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(2026)
    all_toks = rng.integers(32, 122, size=n_books * book_len, dtype=np.uint16)
    all_toks.tofile(lb_dir / "tokens.bin")
    idx_arr = np.zeros(n_books, dtype=SLEEP_BOOK_INDEX_DTYPE)
    for bi in range(n_books):
        idx_arr[bi]["tok_start"] = bi * book_len
        idx_arr[bi]["tok_len"] = book_len
        idx_arr[bi]["split"] = 1 if bi >= max(1, n_books // 2) else 0
    idx_arr.tofile(lb_dir / "books_index.bin")
    (lb_dir / "manifest.json").write_text(
        json.dumps(
            {
                "format": SLEEP_BOOKS_FORMAT,
                "gate_passed": True,
                "total_tokens": int(all_toks.size),
                "total_books": n_books,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    return corpus_path, lb_dir


def _make_tiny_v4_config_file(tmp_path: Path, corpus_path: Path) -> Path:
    base = json.loads((REPO_ROOT / "configs" / "loop-omni-200m-v0.4.0-20b.json").read_text(encoding="utf-8"))
    base["name"] = "loop-omni-200m-v0.4.0-500m-ablation"
    base["model"]["sequence_len"] = 64
    base["data"] = {
        "kind": "byte",
        "corpus": str(corpus_path),
        "val_fraction": 0.1,
        "tokenizer_dir": None,
    }
    base["train"].update(
        {
            "total_tokens": 3 * 256,
            "batch_tokens": 256,
            "micro_batch_size": 2,
            "warmup_steps": 1,
            "log_every": 1,
            "seed": 42,
        }
    )
    base["eval"].update({"eval_every": 10, "eval_batches": 2, "sample_every": -1})
    base["checkpoint"]["save_every"] = 3
    cfg_path = tmp_path / "tiny_v4_cfg.json"
    cfg_path.write_text(json.dumps(base, ensure_ascii=False, indent=2), encoding="utf-8")
    return cfg_path


def _make_fake_train_fn(
    call_log: list[dict[str, Any]],
    *,
    ckpt_style: str = "final",
    stopped: bool = False,
    raise_exc: Exception | None = None,
):
    def _fake_train(cfg, run, *, arm, arm_dir: Path, device, resume: bool = False, dist_ctx=None) -> dict[str, Any]:
        call_log.append(
            {
                "arm": arm.name,
                "steps": int(cfg.train.num_steps),
                "resume": bool(resume),
                "rank": int(getattr(dist_ctx, "rank", 0)),
                "world_size": int(getattr(dist_ctx, "world_size", 1)),
                "logger_type": type(run).__name__,
            }
        )
        if raise_exc is not None:
            raise raise_exc

        is_main = bool(getattr(dist_ctx, "is_main", True))
        if is_main:
            tok = load_tokenizer("byte", None)
            cfg_copy = derive(json.loads((arm_dir / "intent.json").read_text(encoding="utf-8"))) if (arm_dir / "intent.json").is_file() else cfg
            cfg_copy.model.vocab_size = tok.vocab_size
            m = _ToyV4CompatibleLM(vocab_size=tok.vocab_size).to("cpu")
            step_done = int(cfg.train.num_steps)
            if ckpt_style == "final":
                torch.save({"model": m.state_dict(), "step": step_done}, arm_dir / "final.pt")
            else:
                opt = torch.optim.SGD(m.parameters(), lr=1e-3)
                save_checkpoint(
                    arm_dir / "checkpoints" / f"step_{step_done:06d}.pt",
                    step=step_done,
                    model=m,
                    optimizer=opt,
                    data_state={},
                    cfg=cfg_copy,
                    tokenizer=tok,
                )
        return {"steps": int(cfg.train.num_steps), "stopped": bool(stopped)}

    return _fake_train


# ---------------------------------------------------------------------------
# 1. 静态 AST 安全门禁 & PEP 562 惰性导出检查
# ---------------------------------------------------------------------------

def test_zero_private_train_imports_zero_legacy_and_thin_script_size():
    """静态 AST 校验：零导入 `src.train` 私有符号、零导入 `src.legacy`、薄壳行数在目标区间内。"""
    for path in (ABLATION_MODULE_PATH, V040_SCRIPT_PATH):
        src_text = path.read_text(encoding="utf-8")
        tree = ast.parse(src_text, filename=str(path))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    assert not alias.name.startswith("src.legacy"), f"{path} 导入了 legacy: {alias.name}"
                    if path == V040_SCRIPT_PATH:
                        assert alias.name != "src.train", f"{path} 不得直接导入 src.train"
            elif isinstance(node, ast.ImportFrom):
                mod = node.module or ""
                assert not mod.startswith("src.legacy"), f"{path} 导入了 legacy: {mod}"
                if mod == "src.train":
                    assert path != V040_SCRIPT_PATH, f"{path} 不得从 src.train 导入任何符号"
                    for alias in node.names:
                        assert not alias.name.startswith("_"), (
                            f"{path} 严禁导入 src.train 私有符号: {alias.name}"
                        )

    script_lines = V040_SCRIPT_PATH.read_text(encoding="utf-8").splitlines()
    assert 160 <= len(script_lines) <= 260, f"薄壳行数偏离预期 (~180-260L): 实测 {len(script_lines)} L"


def test_lazy_imports_and_top_level_exports():
    """校验 `src.loop_omni` 与 `src.loop_omni.engine` 惰性导出不提前加载 `torch` 与 `ablation`。"""
    code = (
        "import sys; "
        "import src.loop_omni as lo; "
        "import src.loop_omni.engine as eng; "
        "assert 'torch' not in sys.modules, 'torch eagerly imported'; "
        "assert 'src.loop_omni.engine.ablation' not in sys.modules, 'ablation eagerly imported'; "
        "assert lo.run_ablation_arm is eng.run_ablation_arm; "
        "assert lo.run_ablation_cli is eng.run_ablation_cli; "
        "print('LAZY_OK')"
    )
    proc = subprocess.run(
        [sys.executable, "-B", "-c", code],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        encoding="utf-8",
        check=False,
    )
    assert proc.returncode == 0, f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    assert "LAZY_OK" in proc.stdout


# ---------------------------------------------------------------------------
# 2. run_ablation_arm：训练 -> final.pt / step_*.pt -> 多探针 -> 原子写盘 & --resume
# ---------------------------------------------------------------------------

def test_run_ablation_arm_final_pt_probes_atomic_write_and_resume(tmp_path):
    """验证 `run_ablation_arm` 加载 `final.pt`、多探针运行、原子落盘、`--resume` 跳过与扩步续训。"""
    corpus_path, lb_dir = _make_synthetic_corpus_and_books(tmp_path, book_len=600, n_books=4)
    cfg_path = _make_tiny_v4_config_file(tmp_path, corpus_path)
    out_dir = tmp_path / "ablation_runs"

    arm = ArmSpec(
        name="toy_arm_a",
        description="Lightweight test arm",
        base_config=str(cfg_path),
        arch="loop_omni_v4",
        model_overrides={"loop_omni_v4": {"enable_adaptive_l2_pages": True}},
        train_overrides={"long_book_ratio": 0.0, "long_seq_len": 0},
        probe_suites=("val_bpb", "copy", "b1_bench"),
    )

    calls: list[dict[str, Any]] = []
    train_fn = _make_fake_train_fn(calls, ckpt_style="final")
    build_fn = lambda model_cfg, compute_dtype=None: _ToyV4CompatibleLM(vocab_size=model_cfg.vocab_size)

    summary = run_ablation_arm(
        arm,
        out_dir=out_dir,
        project_root=REPO_ROOT,
        device="cpu",
        steps=3,
        long_books_dir=lb_dir,
        train_fn=train_fn,
        build_model_fn=build_fn,
        suite_kwargs={
            "copy": {"n_samples": 4, "seed": 7},
            "b1_bench": {"prefill_len": 16, "decode_len": 4, "warmup_iters": 1, "measure_iters": 1},
        },
    )

    arm_dir = out_dir / "toy_arm_a"
    assert len(calls) == 1
    assert summary["arm"] == "toy_arm_a"
    assert summary["checkpoint"] == "final.pt"
    assert summary["step"] == 3
    assert summary["train"]["steps_completed"] == 3
    assert summary["eval"]["val_bpb"] is not None and math.isfinite(summary["eval"]["val_bpb"])
    assert "val_bpb_details" in summary["eval"]
    assert "copy" in summary["eval"] and "b1_bench" in summary["eval"]

    # 原子落盘校验：无残留 .tmp 文件，DONE_RC.txt == "0"，summary.json 严格无 NaN
    assert (arm_dir / SUMMARY_FILENAME).is_file()
    assert (arm_dir / DONE_RC_FILENAME).read_text(encoding="utf-8").strip() == "0"
    assert not list(arm_dir.glob("*.tmp"))
    disk_summary = json.loads((arm_dir / SUMMARY_FILENAME).read_text(encoding="utf-8"))
    assert disk_summary == summary

    done, cached = is_arm_completed(arm_dir, target_steps=3)
    assert done is True and cached == summary

    # --resume 对已完成臂直接跳过（train_fn 不再调用）
    summary_skip = run_ablation_arm(
        arm,
        out_dir=out_dir,
        project_root=REPO_ROOT,
        device="cpu",
        steps=3,
        resume=True,
        long_books_dir=lb_dir,
        train_fn=train_fn,
        build_model_fn=build_fn,
    )
    assert len(calls) == 1
    assert summary_skip == summary

    # --resume 扩步至 steps=5 时不再跳过，应传 resume=True 续训
    summary_ext = run_ablation_arm(
        arm,
        out_dir=out_dir,
        project_root=REPO_ROOT,
        device="cpu",
        steps=5,
        resume=True,
        long_books_dir=lb_dir,
        train_fn=train_fn,
        build_model_fn=build_fn,
        suite_kwargs={
            "copy": {"n_samples": 4, "seed": 7},
            "b1_bench": {"prefill_len": 16, "decode_len": 4, "warmup_iters": 1, "measure_iters": 1},
        },
    )
    assert len(calls) == 2
    assert calls[-1]["resume"] is True and calls[-1]["steps"] == 5
    assert summary_ext["step"] == 5

    # --eval-only 跳过训练并仍跑评测
    summary_eval_only = run_ablation_arm(
        arm,
        out_dir=out_dir,
        project_root=REPO_ROOT,
        device="cpu",
        steps=5,
        resume=True,
        eval_only=True,
        long_books_dir=lb_dir,
        train_fn=train_fn,
        build_model_fn=build_fn,
        suite_kwargs={
            "copy": {"n_samples": 4, "seed": 7},
            "b1_bench": {"prefill_len": 16, "decode_len": 4, "warmup_iters": 1, "measure_iters": 1},
        },
    )
    assert len(calls) == 2
    assert summary_eval_only["step"] == 5

    # 异常路径写出 DONE_RC.txt == "1" 且不跳过后续 --resume
    fail_arm = arm.with_overrides(name="toy_arm_fail")
    fail_calls: list[dict[str, Any]] = []
    with pytest.raises(RuntimeError, match="boom"):
        run_ablation_arm(
            fail_arm,
            out_dir=out_dir,
            project_root=REPO_ROOT,
            device="cpu",
            steps=2,
            train_fn=_make_fake_train_fn(fail_calls, raise_exc=RuntimeError("boom")),
            build_model_fn=build_fn,
        )
    fail_dir = out_dir / "toy_arm_fail"
    assert (fail_dir / DONE_RC_FILENAME).read_text(encoding="utf-8").strip() == "1"
    done_fail, _ = is_arm_completed(fail_dir, target_steps=2)
    assert done_fail is False


# ---------------------------------------------------------------------------
# 3. 模拟 DDP：峰值显存 all_reduce -> 先解散进程组再 Rank-0 评测 & 非主 rank 静默
# ---------------------------------------------------------------------------

def test_ddp_all_reduce_cleanup_order_and_worker_rank(tmp_path, monkeypatch):
    """验证多卡 DDP 下：先 all_reduce(MAX) + barrier + cleanup_distributed，再由 Rank-0 加载权重评测。"""
    corpus_path, lb_dir = _make_synthetic_corpus_and_books(tmp_path, book_len=600, n_books=4)
    cfg_path = _make_tiny_v4_config_file(tmp_path, corpus_path)
    out_dir = tmp_path / "ddp_sim"

    arm = ArmSpec(
        name="ddp_arm",
        base_config=str(cfg_path),
        arch="loop_omni_v4",
        train_overrides={"long_book_ratio": 0.0, "long_seq_len": 0},
        probe_suites=("val_bpb",),
    )

    events: list[str] = []

    monkeypatch.setattr(abl_mod.dist, "is_available", lambda: True)
    monkeypatch.setattr(abl_mod.dist, "is_initialized", lambda: True)

    def _fake_all_reduce(t: torch.Tensor, op=None):
        _ = op
        events.append("all_reduce")
        t[0] = 12.345
        t[1] = 14.567

    monkeypatch.setattr(abl_mod.dist, "all_reduce", _fake_all_reduce)
    monkeypatch.setattr(abl_mod, "ddp_barrier", lambda: events.append("barrier"))
    monkeypatch.setattr(abl_mod, "cleanup_distributed", lambda: events.append("cleanup_distributed"))
    monkeypatch.setattr(abl_mod, "broadcast_object", lambda obj, src=0: obj)

    calls: list[dict[str, Any]] = []
    base_train = _make_fake_train_fn(calls, ckpt_style="final")

    def _tracked_train(**kw):
        events.append("train")
        return call_with_supported_kwargs(base_train, **kw)

    def _tracked_build(model_cfg, compute_dtype=None):
        _ = compute_dtype
        events.append("rank0_build_model")
        return _ToyV4CompatibleLM(vocab_size=model_cfg.vocab_size)

    # Rank 0 顺序检查：train -> all_reduce -> barrier -> cleanup_distributed -> rank0_build_model
    ctx_r0 = DistContext(
        distributed=True, rank=0, local_rank=0, world_size=2, backend="gloo", device=torch.device("cpu")
    )
    summary_r0 = run_ablation_arm(
        arm,
        out_dir=out_dir,
        project_root=REPO_ROOT,
        dist_ctx=ctx_r0,
        steps=2,
        long_books_dir=lb_dir,
        train_fn=_tracked_train,
        build_model_fn=_tracked_build,
    )
    assert summary_r0["train"]["world_size"] == 2
    assert summary_r0["train"]["peak_vram_alloc_gib"] == pytest.approx(12.345, abs=1e-3)
    assert summary_r0["train"]["peak_vram_res_gib"] == pytest.approx(14.567, abs=1e-3)
    assert events.index("train") < events.index("all_reduce")
    assert events.index("all_reduce") < events.index("cleanup_distributed")
    assert events.index("cleanup_distributed") < events.index("rank0_build_model")

    # Rank 1 行为检查：使用 NoopRunLogger、不执行 Rank-0 评测且返回空字典
    events.clear()
    calls.clear()
    ctx_r1 = DistContext(
        distributed=True, rank=1, local_rank=1, world_size=2, backend="gloo", device=torch.device("cpu")
    )
    out_r1 = run_ablation_arm(
        arm,
        out_dir=tmp_path / "ddp_sim_r1",
        project_root=REPO_ROOT,
        dist_ctx=ctx_r1,
        steps=2,
        long_books_dir=lb_dir,
        train_fn=_tracked_train,
        build_model_fn=_tracked_build,
    )
    assert out_r1 == {}
    assert calls[0]["logger_type"] == NoopRunLogger.__name__
    assert "rank0_build_model" not in events
    assert "all_reduce" in events and "cleanup_distributed" in events


# ---------------------------------------------------------------------------
# 4. run_ablation_cli：--arms / --arm / --list-arms / --probes / --dry-run / --resume
# ---------------------------------------------------------------------------

def test_run_ablation_cli_multi_arm_dry_run_probes_and_resume(tmp_path):
    """验证统一多臂 CLI：列表、dry-run、多臂顺序执行、聚合落盘、`--probes` 覆写与 `--resume` 断点续跑。"""
    corpus_path, lb_dir = _make_synthetic_corpus_and_books(tmp_path, book_len=600, n_books=4)
    cfg_path = _make_tiny_v4_config_file(tmp_path, corpus_path)
    out_dir = tmp_path / "cli_out"

    arms = [
        ArmSpec(
            name="arm_alpha",
            description="Baseline alpha",
            base_config=str(cfg_path),
            arch="loop_omni_v4",
            train_overrides={"long_book_ratio": 0.0, "long_seq_len": 0},
            probe_suites=("val_bpb",),
        ),
        ArmSpec(
            name="arm_beta",
            description="Variant beta",
            base_config=str(cfg_path),
            arch="loop_omni_v4",
            train_overrides={"long_book_ratio": 0.0, "long_seq_len": 0},
            probe_suites=("val_bpb",),
        ),
    ]

    # --list-arms
    listed = run_ablation_cli(arms, ["--list-arms"])
    assert listed == {"arms": ["arm_alpha", "arm_beta"]}

    # 缺少 --arm / --arms 退出码 2；互斥同时传退出码 2
    with pytest.raises(SystemExit) as e_missing:
        run_ablation_cli(arms, [])
    assert e_missing.value.code == 2
    with pytest.raises(SystemExit) as e_both:
        run_ablation_cli(arms, ["--arm", "arm_alpha", "--arms", "arm_beta"])
    assert e_both.value.code == 2

    calls: list[dict[str, Any]] = []
    train_fn = _make_fake_train_fn(calls, ckpt_style="final")
    build_fn = lambda model_cfg, compute_dtype=None: _ToyV4CompatibleLM(vocab_size=model_cfg.vocab_size)

    # --dry-run 不调用 train_fn 也不写 summary.json
    dry = run_ablation_cli(
        arms,
        ["--arms", "all", "--steps", "2", "--out-dir", str(out_dir), "--dry-run", "--device", "cpu"],
        train_fn=train_fn,
        build_model_fn=build_fn,
    )
    assert len(calls) == 0
    assert set(dry.keys()) == {"arm_alpha", "arm_beta"}
    assert dry["arm_alpha"]["dry_run"] is True and dry["arm_beta"]["steps"] == 2
    assert not (out_dir / "ablation_summary.json").exists()

    # 多臂顺序执行 + --probes 覆写
    res_multi = run_ablation_cli(
        arms,
        [
            "--arms", "arm_alpha,arm_beta",
            "--steps", "2",
            "--out-dir", str(out_dir),
            "--long-books-dir", str(lb_dir),
            "--probes", "val_bpb,copy",
            "--device", "cpu",
        ],
        train_fn=train_fn,
        build_model_fn=build_fn,
        suite_kwargs={"copy": {"n_samples": 4, "seed": 3}},
    )
    assert [c["arm"] for c in calls] == ["arm_alpha", "arm_beta"]
    assert set(res_multi.keys()) == {"arm_alpha", "arm_beta"}
    assert "copy" in res_multi["arm_alpha"]["eval"]
    assert (out_dir / "ablation_summary.json").is_file()

    # 删除 arm_beta 的 DONE_RC.txt 后 --resume：应跳过 arm_alpha 仅补跑 arm_beta
    (out_dir / "arm_beta" / DONE_RC_FILENAME).unlink()
    calls.clear()
    res_resume = run_ablation_cli(
        arms,
        [
            "--arms", "arm_alpha,arm_beta",
            "--steps", "2",
            "--out-dir", str(out_dir),
            "--long-books-dir", str(lb_dir),
            "--probes", "val_bpb",
            "--resume",
            "--device", "cpu",
        ],
        train_fn=train_fn,
        build_model_fn=build_fn,
    )
    assert [c["arm"] for c in calls] == ["arm_beta"]
    assert set(res_resume.keys()) == {"arm_alpha", "arm_beta"}


# ---------------------------------------------------------------------------
# 5. scripts/run_v040_cloud_ablation.py 全臂注册、CLI 解析与冻结 summary.json 逐键对齐
# ---------------------------------------------------------------------------

def test_v040_script_cli_help_list_and_all_arms_registration():
    """验证 `scripts/run_v040_cloud_ablation.py` `--help`/`--list-arms` 干净退出且 9 臂全部注册通过 derive。"""
    import scripts.run_v040_cloud_ablation as v040_abl

    expected_arms = (
        "ctrl_4k",
        "tier1_32k_fixed_l2",
        "tier1_32k_plan_a",
        "tier1_64k_plan_a",
        "tier1_32k_plan_a_v2",
        "tier1_32k_plan_a_v3",
        "tier1_32k_geo_v4",
        "tier1_32k_p341",
        "tier1_32k_p341_v2",
    )
    for name in expected_arms:
        assert name in v040_abl.ARM_SPECS, f"缺失 ARM_SPECS[{name!r}]"
        assert name in v040_abl.V040_ARM_SPECS, f"缺失 V040_ARM_SPECS[{name!r}]"
        args = v040_abl.parse_args(["--arm", name, "--steps", "20"])
        intent, cfg, lb_dir = v040_abl.build_arm_intent(args)
        assert intent["name"].endswith(f"-{name}")
        assert cfg.model.arch == "loop_omni_v4"
        assert cfg.train.num_steps == 20
        assert isinstance(lb_dir, Path)

    # 校验关键历史臂差异超参
    _, cfg_v2, _ = v040_abl.build_arm_intent(v040_abl.parse_args(["--arm", "tier1_32k_plan_a_v2", "--steps", "20"]))
    assert cfg_v2.model.loop_omni_v4["prelude_layers"] == 2
    assert cfg_v2.model.loop_omni_v4["coda_layers"] == 2
    assert cfg_v2.model.loop_omni_v4["loop_kp"] == pytest.approx(0.02)

    _, cfg_geo, _ = v040_abl.build_arm_intent(v040_abl.parse_args(["--arm", "tier1_32k_geo_v4", "--steps", "20"]))
    assert cfg_geo.model.loop_omni_v4["prelude_layers"] == 2 and cfg_geo.model.loop_omni_v4["coda_layers"] == 2

    _, cfg_seal, _ = v040_abl.build_arm_intent(v040_abl.parse_args(["--arm", "tier1_32k_p341_v2", "--steps", "20"]))
    assert cfg_seal.model.loop_omni_v4["prelude_layers"] == 3 and cfg_seal.model.loop_omni_v4["coda_layers"] == 1
    assert cfg_seal.model.loop_omni_v4["enable_adaptive_l2_pages"] is True
    assert cfg_seal.model.loop_omni_v4["l2_page_min_slots"] == 4
    assert cfg_seal.model.loop_omni_v4["l2_page_max_slots"] == 32
    assert cfg_seal.model.loop_omni_v4["page_rand_open_prob"] == pytest.approx(0.005)

    # 真实子进程 --help 与 --list-arms
    p_help = subprocess.run(
        [sys.executable, "-B", str(V040_SCRIPT_PATH), "--help"],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        encoding="utf-8",
        check=False,
    )
    assert p_help.returncode == 0, p_help.stderr
    for flag in (
        "--arm",
        "--arms",
        "--config",
        "--long-books-dir",
        "--out-dir",
        "--target-tokens",
        "--steps",
        "--eval-long-lens",
        "--eval-long-books",
        "--l2-page-min-slots",
        "--l2-page-max-slots",
        "--page-rand-open-prob",
        "--resume",
        "--eval-only",
        "--dry-run",
        "--probes",
        "--auto-align-batch",
        "--cuda-mem-fraction",
    ):
        assert flag in p_help.stdout, f"--help 输出缺少参数 {flag}"

    p_list = subprocess.run(
        [sys.executable, "-B", str(V040_SCRIPT_PATH), "--list-arms"],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        encoding="utf-8",
        check=False,
    )
    assert p_list.returncode == 0, p_list.stderr
    for name in expected_arms:
        assert name in p_list.stdout, f"--list-arms 输出缺少臂 {name}"


def test_v040_summary_json_schema_exact_alignment_with_frozen_evidence(tmp_path):
    """逐键对齐验收：重构版导出的 `summary.json` 与冻结 `tier1_32k_p341_v2_summary.json` 100% 同构。"""
    import scripts.run_v040_cloud_ablation as v040_abl

    assert FROZEN_V040_SUMMARY.is_file(), f"冻结证据缺失: {FROZEN_V040_SUMMARY}"
    frozen = json.loads(FROZEN_V040_SUMMARY.read_text(encoding="utf-8"))

    corpus_path, lb_dir = _make_synthetic_corpus_and_books(tmp_path, book_len=4200, n_books=4)
    cfg_path = _make_tiny_v4_config_file(tmp_path, corpus_path)
    out_dir = tmp_path / "v040_schema_check"

    calls: list[dict[str, Any]] = []
    train_fn = _make_fake_train_fn(calls, ckpt_style="step")
    build_fn = lambda model_cfg, compute_dtype=None: _ToyV4CompatibleLM(vocab_size=model_cfg.vocab_size)

    arm = v040_abl.V040_ARM_SPECS["tier1_32k_p341_v2"]
    summary = run_ablation_arm(
        arm,
        out_dir=out_dir,
        base_config=cfg_path,
        project_root=REPO_ROOT,
        device="cpu",
        steps=3,
        long_books_dir=lb_dir,
        eval_long_lens="4096",
        eval_long_books=2,
        train_fn=train_fn,
        build_model_fn=build_fn,
        v040_compat=True,
    )

    # 1. 顶层键集合与顺序 100% 一致
    assert list(summary.keys()) == list(frozen.keys())
    # 2. arm_spec 键 100% 一致
    assert list(summary["arm_spec"].keys()) == list(frozen["arm_spec"].keys())
    # 3. train 节 19 键 100% 一致
    assert list(summary["train"].keys()) == list(frozen["train"].keys())
    # 4. eval 节 5 键 100% 一致
    assert list(summary["eval"].keys()) == list(frozen["eval"].keys())
    assert isinstance(summary["eval"]["val_bpb"], float)
    # 5. eval.long_books["4096"] 19 键与 buckets_bpb 桶键 100% 一致
    assert "4096" in summary["eval"]["long_books"]
    assert list(summary["eval"]["long_books"]["4096"].keys()) == list(
        frozen["eval"]["long_books"]["4096"].keys()
    )
    assert list(summary["eval"]["long_books"]["4096"]["buckets_bpb"].keys()) == list(
        frozen["eval"]["long_books"]["4096"]["buckets_bpb"].keys()
    )
    # 6. eval.l2_diagnostics 10 键 100% 一致（无多余 aps 漂移键）
    assert list(summary["eval"]["l2_diagnostics"].keys()) == list(
        frozen["eval"]["l2_diagnostics"].keys()
    )
    assert summary["eval"]["l2_diagnostics"]["scorer"] == "gaussmax"
    # 7. eval.pareto_4d 四轴、轴元键与三点 (0.5 / 1.0 / 2.0) 全部 10 键 100% 一致
    assert list(summary["eval"]["pareto_4d"].keys()) == list(frozen["eval"]["pareto_4d"].keys())
    for axis in frozen["eval"]["pareto_4d"]:
        assert list(summary["eval"]["pareto_4d"][axis].keys()) == list(
            frozen["eval"]["pareto_4d"][axis].keys()
        )
        assert summary["eval"]["pareto_4d"][axis]["supported"] is True
        assert summary["eval"]["pareto_4d"][axis]["monotonic_non_increasing"] is True
        for pt in ("0.5", "1.0", "2.0"):
            assert list(summary["eval"]["pareto_4d"][axis]["points"][pt].keys()) == list(
                frozen["eval"]["pareto_4d"][axis]["points"][pt].keys()
            )
    # 8. config_snapshot 顶层与各子节键 100% 一致
    assert set(summary["config_snapshot"].keys()) == set(frozen["config_snapshot"].keys())
    for sec in ("model", "data", "train", "eval", "checkpoint"):
        assert set(summary["config_snapshot"][sec].keys()) == set(frozen["config_snapshot"][sec].keys())
    assert set(summary["config_snapshot"]["model"]["loop_omni_v4"].keys()) == set(
        frozen["config_snapshot"]["model"]["loop_omni_v4"].keys()
    )


def test_v040_ddp_intent_guards_compat_exports_and_dry_run_subprocess(tmp_path):
    """验证 v0.4.0 脚本 DDP 整除校验、`--auto-align-batch`、互斥校验、探针转发句柄与真实 `--dry-run` 子进程。"""
    import scripts.run_v040_cloud_ablation as v040_abl

    # 1. 多卡 world_size 整除校验与 --auto-align-batch
    args4 = v040_abl.parse_args(
        [
            "--arm", "tier1_32k_plan_a",
            "--batch-tokens", "262144",
            "--micro-batch-size", "4",
            "--target-tokens", "500000000",
        ]
    )
    _, cfg4, _ = v040_abl.build_arm_intent(args4, world_size=4)
    assert cfg4.train.batch_tokens == 262144 and cfg4.train.grad_accum_steps == 16
    with pytest.raises(ValueError, match="必须整除 grad_accum_steps"):
        v040_abl.build_arm_intent(args4, world_size=3)

    args4_align = v040_abl.parse_args(
        ["--arm", "tier1_32k_plan_a", "--target-tokens", "500000000", "--auto-align-batch"]
    )
    _, cfg4_aligned, _ = v040_abl.build_arm_intent(args4_align, world_size=4)
    assert cfg4_aligned.train.grad_accum_steps % 4 == 0

    # 2. --steps 与 --target-tokens 互斥
    args_conflict = v040_abl.parse_args(["--arm", "ctrl_4k", "--steps", "10", "--target-tokens", "100000"])
    with pytest.raises(ValueError, match="互斥"):
        v040_abl.build_arm_intent(args_conflict)

    # 3. 向后兼容的 _eval_l2_diagnostics (10 键无 aps) 与 _eval_pareto_4d_sweep 转发句柄
    toy = _ToyV4CompatibleLM(vocab_size=64, d_model=32, n_head=4)
    xb = torch.randint(1, 64, (1, 256))
    yb = torch.randint(1, 64, (1, 256))
    l2_res = v040_abl._eval_l2_diagnostics(toy, [(xb, yb)], torch.device("cpu"), max_diag_len=256)
    assert list(l2_res.keys()) == list(abl_mod.V040_L2_DIAG_KEYS)
    assert "aps" not in l2_res and l2_res["scorer"] == "gaussmax"

    p4_res = v040_abl._eval_pareto_4d_sweep(toy, xb[:, :32], yb[:, :32], torch.device("cpu"))
    for axis in ("beta_compute", "beta_cold", "beta_hot", "beta_bw"):
        assert p4_res[axis]["supported"] is True and p4_res[axis]["monotonic_non_increasing"] is True

    # 4. 真实子进程 --dry-run 退出码 0（零训练、零写盘）
    dry_out = tmp_path / "dry_sub"
    proc = subprocess.run(
        [
            sys.executable,
            "-B",
            str(V040_SCRIPT_PATH),
            "--arm", "tier1_32k_p341_v2",
            "--steps", "10",
            "--out-dir", str(dry_out),
            "--device", "cpu",
            "--dry-run",
        ],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        encoding="utf-8",
        check=False,
    )
    assert proc.returncode == 0, f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    assert "[DRY-RUN][tier1_32k_p341_v2]" in proc.stdout
    assert not dry_out.exists()


def test_out_dir_exact_arm_name_and_generic_gpt_arch(tmp_path):
    """验证 `out_dir` 末级已等于臂名时不双层嵌套，且 `run_ablation_arm` 架构无关支持 `gpt` 等非 v4 架构。"""
    corpus_path, _ = _make_synthetic_corpus_and_books(tmp_path, book_len=300, n_books=2)
    gpt_intent = {
        "name": "tiny-gpt-ablation",
        "model": {
            "arch": "gpt",
            "depth": 2,
            "sequence_len": 32,
            "aspect_ratio": 16,
            "head_dim": 16,
            "n_kv_heads": None,
        },
        "data": {
            "kind": "byte",
            "corpus": str(corpus_path),
            "val_fraction": 0.1,
            "tokenizer_dir": None,
        },
        "train": {
            "total_tokens": 256,
            "batch_tokens": 128,
            "micro_batch_size": 2,
            "lr": 1e-3,
            "warmup_steps": 1,
            "warmdown_ratio": 0.2,
            "final_lr_frac": 0.1,
            "grad_clip": 1.0,
            "weight_decay": 0.0,
            "log_every": 1,
            "seed": 11,
            "compute": "bf16",
            "optimizer": "adamw",
            "lr_schedule": "linear",
        },
        "eval": {"eval_every": 10, "eval_batches": 2, "sample_every": -1, "sample_prompts": ["hello"]},
        "checkpoint": {"save_every": 2},
    }
    gpt_cfg_path = tmp_path / "tiny_gpt.json"
    gpt_cfg_path.write_text(json.dumps(gpt_intent, indent=2), encoding="utf-8")

    arm = ArmSpec(
        name="gpt_baseline",
        base_config=str(gpt_cfg_path),
        arch="gpt",
        probe_suites=("val_bpb",),
    )
    exact_dir = tmp_path / "runs" / "gpt_baseline"
    calls: list[dict[str, Any]] = []
    train_fn = _make_fake_train_fn(calls, ckpt_style="final")
    build_fn = lambda model_cfg, compute_dtype=None: _ToyV4CompatibleLM(vocab_size=model_cfg.vocab_size)

    summary = run_ablation_arm(
        arm,
        out_dir=exact_dir,
        project_root=REPO_ROOT,
        device="cpu",
        steps=2,
        train_fn=train_fn,
        build_model_fn=build_fn,
    )
    assert (exact_dir / SUMMARY_FILENAME).is_file()
    assert (exact_dir / DONE_RC_FILENAME).read_text(encoding="utf-8").strip() == "0"
    assert not (exact_dir / "gpt_baseline").exists()
    assert summary["arm"] == "gpt_baseline"
    assert "enable_adaptive_l2_pages" not in summary["train"]
    assert summary["eval"]["val_bpb"] is not None and math.isfinite(summary["eval"]["val_bpb"])

