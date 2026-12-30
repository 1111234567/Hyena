# -*- coding: utf-8 -*-
"""独立后训工具：在冻结主干 LoopOmniModel 上离线校准无阈值 VoI 决策头。

用法示例：
    .venv\\Scripts\\python.exe archived/scripts/calibrate_voi.py --checkpoint runs/<run>/checkpoints/step_006400.pt
    .venv\\Scripts\\python.exe archived/scripts/calibrate_voi.py --checkpoint ckpt.pt --data-shard val.npy --steps 200 --max-r 8
"""
from __future__ import annotations

import argparse
from dataclasses import fields
import os
from pathlib import Path
import sys
from typing import Any, Callable

import torch
import torch.nn as nn
import torch.nn.functional as F

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.checkpoint import load_checkpoint
from src.common import pick_compute_dtype, pick_device
from src.config import DataConfig, ModelConfig
from src.dataloader import TokenStream
from src.dataset import prepare_corpus
from src.legacy.loop_omni import LoopOmniModel, _build_doc_causal_mask
from src.model import build_model
from src.tokenizer import load_tokenizer

VOI_ARTIFACT_KIND = "loop-omni-voi-head"
VOI_ARTIFACT_VERSION = 1


class VoIHead(nn.Module):
    """独立轻量无阈值 VoI 决策头（d=256 时共 514 参数：energy_head 257 + halt_head 257）。"""

    def __init__(self, d_model: int):
        super().__init__()
        self.d_model = int(d_model)
        self.energy_head = nn.Linear(self.d_model, 1, bias=True)
        self.halt_head = nn.Linear(self.d_model, 1, bias=True)

    def forward(self, h: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        hf = h.float()
        return self.energy_head(hf).squeeze(-1), self.halt_head(hf).squeeze(-1)


@torch.no_grad()
def _extract_voi_targets(
    model: LoopOmniModel, idx: torch.Tensor, targets: torch.Tensor, *,
    loop_steps: int, reset_mask: torch.Tensor | None = None, ce_chunk_size: int = 256,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """冻结主干 no_grad 前向，计算第 R-1 轮隐态与相邻轮真边际收益 ΔL_t = L_{R-1,t} - L_{R,t}。"""
    R = int(loop_steps)
    if R < 2:
        raise ValueError(f"VoI 校准要求 loop_steps >= 2，得到 {R}")
    B, T = idx.shape
    if reset_mask is None and model.cfg.bos_id is not None:
        reset_mask = (idx == model.cfg.bos_id)
    mla_attn_mask = _build_doc_causal_mask(reset_mask)

    e_anchor = model._forward_prelude(idx, attn_mask=mla_attn_mask, reset_mask=reset_mask)
    h, delta_h = e_anchor, torch.zeros_like(e_anchor)
    D_state = torch.zeros(B, T, 1, dtype=torch.float32, device=idx.device)
    h_prev: torch.Tensor | None = None
    for r in range(R):
        h, delta_h, D_state = model._forward_core_step(
            h, e_anchor, delta_h, D_state,
            is_first=(r == 0), attn_mask=mla_attn_mask, reset_mask=reset_mask,
        )
        if r == R - 2:
            h_prev = h
    assert h_prev is not None

    lm_weight = model.wte.weight if model.cfg.tie_embeddings else model.lm_head.weight
    flat_y = targets.reshape(-1)

    def _token_losses(h_state: torch.Tensor) -> torch.Tensor:
        out_c = model._forward_coda(h_state, attn_mask=mla_attn_mask, reset_mask=reset_mask)
        flat_h = out_c.reshape(-1, out_c.size(-1))
        w_lm = lm_weight.to(dtype=flat_h.dtype)
        chunks = [
            F.cross_entropy(F.linear(flat_h[st:st + ce_chunk_size], w_lm).float(),
                            flat_y[st:st + ce_chunk_size], reduction="none")
            for st in range(0, flat_h.size(0), ce_chunk_size)
        ]
        return torch.cat(chunks, dim=0).view(B, T)

    raw_delta = _token_losses(h_prev) - _token_losses(h)
    return h_prev.detach(), raw_delta.clamp(-2.0, 4.0), (raw_delta <= 0.0).float(), raw_delta


def _make_batch_getter(batch_source) -> Callable[[], tuple[torch.Tensor, torch.Tensor]]:
    if callable(batch_source):
        return batch_source
    items = list(batch_source)
    if not items:
        raise ValueError("batch_source 不能为空")
    cursor = [0]

    def _next() -> tuple[torch.Tensor, torch.Tensor]:
        pair = items[cursor[0] % len(items)]
        cursor[0] += 1
        return pair

    return _next


def calibrate_voi_from_model(
    model: LoopOmniModel, batch_source, *, steps: int = 200, max_r: int = 8,
    lr: float = 1e-2, weight_decay: float = 0.0, seed: int = 0,
    eval_batches: int = 16, log_every: int = 50,
) -> tuple[VoIHead, dict[str, float]]:
    """冻结完训 LoopOmniModel，仅训练独立轻量 2 头模块 VoIHead(d_model) 并返回评估指标。"""
    if steps < 1 or max_r < 2 or eval_batches < 1:
        raise ValueError(f"非法校准参数: steps={steps}, max_r={max_r}, eval_batches={eval_batches}")
    next_batch = _make_batch_getter(batch_source)
    device = next(model.parameters()).device
    gen = torch.Generator(device="cpu").manual_seed(int(seed))
    torch.manual_seed(int(seed))

    voi_head = VoIHead(model.cfg.n_embd).to(device)
    opt = torch.optim.AdamW(voi_head.parameters(), lr=float(lr), weight_decay=float(weight_decay))
    was_training = model.training
    model.eval()
    try:
        voi_head.train()
        for step in range(1, steps + 1):
            r_val = int(torch.randint(2, max_r + 1, (1,), generator=gen).item())
            idx, targets = next_batch()
            h_prev, delta_target, halt_target, _ = _extract_voi_targets(
                model, idx.to(device), targets.to(device), loop_steps=r_val
            )
            pred_gain, halt_logit = voi_head(h_prev)
            loss = (
                F.smooth_l1_loss(pred_gain, delta_target, beta=0.2)
                + F.binary_cross_entropy_with_logits(halt_logit, halt_target)
            )
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            if log_every > 0 and (step % log_every == 0 or step == steps):
                print(f"[calibrate_voi] step {step}/{steps} | R={r_val} | voi_loss={float(loss.item()):.4f}")

        voi_head.eval()
        all_pg, all_dt, all_raw, all_hl, eval_losses = [], [], [], [], []
        with torch.no_grad():
            for bi in range(eval_batches):
                r_val = 2 + (bi % (max_r - 1))
                idx, targets = next_batch()
                h_prev, delta_target, halt_target, raw_delta = _extract_voi_targets(
                    model, idx.to(device), targets.to(device), loop_steps=r_val
                )
                pred_gain, halt_logit = voi_head(h_prev)
                loss = (
                    F.smooth_l1_loss(pred_gain, delta_target, beta=0.2)
                    + F.binary_cross_entropy_with_logits(halt_logit, halt_target)
                )
                eval_losses.append(float(loss.item()))
                all_pg.append(pred_gain.reshape(-1))
                all_dt.append(delta_target.reshape(-1))
                all_raw.append(raw_delta.reshape(-1))
                all_hl.append(halt_logit.reshape(-1))

        pg, dt, raw, hl = torch.cat(all_pg), torch.cat(all_dt), torch.cat(all_raw), torch.cat(all_hl)
        pg_c, dt_c = pg - pg.mean(), dt - dt.mean()
        denom = pg_c.norm() * dt_c.norm()
        corr = float(((pg_c * dt_c).sum() / denom).item()) if float(denom.item()) > 1e-8 else 0.0
        halt_acc = float((((hl > 0.0) == (raw <= 0.0)).float().mean()).item())
        return voi_head, {
            "voi_loss": round(sum(eval_losses) / len(eval_losses), 6),
            "voi_mean_delta": round(float(raw.mean().item()), 6),
            "voi_halt_acc": round(halt_acc, 6),
            "voi_gain_corr": round(corr, 6),
        }
    finally:
        model.train(was_training)


def save_voi_head(
    out_path: str | Path, voi_head: VoIHead, metrics: dict[str, float], *,
    checkpoint_path: str | Path | None = None, checkpoint_step: int | None = None,
    max_r: int | None = None,
) -> Path:
    """原子写出 `<ckpt>.voi.pt`（兼容 weights_only=True）。"""
    path = Path(out_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "kind": VOI_ARTIFACT_KIND,
        "version": VOI_ARTIFACT_VERSION,
        "d_model": int(voi_head.d_model),
        "max_r": int(max_r) if max_r is not None else None,
        "checkpoint": str(checkpoint_path) if checkpoint_path is not None else None,
        "checkpoint_step": int(checkpoint_step) if checkpoint_step is not None else None,
        "state_dict": {k: v.detach().cpu() for k, v in voi_head.state_dict().items()},
        "metrics": dict(metrics),
    }
    tmp = path.with_name(path.name + ".tmp")
    torch.save(payload, tmp)
    os.replace(tmp, path)
    return path


def _load_model_and_stream(
    ckpt_path: Path, *, device: torch.device, data_shard: str | None = None,
    project_root: Path = PROJECT_ROOT,
) -> tuple[LoopOmniModel, TokenStream, int]:
    payload = load_checkpoint(ckpt_path, device="cpu")
    cfg_dict = payload["config"]
    model_cfg = ModelConfig(**{k: v for k, v in cfg_dict["model"].items() if k in {f.name for f in fields(ModelConfig)}})
    if model_cfg.arch != "loop_omni":
        raise ValueError(f"calibrate_voi 仅支持 arch='loop_omni' 检查点，得到 {model_cfg.arch!r}")
    data_cfg = DataConfig(**{k: v for k, v in cfg_dict["data"].items() if k in {f.name for f in fields(DataConfig)}})
    tok_dir = data_cfg.tokenizer_dir
    if tok_dir is not None and not Path(tok_dir).is_absolute():
        tok_dir = str(project_root / tok_dir)
    tokenizer = load_tokenizer(data_cfg.kind, tok_dir)
    model_cfg.vocab_size = tokenizer.vocab_size

    model = build_model(model_cfg, compute_dtype=pick_compute_dtype(device)).to(device)
    assert isinstance(model, LoopOmniModel)
    model.set_bos_id(tokenizer.bos_id)
    model.load_state_dict(payload.pop("model"))
    model.eval()

    if data_shard is not None:
        stream = TokenStream([Path(data_shard)], model_cfg.sequence_len, device)
    else:
        data = prepare_corpus(data_cfg, tokenizer, project_root)
        stream = (
            TokenStream(data["files"], model_cfg.sequence_len, device, start=data["val_start"])
            if data["kind"] == "encoded"
            else TokenStream([data["val_path"]], model_cfg.sequence_len, device)
        )
    return model, stream, int(payload.get("step", 0))


def main(argv: list[str] | None = None) -> dict[str, Any]:
    p = argparse.ArgumentParser(description="冻结主干后训 Loop-Omni v2 无阈值 VoI 决策头")
    p.add_argument("--checkpoint", required=True, help="完训 LoopOmniModel 检查点 (.pt)")
    p.add_argument("--data-shard", default=None, help="可选验证/校准分片 (.npy)；缺省读取检查点对应验证流")
    p.add_argument("--out", default=None, help="输出路径（默认 <checkpoint>.voi.pt）")
    p.add_argument("--steps", type=int, default=200)
    p.add_argument("--eval-batches", type=int, default=16)
    p.add_argument("--batch-size", type=int, default=2)
    p.add_argument("--max-r", type=int, default=8)
    p.add_argument("--lr", type=float, default=1e-2)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])
    p.add_argument("--log-every", type=int, default=50)
    args = p.parse_args(argv)

    ckpt_path = Path(args.checkpoint)
    out_path = Path(args.out) if args.out else Path(f"{ckpt_path}.voi.pt")
    model, stream, ckpt_step = _load_model_and_stream(
        ckpt_path, device=pick_device(args.device), data_shard=args.data_shard
    )
    voi_head, metrics = calibrate_voi_from_model(
        model, lambda: stream.next_batch(args.batch_size),
        steps=args.steps, max_r=args.max_r, lr=args.lr, seed=args.seed,
        eval_batches=args.eval_batches, log_every=args.log_every,
    )
    saved = save_voi_head(
        out_path, voi_head, metrics,
        checkpoint_path=ckpt_path, checkpoint_step=ckpt_step, max_r=args.max_r,
    )
    print(
        f"[calibrate_voi] 已保存 {saved} ({sum(x.numel() for x in voi_head.parameters())} params) | "
        f"voi_halt_acc={metrics['voi_halt_acc']:.4f} | voi_gain_corr={metrics['voi_gain_corr']:+.4f} | "
        f"voi_loss={metrics['voi_loss']:.4f} | voi_mean_delta={metrics['voi_mean_delta']:+.5f}"
    )
    return {"out_path": str(saved), "metrics": metrics}


if __name__ == "__main__":
    main()
