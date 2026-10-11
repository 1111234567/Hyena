"""探针：复制倾向 + teacher-forced 逐位置行为。用法: probe_copy_tendency.py <run-dir>"""
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))
sys.stdout.reconfigure(encoding="utf-8", errors="replace")

from src.checkpoint import assert_matches, load_checkpoint, latest_checkpoint
from src.common import pick_compute_dtype, pick_device
from src.config import load_config
from src.model import build_model
from src.tokenizer import load_tokenizer

CORPUS = PROJECT_ROOT / "data/derived/skypile-zh-subset44-bpe-32768-3f9f0162"

run_dir = Path(sys.argv[1])
cfg = load_config(run_dir / "intent.json")
device = pick_device("auto")
dt = pick_compute_dtype(device)
tok_dir = cfg.data.tokenizer_dir
if tok_dir is not None and not Path(tok_dir).is_absolute():
    tok_dir = PROJECT_ROOT / tok_dir
tokenizer = load_tokenizer(cfg.data.kind, tok_dir)
cfg.model.vocab_size = tokenizer.vocab_size

ckpt_arg = None
if "--checkpoint" in sys.argv:
    ckpt_arg = sys.argv[sys.argv.index("--checkpoint") + 1]
if ckpt_arg:
    ckpt = Path(ckpt_arg)
    if not ckpt.is_absolute():
        ckpt = run_dir / "checkpoints" / ckpt_arg
else:
    ckpt = latest_checkpoint(run_dir)
payload = load_checkpoint(ckpt, device=device)
assert_matches(payload, cfg=cfg, tokenizer=tokenizer)
model = build_model(cfg.model, compute_dtype=dt).to(device)
model.load_state_dict(payload["model"])
model.eval()
print(f"checkpoint {ckpt.name} step {payload['step']}")

files = sorted(CORPUS.glob("*.npy"))
seg = np.asarray(np.load(files[0], mmap_mode="r")[:8193], dtype=np.int64)

T, total_loss, total_n, copy_sum, copy_hits = 2048, 0.0, 0, 0.0, 0
losses = []
worst = []
with torch.no_grad():
    for start in range(0, len(seg) - 1, T):
        chunk = seg[start:start + T + 1]
        if len(chunk) < 2:
            break
        x = torch.tensor(chunk[:-1], dtype=torch.long, device=device)[None]
        y = torch.tensor(chunk[1:], dtype=torch.long, device=device)
        prev = torch.tensor(chunk[:-1], dtype=torch.long, device=device)
        logits, _ = model(x)
        lp = F.log_softmax(logits[0].float(), dim=-1)
        idxs = torch.arange(len(y), device=device)
        loss_tok = -lp[idxs, y]
        p_copy = lp[idxs, prev].exp()
        total_loss += float(loss_tok.sum())
        total_n += len(y)
        copy_sum += float(p_copy.sum())
        copy_hits += int((p_copy > 0.5).sum())
        losses.append(loss_tok.cpu())
        vals, wi = torch.topk(loss_tok, 3)
        for v, i in zip(vals.tolist(), wi.tolist()):
            top5 = lp[i].exp().topk(5)
            worst.append((v, int(start + i), int(y[i]),
                          [(float(p), int(t)) for p, t in zip(top5.values.tolist(), top5.indices.tolist())]))

print(f"tokens {total_n}")
print(f"mean loss {total_loss/total_n:.4f}  （对照: 训练末 ~3.8）")
print(f"mean P(重复上一token) {copy_sum/total_n:.4f}  （对照: 语料重复率 ~0.0013）")
print(f"P(重复)>0.5 占比 {copy_hits/total_n*100:.2f}%")
al = torch.cat(losses)
for q in (50, 90, 99):
    print(f"loss p{q} {torch.quantile(al, q/100).item():.3f}")
print(f"loss>5 占比 {float((al>5).float().mean())*100:.2f}%")

worst.sort(reverse=True)
print("--- 最高 loss top8 ---")
for v, pos, tgt, top5 in worst[:8]:
    tops = " ".join(f"{tokenizer.decode([t])!r}:{p:.2f}" for p, t in top5)
    print(f"loss {v:.2f} pos {pos} 真实={tokenizer.decode([tgt])!r} | {tops}")

pat = tokenizer.encode("称，该")
found = None
for p in range(len(seg) - len(pat) - 1):
    if seg[p] == pat[0] and np.array_equal(seg[p:p+len(pat)], pat):
        found = p
        break
if found is not None:
    ctx = seg[max(0, found - 12): found + len(pat)]
    x = torch.tensor([int(v) for v in ctx], dtype=torch.long, device=device)[None]
    with torch.no_grad():
        logits, _ = model(x)
    pr = logits[0, -1].float().softmax(-1)
    top = pr.topk(6)
    print("--- 案例: 语料里「…称，该」处 ---")
    print(f"context: {tokenizer.decode([int(v) for v in ctx])!r}")
    for p, t in zip(top.values.tolist(), top.indices.tolist()):
        print(f"  p={p:.4f} {tokenizer.decode([int(t)])!r}")
else:
    print("未找到 称，该")
