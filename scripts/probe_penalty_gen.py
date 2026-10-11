"""探针：词表超长 token 统计 + 带 repetition penalty 的生成对照。
用法: probe_penalty_gen.py <run-dir>
"""
import json
import sys
from collections import Counter
from pathlib import Path

import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))
sys.stdout.reconfigure(encoding="utf-8", errors="replace")

from src.checkpoint import assert_matches, load_checkpoint, latest_checkpoint
from src.common import pick_compute_dtype, pick_device
from src.config import load_config
from src.model import build_model
from src.tokenizer import load_tokenizer

TOK_DIR = PROJECT_ROOT / "assets/tokenizer/bpe-32k"

# ---- 1) 词表长 token 统计 ----
_vt = load_tokenizer("bpe", TOK_DIR)
lens = []
for _i in range(_vt.vocab_size):
    try:
        _s = _vt.decode([_i])
    except Exception:
        _s = "?"
    lens.append((len(_s), _s))
lens.sort(reverse=True)
print("=== 词表最长 token top20 ===")
for L, t in lens[:20]:
    print(f"  len={L:3d}  {t!r}")
hist = Counter(min(L, 12) for L, _ in lens)
print("=== 长度直方图（>=8 截断）===")
for k in sorted(hist):
    print(f"  len {k:3d}: {hist[k]}")
n_long = sum(1 for L, _ in lens if L >= 6)
print(f"length>=6 的 token 数: {n_long} / {len(lens)}")

# ---- 2) repetition penalty 生成 ----
run_dir = Path(sys.argv[1])
cfg = load_config(run_dir / "intent.json")
device = pick_device("auto")
dt = pick_compute_dtype(device)
tok_dir = cfg.data.tokenizer_dir
if tok_dir is not None and not Path(tok_dir).is_absolute():
    tok_dir = PROJECT_ROOT / tok_dir
tokenizer = load_tokenizer(cfg.data.kind, tok_dir)
cfg.model.vocab_size = tokenizer.vocab_size
ckpt = latest_checkpoint(run_dir)
payload = load_checkpoint(ckpt, device=device)
assert_matches(payload, cfg=cfg, tokenizer=tokenizer)
model = build_model(cfg.model, compute_dtype=dt).to(device)
model.load_state_dict(payload["model"])
model.eval()
print(f"checkpoint {ckpt.name} step {payload['step']}")


@torch.no_grad()
def gen(prompt, penalty=1.15, temp=0.8, top_k=50, n=100):
    ids = tokenizer.encode(prompt) or [tokenizer.bos_id]
    x = torch.tensor([ids], dtype=torch.long, device=device)
    generated = []
    for _ in range(n):
        logits, _ = model(x[:, -cfg.model.sequence_len:])
        logits = logits[0, -1].float()
        seen = set(int(v) for v in x[0].tolist()[-512:])
        for t in seen:
            v = logits[t].item()
            logits[t] = v / penalty if v > 0 else v * penalty
        logits = logits / max(temp, 1e-6)
        v, _ = torch.topk(logits, top_k)
        logits[logits < v[-1]] = float("-inf")
        probs = torch.softmax(logits, -1)
        nid = int(torch.multinomial(probs, 1))
        generated.append(nid)
        x = torch.cat([x, torch.tensor([[nid]], device=device)], 1)
    return tokenizer.decode(generated)


for p in ["中国的首都是", "本报太原2月14日讯（记者 雷清明）2月13日，山西省公安厅对外发布消息称，", "人工智能的未来"]:
    print()
    print(f"=== penalty 生成: {p!r} ===")
    print(gen(p))
