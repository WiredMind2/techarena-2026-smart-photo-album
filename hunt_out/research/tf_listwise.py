"""Fine-tune a small pretrained transformer (all-MiniLM-L6-v2) as a candidate scorer with a listwise loss inside each
predicted story. 5-fold OOF by album fold. Runs in .venv-gpu (CUDA torch). Writes eval_out/choice/tf_oof.npy.

text = "<predicted type>. <title>. <gist without entity tags>"  (one candidate per scene, from export_cands.py)
loss per story = -mean_{keys} log softmax(scores over the story's candidates)
"""
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModel, AutoTokenizer

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "eval_out" / "choice"
MODEL = sys.argv[1] if len(sys.argv) > 1 else "sentence-transformers/all-MiniLM-L6-v2"
EPOCHS = int(sys.argv[2]) if len(sys.argv) > 2 else 4
LR = float(sys.argv[3]) if len(sys.argv) > 3 else 3e-5
MAXLEN = 96
dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
recs = [json.loads(l) for l in open(OUT / "cands.jsonl", encoding="utf-8")]
texts = [r["text"] for r in recs]
key = np.array([r["key"] for r in recs], dtype=np.float32)
fold = np.array([r["fold"] for r in recs]); uniq = np.array([r["unique"] for r in recs])
sids = np.array([r["sid"] for r in recs])
stories = {}
for j, s in enumerate(sids):
    stories.setdefault(s, []).append(j)
tok = AutoTokenizer.from_pretrained(MODEL)
enc = tok(texts, truncation=True, max_length=MAXLEN, padding="max_length", return_tensors="pt")


class Scorer(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.enc = AutoModel.from_pretrained(MODEL)
        self.head = torch.nn.Linear(self.enc.config.hidden_size, 1)

    def forward(self, ids, att):
        h = self.enc(input_ids=ids, attention_mask=att).last_hidden_state
        m = att.unsqueeze(-1).float()
        pooled = (h * m).sum(1) / m.sum(1).clamp(min=1)
        return self.head(pooled).squeeze(-1)


def score(model, rows, bs=256):
    model.eval(); out = []
    with torch.no_grad():
        for i in range(0, len(rows), bs):
            b = rows[i:i + bs]
            out.append(model(enc["input_ids"][b].to(dev), enc["attention_mask"][b].to(dev)).float().cpu().numpy())
    return np.concatenate(out)


oof = np.full(len(recs), np.nan, dtype=np.float32)
t0 = time.time()
for f in range(5):
    torch.manual_seed(0); np.random.seed(0)
    model = Scorer().to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=.01)
    train_st = [s for s, js in stories.items() if fold[js[0]] != f and not uniq[js[0]] and key[js].sum() > 0]
    steps = EPOCHS * int(np.ceil(len(train_st) / 8))
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=LR, total_steps=steps, pct_start=.1)
    for ep in range(EPOCHS):
        model.train(); np.random.shuffle(train_st); tot = 0.0
        for i in range(0, len(train_st), 8):  # 8 stories per step
            batch = train_st[i:i + 8]
            rows = [j for s in batch for j in stories[s]]
            with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=dev.type == "cuda"):
                sc = model(enc["input_ids"][rows].to(dev), enc["attention_mask"][rows].to(dev)).float()
            loss = 0.0; pos = 0
            for s in batch:
                n = len(stories[s]); seg = sc[pos:pos + n]; pos += n
                y = torch.tensor(key[stories[s]], device=dev)
                loss = loss - (torch.log_softmax(seg, 0) * y).sum() / y.sum()
            loss = loss / len(batch)
            opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step(); sched.step()
            tot += float(loss)
        print(f"fold {f} epoch {ep} loss {tot / max(1, len(train_st) / 8):.4f} t={time.time() - t0:.0f}s", flush=True)
    te = np.flatnonzero(fold == f)
    oof[te] = score(model, te)
    del model; torch.cuda.empty_cache()
np.save(OUT / "tf_oof.npy", oof)
print("saved", OUT / "tf_oof.npy")
