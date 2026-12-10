"""L4 — listwise-loss fine-tune: softmax over each story's shots (US-014).

The last untried rung in Opus's ladder.  Instead of per-shot BCE, the
model optimizes a softmax over each story's shots against the normalized
key-indicator target — directly matching the top-k selection objective.

Fold 0 gate (same as L1): train on albums 8-40, score albums 0-7, compare
the selection built from the listwise scores vs the shipped per-photo
two-stage selection.  Proceed if Δhl >= +1.5; stop if <+0.5.

Usage:  .venv-tf/Scripts/python.exe src/lane_t_listwise.py
"""

from __future__ import annotations

import os
import pickle
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

MODEL_NAME = "google/bert_uncased_L-2_H-128_A-2"
MAX_LEN = 96
EPOCHS = 3
LR = 1e-4
STORY_BATCH = 8
SEED = 0
HELD_OUT = 8  # fold 0: the first 8 sorted albums


def main() -> int:
    import torch
    from torch.utils.data import DataLoader, Dataset
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    torch.manual_seed(SEED)
    torch.set_num_threads(max(1, os.cpu_count() // 2))

    with open(ROOT / "eval_out" / "burst_dataset.pkl", "rb") as fh:
        dataset = pickle.load(fh)
    dataset = sorted(dataset, key=lambda b: (b["album"], b["story"]))
    all_names = sorted({b["album"] for b in dataset})
    held_names = all_names[:HELD_OUT]

    # per-story groups with inputs and targets
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    stories = []
    for b in dataset:
        shots = b["shots"]
        if not any(s["is_key"] for s in shots):
            continue  # stories without keys cannot supervise the softmax
        texts = [f"{s['title']} . {s['gist']} | ctx {s['labels']}" for s in shots]
        keys = [1 if s["is_key"] else 0 for s in shots]
        stories.append({"album": b["album"], "texts": texts, "keys": keys,
                        "heldout": b["album"] in held_names})

    enc = tokenizer([t for s in stories for t in s["texts"]],
                    truncation=True, max_length=MAX_LEN, padding="max_length",
                    return_tensors="pt")
    # slice the flattened encodings back into per-story groups
    boundaries = []
    off = 0
    for s in stories:
        boundaries.append((off, off + len(s["texts"])))
        off += len(s["texts"])

    model = AutoModelForSequenceClassification.from_pretrained(MODEL_NAME, num_labels=1)
    optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=0.01)

    train_stories = [k for k, s in enumerate(stories) if not s["heldout"]]
    t0 = time.time()
    step = 0
    rng = np.random.default_rng(SEED)
    model.train()
    for epoch in range(EPOCHS):
        order = rng.permutation(len(train_stories))
        for s0 in range(0, len(order), STORY_BATCH):
            batch_stories = [train_stories[k] for k in order[s0:s0 + STORY_BATCH]]
            optimizer.zero_grad()
            loss_total = 0.0
            n_loss = 0
            for k in batch_stories:
                s = stories[k]
                lo, hi = boundaries[k]
                logits = model(input_ids=enc["input_ids"][lo:hi],
                               attention_mask=enc["attention_mask"][lo:hi],
                               token_type_ids=enc["token_type_ids"][lo:hi]).logits.ravel()
                keys_t = torch.tensor(s["keys"], dtype=torch.float)
                if keys_t.sum() == 0:
                    continue
                target = keys_t / keys_t.sum()
                logp = torch.log_softmax(logits, dim=0)
                loss_total = loss_total + -(target * logp).sum()
                n_loss += 1
            if n_loss == 0:
                continue
            loss = loss_total / n_loss
            loss.backward()
            optimizer.step()
            step += 1
        print(f"epoch {epoch}: loss={loss.item() if n_loss else float('nan'):.4f}  "
              f"elapsed={time.time() - t0:.0f}s", flush=True)

    # OOF scores for the held-out stories
    model.eval()
    oof = []
    with torch.no_grad():
        for s in stories:
            if not s["heldout"]:
                continue
            lo, hi = boundaries[stories.index(s)]
            logits = model(input_ids=enc["input_ids"][lo:hi],
                           attention_mask=enc["attention_mask"][lo:hi],
                           token_type_ids=enc["token_type_ids"][lo:hi]).logits.ravel()
            for j, k in enumerate(range(lo, hi)):
                oof.append({"album": s["album"], "score": float(torch.sigmoid(logits[j])),
                            "is_key": s["keys"][j]})

    out_path = ROOT / "eval_out" / "lane_t_listwise_oof.pkl"
    with open(out_path, "wb") as fh:
        pickle.dump({"oof": oof, "model": MODEL_NAME, "epochs": EPOCHS}, fh)
    print(f"saved {len(oof)} OOF scores -> {out_path}  total {time.time()-t0:.0f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
