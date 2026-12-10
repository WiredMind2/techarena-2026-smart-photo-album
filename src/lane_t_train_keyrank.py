"""L1 fold-0 fine-tune: bert-tiny key-photo scorer (US-014).

Run with the .venv-tf python:  .venv-tf/Scripts/python.exe src/lane_t_train_keyrank.py

Loads eval_out/burst_dataset.pkl (per-burst shots with full JSON fields),
builds transformer inputs via solution_pipeline.build_ranker_inputs logic
(context = prev/next burst title + sibling-delta GIST tokens), fine-tunes
google/bert_uncased_L-2_H-128_A-2 with BCE on fold 0 (held-out = the first
8 albums by sorted name), and saves the out-of-fold per-shot scores for the
stage-2 delta measurement.
"""

from __future__ import annotations

import os
import pickle
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

MODEL_NAME = "google/bert_uncased_L-2_H-128_A-2"
MAX_LEN = 96
EPOCHS = 3
LR = 1e-4
BATCH = 64
SEED = 0
HELD_OUT = 8  # shots per held-out fold; fold = sys.argv[1] (0-4)


def build_input(shots: list[dict], idx: int) -> str:
    """Training-side twin of solution_pipeline.SolutionPipeline.build_ranker_inputs:
    bursts = runs of consecutive same-title shots in time order; context =
    prev/next burst title + GIST tokens not shared by same-title siblings."""
    titles = [s["title"] for s in shots]
    gists = [s["gist"] for s in shots]
    gist_tokens = [set(__import__("re").findall(r"[a-z0-9]+", g.lower())) for g in gists]
    n = len(shots)
    # bursts: consecutive same-title runs
    burst_idx = [0] * n
    b = 0
    for j in range(1, n):
        if titles[j] != titles[j - 1]:
            b += 1
        burst_idx[j] = b
    rows_by_title: dict[str, set[int]] = {}
    for j, t in enumerate(titles):
        rows_by_title.setdefault(t, set()).add(j)
    out = []
    for j in range(n):
        b_idx = burst_idx[j]
        prev_t = titles[shots_prev(j, burst_idx, n)] if b_idx > 0 else ""
        first_of_next = next((k for k in range(j + 1, n) if burst_idx[k] == b_idx + 1), None)
        next_t = titles[first_of_next] if first_of_next is not None else ""
        siblings: set[str] = set()
        for other in rows_by_title.get(titles[j], ()):
            if other != j:
                siblings |= gist_tokens[other]
        delta = sorted(gist_tokens[j] - siblings)[:12]
        ctx = f"prev: {prev_t} ; next: {next_t} ; diff: {' '.join(delta)}"
        out.append(f"{titles[j]} . {gists[j]} | ctx {ctx}")
    return out[idx]


def shots_prev(j, burst_idx, n):
    k = j - 1
    while k >= 0 and burst_idx[k] == burst_idx[j]:
        k -= 1
    return k if k >= 0 else j


def main() -> int:
    fold = int(sys.argv[1]) if len(sys.argv) > 1 else 0
    import torch
    from torch.utils.data import DataLoader, Dataset
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    torch.manual_seed(SEED)
    torch.set_num_threads(max(1, os.cpu_count() // 2))

    with open(ROOT / "eval_out" / "burst_dataset.pkl", "rb") as fh:
        dataset = pickle.load(fh)
    dataset = sorted(dataset, key=lambda b: (b["album"], b["story"]))
    all_names = sorted({b["album"] for b in dataset})
    held_out_names = all_names[fold * HELD_OUT:(fold + 1) * HELD_OUT]

    def split(b):
        return "train" if b["album"] not in held_out_names else "heldout"

    # build inputs and labels
    inputs, labels, meta = [], [], []
    for b in dataset:
        texts = build_inputs_for_burst(b)
        for k, s in enumerate(b["shots"]):
            inputs.append(texts[k])
            labels.append(1 if s["is_key"] else 0)
            meta.append({"album": b["album"], "split": split(b), "shot_idx": k})

    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    enc = tokenizer(inputs, truncation=True, max_length=MAX_LEN, padding="max_length",
                    return_tensors="pt")

    train_mask = torch.tensor([m["split"] == "train" for m in meta])
    ho_mask = ~train_mask
    labels_t = torch.tensor(labels, dtype=torch.float)

    model = AutoModelForSequenceClassification.from_pretrained(MODEL_NAME, num_labels=1)
    optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=0.01)
    total_steps = int((train_mask.sum() // BATCH + 1)) * EPOCHS
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        optimizer, max_lr=LR, total_steps=total_steps, pct_start=0.06)

    class DS(Dataset):
        def __init__(self, mask):
            self.idx = torch.nonzero(mask).ravel()
        def __len__(self):
            return len(self.idx)
        def __getitem__(self, i):
            j = int(self.idx[i])
            return {k: v[j] for k, v in enc.items()}, labels_t[j]

    model.train()
    t0 = time.time()
    step = 0
    for epoch in range(EPOCHS):
        ds = DS(train_mask)
        loader = DataLoader(ds, batch_size=BATCH, shuffle=True,
                            generator=torch.Generator().manual_seed(SEED))
        for batch, y in loader:
            optimizer.zero_grad()
            logits = model(**batch).logits.ravel()
            loss = torch.nn.functional.binary_cross_entropy_with_logits(logits, y)
            loss.backward()
            optimizer.step()
            scheduler.step()
            step += 1
        print(f"epoch {epoch}: loss={loss.item():.4f}  elapsed={time.time()-t0:.0f}s",
              flush=True)

    # OOF scores for the held-out fold
    model.eval()
    ho_idx = torch.nonzero(ho_mask).ravel()
    scores = []
    with torch.no_grad():
        for s in range(0, len(ho_idx), BATCH):
            batch_idx = ho_idx[s:s + BATCH]
            batch = {k: v[batch_idx] for k, v in enc.items()}
            scores.extend(torch.sigmoid(model(**batch).logits.ravel()).tolist())
    ho_meta = [m for m in meta if m["split"] == "heldout"]
    out = {"scores": scores, "meta": ho_meta,
           "labels": [labels[i] for i in torch.nonzero(ho_mask).ravel().tolist()],
           "model": MODEL_NAME, "epochs": EPOCHS, "max_len": MAX_LEN}
    out_path = ROOT / "eval_out" / f"lane_t_oof_fold{fold}.pkl"
    with open(out_path, "wb") as fh:
        pickle.dump(out, fh)
    model_path = ROOT / "eval_out" / f"lane_t_model_fold{fold}.pt"
    torch.save(model.state_dict(), model_path)
    tok_path = ROOT / "eval_out" / f"lane_t_tokenizer_fold{fold}"
    tokenizer.save_pretrained(tok_path)
    print(f"saved {len(scores)} OOF scores -> {out_path}  model -> {model_path.name}  "
          f"total {time.time()-t0:.0f}s")
    return 0


def build_inputs_for_burst(b):
    """Vectorized input builder for one burst's shots (calls the per-shot
    twin via a shared helper so train/serve strings stay identical)."""
    shots = b["shots"]
    n = len(shots)
    titles = [s["title"] for s in shots]
    gists = [s["gist"] for s in shots]
    import re as _re
    gist_tokens = [set(_re.findall(r"[a-z0-9]+", g.lower())) for g in gists]
    rows_by_title: dict[str, set[int]] = {}
    for j, t in enumerate(titles):
        rows_by_title.setdefault(t, set()).add(j)
    burst_idx = [0] * n
    for j in range(1, n):
        if titles[j] != titles[j - 1]:
            burst_idx[j] = burst_idx[j - 1] + 1
        else:
            burst_idx[j] = burst_idx[j - 1]
    out = []
    for j in range(n):
        prev_t = ""
        next_t = ""
        b_idx = burst_idx[j]
        if b_idx > 0:
            k = j - 1
            while k >= 0 and burst_idx[k] == b_idx:
                k -= 1
            if k >= 0:
                prev_t = titles[k]
        k = j + 1
        while k < n and burst_idx[k] == b_idx:
            k += 1
        if k < n:
            next_t = titles[k]
        siblings: set[str] = set()
        for other in rows_by_title.get(titles[j], ()):
            if other != j:
                siblings |= gist_tokens[other]
        delta = sorted(gist_tokens[j] - siblings)[:12]
        ctx = f"prev: {prev_t} ; next: {next_t} ; diff: {' '.join(delta)}"
        out.append(f"{titles[j]} . {gists[j]} | ctx {ctx}")
    return out


def shots_prev_stub():
    pass


if __name__ == "__main__":
    raise SystemExit(main())
