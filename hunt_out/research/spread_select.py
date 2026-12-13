"""Spread-aware selection: per predicted story with quota k, split the story's rows into k equal segments; take
candidates by probability but at most one per segment first, then fill by probability. Also a soft version:
score = p * (1 - lam * [segment already used])."""
import sys
from pathlib import Path
import numpy as np
import pandas as pd

HUNT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HUNT))
import train_rerank as tr  # noqa: E402

d = tr.d
c = tr.collect()
p = np.load(tr.tl.OUT / "rerank_p_tt_d.npy")
nonu = (~c.unique).to_numpy().astype(bool)
# position of each candidate row inside its predicted story (row order) and story size
pos = d.groupby(["album", "pred_story"]).cumcount().to_numpy()[c.idx]
size = d.groupby(["album", "pred_story"]).idx.transform("size").to_numpy()[c.idx]
c["pos"] = pos; c["size"] = size; c["p"] = p
base = tr.select(c, p, .45)
tr.fit.quality("shipped rule", base)


def spread(lam=1.0, use_thr=True, thr=.45):
    keep = np.zeros(len(c), bool)
    for s, g in c.groupby("sid"):
        if not nonu[g.index[0]]:
            keep[g.index] = (g.r < g.goal).to_numpy(); continue
        k = int(g.goal.iloc[0])
        if use_thr and k >= 4:
            # big stories: shipped rule decides the count; spread only reorders
            n_take = int(((g.p.rank(ascending=False, method="first") <= 3) | (g.p > thr)).sum())
        else:
            n_take = k
        seg = np.minimum((g["pos"] * max(n_take, 1) / g["size"]).astype(int).to_numpy(), max(n_take, 1) - 1)
        order = np.argsort(-g.p.to_numpy(), kind="stable")
        used = set(); chosen = []
        pv = g.p.to_numpy().copy()
        remaining = list(order)
        while len(chosen) < min(n_take, len(g)) and remaining:
            # soft penalty for used segments
            sc = [pv[j] * (1 - lam * (seg[j] in used)) for j in remaining]
            j = remaining[int(np.argmax(sc))]
            chosen.append(j); used.add(seg[j]); remaining.remove(j)
        keep[g.index[chosen]] = True
    return d.index.isin(c.idx[keep])


for lam in [.2, .4, .6, 1.0]:
    tr.fit.quality(f"spread lam {lam}", spread(lam))
