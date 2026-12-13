"""Average of saved OOF re-ranker probability variants (same candidate order)."""
import sys
from pathlib import Path
import itertools
import numpy as np
HUNT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HUNT))
import train_rerank as tr
c = tr.collect()
names = ["rerank_p_tt_d", "rerank_p_cl", "rerank_p_emb", "rerank_p_bt", "rerank_p_r7", "rerank_p_stack", "rerank_p_te", "rerank_p_tt_big"]
P = {}
for n in names:
    f = tr.tl.OUT / f"{n}.npy"
    if f.exists():
        v = np.load(f)
        if len(v) == len(c) and np.isfinite(v[~c.unique.to_numpy().astype(bool)]).all():
            P[n] = v
print("variants:", list(P))
tr.fit.quality("base tt_d", tr.select(c, P["rerank_p_tt_d"], .45))
allavg = np.mean([v for v in P.values()], axis=0)
tr.fit.quality("mean of all variants", tr.select(c, allavg, .45))
for a, b in itertools.combinations(P, 2):
    if "rerank_p_tt_d" in (a, b):
        tr.fit.quality(f"mean {a}+{b}", tr.select(c, (P[a] + P[b]) / 2, .45))
