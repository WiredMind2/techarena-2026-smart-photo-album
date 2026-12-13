import sys
from pathlib import Path
import numpy as np, pandas as pd
HUNT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HUNT))
import train_rerank as tr
d = tr.d
c = tr.collect()
p = np.load(tr.tl.OUT / "rerank_p_tt_d.npy")
picked = tr.select(c, p, .45)
c["picked"] = picked[c.idx]; c["p"] = p; c["fam"] = d.fam.to_numpy()[c.idx]
bins = [0, .1, .2, .3, .4, .5, .6, .7, .8, .9, 1.01]
for f in ["template", "plain"]:
    g = c[c.fam == f]
    miss = g[g.key & ~g.picked]; fp = g[~g.key & g.picked]; hit = g[g.key & g.picked]
    print(f, "misses by p:", pd.cut(miss.p, bins).value_counts().sort_index().tolist())
    print(f, "FPs    by p:", pd.cut(fp.p, bins).value_counts().sort_index().tolist())
    print(f, "hits   by p:", pd.cut(hit.p, bins).value_counts().sort_index().tolist())
    # calibration: key rate by p bin among all candidates
    print(f, "key rate by p bin:", g.groupby(pd.cut(g.p, bins)).key.mean().round(2).tolist())
