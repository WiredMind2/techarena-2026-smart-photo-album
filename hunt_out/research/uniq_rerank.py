import sys
sys.path.insert(0, r"C:\Users\willi\Documents\Python\Internships\Huawei\2027\TechArena\hunt_out")
import numpy as np, pandas as pd
import train_rerank as tr
d = tr.d
c = tr.collect()
p = np.load(tr.tl.OUT / "rerank_p_tt_d.npy")
t = c.assign(p=p).sort_values(["sid", "p"], ascending=[True, False], kind="stable")
q = t.groupby("sid").cumcount().to_numpy()
big = (t.goal >= 4).to_numpy()
for thr in [.3, .45]:
    keep = np.where(big, (q < 3) | (t.p.to_numpy() > thr), q < t.goal.to_numpy())
    fl = d.index.isin(t.idx[keep])
    y = tr.fit.dice(d, fl)
    print(f"re-ranker applied to unique albums too (thr {thr}): bologna {y['bologna']:.1f} krakow {y['krakow']:.1f}")
y = tr.fit.dice(d, tr.select(c, p, .45))
print(f"shipped (integer rank for unique): bologna {y['bologna']:.1f} krakow {y['krakow']:.1f}")
