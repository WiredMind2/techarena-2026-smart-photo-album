"""Selection variants on saved OOF re-ranker probabilities: a floor for quota slots in small stories."""
import sys
sys.path.insert(0, r"C:\Users\willi\Documents\Python\Internships\Huawei\2027\TechArena\hunt_out")
import numpy as np
import pandas as pd
import train_rerank as tr

d = tr.d
c = tr.collect()
p = np.load(tr.tl.OUT / "rerank_p_tt_d.npy")
nonu = (~c.unique).to_numpy().astype(bool)
fam = d.fam.to_numpy()[c.idx]


def select(p, thr=.45, floor=0.0, floor_fams=("template", "plain"), top=3, min_goal=4):
    t = c.assign(p=np.where(nonu, p, -c.r.to_numpy()), fam=fam).sort_values(["sid", "p"], ascending=[True, False], kind="stable")
    q = t.groupby("sid").cumcount().to_numpy()
    big = ((t.goal >= min_goal) & nonu[t.index]).to_numpy()
    small_keep = (q < t.goal.to_numpy()) & ((q == 0) | (t.p.to_numpy() > floor) | ~t.fam.isin(floor_fams).to_numpy())
    keep = np.where(big, (q < top) | (t.p.to_numpy() > thr), small_keep)
    keep = np.where(nonu[t.index], keep, t.r.to_numpy() < t.goal.to_numpy())
    return d.index.isin(t.idx[keep])


tr.fit.quality("current", select(p))
for floor in [.05, .1, .15, .2, .3]:
    for fams in [("template",), ("template", "plain")]:
        tr.fit.quality(f"floor {floor} on {'+'.join(fams)}", select(p, floor=floor, floor_fams=fams))
for top in [2, 3, 4]:
    for mg in [3, 4, 5]:
        tr.fit.quality(f"top {top} min_goal {mg}", select(p, top=top, min_goal=mg))
