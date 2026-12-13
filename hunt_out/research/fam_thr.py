import sys
sys.path.insert(0, r"C:\Users\willi\Documents\Python\Internships\Huawei\2027\TechArena\hunt_out")
import numpy as np, pandas as pd
import train_rerank as tr
d = tr.d
c = tr.collect()
p = np.load(tr.tl.OUT / "rerank_p_tt_d.npy")
fam = d.groupby("album").fam.first()
nonu = (~c.unique).to_numpy().astype(bool)
def sel(thr, top, mg):
    t = c.assign(p=np.where(nonu, p, -c.r.to_numpy())).sort_values(["sid", "p"], ascending=[True, False], kind="stable")
    q = t.groupby("sid").cumcount().to_numpy()
    big = ((t.goal >= mg) & nonu[t.index]).to_numpy()
    keep = np.where(big, (q < top) | (t.p.to_numpy() > thr), q < t.goal.to_numpy())
    keep = np.where(nonu[t.index], keep, t.r.to_numpy() < t.goal.to_numpy())
    return d.index.isin(t.idx[keep])
rows = []
for thr in [.3, .35, .4, .45, .5, .55, .6]:
    for top in [2, 3, 4]:
        for mg in [3, 4, 5]:
            y = tr.fit.dice(d, sel(thr, top, mg))
            rows.append({"thr": thr, "top": top, "mg": mg, **y.groupby(fam).mean().round(2).to_dict()})
R = pd.DataFrame(rows)
for f in ["template", "plain"]:
    print(f, R.sort_values(f, ascending=False).head(4)[["thr", "top", "mg", f]].to_string(index=False))
print("shipped:", R[(R.thr == .45) & (R.top == 3) & (R.mg == 4)][["template", "plain"]].to_string(index=False))
