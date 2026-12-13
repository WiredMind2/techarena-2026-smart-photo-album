import sys
sys.path.insert(0, r"C:\Users\willi\Documents\Python\Internships\Huawei\2027\TechArena\hunt_out")
import numpy as np, pandas as pd
import train_rerank as tr
d = tr.d
c = tr.collect()
p = np.load(tr.tl.OUT / "rerank_p_tt_d.npy")
nonu = (~c.unique).to_numpy().astype(bool)
truek = d.groupby(["album", "pred_story"]).key.transform("sum").to_numpy()[c.idx]
tr.fit.quality("current rule", tr.select(c, p, .45))
t = c.assign(p=np.where(nonu, p, -c.r.to_numpy()), tk=truek).sort_values(["sid", "p"], ascending=[True, False], kind="stable")
q = t.groupby("sid").cumcount().to_numpy()
keep = q < t.tk.to_numpy()
tr.fit.quality("oracle count (true keys per predicted story), same ranking", d.index.isin(t.idx[keep]))
