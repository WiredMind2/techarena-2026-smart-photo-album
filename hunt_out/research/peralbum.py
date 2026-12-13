import sys
sys.path.insert(0, r"C:\Users\willi\Documents\Python\Internships\Huawei\2027\TechArena\hunt_out")
import numpy as np, pandas as pd
import train_rerank as tr
d = tr.d
c = tr.collect()
p = np.load(tr.tl.OUT / "rerank_p_tt_d.npy")
fl = tr.select(c, p, .45)
y = tr.fit.dice(d, fl)
fam = d.groupby("album").fam.first()
# true-story/true-k oracle of the same scores, to separate story/count error from ranking error
print(pd.DataFrame({"dice": y.round(1), "fam": fam}).sort_values("dice").to_string())
