import sys
sys.path.insert(0, r"C:\Users\willi\Documents\Python\Internships\Huawei\2027\TechArena\hunt_out")
import numpy as np, pandas as pd
import train_rerank as tr
d = tr.d
c = tr.collect()
p = np.load(tr.tl.OUT / "rerank_p_tt_d.npy")
c["p"] = p; c["fam"] = d.fam.to_numpy()[c.idx]; c["title"] = d.title.to_numpy()[c.idx]
c["gist"] = d.gist.str.replace(r"</?\w+>", "", regex=True).to_numpy()[c.idx]; c["type"] = d.pred_type.to_numpy()[c.idx]
c["n_scene"] = d.groupby("pg").idx.transform("size").to_numpy()[c.idx]
pl = c[c.fam == "plain"]
print("== confident false positives (p > .93, not key)")
for r in pl[(pl.p > .93) & ~pl.key].sample(18, random_state=1).itertuples():
    print(f"  p={r.p:.2f} n={r.n_scene} {r.type[:14]:14} | {r.title[:36]:36} | {r.gist[:100]}")
print("== confident misses (p < .08, key)")
for r in pl[(pl.p < .08) & pl.key].sample(18, random_state=1).itertuples():
    print(f"  p={r.p:.2f} n={r.n_scene} {r.type[:14]:14} | {r.title[:36]:36} | {r.gist[:100]}")
print(len(pl[(pl.p > .93) & ~pl.key]), "confident FPs;", len(pl[(pl.p < .08) & pl.key]), "confident misses;", int(pl.key.sum()), "plain keys")
