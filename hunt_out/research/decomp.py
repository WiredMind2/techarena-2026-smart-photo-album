"""Decompose the OOF re-ranker's misses: key not the scene candidate (within-scene) vs candidate not picked."""
import sys
sys.path.insert(0, r"C:\Users\willi\Documents\Python\Internships\Huawei\2027\TechArena\hunt_out")
import numpy as np
import pandas as pd
import train_rerank as tr

d = tr.d
c = tr.collect()
p = np.load(tr.tl.OUT / "rerank_p_tt_d.npy")
picked = tr.select(c, p, .45)
cand = np.zeros(len(d), bool); cand[c.idx.to_numpy()] = True
keys = d.key.to_numpy() & (d.pred_story != "Noise").to_numpy()
fam = d.fam.to_numpy()
for f in ["template", "plain", "unique"]:
    m = keys & (fam == f)
    tot = m.sum()
    print(f, "keys", tot, "| picked", int((m & picked).sum()), "| candidate not picked", int((m & cand & ~picked).sum()),
          "| not a candidate (other row of its scene/title won)", int((m & ~cand).sum()),
          "| false positives", int((picked & ~d.key.to_numpy() & (fam == f)).sum()))
print("keys inside predicted Noise:", int((d.key & (d.pred_story == "Noise")).sum()))
# for non-candidate keys: was the scene's candidate picked (=> within-scene swap) or not?
gp = tr.fit.d.pg if "pg" in d else None
