"""Templated albums: profile of missed keys vs false positives of the OOF re-ranker."""
import sys
sys.path.insert(0, r"C:\Users\willi\Documents\Python\Internships\Huawei\2027\TechArena\hunt_out")
import re
import numpy as np
import pandas as pd
import train_rerank as tr

d = tr.d
c = tr.collect()
p = np.load(tr.tl.OUT / "rerank_p_tt_d.npy")
picked = tr.select(c, p, .45)
d["picked"] = picked
ENT = re.compile(r"<(\w+?)\d+>[^<]*</\1\d+>")
d["clause"] = d.gist.str.lower().map(lambda g: ENT.sub(lambda m: "<" + m.group(1) + ">", g)).str.rstrip(". ").str.rsplit(", ", n=1).str[-1]
d["msize"] = d.groupby("pg").key.transform("size")
t = d[(d.fam == "template") & (d.pred_story != "Noise")]
miss = t[t.key & ~t.picked]; fp = t[~t.key & t.picked]; hit = t[t.key & t.picked]
for name, col in [("tag", "tag"), ("type", "pred_type"), ("clause", "clause")]:
    tab = pd.DataFrame({"miss": miss[col].value_counts(), "fp": fp[col].value_counts(), "hit": hit[col].value_counts()}).fillna(0).astype(int)
    tab["net"] = tab.miss + tab.fp
    print(f"\n== by {name}")
    print(tab.sort_values("net", ascending=False).head(14).to_string())
print("\nscene size of misses", miss.msize.clip(upper=10).value_counts().sort_index().to_dict())
print("scene size of FPs   ", fp.msize.clip(upper=10).value_counts().sort_index().to_dict())
print("scene size of hits  ", hit.msize.clip(upper=10).value_counts().sort_index().to_dict())
