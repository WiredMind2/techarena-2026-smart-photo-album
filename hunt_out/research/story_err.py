"""Distribution of OOF re-ranker errors over TRUE stories (template + plain): perfect stories, swaps, by type."""
import sys
sys.path.insert(0, r"C:\Users\willi\Documents\Python\Internships\Huawei\2027\TechArena\hunt_out")
import numpy as np
import pandas as pd
import train_rerank as tr

d = tr.d
c = tr.collect()
p = np.load(tr.tl.OUT / "rerank_p_tt_d.npy")
d["picked"] = tr.select(c, p, .45)
t = d[(d.true_story != "Noise") & d.fam.isin(["template", "plain"])]
S = t.groupby(["album", "true_story"]).agg(fam=("fam", "first"), type=("story_type", "first"), n=("key", "size"), k=("key", "sum"),
                                            tp=("picked", lambda s: (s & t.loc[s.index, "key"]).sum()), picked=("picked", "sum"))
S["miss"] = S.k - S.tp; S["fp"] = S.picked - S.tp
S["perfect"] = (S.miss == 0) & (S.fp == 0)
for f, g in S.groupby("fam"):
    print(f, "stories", len(g), "perfect", round(g.perfect.mean(), 3), "| misses per story dist", g.miss.clip(upper=4).value_counts().sort_index().to_dict(),
          "| keys", int(g.k.sum()), "missed", int(g.miss.sum()))
    print(g.groupby("type").agg(stories=("k", "size"), perfect=("perfect", "mean"), miss_rate=("miss", "sum"), keys=("k", "sum"))
          .assign(miss_rate=lambda x: (x.miss_rate / x["keys"]).round(3)).sort_values("miss_rate").round(3).to_string())
    print(g.groupby(g.k.clip(upper=8)).apply(lambda x: round(x.miss.sum() / x.k.sum(), 3), include_groups=False).to_dict(), "miss rate by k")
