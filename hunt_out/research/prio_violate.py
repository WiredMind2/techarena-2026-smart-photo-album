"""Templated: priority-order violations among generic templates in OUR picks vs in the truth.
Priorities = pairwise win counts per story type (in-sample diagnostic)."""
import sys
sys.path.insert(0, r"C:\Users\willi\Documents\Python\Internships\Huawei\2027\TechArena\hunt_out")
import itertools
import numpy as np
import pandas as pd
import train_rerank as tr

d = tr.d
c = tr.collect()
p = np.load(tr.tl.OUT / "rerank_p_tt_d.npy")
d["picked"] = tr.select(c, p, .45)
PFX = r"^(?:Second shot|Tilted view|Close view|Wider view|Blurred view) of "
d["base"] = d.title.str.replace(PFX, "", regex=True)
t = d[(d.fam == "template") & (d.true_story != "Noise")]
mom = t.groupby(["album", "true_story", "story_type", "base"]).agg(key=("key", "any"), pick=("picked", "any")).reset_index()
nalb = mom.groupby(["story_type", "base"]).album.transform("nunique")
mom = mom[nalb >= 3]
wins = {}
for (a, s, ty), g in mom.groupby(["album", "true_story", "story_type"]):
    for (i, r1), (j, r2) in itertools.combinations(g.iterrows(), 2):
        if r1.key != r2.key:
            w, l = (r1.base, r2.base) if r1.key else (r2.base, r1.base)
            wins[(ty, w, l)] = wins.get((ty, w, l), 0) + 1


def violations(col):
    v = tot = 0
    for (a, s, ty), g in mom.groupby(["album", "true_story", "story_type"]):
        for (i, r1), (j, r2) in itertools.combinations(g.iterrows(), 2):
            if r1[col] != r2[col]:
                w, l = (r1.base, r2.base) if r1[col] else (r2.base, r1.base)
                fw, bw = wins.get((ty, w, l), 0), wins.get((ty, l, w), 0)
                if fw + bw >= 3:
                    tot += 1
                    v += bw > fw
    return v, tot


print("truth  (violations, decided pairs):", violations("key"))
print("picks  (violations, decided pairs):", violations("pick"))
