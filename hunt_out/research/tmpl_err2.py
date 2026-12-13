"""Templated errors of the OOF re-ranker: generic recurring templates vs album-specific moments."""
import sys
sys.path.insert(0, r"C:\Users\willi\Documents\Python\Internships\Huawei\2027\TechArena\hunt_out")
import numpy as np
import pandas as pd
import train_rerank as tr

d = tr.d
c = tr.collect()
p = np.load(tr.tl.OUT / "rerank_p_tt_d.npy")
d["picked"] = tr.select(c, p, .45)
PFX = r"^(?:Second shot|Tilted view|Close view|Wider view|Blurred view) of "
d["base"] = d.title.str.replace(PFX, "", regex=True)
t = d[(d.fam == "template") & (d.pred_story != "Noise")].copy()
nalb = t.groupby(["story_type", "base"]).album.transform("nunique")
t["generic"] = nalb >= 3
t["person"] = t.tag.isin(["Human", "Humans"])
for col in ["generic", "person"]:
    g = t.groupby(col)
    print(col, pd.DataFrame({"keys": g.key.sum(), "hits": g.apply(lambda x: (x.key & x.picked).sum(), include_groups=False),
                             "miss": g.apply(lambda x: (x.key & ~x.picked).sum(), include_groups=False),
                             "fp": g.apply(lambda x: (~x.key & x.picked).sum(), include_groups=False)}).to_string())
# album-specific, non-person moments: examples of misses and FPs in the same story
sp = t[~t.generic & ~t.person]
ex = sp[(sp.key & ~sp.picked) | (~sp.key & sp.picked)]
for (a, s), g in list(ex.groupby(["album", "pred_story"]))[:10]:
    full = t[(t.album == a) & (t.pred_story == s)]
    print(f"\n{a} {s} {full.pred_type.iloc[0]}")
    seen = set()
    for r in full.itertuples():
        if r.base in seen:
            continue
        seen.add(r.base)
        mk = full[full.base == r.base]
        print(f"   {'K' if mk.key.any() else '-'}{'P' if mk.picked.any() else ' '} {'G' if r.generic else ' '} {r.tag[:5]:5} n={len(mk):2d} {r.base[:50]}")
