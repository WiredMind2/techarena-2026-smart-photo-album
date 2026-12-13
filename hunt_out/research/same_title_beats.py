"""Templated stories with several beats of the SAME base title (e.g. 'Group people' x6), some keyed, some not.
What separates keyed from non-keyed beats? Pairwise AUC within (story, title) for: best clause tier in the beat,
number of top-tier shots, beat size, position (earlier), our integer-score max, our OOF re-ranker probability."""
import sys
from pathlib import Path
import itertools
import re
import numpy as np
import pandas as pd

HUNT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HUNT))
import train_rerank as tr  # noqa: E402

d = tr.d
c = tr.collect()
p = np.load(tr.tl.OUT / "rerank_p_tt_d.npy")
pmap = pd.Series(p, index=c.idx.to_numpy())
ENT = re.compile(r"<(\w+?)\d+>[^<]*</\1\d+>")
d["clause"] = d.gist.str.lower().map(lambda g: ENT.sub(lambda m: "<" + m.group(1) + ">", g)).str.rstrip(". ").str.rsplit(", ", n=1).str[-1]
tiers = d[(d.fam == "template") & (d.true_story != "Noise")].groupby("clause").key.mean()  # in-sample diagnostic
d["tier"] = d.clause.map(tiers).fillna(0)
TOP = {"the subject smiles", "the shot is in landscape orientation", "the shot is in portrait orientation", "the shot is a wide view"}
d["top"] = d.clause.isin(TOP)
PFX = r"^(?:Second shot|Tilted view|Close view|Wider view|Blurred view) of "
d["base"] = d.title.str.replace(PFX, "", regex=True)
w = np.round(np.load(tr.tl.OUT / "coefboth.npy") / 1.07)
d["S"] = tr.fit.A @ w
t = d[(d.fam == "template") & (d.true_story != "Noise")]
B = t.groupby("g", sort=False).agg(album=("album", "first"), sid=("true_story", "first"), base=("base", "first"), key=("key", "any"),
                                   tmax=("tier", "max"), ntop=("top", "sum"), size=("key", "size"), first=("idx", "min"), smax=("S", "max"))
B["p"] = [pmap.get(i, np.nan) for i in t.groupby("g", sort=False).idx.apply(lambda s: s[s.isin(pmap.index)].iloc[0] if s.isin(pmap.index).any() else -1)]
B["earlier"] = -B["first"]
res = {k: [0, 0] for k in ["tmax", "ntop", "size", "earlier", "smax", "p"]}
groups = 0
for (a, s, b), g in B.groupby(["album", "sid", "base"]):
    if len(g) < 2 or g.key.nunique() < 2:
        continue
    groups += 1
    for i, j in itertools.combinations(range(len(g)), 2):
        r1, r2 = g.iloc[i], g.iloc[j]
        if r1.key == r2.key:
            continue
        hi, lo = (r1, r2) if r1.key else (r2, r1)
        for k in res:
            if pd.isna(hi[k]) or pd.isna(lo[k]):
                continue
            res[k][0] += (hi[k] > lo[k]) + .5 * (hi[k] == lo[k]); res[k][1] += 1
print("same-title groups with mixed keys:", groups)
print({k: round(v[0] / v[1], 3) for k, v in res.items() if v[1]})
