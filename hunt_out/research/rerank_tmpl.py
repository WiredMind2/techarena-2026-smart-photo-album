"""Templated-only re-ranker with beat-level clause-tier features (fixed clause lists, no learned encodings)."""
import sys
sys.path.insert(0, r"C:\Users\willi\Documents\Python\Internships\Huawei\2027\TechArena\hunt_out")
import re
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
import train_rerank as tr

d = tr.d
c = tr.collect(); X0 = np.stack(c._X.to_numpy()); y = c.key.to_numpy()
fam = d.fam.to_numpy()[c.idx]
fold = c.fold.to_numpy()
p_base = np.load(tr.tl.OUT / "rerank_p_tt_d.npy")
ENT = re.compile(r"<(\w+?)\d+>[^<]*</\1\d+>")
clause = d.gist.str.lower().map(lambda g: ENT.sub(lambda m: "<" + m.group(1) + ">", g)).str.rstrip(". ").str.rsplit(", ", n=1).str[-1]
TOP = {"the subject smiles", "the shot is in landscape orientation", "the shot is in portrait orientation", "the shot is a wide view",
       "the surface detailed"}
BAD = {"a hand covers the corner of the lens", "a thumb appears at the edge", "the frame is slightly tilted", "the screen is visible",
       "the horizon is tilted", "the shot is blurred", "the subject has eyes closed", "the foreground is blurred",
       "the background is out of focus", "the image is slightly grainy", "shoulders relaxed", "the background softly out of focus",
       "one arm extended toward the lens", "lit from above"}
top = clause.isin(TOP).to_numpy(); bad = clause.isin(BAD).to_numpy()
pg = d.pg.to_numpy()
G = pd.DataFrame({"pg": pg, "top": top, "bad": bad}).groupby("pg").agg(ntop=("top", "sum"), nbad=("bad", "sum"), n=("top", "size"))
own_top = top[c.idx].astype(float); own_bad = bad[c.idx].astype(float)
bt = G.reindex(pg[c.idx])
F = np.column_stack([own_top, own_bad, bt.ntop.to_numpy(), bt.nbad.to_numpy(), (bt.n - bt.nbad).to_numpy(), (bt.ntop > 0).to_numpy()])
st = pd.DataFrame({"sid": c.sid.to_numpy(), "ntop": bt.ntop.to_numpy(), "anytop": (bt.ntop > 0).to_numpy()})
F = np.column_stack([F, st.groupby("sid").anytop.transform("sum").to_numpy(), st.groupby("sid").ntop.rank(ascending=False).to_numpy()])
cat0 = np.zeros(X0.shape[1], bool); cat0[-2:] = True
tm = fam == "template"
for name, X, cat, train_mask in [("templated-only, base features", X0, cat0, tm), ("templated-only + clause beat features", np.hstack([X0, F]),
                                  np.r_[cat0, np.zeros(F.shape[1], bool)], tm), ("both families + clause beat features", np.hstack([X0, F]),
                                  np.r_[cat0, np.zeros(F.shape[1], bool)], fam != "unique")]:
    p = p_base.copy()
    for f in range(5):
        trm = train_mask & (fold != f); te = tm & (fold == f)
        p[te] = HistGradientBoostingClassifier(categorical_features=cat, **tr.KW).fit(X[trm], y[trm]).predict_proba(X[te])[:, 1]
    tr.fit.quality(name, tr.select(c, p, .45))
