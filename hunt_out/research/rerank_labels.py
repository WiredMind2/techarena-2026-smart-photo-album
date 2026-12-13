"""Add the Labels column (and POI_cat) of the candidate row, plus scene-level label mix, as re-ranker features."""
import sys
from pathlib import Path
import numpy as np
import pandas as pd

HUNT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HUNT))
import train_rerank as tr  # noqa: E402
from sklearn.ensemble import HistGradientBoostingClassifier  # noqa: E402

d = tr.d
c = tr.collect(); X0 = np.stack(c._X.to_numpy()); y = c.key.to_numpy()
nonu = (~c.unique).to_numpy().astype(bool); fold = c.fold.to_numpy()
labs = sorted(d.Labels.astype(str).unique()); lab_code = {l: i for i, l in enumerate(labs)}
pcs = d.POI_cat.astype(str).value_counts(); pcs = pcs[pcs >= 100].index.tolist(); pc_code = {v: i for i, v in enumerate(pcs)}
lab = d.Labels.astype(str).map(lab_code).to_numpy()[c.idx].astype(float)
pc = d.POI_cat.astype(str).map(pc_code).astype(float).to_numpy()[c.idx]
# label of the scene's first shot and number of distinct labels in the scene
pg = d.pg.to_numpy()
G = pd.DataFrame({"pg": pg, "lab": d.Labels.astype(str).to_numpy()}).groupby("pg").lab
first_lab = G.first().map(lab_code).reindex(pg[c.idx]).to_numpy().astype(float)
nlab = G.nunique().reindex(pg[c.idx]).to_numpy().astype(float)
# story-level: how many candidates share this label; rank of this label's frequency
st = pd.DataFrame({"sid": c.sid.to_numpy(), "lab": lab})
same_lab = st.groupby(["sid", "lab"]).lab.transform("size").to_numpy().astype(float)
F = np.column_stack([lab, pc, first_lab, nlab, same_lab])
cat0 = np.zeros(X0.shape[1], bool); cat0[-2:] = True
for name, X, cat in [("base", X0, cat0),
                     ("+ Labels/POI_cat", np.hstack([X0, F]), np.r_[cat0, [True, True, True, False, False]])]:
    pp = np.full(len(c), np.nan)
    for f in range(5):
        trm = nonu & (fold != f); te = fold == f
        pp[te] = HistGradientBoostingClassifier(categorical_features=cat, **tr.KW).fit(X[trm], y[trm]).predict_proba(X[te])[:, 1]
    for thr in [.45]:
        tr.fit.quality(f"{name} thr {thr}", tr.select(c, pp, thr))
