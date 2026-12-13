"""Out-of-fold target encoding of title templates (overall and per predicted type) on top of the re-ranker."""
import sys
sys.path.insert(0, r"C:\Users\willi\Documents\Python\Internships\Huawei\2027\TechArena\hunt_out")
import re
import numpy as np, pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
import train_rerank as tr

d, fit = tr.d, tr.fit
c = tr.collect(); X0 = np.stack(c._X.to_numpy()); y = c.key.to_numpy()
nonu = (~c.unique).to_numpy().astype(bool)
PFX = r"^(?:Second shot|Tilted view|Close view|Wider view|Blurred view|Near-duplicate|A close view|A wide view) of "
def norm(t, k):
    t = re.sub(PFX, "", t, flags=re.I).lower()
    return " ".join(re.findall(r"[a-z]+", t)[:k])
title = d.title.to_numpy()[c.idx]; typ = d.pred_type.astype(str).to_numpy()[c.idx]
ent = d.entity.to_numpy()[c.idx]
keys = {"t2": [norm(t, 2) for t in title], "t3": [norm(t, 3) for t in title], "ent": list(ent)}
keys.update({k + "|ty": [a + "|" + b for a, b in zip(v, typ)] for k, v in list(keys.items())})
fold = c.fold.to_numpy()
other = {}
for k, v in keys.items():
    v = np.asarray(v)
    seen = np.mean([np.isin(v[fold == f], v[(fold != f) & nonu]).mean() for f in range(5)])
    print(k, "share seen in other folds", round(seen, 3), flush=True)
def encode(train_mask, apply_mask, v, prior, m=5):
    s = pd.DataFrame({"v": v[train_mask], "y": y[train_mask]}).groupby("v").y.agg(["sum", "count"])
    rate = (s["sum"] + m * prior) / (s["count"] + m)
    out = pd.Series(v[apply_mask]).map(rate).to_numpy(float)
    cnt = pd.Series(v[apply_mask]).map(s["count"]).fillna(0).to_numpy(float)
    return out, cnt
cat = np.zeros(X0.shape[1] + 2 * len(keys), bool); cat[X0.shape[1] - 2:X0.shape[1]] = True
p = np.full(len(c), np.nan)
for f in range(5):
    trm = nonu & (fold != f); te = fold == f
    # nested OOF encoding for training rows (inner folds), plain encoding for the held-out fold
    E_tr = np.zeros((trm.sum(), 2 * len(keys))); E_te = np.zeros((te.sum(), 2 * len(keys)))
    prior = y[trm].mean()
    idx_tr = np.flatnonzero(trm)
    for j, (k, v) in enumerate(keys.items()):
        v = np.asarray(v)
        E_te[:, 2 * j], E_te[:, 2 * j + 1] = encode(trm, te, v, prior)
        for g in set(fold[trm]):
            inner = trm & (fold != g); app = trm & (fold == g)
            pos = np.searchsorted(idx_tr, np.flatnonzero(app))
            E_tr[pos, 2 * j], E_tr[pos, 2 * j + 1] = encode(inner, app, v, prior)
    m = HistGradientBoostingClassifier(categorical_features=cat, **tr.KW).fit(np.hstack([X0[trm], E_tr]), y[trm])
    p[te] = m.predict_proba(np.hstack([X0[te], E_te]))[:, 1]
for thr in [.4, .45, .5]:
    fit.quality(f"+title TE thr {thr}", tr.select(c, p, thr))
np.save(tr.tl.OUT / "rerank_p_te.npy", p)
