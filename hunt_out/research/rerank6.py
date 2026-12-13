"""Bagged re-ranker: average of HGBs on album-bootstrap resamples, versus the single shipped HGB."""
import sys
sys.path.insert(0, r"C:\Users\willi\Documents\Python\Internships\Huawei\2027\TechArena\hunt_out")
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
import train_rerank as tr

c = tr.collect(); X = np.stack(c._X.to_numpy()); y = c.key.to_numpy()
nonu = (~c.unique).to_numpy().astype(bool)
cat = np.zeros(X.shape[1], bool); cat[-2:] = True
album = c.sid.str.split("|").str[0].to_numpy()
fold = c.fold.to_numpy()
for nbag, frac in [(8, .8), (8, 1.0)]:
    p = np.full(len(c), np.nan)
    for f in range(5):
        trm = nonu & (fold != f); te = fold == f
        albums = np.unique(album[trm]); acc = np.zeros(te.sum())
        for b in range(nbag):
            rng = np.random.default_rng(b)
            pick = rng.choice(albums, int(len(albums) * frac), replace=frac >= 1)
            wts = np.array([np.sum(pick == a) for a in albums])
            w = dict(zip(albums, wts))
            sw = np.array([w[a] for a in album[trm]], float)
            kw = dict(tr.KW, random_state=b)
            m = HistGradientBoostingClassifier(categorical_features=cat, **kw)
            m.fit(X[trm][sw > 0], y[trm][sw > 0], sample_weight=sw[sw > 0])
            acc += m.predict_proba(X[te])[:, 1]
        p[te] = acc / nbag
    for thr in [.4, .45, .5]:
        tr.fit.quality(f"bag{nbag} frac{frac} thr {thr}", tr.select(c, p, thr))
