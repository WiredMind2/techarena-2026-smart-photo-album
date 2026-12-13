"""Fully nested CV of the shipped highlight selector (the 88.7 / 89.3 ZIPs' selection stage).

For each outer fold f: integer caption weights refit WITHOUT fold f (cv_heur_w.pkl, made by cv_heur.py), candidates
and features rebuilt with those weights for every album, re-ranker trained on folds != f, scored on fold f.
This is the deployment protocol (everything learned on training albums, applied to unseen ones). The usual OOF
number (83.17) reuses all-album weights inside the candidate features and is optimistic.
Run from the repo root: .venv/Scripts/python.exe -u hunt_out/research/nested_cv.py
"""
import pickle
import sys
from pathlib import Path

import numpy as np

HUNT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HUNT))
import train_rerank as tr  # noqa: E402
from sklearn.ensemble import HistGradientBoostingClassifier  # noqa: E402

ws = pickle.load(open(tr.tl.OUT / "cv_heur_w.pkl", "rb"))
base_c = tr.collect()  # all-album weights: the optimistic reference
p_ref = np.load(tr.tl.OUT / "rerank_p_tt_d.npy")
flags_nested = np.zeros(len(tr.d), bool)
for f in range(5):
    w = np.round(ws[f] / 1.07)
    tr.BASE["weights"] = [(t, float(v)) for t, v in zip(tr.fit.terms, w) if v != 0]
    c = tr.collect()
    X = np.stack(c._X.to_numpy()); y = c.key.to_numpy()
    nonu = (~c.unique).to_numpy().astype(bool)
    cat = np.zeros(X.shape[1], bool); cat[-2:] = True
    trm = nonu & (c.fold != f).to_numpy()
    m = HistGradientBoostingClassifier(categorical_features=cat, **tr.KW).fit(X[trm], y[trm])
    p = m.predict_proba(X)[:, 1]
    fl = tr.select(c, p, .45)
    flags_nested |= fl & (tr.d.fold.to_numpy() == f)
    print("outer fold", f, "done", flush=True)
tr.fit.quality("shipped OOF protocol (all-album weights)", tr.select(base_c, p_ref, .45))
tr.fit.quality("fully nested (weights + re-ranker refit per fold)", flags_nested)
