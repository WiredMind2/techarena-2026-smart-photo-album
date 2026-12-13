"""Moment-level kNN label transfer as a re-ranker feature: for each candidate, the similarity-weighted key rate of
its K nearest candidates (bge-small embeddings) of the same predicted story type in OTHER folds (nested)."""
import json
import sys
from pathlib import Path
import numpy as np
import pandas as pd

HUNT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HUNT))
import train_rerank as tr  # noqa: E402
from sklearn.ensemble import HistGradientBoostingClassifier  # noqa: E402

d = tr.d
E = np.load(tr.tl.OUT.parents[0] / "embed_bge_small_40albums.npy").astype(np.float32)
E /= np.linalg.norm(E, axis=1, keepdims=True)
c = tr.collect(); X0 = np.stack(c._X.to_numpy()); y = c.key.to_numpy().astype(float)
nonu = (~c.unique).to_numpy().astype(bool); fold = c.fold.to_numpy()
idx = c.idx.to_numpy(); ptype = d.pred_type.astype(str).to_numpy()[idx]
V = E[idx]


def knn_feats(train_mask, apply_mask, K=20):
    out = np.full((len(c), 3), np.nan)
    for ty in np.unique(ptype[apply_mask]):
        tr_i = np.flatnonzero(train_mask & (ptype == ty))
        ap_i = np.flatnonzero(apply_mask & (ptype == ty))
        if len(tr_i) < K or len(ap_i) == 0:
            continue
        sims = V[ap_i] @ V[tr_i].T
        top = np.argpartition(-sims, K - 1, axis=1)[:, :K]
        s = np.take_along_axis(sims, top, 1); lab = y[tr_i][top]
        w = np.exp(10 * s)
        out[ap_i, 0] = (w * lab).sum(1) / w.sum(1)
        out[ap_i, 1] = s.max(1)
        out[ap_i, 2] = lab[np.arange(len(ap_i)), np.argmax(s, 1)]
    return out


cat0 = np.zeros(X0.shape[1], bool); cat0[-2:] = True
p = np.full(len(c), np.nan)
for f in range(5):
    F = np.full((len(c), 3), np.nan)
    F[fold == f] = knn_feats(nonu & (fold != f), fold == f)[fold == f]
    for g in range(5):
        if g != f:
            F[fold == g] = knn_feats(nonu & (fold != f) & (fold != g), fold == g)[fold == g]
    X = np.hstack([X0, F])
    cat = np.r_[cat0, np.zeros(3, bool)]
    trm = nonu & (fold != f); te = fold == f
    p[te] = HistGradientBoostingClassifier(categorical_features=cat, **tr.KW).fit(X[trm], y[trm]).predict_proba(X[te])[:, 1]
    print("fold", f, flush=True)
tr.fit.quality("re-ranker + moment kNN (bge, same type)", tr.select(c, p, .45))
np.save(tr.tl.OUT / "rerank_p_knn.npy", p)
