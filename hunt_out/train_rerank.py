"""Train and cross-validate the type-aware re-ranker through the serving candidate builder.

Run from the repo root: .venv/Scripts/python.exe -u hunt_out/train_rerank.py
"""
import pickle

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier

from serving4 import scene_candidates4, scene_keys_rerank
import train_layer as tl

d, fit = tl.d, tl.fit
BASE = dict(tl.BASE, types={t: i for i, t in enumerate(sorted(d.pred_type.astype(str).unique()))},
            tags={t: i for i, t in enumerate(sorted(d.tag.unique()))}, threshold=.45)
KW = dict(max_iter=150, max_leaf_nodes=15, learning_rate=.08, l2_regularization=2, random_state=1,
          early_stopping=False)


def collect():
    parts = []
    for album, x in d.groupby("album", sort=False):
        counts = x.groupby("pred_story").pred_key.sum().to_dict()
        rows, ranks, goals, X, unique, _ = scene_candidates4(
            x.title.tolist(), x.gist.tolist(), x.ts.to_numpy(), x.pred_story.to_numpy(), counts, BASE,
            x.pred_type.astype(str).tolist())
        idx = x.index.to_numpy()[rows]
        parts.append(pd.DataFrame({"idx": idx, "r": ranks, "goal": goals, "unique": unique,
                                   "fold": x.fold.iloc[0], "key": d.key.to_numpy()[idx],
                                   "sid": album + "|" + x.pred_story.to_numpy()[rows].astype(str)}).assign(_X=list(X)))
    return pd.concat(parts, ignore_index=True)


def select(c, p, thr=.45):
    nonu = (~c.unique).to_numpy().astype(bool)
    t = c.assign(p=np.where(nonu, p, -c.r.to_numpy())).sort_values(["sid", "p"], ascending=[True, False], kind="stable")
    q = t.groupby("sid").cumcount()
    big = ((t.goal >= 4) & nonu[t.index]).to_numpy()
    keep = np.where(big, (q < 3) | (t.p > thr), q < t.goal)
    keep = np.where(nonu[t.index], keep, t.r < t.goal)
    return d.index.isin(t.idx[keep])


def main():
    c = collect()
    X = np.stack(c._X.to_numpy()); y = c.key.to_numpy()
    nonu = (~c.unique).to_numpy().astype(bool)
    cat = np.zeros(X.shape[1], bool); cat[-2:] = True
    p = np.full(len(c), np.nan)
    for f in range(5):
        tr = nonu & (c.fold != f).to_numpy(); te = (c.fold == f).to_numpy()
        p[te] = HistGradientBoostingClassifier(categorical_features=cat, **KW).fit(X[tr], y[tr]).predict_proba(X[te])[:, 1]
    for thr in [.4, .45, .5]:
        fit.quality(f"OOF rerank thr {thr}", select(c, p, thr))
    final = HistGradientBoostingClassifier(categorical_features=cat, **KW).fit(X[nonu], y[nonu])
    model = dict(BASE, layer=final)
    pickle.dump(model, open(tl.OUT / "rerank_model.pkl", "wb"))
    full = np.zeros(len(d), bool)
    for album, x in d.groupby("album", sort=False):
        counts = x.groupby("pred_story").pred_key.sum().to_dict()
        fl, _ = scene_keys_rerank(x.title.tolist(), x.gist.tolist(), x.ts.to_numpy(), x.pred_story.to_numpy(),
                                  counts, model, x.pred_type.astype(str).tolist())
        full[x.index.to_numpy()] = fl == "Y"
    ref = select(c, final.predict_proba(X)[:, 1])
    print("serving vs training mismatches", int((full != ref).sum()), flush=True)
    assert (full == ref).all()
    fit.quality("final rerank (in-sample)", full)


if __name__ == "__main__":
    main()
