"""Train and cross-validate the long-tail layer through the serving candidate builder.

Run from the repo root: .venv/Scripts/python.exe -u hunt_out/train_layer.py
"""
import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score

from check_choice import OUT
from serving3 import scene_candidates, scene_keys_layer

sys.path.insert(0, str(OUT))
import fit  # noqa: E402

d = fit.d
w = np.round(np.load(OUT / "coefboth.npy") / 1.07)
prior = pickle.load(open(OUT / "model_all.pkl", "rb"))["model"]
BASE = {"weights": [(t, float(v)) for t, v in zip(fit.terms, w) if v != 0], "terms": list(fit.terms),
        "suffixes": frozenset(prior[4]), "gap": 46.0, "bonus": .5, "top": 3, "min_goal": 4}


def params():
    return dict(max_iter=90, max_leaf_nodes=9, l2_regularization=2, random_state=1, early_stopping=False)


def collect():
    parts = []
    for album, x in d.groupby("album", sort=False):
        counts = x.groupby("pred_story").pred_key.sum().to_dict()
        rows, ranks, goals, X, unique, _ = scene_candidates(
            x.title.tolist(), x.gist.tolist(), x.ts.to_numpy(), x.pred_story.to_numpy(), counts, BASE)
        idx = x.index.to_numpy()[rows]
        parts.append(pd.DataFrame({"idx": idx, "r": ranks, "goal": goals, "unique": unique,
                                   "fold": x.fold.iloc[0], "key": d.key.to_numpy()[idx]}).assign(_X=list(X)))
    return pd.concat(parts, ignore_index=True)


def flags_from(c, proba, thr):
    keep = (c.r < c.goal).to_numpy().copy()
    big = ((c.goal >= 4) & ~c.unique).to_numpy().astype(bool)
    keep[big] = (c.r.to_numpy()[big] < 3) | (proba[big] > thr)
    return d.index.isin(c.idx[keep])


def main():
    c = collect()
    X = np.stack(c._X.to_numpy())
    print("candidates", X.shape, flush=True)
    fit.quality("no layer (must equal 80.926)", d.index.isin(c.idx[c.r < c.goal]))
    train_mask = ((c.goal >= 4) & ~c.unique & (c.r >= 3)).to_numpy()
    proba = np.full(len(c), np.nan)
    for f in range(5):
        tr = train_mask & (c.fold != f).to_numpy()
        te = (c.fold == f).to_numpy()
        m = HistGradientBoostingClassifier(**params()).fit(X[tr], c.key.to_numpy()[tr])
        proba[te] = m.predict_proba(X[te])[:, 1]
    ev = train_mask
    print("OOF AUC", round(roc_auc_score(c.key[ev], proba[ev]), 4), flush=True)
    for thr in [.35, .4, .45, .5, .55]:
        fit.quality(f"OOF layer thr {thr}", flags_from(c, proba, thr))
    final = HistGradientBoostingClassifier(**params()).fit(X[train_mask], c.key.to_numpy()[train_mask])
    model = dict(BASE, layer=final, threshold=.45)
    pickle.dump(model, open(OUT / "layer_model.pkl", "wb"))
    # serving function on the same inputs must reproduce candidate-level flags with the final model
    full = np.zeros(len(d), bool)
    for album, x in d.groupby("album", sort=False):
        counts = x.groupby("pred_story").pred_key.sum().to_dict()
        fl, _ = scene_keys_layer(x.title.tolist(), x.gist.tolist(), x.ts.to_numpy(),
                                 x.pred_story.to_numpy(), counts, model)
        full[x.index.to_numpy()] = fl == "Y"
    ref = flags_from(c, final.predict_proba(X)[:, 1], .45)
    print("serving vs training flags mismatches", int((full != ref).sum()), flush=True)
    assert (full == ref).all()
    fit.quality("final layer (in-sample)", full)


if __name__ == "__main__":
    main()
