"""Hold features, folds, counts and decoding fixed while changing the training loss."""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import sparse
from scipy.optimize import minimize
from scipy.special import expit
from threadpoolctl import threadpool_limits

from check_choice import OUT, data, features, lexical_matrix, pick, read_model, reference, runs
from review import dice
from train_choice import variants


def binary_loss_fit(X, y, penalty):
    # Same smooth absolute-value and L2 penalties as the conditional model.
    # Pointwise logistic regression also needs a free intercept.
    XT = X.T.tocsr()

    def loss(v):
        w = v[:-1]
        scores = X @ w + v[-1]
        error = expit(scores) - y
        norm = np.sqrt(w * w + .0001)
        value = np.logaddexp(0., scores).sum() - y @ scores + penalty @ norm + .05 * (w @ w)
        return value, np.r_[XT @ error + penalty * w / norm + .1 * w, error.sum()]

    fit = minimize(loss, np.zeros(X.shape[1]+1), method="L-BFGS-B", jac=True,
                   options={"ftol": 1e-8, "maxiter": 600})
    if not fit.success:
        raise RuntimeError(fit.message)
    return fit.x[:-1]


def main():
    d = data()
    base = reference(d)
    pred = {"reference": base.key_photo.eq("Y").to_numpy()}
    for arm in ("pointwise", "top_k", "one_per_title", "choice"):
        pred[arm] = np.zeros(len(d), bool)
    for f in range(5):
        mask = d.fold == f
        model = read_model(f, d[~mask])
        uni, _, bi, coefs, endings = model
        train = d[~mask]
        album = train.groupby("album").title
        train = train[(album.transform("nunique") / album.transform("size") < .6)
                      & train.true_story.ne("Noise")]
        assert set(endings) == variants(train)
        g = runs(train, train.true_story, endings)
        t, words, pairs = lexical_matrix(train)
        X = sparse.hstack([t, features(train, train.true_story, g)], format="csr")
        dim = t.shape[1]
        y = train.key.to_numpy(float)
        penalty = np.r_[np.full(dim, 5.), np.full(len(coefs), .2)]
        start = binary_loss_fit(X, y, penalty)
        penalty[:dim] = 2.5 / (.12 + abs(start[:dim]))
        w = binary_loss_fit(X, y, penalty)
        w[:dim][abs(w[:dim]) < .45] = 0

        test = d.loc[mask, ["album", "title", "gist"]].copy()
        test["pred_story"] = base.story_id[mask]
        test["pred_key"] = base.key_photo[mask].eq("Y")
        g = runs(test, test.pred_story, endings)
        x = features(test, test.pred_story, g)
        t, _, _ = lexical_matrix(test, words, pairs)
        point = t @ w[:dim] + x @ w[dim:]
        s = t @ np.array([uni.get(k, 0.) for k in words] + [bi.get(k, 0.) for k in pairs]) + x @ coefs
        pred["pointwise"][mask] = pick(test, g, point)
        pred["choice"][mask] = pick(test, g, s)
        pred["one_per_title"][mask] = pick(test, np.arange(len(test)), s)
        pred["top_k"][mask] = pick(test.assign(title=np.arange(len(test))), np.arange(len(test)), s)
        print("scored fold", f, flush=True)
    table = pd.DataFrame({arm: dice(d, v) for arm, v in pred.items()})
    paired = pd.read_csv(OUT / "paired.csv").set_index("album").loc[table.index]
    np.testing.assert_allclose(table.choice, paired.new_hl, atol=1e-10)
    np.testing.assert_allclose(table.reference, paired.old_hl, atol=1e-10)
    table.to_csv(OUT / "ablation.csv")
    print("album-mean highlight Dice", table.mean().round(3).to_dict())
    for arm in table.columns[:-1]:
        diff = table.choice - table[arm]
        print("choice minus", arm, round(diff.mean(), 3), "SE", round(diff.sem(), 3),
              "wins", (diff > 0).sum(), "losses", (diff < 0).sum())


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        main()
