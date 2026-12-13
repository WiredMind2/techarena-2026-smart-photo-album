"""Compare a two-stage conditional logit with Focus on the same held-out bursts.

A story chooses a set of bursts. Each burst chooses a representative. Both
rankers learn only from the other distinct-title album. Preserve the Focus
count per story to isolate ordering from the number of highlights selected.
"""

import numpy as np
import pandas as pd
from limits26 import fold_inputs
from scipy.optimize import minimize
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from hunt_out.bursts14 import moment_cues
from hunt_out.expressive import expressive_features
from hunt_out.serving7 import burst_features


def features(data):
    x, scene, story, _ = burst_features(data, 46)
    t = data.loc[x.index]
    frames = pd.concat([expressive_features(t, x), moment_cues(t)], axis=1)
    groups = frames.groupby(scene, sort=False)
    bursts = pd.concat([groups.mean(), groups.max(), groups.min()], axis=1)
    return frames, scene, bursts, story.groupby(scene, sort=False).first()


def rank(train, labels, groups, test):
    """Conditional softmax loss, one positive term per marked item."""
    group = pd.factorize(groups)[0]
    y = np.asarray(labels, dtype=float)
    positives = np.bincount(group, weights=y)
    scale = StandardScaler()
    x = scale.fit_transform(train.to_numpy(dtype=float))

    def loss(w):
        z = x @ w
        top = np.full(len(positives), -np.inf)
        np.maximum.at(top, group, z)
        z = z - top[group]
        mass = np.exp(z)
        partition = np.bincount(group, weights=mass)
        residual = mass * (positives / partition)[group] - y
        # The same L2 regularization strength applies to both stages.
        return np.log(partition) @ positives - z @ y + 100 * (
            w @ w
        ), x.T @ residual + 200 * w

    fit = minimize(loss, np.zeros(x.shape[1]), jac=True, method="L-BFGS-B")
    if not fit.success:
        raise RuntimeError(fit.message)
    return pd.Series(
        scale.transform(test.to_numpy(dtype=float)) @ fit.x, index=test.index
    )


def centered(values, group):
    residual = values - values.groupby(group).transform("mean")
    return residual / max(float(residual.std()), 1e-6)


def compare(training, inputs):
    data, table, photos, truth, valid, original = inputs
    fit = training.loc[training.unique & training.story.ne("Noise")]
    assert fit.album.nunique() == 1
    tx, tg, tb, ts = features(fit)
    x, g, b, s = features(data)
    np.testing.assert_array_equal(g, photos.scene)
    frame = centered(rank(tx, fit.key, tg, x), g)
    burst = centered(rank(tb, fit.key.groupby(tg).any(), ts, b), s)
    reference = photos.score + 2.0 * photos.evidence
    margin = table.margin - 0.30 * table.pressure
    selected = (table.order == 0) | ((table.order < 15) & (margin >= 0))
    budget = selected.groupby(table.story).transform("sum")
    # The first burst is mandatory in Focus even if below threshold. Give it
    # priority within each story before ranking the remaining candidates.
    prior = margin.mask(table.order == 0, np.inf).mask(table.order >= 15, -np.inf)
    prior = prior.reindex(b.index)

    def score(row_score, burst_score):
        best = row_score.groupby(g, sort=False).idxmax()
        order = burst_score.groupby(s).rank(ascending=False, method="first")
        keep = order <= budget.reindex(order.index)
        picks = np.zeros(len(data), bool)
        picks[best[keep].to_numpy()] = True
        return picks & valid

    def dice(y):
        return 200 * (y & truth).sum() / (y.sum() + truth.sum())

    baseline = score(reference, prior)
    np.testing.assert_array_equal(baseline, original)
    results = {}
    for role in ("frame", "burst", "both"):
        for weight in (0, 0.1, 0.25, 0.5, 1):

            def mix(old, new, active, weight=weight):
                if not active or weight == 0:
                    return old
                return new if weight == 1 else (1 - weight) * old + weight * new

            picks = score(
                mix(reference, frame, role != "burst"),
                mix(prior, burst, role != "frame"),
            )
            results[role, weight] = dice(picks)
    return results


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        rows = []
        for tag, i, train, inputs in fold_inputs(True):
            rows.append(compare(train, inputs))
            print("verified", flush=True)
        means = pd.DataFrame(rows).mean()
        means.index = pd.MultiIndex.from_tuples(means.index)
        print("Mean held-out highlight Dice by role and blend weight")
        print(means.unstack().round(5).to_string())
