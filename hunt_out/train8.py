"""Fit the static and conditional decisions used by the coverage selector."""

import numpy as np
import train7
from sklearn.ensemble import HistGradientBoostingClassifier

from hunt_out import serving8 as sv


def classifier(leaves=10, minimum=10):
    return HistGradientBoostingClassifier(
        max_iter=120,
        learning_rate=0.08,
        max_leaf_nodes=leaves,
        min_samples_leaf=minimum,
        random_state=34,
        l2_regularization=3,
        early_stopping=False,
    )


def fit(albums):
    data, _ = train7.training_data(albums)
    model = train7.fit(albums)
    t = sv.scene_pool(data, model["weights"])
    t = t[t.goal7 > 3].copy()
    A = sv.scene_features(t)
    M = sv.roles8(t)
    tail = t.rank7.ge(3).to_numpy()
    for key, x in (
        ("roles", np.column_stack([M[0], A[:, :18]])),
        ("joined", np.column_stack([A, *M, A[:, :18]])),
    ):
        model[key] = classifier().fit(x[tail], t.key[tail])
    # Training examples for the next decision stop when the known quota is full.
    # Serving integrates over possible histories and never receives key labels.
    y = t.key.to_numpy()
    previous = t.groupby("id7").key.cumsum() - t.key.astype(int)
    ii = np.flatnonzero((previous >= 3) & (previous < t.goal7))
    rank = t.rank7.to_numpy()
    start = ii - rank[ii]
    history = y[np.minimum(ii[:, None], start[:, None] + np.arange(int(rank.max())))]
    features = sv.history_features(t, A, M)(ii, history)
    model["sequence"] = classifier(8, 12).fit(features, y[ii])
    return model
