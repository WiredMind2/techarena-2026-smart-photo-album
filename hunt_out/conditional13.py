"""Condition a scene comparison on a short history of accepted photos."""

import re

import numpy as np

from hunt_out.relation12 import earlier_scenes, relation_features, relation_position


# BEGIN EMBEDDED CODE
def campsite_interiors(d, supported):
    """Bridge pauses inside an established stay at one named campsite."""
    camp = d.POI_cat.isin(["CAMPSITE", "CAMP_SITE"]) & ~d.POI.isin(["", "-"])
    if not camp.any():
        return np.zeros(len(d), dtype=bool)
    # Match the existing campsite grouping limit. Crossing a different place,
    # an unidentified venue or a long pause always starts a new run.
    cuts = ~camp | ~camp.shift(fill_value=False) | d.POI.ne(d.POI.shift())
    run = (cuts | d.ts.diff().gt(3900)).fillna(True).cumsum()
    times = d.ts.where(supported & camp)
    left = times.groupby(run).ffill()
    right = times.groupby(run).bfill()
    return (camp & (right - left).le(3 * 3600)).to_numpy(dtype=bool)


def seasonal_activity(predicted, titles, gists, labels, cats):
    """Use repeated evidence of participation when seasonal training support is thin."""
    n = len(titles)
    if n < 28:
        return predicted
    if labels.count("festival") >= max(4, n / 8):
        celebration = re.compile(r"\b(?:bonfires?|fireworks?)\b", re.IGNORECASE)
        occasions = sum(
            bool(celebration.search(a + " " + b)) for a, b in zip(titles, gists)
        )
        if occasions >= 3:
            return "Traditional Festival Celebration"
    if labels.count("festival") >= 3 or labels.count("gathering") > n / 5:
        return predicted
    ski = re.compile(
        r"\b(?:skis|skiing|ski boots|ski poles|snowboard\w*|piste)\b", re.IGNORECASE
    )
    active = sum(bool(ski.search(a + " " + b)) for a, b in zip(titles, gists))
    resort = sum(c.startswith("SKI_") for c in cats) > n / 2
    if active >= 6 and (resort or active >= n / 10):
        return "Skiing"
    return predicted


def conditional_head(t, regions, parameters):
    """Precompute content comparisons once, then vary only the selection history."""
    (rows, prior, mask, raw, position) = regions
    enc, pair, head, helper = parameters

    def sigmoid(x):
        return 1 / (1 + np.exp(-np.clip(x, -40, 40)))

    def project(x, layers):
        (w, b), (w2, b2) = layers
        z = x @ w + b
        return (z * sigmoid(z)) @ w2 + b2

    hidden = project(raw, enc)
    now = hidden[rows]
    relationships = np.empty((*prior.shape, 12), dtype=np.float32)
    matches = np.empty(prior.shape, dtype=np.float32)
    for start in range(0, len(rows), 512):
        sl = slice(start, start + 512)
        before = hidden[prior[sl]]
        current = np.broadcast_to(now[sl, None], before.shape)
        pairs = np.concatenate((current, before, current * before), axis=2)
        z = project(pairs, pair)
        relationships[sl] = sigmoid(z) * mask[sl, :, None]
        matches[sl] = sigmoid((z @ helper[0] + helper[1]).squeeze(-1))
    rank = t.rank7.to_numpy()[rows].astype(np.float32)
    goal = t.goal7.to_numpy()[rows].astype(np.float32)
    floor = np.ceil(t.length.to_numpy()[rows] / 20).astype(np.float32)
    fixed = np.column_stack([position[rows], now, relationships[:, :3].sum(1) - 1.5])

    def probability(i, past):
        accepted = relationships[i] * past[:, :, None]
        count = accepted.sum(1)
        mass = past.sum(1)
        similar = (matches[i] * past).sum(1)
        x = np.column_stack(
            [
                fixed[i],
                (count - 2.5).clip(-2, 2),
                accepted.max(1),
                count * 3 / np.maximum(1, mass[:, None]) - 1.5,
                mass / 5,
                (rank[i] - mass) / 3,
                (goal[i] - mass) / 3,
                floor[i] - mass,
                (similar - 2.5).clip(-2, 2),
            ]
        )
        return sigmoid(project(x, head)).ravel()

    return probability


def marginal_choices(t, rows, probability, width=12):
    """Keep the most probable histories per story, stopping each at its quota."""
    rank = t.rank7.to_numpy()
    n = t.size7.to_numpy()
    goal = t.goal7.to_numpy()
    where = np.full(len(t), -1, dtype=int)
    where[rows] = np.arange(len(rows))
    start = np.flatnonzero((rank == 0) & (n > 3))
    out = np.zeros(len(rows))
    weight = np.ones(len(start))
    past = np.zeros((len(start), 14), np.float32)
    past[:, :3] = 1
    chosen = np.full(len(start), 3)
    for step in range(3, min(int(rank.max()) + 1, 36)):
        if not len(start):
            break
        i = where[start + step]
        p = probability(i, past)
        np.add.at(out, i, p * weight)
        value = np.r_[weight * p, weight * (1 - p)]
        start = np.tile(start, 2)
        chosen = np.r_[chosen + 1, chosen]
        past = np.tile(past, (2, 1))
        if step < past.shape[1]:
            past[: len(i), step] = 1
        order = np.lexsort((-value, start))
        value, start = value[order], start[order]
        first = np.r_[True, start[1:] != start[:-1]]
        pos = np.arange(len(start))
        retained = (pos - np.maximum.accumulate(np.where(first, pos, 0))) < width
        # Include terminated paths when normalizing the retained probability.
        total = np.bincount(start, weights=value)
        norm = np.bincount(start, weights=value * retained)
        active = (
            retained
            & (value > 1e-6)
            & (n[start] > step + 1)
            & (chosen[order] < goal[start])
        )
        start = start[active]
        weight = value[active] * total[start] / norm[start]
        chosen = chosen[order[active]]
        past = past[order[active]]
    return out


def conditional_choices(t, ensemble):
    rows, prior, mask = earlier_scenes(t)
    regions = (rows, prior, mask, relation_features(t), relation_position(t))
    prob = np.zeros(len(rows))
    for parameters in ensemble:
        fn = conditional_head(t, regions, parameters)
        prob += marginal_choices(t, rows, fn)
    return prob / len(ensemble)
