"""Style inference for short sessions and conservative rejection of isolated inserts."""

import numpy as np


def session_support(data):
    """Learn location labels and recurring evidence using only the supplied fold."""
    positive = data[data.temp & data.story.ne("Noise")]
    noise = data[data.story.eq("Noise")]

    def pairs(rows, column, minimum):
        n = rows.groupby([column, "Labels"]).album.nunique()
        return sorted(n.index[n >= minimum].tolist())

    return (
        pairs(positive, "loc", 1),
        pairs(positive, "title", 3),
        pairs(noise, "loc", 3),
    )


# BEGIN EMBEDDED CODE
def session_styles(times, size, heads, variants):
    """Only called after both styles have been observed in multiple long sessions."""
    # Short workouts can have just one explicit camera variant. Very small
    # fragments have little evidence, so inherit the nearer session's style.
    short_template = (size < 15) & (heads > 0.80) & (variants > 0)
    mask = ((heads > 0.50) & (variants > 0.16)) | short_template
    reliable = np.flatnonzero(size >= 6)
    result = np.asarray(mask, dtype=bool).copy()
    if not len(reliable):
        return result
    small = np.flatnonzero(size < 6)
    right = np.searchsorted(reliable, small)
    before = reliable[np.maximum(right - 1, 0)]
    after = reliable[np.minimum(right, len(reliable) - 1)]
    t = np.asarray(times)
    nearer = np.where(t[small] - t[before] <= t[after] - t[small], before, after)
    result[small] = result[nearer]
    return result


def filter_inserts(d, ids, model):
    """Reject unsupported singletons only with affirmative evidence elsewhere."""
    from collections import Counter

    support = model.get("session_support")
    if support is None or not d.temp.any():
        return ids
    known, recurring, unrelated = map(set, support)
    out = np.asarray(ids, dtype=object).copy()
    variants = d["var"].to_numpy()
    places = d["loc"].to_numpy()
    labels = d.Labels.to_numpy()
    titles = d.title.to_numpy()
    for sid, ix in d.groupby(out, sort=False).indices.items():
        if sid == "Noise" or len(ix) < 7 or not d.temp.iat[ix[0]]:
            continue
        counts = Counter(titles[ix])
        drop = []
        for i in ix:
            if variants[i] or counts[titles[i]] > 1:
                continue
            if i + 1 < len(out) and out[i + 1] == sid and variants[i + 1]:
                continue
            pair = (places[i], labels[i])
            if places[i] not in model["places"] or pair in known:
                continue
            if pair in unrelated or (titles[i], labels[i]) in recurring:
                drop.append(i)
        if len(drop) == 1:
            out[drop[0]] = "Noise"
    return out
