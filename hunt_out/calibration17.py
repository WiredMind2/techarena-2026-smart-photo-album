"""Calibrate the ranking of scene candidates after the neural models are fit."""

from collections import Counter

import numpy as np

from hunt_out.serving7 import scene_pool


def calibrate(model, data, terms):
    """Use generic event and incidental-object cues, never album identifiers."""
    pool = scene_pool(data, model["weights"])
    model["repeat_limits"] = learn_limits(pool[pool.goal7 > 3], terms)
    # The score sums substring matches. For example, "programme" can also
    # match "program", and plural nouns can activate a singular cue.
    model["weights"] = calibrated_weights(model["weights"])
    return model


def calibrated_weights(weights):
    """Shared starting point for the Balance and Variety selectors."""
    return {
        **weights,
        "guests": 3,
        "ceremony": 4,
        "photos": 0,
        "crowds": 0,
        "programme": -1,
        "receipt": -2,
        "cup": -1,
    }


def learn_limits(t, terms):
    """Look for repeated cues with evidence on both sides of a sharp cutoff."""
    seen, chosen = Counter(), Counter()
    for row in t.itertuples():
        if row.rank7 == 0:
            past = Counter()
            total = 0
        if total >= row.goal7 or row.score7 < -0.5:
            continue
        for term in terms:
            if term not in row.text:
                continue
            count = past[term]
            seen[term, count] += 1
            if row.key:
                chosen[term, count] += 1
                past[term] += 1
        total += int(row.key)
    return {
        term: count
        for (term, count), n in seen.items()
        if count in (2, 3)
        and n >= 5
        and chosen[term, count] == 0
        and chosen[term, count - 1] >= 3
        and 2 * chosen[term, count - 1] > seen[term, count - 1]
    }


# BEGIN EMBEDDED CODE
def diversify_repeats(t, prob, keep, limits):
    """Promote the strongest alternative while preserving each story's count."""
    if not limits:
        return keep
    drop = np.zeros(len(t), dtype=bool)
    story = t.id7.to_numpy()
    scores = np.asarray(prob)
    for i, text in enumerate(t.text):
        if not i or story[i] != story[i - 1]:
            seen = dict.fromkeys(limits, 0)
        cues = [term for term in limits if term in text]
        if any(seen[term] >= limits[term] for term in cues):
            drop[i] = True
        elif scores[i] >= 0.5:
            for term in cues:
                seen[term] += 1
    if not drop.any():
        return keep
    # In a story with too few alternatives, retain the original picks.
    count = keep.groupby(story).transform("sum")
    available = (~keep & ~drop).groupby(story).transform("sum")
    excess = (keep & drop).groupby(story).transform("sum")
    rank = t.rank7.astype(float).copy()
    rank[:] = np.where(drop, -np.inf, scores)
    proposed = rank.groupby(story).rank(method="first", ascending=False) <= count
    return keep.where((excess == 0) | (excess > available), proposed)
