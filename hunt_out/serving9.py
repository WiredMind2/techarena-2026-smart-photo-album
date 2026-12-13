"""Code for mixed albums and the rare-title selector, embedded by build9."""

import numpy as np
import pandas as pd

from hunt_out.serving7 import burst_features
from hunt_out.serving8 import context_groups as coverage_groups
from hunt_out.serving8 import highlighted as coverage_highlights
from solution_pipeline import caption_feature_text


# BEGIN EMBEDDED CODE
def mixed_sections(d):
    """Use local styles only when two distinct kinds of event have strong support."""
    n = len(d)
    if n < 60:
        return None
    block = d.ts.diff().gt(7200).cumsum()
    if block.iat[-1] < 3:
        return None
    heads = d.gist.str.contains(
        r"^(?:<[^>]+>[a-z]|The camera |A close view of |A wide view of )"
    )
    variants = d.title.str.contains(
        r"^(?:Second shot|Wider view|Close view|Tilted view|Blurred view) of "
    )

    def fraction(flag):
        return flag.groupby(block).transform("mean")

    size = block.groupby(block).transform("size")
    h = fraction(heads)
    v = np.maximum(fraction(d["var"]), fraction(variants))
    template = (size >= 15) & (h > 0.65) & (v > 0.30)
    authored = (size >= 15) & (h < 0.20) & (v < 0.15)
    if min(template.sum(), authored.sum()) < 0.07 * n:
        return None
    if min(block[template].nunique(), block[authored].nunique()) < 2:
        return None
    return ((h > 0.50) & (v > 0.16)).to_numpy()


def remove_gym_outliers(d, ids, model):
    """A small off-site insert needn't extend an otherwise single-venue workout."""
    from collections import Counter

    out = np.asarray(ids, dtype=object).copy()
    venues = d.POI.to_numpy()
    types = model["places"]
    for story, ix in d.groupby(out, sort=False).indices.items():
        if story == "Noise" or not d.temp.iat[ix[0]]:
            continue
        if types.get(d["loc"].iat[ix[0]]) != "Gym Workout":
            continue
        common, count = Counter(venues[ix]).most_common(1)[0]
        if common not in ("", "-") and count >= 8 and count >= 0.70 * len(ix):
            other = (venues[ix] != common) & ~np.isin(venues[ix], ["", "-"])
            out[ix[other]] = "Noise"
    return out


def context_groups(d, ids, model):
    mask = mixed_sections(d)
    if mask is None:
        return remove_gym_outliers(d, coverage_groups(d, ids, model), model)
    result = np.full(len(d), "Noise", dtype=object)
    for section, prefix in ((mask, "t_"), (~mask, "a_")):
        pos = np.flatnonzero(section)
        part = d.iloc[pos].reset_index(drop=True)
        current = coverage_groups(part, np.asarray(ids)[pos], model)
        for field in ("temp", "unique", "var", "loc"):
            d.iloc[pos, d.columns.get_loc(field)] = part[field].to_numpy()
        result[pos] = [prefix + str(s) if s != "Noise" else "Noise" for s in current]
    return remove_gym_outliers(d, result, model)


def rare_highlights(d, ids, model):
    flags = np.full(len(d), "-", dtype=object)
    data = d.assign(story=ids)
    if not data.story.ne("Noise").any():
        return flags
    x, scene, story, size = burst_features(data, 46)
    encoder, student = model["semantic"]
    captions = data.Caption.loc[x.index].map(caption_feature_text)
    concepts = student.predict(encoder.transform(captions))
    base = model["rare_ranker"].decision_function(x)
    score = pd.Series(
        base + (concepts - concepts.mean()) / max(float(concepts.std()), 1e-6),
        index=x.index,
    )
    score = score - 0.5 * score.groupby(story).transform("mean")
    t = pd.DataFrame({"score": score, "scene": scene, "story": story, "length": size})
    t = t.sort_values("score", ascending=False, kind="stable").drop_duplicates("scene")
    rank = t.groupby("story").cumcount()
    global_cut = t.score.nlargest(max(1, int(0.10 * len(x)))).min()
    quota = (0.10 * t.length).round().clip(1, 15)
    local_cut = t.score.where(rank < quota).groupby(t.story).transform("min")
    keep = (rank == 0) | ((rank < 15) & (t.score >= 0.4 * local_cut + 0.6 * global_cut))
    flags[t.index[keep]] = "Y"
    return flags


def highlighted(d, ids, model):
    rare = d.unique.to_numpy()
    if not rare.any():
        return coverage_highlights(d, ids, model)
    if model.get("semantic") is None:
        return coverage_highlights(d.assign(unique=False), ids, model)
    if rare.all():
        return rare_highlights(d, ids, model)
    out = np.full(len(d), "-", dtype=object)
    for section, fn in ((rare, rare_highlights), (~rare, coverage_highlights)):
        part = d.loc[section].reset_index(drop=True)
        out[section] = fn(part, np.asarray(ids)[section], model)
    return out
