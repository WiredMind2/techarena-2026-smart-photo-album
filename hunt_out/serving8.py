"""Album-style routing and marginal highlight probabilities. Embedded by build8.py."""

import re

import numpy as np

from hunt_out.serving7 import highlighted as basic_highlights
from hunt_out.serving7 import (
    scene_features,
    scene_pool,
)


# BEGIN EMBEDDED CODE
def context_groups(d, ids, model):
    """Resolve style once, before grouping and selection, on this album only."""
    from collections import Counter, defaultdict

    n = len(ids)
    secs = d.ts.to_numpy()
    if n < 8 or not np.isfinite(secs).all():
        return ids
    titles = d.title.tolist()
    gists = d.gist.tolist()
    locations = d["loc"].tolist()
    pois = d.POI.tolist()
    cats = d.POI_cat.tolist()
    place_types = model["places"]
    core = np.asarray(ids) != "Noise"
    explicit = d.title.str.contains(
        r"^(?:Second shot|Wider view|Close view|Tilted view|Blurred view) of "
    )
    # Learn additional common camera suffixes from explicitly marked variants.
    if explicit.mean() > 0.12:
        endings = d.gist.str.rsplit(", ", n=1).str[-1]
        seen = endings[explicit & d.gist.str.contains(", ", regex=False)].value_counts()
        extra = set(seen.index[seen >= 3])
        if extra:
            d["var"] = d["var"] | endings.isin(extra)
    variant = d["var"].tolist()
    variant_rate = (
        d.loc[core, "var"].mean() if core.sum() >= n * 0.35 else sum(variant) / n
    )
    templated = variant_rate > 0.2 or (
        explicit.mean() > 0.17 and sum(x in place_types for x in locations) > 0.65 * n
    )
    # A differently worded shot within seconds is stronger evidence than title counts alone.
    close = np.diff(secs) < 46
    changes = np.asarray(titles)[1:] != np.asarray(titles)[:-1]
    mobile = changes[close].mean() if close.sum() >= 0.2 * n else len(set(titles)) / n
    unique = not templated and (
        mobile > 0.45
        if sum(variant) < 0.01 * n
        else mobile > 0.82 and len(set(titles)) > 0.80 * n
    )
    d["temp"] = templated
    d["unique"] = unique
    groups = []
    if templated:
        # Rare venue names should not delete a whole well-supported event.
        locations = list(locations)
        count = Counter(locations)
        clean = Counter(l for i, l in enumerate(locations) if ids[i] != "Noise")
        place_types = {
            **place_types,
            **{
                l: ""
                for l, c in clean.items()
                if l and l not in place_types and c >= 8 and c / count[l] >= 0.7
            },
        }
        if "" in count:
            known = defaultdict(Counter)
            for i, loc in enumerate(locations):
                if loc in place_types:
                    known[ids[i]][loc] += 1
            for i, loc in enumerate(locations):
                if loc or ids[i] == "Noise" or not known[ids[i]]:
                    continue
                pick, n0 = known[ids[i]].most_common(1)[0]
                if n0 >= 3 and n0 >= 0.72 * sum(known[ids[i]].values()):
                    locations[i] = pick
            d["loc"] = locations
        if sum(x in place_types for x in locations) < 0.75 * n:
            return ids
        by_place = {}
        for i, loc in enumerate(locations):
            if loc not in place_types:
                continue
            if loc in by_place:
                last = by_place[loc][-1]
                limit = 3600 if ids[i] != "Noise" and ids[i] == ids[last] else 2100
            if loc not in by_place or secs[i] - secs[last] > limit:
                by_place[loc] = []
                groups.append(by_place[loc])
            by_place[loc].append(i)
        kept = []
        for b in groups:
            if len(b) < 6:
                continue
            scenes = []
            for j in b:
                if not scenes or not variant[j] or j != scenes[-1][-1] + 1:
                    scenes.append([])
                scenes[-1].append(j)
            # Two-shot inserts in long runs behave differently from short gym sets.
            kind = place_types[locations[b[0]]]

            def keep(scene, kind=kind, block=b):
                if len(scene) > 2:
                    return True
                if (
                    kind
                    in {"Exhibition / Museum Visit", "Mountain Hiking", "Beach Outing"}
                    and len(block) >= 24
                ):
                    return len(scene) == 1 and "lies flat" in gists[scene[0]]
                if kind in {"Gym Workout", "Yoga / Meditation"}:
                    return True
                return any(ids[k] != "Noise" for k in scene)

            sub = [j for scene in scenes if keep(scene) for j in scene]
            kept.append(sub if len(sub) >= 7 else b)
        groups = kept
    else:
        food = {
            "RESTAURANT",
            "BAR",
            "CAFE",
            "PUB",
            "FOOD_HALL",
            "BISTRO",
            "PIZZERIA",
            "TAVERN",
            "BAKERY",
        }
        typical = [
            bool(
                re.match(r"^<[^>]+>[a-z]", v)
                or v.startswith(("A close view of ", "A wide view of ", "The camera "))
            )
            for v in gists
        ]
        rare = sum(t and o != "Noise" for t, o in zip(typical, ids)) < n * 0.025
        blocks = []
        for i in range(n):
            if ids[i] == "Noise":
                continue
            if not unique and (variant[i] or (rare and typical[i])):
                continue
            cutoff = 3900 if unique else 1650
            if blocks:
                last = blocks[-1][-1]
                if ids[last] == ids[i] and pois[last] == pois[i]:
                    cutoff = max(cutoff, 2500)
                if (
                    unique
                    and cats[last] == cats[i]
                    and pois[last] == pois[i]
                    and pois[i] not in {"", "-"}
                ):
                    cutoff = 7200
                if cats[last] in ("CAMPSITE", "CAMP_SITE") and pois[last] == pois[i]:
                    cutoff = 3900
            if not blocks or secs[i] - secs[last] > cutoff:
                blocks.append([])
            blocks[-1].append(i)
        for block in blocks:
            if len(block) < 6:
                continue
            eat = [j for j in block if cats[j] in food]
            rest = [j for j in block if cats[j] not in food]
            if (
                min(len(eat), len(rest)) >= 9
                and len(rest) >= 14
                and len(eat) <= 60
                and not any(cats[j] == "RESIDENTIAL" for j in rest)
            ):
                groups.extend([eat, rest])
            else:
                splits = [
                    j
                    for j in range(8, len(block) - 7)
                    if (
                        (
                            secs[block[j]] - secs[block[j - 1]]
                            >= (1800 if unique else 1250)
                            and cats[block[j]]
                            in ("BEACH", "SQUARE", "ISLAND", "MOUNTAIN_HUT")
                        )
                        or (
                            secs[block[j]] - secs[block[j - 1]] >= 900
                            and pois[block[j]] != pois[block[j - 1]]
                            and (
                                cats[block[j - 1]] in {"MUSEUM", "CHURCH", "UNIVERSITY"}
                                or "POOL" in cats[block[j]]
                            )
                        )
                    )
                ]
                if splits:
                    k = max(splits, key=lambda j: secs[block[j]] - secs[block[j - 1]])
                    groups.extend([block[:k], block[k:]])
                else:
                    groups.append(block)
    result = np.full(n, "Noise", dtype=object)
    for i, b in enumerate(sorted(groups, key=lambda g: g[0])):
        result[b] = "activity_" + str(i + 1)
    return result if groups else ids


def roles8(t):
    """Count matching subjects among earlier, leading and competing scenes.

    The first 69 columns are binary cues (36 caption, 12 title) and 21
    assignments with different priority orders for overlapping subjects.
    Compare at most twelve leading entries, even on unusually long stories.
    """
    ctl = [
        "human",
        "human|portrait|selfie|person",
        "man|crowd|guest|group|people",
        "man|crowd|guest|group|people|person|child|family|hug|smile|portrait|selfie|friend|girl|boy",
        "man|person|people|family|friend|crowd|group|child|guest|boy|girl|mother|bride|groom",
        "man|crowd|guest|people",
        "man|guest|crowd|people|group|smile|hug|person|portrait",
        "man|crowd|people|group|portrait|smile|hug|person|family|guest|selfie|friend|girl|boy|child|together",
        "group|together|family|friends|crowd|people|guest|humans|gather|team|audience",
        "portrait|smile|smiling|selfie|laugh|hug|friends|together|pose|group",
        "selfie|portrait|looking at|smil|laugh|face|girl|boy|woman|human1",
        "sky|landscape|panorama|horizon|beach|sea|mountain|peak|shore|lake|trail|summit|forest",
        "view|scenery|landscape|mountain|sunset|panorama|sky|architecture|beach|sea|trail",
        "scenery|landscape|panorama|sky|sea|summit|architecture|mountain|horizon",
        "food|order|glass|plate|drink|meal|bread|wine|beer|bar |tea|cafe|coffee|dinner|restaurant|dish|pizza|cake|lunch|breakfast|dessert",
        "food|glass|order|plate|dish|eat|drink|meal|wine|beer|coffee|tea|table|restaurant|lunch|cake",
        "food|plate|order|glass|drink|meal|bread|wine|coffee|lunch|dinner|dish|pizza",
        "document|ticket|sign|label|map|menu|screen|paper|list|bill|order|receipt|poster",
        "sign|ticket|map|screen|menu|label|bill|receipt",
        "running|run|cycle|walk|swim|ride|ski|jump|play|danc|game|kick|race|athlet|player|sport|ball|run|team|bike",
        "stage|band|singer|concert|music|dancer|performance|perform|guitar|dance",
        "wedding|festival|medal|diploma|cake|ring|bouquet|ceremony|toast|graduate|award|birthday|candles|trophy|bride|groom",
        "animal|cat |dog|bird|pet |plant|flower",
        "goods|bag|clothes|shoe|vehicle|appliance|tool|accessory",
        "group|people|selfie|smile|hug|family|guest|portrait|person|man|crowd|play|class|festival",
        "food|document|scenery|architecture|artwork|goods",
        "view|portrait|landscape",
        "hug|smil|portrait|selfie|person|crowd|guest|people|family|friend|girl|boy|child|man",
        "drink|food|glass|meal|table|plate|order|wine|beer|dish|cup|tea|dinner|bottle|restaurant",
        "table|wall|sky|sea|scenery|architecture|floor|road|view|summit|outdoor",
        "tilted|blurr|thumb|out of focus|hand covers|grainy|eyes closed|empty",
        "food|order|drink|plate|glass|meal|sandwich|table|dinner|lunch|breakfast|tea|coffee|bread|wine|beer|restaurant",
        "smile|portrait|selfie|person|hug",
        "class|festival|playlist|order|pass|park |map|party|game|ride",
        "band|stage|panorama|sky|mountain|landscape",
        "people|man|guest|crowd|group|selfie|together|portrait|hug|family|friends|child|boy|girl|couple|smil|pose|person|bride|groom|laugh|player|audience",
    ]
    A = np.column_stack([t.text.str.contains(k) for k in ctl])
    B = np.column_stack(
        [
            t.title.str.lower().str.contains(ctl[j])
            for j in [1, 2, 3, 4, 8, 11, 14, 17, 19, 20, 21, 26]
        ]
    )

    def role(a):
        return np.select([A[:, i] for i in a], np.arange(1, len(a) + 1), default=0)

    M = np.column_stack(
        [
            role(a)
            for a in [
                (2, 16),
                (2, 14, 11),
                (4, 11, 14, 17),
                (3, 16, 20, 19, 22),
                (11, 2, 16),
                (16, 2, 11),
                (20, 19, 6, 15, 13),
                (9, 8, 0, 14, 13, 17),
                (11, 14, 2, 19, 20),
                (12, 3, 16),
                (20, 4, 16, 22),
                (19, 20, 3, 12, 16),
                (8, 0, 14, 11, 17),
                (14, 3, 17, 11),
                (4, 16, 12, 17),
                (3, 11, 16),
                (2, 20, 16),
                (11, 27, 16),
                (0, 16, 20, 19),
                (13, 4, 15),
                (11, 6, 18, 16),
            ]
        ]
    )
    M = np.column_stack([A, B, M])
    r = t.rank7.to_numpy()
    n = t.size7.to_numpy()
    lo = np.arange(len(t)) - r
    same = np.zeros_like(M, dtype=np.int16)
    width = min(12, int(r.max()))
    parts = []
    for j in range(1, width + 1):
        mask = (M == M[lo + np.minimum(r, j - 1)]) & (r >= j)[:, None]
        same += mask
        if j == 3:
            parts.append(same.copy())
    if width < 3:
        parts.append(same.copy())
    total = np.zeros_like(M, dtype=np.int16)
    for j in range(12):
        total += (M == M[lo + np.minimum(n - 1, j)]) & (n > j)[:, None]
    cnt = parts[0]
    core = [
        0,
        1,
        2,
        3,
        4,
        5,
        6,
        8,
        9,
        10,
        11,
        12,
        13,
        14,
        15,
        16,
        17,
        18,
        19,
        20,
        21,
        24,
        27,
        28,
        31,
        32,
        35,
        48,
        49,
        50,
        51,
        52,
        53,
        54,
        55,
        59,
        60,
    ]
    table = []
    for j in [0, 2, 3, 5, 6, 8, 24, 27, 35]:
        x = A[:, j].astype(int)
        prev = x.cumsum() - x
        before = prev - prev[lo]
        sc = np.minimum(3, before) + np.minimum(3, r - before)
        rem = t.goal7.to_numpy() - sc
        table.extend(
            [
                before,
                r - before,
                sc,
                rem,
                np.minimum(x * before + (1 - x) * (r - before), 3),
                np.minimum(3, total[:, j]) + np.minimum(3, n - total[:, j]),
            ]
        )
    return [np.c_[A, B, M[:, 48:], same, cnt, total[:, core]], np.column_stack(table)]


def history_features(t, A, M):
    """Build features of a proposed next choice, conditional on a particular selection history."""
    r = t.rank7.to_numpy()
    begin = np.arange(len(r)) - r
    K = t.goal7.to_numpy()
    floor = np.ceil(t.length.to_numpy() / 20)
    score = t.score7.to_numpy()
    C = np.column_stack([M[0][:, :69], A[:, 18 : 18 + 62]])

    def history(ii, past):
        agg = np.zeros((len(ii), C.shape[1]), np.int16)
        skip = np.zeros_like(agg)
        n = np.zeros(len(ii))
        last = np.zeros(len(ii))
        lastr = np.zeros(len(ii))
        for j in range(past.shape[1]):
            prev = begin[ii] + j
            valid = j < r[ii]
            if not valid.any():
                break
            z = C[np.minimum(ii, prev)]
            a = valid & past[:, j]
            n += a
            last = np.where(a, score[np.minimum(ii, prev)], last)
            lastr = np.where(a, j, lastr)
            agg += (C[ii] == z) & a[:, None]
            skip += (C[ii] == z) & (valid & ~past[:, j])[:, None]
        mask = [
            0,
            1,
            2,
            3,
            5,
            6,
            8,
            9,
            11,
            12,
            14,
            15,
            16,
            17,
            19,
            20,
            21,
            24,
            27,
            35,
            48,
            49,
            50,
            51,
            52,
            53,
            55,
            57,
            59,
            60,
        ]
        p = agg[:, mask]
        ok = np.minimum(3, p) + np.minimum(3, n[:, None] - p)
        diff = K[ii] - n
        return np.c_[
            agg,
            skip[:, mask],
            n[:, None] - p,
            ok,
            diff,
            n,
            r[ii] - n,
            last - score[ii],
            r[ii] - lastr,
            r[ii] - K[ii],
            floor[ii] - n,
        ]

    def feat(ii, past):
        return np.c_[A[ii], M[0][ii, :69], history(ii, past)]

    return feat


def sequence_probabilities(t, A, M, h, width=24):
    """Estimate inclusion probabilities by keeping several possible histories per story.

    Keep the history width and depth bounded even on one very large event.
    Histories that reach their quota no longer contribute to subsequent choices.
    """
    feat = history_features(t, A, M)
    r = t.rank7.to_numpy()
    K = t.goal7.to_numpy()
    sizes = t.size7.to_numpy()
    start = np.flatnonzero(r == 0)
    active = start[sizes[start] > 3]
    out = (r < 3).astype(float)
    wt = np.ones(len(active))
    high = min(36, int(r.max()) + 1)
    past = np.zeros((len(active), high), bool)
    past[:, :3] = True
    for j in range(3, high):
        if not len(active):
            break
        ii = active + j
        pp = h.predict_proba(feat(ii, past[:, :j]))[:, 1]
        out += np.bincount(ii, weights=pp * wt, minlength=len(out))
        if j + 1 == high:
            break
        more = sizes[ii] > j + 1
        p = np.r_[pp, 1.0 - pp] * np.tile(wt, 2)
        active = np.tile(active, 2)
        past = np.tile(past, (2, 1))
        past[: len(pp), j] = True
        # Keep finished hypotheses in the beam as well, so their mass isn't recycled.
        done = past.sum(1) >= K[active]
        order = np.lexsort((-p, active))
        active = active[order]
        past = past[order]
        p = p[order]
        first = np.r_[True, active[1:] != active[:-1]]
        pos = np.arange(len(active))
        rank = pos - np.maximum.accumulate(np.where(first, pos, 0))
        ok = rank < width
        total = np.bincount(active, weights=p * ok, minlength=len(out))
        keep = ok & np.tile(more, 2)[order] & (p > 1e-7) & ~done[order]
        raw = np.bincount(active, weights=p, minlength=len(out))
        active = active[keep]
        past = past[keep]
        wt = p[keep] * raw[active] / total[active]
    return out


def highlighted(d, ids, model):
    if d.unique.all() or not np.any(np.asarray(ids) != "Noise"):
        return basic_highlights(d, ids, model)
    t = scene_pool(d.assign(story=ids), model["weights"])
    flags = np.full(len(d), "-", dtype=object)
    basic = t.rank7 < np.minimum(t.goal7, 3)
    flags[t.index[basic]] = "Y"
    t = t[t.goal7 > 3]
    if t.empty or not t.rank7.ge(3).any():
        return flags
    A = scene_features(t)
    M = roles8(t)
    later = t.rank7.ge(3).to_numpy()
    prob = sequence_probabilities(t, A, M, model["sequence"])
    for key, x in (
        ("layer", A),
        ("roles", np.column_stack([M[0], A[:, :18]])),
        ("joined", np.column_stack([A, *M, A[:, :18]])),
    ):
        prob[later] += model[key].predict_proba(x[later])[:, 1]
    prob[later] *= 0.25
    scores = t.rank7.copy().astype(float)
    scores[:] = prob
    order = scores.groupby(t.id7).rank(ascending=False, method="first")
    keep = ((scores >= 0.42) | (order <= np.ceil(t.length / 20))) & (order <= 15)
    flags[t.index[keep]] = "Y"
    return flags
