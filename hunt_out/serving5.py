"""Integer selector plus a learned layer for the long tail of big stories.

Training (train_layer.py) and serving call the same candidate builder, so features match by construction.
Version 5 = version 4 plus a burst rule for unique-title albums (first shot and people preferred).
Embedded verbatim into the candidate by build6.py.
"""
import re

import numpy as np


def scene_candidates4(titles, gists, seconds, story_ids, counts, model, row_types):
    """Rank one representative per scene and title in every story; return rows, ranks and features."""
    weights = model["weights"]
    suffixes = model["suffixes"]
    gap = model["gap"]
    bonus = model["bonus"]
    terms = model["terms"]
    n = len(titles)
    seconds = np.asarray(seconds, dtype=float)
    is_variant = [g.rsplit(", ", 1)[-1] in suffixes for g in gists]
    templated = sum(is_variant) > .1 * n
    unique = (not templated) and n > 0 and len(set(titles)) / n > .6
    dt = np.r_[9999., np.diff(seconds)]
    ndt = np.r_[np.diff(seconds), 9999.]
    scene = np.zeros(n, dtype=np.int64)
    later = np.zeros(n, dtype=bool)
    current = -1
    for i in range(n):
        if i == 0 or story_ids[i] != story_ids[i - 1]:
            same = False
        elif templated:
            same = is_variant[i]
        else:
            same = titles[i] == titles[i - 1] or bool(dt[i] < gap)
        if same:
            later[i] = True
        else:
            current += 1
        scene[i] = current
    texts = [(titles[i] + " " + gists[i]).lower() for i in range(n)]
    score = np.array([sum(w for term, w in weights if term in texts[i]) for i in range(n)]) + bonus * later
    tags = []
    for g in gists:
        m = re.search(r"<(\w+?)\d+>", g)
        tags.append(m.group(1) if m else "-")
    sizes = np.bincount(scene, minlength=current + 1) if n else np.zeros(0, int)
    starts = np.zeros(len(sizes), dtype=np.int64)
    if len(sizes):
        starts[1:] = np.cumsum(sizes)[:-1]
    members = {}
    for i, sid in enumerate(story_ids):
        if sid != "Noise":
            members.setdefault(sid, []).append(i)
    rows, feats, ranks, goals = [], [], [], []
    for sid, ids in members.items():
        best = {}
        for i in sorted(ids, key=lambda j: (-score[j], -j)):  # inside a scene the latest shot wins ties
            best.setdefault(scene[i], i)
        chosen, used = [], set()
        for i in sorted(best.values(), key=lambda j: (-score[j], j)):
            if titles[i] in used:
                continue
            used.add(titles[i])
            chosen.append(i)
        goal = counts.get(sid, 1)
        first = ids[0]
        ts_story = seconds[ids]
        span = np.nanmax(ts_story) - np.nanmin(ts_story) if np.isfinite(ts_story).any() else np.nan
        tmin = np.nanmin(ts_story) if np.isfinite(ts_story).any() else np.nan
        top = [score[i] for i in chosen[:3]] + [np.nan] * 3
        tag_seen = {}
        tag_freq = {}
        for i in chosen:
            tag_freq[tags[i]] = tag_freq.get(tags[i], 0) + 1
        avail = len(chosen)
        nscenes = len(best)
        for r, i in enumerate(chosen):
            s = scene[i]
            lo, ln = starts[s], sizes[s]
            sc = slice(lo, lo + ln)
            off = i - lo
            seen = tag_seen.get(tags[i], 0)
            tag_seen[tags[i]] = seen + 1
            f = [r, goal, avail, r - goal, r / avail, avail - goal, score[i],
                 abs(score[i] - top[0]), abs(score[i] - top[1]), abs(score[i] - top[2]),
                 len(ids), i - first, (i - first) / len(ids), ln, off, ln - off - 1, nscenes,
                 dt[i], ndt[i], score[sc].max(), score[sc].min(), score[sc].mean(),
                 dt[lo], ndt[lo + ln - 1], seconds[i] - seconds[lo], seconds[i] - tmin, span,
                 len(titles[i]), len(gists[i]), seen, tag_freq[tags[i]], float(templated)]
            f += [float(t in texts[i]) for t in terms]
            f += [model["types"].get(str(row_types[i]), np.nan), model["tags"].get(tags[i], np.nan)]
            rows.append(i)
            ranks.append(r)
            goals.append(goal)
            feats.append(f)
    X = np.asarray(feats, dtype=float).reshape(len(rows), -1)
    return np.asarray(rows, dtype=np.int64), np.asarray(ranks), np.asarray(goals), X, unique, score


def unique_keys(titles, gists, seconds, story_ids, counts, model):
    """Unique-title albums: time bursts as scenes, first shot and people preferred, integer cues, quota."""
    weights = model["weights"]
    gap, person_bonus, first_bonus = model["u_gap"], model["u_person"], model["u_first"]
    n = len(titles)
    seconds = np.asarray(seconds, dtype=float)
    dt = np.r_[9999., np.diff(seconds)]
    scene = np.zeros(n, dtype=np.int64)
    first = np.zeros(n, dtype=bool)
    current = -1
    for i in range(n):
        if i == 0 or story_ids[i] != story_ids[i - 1]:
            same = False
        else:
            same = titles[i] == titles[i - 1] or bool(dt[i] < gap)
        if not same:
            current += 1
            first[i] = True
        scene[i] = current
    score = np.zeros(n)
    for i in range(n):
        text = (titles[i] + " " + gists[i]).lower()
        m = re.search(r"<(\w+?)\d+>", gists[i])
        tag = m.group(1) if m else "-"
        score[i] = (sum(w for term, w in weights if term in text)
                    + person_bonus * (tag in ("Human", "Humans")) + first_bonus * first[i])
    members = {}
    for i, sid in enumerate(story_ids):
        if sid != "Noise":
            members.setdefault(sid, []).append(i)
    flags = np.full(n, "-", dtype=object)
    for sid, ids in members.items():
        best = {}
        for i in sorted(ids, key=lambda j: (-score[j], j)):  # earliest shot wins ties inside a burst
            best.setdefault(scene[i], i)
        used = set()
        taken = 0
        for i in sorted(best.values(), key=lambda j: (-score[j], j)):
            if taken >= counts.get(sid, 1):
                break
            if titles[i] in used:
                continue
            used.add(titles[i])
            flags[i] = "Y"
            taken += 1
    return flags


def scene_keys_rerank(titles, gists, seconds, story_ids, counts, model, row_types):
    """Non-unique albums: order candidates by the re-ranker; quota for small stories,
    top 3 plus confident extras for big ones. Unique-title albums use their own burst rule."""
    rows, ranks, goals, X, unique, score = scene_candidates4(
        titles, gists, seconds, story_ids, counts, model, row_types)
    if unique and model.get("u_gap") is not None:
        return unique_keys(titles, gists, seconds, story_ids, counts, model), score
    keep = ranks < goals
    ranker = model.get("layer")
    if ranker is not None and not unique and len(rows):
        proba = ranker.predict_proba(X)[:, 1]
        sids = [story_ids[i] for i in rows]
        order = {}
        for j in sorted(range(len(rows)), key=lambda j: (-proba[j], ranks[j])):
            order.setdefault(sids[j], []).append(j)
        keep = np.zeros(len(rows), dtype=bool)
        for sid, js in order.items():
            for q, j in enumerate(js):
                if goals[j] >= model["min_goal"]:
                    keep[j] = q < model["top"] or proba[j] > model["threshold"]
                else:
                    keep[j] = q < goals[j]
    flags = np.full(len(titles), "-", dtype=object)
    flags[rows[keep]] = "Y"
    return flags, score
