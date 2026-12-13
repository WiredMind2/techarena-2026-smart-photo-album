"""Integer-weight scene selector. Embedded verbatim into the candidate by build2.py."""
import numpy as np


def scene_keys_int(titles, gists, seconds, story_ids, counts, model):
    """Integer caption cues and a later-shot bonus; latest shot wins inside a scene, earliest scene across."""
    weights = model["weights"]
    suffixes = model["suffixes"]
    gap = model["gap"]
    bonus = model["bonus"]
    n = len(titles)
    is_variant = [g.rsplit(", ", 1)[-1] in suffixes for g in gists]
    templated = sum(is_variant) > .1 * n
    scene = np.zeros(n, dtype=np.int64)
    later = np.zeros(n, dtype=bool)
    current = -1
    for i in range(n):
        if i == 0 or story_ids[i] != story_ids[i - 1]:
            same = False
        elif templated:
            same = is_variant[i]
        else:
            dt = seconds[i] - seconds[i - 1]
            same = titles[i] == titles[i - 1] or bool(dt < gap)
        if same:
            later[i] = True
        else:
            current += 1
        scene[i] = current
    score = np.zeros(n)
    for i in range(n):
        text = (titles[i] + " " + gists[i]).lower()
        score[i] = sum(w for term, w in weights if term in text) + bonus * later[i]
    members = {}
    for i, sid in enumerate(story_ids):
        if sid != "Noise":
            members.setdefault(sid, []).append(i)
    flags = np.full(n, "-", dtype=object)
    for sid, ids in members.items():
        best = {}
        for i in sorted(ids, key=lambda j: (-score[j], -j)):  # inside a scene the latest shot wins ties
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
    return flags, score
