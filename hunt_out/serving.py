"""The scene selector is also embedded in the isolated candidate by build.py."""
import re
import numpy as np


def scene_keys(titles, gists, story_ids, counts, model):
    """Score each row once, then select a representative per scene and title."""
    word_weights, lengths, phrase_weights, coefficients, suffixes = model
    n = len(titles)
    is_variant = [s.rsplit(", ", 1)[-1] in suffixes for s in gists]
    templated = sum(is_variant) > .1 * n
    members = {}
    scenes = np.zeros(n, dtype=np.int64)
    scene = -1
    for i, sid in enumerate(story_ids):
        same = is_variant[i] if templated else i > 0 and titles[i] == titles[i - 1]
        if i == 0 or not same or sid != story_ids[i - 1]:
            scene += 1
        scenes[i] = scene
        if sid != "Noise":
            members.setdefault(sid, []).append(i)
    sizes = np.bincount(scenes)
    starts = sizes.cumsum() - sizes
    score = np.zeros(n)
    flags = np.full(n, "-", dtype=object)
    for sid, ids in members.items():
        for rank, i in enumerate(ids):
            text = re.sub(r"</?\w+>", " ", titles[i] + " " + gists[i]).lower()
            tokens = re.findall(r"(?u)\b\w\w+\b", text)
            hits = set()
            for word in set(tokens):
                for width in lengths:
                    if width > len(word):
                        break
                    for j in range(len(word) - width + 1):
                        term = word[j:j + width]
                        if term in word_weights:
                            hits.add(term)
            pairs = {a + " " + b for a, b in zip(tokens, tokens[1:])}
            lexical = sum(word_weights[t] for t in sorted(hits))
            lexical += sum(phrase_weights.get(t, 0.) for t in sorted(pairs))
            length = sizes[scenes[i]]
            offset = i - starts[scenes[i]]
            remaining = length - offset - 1
            positions = [offset / 5, offset / length, offset == 0, remaining == 0,
                         np.log1p(remaining), np.log1p(length), rank / len(ids),
                         rank == 0, rank == len(ids) - 1]
            score[i] = lexical + np.dot(positions, coefficients)
        used_scenes, used_titles = set(), set()
        for i in sorted(ids, key=lambda j: -score[j]):
            if len(used_titles) == counts[sid]:
                break
            if scenes[i] in used_scenes:
                continue
            used_scenes.add(scenes[i])
            if titles[i] not in used_titles:
                flags[i] = "Y"
                used_titles.add(titles[i])
    return flags, score
