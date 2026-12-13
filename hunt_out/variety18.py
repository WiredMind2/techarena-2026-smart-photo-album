"""Fit and serve a subject-diverse set of story highlights."""

import re

import numpy as np

from hunt_out.calibration17 import calibrated_weights


def refine_weights(data, weights):
    """Fit on whole stories. Score each proposal with the serving selector.

    A changed word weight can change a burst winner, its subject and the
    eligibility of every subsequent shot. Count both missed and extra picks.
    Shrink toward the pairwise fit to discourage weak corrections.
    """
    prior = calibrated_weights(weights)
    pool = StoryChoices(data, data.story)
    truth = data.key.to_numpy()[pool.rows]
    terms = set(prior) | {
        "schedule",
        "receipt",
        "graduation",
        "programme",
        "guest",
        "celebration",
        "celebrat",
        "graduate",
        "huge",
        "overexposed",
        "program",
    }
    features = {word: pool.matches(word) for word in terms}
    order = sorted(terms, key=lambda word: (-int(features[word].sum()), word))
    values = prior.copy()
    score = pool.score(values)

    def errors(proposal):
        picks = pool.choose(proposal)
        return len(picks) + total - 2 * int(truth[picks].sum())

    total = int(truth.sum())
    current = errors(score)
    for _ in range(2):
        changed = False
        for word in order:
            feature = features[word]
            if not feature.any():
                continue
            original = prior.get(word, 0)
            old = values.get(word, 0)
            candidates = {0, *range(max(-6, old - 2), min(6, old + 2) + 1)}

            proposals = []
            for weight in candidates:
                loss = (
                    current
                    if weight == old
                    else errors(score + (weight - old) * feature)
                )
                penalty = 1.3 * (
                    (weight != original)
                    + 0.12 * abs(weight - original)
                    + 0.17 * abs(weight)
                )
                proposals.append((loss + penalty, weight, loss))

            _, best, current = min(proposals)
            if best != old:
                score += (best - old) * feature
                values[word] = best
                changed = True
        if not changed:
            break
    return {k: v for k, v in values.items() if v}


# BEGIN EMBEDDED CODE
# Each distinct cue gets one vote. Ties prefer the earlier subject.
# Match the visible caption text, excluding tags like <human1>.
_SUBJECT_CUES = (
    "man woman person people group portrait selfie friends guests family together crowd laughing hug toast class",
    "sky horizon beach mountain lake landscape sunset river sea summit view panorama coast snow",
    "food dish plate wine cake tea beer pasta fish salad",
    "band stage singer guitar concert microphone musician dancer encore",
    "run race ball swim ski climb goal ride",
    "ring bouquet bride groom wedding ceremony graduation",
    "sign screen receipt map menu text label pass",
    "bird",
)


def caption_subjects(text):
    """Zero denotes a scene with no recognized subject."""
    words = [row.split() for row in _SUBJECT_CUES]
    subjects = np.zeros(len(text), dtype=int)
    for i, raw in enumerate(text):
        visible = re.sub(r"<[^>]+>", " ", raw)
        best = 0
        for j, group in enumerate(words, 1):
            hits = sum(word in visible for word in group)
            if hits > best:
                subjects[i], best = j, hits
    return subjects


def story_cumsum(values, story):
    """Cumulative count on rows grouped in story order."""
    total = np.cumsum(values)
    start = np.r_[True, story[1:] != story[:-1]]
    return total - np.maximum.accumulate(np.where(start, total - values, 0))


class StoryChoices:
    """Linear storage for all proposals, shared by fitting and inference."""

    def __init__(self, d, ids):
        data = d.assign(story=np.asarray(ids))
        sid = data.groupby(["album", "story"]).ngroup()
        same = data["var"].where(
            data.temp, data.title.eq(data.title.shift()) | data.ts.diff().lt(46)
        )
        scene = (sid.ne(sid.shift()) | ~same).cumsum()
        first = scene.ne(scene.shift())
        self.rows = np.flatnonzero(data.story.ne("Noise") & ~data.unique)
        valid = data.iloc[self.rows]
        self.story = sid.to_numpy()[self.rows]
        self.scene = scene.to_numpy()[self.rows]
        self.repeat = (~first).to_numpy()[self.rows]
        self.title = valid.groupby(["album", "story", "title"]).ngroup().to_numpy()
        size = np.bincount(self.story)
        self.goal = np.rint(size / 10).clip(1, 15).astype(int)
        self.floor = np.ceil(size / 20).astype(int)
        self.text = valid.text.to_numpy()
        self.subject = caption_subjects(self.text)

    def matches(self, term):
        return np.fromiter((term in text for text in self.text), dtype=np.int16)

    def score(self, weights):
        score = np.zeros(len(self.rows), dtype=np.int32)
        for term, weight in weights.items():
            score += weight * self.matches(term)
        return score

    def ranked(self, score):
        # Repeated frames earn half a point. Within a scene a later frame
        # wins a tie. Between scenes an earlier frame wins a tie.
        n = len(self.rows)
        value = 2 * score.astype(np.int64) + self.repeat
        empty = np.iinfo(np.int64).min
        winners = np.full(self.scene.max() + 1, empty, dtype=np.int64)
        np.maximum.at(winners, self.scene, value * n + np.arange(n))
        rows = winners[winners != empty] % n
        rows = rows[np.lexsort((rows, -value[rows], self.story[rows]))]
        titles = self.title[rows]
        first = np.full(self.title.max() + 1, len(rows))
        position = np.arange(len(rows))
        np.minimum.at(first, titles, position)
        return rows[first[titles] == position]

    def choose(self, score):
        if not len(self.rows):
            return self.rows
        rows = self.ranked(score)
        story = self.story[rows]
        subject = self.subject[rows]
        # Allow three people or scenery shots and two of each other subject.
        eligible = score[rows] >= -1
        for k in range(len(_SUBJECT_CUES) + 1):
            match = subject == k
            if not match.any():
                continue
            subset = story[match]
            index = np.arange(len(subset))
            start = np.r_[True, subset[1:] != subset[:-1]]
            occurrence = index - np.maximum.accumulate(np.where(start, index, 0))
            eligible[match] &= occurrence < (3 if k in (1, 2) else 2)
        keep = eligible & (story_cumsum(eligible, story) <= self.goal[story])
        count = np.bincount(story[keep], minlength=len(self.goal))
        missing = self.floor[story] - count[story]
        keep |= ~keep & (story_cumsum(~keep, story) <= missing)
        return rows[keep]


def coverage_highlights(d, ids, model):
    pool = StoryChoices(d, ids)
    keep = pool.choose(pool.score(model["weights"]))
    flags = np.full(len(d), "-", dtype=object)
    flags[pool.rows[keep]] = "Y"
    return flags
