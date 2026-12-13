"""Select distinct scenes using Occasions' fitted caption scores."""

# Keep each subject vocabulary together as in the training selector.
# ruff: noqa: SIM905

import re

import numpy as np

# BEGIN EMBEDDED CODE
# A cue votes once even when it appears in both the title and the gist.
# A dish described as a close view should break a tie in favor of food.
_FRAME_SUBJECTS = (
    (
        3,
        "man woman person people group portrait selfie friends guests family together crowd laughing hug toast class".split(),
    ),
    (2, "food dish plate wine cake tea beer pasta fish salad".split() + ["ice cream"]),
    (
        3,
        "sky horizon beach mountain lake landscape sunset river sea summit view panorama coast snow bridge valley".split(),
    ),
    (2, "band stage singer guitar concert microphone musician dancer encore".split()),
    (2, "run race ball swim ski climb goal bike".split()),
    (2, "ring bouquet bride groom wedding ceremony graduation altar".split()),
    (2, "sign screen receipt map menu label pass".split()),
    (2, ["bird"]),
)


def frame_subject(raw):
    visible = re.sub(r"<[^>]+>", " ", raw)
    best = 0
    subject = -1
    for j, (_, group) in enumerate(_FRAME_SUBJECTS):
        hits = sum(word in visible for word in group)
        if hits > best:
            subject, best = j, hits
    return subject


def frame_starts(data):
    """A new title repeated several times can mark a second, nearby moment."""
    boundary = data.album.ne(data.album.shift()) | data.story.ne(data.story.shift())
    change = boundary | data.title.ne(data.title.shift())
    run = change.groupby(change.cumsum()).transform("size")
    gap = data.ts.diff()
    split = change & ((gap >= 46) | ((gap >= 10) & (run >= 3)))
    return boundary | split.where(~data.temp, ~data["var"])


def select_frames(frames, size):
    """Reserve a title only after a frame passes its subject limit."""
    goal = max(1, min(15, round(size / 10)))
    selected = []
    titles = set()
    used = {}
    for score, position, title, text in frames:
        if score < -1 or len(selected) >= goal:
            break
        if title in titles:
            continue
        subject = frame_subject(text)
        cap = _FRAME_SUBJECTS[subject][0] if subject >= 0 else 2
        if used.get(subject, 0) >= cap:
            continue
        used[subject] = used.get(subject, 0) + 1
        titles.add(title)
        selected.append(position)

    for _, position, title, _ in frames:
        if len(selected) >= (size + 19) // 20:
            break
        if title not in titles:
            titles.add(title)
            selected.append(position)
    return selected


def coverage_highlights(d, ids, model):
    data = d.assign(story=np.asarray(ids))
    flags = np.full(len(d), "-", dtype=object)
    starts = frame_starts(data).to_numpy()
    weights = model["weights"].items()
    text, title = data.text.to_numpy(), data.title.to_numpy()
    valid = data.story.ne("Noise") & ~data.unique
    for rows in data.groupby(["album", "story"], sort=False).indices.values():
        if not valid.iat[rows[0]]:
            continue
        frames = []
        for i in rows:
            value = sum(weight for term, weight in weights if term in text[i])
            if not starts[i]:
                value += 0.5
            # A later frame wins a tie inside a scene. Stable sorting below
            # keeps the earlier scene first when different scenes tie.
            frame = (value, i, title[i], text[i])
            if starts[i] or not frames:
                frames.append(frame)
            elif value >= frames[-1][0]:
                frames[-1] = frame
        frames.sort(key=lambda item: -item[0])
        flags[select_frames(frames, len(rows))] = "Y"
    return flags
