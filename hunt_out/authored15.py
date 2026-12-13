"""Handle caption formatting and changes in style within the current album."""

import json

import numpy as np

from hunt_out.serving8 import context_groups as coverage_groups


# BEGIN EMBEDDED CODE
def ranking_caption(raw, fields):
    """Use the same JSON spacing and Unicode as the training caption features."""
    if "<GIST>" in fields or "<TITLE>" in fields:
        return json.dumps(fields, ensure_ascii=False)
    return raw


def expressive_style(d, mobile):
    """Additional evidence for authored bursts whose titles sometimes repeat."""
    if len(d) < 250 or mobile < 0.1 or d["var"].any():
        return False
    gist = d.gist
    if gist.str.contains(", ", regex=False).mean() >= 0.875:
        return False
    # A missing suffix dictionary or missing captions alone are insufficient.
    human = gist.str.contains("<Human", regex=False)
    if human.sum() >= 25:
        described = d.Caption[human].str.contains('"facial_expression"', regex=False)
        if described.mean() > 0.6:
            return True
    tagged = gist.str.contains(r"<\w+\d+>")
    if tagged.mean() < 0.8:
        return False
    prose = ~gist.str.startswith(
        ("<", "The camera ", "A close view of ", "A wide view of ")
    )
    return (tagged & prose).mean() > 0.06


def author_transition(d):
    """Find at most one change between long sections separated by a session break."""
    n = len(d)
    if n < 600:
        return None
    marks = d["var"].to_numpy()
    if marks.sum() < 10 or marks.mean() > 0.15:
        return None
    gaps = d.ts.diff().to_numpy()
    cut = np.flatnonzero(gaps > 7200)
    cut = cut[(cut >= 300) & (n - cut >= 300)]
    if not len(cut):
        return None

    def rates(x):
        counts = np.r_[0, np.cumsum(x)]
        return counts[cut] / cut, (counts[-1] - counts[cut]) / (n - cut)

    short = gaps < 46
    left, right = rates(marks)
    a, b = rates(short)
    i, j = rates(short & d.title.ne(d.title.shift()).to_numpy())
    u, v = i / np.maximum(a, 0.15), j / np.maximum(b, 0.15)
    c, e = rates(d.gist.str.contains(", ", regex=False).to_numpy())
    # The rate of camera variants, title changes inside bursts, and sentence
    # structure must all support the same direction of change.
    first = (
        (left < 0.003)
        & (right > 0.02)
        & (u > 0.45)
        & (v < 0.4)
        & (c < 0.875)
        & (e > 0.875)
    )
    last = (
        (right < 0.003)
        & (left > 0.02)
        & (v > 0.45)
        & (u < 0.4)
        & (e < 0.875)
        & (c > 0.875)
    )
    if not (first | last).any():
        return None

    def likelihood(rate):
        p = np.clip(rate, 1e-10, 1 - 1e-10)
        return rate * np.log(p) + (1 - rate) * np.log1p(-p)

    # Fit one Bernoulli rate per side. All breakpoints have the same complexity.
    score = cut * likelihood(left) + (n - cut) * likelihood(right)
    best = np.where(first | last, score, -np.inf).argmax()
    return int(cut[best]), bool(first[best])


def authored_groups(d, ids, model):
    split = author_transition(d)
    if split is None:
        return coverage_groups(d, ids, model)
    cut, first = split
    out = np.full(len(d), "Noise", dtype=object)
    parts = []
    for i, sl in enumerate((slice(0, cut), slice(cut, None))):
        part = d.iloc[sl].reset_index(drop=True)
        current = coverage_groups(part, np.asarray(ids)[sl], model)
        if part.temp.any() or part.unique.iat[0] != (first if i == 0 else not first):
            return coverage_groups(d, ids, model)
        parts.append((sl, part))
        out[sl] = [f"{i}_{name}" if name != "Noise" else "Noise" for name in current]
    # Commit the inferred styles only after both sections agree with the cut.
    for sl, part in parts:
        for col in ("temp", "unique", "var", "loc"):
            d.iloc[sl, d.columns.get_loc(col)] = part[col].to_numpy()
    return out
