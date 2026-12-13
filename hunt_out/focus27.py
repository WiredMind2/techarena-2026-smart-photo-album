"""Fit subject limits to whole albums and correct pose descriptions at selection."""

from collections import Counter
from itertools import product

import numpy as np


def options(module):
    """Index zero is the uncategorized subject. Every cap is two or three."""
    original = np.array([2, *(cap for cap, _ in module["_FRAME_SUBJECTS"])])
    return original, np.array(list(product([2, 3], repeat=len(original))))


def profile(data, weights, module):
    """Score all cap vectors. Only repeated subjects can affect a story.

    Scores here are the 40-point highlight component. During training, data
    contains just the training albums with their own reference stories.
    A diagnostic can instead pass frozen held-out proposals.
    """
    _, grid = options(module)
    album, inverse = np.unique(data.album, return_inverse=True)
    counts = np.zeros((len(album), len(grid)), dtype=int)
    hits = np.zeros_like(counts)
    truth = data.key.to_numpy()
    selected = module["select_frames"]
    col = 1 << np.arange(grid.shape[1])
    for rows, frames in module["ordinary_frames"](
        data, data.story, {"weights": weights}
    ):
        a = inverse[rows[0]]
        freq = Counter(subject for _, _, _, subject in frames)
        use = [idx for idx, count in freq.items() if count >= 3]
        # All vectors sharing the caps for active subjects make identical
        # picks. Evaluate each equivalence class once using the ZIP code.
        code = (grid[:, use] - 2) @ col[use]
        for k in np.unique(code):
            mask = code == k
            chosen = selected(frames, len(rows), grid[mask][0])
            counts[a, mask] += len(chosen)
            hits[a, mask] += truth[chosen].sum()
    keys = np.bincount(inverse, weights=truth, minlength=len(album))
    return album, 80 * hits / np.maximum(keys[:, None] + counts, 1)


def choose_limits(module, scores):
    """Maximize total gain after dropping the most favorable training album."""
    original, grid = options(module)
    prior = np.flatnonzero((grid == original).all(axis=1)).item()
    gain = scores - scores[:, [prior]]
    robust = gain.sum(axis=0) - gain.max(axis=0).clip(min=0)
    changes = (grid != original).sum(axis=1)
    best = np.lexsort((changes, -robust.round(10)))[0]
    return tuple(map(int, grid[best]))


# BEGIN EMBEDDED CODE
def pose_correction(title, gist, pose, defect):
    """A head angle can trigger the quality penalty in two separate fields."""
    physical = gist.str.contains(
        r"\b(?:head|face|chin|neck|shoulder|body)s? "
        r"(?:is |are |slightly )?(?:tilt\w*|angled)\b"
    )
    return (pose & physical & ~defect) * (
        1.0 + title.str.lower().str.contains("tilt|angled")
    )
