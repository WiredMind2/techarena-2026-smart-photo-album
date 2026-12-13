"""Train the scene-level candidate on exactly the supplied albums.

Run build7.py for deployment. Run cv7.py for synchronous, album-held-out fits.
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import serving7 as serve
from train_choice import variants

import solution_pipeline as sp

# Ordered feature basis from research/fit.py. The order is used to break ties
# between equally frequent coordinates during the integer optimisation.
TERMS = [
    "summit",
    "fireworks",
    "sunset",
    "group",
    "pose",
    "band",
    "cake",
    "family",
    "toast",
    "first dance",
    "together",
    "smile",
    "laughing",
    "smiling",
    "dancer",
    "rings",
    "stage",
    "view",
    "medal",
    "clapping",
    "selfie",
    "panorama",
    "ceremony",
    "portrait",
    "landscape",
    "bouquet",
    "friends",
    "candles",
    "crowd",
    "hug",
    "balloon",
    "guests",
    "blurred",
    "tilted",
    "sign",
    "thumb",
    "menu",
    "hand covers",
    "out of focus",
    "eyes closed",
    "empty",
    "screen",
    "label",
    "bill",
    "ticket",
    "map",
    "entrance",
    "chair",
    "wall",
    "floor",
    "bottle",
    "table",
    "door",
    "queue",
    "receipt",
    "blurry",
    "grainy",
    "cheers",
    "kissing",
    "love",
    "gold",
    "huge",
    "photos",
    "photoshoot",
    "sunrise",
    "string",
    "clap",
    "exposure",
    "photo",
    "applause",
    "kiss",
    "guest",
    "crowds",
    "couple",
    "happy",
    "winner",
    "train",
    "ribbon",
    "overexposed",
    "blink",
    "competition",
    "claps",
    "hugging",
    "flowers",
    "holding",
    "people",
    "cheering",
    "light",
    "birthday",
    "first",
    "dance",
    "large",
    "confetti",
    "dancing",
    "landmark",
    "flash",
    "paper",
    "program",
    "trophy",
    "medals",
    "award",
    "winning",
    "celebration",
    "celebrat",
    "graduate",
    "balcony",
    "solo",
    "focus",
    "stands",
    "goal",
    "heart",
    "packed",
]
PRIOR = {
    4: ["summit", "sunset", "fireworks"],
    3: [
        "pose",
        "family",
        "toast",
        "dancer",
        "band",
        "group",
        "laughing",
        "stage",
        "cake",
        "together",
        "smiling",
        "medal",
        "kiss",
        "cheers",
    ]
    + ["first dance"],
    2: [
        "smile",
        "friends",
        "landscape",
        "portrait",
        "rings",
        "candles",
        "view",
        "selfie",
        "panorama",
        "crowd",
        "bouquet",
        "clapping",
        "hug",
    ],
    1: ["guests", "balloon"],
    -1: [
        "queue",
        "bottle",
        "ticket",
        "table",
        "floor",
        "door",
        "map",
        "chair",
        "wall",
        "entrance",
    ],
    -2: ["grainy", "label", "empty"],
    -3: ["screen", "bill"] + ["eyes closed"],
    -4: ["menu", "tilted", "blurry", "blurred", "sign", "thumb"]
    + ["out of focus", "hand covers"],
}


def albums():
    paths = sorted((ROOT / "train").glob("*.txt"))
    assert len(paths) == 40
    return [pd.read_csv(p, sep="\t") for p in paths]


def training_data(albums):
    frames = []
    for a, df in enumerate(albums):
        sec, valid = sp._parse_timestamps(df.timestamp)
        assert valid.all() and (np.diff(sec) > 0).all()
        frame = serve.photo_context(df, sp.resolve_columns(df), sec * 1e-9, (), a)
        frames.append(
            frame.assign(
                story=df.story_id, key=df.key_photo.eq("Y"), category=df.story_type
            )
        )
    d = pd.concat(frames, ignore_index=True)
    suffixes = variants(d)
    d["var"] = d.gist.str.rsplit(", ", n=1).str[-1].isin(suffixes)
    d["temp"] = d.groupby("album")["var"].transform("mean") > 0.1
    d["unique"] = ~d.temp & (
        d.groupby("album").title.transform("nunique")
        > 0.6 * d.groupby("album").album.transform("size")
    )
    return d, suffixes


def compare_rows(d, g):
    """Compare a key to alternatives in its story, excluding already represented scenes/titles."""
    ii = []
    jj = []
    key = d.key.to_numpy()
    valid = d[(d.story != "Noise") & ~d.unique]
    for group in valid.groupby(["album", "story"]).groups.values():
        indices = group.to_numpy()
        pos = indices[key[indices]]
        neg = indices[~key[indices]]
        ii.extend(np.repeat(pos, len(neg)))
        jj.extend(np.tile(neg, len(pos)))
    i, j = np.asarray(ii, int), np.asarray(jj, int)
    taken = d.groupby(g).key.transform("any").to_numpy()[j]
    touched = d.groupby(["album", "story", "title"]).key.transform("any").to_numpy()[j]
    same = g.to_numpy()[i] == g.to_numpy()[j]
    mask = same | ~(taken | touched)
    return i[mask], j[mask], same[mask]


def integer_fit(d):
    """Minimise a robust pairwise hinge loss over integer word weights.

    The tie margin includes the half-point for repeat shots. Within a scene
    the last tied shot wins, between scenes the first wins. In large stories
    the later selections also reflect diversity, so discount those comparisons.
    """
    same_scene = d["var"].where(
        d.temp, d.title.eq(d.title.shift()) | d.ts.diff().lt(46)
    )
    g = (
        ~same_scene | d.album.ne(d.album.shift()) | d.story.ne(d.story.shift())
    ).cumsum()
    u, v, same = compare_rows(d, g)
    A = sparse.csr_matrix(
        np.array([[w in s for w in TERMS] for s in d.text], dtype=float)
    )
    start = np.array([next((q for q, l in PRIOR.items() if t in l), 0) for t in TERMS])
    first = (g != g.shift()).to_numpy()
    m = np.where(first[u] != first[v], first[u], (u < v) == same).astype(int)
    k = d.groupby(["album", "story"]).key.transform("sum").to_numpy()[u]
    scales = np.where(same, 3.0, np.where(k <= 3, 1.0, 0.09))
    B = (A[u] - A[v]).tocsc()
    B.eliminate_zeros()
    w = start.astype(int).copy()
    h = (B @ w).astype(int) - m

    def loss(h, imp):
        return np.maximum(-h, 0) / (1 + imp * np.maximum(-h, 0))

    for imp in [0.16, 0.5, 2.0, 8.0]:
        for epoch in range(6):
            swaps = 0
            for j in np.argsort(-np.diff(B.indptr)):
                lo, hi = B.indptr[j : j + 2]
                idx = B.indices[lo:hi]
                val = B.data[lo:hi].astype(int)
                q = np.arange(-7, 8)
                dev = np.bincount(
                    np.clip((h[idx] - val * w[j]) + 18, 0, 36) + (val > 0) * 37,
                    weights=scales[idx],
                    minlength=74,
                )
                R = (
                    np.tile(np.arange(37) - 18, 2)[:, None]
                    + np.repeat([-1, 1], 37)[:, None] * q
                )
                costs = (
                    dev @ loss(R, imp) * (1 + imp)
                    + 0.18 * (q - start[j]) ** 2
                    + 1.5 * (q != start[j])
                    + 0.16 * np.abs(q)
                )
                a = q[costs.argmin()]
                if a != w[j]:
                    h[idx] += (a - w[j]) * val
                    w[j] = a
                    swaps += 1
            if not swaps:
                break
    w = refine_ranking(d, g, A, w)
    return {t: int(v) for t, v in zip(TERMS, w) if v}


def refine_ranking(d, g, A, start):
    """Fit the actual top-three decision, retaining the within-scene winner.

    The large number of pairs in a long story can distort the pairwise fit.
    Each correct top pick gets one vote here. An extra 0.6 for the first
    two ranks reflects their higher reliability across large stories.
    """
    valid = d.story.ne("Noise") & ~d.unique
    blocks = d[valid]
    ids = blocks.groupby(["album", "story"]).ngroup().to_numpy()
    scene = g[valid].to_numpy()
    first = np.flatnonzero(np.r_[True, scene[1:] != scene[:-1]])
    title = pd.factorize(blocks.title, sort=False)[0]
    key = blocks.key.to_numpy()
    cap = np.clip(np.rint(np.bincount(ids) / 10), 1, 3)
    bonus = g.eq(g.shift())[valid].to_numpy().astype(int)
    features = A[valid.to_numpy()].astype(np.int64).tocsc()
    idx = np.arange(len(blocks))
    stride = len(blocks) + 1

    def utility(score):
        # Pack the tie break as a row index, then reduce once per scene.
        order = score * 2 + bonus
        winners = np.maximum.reduceat(order * stride + idx, first) % stride
        winners = winners[np.lexsort((winners, -order[winners], ids[winners]))]
        _, at = np.unique(ids[winners] * stride + title[winners], return_index=True)
        ii = winners[np.sort(at)]
        seq = ids[ii]
        rank = np.arange(len(ii))
        rank -= np.maximum.accumulate(
            np.where(np.r_[True, seq[1:] != seq[:-1]], rank, 0)
        )
        wrong = (~key[ii]) & (rank < cap[seq])
        return 2 * key[ii].sum() - wrong.sum() - 0.6 * (wrong & (rank < 2)).sum()

    def objective(value, i, old, current, col):
        penalty = (
            0.8 * abs(value - start[i]) + 0.7 * (value != start[i]) + 0.2 * abs(value)
        )
        return utility(current + col * (value - old)) - penalty

    weight = start.copy()
    current = features @ weight
    freq = np.diff(features.indptr)
    for _ in range(2):
        changed = False
        for i in np.argsort(freq):
            old = int(weight[i])
            if not old and freq[i] < 10:
                continue
            col = features[:, i].toarray().ravel()

            candidates = sorted({old, old - 1, old + 1, 0})
            scores = [objective(v, i, old, current, col) for v in candidates]
            best = candidates[np.argmax(scores)]
            if best != old:
                current += col * (best - old)
                weight[i] = best
                changed = True
        if not changed:
            break
    return weight


def fit(albums):
    d, suffixes = training_data(albums)
    loc = (
        d[d.temp & d.story.ne("Noise")]
        .groupby("loc")
        .category.agg(["first", "size", "nunique"])
    )
    places = loc.loc[loc["size"].ge(20) & loc["nunique"].eq(1), "first"].to_dict()
    weights = integer_fit(d)
    t = serve.scene_pool(d, weights)
    t = t[t.goal7 > 3]
    X = serve.scene_features(t)
    later = t.rank7.ge(3)
    layer = HistGradientBoostingClassifier(
        max_iter=110,
        learning_rate=0.08,
        max_leaf_nodes=10,
        min_samples_leaf=12,
        random_state=34,
        l2_regularization=3,
        early_stopping=False,
    )
    layer.fit(X[later], t.key[later])
    burst = make_pipeline(StandardScaler(), LogisticRegression(C=0.01, max_iter=500))
    u, _, _, _ = serve.burst_features(d[d.unique], 12)
    if u.empty:
        # A fold with no distinctive-title examples can still use the general model.
        burst = None
    else:
        burst.fit(u, d.key.loc[u.index])
    return {
        "suffixes": sorted(suffixes),
        "places": places,
        "weights": weights,
        "layer": layer,
        "burst": burst,
    }
