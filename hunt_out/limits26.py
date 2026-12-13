"""Exact local sweep of two parameters on frozen distinct-title proposals.

Run the 23 and 26 whole-album checks first. All label use here is diagnostic.
The upper bounds assume that the reference key flags are known and therefore
cannot be submitted or interpreted as expected performance on new albums.
"""

import argparse
from bisect import bisect_left
from fractions import Fraction
from types import SimpleNamespace

import build26
import build27
import cv7
import numpy as np
import pandas as pd
import train7
import train9
from stress20 import implementation
from threadpoolctl import threadpool_limits
from transfer23 import OUT

from hunt_out.expressive import train_expressive


def instrument(focus):
    """Capture the actual margins and evidence without changing the decisions."""
    script = build27.source() if focus else build26.source()
    correction = "pose_correction(rows.title, gist, pose, defect)" if focus else "0"
    for old, hook in (
        ("    candidates = scene[scene.isin(selected)]", "    collect(score, scene)\n"),
        (
            "    keep = (rank == 0) | ((rank < 15)",
            "    trace(t, rank, margin, pressure)\n",
        ),
        (
            "    adjusted = score.loc[candidates.index] + 2.0 * evidence",
            f"    features(score.loc[candidates.index], candidates, evidence, {correction})\n",
        ),
    ):
        assert script.count(old) == 1
        script = script.replace(old, hook + old)
    return implementation(SimpleNamespace(source=lambda: script))


def replay(module, album, model, suffixes, proposals, expected):
    frame = album[cv7.INPUT_COLUMNS].copy()
    for p in (proposals, expected):
        np.testing.assert_array_equal(frame.event_id, p.event_id)
    ts, valid = train7.sp._parse_timestamps(frame.timestamp)
    assert valid.all() and (np.diff(ts) > 0).all()
    d = module.photo_context(
        frame, train7.sp.resolve_columns(frame), ts * 1e-9, suffixes
    )
    trace = {}
    module.collect = lambda s, g: trace.update(score=s, scene=g)
    module.trace = lambda t, r, m, p: trace.update(
        t=t.assign(order=r, margin=m, pressure=p)
    )
    module.features = lambda s, g, e, c: trace.update(
        photos=pd.DataFrame({"original": s, "score": s + c, "scene": g, "evidence": e})
    )
    ids = proposals.story_id.to_numpy()
    output = module.rare_highlights(d, ids, model)
    valid = expected.story_id.ne("Noise").to_numpy()
    output[~valid] = "-"
    np.testing.assert_array_equal(output, expected.key_photo)
    table = trace["t"].set_index("scene")
    # Compute the possible representative of *every* burst, including the
    # ones currently below the cutoff. The score is independent of keep.
    module.gesture_frames(d, trace["score"], trace["scene"], table.index)
    photos = trace["photos"]
    np.testing.assert_allclose(
        photos.groupby("scene").original.max().reindex(table.index),
        table.score,
        atol=1e-12,
    )
    truth = album.key_photo.eq("Y").to_numpy()
    return d.assign(story=ids), table, photos, truth, valid, output == "Y"


def pack(table, photos, truth, valid, baseline):
    """Each burst has at most two winners across all gesture weights.

    The best unboosted frame competes with the best boosted frame. At equality,
    the earlier row wins. Use rational breakpoints from the fitted binary floats
    to retain distinct crossings and handle shared ones exactly.
    """
    selected = []
    for scene, group in photos.groupby("scene", sort=False):
        r = table.loc[scene]
        indices = group.index.to_numpy()
        lo = group.score[~group.evidence]
        hi = group.score[group.evidence]
        left = lo.idxmax() if len(lo) else hi.idxmax()
        right = hi.idxmax() if len(hi) else left
        swap = None
        if left != right:
            swap = Fraction(lo[left]) - Fraction(hi[right])
        active = r.order == 0 or (r.order < 15 and r.margin >= 0.30 * r.pressure)
        win = (
            right
            if swap is not None and (swap < 2 or (swap == 2 and right < left))
            else left
        )
        assert int(active and valid[win]) == baseline[indices].sum()
        assert not baseline[indices].any() or baseline[win]
        selected.append(
            {
                "order": int(r.order),
                "margin": r.margin,
                "pressure": r.pressure,
                "active": active,
                "possible": bool((truth[indices] & valid[indices]).any()),
                "swap": swap,
                "early": bool(right < left),
                "lp": int(valid[left]),
                "rp": int(valid[right]),
                "lh": int(truth[left] and valid[left]),
                "rh": int(truth[right] and valid[right]),
            }
        )
    t = pd.DataFrame(selected)
    n = int(truth.sum())
    picks = int(baseline.sum())
    hits = int((truth & baseline).sum())
    assert (t.pressure >= 0).all()
    eligible = int((t.possible & t.active).sum())
    possible = int(t.possible.sum())
    assert t.active.sum() == picks
    print(
        "true/picks/hits",
        n,
        picks,
        hits,
        "recoverable in selected/all",
        eligible,
        possible,
        flush=True,
    )
    return t, n, hits, picks


def fold_inputs(focus):
    albums = train7.albums()
    data, _ = train7.training_data(albums)
    module = instrument(focus)
    version = 27 if focus else 26
    for tag in ("sorted", "rotated"):
        folds = pd.read_csv(OUT / f"scores{version}_{tag}.csv").set_index("album").fold
        saved = [pd.read_csv(OUT / f"pred{v}_{tag}.csv") for v in (23, version)]
        for i in data.album[data.unique].unique():
            train = [a for j, a in enumerate(albums) if folds[j] != folds[i]]
            d, suffixes = train7.training_data(train)
            model = {
                "expressive": train_expressive(d),
                "semantic": train9.distill(train, d),
            }
            expected = [p.loc[p.album_index == i].reset_index(drop=True) for p in saved]
            print(tag, i, end=" ")
            yield tag, i, d, replay(module, albums[i], model, suffixes, *expected)


def cases(focus):
    for _, _, _, (_, *inputs) in fold_inputs(focus):
        yield pack(*inputs)


def index_at(points, value):
    """Even cells are open intervals and odd cells are the crossings."""
    idx = bisect_left(points, value)
    return 2 * idx + int(idx < len(points) and points[idx] == value)


def sweep(tables, *, offset=False, paired=False):
    """Traverse all real weights with fixed scores, rank, quotas and windows.

    For pressure p the selected set changes only when p = margin/pressure.
    At fixed p the picked row changes only at the score difference in pack().
    Accumulate those steps for all gesture cells using linear working memory.
    In offset mode hold pressure at 0.30 and vary a shared cutoff instead.
    """

    def crossing(row):
        if 0 < row.order < 15:
            if offset:
                return Fraction(row.margin) - Fraction(0.30) * Fraction(row.pressure)
            if row.pressure > 0:
                return Fraction(row.margin) / Fraction(row.pressure)
        return None

    cuts, boosts = set(), set()
    for t, *_ in tables:
        cuts.update(v for r in t.itertuples() if (v := crossing(r)) is not None)
        boosts.update(v for v in t.swap if v is not None)
    a, b = sorted(cuts), sorted(boosts)
    rows, cols = 2 * len(a) + 1, 2 * len(b) + 1
    ia, ib = index_at(a, 0 if offset else Fraction(0.30)), index_at(b, 2)
    profiles = []
    name = "cutoff" if offset else "pressure"
    for t, n, hits, picks in tables:
        end = np.array(
            [
                index_at(a, v)
                if (v := crossing(r)) is not None
                else (rows if r.active else -1)
                for r in t.itertuples()
            ]
        )
        start = np.array(
            [
                (index_at(b, r.swap) + int(not r.early)) if r.swap is not None else cols
                for r in t.itertuples()
            ]
        )
        assert np.array_equal(end >= ia, t.active)
        changes = (t.rp - t.lp).to_numpy(), (t.rh - t.lh).to_numpy()
        profiles.append((n, end, start, t.lp.to_numpy(), t.lh.to_numpy(), *changes))
    baseline = np.array([200 * h / (n + k) for _, n, h, k in tables])
    best = np.full(4, -np.inf)
    peak = None
    stable = 0.0
    if paired:
        # cases() yields the same albums in the same order on both splits.
        assert len(tables) % 2 == 0
        split = len(tables) // 2
        assert [r[1] for r in tables[:split]] == [r[1] for r in tables[split:]]
    for i in range(rows):
        results = []
        for n, end, start, left, hits, dp, dh in profiles:
            use = end >= i
            picks = left[use].sum() + np.cumsum(
                np.bincount(start[use], weights=dp[use], minlength=cols)[:cols]
            )
            successes = hits[use].sum() + np.cumsum(
                np.bincount(start[use], weights=dh[use], minlength=cols)[:cols]
            )
            results.append(200 * successes / (n + picks))
        scores = np.asarray(results)
        mean = scores.mean(axis=0)
        if i == ia:
            np.testing.assert_allclose(scores[:, ib], baseline)
            best[0] = mean.max()
        best[1] = max(best[1], mean[ib])
        if mean.max() > best[2]:
            best[2] = mean.max()
            peak = (i, scores[:, mean.argmax()] - baseline)
        safe = (scores >= baseline[:, None]).all(axis=0)
        if safe.any():
            best[3] = max(best[3], mean[safe].max())
            if paired:
                gains = scores[:, safe] - baseline[:, None]
                both = np.minimum(gains[:split], gains[split:])
                stable = max(stable, float(both.mean(axis=0).max()))
    print(name, "and gesture cells", rows, cols, "joint", rows * cols)
    print(
        f"Dice baseline, gesture, {name}, joint, joint without losses",
        np.round(np.r_[baseline.mean(), best], 5).tolist(),
    )
    if paired:
        print("Best repeatable gain without a regression", round(stable, 7))
    if offset:
        i, delta = peak
        # The comparison uses >= so each threshold includes its upper end.
        j = i // 2
        left = float(a[j - 1]) if j else -np.inf
        right = float(a[j]) if j < len(a) else np.inf
        print(
            "One best offset interval (left, right]",
            round(left, 7),
            round(right, 7),
            "Dice changes",
            delta.round(5).tolist(),
        )
        return best
    fixed = np.mean(
        [
            200 * (t.possible & t.active).sum() / (n + t.active.sum())
            for t, n, _, _ in tables
        ]
    )
    free = np.mean(
        [200 * t.possible.sum() / (n + t.possible.sum()) for t, n, _, _ in tables]
    )
    print(
        "Oracle Dice for one valid frame per selected burst, any subset of bursts",
        round(float(fixed), 5),
        round(float(free), 5),
    )
    return best


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--focus", action="store_true")
    args = parser.parse_args()
    with threadpool_limits(limits=1):
        tables = list(cases(args.focus))
        sweep(tables, paired=True)
        sweep(tables, offset=True, paired=True)
