"""Behavioral checks for the code that is embedded by hunt_out/build7.py."""

import json

import numpy as np
import pandas as pd

import solution_pipeline as base
from hunt_out import serving7 as sc


def photo_frame(names, times=None):
    if times is None:
        times = np.arange(len(names)) * 60.0
    data = pd.DataFrame(
        {
            "Caption": [
                json.dumps({"<TITLE>": n, "<GIST>": "An ordinary image"}) for n in names
            ],
            "timestamp": ["2026-01-01T12:00:00"] * len(names),
        }
    )
    return sc.photo_context(
        data, base.resolve_columns(data), np.array(times, float), ()
    )


def test_venue_runs_support_overlapping_events_and_unseen_venues():
    locations = ["hall", "stage"] * 9
    n = len(locations)
    inputs = (
        ["sample"] * n,
        ["An image, repeat"] * n,
        locations,
        np.arange(n) * 120.0,
        ["-"] * n,
        ["-"] * n,
        np.array(["base"] * n),
        ["repeat"],
    )
    ids = sc.separate(
        *inputs, {"hall": "Dance Activity", "stage": "Concert / Live Show"}
    )
    assert len(set(ids)) == 2
    assert (
        ids[0] != ids[1] and (ids[::2] == ids[0]).all() and (ids[1::2] == ids[1]).all()
    )
    np.testing.assert_array_equal(sc.separate(*inputs, {}), inputs[6])


def test_no_story_rewrite_on_invalid_times():
    data = photo_frame(["park"] * 12)
    data.loc[4, "ts"] = np.nan
    ids = np.array(["old"] * 8 + ["other"] * 4)
    out = sc.context_groups(data, ids, {"suffixes": [], "places": {}})
    np.testing.assert_array_equal(out, ids)


def test_latest_inside_scene_then_earliest_story_tie_and_title_deduplication():
    data = photo_frame(
        ["lake", "lake", "lake", "path", "path", "lake", "lake", "dusk", "dusk"]
    )
    t = sc.scene_pool(data.assign(story="a"), {})
    assert t.index.tolist() == [2, 4, 8]
    assert t.rank7.tolist() == [0, 1, 2]
    assert t.mlen.tolist() == [3, 2, 2]


def test_top_three_plus_later_candidates_above_threshold():
    class Tail:
        def predict_proba(self, X):
            assert X.shape[0] == 2 and np.isfinite(X).all()
            return np.array([[0.7, 0.3], [0.15, 0.85]])

    data = photo_frame(
        [n for n in ["a", "b", "c", "d", "e"] for _ in range(8)] + ["unrelated"]
    )
    ids = np.array(["story"] * 40 + ["Noise"])
    result = sc.highlighted(data, ids, {"weights": {}, "layer": Tail()})
    assert np.flatnonzero(result == "Y").tolist() == [7, 15, 23, 39]
    np.testing.assert_array_equal(sc.highlighted(data, ["Noise"] * 41, {}), ["-"] * 41)


def test_unique_branch_keeps_story_coverage_and_suppresses_burst_duplicates():
    class Burst:
        def predict_proba(self, x):
            p = np.array([0.1, 0.08, 0.05, 0.07, 0.5, 0.9, 0.2, 0.01])
            return np.column_stack([1 - p, p])

    data = photo_frame(list("abcdefgh"), [0, 5, 45, 65, 120, 124, 190, 280])
    ids = np.array(["s1"] * 4 + ["s2"] * 4)
    result = sc.highlighted(data, ids, {"burst": Burst()})
    assert np.flatnonzero(result == "Y").tolist() == [0, 5, 6]


def test_features_are_independent_of_other_stories_and_outcome_columns():
    data = photo_frame([c for c in "abcde" for _ in range(8)])
    other = data.assign(story="earlier", key=True)
    both = pd.concat([other, data.assign(story="later", key=False)], ignore_index=True)
    batch = sc.scene_features(sc.scene_pool(both, {}))
    solo = sc.scene_features(sc.scene_pool(data.assign(story="single"), {}))
    np.testing.assert_array_equal(batch[: len(solo)], solo)
    np.testing.assert_array_equal(batch[len(solo) :], solo)
