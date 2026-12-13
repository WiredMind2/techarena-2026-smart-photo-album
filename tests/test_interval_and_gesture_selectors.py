"""Behavior of the distinct-title postprocessing stages."""

import json

import numpy as np
import pandas as pd
import pytest

from hunt_out.gestures25 import gesture_frames
from hunt_out.intervals24 import interval_groups


def frames(times):
    return pd.DataFrame(
        {
            "ts": times,
            "unique": True,
            "Labels": "scenery",
            "POI": "hall",
            "POI_cat": "museum",
        },
        index=np.arange(len(times)) * 3 + 4,
    )


def test_interleaved_stories_use_venue_and_preserve_input():
    data = frames([0, 25, 100, 160, 240, 291, 358])
    data["POI"] = ["campus", "cafe", "campus", "campus", "cafe", "campus", "cafe"]
    ids = np.array(["a", "b", "Noise", "Noise", "Noise", "a", "b"], object)
    before = ids.copy()
    actual = interval_groups(data, ids, ids)
    assert actual.tolist() == ["a", "b", "a", "a", "b", "a", "b"]
    assert np.array_equal(ids, before)
    data["unique"] = False
    assert np.array_equal(interval_groups(data, ids, ids), ids)


@pytest.mark.parametrize("venue", ["hall", "-", ""])
def test_ambiguous_or_unknown_venues_abstain(venue):
    data = frames([0, 3, 6, 14, 17])
    data["POI"] = venue
    ids = np.array(["A", "Noise", "Noise", "Noise", "B"])
    assert np.array_equal(interval_groups(data, ids, ids), ids)


def test_restore_burst_edge_but_do_not_cross_long_pause_or_different_style():
    data = frames([0, 4, 7, 8000, 8004, 8009])
    data.loc[data.index[3], "unique"] = False
    ids = np.array(["Noise", "a", "a", "Noise", "b", "b"])
    assert interval_groups(data, ids, ids).tolist() == [
        "a",
        "a",
        "a",
        "Noise",
        "b",
        "b",
    ]
    data = frames([0, 4, 10000, 20000])
    ids = np.array(["a", "a", "Noise", "a"])
    assert np.array_equal(interval_groups(data, ids, ids), ids)


def test_visit_document_vs_short_pair_of_inserts():
    data = frames([0, 120, 240, 300, 340, 520, 540, 560, 580, 600])
    data.loc[data.index[[1, 3, 4]], "Labels"] = "document"
    raw = np.full(len(data), "visit", object)
    proposals = raw.copy()
    proposals[[1, 3]] = "Noise"
    out = interval_groups(data, raw, proposals)
    assert np.flatnonzero(out == "Noise").tolist() == [3, 4]
    data.loc[data.index[1], "POI_cat"] = "office"
    assert interval_groups(data, raw, proposals)[1] == "Noise"


def test_two_loose_ends_cannot_dissolve_the_story():
    ids = np.full(9, "story", object)
    data = frames([0, 4000, 4010, 4020, 4030, 4040, 4050, 4060, 9000])
    assert np.flatnonzero(interval_groups(data, ids, ids) == "Noise").tolist() == [0, 8]
    assert np.array_equal(
        interval_groups(data.iloc[1:], ids[1:], ids[1:]), ["story"] * 7 + ["Noise"]
    )
    small = data.drop(data.index[3])
    assert np.array_equal(interval_groups(small, ids[:8], ids[:8]), ids[:8])


def test_document_fragment_needs_a_pause_and_a_large_enough_story():
    data = frames([0, 10, 2000, 2010, 2020, 2030, 2040, 2050, 2060])
    ids = np.full(len(data), "event", object)
    assert np.array_equal(interval_groups(data, ids, ids), ids)
    data.loc[data.index[1], "Labels"] = "document"
    assert np.flatnonzero(interval_groups(data, ids, ids) == "Noise").tolist() == [0, 1]


@pytest.mark.parametrize(
    ("gist", "action", "expected"),
    [
        ("<Human1>A visitor</Human1> with her head tilted", "", 7),
        ("<Human1>A visitor</Human1> with the camera tilted", "", 4),
        ("<Human1>A visitor</Human1> in a tilted photo", "lifting a friend", 4),
        ("<Human1>A visitor</Human1> with the frame a little tilted", "", 4),
        ("<Human1>A visitor</Human1> leaning forward", "", 7),
        ("A sign with the arrow tilted", "", 4),
        ("Friends in a plaza", "standing", 4),
        ("Friends in a plaza", "standing beside a teammate", 7),
    ],
)
def test_pose_and_interaction_change_only_the_selected_burst(gist, action, expected):
    data = frames([0, 2, 300, 303, 500])
    data["title"] = "Visit"
    data["gist"] = ["A visitor", gist, "A bench", "A tree", "Unselected"]
    data["Caption"] = "{}"
    data.loc[7, "Caption"] = json.dumps(
        {"<MAIN_ENTITY>": {"<Human1>": {"action": action}}}, separators=(",", ":")
    )
    scene = pd.Series([1, 1, 2, 2, 3], index=data.index)
    score = pd.Series([1.5, 0, 1, 1, 9], index=data.index)
    assert gesture_frames(data, score, scene, [2, 1]).tolist() == [expected, 10]
    assert len(gesture_frames(data, score, scene, [])) == 0
    score.loc[4] = 3
    assert gesture_frames(data, score, scene, [1]).tolist() == [4]
