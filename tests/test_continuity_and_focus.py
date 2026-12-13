"""Check the packaged selectors, exhaustive cap fit and threshold sweep."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from hunt_out.continuity26 import frame_starts, refit
from hunt_out.focus27 import choose_limits, options, profile


@pytest.fixture
def selectors(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "hunt_out"))
    import build26
    import build27
    import cv7

    return [
        cv7.implementation(builder.source).process_album.__globals__
        for builder in (build26, build27)
    ]


def photos(titles):
    return pd.DataFrame(
        {
            "title": titles,
            "text": titles,
            "ts": np.arange(len(titles)) * 200,
            "album": 0,
            "story": "event",
            "temp": False,
            "var": False,
            "unique": False,
            "loc": "park",
            "Labels": "scenery",
            "key": False,
        }
    )


def test_continuations_respect_boundaries_unknowns_and_long_pauses():
    d = photos(list("abcdefg"))
    d["ts"] = [0, 60, 240, 421, 500, 570, 630]
    d.loc[1, "loc"] = "Park"
    d.loc[4, "loc"] = "-"
    d.loc[6, "story"] = "new"
    assert frame_starts(d).tolist() == [True, False, False, True, True, True, True]
    d["temp"] = True
    d["var"] = True
    d.loc[3, "var"] = False
    assert np.flatnonzero(frame_starts(d)).tolist() == [0, 3, 6]


def test_short_pair_needs_both_location_and_subject_change():
    d = photos(["a", "b", "b"])
    d["ts"] = [0, 12, 14]
    d.loc[0, "Labels"] = "portrait"
    assert frame_starts(d).tolist() == [True, False, False]
    d.loc[0, "loc"] = "pier"
    assert frame_starts(d).tolist() == [True, True, False]
    d.loc[0, "loc"] = ""
    assert frame_starts(d).tolist() == [True, False, False]


def test_coupled_fit_uses_all_competitors_and_does_not_use_noise(selectors):
    continuity, _ = selectors
    d = photos(["view", "pose", "view", "overexposed", "overexposed", "view"])
    d["story"] = ["first", "first", "second", "second", "Noise", "Noise"]
    d["key"] = [True, False, False, True, False, True]
    initial = {"pose": 4, "overexposed": 2, "portrait": 2, "view": 3}
    select = continuity["coverage_highlights"]
    fitted = refit(d, initial, select)
    assert initial["pose"] == 4
    assert "overexposed" not in fitted
    assert fitted["pose"] <= 3 < fitted["pose"] + fitted["exposed"]
    assert np.flatnonzero(select(d, d.story, {"weights": fitted}) == "Y").tolist() == [
        0,
        3,
    ]


def test_cap_profile_agrees_with_every_served_combination(selectors):
    _, module = selectors
    d = photos([f"scene {i}" for i in range(60)])
    d["text"] = ["cake"] * 3 + ["bride"] * 3 + ["friends"] * 3 + ["plain"] * 51
    d.loc[[0, 1, 2, 3, 6], "key"] = True
    weights = {"cake": 3, "bride": 2, "friends": 1}
    _, grid = options(module)
    album, scores = profile(d, weights, module)
    assert album.tolist() == [0]
    assert scores.shape == (1, 512)
    frames = next(iter(module["ordinary_frames"](d, d.story, {"weights": weights})))[1]
    for caps, score in zip(grid, scores[0]):
        positions = module["select_frames"](frames, len(d), caps)
        expected = 80 * d.key.iloc[positions].sum() / (len(positions) + d.key.sum())
        assert score == pytest.approx(expected)
    assert np.ptp(scores) > 0


def test_one_album_cannot_change_the_learned_limits(selectors):
    _, module = selectors
    original, grid = options(module)
    score = np.zeros((4, len(grid)))
    score[0, grid[:, 2] == 3] = 10
    assert choose_limits(module, score) == tuple(original)
    score[1, grid[:, 2] == 3] = 1
    expected = original.copy()
    expected[2] = 3
    assert choose_limits(module, score) == tuple(expected)


@pytest.mark.parametrize(
    ("title", "gist", "picked"),
    [
        ("Portrait", "her head tilted", 1),
        ("Portrait", "her head tilted beside a slanted camera", 0),
        ("Portrait", "the camera tilted", 0),
        ("Portrait", "a hat tilted", 0),
        ("Portrait", "leaning forward", 0),
        ("Portrait", "her head tilted in a tilted photo", 0),
    ],
)
def test_body_pose_correction_keeps_camera_penalties(selectors, title, gist, picked):
    _, module = selectors
    d = photos(["Still", title, "Other burst"])
    d["gist"] = ["Person", "<Human1>Woman</Human1> with " + gist, "Picture"]
    d["Caption"] = "{}"
    scene = pd.Series([1, 1, 2])
    score = pd.Series([2.5, 0.0, 7.0])
    assert module["gesture_frames"](d, score, scene, [1]).tolist() == [picked]


def test_exact_sweep_respects_equality_and_simultaneous_switches(selectors):
    from limits26 import pack, sweep

    # At boost 1 both positive frames win by capture order. On either side
    # only one wins. The first burst always survives the pressure gate.
    table = pd.DataFrame(
        {"order": [0, 1], "margin": [-1.0, 0.5], "pressure": [0.0, 1.0]},
        index=[1, 2],
    )
    shots = pd.DataFrame(
        {
            "scene": [1, 1, 2, 2],
            "score": [1.0, 0.0, 0.0, 1.0],
            "evidence": [False, True, True, False],
        }
    )
    result = pack(
        table,
        shots,
        np.array([True, False, True, False]),
        np.ones(4, bool),
        np.array([False, True, True, False]),
    )
    assert sweep([result]) == pytest.approx([100, 50, 100, 100])
