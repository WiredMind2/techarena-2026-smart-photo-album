"""Behavior of the ordinary and distinct-title selectors in the final build."""

from types import ModuleType

import numpy as np
import pandas as pd
import pytest

from hunt_out.framing22 import (
    coverage_highlights,
    frame_starts,
    frame_subject,
    select_frames,
)
from hunt_out.spacing23 import portrait_pressure


def story(titles):
    return pd.DataFrame(
        {
            "story": "s",
            "album": 0,
            "ts": np.arange(len(titles)) * 60,
            "title": titles,
            "text": titles,
            "var": False,
            "temp": False,
            "unique": False,
        },
        index=np.arange(len(titles)) * 2 + 1,
    )


def test_subject_ties_ignore_markup_and_repeated_cues():
    assert frame_subject("view of ice cream with a view") == frame_subject("cake")
    assert frame_subject("view of a mountain with cake") == frame_subject("sunset")
    assert frame_subject("bride at altar") == frame_subject("wedding")
    assert frame_subject("<Human2>sky</Human2>") == frame_subject("sky")
    assert frame_subject("plain") == -1


def test_quick_transition_needs_several_new_frames_in_the_same_story():
    d = story(["a", "b", "b", "c", "c", "c", "d", "d", "d"])
    d["ts"] = [0, 14, 16, 26, 30, 32, 41, 43, 46]
    assert np.flatnonzero(frame_starts(d)).tolist() == [0, 3]
    d.loc[d.index[5:], "story"] = "next"
    assert np.flatnonzero(frame_starts(d)).tolist() == [0, 5]
    d["temp"] = True
    d["var"] = True
    d.loc[d.index[1], "var"] = False
    assert np.flatnonzero(frame_starts(d)).tolist() == [0, 1, 5]


def test_defer_title_reservation_until_a_frame_is_selected():
    # The first 'close' frame is a third food shot. The same title can
    # still represent a different subject later in the story.
    frames = [
        (6, 0, "main", "pasta"),
        (5, 1, "dessert", "cake"),
        (4, 2, "close", "salad"),
        (3, 3, "close", "stage"),
        (2, 4, "sky", "sunset"),
    ]
    assert select_frames(frames, 30) == [0, 1, 3]


def test_source_keeps_subject_limits_while_filling_the_minimum(monkeypatch):
    from pathlib import Path

    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "hunt_out"))
    import build23

    module = ModuleType("standalone_spacing")
    module.__file__ = "solution_pipeline.py"
    exec(compile(build23.source(), module.__file__, "exec"), vars(module))  # noqa: S102
    frames = [
        (5, 0, "a", "people"),
        (4, 1, "b", "people"),
        (3, 2, "c", "people"),
        (2, 3, "d", "people"),
        (-2, 4, "e", "map"),
        (-3, 5, "f", "sky"),
    ]
    assert module.select_frames(frames, 75) == [0, 1, 2, 4]
    assert module.select_frames(frames[:4], 75) == [0, 1, 2, 3]
    assert module.select_frames(frames, 50) == [0, 1, 2]


def test_selection_preserves_row_order_and_skips_other_styles_and_noise():
    d = story(["a", "a", "b", "c", "d", "e", "f", "g"])
    d["story"] = ["A", "A", "A", "Noise", "B", "B", "C", "C"]
    d.loc[d.story == "B", "unique"] = True
    result = coverage_highlights(d, d.story, {"weights": {}})
    assert np.flatnonzero(result == "Y").tolist() == [1, 6]


def test_portrait_neighbours_use_time_order_and_stop_at_story_boundaries():
    table = pd.DataFrame(
        {"story": [0, 0, 1, 0, 0, 0], "scene": [4, 1, 6, 5, 3, 2]},
        index=[30, 3, 51, 44, 21, 10],
    )
    labels = pd.Series("portrait", index=table.index)
    labels.at[10] = "landscape"
    labels.at[21] = "gathering"
    margin = pd.Series(0.0, index=table.index)
    pressure = portrait_pressure(table, labels, margin)
    assert pressure.index.equals(table.index)
    assert pressure.tolist() == pytest.approx([1, 0.5, 0, 1, 1.5, 0])
    margin.at[3] = -1000
    assert portrait_pressure(table, labels, margin).at[21] == pytest.approx(1)
    single = table.iloc[:1]
    assert portrait_pressure(single, labels, margin).iat[0] == 0
