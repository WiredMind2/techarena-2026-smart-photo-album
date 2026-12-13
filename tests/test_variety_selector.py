"""Story-level tests for the same decisions used to fit and serve Variety."""

import numpy as np
import pandas as pd

from hunt_out.serving7 import scene_pool
from hunt_out.variety18 import (
    StoryChoices,
    caption_subjects,
    coverage_highlights,
    refine_weights,
)


def story(text, name="sample"):
    n = len(text)
    return pd.DataFrame(
        {
            "story": name,
            "album": 0,
            "title": [f"title {i}" for i in range(n)],
            "text": text,
            "ts": 60 * np.arange(n),
            "var": False,
            "temp": False,
            "unique": False,
        }
    )


def picks(d, **weights):
    flags = coverage_highlights(d, d.story, {"weights": weights})
    return np.flatnonzero(flags == "Y").tolist()


def test_visible_words_vote_once_and_metadata_cannot_turn_a_landscape_into_people():
    subjects = caption_subjects(
        ["<human1>sky</human1>", "person person sky lake", "person sky", "plain"]
    )
    assert subjects.tolist() == [2, 2, 1, 0]


def test_subject_limit_promotes_another_scene_and_resets_for_each_story():
    rows = ["person"] * 4 + ["lake"] + ["extra"] * 35
    d = pd.concat([story(rows), story(rows, "next")], ignore_index=True)
    assert picks(d, person=3, lake=1) == [0, 1, 2, 4, 40, 41, 42, 44]
    d["key"] = True
    d.index = np.arange(100, 180)
    assert picks(d, person=3, lake=1) == [0, 1, 2, 4, 40, 41, 42, 44]


def test_minimum_is_filled_locally_even_if_every_candidate_is_below_threshold():
    d = pd.concat([story(["blur"] * 61), story(["plain"] * 21, "b")], ignore_index=True)
    assert picks(d, blur=-4) == [0, 1, 2, 3, 61, 62]
    d.loc[:60, "story"] = "Noise"
    assert picks(d, blur=-4) == [61, 62]
    assert picks(d.assign(story="Noise")) == []


def test_alternate_frame_bonus_and_title_deduplication_match_the_original_ranker():
    rng = np.random.default_rng(42)
    d = story(rng.choice(["plain", "face", "blink", "face blink"], 200))
    d["ts"] = rng.integers(5, 75, size=len(d)).cumsum()
    d["title"] = rng.choice(list("abcdefghijklmno"), size=len(d))
    d["var"] = rng.random(len(d)) < 0.4
    d["album"] = np.arange(len(d)) // 100
    d["temp"] = d.album == 1
    d.loc[60:72, "story"] = "Noise"
    weights = {"face": 3, "blink": -4}
    expected = scene_pool(d, weights)
    pool = StoryChoices(d, d.story)
    order = pool.ranked(pool.score(weights))
    assert pool.rows[order].tolist() == expected.idx.tolist()


def test_alternative_weights_are_fit_on_the_final_decision_with_the_supplied_targets():
    rows = ["plain", "cake"] + ["extra"] * 8
    d = pd.concat([story(rows, str(i)) for i in range(8)], ignore_index=True)
    start = {"cake": -1}
    learned = refine_weights(d.assign(key=d.text.eq("cake")), start)
    assert start == {"cake": -1}
    assert picks(d, **learned) == list(range(1, 80, 10))
    reversed_labels = refine_weights(d.assign(key=d.text.eq("plain")), start)
    assert picks(d, **reversed_labels) == list(range(0, 80, 10))
