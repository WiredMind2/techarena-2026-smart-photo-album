"""The deployed topic and burst selectors only observe the current album."""

import numpy as np
import pandas as pd

from hunt_out.bursts14 import burst_adjustment
from hunt_out.topics14 import topic_choices, topic_distribution, topic_features


def story(name, text):
    return pd.DataFrame(
        {
            "id7": name,
            "rank7": np.arange(len(text)),
            "size7": len(text),
            "goal7": 4,
            "text": text,
        }
    )


def test_selector_prefers_fresh_subject_and_stops_at_quota():
    # A projection which puts "selfie" and "lake" in separate topics.
    a = story("a", ["selfie"] * 4 + ["lake", "lake"])
    b = story("b", ["lake"] * 3 + ["selfie", "lake"])
    x = topic_features(a)
    diff = x[0] - x[4]
    proj = np.stack([diff, -diff], axis=1)
    param = ((proj, np.zeros(2)), (np.eye(2) * 20, np.zeros(2)))
    chosen = topic_choices(a, [param])
    assert chosen[0] < 0.13
    assert chosen[1] > 0.87
    assert chosen.sum() <= 1 + 1e-6
    mixed = pd.concat([b, a], ignore_index=True)
    mixed["key"] = mixed.rank7 < 4
    both = topic_choices(mixed, [param])
    np.testing.assert_allclose(both[-3:], chosen)
    assert both[0] > 0.99
    mixed["key"] = ~mixed.key
    np.testing.assert_allclose(topic_choices(mixed, [param]), both)


def test_topic_posterior_stays_normalized_for_large_inputs():
    projected = topic_distribution(
        np.array([[1000, -1000], [0, 0]], np.float32),
        [(np.eye(2), np.zeros(2)), (np.eye(2), np.zeros(2))],
    )
    assert np.isfinite(projected).all()
    np.testing.assert_allclose(projected, [[1, 0], [0.5, 0.5]])


def test_burst_scores_are_aligned_and_leave_singletons_alone():
    t = pd.DataFrame(
        {"title": ["Blurry thumb", "Group hug", "Sunset", "Blurred"]},
        index=[2, 5, 9, 13],
    )
    t["text"] = t.title.str.lower()
    scene = pd.Series([1, 1, 2, 3], index=t.index)
    raw = pd.Series([0.0, 0.0, 1.0, 0.5], index=t.index)
    actual = burst_adjustment(t, raw, scene)
    assert actual.index.equals(raw.index)
    assert actual.at[5] > actual.at[2]
    pd.testing.assert_series_equal(actual.iloc[2:], raw.iloc[2:])
    pd.testing.assert_series_equal(
        actual.iloc[:2], burst_adjustment(t.iloc[:2], raw.iloc[:2], scene.iloc[:2])
    )


def test_repeated_shots_add_evidence_but_discount_an_isolated_outlier():
    t = pd.DataFrame({"title": ["Tree"] * 5, "text": ["tree"] * 5})
    scene = pd.Series([0, 1, 1, 2, 2])
    raw = pd.Series([1.0, 1.0, 1.0, 1.0, -1.0])
    actual = burst_adjustment(t, raw, scene)
    assert actual.at[1] > actual.at[0]
    assert actual.at[3] < actual.at[1]
