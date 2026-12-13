"""Behavioral checks for local burst evidence and movable feast recognition."""

import numpy as np
import pandas as pd
import pytest

from hunt_out.moments20 import festive_meal, moment_support, occasion_priors
from hunt_out.variety18 import refine_weights


def test_occasion_cues_inherit_the_fitted_weight_but_can_diverge():
    start = {"rings": -1, "cheers": 4, "celebrat": 2, "candles": 1}
    prior = occasion_priors(start)
    assert prior["vows"] == -1 and "vows" not in start
    assert prior["sparklers"] == 1
    assert prior["celebration"] == 4 and "celebrat" not in prior
    d = frames((["plain", "vows"] + ["other"] * 8) * 8).reset_index(drop=True)
    d = d.assign(
        story=d.index // 10,
        album=0,
        ts=d.index * 60,
        var=False,
        temp=False,
        unique=False,
        key=d.title.eq("vows"),
    )
    learned = refine_weights(d, prior)
    assert learned["vows"] > 0 and learned["rings"] == -1


def frames(titles):
    index = np.arange(2, 2 * len(titles) + 1, 2)
    return pd.DataFrame(
        {"title": titles, "text": titles, "Caption": titles}, index=index
    )


def test_shared_evidence_scores_a_burst_without_changing_its_internal_order():
    d = frames(["sea"] * 5)
    scene = pd.Series([1, 1, 2, 2, 3], index=d.index)
    scores = pd.Series([2000, 1999.8, 2000, -2000, 2000], index=d.index)
    pooled = moment_support(d, scores, scene)
    assert pooled.index.equals(d.index)
    assert np.isfinite(pooled).all()
    assert pooled.iat[0] > pooled.iat[2] == pooled.iat[4]
    assert pooled.iat[0] - pooled.iat[1] == pytest.approx(0.2)


def test_social_cue_is_relative_and_the_face_adjustment_is_shared():
    d = frames(["portrait", "wide shot", "friends", "friends", "sunset", "sunset"])
    scene = pd.Series([1, 1, 2, 2, 3, 3], index=d.index)
    scores = pd.Series(0.0, index=d.index)
    pooled = moment_support(d, scores, scene)
    assert pooled.iat[0] > pooled.iat[1]
    assert pooled.iat[2] == pooled.iat[4]
    d.loc[d.index[0], "Caption"] = (
        '{"facial_expression": "neutral", "type": "portrait"}'
    )
    updated = moment_support(d, scores, scene)
    assert updated.iat[0] < pooled.iat[0]
    assert updated.iat[0] - pooled.iat[0] == pytest.approx(
        updated.iat[1] - pooled.iat[1]
    )
    pd.testing.assert_series_equal(pooled.iloc[2:], updated.iloc[2:])


@pytest.mark.parametrize(
    ("day", "dish"),
    [("2024-02-08", "pączek"), ("2026-02-12", "doughnuts"), ("2027-02-09", "pancakes")],
)
def test_movable_feast_needs_the_food_on_the_correct_local_day(day, dish):
    d = pd.DataFrame(
        {"timestamp": [day + "T00:15:01.100+02:00"] * 5, "text": [dish] * 5}
    )
    assert festive_meal(d)
    assert not festive_meal(d.assign(text="dinner"))
    assert not festive_meal(d.assign(timestamp="2026-02-19"))
    assert not festive_meal(d.assign(timestamp="missing"))
    d.loc[d.index[2:], "timestamp"] = "2026-02-19"
    assert not festive_meal(d)
