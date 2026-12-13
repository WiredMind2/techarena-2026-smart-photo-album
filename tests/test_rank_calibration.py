"""A cue must have repeated evidence across training stories before it limits picks."""

import numpy as np
import pandas as pd

from hunt_out.calibration17 import diversify_repeats, learn_limits


def make_story(name, words):
    return pd.DataFrame(
        {
            "id7": name,
            "text": words,
            "rank7": np.arange(len(words)),
            "score7": 1.0,
            "goal7": 4,
        }
    )


def test_rare_cue_and_an_accepted_exception_prevent_a_limit():
    sample = make_story("event", ["song"] * 3 + ["cheer"]).assign(
        key=[True, True, False, True]
    )
    four = pd.concat([sample] * 4, ignore_index=True)
    assert learn_limits(four, ["song"]) == {}
    five = pd.concat([four, sample], ignore_index=True)
    assert learn_limits(five, ["song"]) == {"song": 2}
    five.loc[2, "key"] = True
    assert learn_limits(five, ["song"]) == {}


def test_no_limit_from_low_quality_or_post_quota_rejections():
    sample = make_story("event", ["song"] * 3 + ["instrument"]).assign(
        key=[True, True, False, True]
    )
    samples = pd.concat([sample] * 8, ignore_index=True)
    assert learn_limits(samples.assign(goal7=2), ["song"]) == {}
    samples.loc[samples.rank7 == 2, "score7"] = -3
    assert learn_limits(samples, ["song"]) == {}


def test_repetitions_are_replaced_locally_while_preserving_counts():
    a = make_story("first", ["song"] * 3 + ["cloud", "friends", "dancing"])
    b = make_story("second", ["song"] * 5)
    c = make_story("third", ["sky", "song", "song", "dog", "tent"])
    t = pd.concat([a, b, c], ignore_index=True)
    t.index = np.arange(1, 2 * len(t), 2)
    p = np.array([1.0, 1.0, 1.0, 0.21, 0.42, 0.75] + [1.0, 1.0, 1.0, 0.75, 0.1] * 2)
    keep = pd.Series(p >= 0.5, index=t.index)
    result = diversify_repeats(t, p, keep, {"song": 2})
    np.testing.assert_array_equal(
        result.iloc[:6], [True, True, False, False, True, True]
    )
    pd.testing.assert_series_equal(result.iloc[6:], keep.iloc[6:])
    pd.testing.assert_series_equal(
        result.groupby(t.id7).sum(), keep.groupby(t.id7).sum()
    )
    assert diversify_repeats(t, p, keep, {}) is keep
    pd.testing.assert_series_equal(
        result, diversify_repeats(t.assign(key=~keep), p, keep, {"song": 2})
    )
