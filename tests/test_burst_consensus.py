"""Agreement must be local, aligned by frame, and insensitive to repeated words."""

import numpy as np
import pandas as pd

from hunt_out.consensus19 import burst_consensus


def example():
    return pd.DataFrame(
        {
            "album": 0,
            "scene": [1, 1, 1, 2, 2, 3],
            "gist": ["<Human1>", "<Human3>", "<Tree1>", "", "", ""],
            "Caption": ["blue sky", "blue sky", "blue", "red", "green", "blue sky"],
        },
        index=[12, 5, 27, 9, 15, 31],
    )


def test_consensus_prefers_common_details_and_subjects_within_the_same_burst():
    d = example()
    result = burst_consensus(d, d.scene)
    assert result.index.equals(d.index)
    assert result.at[12] == result.at[5] > result.at[27]
    assert result.at[9] == result.at[15] == result.at[31]
    assert result[d.scene == 1].mean() > result[d.scene == 2].mean()
    d.at[5, "Caption"] = "blue sky sky sky"
    pd.testing.assert_series_equal(result, burst_consensus(d, d.scene))
    shuffled = d.iloc[::-1]
    np.testing.assert_allclose(
        result, burst_consensus(shuffled, shuffled.scene).loc[result.index]
    )


def test_identical_or_single_frames_do_not_invent_an_advantage():
    d = example().iloc[:3].assign(gist="<Human1>", Caption="common")
    np.testing.assert_array_equal(burst_consensus(d, d.scene), np.zeros(3))
    only = d.iloc[:1]
    np.testing.assert_array_equal(burst_consensus(only, only.scene), [0.0])
