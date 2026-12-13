"""Coverage of mixed-style routing, noise handling, and the semantic student."""

import numpy as np
import pandas as pd

from hunt_out import serving9


def sections():
    blocks = np.repeat(np.arange(4), 18)
    repeated = blocks % 2 == 1
    return pd.DataFrame(
        {
            "ts": 10000.0 * blocks + 5.0 * np.arange(len(blocks)),
            "title": [str((k // 3) % 6) for k in range(len(blocks))],
            "gist": np.where(
                repeated, "<Human1>a person</Human1> dances", "An original scene"
            ),
            "var": repeated & (np.arange(len(blocks)) % 3 != 0),
            "temp": True,
            "unique": False,
            "album": 0,
            "loc": "dance venue",
            "POI": "studio",
            "POI_cat": "DANCE_STUDIO",
            "text": "dancing",
            "Labels": "portrait",
            "Caption": "{}",
        }
    )


def test_mixed_sections_keep_original_order_and_disjoint_stories():
    d = sections()
    expected = np.repeat([False, True, False, True], 18)
    np.testing.assert_array_equal(serving9.mixed_sections(d), expected)
    raw = np.array(["base"] * len(d))
    ids = serving9.context_groups(d, raw, {"places": {"dance venue": "Dance Activity"}})
    np.testing.assert_array_equal(d.temp, expected)
    assert "Noise" not in ids and len(set(ids)) == 4
    for k in range(0, len(d), 18):
        assert (ids[k : k + 18] == ids[k]).all()


def test_mixed_detector_requires_multiple_independent_events_in_each_style():
    d = sections()
    d.loc[:17, "gist"] = "<Human1>a person</Human1> dances"
    d.loc[:17, "var"] = True
    assert serving9.mixed_sections(d) is None


def test_an_offsite_insert_does_not_extend_a_workout():
    d = sections().iloc[:12].copy()
    d.loc[0:1, "POI"] = "office"
    d.loc[2, "POI"] = "-"
    ids = np.repeat("event", len(d))
    for kind in ["Gym Workout", "Mountain Hiking"]:
        out = serving9.remove_gym_outliers(d, ids, {"places": {"dance venue": kind}})
        assert np.flatnonzero(out == "Noise").tolist() == (
            [0, 1] if kind == "Gym Workout" else []
        )
    assert (ids == "event").all()


class Encoder:
    def transform(self, captions):
        return np.ones((len(captions), 1))


class ConstantStudent:
    def predict(self, x):
        return np.ones(len(x))


class FrameRanker:
    def decision_function(self, x):
        return np.arange(len(x), dtype=float)


def test_flat_semantic_score_keeps_one_per_story_and_drops_noise():
    m = {"semantic": (Encoder(), ConstantStudent()), "rare_ranker": FrameRanker()}
    d = sections().iloc[:12].copy().assign(unique=True)
    ids = np.array(["one"] * 6 + ["Noise"] * 2 + ["two"] * 4)
    out = serving9.highlighted(d, ids, m)
    np.testing.assert_array_equal(np.flatnonzero(out == "Y"), [5, 11])
    np.testing.assert_array_equal(
        serving9.highlighted(d, np.repeat("Noise", len(d)), m), np.repeat("-", len(d))
    )


def test_rare_and_common_paths_recombine_at_original_indices():
    m = {
        "semantic": (Encoder(), ConstantStudent()),
        "rare_ranker": FrameRanker(),
        "weights": {},
    }
    d = sections().iloc[:12].copy()
    d.loc[::2, "unique"] = True
    d["var"] = True
    ids = np.where(d.unique, "a", "b")
    ids = np.array(["Noise" if j == 3 else s for j, s in enumerate(ids)])
    out = serving9.highlighted(d, ids, m)
    assert out[3] == "-" and out[10] == "Y" and out[11] == "Y"
    assert (out == "Y").sum() == 2
