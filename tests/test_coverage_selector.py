"""Behavior at the boundary between album routing, grouping, and coverage decisions."""

import numpy as np
import pandas as pd

from hunt_out import serving7, serving8


def frame(titles, seconds=60.0):
    n = len(titles)
    return pd.DataFrame(
        {
            "album": 0,
            "title": titles,
            "gist": "A view of the room",
            "text": "a view of the room",
            "ts": np.arange(n) * seconds,
            "Labels": "object",
            "loc": "hall",
            "POI": "hall",
            "POI_cat": "MUSEUM",
            "temp": False,
            "var": False,
            "unique": False,
        }
    )


def test_title_changes_inside_bursts_separate_the_two_caption_styles():
    # The same high ratio of distinct titles can occur with or without camera variations.
    a = frame([str(i) for i in range(60)], 4)
    b = a.copy()
    b.loc[1::3, "title"] = b.loc[::3, "title"].to_numpy()
    b.loc[:2, "var"] = True
    base = np.repeat("a", 60)
    for x in (a, b):
        assert x.title.nunique() > len(x) * 0.6
        serving8.context_groups(x, base, {"places": {}})
    assert a.unique.all() and not b.unique.any()


def test_lowercase_tagged_subjects_do_not_erase_an_event():
    x = frame([str(j // 4) for j in range(20)])
    x.loc[:13, "gist"] = "<Human1>a person</Human1> is dancing"
    ids = serving8.context_groups(x, np.repeat("a", len(x)), {"places": {}})
    assert len(set(ids)) == 1 and ids[0] != "Noise"


def test_missing_locations_recovered_locally_and_unseen_places_kept():
    x = frame(["dance"] * 10 + ["exhibition"] * 11)
    x["var"] = True
    x.loc[10:, "loc"] = "annex"
    x.loc[[2, 4, 15], "loc"] = ""
    base = np.array(["a"] * 10 + ["b"] * 11)
    model = {"places": {"hall": "Dance Activity"}}
    ids = serving8.context_groups(x, base, model)
    assert x["loc"].iloc[[2, 4, 15]].tolist() == ["hall", "hall", "annex"]
    assert "Noise" not in ids and len(set(ids)) == 2
    assert ids[4] != ids[15] and ids[4] == ids[0] and ids[15] == ids[-1]
    assert model["places"] == {"hall": "Dance Activity"}


def test_short_insert_is_context_dependent():
    x = frame(["hike"] * 26)
    x["var"] = True
    x.loc[[0, 12, 14], "var"] = False
    base = np.repeat("a", len(x))

    def run(category):
        return serving8.context_groups(x.copy(), base, {"places": {"hall": category}})

    assert np.flatnonzero(run("Mountain Hiking") == "Noise").tolist() == [12, 13]
    assert "Noise" not in run("Gym Workout")


def pools():
    a = frame([str(i // 8) for i in range(40)]).assign(story="a")
    b = frame([str(i // 8) for i in range(48)]).assign(story="b")
    return serving7.scene_pool(pd.concat([a, b], ignore_index=True), {})


class Half:
    def predict_proba(self, X):
        assert np.isfinite(X).all()
        return np.full((len(X), 2), 0.5)


def test_ending_a_history_does_not_assign_its_probability_to_later_choices():
    t = pools()
    out = serving8.sequence_probabilities(
        t, serving7.scene_features(t), serving8.roles8(t), Half()
    )
    # With room for one more, getting to the fifth pick requires rejecting the fourth.
    # With room for two, the sixth can be reached via three of the four previous outcomes.
    np.testing.assert_allclose(out, [1, 1, 1, 0.5, 0.25, 1, 1, 1, 0.5, 0.5, 0.375])


def test_sequence_state_uses_only_decisions_before_the_current_candidate():
    t = pools()

    def get_features(z, past):
        return serving8.history_features(
            z, serving7.scene_features(z), serving8.roles8(z)
        )(np.array([4]), past)

    p = np.array([[True, True, True, False, False, False]])
    X = get_features(t.assign(key=False), p)
    p[:, 4:] = True
    np.testing.assert_array_equal(X, get_features(t.assign(key=True), p))
    p[:, 3] = True
    assert np.any(X != get_features(t, p))


def test_lower_bound_includes_a_distant_candidate_only_when_needed():
    class Weak:
        def predict_proba(self, X):
            return np.tile([0.95, 0.05], (len(X), 1))

    model = {k: Weak() for k in ("layer", "roles", "joined", "sequence")}
    model["weights"] = {}
    x = frame([str(i // 12) for i in range(72)])
    flags = serving8.highlighted(x, np.repeat("activity", len(x)), model)
    np.testing.assert_array_equal(np.flatnonzero(flags == "Y"), [11, 23, 35, 47])
    np.testing.assert_array_equal(
        serving8.highlighted(x, np.repeat("Noise", len(x)), {}), np.repeat("-", 72)
    )
