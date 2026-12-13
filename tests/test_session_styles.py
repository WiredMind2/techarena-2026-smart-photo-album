"""The last candidate should protect ordinary albums and multi-shot scenes."""

import numpy as np
import pandas as pd

from hunt_out.sessions import filter_inserts, session_styles, session_support


def test_recurring_evidence_counts_distinct_training_albums_only():
    rows = pd.DataFrame(
        {
            "album": [0, 0, 0, 1, 2],
            "title": "Choir",
            "Labels": "music",
            "loc": "stage",
            "story": "concert",
            "temp": True,
        }
    )
    noise = rows.assign(loc="field", story="Noise")
    data = pd.concat([rows, noise], ignore_index=True)
    known = [("stage", "music")]
    assert session_support(data[data.album != 2]) == (known, [], [])
    assert session_support(data) == (known, [("Choir", "music")], [("field", "music")])
    assert session_support(data.assign(temp=False)) == ([], [], [("field", "music")])


def test_short_template_need_not_have_many_marked_variants():
    size = np.array([8] * 8 + [12] * 12)
    heads = np.array([1.0] * 8 + [0.1] * 12)
    roles = session_styles(np.arange(20), size, heads, np.full(20, 0.125))
    np.testing.assert_array_equal(roles, heads == 1)


def test_lowercase_subjects_alone_do_not_prove_a_camera_variant():
    # Authored captions can also start with a lower-case article inside a tag.
    size = np.array([8] * 8 + [50] * 50)
    heads = np.ones(len(size))
    rates = np.where(size == 8, 0.0, 1 / 50)
    assert not session_styles(np.arange(len(size)), size, heads, rates).any()


def test_small_fragments_inherit_the_nearer_event_in_both_directions():
    sizes = np.array([1] + [8] * 8 + [2, 2, 1] + [7] * 7 + [1])
    times = np.array([0] + [1] * 8 + [3, 3, 8] + [9] * 7 + [12]) * 10000.0
    expected = times < 50000
    for first in (True, False):
        heads = np.where(expected == first, 1.0, 0.0)
        heads[sizes < 6] = 1 - heads[sizes < 6]
        np.testing.assert_array_equal(
            session_styles(times, sizes, heads, heads), expected == first
        )


def example():
    model = {
        "places": {"field": "Sports"},
        "session_support": (
            [("field", "game")],
            [("Player", "game"), ("Choir", "music")],
            [("field", "schedule")],
        ),
    }
    rows = pd.DataFrame(
        {
            "title": ["Player"] * 3 + ["Choir"] + ["Player"] * 4,
            "Labels": ["game"] * 3 + ["music"] + ["game"] * 4,
            "temp": True,
            "loc": "field",
            "var": False,
        }
    )
    return model, rows, np.full(len(rows), "event", dtype=object)


def test_only_single_unrelated_photo_is_removed():
    model, rows, ids = example()
    masked = filter_inserts(rows, ids, model)
    assert np.flatnonzero(masked == "Noise").tolist() == [3]
    assert (ids == "event").all()
    rows.loc[3, ["title", "Labels"]] = ["Calendar", "schedule"]
    assert filter_inserts(rows, ids, model)[3] == "Noise"
    rows.loc[1, ["title", "Labels"]] = ["Choir", "music"]
    np.testing.assert_array_equal(filter_inserts(rows, ids, model), ids)


def test_unfamiliar_places_titles_and_repeated_scenes_stay():
    model, rows, ids = example()
    for part in [
        rows.assign(temp=False),
        rows.assign(loc="another field"),
        rows.assign(var=rows.index == 3),
        rows.assign(var=rows.index == 4),
        rows.assign(title=rows.title.replace("Choir", "New title")),
        rows.assign(title=rows.title.mask(rows.index == 6, "Choir")),
        rows.iloc[:6],
    ]:
        before = ids[: len(part)]
        np.testing.assert_array_equal(filter_inserts(part, before, model), before)
    np.testing.assert_array_equal(filter_inserts(rows, ids, {}), ids)
    model["session_support"][0].append(("field", "music"))
    np.testing.assert_array_equal(filter_inserts(rows, ids, model), ids)
