"""Guard grouping by caption style and comparisons among the same story's scenes."""

import json

import numpy as np
import pandas as pd

from hunt_out.conditional13 import (
    campsite_interiors,
    marginal_choices,
    seasonal_activity,
)
from hunt_out.expressive import expressive_features, incidental_documents
from hunt_out.relation12 import (
    compare_scenes,
    earlier_scenes,
    relation_features,
    relation_position,
)
from hunt_out.serving7 import burst_features, scene_pool
from hunt_out.venue11 import (
    caption_shape,
    caption_shapes,
    event_content,
    separate_activities,
    venue_type,
)


def weather(value):
    return json.dumps({"<SCENE>": {"weather": value}})


def album(n=40):
    return pd.DataFrame(
        {
            "album": 0,
            "story": "s",
            "ts": np.arange(n) * 100.0,
            "temp": False,
            "var": False,
            "unique": False,
            "title": [f"View {i}" for i in range(n)],
            "gist": "The room looks bright.",
            "loc": "hall",
            "Labels": "scenery",
            "Caption": weather("sunny"),
            "text": "a view of the room",
        }
    )


def test_caption_signature_omits_the_subject_and_location_but_keeps_the_style():
    x = album(6)
    x.loc[:1, "story"] = "Noise"
    x.loc[:1, "gist"] = (
        "<Plant1>A rose</Plant1> fills the frame in hall, seen from above."
    )
    expected = caption_shape(
        "<Goods1>A book</Goods1> fills the frame in kitchen, on a table.", "kitchen"
    )
    assert caption_shapes(x) == [expected]
    x.loc[2, "gist"] = x.gist.iat[0]
    assert not caption_shapes(x)


def test_restoring_event_content_needs_strong_album_evidence_and_a_nearby_event():
    x = album(60)
    x.loc[:5, "gist"] = "An insert"
    ids = np.where((x.index < 6) | (x.index == 20) | (x.index == 59), "Noise", "s")
    x.loc[59, "ts"] += 5000
    opts = {"caption_shapes": ["An insert"]}

    def run(model):
        return event_content(x, ids, model, False, [False] * len(x), False)

    assert np.flatnonzero(~run(opts)).tolist() == [0, 1, 2, 3, 4, 5, 59]
    np.testing.assert_array_equal(run({}), ids != "Noise")
    x.loc[6:20, "gist"] = "An insert"
    np.testing.assert_array_equal(run(opts), ids != "Noise")


def test_weather_needs_one_sustained_change_and_two_supported_sessions():
    x = album(20)
    x.loc[10:, "Caption"] = weather("windy")
    ids = x.story.to_numpy()
    result = separate_activities(x, ids)
    assert len(set(result)) == 2 and result[9] != result[10]
    for value in [None, "unknown", "", "sunny", []]:
        x.loc[10:, "Caption"] = weather(value)
        np.testing.assert_array_equal(separate_activities(x, ids), ids)
    x.loc[10:15, "Caption"] = weather("windy")
    np.testing.assert_array_equal(separate_activities(x, ids), ids)


def test_meal_and_performance_can_overlap_but_a_few_snacks_do_not_split_an_event():
    x = album(60)
    x.loc[::3, "loc"] = "food stand"
    x.loc[::3, "Labels"] = "food"
    x.loc[1::3, "Labels"] = "performance"
    ids = x.story.to_numpy()
    out = separate_activities(x, ids)
    assert (out[::3] == "s_meal").all() and (out[1::3] == "s").all()
    x.loc[18::3, "loc"] = "audience"
    np.testing.assert_array_equal(separate_activities(x, ids), ids)


def test_swim_requires_activity_not_only_a_beach_caption():
    def classify(action):
        return venue_type(
            "Beach Outing",
            ["Swimming at the beach"] * 20,
            ["Wading in"] * 20,
            ["activity"] * action + ["scenery"] * (20 - action),
            ["BEACH"] * 20,
        )

    assert classify(10) == "Swimming"
    assert classify(2) == "Beach Outing"


def test_document_cleanup_is_local_to_rare_sessions_and_leaves_short_events_alone():
    x = album(25)
    x.loc[4:5, "title"] = "Ticket"
    x.loc[5, "ts"] = x.ts.iat[4] + 2
    ids = x.story.to_numpy()
    np.testing.assert_array_equal(incidental_documents(x, ids), ids)
    x["unique"] = True
    assert np.flatnonzero(incidental_documents(x, ids) == "Noise").tolist() == [4, 5]
    np.testing.assert_array_equal(incidental_documents(x.iloc[:8], ids[:8]), ids[:8])
    x.loc[2:9, "title"] = "Receipt"
    np.testing.assert_array_equal(incidental_documents(x, ids), ids)


def test_expression_features_can_use_structured_fields_without_a_title_cue():
    x = album(8)
    x.loc[0, "Caption"] = json.dumps(
        {"<MAIN_ENTITY>": {"<Human1>": {"facial_expression": "wide grin"}}}
    )
    base, *_ = burst_features(x, 46)
    features = expressive_features(x, base)
    assert features.facepos.sum() == features.facepos.iat[0] == 1
    assert not features.thappy.any()


def test_relation_selector_is_invariant_to_other_stories_and_to_label_columns():
    a = album(40)
    b = album(44).assign(story="b", text="friend laughing in a portrait")
    frame = scene_pool(pd.concat([a, b], ignore_index=True), {})
    i, refs, active = earlier_scenes(frame)
    assert refs.shape == (len(i), 14)
    assert np.all((refs < i[:, None]) == active)
    assert np.all(frame.id7.to_numpy()[refs] == frame.id7.to_numpy()[i, None])
    rng = np.random.default_rng(4)

    def layer(n, m):
        return (
            rng.normal(0, 0.1, (n, m)).astype("f"),
            rng.normal(0, 0.1, m).astype("f"),
        )

    raw = relation_features(frame).shape[1]
    aux = relation_position(frame).shape[1]
    model = [
        (
            (layer(raw, 5), layer(5, 3)),
            (layer(9, 6), layer(6, 4)),
            (layer(aux + 3 + 4 * 4, 6), layer(6, 1)),
        )
    ]
    result = compare_scenes(frame, model)
    assert np.all((result > 0) & (result < 1))
    other = scene_pool(b, {}).assign(key=True, story_type="unknown")
    chosen = frame.story.to_numpy()[i] == "b"
    assert chosen.sum() == 41
    np.testing.assert_allclose(result[chosen], compare_scenes(other, model), atol=1e-6)


def test_snow_sport_override_needs_evidence_beyond_the_place_or_a_spectator():
    def decide(title, label, place="SKI_RESORT"):
        return seasonal_activity(
            "Mountain Hiking", [title] * 40, ["Snow"] * 40, [label] * 40, [place] * 40
        )

    assert decide("Walking to the lodge", "scenery") == "Mountain Hiking"
    assert decide("Watching the skiing", "gathering") == "Mountain Hiking"
    assert decide("Skiing along a track", "action", "LAKE") == "Skiing"
    assert (
        decide("Crowd at the bonfire", "festival", "BEACH")
        == "Traditional Festival Celebration"
    )


def test_fireworks_alone_do_not_turn_a_concert_into_a_festival():
    def decide(festival_count, shots):
        return seasonal_activity(
            "Concert / Live Show",
            ["Fireworks on the square"] * shots + ["Live band"] * (40 - shots),
            ["Audience"] * 40,
            ["festival"] * festival_count + ["performance"] * (40 - festival_count),
            ["SQUARE"] * 40,
        )

    assert decide(0, 5) == decide(12, 1) == "Concert / Live Show"
    assert decide(8, 5) == "Traditional Festival Celebration"


def test_only_bridge_one_campsite_with_support_on_both_sides():
    x = album(5).assign(POI="Lake", POI_cat="CAMPSITE", ts=np.arange(5) * 2400.0)
    supported = np.array([False, True, False, True, False])
    assert campsite_interiors(x, supported).tolist() == [False, True, True, True, False]
    for column, value in [("POI", "Hill"), ("POI", "-"), ("POI_cat", "CAFE")]:
        other = x.copy()
        other.loc[2, column] = value
        assert not campsite_interiors(other, supported)[2]
    x.loc[3:, "ts"] += 7200
    assert not campsite_interiors(x, supported)[2]


def test_stopping_at_the_quota_does_not_recycle_mass_into_later_predictions():
    t = pd.DataFrame(
        {
            "rank7": [*range(5), *range(6)],
            "size7": [5] * 5 + [6] * 6,
            "goal7": [4] * 5 + [5] * 6,
        }
    )
    rows, *_ = earlier_scenes(t)

    def half(ix, past):
        assert np.all(past[:, :3] == 1)
        return np.full(len(ix), 0.5)

    p = marginal_choices(t, rows, half)
    np.testing.assert_allclose(p, [0.5, 0.25, 0.5, 0.5, 0.375])


def test_decisions_beyond_the_input_window_still_count_toward_the_limit():
    t = pd.DataFrame({"rank7": np.arange(80), "size7": 80, "goal7": 15})
    rows, *_ = earlier_scenes(t)
    p = marginal_choices(t, rows, lambda i, past: np.ones(len(i)))
    assert np.flatnonzero(p).tolist() == list(range(12))
