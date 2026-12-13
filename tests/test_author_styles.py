"""Exercise both directions and the conservative fallback of style routing."""

import numpy as np
import pandas as pd

from hunt_out.authored15 import (
    author_transition,
    authored_groups,
    expressive_style,
    ranking_caption,
)
from hunt_out.serving8 import context_groups
from solution_pipeline import parse_caption


def test_ranking_caption_preserves_content_and_normalizes_json_spacing():
    raw = r'{"<GIST>":"Caf\u00e9","<MAIN_ENTITY>":{"action":"smiling"}}'
    normal = '{"<GIST>": "Café", "<MAIN_ENTITY>": {"action": "smiling"}}'
    assert ranking_caption(raw, parse_caption(raw)) == normal
    for value in [normal, "caption", "{}", "not {JSON", ""]:
        assert ranking_caption(value, parse_caption(value)) == value


def section(distinct, n=450):
    ix = np.arange(n)
    var = (ix % 20 == 0) if not distinct else np.zeros(n, dtype=bool)
    return pd.DataFrame(
        {
            "ts": ix * 5.0,
            "var": var,
            "title": [f"Photo {i}" for i in (ix if distinct else ix // 5)],
            "gist": "<Human1>A person</Human1> smiles"
            + ("" if distinct else ", waving."),
            "Caption": '{"facial_expression": "smiling"}' if distinct else "{}",
        }
    )


def joined(distinct_first):
    before = section(distinct_first)
    after = section(not distinct_first)
    after["ts"] += before.ts.iat[-1] + 7201
    return pd.concat([before, after], ignore_index=True)


def test_sustained_transition_requires_multiple_signals_and_a_break():
    for distinct_first in (True, False):
        d = joined(distinct_first)
        assert author_transition(d) == (450, distinct_first)
        assert author_transition(d.assign(ts=np.arange(len(d)) * 5.0)) is None
        assert author_transition(d.assign(var=False)) is None
        assert author_transition(d.assign(gist="A frame, at sunset.")) is None
        assert author_transition(d.assign(title="same")) is None
        assert author_transition(d.iloc[200:]) is None


def test_repeated_titles_need_positive_grammar_evidence():
    frame = section(True)
    frame["title"] = section(False).title
    assert expressive_style(frame, 0.2)
    assert not expressive_style(frame.iloc[:40], 0.2)
    assert not expressive_style(frame.assign(Caption=""), 0.2)
    assert not expressive_style(frame.assign(gist="", Caption=""), 0.2)
    assert not expressive_style(frame.assign(var=True), 0.2)
    assert not expressive_style(section(False), 0.2)


def test_both_sections_have_to_agree_before_the_split_is_applied():
    raw = joined(True).assign(
        POI="venue", POI_cat="PARK", loc="park", temp=False, unique=False
    )
    model = {"places": {}}
    ids = np.full(len(raw), "s0", dtype=object)
    d = raw.copy()
    out = authored_groups(d, ids, model)
    assert d.unique.iloc[:450].all() and not d.unique.iloc[450:].any()
    assert out[0].startswith("0_") and out[-1].startswith("1_")
    assert out[450] == "Noise"

    # If the second half looks templated, the proposed split conflicts
    # with its inferred style. The first section must not keep its provisional flags.
    raw.loc[450:, "var"] = np.arange(450) % 4 == 0
    assert author_transition(raw) == (450, True)
    second = raw.iloc[450:].reset_index(drop=True)
    context_groups(second, ids[450:], model)
    assert second.temp.all()
    expected = raw.copy()
    result = context_groups(expected, ids, model)
    actual = raw.copy()
    np.testing.assert_array_equal(authored_groups(actual, ids, model), result)
    pd.testing.assert_frame_equal(actual, expected)
