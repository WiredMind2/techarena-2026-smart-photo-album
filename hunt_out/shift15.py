"""Stress-test boundaries between two non-templated caption styles.

These combinations and overlapping excerpts reuse the same withheld sources.
They describe sensitivity to changes in composition, not independent observations.
"""

import gc
import json
from itertools import permutations

import build14
import build15
import cv7
import numpy as np
import paired9
import pandas as pd
import train7
from local_score import INPUT_COLUMNS, score_album
from threadpoolctl import threadpool_limits

from hunt_out.authored15 import author_transition, expressive_style


def excerpts(a, count):
    seconds = train7.sp._parse_timestamps(a.timestamp)[0] * 1e-9
    breaks = np.flatnonzero(np.diff(seconds) > 7200) + 1
    if not len(breaks):
        return []
    cuts = sorted(
        {
            int(breaks[np.abs(breaks - len(a) * i / count).argmin()])
            for i in range(1, count)
        }
    )
    return [
        a.iloc[part].reset_index(drop=True)
        for part in np.split(np.arange(len(a)), cuts)
        if len(part)
    ]


def photo_context(album, suffixes):
    seconds = train7.sp._parse_timestamps(album.timestamp)[0] * 1e-9
    return train7.serve.photo_context(
        album, train7.sp.resolve_columns(album), seconds, suffixes
    )


def extra_route(d):
    quick = d.ts.diff().lt(46)
    mobile = (
        d.title.ne(d.title.shift())[quick].mean()
        if quick.sum() >= 0.2 * len(d)
        else d.title.nunique() / len(d)
    )
    return author_transition(d) is not None or (
        mobile <= 0.45 and expressive_style(d, mobile)
    )


def compare(a, old, new):
    scores = []
    for pipe in (old, new):
        result = pipe.process_album(a[INPUT_COLUMNS].copy())
        assert pipe.choice_active and np.array_equal(result.event_id, a.event_id)
        scores.append(100 * score_album(result, a)["total"])
    return scores


def formatting(a, old, new):
    """Measure the effect of changing JSON whitespace and escaping alone."""
    base = a[INPUT_COLUMNS].copy()
    compact = base.copy()
    compact["Caption"] = compact.Caption.map(
        lambda raw: json.dumps(json.loads(raw), separators=(",", ":"))
    )
    fields = ["event_id", "story_id", "story_type", "key_photo"]
    changes = []
    for pipe in (old, new):
        regular = pipe.process_album(base.copy())
        assert pipe.choice_active
        formatted = pipe.process_album(compact.copy())
        assert pipe.choice_active
        pd.testing.assert_series_equal(compact.Caption, formatted.Caption)
        changes.append(int((regular.key_photo != formatted.key_photo).sum()))
        if pipe is new:
            pd.testing.assert_frame_equal(regular[fields], formatted[fields])
    return changes


def run():
    albums = train7.albums()
    data, _ = train7.training_data(albums)
    plain = set(data.album[~data.temp & ~data.unique])
    rare = set(data.album[data.unique])
    previous = cv7.implementation(build14.source)
    current = cv7.implementation(build15.source)
    records = []
    formatting_changes = np.zeros(2, dtype=int)
    for f, held in enumerate(np.array_split(np.arange(len(albums)), 5)):
        train = [a for i, a in enumerate(albums) if i not in held]
        new = cv7.fit(current, train, build14.fit)
        old = previous.__new__(previous)
        old.__dict__.update(vars(new))
        suffixes = new.choice_model["suffixes"]

        def check(kind, a, first, second, old=old, new=new, suffixes=suffixes, f=f):
            triggered = extra_route(photo_context(a, suffixes))
            # Score every cross-style pair. In the controls count possible changes
            # and verify any triggers through both complete pipelines.
            scores = (
                compare(a, old, new)
                if triggered or kind in {"pair", "half"}
                else (np.nan, np.nan)
            )
            records.append((f, kind, first, second, len(a), triggered, *scores))

        for i in held:
            if i not in plain | rare:
                continue
            if i in rare:
                formatting_changes += formatting(albums[i], old, new)
            for n in (2, 3, 4):
                for j, part in enumerate(excerpts(albums[i], n)):
                    check("distinct" if i in rare else "repeated", part, i, j)
        for i, j in permutations(held, 2):
            if i in plain and j in plain:
                check("control", paired9.combine(albums[i], albums[j]), i, j)
            if (i in rare and j in plain) or (j in rare and i in plain):
                check("pair", paired9.combine(albums[i], albums[j]), i, j)
                left = excerpts(albums[i], 2)[-1]
                right = excerpts(albums[j], 2)[0]
                check("half", paired9.combine(left, right), i, j)
        print("fold", f, "cases", len(records), flush=True)
        del check, old, new
        gc.collect()
    rows = pd.DataFrame(
        records,
        columns=[
            "fold",
            "kind",
            "first",
            "second",
            "size",
            "trigger",
            "topics",
            "adaptive",
        ],
    )
    print("Compact JSON changed picks (topics, adaptive)", formatting_changes.tolist())
    rows["gain"] = rows.adaptive - rows.topics
    print(
        rows.groupby("kind")
        .agg(
            cases=("first", "size"),
            triggers=("trigger", "sum"),
            scored=("gain", "count"),
            before=("topics", "mean"),
            after=("adaptive", "mean"),
            minimum_gain=("gain", "min"),
        )
        .round(4)
        .to_string()
    )
    out = train7.ROOT / "eval_out" / "choice"
    out.mkdir(parents=True, exist_ok=True)
    rows.to_csv(out / "shift15.csv", index=False)


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        run()
