"""Sensitivity check on concatenated held-out albums. No paired album enters training."""

import gc
import time

import build7
import build9
import cv7
import numpy as np
import pandas as pd
import train7
import train9
from local_score import INPUT_COLUMNS, score_album
from threadpoolctl import threadpool_limits


def combine(first, second):
    # Leave the first event history alone. Put the second in a later year,
    # retaining time of day, subsecond deltas and the original UTC offset.
    later = second.copy()
    end = pd.Timestamp(first.timestamp.iat[-1])
    start = pd.Timestamp(later.timestamp.iat[0])
    years = max(1, end.year - start.year + 1)
    shift = pd.Timedelta(days=years * 365)
    later["timestamp"] = [
        (pd.Timestamp(v) + shift).isoformat() for v in later.timestamp
    ]
    elapsed = (pd.Timestamp(later.timestamp.iat[0]) - end).total_seconds()
    assert elapsed > 7200
    later.loc[later.index[0], "Gap_from_prev"] = f"{round(elapsed / 3600)}h"
    later["story_id"] = later.story_id.where(
        later.story_id == "Noise", "next_" + later.story_id
    )
    pair = pd.concat([first, later], ignore_index=True)
    pair["event_id"] = [f"evt_{i:06d}" for i in range(1, len(pair) + 1)]
    return pair


def run(*, source=build9.source, fit_choice=train9.fit, version="9", label="mixed"):
    albums = train7.albums()
    current = cv7.implementation(source)
    previous = cv7.implementation(build7.source)
    entries = []
    start = time.monotonic()
    for fold, test in enumerate(np.array_split(np.arange(len(albums)), 5)):
        train = [df for j, df in enumerate(albums) if j not in test]
        new = cv7.fit(current, train, fit_choice)
        old = previous.__new__(previous)
        old.__dict__.update(vars(new))
        groups = [[], []]
        for i in test:
            a = albums[i]
            seconds, valid = train7.sp._parse_timestamps(a.timestamp)
            assert valid.all()
            x = train7.serve.photo_context(
                a,
                train7.sp.resolve_columns(a),
                seconds * 1e-9,
                new.choice_model["suffixes"],
            )
            groups[int(x.temp.iat[0])].append(i)
        for i, j in zip(*groups):
            album = combine(albums[i], albums[j])
            record = {"fold": fold, "left": i, "right": j}
            for name, pipe in [("context", old), (label, new)]:
                predicted = pipe.process_album(album[INPUT_COLUMNS].copy())
                assert pipe.choice_active and np.array_equal(
                    predicted.event_id, album.event_id
                )
                record.update(
                    {
                        name + "_" + k: 100 * v
                        for k, v in score_album(predicted, album).items()
                    }
                )
            entries.append(record)
        print(
            "fold",
            fold,
            "pairs",
            len(entries),
            "seconds",
            round(time.monotonic() - start, 1),
            flush=True,
        )
        del old, new, pipe
        gc.collect()
    out = train7.ROOT / "eval_out" / "choice"
    out.mkdir(parents=True, exist_ok=True)
    stats = pd.DataFrame(entries)
    stats.to_csv(out / f"paired{version}.csv", index=False)
    print(stats.iloc[:, 3:].mean().round(3).to_dict())
    delta = stats[label + "_total"] - stats.context_total
    print(
        "mean gain",
        round(delta.mean(), 3),
        "wins",
        int((delta > 0).sum()),
        "/",
        len(stats),
    )


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        run()
