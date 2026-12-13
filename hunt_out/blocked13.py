"""Challenge the selected model on blocks of albums with similar places or dates."""

import argparse
import gc
from collections import defaultdict

import build7
import build10
import build12
import build13
import cv7
import numpy as np
import pandas as pd
import train7
from local_score import INPUT_COLUMNS, score_album
from threadpoolctl import threadpool_limits


def groups(albums, by):
    if by == "quarter":
        splits = defaultdict(list)
        for i, album in enumerate(albums):
            splits[pd.Timestamp(album.timestamp.iat[0]).quarter].append(i)
        return sorted(splits.items())
    field = {"latitude": "lat", "longitude": "lng"}[by]
    values = [pd.to_numeric(a[field], errors="coerce").median() for a in albums]
    order = np.argsort(values, kind="stable")
    return enumerate(np.array_split(order, 5), start=1)


def run(by):
    albums = train7.albums()
    models = {
        "context": cv7.implementation(build7.source),
        "sessions": cv7.implementation(build10.source),
        "relations": cv7.implementation(build12.source),
        "sequence": cv7.implementation(build13.source),
    }
    records = []
    for f, held in groups(albums, by):
        train = [a for i, a in enumerate(albums) if i not in held]
        current = cv7.fit(models["sequence"], train, build13.fit)
        # The older selectors use only their own subset of the same fitted components.
        # Every model has the CV loader that refuses deployed artifacts.
        pipes = {}
        for name, cls in models.items():
            pipe = cls.__new__(cls)
            pipe.__dict__.update(vars(current))
            pipes[name] = pipe
        for i in held:
            a = albums[i]
            row = {"fold": f, "album": i}
            for name, pipe in pipes.items():
                pred = pipe.process_album(a[INPUT_COLUMNS].copy())
                assert pipe.choice_active and np.array_equal(pred.event_id, a.event_id)
                scores = score_album(pred, a)
                row[name] = 100 * scores["total"]
                if name == "sequence":
                    row.update({k: 100 * v for k, v in scores.items() if k != "total"})
            records.append(row)
        print(
            by,
            f,
            "held out",
            len(held),
            pd.DataFrame(records[-len(held) :])[list(models)].mean().round(4).to_dict(),
            flush=True,
        )
        del pipe, pipes, current
        gc.collect()
    stats = pd.DataFrame(records)
    assert stats.album.nunique() == len(albums) == len(stats)
    print("Album means", stats.iloc[:, 2:].mean().round(4).to_dict())
    out = train7.ROOT / "eval_out" / "choice"
    out.mkdir(parents=True, exist_ok=True)
    stats.to_csv(out / f"blocked13_{by}.csv", index=False)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--by", choices=["quarter", "latitude", "longitude"], required=True)
    with threadpool_limits(limits=1):
        run(ap.parse_args().by)
