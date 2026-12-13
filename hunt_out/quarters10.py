"""Hold out all albums starting in the same calendar quarter together."""

import gc
from collections import defaultdict

import build7
import build9
import build10
import cv7
import numpy as np
import pandas as pd
import train7
from local_score import INPUT_COLUMNS, score_album
from threadpoolctl import threadpool_limits


def run():
    albums = train7.albums()
    splits = defaultdict(list)
    for i, a in enumerate(albums):
        splits[pd.Timestamp(a.timestamp.iat[0]).quarter].append(i)
    models = {
        "context": cv7.implementation(build7.source),
        "mixed": cv7.implementation(build9.source),
        "sessions": cv7.implementation(build10.source),
    }
    records = []
    for quarter, held in sorted(splits.items()):
        train = [a for i, a in enumerate(albums) if i not in held]
        current = cv7.fit(models["sessions"], train, build10.fit)
        # Each version extends the previous model. Share the common fits so
        # no difference can come from a different seed or training subset.
        pipes = {"sessions": current}
        for name in ("context", "mixed"):
            pipe = models[name].__new__(models[name])
            pipe.__dict__.update(vars(current))
            pipes[name] = pipe
        for i in held:
            a = albums[i]
            result = {"quarter": quarter, "album": i}
            for name, pipe in pipes.items():
                predicted = pipe.process_album(a[INPUT_COLUMNS].copy())
                assert pipe.choice_active
                assert np.array_equal(predicted.event_id, a.event_id)
                result[name] = 100 * score_album(predicted, a)["total"]
            records.append(result)
        print("quarter", quarter, "held out", len(held), flush=True)
        del current, pipe, pipes
        gc.collect()
    stats = pd.DataFrame(records)
    assert len(stats) == stats.album.nunique() == len(albums)
    stats["gain"] = stats.sessions - stats.context
    columns = ["context", "mixed", "sessions", "gain"]
    print(stats.groupby("quarter")[columns].mean().round(4))
    print("Album means", stats[columns].mean().round(4).to_dict())
    out = train7.ROOT / "eval_out" / "choice"
    out.mkdir(parents=True, exist_ok=True)
    stats.to_csv(out / "quarters10.csv", index=False)


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        run()
