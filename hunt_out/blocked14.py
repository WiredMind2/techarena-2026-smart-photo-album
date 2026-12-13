"""Pair the sequence and topic selectors on whole held-out groups of albums."""

import argparse
import gc

import blocked13
import build13
import build14
import build15
import cv7
import numpy as np
import pandas as pd
import train7
from local_score import INPUT_COLUMNS, score_album
from threadpoolctl import threadpool_limits


def groups(albums, by):
    if by == "size":
        order = np.argsort([len(a) for a in albums], kind="stable")
        return enumerate(np.array_split(order, 5), start=1)
    return blocked13.groups(albums, by)


def run(by, *, adaptive=False):
    albums = train7.albums()
    previous = cv7.implementation(build13.source)
    current = cv7.implementation(build15.source if adaptive else build14.source)
    name = "adaptive" if adaptive else "topics"
    records = []
    for f, held in groups(albums, by):
        train = [a for i, a in enumerate(albums) if i not in held]
        topics = cv7.fit(current, train, build14.fit)
        sequence = previous.__new__(previous)
        # Reuse the identical base fits without exposing the new selector to v13.
        sequence.__dict__.update(vars(topics))
        base = topics.choice_model.copy()
        del base["topics"]
        sequence.choice_model = sequence.context_model = base
        for i in held:
            a = albums[i]
            row = {"fold": f, "album": i}
            for label, pipe in [("sequence", sequence), (name, topics)]:
                pred = pipe.process_album(a[INPUT_COLUMNS].copy())
                assert pipe.choice_active and np.array_equal(pred.event_id, a.event_id)
                score = score_album(pred, a)
                row[label] = 100 * score["total"]
                if label == name:
                    row.update({k: 100 * v for k, v in score.items() if k != "total"})
            row["gain"] = row[name] - row["sequence"]
            records.append(row)
        print(
            by,
            f,
            "held out",
            len(held),
            pd.DataFrame(records[-len(held) :])[["sequence", name, "gain"]]
            .mean()
            .round(4)
            .to_dict(),
            flush=True,
        )
        del sequence, topics, base, pipe
        gc.collect()
    stats = pd.DataFrame(records)
    assert stats.album.nunique() == len(albums) == len(stats)
    print("Album means", stats.iloc[:, 2:].mean().round(4).to_dict())
    out = train7.ROOT / "eval_out" / "choice"
    out.mkdir(parents=True, exist_ok=True)
    version = 15 if adaptive else 14
    stats.to_csv(out / f"blocked{version}_{by}.csv", index=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--by", choices=["quarter", "latitude", "longitude", "size"], required=True
    )
    parser.add_argument("--adaptive", action="store_true")
    args = parser.parse_args()
    with threadpool_limits(limits=1):
        run(args.by, adaptive=args.adaptive)
