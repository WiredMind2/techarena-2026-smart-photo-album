"""Compare subject counts with adaptive using whole albums in every fold."""

import argparse

import blocked14
import build15
import build16
import build17
import compare13
import cv7
import numpy as np
import paired9
import pandas as pd
import train7
from local_score import INPUT_COLUMNS, score_album
from threadpoolctl import threadpool_limits

from hunt_out.calibration17 import calibrate

OUT = train7.ROOT / "eval_out" / "choice"


def report(label, stats, name="subjects"):
    assert stats.album.nunique() == len(stats) == 40
    delta = stats[name] - stats.adaptive
    by_fold = delta.groupby(stats.fold).mean()
    print(
        label,
        stats[["adaptive", name]].mean().round(4).to_dict(),
        "gain",
        round(float(delta.mean()), 4),
        "folds",
        by_fold.round(4).tolist(),
        "albums better/tied/worse",
        int((delta > 1e-9).sum()),
        int((delta.abs() <= 1e-9).sum()),
        int((delta < -1e-9).sum()),
    )


def compare(tag, balance=False):
    def load(version):
        return (
            pd.read_csv(OUT / f"scores{version}_{tag}.csv")
            .set_index("album")
            .sort_index()
        )

    name = "balance" if balance else "subjects"
    old, new = load(15), load(17 if balance else 16)
    fixed = ["fold", "story_type", "segmentation"]
    pd.testing.assert_frame_equal(old[fixed], new[fixed])
    stats = new[["fold"]].assign(adaptive=100 * old.total)
    stats[name] = 100 * new.total
    report(tag, stats.reset_index(), name)


def evaluation_albums(albums, held, paired, suffixes):
    """For the composition stress test, pair two held-out albums of different styles."""
    if not paired:
        for i in held:
            yield i, albums[i]
        return
    groups = [[], []]
    for i in held:
        a = albums[i]
        times, valid = train7.sp._parse_timestamps(a.timestamp)
        assert valid.all()
        context = train7.serve.photo_context(
            a, train7.sp.resolve_columns(a), times * 1e-9, suffixes
        )
        groups[int(context.temp.iat[0])].append(i)
    for i, j in zip(*groups):
        yield f"{i}+{j}", paired9.combine(albums[i], albums[j])


def blocked(by, balance=False):
    albums = train7.albums()
    name = "balance" if balance else "subjects"
    current = cv7.implementation(build17.source if balance else build16.source)
    previous = cv7.implementation(build15.source)
    records = []
    paired = by == "paired"
    splits = (
        enumerate(np.array_split(np.arange(len(albums)), 5))
        if paired
        else blocked14.groups(albums, by)
    )
    for fold, held in splits:
        train = [a for i, a in enumerate(albums) if i not in held]
        pipe = cv7.fit(current, train, build16.fit)
        assert pipe.choice_model["subjects"]
        old = previous.__new__(previous)
        old.__dict__.update(vars(pipe))
        base = pipe.choice_model.copy()
        del base["subjects"]
        old.choice_model = old.context_model = base
        if balance:
            data, _ = train7.training_data(train)
            calibrate(pipe.choice_model, data, train7.TERMS)
        for i, a in evaluation_albums(albums, held, paired, base["suffixes"]):
            row = {"fold": fold, "album": i}
            for label, model in (("adaptive", old), (name, pipe)):
                pred = model.process_album(a[INPUT_COLUMNS].copy())
                assert model.choice_active and np.array_equal(pred.event_id, a.event_id)
                scores = score_album(pred, a)
                row[label] = 100 * scores["total"]
                if label == "adaptive":
                    base_predictions = pred[["story_id", "story_type"]]
                else:
                    pd.testing.assert_frame_equal(
                        base_predictions, pred[["story_id", "story_type"]]
                    )
            records.append(row)
        print(by, fold, "held out", len(held), flush=True)
        del pipe, old, base
    stats = pd.DataFrame(records)
    if paired:
        delta = stats[name] - stats.adaptive
        print(
            "Mixed albums",
            len(stats),
            stats[["adaptive", name]].mean().round(4).to_dict(),
            "gain",
            round(float(delta.mean()), 4),
            "wins",
            int((delta > 0).sum()),
        )
    else:
        report(by, stats, name)
    OUT.mkdir(exist_ok=True, parents=True)
    version = 17 if balance else 16
    stats.to_csv(OUT / f"blocked{version}_{by}.csv", index=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--by", choices=["size", "quarter", "latitude", "longitude", "paired"]
    )
    parser.add_argument("--balance", action="store_true")
    args = parser.parse_args()
    with threadpool_limits(limits=1):
        if args.by:
            blocked(args.by, args.balance)
        else:
            compare13.archive(build17 if args.balance else build16)
            for tag in ("sorted", "rotated"):
                compare(tag, args.balance)
