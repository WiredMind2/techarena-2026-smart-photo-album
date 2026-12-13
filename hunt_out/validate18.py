"""Compare Variety or Consensus with Balance, including shifted splits."""

import argparse
import json
import tempfile
import zipfile
from pathlib import Path
from types import ModuleType

import blocked14
import build18
import build19
import compare13
import cv7
import numpy as np
import pandas as pd
import train7
from local_score import INPUT_COLUMNS, score_album
from threadpoolctl import threadpool_limits
from validate16 import OUT, evaluation_albums


def report(label, results, name):
    assert results.album.is_unique and not results.isna().any().any()
    if label != "paired":
        assert sorted(results.album.tolist()) == list(range(40))
    delta = results[name] - results.balance
    print(
        label,
        len(delta),
        results[["balance", name]].mean().round(4).to_dict(),
        "gain",
        round(float(delta.mean()), 4),
        "folds",
        delta.groupby(results.fold).mean().round(4).tolist(),
        "better/tied/worse",
        int((delta > 1e-8).sum()),
        int((delta.abs() <= 1e-8).sum()),
        int((delta < -1e-8).sum()),
    )


def check_inputs(builder):
    """Check the extracted submission with unrelated IDs and compact JSON."""
    albums = train7.albums()
    d, _ = train7.training_data(albums)
    style = np.select([d.unique, d.temp], ["distinct", "template"], "plain")
    rng = np.random.default_rng(187)
    with tempfile.TemporaryDirectory() as tmp:
        with zipfile.ZipFile(builder.ZIP) as z:
            z.extractall(tmp)
        path = Path(tmp) / "solution_pipeline.py"
        module = ModuleType("archive_check")
        module.__file__ = str(path)
        exec(compile(path.read_bytes(), str(path), "exec"), vars(module))  # noqa: S102
        pipe = module.SolutionPipeline()
        for family in np.unique(style):
            album = int(d.album[style == family].iloc[0])
            source = albums[album][INPUT_COLUMNS].copy()
            fields = ["story_id", "story_type", "key_photo"]
            expected = pipe.process_album(source.copy())[fields].reset_index(drop=True)
            source["event_id"] = [f"new_{i}" for i in rng.permutation(len(source))]
            source["Caption"] = source.Caption.map(
                lambda raw: json.dumps(
                    json.loads(raw), ensure_ascii=True, separators=(",", ":")
                )
            )
            shuffled = source.sample(frac=1, random_state=18).reset_index(drop=True)
            result = pipe.process_album(shuffled)
            assert pipe.choice_active and np.array_equal(
                result.event_id, shuffled.event_id
            )
            actual = result.set_index("event_id").loc[source.event_id, fields]
            pd.testing.assert_frame_equal(expected, actual.reset_index(drop=True))
            print(
                family, len(source), "unchanged after new IDs, compact JSON and shuffle"
            )


def compare(tag, version, name):
    def load(version):
        return (
            pd.read_csv(OUT / f"scores{version}_{tag}.csv")
            .sort_values("album")
            .reset_index(drop=True)
        )

    old, new = load(17), load(version)
    fixed = ["album", "fold", "story_type", "segmentation"]
    pd.testing.assert_frame_equal(old[fixed], new[fixed])
    results = new[["album", "fold"]].assign(balance=100 * old.total)
    results[name] = 100 * new.total
    report(tag, results, name)
    a = pd.read_csv(OUT / f"pred17_{tag}.csv")
    b = pd.read_csv(OUT / f"pred{version}_{tag}.csv")
    pd.testing.assert_frame_equal(
        a.drop(columns="key_photo"), b.drop(columns="key_photo")
    )
    albums = train7.albums()
    data, _ = train7.training_data(albums)
    family = np.select([data.unique, data.temp], ["distinct", "template"], "plain")
    assert np.array_equal(b.album_index, data.album)
    assert np.array_equal(b.event_id, pd.concat(albums).event_id)
    if version == 19:
        variety = pd.read_csv(OUT / f"pred18_{tag}.csv")
        ordinary = family != "distinct"
        pd.testing.assert_frame_equal(variety[ordinary], b[ordinary])
        print(
            "Variety to Consensus", (100 * (new.total - load(18).total)).mean().round(4)
        )
    for style in np.unique(family):
        mask = family == style
        ids = data.album[mask].unique()
        errors = [
            int(
                (
                    frame.key_photo.eq("Y").to_numpy()[mask]
                    != data.key.to_numpy()[mask]
                ).sum()
            )
            for frame in (a, b)
        ]
        print(
            style,
            len(ids),
            results.loc[ids, ["balance", name]].mean().round(4).to_dict(),
            "highlight errors",
            errors,
        )
    return results


def blocked(by, version, name, builder):
    albums = train7.albums()
    current = cv7.implementation(builder.source)
    paired = by == "paired"
    groups = (
        enumerate(np.array_split(np.arange(len(albums)), 5))
        if paired
        else blocked14.groups(albums, by)
    )
    rows = []
    for fold, held in groups:
        train = [a for i, a in enumerate(albums) if i not in held]
        pipe = cv7.fit(current, train, build18.fit)
        suffixes = pipe.choice_model["suffixes"]
        for i, a in evaluation_albums(albums, held, paired, suffixes):
            pred = pipe.process_album(a[INPUT_COLUMNS].copy())
            assert pipe.choice_active and np.array_equal(pred.event_id, a.event_id)
            rows.append(
                {
                    "fold": fold,
                    "album": i,
                    name: 100 * score_album(pred, a)["total"],
                }
            )
        print(by, fold, len(rows), "scored", flush=True)
        del pipe
    OUT.mkdir(exist_ok=True, parents=True)
    new = pd.DataFrame(rows)
    new.to_csv(OUT / f"blocked{version}_{by}.csv", index=False)
    baseline = OUT / f"blocked17_{by}.csv"
    if baseline.exists():
        old = pd.read_csv(baseline)
        merged = new.merge(
            old, on=["fold", "album"], how="outer", validate="one_to_one"
        )
        report(by, merged, name)
    else:
        print(by, name, round(new[name].mean(), 4))
        print("For paired gains, run validate16.py --balance --by", by)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--by", choices=["paired", "size", "quarter"])
    ap.add_argument("--consensus", action="store_true")
    ap.add_argument("--inputs", action="store_true")
    args = ap.parse_args()
    version, name, builder = (
        (19, "consensus", build19) if args.consensus else (18, "variety", build18)
    )
    with threadpool_limits(limits=1):
        if args.inputs:
            compare13.archive(builder)
            check_inputs(builder)
        elif args.by:
            blocked(args.by, version, name, builder)
        else:
            compare13.archive(builder)
            results = pd.concat(
                [compare(tag, version, name) for tag in ("sorted", "rotated")]
            )
            print(
                "Album mean",
                results.groupby("album")[["balance", name]]
                .mean()
                .mean()
                .round(4)
                .to_dict(),
            )
