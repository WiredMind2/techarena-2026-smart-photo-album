"""Check the standalone selector and compare it with its predecessor."""

import argparse
import json
import tempfile
import zipfile
from pathlib import Path
from types import ModuleType

import blocked14
import build18
import build19
import build20
import build21
import build22
import build23
import build24
import build25
import build26
import build27
import compare13
import cv7
import numpy as np
import pandas as pd
import train7
from local_score import INPUT_COLUMNS, score_album
from threadpoolctl import threadpool_limits
from validate16 import OUT, evaluation_albums


def reference(name):
    if name == "focus":
        return 26, "continuity"
    if name == "continuity":
        return 25, "gestures"
    if name == "gestures":
        return 24, "intervals"
    if name == "intervals":
        return 23, "spacing"
    if name == "spacing":
        return 22, "framing"
    if name == "framing":
        return 21, "occasions"
    if name in {"moments", "occasions"}:
        return 19, "consensus"
    return 17, "balance"


def report(label, results, name):
    _, baseline = reference(name)
    assert results.album.is_unique and not results.isna().any().any()
    if label != "paired":
        assert sorted(results.album.tolist()) == list(range(40))
    delta = results[name] - results[baseline]
    print(
        label,
        len(delta),
        results[[baseline, name]].mean().round(4).to_dict(),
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

    ref, baseline = reference(name)
    old, new = load(ref), load(version)
    fixed = ["album", "fold", "segmentation"]
    changed = ["key_photo"]
    if version == 24:
        fixed.remove("segmentation")
        changed.extend(["story_id", "story_type"])
    elif version in (20, 21):
        changed.append("story_type")
    else:
        fixed.append("story_type")
    pd.testing.assert_frame_equal(old[fixed], new[fixed])
    results = new[["album", "fold"]].copy()
    results[baseline] = 100 * old.total
    results[name] = 100 * new.total
    report(tag, results, name)
    a = pd.read_csv(OUT / f"pred{ref}_{tag}.csv")
    b = pd.read_csv(OUT / f"pred{version}_{tag}.csv")
    pd.testing.assert_frame_equal(a.drop(columns=changed), b.drop(columns=changed))
    albums = train7.albums()
    data, _ = train7.training_data(albums)
    family = np.select([data.unique, data.temp], ["distinct", "template"], "plain")
    assert np.array_equal(b.album_index, data.album)
    assert np.array_equal(b.event_id, pd.concat(albums).event_id)
    if version in (24, 25):
        ordinary = family != "distinct"
        pd.testing.assert_frame_equal(a[ordinary], b[ordinary])
        assert b.key_photo[b.story_id == "Noise"].eq("-").all()
        print("unchanged ordinary rows", int(ordinary.sum()))
    if version in (22, 26):
        distinct = family == "distinct"
        pd.testing.assert_frame_equal(a[distinct], b[distinct])
        print("unchanged distinct rows", int(distinct.sum()))
    if version in (20, 21):
        ordinary = family != "distinct"
        if version == 20:
            pd.testing.assert_frame_equal(a[ordinary], b[ordinary])
            print("unchanged ordinary rows", int(ordinary.sum()))
        else:
            moments = pd.read_csv(OUT / f"pred20_{tag}.csv")
            pd.testing.assert_frame_equal(moments[~ordinary], b[~ordinary])
            pd.testing.assert_frame_equal(
                moments.drop(columns="key_photo"), b.drop(columns="key_photo")
            )
            print("unchanged distinct rows from Moments", int((~ordinary).sum()))
        diff = a.story_type.ne(b.story_type)
        assert a.story_type[diff].eq("Dining Out").all()
        assert b.story_type[diff].eq("Traditional Festival Celebration").all()
        print("reclassified", int(diff.sum()))
    if version >= 20:
        for i, album in enumerate(albums):
            for frame, scores in [(a, old), (b, new)]:
                pred = frame[frame.album_index == i]
                metrics = score_album(pred, album)
                np.testing.assert_allclose(
                    scores.loc[i, list(metrics)].to_numpy(), list(metrics.values())
                )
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
            results.loc[ids, [baseline, name]].mean().round(4).to_dict(),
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
        fit = builder.fit if version >= 21 else build18.fit
        pipe = cv7.fit(current, train, fit)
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
    ref, _ = reference(name)
    baseline = OUT / f"blocked{ref}_{by}.csv"
    if baseline.exists():
        old = pd.read_csv(baseline)
        merged = new.merge(
            old, on=["fold", "album"], how="outer", validate="one_to_one"
        )
        report(by, merged, name)
    else:
        print(by, name, round(new[name].mean(), 4))
        command = {
            17: "validate16.py --balance",
            19: "validate18.py --consensus",
            21: "validate18.py --occasions",
            22: "validate18.py --framing",
            23: "validate18.py --spacing",
            24: "validate18.py --intervals",
            25: "validate18.py --gestures",
            26: "validate18.py --continuity",
        }[ref]
        print("For paired gains, run", command, "--by", by)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--by", choices=["paired", "size", "quarter"])
    variants = ap.add_mutually_exclusive_group()
    variants.add_argument("--consensus", action="store_true")
    variants.add_argument("--moments", action="store_true")
    variants.add_argument("--occasions", action="store_true")
    variants.add_argument("--framing", action="store_true")
    variants.add_argument("--spacing", action="store_true")
    variants.add_argument("--intervals", action="store_true")
    variants.add_argument("--gestures", action="store_true")
    variants.add_argument("--continuity", action="store_true")
    variants.add_argument("--focus", action="store_true")
    ap.add_argument("--inputs", action="store_true")
    args = ap.parse_args()
    version, name, builder = (
        (19, "consensus", build19) if args.consensus else (18, "variety", build18)
    )
    if args.moments:
        version, name, builder = 20, "moments", build20
    if args.occasions:
        version, name, builder = 21, "occasions", build21
    if args.framing:
        version, name, builder = 22, "framing", build22
    if args.spacing:
        version, name, builder = 23, "spacing", build23
    if args.intervals:
        version, name, builder = 24, "intervals", build24
    if args.gestures:
        version, name, builder = 25, "gestures", build25
    if args.continuity:
        version, name, builder = 26, "continuity", build26
    if args.focus:
        version, name, builder = 27, "focus", build27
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
                results.groupby("album")[[reference(name)[1], name]]
                .mean()
                .mean()
                .round(4)
                .to_dict(),
            )
