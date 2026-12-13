"""Refit on complete folds, verify the two selectors and audit their limits.

--cv sorted and --cv rotated create small diagnostic tables. With no flags,
verify those tables against the full validation runs and report sensitivities.
No fitted model or held-out labels from this audit reach a deployment build.
"""

import argparse
import gc
import pickle
import zipfile

import build7
import build26
import build27
import cv7
import numpy as np
import pandas as pd
import train7
from stress24 import variants
from threadpoolctl import threadpool_limits
from transfer23 import OUT, SERVER

from hunt_out.focus27 import options, profile

TAGS = ("sorted", "rotated")
NAMES = {7: "context", 15: "adaptive", 25: "gestures", 26: "continuity", 27: "focus"}


def capture(pipe, fields):
    """Collect actual proposals after the pipeline has resolved caption style."""
    module = pipe.process_album.__globals__
    select = module["highlighted"]
    seen = []

    def record(data, ids, model):
        seen.append(data.assign(story=np.asarray(ids)))
        return select(data, ids, model)

    module["highlighted"] = record
    try:
        result = pipe.process_album(fields.copy())
    finally:
        module["highlighted"] = select
    assert pipe.choice_active and len(seen) == 1
    np.testing.assert_array_equal(result.event_id, fields.event_id)
    return result, seen[0]


def evaluate(tag):
    albums = train7.albums()
    folds = pd.read_csv(OUT / f"scores26_{tag}.csv").set_index("album").fold
    reference = pd.read_csv(OUT / f"pred26_{tag}.csv")
    focus = pd.read_csv(OUT / f"pred27_{tag}.csv")
    pipelines = {
        26: cv7.implementation(build26.source),
        27: cv7.implementation(build27.source),
    }
    module = pipelines[27].process_album.__globals__
    original, grid = options(module)
    records, held_scores = [], []
    for fold, ids in folds.groupby(folds).groups.items():
        train = [a for i, a in enumerate(albums) if i not in ids]
        # Focus adds a cap vector to the Continuity model without refitting
        # the inherited weights. Use that single training fit for both.
        model = cv7.fit(pipelines[27], train, build27.fit)
        choice = model.choice_model
        parts = []
        for i in ids:
            album = albums[i]
            ref = reference.loc[reference.album_index == i].reset_index(drop=True)
            np.testing.assert_array_equal(ref.event_id, album.event_id)
            fields = album[cv7.INPUT_COLUMNS]
            times, ok = train7.sp._parse_timestamps(fields.timestamp)
            assert ok.all() and (np.diff(times) > 0).all()
            initial = module["photo_context"](
                fields,
                train7.sp.resolve_columns(fields),
                times * 1e-9,
                choice["suffixes"],
                i,
            )
            actual, data = capture(model, fields)
            expected = {
                26: ref,
                27: focus.loc[focus.album_index == i].reset_index(drop=True),
            }
            columns = ["event_id", "story_id", "story_type", "key_photo"]
            pd.testing.assert_frame_equal(
                actual[columns].reset_index(drop=True), expected[27][columns]
            )
            if not data.unique.any():
                np.testing.assert_array_equal(data.story, ref.story_id)
                changed = int((initial["var"] != data["var"]).sum())
                if changed:
                    print(tag, i, "updated variant flags", changed, flush=True)
                part = data.assign(
                    album=i,
                    key=album.key_photo.eq("Y").to_numpy(),
                )
                parts.append(part)
                for version, pipeline in pipelines.items():
                    selector = pipeline.process_album.__globals__["coverage_highlights"]
                    flags = selector(data, part.story, choice)
                    np.testing.assert_array_equal(flags, expected[version].key_photo)
                    records.append(
                        {
                            "album": i,
                            "variant": "original",
                            "version": version,
                            "picks": int((flags == "Y").sum()),
                            "hits": int(((flags == "Y") & part.key).sum()),
                        }
                    )
                continue
            for mode, inputs in variants(album):
                for version, pipeline in pipelines.items():
                    p = pipeline.__new__(pipeline)
                    p.__dict__.update(vars(model))
                    result = p.process_album(inputs.copy())
                    assert p.choice_active and np.array_equal(
                        result.event_id, album.event_id
                    )
                    if mode == "original":
                        np.testing.assert_array_equal(
                            result.key_photo, expected[version].key_photo
                        )
                    flags = result.key_photo.eq("Y").to_numpy()
                    records.append(
                        {
                            "album": i,
                            "variant": mode,
                            "version": version,
                            "picks": int(flags.sum()),
                            "hits": int((flags & album.key_photo.eq("Y")).sum()),
                            "total": 100 * cv7.score_album(result, album)["total"],
                        }
                    )
        idx, scores = profile(
            pd.concat(parts, ignore_index=True), choice["weights"], module
        )
        current = np.flatnonzero((grid == choice["limits"]).all(axis=1)).item()
        base = np.flatnonzero((grid == original).all(axis=1)).item()
        for i, row in zip(idx, scores):
            held_scores.append(
                dict(
                    album=i,
                    baseline=row[base],
                    focus=row[current],
                    **{f"cap{j}": v for j, v in enumerate(row)},
                )
            )
        print(
            tag, fold, "ordinary albums", len(idx), "cap choices", len(grid), flush=True
        )
        del model, choice, train
        gc.collect()
    pd.DataFrame(records).to_csv(OUT / f"stress27_{tag}.csv", index=False)
    pd.DataFrame(held_scores).to_csv(OUT / f"caps27_{tag}.csv", index=False)


def report():
    # Read only the cap tuple of the locally built ZIP, after all fold fits.
    # Its fixed score is diagnostic and never replaces fold-specific scores.
    _, grid = options(cv7.implementation(build27.source).process_album.__globals__)
    with zipfile.ZipFile(build27.ZIP) as archive:
        limits = pickle.loads(archive.read(f"pipeline_data/{build7.ARTIFACT}"))[
            "limits"
        ]
    deployed = np.flatnonzero((grid == limits).all(axis=1)).item()
    print("Archive cap vector", limits, "index", deployed)
    albums = train7.albums()
    data, _ = train7.training_data(albums)
    distinct = data.album[data.unique].unique()
    scores = []
    stress = []
    for tag in TAGS:
        raw = pd.read_csv(OUT / f"stress27_{tag}.csv")
        ordinary = pd.read_csv(OUT / f"caps27_{tag}.csv").set_index("album")
        assert set(ordinary.index) == set(range(len(albums))) - set(distinct)
        saved = {}
        for version, name in NAMES.items():
            s = (
                pd.read_csv(OUT / f"scores{version}_{tag}.csv")
                .set_index("album")
                .sort_index()
            )
            saved[name] = s.total * 100
            if version in (26, 27):
                p = pd.read_csv(OUT / f"pred{version}_{tag}.csv")
                np.testing.assert_array_equal(p.album_index, data.album)
                selected = p.key_photo.eq("Y")
                records = (
                    raw[(raw.version == version) & (raw.variant == "original")]
                    .set_index("album")
                    .sort_index()
                )
                np.testing.assert_array_equal(
                    records.picks, selected.groupby(data.album).sum()
                )
                np.testing.assert_array_equal(
                    records.hits, (selected & data.key).groupby(data.album).sum()
                )
                np.testing.assert_allclose(
                    records.loc[distinct, "total"], saved[name].loc[distinct]
                )
                np.testing.assert_allclose(
                    ordinary["baseline" if version == 26 else "focus"],
                    40 * s.highlights.loc[ordinary.index],
                )
        scores.append(pd.DataFrame(saved))
        changes = ordinary.filter(regex=r"^cap\d+$").sub(ordinary.baseline, axis=0)
        lossless = (changes >= -1e-9).all(axis=0)
        totals = changes.sum(axis=0)
        best = totals.max()
        print(
            tag,
            "tied optima",
            int((totals - best).abs().lt(1e-9).sum()),
            "archive regret",
            round(float((best - totals[f"cap{deployed}"]) / len(albums)), 9),
        )
        print(
            tag,
            "cap vectors",
            changes.shape[1],
            "best gain, no-loss gain, fitted gain across 40",
            np.round(
                [
                    changes.sum().max() / 40,
                    changes.loc[:, lossless].sum().max() / 40,
                    (ordinary.focus - ordinary.baseline).sum() / 40,
                ],
                6,
            ).tolist(),
        )
        stress.append(
            raw[raw.album.isin(distinct)].pivot(
                index=["album", "variant"], columns="version", values="total"
            )
        )
    shifts = pd.concat(stress)
    assert not shifts.isna().any().any() and len(shifts) == 32
    diff = shifts[27] - shifts[26]
    print(shifts.groupby("variant").mean().round(4).to_string())
    altered = diff[diff.index.get_level_values("variant") != "original"]
    print(
        "Altered wins/ties/losses",
        int((altered > 1e-8).sum()),
        int((altered.abs() <= 1e-8).sum()),
        int((altered < -1e-8).sum()),
    )
    m = (scores[0] + scores[1]) / 2
    for old in ("gestures", "continuity"):
        change = m.focus - m[old]
        print(
            "Focus vs",
            old,
            "mean, leave-one-album-out min and max",
            np.round(
                [
                    change.mean(),
                    (change.sum() - change.max()) / 39,
                    (change.sum() - change.min()) / 39,
                ],
                6,
            ).tolist(),
        )
    local = m.mean()
    easy, hard = m.drop(index=distinct).mean(), m.loc[distinct].mean()
    gaps = local[list(SERVER)] - pd.Series(SERVER)
    table = pd.DataFrame(
        {
            "local": local,
            "ordinary": easy,
            "distinct": hard,
            "repeat gap": local - gaps.mean(),
            "20% distinct": 0.8 * easy + 0.2 * hard,
            "break-even %": 100 * (easy - 96.3) / (easy - hard),
        }
    )
    print(table.round(5).to_string())
    for name, server in SERVER.items():
        share = (easy[name] - server) / (easy[name] - hard[name])
        print(
            name,
            "repeat gap / repeat mix",
            round(float(local.focus - gaps[name]), 4),
            round(float((1 - share) * easy.focus + share * hard.focus), 4),
        )
    print("Focus scores by distinct album", m.focus.loc[distinct].round(5).tolist())


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--cv", choices=TAGS)
    args = parser.parse_args()
    with threadpool_limits(limits=1):
        if args.cv:
            evaluate(args.cv)
        else:
            report()
