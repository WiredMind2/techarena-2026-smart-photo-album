"""Rescore the three full pipelines on the same perturbed, held-out albums."""

import argparse
import gc

import build23
import build24
import build25
import cv7
import numpy as np
import pandas as pd
import train7
from stress20 import simplify
from threadpoolctl import threadpool_limits

OUT = train7.ROOT / "eval_out" / "choice"


def variants(album):
    fields = album[cv7.INPUT_COLUMNS]
    yield "original", fields
    for mode in ("no_expression", "title_gist"):
        yield (
            mode,
            fields.assign(
                Caption=fields.Caption.map(lambda s, mode=mode: simplify(s, mode))
            ),
        )
    yield "no_venue", fields.assign(POI="-")
    rng = np.random.default_rng(241)
    for name in ("Labels", "POI_cat"):
        keep = rng.random(len(fields)) > 0.2
        yield "mask_" + name, fields.assign(**{name: fields[name].where(keep, "-")})
    # Perturb capture intervals inside sessions. Return to the original
    # timeline after each hour-long break. Keep ISO offsets and ordering.
    ns, valid = train7.sp._parse_timestamps(fields.timestamp)
    assert valid.all() and (np.diff(ns) > 0).all()
    for scale in (0.90, 1.10):
        delta = np.diff(ns)
        delta = np.where(delta < 3600 * 10**9, delta, 0)
        session = np.r_[0, np.cumsum(delta == 0)]
        offsets = pd.Series(np.r_[0, delta]).groupby(session).cumsum().to_numpy()
        shift = np.rint((scale - 1) * offsets).astype(np.int64)
        assert (np.diff(ns + shift) > 0).all()
        times = [
            (pd.Timestamp(value) + pd.Timedelta(int(dt), unit="ns")).isoformat()
            for value, dt in zip(fields.timestamp, shift)
        ]
        gaps = ["-"] + [f"{x / 1e9:.0f}s" for x in np.diff(ns + shift)]
        yield f"speed_{scale:.2f}", fields.assign(timestamp=times, Gap_from_prev=gaps)


def evaluate(tag, builders):
    split = pd.read_csv(OUT / f"scores23_{tag}.csv").set_index("album").fold
    albums = train7.albums()
    d, _ = train7.training_data(albums)
    targets = d.album[d.unique].unique()
    pipelines = {v: cv7.implementation(b.source) for v, b in builders.items()}
    reference = pd.read_csv(OUT / f"pred23_{tag}.csv")
    rows = []
    for i in targets:
        held = albums[i]
        train = [a for j, a in enumerate(albums) if split.at[j] != split.at[i]]
        # These versions use exactly the same training function and weights.
        assert all(b.fit is build23.fit for b in builders.values())
        model = cv7.fit(pipelines[23], train, build23.fit)
        for mode, fields in variants(held):
            for v, pipeline in pipelines.items():
                p = pipeline.__new__(pipeline)
                p.__dict__.update(vars(model))
                result = p.process_album(fields.copy())
                assert p.choice_active and np.array_equal(
                    result.event_id, held.event_id
                )
                if mode == "original":
                    columns = ["event_id", "story_id", "story_type", "key_photo"]
                    if v == 23:
                        expected = reference[reference.album_index == i]
                        pd.testing.assert_frame_equal(
                            result[columns].reset_index(drop=True),
                            expected[columns].reset_index(drop=True),
                        )
                    result[columns].to_csv(
                        OUT / f"stress{v}_{tag}_{i}.csv", index=False
                    )
                rows.append(
                    dict(
                        split=tag,
                        album=i,
                        variant=mode,
                        version=v,
                        **cv7.score_album(result, held),
                    )
                )
                del p
        del model
        gc.collect()
        print(tag, i, "complete", flush=True)
    return pd.DataFrame(rows)


def report(data):
    for tag, i, v in (
        data[["split", "album", "version"]]
        .drop_duplicates()
        .itertuples(index=False, name=None)
    ):
        expected = pd.read_csv(OUT / f"pred{v}_{tag}.csv")
        orig = expected[expected.album_index == i].drop(columns="album_index")
        saved = pd.read_csv(OUT / f"stress{v}_{tag}_{i}.csv")
        pd.testing.assert_frame_equal(saved, orig.reset_index(drop=True))
    score = (
        data.pivot(
            index=["split", "album", "variant"], columns="version", values="total"
        )
        * 100
    )
    assert list(score.columns) == [23, 24, 25] and not score.isna().any().any()
    print(score.groupby("variant").mean().round(4).to_string())
    for base, v in [(23, 24), (24, 25), (23, 25)]:
        delta = score[v] - score[base]
        changed = delta[delta.index.get_level_values("variant") != "original"]
        print(
            v,
            "minus",
            base,
            "altered wins/ties/losses",
            int((changed > 1e-8).sum()),
            int((changed.abs() <= 1e-8).sum()),
            int((changed < -1e-8).sum()),
        )
        print(delta.groupby("variant").agg(["min", "mean", "max"]).round(4).to_string())


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--cv", choices=["sorted", "rotated"])
    args = parser.parse_args()
    if args.cv:
        with threadpool_limits(limits=1):
            results = evaluate(args.cv, {23: build23, 24: build24, 25: build25})
        results.to_csv(OUT / f"stress24_{args.cv}.csv", index=False)
        print(
            results.groupby(["variant", "version"])
            .total.mean()
            .unstack()
            .mul(100)
            .round(4)
        )
    else:
        report(
            pd.concat(
                pd.read_csv(OUT / f"stress24_{tag}.csv")
                for tag in ("sorted", "rotated")
            )
        )
