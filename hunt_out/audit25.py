"""Audit matched assignments, burst choices, and sensitivity to the style mix.

Run both standard folds of Spacing, Intervals and Gestures first. The deletion
checks rescore fixed predictions, so they measure influence rather than refit
performance. Context and Adaptive provide the two historical server gaps.
"""

import numpy as np
import pandas as pd
import train7
from cv7 import score_album
from transfer23 import OUT, SERVER

CANDIDATES = {23: "spacing", 24: "intervals", 25: "gestures"}
VERSIONS = {7: "context", 15: "adaptive", **CANDIDATES}


def matched(prediction, truth):
    """Map arbitrary story names by majority overlap, verifying a bijection."""
    pairs = pd.DataFrame({"p": prediction.story_id, "t": truth.story_id})
    real = pairs[~pairs.eq("Noise").any(axis=1)]
    refs = real.groupby(["p", "t"]).size().reset_index(name="n")
    refs = refs.sort_values("n").drop_duplicates("p", keep="last")
    names = dict(zip(refs.p, refs.t))
    assert len(names) == len(set(names.values()))
    names["Noise"] = "Noise"
    assert set(names.values()) == set(truth.story_id)
    assert set(names) == set(prediction.story_id)
    return prediction.story_id.map(names)


def frame_stats(rows, truth, photos):
    key = truth.key_photo.eq("Y")
    # The ranking windows still use Spacing's proposals even when the
    # returned story assignments change. Compare actual occupied bursts.
    proposals = photos.assign(story=rows[23].story_id)
    _, scene, _, _ = train7.serve.burst_features(proposals, 46)
    kept = {}
    for v, p in rows.items():
        flags = p.key_photo.eq("Y")
        kept[v] = flags.loc[scene.index].groupby(scene).sum()
        assert kept[v].sum() == flags.sum() and kept[v].max() == 1
    for v in (24, 25):
        pd.testing.assert_series_equal(kept[23], kept[v])
    print("Same selected bursts", int(kept[23].sum()))
    output = {}
    for v, p in rows.items():
        ids = matched(p, truth)
        choices = p.key_photo.eq("Y")
        output[v] = {
            "assigned_wrong": int((ids != truth.story_id).sum()),
            "type_wrong": int((p.story_type != truth.story_type).sum()),
            "true": int(key.sum()),
            "picks": int(choices.sum()),
            "hits": int((key & choices).sum()),
        }
    for first, second in [(23, 24), (24, 25)]:
        old, new = (rows[j] for j in (first, second))
        assert np.array_equal(old.event_id, new.event_id)
        if first == 23:
            a, b = [matched(p, truth).eq(truth.story_id) for p in (old, new)]
            print("Assignment fixes/losses", int((~a & b).sum()), int((a & ~b).sum()))
        else:
            a, b = old.key_photo.eq("Y"), new.key_photo.eq("Y")
            print(
                "Frame hits gained/lost",
                int((~a & b & key).sum()),
                int((a & ~b & key).sum()),
            )
    print(pd.DataFrame(output).T.to_string())


def by_split(tag, albums, hard, data):
    metrics = {}
    folds = None
    components = {}
    for version, name in VERSIONS.items():
        scores = (
            pd.read_csv(OUT / f"scores{version}_{tag}.csv")
            .set_index("album")
            .sort_index()
        )
        assert np.array_equal(scores.index, np.arange(len(albums)))
        if folds is not None:
            pd.testing.assert_series_equal(scores.fold, folds)
        else:
            folds = scores.fold
        metrics[name] = scores.total * 100
        if version in CANDIDATES:
            components[name] = (
                100
                * scores.loc[
                    hard, ["story_type", "segmentation", "highlights", "total"]
                ].mean()
            )
    print(tag, "distinct-title component means")
    print(pd.DataFrame(components).T.round(4).to_string())
    all_preds = {v: pd.read_csv(OUT / f"pred{v}_{tag}.csv") for v in CANDIDATES}
    comparisons = []
    for i in hard:
        album = albums[i].reset_index(drop=True)
        pred = {
            v: p[p.album_index == i].reset_index(drop=True)
            for v, p in all_preds.items()
        }
        for v, p in pred.items():
            assert np.array_equal(album.event_id, p.event_id)
            np.testing.assert_allclose(
                100 * score_album(p, album)["total"], metrics[CANDIDATES[v]].at[i]
            )
        print(tag, "album", i)
        frame_stats(pred, album, data[data.album == i].reset_index(drop=True))
        for field in ["story_id", "story_type"]:
            values = album.loc[album.story_id.ne("Noise"), field].unique()
            for value in values:
                keep = (album[field] != value).to_numpy()
                scores = {
                    v: 100 * score_album(p.loc[keep], album.loc[keep])["total"]
                    for v, p in pred.items()
                }
                comparisons.append(
                    {
                        "split": tag,
                        "album": i,
                        "field": field,
                        "value": value,
                        "intervals": scores[24] - scores[23],
                        "gestures": scores[25] - scores[24],
                        "total": scores[25] - scores[23],
                    }
                )
    return pd.DataFrame(metrics), pd.DataFrame(comparisons)


def transfer(scores, hard):
    regular = scores.drop(index=hard).mean()
    rare = scores.loc[hard].mean()
    mean = scores.mean()
    print("Local means", mean.round(4).to_dict())
    print("Ordinary", regular.round(4).to_dict())
    print("Distinct", rare.round(4).to_dict())
    print(scores.loc[hard].round(4).to_string())
    gaps = mean[list(SERVER)] - pd.Series(SERVER)
    for name in CANDIDATES.values():
        print(
            name,
            "if each historical gap repeats",
            (mean[name] - gaps).round(4).to_dict(),
            "mean gap",
            round(float(mean[name] - gaps.mean()), 4),
        )
    print("Fixed scores within each style")
    sweep = pd.DataFrame(
        {k: regular + (rare - regular) * k / 100 for k in (5, 10, 15, 20, 25)}
    )
    print(sweep.loc[list(CANDIDATES.values())].round(4).to_string())
    # This deliberately attributes the whole drop to mix. It does not
    # identify true prevalence or adjust for worse scores within a style.
    for name, live in SERVER.items():
        share = (regular[name] - live) / (regular[name] - rare[name])
        projected = regular + (rare - regular) * share
        print(
            name,
            "mix-only equivalent percent",
            round(float(100 * share), 4),
            "Gestures if repeated",
            round(float(projected.gestures), 4),
        )
    print(
        "Break-even distinct percentage for 96.3",
        (100 * (regular - 96.3) / (regular - rare))
        .loc[list(CANDIDATES.values())]
        .round(2)
        .to_dict(),
    )


if __name__ == "__main__":
    albums = train7.albums()
    data, _ = train7.training_data(albums)
    hard = data.album[data.unique].unique()
    frames, drops = zip(
        *(by_split(tag, albums, hard, data) for tag in ("sorted", "rotated"))
    )
    # These folds reuse both albums. Average each album before averaging the set.
    transfer(sum(frames) / len(frames), hard)
    influence = pd.concat(drops)
    print("Minimum paired gains over omissions within one album, by run")
    print(
        influence.groupby(["field", "split", "album"])[
            ["intervals", "gestures", "total"]
        ]
        .min()
        .round(4)
    )
    print("Evaluated omissions", influence.groupby("field").size().to_dict())
